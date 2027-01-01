#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download & adapt a KITScenes Multimodal (v2.0.0) scene into METEOR-2 Autoware RViz2 format.

Supports both:
  - `KIT-MRT/KITScenes-Multimodal` (v2.0.0 per-sensor ZIP_STORED archives via HTTP Range requests,
    fetching ONLY stride-selected frames with zero multi-GB zip bloat on disk)
  - `KIT-MRT/KITScenes-Multimodal-Sample` (loose per-frame JPEGs)

Default scene: `data/val/04dff51f-3e89-d2af-c13b-521d5074ea74` (Frankfurt Messe / Festhalle,
300 frames @ 10 Hz -> 150 frames @ 5 Hz = 30 s, sunny urban multi-lane traffic + tram + curve).

Camera mapping (KITScenes 7 unique cameras -> METEOR-2 8 cameras @ 768x432):
  - CAM_FRONT_WIDE   <- camera_ring_front           (16:9 crop, zoom=1.00 -> fx ~ 404 px)
  - CAM_FRONT_LEFT   <- camera_ring_front_left      (16:9 crop, zoom=1.00 -> fx ~ 404 px)
  - CAM_FRONT_RIGHT  <- camera_ring_front_right     (16:9 crop, zoom=1.00 -> fx ~ 404 px)
  - CAM_BACK_WIDE    <- camera_ring_rear            (16:9 crop, zoom=1.00 -> fx ~ 404 px)
  - CAM_BACK_LEFT    <- camera_ring_rear_left       (16:9 crop, zoom=1.00 -> fx ~ 404 px)
  - CAM_BACK_RIGHT   <- camera_ring_rear_right      (16:9 crop, zoom=1.00 -> fx ~ 404 px)
  - CAM_FRONT_NARROW <- camera_base_front_center    (16:9 crop, zoom=3.35 -> 1647x927 -> 768x432, fx ~ 1409 px)
  - CAM_BACK_NARROW  <- camera_ring_rear            (16:9 crop, zoom=3.50 -> 1001x563 -> 768x432, fx ~ 1416 px)

Datasets are stored outside the git repository (default: ~/data/tt-autoware/meteor2-scenes).

Usage:
    # Default: download KITScenes Frankfurt Messe (150 frames @ 5 Hz, ~91 MB on disk)
    ./scripts/download_kitscenes.py

    # Download another KITScenes scene from KIT-MRT/KITScenes-Multimodal:
    ./scripts/download_kitscenes.py --scene-path data/val/<scene-uuid> --scene-name kitscenes_<name>
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image as PILImage

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:  # pragma: no cover
    requests = None
    HTTPAdapter = None

DEFAULT_REPO_ID = "KIT-MRT/KITScenes-Multimodal"
DEFAULT_SCENE_PATH = "data/val/04dff51f-3e89-d2af-c13b-521d5074ea74"
DEFAULT_SCENE_NAME = "kitscenes_frankfurt"
DEFAULT_SCENES_DIR = Path(
    os.environ.get("METEOR2_SCENES_DIR", str(Path.home() / "data" / "tt-autoware" / "meteor2-scenes"))
)

# KITScenes vehicle_frame is rear-axle center; wheel radius ~0.35 m lifts base_link to z=0 on road
# (putting camera_ring_* at z ~ 1.82 m above road, matching Autoware base_link z ~ 1.87 m).
DEFAULT_AXLE_HEIGHT_M = 0.35
DEFAULT_REF_ROAD_HEIGHT_M = 2.00  # Fallback only if calib.json lacks vehicle_frame
TARGET_W = 768
TARGET_H = 432

# (meteor2_cam_name, kitscenes_cam_name, zoom_factor)
CAMERA_MAP: Tuple[Tuple[str, str, float], ...] = (
    ("CAM_FRONT_WIDE",   "camera_ring_front",        1.00),
    ("CAM_FRONT_LEFT",   "camera_ring_front_left",   1.00),
    ("CAM_FRONT_RIGHT",  "camera_ring_front_right",  1.00),
    ("CAM_BACK_WIDE",    "camera_ring_rear",         1.00),
    ("CAM_BACK_LEFT",    "camera_ring_rear_left",    1.00),
    ("CAM_BACK_RIGHT",   "camera_ring_rear_right",   1.00),
    ("CAM_FRONT_NARROW", "camera_base_front_center", 3.35),
    ("CAM_BACK_NARROW",  "camera_ring_rear",         3.50),
)


def find_hf_token(explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        return explicit.strip()
    for env in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env, "").strip()
        if val:
            return val
    candidates = [
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ]
    if os.environ.get("HF_HOME"):
        candidates.insert(0, Path(os.environ["HF_HOME"]) / "token")
    for p in candidates:
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


def _make_session(pool_size: int = 32):
    if requests is None:
        return None
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update({"User-Agent": "tt-autoware-meteor2-kitscenes/2.0"})
    return sess


def _resolve_url(repo_id: str, repo_path: str, revision: str = "main") -> str:
    quoted = "/".join(urllib.parse.quote(part, safe="") for part in repo_path.strip("/").split("/"))
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/{quoted}"


def _http_get(
    url: str,
    token: Optional[str],
    timeout: float = 60.0,
    headers_extra: Optional[Dict[str, str]] = None,
    session=None,
    retries: int = 4,
) -> bytes:
    headers: Dict[str, str] = {"User-Agent": "tt-autoware-meteor2-kitscenes/2.0"}
    if token and "huggingface.co" in urllib.parse.urlparse(url).netloc:
        headers["Authorization"] = f"Bearer {token}"
    if headers_extra:
        headers.update(headers_extra)

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            if session is not None:
                r = session.get(url, headers=headers, timeout=timeout)
                if r.status_code in (401, 403):
                    raise PermissionError(
                        f"HTTP {r.status_code} accessing {url}. Run `hf auth login` (or set HF_TOKEN) "
                        f"with a Hugging Face account authorized for {DEFAULT_REPO_ID}."
                    )
                if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                r.raise_for_status()
                return r.content
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except PermissionError:
            raise
        except Exception as err:
            last_err = err
            if attempt + 1 < retries:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise
    raise RuntimeError(f"Failed GET {url}: {last_err}")


class RemoteStoredZip:
    """HTTP-Range reader for remote uncompressed (ZIP_STORED) per-camera archives."""

    def __init__(self, resolve_url: str, token: Optional[str], session) -> None:
        self.resolve_url = resolve_url
        self.token = token
        self.session = session
        self.cdn_url: str = resolve_url
        self.total_size: int = 0
        self.entries: Dict[str, Tuple[int, int, int]] = {}
        self._lock = threading.Lock()
        self._refresh_cdn_url()
        self._load_central_directory()

    def _refresh_cdn_url(self) -> None:
        headers = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        r = self.session.head(self.resolve_url, headers=headers, allow_redirects=True, timeout=45)
        if r.status_code in (401, 403):
            raise PermissionError(f"HTTP {r.status_code} accessing {self.resolve_url}")
        r.raise_for_status()
        self.cdn_url = r.url
        self.total_size = int(r.headers["content-length"])

    def _range_get(self, start: int, end: int) -> bytes:
        for attempt in range(4):
            try:
                r = self.session.get(
                    self.cdn_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=90,
                )
                if r.status_code in (401, 403):
                    with self._lock:
                        self._refresh_cdn_url()
                    continue
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                r.raise_for_status()
                return r.content
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (2 ** attempt))
        raise RuntimeError(f"Range GET failed on {self.resolve_url}")

    def _load_central_directory(self) -> None:
        tail_sz = min(65536, self.total_size)
        buf = self._range_get(self.total_size - tail_sz, self.total_size - 1)
        eocd = buf.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise RuntimeError(f"ZIP EOCD not found in {self.resolve_url}")
        cd_entries = struct.unpack_from("<H", buf, eocd + 10)[0]
        cd_size, cd_off = struct.unpack_from("<II", buf, eocd + 12)

        if cd_entries == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
            loc = buf.rfind(b"PK\x06\x07", 0, eocd)
            if loc < 0:
                raise RuntimeError(f"ZIP64 locator not found in {self.resolve_url}")
            z64_off = struct.unpack_from("<Q", buf, loc + 8)[0]
            z64 = self._range_get(z64_off, z64_off + 55)
            cd_entries = struct.unpack_from("<Q", z64, 32)[0]
            cd_size = struct.unpack_from("<Q", z64, 40)[0]
            cd_off = struct.unpack_from("<Q", z64, 48)[0]

        cd = self._range_get(cd_off, cd_off + cd_size - 1)
        pos = 0
        for _ in range(cd_entries):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                break
            method = struct.unpack_from("<H", cd, pos + 10)[0]
            csz, usz = struct.unpack_from("<II", cd, pos + 20)
            nlen, elen, clen = struct.unpack_from("<HHH", cd, pos + 28)
            lhoff = struct.unpack_from("<I", cd, pos + 42)[0]
            name = cd[pos + 46 : pos + 46 + nlen].decode("utf-8", "replace")
            extra = cd[pos + 46 + nlen : pos + 46 + nlen + elen]
            if csz == 0xFFFFFFFF or usz == 0xFFFFFFFF or lhoff == 0xFFFFFFFF:
                ep = 0
                while ep + 4 <= len(extra):
                    hid, hsz = struct.unpack_from("<HH", extra, ep)
                    ep += 4
                    if hid == 0x0001:
                        off = ep
                        if usz == 0xFFFFFFFF:
                            usz = struct.unpack_from("<Q", extra, off)[0]
                            off += 8
                        if csz == 0xFFFFFFFF:
                            csz = struct.unpack_from("<Q", extra, off)[0]
                            off += 8
                        if lhoff == 0xFFFFFFFF:
                            lhoff = struct.unpack_from("<Q", extra, off)[0]
                        break
                    ep += hsz
            pos += 46 + nlen + elen + clen
            if not name.endswith("/"):
                self.entries[Path(name).name] = (lhoff, csz, method)

    def read_file(self, basename: str) -> bytes:
        if basename not in self.entries:
            raise KeyError(f"{basename} not found in {self.resolve_url}")
        lhoff, csz, method = self.entries[basename]
        lh = self._range_get(lhoff, lhoff + 29)
        lnlen, lelen = struct.unpack_from("<HH", lh, 26)
        data_off = lhoff + 30 + lnlen + lelen
        raw = self._range_get(data_off, data_off + csz - 1)
        if method == 0:
            return raw
        if method == 8:
            import zlib
            return zlib.decompress(raw, -zlib.MAX_WBITS)
        raise RuntimeError(f"Unsupported ZIP compression method {method} for {basename}")


# ---- Pure-Python 4x4 SE(3) helpers (no numpy dependency) ----

def mat4_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            out[i][j] = sum(a[i][k] * b[k][j] for k in range(4))
    return out


def se3_inv(t: List[List[float]]) -> List[List[float]]:
    rt = [[t[j][i] for j in range(3)] for i in range(3)]
    p = [t[0][3], t[1][3], t[2][3]]
    tp = [-(rt[i][0] * p[0] + rt[i][1] * p[1] + rt[i][2] * p[2]) for i in range(3)]
    return [
        [rt[0][0], rt[0][1], rt[0][2], tp[0]],
        [rt[1][0], rt[1][1], rt[1][2], tp[1]],
        [rt[2][0], rt[2][1], rt[2][2], tp[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def quat_to_se3(tx: float, ty: float, tz: float, qx: float, qy: float, qz: float, qw: float) -> List[List[float]]:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),       tx],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),       ty],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy), tz],
        [0.0,                   0.0,                   0.0,                   1.0],
    ]


def se3_to_xyyaw(t: List[List[float]]) -> Tuple[float, float, float]:
    return t[0][3], t[1][3], math.atan2(t[1][0], t[0][0])


def compute_crop_box(orig_w: int, orig_h: int, zoom: float = 1.0) -> Tuple[int, int, int, int]:
    """Compute exact 16:9 center-crop (x0, y0, cw, ch) for a given zoom factor >= 1.0."""
    target_ar = TARGET_W / TARGET_H
    orig_ar = orig_w / orig_h
    if orig_ar >= target_ar:
        base_h = orig_h
        base_w = int(round(orig_h * target_ar))
    else:
        base_w = orig_w
        base_h = int(round(orig_w / target_ar))
    cw = max(32, int(round(base_w / zoom)))
    ch = max(18, int(round(base_h / zoom)))
    x0 = max(0, (orig_w - cw) // 2)
    y0 = max(0, (orig_h - ch) // 2)
    return x0, y0, cw, ch


def adjust_intrinsics(
    f: float, cu: float, cv: float, orig_w: int, orig_h: int, zoom: float = 1.0
) -> List[List[float]]:
    """Exact pinhole intrinsics K after cropping (x0, y0, cw, ch) and resizing to (TARGET_W, TARGET_H)."""
    x0, y0, cw, ch = compute_crop_box(orig_w, orig_h, zoom=zoom)
    sx = TARGET_W / float(cw)
    sy = TARGET_H / float(ch)
    fx = f * sx
    fy = f * sy
    cx = (cu - x0 + 0.5) * sx - 0.5
    cy = (cv - y0 + 0.5) * sy - 0.5
    return [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]


def parse_poses_txt(
    text: str,
    t_ref_veh: Optional[List[List[float]]] = None,
) -> List[Tuple[float, float, float, float]]:
    """Parse TUM poses.txt (`t tx ty tz qx qy qz qw`) -> list of (t_s, x, y, yaw_rad) in vehicle_frame."""
    out: List[Tuple[float, float, float, float]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) != 8:
            continue
        t, tx, ty, tz, qx, qy, qz, qw = (float(p) for p in parts)
        t_w_ref = quat_to_se3(tx, ty, tz, qx, qy, qz, qw)
        t_w_ego = mat4_mul(t_w_ref, t_ref_veh) if t_ref_veh is not None else t_w_ref
        x, y, yaw = se3_to_xyyaw(t_w_ego)
        out.append((t, x, y, yaw))
    return out


def parse_timestamps_txt(text: str) -> List[float]:
    vals: List[float] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        vals.append(float(s.split()[0]))
    return vals


def write_npy_bytes(arr_flat: List[float], shape: Tuple[int, ...], descr: str = "<f8") -> bytes:
    """Minimal stdlib .npy writer (v1.0, C-order float64) so zero numpy dependency is required."""
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}".encode("latin1")
    pad_len = (64 - ((10 + len(header) + 1) % 64)) % 64
    header = header + (b" " * pad_len) + b"\n"
    magic = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
    fmt = "<" + ("d" if descr == "<f8" else "f") * len(arr_flat)
    return magic + struct.pack(fmt, *arr_flat)


def write_ego_motion_npz(
    dst: Path,
    poses_xyyaw: List[Tuple[float, float, float]],
    v0: List[float],
    acc: List[float],
) -> None:
    n = len(poses_xyyaw)
    flat_pose = [val for p in poses_xyyaw for val in p]
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("pose.npy", write_npy_bytes(flat_pose, (n, 3), "<f8"))
        zf.writestr("v0.npy", write_npy_bytes(v0, (n,), "<f8"))
        zf.writestr("acc.npy", write_npy_bytes(acc, (n,), "<f8"))


def find_nearest_pose(poses: List[Tuple[float, float, float, float]], t_target: float) -> Tuple[float, float, float]:
    lo, hi = 0, len(poses) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if poses[mid][0] < t_target:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and abs(poses[lo - 1][0] - t_target) < abs(poses[lo][0] - t_target):
        lo -= 1
    _, x, y, yaw = poses[lo]
    return x, y, yaw


def is_scene_cached(out_dir: Path, expected_frames: int = 0) -> Tuple[bool, int]:
    """Return (ready, n_frames) if manifest.json, ego_motion.npz, and all frame JPEGs exist locally."""
    manifest_path = out_dir / "manifest.json"
    ego_path = out_dir / "ego_motion.npz"
    if not (manifest_path.is_file() and ego_path.is_file()):
        return False, 0
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frames = list(manifest.get("frames") or [])
    except Exception:
        return False, 0
    if not frames:
        return False, 0
    if expected_frames > 0 and len(frames) != expected_frames:
        return False, len(frames)
    for fr in frames:
        imgs = fr.get("imgs") or {}
        if len(imgs) < len(CAMERA_MAP):
            return False, len(frames)
        for rel in imgs.values():
            p = out_dir / rel
            if not (p.is_file() and p.stat().st_size > 0):
                return False, len(frames)
    return True, len(frames)


def process_one_frame(
    out_idx: int,
    src_idx: int,
    img_dir: Path,
    repo_id: str,
    scene_path: str,
    revision: str,
    token: Optional[str],
    session,
    remote_zips: Optional[Dict[str, RemoteStoredZip]],
    quality: int,
) -> Tuple[int, Dict[str, str], int]:
    """Fetch 7 unique KITScenes camera JPEGs for `src_idx` and write 8 calibrated 768x432 JPEGs."""
    imgs_rel: Dict[str, str] = {}
    missing_cams = []
    for m2_cam, ks_cam, zoom in CAMERA_MAP:
        rel = f"img/{out_idx:04d}_{m2_cam}.jpg"
        imgs_rel[m2_cam] = rel
        dst = img_dir.parent / rel
        if not dst.is_file() or dst.stat().st_size == 0:
            missing_cams.append((m2_cam, ks_cam, zoom, dst))

    if not missing_cams:
        return out_idx, imgs_rel, 0

    needed_ks_cams = sorted({ks_cam for _, ks_cam, _, _ in missing_cams})
    fname = f"{src_idx:010d}.jpg"
    loaded_imgs: Dict[str, PILImage.Image] = {}
    nbytes = 0

    for ks_cam in needed_ks_cams:
        if remote_zips is not None and ks_cam in remote_zips:
            raw_data = remote_zips[ks_cam].read_file(fname)
        else:
            url = _resolve_url(repo_id, f"{scene_path}/{ks_cam}/{fname}", revision=revision)
            raw_data = _http_get(url, token=token, timeout=90.0, session=session)
        nbytes += len(raw_data)
        loaded_imgs[ks_cam] = PILImage.open(io.BytesIO(raw_data)).convert("RGB")

    for m2_cam, ks_cam, zoom, dst in missing_cams:
        im = loaded_imgs[ks_cam]
        x0, y0, cw, ch = compute_crop_box(im.width, im.height, zoom=zoom)
        cropped = im.crop((x0, y0, x0 + cw, y0 + ch))
        resized = cropped.resize((TARGET_W, TARGET_H), PILImage.Resampling.LANCZOS)
        tmp = dst.with_suffix(".jpg.part")
        resized.save(tmp, format="JPEG", quality=quality)
        tmp.replace(dst)

    for im in loaded_imgs.values():
        im.close()
    return out_idx, imgs_rel, nbytes


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Download & adapt KITScenes Multimodal scene for METEOR-2 Autoware RViz2")
    ap.add_argument("--repo", default=DEFAULT_REPO_ID, help=f"HF dataset repo (default: {DEFAULT_REPO_ID})")
    ap.add_argument("--scene-path", default=DEFAULT_SCENE_PATH, help=f"Scene path inside repo (default: {DEFAULT_SCENE_PATH})")
    ap.add_argument("--scene-name", default=DEFAULT_SCENE_NAME, help=f"Scene name under --out-dir (default: {DEFAULT_SCENE_NAME})")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_SCENES_DIR,
        help=f"Scenes root directory outside git repo (default: {DEFAULT_SCENES_DIR})",
    )
    ap.add_argument("--stride", type=int, default=2, help="Frame stride (2 = 10 Hz -> 5 Hz native METEOR-2 rate)")
    ap.add_argument("--max-frames", type=int, default=0, help="Limit output frames (0 = all frames at stride)")
    ap.add_argument("--workers", type=int, default=10, help="Concurrent download/resize workers (default: 10)")
    ap.add_argument("--jpeg-quality", type=int, default=90, help="Output 768x432 JPEG quality (default: 90)")
    ap.add_argument("--axle-height", type=float, default=DEFAULT_AXLE_HEIGHT_M, help="Rear-axle vehicle_frame height above road (m)")
    ap.add_argument("--token", default=None, help="Explicit HF token (defaults to HF_TOKEN or ~/.cache/huggingface/token)")
    ap.add_argument("--revision", default="main", help="HF dataset revision (default: main)")
    ap.add_argument("--force", action="store_true", help="Re-check and regenerate manifest/missing frames even if cached")
    args = ap.parse_args(argv)

    scene_uuid = Path(args.scene_path.rstrip("/")).name
    rec_dir: Path = args.out_dir / args.scene_name / scene_uuid

    if not args.force:
        ready, n_cached = is_scene_cached(rec_dir, expected_frames=args.max_frames)
        if ready:
            print(f"[kitscenes] Already cached ({n_cached} frames, 8 cameras each): {rec_dir}", flush=True)
            return 0

    token = find_hf_token(args.token)
    if not token:
        print(
            f"[error] No Hugging Face token found for gated dataset {args.repo}.\n"
            f"Run `hf auth login` (or export HF_TOKEN=...) with an account that accepted the {args.repo} license.",
            file=sys.stderr,
        )
        return 2

    img_dir = rec_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    session = _make_session(pool_size=max(32, args.workers * 4))

    print(f"[kitscenes] Fetching calibration, poses & timestamps from {args.repo}/{args.scene_path} ...", flush=True)
    calib_bytes = _http_get(_resolve_url(args.repo, f"{args.scene_path}/calibration/calib.json", args.revision), token, session=session)
    poses_bytes = _http_get(_resolve_url(args.repo, f"{args.scene_path}/poses.txt", args.revision), token, session=session)
    ts_bytes = _http_get(_resolve_url(args.repo, f"{args.scene_path}/timestamp.reference.txt", args.revision), token, session=session)

    (rec_dir / "calib.raw.json").write_bytes(calib_bytes)
    calib = json.loads(calib_bytes.decode("utf-8"))

    t_ref_veh = calib.get("vehicle_frame", {}).get("T_to_reference")
    t_veh_ref = se3_inv(t_ref_veh) if t_ref_veh is not None else None

    poses_raw = parse_poses_txt(poses_bytes.decode("utf-8"), t_ref_veh=t_ref_veh)
    timestamps = parse_timestamps_txt(ts_bytes.decode("utf-8"))
    if not timestamps:
        raise RuntimeError("timestamp.reference.txt is empty")

    src_indices = list(range(0, len(timestamps), max(1, args.stride)))
    if args.max_frames > 0:
        src_indices = src_indices[: args.max_frames]
    dt = 0.1 * max(1, args.stride)

    unique_ks_cams = sorted({ks_cam for _, ks_cam, _ in CAMERA_MAP})
    remote_zips: Optional[Dict[str, RemoteStoredZip]] = None
    probe_zip_url = _resolve_url(args.repo, f"{args.scene_path}/{unique_ks_cams[0]}.zip", args.revision)
    r_probe = session.head(probe_zip_url, headers={"Authorization": f"Bearer {token}"}, allow_redirects=True, timeout=30)
    if r_probe.status_code == 200:
        print(f"[kitscenes] Detected v2.0.0 per-sensor ZIP archives — indexing {len(unique_ks_cams)} camera ZIPs via HTTP Range ...", flush=True)
        remote_zips = {}
        with ThreadPoolExecutor(max_workers=len(unique_ks_cams)) as zpool:
            zfuts = {
                zpool.submit(
                    RemoteStoredZip,
                    _resolve_url(args.repo, f"{args.scene_path}/{cam}.zip", args.revision),
                    token,
                    session,
                ): cam
                for cam in unique_ks_cams
            }
            for fut in as_completed(zfuts):
                cam = zfuts[fut]
                remote_zips[cam] = fut.result()
                print(
                    f"  [zip] {cam:26s} {len(remote_zips[cam].entries):4d} frames "
                    f"({remote_zips[cam].total_size / (1024 * 1024):6.1f} MB archive)",
                    flush=True,
                )

    cams_out: Dict[str, Any] = {}
    for m2_cam, ks_cam, zoom in CAMERA_MAP:
        entry = calib[ks_cam]
        intr = entry["intrinsics"]
        res = entry["resolution"]
        k_adj = adjust_intrinsics(
            float(intr["focal_length"]),
            float(intr["principal_point_u"]),
            float(intr["principal_point_v"]),
            int(res["width"]),
            int(res["height"]),
            zoom=zoom,
        )
        t_ref_cam = [list(map(float, row)) for row in entry["T_to_reference"]]
        if t_veh_ref is not None:
            t_ego_cam = mat4_mul(t_veh_ref, t_ref_cam)
            t_ego_cam[2][3] += float(args.axle_height)
        else:
            t_ego_cam = t_ref_cam
            t_ego_cam[2][3] += float(DEFAULT_REF_ROAD_HEIGHT_M)
        cams_out[m2_cam] = {
            "K": k_adj,
            "T_ego_cam": t_ego_cam,
            "source_camera": ks_cam,
            "zoom": zoom,
        }

    xyyaw: List[Tuple[float, float, float]] = [
        find_nearest_pose(poses_raw, timestamps[si]) for si in src_indices
    ]

    v0: List[float] = []
    for i in range(len(xyyaw)):
        if len(xyyaw) < 2:
            v0.append(0.0)
            continue
        i0 = max(0, i - 1)
        i1 = min(len(xyyaw) - 1, i + 1)
        dx = xyyaw[i1][0] - xyyaw[i0][0]
        dy = xyyaw[i1][1] - xyyaw[i0][1]
        dist = math.hypot(dx, dy)
        hx, hy = math.cos(xyyaw[i][2]), math.sin(xyyaw[i][2])
        sign = 1.0 if (dx * hx + dy * hy) >= 0.0 else -1.0
        v0.append(sign * dist / ((i1 - i0) * dt))

    acc: List[float] = [0.0]
    for i in range(1, len(v0)):
        acc.append((v0[i] - v0[i - 1]) / dt)

    write_ego_motion_npz(rec_dir / "ego_motion.npz", xyyaw, v0, acc)
    print(
        f"[kitscenes] {len(src_indices)} frames @ {1.0/dt:.1f} Hz "
        f"(speed {min(v0):.1f}..{max(v0):.1f} m/s) -> {rec_dir}",
        flush=True,
    )

    t0 = time.monotonic()
    frame_entries: List[Optional[Dict[str, Any]]] = [None] * len(src_indices)
    total_dl = 0
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                process_one_frame,
                out_idx,
                src_idx,
                img_dir,
                args.repo,
                args.scene_path,
                args.revision,
                token,
                session,
                remote_zips,
                args.jpeg_quality,
            ): (out_idx, src_idx)
            for out_idx, src_idx in enumerate(src_indices)
        }
        for fut in as_completed(futs):
            out_idx, imgs_rel, nb = fut.result()
            total_dl += nb
            done += 1
            frame_entries[out_idx] = {
                "frame": out_idx,
                "source_frame": src_indices[out_idx],
                "timestamp": timestamps[src_indices[out_idx]],
                "imgs": imgs_rel,
            }
            if done % 15 == 0 or done == len(src_indices):
                elapsed = max(0.1, time.monotonic() - t0)
                mb = total_dl / (1024 * 1024)
                print(
                    f"  [kitscenes] {done:3d}/{len(src_indices)} frames ready "
                    f"({mb:.1f} MB fetched in {elapsed:.1f}s, {mb/elapsed:.1f} MB/s)",
                    flush=True,
                )

    manifest = {
        "scene": f"{args.scene_name}_{scene_uuid[:8]}",
        "source": f"{args.repo}/{args.scene_path}",
        "fps": 1.0 / dt,
        "dt": dt,
        "img_hw": [TARGET_H, TARGET_W],
        "cams": cams_out,
        "frames": frame_entries,
    }
    (rec_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[kitscenes] Done! Ready for run_demo.sh at {rec_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
