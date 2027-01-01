# SPDX-License-Identifier: Apache-2.0
"""Request -> network inputs of METEOR 2 (numpy + OpenCV + optional native C helper; no device).

- ``images``: the eight cameras (``reference.config.CAMERAS``), raw RGB frames of any size with the network's aspect
  ratio 16:9; each is brought to 1152 x 648 the way tier4/METEOR's pipeline does (``bevlane/dataset.py``): the 0..1
  float image resized with ``cv2.INTER_CUBIC`` when enlarging (``INTER_AREA`` when shrinking), rounded and clipped to
  uint8; its intrinsics rows 0 and 1 scaled by the same factor;
- ``calibration``: per camera ``intrinsics`` (of the image as sent) and ``T_ref_from_camera`` (camera optical frame
  -> ego / base_link); T_cam_ego = inv(float32 T_ref_from_camera) as upstream. The NPU form ignores them (its rig is
  in the weights); the Gather form needs them;
- ``ego_speed`` (m/s, the graph's v0), ``acc`` (m/s^2, past samples only), ``ego_hist`` [32] (8 rows x (speed / 10,
  acceleration / 3, yaw rate / 0.5, curvature / 0.1), newest first) and ``route`` [13] (6 points / 10 + flag), as
  the caller computes them (tt-autoware ``scripts/autoware/meteor2_lib.py``); absent ones are zeros, as the model
  card allows ("rows without history are zeros", "all zeros = no route").

Wave 5 host optimization:
- Single-barrier fused per-camera pipeline (decode -> resize into canvas -> SSSE3 space-to-depth in one worker task,
  eliminating the inter-stage ``pool.map`` straggler barrier and keeping decoded pixels cache-hot).
- Largest-file-first task submission so straggler cameras start first on the pool.
- Per-thread reusable decode scratch buffer (``threading.local``) for zero per-frame 1 MB ``mmap``/page-fault overhead.
- Calibration parsing + batched ``np.linalg.inv`` on ``[8, 4, 4]`` runs on the main thread overlapped behind the
  camera worker pool (~0.00 ms effective wall-clock cost).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .. import io as tio
from ..reference import config as C
from . import _fast_native as _nat
from . import fastio

__all__ = ["Meteor2Frame", "prepare_request", "resize_camera", "ego_vector", "load_cameras_parallel"]

_CAMERA_KEYS = ("intrinsics", "T_ref_from_camera", "extrinsics", "distortion", "timestamp_s")
_ALLOWED_MAPPING_KEYS = {"camera", "data", "format", "image", "path", *_CAMERA_KEYS}
_DECODE_TLS = threading.local()
_CV2_MOD: Any = False


def _cv2():
    global _CV2_MOD
    if _CV2_MOD is False:
        try:
            import cv2

            _CV2_MOD = cv2
        except ImportError:
            _CV2_MOD = None
    return _CV2_MOD


@dataclass
class Meteor2Frame:
    img: np.ndarray                     # uint8 [1, 1, 8*327*579, 12] (the device input)
    K: Optional[np.ndarray]             # [8, 3, 3] at 1152 x 648 (None without calibration)
    T_cam_ego: Optional[np.ndarray]     # [8, 4, 4]
    v0: float
    acc: float
    ego_hist: np.ndarray                # [32]
    route: np.ndarray                   # [13]
    meta: Dict[str, Any] = field(default_factory=dict)


def resize_camera(img: np.ndarray, mode: str = "fast", dst: np.ndarray = None) -> np.ndarray:
    """RGB uint8 [h, w, 3] -> [648, 1152, 3] (unchanged when already that size). ``exact``: upstream's rule on the 0..1
    float image (``cv2.INTER_CUBIC`` when enlarging, ``INTER_AREA`` when shrinking), rounded to the graph's uint8
    input (4.1 ms per 768x432 camera here); ``fast``: the same interpolation on the uint8 image (OpenCV's fixed-point
    path, 0.2 ms), which differs from ``exact`` by 1 grey level on 0.016 % of the pixels of the TIER IV demo frames.
    ``dst``: a [648, 1152, 3] uint8 view to write into (a camera canvas, :func:`tt.model.s2d_canvas`)."""
    h, w = img.shape[:2]
    if (h, w) == (C.IMG_H, C.IMG_W):
        if dst is not None:
            dst[...] = img
            return dst
        if img.dtype == np.uint8 and img.flags.c_contiguous:
            return img
        return np.ascontiguousarray(img, np.uint8)
    if abs(C.IMG_W / w - C.IMG_H / h) > 1e-6:
        raise tio.InputError(f"camera image {w}x{h} does not scale uniformly to {C.IMG_W}x{C.IMG_H} (16:9)")
    cv2 = _cv2()
    if cv2 is None:
        import cv2  # pragma: no cover - let standard ImportError propagate

    interp = cv2.INTER_CUBIC if w < C.IMG_W else cv2.INTER_AREA
    if mode == "fast":
        src = img if (img.dtype == np.uint8 and img.flags.c_contiguous) else np.ascontiguousarray(img, np.uint8)
        if dst is not None:
            cv2.resize(src, (C.IMG_W, C.IMG_H), dst=dst, interpolation=interp)
            return dst
        return cv2.resize(src, (C.IMG_W, C.IMG_H), interpolation=interp)
    f = cv2.resize(img.astype(np.float32) / np.float32(255.0), (C.IMG_W, C.IMG_H), interpolation=interp)
    out = np.clip(np.rint(f * np.float32(255.0)), 0, 255).astype(np.uint8)
    if dst is not None:
        dst[...] = out
        return dst
    return out


def ego_vector(value: Any, n: int, name: str) -> np.ndarray:
    if value is None:
        return np.zeros(n, np.float32)
    try:
        a = np.asarray(value, np.float32).reshape(-1)
    except (TypeError, ValueError):
        raise tio.InputError(f"{name} must be {n} numbers") from None
    if a.size != n or not np.all(np.isfinite(a)):
        raise tio.InputError(f"{name} must be {n} finite numbers, got {a.size}")
    return a


def _scalar(value: Any, name: str, default: Optional[float] = None) -> float:
    if value is None:
        if default is None:
            raise tio.InputError(f"this model needs {name!r}")
        return float(default)
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise tio.InputError(f"{name} must be a number, got {value!r}") from None
    if not np.isfinite(v):
        raise tio.InputError(f"{name} must be finite")
    return v


def _tls_scratch(min_bytes: int = 768 * 432 * 3) -> np.ndarray:
    buf = getattr(_DECODE_TLS, "buf", None)
    if buf is None or buf.nbytes < min_bytes:
        buf = np.empty(min_bytes, np.uint8)
        _DECODE_TLS.buf = buf
    return buf


def _normalize_entries(images: Any) -> List[Tuple[str, Any, Any, Any]]:
    """Extract & validate camera names and inline calibration without decoding image pixels yet.
    Returns ``[(cam_name, img_spec, inline_K, inline_T), ...]`` ordered by ``C.CAMERAS``."""
    if isinstance(images, Mapping) and not ({"camera", "image", "path", "data"} & set(images)):
        raw_entries = [(str(k), v) for k, v in images.items()]
    else:
        raw_entries = [(None, v) for v in (list(images) if isinstance(images, (list, tuple)) else [images])]

    parsed: List[Tuple[str, Any, Any, Any]] = []
    for key_name, src in raw_entries:
        if isinstance(src, tio.CameraImage):
            parsed.append((src.name, src, src.intrinsics, src.T_ref_from_camera))
        elif isinstance(src, Mapping):
            cam_name = str(src.get("camera") or key_name or "")
            if not cam_name:
                raise tio.InputError("every camera needs a 'camera' name")
            if "data" not in src and src.get("image", src.get("path")) is None:
                raise tio.InputError(f"camera {cam_name!r}: no 'image', 'path' or 'data'")
            unknown = sorted(set(src) - _ALLOWED_MAPPING_KEYS)
            if unknown:
                raise tio.InputError(f"camera {cam_name!r}: unknown keys {unknown}")
            parsed.append((
                cam_name,
                src,
                src.get("intrinsics"),
                src.get("T_ref_from_camera", src.get("extrinsics")),
            ))
        else:
            if not key_name:
                raise tio.InputError("an image without a camera name: pass {'camera': name, 'image': ...} or a "
                                     "{name: image} mapping")
            parsed.append((str(key_name), src, None, None))

    names = [p[0] for p in parsed]
    missing = [n for n in C.CAMERAS if n not in names]
    extra = [n for n in names if n not in C.CAMERAS]
    if missing or extra or len(set(names)) != len(names):
        raise tio.InputError(f"cameras must be exactly {list(C.CAMERAS)} once each; missing {missing}, "
                             f"unexpected {extra}")
    by = {p[0]: p for p in parsed}
    return [by[n] for n in C.CAMERAS]


def _decode_entry_image(cam_name: str, src: Any, *, use_tls_scratch: bool) -> np.ndarray:
    """Decode only the RGB uint8 image of one normalized camera entry."""
    if isinstance(src, tio.CameraImage):
        return src.image
    scratch = _tls_scratch() if use_tls_scratch else None
    if isinstance(src, Mapping):
        if "data" in src:
            raw = fastio.fast_b64decode(src.get("data"), field=f"{cam_name}.data")
            img = fastio.fast_decode_image(raw, fmt=str(src.get("format") or "auto"), dst=scratch)
        else:
            img = fastio.fast_load_image(src.get("image", src.get("path")), dst=scratch)
    else:
        img = fastio.fast_load_image(src, dst=scratch)
    if use_tls_scratch:
        cur = getattr(_DECODE_TLS, "buf", None)
        if cur is None or img.nbytes > cur.nbytes:
            # Grow private TLS scratch (never alias caller-owned arrays) so larger resolutions reuse memory next frame.
            _DECODE_TLS.buf = np.empty(img.nbytes, np.uint8)
    return img


def _file_size_hint(src: Any) -> int:
    """Best-effort file size for largest-first scheduling (0 for non-file inputs)."""
    p = None
    if isinstance(src, (str, Path)):
        p = src
    elif isinstance(src, Mapping) and "data" not in src:
        cand = src.get("image", src.get("path"))
        if isinstance(cand, (str, Path)):
            p = cand
    if p is not None:
        try:
            return os.stat(p).st_size
        except OSError:
            return 0
    return 0


def _parse_rig_calibration(
    ordered: List[Tuple[str, Any, Any, Any]],
    calib: Optional[Mapping[str, Any]],
    need_calibration: bool,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Parse & validate K [8, 3, 3] (unscaled, float32) and T_cam_ego [8, 4, 4] (float32, batched inv).
    Matches ``ttaw.io._with_calibration`` + ``prepare_request`` validation and fp32 values bit-for-bit."""
    cams_cal = (calib or {}).get("cameras") or {}
    ks: List[Optional[np.ndarray]] = []
    ts: List[Optional[np.ndarray]] = []
    for name, _, k_in, t_in in ordered:
        cal = cams_cal.get(name) or {}
        k = k_in if k_in is not None else cal.get("intrinsics")
        t = t_in if t_in is not None else cal.get("T_ref_from_camera", cal.get("extrinsics"))
        if need_calibration and (k is None or t is None):
            raise tio.InputError(f"camera {name!r} needs 'intrinsics' and 'T_ref_from_camera' (inline or in calibration)")
        ks.append(None if k is None else tio.parse_intrinsics(k, field=f"{name}.intrinsics"))
        ts.append(None if t is None else tio.parse_transform(t, field=f"{name}.T_ref_from_camera"))
    if all(k is not None and t is not None for k, t in zip(ks, ts)):
        K = np.empty((C.N_CAM, 3, 3), np.float32)
        T_ref = np.empty((C.N_CAM, 4, 4), np.float32)
        for i in range(C.N_CAM):
            K[i] = np.asarray(ks[i], np.float32)
            T_ref[i] = np.asarray(ts[i], np.float32)
        T = np.linalg.inv(T_ref).astype(np.float32)
        return K, T
    if need_calibration:
        raise tio.InputError("the gather form needs intrinsics and T_ref_from_camera for every camera")
    return None, None


def load_cameras_parallel(images: Any, calibration: Any, need_calibration: bool, calib_dir=None, pool=None) -> list:
    """``ttaw.io.load_cameras`` with the per-camera decoding (file / bytes / base64 -> RGB) on ``pool``; the same
    checks and camera order. CameraImage entries (the server's decoded request) pass through unchanged."""
    if pool is None or images is None:
        return tio.load_cameras(images, calibration, order=C.CAMERAS, require_calibration=need_calibration,
                                calib_dir=calib_dir)
    calib = tio.resolve_calibration(calibration, calib_dir) if calibration is not None else None
    if isinstance(images, Mapping) and not ({"camera", "image", "path", "data"} & set(images)):
        entries = [(str(k), v) for k, v in images.items()]
    else:
        entries = [(None, v) for v in (list(images) if isinstance(images, (list, tuple)) else [images])]
    cams = list(pool.map(lambda kv: tio.load_camera(kv[1], name=kv[0], calibration=calib,
                                                    require_calibration=need_calibration), entries))
    names = [c.name for c in cams]
    missing = [n for n in C.CAMERAS if n not in names]
    extra = [n for n in names if n not in C.CAMERAS]
    if missing or extra or len(set(names)) != len(names):
        raise tio.InputError(f"cameras must be exactly {list(C.CAMERAS)} once each; missing {missing}, "
                             f"unexpected {extra}")
    by = {c.name: c for c in cams}
    return [by[n] for n in C.CAMERAS]


def prepare_request(images: Any, calibration: Optional[Mapping[str, Any]], *, ego_speed: Any, acc: Any = None,
                    ego_hist: Any = None, route: Any = None, need_calibration: bool = True, buffer=None, pool=None,
                    calib_dir=None, resize: str = "fast", canvases=None) -> Meteor2Frame:
    """``canvases``: 8 reusable camera canvases (:func:`tt.model.s2d_canvas`): each camera is decoded, resized straight
    into its canvas, and cut into 2x2 space-to-depth blocks inside a single per-camera worker task (no inter-stage
    barrier), while calibration parsing and batched matrix inversion overlap on the main thread."""
    from ..tt.model import S2D_H, S2D_W, s2d_camera_u8, s2d_from_canvas

    v0 = _scalar(ego_speed, "ego_speed")
    a = _scalar(acc, "acc", 0.0)
    hist = ego_vector(ego_hist, C.EGO_HIST, "ego_hist")
    rt = ego_vector(route, C.ROUTE, "route")
    if images is None:
        raise tio.InputError("this model takes the eight camera images 'images'")

    calib = tio.resolve_calibration(calibration, calib_dir) if calibration is not None else None
    ordered = _normalize_entries(images)

    if buffer is None:
        buffer = np.empty((1, 1, C.N_CAM * S2D_H * S2D_W, 12), np.uint8)
    per = buffer.reshape(C.N_CAM, S2D_H, S2D_W, 12)

    def one(i: int) -> Tuple[int, int]:
        cam_name, src, _, _ = ordered[i]
        img = _decode_entry_image(cam_name, src, use_tls_scratch=True)
        hw = (int(img.shape[0]), int(img.shape[1]))
        if canvases is not None:
            canvas = canvases[i]
            resize_camera(img, resize, dst=canvas[3:3 + C.IMG_H, 3:3 + C.IMG_W])
            if _nat.s2d_from_canvas_u8(canvas, per[i]) is None:
                s2d_from_canvas(canvas, per[i])
        else:
            s2d_camera_u8(resize_camera(img, resize), per[i])
        return hw

    if pool is not None:
        # Submit largest files first so straggler PNGs/JPEGs start immediately at t~0.
        order_idx = sorted(range(C.N_CAM), key=lambda i: _file_size_hint(ordered[i][1]), reverse=True)
        futs: List[Any] = [None] * C.N_CAM
        for i in order_idx:
            futs[i] = pool.submit(one, i)
        # Overlap calibration parsing + batched 4x4 inversion on the main thread while workers decode/resize/S2D!
        K, T = _parse_rig_calibration(ordered, calib, need_calibration)
        sizes = [f.result() for f in futs]
    else:
        sizes = [one(i) for i in range(C.N_CAM)]
        K, T = _parse_rig_calibration(ordered, calib, need_calibration)

    if K is not None:
        for i in range(C.N_CAM):
            s = np.float32(C.IMG_W / sizes[i][1])
            K[i, :2] *= s

    return Meteor2Frame(buffer, K, T, v0, a, hist, rt, {"cameras": [p[0] for p in ordered],
                                                       "input_hw": sorted(set(sizes))})
