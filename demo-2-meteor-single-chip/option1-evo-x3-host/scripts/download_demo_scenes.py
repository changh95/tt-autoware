#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download driving scenes from AutowareFoundation/meteor-demo-scenes (tag v1.0: 5 Hz, 768x432).

Runs with Python 3 standard library only (optionally uses requests if installed) — zero extra
dependencies required. Pinned to tag `v1.0` because the dataset's `main` branch moved to
10 Hz / 1280x720 whereas METEOR-2 v1.0 benchmarks and demo scenes use `v1.0` (5 Hz, 768x432).

Datasets are stored outside the git repository (default: ~/data/tt-autoware/meteor2-scenes).

Examples:
    # Download both validation-day TIER IV demo scenes (~210 MB total):
    ./scripts/download_demo_scenes.py --scenes valday arterial_day

    # Include optional lidar_bev/*.npz rasters for faint grey LiDAR context in RViz2:
    ./scripts/download_demo_scenes.py --scenes valday arterial_day --include-lidar

    # Quick partial smoke download (first 30 frames = 6 s):
    ./scripts/download_demo_scenes.py --scenes valday --max-frames 30
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

REPO_ID = "AutowareFoundation/meteor-demo-scenes"
DEFAULT_REVISION = "v1.0"
AVAILABLE_SCENES = ("valday", "arterial_day", "valcurve", "fast", "highway_day", "mountain_day")
DEFAULT_OUT_DIR = Path(os.environ.get("METEOR2_SCENES_DIR", str(Path.home() / "data" / "tt-autoware" / "meteor2-scenes")))
_TLS = threading.local()


def _session():
    if requests is None:
        return None
    sess = getattr(_TLS, "sess", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "tt-autoware-meteor2-bos-a0/1.0"})
        _TLS.sess = sess
    return sess


def _quote_path(repo_path: str) -> str:
    return "/".join(urllib.parse.quote(part, safe="") for part in repo_path.split("/"))


def _http_get_bytes(url: str, timeout: float = 30.0, retries: int = 4) -> bytes:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            sess = _session()
            if sess is not None:
                r = sess.get(url, timeout=timeout)
                r.raise_for_status()
                return r.content
            req = urllib.request.Request(url, headers={"User-Agent": "tt-autoware-meteor2-bos-a0/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # pragma: no cover - network retries
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
    assert last_err is not None
    raise last_err


def _download_file(url: str, dst: Path, timeout: float = 60.0) -> Tuple[str, int, bool]:
    if dst.is_file() and dst.stat().st_size > 0:
        return str(dst), dst.stat().st_size, True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    data = _http_get_bytes(url, timeout=timeout)
    tmp.write_bytes(data)
    tmp.replace(dst)
    return str(dst), len(data), False


def list_tree(repo_path: str, revision: str) -> List[Dict]:
    q = _quote_path(repo_path) if repo_path else ""
    url = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{urllib.parse.quote(revision, safe='')}"
    if q:
        url = f"{url}/{q}"
    return json.loads(_http_get_bytes(url, timeout=30.0).decode("utf-8"))


def resolve_url(repo_path: str, revision: str) -> str:
    return (
        f"https://huggingface.co/datasets/{REPO_ID}/resolve/"
        f"{urllib.parse.quote(revision, safe='')}/{_quote_path(repo_path)}"
    )


def download_scene(
    scene: str,
    out_dir: Path,
    *,
    revision: str = DEFAULT_REVISION,
    max_frames: int = 0,
    include_lidar: bool = False,
    workers: int = 8,
) -> Path:
    print(f"[download] Inspecting {REPO_ID}@{revision}/{scene} ...", flush=True)
    entries = list_tree(scene, revision)
    subdirs = [e["path"] for e in entries if e.get("type") == "directory"]
    if not subdirs:
        raise RuntimeError(f"No scene recording directory found under {scene}@{revision}")

    for e in entries:
        if e.get("type") == "file" and e["path"].endswith("scenes.txt"):
            _download_file(resolve_url(e["path"], revision), out_dir / e["path"])

    rec_repo_path = subdirs[0]
    rec_local = out_dir / rec_repo_path
    rec_local.mkdir(parents=True, exist_ok=True)

    manifest_repo = f"{rec_repo_path}/manifest.json"
    ego_repo = f"{rec_repo_path}/ego_motion.npz"
    manifest_local = out_dir / manifest_repo
    ego_local = out_dir / ego_repo

    _download_file(resolve_url(manifest_repo, revision), manifest_local)
    _download_file(resolve_url(ego_repo, revision), ego_local)

    manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
    frames = list(manifest.get("frames") or [])
    if max_frames > 0:
        frames = frames[:max_frames]
        clipped = dict(manifest)
        clipped["frames"] = frames
        manifest_local.write_text(json.dumps(clipped), encoding="utf-8")

    tasks: List[Tuple[str, Path]] = []
    for fr in frames:
        for rel in (fr.get("imgs") or {}).values():
            repo_f = f"{rec_repo_path}/{rel}"
            tasks.append((resolve_url(repo_f, revision), rec_local / rel))
        if include_lidar and fr.get("lidar_bev"):
            rel = fr["lidar_bev"]
            repo_f = f"{rec_repo_path}/{rel}"
            tasks.append((resolve_url(repo_f, revision), rec_local / rel))

    print(
        f"[download] {scene} ({rec_local.name}): {len(frames)} frames, {len(tasks)} files "
        f"-> {rec_local} (workers={workers})",
        flush=True,
    )

    done = 0
    skipped = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_download_file, url, dst) for url, dst in tasks]
        for fut in as_completed(futs):
            _, nbytes, was_cached = fut.result()
            done += 1
            total_bytes += nbytes
            if was_cached:
                skipped += 1
            if done % 100 == 0 or done == len(tasks):
                mb = total_bytes / (1024 * 1024)
                print(
                    f"  [{scene}] {done}/{len(tasks)} files ({mb:.1f} MB, cached={skipped})",
                    flush=True,
                )

    print(f"[download] Done: {scene} ready at {rec_local}", flush=True)
    return rec_local


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Download AutowareFoundation/meteor-demo-scenes (v1.0)")
    ap.add_argument(
        "--scenes",
        nargs="+",
        default=["valday", "arterial_day"],
        choices=AVAILABLE_SCENES,
        help=f"Scenes to download (choices: {', '.join(AVAILABLE_SCENES)}; default: valday arterial_day)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory outside git repo (default: {DEFAULT_OUT_DIR})",
    )
    ap.add_argument("--revision", default=DEFAULT_REVISION, help="HF dataset git tag/revision (default: v1.0)")
    ap.add_argument("--max-frames", type=int, default=0, help="Download only first N frames (0 = full scene)")
    ap.add_argument("--include-lidar", action="store_true", help="Also download optional lidar_bev/*.npz files")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent HTTP download threads (default: 8)")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sc in args.scenes:
        download_scene(
            sc,
            args.out_dir,
            revision=args.revision,
            max_frames=args.max_frames,
            include_lidar=args.include_lidar,
            workers=args.workers,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
