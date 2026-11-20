#!/usr/bin/env python3
"""Build a realistic 2-sweep LiDAR cloud for the CenterPoint server benchmark (points.format=bin).

    python3 scripts/tt/make_cp_cloud.py --root "$TTAW_DATA/pandaset" --seq 019 --frame 40 \
        --out "$TTAW_HOME/run/cp_cloud/pandaset_019_f40_2sweep.bin"
    scripts/tt/ttserve.sh smoke centerpoint base -n 20 --bin "$TTAW_HOME/run/cp_cloud/pandaset_019_f40_2sweep.bin"

Why this exists: the changh95/centerpoint-p150 package ships one 48,048-point sample cloud (test_pcd.npz, a single
sweep). The 213,007-point 2-sweep PandaSet frame of its model card is built by a script that needs the authors' private
research data (code/scripts/make_samples.py --research ...), so it cannot be rebuilt from the package. This tool builds
the same kind of input from the PandaSet subset that scripts/data/pandaset_extract.py wrote under $TTAW_DATA/pandaset.

What it does (Autoware's densified-cloud contract, "a column named time_lag marks an already densified cloud"):
  * frame N and frame N-1 of the sequence, Pandar64 returns only by default (--sensor 0; "both" adds the forward
    PandarGT solid-state unit), read WITHOUT unpickling (pandaset_inspect.load_cloud cuts the float64 buffers out of the
    pickle opcode stream with pickletools.genops; nothing is constructed, no code runs);
  * PandaSet stores the points in the world frame: both sweeps are moved into the lidar-pose frame of frame N
    (p = R_N^T (p_world - t_N)); that frame sits close to the ground (RANSAC ground plane about -0.2 .. -0.3 m), i.e.
    it plays the role of Autoware's base_link;
  * rows (x, y, z, time_lag) as little-endian float32: time_lag = 0 for frame N, t_N - t_(N-1) (about 0.1 s) for frame N-1;
    non-finite rows and rows at exactly (0, 0, 0) are dropped (the server drops them too);
  * writes OUT (raw rows, send it with fields x,y,z,time_lag) and OUT.json (counts, hashes, provenance).

PandaSet licence: CC BY 4.0 plus the PandaSet Dataset Terms; the output is derived data, keep it outside the repository.
Needs numpy (any python3; not pandas). Reads data, executes nothing from it.
"""
import argparse
import hashlib
import json
import sys
from importlib import util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _inspect_module():
    path = HERE.parent / "data" / "pandaset_inspect.py"
    sys.dont_write_bytecode = True        # keep scripts/data/__pycache__/ from appearing as a side effect of this import
    spec = util.spec_from_file_location("pandaset_inspect", path)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # only defines functions; main() is guarded by __name__
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="the PandaSet subset ($TTAW_DATA/pandaset)")
    ap.add_argument("--seq", default="019")
    ap.add_argument("--frame", type=int, default=40, help="current frame N; frame N-1 is the previous sweep")
    ap.add_argument("--sensor", choices=("0", "1", "both"), default="0",
                    help="0 = Pandar64 spinning (default), 1 = PandarGT forward solid-state, both = every return")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pi = _inspect_module()

    base = a.root / a.seq / "lidar"
    poses = json.loads((base / "poses.json").read_text())
    stamps = json.loads((base / "timestamps.json").read_text())
    n, p = a.frame, a.frame - 1
    if p < 0:
        sys.exit("--frame must be >= 1")
    Rn, tn = pi.pose(poses[n])

    parts, per_sweep = [], []
    for idx in (n, p):
        f64, d = pi.load_cloud(str(base / f"{idx:02d}.pkl.gz"))
        keep = np.ones(f64.shape[1], bool) if a.sensor == "both" else (d == int(a.sensor))
        xyz_world = f64[:3].T[keep]
        xyz = ((xyz_world - tn) @ Rn).astype(np.float32)          # lidar-pose frame of frame N
        good = np.isfinite(xyz).all(axis=1) & (np.abs(xyz).sum(axis=1) > 0)
        xyz = xyz[good]
        lag = np.float32(0.0 if idx == n else stamps[n] - stamps[idx])
        rows = np.empty((len(xyz), 4), "<f4")
        rows[:, :3] = xyz
        rows[:, 3] = lag
        parts.append(rows)
        per_sweep.append({"frame": idx, "points_in_file": int(f64.shape[1]), "points_kept": int(len(xyz)),
                          "time_lag_s": float(lag)})
    cloud = np.ascontiguousarray(np.concatenate(parts, 0), dtype="<f4")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(cloud.tobytes())
    r = np.hypot(cloud[:, 0], cloud[:, 1])
    meta = {"source": "PandaSet (CC BY 4.0 + PandaSet Dataset Terms)", "sequence": a.seq, "frame": n, "sensor": a.sensor,
            "format": "raw little-endian float32 rows, fields x,y,z,time_lag", "fields": ["x", "y", "z", "time_lag"],
            "num_points": int(len(cloud)), "sweeps": per_sweep, "bytes": int(cloud.nbytes),
            "sha256": hashlib.sha256(cloud.tobytes()).hexdigest(),
            "xyz_min": [float(v) for v in cloud[:, :3].min(0)], "xyz_max": [float(v) for v in cloud[:, :3].max(0)],
            "range_xy_p50_p99_max": [float(np.percentile(r, 50)), float(np.percentile(r, 99)), float(r.max())],
            "frame_note": "lidar-pose frame of frame N (ground plane about -0.2..-0.3 m), standing in for base_link"}
    Path(str(a.out) + ".json").write_text(json.dumps(meta, indent=1))
    print(f"{a.out}: {meta['num_points']} points ({', '.join(str(s['points_kept']) for s in per_sweep)} per sweep), "
          f"{meta['bytes'] / 1e6:.1f} MB, sha256 {meta['sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
