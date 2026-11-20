#!/usr/bin/env python3
"""Measure the PandaSet facts the Phase 3 converter depends on, WITHOUT unpickling anything.

  python3 -I scripts/data/pandaset_inspect.py --root "$TTAW_DATA/pandaset" --seq 019 090 [--frames 0 40 79]

Needs numpy (any venv; not pandas). The lidar *.pkl.gz are pickled pandas DataFrames. Instead of loading them,
the raw float64/int64 array buffers are cut out of the opcode stream with pickletools.genops (no object is ever
constructed, no code runs). Run scripts/data/scan_pickles.sh first; this tool then asserts the exact block layout
it relies on and aborts if a file deviates (two big buffers: float64 (5, N) = x y z i t, int64 (N) = d).

Prints, per sequence and frame: points per sensor id (d=0 Pandar64 spinning, d=1 PandarGT forward solid-state),
intensity range, per-point time span vs timestamps.json, and a RANSAC ground plane in the lidar-pose frame
(points are stored in the world frame: p_sensor = R^T (p_world - t) with the pose of lidar/poses.json).
Then, from camera/*/poses.json and lidar/poses.json only: each camera's optical axes and position in the
lidar-pose frame, and how much that drifts over the sequence.
"""
import argparse
import gzip
import io
import json
import math
import os
import pickletools

import numpy as np

COLUMNS = ["x", "y", "z", "i", "t", "d"]
CAMERAS = ("front_camera", "front_left_camera", "front_right_camera", "left_camera", "right_camera", "back_camera")


def load_cloud(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    blobs, strings = [], []
    for op, arg, _pos in pickletools.genops(io.BytesIO(data)):
        if op.name in ("BINBYTES", "BINBYTES8") and len(arg) > 1000:
            blobs.append(arg)
        elif op.name in ("BINUNICODE", "SHORT_BINUNICODE"):
            strings.append(arg)
    cols = [s for s in strings if s in COLUMNS]
    if len(blobs) != 2 or cols[:6] != COLUMNS or len(blobs[0]) != 5 * len(blobs[1]):
        raise SystemExit(f"{path}: unexpected pickle layout ({len(blobs)} buffers, columns {cols[:6]}); aborting")
    n = len(blobs[1]) // 8
    f64 = np.frombuffer(blobs[0], "<f8").reshape(5, n)
    return f64, np.frombuffer(blobs[1], "<i8")


def rot(q):                                                    # q = (w, x, y, z)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose(p):
    return rot([p["heading"][k] for k in "wxyz"]), np.array([p["position"][k] for k in "xyz"])


def ground_plane(S, rng):
    r = np.hypot(S[:, 0], S[:, 1])
    cand = S[(r > 4) & (r < 25) & (S[:, 2] < 1.0)]
    best = (0, None)
    for _ in range(400):
        a, b, c = cand[rng.integers(0, len(cand), 3)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        n = n if n[2] >= 0 else -n
        if n[2] < 0.9:
            continue
        inl = int((np.abs((cand - a) @ n) < 0.1).sum())
        if inl > best[0]:
            best = (inl, (a @ n, math.degrees(math.acos(n[2]))))
    return best[0], len(cand), best[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--frames", nargs="+", type=int, default=[0, 20, 40, 60, 79])
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    heights = []
    for seq in a.seq:
        base = os.path.join(a.root, seq)
        lidar_poses = json.load(open(os.path.join(base, "lidar", "poses.json")))
        ts = json.load(open(os.path.join(base, "lidar", "timestamps.json")))
        print(f"== sequence {seq}")
        for fr in a.frames:
            f64, d = load_cloud(os.path.join(base, "lidar", f"{fr:02d}.pkl.gz"))
            x, y, z, i, t = f64
            Rl, Tl = pose(lidar_poses[fr])
            per_d = {int(k): int(v) for k, v in zip(*np.unique(d, return_counts=True))}
            print(f" frame {fr:2d}: {f64.shape[1]} points {per_d}; intensity {i.min():.0f}..{i.max():.0f} "
                  f"(integer-valued: {bool(np.all(i == np.round(i)))}); point time {t.min() - ts[fr]:+.3f}..{t.max() - ts[fr]:+.3f} s "
                  f"around timestamps.json")
            S = (f64[:3].T[d == 0] - Tl) @ Rl
            inl, n, plane = ground_plane(S, rng)
            heights.append(plane[0])
            print(f"           Pandar64 ground plane (RANSAC, r 4..25 m): {inl}/{n} inliers, plane at {plane[0]:+.3f} m "
                  f"along z of the pose frame, tilt {plane[1]:.2f} deg; forward share of d=1: "
                  f"{float(np.mean(((f64[:3].T[d == 1] - Tl) @ Rl)[:, 1] > 0)):.2f}")
        print(" cameras in the lidar-pose frame (optical axes x,y,z as columns; position; drift over the sequence):")
        for cam in CAMERAS:
            cp = json.load(open(os.path.join(base, "camera", cam, "poses.json")))
            out = []
            for fr in (0, len(cp) - 1):
                Rl, Tl = pose(lidar_poses[fr])
                Rc, Tc = pose(cp[fr])
                out.append((Rl.T @ Rc, Rl.T @ (Tc - Tl)))
            axes = np.round(out[0][0], 2)
            print(f"  {cam:18s} x={axes[:, 0].tolist()} y={axes[:, 1].tolist()} z={axes[:, 2].tolist()} "
                  f"pos={np.round(out[0][1], 2).tolist()} drift_rot={np.abs(out[0][0] - out[1][0]).max():.3f} "
                  f"drift_pos={np.linalg.norm(out[0][1] - out[1][1]):.2f} m")
    print(f"ground plane offset over {len(heights)} frames: median {np.median(heights):+.3f} m, "
          f"min {min(heights):+.3f}, max {max(heights):+.3f}")


if __name__ == "__main__":
    main()
