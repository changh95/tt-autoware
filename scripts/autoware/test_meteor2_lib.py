#!/usr/bin/env python3
"""test_meteor2_lib.py - checks of meteor2_lib.py (METEOR 2 inputs and outputs). No ROS, no chip, no network.

  python3 -B scripts/autoware/test_meteor2_lib.py        numpy only; the cv2 check is skipped without cv2, the demo
                                                          scene check without ~/data/tt-autoware/meteor-demo-scenes
Prints "test_meteor2_lib: N checks passed" or the first failure (exit 1).
"""
from __future__ import annotations

import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meteor2_lib as M2  # noqa: E402

N = 0


def check(cond, what):
    global N
    if not cond:
        print(f"FAIL: {what}")
        sys.exit(1)
    N += 1


def close(a, b, tol=1e-6):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol)


def straight(n=60, v=10.0, dt=0.2, yaw=0.0, x0=100.0, y0=-50.0):
    """Poses (x, y, yaw) of a car driving straight at v along heading yaw."""
    t = np.arange(n) * dt
    return np.stack([x0 + v * t * math.cos(yaw), y0 + v * t * math.sin(yaw), np.full(n, yaw)], 1)


def circle(n=60, v=10.0, dt=0.2, r=50.0, yaw0=3.0):
    """Poses on a left turn of radius r at speed v, starting at heading yaw0 (crosses +-pi)."""
    w = v / r
    t = np.arange(n) * dt
    yaw = yaw0 + w * t
    x = r * np.sin(yaw) - r * math.sin(yaw0)
    y = -r * np.cos(yaw) + r * math.cos(yaw0)
    return np.stack([x, y, np.arctan2(np.sin(yaw), np.cos(yaw))], 1)


def test_dt_and_acc():
    p = straight()
    check(abs(M2.frame_dt(p, np.full(len(p), 10.0)) - 0.2) < 1e-9, "frame period from displacement / speed")
    check(M2.frame_dt(p, np.full(len(p), 1.0)) == 0.2, "slow scene: default frame period")
    check(M2.frame_dt(p[:3], np.full(3, 10.0)) == 0.2, "too few moving frames: default")
    check(M2.frame_dt(p, np.full(len(p) - 1, 10.0)) == 0.2, "length mismatch: default")
    v = 5.0 + 0.4 * np.arange(20)                      # +2 m/s^2 at dt 0.2
    check(abs(M2.causal_acc(v, 10, 0.2) - 2.0) < 1e-9, "causal acceleration = backward difference over 2 frames")
    check(M2.causal_acc(v, 1, 0.2) == 0.0 and M2.causal_acc(v, 20, 0.2) == 0.0, "no acceleration without 2 past frames")
    check(M2.causal_acc(np.array([0.0, 0.0, 100.0]), 2, 0.2) == 8.0, "acceleration clipped to 8")
    check(M2.causal_acc(np.array([0.0, 0.0, np.nan]), 2, 0.2) == 0.0, "non-finite acceleration -> 0")


def test_pose_at():
    p = straight(n=10)
    q = M2.pose_at(p, 5, -0.1, 0.2)                    # half way between frames 4 and 5
    check(close(q[:2], (p[4, :2] + p[5, :2]) / 2), "linear interpolation")
    check(M2.pose_at(p, 1, -0.5, 0.2) is None, "before the recording: None")
    check(M2.pose_at(p, 8, 0.5, 0.2) is None, "after the recording: None")
    check(M2.pose_at(p, 10, 0.0, 0.2) is None, "frame past the end: None")
    w = np.array([[0, 0, math.pi - 0.1], [1, 0, -math.pi + 0.1]], float)
    q = M2.pose_at(w, 1, -0.1, 0.2)
    check(abs(abs(q[2]) - math.pi) < 1e-9, "yaw interpolated the short way round across +-pi")


def test_hist():
    p = straight()
    h = M2.ego_hist(p, 40, 0.2).reshape(8, 4)
    check(close(h[:, 0], 1.0) and close(h[:, 1:], 0.0), "straight at 10 m/s: speed/10 = 1, no accel, yaw rate, curvature")
    h0 = M2.ego_hist(p, 0, 0.2).reshape(8, 4)
    check(not h0.any(), "first frame: no history")
    h1 = M2.ego_hist(p, 3, 0.2).reshape(8, 4)
    check(h1[0, 0] > 0 and not h1[1:].any(), "0.6 s recorded: only row 0")
    check(h1[0, 1] == 0.0, "row 0 without an older row: acceleration 0")
    c = circle()
    hc = M2.ego_hist(c, 40, 0.2).reshape(8, 4)
    w = 10.0 / 50.0
    check(close(hc[:, 2], w / 0.5, 1e-3), "turn: yaw rate / 0.5 (across +-pi)")
    sp = 2 * 50.0 * math.sin(w * 0.5 / 2) / 0.5        # chord speed over 0.5 s
    # 0.5 s is 2.5 frames: the half-frame poses are interpolated on the chord between two frames, 1 cm inside the arc
    check(close(hc[:, 0], sp / 10.0, 5e-4), "turn: chord speed / 10")
    check(close(hc[:, 3], (w / sp) / 0.1, 1e-3), "turn: curvature = yaw rate / speed, / 0.1")
    a = straight(n=60, v=0.0)
    a[:, 0] = 100.0 + 0.5 * 1.0 * (np.arange(60) * 0.2) ** 2      # 1 m/s^2 from standstill
    ha = M2.ego_hist(a, 50, 0.2).reshape(8, 4)
    # every other window ends on a half frame, interpolated linearly on the parabola: +-0.04 m/s^2 around 1 at 5 Hz
    check(close(ha[:, 1] * 3.0, 1.0, 0.05) and abs(ha[:, 1].mean() * 3.0 - 1.0) < 1e-6, "constant acceleration: accel / 3")
    check(close(ha[0, 0] * 10.0, 9.75, 0.02), "constant acceleration: row 0 = mean speed over [t - 0.5, t]")
    check(M2.ego_hist(p, 40, 0.2).dtype == np.float32 and M2.ego_hist(p, 40, 0.2).shape == (32,), "[32] float32")


def test_route():
    p = straight(n=100, v=10.0)                        # 1 km of straight road, 2 m per frame
    r = M2.route_pts(p, 0).reshape(6, 2)
    check(close(r, np.array([[d / 10.0, 0.0] for d in M2.ROUTE_D]), 1e-5), "straight route: 0.5, 1, 1.5, 2, 3, 5 (x / 10)")
    r = M2.route_pts(p, 95).reshape(6, 2)              # 8 m left: the route continues straight
    check(close(r, np.array([[d / 10.0, 0.0] for d in M2.ROUTE_D]), 1e-5), "past the end: straight along the last course")
    g = straight(n=100, v=10.0, yaw=math.pi / 2)        # driving north: still x forward in the ego frame
    check(close(M2.route_pts(g, 0).reshape(6, 2)[:, 1], 0.0, 1e-5), "route is in the ego frame")
    s = np.vstack([np.repeat(straight(n=1), 5, axis=0), straight(n=50, v=10.0)])   # standing, then driving
    s[5:, 0] += 0.0
    check(close(M2.route_pts(s, 0).reshape(6, 2)[:, 0], np.array(M2.ROUTE_D) / 10.0, 1e-5), "standstill points dropped")
    one = M2.route_pts(straight(n=1), 0).reshape(6, 2)
    check(close(one, np.array([[d / 10.0, 0.0] for d in M2.ROUTE_D]), 1e-6), "one pose: straight ahead")
    c = circle(n=200)
    rc = M2.route_pts(c, 0).reshape(6, 2)
    check((rc[:, 1] > 0).all() and rc[-1, 1] > rc[0, 1], "left turn: route bends left (y > 0)")
    ri = M2.route_input(p, 0, True)
    check(ri.shape == (13,) and ri[-1] == 1.0 and ri.dtype == np.float32, "route input: 12 values + flag 1")
    check(not M2.route_input(p, 0, False).any(), "no route: 13 zeros")


def test_calibration_and_path():
    K = np.array([[335.4, 0, 384.2], [0, 335.1, 216.7], [0, 0, 1]])
    k = M2.scale_K(K, 1.5)
    check(close(k[0], K[0] * 1.5, 1e-4) and close(k[1], K[1] * 1.5, 1e-4) and close(k[2], [0, 0, 1]), "K rows 0, 1 x 1.5")
    check(k.dtype == np.float32, "K float32")
    T = np.eye(4)
    T[:3, 3] = [1.2, 0.3, 1.9]
    check(close(M2.cam_ego(T) @ T, np.eye(4), 1e-6), "T_cam_ego is the inverse of T_ego_cam")
    p = straight(n=40, v=10.0, yaw=0.7)
    f = M2.future_path(p, 0, 0.2, 12)
    check(close(f, np.array([[5.0 * k, 0.0] for k in range(1, 13)]), 1e-6), "future path in the ego frame, 0.5 s steps")
    f = M2.future_path(p, 30, 0.2, 12)                 # 1.8 s of recording left: 0.5, 1.0, 1.5 s
    check(np.isfinite(f[:3]).all() and np.isnan(f[3:]).all(), "future path: NaN past the recording")
    e, fd, n = M2.path_errors(np.zeros((12, 2)), f)
    check(n == 3 and abs(fd - 15.0) < 1e-6 and abs(e - 10.0) < 1e-6, "path errors over the finite waypoints")
    check(math.isnan(M2.path_errors(np.zeros((2, 2)), np.full((2, 2), np.nan))[0]), "no ground truth: nan")


def test_outputs():
    ego = np.zeros(42, np.float32)
    ego[:36] = np.arange(36)
    ego[36:39] = [0.1, 0.9, 0.3]
    ego[39:42] = [0.01, 1.5, -2.0]
    d = M2.decode_ego(ego[None])
    check(d["paths"].shape == (3, 6, 2) and close(d["paths"][1, 0], [12, 13]), "ego: 3 x 6 x (x, y), candidate major")
    check(d["best"] == 1 and close([d["steer"], d["accel"], d["brake"]], [0.01, 1.5, -2.0]), "ego: best and controls")
    try:
        M2.decode_ego(np.zeros(40))
        check(False, "decode_ego refuses a wrong size")
    except ValueError:
        check(True, "decode_ego refuses a wrong size")
    hm = np.full((1, 2, 400, 250), -10.0, np.float32)
    reg = np.zeros((1, 6, 400, 250), np.float32)
    st = np.full((1, 1, 400, 250), -10.0, np.float32)
    hm[0, 0, 100, 125] = 3.0                            # vehicle peak
    hm[0, 0, 101, 126] = 2.0                            # its neighbour (not a 5 x 5 peak)
    hm[0, 0, 300, 20] = -2.0                            # below 0.30
    hm[0, 1, 50, 60] = 1.0                              # VRU
    reg[0, :, 100, 125] = [0.5, 0.25, math.log(4.5), math.log(1.8), math.sin(2 * 0.3), math.cos(2 * 0.3)]
    st[0, 0, 100, 125] = 2.0
    b = M2.decode_boxes(hm, reg, st)
    check(b.shape == (2, 8), f"two boxes (peak, VRU), got {b.shape}")
    v = b[b[:, 0] == 0][0]
    check(close(v[2:4], [80 - 100.5 * 0.4, 50 - 125.25 * 0.4], 1e-5), "box centre from row, col and offsets")
    check(close(v[4:7], [4.5, 1.8, 0.3], 1e-5), "box size and yaw (half angle)")
    check(abs(v[1] - 1 / (1 + math.exp(-3))) < 1e-6 and abs(v[7] - 1 / (1 + math.exp(-2))) < 1e-6, "score and stationary")
    many = np.full((1, 2, 400, 250), -10.0, np.float32)
    many[0, 0, 5:400:5, 5:250:5] = 1.0
    check(len(M2.decode_boxes(many, reg)) == M2.BOX_TOPK, "at most 64 boxes per class")
    check(np.isnan(M2.decode_boxes(hm, reg)[:, 7]).all(), "no stationary head: nan")


def box(c, s, x, y):
    return [c, s, x, y, 4.5, 1.8, 0.0, 0.0]


def test_compare():
    a = np.array([box(0, 0.9, 10, 0), box(0, 0.8, 20, 3), box(1, 0.7, 5, 5)], np.float32)
    b = np.array([box(0, 0.9, 11, 0), box(1, 0.6, 20, 3), box(1, 0.5, 5.5, 5)], np.float32)
    m, na, nb, d = M2.match_boxes(a, b)
    check((m, na, nb) == (2, 3, 3) and abs(d - 0.75) < 1e-6, "box match: per class, within the radius")
    m, _, _, _ = M2.match_boxes(np.array([box(1, 0.9, 0, 0)]), np.array([box(1, 0.9, 2.0, 0)]))
    check(m == 0, "VRU radius 1.5 m")
    m, _, _, _ = M2.match_boxes(np.array([box(0, 0.9, 0, 0), box(0, 0.5, 0.5, 0)]), np.array([box(0, 0.9, 0.4, 0)]))
    check(m == 1, "one box of B matches at most one box of A")
    check(M2.match_boxes(np.zeros((0, 8)), np.zeros((0, 8)))[0] == 0, "no boxes")
    ego = np.zeros(42, np.float32)
    ego[36:39] = [0, 1, 0]
    p6 = np.zeros((1, 3, 12, 2), np.float32)
    p6[0, 1, :, 0] = np.arange(12)
    out = {"ego": ego, "ego_path_6s": p6, "tl": np.array([[0, 5, 0, 0]], np.float32), "boxes": a,
           "lane": np.zeros((800, 500), np.uint8), "occ": np.zeros((16, 200, 200), np.uint8)}
    r = M2.compare_outputs(out, dict(out))
    check(r["path_m"] == 0 and r["same_best"] == 1 and r["same_tl"] == 1 and r["lane"] == 1 and r["occ"] == 1
          and r["box_recall_a_in_b"] == 1, "identical outputs agree fully")
    o2 = dict(out, ego_path_6s=p6 + np.array([0, 1.0], np.float32), lane=np.ones((800, 500), np.uint8))
    r = M2.compare_outputs(out, o2)
    check(abs(r["path_m"] - 1.0) < 1e-6 and r["lane"] == 0, "path shifted 1 m sideways, lane all different")


def test_cv2():
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("test_meteor2_lib: cv2 not installed, upscale check skipped")
        return
    img = np.full((432, 768, 3), 77, np.uint8)
    out = M2.upscale(img)
    check(out.shape == (648, 1152, 3) and out.dtype == np.uint8 and (out == 77).all(), "upscale x1.5 keeps a flat image")
    ramp = np.tile(np.arange(768, dtype=np.float64)[None, :, None] / 767 * 255, (432, 1, 3)).round().astype(np.uint8)
    r = M2.upscale(ramp)
    check(r[0, 0, 0] <= 2 and r[0, -1, 0] >= 253, "upscale keeps the ramp ends")
    check((M2.upscale(out) == out).all(), "already 1152x648: unchanged")


def test_demo_scene():
    root = os.path.expanduser("~/data/tt-autoware/meteor-demo-scenes/valday")
    npz = sorted(glob.glob(os.path.join(root, "*", "ego_motion.npz")))
    if not npz:
        print("test_meteor2_lib: demo scene valday not on disk, scene check skipped")
        return
    z = np.load(npz[0])
    pose, v0, wp = np.asarray(z["pose"], np.float64), z["v0"], z["wp"]
    dt = M2.frame_dt(pose, v0)
    check(abs(dt - 0.2) < 0.01, f"valday frame period about 0.2 s (5 Hz), got {dt:.4f}")
    err = [np.abs(M2.future_path(pose, i, dt, 6) - wp[i]).max() for i in range(10, len(pose) - 20)]
    check(max(err) < 0.3, f"future path from the poses matches the scene's own 3 s targets within 0.3 m (max {max(err):.3f})")


def main():
    for t in (test_dt_and_acc, test_pose_at, test_hist, test_route, test_calibration_and_path, test_outputs, test_compare,
              test_cv2, test_demo_scene):
        t()
    print(f"test_meteor2_lib: {N} checks passed")


if __name__ == "__main__":
    main()
