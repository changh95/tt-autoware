#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""meteor2_rviz_lib.py - Self-contained METEOR-2 + Autoware RViz2 library for GMKtec EVO-X3 + BOS Eagle-N A0.

Works in BOTH environments:
  * Bare host Python 3 (standard library only): `--make-rviz-config` and `--make-ego-mesh` / config math.
  * Inside `ghcr.io/autowarefoundation/autoware:universe-humble-2.0.0` (with numpy + cv2): scene loading,
    METEOR-2 kinematics (`frame_dt`, `causal_acc`, `ego_hist`, `route_input`, `future_path`),
    Catmull-Rom 30 Hz pose interpolation, BEV lane & 3D occupancy PointCloud2 decoders, 3D-to-2D front
    camera annotation, 2x4 8-camera mosaic rendering, and Lexus COLLADA (.dae) mesh decimation.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - bare host python3 has stdlib only
    np = None

# --------------------------------------------------------------------------- constants
NET_W, NET_H = 768, 432
METEOR2_CAMERAS: Tuple[str, ...] = (
    "CAM_FRONT_WIDE",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_WIDE",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_FRONT_NARROW",
    "CAM_BACK_NARROW",
)
MOSAIC_LAYOUT: Tuple[Tuple[str, ...], ...] = (
    ("CAM_FRONT_LEFT", "CAM_FRONT_WIDE", "CAM_FRONT_NARROW", "CAM_FRONT_RIGHT"),
    ("CAM_BACK_LEFT", "CAM_BACK_WIDE", "CAM_BACK_NARROW", "CAM_BACK_RIGHT"),
)
MOSAIC_TITLES: Dict[str, str] = {
    "CAM_FRONT_LEFT": "front left",
    "CAM_FRONT_WIDE": "front wide",
    "CAM_FRONT_NARROW": "front narrow",
    "CAM_FRONT_RIGHT": "front right",
    "CAM_BACK_LEFT": "back left",
    "CAM_BACK_WIDE": "back wide",
    "CAM_BACK_NARROW": "back narrow",
    "CAM_BACK_RIGHT": "back right",
}

EGO_LEXUS_X_OFFSET = 1.395  # Autoware rear-axle base_link -> Lexus URDF center (wheel_base / 2)
STEP_S = 0.5
ROUTE_D = (5.0, 10.0, 15.0, 20.0, 30.0, 50.0)

# BEV lane map (800 x 500 at 0.2 m, row 0 = 80 m ahead, col 0 = 50 m left)
LANE_CELL_M = 0.2
LANE_ROWS, LANE_COLS = 800, 500
LANE_RGB: Dict[int, Tuple[int, int, int]] = {
    1: (44, 49, 60),     # road
    2: (66, 60, 76),     # sidewalk
    3: (168, 176, 192),  # crosswalk
    4: (240, 240, 240),  # laneline
    5: (235, 64, 64),    # stopline
    6: (160, 172, 196),  # road_edge
    7: (120, 190, 255),  # marking
    8: (92, 72, 124),    # parking
}
LANE_AREAS = (1, 2, 3, 8)
LANE_LINES = (4, 5, 6, 7)

# 3D semantic occupancy ([16, 200, 200] at 0.4 m, x in [-40, 40], y in [-40, 40], z from -1.0 m)
OCC_CELL_M, OCC_X0, OCC_Y0, OCC_Z0 = 0.4, 40.0, 40.0, -1.0
OCC_RGB: Dict[int, Tuple[int, int, int]] = {
    1: (255, 140, 40),   # obstacle
    2: (60, 150, 255),   # vehicle
    3: (255, 90, 200),   # two_wheeler
    4: (255, 60, 120),   # pedestrian
    5: (90, 90, 100),    # road
    6: (130, 120, 150),  # sidewalk
    7: (70, 170, 70),    # vegetation
    8: (170, 150, 120),  # building
    9: (240, 230, 80),   # pole_sign
}
# Foreground classes shown in 3D RViz2 (road/sidewalk are drawn by lane map; vegetation/buildings obscure boxes)
OCC_SHOWN = (1, 2, 3, 4, 9)

LABEL_ALIASES = {"vehicle": "VEHICLE", "pedestrian": "VRU"}
ASSUMED_HEIGHT = {"VEHICLE": 1.6, "VRU": 1.7}
TL_RGB = {"none": (190, 190, 190), "green": (40, 220, 90), "yellow": (250, 210, 40), "red": (240, 60, 60)}
LABEL_MIN_BOX_PX = 45
BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))

SCENE_NOTES: Dict[str, str] = {
    "valday": "TIER IV validation-day scene (not in training), 8 cameras @ 5 Hz",
    "arterial_day": "TIER IV validation-day arterial scene (not in training), 8 cameras @ 5 Hz",
    "valcurve": "TIER IV validation-day night expressway scene, 8 cameras @ 5 Hz",
    "fast": "TIER IV validation-day dusk expressway scene, 8 cameras @ 5 Hz",
    "highway_day": "TIER IV highway scene, 8 cameras @ 5 Hz",
    "mountain_day": "TIER IV mountain scene, 8 cameras @ 5 Hz",
    "kitscenes_frankfurt": "KITScenes Multimodal Frankfurt Messe (7->8 calibrated rig), 5 Hz",
    "synthetic_8cam": "Bundled synthetic 8-camera street scene (offline smoke mode)",
}


# --------------------------------------------------------------------------- stdlib geometry
def yaw_quat(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def quat_to_mat(x: float, y: float, z: float, w: float) -> List[List[float]]:
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def mat_to_quat(R: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    """3x3 rotation matrix -> ROS quaternion (x, y, z, w)."""
    r00, r01, r02 = float(R[0][0]), float(R[0][1]), float(R[0][2])
    r10, r11, r12 = float(R[1][0]), float(R[1][1]), float(R[1][2])
    r20, r21, r22 = float(R[2][0]), float(R[2][1]), float(R[2][2])
    t = r00 + r11 + r22
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w, x, y, z = (r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w, x, y, z = (r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w, x, y, z = (r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s
    return (x, y, z, w)


def matmul3(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[sum(float(A[i][k]) * float(B[k][j]) for k in range(3)) for j in range(3)] for i in range(3)]


def pose_to_T(x: float, y: float, yaw: float, z: float = 0.0) -> List[List[float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        [c, -s, 0.0, float(x)],
        [s, c, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def yaw_of(T: Sequence[Sequence[float]]) -> float:
    return math.atan2(float(T[1][0]), float(T[0][0]))


def heading_along(points: Sequence[Sequence[float]]) -> List[float]:
    n = len(points)
    hs: List[float] = []
    for i in range(n):
        j = min(i + 1, n - 1)
        k = j - 1 if j == i and j > 0 else i
        dx = float(points[j][0]) - float(points[k][0])
        dy = float(points[j][1]) - float(points[k][1])
        hs.append(math.atan2(dy, dx) if (dx or dy) else (hs[-1] if hs else 0.0))
    return hs


def densify(points: Sequence[Sequence[float]], step: float = 0.5) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    if not points:
        return out
    for i in range(len(points) - 1):
        x0, y0 = float(points[i][0]), float(points[i][1])
        x1, y1 = float(points[i + 1][0]), float(points[i + 1][1])
        n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / step)))
        for k in range(n):
            f = k / n
            out.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f))
    out.append((float(points[-1][0]), float(points[-1][1])))
    return out


def ribbon(points: Sequence[Sequence[float]], width: float, z: float = 0.10) -> List[Tuple[float, float, float]]:
    pts = densify(points, 0.5) if len(points) > 1 else [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < 2:
        return []
    hs = heading_along(pts)
    half = width * 0.5
    left = [(x - math.sin(h) * half, y + math.cos(h) * half) for (x, y), h in zip(pts, hs)]
    right = [(x + math.sin(h) * half, y - math.cos(h) * half) for (x, y), h in zip(pts, hs)]
    tris: List[Tuple[float, float, float]] = []
    for i in range(len(pts) - 1):
        a, b, c, d = left[i], right[i], left[i + 1], right[i + 1]
        tris.extend([(a[0], a[1], z), (b[0], b[1], z), (c[0], c[1], z),
                     (c[0], c[1], z), (b[0], b[1], z), (d[0], d[1], z)])
    return tris


def interp_poses_cubic(poses_xyy: Sequence[Sequence[float]], sub: int = 6) -> List[Tuple[float, float, float]]:
    """Catmull-Rom cubic Hermite spline through (x, y, yaw) keyframes -> smooth 30 Hz poses for RViz TF."""
    if sub < 1:
        raise ValueError(f"sub must be >= 1, got {sub}")
    n = len(poses_xyy)
    if n == 0:
        return []
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in poses_xyy]
    if sub == 1 or n < 2:
        return pts
    yaws = [pts[0][2]]
    for i in range(1, n):
        dy = pts[i][2] - pts[i - 1][2]
        while dy > math.pi:
            dy -= 2.0 * math.pi
        while dy < -math.pi:
            dy += 2.0 * math.pi
        yaws.append(yaws[-1] + dy)
    q = [(pts[i][0], pts[i][1], yaws[i]) for i in range(n)]
    m: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n
    m[0] = (q[1][0] - q[0][0], q[1][1] - q[0][1], q[1][2] - q[0][2])
    m[-1] = (q[-1][0] - q[-2][0], q[-1][1] - q[-2][1], q[-1][2] - q[-2][2])
    for i in range(1, n - 1):
        m[i] = (
            0.5 * (q[i + 1][0] - q[i - 1][0]),
            0.5 * (q[i + 1][1] - q[i - 1][1]),
            0.5 * (q[i + 1][2] - q[i - 1][2]),
        )
    out: List[Tuple[float, float, float]] = []
    for i in range(n - 1):
        out.append(pts[i])
        for k in range(1, sub):
            u = k / sub
            u2, u3 = u * u, u * u * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            x = h00 * q[i][0] + h10 * m[i][0] + h01 * q[i + 1][0] + h11 * m[i + 1][0]
            y = h00 * q[i][1] + h10 * m[i][1] + h01 * q[i + 1][1] + h11 * m[i + 1][1]
            yw = h00 * q[i][2] + h10 * m[i][2] + h01 * q[i + 1][2] + h11 * m[i + 1][2]
            yw = (yw + math.pi) % (2.0 * math.pi) - math.pi
            out.append((x, y, yw))
    out.append(pts[-1])
    return out


# --------------------------------------------------------------------------- METEOR-2 ego kinematics (numpy)
def frame_dt(pose: Any, v0: Any, default: float = 0.2) -> float:
    """Estimate frame period dt from pose displacement / v0 over frames moving faster than 3 m/s."""
    p = np.asarray(pose, np.float64)
    v = np.asarray(v0, np.float64)
    if p.ndim != 2 or len(p) != len(v) or len(v) < 2:
        return default
    d = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    vv = v[1:]
    ok = (vv > 3.0) & np.isfinite(d)
    if ok.sum() < 5:
        return default
    return float(np.clip(np.median(d[ok] / vv[ok]), 0.05, 1.0))


def causal_acc(v0: Sequence[float], fi: int, dt: float, n: int = 2) -> float:
    """Causal backward-difference acceleration over n frames, clipped to +-8 m/s^2."""
    if fi - n < 0 or fi >= len(v0):
        return 0.0
    a = (float(v0[fi]) - float(v0[fi - n])) / (n * dt)
    return float(np.clip(a, -8.0, 8.0)) if math.isfinite(a) else 0.0


def pose_at(pose: Any, fi: int, t: float, dt: float) -> Optional[Any]:
    """Linearly interpolated (x, y, yaw) t seconds from frame fi; None outside recording."""
    x = fi + t / dt
    if x < 0 or fi >= len(pose) or x > len(pose) - 1:
        return None
    i0 = int(math.floor(x))
    i1 = min(i0 + 1, len(pose) - 1)
    r = x - i0
    p = pose[i0] * (1.0 - r) + pose[i1] * r
    p[2] = pose[i0, 2] + r * math.atan2(math.sin(pose[i1, 2] - pose[i0, 2]), math.cos(pose[i1, 2] - pose[i0, 2]))
    return p


def ego_hist(pose: Any, fi: int, dt: float) -> Any:
    """Ego-motion history [32]: 8 rows of 0.5 s windows (speed/10, accel/3, yaw_rate/0.5, curvature/0.1)."""
    pose = np.asarray(pose, np.float64)
    hist = np.zeros((8, 4), np.float32)
    P = [pose_at(pose, fi, -STEP_S * k, dt) for k in range(10)]
    vel: List[Optional[Tuple[float, float]]] = [None] * 9
    for k in range(9):
        if P[k] is not None and P[k + 1] is not None:
            dyaw = math.atan2(math.sin(P[k][2] - P[k + 1][2]), math.cos(P[k][2] - P[k + 1][2]))
            vel[k] = (float(math.hypot(*(P[k][:2] - P[k + 1][:2]))) / STEP_S, float(dyaw) / STEP_S)
    for k in range(8):
        if vel[k] is None:
            continue
        sp, yr = vel[k]
        ac = (sp - vel[k + 1][0]) / STEP_S if vel[k + 1] is not None else 0.0
        hist[k] = (
            sp / 10.0,
            float(np.clip(ac, -8.0, 8.0)) / 3.0,
            float(np.clip(yr, -2.0, 2.0)) / 0.5,
            float(np.clip(yr / max(sp, 0.1), -0.5, 0.5)) / 0.1,
        )
    return hist.reshape(-1)


def route_pts(pose: Any, i: int) -> Any:
    """Route points [12] at 5, 10, 15, 20, 30, 50 m arc length ahead along driven path, in ego frame / 10."""
    p = np.asarray(pose[i:], np.float64)
    xy = p[:, :2] - p[0, :2]
    c, s = math.cos(p[0, 2]), math.sin(p[0, 2])
    loc = np.stack([c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]], 1)
    seg = np.linalg.norm(np.diff(loc, axis=0), axis=1) if len(loc) > 1 else np.zeros(0)
    keep = np.r_[True, seg > 0.05]
    loc = loc[keep]
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(loc, axis=0), axis=1))] if len(loc) > 1 else np.zeros(1)
    if len(loc) > 1 and d[-1] > 1.0:
        j = int(np.searchsorted(d, d[-1] - 1.0))
        u = loc[-1] - loc[max(min(j, len(loc) - 2), 0)]
        u = u / max(float(np.linalg.norm(u)), 1e-6)
    else:
        u = np.array([1.0, 0.0])
    out = np.zeros((len(ROUTE_D), 2), np.float32)
    for k, r in enumerate(ROUTE_D):
        if r <= d[-1]:
            out[k] = [np.interp(r, d, loc[:, 0]), np.interp(r, d, loc[:, 1])]
        else:
            out[k] = loc[-1] + u * (r - d[-1])
    return (out / 10.0).reshape(-1)


def route_input(pose: Any, i: int, use_route: bool) -> Any:
    if not use_route:
        return np.zeros(13, np.float32)
    return np.concatenate([route_pts(pose, i), [1.0]]).astype(np.float32)


def future_path(pose: Any, fi: int, dt: float, n: int = 12) -> Any:
    """Recorded future [n, 2] at 0.5 s steps (0.5 .. n/2 s) in ego frame of frame fi; NaN past end."""
    pose = np.asarray(pose, np.float64)
    x0, y0, h0 = pose[fi]
    c, s = math.cos(h0), math.sin(h0)
    out = np.full((n, 2), np.nan, dtype=np.float64)
    for k in range(1, n + 1):
        p = pose_at(pose, fi, STEP_S * k, dt)
        if p is not None:
            dx, dy = p[0] - x0, p[1] - y0
            out[k - 1] = (c * dx + s * dy, -s * dx + c * dy)
    return out


def path_ade(pred: Sequence[Sequence[float]], gt: Any, n: int = 6) -> Optional[float]:
    if not pred or gt is None:
        return None
    p = np.asarray(pred[:n], np.float64)
    g = np.asarray(gt[: len(p)], np.float64)
    if len(p) == 0 or len(g) == 0:
        return None
    m = min(len(p), len(g))
    ok = np.isfinite(g[:m]).all(axis=1)
    if not ok.any():
        return None
    return float(np.linalg.norm(p[:m][ok] - g[:m][ok], axis=1).mean())


# --------------------------------------------------------------------------- Scene loading
def resolve_scene_manifest(scenes_dir: Path, scene_name: str) -> Path:
    """Find manifest.json for a scene under scenes_dir/<scene_name>/... or direct path."""
    direct = Path(scene_name)
    if direct.is_file() and direct.name == "manifest.json":
        return direct
    if direct.is_dir() and (direct / "manifest.json").is_file():
        return direct / "manifest.json"
    base = Path(scenes_dir) / scene_name
    if (base / "manifest.json").is_file():
        return base / "manifest.json"
    cands = sorted(base.rglob("manifest.json")) if base.is_dir() else []
    if cands:
        return cands[0]
    raise FileNotFoundError(
        f"Scene '{scene_name}' not found under {scenes_dir}. "
        f"Download it with: ./scripts/download_demo_scenes.py --scenes {scene_name}"
    )


def load_meteor_scene(scenes_dir: Path, scene_name: str) -> Dict[str, Any]:
    """Load an AutowareFoundation/meteor-demo-scenes@v1.0 (or kitscenes_frankfurt) scene directory."""
    mf_path = resolve_scene_manifest(scenes_dir, scene_name)
    rec_dir = mf_path.parent
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))

    img_hw = manifest.get("img_hw") or [NET_H, NET_W]
    img_h, img_w = int(img_hw[0]), int(img_hw[1])

    cams_raw = manifest.get("cams") or {}
    calib_cams: Dict[str, Dict[str, Any]] = {}
    K_map: Dict[str, Any] = {}
    T_ego_cam_map: Dict[str, Any] = {}
    for cam in METEOR2_CAMERAS:
        c = cams_raw[cam]
        K = np.asarray(c["K"], dtype=np.float64).reshape(3, 3)
        T = np.asarray(c["T_ego_cam"], dtype=np.float64).reshape(4, 4)
        K_map[cam] = K
        T_ego_cam_map[cam] = T
        calib_cams[cam] = {
            "intrinsics": [[float(v) for v in row] for row in K],
            "T_ref_from_camera": [[float(v) for v in row] for row in T],
            "image_size": [img_w, img_h],
        }

    em_path = rec_dir / "ego_motion.npz"
    raw_frames = list(manifest.get("frames") or [])
    n_frames = len(raw_frames)
    if em_path.is_file():
        with np.load(em_path) as z:
            pose = np.asarray(z["pose"], dtype=np.float64)
            v0 = np.asarray(z["v0"], dtype=np.float64).reshape(-1)
    else:
        pose = np.zeros((n_frames, 3), dtype=np.float64)
        v0 = np.zeros(n_frames, dtype=np.float64)

    n = min(n_frames, len(pose), len(v0))
    raw_frames = raw_frames[:n]
    pose = pose[:n].copy()
    v0 = v0[:n].copy()

    # Anchor local RViz map origin at (0, 0) to prevent float32 OpenGL jitter at 20 km coordinates
    if n > 0:
        pose[:, 0] -= pose[0, 0]
        pose[:, 1] -= pose[0, 1]

    dt = float(manifest.get("dt") or frame_dt(pose, v0, default=0.2))
    if not (0.04 <= dt <= 1.0):
        dt = 0.2

    frames: List[Dict[str, Any]] = []
    for idx, fr in enumerate(raw_frames):
        imgs = {cam: str(rec_dir / fr["imgs"][cam]) for cam in METEOR2_CAMERAS}
        lidar_rel = fr.get("lidar_bev")
        lidar_p = (rec_dir / lidar_rel) if lidar_rel else None
        frames.append({
            "index": idx,
            "imgs": imgs,
            "lidar_bev": str(lidar_p) if (lidar_p is not None and lidar_p.is_file()) else None,
            "pose_xyy": (float(pose[idx, 0]), float(pose[idx, 1]), float(pose[idx, 2])),
            "v0": float(v0[idx]),
        })

    if scene_name == "kitscenes_frankfurt":
        label = "KITScenes Frankfurt"
    elif scene_name.startswith("kitscenes"):
        label = scene_name.replace("_", " ").replace("kitscenes", "KITScenes", 1)
    elif scene_name in SCENE_NOTES:
        label = f"TIER IV {scene_name}"
    else:
        label = scene_name

    return {
        "name": scene_name,
        "label": label,
        "data_note": SCENE_NOTES.get(scene_name, f"8-camera driving scene ({scene_name}) @ {1.0/dt:.0f} Hz"),
        "dt": dt,
        "img_wh": (img_w, img_h),
        "calib_payload": {"frame_id": "base_link", "cameras": calib_cams},
        "K": K_map,
        "T_ego_cam": T_ego_cam_map,
        "pose": pose,
        "v0": v0,
        "poses_xyy": [(float(pose[i, 0]), float(pose[i, 1]), float(pose[i, 2])) for i in range(n)],
        "frames": frames,
        "has_gt_path": True,
    }


def load_synthetic_scene(
    sample_json: Path,
    num_frames: int = 80,
    dt: float = 0.2,
    calib_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load the bundled synthetic_8cam sample as a playable multi-frame offline scene."""
    spec = json.loads(sample_json.read_text(encoding="utf-8"))
    calib = dict(spec.get("calibration") or {})
    preset = calib.get("preset")
    if preset:
        candidates = []
        if calib_dir is not None:
            candidates.append(Path(calib_dir) / f"{preset}.json")
        candidates.append(sample_json.parent.parent / "calib" / f"{preset}.json")
        candidates.append(Path("/demo_calib") / f"{preset}.json")
        preset_path = next((p for p in candidates if p.is_file()), candidates[0])
        calib = json.loads(preset_path.read_text(encoding="utf-8"))

    cams_cfg = calib["cameras"]
    K_map: Dict[str, Any] = {}
    T_ego_cam_map: Dict[str, Any] = {}
    img_w, img_h = NET_W, NET_H
    for cam in METEOR2_CAMERAS:
        c = cams_cfg[cam]
        K_map[cam] = np.asarray(c["intrinsics"], dtype=np.float64).reshape(3, 3)
        T_ego_cam_map[cam] = np.asarray(c["T_ref_from_camera"], dtype=np.float64).reshape(4, 4)
        if c.get("image_size"):
            img_w, img_h = int(c["image_size"][0]), int(c["image_size"][1])

    imgs = {cam: str((sample_json.parent / spec["images"][cam]).resolve()) for cam in METEOR2_CAMERAS}
    speed = float(spec.get("ego_speed", 8.0))
    pose = np.zeros((num_frames, 3), dtype=np.float64)
    v0 = np.full(num_frames, speed, dtype=np.float64)
    for i in range(num_frames):
        pose[i, 0] = i * speed * dt
        pose[i, 1] = 0.0
        pose[i, 2] = 0.0

    frames = [{
        "index": i,
        "imgs": imgs,
        "lidar_bev": None,
        "pose_xyy": (float(pose[i, 0]), float(pose[i, 1]), 0.0),
        "v0": speed,
    } for i in range(num_frames)]

    return {
        "name": "synthetic_8cam",
        "label": "Synthetic 8-cam",
        "data_note": SCENE_NOTES["synthetic_8cam"],
        "dt": dt,
        "img_wh": (img_w, img_h),
        "calib_payload": {"frame_id": "base_link", "cameras": cams_cfg},
        "K": K_map,
        "T_ego_cam": T_ego_cam_map,
        "pose": pose,
        "v0": v0,
        "poses_xyy": [(float(pose[i, 0]), float(pose[i, 1]), 0.0) for i in range(num_frames)],
        "frames": frames,
        "has_gt_path": False,
    }


# --------------------------------------------------------------------------- Request / Response helpers
def build_predict_request(
    images_bytes: Mapping[str, bytes],
    calib_payload: Mapping[str, Any],
    *,
    ego_speed: float,
    acc: float = 0.0,
    ego_hist_vec: Optional[Any] = None,
    route_vec: Optional[Any] = None,
) -> Dict[str, Any]:
    req: Dict[str, Any] = {
        "images": [
            {"camera": cam, "data": base64.b64encode(images_bytes[cam]).decode("ascii")}
            for cam in METEOR2_CAMERAS
        ],
        "calibration": calib_payload,
        "ego_speed": float(ego_speed),
        "acc": float(acc),
    }
    if ego_hist_vec is not None:
        req["ego_hist"] = [float(x) for x in np.asarray(ego_hist_vec, dtype=np.float64).reshape(-1)]
    if route_vec is not None:
        req["route"] = [float(x) for x in np.asarray(route_vec, dtype=np.float64).reshape(-1)]
    return req


def parse_response(d: Mapping[str, Any]) -> Dict[str, Any]:
    if "detections" not in d or "trajectory" not in d:
        raise ValueError(f"not a METEOR-2 response: keys={sorted(d)[:12]}")
    dets = []
    for o in d.get("detections") or []:
        label = str(o.get("label", "VEHICLE"))
        dets.append({
            "label": LABEL_ALIASES.get(label, label),
            "score": float(o.get("score", 0.0)),
            "center": [float(v) for v in o["center"][:2]],
            "size": [float(v) for v in o["size"][:2]],
            "yaw": float(o.get("yaw", 0.0)),
            "stationary": bool(o.get("stationary", False)),
            "future": [[float(a), float(b)] for a, b in (o.get("future") or [])],
        })
    plan = dict(d.get("plan") or {})
    return {
        "model": str(d.get("model", "meteor-2-p150")),
        "form": str(d.get("form") or "gather"),
        "detections": dets,
        "trajectory": [[float(a), float(b)] for a, b in (d.get("trajectory") or [])],
        "trajectory_6s": [[float(a), float(b)] for a, b in (d.get("trajectory_6s") or [])],
        "plan": {
            "mode": int(plan.get("mode", 0)),
            "mode_probs": [float(v) for v in (plan.get("mode_probs") or [])],
            "paths": [[[float(a), float(b)] for a, b in p] for p in (plan.get("paths") or [])],
            "paths_6s": [[[float(a), float(b)] for a, b in p] for p in (plan.get("paths_6s") or [])],
            "steer": float(plan.get("steer", 0.0)),
            "accel": float(plan.get("accel", 0.0)),
            "brake_prob": float(plan.get("brake_prob", 0.0)),
            "dt": float(plan.get("dt", 0.5)),
        },
        "detections_2d": {
            k: [{"label": str(b.get("label", "")), "score": float(b.get("score", 0.0)),
                 "box_xyxy": [float(v) for v in b["box_xyxy"]]} for b in (v or [])]
            for k, v in (d.get("detections_2d") or {}).items()
        },
        "traffic_light": dict(d.get("traffic_light") or {"state": "none", "probs": []}),
        "lane": d.get("lane"),
        "occupancy": d.get("occupancy"),
        "timing_ms": {k: float(v) for k, v in (d.get("timing_ms") or {}).items()},
        "meta": dict(d.get("meta") or {}),
    }


# --------------------------------------------------------------------------- Cloud & image decoders (numpy + cv2)
def decode_lane(lane_entry: Optional[Mapping[str, Any]]) -> Optional[Any]:
    if not lane_entry or not lane_entry.get("data"):
        return None
    import cv2  # noqa: PLC0415

    buf = np.frombuffer(base64.b64decode(lane_entry["data"]), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("lane PNG did not decode")
    if img.ndim == 3:
        img = img[:, :, 0]
    return img


def lane_cells(lane: Any, classes: Iterable[int], stride: int = 1, z: float = 0.0) -> Tuple[Any, Any]:
    lane = np.asarray(lane)
    if lane.shape != (LANE_ROWS, LANE_COLS):
        raise ValueError(f"lane map must be {LANE_ROWS}x{LANE_COLS}, got {lane.shape}")
    sub = lane[::stride, ::stride]
    mask = np.isin(sub, np.fromiter(classes, dtype=np.int64))
    r, c = np.nonzero(mask)
    r = r * stride
    c = c * stride
    half = LANE_CELL_M * stride / 2.0
    x = 80.0 - LANE_CELL_M * r - half
    y = 50.0 - LANE_CELL_M * c - half
    xyz = np.stack([x, y, np.full_like(x, z, dtype=np.float64)], axis=1).astype(np.float32)
    return xyz, lane[r, c].astype(np.uint8)


def decode_occupancy(entry: Optional[Mapping[str, Any]]) -> Optional[Any]:
    if not entry or not isinstance(entry, Mapping):
        return None
    arr = entry.get("classes") if "classes" in entry else entry
    if not arr or not arr.get("data"):
        return None
    with np.load(io.BytesIO(base64.b64decode(arr["data"]))) as z:
        return np.asarray(z[arr.get("key") or z.files[0]], np.uint8)


def occupancy_cells(occ: Any, classes: Iterable[int] = OCC_SHOWN, stride: int = 1) -> Tuple[Any, Any]:
    occ = np.asarray(occ)
    zi, ri, ci = np.nonzero(np.isin(occ[:, ::stride, ::stride], tuple(classes)))
    ri, ci = ri * stride, ci * stride
    cls = occ[zi, ri, ci]
    xyz = np.stack([
        OCC_X0 - (ri + 0.5) * OCC_CELL_M,
        OCC_Y0 - (ci + 0.5) * OCC_CELL_M,
        OCC_Z0 + (zi + 0.5) * OCC_CELL_M,
    ], axis=1).astype(np.float32)
    return xyz, cls.astype(np.uint8)


def pack_rgb_table(cls: Any, table: Mapping[int, Tuple[int, int, int]]) -> Any:
    lut = np.zeros(256, dtype=np.uint32)
    for k, (r, g, b) in table.items():
        lut[k] = (r << 16) | (g << 8) | b
    return lut[np.asarray(cls, dtype=np.uint8)].view(np.float32)


def cloud_bytes(xyz: Any, rgb: Any) -> bytes:
    rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    if len(xyz):
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rec["rgb"] = rgb
    return rec.tobytes()


def scale_K(K: Any, src_wh: Tuple[int, int], dst_wh: Tuple[int, int]) -> Any:
    k = np.array(K, dtype=np.float64).reshape(3, 3).copy()
    k[0] *= dst_wh[0] / float(src_wh[0])
    k[1] *= dst_wh[1] / float(src_wh[1])
    return k


def box_corners(center: Sequence[float], size: Sequence[float], yaw: float, z0: float = 0.0, z1: float = 1.6) -> Any:
    cx, cy = float(center[0]), float(center[1])
    L, Wd = float(size[0]), float(size[1])
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for z in (z0, z1):
        for dx, dy in ((L / 2, Wd / 2), (L / 2, -Wd / 2), (-L / 2, -Wd / 2), (-L / 2, Wd / 2)):
            pts.append((cx + c * dx - s * dy, cy + s * dx + c * dy, z))
    return np.array(pts, dtype=np.float64)


def project(K: Any, T_base_from_cam: Any, pts_base: Any, min_z: float = 0.5) -> Tuple[Any, Any]:
    T_cam_from_base = np.linalg.inv(T_base_from_cam)
    p = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    pc = (T_cam_from_base[:3, :3] @ p.T).T + T_cam_from_base[:3, 3]
    ok = pc[:, 2] > min_z
    z = np.where(ok, pc[:, 2], 1.0)
    uv = (np.asarray(K).reshape(3, 3) @ (pc / z[:, None]).T).T[:, :2]
    return uv, ok


def trajectory_to_map(
    T_map_base: Any, traj: Sequence[Sequence[float]], dt: float = 0.5, z_lift: float = 0.10
) -> List[Tuple[float, float, float, float, float, float]]:
    pts = [(0.0, 0.0)] + [(float(a), float(b)) for a, b in traj]
    tp = []
    for i, (x, y) in enumerate(pts):
        if i + 1 < len(pts):
            v = math.hypot(pts[i + 1][0] - x, pts[i + 1][1] - y) / dt
        else:
            v = tp[-1][3] if tp else 0.0
        tp.append((i * dt, x, y, v))
    hs = heading_along([(x, y) for _t, x, y, _v in tp])
    yaw0 = yaw_of(T_map_base)
    T = np.asarray(T_map_base, dtype=np.float64)
    out = []
    for (ts, x, y, v), h in zip(tp, hs):
        pm = T @ np.array([x, y, 0.0, 1.0])
        yaw = math.atan2(math.sin(yaw0 + h), math.cos(yaw0 + h))
        out.append((ts, float(pm[0]), float(pm[1]), float(pm[2]) + z_lift, yaw, v))
    return out


def _bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (rgb[2], rgb[1], rgb[0])


def annotate_front(
    img_bgr: Any,
    K_img: Any,
    T_base_from_cam: Any,
    resp: Mapping[str, Any],
    boxes2d_scale: Tuple[float, float],
    camera: str = "CAM_FRONT_WIDE",
) -> Any:
    """Draw projected METEOR-2 6s plan ribbon, alt modes, 3D bounding boxes, and traffic-light badge."""
    import cv2  # noqa: PLC0415

    out = img_bgr.copy()
    H, W = out.shape[:2]
    lw = max(1, int(round(W / 640)))
    plan = resp["plan"]
    alt_paths = plan.get("paths_6s") or plan.get("paths") or []
    for i, p in enumerate(alt_paths):
        if i == plan["mode"] or not p:
            continue
        pts = np.array([[0.0, 0.0, 0.0]] + [[a, b, 0.0] for a, b in p])
        uv, ok = project(K_img, T_base_from_cam, pts)
        uv = uv[ok]
        if len(uv) >= 2:
            cv2.polylines(out, [uv.astype(np.int32)], False, (200, 200, 200), lw, cv2.LINE_AA)

    traj = resp.get("trajectory_6s") or resp.get("trajectory") or []
    if traj:
        pts = densify([(0.0, 0.0)] + [tuple(p) for p in traj], 0.5)
        cam_x = float(T_base_from_cam[0, 3])
        hs = heading_along(pts)
        keep = [i for i, (x, _y) in enumerate(pts) if x > cam_x + 2.0]
        if len(keep) >= 2:
            left, right = [], []
            for i in keep:
                (x, y), h = pts[i], hs[i]
                nx, ny = -math.sin(h) * 0.9, math.cos(h) * 0.9
                left.append((x + nx, y + ny, 0.0))
                right.append((x - nx, y - ny, 0.0))
            uv, ok = project(K_img, T_base_from_cam, np.array(left + right[::-1]))
            if ok.all():
                overlay = out.copy()
                cv2.fillPoly(overlay, [uv.astype(np.int32)], (60, 200, 60), cv2.LINE_AA)
                out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
            uv, ok = project(K_img, T_base_from_cam, np.array([[pts[i][0], pts[i][1], 0.0] for i in keep]))
            uv = uv[ok]
            if len(uv) >= 2:
                cv2.polylines(out, [uv.astype(np.int32)], False, (60, 255, 60), 2 * lw, cv2.LINE_AA)

    for o in resp["detections"]:
        h = ASSUMED_HEIGHT.get(o["label"], 1.6)
        cs = box_corners(o["center"], o["size"], o["yaw"], 0.0, h)
        uv, ok = project(K_img, T_base_from_cam, cs)
        if not ok.all():
            continue
        if uv[:, 0].max() < 0 or uv[:, 0].min() > W or uv[:, 1].max() < 0 or uv[:, 1].min() > H:
            continue
        col = (255, 160, 30) if o["label"] == "VEHICLE" else (180, 90, 255)
        for a, b in BOX_EDGES:
            cv2.line(out, tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[b]), col, lw, cv2.LINE_AA)

    sx, sy = boxes2d_scale
    for b in resp.get("detections_2d", {}).get(camera, []):
        x0, y0, x1, y1 = b["box_xyxy"]
        p0 = (int(x0 * sx), int(y0 * sy))
        p1 = (int(x1 * sx), int(y1 * sy))
        cv2.rectangle(out, p0, p1, (0, 230, 255), lw, cv2.LINE_AA)
        if p1[0] - p0[0] >= LABEL_MIN_BOX_PX * W / 960.0:
            cv2.putText(out, f"{b['label']} {b['score']:.2f}", (p0[0], max(12, p0[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35 * lw, (0, 230, 255), max(1, lw - 1), cv2.LINE_AA)

    tl = resp["traffic_light"]
    state = str(tl.get("state", "none"))
    txt = f"traffic light (METEOR 2): {state}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw, lw)
    cv2.rectangle(out, (8, 8), (8 + 30 * lw + tw, 8 + 22 * lw), (18, 22, 30), -1)
    cv2.circle(out, (8 + 11 * lw, 8 + 11 * lw), 7 * lw, _bgr(TL_RGB.get(state, (190, 190, 190))), -1, cv2.LINE_AA)
    cv2.putText(out, txt, (8 + 24 * lw, 8 + 11 * lw + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw,
                (240, 244, 248), lw, cv2.LINE_AA)
    return out


def mosaic(images_bgr: Mapping[str, Any], resp: Mapping[str, Any], tile: Tuple[int, int] = (288, 162)) -> Any:
    import cv2  # noqa: PLC0415

    tw, th = tile
    rows = []
    for row in MOSAIC_LAYOUT:
        cells = []
        for name in row:
            img = images_bgr.get(name)
            img = np.zeros((NET_H, NET_W, 3), np.uint8) if img is None else img.copy()
            for b in resp.get("detections_2d", {}).get(name, []):
                x0, y0, x1, y1 = (int(v) for v in b["box_xyxy"])
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 230, 255), 2, cv2.LINE_AA)
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            title = MOSAIC_TITLES.get(name, name)
            cv2.rectangle(img, (0, 0), (len(title) * 8 + 12, 20), (16, 20, 28), -1)
            cv2.putText(img, title, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 246), 1, cv2.LINE_AA)
            cv2.rectangle(img, (0, 0), (tw - 1, th - 1), (44, 54, 70), 1)
            cells.append(img)
        rows.append(np.hstack(cells))
    return np.vstack(rows)


# --------------------------------------------------------------------------- HUD Overlay Text
def title_text(form: str = "gather") -> str:
    return f"METEOR-2 on BOS Eagle-N A0 (5x4)  |  Autoware RViz2  |  {form}"


def summary_text(
    resp: Mapping[str, Any],
    *,
    scene: str,
    frame: int,
    total_frames: int,
    speed_mps: float,
    round_trip_ms: float,
    dropped: int,
    data_note: str,
    occ_voxels: int,
    ade_3s: Optional[float] = None,
    has_gt_path: bool = True,
) -> str:
    dets = resp["detections"]
    nveh = sum(1 for o in dets if o["label"] == "VEHICLE")
    nvru = len(dets) - nveh
    tl = resp["traffic_light"]
    probs = tl.get("probs") or []
    tl_p = max(probs) if probs else 0.0
    plan = resp["plan"]
    mp = plan["mode_probs"]
    mode_txt = f"mode {plan['mode']}" + (f" (p={mp[plan['mode']]:.2f})" if plan["mode"] < len(mp) else "")
    t = resp["timing_ms"]
    dev_ms = float(t.get("device", float("nan")))
    srv_ms = float(t.get("total", float("nan")))
    dev_fps = (1000.0 / dev_ms) if (math.isfinite(dev_ms) and dev_ms > 0.0) else 0.0
    traj = resp.get("trajectory_6s") or resp["trajectory"]
    dist = math.hypot(*traj[-1]) if traj else 0.0
    horizon = len(traj) * (plan.get("dt") or 0.5)
    ade_txt = f"  |  3s ADE {ade_3s:.2f} m" if ade_3s is not None else ""
    legend = "green: METEOR 2 plan" + (" | yellow: actual drive" if has_gt_path else "") + \
             " | blue: vehicle | pink: VRU | boxes: 3D occ"
    lines = [
        f"{scene}   frame {frame}/{total_frames}   ego {speed_mps * 3.6:.1f} km/h ({speed_mps:.1f} m/s)",
        f"{data_note}; ego TF interpolated to 30 Hz",
        f"objects: {nveh} vehicles, {nvru} VRU  |  traffic light: {tl.get('state', 'none')} ({tl_p:.2f})  |  3D occ: {occ_voxels} voxels",
        f"plan ({horizon:.0f}s): {mode_txt}, {dist:.1f} m  |  steer {plan['steer']:+.3f} rad  |  brake p={plan['brake_prob']:.2f}{ade_txt}",
        f"BOS Eagle-N A0 (20 cores): device {dev_ms:.0f} ms ({dev_fps:.1f} FPS) | server {srv_ms:.0f} ms | RTT {round_trip_ms:.0f} ms | skipped {dropped}",
        legend,
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- Lexus COLLADA (.dae) decimator
def _dae_array(text: str, kind: str, ident: str) -> Tuple[int, int, Any]:
    m = re.search(r'<%s id="%s"[^>]*>([^<]*)</%s>' % (kind, re.escape(ident), kind), text)
    if not m:
        raise ValueError(f"no <{kind} id={ident}>")
    return m.start(1), m.end(1), np.array(m.group(1).split(), dtype=np.float64)


def decimate_dae(text: str, max_triangles: int = 20000) -> Tuple[str, Dict[str, Any]]:
    """Vertex-cluster decimation for Autoware's lexus.dae (143k -> ~18k tris for smooth 30 fps software GL)."""
    tris = re.findall(r"<triangles\b[^>]*>", text)
    if len(tris) != 1:
        raise ValueError(f"expected one <triangles>, got {len(tris)}")
    inputs = re.findall(r'<input offset="(\d+)" semantic="(\w+)" source="#([^"]+)"/>', text)
    sem = {name: (int(off), src) for off, name, src in inputs}
    if set(sem) != {"VERTEX", "TEXCOORD"} or sorted(o for o, _ in sem.values()) != [0, 1]:
        raise ValueError(f"expected VERTEX and TEXCOORD inputs, got {inputs}")
    vsrc = re.search(
        r'<vertices id="%s">\s*<input semantic="POSITION" source="#([^"]+)"/>' % re.escape(sem["VERTEX"][1]), text
    )
    if not vsrc:
        raise ValueError("no POSITION source for vertices")
    ps, pe, P = _dae_array(text, "float_array", vsrc.group(1) + "-array")
    us, ue, U = _dae_array(text, "float_array", sem["TEXCOORD"][1] + "-array")
    pm = re.search(r"<triangles\b[^>]*>.*?<p>([^<]*)</p>", text, re.S)
    if not pm:
        raise ValueError("no <p> in <triangles>")
    idx = np.array(pm.group(1).split(), dtype=np.int64).reshape(-1, 3, 2)
    P, U = P.reshape(-1, 3), U.reshape(-1, 2)
    pi, ui = idx[:, :, sem["VERTEX"][0]], idx[:, :, sem["TEXCOORD"][0]]
    lo, diag = P.min(0), float(np.linalg.norm(P.max(0) - P.min(0)))
    best = None
    for k in range(8, -5, -1):
        cell = diag / 25.0 / 2 ** (k / 2)
        g = np.floor((P - lo) / cell).astype(np.int64)
        _, cl = np.unique(g, axis=0, return_inverse=True)
        cl = cl.reshape(-1)
        c = cl[pi]
        keep = (c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 0] != c[:, 2])
        c, u = c[keep], ui[keep]
        r = np.argmin(c, axis=1)
        key = np.stack([c[np.arange(len(c)), (r + j) % 3] for j in range(3)], 1)
        _, first = np.unique(key, axis=0, return_index=True)
        first.sort()
        if len(first) <= max_triangles or k == -4:
            best = (cell, cl, c[first], u[first])
            break
    cell, cl, c, u = best
    n = int(cl.max()) + 1
    cnt = np.bincount(cl, minlength=n).astype(np.float64)
    mean = np.stack([np.bincount(cl, weights=P[:, j], minlength=n) / np.maximum(cnt, 1) for j in range(3)], 1)
    used_p, c2 = np.unique(c, return_inverse=True)
    used_u, u2 = np.unique(u, return_inverse=True)
    newP, newU = mean[used_p], U[used_u]
    out_idx = np.empty((len(c), 3, 2), np.int64)
    out_idx[:, :, sem["VERTEX"][0]] = c2.reshape(-1, 3)
    out_idx[:, :, sem["TEXCOORD"][0]] = u2.reshape(-1, 3)

    def nums(a, fmt):
        return " ".join(fmt % v for v in a.reshape(-1))

    edits = sorted([
        (ps, pe, nums(newP, "%.5f")),
        (us, ue, nums(newU, "%.6f")),
        (pm.start(1), pm.end(1), " ".join(map(str, out_idx.reshape(-1).tolist()))),
    ], reverse=True)
    out = text
    for a, b, rep in edits:
        out = out[:a] + rep + out[b:]
    pid, uid = vsrc.group(1) + "-array", sem["TEXCOORD"][1] + "-array"
    out = re.sub(r'(<float_array id="%s" count=")\d+(")' % re.escape(pid), r"\g<1>%d\2" % newP.size, out)
    out = re.sub(r'(<float_array id="%s" count=")\d+(")' % re.escape(uid), r"\g<1>%d\2" % newU.size, out)
    out = re.sub(r'(<source id="%s".*?<accessor[^>]*count=")\d+(")' % re.escape(vsrc.group(1)),
                 r"\g<1>%d\2" % len(newP), out, count=1, flags=re.S)
    out = re.sub(r'(<source id="%s".*?<accessor[^>]*count=")\d+(")' % re.escape(sem["TEXCOORD"][1]),
                 r"\g<1>%d\2" % len(newU), out, count=1, flags=re.S)
    out = re.sub(r'(<triangles\b[^>]*count=")\d+(")', r"\g<1>%d\2" % len(c), out, count=1)
    return out, {
        "triangles_in": int(len(idx)),
        "triangles_out": int(len(c)),
        "vertices_in": int(len(P)),
        "vertices_out": int(len(newP)),
        "cell_m": round(cell, 4),
    }


# --------------------------------------------------------------------------- Qt5 QMainWindow state & RViz2 config
def _qstring(s: str) -> bytes:
    b = s.encode("utf-16-be")
    return len(b).to_bytes(4, "big") + b


def _i32(v: int) -> bytes:
    return int(v).to_bytes(4, "big", signed=True)


def qt_window_state(
    area: int,
    widgets: Sequence[Tuple[str, int]],
    dock_size: Tuple[int, int],
    central_size: Tuple[int, int],
) -> str:
    orient = 2 if area in (0, 1) else 1
    out = bytearray(_i32(0xFF) + _i32(0))
    out += bytes([0xFD]) + _i32(1) + _i32(area) + _i32(dock_size[0]) + _i32(dock_size[1])
    out += bytes([0xFC, orient]) + _i32(len(widgets))
    pos = 0
    for name, size in widgets:
        out += bytes([0xFB]) + _qstring(name) + bytes([1]) + _i32(pos) + _i32(size) + _i32(0) + _i32(0)
        pos += size + 4
    out += _i32(central_size[0]) + _i32(central_size[1])
    for corner in (1, 2, 1, 2):
        out += _i32(corner)
    return out.hex()


_QOS = """          Topic:
            Depth: 5
            Durability Policy: Volatile
            History Policy: Keep Last
            Reliability Policy: {rel}
            Value: {topic}"""


def _cloud(name: str, topic: str, rel: str, transformer: str, style: str, size_m: float, alpha: float,
           color: str = "200; 200; 210", size_px: int = 2) -> str:
    return f"""        - Alpha: {alpha}
          Autocompute Intensity Bounds: true
          Class: rviz_default_plugins/PointCloud2
          Color: {color}
          Color Transformer: {transformer}
          Decay Time: 0
          Enabled: true
          Name: {name}
          Position Transformer: XYZ
          Selectable: false
          Size (Pixels): {size_px}
          Size (m): {size_m}
          Style: {style}
{_QOS.format(rel=rel, topic=topic)}
          Use Fixed Frame: true
          Use rainbow: true
          Value: true"""


def _image(name: str, topic: str) -> str:
    return f"""        - Class: rviz_default_plugins/Image
          Enabled: true
          Max Value: 1
          Median window: 5
          Min Value: 0
          Name: {name}
          Normalize Range: true
{_QOS.format(rel="Reliable", topic=topic)}
          Value: true"""


def _markers(name: str, topic: str) -> str:
    return f"""        - Class: rviz_default_plugins/MarkerArray
          Enabled: true
          Name: {name}
          Namespaces: {{}}
{_QOS.format(rel="Reliable", topic=topic)}
          Value: true"""


def compute_layout_geometry(width: int, height: int, dock_w: int = 0) -> Dict[str, int]:
    """Compute balanced Left 3D viewport & Right camera dock geometry for any WxH display."""
    if dock_w <= 0:
        dock_w = int(round(width * 0.51))
    dock_w = max(460, min(dock_w, width - 560))
    central_w = width - dock_w - 4
    dock_h = max(400, height - 80)
    inner = dock_w - 18
    front_h = int(round(inner * 540 / 960)) + 24
    cams_h = int(round(inner * (2 * 162) / (4 * 288))) + 24
    if front_h + cams_h + 12 > dock_h:
        scale = (dock_h - 60) / float(front_h + cams_h - 48)
        front_h = int(round((front_h - 24) * scale)) + 24
        cams_h = int(round((cams_h - 24) * scale)) + 24
    return {
        "width": width,
        "height": height,
        "dock_w": dock_w,
        "dock_h": dock_h,
        "central_w": central_w,
        "front_h": front_h,
        "cams_h": cams_h,
        "overlay_w": max(480, min(860, central_w - 20)),
    }


def rviz_config(
    width: int = 1660,
    height: int = 960,
    dock_w: int = 0,
    view_distance: float = 44.0,
    view_pitch: float = 0.85,
    focal_x: float = 8.0,
    frame_rate: int = 30,
) -> str:
    """Generate native Autoware RViz2 config for METEOR-2 on BOS Eagle-N A0."""
    geo = compute_layout_geometry(width, height, dock_w)
    names = ("Front camera (annotated)", "All 8 cameras")
    state = qt_window_state(
        1,
        [(names[0], geo["front_h"]), (names[1], geo["cams_h"])],
        (geo["dock_w"], geo["dock_h"]),
        (geo["central_w"], geo["dock_h"]),
    )
    parts = [
        _cloud("Lane map road", "/meteor/lane/road", "Reliable", "RGB8", "Flat Squares", 0.42, 1.0),
        _cloud("Lane map markings", "/meteor/lane/markings", "Reliable", "RGB8", "Flat Squares", 0.20, 1.0),
        _cloud("METEOR 2 occupancy", "/meteor/occupancy", "Reliable", "RGB8", "Boxes", 0.36, 0.55),
        _markers("Ego vehicle", "/meteor/ego_marker"),
        _markers("METEOR 2 plan", "/meteor/plan_modes"),
        f"""        - Class: autoware_perception_rviz_plugin/PredictedObjects
          Color: 30; 144; 255
          Enabled: true
          Line Width: 0.2
          Name: METEOR 2 objects
          Namespaces: {{}}
          Path:
            Path Confidence: false
            Path Footprint: false
            Path Resolution: Normal
            Predicted Path: true
          Per Class Color:
            ANIMAL: 255; 105; 180
            BUS: 30; 144; 255
            CAR: 30; 144; 255
            CYCLIST: 255; 192; 203
            HAZARD: 255; 69; 0
            MOTORCYCLE: 255; 192; 203
            PEDESTRIAN: 255; 192; 203
            TRAILER: 30; 144; 255
            TRUCK: 30; 144; 255
            UNKNOWN: 255; 255; 255
            Value: true
          Shape:
            BBox Footprint: false
            Mesh:
              Signal Lights: false
              Value: true
            Shape Type: Skeleton 3D
          Text:
            Acceleration: false
            Existence Probability: false
            Label: false
            UUID: false
            Velocity: false
{_QOS.format(rel="Reliable", topic="/perception/object_recognition/meteor/objects")}
          Value: true
          Vector:
            Twist: false
            Yaw Rate: false""",
        f"""        - Alpha: 0.85
          Buffer Length: 1
          Class: rviz_default_plugins/Path
          Color: 255; 214; 0
          Enabled: true
          Head Diameter: 0.3
          Head Length: 0.2
          Length: 0.3
          Line Style: Billboards
          Line Width: 0.3
          Name: Logged path (actual drive)
          Offset:
            X: 0
            Y: 0
            Z: 0.12
          Pose Color: 255; 214; 0
          Pose Style: None
          Radius: 0.03
          Shaft Diameter: 0.1
          Shaft Length: 0.1
{_QOS.format(rel="Reliable", topic="/meteor_demo/logged_path")}
          Value: true""",
    ]
    for name, topic in (("BOS A0 title", "/meteor/overlay_title"), ("BOS A0 telemetry", "/meteor/overlay")):
        parts.append(f"""        - Class: rviz_2d_overlay_plugins/TextOverlay
          Enabled: true
          Name: {name}
          Overtake BG Color Properties: false
          Overtake FG Color Properties: false
          Overtake Position Properties: false
{_QOS.format(rel="Reliable", topic=topic)}
          Value: true""")
    parts.extend([
        _image(names[0], "/meteor/debug/front_image"),
        _image(names[1], "/meteor/debug/cameras"),
    ])
    displays = "\n".join(parts)
    return f"""Panels: []
Visualization Manager:
  Class: ""
  Displays:
{displays}
  Enabled: true
  Global Options:
    Background Color: 12; 15; 20
    Fixed Frame: map
    Frame Rate: {int(frame_rate)}
  Name: root
  Tools:
    - Class: rviz_default_plugins/MoveCamera
  Transformation:
    Current:
      Class: rviz_default_plugins/TF
  Value: true
  Views:
    Current:
      Class: rviz_default_plugins/ThirdPersonFollower
      Distance: {view_distance}
      Enable Stereo Rendering:
        Stereo Eye Separation: 0.06
        Stereo Focal Distance: 1
        Swap Stereo Eyes: false
        Value: false
      Focal Point:
        X: {focal_x}
        Y: 0
        Z: 0
      Focal Shape Fixed Size: true
      Focal Shape Size: 0.05
      Invert Z Axis: false
      Name: Current View
      Near Clip Distance: 2.0
      Pitch: {view_pitch}
      Target Frame: base_link
      Value: ThirdPersonFollower (rviz_default_plugins)
      Yaw: 3.141592653589793
    Saved: ~
Window Geometry:
  {names[1]}:
    collapsed: false
  {names[0]}:
    collapsed: false
  Height: {geo["height"]}
  Hide Left Dock: true
  Hide Right Dock: false
  QMainWindow State: {state}
  Width: {geo["width"]}
  X: 0
  Y: 0
"""


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="METEOR-2 RViz2 config & mesh helper")
    ap.add_argument("--make-rviz-config", metavar="OUT", help="Write native Autoware RViz2 config to OUT")
    ap.add_argument("--size", default="1660x960", help="RViz2 window WxH (default: 1660x960)")
    ap.add_argument("--dock-width", type=int, default=0, help="Right camera dock width (0 = auto)")
    ap.add_argument("--frame-rate", type=int, default=30, help="RViz2 render FPS (default: 30)")
    ap.add_argument("--make-ego-mesh", metavar="DIR", help="Write decimated copy of lexus.dae + textures to DIR")
    ap.add_argument("--mesh-src", help="Path to source lexus.dae")
    ap.add_argument("--max-triangles", type=int, default=20000)
    a = ap.parse_args(argv)

    if a.make_rviz_config:
        w, h = (int(v) for v in a.size.lower().split("x"))
        geo = compute_layout_geometry(w, h, a.dock_width)
        Path(a.make_rviz_config).write_text(
            rviz_config(w, h, a.dock_width, frame_rate=a.frame_rate),
            encoding="utf-8",
        )
        print(
            f"wrote {a.make_rviz_config} ({w}x{h}, 3D={geo['central_w']}px, "
            f"dock={geo['dock_w']}px, overlay_w={geo['overlay_w']}px, {a.frame_rate} fps)"
        )
        return 0
    if a.make_ego_mesh:
        if not a.mesh_src:
            ap.error("--make-ego-mesh requires --mesh-src")
        src = Path(a.mesh_src).read_text(encoding="utf-8")
        out, st = decimate_dae(src, a.max_triangles)
        out_dir = Path(a.make_ego_mesh)
        out_dir.mkdir(parents=True, exist_ok=True)
        for img in re.findall(r"<init_from>([^<#]+\.(?:jpg|jpeg|png))</init_from>", src):
            shutil.copy(Path(a.mesh_src).parent / img, out_dir / Path(img).name)
            out = out.replace(f"<init_from>{img}</init_from>", f"<init_from>{Path(img).name}</init_from>")
        dst = out_dir / Path(a.mesh_src).name
        dst.write_text(out, encoding="utf-8")
        print(f"{dst}: {st['triangles_in']} -> {st['triangles_out']} triangles (cell {st['cell_m']} m)")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
