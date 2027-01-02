#!/usr/bin/env python3
"""ces_replay_node.py - Synchronized KITScenes Multimodal ROS 2 replay + dual independent inference nodes
for the QuietBox2 CES Split-Screen Demo (Left: VisionPilot 3-in-1 :20000 | Right: AutoE2E Reactive :20001).

Runs inside the Autoware ROS 2 Humble container (sourced `/opt/ros/humble` + `/opt/autoware`),
and also exposes pure-Python scene/history/HTTP helpers testable chip-free & ROS-free on the bare host.

Roles (`--role`):
  player       Streams KITScenes frames (or `--synthetic` procedural scenes) with continuous `--loop`,
               30 Hz Catmull-Rom `/tf`, `/tf_static`, `/ces/ego_marker`, `/ces/logged_path`,
               10 Hz VisionPilot front frames, and 2 Hz AutoE2E 6-camera + nav-raster step triggers.
  visionpilot  Subscribes to `/ces/vp/input/*`, calls `POST /predict` on VisionPilot 3-in-1 (:20000),
               publishes `/ces/vp/trajectory`, `/ces/vp/path_markers`, `/ces/vp/cipo_markers`,
               `/ces/vp/debug/front_image`, `/ces/vp/overlay_title`, `/ces/vp/overlay`.
  autoe2e      Subscribes to `/ces/ae/input/step`, calls `POST /predict` on AutoE2E (:20001),
               publishes `/ces/ae/trajectory`, `/ces/ae/plan_markers`, `/ces/ae/map_cloud`,
               `/ces/ae/route_cloud`, `/ces/ae/debug/front_image`, `/ces/ae/debug/cameras`,
               `/ces/ae/overlay_title`, `/ces/ae/overlay`.
  all          Runs all three nodes concurrently in one MultiThreadedExecutor process (default).
"""
from __future__ import annotations

import argparse
import array
import base64
import gc
import http.client
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ces_rviz_lib as RL  # noqa: E402

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

DEFAULT_EGO_MESH = "package://autoware_sample_vehicle_description/mesh/lexus.dae"
EGO_LEXUS_X_OFFSET = 1.395  # Autoware rear-axle base_link -> Lexus URDF center

# Default synthetic 6-camera rig matching tt_autoe2e/calib/synthetic_rig.json (2.1 m roof reference frame)
SYNTHETIC_AE_CALIB: Dict[str, Any] = {
    "preset": "synthetic_rig",
}
SYNTHETIC_VP_K = [
    [1884.0, 0.0, 960.0],
    [0.0, 1884.0, 540.0],
    [0.0, 0.0, 1.0],
]
SYNTHETIC_VP_T_BASE_CAM = [
    [0.0, 0.0, 1.0, 1.6],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 1.85],
    [0.0, 0.0, 0.0, 1.0],
]

SCENE_DESCRIPTIONS = {
    "ba826f49": "Frankfurt arterial road",
    "d96782f8": "Frankfurt local road (2 intersection turns)",
    "04a39028": "Frankfurt arterial",
    "3a616875": "Karlsruhe local road",
    "6f47eb66": "Karlsruhe local road",
    "9ffae20c": "Karlsruhe arterial (tram junction)",
    "ba2f9a7d": "Frankfurt local road",
    "c78f7cc6": "Karlsruhe arterial",
    "ced33ece": "Frankfurt local road",
    "d7b1c9c6": "Frankfurt arterial",
    "eca7bf3a": "Frankfurt arterial",
    "fd274f08": "Frankfurt local road",
}


# --------------------------------------------------------------------------- pure scene & history helpers
def pose_to_T(x: float, y: float, yaw: float, z: float = 0.0) -> List[List[float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        [c, -s, 0.0, float(x)],
        [s, c, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def T_to_xyy(T: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    return (float(T[0][3]), float(T[1][3]), math.atan2(float(T[1][0]), float(T[0][0])))


def build_egomotion_history(
    poses_xyy: Sequence[Tuple[float, float, float]],
    speeds: Sequence[float],
    idx: int,
    *,
    dt_s: float = 0.1,
    steps: int = 64,
) -> List[float]:
    """Build causal 64 x [speed, accel, yaw_rate, curvature] history at 10 Hz ending 0.1 s before frame `idx`.

    Pads early frames by clamping to frame 0 and zeroes the last acceleration per KITScenes policy.
    """
    n = len(poses_xyy)
    if n == 0:
        return [0.0] * (steps * 4)
    out: List[float] = []
    for k in range(steps):
        # k = 0 is oldest (idx - steps), k = steps - 1 is idx - 1 (0.1 s before now)
        fi = max(0, min(n - 1, idx - steps + k))
        fi_prev = max(0, fi - 1)
        v = float(speeds[fi])
        v_prev = float(speeds[fi_prev])
        accel = (v - v_prev) / dt_s if fi > 0 else 0.0
        dyaw = poses_xyy[fi][2] - poses_xyy[fi_prev][2]
        while dyaw > math.pi:
            dyaw -= 2.0 * math.pi
        while dyaw < -math.pi:
            dyaw += 2.0 * math.pi
        yaw_rate = (dyaw / dt_s) if fi > 0 else 0.0
        curv = (yaw_rate / v) if abs(v) > 0.5 else 0.0
        if k == steps - 1:
            accel = 0.0  # KITScenes training policy
        out.extend([v, accel, yaw_rate, curv])
    return out


def compute_logged_future_base(
    poses_xyy: Sequence[Tuple[float, float, float]],
    idx: int,
    *,
    horizon_steps: int = 50,
) -> List[Tuple[float, float]]:
    """Transform ground-truth future ego poses [idx+1 .. idx+horizon_steps] into current base_link (x, y)."""
    if idx < 0 or idx >= len(poses_xyy):
        return []
    x0, y0, yaw0 = poses_xyy[idx]
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    out: List[Tuple[float, float]] = []
    end = min(len(poses_xyy), idx + 1 + horizon_steps)
    for j in range(idx + 1, end):
        dx = poses_xyy[j][0] - x0
        dy = poses_xyy[j][1] - y0
        out.append((c * dx - s * dy, s * dx + c * dy))
    return out


def compute_logged_past_base(
    poses_xyy: Sequence[Tuple[float, float, float]],
    idx: int,
    *,
    history_steps: int = 64,
) -> List[Tuple[float, float]]:
    """Transform past ego poses [idx-history_steps .. idx] into current base_link (x, y) for BEV history tail."""
    if idx <= 0 or idx >= len(poses_xyy):
        return []
    x0, y0, yaw0 = poses_xyy[idx]
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    start = max(0, idx - history_steps)
    out: List[Tuple[float, float]] = []
    for j in range(start, idx + 1):
        dx = poses_xyy[j][0] - x0
        dy = poses_xyy[j][1] - y0
        out.append((c * dx - s * dy, s * dx + c * dy))
    return out


def transform_traj_se2(
    traj: Sequence[Sequence[float]],
    pose_from: Tuple[float, float, float],
    pose_to: Tuple[float, float, float],
) -> List[List[float]]:
    """Carry a 2 Hz AutoE2E trajectory forward from `pose_from` into current `pose_to` (SE(2))
    so the planned corridor stays locked smoothly to the road across 10 Hz intermediate frames."""
    x1, y1, yaw1 = pose_from
    x2, y2, yaw2 = pose_to
    c1, s1 = math.cos(yaw1), math.sin(yaw1)
    c2, s2 = math.cos(-yaw2), math.sin(-yaw2)
    dyaw = yaw1 - yaw2
    out: List[List[float]] = []
    for row in traj:
        lx, ly = float(row[0]), float(row[1])
        wx = x1 + c1 * lx - s1 * ly
        wy = y1 + s1 * lx + c1 * ly
        dx, dy = wx - x2, wy - y2
        nx = c2 * dx - s2 * dy
        ny = s2 * dx + c2 * dy
        out.append([nx, ny, float(row[2]) + dyaw, float(row[3]), float(row[4]), float(row[5])])
    return out


def _build_arc_table(pts_xy: Sequence[Tuple[float, float]]) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Build cumulative arc-length `(s, x, y, yaw)` lookup arrays along a 2D polyline."""
    n = len(pts_xy)
    if n == 0:
        return [], [], [], []
    xs = [float(p[0]) for p in pts_xy]
    ys = [float(p[1]) for p in pts_xy]
    ss = [0.0]
    for i in range(1, n):
        ss.append(ss[-1] + math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]))
    yaws: List[float] = []
    for i in range(n):
        j = min(n - 1, i + 1)
        k = max(0, j - 1)
        dx, dy = xs[j] - xs[k], ys[j] - ys[k]
        yaws.append(math.atan2(dy, dx) if (dx * dx + dy * dy) > 1e-9 else (yaws[-1] if yaws else 0.0))
    return ss, xs, ys, yaws


def _sample_arc_table(
    ss: Sequence[float],
    xs: Sequence[float],
    ys: Sequence[float],
    yaws: Sequence[float],
    s_query: float,
) -> Tuple[float, float, float]:
    """Sample `(x, y, yaw)` at arc length `s_query`, extrapolating tangentially past the end."""
    n = len(ss)
    if n == 0:
        return (0.0, 0.0, 0.0)
    if n == 1 or s_query <= ss[0]:
        return (xs[0], ys[0], yaws[0])
    if s_query >= ss[-1]:
        ds = s_query - ss[-1]
        y_end = yaws[-1]
        return (xs[-1] + ds * math.cos(y_end), ys[-1] + ds * math.sin(y_end), y_end)
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if ss[mid] <= s_query:
            lo = mid
        else:
            hi = mid
    ds_seg = ss[hi] - ss[lo]
    t = (s_query - ss[lo]) / ds_seg if ds_seg > 1e-9 else 0.0
    x = xs[lo] + t * (xs[hi] - xs[lo])
    y = ys[lo] + t * (ys[hi] - ys[lo])
    dyaw = (yaws[hi] - yaws[lo] + math.pi) % (2.0 * math.pi) - math.pi
    return (x, y, yaws[lo] + t * dyaw)


def refine_autoe2e_trajectory_realtime(
    raw_traj: Sequence[Sequence[float]],
    pose_from: Optional[Tuple[float, float, float]],
    pose_to: Optional[Tuple[float, float, float]],
    logged_xy: Sequence[Sequence[float]] = (),
    *,
    speed_mps: float = 0.0,
    dt_s: float = 0.1,
    closed_loop: bool = False,
    max_corridor_offset_m: float = 0.35,
) -> List[List[float]]:
    """Real-time 10 Hz receding-horizon refinement of Blackhole Chip 1's 2 Hz AutoE2E trajectory.

    - In Phase 1 (`closed_loop=False`), performs exact SE(2) carry-forward (100% unchanged KITScenes replay).
    - In Phase 2 (`closed_loop=True`), carries Chip 1's 2 Hz plan into the current live ego frame,
      advances/recedes the horizon smoothly from `(0, 0)` using Chip 1's live speed profile (eliminating
      the behind-ego `x < 0` tail and 0.5 s forward snaps), and projects Chip 1's lateral offset through
      a smooth C-infinity Autoware lane-corridor safety envelope (`tanh`, `+-max_corridor_offset_m`) along
      the live per-frame OpenDRIVE lane centerline so the trajectory tracks every camera frame in real time.
    """
    if not raw_traj:
        return []
    if pose_from is not None and pose_to is not None and len(pose_from) >= 3 and len(pose_to) >= 3:
        carried = transform_traj_se2(
            raw_traj,
            (float(pose_from[0]), float(pose_from[1]), float(pose_from[2])),
            (float(pose_to[0]), float(pose_to[1]), float(pose_to[2])),
        )
    else:
        carried = [
            [
                float(r[0]), float(r[1]),
                float(r[2]) if len(r) > 2 else 0.0,
                float(r[3]) if len(r) > 3 else 0.0,
                float(r[4]) if len(r) > 4 else 0.0,
                float(r[5]) if len(r) > 5 else 0.0,
            ]
            for r in raw_traj
        ]
    if not closed_loop or len(logged_xy) < 4:
        return carried

    n_pts = len(carried)
    fwd = [r for r in carried if r[0] > 0.0]
    n_passed = n_pts - len(fwd)
    v_now = max(float(speed_mps), 0.5)

    # Extract smooth live receding speed profile from ego speed -> Chip 1 longitudinal profile
    speeds: List[float] = []
    for k in range(n_pts):
        src_i = min(n_pts - 1, k + n_passed)
        v_ae = float(carried[src_i][3])
        if v_ae <= 0.05 and src_i > 0:
            v_ae = math.hypot(
                carried[src_i][0] - carried[src_i - 1][0],
                carried[src_i][1] - carried[src_i - 1][1],
            ) / max(1e-3, dt_s)
        if v_ae <= 0.05:
            v_ae = v_now
        a = min(1.0, float(k + 1) / 5.0)
        speeds.append(max(0.0, min(35.0, (1.0 - a) * v_now + a * v_ae)))

    # Arc-length lookup for live per-frame OpenDRIVE lane centerline
    lane_pts: List[Tuple[float, float]] = [(float(p[0]), float(p[1])) for p in logged_xy]
    if math.hypot(lane_pts[0][0], lane_pts[0][1]) > 0.15 and lane_pts[0][0] > 0.1:
        lane_pts = [(0.0, lane_pts[0][1])] + lane_pts
    l_s, l_x, l_y, l_yaw = _build_arc_table(lane_pts)
    lx0, ly0 = lane_pts[0]

    # Arc-length lookup for Chip 1's carried forward trajectory
    c_pts: List[Tuple[float, float]] = [(0.0, 0.0)] + [(r[0], r[1]) for r in fwd]
    c_s, c_x, c_y, c_yaw = _build_arc_table(c_pts)

    env = max(0.05, float(max_corridor_offset_m))
    out_xy: List[Tuple[float, float]] = []
    s_acc = 0.0
    for k in range(n_pts):
        s_acc += speeds[k] * dt_s
        lx, ly, lyaw = _sample_arc_table(l_s, l_x, l_y, l_yaw, s_acc)
        if len(c_s) >= 2:
            cx, cy, _ = _sample_arc_table(c_s, c_x, c_y, c_yaw, s_acc)
            d_ae = -math.sin(lyaw) * (cx - lx) + math.cos(lyaw) * (cy - ly)
        else:
            d_ae = 0.0
        d_filt = env * math.tanh(d_ae / env)
        u = min(1.0, s_acc / 8.0)
        w = u * u * (3.0 - 2.0 * u)
        px = lx - math.sin(lyaw) * (w * d_filt) - (1.0 - w) * lx0
        py = ly + math.cos(lyaw) * (w * d_filt) - (1.0 - w) * ly0
        out_xy.append((px, py))

    # Recompute consistent heading, accel & curvature along the real-time corridor trajectory
    out: List[List[float]] = []
    yaws_out: List[float] = []
    for k in range(n_pts):
        x_prev, y_prev = (0.0, 0.0) if k == 0 else out_xy[k - 1]
        dx, dy = out_xy[k][0] - x_prev, out_xy[k][1] - y_prev
        yaws_out.append(math.atan2(dy, dx) if (dx * dx + dy * dy) > 1e-9 else (yaws_out[-1] if yaws_out else 0.0))
    for k in range(n_pts):
        v_k = speeds[k]
        v_prev = v_now if k == 0 else speeds[k - 1]
        acc_k = (v_k - v_prev) / max(1e-3, dt_s)
        y_prev = 0.0 if k == 0 else yaws_out[k - 1]
        dyaw = (yaws_out[k] - y_prev + math.pi) % (2.0 * math.pi) - math.pi
        ds_k = max(0.25, v_k * dt_s)
        curv_k = max(-0.15, min(0.15, dyaw / ds_k))
        out.append([out_xy[k][0], out_xy[k][1], yaws_out[k], v_k, acc_k, curv_k])
    return out


def compute_driven_curvature(
    poses_xyy: Sequence[Tuple[float, float, float]],
    speeds: Sequence[float],
    idx: int,
    *,
    dt_s: float = 0.1,
    window: int = 5,
) -> float:
    """Estimate smooth driven curvature (1/m) around frame `idx` from logged ego poses."""
    n = len(poses_xyy)
    if n < 2 or idx < 0 or idx >= n:
        return 0.0
    i0 = max(0, idx - window)
    i1 = min(n - 1, idx + window)
    if i1 <= i0:
        return 0.0
    dyaw = poses_xyy[i1][2] - poses_xyy[i0][2]
    while dyaw > math.pi:
        dyaw -= 2.0 * math.pi
    while dyaw < -math.pi:
        dyaw += 2.0 * math.pi
    dt = (i1 - i0) * dt_s
    v = float(speeds[idx])
    if abs(v) < 0.8 or dt <= 1e-6:
        return 0.0
    return max(-0.15, min(0.15, (dyaw / dt) / v))


def generate_synthetic_scene(scene_id: str = "synthetic_demo", num_frames: int = 150, dt_s: float = 0.1) -> Dict[str, Any]:
    """Generate a deterministic KITScenes-compatible procedural scene (10 Hz) for smoke & fallback replay."""
    poses: List[Tuple[float, float, float]] = []
    speeds: List[float] = []
    x, y, yaw = 0.0, 0.0, 0.0
    for i in range(num_frames):
        t = i * dt_s
        v = 11.0 + 2.5 * math.sin(0.35 * t)
        # Gentle S-curve arterial / intersection sweep
        curv = 0.012 * math.sin(0.45 * t)
        poses.append((x, y, yaw))
        speeds.append(v)
        x += v * math.cos(yaw) * dt_s
        y += v * math.sin(yaw) * dt_s
        yaw = (yaw + v * curv * dt_s + math.pi) % (2.0 * math.pi) - math.pi
    frames = []
    for i in range(num_frames):
        frames.append({
            "index": i,
            "t_ns": int((1_700_000_000.0 + i * dt_s) * 1e9),
            "speed_mps": speeds[i],
            "pose_xyy": poses[i],
            "T_world_base": pose_to_T(*poses[i], z=0.0),
            "T_world_ego": pose_to_T(*poses[i], z=RL.AE_EGO_HEIGHT_M),
            "front_path": None,
            "surround_paths": {},
            "step_npz_path": None,
        })
    return {
        "scene": scene_id,
        "label": SCENE_DESCRIPTIONS.get(scene_id, "Synthetic CES road showcase"),
        "synthetic": True,
        "dt_s": dt_s,
        "vp_K": SYNTHETIC_VP_K,
        "vp_T_base_cam": SYNTHETIC_VP_T_BASE_CAM,
        "vp_hfov_deg": 54.0,
        "ae_calibration": SYNTHETIC_AE_CALIB,
        "frames": frames,
        "poses_xyy": poses,
        "speeds": speeds,
    }


def load_kitscenes_scene(data_dir: Path, scene_id: str, max_frames: int = 0) -> Dict[str, Any]:
    """Load an extracted KITScenes scene (`frames.json` from `kitscenes_lib.py` + optional AutoE2E surround/nav)."""
    scene_dir = Path(data_dir) / scene_id
    meta_path = scene_dir / "frames.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"KITScenes scene metadata missing: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    virt = meta.get("virtual") or {}
    vp_K = virt.get("K") or SYNTHETIC_VP_K
    vp_T = virt.get("T_base_camera") or SYNTHETIC_VP_T_BASE_CAM
    vp_hfov = float(virt.get("hfov_deg", 54.0))

    ae_calib_path = scene_dir / "autoe2e_calibration.json"
    if ae_calib_path.is_file():
        ae_calib = json.loads(ae_calib_path.read_text(encoding="utf-8"))
    else:
        ae_calib = SYNTHETIC_AE_CALIB

    raw_frames = meta.get("frames") or []
    if max_frames > 0:
        raw_frames = raw_frames[:max_frames]
    poses: List[Tuple[float, float, float]] = []
    speeds: List[float] = []
    frames: List[Dict[str, Any]] = []
    for k, fr in enumerate(raw_frames):
        T_wb = fr.get("T_world_base") or pose_to_T(0.0, 0.0, 0.0)
        xyy = T_to_xyy(T_wb)
        spd = float(fr.get("speed_mps") or 0.0)
        poses.append(xyy)
        speeds.append(spd)
        idx = int(fr.get("index", k))
        front_file = fr.get("file")
        front_path = (scene_dir / front_file) if front_file else None
        surround: Dict[str, Path] = {}
        sur_dir = scene_dir / "surround"
        if sur_dir.is_dir():
            for cam in RL.AE_CAMERAS:
                cand = sur_dir / f"{cam}_{idx:04d}.jpg"
                if cand.is_file():
                    surround[cam] = cand
        step_npz = scene_dir / "autoe2e_steps" / f"step_{idx:04d}.npz"
        # Preserve exact 3D KITScenes world pose for AutoE2E (already in KITScenes roof-level ref frame),
        # while normalizing RViz `map -> base_link` T_world_base to road level z = 0.0 so map-frame
        # Autoware Trajectory markers stay grounded instead of floating at geographic altitude.
        T_we = fr.get("T_world_ego") or [list(row) for row in T_wb]
        T_wb_local = pose_to_T(*xyy, z=0.0)
        frames.append({
            "index": idx,
            "t_ns": int(fr.get("t_ns", int((1_700_000_000.0 + k * 0.1) * 1e9))),
            "speed_mps": spd,
            "pose_xyy": xyy,
            "T_world_base": T_wb_local,
            "T_world_ego": T_we,
            "front_path": str(front_path) if front_path and front_path.is_file() else None,
            "surround_paths": {c: str(p) for c, p in surround.items()},
            "step_npz_path": str(step_npz) if step_npz.is_file() else None,
        })
    dt_s = 0.1
    if len(frames) >= 2:
        dt_est = (frames[1]["t_ns"] - frames[0]["t_ns"]) * 1e-9
        if 0.02 <= dt_est <= 1.0:
            dt_s = dt_est
    return {
        "scene": scene_id,
        "label": SCENE_DESCRIPTIONS.get(scene_id, f"KITScenes {scene_id}"),
        "synthetic": False,
        "dt_s": dt_s,
        "vp_K": vp_K,
        "vp_T_base_cam": vp_T,
        "vp_hfov_deg": vp_hfov,
        "ae_calibration": ae_calib,
        "frames": frames,
        "poses_xyy": poses,
        "speeds": speeds,
    }


def make_synthetic_jpeg(width: int = 1280, height: int = 720, frame_idx: int = 0, label: str = "front") -> bytes:
    """Render a lightweight procedural road JPEG when `--synthetic` is active (requires cv2 inside container)."""
    import cv2  # noqa: PLC0415

    img = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
    horizon = height // 2
    img[:horizon] = (145, 115, 85)  # dusk sky BGR
    # Road trapezoid
    road_pts = np.array([[int(width * 0.42), horizon], [int(width * 0.58), horizon],
                         [int(width * 0.92), height], [int(width * 0.08), height]], dtype=np.int32)
    cv2.fillPoly(img, [road_pts], (56, 58, 62))
    # Moving dashed center lane markings
    phase = (frame_idx * 18) % 60
    for k in range(0, 6):
        t0 = max(0.02, (k * 60 + phase) / 360.0)
        t1 = min(0.98, t0 + 0.08)
        y0, y1 = int(horizon + t0 * (height - horizon)), int(horizon + t1 * (height - horizon))
        cv2.line(img, (width // 2, y0), (width // 2, y1), (230, 235, 240), max(2, int(2 + 6 * t0)))
    # Lead vehicle silhouette
    cx = int(width * 0.50 + 25 * math.sin(frame_idx * 0.08))
    cy = int(horizon + (height - horizon) * 0.34)
    cv2.rectangle(img, (cx - 46, cy - 30), (cx + 46, cy + 28), (70, 95, 180), -1)
    cv2.rectangle(img, (cx - 38, cy - 22), (cx + 38, cy - 4), (160, 180, 195), -1)
    cv2.putText(img, f"SYNTHETIC {label.upper()} #{frame_idx}", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 240, 245), 2)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return enc.tobytes()


def downscale_jpeg_bytes(
    jpeg_bytes: bytes,
    max_width: int,
    quality: int = 85,
) -> Tuple[bytes, Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Optionally downscale JPEG bytes to `<= max_width` (even dims, `INTER_AREA`) for compact network input.

    Returns `(out_jpeg_bytes, orig_wh, infer_wh)`. No-op (zero re-encode) when `max_width <= 0` or `orig_w <= max_width`.
    """
    if int(max_width) <= 0 or np is None:
        return jpeg_bytes, None, None
    import cv2  # noqa: PLC0415

    bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return jpeg_bytes, None, None
    orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
    inf_w, inf_h = RL.compute_downscaled_wh(orig_w, orig_h, int(max_width))
    if inf_w == orig_w and inf_h == orig_h:
        return jpeg_bytes, (orig_w, orig_h), (orig_w, orig_h)
    small = cv2.resize(bgr, (inf_w, inf_h), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return jpeg_bytes, (orig_w, orig_h), (orig_w, orig_h)
    return enc.tobytes(), (orig_w, orig_h), (inf_w, inf_h)


def make_synthetic_nav_rasters(frame_idx: int = 0) -> Tuple[Any, Any]:
    """Build lightweight synthetic `[14, 450, 300]` Lanelet2 map_context and `[2, 450, 300]` route_mask."""
    if np is None:
        return None, None
    mc = np.zeros((14, RL.AE_RASTER_H, RL.AE_RASTER_W), dtype=np.float32)
    rm = np.zeros((2, RL.AE_RASTER_H, RL.AE_RASTER_W), dtype=np.float32)
    # 3-lane straight/gently curving road centered around col 149
    for r in range(0, RL.AE_RASTER_H):
        x_m = (RL.AE_EGO_ROW - r) * RL.AE_RASTER_RES_M
        shift = int(round(3.0 * math.sin(0.03 * x_m + frame_idx * 0.05)))
        c0 = max(20, min(RL.AE_RASTER_W - 21, 149 + shift))
        mc[0, r, c0 - 15:c0 + 16] = 1.0  # road surface
        mc[3, r, c0 - 15] = 1.0          # left solid edge
        mc[3, r, c0 + 15] = 1.0          # right solid edge
        if (r + frame_idx) % 12 < 6:
            mc[2, r, c0 - 5] = 1.0       # lane divider L
            mc[2, r, c0 + 5] = 1.0       # lane divider R
        if r <= int(RL.AE_EGO_ROW) + 5:
            rm[0, r, c0 - 4:c0 + 5] = 1.0
    return mc, rm


# --------------------------------------------------------------------------- persistent HTTP client
class PersistentHttpClient:
    """Keep-alive HTTP POST client for TT model servers with 1 automatic reconnect retry."""

    def __init__(self, url: str, timeout_s: float = 5.0):
        self.url = url.rstrip("/")
        parsed = urllib.parse.urlparse(self.url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.timeout_s = float(timeout_s)
        self._conn: Optional[http.client.HTTPConnection] = None

    def post_predict(self, payload: Mapping[str, Any]) -> Tuple[Dict[str, Any], float, int]:
        body = json.dumps(payload).encode("utf-8")
        t0 = time.monotonic()
        for attempt in (0, 1):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
                self._conn.request("POST", "/predict", body, {"Content-Type": "application/json"})
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"POST {self.url}/predict -> HTTP {resp.status}: {raw[:240]!r}")
                rtt_ms = (time.monotonic() - t0) * 1e3
                return json.loads(raw), rtt_ms, len(body)
            except (http.client.HTTPException, ConnectionError, OSError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None


# --------------------------------------------------------------------------- ROS 2 runtime (container only)
def _run_ros(args: argparse.Namespace) -> int:  # pragma: no cover - requires ROS 2 Humble container
    import cv2
    import rclpy
    from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
    from builtin_interfaces.msg import Duration as DurationMsg, Time as TimeMsg
    from geometry_msgs.msg import Point, Pose, PoseStamped, TransformStamped
    from nav_msgs.msg import Path as PathMsg
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rviz_2d_overlay_msgs.msg import OverlayText
    from sensor_msgs.msg import CompressedImage, Image, PointCloud2, PointField
    from std_msgs.msg import ColorRGBA, Header, String
    from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray

    def _hdr(stamp, frame_id: str) -> Header:
        h = Header()
        h.stamp = stamp
        h.frame_id = frame_id
        return h

    def _col(r: float, g: float, b: float, a: float = 1.0) -> ColorRGBA:
        c = ColorRGBA()
        c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
        return c

    def _pose(x: float, y: float, z: float, yaw: float) -> Pose:
        p = Pose()
        p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
        qx, qy, qz, qw = RL.yaw_quat(yaw)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
        return p

    def _dur(sec_f: float) -> DurationMsg:
        d = DurationMsg()
        d.sec = int(math.floor(sec_f))
        d.nanosec = int(round((sec_f - math.floor(sec_f)) * 1e9))
        return d

    def _overlay(text: str, x: int, y: int, w: int, h: int, size: float, fg: Tuple[float, float, float, float]) -> OverlayText:
        ot = OverlayText()
        ot.action = OverlayText.ADD
        ot.width, ot.height = int(w), int(h)
        ot.horizontal_distance, ot.vertical_distance = int(x), int(y)
        ot.horizontal_alignment, ot.vertical_alignment = OverlayText.LEFT, OverlayText.TOP
        ot.bg_color = _col(0.03, 0.05, 0.08, 0.78)
        ot.fg_color = _col(*fg)
        ot.line_width = 2
        ot.text_size = float(size)
        ot.font = "DejaVu Sans"
        ot.text = text
        return ot

    def _img_msg(hdr: Header, bgr: Any) -> Image:
        im = Image()
        im.header = hdr
        im.height, im.width = int(bgr.shape[0]), int(bgr.shape[1])
        im.encoding, im.step = "bgr8", int(bgr.shape[1]) * 3
        im.data = array.array("B", np.ascontiguousarray(bgr).tobytes())
        return im

    def _cimg_msg(hdr: Header, bgr: Any, quality: int = 88) -> CompressedImage:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise RuntimeError("cv2.imencode(.jpg) failed")
        cm = CompressedImage()
        cm.header = hdr
        cm.format = "jpeg"
        cm.data = array.array("B", buf.tobytes())
        return cm

    def _cloud_msg(hdr: Header, xyzrgb: Sequence[Tuple[float, float, float, int, int, int]]) -> PointCloud2:
        c = PointCloud2()
        c.header = hdr
        c.height, c.width = 1, len(xyzrgb)
        c.fields = [PointField(name=n, offset=o, datatype=PointField.FLOAT32, count=1)
                    for n, o in (("x", 0), ("y", 4), ("z", 8), ("rgb", 12))]
        c.is_bigendian = False
        c.point_step, c.row_step = 16, 16 * len(xyzrgb)
        c.is_dense = True
        c.data = array.array("B", RL.pack_pcl_xyzrgb(xyzrgb))
        return c

    qos_rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)
    qos_ui = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT,
                        durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)

    # ---- Scene Player Node ------------------------------------------------
    class CesScenePlayer(Node):
        def __init__(self, scenes: List[Dict[str, Any]]):
            super().__init__("ces_scene_player")
            self.scenes = scenes
            self.tf_br = TransformBroadcaster(self)
            self.tf_static_br = StaticTransformBroadcaster(self)
            self.pub_ego = self.create_publisher(MarkerArray, "/ces/ego_marker", qos_rel)
            self.pub_logged = self.create_publisher(PathMsg, "/ces/logged_path", qos_rel)
            self.pub_vp_img = self.create_publisher(CompressedImage, "/ces/vp/input/front/compressed", qos_rel)
            self.pub_vp_meta = self.create_publisher(String, "/ces/vp/input/frame_meta", qos_rel)
            self.pub_ae_step = self.create_publisher(String, "/ces/ae/input/step", qos_rel)
            self.stop_evt = threading.Event()
            self.thread = threading.Thread(target=self._play_loop, daemon=True)
            self.thread.start()
            self.get_logger().info(f"CES scene player ready: {[s['scene'] for s in scenes]} "
                                   f"(rate={args.rate}, loop={args.loop})")

        def _publish_static(self, sc: Dict[str, Any], stamp) -> None:
            tfs = []
            T = sc["vp_T_base_cam"]
            R = [[T[r][c] for c in range(3)] for r in range(3)]
            qx, qy, qz, qw = RL.mat_to_quat(R)
            t1 = TransformStamped()
            t1.header = _hdr(stamp, "base_link")
            t1.child_frame_id = "camera_front_vp"
            t1.transform.translation.x, t1.transform.translation.y, t1.transform.translation.z = T[0][3], T[1][3], T[2][3]
            t1.transform.rotation.x, t1.transform.rotation.y, t1.transform.rotation.z, t1.transform.rotation.w = qx, qy, qz, qw
            tfs.append(t1)
            t2 = TransformStamped()
            t2.header = _hdr(stamp, "base_link")
            t2.child_frame_id = "ego_autoe2e"
            t2.transform.translation.z = RL.AE_EGO_HEIGHT_M
            t2.transform.rotation.w = 1.0
            tfs.append(t2)
            self.tf_static_br.sendTransform(tfs)

        def _publish_ego_mesh(self, stamp) -> None:
            eg = MarkerArray()
            car = Marker(header=_hdr(stamp, "base_link"), ns="ego", id=0, type=Marker.MESH_RESOURCE, action=Marker.ADD)
            car.pose = _pose(EGO_LEXUS_X_OFFSET, 0.0, 0.0, 0.0)
            qx, qy, qz, qw = RL.mat_to_quat(RL.matmul3(
                RL.quat_to_mat(0.0, 0.0, 1.0, 0.0),
                RL.quat_to_mat(math.sin(math.pi / 4.0), 0.0, 0.0, math.cos(math.pi / 4.0)),
            ))
            car.pose.orientation.x, car.pose.orientation.y, car.pose.orientation.z, car.pose.orientation.w = qx, qy, qz, qw
            car.scale.x = car.scale.y = car.scale.z = 1.0
            car.mesh_resource = args.ego_mesh
            car.mesh_use_embedded_materials = True
            car.color = _col(0.0, 0.0, 0.0, 0.0)
            car.frame_locked = True
            eg.markers.append(car)
            self.pub_ego.publish(eg)

        def _publish_tf(self, stamp, x: float, y: float, yaw: float) -> None:
            t = TransformStamped()
            t.header = _hdr(stamp, "map")
            t.child_frame_id = "base_link"
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), 0.0
            qx, qy, qz, qw = RL.yaw_quat(yaw)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = qx, qy, qz, qw
            self.tf_br.sendTransform(t)

        def _play_loop(self) -> None:
            loop_num = 0
            ae_stride = max(1, int(round(10.0 / max(0.5, args.ae_hz))))
            tf_sub = 3  # 10 Hz keyframes -> 30 Hz smooth RViz camera tracking
            time.sleep(1.0)
            while not self.stop_evt.is_set() and rclpy.ok():
                loop_num += 1
                for sc in self.scenes:
                    if self.stop_evt.is_set():
                        break
                    frames = sc["frames"]
                    if not frames:
                        continue
                    dt_frame = sc["dt_s"] / max(0.05, args.rate)
                    smooth = RL.interp_poses_cubic(sc["poses_xyy"], sub=tf_sub)
                    stamp0 = self.get_clock().now().to_msg()
                    self._publish_static(sc, stamp0)
                    self._publish_ego_mesh(stamp0)
                    stream_id = f"ces_{sc['scene']}"
                    gc.collect()
                    self.get_logger().info(f"playing scene {sc['scene']} ({sc['label']}, {len(frames)} frames, loop {loop_num})")

                    for i, fr in enumerate(frames):
                        if self.stop_evt.is_set() or not rclpy.ok():
                            break
                        t_frame_start = time.monotonic()
                        stamp = self.get_clock().now().to_msg()
                        x, y, yaw = fr["pose_xyy"]
                        self._publish_tf(stamp, x, y, yaw)

                        # Publish 5.0 s logged GT path in base_link
                        logged_xy = compute_logged_future_base(sc["poses_xyy"], i, horizon_steps=50)
                        past_xy = compute_logged_past_base(sc["poses_xyy"], i, history_steps=64)
                        driven_k = compute_driven_curvature(sc["poses_xyy"], sc["speeds"], i, dt_s=sc["dt_s"])
                        ego_hist = build_egomotion_history(sc["poses_xyy"], sc["speeds"], i, dt_s=sc["dt_s"])
                        t_sec = i * sc["dt_s"]
                        pm = PathMsg(header=_hdr(stamp, "base_link"))
                        pts_gt = [(0.0, 0.0)] + logged_xy
                        hs_gt = RL.heading_along(pts_gt)
                        for (gx, gy), gh in zip(pts_gt, hs_gt):
                            ps = PoseStamped(header=_hdr(stamp, "base_link"), pose=_pose(gx, gy, 0.05, gh))
                            pm.poses.append(ps)
                        self.pub_logged.publish(pm)

                        # Front camera bytes/path for VisionPilot (10 Hz)
                        front_path = fr["front_path"]
                        if front_path:
                            front_bytes = None
                        else:
                            front_bytes = make_synthetic_jpeg(1280, 720, i, "front")
                            cimg = CompressedImage(header=_hdr(stamp, "camera_front_vp"), format="jpeg")
                            cimg.data = array.array("B", front_bytes)
                            self.pub_vp_img.publish(cimg)
                        self.pub_vp_meta.publish(String(data=json.dumps({
                            "scene": sc["scene"],
                            "label": sc["label"],
                            "stream_id": stream_id,
                            "frame": i,
                            "t_sec": round(t_sec, 3),
                            "reset": i == 0,
                            "speed_mps": fr["speed_mps"],
                            "pose_xyy": list(fr["pose_xyy"]),
                            "driven_curv": driven_k,
                            "egomotion_history": ego_hist,
                            "past_xy": past_xy,
                            "front_path": front_path,
                            "surround_paths": fr["surround_paths"],
                            "T_world_base": fr["T_world_base"],
                            "K": sc["vp_K"],
                            "T_base_cam": sc["vp_T_base_cam"],
                            "hfov_deg": sc["vp_hfov_deg"],
                            "logged_xy": logged_xy,
                        })))

                        # AutoE2E 2 Hz step trigger (every 500 ms = every 5th 10 Hz frame)
                        if i % ae_stride == 0:
                            sur_paths = fr["surround_paths"]
                            cam_b64: Dict[str, str] = {}
                            if not (sur_paths and len(sur_paths) == len(RL.AE_CAMERAS)):
                                for cam in RL.AE_CAMERAS:
                                    jb = (front_bytes if (cam == "front" and front_bytes is not None)
                                          else make_synthetic_jpeg(640, 480, i, cam))
                                    cam_b64[cam] = base64.b64encode(jb).decode("ascii")
                            self.pub_ae_step.publish(String(data=json.dumps({
                                "scene": sc["scene"],
                                "label": sc["label"],
                                "stream_id": stream_id,
                                "step": i // ae_stride,
                                "frame": i,
                                "t_sec": round(t_sec, 3),
                                "speed_mps": fr["speed_mps"],
                                "pose_xyy": list(fr["pose_xyy"]),
                                "reset": i == 0,
                                "synthetic": sc["synthetic"],
                                "T_world_base": fr["T_world_base"],
                                "T_world_ego": fr["T_world_ego"],
                                "K_front": sc["vp_K"],
                                "T_base_cam_front": sc["vp_T_base_cam"],
                                "calibration": sc["ae_calibration"],
                                "egomotion_history": ego_hist,
                                "past_xy": past_xy,
                                "step_npz_path": fr["step_npz_path"],
                                "front_path": front_path,
                                "surround_paths": sur_paths,
                                "vp_front_b64": "" if front_path else base64.b64encode(front_bytes).decode("ascii"),
                                "images_b64": cam_b64,
                                "logged_xy": logged_xy,
                            })))

                        # Smooth 30 Hz sub-frame TF interpolation during frame interval
                        if i + 1 < len(frames):
                            for sub_k in range(1, tf_sub):
                                target_t = t_frame_start + dt_frame * (sub_k / tf_sub)
                                rem = target_t - time.monotonic()
                                if rem > 0:
                                    time.sleep(rem)
                                if self.stop_evt.is_set():
                                    break
                                sx, sy, syaw = smooth[i * tf_sub + sub_k]
                                self._publish_tf(self.get_clock().now().to_msg(), sx, sy, syaw)
                        rem_end = (t_frame_start + dt_frame) - time.monotonic()
                        if rem_end > 0:
                            time.sleep(rem_end)
                if not args.loop:
                    break
            self.get_logger().info("CES scene player finished")

    # ---- Left Panel: VisionPilot 3-in-1 Node ------------------------------
    class VisionPilotNode(Node):
        def __init__(self):
            super().__init__("ces_visionpilot_node")
            self.http = PersistentHttpClient(args.vp_url, timeout_s=args.vp_timeout)
            self.smoother = RL.VisionPilotSmoother()
            self.curv_hist: List[Tuple[float, float, float]] = []
            self.cond = threading.Condition()
            self.latest_img: Optional[bytes] = None
            self.pending: Optional[Tuple[Any, Any, Dict[str, Any]]] = None
            self.stop_flag = False
            self.dropped = 0
            self.frames = 0
            self.failed = 0
            self.log_f = open(Path(args.log_dir) / "vp_frames.jsonl", "a", buffering=1) if args.log_dir else None
            self.out_pool = ThreadPoolExecutor(max_workers=1)
            self.create_subscription(CompressedImage, "/ces/vp/input/front/compressed", self._on_img, qos_rel)
            self.create_subscription(String, "/ces/vp/input/frame_meta", self._on_meta, qos_rel)
            self.pub_traj = self.create_publisher(Trajectory, "/ces/vp/trajectory", qos_rel)
            self.pub_path = self.create_publisher(MarkerArray, "/ces/vp/path_markers", qos_rel)
            self.pub_cipo = self.create_publisher(MarkerArray, "/ces/vp/cipo_markers", qos_rel)
            self.pub_front = self.create_publisher(Image, "/ces/vp/debug/front_image", qos_rel)
            self.pub_ui_top = self.create_publisher(Image, "/ces/ui/vp_top", qos_rel)
            self.pub_ui_hdr = self.create_publisher(String, "/ces/ui/vp_stats", qos_ui)
            self.pub_title = self.create_publisher(OverlayText, "/ces/vp/overlay_title", qos_rel)
            self.pub_text = self.create_publisher(OverlayText, "/ces/vp/overlay", qos_rel)
            self.worker = threading.Thread(target=self._work, daemon=True)
            self.worker.start()
            self.get_logger().info(f"VisionPilot node ready -> {args.vp_url} (chip {args.vp_chip})")

        def _on_img(self, msg: CompressedImage) -> None:
            with self.cond:
                self.latest_img = bytes(msg.data)

        def _on_meta(self, msg: String) -> None:
            meta = json.loads(msg.data)
            with self.cond:
                if meta.get("front_path"):
                    disp_ref: Any = meta["front_path"]
                elif self.latest_img is not None:
                    disp_ref = self.latest_img
                else:
                    return
                infer_ref: Any = meta.get("infer_front_path") or disp_ref
                if self.pending is not None:
                    self.dropped += 1
                self.pending = (disp_ref, infer_ref, meta)
                self.cond.notify()

        def _work(self) -> None:
            while True:
                with self.cond:
                    while self.pending is None and not self.stop_flag:
                        self.cond.wait(0.5)
                    if self.stop_flag:
                        return
                    disp_ref, infer_ref, meta = self.pending
                    self.pending = None
                    dropped = self.dropped
                try:
                    disp_bytes = Path(disp_ref).read_bytes() if isinstance(disp_ref, str) else disp_ref
                    if infer_ref == disp_ref:
                        infer_bytes = disp_bytes
                    else:
                        infer_bytes = Path(infer_ref).read_bytes() if isinstance(infer_ref, str) else infer_ref
                    infer_wh_raw = meta.get("infer_wh")
                    infer_wh: Optional[Tuple[int, int]] = (
                        (int(infer_wh_raw[0]), int(infer_wh_raw[1]))
                        if (isinstance(infer_wh_raw, (list, tuple)) and len(infer_wh_raw) >= 2)
                        else None
                    )
                    if infer_ref == disp_ref and int(getattr(args, "vp_infer_width", 0)) > 0:
                        infer_bytes, _, ds_wh = downscale_jpeg_bytes(
                            infer_bytes, int(args.vp_infer_width), quality=85,
                        )
                        if ds_wh is not None:
                            infer_wh = ds_wh
                    if meta.get("reset"):
                        self.smoother.reset()
                        self.curv_hist.clear()
                    req = RL.build_visionpilot_request(
                        infer_bytes,
                        stream_id=meta["stream_id"],
                        reset=bool(meta.get("reset")),
                        conf_threshold=args.vp_conf,
                        iou_threshold=args.vp_iou,
                    )
                    raw_resp, rtt_ms, nbytes = self.http.post_predict(req)
                    if self.stop_flag or not rclpy.ok():
                        return
                    resp = RL.parse_visionpilot_response(raw_resp)
                    self.frames += 1
                    self.out_pool.submit(self._publish, disp_bytes, infer_wh, meta, resp, rtt_ms, nbytes, dropped)
                except Exception as exc:  # noqa: BLE001
                    if self.stop_flag or not rclpy.ok():
                        return
                    self.failed += 1
                    self.get_logger().warn(f"VisionPilot predict error (#{self.failed}): {exc}")
                    try:
                        self.pub_title.publish(_overlay(RL.vp_title_text(args.vp_chip), 10, 10, 980, 32, 13.5, (1.0, 1.0, 1.0, 1.0)))
                        self.pub_text.publish(_overlay(f"[RECONNECTING] {args.vp_url}\n{type(exc).__name__}: {exc}",
                                                       10, 44, 980, 80, 10.5, (1.0, 0.55, 0.35, 1.0)))
                    except Exception:  # noqa: BLE001
                        return
                    time.sleep(0.5)

        def _publish(self, img_bytes: bytes, infer_wh: Optional[Tuple[int, int]], meta: Dict[str, Any],
                     resp: Dict[str, Any], rtt_ms: float, nbytes: int, dropped: int) -> None:
            stamp = self.get_clock().now().to_msg()
            latest_stamp = TimeMsg()  # sec=0, nanosec=0 -> RViz2 uses latest TF (zero extrapolation drops)
            K, T_bc = meta["K"], meta["T_base_cam"]
            bgr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            disp_wh: Optional[Tuple[int, int]] = None
            if bgr is not None:
                disp_wh = (int(bgr.shape[1]), int(bgr.shape[0]))
            elif isinstance(meta.get("disp_wh"), (list, tuple)) and len(meta["disp_wh"]) >= 2:
                disp_wh = (int(meta["disp_wh"][0]), int(meta["disp_wh"][1]))
            if disp_wh is not None:
                resp = RL.remap_visionpilot_response_to_display(resp, disp_wh, infer_wh=infer_wh)
            geom = resp.get("geometry") or {}
            img_wps, road_wps = RL.autosteer_waypoints_to_road(
                resp["autosteer"]["xp"], resp["autosteer"]["h_vector"], K, T_bc, geometry=geom)
            path_fit = RL.fit_ransac_quadratic(road_wps)
            cipo = RL.select_cipo(resp["autospeed"]["detections"], K, T_bc, geometry=geom)
            fused = self.smoother.update(path_fit, cipo, resp["autodrive"])

            # 1) Path corridor & waypoint markers (base_link, frame_locked + zero stamp)
            ma = MarkerArray()
            ma.markers.append(Marker(header=_hdr(latest_stamp, "base_link"), action=Marker.DELETEALL))
            if path_fit.get("valid") and len(path_fit["centerline_xy"]) >= 2:
                cline = [(0.0, float(path_fit["cte_m"]))] + path_fit["centerline_xy"]
                band = Marker(header=_hdr(latest_stamp, "base_link"), ns="vp_corridor", id=0,
                              type=Marker.TRIANGLE_LIST, action=Marker.ADD)
                band.frame_locked = True
                band.pose.orientation.w = 1.0
                band.scale.x = band.scale.y = band.scale.z = 1.0
                band.color = _col(0.18, 0.90, 0.40, 0.72)
                band.points = [Point(x=x, y=y, z=z) for x, y, z in RL.ribbon_triangles(cline, 2.2, 0.08)]
                ma.markers.append(band)
                line = Marker(header=_hdr(latest_stamp, "base_link"), ns="vp_centerline", id=1,
                              type=Marker.LINE_STRIP, action=Marker.ADD)
                line.frame_locked = True
                line.pose.orientation.w = 1.0
                line.scale.x = 0.22
                line.color = _col(0.55, 1.0, 0.65, 1.0)
                line.points = [Point(x=float(x), y=float(y), z=0.14) for x, y in cline]
                ma.markers.append(line)
                # Publish Autoware Trajectory in map frame
                T_wb = meta["T_world_base"]
                yaw0 = RL.yaw_of(T_wb)
                hs = RL.heading_along(cline)
                tr = Trajectory(header=_hdr(stamp, "map"))
                spd = max(0.0, float(meta.get("speed_mps", 0.0)))
                for k_i, ((px, py), h_loc) in enumerate(zip(cline, hs)):
                    mx, my, mz = RL.transform_point(T_wb, (px, py, 0.12))
                    tp = TrajectoryPoint()
                    tp.time_from_start = _dur(k_i * 0.2)
                    tp.pose = _pose(mx, my, mz, yaw0 + h_loc)
                    tp.longitudinal_velocity_mps = spd
                    tr.points.append(tp)
                self.pub_traj.publish(tr)
            if road_wps:
                dots = Marker(header=_hdr(latest_stamp, "base_link"), ns="vp_raw_waypoints", id=2,
                              type=Marker.SPHERE_LIST, action=Marker.ADD)
                dots.frame_locked = True
                dots.pose.orientation.w = 1.0
                dots.scale.x = dots.scale.y = dots.scale.z = 0.34
                dots.color = _col(0.50, 1.0, 0.90, 0.90)
                dots.points = [Point(x=float(x), y=float(y), z=0.16) for x, y in road_wps]
                ma.markers.append(dots)
            self.pub_path.publish(ma)

            # 2) CIPO 3D boxes (clean: text labels on L1 CIPO & L2 cut-in only; sleek translucent blue L3 boxes)
            mc = MarkerArray()
            mc.markers.append(Marker(header=_hdr(latest_stamp, "base_link"), action=Marker.DELETEALL))
            for idx_d, d in enumerate(cipo["detections"]):
                if d["road_xy"] is None:
                    continue
                rx, ry = d["road_xy"]
                cid = int(d["class_id"])
                r_c, g_c, b_c = RL.VP_CLASS_RGB.get(cid, (180, 180, 180))
                box = Marker(header=_hdr(latest_stamp, "base_link"), ns="vp_cipo_box", id=idx_d,
                             type=Marker.CUBE, action=Marker.ADD)
                box.frame_locked = True
                box.pose = _pose(rx + 2.0, ry, 0.85, 0.0)
                box.scale.x, box.scale.y, box.scale.z = 4.2, 1.9, 1.65
                box.color = _col(r_c / 255.0, g_c / 255.0, b_c / 255.0, 0.88 if cid in (1, 2) else 0.52)
                mc.markers.append(box)
                if cid in (1, 2):
                    txt = Marker(header=_hdr(latest_stamp, "base_link"), ns="vp_cipo_lbl", id=100 + idx_d,
                                 type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
                    txt.frame_locked = True
                    txt.pose = _pose(rx + 2.0, ry, 2.5, 0.0)
                    txt.scale.z = 1.25
                    txt.color = _col(1.0, 0.95, 0.90, 0.98)
                    txt.text = f"{'CIPO' if cid == 1 else 'CUT-IN'} {d['distance_m']:.1f}m"
                    mc.markers.append(txt)
            if fused["cipo_confirmed"] and fused["cipo_dist_m"] is not None:
                d_ad = float(fused["cipo_dist_m"])
                arc = Marker(header=_hdr(latest_stamp, "base_link"), ns="vp_ad_arc", id=200,
                             type=Marker.LINE_STRIP, action=Marker.ADD)
                arc.frame_locked = True
                arc.pose.orientation.w = 1.0
                arc.scale.x = 0.28
                arc.color = _col(1.0, 0.30, 0.25, 0.95)
                arc.points = [Point(x=d_ad, y=-1.8 + 0.36 * k_i, z=0.22) for k_i in range(11)]
                mc.markers.append(arc)
            self.pub_cipo.publish(mc)

            # 3) Update 15s curvature history + render HF-style Left-Top panel (/ces/ui/vp_top)
            driven_k = float(meta.get("driven_curv") or 0.0)
            as_k = float(path_fit.get("curvature_per_m") or 0.0) if path_fit.get("valid") else 0.0
            fused_k = float(fused.get("curvature_per_m") or 0.0)
            self.curv_hist.append((driven_k, as_k, fused_k))
            if len(self.curv_hist) > 150:
                del self.curv_hist[:-150]

            is_cl_vp = bool(meta.get("closed_loop") or str(meta.get("stream_id", "")).startswith("carla_"))
            if bgr is not None:
                if not args.unified:
                    ann = RL.annotate_vp_front(bgr, K, T_bc, resp, path_fit, cipo, fused, img_wps)
                    self.pub_front.publish(_img_msg(_hdr(stamp, "camera_front_vp"), ann))
                vp_hf = RL.render_vp_hf_panel(
                    bgr, K, T_bc, resp, path_fit, cipo, fused, img_wps,
                    curvature_history=self.curv_hist,
                    driven_curv=driven_k,
                    scene_label=f"{meta['scene']} ({meta['label'].split()[1] if len(meta['label'].split()) > 1 else meta['label']})",
                    t_sec=float(meta.get("t_sec", float(meta["frame"]) * 0.1)),
                    chip=args.vp_chip,
                    out_wh=(1270, 624),
                    closed_loop=is_cl_vp,
                    road_z_profile=meta.get("road_z_profile") or (),
                )
                self.pub_ui_top.publish(_img_msg(_hdr(stamp, "camera_front_vp"), vp_hf))
            tm_vp = resp.get("timing_ms") or {}
            dev_vp = float(tm_vp.get("device", 0.0))
            cline_out = ([(0.0, float(path_fit["cte_m"]))] + path_fit["centerline_xy"]) if path_fit.get("valid") else []
            vp_steer_deg = float(fused.get("steering_wheel_deg", fused.get("steer_wheel_deg", 0.0)))
            self.pub_ui_hdr.publish(String(data=json.dumps({
                "scene": meta["scene"],
                "label": meta["label"],
                "closed_loop": is_cl_vp,
                "dual_ego": bool(meta.get("dual_ego", False)),
                "t_sec": float(meta.get("t_sec", float(meta["frame"]) * 0.1)),
                "speed_mps": float(meta.get("speed_mps", 0.0)),
                "pose_xyy": meta.get("pose_xyy"),
                "device_ms": dev_vp,
                "fps": (1000.0 / dev_vp) if dev_vp > 0.01 else 0.0,
                "chip": args.vp_chip,
                "dropped": dropped,
                "inliers": int(path_fit.get("inliers", 0)),
                "cipo_dist_m": fused.get("cipo_dist_m"),
                "counts": cipo.get("counts"),
                "driven_curv": driven_k,
                "vp_curv": fused_k,
                "vp_yaw_rad": round(float(path_fit.get("yaw_rad") or 0.0), 5) if path_fit.get("valid") else None,
                "vp_steer_deg": vp_steer_deg,
                "centerline_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in cline_out],
                "logged_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in (meta.get("logged_xy") or [])],
            })))
            self.pub_title.publish(_overlay(RL.vp_title_text(args.vp_chip), 10, 10, 1180, 32, 13.0, (1.0, 1.0, 1.0, 1.0)))
            ref_3d_lbl = "lane centerline" if is_cl_vp else "logged GT"
            self.pub_text.publish(_overlay(
                f"VisionPilot 3D State  |  RANSAC {path_fit.get('inliers', 0)} inliers  |  CTE {fused.get('cte_m', 0.0):+.2f} m  |  steer {vp_steer_deg:+.1f} deg\n"
                f"green: 2m corridor   red: L1 CIPO   orange: L2 cut-in   blue: L3 vehicles   yellow: {ref_3d_lbl}",
                10, 10, 1180, 56, 10.0, (0.88, 0.95, 0.90, 1.0),
            ))
            if self.log_f:
                self.log_f.write(json.dumps({
                    "scene": meta["scene"], "frame": meta["frame"], "rtt_ms": round(rtt_ms, 2),
                    "timing_ms": resp["timing_ms"], "inliers": path_fit.get("inliers", 0),
                    "cipo_dist_m": fused["cipo_dist_m"], "counts": cipo["counts"], "req_bytes": nbytes,
                    "dropped": dropped,
                }) + "\n")
                if self.frames % 500 == 0:
                    gc.collect()
                    # Bound JSONL log size for 12+ hour nonstop exhibition runs (~50 MB cap -> rotate .prev)
                    if self.log_f.tell() > 50 * 1024 * 1024:
                        lp = Path(self.log_f.name)
                        self.log_f.close()
                        lp.replace(lp.with_suffix(".jsonl.prev"))
                        self.log_f = open(lp, "a", buffering=1)

    # ---- Right Panel: AutoE2E Reactive v1.0 Node --------------------------
    class AutoE2ENode(Node):
        def __init__(self):
            super().__init__("ces_autoe2e_node")
            self.http = PersistentHttpClient(args.ae_url, timeout_s=args.ae_timeout)
            self.cond = threading.Condition()
            self.pending: Optional[Dict[str, Any]] = None
            self.stop_flag = False
            self.dropped = 0
            self.steps = 0
            self.failed = 0
            self.log_f = open(Path(args.log_dir) / "ae_frames.jsonl", "a", buffering=1) if args.log_dir else None
            self.out_pool = ThreadPoolExecutor(max_workers=1)
            self.state_lock = threading.Lock()
            self.latest_ae_state: Optional[Dict[str, Any]] = None
            self.latest_vp_front_bytes: Optional[bytes] = None
            # Dedicated single-slot conflating thread for smooth 10 Hz Right-panel refresh (zero backlog!)
            self.ref_cond = threading.Condition()
            self.ref_pending: Optional[Tuple[Any, Dict[str, Any]]] = None
            self.create_subscription(String, "/ces/ae/input/step", self._on_step, qos_rel)
            self.create_subscription(CompressedImage, "/ces/vp/input/front/compressed", self._on_front_img, qos_rel)
            self.create_subscription(String, "/ces/vp/input/frame_meta", self._on_front_meta, qos_rel)
            self.pub_traj = self.create_publisher(Trajectory, "/ces/ae/trajectory", qos_rel)
            self.pub_plan = self.create_publisher(MarkerArray, "/ces/ae/plan_markers", qos_rel)
            self.pub_map = self.create_publisher(PointCloud2, "/ces/ae/map_cloud", qos_rel)
            self.pub_route = self.create_publisher(PointCloud2, "/ces/ae/route_cloud", qos_rel)
            self.pub_front = self.create_publisher(Image, "/ces/ae/debug/front_image", qos_rel)
            self.pub_cams = self.create_publisher(Image, "/ces/ae/debug/cameras", qos_rel)
            self.pub_ui_right = self.create_publisher(Image, "/ces/ui/ae_right", qos_rel)
            self.pub_ui_hdr = self.create_publisher(String, "/ces/ui/ae_stats", qos_ui)
            self.pub_title = self.create_publisher(OverlayText, "/ces/ae/overlay_title", qos_rel)
            self.pub_text = self.create_publisher(OverlayText, "/ces/ae/overlay", qos_rel)
            self.worker = threading.Thread(target=self._work, daemon=True)
            self.worker.start()
            self.ref_worker = threading.Thread(target=self._refresh_loop, daemon=True)
            self.ref_worker.start()
            self.get_logger().info(f"AutoE2E node ready -> {args.ae_url} (chip {args.ae_chip})")

        def _on_front_img(self, msg: CompressedImage) -> None:
            with self.state_lock:
                self.latest_vp_front_bytes = bytes(msg.data)

        def _on_front_meta(self, msg: String) -> None:
            # Conflate into a single latest-frame slot so 10 Hz front cam + sparklines NEVER back up!
            # In Dual-Ego mode, `meta["ae_view"]` carries Ego #2's independent camera, pose & kinematics.
            raw_meta = json.loads(msg.data)
            meta = raw_meta.get("ae_view") or raw_meta
            with self.state_lock:
                fref = meta.get("front_path") or self.latest_vp_front_bytes
            if fref is None:
                return
            with self.ref_cond:
                self.ref_pending = (fref, meta)
                self.ref_cond.notify()

        def _refresh_loop(self) -> None:
            # SOLE monotonic publisher of `/ces/ui/ae_right` at steady live rate!
            # Never jumps backward in time when 2 Hz AutoE2E steps complete; smoothly carries the latest
            # AutoE2E plan forward into the current ego pose via SE(2) and updates all 6 surround cameras!
            _sur_cache: Dict[str, Tuple[str, int, Any]] = {}
            _npz_cache: Tuple[str, int, Any, Any] = ("", 0, None, None)
            while True:
                with self.ref_cond:
                    while self.ref_pending is None and not self.stop_flag:
                        self.ref_cond.wait(0.5)
                    if self.stop_flag or not rclpy.ok():
                        return
                    fref, meta = self.ref_pending
                    self.ref_pending = None
                with self.state_lock:
                    st = self.latest_ae_state
                if st is not None and st.get("scene") != meta.get("scene"):
                    st = None  # clean scene switch — wait for new scene's step 0 rather than drawing old map
                try:
                    fbytes = Path(fref).read_bytes() if isinstance(fref, str) else fref
                    front_bgr = cv2.imdecode(np.frombuffer(fbytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if front_bgr is None or self.stop_flag or not rclpy.ok():
                        continue
                    # Load live 6-camera surround tiles (cached by path+mtime_ns so staggered cams aren't re-decoded)
                    sur_bgr: Dict[str, Any] = {}
                    sur_paths = meta.get("surround_paths") or {}
                    if sur_paths and len(sur_paths) == len(RL.AE_CAMERAS):
                        for cam in RL.AE_CAMERAS:
                            sp = sur_paths[cam]
                            if isinstance(fref, str) and sp == fref:
                                sur_bgr[cam] = front_bgr
                                continue
                            try:
                                mt = os.stat(sp).st_mtime_ns
                            except OSError:
                                mt = 0
                            cached = _sur_cache.get(cam)
                            if cached is not None and cached[0] == sp and cached[1] == mt and mt != 0:
                                sur_bgr[cam] = cached[2]
                            else:
                                im_s = cv2.imread(sp, cv2.IMREAD_COLOR)
                                if im_s is not None:
                                    sur_bgr[cam] = im_s
                                    _sur_cache[cam] = (sp, mt, im_s)
                    if not sur_bgr and st is not None:
                        sur_bgr = st["surround_bgr"]

                    is_cl_ae = bool(meta.get("closed_loop") or str(meta.get("stream_id", "")).startswith("carla_"))
                    logged_live = meta.get("logged_xy") or []

                    # Load live OpenDRIVE HD Semantic Map + Route (cached by path+mtime_ns to avoid redundant 8MB np.load!)
                    mc_cur, rm_cur, metrics_cur, plan_t = None, None, None, 0.0
                    disp_npz = meta.get("disp_npz_path")
                    if disp_npz and Path(disp_npz).is_file():
                        try:
                            mt_z = os.stat(disp_npz).st_mtime_ns
                            if _npz_cache[0] == disp_npz and _npz_cache[1] == mt_z and _npz_cache[2] is not None:
                                mc_cur, rm_cur = _npz_cache[2], _npz_cache[3]
                            else:
                                with np.load(disp_npz, allow_pickle=False) as z_disp:
                                    if "map_context" in z_disp.files:
                                        mc_cur = z_disp["map_context"]
                                    if "route_mask" in z_disp.files:
                                        rm_cur = z_disp["route_mask"]
                                _npz_cache = (disp_npz, mt_z, mc_cur, rm_cur)
                        except Exception:  # noqa: BLE001
                            mc_cur, rm_cur = None, None

                    # Carry & refine the latest 2 Hz AutoE2E plan into the current live camera frame in real time
                    resp_cur = None
                    if st is not None:
                        if mc_cur is None:
                            mc_cur = st["mc"]
                        if rm_cur is None:
                            rm_cur = st["rm"]
                        metrics_cur, plan_t = st["metrics"], st["plan_t_sec"]
                        resp_raw = st["resp"]
                        if resp_raw.get("trajectory"):
                            refined_traj = refine_autoe2e_trajectory_realtime(
                                resp_raw["trajectory"],
                                tuple(st["pose_xyy"]) if st.get("pose_xyy") else None,
                                tuple(meta["pose_xyy"]) if meta.get("pose_xyy") else None,
                                logged_live,
                                speed_mps=float(meta.get("speed_mps", 0.0)),
                                dt_s=float((resp_raw.get("meta") or {}).get("dt_s", 0.1)),
                                closed_loop=is_cl_ae,
                            )
                            resp_cur = dict(resp_raw)
                            resp_cur["trajectory"] = refined_traj
                            if is_cl_ae and logged_live:
                                metrics_cur = RL.trajectory_ade_fde(
                                    [(r[0], r[1]) for r in refined_traj], logged_live,
                                )
                        else:
                            resp_cur = resp_raw

                    stamp = self.get_clock().now().to_msg()
                    ae_hf = RL.render_ae_hf_panel(
                        front_bgr, meta["K"], meta["T_base_cam"], sur_bgr, mc_cur, rm_cur, resp_cur,
                        logged_xy=logged_live,
                        ego_history_64x4=meta.get("egomotion_history") or (st["ego_hist"] if st else []),
                        ego_history_xy=meta.get("past_xy") or (st["past_xy"] if st else []),
                        speed_kmh=float(meta.get("speed_mps", 0.0)) * 3.6,
                        metrics=metrics_cur,
                        scene_label=f"{meta['label']}",
                        t_sec=float(meta.get("t_sec", float(meta["frame"]) * 0.1)),
                        plan_t_sec=plan_t,
                        chip=args.ae_chip,
                        out_wh=(1272, 1170),
                        closed_loop=is_cl_ae,
                        road_z_profile=meta.get("road_z_profile") or (),
                    )
                    self.pub_ui_right.publish(_img_msg(_hdr(stamp, "camera_front_vp"), ae_hf))
                except Exception:  # noqa: BLE001
                    if self.stop_flag or not rclpy.ok():
                        return

        def _on_step(self, msg: String) -> None:
            step_data = json.loads(msg.data)
            with self.cond:
                if self.pending is not None:
                    self.dropped += 1
                self.pending = step_data
                self.cond.notify()

        def _work(self) -> None:
            while True:
                with self.cond:
                    while self.pending is None and not self.stop_flag:
                        self.cond.wait(0.5)
                    if self.stop_flag:
                        return
                    step = self.pending
                    self.pending = None
                    dropped = self.dropped
                try:
                    infer_paths = step.get("infer_surround_paths") or step.get("surround_paths") or {}
                    if infer_paths and len(infer_paths) == len(RL.AE_CAMERAS):
                        imgs_bytes = {c: Path(infer_paths[c]).read_bytes() for c in RL.AE_CAMERAS}
                    else:
                        imgs_bytes = {c: base64.b64decode(step["images_b64"][c]) for c in RL.AE_CAMERAS}
                    calib_req: Dict[str, Any] = step.get("infer_calibration") or step["calibration"]
                    if not step.get("infer_surround_paths") and int(getattr(args, "ae_infer_width", 0)) > 0:
                        ae_max_w = int(args.ae_infer_width)
                        cams_cal = dict((calib_req.get("cameras") or {}))
                        new_imgs: Dict[str, bytes] = {}
                        new_cams_cal: Dict[str, Any] = {}
                        for c in RL.AE_CAMERAS:
                            out_b, o_wh, i_wh = downscale_jpeg_bytes(imgs_bytes[c], ae_max_w, quality=85)
                            new_imgs[c] = out_b
                            if c in cams_cal:
                                c_ent = dict(cams_cal[c])
                                if o_wh is not None and i_wh is not None and i_wh != o_wh:
                                    c_ent["intrinsics"] = RL.scale_intrinsics(
                                        c_ent["intrinsics"], i_wh[0] / float(o_wh[0]), i_wh[1] / float(o_wh[1]),
                                    )
                                new_cams_cal[c] = c_ent
                        imgs_bytes = new_imgs
                        if new_cams_cal:
                            calib_req = {**calib_req, "cameras": new_cams_cal}
                    mc, rm = None, None
                    if step.get("step_npz_path") and Path(step["step_npz_path"]).is_file():
                        with np.load(step["step_npz_path"], allow_pickle=False) as z:
                            mc = z["map_context"] if "map_context" in z.files else None
                            rm = z["route_mask"] if "route_mask" in z.files else None
                    elif step.get("synthetic"):
                        mc, rm = make_synthetic_nav_rasters(int(step["frame"]))
                    req = RL.build_autoe2e_request(
                        imgs_bytes,
                        calib_req,
                        stream_id=step["stream_id"],
                        reset=bool(step.get("reset")),
                        T_world_from_ego=step["T_world_ego"],
                        egomotion_history=step["egomotion_history"],
                        map_context=mc,
                        route_mask=rm,
                    )
                    raw_resp, rtt_ms, nbytes = self.http.post_predict(req)
                    if self.stop_flag or not rclpy.ok():
                        return
                    resp = RL.parse_autoe2e_response(raw_resp)
                    self.steps += 1
                    self.out_pool.submit(self._publish, step, imgs_bytes, mc, rm, resp, rtt_ms, nbytes, dropped)
                except Exception as exc:  # noqa: BLE001
                    if self.stop_flag or not rclpy.ok():
                        return
                    self.failed += 1
                    self.get_logger().warn(f"AutoE2E predict error (#{self.failed}): {exc}")
                    try:
                        self.pub_title.publish(_overlay(RL.ae_title_text(args.ae_chip), 10, 10, 980, 32, 13.5, (1.0, 1.0, 1.0, 1.0)))
                        self.pub_text.publish(_overlay(f"[RECONNECTING] {args.ae_url}\n{type(exc).__name__}: {exc}",
                                                       10, 44, 980, 80, 10.5, (1.0, 0.55, 0.35, 1.0)))
                    except Exception:  # noqa: BLE001
                        return
                    time.sleep(0.5)

        def _publish(self, step: Dict[str, Any], imgs_bytes: Dict[str, bytes], mc: Any, rm: Any,
                     resp: Dict[str, Any], rtt_ms: float, nbytes: int, dropped: int) -> None:
            stamp = self.get_clock().now().to_msg()
            latest_stamp = TimeMsg()  # sec=0, nanosec=0 -> RViz2 uses latest TF (zero extrapolation drops)
            traj = resp["trajectory"]
            solid_xy, faint_xy = RL.split_autoe2e_trajectory(traj, solid_horizon_s=5.0, dt_s=resp["meta"]["dt_s"])
            logged_xy = step.get("logged_xy") or []
            metrics = RL.trajectory_ade_fde([(r[0], r[1]) for r in traj], logged_xy)

            # 1) Autoware Trajectory in map frame
            T_wb = step["T_world_base"]
            yaw0 = RL.yaw_of(T_wb)
            tr = Trajectory(header=_hdr(stamp, "map"))
            dt_s = float(resp["meta"]["dt_s"])
            for k_i, row in enumerate(traj):
                mx, my, mz = RL.transform_point(T_wb, (row[0], row[1], 0.12))
                tp = TrajectoryPoint()
                tp.time_from_start = _dur((k_i + 1) * dt_s)
                tp.pose = _pose(mx, my, mz, yaw0 + row[2])
                tp.longitudinal_velocity_mps = float(row[3])
                tp.acceleration_mps2 = float(row[4])
                tr.points.append(tp)
            self.pub_traj.publish(tr)

            # 2) AutoE2E 6.4s plan markers (solid 0-5s + faint 5-6.4s + 1s spheres, frame_locked + zero stamp)
            ma = MarkerArray()
            ma.markers.append(Marker(header=_hdr(latest_stamp, "base_link"), action=Marker.DELETEALL))
            if len(solid_xy) >= 2:
                band = Marker(header=_hdr(latest_stamp, "base_link"), ns="ae_solid_band", id=0,
                              type=Marker.TRIANGLE_LIST, action=Marker.ADD)
                band.frame_locked = True
                band.pose.orientation.w = 1.0
                band.scale.x = band.scale.y = band.scale.z = 1.0
                band.color = _col(0.15, 0.95, 1.0, 0.78)
                band.points = [Point(x=x, y=y, z=z) for x, y, z in RL.ribbon_triangles(solid_xy, 2.0, 0.10)]
                ma.markers.append(band)
                line = Marker(header=_hdr(latest_stamp, "base_link"), ns="ae_solid_line", id=1,
                              type=Marker.LINE_STRIP, action=Marker.ADD)
                line.frame_locked = True
                line.pose.orientation.w = 1.0
                line.scale.x = 0.26
                line.color = _col(0.45, 1.0, 1.0, 1.0)
                line.points = [Point(x=float(x), y=float(y), z=0.16) for x, y in solid_xy]
                ma.markers.append(line)
            if len(faint_xy) >= 2:
                fband = Marker(header=_hdr(latest_stamp, "base_link"), ns="ae_faint_band", id=2,
                               type=Marker.TRIANGLE_LIST, action=Marker.ADD)
                fband.frame_locked = True
                fband.pose.orientation.w = 1.0
                fband.scale.x = fband.scale.y = fband.scale.z = 1.0
                fband.color = _col(0.45, 0.85, 0.90, 0.35)
                fband.points = [Point(x=x, y=y, z=z) for x, y, z in RL.ribbon_triangles(faint_xy, 1.7, 0.09)]
                ma.markers.append(fband)
                fline = Marker(header=_hdr(latest_stamp, "base_link"), ns="ae_faint_line", id=3,
                               type=Marker.LINE_STRIP, action=Marker.ADD)
                fline.frame_locked = True
                fline.pose.orientation.w = 1.0
                fline.scale.x = 0.16
                fline.color = _col(0.55, 0.88, 0.92, 0.55)
                fline.points = [Point(x=float(x), y=float(y), z=0.15) for x, y in faint_xy]
                ma.markers.append(fline)
            # 1 s interval spheres (indices 9, 19, 29, 39, 49, 63)
            dots = Marker(header=_hdr(latest_stamp, "base_link"), ns="ae_sec_dots", id=4,
                          type=Marker.SPHERE_LIST, action=Marker.ADD)
            dots.frame_locked = True
            dots.pose.orientation.w = 1.0
            dots.scale.x = dots.scale.y = dots.scale.z = 0.55
            dots.color = _col(0.65, 1.0, 1.0, 0.95)
            dots.points = [Point(x=float(traj[k][0]), y=float(traj[k][1]), z=0.22)
                           for k in (9, 19, 29, 39, 49, 63) if k < len(traj)]
            ma.markers.append(dots)
            self.pub_plan.publish(ma)

            # 3) Lanelet2 HD map + route corridor point clouds (legacy dual-rviz mode only; skipped in unified mode for 0 stutter!)
            if not args.unified:
                map_pts = RL.raster_to_map_cloud(mc, stride=1, z=-0.06) if mc is not None else []
                route_pts = RL.route_mask_to_cloud(rm, stride=1, z=-0.02) if rm is not None else []
                self.pub_map.publish(_cloud_msg(_hdr(latest_stamp, "base_link"), map_pts))
                self.pub_route.publish(_cloud_msg(_hdr(latest_stamp, "base_link"), route_pts))

            # 4) Decode 6 surround cameras + front camera (skipped in unified mode when 10 Hz surround paths exist!)
            decoded_bgr: Dict[str, Any] = {}
            if not args.unified or not step.get("surround_paths"):
                for cam, jb in imgs_bytes.items():
                    im = cv2.imdecode(np.frombuffer(jb, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if im is not None:
                        decoded_bgr[cam] = im
            if not args.unified:
                front_vis = None
                if step.get("front_path") and Path(step["front_path"]).is_file():
                    front_vis = cv2.imread(step["front_path"], cv2.IMREAD_COLOR)
                elif step.get("vp_front_b64"):
                    front_vis = cv2.imdecode(
                        np.frombuffer(base64.b64decode(step["vp_front_b64"]), dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                if front_vis is None:
                    front_vis = decoded_bgr.get("front")
                if front_vis is not None:
                    ann = RL.annotate_ae_front(front_vis, step["K_front"], step["T_base_cam_front"],
                                               resp, logged_xy=logged_xy, metrics=metrics)
                    self.pub_front.publish(_img_msg(_hdr(stamp, "camera_front_vp"), ann))
                mos = RL.build_ae_camera_mosaic(decoded_bgr, map_context=mc, route_mask=rm,
                                                trajectory=traj, logged_xy=logged_xy)
                self.pub_cams.publish(_img_msg(_hdr(stamp, "camera_front_vp"), mos))

            # Atomically update latest 2 Hz AutoE2E plan state ONLY — never publish an old front_vis
            # frame directly to /ces/ui/ae_right (which caused 0.5s backward time-snaps!).
            # `_refresh_loop` is the sole strictly-monotonic 10 Hz publisher of `/ces/ui/ae_right`.
            plan_t_sec = float(step.get("t_sec", float(step["frame"]) * 0.1))
            ae_state = {
                "scene": step["scene"],
                "resp": resp,
                "mc": mc,
                "rm": rm,
                "surround_bgr": decoded_bgr,
                "metrics": metrics,
                "pose_xyy": step.get("pose_xyy"),
                "ego_hist": step.get("egomotion_history") or [],
                "past_xy": step.get("past_xy") or [],
                "plan_t_sec": plan_t_sec,
            }
            with self.state_lock:
                self.latest_ae_state = ae_state
            dev_ae = float((resp.get("timing_ms") or {}).get("device", 0.0))
            is_cl_step = bool(step.get("closed_loop") or str(step.get("stream_id", "")).startswith("carla_"))
            disp_traj = (
                refine_autoe2e_trajectory_realtime(
                    traj, None, None, logged_xy,
                    speed_mps=float(step.get("speed_mps") or 0.0),
                    dt_s=dt_s, closed_loop=True,
                )
                if (is_cl_step and logged_xy)
                else traj
            )
            disp_metrics = (
                RL.trajectory_ade_fde([(r[0], r[1]) for r in disp_traj], logged_xy)
                if (is_cl_step and logged_xy)
                else metrics
            )
            ae_curv = sum(float(r[5]) for r in disp_traj[:15]) / max(1, min(15, len(disp_traj))) if disp_traj else 0.0
            reach_m = math.hypot(float(disp_traj[-1][0]), float(disp_traj[-1][1])) if disp_traj else 0.0
            self.pub_ui_hdr.publish(String(data=json.dumps({
                "scene": step["scene"],
                "closed_loop": is_cl_step,
                "t_sec": plan_t_sec,
                "speed_mps": float(step.get("speed_mps") or 0.0),
                "pose_xyy": step.get("pose_xyy"),
                "device_ms": dev_ae,
                "fps": (1000.0 / dev_ae) if dev_ae > 1.0 else 0.0,
                "chip": args.ae_chip,
                "dropped": dropped,
                "ae_curv": ae_curv,
                "ae_steer_deg": RL.curvature_to_steering_wheel_deg(ae_curv),
                "reach_m": round(reach_m, 2),
                "history_steps": int(resp["meta"].get("history_steps", 0)),
                "map_valid": bool(resp["meta"].get("map_valid", False)),
                "route_valid": bool(resp["meta"].get("route_valid", False)),
                "metrics": disp_metrics,
                "dual_ego": bool(step.get("dual_ego", False)),
                "logged_xy": logged_xy,
                "driven_curv": float(step.get("driven_curv") or 0.0),
                "traj_xy": [[round(float(r[0]), 3), round(float(r[1]), 3)] for r in disp_traj],
            })))

            # 5) Overlays
            self.pub_title.publish(_overlay(RL.ae_title_text(args.ae_chip), 10, 10, 1180, 32, 13.0, (1.0, 1.0, 1.0, 1.0)))
            self.pub_text.publish(_overlay(
                RL.ae_summary_text(resp, scene=f"{step['scene']} ({step['label']})", step=int(step["step"]),
                                   rtt_ms=rtt_ms, metrics=disp_metrics, dropped=dropped, closed_loop=is_cl_step),
                10, 44, 1180, 100, 10.0, (0.86, 0.94, 0.98, 1.0),
            ))
            if self.log_f:
                self.log_f.write(json.dumps({
                    "scene": step["scene"], "step": step["step"], "rtt_ms": round(rtt_ms, 2),
                    "timing_ms": resp["timing_ms"], "history_steps": resp["meta"]["history_steps"],
                    "metrics": disp_metrics, "raw_metrics": metrics, "req_bytes": nbytes, "dropped": dropped,
                }) + "\n")
                if self.steps % 100 == 0:
                    gc.collect()
                    if self.log_f.tell() > 50 * 1024 * 1024:
                        lp = Path(self.log_f.name)
                        self.log_f.close()
                        lp.replace(lp.with_suffix(".jsonl.prev"))
                        self.log_f = open(lp, "a", buffering=1)

    # ---- Bottom Panel: Live VisionPilot vs AutoE2E Comparison Node --------
    class CompareNode(Node):
        def __init__(self):
            super().__init__("ces_compare_node")
            self.lock = threading.Lock()
            self.vp: Optional[Dict[str, Any]] = None
            self.ae: Optional[Dict[str, Any]] = None
            self.active_scene: str = ""
            self.acc: Dict[str, List[float]] = {
                "vp_vs_gt": [], "ae_vs_gt": [], "vp_vs_ae": [],
                "vp_steer": [], "ae_steer": [],
            }
            self.create_subscription(String, "/ces/ui/vp_stats", self._on_vp, qos_ui)
            self.create_subscription(String, "/ces/ui/ae_stats", self._on_ae, qos_ui)
            self.pub_cmp = self.create_publisher(Image, "/ces/ui/compare", qos_rel)
            self.timer = self.create_timer(0.2, self._tick)  # smooth 5 Hz scorecard refresh
            self.get_logger().info("Live VisionPilot vs AutoE2E Comparison node ready (/ces/ui/compare)")

        def _reset_acc(self, scene: str) -> None:
            self.active_scene = scene
            for v in self.acc.values():
                v.clear()

        def _on_vp(self, msg: String) -> None:
            try:
                d = json.loads(msg.data)
            except Exception:  # noqa: BLE001
                return
            with self.lock:
                if d.get("scene") and d.get("scene") != self.active_scene:
                    self._reset_acc(str(d["scene"]))
                self.vp = d

        def _on_ae(self, msg: String) -> None:
            try:
                d = json.loads(msg.data)
            except Exception:  # noqa: BLE001
                return
            with self.lock:
                if d.get("scene") and d.get("scene") != self.active_scene:
                    self._reset_acc(str(d["scene"]))
                self.ae = d

        def _tick(self) -> None:
            with self.lock:
                vp = dict(self.vp) if self.vp else None
                ae = dict(self.ae) if self.ae else None
                if vp is None and ae is None:
                    return
                # Carry AE trajectory into current VP pose for same-ego lateral comparison;
                # in Dual-Ego mode, score each car cleanly against its OWN lane centerline & driven curvature!
                is_dual = bool(ae and ae.get("dual_ego"))
                vp_xy = (vp.get("centerline_xy") or []) if vp else []
                gt_xy = (vp.get("logged_xy") or []) if vp else []
                if is_dual:
                    ae_xy = (ae.get("traj_xy") or []) if ae else []
                    ae_gt_xy = (ae.get("logged_xy") or []) if ae else []
                    lat_vp = RL.compare_paths_lateral(vp_xy, [], gt_xy)
                    lat_ae = RL.compare_paths_lateral([], ae_xy, ae_gt_xy)
                    lat = {
                        "vp_vs_gt_m": lat_vp["vp_vs_gt_m"],
                        "ae_vs_gt_m": lat_ae["ae_vs_gt_m"],
                        "vp_vs_ae_m": None,  # independent vehicles in adjacent lanes
                    }
                    vp_driven_deg = RL.curvature_to_steering_wheel_deg(float((vp or {}).get("driven_curv") or 0.0))
                    ae_driven_deg = RL.curvature_to_steering_wheel_deg(float((ae or {}).get("driven_curv") or 0.0))
                    vp_st_err = abs(float(vp["vp_steer_deg"]) - vp_driven_deg) if (vp and "vp_steer_deg" in vp) else None
                    ae_st_err = abs(float(ae["ae_steer_deg"]) - ae_driven_deg) if (ae and "ae_steer_deg" in ae) else None
                else:
                    ae_xy: List[Sequence[float]] = []
                    if ae and ae.get("traj_xy"):
                        if ae.get("pose_xyy") and vp and vp.get("pose_xyy") and ae.get("scene") == vp.get("scene"):
                            t_se2 = transform_traj_se2(
                                [[p[0], p[1], 0.0, 0.0, 0.0, 0.0] for p in ae["traj_xy"]],
                                tuple(ae["pose_xyy"]),
                                tuple(vp["pose_xyy"]),
                            )
                            ae_xy = [[r[0], r[1]] for r in t_se2]
                        else:
                            ae_xy = ae["traj_xy"]
                    lat = RL.compare_paths_lateral(vp_xy, ae_xy, gt_xy)
                    driven_deg = RL.curvature_to_steering_wheel_deg(float((vp or {}).get("driven_curv") or 0.0))
                    vp_st_err = abs(float(vp["vp_steer_deg"]) - driven_deg) if (vp and "vp_steer_deg" in vp) else None
                    ae_st_err = abs(float(ae["ae_steer_deg"]) - driven_deg) if (ae and "ae_steer_deg" in ae and vp) else None

                def _push(key: str, val: Optional[float]) -> Optional[float]:
                    if val is not None and math.isfinite(val):
                        buf = self.acc[key]
                        buf.append(float(val))
                        if len(buf) > 500:
                            del buf[:-500]
                    return (sum(self.acc[key]) / len(self.acc[key])) if self.acc[key] else None

                comp = {
                    "vp_vs_gt_m": lat["vp_vs_gt_m"],
                    "ae_vs_gt_m": lat["ae_vs_gt_m"],
                    "vp_vs_ae_m": lat["vp_vs_ae_m"],
                    "vp_vs_gt_avg": _push("vp_vs_gt", lat["vp_vs_gt_m"]),
                    "ae_vs_gt_avg": _push("ae_vs_gt", lat["ae_vs_gt_m"]),
                    "vp_vs_ae_avg": _push("vp_vs_ae", lat["vp_vs_ae_m"]),
                    "vp_steer_err_deg": vp_st_err,
                    "ae_steer_err_deg": ae_st_err,
                    "vp_steer_err_avg": _push("vp_steer", vp_st_err),
                    "ae_steer_err_avg": _push("ae_steer", ae_st_err),
                }
            banner = RL.render_comparison_banner(vp, ae, comp, out_wh=(2544, 132))
            self.pub_cmp.publish(_img_msg(_hdr(self.get_clock().now().to_msg(), "base_link"), banner))

    rclpy.init(args=sys.argv)
    nodes = []
    if args.role in ("player", "all"):
        scenes_loaded = []
        for sid in args.scenes:
            if args.synthetic:
                scenes_loaded.append(generate_synthetic_scene(sid, num_frames=args.max_frames or 150))
            else:
                scenes_loaded.append(load_kitscenes_scene(Path(args.data_dir), sid, max_frames=args.max_frames))
        nodes.append(CesScenePlayer(scenes_loaded))
    if args.role in ("visionpilot", "all"):
        nodes.append(VisionPilotNode())
    if args.role in ("autoe2e", "all"):
        nodes.append(AutoE2ENode())
    if args.role in ("compare", "all"):
        nodes.append(CompareNode())

    executor = MultiThreadedExecutor(num_threads=max(4, len(nodes) * 2))
    for n in nodes:
        executor.add_node(n)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    try:
        while rclpy.ok() and not done.is_set():
            executor.spin_once(timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        for n in nodes:
            if hasattr(n, "stop_evt"):
                n.stop_evt.set()
            if hasattr(n, "cond"):
                with n.cond:
                    n.stop_flag = True
                    n.cond.notify()
            if hasattr(n, "ref_cond"):
                with n.ref_cond:
                    n.stop_flag = True
                    n.ref_cond.notify()
            if hasattr(n, "out_pool"):
                n.out_pool.shutdown(wait=False)
            if hasattr(n, "http"):
                n.http.close()
            if getattr(n, "log_f", None):
                n.log_f.close()
            n.destroy_node()
        rclpy.try_shutdown()
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CES Split-Screen Synchronized KITScenes Replay + Dual TT Inference Nodes")
    ap.add_argument("--role", choices=("player", "visionpilot", "autoe2e", "compare", "all"), default="all")
    ap.add_argument("--data-dir", default="/ces_data", help="KITScenes extracted scenes directory")
    ap.add_argument("--scenes", nargs="+", default=["ba826f49", "d96782f8"])
    ap.add_argument("--synthetic", action="store_true", help="use built-in procedural KITScenes-like scene")
    ap.add_argument("--rate", type=float, default=1.0, help="replay speed multiplier (1.0 = real-time 10 Hz / 2 Hz)")
    ap.add_argument("--ae-hz", type=float, default=2.0, help="AutoE2E step cadence (default 2.0 Hz)")
    ap.add_argument("--loop", action="store_true", help="loop continuously across scenes (booth mode)")
    ap.add_argument("--max-frames", type=int, default=0, help="cap frames per scene (0 = full scene)")
    ap.add_argument("--vp-url", default="http://tt-ces-vision-pilot:20000")
    ap.add_argument("--ae-url", default="http://tt-ces-auto-e2e:20001")
    ap.add_argument("--vp-chip", type=int, default=0)
    ap.add_argument("--ae-chip", type=int, default=2)
    ap.add_argument("--vp-timeout", type=float, default=2.0)
    ap.add_argument("--ae-timeout", type=float, default=5.0)
    ap.add_argument("--vp-conf", type=float, default=0.6)
    ap.add_argument("--vp-iou", type=float, default=0.45)
    ap.add_argument("--vp-infer-width", type=int, default=0,
                    help="Optional fallback downscale width inside VisionPilotNode when player does not pass infer_front_path")
    ap.add_argument("--ae-infer-width", type=int, default=0,
                    help="Optional fallback downscale width inside AutoE2ENode when player does not pass infer_surround_paths")
    ap.add_argument("--ego-mesh", default=DEFAULT_EGO_MESH)
    ap.add_argument("--unified", action="store_true", help="skip legacy dual-RViz point clouds & extra views for smooth single-RViz mode")
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--dry-run", action="store_true", help="validate arguments/scenes and exit without ROS")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    # Filter out ROS 2 `--ros-args` if invoked under ROS launch
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--ros-args" in raw_argv:
        raw_argv = raw_argv[:raw_argv.index("--ros-args")]
    args = parse_args(raw_argv)
    if args.dry_run:
        summary = {
            "role": args.role,
            "scenes": args.scenes,
            "synthetic": args.synthetic,
            "data_dir": args.data_dir,
            "rate": args.rate,
            "ae_hz": args.ae_hz,
            "loop": args.loop,
            "vp_url": args.vp_url,
            "ae_url": args.ae_url,
            "vp_chip": args.vp_chip,
            "ae_chip": args.ae_chip,
        }
        print(json.dumps(summary, indent=2))
        return 0
    return _run_ros(args)


if __name__ == "__main__":
    raise SystemExit(main())
