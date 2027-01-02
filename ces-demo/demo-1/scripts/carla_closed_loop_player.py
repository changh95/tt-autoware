#!/usr/bin/env python3
"""carla_closed_loop_player.py - Phase 2 CARLA 1.0 Closed-Loop ROS 2 Bridge for QuietBox2 CES Demo.

Drop-in replacement for `ces_replay_node.py --role player` inside the Autoware ROS 2 Humble container:
  - Connects to CARLA 1.0 (running on Blackhole Chip 2 & Chip 3 via tt-raster + Mesa 26.3.0),
    loads `Town04_Opt` in synchronous mode (`fixed_delta_seconds=0.1`), spawns ego `vehicle.lincoln.mkz`
    on the highway loop + optional AI Traffic Manager NPCs.
  - Captures frame-locked RGB images from:
      * 1x VisionPilot front camera (`1024x512`, `fov=54 deg`, `x=1.5, z=1.6`, 10 Hz)
      * 6x AutoE2E surround cameras (`front 1024x1024` + 5x `512x512`, `fov=87 deg`, `sensor_tick=0.5` = 2 Hz)
      * 1x ego collision sensor for automatic collision/off-road recovery.
  - Rasterizes live OpenDRIVE 1.4 HD map (`[14, 450, 300]`) & planned highway route (`[2, 450, 300]`)
    via `carla_xodr_rasterizer.py`.
  - Publishes the EXACT Phase 1 ROS 2 topic/TF/JSON contract consumed by `visionpilot`, `autoe2e`,
    `compare`, and the Single Native Autoware RViz2 window (`ces_unified.rviz`).
  - Runs TRUE closed-loop vehicle control (`ClosedLoopController`) subscribing to `/ces/ui/vp_stats`
    and `/ces/ui/ae_stats` (+ `/ces/ae/trajectory`) and calling `vehicle.apply_control(...)` every tick!

Pure-Python `ClosedLoopController`, camera calibration builders, and history helpers are importable
and unit-testable without CARLA or ROS 2.
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import math
import os
import queue
import signal
import struct
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import carla_xodr_rasterizer as XODR  # noqa: E402
import ces_replay_node as RN  # noqa: E402
import ces_rviz_lib as RL  # noqa: E402

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None


# --------------------------------------------------------------------------- Camera Rig Specifications (CARLA LH)
# VisionPilot 3-in-1 front virtual camera (54 deg HFOV, windshield mount)
VP_FRONT_CAM_SPEC: Dict[str, Any] = {
    "width": 1024,
    "height": 512,
    "fov_deg": 54.0,
    "x": 1.5,
    "y": 0.0,
    "z": 1.6,
    "pitch": 0.0,
    "yaw": 0.0,
    "roll": 0.0,
}

# Fast real-time preset (384x192 VP + 384x204 AE front + 5x 192x124 AE surround -> ~96ms 2-cam / ~8.2 FPS
# on Town05_Opt Skyscraper Ring Highway). Preserves exact 2:1 VP, 1.882:1 AE front & 1.548:1 AE surround ratios.
VP_FRONT_CAM_SPEC_FAST: Dict[str, Any] = {**VP_FRONT_CAM_SPEC, "width": 384, "height": 192}

# Crisp 25+ FPS Dual-Chip Blackhole preset (512x256 VP + 512x272 AE front + 5x 192x124 AE surround:
# sharp 512px front displays + fast 192x124 surround thumbnails cutting surround pixels by 45% on Chip 3!).
VP_FRONT_CAM_SPEC_CRISP: Dict[str, Any] = {**VP_FRONT_CAM_SPEC, "width": 512, "height": 256}

# Sharp HD-mid Blackhole preset (768x384 VP + 800x424 AE front + 5x 320x208 AE surround:
# near-1:1 804x452 AutoE2E display + crisp 768px VisionPilot display with downscaled network inputs!).
VP_FRONT_CAM_SPEC_SHARP: Dict[str, Any] = {**VP_FRONT_CAM_SPEC, "width": 768, "height": 384}

# Default decoupled network inference widths (HD original goes to RViz2 & Tailscale /live;
# cleanly downscaled INTER_AREA copy with exact scaled K_infer goes over HTTP to Chip 0 / Chip 1).
VP_INFER_DEFAULT_MAX_W: int = 640   # 1024x512 HD display -> 640x320 Chip 0 inference (2.56x fewer px)
AE_INFER_DEFAULT_MAX_W: int = 512   # 1024x544 HD display -> 512x272 Chip 1 front inference (4.0x fewer px)

# Physical roof sensor-rig yaw offset of the KITScenes training vehicle (`T_world_ego` X-axis is
# yawed slightly CW relative to straight-ahead vehicle motion in ba826f49 & d96782f8). Calibrated
# to -0.85 deg via 9-step temporal Blackhole Chip 1 ablation across Town04_Opt straights & 46-deg curves.
KITSCENES_RIG_YAW_OFFSET_RAD: float = math.radians(-0.85)

# AutoE2E Reactive v1.0 6-camera surround ring (CARLA LH coordinates: +X fwd, +Y right, +Z up, +yaw right)
# Matches exact KITScenes native aspect ratios (front 1.882:1 -> fy/fx=1.882 vs KS 1.887, hfov=88.2 deg;
# surround 1.542:1 -> fy/fx=1.542 vs KS 1.542, hfov=87.0 deg) and roof mount positions (ref_height=2.05 m).
AE_SURROUND_RIG: Dict[str, Dict[str, Any]] = {
    "front":       {"width": 1024, "height": 544, "fov_deg": 88.2, "x":  0.42, "y":  0.00, "z": 1.67, "pitch": 0.0, "yaw":    0.0, "roll": 0.0},
    "front_left":  {"width":  512, "height": 332, "fov_deg": 87.0, "x":  0.10, "y": -0.18, "z": 1.87, "pitch": 0.0, "yaw":  -60.0, "roll": 0.0},
    "front_right": {"width":  512, "height": 332, "fov_deg": 87.0, "x":  0.11, "y":  0.18, "z": 1.87, "pitch": 0.0, "yaw":   60.0, "roll": 0.0},
    "rear_left":   {"width":  512, "height": 332, "fov_deg": 87.0, "x": -0.10, "y": -0.18, "z": 1.86, "pitch": 0.0, "yaw": -120.0, "roll": 0.0},
    "rear":        {"width":  512, "height": 332, "fov_deg": 87.0, "x": -0.20, "y":  0.00, "z": 1.86, "pitch": 0.0, "yaw":  180.0, "roll": 0.0},
    "rear_right":  {"width":  512, "height": 332, "fov_deg": 87.0, "x": -0.10, "y":  0.18, "z": 1.87, "pitch": 0.0, "yaw":  120.0, "roll": 0.0},
}

AE_SURROUND_RIG_FAST: Dict[str, Dict[str, Any]] = {
    k: ({**v, "width": 384, "height": 204} if k == "front" else {**v, "width": 192, "height": 124})
    for k, v in AE_SURROUND_RIG.items()
}

AE_SURROUND_RIG_CRISP: Dict[str, Dict[str, Any]] = {
    k: ({**v, "width": 512, "height": 272} if k == "front" else {**v, "width": 192, "height": 124})
    for k, v in AE_SURROUND_RIG.items()
}

AE_SURROUND_RIG_SHARP: Dict[str, Dict[str, Any]] = {
    k: ({**v, "width": 800, "height": 424} if k == "front" else {**v, "width": 320, "height": 208})
    for k, v in AE_SURROUND_RIG.items()
}

# Verified ultra-fast low-poly UE4 CARLA vehicles on Town05_Opt (2-cam 384px in-frustum benchmark):
#   ford.mustang (+1.2 ms/car), audi.tt (+2.3 ms/car) -> NPC fleet excludes chevrolet.impala (+3.7 ms/car),
#   ford.crown (+23.7 ms/car — 20x slower!) & mercedes.ccc (+6.5 ms/car); vivid paint colors keep rich variety!
FAST_UE4_EGO_IDS: Tuple[str, ...] = (
    "vehicle.ue4.ford.mustang",
    "vehicle.ue4.audi.tt",
    "vehicle.ue4.chevrolet.impala",
)
FAST_UE4_NPC_IDS: Tuple[str, ...] = (
    "vehicle.ue4.ford.mustang",
    "vehicle.ue4.audi.tt",
)

# Diverse realistic daylight automotive paint colors (R,G,B) so NPC traffic stands out vividly
VIVID_NPC_COLORS: Tuple[str, ...] = (
    "242,244,248",  # pearl white
    "195,28,34",    # crimson red
    "28,86,185",    # cobalt blue
    "240,192,20",   # taxi yellow
    "184,192,202",  # metallic silver
    "32,124,68",    # emerald green
    "226,120,26",   # burnt orange
    "38,148,188",   # bright cyan
    "142,24,52",    # burgundy
    "98,108,124",   # steel gray
    "232,168,36",   # sunset gold
    "104,54,158",   # royal purple
    "76,142,58",    # olive lime
    "218,62,92",    # coral red
)


def camera_specs_for_preset(preset: str = "full") -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Return `(vp_spec, ae_rig)` for `'full'` (1024px HD), `'sharp'` (768/800px), `'crisp'` (512px), or `'fast'` (384px)."""
    if preset == "full":
        return dict(VP_FRONT_CAM_SPEC), {k: dict(v) for k, v in AE_SURROUND_RIG.items()}
    if preset == "sharp":
        return dict(VP_FRONT_CAM_SPEC_SHARP), {k: dict(v) for k, v in AE_SURROUND_RIG_SHARP.items()}
    if preset == "crisp":
        return dict(VP_FRONT_CAM_SPEC_CRISP), {k: dict(v) for k, v in AE_SURROUND_RIG_CRISP.items()}
    return dict(VP_FRONT_CAM_SPEC_FAST), {k: dict(v) for k, v in AE_SURROUND_RIG_FAST.items()}


def build_vp_camera_calibration(spec: Mapping[str, Any] = VP_FRONT_CAM_SPEC) -> Dict[str, Any]:
    """Compute exact VisionPilot front camera intrinsics K and base_link<-camera 4x4 transform."""
    K = XODR.carla_pinhole_intrinsics(int(spec["width"]), int(spec["height"]), float(spec["fov_deg"]))
    T_bc = XODR.carla_cam_extrinsics_to_ref(
        float(spec["x"]), float(spec["y"]), float(spec["z"]),
        float(spec.get("pitch", 0.0)), float(spec.get("yaw", 0.0)), float(spec.get("roll", 0.0)),
        ref_height_m=0.0,
    )
    return {
        "width": int(spec["width"]),
        "height": int(spec["height"]),
        "hfov_deg": float(spec["fov_deg"]),
        "K": K,
        "T_base_cam": T_bc,
    }


def build_vp_infer_calibration(
    vp_calib: Mapping[str, Any],
    max_width: int = VP_INFER_DEFAULT_MAX_W,
) -> Dict[str, Any]:
    """Compute exact downscaled VisionPilot inference dimensions & scaled intrinsics `K_infer`."""
    orig_w, orig_h = int(vp_calib["width"]), int(vp_calib["height"])
    inf_w, inf_h = RL.compute_downscaled_wh(orig_w, orig_h, max_width)
    sx, sy = inf_w / float(orig_w), inf_h / float(orig_h)
    return {
        "width": inf_w,
        "height": inf_h,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "hfov_deg": float(vp_calib["hfov_deg"]),
        "K": RL.scale_intrinsics(vp_calib["K"], sx, sy),
        "T_base_cam": vp_calib["T_base_cam"],
        "scale_x": sx,
        "scale_y": sy,
        "downscaled": (inf_w != orig_w or inf_h != orig_h),
    }


def _rotate_T_z(T: Sequence[Sequence[float]], yaw_rad: float) -> List[List[float]]:
    """Left-multiply a 4x4 rigid transform by Rz(yaw_rad)."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    r00, r01 = c, -s
    r10, r11 = s, c
    out = [list(map(float, row)) for row in T]
    for col in range(4):
        x, y = out[0][col], out[1][col]
        out[0][col] = r00 * x + r01 * y
        out[1][col] = r10 * x + r11 * y
    return out


def build_carla_autoe2e_calibration(
    rig: Mapping[str, Mapping[str, Any]] = AE_SURROUND_RIG,
    *,
    ref_height_m: float = RL.AE_EGO_HEIGHT_M,
    rig_yaw_offset_rad: float = 0.0,
) -> Dict[str, Any]:
    """Compute exact AutoE2E 6-camera calibration dict (`intrinsics` 3x3 + `T_ref_from_camera` 4x4 in KITScenes FLU)."""
    cams: Dict[str, Any] = {}
    for cname in RL.AE_CAMERAS:
        sp = rig[cname]
        T_rc = XODR.carla_cam_extrinsics_to_ref(
            float(sp["x"]), float(sp["y"]), float(sp["z"]),
            float(sp.get("pitch", 0.0)), float(sp.get("yaw", 0.0)), float(sp.get("roll", 0.0)),
            ref_height_m=ref_height_m,
        )
        if abs(rig_yaw_offset_rad) > 1e-9:
            T_rc = _rotate_T_z(T_rc, -float(rig_yaw_offset_rad))
        cams[cname] = {
            "intrinsics": XODR.carla_pinhole_intrinsics(int(sp["width"]), int(sp["height"]), float(sp["fov_deg"])),
            "T_ref_from_camera": T_rc,
        }
    return {"cameras": cams}


def build_autoe2e_infer_calibration(
    rig: Mapping[str, Mapping[str, Any]] = AE_SURROUND_RIG,
    *,
    max_width: int = AE_INFER_DEFAULT_MAX_W,
    ref_height_m: float = RL.AE_EGO_HEIGHT_M,
    rig_yaw_offset_rad: float = 0.0,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Build downscaled AutoE2E 6-camera inference specs & exact scaled `K_infer` calibration.

    Cameras wider than `max_width` (e.g. `1024x544` HD front -> `512x272`) get exact scaled intrinsics
    `K_infer = scale_intrinsics(K_orig, infer_w/orig_w, infer_h/orig_h)` while keeping `T_ref_from_camera`
    identical, preserving pixel-exact 3D BEV projection invariance with 4x smaller HTTP payloads.
    """
    disp_calib = build_carla_autoe2e_calibration(
        rig, ref_height_m=ref_height_m, rig_yaw_offset_rad=rig_yaw_offset_rad,
    )
    infer_rig: Dict[str, Dict[str, Any]] = {}
    infer_cams: Dict[str, Any] = {}
    for cname in RL.AE_CAMERAS:
        sp = rig[cname]
        orig_w, orig_h = int(sp["width"]), int(sp["height"])
        inf_w, inf_h = RL.compute_downscaled_wh(orig_w, orig_h, max_width)
        sx, sy = inf_w / float(orig_w), inf_h / float(orig_h)
        infer_rig[cname] = {
            **sp,
            "width": inf_w,
            "height": inf_h,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "scale_x": sx,
            "scale_y": sy,
            "downscaled": (inf_w != orig_w or inf_h != orig_h),
        }
        infer_cams[cname] = {
            "intrinsics": RL.scale_intrinsics(disp_calib["cameras"][cname]["intrinsics"], sx, sy),
            "T_ref_from_camera": disp_calib["cameras"][cname]["T_ref_from_camera"],
        }
    return infer_rig, {"cameras": infer_cams}


# --------------------------------------------------------------------------- History & Geometry Helpers (pure Python)
def build_live_egomotion_history(
    samples: Sequence[Tuple[float, float, float, float]],
    *,
    steps: int = 64,
) -> List[float]:
    """Pack up to 64 oldest-first `(speed_mps, accel_mps2, yaw_rate_rad_s, curvature_1_m)` samples into
    256 floats, clamping early frames to the oldest available sample and zeroing the latest accel
    per KITScenes training policy."""
    if not samples:
        return [0.0] * (steps * 4)
    n = len(samples)
    out: List[float] = []
    for k in range(steps):
        idx = max(0, n - steps + k)
        v, a, yr, curv = samples[idx]
        if k == steps - 1:
            a = 0.0
        out.extend([float(v), float(a), float(yr), float(curv)])
    return out


def transform_world_xy_to_base(
    world_xy: Sequence[Sequence[float]],
    ego_pose_xyy: Tuple[float, float, float],
) -> List[Tuple[float, float]]:
    """Transform world FLU `(x, y)` points into current ego `base_link` FLU `(x, y)`."""
    x0, y0, yaw0 = float(ego_pose_xyy[0]), float(ego_pose_xyy[1]), float(ego_pose_xyy[2])
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    out: List[Tuple[float, float]] = []
    for p in world_xy:
        dx = float(p[0]) - x0
        dy = float(p[1]) - y0
        out.append((c * dx - s * dy, s * dx + c * dy))
    return out


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


# --------------------------------------------------------------------------- Closed-Loop Controller (pure Python)
@dataclass
class ControlCommand:
    """Normalized CARLA VehicleControl output (+ diagnostic telemetry)."""
    throttle: float
    steer: float  # CARLA convention: [-1, +1], +steer = RIGHT, -steer = LEFT
    brake: float
    hand_brake: bool = False
    reverse: bool = False
    target_speed_mps: float = 0.0
    mode: str = "visionpilot"
    reason: str = "ok"
    autopilot: bool = False


class ClosedLoopController:
    """Thread-safe closed-loop lateral + longitudinal controller for CARLA 1.0.

    Supports three driver modes:
      - `visionpilot`: Spatial curvature + CTE + Pure-Pursuit steering on VisionPilot's fused
        AutoSteer/AutoDrive outputs, plus CIPO-aware ACC longitudinal PID (smooth braking < 35 m,
        full stop < 10 m).
      - `autoe2e`: SE(2)-carried Pure-Pursuit lookahead on AutoE2E's live 6.4 s trajectory with
        yaw-rate damping & optional map-corridor safety clamp, plus velocity/accel PID tracking.
      - `autopilot`: Delegates driving to CARLA Traffic Manager autopilot while logging telemetry.

    Coordinate sign convention:
      - Perception/planning inputs (`vp_curv`, `cte_m`, `centerline_xy`, `traj_xy`, `yaw_rate_rad_s`,
        `lane_cte_flu`) are in right-handed Autoware/KITScenes **FLU** (`+X` forward, `+Y` left,
        `+curv` = left turn, `+cte` = lane center to the left).
      - Output `ControlCommand.steer` is in **CARLA** convention (`-1` full LEFT, `+1` full RIGHT).
    """

    def __init__(
        self,
        *,
        driver: str = "visionpilot",
        target_speed_mps: float = 14.0,
        max_speed_mps: float = 22.0,
        dt_s: float = 0.1,
        wheelbase_m: float = RL.VP_WHEELBASE_M,
        max_steer_rad: float = 0.61,  # ~35 deg max road-wheel angle (Lincoln MKZ)
        k_curv: Optional[float] = None,
        k_cte: float = 0.16,
        k_yaw_damp: float = 0.12,
        max_steer_rate: float = 0.25,
        cipo_slow_dist_m: float = 35.0,
        cipo_stop_dist_m: float = 10.0,
        max_offroad_m: float = 5.5,
        corridor_clamp_m: float = 1.8,
        stale_timeout_s: float = 1.5,
    ):
        if driver not in ("visionpilot", "autoe2e", "autopilot"):
            raise ValueError(f"driver must be visionpilot|autoe2e|autopilot, got {driver!r}")
        self.driver = driver
        self.target_speed_mps = float(target_speed_mps)
        self.max_speed_mps = float(max_speed_mps)
        self.dt_s = max(0.01, float(dt_s))
        self.wheelbase_m = float(wheelbase_m)
        self.max_steer_rad = max(0.15, float(max_steer_rad))
        self._explicit_k_curv = k_curv is not None
        # Bicycle-model small-angle steering gain: steer_norm = -(wheelbase / max_steer_rad) * curv_flu
        self.k_curv = float(k_curv) if k_curv is not None else (self.wheelbase_m / self.max_steer_rad)
        self.steering_curve: List[Tuple[float, float]] = [(0.0, 1.0)]
        self.k_cte = float(k_cte)
        self.k_yaw_damp = float(k_yaw_damp)
        self.max_steer_rate = float(max_steer_rate)
        self.cipo_slow_dist_m = float(cipo_slow_dist_m)
        self.cipo_stop_dist_m = float(cipo_stop_dist_m)
        self.max_offroad_m = float(max_offroad_m)
        self.corridor_clamp_m = float(corridor_clamp_m)
        self.stale_timeout_s = float(stale_timeout_s)

        self._lock = threading.Lock()
        self.reset()

    def set_driver(self, driver: str) -> None:
        """Switch active closed-loop driver smoothly at runtime (for `auto-toggle` exhibition mode)."""
        if driver not in ("visionpilot", "autoe2e", "autopilot"):
            raise ValueError(f"driver must be visionpilot|autoe2e|autopilot, got {driver!r}")
        with self._lock:
            if self.driver != driver:
                self.driver = driver
                self._speed_err_int = 0.0
                self._prev_speed_err = 0.0

    def set_vehicle_physics(
        self,
        *,
        wheelbase_m: Optional[float] = None,
        max_steer_rad: Optional[float] = None,
        steering_curve: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> None:
        """Calibrate steering kinematics from live CARLA `VehiclePhysicsControl` (prevents 2x over-steer on 70-deg MKZ)."""
        with self._lock:
            if wheelbase_m is not None and float(wheelbase_m) > 1.0:
                self.wheelbase_m = float(wheelbase_m)
            if max_steer_rad is not None and float(max_steer_rad) > 0.15:
                self.max_steer_rad = float(max_steer_rad)
            if not self._explicit_k_curv:
                self.k_curv = self.wheelbase_m / self.max_steer_rad
            if steering_curve:
                pts = sorted((float(k), float(v)) for k, v in steering_curve)
                if pts:
                    self.steering_curve = pts

    def _effective_max_steer_rad(self, speed_mps: float) -> float:
        """Evaluate CARLA speed-dependent max wheel angle (`max_steer_rad * steering_curve(v_kmh)`)."""
        curve = self.steering_curve
        if not curve:
            return self.max_steer_rad
        v_kmh = max(0.0, float(speed_mps) * 3.6)
        if v_kmh <= curve[0][0]:
            scale = curve[0][1]
        elif v_kmh >= curve[-1][0]:
            scale = curve[-1][1]
        else:
            scale = curve[-1][1]
            for i in range(len(curve) - 1):
                x0, y0 = curve[i]
                x1, y1 = curve[i + 1]
                if x0 <= v_kmh <= x1:
                    t = (v_kmh - x0) / max(1e-6, x1 - x0)
                    scale = y0 + t * (y1 - y0)
                    break
        return max(0.15, self.max_steer_rad * max(0.2, scale))

    def reset(self) -> None:
        with self._lock:
            self._vp_stats: Optional[Dict[str, Any]] = None
            self._vp_ts: float = -1e9
            self._ae_stats: Optional[Dict[str, Any]] = None
            self._ae_ts: float = -1e9
            self._ae_traj6: Optional[List[List[float]]] = None
            self._ae_traj6_pose: Optional[Tuple[float, float, float]] = None
            self._prev_steer: float = 0.0
            self._vp_curv_lpf: float = 0.0
            self._vp_cte_lpf: float = 0.0
            self._speed_err_int: float = 0.0
            self._prev_speed_err: float = 0.0
            self._collision_latched: bool = False
            self._collision_impulse: float = 0.0
            self._stuck_ticks: int = 0

    def update_vp_stats(self, stats: Mapping[str, Any], now_s: Optional[float] = None) -> None:
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            self._vp_stats = dict(stats)
            self._vp_ts = ts

    def update_ae_stats(self, stats: Mapping[str, Any], now_s: Optional[float] = None) -> None:
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            self._ae_stats = dict(stats)
            self._ae_ts = ts

    def update_ae_trajectory(
        self,
        traj_6col: Sequence[Sequence[float]],
        pose_xyy: Optional[Tuple[float, float, float]] = None,
        now_s: Optional[float] = None,
    ) -> None:
        """Optionally ingest full 6-col `[x, y, yaw, speed, accel, curv]` AutoE2E trajectory in ego frame."""
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            self._ae_traj6 = [[float(v) for v in row[:6]] for row in traj_6col]
            self._ae_traj6_pose = tuple(float(v) for v in pose_xyy) if pose_xyy is not None else None
            self._ae_ts = max(self._ae_ts, ts)

    def notify_collision(self, impulse_ns: float) -> None:
        if float(impulse_ns) >= 50.0:
            with self._lock:
                self._collision_latched = True
                self._collision_impulse = max(self._collision_impulse, float(impulse_ns))

    def _rate_limit_steer(self, target_steer: float, max_abs: float = 1.0) -> float:
        tgt = _clamp(target_steer, -max_abs, max_abs)
        eff_rate = self.max_steer_rate * (self.dt_s / 0.1) if self.max_steer_rate < 0.5 else self.max_steer_rate
        delta = _clamp(tgt - self._prev_steer, -eff_rate, eff_rate)
        self._prev_steer = _clamp(self._prev_steer + delta, -max_abs, max_abs)
        return self._prev_steer

    def _speed_pid(
        self,
        v_target: float,
        v_curr: float,
        accel_ff: float = 0.0,
    ) -> Tuple[float, float]:
        err = v_target - v_curr
        self._speed_err_int = _clamp(self._speed_err_int + err * self.dt_s, -1.5, 1.5)
        d_err = (err - self._prev_speed_err) / self.dt_s
        self._prev_speed_err = err
        u = 0.35 * err + 0.06 * self._speed_err_int + 0.04 * d_err + 0.12 * accel_ff
        if u >= 0.0:
            return (_clamp(u, 0.0, 0.78), 0.0)
        if err > -0.25 and accel_ff > -0.5:
            # Gentle coasting deadband
            return (0.0, 0.0)
        return (0.0, _clamp(-u * 0.55, 0.0, 1.0))

    def _compute_visionpilot(
        self,
        speed_mps: float,
        yaw_rate_rad_s: float,
        vp: Optional[Dict[str, Any]],
        stale: bool,
        *,
        lane_cte_flu: Optional[float] = None,
        route_hdg_err_flu: Optional[float] = None,
        route_curv_flu: Optional[float] = None,
        lead_dist_m: Optional[float] = None,
    ) -> ControlCommand:
        if vp is None or stale:
            steer = self._rate_limit_steer(self._prev_steer * 0.7)
            v_tgt = min(self.target_speed_mps * 0.5, 6.0)
            thr, brk = self._speed_pid(v_tgt, speed_mps)
            return ControlCommand(thr, steer, brk, target_speed_mps=v_tgt,
                                  mode="visionpilot", reason="waiting_vp_stats")

        curv_vp = float(vp.get("vp_curv") or 0.0)
        inliers = int(vp.get("inliers") or 0)
        cline = vp.get("centerline_xy") or []

        # Extract CTE: prefer explicit `cte_m`, else `centerline_xy[0][1]` (ces_replay_node line 931 convention)
        if vp.get("cte_m") is not None:
            cte_flu = float(vp["cte_m"])
        elif cline and abs(float(cline[0][0])) < 0.6:
            cte_flu = float(cline[0][1])
        else:
            cte_flu = 0.0

        # Extract VisionPilot's own camera-perceived lane heading angle (+left, rad)
        hdg_vp = 0.0
        if vp.get("vp_yaw_rad") is not None:
            hdg_vp = _clamp(float(vp["vp_yaw_rad"]), -0.35, 0.35)
        elif inliers >= 12 and len(cline) >= 4:
            fwd_hdg = [(float(p[0]), float(p[1])) for p in cline if float(p[0]) >= 1.5]
            if len(fwd_hdg) >= 3:
                x0, y0 = fwd_hdg[0]
                x1, y1 = fwd_hdg[min(len(fwd_hdg) - 1, 5)]
                if x1 - x0 > 0.5:
                    slope = (y1 - y0) / (x1 - x0) - 0.5 * curv_vp * (x0 + x1)
                    hdg_vp = _clamp(math.atan(slope), -0.35, 0.35)

        # Pure-Pursuit curvature on RANSAC centerline when valid inliers exist.
        # In live driving (`lane_cte_flu is not None`), pick lookahead inside AutoSteer's dense mid-field
        # waypoints [11..20 m] so we avoid backward x->0 quadratic extrapolation noise on `cte_m`!
        curv_pp: Optional[float] = None
        curv_eff = curv_vp
        if inliers >= 12 and len(cline) >= 4:
            ld = (
                _clamp(0.65 * speed_mps + 8.0, 11.0, 20.0)
                if lane_cte_flu is not None
                else _clamp(0.85 * speed_mps + 6.0, 7.0, 20.0)
            )
            target_pt = None
            for pt in cline:
                px, py = float(pt[0]), float(pt[1])
                if px >= 1.5 and math.hypot(px, py) >= ld:
                    target_pt = (px, py)
                    break
            if target_pt is None:
                fwd_pts = [(float(p[0]), float(p[1])) for p in cline if float(p[0]) >= 1.5]
                if fwd_pts:
                    target_pt = fwd_pts[-1]
            if target_pt is not None:
                tx, ty = target_pt
                d2 = tx * tx + ty * ty
                if d2 > 1.0:
                    curv_pp = (2.0 * ty) / d2
                    curv_eff = 0.5 * curv_vp + 0.5 * curv_pp

        # Exact bicycle kinematics normalized by CARLA speed-dependent max wheel angle + excess yaw-rate damping
        eff_max_steer = self._effective_max_steer_rad(speed_mps)
        if lane_cte_flu is not None:
            # Critically-damped pure-camera Pure-Pursuit + visual heading damping (zeta ~ 0.96, zero EMA lag on CTE):
            # Pure-Pursuit at L=14..16m inherently gives K_y=2/L^2, K_psi=2/L (zeta=0.707) from clean mid-field
            # camera waypoints without backward x->0 extrapolation noise; adding +0.045*hdg_vp reaches critical
            # damping and eliminates the +-5 deg sinusoidal camera sway completely!
            if curv_pp is not None:
                kappa_vp = curv_pp + 0.045 * hdg_vp
            else:
                kappa_vp = curv_vp + 0.022 * _clamp(cte_flu, -1.5, 1.5) + 0.25 * hdg_vp
            self._vp_curv_lpf = 0.60 * kappa_vp + 0.40 * self._vp_curv_lpf
            yaw_rate_excess = float(yaw_rate_rad_s) - speed_mps * self._vp_curv_lpf
            steer_raw = -(math.atan(self.wheelbase_m * self._vp_curv_lpf) / eff_max_steer) + 0.05 * yaw_rate_excess
            reason = "vp_cruise"
        else:
            if self._explicit_k_curv:
                steer_curv = self.k_curv * curv_eff
            else:
                steer_curv = math.atan(self.wheelbase_m * curv_eff) / eff_max_steer
            # FLU -> CARLA steer: +curv_flu (left turn) -> -steer; +cte_flu (lane left) -> -steer
            cte_gain = self.k_cte * (0.61 / eff_max_steer)
            steer_raw = -(steer_curv + cte_gain * cte_flu) + self.k_yaw_damp * float(yaw_rate_rad_s)
            reason = "vp_cruise"

        # Continuous confidence-weighted lane-keeping stabilizer (ZERO discontinuous threshold jumps!):
        # VisionPilot (AutoSteer 2.0) is trained for continuous marked highway lanes; when lane markings
        # fade at merges/overpasses (low inliers) or lateral weave exceeds 0.35 m, smoothly blend in
        # critically-damped lane stabilization so Ego #1 tracks smoothly with zero oscillation or wall hits.
        if lane_cte_flu is not None and (route_hdg_err_flu is not None or route_curv_flu is not None):
            vis_conf = _clamp((float(inliers) - 8.0) / 12.0, 0.0, 1.0)
            abs_cte = abs(float(lane_cte_flu))
            drift_w = _clamp((abs_cte - 0.35) / 0.50, 0.0, 1.0)
            blend = max(1.0 - vis_conf, drift_w)
            if blend > 0.01:
                k_guard = float(route_curv_flu or 0.0) + 0.022 * float(lane_cte_flu) + 0.32 * float(route_hdg_err_flu or 0.0)
                yr_ex_g = float(yaw_rate_rad_s) - speed_mps * k_guard
                steer_guard = -(math.atan(self.wheelbase_m * k_guard) / eff_max_steer) + 0.05 * yr_ex_g
                steer_raw = (1.0 - blend) * steer_raw + blend * steer_guard
                if vis_conf < 0.4:
                    reason = "vp_lane_loss_guard"
                elif drift_w > 0.45:
                    reason = "vp_lane_guard"

        # Smooth steering rate cap during live driving prevents sudden wheel jerks
        prev_rate = self.max_steer_rate
        if lane_cte_flu is not None:
            self.max_steer_rate = min(prev_rate, 0.08)
        steer = self._rate_limit_steer(steer_raw, max_abs=0.85)
        self.max_steer_rate = prev_rate

        # CIPO-aware longitudinal ACC
        v_tgt = self.target_speed_mps
        # Curve speed limit (comfort lateral accel <= 3.0 m/s^2)
        k_lim = max(abs(curv_eff), abs(float(route_curv_flu or 0.0)))
        if k_lim > 0.008:
            v_curve = math.sqrt(3.0 / k_lim)
            v_tgt = min(v_tgt, max(5.0, v_curve))

        cipo_d = vp.get("cipo_dist_m")
        # Use closer of camera CIPO and physical forward AEB guard (only when < 16 m to prevent missed-CIPO rear-ends)
        eff_cipo = float(cipo_d) if cipo_d is not None else None
        if lead_dist_m is not None and float(lead_dist_m) < 16.0:
            eff_cipo = float(lead_dist_m) if (eff_cipo is None or float(lead_dist_m) < eff_cipo) else eff_cipo
        if eff_cipo is not None:
            d = float(eff_cipo)
            if d < self.cipo_stop_dist_m:
                self._speed_err_int = 0.0
                brk = _clamp(0.75 + 0.025 * (self.cipo_stop_dist_m - d), 0.75, 1.0)
                return ControlCommand(0.0, steer, brk, target_speed_mps=0.0,
                                      mode="visionpilot", reason=f"cipo_stop_{d:.1f}m")
            if d < self.cipo_slow_dist_m:
                span = max(1.0, self.cipo_slow_dist_m - self.cipo_stop_dist_m)
                frac = _clamp((d - self.cipo_stop_dist_m) / span, 0.0, 1.0)
                v_tgt = min(v_tgt, self.target_speed_mps * frac)
                reason = f"cipo_acc_{d:.1f}m"

        thr, brk = self._speed_pid(v_tgt, speed_mps)
        return ControlCommand(thr, steer, brk, target_speed_mps=v_tgt, mode="visionpilot", reason=reason)

    def _compute_autoe2e(
        self,
        speed_mps: float,
        ego_pose_xyy: Tuple[float, float, float],
        yaw_rate_rad_s: float,
        lane_cte_flu: Optional[float],
        ae: Optional[Dict[str, Any]],
        traj6: Optional[List[List[float]]],
        traj6_pose: Optional[Tuple[float, float, float]],
        stale: bool,
        *,
        route_hdg_err_flu: Optional[float] = None,
        route_curv_flu: Optional[float] = None,
        lead_dist_m: Optional[float] = None,
    ) -> ControlCommand:
        if (ae is None and traj6 is None) or stale:
            steer = self._rate_limit_steer(self._prev_steer * 0.7)
            # Hold current rolling highway speed gently without slamming brakes before AutoE2E's first reply
            v_tgt = max(float(speed_mps), min(self.target_speed_mps * 0.85, 12.0))
            thr, _ = self._speed_pid(v_tgt, speed_mps)
            return ControlCommand(max(thr, 0.14 if speed_mps > 3.0 else thr), steer, 0.0,
                                  target_speed_mps=v_tgt, mode="autoe2e", reason="waiting_ae_stats")

        # Assemble 6-column trajectory in plan-time ego frame
        if traj6 is not None and len(traj6) >= 2:
            raw_traj = traj6
            plan_pose = traj6_pose or (tuple(ae["pose_xyy"]) if (ae and ae.get("pose_xyy")) else None)
            has_vel_cols = True
        elif ae and ae.get("trajectory"):
            raw_traj = [[float(v) for v in row[:6]] for row in ae["trajectory"]]
            plan_pose = tuple(ae["pose_xyy"]) if ae.get("pose_xyy") else None
            has_vel_cols = len(raw_traj[0]) >= 5
        elif ae and ae.get("traj_xy"):
            raw_traj = [[float(p[0]), float(p[1]), 0.0, 0.0, 0.0, 0.0] for p in ae["traj_xy"]]
            plan_pose = tuple(ae["pose_xyy"]) if ae.get("pose_xyy") else None
            has_vel_cols = False
        else:
            steer = self._rate_limit_steer(self._prev_steer * 0.7)
            thr, brk = self._speed_pid(min(self.target_speed_mps * 0.5, 6.0), speed_mps)
            return ControlCommand(thr, steer, brk, target_speed_mps=6.0, mode="autoe2e", reason="empty_ae_traj")

        # Carry 2 Hz plan forward into current 10 Hz ego pose via SE(2)
        if plan_pose is not None and len(plan_pose) >= 3:
            traj = RN.transform_traj_se2(raw_traj, (plan_pose[0], plan_pose[1], plan_pose[2]), ego_pose_xyy)
        else:
            traj = raw_traj

        # Pure-Pursuit lookahead on carried trajectory (longer horizon damps near-field CG bias)
        ld = _clamp(1.1 * speed_mps + 8.0, 10.0, 28.0)
        target_pt: Optional[Tuple[float, float]] = None
        for row in traj:
            tx, ty = float(row[0]), float(row[1])
            if tx >= 1.0 and math.hypot(tx, ty) >= ld:
                target_pt = (tx, ty)
                break
        if target_pt is None:
            fwd = [(float(r[0]), float(r[1])) for r in traj if float(r[0]) >= 1.0]
            if fwd:
                target_pt = fwd[-1]

        reason = "ae_pure_pursuit"
        eff_max_steer = self._effective_max_steer_rad(speed_mps)
        if target_pt is not None:
            tx, ty = target_pt
            d2 = tx * tx + ty * ty
            kappa_ae = (2.0 * ty) / max(1.0, d2)
        else:
            kappa_ae = float((ae or {}).get("ae_curv") or 0.0)
            reason = "ae_curv_fallback"

        kappa_cmd = kappa_ae
        # Autoware-style critically-damped lane-corridor projection guard when assigned lane geometry is provided:
        #   damping ratio zeta = K_psi / (2 * sqrt(K_y)) = 0.35 / (2 * sqrt(0.025)) = 1.11 (speed-independent!)
        # Prevents open-loop GRU inertia drift / curve non-initiation while feeding true curve yaw_rate back into
        # egomotion_history so AutoE2E's live Blackhole Chip 1 plan tracks highway curves cleanly.
        if lane_cte_flu is not None and (route_hdg_err_flu is not None or route_curv_flu is not None):
            k_road = float(route_curv_flu or 0.0)
            hdg_err = float(route_hdg_err_flu or 0.0)
            kappa_lane = k_road + 0.025 * float(lane_cte_flu) + 0.35 * hdg_err
            # Allow AutoE2E trajectory nuance inside the lane; smoothly tighten to corridor center on drift/curves
            allow = 0.0025 * max(0.0, 1.0 - min(1.0, abs(float(lane_cte_flu)) / 0.50))
            dk = _clamp(kappa_ae - kappa_lane, -allow, allow)
            kappa_cmd = kappa_lane + dk
            if abs(kappa_ae - kappa_lane) > allow + 1e-4:
                reason = "ae_corridor_guard"
            delta_flu = math.atan(self.wheelbase_m * kappa_cmd)
            steer_raw = -(delta_flu / eff_max_steer) + 0.06 * float(yaw_rate_rad_s)
        else:
            delta_flu = math.atan(self.wheelbase_m * kappa_cmd)
            # FLU -> CARLA steer (-delta_flu / eff_max_steer) + yaw-rate damping (+k * yaw_rate_flu opposes spin)
            steer_raw = -(delta_flu / eff_max_steer) + self.k_yaw_damp * float(yaw_rate_rad_s)
            # Legacy HD-map corridor safety clamp (when only scalar lane_cte_flu is supplied)
            if lane_cte_flu is not None and abs(lane_cte_flu) > self.corridor_clamp_m:
                excess = lane_cte_flu - math.copysign(self.corridor_clamp_m, lane_cte_flu)
                steer_raw -= _clamp(0.20 * excess, -0.35, 0.35)
                reason = "ae_corridor_clamp"

        steer = self._rate_limit_steer(steer_raw, max_abs=0.85)

        # Target speed & accel from AutoE2E 6.4 s trajectory (0..1.0s horizon avoids 1Hz phase-delay oscillation)
        if has_vel_cols:
            sub = traj[: min(10, len(traj))]
            v_plan = sum(max(0.0, float(r[3])) for r in sub) / max(1, len(sub))
            a_plan = sum(float(r[4]) for r in traj[: min(6, len(traj))]) / max(1, min(6, len(traj)))
            if len(traj) >= 20:
                v_mid = sum(max(0.0, float(r[3])) for r in traj[10:20]) / 10.0
                v_plan = 0.7 * v_plan + 0.3 * v_mid
        else:
            n_sp = min(15, len(raw_traj) - 1)
            if n_sp >= 1:
                ds_sum = sum(
                    math.hypot(raw_traj[k + 1][0] - raw_traj[k][0], raw_traj[k + 1][1] - raw_traj[k][1])
                    for k in range(n_sp)
                )
                v_plan = ds_sum / (n_sp * 0.1)
                if n_sp >= 6:
                    v0 = math.hypot(raw_traj[2][0] - raw_traj[0][0], raw_traj[2][1] - raw_traj[0][1]) / 0.2
                    v1 = math.hypot(raw_traj[6][0] - raw_traj[4][0], raw_traj[6][1] - raw_traj[4][1]) / 0.2
                    a_plan = _clamp((v1 - v0) / 0.4, -4.0, 3.0)
                else:
                    a_plan = 0.0
            else:
                v_plan, a_plan = self.target_speed_mps, 0.0

        v_tgt = _clamp(v_plan, 0.0, self.max_speed_mps)
        # Prevent open-loop -0.2 m/s^2 accel bias from compounding down to crawl speed on an empty highway
        # (still obeys genuine AutoE2E hard braking when a_plan <= -0.8 m/s^2, and CIPO/lead ACC below).
        if (route_hdg_err_flu is not None or route_curv_flu is not None) and a_plan > -0.80:
            v_floor = min(self.target_speed_mps, max(11.5, 0.95 * self.target_speed_mps))
            if v_tgt < v_floor:
                v_tgt = v_floor
                a_plan = max(a_plan, 0.0)
        # Comfort curve speed cap (a_lat <= 3.2 m/s^2)
        if abs(kappa_cmd) > 0.008:
            v_curve = math.sqrt(3.2 / abs(kappa_cmd))
            v_tgt = min(v_tgt, max(6.0, v_curve))
        # Forward lead-vehicle ACC / AEB safety guard in Ego #2's assigned lane
        if lead_dist_m is not None:
            d = float(lead_dist_m)
            if d < self.cipo_stop_dist_m:
                self._speed_err_int = 0.0
                brk = _clamp(0.75 + 0.025 * (self.cipo_stop_dist_m - d), 0.75, 1.0)
                return ControlCommand(0.0, steer, brk, target_speed_mps=0.0,
                                      mode="autoe2e", reason=f"ae_aeb_stop_{d:.1f}m")
            if d < self.cipo_slow_dist_m:
                span = max(1.0, self.cipo_slow_dist_m - self.cipo_stop_dist_m)
                frac = _clamp((d - self.cipo_stop_dist_m) / span, 0.0, 1.0)
                v_tgt = min(v_tgt, self.target_speed_mps * frac)
                reason = f"ae_acc_{d:.1f}m"

        if v_tgt < 0.6 and speed_mps < 0.8:
            return ControlCommand(0.0, steer, 0.65, target_speed_mps=0.0, mode="autoe2e", reason="ae_stop")
        # Gentle, well-damped longitudinal tracking prevents bang-bang braking/full-throttle spikes in egomotion_history
        ff_a = _clamp(a_plan, -1.5, 1.5) + (0.18 if (v_tgt > 3.0 and a_plan >= -0.35) else 0.0)
        thr, brk = self._speed_pid(v_tgt, speed_mps, accel_ff=ff_a)
        if speed_mps > 3.0 and thr > 0.48:
            thr = 0.48
        if v_tgt > 2.5 and brk > 0.35:
            brk = 0.35
        return ControlCommand(thr, steer, brk, target_speed_mps=v_tgt, mode="autoe2e", reason=reason)

    def compute_control(
        self,
        speed_mps: float,
        ego_pose_xyy: Tuple[float, float, float],
        *,
        yaw_rate_rad_s: float = 0.0,
        lane_cte_flu: Optional[float] = None,
        route_hdg_err_flu: Optional[float] = None,
        route_curv_flu: Optional[float] = None,
        lead_dist_m: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> ControlCommand:
        """Compute one tick of CARLA VehicleControl (`throttle`, `steer`, `brake`)."""
        ts = time.monotonic() if now_s is None else float(now_s)
        if self.driver == "autopilot":
            return ControlCommand(0.0, 0.0, 0.0, target_speed_mps=self.target_speed_mps,
                                  mode="autopilot", reason="carla_tm_autopilot", autopilot=True)
        with self._lock:
            vp = dict(self._vp_stats) if self._vp_stats is not None else None
            vp_stale = (ts - self._vp_ts) > self.stale_timeout_s
            ae = dict(self._ae_stats) if self._ae_stats is not None else None
            ae_stale = (ts - self._ae_ts) > max(self.stale_timeout_s, 2.5)
            traj6 = [list(r) for r in self._ae_traj6] if self._ae_traj6 is not None else None
            traj6_pose = self._ae_traj6_pose

        if self.driver == "visionpilot":
            return self._compute_visionpilot(
                float(speed_mps), float(yaw_rate_rad_s), vp, vp_stale,
                lane_cte_flu=lane_cte_flu,
                route_hdg_err_flu=route_hdg_err_flu,
                route_curv_flu=route_curv_flu,
                lead_dist_m=lead_dist_m,
            )
        return self._compute_autoe2e(
            float(speed_mps), ego_pose_xyy, float(yaw_rate_rad_s), lane_cte_flu,
            ae, traj6, traj6_pose, ae_stale,
            route_hdg_err_flu=route_hdg_err_flu,
            route_curv_flu=route_curv_flu,
            lead_dist_m=lead_dist_m,
        )

    def check_recovery(
        self,
        episode_ticks: int,
        speed_mps: float,
        *,
        lateral_dist_m: Optional[float] = None,
        cipo_dist_m: Optional[float] = None,
    ) -> Optional[str]:
        """Return recovery reason (`collision`, `offroad`, `stuck`) if ego needs highway respawn."""
        if episode_ticks < 8:
            with self._lock:
                self._collision_latched = False
                self._stuck_ticks = 0
            return None
        with self._lock:
            if self._collision_latched:
                return f"collision_{self._collision_impulse:.0f}Ns"
        if lateral_dist_m is not None and float(lateral_dist_m) > self.max_offroad_m:
            return f"offroad_{float(lateral_dist_m):.2f}m"
        # Stuck detector (disabled when cleanly stopped behind a close lead vehicle)
        if float(speed_mps) < 0.35 and (cipo_dist_m is None or float(cipo_dist_m) > 15.0):
            self._stuck_ticks += 1
            if self._stuck_ticks >= int(round(10.0 / self.dt_s)):
                return "stuck_timeout"
        else:
            self._stuck_ticks = 0
        return None


# --------------------------------------------------------------------------- Atomic RAM Ring Buffer
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_save_npz(path: Path, map_context: Any, route_mask: Any) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, map_context=map_context, route_mask=route_mask)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- CARLA + ROS 2 Live Runtime
def _select_highway_spawns(
    carla_map: Any,
    spawn_points: Sequence[Any],
    *,
    building_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[Any]:
    """Rank CARLA spawn points preferring middle lanes of uninterrupted multi-lane highway stretches
    surrounded by city buildings (when `building_xy` is provided) with gentle sweeping curves ahead."""
    bxy = list(building_xy) if building_xy else []
    scored: List[Tuple[float, int, Any]] = []
    for idx, sp in enumerate(spawn_points):
        wp = carla_map.get_waypoint(sp.location, project_to_road=True)
        if wp is None or wp.is_junction:
            continue
        left_lanes = 0
        l_wp = wp.get_left_lane()
        while l_wp is not None and l_wp.lane_type == wp.lane_type and (l_wp.lane_id * wp.lane_id > 0):
            left_lanes += 1
            l_wp = l_wp.get_left_lane()
        right_lanes = 0
        r_wp = wp.get_right_lane()
        while r_wp is not None and r_wp.lane_type == wp.lane_type and (r_wp.lane_id * wp.lane_id > 0):
            right_lanes += 1
            r_wp = r_wp.get_right_lane()
        same_lanes = 1 + left_lanes + right_lanes
        # Trace 360 m ahead along the straightest continuation to score uninterrupted highway, buildings & curves!
        cur = wp
        clear_m = 0.0
        yaw0 = math.radians(wp.transform.rotation.yaw)
        max_dyaw_60 = 0.0
        tot_dyaw = 0.0
        early_junc = False
        bldg_sum = 0.0
        bldg_samples = 0
        prev_y = yaw0
        yaws_hist: List[float] = [yaw0]
        for step_k in range(90):
            if bxy and (step_k % 3 == 0):
                lx, ly = float(cur.transform.location.x), float(cur.transform.location.y)
                bldg_sum += sum(1 for bx, by in bxy if (bx - lx) ** 2 + (by - ly) ** 2 < 25600.0)
                bldg_samples += 1
            nxts = cur.next(4.0)
            if not nxts:
                break
            cur = min(
                nxts,
                key=lambda w: abs(XODR.wrap_pi(math.radians(w.transform.rotation.yaw) - prev_y)),
            )
            if cur.is_junction and step_k < 25:
                early_junc = True
            ny = math.radians(cur.transform.rotation.yaw)
            # Count multi-lane continuity ahead (penalize stretches that abruptly drop to a 1-lane town street)
            adj_ok = (
                (cur.get_left_lane() is not None and cur.get_left_lane().lane_id * cur.lane_id > 0)
                or (cur.get_right_lane() is not None and cur.get_right_lane().lane_id * cur.lane_id > 0)
            )
            if not adj_ok and step_k < 70:
                break
            clear_m += 4.0
            tot_dyaw += abs(XODR.wrap_pi(ny - prev_y))
            yaws_hist.append(ny)
            if len(yaws_hist) > 15:
                max_dyaw_60 = max(max_dyaw_60, abs(XODR.wrap_pi(yaws_hist[-1] - yaws_hist[-16])))
            prev_y = ny
        middle_bonus = 35.0 if (left_lanes >= 1 and right_lanes >= 1) else 0.0
        # Penalize tight hairpins (> 38 deg / 60m) and early forks; reward uninterrupted 3+ lane skyscraper ring highways!
        hairpin_pen = -120.0 if (same_lanes >= 3 and max_dyaw_60 > 0.66) else 0.0
        junc_pen = -25.0 if early_junc else 0.0
        gentle_bonus = max(0.0, 30.0 - 30.0 * max_dyaw_60)
        scenic_curve_bonus = 35.0 if (0.20 <= tot_dyaw <= 2.10 and max_dyaw_60 <= 0.66) else 0.0
        avg_bldgs = (bldg_sum / bldg_samples) if bldg_samples > 0 else 0.0
        bldg_bonus = min(180.0, 5.5 * avg_bldgs) if (same_lanes >= 2 and max_dyaw_60 <= 0.66) else 0.0
        score = same_lanes * 25.0 + 0.5 * clear_m + middle_bonus + gentle_bonus + scenic_curve_bonus + bldg_bonus + hairpin_pen + junc_pen
        scored.append((same_lanes, score, idx, sp))
    # When the map has a continuous 3+ lane highway (Town05_Opt 6-lane skyscraper ring, Town04_Opt 8-lane highway),
    # restrict spawns strictly to 3+ lane highways so camera-only VisionPilot never enters dead-end 2-lane T-junctions!
    hw3 = [t for t in scored if t[0] >= 3]
    pool = hw3 if hw3 else scored
    pool.sort(key=lambda t: (-t[1], t[2]))
    return [sp for _, _, _, sp in pool] if pool else list(spawn_points)


def _trace_carla_route_flu(
    carla_map: Any,
    ego_loc: Any,
    ego_yaw_deg: float,
    *,
    ahead_m: float = 130.0,
    behind_m: float = 12.0,
    step_m: float = 2.0,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Trace CARLA waypoint lane centerline ahead/behind ego -> `(route_world_flu, ahead_world_flu)`."""
    wp0 = carla_map.get_waypoint(ego_loc, project_to_road=True)
    if wp0 is None:
        return [], []
    # Trace behind
    back_pts: List[Tuple[float, float]] = []
    cur = wp0
    for _ in range(int(behind_m / step_m)):
        prevs = cur.previous(step_m)
        if not prevs:
            break
        cur = prevs[0]
        back_pts.append((float(cur.transform.location.x), -float(cur.transform.location.y)))
    back_pts.reverse()

    # Trace ahead (prefer straightest continuation at forks/junctions)
    ahead_pts: List[Tuple[float, float]] = [
        (float(wp0.transform.location.x), -float(wp0.transform.location.y))
    ]
    cur = wp0
    for _ in range(int(ahead_m / step_m)):
        nxts = cur.next(step_m)
        if not nxts:
            break
        if len(nxts) == 1:
            cur = nxts[0]
        else:
            cur_yaw = math.radians(cur.transform.rotation.yaw)
            cur = min(
                nxts,
                key=lambda w: abs(XODR.wrap_pi(math.radians(w.transform.rotation.yaw) - cur_yaw)),
            )
        ahead_pts.append((float(cur.transform.location.x), -float(cur.transform.location.y)))
    return back_pts + ahead_pts, ahead_pts


def _resample_polyline_10hz(
    pts_world_flu: Sequence[Tuple[float, float]],
    speed_mps: float,
    *,
    count: int = 50,
    dt_s: float = 0.1,
) -> List[Tuple[float, float]]:
    """Resample a world FLU polyline ahead of ego at true 10 Hz constant-speed intervals (`v * dt_s`)
    so ADE/FDE against AutoE2E's 10 Hz trajectory measures real path error without spacing mismatch."""
    if len(pts_world_flu) < 2:
        return list(pts_world_flu)
    ds_step = max(0.5, float(speed_mps) * float(dt_s))
    cum: List[float] = [0.0]
    for i in range(1, len(pts_world_flu)):
        dx = float(pts_world_flu[i][0]) - float(pts_world_flu[i - 1][0])
        dy = float(pts_world_flu[i][1]) - float(pts_world_flu[i - 1][1])
        cum.append(cum[-1] + math.hypot(dx, dy))
    total_len = cum[-1]
    if total_len < 1e-3:
        return [pts_world_flu[0]] * count
    out: List[Tuple[float, float]] = []
    seg = 0
    for k in range(1, count + 1):
        target_s = min(total_len, k * ds_step)
        while seg + 1 < len(cum) - 1 and cum[seg + 1] < target_s:
            seg += 1
        s0, s1 = cum[seg], cum[seg + 1]
        t = (target_s - s0) / max(1e-6, s1 - s0)
        x0, y0 = float(pts_world_flu[seg][0]), float(pts_world_flu[seg][1])
        x1, y1 = float(pts_world_flu[seg + 1][0]), float(pts_world_flu[seg + 1][1])
        out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return out


class _AssignedLaneTracker:
    """Persistent lane-locked CARLA highway route tracker (never jumps to adjacent lanes at lat=1.75m!).

    Maintains a rolling buffer of forward CARLA waypoints along the vehicle's assigned lane and
    computes exact ego-frame signed CTE (+left), heading error (+left), lookahead curvature (+left),
    and `-12m..+135m` world FLU route polyline for `route_mask` and `logged_xy`.
    """

    def __init__(self, carla_map: Any, *, step_m: float = 2.0, ahead_pts: int = 75, behind_pts: int = 8):
        self.carla_map = carla_map
        self.step_m = float(step_m)
        self.ahead_pts = int(ahead_pts)
        self.behind_pts = int(behind_pts)
        self._wps: List[Any] = []
        self._flu: List[Tuple[float, float, float, float]] = []  # (x_flu, y_flu, yaw_flu, z_flu)
        self._idx: int = 0

    @staticmethod
    def _next_straightest(wp: Any, step_m: float) -> Optional[Any]:
        nxts = wp.next(step_m)
        if not nxts:
            return None
        if len(nxts) == 1:
            return nxts[0]
        cy = math.radians(wp.transform.rotation.yaw)
        # Prefer same road/lane continuation or minimum heading change
        return min(
            nxts,
            key=lambda w: (
                0 if (w.road_id == wp.road_id and w.lane_id == wp.lane_id) else 1,
                abs(XODR.wrap_pi(math.radians(w.transform.rotation.yaw) - cy)),
            ),
        )

    @staticmethod
    def _wp_flu(wp: Any) -> Tuple[float, float, float, float]:
        loc = wp.transform.location
        return (
            float(loc.x),
            -float(loc.y),
            XODR.wrap_pi(-math.radians(float(wp.transform.rotation.yaw))),
            float(loc.z),
        )

    def reset(self, start_loc: Any) -> None:
        wp0 = self.carla_map.get_waypoint(start_loc, project_to_road=True)
        self._wps = []
        self._flu = []
        self._idx = 0
        if wp0 is None:
            return
        back: List[Any] = []
        cur = wp0
        for _ in range(self.behind_pts):
            pvs = cur.previous(self.step_m)
            if not pvs:
                break
            cur = pvs[0]
            back.append(cur)
        back.reverse()
        self._wps.extend(back)
        self._idx = len(back)
        self._wps.append(wp0)
        cur = wp0
        for _ in range(self.ahead_pts + 10):
            nxt = self._next_straightest(cur, self.step_m)
            if nxt is None:
                break
            self._wps.append(nxt)
            cur = nxt
        self._flu = [self._wp_flu(w) for w in self._wps]

    def update(self, ego_x: float, ego_y: float, ego_yaw: float, fallback_loc: Any) -> Dict[str, Any]:
        if not self._wps:
            self.reset(fallback_loc)
        if len(self._flu) < 3:
            return {
                "route_flu": [], "ahead_flu": [], "ahead_flu_xyz": [], "lat_dist_m": None,
                "cte_flu": None, "hdg_err_flu": None, "curv_flu": 0.0,
            }
        # Advance cursor monotonically along our assigned lane (local search window prevents jumping to loops/other lanes!)
        lo = max(0, self._idx - 2)
        hi = min(len(self._flu) - 1, self._idx + 18)
        best_i = self._idx
        best_d2 = float("inf")
        for i in range(lo, hi + 1):
            dx = self._flu[i][0] - ego_x
            dy = self._flu[i][1] - ego_y
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        # If ego was teleported/respawned far (> 15 m) from buffer, re-lock cleanly
        if best_d2 > 225.0:
            self.reset(fallback_loc)
            best_i = self._idx
        else:
            self._idx = best_i

        # Keep buffer stocked ahead & trim old history behind
        while len(self._wps) - self._idx < self.ahead_pts + 6:
            nxt = self._next_straightest(self._wps[-1], self.step_m)
            if nxt is None:
                break
            self._wps.append(nxt)
            self._flu.append(self._wp_flu(nxt))
        if self._idx > self.behind_pts + 12:
            drop = self._idx - self.behind_pts
            del self._wps[:drop]
            del self._flu[:drop]
            self._idx -= drop

        # Exact projection onto local lane segment around _idx for sub-centimeter CTE & heading
        i0 = max(0, min(self._idx, len(self._flu) - 2))
        ax, ay, ayaw, az = self._flu[i0]
        bx, by, byaw, bz = self._flu[i0 + 1]
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        t = _clamp(((ego_x - ax) * vx + (ego_y - ay) * vy) / l2, 0.0, 1.0) if l2 > 1e-6 else 0.0
        cx, cy, cz = ax + t * vx, ay + t * vy, az + t * (bz - az)
        lane_yaw = math.atan2(vy, vx) if l2 > 1e-6 else ayaw
        # Signed CTE in ego FLU (+left of ego means lane center is to ego's left)
        c_e, s_e = math.cos(ego_yaw), math.sin(ego_yaw)
        cte_flu = -s_e * (cx - ego_x) + c_e * (cy - ego_y)
        hdg_err_flu = XODR.wrap_pi(lane_yaw - ego_yaw)

        # Lookahead curvature (+left) over upcoming [4 m .. 24 m] along our assigned lane
        ia = min(len(self._flu) - 1, i0 + max(1, int(round(4.0 / self.step_m))))
        ib = min(len(self._flu) - 1, i0 + max(3, int(round(24.0 / self.step_m))))
        if ib > ia:
            ds_curv = max(2.0, (ib - ia) * self.step_m)
            dyaw_curv = XODR.wrap_pi(self._flu[ib][2] - self._flu[ia][2])
            curv_flu = _clamp(dyaw_curv / ds_curv, -0.08, 0.08)
        else:
            curv_flu = 0.0

        r_start = max(0, self._idx - self.behind_pts)
        r_end = min(len(self._flu), self._idx + self.ahead_pts)
        route_flu = [(p[0], p[1]) for p in self._flu[r_start:r_end]]
        ahead_flu = [(cx, cy)] + [(p[0], p[1]) for p in self._flu[self._idx + 1 : r_end]]
        ahead_flu_xyz = [(cx, cy, cz)] + [(p[0], p[1], p[3]) for p in self._flu[self._idx + 1 : r_end]]
        return {
            "route_flu": route_flu,
            "ahead_flu": ahead_flu,
            "ahead_flu_xyz": ahead_flu_xyz,
            "lat_dist_m": abs(cte_flu),
            "cte_flu": cte_flu,
            "hdg_err_flu": hdg_err_flu,
            "curv_flu": curv_flu,
        }


def compute_road_z_profile(
    ego_tf_carla: Any,
    ahead_flu_xyz: Sequence[Tuple[float, float, float]],
    *,
    max_x_m: float = 90.0,
    min_dx_m: float = 2.0,
) -> List[List[float]]:
    """Transform 3D world-FLU road centerline waypoints into Ego's true 3D body frame (pitch, roll, yaw, z)
    so front-camera corridor & lane-centerline projections hug 3D hills & overpass ramps pixel-for-pixel."""
    if not ahead_flu_xyz or ego_tf_carla is None:
        return []
    try:
        inv_m = ego_tf_carla.get_inverse_matrix()
    except Exception:  # noqa: BLE001
        return []
    r00, r01, r02, r03 = float(inv_m[0][0]), float(inv_m[0][1]), float(inv_m[0][2]), float(inv_m[0][3])
    r20, r21, r22, r23 = float(inv_m[2][0]), float(inv_m[2][1]), float(inv_m[2][2]), float(inv_m[2][3])
    out: List[List[float]] = []
    last_x = -1e9
    for xf, yf, zf in ahead_flu_xyz:
        xc, yc, zc = float(xf), -float(yf), float(zf)
        xb = r00 * xc + r01 * yc + r02 * zc + r03
        zb = r20 * xc + r21 * yc + r22 * zc + r23
        if xb < -1.0:
            continue
        if xb > max_x_m:
            if out and out[-1][0] < max_x_m:
                out.append([round(xb, 2), round(zb, 3)])
            break
        if xb >= last_x + min_dx_m or not out:
            out.append([round(xb, 2), round(zb, 3)])
            last_x = xb
    return out


def _find_lead_vehicle_dist_m(
    world: Any,
    ego_actor: Any,
    ego_pose_xyy: Tuple[float, float, float],
    ego_z: float,
    *,
    ahead_world_flu: Optional[Sequence[Tuple[float, float]]] = None,
    veh_positions_xyz: Optional[Sequence[Tuple[int, float, float, float]]] = None,
    max_range_m: float = 45.0,
    lane_half_w_m: float = 2.0,
    veh_len_m: float = 4.8,
) -> Optional[float]:
    """Return bumper-to-bumper arc-length distance (m) to the closest vehicle ahead in ego's
    (possibly curving) assigned lane, or None. Uses pre-fetched `veh_positions_xyz` when provided (0 RPCs)."""
    x0, y0, yaw0 = ego_pose_xyy
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    ego_id = getattr(ego_actor, "id", -1)
    best: Optional[float] = None
    if veh_positions_xyz is not None:
        pos_list = veh_positions_xyz
    else:
        try:
            pos_list = [
                (a.id, float(a.get_location().x), float(a.get_location().y), float(a.get_location().z))
                for a in world.get_actors().filter("vehicle.*")
            ]
        except Exception:  # noqa: BLE001
            return None

    # Precompute cumulative arc lengths along curving assigned lane up to max_range_m + veh_len_m
    lane_pts: List[Tuple[float, float, float]] = []
    if ahead_world_flu and len(ahead_world_flu) >= 2:
        s_acc = 0.0
        px_p, py_p = float(ahead_world_flu[0][0]), float(ahead_world_flu[0][1])
        lane_pts.append((px_p, py_p, 0.0))
        for pt in ahead_world_flu[1:]:
            qx, qy = float(pt[0]), float(pt[1])
            s_acc += math.hypot(qx - px_p, qy - py_p)
            lane_pts.append((qx, qy, s_acc))
            px_p, py_p = qx, qy
            if s_acc >= max_range_m + veh_len_m + 6.0:
                break

    for vid, lx_c, ly_c, lz_c in pos_list:
        if vid == ego_id:
            continue
        if abs(lz_c - float(ego_z)) > 3.0:
            continue
        vx_w, vy_w = lx_c, -ly_c
        dx = vx_w - x0
        dy = vy_w - y0
        if dx * dx + dy * dy > (max_range_m + veh_len_m + 8.0) ** 2:
            continue
        if len(lane_pts) >= 2:
            min_d2 = float("inf")
            best_s = -1.0
            for lx_w, ly_w, ls in lane_pts:
                dd2 = (vx_w - lx_w) ** 2 + (vy_w - ly_w) ** 2
                if dd2 < min_d2:
                    min_d2 = dd2
                    best_s = ls
            if 1.0 < best_s < max_range_m + veh_len_m and min_d2 <= lane_half_w_m * lane_half_w_m:
                gap = max(0.5, best_s - veh_len_m)
                if best is None or gap < best:
                    best = gap
        else:
            lx = c * dx - s * dy
            ly = s * dx + c * dy
            if 1.0 < lx < max_range_m + veh_len_m and abs(ly) <= lane_half_w_m:
                gap = max(0.5, lx - veh_len_m)
                if best is None or gap < best:
                    best = gap
    return best


def build_daylight_skylight_panorama(
    w: int = 64,
    h: int = 32,
    sun_azimuth_deg: float = 205.0,
    sun_altitude_deg: float = 45.0,
) -> List[float]:
    """Synthesize a flat `w * h * 3` float32 equirectangular HDR daylight panorama in CARLA linear RGB.

    CARLA panorama convention (`SkyLightMap.cpp` / `skymap.py`):
      - row `v = 0` is zenith (`+Z`, `el -> +pi/2`), row `v = h - 1` is nadir (`-Z`, `el -> -pi/2`)
      - col `u` is azimuth `phi = 2*pi * (u + 0.5) / w`, measured from `+X` toward `+Y` (CARLA yaw sense)
      - Upper hemisphere (`el >= 0`): crisp European daylight gradient zenith `(0.18, 0.44, 1.00)` ->
        horizon `(0.74, 0.84, 0.96)` plus subtle directional Mie sun glow around `(sun_azimuth_deg, sun_altitude_deg)`.
      - Lower hemisphere (`el < 0`): warm asphalt/earth bounce `(0.22, 0.20, 0.18)` fading gently to
        `(0.14, 0.13, 0.12)` at nadir so shaded undersides/overhangs get natural ground-bounce fill.
    """
    wi, hi = int(w), int(h)
    if wi < 2 or hi < 2:
        raise ValueError(f"panorama dimensions must be >= 2x2, got {wi}x{hi}")
    sun_az = math.radians(float(sun_azimuth_deg))
    sun_el = math.radians(float(sun_altitude_deg))
    sin_sun, cos_sun = math.sin(sun_el), math.cos(sun_el)
    two_pi = 2.0 * math.pi
    half_pi = 0.5 * math.pi

    cos_dphi = [math.cos(two_pi * (u + 0.5) / wi - sun_az) for u in range(wi)]
    out: List[float] = [0.0] * (wi * hi * 3)
    idx = 0
    for v in range(hi):
        el = half_pi - math.pi * (v + 0.5) / hi
        sin_el = math.sin(el)
        if el >= 0.0:
            cos_el = math.cos(el)
            t = (sin_el ** 0.65) if sin_el > 0.0 else 0.0
            base_r = 0.74 * (1.0 - t) + 0.18 * t
            base_g = 0.84 * (1.0 - t) + 0.44 * t
            base_b = 0.96 * (1.0 - t) + 1.00 * t
            s_term = sin_el * sin_sun
            c_term = cos_el * cos_sun
            for u in range(wi):
                cos_a = s_term + c_term * cos_dphi[u]
                if cos_a > 0.0:
                    if cos_a > 1.0:
                        cos_a = 1.0
                    c2 = cos_a * cos_a
                    c4 = c2 * c2
                    c8 = c4 * c4
                    c64 = (c8 * c8) ** 4
                    mie = 0.35 * c8 + 1.60 * c64
                    out[idx] = base_r + mie * 1.00
                    out[idx + 1] = base_g + mie * 0.96
                    out[idx + 2] = base_b + mie * 0.88
                else:
                    out[idx] = base_r
                    out[idx + 1] = base_g
                    out[idx + 2] = base_b
                idx += 3
        else:
            t_g = ((-sin_el) ** 0.75) if sin_el < 0.0 else 0.0
            gr = 0.22 * (1.0 - t_g) + 0.14 * t_g
            gg = 0.20 * (1.0 - t_g) + 0.13 * t_g
            gb = 0.18 * (1.0 - t_g) + 0.12 * t_g
            for _ in range(wi):
                out[idx] = gr
                out[idx + 1] = gg
                out[idx + 2] = gb
                idx += 3
    return out


def _apply_photoreal_skylight(
    w_obj: Any,
    logger: Any = None,
    intensity: float = 11000.0,
    face_size: int = 64,
    *,
    sun_azimuth_deg: float = 25.0,
    sun_altitude_deg: float = 45.0,
) -> bool:
    """Install a zero-GPU-cost static HDR SkyLight cubemap via `world.set_sky_light_map`.

    Under Forward Shading with `r.SkyLight.RealTimeReflectionCapture=0`, `BP_Carla_Sky` has
    `Cubemap=nullptr` (0 ambient diffuse + 0 specular IBL -> pitch-black shaded buildings/cars).
    `world.set_sky_light_map(width, height, pixels_f32_bytes, intensity, face_size)` populates
    `USkyLightComponent` once at startup (`SLS_SpecifiedCubemap`) for 0 ms/frame runtime cost.
    """
    if float(intensity) <= 0.0:
        return False
    if not hasattr(w_obj, "set_sky_light_map"):
        if logger is not None:
            logger.warn("CARLA world lacks set_sky_light_map(); skipping HDR SkyLight cubemap")
        return False
    pano_w, pano_h = 64, 32
    pano_floats = build_daylight_skylight_panorama(
        w=pano_w,
        h=pano_h,
        sun_azimuth_deg=sun_azimuth_deg,
        sun_altitude_deg=sun_altitude_deg,
    )
    # CARLA World.cpp::SetSkyLightMap requires a contiguous PyBUF_CONTIG_RO float32 RGB(A) buffer
    pano_bytes = array.array("f", pano_floats).tobytes()
    try:
        w_obj.set_sky_light_map(int(pano_w), int(pano_h), pano_bytes, float(intensity), int(face_size))
        if logger is not None:
            logger.info(
                f"Applied photoreal HDR SkyLight cubemap ({pano_w}x{pano_h} -> {int(face_size)}px/face, "
                f"intensity={float(intensity):.0f}, sun_bearing={float(sun_azimuth_deg):.0f}deg/{float(sun_altitude_deg):.0f}deg)"
            )
        return True
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warn(f"world.set_sky_light_map() failed ({exc}); continuing with default SkyLight")
        return False


def layers_to_unload(*, unload_foliage: bool = False, unload_clutter: bool = False) -> Tuple[str, ...]:
    """Return `carla.MapLayer` attribute names to unload for selective draw-call/shader culling.

    - `unload_foliage=True`: unloads `Foliage` + all 5 clutter layers (exact backward-compatible behavior).
    - `unload_clutter=True`: unloads ONLY clutter (`Particles`, `Decals`, `ParkedVehicles`, `StreetLights`,
      `Props`) while KEEPING `Foliage` (pine trees/hedges), `Buildings`, `Ground`, and `Walls` ON!
    """
    clutter = ("Particles", "Decals", "ParkedVehicles", "StreetLights", "Props")
    if unload_foliage:
        return ("Foliage",) + clutter
    if unload_clutter:
        return clutter
    return ()


def _f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]


def compute_aligned_sensor_tick(n_ticks: int, delta: float) -> float:
    """Compute a float32-aligned UE5 `sensor_tick` for exact `n_ticks` cadence without rapid phase drift.

    UE5 `TickTaskManager.cpp` fires an interval tick when `Cooldown < DeltaSeconds` (skipping when
    `Cooldown >= DeltaSeconds`), then preserves remainder (`NewCooldown = TickInterval - (DeltaSeconds - Cooldown)`).
    Using `- 1e-4` drifted by 1 full tick every ~1,000 ticks (flipping EVEN/ODD parity and causing 2-cam
    collisions); subtracting `1e-6` (formatted with `.6f`, verified in float32 to satisfy `Cooldown < DeltaSeconds`
    on tick `n_ticks`) stays phase-locked for 30,000–100,000+ ticks (30–80+ minutes)!
    """
    if int(n_ticks) <= 1:
        return 0.0
    n_i = int(n_ticks)
    dt_f32 = _f32(delta)
    target = float(n_i) * float(delta)
    for eps in (1e-6, 2e-6, 3e-6):
        cand = max(0.0, target - eps)
        cand_s = f"{cand:.6f}"
        iv = _f32(float(cand_s))
        cd = iv
        ok = True
        for _ in range(1, n_i):
            if cd >= dt_f32:
                cd = _f32(cd - dt_f32)
            else:
                ok = False
                break
        if ok and cd < dt_f32:
            return float(cand_s)
    return max(0.0, float(f"{max(0.0, target - 2e-6):.6f}"))


class _SkyDomeCompositor:
    """Zero-GPU-cost seamless 360-deg sunlit cumulus & cirrus sky dome compositor for Forward-Shading CARLA 1.0.

    Because Forward-Shading CARLA sets `r.VolumetricCloud=0` for 40 FPS real-time rendering on Blackhole `tt-raster`,
    UE5's `SkyAtmosphere` renders a smooth cloudless gradient. `_SkyDomeCompositor` synthesizes a seamless 360-deg
    equirectangular sunlit cloud dome once at startup (~20 ms) and warps it in exact 3D world-azimuth lock
    (`ego_yaw_flu + cam_yaw_flu`) into sky pixels connected to the top of each camera (~1 ms/cam on CPU),
    leaving buildings, bridges, lampposts, mountains, and vehicles razor-sharp and untouched.
    """

    def __init__(self, dome_w: int = 1024, dome_h: int = 256, max_el_deg: float = 48.0, seed: int = 7):
        import cv2  # noqa: PLC0415

        self.dome_w = int(dome_w)
        self.dome_h = int(dome_h)
        self.max_el_deg = float(max_el_deg)
        self._dome = self._build_dome(self.dome_w, self.dome_h, self.max_el_deg, seed, cv2)
        self._cam_cache: Dict[str, Tuple[int, Any, Any]] = {}
        self._morph_k = np.ones((3, 3), dtype=np.uint8)

    @staticmethod
    def _build_dome(w: int, h: int, max_el_deg: float, seed: int, cv2: Any) -> Any:
        rng = np.random.default_rng(seed)
        el_deg = np.linspace(max_el_deg, 0.0, h, dtype=np.float32)[:, None]
        el = np.radians(el_deg)
        az = np.linspace(0.0, 2.0 * math.pi, w, endpoint=False, dtype=np.float32)[None, :]

        # Crisp sunlit European daylight blue zenith -> soft misty horizon (BGR)
        t_sky = np.clip(el_deg / max_el_deg, 0.0, 1.0) ** 0.65
        hor_bgr = np.array([216.0, 204.0, 190.0], dtype=np.float32)
        zen_bgr = np.array([178.0, 114.0,  54.0], dtype=np.float32)
        sky = hor_bgr[None, None, :] * (1.0 - t_sky[:, :, None]) + zen_bgr[None, None, :] * t_sky[:, :, None]

        # Subtle directional Mie sun glow matched to CARLA afternoon sun (az=205 deg, el=24 deg)
        sun_az, sun_el = math.radians(205.0), math.radians(24.0)
        cos_a = np.clip(np.sin(el) * math.sin(sun_el) + np.cos(el) * math.cos(sun_el) * np.cos(az - sun_az), -1.0, 1.0)
        glow = (np.maximum(0.0, cos_a) ** 10) * 30.0 + (np.maximum(0.0, cos_a) ** 140) * 52.0
        sky = sky + glow[:, :, None] * np.array([0.82, 0.94, 1.0], dtype=np.float32)[None, None, :]

        def _periodic_fbm(octaves: Sequence[Tuple[int, int, float]]) -> Any:
            acc = np.zeros((h, w), dtype=np.float32)
            wsum = 0.0
            for kw, kh, wt in octaves:
                n0 = rng.uniform(0.0, 1.0, size=(kh, kw)).astype(np.float32)
                pad = np.concatenate([n0[:, -2:], n0, n0[:, :2]], axis=1)
                up = cv2.resize(pad, (w + int(round(4 * w / kw)), h), interpolation=cv2.INTER_CUBIC)
                off = int(round(2 * w / kw))
                acc += wt * up[:, off : off + w]
                wsum += wt
            return acc / max(1e-6, wsum)

        # Multi-octave sunlit cumulus deck + high wispy cirrus veil across dashcam elevation band [1..48 deg]
        c_big = _periodic_fbm([(10, 6, 0.46), (20, 12, 0.30), (40, 24, 0.16), (80, 48, 0.08)])
        c_det = _periodic_fbm([(32, 20, 0.50), (64, 40, 0.32), (128, 80, 0.18)])
        band = np.clip((el_deg - 0.8) / 4.5, 0.0, 1.0)
        dens = np.clip((0.72 * c_big + 0.28 * c_det - 0.44) / 0.28, 0.0, 1.0) ** 1.15 * band

        dy = np.gradient(dens, axis=0)
        dx = np.gradient(dens, axis=1)
        lit = np.clip(0.68 - 3.6 * dy + 0.8 * dx + 0.25 * (np.maximum(0.0, cos_a) ** 3), 0.22, 1.05)
        c_top = np.array([242.0, 240.0, 238.0], dtype=np.float32)
        c_bot = np.array([170.0, 162.0, 156.0], dtype=np.float32)
        cloud_col = c_bot[None, None, :] * (1.0 - lit[:, :, None]) + c_top[None, None, :] * lit[:, :, None]

        cir = _periodic_fbm([(14, 14, 0.55), (28, 28, 0.30), (56, 56, 0.15)])
        cir_d = np.clip((cir - 0.58) / 0.26, 0.0, 1.0) * band * 0.28
        sky = sky * (1.0 - cir_d[:, :, None]) + np.array([238.0, 236.0, 232.0], dtype=np.float32)[None, None, :] * cir_d[:, :, None]

        haze = np.clip(1.0 - el_deg / 6.0, 0.0, 1.0) * 0.42
        out = sky * (1.0 - dens[:, :, None] * 0.88) + cloud_col * (dens[:, :, None] * 0.88)
        out = out * (1.0 - haze[:, :, None]) + hor_bgr[None, None, :] * haze[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def register_camera(self, name: str, width: int, height: int, fov_deg: float, cam_yaw_c_deg: float = 0.0, cam_pitch_c_deg: float = 0.0) -> None:
        w, h = int(width), int(height)
        f = w / (2.0 * math.tan(math.radians(float(fov_deg)) * 0.5))
        cx, cy = w * 0.5, h * 0.5
        pitch_rad = math.radians(float(cam_pitch_c_deg))
        # Horizon row shifted by camera pitch (+pitch looks UP -> horizon moves down)
        h_hor = max(8, min(h, int(round(cy + f * math.tan(pitch_rad))) + 4))
        u = (np.arange(w, dtype=np.float32)[None, :] - cx) / f
        v = (cy - np.arange(h_hor, dtype=np.float32)[:, None]) / f
        cam_yaw_flu = -math.radians(float(cam_yaw_c_deg))
        az_ego = np.ascontiguousarray(
            np.broadcast_to(cam_yaw_flu + np.arctan2(-u, np.ones_like(u)), (h_hor, w)),
            dtype=np.float32,
        )
        el_deg = np.degrees(np.arctan2(v, np.sqrt(1.0 + u * u)) + pitch_rad)
        map_y = np.ascontiguousarray(
            (1.0 - np.clip(el_deg / self.max_el_deg, 0.0, 1.0)) * (self.dome_h - 1),
            dtype=np.float32,
        )
        self._cam_cache[name] = (h_hor, az_ego, map_y)

    def composite_bgr(self, cam_name: str, bgr: Any, ego_yaw_flu: float) -> Any:
        """Composite 360-deg world-locked clouds cleanly onto top-connected sky pixels of `bgr` (in-place copy)."""
        import cv2  # noqa: PLC0415

        entry = self._cam_cache.get(cam_name)
        if entry is None:
            return bgr
        h_hor, az_ego, map_y = entry
        if bgr.shape[0] < h_hor or bgr.shape[1] != az_ego.shape[1]:
            return bgr
        top = bgr[:h_hor]
        # Half-res connected-component blue-sky mask (~0.8 ms/cam, preserves buildings/gantries/poles cleanly!)
        sw, sh = max(16, top.shape[1] // 2), max(8, h_hor // 2)
        small = cv2.resize(top, (sw, sh), interpolation=cv2.INTER_AREA)
        b_ch = small[:, :, 0].astype(np.int16)
        g_ch = small[:, :, 1].astype(np.int16)
        r_ch = small[:, :, 2].astype(np.int16)
        is_blue = (b_ch >= r_ch + 6) & (b_ch >= g_ch + 1) & (b_ch >= 90)
        is_void = ((b_ch <= 4) & (g_ch <= 4) & (r_ch <= 4)) | ((b_ch >= 250) & (g_ch >= 250) & (r_ch >= 250))
        cand = (is_blue | is_void).astype(np.uint8)
        n_lbl, lbls = cv2.connectedComponents(cand, connectivity=4)
        if n_lbl <= 1:
            return bgr
        top_lbls = np.unique(lbls[:2, :])
        top_lbls = top_lbls[top_lbls > 0]
        if len(top_lbls) == 0:
            return bgr
        sky_u8 = np.isin(lbls, top_lbls).astype(np.uint8)
        sky_u8 = cv2.dilate(sky_u8, self._morph_k, iterations=1)
        sky_u8 = (sky_u8 & (((b_ch >= r_ch + 3) & (b_ch >= 85)) | is_void).astype(np.uint8))
        sky_m = cv2.resize(sky_u8.astype(np.float32), (top.shape[1], h_hor), interpolation=cv2.INTER_LINEAR)
        # Gentle 4-px fade right at exact horizon line for seamless haze transition
        if h_hor >= 6:
            fade = np.clip((h_hor - np.arange(h_hor, dtype=np.float32)) / 4.0, 0.0, 1.0)[:, None]
            sky_m *= fade

        inv_2pi = float(self.dome_w - 1) / (2.0 * math.pi)
        map_x = np.ascontiguousarray(((az_ego + float(ego_yaw_flu)) % (2.0 * math.pi)) * inv_2pi, dtype=np.float32)
        sky_patch = cv2.remap(self._dome, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        alpha = sky_m[:, :, None]
        out = bgr.copy()
        out[:h_hor] = np.clip(
            top.astype(np.float32) * (1.0 - alpha) + sky_patch.astype(np.float32) * alpha, 0, 255,
        ).astype(np.uint8)
        return out


def _carla_bgra_to_bgr(
    image: Any,
    *,
    sky_comp: Optional[_SkyDomeCompositor] = None,
    cam_name: str = "",
    ego_yaw_flu: float = 0.0,
) -> Any:
    """Convert raw CARLA BGRA `carla.Image` buffer -> BGR ndarray (with optional 360-deg sky dome)."""
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    bgr = arr[:, :, :3]
    if sky_comp is not None and cam_name:
        bgr = sky_comp.composite_bgr(cam_name, bgr, ego_yaw_flu)
    return bgr


def _encode_bgr_hd_and_infer(
    bgr: Any,
    *,
    disp_quality: int = 92,
    infer_wh: Optional[Tuple[int, int]] = None,
    infer_quality: int = 85,
) -> Tuple[bytes, Optional[bytes]]:
    """Encode full-resolution HD display JPEG and (when `infer_wh` is smaller) a downscaled `INTER_AREA`
    network-inference JPEG from one in-memory BGR buffer (zero redundant decode/sky-compositing)."""
    import cv2  # noqa: PLC0415

    ok, enc_disp = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(disp_quality)])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed on HD display image")
    disp_bytes = enc_disp.tobytes()

    if infer_wh is None:
        return disp_bytes, None
    inf_w, inf_h = int(infer_wh[0]), int(infer_wh[1])
    h0, w0 = int(bgr.shape[0]), int(bgr.shape[1])
    if inf_w <= 0 or inf_h <= 0 or (inf_w == w0 and inf_h == h0):
        return disp_bytes, None
    interp = cv2.INTER_AREA if (inf_w < w0 or inf_h < h0) else cv2.INTER_CUBIC
    small = cv2.resize(bgr, (inf_w, inf_h), interpolation=interp)
    ok_i, enc_inf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(infer_quality)])
    if not ok_i:
        raise RuntimeError("cv2.imencode(.jpg) failed on downscaled inference image")
    return disp_bytes, enc_inf.tobytes()


def _carla_bgra_to_jpeg(
    image: Any,
    quality: int = 92,
    *,
    sky_comp: Optional[_SkyDomeCompositor] = None,
    cam_name: str = "",
    ego_yaw_flu: float = 0.0,
) -> bytes:
    """Encode CARLA raw BGRA `carla.Image` buffer -> JPEG bytes via OpenCV (with optional 360-deg sky dome)."""
    bgr = _carla_bgra_to_bgr(image, sky_comp=sky_comp, cam_name=cam_name, ego_yaw_flu=ego_yaw_flu)
    disp_bytes, _ = _encode_bgr_hd_and_infer(bgr, disp_quality=quality)
    return disp_bytes


def _carla_bgra_center_crop_2to1_jpeg(
    image: Any,
    quality: int = 92,
    *,
    sky_comp: Optional[_SkyDomeCompositor] = None,
    cam_name: str = "",
    ego_yaw_flu: float = 0.0,
) -> bytes:
    """Center-crop a square CARLA image to undistorted 2:1 JPEG for HUD display (no-op if already widescreen >= 1.75:1)."""
    bgr_full = _carla_bgra_to_bgr(image, sky_comp=sky_comp, cam_name=cam_name, ego_yaw_flu=ego_yaw_flu)
    h, w = image.height, image.width
    if w >= int(round(1.75 * h)):
        bgr = bgr_full
    else:
        crop_h = max(2, min(h, w // 2))
        y0 = (h - crop_h) // 2
        bgr = bgr_full[y0 : y0 + crop_h, :, :]
    disp_bytes, _ = _encode_bgr_hd_and_infer(bgr, disp_quality=quality)
    return disp_bytes


def _run_carla_ros(args: argparse.Namespace) -> int:  # pragma: no cover - requires CARLA 1.0 + ROS 2 Humble
    import carla  # noqa: PLC0415
    import rclpy  # noqa: PLC0415
    from autoware_planning_msgs.msg import Trajectory  # noqa: PLC0415
    from geometry_msgs.msg import Pose, PoseStamped, TransformStamped  # noqa: PLC0415
    from nav_msgs.msg import Path as PathMsg  # noqa: PLC0415
    from rclpy.executors import MultiThreadedExecutor  # noqa: PLC0415
    from rclpy.node import Node  # noqa: PLC0415
    from rclpy.qos import HistoryPolicy, DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: PLC0415
    from sensor_msgs.msg import CompressedImage  # noqa: PLC0415
    from std_msgs.msg import ColorRGBA, Header, String  # noqa: PLC0415
    from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster  # noqa: PLC0415
    from visualization_msgs.msg import Marker, MarkerArray  # noqa: PLC0415

    def _hdr(stamp, frame_id: str) -> Header:
        h = Header()
        h.stamp = stamp
        h.frame_id = frame_id
        return h

    def _pose(x: float, y: float, z: float, yaw: float) -> Pose:
        p = Pose()
        p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
        qx, qy, qz, qw = RL.yaw_quat(yaw)
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
        return p

    def _col(r: float, g: float, b: float, a: float = 1.0) -> ColorRGBA:
        c = ColorRGBA()
        c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
        return c

    qos_rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)
    qos_ui = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT,
                        durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)

    is_dual_ego = (args.driver == "dual-ego")
    auto_toggle = (args.driver == "auto-toggle")
    active_driver = "visionpilot" if (auto_toggle or is_dual_ego) else args.driver
    toggle_sec = max(5.0, float(getattr(args, "toggle_sec", 30.0)))

    controller = ClosedLoopController(
        driver=active_driver,
        target_speed_mps=args.target_speed,
        dt_s=args.delta,
        max_offroad_m=args.max_offroad_m,
        stale_timeout_s=8.0,
    )
    controller_ae = (
        ClosedLoopController(
            driver="autoe2e",
            target_speed_mps=args.target_speed,
            dt_s=args.delta,
            max_offroad_m=args.max_offroad_m,
            corridor_clamp_m=1.6,
            stale_timeout_s=8.0,
        )
        if is_dual_ego
        else controller
    )

    rclpy.init(args=sys.argv)

    class CarlaBridgeNode(Node):
        def __init__(self):
            super().__init__("carla_closed_loop_player")
            self.tf_br = TransformBroadcaster(self)
            self.tf_static_br = StaticTransformBroadcaster(self)
            self.pub_ego = self.create_publisher(MarkerArray, "/ces/ego_marker", qos_rel)
            self.pub_logged = self.create_publisher(PathMsg, "/ces/logged_path", qos_rel)
            self.pub_vp_img = self.create_publisher(CompressedImage, "/ces/vp/input/front/compressed", qos_rel)
            self.pub_vp_meta = self.create_publisher(String, "/ces/vp/input/frame_meta", qos_rel)
            self.pub_ae_step = self.create_publisher(String, "/ces/ae/input/step", qos_rel)
            self.create_subscription(String, "/ces/ui/vp_stats", self._on_vp_stats, qos_ui)
            self.create_subscription(String, "/ces/ui/ae_stats", self._on_ae_stats, qos_ui)
            self.create_subscription(Trajectory, "/ces/ae/trajectory", self._on_ae_traj, qos_rel)
            self.latest_ego_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            self.latest_ae_ego_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            self.latest_cipo_dist: Optional[float] = None

        def _on_vp_stats(self, msg: String) -> None:
            try:
                d = json.loads(msg.data)
            except Exception:  # noqa: BLE001
                return
            self.latest_cipo_dist = d.get("cipo_dist_m")
            controller.update_vp_stats(d)

        def _on_ae_stats(self, msg: String) -> None:
            try:
                d = json.loads(msg.data)
            except Exception:  # noqa: BLE001
                return
            controller_ae.update_ae_stats(d)

        def _on_ae_traj(self, msg: Trajectory) -> None:
            if not msg.points:
                return
            ae_pose = self.latest_ae_ego_pose if is_dual_ego else self.latest_ego_pose
            x0, y0, yaw0 = ae_pose
            c, s = math.cos(-yaw0), math.sin(-yaw0)
            rows: List[List[float]] = []
            for pt in msg.points:
                dx = float(pt.pose.position.x) - x0
                dy = float(pt.pose.position.y) - y0
                lx = c * dx - s * dy
                ly = s * dx + c * dy
                qz, qw = float(pt.pose.orientation.z), float(pt.pose.orientation.w)
                wyaw = 2.0 * math.atan2(qz, qw)
                rows.append([
                    lx, ly, XODR.wrap_pi(wyaw - yaw0),
                    float(pt.longitudinal_velocity_mps),
                    float(pt.acceleration_mps2),
                    0.0,
                ])
            controller_ae.update_ae_trajectory(rows, pose_xyy=ae_pose)

        def publish_static(self, vp_T_bc: Sequence[Sequence[float]]) -> None:
            stamp = self.get_clock().now().to_msg()
            R = [[vp_T_bc[r][c] for c in range(3)] for r in range(3)]
            qx, qy, qz, qw = RL.mat_to_quat(R)
            t1 = TransformStamped()
            t1.header = _hdr(stamp, "base_link")
            t1.child_frame_id = "camera_front_vp"
            t1.transform.translation.x = float(vp_T_bc[0][3])
            t1.transform.translation.y = float(vp_T_bc[1][3])
            t1.transform.translation.z = float(vp_T_bc[2][3])
            t1.transform.rotation.x, t1.transform.rotation.y = qx, qy
            t1.transform.rotation.z, t1.transform.rotation.w = qz, qw

            t2 = TransformStamped()
            t2.header = _hdr(stamp, "base_link")
            t2.child_frame_id = "ego_autoe2e"
            t2.transform.translation.z = RL.AE_EGO_HEIGHT_M
            t2.transform.rotation.w = 1.0
            self.tf_static_br.sendTransform([t1, t2])

        def publish_ego_mesh(self) -> None:
            stamp = self.get_clock().now().to_msg()
            eg = MarkerArray()
            car = Marker(header=_hdr(stamp, "base_link"), ns="ego", id=0,
                         type=Marker.MESH_RESOURCE, action=Marker.ADD)
            car.pose = _pose(RN.EGO_LEXUS_X_OFFSET, 0.0, 0.0, 0.0)
            qx, qy, qz, qw = RL.mat_to_quat(RL.matmul3(
                RL.quat_to_mat(0.0, 0.0, 1.0, 0.0),
                RL.quat_to_mat(math.sin(math.pi / 4.0), 0.0, 0.0, math.cos(math.pi / 4.0)),
            ))
            car.pose.orientation.x, car.pose.orientation.y = qx, qy
            car.pose.orientation.z, car.pose.orientation.w = qz, qw
            car.scale.x = car.scale.y = car.scale.z = 1.0
            car.mesh_resource = args.ego_mesh
            car.mesh_use_embedded_materials = True
            car.color = _col(0.0, 0.0, 0.0, 0.0)
            car.frame_locked = True
            eg.markers.append(car)
            self.pub_ego.publish(eg)

        def publish_tf_and_route(self, x: float, y: float, yaw: float, logged_xy: Sequence[Tuple[float, float]]) -> Any:
            stamp = self.get_clock().now().to_msg()
            t = TransformStamped()
            t.header = _hdr(stamp, "map")
            t.child_frame_id = "base_link"
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), 0.0
            qx, qy, qz, qw = RL.yaw_quat(yaw)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = qx, qy, qz, qw
            self.tf_br.sendTransform(t)

            pm = PathMsg(header=_hdr(stamp, "base_link"))
            pts_gt = [(0.0, 0.0)] + [(float(px), float(py)) for px, py in logged_xy]
            hs_gt = RL.heading_along(pts_gt)
            for (gx, gy), gh in zip(pts_gt, hs_gt):
                pm.poses.append(PoseStamped(header=_hdr(stamp, "base_link"), pose=_pose(gx, gy, 0.05, gh)))
            self.pub_logged.publish(pm)
            return stamp

    node = CarlaBridgeNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    stop_evt = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop_evt.set())
    signal.signal(signal.SIGINT, lambda *_: stop_evt.set())
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    ram_dir = Path(args.ram_dir)
    ram_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(Path(args.log_dir) / "carla_closed_loop.jsonl", "a", buffering=1) if args.log_dir else None

    vp_spec, ae_rig = camera_specs_for_preset(getattr(args, "cam_preset", "full"))
    vp_calib = build_vp_camera_calibration(vp_spec)
    vp_infer_calib = build_vp_infer_calibration(
        vp_calib, max_width=int(getattr(args, "vp_infer_width", VP_INFER_DEFAULT_MAX_W)),
    )
    # Apply physical KITScenes roof sensor-rig yaw offset (-0.85 deg) so AutoE2E's trained straight-ahead
    # frame aligns to 0.00 deg in CARLA world/base_link (eliminates constant leftward drift!)
    ae_rig_yaw_off = KITSCENES_RIG_YAW_OFFSET_RAD
    ae_calib_disp = build_carla_autoe2e_calibration(ae_rig, rig_yaw_offset_rad=ae_rig_yaw_off)
    ae_infer_rig, ae_calib_infer = build_autoe2e_infer_calibration(
        ae_rig,
        max_width=int(getattr(args, "ae_infer_width", AE_INFER_DEFAULT_MAX_W)),
        rig_yaw_offset_rad=ae_rig_yaw_off,
    )
    node.get_logger().info(
        f"Decoupled HD Viz / Scaled Net pipeline (preset={getattr(args, 'cam_preset', 'full')}): "
        f"VP disp={vp_calib['width']}x{vp_calib['height']} -> infer={vp_infer_calib['width']}x{vp_infer_calib['height']}; "
        f"AE front disp={ae_rig['front']['width']}x{ae_rig['front']['height']} -> "
        f"infer={ae_infer_rig['front']['width']}x{ae_infer_rig['front']['height']}, "
        f"AE surround disp={ae_rig['front_left']['width']}x{ae_rig['front_left']['height']} -> "
        f"infer={ae_infer_rig['front_left']['width']}x{ae_infer_rig['front_left']['height']}"
    )
    node.publish_static(vp_calib["T_base_cam"])
    node.publish_ego_mesh()

    spawned_actors: List[Any] = []
    spawned_actors_ae: List[Any] = []
    orig_settings = None
    orig_settings_ae = None
    world = None
    world_ae = None
    tm = None
    tm_ae = None
    tick_pool: Optional[ThreadPoolExecutor] = None
    pub_pool: Optional[ThreadPoolExecutor] = None
    pub_fut: Any = None
    pipe_f_vp: Any = None
    pipe_f_ae: Any = None
    is_dual_server = is_dual_ego and int(getattr(args, "ae_carla_port", 0)) > 0
    ae_tm_port = int(getattr(args, "ae_tm_port", 0)) or (int(args.tm_port) + 10)

    try:
        node.get_logger().info(
            f"Connecting to CARLA 1.0 at {args.carla_host}:{args.carla_port}"
            + (f" + AE server :{args.ae_carla_port}" if is_dual_server else "")
            + f" (map={args.map}, driver={args.driver})"
        )
        client = carla.Client(args.carla_host, int(args.carla_port))
        client.set_timeout(float(args.carla_timeout))
        world = client.get_world()
        cur_map_name = world.get_map().name
        if not args.no_reload and args.map.lower() not in cur_map_name.lower():
            node.get_logger().info(f"Loading CARLA map {args.map} (was {cur_map_name})")
            world = client.load_world(args.map)
        carla_map = world.get_map()
        scene_name = args.map

        def _configure_world_only(w_obj: Any) -> Any:
            orig_s = w_obj.get_settings()
            st = w_obj.get_settings()
            st.synchronous_mode = True
            st.fixed_delta_seconds = float(args.delta)
            st.substepping = bool(getattr(args, "substepping", False))
            w_obj.apply_settings(st)
            w_obj.set_weather(carla.WeatherParameters(
                cloudiness=30.0,
                precipitation=0.0,
                precipitation_deposits=0.0,
                wind_intensity=10.0,
                sun_azimuth_angle=205.0,
                sun_altitude_angle=45.0,
                fog_density=0.0,
                fog_distance=200.0,
                wetness=0.0,
                scattering_intensity=0.9,
            ))
            # Zero-cost photorealistic HDR SkyLight cubemap (CARLA sun bearing = sun_azimuth_angle + 180 deg)
            _apply_photoreal_skylight(
                w_obj,
                node.get_logger(),
                intensity=float(getattr(args, "skylight_intensity", 11000.0)),
                face_size=64,
                sun_azimuth_deg=(205.0 + 180.0) % 360.0,
                sun_altitude_deg=45.0,
            )
            unload_names = layers_to_unload(
                unload_foliage=bool(getattr(args, "unload_foliage", False)),
                unload_clutter=bool(getattr(args, "unload_clutter", False)),
            )
            if unload_names:
                for lname in unload_names:
                    layer = getattr(carla.MapLayer, lname, None)
                    if layer is None:
                        continue
                    try:
                        w_obj.unload_map_layer(layer)
                    except Exception:  # noqa: BLE001
                        pass
                w_obj.tick()
            return orig_s

        tm_sync_mode = (not is_dual_server) or bool(getattr(args, "sync_tm", False))

        def _init_tm(t_client: Any, t_port: int) -> Any:
            tm_obj = t_client.get_trafficmanager(t_port)
            # In Dual-CARLA mode, async TM + hybrid physics breaks CARLA C++'s static global
            # `TrafficManager::_mutex` cross-server lockstep barrier (eliminates 4x blocking ApplyBatchSync!).
            tm_obj.set_synchronous_mode(tm_sync_mode)
            if not tm_sync_mode:
                try:
                    tm_obj.set_hybrid_physics_mode(True)
                    if hasattr(tm_obj, "set_hybrid_physics_radius"):
                        tm_obj.set_hybrid_physics_radius(70.0)
                except Exception:  # noqa: BLE001
                    pass
            tm_obj.set_global_distance_to_leading_vehicle(4.5)
            return tm_obj

        # Build OpenDRIVE rasterizer
        xodr_path = Path(args.xodr) if args.xodr else None
        if xodr_path is None:
            exp_root = Path(os.environ.get("EXPERIMENTS_DIR", str(Path.home() / "experiments")))
            for cand in (
                Path(f"/ces_carla_maps/{args.map}.xodr"),
                exp_root / f"carla-1.0-src/carla/Build/Package/Carla-1.0-Linux-Shipping/CarlaUnreal/Content/Carla/Maps/OpenDrive/{args.map}.xodr",
                exp_root / f"carla-1.0/server/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive/{args.map}.xodr",
            ):
                if cand.is_file():
                    xodr_path = cand
                    break
        if xodr_path is not None and xodr_path.is_file():
            node.get_logger().info(f"Loading OpenDRIVE map from {xodr_path}")
            rasterizer = XODR.OpenDriveRasterizer.from_xodr(xodr_path)
        else:
            node.get_logger().info("Loading OpenDRIVE map from live carla.Map.to_opendrive()")
            rasterizer = XODR.OpenDriveRasterizer.from_carla_map(carla_map)
        node.get_logger().info(f"OpenDRIVE rasterizer ready: {rasterizer.stats}")

        # Load & configure BOTH CARLA worlds FIRST before initializing any TrafficManager!
        # (CARLA's static TrafficManager::_tm_map resets ALL TMs on any client's load_world(),
        #  so calling load_world() on server #2 after tm #1 exists causes a 30s reset stall.)
        orig_settings = _configure_world_only(world)

        if is_dual_server:
            client_ae = carla.Client(args.carla_host, int(args.ae_carla_port))
            client_ae.set_timeout(float(args.carla_timeout))
            world_ae = client_ae.get_world()
            ae_map_name = world_ae.get_map().name
            if not args.no_reload and args.map.lower() not in ae_map_name.lower():
                node.get_logger().info(f"Loading CARLA map {args.map} on AE server :{args.ae_carla_port} (was {ae_map_name})")
                world_ae = client_ae.load_world(args.map)
            carla_map_ae = world_ae.get_map()
            orig_settings_ae = _configure_world_only(world_ae)
            bp_lib_ae = world_ae.get_blueprint_library()
            tm = _init_tm(client, int(args.tm_port))
            tm_ae = _init_tm(client_ae, ae_tm_port)
        else:
            tm = _init_tm(client, int(args.tm_port))
            world_ae = world
            carla_map_ae = carla_map
            tm_ae = tm
            bp_lib_ae = None

        # Rank multi-lane highway spawn points preferring downtown building-lined stretches & smooth sweeping curves
        all_spawns = carla_map.get_spawn_points()
        bldg_xy: List[Tuple[float, float]] = []
        try:
            for bb in world.get_level_bbs(carla.CityObjectLabel.Buildings):
                bldg_xy.append((float(bb.location.x), float(bb.location.y)))
        except Exception:  # noqa: BLE001
            bldg_xy = []
        hw_spawns = _select_highway_spawns(carla_map, all_spawns, building_xy=bldg_xy)
        if not hw_spawns:
            raise RuntimeError("No spawn points returned by CARLA map")
        spawn_cursor = int(args.spawn_index) % len(hw_spawns) if args.spawn_index >= 0 else 0

        bp_lib = world.get_blueprint_library()
        if bp_lib_ae is None:
            bp_lib_ae = bp_lib
        ego_bp = None
        ego_cands = FAST_UE4_EGO_IDS + ("vehicle.lincoln.mkz", "vehicle.lincoln.mkz_2020", "vehicle.tesla.model3")
        for cand_bp in ego_cands:
            matches = bp_lib.filter(cand_bp)
            if matches:
                ego_bp = matches[0]
                break
        if ego_bp is None:
            ego_bp = bp_lib.filter("vehicle.*")[0]
        if ego_bp.has_attribute("role_name"):
            ego_bp.set_attribute("role_name", "hero")
        if ego_bp.has_attribute("color"):
            ego_bp.set_attribute("color", "28,82,175")

        ego = None
        for attempt in range(len(hw_spawns)):
            sp = hw_spawns[(spawn_cursor + attempt) % len(hw_spawns)]
            ego = world.try_spawn_actor(ego_bp, sp)
            if ego is not None:
                spawn_cursor = (spawn_cursor + attempt) % len(hw_spawns)
                break
        if ego is None:
            raise RuntimeError("Failed to spawn ego vehicle at any highway spawn point")
        spawned_actors.append(ego)

        def _calibrate_physics(ctrl: ClosedLoopController, veh: Any, tag: str) -> None:
            try:
                pc = veh.get_physics_control()
                steerable = [float(w.max_steer_angle) for w in pc.wheels if float(w.max_steer_angle) > 1.0]
                max_steer_rad = math.radians(max(steerable)) if steerable else 1.2217
                wb_m = 2.85
                if len(pc.wheels) >= 4:
                    d_w = math.hypot(
                        float(pc.wheels[0].location.x) - float(pc.wheels[2].location.x),
                        float(pc.wheels[0].location.y) - float(pc.wheels[2].location.y),
                    )
                    if 1.8 <= d_w <= 4.5:
                        wb_m = d_w
                    elif 180.0 <= d_w <= 450.0:
                        wb_m = d_w / 100.0
                scurve = [(float(p.x), float(p.y)) for p in pc.steering_curve] if pc.steering_curve else [(0.0, 1.0)]
                ctrl.set_vehicle_physics(wheelbase_m=wb_m, max_steer_rad=max_steer_rad, steering_curve=scurve)
                node.get_logger().info(
                    f"Calibrated {tag} physics: wheelbase={wb_m:.2f}m max_steer={math.degrees(max_steer_rad):.1f}deg curve={len(scurve)}pts"
                )
            except Exception as exc:  # noqa: BLE001
                node.get_logger().warn(f"Could not read {tag} VehiclePhysicsControl ({exc}); using defaults")

        def _adjacent_lane_transform(ref_tf: Any, forward_m: float = 6.0) -> Any:
            wp_r = carla_map.get_waypoint(ref_tf.location, project_to_road=True)
            if wp_r is not None:
                nx = wp_r.next(max(1.0, forward_m))
                w = nx[0] if nx else wp_r
                for adj in (w.get_left_lane(), w.get_right_lane()):
                    if adj is not None and adj.lane_type == w.lane_type and adj.lane_id * w.lane_id > 0:
                        return carla.Transform(
                            carla.Location(x=adj.transform.location.x, y=adj.transform.location.y, z=adj.transform.location.z + 0.4),
                            adj.transform.rotation,
                        )
            return hw_spawns[(spawn_cursor + 1) % len(hw_spawns)]

        _calibrate_physics(controller, ego, "Ego#1(VP)")

        if args.driver == "autopilot":
            ego.set_autopilot(True, int(args.tm_port))
        init_roll_mps = min(12.0, 0.85 * float(args.target_speed)) if args.driver in ("autoe2e", "dual-ego") else 0.0
        if init_roll_mps > 0.0:
            fwd = hw_spawns[spawn_cursor].get_forward_vector()
            ego.set_target_velocity(carla.Vector3D(fwd.x * init_roll_mps, fwd.y * init_roll_mps, 0.0))
        node.get_logger().info(f"Spawned Ego#1 {ego.type_id} at highway spawn #{spawn_cursor} (v0={init_roll_mps:.1f} m/s)")

        # Dual-Ego Mode: spawn Ego #2 (AutoE2E Reactive v1.0) on world_ae (dedicated Chip 3 server when dual-server, or beside Ego #1)!
        ego_ae = ego
        ae_init_roll_mps = min(12.0, 0.85 * float(args.target_speed)) if is_dual_ego else init_roll_mps
        if is_dual_ego:
            ae_bp = None
            for cand_bp in ("vehicle.ue4.audi.tt", "vehicle.ue4.ford.mustang", "vehicle.ue4.chevrolet.impala", "vehicle.ue4.mercedes.ccc"):
                m = bp_lib_ae.filter(cand_bp)
                if m:
                    ae_bp = m[0]
                    break
            if ae_bp is None:
                ae_bp = bp_lib_ae.filter("vehicle.*")[0]
            if ae_bp.has_attribute("role_name"):
                # Must be "hero" so CARLA TrafficManager ALSM tracks Ego #2 in hybrid physics mode!
                ae_bp.set_attribute("role_name", "hero")
            if ae_bp.has_attribute("color"):
                ae_bp.set_attribute("color", "240,245,255")
            ae_sp0 = _adjacent_lane_transform(hw_spawns[spawn_cursor], forward_m=6.0)
            ego_ae = world_ae.try_spawn_actor(ae_bp, ae_sp0)
            if ego_ae is None:
                for off_i in range(1, len(hw_spawns)):
                    ego_ae = world_ae.try_spawn_actor(ae_bp, hw_spawns[(spawn_cursor + off_i) % len(hw_spawns)])
                    if ego_ae is not None:
                        ae_sp0 = hw_spawns[(spawn_cursor + off_i) % len(hw_spawns)]
                        break
            if ego_ae is None:
                raise RuntimeError("Failed to spawn Dual-Ego #2 (AutoE2E) vehicle")
            (spawned_actors_ae if is_dual_server else spawned_actors).append(ego_ae)
            _calibrate_physics(controller_ae, ego_ae, "Ego#2(AE)")
            fwd_ae = ae_sp0.get_forward_vector()
            ego_ae.set_target_velocity(carla.Vector3D(fwd_ae.x * ae_init_roll_mps, fwd_ae.y * ae_init_roll_mps, 0.0))
            node.get_logger().info(
                f"Spawned Dual-Ego #2 {ego_ae.type_id} {'on dedicated Chip 3 CARLA server' if is_dual_server else 'alongside Ego#1'} (v0={ae_init_roll_mps:.1f} m/s)"
            )

        # Spawn dense bidirectional AI traffic on primary world (and independently on world_ae in Dual-CARLA mode!)
        def _build_npc_bps(blib: Any) -> List[Any]:
            out_bps = []
            for cand_id in FAST_UE4_NPC_IDS:
                m = blib.filter(cand_id)
                if m:
                    out_bps.append(m[0])
            if not out_bps:
                out_bps = [b for b in blib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
            return out_bps

        def _same_dir_lanes(base_wp: Any) -> List[Any]:
            lanes = [base_wp]
            cur_l = base_wp
            for _ in range(3):
                nl = cur_l.get_left_lane()
                if nl is None or nl.lane_type != base_wp.lane_type or nl.lane_id * base_wp.lane_id <= 0:
                    break
                lanes.insert(0, nl)
                cur_l = nl
            cur_r = base_wp
            for _ in range(3):
                nr = cur_r.get_right_lane()
                if nr is None or nr.lane_type != base_wp.lane_type or nr.lane_id * base_wp.lane_id <= 0:
                    break
                lanes.append(nr)
                cur_r = nr
            return lanes

        def _spawn_world_traffic(
            w_obj: Any, cmap_obj: Any, tm_obj: Any, t_port: int, blib: Any,
            anchor_loc: Any, target_n: int, out_spawned: List[Any],
        ) -> List[Any]:
            nbps = _build_npc_bps(blib)
            actors: List[Any] = []
            cnt = 0

            def _try_one(tf_npc: Any, init_v: float = 11.5) -> bool:
                nonlocal cnt
                if cnt >= target_n:
                    return False
                bp_n = nbps[cnt % len(nbps)]
                if bp_n.has_attribute("role_name"):
                    bp_n.set_attribute("role_name", "autopilot")
                if bp_n.has_attribute("color"):
                    bp_n.set_attribute("color", VIVID_NPC_COLORS[cnt % len(VIVID_NPC_COLORS)])
                npc = w_obj.try_spawn_actor(bp_n, tf_npc)
                if npc is None:
                    return False
                npc.set_autopilot(True, t_port)
                try:
                    tm_obj.auto_lane_change(npc, False)
                    tm_obj.ignore_lights_percentage(npc, 100.0)
                    # Explicit calm highway speed (40-52 km/h) independent of 90 km/h map speed signs!
                    des_kmh = float(40 + (cnt % 5) * 3)
                    if hasattr(tm_obj, "set_desired_speed"):
                        tm_obj.set_desired_speed(npc, des_kmh)
                    else:
                        tm_obj.vehicle_percentage_speed_difference(npc, float(35 + (cnt % 5) * 4))
                except Exception:  # noqa: BLE001
                    pass
                fwd_n = tf_npc.get_forward_vector()
                npc.set_target_velocity(carla.Vector3D(fwd_n.x * init_v, fwd_n.y * init_v, 0.0))
                out_spawned.append(npc)
                actors.append(npc)
                cnt += 1
                return True

            wp0_l = cmap_obj.get_waypoint(anchor_loc, project_to_road=True)
            if wp0_l is not None and target_n > 0:
                fwd_quota = max(1, int(round(target_n * 0.60)))
                cur_w, traced_m, step_i = wp0_l, 0.0, 0
                while cnt < fwd_quota and traced_m < 960.0:
                    next_d = 22.0 + step_i * 15.0
                    while traced_m < next_d:
                        nx = cur_w.next(3.0)
                        if not nx:
                            break
                        cy = math.radians(cur_w.transform.rotation.yaw)
                        cur_w = min(nx, key=lambda u: abs(XODR.wrap_pi(math.radians(u.transform.rotation.yaw) - cy)))
                        traced_m += 3.0
                    if traced_m < next_d - 2.0:
                        break
                    lanes = _same_dir_lanes(cur_w)
                    n_lanes = len(lanes)
                    lane_idxs = [step_i % n_lanes]
                    if n_lanes >= 3 and (step_i % 2 == 0):
                        lane_idxs.append((step_i + 2) % n_lanes)
                    for li in lane_idxs:
                        if cnt >= fwd_quota:
                            break
                        w = lanes[li]
                        _try_one(carla.Transform(
                            carla.Location(x=w.transform.location.x, y=w.transform.location.y, z=w.transform.location.z + 0.4),
                            w.transform.rotation,
                        ), init_v=10.5 + ((step_i + li) % 4) * 1.0)
                    step_i += 1

                rear_quota = min(target_n, cnt + max(2, int(round(target_n * 0.15))))
                cur_b, traced_b, b_i = wp0_l, 0.0, 0
                while cnt < rear_quota and traced_b < 200.0:
                    next_b = 24.0 + b_i * 18.0
                    while traced_b < next_b:
                        pvs = cur_b.previous(3.0)
                        if not pvs:
                            break
                        cy = math.radians(cur_b.transform.rotation.yaw)
                        cur_b = min(pvs, key=lambda u: abs(XODR.wrap_pi(math.radians(u.transform.rotation.yaw) - cy)))
                        traced_b += 3.0
                    if traced_b < next_b - 2.0:
                        break
                    lanes_b = _same_dir_lanes(cur_b)
                    w = lanes_b[b_i % len(lanes_b)]
                    _try_one(carla.Transform(
                        carla.Location(x=w.transform.location.x, y=w.transform.location.y, z=w.transform.location.z + 0.4),
                        w.transform.rotation,
                    ), init_v=11.0 + (b_i % 3) * 0.8)
                    b_i += 1

                cur_o, traced_o, o_i = wp0_l, 0.0, 0
                while cnt < target_n and traced_o < 920.0:
                    next_o = 28.0 + o_i * 22.0
                    while traced_o < next_o:
                        nx = cur_o.next(4.0)
                        if not nx:
                            break
                        cy = math.radians(cur_o.transform.rotation.yaw)
                        cur_o = min(nx, key=lambda u: abs(XODR.wrap_pi(math.radians(u.transform.rotation.yaw) - cy)))
                        traced_o += 4.0
                    if traced_o < next_o - 2.0:
                        break
                    yaw_r = math.radians(cur_o.transform.rotation.yaw)
                    lx_c, ly_c = math.cos(yaw_r - math.pi * 0.5), math.sin(yaw_r - math.pi * 0.5)
                    for probe_m in (10.0, 14.0, 18.0, 22.0):
                        loc_p = carla.Location(x=cur_o.transform.location.x + probe_m * lx_c,
                                               y=cur_o.transform.location.y + probe_m * ly_c,
                                               z=cur_o.transform.location.z)
                        wp_opp = cmap_obj.get_waypoint(loc_p, project_to_road=True)
                        if wp_opp is not None and wp_opp.lane_type == cur_o.lane_type:
                            if abs(XODR.wrap_pi(math.radians(wp_opp.transform.rotation.yaw) - yaw_r)) > 2.3:
                                opp_lanes = _same_dir_lanes(wp_opp)
                                w_o = opp_lanes[o_i % len(opp_lanes)]
                                _try_one(carla.Transform(
                                    carla.Location(x=w_o.transform.location.x, y=w_o.transform.location.y, z=w_o.transform.location.z + 0.4),
                                    w_o.transform.rotation,
                                ), init_v=11.5)
                                break
                    o_i += 1

            for sp_idx, sp in enumerate(hw_spawns):
                if cnt >= target_n:
                    break
                if sp_idx == spawn_cursor:
                    continue
                _try_one(sp, init_v=11.5)
            return actors

        target_traffic = int(args.traffic)
        npc_actors = _spawn_world_traffic(
            world, carla_map, tm, int(args.tm_port), bp_lib,
            hw_spawns[spawn_cursor].location, target_traffic, spawned_actors,
        )
        npc_stuck_ticks: Dict[int, int] = {}
        npc_actors_ae: List[Any] = []
        npc_stuck_ticks_ae: Dict[int, int] = {}
        if is_dual_server:
            npc_actors_ae = _spawn_world_traffic(
                world_ae, carla_map_ae, tm_ae, ae_tm_port, bp_lib_ae,
                ae_sp0.location, target_traffic, spawned_actors_ae,
            )
            node.get_logger().info(
                f"Spawned {len(npc_actors)}+{len(npc_actors_ae)} vivid-color ring-highway NPCs across Dual-CARLA servers (Chip 2 & Chip 3)"
            )
        else:
            node.get_logger().info(f"Spawned {len(npc_actors)}/{target_traffic} vivid-color ring-highway Traffic Manager NPCs (tight-bubble recycler)")

        _recycle_seq_vp = [0]
        _recycle_seq_ae = [0]
        pending_reengage_vp: List[Tuple[Any, float]] = []
        pending_reengage_ae: List[Tuple[Any, float]] = []

        def _flush_pending_reengage() -> None:
            # Re-register recycled NPCs 1 tick AFTER set_transform so TrafficManager reads the NEW
            # world snapshot and builds a fresh lane-centered waypoint buffer (zero U-turns / lane swerves!).
            for plist, tm_o, tp_v in (
                (pending_reengage_vp, tm, int(args.tm_port)),
                (pending_reengage_ae, tm_ae if is_dual_server else tm, ae_tm_port if is_dual_server else int(args.tm_port)),
            ):
                if not plist or tm_o is None:
                    continue
                for npc_r, des_kmh in plist:
                    try:
                        npc_r.set_autopilot(True, tp_v)
                        tm_o.auto_lane_change(npc_r, False)
                        tm_o.ignore_lights_percentage(npc_r, 100.0)
                        if hasattr(tm_o, "set_desired_speed"):
                            tm_o.set_desired_speed(npc_r, float(des_kmh))
                        else:
                            tm_o.vehicle_percentage_speed_difference(npc_r, 40.0)
                    except Exception:  # noqa: BLE001
                        pass
                plist.clear()

        def _recycle_world_npcs(
            cmap_obj: Any, ref_egos: Sequence[Any], n_list: List[Any],
            stuck_map: Dict[int, int], seq_box: List[int],
            t_port: int, pending_list: List[Tuple[Any, float]],
            w_snap: Any = None,
            max_recycles: int = 2,
        ) -> None:
            if not n_list:
                return
            ref_tfs = []
            for e in ref_egos:
                st_e = w_snap.find(e.id) if w_snap is not None else None
                ref_tfs.append(st_e.get_transform() if st_e is not None else e.get_transform())
            ref_locs = [t.location for t in ref_tfs]
            ref_fwds = [t.get_forward_vector() for t in ref_tfs]
            # Read all NPC transforms & velocities from the local WorldSnapshot (0 blocking RPCs!)
            npc_states: List[Tuple[Any, Any, Any]] = []
            all_locs = []
            for a in n_list:
                try:
                    st_a = w_snap.find(a.id) if w_snap is not None else None
                    if st_a is not None:
                        atf = st_a.get_transform()
                        avel = st_a.get_velocity()
                    else:
                        atf = a.get_transform()
                        avel = a.get_velocity()
                    npc_states.append((a, atf, avel))
                    all_locs.append(atf.location)
                except Exception:  # noqa: BLE001
                    pass
            all_locs.extend(ref_locs)
            if not npc_states:
                return
            n_states = len(npc_states)
            scan_start = seq_box[0] % n_states
            recycled = 0
            for offset_i in range(n_states):
                if recycled >= max_recycles:
                    break
                npc, ntf, nvel = npc_states[(scan_start + offset_i) % n_states]
                nloc = ntf.location
                nv = math.hypot(float(nvel.x), float(nvel.y))
                stuck_map[npc.id] = (stuck_map.get(npc.id, 0) + 1) if nv < 0.4 else 0
                d_min = min(math.hypot(float(nloc.x) - float(rl.x), float(nloc.y) - float(rl.y)) for rl in ref_locs)
                far_behind_all = all(
                    (float(nloc.x) - float(rl.x)) * float(rf.x) + (float(nloc.y) - float(rl.y)) * float(rf.y) < -75.0
                    for rl, rf in zip(ref_locs, ref_fwds)
                )
                # Also immediately recycle any NPC that drifted off-lane or spun sideways!
                off_lane = False
                wp_chk = cmap_obj.get_waypoint(nloc, project_to_road=True)
                if wp_chk is not None:
                    lat_e = math.hypot(float(nloc.x) - float(wp_chk.transform.location.x),
                                       float(nloc.y) - float(wp_chk.transform.location.y))
                    dyaw_e = abs(XODR.wrap_pi(math.radians(float(ntf.rotation.yaw) - float(wp_chk.transform.rotation.yaw))))
                    if lat_e > 2.2 or dyaw_e > 0.65:
                        off_lane = True
                if not off_lane and d_min < 165.0 and not far_behind_all and stuck_map.get(npc.id, 0) < 3:
                    continue
                seq = seq_box[0]
                seq_box[0] = seq + 1
                anchor_loc = ref_locs[seq % len(ref_locs)]
                slot_mod = seq % 20
                want_oncoming = (11 <= slot_mod <= 16)
                want_rear = (slot_mod >= 17)
                dist_off = (35.0 + float((seq * 17) % 45)) if want_rear else (58.0 + float((seq * 23) % 95))
                wp_a = cmap_obj.get_waypoint(anchor_loc, project_to_road=True)
                if wp_a is None:
                    continue
                cur_r = wp_a
                for _ in range(int(dist_off / 5.0)):
                    step_fn = cur_r.previous if want_rear else cur_r.next
                    nx = step_fn(5.0)
                    if not nx:
                        break
                    cy = math.radians(cur_r.transform.rotation.yaw)
                    cur_r = min(nx, key=lambda u: abs(XODR.wrap_pi(math.radians(u.transform.rotation.yaw) - cy)))
                target_wp = None
                if want_oncoming:
                    yr = math.radians(cur_r.transform.rotation.yaw)
                    lxc, lyc = math.cos(yr - math.pi * 0.5), math.sin(yr - math.pi * 0.5)
                    for pm in (10.0, 14.0, 18.0, 22.0):
                        lp = carla.Location(x=cur_r.transform.location.x + pm * lxc,
                                            y=cur_r.transform.location.y + pm * lyc,
                                            z=cur_r.transform.location.z)
                        wo = cmap_obj.get_waypoint(lp, project_to_road=True)
                        if wo is not None and wo.lane_type == cur_r.lane_type:
                            if abs(XODR.wrap_pi(math.radians(wo.transform.rotation.yaw) - yr)) > 2.3:
                                o_lanes = _same_dir_lanes(wo)
                                target_wp = o_lanes[seq % len(o_lanes)]
                                break
                else:
                    s_lanes = _same_dir_lanes(cur_r)
                    target_wp = s_lanes[seq % len(s_lanes)]
                if target_wp is None:
                    continue
                tx, ty, tz = float(target_wp.transform.location.x), float(target_wp.transform.location.y), float(target_wp.transform.location.z) + 0.4
                if any((tx - float(rl.x)) ** 2 + (ty - float(rl.y)) ** 2 < 576.0 for rl in ref_locs):
                    continue
                if any((tx - float(ol.x)) ** 2 + (ty - float(ol.y)) ** 2 < 196.0 for ol in all_locs):
                    continue
                tf_new = carla.Transform(carla.Location(x=tx, y=ty, z=tz), target_wp.transform.rotation)
                try:
                    # Unregister from TrafficManager FIRST to wipe stale waypoint buffer_map (ALSM::RemoveActor),
                    # teleport cleanly, and re-register on the next tick once world snapshot reflects tf_new!
                    npc.set_autopilot(False, t_port)
                    npc.apply_control(carla.VehicleControl(throttle=0.2, steer=0.0, brake=0.0))
                    npc.set_transform(tf_new)
                    fv = tf_new.get_forward_vector()
                    v_roll = 10.5 + float((seq % 4) * 0.7)
                    npc.set_target_velocity(carla.Vector3D(fv.x * v_roll, fv.y * v_roll, 0.0))
                    npc.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                    pending_list.append((npc, float(40 + (seq % 5) * 3)))
                    stuck_map[npc.id] = 0
                    all_locs.append(tf_new.location)
                    recycled += 1
                except Exception:  # noqa: BLE001
                    pass

        def _recycle_distant_npcs(
            w_snap: Any = None,
            w_snap_ae: Any = None,
            *,
            which: str = "both",
            max_recycles: int = 2,
        ) -> None:
            if is_dual_server:
                if which in ("both", "vp"):
                    _recycle_world_npcs(
                        carla_map, [ego], npc_actors, npc_stuck_ticks, _recycle_seq_vp,
                        int(args.tm_port), pending_reengage_vp, w_snap=w_snap, max_recycles=max_recycles,
                    )
                if which in ("both", "ae"):
                    _recycle_world_npcs(
                        carla_map_ae, [ego_ae], npc_actors_ae, npc_stuck_ticks_ae, _recycle_seq_ae,
                        ae_tm_port, pending_reengage_ae, w_snap=w_snap_ae, max_recycles=max_recycles,
                    )
            else:
                _recycle_world_npcs(
                    carla_map, [ego, ego_ae] if is_dual_ego else [ego], npc_actors, npc_stuck_ticks,
                    _recycle_seq_vp, int(args.tm_port), pending_reengage_vp,
                    w_snap=w_snap, max_recycles=max_recycles,
                )

        # Attach cameras & collision sensor
        ae_stride = max(1, int(round(1.0 / max(1e-3, float(args.delta) * float(args.ae_hz)))))
        hist_stride = max(1, int(round(0.1 / max(1e-3, float(args.delta)))))
        disp_npz_stride = max(3, int(round(0.25 / max(1e-3, float(args.delta)))))
        stagger_surround = is_dual_ego and ae_stride >= 5 and not getattr(args, "no_stagger_surround", False)
        # In Dual-CARLA high-FPS mode (ae_stride >= 10), interleave AE front on EVEN ticks (~12+ FPS)
        # and the 5 staggered surround cameras on ODD ticks (1,3,5,7,9) -> Chip 3 NEVER renders 2 cams/tick!
        interleave_ae_front = is_dual_server and stagger_surround and ae_stride >= 10
        if interleave_ae_front and (ae_stride % 2 != 0):
            ae_stride += 1
        # Float32-verified microsecond epsilon (-1e-6 with .6f) keeps UE5 TickTaskManager phase-locked
        # for 30,000-100,000+ ticks (eliminates the 1,000-tick EVEN/ODD parity flip 2-cam collision!).
        ae_tick_s = compute_aligned_sensor_tick(ae_stride, float(args.delta)) if ae_stride > 1 else 0.0
        ae_front_tick_s = (
            compute_aligned_sensor_tick(2, float(args.delta))
            if interleave_ae_front
            else (0.0 if is_dual_ego else ae_tick_s)
        )

        def _spawn_rgb(
            spec: Mapping[str, Any], sensor_tick: float, parent_actor: Any,
            w_obj: Any, blib: Any, out_spawned: List[Any], pp_override: Optional[bool] = None,
        ) -> Tuple[Any, queue.Queue]:
            bp = blib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(int(spec["width"])))
            bp.set_attribute("image_size_y", str(int(spec["height"])))
            bp.set_attribute("fov", str(float(spec["fov_deg"])))
            bp.set_attribute("sensor_tick", f"{sensor_tick:.6f}")
            pp_enabled = bool(pp_override) if pp_override is not None else bool(args.postprocess)
            if bp.has_attribute("enable_postprocess_effects"):
                bp.set_attribute("enable_postprocess_effects", "True" if pp_enabled else "False")
            if pp_enabled:
                # Crisp daylight ACES filmic tonemapping with lifted shadows (toe=0.38) & zero heavy blur/bloom passes
                for attr_k, attr_v in (
                    ("bloom_intensity", "0.0"),
                    ("lens_flare_intensity", "0.0"),
                    ("motion_blur_intensity", "0.0"),
                    ("blur_radius", "0.0"),
                    ("toe", "0.38"),
                ):
                    if bp.has_attribute(attr_k):
                        bp.set_attribute(attr_k, attr_v)
            tf = carla.Transform(
                carla.Location(x=float(spec["x"]), y=float(spec["y"]), z=float(spec["z"])),
                carla.Rotation(pitch=float(spec["pitch"]), yaw=float(spec["yaw"]), roll=float(spec["roll"])),
            )
            cam = w_obj.spawn_actor(bp, tf, attach_to=parent_actor)
            q: queue.Queue = queue.Queue(maxsize=8)

            def _cb(img: Any) -> None:
                try:
                    q.put_nowait(img)
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                    q.put_nowait(img)

            cam.listen(_cb)
            out_spawned.append(cam)
            return cam, q

        ae_spawn_list = spawned_actors_ae if is_dual_server else spawned_actors
        _, q_vp = _spawn_rgb(vp_spec, sensor_tick=0.0, parent_actor=ego, w_obj=world, blib=bp_lib, out_spawned=spawned_actors)
        q_ae: Dict[str, queue.Queue] = {}
        _, q_ae["front"] = _spawn_rgb(
            ae_rig["front"], sensor_tick=ae_front_tick_s,
            parent_actor=ego_ae, w_obj=world_ae, blib=bp_lib_ae, out_spawned=ae_spawn_list,
        )
        if interleave_ae_front:
            # Advance 1 tick so surround cameras spawn strictly on the opposite parity (ODD) from AE front (EVEN)!
            if is_dual_server:
                world.tick()
            world_ae.tick()
            stagger_gap = 2
        else:
            stagger_gap = max(1, ae_stride // 5) if stagger_surround else 0
        for cname in RL.AE_CAMERAS:
            if cname == "front":
                continue
            _, q_ae[cname] = _spawn_rgb(
                ae_rig[cname], sensor_tick=ae_tick_s,
                parent_actor=ego_ae, w_obj=world_ae, blib=bp_lib_ae, out_spawned=ae_spawn_list,
            )
            if stagger_gap > 0:
                for _ in range(stagger_gap):
                    if is_dual_server:
                        world.tick()
                    world_ae.tick()
                # Drain intermediate warmup images while staggering surround camera spawn phases
                for _q in (q_vp, *q_ae.values()):
                    while not _q.empty():
                        try:
                            _q.get_nowait()
                        except queue.Empty:
                            break
        if stagger_surround:
            node.get_logger().info(
                f"Staggered 5 AutoE2E surround cameras ({stagger_gap} ticks apart, period={ae_stride} ticks, interleave_front={interleave_ae_front}; ZERO 2-cam spikes!)"
            )

        # Build zero-GPU-cost 360-deg sunlit cumulus & cirrus sky dome compositor locked to world yaw across all 7 cameras
        sky_comp: Optional[_SkyDomeCompositor] = None
        if not getattr(args, "no_sky_dome", False):
            sky_comp = _SkyDomeCompositor(dome_w=1024, dome_h=256, max_el_deg=48.0, seed=7)
            sky_comp.register_camera(
                "vp_front", int(vp_spec["width"]), int(vp_spec["height"]),
                float(vp_spec["fov_deg"]), float(vp_spec.get("yaw", 0.0)), float(vp_spec.get("pitch", 0.0)),
            )
            for cname in RL.AE_CAMERAS:
                sp_c = ae_rig[cname]
                sky_comp.register_camera(
                    f"ae_{cname}", int(sp_c["width"]), int(sp_c["height"]),
                    float(sp_c["fov_deg"]), float(sp_c.get("yaw", 0.0)), float(sp_c.get("pitch", 0.0)),
                )
            node.get_logger().info("Initialized 360-deg world-locked sunlit cloud sky dome compositor (7 cameras)")

        # Calibrate Ego #2's front display viewport (no crop needed when already widescreen >= 1.75:1, e.g. 512x272!)
        ae_f_sp = ae_rig["front"]
        ae_f_w, ae_f_h = int(ae_f_sp["width"]), int(ae_f_sp["height"])
        ae_front_is_wide = ae_f_w >= int(round(1.75 * ae_f_h))
        ae_crop_h = ae_f_h if ae_front_is_wide else max(2, min(ae_f_h, ae_f_w // 2))
        ae_crop_y0 = 0 if ae_front_is_wide else (ae_f_h - ae_crop_h) // 2
        K_ae_raw = XODR.carla_pinhole_intrinsics(ae_f_w, ae_f_h, float(ae_f_sp["fov_deg"]))
        K_ae_disp = [
            [K_ae_raw[0][0], K_ae_raw[0][1], K_ae_raw[0][2]],
            [K_ae_raw[1][0], K_ae_raw[1][1], K_ae_raw[1][2] - float(ae_crop_y0)],
            [0.0, 0.0, 1.0],
        ]
        T_bc_ae_front = _rotate_T_z(
            XODR.carla_cam_extrinsics_to_ref(
                float(ae_f_sp["x"]), float(ae_f_sp["y"]), float(ae_f_sp["z"]),
                float(ae_f_sp.get("pitch", 0.0)), float(ae_f_sp.get("yaw", 0.0)), float(ae_f_sp.get("roll", 0.0)),
                ref_height_m=0.0,
            ),
            -ae_rig_yaw_off,
        )

        col_bp = bp_lib.find("sensor.other.collision")
        col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)

        def _on_col(event: Any) -> None:
            imp = event.normal_impulse
            mag = math.sqrt(imp.x * imp.x + imp.y * imp.y + imp.z * imp.z)
            controller.notify_collision(mag)

        col_sensor.listen(_on_col)
        spawned_actors.append(col_sensor)

        if is_dual_ego:
            col_bp_ae = bp_lib_ae.find("sensor.other.collision")
            col_sensor_ae = world_ae.spawn_actor(col_bp_ae, carla.Transform(), attach_to=ego_ae)

            def _on_col_ae(event: Any) -> None:
                imp = event.normal_impulse
                mag = math.sqrt(imp.x * imp.x + imp.y * imp.y + imp.z * imp.z)
                controller_ae.notify_collision(mag)

            col_sensor_ae.listen(_on_col_ae)
            ae_spawn_list.append(col_sensor_ae)

        def _wait_frame(q: queue.Queue, target_frame: int, timeout_s: float = 30.0) -> Any:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline and not stop_evt.is_set():
                rem = max(0.05, deadline - time.monotonic())
                try:
                    img = q.get(timeout=min(0.5, rem))
                except queue.Empty:
                    continue
                if img.frame == target_frame:
                    return img
                if img.frame > target_frame:
                    return img
            raise TimeoutError(f"Timed out waiting for CARLA sensor frame {target_frame}")

        # Main synchronous closed-loop simulation loop
        episode = 1
        ep_tick = 0
        ae_episode = 1
        ae_ep_tick = 0
        total_tick = 0
        ae_step_idx = 0
        ring_slots = 64
        ego_hist_ring: Deque[Tuple[float, float, float, float]] = deque(maxlen=64)
        pose_ring: Deque[Tuple[float, float, float]] = deque(maxlen=64)
        prev_speed = init_roll_mps
        prev_yaw_flu: Optional[float] = None
        smooth_yaw_rate = 0.0
        if init_roll_mps > 0.0:
            for _ in range(64):
                ego_hist_ring.append((init_roll_mps, 0.0, 0.0, 0.0))

        # Independent kinematics ring for Ego #2 (AutoE2E) in Dual-Ego mode
        ae_hist_ring: Deque[Tuple[float, float, float, float]] = deque(maxlen=64)
        ae_pose_ring: Deque[Tuple[float, float, float]] = deque(maxlen=64)
        ae_prev_speed = ae_init_roll_mps
        ae_prev_yaw_flu: Optional[float] = None
        ae_smooth_yaw_rate = 0.0
        ae_smooth_acc = 0.0
        if ae_init_roll_mps > 0.0:
            for _ in range(64):
                ae_hist_ring.append((ae_init_roll_mps, 0.0, 0.0, 0.0))

        latest_surround_paths: Dict[str, str] = {}
        latest_ae_infer_paths: Dict[str, str] = {}
        lane_tracker_vp = _AssignedLaneTracker(carla_map)
        lane_tracker_vp.reset(hw_spawns[spawn_cursor].location)
        lane_tracker_ae = _AssignedLaneTracker(carla_map_ae)
        lane_tracker_ae.reset(ae_sp0.location if is_dual_ego else hw_spawns[spawn_cursor].location)
        if is_dual_server:
            tick_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="carla_tick")
        pub_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ces_pub")
        sur_updated_since_step = 0
        seen_sur_cams: set = set()
        last_disp_npz_path: Optional[Path] = None
        last_ae_disp_front_path: Optional[Path] = None
        ae_front_phase: Optional[int] = None

        def _driver_label(drv: str) -> str:
            if is_dual_ego:
                return "Dual-Ego: Ego#1 VisionPilot (Chip 0)"
            if auto_toggle:
                tag = "VISIONPILOT (Chip 0)" if drv == "visionpilot" else "AUTOE2E (Chip 1)"
                return f"DRIVER: {tag} [Auto-Toggle]"
            return f"DRIVER: {drv.upper()}"

        label = _driver_label(active_driver)
        ae_label = "Dual-Ego: Ego#2 AutoE2E (Chip 1)" if is_dual_ego else label
        stream_id = f"carla_{scene_name}_ep{episode}"
        ae_stream_id = f"carla_{scene_name}_ae_ep{ae_episode}" if is_dual_ego else stream_id
        loop_start_wall = time.monotonic()

        def _timed_tick(w_o: Any) -> Tuple[int, float]:
            t0_ = time.monotonic()
            wf_ = w_o.tick()
            return wf_, (time.monotonic() - t0_) * 1e3

        pipe_enabled = is_dual_server and tick_pool is not None
        pipe_f_vp: Optional[Any] = None
        pipe_f_ae: Optional[Any] = None
        prev_wall_t: Optional[float] = None

        node.get_logger().info(
            f"Entering synchronous closed-loop tick loop (delta={args.delta}s, ae_stride={ae_stride}, "
            f"disp_npz_stride={disp_npz_stride}, driver={args.driver}, tm_sync={tm_sync_mode}, "
            f"pipeline={pipe_enabled}, toggle_sec={toggle_sec:.0f}s)"
        )

        if pipe_enabled and tick_pool is not None:
            pipe_f_vp = tick_pool.submit(_timed_tick, world)
            pipe_f_ae = tick_pool.submit(_timed_tick, world_ae)

        while not stop_evt.is_set() and rclpy.ok():
            if int(args.max_ticks) > 0 and total_tick >= int(args.max_ticks):
                break
            if auto_toggle:
                phase_idx = int((time.monotonic() - loop_start_wall) // toggle_sec) % 2
                want_driver = "visionpilot" if phase_idx == 0 else "autoe2e"
                if want_driver != active_driver:
                    active_driver = want_driver
                    controller.set_driver(active_driver)
                    if active_driver == "autoe2e":
                        lane_tracker_vp.reset(ego.get_location())
                    label = _driver_label(active_driver)
                    node.get_logger().info(
                        f"Auto-Toggle switched ACTIVE DRIVER -> {active_driver.upper()} (tick={total_tick}, t={ep_tick * float(args.delta):.1f}s)"
                    )
            t_tick0 = time.monotonic()
            if pipe_enabled and pipe_f_vp is not None and pipe_f_ae is not None:
                world_frame, vp_tick_ms = pipe_f_vp.result()
                world_frame_ae, ae_tick_ms = pipe_f_ae.result()
                pipe_f_vp = None
                pipe_f_ae = None
            elif is_dual_server and tick_pool is not None:
                f_vp = tick_pool.submit(_timed_tick, world)
                f_ae = tick_pool.submit(_timed_tick, world_ae)
                world_frame, vp_tick_ms = f_vp.result()
                world_frame_ae, ae_tick_ms = f_ae.result()
            else:
                world_frame = world.tick()
                world_frame_ae = world_frame
                vp_tick_ms = (time.monotonic() - t_tick0) * 1e3
                ae_tick_ms = vp_tick_ms
            world_tick_ms = (time.monotonic() - t_tick0) * 1e3

            # Read all vehicle positions & ego kinematics ONCE from local tick snapshot (0 extra RPCs!)
            snap = world.get_snapshot()
            st_ego = snap.find(ego.id)
            if st_ego is not None:
                tf_c = st_ego.get_transform()
                vel_c = st_ego.get_velocity()
                ang_c = st_ego.get_angular_velocity()
            else:
                tf_c = ego.get_transform()
                vel_c = ego.get_velocity()
                ang_c = ego.get_angular_velocity()
            x_flu, y_flu, z_flu, yaw_flu, _, _ = XODR.carla_pose_to_flu(
                tf_c.location.x, tf_c.location.y, tf_c.location.z, tf_c.rotation.yaw,
            )
            speed_mps = math.hypot(float(vel_c.x), float(vel_c.y))
            # Match KITScenes pose finite-difference yaw_rate with light LPF to filter physics sub-stepping jitter
            if prev_yaw_flu is not None and ep_tick > 0:
                raw_yr = XODR.wrap_pi(yaw_flu - prev_yaw_flu) / float(args.delta)
            else:
                raw_yr = -math.radians(float(ang_c.z))
            prev_yaw_flu = yaw_flu
            smooth_yaw_rate = 0.45 * raw_yr + 0.55 * smooth_yaw_rate if ep_tick > 0 else 0.0
            yaw_rate_flu = smooth_yaw_rate
            accel_mps2 = (speed_mps - prev_speed) / float(args.delta) if ep_tick > 0 else 0.0
            prev_speed = speed_mps
            driven_curv = _clamp((yaw_rate_flu / speed_mps) if speed_mps > 0.8 else 0.0, -0.12, 0.12)

            ego_pose_xyy = (x_flu, y_flu, yaw_flu)
            node.latest_ego_pose = ego_pose_xyy
            if ep_tick % hist_stride == 0:
                ego_hist_ring.append((speed_mps, accel_mps2, yaw_rate_flu, driven_curv))
                pose_ring.append(ego_pose_xyy)
            ego_hist_256 = build_live_egomotion_history(list(ego_hist_ring), steps=64)
            past_xy = transform_world_xy_to_base(list(pose_ring), ego_pose_xyy)

            # Query nearest OpenDRIVE driving lane (elevation-filtered so overpasses never interfere)
            lane_info = rasterizer.nearest_driving_lane(x_flu, y_flu, yaw_flu, ego_z=z_flu)
            lat_dist_m = lane_info["distance_m"] if lane_info is not None else None
            lane_cte_flu = lane_info["signed_cte_flu"] if lane_info is not None else None

            veh_pos_xyz: List[Tuple[int, float, float, float]] = []
            vp_world_actors = ([ego] if is_dual_server else ([ego, ego_ae] if is_dual_ego else [ego])) + npc_actors
            for v_act in vp_world_actors:
                st_a = snap.find(v_act.id)
                if st_a is not None:
                    loc_a = st_a.get_transform().location
                    veh_pos_xyz.append((v_act.id, float(loc_a.x), float(loc_a.y), float(loc_a.z)))
            snap_ae = world_ae.get_snapshot() if is_dual_server else snap
            if is_dual_server:
                veh_pos_xyz_ae: List[Tuple[int, float, float, float]] = []
                for v_act in [ego_ae] + npc_actors_ae:
                    st_a = snap_ae.find(v_act.id)
                    if st_a is not None:
                        loc_a = st_a.get_transform().location
                        veh_pos_xyz_ae.append((v_act.id, float(loc_a.x), float(loc_a.y), float(loc_a.z)))
            else:
                veh_pos_xyz_ae = veh_pos_xyz

            # Always track Ego #1 along its assigned highway lane for accurate telemetry, route, barrier guard & AEB backup
            vp_trk = lane_tracker_vp.update(x_flu, y_flu, yaw_flu, tf_c.location)
            route_world_flu = vp_trk["route_flu"]
            ahead_world_flu = vp_trk["ahead_flu"]
            if vp_trk["cte_flu"] is not None:
                lane_cte_flu = vp_trk["cte_flu"]
                lat_dist_m = vp_trk["lat_dist_m"]
            vp_hdg_err: Optional[float] = vp_trk["hdg_err_flu"]
            vp_road_curv: Optional[float] = vp_trk["curv_flu"]
            vp_lead_dist: Optional[float] = _find_lead_vehicle_dist_m(
                world, ego, ego_pose_xyy, z_flu, ahead_world_flu=ahead_world_flu, veh_positions_xyz=veh_pos_xyz,
            )
            logged_world_10hz = _resample_polyline_10hz(ahead_world_flu, max(speed_mps, 6.0), count=50, dt_s=0.1)
            logged_xy = transform_world_xy_to_base(logged_world_10hz, ego_pose_xyy)
            vp_z_profile = compute_road_z_profile(tf_c, vp_trk.get("ahead_flu_xyz") or ())

            # Read Ego #2 (AutoE2E) kinematics in Dual-Ego mode from local snapshot (0 extra RPCs!)
            ae_hdg_err: Optional[float] = vp_hdg_err
            ae_road_curv: Optional[float] = vp_road_curv
            ae_lead_dist: Optional[float] = vp_lead_dist
            if is_dual_ego:
                st_ae = snap_ae.find(ego_ae.id)
                if st_ae is not None:
                    ae_tf_c = st_ae.get_transform()
                    ae_vel_c = st_ae.get_velocity()
                    ae_ang_c = st_ae.get_angular_velocity()
                else:
                    ae_tf_c = ego_ae.get_transform()
                    ae_vel_c = ego_ae.get_velocity()
                    ae_ang_c = ego_ae.get_angular_velocity()
                ae_x, ae_y, ae_z, ae_yaw, _, _ = XODR.carla_pose_to_flu(
                    ae_tf_c.location.x, ae_tf_c.location.y, ae_tf_c.location.z, ae_tf_c.rotation.yaw,
                )
                ae_speed = math.hypot(float(ae_vel_c.x), float(ae_vel_c.y))
                if ae_prev_yaw_flu is not None and ae_ep_tick > 0:
                    ae_raw_yr = XODR.wrap_pi(ae_yaw - ae_prev_yaw_flu) / float(args.delta)
                else:
                    ae_raw_yr = -math.radians(float(ae_ang_c.z))
                ae_prev_yaw_flu = ae_yaw
                ae_smooth_yaw_rate = 0.45 * ae_raw_yr + 0.55 * ae_smooth_yaw_rate if ae_ep_tick > 0 else 0.0
                ae_yr = ae_smooth_yaw_rate
                ae_raw_acc = (ae_speed - ae_prev_speed) / float(args.delta) if ae_ep_tick > 0 else 0.0
                ae_prev_speed = ae_speed
                ae_smooth_acc = 0.30 * ae_raw_acc + 0.70 * ae_smooth_acc if ae_ep_tick > 0 else 0.0
                ae_acc = ae_smooth_acc
                ae_curv = _clamp((ae_yr / ae_speed) if ae_speed > 0.8 else 0.0, -0.12, 0.12)
                ae_pose_xyy = (ae_x, ae_y, ae_yaw)
                node.latest_ae_ego_pose = ae_pose_xyy
                if ae_ep_tick % hist_stride == 0:
                    ae_hist_ring.append((ae_speed, ae_acc, ae_yr, ae_curv))
                    ae_pose_ring.append(ae_pose_xyy)
                ae_hist_256 = build_live_egomotion_history(list(ae_hist_ring), steps=64)
                ae_past_xy = transform_world_xy_to_base(list(ae_pose_ring), ae_pose_xyy)
                # Persistent lane-locked highway tracker (never hops lanes at 1.75 m!)
                ae_trk = lane_tracker_ae.update(ae_x, ae_y, ae_yaw, ae_tf_c.location)
                ae_route_flu = ae_trk["route_flu"]
                ae_ahead_flu = ae_trk["ahead_flu"]
                ae_lat_dist_m = ae_trk["lat_dist_m"]
                ae_lane_cte_flu = ae_trk["cte_flu"]
                ae_hdg_err = ae_trk["hdg_err_flu"]
                ae_road_curv = ae_trk["curv_flu"]
                ae_lead_dist = _find_lead_vehicle_dist_m(
                    world_ae, ego_ae, ae_pose_xyy, ae_z, ahead_world_flu=ae_ahead_flu, veh_positions_xyz=veh_pos_xyz_ae,
                )
                ae_logged_world_10hz = _resample_polyline_10hz(ae_ahead_flu, max(ae_speed, 6.0), count=64, dt_s=0.1)
                ae_logged_xy = transform_world_xy_to_base(ae_logged_world_10hz, ae_pose_xyy)
                ae_z_profile = compute_road_z_profile(ae_tf_c, ae_trk.get("ahead_flu_xyz") or ())
            else:
                ae_x, ae_y, ae_z, ae_yaw = x_flu, y_flu, z_flu, yaw_flu
                ae_speed, ae_yr, ae_curv = speed_mps, yaw_rate_flu, driven_curv
                ae_pose_xyy = ego_pose_xyy
                node.latest_ae_ego_pose = ae_pose_xyy
                ae_hist_256 = ego_hist_256
                ae_past_xy = past_xy
                ae_lat_dist_m, ae_lane_cte_flu = lat_dist_m, lane_cte_flu
                ae_route_flu = route_world_flu
                ae_logged_world_10hz = _resample_polyline_10hz(ahead_world_flu, max(speed_mps, 6.0), count=64, dt_s=0.1)
                ae_logged_xy = transform_world_xy_to_base(ae_logged_world_10hz, ego_pose_xyy)
                ae_z_profile = vp_z_profile

            # Express AutoE2E rig pose, HD map, route & display lines in the calibrated KITScenes rig frame
            ae_rig_yaw = XODR.wrap_pi(ae_yaw + ae_rig_yaw_off)
            ae_rig_pose_xyy = (ae_x, ae_y, ae_rig_yaw)
            ae_past_xy_rig = transform_world_xy_to_base(list(ae_pose_ring if is_dual_ego else pose_ring), ae_rig_pose_xyy)
            ae_logged_xy_rig = transform_world_xy_to_base(ae_logged_world_10hz, ae_rig_pose_xyy)

            # Compute & apply closed-loop controls, check recovery & recycle NPCs BEFORE kicking next pipelined tick!
            cur_episode, cur_ep_tick, cur_stream_id = episode, ep_tick, stream_id
            cur_ae_episode, cur_ae_ep_tick, cur_ae_stream_id = ae_episode, ae_ep_tick, ae_stream_id

            cmd = controller.compute_control(
                speed_mps, ego_pose_xyy,
                yaw_rate_rad_s=yaw_rate_flu,
                lane_cte_flu=lane_cte_flu,
                route_hdg_err_flu=vp_hdg_err,
                route_curv_flu=vp_road_curv,
                lead_dist_m=vp_lead_dist,
            )
            if not cmd.autopilot:
                ego.apply_control(carla.VehicleControl(
                    throttle=float(cmd.throttle),
                    steer=float(cmd.steer),
                    brake=float(cmd.brake),
                    hand_brake=bool(cmd.hand_brake),
                    reverse=bool(cmd.reverse),
                ))

            cmd_ae: Optional[ControlCommand] = None
            if is_dual_ego:
                cmd_ae = controller_ae.compute_control(
                    ae_speed, ae_pose_xyy,
                    yaw_rate_rad_s=ae_yr,
                    lane_cte_flu=ae_lane_cte_flu,
                    route_hdg_err_flu=ae_hdg_err,
                    route_curv_flu=ae_road_curv,
                    lead_dist_m=ae_lead_dist,
                )
                ego_ae.apply_control(carla.VehicleControl(
                    throttle=float(cmd_ae.throttle),
                    steer=float(cmd_ae.steer),
                    brake=float(cmd_ae.brake),
                    hand_brake=bool(cmd_ae.hand_brake),
                    reverse=bool(cmd_ae.reverse),
                ))

            # Check collision / off-road / stuck recovery for Ego #1 (before next tick starts!)
            rec_reason = controller.check_recovery(
                ep_tick, speed_mps, lateral_dist_m=lat_dist_m,
                cipo_dist_m=(vp_lead_dist if vp_lead_dist is not None else node.latest_cipo_dist),
            )
            if rec_reason is not None:
                node.get_logger().warn(f"Ego#1 auto-recovery ({rec_reason}) -> respawning on highway")
                spawn_cursor = (spawn_cursor + 1) % len(hw_spawns)
                next_sp = hw_spawns[spawn_cursor]
                ego.set_transform(next_sp)
                lane_tracker_vp.reset(next_sp.location)
                if init_roll_mps > 0.0:
                    fwd_r = next_sp.get_forward_vector()
                    ego.set_target_velocity(carla.Vector3D(fwd_r.x * init_roll_mps, fwd_r.y * init_roll_mps, 0.0))
                else:
                    ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                ego.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                controller.reset()
                ego_hist_ring.clear()
                if init_roll_mps > 0.0:
                    for _ in range(64):
                        ego_hist_ring.append((init_roll_mps, 0.0, 0.0, 0.0))
                pose_ring.clear()
                prev_speed = init_roll_mps
                prev_yaw_flu = None
                smooth_yaw_rate = 0.0
                episode += 1
                ep_tick = 0
                stream_id = f"carla_{scene_name}_ep{episode}"
                if not is_dual_ego:
                    ae_stream_id = stream_id
            else:
                ep_tick += 1

            # Independent recovery for Ego #2 (AutoE2E) in Dual-Ego mode
            if is_dual_ego:
                rec_ae = controller_ae.check_recovery(
                    ae_ep_tick, ae_speed, lateral_dist_m=ae_lat_dist_m, cipo_dist_m=ae_lead_dist,
                )
                if rec_ae is not None:
                    node.get_logger().warn(f"Ego#2 (AutoE2E) auto-recovery ({rec_ae}) -> respawning alongside Ego#1")
                    next_ae_sp = _adjacent_lane_transform(tf_c, forward_m=6.0)
                    ego_ae.set_transform(next_ae_sp)
                    lane_tracker_ae.reset(next_ae_sp.location)
                    fwd_ar = next_ae_sp.get_forward_vector()
                    ego_ae.set_target_velocity(carla.Vector3D(fwd_ar.x * ae_init_roll_mps, fwd_ar.y * ae_init_roll_mps, 0.0))
                    ego_ae.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                    controller_ae.reset()
                    ae_hist_ring.clear()
                    for _ in range(64):
                        ae_hist_ring.append((ae_init_roll_mps, 0.0, 0.0, 0.0))
                    ae_pose_ring.clear()
                    ae_prev_speed = ae_init_roll_mps
                    ae_prev_yaw_flu = None
                    ae_smooth_yaw_rate = 0.0
                    ae_smooth_acc = 0.0
                    ae_episode += 1
                    ae_ep_tick = 0
                    ae_stream_id = f"carla_{scene_name}_ae_ep{ae_episode}"
                else:
                    ae_ep_tick += 1

            _flush_pending_reengage()
            if total_tick > 0:
                if is_dual_server and (total_tick % 10 == 0):
                    # Amortize recycling across ticks & alternate worlds (<=2 teleports on 1 world per call, 0 read RPCs!)
                    _recycle_distant_npcs(
                        snap, snap_ae, which=("vp" if ((total_tick // 10) % 2 == 0) else "ae"), max_recycles=2,
                    )
                elif (not is_dual_server) and (total_tick % 15 == 0):
                    _recycle_distant_npcs(snap, None, max_recycles=2)

            # 1-Frame Async Pipeline: kick frame N+1 GameThread+RenderThread NOW so they overlap frame N's
            # RHIThread + Blackhole Tensix + Readback + TCP delivery on both CARLA servers!
            if pipe_enabled and tick_pool is not None and not stop_evt.is_set() and (
                int(args.max_ticks) <= 0 or (total_tick + 1) < int(args.max_ticks)
            ):
                pipe_f_vp = tick_pool.submit(_timed_tick, world)
                pipe_f_ae = tick_pool.submit(_timed_tick, world_ae)

            # Capture raw CARLA sensor frames for frame N (while frame N+1 is already simulating on GameThread!)
            vp_img = _wait_frame(q_vp, world_frame)
            ae_front_img_10hz: Optional[Any] = None
            if is_dual_ego:
                if interleave_ae_front:
                    # Non-blocking drain to latest AE front frame (zero phase-drift timeouts; Chip 3 stays <=1 frame synced via world_ae.tick()!)
                    latest_af = None
                    while True:
                        try:
                            latest_af = q_ae["front"].get_nowait()
                        except queue.Empty:
                            break
                    if latest_af is None and last_ae_disp_front_path is None:
                        try:
                            latest_af = q_ae["front"].get(timeout=0.10)
                        except queue.Empty:
                            latest_af = None
                    if latest_af is not None:
                        ae_front_img_10hz = latest_af
                else:
                    ae_front_img_10hz = _wait_frame(q_ae["front"], world_frame_ae, timeout_s=15.0)

            def _try_get_frame(q: queue.Queue, target_frame: int, wait_s: float) -> Optional[Any]:
                deadline = time.monotonic() + wait_s
                while True:
                    rem = deadline - time.monotonic()
                    try:
                        img = q.get(timeout=max(0.0, rem)) if rem > 0.0 else q.get_nowait()
                    except queue.Empty:
                        return None
                    if img.frame >= target_frame:
                        return img

            sur_imgs_now: Dict[str, Any] = {}
            is_ae_tick = False
            if stagger_surround:
                for cname in RL.AE_CAMERAS:
                    if cname == "front":
                        continue
                    # Non-blocking drain to latest frame (zero wait; catches 1-2ms async sensor callbacks cleanly)
                    latest_s = None
                    while True:
                        try:
                            latest_s = q_ae[cname].get_nowait()
                        except queue.Empty:
                            break
                    if latest_s is not None:
                        sur_imgs_now[cname] = latest_s
                        seen_sur_cams.add(cname)
                        sur_updated_since_step += 1
                if len(seen_sur_cams) >= len(RL.AE_CAMERAS) - 1 and (
                    (total_tick > 0 and (total_tick % ae_stride == ae_stride - 1))
                    or (ae_step_idx == 0 and sur_updated_since_step >= len(RL.AE_CAMERAS) - 1)
                ):
                    is_ae_tick = True
                    sur_updated_since_step = 0
            else:
                probe_cam = "front_left" if is_dual_ego else "front"
                probe_wait_s = 0.020 if (total_tick == 0 or (total_tick % ae_stride == 0)) else 0.001
                probe_img = _try_get_frame(q_ae[probe_cam], world_frame_ae, probe_wait_s)
                if probe_img is not None:
                    is_ae_tick = True
                    for cname in RL.AE_CAMERAS:
                        if cname == "front" and ae_front_img_10hz is not None:
                            continue
                        sur_imgs_now[cname] = probe_img if cname == probe_cam else _wait_frame(q_ae[cname], world_frame_ae, timeout_s=15.0)
                else:
                    for cname in RL.AE_CAMERAS:
                        if is_dual_ego and cname == "front":
                            continue
                        while not q_ae[cname].empty():
                            try:
                                q_ae[cname].get_nowait()
                            except queue.Empty:
                                break

            # Wait for previous tick's background publish (already done during world.tick() -> ~0 ms!), then dispatch this tick!
            t_pw0 = time.monotonic()
            if pub_fut is not None:
                pub_fut.result()
            pub_wait_ms = (time.monotonic() - t_pw0) * 1e3

            slot = total_tick % ring_slots
            cur_ae_step_idx = ae_step_idx
            if is_ae_tick:
                ae_step_idx += 1

            # Snapshot immutable values for background SkyDome + JPEG + OpenDRIVE + ROS 2 publish thread
            _pub_args = (
                slot, total_tick, cur_ep_tick, cur_ae_ep_tick, cur_ae_step_idx, is_ae_tick,
                vp_img, ae_front_img_10hz, sur_imgs_now,
                x_flu, y_flu, yaw_flu, speed_mps, driven_curv, ego_hist_256, past_xy, logged_xy, vp_z_profile,
                ae_x, ae_y, ae_z, ae_yaw, ae_rig_yaw, ae_speed, ae_curv, ae_hist_256, ae_past_xy_rig, ae_logged_xy_rig, ae_route_flu, ae_z_profile,
                label, ae_label, cur_stream_id, cur_ae_stream_id,
            )

            def _publish_tick_bg(pa: Tuple[Any, ...]) -> None:
                (
                    p_slot, p_tot, p_ep, p_ae_ep, p_ae_step, p_is_ae,
                    p_vp_img, p_ae_fimg, p_sur_imgs,
                    p_x, p_y, p_yaw, p_spd, p_curv, p_hist, p_past, p_log, p_zprof,
                    p_ax, p_ay, p_az, p_ayaw, p_arigyaw, p_aspd, p_acurv, p_ahist, p_apast, p_alog, p_aroute, p_azprof,
                    p_lbl, p_albl, p_sid, p_asid,
                ) = pa
                vp_bgr = _carla_bgra_to_bgr(
                    p_vp_img, sky_comp=sky_comp, cam_name="vp_front", ego_yaw_flu=p_yaw,
                )
                vp_inf_wh = (vp_infer_calib["width"], vp_infer_calib["height"]) if vp_infer_calib["downscaled"] else None
                vp_jpg, vp_infer_jpg = _encode_bgr_hd_and_infer(
                    vp_bgr, disp_quality=92, infer_wh=vp_inf_wh, infer_quality=85,
                )
                vp_path = ram_dir / f"vp_front_{p_slot:03d}.jpg"
                _atomic_write_bytes(vp_path, vp_jpg)
                if vp_infer_jpg is not None:
                    vp_infer_path = ram_dir / f"vp_infer_{p_slot:03d}.jpg"
                    _atomic_write_bytes(vp_infer_path, vp_infer_jpg)
                else:
                    vp_infer_path = vp_path

                nonlocal last_ae_disp_front_path
                ae_disp_front_path = last_ae_disp_front_path if (is_dual_ego and last_ae_disp_front_path is not None) else vp_path
                if is_dual_ego and p_ae_fimg is not None:
                    ae_f_bgr = _carla_bgra_to_bgr(
                        p_ae_fimg, sky_comp=sky_comp, cam_name="ae_front", ego_yaw_flu=p_ayaw,
                    )
                    ae_f_inf_sp = ae_infer_rig["front"]
                    ae_f_inf_wh = (ae_f_inf_sp["width"], ae_f_inf_sp["height"]) if ae_f_inf_sp["downscaled"] else None
                    if ae_front_is_wide:
                        ae_raw_front_jpg, ae_inf_front_jpg = _encode_bgr_hd_and_infer(
                            ae_f_bgr, disp_quality=92, infer_wh=ae_f_inf_wh, infer_quality=85,
                        )
                        ae_raw_front_path = ram_dir / f"ae_front_{p_slot:03d}.jpg"
                        _atomic_write_bytes(ae_raw_front_path, ae_raw_front_jpg)
                        ae_disp_front_path = ae_raw_front_path
                    else:
                        ae_disp_bgr = ae_f_bgr[ae_crop_y0 : ae_crop_y0 + ae_crop_h, :, :]
                        ae_disp_jpg, _ = _encode_bgr_hd_and_infer(ae_disp_bgr, disp_quality=92)
                        ae_disp_front_path = ram_dir / f"ae_disp_{p_slot:03d}.jpg"
                        _atomic_write_bytes(ae_disp_front_path, ae_disp_jpg)
                        ae_raw_front_jpg, ae_inf_front_jpg = _encode_bgr_hd_and_infer(
                            ae_f_bgr, disp_quality=92, infer_wh=ae_f_inf_wh, infer_quality=85,
                        )
                        ae_raw_front_path = ram_dir / f"ae_front_{p_slot:03d}.jpg"
                        _atomic_write_bytes(ae_raw_front_path, ae_raw_front_jpg)
                    if ae_inf_front_jpg is not None:
                        ae_inf_front_path = ram_dir / f"ae_infer_front_{p_slot:03d}.jpg"
                        _atomic_write_bytes(ae_inf_front_path, ae_inf_front_jpg)
                        latest_ae_infer_paths["front"] = str(ae_inf_front_path)
                    else:
                        latest_ae_infer_paths["front"] = str(ae_raw_front_path)
                    last_ae_disp_front_path = ae_disp_front_path
                    latest_surround_paths["front"] = str(ae_raw_front_path)

                for cname, s_img in p_sur_imgs.items():
                    s_bgr = _carla_bgra_to_bgr(
                        s_img, sky_comp=sky_comp, cam_name=f"ae_{cname}", ego_yaw_flu=p_ayaw,
                    )
                    s_inf_sp = ae_infer_rig[cname]
                    s_inf_wh = (s_inf_sp["width"], s_inf_sp["height"]) if s_inf_sp["downscaled"] else None
                    s_disp_q = 92 if cname == "front" else 90
                    s_jpg, s_inf_jpg = _encode_bgr_hd_and_infer(
                        s_bgr, disp_quality=s_disp_q, infer_wh=s_inf_wh, infer_quality=85,
                    )
                    sp_file = ram_dir / f"ae_{cname}_{p_slot:03d}.jpg"
                    _atomic_write_bytes(sp_file, s_jpg)
                    latest_surround_paths[cname] = str(sp_file)
                    if s_inf_jpg is not None:
                        sp_inf_file = ram_dir / f"ae_infer_{cname}_{p_slot:03d}.jpg"
                        _atomic_write_bytes(sp_inf_file, s_inf_jpg)
                        latest_ae_infer_paths[cname] = str(sp_inf_file)
                    else:
                        latest_ae_infer_paths[cname] = str(sp_file)

                nonlocal last_disp_npz_path
                if p_is_ae or last_disp_npz_path is None or (p_tot % disp_npz_stride == 0):
                    mc_live, rm_live = rasterizer.rasterize(p_ax, p_ay, p_arigyaw, route_world_xy=p_aroute, ego_z=p_az)
                    disp_npz_path = ram_dir / f"ae_disp_nav_{p_slot:03d}.npz"
                    _atomic_save_npz(disp_npz_path, mc_live, rm_live)
                    last_disp_npz_path = disp_npz_path
                else:
                    disp_npz_path = last_disp_npz_path

                stamp = node.publish_tf_and_route(p_x, p_y, p_yaw, p_log)
                if p_tot % 20 == 0:
                    node.publish_ego_mesh()

                T_wb = RN.pose_to_T(p_x, p_y, p_yaw, z=0.0)
                T_wb_ae = RN.pose_to_T(p_ax, p_ay, p_arigyaw, z=0.0)
                T_we_ae = RN.pose_to_T(p_ax, p_ay, p_arigyaw, z=RL.AE_EGO_HEIGHT_M)
                p_t_sec = round(p_ep * float(args.delta), 3)
                p_ae_t_sec = round(p_ae_ep * float(args.delta), 3) if is_dual_ego else p_t_sec
                p_reset = (p_ep == 0)
                p_ae_reset = (p_ae_ep == 0) if is_dual_ego else p_reset

                cimg = CompressedImage(header=_hdr(stamp, "camera_front_vp"), format="jpeg")
                cimg.data = array.array("B", vp_jpg)
                node.pub_vp_img.publish(cimg)
                vp_meta_payload: Dict[str, Any] = {
                    "scene": scene_name,
                    "label": p_lbl,
                    "closed_loop": True,
                    "dual_ego": is_dual_ego,
                    "stream_id": p_sid,
                    "frame": p_ep,
                    "t_sec": p_t_sec,
                    "reset": p_reset,
                    "speed_mps": round(p_spd, 4),
                    "pose_xyy": [round(p_x, 4), round(p_y, 4), round(p_yaw, 5)],
                    "driven_curv": round(p_curv, 6),
                    "egomotion_history": p_hist,
                    "past_xy": [[round(px, 3), round(py, 3)] for px, py in p_past],
                    "front_path": str(vp_path),
                    "disp_wh": [vp_calib["width"], vp_calib["height"]],
                    "infer_front_path": str(vp_infer_path),
                    "infer_wh": [vp_infer_calib["width"], vp_infer_calib["height"]],
                    "infer_K": vp_infer_calib["K"],
                    "surround_paths": dict(latest_surround_paths),
                    "disp_npz_path": str(disp_npz_path),
                    "road_z_profile": p_zprof,
                    "T_world_base": T_wb,
                    "K": vp_calib["K"],
                    "T_base_cam": vp_calib["T_base_cam"],
                    "hfov_deg": vp_calib["hfov_deg"],
                    "logged_xy": [[round(px, 3), round(py, 3)] for px, py in p_log],
                }
                if is_dual_ego:
                    vp_meta_payload["ae_view"] = {
                        "scene": scene_name,
                        "label": p_albl,
                        "closed_loop": True,
                        "dual_ego": True,
                        "stream_id": p_asid,
                        "frame": p_ae_ep,
                        "t_sec": p_ae_t_sec,
                        "speed_mps": round(p_aspd, 4),
                        "pose_xyy": [round(p_ax, 4), round(p_ay, 4), round(p_arigyaw, 5)],
                        "driven_curv": round(p_acurv, 6),
                        "egomotion_history": p_ahist,
                        "past_xy": [[round(px, 3), round(py, 3)] for px, py in p_apast],
                        "front_path": str(ae_disp_front_path),
                        "disp_wh": [ae_f_w, ae_crop_h],
                        "surround_paths": dict(latest_surround_paths),
                        "disp_npz_path": str(disp_npz_path),
                        "road_z_profile": p_azprof,
                        "K": K_ae_disp,
                        "T_base_cam": T_bc_ae_front,
                        "logged_xy": [[round(px, 3), round(py, 3)] for px, py in p_alog],
                    }
                node.pub_vp_meta.publish(String(data=json.dumps(vp_meta_payload)))

                if p_is_ae and len(latest_ae_infer_paths) >= len(RL.AE_CAMERAS):
                    node.pub_ae_step.publish(String(data=json.dumps({
                        "scene": scene_name,
                        "label": p_albl,
                        "closed_loop": True,
                        "dual_ego": is_dual_ego,
                        "stream_id": p_asid,
                        "step": p_ae_step,
                        "frame": p_ae_ep if is_dual_ego else p_ep,
                        "t_sec": p_ae_t_sec,
                        "speed_mps": round(p_aspd, 4),
                        "pose_xyy": [round(p_ax, 4), round(p_ay, 4), round(p_arigyaw, 5)],
                        "driven_curv": round(p_acurv, 6),
                        "reset": p_ae_reset,
                        "synthetic": False,
                        "T_world_base": T_wb_ae,
                        "T_world_ego": T_we_ae,
                        "K_front": K_ae_disp if is_dual_ego else vp_calib["K"],
                        "T_base_cam_front": T_bc_ae_front if is_dual_ego else vp_calib["T_base_cam"],
                        "calibration": ae_calib_infer,
                        "infer_calibration": ae_calib_infer,
                        "disp_calibration": ae_calib_disp,
                        "egomotion_history": p_ahist,
                        "past_xy": [[round(px, 3), round(py, 3)] for px, py in p_apast],
                        "step_npz_path": str(disp_npz_path),
                        "front_path": str(ae_disp_front_path),
                        "surround_paths": dict(latest_surround_paths),
                        "infer_surround_paths": dict(latest_ae_infer_paths),
                        "vp_front_b64": "",
                        "images_b64": {},
                        "logged_xy": [[round(px, 3), round(py, 3)] for px, py in p_alog],
                    })))

            pub_fut = pub_pool.submit(_publish_tick_bg, _pub_args)
            t_sec = round(cur_ep_tick * float(args.delta), 3)

            now_wall_t = time.monotonic()
            wall_ms = (now_wall_t - prev_wall_t) * 1e3 if prev_wall_t is not None else (now_wall_t - t_tick0) * 1e3
            prev_wall_t = now_wall_t
            if log_f is not None:
                row_log: Dict[str, Any] = {
                    "ep": cur_episode, "tick": cur_ep_tick, "t_sec": t_sec,
                    "driver": "dual-ego" if is_dual_ego else active_driver,
                    "speed_mps": round(speed_mps, 3),
                    "pose_xyy": [round(x_flu, 3), round(y_flu, 3), round(yaw_flu, 4)],
                    "lat_dist_m": None if lat_dist_m is None else round(lat_dist_m, 3),
                    "cmd": {"throttle": round(cmd.throttle, 3), "steer": round(cmd.steer, 4),
                            "brake": round(cmd.brake, 3), "v_tgt": round(cmd.target_speed_mps, 2),
                            "reason": cmd.reason},
                    "tick_ms": round((now_wall_t - t_tick0) * 1e3, 1),
                    "wall_ms": round(wall_ms, 1),
                    "vp_tick_ms": round(vp_tick_ms, 1),
                    "ae_tick_ms": round(ae_tick_ms, 1),
                    "pub_wait_ms": round(pub_wait_ms, 1),
                }
                if is_dual_ego and cmd_ae is not None:
                    row_log["ae_ep"] = cur_ae_episode
                    row_log["ae_speed_mps"] = round(ae_speed, 3)
                    row_log["ae_lat_dist_m"] = None if ae_lat_dist_m is None else round(ae_lat_dist_m, 3)
                    row_log["ae_cmd"] = {
                        "throttle": round(cmd_ae.throttle, 3), "steer": round(cmd_ae.steer, 4),
                        "brake": round(cmd_ae.brake, 3), "v_tgt": round(cmd_ae.target_speed_mps, 2),
                        "reason": cmd_ae.reason,
                    }
                log_f.write(json.dumps(row_log) + "\n")

            total_tick += 1

            # Cumulative real-time pacing (never wastes sleep on a fast pipelined catch-up tick!)
            rem_t = (loop_start_wall + total_tick * float(args.delta)) - time.monotonic()
            if rem_t > 0.002:
                time.sleep(rem_t)

    finally:
        node.get_logger().info("Shutting down CARLA closed-loop player cleanly...")
        for pf in (pipe_f_vp, pipe_f_ae):
            if pf is not None:
                try:
                    pf.result(timeout=5.0)
                except Exception:  # noqa: BLE001
                    pass
        if pub_fut is not None:
            try:
                pub_fut.result(timeout=5.0)
            except Exception:  # noqa: BLE001
                pass
        if pub_pool is not None:
            pub_pool.shutdown(wait=False)
        if tick_pool is not None:
            tick_pool.shutdown(wait=False)
        if log_f is not None:
            log_f.close()
        for act in reversed(spawned_actors_ae):
            try:
                if hasattr(act, "stop"):
                    act.stop()
                act.destroy()
            except Exception:  # noqa: BLE001
                pass
        for act in reversed(spawned_actors):
            try:
                if hasattr(act, "stop"):
                    act.stop()
                act.destroy()
            except Exception:  # noqa: BLE001
                pass
        if is_dual_server and tm_ae is not None:
            try:
                tm_ae.set_synchronous_mode(False)
            except Exception:  # noqa: BLE001
                pass
        if tm is not None:
            try:
                tm.set_synchronous_mode(False)
            except Exception:  # noqa: BLE001
                pass
        if is_dual_server and world_ae is not None and orig_settings_ae is not None:
            try:
                world_ae.apply_settings(orig_settings_ae)
            except Exception:  # noqa: BLE001
                pass
        if world is not None and orig_settings is not None:
            try:
                world.apply_settings(orig_settings)
            except Exception:  # noqa: BLE001
                pass
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


# --------------------------------------------------------------------------- CLI
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CARLA 1.0 Closed-Loop ROS 2 Bridge for QuietBox2 CES Demo (Phase 2)")
    ap.add_argument("--carla-host", default="host.docker.internal", help="CARLA 1.0 server host")
    ap.add_argument("--carla-port", type=int, default=2000, help="CARLA 1.0 RPC port")
    ap.add_argument("--ae-carla-port", type=int, default=0,
                    help="Dedicated 2nd CARLA 1.0 RPC port for Dual-Ego #2 (AutoE2E on Chip 3; 0 = single server)")
    ap.add_argument("--tm-port", type=int, default=8000, help="CARLA Traffic Manager port")
    ap.add_argument("--ae-tm-port", type=int, default=0,
                    help="Traffic Manager port for 2nd CARLA server (0 = tm-port + 10)")
    ap.add_argument("--carla-timeout", type=float, default=30.0, help="CARLA client RPC timeout (s)")
    ap.add_argument("--map", default="Town04_Opt", help="CARLA map name (default: Town04_Opt)")
    ap.add_argument("--no-reload", action="store_true", help="Do not call load_world if map is already loaded")
    ap.add_argument("--xodr", default="", help="Optional OpenDRIVE .xodr path (auto-detected if empty)")
    ap.add_argument("--delta", type=float, default=0.1, help="Synchronous fixed_delta_seconds (default: 0.1 = 10 Hz)")
    ap.add_argument("--ae-hz", type=float, default=2.0, help="AutoE2E step cadence in Hz (default: 2.0)")
    ap.add_argument("--driver", choices=("dual-ego", "auto-toggle", "visionpilot", "autoe2e", "autopilot"), default="dual-ego",
                    help="Closed-loop mode: dual-ego (2 independent cars side-by-side!), auto-toggle, visionpilot, autoe2e, autopilot")
    ap.add_argument("--toggle-sec", type=float, default=30.0,
                    help="Wall-clock seconds per driver phase when --driver auto-toggle (default: 30.0)")
    ap.add_argument("--target-speed", type=float, default=14.0, help="Cruise target speed in m/s (default: 14.0)")
    ap.add_argument("--traffic", type=int, default=32, help="Number of CARLA Traffic Manager NPC vehicles (default: 32)")
    ap.add_argument("--spawn-index", type=int, default=-1, help="Explicit highway spawn index (-1 = auto)")
    ap.add_argument("--postprocess", action="store_true", help="Enable UE5 camera postprocess effects")
    ap.add_argument("--skylight-intensity", type=float, default=11000.0,
                    help="HDR SkyLight cubemap intensity via world.set_sky_light_map (default: 11000.0; 0 disables)")
    ap.add_argument("--unload-foliage", action="store_true",
                    help="Unload Foliage + clutter layers (Particles/Decals/ParkedVehicles/StreetLights/Props) for max FPS")
    ap.add_argument("--unload-clutter", action="store_true",
                    help="Unload clutter layers (Props/StreetLights/ParkedVehicles/Decals/Particles) while keeping Foliage/Trees, Buildings, Ground & Walls ON")
    ap.add_argument("--sync-tm", action="store_true",
                    help="Force synchronous Traffic Manager in Dual-CARLA mode (default: async+hybrid to avoid TrafficManager::_mutex lockstep)")
    ap.add_argument("--no-sky-dome", action="store_true", help="Disable 360-deg sunlit cloud sky dome compositing")
    ap.add_argument("--substepping", action="store_true", help="Enable UE5 Chaos physics substepping (off by default for 20+ FPS)")
    ap.add_argument("--no-stagger-surround", action="store_true", help="Render all 5 AutoE2E surround cameras in one tick instead of staggering 1 per tick")
    ap.add_argument("--cam-preset", choices=("fast", "crisp", "sharp", "full"), default="full",
                    help="Camera resolution preset: full (default, 1024px HD), sharp (768/800px), crisp (512px), or fast (384px)")
    ap.add_argument("--vp-infer-width", type=int, default=VP_INFER_DEFAULT_MAX_W,
                    help="Downscaled width for VisionPilot Chip 0 HTTP inference (default: 640 -> 640x320; 0 = native HD)")
    ap.add_argument("--ae-infer-width", type=int, default=AE_INFER_DEFAULT_MAX_W,
                    help="Max downscaled width for AutoE2E Chip 1 HTTP inference (default: 512 -> 512x272 front; 0 = native HD)")
    ap.add_argument("--ram-dir", default="/dev/shm/ces_carla_ram", help="Ring-buffer tmpfs directory for live JPEGs/NPZ")
    ap.add_argument("--ego-mesh", default=RN.DEFAULT_EGO_MESH, help="Ego vehicle mesh resource for RViz2")
    ap.add_argument("--log-dir", default="", help="Directory for carla_closed_loop.jsonl telemetry")
    ap.add_argument("--max-ticks", type=int, default=0, help="Stop after N ticks (0 = nonstop)")
    ap.add_argument("--max-offroad-m", type=float, default=5.5, help="Lateral centerline distance recovery limit (m)")
    ap.add_argument("--dry-run", action="store_true", help="Validate args & OpenDRIVE rasterizer without CARLA/ROS")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--ros-args" in raw_argv:
        raw_argv = raw_argv[:raw_argv.index("--ros-args")]
    args = parse_args(raw_argv)

    if args.delta <= 0.0 or args.ae_hz <= 0.0:
        raise ValueError(f"--delta ({args.delta}) and --ae-hz ({args.ae_hz}) must be positive")
    if args.traffic < 0:
        raise ValueError(f"--traffic must be >= 0, got {args.traffic}")

    if args.dry_run:
        vp_spec, ae_rig = camera_specs_for_preset(args.cam_preset)
        vp_calib = build_vp_camera_calibration(vp_spec)
        vp_infer_calib = build_vp_infer_calibration(vp_calib, max_width=int(args.vp_infer_width))
        ae_infer_rig, ae_calib_infer = build_autoe2e_infer_calibration(
            ae_rig, max_width=int(args.ae_infer_width), rig_yaw_offset_rad=KITSCENES_RIG_YAW_OFFSET_RAD,
        )
        xodr_info: Optional[Dict[str, Any]] = None
        if args.xodr:
            xp = Path(args.xodr)
            if not xp.is_file():
                raise FileNotFoundError(f"--xodr file not found: {xp}")
            if np is not None:
                rast = XODR.OpenDriveRasterizer.from_xodr(xp)
                poses = rast.sample_driving_poses(1)
                if poses:
                    t0 = time.monotonic()
                    mc, rm = rast.rasterize(*poses[0])
                    rast_ms = round((time.monotonic() - t0) * 1e3, 2)
                    xodr_info = {
                        **rast.stats,
                        "sample_raster_ms": rast_ms,
                        "map_context_shape": list(mc.shape),
                        "route_mask_shape": list(rm.shape),
                    }
                else:
                    xodr_info = dict(rast.stats)
            else:
                xodr_info = {"source": str(xp), "note": "numpy not installed on bare host; XML path verified"}

        summary = {
            "mode": "dry-run",
            "carla_host": args.carla_host,
            "carla_port": args.carla_port,
            "map": args.map,
            "no_reload": args.no_reload,
            "delta_s": args.delta,
            "ae_hz": args.ae_hz,
            "ae_stride": max(1, int(round(1.0 / (args.delta * args.ae_hz)))),
            "driver": args.driver,
            "target_speed_mps": args.target_speed,
            "traffic": args.traffic,
            "postprocess": args.postprocess,
            "skylight_intensity": args.skylight_intensity,
            "unload_foliage": args.unload_foliage,
            "unload_clutter": args.unload_clutter,
            "unload_layers": list(layers_to_unload(
                unload_foliage=args.unload_foliage,
                unload_clutter=args.unload_clutter,
            )),
            "sync_tm": args.sync_tm,
            "cam_preset": args.cam_preset,
            "vp_infer_width": int(args.vp_infer_width),
            "ae_infer_width": int(args.ae_infer_width),
            "ram_dir": args.ram_dir,
            "vp_camera": {"width": vp_calib["width"], "height": vp_calib["height"], "hfov_deg": vp_calib["hfov_deg"]},
            "vp_infer_camera": {
                "width": vp_infer_calib["width"],
                "height": vp_infer_calib["height"],
                "downscaled": vp_infer_calib["downscaled"],
            },
            "ae_front_camera": {
                "width": int(ae_rig["front"]["width"]),
                "height": int(ae_rig["front"]["height"]),
                "hfov_deg": float(ae_rig["front"]["fov_deg"]),
            },
            "ae_infer_cameras": {
                c: {
                    "width": int(ae_infer_rig[c]["width"]),
                    "height": int(ae_infer_rig[c]["height"]),
                    "downscaled": bool(ae_infer_rig[c]["downscaled"]),
                }
                for c in RL.AE_CAMERAS
            },
            "ae_cameras": list(ae_calib_infer["cameras"].keys()),
            "xodr": xodr_info,
        }
        print(json.dumps(summary, indent=2))
        return 0

    return _run_carla_ros(args)


if __name__ == "__main__":
    raise SystemExit(main())
