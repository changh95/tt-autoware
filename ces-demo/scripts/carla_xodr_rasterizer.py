#!/usr/bin/env python3
"""carla_xodr_rasterizer.py - Fast OpenDRIVE 1.4 -> AutoE2E [14, 450, 300] & Route [2, 450, 300] rasterizer
+ exact CARLA LH <-> Autoware/KITScenes FLU coordinate & camera-extrinsic helpers.

Designed for Phase 2 (CARLA 1.0 Closed-Loop ROS 2 Bridge) on QuietBox2:
  - Parses OpenDRIVE 1.4 XML (`<road>`, `<planView>` `<line>`/`<arc>`/`<spiral>`/`<poly3>`/`<paramPoly3>`,
    `<laneOffset>`, `<lanes>`, `<laneSection>`, `<lane>`, `<width>`, `<border>`, `<roadMark>`).
  - Precomputes world-space lane polygons, centerlines, boundaries & travel headings once at startup
    into a 25 m spatial AABB grid so per-frame ego rasterization runs in ~1-3 ms on CPU.
  - Also supports `OpenDriveRasterizer.from_carla_map(carla_map)` via `carla_map.to_opendrive()`
    with a waypoint-topology fallback when `.to_opendrive()` is unavailable.
  - Outputs `(map_context [14, 450, 300] float32, route_mask [2, 450, 300] float32)` matching
    AutoE2E Reactive v1.0 & `ces_rviz_lib.py` exact grid conventions (`0.4 m/px`, `AE_EGO_ROW=299.5`,
    `AE_EGO_COL=149.5`, ego FLU: `+x` forward/up in image, `+y` left).

Pure-Python coordinate conversion helpers work with stdlib only (no numpy/cv2/carla required).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ces_rviz_lib as RL  # noqa: E402

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None


# --------------------------------------------------------------------------- Constants
AE_RASTER_H: int = RL.AE_RASTER_H
AE_RASTER_W: int = RL.AE_RASTER_W
AE_RASTER_RES_M: float = RL.AE_RASTER_RES_M
AE_EGO_ROW: float = RL.AE_EGO_ROW  # 299.5 -> x in [-60 m, +120 m]
AE_EGO_COL: float = RL.AE_EGO_COL  # 149.5 -> y in [-60 m, +60 m]

DRIVING_LANE_TYPES = frozenset({"driving", "bidirectional", "entry", "exit", "offRamp", "onRamp", "connectingRamp"})
SHOULDER_LANE_TYPES = frozenset({"shoulder", "parking", "biking", "restricted", "border", "stop"})
SIDEWALK_LANE_TYPES = frozenset({"sidewalk", "curb", "median"})
SOLID_MARK_TYPES = frozenset({"solid", "solid solid", "solid broken", "broken solid", "botts dots"})
BROKEN_MARK_TYPES = frozenset({"broken", "broken broken", "broken solid", "solid broken"})

# 8-point Gauss-Legendre nodes and weights on [0, 1] for exact Euler-spiral integration
_GL8_NODES = (
    0.019855071751231884,
    0.10166676129318663,
    0.2372337950418355,
    0.4082826787521751,
    0.5917173212478249,
    0.7627662049581645,
    0.8983332387068134,
    0.9801449282487681,
)
_GL8_WEIGHTS = (
    0.05061426814518813,
    0.11119051722668723,
    0.15685332293894364,
    0.18134189168918099,
    0.18134189168918099,
    0.15685332293894364,
    0.11119051722668723,
    0.05061426814518813,
)


# --------------------------------------------------------------------------- Coordinate & Camera Helpers (stdlib-only)
def wrap_pi(angle_rad: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    a = (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if a <= -math.pi else a


def carla_point_to_flu(x_c: float, y_c: float, z_c: float = 0.0) -> Tuple[float, float, float]:
    """Convert CARLA left-handed point (X-fwd, Y-right, Z-up) -> right-handed FLU / OpenDRIVE (X-fwd, Y-left, Z-up)."""
    return (float(x_c), -float(y_c), float(z_c))


def flu_point_to_carla(x_flu: float, y_flu: float, z_flu: float = 0.0) -> Tuple[float, float, float]:
    """Inverse of `carla_point_to_flu`."""
    return (float(x_flu), -float(y_flu), float(z_flu))


def carla_pose_to_flu(
    x_c: float,
    y_c: float,
    z_c: float,
    yaw_c_deg: float,
    pitch_c_deg: float = 0.0,
    roll_c_deg: float = 0.0,
) -> Tuple[float, float, float, float, float, float]:
    """Convert CARLA left-handed pose (meters, degrees) -> right-handed FLU / OpenDRIVE pose (meters, radians).

    CARLA / Unreal Engine convention:
      +X forward, +Y right, +Z up;
      +yaw turns RIGHT (CW from above); +pitch tilts nose UP; +roll drops right wing.
    Autoware / KITScenes FLU / OpenDRIVE convention:
      +X forward, +Y left, +Z up;
      +yaw turns LEFT (CCW from above); +pitch tilts nose DOWN; +roll raises left wing (= drops right wing).
    """
    return (
        float(x_c),
        -float(y_c),
        float(z_c),
        wrap_pi(-math.radians(float(yaw_c_deg))),
        wrap_pi(-math.radians(float(pitch_c_deg))),
        wrap_pi(math.radians(float(roll_c_deg))),
    )


def flu_pose_to_carla(
    x_flu: float,
    y_flu: float,
    z_flu: float,
    yaw_flu_rad: float,
    pitch_flu_rad: float = 0.0,
    roll_flu_rad: float = 0.0,
) -> Tuple[float, float, float, float, float, float]:
    """Inverse of `carla_pose_to_flu` -> (x_c, y_c, z_c, yaw_c_deg, pitch_c_deg, roll_c_deg)."""
    return (
        float(x_flu),
        -float(y_flu),
        float(z_flu),
        -math.degrees(float(yaw_flu_rad)),
        -math.degrees(float(pitch_flu_rad)),
        math.degrees(float(roll_flu_rad)),
    )


def _carla_basis_vectors(
    pitch_c_deg: float,
    yaw_c_deg: float,
    roll_c_deg: float,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Exact Unreal Engine / CARLA FRotationMatrix local (forward, right, up) unit vectors in CARLA LH frame."""
    cp, sp = math.cos(math.radians(pitch_c_deg)), math.sin(math.radians(pitch_c_deg))
    cy, sy = math.cos(math.radians(yaw_c_deg)), math.sin(math.radians(yaw_c_deg))
    cr, sr = math.cos(math.radians(roll_c_deg)), math.sin(math.radians(roll_c_deg))
    fwd = (cp * cy, cp * sy, sp)
    right = (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp)
    up = (-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp)
    return fwd, right, up


def carla_pinhole_intrinsics(width: int, height: int, fov_deg: float) -> List[List[float]]:
    """Exact 3x3 pinhole intrinsics matrix K for a CARLA `sensor.camera.rgb` (square pixels, horizontal FOV)."""
    w, h = float(width), float(height)
    if w <= 0.0 or h <= 0.0 or not (0.0 < float(fov_deg) < 180.0):
        raise ValueError(f"invalid camera intrinsics: width={width}, height={height}, fov_deg={fov_deg}")
    f = w / (2.0 * math.tan(math.radians(float(fov_deg)) * 0.5))
    return [
        [f, 0.0, w * 0.5],
        [0.0, f, h * 0.5],
        [0.0, 0.0, 1.0],
    ]


def carla_cam_extrinsics_to_ref(
    x_c: float,
    y_c: float,
    z_c: float,
    pitch_c_deg: float = 0.0,
    yaw_c_deg: float = 0.0,
    roll_c_deg: float = 0.0,
    *,
    ref_height_m: float = 0.0,
) -> List[List[float]]:
    """Build 4x4 `T_ref_from_camera` mapping OpenCV optical frame (X-right, Y-down, Z-forward)
    into right-handed ego FLU frame (X-forward, Y-left, Z-up) whose origin is at `z = ref_height_m`.

    - Pass `ref_height_m = 0.0` for `base_link` (road-level frame used by VisionPilot ground projection).
    - Pass `ref_height_m = RL.AE_EGO_HEIGHT_M` (2.05 m) for KITScenes / AutoE2E roof reference frame.
    """
    fwd_c, right_c, up_c = _carla_basis_vectors(pitch_c_deg, yaw_c_deg, roll_c_deg)
    # Mirror Y axis (CARLA LH -> FLU RH) and map optical axes (X=right, Y=-up, Z=fwd)
    x_cam = (right_c[0], -right_c[1], right_c[2])
    y_cam = (-up_c[0], up_c[1], -up_c[2])
    z_cam = (fwd_c[0], -fwd_c[1], fwd_c[2])
    tx, ty, tz = float(x_c), -float(y_c), float(z_c) - float(ref_height_m)
    return [
        [x_cam[0], y_cam[0], z_cam[0], tx],
        [x_cam[1], y_cam[1], z_cam[1], ty],
        [x_cam[2], y_cam[2], z_cam[2], tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


# --------------------------------------------------------------------------- OpenDRIVE 1.4 Geometry Primitives
@dataclass(frozen=True)
class _Poly3Seg:
    s: float
    a: float
    b: float
    c: float
    d: float


def _eval_poly3_list(segs: Sequence[_Poly3Seg], s_val: float) -> float:
    if not segs:
        return 0.0
    chosen = segs[0]
    for seg in segs:
        if seg.s <= s_val + 1e-9:
            chosen = seg
        else:
            break
    ds = max(0.0, s_val - chosen.s)
    return chosen.a + ds * (chosen.b + ds * (chosen.c + ds * chosen.d))


@dataclass(frozen=True)
class _PlanGeom:
    s: float
    x: float
    y: float
    hdg: float
    length: float
    kind: str  # line | arc | spiral | poly3 | paramPoly3
    params: Tuple[float, ...]
    prange_norm: bool = False


def _integrate_spiral(hdg0: float, c0: float, c1: float, length: float, ds: float) -> Tuple[float, float, float]:
    if ds <= 0.0 or length <= 1e-12:
        return (0.0, 0.0, hdg0)
    dc = (c1 - c0) / length
    n_sub = max(1, int(math.ceil(ds / 4.0)))
    step = ds / n_sub
    lx, ly = 0.0, 0.0
    for k in range(n_sub):
        u0 = k * step
        sx, sy = 0.0, 0.0
        for node, w in zip(_GL8_NODES, _GL8_WEIGHTS):
            u = u0 + node * step
            ang = hdg0 + c0 * u + 0.5 * dc * u * u
            sx += w * math.cos(ang)
            sy += w * math.sin(ang)
        lx += sx * step
        ly += sy * step
    hdg = hdg0 + c0 * ds + 0.5 * dc * ds * ds
    return (lx, ly, hdg)


def _eval_plan_geom(g: _PlanGeom, s_val: float) -> Tuple[float, float, float]:
    ds = max(0.0, min(g.length, s_val - g.s))
    if g.kind == "line":
        return (g.x + ds * math.cos(g.hdg), g.y + ds * math.sin(g.hdg), g.hdg)
    if g.kind == "arc":
        curv = g.params[0]
        if abs(curv) < 1e-12:
            return (g.x + ds * math.cos(g.hdg), g.y + ds * math.sin(g.hdg), g.hdg)
        hdg = g.hdg + curv * ds
        r = 1.0 / curv
        return (
            g.x + r * (math.sin(hdg) - math.sin(g.hdg)),
            g.y + r * (math.cos(g.hdg) - math.cos(hdg)),
            hdg,
        )
    if g.kind == "spiral":
        c0, c1 = g.params[0], g.params[1]
        dx, dy, hdg = _integrate_spiral(g.hdg, c0, c1, g.length, ds)
        return (g.x + dx, g.y + dy, hdg)
    if g.kind == "poly3":
        a, b, c, d = g.params
        u = ds
        v = a + u * (b + u * (c + u * d))
        dv = b + u * (2.0 * c + 3.0 * u * d)
        ch, sh = math.cos(g.hdg), math.sin(g.hdg)
        return (g.x + ch * u - sh * v, g.y + sh * u + ch * v, g.hdg + math.atan2(dv, 1.0))
    if g.kind == "paramPoly3":
        aU, bU, cU, dU, aV, bV, cV, dV = g.params
        p = (ds / g.length) if (g.prange_norm and g.length > 1e-12) else ds
        u = aU + p * (bU + p * (cU + p * dU))
        v = aV + p * (bV + p * (cV + p * dV))
        du = bU + p * (2.0 * cU + 3.0 * p * dU)
        dv = bV + p * (2.0 * cV + 3.0 * p * dV)
        ch, sh = math.cos(g.hdg), math.sin(g.hdg)
        ang = math.atan2(dv, du) if (abs(du) > 1e-12 or abs(dv) > 1e-12) else 0.0
        return (g.x + ch * u - sh * v, g.y + sh * u + ch * v, g.hdg + ang)
    return (g.x + ds * math.cos(g.hdg), g.y + ds * math.sin(g.hdg), g.hdg)


def _eval_plan_view(geoms: Sequence[_PlanGeom], s_val: float) -> Tuple[float, float, float]:
    # Binary search active geometry segment
    lo, hi = 0, len(geoms) - 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if geoms[mid].s <= s_val + 1e-9:
            lo = mid
        else:
            hi = mid - 1
    return _eval_plan_geom(geoms[lo], s_val)


@dataclass(frozen=True)
class _RoadMarkSeg:
    s_offset: float
    mark_type: str
    color: str


def _active_road_mark(marks: Sequence[_RoadMarkSeg], ds_sec: float) -> Tuple[str, str]:
    if not marks:
        return ("none", "")
    chosen = marks[0]
    for m in marks:
        if m.s_offset <= ds_sec + 1e-9:
            chosen = m
        else:
            break
    return (chosen.mark_type, chosen.color)


@dataclass
class LaneStrip:
    """Subdivided world-space lane geometry chunk (in right-handed FLU / OpenDRIVE coordinates)."""
    road_id: int
    junction_id: int
    lane_id: int
    lane_type: str
    travel_dir: int  # +1 along +s, -1 along -s, 0 undirected/bidirectional
    heading_rad: float
    is_driving: bool
    is_outermost_driving: bool
    outer_mark: str
    outer_color: str
    polygon_xy: Any      # np.ndarray float32 (2*N, 2)
    centerline_xy: Any   # np.ndarray float32 (N, 2), oriented along travel direction when travel_dir != 0
    inner_xy: Any        # np.ndarray float32 (N, 2)
    outer_xy: Any        # np.ndarray float32 (N, 2)
    bbox: Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)
    packed_xy: Any = None  # np.ndarray float32 (3*N, 2): [inner, outer[::-1], centerline] for 1-shot transform
    n_pts: int = 0
    z_min: float = 0.0
    z_max: float = 0.0


@dataclass
class DividerStrip:
    """Road center divider line (`lane id == 0` roadMark) in world FLU / OpenDRIVE coordinates."""
    road_id: int
    mark_type: str
    color: str
    line_xy: Any  # np.ndarray float32 (N, 2)
    bbox: Tuple[float, float, float, float]
    z_min: float = 0.0
    z_max: float = 0.0


def _chunk_ranges(n_pts: int, max_pts: int = 14) -> List[Tuple[int, int]]:
    """Split point indices [0..n_pts-1] into overlapping contiguous chunks [a, b] (inclusive)."""
    if n_pts <= max_pts:
        return [(0, n_pts - 1)]
    out: List[Tuple[int, int]] = []
    i = 0
    step = max(2, max_pts - 1)
    while i < n_pts - 1:
        j = min(n_pts - 1, i + step)
        out.append((i, j))
        if j == n_pts - 1:
            break
        i = j
    return out


# --------------------------------------------------------------------------- Main Rasterizer
class OpenDriveRasterizer:
    """Spatial-indexed OpenDRIVE 1.4 map rasterizer for AutoE2E Reactive v1.0 (`[14, 450, 300]`, `[2, 450, 300]`)."""

    CELL_SIZE_M: float = 25.0

    def __init__(
        self,
        strips: List[LaneStrip],
        dividers: List[DividerStrip],
        *,
        stats: Optional[Dict[str, Any]] = None,
        height: int = AE_RASTER_H,
        width: int = AE_RASTER_W,
        res_m: float = AE_RASTER_RES_M,
        ego_row: float = AE_EGO_ROW,
        ego_col: float = AE_EGO_COL,
    ):
        if np is None:
            raise ImportError("OpenDriveRasterizer requires numpy")
        self.strips = strips
        self.dividers = dividers
        for st in self.strips:
            if st.packed_xy is None:
                st.n_pts = int(len(st.inner_xy))
                st.packed_xy = np.ascontiguousarray(
                    np.vstack([st.inner_xy, st.outer_xy[::-1], st.centerline_xy]),
                    dtype=np.float32,
                )
        self.stats: Dict[str, Any] = dict(stats or {})
        self.height = int(height)
        self.width = int(width)
        self.res_m = float(res_m)
        self.ego_row = float(ego_row)
        self.ego_col = float(ego_col)

        # Build spatial grid index for O(local strips) per-frame lookup
        self._strip_grid: Dict[Tuple[int, int], List[int]] = {}
        self._div_grid: Dict[Tuple[int, int], List[int]] = {}
        cs = self.CELL_SIZE_M
        for idx, st in enumerate(self.strips):
            x0, y0, x1, y1 = st.bbox
            gx0, gx1 = int(math.floor(x0 / cs)), int(math.floor(x1 / cs))
            gy0, gy1 = int(math.floor(y0 / cs)), int(math.floor(y1 / cs))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    self._strip_grid.setdefault((gx, gy), []).append(idx)
        for idx, dv in enumerate(self.dividers):
            x0, y0, x1, y1 = dv.bbox
            gx0, gx1 = int(math.floor(x0 / cs)), int(math.floor(x1 / cs))
            gy0, gy1 = int(math.floor(y0 / cs)), int(math.floor(y1 / cs))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    self._div_grid.setdefault((gx, gy), []).append(idx)

        self._seen_strip = np.zeros(len(self.strips), dtype=np.uint32)
        self._seen_div = np.zeros(len(self.dividers), dtype=np.uint32)
        self._query_seq: int = 0

        # Precompute ego-frame bounding corners (with 4 m padding so boundary polylines never clip)
        x_fwd_max = self.ego_row * self.res_m + 4.0
        x_fwd_min = (self.ego_row - self.height) * self.res_m - 4.0
        y_left_max = self.ego_col * self.res_m + 4.0
        y_left_min = (self.ego_col - self.width) * self.res_m - 4.0
        self._ego_corners = (
            (x_fwd_min, y_left_min),
            (x_fwd_min, y_left_max),
            (x_fwd_max, y_left_min),
            (x_fwd_max, y_left_max),
        )

        # Reusable scratch uint8 canvases for zero-alloc per-frame OpenCV drawing
        hw = (self.height, self.width)
        self._u8_ch0 = np.zeros(hw, dtype=np.uint8)
        self._u8_ch1 = np.zeros(hw, dtype=np.uint8)
        self._u8_ch2 = np.zeros(hw, dtype=np.uint8)
        self._u8_ch3 = np.zeros(hw, dtype=np.uint8)
        self._u8_ch4 = np.zeros(hw, dtype=np.uint8)
        self._u8_ch7 = np.zeros(hw, dtype=np.uint8)
        self._u8_ch8 = np.zeros(hw, dtype=np.uint8)
        self._u8_rm0 = np.zeros(hw, dtype=np.uint8)

    # ---- Constructors -----------------------------------------------------
    @classmethod
    def from_xodr(
        cls,
        xodr_path: str | Path,
        *,
        sample_step_line_m: float = 8.0,
        sample_step_curve_m: float = 1.5,
        **kwargs: Any,
    ) -> "OpenDriveRasterizer":
        """Parse an OpenDRIVE 1.4 `.xodr` file from disk."""
        t0 = time.monotonic()
        p = Path(xodr_path)
        xml_text = p.read_text(encoding="utf-8")
        obj = cls.from_xodr_string(
            xml_text,
            sample_step_line_m=sample_step_line_m,
            sample_step_curve_m=sample_step_curve_m,
            **kwargs,
        )
        obj.stats["source"] = str(p)
        obj.stats["parse_ms"] = round((time.monotonic() - t0) * 1e3, 2)
        return obj

    @classmethod
    def from_xodr_string(
        cls,
        xml_text: str,
        *,
        sample_step_line_m: float = 8.0,
        sample_step_curve_m: float = 1.5,
        **kwargs: Any,
    ) -> "OpenDriveRasterizer":
        """Parse an OpenDRIVE 1.4 XML string."""
        if np is None:
            raise ImportError("OpenDriveRasterizer requires numpy")
        t0 = time.monotonic()
        root = ET.fromstring(xml_text)

        strips: List[LaneStrip] = []
        dividers: List[DividerStrip] = []
        road_count = 0
        lane_count = 0
        driving_lane_count = 0
        geom_counts: Dict[str, int] = {}

        for road_el in root.findall("road"):
            road_count += 1
            road_id = int(road_el.attrib.get("id", "0"))
            junction_id = int(road_el.attrib.get("junction", "-1"))
            road_len = float(road_el.attrib.get("length", "0.0"))
            rule_lht = (road_el.attrib.get("rule", "RHT").upper() == "LHT")
            if road_len <= 1e-4:
                continue

            # 1) Parse <planView> geometries
            pv = road_el.find("planView")
            if pv is None:
                continue
            geoms: List[_PlanGeom] = []
            for g_el in pv.findall("geometry"):
                gs = float(g_el.attrib.get("s", "0.0"))
                gx = float(g_el.attrib.get("x", "0.0"))
                gy = float(g_el.attrib.get("y", "0.0"))
                ghdg = float(g_el.attrib.get("hdg", "0.0"))
                glen = float(g_el.attrib.get("length", "0.0"))
                if glen <= 1e-6:
                    continue
                child = next(iter(g_el), None)
                kind = child.tag if child is not None else "line"
                geom_counts[kind] = geom_counts.get(kind, 0) + 1
                if kind == "line":
                    params: Tuple[float, ...] = ()
                    prange_norm = False
                elif kind == "arc":
                    params = (float(child.attrib.get("curvature", "0.0")),)
                    prange_norm = False
                elif kind == "spiral":
                    params = (
                        float(child.attrib.get("curvStart", "0.0")),
                        float(child.attrib.get("curvEnd", "0.0")),
                    )
                    prange_norm = False
                elif kind == "poly3":
                    params = (
                        float(child.attrib.get("a", "0.0")),
                        float(child.attrib.get("b", "0.0")),
                        float(child.attrib.get("c", "0.0")),
                        float(child.attrib.get("d", "0.0")),
                    )
                    prange_norm = False
                elif kind == "paramPoly3":
                    params = (
                        float(child.attrib.get("aU", "0.0")),
                        float(child.attrib.get("bU", "0.0")),
                        float(child.attrib.get("cU", "0.0")),
                        float(child.attrib.get("dU", "0.0")),
                        float(child.attrib.get("aV", "0.0")),
                        float(child.attrib.get("bV", "0.0")),
                        float(child.attrib.get("cV", "0.0")),
                        float(child.attrib.get("dV", "0.0")),
                    )
                    prange_norm = (child.attrib.get("pRange", "normalized").lower() == "normalized")
                else:
                    kind = "line"
                    params = ()
                    prange_norm = False
                geoms.append(_PlanGeom(gs, gx, gy, ghdg, glen, kind, params, prange_norm))
            if not geoms:
                continue
            geoms.sort(key=lambda g: g.s)

            # 1b) Parse optional <elevationProfile> so elevated overpasses can be filtered by ego_z
            elev_segs: List[_Poly3Seg] = []
            ep_el = road_el.find("elevationProfile")
            if ep_el is not None:
                elev_segs = sorted(
                    (
                        _Poly3Seg(
                            float(ev.attrib.get("s", "0.0")),
                            float(ev.attrib.get("a", "0.0")),
                            float(ev.attrib.get("b", "0.0")),
                            float(ev.attrib.get("c", "0.0")),
                            float(ev.attrib.get("d", "0.0")),
                        )
                        for ev in ep_el.findall("elevation")
                    ),
                    key=lambda x: x.s,
                )

            # 2) Parse <lanes>: <laneOffset> + <laneSection>
            lanes_el = road_el.find("lanes")
            if lanes_el is None:
                continue
            lane_offsets = sorted(
                (
                    _Poly3Seg(
                        float(lo.attrib.get("s", "0.0")),
                        float(lo.attrib.get("a", "0.0")),
                        float(lo.attrib.get("b", "0.0")),
                        float(lo.attrib.get("c", "0.0")),
                        float(lo.attrib.get("d", "0.0")),
                    )
                    for lo in lanes_el.findall("laneOffset")
                ),
                key=lambda x: x.s,
            )

            has_curved_offset = any(
                abs(lo.b) > 1e-6 or abs(lo.c) > 1e-6 or abs(lo.d) > 1e-6 for lo in lane_offsets
            )
            sec_els = sorted(lanes_el.findall("laneSection"), key=lambda el: float(el.attrib.get("s", "0.0")))
            for sec_idx, sec_el in enumerate(sec_els):
                s_start = float(sec_el.attrib.get("s", "0.0"))
                s_end = (
                    float(sec_els[sec_idx + 1].attrib.get("s", str(road_len)))
                    if sec_idx + 1 < len(sec_els)
                    else road_len
                )
                s_end = min(road_len, max(s_start, s_end))
                if s_end - s_start < 0.05:
                    continue

                # Build sample s values honoring geometry transitions and curve density
                s_vals: List[float] = [s_start]
                for g in geoms:
                    g_a = max(s_start, g.s)
                    g_b = min(s_end, g.s + g.length)
                    if g_b <= g_a + 1e-6:
                        continue
                    step = (
                        sample_step_line_m
                        if (g.kind == "line" and not has_curved_offset)
                        else sample_step_curve_m
                    )
                    n_seg = max(1, int(math.ceil((g_b - g_a) / step)))
                    for k in range(1, n_seg + 1):
                        sv = g_a + (g_b - g_a) * (k / float(n_seg))
                        if sv > s_vals[-1] + 1e-4:
                            s_vals.append(sv)
                if s_end > s_vals[-1] + 1e-4:
                    s_vals.append(s_end)
                if len(s_vals) < 2:
                    continue

                # Evaluate reference line + laneOffset at each sample s
                ref_x: List[float] = []
                ref_y: List[float] = []
                ref_z: List[float] = []
                ref_hdg: List[float] = []
                norm_x: List[float] = []
                norm_y: List[float] = []
                t_center: List[float] = []
                for sv in s_vals:
                    rx, ry, hdg = _eval_plan_view(geoms, sv)
                    ref_x.append(rx)
                    ref_y.append(ry)
                    ref_z.append(_eval_poly3_list(elev_segs, sv) if elev_segs else 0.0)
                    ref_hdg.append(hdg)
                    norm_x.append(-math.sin(hdg))
                    norm_y.append(math.cos(hdg))
                    t_center.append(_eval_poly3_list(lane_offsets, sv))

                n_pts = len(s_vals)
                chunks = _chunk_ranges(n_pts, max_pts=14)

                # Center lane (id == 0) roadMarks
                center_el = sec_el.find("center")
                if center_el is not None:
                    for cl in center_el.findall("lane"):
                        marks = sorted(
                            (
                                _RoadMarkSeg(
                                    float(rm.attrib.get("sOffset", "0.0")),
                                    rm.attrib.get("type", "none").strip().lower(),
                                    rm.attrib.get("color", "").strip().lower(),
                                )
                                for rm in cl.findall("roadMark")
                            ),
                            key=lambda x: x.s_offset,
                        )
                        if not marks or all(m.mark_type == "none" for m in marks):
                            continue
                        c_pts = np.array(
                            [(ref_x[i] + t_center[i] * norm_x[i], ref_y[i] + t_center[i] * norm_y[i]) for i in range(n_pts)],
                            dtype=np.float32,
                        )
                        for a, b in chunks:
                            mid_ds = 0.5 * (s_vals[a] + s_vals[b]) - s_start
                            mtype, mcol = _active_road_mark(marks, mid_ds)
                            if mtype == "none":
                                continue
                            seg = c_pts[a:b + 1]
                            z_seg = ref_z[a:b + 1]
                            bbox = (
                                float(seg[:, 0].min()), float(seg[:, 1].min()),
                                float(seg[:, 0].max()), float(seg[:, 1].max()),
                            )
                            dividers.append(DividerStrip(
                                road_id, mtype, mcol, seg, bbox,
                                z_min=float(min(z_seg)), z_max=float(max(z_seg)),
                            ))

                # Helper to process left (sign=+1) and right (sign=-1) lane stacks
                for side_name, sign in (("left", 1.0), ("right", -1.0)):
                    side_el = sec_el.find(side_name)
                    if side_el is None:
                        continue
                    side_lanes = sorted(
                        side_el.findall("lane"),
                        key=lambda el: abs(int(el.attrib.get("id", "0"))),
                    )
                    # Identify outermost driving lane index on this side
                    driving_indices = [
                        idx_l for idx_l, el in enumerate(side_lanes)
                        if el.attrib.get("type", "").strip() in DRIVING_LANE_TYPES
                    ]
                    outermost_drv_idx = max(driving_indices) if driving_indices else -1

                    t_inner = list(t_center)
                    for idx_l, ln_el in enumerate(side_lanes):
                        lane_count += 1
                        lid = int(ln_el.attrib.get("id", "0"))
                        ltype = ln_el.attrib.get("type", "none").strip()
                        width_segs = sorted(
                            (
                                _Poly3Seg(
                                    float(w.attrib.get("sOffset", "0.0")),
                                    float(w.attrib.get("a", "0.0")),
                                    float(w.attrib.get("b", "0.0")),
                                    float(w.attrib.get("c", "0.0")),
                                    float(w.attrib.get("d", "0.0")),
                                )
                                for w in ln_el.findall("width")
                            ),
                            key=lambda x: x.s,
                        )
                        border_segs = sorted(
                            (
                                _Poly3Seg(
                                    float(bd.attrib.get("sOffset", "0.0")),
                                    float(bd.attrib.get("a", "0.0")),
                                    float(bd.attrib.get("b", "0.0")),
                                    float(bd.attrib.get("c", "0.0")),
                                    float(bd.attrib.get("d", "0.0")),
                                )
                                for bd in ln_el.findall("border")
                            ),
                            key=lambda x: x.s,
                        )
                        if width_segs:
                            t_outer = [
                                t_inner[i] + sign * max(0.0, _eval_poly3_list(width_segs, s_vals[i] - s_start))
                                for i in range(n_pts)
                            ]
                        elif border_segs:
                            t_outer = [
                                sign * _eval_poly3_list(border_segs, s_vals[i] - s_start)
                                for i in range(n_pts)
                            ]
                        else:
                            t_outer = list(t_inner)

                        max_w = max(abs(t_outer[i] - t_inner[i]) for i in range(n_pts))
                        is_drv = ltype in DRIVING_LANE_TYPES
                        is_keep = is_drv or (ltype in SHOULDER_LANE_TYPES) or (ltype in SIDEWALK_LANE_TYPES)
                        if not is_keep or max_w < 0.05:
                            t_inner = t_outer
                            continue
                        if is_drv:
                            driving_lane_count += 1

                        # Parse travel direction (vectorLane hint > bidirectional > RHT/LHT rule)
                        travel_dir = 0
                        if ltype == "bidirectional":
                            travel_dir = 0
                        else:
                            vl = ln_el.find("./userData/vectorLane")
                            tdir_attr = vl.attrib.get("travelDir", "").strip().lower() if vl is not None else ""
                            if tdir_attr == "forward":
                                travel_dir = 1
                            elif tdir_attr == "backward":
                                travel_dir = -1
                            elif tdir_attr == "undirected":
                                travel_dir = 0
                            elif is_drv:
                                if rule_lht:
                                    travel_dir = 1 if lid > 0 else -1
                                else:
                                    travel_dir = 1 if lid < 0 else -1

                        marks = sorted(
                            (
                                _RoadMarkSeg(
                                    float(rm.attrib.get("sOffset", "0.0")),
                                    rm.attrib.get("type", "none").strip().lower(),
                                    rm.attrib.get("color", "").strip().lower(),
                                )
                                for rm in ln_el.findall("roadMark")
                            ),
                            key=lambda x: x.s_offset,
                        )

                        in_pts = np.empty((n_pts, 2), dtype=np.float32)
                        out_pts = np.empty((n_pts, 2), dtype=np.float32)
                        ctr_pts = np.empty((n_pts, 2), dtype=np.float32)
                        for i in range(n_pts):
                            rx, ry = ref_x[i], ref_y[i]
                            nx, ny = norm_x[i], norm_y[i]
                            ti, to = t_inner[i], t_outer[i]
                            tm = 0.5 * (ti + to)
                            in_pts[i, 0], in_pts[i, 1] = rx + ti * nx, ry + ti * ny
                            out_pts[i, 0], out_pts[i, 1] = rx + to * nx, ry + to * ny
                            ctr_pts[i, 0], ctr_pts[i, 1] = rx + tm * nx, ry + tm * ny

                        for a, b in chunks:
                            in_c = in_pts[a:b + 1]
                            out_c = out_pts[a:b + 1]
                            ctr_c = ctr_pts[a:b + 1]
                            if travel_dir < 0:
                                ctr_oriented = ctr_c[::-1].copy()
                            else:
                                ctr_oriented = ctr_c
                            # Compute chunk travel heading from oriented centerline endpoints
                            dx_h = float(ctr_oriented[-1, 0] - ctr_oriented[0, 0])
                            dy_h = float(ctr_oriented[-1, 1] - ctr_oriented[0, 1])
                            if dx_h * dx_h + dy_h * dy_h > 1e-6:
                                hdg_chunk = math.atan2(dy_h, dx_h)
                            else:
                                h_mid = ref_hdg[(a + b) // 2]
                                hdg_chunk = wrap_pi(h_mid + (math.pi if travel_dir < 0 else 0.0))

                            poly_c = np.vstack([in_c, out_c[::-1]])
                            mid_ds = 0.5 * (s_vals[a] + s_vals[b]) - s_start
                            mtype, mcol = _active_road_mark(marks, mid_ds)
                            bbox = (
                                float(poly_c[:, 0].min()), float(poly_c[:, 1].min()),
                                float(poly_c[:, 0].max()), float(poly_c[:, 1].max()),
                            )
                            z_seg = ref_z[a:b + 1]
                            strips.append(LaneStrip(
                                road_id=road_id,
                                junction_id=junction_id,
                                lane_id=lid,
                                lane_type=ltype,
                                travel_dir=travel_dir,
                                heading_rad=hdg_chunk,
                                is_driving=is_drv,
                                is_outermost_driving=(idx_l == outermost_drv_idx),
                                outer_mark=mtype,
                                outer_color=mcol,
                                polygon_xy=poly_c,
                                centerline_xy=ctr_oriented,
                                inner_xy=in_c,
                                outer_xy=out_c,
                                bbox=bbox,
                                z_min=float(min(z_seg)),
                                z_max=float(max(z_seg)),
                            ))

                        t_inner = t_outer

        stats = {
            "roads": road_count,
            "lanes": lane_count,
            "driving_lanes": driving_lane_count,
            "strips": len(strips),
            "dividers": len(dividers),
            "geom_types": geom_counts,
            "parse_ms": round((time.monotonic() - t0) * 1e3, 2),
        }
        return cls(strips, dividers, stats=stats, **kwargs)

    @classmethod
    def from_carla_map(cls, carla_map: Any, **kwargs: Any) -> "OpenDriveRasterizer":
        """Build rasterizer directly from a live `carla.Map` object.

        Prefers `carla_map.to_opendrive()` for full geometric & lane-mark fidelity, with a
        fallback to `carla_map.get_topology()` waypoint segments if `to_opendrive()` is unavailable.
        """
        if hasattr(carla_map, "to_opendrive"):
            xodr_xml = carla_map.to_opendrive()
            if isinstance(xodr_xml, str) and "<OpenDRIVE" in xodr_xml:
                obj = cls.from_xodr_string(xodr_xml, **kwargs)
                obj.stats["source"] = f"carla.Map:{getattr(carla_map, 'name', 'unknown')}"
                return obj
        # Fallback: sample topology segments directly via CARLA waypoints
        if np is None:
            raise ImportError("OpenDriveRasterizer requires numpy")
        t0 = time.monotonic()
        strips: List[LaneStrip] = []
        topo = carla_map.get_topology()
        for seg_idx, (wp_start, wp_end) in enumerate(topo):
            wps = [wp_start]
            cur = wp_start
            for _ in range(200):
                nxt = cur.next(2.0)
                if not nxt:
                    break
                cur = nxt[0]
                wps.append(cur)
                d_end = math.hypot(
                    cur.transform.location.x - wp_end.transform.location.x,
                    cur.transform.location.y - wp_end.transform.location.y,
                )
                if d_end < 2.2:
                    wps.append(wp_end)
                    break
            if len(wps) < 2:
                continue
            in_pts = []
            out_pts = []
            ctr_pts = []
            for wp in wps:
                loc = wp.transform.location
                yaw_deg = wp.transform.rotation.yaw
                xf, yf, _, yaw_flu, _, _ = carla_pose_to_flu(loc.x, loc.y, loc.z, yaw_deg)
                hw = 0.5 * float(getattr(wp, "lane_width", 3.5))
                nx, ny = -math.sin(yaw_flu), math.cos(yaw_flu)
                ctr_pts.append((xf, yf))
                in_pts.append((xf + hw * nx, yf + hw * ny))
                out_pts.append((xf - hw * nx, yf - hw * ny))
            in_a = np.array(in_pts, dtype=np.float32)
            out_a = np.array(out_pts, dtype=np.float32)
            ctr_a = np.array(ctr_pts, dtype=np.float32)
            for a, b in _chunk_ranges(len(wps), max_pts=14):
                ic, oc, cc = in_a[a:b + 1], out_a[a:b + 1], ctr_a[a:b + 1]
                poly = np.vstack([ic, oc[::-1]])
                hdg = math.atan2(float(cc[-1, 1] - cc[0, 1]), float(cc[-1, 0] - cc[0, 0]))
                bbox = (float(poly[:, 0].min()), float(poly[:, 1].min()),
                        float(poly[:, 0].max()), float(poly[:, 1].max()))
                strips.append(LaneStrip(
                    road_id=int(getattr(wp_start, "road_id", seg_idx)),
                    junction_id=-1,
                    lane_id=int(getattr(wp_start, "lane_id", -1)),
                    lane_type="driving",
                    travel_dir=1,
                    heading_rad=hdg,
                    is_driving=True,
                    is_outermost_driving=False,
                    outer_mark="solid",
                    outer_color="white",
                    polygon_xy=poly,
                    centerline_xy=cc,
                    inner_xy=ic,
                    outer_xy=oc,
                    bbox=bbox,
                ))
        return cls(
            strips, [],
            stats={"source": "carla.Map.topology", "strips": len(strips),
                   "parse_ms": round((time.monotonic() - t0) * 1e3, 2)},
            **kwargs,
        )

    # ---- Spatial Queries --------------------------------------------------
    def _query_bbox(self, xmin: float, ymin: float, xmax: float, ymax: float) -> Tuple[List[int], List[int]]:
        self._query_seq += 1
        q = self._query_seq
        if q >= 0xFFFFFFFE:
            self._seen_strip.fill(0)
            self._seen_div.fill(0)
            self._query_seq = 1
            q = 1
        cs = self.CELL_SIZE_M
        gx0, gx1 = int(math.floor(xmin / cs)), int(math.floor(xmax / cs))
        gy0, gy1 = int(math.floor(ymin / cs)), int(math.floor(ymax / cs))

        strip_ids: List[int] = []
        seen_s = self._seen_strip
        s_grid = self._strip_grid
        strips = self.strips
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                bucket = s_grid.get((gx, gy))
                if not bucket:
                    continue
                for idx in bucket:
                    if seen_s[idx] != q:
                        seen_s[idx] = q
                        bx0, by0, bx1, by1 = strips[idx].bbox
                        if bx1 >= xmin and bx0 <= xmax and by1 >= ymin and by0 <= ymax:
                            strip_ids.append(idx)

        div_ids: List[int] = []
        seen_d = self._seen_div
        d_grid = self._div_grid
        divs = self.dividers
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                bucket = d_grid.get((gx, gy))
                if not bucket:
                    continue
                for idx in bucket:
                    if seen_d[idx] != q:
                        seen_d[idx] = q
                        bx0, by0, bx1, by1 = divs[idx].bbox
                        if bx1 >= xmin and bx0 <= xmax and by1 >= ymin and by0 <= ymax:
                            div_ids.append(idx)
        return strip_ids, div_ids

    def nearest_driving_lane(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: Optional[float] = None,
        *,
        ego_z: Optional[float] = None,
        max_dz_m: float = 4.0,
        search_radius_m: float = 20.0,
    ) -> Optional[Dict[str, Any]]:
        """Find nearest driving lane centerline to `(ego_x, ego_y)` (world FLU).

        Returns dict with `distance_m`, `signed_cte_flu` (+left of ego), `heading_rad`,
        `road_id`, `lane_id`, `closest_xy`, or None if no driving lane is within `search_radius_m`.
        """
        strip_ids, _ = self._query_bbox(
            ego_x - search_radius_m, ego_y - search_radius_m,
            ego_x + search_radius_m, ego_y + search_radius_m,
        )
        best: Optional[Dict[str, Any]] = None
        best_cost = float("inf")
        px, py = float(ego_x), float(ego_y)
        for idx in strip_ids:
            st = self.strips[idx]
            if not st.is_driving:
                continue
            if ego_z is not None and (st.z_max < ego_z - max_dz_m or st.z_min > ego_z + max_dz_m):
                continue
            pts = st.centerline_xy
            # Closest point on polyline segments
            for i in range(len(pts) - 1):
                ax, ay = float(pts[i, 0]), float(pts[i, 1])
                bx, by = float(pts[i + 1, 0]), float(pts[i + 1, 1])
                vx, vy = bx - ax, by - ay
                l2 = vx * vx + vy * vy
                t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2)) if l2 > 1e-8 else 0.0
                cx, cy = ax + t * vx, ay + t * vy
                dist = math.hypot(cx - px, cy - py)
                hdg = math.atan2(vy, vx) if l2 > 1e-8 else st.heading_rad
                # Prefer same-direction lane when ego_yaw is provided
                ang_pen = 0.0
                if ego_yaw is not None and st.travel_dir != 0:
                    d_ang = abs(wrap_pi(hdg - ego_yaw))
                    if d_ang > 1.3:
                        ang_pen = 6.0  # penalize oncoming lane
                cost = dist + ang_pen
                if cost < best_cost:
                    best_cost = cost
                    if ego_yaw is not None:
                        c_e, s_e = math.cos(ego_yaw), math.sin(ego_yaw)
                        signed_cte = -s_e * (cx - px) + c_e * (cy - py)
                    else:
                        signed_cte = 0.0
                    best = {
                        "distance_m": dist,
                        "signed_cte_flu": signed_cte,
                        "heading_rad": hdg,
                        "road_id": st.road_id,
                        "lane_id": st.lane_id,
                        "closest_xy": (cx, cy),
                    }
        return best

    # ---- Per-Frame Rasterization ------------------------------------------
    def rasterize(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        route_world_xy: Optional[Sequence[Sequence[float]]] = None,
        *,
        ego_z: Optional[float] = None,
        max_dz_m: float = 4.0,
        route_width_m: float = 4.2,
    ) -> Tuple[Any, Any]:
        """Rasterize local OpenDRIVE road geometry & route into AutoE2E tensors:
          - `map_context`: float32 `[14, 450, 300]`
          - `route_mask`:  float32 `[2, 450, 300]`

        All coordinates `(ego_x, ego_y, ego_yaw, route_world_xy)` are in right-handed world FLU / OpenDRIVE.
        When `ego_z` is provided, grade-separated overpasses/underpasses outside `ego_z +/- max_dz_m` are excluded.
        """
        c = math.cos(ego_yaw)
        s = math.sin(ego_yaw)

        # World AABB of the ego raster footprint
        wx_min = wy_min = float("inf")
        wx_max = wy_max = float("-inf")
        for ex, ey in self._ego_corners:
            wx = ego_x + c * ex - s * ey
            wy = ego_y + s * ex + c * ey
            if wx < wx_min:
                wx_min = wx
            if wx > wx_max:
                wx_max = wx
            if wy < wy_min:
                wy_min = wy
            if wy > wy_max:
                wy_max = wy

        strip_ids, div_ids = self._query_bbox(wx_min, wy_min, wx_max, wy_max)
        if ego_z is not None:
            ez = float(ego_z)
            dz = float(max_dz_m)
            strip_ids = [i for i in strip_ids if not (self.strips[i].z_max < ez - dz or self.strips[i].z_min > ez + dz)]
            div_ids = [i for i in div_ids if not (self.dividers[i].z_max < ez - dz or self.dividers[i].z_min > ez + dz)]

        # Affine transform matrix: world FLU (wx, wy) -> raster pixel (col, row)
        #   col = ( s/res)*wx + (-c/res)*wy + b0
        #   row = (-c/res)*wx + (-s/res)*wy + b1
        inv_r = 1.0 / self.res_m
        a00, a01 = s * inv_r, -c * inv_r
        a10, a11 = -c * inv_r, -s * inv_r
        b0 = self.ego_col - (a00 * ego_x + a01 * ego_y)
        b1 = self.ego_row - (a10 * ego_x + a11 * ego_y)
        A_T = np.array([[a00, a10], [a01, a11]], dtype=np.float32)
        b_v = np.array([b0 + 0.5, b1 + 0.5], dtype=np.float32)

        if cv2 is not None:
            return self._rasterize_cv2(
                strip_ids, div_ids, ego_yaw, A_T, b_v, route_world_xy, route_width_m,
            )

        def _to_px(xy: Any) -> Any:
            return np.floor(xy @ A_T + b_v).astype(np.int32)

        return self._rasterize_numpy(
            strip_ids, div_ids, ego_yaw, _to_px, route_world_xy, route_width_m,
        )

    def _rasterize_cv2(
        self,
        strip_ids: Sequence[int],
        div_ids: Sequence[int],
        ego_yaw: float,
        A_T: Any,
        b_v: Any,
        route_world_xy: Optional[Sequence[Sequence[float]]],
        route_width_m: float,
    ) -> Tuple[Any, Any]:
        u0 = self._u8_ch0; u0.fill(0)
        u1 = self._u8_ch1; u1.fill(0)
        u2 = self._u8_ch2; u2.fill(0)
        u3 = self._u8_ch3; u3.fill(0)
        u4 = self._u8_ch4; u4.fill(0)
        u7 = self._u8_ch7; u7.fill(0)
        u8 = self._u8_ch8; u8.fill(0)
        ur = self._u8_rm0; ur.fill(0)

        drv_polys: List[Any] = []
        bound_lines: List[Any] = []
        ctr_lines: List[Any] = []
        solid_lines: List[Any] = []
        edge_lines: List[Any] = []
        buckets_v7: Dict[int, List[Any]] = {}
        buckets_v8: Dict[int, List[Any]] = {}

        # Batch-transform ALL local vertices in ONE vectorized float32 matmul (~0.08 ms)
        strips = self.strips
        divs = self.dividers
        batch_arrays: List[Any] = []
        strip_meta: List[Tuple[int, LaneStrip, int]] = []  # (offset, strip, kind: 0=drv,1=sh,2=sw)
        div_meta: List[Tuple[int, DividerStrip, int]] = []
        off = 0
        for idx in strip_ids:
            st = strips[idx]
            if st.is_driving:
                arr = st.packed_xy
                batch_arrays.append(arr)
                strip_meta.append((off, st, 0))
                off += len(arr)
            elif st.lane_type in SHOULDER_LANE_TYPES:
                arr = st.outer_xy
                batch_arrays.append(arr)
                strip_meta.append((off, st, 1))
                off += len(arr)
            elif st.lane_type in SIDEWALK_LANE_TYPES:
                arr = st.inner_xy
                batch_arrays.append(arr)
                strip_meta.append((off, st, 2))
                off += len(arr)
        for idx in div_ids:
            dv = divs[idx]
            arr = dv.line_xy
            batch_arrays.append(arr)
            div_meta.append((off, dv, len(arr)))
            off += len(arr)

        if batch_arrays:
            all_xy = np.concatenate(batch_arrays, axis=0)
            all_px = np.floor(all_xy @ A_T + b_v).astype(np.int32)
            for s_off, st, kind in strip_meta:
                if kind == 0:
                    n = st.n_pts
                    poly_px = all_px[s_off : s_off + 2 * n]
                    in_px = all_px[s_off : s_off + n]
                    out_px = all_px[s_off + n : s_off + 2 * n]
                    ctr_px = all_px[s_off + 2 * n : s_off + 3 * n]
                    drv_polys.append(poly_px)
                    bound_lines.append(in_px)
                    bound_lines.append(out_px)
                    ctr_lines.append(ctr_px)
                    if st.is_outermost_driving or st.outer_mark in SOLID_MARK_TYPES:
                        solid_lines.append(out_px)
                    if st.outer_mark in BROKEN_MARK_TYPES:
                        ctr_lines.append(out_px)
                    if st.outer_mark == "curb":
                        edge_lines.append(out_px)
                    if st.travel_dir != 0:
                        dyaw = st.heading_rad - ego_yaw
                        v7 = max(1, min(255, int(round(63.0 * 0.5 * (math.sin(dyaw) + 1.0))) * 4))
                        v8 = max(1, min(255, int(round(63.0 * 0.5 * (math.cos(dyaw) + 1.0))) * 4))
                        if v7 == 252:
                            v7 = 255
                        if v8 == 252:
                            v8 = 255
                    else:
                        v7, v8 = 128, 128
                    buckets_v7.setdefault(v7, []).append(poly_px)
                    buckets_v8.setdefault(v8, []).append(poly_px)
                elif kind == 1:
                    out_px = all_px[s_off : s_off + st.n_pts]
                    edge_lines.append(out_px)
                    if st.outer_mark in SOLID_MARK_TYPES:
                        solid_lines.append(out_px)
                else:
                    edge_lines.append(all_px[s_off : s_off + st.n_pts])
            for d_off, dv, d_len in div_meta:
                lpx = all_px[d_off : d_off + d_len]
                bound_lines.append(lpx)
                if dv.mark_type in SOLID_MARK_TYPES or dv.color == "yellow":
                    solid_lines.append(lpx)
                elif dv.mark_type in BROKEN_MARK_TYPES:
                    ctr_lines.append(lpx)

        if drv_polys:
            cv2.fillPoly(u0, drv_polys, 255)
        for v7, polys in buckets_v7.items():
            cv2.fillPoly(u7, polys, v7)
        for v8, polys in buckets_v8.items():
            cv2.fillPoly(u8, polys, v8)
        if bound_lines:
            cv2.polylines(u1, bound_lines, False, 255, thickness=2, lineType=cv2.LINE_8)
        if ctr_lines:
            cv2.polylines(u2, ctr_lines, False, 255, thickness=2, lineType=cv2.LINE_8)
        if solid_lines:
            cv2.polylines(u3, solid_lines, False, 255, thickness=2, lineType=cv2.LINE_8)
        if edge_lines:
            cv2.polylines(u4, edge_lines, False, 255, thickness=2, lineType=cv2.LINE_8)

        if route_world_xy is not None and len(route_world_xy) >= 2:
            r_arr = np.asarray(route_world_xy, dtype=np.float32)
            if r_arr.ndim == 2 and r_arr.shape[1] >= 2:
                r_px = np.floor(r_arr[:, :2] @ A_T + b_v).astype(np.int32)
                thick = max(2, int(round(route_width_m / self.res_m)))
                cv2.polylines(ur, [r_px], False, 255, thickness=thick, lineType=cv2.LINE_8)

        mc = np.zeros((14, self.height, self.width), dtype=np.float32)
        rm = np.zeros((2, self.height, self.width), dtype=np.float32)
        inv255 = np.float32(1.0 / 255.0)
        np.multiply(u0, inv255, out=mc[0], casting="unsafe")
        np.multiply(u1, inv255, out=mc[1], casting="unsafe")
        np.multiply(u2, inv255, out=mc[2], casting="unsafe")
        np.multiply(u3, inv255, out=mc[3], casting="unsafe")
        np.multiply(u4, inv255, out=mc[4], casting="unsafe")
        np.multiply(u7, inv255, out=mc[7], casting="unsafe")
        np.multiply(u8, inv255, out=mc[8], casting="unsafe")
        mc[9] = mc[0]
        mc[10].fill(1.0)  # global map_valid = 1.0
        np.multiply(ur, inv255, out=rm[0], casting="unsafe")
        return mc, rm

    def _rasterize_numpy(
        self,
        strip_ids: Sequence[int],
        div_ids: Sequence[int],
        ego_yaw: float,
        to_px: Any,
        route_world_xy: Optional[Sequence[Sequence[float]]],
        route_width_m: float,
    ) -> Tuple[Any, Any]:
        """Pure-NumPy fallback when OpenCV (`cv2`) is unavailable."""
        H, W = self.height, self.width
        mc = np.zeros((14, H, W), dtype=np.float32)
        rm = np.zeros((2, H, W), dtype=np.float32)

        def _draw_poly_line(buf: Any, pts: Any, val: float = 1.0, rad: int = 1) -> None:
            for i in range(len(pts) - 1):
                c0, r0 = int(pts[i, 0]), int(pts[i, 1])
                c1, r1 = int(pts[i + 1, 0]), int(pts[i + 1, 1])
                n = max(abs(c1 - c0), abs(r1 - r0), 1)
                cs = np.rint(np.linspace(c0, c1, n + 1)).astype(np.int32)
                rs = np.rint(np.linspace(r0, r1, n + 1)).astype(np.int32)
                ok = (rs >= 0) & (rs < H) & (cs >= 0) & (cs < W)
                rs, cs = rs[ok], cs[ok]
                for dr in range(-rad, rad + 1):
                    for dc in range(-rad, rad + 1):
                        rr = np.clip(rs + dr, 0, H - 1)
                        cc = np.clip(cs + dc, 0, W - 1)
                        buf[rr, cc] = val

        strips = self.strips
        for idx in strip_ids:
            st = strips[idx]
            if st.is_driving:
                in_px = to_px(st.inner_xy)
                out_px = to_px(st.outer_xy)
                ctr_px = to_px(st.centerline_xy)
                dyaw = st.heading_rad - ego_yaw
                v7 = 0.5 * (math.sin(dyaw) + 1.0) if st.travel_dir != 0 else 0.5
                v8 = 0.5 * (math.cos(dyaw) + 1.0) if st.travel_dir != 0 else 0.5
                # Paint driving strip across width by interpolating inner -> outer
                for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                    mid = np.rint((1.0 - frac) * in_px + frac * out_px).astype(np.int32)
                    _draw_poly_line(mc[0], mid, 1.0, rad=2)
                    _draw_poly_line(mc[7], mid, v7, rad=2)
                    _draw_poly_line(mc[8], mid, v8, rad=2)
                _draw_poly_line(mc[1], in_px, 1.0, rad=0)
                _draw_poly_line(mc[1], out_px, 1.0, rad=0)
                _draw_poly_line(mc[2], ctr_px, 1.0, rad=0)
                if st.is_outermost_driving or st.outer_mark in SOLID_MARK_TYPES:
                    _draw_poly_line(mc[3], out_px, 1.0, rad=0)
            elif st.lane_type in SHOULDER_LANE_TYPES:
                _draw_poly_line(mc[4], to_px(st.outer_xy), 1.0, rad=0)
            elif st.lane_type in SIDEWALK_LANE_TYPES:
                _draw_poly_line(mc[4], to_px(st.inner_xy), 1.0, rad=0)
        for idx in div_ids:
            dv = self.dividers[idx]
            lpx = to_px(dv.line_xy)
            _draw_poly_line(mc[1], lpx, 1.0, rad=0)
            if dv.mark_type in SOLID_MARK_TYPES or dv.color == "yellow":
                _draw_poly_line(mc[3], lpx, 1.0, rad=0)
        if route_world_xy is not None and len(route_world_xy) >= 2:
            r_px = to_px(np.asarray(route_world_xy, dtype=np.float32)[:, :2])
            rad = max(1, int(round(0.5 * route_width_m / self.res_m)))
            _draw_poly_line(rm[0], r_px, 1.0, rad=rad)
        mc[9] = mc[0]
        mc[10].fill(1.0)
        return mc, rm

    def rasterize_from_carla_pose(
        self,
        x_c: float,
        y_c: float,
        yaw_c_deg: float,
        route_carla_xy: Optional[Sequence[Sequence[float]]] = None,
        *,
        route_width_m: float = 4.2,
    ) -> Tuple[Any, Any]:
        """Convenience wrapper accepting CARLA left-handed `(x_c, y_c, yaw_c_deg)` & CARLA `(x, y)` route."""
        x_flu, y_flu, _, yaw_flu, _, _ = carla_pose_to_flu(x_c, y_c, 0.0, yaw_c_deg)
        route_flu = [(float(p[0]), -float(p[1])) for p in route_carla_xy] if route_carla_xy else None
        return self.rasterize(x_flu, y_flu, yaw_flu, route_world_xy=route_flu, route_width_m=route_width_m)

    def sample_driving_poses(self, count: int = 16) -> List[Tuple[float, float, float]]:
        """Return deterministic valid `(x_flu, y_flu, yaw_flu)` poses on driving lanes (for tests & benchmarks)."""
        drv = [st for st in self.strips if st.is_driving and len(st.centerline_xy) >= 2]
        if not drv:
            return []
        stride = max(1, len(drv) // max(1, count))
        out: List[Tuple[float, float, float]] = []
        for i in range(0, len(drv), stride):
            st = drv[i]
            mid = st.centerline_xy[len(st.centerline_xy) // 2]
            out.append((float(mid[0]), float(mid[1]), float(st.heading_rad)))
            if len(out) >= count:
                break
        return out


# --------------------------------------------------------------------------- CLI Benchmark
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OpenDRIVE 1.4 -> AutoE2E map rasterizer benchmark")
    ap.add_argument("--xodr", required=True, help="Path to OpenDRIVE .xodr file")
    ap.add_argument("--benchmark", type=int, default=30, help="Number of ego poses to benchmark")
    args = ap.parse_args(argv)

    rast = OpenDriveRasterizer.from_xodr(args.xodr)
    poses = rast.sample_driving_poses(max(1, args.benchmark))
    times_ms: List[float] = []
    last_mc = None
    for x, y, yaw in poses:
        route = [(x + k * 2.0 * math.cos(yaw), y + k * 2.0 * math.sin(yaw)) for k in range(-4, 50)]
        t0 = time.monotonic()
        mc, rm = rast.rasterize(x, y, yaw, route_world_xy=route)
        times_ms.append((time.monotonic() - t0) * 1e3)
        last_mc = (mc, rm)
    times_ms.sort()
    mean_ms = sum(times_ms) / max(1, len(times_ms))
    p95_ms = times_ms[int(0.95 * (len(times_ms) - 1))] if times_ms else 0.0
    print(f"Loaded {args.xodr}: {rast.stats}")
    print(f"Benchmark ({len(times_ms)} frames, cv2={'ON' if cv2 is not None else 'OFF'}): "
          f"mean={mean_ms:.2f} ms, p95={p95_ms:.2f} ms, max={max(times_ms):.2f} ms")
    if last_mc is not None:
        mc, rm = last_mc
        print(f"Shapes: map_context={mc.shape} {mc.dtype}, route_mask={rm.shape} {rm.dtype}")
        print(f"Nonzero counts: ch0={int((mc[0]>0.5).sum())}, ch1={int((mc[1]>0.5).sum())}, "
              f"ch2={int((mc[2]>0.5).sum())}, ch3={int((mc[3]>0.5).sum())}, "
              f"ch8_same={int((mc[8]>0.85).sum())}, ch10_min={float(mc[10].min()):.1f}, "
              f"rm0={int((rm[0]>0.5).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
