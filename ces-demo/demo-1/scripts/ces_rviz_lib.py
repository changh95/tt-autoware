#!/usr/bin/env python3
"""ces_rviz_lib.py - Pure Python library for the QuietBox2 CES Split-Screen Autoware + RViz Demo.

Supports BOTH stdlib-only execution (bare host unit tests, config/RViz/mesh generation without numpy/cv2)
AND fast numpy/OpenCV rendering inside the Autoware ROS 2 Humble container.

Provides:
  1. Left/Right tiled RViz config generation (`vision_pilot.rviz` + `auto_e2e.rviz`) for 2560x1440,
     1920x1080, or any WxH display, including Qt 5 QMainWindow dock state serialization.
  2. Exact HTTP request/response adapters for:
       - `changh95/vision_pilot-p150@2c4e3c3` (unified 3-in-1 AutoSteer + AutoSpeed + AutoDrive)
       - `changh95/auto_e2e-p150@b272532` (Reactive v1.0 stateful 6-cam BEV + Lanelet2 + GRU planner)
     including a stdlib NPY/NPZ float32 encoder/decoder for AutoE2E `inputs`.
  3. Upstream VisionPilot-style post-processing: AutoSteer ground projection + 3-point RANSAC quadratic
     2 m corridor fitting, AutoSpeed CIPO L1/L2/L3 road projection & cut-in selection, AutoDrive bicycle-model
     steering wheel angle & presence-gated distance smoothing.
  4. AutoE2E visualization helpers: 6.4 s trajectory split (solid 0-5 s + faint 5-6.4 s), live ADE/FDE vs
     logged GT path, 14-ch Lanelet2 map_context + 2-ch route_mask raster -> 3D PointCloud2 decoding,
     6-camera surround mosaic + mini BEV inset.
  5. Shared 3D helpers: Catmull-Rom 30 Hz pose interpolation, flat corridor ribbons, PCL RGB PointCloud2
     packing, and Autoware Lexus COLLADA (.dae) vertex-clustering decimation adapted from `meteor_lib.py`.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - bare QuietBox2 host may lack numpy
    np = None

# --------------------------------------------------------------------------- constants
VP_NET_W, VP_NET_H = 1024, 512
VP_N_WAYPOINTS = 64
VP_D_MAX_M = 150.0
VP_CURV_SCALE = 0.21
VP_CIPO_PROB_MIN = 0.40
VP_WHEELBASE_M = 2.984
VP_STEERING_RATIO = 16.8

# AutoSpeed 2.0 class semantics (upstream VisionPilot longitudinal_fusion.cpp):
#   1 = CIPO Level 1 (direct in-path), 2 = Level 2 (adjacent / cut-in), 3 = Level 3 (other foreground)
VP_CLASS_NAMES = {0: "bg", 1: "L1 CIPO", 2: "L2 Cut-in", 3: "L3 Other"}
VP_CLASS_RGB = {0: (140, 140, 140), 1: (245, 55, 55), 2: (255, 165, 30), 3: (65, 175, 255)}

AE_CAMERAS = ("front", "front_left", "front_right", "rear_left", "rear", "rear_right")
AE_MOSAIC_LAYOUT = (("front_left", "front", "front_right"), ("rear_left", "rear", "rear_right"))
AE_MOSAIC_TITLES = {
    "front_left": "Front Left",
    "front": "Front (1024px)",
    "front_right": "Front Right",
    "rear_left": "Rear Left",
    "rear": "Rear",
    "rear_right": "Rear Right",
}
AE_COLUMNS = ("x", "y", "yaw", "speed", "accel", "curvature")
AE_RASTER_H, AE_RASTER_W = 450, 300
AE_RASTER_RES_M = 0.4
AE_EGO_ROW, AE_EGO_COL = 299.5, 149.5  # ego FLU: x = (299.5 - r)*0.4, y = (149.5 - c)*0.4
AE_EGO_HEIGHT_M = 2.05                 # KITScenes roof reference frame height above road

# 14-channel Lanelet2 map_context semantic palette (distinct readable dark-mode RViz colors)
AE_MAP_CHANNEL_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (30, 38, 52),     # drivable road surface (sleek dark slate)
    1: (48, 60, 82),     # lane areas / dividers
    2: (66, 82, 110),    # secondary lane bands
    3: (120, 150, 195),  # ego lane / solid edge highlight
    4: (250, 215, 70),   # road edge / curb
    5: (225, 85, 85),    # stop line
    6: (175, 190, 215),  # crosswalk
    7: (26, 33, 46),     # road corridor base
    8: (40, 50, 68),     # same-direction carriageway
    9: (22, 28, 38),     # road context
    # ch 10 is the all-ones `map_valid` scalar mask in KITScenes v3.5 shards -> intentionally skipped!
    11: (235, 140, 65),  # traffic sign / yield zone
    12: (210, 120, 210), # tram / rail / special
    13: (150, 160, 175), # misc road marking
}
# Paint order (lowest priority background -> highest priority markings); excludes ch 10 (map_valid mask).
AE_MAP_RENDER_ORDER: Tuple[int, ...] = (9, 7, 0, 8, 1, 2, 3, 4, 5, 6, 11, 12, 13)
AE_ROUTE_RGB = (255, 198, 45)


# --------------------------------------------------------------------------- stdlib linear algebra & geometry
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


def transform_matrix(translation: Sequence[float], quat_xyzw: Sequence[float]) -> List[List[float]]:
    R = quat_to_mat(*quat_xyzw)
    return [
        [R[0][0], R[0][1], R[0][2], float(translation[0])],
        [R[1][0], R[1][1], R[1][2], float(translation[1])],
        [R[2][0], R[2][1], R[2][2], float(translation[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def yaw_of(T: Sequence[Sequence[float]]) -> float:
    return math.atan2(float(T[1][0]), float(T[0][0]))


def invert_rigid_4x4(T: Sequence[Sequence[float]]) -> List[List[float]]:
    """Invert a 4x4 rigid transform [R t; 0 1]."""
    R = [[float(T[i][j]) for j in range(3)] for i in range(3)]
    t = [float(T[i][3]) for i in range(3)]
    Rt = [[R[j][i] for j in range(3)] for i in range(3)]
    it = [-(Rt[i][0] * t[0] + Rt[i][1] * t[1] + Rt[i][2] * t[2]) for i in range(3)]
    return [
        [Rt[0][0], Rt[0][1], Rt[0][2], it[0]],
        [Rt[1][0], Rt[1][1], Rt[1][2], it[1]],
        [Rt[2][0], Rt[2][1], Rt[2][2], it[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def transform_point(T: Sequence[Sequence[float]], pt: Sequence[float]) -> Tuple[float, float, float]:
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    return (
        float(T[0][0]) * x + float(T[0][1]) * y + float(T[0][2]) * z + float(T[0][3]),
        float(T[1][0]) * x + float(T[1][1]) * y + float(T[1][2]) * z + float(T[1][3]),
        float(T[2][0]) * x + float(T[2][1]) * y + float(T[2][2]) * z + float(T[2][3]),
    )


def scale_intrinsics(
    K: Sequence[Sequence[float]],
    sx: float,
    sy: Optional[float] = None,
) -> List[List[float]]:
    """Scale a 3x3 pinhole intrinsics matrix K when an image is resized by `(sx, sy)` (`new_w/orig_w, new_h/orig_h`).

    Guarantees exact projection invariance: `project(K_scaled, p) == (sx * u, sy * v)` and
    `pixel_to_ground(sx * u, sy * v, K_scaled, T) == pixel_to_ground(u, v, K, T)` to machine precision.
    """
    fx_s = float(sx)
    fy_s = fx_s if sy is None else float(sy)
    if fx_s <= 0.0 or fy_s <= 0.0:
        raise ValueError(f"intrinsics scale factors must be positive, got sx={fx_s}, sy={fy_s}")
    return [
        [float(K[0][0]) * fx_s, float(K[0][1]) * fx_s, float(K[0][2]) * fx_s],
        [float(K[1][0]) * fy_s, float(K[1][1]) * fy_s, float(K[1][2]) * fy_s],
        [float(K[2][0]),        float(K[2][1]),        float(K[2][2])],
    ]


def compute_downscaled_wh(width: int, height: int, max_width: int) -> Tuple[int, int]:
    """Compute aspect-ratio-preserving even `(infer_w, infer_h)` capped at `max_width` (no upscaling; <=0 disables)."""
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid image size: {w}x{h}")
    mw = int(max_width)
    if mw <= 0 or w <= mw:
        return (w, h)
    iw = max(2, mw & ~1)
    ih = max(2, int(round(h * (iw / float(w)) / 2.0)) * 2)
    return (iw, ih)


def project_points_pinhole(
    K: Sequence[Sequence[float]],
    T_base_from_cam: Sequence[Sequence[float]],
    pts_base: Sequence[Sequence[float]],
    min_z: float = 0.5,
) -> Tuple[List[Tuple[float, float]], List[bool]]:
    """Project 3D points in base_link -> pixel (u, v) and visibility mask."""
    T_cb = invert_rigid_4x4(T_base_from_cam)
    fx, s0, cx = float(K[0][0]), float(K[0][1]), float(K[0][2])
    fy, cy = float(K[1][1]), float(K[1][2])
    uvs: List[Tuple[float, float]] = []
    mask: List[bool] = []
    for p in pts_base:
        xc, yc, zc = transform_point(T_cb, p)
        ok = zc > min_z
        mask.append(ok)
        z = zc if ok else 1.0
        u = (fx * xc + s0 * yc) / z + cx
        v = (fy * yc) / z + cy
        uvs.append((u, v))
    return uvs, mask


def pixel_to_ground(
    u: float,
    v: float,
    K: Sequence[Sequence[float]],
    T_base_from_cam: Sequence[Sequence[float]],
    ground_z: float = 0.0,
) -> Optional[Tuple[float, float]]:
    """Intersect camera pixel ray (u, v) with horizontal road plane z = ground_z in base_link."""
    fx, fy = float(K[0][0]), float(K[1][1])
    cx, cy = float(K[0][2]), float(K[1][2])
    if abs(fx) < 1e-9 or abs(fy) < 1e-9:
        return None
    ray_cam = ((float(u) - cx) / fx, (float(v) - cy) / fy, 1.0)
    dx = float(T_base_from_cam[0][0]) * ray_cam[0] + float(T_base_from_cam[0][1]) * ray_cam[1] + float(T_base_from_cam[0][2]) * ray_cam[2]
    dy = float(T_base_from_cam[1][0]) * ray_cam[0] + float(T_base_from_cam[1][1]) * ray_cam[1] + float(T_base_from_cam[1][2]) * ray_cam[2]
    dz = float(T_base_from_cam[2][0]) * ray_cam[0] + float(T_base_from_cam[2][1]) * ray_cam[1] + float(T_base_from_cam[2][2]) * ray_cam[2]
    oz = float(T_base_from_cam[2][3])
    if dz >= -1e-6:  # ray points above or parallel to horizon
        return None
    t = (ground_z - oz) / dz
    if t <= 0.0:
        return None
    ox, oy = float(T_base_from_cam[0][3]), float(T_base_from_cam[1][3])
    return (ox + t * dx, oy + t * dy)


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


def densify_xy(points: Sequence[Sequence[float]], step: float = 0.5) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    if not points:
        return out
    for i in range(len(points) - 1):
        x0, y0 = float(points[i][0]), float(points[i][1])
        x1, y1 = float(points[i + 1][0]), float(points[i + 1][1])
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(dist / step)))
        for k in range(n):
            f = k / n
            out.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f))
    out.append((float(points[-1][0]), float(points[-1][1])))
    return out


def ribbon_triangles(points_xy: Sequence[Sequence[float]], width: float, z: float = 0.10) -> List[Tuple[float, float, float]]:
    """Flat corridor ribbon along polyline as TRIANGLE_LIST vertices (two triangles per segment)."""
    pts = densify_xy(points_xy, 0.5) if len(points_xy) > 1 else [(float(p[0]), float(p[1])) for p in points_xy]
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


def interp_poses_cubic(poses_xyy: Sequence[Sequence[float]], sub: int = 3) -> List[Tuple[float, float, float]]:
    """Catmull-Rom cubic Hermite spline through (x, y, yaw) keyframes -> sub-sampled smooth poses for RViz TF."""
    if sub < 1:
        raise ValueError(f"sub must be >= 1, got {sub}")
    n = len(poses_xyy)
    if n == 0:
        return []
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in poses_xyy]
    if sub == 1 or n < 2:
        return pts
    # Unwrap yaw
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
        m[i] = (0.5 * (q[i + 1][0] - q[i - 1][0]),
                0.5 * (q[i + 1][1] - q[i - 1][1]),
                0.5 * (q[i + 1][2] - q[i - 1][2]))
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


def pack_pcl_xyzrgb(xyzrgb: Sequence[Tuple[float, float, float, int, int, int]]) -> bytes:
    """Pack [(x, y, z, r, g, b), ...] into 16-byte PCL PointCloud2 records (float32 x,y,z + packed 0x00RRGGBB)."""
    buf = bytearray(len(xyzrgb) * 16)
    for i, (x, y, z, r, g, b) in enumerate(xyzrgb):
        rgb_u32 = ((int(r) & 0xFF) << 16) | ((int(g) & 0xFF) << 8) | (int(b) & 0xFF)
        struct.pack_into("<fffI", buf, i * 16, float(x), float(y), float(z), rgb_u32)
    return bytes(buf)


# --------------------------------------------------------------------------- stdlib NPY / NPZ float32 codec
def _flatten_floats(data: Any) -> Tuple[Any, Tuple[int, ...]]:
    if np is not None and isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data, dtype=np.float32)
        # Return zero-copy 1D ndarray so encode_npy_f32 takes the 0.4ms C-speed .tobytes() path
        # instead of boxing 2.16M floats into a Python list on every AutoE2E step!
        return arr.reshape(-1), tuple(int(d) for d in arr.shape)
    if not isinstance(data, (list, tuple)):
        return [float(data)], ()
    shape: List[int] = []
    cur: Any = data
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        cur = cur[0] if cur else None
    flat: List[float] = []

    def _walk(x: Any) -> None:
        if isinstance(x, (list, tuple)):
            for item in x:
                _walk(item)
        else:
            flat.append(float(x))

    _walk(data)
    return flat, tuple(shape)


def encode_npy_f32(values: Sequence[float], shape: Tuple[int, ...]) -> bytes:
    """Encode a contiguous little-endian float32 array in standard NumPy .npy v1.0 format (stdlib only)."""
    expected = 1
    for d in shape:
        expected *= int(d)
    if len(values) != expected:
        raise ValueError(f"values length {len(values)} does not match shape {shape} (expected {expected})")
    shape_str = f"({shape[0]},)" if len(shape) == 1 else str(tuple(int(d) for d in shape))
    hdr_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}".encode("latin1")
    # Total header length = 10 + len(hdr_dict) + pad + 1 ('\n'), padded to a multiple of 64 bytes.
    pad = (64 - ((10 + len(hdr_dict) + 1) % 64)) % 64
    hdr = hdr_dict + (b" " * pad) + b"\n"
    magic = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr))
    if np is not None and isinstance(values, np.ndarray):
        body = np.ascontiguousarray(values, dtype="<f4").tobytes()
    else:
        body = struct.pack(f"<{len(values)}f", *(float(v) for v in values))
    return magic + hdr + body


def decode_npy_f32(raw: bytes) -> Tuple[Tuple[int, ...], List[float]]:
    """Decode a little-endian float32 .npy v1.0/v2.0 buffer (stdlib only)."""
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not a .npy buffer")
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        off = 10
    elif major == 2:
        hlen = struct.unpack("<I", raw[8:12])[0]
        off = 12
    else:
        raise ValueError(f"unsupported npy major version {major}")
    hdr = raw[off:off + hlen].decode("latin1")
    m_shape = re.search(r"'shape'\s*:\s*\(([^)]*)\)", hdr)
    if not m_shape:
        raise ValueError(f"cannot parse shape from npy header: {hdr!r}")
    dims = tuple(int(x.strip()) for x in m_shape.group(1).split(",") if x.strip())
    if "'<f4'" not in hdr and "'=f4'" not in hdr:
        raise ValueError(f"expected float32 npy dtype, got header: {hdr!r}")
    payload = raw[off + hlen:]
    count = 1
    for d in dims:
        count *= d
    vals = list(struct.unpack(f"<{count}f", payload[:count * 4]))
    return dims, vals


def encode_npz_f32(arrays: Mapping[str, Tuple[Sequence[float], Tuple[int, ...]]]) -> bytes:
    """Encode named float32 arrays as a standard .npz archive (ZIP_DEFLATED level 1, stdlib only)."""
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for name, (vals, shape) in arrays.items():
            zf.writestr(f"{name}.npy", encode_npy_f32(vals, shape))
    return bio.getvalue()


def decode_npz_f32(raw: bytes) -> Dict[str, Tuple[Tuple[int, ...], List[float]]]:
    """Decode a .npz archive of float32 arrays -> {name: (shape, flat_values)}."""
    out: Dict[str, Tuple[Tuple[int, ...], List[float]]] = {}
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        for info in zf.infolist():
            key = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            out[key] = decode_npy_f32(zf.read(info.filename))
    return out


# --------------------------------------------------------------------------- VisionPilot adapters & fusion
def center_crop_homography(width: int, height: int, hfov_deg: float = 54.0, crop_fov_deg: float = 50.0) -> List[float]:
    """Exact 3x3 row-major homography matching `tt_visionpilot.host.prep.center_crop_homography`."""
    cw = int(round(width * crop_fov_deg / hfov_deg))
    ch = cw // 2
    x0 = (width - cw) // 2
    y0 = (height - ch) // 2
    sx, sy = VP_NET_W / float(cw), VP_NET_H / float(ch)
    return [sx, 0.0, -x0 * sx, 0.0, sy, -y0 * sy, 0.0, 0.0, 1.0]


def build_visionpilot_request(
    image_bytes: bytes,
    *,
    stream_id: str = "ces_vp",
    reset: bool = False,
    homography: Optional[Sequence[float]] = None,
    conf_threshold: float = 0.6,
    iou_threshold: float = 0.45,
    camera: str = "front",
    prev_image_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Build exact `POST /predict` JSON body for `changh95/vision_pilot-p150@2c4e3c3` (`VP_NETWORK=all`).

    - Stream mode (default): one image (`camera="front"`) + `stream={"id": ..., "reset": ...}`.
      AutoDrive keeps the previous backbone feature on-chip (`ready=False` on frame 0, `True` thereafter).
    - Pair mode (`prev_image_bytes` given): two images (`prev`, `curr`), stateless.
    """
    if prev_image_bytes is not None:
        images = [
            {"camera": "prev", "data": base64.b64encode(prev_image_bytes).decode("ascii")},
            {"camera": "curr", "data": base64.b64encode(image_bytes).decode("ascii")},
        ]
    else:
        images = [{"camera": camera, "data": base64.b64encode(image_bytes).decode("ascii")}]
    req: Dict[str, Any] = {
        "images": images,
        "params": {"conf_threshold": float(conf_threshold), "iou_threshold": float(iou_threshold)},
    }
    if prev_image_bytes is None:
        req["stream"] = {"id": str(stream_id), "reset": bool(reset)}
    if homography is not None:
        h_list = [float(v) for v in homography]
        if len(h_list) != 9 or not all(math.isfinite(v) for v in h_list):
            raise ValueError("homography must contain exactly 9 finite floats")
        req["homography"] = h_list
    return req


def parse_visionpilot_response(body: Mapping[str, Any]) -> Dict[str, Any]:
    """Parse `POST /predict` JSON response from unified `vision_pilot-p150`."""
    for sub in ("autosteer", "autospeed", "autodrive"):
        if not isinstance(body.get(sub), Mapping):
            raise ValueError(f"not a unified vision_pilot-p150 response: missing {sub!r} (keys={sorted(body)})")
    steer = body["autosteer"]
    speed = body["autospeed"]
    drive = body["autodrive"]
    xp = [float(v) for v in (steer.get("xp") or [])]
    hv = [float(v) for v in (steer.get("h_vector") or [])]
    if len(xp) != VP_N_WAYPOINTS or len(hv) != VP_N_WAYPOINTS:
        raise ValueError(f"autosteer expected 64 waypoints, got xp={len(xp)}, h_vector={len(hv)}")
    dets: List[Dict[str, Any]] = []
    for d in speed.get("detections") or []:
        dets.append({
            "class_id": int(d.get("class_id", 0)),
            "score": float(d.get("score", 0.0)),
            "box_xyxy": [float(v) for v in d["box_xyxy"][:4]],
            "box_xyxy_input": [float(v) for v in (d.get("box_xyxy_input") or d["box_xyxy"])[:4]],
            "class_prob": [float(v) for v in (d.get("class_prob") or [])],
        })
    ready = bool(drive.get("ready", drive.get("distance_m") is not None))
    geom = (body.get("meta") or {}).get("geometry") or (steer.get("meta") or {}).get("geometry") or {}
    return {
        "model": str(body.get("model", "vision_pilot-p150")),
        "frame_id": str(body.get("frame_id", "front")),
        "geometry": dict(geom),
        "autosteer": {"xp": xp, "h_vector": hv},
        "autospeed": {"detections": dets, "num_detections": int(speed.get("num_detections", len(dets)))},
        "autodrive": {
            "ready": ready,
            "dist_normalized": None if not ready else float(drive["dist_normalized"]),
            "distance_m": None if not ready else float(drive["distance_m"]),
            "curvature_raw": None if not ready else float(drive["curvature_raw"]),
            "curvature_per_m": None if not ready else float(drive["curvature_per_m"]),
            "flag_logit": None if not ready else float(drive["flag_logit"]),
            "flag_prob": None if not ready else float(drive["flag_prob"]),
        },
        "timing_ms": {k: float(v) for k, v in (body.get("timing_ms") or {}).items()},
        "meta": dict(body.get("meta") or {}),
    }


def _net_px_to_input_px(u_net: float, v_net: float, geometry: Optional[Mapping[str, Any]]) -> Tuple[float, float]:
    if not geometry:
        return u_net, v_net
    sx = float(geometry.get("scale_x", 1.0))
    sy = float(geometry.get("scale_y", 1.0))
    crop_top = float(geometry.get("crop_top", 0.0))
    return u_net * sx, v_net * sy + crop_top


def remap_visionpilot_response_to_display(
    resp: Mapping[str, Any],
    disp_wh: Tuple[int, int],
    *,
    infer_wh: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Map a parsed VisionPilot response inferred on a downscaled `(infer_w, infer_h)` copy
    back onto the full-resolution `(disp_w, disp_h)` HD display image coordinate frame.

    Scales `geometry` (`input_hw`, `scale_x`, `scale_y`, `crop_top`) and every AutoSpeed detection's
    `box_xyxy_input` by exact `(disp_w / infer_w, disp_h / infer_h)` without mutating `resp`, so
    `autosteer_waypoints_to_road`, `select_cipo`, and `render_vp_hf_panel` align to the exact pixel
    on the HD display image while yielding identical 3D road projections via `K_disp`.
    """
    disp_w, disp_h = int(disp_wh[0]), int(disp_wh[1])
    if disp_w <= 0 or disp_h <= 0:
        return dict(resp)
    geom = dict(resp.get("geometry") or {})
    if infer_wh is not None:
        inf_w, inf_h = int(infer_wh[0]), int(infer_wh[1])
    elif isinstance(geom.get("input_hw"), (list, tuple)) and len(geom["input_hw"]) >= 2:
        inf_h, inf_w = int(geom["input_hw"][0]), int(geom["input_hw"][1])
    else:
        return dict(resp)
    if inf_w <= 0 or inf_h <= 0 or (inf_w == disp_w and inf_h == disp_h):
        return dict(resp)

    ux = disp_w / float(inf_w)
    uy = disp_h / float(inf_h)
    has_geom = bool(geom)
    if has_geom:
        new_geom = dict(geom)
        new_geom["input_hw"] = [disp_h, disp_w]
        new_geom["scale_x"] = float(geom.get("scale_x", 1.0)) * ux
        new_geom["scale_y"] = float(geom.get("scale_y", 1.0)) * uy
        new_geom["crop_top"] = float(geom.get("crop_top", 0.0)) * uy
    else:
        new_geom = {
            "input_hw": [disp_h, disp_w],
            "scale_x": disp_w / float(VP_NET_W),
            "scale_y": disp_h / float(VP_NET_H),
            "crop_top": 0.0,
        }

    speed = resp.get("autospeed") or {}
    new_dets: List[Dict[str, Any]] = []
    for d in speed.get("detections") or []:
        nd = dict(d)
        box_in = d.get("box_xyxy_input")
        if box_in is not None and len(box_in) >= 4:
            if has_geom or box_in != d.get("box_xyxy"):
                bx_sx, bx_sy = ux, uy
            else:
                bx_sx, bx_sy = disp_w / float(VP_NET_W), disp_h / float(VP_NET_H)
            nd["box_xyxy_input"] = [
                float(box_in[0]) * bx_sx,
                float(box_in[1]) * bx_sy,
                float(box_in[2]) * bx_sx,
                float(box_in[3]) * bx_sy,
            ]
        new_dets.append(nd)

    out = dict(resp)
    out["geometry"] = new_geom
    out["autospeed"] = {
        **speed,
        "detections": new_dets,
    }
    meta = dict(resp.get("meta") or {})
    if meta:
        meta["geometry"] = dict(new_geom)
        meta["infer_wh"] = [inf_w, inf_h]
        meta["disp_wh"] = [disp_w, disp_h]
        out["meta"] = meta
    return out


def autosteer_waypoints_to_road(
    xp: Sequence[float],
    h_vector: Sequence[float],
    K: Sequence[Sequence[float]],
    T_base_from_cam: Sequence[Sequence[float]],
    *,
    geometry: Optional[Mapping[str, Any]] = None,
    h_threshold: float = 0.5,
    x_min_m: float = 0.5,
    x_max_m: float = 120.0,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Project valid AutoSteer 64 waypoints to both input image pixels and road-plane (x, y) in base_link.

    Follows upstream `LateralFusion::project_waypoints`:
      v_net = i * (512 - 1) / 63, u_net = xp[i] * 1024, mask h_vector[i] >= 0.5.
    """
    img_pts: List[Tuple[float, float]] = []
    road_pts: List[Tuple[float, float]] = []
    n = min(len(xp), len(h_vector))
    for i in range(n):
        if float(h_vector[i]) < h_threshold:
            continue
        u_net = float(xp[i]) * VP_NET_W
        v_net = float(i) * (VP_NET_H - 1.0) / max(1.0, float(n - 1))
        u_in, v_in = _net_px_to_input_px(u_net, v_net, geometry)
        img_pts.append((u_in, v_in))
        xy = pixel_to_ground(u_in, v_in, K, T_base_from_cam, ground_z=0.0)
        if xy is not None and x_min_m <= xy[0] <= x_max_m and abs(xy[1]) <= 40.0:
            road_pts.append(xy)
    return img_pts, road_pts


def _solve_3x3(A: List[List[float]], b: List[float]) -> Optional[Tuple[float, float, float]]:
    """Gaussian elimination with partial pivoting for 3x3 linear system."""
    M = [[A[i][0], A[i][1], A[i][2], b[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        for j in range(col, 4):
            M[col][j] /= div
        for r in range(3):
            if r != col:
                f = M[r][col]
                for j in range(col, 4):
                    M[r][j] -= f * M[col][j]
    return (M[0][3], M[1][3], M[2][3])


def _fit_quadratic_ls(pts_xy: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float, float]]:
    """Least-squares fit of y = a*x^2 + b*x + c."""
    s0 = float(len(pts_xy))
    if s0 < 3:
        return None
    s1 = s2 = s3 = s4 = 0.0
    sy = sxy = sx2y = 0.0
    for x, y in pts_xy:
        x2 = x * x
        s1 += x
        s2 += x2
        s3 += x2 * x
        s4 += x2 * x2
        sy += y
        sxy += x * y
        sx2y += x2 * y
    return _solve_3x3([[s4, s3, s2], [s3, s2, s1], [s2, s1, s0]], [sx2y, sxy, sy])


def fit_ransac_quadratic(
    pts_xy: Sequence[Tuple[float, float]],
    *,
    inlier_thresh_m: float = 0.20,
    iterations: int = 80,
    min_inliers: int = 12,
    max_abs_cte_m: float = 3.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Upstream VisionPilot RANSAC quadratic corridor fit: y = a*x^2 + b*x + c (in base_link).

    Parameters match upstream `LateralFusion::Config`: 0.20 m inlier threshold, 80 tries, >= 12 inliers, |CTE| <= 3 m.
    """
    pts = [(float(x), float(y)) for x, y in pts_xy]
    if len(pts) < 3:
        return {"valid": False, "inliers": 0, "centerline_xy": []}
    rng = random.Random(seed)
    best_inl: List[Tuple[float, float]] = []
    if len(pts) > 3:
        n = len(pts)
        for _ in range(iterations):
            sample = rng.sample(pts, 3)
            abc = _fit_quadratic_ls(sample)
            if abc is None:
                continue
            a, b, c = abc
            inl = [p for p in pts if abs(p[1] - (a * p[0] * p[0] + b * p[0] + c)) <= inlier_thresh_m]
            if len(inl) > len(best_inl):
                best_inl = inl
    fit_pts = best_inl if best_inl else pts
    if len(fit_pts) < min_inliers:
        return {"valid": False, "inliers": len(fit_pts), "centerline_xy": []}
    abc = _fit_quadratic_ls(fit_pts)
    if abc is None:
        return {"valid": False, "inliers": len(fit_pts), "centerline_xy": []}
    a, b, c = abc
    if abs(c) > max_abs_cte_m:
        return {"valid": False, "inliers": len(fit_pts), "cte_m": c, "centerline_xy": []}
    xs = [p[0] for p in fit_pts]
    x_min = max(1.0, min(xs))
    x_max = min(80.0, max(xs))
    yaw_rad = math.atan(b)
    curv = (2.0 * a) / ((1.0 + b * b) ** 1.5)
    n_samples = max(12, int((x_max - x_min) / 1.5) + 1)
    centerline: List[Tuple[float, float]] = []
    for k in range(n_samples):
        x = x_min + (x_max - x_min) * k / max(1, n_samples - 1)
        centerline.append((x, a * x * x + b * x + c))
    return {
        "valid": True,
        "a": a,
        "b": b,
        "c": c,
        "cte_m": c,
        "yaw_rad": yaw_rad,
        "curvature_per_m": curv,
        "inliers": len(fit_pts),
        "x_min_m": x_min,
        "x_max_m": x_max,
        "centerline_xy": centerline,
    }


def select_cipo(
    detections: Sequence[Mapping[str, Any]],
    K: Sequence[Sequence[float]],
    T_base_from_cam: Sequence[Sequence[float]],
    *,
    geometry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Project AutoSpeed detections to ground road plane & select primary CIPO (upstream `select_cipo`)."""
    enriched: List[Dict[str, Any]] = []
    best_l1: Optional[Dict[str, Any]] = None
    best_l2: Optional[Dict[str, Any]] = None
    for d in detections:
        cid = int(d.get("class_id", 0))
        box_in = d.get("box_xyxy_input")
        if box_in is None:
            b = d["box_xyxy"]
            p0 = _net_px_to_input_px(b[0], b[1], geometry)
            p1 = _net_px_to_input_px(b[2], b[3], geometry)
            box_in = [p0[0], p0[1], p1[0], p1[1]]
        cx = 0.5 * (float(box_in[0]) + float(box_in[2]))
        by = float(box_in[3])
        xy = pixel_to_ground(cx, by, K, T_base_from_cam, ground_z=0.0)
        dist_m = math.hypot(xy[0], xy[1]) if (xy is not None and 0.5 <= xy[0] <= 150.0) else None
        item = {
            "class_id": cid,
            "level_name": VP_CLASS_NAMES.get(cid, f"C{cid}"),
            "score": float(d.get("score", 0.0)),
            "box_xyxy_input": [float(v) for v in box_in],
            "road_xy": xy if dist_m is not None else None,
            "distance_m": dist_m,
        }
        enriched.append(item)
        if dist_m is not None:
            if cid == 1 and (best_l1 is None or dist_m < best_l1["distance_m"]):
                best_l1 = item
            elif cid == 2 and (best_l2 is None or dist_m < best_l2["distance_m"]):
                best_l2 = item
    cut_in = best_l2 is not None and (best_l1 is None or best_l2["distance_m"] < best_l1["distance_m"])
    primary = best_l2 if cut_in else best_l1
    return {
        "detections": enriched,
        "primary": primary,
        "best_l1": best_l1,
        "best_l2": best_l2,
        "cut_in": cut_in,
        "counts": {
            "l1": sum(1 for d in enriched if d["class_id"] == 1),
            "l2": sum(1 for d in enriched if d["class_id"] == 2),
            "l3": sum(1 for d in enriched if d["class_id"] == 3),
        },
    }


def curvature_to_steering_wheel_deg(
    curvature_per_m: float,
    wheelbase_m: float = VP_WHEELBASE_M,
    steering_ratio: float = VP_STEERING_RATIO,
) -> float:
    """Bicycle-model road curvature (1/m) -> steering-wheel angle in degrees (VisionPilot ZOD convention)."""
    front_wheel_rad = math.atan(float(curvature_per_m) * wheelbase_m)
    return math.degrees(front_wheel_rad) * steering_ratio


class VisionPilotSmoother:
    """Stateful lightweight smoother combining AutoSteer path fit, AutoSpeed CIPO, and AutoDrive outputs."""

    def __init__(self, alpha_lat: float = 0.35, alpha_dist: float = 0.30):
        self.alpha_lat = float(alpha_lat)
        self.alpha_dist = float(alpha_dist)
        self.reset()

    def reset(self) -> None:
        self.cte_m: Optional[float] = None
        self.yaw_rad: Optional[float] = None
        self.curvature_per_m: Optional[float] = None
        self.cipo_dist_m: Optional[float] = None

    def update(self, path_fit: Mapping[str, Any], cipo: Mapping[str, Any], autodrive: Mapping[str, Any]) -> Dict[str, Any]:
        if path_fit.get("valid"):
            cte = float(path_fit["cte_m"])
            yaw = float(path_fit["yaw_rad"])
            self.cte_m = cte if self.cte_m is None else (1.0 - self.alpha_lat) * self.cte_m + self.alpha_lat * cte
            self.yaw_rad = yaw if self.yaw_rad is None else (1.0 - self.alpha_lat) * self.yaw_rad + self.alpha_lat * yaw
        curv_sources: List[float] = []
        if path_fit.get("valid"):
            curv_sources.append(float(path_fit["curvature_per_m"]))
        if autodrive.get("ready") and autodrive.get("curvature_per_m") is not None:
            curv_sources.append(float(autodrive["curvature_per_m"]))
        if curv_sources:
            c_meas = sum(curv_sources) / len(curv_sources)
            self.curvature_per_m = (
                c_meas if self.curvature_per_m is None
                else (1.0 - self.alpha_lat) * self.curvature_per_m + self.alpha_lat * c_meas
            )
        ad_confirmed = bool(autodrive.get("ready")) and (float(autodrive.get("flag_prob") or 0.0) >= VP_CIPO_PROB_MIN)
        as_primary = cipo.get("primary")
        d_sources: List[float] = []
        if ad_confirmed and autodrive.get("distance_m") is not None:
            d_sources.append(float(autodrive["distance_m"]))
        if as_primary is not None and as_primary.get("distance_m") is not None:
            d_sources.append(float(as_primary["distance_m"]))
        if d_sources:
            d_meas = sum(d_sources) / len(d_sources)
            if self.cipo_dist_m is None or abs(d_meas - self.cipo_dist_m) > 12.0:
                self.cipo_dist_m = d_meas
            else:
                self.cipo_dist_m = (1.0 - self.alpha_dist) * self.cipo_dist_m + self.alpha_dist * d_meas
        else:
            self.cipo_dist_m = None
        curv = self.curvature_per_m or 0.0
        swd = curvature_to_steering_wheel_deg(curv)
        return {
            "cte_m": self.cte_m,
            "yaw_rad": self.yaw_rad,
            "curvature_per_m": self.curvature_per_m,
            "steer_wheel_deg": swd,
            "steering_wheel_deg": swd,
            "cipo_dist_m": self.cipo_dist_m,
            "cipo_confirmed": self.cipo_dist_m is not None,
            "cut_in": bool(cipo.get("cut_in")),
        }


# --------------------------------------------------------------------------- AutoE2E adapters & helpers
def build_autoe2e_request(
    images: Mapping[str, bytes],
    calibration: Mapping[str, Any],
    *,
    stream_id: str,
    reset: bool,
    T_world_from_ego: Sequence[Sequence[float]],
    egomotion_history: Any,
    map_context: Optional[Any] = None,
    route_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build exact `POST /predict` JSON body for `changh95/auto_e2e-p150@b272532`.

    - `images`: mapping of all 6 cameras (`front, front_left, front_right, rear_left, rear, rear_right`) -> JPEG/PNG bytes.
    - `calibration`: `{"preset": "synthetic_rig"}` or `{"cameras": {cam: {"intrinsics": 3x3, "T_ref_from_camera": 4x4}}}`.
    - `egomotion_history`: 256 floats (64 x [speed, accel, yaw_rate, curvature] at 10 Hz, oldest first).
      The latest acceleration (`index 63*4 + 1`) is zeroed per KITScenes training policy.
    - `map_context` (optional): float32 `[14, 450, 300]`.
    - `route_mask` (optional): float32 `[2, 450, 300]`.
    """
    missing = [c for c in AE_CAMERAS if c not in images]
    extra = [c for c in images if c not in AE_CAMERAS]
    if missing or extra:
        raise ValueError(f"AutoE2E cameras must be {list(AE_CAMERAS)}; missing={missing}, extra={extra}")
    ego_vals, _ = _flatten_floats(egomotion_history)
    if len(ego_vals) != 256:
        raise ValueError(f"egomotion_history must have 256 floats (64x4), got {len(ego_vals)}")
    ego_vals = list(ego_vals)
    ego_vals[63 * 4 + 1] = 0.0  # KITScenes policy: mask latest history acceleration
    arrays: Dict[str, Tuple[Sequence[float], Tuple[int, ...]]] = {
        "egomotion_history": (ego_vals, (256,)),
    }
    if map_context is not None:
        mc_vals, mc_shape = _flatten_floats(map_context)
        if len(mc_shape) != 3 or mc_shape[0] != 14:
            raise ValueError(f"map_context must be [14, H, W], got {mc_shape}")
        arrays["map_context"] = (mc_vals, mc_shape)
    if route_mask is not None:
        rm_vals, rm_shape = _flatten_floats(route_mask)
        if len(rm_shape) != 3 or rm_shape[0] != 2:
            raise ValueError(f"route_mask must be [2, H, W], got {rm_shape}")
        arrays["route_mask"] = (rm_vals, rm_shape)
    pose = [[float(T_world_from_ego[r][c]) for c in range(4)] for r in range(4)]
    npz_bytes = encode_npz_f32(arrays)
    return {
        "images": [{"camera": c, "data": base64.b64encode(images[c]).decode("ascii")} for c in AE_CAMERAS],
        "calibration": dict(calibration),
        "stream": {"id": str(stream_id), "reset": bool(reset), "T_world_from_ego": pose},
        "inputs": {"format": "npz", "data": base64.b64encode(npz_bytes).decode("ascii")},
    }


def parse_autoe2e_response(body: Mapping[str, Any]) -> Dict[str, Any]:
    """Parse `POST /predict` JSON response from `changh95/auto_e2e-p150@b272532`."""
    traj = body.get("trajectory")
    if not isinstance(traj, list) or not traj:
        raise ValueError(f"not an AutoE2E response: missing/empty 'trajectory' (keys={sorted(body)})")
    rows = [[float(v) for v in row[:6]] for row in traj]
    if any(len(r) < 6 for r in rows):
        raise ValueError("AutoE2E trajectory rows must have 6 columns [x, y, yaw, speed, accel, curvature]")
    meta = dict(body.get("meta") or {})
    return {
        "model": str(body.get("model", "auto_e2e-p150")),
        "frame_id": str(body.get("frame_id", "ego")),
        "num_poses": int(body.get("num_poses", len(rows))),
        "columns": list(body.get("columns") or AE_COLUMNS),
        "trajectory": rows,
        "meta": {
            "history_steps": int(meta.get("history_steps", 0)),
            "stream_id": str(meta.get("stream_id", "")),
            "reset": bool(meta.get("reset", False)),
            "map_valid": bool(meta.get("map_valid", False)),
            "route_valid": bool(meta.get("route_valid", False)),
            "dt_s": float(meta.get("dt_s", 0.1)),
        },
        "timing_ms": {k: float(v) for k, v in (body.get("timing_ms") or {}).items()},
    }


def split_autoe2e_trajectory(
    trajectory: Sequence[Sequence[float]],
    *,
    solid_horizon_s: float = 5.0,
    dt_s: float = 0.1,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Split AutoE2E 6.4 s trajectory into solid 0-5 s (GT-covered) and faint 5-6.4 s extension.

    Includes ego origin (0, 0) at start of solid segment and repeats the split boundary point at start
    of the faint extension so polylines/ribbons join seamlessly.
    """
    n_solid = min(len(trajectory), max(1, int(round(solid_horizon_s / dt_s))))
    solid: List[Tuple[float, float]] = [(0.0, 0.0)] + [(float(r[0]), float(r[1])) for r in trajectory[:n_solid]]
    faint: List[Tuple[float, float]] = []
    if len(trajectory) > n_solid:
        faint = [solid[-1]] + [(float(r[0]), float(r[1])) for r in trajectory[n_solid:]]
    return solid, faint


def trajectory_ade_fde(
    planned_xy: Sequence[Sequence[float]],
    logged_xy: Sequence[Sequence[float]],
    *,
    horizons_s: Sequence[float] = (1.0, 3.0, 5.0),
    dt_s: float = 0.1,
) -> Dict[str, Dict[str, float]]:
    """Compute ADE and FDE between planned and logged future trajectories at requested horizons (seconds)."""
    n_common = min(len(planned_xy), len(logged_xy))
    if n_common == 0:
        return {}
    dists = [
        math.hypot(float(planned_xy[i][0]) - float(logged_xy[i][0]),
                   float(planned_xy[i][1]) - float(logged_xy[i][1]))
        for i in range(n_common)
    ]
    out: Dict[str, Dict[str, float]] = {}
    for h in horizons_s:
        k = int(round(h / dt_s))
        if k <= 0 or k > n_common:
            continue
        sub = dists[:k]
        out[f"{h:g}s"] = {"ade_m": sum(sub) / len(sub), "fde_m": sub[-1]}
    return out


def raster_to_map_cloud(
    map_context: Any,
    *,
    stride: int = 2,
    threshold: float = 0.35,
    z: float = -0.06,
) -> List[Tuple[float, float, float, int, int, int]]:
    """Decode AutoE2E `[14, 450, 300]` Lanelet2 map_context raster -> 3D colored points in base_link.

    Uses semantic priority order (`AE_MAP_RENDER_ORDER`, skipping channel 10 `map_valid`) so crisp lane
    boundaries/markings always render on top of muted road surfaces.
    """
    pts: List[Tuple[float, float, float, int, int, int]] = []
    if np is not None and isinstance(map_context, np.ndarray):
        mc = np.asarray(map_context, dtype=np.float32)
        if mc.ndim != 3 or mc.shape[0] != 14:
            raise ValueError(f"map_context must be [14, H, W], got {mc.shape}")
        sub = mc[:, ::stride, ::stride]
        h_s, w_s = sub.shape[1], sub.shape[2]
        chosen = np.full((h_s, w_s), -1, dtype=np.int16)
        for ch in AE_MAP_RENDER_ORDER:
            chosen[sub[ch] > threshold] = ch
        rows, cols = np.nonzero(chosen >= 0)
        for r_i, c_i in zip(rows.tolist(), cols.tolist()):
            ch = int(chosen[r_i, c_i])
            r, c = r_i * stride, c_i * stride
            x = (AE_EGO_ROW - r) * AE_RASTER_RES_M
            y = (AE_EGO_COL - c) * AE_RASTER_RES_M
            rgb = AE_MAP_CHANNEL_RGB.get(ch, (120, 130, 150))
            pts.append((x, y, z, rgb[0], rgb[1], rgb[2]))
        return pts
    # Pure Python fallback for nested list [14][H][W]
    C = len(map_context)
    if C != 14:
        raise ValueError(f"map_context must have 14 channels, got {C}")
    H, W = len(map_context[0]), len(map_context[0][0])
    for r in range(0, H, stride):
        for c in range(0, W, stride):
            best_ch = -1
            for ch in AE_MAP_RENDER_ORDER:
                if float(map_context[ch][r][c]) > threshold:
                    best_ch = ch
            if best_ch >= 0:
                x = (AE_EGO_ROW - r) * AE_RASTER_RES_M
                y = (AE_EGO_COL - c) * AE_RASTER_RES_M
                rgb = AE_MAP_CHANNEL_RGB.get(best_ch, (120, 130, 150))
                pts.append((x, y, z, rgb[0], rgb[1], rgb[2]))
    return pts


def route_mask_to_cloud(
    route_mask: Any,
    *,
    stride: int = 2,
    threshold: float = 0.25,
    z: float = -0.02,
) -> List[Tuple[float, float, float, int, int, int]]:
    """Decode AutoE2E `[2, 450, 300]` navigation route_mask raster -> gold corridor 3D points."""
    pts: List[Tuple[float, float, float, int, int, int]] = []
    if np is not None and isinstance(route_mask, np.ndarray):
        rm = np.asarray(route_mask, dtype=np.float32)
        if rm.ndim != 3 or rm.shape[0] != 2:
            raise ValueError(f"route_mask must be [2, H, W], got {rm.shape}")
        sub = np.max(rm[:, ::stride, ::stride], axis=0)
        rows, cols = np.nonzero(sub > threshold)
        for r_i, c_i in zip(rows.tolist(), cols.tolist()):
            x = (AE_EGO_ROW - r_i * stride) * AE_RASTER_RES_M
            y = (AE_EGO_COL - c_i * stride) * AE_RASTER_RES_M
            pts.append((x, y, z, AE_ROUTE_RGB[0], AE_ROUTE_RGB[1], AE_ROUTE_RGB[2]))
        return pts
    if len(route_mask) != 2:
        raise ValueError(f"route_mask must have 2 channels, got {len(route_mask)}")
    H, W = len(route_mask[0]), len(route_mask[0][0])
    for r in range(0, H, stride):
        for c in range(0, W, stride):
            if max(float(route_mask[0][r][c]), float(route_mask[1][r][c])) > threshold:
                x = (AE_EGO_ROW - r) * AE_RASTER_RES_M
                y = (AE_EGO_COL - c) * AE_RASTER_RES_M
                pts.append((x, y, z, AE_ROUTE_RGB[0], AE_ROUTE_RGB[1], AE_ROUTE_RGB[2]))
    return pts


# --------------------------------------------------------------------------- HUD Overlay Text
def vp_title_text(chip: int = 0) -> str:
    return f"LEFT | VisionPilot 3-in-1 (AutoSteer + AutoSpeed + AutoDrive)  |  Blackhole Chip {chip}"


def vp_summary_text(
    resp: Mapping[str, Any],
    fused: Mapping[str, Any],
    cipo: Mapping[str, Any],
    path_fit: Mapping[str, Any],
    *,
    scene: str,
    frame: int,
    rtt_ms: float,
    dropped: int = 0,
    status: str = "LIVE",
    closed_loop: bool = False,
) -> str:
    t = resp.get("timing_ms") or {}
    dev_ms = float(t.get("device", t.get("model_call", float("nan"))))
    call_ms = float(t.get("total", rtt_ms))
    fps = (1000.0 / call_ms) if call_ms > 0.1 else 0.0
    counts = cipo.get("counts") or {"l1": 0, "l2": 0, "l3": 0}
    cipo_d = fused.get("cipo_dist_m")
    cipo_txt = f"{cipo_d:.1f} m" + (" [CUT-IN]" if fused.get("cut_in") else "") if cipo_d is not None else "clear (>150 m)"
    ad = resp.get("autodrive") or {}
    ad_txt = f"p={float(ad.get('flag_prob') or 0.0):.2f}" if ad.get("ready") else "priming (frame 0)"
    cte = fused.get("cte_m")
    cte_txt = f"{cte:+.2f} m" if cte is not None else "n/a"
    curv = fused.get("curvature_per_m")
    curv_txt = f"{curv:+.4f} 1/m" if curv is not None else "n/a"
    sw_deg = float(fused.get("steer_wheel_deg") or 0.0)
    inl = int(path_fit.get("inliers", 0))
    src_line = (
        f"[{status}] CARLA 1.0 {scene}  |  tick {frame}  |  10 Hz live 54 deg RGB cam (Closed-Loop)"
        if closed_loop
        else f"[{status}] KITScenes {scene}  |  frame {frame}  |  10 Hz front 54 deg virtual cam"
    )
    ref_lbl = "lane centerline" if closed_loop else "logged GT"
    return "\n".join([
        src_line,
        f"TT Blackhole: device {dev_ms:.1f} ms  |  API {call_ms:.1f} ms ({fps:.1f} FPS cap)  |  RTT {rtt_ms:.1f} ms  |  skip {dropped}",
        f"AutoSteer RANSAC: {inl} inliers  |  CTE {cte_txt}  |  fused curv {curv_txt}  |  steer {sw_deg:+.1f} deg",
        f"AutoSpeed + AutoDrive: L1={counts['l1']} L2={counts['l2']} L3={counts['l3']}  |  CIPO {cipo_txt}  |  AD {ad_txt}",
        f"green: 2m path corridor  |  red: L1 CIPO  |  orange: L2 cut-in  |  blue: L3  |  yellow: {ref_lbl}",
    ])


def ae_title_text(chip: int = 2) -> str:
    return f"RIGHT | AutoE2E Reactive v1.0 (6-Cam BEV + Map + GRU)  |  Blackhole Chip {chip}"


def ae_summary_text(
    resp: Mapping[str, Any],
    *,
    scene: str,
    step: int,
    rtt_ms: float,
    metrics: Optional[Mapping[str, Mapping[str, float]]] = None,
    dropped: int = 0,
    status: str = "LIVE",
    closed_loop: bool = False,
) -> str:
    t = resp.get("timing_ms") or {}
    dev_ms = float(t.get("device", t.get("model_call", float("nan"))))
    call_ms = float(t.get("total", rtt_ms))
    hz = (1000.0 / call_ms) if call_ms > 1.0 else 0.0
    meta = resp.get("meta") or {}
    traj = resp.get("trajectory") or []
    dist_64 = math.hypot(float(traj[-1][0]), float(traj[-1][1])) if traj else 0.0
    a0 = float(traj[0][4]) if traj else 0.0
    k0 = float(traj[0][5]) if traj else 0.0
    nav_str = f"map={'ON' if meta.get('map_valid') else 'OFF'} route={'ON' if meta.get('route_valid') else 'OFF'}"
    ref_tag = "lane ref" if closed_loop else "logged GT"
    if metrics and "5s" in metrics:
        m5 = metrics["5s"]
        gt_str = f"vs {ref_tag} (5s): ADE {m5['ade_m']:.2f} m / FDE {m5['fde_m']:.2f} m"
    elif metrics and "3s" in metrics:
        m3 = metrics["3s"]
        gt_str = f"vs {ref_tag} (3s): ADE {m3['ade_m']:.2f} m / FDE {m3['fde_m']:.2f} m"
    else:
        gt_str = f"vs {ref_tag}: collecting horizon"
    src_hdr = f"CARLA 1.0 {scene}" if closed_loop else f"KITScenes {scene}"
    ref_leg = "lane centerline" if closed_loop else "logged GT"
    map_leg = "OpenDRIVE map" if closed_loop else "HD map"
    return "\n".join([
        f"[{status}] {src_hdr}  |  step {step}  |  2 Hz stateful BEV (history {meta.get('history_steps', 0)}/7)  |  {nav_str}",
        f"TT Blackhole: device {dev_ms:.0f} ms  |  API {call_ms:.0f} ms ({hz:.2f} Hz)  |  RTT {rtt_ms:.0f} ms  |  skip {dropped}",
        f"Plan (6.4 s @ 10 Hz): reach {dist_64:.1f} m  |  accel {a0:+.2f} m/s^2  |  curv {k0:+.4f} 1/m  |  {gt_str}",
        f"cyan solid: 0-5 s plan  |  cyan faint: 5-6.4 s plan  |  yellow: {ref_leg}  |  gold: route  |  {map_leg}",
    ])


# --------------------------------------------------------------------------- Qt QMainWindow state + RViz configs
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
    """Serialize Qt 5 QMainWindow dock state hex (area: 0=left, 1=right, 2=top, 3=bottom)."""
    orient = 2 if area in (0, 1) else 1
    out = bytearray(_i32(0xFF) + _i32(0))
    out += bytes([0xFD]) + _i32(1) + _i32(area) + _i32(dock_size[0]) + _i32(dock_size[1])
    out += bytes([0xFC, orient]) + _i32(len(widgets))
    pos = 0
    for name, size in widgets:
        out += bytes([0xFB]) + _qstring(name) + bytes([1]) + _i32(pos) + _i32(size) + _i32(0) + _i32(0)
        pos += int(size) + 4
    out += _i32(central_size[0]) + _i32(central_size[1])
    for corner in (1, 2, 1, 2):
        out += _i32(corner)
    return out.hex()


def parse_qt_window_state(hexstr: str) -> Dict[str, Any]:
    """Decode Qt 5 QMainWindow dock state hex (inverse of `qt_window_state`, used by unit tests)."""
    b = bytes.fromhex(hexstr)
    i = 0

    def u8() -> int:
        nonlocal i
        i += 1
        return b[i - 1]

    def i32() -> int:
        nonlocal i
        i += 4
        return int.from_bytes(b[i - 4:i], "big", signed=True)

    def qs() -> str:
        nonlocal i
        n = int.from_bytes(b[i:i + 4], "big")
        i += 4
        if n == 0xFFFFFFFF:
            return ""
        s = b[i:i + n].decode("utf-16-be")
        i += n
        return s

    def info() -> Dict[str, Any]:
        mk = u8()
        tab = i32() if mk == 0xFA else None
        o, n = u8(), i32()
        items = []
        for _ in range(n):
            m = u8()
            if m == 0xFB:
                items.append({"name": qs(), "flags": u8(), "pos": i32(), "size": i32(), "a": i32(), "b": i32()})
            elif m == 0xFC:
                pos, size, _a, _b = i32(), i32(), i32(), i32()
                items.append({"pos": pos, "size": size, "sub": info()})
            else:
                raise ValueError(f"unknown marker {m:#x} at {i - 1}")
        return {"tabbed": tab, "orientation": o, "items": items}

    if i32() != 0xFF:
        raise ValueError("missing version marker")
    version = i32()
    if u8() != 0xFD:
        raise ValueError("missing dock state marker")
    areas = []
    for _ in range(i32()):
        area, w, h = i32(), i32(), i32()
        areas.append({"area": area, "size": (w, h), "info": info()})
    central = (i32(), i32())
    corners = [i32() for _ in range(4)]
    return {"version": version, "areas": areas, "central": central, "corners": corners, "rest_bytes": len(b) - i}


def split_screen_geometry(
    width: int = 2560,
    height: int = 1440,
    *,
    dock_ratio: float = 0.38,
    chrome_top: int = 23,
    chrome_bottom: int = 36,
) -> Dict[str, Any]:
    """Compute exact tiled Left (VisionPilot) & Right (AutoE2E) RViz window geometries for any WxH display."""
    if width < 640 or height < 360:
        raise ValueError(f"display size too small: {width}x{height}")
    left_w = width // 2
    right_w = width - left_w
    usable_h = max(240, height - chrome_top - chrome_bottom)
    dock_h = int(round(usable_h * dock_ratio))
    central_h = max(160, usable_h - dock_h - 6)
    return {
        "screen": {"width": width, "height": height},
        "left": {"x": 0, "y": 0, "width": left_w, "height": height,
                 "dock_w": left_w, "dock_h": dock_h, "central_w": left_w, "central_h": central_h},
        "right": {"x": left_w, "y": 0, "width": right_w, "height": height,
                  "dock_w": right_w, "dock_h": dock_h, "central_w": right_w, "central_h": central_h},
    }


_QOS = """          Topic:
            Depth: 5
            Durability Policy: Volatile
            History Policy: Keep Last
            Reliability Policy: {rel}
            Value: {topic}"""


def _rviz_markers(name: str, topic: str) -> str:
    return f"""        - Class: rviz_default_plugins/MarkerArray
          Enabled: true
          Name: {name}
          Namespaces: {{}}
{_QOS.format(rel="Reliable", topic=topic)}
          Value: true"""


def _rviz_cloud(name: str, topic: str, size_m: float, alpha: float, style: str = "Flat Squares") -> str:
    return f"""        - Alpha: {alpha}
          Autocompute Intensity Bounds: true
          Class: rviz_default_plugins/PointCloud2
          Color: 200; 210; 225
          Color Transformer: RGB8
          Decay Time: 0
          Enabled: true
          Name: {name}
          Position Transformer: XYZ
          Selectable: false
          Size (Pixels): 2
          Size (m): {size_m}
          Style: {style}
{_QOS.format(rel="Reliable", topic=topic)}
          Use Fixed Frame: true
          Use rainbow: false
          Value: true"""


def _rviz_path(name: str, topic: str, color_rgb: str = "255; 214; 0", z_off: float = 0.12) -> str:
    return f"""        - Alpha: 0.9
          Buffer Length: 1
          Class: rviz_default_plugins/Path
          Color: {color_rgb}
          Enabled: true
          Head Diameter: 0.3
          Head Length: 0.2
          Length: 0.3
          Line Style: Billboards
          Line Width: 0.28
          Name: {name}
          Offset:
            X: 0
            Y: 0
            Z: {z_off}
          Pose Color: {color_rgb}
          Pose Style: None
          Radius: 0.03
          Shaft Diameter: 0.1
          Shaft Length: 0.1
{_QOS.format(rel="Reliable", topic=topic)}
          Value: true"""


def _rviz_overlay(name: str, topic: str) -> str:
    return f"""        - Class: rviz_2d_overlay_plugins/TextOverlay
          Enabled: true
          Name: {name}
          Overtake BG Color Properties: false
          Overtake FG Color Properties: false
          Overtake Position Properties: false
{_QOS.format(rel="Reliable", topic=topic)}
          Value: true"""


def _rviz_image(name: str, topic: str) -> str:
    return f"""        - Class: rviz_default_plugins/Image
          Enabled: true
          Max Value: 1
          Median window: 5
          Min Value: 0
          Name: {name}
          Normalize Range: true
{_QOS.format(rel="Reliable", topic=topic)}
          Value: true"""


def _rviz_grid() -> str:
    return """        - Alpha: 0.22
          Cell Size: 5
          Class: rviz_default_plugins/Grid
          Color: 72; 84; 102
          Enabled: true
          Line Style:
            Line Width: 0.03
            Value: Lines
          Name: Reference Grid
          Normal Cell Count: 0
          Offset:
            X: 0
            Y: 0
            Z: -0.10
          Plane: XY
          Plane Cell Count: 40
          Reference Frame: base_link
          Value: true"""


def _rviz_document(
    *,
    displays: Sequence[str],
    dock_names: Sequence[str],
    win_x: int,
    win_y: int,
    win_w: int,
    win_h: int,
    qt_state_hex: str,
    frame_rate: int = 30,
    view_distance: float = 42.0,
    view_pitch: float = 0.82,
    focal_x: float = 10.0,
    near_clip: float = 2.0,
) -> str:
    dock_yaml = "\n".join(f"  {n}:\n    collapsed: false" for n in dock_names)
    disp_yaml = "\n".join(displays)
    return f"""Panels: []
Visualization Manager:
  Class: ""
  Displays:
{disp_yaml}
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
      Near Clip Distance: {near_clip}
      Pitch: {view_pitch}
      Target Frame: base_link
      Value: ThirdPersonFollower (rviz_default_plugins)
      Yaw: 3.141592653589793
    Saved: ~
Window Geometry:
{dock_yaml}
  Height: {win_h}
  Hide Left Dock: true
  Hide Right Dock: true
  QMainWindow State: {qt_state_hex}
  Width: {win_w}
  X: {win_x}
  Y: {win_y}
"""


def generate_vision_pilot_rviz(
    width: int = 2560,
    height: int = 1440,
    *,
    frame_rate: int = 30,
    view_distance: float = 42.0,
    view_pitch: float = 0.82,
    focal_x: float = 10.0,
    near_clip: float = 2.0,
) -> str:
    """Generate the Left-panel RViz config (`vision_pilot.rviz`) for split-screen CES display."""
    geo = split_screen_geometry(width, height)["left"]
    dock_name = "VisionPilot Front Camera"
    state = qt_window_state(
        3,  # bottom dock area
        [(dock_name, geo["dock_w"])],
        (geo["dock_w"], geo["dock_h"]),
        (geo["central_w"], geo["central_h"]),
    )
    displays = [
        _rviz_grid(),
        _rviz_markers("Ego Vehicle", "/ces/ego_marker"),
        _rviz_markers("VisionPilot Path Corridor", "/ces/vp/path_markers"),
        _rviz_markers("VisionPilot CIPO & AutoDrive", "/ces/vp/cipo_markers"),
        _rviz_path("Logged GT Path", "/ces/logged_path", "255; 214; 0", 0.14),
        _rviz_overlay("VisionPilot Title", "/ces/vp/overlay_title"),
        _rviz_overlay("VisionPilot Telemetry", "/ces/vp/overlay"),
        _rviz_image(dock_name, "/ces/vp/debug/front_image"),
    ]
    return _rviz_document(
        displays=displays,
        dock_names=[dock_name],
        win_x=geo["x"],
        win_y=geo["y"],
        win_w=geo["width"],
        win_h=geo["height"],
        qt_state_hex=state,
        frame_rate=frame_rate,
        view_distance=view_distance,
        view_pitch=view_pitch,
        focal_x=focal_x,
        near_clip=near_clip,
    )


def generate_auto_e2e_rviz(
    width: int = 2560,
    height: int = 1440,
    *,
    frame_rate: int = 30,
    view_distance: float = 42.0,
    view_pitch: float = 0.82,
    focal_x: float = 10.0,
    near_clip: float = 2.0,
) -> str:
    """Generate the Right-panel RViz config (`auto_e2e.rviz`) for split-screen CES display."""
    geo = split_screen_geometry(width, height)["right"]
    left_dock_w = int(round(geo["dock_w"] * 0.46))
    right_dock_w = max(160, geo["dock_w"] - left_dock_w - 6)
    names = ("AutoE2E Front View", "AutoE2E 6-Camera Mosaic")
    state = qt_window_state(
        3,  # bottom dock area (horizontal split: front view left, 6-cam mosaic right)
        [(names[0], left_dock_w), (names[1], right_dock_w)],
        (geo["dock_w"], geo["dock_h"]),
        (geo["central_w"], geo["central_h"]),
    )
    displays = [
        _rviz_grid(),
        _rviz_cloud("Lanelet2 HD Map", "/ces/ae/map_cloud", 0.42, 0.90),
        _rviz_cloud("Navigation Route Corridor", "/ces/ae/route_cloud", 0.44, 0.85),
        _rviz_markers("Ego Vehicle", "/ces/ego_marker"),
        _rviz_markers("AutoE2E 6.4s Plan", "/ces/ae/plan_markers"),
        _rviz_path("Logged GT Path", "/ces/logged_path", "255; 214; 0", 0.14),
        _rviz_overlay("AutoE2E Title", "/ces/ae/overlay_title"),
        _rviz_overlay("AutoE2E Telemetry", "/ces/ae/overlay"),
        _rviz_image(names[0], "/ces/ae/debug/front_image"),
        _rviz_image(names[1], "/ces/ae/debug/cameras"),
    ]
    return _rviz_document(
        displays=displays,
        dock_names=names,
        win_x=geo["x"],
        win_y=geo["y"],
        win_w=geo["width"],
        win_h=geo["height"],
        qt_state_hex=state,
        frame_rate=frame_rate,
        view_distance=view_distance,
        view_pitch=view_pitch,
        focal_x=focal_x,
        near_clip=near_clip,
    )


def qt_unified_window_state(
    right_name: str,
    top_name: str,
    right_w: int,
    left_w: int,
    top_h: int,
    total_h: int,
    *,
    bottom_name: Optional[str] = None,
    bottom_h: int = 0,
    total_w: int = 0,
) -> str:
    """Serialize Qt 5 QMainWindow state for ONE single native RViz2 window:
      - Right Dock (`area=1`, height `upper_h`) -> AutoE2E HF dashboard
      - Top Dock (`area=2`, width `left_w`, height `top_h`) -> VisionPilot 2D HF panel
      - Central Widget (Left-Bottom, `left_w x (upper_h - top_h)`) -> live 3D Autoware RViz2 viewport
      - Optional Bottom Dock (`area=3`, full width `total_w`, height `bottom_h`) -> Live VP vs AE Comparison Bar
    Corners `(4, 2, 8, 8)` when `bottom_name` is set give TopRight to RightDockWidgetArea (2) and both
    BottomLeft/BottomRight to BottomDockWidgetArea (8) so the Bottom bar spans the full window width!
    """
    has_bot = bool(bottom_name and bottom_h > 0)
    upper_h = max(300, total_h - (bottom_h + 6 if has_bot else 0))
    central_h = max(180, upper_h - top_h - 6)
    full_w = total_w if total_w > 0 else (left_w + right_w + 6)
    out = bytearray(_i32(0xFF) + _i32(0))
    out += bytes([0xFD]) + _i32(3 if has_bot else 2)
    # Right dock area (area=1)
    out += _i32(1) + _i32(right_w) + _i32(upper_h)
    out += bytes([0xFC, 2]) + _i32(1)
    out += bytes([0xFB]) + _qstring(right_name) + bytes([1]) + _i32(0) + _i32(upper_h) + _i32(0) + _i32(0)
    # Top dock area (area=2, spans Left half only because TopRightCorner = RightDockWidgetArea)
    out += _i32(2) + _i32(left_w) + _i32(top_h)
    out += bytes([0xFC, 1]) + _i32(1)
    out += bytes([0xFB]) + _qstring(top_name) + bytes([1]) + _i32(0) + _i32(left_w) + _i32(0) + _i32(0)
    # Bottom dock area (area=3, full window width)
    if has_bot:
        out += _i32(3) + _i32(full_w) + _i32(bottom_h)
        out += bytes([0xFC, 1]) + _i32(1)
        out += bytes([0xFB]) + _qstring(str(bottom_name)) + bytes([1]) + _i32(0) + _i32(full_w) + _i32(0) + _i32(0)
    # Central widget size (Left-Bottom 3D RViz viewport)
    out += _i32(left_w) + _i32(central_h)
    # Corners: TopLeft=Top(4), TopRight=Right(2), BottomLeft=Bottom(8), BottomRight=Bottom(8) or Right(2)
    corners = (4, 2, 8, 8) if has_bot else (4, 2, 8, 2)
    for corner in corners:
        out += _i32(corner)
    return out.hex()


def _rviz_image_compressed(name: str, topic: str) -> str:
    return f"""        - Class: rviz_default_plugins/Image
          Enabled: true
          Max Value: 1
          Median window: 5
          Min Value: 0
          Name: {name}
          Normalize Range: true
          Topic:
            Depth: 2
            Durability Policy: Volatile
            History Policy: Keep Last
            Reliability Policy: Best Effort
            Value: {topic}
          Transport Hint: compressed
          Value: true"""


def generate_unified_rviz(
    width: int = 2560,
    height: int = 1440,
    *,
    frame_rate: int = 30,
    view_distance: float = 42.0,
    view_pitch: float = 0.76,
    focal_x: float = 15.0,
    near_clip: float = 2.0,
    chrome_top: int = 60,
    chrome_bottom: int = 36,
) -> str:
    """Generate ONE single native Autoware RViz2 config (`ces_unified.rviz`) for the CES Demo:
      - LEFT-TOP    : VisionPilot 2D (Chip 0) [compressed JPEG, HF demo style]
      - LEFT-BOTTOM : Native 3D Autoware RViz2 viewport (VisionPilot 3D State)
      - RIGHT (full): AutoE2E Reactive v1.0 (Chip 1) [compressed JPEG, HF demo style]
    """
    right_w = width // 2
    left_w = width - right_w - 6
    usable_h = max(480, height - chrome_top - chrome_bottom)
    bottom_h = max(124, int(round(usable_h * 0.115)))
    upper_h = usable_h - bottom_h - 6
    top_h = min(int(round(left_w * 9.0 / 16.0)) + 20, int(round(upper_h * 0.54)))
    vp_dock = "VisionPilot 2D (Chip 0)"
    ae_dock = "AutoE2E Reactive v1.0 (Chip 1)"
    cmp_dock = "Live Comparison - VisionPilot vs AutoE2E"
    state = qt_unified_window_state(
        ae_dock, vp_dock, right_w, left_w, top_h, usable_h,
        bottom_name=cmp_dock, bottom_h=bottom_h, total_w=width,
    )
    displays = [
        _rviz_grid(),
        _rviz_markers("Ego Vehicle", "/ces/ego_marker"),
        _rviz_markers("VisionPilot Path Corridor", "/ces/vp/path_markers"),
        _rviz_markers("VisionPilot CIPO & AutoDrive", "/ces/vp/cipo_markers"),
        _rviz_path("Logged GT Path", "/ces/logged_path", "255; 214; 0", 0.14),
        _rviz_overlay("VisionPilot 3D Telemetry", "/ces/vp/overlay"),
        _rviz_image(vp_dock, "/ces/ui/vp_top"),
        _rviz_image(ae_dock, "/ces/ui/ae_right"),
        _rviz_image(cmp_dock, "/ces/ui/compare"),
    ]
    return _rviz_document(
        displays=displays,
        dock_names=[vp_dock, ae_dock, cmp_dock],
        win_x=0,
        win_y=0,
        win_w=width,
        win_h=height,
        qt_state_hex=state,
        frame_rate=frame_rate,
        view_distance=view_distance,
        view_pitch=view_pitch,
        focal_x=focal_x,
        near_clip=near_clip,
    )


def generate_vision_pilot_3d_only_rviz(
    win_w: int = 1280,
    win_h: int = 700,
    *,
    frame_rate: int = 30,
    view_distance: float = 42.0,
    view_pitch: float = 0.72,
    focal_x: float = 16.0,
    near_clip: float = 2.0,
) -> str:
    """Generate a pure 3D-only RViz config (`vision_pilot_3d.rviz`) for embedding into the Left-Bottom
    slot of the unified CES single window (no camera dock, dark background, clean 3D VisionPilot state)."""
    displays = [
        _rviz_grid(),
        _rviz_markers("Ego Vehicle", "/ces/ego_marker"),
        _rviz_markers("VisionPilot Path Corridor", "/ces/vp/path_markers"),
        _rviz_markers("VisionPilot CIPO & AutoDrive", "/ces/vp/cipo_markers"),
        _rviz_path("Logged GT Path", "/ces/logged_path", "255; 214; 0", 0.14),
        _rviz_overlay("VisionPilot 3D Telemetry", "/ces/vp/overlay"),
    ]
    return _rviz_document(
        displays=displays,
        dock_names=[],
        win_x=0,
        win_y=0,
        win_w=int(win_w),
        win_h=int(win_h),
        qt_state_hex="",
        frame_rate=frame_rate,
        view_distance=view_distance,
        view_pitch=view_pitch,
        focal_x=focal_x,
        near_clip=near_clip,
    )


def write_split_rviz_configs(
    out_dir: Path,
    width: int = 2560,
    height: int = 1440,
    *,
    frame_rate: int = 30,
    view_distance: float = 42.0,
    view_pitch: float = 0.82,
    focal_x: float = 10.0,
    near_clip: float = 2.0,
) -> Tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vp_path = out / "vision_pilot.rviz"
    ae_path = out / "auto_e2e.rviz"
    vp3d_path = out / "vision_pilot_3d.rviz"
    vp_path.write_text(generate_vision_pilot_rviz(
        width, height, frame_rate=frame_rate, view_distance=view_distance,
        view_pitch=view_pitch, focal_x=focal_x, near_clip=near_clip), encoding="utf-8")
    ae_path.write_text(generate_auto_e2e_rviz(
        width, height, frame_rate=frame_rate, view_distance=view_distance,
        view_pitch=view_pitch, focal_x=focal_x, near_clip=near_clip), encoding="utf-8")
    left_w = width // 2
    vp3d_h = max(360, height - 44 - int(round(left_w * 9.0 / 16.0)) + 64)
    vp3d_path.write_text(generate_vision_pilot_3d_only_rviz(
        left_w, vp3d_h, frame_rate=frame_rate), encoding="utf-8")
    unified_path = out / "ces_unified.rviz"
    unified_path.write_text(generate_unified_rviz(
        width, height, frame_rate=frame_rate), encoding="utf-8")
    return vp_path, ae_path


# --------------------------------------------------------------------------- Ego Lexus COLLADA decimation
def _dae_array(text: str, kind: str, ident: str) -> Tuple[int, int, List[float]]:
    m = re.search(r'<%s id="%s"[^>]*>([^<]*)</%s>' % (kind, re.escape(ident), kind), text)
    if not m:
        raise ValueError(f"no <{kind} id={ident}>")
    return m.start(1), m.end(1), [float(x) for x in m.group(1).split()]


def decimate_dae(text: str, max_triangles: int = 20000) -> Tuple[str, Dict[str, Any]]:
    """Vertex-clustering decimation for Autoware's single-mesh `lexus.dae` (adapted from `meteor_lib.py`).

    Uses fast NumPy vectorization when NumPy is installed (container), and a pure-Python fallback on bare host.
    """
    tris = re.findall(r"<triangles\b[^>]*>", text)
    if len(tris) != 1:
        raise ValueError(f"expected one <triangles>, got {len(tris)}")
    inputs = re.findall(r'<input offset="(\d+)" semantic="(\w+)" source="#([^"]+)"/>', text)
    sem = {name: (int(off), src) for off, name, src in inputs}
    if set(sem) != {"VERTEX", "TEXCOORD"} or sorted(o for o, _ in sem.values()) != [0, 1]:
        raise ValueError(f"expected VERTEX and TEXCOORD inputs, got {inputs}")
    vsrc = re.search(
        r'<vertices id="%s">\s*<input semantic="POSITION" source="#([^"]+)"/>' % re.escape(sem["VERTEX"][1]),
        text,
    )
    if not vsrc:
        raise ValueError("no POSITION source for the vertices")
    ps, pe, P_flat = _dae_array(text, "float_array", vsrc.group(1) + "-array")
    us, ue, U_flat = _dae_array(text, "float_array", sem["TEXCOORD"][1] + "-array")
    pm = re.search(r"<triangles\b[^>]*>.*?<p>([^<]*)</p>", text, re.S)
    if not pm:
        raise ValueError("no <p> in <triangles>")
    idx_flat = [int(x) for x in pm.group(1).split()]
    n_tri = len(idx_flat) // 6
    v_off, u_off = sem["VERTEX"][0], sem["TEXCOORD"][0]

    if np is not None:
        P = np.asarray(P_flat, dtype=np.float64).reshape(-1, 3)
        U = np.asarray(U_flat, dtype=np.float64).reshape(-1, 2)
        idx = np.asarray(idx_flat, dtype=np.int64).reshape(-1, 3, 2)
        pi, ui = idx[:, :, v_off], idx[:, :, u_off]
        lo = P.min(0)
        diag = float(np.linalg.norm(P.max(0) - lo)) or 1.0
        best = None
        for k in range(8, -5, -1):
            cell = diag / 25.0 / (2.0 ** (k / 2.0))
            g = np.floor((P - lo) / cell).astype(np.int64)
            _, cl = np.unique(g, axis=0, return_inverse=True)
            cl = cl.reshape(-1)
            c = cl[pi]
            keep = (c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 0] != c[:, 2])
            c, u = c[keep], ui[keep]
            if len(c):
                r = np.argmin(c, axis=1)
                key = np.stack([c[np.arange(len(c)), (r + j) % 3] for j in range(3)], 1)
                _, first = np.unique(key, axis=0, return_index=True)
                first.sort()
                c, u = c[first], u[first]
            if len(c) <= max_triangles or k == -4:
                best = (cell, cl, c, u)
                break
        cell, cl, c, u = best
        nc = int(cl.max()) + 1
        cnt = np.bincount(cl, minlength=nc).astype(np.float64)
        mean = np.stack([np.bincount(cl, weights=P[:, j], minlength=nc) / np.maximum(cnt, 1.0) for j in range(3)], 1)
        used_p, c2 = np.unique(c, return_inverse=True)
        used_u, u2 = np.unique(u, return_inverse=True)
        newP_list = mean[used_p].reshape(-1).tolist()
        newU_list = U[used_u].reshape(-1).tolist()
        out_idx = np.empty((len(c), 3, 2), np.int64)
        out_idx[:, :, v_off] = c2.reshape(-1, 3)
        out_idx[:, :, u_off] = u2.reshape(-1, 3)
        out_idx_list = out_idx.reshape(-1).tolist()
        n_v_in, n_v_out, n_u_out = int(len(P)), int(len(used_p)), int(len(used_u))
        n_tri_out = int(len(c))
        max_shift = float(np.linalg.norm(P - mean[cl], axis=1).max()) if len(P) else 0.0
    else:
        P_pts = [(P_flat[i], P_flat[i + 1], P_flat[i + 2]) for i in range(0, len(P_flat), 3)]
        U_pts = [(U_flat[i], U_flat[i + 1]) for i in range(0, len(U_flat), 2)]
        lo = [min(p[j] for p in P_pts) for j in range(3)]
        hi = [max(p[j] for p in P_pts) for j in range(3)]
        diag = math.sqrt(sum((hi[j] - lo[j]) ** 2 for j in range(3))) or 1.0
        tri_v = [[idx_flat[6 * t + 2 * c + v_off] for c in range(3)] for t in range(n_tri)]
        tri_u = [[idx_flat[6 * t + 2 * c + u_off] for c in range(3)] for t in range(n_tri)]
        best_py = None
        for k in range(8, -5, -1):
            cell = diag / 25.0 / (2.0 ** (k / 2.0))
            grid_map: Dict[Tuple[int, int, int], int] = {}
            cl_list: List[int] = []
            for p in P_pts:
                key = (int(math.floor((p[0] - lo[0]) / cell)),
                       int(math.floor((p[1] - lo[1]) / cell)),
                       int(math.floor((p[2] - lo[2]) / cell)))
                cid = grid_map.get(key)
                if cid is None:
                    cid = len(grid_map)
                    grid_map[key] = cid
                cl_list.append(cid)
            seen = set()
            kept_c: List[Tuple[int, int, int]] = []
            kept_u: List[Tuple[int, int, int]] = []
            for t in range(n_tri):
                c0, c1, c2_ = cl_list[tri_v[t][0]], cl_list[tri_v[t][1]], cl_list[tri_v[t][2]]
                if c0 == c1 or c1 == c2_ or c0 == c2_:
                    continue
                tup = (c0, c1, c2_)
                r = tup.index(min(tup))
                canon = (tup[r], tup[(r + 1) % 3], tup[(r + 2) % 3])
                if canon not in seen:
                    seen.add(canon)
                    kept_c.append(tup)
                    kept_u.append((tri_u[t][0], tri_u[t][1], tri_u[t][2]))
            if len(kept_c) <= max_triangles or k == -4:
                best_py = (cell, len(grid_map), cl_list, kept_c, kept_u)
                break
        cell, nc, cl_list, kept_c, kept_u = best_py
        sums = [[0.0, 0.0, 0.0, 0] for _ in range(nc)]
        for p, cid in zip(P_pts, cl_list):
            s = sums[cid]
            s[0] += p[0]
            s[1] += p[1]
            s[2] += p[2]
            s[3] += 1
        means = [(s[0] / s[3], s[1] / s[3], s[2] / s[3]) for s in sums]
        used_p_map: Dict[int, int] = {}
        used_u_map: Dict[int, int] = {}
        newP_list = []
        newU_list = []
        out_idx_list = []
        for cv, cu in zip(kept_c, kept_u):
            for c_corner in range(3):
                pv = cv[c_corner]
                if pv not in used_p_map:
                    used_p_map[pv] = len(used_p_map)
                    newP_list.extend(means[pv])
                uv = cu[c_corner]
                if uv not in used_u_map:
                    used_u_map[uv] = len(used_u_map)
                    newU_list.extend(U_pts[uv])
                pair = [0, 0]
                pair[v_off] = used_p_map[pv]
                pair[u_off] = used_u_map[uv]
                out_idx_list.extend(pair)
        n_v_in, n_v_out, n_u_out = len(P_pts), len(used_p_map), len(used_u_map)
        n_tri_out = len(kept_c)
        max_shift = max(
            (math.sqrt(sum((p[j] - means[cid][j]) ** 2 for j in range(3))) for p, cid in zip(P_pts, cl_list)),
            default=0.0,
        )

    edits = sorted([
        (ps, pe, " ".join(f"{v:.5f}" for v in newP_list)),
        (us, ue, " ".join(f"{v:.6f}" for v in newU_list)),
        (pm.start(1), pm.end(1), " ".join(str(v) for v in out_idx_list)),
    ], reverse=True)
    out = text
    for a, b, rep in edits:
        out = out[:a] + rep + out[b:]
    pid, uid = vsrc.group(1) + "-array", sem["TEXCOORD"][1] + "-array"
    out = re.sub(r'(<float_array id="%s" count=")\d+(")' % re.escape(pid), r"\g<1>%d\2" % len(newP_list), out)
    out = re.sub(r'(<float_array id="%s" count=")\d+(")' % re.escape(uid), r"\g<1>%d\2" % len(newU_list), out)
    out = re.sub(r'(<source id="%s".*?<accessor[^>]*count=")\d+(")' % re.escape(vsrc.group(1)),
                 r"\g<1>%d\2" % n_v_out, out, count=1, flags=re.S)
    out = re.sub(r'(<source id="%s".*?<accessor[^>]*count=")\d+(")' % re.escape(sem["TEXCOORD"][1]),
                 r"\g<1>%d\2" % n_u_out, out, count=1, flags=re.S)
    out = re.sub(r'(<triangles\b[^>]*count=")\d+(")', r"\g<1>%d\2" % n_tri_out, out, count=1)
    return out, {
        "triangles_in": n_tri,
        "triangles_out": n_tri_out,
        "vertices_in": n_v_in,
        "vertices_out": n_v_out,
        "cell_m": round(cell, 4),
        "max_shift_m": round(max_shift, 4),
    }


# --------------------------------------------------------------------------- OpenCV visualizers (lazy cv2/np)
def _bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def annotate_vp_front(
    img_bgr: Any,
    K: Sequence[Sequence[float]],
    T_base_from_cam: Sequence[Sequence[float]],
    resp: Mapping[str, Any],
    path_fit: Mapping[str, Any],
    cipo: Mapping[str, Any],
    fused: Mapping[str, Any],
    img_waypoints: Sequence[Tuple[float, float]] = (),
    out_wh: Tuple[int, int] = (1200, 520),
) -> Any:
    """Render VisionPilot annotated front camera: 2 m green corridor, waypoints, CIPO boxes, steering dial & bar."""
    import cv2  # noqa: PLC0415

    h0, w0 = img_bgr.shape[:2]
    out_w, out_h = out_wh
    sx, sy = out_w / float(w0), out_h / float(h0)
    out = cv2.resize(img_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA if w0 > out_w else cv2.INTER_CUBIC)
    K_s = scale_intrinsics(K, sx, sy)

    # 1) 2 m green RANSAC path corridor on road
    if path_fit.get("valid") and len(path_fit.get("centerline_xy") or []) >= 2:
        cline = densify_xy(path_fit["centerline_xy"], 0.8)
        hs = heading_along(cline)
        cam_x = float(T_base_from_cam[0][3])
        keep = [i for i, (x, _y) in enumerate(cline) if x > cam_x + 1.5]
        if len(keep) >= 2:
            left_pts, right_pts = [], []
            for i in keep:
                (x, y), h = cline[i], hs[i]
                nx, ny = -math.sin(h) * 1.0, math.cos(h) * 1.0
                left_pts.append((x + nx, y + ny, 0.0))
                right_pts.append((x - nx, y - ny, 0.0))
            poly_uv, poly_ok = project_points_pinhole(K_s, T_base_from_cam, left_pts + right_pts[::-1])
            if all(poly_ok):
                overlay = out.copy()
                pts_i = np.array([[int(u), int(v)] for u, v in poly_uv], dtype=np.int32)
                cv2.fillPoly(overlay, [pts_i], (60, 210, 80), cv2.LINE_AA)
                out = cv2.addWeighted(overlay, 0.36, out, 0.64, 0)
            mid_uv, mid_ok = project_points_pinhole(K_s, T_base_from_cam, [(cline[i][0], cline[i][1], 0.0) for i in keep])
            valid_mid = [[int(u), int(v)] for (u, v), ok in zip(mid_uv, mid_ok) if ok]
            if len(valid_mid) >= 2:
                cv2.polylines(out, [np.array(valid_mid, dtype=np.int32)], False, (90, 255, 110), 3, cv2.LINE_AA)

    # 2) Raw AutoSteer waypoint dots
    for u, v in img_waypoints:
        px, py = int(round(u * sx)), int(round(v * sy))
        if 0 <= px < out_w and 0 <= py < out_h:
            cv2.circle(out, (px, py), 3, (120, 255, 220), -1, cv2.LINE_AA)

    # 3) AutoSpeed CIPO boxes (Red L1, Orange L2, Blue L3)
    primary = cipo.get("primary")
    for d in cipo.get("detections") or []:
        cid = int(d["class_id"])
        col = _bgr(VP_CLASS_RGB.get(cid, (180, 180, 180)))
        x0, y0, x1, y1 = d["box_xyxy_input"]
        p0 = (int(round(x0 * sx)), int(round(y0 * sy)))
        p1 = (int(round(x1 * sx)), int(round(y1 * sy)))
        thick = 3 if (primary is d) else 2
        cv2.rectangle(out, p0, p1, col, thick, cv2.LINE_AA)
        dist = d.get("distance_m")
        lbl = f"{d['level_name']}" + (f" {dist:.1f}m" if dist is not None else f" {d['score']:.2f}")
        cv2.rectangle(out, (p0[0], max(0, p0[1] - 20)), (min(out_w - 1, p0[0] + len(lbl) * 8 + 8), p0[1]), col, -1)
        cv2.putText(out, lbl, (p0[0] + 4, max(14, p0[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)

    # 4) AutoDrive Steering-Wheel Dial (top-right) + CIPO distance bar (bottom-right)
    cx, cy, rad = out_w - 64, 62, 42
    cv2.circle(out, (cx, cy), rad + 6, (18, 22, 30), -1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), rad, (210, 220, 235), 2, cv2.LINE_AA)
    ang = math.radians(float(fused.get("steer_wheel_deg") or 0.0))
    for spoke in (0.0, 2.094, -2.094):
        a = ang - math.pi / 2.0 + spoke
        cv2.line(out, (cx, cy), (int(cx + rad * 0.85 * math.cos(a)), int(cy + rad * 0.85 * math.sin(a))),
                 (90, 240, 130) if spoke == 0.0 else (150, 165, 185), 3 if spoke == 0.0 else 2, cv2.LINE_AA)
    cv2.putText(out, f"{float(fused.get('steer_wheel_deg') or 0.0):+.0f} deg", (cx - 34, cy + rad + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    # CIPO distance bar
    bx0, by0, bw, bh = out_w - 220, out_h - 36, 200, 18
    cv2.rectangle(out, (bx0 - 6, by0 - 22), (bx0 + bw + 8, by0 + bh + 8), (18, 22, 30), -1)
    cv2.rectangle(out, (bx0, by0), (bx0 + bw, by0 + bh), (70, 80, 95), 1)
    cipo_d = fused.get("cipo_dist_m")
    if cipo_d is not None:
        frac = max(0.0, min(1.0, 1.0 - cipo_d / 80.0))
        bar_col = (50, 60, 245) if cipo_d < 15.0 else ((30, 165, 255) if cipo_d < 35.0 else (80, 220, 110))
        cv2.rectangle(out, (bx0 + 1, by0 + 1), (bx0 + int(bw * frac), by0 + bh - 1), bar_col, -1)
        d_txt = f"CIPO: {cipo_d:.1f} m"
    else:
        d_txt = "CIPO: CLEAR"
    cv2.putText(out, d_txt, (bx0, by0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    # Latency badge (top-left)
    call_ms = float((resp.get("timing_ms") or {}).get("total", 0.0))
    fps = (1000.0 / call_ms) if call_ms > 0.1 else 0.0
    badge = f"VisionPilot 3-in-1 | {call_ms:.1f} ms ({fps:.0f} FPS)"
    cv2.rectangle(out, (8, 8), (18 + len(badge) * 9, 34), (18, 22, 30), -1)
    cv2.putText(out, badge, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (110, 255, 145), 1, cv2.LINE_AA)
    return out


def annotate_ae_front(
    img_bgr: Any,
    K: Sequence[Sequence[float]],
    T_base_from_cam: Sequence[Sequence[float]],
    resp: Mapping[str, Any],
    *,
    logged_xy: Sequence[Sequence[float]] = (),
    metrics: Optional[Mapping[str, Mapping[str, float]]] = None,
    out_wh: Tuple[int, int] = (640, 360),
) -> Any:
    """Render AutoE2E annotated front camera: solid 0-5s plan, faint 5-6.4s extension, yellow dashed logged GT."""
    import cv2  # noqa: PLC0415

    h0, w0 = img_bgr.shape[:2]
    out_w, out_h = out_wh
    sx, sy = out_w / float(w0), out_h / float(h0)
    out = cv2.resize(img_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA if w0 > out_w else cv2.INTER_CUBIC)
    K_s = scale_intrinsics(K, sx, sy)
    solid_xy, faint_xy = split_autoe2e_trajectory(resp["trajectory"])
    cam_x = float(T_base_from_cam[0][3])

    def _draw_corridor(xy_pts: Sequence[Tuple[float, float]], color_bgr: Tuple[int, int, int], alpha: float, lw: int) -> None:
        nonlocal out
        pts = [p for p in densify_xy(xy_pts, 0.8) if p[0] > cam_x + 1.5]
        if len(pts) < 2:
            return
        hs = heading_along(pts)
        left = [(x - math.sin(h) * 0.9, y + math.cos(h) * 0.9, 0.0) for (x, y), h in zip(pts, hs)]
        right = [(x + math.sin(h) * 0.9, y - math.cos(h) * 0.9, 0.0) for (x, y), h in zip(pts, hs)]
        uv, ok = project_points_pinhole(K_s, T_base_from_cam, left + right[::-1])
        if all(ok):
            ov = out.copy()
            cv2.fillPoly(ov, [np.array([[int(u), int(v)] for u, v in uv], dtype=np.int32)], color_bgr, cv2.LINE_AA)
            out = cv2.addWeighted(ov, alpha, out, 1.0 - alpha, 0)
        c_uv, c_ok = project_points_pinhole(K_s, T_base_from_cam, [(x, y, 0.0) for x, y in pts])
        vpts = [[int(u), int(v)] for (u, v), k in zip(c_uv, c_ok) if k]
        if len(vpts) >= 2:
            cv2.polylines(out, [np.array(vpts, dtype=np.int32)], False, color_bgr, lw, cv2.LINE_AA)

    _draw_corridor(faint_xy, (210, 200, 120), 0.16, 2)
    _draw_corridor(solid_xy, (235, 240, 60), 0.36, 3)

    # Logged GT dashed yellow line
    if len(logged_xy) >= 2:
        gt_pts = [(float(x), float(y), 0.0) for x, y in densify_xy(logged_xy, 1.0) if float(x) > cam_x + 1.5]
        gt_uv, gt_ok = project_points_pinhole(K_s, T_base_from_cam, gt_pts)
        vgt = [(int(u), int(v)) for (u, v), k in zip(gt_uv, gt_ok) if k]
        for i in range(0, len(vgt) - 1, 2):
            cv2.line(out, vgt[i], vgt[i + 1], (0, 220, 255), 2, cv2.LINE_AA)

    call_ms = float((resp.get("timing_ms") or {}).get("total", 0.0))
    hz = (1000.0 / call_ms) if call_ms > 1.0 else 0.0
    badge = f"AutoE2E | {call_ms:.0f} ms ({hz:.2f} Hz)"
    cv2.rectangle(out, (8, 8), (18 + len(badge) * 9, 34), (18, 22, 30), -1)
    cv2.putText(out, badge, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 95), 1, cv2.LINE_AA)
    if metrics and "5s" in metrics:
        m5 = metrics["5s"]
        f_txt = f"5s ADE {m5['ade_m']:.2f}m | FDE {m5['fde_m']:.2f}m"
        cv2.rectangle(out, (8, out_h - 32), (18 + len(f_txt) * 8, out_h - 8), (18, 22, 30), -1)
        cv2.putText(out, f_txt, (14, out_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 235, 255), 1, cv2.LINE_AA)
    return out


def build_ae_camera_mosaic(
    images_bgr: Mapping[str, Any],
    *,
    tile_wh: Tuple[int, int] = (224, 160),
    map_context: Optional[Any] = None,
    route_mask: Optional[Any] = None,
    trajectory: Sequence[Sequence[float]] = (),
    logged_xy: Sequence[Sequence[float]] = (),
) -> Any:
    """Build 2x3 surround camera mosaic + optional right-side mini Lanelet2 BEV map inset."""
    import cv2  # noqa: PLC0415

    tw, th = tile_wh
    rows = []
    for row in AE_MOSAIC_LAYOUT:
        cells = []
        for cam in row:
            img = images_bgr.get(cam)
            if img is None:
                cell = np.zeros((th, tw, 3), dtype=np.uint8)
            else:
                cell = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            title = AE_MOSAIC_TITLES.get(cam, cam)
            cv2.rectangle(cell, (0, 0), (len(title) * 8 + 10, 20), (16, 20, 28), -1)
            cv2.putText(cell, title, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv2.LINE_AA)
            cv2.rectangle(cell, (0, 0), (tw - 1, th - 1), (45, 55, 70), 1)
            cells.append(cell)
        rows.append(np.hstack(cells))
    grid = np.vstack(rows)

    # Mini Lanelet2 HD map + route + trajectory BEV panel on the right
    bev_h = grid.shape[0]
    bev_w = int(round(bev_h * (AE_RASTER_W / float(AE_RASTER_H))))
    bev = np.full((bev_h, bev_w, 3), (14, 18, 26), dtype=np.uint8)
    sx, sy = bev_w / float(AE_RASTER_W), bev_h / float(AE_RASTER_H)
    if map_context is not None and np is not None:
        mc = np.asarray(map_context, dtype=np.float32)
        if mc.ndim == 3 and mc.shape[0] == 14:
            canvas = np.full((mc.shape[1], mc.shape[2], 3), (14, 18, 26), dtype=np.uint8)
            for ch in AE_MAP_RENDER_ORDER:
                mask = mc[ch] > 0.35
                if mask.any():
                    canvas[mask] = _bgr(AE_MAP_CHANNEL_RGB.get(ch, (110, 120, 140)))
            bev = cv2.resize(canvas, (bev_w, bev_h), interpolation=cv2.INTER_NEAREST)
    if route_mask is not None and np is not None:
        rm = np.asarray(route_mask, dtype=np.float32)
        if rm.ndim == 3 and rm.shape[0] == 2:
            rmask = cv2.resize((np.max(rm, axis=0) > 0.25).astype(np.uint8), (bev_w, bev_h), interpolation=cv2.INTER_NEAREST)
            bev[rmask > 0] = (45, 198, 255)

    def _xy_to_bev(x: float, y: float) -> Tuple[int, int]:
        r = AE_EGO_ROW - x / AE_RASTER_RES_M
        c = AE_EGO_COL - y / AE_RASTER_RES_M
        return int(round(c * sx)), int(round(r * sy))

    if len(logged_xy) >= 2:
        lpts = np.array([_xy_to_bev(float(x), float(y)) for x, y in logged_xy], dtype=np.int32)
        cv2.polylines(bev, [lpts], False, (0, 215, 255), 1, cv2.LINE_AA)
    if trajectory:
        solid, faint = split_autoe2e_trajectory(trajectory)
        if len(faint) >= 2:
            cv2.polylines(bev, [np.array([_xy_to_bev(x, y) for x, y in faint], dtype=np.int32)], False, (170, 175, 100), 1, cv2.LINE_AA)
        if len(solid) >= 2:
            cv2.polylines(bev, [np.array([_xy_to_bev(x, y) for x, y in solid], dtype=np.int32)], False, (240, 245, 65), 2, cv2.LINE_AA)
    ex, ey = _xy_to_bev(0.0, 0.0)
    cv2.circle(bev, (ex, ey), 4, (80, 255, 120), -1, cv2.LINE_AA)
    cv2.rectangle(bev, (0, 0), (bev_w - 1, bev_h - 1), (45, 55, 70), 1)
    cv2.putText(bev, "Lanelet2 + Plan", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv2.LINE_AA)
    return np.hstack([grid, bev])


# --------------------------------------------------------------------------- HuggingFace-style unified panels
def _blend_rect(img: Any, x0: int, y0: int, x1: int, y1: int, bgr: Tuple[int, int, int], alpha: float) -> None:
    import cv2  # noqa: PLC0415

    h, w = img.shape[:2]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    ov = np.empty_like(roi)
    ov[:] = bgr
    cv2.addWeighted(ov, alpha, roi, 1.0 - alpha, 0.0, roi)


def _interp_road_z(x_m: float, road_z_profile: Sequence[Sequence[float]]) -> float:
    """Piecewise-linear interpolation of 3D body-frame road elevation z(x) from `[(x_b, z_b), ...]`."""
    if not road_z_profile:
        return 0.0
    x = float(x_m)
    if x <= float(road_z_profile[0][0]):
        return float(road_z_profile[0][1])
    last_i = len(road_z_profile) - 1
    if x >= float(road_z_profile[last_i][0]):
        return float(road_z_profile[last_i][1])
    lo, hi = 0, last_i
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if float(road_z_profile[mid][0]) <= x:
            lo = mid
        else:
            hi = mid
    x0, z0 = float(road_z_profile[lo][0]), float(road_z_profile[lo][1])
    x1, z1 = float(road_z_profile[hi][0]), float(road_z_profile[hi][1])
    if x1 - x0 <= 1e-6:
        return z0
    return z0 + ((x - x0) / (x1 - x0)) * (z1 - z0)


def render_vp_hf_panel(
    img_bgr: Any,
    K: Sequence[Sequence[float]],
    T_base_from_cam: Sequence[Sequence[float]],
    resp: Mapping[str, Any],
    path_fit: Mapping[str, Any],
    cipo: Mapping[str, Any],
    fused: Mapping[str, Any],
    img_waypoints: Sequence[Tuple[float, float]] = (),
    *,
    curvature_history: Sequence[Tuple[float, float, float]] = (),
    driven_curv: float = 0.0,
    scene_label: str = "",
    t_sec: float = 0.0,
    chip: int = 0,
    out_wh: Tuple[int, int] = (1280, 720),
    closed_loop: bool = False,
    road_z_profile: Sequence[Sequence[float]] = (),
) -> Any:
    """Render Left-Top VisionPilot 2D sensor + projection panel matching the HuggingFace
    `changh95/vision_pilot-p150` demo video aesthetic (clean boxes, 15s curvature plot, steering dial).
    """
    import cv2  # noqa: PLC0415

    h0, w0 = img_bgr.shape[:2]
    out_w, out_h = out_wh
    sx, sy = out_w / float(w0), out_h / float(h0)
    out = cv2.resize(img_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA if w0 > out_w else cv2.INTER_CUBIC)
    K_s = scale_intrinsics(K, sx, sy)
    cam_x = float(T_base_from_cam[0][3])

    # 1) Vibrant translucent green 2m RANSAC corridor + raw AutoSteer dots
    if path_fit.get("valid") and len(path_fit["centerline_xy"]) >= 2:
        pts = [p for p in densify_xy(path_fit["centerline_xy"], 0.8) if p[0] > cam_x + 1.5]
        if len(pts) >= 2:
            hs = heading_along(pts)
            left = [(x - math.sin(h) * 1.0, y + math.cos(h) * 1.0, _interp_road_z(x, road_z_profile)) for (x, y), h in zip(pts, hs)]
            right = [(x + math.sin(h) * 1.0, y - math.cos(h) * 1.0, _interp_road_z(x, road_z_profile)) for (x, y), h in zip(pts, hs)]
            uv_l, ok_l = project_points_pinhole(K_s, T_base_from_cam, left)
            uv_r, ok_r = project_points_pinhole(K_s, T_base_from_cam, right)
            vis_l, vis_r = [], []
            for (ul, vl), kl, (ur, vr), kr in zip(uv_l, ok_l, uv_r, ok_r):
                if kl and kr:
                    vis_l.append([int(round(ul)), int(round(vl))])
                    vis_r.append([int(round(ur)), int(round(vr))])
            if len(vis_l) >= 2:
                ov = out.copy()
                poly = np.array(vis_l + vis_r[::-1], dtype=np.int32)
                cv2.fillPoly(ov, [poly], (60, 210, 68))
                out = cv2.addWeighted(ov, 0.44, out, 0.56, 0.0)

    for u, v in img_waypoints:
        px, py = int(round(u * sx)), int(round(v * sy))
        if 0 <= px < out_w and 0 <= py < out_h:
            cv2.circle(out, (px, py), 3, (95, 255, 115), -1, cv2.LINE_AA)

    # 2) Clean, uncluttered AutoSpeed bounding boxes (HF style: blue L3 boxes WITHOUT text spam!)
    dets = cipo.get("detections") or []
    # Draw L3 first, then L2, then L1 CIPO on top
    for target_cls in (3, 2, 1):
        for d in dets:
            cid = int(d["class_id"])
            if cid != target_cls:
                continue
            x1, y1, x2, y2 = d["box_xyxy_input"]
            p1 = (max(0, min(out_w - 1, int(round(x1 * sx)))), max(0, min(out_h - 1, int(round(y1 * sy)))))
            p2 = (max(0, min(out_w - 1, int(round(x2 * sx)))), max(0, min(out_h - 1, int(round(y2 * sy)))))
            if cid == 3:
                cv2.rectangle(out, p1, p2, (240, 195, 65), 2, cv2.LINE_AA)  # clean sky-blue BGR
            elif cid == 2:
                cv2.rectangle(out, p1, p2, (50, 165, 255), 3, cv2.LINE_AA)  # amber/orange BGR
                lbl = f"cut-in (L2) {d['score']:.2f}"
                cv2.putText(out, lbl, (p1[0], max(50, p1[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (50, 165, 255), 2, cv2.LINE_AA)
            else:
                cv2.rectangle(out, p1, p2, (48, 56, 245), 4, cv2.LINE_AA)   # thick red BGR
                lbl = f"in-path (L1) {d['score']:.2f}"
                cv2.putText(out, lbl, (max(4, p1[0] - 4), max(50, p1[1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.56, (58, 66, 250), 2, cv2.LINE_AA)
                if d.get("distance_m") is not None:
                    d_txt = f"{d['distance_m']:.0f} m"
                    bx0, by0 = min(out_w - 78, p2[0] + 6), min(out_h - 72, p2[1] - 18)
                    cv2.rectangle(out, (bx0, by0), (bx0 + 68, by0 + 24), (40, 48, 225), -1)
                    cv2.putText(out, d_txt, (bx0 + 8, by0 + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    # 3) Top semi-transparent header bar (exact HF demo video style + clean live Device ms badge)
    _blend_rect(out, 0, 0, out_w, 42, (12, 16, 22), 0.76)
    cv2.putText(out, f"VisionPilot 3-in-1 (Chip {chip})",
                (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 248, 252), 2, cv2.LINE_AA)
    tm = resp.get("timing_ms") or {}
    dev_ms = float(tm.get("device", 0.0))
    dev_fps = (1000.0 / dev_ms) if dev_ms > 0.05 else 0.0
    badge = f"Device: {dev_ms:.1f} ms ({dev_fps:.0f} FPS)"
    (bw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
    bx = 365
    cv2.rectangle(out, (bx - 10, 7), (bx + bw + 10, 35), (16, 52, 26), -1)
    cv2.rectangle(out, (bx - 10, 7), (bx + bw + 10, 35), (90, 235, 115), 2)
    cv2.putText(out, badge, (bx, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (125, 255, 140), 2, cv2.LINE_AA)
    right_hdr = f"{scene_label}   t = {t_sec:4.1f} s"
    (rw, _), _ = cv2.getTextSize(right_hdr, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
    cv2.putText(out, right_hdr, (out_w - rw - 14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (225, 232, 240), 1, cv2.LINE_AA)

    # 4) Top-right 15s scrolling curvature plot (HF style)
    px0, py0, pw, ph = out_w - 336, 54, 322, 126
    _blend_rect(out, px0, py0, px0 + pw, py0 + ph, (14, 18, 24), 0.72)
    cv2.rectangle(out, (px0, py0), (px0 + pw, py0 + ph), (95, 108, 124), 1)
    cv2.putText(out, "curvature (+-0.06 1/m, 15 s)", (px0 + 8, py0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (225, 232, 240), 1, cv2.LINE_AA)
    mid_y = py0 + 24 + (ph - 30) // 2
    cv2.line(out, (px0 + 4, mid_y), (px0 + pw - 4, mid_y), (80, 90, 104), 1)
    if curvature_history:
        hist = list(curvature_history[-150:])
        n_h = len(hist)
        max_k = 0.06
        half_h = (ph - 34) * 0.5
        def _draw_series(col_idx: int, color_bgr: Tuple[int, int, int], thick: int) -> None:
            pts_c = []
            for idx_k, row_k in enumerate(hist):
                xx = px0 + 6 + int(round((pw - 12) * (idx_k + (150 - n_h)) / 149.0))
                val = max(-max_k, min(max_k, float(row_k[col_idx])))
                yy = int(round(mid_y - (val / max_k) * half_h))
                pts_c.append([xx, yy])
            if len(pts_c) >= 2:
                cv2.polylines(out, [np.array(pts_c, dtype=np.int32)], False, color_bgr, thick, cv2.LINE_AA)
        _draw_series(0, (235, 238, 242), 1)  # white: driven (logged poses)
        _draw_series(1, (140, 235, 155), 1)  # light green: AutoSteer path
        _draw_series(2, (60, 240, 85), 2)    # bright green: VisionPilot fused

    # 3-line legend directly below curvature plot
    ly = py0 + ph + 16
    _blend_rect(out, px0, py0 + ph + 2, px0 + 220, ly + 42, (12, 16, 22), 0.55)
    driven_leg = "ego actual (closed-loop)" if closed_loop else "driven (logged poses)"
    cv2.putText(out, driven_leg, (px0 + 6, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(out, "AutoSteer path", (px0 + 6, ly + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 235, 155), 1, cv2.LINE_AA)
    cv2.putText(out, "VisionPilot fused (Steer+Drive)", (px0 + 6, ly + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (65, 245, 90), 1, cv2.LINE_AA)

    # 5) Middle-right circular steering-wheel dial + degree readout (HF style)
    cx, cy, rad = out_w - 86, ly + 104, 56
    _blend_rect(out, cx - rad - 4, cy - rad - 4, cx + rad + 4, cy + rad + 4, (12, 16, 22), 0.0)
    ov_d = out.copy()
    cv2.circle(ov_d, (cx, cy), rad, (42, 46, 52), -1, cv2.LINE_AA)
    out = cv2.addWeighted(ov_d, 0.72, out, 0.28, 0.0)
    cv2.circle(out, (cx, cy), rad, (220, 226, 234), 2, cv2.LINE_AA)
    for deg_t in (-90, -45, 0, 45, 90):
        a = math.radians(-90 - deg_t)
        cv2.line(out, (cx + int((rad - 8) * math.cos(a)), cy + int((rad - 8) * math.sin(a))),
                 (cx + int((rad - 1) * math.cos(a)), cy + int((rad - 1) * math.sin(a))), (175, 182, 192), 1, cv2.LINE_AA)
    driven_deg = curvature_to_steering_wheel_deg(driven_curv)
    ad_k = float((resp.get("autodrive") or {}).get("curvature_per_m") or 0.0)
    ad_deg = curvature_to_steering_wheel_deg(ad_k)
    fused_deg = float(fused.get("steering_wheel_deg", fused.get("steer_wheel_deg", 0.0)))
    for dg, col_n, thk in ((driven_deg, (235, 240, 245), 2), (fused_deg, (65, 245, 85), 4)):
        ang = math.radians(-90.0 - max(-135.0, min(135.0, dg)))
        cv2.line(out, (cx, cy), (cx + int((rad - 8) * math.cos(ang)), cy + int((rad - 8) * math.sin(ang))), col_n, thk, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), 5, (215, 222, 230), -1, cv2.LINE_AA)

    ry = cy + rad + 18
    _blend_rect(out, out_w - 208, ry - 14, out_w - 14, ry + 40, (12, 16, 22), 0.62)
    drv_lbl = "ego      " if closed_loop else "driven   "
    cv2.putText(out, f"{drv_lbl} {driven_deg:+4.0f} deg", (out_w - 200, ry),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 245), 1, cv2.LINE_AA)
    cv2.putText(out, f"AutoDrive {ad_deg:+4.0f} deg", (out_w - 200, ry + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (175, 225, 250), 1, cv2.LINE_AA)
    cv2.putText(out, f"fused     {fused_deg:+4.0f} deg", (out_w - 200, ry + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (75, 245, 95), 1, cv2.LINE_AA)

    # 6) Bottom translucent telemetry bar (matching HF video)
    _blend_rect(out, 0, out_h - 58, out_w, out_h, (10, 14, 20), 0.72)
    ad = resp.get("autodrive") or {}
    cipo_d = fused.get("cipo_dist_m")
    cipo_s = f"CIPO {cipo_d:.1f} m" if cipo_d is not None else "CIPO none"
    fp = ad.get("flag_prob")
    fp_s = f" (p={float(fp):.2f})" if fp is not None else ""
    cnt = cipo.get("counts") or {"l1": 0, "l2": 0, "l3": 0}
    l1_d = (cipo.get("best_l1") or {}).get("distance_m")
    l1_s = f"closest in-path object {l1_d:.0f} m" if l1_d is not None else "no in-path object"
    line1 = f"{cipo_s}{fp_s}  |  red: in-path (L1) {cnt['l1']}   orange: cut-in (L2) {cnt['l2']}   blue: other {cnt['l3']}   |  {l1_s}"
    line2 = (
        "CARLA 1.0 Closed-Loop Simulator (Blackhole Chip 2 & 3 + tt-raster)  |  live 54 deg RGB camera, 10 Hz"
        if closed_loop
        else "KITScenes Multimodal (KIT-MRT), CC BY-NC 4.0, kitscenes.com  |  virtual 54 deg front camera, 10 Hz"
    )
    cv2.putText(out, line1, (14, out_h - 33), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 250), 1, cv2.LINE_AA)
    cv2.putText(out, line2, (14, out_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 200, 214), 1, cv2.LINE_AA)
    return out


def render_ae_hf_panel(
    front_bgr: Any,
    K_front: Sequence[Sequence[float]],
    T_base_from_cam: Sequence[Sequence[float]],
    surround_bgr: Mapping[str, Any],
    map_context: Any,
    route_mask: Any,
    resp: Optional[Mapping[str, Any]],
    *,
    logged_xy: Sequence[Sequence[float]] = (),
    ego_history_64x4: Sequence[float] = (),
    ego_history_xy: Sequence[Tuple[float, float]] = (),
    speed_kmh: float = 0.0,
    metrics: Optional[Mapping[str, Mapping[str, float]]] = None,
    scene_label: str = "",
    t_sec: float = 0.0,
    plan_t_sec: float = 0.0,
    chip: int = 1,
    out_wh: Tuple[int, int] = (1280, 1396),
    closed_loop: bool = False,
    road_z_profile: Sequence[Sequence[float]] = (),
) -> Any:
    """Render the Right-half AutoE2E multi-panel dashboard matching the HuggingFace
    `changh95/auto_e2e-p150` demo video aesthetic:
      - Header + glowing green Device ms (FPS) pill + scene & live timestamps
      - Front camera (16:9) with green 5s/6.4s plan + white dashed logged GT
      - 6 Surround Camera Inputs (2x3 crisp tiles, FRONT highlighted)
      - Tall HD Semantic Map (14 ch) + Route (2 ch) + BEV Plan (80m..0m grid, ego car, history, legend)
      - 6.4s Ego-Motion History sparklines (Speed / Accel / Yaw & Curv)
    """
    import cv2  # noqa: PLC0415

    W, H = out_wh
    canvas = np.full((H, W, 3), (17, 20, 27), dtype=np.uint8)  # sleek obsidian BGR
    hdr_h = 46
    ftr_h = 44
    hist_h = 340
    main_y0 = hdr_h + 6
    main_h = H - hdr_h - ftr_h - hist_h - 18  # ~942 px
    left_w = int(round(W * 0.64))             # 819 px
    right_x0 = left_w + 10
    right_w = W - right_x0 - 8                # ~443 px

    # ---- 1) Top Header Bar ------------------------------------------------
    cv2.rectangle(canvas, (0, 0), (W, hdr_h), (12, 15, 22), -1)
    cv2.line(canvas, (0, hdr_h - 1), (W, hdr_h - 1), (42, 52, 68), 1)
    cv2.putText(canvas, f"AutoE2E (Reactive v1.0) on Blackhole Chip {chip}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (242, 246, 252), 2, cv2.LINE_AA)

    dev_ms = float(((resp or {}).get("timing_ms") or {}).get("device", 0.0))
    dev_fps = (1000.0 / dev_ms) if dev_ms > 1.0 else 0.0
    pill_txt = f"Device: {dev_ms:.1f} ms ({dev_fps:.2f} FPS)" if dev_ms > 0 else "Device: warming..."
    (pw, _), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    px = 505
    cv2.rectangle(canvas, (px - 10, 8), (px + pw + 10, 38), (18, 52, 28), -1)
    cv2.rectangle(canvas, (px - 10, 8), (px + pw + 10, 38), (85, 235, 115), 2)
    cv2.putText(canvas, pill_txt, (px, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 145), 2, cv2.LINE_AA)

    short_lbl = (
        scene_label.replace("Dual-Ego: ", "")
        .replace(" AutoE2E (Chip 1)", "")
        .replace(" road", "")
        .replace(" (2 intersection turns)", ", turns")
    )
    r_txt = (
        f"{short_lbl}  t={t_sec:4.1f}s  p150@{plan_t_sec:4.1f}s (live)"
        if closed_loop
        else f"{short_lbl}   t={t_sec:4.1f}s   plan@{plan_t_sec:4.1f}s (2 Hz)"
    )
    (rw, _), _ = cv2.getTextSize(r_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(canvas, r_txt, (W - rw - 12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 220, 232), 1, cv2.LINE_AA)

    # ---- 2) Upper-Left: Front Camera (16:9) + green 5s/6.4s corridor ------
    fx0, fy0 = 8, main_y0
    fw = left_w - 10
    fh = int(round(fw * 9.0 / 16.0))  # ~455 px (exact 16:9)
    if front_bgr is not None:
        h0, w0 = front_bgr.shape[:2]
        fimg = cv2.resize(front_bgr, (fw, fh), interpolation=cv2.INTER_AREA if w0 > fw else cv2.INTER_CUBIC)
        sx, sy = fw / float(w0), fh / float(h0)
        K_s = scale_intrinsics(K_front, sx, sy)
        cam_x = float(T_base_from_cam[0][3])
        if resp and resp.get("trajectory"):
            solid_xy, faint_xy = split_autoe2e_trajectory(resp["trajectory"])
            def _draw_cor(xy_pts: Sequence[Tuple[float, float]], col_bgr: Tuple[int, int, int], alpha: float) -> None:
                nonlocal fimg
                pts = [p for p in densify_xy(xy_pts, 0.8) if p[0] > cam_x + 1.5]
                if len(pts) < 2:
                    return
                hs = heading_along(pts)
                left = [(x - math.sin(h) * 0.95, y + math.cos(h) * 0.95, _interp_road_z(x, road_z_profile)) for (x, y), h in zip(pts, hs)]
                right = [(x + math.sin(h) * 0.95, y - math.cos(h) * 0.95, _interp_road_z(x, road_z_profile)) for (x, y), h in zip(pts, hs)]
                uv_l, ok_l = project_points_pinhole(K_s, T_base_from_cam, left)
                uv_r, ok_r = project_points_pinhole(K_s, T_base_from_cam, right)
                vis_l, vis_r = [], []
                for (ul, vl), kl, (ur, vr), kr in zip(uv_l, ok_l, uv_r, ok_r):
                    if kl and kr:
                        vis_l.append([int(round(ul)), int(round(vl))])
                        vis_r.append([int(round(ur)), int(round(vr))])
                if len(vis_l) >= 2:
                    ov = fimg.copy()
                    cv2.fillPoly(ov, [np.array(vis_l + vis_r[::-1], dtype=np.int32)], col_bgr)
                    fimg = cv2.addWeighted(ov, alpha, fimg, 1.0 - alpha, 0.0)
            _draw_cor(faint_xy, (80, 195, 90), 0.24)
            _draw_cor(solid_xy, (65, 225, 78), 0.48)
        # White dashed logged GT / lane-ref path on 3D road surface
        gt_pts = [p for p in densify_xy(logged_xy, 1.0) if p[0] > cam_x + 1.5]
        if len(gt_pts) >= 2:
            uv_gt, ok_gt = project_points_pinhole(
                K_s, T_base_from_cam, [(x, y, _interp_road_z(x, road_z_profile) + 0.03) for x, y in gt_pts]
            )
            vis_gt = [(int(round(u)), int(round(v))) for (u, v), k in zip(uv_gt, ok_gt) if k]
            for j in range(0, len(vis_gt) - 1, 2):
                cv2.line(fimg, vis_gt[j], vis_gt[j + 1], (245, 248, 252), 2, cv2.LINE_AA)
        canvas[fy0:fy0 + fh, fx0:fx0 + fw] = fimg
    cv2.rectangle(canvas, (fx0, fy0), (fx0 + fw, fy0 + fh), (52, 62, 78), 1)

    # Telemetry bar directly under front camera
    bar_y = fy0 + fh + 2
    bar_h = 30
    cv2.rectangle(canvas, (fx0, bar_y), (fx0 + fw, bar_y + bar_h), (22, 26, 35), -1)
    m5 = (metrics or {}).get("5s")
    if closed_loop:
        gt_s = f"5s: ADE {m5['ade_m']:.2f}m / FDE {m5['fde_m']:.2f}m" if m5 else "5s: --"
        stat_line = f"ego {speed_kmh:4.1f} km/h | green: p150+corridor | white: lane ref | {gt_s}"
    else:
        gt_s = f"5s vs logged: ADE {m5['ade_m']:.2f} m / FDE {m5['fde_m']:.2f} m" if m5 else "5s vs logged: --"
        stat_line = f"ego {speed_kmh:4.1f} km/h  |  green: p150 (5s/6.4s)   white dashed: logged  |  {gt_s}"
    cv2.putText(canvas, stat_line, (fx0 + 10, bar_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 228, 238), 1, cv2.LINE_AA)

    # ---- 3) Lower-Left: 6 Surround Camera Inputs (2x3 crisp tiles) --------
    s_y0 = bar_y + bar_h + 10
    s_h = (main_y0 + main_h) - s_y0
    cv2.rectangle(canvas, (fx0, s_y0), (fx0 + fw, s_y0 + s_h), (20, 24, 32), -1)
    cv2.rectangle(canvas, (fx0, s_y0), (fx0 + fw, s_y0 + s_h), (46, 56, 72), 1)
    sur_hdr = (
        "6 Live CARLA Surround Cameras (True-AR -> BEVFormer V2 T8, 8-frame history @ 2 Hz)"
        if closed_loop
        else "6 Surround Camera Inputs (512x512 + 1024x1024 front -> BEVFormer V2 T8, 8-frame history @ 2 Hz)"
    )
    cv2.putText(canvas, sur_hdr,
                (fx0 + 10, s_y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (195, 206, 220), 1, cv2.LINE_AA)
    grid_y0 = s_y0 + 28
    grid_h = s_h - 34
    pad = 6
    tw = (fw - pad * 4) // 3
    th = (grid_h - pad * 3) // 2
    cam_layout = [
        [("front_left", "FRONT LEFT", False), ("front", "FRONT (1024+512)", True), ("front_right", "FRONT RIGHT", False)],
        [("rear_left", "REAR LEFT", False), ("rear", "REAR", False), ("rear_right", "REAR RIGHT", False)],
    ]
    for r_i, row_cams in enumerate(cam_layout):
        for c_i, (ckey, clbl, is_hi) in enumerate(row_cams):
            tx = fx0 + pad + c_i * (tw + pad)
            ty = grid_y0 + pad + r_i * (th + pad)
            im_c = surround_bgr.get(ckey)
            if im_c is not None and tw > 10 and th > 10:
                tile = cv2.resize(
                    im_c, (tw, th),
                    interpolation=cv2.INTER_AREA if im_c.shape[1] > tw else cv2.INTER_CUBIC,
                )
                canvas[ty:ty + th, tx:tx + tw] = tile
            else:
                cv2.rectangle(canvas, (tx, ty), (tx + tw, ty + th), (28, 34, 44), -1)
            _blend_rect(canvas, tx, ty, tx + min(tw, len(clbl) * 8 + 14), ty + 20, (12, 16, 24), 0.78)
            cv2.putText(canvas, clbl, (tx + 5, ty + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                        (245, 220, 90) if is_hi else (225, 232, 242), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (tx, ty), (tx + tw - 1, ty + th - 1),
                          (245, 210, 60) if is_hi else (58, 68, 84), 2 if is_hi else 1)

    # ---- 4) Upper-Right: Tall HD Semantic Map (14 ch) + Route + BEV Plan --
    bx0, by0, bw_p, bh_p = right_x0, main_y0, right_w, main_h
    cv2.rectangle(canvas, (bx0, by0), (bx0 + bw_p, by0 + bh_p), (15, 19, 27), -1)
    cv2.rectangle(canvas, (bx0, by0), (bx0 + bw_p, by0 + bh_p), (52, 62, 78), 1)
    cv2.putText(canvas, "HD Semantic Map (14 ch) + Route (2 ch) + BEV Plan",
                (bx0 + 10, by0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 224, 236), 1, cv2.LINE_AA)

    bev_x0, bev_y0 = bx0 + 4, by0 + 30
    bev_w, bev_h = bw_p - 8, bh_p - 34
    bev = np.full((bev_h, bev_w, 3), (18, 22, 30), dtype=np.uint8)
    # Show forward range -15m..+95m (110m vertical) and lateral +-30m (60m horizontal) for tall HF look!
    x_min_m, x_max_m = -15.0, 95.0
    y_half_m = 28.0
    r_top = max(0, int(round(AE_EGO_ROW - x_max_m / AE_RASTER_RES_M)))
    r_bot = min(AE_RASTER_H, int(round(AE_EGO_ROW - x_min_m / AE_RASTER_RES_M)))
    c_left = max(0, int(round(AE_EGO_COL - y_half_m / AE_RASTER_RES_M)))
    c_right = min(AE_RASTER_W, int(round(AE_EGO_COL + y_half_m / AE_RASTER_RES_M)))

    if map_context is not None and np is not None:
        mc = np.asarray(map_context, dtype=np.float32)
        if mc.ndim == 3 and mc.shape[0] == 14:
            sub_mc = mc[:, r_top:r_bot, c_left:c_right]
            sh_r, sw_c = sub_mc.shape[1], sub_mc.shape[2]
            mcan = np.full((sh_r, sw_c, 3), (18, 22, 30), dtype=np.uint8)
            # BGR cool steel-blue/silver palette matching AutoE2E HuggingFace demo video
            hf_palette = {
                9: (68, 52, 42),
                7: (76, 58, 46),
                0: (88, 68, 54),
                8: (108, 84, 66),
                1: (166, 146, 130),
                2: (210, 192, 176),
                3: (238, 224, 210),
                4: (80, 210, 245),
                5: (85, 95, 225),
                6: (210, 192, 176),
                11: (75, 145, 235),
                12: (205, 120, 205),
                13: (185, 168, 155),
            }
            for ch in AE_MAP_RENDER_ORDER:
                msk = sub_mc[ch] > 0.35
                if msk.any():
                    mcan[msk] = hf_palette.get(ch, (110, 124, 142))
            bev = cv2.resize(mcan, (bev_w, bev_h), interpolation=cv2.INTER_NEAREST)

    if route_mask is not None and np is not None:
        rm = np.asarray(route_mask, dtype=np.float32)
        if rm.ndim == 3 and rm.shape[0] == 2:
            sub_rm = (np.max(rm[:, r_top:r_bot, c_left:c_right], axis=0) > 0.25).astype(np.uint8)
            rmask = cv2.resize(sub_rm, (bev_w, bev_h), interpolation=cv2.INTER_NEAREST) > 0
            ov_r = bev.copy()
            ov_r[rmask] = (230, 175, 45)  # sky-cyan route corridor BGR matching HF video
            bev = cv2.addWeighted(ov_r, 0.52, bev, 0.48, 0.0)

    def _xy_to_bev(x_m: float, y_m: float) -> Tuple[int, int]:
        u_f = ((AE_EGO_COL - y_m / AE_RASTER_RES_M) - c_left) / float(max(1, c_right - c_left))
        v_f = ((AE_EGO_ROW - x_m / AE_RASTER_RES_M) - r_top) / float(max(1, r_bot - r_top))
        return int(round(u_f * (bev_w - 1))), int(round(v_f * (bev_h - 1)))

    # Horizontal distance gridlines: 80m, 60m, 40m, 20m, 0m (HF style)
    for xm in (0.0, 20.0, 40.0, 60.0, 80.0):
        _, gy = _xy_to_bev(xm, 0.0)
        if 12 <= gy <= bev_h - 12:
            cv2.line(bev, (0, gy), (bev_w - 1, gy), (48, 56, 70), 1)
            cv2.putText(bev, f"{int(xm)} m", (8, gy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 176, 192), 1, cv2.LINE_AA)

    # Ego history tail (orange), logged future (white), p150 plan (bright green 5s + faint 6.4s)
    if len(ego_history_xy) >= 2:
        hpts = np.array([_xy_to_bev(x, y) for x, y in ego_history_xy], dtype=np.int32)
        cv2.polylines(bev, [hpts], False, (35, 165, 255), 2, cv2.LINE_AA)  # orange BGR
    if len(logged_xy) >= 2:
        lpts = np.array([_xy_to_bev(float(x), float(y)) for x, y in logged_xy], dtype=np.int32)
        cv2.polylines(bev, [lpts], False, (240, 244, 250), 2, cv2.LINE_AA)  # white logged future
    if resp and resp.get("trajectory"):
        fwd_traj = [r for r in resp["trajectory"] if float(r[0]) >= -0.25]
        solid, faint = split_autoe2e_trajectory(fwd_traj if fwd_traj else resp["trajectory"])
        if len(faint) >= 2:
            cv2.polylines(bev, [np.array([_xy_to_bev(x, y) for x, y in faint], dtype=np.int32)], False, (75, 175, 85), 2, cv2.LINE_AA)
        if len(solid) >= 2:
            cv2.polylines(bev, [np.array([_xy_to_bev(x, y) for x, y in solid], dtype=np.int32)], False, (65, 245, 75), 3, cv2.LINE_AA)

    # Yellow ego vehicle rectangle at (0, 0)
    ex, ey = _xy_to_bev(0.0, 0.0)
    cv2.rectangle(bev, (ex - 6, ey - 13), (ex + 6, ey + 13), (40, 225, 255), -1)
    cv2.rectangle(bev, (ex - 6, ey - 13), (ex + 6, ey + 13), (20, 24, 30), 1)

    # Top-right compact legend box inside BEV (HF style)
    lg_w, lg_h = 172, 108
    lg_x0, lg_y0 = bev_w - lg_w - 8, 8
    _blend_rect(bev, lg_x0, lg_y0, lg_x0 + lg_w, lg_y0 + lg_h, (12, 16, 22), 0.80)
    cv2.rectangle(bev, (lg_x0, lg_y0), (lg_x0 + lg_w, lg_y0 + lg_h), (72, 84, 102), 1)
    legend_rows = [
        ("p150 plan (5 s)", (65, 245, 75)),
        ("lane centerline" if closed_loop else "logged future", (240, 244, 250)),
        ("ego history (6.4 s)", (35, 165, 255)),
        ("route corridor", (230, 175, 45)),
        ("OpenDRIVE HD map" if closed_loop else "Lanelet2 HD map", (175, 190, 210)),
    ]
    for li, (ltxt, lcol) in enumerate(legend_rows):
        ly_i = lg_y0 + 18 + li * 20
        cv2.line(bev, (lg_x0 + 8, ly_i - 4), (lg_x0 + 24, ly_i - 4), lcol, 3, cv2.LINE_AA)
        cv2.putText(bev, ltxt, (lg_x0 + 30, ly_i), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 232, 242), 1, cv2.LINE_AA)

    canvas[bev_y0:bev_y0 + bev_h, bev_x0:bev_x0 + bev_w] = bev

    # ---- 5) Bottom Band: Ego-Motion History (6.4 s @ 10 Hz) Sparklines ----
    ey0 = main_y0 + main_h + 10
    ex0, ew = 8, W - 16
    cv2.rectangle(canvas, (ex0, ey0), (ex0 + ew, ey0 + hist_h), (18, 22, 30), -1)
    cv2.rectangle(canvas, (ex0, ey0), (ex0 + ew, ey0 + hist_h), (52, 62, 78), 1)
    cv2.putText(canvas, "Ego-Motion History (6.4 s @ 10 Hz)", (ex0 + 12, ey0 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (225, 232, 242), 1, cv2.LINE_AA)
    meta = (resp or {}).get("meta") or {}
    flags_txt = (f"map:{'ON' if meta.get('map_valid') else 'OFF'}   "
                 f"route:{'ON' if meta.get('route_valid') else 'OFF'}   "
                 f"history:{meta.get('history_steps', 0)}/7")
    (fw_t, _), _ = cv2.getTextSize(flags_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.putText(canvas, flags_txt, (ex0 + ew - fw_t - 14, ey0 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (95, 240, 120), 1, cv2.LINE_AA)

    # Parse 64 x [speed_mps, accel_mps2, yaw_rate_rad_s, curvature_1_m]
    hist_rows = []
    if len(ego_history_64x4) >= 4:
        n_s = len(ego_history_64x4) // 4
        for idx_s in range(n_s):
            hist_rows.append((
                float(ego_history_64x4[idx_s * 4]) * 3.6,
                float(ego_history_64x4[idx_s * 4 + 1]),
                math.degrees(float(ego_history_64x4[idx_s * 4 + 2])),
                float(ego_history_64x4[idx_s * 4 + 3]),
            ))
    if not hist_rows:
        hist_rows = [(speed_kmh, 0.0, 0.0, 0.0)] * 64

    cur_v, cur_a, cur_yr, cur_k = hist_rows[-1]
    sp_top = ey0 + 36
    sp_each = (hist_h - 60) // 3
    spark_specs = [
        ("Speed", f"{cur_v:5.1f} km/h", [r[0] for r in hist_rows], 0.0, max(50.0, max(r[0] for r in hist_rows) + 5.0), (240, 200, 70)),
        ("Accel", f"{cur_a:+5.2f} m/s2", [r[1] for r in hist_rows], -4.0, 4.0, (75, 235, 95)),
        ("Yaw / Curv", f"{cur_yr:+5.1f} deg/s   {cur_k:+.3f}/m", [r[2] for r in hist_rows], -25.0, 25.0, (55, 185, 250)),
    ]
    for si, (stitle, sval, series, vmin, vmax, scol) in enumerate(spark_specs):
        sy0 = sp_top + si * sp_each
        sy1 = sy0 + sp_each - 8
        cv2.rectangle(canvas, (ex0 + 12, sy0), (ex0 + ew - 12, sy1), (13, 16, 23), -1)
        cv2.rectangle(canvas, (ex0 + 12, sy0), (ex0 + ew - 12, sy1), (40, 48, 62), 1)
        cv2.putText(canvas, stitle, (ex0 + 22, sy0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 196, 210), 1, cv2.LINE_AA)
        (svw, _), _ = cv2.getTextSize(sval, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        cv2.putText(canvas, sval, (ex0 + ew - svw - 24, sy0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, scol, 1, cv2.LINE_AA)
        # Zero baseline if inside range
        if vmin < 0.0 < vmax:
            zy = sy1 - 8 - int(round(((0.0 - vmin) / (vmax - vmin)) * max(1, (sy1 - sy0 - 30))))
            cv2.line(canvas, (ex0 + 18, zy), (ex0 + ew - 18, zy), (46, 54, 68), 1)
        pts_s = []
        span = max(1e-6, vmax - vmin)
        plot_w = ew - 36
        plot_h = max(8, sy1 - sy0 - 32)
        for pi, val in enumerate(series):
            px_s = ex0 + 18 + int(round(plot_w * pi / float(max(1, len(series) - 1))))
            clamped = max(vmin, min(vmax, float(val)))
            py_s = sy1 - 6 - int(round(((clamped - vmin) / span) * plot_h))
            pts_s.append([px_s, py_s])
        if len(pts_s) >= 2:
            cv2.polylines(canvas, [np.array(pts_s, dtype=np.int32)], False, scol, 2, cv2.LINE_AA)

    cv2.putText(canvas, "-6.4 s", (ex0 + 14, ey0 + hist_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (145, 155, 170), 1, cv2.LINE_AA)
    cv2.putText(canvas, "now", (ex0 + ew - 42, ey0 + hist_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (145, 155, 170), 1, cv2.LINE_AA)

    # ---- 6) Footer Attribution --------------------------------------------
    fy_ft = H - ftr_h
    if closed_loop:
        ft1 = f"Model inputs: 6 live CARLA cameras + 14-ch OpenDRIVE map + 2-ch route + 6.4 s closed-loop history -> Blackhole Chip {chip}"
        ft2 = "CARLA 1.0 Closed-Loop Simulator on Tenstorrent Blackhole Chip 2 & 3 (Forward Shading + tt-raster)"
    else:
        ft1 = f"Model inputs: 6 surround cameras + 14-ch Lanelet2 map + 2-ch route corridor + 6.4 s ego-motion history -> Blackhole Chip {chip}"
        ft2 = "KITScenes Multimodal (KIT-MRT), CC BY-NC 4.0, kitscenes.com  |  val scenes (Frankfurt ba826f49 & d96782f8)"
    cv2.putText(canvas, ft1, (12, fy_ft + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (175, 186, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, ft2, (12, fy_ft + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 152, 168), 1, cv2.LINE_AA)
    return canvas


# --------------------------------------------------------------------------- Live VP vs AutoE2E Comparison Metrics
def sample_polyline_y_at_x(
    points_xy: Sequence[Sequence[float]],
    xs: Sequence[float] = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0),
) -> Dict[float, float]:
    """Interpolate lateral offset y(x) at forward checkpoints `xs` along a forward-moving polyline."""
    pts = sorted([(float(p[0]), float(p[1])) for p in points_xy], key=lambda t: t[0])
    if len(pts) < 2:
        return {}
    out: Dict[float, float] = {}
    for xq in xs:
        if xq < pts[0][0] - 0.5 or xq > pts[-1][0] + 0.5:
            continue
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            if x0 <= xq <= x1 and (x1 - x0) > 1e-6:
                t = (xq - x0) / (x1 - x0)
                out[float(xq)] = y0 + t * (y1 - y0)
                break
    return out


def compare_paths_lateral(
    vp_xy: Sequence[Sequence[float]],
    ae_xy: Sequence[Sequence[float]],
    gt_xy: Sequence[Sequence[float]],
    *,
    xs: Sequence[float] = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0),
) -> Dict[str, Optional[float]]:
    """Apples-to-apples spatial lateral error (m) over shared 5-30m forward checkpoints:
    VP vs Logged Human, AE vs Logged Human, and inter-model VP <-> AE agreement."""
    vp_s = sample_polyline_y_at_x(vp_xy, xs)
    ae_s = sample_polyline_y_at_x(ae_xy, xs)
    gt_s = sample_polyline_y_at_x(gt_xy, xs)

    def _mean_abs(a: Mapping[float, float], b: Mapping[float, float]) -> Optional[float]:
        shared = [abs(a[k] - b[k]) for k in a if k in b]
        return (sum(shared) / len(shared)) if shared else None

    return {
        "vp_vs_gt_m": _mean_abs(vp_s, gt_s),
        "ae_vs_gt_m": _mean_abs(ae_s, gt_s),
        "vp_vs_ae_m": _mean_abs(vp_s, ae_s),
    }


def render_comparison_banner(
    vp: Optional[Mapping[str, Any]],
    ae: Optional[Mapping[str, Any]],
    comp: Mapping[str, Any],
    *,
    out_wh: Tuple[int, int] = (2544, 132),
    closed_loop: Optional[bool] = None,
) -> Any:
    """Render full-width dark CES comparison scorecard comparing VisionPilot (Chip 0) vs AutoE2E (Chip 1)."""
    import cv2  # noqa: PLC0415

    W, H = out_wh
    img = np.full((H, W, 3), (12, 16, 24), dtype=np.uint8)
    vp = vp or {}
    ae = ae or {}
    is_cl = bool(vp.get("closed_loop") or ae.get("closed_loop")) if closed_loop is None else bool(closed_loop)
    is_dual = bool(ae.get("dual_ego") or vp.get("dual_ego"))
    pad = 8
    n_cards = 4
    cw = (W - pad * (n_cards + 1)) // n_cards
    ch = H - 2 * pad

    def _card(idx: int, title: str, accent_bgr: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
        x0 = pad + idx * (cw + pad)
        y0 = pad
        cv2.rectangle(img, (x0, y0), (x0 + cw, y0 + ch), (18, 23, 33), -1)
        cv2.rectangle(img, (x0, y0), (x0 + cw, y0 + ch), (46, 58, 76), 1)
        cv2.rectangle(img, (x0, y0), (x0 + cw, y0 + 24), (24, 31, 44), -1)
        cv2.rectangle(img, (x0, y0), (x0 + 4, y0 + 24), accent_bgr, -1)
        cv2.putText(img, title, (x0 + 12, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (228, 236, 246), 1, cv2.LINE_AA)
        return x0, y0, cw, ch

    def _hbar(x0: int, y0: int, w: int, h: int, frac: float, col_bgr: Tuple[int, int, int]) -> None:
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (30, 38, 52), -1)
        fw = max(2, int(round(w * max(0.0, min(1.0, frac)))))
        cv2.rectangle(img, (x0, y0), (x0 + fw, y0 + h), col_bgr, -1)

    # ---- Card 1: Blackhole Compute & Real-Time Efficiency ----
    x0, y0, w, _ = _card(0, "1. TENSTORRENT BLACKHOLE COMPUTE (CHIP 0 vs CHIP 1)", (90, 235, 115))
    vp_ms = float(vp.get("device_ms") or 0.0)
    ae_ms = float(ae.get("device_ms") or 0.0)
    vp_fps = (1000.0 / vp_ms) if vp_ms > 0.05 else 0.0
    ae_hz = (1000.0 / ae_ms) if ae_ms > 1.0 else 0.0
    ratio = (ae_ms / vp_ms) if (vp_ms > 0.05 and ae_ms > 1.0) else 0.0
    cv2.putText(img, f"VP (Chip 0): {vp_ms:5.1f} ms ({vp_fps:4.0f} FPS)", (x0 + 12, y0 + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 245, 130), 1, cv2.LINE_AA)
    _hbar(x0 + 345, y0 + 36, w - 359, 13, math.log10(max(1.0, vp_ms)) / 3.0, (75, 225, 100))
    cv2.putText(img, f"AE (Chip 1): {ae_ms:5.1f} ms ({ae_hz:4.2f} Hz)", (x0 + 12, y0 + 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 215, 75), 1, cv2.LINE_AA)
    _hbar(x0 + 345, y0 + 62, w - 359, 13, math.log10(max(1.0, ae_ms)) / 3.0, (230, 195, 65))
    vp_drop = int(vp.get("dropped") or 0)
    ae_drop = int(ae.get("dropped") or 0)
    spd_s = f"{ratio:4.1f}x faster latency on VP" if ratio > 0 else "warming..."
    cv2.putText(img, f"{spd_s}   |   Drops: VP {vp_drop} / AE {ae_drop}", (x0 + 12, y0 + 102),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (195, 210, 226), 1, cv2.LINE_AA)

    # ---- Card 2: Spatial Path Accuracy (Shared 5-30m) ----
    c2_title = "2. PATH ACCURACY vs LANE CENTER (5-30 m)" if is_cl else "2. PATH ACCURACY vs HUMAN DRIVE (SHARED 5-30 m)"
    x0, y0, w, _ = _card(1, c2_title, (235, 200, 65))
    vp_err = comp.get("vp_vs_gt_m")
    ae_err = comp.get("ae_vs_gt_m")
    vp_avg = comp.get("vp_vs_gt_avg")
    ae_avg = comp.get("ae_vs_gt_avg")
    vp_es = f"{vp_err:4.2f} m" if vp_err is not None else " --  "
    ae_es = f"{ae_err:4.2f} m" if ae_err is not None else " --  "
    vp_as = f"(avg {vp_avg:.2f} m)" if vp_avg is not None else ""
    ae_as = f"(avg {ae_avg:.2f} m)" if ae_avg is not None else ""
    cv2.putText(img, f"VP Lat Err: {vp_es} {vp_as}", (x0 + 12, y0 + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (110, 245, 130), 1, cv2.LINE_AA)
    _hbar(x0 + 340, y0 + 36, w - 354, 13, (vp_err or 0.0) / 2.5, (75, 225, 100))
    cv2.putText(img, f"AE Lat Err: {ae_es} {ae_as}", (x0 + 12, y0 + 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 215, 75), 1, cv2.LINE_AA)
    _hbar(x0 + 340, y0 + 62, w - 354, 13, (ae_err or 0.0) / 2.5, (230, 195, 65))
    m5 = (ae.get("metrics") or {}).get("5s")
    m5_s = f"AE 5s vs Lane: ADE {m5['ade_m']:.2f} m / FDE {m5['fde_m']:.2f} m" if (m5 and is_cl) else (
        f"AE 5s Full Horizon: ADE {m5['ade_m']:.2f} m / FDE {m5['fde_m']:.2f} m" if m5 else "AE 5s Full Horizon: --"
    )
    cv2.putText(img, m5_s, (x0 + 12, y0 + 102), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (195, 210, 226), 1, cv2.LINE_AA)

    # ---- Card 3: Steering Accuracy & Closed-Loop / Inter-Model Agreement ----
    c3_title = "3. STEERING TRACKING & CLOSED-LOOP MODE" if is_cl else "3. STEERING vs HUMAN & INTER-MODEL AGREEMENT"
    x0, y0, w, _ = _card(2, c3_title, (60, 185, 250))
    vp_st = comp.get("vp_steer_err_deg")
    ae_st = comp.get("ae_steer_err_deg")
    vp_st_a = comp.get("vp_steer_err_avg")
    ae_st_a = comp.get("ae_steer_err_avg")
    agree = comp.get("vp_vs_ae_m")
    agree_a = comp.get("vp_vs_ae_avg")
    v_s = f"{vp_st:4.1f} deg (avg {vp_st_a:4.1f})" if (vp_st is not None and vp_st_a is not None) else "--"
    a_s = f"{ae_st:4.1f} deg (avg {ae_st_a:4.1f})" if (ae_st is not None and ae_st_a is not None) else "--"
    cv2.putText(img, f"VP Steer |err|: {v_s}", (x0 + 12, y0 + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.49, (110, 245, 130), 1, cv2.LINE_AA)
    cv2.putText(img, f"AE Steer |err|: {a_s}", (x0 + 12, y0 + 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.49, (240, 215, 75), 1, cv2.LINE_AA)
    if is_dual and agree is None:
        cv2.putText(img, "Dual-Ego: 2 Independent Cars in CARLA", (x0 + 12, y0 + 102),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 230, 242), 1, cv2.LINE_AA)
        b_txt, b_bg, b_fg = "CLOSED-LOOP", (20, 58, 72), (95, 235, 255)
        cv2.rectangle(img, (x0 + w - 134, y0 + 84), (x0 + w - 10, y0 + 108), b_bg, -1)
        cv2.rectangle(img, (x0 + w - 134, y0 + 84), (x0 + w - 10, y0 + 108), b_fg, 1)
        cv2.putText(img, b_txt, (x0 + w - 125, y0 + 101), cv2.FONT_HERSHEY_SIMPLEX, 0.42, b_fg, 1, cv2.LINE_AA)
    else:
        ag_s = f"VP <-> AE Path Delta: {agree:.2f} m (avg {agree_a:.2f} m)" if (agree is not None and agree_a is not None) else "VP <-> AE Path Delta: --"
        cv2.putText(img, ag_s, (x0 + 12, y0 + 102), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 230, 242), 1, cv2.LINE_AA)
        if agree is not None:
            if agree < 0.50:
                b_txt, b_bg, b_fg = "ALIGNED", (20, 62, 32), (110, 245, 130)
            elif agree < 1.10:
                b_txt, b_bg, b_fg = "MODERATE", (60, 52, 18), (245, 220, 90)
            else:
                b_txt, b_bg, b_fg = "DIVERGING", (24, 46, 85), (75, 175, 255)
            cv2.rectangle(img, (x0 + w - 116, y0 + 84), (x0 + w - 10, y0 + 108), b_bg, -1)
            cv2.rectangle(img, (x0 + w - 116, y0 + 84), (x0 + w - 10, y0 + 108), b_fg, 1)
            cv2.putText(img, b_txt, (x0 + w - 106, y0 + 101), cv2.FONT_HERSHEY_SIMPLEX, 0.44, b_fg, 1, cv2.LINE_AA)

    # ---- Card 4: Architecture & Capability Contrast ----
    x0, y0, w, _ = _card(3, "4. MODEL PARADIGM & LIVE CAPABILITIES", (205, 130, 230))
    cipo_d = vp.get("cipo_dist_m")
    cnt = vp.get("counts") or {"l1": 0, "l2": 0, "l3": 0}
    cipo_txt = f"CIPO {cipo_d:.1f}m" if cipo_d is not None else "CIPO none"
    cv2.putText(img, f"VP: 28.1M / 1 Cam / Mapless | {cipo_txt} (L1:{cnt['l1']} L2:{cnt['l2']} L3:{cnt['l3']})",
                (x0 + 12, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 240, 145), 1, cv2.LINE_AA)
    reach = float(ae.get("reach_m") or 0.0)
    h_st = int(ae.get("history_steps") or 0)
    cv2.putText(img, f"AE: 79.9M / 6 Cam + HD Map  | 6.4s Plan ({reach:.0f}m) / Hist {h_st}/7",
                (x0 + 12, y0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 215, 95), 1, cv2.LINE_AA)
    sc_name = str(vp.get("scene") or ae.get("scene") or "")
    sc_lbl = str(vp.get("label") or "")
    t_s = float(vp.get("t_sec") or 0.0)
    spd_k = float(vp.get("speed_mps") or 0.0) * 3.6
    if is_cl:
        ae_spd_k = float(ae.get("speed_mps") or 0.0) * 3.6
        c4_bot = (
            f"CARLA {sc_name} (4-Chip Sim)  |  t={t_s:4.1f}s  |  VP {spd_k:.0f} / AE {ae_spd_k:.0f} km/h"
            if is_dual
            else f"CARLA {sc_name} (Closed-Loop)  |  t={t_s:4.1f}s  |  Ego {spd_k:4.1f} km/h"
        )
    else:
        c4_bot = f"Scene: {sc_name} ({sc_lbl})   |   t = {t_s:4.1f} s   |   Ego {spd_k:4.1f} km/h"
    cv2.putText(img, c4_bot, (x0 + 12, y0 + 102), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 210, 226), 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CES split-screen RViz & ego-mesh utilities")
    ap.add_argument("--make-rviz-configs", metavar="DIR", help="write vision_pilot.rviz and auto_e2e.rviz to DIR")
    ap.add_argument("--size", default="2560x1440", help="total split-screen display size WxH (default 2560x1440)")
    ap.add_argument("--frame-rate", type=int, default=30)
    ap.add_argument("--make-ego-mesh", metavar="DIR", help="write decimated lexus.dae + textures into DIR")
    ap.add_argument("--mesh-src", help="path to source lexus.dae")
    ap.add_argument("--max-triangles", type=int, default=20000)
    args = ap.parse_args(argv)

    if args.make_rviz_configs:
        w, h = (int(v) for v in args.size.lower().split("x"))
        vp, ae = write_split_rviz_configs(Path(args.make_rviz_configs), w, h, frame_rate=args.frame_rate)
        print(f"wrote {vp} and {ae} ({w}x{h} split-screen @ {args.frame_rate} fps)")
        return 0

    if args.make_ego_mesh:
        if not args.mesh_src:
            ap.error("--make-ego-mesh requires --mesh-src")
        src_path = Path(args.mesh_src)
        src_text = src_path.read_text(encoding="utf-8")
        out_text, st = decimate_dae(src_text, args.max_triangles)
        dst_dir = Path(args.make_ego_mesh)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for img in re.findall(r"<init_from>([^<#]+\.(?:jpg|jpeg|png))</init_from>", src_text):
            tex_src = src_path.parent / img
            if tex_src.is_file():
                shutil.copy(tex_src, dst_dir / os.path.basename(img))
                out_text = out_text.replace(f"<init_from>{img}</init_from>", f"<init_from>{os.path.basename(img)}</init_from>")
        dst = dst_dir / src_path.name
        dst.write_text(out_text, encoding="utf-8")
        print(f"{dst}: {st['triangles_in']} -> {st['triangles_out']} triangles "
              f"(cell {st['cell_m']} m, max shift {st['max_shift_m']} m)")
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
