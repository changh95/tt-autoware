#!/usr/bin/env python3
"""meteor_lib.py - the pure logic of the METEOR Autoware demo (meteor_node.py): camera rig, request, response, drawing.

METEOR (AutowareFoundation/meteor v157, TIER IV) is a camera-only network with eight camera slots that outputs 3D boxes
with futures, 2D boxes, a traffic light, a BEV lane map and an ego plan. There is no Autoware node for it; the p150
package changh95/meteor-p150 serves it over HTTP (POST /predict, contract in its SERVING.md section 3). This module
turns a camera set into that request, and the response into plain arrays that the ROS node publishes as Autoware
messages and RViz markers. Two rigs (RIGS below):

`meteor`: TIER IV's own eight-camera rig, the one METEOR was trained on, as in AutowareFoundation/meteor-demo-scenes
(meteor_scene_to_bag.py): eight real cameras at 768x432, sent as they are (the dataset's JPEG bytes), K and pose from
the scene's manifest. This is METEOR's domain.

`pandaset`: six PandaSet cameras, as pandaset_to_bag.py writes them (nuScenes slot names), mapped like the meteor-p150
card maps its public PandaSet frames:
  CAM_FRONT -> CAM_FRONT_WIDE, CAM_FRONT_LEFT -> CAM_FRONT_LEFT, CAM_FRONT_RIGHT -> CAM_FRONT_RIGHT,
  CAM_BACK -> CAM_BACK_WIDE, CAM_BACK_LEFT (PandaSet left_camera) -> CAM_BACK_LEFT, CAM_BACK_RIGHT -> CAM_BACK_RIGHT,
  CAM_FRONT_NARROW = a virtual crop of CAM_FRONT with METEOR's narrow field of view (30.4 deg horizontal, same pose),
  CAM_BACK_NARROW absent: sent as an all-zero image (the HTTP route wants all eight slots; the server treats an all-zero
  narrow camera as absent and gives it CAM_BACK_WIDE's K and pose, METEOR's trained 7-camera configuration).
Every camera is resized here to the network's 768x432 with cv2.INTER_AREA and its K scaled per row, exactly what the
server does for a larger image (ttaw.image_area.scale_intrinsics), so the server's own resize is a no-op.
PandaSet is out of domain for METEOR (trained on TIER IV's own Japanese recordings): the card measures recall 0.46 for
vehicles within 20 m on PandaSet 019 with the fp32 reference itself. The demo shows what the network outputs, not an
accuracy claim.

Frames: base_link = x forward, y left, z up, origin on the road (pandaset_to_bag.py --base-z-offset -0.29), which is
METEOR's ego frame. Camera frames in /tf_static are optical frames (x right, y down, z forward) = METEOR's camera frame.

Standard library + numpy; cv2 only for image work (imported lazily, so the host tests of the geometry need no cv2).
"""
from __future__ import annotations

import base64
import json
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

NET_W, NET_H = 768, 432
METEOR_CAMERAS = ("CAM_FRONT_WIDE", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_WIDE", "CAM_BACK_LEFT",
                  "CAM_BACK_RIGHT", "CAM_FRONT_NARROW", "CAM_BACK_NARROW")
# bag slot (pandaset_to_bag.py, nuScenes names) -> METEOR slot
SLOT_MAP = {"CAM_FRONT": "CAM_FRONT_WIDE", "CAM_FRONT_LEFT": "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT": "CAM_FRONT_RIGHT",
            "CAM_BACK": "CAM_BACK_WIDE", "CAM_BACK_LEFT": "CAM_BACK_LEFT", "CAM_BACK_RIGHT": "CAM_BACK_RIGHT"}
BAG_SLOTS = tuple(SLOT_MAP)
NARROW_SOURCE = "CAM_FRONT"
NARROW_HFOV_DEG = 30.4          # METEOR's narrow cameras (the synthetic_8cam rig of the package: fx 1413.4 at 768 px)
LANE_CLASSES = ("bg", "road", "sidewalk", "crosswalk", "laneline", "stopline", "road_edge", "marking", "parking")
LANE_CELL_M = 0.2
LANE_ROWS, LANE_COLS = 800, 500  # row 0 = 80 m ahead, column 0 = 50 m to the left
# RGB per lane class (bg is never drawn)
LANE_RGB = {1: (44, 49, 60), 2: (66, 60, 76), 3: (168, 176, 192), 4: (240, 240, 240), 5: (235, 64, 64),
            6: (160, 172, 196), 7: (120, 190, 255), 8: (92, 72, 124)}
# the two lane clouds: areas (road, sidewalk, crosswalk, parking) every other cell, lines (laneline, stopline, road edge,
# marking) every cell: about 24,000 points per frame on valday instead of 57,000 with only the road thinned, and RViz
# (software GL, 30 fps asked) draws 26.4 instead of 24.9 distinct frames per second.
# METEOR 2 names its box classes like its param.yaml; the drawing code keeps METEOR 1's two names
LABEL_ALIASES = {"vehicle": "VEHICLE", "pedestrian": "VRU"}
# METEOR 2 occupancy (param.yaml): [z, row, col] at 0.4 m, row = (40 - x) / 0.4, col = (40 - y) / 0.4, z from -1.0 m
OCC_CELL_M, OCC_X0, OCC_Y0, OCC_Z0 = 0.4, 40.0, 40.0, -1.0
OCC_CLASSES = ("free", "obstacle", "vehicle", "two_wheeler", "pedestrian", "road", "sidewalk", "vegetation", "building",
               "pole_sign")
OCC_RGB = {1: (255, 140, 40), 2: (60, 150, 255), 3: (255, 90, 200), 4: (255, 60, 120), 5: (90, 90, 100),
           6: (130, 120, 150), 7: (70, 170, 70), 8: (170, 150, 120), 9: (240, 230, 80)}
# what stands in the way: obstacle, vehicle, two-wheeler, pedestrian, pole / sign (road and sidewalk surfaces are the lane
# map's job; vegetation and buildings fill the roadside and hid the boxes in the 2026-12-04 test video)
OCC_SHOWN = (1, 2, 3, 4, 9)
LANE_AREAS = (1, 2, 3, 8)
LANE_LINES = (4, 5, 6, 7)
# assumed box heights (METEOR predicts no z and no height): drawing only
ASSUMED_HEIGHT = {"VEHICLE": 1.6, "VRU": 1.7}
LABEL_MIN_BOX_PX = 45      # 2D box labels only on boxes at least this wide (pixels of a 960 px wide image)



class Rig:
    """How a camera rig reaches METEOR: the bag's camera slots (topic and TF frame names), their METEOR slot, the topics,
    where the front narrow camera comes from, what the video shows and where the ego mesh sits."""

    def __init__(self, name, slots, slot_map, image_topic, info_topic, narrow_source, front_slot, mosaic, spread_s,
                 ego_mesh_x, data_note, lidar_topic, lidar_style):
        self.name, self.slots, self.slot_map = name, tuple(slots), dict(slot_map)
        self.image_topic, self.info_topic = image_topic, info_topic
        self.narrow_source, self.front_slot, self.mosaic = narrow_source, front_slot, tuple(tuple(r) for r in mosaic)
        self.spread_s, self.ego_mesh_x, self.data_note = spread_s, ego_mesh_x, data_note
        self.lidar_topic, self.lidar_style = lidar_topic, lidar_style


RIGS = {
    "meteor": Rig("meteor", METEOR_CAMERAS, {c: c for c in METEOR_CAMERAS}, "/sensing/camera/{slot}/image_raw/compressed",
                  "/sensing/camera/{slot}/camera_info", None, "CAM_FRONT_WIDE",
                  (("CAM_FRONT_LEFT", "CAM_FRONT_WIDE", "CAM_FRONT_NARROW", "CAM_FRONT_RIGHT"),
                   ("CAM_BACK_LEFT", "CAM_BACK_WIDE", "CAM_BACK_NARROW", "CAM_BACK_RIGHT")),
                  0.05, 1.395,     # base_link = rear axle on the road (Autoware): the Lexus mesh centre is wheel_base / 2 ahead
                  "TIER IV demo scene, 8 cameras, 5 Hz",     # run_meteor_demo.sh says per scene whether it is training data
                  "/sensing/lidar/bev_raster", "raster"),
    "pandaset": Rig("pandaset", BAG_SLOTS, SLOT_MAP, "/nuscenes/{slot}/image/compressed", "/nuscenes/{slot}/camera_info",
                    NARROW_SOURCE, NARROW_SOURCE,
                    (("CAM_FRONT_LEFT", "CAM_FRONT_WIDE", "CAM_FRONT_RIGHT"), ("CAM_BACK_LEFT", "CAM_BACK_WIDE", "CAM_BACK_RIGHT")),
                    0.15, 0.0,     # base_link under PandaSet's roof lidar, near the middle of the car
                    "PandaSet (US, another rig): outside METEOR's training data, 6 cameras + a virtual front narrow",
                    "/sensing/lidar/concatenated/pointcloud", "points"),
}
TL_RGB = {"none": (190, 190, 190), "green": (40, 220, 90), "yellow": (250, 210, 40), "red": (240, 60, 60)}


# ---------------------------------------------------------------- geometry
def quat_to_mat(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R: np.ndarray) -> Tuple[float, float, float, float]:
    """3x3 rotation -> (x, y, z, w) (ROS order; meteor_scene_to_bag.mat_to_quat returns (w, x, y, z))."""
    R = np.asarray(R, dtype=np.float64)
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return x, y, z, w


def yaw_quat(yaw: float) -> Tuple[float, float, float, float]:
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def transform_matrix(translation: Sequence[float], quat_xyzw: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(*quat_xyzw)
    T[:3, 3] = [float(v) for v in translation]
    return T


def yaw_of(T: np.ndarray) -> float:
    return math.atan2(T[1, 0], T[0, 0])


def scale_K(K: np.ndarray, src_wh: Tuple[int, int], dst_wh: Tuple[int, int] = (NET_W, NET_H)) -> np.ndarray:
    """K of a src image -> K of the resized dst image: row 0 x dst_w/src_w, row 1 x dst_h/src_h (the package's rule)."""
    k = np.array(K, dtype=np.float64).reshape(3, 3).copy()
    k[0] *= dst_wh[0] / float(src_wh[0])
    k[1] *= dst_wh[1] / float(src_wh[1])
    return k


def narrow_crop(K: np.ndarray, img_wh: Tuple[int, int], hfov_deg: float = NARROW_HFOV_DEG
                ) -> Tuple[Tuple[int, int, int, int], np.ndarray]:
    """The window (x0, y0, w, h) of a 16:9 crop with horizontal field of view hfov_deg, centred on the principal point
    (clipped to the image), and the K of the cropped image. The crop keeps the source camera's pose."""
    K = np.array(K, dtype=np.float64).reshape(3, 3)
    fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    W, H = img_wh
    cw = int(round(2.0 * fx * math.tan(math.radians(hfov_deg) / 2.0)))
    cw = max(NET_W, min(cw, W))
    ch = int(round(cw * NET_H / float(NET_W)))
    ch = min(ch, H)
    x0 = int(round(cx - cw / 2.0))
    y0 = int(round(cy - ch / 2.0))
    x0 = max(0, min(x0, W - cw))
    y0 = max(0, min(y0, H - ch))
    Kc = K.copy()
    Kc[0, 2] -= x0
    Kc[1, 2] -= y0
    return (x0, y0, cw, ch), Kc


def hfov_deg(K: np.ndarray, width: int) -> float:
    return math.degrees(2.0 * math.atan(width / 2.0 / float(np.asarray(K).reshape(3, 3)[0, 0])))


def box_corners(center: Sequence[float], size: Sequence[float], yaw: float, z0: float = 0.0, z1: float = 1.6
                ) -> np.ndarray:
    """8 corners (base_link) of a box: center [x, y], size [length, width], yaw; bottom 4 then top 4."""
    cx, cy = float(center[0]), float(center[1])
    L, Wd = float(size[0]), float(size[1])
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for z in (z0, z1):
        for dx, dy in ((L / 2, Wd / 2), (L / 2, -Wd / 2), (-L / 2, -Wd / 2), (-L / 2, Wd / 2)):
            pts.append((cx + c * dx - s * dy, cy + s * dx + c * dy, z))
    return np.array(pts, dtype=np.float64)


BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def project(K: np.ndarray, T_base_from_cam: np.ndarray, pts_base: np.ndarray, min_z: float = 0.5
            ) -> Tuple[np.ndarray, np.ndarray]:
    """base_link points (N, 3) -> pixel coordinates (N, 2) and a mask of the points in front of the camera."""
    T_cam_from_base = np.linalg.inv(T_base_from_cam)
    p = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    pc = (T_cam_from_base[:3, :3] @ p.T).T + T_cam_from_base[:3, 3]
    ok = pc[:, 2] > min_z
    z = np.where(ok, pc[:, 2], 1.0)
    uv = (np.asarray(K).reshape(3, 3) @ (pc / z[:, None]).T).T[:, :2]
    return uv, ok


# ---------------------------------------------------------------- lane map
def lane_cells(lane: np.ndarray, classes: Iterable[int], stride: int = 1, z: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    """Cells of the given classes -> (xyz (N, 3) float32 in base_link at height z, class (N,) uint8).
    Row r, column c is the cell centre x = 80 - 0.2 (r + 0.5), y = 50 - 0.2 (c + 0.5); stride > 1 keeps every
    stride-th row and column (for the big road class)."""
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


def pack_rgb(cls: np.ndarray) -> np.ndarray:
    """class (N,) -> float32 'rgb' values (PCL packing: 0x00RRGGBB reinterpreted as float32)."""
    lut = np.zeros(256, dtype=np.uint32)
    for k, (r, g, b) in LANE_RGB.items():
        lut[k] = (r << 16) | (g << 8) | b
    return lut[np.asarray(cls, dtype=np.uint8)].view(np.float32)


def cloud_bytes(xyz: np.ndarray, rgb: np.ndarray) -> bytes:
    """x y z rgb float32 records (point_step 16)."""
    rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    if len(xyz):
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rec["rgb"] = rgb
    return rec.tobytes()


# ---------------------------------------------------------------- request / response
def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def mat_list(T: np.ndarray) -> List[List[float]]:
    return [[float(v) for v in row] for row in np.asarray(T)]


def build_request(images: Mapping[str, bytes], intrinsics: Mapping[str, np.ndarray],
                  extrinsics: Mapping[str, np.ndarray], ego_speed: float, stream: Optional[Mapping[str, Any]] = None,
                  params: Optional[Mapping[str, Any]] = None, image_size: Tuple[int, int] = (NET_W, NET_H),
                  ego: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The /predict body. images = {METEOR slot: encoded image bytes (JPEG / PNG) at image_size},
    intrinsics = {slot: K of that image}, extrinsics = {slot: T_ref_from_camera (optical -> base_link)}.
    The six wide / corner slots are required here; the served HTTP route wants all eight (an absent narrow camera as an
    all-zero image), the Python API accepts a missing narrow slot."""
    required = [c for c in METEOR_CAMERAS if not c.endswith("_NARROW")]
    missing = [c for c in required if c not in images]
    unknown = [c for c in images if c not in METEOR_CAMERAS]
    if missing or unknown:
        raise ValueError(f"cameras missing {missing}, unknown {unknown}")
    if not (isinstance(ego_speed, (int, float)) and math.isfinite(float(ego_speed))):
        raise ValueError(f"ego_speed must be a finite number, got {ego_speed!r}")
    cams = {}
    for name in images:
        cams[name] = {"intrinsics": mat_list(np.asarray(intrinsics[name]).reshape(3, 3)),
                      "T_ref_from_camera": mat_list(extrinsics[name]), "image_size": list(image_size)}
    req: Dict[str, Any] = {
        "images": [{"camera": name, "data": b64(images[name])} for name in METEOR_CAMERAS if name in images],
        "calibration": {"frame_id": "base_link", "cameras": cams},
        "ego_speed": float(ego_speed),
    }
    if stream:
        req["stream"] = dict(stream)
    if params:
        req["params"] = dict(params)
    if ego:                                   # METEOR 2 (changh95/METEOR-2-p150): acc, ego_hist [32], route [13]
        for k, v in ego.items():
            req[k] = float(v) if np.ndim(v) == 0 else [float(x) for x in np.asarray(v, np.float64).reshape(-1)]
    return req


def stream_entry(stream_id: str, reset: bool, timestamp_s: float, T_world_from_ego: np.ndarray) -> Dict[str, Any]:
    return {"id": stream_id, "reset": bool(reset), "timestamp_s": float(timestamp_s),
            "T_world_from_ego": mat_list(T_world_from_ego)}


def parse_response(d: Mapping[str, Any]) -> Dict[str, Any]:
    """The /predict JSON -> plain values with defaults; raises ValueError on a body that is not METEOR's."""
    if "detections" not in d or "trajectory" not in d:
        raise ValueError(f"not a METEOR response: keys {sorted(d)[:12]}")
    dets = []
    for o in d.get("detections") or []:
        label = str(o.get("label", "VEHICLE"))
        dets.append({"label": LABEL_ALIASES.get(label, label), "score": float(o.get("score", 0.0)),
                     "center": [float(v) for v in o["center"][:2]], "size": [float(v) for v in o["size"][:2]],
                     "yaw": float(o.get("yaw", 0.0)), "stationary": bool(o.get("stationary", False)),
                     "future": [[float(a), float(b)] for a, b in (o.get("future") or [])]})
    plan = dict(d.get("plan") or {})
    out = {"detections": dets,
           "trajectory": [[float(a), float(b)] for a, b in d.get("trajectory") or []],
           "plan": {"mode": int(plan.get("mode", 0)), "mode_probs": [float(v) for v in plan.get("mode_probs") or []],
                    "paths": [[[float(a), float(b)] for a, b in p] for p in plan.get("paths") or []],
                    "steer": float(plan.get("steer", 0.0)), "accel": float(plan.get("accel", 0.0)),
                    "brake_prob": float(plan.get("brake_prob", 0.0)), "dt": float(plan.get("dt", 0.5))},
           "detections_2d": {k: [{"label": str(b.get("label", "")), "score": float(b.get("score", 0.0)),
                                  "box_xyxy": [float(v) for v in b["box_xyxy"]]} for b in (v or [])]
                             for k, v in (d.get("detections_2d") or {}).items()},
           "traffic_light": dict(d.get("traffic_light") or {"state": "none", "probs": []}),
           "lane": d.get("lane"),
           "timing_ms": {k: float(v) for k, v in (d.get("timing_ms") or {}).items()},
           "meta": dict(d.get("meta") or {})}
    # METEOR 2 extras (absent in a METEOR 1 body): the 6 s paths, the occupancy grid, the served form
    out["model"] = str(d.get("model", ""))
    out["form"] = d.get("form")
    out["trajectory_6s"] = [[float(a), float(b)] for a, b in d.get("trajectory_6s") or []]
    out["plan"]["paths_6s"] = [[[float(a), float(b)] for a, b in p] for p in plan.get("paths_6s") or []]
    out["occupancy"] = d.get("occupancy")
    return out


def decode_lane(lane_entry: Optional[Mapping[str, Any]]) -> Optional[np.ndarray]:
    """The response's lane PNG -> uint8 (800, 500), or None."""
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


def decode_occupancy(entry: Optional[Mapping[str, Any]]) -> Optional[np.ndarray]:
    """METEOR 2's ``occupancy.classes`` (base64 npz of a uint8 [16, 200, 200] class map, 0 = free / under the
    display gate) -> the array, or None."""
    if not entry or not isinstance(entry, Mapping):
        return None
    arr = entry.get("classes") if "classes" in entry else entry
    if not arr or not arr.get("data"):
        return None
    import io  # noqa: PLC0415
    with np.load(io.BytesIO(base64.b64decode(arr["data"]))) as z:
        return np.asarray(z[arr.get("key") or z.files[0]], np.uint8)


def occupancy_cells(occ: np.ndarray, classes: Iterable[int] = OCC_SHOWN, stride: int = 1
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Occupied voxels of the shown classes -> (xyz [N, 3] base_link, class [N]); voxel centres."""
    occ = np.asarray(occ)
    zi, ri, ci = np.nonzero(np.isin(occ[:, ::stride, ::stride], tuple(classes)))
    ri, ci = ri * stride, ci * stride
    cls = occ[zi, ri, ci]
    xyz = np.stack([OCC_X0 - (ri + 0.5) * OCC_CELL_M, OCC_Y0 - (ci + 0.5) * OCC_CELL_M,
                    OCC_Z0 + (zi + 0.5) * OCC_CELL_M], 1).astype(np.float32)
    return xyz, cls.astype(np.uint8)


def pack_rgb_table(cls: np.ndarray, table: Mapping[int, Tuple[int, int, int]]) -> np.ndarray:
    lut = np.zeros(256, np.uint32)
    for k, (r, g, b) in table.items():
        lut[k] = (r << 16) | (g << 8) | b
    return lut[np.asarray(cls, np.uint8)].view(np.float32)


class EgoHistory:
    """METEOR 2's ego inputs from the odometry the node has seen (past only): v0, acc (backward difference over two
    frames) and ego_hist [32] at 0.5 s rows, through tt-autoware's meteor2_lib (the upstream rules), on poses
    resampled at the frame interval ``dt`` (5 Hz demo scenes: 0.2 s) ending at the camera stamp."""

    def __init__(self, dt: float = 0.2, keep_s: float = 6.0):
        self.dt = float(dt)
        self.keep_s = float(keep_s)
        self.samples: List[Tuple[float, float, float, float, float]] = []    # t, x, y, yaw, v

    def add(self, t: float, x: float, y: float, yaw: float, v: float) -> None:
        if self.samples and t <= self.samples[-1][0]:
            if t < self.samples[-1][0] - 1.0:          # time went back: a new bag
                self.samples.clear()
            else:
                return
        self.samples.append((float(t), float(x), float(y), float(yaw), float(v)))
        while self.samples and self.samples[0][0] < t - self.keep_s:
            self.samples.pop(0)

    def inputs(self, t: float) -> Dict[str, Any]:
        import meteor2_lib as M2  # noqa: PLC0415  (scripts/autoware, next to this file)
        s = [e for e in self.samples if e[0] <= t + 1e-3]
        if not s:
            return {"ego_speed": 0.0, "acc": 0.0, "ego_hist": np.zeros(32, np.float32)}
        a = np.asarray(s, np.float64)
        n = int(min(round((t - a[0, 0]) / self.dt), self.keep_s / self.dt)) + 1
        ts = t - self.dt * np.arange(n)[::-1]
        ts = ts[ts >= a[0, 0] - 1e-6] if len(a) > 1 else ts[-1:]
        yaw = np.unwrap(a[:, 3])
        pose = np.stack([np.interp(ts, a[:, 0], a[:, 1]), np.interp(ts, a[:, 0], a[:, 2]),
                         np.interp(ts, a[:, 0], yaw)], 1)
        v = np.interp(ts, a[:, 0], a[:, 4])
        fi = len(ts) - 1
        return {"ego_speed": float(v[fi]), "acc": float(M2.causal_acc(v, fi, self.dt)),
                "ego_hist": np.asarray(M2.ego_hist(pose, fi, self.dt), np.float32)}


def trajectory_with_origin(traj: Sequence[Sequence[float]], dt: float) -> List[Tuple[float, float, float, float]]:
    """METEOR's ego path (points at dt, 2 dt, ...) -> [(t, x, y, v)] starting at the ego (0, 0) at t = 0;
    v = distance to the next point / dt (the last point keeps the previous speed)."""
    pts = [(0.0, 0.0)] + [(float(a), float(b)) for a, b in traj]
    out = []
    for i, (x, y) in enumerate(pts):
        if i + 1 < len(pts):
            v = math.hypot(pts[i + 1][0] - x, pts[i + 1][1] - y) / dt
        else:
            v = out[-1][3] if out else 0.0
        out.append((i * dt, x, y, v))
    return out


def densify(points: Sequence[Tuple[float, float]], step: float) -> List[Tuple[float, float]]:
    """Points every <= step metres along a polyline (the corners kept)."""
    out: List[Tuple[float, float]] = []
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / step)))
        out += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
    if points:
        out.append(tuple(points[-1]))
    return out


def trajectory_to_map(T_map_base: np.ndarray, traj: Sequence[Sequence[float]], dt: float, z_lift: float = 0.1
                      ) -> List[Tuple[float, float, float, float, float, float]]:
    """METEOR's ego path (base_link, points at dt, 2 dt, ...) -> [(t, x, y, z, yaw, v)] in the map frame, starting at the
    ego. Positions are T_map_base applied to (x, y, 0) (+ z_lift, so the path draws above the lane cloud); yaw = the ego's
    map yaw + the path heading in base_link (exact for a level ego; PandaSet's pitch and roll are small)."""
    tp = trajectory_with_origin(traj, dt)
    hs = heading_along([(x, y) for _t, x, y, _v in tp])
    yaw0 = yaw_of(T_map_base)
    out = []
    for (ts, x, y, v), h in zip(tp, hs):
        pm = np.asarray(T_map_base) @ np.array([x, y, 0.0, 1.0])
        yaw = math.atan2(math.sin(yaw0 + h), math.cos(yaw0 + h))
        out.append((ts, float(pm[0]), float(pm[1]), float(pm[2]) + z_lift, yaw, v))
    return out


def heading_along(points: Sequence[Tuple[float, float]]) -> List[float]:
    """Heading of each point toward the next one (the last one keeps the previous heading)."""
    hs = []
    for i in range(len(points)):
        j = min(i + 1, len(points) - 1)
        k = j - 1 if j == i else i
        dx, dy = points[j][0] - points[k][0], points[j][1] - points[k][1]
        hs.append(math.atan2(dy, dx) if (dx or dy) else (hs[-1] if hs else 0.0))
    return hs


def title_text(profile: str, model: str = "meteor") -> str:
    if model == "meteor2":
        return f"METEOR 2 (TIER IV) on Tenstorrent p150  |  Autoware  |  {profile} form"
    return f"METEOR (TIER IV) on Tenstorrent p150  |  Autoware  |  {profile} profile"


def summary_text(resp: Mapping[str, Any], *, scene: str, frame: int, round_trip_ms: float, dropped: int,
                 data_note: str, logged_path: bool, vru_threshold: Optional[float] = None) -> str:
    """The overlay text under the title: scene, what METEOR saw and planned, the p150 timing, the legend."""
    dets = resp["detections"]
    nveh = sum(1 for o in dets if o["label"] == "VEHICLE")
    nvru = len(dets) - nveh
    tl = resp["traffic_light"]
    probs = tl.get("probs") or []
    tl_p = max(probs) if probs else 0.0
    plan = resp["plan"]
    mp = plan["mode_probs"]
    mode_txt = f"mode {plan['mode']}" + (f" (p {mp[plan['mode']]:.2f})" if plan["mode"] < len(mp) else "")
    t = resp["timing_ms"]
    traj = resp.get("trajectory_6s") or resp["trajectory"]
    dist = math.hypot(*traj[-1]) if traj else 0.0
    horizon = len(traj) * (plan.get("dt") or 0.5)
    legend = "green: METEOR plan" + ("  |  yellow: actual path" if logged_path else "") + \
        "  |  blue: vehicle  |  pink: VRU" + (f" (score >= {vru_threshold:g})" if vru_threshold else "") + \
        "  |  grey: LiDAR"
    lines = [
        f"{scene}   frame {frame}",
        data_note,
        f"objects: {nveh} vehicles, {nvru} VRU  |  traffic light: {tl.get('state', 'none')} ({tl_p:.2f})",
        f"plan: {mode_txt}, {dist:.1f} m in {horizon:.1f} s  |  steer {plan['steer']:+.3f} rad  |  brake p {plan['brake_prob']:.2f}",
        f"p150: device {t.get('device', float('nan')):.0f} ms, server {t.get('total', float('nan')):.0f} ms, "
        f"round trip {round_trip_ms:.0f} ms  |  frames skipped {dropped}",
        legend,
    ]
    return "\n".join(lines)


def ribbon(points: Sequence[Tuple[float, float]], width: float, z: float = 0.1) -> List[Tuple[float, float, float]]:
    """A flat band of the given width along a polyline, as TRIANGLE_LIST vertices (two triangles per segment)."""
    pts = densify(list(points), 0.5) if len(points) > 1 else list(points)
    hs = heading_along(pts)
    half = width / 2.0
    left = [(x - math.sin(h) * half, y + math.cos(h) * half) for (x, y), h in zip(pts, hs)]
    right = [(x + math.sin(h) * half, y - math.cos(h) * half) for (x, y), h in zip(pts, hs)]
    tri: List[Tuple[float, float, float]] = []
    for i in range(len(pts) - 1):
        a, b, c, d = left[i], right[i], left[i + 1], right[i + 1]
        tri += [(a[0], a[1], z), (b[0], b[1], z), (c[0], c[1], z), (c[0], c[1], z), (b[0], b[1], z), (d[0], d[1], z)]
    return tri


# ---------------------------------------------------------------- drawing (cv2)
def _bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return rgb[2], rgb[1], rgb[0]


def annotate_front(img_bgr: np.ndarray, K_img: np.ndarray, T_base_from_cam: np.ndarray, resp: Mapping[str, Any],
                   boxes2d_scale: Tuple[float, float], camera: str = "CAM_FRONT_WIDE") -> np.ndarray:
    """Draw on a copy of the front image (whose K is K_img): the selected ego path and the other plan modes on the
    road, the projected 3D boxes (assumed heights), the 2D boxes of `camera` (pixels of the 768x432 input, scaled by
    boxes2d_scale) and the traffic light state."""
    import cv2  # noqa: PLC0415
    out = img_bgr.copy()
    H, W = out.shape[:2]
    lw = max(1, int(round(W / 640)))
    plan = resp["plan"]
    # plan modes (thin) and the selected path (filled band, 1.8 m wide)
    for i, p in enumerate(plan["paths"]):
        if i == plan["mode"] or not p:
            continue
        pts = np.array([[0.0, 0.0, 0.0]] + [[a, b, 0.0] for a, b in p])
        uv, ok = project(K_img, T_base_from_cam, pts)
        uv = uv[ok]
        if len(uv) >= 2:
            cv2.polylines(out, [uv.astype(np.int32)], False, (200, 200, 200), lw, cv2.LINE_AA)
    traj = resp["trajectory"]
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
    # 3D boxes
    for o in resp["detections"]:
        h = ASSUMED_HEIGHT.get(o["label"], 1.6)
        cs = box_corners(o["center"], o["size"], o["yaw"], 0.0, h)
        uv, ok = project(K_img, T_base_from_cam, cs)
        if not ok.all():
            continue
        if (uv[:, 0].max() < 0 or uv[:, 0].min() > W or uv[:, 1].max() < 0 or uv[:, 1].min() > H):
            continue
        col = (255, 160, 30) if o["label"] == "VEHICLE" else (60, 60, 255)
        for a, b in BOX_EDGES:
            cv2.line(out, tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[b]), col, lw, cv2.LINE_AA)
    # 2D boxes
    sx, sy = boxes2d_scale
    for b in resp["detections_2d"].get(camera, []):
        x0, y0, x1, y1 = b["box_xyxy"]
        p0 = (int(x0 * sx), int(y0 * sy))
        p1 = (int(x1 * sx), int(y1 * sy))
        cv2.rectangle(out, p0, p1, (0, 230, 255), lw, cv2.LINE_AA)
        if p1[0] - p0[0] >= LABEL_MIN_BOX_PX * W / 960.0:
            cv2.putText(out, f"{b['label']} {b['score']:.2f}", (p0[0], max(12, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 * lw, (0, 230, 255), max(1, lw - 1), cv2.LINE_AA)
    # traffic light
    tl = resp["traffic_light"]
    state = str(tl.get("state", "none"))
    txt = f"traffic light (METEOR): {state}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw, lw)
    cv2.rectangle(out, (8, 8), (8 + 30 * lw + tw, 8 + 22 * lw), (20, 20, 20), -1)
    cv2.circle(out, (8 + 11 * lw, 8 + 11 * lw), 8 * lw, _bgr(TL_RGB.get(state, (190, 190, 190))), -1, cv2.LINE_AA)
    cv2.putText(out, txt, (8 + 24 * lw, 8 + 11 * lw + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * lw,
                (240, 240, 240), lw, cv2.LINE_AA)
    return out


def frame_report(resp: Mapping[str, Any], *, stamp: float, seq: str, frame: int, round_trip_ms: float,
                 request_bytes: int, dropped: int) -> str:
    """One JSON line of the run log (no images)."""
    return json.dumps({"stamp": round(stamp, 6), "seq": seq, "frame": frame,
                       "n_det": len(resp["detections"]),
                       "n_vehicle": sum(1 for o in resp["detections"] if o["label"] == "VEHICLE"),
                       "traffic_light": resp["traffic_light"].get("state"),
                       "plan_mode": resp["plan"]["mode"], "steer": resp["plan"]["steer"],
                       "path_len_3s": round(math.hypot(*resp["trajectory"][-1]), 3) if resp["trajectory"] else 0.0,
                       "timing_ms": resp["timing_ms"], "round_trip_ms": round(round_trip_ms, 1),
                       "request_bytes": request_bytes, "dropped_sets": dropped}, sort_keys=True)


MOSAIC_LAYOUT = RIGS["pandaset"].mosaic
MOSAIC_TITLE = {"pandaset": {"CAM_FRONT_LEFT": "front left", "CAM_FRONT_WIDE": "front", "CAM_FRONT_RIGHT": "front right",
                             "CAM_BACK_LEFT": "left", "CAM_BACK_WIDE": "back", "CAM_BACK_RIGHT": "right"},
                "meteor": {"CAM_FRONT_LEFT": "front left", "CAM_FRONT_WIDE": "front wide", "CAM_FRONT_NARROW": "front narrow",
                           "CAM_FRONT_RIGHT": "front right", "CAM_BACK_LEFT": "back left", "CAM_BACK_WIDE": "back wide",
                           "CAM_BACK_NARROW": "back narrow", "CAM_BACK_RIGHT": "back right"}}


def mosaic(images_net: Mapping[str, np.ndarray], resp: Mapping[str, Any], tile: Tuple[int, int] = (384, 216),
           layout: Sequence[Sequence[str]] = MOSAIC_LAYOUT, titles: Optional[Mapping[str, str]] = None) -> np.ndarray:
    """The METEOR inputs (768x432 BGR, as sent) in a grid (rows of METEOR camera names) with METEOR's 2D boxes."""
    import cv2  # noqa: PLC0415
    tw, th = tile
    titles = titles or MOSAIC_TITLE["pandaset"]
    rows = []
    for row in layout:
        cells = []
        for name in row:
            img = images_net.get(name)
            img = np.zeros((NET_H, NET_W, 3), np.uint8) if img is None else img.copy()
            for b in resp["detections_2d"].get(name, []):
                x0, y0, x1, y1 = (int(v) for v in b["box_xyxy"])
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 230, 255), 2, cv2.LINE_AA)
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            title = titles.get(name, name)
            cv2.rectangle(img, (0, 0), (len(title) * 9 + 10, 20), (20, 20, 20), -1)
            cv2.putText(img, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.rectangle(img, (0, 0), (tw - 1, th - 1), (40, 40, 40), 1)
            cells.append(img)
        rows.append(np.hstack(cells))
    return np.vstack(rows)


# ---------------------------------------------------------------- RViz window layout (Qt QMainWindow::saveState)
def _qstring(s: str) -> bytes:
    b = s.encode("utf-16-be")
    return len(b).to_bytes(4, "big") + b


def _i32(v: int) -> bytes:
    return int(v).to_bytes(4, "big", signed=True)


def _dae_array(text: str, kind: str, ident: str) -> Tuple[int, int, np.ndarray]:
    """The span of the content of <kind id="ident" ...>...</kind> and its numbers."""
    import re  # noqa: PLC0415
    m = re.search(r'<%s id="%s"[^>]*>([^<]*)</%s>' % (kind, re.escape(ident), kind), text)
    if not m:
        raise ValueError(f"no <{kind} id={ident}>")
    return m.start(1), m.end(1), np.array(m.group(1).split(), dtype=np.float64)


def decimate_dae(text: str, max_triangles: int = 20000) -> Tuple[str, Dict[str, Any]]:
    """A lighter copy of a one-mesh COLLADA file such as Autoware's lexus.dae (MeshLab export: one <triangles> list with
    VERTEX and TEXCOORD inputs, no node transform), by vertex clustering on a grid: the vertices in one cell merge into
    their mean, triangles whose corners land in fewer than three cells go, duplicates go; texture coordinates stay per
    corner. The finest cell (bounding-box diagonal / 25 / 2 ** (k / 2), k = 8, 7, ...) that gives at most max_triangles wins.
    Everything else in the file (asset, up axis, material, texture, scene) is copied unchanged, so the model sits
    exactly as the original does. Why: RViz renders the 143,748 triangles of lexus.dae in software GL at 16 frames per
    second; the demo needs 30."""
    import re  # noqa: PLC0415
    tris = re.findall(r"<triangles\b[^>]*>", text)
    if len(tris) != 1:
        raise ValueError(f"expected one <triangles>, got {len(tris)}")
    inputs = re.findall(r'<input offset="(\d+)" semantic="(\w+)" source="#([^"]+)"/>', text)
    sem = {name: (int(off), src) for off, name, src in inputs}
    if set(sem) != {"VERTEX", "TEXCOORD"} or sorted(o for o, _ in sem.values()) != [0, 1]:
        raise ValueError(f"expected VERTEX and TEXCOORD inputs, got {inputs}")
    vsrc = re.search(r'<vertices id="%s">\s*<input semantic="POSITION" source="#([^"]+)"/>' % re.escape(sem["VERTEX"][1]),
                     text)
    if not vsrc:
        raise ValueError("no POSITION source for the vertices")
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
        r = np.argmin(c, axis=1)                       # same triangle, same winding -> same key
        key = np.stack([c[np.arange(len(c)), (r + j) % 3] for j in range(3)], 1)
        _, first = np.unique(key, axis=0, return_index=True)
        first.sort()
        if len(first) <= max_triangles or k == -4:
            best = (cell, cl, c[first], u[first])
            break
    cell, cl, c, u = best
    n = cl.max() + 1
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

    edits = sorted([(ps, pe, nums(newP, "%.5f")), (us, ue, nums(newU, "%.6f")),
                    (pm.start(1), pm.end(1), " ".join(map(str, out_idx.reshape(-1).tolist())))], reverse=True)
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
    return out, {"triangles_in": int(len(idx)), "triangles_out": int(len(c)), "vertices_in": int(len(P)),
                 "vertices_out": int(len(newP)), "cell_m": round(cell, 4), "max_shift_m": round(float(
                     np.linalg.norm(P - mean[cl], axis=1).max()), 4)}


def qt_window_state(area: int, widgets: Sequence[Tuple[str, int]], dock_size: Tuple[int, int],
                    central_size: Tuple[int, int]) -> str:
    """Hex of a QMainWindow state (Qt 5, dock part only: QMainWindow restores the toolbars from their defaults)
    with ONE dock area (0 left, 1 right, 2 top, 3 bottom) holding the dock widgets `widgets` = [(objectName, size
    along the area)], stacked (vertical for left/right). RViz names an Image display's dock widget after the display.
    Layout: int 0xff (version marker), int 0 (version), uchar 0xfd, int 1 (areas), int area, QSize, uchar 0xfc
    (sequence), uchar orientation (2 vertical / 1 horizontal), int n, per widget uchar 0xfb, QString, uchar 1
    (visible), int pos, int size, int 0, int 0; then QSize of the central widget and 4 corner ints."""
    orient = 2 if area in (0, 1) else 1
    out = bytearray(_i32(0xFF) + _i32(0))
    out += bytes([0xFD]) + _i32(1) + _i32(area) + _i32(dock_size[0]) + _i32(dock_size[1])
    out += bytes([0xFC, orient]) + _i32(len(widgets))
    pos = 0
    for name, size in widgets:
        out += bytes([0xFB]) + _qstring(name) + bytes([1]) + _i32(pos) + _i32(size) + _i32(0) + _i32(0)
        pos += size + 4
    out += _i32(central_size[0]) + _i32(central_size[1])
    for corner in (1, 2, 1, 2):       # Qt's defaults: top-left/bottom-left -> left (1), top-right/bottom-right -> right (2)
        out += _i32(corner)
    return out.hex()


def parse_qt_window_state(hexstr: str) -> Dict[str, Any]:
    """Inverse of qt_window_state for the dock part (also reads RViz's own files; tests and sanity checks)."""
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
        tab = None
        if mk == 0xFA:
            tab = i32()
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
                raise ValueError(f"unknown item marker {m:#x} at {i - 1}")
        return {"tabbed": tab, "orientation": o, "items": items}

    if i32() != 0xFF:
        raise ValueError("no version marker")
    version = i32()
    if u8() != 0xFD:
        raise ValueError("no dock state marker")
    areas = []
    for _ in range(i32()):
        area, w, h = i32(), i32(), i32()
        areas.append({"area": area, "size": (w, h), "info": info()})
    central = (i32(), i32())
    corners = [i32() for _ in range(4)]
    return {"version": version, "areas": areas, "central": central, "corners": corners, "rest_bytes": len(b) - i}


# ---------------------------------------------------------------- RViz config of the demo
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


def rviz_config(width: int = 1920, height: int = 1080, dock_w: int = 1040, rig: str = "meteor",
                view_distance: float = 44.0, view_pitch: float = 0.85, focal_x: float = 8.0, frame_rate: int = 30,
                model: str = "meteor") -> str:
    """The RViz config of the METEOR demo. Left: the 3D view following the ego from behind and above: the ego as Autoware's
    Lexus model, METEOR's lane map on the road, METEOR's objects in Autoware's PredictedObjects display (Autoware's colours:
    vehicles blue, VRU pink, with their futures), METEOR's plan (green band) and, for the TIER IV scenes, the logged path
    (yellow); the LiDAR, faint grey, for context (the TIER IV scenes ship a 0.4 m raster: cells above 0.3 m;
    PandaSet: the point cloud). Right: a dock with the annotated front camera above all camera inputs.
    Near clip 2 m (not RViz's 0.01): with the camera about 50 m away the depth buffer of the offscreen software GL cannot
    tell the layers apart at 0.01. frame_rate: RViz's render rate (the recording's fps; the TIER IV bags carry the ego pose
    at 30 Hz for it)."""
    r = RIGS[rig]
    central_w = width - dock_w - 4
    dock_h = height - 80
    inner = dock_w - 18
    cols = max(len(row) for row in r.mosaic)
    front_h = int(round(inner * 540 / 960)) + 24
    cams_h = int(round(inner * (len(r.mosaic) * 216) / (cols * 384))) + 24
    names = ("Front camera", "All cameras")
    state = qt_window_state(1, [(names[0], front_h), (names[1], cams_h)], (dock_w, dock_h), (central_w, dock_h))
    if r.lidar_style == "raster":
        lidar = f"""        - Alpha: 0.3
          Autocompute Intensity Bounds: false
          Class: rviz_default_plugins/PointCloud2
          Color: 140; 152; 172
          Color Transformer: FlatColor
          Decay Time: 0
          Enabled: true
          Name: LiDAR raster (context)
          Position Transformer: XYZ
          Selectable: false
          Size (Pixels): 2
          Size (m): 0.3
          Style: Flat Squares
{_QOS.format(rel="Best Effort", topic=r.lidar_topic)}
          Use Fixed Frame: true
          Use rainbow: true
          Value: true"""
    else:
        lidar = f"""        - Alpha: 0.4
          Autocompute Intensity Bounds: false
          Class: rviz_default_plugins/PointCloud2
          Color: 140; 152; 172
          Color Transformer: FlatColor
          Decay Time: 0
          Enabled: true
          Name: LiDAR (context)
          Position Transformer: XYZ
          Selectable: false
          Size (Pixels): 1
          Size (m): 0.05
          Style: Points
{_QOS.format(rel="Best Effort", topic=r.lidar_topic)}
          Use Fixed Frame: true
          Use rainbow: true
          Value: true"""
    parts = [
        _cloud("Lane map road", "/meteor/lane/road", "Reliable", "RGB8", "Flat Squares", 0.42, 1.0),
        _cloud("Lane map markings", "/meteor/lane/markings", "Reliable", "RGB8", "Flat Squares", 0.2, 1.0),
        lidar,
    ] + ([_cloud("METEOR 2 occupancy", "/meteor/occupancy", "Reliable", "RGB8", "Boxes", 0.36, 0.55)]
         if model == "meteor2" else []) + [
        _markers("Ego vehicle", "/meteor/ego_marker"),
        _markers("METEOR plan", "/meteor/plan_modes"),
        f"""        - Class: autoware_perception_rviz_plugin/PredictedObjects
          Color: 30; 144; 255
          Enabled: true
          Line Width: 0.2
          Name: METEOR objects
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
    ]
    if r.name == "meteor":
        parts.append(f"""        - Alpha: 0.85
          Buffer Length: 1
          Class: rviz_default_plugins/Path
          Color: 255; 214; 0
          Enabled: true
          Head Diameter: 0.3
          Head Length: 0.2
          Length: 0.3
          Line Style: Billboards
          Line Width: 0.3
          Name: Logged path (where the car drove)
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
          Value: true""")
    for name, topic, size in (("METEOR title", "/meteor/overlay_title", None), ("METEOR text", "/meteor/overlay", None)):
        parts.append(f"""        - Class: rviz_2d_overlay_plugins/TextOverlay
          Enabled: true
          Name: {name}
          Overtake BG Color Properties: false
          Overtake FG Color Properties: false
          Overtake Position Properties: false
{_QOS.format(rel="Reliable", topic=topic)}
          Value: true""")
    parts += [_image(names[0], "/meteor/debug/front_image"), _image(names[1], "/meteor/debug/cameras")]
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
  Height: {height}
  Hide Left Dock: true
  Hide Right Dock: false
  QMainWindow State: {state}
  Width: {width}
  X: 0
  Y: 0
"""


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="meteor_lib helpers")
    ap.add_argument("--make-rviz-config", metavar="OUT", help="write the demo's RViz config to OUT")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--dock-width", type=int, default=1040)
    ap.add_argument("--rig", choices=sorted(RIGS), default="meteor")
    ap.add_argument("--frame-rate", type=int, default=30, help="RViz's render rate")
    ap.add_argument("--model", choices=("meteor", "meteor2"), default="meteor")
    ap.add_argument("--make-ego-mesh", metavar="DIR", help="write a lighter copy of --mesh-src (and its textures) to DIR")
    ap.add_argument("--mesh-src", help="the COLLADA file to lighten, e.g. autoware_sample_vehicle_description's lexus.dae")
    ap.add_argument("--max-triangles", type=int, default=20000)
    a = ap.parse_args()
    if a.make_rviz_config:
        w, h = (int(v) for v in a.size.lower().split("x"))
        with open(a.make_rviz_config, "w") as f:
            f.write(rviz_config(w, h, a.dock_width, rig=a.rig, frame_rate=a.frame_rate, model=a.model))
        print(f"wrote {a.make_rviz_config} ({w}x{h}, dock {a.dock_width}, rig {a.rig}, {a.frame_rate} fps, {a.model})")
    elif a.make_ego_mesh:
        import os
        import re
        import shutil
        if not a.mesh_src:
            ap.error("--make-ego-mesh needs --mesh-src")
        src = open(a.mesh_src).read()
        out, st = decimate_dae(src, a.max_triangles)
        os.makedirs(a.make_ego_mesh, exist_ok=True)
        for img in re.findall(r"<init_from>([^<#]+\.(?:jpg|jpeg|png))</init_from>", src):   # textures next to the copy
            shutil.copy(os.path.join(os.path.dirname(a.mesh_src), img), os.path.join(a.make_ego_mesh, os.path.basename(img)))
            out = out.replace(f"<init_from>{img}</init_from>", f"<init_from>{os.path.basename(img)}</init_from>")
        dst = os.path.join(a.make_ego_mesh, os.path.basename(a.mesh_src))
        with open(dst, "w") as f:
            f.write(out)
        print(f"{dst}: {st['triangles_in']} -> {st['triangles_out']} triangles (cell {st['cell_m']} m, "
              f"vertices moved at most {st['max_shift_m']} m)")
    else:
        ap.print_help()
        sys.exit(2)
