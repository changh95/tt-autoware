#!/usr/bin/env python3
"""meteor2_lib.py - METEOR 2 (AutowareFoundation/meteor2 v1.0, TIER IV) input and output logic, shared by the CPU
reference (meteor2_ref.py) and, later, the Autoware demo node.

METEOR 2 comes in two forms of one network that differ only in the camera-to-BEV lift (model card, param.yaml):
  gather  19.4 M parameters; the camera calibration (K, T_cam_ego) is a run-time input, evaluated with GridSample.
  npu     370.3 M parameters, 351.5 M of them learned low-rank lift maps (constant MatMul); the geometry of TIER IV's
          8-camera rig is inside the weights, there is no calibration input (other rigs need re-training).
Both take 8 cameras at 1152x648 plus ego speed, acceleration, ego-motion history and an optional route, and give the
same outputs (param.yaml `outputs`).

The inputs follow the training / validation pipeline of tier4/METEOR at commit d1a541ff (bevlane/dataset.py):
  imgs      8 cameras in METEOR2_CAMERAS order, RGB uint8 [8, 3, 648, 1152]. The public demo scenes are 768x432:
            upscale() resizes the 0..1 float image with cv2.INTER_CUBIC (BevLaneDataset with img_scale 1.5) and
            rounds to uint8, which is what the ONNX graph takes (the card measures the rounding as harmless for
            the path error: 3 s ADE 0.618 m float vs 0.616 m uint8). Upstream resizes the normalised float image
            and keeps the cubic overshoot; the uint8 input clips it to 0..255 (resize and normalisation commute
            otherwise).
  K         manifest K with rows 0 and 1 times 1.5 (fx, cx, fy, cy follow the pixels; dataset.py "K[:, :2] *=").
  T_cam_ego inverse of the manifest T_ego_cam (float32, as dataset.py).
  v0        ego_motion.npz v0 of the frame.
  acc       causal_acc(): backward difference of v0 over 2 frames. The npz "acc" looks up to 0.6 s ahead
            (central difference + smoothing), so dataset.py uses it as a training target only.
  ego_hist  ego_hist(): 8 rows of 0.5 s from the poses up to now, newest first (dataset.py rmap_inputs).
  route     route_input(): 6 points 5..50 m ahead along the DRIVEN path (dataset.py route_pts) and a flag 1.0,
            or 13 zeros (no route). The driven path knows where the car went (a navigation oracle); whoever shows
            a result made with it says so.
The frame period dt of a scene is estimated from pose displacement / v0 over moving frames (frame_dt, 0.2 s default),
as both dataset.py helpers do.

Outputs: decode_ego() splits the 42-value ego vector (3 candidates x 6 waypoints x (x, y) at 0.5 s, 3 scores,
steer / accel / brake), decode_boxes() turns the box heads into boxes with param.yaml's host_defaults
(5 x 5 peak on sigmoid(hm), top 64 per class, score >= 0.30).
Frames: ego = x forward, y left, z up, metres (Autoware base_link on the road surface).

numpy only; cv2 is imported lazily by upscale(), so the host tests of the rest need no cv2.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

METEOR2_CAMERAS = ("CAM_FRONT_WIDE", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_WIDE", "CAM_BACK_LEFT",
                   "CAM_BACK_RIGHT", "CAM_FRONT_NARROW", "CAM_BACK_NARROW")   # order fixed by training
NET_W, NET_H = 1152, 648
FORMS = ("gather", "npu")
ROUTE_D = (5.0, 10.0, 15.0, 20.0, 30.0, 50.0)   # route point arc lengths, m
STEP_S = 0.5                                    # ego history rows and ego path waypoints
SOURCE = "tier4/METEOR@d1a541ff68ee6809c972ec708371f96e95796dce bevlane/dataset.py"

# Box grid of the heads (param.yaml): rows x cols 400 x 250 at 0.4 m, row = (80 - x) / 0.4, col = (50 - y) / 0.4.
BOX_RES = 0.4
BOX_X0, BOX_Y0 = 80.0, 50.0
BOX_CLASSES = ("vehicle", "vru")
BOX_SCORE = 0.30
BOX_TOPK = 64
TL_CLASSES = ("none", "green", "yellow", "red")


# ---------------------------------------------------------------------------------------------------- inputs

def frame_dt(pose: np.ndarray, v0: np.ndarray, default: float = 0.2) -> float:
    """Frame period of a scene: median of pose displacement / v0 over frames moving faster than 3 m/s, clipped to
    0.05..1 s; `default` with fewer than 5 such frames (dataset.py rmap_inputs and causal_acc)."""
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
    """Current acceleration from past samples only: (v0[fi] - v0[fi-n]) / (n dt), clipped to +-8 m/s^2; 0 for the
    first n frames or a non-finite value (dataset.py causal_acc)."""
    if fi - n < 0 or fi >= len(v0):
        return 0.0
    a = (float(v0[fi]) - float(v0[fi - n])) / (n * dt)
    return float(np.clip(a, -8.0, 8.0)) if np.isfinite(a) else 0.0


def pose_at(pose: np.ndarray, fi: int, t: float, dt: float) -> Optional[np.ndarray]:
    """Pose (x, y, yaw) t seconds from frame fi, linearly interpolated (yaw along the short way round); None outside
    the recording. For t <= 0 this is dataset.py rmap_inputs' at(t)."""
    x = fi + t / dt
    if x < 0 or fi >= len(pose) or x > len(pose) - 1:
        return None
    i0 = int(np.floor(x))
    i1 = min(i0 + 1, len(pose) - 1)
    r = x - i0
    p = pose[i0] * (1 - r) + pose[i1] * r
    p[2] = pose[i0, 2] + r * np.arctan2(np.sin(pose[i1, 2] - pose[i0, 2]), np.cos(pose[i1, 2] - pose[i0, 2]))
    return p


def ego_hist(pose: np.ndarray, fi: int, dt: float) -> np.ndarray:
    """Ego-motion history [32]: 8 rows, row k covers [t - 0.5 (k + 1), t - 0.5 k] s, newest first:
    speed / 10, longitudinal acceleration / 3 (clipped to +-8), yaw rate / 0.5 (clipped to +-2),
    curvature / 0.1 (clipped to +-0.5); rows without history are zeros (dataset.py rmap_inputs, poses up to now only)."""
    pose = np.asarray(pose, np.float64)
    hist = np.zeros((8, 4), np.float32)
    P = [pose_at(pose, fi, -STEP_S * k, dt) for k in range(10)]
    vel: List[Optional[Tuple[float, float]]] = [None] * 9
    for k in range(9):
        if P[k] is not None and P[k + 1] is not None:
            dyaw = np.arctan2(np.sin(P[k][2] - P[k + 1][2]), np.cos(P[k][2] - P[k + 1][2]))
            vel[k] = (float(np.hypot(*(P[k][:2] - P[k + 1][:2]))) / STEP_S, float(dyaw) / STEP_S)
    for k in range(8):
        if vel[k] is None:
            continue
        sp, yr = vel[k]
        ac = (sp - vel[k + 1][0]) / STEP_S if vel[k + 1] is not None else 0.0
        hist[k] = (sp / 10.0, np.clip(ac, -8, 8) / 3.0, np.clip(yr, -2, 2) / 0.5,
                   np.clip(yr / max(sp, 0.1), -0.5, 0.5) / 0.1)
    return hist.reshape(-1)


def route_pts(pose: np.ndarray, i: int) -> np.ndarray:
    """Route points of frame i [12]: the points 5, 10, 15, 20, 30, 50 m of arc length ahead along the DRIVEN path
    (pose[i:], x y yaw in the world), in the ego frame of frame i, divided by 10. Past the end of the recording the
    route goes on straight along its last course (dataset.py route_pts, verbatim)."""
    p = np.asarray(pose[i:], np.float64)
    xy = p[:, :2] - p[0, :2]
    c, s = np.cos(p[0, 2]), np.sin(p[0, 2])
    loc = np.stack([c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]], 1)
    seg = np.linalg.norm(np.diff(loc, axis=0), axis=1) if len(loc) > 1 else np.zeros(0)
    keep = np.r_[True, seg > 0.05]
    loc = loc[keep]                                                   # drop the points of a standstill
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loc, axis=0), axis=1))] if len(loc) > 1 else np.zeros(1)
    if len(loc) > 1 and d[-1] > 1.0:
        j = np.searchsorted(d, d[-1] - 1.0)
        u = loc[-1] - loc[max(min(j, len(loc) - 2), 0)]
        u = u / max(np.linalg.norm(u), 1e-6)
    else:
        u = np.array([1.0, 0.0])                                      # no path: straight ahead
    out = np.zeros((len(ROUTE_D), 2), np.float32)
    for k, r in enumerate(ROUTE_D):
        if r <= d[-1]:
            out[k] = [np.interp(r, d, loc[:, 0]), np.interp(r, d, loc[:, 1])]
        else:
            out[k] = loc[-1] + u * (r - d[-1])
    return (out / 10.0).reshape(-1)


def route_input(pose: np.ndarray, i: int, use_route: bool) -> np.ndarray:
    """Graph input `route` [13]: route_pts and the flag 1.0, or all zeros (= no route)."""
    if not use_route:
        return np.zeros(13, np.float32)
    return np.concatenate([route_pts(pose, i), [1.0]]).astype(np.float32)


def scale_K(K: np.ndarray, s: float) -> np.ndarray:
    """Intrinsics of an image resized by s: rows 0 and 1 times s (dataset.py, no half-pixel shift)."""
    out = np.array(K, np.float32, copy=True)
    out[:2] *= s
    return out


def cam_ego(T_ego_cam: np.ndarray) -> np.ndarray:
    """T_cam_ego (ego -> camera) from the manifest's T_ego_cam, inverted in float32 as dataset.py does."""
    return np.linalg.inv(np.asarray(T_ego_cam, np.float32))


def upscale(img_rgb: np.ndarray, w: int = NET_W, h: int = NET_H) -> np.ndarray:
    """RGB uint8 HxWx3 -> RGB uint8 h x w x 3: the 0..1 float image resized with INTER_CUBIC up / INTER_AREA down
    (dataset.py), then rounded and clipped to uint8."""
    import cv2  # lazily: the rest of the module needs no cv2
    if img_rgb.shape[1] == w and img_rgb.shape[0] == h:
        return np.ascontiguousarray(img_rgb, np.uint8)
    f = img_rgb.astype(np.float32) / 255.0
    r = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA if img_rgb.shape[1] > w else cv2.INTER_CUBIC)
    return np.clip(np.rint(r * 255.0), 0, 255).astype(np.uint8)


def future_path(pose: np.ndarray, fi: int, dt: float, n: int = 12) -> np.ndarray:
    """Recorded future [n, 2] at 0.5 s steps (0.5 .. n/2 s) in the ego frame of frame fi; NaN past the recording."""
    pose = np.asarray(pose, np.float64)
    x0, y0, h0 = pose[fi]
    c, s = math.cos(h0), math.sin(h0)
    out = np.full((n, 2), np.nan)
    for k in range(1, n + 1):
        p = pose_at(pose, fi, STEP_S * k, dt)
        if p is not None:
            dx, dy = p[0] - x0, p[1] - y0
            out[k - 1] = (c * dx + s * dy, -s * dx + c * dy)
    return out


# ---------------------------------------------------------------------------------------------------- outputs

def decode_ego(ego: np.ndarray) -> Dict[str, object]:
    """ego [42] -> paths [3, 6, 2] (m, 0.5 .. 3 s), scores [3], best (argmax of the scores), steer, accel, brake."""
    e = np.asarray(ego, np.float32).reshape(-1)
    if e.size != 42:
        raise ValueError(f"ego must have 42 values, got {e.size}")
    scores = e[36:39]
    return {"paths": e[:36].reshape(3, 6, 2), "scores": scores, "best": int(np.argmax(scores)),
            "steer": float(e[39]), "accel": float(e[40]), "brake": float(e[41])}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def _max5(a: np.ndarray) -> np.ndarray:
    """5 x 5 max filter of a 2D array (borders padded with -inf)."""
    h, w = a.shape
    p = np.full((h + 4, w + 4), -np.inf)
    p[2:-2, 2:-2] = a
    out = np.full_like(a, -np.inf, dtype=np.float64)
    for dy in range(5):
        for dx in range(5):
            np.maximum(out, p[dy:dy + h, dx:dx + w], out=out)
    return out


def decode_boxes(hm: np.ndarray, reg: np.ndarray, stationary: Optional[np.ndarray] = None,
                 score: float = BOX_SCORE, topk: int = BOX_TOPK) -> np.ndarray:
    """Box heads -> float32 [N, 8]: class (0 vehicle, 1 VRU), score, x, y, length, width, yaw, stationary probability.
    A box is a 5 x 5 peak of sigmoid(hm) at or above `score`, at most `topk` per class, highest first; centre
    x = 80 - (row + d_row) 0.4, y = 50 - (col + d_col) 0.4, size exp(log l), exp(log w), yaw = 0.5 atan2(sin 2y, cos 2y)
    (box axis: front and back are not resolved). hm [1|-, 2, 400, 250], reg [1|-, 6, 400, 250]."""
    hm = np.asarray(hm).reshape(-1, *np.asarray(hm).shape[-2:])
    reg = np.asarray(reg).reshape(-1, *np.asarray(reg).shape[-2:])
    st = None if stationary is None else np.asarray(stationary).reshape(np.asarray(stationary).shape[-2:])
    rows: List[List[float]] = []
    for c in range(hm.shape[0]):
        s = sigmoid(hm[c])
        peak = (s >= _max5(s)) & (s >= score)
        r, q = np.nonzero(peak)
        if r.size == 0:
            continue
        order = np.argsort(-s[r, q], kind="stable")[:topk]
        for i in order:
            ri, qi = int(r[i]), int(q[i])
            x = BOX_X0 - (ri + float(reg[0, ri, qi])) * BOX_RES
            y = BOX_Y0 - (qi + float(reg[1, ri, qi])) * BOX_RES
            yaw = 0.5 * math.atan2(float(reg[4, ri, qi]), float(reg[5, ri, qi]))
            p_st = float(sigmoid(st[ri, qi])) if st is not None else float("nan")
            rows.append([c, float(s[ri, qi]), x, y, math.exp(float(reg[2, ri, qi])), math.exp(float(reg[3, ri, qi])),
                         yaw, p_st])
    return np.asarray(rows, np.float32).reshape(-1, 8)


MATCH_RADIUS_M = (3.0, 1.5)   # vehicle, VRU (param.yaml host_defaults box_match_radius_m)


def match_boxes(a: np.ndarray, b: np.ndarray) -> Tuple[int, int, int, float]:
    """Greedy match of two decode_boxes() sets, per class, highest score of `a` first, centres within MATCH_RADIUS_M.
    Returns (matched, len(a), len(b), mean centre distance of the matches or nan)."""
    a = np.asarray(a, np.float64).reshape(-1, 8)
    b = np.asarray(b, np.float64).reshape(-1, 8)
    matched, dist = 0, []
    for c, rad in enumerate(MATCH_RADIUS_M):
        A = a[a[:, 0] == c]
        B = b[b[:, 0] == c]
        free = np.ones(len(B), bool)
        for i in np.argsort(-A[:, 1], kind="stable"):
            if not free.any():
                break
            d = np.hypot(B[:, 2] - A[i, 2], B[:, 3] - A[i, 3])
            d[~free] = np.inf
            j = int(np.argmin(d))
            if d[j] <= rad:
                free[j] = False
                matched += 1
                dist.append(float(d[j]))
    return matched, len(a), len(b), (float(np.mean(dist)) if dist else float("nan"))


def compare_outputs(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Agreement of two output sets of one frame (the compact npz of meteor2_ref.py: ego, ego_path_6s, tl, boxes,
    lane, occ). Each side's chosen 6 s path is its own best-scored candidate."""
    ea, eb = decode_ego(a["ego"]), decode_ego(b["ego"])
    pa = np.asarray(a["ego_path_6s"], np.float64).reshape(3, 12, 2)
    pb = np.asarray(b["ego_path_6s"], np.float64).reshape(3, 12, 2)
    m, na, nb, md = match_boxes(a["boxes"], b["boxes"])
    return {"path_m": float(np.linalg.norm(pa[ea["best"]] - pb[eb["best"]], axis=1).mean()),
            "path_same_candidate_m": float(np.linalg.norm(pa[ea["best"]] - pb[ea["best"]], axis=1).mean()),
            "same_best": float(ea["best"] == eb["best"]),
            "same_tl": float(int(np.argmax(np.asarray(a["tl"]).reshape(-1))) == int(np.argmax(np.asarray(b["tl"]).reshape(-1)))),
            "lane": float((np.asarray(a["lane"]) == np.asarray(b["lane"])).mean()),
            "occ": float((np.asarray(a["occ"]) == np.asarray(b["occ"])).mean()),
            "box_recall_a_in_b": (m / na) if na else float("nan"), "box_recall_b_in_a": (m / nb) if nb else float("nan"),
            "box_centre_m": md, "boxes_a": float(na), "boxes_b": float(nb)}


def path_errors(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, int]:
    """(ADE, FDE, n) over the waypoints where gt is finite; (nan, nan, 0) when none is. FDE = error at the last one."""
    pred = np.asarray(pred, np.float64)
    gt = np.asarray(gt, np.float64)
    ok = np.isfinite(gt).all(axis=1)
    if not ok.any():
        return float("nan"), float("nan"), 0
    e = np.linalg.norm(pred[ok] - gt[ok], axis=1)
    return float(e.mean()), float(e[-1]), int(ok.sum())
