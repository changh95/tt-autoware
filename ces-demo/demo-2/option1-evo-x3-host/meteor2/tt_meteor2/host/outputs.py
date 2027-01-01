# SPDX-License-Identifier: Apache-2.0
"""The result of one METEOR 2 frame and its ``POST /predict`` JSON.

The body keeps the field names of ``changh95/meteor-p150`` (METEOR 1), so a client of that package reads this one
the same way: ``detections`` (3D boxes with ``center`` / ``size`` / ``yaw`` / ``stationary`` / ``future``),
``trajectory`` (the chosen 3 s ego path), ``plan`` (``mode``, ``mode_probs``, ``mode_logits``, ``paths``, ``steer``,
``accel``, ``brake_prob``, ``dt``), ``traffic_light``, ``lane`` (PNG of the 800 x 500 class map), ``lane_classes``.
METEOR 2 adds: ``trajectory_6s`` and ``plan.paths_6s`` (12 points at 0.5 s), ``detections[].stationary_prob``,
``futures`` (all 3 modes) and ``future_mode_probs``, ``risk`` (the logit at the box cell), and ``occupancy``: the
16 x 200 x 200 grid as a uint8 class map (0 = free or below the display gate, else the most likely non-free class)
plus its classes, range and gate. ``output_format="npz"`` (or the runtime param ``heads``) adds ``heads``: the
compact arrays tt-autoware's ``meteor2_ref.py --compare`` reads (ego, ego_path_6s, tl, boxes, lane, occupancy).
"""
from __future__ import annotations

import base64
import io
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional

import numpy as np

from .. import io as tio
from ..reference import config as C
from .postprocess import BOX_CLASSES, OCC_CLASSES, Boxes, occ_occupied, sigmoid

__all__ = ["Meteor2Output", "LANE_CLASSES", "TL_CLASSES"]

LANE_CLASSES = ("background", "road", "sidewalk", "crosswalk", "laneline", "stopline", "road_edge", "marking",
                "parking")                                  # meteor2_*.param.yaml outputs.lane_logit
TL_CLASSES = ("none", "green", "yellow", "red")
_ENCODE_POOL: Optional[ThreadPoolExecutor] = None
_ENCODE_POOL_LOCK = threading.Lock()


def _encode_pool() -> ThreadPoolExecutor:
    global _ENCODE_POOL
    if _ENCODE_POOL is None:
        with _ENCODE_POOL_LOCK:
            if _ENCODE_POOL is None:
                _ENCODE_POOL = ThreadPoolExecutor(2, thread_name_prefix="encode")
    return _ENCODE_POOL


def _softmax(x) -> np.ndarray:
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


class Meteor2Output:
    def __init__(self, boxes: Boxes, ego: np.ndarray, ego_path_6s: np.ndarray, tl: np.ndarray, lane: np.ndarray,
                 occ_cls: np.ndarray, occ_p: np.ndarray, occ_argmax: Optional[np.ndarray] = None,
                 occ_gate: float = 0.55, occ_gate_strict: float = 0.92, form: str = "gather", heads: bool = False,
                 model: str = "meteor-2-p150", frame_id: str = "base_link",
                 timing_ms: Optional[Dict[str, float]] = None, meta: Optional[Dict[str, Any]] = None,
                 *, _occ_code: Optional[np.ndarray] = None) -> None:
        self.boxes = boxes
        self.ego = ego                                # [42]
        self.ego_path_6s = ego_path_6s                # [3, 12, 2]
        self.tl = tl                                  # [4] logits
        self.lane = lane                              # [800, 500] uint8 class
        self.occ_cls = occ_cls                        # [16, 200, 200] most likely non-free class
        self.occ_p = occ_p                            # [16, 200, 200] 1 - p(free)
        self._occ_argmax = occ_argmax                 # [16, 200, 200] argmax over all 10 classes (0 = free)
        self._occ_code = _occ_code
        self.occ_gate = occ_gate
        self.occ_gate_strict = occ_gate_strict
        self.form = form
        self.heads = heads
        self.model = model
        self.frame_id = frame_id
        self.timing_ms: Dict[str, float] = {} if timing_ms is None else timing_ms
        self.meta: Dict[str, Any] = {} if meta is None else meta

    # ---- views ----------------------------------------------------------------------------------------------
    @property
    def occ_argmax(self) -> Optional[np.ndarray]:
        if self._occ_argmax is None and self._occ_code is not None:
            cls = np.asarray(self.occ_cls, np.uint8)
            self._occ_argmax = np.multiply(cls, self._occ_code < np.uint8(10), dtype=np.uint8)
            self._occ_code = None
        return self._occ_argmax

    @occ_argmax.setter
    def occ_argmax(self, value: Optional[np.ndarray]) -> None:
        self._occ_argmax = value
        self._occ_code = None

    @property
    def mode(self) -> int:
        return int(np.argmax(self.ego[36:39]))

    def occupancy(self) -> np.ndarray:
        """uint8 [16, 200, 200]: 0 = free / under the gate, else the class (1..9). The fp32 probabilities are compared
        with the largest fp32 at or below each gate: the same as comparing them with the float gate itself."""
        cls = np.asarray(self.occ_cls, np.uint8)
        p = np.asarray(self.occ_p, np.float32)
        strict = (cls == np.uint8(7)) | (cls == np.uint8(8))
        keep = (strict & (p > _f32_floor(self.occ_gate_strict))) | ((~strict) & (p > _f32_floor(self.occ_gate)))
        return np.multiply(cls, keep, dtype=np.uint8)

    def to_dicts(self):
        b = self.boxes
        out = []
        for i in range(len(b)):
            fp = _softmax(b.mode_logits[i])
            m = int(np.argmax(fp))
            out.append({"label": BOX_CLASSES[int(b.cls[i])], "label_id": int(b.cls[i]), "score": float(b.score[i]),
                        "center": [float(b.xy[i, 0]), float(b.xy[i, 1])],
                        "size": [float(b.lw[i, 0]), float(b.lw[i, 1])], "yaw": float(b.yaw[i]),
                        "stationary": bool(b.p_stationary[i] >= 0.5), "stationary_prob": float(b.p_stationary[i]),
                        "risk": float(b.risk[i]), "future_mode": m,
                        "future": b.futures[i, m].astype(np.float64).tolist(),
                        "futures": b.futures[i].astype(np.float64).tolist(),
                        "future_mode_probs": fp.tolist()})
        return out

    def to_dict(self, output_format: str = "json") -> Dict[str, Any]:
        if output_format not in ("json", "npz"):
            raise ValueError(f"output_format must be 'json' or 'npz', not {output_format!r}")
        # Overlap PIL PNG zlib (GIL released) on a worker thread with occupancy gating + npz deflate on this thread.
        lane_fut = _encode_pool().submit(encode_png, np.asarray(self.lane, np.uint8), key="lane")
        e = np.asarray(self.ego, np.float64).reshape(-1)
        mode = self.mode
        paths = e[:36].reshape(3, 6, 2)
        brake = float(e[41])
        plan = {"mode": mode, "mode_probs": _softmax(e[36:39]).tolist(), "mode_logits": e[36:39].tolist(),
                "paths": paths.tolist(), "paths_6s": np.asarray(self.ego_path_6s, np.float64).tolist(),
                "steer": float(e[39]), "accel": float(e[40]), "brake_logit": brake,
                "brake_prob": float(sigmoid(brake)), "dt": 0.5}
        tlp = _softmax(self.tl)
        tid = int(np.argmax(self.tl))
        detections = self.to_dicts()
        occ_enc = encode(self.occupancy(), "occupancy")
        lane_enc = lane_fut.result()
        body: Dict[str, Any] = {
            "model": self.model, "form": self.form, "frame_id": self.frame_id,
            "num_detections": len(self.boxes), "detections": detections,
            "trajectory": paths[mode].tolist(), "trajectory_6s": np.asarray(self.ego_path_6s[mode], np.float64).tolist(),
            "columns": ["x", "y"], "plan": plan,
            "traffic_light": {"state": TL_CLASSES[tid], "state_id": tid, "probs": tlp.tolist()},
            "lane": lane_enc,
            "lane_classes": list(LANE_CLASSES),
            "occupancy": {"classes": occ_enc, "class_names": list(OCC_CLASSES),
                          "shape_zhw": [C.OCC_Z, C.OCC_H, C.OCC_W], "resolution_m": 0.4,
                          "range_m": {"x": [-40.0, 40.0], "y": [-40.0, 40.0], "z": [-1.0, 5.4]},
                          "gate": {"default": self.occ_gate, "vegetation_building": self.occ_gate_strict}},
            "meta": tio.to_jsonable(self.meta),
            "timing_ms": {k: float(v) for k, v in self.timing_ms.items()},
        }
        if output_format == "npz" or self.heads:
            body["heads"] = {
                "ego": encode(np.asarray(self.ego, np.float32).reshape(1, 42), "ego"),
                "ego_path_6s": encode(np.asarray(self.ego_path_6s, np.float32)[None], "ego_path_6s"),
                "tl": encode(np.asarray(self.tl, np.float32).reshape(1, 4), "tl"),
                "boxes": encode(self.boxes.as_rows(), "boxes"),
                "lane": encode(np.asarray(self.lane, np.uint8), "lane"),
                "occ_cls": encode(np.asarray(self.occ_cls, np.uint8), "occ_cls"),
                "occ_p": encode(np.asarray(self.occ_p, np.float16), "occ_p"),
            }
            occ_argmax = self.occ_argmax
            if occ_argmax is not None:
                body["heads"]["occ"] = encode(np.asarray(occ_argmax, np.uint8), "occ")
        return body

    def __repr__(self) -> str:
        return (f"Meteor2Output(form={self.form}, boxes={len(self.boxes)}, mode={self.mode}, "
                f"tl={TL_CLASSES[int(np.argmax(self.tl))]!r})")


def _f32_floor(x: float) -> np.float32:
    """The largest float32 <= x (an fp32 value v satisfies v > x exactly when v > _f32_floor(x))."""
    t = np.float32(x)
    return np.nextafter(t, np.float32(-np.inf)) if float(t) > float(x) else t


def encode(a: np.ndarray, key: str) -> dict:
    """``ttaw.io.encode_array(a, fmt="npz_compressed")`` with deflate level 1 (the same npz for ``np.load``; 5x
    faster than numpy's level, ~40 % larger on the occupancy grid)."""
    a = np.ascontiguousarray(a)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        with zf.open(f"{key}.npy", "w") as fh:
            np.lib.format.write_array(fh, a, allow_pickle=False)
    return {"format": "npz_compressed", "key": key, "dtype": str(a.dtype), "shape": list(a.shape),
            "data": base64.b64encode(buf.getvalue()).decode("ascii")}


def encode_png(image: np.ndarray, *, key: str = "image") -> dict:
    """``ttaw.io.encode_png`` with zlib level 1 (the same lossless image; ~2x faster than PIL's default level on the
    800 x 500 lane map)."""
    from PIL import Image

    a = np.asarray(image, np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", compress_level=1)
    return {"format": "png", "key": key, "dtype": "uint8", "shape": list(a.shape),
            "data": base64.b64encode(buf.getvalue()).decode("ascii")}
