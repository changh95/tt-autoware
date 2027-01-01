# SPDX-License-Identifier: Apache-2.0
"""Host decoding of METEOR 2's BEV outputs (numpy, float32 / float64), shared by the device path and the CPU reference.

Boxes (model card, ``param.yaml``): a box is a 5 x 5 local maximum of sigmoid(hm) at or above ``score`` (0.30), at
most ``topk`` (64) per class, highest first; centre x = 80 - (row + reg0) 0.4, y = 50 - (col + reg1) 0.4 (ego frame,
x forward, y left), size exp(reg2), exp(reg3), yaw = 0.5 atan2(reg4, reg5) (sin 2y / cos 2y: the box axis, front and
back are not resolved), plus sigmoid(stationary) and the 3-mode 3 s future of ``traj`` (3 x 6 x 2 offsets in metres
in the ego frame + 3 mode logits). Lanes: argmax of the 9 classes on 800 x 500 at 0.2 m. Occupancy: per (z, row,
col) the most likely non-free class and 1 - p(free); occupied when 1 - p(free) > 0.55 (vegetation, building > 0.92).

Wave 5 host optimization:
- :func:`find_peaks` accepts either an ndarray or a zero-copy ``(hm0, hm1)`` 2-tuple (avoiding an 800 KB ``np.stack``)
  and uses the AVX-512 sparse candidate scanner (:func:`._fast_native.find_peaks_sparse_f32`, 3.7x faster than full-map
  ``cv2.dilate``, bit-exact including near-zero fp64 sigmoid ties, saturated logits >= 22, borders, and NaNs).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..reference import config as C
from . import _fast_native as _nat

__all__ = ["BOX_CLASSES", "LANE_CLASSES", "OCC_CLASSES", "find_peaks", "decode_rows", "Boxes", "occ_occupied",
           "sigmoid", "max5"]

BOX_CLASSES = ("vehicle", "pedestrian")
LANE_CLASSES = None                      # names are not published in v1.0's param.yaml; ids 0..8
OCC_CLASSES = ("free", "obstacle", "vehicle", "two_wheeler", "pedestrian", "road", "sidewalk", "vegetation",
               "building", "pole_sign")
BOX_RES, BOX_X0, BOX_Y0 = 0.4, 80.0, 50.0
SCORE, TOPK = 0.30, 64
OCC_GATE, OCC_GATE_STRICT, OCC_STRICT = 0.55, 0.92, (7, 8)


def sigmoid(x):
    x = np.asarray(x, np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def max5(a: np.ndarray) -> np.ndarray:
    """5 x 5 max filter of a 2D array (borders padded with -inf), as two separable 5-tap passes (max is separable:
    the same values as the 25-shift form)."""
    h, w = a.shape
    p = np.full((h, w + 4), -np.inf)
    p[:, 2:-2] = a
    row = p[:, 0:w].copy()
    for dx in range(1, 5):
        np.maximum(row, p[:, dx:dx + w], out=row)
    q = np.full((h + 4, w), -np.inf)
    q[2:-2] = row
    out = q[0:h].copy()
    for dy in range(1, 5):
        np.maximum(out, q[dy:dy + h], out=out)
    return out


_K5 = np.ones((5, 5), np.uint8)
_CV2_MOD: Any = False


def _cv2():
    global _CV2_MOD
    if _CV2_MOD is False:
        try:
            import cv2

            _CV2_MOD = cv2
        except ImportError:
            _CV2_MOD = None
    return _CV2_MOD


def find_peaks(hm: Any, score: float = SCORE, topk: int = TOPK) -> List[Tuple[int, int, float]]:
    """hm logits [400, 250, 2] (or [2, 400, 250], or a 2-tuple ``(hm0, hm1)`` of contiguous [400, 250] views) ->
    [(class, cell, score)] per class highest first (stable order on ties, as the CPU reference)."""
    if topk <= 0 or score > 1.0 or np.isnan(score):
        return []
    if isinstance(hm, tuple) and len(hm) == 2:
        planes = [
            np.ascontiguousarray(hm[0], np.float32).reshape(C.BEV_H, C.BEV_W),
            np.ascontiguousarray(hm[1], np.float32).reshape(C.BEV_H, C.BEV_W),
        ]
    else:
        hm = np.asarray(hm, np.float32)
        if hm.shape[-1] == 2 and hm.shape[0] != 2:
            hm = np.moveaxis(hm.reshape(C.BEV_H, C.BEV_W, 2), -1, 0)
        hm = hm.reshape(2, C.BEV_H, C.BEV_W)
        planes = [np.ascontiguousarray(hm[0]), np.ascontiguousarray(hm[1])]

    use_fast = False
    t_lo = np.float32(-np.inf)
    if 0.0 < score < 1.0:
        t_logit = float(-np.log(1.0 / score - 1.0))
        if -700.0 < t_logit < 22.0:
            # Conservative float32 lower bound below t_logit (exact fp64 sigmoid filters candidates below).
            t_lo = np.float32(t_logit - max(1e-4, abs(t_logit) * 1e-6))
            use_fast = True

    out = []
    t_lo_f = float(t_lo)
    for c in range(2):
        h = planes[c]
        if use_fast:
            sparse = _nat.find_peaks_sparse_f32(h, t_lo_f)
            if sparse is not None:
                cells, vals, mx_vals = sparse
                if cells.size == 0:
                    continue
                s = sigmoid(vals)
                if t_lo <= np.float32(1e-15):
                    keep = (s >= sigmoid(mx_vals)) & (s >= score)
                else:
                    keep = s >= score
                cells, s = cells[keep], s[keep]
                if cells.size == 0:
                    continue
                order = np.argsort(-s, kind="stable")[:topk]
                out += [(c, int(cells[i]), float(s[i])) for i in order]
                continue
            cv2 = _cv2()
            if cv2 is not None:
                hmax = float(h.max())
                if hmax < t_lo:
                    continue
                if hmax < 22.0:
                    mx = cv2.dilate(h, _K5, borderType=cv2.BORDER_REPLICATE)
                    if t_lo > np.float32(1e-15):
                        cells = np.flatnonzero((h >= t_lo) & (h >= mx))
                    else:
                        cells = np.flatnonzero(
                            (h >= t_lo) & ((h >= mx) | ((mx > np.float32(-1e-15)) & (mx < np.float32(1e-15))))
                        )
                    if cells.size == 0:
                        continue
                    s = sigmoid(h.ravel()[cells])
                    if t_lo <= np.float32(1e-15):
                        keep = (s >= sigmoid(mx.ravel()[cells])) & (s >= score)
                    else:
                        keep = s >= score
                    cells, s = cells[keep], s[keep]
                    if cells.size == 0:
                        continue
                    order = np.argsort(-s, kind="stable")[:topk]
                    out += [(c, int(cells[i]), float(s[i])) for i in order]
                    continue
        s = sigmoid(h)
        peak = (s >= max5(s)) & (s >= score)
        cells = np.flatnonzero(peak)
        if cells.size:
            sc = s.ravel()[cells]
            order = np.argsort(-sc, kind="stable")[:topk]
            out += [(c, int(cells[i]), float(sc[i])) for i in order]
    return out


@dataclass
class Boxes:
    """N boxes: ``cls`` [N] int, ``score`` [N], ``xy`` [N, 2] (ego, m), ``lw`` [N, 2], ``yaw`` [N] (rad, box axis),
    ``p_stationary`` [N], ``risk`` [N] (logit at the centre cell), ``futures`` [N, 3, 6, 2] (m, ego frame),
    ``mode_logits`` [N, 3], ``cell`` [N] (BEV cell index)."""

    cls: np.ndarray
    score: np.ndarray
    xy: np.ndarray
    lw: np.ndarray
    yaw: np.ndarray
    p_stationary: np.ndarray
    risk: np.ndarray
    futures: np.ndarray
    mode_logits: np.ndarray
    cell: np.ndarray

    def __len__(self) -> int:
        return int(self.cls.size)

    def as_rows(self) -> np.ndarray:
        """[N, 8]: class, score, x, y, length, width, yaw, p_stationary (tt-autoware's ``meteor2_lib`` layout)."""
        return np.concatenate([self.cls[:, None], self.score[:, None], self.xy, self.lw, self.yaw[:, None],
                               self.p_stationary[:, None]], 1).astype(np.float32)


def decode_rows(peaks: List[Tuple[int, int, float]], rows: np.ndarray) -> Boxes:
    """peaks from :func:`find_peaks`, rows [N, >= 49] fp32 in ``tt.model.ROW_COLUMNS`` order (hm 0:2, reg 2:8,
    stationary 8, risk 9, traj 10:49) of the same cells -> :class:`Boxes`."""
    n = len(peaks)
    rows = np.asarray(rows, np.float64)
    rows = rows.reshape(n, -1) if n else np.zeros((0, 49))      # no peak: no box (reshape(0, -1) is undefined)
    cls = np.array([p[0] for p in peaks], np.int64)
    cell = np.array([p[1] for p in peaks], np.int64)
    score = np.array([p[2] for p in peaks], np.float64)
    r, q = cell // C.BEV_W, cell % C.BEV_W
    reg = rows[:, 2:8]
    x = BOX_X0 - (r + reg[:, 0]) * BOX_RES
    y = BOX_Y0 - (q + reg[:, 1]) * BOX_RES
    yaw = 0.5 * np.arctan2(reg[:, 4], reg[:, 5])
    traj = rows[:, 10:49]
    f = np.float32
    return Boxes(cls, score.astype(f), np.stack([x, y], 1).astype(f), np.exp(reg[:, 2:4]).astype(f),
                 yaw.astype(f), sigmoid(rows[:, 8]).astype(f), rows[:, 9].astype(f),
                 traj[:, :36].reshape(n, 3, 6, 2).astype(f), traj[:, 36:39].astype(f), cell)


def decode_dense(hm: np.ndarray, reg: np.ndarray, stationary: np.ndarray, risk: np.ndarray, traj: np.ndarray,
                 score: float = SCORE, topk: int = TOPK) -> Boxes:
    """The same decoding from the dense graph outputs (NCHW [1, C, 400, 250]: the CPU reference / ONNX)."""
    peaks = find_peaks(np.asarray(hm).reshape(2, C.BEV_H, C.BEV_W), score, topk)
    dense = np.concatenate([np.asarray(a, np.float32).reshape(-1, C.BEV_H * C.BEV_W)
                            for a in (hm, reg, stationary, risk, traj)], 0).T          # [100000, 49]
    return decode_rows(peaks, dense[[p[1] for p in peaks]])


def occ_occupied(cls: np.ndarray, p_occ: np.ndarray) -> np.ndarray:
    """Display mask per (cell, z): 1 - p(free) above 0.55, above 0.92 for vegetation / building."""
    cls = np.asarray(cls)
    thr = np.where(np.isin(cls, OCC_STRICT), OCC_GATE_STRICT, OCC_GATE)
    return np.asarray(p_occ) > thr


def occ_from_logits(occ_logit: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """[1, 10, 16, 200, 200] logits (CPU reference) -> (most likely non-free class, 1 - p(free)), [16, 200, 200]."""
    lg = np.asarray(occ_logit, np.float64)[0]
    m = lg.max(0)
    e = np.exp(lg - m)
    p_free = e[0] / e.sum(0)
    return lg[1:].argmax(0) + 1, 1.0 - p_free


def match_boxes(a: Boxes, b: Boxes, radius: Tuple[float, float] = (3.0, 1.5)) -> Dict[str, float]:
    """Greedy match per class, highest score of ``a`` first, centres within ``radius`` (vehicle, pedestrian)."""
    matched, dist = 0, []
    for c, rad in enumerate(radius):
        ia = np.nonzero(a.cls == c)[0]
        ib = np.nonzero(b.cls == c)[0]
        free = np.ones(ib.size, bool)
        for i in ia[np.argsort(-a.score[ia], kind="stable")]:
            if not free.any():
                break
            d = np.linalg.norm(b.xy[ib] - a.xy[i], axis=1)
            d[~free] = np.inf
            j = int(np.argmin(d))
            if d[j] <= rad:
                free[j] = False
                matched += 1
                dist.append(float(d[j]))
    return {"matched": matched, "n_a": len(a), "n_b": len(b), "recall_b": matched / max(len(b), 1),
            "precision_a": matched / max(len(a), 1), "centre_m": float(np.mean(dist)) if dist else float("nan")}
