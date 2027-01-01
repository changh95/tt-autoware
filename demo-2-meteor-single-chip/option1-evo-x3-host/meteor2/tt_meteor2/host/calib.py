# SPDX-License-Identifier: Apache-2.0
"""Per-calibration lift tables of the Gather form (numpy only; computed once per rig and cached by its key).

The Gather graph projects its 100,000 fixed BEV ground points into every camera with the run-time K and T_cam_ego.
Everything that depends on the calibration alone is computed here, in float32 and in the graph's operation order
(``reference.model.lift_geometry`` / ``paint_geometry``), so the device only samples and sums:

- ``lift_grid`` [8, 400, 250, 2] float32: the (column, depth bin) of each ground point in each camera as a
  ``ttnn.grid_sample`` coordinate (align_corners=False normalisation of the pixel coordinate, which samples the same
  points as the graph's align_corners=True form); ``OUTSIDE`` where the graph's validity mask is 0 (an exact zero
  sample);
- ``lift_inv_count`` [100000] float32: 1 / max(1, number of cameras that see the point) (the graph's mean);
- ``paint_index`` [S, 100000] uint32: per slot the feature row ``(cam * 162 + rr) * 288 + rc`` of the nearest pixel,
  or the sentinel (the zero row after the 8 x 162 x 288 rows); ``S`` = the most cameras that see one point;
- ``paint_inv_count`` [100000] float32.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ..reference import config as C
from ..reference.model import lift_geometry, paint_geometry

__all__ = ["LiftTables", "lift_tables", "rig_key", "OUTSIDE", "PAINT_ROWS", "PAINT_SENTINEL", "LIFT_ROWS",
           "LIFT_SENTINEL", "lift_numpy", "lift_taps_numpy", "paint_numpy"]

OUTSIDE = np.float32(-4.0)           # ttaw.ops.deform.OUTSIDE: all four taps miss the input
PAINT_ROWS = C.N_CAM * C.FEAT_H * C.FEAT_W
PAINT_SENTINEL = PAINT_ROWS


def rig_key(K: np.ndarray, T_cam_ego: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(K, np.float32)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(T_cam_ego, np.float32)).tobytes())
    return h.hexdigest()[:16]


def _pixel_to_grid(px: np.ndarray, size: int) -> np.ndarray:
    f = np.float32
    return (f(2.0) * px.astype(np.float32) + f(1.0)) / f(size) - f(1.0)


LIFT_ROWS = C.N_CAM * C.N_BINS * C.FEAT_W          # rows of the polar map [cam, bin, col] (64 ctx channels)
LIFT_SENTINEL = LIFT_ROWS


@dataclass
class LiftTables:
    key: str
    lift_index: np.ndarray         # [K, 100000] uint32: polar row of each bilinear tap, LIFT_SENTINEL when unused
    lift_weight: np.ndarray        # [K, 100000] float32: bilinear weight x 0.5 / count (0 when unused)
    lift_grid: np.ndarray          # [8, 400, 250, 2] float32
    lift_inv_count: np.ndarray     # [100000] float32
    lift_count: np.ndarray         # [100000] int (diagnostics)
    paint_index: np.ndarray        # [S, 100000] uint32
    paint_inv_count: np.ndarray    # [100000] float32
    paint_count: np.ndarray        # [100000] int

    @property
    def paint_slots(self) -> int:
        return int(self.paint_index.shape[0])

    def describe(self) -> Dict[str, object]:
        return {"key": self.key, "lift_slots": int(self.lift_index.shape[0]),
                "lift_cells_by_cams": np.bincount(self.lift_count, minlength=4).tolist(),
                "lift_cells_seen": int((self.lift_count > 0).sum()),
                "lift_max_cams": int(self.lift_count.max()), "paint_slots": self.paint_slots,
                "paint_cells_seen": int((self.paint_count > 0).sum())}


def lift_tables(K: np.ndarray, T_cam_ego: np.ndarray, pts: np.ndarray, z_fill: np.ndarray,
                min_paint_slots: int = 1) -> LiftTables:
    """K [8, 3, 3] (of the 1152 x 648 network input), T_cam_ego [8, 4, 4], pts [4, 100000] (the graph constant),
    z_fill [8, 100000] (the graph constant)."""
    K = np.asarray(K, np.float32).reshape(C.N_CAM, 3, 3)
    T = np.asarray(T_cam_ego, np.float32).reshape(C.N_CAM, 4, 4)
    g = lift_geometry(K, T, pts)
    valid = g["valid"]
    gx = _pixel_to_grid(g["col"], C.FEAT_W)
    gy = _pixel_to_grid(g["bin"], C.N_BINS)
    gx = np.where(valid, gx, OUTSIDE).astype(np.float32)
    gy = np.where(valid, gy, OUTSIDE).astype(np.float32)
    grid = np.stack([gx, gy], -1).reshape(C.N_CAM, C.BEV_H, C.BEV_W, 2)
    cnt = valid.sum(0)
    inv = (np.float32(1.0) / np.maximum(cnt, 1).astype(np.float32)).astype(np.float32)
    lidx, lw = _lift_taps(g["col"], g["bin"], valid, cnt)

    p = paint_geometry(K, T, pts, z_fill)
    pv = p["valid"]
    rows = (np.arange(C.N_CAM)[:, None] * C.FEAT_H + p["rr"]) * C.FEAT_W + p["rc"]
    pcnt = pv.sum(0)
    slots = max(int(pcnt.max()), int(min_paint_slots))
    idx = np.full((slots, C.BEV_CELLS), PAINT_SENTINEL, np.uint32)
    fill = np.zeros(C.BEV_CELLS, np.int64)
    for cam in range(C.N_CAM):                       # camera order = the graph's summation order
        m = pv[cam]
        cells = np.nonzero(m)[0]
        idx[fill[cells], cells] = rows[cam, cells].astype(np.uint32)
        fill[cells] += 1
    pinv = (np.float32(1.0) / np.maximum(pcnt, 1).astype(np.float32)).astype(np.float32)
    return LiftTables(rig_key(K, T), lidx, lw, grid, inv, cnt, idx, pinv, pcnt)


def _lift_taps(col: np.ndarray, b: np.ndarray, valid: np.ndarray, cnt: np.ndarray):
    """The four bilinear taps of every (camera, point) the graph keeps, as rows of the polar map, packed per point
    into K = 4 x (most cameras of one point) slots in camera order; weights in float64 then float32, x 0.5 / count
    (the polar product's 0.5 and the camera mean). Equals align_corners=True grid_sample: a tap on the last row /
    column has weight exactly 0 there (col <= 287 and bin <= 63 are inside), and is clamped to stay in range."""
    k = 4 * max(int(cnt.max()), 1)
    idx = np.full((k, C.BEV_CELLS), LIFT_SENTINEL, np.uint32)
    wt = np.zeros((k, C.BEV_CELLS), np.float32)
    fill = np.zeros(C.BEV_CELLS, np.int64)
    scale = 0.5 / np.maximum(cnt, 1).astype(np.float64)
    for cam in range(C.N_CAM):
        cells = np.nonzero(valid[cam])[0]
        x = col[cam, cells].astype(np.float64)
        y = b[cam, cells].astype(np.float64)
        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                xi = np.minimum(x0 + dx, C.FEAT_W - 1)
                yi = np.minimum(y0 + dy, C.N_BINS - 1)
                s = fill[cells]
                idx[s, cells] = ((cam * C.N_BINS + yi) * C.FEAT_W + xi).astype(np.uint32)
                wt[s, cells] = (wx * wy * scale[cells]).astype(np.float32)
                fill[cells] += 1
    return idx, wt


def lift_taps_numpy(tables: LiftTables, polar: np.ndarray) -> np.ndarray:
    """Host emulation of the tap-table lift: ``polar`` [8, 64 ch, 64 bins, 288] (the graph's, x0.5 included) ->
    [1, 64, 400, 250]. The device reads the polar map without the 0.5 (folded into the weights)."""
    rows = (np.asarray(polar, np.float64) * 2.0).transpose(0, 2, 3, 1).reshape(-1, polar.shape[1])
    rows = np.concatenate([rows, np.zeros((1, rows.shape[1]))], 0)
    acc = (rows[tables.lift_index.astype(np.int64)] * tables.lift_weight[..., None].astype(np.float64)).sum(0)
    return acc.T.reshape(1, -1, C.BEV_H, C.BEV_W)


def lift_numpy(tables: LiftTables, polar: np.ndarray) -> np.ndarray:
    """Host emulation of the device lift on ``polar`` [8, 64 ch, 64 bins, 288] (bilinear, float64) -> [1, 64, 400, 250]
    (the oracle of the table path; equals ``reference.model.Meteor2Net.lift_gather`` up to rounding)."""
    pol = np.asarray(polar, np.float64)
    n, c, hb, wc = pol.shape
    out = np.zeros((c, C.BEV_CELLS))
    g = tables.lift_grid.reshape(n, -1, 2).astype(np.float64)
    for cam in range(n):
        x = (g[cam, :, 0] + 1.0) * wc / 2.0 - 0.5
        y = (g[cam, :, 1] + 1.0) * hb / 2.0 - 0.5
        ok = g[cam, :, 0] > -2.0
        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        acc = np.zeros((c, C.BEV_CELLS))
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                xi, yi = x0 + dx, y0 + dy
                inb = ok & (xi >= 0) & (xi < wc) & (yi >= 0) & (yi < hb)
                v = np.zeros((c, C.BEV_CELLS))
                v[:, inb] = pol[cam][:, yi[inb], xi[inb]]
                acc += v * (wx * wy)[None]
        out += acc
    out *= tables.lift_inv_count[None].astype(np.float64)
    return out.reshape(1, c, C.BEV_H, C.BEV_W)


def paint_numpy(tables: LiftTables, paint: np.ndarray) -> np.ndarray:
    """Host emulation of the device paint gather on ``paint`` [8, 32, 162, 288] -> [1, 32, 400, 250]."""
    rows = np.asarray(paint, np.float64).transpose(0, 2, 3, 1).reshape(-1, paint.shape[1])
    rows = np.concatenate([rows, np.zeros((1, rows.shape[1]))], 0)
    acc = rows[tables.paint_index.astype(np.int64)].sum(0)            # [100000, 32]
    acc *= tables.paint_inv_count[:, None].astype(np.float64)
    return acc.T.reshape(1, -1, C.BEV_H, C.BEV_W)
