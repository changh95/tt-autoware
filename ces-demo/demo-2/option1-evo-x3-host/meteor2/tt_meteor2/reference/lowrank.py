# SPDX-License-Identifier: Apache-2.0
"""The NPU form's camera-to-BEV lifts (``/vt_lr/*``, ``/gvt_lr/*``) parsed into a block low-rank map.

The released NPU graph replaces the geometric lift by fixed learned maps, unrolled into ~2,800 ONNX nodes per lift:
for every (camera, slab of rows of its input plane) a few rank-128 maps ``x_slab [C, K] @ U [K, 128] @ V [128, 625]``
each produce a 25 x 25 block of the BEV grid; the blocks are sums of such terms, stacked as 160 blocks
(16 block rows x 10 block columns of the 400 x 250 grid). Parsing it gives the same arithmetic in a form a device can
batch: per block the list of (camera, row range, U, V).

``parse_lowrank(onnx, prefix)``: ``prefix`` is ``"/vt_lr/"`` (input: the polar map [1, 8, 64 ch, 64 bins, 288 cols])
or ``"/gvt_lr/"`` (input: the paint features [1, 8, 32 ch, 162 rows, 288 cols]).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

__all__ = ["LowRankTerm", "LowRankLift", "parse_lowrank"]


@dataclass(frozen=True)
class LowRankTerm:
    cam: int                      # camera index (input axis 1)
    rows: Tuple[int, int]         # [r0, r1) on the input plane's row axis (bins for vt_lr, image rows for gvt_lr)
    cols: Tuple[int, int]         # [c0, c1) on the column axis (all 288 in v1.0)
    u: np.ndarray                 # [K, R] with K = (r1 - r0) * (c1 - c0), row-major (row, col)
    v: np.ndarray                 # [R, 625]
    first: str = ""               # node names (diagnostics)
    second: str = ""


@dataclass
class LowRankLift:
    prefix: str
    channels: int
    in_rows: int
    in_cols: int
    n_cam: int
    block: Tuple[int, int]                    # (25, 25)
    grid: Tuple[int, int]                     # (16, 10) blocks
    blocks: List[List[LowRankTerm]] = field(default_factory=list)   # per block (row-major over the block grid)

    @property
    def n_terms(self) -> int:
        return sum(len(b) for b in self.blocks)

    @property
    def n_params(self) -> int:
        seen = {}
        for b in self.blocks:
            for t in b:
                seen[t.first] = t.u.size
                seen[t.second] = t.v.size
        return int(sum(seen.values()))

    def slabs(self) -> List[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
        """Distinct (cam, rows, cols) slabs, in first-use order."""
        out, seen = [], set()
        for b in self.blocks:
            for t in b:
                k = (t.cam, t.rows, t.cols)
                if k not in seen:
                    seen.add(k)
                    out.append(k)
        return out

    def apply_numpy(self, x: np.ndarray, dtype=np.float64) -> np.ndarray:
        """x [1, n_cam, C, H, W] -> BEV [1, C, 400, 250] (sum of the block terms, float64 by default)."""
        x = np.asarray(x, dtype)[0]
        c = x.shape[1]
        bh, bw = self.block
        gh, gw = self.grid
        out = np.zeros((c, gh * bh, gw * bw), dtype)
        for k, terms in enumerate(self.blocks):
            acc = np.zeros((c, bh * bw), dtype)
            for t in terms:
                s = x[t.cam, :, t.rows[0]:t.rows[1], t.cols[0]:t.cols[1]].reshape(c, -1)
                acc += (s @ t.u.astype(dtype)) @ t.v.astype(dtype)
            r, q = divmod(k, gw)
            out[:, r * bh:(r + 1) * bh, q * bw:(q + 1) * bw] = acc.reshape(c, bh, bw)
        return out[None]


def _slice_attrs(w, node) -> Tuple[int, int, int]:
    """(axis, start, end) of a Slice whose starts / ends / axes are constants (single axis)."""
    starts = np.asarray(w.array(node.inputs[1])).ravel()
    ends = np.asarray(w.array(node.inputs[2])).ravel()
    axes = np.asarray(w.array(node.inputs[3])).ravel() if len(node.inputs) > 3 and node.inputs[3] else np.array([0])
    if len(starts) != 1:
        raise ValueError(f"{node.name}: multi-axis slice")
    return int(axes[0]), int(starts[0]), int(ends[0])


def _slab_of(w, tensor: str, prefix: str) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
    """Walk Reshape <- Slice(col) <- Slice(row) <- Squeeze <- Slice(cam) back to the lift input."""
    cam, rows, cols = None, None, None
    t = tensor
    while True:
        n = w.producer(t)
        if n is None or not n.name.startswith(prefix):
            break
        if n.op_type == "Slice":
            axis, a, b = _slice_attrs(w, n)
            if axis == 1 and cam is None and b - a == 1:
                cam = a
            elif axis == 2:
                rows = (a, b)
            elif axis == 3:
                cols = (a, b)
            else:
                raise ValueError(f"{n.name}: unexpected slice axis {axis}")
        elif n.op_type not in ("Reshape", "Squeeze"):
            raise ValueError(f"{n.name}: unexpected {n.op_type} on a slab path")
        t = n.inputs[0]
    if cam is None or rows is None or cols is None:
        raise ValueError(f"slab of {tensor} not resolved: cam={cam} rows={rows} cols={cols}")
    return cam, rows, cols


def _terms_of(w, tensor: str, prefix: str) -> List[str]:
    """The second-stage MatMul nodes summed into ``tensor`` (through Add / Unsqueeze)."""
    n = w.producer(tensor)
    if n is None:
        raise ValueError(f"{tensor}: no producer")
    if n.op_type == "MatMul":
        return [n.name]
    if n.op_type in ("Add",):
        return _terms_of(w, n.inputs[0], prefix) + _terms_of(w, n.inputs[1], prefix)
    if n.op_type in ("Unsqueeze", "Identity"):
        return _terms_of(w, n.inputs[0], prefix)
    raise ValueError(f"{n.name}: unexpected {n.op_type} in a block sum")


def parse_lowrank(w, prefix: str) -> LowRankLift:
    """``w``: a ``ttaw.weights.OnnxWeights`` of the NPU graph."""
    concat = [n for n in w.nodes("Concat") if n.name.startswith(prefix)]
    if len(concat) != 1:
        raise ValueError(f"{prefix}: {len(concat)} Concat nodes")
    concat = concat[0]
    rs = w.consumer_of(concat.outputs[0], "Reshape")
    shape6 = [int(s) for s in np.asarray(w.array(rs.inputs[1])).ravel()]       # [1, gh, gw, C, bh, bw]
    _, gh, gw, chans, bh, bw = shape6
    blocks: List[List[LowRankTerm]] = []
    in_rows = in_cols = 0
    cams = set()
    for t in concat.inputs:
        terms = []
        for name in _terms_of(w, t, prefix):
            second = w.node(name)
            v = np.asarray(w.matmul_weight(name), np.float32)
            first = w.producer(second.inputs[0])
            if first is None or first.op_type != "MatMul":
                raise ValueError(f"{name}: first stage is {first.op_type if first else None}")
            u = np.asarray(w.matmul_weight(first.name), np.float32)
            cam, rows, cols = _slab_of(w, first.inputs[0], prefix)
            if u.shape[0] != (rows[1] - rows[0]) * (cols[1] - cols[0]):
                raise ValueError(f"{first.name}: U {u.shape} vs slab {rows} x {cols}")
            terms.append(LowRankTerm(cam, rows, cols, u, v, first.name, name))
            in_rows, in_cols = max(in_rows, rows[1]), max(in_cols, cols[1])
            cams.add(cam)
        blocks.append(terms)
    if len(blocks) != gh * gw:
        raise ValueError(f"{prefix}: {len(blocks)} blocks for a {gh} x {gw} grid")
    return LowRankLift(prefix, chans, in_rows, in_cols, max(cams) + 1, (bh, bw), (gh, gw), blocks)
