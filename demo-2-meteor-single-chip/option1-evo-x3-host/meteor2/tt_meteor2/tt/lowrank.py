# SPDX-License-Identifier: Apache-2.0
"""NPU form: the block low-rank camera-to-BEV map (``reference.lowrank``) on the device.

The device input is a feature plane as NHWC rows: the polar map ``[8, 64 bins, 288 cols, 64 ch]`` (``vt``) or the
paint features ``[8, 162 rows, 288 cols, 32 ch]`` (``gvt``). A term's slab (camera ``n``, plane rows ``[r0, r1)``,
all 288 columns) is the contiguous row range ``[(n * H + r0) * 288, (n * H + r1) * 288)`` - always tile-aligned
because 288 = 9 x 32 - so ``X_t = rows[slab]`` [K, C] and the term is ``V^T (U^T X_t)`` [625, C] (rows = the 25 x
25 cells of its block). v0:

1. per distinct slab: ``Z = [U_a | U_b | ...]^T @ X_slab`` (all terms reading the slab in one matmul) -> [128 m, C];
2. the Z of every term stacked -> one batched ``V_t^T @ Z_t`` ([T, 640, 128] x [T, 128, C], 625 padded to 640);
3. block sums as ONE 0/1 matmul ``S [160, T] @ [T, 640 C]`` (fp32 accumulation; each block sums 1-4 terms);
4. the 160 blocks [16, 10, 25, 25, C] -> BEV rows [400, 250, C] (a ROW_MAJOR permute).

``scale`` multiplies the result (0.5 of the polar product, folded out of the device polar map).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from ..reference import config as C
from ..reference.lowrank import LowRankLift
from ..ttaw.ops.conv import FeatureMap

__all__ = ["TtLowRankLift"]


class TtLowRankLift:
    def __init__(self, device: Any, lift: LowRankLift, *, name: str = "lr", weights_dtype: str = "bfloat16"):
        self.device = device
        self.lift = lift
        self.name = name
        self.weights_dtype = weights_dtype
        slabs: List[Tuple[int, Tuple[int, int]]] = []
        self.terms = []                                   # (block, slab index, position of the term in the slab)
        by_slab: Dict[Tuple[int, Tuple[int, int]], List[Tuple[int, Any]]] = {}
        for b, terms in enumerate(lift.blocks):
            for t in terms:
                if t.cols != (0, lift.in_cols):
                    raise ValueError(f"{name}: slab columns {t.cols} are not the whole plane")
                key = (t.cam, t.rows)
                if key not in by_slab:
                    by_slab[key] = []
                    slabs.append(key)
                by_slab[key].append((b, t))
        self.slabs = slabs
        self.slab_terms = [by_slab[k] for k in slabs]
        self.n_terms = sum(len(v) for v in self.slab_terms)
        self._dev: Dict[str, Any] = {}
        self.rank = int(lift.blocks[0][0].u.shape[1])

    # ------------------------------------------------------------------ device constants
    def _prepare(self, ch: int):
        if self._dev:
            return
        import torch
        import ttnn

        dt = {"bfloat16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}[self.weights_dtype]
        dram = ttnn.DRAM_MEMORY_CONFIG
        r = self.rank
        ut, vt, order = [], [], []
        for si, terms in enumerate(self.slab_terms):
            u = np.concatenate([t.u for _, t in terms], 1)                       # [K, r m]
            ut.append(ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(u.T)[None, None]), dtype=dt,
                                      layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=dram))
            for j, (b, t) in enumerate(terms):
                order.append(b)
                v = np.zeros((640, r), np.float32)
                v[:625] = t.v.T
                vt.append(v)
        self._dev["ut"] = ut
        gx = self.device.compute_with_storage_grid_size().x
        gy = self.device.compute_with_storage_grid_size().y
        self.t_pad = -(-len(order) // (gx * gy)) * (gx * gy)                     # T padded to whole waves of cores
        vt += [np.zeros((640, r), np.float32)] * (self.t_pad - len(order))
        self._dev["vt"] = ttnn.from_torch(torch.from_numpy(np.stack(vt)), dtype=dt, layout=ttnn.TILE_LAYOUT,
                                          device=self.device, memory_config=dram)            # [T', 640, r]
        self._dev["zpad"] = ttnn.from_torch(torch.zeros(self.t_pad - len(order), r, ch), dtype=ttnn.bfloat16,
                                            layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=dram)
        per_m = (640 // 32) * (self.t_pad // (gx * gy))
        self._dev["cfg"] = ttnn.MatmulMultiCoreReuseProgramConfig(
            compute_with_storage_grid_size=(gx, gy), in0_block_w=r // 32, out_subblock_h=2, out_subblock_w=1,
            per_core_M=per_m, per_core_N=ch // 32)
        s = np.zeros((1, 1, len(self.lift.blocks), self.t_pad), np.float32)
        for k, b in enumerate(order):
            s[0, 0, b, k] = 1.0
        self._dev["sum"] = ttnn.from_torch(torch.from_numpy(s), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                           device=self.device, memory_config=dram)
        self.n_terms = len(order)

    # ------------------------------------------------------------------ forward
    def __call__(self, x: Any, *, scale: float = 1.0) -> FeatureMap:
        """``x``: the plane as a ROW_MAJOR [n, H, 288, C] tensor (the polar map) or a FeatureMap of NHWC rows
        (paint features) -> BEV FeatureMap [1, 1, 100000, C] (TILE, bf16)."""
        import ttnn
        from ..ttaw.precision import compute_kernel_config

        if isinstance(x, FeatureMap):
            rows, ch = x.tensor, x.channels
            if rows.layout != ttnn.TILE_LAYOUT:
                rows = ttnn.to_layout(rows, ttnn.TILE_LAYOUT)
            rows = ttnn.reshape(rows, (1, 1, x.rows, ch))
            plane_h = x.height
        else:
            n, plane_h, wc, ch = (int(s) for s in x.shape)
            rows = ttnn.to_layout(ttnn.reshape(x, (1, 1, n * plane_h * wc, ch)), ttnn.TILE_LAYOUT)
        self._prepare(ch)
        ckc = compute_kernel_config("HiFi4", fp32_acc=True, packer_l1_acc=True)
        wcols = self.lift.in_cols
        zs = []
        for (cam, (r0, r1)), ut in zip(self.slabs, self._dev["ut"]):
            a = (cam * plane_h + r0) * wcols
            xs = ttnn.slice(rows, (0, 0, a, 0), (1, 1, a + (r1 - r0) * wcols, ch))
            z = ttnn.matmul(ut, xs, dtype=ttnn.bfloat16, compute_kernel_config=ckc)   # [1, 1, r m, C]
            ttnn.deallocate(xs)
            zs.append(ttnn.reshape(z, (int(z.shape[-2]) // self.rank, self.rank, ch)))
        z = ttnn.concat(zs + [self._dev["zpad"]], dim=0)                               # [T', r, C]
        for t in zs:
            ttnn.deallocate(t)
        y = ttnn.matmul(self._dev["vt"], z, dtype=ttnn.bfloat16, compute_kernel_config=ckc,
                        program_config=self._dev["cfg"])                                  # [T', 640, C]
        ttnn.deallocate(z)
        t_count = int(y.shape[0])
        y = ttnn.reshape(y, (1, 1, t_count, 640 * ch))
        blocks = ttnn.matmul(self._dev["sum"], y, dtype=ttnn.bfloat16, compute_kernel_config=ckc)  # [1, 1, 160, 640 C]
        ttnn.deallocate(y)
        if scale != 1.0:
            blocks = ttnn.multiply(blocks, float(scale))
        gh, gw = self.lift.grid
        bh, bw = self.lift.block
        b = ttnn.to_layout(blocks, ttnn.ROW_MAJOR_LAYOUT)
        b = ttnn.reshape(b, (gh * gw, 640, ch))
        b = ttnn.slice(b, (0, 0, 0), (gh * gw, bh * bw, ch))
        b = ttnn.reshape(b, (gh, gw, bh, bw * ch))                               # block-major [16, 10, 25, 25 C]
        b = ttnn.permute(b, (0, 2, 1, 3))                                         # [16, 25, 10, 25 C]
        b = ttnn.reshape(b, (1, 1, gh * bh * gw * bw, ch))
        return FeatureMap(ttnn.to_layout(b, ttnn.TILE_LAYOUT), 1, gh * bh, gw * bw, ch)
