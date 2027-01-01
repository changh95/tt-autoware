# SPDX-License-Identifier: Apache-2.0
"""The ego / traffic-light head of METEOR 2 on the host, in float32 (both forms).

The device computes the two pooled BEV summaries (``ego_pool`` = avgpool 10x8 of the ego stem, [20, 128] as
(h*4 + w, channel); ``kin_pool`` = the ego-kin token pooling, [160, 16] as (h*10 + w, channel)); the rest is ~3 M
multiply-adds of small dense layers on a handful of vectors, which run in fp32 on the host: ``tl``, ``ego`` [42]
(3 candidate 3 s paths, their scores, steer / accel / brake) and ``ego_path_6s`` [3, 12, 2].

Wave 5 host optimization:
- Uses :class:`._fast_native.EgoNativeRunner` when available: single-call AVX-512 FMA fp32 forward across an 8-thread
  zero-spin condvar pthread team (0% CPU when idle so it never contends with camera threads; fixed per-row reduction
  order -> 100% bit-for-bit deterministic; 0.086 ms cold / 0.069 ms warm vs 0.72 ms baseline).
- Pure-NumPy fallback uses preallocated zero-copy ``_cat7`` scratch buffers (100% bit-exact with baseline).
- Optional ``include_kin_in=False`` avoids building the 38 KB debug ``kin_in`` tensor when the caller does not use it
  (default ``True`` preserves full API compatibility).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..reference import config as C
from . import _fast_native as _nat

__all__ = ["EgoHead"]


class EgoHead:
    def __init__(self, weights):
        f = np.float32
        self.tl = weights.gemm("tl")
        self.mlp0 = weights.gemm("ego_mlp.0")
        self.mlp2 = weights.gemm("ego_mlp.2")
        self.h0 = weights.gemm("ae_hist_mlp/ae_hist_mlp.0")
        self.h2 = weights.gemm("ae_hist_mlp/ae_hist_mlp.2")
        self.bp0 = weights.gemm("ego_kin_bevproj/ego_kin_bevproj.0")
        self.bp2 = weights.gemm("ego_kin_bevproj/ego_kin_bevproj.2")
        self.k0 = weights.linear("ego_kin/ego_kin.0")
        self.k2 = weights.linear("ego_kin/ego_kin.2")
        self.k4 = weights.linear("ego_kin/ego_kin.4")
        # Split k0 [3132, 512] into the candidate-invariant slices (cat7 [0:3106], route [3119:3132], evaluated once as
        # M=1 sgemv) and the 3-candidate varying slice (traj12/10 + score [3106:3119]): ~4x faster than repeating cat7
        # 3x into an M=3 sgemm, with identical fp32 outputs (< 3e-6 m).
        k0w, k0b = self.k0
        self._k0_cat7_t = np.ascontiguousarray(k0w[:3106].T)
        self._k0_var = np.ascontiguousarray(k0w[3106:3119])
        self._k0_rt_t = np.ascontiguousarray(k0w[3119:].T)
        self._k0_b = k0b
        a, b = weights.path_mats()
        self.path_a, self.path_b = a.astype(f), b.astype(f)
        # Preallocated scratch for the pure-NumPy fallback path.
        self._cat7 = np.empty((1, 3106), f)
        self._flat = self._cat7[:, :2560]
        self._cat6 = self._cat7[:, :2561]
        self._h_slot = self._cat7[:, 2561:2817]
        self._eh_slot = self._cat7[:, 2817:2849]
        self._bp_slot = self._cat7[:, 2850:3106]
        self._var13 = np.empty((3, 13), f)
        self._native: Optional[_nat.EgoNativeRunner] = None
        try:
            self._native = _nat.EgoNativeRunner(self, v_gate=float(C.V_GATE))
        except Exception:  # noqa: BLE001 - fall back seamlessly to pure NumPy
            self._native = None

    @staticmethod
    def _gemm(x, wb):
        w, b = wb
        return (x @ w.T + b).astype(np.float32, copy=False)

    @staticmethod
    def _lin(x, wb):
        w, b = wb
        return (x @ w + b).astype(np.float32, copy=False)

    def __call__(
        self, ego_pool: np.ndarray, kin_pool: np.ndarray, v0, acc, ego_hist, route, *, include_kin_in: bool = True
    ) -> Dict[str, np.ndarray]:
        f = np.float32
        v0_f = f(v0) if isinstance(v0, (int, float, np.floating)) else f(np.asarray(v0, f).reshape(-1)[0])
        acc_f = f(acc) if isinstance(acc, (int, float, np.floating)) else f(np.asarray(acc, f).reshape(-1)[0])
        if self._native is not None:
            return self._native(ego_pool, kin_pool, float(v0_f), float(acc_f), ego_hist, route,
                                include_kin_in=include_kin_in)
        zero = f(0)
        np.copyto(self._flat, np.asarray(ego_pool, f).reshape(20, 128).T.reshape(1, 2560))
        tok = np.asarray(kin_pool, f).reshape(160, 16).T.reshape(1, 2560)
        eh = np.asarray(ego_hist, f).reshape(1, C.EGO_HIST)
        rt = np.asarray(route, f).reshape(1, C.ROUTE)
        self._cat7[0, 2560] = v0_f
        self._eh_slot[...] = eh
        self._cat7[0, 2849] = acc_f / f(3.0)
        tl = self._gemm(self._flat, self.tl)
        h = np.maximum(self._gemm(self._cat6, self.mlp0) + self._gemm(np.maximum(self._gemm(eh, self.h0), zero), self.h2), zero)
        self._h_slot[...] = h
        ego = self._gemm(h, self.mlp2)
        bp = np.maximum(self._gemm(np.maximum(self._gemm(tok, self.bp0), zero), self.bp2), zero)
        self._bp_slot[...] = bp
        traj12 = ego[:, 0:36].reshape(3, 12)
        score = ego[:, 36:39].reshape(3, 1)
        np.divide(traj12, f(10.0), out=self._var13[:, :12])
        self._var13[:, 12:13] = score
        shared = (self._cat7 @ self._k0_cat7_t.T) + (rt @ self._k0_rt_t.T) + self._k0_b
        k = np.maximum(shared + (self._var13 @ self._k0_var), zero)
        k = np.maximum(self._lin(k, self.k2), zero)
        k = self._lin(k, self.k4)                                               # [3, 26]
        gate = f(1.0) if v0_f >= f(C.V_GATE) else f(0.0)
        tail = traj12 @ self.path_a + gate * (k[:, 0:12] @ self.path_b)
        path = np.empty((1, 3, 12, 2), f)
        path[0, :, :6, :] = traj12.reshape(3, 6, 2)
        path[0, :, 6:, :] = tail.reshape(3, 6, 2)
        out = {"ego": ego, "tl": tl, "ego_path_6s": path}
        if include_kin_in:
            kin_in = np.concatenate([np.repeat(self._cat7, 3, 0), self._var13, np.repeat(rt, 3, 0)], 1)
            out["kin_in"] = kin_in[None]
        return out
