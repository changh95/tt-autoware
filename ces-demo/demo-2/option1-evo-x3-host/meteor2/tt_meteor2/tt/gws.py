# SPDX-License-Identifier: Apache-2.0
"""``gather_wsum``: ``out[c] = sum_t w[t, c] * table[idx[t, c]]`` for every cell c as ONE kernel
(``kernels/gws_*.cpp``): the Gather form's lift (12 bilinear taps over the polar rows) and paint (the cameras' slots
over the stride-4 image features) without the zero-row pad of the table, the gathered ``[T * cells, D]`` copy, the
weight multiply over a channel-repeated weight table and the tap sum (one read of each tap row, the products
bf16 x bf16 exact in fp32, summed in fp32, one bf16 rounding).

- ``table``: bf16 ROW_MAJOR ``[1, 1, R, D]`` (D = 32 or 64), in DRAM;
- ``idx``: uint32 ROW_MAJOR ``[T * NB, 32]``: page ``t * NB + b`` the table rows of block b's 32 cells for tap t
  (an index >= R: no tap, a zero row);
- ``w``: bf16 ROW_MAJOR ``[T * NB, 32]``, the same pages.

Output bf16 TILE ``[1, 1, NB * 32, D]``. :func:`gws_tables` builds ``idx`` / ``w`` on the host from ``[T, cells]``
arrays.
"""
from __future__ import annotations

import os
from typing import Any, Tuple

import numpy as np

__all__ = ["gather_wsum", "gws_tables", "gather_wsum_numpy"]

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TB16 = 2048


def gws_tables(index: np.ndarray, weight: np.ndarray, sentinel: int) -> Tuple[np.ndarray, np.ndarray]:
    """``index`` / ``weight`` ``[T, cells]`` (cells a multiple of 32) -> the kernel's ``idx`` uint32 / ``w`` float32
    ``[T * NB, 32]`` pages (``w`` is uploaded as bf16); taps with ``index == sentinel`` keep it (>= R: zero rows)."""
    t, cells = index.shape
    if cells % 32:
        raise ValueError(f"gws_tables: {cells} cells is not a multiple of 32")
    idx = np.ascontiguousarray(np.asarray(index, np.uint32).reshape(t * (cells // 32), 32))
    w = np.ascontiguousarray(np.asarray(weight, np.float32).reshape(t * (cells // 32), 32))
    return idx, w


def gather_wsum_numpy(table: np.ndarray, index: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Host oracle: ``table`` ``[R, D]``, ``index`` / ``weight`` ``[T, cells]`` -> ``[cells, D]`` float32 (the weights
    rounded to bf16 as uploaded, products and sums in float64)."""
    import torch

    tab = np.asarray(table, np.float64)
    w = torch.from_numpy(np.asarray(weight, np.float32)).to(torch.bfloat16).float().numpy().astype(np.float64)
    r = tab.shape[0]
    out = np.zeros((index.shape[1], tab.shape[1]), np.float64)
    for t in range(index.shape[0]):
        ok = index[t] < r
        out[ok] += w[t, ok, None] * tab[index[t, ok].astype(np.int64)]
    return out.astype(np.float32)


def gather_wsum(table: Any, idx: Any, w: Any, *, taps: int, memory_config: Any = None) -> Any:
    """See the module docstring."""
    import ttnn

    r, d = int(table.shape[-2]), int(table.shape[-1])
    pages = int(idx.shape[-2])
    if d not in (32, 64) or table.layout != ttnn.ROW_MAJOR_LAYOUT or table.dtype != ttnn.bfloat16:
        raise ValueError(f"gather_wsum: table bf16 ROW_MAJOR [R, 32 | 64], got {tuple(table.shape)} {table.dtype}")
    if taps < 1 or taps > 255:
        raise ValueError(f"gather_wsum: taps must be in [1, 255], got {taps}")
    if pages % taps or int(idx.shape[-1]) != 32 or idx.dtype != ttnn.uint32 or tuple(w.shape) != tuple(idx.shape) \
            or w.dtype != ttnn.bfloat16:
        raise ValueError(f"gather_wsum: idx uint32 / w bf16 [T * NB, 32], got {tuple(idx.shape)} {idx.dtype} / "
                         f"{tuple(w.shape)} {w.dtype}")
    nb = pages // taps
    tw = d // 32
    dev = table.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nb * 32, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    nc = gx * gy
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})

    def cb(i, n, dtype, size):
        return ttnn.CBDescriptor(total_size=n * size, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)])

    def _l1_bytes(bh: int) -> int:
        b_ = 2 * bh
        sp_ = ((bh * taps * 192 + 63) // 64) * 64
        return (
            2 * (bh * taps * tw) * TB16
            + 2 * (2 * bh * taps) * TB16
            + 2 * 2 * 64
            + 2 * 2 * sp_
            + (b_ * taps * tw) * TB16
            + (2 * b_ * tw) * TB16
        )

    # Dual-NOC even/odd block split in batches of B = 2 * b_half (<= 330 KiB CBs -> >140 KiB spare with polar in L1)
    b_half = next((bh for bh in (4, 2, 1) if _l1_bytes(bh) <= 330 * 1024), 1)
    b = 2 * b_half
    cap_rm = b_half * taps
    s_page = ((cap_rm * 192 + 63) // 64) * 64
    grp = min(cap_rm, 4 if tw == 2 else 6)

    CB_RM0, CB_RM1, CB_D0, CB_D1, CB_M0, CB_M1, CB_S0, CB_S1, CB_X, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 16
    cbs = [cb(CB_RM0, cap_rm * tw, ttnn.bfloat16, TB16),
           cb(CB_RM1, cap_rm * tw, ttnn.bfloat16, TB16),
           cb(CB_D0, 2 * cap_rm, ttnn.bfloat16, TB16),
           cb(CB_D1, 2 * cap_rm, ttnn.bfloat16, TB16),
           cb(CB_M0, 2, ttnn.uint32, 64),
           cb(CB_M1, 2, ttnn.uint32, 64),
           cb(CB_S0, 2, ttnn.uint32, s_page),
           cb(CB_S1, 2, ttnn.uint32, s_page),
           cb(CB_X, b * taps * tw, ttnn.bfloat16, TB16),
           cb(CB_OUT, 2 * b * tw, ttnn.bfloat16, TB16)]

    def acc(t):
        return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    rd_ct = ([nb, taps, r, d, nc, gx, b_half, grp, CB_RM0, CB_D0, CB_M0, CB_S0, s_page]
             + acc(table) + acc(idx) + acc(w))
    wr_ct = ([nb, taps, r, d, nc, gx, b_half, grp, CB_RM1, CB_D1, CB_M1, CB_S1, s_page, CB_OUT]
             + acc(table) + acc(idx) + acc(w) + acc(out))
    cp_ct = [nb, taps, tw, nc, gx, b_half, CB_RM0, CB_RM1, CB_D0, CB_D1, CB_M0, CB_M1, CB_X, CB_OUT]
    fid = "LoFi" if "BLACKHOLE" in str(dev.arch()).upper() else "HiFi4"
    ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=True,
                                        math_approx_mode=False)
    SRC = ttnn.KernelDescriptor.SourceType.FILE_PATH

    def kd(name, ct, common, config):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, name), source_type=SRC, core_ranges=crs,
                                     compile_time_args=ct, defines=[], runtime_args=ttnn.RuntimeArgs(),
                                     common_runtime_args=common, config=config)

    ks = [kd("gws_reader.cpp", rd_ct, [table.buffer_address(), idx.buffer_address(), w.buffer_address()],
             ttnn.ReaderConfigDescriptor()),
          kd("gws_writer.cpp", wr_ct,
             [table.buffer_address(), idx.buffer_address(), w.buffer_address(), out.buffer_address()],
             ttnn.WriterConfigDescriptor()),
          kd("gws_compute.cpp", cp_ct, [], ccfg)]
    ttnn.generic_op([table, idx, w, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out
