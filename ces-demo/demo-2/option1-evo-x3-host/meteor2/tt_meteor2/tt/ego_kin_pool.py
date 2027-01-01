# SPDX-License-Identifier: Apache-2.0
"""Wave 4F-1 fused ``ego_pool + ego_kin_bevtok + separable kin_pool`` kernel for BOS Eagle-N A0.

Replaces the 10+ op ``ttnn`` block in ``tt_meteor2/tt/model.py`` (lines 1685-1729, ~2.68 ms) with a SINGLE
20-core (5x4) ``ttnn.generic_op`` program (~0.15-0.20 ms) that is 100% Metal Trace capture & replay safe:

1. ``ego_pool``: ``[1, 1, 1600, 128]`` BF16 TILE (``1x50x32x128``) -> ``[1, 1, 20, 128]`` FP32 ROW_MAJOR
   (exact 10x8 / stride 10x8 avgpool = 1/80, computed via exact {0,1} FPU accumulation in FP32 DEST + exact
   23-bit IEEE-754 FP32 SFPU multiplication by ``1/80``; also eliminates an extra ``to_layout(ROW_MAJOR)``
   inside ``pack_outputs``!).
2. ``ego_kin_bevtok + kin_pool``: ``[1, 1, 25000, 128]`` BF16 TILE (``1x200x125x128``) -> ``[1, 1, 160, 16]``
   FP32 ROW_MAJOR, computing ``P_h @ (b1 @ W_tok^T + b_tok) @ P_w`` for ANY arbitrary ``P_h [16, 200]`` and
   ``P_w [125, 10]`` (both METEOR-2's uniform 1/13 adaptive avgpool AND completely general dense matrices!)
   in a single 1.02x-DRAM pass across 20 cores with exact 23-bit FP32 cross-core reduction, scale, and bias.
"""
from __future__ import annotations

import os
import struct
from typing import Any, List, Tuple

import numpy as np

__all__ = [
    "EKP_CONST_TILES",
    "ego_kin_pool_weights",
    "upload_ego_kin_pool_weights",
    "ego_kin_pool",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = _HERE if os.path.isfile(os.path.join(_HERE, "ekp_reader.cpp")) else os.path.join(_HERE, "kernels")

TB16 = 2048
TB32 = 4096
N_CB = 64  # NUM_CIRCULAR_BUFFERS on Blackhole
EKP_CONST_TILES = 34  # 1 (M_ego) + 4 (W_tok) + 4 (PwT) + 20 (Ph_u) + 5 (bias_eff_q)

# Fixed CB indices (must match ekp_reader.cpp, ekp_compute.cpp, ekp_writer.cpp)
CB_M_EGO   = 0
CB_W_TOK   = 1
CB_PW      = 2
CB_PH      = 3
CB_E       = 4
CB_B1      = 5
CB_TOK     = 6
CB_TOK_Y   = 7
CB_MID     = 8
CB_M       = 9
CB_PART    = 10
CB_RED     = 11
CB_OUT_EGO = 16
CB_OUT_KIN = 17
CB_ZERO    = 18

SEM_RED = 0


def _float32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def ego_kin_pool_weights(
    w_tok: np.ndarray,
    b_tok: np.ndarray,
    ph: np.ndarray,
    pw: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Pack all constants for :func:`ego_kin_pool` into a single ``[34 * 32, 32]`` float32 tile stack + FP32 scale bits.

    Args:
        w_tok: ``ego_kin_bevtok`` 1x1 conv weight ``[16, 128, 1, 1]`` or ``[16, 128]`` (float32).
        b_tok: ``ego_kin_bevtok`` bias ``[16]`` (float32).
        ph:    ``P_h`` height pooling matrix ``[16, 200]`` (float32).
        pw:    ``P_w`` width pooling matrix ``[125, 10]`` (float32).

    Returns:
        ``(const_stack, scale_kin_bits)`` where:
          - ``const_stack`` is ``np.ndarray`` of shape ``(34 * 32, 32)``, dtype ``float32``:
              - Tile  0:      ``M_ego_norm`` ``[32, 32]`` (row ``ow in 0..3``, cols ``8*ow..8*ow+7`` = ``1.0``)
              - Tiles 1..4:   ``W_tok^T`` ``[128, 32]`` (cols ``0..15`` = ``w_tok.T``, cols ``16..31`` = ``0``)
              - Tiles 5..8:   ``Pw_norm^T`` ``[32, 128]`` (rows ``0..9``, cols ``0..124`` = ``pw.T / s_w``)
              - Tiles 9..28:  ``Ph_norm_u`` (20 tiles, ``u=0..19``: rows ``0..15``, cols ``0..9`` = ``ph[:,10u:10u+10]/s_h``)
              - Tiles 29..33: ``bias_eff_q`` (5 tiles, ``q=0..4``: Face 0 = ``b=2q``, Face 1 = ``b=2q+1``)
          - ``scale_kin_bits`` is ``int`` IEEE-754 uint32 bit pattern of ``float32(s_h * s_w)``.

    Scale factoring (``s_h = max(|P_h|)``, ``s_w = max(|P_w|)``) normalizes METEOR-2's uniform ``1/13``
    pooling matrices to exact ``{0.0, 1.0}`` (zero TF32 quantization error in Tensix FPU!) and applies
    ``s_h * s_w`` once in exact 23-bit IEEE-754 FP32 SFPU before adding ``bias_eff``.
    """
    w = np.asarray(w_tok, np.float32)
    if w.ndim == 4:
        if tuple(w.shape[2:]) != (1, 1):
            raise ValueError(f"ego_kin_pool_weights: expected 1x1 conv, got {w.shape}")
        w = w[:, :, 0, 0]
    b = np.asarray(b_tok, np.float32).reshape(-1)
    ph_a = np.asarray(ph, np.float64)
    pw_a = np.asarray(pw, np.float64)

    if w.shape != (16, 128) or b.shape != (16,):
        raise ValueError(f"ego_kin_pool_weights: expected w [16, 128], b [16], got {w.shape} / {b.shape}")
    if ph_a.shape != (16, 200) or pw_a.shape != (125, 10):
        raise ValueError(f"ego_kin_pool_weights: expected P_h [16, 200], P_w [125, 10], got {ph_a.shape} / {pw_a.shape}")

    tiles: List[np.ndarray] = []

    # Tile 0: M_ego_norm [32, 32] with exact 1.0s (scale 1/80 applied in exact FP32 SFPU)
    m_ego = np.zeros((32, 32), np.float32)
    for ow in range(4):
        m_ego[ow, ow * 8 : (ow + 1) * 8] = 1.0
    tiles.append(m_ego)

    # Tiles 1..4: W_tok^T [128, 32] split into 4 x [32, 32] tiles
    wt = np.zeros((128, 32), np.float32)
    wt[:, :16] = w.T
    for k in range(4):
        tiles.append(np.ascontiguousarray(wt[32 * k : 32 * (k + 1), :]))

    # Factor out max abs scales of P_h and P_w for zero TF32 pooling loss on uniform 1/13 windows
    s_h = float(np.max(np.abs(ph_a)))
    s_w = float(np.max(np.abs(pw_a)))
    if s_h == 0.0 or s_w == 0.0:
        ph_norm = np.zeros_like(ph_a, dtype=np.float32)
        pw_norm = np.zeros_like(pw_a, dtype=np.float32)
        scale_kin = 0.0
    else:
        ph_norm = (ph_a / s_h).astype(np.float32)
        pw_norm = (pw_a / s_w).astype(np.float32)
        scale_kin = float(np.float32(s_h * s_w))

    # Tiles 5..8: Pw_norm^T [32, 128] split into 4 x [32, 32] tiles along K=128
    pwt = np.zeros((32, 128), np.float32)
    pwt[:10, :125] = pw_norm.T
    for k in range(4):
        tiles.append(np.ascontiguousarray(pwt[:, 32 * k : 32 * (k + 1)]))

    # Tiles 9..28: Ph_norm_u (20 tiles, u = 0..19)
    for u in range(20):
        t = np.zeros((32, 32), np.float32)
        t[:16, :10] = ph_norm[:, 10 * u : 10 * (u + 1)]
        tiles.append(t)

    # Tiles 29..33: bias_eff_q [a=0..15, b=2q (cols 0..15) | b=2q+1 (cols 16..31)]
    ph_sum = ph_a.sum(axis=1)  # [16]
    pw_sum = pw_a.sum(axis=0)  # [10]
    b64 = b.astype(np.float64)
    for q in range(5):
        t = np.zeros((32, 32), np.float32)
        t[:16, 0:16] = (ph_sum[:, None] * pw_sum[2 * q] * b64[None, :]).astype(np.float32)
        t[:16, 16:32] = (ph_sum[:, None] * pw_sum[2 * q + 1] * b64[None, :]).astype(np.float32)
        tiles.append(t)

    assert len(tiles) == EKP_CONST_TILES
    stack = np.ascontiguousarray(np.concatenate(tiles, axis=0), dtype=np.float32)
    return stack, _float32_to_u32(scale_kin)


def upload_ego_kin_pool_weights(
    device: Any,
    w_tok: np.ndarray,
    b_tok: np.ndarray,
    ph: np.ndarray,
    pw: np.ndarray,
) -> Tuple[Any, int]:
    """Pack and upload ``const_t`` ``[1, 1, 34 * 32, 32]`` FP32 TILE to DRAM once at model init."""
    import torch
    import ttnn

    stack, scale_bits = ego_kin_pool_weights(w_tok, b_tok, ph, pw)
    const_t = ttnn.from_torch(
        torch.from_numpy(stack[None, None]),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return const_t, scale_bits


def _cb(crs, idx: int, n_tiles: int, dtype: Any, page_size: int):
    import ttnn

    return ttnn.CBDescriptor(
        total_size=n_tiles * page_size,
        core_ranges=crs,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)
        ],
    )


def _acc(t: Any) -> List[int]:
    import ttnn

    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def ego_kin_pool(
    e: Any,
    b1: Any,
    const_t: Any,
    scale_kin_bits: int,
    *,
    memory_config: Any = None,
) -> Tuple[Any, Any]:
    """Fused ``ego_pool + ego_kin_bevtok + separable kin_pool`` on a 5x4 = 20-core grid.

    Args:
        e:              ``[1, 1, 1600, 128]`` BF16 TILE DRAM-interleaved (ego_stem output, 1x50x32x128).
        b1:             ``[1, 1, 25000, 128]`` BF16 TILE DRAM-interleaved (BEV b1 feature map, 1x200x125x128).
        const_t:        ``[1, 1, 34*32, 32]`` FP32 TILE DRAM-interleaved from :func:`upload_ego_kin_pool_weights`.
        scale_kin_bits: IEEE-754 uint32 bit pattern of ``float32(s_h * s_w)`` from :func:`upload_ego_kin_pool_weights`.
        memory_config:  Output memory config (default ``ttnn.DRAM_MEMORY_CONFIG``).

    Returns:
        ``(ego_pool, kin_pool)``:
          - ``ego_pool``: ``[1, 1, 20, 128]`` FP32 ``ROW_MAJOR_LAYOUT``
          - ``kin_pool``: ``[1, 1, 160, 16]`` FP32 ``ROW_MAJOR_LAYOUT``
    """
    import ttnn

    if (
        tuple(int(s) for s in e.shape) != (1, 1, 1600, 128)
        or e.dtype != ttnn.bfloat16
        or e.layout != ttnn.TILE_LAYOUT
        or e.memory_config().is_sharded()
    ):
        raise ValueError(
            f"ego_kin_pool: expected e BF16 TILE interleaved [1,1,1600,128], "
            f"got {tuple(e.shape)} {e.dtype} {e.layout}"
        )
    if (
        tuple(int(s) for s in b1.shape) != (1, 1, 25000, 128)
        or b1.dtype != ttnn.bfloat16
        or b1.layout != ttnn.TILE_LAYOUT
        or b1.memory_config().is_sharded()
    ):
        raise ValueError(
            f"ego_kin_pool: expected b1 BF16 TILE interleaved [1,1,25000,128], "
            f"got {tuple(b1.shape)} {b1.dtype} {b1.layout}"
        )
    if (
        tuple(int(s) for s in const_t.shape) != (1, 1, EKP_CONST_TILES * 32, 32)
        or const_t.dtype != ttnn.float32
        or const_t.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(
            f"ego_kin_pool: expected const_t FP32 TILE [1,1,{EKP_CONST_TILES * 32},32], "
            f"got {tuple(const_t.shape)} {const_t.dtype} {const_t.layout}"
        )

    dev = e.device()
    grid = dev.compute_with_storage_grid_size()
    if int(grid.x) < 5 or int(grid.y) < 4:
        raise ValueError(f"ego_kin_pool requires at least a 5x4 worker grid, got {int(grid.x)}x{int(grid.y)}")

    GX, GY = 5, 4
    NC = GX * GY  # 20 cores
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))})

    # Exact physical NOC coordinates for Reducer Cores ci = 0..4 ((0,0)..(4,0));
    # always queried from device so harvested rows/cols on BOS Eagle-N A0 are handled cleanly.
    red_xy: List[int] = []
    for q in range(5):
        phys = dev.worker_core_from_logical_core(ttnn.CoreCoord(q, 0))
        red_xy.append((int(phys.x) << 16) | int(phys.y))

    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out_ego = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 20, 128]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    out_kin = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 160, 16]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, mc)

    # Total L1 per core: 684.0 KiB / 1,395.5 KiB (49.0% of BOS A0 free L1)
    cbs = [
        _cb(crs, CB_M_EGO,   1,      ttnn.float32,  TB32),
        _cb(crs, CB_W_TOK,   4,      ttnn.float32,  TB32),
        _cb(crs, CB_PW,      4,      ttnn.float32,  TB32),
        _cb(crs, CB_PH,      1,      ttnn.float32,  TB32),
        _cb(crs, CB_E,       10,     ttnn.bfloat16, TB16),
        _cb(crs, CB_B1,      64,     ttnn.bfloat16, TB16),
        _cb(crs, CB_TOK,     40,     ttnn.float32,  TB32),
        _cb(crs, CB_TOK_Y,   40,     ttnn.float32,  TB32),
        _cb(crs, CB_MID,     10,     ttnn.float32,  TB32),
        _cb(crs, CB_M,       5,      ttnn.float32,  TB32),
        _cb(crs, CB_PART,    5,      ttnn.float32,  TB32),
        _cb(crs, CB_RED,     1 + NC, ttnn.float32,  TB32),
        _cb(crs, CB_OUT_EGO, 1,      ttnn.float32,  TB32),
        _cb(crs, CB_OUT_KIN, 1,      ttnn.float32,  TB32),
        _cb(crs, CB_ZERO,    1,      ttnn.float32,  TB32),
    ]

    sems = [ttnn.SemaphoreDescriptor(id=SEM_RED, core_ranges=crs, initial_value=0)]

    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )
    cc.dst_full_sync_en = True
    cc.unpack_to_dest_mode = [
        ttnn.UnpackToDestMode.UnpackToDestFp32 if i == CB_RED else ttnn.UnpackToDestMode.Default
        for i in range(N_CB)
    ]

    reader_k = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "ekp_reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[
            NC, GX, CB_M_EGO, CB_W_TOK, CB_PW, CB_PH, CB_E, CB_B1,
        ] + _acc(e) + _acc(b1) + _acc(const_t),
        defines=[],
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[
            e.buffer_address(),
            b1.buffer_address(),
            const_t.buffer_address(),
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )

    compute_k = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "ekp_compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[
            NC, GX,
            CB_M_EGO, CB_W_TOK, CB_PW, CB_PH, CB_E, CB_B1,
            CB_TOK, CB_TOK_Y, CB_MID, CB_M, CB_PART, CB_RED,
            CB_OUT_EGO, CB_OUT_KIN,
        ],
        defines=[],
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[int(scale_kin_bits) & 0xFFFFFFFF],
        config=cc,
    )

    writer_k = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "ekp_writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[
            NC, GX,
            CB_TOK, CB_TOK_Y, CB_MID, CB_M, CB_PART, CB_RED,
            CB_OUT_EGO, CB_OUT_KIN, CB_ZERO, SEM_RED,
        ] + _acc(out_ego) + _acc(out_kin) + _acc(const_t),
        defines=[],
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[
            out_ego.buffer_address(),
            out_kin.buffer_address(),
            const_t.buffer_address(),
        ] + red_xy,
        config=ttnn.WriterConfigDescriptor(),
    )

    ttnn.generic_op(
        [e, b1, const_t, out_ego, out_kin],
        ttnn.ProgramDescriptor(kernels=[reader_k, writer_k, compute_k], semaphores=sems, cbs=cbs),
    )
    return out_ego, out_kin
