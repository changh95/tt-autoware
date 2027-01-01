# SPDX-License-Identifier: Apache-2.0
"""True persistent multi-layer megakernel (``mega_conv v4``) for BOS Eagle-N A0.

A single compiled ``ttnn.generic_op`` program runs an arbitrary sequence of up to 32
Conv2d (+ bias + optional residual + optional ReLU) layers persistently across all
20 worker cores (5x4 grid), synchronized between dependent layers via a race-free
on-chip NOC hardware-multicast grid barrier (clean end-of-program semaphore reset
for Metal Trace replay safety).

Key upgrades in v4 over v3:
- **Partial 32B-aligned boundary DRAM reads** (``read_row_range``): reads ONLY the
  required rows of boundary tiles ``t_lo`` and ``t_hi`` (matching DRAM/L1 mod-64
  offsets), eliminating ~525-580 MB of wasted DRAM traffic across METEOR-2.
- **Decoupled L1-to-L1 NOC loopback writes + true DRAM/compute overlap**:
  NCRISC shifts & copies via dual write command buffers (``write_cmd_buf`` /
  ``write_reg_cmd_buf``) and branchless ``seq_cp32``, pushing ``cur`` to TRISC
  immediately while ``nxt``'s DRAM prefetch remains in flight.
- **Row-aligned internal scratch buffers** (``MEGA_FLAG_*_ALIGNED``):
  internal scratch tensors use row-stride ``CT * 32`` with exact partial tail
  writes, collapsing interior writes to single 2048 B NOC packets and eliminating
  odd-width staging stalls on internal buffers.
- **Batched 2-slot odd-width external writer** (``WR_ST_TILES = 6``) + coalesced
  2048 B / 1024 B aligned external writes.
- **Zero-cycle hardware packer ReLU** (``pack_relu_config(ReluType::ZERO_RELU)``):
  eliminates all SFPU ``relu_tile`` passes and ``relu_tile_init`` overhead.
- **Zero-thrash ``ensure_mm`` + full 8/8 DEST batched ``FPU_S2`` decimation**:
  eliminates all per-row matmul MOP reinits inside ``FPU_S2`` and batches E+O+R /
  E+O + paired R0+R1 across up to 8 DEST tiles.
- **Packed ``MEGA_CB_RES`` + 1x1 identity residual + ``RT <= 8`` + ``W_ALL`` with res**:
  4x fewer residual MVMULs for ``CT_B >= RT``, 1-tile/3-tile ``MEGA_CB_EYE``,
  full 8/8 DEST ``RT=8, CT_B=1`` on single-channel-tile layers (``bev.mega_seg``),
  and ``W_ALL`` even on residual layers.
- **Optional ``weight_dtype="bfloat8_b"`` + 2x double-buffered ``MEGA_CB_W``**:
  hides cooperative 2D ring weight allgathers behind compute & ``L1_ACC`` drain,
  and unlocks ``W_ALL`` on 256-ch layers (``img.mega_bb3``) and 2x ``W_SLOT`` on
  512-ch layers (``img.mega_bb4``).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

__all__ = [
    "MEGA_MAX_LAYERS",
    "MEGA_MAX_BUFS",
    "MEGA_TB",
    "MEGA_TB_BFP8",
    "MEGA_TB_FP32",
    "MEGA_FLAG_HAS_RES",
    "MEGA_FLAG_RELU",
    "MEGA_FLAG_BARRIER",
    "MEGA_FLAG_SHIFT_RING",
    "MEGA_FLAG_FPU_S2",
    "MEGA_FLAG_W_ALL",
    "MEGA_FLAG_L1_ACC",
    "MEGA_FLAG_COOP_W",
    "MEGA_FLAG_X_ALIGNED",
    "MEGA_FLAG_R_ALIGNED",
    "MEGA_FLAG_Y_ALIGNED",
    "MegaLayerSpec",
    "MegaStage",
    "choose_mega_blocking",
    "pack_mega_weights",
    "allocate_tile_buf",
    "mega_conv_single",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = _HERE if os.path.isfile(os.path.join(_HERE, "mega_reader.cpp")) else os.path.join(_HERE, "kernels")

MEGA_TB = 2048
MEGA_TB_BFP8 = 1088
MEGA_TB_FP32 = 4096
MEGA_DESC_WORDS = 32
MEGA_MAX_LAYERS = 32
MEGA_MAX_BUFS = 16
MEGA_MAX_W_SLOT = 296
MEGA_MAX_W_SLOT_BFP8 = 584
MEGA_MAX_L1_TILES = 680  # hard limit on BOS A0 is 697.75 tiles (1,395.5 KiB)

MEGA_FLAG_HAS_RES = 1 << 0
MEGA_FLAG_RELU = 1 << 1
MEGA_FLAG_BARRIER = 1 << 2
MEGA_FLAG_SHIFT_RING = 1 << 3
MEGA_FLAG_FPU_S2 = 1 << 4
MEGA_FLAG_W_ALL = 1 << 5
MEGA_FLAG_L1_ACC = 1 << 6
MEGA_FLAG_COOP_W = 1 << 7
MEGA_FLAG_X_ALIGNED = 1 << 8
MEGA_FLAG_R_ALIGNED = 1 << 9
MEGA_FLAG_Y_ALIGNED = 1 << 10

# Compile-time stage mode mask (must match mega_common.h)
MEGA_MODE_SR = 1 << 0
MEGA_MODE_S2_K3 = 1 << 1
MEGA_MODE_S2_K1 = 1 << 2
MEGA_MODE_GEN_K3 = 1 << 3
MEGA_MODE_GEN_K1 = 1 << 4
MEGA_MODE_COOP_W = 1 << 5

# Fixed CB indices (must match mega_common.h)
MEGA_CB_DESC = 0
MEGA_CB_DESC_WR = 1
MEGA_CB_ONE = 2
MEGA_CB_EYE = 3
MEGA_CB_W = 4
MEGA_CB_X = 5
MEGA_CB_RES = 6
MEGA_CB_ST = 7
MEGA_CB_WR_ST = 8
MEGA_CB_SEL = 9
MEGA_CB_R0 = 10      # 10..15
MEGA_CB_OUT = 16
MEGA_CB_S2_0 = 17    # 17..19
MEGA_CB_ACC = 20

# Semaphore IDs (0..2 = BRISC/NCRISC layer barrier, 3..6 = NCRISC cooperative weight ring)
MEGA_SEM_ARRIVE = 0
MEGA_SEM_GO = 1
MEGA_SEM_LOCAL = 2
MEGA_SEM_W_ARR = 3
MEGA_SEM_W_GO = 4
MEGA_SEM_W_COL = 5
MEGA_SEM_W_ROW = 6


def _grid_info(dev):
    import ttnn

    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    nc = gx * gy
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    # Exact physical NOC coordinates for every logical worker core (critical on BOS A0 where y=3 -> phys y=4!)
    core_xy: List[int] = []
    row_spans: List[Tuple[int, int, int]] = []  # (x0, x1, py) per contiguous physical horizontal run
    for y in range(gy):
        xs: List[int] = []
        pys: List[int] = []
        for x in range(gx):
            phys = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            px, py = int(phys.x), int(phys.y)
            core_xy.append((px << 16) | py)
            xs.append(px)
            pys.append(py)
        # Split row into contiguous physical x-runs sharing the same py
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and pys[j + 1] == pys[i] and xs[j + 1] == xs[j] + 1:
                j += 1
            row_spans.append((xs[i], xs[j], pys[i]))
            i = j + 1

    # Merge contiguous vertical spans with identical (x0, x1) into minimal physical multicast rectangles
    rects: List[Tuple[int, int, int, int]] = []
    for x0, x1, py in row_spans:
        if rects and rects[-1][0] == x0 and rects[-1][2] == x1 and rects[-1][3] + 1 == py:
            rx0, ry0, rx1, _ = rects[-1]
            rects[-1] = (rx0, ry0, rx1, py)
        else:
            rects.append((x0, py, x1, py))
    assert 1 <= len(rects) <= 4, f"mega_conv: unexpected physical multicast rect count {len(rects)}: {rects}"
    rect_flat = [v for r in rects for v in r]
    return gx, gy, nc, crs, core_xy, rects, rect_flat


def _cb(crs, idx: int, n_tiles: int):
    import ttnn

    return ttnn.CBDescriptor(
        total_size=n_tiles * MEGA_TB,
        core_ranges=crs,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=MEGA_TB)
        ],
    )


def _cb_bfp8(crs, idx: int, n_tiles: int):
    import ttnn

    return ttnn.CBDescriptor(
        total_size=n_tiles * MEGA_TB_BFP8,
        core_ranges=crs,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat8_b, page_size=MEGA_TB_BFP8)
        ],
    )


def _cb_fp32(crs, idx: int, n_tiles: int):
    import ttnn

    return ttnn.CBDescriptor(
        total_size=n_tiles * MEGA_TB_FP32,
        core_ranges=crs,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=MEGA_TB_FP32)
        ],
    )


def _acc(t) -> List[int]:
    import ttnn

    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _compute_config(fidelity: str = "HiFi3", full_sync: bool = True, acc_cb: Optional[int] = None):
    import ttnn

    c = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ttnn.MathFidelity, fidelity),
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )
    if full_sync:
        c.dst_full_sync_en = True
    if acc_cb is not None:
        # Blackhole requires a 64-element unpack_to_dest_mode vector (tt_metal/jit_build/data_format.cpp:159)
        u2d = [ttnn.UnpackToDestMode.Default] * 64
        u2d[acc_cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        c.unpack_to_dest_mode = u2d
    return c


def _kernel(crs, name: str, ct: List[int], common: List[int], config):
    import ttnn

    return ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, name),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct,
        defines=[],
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=common,
        config=config,
    )


def _work_stats(n: int, h_out: int, w_out: int, rt: int, nc: int) -> Tuple[int, bool]:
    """Exact Python mirror of C++ ``MegaWorkIter`` returning ``(max_rows_per_core, all_cores_have_work)``."""
    ct_out = (w_out + 31) // 32
    g_cnt = (ct_out + rt - 1) // rt
    w_tot = n * ct_out * h_out
    batch_w = ct_out * h_out
    max_rows = 0
    all_work = True
    for ci in range(nc):
        w0 = (ci * w_tot) // nc
        w1 = ((ci + 1) * w_tot) // nc
        rows = 0
        if w0 < w1:
            cur_n = w0 // batch_w
            rem = w0 - cur_n * batch_w
            cur_g = rem // (rt * h_out)
            seg_lo = (cur_n * ct_out + cur_g * rt) * h_out
            while cur_n < n and seg_lo < w1:
                c0 = cur_g * rt
                rt_cur = rt if (c0 + rt <= ct_out) else (ct_out - c0)
                seg_w = rt_cur * h_out
                ya = 0 if (w0 <= seg_lo) else ((w0 - seg_lo + rt_cur - 1) // rt_cur)
                yb = min(h_out, (w1 - seg_lo + rt_cur - 1) // rt_cur)
                if ya < yb:
                    rows += yb - ya
                seg_lo += seg_w
                cur_g += 1
                if cur_g == g_cnt:
                    cur_g = 0
                    cur_n += 1
        if rows == 0:
            all_work = False
        if rows > max_rows:
            max_rows = rows
    return max_rows, all_work


def _exact_max_nt_x(
    w_in: int, w_out: int, k: int, s: int, d: int, rt: int, *, x_aligned: bool = False
) -> int:
    """Exact tight upper bound on stored tile rows fetched per input row across all groups and row alignments."""
    ct_out = (w_out + 31) // 32
    g_cnt = (ct_out + rt - 1) // rt
    step = 32 if x_aligned else math.gcd(w_in, 32)
    best = 1
    for g in range(g_cnt):
        x_out0 = 32 * g * rt
        rt_cur = min(rt, ct_out - g * rt)
        x_out1 = min(x_out0 + 32 * rt_cur, w_out) - 1
        if k == 3:
            if s == 1:
                px_lo = max(0, x_out0 - d)
                px_hi = min(w_in - 1, x_out1 + d)
            else:
                px_lo = max(0, 2 * x_out0 - 1)
                px_hi = min(w_in - 1, 2 * x_out1 + 1)
        else:
            px_lo = s * x_out0
            px_hi = min(w_in - 1, s * x_out1)
        for q_mod in range(0, 32, step):
            nt = ((q_mod + px_hi) >> 5) - ((q_mod + px_lo) >> 5) + 1
            if nt > best:
                best = nt
    return best


def _exact_max_nt_r(w_out: int, rt: int, *, r_aligned: bool = False) -> int:
    """Exact tight upper bound on stored tile rows fetched per residual row."""
    ct_out = (w_out + 31) // 32
    g_cnt = (ct_out + rt - 1) // rt
    step = 32 if r_aligned else math.gcd(w_out, 32)
    best = 1
    for g in range(g_cnt):
        x_out0 = 32 * g * rt
        rt_cur = min(rt, ct_out - g * rt)
        x_out1 = min(x_out0 + 32 * rt_cur, w_out) - 1
        for q_mod in range(0, 32, step):
            nt = ((q_mod + x_out1) >> 5) - ((q_mod + x_out0) >> 5) + 1
            if nt > best:
                best = nt
    return best


def _should_coop_w(
    nc: int,
    n: int,
    h_out: int,
    w_out: int,
    rt: int,
    k: int,
    ci: int,
    co: int,
    ct_b: int,
    ck: int,
    w_all: bool,
    l1_acc: bool,
    min_tiles: int = 32,
) -> bool:
    if nc <= 1:
        return False
    _, all_work = _work_stats(n, h_out, w_out, rt, nc)
    if not all_work:
        return False
    nb = co // ct_b
    wt_blk = (k * k * ci + 1) * ct_b
    if l1_acc:
        min_w = k * k * ck * ct_b
    elif w_all:
        min_w = nb * wt_blk
    else:
        min_w = wt_blk
    return min_w >= min_tiles


def _res_tiles_per_nb(rt: int, ct_b: int, kt: int) -> int:
    """Tiles per N-block in ``MEGA_CB_RES``: packed ``rt*ct_b`` when ``ct_b >= rt``, else strided."""
    if ct_b >= rt:
        return rt * ct_b
    return (rt - 1) * kt + ct_b


def _res_fits(rt: int, ct_b: int, kt: int, nb_in: int, max_res_slot: int) -> bool:
    if ct_b < rt and ct_b > kt:
        return False
    return nb_in * _res_tiles_per_nb(rt, ct_b, kt) <= max_res_slot


def _plan_layer(
    n: int,
    h_out: int,
    w_in: int,
    w_out: int,
    ci: int,
    co: int,
    k: int,
    s: int,
    d: int,
    has_res: bool,
    *,
    nc: int = 20,
    max_x_slot: int = 24,
    max_s2_slot: int = 24,
    max_r_slot: int = 24,
    max_w_slot: int = MEGA_MAX_W_SLOT,
    max_res_slot: Optional[int] = None,
    max_cache_cap: int = 160,
    max_acc_bf16: int = 160,
    x_aligned: bool = False,
    r_aligned: bool = False,
    override_blocking: Optional[Tuple[int, int, int]] = None,
) -> Tuple[int, int, int, str, bool, bool, int, bool]:
    """Select optimal ``(RT, CT_B, CK, mode, w_all, l1_acc, acc_tiles, coop_w)`` for one layer."""
    if k not in (1, 3):
        raise ValueError(f"mega_conv: K must be 1 or 3, got {k}")
    if s not in (1, 2):
        raise ValueError(f"mega_conv: S must be 1 or 2, got {s}")
    if d not in (1, 2, 4):
        raise ValueError(f"mega_conv: D must be 1, 2, or 4, got {d}")
    if not (1 <= ci <= 16 and 1 <= co <= 16):
        raise ValueError(f"mega_conv: CI/CO must be in 1..16, got CI={ci}, CO={co}")

    if max_res_slot is None:
        max_res_slot = max(24, max_r_slot - 16)

    ct_out = (w_out + 31) // 32
    max_dest = 0
    for cb_try in range(1, min(4, co) + 1):
        if co % cb_try == 0:
            max_dest = max(max_dest, min(8 // cb_try, ct_out) * cb_try)

    def finish(rt: int, ct_b: int, ck: int, mode: str, w_all: bool, l1_acc: bool, acc_tiles: int):
        coop_w = _should_coop_w(nc, n, h_out, w_out, rt, k, ci, co, ct_b, ck, w_all, l1_acc)
        return rt, ct_b, ck, mode, w_all, l1_acc, acc_tiles, coop_w

    if override_blocking is not None:
        rt, ct_b, ck = override_blocking
        if not (1 <= rt <= 8 and 1 <= ct_b <= 4 and rt * ct_b <= 8 and co % ct_b == 0 and ci % ck == 0):
            raise ValueError(f"mega_conv: invalid override_blocking {(rt, ct_b, ck)} for CI={ci}, CO={co}")
        nb = co // ct_b
        wt_blk = (k * k * ci + 1) * ct_b
        if k == 3 and s == 1 and d in (1, 2):
            kt_r = 3 * ci
            if ck == ci and kt_r * rt <= max_r_slot and wt_blk <= max_w_slot:
                w_all = (
                    (nb > 1)
                    and (nb * wt_blk <= max_w_slot)
                    and ((not has_res) or _res_fits(rt, ct_b, kt_r, nb, max_res_slot))
                )
                if (not has_res) or _res_fits(rt, ct_b, kt_r, nb if w_all else 1, max_res_slot):
                    return finish(rt, ct_b, ck, "shift_ring", w_all, False, 0)
            if ck < ci and ci % ck == 0 and max_acc_bf16 > 0:
                kt_ck = 3 * ck
                if kt_ck * rt <= max_r_slot and (9 * ck + 1) * ct_b <= max_w_slot:
                    if (not has_res) or _res_fits(rt, ct_b, kt_ck, 1, max_res_slot):
                        max_rows, _ = _work_stats(n, h_out, w_out, rt, nc)
                        acc_t = max_rows * rt * ct_b
                        if acc_t * 2 <= max_acc_bf16:
                            return finish(rt, ct_b, ck, "shift_ring", False, True, acc_t)
        if s == 2 and d == 1 and (not has_res):
            k_mul = 3 if k == 3 else 1
            x_need = (2 * rt + (1 if k == 3 else 0)) * ck
            w_all = (nb > 1) and (nb * wt_blk <= max_w_slot)
            if k_mul * rt * ci <= max_s2_slot and x_need <= max_x_slot and ck <= 4 and wt_blk <= max_w_slot:
                return finish(rt, ct_b, ck, "fpu_s2", w_all, False, 0)
            if ck < ci and ci % ck == 0 and max_acc_bf16 > 0:
                if (
                    k_mul * rt * ck <= max_s2_slot
                    and x_need <= max_x_slot
                    and ck <= 4
                    and (k * k * ck + 1) * ct_b <= max_w_slot
                ):
                    max_rows, _ = _work_stats(n, h_out, w_out, rt, nc)
                    acc_t = max_rows * rt * ct_b
                    if acc_t * 2 <= max_acc_bf16:
                        return finish(rt, ct_b, ck, "fpu_s2", False, True, acc_t)
        return finish(rt, ct_b, ck, "general", False, False, 0)

    # 1. Try SHIFT_RING (K=3, S=1, D in {1, 2}): direct first (with W_ALL even on res!), then K-chunked FP32 L1_ACC
    if k == 3 and s == 1 and d in (1, 2):
        best_sr = None
        best_sr_key = None
        kt_r = 3 * ci
        for ct_b in range(1, min(4, co) + 1):
            if co % ct_b != 0:
                continue
            wt_blk = (9 * ci + 1) * ct_b
            if wt_blk > max_w_slot:
                continue
            nb = co // ct_b
            rt_hi = min(8 // ct_b, ct_out)
            for rt in range(1, rt_hi + 1):
                if kt_r * rt > max_r_slot:
                    continue
                w_all = (
                    (nb > 1)
                    and (nb * wt_blk <= max_w_slot)
                    and ((not has_res) or _res_fits(rt, ct_b, kt_r, nb, max_res_slot))
                )
                if has_res and not _res_fits(rt, ct_b, kt_r, nb if w_all else 1, max_res_slot):
                    continue
                nb_outer = 1 if w_all else nb
                key = (nb_outer, nb, -(rt * ct_b), -ct_b, -rt)
                if best_sr_key is None or key < best_sr_key:
                    best_sr_key = key
                    best_sr = (rt, ct_b, ci, w_all)

        best_sr_acc = None
        best_sr_acc_key = None
        if max_acc_bf16 > 0 and (best_sr is None or best_sr[0] * best_sr[1] < max_dest):
            for ct_b in range(1, min(4, co) + 1):
                if co % ct_b != 0:
                    continue
                nb = co // ct_b
                rt_hi = min(8 // ct_b, ct_out)
                for rt in range(1, rt_hi + 1):
                    max_rows, _ = _work_stats(n, h_out, w_out, rt, nc)
                    acc_t = max_rows * rt * ct_b
                    if acc_t == 0 or acc_t * 2 > max_acc_bf16:
                        continue
                    for ck in range(1, min(4, ci - 1) + 1):
                        if ci % ck != 0:
                            continue
                        kt_ck = 3 * ck
                        if kt_ck * rt > max_r_slot:
                            continue
                        if (9 * ck + 1) * ct_b > max_w_slot:
                            continue
                        if has_res and not _res_fits(rt, ct_b, kt_ck, 1, max_res_slot):
                            continue
                        key = (nb, -(rt * ct_b), ci // ck, -ct_b, -rt)
                        if best_sr_acc_key is None or key < best_sr_acc_key:
                            best_sr_acc_key = key
                            best_sr_acc = (rt, ct_b, ck, acc_t)

        if best_sr_acc is not None and (
            best_sr is None
            or (
                best_sr_acc[0] * best_sr_acc[1] >= 2 * (best_sr[0] * best_sr[1])
                and (co // best_sr_acc[1]) <= (co // best_sr[1])
            )
        ):
            rt, ct_b, ck, acc_t = best_sr_acc
            return finish(rt, ct_b, ck, "shift_ring", False, True, acc_t)
        if best_sr is not None:
            rt, ct_b, ck, w_all = best_sr
            return finish(rt, ct_b, ck, "shift_ring", w_all, False, 0)

    # 2. Try FPU_S2 (S=2, D=1, K in {1, 3}, !has_res): direct first, then K-chunked FP32 L1_ACC
    if s == 2 and d == 1 and (not has_res):
        best_s2 = None
        best_s2_key = None
        k_mul = 3 if k == 3 else 1
        for ct_b in range(1, min(4, co) + 1):
            if co % ct_b != 0:
                continue
            wt_blk = (k * k * ci + 1) * ct_b
            if wt_blk > max_w_slot:
                continue
            nb = co // ct_b
            w_all = (nb > 1) and (nb * wt_blk <= max_w_slot)
            nb_outer = 1 if w_all else nb
            rt_hi = min(8 // ct_b, ct_out)
            for rt in range(1, rt_hi + 1):
                if k_mul * rt * ci > max_s2_slot:
                    continue
                n_tiles_x = 2 * rt + (1 if k == 3 else 0)
                for ck in range(1, min(4, ci) + 1):
                    if ci % ck != 0:
                        continue
                    if n_tiles_x * ck > max_x_slot:
                        continue
                    key = (nb_outer, nb, -(rt * ct_b), ci // ck, -ct_b, -rt)
                    if best_s2_key is None or key < best_s2_key:
                        best_s2_key = key
                        best_s2 = (rt, ct_b, ck, w_all)

        best_s2_acc = None
        best_s2_acc_key = None
        if max_acc_bf16 > 0 and (best_s2 is None or best_s2[0] * best_s2[1] < max_dest):
            for ct_b in range(1, min(4, co) + 1):
                if co % ct_b != 0:
                    continue
                nb = co // ct_b
                rt_hi = min(8 // ct_b, ct_out)
                for rt in range(1, rt_hi + 1):
                    max_rows, _ = _work_stats(n, h_out, w_out, rt, nc)
                    acc_t = max_rows * rt * ct_b
                    if acc_t == 0 or acc_t * 2 > max_acc_bf16:
                        continue
                    n_tiles_x = 2 * rt + (1 if k == 3 else 0)
                    for ck in range(1, min(4, ci - 1) + 1):
                        if ci % ck != 0:
                            continue
                        if k_mul * rt * ck > max_s2_slot:
                            continue
                        if n_tiles_x * ck > max_x_slot:
                            continue
                        if (k * k * ck + 1) * ct_b > max_w_slot:
                            continue
                        key = (nb, -(rt * ct_b), ci // ck, -ct_b, -rt)
                        if best_s2_acc_key is None or key < best_s2_acc_key:
                            best_s2_acc_key = key
                            best_s2_acc = (rt, ct_b, ck, acc_t)

        if best_s2_acc is not None and (
            best_s2 is None
            or (
                best_s2_acc[0] * best_s2_acc[1] >= 2 * (best_s2[0] * best_s2[1])
                and (co // best_s2_acc[1]) <= (co // best_s2[1])
            )
        ):
            rt, ct_b, ck, acc_t = best_s2_acc
            return finish(rt, ct_b, ck, "fpu_s2", False, True, acc_t)
        if best_s2 is not None:
            rt, ct_b, ck, w_all = best_s2
            return finish(rt, ct_b, ck, "fpu_s2", w_all, False, 0)

    # 3. General K-chunked raw-row cache path (D=4, K=1 S=1, fallback)
    k_mul = 3 if k == 3 else 1
    min_cache_slots = (2 * d + 1) if (k == 3 and s == 1) else 1
    best_gen = None
    best_gen_key = None

    for ct_b in range(1, min(4, co) + 1):
        if co % ct_b != 0:
            continue
        wt_blk = (k * k * ci + 1) * ct_b
        if wt_blk > max_w_slot:
            continue
        nb = co // ct_b
        rt_hi = min(8 // ct_b, ct_out)
        for rt in range(1, rt_hi + 1):
            max_nt_x = _exact_max_nt_x(w_in, w_out, k, s, d, rt, x_aligned=x_aligned)
            max_nt_r = _exact_max_nt_r(w_out, rt, r_aligned=r_aligned) if has_res else 0
            slot_tiles = max_nt_x * ci
            res_tiles = max_nt_r * ct_b
            if slot_tiles + res_tiles > max_cache_cap:
                continue
            n_slots = min(16, (max_cache_cap - res_tiles) // slot_tiles)
            fits_cache = n_slots >= min_cache_slots

            for ck in range(1, min(4, ci) + 1):
                if ci % ck != 0:
                    continue
                kt_x = k_mul * ck
                if kt_x * rt > max_x_slot:
                    continue
                if has_res and not _res_fits(rt, ct_b, kt_x, 1, max_res_slot):
                    continue
                key = (
                    0 if fits_cache else 1,
                    nb,
                    -(rt * ct_b),
                    ci // ck,
                    -ct_b,
                    -rt,
                )
                if best_gen_key is None or key < best_gen_key:
                    best_gen_key = key
                    best_gen = (rt, ct_b, ck)

    if best_gen is None:
        raise ValueError(
            f"choose_mega_blocking: no valid blocking for N={n} H_out={h_out} W_in={w_in} "
            f"W_out={w_out} CI={ci} CO={co} K={k} S={s} D={d} has_res={has_res}"
        )
    rt, ct_b, ck = best_gen
    return finish(rt, ct_b, ck, "general", False, False, 0)


def choose_mega_blocking(
    n: int,
    h_out: int,
    w_in: int,
    w_out: int,
    ci: int,
    co: int,
    k: int,
    s: int,
    d: int,
    has_res: bool,
    nc: int = 20,
) -> Tuple[int, int, int]:
    """Return optimal ``(RT, CT_B, CK)`` for a single layer."""
    rt, ct_b, ck, _, _, _, _, _ = _plan_layer(n, h_out, w_in, w_out, ci, co, k, s, d, has_res, nc=nc)
    return rt, ct_b, ck


def pack_mega_weights(weight, bias, ct_b: int, ck: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Pack Conv2d ``weight`` ``[Cout, Cin, K, K]`` (or ``[Cout, Cin]``) and ``bias`` ``[Cout]``
    into N-block-major float32 tile stack ``[total_tiles * 32, 32]``.

    When ``ck`` is provided and ``ck < ci`` (used for ``MEGA_FLAG_L1_ACC``), each N-block is
    ordered as ``[kc=0 weights (K*K*CK*CT_B), bias (CT_B), kc=1 weights, ..., kc=K_CHUNKS-1 weights]``.
    """
    w = np.asarray(weight, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    if w.ndim == 2:
        w = w[:, :, None, None]
    if w.ndim != 4 or w.shape[2] != w.shape[3] or w.shape[2] not in (1, 3):
        raise ValueError(f"pack_mega_weights: expected [Cout, Cin, K, K] with K in (1, 3), got {w.shape}")
    cout, cin, k, _ = w.shape
    if b.shape != (cout,):
        raise ValueError(f"pack_mega_weights: bias shape {b.shape} != ({cout},)")

    ci = (cin + 31) // 32
    co = (cout + 31) // 32
    if co % ct_b != 0:
        raise ValueError(f"pack_mega_weights: CO={co} not divisible by CT_B={ct_b}")
    nb = co // ct_b

    wp = np.zeros((co * 32, ci * 32, k, k), dtype=np.float32)
    wp[:cout, :cin, :, :] = w
    bp = np.zeros((co * 32,), dtype=np.float32)
    bp[:cout] = b

    bp_t = np.zeros((nb, 1, ct_b, 32, 32), dtype=np.float32)
    bp_t[:, 0, :, 0, :] = bp.reshape(nb, ct_b, 32)

    if ck is not None and ck < ci:
        if ci % ck != 0:
            raise ValueError(f"pack_mega_weights: CI={ci} not divisible by CK={ck}")
        k_chunks = ci // ck
        # [nb, ct_b, 32_out, k_chunks, ck, 32_in, dy, dx] -> [nb, k_chunks, dy, dx, ck, ct_b, 32_in, 32_out]
        wp_k = (
            wp.reshape(nb, ct_b, 32, k_chunks, ck, 32, k, k)
            .transpose(0, 3, 6, 7, 4, 1, 5, 2)
            .reshape(nb, k_chunks, k * k * ck, ct_b, 32, 32)
        )
        rest = wp_k[:, 1:].reshape(nb, (k_chunks - 1) * k * k * ck, ct_b, 32, 32)
        stacked = np.concatenate([wp_k[:, 0], bp_t, rest], axis=1)
    else:
        wp_t = (
            wp.reshape(co, 32, ci, 32, k, k)
            .transpose(4, 5, 2, 0, 3, 1)  # [dy, dx, ki, co_t, 32_in, 32_out]
            .reshape(k * k * ci, nb, ct_b, 32, 32)
            .transpose(1, 0, 2, 3, 4)     # [nb, k*k*ci, ct_b, 32, 32]
        )
        stacked = np.concatenate([wp_t, bp_t], axis=1)

    total_tiles = nb * (k * k * ci + 1) * ct_b
    out = np.ascontiguousarray(stacked.reshape(total_tiles * 32, 32))
    return out, total_tiles


def allocate_tile_buf(dev, n: int, h: int, w: int, c_out: int):
    """Allocate a DRAM-interleaved bf16 TILE tensor with logical shape ``[1, 1, N*H*W, c_out]``."""
    import ttnn

    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n * h * w, c_out]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        dev,
        ttnn.DRAM_MEMORY_CONFIG,
    )


@dataclass
class MegaLayerSpec:
    x_buf: str
    y_buf: str
    N: int
    H_in: int
    W_in: int
    H_out: int
    W_out: int
    C_in: int
    C_out: int
    K: int
    S: int
    D: int
    weight: np.ndarray
    bias: np.ndarray
    r_buf: Optional[str] = None
    relu: bool = True
    barrier: bool = True
    blocking: Optional[Tuple[int, int, int]] = None  # optional override (RT, CT_B, CK)


def _compute_stage_layout(
    layers: Sequence[MegaLayerSpec],
    *,
    nc: int,
    max_x_slot: int,
    max_s2_slot: int,
    max_r_slot: int,
    max_w_slot: int,
    max_cache_cap: int,
    max_acc_bf16: int,
    aligned_bufs: Optional[Set[str]] = None,
    w_bfp8: bool = False,
) -> Dict[str, Any]:
    """Plan per-layer modes/blockings and exact per-stage L1 CB sizes (v4)."""
    num_layers = len(layers)
    desc_tiles = 1 if num_layers <= 16 else 2
    aligned_set = aligned_bufs or set()
    w_tb = MEGA_TB_BFP8 if w_bfp8 else MEGA_TB

    plans = []
    one_tiles = 1
    eye_tiles = 0
    has_sel = False
    has_s2_k3 = False
    has_d2_ring = False
    has_d2_ring_res = False
    has_odd_ext_wr = False
    has_coop = False
    all_work_stage = True
    total_w_loads = 0
    w_slot = 1
    x_slot = 0
    res_slot = 0
    r_slot = 0
    s2_slot = 0
    out_slot = 1
    acc_tiles = 0
    work_st_tiles = 1
    mode_mask = 0

    for sp in layers:
        ci = (sp.C_in + 31) // 32
        co = (sp.C_out + 31) // 32
        has_res = sp.r_buf is not None
        x_aligned = sp.x_buf in aligned_set
        r_aligned = has_res and (sp.r_buf in aligned_set)
        y_aligned = sp.y_buf in aligned_set

        if (not y_aligned) and ((sp.W_out & 1) != 0):
            has_odd_ext_wr = True

        rt, ct_b, ck, mode, w_all, l1_acc, layer_acc, coop_w = _plan_layer(
            sp.N, sp.H_out, sp.W_in, sp.W_out, ci, co, sp.K, sp.S, sp.D, has_res,
            nc=nc,
            max_x_slot=max_x_slot,
            max_s2_slot=max_s2_slot,
            max_r_slot=max_r_slot,
            max_w_slot=max_w_slot,
            max_cache_cap=max_cache_cap,
            max_acc_bf16=max_acc_bf16,
            x_aligned=x_aligned,
            r_aligned=r_aligned,
            override_blocking=sp.blocking,
        )

        _, layer_all_work = _work_stats(sp.N, sp.H_out, sp.W_out, rt, nc)
        if not layer_all_work:
            all_work_stage = False
        if coop_w:
            has_coop = True
            mode_mask |= MEGA_MODE_COOP_W

        nb = co // ct_b
        k_chunks = ci // ck
        nb_outer = 1 if w_all else nb
        kc_outer = k_chunks if l1_acc else 1
        total_w_loads += nb_outer * kc_outer

        wt_blk = (sp.K * sp.K * ci + 1) * ct_b
        if l1_acc:
            w_need = (sp.K * sp.K * ck + 1) * ct_b
            acc_tiles = max(acc_tiles, layer_acc)
        elif w_all:
            w_need = nb * wt_blk
        else:
            w_need = wt_blk
        w_slot = max(w_slot, w_need)
        out_slot = max(out_slot, rt * ct_b)

        max_nt_x = _exact_max_nt_x(sp.W_in, sp.W_out, sp.K, sp.S, sp.D, rt, x_aligned=x_aligned)
        max_nt_r = _exact_max_nt_r(sp.W_out, rt, r_aligned=r_aligned) if has_res else 0

        if mode == "shift_ring":
            mode_mask |= MEGA_MODE_SR
            ch_cnt = ck  # equals ci when !l1_acc
            kt = 3 * ch_cnt
            r_slot = max(r_slot, kt * rt)
            if sp.D == 2:
                has_d2_ring = True
                if has_res:
                    has_d2_ring_res = True
            res_ch = co if w_all else ct_b
            half_tiles = max_nt_x * ch_cnt + (max_nt_r * res_ch if has_res else 0)
            work_st_tiles = max(work_st_tiles, 2 * half_tiles)
        elif mode == "fpu_s2":
            mode_mask |= MEGA_MODE_S2_K3 if sp.K == 3 else MEGA_MODE_S2_K1
            has_sel = True
            ch_cnt = ck if l1_acc else ci
            k_mul = 3 if sp.K == 3 else 1
            kt = k_mul * ch_cnt
            if sp.K == 3:
                has_s2_k3 = True
            s2_slot = max(s2_slot, kt * rt)
            x_need = (2 * rt + (1 if sp.K == 3 else 0)) * ck
            x_slot = max(x_slot, x_need)
            work_st_tiles = max(work_st_tiles, 2 * max_nt_x * ch_cnt)
        else:
            mode_mask |= MEGA_MODE_GEN_K3 if sp.K == 3 else MEGA_MODE_GEN_K1
            k_mul = 3 if sp.K == 3 else 1
            kt = k_mul * ck
            x_slot = max(x_slot, kt * rt)
            min_slots = (2 * sp.D + 1) if (sp.K == 3 and sp.S == 1) else 1
            res_tiles = max_nt_r * ct_b if has_res else 0
            need_st = min(max_cache_cap, min_slots * max_nt_x * ci + res_tiles)
            need_st = max(need_st, max_nt_x * ci + res_tiles)
            work_st_tiles = max(work_st_tiles, need_st)

        # When CT_B >= RT, kt_bias = 0 -> only 1 tile needed in MEGA_CB_ONE!
        if ct_b < rt:
            one_tiles = max(one_tiles, (rt - 1) * kt + 1)

        if has_res:
            eye_tiles = max(eye_tiles, 3 if (ct_b == 2 and rt > 2) else 1)
            nb_in = nb if w_all else 1
            res_slot = max(res_slot, nb_in * _res_tiles_per_nb(rt, ct_b, kt))

        plans.append((rt, ct_b, ck, mode, w_all, l1_acc, coop_w, max_nt_x, max_nt_r))

    st_tiles = work_st_tiles + (1 if has_sel else 0) + 1  # +1 for 64B alignment rounding
    wr_st_tiles = 6 if has_odd_ext_wr else 4
    n_res_slots = 3 if has_d2_ring_res else (2 if res_slot > 0 else 0)
    n_ring_cbs = (6 if has_d2_ring else 4) if r_slot > 0 else 0
    n_s2_cbs = (3 if has_s2_k3 else 1) if s2_slot > 0 else 0

    def _l1_bytes(n_w_slots: int) -> int:
        bf16_tiles = (
            desc_tiles
            + desc_tiles
            + one_tiles
            + 2 * x_slot
            + n_res_slots * res_slot
            + st_tiles
            + wr_st_tiles
            + (7 if has_sel else 0)
            + n_ring_cbs * r_slot
            + 2 * out_slot
            + n_s2_cbs * s2_slot
        )
        return (
            bf16_tiles * MEGA_TB
            + (eye_tiles + n_w_slots * w_slot) * w_tb
            + acc_tiles * MEGA_TB_FP32
        )

    # Enable 2x double-buffered MEGA_CB_W when lockstep-safe for COOP_W, beneficial, and within L1 budget
    n_w_slots = 1
    if total_w_loads > 1 and ((not has_coop) or all_work_stage):
        if math.ceil(_l1_bytes(2) / MEGA_TB) <= MEGA_MAX_L1_TILES:
            n_w_slots = 2

    total_l1_bytes = _l1_bytes(n_w_slots)
    total_l1 = math.ceil(total_l1_bytes / MEGA_TB)

    return {
        "plans": plans,
        "desc_tiles": desc_tiles,
        "one_tiles": one_tiles,
        "eye_tiles": eye_tiles,
        "has_eye": eye_tiles > 0,
        "has_sel": has_sel,
        "w_slot": w_slot,
        "n_w_slots": n_w_slots,
        "x_slot": x_slot,
        "res_slot": res_slot,
        "n_res_slots": n_res_slots,
        "r_slot": r_slot,
        "n_ring_cbs": n_ring_cbs,
        "s2_slot": s2_slot,
        "n_s2_cbs": n_s2_cbs,
        "out_slot": out_slot,
        "acc_tiles": acc_tiles,
        "mode_mask": mode_mask,
        "st_tiles": st_tiles,
        "work_st_tiles": work_st_tiles,
        "wr_st_tiles": wr_st_tiles,
        "w_bfp8": w_bfp8,
        "total_l1_bytes": total_l1_bytes,
        "total_l1": total_l1,
    }


def _fit_stage_layout(
    layers: Sequence[MegaLayerSpec],
    *,
    nc: int,
    aligned_bufs: Optional[Set[str]] = None,
    w_bfp8: bool = False,
) -> Dict[str, Any]:
    """Auto-fit per-stage L1 CB layout cleanly under ``MEGA_MAX_L1_TILES`` (680 bf16-equiv tiles)."""
    w_max = MEGA_MAX_W_SLOT_BFP8 if w_bfp8 else MEGA_MAX_W_SLOT
    # (max_x_slot, max_s2_slot, max_r_slot, max_w_slot, max_cache_cap, max_acc_bf16)
    cfgs: List[Tuple[int, int, int, int, int, int]] = []
    if w_bfp8:
        cfgs.extend([
            (24, 24, 48, w_max, 160, 160),
            (24, 24, 24, w_max, 160, 160),
        ])
    cfgs.extend([
        (24, 24, 48, MEGA_MAX_W_SLOT, 160, 160),
        (24, 24, 24, MEGA_MAX_W_SLOT, 160, 160),
        (24, 24, 24, 148, 160, 160),
        (24, 24, 24, MEGA_MAX_W_SLOT, 160, 0),
        (12, 24, 24, MEGA_MAX_W_SLOT, 160, 0),
        (24, 12, 24, MEGA_MAX_W_SLOT, 160, 0),
        (12, 12, 24, MEGA_MAX_W_SLOT, 160, 0),
        (12, 12, 24, MEGA_MAX_W_SLOT, 120, 0),
        (12, 12, 18, MEGA_MAX_W_SLOT, 108, 0),
    ])

    layout = None
    for cfg in cfgs:
        try:
            cand = _compute_stage_layout(
                layers,
                nc=nc,
                max_x_slot=cfg[0],
                max_s2_slot=cfg[1],
                max_r_slot=cfg[2],
                max_w_slot=cfg[3],
                max_cache_cap=cfg[4],
                max_acc_bf16=cfg[5],
                aligned_bufs=aligned_bufs,
                w_bfp8=w_bfp8,
            )
        except ValueError:
            continue
        if layout is None or cand["total_l1"] < layout["total_l1"]:
            layout = cand
        if cand["total_l1"] <= MEGA_MAX_L1_TILES:
            layout = cand
            break

    assert layout is not None, "MegaStage: failed to find any valid L1 layout"
    if layout["total_l1"] > 690:
        raise ValueError(f"MegaStage: L1 footprint {layout['total_l1']} tiles exceeds BOS A0 budget!")
    return layout


class MegaStage:
    """Pre-compiled persistent multi-layer megakernel stage (1..32 conv layers in ONE launch).

    Allocates ``W_MEGA``, ``DESC_BUF``, and any internal scratch DRAM buffers ONCE at
    construction time. Calling :meth:`run` performs ZERO H2D copies and ZERO host work
    beyond assembling the 16-word buffer address table -> 100% Metal Trace safe!
    """

    def __init__(
        self,
        dev,
        layers: Sequence[MegaLayerSpec],
        *,
        ext_buf_names: Sequence[str],
        scratch_specs: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
        fidelity: str = "HiFi3",
        weight_dtype: str = "bfloat16",
        align_scratch: bool = True,
    ):
        import torch
        import ttnn

        if not (1 <= len(layers) <= MEGA_MAX_LAYERS):
            raise ValueError(f"MegaStage: layer count must be in 1..{MEGA_MAX_LAYERS}, got {len(layers)}")
        if weight_dtype not in ("bfloat16", "bfloat8_b"):
            raise ValueError(f"MegaStage: weight_dtype must be 'bfloat16' or 'bfloat8_b', got {weight_dtype!r}")

        self.dev = dev
        self.num_layers = len(layers)
        self.fidelity = fidelity
        self.weight_dtype = weight_dtype
        self.w_bfp8 = weight_dtype == "bfloat8_b"
        self.align_scratch = bool(align_scratch)
        self.gx, self.gy, self.nc, self.crs, self.core_xy, self.rects, self.rect_flat = _grid_info(dev)
        self.nrect = len(self.rects)

        # Assign buffer slots 0..MEGA_MAX_BUFS-1 (slot 0 = W_MEGA)
        self.buf_slots: Dict[str, int] = {"__w__": 0}
        self.ext_buf_names: List[str] = list(ext_buf_names)
        for name in self.ext_buf_names:
            if name not in self.buf_slots:
                self.buf_slots[name] = len(self.buf_slots)

        self.aligned_bufs: Set[str] = set()
        self.scratch_bufs: Dict[str, Any] = {}
        for name, (sn, sh, sw, sc) in (scratch_specs or {}).items():
            if name in self.buf_slots:
                raise ValueError(f"MegaStage: duplicate buffer name {name!r}")
            self.buf_slots[name] = len(self.buf_slots)
            if self.align_scratch:
                self.aligned_bufs.add(name)
                need_tiles = sn * sh * ((sw + 31) // 32) * ((sc + 31) // 32)
                for sp in layers:
                    if sp.y_buf == name or sp.r_buf == name:
                        need_tiles = max(
                            need_tiles, sp.N * sp.H_out * ((sp.W_out + 31) // 32) * ((sp.C_out + 31) // 32)
                        )
                    if sp.x_buf == name:
                        need_tiles = max(
                            need_tiles, sp.N * sp.H_in * ((sp.W_in + 31) // 32) * ((sp.C_in + 31) // 32)
                        )
                self.scratch_bufs[name] = allocate_tile_buf(dev, 1, need_tiles, 32, 32)
            else:
                self.scratch_bufs[name] = allocate_tile_buf(dev, sn, sh, sw, sc)

        if len(self.buf_slots) > MEGA_MAX_BUFS:
            raise ValueError(f"MegaStage: {len(self.buf_slots)} buffers exceeds MEGA_MAX_BUFS={MEGA_MAX_BUFS}")

        layout = _fit_stage_layout(
            layers,
            nc=self.nc,
            aligned_bufs=self.aligned_bufs,
            w_bfp8=self.w_bfp8,
        )

        self.layout = layout
        self.total_l1_tiles: int = layout["total_l1"]
        self.layer_blockings: List[Tuple[int, int, int]] = []
        self.layer_modes: List[str] = []

        # Pack optional EYE tiles at W_MEGA[0 .. eye_tiles - 1] in exact W_DTYPE, followed by layer weights
        w_parts: List[np.ndarray] = []
        eye_tiles = layout["eye_tiles"]
        if eye_tiles == 1:
            w_parts.append(np.eye(32, dtype=np.float32))
        elif eye_tiles == 3:
            z = np.zeros((32, 32), dtype=np.float32)
            w_parts.append(np.ascontiguousarray(np.concatenate([z, np.eye(32, dtype=np.float32), z], axis=0)))
        w_tile_off = eye_tiles

        desc_table = np.zeros((self.num_layers, MEGA_DESC_WORDS), dtype=np.uint32)
        self.trisc_common: List[int] = []

        for li, (sp, plan) in enumerate(zip(layers, layout["plans"])):
            rt, ct_b, ck, mode, w_all, l1_acc, coop_w, max_nt_x, max_nt_r = plan
            ci = (sp.C_in + 31) // 32
            co = (sp.C_out + 31) // 32
            has_res = sp.r_buf is not None
            x_aligned = sp.x_buf in self.aligned_bufs
            r_aligned = has_res and (sp.r_buf in self.aligned_bufs)
            y_aligned = sp.y_buf in self.aligned_bufs

            self.layer_blockings.append((rt, ct_b, ck))
            tag = mode
            if w_all:
                tag += "+wall"
            if l1_acc:
                tag += "+l1acc"
            if coop_w:
                tag += "+coop"
            self.layer_modes.append(tag)

            w_arr, n_tiles = pack_mega_weights(sp.weight, sp.bias, ct_b, ck=(ck if l1_acc else None))
            w_parts.append(w_arr)

            flags = 0
            if has_res:
                flags |= MEGA_FLAG_HAS_RES
            if sp.relu:
                flags |= MEGA_FLAG_RELU
            if sp.barrier and (li + 1 < self.num_layers):
                flags |= MEGA_FLAG_BARRIER
            if mode == "shift_ring":
                flags |= MEGA_FLAG_SHIFT_RING
            elif mode == "fpu_s2":
                flags |= MEGA_FLAG_FPU_S2
            if w_all:
                flags |= MEGA_FLAG_W_ALL
            if l1_acc:
                flags |= MEGA_FLAG_L1_ACC
            if coop_w:
                flags |= MEGA_FLAG_COOP_W
            if x_aligned:
                flags |= MEGA_FLAG_X_ALIGNED
            if r_aligned:
                flags |= MEGA_FLAG_R_ALIGNED
            if y_aligned:
                flags |= MEGA_FLAG_Y_ALIGNED

            tt_in = (sp.N * sp.H_in * ((sp.W_in + 31) // 32)) if x_aligned else ((sp.N * sp.H_in * sp.W_in + 31) // 32)
            tt_out = (
                (sp.N * sp.H_out * ((sp.W_out + 31) // 32)) if y_aligned else ((sp.N * sp.H_out * sp.W_out + 31) // 32)
            )

            x_slot_id = self.buf_slots[sp.x_buf]
            r_slot_id = self.buf_slots[sp.r_buf] if has_res else 0
            y_slot_id = self.buf_slots[sp.y_buf]

            desc_table[li, 0] = x_slot_id
            desc_table[li, 1] = 0  # W_MEGA always slot 0
            desc_table[li, 2] = r_slot_id
            desc_table[li, 3] = y_slot_id
            desc_table[li, 4] = w_tile_off
            desc_table[li, 5] = sp.N
            desc_table[li, 6] = sp.H_in
            desc_table[li, 7] = sp.W_in
            desc_table[li, 8] = sp.H_out
            desc_table[li, 9] = sp.W_out
            desc_table[li, 10] = ci
            desc_table[li, 11] = co
            desc_table[li, 12] = sp.K
            desc_table[li, 13] = sp.S
            desc_table[li, 14] = sp.D
            desc_table[li, 15] = rt
            desc_table[li, 16] = ct_b
            desc_table[li, 17] = ck
            desc_table[li, 18] = flags
            desc_table[li, 19] = tt_in
            desc_table[li, 20] = tt_out
            desc_table[li, 21] = max_nt_x
            desc_table[li, 22] = max_nt_r

            assert sp.N < 256 and sp.H_in < 4096 and sp.H_out < 4096 and sp.W_out < 65536 and rt < 16 and ck < 16
            w0 = ((sp.N & 0xFF) << 24) | ((sp.H_in & 0xFFF) << 12) | (sp.H_out & 0xFFF)
            w1 = ((sp.W_out & 0xFFFF) << 16) | ((ci & 0xFF) << 8) | (co & 0xFF)
            w2 = (
                ((sp.K & 0xF) << 28)
                | ((sp.S & 0xF) << 24)
                | ((sp.D & 0xF) << 20)
                | ((rt & 0xF) << 16)
                | ((ct_b & 0xF) << 12)
                | ((ck & 0xF) << 8)
                | (flags & 0xFF)
            )
            self.trisc_common.extend([w0, w1, w2])
            w_tile_off += n_tiles

        # Upload single contiguous W_MEGA TILE tensor [1, 1, total_tiles*32, 32]
        w_cat = np.ascontiguousarray(np.concatenate(w_parts, axis=0))
        w_tt_dtype = ttnn.bfloat8_b if self.w_bfp8 else ttnn.bfloat16
        self.w_mega = ttnn.from_torch(
            torch.from_numpy(w_cat).reshape(1, 1, w_cat.shape[0], 32),
            dtype=w_tt_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Upload DESC_BUF uint32 ROW_MAJOR [NUM_LAYERS, 32] (128 B/page)
        self.desc_buf = ttnn.from_torch(
            torch.from_numpy(desc_table),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        self.dram_acc = _acc(self.w_mega)
        self.desc_acc = _acc(self.desc_buf)

        # Build exact per-stage CB descriptor list
        cb_w_fn = _cb_bfp8 if self.w_bfp8 else _cb
        cbs = [
            _cb(self.crs, MEGA_CB_DESC, layout["desc_tiles"]),
            _cb(self.crs, MEGA_CB_DESC_WR, layout["desc_tiles"]),
            _cb(self.crs, MEGA_CB_ONE, layout["one_tiles"]),
            cb_w_fn(self.crs, MEGA_CB_W, layout["n_w_slots"] * layout["w_slot"]),
            _cb(self.crs, MEGA_CB_ST, layout["st_tiles"]),
            _cb(self.crs, MEGA_CB_WR_ST, layout["wr_st_tiles"]),
            _cb(self.crs, MEGA_CB_OUT, 2 * layout["out_slot"]),
        ]
        if eye_tiles > 0:
            cbs.append(cb_w_fn(self.crs, MEGA_CB_EYE, eye_tiles))
        if layout["x_slot"] > 0:
            cbs.append(_cb(self.crs, MEGA_CB_X, 2 * layout["x_slot"]))
        if layout["res_slot"] > 0:
            cbs.append(_cb(self.crs, MEGA_CB_RES, layout["n_res_slots"] * layout["res_slot"]))
        if layout["has_sel"]:
            cbs.append(_cb(self.crs, MEGA_CB_SEL, 7))
        for i in range(layout["n_ring_cbs"]):
            cbs.append(_cb(self.crs, MEGA_CB_R0 + i, layout["r_slot"]))
        for i in range(layout["n_s2_cbs"]):
            cbs.append(_cb(self.crs, MEGA_CB_S2_0 + i, layout["s2_slot"]))
        if layout["acc_tiles"] > 0:
            cbs.append(_cb_fp32(self.crs, MEGA_CB_ACC, layout["acc_tiles"]))
        self.cbs = cbs

        # 7 worker semaphores initialized to 0 (cleanly reset to 0 before kernel return for Metal Trace replay)
        self.semaphores = [
            ttnn.SemaphoreDescriptor(id=MEGA_SEM_ARRIVE, core_ranges=self.crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=MEGA_SEM_GO, core_ranges=self.crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=MEGA_SEM_LOCAL, core_ranges=self.crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=MEGA_SEM_W_ARR, core_ranges=self.crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=MEGA_SEM_W_GO, core_ranges=self.crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=MEGA_SEM_W_COL, core_ranges=self.crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=MEGA_SEM_W_ROW, core_ranges=self.crs, initial_value=0),
        ]

        need_full_sync = any(rt * ct_b > 4 for rt, ct_b, _ in self.layer_blockings)
        base_ct = [
            self.num_layers,
            self.nc,
            self.gx,
            layout["desc_tiles"],
            layout["one_tiles"],
            eye_tiles,
            1 if layout["has_sel"] else 0,
            layout["w_slot"],
            layout["x_slot"],
            layout["res_slot"],
            layout["r_slot"],
            layout["s2_slot"],
            layout["out_slot"],
            layout["acc_tiles"],
            layout["mode_mask"],
            1 if self.w_bfp8 else 0,
            1 if need_full_sync else 0,
        ]
        self.reader_ct = (
            base_ct + [layout["st_tiles"], layout["work_st_tiles"], self.gy, self.nrect] + self.dram_acc + self.desc_acc
        )
        self.writer_ct = [
            self.num_layers,
            self.nc,
            self.gx,
            layout["desc_tiles"],
            layout["out_slot"],
            self.nrect,
            layout["wr_st_tiles"],
        ] + self.dram_acc + self.desc_acc
        self.compute_ct = base_ct
        acc_cb = MEGA_CB_ACC if layout["acc_tiles"] > 0 else None
        self.compute_cfg = _compute_config(self.fidelity, full_sync=need_full_sync, acc_cb=acc_cb)

    def run(self, ext_bufs: Dict[str, Any], out_name: str) -> Any:
        """Execute all layers in this stage in ONE persistent ``ttnn.generic_op`` launch."""
        import ttnn

        buf_addrs = [0] * MEGA_MAX_BUFS
        buf_addrs[0] = int(self.w_mega.buffer_address())

        # Collect deduplicated io_tensors (output MUST be last for generic_op)
        io_map: Dict[int, Any] = {
            int(self.w_mega.buffer_address()): self.w_mega,
            int(self.desc_buf.buffer_address()): self.desc_buf,
        }
        for name, t in self.scratch_bufs.items():
            addr = int(t.buffer_address())
            buf_addrs[self.buf_slots[name]] = addr
            io_map[addr] = t

        for name in self.ext_buf_names:
            t = ext_bufs[name]
            addr = int(t.buffer_address())
            buf_addrs[self.buf_slots[name]] = addr
            io_map[addr] = t

        out_tensor = ext_bufs[out_name]
        out_addr = int(out_tensor.buffer_address())
        io_tensors = [t for addr, t in io_map.items() if addr != out_addr]
        io_tensors.append(out_tensor)

        desc_addr = int(self.desc_buf.buffer_address())
        reader_common = [desc_addr] + buf_addrs + self.core_xy + self.rect_flat
        writer_common = [desc_addr] + self.core_xy + buf_addrs + self.rect_flat

        ks = [
            _kernel(self.crs, "mega_reader.cpp", self.reader_ct, reader_common, ttnn.ReaderConfigDescriptor()),
            _kernel(self.crs, "mega_writer.cpp", self.writer_ct, writer_common, ttnn.WriterConfigDescriptor()),
            _kernel(self.crs, "mega_compute.cpp", self.compute_ct, self.trisc_common, self.compute_cfg),
        ]
        prog = ttnn.ProgramDescriptor(kernels=ks, semaphores=self.semaphores, cbs=self.cbs)
        return ttnn.generic_op(io_tensors, prog)


def mega_conv_single(
    dev,
    x: Any,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    N: int,
    H_in: int,
    W_in: int,
    H_out: int,
    W_out: int,
    C_in: int,
    C_out: int,
    K: int = 3,
    S: int = 1,
    D: int = 1,
    residual: Optional[Any] = None,
    relu: bool = True,
    fidelity: str = "HiFi3",
    weight_dtype: str = "bfloat16",
    out: Optional[Any] = None,
) -> Tuple[Any, MegaStage]:
    """Convenience single-layer builder + runner (mainly for unit tests & microbenchmarks)."""
    ext_names = ["x", "y"] if residual is None else ["x", "r", "y"]
    spec = MegaLayerSpec(
        x_buf="x",
        r_buf="r" if residual is not None else None,
        y_buf="y",
        N=N,
        H_in=H_in,
        W_in=W_in,
        H_out=H_out,
        W_out=W_out,
        C_in=C_in,
        C_out=C_out,
        K=K,
        S=S,
        D=D,
        weight=weight,
        bias=bias,
        relu=relu,
        barrier=False,
    )
    stage = MegaStage(dev, [spec], ext_buf_names=ext_names, fidelity=fidelity, weight_dtype=weight_dtype)
    y = out if out is not None else allocate_tile_buf(dev, N, H_out, W_out, C_out)
    ext = {"x": x, "y": y} if residual is None else {"x": x, "r": residual, "y": y}
    stage.run(ext, out_name="y")
    return y, stage
