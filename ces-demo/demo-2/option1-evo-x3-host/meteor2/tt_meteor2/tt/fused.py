# SPDX-License-Identifier: Apache-2.0
"""Fused kernels of the ``megakernel`` profile (``METEOR2_FUSED=1``): op chains of :mod:`tt.model` as one program each,
built with ``ttnn.generic_op`` like :mod:`tt.gws`.

- :func:`occ_post`: :func:`tt.model.occ_classes` (10 slab slices, the max / softmax / argmax chain over the classes:
  82 ops) as one pass over the K class tiles of each block of 32 cells, in fp32 DEST with the same SFPU operations
  in the same order (2.96 -> 0.38 ms, bit for bit);
- :func:`lane_argmax`: the lane logits' residual add and :func:`tt.model.channel_argmax` (7 ops): the SFPU fp32 add
  on the compute core, the per-cell argmax of the 32 channels on the writer (order-preserving integer compares,
  exact; 2.13 -> 1.11 ms, the same classes);
- :func:`gather_add`: a nearest up-sampling (``ttnn.upsample`` between two layout changes) and the residual add
  after it as one row gather + tilize + add (``upsample_index``; 2.15 -> 1.19 ms on the image's 8 x 162 x 288 x 128
  map, bit for bit);
- :func:`polar`: the polar stage (two permutes, a transpose, the batched matmul, the layout change and the permute to
  the lift table) as one kernel: per half column block the needed tile halves in L1, each column's rows copied out,
  tilized, P transposed, P^T C accumulated in fp32 DEST, rows scattered to the table (3.59 -> 1.35 ms, bit for bit).
- :func:`conv3x3` also takes an even width that is not a multiple of 32 (the BEV maps, 250 / 500): rows that start
  inside a TILE row are staged whole and shifted in L1 (c3w reader / writer), the same tile contents as the map
  zero-padded to a multiple of 32.
- :func:`polar_rm`: the same on row-major inputs (:func:`conv3x3` / :func:`pointwise_softmax` with ``rm=True``):
  512 B row reads, the columns tilized side by side, matmul_block, rows packed row-major.

All of them leave the frame's outputs unchanged (295 of 295 demo frames identical, sessions mk3, mk10).
"""
from __future__ import annotations

import math
import os
from typing import Any, List, Optional, Tuple

__all__ = ["occ_post", "occ_head_weights", "occ_head_post", "lane_argmax", "lane_head_weights", "lane_head", "upsample_index", "gather_add", "up2_tile", "polar", "rm_blocks", "polar_rm", "stem_weights", "stem", "conv3x3_weights", "conv3x3", "strided_index", "pw_weights", "pointwise_softmax", "box_rows_weights", "box_rows", "gather_mm_weights", "resblock3x3_weights", "resblock3x3", "u8_to_bf16_rm", "gipm_fuse_weights", "gipm_fuse"]

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TB32 = 4096
TB16 = 2048
TB_BFP8 = 1088
N_CB = 64              # unpack_to_dest_mode entries (NUM_CIRCULAR_BUFFERS on Blackhole)

_EYE_BFP8_CACHE = {}


def _eye_bfp8(dev, eye_t: int):
    """Cached [1, 1, eye_t * 32, 32] bfloat8_b TILE identity tensor (I_32 at tile mid = eye_t // 2)."""
    key = (id(dev), int(eye_t))
    if key not in _EYE_BFP8_CACHE:
        import numpy as np
        import torch
        import ttnn

        mid = eye_t // 2
        arr = np.zeros((eye_t * 32, 32), dtype=np.float32)
        arr[mid * 32:(mid + 1) * 32, :] = np.eye(32, dtype=np.float32)
        _EYE_BFP8_CACHE[key] = ttnn.from_torch(
            torch.from_numpy(arr)[None, None], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _EYE_BFP8_CACHE[key]


def _grid(dev):
    import ttnn

    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    return gx, gy, gx * gy, crs


def _grid_coop(dev):
    """Physical NOC coordinates and minimal physical multicast rects for COOP_W 2D weight ring
    (handles harvested rows on BOS Eagle-N A0 where logical y=3 maps to physical y=4)."""
    import ttnn

    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    nc = gx * gy
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    core_xy: List[int] = []
    row_spans: List[Tuple[int, int, int]] = []
    for y in range(gy):
        xs: List[int] = []
        pys: List[int] = []
        for x in range(gx):
            phys = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            px, py = int(phys.x), int(phys.y)
            core_xy.append((px << 16) | py)
            xs.append(px)
            pys.append(py)
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and pys[j + 1] == pys[i] and xs[j + 1] == xs[j] + 1:
                j += 1
            row_spans.append((xs[i], xs[j], pys[i]))
            i = j + 1
    rects: List[Tuple[int, int, int, int]] = []
    for x0, x1, py in row_spans:
        if rects and rects[-1][0] == x0 and rects[-1][2] == x1 and rects[-1][3] + 1 == py:
            rx0, ry0, rx1, _ = rects[-1]
            rects[-1] = (rx0, ry0, rx1, py)
        else:
            rects.append((x0, py, x1, py))
    assert 1 <= len(rects) <= 4, f"_grid_coop: unexpected rect count {len(rects)}: {rects}"
    rect_flat = [v for r in rects for v in r]
    return gx, gy, nc, crs, core_xy, len(rects), rect_flat


def _coop_sems(crs):
    import ttnn

    return [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in range(4)]


def _cb(crs, i, n, dtype, size, tile=None):
    import ttnn

    fd = (ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size, tile=tile)
          if tile is not None else ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size))
    return ttnn.CBDescriptor(total_size=n * size, core_ranges=crs, format_descriptors=[fd])


def _acc(t) -> List[int]:
    import ttnn

    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _is_blackhole(dev) -> bool:
    return "BLACKHOLE" in str(dev.arch()).upper()


def _bf16_fid(dev, fidelity: str = "auto") -> str:
    """Bit-exact math fidelity for bf16 x bf16 -> fp32 matmuls: LoFi on Blackhole (single-pass 8x8 mantissa,
    silicon-verified 0.0 max diff vs HiFi4), HiFi3 otherwise."""
    if fidelity != "auto":
        return fidelity
    return "LoFi" if _is_blackhole(dev) else "HiFi3"


def _bf16_fp32_fid(dev, fidelity: str = "auto") -> str:
    """Bit-exact math fidelity for bf16 (in0/SrcB) x fp32 (in1/SrcA) -> fp32 matmuls: HiFi2 on Blackhole
    (SrcA hi+lo x SrcB hi, silicon-verified 0.0 max diff vs HiFi4), HiFi4 otherwise."""
    if fidelity != "auto":
        return fidelity
    return "HiFi2" if _is_blackhole(dev) else "HiFi4"


def _compute_config(fp32_cbs=(), full_sync: bool = False, fidelity: str = "HiFi4"):
    import ttnn

    c = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fidelity), fp32_dest_acc_en=True,
                                     math_approx_mode=False)
    if full_sync:
        c.dst_full_sync_en = True
    if fp32_cbs:
        c.unpack_to_dest_mode = [ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_cbs
                                 else ttnn.UnpackToDestMode.Default for i in range(N_CB)]
    return c


def _kernel(crs, name, ct, common, config, defines=()):
    import ttnn

    return ttnn.KernelDescriptor(kernel_source=os.path.join(KDIR, name),
                                 source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs,
                                 compile_time_args=ct, defines=list(defines), runtime_args=ttnn.RuntimeArgs(),
                                 common_runtime_args=common, config=config)


def occ_post(x: Any, classes: int = 10, slab: int = 32, memory_config: Any = None) -> Tuple[Any, Any]:
    """fp32 TILE ``[1, 1, R, classes * 32]`` slab-laid occupancy logits -> (``code``, ``1 - p(free)``), fp32 TILE
    ``[1, 1, R, 32]`` each (:func:`tt.model.occ_classes`)."""
    import ttnn

    r, w = int(x.shape[-2]), int(x.shape[-1])
    if slab != 32 or w != classes * 32 or r % 32 or x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"occ_post: fp32 TILE [R, {classes} * 32], got {tuple(x.shape)} {x.dtype} {x.layout}")
    nb = r // 32
    dev = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    code = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    p = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    gx, _, nc, crs = _grid(dev)
    CB_IN, CB_CODE, CB_P = 0, 16, 17
    cbs = [_cb(crs, CB_IN, 2 * classes, ttnn.float32, TB32), _cb(crs, CB_CODE, 2, ttnn.float32, TB32),
           _cb(crs, CB_P, 2, ttnn.float32, TB32)]
    ks = [_kernel(crs, "occ_reader.cpp", [nb, classes, nc, gx, CB_IN] + _acc(x), [x.buffer_address()],
                  ttnn.ReaderConfigDescriptor()),
          _kernel(crs, "occ_writer.cpp", [nb, nc, gx, CB_CODE, CB_P] + _acc(code) + _acc(p),
                  [code.buffer_address(), p.buffer_address()], ttnn.WriterConfigDescriptor()),
          _kernel(crs, "occ_compute.cpp", [nb, classes, nc, gx, CB_IN, CB_CODE, CB_P], [],
                  _compute_config(fp32_cbs=(CB_IN,), full_sync=True))]
    ttnn.generic_op([x, code, p], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return code, p


def occ_head_weights(weight, bias, z_valid: int = 16, classes: int = 10) -> "np.ndarray":
    """Fused ``occ_head`` 1x1 conv fp32 weight stack ``[(CI + 1) * classes * 32, 32]`` for :func:`occ_head_post`:
    k-major tile stack for ``matmul_block``: ``CI`` input-channel blocks of ``classes`` tiles each
    (tile ``k * classes + c`` has cols ``0..z_valid-1`` = ``weight[c*z_valid:(c+1)*z_valid, 32*k:32*(k+1)].T``),
    followed by ``classes`` bias tiles (tile ``CI * classes + c`` has row 0, cols ``0..z_valid-1`` = ``bias``)."""
    import numpy as np

    w = np.asarray(weight, np.float32)
    b = np.asarray(bias, np.float32)
    if w.ndim == 4:
        if tuple(w.shape[2:]) != (1, 1):
            raise ValueError(f"occ_head_weights: expected 1x1 conv, got {w.shape}")
        w = w[:, :, 0, 0]
    co, cin = w.shape
    if co != classes * z_valid or b.shape != (co,) or not 1 <= z_valid <= 32:
        raise ValueError(f"occ_head_weights: expected [{classes * z_valid}, Cin], got {w.shape} / {b.shape}")
    ci = (cin + 31) // 32
    tiles = []
    for k in range(ci):
        c0, c1 = 32 * k, min(cin, 32 * (k + 1))
        for c in range(classes):
            wc = w[c * z_valid:(c + 1) * z_valid]
            t = np.zeros((32, 32), np.float32)
            t[:c1 - c0, :z_valid] = wc[:, c0:c1].T
            tiles.append(t)
    for c in range(classes):
        bc = b[c * z_valid:(c + 1) * z_valid]
        tb = np.zeros((32, 32), np.float32)
        tb[0, :z_valid] = bc
        tiles.append(tb)
    return np.ascontiguousarray(np.concatenate(tiles, 0))


def _plan_occ_head_post(nb: int, ci: int, classes: int, z_valid: int, pack_u8: bool, w_bf16: bool,
                        l1_reserved_bytes: int = 0, l1_cap_bytes: int = 1280 * 1024):
    """L1-aware blocking plan for :func:`occ_head_post` v3d (half-tile + macro-batching)."""
    half_tile = int(z_valid <= 16)
    ct = 2 if (classes % 2 == 0) else 1
    rt = 8 // ct
    wt = (ci + 1) * classes
    one_blk = (rt - 1) * ci + 1
    tb_lg = (TB32 // 2) if half_tile else TB32
    tb_w = ((TB16 // 2) if w_bf16 else (TB32 // 2)) if half_tile else (TB16 if w_bf16 else TB32)
    p_batch = 8 if half_tile else 4
    cpack_bytes = (2 * 4160) if pack_u8 else (1088 if half_tile else 0)
    fixed_l1 = wt * tb_w + one_blk * TB16 + 2 * (2 * p_batch) * tb_lg + cpack_bytes

    eff_cap = max(256 * 1024, l1_cap_bytes - l1_reserved_bytes)
    raw_cands = [16, 8, rt] if half_tile else [rt]
    macro_cands = []
    for m in raw_cands:
        if m >= rt and m % rt == 0 and m not in macro_cands:
            macro_cands.append(m)

    macro_rt, x_slots = rt, 2
    chosen = False
    for m in macro_cands:
        for xs in (4, 3, 2):
            l1_b = fixed_l1 + (xs * rt * ci) * TB16 + (m * classes) * tb_lg
            if l1_b <= eff_cap:
                macro_rt, x_slots = m, xs
                chosen = True
                break
        if chosen:
            break

    return half_tile, ct, rt, macro_rt, x_slots, p_batch, one_blk, tb_w, tb_lg


def occ_head_post(x: Any, w: Any, classes: int = 10, z_valid: int = 16, pack_u8: bool = False,
                  memory_config: Any = None, w_bf16: bool = False) -> Tuple[Any, Any]:
    """Fused ``occ_head`` 1x1 conv + :func:`occ_post` v3d (Wave 4H-B: 32x16 half-tiles, macro-batching,
    single-pass 2-batch SFPU exp/argmax, zero-branch 0x4B000000 PACK_U8 + page-batched BRISC writer):
    ``x`` bf16 TILE ``[1, 1, R, Cin]`` (DRAM interleaved or L1 HEIGHT_SHARDED), ``w`` = :func:`occ_head_weights`
    fp32 TILE (default ``w_bf16=False``, HiFi2/HiFi4) or bf16 TILE (``w_bf16=True``, LoFi/HiFi3)."""
    import ttnn

    r, cin = int(x.shape[-2]), int(x.shape[-1])
    if r % 32 or cin % 32 or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"occ_head_post: x bf16 TILE [R%32, Cin%32], got {tuple(x.shape)} {x.dtype} {x.layout}")
    if classes < 2 or not 1 <= z_valid <= 32:
        raise ValueError(f"occ_head_post: expected classes >= 2 and 1 <= z_valid <= 32, got {classes} / {z_valid}")
    if pack_u8 and z_valid != 16:
        raise ValueError(f"occ_head_post: pack_u8 requires z_valid == 16, got {z_valid}")
    if pack_u8 and classes > 245:
        raise ValueError(f"occ_head_post: pack_u8 requires classes <= 245, got {classes}")
    ci = cin // 32
    wt = (ci + 1) * classes
    exp_w_dtype = ttnn.bfloat16 if w_bf16 else ttnn.float32
    if w.dtype != exp_w_dtype or w.layout != ttnn.TILE_LAYOUT or tuple(w.shape)[-2:] != (wt * 32, 32):
        raise ValueError(f"occ_head_post: w {exp_w_dtype} TILE [{wt * 32}, 32], got {tuple(w.shape)} {w.dtype}")
    nb = r // 32
    dev = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if pack_u8:
        code = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, (nb + 7) // 8, 1024]), ttnn.float32,
                                              ttnn.ROW_MAJOR_LAYOUT, dev, mc)
        p = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, (nb + 1) // 2, 1024]), ttnn.float32,
                                           ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    else:
        code = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
        p = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    gx, _, nc, crs = _grid(dev)

    l1_reserved = 0
    x_mc = x.memory_config()
    if x_mc.buffer_type == ttnn.BufferType.L1:
        if x.is_sharded() and x_mc.shard_spec is not None:
            sh_r, sh_c = int(x_mc.shard_spec.shape[0]), int(x_mc.shard_spec.shape[1])
            l1_reserved += ((sh_r + 31) // 32) * ((sh_c + 31) // 32) * TB16
        else:
            l1_reserved += ((nb * ci + nc - 1) // nc) * TB16
    if mc.buffer_type == ttnn.BufferType.L1:
        out_pages = (((nb + 7) // 8) + ((nb + 1) // 2)) if pack_u8 else (2 * nb)
        l1_reserved += ((out_pages + nc - 1) // nc) * TB32

    half_tile, ct, rt, macro_rt, x_slots, p_batch, one_blk, tb_w, tb_lg = _plan_occ_head_post(
        nb, ci, classes, z_valid, pack_u8, w_bf16, l1_reserved_bytes=l1_reserved)
    tile_h = ttnn.TileDescriptor(32, 16, False) if half_tile else None
    w_dtype = ttnn.bfloat16 if w_bf16 else ttnn.float32
    fid = _bf16_fid(dev) if w_bf16 else _bf16_fp32_fid(dev)

    CB_X, CB_W, CB_ONE, CB_LG, CB_CPACK, CB_CODE, CB_P = 0, 1, 2, 3, 4, 16, 17
    cbs = [
        _cb(crs, CB_X, x_slots * rt * ci, ttnn.bfloat16, TB16),
        _cb(crs, CB_W, wt, w_dtype, tb_w, tile=tile_h),
        _cb(crs, CB_ONE, one_blk, ttnn.bfloat16, TB16),
        _cb(crs, CB_LG, macro_rt * classes, ttnn.float32, tb_lg, tile=tile_h),
        _cb(crs, CB_CODE, 2 * p_batch, ttnn.float32, tb_lg, tile=tile_h),
        _cb(crs, CB_P, 2 * p_batch, ttnn.float32, tb_lg, tile=tile_h),
    ]
    if pack_u8:
        cbs.append(_cb(crs, CB_CPACK, 2, ttnn.float32, 4160))
    elif half_tile:
        cbs.append(_cb(crs, CB_CPACK, 1, ttnn.float32, 1088))
    ks = [
        _kernel(crs, "ohp_reader.cpp",
                [nb, ci, wt, nc, gx, rt, half_tile, int(w_bf16), CB_X, CB_W, CB_ONE] + _acc(x) + _acc(w),
                [x.buffer_address(), w.buffer_address()], ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "ohp_writer.cpp",
                [nb, nc, gx, int(pack_u8), half_tile, p_batch, CB_CODE, CB_P, CB_CPACK] + _acc(code) + _acc(p),
                [code.buffer_address(), p.buffer_address()], ttnn.WriterConfigDescriptor()),
        _kernel(crs, "ohp_compute.cpp",
                [nb, ci, classes, wt, nc, gx, rt, ct, macro_rt, half_tile, int(pack_u8),
                 CB_X, CB_W, CB_ONE, CB_LG, CB_CODE, CB_P], [],
                _compute_config(fp32_cbs=(CB_LG,), full_sync=True, fidelity=fid)),
    ]
    ttnn.generic_op([x, w, code, p], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return code, p


def lane_argmax(a: Any, b: Any, memory_config: Any = None) -> Any:
    """fp32 TILE ``[1, 1, R, 32]`` lane logits ``a + b`` -> fp32 TILE ``[1, 1, 1, R]``: per cell the lowest index of
    the maximum of its 32 channels (``residual_add`` + :func:`tt.model.channel_argmax`); the sum is the SFPU fp32 add,
    the argmax exact (order-preserving integer compares on the writer)."""
    import ttnn

    r = int(a.shape[-2])
    for t in (a, b):
        if tuple(t.shape)[-2:] != (r, 32) or t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"lane_argmax: fp32 TILE [R, 32] twice, got {tuple(t.shape)} {t.dtype} {t.layout}")
    if r % 32:
        raise ValueError(f"lane_argmax: {r} rows is not a multiple of 32")
    nb = r // 32
    dev = a.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, r]), ttnn.float32, ttnn.TILE_LAYOUT, dev,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    gx, _, nc, crs = _grid(dev)
    CB_A, CB_B, CB_X, CB_O, CB_X2, CB_HR = 0, 1, 16, 17, 18, 19
    cbs = [_cb(crs, CB_A, 2, ttnn.float32, TB32), _cb(crs, CB_B, 2, ttnn.float32, TB32),
           _cb(crs, CB_X, 2, ttnn.float32, TB32), _cb(crs, CB_O, 1, ttnn.float32, 128),
           _cb(crs, CB_X2, 2, ttnn.float32, TB32), _cb(crs, CB_HR, 2, ttnn.float32, 64)]
    ks = [_kernel(crs, "lane_reader.cpp", [nb, nc, gx, CB_A, CB_B, CB_X2, CB_HR] + _acc(a) + _acc(b),
                  [a.buffer_address(), b.buffer_address()], ttnn.ReaderConfigDescriptor()),
          _kernel(crs, "lane_writer.cpp", [nb, nc, gx, CB_X, CB_O, CB_HR] + _acc(out), [out.buffer_address()],
                  ttnn.WriterConfigDescriptor()),
          _kernel(crs, "lane_compute.cpp", [nb, nc, gx, CB_A, CB_B, CB_X, CB_X2], [],
                  _compute_config(fp32_cbs=(CB_A, CB_B)))]
    ttnn.generic_op([a, b, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def lane_head_weights(w_a, b_a, w_s, b_s) -> "np.ndarray":
    """Fused ``lane.2(a13) + seg_o(s)`` fp32 weight matrix ``[(9 * (ci_a + ci_s) + 1) * 32, 32]`` for :func:`lane_head`:
    for each 3x3 tap ``(dy, dx)``, ``ci_a`` tile rows of ``w_a`` (channels past ``C_a`` zero-padded) followed by
    ``ci_s`` tile rows of ``w_s``; then one 32-row bias block with row 0 = ``b_a + b_s``."""
    import numpy as np

    wa = np.asarray(w_a, np.float32)
    ws = np.asarray(w_s, np.float32)
    co, ca, kh, kw = wa.shape
    co2, cs, kh2, kw2 = ws.shape
    if (kh, kw) != (3, 3) or (kh2, kw2) != (3, 3) or co != co2 or co > 16:
        raise ValueError(f"lane_head_weights: expected matching 3x3 convs with Cout <= 16, got {wa.shape} / {ws.shape}")
    cia, cis = (ca + 31) // 32, (cs + 31) // 32
    ci = cia + cis
    m = np.zeros(((9 * ci + 1) * 32, 32), np.float32)
    for dy in range(3):
        for dx in range(3):
            t = dy * 3 + dx
            m[t * ci * 32:t * ci * 32 + ca, :co] = wa[:, :, dy, dx].T
            m[(t * ci + cia) * 32:(t * ci + cia) * 32 + cs, :co] = ws[:, :, dy, dx].T
    m[9 * ci * 32, :co] = np.asarray(b_a, np.float32) + np.asarray(b_s, np.float32)
    return m


def lane_head(a: Any, s: Any, w: Any, height: int, width: int, c_valid: int = 9,
              memory_config: Any = None, pack_u8: bool = False) -> Any:
    """Fused ``argmax_{c < c_valid}(lane.2(a) + seg_o(s))`` as one kernel (``lh_{reader,compute,writer}.cpp``):
    ``a`` bf16 TILE ``[1, 1, H*W, Ca]``, ``s`` bf16 TILE ``[1, 1, H*W, Cs]``, ``w`` = :func:`lane_head_weights`
    fp32 TILE -> fp32 TILE ``[1, 1, 1, H*W]`` (``pack_u8=False``) or pack_outputs-aligned fp32 ROW_MAJOR
    ``[1, 1, ceil(H * stride_b / 4096), 1024]`` with packed uint8 rows of stride ``ceil(W/64)*64`` B (``pack_u8=True``)."""
    import ttnn

    h, wd = int(height), int(width)
    if h % 4 or wd % 2 or (4 * wd) % 16 or (h * wd) % 32 or not 1 <= c_valid <= 16:
        raise ValueError(f"lane_head: invalid geometry H={h} W={wd} c_valid={c_valid}")
    ca, cs = int(a.shape[-1]), int(s.shape[-1])
    cia, cis = (ca + 31) // 32, (cs + 31) // 32
    ci = cia + cis
    wt = 9 * ci + 1
    if (a.dtype != ttnn.bfloat16 or a.layout != ttnn.TILE_LAYOUT or tuple(a.shape)[-2:] != (h * wd, ca)
            or s.dtype != ttnn.bfloat16 or s.layout != ttnn.TILE_LAYOUT or tuple(s.shape)[-2:] != (h * wd, cs)):
        raise ValueError(f"lane_head: expected bf16 TILE [{h * wd}, C], got {tuple(a.shape)} / {tuple(s.shape)}")
    if w.dtype != ttnn.float32 or w.layout != ttnn.TILE_LAYOUT or tuple(w.shape)[-2:] != (wt * 32, 32):
        raise ValueError(f"lane_head: expected fp32 TILE [{wt * 32}, 32], got {tuple(w.shape)} {w.dtype}")
    ct = (wd + 31) // 32
    rb = h // 4
    tt = (h * wd) // 32
    dev = a.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    stride_b = ((wd + 63) // 64) * 64
    if pack_u8:
        pages = (h * stride_b + 4095) // 4096
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, pages, 1024]), ttnn.float32,
                                             ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, h * wd]), ttnn.float32,
                                             ttnn.TILE_LAYOUT, dev, mc)
    gx, _, nc, crs = _grid(dev)
    CB_W, CB_ONE, CB_E, CB_ST, CB_O, CB_X0, CB_OUT = 0, 1, 2, 3, 4, 8, 16
    max_b = (rb + nc - 1) // nc
    raw_o = max_b * 4 * stride_b if pack_u8 else max_b * 4 * wd * 4
    o_bytes = ((raw_o + 127) // 64) * 64
    # Full-sync DEST holds 8 fp32 tiles; CB_W and CB_OUT use 32x16 tiles (2 faces = 2048 B, 2x faster FPU matmul)
    tb32_h = TB32 // 2
    t32x16 = ttnn.TileDescriptor(32, 16, False)
    for rt in (8, 4, 2, 1):
        if ct % rt:
            continue
        rowt = 3 * ci * rt
        one_blk = (rt - 1) * 3 * ci + 1
        l1_b = (wt + 2 * rt) * tb32_h + (one_blk + 2 + 2 * ci * (rt + 1) + 1 + 4 * rowt) * TB16 + o_bytes
        if l1_b <= 1280 * 1024 or rt == 1:
            break
    cbs = [
        _cb(crs, CB_W, wt, ttnn.float32, tb32_h, tile=t32x16),
        _cb(crs, CB_ONE, one_blk, ttnn.bfloat16, TB16),
        _cb(crs, CB_E, 2, ttnn.bfloat16, TB16),
        _cb(crs, CB_ST, 2 * ci * (rt + 1) + 1, ttnn.bfloat16, TB16),
        _cb(crs, CB_O, 1, ttnn.float32, o_bytes),
        _cb(crs, CB_OUT, 2 * rt, ttnn.float32, tb32_h, tile=t32x16),
    ] + [_cb(crs, CB_X0 + k, rowt, ttnn.bfloat16, TB16) for k in range(4)]
    ks = [
        _kernel(crs, "lh_reader.cpp",
                [rb, nc, gx, h, wd, ct, rt, cia, cis, ca, wt, tt, CB_W, CB_X0, CB_ONE, CB_E, CB_ST]
                + _acc(a) + _acc(s) + _acc(w),
                [a.buffer_address(), s.buffer_address(), w.buffer_address()],
                ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "lh_writer.cpp",
                [rb, nc, gx, h, wd, ct, rt, c_valid, CB_OUT, CB_O, int(pack_u8)] + _acc(out),
                [out.buffer_address()],
                ttnn.WriterConfigDescriptor()),
        _kernel(crs, "lh_compute.cpp",
                [rb, nc, gx, h, ct, rt, ci, wt, c_valid, int(pack_u8), CB_W, CB_X0, CB_ONE, CB_OUT],
                [],
                _compute_config(full_sync=True, fidelity=_bf16_fp32_fid(dev))),
    ]
    ttnn.generic_op([a, s, w, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def upsample_index(batch: int, height: int, width: int, scale: int = 2) -> "np.ndarray":
    """Source row of every output row of a nearest ``scale``x up-sampling of NHWC rows, as the kernel's ``[NB, 32]``
    uint32 pages (``src = n H W + (i // s) W + (j // s)``)."""
    import numpy as np

    n = np.arange(batch)[:, None, None]
    i = np.arange(height * scale)[None, :, None] // scale
    j = np.arange(width * scale)[None, None, :] // scale
    src = (n * height * width + i * width + j).reshape(-1).astype(np.uint32)
    if src.size % 32:
        raise ValueError(f"upsample_index: {src.size} output rows is not a multiple of 32")
    return np.ascontiguousarray(src.reshape(-1, 32))


def strided_index(batch: int, height: int, width: int, stride: int = 2) -> "np.ndarray":
    """Source row of every output row of a ``stride`` subsampling of NHWC rows (a 1x1 / stride-s / pad-0 conv's
    input pixels: ``src = (n H + s i) W + s j``), as :func:`gather_add`'s ``[NB, 32]`` uint32 pages."""
    import numpy as np

    ho, wo = (height - 1) // stride + 1, (width - 1) // stride + 1
    n = np.arange(batch)[:, None, None]
    i = np.arange(ho)[None, :, None] * stride
    j = np.arange(wo)[None, None, :] * stride
    src = ((n * height + i) * width + j).reshape(-1).astype(np.uint32)
    if src.size % 32:
        raise ValueError(f"strided_index: {src.size} output rows is not a multiple of 32")
    return np.ascontiguousarray(src.reshape(-1, 32))


def gather_mm_weights(w, b) -> "np.ndarray":
    """:func:`gather_add`'s ``h`` mode weight tiles: ``w`` ``[C, Ch]`` (out x in, a 1x1 conv on h), ``b`` -> the
    ``[(KH + 1 + TW) * TW * 32, 32]`` stack of tiles (k, n) at k * TW + n: h rows (Ch padded to KH * 32), the bias row,
    then the identity that adds the gathered x (C padded to TW * 32)."""
    import numpy as np

    w = np.asarray(w, np.float32)
    c, ch = w.shape
    tw, kh = (c + 31) // 32, (ch + 31) // 32
    m = np.zeros(((kh + 1 + tw) * 32, tw * 32), np.float32)
    m[:ch, :c] = w.T
    m[kh * 32, :c] = np.asarray(b, np.float32)
    m[(kh + 1) * 32:(kh + 1) * 32 + c, :c] = np.eye(c, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([m[k * 32:(k + 1) * 32, n * 32:(n + 1) * 32]
                                                for k in range(kh + 1 + tw) for n in range(tw)], 0))


def gather_add(x: Any, idx: Any, z: Any = None, channels: int = 0, memory_config: Any = None, h: Any = None,
               w: Any = None) -> Any:
    """``out[r] = x[idx[r]] (+ z[r])``: ``x`` bf16 ROW_MAJOR ``[1, 1, R_in, C]``, ``idx`` uint32 ROW_MAJOR
    ``[NB, 32]``, ``z`` bf16 TILE ``[1, 1, NB * 32, C]`` or None -> bf16 TILE ``[1, 1, NB * 32, C]`` (the row gather
    of an up-sampling, the tilize and the residual add as one kernel). With ``h`` (bf16 TILE ``[1, 1, NB * 32, Ch]``)
    and ``w`` (:func:`gather_mm_weights` as bf16 TILE) the added term is the 1x1 conv ``h W + b`` computed in the same
    kernel (fp32 DEST, one bf16 rounding) instead of a z read from DRAM."""
    import ttnn

    c = int(x.shape[-1])
    if x.layout != ttnn.ROW_MAJOR_LAYOUT or x.dtype != ttnn.bfloat16:
        raise ValueError(f"gather_add: x bf16 ROW_MAJOR, got {x.dtype} {x.layout}")
    if idx.dtype != ttnn.uint32 or int(idx.shape[-1]) != 32:
        raise ValueError(f"gather_add: idx uint32 [NB, 32], got {tuple(idx.shape)} {idx.dtype}")
    nb = int(idx.shape[-2])
    cp = (c + 31) // 32 * 32
    tw = cp // 32
    if z is not None and (tuple(z.shape)[-2:] != (nb * 32, c) or z.dtype != ttnn.bfloat16
                          or z.layout != ttnn.TILE_LAYOUT):
        raise ValueError(f"gather_add: z bf16 TILE [{nb * 32}, {c}], got {tuple(z.shape)} {z.dtype} {z.layout}")
    has_mm = h is not None
    if has_mm and (z is not None or w is None or int(h.shape[-2]) != nb * 32 or h.dtype != ttnn.bfloat16
                   or h.layout != ttnn.TILE_LAYOUT):
        raise ValueError(f"gather_add: h bf16 TILE [{nb * 32}, Ch] with w and no z, got {tuple(h.shape)}")
    kh = (int(h.shape[-1]) + 31) // 32 if has_mm else 0
    wt = (kh + 1 + tw) * tw if has_mm else 1
    if has_mm and int(w.shape[-2]) != wt * 32:
        raise ValueError(f"gather_add: w [{wt * 32}, 32] tiles, got {tuple(w.shape)}")
    dev = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nb * 32, c]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    gx, _, nc, crs = _grid(dev)
    CB_RM, CB_Z, CB_S, CB_X, CB_W, CB_ONE, CB_OUT = 0, 1, 2, 3, 4, 5, 16
    has_z = 1 if z is not None else 0
    zt = kh if has_mm else tw
    zz = h if has_mm else (z if z is not None else out)
    ww = w if has_mm else out
    cbs = [_cb(crs, CB_RM, 2 * tw, ttnn.bfloat16, TB16), _cb(crs, CB_Z, 2 * zt, ttnn.bfloat16, TB16),
           _cb(crs, CB_S, 1, ttnn.uint32, 128), _cb(crs, CB_X, tw, ttnn.bfloat16, TB16),
           _cb(crs, CB_OUT, 2 * tw, ttnn.bfloat16, TB16)]
    if has_mm:
        cbs += [_cb(crs, CB_W, wt, ttnn.bfloat16, TB16), _cb(crs, CB_ONE, 1, ttnn.bfloat16, TB16)]
    zread = 1 if (has_z or has_mm) else 0
    ks = [_kernel(crs, "ga_reader.cpp", [nb, c, nc, gx, CB_RM, CB_Z, CB_S, zread, cp, int(has_mm), zt, wt, CB_W,
                                         CB_ONE] + _acc(x) + _acc(idx) + _acc(zz) + _acc(ww),
                  [x.buffer_address(), idx.buffer_address(), zz.buffer_address(), ww.buffer_address()],
                  ttnn.ReaderConfigDescriptor()),
          _kernel(crs, "ga_writer.cpp", [nb, tw, nc, gx, CB_OUT] + _acc(out), [out.buffer_address()],
                  ttnn.WriterConfigDescriptor()),
          _kernel(crs, "ga_compute.cpp", [nb, tw, nc, gx, CB_RM, CB_Z, CB_X, CB_OUT, has_z, int(has_mm), zt, wt, CB_W,
                                          CB_ONE], [], _compute_config(fidelity=_bf16_fid(dev)))]
    io = [x, idx, zz, out] + ([w] if has_mm else [])
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


_U2_EYE: dict = {}


def up2_tile(x: Any, batch: int, height: int, width: int, z: Any = None, h: Any = None, w: Any = None,
             memory_config: Any = None, out_height: Optional[int] = None) -> Any:
    """Nearest 2x up-sampling of a bf16 TILE ``[1, 1, N H W, C]`` map (NHWC rows, any W) -> bf16 TILE ``[1, 1, N HO
    2W, C]`` with ``HO in {2H, 2H - 1}`` (exact ONNX asymmetric nearest resize: ``floor(i * H / (2H - 1)) == i // 2``
    for all ``i < 2H - 1``) (+ ``z``, bf16 TILE ``[N HO 2W, C]``, or + the 1x1 conv ``h W + b`` of ``h`` bf16 TILE
    ``[N HO 2W, Ch]`` with ``w`` = :func:`gather_mm_weights`), as one kernel on the TILE maps (no row-major copy, no
    index table)."""
    import numpy as np
    import torch
    import ttnn

    n, hi, wi = batch, height, width
    ho = 2 * hi if out_height is None else int(out_height)
    wo = 2 * wi
    if ho not in (2 * hi, 2 * hi - 1) or ho <= 0:
        raise ValueError(f"up2_tile: out_height must be 2*H or 2*H-1, got {ho} for H={hi}")
    c = int(x.shape[-1])
    ci = (c + 31) // 32
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or int(x.shape[-2]) != n * hi * wi:
        raise ValueError(f"up2_tile: x bf16 TILE [{n * hi * wi}, C], got {tuple(x.shape)} {x.dtype} {x.layout}")
    ro = n * ho * wo
    if ro % 32 or ci * 1 > 8:
        raise ValueError(f"up2_tile: {ro} output rows (a multiple of 32), C <= 256")
    mode, cz = 0, 0
    if z is not None:
        if h is not None or tuple(z.shape)[-2:] != (ro, c) or z.dtype != ttnn.bfloat16 or z.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"up2_tile: z bf16 TILE [{ro}, {c}], got {tuple(z.shape)}")
        mode, cz = 1, ci
    elif h is not None:
        if w is None or int(h.shape[-2]) != ro or h.dtype != ttnn.bfloat16 or h.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"up2_tile: h bf16 TILE [{ro}, Ch] with w, got {tuple(h.shape)}")
        mode, cz = 2, (int(h.shape[-1]) + 31) // 32
        if int(w.shape[-2]) < (cz + 1) * ci * 32:
            raise ValueError(f"up2_tile: w >= {(cz + 1) * ci * 32} rows of tiles, got {tuple(w.shape)}")
    dev = x.device()
    if mode == 1:
        key = (id(dev), ci)
        if key not in _U2_EYE:
            e = np.eye(ci * 32, dtype=np.float32)
            t = np.concatenate([e[k * 32:(k + 1) * 32, m * 32:(m + 1) * 32] for k in range(ci) for m in range(ci)], 0)
            _U2_EYE[key] = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(t)).to(torch.bfloat16)[None, None],
                                           dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = _U2_EYE[key]
    wt = ci * ci if mode == 1 else ((cz + 1) * ci if mode == 2 else 1)
    ct = (wo + 31) // 32
    rt = min(8 // ci, ct)
    g_cnt = (ct + rt - 1) // rt
    units = n * hi * g_cnt
    nxs = (16 * rt + 30) // 32 + 1
    d_step = math.gcd(wi, 16)
    d_shift = d_step.bit_length() - 1
    d_tiles = 2 * (32 >> d_shift)
    one_blk = (rt - 1) * cz + 1 if mode == 2 else 1
    aligned_wo = (wo % 32) == 0
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ro, c]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    gx, _, nc, crs = _grid(dev)
    CB_D, CB_X, CB_XC, CB_Z, CB_ST, CB_W, CB_ONE, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 16
    cbs = [_cb(crs, CB_D, d_tiles, ttnn.bfloat16, TB16), _cb(crs, CB_X, 2 * nxs * ci, ttnn.bfloat16, TB16),
           _cb(crs, CB_XC, ci, ttnn.bfloat16, TB16), _cb(crs, CB_OUT, 2 * rt * ci, ttnn.bfloat16, TB16)]
    if mode:
        st_tiles = 1 if aligned_wo else 2 * (rt + 1) * cz + 1
        cbs += [_cb(crs, CB_Z, 2 * rt * cz, ttnn.bfloat16, TB16),
                _cb(crs, CB_ST, st_tiles, ttnn.bfloat16, TB16), _cb(crs, CB_W, wt, ttnn.bfloat16, TB16)]
    if mode == 2:
        cbs.append(_cb(crs, CB_ONE, one_blk, ttnn.bfloat16, TB16))
    zz = z if mode == 1 else (h if mode == 2 else out)
    ww = w if mode else out
    tty = (n * hi * wi + 31) // 32
    ks = [_kernel(crs, "u2_reader.cpp", [units, nc, gx, hi, wi, ho, ci, ct, rt, mode, cz, tty, ro // 32, CB_D, CB_X,
                                         CB_XC, CB_Z, CB_ST, CB_W, wt, CB_ONE, one_blk, (n * hi * wi) % 32, d_shift]
                  + _acc(x) + _acc(zz) + _acc(ww),
                  [x.buffer_address(), zz.buffer_address(), ww.buffer_address()], ttnn.ReaderConfigDescriptor()),
          _kernel(crs, "u2_writer.cpp", [units, nc, gx, hi, wi, ho, ci, ct, rt, mode, CB_OUT] + _acc(out),
                  [out.buffer_address()], ttnn.WriterConfigDescriptor()),
          _kernel(crs, "u2_compute.cpp", [units, nc, gx, hi, wi, ho, ci, ct, rt, mode, cz, CB_D, CB_X, CB_Z, CB_W, wt,
                                          CB_ONE, one_blk, CB_OUT, d_shift], [],
                  _compute_config(full_sync=rt * ci > 4, fidelity=_bf16_fid(dev)))]
    io = [x, zz, ww, out]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def polar(ctx: Any, prob: Any, batch: int, height: int, width: int, memory_config: Any = None) -> Any:
    """The polar stage (:meth:`tt.model.TtMeteor2.polar`) as one kernel: ``ctx`` / ``prob`` bf16 TILE
    ``[1, 1, N * H * W, 64]`` (NHWC rows; context channels / depth bins) -> bf16 ROW_MAJOR ``[N, 64 bins, W, 64]``,
    ``out[n, b, w, :] = sum_h prob[n, h, w, b] * ctx[n, h, w, :]`` (HiFi4, fp32 accumulation, one bf16 rounding)
    without the two permutes, the transpose and the layout changes."""
    import ttnn

    n, h, w = batch, height, width
    for t in (ctx, prob):
        if tuple(t.shape)[-2:] != (n * h * w, 64) or t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"polar: bf16 TILE [{n * h * w}, 64] twice, got {tuple(t.shape)} {t.dtype} {t.layout}")
    if w % 32:
        raise ValueError(f"polar: width {w} is not a multiple of 32")
    wb = w // 32
    kch = (h + 31) // 32
    items = n * wb * 2
    dev = ctx.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n, 64, w, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev,
                                         memory_config or ttnn.L1_MEMORY_CONFIG)
    gx, _, nc, crs = _grid(dev)
    CB_SCR, CB_PS, CB_CS, CB_PT, CB_PTT, CB_CT, CB_OUT = 0, 1, 2, 3, 4, 5, 16
    cbs = [_cb(crs, CB_SCR, h * 4, ttnn.bfloat16, 1024), _cb(crs, CB_PS, 4, ttnn.bfloat16, TB16),
           _cb(crs, CB_CS, 4, ttnn.bfloat16, TB16), _cb(crs, CB_PT, 2, ttnn.bfloat16, TB16),
           _cb(crs, CB_PTT, 2 * kch, ttnn.bfloat16, TB16), _cb(crs, CB_CT, 2 * kch, ttnn.bfloat16, TB16),
           _cb(crs, CB_OUT, 8, ttnn.bfloat16, TB16)]
    ks = [_kernel(crs, "polar_reader.cpp", [items, h, wb, nc, gx, CB_SCR, CB_PS, CB_CS, kch] + _acc(prob) + _acc(ctx),
                  [prob.buffer_address(), ctx.buffer_address()], ttnn.ReaderConfigDescriptor()),
          _kernel(crs, "polar_writer.cpp", [items, w, wb, nc, gx, CB_OUT] + _acc(out), [out.buffer_address()],
                  ttnn.WriterConfigDescriptor()),
          _kernel(crs, "polar_compute.cpp", [items, nc, gx, CB_PS, CB_CS, CB_PT, CB_PTT, CB_CT, CB_OUT, kch], [],
                  _compute_config(fidelity=_bf16_fid(dev)))]
    ttnn.generic_op([prob, ctx, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def rm_blocks(rows: int, channels: int) -> List[int]:
    """The row-major block layout of :func:`polar_rm`'s inputs: ``[1, 1, rows / 32, 32 * channels]`` (one page = the
    32 pixels of a TILE row block, NHWC order kept)."""
    return [1, 1, rows // 32, 32 * channels]


def polar_rm(ctx: Any, prob: Any, batch: int, height: int, width: int, memory_config: Any = None) -> Any:
    """:func:`polar` on row-major inputs (``ctx`` / ``prob`` bf16 ROW_MAJOR :func:`rm_blocks` ``(N H W, 64)``, as
    :func:`conv3x3` / :func:`pointwise_softmax` write them with ``rm=True``) -> bf16 ROW_MAJOR ``[N, 64 bins, W, 64]``,
    the same products: per (camera, group of 4 columns) the columns' rows are read 512 B at a time, tilized with the
    4 columns side by side (one tile pair per column), P transposed, ``out = sum_h P^T C`` in fp32 DEST at HiFi4
    (matmul_block), one bf16 rounding, packed row-major. No 32 B copies; 576 items over the cores."""
    import ttnn

    n, h, w = batch, height, width
    shp = rm_blocks(n * h * w, 64)
    for t in (ctx, prob):
        if list(t.shape) != shp or t.dtype != ttnn.bfloat16 or t.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError(f"polar_rm: bf16 ROW_MAJOR {shp} twice, got {tuple(t.shape)} {t.dtype} {t.layout}")
    if w % 32:
        raise ValueError(f"polar_rm: width {w} is not a multiple of 32")
    wb = w // 32
    kch = (h + 31) // 32
    items = n * wb * 8
    dev = ctx.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n, 64, w, 64]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev,
                                         memory_config or ttnn.L1_MEMORY_CONFIG)
    gx, _, nc, crs = _grid(dev)
    CB_IP, CB_IC, CB_PT, CB_PTT, CB_CT, CB_OUT = 0, 1, 2, 3, 4, 16
    # Dual-NOC DRAM split (BRISC reads prob -> CB_IP, NCRISC reads ctx -> CB_IC + drains CB_OUT -> L1) + 3-phase
    # batched TRISC (CB_PT = 8*kch, CB_OUT = 16 tiles -> 192 tiles = 384 KiB <= 473.9 KiB with polar in L1).
    cbs = [_cb(crs, CB_IP, 16, ttnn.bfloat16, TB16), _cb(crs, CB_IC, 16, ttnn.bfloat16, TB16),
           _cb(crs, CB_PT, 8 * kch, ttnn.bfloat16, TB16), _cb(crs, CB_PTT, 8 * kch, ttnn.bfloat16, TB16),
           _cb(crs, CB_CT, 8 * kch, ttnn.bfloat16, TB16), _cb(crs, CB_OUT, 16, ttnn.bfloat16, TB16)]
    ks = [_kernel(crs, "pr_reader.cpp", [items, h, wb, nc, gx, CB_IP, kch] + _acc(prob),
                  [prob.buffer_address()], ttnn.ReaderConfigDescriptor()),
          _kernel(crs, "pr_writer.cpp", [items, h, w, wb, nc, gx, CB_IC, CB_OUT, kch] + _acc(ctx) + _acc(out),
                  [ctx.buffer_address(), out.buffer_address()], ttnn.WriterConfigDescriptor()),
          _kernel(crs, "pr_compute.cpp", [items, nc, gx, CB_IP, CB_IC, CB_PT, CB_PTT, CB_CT, CB_OUT, kch], [],
                  _compute_config(fidelity=_bf16_fid(dev)))]
    ttnn.generic_op([prob, ctx, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


STEM_BIG = 2.0 ** 20       # the mask weight: the conv at x = -1 (pool column 0's left neighbour) never wins the max


def _stem_col(o, p):
    """Weight-matrix column of output channel ``o`` at position ``p`` (0: x = 2 j - 1, 1: 2 j, 2: 2 j + 1):
    position-major (tiles 2*p, 2*p+1 hold channels 0..31 and 32..63 at position p)."""
    return p * 64 + o


def stem_weights(weight, bias) -> "np.ndarray":
    """The stem conv (``[64, 12, 4, 4]`` OIHW on the space-to-depth input, stride 1, no padding) and its bias as a
    56-tile ``[56 * 32, 32]`` float32 stack (14 tiles per dy: k=0 has 6 tiles, k=1 has 6 tiles, k=2 only hits p=2
    so 2 tiles instead of 6 -> -22.2% matmul tiles). Identical for both ``uint8`` and ``bf16`` inputs."""
    import numpy as np

    weight = np.asarray(weight, np.float32)
    bias = np.asarray(bias, np.float32)
    o, cin, kh, kw = weight.shape
    if (o, cin, kh, kw) != (64, 12, 4, 4) or bias.shape != (64,):
        raise ValueError(f"stem_weights: [64, 12, 4, 4] + [64], got {weight.shape} + {bias.shape}")
    m = np.zeros((4, 96, 192), np.float32)
    oc = np.arange(64)
    for dy in range(4):
        for p in range(3):
            for s in range(6):
                dx = s - p
                if 0 <= dx <= 3:
                    m[dy, 4 + 12 * s:16 + 12 * s, _stem_col(oc, p)] = weight[:, :, dy, dx]   # advanced dims first: [o, c]
    for p in range(3):
        m[0, 0, _stem_col(oc, p)] = bias
    m[0, 1, _stem_col(oc, 0)] = -STEM_BIG
    tiles = []
    for dy in range(4):
        for k in (0, 1):
            for c in range(6):
                tiles.append(m[dy, k * 32:(k + 1) * 32, c * 32:(c + 1) * 32])
        for c in (4, 5):  # k=2 (slots 64..75, pixel s=5) only contributes to p=2; tiles 0..3 are identically zero
            tiles.append(m[dy, 64:96, c * 32:(c + 1) * 32])
    return np.ascontiguousarray(np.concatenate(tiles, 0))


def stem(x: Any, w: Any, batch: int, height: int, width: int, fidelity: str = "auto",
         memory_config: Any = None) -> Any:
    """The image stem as one kernel: ``maxpool 3x3 / s2 / p1 (relu(conv 4x4 (x) + b))`` on the space-to-depth input
    ``x`` (uint8 or bf16 ROW_MAJOR ``[1, 1, N * H, W * 12]``, one page per image row) with ``w`` =
    :func:`stem_weights` as bf16 TILE ``[1, 1, 56 * 32, 32]`` -> bf16 TILE ``[1, 1, N * OH * OW, 64]``
    (NHWC rows; OH = (H - 3) / 2, OW = (W - 3) / 2)."""
    import ttnn

    n, h, wd = batch, height, width
    ch, cw = h - 3, wd - 3
    oh, ow = ch // 2, cw // 2
    if ch % 2 or cw % 64:
        raise ValueError(f"stem: the conv map {ch} x {cw} must have an even height and a width of 64 k")
    u8 = x.dtype == ttnn.uint8
    if tuple(x.shape)[-2:] != (n * h, wd * 12) or (not u8 and x.dtype != ttnn.bfloat16) \
            or x.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"stem: x uint8|bf16 ROW_MAJOR [{n * h}, {wd * 12}], got {tuple(x.shape)} {x.dtype} {x.layout}")
    wt = 56
    if tuple(w.shape)[-2:] != (wt * 32, 32) or w.dtype != ttnn.bfloat16 or w.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"stem: w bf16 TILE [{wt * 32}, 32], got {tuple(w.shape)} {w.dtype} {w.layout}")
    ct = ow // 32
    units = n * ct * oh
    chunk_p = 8
    rm_ring = 20
    rm_tiles = 3
    rm_dt = ttnn.uint8 if u8 else ttnn.bfloat16
    rm_page = 1024 if u8 else TB16
    t_rows_per_cb = (2 * chunk_p + 4 + 3) // 4   # 5 rows (15 tiles) per round-robin CB
    h_tiles = 2 * (2 * chunk_p + 2)              # 36 bf16 tiles (even, >= 34)
    dev = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, n * oh * ow, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    gx, _, nc, crs = _grid(dev)
    CB_RM, CB_W, CB_X, CB_T0, CB_H, CB_OUT = 0, 1, 2, 3, 8, 16
    cbs = [
        _cb(crs, CB_RM, rm_ring * rm_tiles, rm_dt, rm_page),
        _cb(crs, CB_W, wt, ttnn.bfloat16, TB16),
        _cb(crs, CB_X, 3 if u8 else 2, ttnn.bfloat16, TB16),
    ]
    cbs += [_cb(crs, CB_T0 + k, t_rows_per_cb * 3, ttnn.bfloat16, TB16) for k in range(4)]
    cbs += [_cb(crs, CB_H, h_tiles, ttnn.bfloat16, TB16), _cb(crs, CB_OUT, 8, ttnn.bfloat16, TB16)]
    ks = [
        _kernel(crs, "stem_reader.cpp",
                [units, nc, gx, h, wd, oh, ct, CB_W, CB_RM, CB_X, wt, int(u8), rm_ring] + _acc(x) + _acc(w),
                [x.buffer_address(), w.buffer_address()], ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "stem_writer.cpp", [units, nc, gx, oh, ct, CB_OUT] + _acc(out), [out.buffer_address()],
                ttnn.WriterConfigDescriptor()),
        _kernel(crs, "stem_compute.cpp",
                [units, nc, gx, oh, ct, CB_RM, CB_W, CB_T0, CB_H, CB_OUT, wt, int(u8), chunk_p], [],
                _compute_config(full_sync=True, fidelity=_bf16_fid(dev, fidelity))),
    ]
    ttnn.generic_op([x, w, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def conv3x3_weights(weight, bias, residual: bool = False) -> "np.ndarray":
    """A 3x3 / stride 1 / pad 1 conv (``[Cout, Cin, 3, 3]`` OIHW + ``[Cout]``) as :func:`conv3x3`'s float32 matrix
    ``[(9 Ci + 1 (+ Co)) * 32, Co * 32]`` (Ci, Co = channel tiles, ceil(C / 32): channels past Cin / Cout, the TILE
    padding of e.g. 48-channel maps, get zero rows / columns): row (dy * 3 + dx) * Ci * 32 + c = W[:, c, dy, dx], then
    a 32-row bias block (row 0 = bias; the kernel multiplies it by a tile whose column 0 is 1) and, with ``residual``,
    the identity on the Cout channels (the residual tiles are added through it, exactly)."""
    import numpy as np

    weight = np.asarray(weight, np.float32)
    co, cin, kh, kw = weight.shape
    if (kh, kw) != (3, 3):
        raise ValueError(f"conv3x3_weights: [Cout, Cin, 3, 3], got {weight.shape}")
    cip, cop = (cin + 31) // 32 * 32, (co + 31) // 32 * 32
    rows = 9 * cip + 32 + (cop if residual else 0)
    m = np.zeros((rows, cop), np.float32)
    t = weight.transpose(2, 3, 1, 0).reshape(9, cin, co)                  # (dy, dx), c, o
    for k in range(9):
        m[k * cip:k * cip + cin, :co] = t[k]
    if bias is not None:
        m[9 * cip, :co] = np.asarray(bias, np.float32)
    if residual:
        m[9 * cip + 32:9 * cip + 32 + co, :co] = np.eye(co, dtype=np.float32)
    return m


def _c3_blocking(ct: int, co: int) -> Tuple[int, int, int]:
    """(RT, RT_MM, CT_) for c3 v2:
    - Reader keeps RT=3 when ct%3==0 (minimal DRAM edge reads, even for odd CO like CO=5!).
    - Compute ALWAYS uses NB=1 (CT_=CO <= 8) with RT_MM = min(RT, 8 // CO) so RT_MM * CT_ <= 8 fp32 DEST tiles.
    - For CO=6 (ctx0+depth0) and CO=5: RT=3, RT_MM=1, CT_=CO -> reuse_a=true, t_dim=1 (-50% unpacker context
      switches & STALLWAITs, 6x fewer input tile unpacks, ONE_BLK=1).
    - For CO=3,4: RT=3, RT_MM=2, CT_=CO -> reuse_a=true for both r0=0 (rt=2) and r0=2 (rt=1), zero re-inits!"""
    rt = 3 if ct % 3 == 0 else (2 if ct % 2 == 0 else 1)
    ctb = co
    rt_mm = min(rt, 8 // co)
    return rt, rt_mm, ctb


def _c3w_blocking(ct: int, co: int, ci: int, has_res: bool, d: int = 1) -> Tuple[int, int]:
    """(RT, CT_) for the general-width path (W not a multiple of 32: ct = 8 or 16 column tiles at the BEV maps): the
    most column tiles per unit (8, 4, 2) that divide ct with all channel tiles in one DEST block of <= 8 fp32 tiles
    and all per-core CBs inside 1,100 KiB L1 (550 bf16 tiles; Blackhole usable L1 ~1,350 KiB)."""
    nsl = 4 if d == 1 else 8
    wt = (9 * ci + 1 + (co if has_res else 0)) * co
    for rt in ((4, 2) if d == 2 else (8, 4, 2)):
        if ct % rt != 0 or rt * co > 8 or (has_res and co > 3 * ci):
            continue
        blk = (rt - 1) * 3 * ci
        res_t = (d + 1) * (blk + co) if has_res else 1
        st_t = 2 * (ci + (co if has_res else 0)) * (rt + 1) + 1
        tot = wt + nsl * 3 * ci * rt + res_t + (blk + 1) + 2 + 2 * rt * co + st_t
        if tot <= 550:
            return rt, co
    return 1, co


def conv3x3(x: Any, w: Any, batch: int, height: int, width: int, cin: int, cout: int, residual: Any = None,
            relu: bool = True, split: int = 0, fidelity: str = "auto", memory_config: Any = None,
            rm: bool = False, dilation: int = 1, weight_dtype: Optional[str] = None) -> Any:
    """``act(conv3x3(x) + b (+ residual))`` (stride 1, zero padding 1) as one kernel: ``x`` bf16 TILE ``[1, 1, N H W,
    Cin]`` (NHWC rows, W a multiple of 32), ``w`` = :func:`conv3x3_weights` as bf16 TILE, ``residual`` bf16 TILE
    ``[1, 1, N H W, Cout]`` or None -> bf16 TILE ``[1, 1, N H W, Cout]`` (with ``split``: two maps, channels
    ``[0, split)`` and ``[split, Cout)``). Per 32-pixel tile of an output row the 9 Cin / 32 input tiles (the dx = -1 /
    +1 shifts made in L1 from the centre tiles and the neighbours' edge rows), the bias and the residual accumulate in
    fp32 DEST; ReLU; one bf16 rounding (ttnn: conv rounded, then the add). ``rm``: the output row-major,
    :func:`rm_blocks` ``(N H W, Cout)`` (pack untilize; one output channel block per pass, no split), for
    :func:`polar_rm`. ``dilation`` 2 (padding 2): the c3w path (input rows y -+ 2, pixels x -+ 2)."""
    import ttnn

    n, h, wd = batch, height, width
    ci_, co_ = (cin + 31) // 32, (cout + 31) // 32
    if dilation not in (1, 2):
        raise ValueError(f"conv3x3: dilation 1 or 2, got {dilation}")
    gen = wd % 32 != 0 or dilation != 1         # general width (even, N H W a multiple of 32) / dilation: c3w
    if gen and (wd % 2 or (n * h * wd) % 32 or rm or split):
        raise ValueError(f"conv3x3: a width that is not a multiple of 32 must be even with N H W a multiple of 32, "
                         f"no rm / split (got {n} x {h} x {wd})")
    if cin % 16 or cout % 16 or ci_ > 7 or co_ > 8 or (rm and cout % 32):
        raise ValueError(f"conv3x3: Cin, Cout multiples of 16 (32 with rm), Cin <= 224, Cout <= 256 (got {cin}, {cout})")
    if tuple(x.shape)[-2:] != (n * h * wd, cin) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"conv3x3: x bf16 TILE [{n * h * wd}, {cin}], got {tuple(x.shape)} {x.dtype} {x.layout}")
    has_res = residual is not None
    use_eye = (not gen) and has_res and (cout % 32 == 0)
    rows_no_id = (9 * ci_ + 1) * 32
    rows_with_id = (9 * ci_ + 1 + co_) * 32
    valid_w_rows = (rows_no_id, rows_with_id) if use_eye else ((rows_with_id,) if has_res else (rows_no_id,))
    w_bfp8 = (w.dtype == ttnn.bfloat8_b)
    if weight_dtype is not None:
        want_bfp8 = (weight_dtype == "bfloat8_b")
        if weight_dtype not in ("bfloat16", "bfloat8_b") or want_bfp8 != w_bfp8:
            raise ValueError(f"conv3x3: weight_dtype={weight_dtype!r} disagrees with w.dtype={w.dtype}")
    if gen and w_bfp8:
        raise ValueError("conv3x3: c3w path requires bfloat16 weights")
    if (int(w.shape[-2]) not in valid_w_rows or int(w.shape[-1]) != co_ * 32
            or w.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or w.layout != ttnn.TILE_LAYOUT):
        raise ValueError(f"conv3x3: w bf16 TILE [{valid_w_rows}, {co_ * 32}], got {tuple(w.shape)} {w.dtype} {w.layout}")
    if has_res and (tuple(residual.shape)[-2:] != (n * h * wd, cout) or residual.dtype != ttnn.bfloat16
                    or residual.layout != ttnn.TILE_LAYOUT):
        raise ValueError(f"conv3x3: residual bf16 TILE [{n * h * wd}, {cout}], got {tuple(residual.shape)}")
    if split and (split % 32 or not 0 < split < cout or has_res):
        raise ValueError(f"conv3x3: split {split} must be a multiple of 32 inside (0, {cout}), no residual")
    ct = (wd + 31) // 32
    if gen:
        rt, ctb = _c3w_blocking(ct, co_, ci_, has_res, dilation)
        rt_mm = rt
    else:
        rt, rt_mm, ctb = _c3_blocking(ct, co_)
    nsl = 4 if dilation == 1 else 8             # input row slots (> 2 x dilation)
    units = n * (ct // rt) * h
    wt = ((9 * ci_ + 1) if (use_eye or not has_res) else (9 * ci_ + 1 + co_)) * co_
    dev = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    sp = split // 32 if split else co_
    if rm and (split or ctb != co_):
        raise ValueError(f"conv3x3: rm needs all {co_} output channel tiles in one pass and no split")
    if rm:
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape(rm_blocks(n * h * wd, cout)), ttnn.bfloat16,
                                               ttnn.ROW_MAJOR_LAYOUT, dev, mc)]
    else:
        outs = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, n * h * wd, c]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                               dev, mc) for c in ((sp * 32, cout - sp * 32) if split else (cout,))]
    oa, ob = outs[0], outs[-1]
    gx, gy, nc, crs, core_xy, nrect, rect_flat = _grid_coop(dev)
    coop_w = int((not gen) and nc > 1 and wt >= nc and units >= nc)
    sems = _coop_sems(crs) if coop_w else []
    if gen:
        CB_W, CB_RES, CB_ONE, CB_E, CB_X0, CB_OUT = 0, 1, 2, 3, 8, 16          # c3w: up to 8 row slots 8 .. 15
        CB_EYE = 0
    else:
        CB_W, CB_X0, CB_RES, CB_ONE, CB_E, CB_EYE, CB_OUT = 0, 1, 5, 6, 7, 8, 16
    rowt = 3 * ci_ * rt
    w_tt_dt = ttnn.bfloat8_b if w_bfp8 else ttnn.bfloat16
    w_tb = TB_BFP8 if w_bfp8 else TB16
    cbs = [_cb(crs, CB_W, wt, w_tt_dt, w_tb)]
    cbs += [_cb(crs, CB_X0 + k, rowt, ttnn.bfloat16, TB16) for k in range(nsl)]
    res_blk = (rt - 1) * 3 * ci_ + co_          # residual rows 3 CI tiles apart across full RT group
    single_res = (ctb >= rt_mm)
    one_blk = 1 if ((not gen) and single_res) else ((rt_mm - 1) * 3 * ci_ + 1)
    out_cap = (2 * rt_mm * ctb) if (rt % rt_mm == 0) else (2 * rt * ctb)  # zero mid-push wraparound
    if has_res and co_ > 3 * ci_ and rt > 1:
        raise ValueError("conv3x3: residual blocks need Cout <= 3 Cin with 3 column tiles per unit")
    # residual ring: the reader reserves output row y's block before it pushes input row y, and output row y waits
    # for input row y + dilation, so dilation + 1 blocks are outstanding at once (one block more would deadlock)
    cbs += [_cb(crs, CB_RES, (dilation + 1) * res_blk if has_res else 1, ttnn.bfloat16, TB16),
            _cb(crs, CB_ONE, one_blk, ttnn.bfloat16, TB16),
            _cb(crs, CB_E, 2, ttnn.bfloat16, TB16), _cb(crs, CB_OUT, out_cap, ttnn.bfloat16, TB16)]
    eye_t = (1 if single_res else (2 * ctb - 1)) if use_eye else 0
    eye_tt = _eye_bfp8(dev, eye_t) if (use_eye and w_bfp8) else w
    if use_eye:
        cbs.append(_cb(crs, CB_EYE, eye_t, w_tt_dt, w_tb))
    r = residual if has_res else x
    if gen:
        CB_ST = 4                               # staging: 2 x (Cin + Cout with a residual) / 32 x (RT + 1) tiles
        cbs.append(_cb(crs, CB_ST, 2 * (ci_ + (co_ if has_res else 0)) * (rt + 1) + 1, ttnn.bfloat16, TB16))
        ks = [_kernel(crs, "c3w_reader.cpp", [units, nc, gx, h, ct, ci_, co_, CB_W, CB_X0, CB_RES, CB_ONE, CB_E, wt,
                                              int(has_res), rt, wd, n * h * wd // 32, CB_ST, dilation, nsl]
                      + _acc(x) + _acc(w)
                      + _acc(r), [x.buffer_address(), w.buffer_address(), r.buffer_address()],
                      ttnn.ReaderConfigDescriptor()),
              _kernel(crs, "c3w_writer.cpp", [units, nc, gx, h, ct, co_, CB_OUT, rt, ctb, wd] + _acc(oa),
                      [oa.buffer_address()], ttnn.WriterConfigDescriptor())]
    else:
        rd_common = [x.buffer_address(), w.buffer_address(), r.buffer_address(), eye_tt.buffer_address()]
        if coop_w:
            rd_common += core_xy + rect_flat
        ks = [_kernel(crs, "c3_reader.cpp",
                      [units, nc, gx, gy, h, ct, ci_, co_, CB_W, CB_X0, CB_RES, CB_ONE, CB_E, CB_EYE,
                       wt, int(has_res), int(use_eye), rt, rt_mm, ctb, coop_w, nrect if coop_w else 0,
                       int(w_bfp8), one_blk]
                      + _acc(x) + _acc(w) + _acc(r) + _acc(eye_tt),
                      rd_common, ttnn.ReaderConfigDescriptor()),
              _kernel(crs, "c3_writer.cpp", [units, nc, gx, h, ct, co_, CB_OUT, rt, ctb, sp, int(rm), rt_mm] + _acc(oa)
                      + _acc(ob),
                      [oa.buffer_address(), ob.buffer_address()], ttnn.WriterConfigDescriptor())]
    ks += [
          _kernel(crs, "c3_compute.cpp", [units, nc, gx, h, ct, ci_, co_, CB_W, CB_X0, CB_RES, CB_ONE, CB_OUT, wt,
                                          int(has_res), int(bool(relu)), rt, ctb, int(rm), dilation, nsl,
                                          rt_mm, int(use_eye), CB_EYE, int(w_bfp8), one_blk], [],
                  _compute_config(full_sync=rt_mm * ctb > 4, fidelity=_bf16_fid(dev, fidelity)))]
    io = ([x, w, r, eye_tt] + outs) if (use_eye and w_bfp8) else ([x, w, r] + outs)
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs))
    return tuple(outs) if split else outs[0]


def pw_weights(w1, b1, w2a=None, w2b=None, b2=None) -> "np.ndarray":
    """:func:`pointwise_softmax`'s weight tiles as one ``[T * 32, 32]`` float32 stack: stage 1 (``w1`` ``[N1 * 32,
    Cin1]`` out x in, ``b1``) as (Cin1 / 32 + 1) x N1 tiles (row tile Cin1 / 32 = the bias row), then stage 2
    (``w2a`` ``[N2 * 32, Cin2]``, ``w2b`` ``[N2 * 32, N1 * 32]`` applied to the softmax, ``b2``) as (Cin2 / 32 + N1 +
    1) x N2 tiles; tile (k, n) of a stage at k * N + n."""
    import numpy as np

    def tiles(w, b):
        w = np.asarray(w, np.float32)
        co, cin = w.shape
        m = np.zeros((cin + 32, co), np.float32)
        m[:cin] = w.T
        m[cin] = np.asarray(b, np.float32)
        kt, nt = m.shape[0] // 32, co // 32
        return [m[k * 32:(k + 1) * 32, n * 32:(n + 1) * 32] for k in range(kt) for n in range(nt)]

    out = tiles(w1, b1)
    if w2a is not None:
        out += tiles(np.concatenate([np.asarray(w2a, np.float32), np.asarray(w2b, np.float32)], 1), b2)
    return np.ascontiguousarray(np.concatenate(out, 0))


def pointwise_softmax(x1: Any, w: Any, n1: int, x2: Any = None, n2: int = 0, memory_config: Any = None,
                      rm: bool = False) -> Any:
    """Per row (pixel): ``P = softmax(x1 W1 + b1)`` over its ``n1 * 32`` channels (numerically stable, as
    ttnn.softmax: row max, exp, row sum, in fp32), -> bf16 TILE ``[R, n1 * 32]``; with ``x2``: ``x2 W2a +
    bf16(P) W2b + b2`` -> bf16 TILE ``[R, n2 * 32]``. ``x1`` / ``x2`` bf16 TILE ``[1, 1, R, C]``, ``w`` =
    :func:`pw_weights` as bf16 TILE. One kernel for a 1x1 conv + softmax + typecast (+ two more 1x1 convs and an add).
    ``rm`` (no ``x2``): P row-major, :func:`rm_blocks` ``(R, n1 * 32)``, for :func:`polar_rm`."""
    import ttnn

    r, c1 = int(x1.shape[-2]), int(x1.shape[-1])
    for t in (x1,) + ((x2,) if x2 is not None else ()):
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or int(t.shape[-2]) != r or int(t.shape[-1]) % 32:
            raise ValueError(f"pointwise_softmax: bf16 TILE [{r}, C] inputs, got {tuple(t.shape)} {t.dtype} {t.layout}")
    if r % 32:
        raise ValueError(f"pointwise_softmax: {r} rows is not a multiple of 32")
    stage2 = x2 is not None
    ci1, ci2 = c1 // 32, (int(x2.shape[-1]) // 32 if stage2 else 0)
    wt = (ci1 + 1) * n1 + ((ci2 + n1 + 1) * n2 if stage2 else 0)
    if int(w.shape[-2]) != wt * 32 or int(w.shape[-1]) != 32:
        raise ValueError(f"pointwise_softmax: w [{wt * 32}, 32] tiles, got {tuple(w.shape)}")
    no = n2 if stage2 else n1
    nb = r // 32
    dev = x1.device()
    if rm and stage2:
        raise ValueError("pointwise_softmax: rm is for the softmax output (no x2)")
    if rm:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(rm_blocks(r, no * 32)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT,
                                             dev, memory_config or ttnn.DRAM_MEMORY_CONFIG)
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r, no * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                             memory_config or ttnn.DRAM_MEMORY_CONFIG)
    gx, _, nc, crs = _grid(dev)
    full_sync = n1 > 4 or (stage2 and n2 > 4)
    dst_cap = 8 if full_sync else 4
    rt1 = dst_cap // n1
    rt2 = (dst_cap // n2) if stage2 else 1
    rt_out = rt2 if stage2 else rt1
    one_blk = max((rt1 - 1) * ci1, (rt2 - 1) * ci2 if stage2 else 0) + 1
    # SyncHalf double-buffers DEST (overlaps pack_untilize_dest / pack_tile with math+SFPU);
    # pick largest chunk divisible by rt1 (and rt2) fitting in L1 (required for 2-TRID CB wrap).
    rt_max = max(rt1, rt2)
    chunk = rt_max
    for cand in (32, 28, 24, 20, 16, 12, 8, 4):
        if cand < rt_max or (cand % rt1) or (stage2 and cand % rt2):
            continue
        l1_b = (
            2 * cand * ci1 + (2 * cand * ci2 if stage2 else 1) + wt + one_blk
            + (cand * n1 if stage2 else 1) + 2 * cand * no
        ) * TB16
        if l1_b <= 1150 * 1024:
            chunk = cand
            break
    # Wave 4F Dual-NOC x2 split (pw_ctx): splits Stage-2 x2 reads 50/50 between NCRISC (NOC_1, CB_X2)
    # and BRISC (NOC_0, CB_X2B) at ZERO extra L1 cost (2*chunk*ci2 split into chunk*ci2 + chunk*ci2).
    # For pw_depth (stage2=False), dual_x2=0 -> 100% identical to Wave 4B.
    dual_x2 = int(stage2 and (not rm) and (chunk % (2 * rt2) == 0))
    CB_X1, CB_X2, CB_W, CB_X2B, CB_ONE, CB_SP, CB_OUT = 0, 1, 2, 3, 4, 8, 16
    cbs = [_cb(crs, CB_X1, 2 * chunk * ci1, ttnn.bfloat16, TB16),
           _cb(crs, CB_X2, (chunk * ci2 if dual_x2 else 2 * chunk * ci2) if stage2 else 1, ttnn.bfloat16, TB16),
           _cb(crs, CB_W, wt, ttnn.bfloat16, TB16),
           _cb(crs, CB_ONE, one_blk, ttnn.bfloat16, TB16),
           _cb(crs, CB_SP, chunk * n1 if stage2 else 1, ttnn.bfloat16, TB16),
           _cb(crs, CB_OUT, 2 * chunk * no, ttnn.bfloat16, TB16)]
    if dual_x2:
        cbs.append(_cb(crs, CB_X2B, chunk * ci2, ttnn.bfloat16, TB16))
    xb = x2 if stage2 else x1
    ks = [_kernel(crs, "pw_reader.cpp", [nb, nc, gx, ci1, ci2, int(stage2), wt, chunk, rt1, rt2, one_blk,
                                         CB_X1, CB_X2, CB_W, CB_ONE, dual_x2]
                  + _acc(x1) + _acc(xb) + _acc(w), [x1.buffer_address(), xb.buffer_address(), w.buffer_address()],
                  ttnn.ReaderConfigDescriptor()),
          _kernel(crs, "pw_writer.cpp", [nb, nc, gx, no, chunk, rt_out, CB_OUT, int(rm),
                                         dual_x2, ci2, rt2, CB_X2B] + _acc(out) + _acc(xb),
                  [out.buffer_address(), xb.buffer_address()], ttnn.WriterConfigDescriptor()),
          _kernel(crs, "pw_compute.cpp", [nb, nc, gx, ci1, n1, int(stage2), ci2, n2, wt, chunk, rt1, rt2, one_blk,
                                          CB_X1, CB_X2, CB_W, CB_ONE, CB_SP, CB_OUT, int(rm), dual_x2, CB_X2B], [],
                  _compute_config(full_sync=full_sync,
                                  fidelity=_bf16_fid(dev)))]
    ttnn.generic_op([x1, xb, w, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def box_rows_weights(w, b) -> "np.ndarray":
    """:func:`box_rows`'s fp32 weight tiles: ``w`` ``[N * 32, K]`` (out x in, the concatenated inputs' channels),
    ``b`` -> ``[(K / 32 + 1) * N * 32, 32]``, tile (k, n) at k * N + n (row tile K / 32 = the bias row)."""
    import numpy as np

    w = np.asarray(w, np.float32)
    co, k = w.shape
    m = np.zeros((k + 32, co), np.float32)
    m[:k] = w.T
    m[k] = np.asarray(b, np.float32)
    return np.ascontiguousarray(np.concatenate([m[i * 32:(i + 1) * 32, n * 32:(n + 1) * 32]
                                                for i in range(m.shape[0] // 32) for n in range(co // 32)], 0))


def box_rows(x0: Any, x1: Any, x2: Any, w: Any, n: int = 2, rows_hi: Any = None, rows_lo: Any = None,
             pack_row_elems: int = 0) -> Tuple[Any, ...]:
    """The box-row head as one kernel: ``[x0 | x1 | x2] W + b`` (bf16 TILE ``[1, 1, R, C_i]`` inputs, ``w`` =
    :func:`box_rows_weights` as fp32 TILE).
    - Default (``rows_hi is None``): returns ``(rows_f32_tile, hm0, hm1)``.
    - Direct hi/lo mode (``rows_hi`` & ``rows_lo`` given: preallocated bf16 ROW_MAJOR ``[1, 1, >= R, n*32]`` buffers,
      with any trailing sentinel row left untouched): writes bf16 ``hi`` and exact fp32 residual bf16 ``lo`` straight
      into them and returns ``(rows_hi, rows_lo, hm0, hm1)``.
    - ``pack_row_elems > 0`` (multiple of 32, e.g. 1024): allocates ``hm0``/``hm1`` as
      ``[1, 1, ceil(R / pack_row_elems), pack_row_elems]`` fp32 ROW_MAJOR so ``pack_outputs`` needs zero slice/reshape."""
    import ttnn

    r = int(x0.shape[-2])
    ks = []
    for t in (x0, x1, x2):
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or int(t.shape[-2]) != r or int(t.shape[-1]) % 32:
            raise ValueError(f"box_rows: bf16 TILE [{r}, C] inputs, got {tuple(t.shape)} {t.dtype} {t.layout}")
        ks.append(int(t.shape[-1]) // 32)
    if r % 32:
        raise ValueError(f"box_rows: {r} rows is not a multiple of 32")
    if pack_row_elems and (pack_row_elems < 32 or pack_row_elems % 32):
        raise ValueError(f"box_rows: pack_row_elems must be 0 or a multiple of 32, got {pack_row_elems}")
    direct = rows_hi is not None or rows_lo is not None
    if direct:
        if rows_hi is None or rows_lo is None:
            raise ValueError("box_rows: pass both rows_hi and rows_lo for direct hi/lo mode")
        for nm, rt in (("rows_hi", rows_hi), ("rows_lo", rows_lo)):
            if (rt.dtype != ttnn.bfloat16 or rt.layout != ttnn.ROW_MAJOR_LAYOUT
                    or int(rt.shape[-2]) < r or int(rt.shape[-1]) != n * 32):
                raise ValueError(f"box_rows: {nm} bf16 RM [>= {r}, {n * 32}], got {tuple(rt.shape)} {rt.dtype} {rt.layout}")
    wt = (sum(ks) + 1) * n
    if int(w.shape[-2]) != wt * 32 or w.dtype != ttnn.float32:
        raise ValueError(f"box_rows: w fp32 [{wt * 32}, 32], got {tuple(w.shape)} {w.dtype}")
    nb = r // 32
    dev = x0.device()
    dm = ttnn.DRAM_MEMORY_CONFIG
    if pack_row_elems:
        h_shp = ttnn.Shape([1, 1, (r + pack_row_elems - 1) // pack_row_elems, pack_row_elems])
    else:
        h_shp = ttnn.Shape([1, 1, 1, r])
    h0 = ttnn.allocate_tensor_on_device(h_shp, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, dm)
    h1 = ttnn.allocate_tensor_on_device(h_shp, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, dm)
    gx, _, nc, crs = _grid(dev)
    # Wave 4F: inline FP32-DEST SFPU residual eliminates CB_F32/CB_HIT + per-block reconfig thrash;
    # 2-TRID batched reader (24 tiles = 4x6 DRAM banks) + bank-coalesced BRISC writer (18.9x fewer bursts).
    CB_X, CB_W, CB_ONE, CB_H, CB_OUT, CB_HI, CB_LO, CB_ST = 0, 1, 2, 3, 16, 17, 18, 19
    kt = sum(ks)
    prb = pack_row_elems // 32
    rd_batch = next((rb for rb in (3, 2, 1) if rb * kt <= 255 and 2 * rb * kt <= 48), 1)
    if direct:
        o_t, lo_t = rows_hi, rows_lo
        io = [x0, x1, x2, w, rows_hi, rows_lo, h0, h1]
        dram_coalesce = (
            (o_t.memory_config().buffer_type == ttnn.BufferType.DRAM) and (not o_t.is_sharded())
            and (lo_t.memory_config().buffer_type == ttnn.BufferType.DRAM) and (not lo_t.is_sharded())
        )
        wr_batch = (
            next((wb for wb in (4, 2, 1)
                  if wb * 32 <= 255 and ((wb * 32 + 5) // 6) * (n * 64) <= 16384), 1)
            if dram_coalesce else 1
        )
        cb_h_bytes = max(1024, 2 * wr_batch * 256 + 128)
        out_depth = 2 * max(wr_batch, 2) * n
        cbs = [
            _cb(crs, CB_X, 2 * rd_batch * kt, ttnn.bfloat16, TB16),
            _cb(crs, CB_W, wt, ttnn.float32, TB32),
            _cb(crs, CB_ONE, 1, ttnn.bfloat16, TB16),
            _cb(crs, CB_H, 1, ttnn.float32, cb_h_bytes),
            _cb(crs, CB_OUT, out_depth, ttnn.float32, TB32),
            _cb(crs, CB_HI, out_depth, ttnn.bfloat16, TB16),
            _cb(crs, CB_LO, out_depth, ttnn.bfloat16, TB16),
            _cb(crs, CB_ST, 4 * wr_batch * n if dram_coalesce else 1, ttnn.bfloat16, TB16),
        ]
        cc = _compute_config(full_sync=(2 * n > 4), fidelity=_bf16_fp32_fid(dev))
    else:
        rows = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r, n * 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, dm)
        o_t, lo_t = rows, rows
        io = [x0, x1, x2, w, rows, h0, h1]
        wr_batch = 1
        cbs = [
            _cb(crs, CB_X, 2 * rd_batch * kt, ttnn.bfloat16, TB16),
            _cb(crs, CB_W, wt, ttnn.float32, TB32),
            _cb(crs, CB_ONE, 1, ttnn.bfloat16, TB16),
            _cb(crs, CB_H, 1, ttnn.float32, 1024),
            _cb(crs, CB_OUT, 2 * n, ttnn.float32, TB32),
        ]
        cc = _compute_config(full_sync=(n > 4), fidelity=_bf16_fp32_fid(dev))
    kd = [
        _kernel(crs, "rows_reader.cpp", [nb, nc, gx, ks[0], ks[1], ks[2], wt, rd_batch, CB_X, CB_W, CB_ONE]
                + _acc(x0) + _acc(x1) + _acc(x2) + _acc(w),
                [x0.buffer_address(), x1.buffer_address(), x2.buffer_address(), w.buffer_address()],
                ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "rows_writer.cpp",
                [nb, nc, gx, n, wr_batch, CB_OUT, CB_H, int(direct), prb, CB_HI, CB_LO, CB_ST]
                + _acc(o_t) + _acc(h0) + _acc(h1) + _acc(lo_t),
                [o_t.buffer_address(), h0.buffer_address(), h1.buffer_address(), lo_t.buffer_address()],
                ttnn.WriterConfigDescriptor()),
        _kernel(crs, "rows_compute.cpp",
                [nb, nc, gx, kt, n, wt, CB_X, CB_W, CB_ONE, CB_OUT, int(direct), CB_HI, CB_LO],
                [], cc),
    ]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kd, semaphores=[], cbs=cbs))
    return (rows_hi, rows_lo, h0, h1) if direct else (rows, h0, h1)


def _rb3_blocking(ct: int, ci: int, rm: bool = False, w_bfp8: bool = False,
                  rt_override: Optional[int] = None,
                  max_l1_tiles: int = 684) -> Tuple[int, int, int, int, int, int, int, int, int]:
    """(RT, CT_, HB, RBATCH, X_SLOTS, A_SLOTS, RES_CAP, HOUT_T, OUT_SLOTS) for resblock3x3 v5:
    Zero-DRAM Streaming Halo + 1-Chunk Pipelined Interleaving (overlaps chunk c-1 conv2 with chunk c conv1):
        * CI=1,2: RT=3 if ct%3==0 else (2 if ct>=2 else 1)  (stem4: HB=8, X=6, A=5; pp_mix: HB=8, B=4, X=8, A=6)
        * CI=3:   RT=2 if ct>=2 else 1                      (depth_x: HB=8, X=6, A=5, R=14)
        * CI=4:   RT=2 if ct>=2 else 1                      (f_x:     HB=5, X=5, A=4, R=8)"""
    if rt_override is not None:
        rt = int(rt_override)
        if rt < 1 or rt > ct or rt * ci > 8:
            raise ValueError(f"_rb3_blocking: invalid rt_override={rt} for ct={ct}, ci={ci}")
    elif ci <= 2:
        rt = 3 if ct % 3 == 0 else (2 if ct >= 2 else 1)
    else:
        rt = 2 if ct >= 2 else 1
    ctb = ci
    wt = (9 * ci + 1) * ci
    single_res = (ci >= rt)
    one_blk = 1 if single_res else ((rt - 1) * 3 * ci + 1)
    eye_t = 1 if single_res else (2 * ci - 1)
    res_slot = (rt * ci) if single_res else ((rt - 1) * 3 * ci + ci)
    rowt = 3 * ci * rt
    w_tb = TB_BFP8 if w_bfp8 else TB16
    hout_t = ci
    limit_b = max_l1_tiles * TB16

    def l1_bytes(hb: int, xs: int, as_: int, res_cap: int, os_: int) -> int:
        e_t = 2 + ((hb + 2) * ci * 384 + 64 + 2047) // 2048
        return (
            (2 * wt + eye_t) * w_tb
            + (one_blk + e_t + 9 * ci + hout_t + hb * rt * ci + os_ * rt * ci
               + res_cap * res_slot + (xs + as_) * rowt) * TB16
        )

    def try_plan(hb: int, rb: int, xs: int, as_: int, os_: int, r_slack: int):
        if 10 + xs + as_ > 32 or hb < 2 or hb > 16:
            return None
        res_cap = hb + max(2, r_slack)
        if l1_bytes(hb, xs, as_, res_cap, os_) <= limit_b:
            return rt, ctb, hb, min(rb, hb), xs, as_, res_cap, hout_t, os_
        return None

    if not rm:
        prefs = [
            (8, 1, 6, 5, 2, 6),  # depth_x (550t), stem4 (572t), f_x_bfp8
            (8, 1, 5, 5, 2, 5),
            (8, 1, 5, 4, 2, 5),
            (5, 1, 5, 4, 2, 3),  # f_x (682t)
            (4, 1, 5, 4, 2, 4),
            (4, 1, 5, 4, 2, 3),
        ]
    else:
        prefs = [
            (8, 4, 8, 6, 5, 8),  # pp_mix (672t)
            (8, 4, 7, 6, 5, 7),
            (8, 4, 6, 6, 5, 6),
        ]
    for p in prefs:
        res = try_plan(*p)
        if res is not None:
            return res

    for rb in ((4, 2, 1) if rm else (1,)):
        slot_cands = ([(rb + 4, rb + 2), (rb + 3, rb + 2), (rb + 2, rb + 2)] if (rm and rb > 1)
                      else [(6, 5), (5, 5), (5, 4), (4, 4)])
        os_ = (rb + 1) if (rm and rb > 1) else 2
        for hb in (8, 6, 5, 4, 3, 2):
            for xs, as_ in slot_cands:
                for r_slack in (xs, 3, 2):
                    res = try_plan(hb, rb, xs, as_, os_, r_slack)
                    if res is not None:
                        return res
    raise ValueError(f"_rb3_blocking: no valid L1 plan for ct={ct}, ci={ci}, rt={rt}, rm={rm}")


def resblock3x3_weights(weight1, bias1, weight2, bias2) -> Tuple["np.ndarray", "np.ndarray"]:
    """Prepare weight matrices for :func:`resblock3x3`: ``relu(conv2(relu(conv1(x))) + x)``,
    where conv1 and conv2 are 3×3 / stride 1 / pad 1 with the same C_in = C_out.

    ``weight1`` / ``weight2``: ``[C, C, 3, 3]`` OIHW float32; ``bias1`` / ``bias2``: ``[C]``.

    Returns ``(W1, W2)`` as float32 arrays:
    - ``W1``: ``(9*CI+1)*32 × CI*32`` = :func:`conv3x3_weights` without residual (conv1 weights)
    - ``W2``: ``(9*CI+1)*32 × CI*32`` = :func:`conv3x3_weights` without residual (rb3 v2 uses cb_eye;
      resblock3x3 also accepts legacy ``(10*CI+1)*32`` W2 tensors for full backward compatibility).
    """
    W1 = conv3x3_weights(weight1, bias1, residual=False)
    W2 = conv3x3_weights(weight2, bias2, residual=False)
    return W1, W2


def resblock3x3(x: Any, w1: Any, w2: Any, batch: int, height: int, width: int,
                channels: int, relu_out: bool = True, rm: bool = False,
                fidelity: str = "auto", memory_config: Any = None,
                weight_dtype: Optional[str] = None, rt_override: Optional[int] = None) -> Any:
    """``act(conv2(relu(conv1(x))) + x)`` as one fused kernel keeping the conv1 output in L1
    (never writing to DRAM) and reading ``x`` only once for both the conv2 input and the residual.

    ``x`` bf16 TILE ``[1, 1, N*H*W, C]`` (W a multiple of 32, C_in=C_out=channels, stride 1, pad 1),
    ``w1`` / ``w2`` = :func:`resblock3x3_weights` as bf16 TILE →

    - ``rm=False``: bf16 TILE ``[1, 1, N*H*W, C]``
    - ``rm=True``:  bf16 ROW_MAJOR :func:`rm_blocks` ``(N*H*W, C)`` (for :func:`polar_rm`)

    ``relu_out``: whether to apply ReLU after the residual add (False for pp_mix).
    """
    import ttnn

    n, h, wd = batch, height, width
    ci = (channels + 31) // 32
    if channels % 32 or wd % 32:
        raise ValueError(f"resblock3x3: channels and width must be multiples of 32, got {channels}, {wd}")
    if channels < 32 or ci > 4:
        raise ValueError(f"resblock3x3: 32 <= C <= 128, got {channels}")
    if tuple(x.shape)[-2:] != (n * h * wd, channels) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"resblock3x3: x bf16 TILE [{n*h*wd}, {channels}], got {tuple(x.shape)} {x.dtype} {x.layout}")
    w_bfp8 = (w1.dtype == ttnn.bfloat8_b)
    if weight_dtype is not None:
        want_bfp8 = (weight_dtype == "bfloat8_b")
        if weight_dtype not in ("bfloat16", "bfloat8_b") or want_bfp8 != w_bfp8:
            raise ValueError(f"resblock3x3: weight_dtype={weight_dtype!r} disagrees with w1.dtype={w1.dtype}")
    if w1.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or w2.dtype != w1.dtype:
        raise ValueError(f"resblock3x3: w1 ({w1.dtype}) and w2 ({w2.dtype}) must be matching bf16 or bfp8_b")
    rows1 = (9 * ci + 1) * 32
    rows2_legacy = (10 * ci + 1) * 32
    wt1 = (9 * ci + 1) * ci
    wt2 = (9 * ci + 1) * ci   # rb3 v3 uses compact cb_eye (skips W2_IDENT even on legacy w2!)
    if tuple(w1.shape)[-2:] != (rows1, ci * 32) or w1.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"resblock3x3: w1 TILE [{rows1}, {ci*32}], got {tuple(w1.shape)} {w1.dtype}")
    if int(w2.shape[-2]) not in (rows1, rows2_legacy) or int(w2.shape[-1]) != ci * 32 or w2.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"resblock3x3: w2 TILE [{rows1}|{rows2_legacy}, {ci*32}], got {tuple(w2.shape)} {w2.dtype}")
    ct = wd // 32
    rt, ctb, hb, rbatch, x_slots, a_slots, res_cap, hout_t, out_slots = _rb3_blocking(
        ct, ci, rm=rm, w_bfp8=w_bfp8, rt_override=rt_override)
    dev = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if rm:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(rm_blocks(n * h * wd, channels)),
                                             ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, n * h * wd, channels]),
                                             ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    gx, gy, nc, crs, core_xy, nrect, rect_flat = _grid_coop(dev)
    coop_w = int(nc > 1 and (wt1 + wt2) >= nc and (n * ct * h) >= nc * rt)
    sems = _coop_sems(crs) if coop_w else []

    # Fixed CB layout (<= 24 CBs: 10 fixed + x_slots + a_slots <= 32)
    CB_W1, CB_W2, CB_ONE, CB_EYE, CB_E = 0, 1, 2, 3, 4
    CB_HX, CB_HOUT, CB_ARAW, CB_OUT, CB_XRES = 5, 6, 7, 8, 9
    CB_X0 = 10
    CB_A0 = CB_X0 + x_slots

    rowt_x = 3 * ci * rt
    rowt_a = 3 * ci * rt
    single_res = (ci >= rt)
    one_blk = 1 if single_res else ((rt - 1) * 3 * ci + 1)
    eye_t = 1 if single_res else (2 * ci - 1)
    res_slot = (rt * ci) if single_res else ((rt - 1) * 3 * ci + ci)
    e_t = 2 + ((hb + 2) * ci * 384 + 64 + 2047) // 2048
    hx_t = 9 * ci
    araw_cap = hb * rt * ci
    out_cap = out_slots * rt * ci
    full_sync = (rt * ci > 4)
    w_tt_dt = ttnn.bfloat8_b if w_bfp8 else ttnn.bfloat16
    w_tb = TB_BFP8 if w_bfp8 else TB16
    eye_tt = _eye_bfp8(dev, eye_t) if w_bfp8 else w1

    cbs = [
        _cb(crs, CB_W1,   wt1,                w_tt_dt,       w_tb),
        _cb(crs, CB_W2,   wt2,                w_tt_dt,       w_tb),
        _cb(crs, CB_ONE,  one_blk,            ttnn.bfloat16, TB16),
        _cb(crs, CB_EYE,  eye_t,              w_tt_dt,       w_tb),
        _cb(crs, CB_E,    e_t,                ttnn.bfloat16, TB16),
        _cb(crs, CB_HX,   hx_t,               ttnn.bfloat16, TB16),
        _cb(crs, CB_HOUT, hout_t,             ttnn.bfloat16, TB16),
        _cb(crs, CB_ARAW, araw_cap,           ttnn.bfloat16, TB16),
        _cb(crs, CB_OUT,  out_cap,            ttnn.bfloat16, TB16),
        _cb(crs, CB_XRES, res_cap * res_slot, ttnn.bfloat16, TB16),
        *[_cb(crs, CB_X0 + k, rowt_x, ttnn.bfloat16, TB16) for k in range(x_slots)],
        *[_cb(crs, CB_A0 + k, rowt_a, ttnn.bfloat16, TB16) for k in range(a_slots)],
    ]

    rd_common = [x.buffer_address(), w1.buffer_address(), w2.buffer_address(), eye_tt.buffer_address()]
    if coop_w:
        rd_common += core_xy + rect_flat

    ks = [
        _kernel(crs, "rb3_reader.cpp",
                [n, nc, gx, gy, h, ct, ci, rt, hb, x_slots, wt1, wt2,
                 CB_W1, CB_W2, CB_ONE, CB_EYE, CB_E, CB_HX, CB_XRES, CB_X0, e_t,
                 coop_w, nrect if coop_w else 0, int(w_bfp8)]
                + _acc(x) + _acc(w1) + _acc(w2) + _acc(eye_tt),
                rd_common,
                ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "rb3_writer.cpp",
                [n, nc, gx, h, ct, ci, rt, hb, a_slots, int(rm),
                 CB_A0, CB_ARAW, CB_HOUT, CB_OUT]
                + _acc(out),
                [out.buffer_address()],
                ttnn.WriterConfigDescriptor()),
        _kernel(crs, "rb3_compute.cpp",
                [n, nc, gx, h, ct, ci, rt, hb, rbatch, x_slots, a_slots, wt1, wt2,
                 int(rm), int(bool(relu_out)),
                 CB_W1, CB_W2, CB_ONE, CB_EYE, CB_HX, CB_HOUT, CB_ARAW, CB_OUT, CB_XRES, CB_X0, CB_A0, int(w_bfp8)],
                [],
                _compute_config(full_sync=full_sync, fidelity=_bf16_fid(dev, fidelity))),
    ]
    io = [x, w1, w2, eye_tt, out] if w_bfp8 else [x, w1, w2, out]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs))
    return out


def linear_relu_weights(weight, bias) -> "np.ndarray":
    """Prepare ``[(CI + 1) * 32, CO * 32]`` float32 weight+bias stack for :func:`linear_relu_rm`."""
    import numpy as np

    w = np.asarray(weight, np.float32)
    b = np.asarray(bias, np.float32)
    if w.ndim == 4:
        if tuple(w.shape[2:]) != (1, 1):
            raise ValueError(f"linear_relu_weights: expected 1x1 conv, got {w.shape}")
        w = w[:, :, 0, 0]
    co, cin = w.shape
    ci, co_ = (cin + 31) // 32, (co + 31) // 32
    m = np.zeros(((ci + 1) * 32, co_ * 32), np.float32)
    m[:cin, :co] = w.T
    m[ci * 32, :co] = b
    return m


def linear_relu_rm(x: Any, w: Any, cin: int, cout: int, relu: bool = True,
                   fidelity: str = "auto", memory_config: Any = None) -> Any:
    """Fused 1x1 linear + bias (+ ReLU) from bf16 TILE ``[1, 1, R, Cin]`` straight to bf16 ROW_MAJOR
    ``[1, 1, R, Cout]`` (in L1 or DRAM) via ``pack_untilize_dest`` (eliminates conv2d + to_layout for paint.0)."""
    import ttnn

    rows = int(x.shape[-2])
    ci, co = (cin + 31) // 32, (cout + 31) // 32
    if rows % 32 or cin % 32 or cout % 32 or co > 8:
        raise ValueError(f"linear_relu_rm: R, Cin, Cout multiples of 32, Cout<=256; got {rows}, {cin}, {cout}")
    if tuple(x.shape)[-2:] != (rows, cin) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"linear_relu_rm: x bf16 TILE [{rows}, {cin}], got {tuple(x.shape)} {x.dtype} {x.layout}")
    if tuple(w.shape)[-2:] != ((ci + 1) * 32, cout) or w.dtype != ttnn.bfloat16 or w.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"linear_relu_rm: w bf16 TILE [{(ci+1)*32}, {cout}], got {tuple(w.shape)} {w.dtype}")
    # Wave 4F: SyncHalf DEST double-buffering (CO<=4), zero-cycle packer ReLU, 2-TRID batched reader,
    # and bank-coalesced DRAM burst writer (42.7x fewer write packets on paint_p1x1).
    nt = rows // 32
    full_sync = (co > 4)
    dst_cap = 8 if full_sync else 4
    rt = next(r for r in (4, 2, 1) if nt % r == 0 and r * co <= dst_cap) if not full_sync else 1
    nb = nt // rt
    dev = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, cout]),
                                         ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    gx, _, nc, crs = _grid(dev)
    rd_batch = next((rb for rb in (3, 2, 1) if rb * rt * ci <= 255 and 2 * rb * rt * ci <= 192), 1)
    dram_coalesce = (out.memory_config().buffer_type == ttnn.BufferType.DRAM) and (not out.is_sharded())
    wr_batch = (
        next((wb for wb in (4, 2, 1)
              if wb * rt * 32 <= 256 and ((wb * rt * 32 + 5) // 6) * (co * 64) <= 16384), 1)
        if dram_coalesce else 1
    )
    CB_W, CB_ONE, CB_X, CB_OUT, CB_ST = 0, 1, 2, 16, 17
    wt = (ci + 1) * co
    one_blk = (rt - 1) * ci + 1
    cbs = [
        _cb(crs, CB_W,   wt,                                   ttnn.bfloat16, TB16),
        _cb(crs, CB_ONE, one_blk,                              ttnn.bfloat16, TB16),
        _cb(crs, CB_X,   2 * rd_batch * rt * ci,               ttnn.bfloat16, TB16),
        _cb(crs, CB_OUT, 3 * wr_batch * rt * co,               ttnn.bfloat16, TB16),
        _cb(crs, CB_ST,  2 * wr_batch * rt * co if dram_coalesce else 1, ttnn.bfloat16, TB16),
    ]
    ks = [
        _kernel(crs, "p1x1_reader.cpp", [nb, nc, gx, ci, co, rt, rd_batch, CB_W, CB_ONE, CB_X] + _acc(x) + _acc(w),
                [x.buffer_address(), w.buffer_address()], ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "p1x1_writer.cpp", [nb, nc, gx, co, rt, wr_batch, CB_OUT, CB_ST] + _acc(out),
                [out.buffer_address()], ttnn.WriterConfigDescriptor()),
        _kernel(crs, "p1x1_compute.cpp",
                [nb, nc, gx, ci, co, rt, int(bool(relu)), CB_W, CB_ONE, CB_X, CB_OUT],
                [], _compute_config(full_sync=full_sync, fidelity=_bf16_fid(dev, fidelity))),
    ]
    ttnn.generic_op([x, w, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def crop_tile(x: Any, h_in: int, w_in: int, y0: int, h_out: int, x0: int, w_out: int,
              channels: int, memory_config: Any = None) -> Any:
    """2D spatial crop directly on bf16 TILE ``[1, 1, H_in * W_in, C]`` -> ``[1, 1, H_out * W_out, C]``
    (zero RM layout conversion, bit-exact with to_layout + slice + to_layout)."""
    import ttnn

    if (h_out * w_out) % 32 or channels % 32:
        raise ValueError(f"crop_tile: H_out*W_out and C must be multiples of 32; got {h_out}x{w_out}, C={channels}")
    if y0 < 0 or x0 < 0 or y0 + h_out > h_in or x0 + w_out > w_in:
        raise ValueError(f"crop_tile: [{y0}:{y0+h_out}, {x0}:{x0+w_out}] out of {h_in}x{w_in}")
    if tuple(x.shape)[-2:] != (h_in * w_in, channels) or x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"crop_tile: x bf16 TILE [{h_in*w_in}, {channels}], got {tuple(x.shape)} {x.dtype} {x.layout}")
    ci = channels // 32
    nb = (h_out * w_out) // 32
    dev = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, h_out * w_out, channels]),
                                         ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    gx, _, nc, crs = _grid(dev)
    # Wave 4F: 64B-aligned partial DRAM reads (-45.5% read bytes) + 2-slot 2-TRID prefetch +
    # decoupled self-L1 loopback scatter + 6-bank batched 2-TRID writer (wb=2 -> 6 tiles on occ_crop).
    wb = 2 if (2 * ci <= 255) else 1
    CB_SCR, CB_OUT = 0, 16
    cbs = [
        _cb(crs, CB_SCR, 2 * 8 * ci + 1, ttnn.bfloat16, TB16),
        _cb(crs, CB_OUT, 4 * wb * ci, ttnn.bfloat16, TB16),
    ]
    ks = [
        _kernel(crs, "crop_reader.cpp",
                [nb, nc, gx, ci, w_in, w_out, y0, x0, CB_SCR, CB_OUT] + _acc(x),
                [x.buffer_address()], ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "crop_writer.cpp",
                [nb, nc, gx, ci, wb, CB_OUT] + _acc(out),
                [out.buffer_address()], ttnn.WriterConfigDescriptor()),
    ]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def u8_to_bf16_rm(x: Any, memory_config: Any = None) -> Any:
    """Exact uint8 -> bfloat16 conversion on a ROW_MAJOR ``[1, 1, R, W]`` tensor (W a multiple of 4).
    Runs BRISC + NCRISC in parallel (2 * NC workers) with double-buffered DRAM reads/writes."""
    import ttnn

    if x.dtype != ttnn.uint8 or x.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"u8_to_bf16_rm: expected uint8 ROW_MAJOR, got {x.dtype} {x.layout}")
    shape = [int(s) for s in x.shape]
    w = shape[-1]
    r = 1
    for d in shape[:-1]:
        r *= d
    if w % 4:
        raise ValueError(f"u8_to_bf16_rm: last dim {w} must be a multiple of 4")
    dev = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    gx, _, nc, crs = _grid(dev)
    in_stride = ((w + 63) // 64) * 64
    out_stride = ((2 * w + 63) // 64) * 64
    CB_BR_IN, CB_BR_OUT, CB_NC_IN, CB_NC_OUT = 0, 1, 2, 3
    cbs = [
        _cb(crs, CB_BR_IN, 2, ttnn.uint8, in_stride),
        _cb(crs, CB_BR_OUT, 2, ttnn.bfloat16, out_stride),
        _cb(crs, CB_NC_IN, 2, ttnn.uint8, in_stride),
        _cb(crs, CB_NC_OUT, 2, ttnn.bfloat16, out_stride),
    ]
    acc_xy = _acc(x) + _acc(out)
    addrs = [x.buffer_address(), out.buffer_address()]
    ks = [
        _kernel(crs, "u8_to_bf16_dm.cpp", [r, w, nc, gx, 0, CB_BR_IN, CB_BR_OUT, in_stride, out_stride] + acc_xy,
                addrs, ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "u8_to_bf16_dm.cpp", [r, w, nc, gx, 1, CB_NC_IN, CB_NC_OUT, in_stride, out_stride] + acc_xy,
                addrs, ttnn.WriterConfigDescriptor()),
    ]
    ttnn.generic_op([x, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out


def gipm_fuse_weights(w0, b0, w1, b1):
    """Pack ``gipm_proj.0`` (3x3, <=32->=64) and ``gipm_proj.1`` (1x1, <=64->33..64) tile stacks for :func:`gipm_fuse`."""
    import numpy as np

    w0_f = np.asarray(w0, dtype=np.float32)
    w1_f = np.asarray(w1, dtype=np.float32)
    if w0_f.ndim != 4 or tuple(w0_f.shape[2:]) != (3, 3):
        raise ValueError(f"gipm_fuse_weights: w0 must be [C_h, C_p, 3, 3], got {w0_f.shape}")
    if w1_f.ndim == 4:
        if tuple(w1_f.shape[2:]) != (1, 1):
            raise ValueError(f"gipm_fuse_weights: w1 4D must have kernel (1, 1), got {w1_f.shape}")
        w1_f = w1_f[:, :, 0, 0]
    c_h, c_p = int(w0_f.shape[0]), int(w0_f.shape[1])
    c_l, c_h1 = int(w1_f.shape[0]), int(w1_f.shape[1])
    if c_h != c_h1 or not (1 <= c_p <= 32 and 1 <= c_h <= 64 and 33 <= c_l <= 64):
        raise ValueError(f"gipm_fuse_weights: incompatible dims {(c_p, c_h, c_h1, c_l)}")
    b0_f = np.zeros((c_h,), np.float32) if b0 is None else np.asarray(b0, np.float32).reshape(-1)
    b1_f = np.zeros((c_l,), np.float32) if b1 is None else np.asarray(b1, np.float32).reshape(-1)

    wp0 = np.zeros((64, 32, 3, 3), np.float32)
    wp0[:c_h, :c_p, :, :] = w0_f
    bp0 = np.zeros((64,), np.float32)
    bp0[:c_h] = b0_f
    w0_t = wp0.reshape(2, 32, 1, 32, 3, 3).transpose(4, 5, 2, 0, 3, 1).reshape(18, 32, 32)
    b0_t = np.zeros((2, 32, 32), np.float32)
    b0_t[0, 0, :] = bp0[:32]
    b0_t[1, 0, :] = bp0[32:]
    w0_packed = np.ascontiguousarray(np.concatenate([w0_t, b0_t], 0).reshape(20 * 32, 32))

    m1 = np.zeros((3 * 32, 2 * 32), np.float32)
    m1[:c_h, :c_l] = w1_f.T
    m1[2 * 32, :c_l] = b1_f
    w1_packed = np.ascontiguousarray(
        np.concatenate([m1[k * 32:(k + 1) * 32, c * 32:(c + 1) * 32] for k in range(3) for c in range(2)], 0)
    )
    return w0_packed, w1_packed


def gipm_fuse(pbev: Any, l0: Any, w0_t: Any, w1_t: Any, height_in: int = 400, width_in: int = 250,
              memory_config: Any = None) -> Any:
    """Bit-exact fused ``up2(pbev) -> gipm_proj.0(3x3+ReLU) -> gipm_proj.1(1x1) + up2(l0)`` in ONE kernel
    (Wave 4H-A: 3.98 ms -> 1.25 ms, 0 bit diffs vs 3-op reference)."""
    import ttnn

    hi, wi = int(height_in), int(width_in)
    ho, wo = 2 * hi, 2 * wi
    ri, ro = hi * wi, ho * wo
    c_p, c_l = int(pbev.shape[-1]), int(l0.shape[-1])
    if (ro % 32 or pbev.dtype != ttnn.bfloat16 or pbev.layout != ttnn.TILE_LAYOUT
            or int(pbev.shape[-2]) != ri or not (1 <= c_p <= 32)):
        raise ValueError(f"gipm_fuse: bad pbev {tuple(pbev.shape)} {pbev.dtype} {pbev.layout}")
    if (l0.dtype != ttnn.bfloat16 or l0.layout != ttnn.TILE_LAYOUT
            or int(l0.shape[-2]) != ri or not (33 <= c_l <= 64)):
        raise ValueError(f"gipm_fuse: bad l0 {tuple(l0.shape)} {l0.dtype} {l0.layout}")
    if (tuple(int(s) for s in w0_t.shape)[-2:] != (640, 32)
            or tuple(int(s) for s in w1_t.shape)[-2:] != (192, 32)):
        raise ValueError(f"gipm_fuse: bad weights w0={tuple(w0_t.shape)}, w1={tuple(w1_t.shape)}")

    ct_i = (wi + 31) // 32
    ct_o = (wo + 31) // 32
    rt = min(4, ct_o)
    max_nt = ((32 - math.gcd(wi, 32) + wi - 1) >> 5) + 1
    one_t = (rt - 1) * 3 + 1
    st_t = 4 * max_nt + 1
    pu_t = 3 * ct_o
    row2_t = 2 * ct_o
    out_t = 4 * 2 * rt
    wr_st_t = (2 * rt + 2) * 2 + 1
    total_t = 20 + 6 + 11 + one_t + 3 + 2 * ct_i + 4 * ct_i + st_t + 3 * pu_t + 2 * row2_t + out_t + wr_st_t
    if total_t > 680:
        raise ValueError(f"gipm_fuse: L1 budget {total_t} tiles exceeds 680 for {(hi, wi)}")

    dev = pbev.device()
    gx, _, nc, crs = _grid(dev)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ro, c_l]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                         memory_config or ttnn.DRAM_MEMORY_CONFIG)
    CB_W0, CB_W1, CB_D, CB_ONE, CB_EYE, CB_P, CB_L0, CB_ST = 0, 1, 2, 3, 4, 5, 6, 7
    CB_PU0, CB_U2L, CB_H, CB_OUT, CB_WR_ST = 8, 11, 12, 16, 17
    cbs = [
        _cb(crs, CB_W0, 20, ttnn.bfloat16, TB16),
        _cb(crs, CB_W1, 6, ttnn.bfloat16, TB16),
        _cb(crs, CB_D, 11, ttnn.bfloat16, TB16),
        _cb(crs, CB_ONE, one_t, ttnn.bfloat16, TB16),
        _cb(crs, CB_EYE, 3, ttnn.bfloat16, TB16),
        _cb(crs, CB_P, 2 * ct_i, ttnn.bfloat16, TB16),
        _cb(crs, CB_L0, 4 * ct_i, ttnn.bfloat16, TB16),
        _cb(crs, CB_ST, st_t, ttnn.bfloat16, TB16),
        _cb(crs, CB_PU0, pu_t, ttnn.bfloat16, TB16),
        _cb(crs, CB_PU0 + 1, pu_t, ttnn.bfloat16, TB16),
        _cb(crs, CB_PU0 + 2, pu_t, ttnn.bfloat16, TB16),
        _cb(crs, CB_U2L, row2_t, ttnn.bfloat16, TB16),
        _cb(crs, CB_H, row2_t, ttnn.bfloat16, TB16),
        _cb(crs, CB_OUT, out_t, ttnn.bfloat16, TB16),
        _cb(crs, CB_WR_ST, wr_st_t, ttnn.bfloat16, TB16),
    ]
    ks = [
        _kernel(crs, "gf_reader.cpp",
                [hi, wi, nc, gx, rt, max_nt, CB_W0, CB_W1, CB_D, CB_ONE, CB_EYE, CB_P, CB_L0, CB_ST]
                + _acc(pbev) + _acc(l0) + _acc(w0_t) + _acc(w1_t),
                [pbev.buffer_address(), l0.buffer_address(), w0_t.buffer_address(), w1_t.buffer_address()],
                ttnn.ReaderConfigDescriptor()),
        _kernel(crs, "gf_writer.cpp",
                [hi, wi, nc, gx, rt, CB_OUT, CB_WR_ST] + _acc(out),
                [out.buffer_address()], ttnn.WriterConfigDescriptor()),
        _kernel(crs, "gf_compute.cpp",
                [hi, wi, nc, gx, rt, CB_W0, CB_W1, CB_D, CB_ONE, CB_EYE, CB_P, CB_L0, CB_PU0, CB_U2L, CB_H, CB_OUT],
                [], _compute_config(full_sync=True, fidelity=_bf16_fid(dev))),
    ]
    ttnn.generic_op([pbev, l0, w0_t, w1_t, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    return out
