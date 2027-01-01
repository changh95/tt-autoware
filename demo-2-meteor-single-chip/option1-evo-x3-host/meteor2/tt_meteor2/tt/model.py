# SPDX-License-Identifier: Apache-2.0
"""``TtMeteor2``: the device graph of METEOR 2 (Gather form first; NPU lift in ``tt.lowrank``) on one p150.

v0 = stock ttnn ops through the vendored ``ttaw`` builders, every activation a DRAM-interleaved TILE ``[1, 1, N*H*W,
C]`` map (NHWC rows), bf16 activations, convs at ``HiFi3 + fp32 acc + packer L1 acc`` (heads HiFi4). Stages
(taps as in ``reference.model``):

- **image** (8 cameras as batch): host-normalised bf16 NHWC input -> ResNet-18 (``ttaw.models.resnet``) -> FPN
  (1x1 laterals; the non-integer nearest resizes 21x36 -> 41x72 -> 81x144 as row gathers with constant index tables,
  the x2 one as ``ttnn.upsample``) -> f_x residual block;
- **2D heads**: seg2d with 11 padding channels whose bias is -30000 (so the softmax over the padded TILE width is
  the graph's 21-way softmax), ctx + seg projection + pp_mix (no final ReLU), depth (fp32 logits, softmax over 64
  bins), paint 1x1 on the stride-4 ResNet map;
- **lift** (Gather form): per (camera, column) ``prob^T @ ctx`` over the 162 image rows as one batched matmul
  ([2304, 162, 64] after a ROW_MAJOR permute) -> ``ttnn.grid_sample`` of the [8, 64 bins, 288 cols, 64 ch] polar map
  at the per-calibration grid (``host.calib``: OUTSIDE where the graph's mask is 0) -> camera sum x (0.5 / count);
  paint = one row gather of S slots x 100,000 cells (sentinel zero row) -> slot sum x 1 / count;
- **BEV**: b0, b1 (dilations 1 / 2 / 4), up_lat + nearest x2, fuse, det, the merged 1x1 heads (hm, reg, stationary,
  risk), traj, the lane decoder at 800 x 500 with the gipm_proj paint branch, the ego stem + its avgpool and the
  ego-kin token pooling as two small matmuls, the occupancy crop and head;
- **outputs** (fp32, NHWC rows): ``heads`` [100000, 10], ``traj`` [100000, 39], ``lane`` [400000, 9], ``occ``
  [40000, 160], ``ego_pool`` [20, 128], ``kin_pool`` [160, 16]; the ego MLPs run on the host (``host.ego``).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..reference import config as C
from ..reference.model import nearest_index
from ..reference.weights import Meteor2Weights
from ..ttaw.models import resnet as rn
from ..ttaw.ops.conv import Conv2d, FeatureMap, merge_sibling_convs, residual_add, split_channels
from ..ttaw.ops.gather import gather_rows, with_zero_rows
from ..ttaw.ops.upsample import upsample_nearest

__all__ = ["TtMeteor2", "ROW_COLUMNS", "channel_argmax", "slab_argmax", "occ_classes", "OUT_SPECS", "DEFAULT_CONV", "HEAD_CONV", "MEAN_INT", "image_input", "image_input_s2d", "image_input_s2d_u8", "s2d_camera_u8",
           "stem_s2d_weights", "S2D_H", "S2D_W"]

DEFAULT_CONV = "HiFi3+fp32+l1acc"   # = HiFi4 agreement with fp32 on the demo frames, 3 % faster
HEAD_CONV = "HiFi4+fp32+l1acc:w=float32"
SEG_PAD_BIAS = -30000.0
MEAN_INT = np.round(np.asarray(C.IMAGENET_MEAN, np.float64) * 255.0)   # [124, 116, 104]

# device outputs: name -> (rows, channels) of the fp32 maps ``forward`` returns
OUT_SPECS = {
    "rows": (C.BEV_CELLS, 64),           # box rows (ROW_COLUMNS), kept on the device for the peak gather
    "hm0": (1, C.BEV_CELLS),             # box heat logits, vehicle (the host finds the 5x5 peaks)
    "hm1": (1, C.BEV_CELLS),             # box heat logits, pedestrian
    "lane": (1, C.LANE_H * C.LANE_W),    # lane class per cell
    "occ_cls": (C.OCC_H * C.OCC_W, 32),  # non-free class + 10 if free is the argmax, per (cell, height < 16)
    "occ_p": (C.OCC_H * C.OCC_W, 32),    # 1 - p(free) per (cell, height < 16)
    "ego_pool": (20, 128),
    "kin_pool": (160, 16),
}


def image_input(imgs: np.ndarray):
    """[1, 8, 3, 648, 1152] uint8 -> the device input as a torch bf16 tensor [1, 1, 8*648*1152, 3] (x - MEAN_INT,
    exact integers)."""
    import torch

    x = np.asarray(imgs, np.uint8).reshape(C.N_CAM, 3, C.IMG_H, C.IMG_W).transpose(0, 2, 3, 1)
    x = torch.from_numpy(np.ascontiguousarray(x)).to(torch.int16) - torch.from_numpy(MEAN_INT.astype(np.int16))
    return x.to(torch.bfloat16).reshape(1, 1, -1, 3)


# stem fold (space-to-depth 2x2): the 7x7 / s2 / p3 conv on 3 channels == a 4x4 / s1 / p0 conv on 12 channels of the
# image padded by 3 on every side (+1 bottom / right so the 2x2 blocks cover it): 648 x 1152 -> 327 x 579 blocks.
S2D_H = (C.IMG_H + 6 + 1) // 2          # 327
S2D_W = (C.IMG_W + 6 + 1) // 2          # 579


def image_input_s2d(imgs: np.ndarray):
    """[1, 8, 3, 648, 1152] uint8 -> torch bf16 [1, 1, 8*327*579, 12]: (x - MEAN_INT) zero-padded by 3 (+1 at the
    bottom / right), 2x2 blocks as channels (dy, dx, c)."""
    import torch

    x = np.asarray(imgs, np.uint8).reshape(C.N_CAM, 3, C.IMG_H, C.IMG_W).astype(np.int16)
    x -= MEAN_INT.astype(np.int16)[None, :, None, None]
    p = np.zeros((C.N_CAM, 3, 2 * S2D_H, 2 * S2D_W), np.int16)
    p[:, :, 3:3 + C.IMG_H, 3:3 + C.IMG_W] = x
    p = p.reshape(C.N_CAM, 3, S2D_H, 2, S2D_W, 2).transpose(0, 2, 4, 3, 5, 1)    # n, H, W, dy, dx, c
    return torch.from_numpy(np.ascontiguousarray(p)).to(torch.bfloat16).reshape(1, 1, -1, 12)


def s2d_canvas() -> np.ndarray:
    """A [654, 1158, 3] uint8 canvas with the MEAN_INT border of :func:`s2d_camera_u8`; a camera image goes into
    ``canvas[3:651, 3:1155]`` (the border is never written, so a canvas is reused frame after frame)."""
    p = np.empty((2 * S2D_H, 2 * S2D_W, 3), np.uint8)
    p[...] = MEAN_INT.astype(np.uint8)
    return p


def s2d_from_canvas(p: np.ndarray, out: np.ndarray = None) -> np.ndarray:
    """Space-to-depth of a canvas -> [327, 579, 12] uint8, channels (dy, dx, c): canvas row 2 y + dy holds the 6 bytes
    (dx, c) of every block (y, x), so OpenCV interleaves the even and the odd rows as two 6-channel images (8 cameras
    in ~1 ms; numpy's strided copy of the same transpose took ~5 ms per camera)."""
    try:
        from ..host._fast_native import s2d_from_canvas_u8

        res = s2d_from_canvas_u8(p, out)
        if res is not None:
            return res
    except Exception:  # noqa: BLE001 - fall back to OpenCV / NumPy
        pass
    try:
        import cv2
    except ImportError:                    # numpy's strided copy of the same blocks
        s = p.reshape(S2D_H, 2, S2D_W, 2, 3).transpose(0, 2, 1, 3, 4)
        if out is None:
            return np.ascontiguousarray(s).reshape(S2D_H, S2D_W, 12)
        out.reshape(S2D_H, S2D_W, 2, 2, 3)[...] = s
        return out
    a = p[0::2].reshape(S2D_H, S2D_W, 6)
    b = p[1::2].reshape(S2D_H, S2D_W, 6)
    if out is None:
        return cv2.merge([a, b])
    cv2.merge([a, b], dst=out.reshape(S2D_H, S2D_W, 12))
    return out


def s2d_camera_u8(img_hwc: np.ndarray, out: np.ndarray = None) -> np.ndarray:
    """One camera, RGB uint8 [648, 1152, 3] (HWC, as decoded) -> the stem's space-to-depth input [327, 579, 12]
    uint8: the image padded by 3 with MEAN_INT (so that x - MEAN_INT is 0 there, like the graph's zero padding of the
    normalised image) and cut into 2 x 2 blocks, channels (dy, dx, c)."""
    p = s2d_canvas()
    p[3:3 + C.IMG_H, 3:3 + C.IMG_W] = img_hwc
    return s2d_from_canvas(p, out)


def image_input_s2d_u8(imgs_hwc, out: np.ndarray = None, pool=None) -> np.ndarray:
    """8 RGB uint8 [648, 1152, 3] images (or the graph's [1, 8, 3, 648, 1152]) -> uint8 [1, 1, 8*327*579, 12]."""
    if isinstance(imgs_hwc, np.ndarray) and imgs_hwc.ndim == 5:
        imgs_hwc = [imgs_hwc[0, i].transpose(1, 2, 0) for i in range(C.N_CAM)]
    if out is None:
        out = np.empty((1, 1, C.N_CAM * S2D_H * S2D_W, 12), np.uint8)
    per = out.reshape(C.N_CAM, S2D_H, S2D_W, 12)
    jobs = [(imgs_hwc[i], per[i]) for i in range(C.N_CAM)]
    if pool is not None:
        list(pool.map(lambda a: s2d_camera_u8(*a), jobs))
    else:
        for a in jobs:
            s2d_camera_u8(*a)
    return out


def stem_s2d_weights(w: np.ndarray) -> np.ndarray:
    """[64, 3, 7, 7] -> [64, 12, 4, 4] with W'[o, (dy, dx, c), ky, kx] = W[o, c, 2 ky + dy, 2 kx + dx] (0 past 7)."""
    o = w.shape[0]
    w8 = np.zeros((o, 3, 8, 8), np.float32)
    w8[:, :, :7, :7] = w
    w8 = w8.reshape(o, 3, 4, 2, 4, 2).transpose(0, 3, 5, 1, 2, 4)                # o, dy, dx, c, ky, kx
    return np.ascontiguousarray(w8.reshape(o, 12, 4, 4))


def _ttnn():
    import ttnn

    return ttnn


def _pads_tblr(p) -> Tuple[int, int, int, int]:
    t, l, b, r = p.pads                                   # ONNX order: x1_begin, x2_begin, x1_end, x2_end
    return int(t), int(b), int(l), int(r)


def polar_program_config(batch: int, device: Any):
    """Batched [64 x 192] @ [192 x 64] products: M = batch x 2 tiles split evenly over the grid, K = 6 tiles in one
    block, N = 2 tiles."""
    ttnn = _ttnn()
    gx, gy = device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y
    if gx * gy < 64:
        return None
    total_m = batch * (C.N_BINS // 32)
    per_core_m = next(pm for pm in range(-(-total_m // (gx * gy)), total_m + 1)
                      if total_m % pm == 0 and pm % (C.N_BINS // 32) == 0)
    return ttnn.MatmulMultiCoreReuseProgramConfig(compute_with_storage_grid_size=(gx, gy),
                                                  in0_block_w=-(-C.FEAT_H // 32), out_subblock_h=2, out_subblock_w=2,
                                                  per_core_M=per_core_m, per_core_N=C.C_CTX // 32)


ROW_COLUMNS = {"hm": (0, 2), "reg": (2, 8), "stationary": (8, 9), "risk": (9, 10), "traj": (10, 49)}


def channel_argmax(x, width: int):
    """Lowest index of the row maximum of a fp32 TILE ``[1, 1, R, width]`` map (width = 32: one tile column), computed
    on the transposed map so the result is one row: ``width - max_c(eq(x, max) * (width - c))`` -> fp32
    ``[1, 1, 1, R]`` (exact small integers; a single row reads back as one page)."""
    ttnn = _ttnn()
    xt = ttnn.transpose(x, -2, -1)                                              # [1, 1, width, R]
    m = ttnn.max(xt, dim=-2, keepdim=True)
    eq = ttnn.eq(xt, m)
    ttnn.deallocate(xt)
    r = ttnn.max(ttnn.multiply(eq, _const_col(x.device(), width)), dim=-2, keepdim=True)
    return ttnn.rsub(r, float(width))


_ROWS = {}


def _const_col(device, width: int):
    """[1, 1, width, 1] fp32 TILE column (width - c) (uploaded once per device)."""
    key = (id(device), width)
    if key not in _ROWS:
        import torch

        ttnn = _ttnn()
        v = torch.arange(width, 0, -1, dtype=torch.float32).reshape(1, 1, width, 1)
        _ROWS[key] = ttnn.from_torch(v, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    return _ROWS[key]


def slab_argmax(x, classes: int, slab: int):
    """Per position, the class of the maximum over ``classes`` tile-aligned slabs of ``slab`` channels (class c in
    channels [c * slab, (c + 1) * slab)): lowest class on ties -> fp32 ``[1, 1, R, slab]``."""
    ttnn = _ttnn()
    rows = int(x.shape[-2])
    parts = [ttnn.slice(x, (0, 0, 0, c * slab), (1, 1, rows, (c + 1) * slab)) for c in range(classes)]
    m = parts[0]
    for q in parts[1:]:
        m = ttnn.maximum(m, q)
    best = None
    for c, q in enumerate(parts):
        hit = ttnn.multiply(ttnn.eq(q, m), float(classes - c))
        best = hit if best is None else ttnn.maximum(best, hit)
    for q in parts:
        ttnn.deallocate(q)
    ttnn.deallocate(m)
    return ttnn.rsub(best, float(classes))


def occ_classes(x, classes: int = C.N_OCC_CLASSES, slab: int = 32):
    """Occupancy per (cell, height): ``code`` = the most likely non-free class (1..9, lowest on ties) + 10 when free
    is the overall argmax, and 1 - p(free) (the model card's display gate: occupied when > 0.55, vegetation /
    building > 0.92), from the slab-laid fp32 logits (class c in channels [c * slab, (c + 1) * slab)) -> two fp32
    ``[1, 1, R, slab]`` maps."""
    ttnn = _ttnn()
    rows = int(x.shape[-2])
    parts = [ttnn.slice(x, (0, 0, 0, c * slab), (1, 1, rows, (c + 1) * slab)) for c in range(classes)]
    m_occ = parts[1]
    for q in parts[2:]:
        m_occ = ttnn.maximum(m_occ, q)
    m_all = ttnn.maximum(m_occ, parts[0])
    den = None
    for q in parts:
        e = ttnn.exp(ttnn.subtract(q, m_all))
        den = e if den is None else ttnn.add(den, e)
    p_free = ttnn.divide(ttnn.exp(ttnn.subtract(parts[0], m_all)), den)
    p_occ = ttnn.rsub(p_free, 1.0)
    best = None
    for c in range(1, classes):
        hit = ttnn.multiply(ttnn.eq(parts[c], m_occ), float(classes - c))
        best = hit if best is None else ttnn.maximum(best, hit)
    cls = ttnn.rsub(best, float(classes))
    free_top = ttnn.ge(parts[0], m_occ)                                         # free is the argmax (lowest on ties)
    code = ttnn.add(cls, ttnn.multiply(free_top, 10.0))
    for q in parts:
        ttnn.deallocate(q)
    return code, p_occ


def ego_pool_matrix() -> np.ndarray:
    """[20, 1600]: avgpool 10x8 / stride 10x8 of the 50 x 32 ego-stem map (NHWC rows) -> 5 x 4."""
    m = np.zeros((20, 50 * 32), np.float32)
    for h in range(5):
        for w in range(4):
            for dy in range(10):
                for dx in range(8):
                    m[h * 4 + w, (h * 10 + dy) * 32 + w * 8 + dx] = 1.0 / 80.0
    return m


def kin_pool_matrix(ph: np.ndarray, pw: np.ndarray) -> np.ndarray:
    """[160, 25000]: ``P_h @ tok @ P_w`` of the [16, 200, 125] token map as one matrix on its NHWC rows."""
    return np.einsum("ah,wb->abhw", ph, pw).reshape(16 * 10, 200 * 125).astype(np.float32)


def nearest_rows(n: int, h_in: int, w_in: int, h_out: int, w_out: int) -> np.ndarray:
    """Source NHWC row of every destination row of an ONNX nearest (asymmetric, floor) resize."""
    hi = nearest_index(h_in, h_out)
    wi = nearest_index(w_in, w_out)
    rows = (np.arange(n)[:, None, None] * h_in + hi[None, :, None]) * w_in + wi[None, None, :]
    return rows.reshape(1, -1).astype(np.uint32)


# kxk conv placement per module (scripts/dev_bench_conv.py on the p150, traced, at the real shapes; first match):
#   l1_hs64 = ttnn's L1 path, input height-sharded, 64-row activation blocks; l1 = the L1 path as ttnn picks it;
#   dram_hs = the DRAM-sliced path with height sharding; dram = the DRAM-sliced default (maps too big for L1)
PLACEMENT = (
    ("stem/stem.0", "dram_hs256"),    # the s2d stem (4x4 on 12 ch, 8 x 327 x 579; ROW_MAJOR input: a TILE copy first
                                      # costs more than it saves in the graph, 29.5 vs 28.7 ms image stage)
    ("f_x/", "dram_hs64"),            # 128 ch at 8 x 162 x 288: 2.09 -> 1.63 ms
    ("ctx/ctx.0", "dram_hs128"),      # 128 -> 96 at 8 x 162 x 288
    ("depth.0", "dram_hs128"),
    ("depth_x/", "dram_hs128"),       # 96 ch at 8 x 162 x 288: 1.45 -> 1.09 ms
    ("stem/stem.4/", "l1_hs64"),      # 64 ch at 8 x 162 x 288: 0.795 -> 0.652 ms
    ("l2/l2.0/conv1", "dram"),        # its input is the 162 x 288 map
    ("l2/", "l1_hs64"),               # 128 ch at 8 x 81 x 144: 1.389 -> 0.408 ms
    ("smooth/", "l1_hs64"),
    ("l3/", "dram_hs"),               # 256 ch at 8 x 41 x 72: 1.650 -> 1.143 ms (L1 does not fit)
    ("l4/", "l1"),                    # 512 ch at 8 x 21 x 36: 0.809 -> 0.445 ms
    ("pp_mix/", "l1_hs64"),           # 64 ch at 8 x 162 x 288
    ("BEV", "l1_hs64"),               # every BEV-stage module (BEV_MODULES): 3-5x
)


# megakernel profile only (checked before PLACEMENT): l2.0.conv1 (3x3 / s2, 64 -> 128 from the 162 x 288 map) runs on
# the L1 path with 64-row activation blocks: 0.87 -> 0.37 ms (bench_conv5)
FUSED_PLACEMENT = (
    ("l2/l2.0/conv1", "l1_hs64"),
)

# Small-grid (< 64 compute cores, e.g. BOS Eagle-N A0 5x4 = 20 cores, ~27 MB total L1): keep large maps on the
# DRAM-sliced path so ttnn.conv2d does not OOM L1. Per-stage L1 overrides can be enabled via METEOR2_SMALL_L1.
SMALL_GRID_PLACEMENT: Tuple[Tuple[str, str], ...] = ()


def placement_kwargs(name: str) -> Dict[str, Any]:
    ttnn = _ttnn()
    if name == "l1_hs64":
        return l1_conv_kwargs()
    if name == "l1":
        return {"slicing": "l1", "conv_config": {"config_tensors_in_dram": True}}
    if name == "dram_hs":
        return {"conv_config": {"shard_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED}}
    if name.startswith("dram_hs"):
        return {"conv_config": {"shard_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                                "act_block_h_override": int(name[len("dram_hs"):])}}
    return {}


def l1_conv_kwargs() -> Dict[str, Any]:
    """ttnn's L1 path for a kxk conv whose input fits (the BEV maps: <= 400,000 pixels x <= 208 channels): the input
    moved to L1 height-sharded, activation blocks of 64 rows (scripts/dev_bench_conv.py: 3-5x faster than the
    DRAM-sliced path, e.g. 96 -> 96 at 400 x 250 1.224 -> 0.303 ms; the default L1 blocking does not fit 96+
    channels: circular buffers clash with the shards)."""
    ttnn = _ttnn()
    # config_tensors_in_dram: every L1-path conv keeps its sharding / halo config tensors; in L1_SMALL (32 KB per
    # core) the ~40 such convs of the graph run out of space
    return {"slicing": "l1", "conv_config": {"shard_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                                             "act_block_h_override": 64, "config_tensors_in_dram": True}}


class _SplitConv:
    """A conv computed as ``parts`` convs over consecutive slices of its output channels, then concatenated: with a
    quarter / half of the weights per core the l3 convs fit ttnn's L1 path (bench_conv4: 256 -> 128 in 0.21 ms on L1,
    the whole 256 -> 256 conv only DRAM-sliced, 1.05-1.13 ms). The same arithmetic per output channel. Duck-types a
    ResNet block's conv."""

    def __init__(self, model: "TtMeteor2", module: str, activation: Optional[str], parts: int = 2,
                 placement: str = "l1"):
        p = model._params(module)
        co = int(p.weight.shape[0])
        if co % (32 * parts):
            raise ValueError(f"{module}: {co} channels do not split in {parts} tile-aligned parts")
        step = co // parts
        self.cout = co
        self.convs = [Conv2d(p.weight[i:i + step], None if p.bias is None else p.bias[i:i + step], stride=p.stride,
                             padding=p.padding, dilation=p.dilation, groups=p.groups, activation=activation,
                             precision=model._conv_prec(module), name=f"{module}.part{i // step}",
                             output_dtype=model._act_dtype(module, "bfloat16"), **placement_kwargs(placement))
                      for i in range(0, co, step)]

    def __call__(self, x: FeatureMap) -> FeatureMap:
        ttnn = _ttnn()
        ys = [c(x) for c in self.convs]
        out = ttnn.concat([y.tensor for y in ys], dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for y in ys:
            y.deallocate()
        y0 = ys[0]
        return FeatureMap(out, y0.batch, y0.height, y0.width, self.cout)


class _GatherLinearDown:
    """A ResNet block's 1x1 / stride-2 projection as the even rows and columns gathered (tt/fused.py gather_add on the
    row-major map, which also tilizes) and one ttnn.linear (HiFi3, fp32 accumulation, bias): the same arithmetic as the
    conv without its DRAM-sliced input preparation (l3.0: 1.07 ms, l4.0: 0.66 ms in st4). Duck-types the block's
    ``downsample`` conv."""

    def __init__(self, model: "TtMeteor2", module: str):
        import torch

        ttnn = _ttnn()
        p = model._params(module)
        if (tuple(p.weight.shape[2:]) != (1, 1) or tuple(p.stride) != (2, 2) or tuple(p.padding) != (0, 0, 0, 0)
                or p.groups != 1):
            raise ValueError(f"{module}: not a 1x1 / stride-2 / pad-0 conv")
        self.model = model
        self.cout = int(p.weight.shape[0])
        w = torch.from_numpy(np.ascontiguousarray(p.weight[:, :, 0, 0].T)).to(torch.bfloat16)
        b = torch.from_numpy(np.asarray(p.bias, np.float32).reshape(1, -1)).to(torch.bfloat16)
        self.w = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=model.device)
        self.b = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=model.device)

    def __call__(self, x: FeatureMap) -> FeatureMap:
        from .fused import gather_add, strided_index

        ttnn = _ttnn()
        ho, wo = (x.height - 1) // 2 + 1, (x.width - 1) // 2 + 1
        idx = self.model._upload(f"stride2.{x.batch}.{x.height}.{x.width}",
                                 strided_index(x.batch, x.height, x.width), "uint32", "row_major")
        t = x.tensor if x.tensor.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.to_layout(x.tensor, ttnn.ROW_MAJOR_LAYOUT)
        if tuple(t.shape) != (1, 1, x.rows, x.channels):
            t = ttnn.reshape(t, (1, 1, x.rows, x.channels))
        g = gather_add(t, idx)
        if t is not x.tensor:
            ttnn.deallocate(t)
        out = ttnn.linear(g, self.w, bias=self.b, dtype=ttnn.bfloat16,
                          compute_kernel_config=self.model._ckc("HiFi3"))
        ttnn.deallocate(g)
        return FeatureMap(out, x.batch, ho, wo, self.cout)


class _C3Basic:
    """A ResNet basic block without projection, ``relu(conv2(relu(conv1(x))) + x)``, as two conv3x3 kernels (the
    residual add and the ReLU inside the second); duck-types ttaw's BasicBlock for ResNetStages."""

    def __init__(self, model: "TtMeteor2", names: Dict[str, str]):
        self.model = model
        self.conv1, self.conv2 = names["conv1"], names["conv2"]

    def __call__(self, x: FeatureMap) -> FeatureMap:
        y = self.model.conv3(self.conv1, x)
        out = self.model.conv3(self.conv2, y, residual=x)
        y.deallocate()
        return out

    def convs(self):
        return []


class _RB3Basic:
    """A ResNet basic block as one fused resblock3x3 kernel (conv1 output stays in L1); duck-types
    ttaw's BasicBlock for ResNetStages. Activated by ``METEOR2_FUSED_RB3=1``."""

    def __init__(self, model: "TtMeteor2", names: Dict[str, str]):
        self.model = model
        self.conv1, self.conv2 = names["conv1"], names["conv2"]

    def __call__(self, x: FeatureMap) -> FeatureMap:
        return self.model.resblock_rb3(self.conv1, self.conv2, x)

    def convs(self):
        return []


class TtMeteor2:
    """Build once per device (weights prepared on the first eager call of each layer), then ``set_calibration``
    (Gather form) and ``forward``."""

    def __init__(self, device: Any, weights: Meteor2Weights, *, conv_precision: str = DEFAULT_CONV,
                 head_precision: str = HEAD_CONV, stem: str = "s2d", lift: str = "taps", lift_cams: int = 3,
                 paint_slots: int = 3, conv_l1: str = "table", merge_siblings: Optional[bool] = None,
                 stem_tile: bool = False, gws: Optional[bool] = None, fused: Optional[bool] = None):
        if stem not in ("s2d", "direct"):
            raise ValueError(f"stem {stem!r}")
        if lift not in ("taps",):
            raise ValueError(f"lift {lift!r}")
        if conv_l1 not in ("none", "table"):
            raise ValueError(f"conv_l1 {conv_l1!r}")
        self.conv_l1 = conv_l1
        if merge_siblings is None:              # experiment knob: METEOR2_MERGE=1 merges sibling convs (default off)
            import os

            merge_siblings = os.environ.get("METEOR2_MERGE", "0") != "0"
        self.merge_siblings = bool(merge_siblings)
        self.stem_tile = bool(stem_tile)
        self.stem_mode = stem
        self.lift_mode = lift
        self.lift_cams = int(lift_cams)
        self.paint_slots = int(paint_slots)
        if gws is None:
            import os

            gws = os.environ.get("METEOR2_GWS", "1") != "0"
        # Gather form: the lift and the paint as one gather + weighted-sum kernel each (tt/gws.py) instead of pad +
        # embedding + multiply + sum
        self.gws = bool(gws)
        import os

        if fused is None:
            fused = os.environ.get("METEOR2_FUSED", "0") != "0"
        # megakernel profile: op chains as one kernel each (tt/fused.py): occupancy classes, lane argmax, the nearest
        # up-samplings with their residual adds
        self.fused = bool(fused)
        # megakernel profile: the stem conv + ReLU + max pool as one kernel (tt/fused.py stem) reading the
        # space-to-depth rows [N * H, W * 12] as uploaded (no reshape to pixel rows); METEOR2_FUSED_STEM=0 keeps ttnn's
        # conv + max pool inside the megakernel profile
        self.fused_stem = self.fused and stem == "s2d" and os.environ.get("METEOR2_FUSED_STEM", "1") != "0"
        # megakernel profile: the 3x3 / s1 convs on the 8 x 162 x 288 maps (stem.4 blocks, f_x, ctx.0, depth.0, depth_x,
        # pp_mix) as tt/fused.py conv3x3 (bias, the residual add and the ReLU in the same kernel);
        # METEOR2_FUSED_C3=0 keeps ttnn's convs + adds there
        self.fused_c3 = self.fused and os.environ.get("METEOR2_FUSED_C3", "1") != "0"
        # ... and on the BEV maps (W = 250 / 500, not a multiple of 32: the c3w reader / writer), the bf16 3x3 convs
        # whose channels are multiples of 32 (METEOR2_FUSED_C3W=0 keeps ttnn's there)
        self.fused_c3w = self.fused_c3 and os.environ.get("METEOR2_FUSED_C3W", "1") != "0"
        # resblock3x3: the 5 blocks with C_in==C_out (stem.4.0/1, f_x, pp_mix, depth_x) on 8×162×288
        # as one fused kernel (conv1 output in L1, single DRAM read of x; METEOR2_FUSED_RB3=0 keeps ttnn)
        self.fused_rb3 = self.fused_c3 and os.environ.get("METEOR2_FUSED_RB3", "1") != "0"
        self._c3w_cache: Dict[Any, Any] = {}
        self.device = device
        g = device.compute_with_storage_grid_size()
        self._grid_x, self._grid_y = int(g.x), int(g.y)
        self._num_cores = self._grid_x * self._grid_y
        self._small_grid = self._num_cores < 64
        # Gather tables in L1: on p150 (120 cores, ~162 MB L1) both polar (18.9 MB) and paint (23.9 MB) fit in L1
        # simultaneously. On BOS Eagle-N A0 (20 cores, ~27.9 MB L1), polar (18.9 MB) fits in L1 cleanly (-6.7 ms)
        # because it is allocated after heads2d and freed right after lift_gather; paint (23.9 MB) stays in DRAM.
        _pl1 = os.environ.get("METEOR2_POLAR_L1")
        self.polar_l1 = self.gws if _pl1 is None else (_pl1 != "0")
        _ptl1 = os.environ.get("METEOR2_PAINT_L1")
        self.paint_l1 = (not self._small_grid and self.gws) if _ptl1 is None else (_ptl1 != "0")
        # Persistent multi-layer megakernel stages (tt/megakernel.py): runs ResNet l2+l3+l4+lat4, smooth,
        # BEV trunk (b0+b1+up_lat+ego_stem), BEV heads (fuse+det+traj+lane0+seg_x0), gipm_proj.0, seg_up+seg_x1,
        # and occupancy (occ_stem+occ_mid+occ_mid2) as persistent multi-layer generic_op programs.
        _mega = os.environ.get("METEOR2_MEGA")
        self.mega = (self.fused and self._small_grid) if _mega is None else (self.fused and _mega != "0")
        self._is_blackhole = "BLACKHOLE" in str(device.arch()).upper()
        self.w = weights
        self.form = weights.form
        if self._is_blackhole and conv_precision == DEFAULT_CONV and os.environ.get("METEOR2_CONV") is None:
            conv_precision = "LoFi+fp32+l1acc"
        if self._is_blackhole and head_precision == HEAD_CONV and os.environ.get("METEOR2_HEAD_CONV") is None:
            head_precision = "HiFi2+fp32+l1acc:w=float32"
        self.conv_precision = conv_precision
        self.head_precision = head_precision
        # Experiments (PTQ, 2026-12-06): METEOR2_CONV_RULES = "glob=precision;glob=precision" per conv module (first match;
        # e.g. "l3/*=LoFi+fp32+l1acc:w=bfp8"), METEOR2_ACT_RULES = "glob;glob": those convs write bfloat8_b activations.
        # Both empty by default (no change).
        import os

        self._conv_rules = [tuple(r.split("=", 1)) for r in os.environ.get("METEOR2_CONV_RULES", "").split(";")
                            if "=" in r]
        self._act_rules = [r for r in os.environ.get("METEOR2_ACT_RULES", "").split(";") if r]
        # METEOR2_CONV_CFG = "glob:key=value,key=value;glob:..." extra ttnn.Conv2dConfig fields per conv module (all
        # matching rules apply, in order; e.g. "*:enable_act_double_buffer=1"); empty by default
        # METEOR2_KEEP_L1 = "glob;glob": those L1-path convs keep their sharded L1 output (output_memory_config None)
        # for the next op instead of writing it back to DRAM; empty by default
        keep = os.environ.get("METEOR2_KEEP_L1")
        if keep is None:        # megakernel profile: the BEV trunk and the occupancy branch stay in L1 (mk11: -1.6 ms;
            keep = "" if self._small_grid else ("b0/*;b1/*;occ_*" if self.fused else "")
        self._keep_rules = [r for r in keep.split(";") if r]
        self._cfg_rules = []
        for r in os.environ.get("METEOR2_CONV_CFG", "").split(";"):
            if ":" in r:
                pat, _, kv = r.partition(":")
                self._cfg_rules.append((pat, {k: (v == "1" if v in ("0", "1") else int(v))
                                              for k, v in (x.split("=", 1) for x in kv.split(",") if "=" in x)}))
        self._convs: Dict[str, Conv2d] = {}
        self._const: Dict[str, Any] = {}
        self.tables = None
        self._dev_tables: Dict[str, Any] = {}
        self._build_image()
        if self.form == "npu":
            from .lowrank import TtLowRankLift
            from ..reference.lowrank import parse_lowrank
            self.vt = TtLowRankLift(device, parse_lowrank(weights.onnx, "/vt_lr/"), name="vt")
            self.gvt = TtLowRankLift(device, parse_lowrank(weights.onnx, "/gvt_lr/"), name="gvt")
        self.has_occ_mid2 = weights.has_node("/occ_mid2/occ_mid2.0/a/a.0/Conv")
        self._mega_backbone_2 = None
        self._mega_backbone_3 = None
        self._mega_backbone_4 = None
        self._mega_smooth = None
        self._mega_bev_trunk = None
        self._mega_bev_heads = None
        self._mega_gipm = None
        self._mega_seg = None
        self._mega_occ = None
        if self.mega:
            self._build_mega()

    # ------------------------------------------------------------------ builders
    def _params(self, module: str) -> rn.ConvParams:
        p = self.w.conv(module)
        return rn.ConvParams(np.asarray(p.weight, np.float32), None if p.bias is None else np.asarray(p.bias, np.float32),
                             tuple(int(s) for s in p.strides), _pads_tblr(p), tuple(int(d) for d in p.dilations),
                             int(p.group))

    def _conv_prec(self, module: str) -> str:
        import fnmatch

        for pat, spec in self._conv_rules:
            if fnmatch.fnmatchcase(module, pat):
                return spec
        return self.conv_precision

    def _act_dtype(self, module: str, dtype: str) -> str:
        import fnmatch

        if dtype == "bfloat16" and any(fnmatch.fnmatchcase(module, pat) for pat in self._act_rules):
            return "bfloat8_b"
        return dtype

    def conv(self, module: str, activation: Optional[str] = None, *, precision: Optional[str] = None,
             output_dtype: str = "bfloat16", weight: Optional[np.ndarray] = None,
             bias: Optional[np.ndarray] = None, key: Optional[str] = None) -> Conv2d:
        key = key or module
        output_dtype = self._act_dtype(module, output_dtype)
        if key not in self._convs:
            p = self._params(module) if weight is None else None
            w = p.weight if weight is None else weight
            b = (p.bias if p is not None else None) if bias is None else bias
            src = p if p is not None else self._params(module)
            kw = dict(stride=src.stride, padding=src.padding, dilation=src.dilation, groups=src.groups,
                      activation=activation, precision=precision or self._conv_prec(module), output_dtype=output_dtype,
                      name=key)
            k = tuple(int(s) for s in np.asarray(w).shape[2:])
            self._convs[key] = Conv2d(w, b, **self.placement(module, k, src.stride), **kw)
        return self._convs[key]

    def placement(self, module: str, kernel, stride=(1, 1)) -> Dict[str, Any]:
        """Conv2d placement kwargs of a module (``PLACEMENT``; ``conv_l1="none"``: the DRAM default everywhere), with
        the ``METEOR2_CONV_CFG`` overrides."""
        kw = self._placement(module, kernel, stride)
        import fnmatch

        extra = {}
        for pat, cfg in self._cfg_rules:
            if fnmatch.fnmatchcase(module, pat):
                extra.update(cfg)
        if extra:
            kw = dict(kw)
            kw["conv_config"] = {**kw.get("conv_config", {}), **extra}
        if kw.get("slicing") == "l1" and any(fnmatch.fnmatchcase(module, pat) for pat in self._keep_rules):
            kw = dict(kw)
            kw["output_memory_config"] = None
        return kw

    def _placement(self, module: str, kernel, stride=(1, 1)) -> Dict[str, Any]:
        if self.conv_l1 == "none" or tuple(kernel) == (1, 1):
            return {}
        if self._small_grid:
            # Optional override: METEOR2_SMALL_L1="prefix=mode;prefix=mode"
            raw = os.environ.get("METEOR2_SMALL_L1", "")
            if raw:
                for entry in raw.split(";"):
                    if "=" in entry:
                        prefix, name = entry.split("=", 1)
                        if (prefix == "BEV" and module.startswith(self.BEV_MODULES)) or module.startswith(prefix):
                            return placement_kwargs(name)
            for prefix, name in SMALL_GRID_PLACEMENT:
                if (prefix == "BEV" and module.startswith(self.BEV_MODULES)) or module.startswith(prefix):
                    return placement_kwargs(name)
            return {}
        if self.fused:                              # megakernel profile: placements measured since (bench_conv5)
            for prefix, name in FUSED_PLACEMENT:
                if module.startswith(prefix):
                    return placement_kwargs(name)
        for prefix, name in PLACEMENT:
            if (prefix == "BEV" and module.startswith(self.BEV_MODULES)) or module.startswith(prefix):
                return placement_kwargs(name)
        return {}

    def conv_factory(self):
        """The ResNet builders' factory with the per-module placement."""
        def make(module: str, p: rn.ConvParams, activation: Optional[str]) -> Conv2d:
            return Conv2d(p.weight, p.bias, stride=p.stride, padding=p.padding, dilation=p.dilation, groups=p.groups,
                          activation=activation, precision=self._conv_prec(module), name=module,
                          output_dtype=self._act_dtype(module, "bfloat16"),
                          **self.placement(module, p.weight.shape[2:], p.stride))
        return make

    def _sibling(self, key: str, modules) -> Conv2d:
        """One conv (+ ReLU) for sibling convs with the same input and attributes, output channels in ``modules``
        order (ttaw ``merge_sibling_convs``; exact)."""
        if key not in self._convs:
            ps = [self._params(m) for m in modules]
            w, b, _ = merge_sibling_convs([p.weight for p in ps], [p.bias for p in ps])
            self.conv(modules[0], "relu", weight=w, bias=b, key=key)
        return self._convs[key]

    BEV_MODULES = ("b0/", "b1/", "up_lat", "fuse/", "det/", "traj/", "lane.", "seg_", "gipm_proj", "occ_",
                   "ego_stem", "ego_kin")

    def stem_params(self, module: str) -> rn.ConvParams:
        """The stem conv with the input normalisation folded in (exact up to weight rounding): the device input is
        ``x_u8 - MEAN_INT`` (integers in [-124, 152], exact in bf16) and ``(x / 255 - mean) / std = ((x - MEAN_INT)
        - mean_frac) / (255 std)``, so W' = W / (255 std_c) and b' = b - sum W' mean_frac_c. Zero padding of the
        device input is ``-mean_frac / (255 std)`` (<= 0.008) in the graph's normalised units instead of 0: the
        only difference, on the 2-pixel border ring of the stem output."""
        p = self._params(module)
        if module != "stem/stem.0":
            return p
        std = np.asarray(C.IMAGENET_STD, np.float64) * 255.0
        mean = np.asarray(C.IMAGENET_MEAN, np.float64) * 255.0
        frac = mean - MEAN_INT
        w = p.weight.astype(np.float64) / std[None, :, None, None]
        b = p.bias.astype(np.float64) - np.einsum("ocij,c->o", w, frac)
        if self.stem_mode == "s2d":
            # raw uint8 input padded with MEAN_INT: (x - MEAN_INT) is the bf16 input above, so its MEAN_INT moves into
            # the bias as well (a constant at every position, the padding included)
            b = b - np.einsum("ocij,c->o", w, MEAN_INT)
            return rn.ConvParams(stem_s2d_weights(w.astype(np.float32)), b.astype(np.float32), (1, 1), (0, 0, 0, 0),
                                 (1, 1), 1)
        return rn.ConvParams(w.astype(np.float32), b.astype(np.float32), p.stride, p.padding, p.dilation, p.groups)

    def _build_image(self):
        factory = self.conv_factory()

        def names(stage: int, block: int):
            p = ("stem/stem.4/stem.4", "l2/l2", "l3/l3", "l4/l4")[stage] + f".{block}"
            return {"conv1": p + "/conv1", "conv2": p + "/conv2", "downsample": p + "/downsample/downsample.0",
                    "block": p}

        self.stem = rn.ResNetStem(self.stem_params, "stem/stem.0", factory=factory)
        if self.fused_stem:
            import torch
            import ttnn

            from .fused import stem_weights

            p = self.stem_params("stem/stem.0")
            self.stem_w = ttnn.from_torch(torch.from_numpy(stem_weights(p.weight, p.bias))[None, None]
                                          .to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                          device=self.device)
        self.stages = rn.ResNetStages(self._params, names, [2, 2, 2, 2], block="basic", factory=factory,
                                      downsample_first=[False, True, True, True])
        if self.fused_stem and self.fused_c3:       # stage 0 (stem.4) on the stem kernel's [N*H*W, 64] TILE rows
            if self.fused_rb3:
                self.stages.stages[0] = [_RB3Basic(self, names(0, b)) for b in range(2)]
            else:
                self.stages.stages[0] = [_C3Basic(self, names(0, b)) for b in range(2)]
        default_split_l3 = "0" if self._small_grid else "2"
        if self.fused and os.environ.get("METEOR2_SPLIT_L3", default_split_l3) not in ("0", "1"):  # l3 convs on L1
            parts = int(os.environ.get("METEOR2_SPLIT_L3", default_split_l3))
            for b in range(2):
                blk, nm = self.stages.stages[2][b], names(2, b)
                blk.conv1 = _SplitConv(self, nm["conv1"], "relu", parts)
                blk.conv2 = _SplitConv(self, nm["conv2"], None, parts)
        if not self.mega and self.fused and os.environ.get("METEOR2_FUSED_DS", "1") != "0":   # l3.0 / l4.0 projections: gather + linear
            for st in (2, 3):
                self.stages.stages[st][0].downsample = _GatherLinearDown(self, names(st, 0)["downsample"])
        # seg2d padded to 32 channels: zero weights, -30000 bias (exp -> 0 in the softmax)
        p = self._params("seg2d")
        wpad = np.zeros((32,) + p.weight.shape[1:], np.float32)
        wpad[: C.C_SEG2D] = p.weight
        bpad = np.full(32, SEG_PAD_BIAS, np.float32)
        bpad[: C.C_SEG2D] = p.bias
        self.conv("seg2d", weight=wpad, bias=bpad, key="seg2d.pad32", output_dtype="float32")
        q = self._params("")
        wq = np.zeros((q.weight.shape[0], 32, 1, 1), np.float32)
        wq[:, : C.C_SEG2D] = q.weight
        self.conv("", weight=wq, bias=q.bias, key="segproj.pad32")
        # megakernel profile: the heads2d 1x1 chains as tt/fused.py pointwise_softmax kernels (METEOR2_FUSED_PW):
        # ctx = ctx.1(c0) + segproj(softmax(seg2d(fx))) and prob = softmax(depth.1(d))
        self.fused_pw = self.fused and os.environ.get("METEOR2_FUSED_PW", "1") != "0"
        # ... and prob / ctx (pp_mix conv2) written row-major for tt/fused.py polar_rm (METEOR2_POLAR_RM)
        self.polar_rm = self.fused_pw and os.environ.get("METEOR2_POLAR_RM", "1") != "0"
        if self.fused_pw:
            import torch
            import ttnn

            from .fused import pw_weights

            up = lambda m: ttnn.from_torch(torch.from_numpy(m).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                           layout=ttnn.TILE_LAYOUT, device=self.device)
            c1 = self._params("ctx/ctx.1")
            self.pw_ctx = up(pw_weights(wpad[:, :, 0, 0], bpad, c1.weight[:, :, 0, 0], wq[:, :, 0, 0],
                                        np.asarray(c1.bias, np.float32) + np.asarray(q.bias, np.float32)))
            d1 = self._params("depth.1")
            self.pw_depth = up(pw_weights(d1.weight[:, :, 0, 0], d1.bias))
        self._build_heads()

    def _build_heads(self):
        """Box rows: ONE K-split 1x1 conv over (fuse 96 | det 96 | relu(traj.0) 64) -> fp32 [100000, 64] with
        ``ROW_COLUMNS`` (hm = hm(fuse) + hm_x(det), reg likewise, stationary, risk, traj.1; 15 zero channels).
        Lane: lane.2 and seg_o padded to 32 output channels (bias -30000 on 9..31 of lane.2: never the argmax).
        Occupancy: occ_head's 160 channels (class c, height z) re-laid as 10 tile-aligned slabs of 32 (z, then 16
        zero channels), so the per-height class argmax is a running max over whole tiles."""
        from ..ttaw.ops.conv import KSplitConv

        w = np.zeros((64, 96 + 96 + 64, 1, 1), np.float32)
        b = np.zeros(64, np.float32)
        for name, sl, src, cols in (("hm", slice(0, 2), 0, "fuse"), ("hm_x", slice(0, 2), 96, "det"),
                                    ("reg", slice(2, 8), 0, "fuse"), ("reg_x", slice(2, 8), 96, "det"),
                                    ("stationary", slice(8, 9), 0, "fuse"), ("risk", slice(9, 10), 0, "fuse"),
                                    ("traj/traj.1", slice(10, 49), 192, "traj0")):
            pp = self._params(name)
            cin = pp.weight.shape[1]
            w[sl, src:src + cin] = pp.weight
            b[sl] += pp.bias
        self.box_rows = KSplitConv(w, b, (96, 96, 64), output_dtype="float32", accumulate_dtype="float32",
                                   precision=self.head_precision, name="box_rows")
        # megakernel profile: the same matrix as one kernel that also cuts out the heat rows (tt/fused.py box_rows)
        self.rows_w = None
        if self.fused and os.environ.get("METEOR2_FUSED_ROWS", "1") != "0":
            import torch
            import ttnn

            from .fused import box_rows_weights

            self.rows_w = ttnn.from_torch(torch.from_numpy(box_rows_weights(w[:, :, 0, 0], b)), dtype=ttnn.float32,
                                          layout=ttnn.TILE_LAYOUT, device=self.device)
        for name, key, pad_bias in (("lane.2", "lane.2.pad32", True), ("seg_o", "seg_o.pad32", False)):
            pp = self._params(name)
            wp = np.zeros((32,) + pp.weight.shape[1:], np.float32)
            wp[: C.N_LANE_CLASSES] = pp.weight
            bp = np.full(32, SEG_PAD_BIAS if pad_bias else 0.0, np.float32)
            bp[: C.N_LANE_CLASSES] = pp.bias
            self.conv(name, weight=wp, bias=bp, key=key, precision=self.head_precision, output_dtype="float32")
        self.lh_w = None
        if self.fused and os.environ.get("METEOR2_FUSED_LH", "1") != "0":
            import torch
            import ttnn

            from .fused import lane_head_weights

            pa, ps = self._params("lane.2"), self._params("seg_o")
            if (tuple(pa.weight.shape[2:]) == (3, 3) and tuple(ps.weight.shape[2:]) == (3, 3)
                    and tuple(pa.stride) == (1, 1) and tuple(ps.stride) == (1, 1)):
                self.lh_w = ttnn.from_torch(
                    torch.from_numpy(lane_head_weights(pa.weight, pa.bias, ps.weight, ps.bias))[None, None],
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        pp = self._params("occ_head")
        wo = np.zeros((C.N_OCC_CLASSES * 32,) + pp.weight.shape[1:], np.float32)
        bo = np.zeros(C.N_OCC_CLASSES * 32, np.float32)
        for c in range(C.N_OCC_CLASSES):
            wo[32 * c:32 * c + C.OCC_Z] = pp.weight[C.OCC_Z * c:C.OCC_Z * (c + 1)]
            bo[32 * c:32 * c + C.OCC_Z] = pp.bias[C.OCC_Z * c:C.OCC_Z * (c + 1)]
        self.conv("occ_head", weight=wo, bias=bo, key="occ_head.slabs", precision=self.head_precision,
                  output_dtype="float32")
        self.ohp_w = None
        if self.fused and os.environ.get("METEOR2_FUSED_OHP", "1") != "0":
            import torch
            import ttnn

            from .fused import occ_head_weights

            if tuple(pp.weight.shape[2:]) == (1, 1) and tuple(pp.stride) == (1, 1):
                self.ohp_w = ttnn.from_torch(
                    torch.from_numpy(occ_head_weights(pp.weight, pp.bias, C.OCC_Z, C.N_OCC_CLASSES))[None, None],
                    dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        self.ekp_w = None
        self.ekp_scale_bits = 0
        if (self.fused and self._grid_x >= 5 and self._grid_y >= 4
                and os.environ.get("METEOR2_FUSED_EKP", "1") != "0"):
            from .ego_kin_pool import upload_ego_kin_pool_weights

            pt = self._params("ego_kin_bevtok")
            ph, pw = self.w.kin_pool()
            if (tuple(pt.weight.shape) == (16, 128, 1, 1) and tuple(pt.stride) == (1, 1)
                    and ph.shape == (16, 200) and pw.shape == (125, 10)):
                bt = np.zeros(16, np.float32) if pt.bias is None else np.asarray(pt.bias, np.float32)
                self.ekp_w, self.ekp_scale_bits = upload_ego_kin_pool_weights(
                    self.device, pt.weight, bt, ph, pw)
        self.gf_w0 = None
        self.gf_w1 = None
        if self.fused and os.environ.get("METEOR2_FUSED_GIPM", "1") != "0":
            from .fused import gipm_fuse_weights

            p0 = self._params("gipm_proj/gipm_proj.0/gipm_proj.0.0")
            p1 = self._params("gipm_proj/gipm_proj.1")
            if (tuple(p0.weight.shape[2:]) == (3, 3) and tuple(p0.stride) == (1, 1)
                    and tuple(p0.padding) == (1, 1, 1, 1) and tuple(p0.dilation) == (1, 1) and p0.groups == 1
                    and tuple(p1.weight.shape[2:]) == (1, 1) and tuple(p1.stride) == (1, 1)
                    and tuple(p1.padding) == (0, 0, 0, 0) and p1.groups == 1
                    and 1 <= p0.weight.shape[1] <= 32 and 1 <= p0.weight.shape[0] <= 64
                    and p1.weight.shape[1] == p0.weight.shape[0] and 33 <= p1.weight.shape[0] <= 64):
                w0_np, w1_np = gipm_fuse_weights(p0.weight, p0.bias, p1.weight, p1.bias)
                self.gf_w0 = ttnn.from_torch(torch.from_numpy(w0_np)[None, None], dtype=ttnn.bfloat16,
                                             layout=ttnn.TILE_LAYOUT, device=self.device)
                self.gf_w1 = ttnn.from_torch(torch.from_numpy(w1_np)[None, None], dtype=ttnn.bfloat16,
                                             layout=ttnn.TILE_LAYOUT, device=self.device)

    def _mega_fidelity(self) -> str:
        for fid in ("HiFi4", "HiFi3", "HiFi2", "LoFi"):
            if fid in self.conv_precision:
                return fid
        return "HiFi3"

    def _mega_spec(self, module: str, x_buf: str, y_buf: str, n: int, h_in: int, w_in: int, h_out: int, w_out: int,
                   *, r_buf: Optional[str] = None, relu: bool = True, barrier: bool = True):
        from .megakernel import MegaLayerSpec

        p = self._params(module)
        cout, cin, kh, kw = (int(v) for v in p.weight.shape)
        s = int(p.stride[0])
        d = int(p.dilation[0])
        expected_pad = (0, 0, 0, 0) if kh == 1 else ((1, 1, 1, 1) if s == 2 else (d, d, d, d))
        if (kh != kw or kh not in (1, 3) or tuple(p.stride) != (s, s) or tuple(p.dilation) != (d, d)
                or tuple(p.padding) != expected_pad or p.groups != 1):
            raise ValueError(f"mega_conv incompatible layer {module}: k={(kh, kw)} s={p.stride} "
                             f"p={p.padding} d={p.dilation} g={p.groups}")
        b = np.zeros(cout, np.float32) if p.bias is None else np.asarray(p.bias, np.float32)
        return MegaLayerSpec(
            x_buf=x_buf, r_buf=r_buf, y_buf=y_buf,
            N=n, H_in=h_in, W_in=w_in, H_out=h_out, W_out=w_out,
            C_in=cin, C_out=cout, K=kh, S=s, D=d,
            weight=p.weight, bias=b, relu=relu, barrier=barrier,
        )

    def _build_mega(self) -> None:
        """Build persistent multi-layer megakernel stages (tt/megakernel.py) once at init."""
        from .megakernel import MegaStage

        fid = self._mega_fidelity()
        sp = self._mega_spec

        # Stage 1a: ResNet l2 + l3.0 downsample/conv1 (7 layers, all 8-tile DEST + COOP_W)
        self._mega_backbone_2 = MegaStage(
            self.device,
            [
                sp("l2/l2.0/downsample/downsample.0", "c1", "s0", 8, 162, 288, 81, 144, relu=False, barrier=False),
                sp("l2/l2.0/conv1", "c1", "s1", 8, 162, 288, 81, 144, relu=True, barrier=True),
                sp("l2/l2.0/conv2", "s1", "s2", 8, 81, 144, 81, 144, r_buf="s0", relu=True, barrier=True),
                sp("l2/l2.1/conv1", "s2", "s1", 8, 81, 144, 81, 144, relu=True, barrier=True),
                sp("l2/l2.1/conv2", "s1", "c2", 8, 81, 144, 81, 144, r_buf="s2", relu=True, barrier=True),
                sp("l3/l3.0/downsample/downsample.0", "c2", "l3_s0", 8, 81, 144, 41, 72, relu=False, barrier=False),
                sp("l3/l3.0/conv1", "c2", "l3_s1", 8, 81, 144, 41, 72, relu=True, barrier=False),
            ],
            ext_buf_names=["c1", "c2", "l3_s0", "l3_s1"],
            scratch_specs={"s0": (8, 81, 144, 128), "s1": (8, 81, 144, 128), "s2": (8, 81, 144, 128)},
            fidelity=fid,
        )

        # Stage 1b: ResNet l3 3x3 convs (3 pure SHIFT_RING layers -> r_slot=48, full 8-tile DEST RT=2 CT_B=4 + COOP_W)
        self._mega_backbone_3 = MegaStage(
            self.device,
            [
                sp("l3/l3.0/conv2", "l3_s1", "s2", 8, 41, 72, 41, 72, r_buf="l3_s0", relu=True, barrier=True),
                sp("l3/l3.1/conv1", "s2", "l3_s1", 8, 41, 72, 41, 72, relu=True, barrier=True),
                sp("l3/l3.1/conv2", "l3_s1", "c3", 8, 41, 72, 41, 72, r_buf="s2", relu=True, barrier=False),
            ],
            ext_buf_names=["l3_s0", "l3_s1", "c3"],
            scratch_specs={"s2": (8, 41, 72, 256)},
            fidelity=fid,
            weight_dtype="bfloat8_b",
        )

        # Stage 1c: ResNet l4 + lat4 (6 layers -> FPU_S2/SHIFT_RING + FP32 L1_ACC full 8-tile DEST + COOP_W)
        self._mega_backbone_4 = MegaStage(
            self.device,
            [
                sp("l4/l4.0/downsample/downsample.0", "c3", "s0", 8, 41, 72, 21, 36, relu=False, barrier=False),
                sp("l4/l4.0/conv1", "c3", "s1", 8, 41, 72, 21, 36, relu=True, barrier=True),
                sp("l4/l4.0/conv2", "s1", "s2", 8, 21, 36, 21, 36, r_buf="s0", relu=True, barrier=True),
                sp("l4/l4.1/conv1", "s2", "s1", 8, 21, 36, 21, 36, relu=True, barrier=True),
                sp("l4/l4.1/conv2", "s1", "c4", 8, 21, 36, 21, 36, r_buf="s2", relu=True, barrier=True),
                sp("lat4", "c4", "lat4", 8, 21, 36, 21, 36, relu=False, barrier=False),
            ],
            ext_buf_names=["c3", "c4", "lat4"],
            scratch_specs={"s0": (8, 21, 36, 512), "s1": (8, 21, 36, 512), "s2": (8, 21, 36, 512)},
            fidelity=fid,
            weight_dtype="bfloat8_b",
        )

        # Stage 2: FPN smooth (8x81x144, 128->128)
        self._mega_smooth = MegaStage(
            self.device,
            [sp("smooth/smooth.0", "p2", "sm", 8, 81, 144, 81, 144, relu=True, barrier=False)],
            ext_buf_names=["p2", "sm"],
            fidelity=fid,
        )

        # Stage 3: BEV trunk b0 + b1 (D=1,2,4, W=125) + up_lat + ego_stem (13 layers in ONE persistent launch)
        self._mega_bev_trunk = MegaStage(
            self.device,
            [
                sp("b0/b0.0/b0.0.0", "lift", "s0", 1, 400, 250, 400, 250, relu=True, barrier=True),
                sp("b0/b0.1/a/a.0", "s0", "s1", 1, 400, 250, 400, 250, relu=True, barrier=True),
                sp("b0/b0.1/b/b.0", "s1", "b0", 1, 400, 250, 400, 250, r_buf="s0", relu=True, barrier=True),
                sp("b1/b1.0/b1.0.0", "b0", "s0", 1, 400, 250, 200, 125, relu=True, barrier=True),
                sp("b1/b1.1/a/a.0", "s0", "s1", 1, 200, 125, 200, 125, relu=True, barrier=True),
                sp("b1/b1.1/b/b.0", "s1", "b1", 1, 200, 125, 200, 125, r_buf="s0", relu=True, barrier=True),
                sp("b1/b1.2/a/a.0", "b1", "s1", 1, 200, 125, 200, 125, relu=True, barrier=True),
                sp("b1/b1.2/b/b.0", "s1", "s0", 1, 200, 125, 200, 125, r_buf="b1", relu=True, barrier=True),
                sp("b1/b1.3/a/a.0", "s0", "s1", 1, 200, 125, 200, 125, relu=True, barrier=True),
                sp("b1/b1.3/b/b.0", "s1", "b1", 1, 200, 125, 200, 125, r_buf="s0", relu=True, barrier=True),
                sp("up_lat", "b1", "up_lat", 1, 200, 125, 200, 125, relu=False, barrier=False),
                sp("ego_stem/ego_stem.0/ego_stem.0.0", "b1", "s0", 1, 200, 125, 100, 63, relu=True, barrier=True),
                sp("ego_stem/ego_stem.1/ego_stem.1.0", "s0", "e", 1, 100, 63, 50, 32, relu=True, barrier=False),
            ],
            ext_buf_names=["lift", "b0", "b1", "up_lat", "e"],
            scratch_specs={"s0": (1, 400, 250, 64), "s1": (1, 400, 250, 64)},
            fidelity=fid,
        )

        # Stage 4: BEV fuse + det + traj.0 + lane.0 + seg_x0 (12 layers in ONE persistent launch)
        self._mega_bev_heads = MegaStage(
            self.device,
            [
                sp("fuse/fuse.0/fuse.0.0", "u", "s0", 1, 400, 250, 400, 250, relu=True, barrier=True),
                sp("fuse/fuse.1/a/a.0", "s0", "s1", 1, 400, 250, 400, 250, relu=True, barrier=True),
                sp("fuse/fuse.1/b/b.0", "s1", "fuse", 1, 400, 250, 400, 250, r_buf="s0", relu=True, barrier=True),
                sp("det/det.0/det.0.0", "fuse", "d", 1, 400, 250, 400, 250, relu=True, barrier=False),
                sp("traj/traj.0/traj.0.0", "fuse", "t0", 1, 400, 250, 400, 250, relu=True, barrier=False),
                sp("lane.0/lane.0.0", "fuse", "s2", 1, 400, 250, 400, 250, relu=True, barrier=True),
                sp("det/det.1/a/a.0", "d", "s1", 1, 400, 250, 400, 250, relu=True, barrier=True),
                sp("det/det.1/b/b.0", "s1", "s0", 1, 400, 250, 400, 250, r_buf="d", relu=True, barrier=True),
                sp("det/det.2/a/a.0", "s0", "s1", 1, 400, 250, 400, 250, relu=True, barrier=True),
                sp("det/det.2/b/b.0", "s1", "d", 1, 400, 250, 400, 250, r_buf="s0", relu=True, barrier=True),
                sp("seg_x0/a/a.0", "s2", "s1", 1, 400, 250, 400, 250, relu=True, barrier=True),
                sp("seg_x0/b/b.0", "s1", "l0", 1, 400, 250, 400, 250, r_buf="s2", relu=True, barrier=False),
            ],
            ext_buf_names=["u", "fuse", "d", "t0", "l0"],
            scratch_specs={"s0": (1, 400, 250, 96), "s1": (1, 400, 250, 96), "s2": (1, 400, 250, 48)},
            fidelity=fid,
        )

        # Stage 5: Lane paint branch gipm_proj.0 (1x800x500, 32->48, 1.0x DRAM read via raw-row cache)
        if self.gf_w0 is None:
            self._mega_gipm = MegaStage(
                self.device,
                [sp("gipm_proj/gipm_proj.0/gipm_proj.0.0", "pu", "h", 1, 800, 500, 800, 500, relu=True, barrier=False)],
                ext_buf_names=["pu", "h"],
                fidelity=fid,
            )

        # Stage 6: Lane decoder seg_up + seg_x1 (3 layers at 1x800x500, D=1,2,2 in ONE persistent launch)
        self._mega_seg = MegaStage(
            self.device,
            [
                sp("seg_up/seg_up.0", "a13", "s0", 1, 800, 500, 800, 500, relu=True, barrier=True),
                sp("seg_x1/a/a.0", "s0", "s1", 1, 800, 500, 800, 500, relu=True, barrier=True),
                sp("seg_x1/b/b.0", "s1", "s", 1, 800, 500, 800, 500, r_buf="s0", relu=True, barrier=False),
            ],
            ext_buf_names=["a13", "s"],
            scratch_specs={"s0": (1, 800, 500, 32), "s1": (1, 800, 500, 32)},
            fidelity=fid,
        )

        # Stage 7: Occupancy trunk occ_stem + occ_mid (+ occ_mid2) (3 or 7 layers in ONE persistent launch)
        occ_layers = [
            sp("occ_stem/occ_stem.0", "c", "s0", 1, 200, 200, 200, 200, relu=True, barrier=True),
            sp("occ_mid/occ_mid.0/occ_mid.0.0", "s0", "s1", 1, 200, 200, 200, 200, relu=True, barrier=True),
            sp("occ_mid/occ_mid.1", "s1", "o", 1, 200, 200, 200, 200, r_buf="s0", relu=True, barrier=self.has_occ_mid2),
        ]
        if self.has_occ_mid2:
            occ_layers.extend([
                sp("occ_mid2/occ_mid2.0/a/a.0", "o", "s1", 1, 200, 200, 200, 200, relu=True, barrier=True),
                sp("occ_mid2/occ_mid2.0/b/b.0", "s1", "s0", 1, 200, 200, 200, 200, r_buf="o", relu=True, barrier=True),
                sp("occ_mid2/occ_mid2.1/a/a.0", "s0", "s1", 1, 200, 200, 200, 200, relu=True, barrier=True),
                sp("occ_mid2/occ_mid2.1/b/b.0", "s1", "o", 1, 200, 200, 200, 200, r_buf="s0", relu=True, barrier=False),
            ])
        self._mega_occ = MegaStage(
            self.device,
            occ_layers,
            ext_buf_names=["c", "o"],
            scratch_specs={"s0": (1, 200, 200, 128), "s1": (1, 200, 200, 128)},
            fidelity=fid,
        )

    # ------------------------------------------------------------------ constants on the device
    def _upload(self, name: str, array: np.ndarray, dtype: str = "bfloat16", layout: str = "tile"):
        if name not in self._const:
            import torch

            ttnn = _ttnn()
            t = torch.from_numpy(np.ascontiguousarray(array))
            dt = {"bfloat16": ttnn.bfloat16, "float32": ttnn.float32, "uint32": ttnn.uint32}[dtype]
            lay = ttnn.TILE_LAYOUT if layout == "tile" else ttnn.ROW_MAJOR_LAYOUT
            self._const[name] = ttnn.from_torch(t, dtype=dt, layout=lay, device=self.device,
                                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return self._const[name]

    def table_specs(self) -> Dict[str, Tuple[Tuple[int, ...], str, str]]:
        """Shapes of the per-calibration device tables (Gather form): name -> (shape, dtype, layout). The slot
        capacities are fixed at build (``lift_cams`` x 4 bilinear taps, ``paint_slots``), so a trace's addresses never
        change; ``host_tables`` pads a rig's tables to them."""
        if self.form != "gather":
            return {}
        k, s = 4 * self.lift_cams, self.paint_slots
        if self.gws:
            nb = C.BEV_CELLS // 32
            return {"glidx": ((k * nb, 32), "uint32", "row_major"), "glw": ((k * nb, 32), "bfloat16", "row_major"),
                    "gpidx": ((s * nb, 32), "uint32", "row_major"), "gpw": ((s * nb, 32), "bfloat16", "row_major")}
        return {"lidx": ((1, k * C.BEV_CELLS), "uint32", "row_major"),
                "lw": ((1, 1, k * C.BEV_CELLS, C.C_CTX), "bfloat16", "tile"),
                "pidx": ((1, s * C.BEV_CELLS), "uint32", "row_major"),
                "pinv": ((1, 1, C.BEV_CELLS, C.C_PAINT), "bfloat16", "tile")}

    def host_tables(self, tables) -> Dict[str, np.ndarray]:
        """``host.calib.LiftTables`` -> the arrays of ``table_specs`` (padded with sentinels / zero weights)."""
        from ..host.calib import LIFT_SENTINEL, PAINT_SENTINEL
        from ..ttaw.io import InputError

        k, s = 4 * self.lift_cams, self.paint_slots
        if tables.lift_index.shape[0] > k or tables.paint_index.shape[0] > s:
            raise InputError(f"this rig has ground points seen by {tables.lift_index.shape[0] // 4} cameras "
                             f"(lift) / {tables.paint_index.shape[0]} (paint); the model was built for {self.lift_cams}"
                             f" / {s} (METEOR2_LIFT_CAMS / METEOR2_PAINT_SLOTS)")
        lidx = np.full((k, C.BEV_CELLS), LIFT_SENTINEL, np.uint32)
        lidx[: tables.lift_index.shape[0]] = tables.lift_index
        lw = np.zeros((k, C.BEV_CELLS), np.float32)
        lw[: tables.lift_weight.shape[0]] = tables.lift_weight
        pidx = np.full((s, C.BEV_CELLS), PAINT_SENTINEL, np.uint32)
        pidx[: tables.paint_index.shape[0]] = tables.paint_index
        if self.gws:
            from .gws import gws_tables

            gl_i, gl_w = gws_tables(lidx, lw, LIFT_SENTINEL)
            pw = np.where(pidx != PAINT_SENTINEL, np.asarray(tables.paint_inv_count, np.float32)[None, :], 0.0)
            gp_i, gp_w = gws_tables(pidx, pw.astype(np.float32), PAINT_SENTINEL)
            return {"glidx": gl_i, "glw": gl_w, "gpidx": gp_i, "gpw": gp_w}
        return {"lidx": lidx.reshape(1, -1),
                "lw": np.ascontiguousarray(np.repeat(lw.reshape(-1, 1), C.C_CTX, 1))[None, None],
                "pidx": pidx.reshape(1, -1),
                "pinv": np.ascontiguousarray(np.repeat(tables.paint_inv_count[:, None], C.C_PAINT, 1))[None, None]}

    def set_calibration(self, tables) -> None:
        """Upload the per-calibration lift tables (``host.calib.LiftTables``); only when the rig key changes."""
        if self.form != "gather":
            return
        if self.tables is not None and self.tables.key == tables.key:
            return
        import torch

        ttnn = _ttnn()
        for tt in self._dev_tables.values():
            ttnn.deallocate(tt)
        dt = {"uint32": ttnn.uint32, "bfloat16": ttnn.bfloat16, "float32": ttnn.float32}
        lay = {"row_major": ttnn.ROW_MAJOR_LAYOUT, "tile": ttnn.TILE_LAYOUT}
        specs = self.table_specs()
        self._dev_tables = {name: ttnn.from_torch(torch.from_numpy(a), dtype=dt[specs[name][1]],
                                                  layout=lay[specs[name][2]], device=self.device,
                                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
                            for name, a in self.host_tables(tables).items()}
        self.tables = tables

    # ------------------------------------------------------------------ helpers
    # ------------------------------------------------------------------ conv3x3 kernel (megakernel profile)
    def _c3w(self, module, residual: bool):
        """The conv3x3 weight matrix of a module (or of sibling modules on the same input, output channels
        concatenated in order) on the device, uploaded once."""
        key = (module, residual)
        if key not in self._c3w_cache:
            import torch

            from .fused import conv3x3_weights

            ttnn = _ttnn()
            ps = [self._params(m) for m in ((module,) if isinstance(module, str) else module)]
            for m in ((module,) if isinstance(module, str) else module):
                if not self.c3_geom(m):
                    raise ValueError(f"{m}: not a 3x3 / s1 conv with padding = dilation (1 or 2)")
            m = conv3x3_weights(np.concatenate([p.weight for p in ps]), np.concatenate([p.bias for p in ps]), residual)
            self._c3w_cache[key] = ttnn.from_torch(torch.from_numpy(m).to(torch.bfloat16)[None, None],
                                                   dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        return self._c3w_cache[key]

    def c3_ok(self, x: FeatureMap, cout: int) -> bool:
        """Whether conv3x3 takes this map: bf16 TILE interleaved [N*H*W, C] rows, W a multiple of 32 (or even with the
        BEV widths), C, Cout multiples of 16 (48-channel maps: zero weights on the TILE padding)."""
        if not self.fused_c3:
            return False
        ttnn = _ttnn()
        t = x.tensor
        wok = x.width % 32 == 0 or (self.fused_c3w and x.width % 2 == 0 and x.rows % 32 == 0)
        return (wok and x.channels % 16 == 0 and cout % 16 == 0 and x.channels <= 224 and cout <= 256
                and t.layout == ttnn.TILE_LAYOUT and t.dtype == ttnn.bfloat16
                and tuple(t.shape)[-2:] == (x.batch * x.height * x.width, x.channels)
                and not t.memory_config().is_sharded())

    def conv3(self, module, x: FeatureMap, relu: bool = True, residual: Optional[FeatureMap] = None, split: int = 0,
              rm: bool = False):
        """``act(conv(x) + b (+ residual))`` for a 3x3 / s1 / p1 conv as one conv3x3 kernel (HiFi3, fp32 DEST); with
        two sibling modules and ``split`` (the first one's channels) both convs in one pass, two maps out; ``rm``: the
        output row-major (fused.rm_blocks, for polar_rm only)."""
        from .fused import conv3x3

        w = self._c3w(module, residual is not None)
        mods = (module,) if isinstance(module, str) else module
        cout = sum(int(self._params(m).weight.shape[0]) for m in mods)
        dil = {int(self._params(m).dilation[0]) for m in mods}
        if len(dil) != 1:
            raise ValueError(f"{module}: siblings with different dilations")
        out = conv3x3(x.tensor, w, x.batch, x.height, x.width, x.channels, cout,
                      residual=None if residual is None else residual.tensor, relu=relu, split=split, rm=rm,
                      dilation=dil.pop(), fidelity=self._mega_fidelity())
        if split:
            return (FeatureMap(out[0], x.batch, x.height, x.width, split),
                    FeatureMap(out[1], x.batch, x.height, x.width, cout - split))
        return FeatureMap(out, x.batch, x.height, x.width, cout)

    def c3_geom(self, module: str) -> bool:
        """Whether a module has conv3x3's geometry: 3x3 / s1, dilation 1 or 2 (METEOR2_FUSED_C3D=0: 1 only) with
        padding = dilation."""
        p = self._params(module)
        d = tuple(p.dilation)
        dils = ((1, 1), (2, 2)) if os.environ.get("METEOR2_FUSED_C3D", "1") != "0" else ((1, 1),)
        return (tuple(p.weight.shape[2:]) == (3, 3) and tuple(p.stride) == (1, 1) and d in dils
                and tuple(p.padding) == (d[0],) * 4 and p.groups == 1)

    def conv3_or(self, module: str, x: FeatureMap, relu: bool = True) -> FeatureMap:
        """A 3x3 / s1 / p1 conv (+ ReLU) as conv3x3 where c3_ok, else ttnn's Conv2d."""
        if self.c3_geom(module) and self.c3_ok(x, int(self._params(module).weight.shape[0])):
            return self.conv3(module, x, relu=relu)
        return self.conv(module, "relu" if relu else None)(x)

    def _rb3_geom(self, module: str, channels: int) -> bool:
        """Whether a module has resblock3x3's geometry: 3x3 / s1 / d1 / p1, C_in == C_out == channels."""
        p = self._params(module)
        return (tuple(p.weight.shape) == (channels, channels, 3, 3)
                and tuple(p.stride) == (1, 1) and tuple(p.dilation) == (1, 1)
                and tuple(p.padding) == (1, 1, 1, 1) and p.groups == 1)

    def _rb3_ok(self, x: FeatureMap) -> bool:
        """Whether resblock3x3 applies: bf16 TILE interleaved [N*H*W, C], W%32==0, 32<=C<=maxc, C%32==0.
        Default maxc=128 (fuses all 5 blocks including f_x C=128 via rb3 v2 packed-16 halo batching +
        NB=1 RT=2 CT_=4 8-tile full-sync DEST, eliminating 191 MB intermediate DRAM traffic)."""
        if not self.fused_rb3:
            return False
        ttnn = _ttnn()
        t = x.tensor
        maxc = min(int(os.environ.get("METEOR2_RB3_MAXC", "128")), 128)
        return (t.layout == ttnn.TILE_LAYOUT and t.dtype == ttnn.bfloat16
                and x.width % 32 == 0 and x.channels % 32 == 0 and 32 <= x.channels <= maxc
                and tuple(t.shape)[-2:] == (x.batch * x.height * x.width, x.channels)
                and not t.memory_config().is_sharded())

    def resblock_rb3(self, conv1: str, conv2: str, x: FeatureMap, relu_out: bool = True,
                     rm: bool = False) -> FeatureMap:
        """The fused resblock3x3 kernel for ``act(conv2(relu(conv1(x))) + x)``."""
        from .fused import resblock3x3

        w1 = self._c3w(conv1, False)
        w2 = self._c3w(conv2, False)
        out = resblock3x3(x.tensor, w1, w2, x.batch, x.height, x.width, x.channels,
                          relu_out=relu_out, rm=rm, fidelity=self._mega_fidelity())
        return FeatureMap(out, x.batch, x.height, x.width, x.channels)

    def resblock(self, prefix: str, x: FeatureMap, relu_out: bool = True, rm: bool = False) -> FeatureMap:
        c1, c2 = f"{prefix}/a/a.0", f"{prefix}/b/b.0"
        if self._rb3_ok(x) and self._rb3_geom(c1, x.channels) and self._rb3_geom(c2, x.channels):
            return self.resblock_rb3(c1, c2, x, relu_out=relu_out, rm=rm)
        if self.c3_ok(x, x.channels) and self.c3_geom(c1) and self.c3_geom(c2):
            a = self.conv3(c1, x)
            out = self.conv3(c2, a, relu=relu_out, residual=x, rm=rm)
            a.deallocate()
            return out
        a = self.conv(c1, "relu")(x)
        b = self.conv(c2)(a)
        a.deallocate()
        out = residual_add(b, x, "relu" if relu_out else None)
        b.deallocate()
        return out

    def resize_conv1_add(self, x: FeatureMap, h: FeatureMap, module: str) -> FeatureMap:
        """``resize_nearest(x, h.H, h.W) + conv1x1(h)`` as one tt/fused.py ``up2_tile`` kernel (staying 100% in TILE
        layout when ``h.H in {2*x.H, 2*x.H - 1}`` and ``h.W == 2*x.W``) or ``gather_add`` fallback."""
        ttnn = _ttnn()
        from .fused import gather_add, gather_mm_weights, up2_tile

        key = f"gmm.{module}"
        if key not in self._const:
            import torch

            p = self._params(module)
            if tuple(p.weight.shape[2:]) != (1, 1) or tuple(p.stride) != (1, 1):
                raise ValueError(f"{module}: not a 1x1 / s1 conv")
            self._const[key] = ttnn.from_torch(
                torch.from_numpy(gather_mm_weights(p.weight[:, :, 0, 0], p.bias)).to(torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        if (h.width == 2 * x.width and h.height in (2 * x.height, 2 * x.height - 1)
                and self._u2_ok(x, h=h, out_height=h.height)):
            out = up2_tile(x.tensor, x.batch, x.height, x.width, h=h.tensor, w=self._const[key], out_height=h.height)
            return FeatureMap(out, h.batch, h.height, h.width, x.channels)
        ikey = f"nearest32.{x.batch}.{x.height}.{x.width}.{h.height}.{h.width}"
        idx = self._upload(ikey, nearest_rows(x.batch, x.height, x.width, h.height, h.width).reshape(-1, 32),
                           "uint32", "row_major")
        out = gather_add(self._rm(x.tensor), idx, h=h.tensor, w=self._const[key])
        return FeatureMap(out, h.batch, h.height, h.width, x.channels)

    def resize_rows(self, x: FeatureMap, h_out: int, w_out: int) -> FeatureMap:
        """Nearest (asymmetric, floor) resize by a constant row gather (any size ratio; exact)."""
        ttnn = _ttnn()
        key = f"nearest.{x.batch}.{x.height}.{x.width}.{h_out}.{w_out}"
        idx = self._upload(key, nearest_rows(x.batch, x.height, x.width, h_out, w_out), "uint32", "row_major")
        t = x.tensor if x.tensor.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.to_layout(x.tensor, ttnn.ROW_MAJOR_LAYOUT)
        t = ttnn.reshape(t, (1, 1, x.rows, x.channels))
        out = gather_rows(idx, t)
        return FeatureMap(out, x.batch, h_out, w_out, x.channels)

    def _u2_ok(self, x: FeatureMap, z: Optional[FeatureMap] = None, h: Optional[FeatureMap] = None,
               out_height: Optional[int] = None) -> bool:
        """Whether tt/fused.py up2_tile takes this up-sampling (bf16 TILE x, HO in {2*H, 2*H - 1}, output rows a
        multiple of 32, C <= 256; z may be L1-sharded, h interleaved)."""
        if not self.fused or os.environ.get("METEOR2_FUSED_U2", "1") == "0":
            return False
        ttnn = _ttnn()
        ho = 2 * x.height if out_height is None else int(out_height)
        if ho not in (2 * x.height, 2 * x.height - 1) or ho <= 0:
            return False
        ro = x.batch * ho * (2 * x.width)
        xt = x.tensor
        if (xt.layout != ttnn.TILE_LAYOUT or xt.dtype != ttnn.bfloat16 or xt.memory_config().is_sharded()
                or int(xt.shape[-2]) != x.rows or ro % 32 or (x.channels + 31) // 32 > 8):
            return False
        if z is not None:
            zt = z.tensor
            if zt.layout != ttnn.TILE_LAYOUT or zt.dtype != ttnn.bfloat16 or tuple(zt.shape)[-2:] != (ro, x.channels):
                return False
        if h is not None:
            ht = h.tensor
            if (ht.layout != ttnn.TILE_LAYOUT or ht.dtype != ttnn.bfloat16 or ht.memory_config().is_sharded()
                    or int(ht.shape[-2]) != ro or h.height != ho or h.width != 2 * x.width):
                return False
        return True

    def up2_add(self, x: FeatureMap, z: Optional[FeatureMap] = None) -> FeatureMap:
        """Nearest 2x up-sampling of ``x`` (+ ``z``): ``upsample_nearest`` (+ ``residual_add``) or, fused,
        ``up2_tile`` on TILE maps (no row-major copy, no index table) / ``gather_add`` fallback."""
        if not self.fused:
            up = upsample_nearest(x, 2)
            return up if z is None else residual_add(up, z)
        if self._u2_ok(x, z=z):
            from .fused import up2_tile

            out = up2_tile(x.tensor, x.batch, x.height, x.width, z=None if z is None else z.tensor)
            return FeatureMap(out, x.batch, 2 * x.height, 2 * x.width, x.channels)
        from .fused import gather_add, upsample_index

        idx = self._upload(f"up2.{x.batch}.{x.height}.{x.width}",
                           upsample_index(x.batch, x.height, x.width, 2), "uint32", "row_major")
        out = gather_add(self._rm(x.tensor), idx, None if z is None else z.tensor)
        return FeatureMap(out, x.batch, 2 * x.height, 2 * x.width, x.channels)

    def gmm_ok(self, h: FeatureMap) -> bool:
        """Whether a 1x1 conv on ``h`` can run inside an up-sampling's gather + add (megakernel profile)."""
        ttnn = _ttnn()
        return (self.fused and os.environ.get("METEOR2_FUSED_GMM", "1") != "0" and h.tensor.layout == ttnn.TILE_LAYOUT
                and h.tensor.dtype == ttnn.bfloat16 and not h.tensor.memory_config().is_sharded()
                and tuple(h.tensor.shape)[-2:] == (h.batch * h.height * h.width, h.channels))

    def up2_conv1_add(self, x: FeatureMap, h: FeatureMap, module: str) -> FeatureMap:
        """``up2(x) + conv1x1(h)`` (no activation) as one tt/fused.py ``up2_tile`` (mode 2) / ``gather_add`` kernel:
        the 1x1 conv computed next to the up-sampled rows in fp32 DEST, never written to DRAM."""
        ttnn = _ttnn()
        from .fused import gather_add, gather_mm_weights, up2_tile, upsample_index

        key = f"gmm.{module}"
        if key not in self._const:
            import torch

            p = self._params(module)
            if tuple(p.weight.shape[2:]) != (1, 1) or tuple(p.stride) != (1, 1):
                raise ValueError(f"{module}: not a 1x1 / s1 conv")
            self._const[key] = ttnn.from_torch(
                torch.from_numpy(gather_mm_weights(p.weight[:, :, 0, 0], p.bias)).to(torch.bfloat16),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        if self._u2_ok(x, h=h):
            out = up2_tile(x.tensor, x.batch, x.height, x.width, h=h.tensor, w=self._const[key])
            return FeatureMap(out, x.batch, 2 * x.height, 2 * x.width, x.channels)
        idx = self._upload(f"up2.{x.batch}.{x.height}.{x.width}", upsample_index(x.batch, x.height, x.width, 2),
                           "uint32", "row_major")
        out = gather_add(self._rm(x.tensor), idx, h=h.tensor, w=self._const[key])
        return FeatureMap(out, x.batch, 2 * x.height, 2 * x.width, x.channels)

    @staticmethod
    def _rm(t):
        ttnn = _ttnn()
        return t if t.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)

    # ------------------------------------------------------------------ stages
    def fused_stem_call(self, x: FeatureMap) -> FeatureMap:
        """The stem kernel on the space-to-depth input: uint8 or bf16 rows ``[N * H, W * 12]``;
        pixel rows ``[N * H * W, 12]`` (dev scripts) are re-paged first."""
        ttnn = _ttnn()
        from .fused import stem as fused_stem

        rows = (1, 1, x.batch * x.height, x.width * x.channels)
        t = x.tensor
        if tuple(t.shape) != rows:
            t = ttnn.reshape(t, rows)
        out = fused_stem(t, self.stem_w, x.batch, x.height, x.width, fidelity=self._mega_fidelity())
        return FeatureMap(out, x.batch, (x.height - 3) // 2, (x.width - 3) // 2, 64)

    def image(self, x: FeatureMap, taps: Optional[dict] = None):
        ttnn = _ttnn()
        if x.tensor.dtype == ttnn.uint8 and not self.fused_stem:                 # raw camera bytes: exact cast
            if self._small_grid or int(x.tensor.shape[-1]) % 32 != 0:
                from .fused import u8_to_bf16_rm

                x = x.with_tensor(u8_to_bf16_rm(x.tensor))
            else:
                x = x.with_tensor(ttnn.typecast(x.tensor, ttnn.bfloat16))
        if self.fused_stem:
            s = self.fused_stem_call(x)
        else:
            if self.stem_tile and x.tensor.layout != ttnn.TILE_LAYOUT:          # large-kernel convs read TILE 2x faster
                x = x.with_tensor(ttnn.to_layout(x.tensor, ttnn.TILE_LAYOUT))
            s = self.stem(x)
        if (self._mega_backbone_2 is not None and s.batch == 8 and s.height == 162 and s.width == 288
                and s.channels == 64):
            from .megakernel import allocate_tile_buf

            c1 = s
            for blk in self.stages.stages[0]:
                prev = c1
                c1 = blk(prev)
                prev.deallocate()
            c2_t = allocate_tile_buf(self.device, 8, 81, 144, 128)
            l3_s0_t = allocate_tile_buf(self.device, 8, 41, 72, 256)
            l3_s1_t = allocate_tile_buf(self.device, 8, 41, 72, 256)
            c3_t = allocate_tile_buf(self.device, 8, 41, 72, 256)
            c4_t = allocate_tile_buf(self.device, 8, 21, 36, 512)
            l4_t = allocate_tile_buf(self.device, 8, 21, 36, 128)
            self._mega_backbone_2.run(
                {"c1": c1.tensor, "c2": c2_t, "l3_s0": l3_s0_t, "l3_s1": l3_s1_t}, out_name="l3_s1"
            )
            self._mega_backbone_3.run(
                {"l3_s0": l3_s0_t, "l3_s1": l3_s1_t, "c3": c3_t}, out_name="c3"
            )
            l3_s0_t.deallocate()
            l3_s1_t.deallocate()
            self._mega_backbone_4.run({"c3": c3_t, "c4": c4_t, "lat4": l4_t}, out_name="lat4")
            c2 = FeatureMap(c2_t, 8, 81, 144, 128)
            c3 = FeatureMap(c3_t, 8, 41, 72, 256)
            c4 = FeatureMap(c4_t, 8, 21, 36, 512)
            l4 = FeatureMap(l4_t, 8, 21, 36, 128)
            if taps is not None:
                taps.update({"img.c1": c1, "img.c2": c2, "img.c3": c3, "img.c4": c4})
        else:
            c1, c2, c3, c4 = self.stages(s, keep=(0, 1, 2, 3), free_input=True)
            if taps is not None:
                taps.update({"img.c1": c1, "img.c2": c2, "img.c3": c3, "img.c4": c4})
            l4 = self.conv("lat4")(c4)
        if taps is None:
            c4.deallocate()
        if self.gmm_ok(c3) and c3.rows % 32 == 0:
            p3 = self.resize_conv1_add(l4, c3, "lat3")
        else:
            lat3 = self.conv("lat3")(c3)
            r4 = self.resize_rows(l4, c3.height, c3.width)
            p3 = residual_add(lat3, r4)
            lat3.deallocate()
            r4.deallocate()
        l4.deallocate()
        if taps is None:
            c3.deallocate()
        if self.gmm_ok(c2) and c2.rows % 32 == 0:
            p2 = self.resize_conv1_add(p3, c2, "lat2")
        else:
            lat2 = self.conv("lat2")(c2)
            r3 = self.resize_rows(p3, c2.height, c2.width)
            p2 = residual_add(lat2, r3)
            lat2.deallocate()
            r3.deallocate()
        p3.deallocate()
        if taps is None:
            c2.deallocate()
        if (self._mega_smooth is not None and p2.batch == 8 and p2.height == 81 and p2.width == 144
                and p2.channels == 128 and p2.tensor.layout == ttnn.TILE_LAYOUT):
            from .megakernel import allocate_tile_buf

            sm_t = allocate_tile_buf(self.device, 8, 81, 144, 128)
            self._mega_smooth.run({"p2": p2.tensor, "sm": sm_t}, out_name="sm")
            sm = FeatureMap(sm_t, 8, 81, 144, 128)
        else:
            sm = self.conv("smooth/smooth.0", "relu")(p2)
        p2.deallocate()
        if self.gmm_ok(c1):                         # lat1 (1x1) inside the up-sampling's gather + add
            p1 = self.up2_conv1_add(sm, c1, "lat1")
        elif self.fused:
            lat1 = self.conv("lat1")(c1)
            p1 = self.up2_add(sm, lat1)
            lat1.deallocate()
        else:
            up = upsample_nearest(sm, 2)
            lat1 = self.conv("lat1")(c1)
            p1 = residual_add(up, lat1)
            up.deallocate()
            lat1.deallocate()
        sm.deallocate()
        fx = self.resblock("f_x", p1)
        p1.deallocate()
        if taps is not None:
            taps["img.fpn"] = fx
        return c1, fx

    def heads2d(self, c1: FeatureMap, fx: FeatureMap, taps: Optional[dict] = None):
        ttnn = _ttnn()
        pw = self.fused_pw and taps is None and fx.tensor.layout == ttnn.TILE_LAYOUT \
            and not fx.tensor.memory_config().is_sharded()
        sp = None
        if not pw:
            seg = self._convs["seg2d.pad32"](fx)                                 # fp32 logits, 32 channels
            sp_f32 = ttnn.softmax(seg.tensor, dim=-1)
            seg.deallocate()
            sp = seg.with_tensor(ttnn.typecast(sp_f32, ttnn.bfloat16))
            ttnn.deallocate(sp_f32)
        if self.merge_siblings:                     # ctx.0 and depth.0 read fx: one 3x3 conv, 96 | 96 channels
            c0, d0 = split_channels(self._sibling("fx3x3", ("ctx/ctx.0/ctx.0.0", "depth.0/depth.0.0"))(fx), (96, 96))
        else:
            if self.c3_ok(fx, 192):                 # both 128 -> 96 convs on fx in one pass (fx read once)
                c0, d0 = self.conv3(("ctx/ctx.0/ctx.0.0", "depth.0/depth.0.0"), fx, split=96)
            else:
                c0, d0 = self.conv("ctx/ctx.0/ctx.0.0", "relu")(fx), self.conv("depth.0/depth.0.0", "relu")(fx)
        if pw:                                      # seg2d softmax -> segproj, + ctx.1(c0): one kernel
            from .fused import pointwise_softmax

            ctx = c0.with_tensor(pointwise_softmax(fx.tensor, self.pw_ctx, 1, c0.tensor, 2), channels=64)
            c0.deallocate()
        else:
            ctx1 = self.conv("ctx/ctx.1")(c0)
            c0.deallocate()
            segp = self._convs["segproj.pad32"](sp)
            if taps is None and sp is not None:
                sp.deallocate()
            ctx = residual_add(ctx1, segp)
            ctx1.deallocate()
            segp.deallocate()
        # polar_rm: ctx (pp_mix conv2) and prob written row-major (the polar kernel reads 4 columns per 512 B)
        rm = pw and self.polar_rm and ctx.width % 32 == 0 and self.c3_ok(ctx, 64) and ctx.channels == 64
        ctx_in = ctx
        ctx = self.resblock("pp_mix", ctx_in, relu_out=False, rm=rm)
        ctx_in.deallocate()
        d = self.resblock("depth_x", d0)
        d0.deallocate()
        if pw:                                      # depth.1 + softmax over the 64 bins + bf16: one kernel
            prob = d.with_tensor(pointwise_softmax(d.tensor, self.pw_depth, 2, rm=rm), channels=64)
        else:
            dl = self.conv("depth.1", output_dtype="float32")(d)
            sm_d = ttnn.softmax(dl.tensor, dim=-1)
            dl.deallocate()
            prob = dl.with_tensor(ttnn.typecast(sm_d, ttnn.bfloat16))
            ttnn.deallocate(sm_d)
        d.deallocate()
        if (self.fused and self.form == "gather" and self.gws and os.environ.get("METEOR2_FUSED_P1X1", "1") != "0"
                and c1.tensor.layout == ttnn.TILE_LAYOUT and c1.tensor.dtype == ttnn.bfloat16
                and not c1.tensor.memory_config().is_sharded() and c1.channels == 64):
            from .fused import linear_relu_rm, linear_relu_weights

            if "paint.0.p1x1" not in self._const:
                import torch

                pp = self._params("paint/paint.0")
                self._const["paint.0.p1x1"] = ttnn.from_torch(
                    torch.from_numpy(linear_relu_weights(pp.weight, pp.bias)).to(torch.bfloat16)[None, None],
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
            pt = linear_relu_rm(c1.tensor, self._const["paint.0.p1x1"], c1.channels, C.C_PAINT,
                                relu=True, fidelity=self._mega_fidelity(),
                                memory_config=ttnn.L1_MEMORY_CONFIG if self.paint_l1 else ttnn.DRAM_MEMORY_CONFIG)
            paint = FeatureMap(pt, c1.batch, c1.height, c1.width, C.C_PAINT)
        else:
            paint = self.conv("paint/paint.0", "relu")(c1)
        if taps is not None:
            taps.update({"ctx": ctx, "depth.prob": prob, "paint.feat": paint, "seg2d.prob": sp})
        return ctx, prob, paint

    def polar(self, ctx: FeatureMap, prob: FeatureMap):
        """[8, 64 bins, 288 cols, 64 ch] ROW_MAJOR: sum over image rows of prob x ctx per (camera, column) (x 0.5
        is folded into the lift's 1 / count)."""
        ttnn = _ttnn()
        n, h, w = ctx.batch, ctx.height, ctx.width
        pol_mc = ttnn.L1_MEMORY_CONFIG if self.polar_l1 else ttnn.DRAM_MEMORY_CONFIG
        if ctx.tensor.layout == ttnn.ROW_MAJOR_LAYOUT and prob.tensor.layout == ttnn.ROW_MAJOR_LAYOUT \
                and list(ctx.tensor.shape) == list(prob.tensor.shape) == [1, 1, n * h * w // 32, 2048]:
            # heads2d wrote both row-major (fused.rm_blocks): tt/fused.py polar_rm, the same products
            from .fused import polar_rm

            return polar_rm(ctx.tensor, prob.tensor, n, h, w, memory_config=pol_mc)
        if self.fused and w % 32 == 0 and ctx.tensor.layout == ttnn.TILE_LAYOUT \
                and prob.tensor.layout == ttnn.TILE_LAYOUT:
            # one kernel (tt/fused.py polar): the columns gathered in L1, tilize, transpose, matmul, row scatter;
            # bit for bit what the permutes + matmul below give
            from .fused import polar as fused_polar

            return fused_polar(ctx.tensor, prob.tensor, n, h, w, memory_config=pol_mc)

        def per_column(fm: FeatureMap):
            if fm.tensor.layout == ttnn.TILE_LAYOUT and w % 32 == 0:
                # TILE permute straight to [8, 288, 162 (-> 192), C]: no untilize / RM permute / tilize (5.96 -> 3.60 ms
                # for the stage, the same products: scripts/dev_polar_tile.py)
                t = ttnn.permute(ttnn.reshape(fm.tensor, (n, h, w, fm.channels)), (0, 2, 1, 3))
                return ttnn.reshape(t, (n * w, h, fm.channels))
            t = ttnn.reshape(self._rm(fm.tensor), (n, h, w, fm.channels))
            t = ttnn.permute(t, (0, 2, 1, 3))                                     # [8, 288, 162, C]
            t = ttnn.reshape(t, (n * w, h, fm.channels))
            return ttnn.to_layout(t, ttnn.TILE_LAYOUT)

        pc = per_column(prob)
        cc = per_column(ctx)
        pt = ttnn.transpose(pc, -2, -1)                                          # [2304, 64 b, 192]
        ttnn.deallocate(pc)
        # ttnn's default program for this batched shape runs 36x slower (11.8 vs 0.32 ms, scripts/dev_bench_polar.py)
        m = ttnn.matmul(pt, cc, dtype=ttnn.bfloat16, compute_kernel_config=self._ckc("HiFi4"),
                        program_config=polar_program_config(n * w, self.device))  # [2304, 64 b, 64 c]
        ttnn.deallocate(pt)
        ttnn.deallocate(cc)
        m = ttnn.reshape(self._rm(m), (n, w, C.N_BINS, C.C_CTX))
        # the gather kernel reads its rows at random: from L1 3x faster than from DRAM (scripts/dev_gws.py)
        return ttnn.permute(m, (0, 2, 1, 3), memory_config=pol_mc)               # [8, 64, 288, 64]

    def _ckc(self, fidelity: str = "HiFi4"):
        from ..ttaw.precision import compute_kernel_config

        return compute_kernel_config(fidelity, fp32_acc=True, packer_l1_acc=True)

    def lift_gather(self, polar, tabs: Optional[dict] = None):
        ttnn = _ttnn()
        tabs = self._dev_tables if tabs is None else tabs
        if self.lift_mode == "taps" and self.gws:
            from ..host.calib import LIFT_ROWS
            from .gws import gather_wsum

            rows = ttnn.reshape(polar, (1, 1, LIFT_ROWS, C.C_CTX))
            out = gather_wsum(rows, tabs["glidx"], tabs["glw"], taps=4 * self.lift_cams)
            return FeatureMap(out, 1, C.BEV_H, C.BEV_W, C.C_CTX)
        if self.lift_mode == "taps":
            from ..host.calib import LIFT_ROWS, LIFT_SENTINEL

            k = 4 * self.lift_cams
            rows = ttnn.reshape(polar, (1, 1, LIFT_ROWS, C.C_CTX))
            table = ttnn.pad(rows, [(0, 0), (0, 0), (0, 1), (0, 0)], 0.0)        # + the zero (sentinel) row
            g = ttnn.embedding(tabs["lidx"], table, layout=ttnn.TILE_LAYOUT, padding_idx=LIFT_SENTINEL,
                               embeddings_type=ttnn.EmbeddingsType.PADDED)
            ttnn.deallocate(table)
            g = ttnn.reshape(g, (1, 1, k * C.BEV_CELLS, C.C_CTX))
            p = ttnn.multiply(g, tabs["lw"])
            ttnn.deallocate(g)
            out = ttnn.sum(ttnn.reshape(p, (k, 1, C.BEV_CELLS, C.C_CTX)), dim=0, keepdim=True)
            ttnn.deallocate(p)
            return FeatureMap(out, 1, C.BEV_H, C.BEV_W, C.C_CTX)
        raise ValueError(f"lift mode {self.lift_mode!r}")

    def paint_gather(self, paint: FeatureMap, tabs: Optional[dict] = None):
        ttnn = _ttnn()
        tabs = self._dev_tables if tabs is None else tabs
        if self.gws:
            from .gws import gather_wsum

            t = paint.tensor
            target_mc = ttnn.L1_MEMORY_CONFIG if self.paint_l1 else ttnn.DRAM_MEMORY_CONFIG
            # the table in L1 on large grids (random row reads: 0.47 -> 0.19 ms); DRAM on small grids
            if t.layout == ttnn.ROW_MAJOR_LAYOUT and t.memory_config() == target_mc:
                table = t
            elif t.layout != ttnn.ROW_MAJOR_LAYOUT:
                table = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=target_mc)
            else:
                table = ttnn.to_memory_config(t, target_mc)
            out = gather_wsum(table, tabs["gpidx"], tabs["gpw"], taps=self.paint_slots)
            if table is not t:
                ttnn.deallocate(table)
            return FeatureMap(out, 1, C.BEV_H, C.BEV_W, C.C_PAINT)
        table = with_zero_rows(paint.tensor, 1)                                   # [1, 1, 373249, 32] RM
        g = gather_rows(tabs["pidx"], table, sentinel=paint.rows)                # [1, 1, S*100000, 32]
        ttnn.deallocate(table)
        s = self.paint_slots
        g = ttnn.reshape(g, (1, s, C.BEV_CELLS, C.C_PAINT))
        acc = ttnn.sum(g, dim=1, keepdim=True) if s > 1 else ttnn.reshape(g, (1, 1, C.BEV_CELLS, C.C_PAINT))
        out = ttnn.multiply(acc, tabs["pinv"])
        return FeatureMap(out, 1, C.BEV_H, C.BEV_W, C.C_PAINT)

    def occ_crop(self, fuse: FeatureMap) -> FeatureMap:
        ttnn = _ttnn()
        if (self.fused and os.environ.get("METEOR2_FUSED_CROP", "1") != "0"
                and fuse.tensor.layout == ttnn.TILE_LAYOUT and fuse.tensor.dtype == ttnn.bfloat16
                and not fuse.tensor.memory_config().is_sharded() and fuse.channels % 32 == 0):
            from .fused import crop_tile

            out = crop_tile(fuse.tensor, C.BEV_H, C.BEV_W, C.OCC_ROWS[0], C.OCC_H,
                            C.OCC_COLS[0], C.OCC_W, fuse.channels)
            return FeatureMap(out, 1, C.OCC_H, C.OCC_W, fuse.channels)
        rm = self._rm(fuse.tensor)
        t = ttnn.slice(ttnn.reshape(rm, (1, C.BEV_H, C.BEV_W, fuse.channels)),
                       (0, C.OCC_ROWS[0], C.OCC_COLS[0], 0), (1, C.OCC_ROWS[1], C.OCC_COLS[1], fuse.channels))
        if rm is not fuse.tensor:
            ttnn.deallocate(rm)
        out = ttnn.to_layout(ttnn.reshape(t, (1, 1, C.OCC_H * C.OCC_W, fuse.channels)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(t)
        return FeatureMap(out, 1, C.OCC_H, C.OCC_W, fuse.channels)

    def bev(self, lift: FeatureMap, pbev: FeatureMap, taps: Optional[dict] = None, *,
            out_targets: Optional[dict] = None, pack_row_elems: int = 0) -> Dict[str, Any]:
        ttnn = _ttnn()
        out: Dict[str, Any] = {}
        if (self._mega_bev_trunk is not None and lift.batch == 1 and lift.height == 400 and lift.width == 250
                and lift.channels == 64 and lift.tensor.layout == ttnn.TILE_LAYOUT):
            from .megakernel import allocate_tile_buf

            b0_t = allocate_tile_buf(self.device, 1, 400, 250, 64)
            b1_t = allocate_tile_buf(self.device, 1, 200, 125, 128)
            ul_t = allocate_tile_buf(self.device, 1, 200, 125, 64)
            e_t = allocate_tile_buf(self.device, 1, 50, 32, 128)
            self._mega_bev_trunk.run({"lift": lift.tensor, "b0": b0_t, "b1": b1_t, "up_lat": ul_t, "e": e_t},
                                     out_name="e")
            b0 = FeatureMap(b0_t, 1, 400, 250, 64)
            b1 = FeatureMap(b1_t, 1, 200, 125, 128)
            up_lat = FeatureMap(ul_t, 1, 200, 125, 64)
            e = FeatureMap(e_t, 1, 50, 32, 128)
            if taps is not None:
                taps.update({"bev.b0": b0, "bev.b1": b1})
            u = self.up2_add(up_lat, b0)
            up_lat.deallocate()
            if taps is None:
                b0.deallocate()
        else:
            b0_0 = self.conv("b0/b0.0/b0.0.0", "relu")(lift)
            b0 = self.resblock("b0/b0.1", b0_0)
            b0_0.deallocate()
            b1 = self.conv("b1/b1.0/b1.0.0", "relu")(b0)
            for k in (1, 2, 3):
                b1_prev = b1
                b1 = self.resblock(f"b1/b1.{k}", b1_prev)
                b1_prev.deallocate()
            if taps is not None:
                taps.update({"bev.b0": b0, "bev.b1": b1})
            up_lat = self.conv("up_lat")(b1)
            if self.fused:
                u = self.up2_add(up_lat, b0)
            else:
                up = upsample_nearest(up_lat, 2)
                u = residual_add(b0, up)
                up.deallocate()
            up_lat.deallocate()
            if taps is None:
                b0.deallocate()                         # 12.8 MB L1 (~115 KiB/core), no downstream consumer
            # ego stem + pools (the MLPs run on the host): run right after up_lat so b1 can also be freed from L1
            # before fuse / det / lane / occ (reclaims ~172 KiB/core L1 together with b0).
            e0 = self.conv("ego_stem/ego_stem.0/ego_stem.0.0", "relu")(b1)
            e = self.conv("ego_stem/ego_stem.1/ego_stem.1.0", "relu")(e0)
            e0.deallocate()
        use_ekp = (
            self.ekp_w is not None
            and e.batch == 1 and e.height == 50 and e.width == 32 and e.channels == 128
            and tuple(int(s) for s in e.tensor.shape) == (1, 1, 1600, 128)
            and e.tensor.layout == ttnn.TILE_LAYOUT and e.tensor.dtype == ttnn.bfloat16
            and not e.tensor.memory_config().is_sharded()
            and b1.batch == 1 and b1.height == 200 and b1.width == 125 and b1.channels == 128
            and tuple(int(s) for s in b1.tensor.shape) == (1, 1, 25000, 128)
            and b1.tensor.layout == ttnn.TILE_LAYOUT and b1.tensor.dtype == ttnn.bfloat16
            and not b1.tensor.memory_config().is_sharded()
        )
        if use_ekp:
            from .ego_kin_pool import ego_kin_pool

            out["ego_pool"], out["kin_pool"] = ego_kin_pool(
                e.tensor, b1.tensor, self.ekp_w, self.ekp_scale_bits)
            e.deallocate()
            if taps is None:
                b1.deallocate()                         # 6.4 MB, last consumer finished
        else:
            pm = self._upload("ego_pool_m", ego_pool_matrix()[None, None], "float32")
            ef = ttnn.typecast(e.tensor, ttnn.float32)
            if ef is not e.tensor:
                e.deallocate()
            out["ego_pool"] = ttnn.matmul(pm, ef, dtype=ttnn.float32,
                                          compute_kernel_config=self._ckc("HiFi4"))
            ttnn.deallocate(ef)
            tok = self.conv("ego_kin_bevtok", precision=self.head_precision, output_dtype="float32")(b1)
            if taps is None:
                b1.deallocate()                         # 6.4 MB L1 (~57 KiB/core), last consumer finished
            ph, pw = self.w.kin_pool()
            if self.fused:
                # separable P_h @ tok @ P_w (height first: [16, 200] @ [200, 2000] across 63 N-tiles, then 16 batches of
                # [10, 125] @ [125, 16]; replaces a 16 MB [160, 25000] matmul on 5 cores)
                pht = self._upload("kin_pool_ph", np.ascontiguousarray(ph, np.float32)[None, None], "float32")
                pwt = self._upload("kin_pool_pw16",
                                   np.ascontiguousarray(np.broadcast_to(pw.T[None, None], (1, 16, 10, 125)), np.float32),
                                   "float32")
                if self._grid_x >= 8 and self._grid_y >= 2:
                    kgrid = (8, 2)
                elif self._grid_x >= 4 and self._grid_y >= 4:
                    kgrid = (4, 4)
                else:
                    kgrid = None
                pc = (ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=kgrid, in0_block_w=4, out_subblock_h=1, out_subblock_w=1,
                    per_core_M=1, per_core_N=1) if kgrid is not None else None)
                kt_rm = ttnn.to_layout(tok.tensor, ttnn.ROW_MAJOR_LAYOUT)
                if kt_rm is not tok.tensor:
                    tok.deallocate()
                kt0 = ttnn.to_layout(ttnn.reshape(kt_rm, (1, 1, 200, 2000)), ttnn.TILE_LAYOUT)
                ttnn.deallocate(kt_rm)
                kt1 = ttnn.matmul(pht, kt0, dtype=ttnn.float32, compute_kernel_config=self._ckc("HiFi4"))
                ttnn.deallocate(kt0)
                kt1_rm = ttnn.to_layout(kt1, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(kt1)
                kt1_t = ttnn.to_layout(ttnn.reshape(kt1_rm, (1, 16, 125, 16)), ttnn.TILE_LAYOUT)
                ttnn.deallocate(kt1_rm)
                kt2 = ttnn.matmul(pwt, kt1_t, dtype=ttnn.float32, compute_kernel_config=self._ckc("HiFi4"), program_config=pc)
                ttnn.deallocate(kt1_t)
                out["kin_pool"] = ttnn.reshape(ttnn.to_layout(kt2, ttnn.ROW_MAJOR_LAYOUT), (1, 1, 160, 16))
                ttnn.deallocate(kt2)
            else:
                km = self._upload("kin_pool_m", kin_pool_matrix(ph, pw)[None, None], "float32")
                out["kin_pool"] = ttnn.matmul(km, tok.tensor, dtype=ttnn.float32, compute_kernel_config=self._ckc("HiFi4"))
                tok.deallocate()
        used_mega_heads = (self._mega_bev_heads is not None and u.batch == 1 and u.height == 400 and u.width == 250
                           and u.channels == 64 and u.tensor.layout == ttnn.TILE_LAYOUT)
        if used_mega_heads:
            from .megakernel import allocate_tile_buf

            fuse_t = allocate_tile_buf(self.device, 1, 400, 250, 96)
            d_t = allocate_tile_buf(self.device, 1, 400, 250, 96)
            t0_t = allocate_tile_buf(self.device, 1, 400, 250, 64)
            l0_t = allocate_tile_buf(self.device, 1, 400, 250, 48)
            self._mega_bev_heads.run({"u": u.tensor, "fuse": fuse_t, "d": d_t, "t0": t0_t, "l0": l0_t}, out_name="l0")
            u.deallocate()
            fuse = FeatureMap(fuse_t, 1, 400, 250, 96)
            d = FeatureMap(d_t, 1, 400, 250, 96)
            t0 = FeatureMap(t0_t, 1, 400, 250, 64)
            l0 = FeatureMap(l0_t, 1, 400, 250, 48)
        else:
            if self.fused:
                f = self.conv3_or("fuse/fuse.0/fuse.0.0", u)
            else:
                f = self.conv("fuse/fuse.0/fuse.0.0", "relu")(u)
            u.deallocate()
            fuse = self.resblock("fuse/fuse.1", f)
            f.deallocate()
            if self.merge_siblings:                     # det.0, traj.0, lane.0 read fuse: one 3x3 conv, 96 | 64 | 48
                sib = self._sibling("fuse3x3", ("det/det.0/det.0.0", "traj/traj.0/traj.0.0", "lane.0/lane.0.0"))(fuse)
                d, t0, l0 = split_channels(sib, (96, 64, 48))
                sib.deallocate()
            else:
                d = self.conv3_or("det/det.0/det.0.0", fuse)
                t0 = self.conv3_or("traj/traj.0/traj.0.0", fuse)
                l0 = self.conv3_or("lane.0/lane.0.0", fuse)
            d1 = self.resblock("det/det.1", d)
            d.deallocate()
            d = self.resblock("det/det.2", d1)
            d1.deallocate()
        if taps is not None:
            taps.update({"bev.fuse": fuse, "det.feat": d})
        if self.rows_w is not None and all(t.tensor.layout == ttnn.TILE_LAYOUT and not t.tensor.memory_config().is_sharded()
                                           for t in (fuse, d, t0)):
            from .fused import box_rows

            if out_targets is not None and "rows_hi" in out_targets and "rows_lo" in out_targets:
                out["rows_hi"], out["rows_lo"], out["hm0"], out["hm1"] = box_rows(
                    fuse.tensor, d.tensor, t0.tensor, self.rows_w,
                    rows_hi=out_targets["rows_hi"], rows_lo=out_targets["rows_lo"],
                    pack_row_elems=pack_row_elems)
            else:
                out["rows"], out["hm0"], out["hm1"] = box_rows(
                    fuse.tensor, d.tensor, t0.tensor, self.rows_w, pack_row_elems=pack_row_elems)
            t0.deallocate()
        else:
            rows = self.box_rows([fuse, d, t0])                                   # fp32 [100000, 64]
            t0.deallocate()
            out["rows"] = rows.tensor
            # heat logits class-major as two flat ROW_MAJOR rows (an RM reshape of [2, 100000] into one row stages its
            # 800 KB page in L1 and fails; ttaw.trace.pack_outputs cuts flat rows into chunks itself)
            hm = ttnn.to_layout(ttnn.slice(ttnn.transpose(rows.tensor, -2, -1), (0, 0, 0, 0), (1, 1, 2, C.BEV_CELLS)),
                                ttnn.ROW_MAJOR_LAYOUT)
            out["hm0"] = ttnn.slice(hm, (0, 0, 0, 0), (1, 1, 1, C.BEV_CELLS))
            out["hm1"] = ttnn.slice(hm, (0, 0, 1, 0), (1, 1, 2, C.BEV_CELLS))
            ttnn.deallocate(hm)
        if taps is None:
            d.deallocate()
        # lanes at 800 x 500
        if not used_mega_heads:
            l0_prev = l0
            l0 = self.resblock("seg_x0", l0_prev)
            l0_prev.deallocate()
        if (self.gf_w0 is not None and pbev.batch == 1 and l0.batch == 1
                and pbev.height == l0.height and pbev.width == l0.width
                and 1 <= pbev.channels <= 32 and 33 <= l0.channels <= 64
                and pbev.tensor.layout == ttnn.TILE_LAYOUT and pbev.tensor.dtype == ttnn.bfloat16
                and not pbev.tensor.memory_config().is_sharded()
                and l0.tensor.layout == ttnn.TILE_LAYOUT and l0.tensor.dtype == ttnn.bfloat16
                and not l0.tensor.memory_config().is_sharded()
                and (4 * pbev.height * pbev.width) % 32 == 0):
            from .fused import gipm_fuse

            a13_t = gipm_fuse(pbev.tensor, l0.tensor, self.gf_w0, self.gf_w1, pbev.height, pbev.width)
            a13 = FeatureMap(a13_t, 1, 2 * pbev.height, 2 * pbev.width, l0.channels)
        else:
            pu = self.up2_add(pbev)
            if (self._mega_gipm is not None and pu.batch == 1 and pu.height == 800 and pu.width == 500
                    and pu.channels == 32 and pu.tensor.layout == ttnn.TILE_LAYOUT):
                from .megakernel import allocate_tile_buf

                h_t = allocate_tile_buf(self.device, 1, 800, 500, 48)
                self._mega_gipm.run({"pu": pu.tensor, "h": h_t}, out_name="h")
                h = FeatureMap(h_t, 1, 800, 500, 48)
            else:
                h = self.conv3_or("gipm_proj/gipm_proj.0/gipm_proj.0.0", pu) if self.fused \
                    else self.conv("gipm_proj/gipm_proj.0/gipm_proj.0.0", "relu")(pu)
            pu.deallocate()
            if self.gmm_ok(h):                      # gipm_proj.1 (1x1) inside the up-sampling's gather + add
                a13 = self.up2_conv1_add(l0, h, "gipm_proj/gipm_proj.1")
                h.deallocate()
            else:
                g = self.conv("gipm_proj/gipm_proj.1")(h)
                h.deallocate()
                a13 = self.up2_add(l0, g)
                g.deallocate()
        l0.deallocate()
        if (self._mega_seg is not None and a13.batch == 1 and a13.height == 800 and a13.width == 500
                and a13.channels == 48 and a13.tensor.layout == ttnn.TILE_LAYOUT):
            from .megakernel import allocate_tile_buf

            s_t = allocate_tile_buf(self.device, 1, 800, 500, 32)
            self._mega_seg.run({"a13": a13.tensor, "s": s_t}, out_name="s")
            s = FeatureMap(s_t, 1, 800, 500, 32)
        else:
            su = self.conv3_or("seg_up/seg_up.0", a13)
            s = self.resblock("seg_x1", su)
            su.deallocate()
        if (self.lh_w is not None and taps is None and a13.tensor.layout == ttnn.TILE_LAYOUT
                and s.tensor.layout == ttnn.TILE_LAYOUT and not a13.tensor.memory_config().is_sharded()
                and not s.tensor.memory_config().is_sharded()):
            from .fused import lane_head

            out["lane"] = lane_head(a13.tensor, s.tensor, self.lh_w, a13.height, a13.width, C.N_LANE_CLASSES,
                                    pack_u8=bool(pack_row_elems == 1024))
            a13.deallocate()
            s.deallocate()
        else:
            l2 = self._convs["lane.2.pad32"](a13)
            if taps is not None:
                taps["lane.up"] = a13
            else:
                a13.deallocate()
            so = self._convs["seg_o.pad32"](s)
            s.deallocate()
            if self.fused and taps is None:                 # the sum and the argmax as one kernel (tt/fused.py)
                from .fused import lane_argmax

                out["lane"] = lane_argmax(l2.tensor, so.tensor)
            else:
                lane = residual_add(l2, so)
                if taps is not None:
                    taps["lane.logits"] = lane
                out["lane"] = channel_argmax(lane.tensor, 32)                         # [1, 1, 400000, 1] fp32 class
                if taps is None:
                    lane.deallocate()
            l2.deallocate()
            so.deallocate()
        # occupancy
        c = self.occ_crop(fuse)
        if taps is None:
            fuse.deallocate()
        if (self._mega_occ is not None and c.batch == 1 and c.height == 200 and c.width == 200
                and c.channels == 96 and c.tensor.layout == ttnn.TILE_LAYOUT):
            from .megakernel import allocate_tile_buf

            o_t = allocate_tile_buf(self.device, 1, 200, 200, 128)
            self._mega_occ.run({"c": c.tensor, "o": o_t}, out_name="o")
            c.deallocate()
            o = FeatureMap(o_t, 1, 200, 200, 128)
        else:
            o = self.conv("occ_stem/occ_stem.0", "relu")(c)
            c.deallocate()
            m0 = self.conv("occ_mid/occ_mid.0/occ_mid.0.0", "relu")(o)
            m = self.conv("occ_mid/occ_mid.1")(m0)
            m0.deallocate()
            o_prev = o
            o = residual_add(m, o_prev, "relu")
            m.deallocate()
            o_prev.deallocate()
            if self.has_occ_mid2:
                o1 = self.resblock("occ_mid2/occ_mid2.0", o)
                o.deallocate()
                o = self.resblock("occ_mid2/occ_mid2.1", o1)
                o1.deallocate()
        if taps is not None:
            taps["occ.feat"] = o
        if self.ohp_w is not None and taps is None and o.tensor.layout == ttnn.TILE_LAYOUT:
            from .fused import occ_head_post

            out["occ_cls"], out["occ_p"] = occ_head_post(o.tensor, self.ohp_w, C.N_OCC_CLASSES, C.OCC_Z,
                                                         pack_u8=bool(pack_row_elems == 1024))
            o.deallocate()
        else:
            occ = self._convs["occ_head.slabs"](o)
            if taps is None:
                o.deallocate()
            if taps is not None:
                taps["occ.logits"] = occ
            if self.fused:                                  # 82 ops as one kernel (tt/fused.py), bit for bit
                from .fused import occ_post

                out["occ_cls"], out["occ_p"] = occ_post(occ.tensor)
            else:
                out["occ_cls"], out["occ_p"] = occ_classes(occ.tensor)               # [1, 1, 40000, 32] each (z < 16)
            if taps is None:
                occ.deallocate()
        return out

    def host_input(self, imgs: np.ndarray):
        """The device input (torch bf16 rows) and its FeatureMap geometry for this stem mode."""
        if self.stem_mode == "s2d":
            import torch

            return torch.from_numpy(image_input_s2d_u8(imgs)), (C.N_CAM, S2D_H, S2D_W, 12)
        return image_input(imgs), (C.N_CAM, C.IMG_H, C.IMG_W, 3)

    # ------------------------------------------------------------------ whole graph
    def forward(self, img: FeatureMap, taps: Optional[dict] = None, tabs: Optional[dict] = None, *,
                out_targets: Optional[dict] = None, pack_row_elems: int = 0) -> Dict[str, Any]:
        c1, fx = self.image(img, taps)
        ctx, prob, paint = self.heads2d(c1, fx, taps)
        if taps is None:
            c1.deallocate()
            fx.deallocate()
        pol = self.polar(ctx, prob)
        if taps is None:
            ctx.deallocate()
            prob.deallocate()
        if taps is not None:
            taps["lift.polar"] = pol
        if self.form == "gather":
            lift = self.lift_gather(pol, tabs)
            if taps is None:
                _ttnn().deallocate(pol)                     # 19 MB (L1 or DRAM), free before paint_gather / BEV
            pbev = self.paint_gather(paint, tabs)
            if taps is None:
                paint.deallocate()
        else:
            lift = self.vt(pol, scale=0.5)
            if taps is None:
                _ttnn().deallocate(pol)
            pbev = self.gvt(paint)
            if taps is None:
                paint.deallocate()
        if taps is not None:
            taps.update({"lift.bev": lift, "paint.bev": pbev})
        return self.bev(lift, pbev, taps, out_targets=out_targets, pack_row_elems=pack_row_elems)
