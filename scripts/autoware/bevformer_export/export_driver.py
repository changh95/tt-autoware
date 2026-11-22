"""export_driver.py - DerryHub BEVFormer_tensorrt's OWN ONNX export of bevformer_small (plugin variant) on a CPU-only host.

Called by ../bevformer_export_onnx.sh inside the pinned venv (torch 1.12.1+cpu, mmcv-full 1.6.1 CPU build, mmdet 2.25.1). It runs
det2trt.convert.pytorch2onnx.pytorch2onnx(config configs/bevformer/plugin/bevformer_small_trt_p.py, opset 13) as the upstream tools/pth2onnx.py does, with
four environment adaptations that change how the graph is TRACED on a machine without CUDA/TensorRT 8.5, not the graph's structure:
  1. DerryHub loads its own plugin library at import (ctypes.CDLL ... libtensorrt_ops.so): replaced by a no-op (the library is not needed to trace);
  2. tensorrt, pycuda, pytorch_quantization are imported at module level but not used by the export: stubbed in sys.modules;
  3. the compiled CUDA extensions of third_party/bev_mmdet3d (iou3d, roiaware_pool3d, voxel, bev_pool_v2) are stubbed by empty modules (derryhub_cpu_trace.patch);
  4. the forward() of the plugin autograd functions (MultiScaleDeformableAttn, ModulatedDeformableConv2d) is replaced by pure torch
     (the TT package's reference/ops.py); during export only the shapes of the traced values matter, the ONNX node comes from each function's own symbolic().
Usage: python export_driver.py --dh DIR --ops reference_ops.py --ckpt bevformer_small_epoch_24.pth --out raw.onnx
"""
import argparse
import ctypes
import importlib
import importlib.util
import os
import sys
import types
from unittest import mock

ap = argparse.ArgumentParser()
ap.add_argument("--dh", required=True, help="DerryHub/BEVFormer_tensorrt checkout (commit 303d314, patched)")
ap.add_argument("--ops", required=True, help="reference/ops.py of the TT package (pure-torch msda / mdcn), pinned by bevformer_export_onnx.sh")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--config", default="configs/bevformer/plugin/bevformer_small_trt_p.py")
a = ap.parse_args()
a.dh, a.ops, a.ckpt, a.out = (os.path.abspath(p) for p in (a.dh, a.ops, a.ckpt, a.out))
sys.path.insert(0, a.dh)
os.chdir(a.dh)

import torch as _t  # noqa: E402


def _fake(name):
    m = types.ModuleType(name)

    def _ga(n, _c={}):
        if n.startswith("__"):
            raise AttributeError(n)
        return _c.setdefault(n, type(n, (_t.nn.Module,), {}))
    m.__getattr__ = _ga
    return m


for m in ("tensorrt", "pycuda", "pycuda.driver", "pycuda.autoinit"):
    sys.modules[m] = mock.MagicMock()
pq = _fake("pytorch_quantization")
for sub in ("nn", "tensor_quant", "calib", "quant_modules"):
    f = _fake("pytorch_quantization." + sub)
    sys.modules["pytorch_quantization." + sub] = f
    setattr(pq, sub, f)
sys.modules["pytorch_quantization.nn.modules"] = _fake("pytorch_quantization.nn.modules")
sys.modules["pytorch_quantization.nn.modules.tensor_quantizer"] = _fake("pytorch_quantization.nn.modules.tensor_quantizer")
sys.modules["pytorch_quantization"] = pq

_orig_cdll = ctypes.CDLL
ctypes.CDLL = lambda p, *x, **k: None if "libtensorrt_ops" in str(p) else _orig_cdll(p, *x, **k)

spec = importlib.util.spec_from_file_location("tt_ops", a.ops)
tt_ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt_ops)

import det2trt.models.functions  # noqa: E402,F401
F1 = sys.modules["det2trt.models.functions.multi_scale_deformable_attn"]
F2 = sys.modules["det2trt.models.functions.modulated_deformable_conv2d"]


def msda_fwd(ctx, value, value_spatial_shapes, reference_points, sampling_offsets, attention_weights):
    shapes = [(int(h), int(w)) for h, w in value_spatial_shapes.tolist()]
    return tt_ops.msda(value, shapes, reference_points, sampling_offsets, attention_weights)


def mdcn_fwd(ctx, input, offset, mask, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, deform_groups=1):
    s = stride if isinstance(stride, int) else stride[0]
    p = padding if isinstance(padding, int) else padding[0]
    d = dilation if isinstance(dilation, int) else dilation[0]
    return tt_ops.mdcn(input, offset, mask, weight, bias, s, p, d)


for cls in (F1._MultiScaleDeformableAttnFunction, F1._MultiScaleDeformableAttnFunction2):
    cls.forward = staticmethod(msda_fwd)
for cls in [getattr(F2, n) for n in dir(F2) if n.startswith("_Modulated")]:
    cls.forward = staticmethod(mdcn_fwd)

import third_party.bev_mmdet3d  # noqa: E402,F401  (registers the BEVFormer detector, datasets, ...)
from mmcv import Config  # noqa: E402
from det2trt.convert.pytorch2onnx import pytorch2onnx  # noqa: E402

cfg = Config.fromfile(a.config)
if hasattr(cfg, "plugin"):
    for plu in (cfg.plugin if isinstance(cfg.plugin, list) else [cfg.plugin]):
        importlib.import_module(plu)
pytorch2onnx(cfg, checkpoint=a.ckpt, output_file=a.out, verbose=False, opset_version=13, cuda=False)
print("export_driver: wrote", a.out)
