#!/usr/bin/env python3
"""plugin_tests.py - synthetic ONNX models that exercise IPluginV3 plugins of libautoware_tensorrt_plugins, with numpy references.

USAGE (host, needs numpy + onnx; scripts/autoware/plugin_selftest.sh runs it through `uv run --with numpy --with onnx`):
  python3 -I plugin_tests.py make  OUTDIR     writes argsort.onnx / msda.onnx, the input .bin files and the reference .bin files
  python3 -I plugin_tests.py check OUTDIR     compares the dumped TensorRT outputs (OUTDIR/dump_<case>/<tensor>.bin) with the references
Cases
  argsort  op "Argsort" (1-D int64 keys -> indices that sort them); reference numpy.argsort
  msda     op "MultiScaleDeformableAttentionPlugin" (value, spatial_shapes, level_start_index, sampling_loc, attn_weight) with the
           Deformable-DETR semantics (bilinear, sampling_loc*size-0.5, zero padding); reference: numpy loops
"""
import math
import os
import sys

import numpy as np


def vi(name, t, shape):
    from onnx import helper
    return helper.make_tensor_value_info(name, t, list(shape))


def save(path, node, ins, outs):
    import onnx
    from onnx import helper
    g = helper.make_graph([node], "g", ins, outs)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, path)


def make(d):
    from onnx import TensorProto as TP, helper
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    # --- Argsort
    keys = rng.permutation(4096).astype(np.int64)
    keys.tofile(f"{d}/argsort_keys.bin")
    np.argsort(keys, kind="stable").astype(np.int64).tofile(f"{d}/argsort_ref.bin")
    save(f"{d}/argsort.onnx", helper.make_node("Argsort", ["keys"], ["order"], name="argsort0"),
         [vi("keys", TP.INT64, [4096])], [vi("order", TP.INT64, [4096])])
    # --- MSDA
    N, M, D, L, P, Lq = 1, 8, 32, 2, 4, 100
    shapes = np.array([[16, 16], [8, 8]], np.int32)
    start = np.array([0, 256], np.int32)
    S = int((shapes[:, 0] * shapes[:, 1]).sum())
    rng = np.random.default_rng(3)
    value = rng.normal(0, 1, (N, S, M, D)).astype(np.float32)
    loc = rng.uniform(-0.1, 1.1, (N, Lq, M, L, P, 2)).astype(np.float32)   # some points fall outside -> zero padding
    w = rng.uniform(0, 1, (N, Lq, M, L, P)).astype(np.float32)
    w /= w.sum(axis=(3, 4), keepdims=True)
    for n, a in [("value", value), ("spatial_shapes", shapes), ("level_start_index", start), ("sampling_loc", loc), ("attn_weight", w)]:
        a.tofile(f"{d}/msda_{n}.bin")
    out = np.zeros((N, Lq, M * D), np.float64)
    for q in range(Lq):
        for m in range(M):
            acc = np.zeros(D)
            for l in range(L):
                H, W = shapes[l]
                v = value[0, start[l]:start[l] + H * W, m, :].reshape(H, W, D)
                for p in range(P):
                    x = loc[0, q, m, l, p, 0] * W - 0.5
                    y = loc[0, q, m, l, p, 1] * H - 0.5
                    x0, y0 = int(math.floor(x)), int(math.floor(y))
                    fx, fy = x - x0, y - y0
                    val = np.zeros(D)
                    for yy, xx, wt in [(y0, x0, (1 - fy) * (1 - fx)), (y0, x0 + 1, (1 - fy) * fx), (y0 + 1, x0, fy * (1 - fx)), (y0 + 1, x0 + 1, fy * fx)]:
                        if 0 <= yy < H and 0 <= xx < W:
                            val += wt * v[yy, xx]
                    acc += w[0, q, m, l, p] * val
            out[0, q, m * D:(m + 1) * D] = acc
    out.astype(np.float32).tofile(f"{d}/msda_ref.bin")
    node = helper.make_node("MultiScaleDeformableAttentionPlugin", ["value", "spatial_shapes", "level_start_index", "sampling_loc", "attn_weight"], ["out"], name="msda0")
    save(f"{d}/msda.onnx", node,
         [vi("value", TP.FLOAT, value.shape), vi("spatial_shapes", TP.INT32, shapes.shape), vi("level_start_index", TP.INT32, start.shape),
          vi("sampling_loc", TP.FLOAT, loc.shape), vi("attn_weight", TP.FLOAT, w.shape)], [vi("out", TP.FLOAT, (N, Lq, M * D))])
    print("made argsort + msda in", d)


def check(d):
    ok = True
    out = np.fromfile(f"{d}/dump_argsort/order.bin", dtype=np.int64)
    ref = np.fromfile(f"{d}/argsort_ref.bin", dtype=np.int64)
    good = np.array_equal(out, ref)
    ok &= good
    print(f"PLUGIN Argsort (IPluginV3)                     exact match with numpy.argsort: {good}")
    out = np.fromfile(f"{d}/dump_msda/out.bin", dtype=np.float32)
    ref = np.fromfile(f"{d}/msda_ref.bin", dtype=np.float32)
    rel = float(np.linalg.norm(ref - out) / np.linalg.norm(ref))
    good = rel < 1e-5
    ok &= good
    print(f"PLUGIN MultiScaleDeformableAttentionPlugin     max_abs {np.abs(ref - out).max():.2e}  rel_L2 {rel:.2e}  {'PASS' if good else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("make", "check"):
        sys.exit(__doc__)
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        sys.exit(check(sys.argv[2]))
