#!/usr/bin/env python3
"""compare_ort.py - check a TensorRT engine run (trt_bench --dump DIR) against onnxruntime on the CPU.

USAGE
  python3 -I compare_ort.py --onnx MODEL.onnx --dump DIR [--rel-l2 2e-3] [--min-cos 0.999]
  (needs numpy + onnxruntime; install them in an isolated venv, e.g. `uv venv V && uv pip install --python V/bin/python numpy onnxruntime`)

DIR is the directory written by `trt_bench --dump DIR` (manifest.tsv + one <tensor>.bin per input/output, raw device dtype).
The same input tensors are fed to onnxruntime (CPUExecutionProvider, fp32 reference) and every output is compared:
max |abs| error, mean |abs| error, relative L2 error and cosine similarity. Exit code 0 when every output passes, 1 otherwise.
Gate per output: cosine similarity >= --min-cos and relative L2 error <= --rel-l2 (default 2e-3). Note that TensorRT enables
TF32 tensor-core math for fp32 networks by default on Ampere and newer GPUs, so an "fp32" engine differs from the fp32 CPU reference
by ~1e-3 relative L2; pass --rel-l2 1e-5 for engines built with TF32 disabled, and --rel-l2 2e-2 for fp16 engines.
"""
import argparse
import os
import sys

import numpy as np
import onnxruntime as ort

NP = {"float32": np.float32, "float16": np.float16, "int32": np.int32, "int64": np.int64, "bool": np.bool_, "int8": np.int8, "uint8": np.uint8}


def load(dump):
    rows = []
    with open(os.path.join(dump, "manifest.tsv")) as f:
        for line in f:
            name, kind, dt, shape, _ = line.rstrip("\n").split("\t")
            shp = tuple(int(x) for x in shape.split("x")) if shape else ()
            arr = np.fromfile(os.path.join(dump, name + ".bin"), dtype=NP[dt])
            rows.append((name, kind, arr.reshape(shp)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--rel-l2", type=float, default=2e-3)
    a = ap.parse_args()

    rows = load(a.dump)
    feeds = {n: v for n, k, v in rows if k == "input"}
    trt = {n: v for n, k, v in rows if k == "output"}
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    want = [o.name for o in sess.get_outputs()]
    # the engine may expose fewer/more inputs than ONNX (constant-folded); feed only what ONNX declares
    ins = {i.name: feeds[i.name] for i in sess.get_inputs()}
    ref = dict(zip(want, sess.run(want, ins)))

    ok = True
    for n in want:
        if n not in trt:
            print(f"  {n}: MISSING in engine outputs")
            ok = False
            continue
        r = ref[n].astype(np.float64)
        t = trt[n].astype(np.float64)
        if r.shape != t.shape:
            print(f"  {n}: shape mismatch ort {r.shape} trt {t.shape}")
            ok = False
            continue
        d = np.abs(r - t)
        denom = np.linalg.norm(r.ravel()) + 1e-30
        rel = np.linalg.norm((r - t).ravel()) / denom
        cos = float(np.dot(r.ravel(), t.ravel()) / (denom * (np.linalg.norm(t.ravel()) + 1e-30)))
        passed = cos >= a.min_cos and rel <= a.rel_l2
        ok &= passed
        print(f"  {n:<28} shape {tuple(r.shape)}  max_abs {d.max():.3e}  mean_abs {d.mean():.3e}  rel_L2 {rel:.3e}  cos {cos:.6f}  ref_range [{r.min():.3g},{r.max():.3g}]  {'PASS' if passed else 'FAIL'}")
    print("COMPARE", "PASS" if ok else "FAIL", os.path.basename(a.onnx))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
