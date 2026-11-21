#!/usr/bin/env python3
"""cp_stream_offline_check.py - chip-free check that the node's STREAM request equals the pre-densified request, with the REAL server's own preprocessing code.

The CenterPoint node sends the current cloud plus a `stream` object and lets the server densify (Autoware's state machine). This script feeds the PandaSet 2-sweep
cloud of docs/phase0/tt.md (107,146 current + 107,155 past rows, rows x y z time_lag) through tt_centerpoint's CenterPointPreprocessor.densified_points twice:
  pre-densified   the file as it is (fields x,y,z,time_lag)
  stream          the past sweep as a reset stream request, then the current sweep 0.09996795654296875 s later, identity pose for both (so the server's sweep
                  transform is the identity and the two requests describe the same 214,301 points)
and compares the two (N, 4) float32 arrays the voxelizer would get: they must be identical. No chip, no GPU, no server process: only numpy, the code extract of the
tt-model/centerpoint-p150 image and the Hugging Face weights directory (for the variant's ml_package.param.yaml).

  python3 cp_stream_offline_check.py [--server-code DIR] [--weights DIR] [--cloud FILE]
Defaults: $TTAW_HOME/run/pkgcode/tt-model_centerpoint-p150_458d0316a799, the lidar_centerpoint snapshot in ~/.cache/huggingface/hub, $TTAW_HOME/run/cp_cloud/pandaset_019_f40_2sweep.bin.
Exit 0 = identical for base and tiny.
"""
import argparse
import base64
import glob
import json
import os
import sys

import numpy as np

HOME = os.environ.get("TTAW_HOME", os.path.expanduser("~/ttaw-phase0"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-code", default=os.path.join(HOME, "run/pkgcode/tt-model_centerpoint-p150_458d0316a799"))
    ap.add_argument("--weights", default=(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--AutowareFoundation--lidar_centerpoint/snapshots/*")) or [""])[0])
    ap.add_argument("--cloud", default=os.path.join(HOME, "run/cp_cloud/pandaset_019_f40_2sweep.bin"))
    args = ap.parse_args()
    sys.path.insert(0, args.server_code)
    from tt_centerpoint.host.preprocess import CenterPointPreprocessor
    from tt_centerpoint.reference.config import CenterPointConfig

    raw = np.fromfile(args.cloud, dtype="<f4").reshape(-1, 4)
    cur, past = raw[raw[:, 3] == 0][:, :3], raw[raw[:, 3] != 0][:, :3]
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, "<f4").tobytes()).decode()
    ident = {"translation": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]}
    t0, lag = 1795267800.0, 0.09996795654296875
    ok, out = True, {}
    for variant in ("base", "tiny"):
        pre = CenterPointPreprocessor(CenterPointConfig.from_weights(args.weights, variant))
        env = lambda a: {"format": "bin", "data": b64(a), "fields": ["x", "y", "z"], "dtype": "float32", "frame_id": "base_link"}
        pre_pts, pre_info, _ = pre.densified_points({"format": "bin", "data": b64(raw), "fields": ["x", "y", "z", "time_lag"], "dtype": "float32"})
        pre.densified_points(env(past), stream={"id": "s", "timestamp_s": t0, "T_world_from_ego": ident, "reset": True})
        st_pts, st_info, _ = pre.densified_points(env(cur), stream={"id": "s", "timestamp_s": t0 + lag, "T_world_from_ego": ident, "reset": False})
        same = pre_pts.shape == st_pts.shape and bool((pre_pts == st_pts).all())
        ok &= same
        out[variant] = {"pre_densified": [pre_info["mode"], list(pre_pts.shape)], "stream": [st_info["mode"], list(st_pts.shape), [s["time_lag_s"] for s in st_info["sweeps"]]],
                        "arrays_identical": same, "max_abs_diff": float(np.abs(pre_pts - st_pts).max()) if pre_pts.shape == st_pts.shape else None}
    print(json.dumps(out, indent=1))
    print("VERDICT:", "stream request == pre-densified request (bit for bit)" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
