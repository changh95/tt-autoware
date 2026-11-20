#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""numpy side of the npz tests of autoware_tt_client (needs numpy; the C++ tests skip when it is missing).

    npz_check.py make DIR            numpy writes DIR/{plain,compressed,fortran,float64}.npz, DIR/<name>.bin (raw
                                     little-endian float32 of every array of plain.npz) and DIR/expected.json
    npz_check.py check NPZ EXPECTED  np.load(NPZ, allow_pickle=False) must equal the arrays described by EXPECTED
                                     ({name: {"shape": [...], "bin": path}}) bit for bit, dtype '<f4'
"""
import json
import os
import sys

import numpy as np


def make(out):
    rng = np.random.default_rng(1234)
    arrays = {
        "four_d": rng.standard_normal((1, 7, 5, 4)).astype("<f4"),
        "two_d": rng.standard_normal((3, 9)).astype("<f4"),
        "one_d": np.arange(5, dtype="<f4") - 2.5,
        "scalar": np.array(3.25, dtype="<f4"),
        "empty": np.zeros((0, 80, 5), dtype="<f4"),
        "special": np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, 3.4028235e38], dtype="<f4"),
    }
    np.savez(os.path.join(out, "plain.npz"), **arrays)
    np.savez_compressed(os.path.join(out, "compressed.npz"), **arrays)
    np.savez(os.path.join(out, "fortran.npz"), f=np.asfortranarray(arrays["two_d"]))
    np.savez(os.path.join(out, "float64.npz"), d=arrays["two_d"].astype("<f8"))
    expected = {}
    for name, a in arrays.items():
        path = os.path.join(out, name + ".bin")
        a.tofile(path)
        expected[name] = {"shape": list(a.shape), "bin": path}
    with open(os.path.join(out, "expected.json"), "w") as f:
        json.dump(expected, f)


def check(npz, expected_json):
    with open(expected_json) as f:
        expected = json.load(f)
    with np.load(npz, allow_pickle=False) as z:
        if sorted(z.files) != sorted(expected):
            sys.exit("members %s != expected %s" % (sorted(z.files), sorted(expected)))
        for name, e in expected.items():
            a = z[name]
            if a.dtype != np.dtype("<f4") or list(a.shape) != e["shape"]:
                sys.exit("%s: dtype %s shape %s, expected <f4 %s" % (name, a.dtype, a.shape, e["shape"]))
            want = np.fromfile(e["bin"], dtype="<u4")
            if not np.array_equal(np.ascontiguousarray(a).view("<u4").reshape(-1), want):
                sys.exit("%s: bits differ" % name)
    print("OK")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "make":
        make(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
