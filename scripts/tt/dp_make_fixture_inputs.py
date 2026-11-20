"""dp_make_fixture_inputs.py - one-time conversion of the two package samples (deflate npz) to STORED npz in $TTAW_DATA/fixtures/dp_tt/<case>.inputs.npz
(host numpy; ~1.32 MB each, 1.76 MB as base64: the request body size of the node). Outside git (the repository ignores *.npz). P1-6 of docs/phase1/design.md."""
import hashlib, io, os, sys, zipfile
import numpy as np
SRV = os.path.join(os.environ.get("TTAW_HOME", os.path.expanduser("~/ttaw-phase0")), "run/pkgcode/tt-model_diffusion-planner-p150_a2386953943b/tt_diffusion_planner/samples")
OUT = os.path.join(os.environ["TTAW_DATA"], "fixtures", "dp_tt")
os.makedirs(OUT, exist_ok=True)
for case in ("kashiwanoha_dense", "straight_road"):
    z = np.load(os.path.join(SRV, case + ".npz"))
    names = list(z.files)
    arrs = {k: np.ascontiguousarray(z[k], dtype="<f4") for k in names}
    dst = os.path.join(OUT, case + ".inputs.npz")
    np.savez(dst, **arrs)   # np.savez = ZIP_STORED
    zi = zipfile.ZipFile(dst)
    methods = {i.compress_type for i in zi.infolist()}
    size = os.path.getsize(dst)
    print(case, "members", len(names), "stored-only", methods == {0}, "bytes", size, "b64 bytes", (size + 2) // 3 * 4,
          "sha256", hashlib.sha256(open(dst, "rb").read()).hexdigest()[:16])
    print("  shapes", {k: tuple(v.shape) for k, v in arrs.items()})
    # round trip equals the sample bit for bit
    back = np.load(dst)
    assert all(np.array_equal(back[k], z[k]) and back[k].dtype == np.float32 for k in names)
