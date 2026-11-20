#!/usr/bin/env python3
"""dp_wire_contract.py - P1-6 wire contract of the Diffusion Planner server (docs/phase1/design.md 3, 4; results: docs/phase1/README.md,
"P1-6 and P1-7 results"). Talks to the REAL server on the host loopback (127.0.0.1:20000, so start it first:
scripts/tt/ttserve.sh start diffusion-planner --wait --attach-net ttaw), stdlib + numpy (host python3 has numpy; no -I).
Needs $TTAW_DATA/fixtures/dp_tt/<case>.inputs.npz (scripts/tt/dp_make_fixture_inputs.py). Writes <case>.{tt,default}.response.json (the raw server
bytes: the fixtures of the planner parity test, TTAW_FIXTURES layout) next to them and $P16_OUT/wire_results.json; prints one line per check
(health/info, default and tt-parameter requests for both samples, ADE/FDE against the sample reference, npz blob headers, repeat determinism,
the logits-are-raw check, 20 error-code requests). It sends a few requests that reach the device (about 10) and many that do not.
Ran as the scratch copy wire.py at chip window W1 (2026-11-20 21:41Z); this copy only replaces the hard-coded sample path by $TTAW_HOME."""
import base64
import hashlib
import http.client
import io
import json
import math
import os
import struct
import sys
import time
import zipfile

import numpy as np

HOST, PORT = "127.0.0.1", 20000
FIX = os.path.join(os.environ["TTAW_DATA"], "fixtures", "dp_tt")
SAMPLES = os.path.join(os.environ.get("TTAW_HOME", os.path.expanduser("~/ttaw-phase0")), "run/pkgcode/tt-model_diffusion-planner-p150_a2386953943b/tt_diffusion_planner/samples")
OUTDIR = os.environ.get("P16_OUT", ".")
CASES = ("kashiwanoha_dense", "straight_road")
R = {}


def call(method, path, body=None, headers=None, timeout=30):
    c = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    h = dict(headers or {})
    t0 = time.perf_counter()
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    ms = (time.perf_counter() - t0) * 1e3
    out = {"status": r.status, "headers": r.getheaders(), "body": data, "ms": ms}
    c.close()
    return out


def jpost(obj_or_bytes, path="/predict", headers=None):
    body = obj_or_bytes if isinstance(obj_or_bytes, (bytes, bytearray)) else json.dumps(obj_or_bytes).encode()
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    return call("POST", path, body, h)


def b64file(p):
    return base64.b64encode(open(p, "rb").read()).decode("ascii")


def zip_local_header(raw):
    sig, ver, flags, comp, mt, md, crc, csize, usize, nlen, elen = struct.unpack("<IHHHHHIIIHH", raw[:30])
    return {"sig": hex(sig), "flags": flags, "compression": comp, "csize_field": hex(csize), "usize_field": hex(usize),
            "name": raw[30:30 + nlen].decode(), "extra_len": elen}


def decode_enc(enc):
    raw = base64.b64decode(enc["data"])
    arr = np.load(io.BytesIO(raw))
    if hasattr(arr, "files"):
        arr = arr[enc["key"]]
    return arr, zip_local_header(raw), len(raw)


def ade_fde(rows, ref_rows, cols, ref_cols):
    ix, iy = cols.index("x"), cols.index("y")
    jx, jy = ref_cols.index("x"), ref_cols.index("y")
    d = [math.hypot(a[ix] - b[jx], a[iy] - b[jy]) for a, b in zip(rows, ref_rows)]
    return sum(d) / len(d), d[-1]


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    R["t_start"] = time.time()
    h = call("GET", "/health")
    R["health"] = {"status": h["status"], "body": json.loads(h["body"]), "content_type": dict((k.lower(), v) for k, v in h["headers"]).get("content-type")}
    print("GET /health", h["status"], h["body"].decode()[:200])
    i = call("GET", "/info")
    info = json.loads(i["body"])
    R["info"] = {k: info.get(k) for k in ("model", "status", "device", "variant", "runtime_params", "boot_ms", "warmup_ms")}
    R["info"]["input"] = {k: info["input"].get(k) for k in ("batch_size", "max_body_bytes", "point_formats", "kind")}
    print("GET /info", i["status"], json.dumps(R["info"])[:900])
    R["root"] = call("GET", "/")["body"].decode()[:300]

    R["cases"] = {}
    for case in CASES:
        b64 = b64file(os.path.join(FIX, case + ".inputs.npz"))
        ref = json.load(open(os.path.join(SAMPLES, case + ".reference.json")))
        C = {"request_b64_bytes": len(b64)}
        # --- default params, json output: the reference reply for the parity fixture
        body_def = json.dumps({"inputs": {"format": "npz", "data": b64}}).encode()
        C["request_body_bytes_default"] = len(body_def)
        r1 = jpost(body_def)
        C["default"] = {"status": r1["status"], "ms": round(r1["ms"], 2), "reply_bytes": len(r1["body"])}
        print(case, "default-params POST", r1["status"], "%.1f ms" % r1["ms"], len(r1["body"]), "bytes")
        assert r1["status"] == 200, r1["body"][:300]
        open(os.path.join(FIX, case + ".default.response.json"), "wb").write(r1["body"])
        d = json.loads(r1["body"])
        C["default"]["keys"] = sorted(d.keys())
        C["default"]["columns"] = d["columns"]
        C["default"]["num_poses"] = d["num_poses"]
        C["default"]["turn_indicator"] = d["turn_indicator"]
        C["default"]["meta"] = {k: (v if not isinstance(v, list) or len(v) < 8 else "list[%d]" % len(v)) for k, v in d["meta"].items()}
        C["default"]["timing_ms"] = d["timing_ms"]
        C["default"]["frame_id"] = d["frame_id"]
        ade, fde = ade_fde(d["trajectory"], ref["trajectory"], d["columns"], ref["columns"])
        C["default"]["ade_vs_reference"], C["default"]["fde_vs_reference"] = ade, fde
        print("  ADE %.4f FDE %.4f vs %s.reference.json (gates: ADE<=0.3 (smoke_test.py) FDE<=1.0)" % (ade, fde, case))
        if "predicted_agents" in d:
            pa, hdr, nb = decode_enc(d["predicted_agents"])
            C["default"]["predicted_agents"] = {"shape": list(pa.shape), "dtype": str(pa.dtype), "enc_keys": sorted(k for k in d["predicted_agents"] if k != "data"),
                                                "enc_meta": {k: v for k, v in d["predicted_agents"].items() if k != "data"}, "zip_local_header": hdr, "npz_bytes": nb}
        # --- tt params + npz output
        body_tt = json.dumps({"inputs": {"format": "npz", "data": b64}, "params": {"velocity_smoothing_window": 1, "stopping_threshold": 0.0},
                              "output_format": "npz"}).encode()
        C["request_body_bytes_tt"] = len(body_tt)
        r2 = jpost(body_tt)
        print(case, "tt-params npz POST", r2["status"], "%.1f ms" % r2["ms"], len(r2["body"]), "bytes")
        assert r2["status"] == 200, r2["body"][:300]
        open(os.path.join(FIX, case + ".tt.response.json"), "wb").write(r2["body"])
        t = json.loads(r2["body"])
        T = {"status": r2["status"], "ms": round(r2["ms"], 2), "reply_bytes": len(r2["body"]), "keys": sorted(t.keys()), "timing_ms": t["timing_ms"],
             "frame_id": t["frame_id"], "turn_indicator": t["turn_indicator"], "columns": t["columns"], "meta": {k: (v if not isinstance(v, list) or len(v) < 8 else "list[%d]" % len(v)) for k, v in t["meta"].items()}}
        T["arrays_keys"] = sorted(t["arrays"].keys())
        poses, hdr, nb = decode_enc(t["arrays"]["poses"])
        T["arrays.poses"] = {"shape": list(poses.shape), "dtype": str(poses.dtype), "enc_meta": {k: v for k, v in t["arrays"]["poses"].items() if k != "data"}, "zip_local_header": hdr, "npz_bytes": nb}
        pa, hdr2, nb2 = decode_enc(t["predicted_agents"])
        T["predicted_agents"] = {"shape": list(pa.shape), "dtype": str(pa.dtype), "enc_meta": {k: v for k, v in t["predicted_agents"].items() if k != "data"}, "zip_local_header": hdr2, "npz_bytes": nb2}
        T["force_stop"] = t["meta"].get("force_stop")
        rows = t["meta"].get("predicted_agent_rows")
        T["predicted_agent_rows_n"] = None if rows is None else len(rows)
        T["predicted_agent_rows_head"] = None if rows is None else rows[:8]
        logits = t["turn_indicator"].get("logits") if isinstance(t["turn_indicator"], dict) else None
        T["logits"] = logits
        probs = t["turn_indicator"].get("probabilities") if isinstance(t["turn_indicator"], dict) else None
        if logits and probs:
            lg = np.array(logits, dtype=np.float64)
            def sm(x):
                e = np.exp(x - x.max()); return e / e.sum()
            T["logits_are_raw"] = {"softmax_of_logits_maxdiff_to_probabilities": float(np.max(np.abs(sm(lg) - np.array(probs)))),
                                   "keep_offset_minus_1.25_on_index": {str(i): float(np.max(np.abs(sm(lg + np.where(np.arange(5) == i, -1.25, 0.0)) - np.array(probs)))) for i in range(5)}}
            print("  logits vs probabilities:", {k: (round(v, 4) if isinstance(v, float) else {a: round(b, 4) for a, b in v.items()}) for k, v in T["logits_are_raw"].items()})
        print("  arrays.poses", poses.shape, poses.dtype, "predicted_agents", pa.shape, "force_stop", T["force_stop"], "logits", logits)
        # nonzero rows of neighbor_agents_past (local rows rule), compared with meta.predicted_agent_rows
        z = np.load(os.path.join(FIX, case + ".inputs.npz"))
        nb_arr = z["neighbor_agents_past"][0]
        local_rows = [k for k in range(nb_arr.shape[0]) if np.any(nb_arr[k] != 0)]
        T["local_nonzero_rows_n"] = len(local_rows)
        T["rows_equal_local_rule"] = (rows == local_rows)
        print("  predicted_agent_rows == non-zero rows of neighbor_agents_past (local rule):", T["rows_equal_local_rule"], len(rows or []), len(local_rows))
        # raw poses vs the default reply (rounded 4 decimals): x y yaw cos sin must agree to 5e-5, velocity/acc differ (smoothed vs raw)
        dcols = d["columns"]
        drows = np.array(d["trajectory"], dtype=np.float64)
        T["poses_vs_default_maxabs"] = {c: float(np.max(np.abs(poses[:, j].astype(np.float64) - drows[:, dcols.index(c)]))) for j, c in enumerate(t["columns"])}
        print("  raw poses vs default-reply (rounded) max |diff| per column:", {k: round(v, 6) for k, v in T["poses_vs_default_maxabs"].items()})
        T["poses_cos_sin_norm_range"] = [float(np.min(np.hypot(poses[:, 3], poses[:, 4]))), float(np.max(np.hypot(poses[:, 3], poses[:, 4])))]
        T["json_trajectory_rounded_equals_poses_rounded"] = bool(np.array_equal(np.round(poses.astype(np.float64), 4), np.round(np.array(t["trajectory"]), 4)))
        # --- determinism: same request again, arrays bitwise
        r3 = jpost(body_tt)
        t3 = json.loads(r3["body"])
        poses3, _, _ = decode_enc(t3["arrays"]["poses"])
        pa3, _, _ = decode_enc(t3["predicted_agents"])
        T["repeat_bitwise_equal"] = {"poses": bool(np.array_equal(poses, poses3)), "predicted_agents": bool(np.array_equal(pa, pa3)),
                                     "logits": t3["turn_indicator"].get("logits") == logits, "ms": round(r3["ms"], 2)}
        print("  repeat request bitwise equal:", T["repeat_bitwise_equal"])
        T["sha_poses"], T["sha_agents"] = sha(poses), sha(pa)
        C["tt"] = T
        R["cases"][case] = C

    # --- error codes (none of them reaches the device)
    b64 = b64file(os.path.join(FIX, "straight_road.inputs.npz"))
    errs = {}

    def rec(name, r):
        body = r["body"][:260].decode("utf-8", "replace")
        errs[name] = {"status": r["status"], "ms": round(r["ms"], 2), "body": body}
        print("  ERR %-34s -> %s %s" % (name, r["status"], body[:170].replace("\n", " ")))

    rec("empty body, json content-type", jpost(b""))
    rec("invalid json", jpost(b"{not json"))
    rec("no content-type header", call("POST", "/predict", json.dumps({"inputs": {"format": "npz", "data": b64}}).encode(), {}))
    rec("text/plain content-type", call("POST", "/predict", json.dumps({"inputs": {"format": "npz", "data": b64}}).encode(), {"Content-Type": "text/plain"}))
    rec("{} (no inputs)", jpost({}))
    rec("inputs.format=json missing arrays", jpost({"inputs": {"format": "json"}}))
    rec("inputs.format=zzz", jpost({"inputs": {"format": "zzz", "data": "AAAA"}}))
    rec("inputs.data not base64", jpost({"inputs": {"format": "npz", "data": "@@@@"}}))
    rec("inputs.data base64 of junk", jpost({"inputs": {"format": "npz", "data": base64.b64encode(b"junk" * 40).decode()}}))
    # npz with a missing key / a wrong shape
    z = np.load(os.path.join(FIX, "straight_road.inputs.npz"))
    arrs = {k: z[k] for k in z.files}
    buf = io.BytesIO(); a2 = dict(arrs); a2.pop("lanes"); np.savez(buf, **a2)
    rec("npz missing key 'lanes'", jpost({"inputs": {"format": "npz", "data": base64.b64encode(buf.getvalue()).decode()}}))
    buf = io.BytesIO(); a2 = dict(arrs); a2["ego_current_state"] = np.zeros((1, 9), np.float32); np.savez(buf, **a2)
    rec("npz ego_current_state shape (1,9)", jpost({"inputs": {"format": "npz", "data": base64.b64encode(buf.getvalue()).decode()}}))
    buf = io.BytesIO(); a2 = {k: v.astype(np.float64) for k, v in arrs.items()}; np.savez(buf, **a2)
    rec("npz float64 tensors (accepted?)", jpost({"inputs": {"format": "npz", "data": base64.b64encode(buf.getvalue()).decode()}}))
    for name, params in (("params vsw=0", {"velocity_smoothing_window": 0}), ("params vsw=80", {"velocity_smoothing_window": 80}),
                         ("params stopping_threshold=-1", {"stopping_threshold": -1.0}), ("params unknown key", {"bogus": 1}),
                         ("params vsw='a'", {"velocity_smoothing_window": "a"})):
        rec(name, jpost({"inputs": {"format": "npz", "data": b64}, "params": params}))
    rec("output_format=xml", jpost({"inputs": {"format": "npz", "data": b64}, "output_format": "xml"}))
    rec("GET /predict", call("GET", "/predict"))
    rec("POST /nothing", jpost({}, path="/nothing"))
    rec("GET /v1/health", call("GET", "/v1/health"))
    R["errors"] = errs
    json.dump(R, open(os.path.join(OUTDIR, "wire_results.json"), "w"), indent=1, default=str)
    print("wrote wire_results.json")


if __name__ == "__main__":
    main()
