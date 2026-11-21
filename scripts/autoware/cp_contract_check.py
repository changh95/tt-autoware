#!/usr/bin/env python3
"""cp_contract_check.py - the wire contract of the CenterPoint node's request writer against the REAL tt-model/centerpoint-p150 server (chip window).

The node (autoware_lidar_centerpoint, backend tt) sends: points {format bin, base64 float32 x,y,z, frame_id} + stream {id, timestamp_s,
T_world_from_ego{translation, rotation_xyzw}, reset} + params {iou_nms_threshold 1.0, remap_classes false, circle_nms_dist_threshold, score_thresholds,
distance_bin_upper_limits, yaw_norm_thresholds}. This script posts exactly that shape (Python, stdlib only, host loopback) and checks what the node relies on:

  C1  GET /health ok, model centerpoint-p150;   C2  GET /info: variant, input and output sections, host_params equal to the node's defaults (diffs are WARNINGs)
  C3  stream mode equals the pre-densified result: the PandaSet 2-sweep cloud of docs/phase0/tt.md ($TTAW_HOME/run/cp_cloud/pandaset_019_f40_2sweep.bin,
      107,146 current + 107,155 past rows) is sent (a) as one pre-densified request (x,y,z,time_lag) and (b) as two stream requests (past sweep, then the
      current sweep 0.09996795654296875 s later, both with the identity pose, so the server's own sweep transform is the identity): the detections must be
      identical, meta.densify.mode "stream" with 2 sweeps and a time lag of 0.09997 s; the pre-densified count is compared with the tt.md figure (93 base, 78 tiny)
  C4  the node's params (IoU NMS off, remap off) are accepted and give at least as many detections as the server's defaults; the reply has the fields the
      node reads: label_id 0..7, score, center[3], size[3], yaw, meta.variant, meta.is_num_pillars_within_range, meta.densify, timing_ms.total
  C5  reset=true starts over (1 sweep), a request without stream is "single", the first request after READY and the warm ones are timed apart
  C6  the answers the node's failure handling relies on: unknown key 422, stream without pose 400, empty cloud 400, unknown param 400, bad base64 400

  python3 cp_contract_check.py --url http://127.0.0.1:20000 --profile base|tiny [--out contract.json] [--cloud FILE]
Run it BEFORE any other client touches a freshly started server (C5 reports the first-request cost). Exit 0 = every check passed (warnings allowed), 1 = a
check failed, 2 = usage / server not reachable. The server is only talked to; nothing is started or stopped.
"""
import argparse
import array
import base64
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

HOME = os.environ.get("TTAW_HOME", os.path.expanduser("~/ttaw-phase0"))
CLASSES = ["CAR", "TRUCK", "BUS", "BICYCLE", "PEDESTRIAN"]
BINS = [50.0, 90.0, 121.0, 200.0]
KNOWN = {"base": 93, "tiny": 78}        # docs/phase0/tt.md, PandaSet 019 frame 40, default params
IDENT = {"translation": [0.0, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]}
NODE_PARAMS = {"iou_nms_threshold": 1.0, "remap_classes": False, "circle_nms_dist_threshold": 0.5,
               "score_thresholds": {c: [0.35] * 4 for c in CLASSES}, "distance_bin_upper_limits": BINS,
               "yaw_norm_thresholds": {"CAR": 0.3, "TRUCK": 0.3, "BUS": 0.3, "BICYCLE": 0.3, "PEDESTRIAN": 0.0}}
checks, warnings = [], []


def check(name, ok, detail=""):
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def warn(text):
    warnings.append(text)
    print("WARN  " + text, flush=True)


def call(url, path, body=None, timeout=60):
    """-> (status, parsed json or text, seconds)"""
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url + path, data=data, method="GET" if data is None else "POST", headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    dt = time.perf_counter() - t0
    try:
        return status, json.loads(raw), dt
    except ValueError:
        return status, raw.decode("utf-8", "replace"), dt


def points(rows_xyz, frame_id="base_link"):
    return {"format": "bin", "data": base64.b64encode(rows_xyz.tobytes()).decode("ascii"), "fields": ["x", "y", "z"], "dtype": "float32", "frame_id": frame_id}


def stream(sid, t, reset, pose=IDENT):
    return {"id": sid, "timestamp_s": t, "T_world_from_ego": pose, "reset": reset}


def load_cloud(path):
    """-> (current xyz array('f'), past xyz array('f'), pre-densified raw bytes) of the 2-sweep file (rows x, y, z, time_lag)"""
    raw = open(path, "rb").read()
    a = array.array("f")
    a.frombytes(raw)
    cur, past = array.array("f"), array.array("f")
    for i in range(0, len(a), 4):
        (cur if a[i + 3] == 0.0 else past).extend(a[i:i + 3])
    return cur, past, raw


def detections_equal(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--profile", choices=("base", "tiny"), default="base")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cloud", default=os.path.join(HOME, "run", "cp_cloud", "pandaset_019_f40_2sweep.bin"))
    args = ap.parse_args()
    url, profile = args.url.rstrip("/"), args.profile
    timings = {}

    try:
        st, health, _ = call(url, "/health", timeout=10)
    except (urllib.error.URLError, OSError) as e:
        print("cp_contract_check: %s is not reachable: %s" % (url, e), file=sys.stderr)
        return 2
    check("C1 /health ok and model centerpoint-p150", st == 200 and health.get("status") == "ok" and health.get("model") == "centerpoint-p150", json.dumps(health)[:160])
    st, info, _ = call(url, "/info")
    check("C2 /info names the variant and has the sections the node expects", st == 200 and info.get("variant") == profile and all(k in info for k in ("host_params", "input", "output")),
          "variant %s, keys %s" % (info.get("variant"), sorted(info)[:12]))
    hp = info.get("host_params", {})
    expect = {"circle_nms_dist_threshold": 0.5, "iou_nms_threshold": 0.1, "iou_nms_search_distance_2d": 10.0, "distance_bin_upper_limits": BINS,
              "yaw_norm_thresholds": NODE_PARAMS["yaw_norm_thresholds"], "score_thresholds": {c: [0.35] * 4 for c in CLASSES}, "z_range": [-4.0, 6.0]}
    for k, v in expect.items():
        if hp.get(k) != v:
            warn("host_params.%s is %r, the node's stock value is %r (the node forwards its own value every request)" % (k, hp.get(k), v))

    have_cloud = os.path.exists(args.cloud)
    if have_cloud:
        cur, past, raw = load_cloud(args.cloud)
        t0 = 1795267800.0
        lag = 0.09996795654296875
    else:
        warn("%s not found: the stream-versus-pre-densified check C3 is skipped, a made-up cloud is used" % args.cloud)
        import random
        rnd = random.Random(1)
        cur = array.array("f", [v for _ in range(30000) for v in (rnd.uniform(-70, 70), rnd.uniform(-70, 70), rnd.uniform(-2, 4))])
        past, raw, t0, lag = cur, None, 1795267800.0, 0.1
    n_cur, n_past = len(cur) // 3, len(past) // 3

    # the first request of this client: after READY it is slower (one-off host set-up)
    sid = "cp-contract-check"
    st, r_past, dt = call(url, "/predict", {"points": points(past), "stream": stream(sid, t0, True), "params": NODE_PARAMS})
    timings["first_request_s"] = round(dt, 4)
    ok = st == 200 and isinstance(r_past, dict)
    check("C3a first stream request (reset, past sweep) is accepted", ok, "HTTP %s, %.1f ms%s" % (st, dt * 1e3, "" if ok else ": " + str(r_past)[:200]))
    if not ok:
        return finish(args, timings, 1)
    check("C3a reply: mode stream, one sweep, variant, model", r_past["meta"]["densify"].get("mode") == "stream" and len(r_past["meta"]["densify"]["sweeps"]) == 1
          and r_past["meta"]["variant"] == profile and r_past["model"] == "centerpoint-p150" and r_past["frame_id"] == "base_link",
          json.dumps(r_past["meta"]["densify"])[:200])

    warm = []
    st, r_cur, dt = call(url, "/predict", {"points": points(cur), "stream": stream(sid, t0 + lag, False), "params": {}})
    warm.append(dt)
    ok = st == 200
    check("C3b second stream request (current sweep, default params) is accepted", ok, "HTTP %s, %.1f ms" % (st, dt * 1e3))
    if ok:
        dn = r_cur["meta"]["densify"]
        got_lag = dn["sweeps"][1]["time_lag_s"] if len(dn.get("sweeps", [])) == 2 else None
        check("C3b the server densified two sweeps with the time lag of the stamps", dn.get("mode") == "stream" and got_lag is not None and abs(got_lag - lag) < 1e-5
              and dn.get("num_points") == n_cur + n_past, "sweeps %s, num_points %s (current %d + past %d)" % ([s.get("points") for s in dn.get("sweeps", [])], dn.get("num_points"), n_cur, n_past))
        if raw is not None:
            body = {"points": {"format": "bin", "data": base64.b64encode(raw).decode("ascii"), "fields": ["x", "y", "z", "time_lag"], "dtype": "float32", "frame_id": "base_link"}, "params": {}}
            st2, r_pre, dt2 = call(url, "/predict", body)
            warm.append(dt2)
            check("C3c the same cloud pre-densified is accepted", st2 == 200 and r_pre["meta"]["densify"]["mode"] == "pre-densified", "HTTP %s, %.1f ms" % (st2, dt2 * 1e3))
            if st2 == 200:
                check("C3d STREAM MODE GIVES THE PRE-DENSIFIED DETECTIONS (identical lists)", detections_equal(r_cur["detections"], r_pre["detections"]),
                      "%d vs %d detections" % (r_cur["num_detections"], r_pre["num_detections"]))
                known = KNOWN[profile]
                if r_pre["num_detections"] != known:
                    warn("pre-densified detections: %d, docs/phase0/tt.md measured %d for this cloud (server or weights changed?)" % (r_pre["num_detections"], known))
        # C4 the node's own params, on the same two frames
        st, _r, _dt = call(url, "/predict", {"points": points(past), "stream": stream(sid + "-node", t0, True), "params": NODE_PARAMS})
        st, r_node, dt = call(url, "/predict", {"points": points(cur), "stream": stream(sid + "-node", t0 + lag, False), "params": NODE_PARAMS})
        warm.append(dt)
        check("C4 the node's params are accepted (IoU NMS off, remap off)", st == 200, "HTTP %s, %.1f ms%s" % (st, dt * 1e3, "" if st == 200 else ": " + str(r_node)[:200]))
        if st == 200:
            check("C4 with the server's IoU NMS off there are at least as many detections as with its defaults", r_node["num_detections"] >= r_cur["num_detections"],
                  "%d detections (defaults on the same frame pair: %d)" % (r_node["num_detections"], r_cur["num_detections"]))
            fields_ok = all(isinstance(d.get("label_id"), int) and 0 <= d["label_id"] <= 7 and isinstance(d.get("score"), (int, float)) and len(d.get("center", [])) == 3
                            and len(d.get("size", [])) == 3 and isinstance(d.get("yaw"), (int, float)) and all(math.isfinite(v) for v in d["center"] + d["size"] + [d["yaw"], d["score"]])
                            for d in r_node["detections"])
            check("C4 every detection has the fields the node reads", fields_ok and r_node["num_detections"] == len(r_node["detections"]) and "is_num_pillars_within_range" in r_node["meta"]
                  and "total" in r_node["timing_ms"], "meta keys %s" % sorted(r_node["meta"]))
            sample = r_node["detections"][:3]
            print("      sample detections:", json.dumps(sample))
            labels = sorted({d["label"] + ":" + str(d["label_id"]) for d in r_node["detections"]})
            print("      labels seen (name:label_id):", labels)
            yaws = [d["yaw"] for d in r_node["detections"]]
            if yaws:
                print("      yaw range seen: %.3f .. %.3f rad (the node uses it as it is, values below -pi occur)" % (min(yaws), max(yaws)))
        # C5 reset and single
        st, r_reset, dt = call(url, "/predict", {"points": points(cur), "stream": stream(sid, t0 + 3 * lag, True), "params": NODE_PARAMS})
        warm.append(dt)
        check("C5 reset=true starts the stream over (one sweep)", st == 200 and len(r_reset["meta"]["densify"]["sweeps"]) == 1, json.dumps(r_reset.get("meta", {}).get("densify", ""))[:160])
        st, r_single, dt = call(url, "/predict", {"points": points(cur), "params": NODE_PARAMS})
        warm.append(dt)
        check("C5 a request without stream is a single sweep (num_past_frames 0)", st == 200 and r_single["meta"]["densify"]["mode"] == "single", "")
    timings["warm_requests_s"] = [round(x, 4) for x in warm]
    for name, r in (("stream+defaults", r_cur if ok else None),):
        if r:
            timings["server_timing_ms"] = r.get("timing_ms")

    # C6 failure answers the node's policy relies on
    small = points(array.array("f", [1.0, 2.0, 3.0]))
    st, r, _ = call(url, "/predict", {"points": small, "no_such_key": 1})
    check("C6 an unknown top-level key is 422", st == 422, "HTTP %s" % st)
    st, r, _ = call(url, "/predict", {"points": small, "stream": {"id": "x", "timestamp_s": 1.0, "reset": True}})
    check("C6 a stream without T_world_from_ego is 400", st == 400, "HTTP %s %s" % (st, str(r)[:120]))
    st, r, _ = call(url, "/predict", {"points": points(array.array("f"))})
    check("C6 an empty cloud is 400", st == 400, "HTTP %s %s" % (st, str(r)[:120]))
    st, r, _ = call(url, "/predict", {"points": small, "params": {"no_such_param": 1}})
    check("C6 an unknown param is 400", st == 400, "HTTP %s %s" % (st, str(r)[:120]))
    st, r, _ = call(url, "/predict", {"points": {"format": "bin", "data": "!!not base64!!", "fields": ["x", "y", "z"]}})
    check("C6 bad base64 is 400", st == 400, "HTTP %s %s" % (st, str(r)[:120]))
    return finish(args, timings, 0)


def finish(args, timings, rc):
    failed = [c for c in checks if not c["ok"]]
    print("VERDICT: %d checks, %d failed, %d warnings; first request %s s, warm requests %s s" % (
        len(checks), len(failed), len(warnings), timings.get("first_request_s"), timings.get("warm_requests_s")))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"url": args.url, "profile": args.profile, "checks": checks, "warnings": warnings, "timings": timings}, f, indent=1)
            f.write("\n")
    return 1 if failed or rc else 0


if __name__ == "__main__":
    sys.exit(main())
