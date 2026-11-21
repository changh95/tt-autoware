#!/usr/bin/env python3
"""cp_server_probe.py - client-side probe of the CenterPoint TT server with the REAL clouds and poses of an input bag (Phase 3, chip window).

Why: the node publishes only the server's total time (tt/server_total_ms); the per-stage breakdown (decode, preprocess, device, postprocess) of the reply's
timing_ms is visible only to a client that keeps the reply. This probe is such a client. It builds the PRIMARY request of the wire contract ("stream mode":
base64 float32 x,y,z of the current cloud, stream = {id, timestamp_s, T_world_from_ego, reset}, params = {iou_nms_threshold 1.0, remap_classes false}) from the
clouds and the TF of an input bag, posts them one after the other paced at --rate-hz (10 Hz: the real cadence) and records, per request, the client round trip,
the request bytes and the reply's timing_ms and meta. The FIRST request after the server became READY is reported separately (one-off host set-up cost,
135 to 143 ms measured for base): run the probe before any other client touches the server. It does NOT replace the node: no densification of its own, no NMS.

USAGE (inside the Autoware container, ROS sourced; phase3_matrix.sh starts it with the input bag mounted at /ttaw_in and the output directory at /ttaw_out)
    python3 cp_server_probe.py --bag /ttaw_in --url http://tt-model-centerpoint-p150-base:20000 --profile base --out /ttaw_out/probe.json
            [--n 80] [--rate-hz 10] [--world-frame map] [--stream-id probe-1] [--selftest-synthetic]
Needs rosbag2_py, rclpy, tf2_ros, numpy. Frames without a map -> frame transform at the cloud stamp (the first 3.3 s of the sample bag) are skipped and counted.
Exit codes: 0 done, 2 usage or unreadable bag, 3 the server is not the expected one (health, model, variant), 4 no frame could be sent.
"""
import argparse
import base64
import http.client
import json
import math
import os
import statistics
import sys
import time
import urllib.parse


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def stats(v):
    v = [float(x) for x in v if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": round(statistics.mean(v), 3), "p50": round(pct(v, .5), 3), "p95": round(pct(v, .95), 3), "p99": round(pct(v, .99), 3), "max": round(max(v), 3)}


class Http:
    """one keep-alive connection (like the libcurl client of the node), reconnecting after an error"""

    def __init__(self, url, timeout):
        u = urllib.parse.urlparse(url)
        self.host, self.port, self.timeout = u.hostname, u.port or 80, timeout
        self.conn = None

    def request(self, method, path, body=None):
        for attempt in (0, 1):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                self.conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body is not None else {})
                r = self.conn.getresponse()
                return r.status, r.read()
            except (OSError, http.client.HTTPException):
                self.close()
                if attempt:
                    raise
        raise RuntimeError("unreachable")

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            finally:
                self.conn = None


def read_bag(path, n_frames, world, topic="/sensing/lidar/concatenated/pointcloud"):
    """-> (frames, skipped, tf buffer): frames = [(stamp_s, frame_id, xyz float32 array, T dict)] of the first n_frames clouds that have a TF at their stamp"""
    import numpy as np
    import rosbag2_py
    import tf2_ros
    from rclpy.duration import Duration
    from rclpy.serialization import deserialize_message
    from rclpy.time import Time
    from rosidl_runtime_py.utilities import get_message
    meta = open(os.path.join(path, "metadata.yaml"), encoding="utf-8").read()
    storage = "sqlite3"
    for line in meta.splitlines():
        if line.strip().startswith("storage_identifier:"):
            storage = line.split(":", 1)[1].strip()

    def open_reader(topics):
        r = rosbag2_py.SequentialReader()
        r.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions("", ""))
        types = {t.name: t.type for t in r.get_all_topics_and_types()}
        r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
        return r, {t: get_message(types[t]) for t in topics if t in types}
    buf = tf2_ros.Buffer(cache_time=Duration(seconds=36000))
    r, cls = open_reader(["/tf", "/tf_static"])
    while r.has_next():
        name, data, _ = r.read_next()
        for tr in deserialize_message(data, cls[name]).transforms:
            (buf.set_transform_static if name == "/tf_static" else buf.set_transform)(tr, "bag")
    r, cls = open_reader([topic])
    if topic not in cls:
        raise ValueError("%s has no %s" % (path, topic))
    dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [0, 4, 8], "itemsize": 16})
    frames, skipped = [], 0
    while r.has_next() and len(frames) < n_frames:
        name, data, _ = r.read_next()
        m = deserialize_message(data, cls[name])
        if m.point_step != 16 or len(m.fields) != 6:
            raise ValueError("cloud layout is not PointXYZIRC (point_step %d, %d fields)" % (m.point_step, len(m.fields)))
        try:
            tf = buf.lookup_transform(world, m.header.frame_id, Time(seconds=m.header.stamp.sec, nanoseconds=m.header.stamp.nanosec))
        except Exception:      # noqa: BLE001  (no transform at this stamp: skipped like the node does)
            skipped += 1
            continue
        a = np.frombuffer(bytes(m.data), dtype=dt)
        xyz = np.stack([a["x"], a["y"], a["z"]], axis=1).astype("<f4")
        keep = np.isfinite(xyz).all(axis=1) & ~(xyz == 0).all(axis=1)
        t = tf.transform
        frames.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.header.frame_id, xyz[keep],
                       {"translation": [t.translation.x, t.translation.y, t.translation.z], "rotation_xyzw": [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]}))
    return frames, skipped


def synthetic_frames(n):
    import numpy as np
    rng = np.random.RandomState(1)
    out = []
    for k in range(n):
        xyz = np.concatenate([rng.normal(c, 1.0, (500, 3)) for c in ((20, 5, -1), (35, -10, -1), (-15, 12, -1))] + [rng.uniform(-60, 60, (3000, 3))]).astype("<f4")
        out.append((1557540817.3 + 0.1 * k, "base_link", xyz, {"translation": [10.0 * 0.1 * k, 0.0, 0.0], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]}))
    return out, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag")
    ap.add_argument("--url", required=True)
    ap.add_argument("--profile", choices=("base", "tiny"), default="base")
    ap.add_argument("--n", type=int, default=80, help="number of frames to send (default 80)")
    ap.add_argument("--rate-hz", type=float, default=10.0)
    ap.add_argument("--world-frame", default="map")
    ap.add_argument("--stream-id", default=None)
    ap.add_argument("--timeout-s", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest-synthetic", action="store_true", help="synthetic clouds instead of a bag (plumbing test against the fake server)")
    a = ap.parse_args()
    if not a.bag and not a.selftest_synthetic:
        ap.error("--bag (or --selftest-synthetic) is required")
    try:
        frames, skipped = synthetic_frames(a.n) if a.selftest_synthetic else read_bag(a.bag, a.n, a.world_frame)
    except (ValueError, OSError, ImportError) as e:
        print("cp_server_probe.py: %s" % e, file=sys.stderr)
        return 2
    if not frames:
        print("cp_server_probe.py: no cloud with a %s transform at its stamp (skipped %d)" % (a.world_frame, skipped), file=sys.stderr)
        return 4
    http_c = Http(a.url, a.timeout_s)
    res = {"tool": "cp_server_probe.py", "url": a.url, "profile": a.profile, "bag": a.bag, "rate_hz": a.rate_hz, "frames_sent_planned": len(frames), "frames_skipped_no_tf": skipped,
           "mode": "stream (primary request of the wire contract)", "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        st, body = http_c.request("GET", "/health")
        h = json.loads(body.decode())
        st2, body2 = http_c.request("GET", "/info")
        info = json.loads(body2.decode())
    except (OSError, ValueError, http.client.HTTPException) as e:
        print("cp_server_probe.py: server not reachable: %s" % e, file=sys.stderr)
        return 3
    res["health"], res["info_variant"] = h, info.get("variant")
    if st != 200 or h.get("status") != "ok" or h.get("model") != "centerpoint-p150" or info.get("variant") != a.profile:
        print("cp_server_probe.py: unexpected server: health %s, variant %r (wanted %r)" % (h, info.get("variant"), a.profile), file=sys.stderr)
        return 3
    sid = a.stream_id or "probe-%d" % os.getpid()
    rows, errors = [], []
    t_start = time.monotonic()
    period = 1.0 / a.rate_hz
    for i, (stamp_s, frame_id, xyz, T) in enumerate(frames):
        delay = t_start + i * period - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        body = ('{"points":{"format":"bin","data":"' + base64.b64encode(xyz.tobytes()).decode() + '","fields":["x","y","z"],"dtype":"float32","frame_id":' + json.dumps(frame_id) +
                '},"stream":{"id":' + json.dumps(sid) + ',"timestamp_s":' + ("%.17g" % stamp_s) + ',"T_world_from_ego":' + json.dumps(T) + ',"reset":' + ("true" if i == 0 else "false") +
                '},"params":{"iou_nms_threshold":1.0,"remap_classes":false}}').encode()
        t0 = time.perf_counter()
        try:
            code, raw = http_c.request("POST", "/predict", body)
        except (OSError, http.client.HTTPException) as e:
            errors.append({"i": i, "error": "%s: %s" % (type(e).__name__, e)})
            rows.append({"i": i, "rtt_ms": (time.perf_counter() - t0) * 1e3, "error": type(e).__name__, "request_bytes": len(body), "points": int(len(xyz))})
            continue
        rtt = (time.perf_counter() - t0) * 1e3
        row = {"i": i, "rtt_ms": round(rtt, 3), "request_bytes": len(body), "points": int(len(xyz)), "http": code}
        if code != 200:
            errors.append({"i": i, "http": code, "body": raw[:200].decode(errors="replace")})
        else:
            rep = json.loads(raw.decode())
            if rep.get("model") != "centerpoint-p150" or (rep.get("meta") or {}).get("variant") != a.profile:
                errors.append({"i": i, "error": "wrong model/variant in the reply", "model": rep.get("model"), "variant": (rep.get("meta") or {}).get("variant")})
            row["timing_ms"] = rep.get("timing_ms")
            row["num_detections"] = rep.get("num_detections")
            m = rep.get("meta") or {}
            row["meta"] = {k: m.get(k) for k in ("num_points", "num_points_in_range", "num_pillars", "pillar_overflow", "is_num_pillars_within_range")}
            row["densify"] = {"mode": (m.get("densify") or {}).get("mode"), "num_points": (m.get("densify") or {}).get("num_points"), "dropped_sweeps": (m.get("densify") or {}).get("dropped_sweeps")}
        rows.append(row)
    http_c.close()
    ok = [r for r in rows if r.get("http") == 200]
    res["requests"], res["ok"], res["errors"] = len(rows), len(ok), errors[:10]
    res["first_request"] = {k: ok[0].get(k) for k in ("rtt_ms", "timing_ms", "request_bytes", "points")} if ok and ok[0]["i"] == 0 else None
    rest = ok[1:] if ok and ok[0]["i"] == 0 else ok
    res["after_first"] = {"rtt_ms": stats([r["rtt_ms"] for r in rest]), "request_bytes": stats([r["request_bytes"] for r in rest]), "points_sent": stats([r["points"] for r in rest]),
                          "num_detections": stats([r.get("num_detections") for r in rest]), "num_pillars": stats([(r.get("meta") or {}).get("num_pillars") for r in rest])}
    keys = sorted({k for r in rest for k in (r.get("timing_ms") or {})})
    res["after_first"]["server_timing_ms"] = {k: stats([(r.get("timing_ms") or {}).get(k) for r in rest]) for k in keys}
    res["n_rtt_over_100ms"] = sum(1 for r in rest if r["rtt_ms"] > 100.0)
    res["n_rtt_over_150ms"] = sum(1 for r in rest if r["rtt_ms"] > 150.0)
    res["densify_modes"] = sorted({(r.get("densify") or {}).get("mode") for r in ok} - {None})
    res["rows"] = rows
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
            fh.write("\n")
    af = res["after_first"]
    print("probe %s: %d of %d requests ok (%d skipped without TF); first request rtt %s ms; after the first: rtt p50/p95/p99/max %s/%s/%s/%s ms, server total p50 %s ms, request %s bytes p50, "
          "%s points p50; over 100 ms %d, over 150 ms %d" % (a.url, res["ok"], res["requests"], skipped, (res["first_request"] or {}).get("rtt_ms"), af["rtt_ms"].get("p50"), af["rtt_ms"].get("p95"),
                                                              af["rtt_ms"].get("p99"), af["rtt_ms"].get("max"), (af["server_timing_ms"].get("total") or {}).get("p50"),
                                                              af["request_bytes"].get("p50"), af["points_sent"].get("p50"), res["n_rtt_over_100ms"], res["n_rtt_over_150ms"]))
    return 0 if res["ok"] else 4


if __name__ == "__main__":
    sys.exit(main())
