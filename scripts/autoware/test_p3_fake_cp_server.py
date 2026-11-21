#!/usr/bin/env python3
"""test_p3_fake_cp_server.py - a FAKE CenterPoint TT server for the chip-free plumbing tests of the Phase 3 tooling (replay_cp.sh, the stand-in node,
cp_server_probe.py). It speaks the wire contract of tt-model/centerpoint-p150 as written down for Phase 3 (GET /health, GET /info, POST /predict with a
base64 float32 point cloud in a JSON body, optional "stream" and "params" objects) but computes its "detections" with a trivial deterministic function of
the points (the densest 10 m cells), not with a model. It is NOT the real server and proves nothing about the model.

USAGE   python3 test_p3_fake_cp_server.py [--host 127.0.0.1] [--port 20000] [--variant base|tiny] [--delay-ms 0] [--fail-every 0] [--first-delay-ms 0]
  --delay-ms D        sleep D ms in every /predict (emulates server time)      --first-delay-ms D  extra sleep in the first /predict (the one-off first-request cost)
  --fail-every N      answer every Nth /predict with 500 (0 = never)
Stdlib + numpy (the Autoware container has both). Unknown JSON keys are answered with 422, a missing pose of a "stream" with 400, like the real one.
"""
import argparse
import base64
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

MODEL = "centerpoint-p150"
LABELS = {1: "CAR", 2: "TRUCK", 3: "BUS", 6: "BICYCLE", 7: "PEDESTRIAN"}
LABEL_CYCLE = (1, 2, 3, 6, 7)
TOP = {"points", "stream", "params"}
PTS = {"format", "data", "fields", "dtype", "frame_id"}


def detect(xyz, cell=10.0, k=12):
    """deterministic stand-in 'model': the k most populated cell x cell BEV cells -> boxes. xyz: (N, 3) float32."""
    if len(xyz) == 0:
        return []
    ij = np.floor(xyz[:, :2] / cell).astype(np.int64)
    keys, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    order = np.argsort(-cnt, kind="stable")[:k]
    out = []
    top = float(cnt[order[0]])
    for rank, c in enumerate(order):
        sel = xyz[inv == c]
        ctr = sel.mean(axis=0)
        ext = sel.max(axis=0) - sel.min(axis=0)
        lab = LABEL_CYCLE[int((keys[c][0] * 31 + keys[c][1]) % len(LABEL_CYCLE))]
        out.append({"label": LABELS[lab], "label_id": lab, "score": round(0.36 + 0.6 * float(cnt[c]) / top, 4), "center": [round(float(v), 3) for v in ctr],
                    "size": [round(float(max(ext[0], 1.0)), 3), round(float(max(ext[1], 0.6)), 3), round(float(max(ext[2], 0.8)), 3)],
                    "yaw": round(float(-3.2 + 0.37 * rank), 4)})
    out.sort(key=lambda d: -d["score"])
    return out


class State:
    def __init__(self, a):
        self.variant, self.delay, self.first_delay, self.fail_every = a.variant, a.delay_ms / 1e3, a.first_delay_ms / 1e3, a.fail_every
        self.n = 0
        self.lock = threading.Lock()
        self.streams = {}


class H(BaseHTTPRequestHandler):
    server_version = "fake-centerpoint/0"

    def log_message(self, fmt, *args):   # one access line per request, like uvicorn's
        sys.stderr.write('INFO: %s - "%s" %s\n' % (self.address_string(), args[0] if args else "", " ".join(str(a) for a in args[1:2])))
        sys.stderr.flush()

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        st = self.server.st
        if self.path == "/health":
            self._send(200, {"status": "ok", "model": MODEL, "device": {"dispatch": "eth", "fake": True}, "error": None})
        elif self.path == "/info":
            self._send(200, {"model": MODEL, "variant": st.variant, "fake": True, "host_params": {"iou_nms_threshold": 0.1, "circle_nms_dist_threshold": 0.5},
                             "runtime_params": {}, "input": {"point_fields": ["x", "y", "z", "time_lag"]}, "output": {"labels": list(LABELS.values())}})
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        st = self.server.st
        if self.path != "/predict":
            return self._send(404, {"detail": "not found"})
        t0 = time.perf_counter()
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n)
        with st.lock:
            st.n += 1
            k = st.n
        if st.fail_every and k % st.fail_every == 0:
            return self._send(500, {"detail": "inference failed: fake failure"})
        try:
            body = json.loads(raw)
        except ValueError as e:
            return self._send(400, {"detail": "bad json: %s" % e})
        if not isinstance(body, dict) or set(body) - TOP or "points" not in body:
            return self._send(422, {"detail": "unknown or missing key: %s" % sorted(set(body) - TOP) if isinstance(body, dict) else "not an object"})
        p = body["points"]
        if not isinstance(p, dict) or set(p) - PTS:
            return self._send(422, {"detail": "unknown key in points"})
        fields = p.get("fields")
        if p.get("format") != "bin" or fields not in (["x", "y", "z"], ["x", "y", "z", "time_lag"]) or p.get("dtype", "float32") != "float32":
            return self._send(400, {"detail": "unsupported points format/fields/dtype"})
        try:
            arr = np.frombuffer(base64.b64decode(p["data"], validate=True), dtype="<f4")
        except Exception as e:      # noqa: BLE001
            return self._send(400, {"detail": "bad base64: %s" % e})
        nf = len(fields)
        if len(arr) % nf:
            return self._send(400, {"detail": "data length is not a multiple of the row size"})
        xyz = arr.reshape(-1, nf)[:, :3]
        xyz = xyz[np.isfinite(xyz).all(axis=1) & ~(xyz == 0).all(axis=1)]
        if len(xyz) == 0:
            return self._send(400, {"detail": "the point cloud is empty"})
        sm = body.get("stream")
        mode = "single"
        if sm is not None:
            if not isinstance(sm, dict) or "T_world_from_ego" not in sm or "id" not in sm or "timestamp_s" not in sm:
                return self._send(400, {"detail": "stream needs id, timestamp_s and T_world_from_ego (missing pose)"})
            tr = sm["T_world_from_ego"]
            if not isinstance(tr, dict) or len(tr.get("translation", [])) != 3 or len(tr.get("rotation_xyzw", [])) != 4:
                return self._send(400, {"detail": "bad T_world_from_ego"})
            with st.lock:
                prev = st.streams.get(sm["id"])
                st.streams[sm["id"]] = sm["timestamp_s"]
            mode = "stream"
        elif nf == 4:
            mode = "pre-densified"
        t_dec = time.perf_counter()
        time.sleep(st.delay + (st.first_delay if k == 1 else 0.0))
        dets = detect(xyz)
        t1 = time.perf_counter()
        total = (t1 - t0) * 1e3
        self._send(200, {"model": MODEL, "frame_id": p.get("frame_id", "base_link"), "num_detections": len(dets), "detections": dets,
                         "meta": {"variant": st.variant, "num_points": int(len(xyz)), "num_points_in_range": int(len(xyz)), "num_pillars": 0, "pillar_overflow": False,
                                  "is_num_pillars_within_range": True, "densify": {"mode": mode, "num_points": int(len(xyz)), "dropped_sweeps": 0}, "fake": True},
                         "timing_ms": {"decode": round((t_dec - t0) * 1e3, 3), "preprocess": 0.0, "device": round((t1 - t_dec) * 1e3, 3), "postprocess": 0.0,
                                       "model_call": round((t1 - t_dec) * 1e3, 3), "total": round(total, 3)}})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--variant", default="base", choices=("base", "tiny"))
    ap.add_argument("--delay-ms", type=float, default=0.0)
    ap.add_argument("--first-delay-ms", type=float, default=0.0)
    ap.add_argument("--fail-every", type=int, default=0)
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), H)
    srv.st = State(a)
    print("fake CenterPoint server (variant %s) on %s:%d" % (a.variant, a.host, a.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
