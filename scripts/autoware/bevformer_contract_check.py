#!/usr/bin/env python3
"""bevformer_contract_check.py - the wire contract of the BEVFormer node's request writer against a bevformer-p150 server: the FIRST client of a freshly started server in the Phase 3d measurement session
(bevformer_contract_check.sh runs it), and, unchanged, its chip-free REHEARSAL against the real server application with a model that needs no chip (bevformer_contract_server.py, see
docs/phase3/bevformer-reference.md). Host python3 (numpy and Pillow: NOT -I), stdlib HTTP, nothing is started or stopped. The BEVFormer twin of bevdet_contract_check.py (whose Client, Report, card
agreement rule and image encoders it imports as a library).

  python3 bevformer_contract_check.py --url http://127.0.0.1:20000 --sample-dir DIR --frames-npy DIR --frames-jpeg DIR [--frames-bag2 DIR] [--kind chip|reference|stub] [--first] [--out DIR] [--wait S]
  python3 bevformer_contract_check.py --selftest                    # the pure functions (reply contract, request writer, agreement) on synthetic data, no server
    --sample-dir    the package's shipped sample out of the model image (samples/synthetic_6cam{.json,.reference.json,/*.png}, calib/synthetic_6cam.json): bevformer_contract_check.sh copies it
    --frames-npy    ref_bevformer_cpu.py --export-frames --transport lossless of a bevformer bag (six .npy RGB images per set as the node would send them, and per frame: the calibration with THIS frame's
                    sensor2lidar, the stream pose, the ego dynamics under the swapped names)
    --frames-jpeg   the same with --transport jpeg:95 (the node's cv::imencode bytes: PIL gives the same bytes)
    --frames-bag2   an export of ANOTHER bag (090, a few frames): its calibrations must be accepted (the SCA capacity of the real model refuses a rig above 6,144 cells per camera)
    --kind          chip: every check is a FAIL when it fails. reference: the server runs the fp32 CPU reference (bevformer_contract_server.py --model reference): the device checks (dispatch eth, grid
                    12x10) are WARN, the numerics are checked as for the chip. stub: the package's StubModel: device AND numerics checks are WARN (the wire contract is real)
    --first         this is the first client of the server: the warm-up request is timed and reported as THE first request after the start
    --no-evict      skip the stream-table eviction check (it pushes the oldest stream ids out of the server's table of 4: never against a server another client is using)

CHECKS (every line says PASS / FAIL / WARN / INFO and the number behind it; docs/phase3/bevformer-design.md 3 to 5 and 8)
  C0  the node's warm-up request: black frames, JPEG, the first frame's calibration, a stream of its own (reset true), deadline 20 s: 200 and its time; the first real request after it
  C1  GET /health, /v1/health, /: 200, status ok, model bevformer-p150 (device: ETH dispatch, 12x10 grid on the chip)
  C2  GET /info: weights repo and revision, camera order, the ten Autoware labels, the runtime defaults (score_threshold 0.2, max_num 300, physical_boxes false); the stream table is not in /info (C5)
  C3  the shipped synthetic sample against the stored fp32 reference: the package's gates (recall, precision >= 0.95 at 0.5 m, max score error <= 0.05), the expected objects at 0.2
  C4  the node's own request on a PandaSet set (lossless .npy, calibration frame_id LIDAR_TOP with the node's sensor2lidar and raw K, scale_intrinsics false, T_world_from_ego, ego under the swapped
      names, a fresh stream, NO timestamp_s): the reply meets the strict reply contract of the node's parser (frame_id LIDAR_TOP, labels, size > 0, yaw = -rot + pi, meta.rot / query / stream, sorted)
  C5  streams: a fresh id is fresh with use_prev_bev 0, then continues (1); two ids are independent; reset true is fresh; the history changes the reply (frame 1 differs from frame 0 on the same
      pixels and pose); a timestamp gap above 2 s or a backwards one restarts (the node's request never sends one); WITHOUT timestamp_s a pose jump of 100 km does not (the node never resets); a
      fifth id evicts the least recently used one
  C6  parameters and the 400 contract: unknown parameter, score_threshold 1.5, max_num 0 and 9001, an unknown ego key, an ego of the wrong length, five cameras, a duplicated and an unknown camera, no
      calibration, calibration.frame_id map, bad base64, an undecodable image, a point cloud, a wrong-shaped T_world_from_ego, a calibration beyond the SCA capacity (real model and reference only), the
      second bag's calibrations accepted
  C7  the 422 contract (extra=forbid): an unknown top-level, image, stream field, a wrong type, a bad output_format, a bad image format, a malformed body; 405 for GET /predict, 404 elsewhere
  C8  transports: PNG level 1 and .npy give identical replies; JPEG q95 against .npy (the JPEG effect ON THIS SERVER: the card's rule and score errors, reported); there is no unread-rows option
  C9  calibration.scale_intrinsics: true and false are both accepted and identical at 1600x900; at half resolution with K halved true recovers the geometry and false (the node's quirk) does not
  C10 calibration.frame_id base_link with T_ref_from_lidar against LIDAR_TOP: the same cameras give the same reply; base_link without T_ref_from_lidar (the virtual nuScenes LIDAR_TOP) is reported
  C11 the ego fields: the pose (T_world_from_ego) and the dynamics (ego, the node's slots under the swapped names) change the reply of frame 1; the natural names change it differently (design 4.5)
  C12 idle round trips (n >= --n-idle JPEG q95 requests over the bag frames in order, --idle-passes streams, one connection): p50 / p95 / p99 / max of the client round trip and of the server's
      timing_ms; every frame is a calibration the server has not seen (the geometry cache holds 8, the walk over 15 frames never hits it); the same frame twice (hit) is reported; the deadline rule of
      docs/phase3/bevformer-design.md 8.1 (idle p99 <= 280 ms keeps tt.request_timeout_ms at 400)
Output: --out/contract.json (machine readable) and --out/contract.txt. Exit code 0 when no FAIL.
"""
import argparse
import http.client
import json
import math
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bevdet_contract_check import (Client as _Client, Report, agreement, b64, dumps, jpeg_bytes_black, npy_bytes, png_bytes, pct, rstats, same_detections)  # noqa: E402  (library use of the BEVDet check)

class Client(_Client):
    """The BEVDet check's keep-alive client with a per-call timeout that really applies: its connection is created by the first call (the 5 s health poll) and keeps that socket timeout for every later
    request, which is harmless for a 1 s model and breaks a 10 s one (found by the first reference rehearsal)."""

    def call(self, method, path, body=None, timeout=120):
        if self.conn is not None:
            self.conn.timeout = timeout
            if self.conn.sock is not None:
                self.conn.sock.settimeout(timeout)
        return _Client.call(self, method, path, body, timeout)


MODEL = "bevformer-p150"
CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
CLASS_NAMES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
AUTOWARE_LABELS = ["CAR", "TRUCK", "TRUCK", "TRUCK", "TRUCK", "UNKNOWN", "MOTORCYCLE", "BICYCLE", "PEDESTRIAN", "UNKNOWN"]
EXPECTED_REVISION = "0e6d9d9c7b8aca95820b264491e19a72d10f0608"
EXPECTED_REPO = "changh95/bevformer-small-weights"
NODE_PARAMS = {"score_threshold": 0.2, "max_num": 300, "physical_boxes": False}          # the server's runtime defaults = post_process_params of the node (design 3.3)
ACCURACY_PARAMS = {"score_threshold": 0.1}                                               # the accuracy pass: every box the node's decode keeps at 0.1
CARD_GATES = {"min_recall": 0.95, "min_precision": 0.95, "max_score_err": 0.05, "dist": 0.5}
SAMPLE_EXPECT = {"CAR": 2, "PEDESTRIAN": 1, "TRUCK": 2, "UNKNOWN": 1}                     # tt_bevformer/server/smoke_test.py DEFAULT_EXPECT
DEADLINE_IDLE_P99_MS = 280.0                                                             # design 8.1 (a): idle p99 of the JPEG pass keeps tt.request_timeout_ms at 400
MAX_ROWS = 300
RUN_ID = "ttaw-d%d" % int(time.time())
CAPACITY_PROBE_F = 150.0                                                                 # fx = fy of the SCA-overflow probe (a wide field of view: every camera sees most BEV cells); verified with the package


# ----------------------------------------------------------------------------------------------------------------- pure functions (the selftest runs these)
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def build_body(images, fmt, frame, stream_id, params=None, reset=False, pose=True, ego=True, calibration=None, stream_extra=None, **extra):
    """The request the node's writer sends (design 4): six images in the node's order, calibration.frame_id LIDAR_TOP with THIS frame's sensor2lidar and the raw K, scale_intrinsics false, a stream with
    an id, reset false and the ego pose T_world_from_ego (never timestamp_s), the ego dynamics under the swapped names, the node's params. `images` = {camera: bytes}; `frame` = one entry of frames.json."""
    stream = {"id": stream_id, "reset": bool(reset)}
    if pose:
        stream["T_world_from_ego"] = frame["stream"]["T_world_from_ego"]
    stream.update(stream_extra or {})
    body = {"images": [{"camera": cam, "data": b64(images[cam]), "format": fmt} for cam in CAMERAS], "calibration": frame["calibration"] if calibration is None else calibration, "stream": stream,
            "params": dict(NODE_PARAMS if params is None else params)}
    if ego:
        body["ego"] = frame["ego"] if ego is True else ego
    body.update(extra)
    return body


def reply_problems(rep, params=None, stream=None):
    """The strict reply contract of the node's parser (design 3.3): every violation as a text; an empty list = the reply is acceptable."""
    bad = []
    if not isinstance(rep, dict):
        return ["the reply is not a JSON object"]
    if rep.get("model") != MODEL:
        bad.append("model %r" % rep.get("model"))
    if rep.get("frame_id") != "LIDAR_TOP":
        bad.append("frame_id %r (the node's frame is LIDAR_TOP)" % rep.get("frame_id"))
    dets = rep.get("detections")
    if not isinstance(dets, list):
        return bad + ["detections is not a list"]
    if rep.get("num_detections") != len(dets):
        bad.append("num_detections %r != %d rows" % (rep.get("num_detections"), len(dets)))
    mx = (params or NODE_PARAMS).get("max_num", MAX_ROWS)
    if len(dets) > mx:
        bad.append("%d detections (> max_num %d)" % (len(dets), mx))
    meta = rep.get("meta") or {}
    if meta.get("class_names") != CLASS_NAMES:
        bad.append("meta.class_names differs from the node's ten")
    if meta.get("box_convention") != "autoware":
        bad.append("meta.box_convention %r (the node's message convention is 'autoware')" % meta.get("box_convention"))
    rot, query = meta.get("rot"), meta.get("query")
    if not isinstance(rot, list) or len(rot) != len(dets):
        bad.append("meta.rot is not a list of one angle per box")
        rot = None
    if not isinstance(query, list) or len(query) != len(dets) or not all(isinstance(q, int) and 0 <= q < 900 for q in query):
        bad.append("meta.query is not a list of one decoder query (0..899) per box")
    thr = (params or NODE_PARAMS).get("score_threshold", 0.2)
    last = 2.0
    keys = ("label", "label_id", "score", "center", "size", "yaw", "velocity")
    for i, d in enumerate(dets):
        miss = [k for k in keys if k not in d]
        if miss:
            bad.append("row %d lacks %s" % (i, miss))
            continue
        nums = list(d["center"]) + list(d["size"]) + list(d["velocity"]) + [d["score"], d["yaw"]]
        if len(d["center"]) != 3 or len(d["size"]) != 3 or len(d["velocity"]) != 2:
            bad.append("row %d: center / size / velocity lengths" % i)
            continue
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in nums):
            bad.append("row %d: non-finite or non-numeric value" % i)
            continue
        if not 0 <= d["label_id"] < len(CLASS_NAMES) or d["label"] != AUTOWARE_LABELS[d["label_id"]]:
            bad.append("row %d: label %r / label_id %r (the reply carries the Autoware label the node publishes: %s)" % (i, d["label"], d["label_id"], AUTOWARE_LABELS[d["label_id"]] if 0 <= d["label_id"] < 10 else "?"))
        if min(d["size"]) <= 0:
            bad.append("row %d: size %s" % (i, d["size"]))
        if not 0.0 <= d["score"] <= 1.0 or d["score"] > last + 1e-9:
            bad.append("row %d: score %r (outside [0, 1] or not sorted descending)" % (i, d["score"]))
        if d["score"] < thr - 5e-5:
            bad.append("row %d: score %r below the requested score_threshold %r" % (i, d["score"], thr))
        if rot is not None and abs(wrap(d["yaw"] - (-rot[i] + math.pi))) > 3e-4:
            bad.append("row %d: yaw %r is not -rot + pi for rot %r" % (i, d["yaw"], rot[i]))
        last = d["score"]
    st = meta.get("stream")
    if not isinstance(st, dict) or not {"id", "fresh", "use_prev_bev"} <= set(st):
        bad.append("meta.stream lacks id / fresh / use_prev_bev: %r" % (st,))
    else:
        if stream is not None and st["id"] != stream:
            bad.append("meta.stream.id %r != the request's %r" % (st["id"], stream))
        if st["use_prev_bev"] not in (0.0, 1.0) or (st["fresh"] and st["use_prev_bev"] != 0.0) or (not st["fresh"] and st["use_prev_bev"] != 1.0):
            bad.append("meta.stream fresh %r with use_prev_bev %r" % (st["fresh"], st["use_prev_bev"]))
    return bad


def stream_of(rep):
    return ((rep or {}).get("meta") or {}).get("stream") or {}


def max_centre_diff(a, b):
    """Largest BEV centre distance and score difference between two replies' detections matched by order of score (same rows expected): (n_a, n_b, centre, score)."""
    da, db = a["detections"], b["detections"]
    if len(da) != len(db):
        return len(da), len(db), None, None
    return len(da), len(db), max([math.hypot(x["center"][0] - y["center"][0], x["center"][1] - y["center"][1]) for x, y in zip(da, db)], default=0.0), max([abs(x["score"] - y["score"]) for x, y in zip(da, db)], default=0.0)


# ----------------------------------------------------------------------------------------------------------------- inputs
class Frames:
    """An export of ref_bevformer_cpu.py --export-frames: frames.json (images, calibration per frame, pose, ego) + files."""

    def __init__(self, d):
        self.dir = d
        self.meta = json.load(open(os.path.join(d, "frames.json")))
        if self.meta.get("format") != "ttaw-bevformer-frames/1":
            raise SystemExit("%s: not a ttaw-bevformer-frames/1 export" % d)
        self.frames = self.meta["frames"]

    def __len__(self):
        return len(self.frames)

    def raw(self, i):
        return {cam: open(os.path.join(self.dir, self.frames[i]["images"][cam]["file"]), "rb").read() for cam in CAMERAS}

    def rgb(self, i):
        return {cam: np.load(os.path.join(self.dir, self.frames[i]["images"][cam]["file"])) for cam in CAMERAS}


def load_sample(sample_dir):
    spec = json.load(open(os.path.join(sample_dir, "samples", "synthetic_6cam.json")))
    ref = json.load(open(os.path.join(sample_dir, "samples", "synthetic_6cam.reference.json")))
    images = {cam: open(os.path.join(sample_dir, "samples", rel), "rb").read() for cam, rel in spec["images"].items()}
    return spec, ref, images


# ----------------------------------------------------------------------------------------------------------------- the checks
def run(a):
    rep = Report()
    cl = Client(a.url)
    kind = a.kind
    soft_dev = "FAIL" if kind == "chip" else "WARN"          # device-specific facts
    soft_num = "WARN" if kind == "stub" else "FAIL"          # numerical facts
    out = {"url": a.url, "kind": kind, "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run_id": RUN_ID}
    sample_spec, sample_ref, sample_imgs = load_sample(a.sample_dir)
    npy, jpg = Frames(a.frames_npy), Frames(a.frames_jpeg)
    n = min(len(npy), len(jpg))
    F = npy.frames
    sid = lambda tag: "%s-%s" % (RUN_ID, tag)

    def post(body, path="/predict", timeout=300):
        raw = body if isinstance(body, bytes) else dumps(body)
        return cl.call("POST", path, raw, timeout=timeout)

    # ---- health first (the server may still be warming) -------------------------------------------------------------------------------------
    t_end = time.time() + a.wait
    while True:
        try:
            st, h, _ms, _n = cl.call("GET", "/health", timeout=5)
            if st == 200 and h and h.get("status") == "ok":
                break
        except (http.client.HTTPException, OSError):
            st, h = None, None
        if time.time() >= t_end:
            break
        time.sleep(1.0)
    ok = st == 200 and h and h.get("status") == "ok" and h.get("model") == MODEL
    rep.check("PASS" if ok else "FAIL", "C1 GET /health: 200, status ok, model %s" % MODEL, json.dumps(h)[:200] if h else str(st))
    out["health"] = h
    if not ok:
        return finish(a, rep, out)
    dev = (h or {}).get("device") or {}
    rep.check("PASS" if dev.get("dispatch") == "eth" and dev.get("grid") == "12x10" else soft_dev, "C1 the device: ETH dispatch, 12x10 grid (the p150 target of every published number)", json.dumps(dev)[:160])
    for path in ("/v1/health", "/"):
        s2, j2, _m, _n = cl.call("GET", path)
        rep.check("PASS" if s2 == 200 and j2 and (path == "/" and "/predict" in j2.get("routes", []) or j2.get("status") == "ok") else "FAIL", "C1 GET %s: 200 and the documented body" % path, str(s2))

    # ---- C0 the node's warm-up request, timed -------------------------------------------------------------------------------------------------
    black = jpeg_bytes_black()
    warm = build_body({c: black for c in CAMERAS}, "jpeg", F[0], sid("warmup"), reset=True)
    st, rw, ms_w, _nb = post(warm, timeout=300)
    out["warmup_request"] = {"status": st, "ms": round(ms_w, 1), "bytes": len(dumps(warm)), "timing_ms": (rw or {}).get("timing_ms")}
    rep.check("PASS" if st == 200 and ms_w < 20000 else "FAIL", "C0 the node's warm-up request (black 1600x900 frames, JPEG, the first frame's calibration, its own stream with reset true, deadline 20 s): %.0f ms" % ms_w,
              "HTTP %s, %d body bytes, timing_ms %s" % (st, len(dumps(warm)), json.dumps((rw or {}).get("timing_ms"))[:200]))
    if a.first:
        out["first_request"] = out["warmup_request"]
        rep.check("INFO", "C0 this was the first request after the start (the cost the node pays once, inside its own 20 s deadline, against the 400 ms of a steady request)", "%.0f ms" % ms_w)
    st, rf, ms_f, _n = post(build_body(jpg.raw(0), "jpeg", F[0], sid("first")))
    out["first_real_request_ms"] = round(ms_f, 1)
    rep.check("PASS" if st == 200 else "FAIL", "C0 the first real frame after the warm-up (same calibration and pose, other stream): %.0f ms" % ms_f, "warm-up %.0f ms; the geometry is cached by lidar2img, not by stream" % ms_w)
    first_real_ok = st == 200

    # ---- C2 /info ------------------------------------------------------------------------------------------------------------------------------------
    st, info, _ms, _n = cl.call("GET", "/info")
    out["info"] = {k: info.get(k) for k in ("model", "variant", "status", "weights", "device", "input", "output", "runtime_params", "streams", "knobs", "warmup_ms", "boot_ms")} if info else None
    rep.check("PASS" if st == 200 and info and info.get("model") == MODEL and info.get("variant") == "default" else "FAIL", "C2 GET /info: model %s, variant default" % MODEL, str(st))
    w = (info or {}).get("weights") or {}
    rep.check("PASS" if w.get("revision") == EXPECTED_REVISION and w.get("repo") == EXPECTED_REPO else soft_dev, "C2 the pinned weights %s@%s" % (EXPECTED_REPO, EXPECTED_REVISION[:8]), json.dumps(w)[:200])
    inp = (info or {}).get("input") or {}
    rep.check("PASS" if list(inp.get("camera_order") or []) == list(CAMERAS) else "FAIL", "C2 camera_order = the node's hard-coded slot order F, FR, FL, B, BL, BR", json.dumps(inp.get("camera_order")))
    lab = (info or {}).get("output") or {}
    rep.check("PASS" if lab.get("labels") == AUTOWARE_LABELS else "FAIL", "C2 output.labels = the Autoware label of each of the ten network classes (bus, trailer, construction_vehicle -> TRUCK; barrier, traffic_cone -> UNKNOWN)", json.dumps(lab.get("labels"))[:160])
    rp = (info or {}).get("runtime_params") or {}
    rep.check("PASS" if all(rp.get(k) == v for k, v in NODE_PARAMS.items()) else "FAIL", "C2 the runtime parameter defaults equal the node's (bevformer.param.yaml: score_thre 0.2, max_num 300)", json.dumps(rp)[:240])
    # the shared app's /info carries no stream table (ServerSpec.info_extra is unset in tt_bevformer.server.app): the 4-id LRU, the eviction policy and the 2 s gap are proved by C5 instead
    rep.check("INFO", "C2 /info has no stream table in this package (ServerSpec.info_extra unset): the table of 4 with eviction and the 2 s gap are checked behaviourally in C5", json.dumps(sorted((info or {}).keys()))[:200])
    big = 6 * 900 * 1600 * 3 * 4 // 3 + 20000
    rep.check("PASS" if (inp.get("max_body_bytes") or 0) >= big else "FAIL", "C2 max_body_bytes holds the lossless request (%.1f MB as base64 .npy)" % (big / 1e6), str(inp.get("max_body_bytes")))
    s3, _j, _m, _n = cl.call("GET", "/v1/models")
    rep.check("PASS" if s3 == 200 else "WARN", "C2 GET /v1/models answers (the OpenAI-shaped stub)", str(s3))

    # ---- C3 the shipped sample against the stored reference -------------------------------------------------------------------------------------------
    body3 = {"images": [{"camera": c, "data": b64(sample_imgs[c]), "format": "png"} for c in CAMERAS], "calibration": {"preset": "synthetic_6cam"},
             "stream": {"id": sid("sample"), "reset": True, "T_world_from_ego": sample_spec["stream"]["T_world_from_ego"]}}
    st, r3, ms3, n3 = post(body3)
    rep.check("PASS" if st == 200 else "FAIL", "C3 POST /predict of the shipped synthetic sample (PNG, preset calibration, fresh stream, default params): 200", "%.0f ms, %d reply bytes" % (ms3, n3))
    if st == 200:
        out["sample_timing_ms"] = r3.get("timing_ms")
        ag = agreement(sample_ref["detections"], r3["detections"])
        gates = ag["recall"] >= CARD_GATES["min_recall"] and ag["precision"] >= CARD_GATES["min_precision"] and ag["score_err_max"] <= CARD_GATES["max_score_err"]
        out["sample_vs_reference"] = ag
        rep.check("PASS" if gates else soft_num, "C3 against the stored fp32 reference (the package's gates: recall, precision >= 0.95 within 0.5 m, max score error <= 0.05)",
                  "recall %.3f precision %.3f score err max %.4f centre err max %.4f m strict recall %.3f (%d reference, %d served boxes >= 0.2)" % (
                      ag["recall"], ag["precision"], ag["score_err_max"], ag["center_err_max"], ag["strict_recall"], ag["ref"], ag["dev"]))
        cnt = {}
        for d in r3["detections"]:
            cnt[d["label"]] = cnt.get(d["label"], 0) + 1
        rep.check("PASS" if all(cnt.get(k, 0) >= v for k, v in SAMPLE_EXPECT.items()) else soft_num, "C3 at least the sample's expected objects at the default 0.2 (%s)" % ",".join("%s:%d" % kv for kv in SAMPLE_EXPECT.items()), json.dumps(cnt))
        pb = reply_problems(r3, None, sid("sample"))
        rep.check("PASS" if not pb else "FAIL", "C3 the sample reply meets the reply contract (strict parser rules)", "; ".join(pb[:3]))

    # ---- C4 the node's own request on a PandaSet set ------------------------------------------------------------------------------------------------------
    f0 = npy.raw(0)
    s4 = sid("c4")
    b4 = build_body(f0, "npy", F[0], s4)
    st, r4, ms4, n4 = post(b4)
    rep.check("PASS" if st == 200 else "FAIL", "C4 the node's request (six .npy RGB frames of the bag, LIDAR_TOP calibration with the node's sensor2lidar, scale_intrinsics false, T_world_from_ego, ego under the swapped names, a fresh stream, no timestamp_s): 200",
              "%.0f ms, %d request bytes, %d reply bytes" % (ms4, len(dumps(b4)), n4))
    if st == 200:
        pb = reply_problems(r4, None, s4)
        rep.check("PASS" if not pb else "FAIL", "C4 the reply meets the strict reply contract of the node's parser (model, frame_id LIDAR_TOP, counts, labels, finite, sorted, yaw = -rot + pi, meta.rot / query / stream)", "; ".join(pb[:4]) or "%d detections" % r4["num_detections"])
        sm = stream_of(r4)
        rep.check("PASS" if sm.get("fresh") is True and sm.get("use_prev_bev") == 0.0 else "FAIL", "C4 a fresh stream: fresh true, use_prev_bev 0 (the node's first frame)", json.dumps(sm))
        rep.check("INFO", "C4 objects on this PandaSet set at the node's default threshold", "%d >= 0.2; timing_ms %s" % (r4["num_detections"], json.dumps(r4["timing_ms"])[:240]))
        out["c4_timing_ms"] = r4["timing_ms"]

    # ---- C5 streams ----------------------------------------------------------------------------------------------------------------------------------------------------
    sa, sb = sid("sa"), sid("sb")
    seq = []
    for k in range(3):
        st, r, _ms, _n = post(build_body(f0, "npy", F[0], sa))
        seq.append(stream_of(r) if st == 200 else None)
    rep.check("PASS" if all(seq) and [x["fresh"] for x in seq] == [True, False, False] and [x["use_prev_bev"] for x in seq] == [0.0, 1.0, 1.0] else "FAIL", "C5 one id over three requests: fresh, then continuing (use_prev_bev 0, 1, 1)", json.dumps(seq))
    st, r0, _ms, _n = post(build_body(f0, "npy", F[0], sb))
    rep.check("PASS" if st == 200 and stream_of(r0).get("fresh") is True else "FAIL", "C5 a second id is independent (fresh while the first is at its 3rd frame)", json.dumps(stream_of(r0)) if st == 200 else str(st))
    st, rr, _ms, _n = post(build_body(f0, "npy", F[0], sa, reset=True))
    rep.check("PASS" if st == 200 and stream_of(rr).get("fresh") is True and stream_of(rr).get("use_prev_bev") == 0.0 else "FAIL", "C5 reset:true restarts the history (fresh, use_prev_bev 0)", json.dumps(stream_of(rr)) if st == 200 else str(st))
    sc = sid("hist")
    st0, h0, _m, _n = post(build_body(f0, "npy", F[0], sc))
    st1, h1, _m, _n = post(build_body(f0, "npy", F[0], sc))
    if st0 == 200 and st1 == 200:
        differs = not same_detections(h0, h1)
        out["history_effect"] = {"frame0_detections": h0["num_detections"], "frame1_detections": h1["num_detections"], "identical": not differs}
        rep.check("PASS" if differs else soft_num, "C5 the temporal BEV history acts: frame 1 of a stream differs from frame 0 on identical pixels and pose", "%d vs %d detections" % (h0["num_detections"], h1["num_detections"]))
    # timestamp_s semantics: the node's request never sends one; a client that does gets the 2 s rule
    s_ts = sid("ts")
    seqts = []
    for t_s in (100.0, 100.5, 103.0, 102.0, 102.5):
        st, r, _ms, _n = post(build_body(f0, "npy", F[0], s_ts, stream_extra={"timestamp_s": t_s}))
        seqts.append(stream_of(r).get("fresh") if st == 200 else None)
    rep.check("PASS" if seqts == [True, False, True, True, False] else "FAIL", "C5 timestamp_s: 100.0 fresh, +0.5 s continues, +2.5 s restarts, backwards restarts, +0.5 s continues", json.dumps(seqts))
    s_nj = sid("nojump")
    jump = json.loads(json.dumps(F[0]))
    jump["stream"]["T_world_from_ego"][0][3] += 1.0e5
    st, ra, _m, _n = post(build_body(f0, "npy", F[0], s_nj))
    st2, rb2, _m, _n = post(build_body(f0, "npy", jump, s_nj))
    rep.check("PASS" if st == 200 and st2 == 200 and stream_of(rb2).get("fresh") is False else "FAIL", "C5 without timestamp_s a pose jump of 100 km does NOT restart the history (the node never resets: design D4)", json.dumps(stream_of(rb2)) if st2 == 200 else str(st2))

    # ---- C6 the 400 contract -----------------------------------------------------------------------------------------------------------------------------------------------
    base = build_body(f0, "npy", F[0], sid("neg"))

    def neg(name, body, want, key="detail"):
        s, j, _m, _n = post(body)
        d = (j or {}).get(key)
        okk = s == want and (want != 400 or isinstance(d, str)) and (want != 422 or isinstance(d, list))
        rep.check("PASS" if okk else "FAIL", "C%s %s -> HTTP %d%s" % ("6" if want == 400 else "7", name, want, " with a text detail" if want == 400 else " with a list detail"), "got %s: %s" % (s, json.dumps(d)[:140]))
    p = lambda **kw: dict(base, params=dict(NODE_PARAMS, **kw))
    neg("an unknown parameter", p(bogus=1), 400)
    neg("score_threshold 1.5", p(score_threshold=1.5), 400)
    neg("max_num 0", p(max_num=0), 400)
    neg("max_num 9001", p(max_num=9001), 400)
    neg("physical_boxes as a string", p(physical_boxes="yes"), 400)
    neg("an unknown ego key", dict(base, ego=dict(F[0]["ego"], bogus=[0, 0, 0])), 400)
    neg("an ego vector of the wrong length", dict(base, ego={"accel": [0.0, 0.0]}), 400)
    neg("five cameras", dict(base, images=base["images"][:5]), 400)
    neg("a duplicated camera", dict(base, images=base["images"][:5] + [base["images"][0]]), 400)
    neg("an unknown camera name", dict(base, images=base["images"][:5] + [dict(base["images"][5], camera="CAM_UP")]), 400)
    neg("no calibration", {k: v for k, v in base.items() if k != "calibration"}, 400)
    neg("calibration.frame_id map", dict(base, calibration=dict(F[0]["calibration"], frame_id="map")), 400)
    neg("a T_world_from_ego that is not a transform", dict(base, stream=dict(base["stream"], T_world_from_ego=[[1, 2], [3, 4]])), 400)
    neg("bad base64", dict(base, images=[dict(base["images"][0], data="@@@")] + base["images"][1:]), 400)
    neg("an undecodable image (format jpeg, npy bytes)", dict(base, images=[dict(base["images"][0], format="jpeg")] + base["images"][1:]), 400)
    neg("a point cloud", dict(base, points={"format": "list", "values": [[0, 0, 0, 0]], "fields": ["x", "y", "z", "i"]}), 400)
    wide = json.loads(json.dumps(F[0]["calibration"]))
    for c in wide["cameras"].values():
        c["intrinsics"] = [[CAPACITY_PROBE_F, 0, 800], [0, CAPACITY_PROBE_F, 450], [0, 0, 1]]
    s, j, _m, _n = post(dict(base, calibration=wide))
    out["capacity_probe"] = {"status": s, "detail": (j or {}).get("detail") if isinstance(j, dict) else None, "fx": CAPACITY_PROBE_F}
    real = kind in ("chip", "reference")
    rep.check(("PASS" if s == 400 and "calibration not supported" in str(out["capacity_probe"]["detail"]) else "FAIL") if real else "INFO",
              "C6 a calibration whose cameras see more than 6,144 BEV cells (fx = fy = %g: a wide field of view) -> HTTP 400 'calibration not supported' (the static SCA capacity; the node's dense graph would accept it)" % CAPACITY_PROBE_F,
              "got %s: %s%s" % (s, json.dumps(out["capacity_probe"]["detail"])[:160], "" if real else " (only the real model and the reference check the capacity: the stub does not)"))
    if a.frames_bag2:
        b2 = Frames(a.frames_bag2)
        got = []
        for i in range(len(b2)):
            s_, j_, _m, _n = post(build_body(b2.raw(i), "jpeg", b2.frames[i], sid("bag2")))
            got.append(s_)
        rep.check("PASS" if all(g == 200 for g in got) else "FAIL", "C6 the second bag's calibrations (%d frames) are accepted: no SCA overflow (the card tested PandaSet 019 only; the margin is 7 percent)" % len(b2), json.dumps(got))

    # ---- C7 the 422 contract -------------------------------------------------------------------------------------------------------------------------------------------------
    neg("an unknown top-level field", dict(base, bogus=1), 422)
    neg("an unknown image field", dict(base, images=[dict(base["images"][0], bogus=1)] + base["images"][1:]), 422)
    neg("an unknown stream field", dict(base, stream={"id": "x", "bogus": 1}), 422)
    neg("images of the wrong type", dict(base, images="x"), 422)
    neg("an output_format that is not json or npz", dict(base, output_format="xml"), 422)
    neg("an image format that is not auto, png, jpeg or npy", dict(base, images=[dict(base["images"][0], format="bmp")] + base["images"][1:]), 422)
    neg("stream.reset as a string that is no boolean (pydantic reads yes / no / on / off as booleans)", dict(base, stream={"id": "x", "reset": "perhaps"}), 422)
    s, j, _m, _n = cl.call("POST", "/predict", b"{not json")
    rep.check("PASS" if s == 422 and isinstance((j or {}).get("detail"), list) else "FAIL", "C7 a malformed JSON body -> HTTP 422 with a list detail", "got %s" % s)
    s1, _j, _m, _n = cl.call("GET", "/predict")
    s2, _j, _m, _n = cl.call("GET", "/nope")
    rep.check("PASS" if (s1, s2) == (405, 404) else "FAIL", "C7 GET /predict -> 405, GET /nope -> 404", "got %s, %s" % (s1, s2))

    # ---- C8 transports -------------------------------------------------------------------------------------------------------------------------------------------------------
    i8 = min(7, n - 1)
    rgb = npy.rgb(i8)
    tr = {}
    for name, fmt, enc in (("npy", "npy", npy_bytes), ("png1", "png", png_bytes)):
        imgs = {c: enc(rgb[c]) for c in CAMERAS}
        t0 = time.perf_counter()
        body = dumps(build_body(imgs, fmt, F[i8], sid("c8" + name), params=ACCURACY_PARAMS))
        enc_ms = (time.perf_counter() - t0) * 1e3
        st, r, ms, nr = post(body)
        tr[name] = (st, r, ms, len(body), enc_ms)
    body = dumps(build_body(jpg.raw(i8), "jpeg", F[i8], sid("c8jpeg"), params=ACCURACY_PARAMS))
    st, r, ms, _n = post(body)
    tr["jpeg95"] = (st, r, ms, len(body), 0.0)
    out["transports"] = {k: {"status": v[0], "client_ms": round(v[2], 1), "request_bytes": v[3], "server_total_ms": ((v[1] or {}).get("timing_ms") or {}).get("total"),
                             "server_decode_ms": ((v[1] or {}).get("timing_ms") or {}).get("decode")} for k, v in tr.items()}
    rep.check("PASS" if all(v[0] == 200 for v in tr.values()) else "FAIL", "C8 .npy, PNG level 1 and JPEG q95 of one PandaSet set (score_threshold 0.1): all 200", ", ".join("%s %.0f ms %.1f MB" % (k, v[2], v[3] / 1e6) for k, v in tr.items()))
    if all(v[0] == 200 for v in tr.values()):
        rep.check("PASS" if same_detections(tr["npy"][1], tr["png1"][1]) else "FAIL", "C8 PNG (lossless) and .npy give the identical reply", "%d detections" % tr["npy"][1]["num_detections"])
        ag = agreement(tr["npy"][1]["detections"], tr["jpeg95"][1]["detections"], thr=0.2)
        out["jpeg_vs_npy_on_this_server"] = dict(ag, jpeg_bytes=tr["jpeg95"][3], npy_bytes=tr["npy"][3], jpeg_ms=round(tr["jpeg95"][2], 1), npy_ms=round(tr["npy"][2], 1))
        rep.check("INFO", "C8 the JPEG effect ON THIS SERVER (reported, one frame, fresh stream each): JPEG q95 reply against the .npy reply, the card's rule at 0.5 m, band >= 0.2",
                  "recall %.3f precision %.3f score err p95 %.4f max %.4f centre err max %.3f m; %d vs %d boxes >= 0.2; %.1f MB vs %.1f MB, %.0f ms vs %.0f ms" % (
                      ag["recall"], ag["precision"], ag["score_err_p95"], ag["score_err_max"], ag["center_err_max"], ag["ref"], ag["dev"], tr["jpeg95"][3] / 1e6, tr["npy"][3] / 1e6, tr["jpeg95"][2], tr["npy"][2]))

    # ---- C9 calibration.scale_intrinsics -------------------------------------------------------------------------------------------------------------------------------
    cal_t = json.loads(json.dumps(F[i8]["calibration"]))
    cal_t["scale_intrinsics"] = True
    s_t, r_t, _m, _n = post(build_body(npy.raw(i8), "npy", F[i8], sid("c9t"), params=ACCURACY_PARAMS, calibration=cal_t))
    s_f, r_f = tr["npy"][0], tr["npy"][1]
    rep.check("PASS" if s_t == 200 and s_f == 200 and same_detections(r_t, r_f) else "FAIL", "C9 scale_intrinsics true and false are both accepted and identical at 1600x900 (the scale factor is 1)", "HTTP %s / %s" % (s_t, s_f))
    half = {c: np.ascontiguousarray(rgb[c][::2, ::2]) for c in CAMERAS}
    cal_h = json.loads(json.dumps(F[i8]["calibration"]))
    for c in cal_h["cameras"].values():
        k = c["intrinsics"]
        c["intrinsics"] = [[k[0][0] * 0.5, 0.0, (k[0][2] + 0.5) * 0.5 - 0.5], [0.0, k[1][1] * 0.5, (k[1][2] + 0.5) * 0.5 - 0.5], [0.0, 0.0, 1.0]]
    res = {}
    for flag in (True, False):
        cal_h["scale_intrinsics"] = flag
        res[flag] = post(build_body({c: npy_bytes(half[c]) for c in CAMERAS}, "npy", F[i8], sid("c9h%d" % flag), params=ACCURACY_PARAMS, calibration=cal_h))
    quirk_refused = res[False][0] == 400 and "calibration not supported" in str((res[False][1] or {}).get("detail"))
    if res[True][0] == 200 and quirk_refused:
        out["scale_flag_half_resolution"] = {"true": 200, "false": 400, "false_detail": (res[False][1] or {}).get("detail")}
        rep.check("PASS", "C9 at half resolution with K halved: scale_intrinsics true is accepted; false (the node's quirk, a raw K that is wrong by a factor 2 for a resized image) is REFUSED by the SCA capacity check (the cameras then see too many BEV cells), i.e. it does not recover the geometry either",
                  "true 200, false 400: %s" % str((res[False][1] or {}).get("detail"))[:140])
    elif res[True][0] == 200 and res[False][0] == 200 and tr["npy"][0] == 200:
        ref = tr["npy"][1]["detections"]
        ag_t, ag_f = agreement(ref, res[True][1]["detections"], thr=0.2), agreement(ref, res[False][1]["detections"], thr=0.2)
        out["scale_flag_half_resolution"] = {"true_vs_full": ag_t, "false_vs_full": ag_f}
        rep.check("PASS" if ag_t["recall"] > ag_f["recall"] or ag_t["center_err_max"] < ag_f["center_err_max"] else soft_num,
                  "C9 at half resolution with K halved (the node's bilinear resize brings the images to 1600x900): scale_intrinsics true recovers the full-resolution geometry, false (the node's quirk, a raw K for a resized image) does not",
                  "true: recall %.3f precision %.3f; false: recall %.3f precision %.3f (against the full-resolution reply, the card's rule, band >= 0.2)" % (ag_t["recall"], ag_t["precision"], ag_f["recall"], ag_f["precision"]))
    else:
        rep.check("FAIL", "C9 half-resolution requests answered 200 (true) and 200 or the capacity 400 (false)", "%s / %s" % (res[True][0], res[False][0]))

    # ---- C10 calibration.frame_id base_link against LIDAR_TOP ----------------------------------------------------------------------------------------------------------
    T_bl = np.eye(4)
    T_bl[2, 3] = 1.55                                                                    # LIDAR_TOP 1.55 m above base_link, no rotation (the bag's static transform)
    cal_b = {"frame_id": "base_link", "scale_intrinsics": False, "T_ref_from_lidar": T_bl.tolist(), "cameras": {}}
    for c, v in F[i8]["calibration"]["cameras"].items():
        cal_b["cameras"][c] = {"intrinsics": v["intrinsics"], "T_ref_from_camera": (T_bl @ np.array(v["T_ref_from_camera"])).tolist()}
    s_b, r_b, _m, _n = post(build_body(npy.raw(i8), "npy", F[i8], sid("c10b"), params=ACCURACY_PARAMS, calibration=cal_b))
    if s_b == 200 and tr["npy"][0] == 200:
        na, nb_, dc, dsc = max_centre_diff(tr["npy"][1], r_b)
        rep.check("PASS" if na == nb_ and dc is not None and dc < 0.01 and dsc < 0.01 else soft_num, "C10 the same cameras given in base_link with T_ref_from_lidar (LIDAR_TOP 1.55 m up) give the reply of the LIDAR_TOP calibration",
                  "%d / %d detections, centre diff max %s m, score diff max %s" % (na, nb_, "n/a" if dc is None else "%.5f" % dc, "n/a" if dsc is None else "%.5f" % dsc))
    else:
        rep.check("FAIL", "C10 base_link calibration answered 200", str(s_b))
    cal_v = json.loads(json.dumps(cal_b))
    cal_v.pop("T_ref_from_lidar")
    s_v, r_v, _m, _n = post(build_body(npy.raw(i8), "npy", F[i8], sid("c10v"), params=ACCURACY_PARAMS, calibration=cal_v))
    if s_v == 200 and tr["npy"][0] == 200:
        na, nb_, dc, dsc = max_centre_diff(tr["npy"][1], r_v)
        rep.check("INFO", "C10 base_link WITHOUT T_ref_from_lidar (the server's virtual nuScenes LIDAR_TOP: -90 degrees about z, 1.84 m up): a different frame, so a different reply (the node's request never does this)",
                  "%d / %d detections, centre diff %s" % (na, nb_, "n/a (different counts)" if dc is None else "%.3f m" % dc))

    # ---- C11 the ego fields --------------------------------------------------------------------------------------------------------------------------------------------------
    i1 = 1 if n > 1 else 0
    f1 = npy.raw(i1)

    def two(tag, kw0, kw1):
        s_ = sid("c11" + tag)
        st_a, ra_, _m, _n = post(build_body(f0, "npy", F[0], s_, params=ACCURACY_PARAMS, **kw0))
        st_b, rb_, _m, _n = post(build_body(f1, "npy", F[i1], s_, params=ACCURACY_PARAMS, **kw1))
        return rb_ if st_a == 200 and st_b == 200 else None
    r_node = two("node", {}, {})
    r_noego = two("noego", {"ego": False}, {"ego": False})
    r_nopose = two("nopose", {"pose": False}, {"pose": False})
    # natural names: twist.linear (the node's can_bus[7:10], frames.json ego.accel) sent as `velocity` and accel.linear (the node's [13:16], ego.velocity) sent as `accel`: what the training layout expects,
    # not what the node feeds (the node's slots are filled under the swapped names, design D2)
    natural = lambda f: {"accel": f["ego"]["velocity"], "rotation_rate": f["ego"]["rotation_rate"], "velocity": f["ego"]["accel"]}
    r_nat = two("natural", {"ego": natural(F[0])}, {"ego": natural(F[i1])})
    if all(x is not None for x in (r_node, r_noego, r_nopose, r_nat)):
        def eff(r):
            ag = agreement(r_node["detections"], r["detections"], thr=0.2)
            return "recall %.3f precision %.3f score err max %.4f centre err max %.3f m" % (ag["recall"], ag["precision"], ag["score_err_max"], ag["center_err_max"])
        out["ego_effects_frame1"] = {"vs_no_ego": agreement(r_node["detections"], r_noego["detections"], thr=0.2), "vs_no_pose": agreement(r_node["detections"], r_nopose["detections"], thr=0.2),
                                     "vs_natural_names": agreement(r_node["detections"], r_nat["detections"], thr=0.2)}
        rep.check("PASS" if not same_detections(r_node, r_noego) else soft_num, "C11 the ego dynamics reach the network: frame 1 with the node's ego differs from frame 1 without any ego", eff(r_noego))
        rep.check("PASS" if not same_detections(r_node, r_nopose) else soft_num, "C11 the pose reaches the network: frame 1 with T_world_from_ego differs from frame 1 at a static (identity) ego (the history is shifted by the ego motion)", eff(r_nopose))
        rep.check("INFO", "C11 the node's slots sent under the NATURAL names (velocity as velocity, acceleration as acceleration: what the training layout expects, not what the node feeds): the reply differs, so the swapped names (design D2) matter",
                  "same reply: %s; %s" % (same_detections(r_node, r_nat), eff(r_nat)))
    else:
        rep.check("FAIL", "C11 the ego-field requests answered 200", "")

    # ---- C12 idle round trips, the deadline rule, a geometry cache hit ----------------------------------------------------------------------------------------------
    rtt, srv, dec, mdl = [], [], [], []
    for pas in range(a.idle_passes):
        stream = sid("idle%d" % pas)
        for i in range(n):
            st, r, ms, _n = post(build_body(jpg.raw(i), "jpeg", F[i], stream))
            if st != 200:
                rep.check("FAIL", "C12 idle request answered 200", str(st))
                break
            tm = r.get("timing_ms") or {}
            rtt.append(ms)
            srv.append(tm.get("total", float("nan")))
            dec.append(tm.get("decode", float("nan")))
            mdl.append(tm.get("model_call", float("nan")))
    if rtt:
        good = lambda v: [x for x in v if x == x]
        idle = rstats(rtt)
        idle["server_total_ms"], idle["server_decode_ms"], idle["server_model_call_ms"] = rstats(good(srv)), rstats(good(dec)), rstats(good(mdl))
        idle["request_bytes_mean"] = int(statistics.mean(len(dumps(build_body(jpg.raw(i), "jpeg", F[i], "x"))) for i in range(min(n, 3))))
        out["idle_roundtrip"] = idle
        rep.check("PASS" if idle["n"] >= a.n_idle else "FAIL", "C12 idle round trips (%d JPEG q95 requests over the bag frames in order, %d stream(s), one connection, a new calibration every frame)" % (idle["n"], a.idle_passes),
                  "round trip p50 %.1f p95 %.1f p99 %.1f max %.1f ms; server total p50 %s decode p50 %s model_call p50 %s ms" % (
                      idle["p50_ms"], idle["p95_ms"], idle["p99_ms"], idle["max_ms"], idle["server_total_ms"].get("p50_ms"), idle["server_decode_ms"].get("p50_ms"), idle["server_model_call_ms"].get("p50_ms")))
        if first_real_ok:
            lim = max(1.5 * idle["p50_ms"], idle["p50_ms"] + 100.0)
            rep.check("PASS" if out["first_real_request_ms"] <= lim else "WARN", "C0 the warm-up absorbed the first-call cost: the first real frame (%.0f ms) is within 1.5 x the idle median (%.0f ms) or 100 ms of it" % (out["first_real_request_ms"], idle["p50_ms"]),
                      "the warm-up itself took %.0f ms (card: about 6 s for the first request of a boot)" % out["warmup_request"]["ms"])
        rep.check(("PASS" if idle["p99_ms"] <= DEADLINE_IDLE_P99_MS else "WARN") if kind == "chip" else "INFO", "C12 the deadline rule input (design 8.1 a): idle p99 <= %.0f ms keeps tt.request_timeout_ms at 400 (otherwise raise it toward the 420 ms cap and say so; the loaded legs are the harness's)" % DEADLINE_IDLE_P99_MS,
                  "p99 %.1f ms" % idle["p99_ms"])
    t_miss = post(build_body(jpg.raw(2 % n), "jpeg", F[2 % n], sid("hit1")))
    t_hit = post(build_body(jpg.raw(2 % n), "jpeg", F[2 % n], sid("hit2")))
    if t_miss[0] == 200 and t_hit[0] == 200:
        out["geometry_cache"] = {"miss_ms": round(t_miss[2], 1), "hit_ms": round(t_hit[2], 1)}
        rep.check("INFO", "C12 the same frame and calibration twice (other streams): the second request finds its geometry in the server's cache of 8", "first %.0f ms, second %.0f ms (the node's calibration changes every frame, so its requests behave like the first)" % (t_miss[2], t_hit[2]))
    # ---- stream eviction last ------------------------------------------------------------------------------------------------------------------------------------------
    if a.no_evict:
        rep.check("INFO", "C5 the eviction check was skipped (--no-evict)")
    else:
        ids = [sid("ev%d" % i) for i in range(5)]
        for i in ids:
            post(build_body(f0, "npy", F[0], i))
        st, r, _ms, _n = post(build_body(f0, "npy", F[0], ids[0]))
        rep.check("PASS" if st == 200 and stream_of(r).get("fresh") is True else "FAIL", "C5 five fresh ids with a table of four: the first id was evicted, its next request is fresh again", json.dumps(stream_of(r)) if st == 200 else str(st))
    st, info2, _ms, _n = cl.call("GET", "/info")
    out["streams_after"] = (info2 or {}).get("streams")
    return finish(a, rep, out)


def finish(a, rep, out):
    out["checks"] = rep.rows
    out["failed"], out["warned"] = rep.failed, rep.warned
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(out, open(os.path.join(a.out, "contract.json"), "w"), indent=1)
        open(os.path.join(a.out, "contract.txt"), "w").write("\n".join("%-4s %s%s" % (r["status"], r["check"], ("  [%s]" % r["detail"]) if r["detail"] else "") for r in rep.rows) + "\n")
    print("%d FAIL, %d WARN of %d checks" % (rep.failed, rep.warned, len(rep.rows)))
    return 0 if not rep.failed else 1


def selftest():
    """The pure functions: the reply contract (a good reply and many defects), the request writer."""
    fails = []

    def ck(name, cond, detail=""):
        print("%s %s %s" % ("ok  " if cond else "FAIL", name, detail))
        if not cond:
            fails.append(name)

    def det(label_id, score, x, y, rot=0.3):
        return {"label": AUTOWARE_LABELS[label_id], "label_id": label_id, "score": score, "center": [x, y, 0.8], "size": [1.9, 4.5, 1.6], "yaw": round(wrap(-rot + math.pi), 4), "velocity": [0.1, -0.2]}
    good = {"model": MODEL, "frame_id": "LIDAR_TOP", "num_detections": 2, "detections": [det(0, 0.9, 10, 0, 0.3), det(8, 0.3, 5, 5, -2.0)], "timing_ms": {"total": 1.0},
            "meta": {"class_names": CLASS_NAMES, "box_convention": "autoware", "rot": [0.3, -2.0], "query": [5, 7], "stream": {"id": "s", "fresh": True, "use_prev_bev": 0.0}}}
    ck("a good reply has no problem", reply_problems(good, None, "s") == [], str(reply_problems(good, None, "s")))

    def mut(f):
        r = json.loads(json.dumps(good))
        f(r)
        return reply_problems(r, None, "s")
    for name, f in (("wrong model", lambda r: r.__setitem__("model", "x")), ("frame_id base_link", lambda r: r.__setitem__("frame_id", "base_link")), ("num_detections", lambda r: r.__setitem__("num_detections", 3)),
                    ("label_id out of range", lambda r: r["detections"][0].__setitem__("label_id", 10)), ("label is the network class, not the Autoware label", lambda r: r["detections"][0].__setitem__("label", "car")),
                    ("size <= 0", lambda r: r["detections"][0].__setitem__("size", [1.9, 0, 1.6])), ("score above 1", lambda r: r["detections"][0].__setitem__("score", 1.2)),
                    ("not sorted", lambda r: r["detections"].reverse()), ("below the threshold", lambda r: r["detections"][1].__setitem__("score", 0.1)),
                    ("yaw is not -rot + pi", lambda r: r["detections"][0].__setitem__("yaw", 0.1)), ("non-finite", lambda r: r["detections"][0].__setitem__("center", [float("nan"), 0, 0])),
                    ("class_names", lambda r: r["meta"].__setitem__("class_names", CLASS_NAMES[::-1])), ("box_convention", lambda r: r["meta"].__setitem__("box_convention", "physical")),
                    ("meta.rot length", lambda r: r["meta"].__setitem__("rot", [0.3])), ("meta.query out of range", lambda r: r["meta"].__setitem__("query", [5, 900])),
                    ("stream meta", lambda r: r["meta"].__setitem__("stream", {"id": "s"})), ("stream id", lambda r: r["meta"]["stream"].__setitem__("id", "other")),
                    ("fresh with use_prev_bev 1", lambda r: r["meta"]["stream"].__setitem__("use_prev_bev", 1.0)), ("missing field", lambda r: r["detections"][0].pop("yaw")),
                    ("detections not a list", lambda r: r.__setitem__("detections", {})), ("velocity length", lambda r: r["detections"][0].__setitem__("velocity", [1.0]))):
        ck("reply defect caught: %s" % name, len(mut(f)) > 0)
    cont = json.loads(json.dumps(good))
    cont["meta"]["stream"] = {"id": "s", "fresh": False, "use_prev_bev": 1.0}
    ck("a continuing stream (fresh false, use_prev_bev 1) is acceptable", reply_problems(cont, None, "s") == [])
    ck("yaw wraps: -rot + pi for rot -2.9 is 6.04 and is accepted as -0.2432", reply_problems(dict(good, detections=[det(0, 0.9, 1, 1, -2.9)], num_detections=1, meta=dict(good["meta"], rot=[-2.9], query=[1])), None, "s") == [])
    frame = {"calibration": {"frame_id": "LIDAR_TOP", "scale_intrinsics": False, "cameras": {}}, "stream": {"T_world_from_ego": [[1.0, 0, 0, 5.0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]},
             "ego": {"accel": [1.0, 2.0, 3.0], "rotation_rate": [0.0, 0.0, 0.1], "velocity": [7.0, 8.0, 9.0]}}
    body = build_body({c: b"x" for c in CAMERAS}, "jpeg", frame, "sid")
    ck("request writer: keys images, calibration, stream, params, ego; six cameras in the node's order; reset false; T_world_from_ego; NO timestamp_s; scale_intrinsics false; frame_id LIDAR_TOP",
       set(body) == {"images", "calibration", "stream", "params", "ego"} and [i["camera"] for i in body["images"]] == list(CAMERAS) and body["stream"] == {"id": "sid", "reset": False, "T_world_from_ego": frame["stream"]["T_world_from_ego"]}
       and "timestamp_s" not in body["stream"] and body["calibration"]["scale_intrinsics"] is False and body["calibration"]["frame_id"] == "LIDAR_TOP" and body["params"] == NODE_PARAMS)
    b2 = build_body({c: b"x" for c in CAMERAS}, "jpeg", frame, "sid", pose=False, ego=False, reset=True)
    ck("request writer variants: no pose, no ego, reset", "T_world_from_ego" not in b2["stream"] and "ego" not in b2 and b2["stream"]["reset"] is True)
    ck("max_centre_diff", max_centre_diff(good, good)[2:] == (0.0, 0.0) and max_centre_diff(good, dict(good, detections=good["detections"][:1]))[2] is None)
    ck("the CAMERAS and CLASS_NAMES agree with the package's constants as the contract names them", CAMERAS[0] == "CAM_FRONT" and CAMERAS[1] == "CAM_FRONT_RIGHT" and len(CLASS_NAMES) == 10 and len(AUTOWARE_LABELS) == 10)
    print("selftest: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
    return 0 if not fails else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--sample-dir")
    ap.add_argument("--frames-npy")
    ap.add_argument("--frames-jpeg")
    ap.add_argument("--frames-bag2")
    ap.add_argument("--kind", choices=("chip", "reference", "stub"), default="chip")
    ap.add_argument("--n-idle", type=int, default=30)
    ap.add_argument("--idle-passes", type=int, default=2)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--no-evict", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--wait", type=float, default=0.0, help="wait up to S seconds for /health to answer ok before the first check")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.sample_dir and a.frames_npy and a.frames_jpeg):
        ap.error("--sample-dir, --frames-npy and --frames-jpeg are required (or --selftest)")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
