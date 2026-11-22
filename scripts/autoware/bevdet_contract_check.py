#!/usr/bin/env python3
"""bevdet_contract_check.py - the wire contract of the BEVDet node's request writer against a bevdet-p150 server: the FIRST client of a freshly started server in the Phase 3c chip window
(bevdet_contract_check.sh runs it), and, unchanged, its chip-free REHEARSAL against the real server application with a model that needs no chip (bevdet_contract_server.py, see
docs/phase3/bevdet-reference.md). Host python3 (numpy and Pillow: NOT -I), stdlib HTTP, nothing is started or stopped.

  python3 bevdet_contract_check.py --url http://127.0.0.1:20000 --sample-dir DIR --frames-npy DIR --frames-jpeg DIR [--calib2 FILE] [--kind chip|reference|stub] [--first] [--out DIR] [--wait S]
  python3 bevdet_contract_check.py --selftest                    # the pure functions (agreement rule, reply contract, request writer) on synthetic data, no server
    --sample-dir    the package's shipped sample out of the model image (samples/synthetic_6cam{.json,.reference.json,/*.png}, calib/synthetic_6cam.json): bevdet_contract_check.sh copies it
    --frames-npy    ref_bevdet_cpu.py --export-frames --transport lossless of a BEVDet bag (the six .npy RGB images per key frame as the node would send them, frames.json, calibration.json)
    --frames-jpeg   the same with --transport jpeg:95 (the node's cv::imencode bytes)
    --calib2        calibration.json of ANOTHER bag (090): the cost of a calibration the server has not seen (the cache holds 4)
    --kind          chip: every check is a FAIL when it fails. reference: the server runs the fp32 CPU reference (bevdet_contract_server.py --model reference): the device checks (dispatch eth, grid
                    12x10, weights revision) are WARN, the numerics are checked as for the chip. stub: the package's StubModel: device AND numerics checks are WARN (the wire contract is real)
    --first         this is the first client of the server: the warm-up request is timed and reported as THE first request after the start
    --no-evict      skip the stream-table eviction check (it pushes the oldest stream ids out of the server's table of 4: never against a server another client is using)

CHECKS (every line says PASS / FAIL / WARN / INFO and the number behind it)
  C0  the node's warm-up request: black frames, JPEG, the bag's calibration, a stream of its own, deadline 10 s: 200 and its time; the first real request after it with the same calibration
  C1  GET /health, /v1/health, /: 200, status ok, model bevdet-p150 (device: ETH dispatch, 12x10 grid on the chip)
  C2  GET /info: variant, weights repo and revision, camera order, the 10 labels and their Autoware labels, the runtime defaults equal the node's YAML values (design 4.4), the stream table (4)
  C3  the shipped synthetic sample against the stored fp32 reference: the card's gates (recall, precision >= 0.95 at 0.5 m by the card's rule, max score error <= 0.05), the expected eight objects
  C4  the node's own request on a PandaSet frame (lossless .npy, calibration.scale_intrinsics false, a fresh stream, the node's params): the reply meets the strict reply contract of the node's parser
  C5  streams: a fresh id starts at frame 0 with flag 1 and counts, two ids are independent, reset gives flag 0, the history changes the reply (frame 1 differs from frame 0 on the same pixels),
      a fifth id evicts the least recently used (its next frame is frame 0 again)
  C6  parameters and the 400 contract: an unknown parameter, an out-of-range threshold, a nms_rescale_factor of 9 numbers, five cameras, a duplicated camera, an unknown camera, a missing
      calibration, bad base64, an undecodable image, a point cloud, a calibration beyond the BEVPool capacity: HTTP 400 with a text detail
  C7  the 422 contract (extra=forbid): an unknown top-level, image, stream and calibration-free field, a wrong type, a bad output_format, a malformed body; 405 for GET /predict, 404 elsewhere
  C8  transports: PNG level 1 and .npy give identical replies; JPEG q95 against .npy (the JPEG effect ON THIS SERVER: the card's rule and score errors, reported); the unread top rows zeroed give
      the identical reply to the original (the tail-fix option of the design is exact for this server)
  C9  calibration.scale_intrinsics: true and false are both accepted and identical at 1600x900; at half resolution with K halved, true recovers the geometry and false (the node's quirk) does not
  C10 idle round trips (n >= --n-idle JPEG q95 requests over the bag frames in order, two streams, one connection): p50 / p95 / p99 / max of the client round trip and of the server's timing_ms; the
      deadline rule of docs/phase3/bevdet-design.md 5.3 (p99 <= 200 ms keeps tt.request_timeout_ms at 300); the cost of a calibration the server has not seen (--calib2)
Output: --out/contract.json (machine readable) and --out/contract.txt. Exit code 0 when no FAIL.
"""
import argparse
import base64
import http.client
import io
import json
import math
import os
import statistics
import sys
import time
import urllib.parse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "bevdet-p150"
NODE_CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
CLASS_NAMES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
AUTOWARE_LABELS = ["CAR", "TRUCK", "UNKNOWN", "BUS", "TRAILER", "UNKNOWN", "MOTORCYCLE", "BICYCLE", "PEDESTRIAN", "UNKNOWN"]
EXPECTED_REVISION = "391466349a1b39c93b9865364a8088110ca8d97b"
EXPECTED_REPO = "AutowareFoundation/tensorrt_bevdet"
# the node's request parameters = the values of bevdet.param.yaml and bevdet_r50_4dlongterm_depth.yaml (design 4.4); also the server's runtime defaults
NODE_PARAMS = {"score_threshold": 0.2, "decode_score_threshold": 0.1, "nms_iou_threshold": 0.2, "max_pre_nms": 500, "max_detections": 500,
               "nms_rescale_factor": [1.0, 0.7, 0.7, 0.4, 0.55, 1.1, 1.0, 1.0, 1.5, 3.5]}
ACCURACY_PARAMS = dict(NODE_PARAMS, score_threshold=0.1)       # the accuracy pass: every box the vendor decode keeps
CARD_GATES = {"min_recall": 0.95, "min_precision": 0.95, "max_score_err": 0.05, "dist": 0.5}
SAMPLE_EXPECT = {"car": 3, "truck": 1, "bus": 1, "pedestrian": 1, "bicycle": 1, "traffic_cone": 1}
ROW_KEYS = ("label", "label_id", "autoware_label", "score", "center", "size", "yaw", "velocity", "twist")
TWIST_MIN_SPEED = 0.1                # m/s: below it the rounded velocity of the reply does not fix the direction behind twist.angular.z
VEL_ROUND = 1.0e-3                   # the reply rounds velocity to 3 decimals
DEADLINE_IDLE_P99_MS = 200.0         # design 5.3 (a): idle p99 of the JPEG pass keeps the 300 ms default
RUN_ID = "ttaw-c%d" % int(time.time())


class Report:
    def __init__(self):
        self.rows, self.failed, self.warned = [], 0, 0

    def check(self, status, what, detail=""):
        if status == "FAIL":
            self.failed += 1
        if status == "WARN":
            self.warned += 1
        self.rows.append({"status": status, "check": what, "detail": detail})
        print("%-4s %s%s" % (status, what, ("  [%s]" % detail) if detail else ""), flush=True)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def rstats(v):
    return {"n": len(v), "p50_ms": round(pct(v, .5), 2), "p95_ms": round(pct(v, .95), 2), "p99_ms": round(pct(v, .99), 2), "max_ms": round(max(v), 2), "min_ms": round(min(v), 2),
            "mean_ms": round(statistics.mean(v), 2)} if v else {"n": 0}


class Client:
    """One keep-alive connection like the node's libcurl client."""

    def __init__(self, url):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.conn = None

    def call(self, method, path, body=None, timeout=120):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        t0 = time.perf_counter()
        try:
            self.conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body is not None else {})
            r = self.conn.getresponse()
            data = r.read()
        except (http.client.HTTPException, OSError):
            self.conn.close()
            self.conn = None
            raise
        ms = (time.perf_counter() - t0) * 1e3
        try:
            j = json.loads(data)
        except ValueError:
            j = None
        return r.status, j, ms, len(data)


# ----------------------------------------------------------------------------------------------------------------- pure functions (the selftest runs these)
def b64(raw):
    return base64.b64encode(raw).decode()


def build_body(images, fmt, calibration, stream_id, params=None, reset=False, **extra):
    """The request the node's writer sends (design 4.1 to 4.4): six images in the node's order, calibration.cameras with the raw K and T_ref_from_camera, scale_intrinsics false, frame_id base_link, a
    stream with an id and reset false (never T_world_from_ego), the node's params. `images` = {camera: bytes}."""
    body = {"images": [{"camera": cam, "data": b64(images[cam]), "format": fmt} for cam in NODE_CAMS], "calibration": calibration, "stream": {"id": stream_id, "reset": bool(reset)},
            "params": dict(NODE_PARAMS if params is None else params)}
    body.update(extra)
    return body


def dumps(body):
    return json.dumps(body, separators=(",", ":")).encode()


def node_twist(vx, vy, yaw):
    return math.hypot(vx, vy), 2.0 * (math.atan2(vy, vx) - yaw)


def reply_problems(rep, params=None, stream=None):
    """The strict reply contract of the node's parser (design T12): every violation as a text; an empty list = the reply is acceptable."""
    bad = []
    if not isinstance(rep, dict):
        return ["the reply is not a JSON object"]
    if rep.get("model") != MODEL:
        bad.append("model %r" % rep.get("model"))
    if rep.get("frame_id") != "base_link":
        bad.append("frame_id %r" % rep.get("frame_id"))
    dets = rep.get("detections")
    if not isinstance(dets, list):
        return bad + ["detections is not a list"]
    if rep.get("num_detections") != len(dets):
        bad.append("num_detections %r != %d rows" % (rep.get("num_detections"), len(dets)))
    if len(dets) > 500:
        bad.append("%d detections (> 500)" % len(dets))
    meta = rep.get("meta") or {}
    if meta.get("class_names") != CLASS_NAMES:
        bad.append("meta.class_names differs from the node's ten")
    if meta.get("autoware_labels") != AUTOWARE_LABELS:
        bad.append("meta.autoware_labels differs from the node's mapping")
    thr = (params or NODE_PARAMS)["score_threshold"]
    last = 2.0
    for i, d in enumerate(dets):
        miss = [k for k in ROW_KEYS if k not in d]
        if miss:
            bad.append("row %d lacks %s" % (i, miss))
            continue
        nums = list(d["center"]) + list(d["size"]) + list(d["velocity"]) + [d["score"], d["yaw"], d["twist"]["linear_x"], d["twist"]["angular_z"]]
        if len(d["center"]) != 3 or len(d["size"]) != 3 or len(d["velocity"]) != 2:
            bad.append("row %d: center / size / velocity lengths" % i)
        elif not all(isinstance(x, (int, float)) and math.isfinite(x) for x in nums):
            bad.append("row %d: non-finite or non-numeric value" % i)
        else:
            if not 0 <= d["label_id"] < len(CLASS_NAMES) or d["label"] != CLASS_NAMES[d["label_id"]]:
                bad.append("row %d: label %r / label_id %r" % (i, d["label"], d["label_id"]))
            elif d["autoware_label"] != AUTOWARE_LABELS[d["label_id"]]:
                bad.append("row %d: autoware_label %r for %s" % (i, d["autoware_label"], d["label"]))
            if min(d["size"]) <= 0:
                bad.append("row %d: size %s" % (i, d["size"]))
            if not 0.0 <= d["score"] <= 1.0 or d["score"] > last + 1e-9:
                bad.append("row %d: score %r (outside [0, 1] or not sorted descending)" % (i, d["score"]))
            if d["score"] < thr - 5e-5:
                bad.append("row %d: score %r below the requested score_threshold %r" % (i, d["score"], thr))
            lin, ang = node_twist(d["velocity"][0], d["velocity"][1], d["yaw"])
            if abs(lin - d["twist"]["linear_x"]) > 2e-3:
                bad.append("row %d: twist.linear_x %s != |velocity| %s" % (i, d["twist"]["linear_x"], d["velocity"]))
            elif lin >= TWIST_MIN_SPEED and abs(cd_wrap(ang - d["twist"]["angular_z"])) > 2.0 * (2 * VEL_ROUND / lin) + 5e-3:
                # the reply rounds velocity to 1 mm/s: the DIRECTION of a slow object is arbitrary in it, so angular.z (2 (atan2(vy, vx) - yaw), the node's odd formula) is checked only above TWIST_MIN_SPEED,
                # with the tolerance the rounding allows (found by the rehearsal: a 0.000, -0.000 velocity next to an angular.z of 5.55)
                bad.append("row %d: twist %s does not follow the node's formula from velocity %s and yaw %s" % (i, d["twist"], d["velocity"], d["yaw"]))
            last = d["score"]
    st = meta.get("stream")
    if not isinstance(st, dict) or not {"id", "frame", "flag"} <= set(st):
        bad.append("meta.stream lacks id / frame / flag: %r" % (st,))
    elif stream is not None and st["id"] != stream:
        bad.append("meta.stream.id %r != the request's %r" % (st["id"], stream))
    return bad


def cd_wrap(a):
    return a if abs(a) < 20 else a - 2 * math.pi * round(a / (2 * math.pi))


def greedy(a, b, dist):
    """The card's greedy matching (host/agreement.py): every box of a in descending score order takes the nearest unused same-label box of b within dist -> [(i, j)]."""
    used, out = set(), []
    for i in sorted(range(len(a)), key=lambda k: -a[k]["score"]):
        best, bd = None, dist + 1e-12
        for j, o in enumerate(b):
            if j in used or o["label_id"] != a[i]["label_id"]:
                continue
            dd = math.hypot(o["center"][0] - a[i]["center"][0], o["center"][1] - a[i]["center"][1])
            if dd <= bd:
                best, bd = j, dd
        if best is not None:
            used.add(best)
            out.append((i, best))
    return out


def agreement(ref, dev, thr=0.2, dist=0.5):
    """The model card's agreement (host/agreement.py): a reference box >= thr is recalled by a same-label box of dev (any score) within dist, a dev box >= thr is precise when a same-label reference
    box is within dist; the largest score difference of a recalled pair; the strict recall (both cut at thr)."""
    rp, dp = [r for r in ref if r["score"] >= thr], [d for d in dev if d["score"] >= thr]
    rec, pre = greedy(rp, dev, dist), greedy(dp, ref, dist)
    errs = [abs(rp[i]["score"] - dev[j]["score"]) for i, j in rec]
    return {"ref": len(rp), "dev": len(dp), "recall": len(rec) / len(rp) if rp else 1.0, "precision": len(pre) / len(dp) if dp else 1.0, "score_err_max": max(errs, default=0.0),
            "score_err_p95": pct(errs, .95) if errs else 0.0, "strict_recall": len(greedy(rp, dp, dist)) / len(rp) if rp else 1.0,
            "center_err_max": max([math.hypot(rp[i]["center"][0] - dev[j]["center"][0], rp[i]["center"][1] - dev[j]["center"][1]) for i, j in rec], default=0.0)}


def same_detections(a, b):
    """Exactly the same rows (label, score, centre, size, yaw, velocity): the timing and the stream meta differ between two requests and are not compared."""
    return a.get("detections") == b.get("detections")


def zero_unread_rows(arr):
    """The rows 0 .. 315 of a 900x1600 frame (the network reads from row 318: bevdet-design.md 4.1.1)."""
    out = np.array(arr, copy=True)
    out[:316] = 0
    return out


def npy_bytes(a):
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    return b.getvalue()


def png_bytes(a, level=1):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG", compress_level=level)
    return b.getvalue()


def jpeg_bytes_black(w=1600, h=900, q=95):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(b, "JPEG", quality=q)
    return b.getvalue()


# ----------------------------------------------------------------------------------------------------------------- inputs
class Frames:
    """An export of ref_bevdet_cpu.py --export-frames: frames.json + files."""

    def __init__(self, d):
        self.dir = d
        self.meta = json.load(open(os.path.join(d, "frames.json")))
        self.calibration = json.load(open(os.path.join(d, "calibration.json")))
        self.frames = self.meta["frames"]

    def __len__(self):
        return len(self.frames)

    def raw(self, i):
        return {cam: open(os.path.join(self.dir, self.frames[i]["images"][cam]["file"]), "rb").read() for cam in NODE_CAMS}

    def rgb(self, i):
        return {cam: np.load(os.path.join(self.dir, self.frames[i]["images"][cam]["file"])) for cam in NODE_CAMS}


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
    cal = npy.calibration
    n = min(len(npy), len(jpg))
    sid = lambda tag: "%s-%s" % (RUN_ID, tag)

    def post(body, path="/predict", timeout=120):
        raw = body if isinstance(body, bytes) else dumps(body)
        return cl.call("POST", path, raw, timeout=timeout)

    # ---- health first (the server may still be warming) ---------------------------------------------------------------------------------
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

    # ---- C0 the node's warm-up request, timed ---------------------------------------------------------------------------------------------------------
    black = jpeg_bytes_black()
    warm = build_body({c: black for c in NODE_CAMS}, "jpeg", cal, sid("warmup"))
    st, rw, ms_w, nb = post(warm, timeout=30)
    out["warmup_request"] = {"status": st, "ms": round(ms_w, 1), "bytes": len(dumps(warm)), "timing_ms": (rw or {}).get("timing_ms")}
    rep.check("PASS" if st == 200 and ms_w < 10000 else "FAIL", "C0 the node's warm-up request (black frames, JPEG, the bag's calibration, its own stream, deadline 10 s): %.0f ms" % ms_w,
              "HTTP %s, %d body bytes, timing_ms %s" % (st, len(dumps(warm)), json.dumps((rw or {}).get("timing_ms"))[:200]))
    if a.first:
        out["first_request"] = out["warmup_request"]
        rep.check("INFO", "C0 this was the first request after the start (the cost the node pays once, inside its own 10 s deadline, against the 0.5 s of the card)", "%.0f ms" % ms_w)
    b_first = build_body(jpg.raw(0), "jpeg", cal, sid("first"))
    st, rf, ms_f, _n = post(b_first)
    out["first_real_request_ms"] = round(ms_f, 1)
    rep.check("PASS" if st == 200 else "FAIL", "C0 the first real frame after the warm-up (same calibration, other stream): %.0f ms" % ms_f, "warm-up %.0f ms; the calibration tables are cached by K and T, not by stream" % ms_w)
    first_real_ok = st == 200

    # ---- C2 /info ------------------------------------------------------------------------------------------------------------------------------------------------
    st, info, _ms, _n = cl.call("GET", "/info")
    out["info"] = {k: info.get(k) for k in ("model", "variant", "status", "weights", "device", "input", "output", "runtime_params", "streams", "knobs", "warmup_ms", "boot_ms")} if info else None
    rep.check("PASS" if st == 200 and info and info.get("model") == MODEL and info.get("variant") == "default" else "FAIL", "C2 GET /info: model %s, variant default" % MODEL, str(st))
    w = (info or {}).get("weights") or {}
    rep.check("PASS" if w.get("revision") == EXPECTED_REVISION and w.get("repo") == EXPECTED_REPO else soft_dev, "C2 the pinned weights %s@%s" % (EXPECTED_REPO, EXPECTED_REVISION[:8]), json.dumps(w)[:200])
    inp = (info or {}).get("input") or {}
    rep.check("PASS" if list(inp.get("camera_order") or []) == list(NODE_CAMS) else "FAIL", "C2 camera_order = the node's data_params.cams", json.dumps(inp.get("camera_order")))
    lab = ((info or {}).get("output") or {})
    rep.check("PASS" if lab.get("labels") == CLASS_NAMES and lab.get("autoware_labels") == AUTOWARE_LABELS else "FAIL", "C2 output.labels and output.autoware_labels = the node's ten classes and its Autoware mapping",
              json.dumps(lab.get("labels"))[:120])
    rp = (info or {}).get("runtime_params") or {}
    defaults_ok = all(rp.get(k) == v for k, v in NODE_PARAMS.items())
    rep.check("PASS" if defaults_ok else "FAIL", "C2 the runtime parameter defaults equal the values the node sends (bevdet.param.yaml, bevdet_r50_4dlongterm_depth.yaml)", json.dumps(rp)[:240])
    mx = ((info or {}).get("streams") or {}).get("max_streams")
    rep.check("PASS" if mx == 4 else soft_dev, "C2 /info streams.max_streams = 4 (the LRU table of the ring banks)", "%s" % mx)
    big = 6 * 900 * 1600 * 3 * 4 // 3 + 6000
    rep.check("PASS" if (inp.get("max_body_bytes") or 0) >= big else "FAIL", "C2 max_body_bytes holds the lossless request (%.1f MB as base64 .npy)" % (big / 1e6), str(inp.get("max_body_bytes")))
    s3, _j, _m, _n = cl.call("GET", "/v1/models")
    rep.check("PASS" if s3 == 200 else "WARN", "C2 GET /v1/models answers (the OpenAI-shaped stub)", str(s3))

    # ---- C3 the shipped sample against the stored reference -----------------------------------------------------------------------------------------------
    body3 = {"images": [{"camera": c, "data": b64(sample_imgs[c]), "format": "png"} for c in NODE_CAMS], "calibration": {"preset": "synthetic_6cam"}, "stream": {"id": sid("sample"), "reset": False},
             "params": {"score_threshold": 0.1}}
    st, r3, ms3, n3 = post(body3)
    rep.check("PASS" if st == 200 else "FAIL", "C3 POST /predict of the shipped synthetic sample (PNG, preset calibration, fresh stream, score_threshold 0.1): 200", "%.0f ms, %d reply bytes" % (ms3, n3))
    if st == 200:
        out["sample_timing_ms"] = r3.get("timing_ms")
        ag = agreement(sample_ref["detections"], r3["detections"])
        gates = ag["recall"] >= CARD_GATES["min_recall"] and ag["precision"] >= CARD_GATES["min_precision"] and ag["score_err_max"] <= CARD_GATES["max_score_err"]
        out["sample_vs_reference"] = ag
        rep.check("PASS" if gates else soft_num, "C3 against the stored fp32 reference (the card's gates: recall, precision >= 0.95 within 0.5 m, max score error <= 0.05)",
                  "recall %.3f precision %.3f score err max %.4f centre err max %.4f m strict recall %.3f (%d reference, %d served boxes >= 0.2)" % (
                      ag["recall"], ag["precision"], ag["score_err_max"], ag["center_err_max"], ag["strict_recall"], ag["ref"], ag["dev"]))
        cnt = {}
        for d in r3["detections"]:
            if d["score"] >= 0.2:
                cnt[d["label"]] = cnt.get(d["label"], 0) + 1
        rep.check("PASS" if all(cnt.get(k, 0) >= v for k, v in SAMPLE_EXPECT.items()) else soft_num, "C3 at least the sample's eight objects at the node's 0.2 threshold (%s)" % ",".join("%s:%d" % kv for kv in SAMPLE_EXPECT.items()), json.dumps(cnt))
        pb = reply_problems(r3, {"score_threshold": 0.1}, sid("sample"))
        rep.check("PASS" if not pb else "FAIL", "C3 the sample reply meets the reply contract (strict parser rules)", "; ".join(pb[:3]))

    # ---- C4 the node's own request on a PandaSet frame ---------------------------------------------------------------------------------------------------------
    f0 = npy.raw(0)
    s4 = sid("c4")
    st, r4, ms4, n4 = post(build_body(f0, "npy", cal, s4))
    rep.check("PASS" if st == 200 else "FAIL", "C4 the node's request (six .npy RGB frames of the bag, scale_intrinsics false, a fresh stream, the node's params): 200", "%.0f ms, %d request bytes, %d reply bytes" % (ms4, len(dumps(build_body(f0, 'npy', cal, s4))), n4))
    if st == 200:
        pb = reply_problems(r4, None, s4)
        rep.check("PASS" if not pb else "FAIL", "C4 the reply meets the strict reply contract of the node's parser (model, frame_id, counts, labels, finite, sorted, twist formula, stream meta)", "; ".join(pb[:4]) or "%d detections" % r4["num_detections"])
        stm = r4["meta"]["stream"]
        rep.check("PASS" if stm["frame"] == 0 and stm["flag"] == 1 else "FAIL", "C4 a fresh stream: frame 0, flag 1 (the first frame fuses an empty history, as the deployed node)", json.dumps(stm))
        rep.check("INFO", "C4 objects on this PandaSet frame at the node's thresholds", "%d >= 0.2; timing_ms %s" % (r4["num_detections"], json.dumps(r4["timing_ms"])[:220]))
        out["c4_timing_ms"] = r4["timing_ms"]

    # ---- C5 streams ----------------------------------------------------------------------------------------------------------------------------------------------------
    sa, sb = sid("sa"), sid("sb")
    fr = []
    for k in range(3):
        st, r, _ms, _n = post(build_body(f0, "npy", cal, sa))
        fr.append(r["meta"]["stream"] if st == 200 else None)
    rep.check("PASS" if all(fr) and [x["frame"] for x in fr] == [0, 1, 2] and all(x["flag"] == 1 for x in fr) else "FAIL", "C5 one id over three requests: frame 0, 1, 2, flag 1", json.dumps(fr))
    st, r0, _ms, _n = post(build_body(f0, "npy", cal, sb))
    rep.check("PASS" if st == 200 and r0["meta"]["stream"]["frame"] == 0 else "FAIL", "C5 a second id is independent (frame 0 while the first is at 3)", json.dumps(r0["meta"]["stream"]) if st == 200 else str(st))
    st, rr, _ms, _n = post(build_body(f0, "npy", cal, sa, reset=True))
    rep.check("PASS" if st == 200 and rr["meta"]["stream"]["flag"] == 0 else "FAIL", "C5 reset:true gives flag 0 (every history slot replaced by the current frame)", json.dumps(rr["meta"]["stream"]) if st == 200 else str(st))
    # the history changes the reply: frame 0 (zero history) against frame 1 on the SAME pixels of a fresh id
    sc = sid("hist")
    st0, h0, _m, _n = post(build_body(f0, "npy", cal, sc))
    st1, h1, _m, _n = post(build_body(f0, "npy", cal, sc))
    if st0 == 200 and st1 == 200:
        differs = not same_detections(h0, h1)
        out["history_effect"] = {"frame0_detections": h0["num_detections"], "frame1_detections": h1["num_detections"], "identical": not differs}
        rep.check("PASS" if differs else soft_num, "C5 the 8-slot history acts: frame 1 of a stream differs from frame 0 on identical pixels", "%d vs %d detections" % (h0["num_detections"], h1["num_detections"]))

    # ---- C6 the 400 contract -----------------------------------------------------------------------------------------------------------------------------------------------
    base = build_body(f0, "npy", cal, sid("neg"))

    def neg(name, body, want, key="detail"):
        s, j, _m, _n = post(body)
        d = (j or {}).get(key)
        okk = s == want and (want != 400 or isinstance(d, str)) and (want != 422 or isinstance(d, list))
        rep.check("PASS" if okk else "FAIL", "C%s %s -> HTTP %d%s" % ("6" if want == 400 else "7", name, want, " with a text detail" if want == 400 else " with a list detail"), "got %s: %s" % (s, json.dumps(d)[:140]))
    p = lambda **kw: dict(base, params=dict(NODE_PARAMS, **kw))
    neg("an unknown parameter", p(bogus=1), 400)
    neg("score_threshold 1.5", p(score_threshold=1.5), 400)
    neg("nms_rescale_factor with 9 numbers", p(nms_rescale_factor=[1.0] * 9), 400)
    neg("max_detections 501", p(max_detections=501), 400)
    neg("five cameras", dict(base, images=base["images"][:5]), 400)
    neg("a duplicated camera", dict(base, images=base["images"][:5] + [base["images"][0]]), 400)
    neg("an unknown camera name", dict(base, images=base["images"][:5] + [dict(base["images"][5], camera="CAM_UP")]), 400)
    neg("no calibration", {k: v for k, v in base.items() if k != "calibration"}, 400)
    neg("bad base64", dict(base, images=[dict(base["images"][0], data="@@@")] + base["images"][1:]), 400)
    neg("an undecodable image (format jpeg, npy bytes)", dict(base, images=[dict(base["images"][0], format="jpeg")] + base["images"][1:]), 400)
    neg("a point cloud", dict(base, points={"format": "list", "values": [[0, 0, 0, 0]], "fields": ["x", "y", "z", "i"]}), 400)
    huge = json.loads(json.dumps(cal))
    for c in huge["cameras"].values():
        c["intrinsics"] = [[1e6, 0, 800], [0, 1e6, 450], [0, 0, 1]]
    s, j, _m, _n = post(dict(base, calibration=huge))
    out["capacity_probe"] = {"status": s, "detail": (j or {}).get("detail") if isinstance(j, dict) else None}
    rep.check(("PASS" if s == 400 else "FAIL") if kind == "chip" else "INFO", "C6 a calibration beyond the BEVPool capacity (M 370000 / N 14000; fx = fy = 1e6 makes every ray the optical axis) -> HTTP 400 with its text (TensorRT would refuse it too)",
              "got %s: %s%s" % (s, json.dumps(out["capacity_probe"]["detail"])[:160], "" if kind == "chip" else " (only the real model checks the capacity: tt_bevdet.api calls check_capacity, the reference and the stub do not; the offline tables of this calibration have M 449152 > 370000)"))

    # ---- C7 the 422 contract -------------------------------------------------------------------------------------------------------------------------------------------------
    neg("an unknown top-level field", dict(base, bogus=1), 422)
    neg("an unknown image field", dict(base, images=[dict(base["images"][0], bogus=1)] + base["images"][1:]), 422)
    neg("an unknown stream field", dict(base, stream={"id": "x", "bogus": 1}), 422)
    neg("images of the wrong type", dict(base, images="x"), 422)
    neg("an output_format that is not json or npz", dict(base, output_format="xml"), 422)
    neg("an image format that is not auto, png, jpeg or npy", dict(base, images=[dict(base["images"][0], format="bmp")] + base["images"][1:]), 422)
    s, j, _m, _n = cl.call("POST", "/predict", b"{not json")
    rep.check("PASS" if s == 422 and isinstance((j or {}).get("detail"), list) else "FAIL", "C7 a malformed JSON body -> HTTP 422 with a list detail", "got %s" % s)
    s1, _j, _m, _n = cl.call("GET", "/predict")
    s2, _j, _m, _n = cl.call("GET", "/nope")
    rep.check("PASS" if (s1, s2) == (405, 404) else "FAIL", "C7 GET /predict -> 405, GET /nope -> 404", "got %s, %s" % (s1, s2))

    # ---- C8 transports -------------------------------------------------------------------------------------------------------------------------------------------------------
    rgb = npy.rgb(min(7, n - 1))
    tr = {}
    for name, fmt, enc in (("npy", "npy", npy_bytes), ("png1", "png", png_bytes), ("npy_blank", "npy", lambda a_: npy_bytes(zero_unread_rows(a_)))):
        imgs = {c: enc(rgb[c]) for c in NODE_CAMS}
        t0 = time.perf_counter()
        body = dumps(build_body(imgs, fmt, cal, sid("c8" + name), params=ACCURACY_PARAMS))
        enc_ms = (time.perf_counter() - t0) * 1e3
        st, r, ms, nr = post(body)
        tr[name] = (st, r, ms, len(body), enc_ms)
    jb = {c: jpg.raw(min(7, n - 1))[c] for c in NODE_CAMS}
    body = dumps(build_body(jb, "jpeg", cal, sid("c8jpeg"), params=ACCURACY_PARAMS))
    st, r, ms, _n = post(body)
    tr["jpeg95"] = (st, r, ms, len(body), 0.0)
    out["transports"] = {k: {"status": v[0], "client_ms": round(v[2], 1), "request_bytes": v[3], "server_total_ms": ((v[1] or {}).get("timing_ms") or {}).get("total"),
                             "server_decode_ms": ((v[1] or {}).get("timing_ms") or {}).get("decode")} for k, v in tr.items()}
    rep.check("PASS" if all(v[0] == 200 for v in tr.values()) else "FAIL", "C8 .npy, PNG level 1, .npy with the unread rows zeroed and JPEG q95 of one PandaSet frame: all 200",
              ", ".join("%s %.0f ms %.1f MB" % (k, v[2], v[3] / 1e6) for k, v in tr.items()))
    if all(v[0] == 200 for v in tr.values()):
        rep.check("PASS" if same_detections(tr["npy"][1], tr["png1"][1]) else "FAIL", "C8 PNG (lossless) and .npy give the identical reply", "%d detections" % tr["npy"][1]["num_detections"])
        rep.check("PASS" if same_detections(tr["npy"][1], tr["npy_blank"][1]) else soft_num, "C8 the unread top rows zeroed give the identical reply (the tail-fix option of the design is exact for this server's preprocessing)", "%d detections" % tr["npy"][1]["num_detections"])
        ag = agreement(tr["npy"][1]["detections"], tr["jpeg95"][1]["detections"])
        out["jpeg_vs_npy_on_this_server"] = dict(ag, jpeg_bytes=tr["jpeg95"][3], npy_bytes=tr["npy"][3], jpeg_ms=round(tr["jpeg95"][2], 1), npy_ms=round(tr["npy"][2], 1))
        rep.check("INFO", "C8 the JPEG effect ON THIS SERVER (reported, one frame): JPEG q95 reply against the .npy reply, the card's rule at 0.5 m",
                  "recall %.3f precision %.3f score err p95 %.4f max %.4f centre err max %.3f m; %d vs %d boxes >= 0.2; %.1f MB vs %.1f MB, %.0f ms vs %.0f ms" % (
                      ag["recall"], ag["precision"], ag["score_err_p95"], ag["score_err_max"], ag["center_err_max"], ag["ref"], ag["dev"], tr["jpeg95"][3] / 1e6, tr["npy"][3] / 1e6, tr["jpeg95"][2], tr["npy"][2]))

    # ---- C9 calibration.scale_intrinsics -------------------------------------------------------------------------------------------------------------------------------
    cal_t = json.loads(json.dumps(cal))
    cal_t["scale_intrinsics"] = True
    s_t, r_t, _m, _n = post(build_body(npy.raw(min(7, n - 1)), "npy", cal_t, sid("c9t"), params=ACCURACY_PARAMS))
    s_f, r_f = tr["npy"][0], tr["npy"][1]
    rep.check("PASS" if s_t == 200 and s_f == 200 and same_detections(r_t, r_f) else "FAIL", "C9 scale_intrinsics true and false are both accepted and identical at 1600x900 (the scale factor is 1)", "HTTP %s / %s" % (s_t, s_f))
    half = {c: np.ascontiguousarray(rgb[c][::2, ::2]) for c in NODE_CAMS}
    cal_h = json.loads(json.dumps(cal))
    for c in cal_h["cameras"].values():
        k = c["intrinsics"]
        c["intrinsics"] = [[k[0][0] * 0.5, 0.0, (k[0][2] + 0.5) * 0.5 - 0.5], [0.0, k[1][1] * 0.5, (k[1][2] + 0.5) * 0.5 - 0.5], [0.0, 0.0, 1.0]]
    res = {}
    for flag in (True, False):
        cal_h["scale_intrinsics"] = flag
        res[flag] = post(build_body({c: npy_bytes(half[c]) for c in NODE_CAMS}, "npy", cal_h, sid("c9h%d" % flag), params=ACCURACY_PARAMS))
    if res[True][0] == 200 and res[False][0] == 200 and tr["npy"][0] == 200:
        ref = tr["npy"][1]["detections"]
        ag_t, ag_f = agreement(ref, res[True][1]["detections"]), agreement(ref, res[False][1]["detections"])
        out["scale_flag_half_resolution"] = {"true_vs_full": ag_t, "false_vs_full": ag_f}
        rep.check("PASS" if ag_t["recall"] > ag_f["recall"] or ag_t["center_err_max"] < ag_f["center_err_max"] else soft_num,
                  "C9 at half resolution with K halved: scale_intrinsics true recovers the full-resolution geometry, false (the node's quirk, a raw K for a resized image) does not",
                  "true: recall %.3f precision %.3f; false: recall %.3f precision %.3f (against the full-resolution reply, the card's rule)" % (ag_t["recall"], ag_t["precision"], ag_f["recall"], ag_f["precision"]))
    else:
        rep.check("FAIL", "C9 half-resolution requests answered 200", "%s / %s" % (res[True][0], res[False][0]))

    # ---- C10 idle round trips, the deadline rule, a calibration the server has not seen ----------------------------------------------------------------------------
    rtt, srv, dec, mdl = [], [], [], []
    for pas in ("A", "B"):
        stream = sid("idle" + pas)
        for i in range(n):
            st, r, ms, _n = post(build_body(jpg.raw(i), "jpeg", cal, stream))
            if st != 200:
                rep.check("FAIL", "C10 idle request answered 200", str(st))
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
        idle["request_bytes_mean"] = int(statistics.mean(len(dumps(build_body(jpg.raw(i), "jpeg", cal, "x"))) for i in range(min(n, 3))))
        out["idle_roundtrip"] = idle
        rep.check("PASS" if idle["n"] >= a.n_idle else "FAIL", "C10 idle round trips (%d JPEG q95 requests over the bag frames in order on two streams, one connection)" % idle["n"],
                  "round trip p50 %.1f p95 %.1f p99 %.1f max %.1f ms; server total p50 %s decode p50 %s model_call p50 %s ms" % (
                      idle["p50_ms"], idle["p95_ms"], idle["p99_ms"], idle["max_ms"], idle["server_total_ms"].get("p50_ms"), idle["server_decode_ms"].get("p50_ms"), idle["server_model_call_ms"].get("p50_ms")))
        verdict = idle["p99_ms"] <= DEADLINE_IDLE_P99_MS
        if first_real_ok:
            lim = max(1.5 * idle["p50_ms"], idle["p50_ms"] + 100.0)
            rep.check("PASS" if out["first_real_request_ms"] <= lim else "WARN", "C0 the warm-up absorbed the new-calibration cost: the first real frame (%.0f ms) is within 1.5 x the idle median (%.0f ms) or 100 ms of it" % (out["first_real_request_ms"], idle["p50_ms"]),
                      "the warm-up itself took %.0f ms (card: 0.18 to 1.6 s for a new calibration, 0.5 s after the boot)" % out["warmup_request"]["ms"])
        rep.check(("PASS" if verdict else "WARN") if kind == "chip" else "INFO", "C10 the deadline rule input (design 5.3 a): idle p99 <= %.0f ms keeps tt.request_timeout_ms at 300 (otherwise raise it toward 455 and say so; the loaded legs are the harness's)" % DEADLINE_IDLE_P99_MS,
                  "p99 %.1f ms" % idle["p99_ms"])
    if a.calib2:
        cal2 = json.load(open(a.calib2))
        st, rn, ms_n, _n = post(build_body(jpg.raw(0), "jpeg", cal2, sid("newcal")))
        st2, rn2, ms_n2, _n = post(build_body(jpg.raw(1), "jpeg", cal2, sid("newcal")))
        out["new_calibration_ms"] = {"first": round(ms_n, 1), "second": round(ms_n2, 1)}
        rep.check("INFO" if st == 200 and st2 == 200 else "FAIL", "C10 the first request with a calibration the server has not seen (the second bag's extrinsics): %.0f ms, the next one %.0f ms" % (ms_n, ms_n2),
                  "card: 0.18 to 1.6 s; a node whose calibration changed mid-run would lose a frame to the 300 ms deadline")
    # ---- stream eviction last ------------------------------------------------------------------------------------------------------------------------------------------
    if a.no_evict:
        rep.check("INFO", "C5 the eviction check was skipped (--no-evict)")
    else:
        ids = [sid("ev%d" % i) for i in range(5)]
        for i in ids:
            post(build_body(f0, "npy", cal, i))
        st, r, _ms, _n = post(build_body(f0, "npy", cal, ids[0]))
        rep.check("PASS" if st == 200 and r["meta"]["stream"]["frame"] == 0 else "FAIL", "C5 five fresh ids with a table of four: the first id was evicted, its next request starts at frame 0 again", json.dumps(r["meta"]["stream"]) if st == 200 else str(st))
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
    """The pure functions: the card's agreement rule, the reply contract (a good reply and ten defects), the request writer, the unread-row zeroing."""
    fails = []

    def ck(name, cond, detail=""):
        print("%s %s %s" % ("ok  " if cond else "FAIL", name, detail))
        if not cond:
            fails.append(name)

    def det(label_id, score, x, y, vx=1.0, vy=0.5, yaw=0.3):
        lin, ang = node_twist(vx, vy, yaw)
        return {"label": CLASS_NAMES[label_id], "label_id": label_id, "score": score, "center": [x, y, 0.8], "size": [4.5, 1.9, 1.6], "yaw": yaw, "velocity": [vx, vy],
                "autoware_label": AUTOWARE_LABELS[label_id], "twist": {"linear_x": round(lin, 3), "angular_z": round(ang, 4)}}
    good = {"model": MODEL, "frame_id": "base_link", "num_detections": 2, "detections": [det(0, 0.9, 10, 0), det(8, 0.3, 5, 5)], "timing_ms": {"total": 1.0},
            "meta": {"class_names": CLASS_NAMES, "autoware_labels": AUTOWARE_LABELS, "score_threshold": 0.2, "stream": {"id": "s", "frame": 0, "flag": 1}}}
    ck("a good reply has no problem", reply_problems(good, None, "s") == [], str(reply_problems(good, None, "s")))

    def mut(f):
        r = json.loads(json.dumps(good))
        f(r)
        return reply_problems(r, None, "s")
    for name, f in (("wrong model", lambda r: r.__setitem__("model", "x")), ("wrong frame_id", lambda r: r.__setitem__("frame_id", "map")), ("num_detections", lambda r: r.__setitem__("num_detections", 3)),
                    ("label_id out of range", lambda r: r["detections"][0].__setitem__("label_id", 10)), ("label vs label_id", lambda r: r["detections"][0].__setitem__("label", "truck")),
                    ("autoware_label", lambda r: r["detections"][0].__setitem__("autoware_label", "BUS")), ("size <= 0", lambda r: r["detections"][0].__setitem__("size", [4.5, 0, 1.6])),
                    ("score above 1", lambda r: r["detections"][0].__setitem__("score", 1.2)), ("not sorted", lambda r: r["detections"].reverse()),
                    ("below the threshold", lambda r: r["detections"][1].__setitem__("score", 0.1)), ("twist", lambda r: r["detections"][0]["twist"].__setitem__("angular_z", 9.0)),
                    ("non-finite", lambda r: r["detections"][0].__setitem__("center", [float("nan"), 0, 0])), ("class_names", lambda r: r["meta"].__setitem__("class_names", CLASS_NAMES[::-1])),
                    ("stream meta", lambda r: r["meta"].__setitem__("stream", {"id": "s"})), ("stream id", lambda r: r["meta"]["stream"].__setitem__("id", "other")),
                    ("missing field", lambda r: r["detections"][0].pop("yaw")), ("detections not a list", lambda r: r.__setitem__("detections", {}))):
        ck("reply defect caught: %s" % name, len(mut(f)) > 0)
    slow = json.loads(json.dumps(good))
    slow["detections"][0].update(velocity=[-0.0, 0.0], twist={"linear_x": 0.0, "angular_z": 5.5502})
    ck("a slow object (|v| < 0.1 m/s, rounded velocity) is not held to the twist formula, a fast one is", reply_problems(slow, None, "s") == [] and len(mut(lambda r: r["detections"][0].update(velocity=[3.0, 0.0], twist={"linear_x": 3.0, "angular_z": 0.0}))) > 0)
    a_, b_ = [det(0, 0.9, 0, 0), det(0, 0.25, 10, 0), det(1, 0.15, 20, 0)], [det(0, 0.88, 0.2, 0), det(0, 0.12, 10.3, 0), det(1, 0.5, 20.0, 0)]
    ag = agreement(a_, b_)
    ck("card rule: the 0.25 reference box is recalled by a 0.12 partner, the 0.5 truck of b has no >= 0.2 reference partner within 0.5 m of class truck... but the 0.15 one does (any score)", ag["recall"] == 1.0 and ag["precision"] == 1.0 and ag["ref"] == 2 and ag["dev"] == 2, str(ag))
    ck("card rule: strict recall cuts both sides at 0.2", ag["strict_recall"] == 0.5, str(ag["strict_recall"]))
    ag2 = agreement(a_, [det(0, 0.88, 0.8, 0)])
    ck("card rule: 0.8 m away is not within 0.5 m", ag2["recall"] == 0.0 and ag2["precision"] == 0.0)
    fr = np.arange(900 * 1600 * 3, dtype=np.uint32).reshape(900, 1600, 3).astype(np.uint8)
    z = zero_unread_rows(fr)
    ck("zero_unread_rows: rows 0..315 zero, 316 on untouched", (z[:316] == 0).all() and (z[316:] == fr[316:]).all())
    body = build_body({c: b"x" for c in NODE_CAMS}, "jpeg", {"cameras": {}, "scale_intrinsics": False, "frame_id": "base_link"}, "sid")
    ck("request writer: keys images, calibration, stream, params; six cameras in the node's order; reset false; no T_world_from_ego; scale_intrinsics false",
       set(body) == {"images", "calibration", "stream", "params"} and [i["camera"] for i in body["images"]] == list(NODE_CAMS) and body["stream"] == {"id": "sid", "reset": False}
       and body["calibration"]["scale_intrinsics"] is False and "T_world_from_ego" not in body["stream"] and set(body["params"]) == set(NODE_PARAMS))
    ck("npy header", npy_bytes(fr[:2, :2])[:6] == b"\x93NUMPY")
    print("selftest: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
    return 0 if not fails else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--sample-dir")
    ap.add_argument("--frames-npy")
    ap.add_argument("--frames-jpeg")
    ap.add_argument("--calib2")
    ap.add_argument("--kind", choices=("chip", "reference", "stub"), default="chip")
    ap.add_argument("--n-idle", type=int, default=30)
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
