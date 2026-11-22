#!/usr/bin/env bash
# bevdet_node_plumbing.sh - chip-free end-to-end plumbing test of the BEVDet node with backend tt (Phase 3c; mirror of yolox_node_plumbing.sh / cp_node_plumbing.sh, self-contained:
# it does not need a replay_bevdet.sh).
#
# What it shows (every item is a check in verdict.txt):
#   1. TT RUN. The node of the patched autoware_tensorrt_bevdet (aw_ws_tt, patch 0004) started with the parameter file made by make_tt_bevdet_param.py, in a container WITHOUT a GPU
#      (run.sh --no-gpu, CUDA_VISIBLE_DEVICES empty, no /dev/nvidia*), fed by a BEVDet camera bag through ros2 bag play on wall time (the 10 s camera_info lead-in of the bag lets the node
#      initialise first: six camera_info + TF in, the warm-up request, then the images), takes a synchronised set of six cameras, posts it to a server and publishes one DetectedObjects per
#      set. The server is, by default,
#        stub    the REAL server application of the TT package (tt_bevdet.server.app: FastAPI + pydantic: the real request validation, the real image / calibration decoders, the real error
#                contract) with the package's StubModel instead of the device (bevdet_stub_server.py in a Python image with fastapi / pydantic / numpy / PIL / uvicorn, started WITHOUT --device,
#                with the package's code/ at the pinned revision mounted from --code-dir). Its boxes are synthetic: NO accuracy statement is made from this run.
#        stdlib  the Python fake of the package tests (test/fake_bevdet_server.py, standard library only); it records every request, so this mode also checks that K, the TF
#                transforms, the image sizes, the stream ids and the params on the wire are the bag's and the node's (--server stdlib)
#        URL     a running server as seen from the container network (the real one in the chip window: http://tt-model-bevdet-p150-default:20000)
#   2. GPU HIDDEN. The TT container has no GPU device; the node's /proc/<pid>/maps hold no libcuda; no CUDA error line; the node reaches "bevdet tt: ready" and publishes every set.
#   3. NEGATIVE CONTROL. The stock node with the DEFAULT backend (stock parameter file) in the same kind of container (--no-gpu) fails on CUDA ("GPUassert: CUDA driver version is
#      insufficient" in the model constructor), so the TT run did not pass for lack of a CUDA call in the container.
#   4. TENSORRT PATH UNCHANGED (needs the GPU, which is free; --no-trt-check skips it). The patched node with the stock parameter file (backend absent) and the stock node of the image
#      (an empty workspace, so /opt/autoware's node runs) each play the same bag TWICE on the GPU engine ($AUTOWARE_DATA/ml_models/tensorrt_bevdet, fp16, a persistent CUDA JIT cache).
#      The stock node has an uninitialised-memory defect (ego2global_* of camParams: docs/phase3/bevdet-baseline.md 5): about one start in three publishes no object after frame 0. The
#      harness guards instead of patching: a TensorRT run whose output is empty after frame 0, or that does not give 15 outputs, is discarded and restarted; every retry is counted and
#      recorded (retries.txt). Neither node is modified for this. The TensorRT path is not bit-deterministic (GPU sort of equal fp16 scores reorders ties; one object of one frame can
#      differ between two starts of the SAME node), and about one start in twenty is a NON-EMPTY run whose objects are all different (the same uninitialised ego pose in another state; the
#      guard cannot see it). So the check is relative: stamps and frame_id of every message must be identical in all runs; anomalous starts (object sets that agree with less than 0.9 with most
#      other runs) are listed and set aside; among the regular runs the worst frame of any patched-vs-stock pair must agree (object-set overlap |A & B| / max(|A|, |B|)) as well as the worst frame of
#      two runs of the same node, within 0.02. Besides the two plain runs of each node, two stock runs with copies of the parameter file under a short and a long path and one patched run with
#      the stock node's path are made (incidental changes of the start environment: the same binary does not give identical objects under them).
#   5. FORMAT. The TT messages have the types, frame_id, stamps rule, publisher QoS and constant fields of the TensorRT node's messages.
#
# USAGE   source scripts/env.sh; scripts/autoware/bevdet_node_plumbing.sh [options]
#   --bag DIR          input bag (default $TTAW_HOME/data/bags/pandaset_019_bevdet; mounted read-only; 16 key frames, 15 outputs expected)
#   --frames N         outputs expected (default 15)
#   --server stub|stdlib|URL   (default stub)
#   --code-dir DIR     checkout of changh95/bevdet-p150 `code/` for the stub (default $TTAW_HOME/tmp/p3c/laneB/hf_head/code; fetched from the pinned revision when missing)
#   --revision SHA     the pinned revision of the HF repo for --code-dir (default f9463c446e1544a81887156e2df784561d34e84e, the head read for the design)
#   --python-image IMG image with fastapi, pydantic, numpy, PIL, uvicorn for the stub (default tt-model/yolox-p150:a4a43cce1dfa: a TT model image run WITHOUT --device, the
#                      tt-model/bevdet-p150 image is not pulled)
#   --delay-ms N       device time the stub / stdlib fake emulates per request (default 35)
#   --timeout-ms N     tt.request_timeout_ms of the node (default 1000: the stub and the python fake decode six images on the host CPU)
#   --image-format jpeg|png|npy   tt.image_format (default jpeg)
#   --out DIR          output directory (default $TTAW_HOME/logs/phase3c/plumbing/<UTC>_<label>)
#   --label L          part of the default output directory name
#   --no-negative-control   skip check 3
#   --no-trt-check     skip check 4 (and the format comparison against a TensorRT run)
#   --verdict-only DIR recompute verdict.txt / verdict.json of an earlier run directory (no container is started)
#   --max-attempts N   TensorRT start attempts per good run for check 4 (default 8)
#   --keep             leave the server container running
# Containers: ttaw-p3c-fakeapp (server), ttaw-p3c-plumb-{tt,neg,trt-patched,trt-stock} (one run each). Chip-free; it runs next to the owner's ttaw-aw-viz (RViz). Exit codes: 0 all checks
# passed, 1 a check failed, 2 usage / environment. Result files in the output directory: verdict.txt, verdict.json, tt/, neg/, trt_patched/, trt_stock/ (objects.jsonl, node.log, env_check.txt,
# bag_calib.json, qos_bboxes.txt, ...), server_evidence.txt, retries.txt, tt.param.yaml.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
BAG="$TTAW_HOME/data/bags/pandaset_019_bevdet"; FRAMES=15; SERVER=stub; CODE_DIR="$TTAW_HOME/tmp/p3c/laneB/hf_head/code"; REVISION=f9463c446e1544a81887156e2df784561d34e84e
IMAGE_PY="tt-model/yolox-p150:a4a43cce1dfa"; DELAY=35; TIMEOUT=1000; FORMAT=""; OUT=""; LABEL=""; NEG=1; TRT=1; ATTEMPTS=8; KEEP=0
FAKE=ttaw-p3c-fakeapp
VERDICT_ONLY=""
CUDA_CACHE="$TTAW_HOME/tmp/p3c/laneB/cuda_cache"
die() { echo "bevdet_node_plumbing.sh: $*" >&2; exit 2; }
log() { echo "[bevdet_node_plumbing $(date -u +%T)] $*"; }
run_verdict() {
python3 -I - "$OUT" "$TT_RC" "$SERVER" "$NEG" "$TRT" "$FRAMES" "$DELAY" "${others:-}" <<'PY'
import json, math, os, re, struct, sys
out, tt_rc, server, neg, trt, frames, delay, others = sys.argv[1:9]
frames = int(frames)
rows = []
def check(ok, what, detail=""):
    rows.append({"ok": bool(ok), "check": what, "detail": detail})
    print(("PASS " if ok else "FAIL ") + what + ("  [%s]" % detail if detail else ""))
def read(p):
    try:
        return open(p, errors="replace").read()
    except OSError:
        return ""
def load_jsonl(p):
    try:
        return [json.loads(l) for l in open(p) if l.strip()]
    except OSError:
        return []
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]
tt_env = read(out + "/tt/env_check.txt")
tt_log = read(out + "/tt/node.log")
tt = load_jsonl(out + "/tt/objects.jsonl")
dbg = load_jsonl(out + "/tt/debug.jsonl")
calib = {}
try:
    calib = json.load(open(out + "/tt/bag_calib.json"))
except (OSError, ValueError):
    pass

# ---- 1/2 TT run
check(tt_rc == "0", "the TT container ran to the end (exit code 0)", "exit %s" % tt_rc)
check("nvidia device nodes in the container: []" in tt_env and "CUDA_VISIBLE_DEVICES: []" in tt_env, "GPU hidden: no /dev/nvidia* in the TT container, CUDA_VISIBLE_DEVICES set and empty", tt_env.replace("\n", " | ")[:200])
maps = read(out + "/tt/node_maps.txt")
m = re.search(r"mapped libcuda\.so: (\d+)", maps)
check(m is not None and m.group(1) == "0", "no CUDA driver library (libcuda.so) is mapped into the running tt node process", maps.replace("\n", " | ")[:240])
bad_lines = [l for l in tt_log.splitlines() if re.search(r"\[ERROR\]|CUDA|cuda|GPUassert|Traceback|detection failed|no reply within|Inference failed|-> Down|probation request failed|stream restart|process has died", l)]
check(tt_log and not bad_lines, "node log: no ERROR, CUDA error, failed detection, client failure, Down transition or stream restart", "; ".join(bad_lines[:3]) if bad_lines else "clean")
check("backend tt: inference on" in tt_log, "the node reports backend tt and its server URL", (re.search(r"backend tt: [^\n]*", tt_log) or [""])[0][:200])
check("bevdet tt: ready" in tt_log, "the warm-up request was answered: 'bevdet tt: ready'", (re.search(r"bevdet tt: ready[^\n]*", tt_log) or [""])[0][:160])
check("Camera Info and TF Transform Initialization completed" in tt_log and tt_log.find("Camera Info and TF Transform Initialization completed") < tt_log.find("bevdet tt: ready"), "six camera_info and TF came first, then the warm-up")
check(len(tt) == frames, "the node published one DetectedObjects per synchronised set: %d" % frames, "%d published" % len(tt))
stamps = [tuple(r["stamp"]) for r in tt]
check(len(set(stamps)) == len(stamps) and stamps == sorted(stamps), "stamps strictly increasing, no duplicates", "first %s last %s" % (stamps[:1], stamps[-1:]))
steps = [(b[0] - a[0]) * 1000 + (b[1] - a[1]) / 1e6 for a, b in zip(stamps, stamps[1:])]
check(bool(steps) and all(490 <= s <= 510 for s in steps), "front-camera stamps of the bag's 2 Hz key frames (the output stamp is the front image's)", "steps %.1f .. %.1f ms" % (min(steps), max(steps)) if steps else "")
check(all(r["frame_id"] == "base_link" for r in tt), "frame_id base_link on every message")
objs = [o for r in tt for o in r["msg"]["objects"]]
check(len(objs) > 0 and all(r["msg"]["objects"] for r in tt), "every message carries objects (the stub's three boxes at the node's threshold)", "%d objects" % len(objs))
const_fail = []
for o in objs:
    k = o["kinematics"]
    if not (len(o["classification"]) == 1 and o["classification"][0]["probability"] == 1.0 and o["shape"]["type"] == 0 and k["has_twist"] is True
            and k["orientation_availability"] == 0 and k["has_position_covariance"] is False and k["has_twist_covariance"] is False and o["shape"]["footprint"]["points"] == []):
        const_fail.append(o)
check(not const_fail, "constant fields of the node's objects (one classification entry of probability 1.0, BOUNDING_BOX, has_twist, orientation_availability 0, covariances absent, footprint empty)", "%d of %d objects differ" % (len(const_fail), len(objs)))
tw_bad = 0
for o in objs:
    t = o["kinematics"]["twist_with_covariance"]["twist"]
    if t["linear"]["y"] != 0 or t["linear"]["z"] != 0 or t["angular"]["x"] != 0 or t["angular"]["y"] != 0:
        tw_bad += 1
check(tw_bad == 0, "twist components other than linear.x and angular.z are zero (the node's formula)", "%d objects differ" % tw_bad)
d_ok = {n: [d["data"] for d in dbg if d["name"] == n] for n in ("roundtrip_ms", "server_total_ms", "request_bytes", "encode_ms")}
check(all(len(v) >= frames - 1 for v in d_ok.values()) and all(x > 0 for x in d_ok["request_bytes"]), "the four debug/tt/* topics carry one value per frame", {k: len(v) for k, v in d_ok.items()})
rt = d_ok["roundtrip_ms"]
check(bool(rt) and max(rt) < int(os.environ.get("TT_TIMEOUT_CHECK", "10000")), "every round trip is inside the deadline", "round trip median %.0f ms, max %.0f ms; request %.1f MB" % (sorted(rt)[len(rt) // 2], max(rt), sum(d_ok["request_bytes"]) / max(1, len(d_ok["request_bytes"])) / 1e6) if rt else "")
rec_t = [r["recv_wall"] for r in tt]
per = [(b - a) * 1000 for a, b in zip(rec_t, rec_t[1:])]
check(bool(per) and all(per) and sorted(per)[int(0.99 * (len(per) - 1))] <= 600.0, "output period p99 <= 600 ms at 2 Hz (an observation of this rehearsal, the draft criterion a1 of the design; the stub is not the chip)", "period median %.0f ms, max %.0f ms" % (sorted(per)[len(per) // 2], max(per)) if per else "")
# server evidence
ev = read(out + "/server_evidence.txt")
if server == "stub":
    m1 = re.search(r"POST /predict 200 lines in the server log: (\d+)", ev)
    m2 = re.search(r"4xx or 5xx lines: (\d+)", ev)
    check(m1 and int(m1.group(1)) == frames + 1 and m2 and int(m2.group(1)) == 0, "the REAL server app answered the warm-up and one request per set (%d) with 200, no 4xx / 5xx" % (frames + 1), ev.replace("\n", " | ")[:260])
    ids = re.search(r"info streams: (.*)", ev)
    check(ids is not None and ids.group(1).count("-warmup") == 1 and ids.group(1).count("tensorrt_bevdet-") == 2, "/info of the real app lists exactly two stream ids: the node's and its -warmup twin", ids.group(1)[:200] if ids else "")
elif server == "stdlib":
    try:
        st = json.load(open(out + "/server_stats.json"))
    except (OSError, ValueError):
        st = {"requests": [], "predict_count": -1, "streams": {}}
    reqs = st["requests"]
    check(st["predict_count"] == frames + 1 and len(reqs) == frames + 1, "the fake received the warm-up and one request per set (%d)" % (frames + 1), "predict_count %s" % st["predict_count"])
    if reqs:
        ids = [r["stream"]["id"] for r in reqs]
        check(ids[0].endswith("-warmup") and len(set(ids[1:])) == 1 and ids[1] + "-warmup" == ids[0], "the warm-up went to <id>-warmup, every set to ONE stream id", "%s / %s" % (ids[0], ids[1]))
        check(all(r["stream"].get("reset") is False and "T_world_from_ego" not in r["stream"] for r in reqs), "no reset and no ego pose in any request")
        check(all(r["scale_intrinsics"] is False for r in reqs), "scale_intrinsics false in every request")
        check(all(i["width"] == 1600 and i["height"] == 900 and i["kind"] == (os.environ.get("TT_FORMAT_CHECK") or "jpeg") for r in reqs for i in r["images"]), "every image of every request is 1600x900 and in the configured format")
        check(all(r["calibration"] == reqs[0]["calibration"] for r in reqs), "the calibration object is identical in every request (the server's cache key is stable)")
        cams = reqs[0]["calibration"]["cameras"]
        ok_k = ok_t = True
        detail = []
        for slot, c in calib.items():
            sent = cams.get(slot)
            if sent is None or "translation" not in c:
                ok_k = False
                detail.append("slot " + slot + " missing")
                continue
            kk = [f32(v) for row in sent["intrinsics"] for v in row]
            if kk != [f32(v) for v in c["k"]]:
                ok_k = False
                detail.append("K " + slot)
            tr = sent["T_ref_from_camera"]
            if max(abs(a - b) for a, b in zip(tr["translation"] + tr["rotation_wxyz"], c["translation"] + c["rotation_wxyz"])) > 2e-6:
                ok_t = False
                detail.append("TF " + slot)
        check(len(calib) == 6 and ok_k, "K on the wire is CameraInfo.k of the bag, bit for bit as float32, for all six cameras", "; ".join(detail) or "6 of 6")
        check(len(calib) == 6 and ok_t, "T_ref_from_camera on the wire is the TF base_link <- camera of the bag (translation and rotation_wxyz, within 2e-6)", "; ".join(detail) or "6 of 6")
        sent_order = [i["camera"] for i in reqs[1]["images"]]
        check(sent_order == ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"], "the six cameras go in the node's slot order", ", ".join(sent_order))
# ---- 3 negative control
if neg == "1":
    nc = read(out + "/neg/node.log")
    check("CUDA driver version is insufficient" in nc or "no CUDA-capable device" in nc, "negative control: the stock node with the DEFAULT backend fails on CUDA in the --no-gpu container", (re.search(r"[^\n]*(GPUassert|CUDA)[^\n]*", nc) or [""])[0][:200])
    check(len(load_jsonl(out + "/neg/objects.jsonl")) == 0, "negative control: it published nothing")
# ---- 4/5 TensorRT
if trt == "1":
    R = {k: load_jsonl(out + "/trt_%s/objects.jsonl" % k) for k in ("patched_1", "patched_2", "stock_1", "stock_2", "stock_alt_short", "stock_alt_long", "patched_stockpath")}
    retr = read(out + "/retries.txt")
    n_disc = retr.count("DISCARD")
    check(all(len(v) == frames for v in R.values()), "all seven TensorRT runs (patched x2, stock x2, stock with a short and with a long parameter-file path, patched with the stock path) are good runs of %d outputs; %d discarded start(s), listed in retries.txt" % (frames, n_disc), retr.replace("\n", " | ")[:500])
    penv = read(out + "/trt_patched_1/env_check.txt")
    senv = read(out + "/trt_stock_1/env_check.txt")
    check("/ws/install/autoware_tensorrt_bevdet" in penv and "/opt/autoware/autoware_tensorrt_bevdet" in senv, "the patched run used the node of aw_ws_tt, the stock run the prebuilt node of the image", penv.split("\n")[2] + " | " + senv.split("\n")[2])
    plog = read(out + "/trt_patched_1/node.log")
    check("backend tt" not in plog and "bevdet tt" not in plog and "Successfully created bevdet!" in plog, "the patched node with the stock parameters runs the TensorRT path (no tt line, 'Successfully created bevdet!')", (re.search(r"Using precision mode[^\n]*", plog) or [""])[0][:100])
    ref = R["stock_1"]
    check(all([(m["stamp"], m["frame_id"]) for m in v] == [(m["stamp"], m["frame_id"]) for m in ref] for v in R.values()), "stamps and frame_id of the 15 messages are identical in all seven runs")
    sets = {k: [set(json.dumps(o, sort_keys=True) for o in m["msg"]["objects"]) for m in v] for k, v in R.items()}
    def agree(x, y):   # worst frame of |A & B| / max(|A|, |B|) over the object sets of the 15 frames, and the number of frames whose sets differ
        per = [len(p & q) / max(len(p), len(q), 1) for p, q in zip(sets[x], sets[y])]
        return min(per), sum(1 for v in per if v < 1.0)
    names = list(R)
    anomalous = []
    for a_ in names:
        peers = [b_ for b_ in names if b_ != a_]
        if sum(1 for b_ in peers if agree(a_, b_)[0] < 0.9) * 2 > len(peers):
            anomalous.append(a_)
    regular = [k for k in names if k not in anomalous]
    kind = lambda k: "patched" if k.startswith("patched") else "stock"
    pairs = [(a_, b_) for i, a_ in enumerate(regular) for b_ in regular[i + 1:]]
    ss = [agree(a_, b_) for a_, b_ in pairs if kind(a_) == kind(b_) == "stock"]
    pp = [agree(a_, b_) for a_, b_ in pairs if kind(a_) == kind(b_) == "patched"]
    ps = [agree(a_, b_) for a_, b_ in pairs if kind(a_) != kind(b_)]
    check(any(kind(k) == "patched" for k in regular) and sum(1 for k in regular if kind(k) == "stock") >= 2 and bool(ss) and bool(ps),
          "enough regular TensorRT runs to compare (anomalous starts excluded: %s)" % (", ".join(anomalous) if anomalous else "none"),
          "%d regular of %d runs; an anomalous start is a non-empty run whose object sets agree with less than 0.9 in some frame with most other runs (the uninitialised ego pose: the guard of the baseline only catches the empty ones)" % (len(regular), len(R)))
    if ss and ps:
        w_ss = min(v[0] for v in ss); w_pp = min([v[0] for v in pp] or [1.0]); w_ps = min(v[0] for v in ps)
        f_ss = max(v[1] for v in ss); f_pp = max([v[1] for v in pp] or [0]); f_ps = max(v[1] for v in ps)
        check(w_ps >= min(w_ss, w_pp) - 0.02, "TENSORRT PATH UNCHANGED: the worst frame of any patched-vs-stock pair agrees (object-set overlap) at least as well as the worst frame of two runs of the SAME node, within 0.02",
              "worst frame agreement: stock vs stock %.4f (%d pairs, at most %d frame(s) differ), patched vs patched %.4f (%d pairs, %d), patched vs stock %.4f (%d pairs, at most %d frame(s) differ), of %d frames" % (w_ss, len(ss), f_ss, w_pp, len(pp), f_pp, w_ps, len(ps), f_ps, frames))
    pq = re.findall(r"(Reliability|Durability|History \(Depth\)): ([^\n]*)", read(out + "/trt_patched_1/qos_bboxes.txt"))
    sq = re.findall(r"(Reliability|Durability|History \(Depth\)): ([^\n]*)", read(out + "/trt_stock_1/qos_bboxes.txt"))
    tq = re.findall(r"(Reliability|Durability|History \(Depth\)): ([^\n]*)", read(out + "/tt/qos_bboxes.txt"))
    check(bool(pq) and pq == sq, "the TensorRT node's offered QoS on /bboxes is unchanged by the patch", str(pq[:3]))
    check(bool(tq) and tq == sq, "FORMAT: the tt node offers the same QoS on /bboxes as the TensorRT node", "tt %s / trt %s" % (tq[:3], sq[:3]))
    S = R["stock_1"]
    if S and tt:
        def const_of(rs):
            s = set()
            for r in rs:
                for o in r["msg"]["objects"]:
                    k = o["kinematics"]
                    s.add((len(o["classification"]), o["classification"][0]["probability"], o["shape"]["type"], k["has_twist"], k["orientation_availability"], k["has_position_covariance"], k["has_twist_covariance"],
                           tuple(k["pose_with_covariance"]["covariance"]) == (0.0,) * 36, tuple(k["twist_with_covariance"]["covariance"]) == (0.0,) * 36, len(o["shape"]["footprint"]["points"])))
            return s
        check(const_of(tt) == const_of(S) and len(const_of(S)) == 1, "FORMAT: every constant field of the tt objects is the TensorRT node's (set of constants identical)", str(const_of(S)))
        def keys_of(o, p=""):
            ks = set()
            for k, v in o.items():
                ks.add(p + k)
                if isinstance(v, dict):
                    ks |= keys_of(v, p + k + ".")
            return ks
        check(keys_of(tt[0]["msg"]["objects"][0]) == keys_of(S[0]["msg"]["objects"][0]) and set(tt[0]["msg"]) == set(S[0]["msg"]), "FORMAT: the tt message has exactly the fields of the TensorRT message")
verdict = "ALL %d CHECKS PASSED" % len(rows) if all(r["ok"] for r in rows) else "%d OF %d CHECKS FAILED" % (sum(1 for r in rows if not r["ok"]), len(rows))
print(verdict)
open(out + "/verdict.txt", "w").write("\n".join(("PASS " if r["ok"] else "FAIL ") + r["check"] + ("  [%s]" % r["detail"] if r["detail"] else "") for r in rows) + "\n" + verdict + "\nother ttaw-aw-* containers running at start: " + (others or "none") + "\n")
json.dump({"verdict": verdict, "checks": rows, "other_stacks": others}, open(out + "/verdict.json", "w"), indent=1)
sys.exit(0 if all(r["ok"] for r in rows) else 1)
PY
}
write_run_args() { printf 'TT_RC=%q\nSERVER=%q\nNEG=%q\nTRT=%q\nFRAMES=%q\nDELAY=%q\nothers=%q\n' "$TT_RC" "$SERVER" "$NEG" "$TRT" "$FRAMES" "$DELAY" "${others:-}" >"$OUT/run_args.txt"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --bag) BAG="${2:?}"; shift 2 ;;
    --frames) FRAMES="${2:?}"; shift 2 ;;
    --server) SERVER="${2:?}"; shift 2 ;;
    --code-dir) CODE_DIR="${2:?}"; shift 2 ;;
    --revision) REVISION="${2:?}"; shift 2 ;;
    --python-image) IMAGE_PY="${2:?}"; shift 2 ;;
    --delay-ms) DELAY="${2:?}"; shift 2 ;;
    --timeout-ms) TIMEOUT="${2:?}"; shift 2 ;;
    --image-format) FORMAT="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --no-negative-control) NEG=0; shift ;;
    --no-trt-check) TRT=0; shift ;;
    --max-attempts) ATTEMPTS="${2:?}"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --verdict-only) VERDICT_ONLY="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done
VERDICT_ARGS_FILE=""
[ -z "$VERDICT_ONLY" ] || { VERDICT_ARGS_FILE="$VERDICT_ONLY/run_args.txt"; [ -f "$VERDICT_ARGS_FILE" ] || die "no $VERDICT_ARGS_FILE"; }
if [ -n "$VERDICT_ONLY" ]; then OUT="$(cd "$VERDICT_ONLY" && pwd -P)"; # shellcheck disable=SC1090
  . "$VERDICT_ARGS_FILE"; run_verdict; exit $?; fi
[ -f "$BAG/metadata.yaml" ] || die "no bag at $BAG (scripts/autoware/pandaset_to_bag.py --track bevdet ...)"
WS="$TTAW_HOME/aw_ws_tt"
PKG_SRC="$WS/src/universe/autoware_universe/perception/autoware_tensorrt_bevdet"
[ -d "$WS/install/autoware_tensorrt_bevdet" ] || die "the patched package is not installed in aw_ws_tt: scripts/autoware/build_bevdet_node.sh"
[ -f "$WS/install/autoware_tensorrt_bevdet/lib/libautoware_tensorrt_bevdet_component.so" ] || die "the patched package has no library in aw_ws_tt/install"
STOCK_PARAM="$PKG_SRC/config/bevdet.param.yaml"
[ -f "$STOCK_PARAM" ] || die "no $STOCK_PARAM"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/phase3c/plumbing/$(date -u +%Y%m%dT%H%M%SZ)_${LABEL:-plumbing}"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "$OUT exists and is not empty"
mkdir -p "$OUT/inner"; OUT="$(cd "$OUT" && pwd -P)"
export TTAW_AW_QUIET=1
FAKE_STARTED=0
cleanup() { if [ "$KEEP" = 0 ] && [ "$FAKE_STARTED" = 1 ]; then docker rm -f "$FAKE" >/dev/null 2>&1 || true; fi; }
trap cleanup EXIT
others="$(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)"

# ---- the in-container scripts (one container per run: DDS stays inside one container) ------------------------------------------------------------------
cat >"$OUT/inner/recorder.py" <<'PYEOF'
#!/usr/bin/env python3
"""recorder: DetectedObjects of /bboxes (every field, wall-clock receive time), the debug/tt Float64Stamped topics, the first camera_info of each camera and the TF base_link <- camera."""
import json, signal, sys, time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from rosidl_runtime_py.convert import message_to_ordereddict
from autoware_perception_msgs.msg import DetectedObjects
from autoware_internal_debug_msgs.msg import Float64Stamped
from sensor_msgs.msg import CameraInfo
import tf2_ros

objects_path, debug_path, calib_path = sys.argv[1:4]
SLOTS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]


class Rec(Node):
    def __init__(self):
        super().__init__("bevdet_plumbing_recorder")
        self.fo = open(objects_path, "w", buffering=1)
        self.fd = open(debug_path, "w", buffering=1)
        self.calib = {}
        self.buf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.buf, self)
        self.create_subscription(DetectedObjects, "/bboxes", self.on_objects, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        for name in ("roundtrip_ms", "server_total_ms", "request_bytes", "encode_ms"):
            self.create_subscription(Float64Stamped, "/tensorrt_bevdet/debug/tt/" + name, lambda m, n=name: self.on_debug(n, m), QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        for s in SLOTS:
            self.create_subscription(CameraInfo, "/nuscenes/%s/camera_info" % s, lambda m, s=s: self.on_info(s, m), qos_profile_sensor_data)
        self.create_timer(1.0, self.dump_calib)

    def on_objects(self, m):
        d = message_to_ordereddict(m)
        self.fo.write(json.dumps({"recv_wall": time.time(), "stamp": [m.header.stamp.sec, m.header.stamp.nanosec], "frame_id": m.header.frame_id, "msg": d}) + "\n")

    def on_debug(self, name, m):
        self.fd.write(json.dumps({"recv_wall": time.time(), "name": name, "data": m.data}) + "\n")

    def on_info(self, slot, m):
        if slot not in self.calib:
            self.calib[slot] = {"frame_id": m.header.frame_id, "k": list(m.k), "width": m.width, "height": m.height}

    def dump_calib(self):
        for slot, c in self.calib.items():
            if "translation" not in c:
                try:
                    t = self.buf.lookup_transform("base_link", c["frame_id"], rclpy.time.Time())
                    c["translation"] = [t.transform.translation.x, t.transform.translation.y, t.transform.translation.z]
                    c["rotation_wxyz"] = [t.transform.rotation.w, t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z]
                except Exception:
                    pass
        json.dump(self.calib, open(calib_path, "w"), indent=1)


def stop(*_):   # a background job of a non-interactive shell ignores SIGINT: the container script stops the recorder with SIGTERM
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, stop)
rclpy.init()
n = Rec()
try:
    rclpy.spin(n)
except KeyboardInterrupt:
    pass
n.dump_calib()
n.fo.close(); n.fd.close()
PYEOF
cat >"$OUT/inner/inner_run.sh" <<'SHEOF'
# inner_run.sh MODE RUNDIR PARAMFILE   (runs INSIDE the container; MODE tt | trt | neg)
set -uo pipefail
MODE="$1"; RD="/ttaw_out/$2"; PARAM="$3"
mkdir -p "$RD" "$RD/ros_log"
export ROS_LOG_DIR="$RD/ros_log"
PKG_PREFIX="$(ros2 pkg prefix autoware_tensorrt_bevdet 2>&1 | tail -1)"
{
  echo "nvidia device nodes in the container: [$(ls /dev/nvidia* 2>/dev/null | tr '\n' ' ')]"
  echo "CUDA_VISIBLE_DEVICES: [${CUDA_VISIBLE_DEVICES-unset}]"
  echo "package prefix: $PKG_PREFIX"
  sha256sum "$PKG_PREFIX/lib/libautoware_tensorrt_bevdet_component.so" 2>&1
  echo "param file: $PARAM"
} >"$RD/env_check.txt"
python3 /ttaw_out/inner/recorder.py "$RD/objects.jsonl" "$RD/debug.jsonl" "$RD/bag_calib.json" >"$RD/recorder.log" 2>&1 &
REC=$!
ros2 launch autoware_tensorrt_bevdet tensorrt_bevdet.launch.xml "param_file:=$PARAM" >"$RD/node.log" 2>&1 &
NODE=$!
sleep 3
if [ "$MODE" = neg ]; then
  timeout -s INT 14 ros2 bag play /ttaw_bag --disable-keyboard-controls >"$RD/bag_play.log" 2>&1
else
  ros2 bag play /ttaw_bag --disable-keyboard-controls >"$RD/bag_play.log" 2>&1
  echo "bag play exit code $?" >>"$RD/bag_play.log"
  sleep 4
fi
ros2 topic info /bboxes --verbose >"$RD/qos_bboxes.txt" 2>&1 || true
# the node process: by its executable path (no pgrep -f: it would match this very shell)
{
  for p in $(ps -eo pid,args | awk '/lib\/autoware_tensorrt_bevdet\/autoware_tensorrt_bevdet_node/ && !/awk|bash/ {print $1}'); do
    echo "node pid $p: mapped libcuda.so: $(grep -c 'libcuda\.so' /proc/$p/maps) ; mapped libcudart: $(grep -c 'libcudart' /proc/$p/maps) ; mapped libnvinfer.so: $(grep -c 'libnvinfer\.so' /proc/$p/maps)"
  done
  echo "node alive at the end: $(kill -0 $NODE 2>/dev/null && echo yes || echo no)"
} >"$RD/node_maps.txt" 2>&1
# a background job of a non-interactive shell ignores SIGINT: ros2 launch is stopped with SIGTERM (it forwards a shutdown to the node), the recorder likewise
kill -TERM "$NODE" 2>/dev/null
for _ in $(seq 1 200); do kill -0 "$NODE" 2>/dev/null || break; sleep 0.1; done
kill -KILL "$NODE" 2>/dev/null
wait "$NODE" 2>/dev/null
echo "launch exit code $?" >>"$RD/node_maps.txt"
sleep 1
kill -TERM "$REC" 2>/dev/null
for _ in $(seq 1 50); do kill -0 "$REC" 2>/dev/null || break; sleep 0.1; done
kill -KILL "$REC" 2>/dev/null
exit 0
SHEOF

# ---- the server ---------------------------------------------------------------------------------------------------------------------
fetch_code() {   # the package's code/ at the pinned revision, python files only (no weights, no images), into $CODE_DIR
  log "fetching changh95/bevdet-p150 code/ @ $REVISION into $CODE_DIR"
  python3 -I - "$CODE_DIR" "$REVISION" <<'PY' || die "could not fetch the package code"
import json, os, sys, urllib.request
dst, rev = sys.argv[1:3]
tree = json.load(urllib.request.urlopen("https://huggingface.co/api/models/changh95/bevdet-p150/tree/%s/code?recursive=true" % rev, timeout=60))
n = 0
for e in tree:
    p = e["path"]
    if e["type"] != "file" or not p.startswith("code/tt_bevdet/") or p.endswith(".png") or "/tests/test_" in p or "/tt/" in p or e["size"] > 400000:
        continue
    out = os.path.join(dst, p[len("code/"):])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "wb").write(urllib.request.urlopen("https://huggingface.co/changh95/bevdet-p150/resolve/%s/%s" % (rev, p), timeout=120).read())
    n += 1
print("fetched", n, "files")
PY
}
case "$SERVER" in
  stub|stdlib)
    docker rm -f "$FAKE" >/dev/null 2>&1 || true
    docker network inspect ttaw >/dev/null 2>&1 || docker network create ttaw >/dev/null
    if [ "$SERVER" = stub ]; then
      [ -f "$CODE_DIR/tt_bevdet/server/app.py" ] || fetch_code
      [ -f "$CODE_DIR/tt_bevdet/tests/stubs.py" ] || die "$CODE_DIR/tt_bevdet/tests/stubs.py missing"
      log "starting $FAKE: the real server app of the TT package ($CODE_DIR @ $REVISION) with the StubModel (no --device, image $IMAGE_PY), device time $DELAY ms"
      docker run -d --name "$FAKE" --network ttaw --user 0:0 --entrypoint python3 -e PYTHONPATH=/bevdet_code:/opt/tt-metal -v "$CODE_DIR:/bevdet_code:ro" -v "$SD:/ttaw_scripts:ro" "$IMAGE_PY" \
        /ttaw_scripts/bevdet_stub_server.py --port 20000 --delay-ms "$DELAY" >/dev/null || die "could not start the stub server"
      PYEXEC=(docker exec "$FAKE" python3)
    else
      TESTDIR="$PKG_SRC/test"
      [ -f "$TESTDIR/fake_bevdet_server.py" ] || die "$TESTDIR/fake_bevdet_server.py missing (overlay_sync.sh apply)"
      log "starting $FAKE: the stdlib fake of the package tests, device time $DELAY ms"
      "$SD/run.sh" --detach --name "$FAKE" --no-gpu --ws "$WS" -v "$TESTDIR:/ttaw_bevdet_test:ro" -- \
        python3 -I -B /ttaw_bevdet_test/fake_bevdet_server.py --host 0.0.0.0 --port 20000 --ctl-port 20001 --service-ms "$DELAY" >/dev/null || die "could not start the stdlib fake"
      PYEXEC=("$SD/run.sh" --name "$FAKE" --exec -- python3)
    fi
    FAKE_STARTED=1
    ready=0
    for _ in $(seq 1 120); do
      if "${PYEXEC[@]}" -c "import json, urllib.request, sys; h = json.loads(urllib.request.urlopen('http://127.0.0.1:20000/health', timeout=2).read()); sys.exit(0 if h.get('status') == 'ok' else 1)" 2>/dev/null; then ready=1; break; fi
      sleep 0.5
    done
    [ "$ready" = 1 ] || { docker logs "$FAKE" 2>&1 | tail -20; die "the fake server did not become healthy"; }
    URL="http://$FAKE:20000" ;;
  http://*|https://*) URL="$SERVER" ;;
  *) die "--server stub|stdlib|URL" ;;
esac
log "server: $URL"

# ---- parameter files ------------------------------------------------------------------------------------------------------------------
TT_ARGS=(--server-url "$URL" --timeout-ms "$TIMEOUT")
[ -z "$FORMAT" ] || TT_ARGS+=(--image-format "$FORMAT")
python3 "$SD/make_tt_bevdet_param.py" --src "$STOCK_PARAM" --dst "$OUT/tt.param.yaml" "${TT_ARGS[@]}" >"$OUT/make_param.txt" 2>&1 || { cat "$OUT/make_param.txt"; die "make_tt_bevdet_param.py failed"; }
cat "$OUT/make_param.txt"
STOCK_IN_CONTAINER="/ws/install/autoware_tensorrt_bevdet/share/autoware_tensorrt_bevdet/config/bevdet.param.yaml"   # the installed copy of the stock file (identical to the image's: bevdet_abi_check.sh)

run_container() {   # run_container NAME GPUFLAG(--gpu|--no-gpu) WS MODE RUNDIR PARAM
  local name="$1" gpu="$2" ws="$3" mode="$4" rd="$5" param="$6" extra=()
  [ "$gpu" = --no-gpu ] && extra=(-e CUDA_VISIBLE_DEVICES=)
  # the vendor library carries only sm_52 code: on this GPU (sm_120) the first frame of a fresh container costs 2 s of PTX JIT, which makes the 2 Hz stream lose its first four sets
  # (11 of 15 published, VERIFIED here). A persistent JIT cache makes the first frame as fast as the others.
  [ "$gpu" = --gpu ] && extra=(-e CUDA_CACHE_PATH=/ttaw_cuda_cache -e CUDA_CACHE_MAXSIZE=4294967296 -v "$CUDA_CACHE:/ttaw_cuda_cache")
  "$SD/run.sh" "$gpu" --rm --name "$name" --ws "$ws" "${extra[@]}" -v "$OUT:/ttaw_out" -v "$BAG:/ttaw_bag:ro" -- bash /ttaw_out/inner/inner_run.sh "$mode" "$rd" "$param" >"$OUT/$rd.console" 2>&1
}

# ---- 1. the TT run -------------------------------------------------------------------------------------------------------------------------
log "TT run: patched node, backend tt, --no-gpu container, bag $(basename "$BAG")"
run_container ttaw-p3c-plumb-tt --no-gpu "$WS" tt tt /ttaw_out/tt.param.yaml
TT_RC=$?
log "TT run container exit code $TT_RC"

# ---- server-side evidence ------------------------------------------------------------------------------------------------------------------
{
  echo "server $URL ($SERVER)"
  if [ "$SERVER" = stub ]; then
    docker logs "$FAKE" 2>&1 | grep -c 'POST /predict HTTP/1.1" 200' | sed 's/^/POST \/predict 200 lines in the server log: /'
    docker logs "$FAKE" 2>&1 | grep -c 'POST /predict' | sed 's/^/POST \/predict lines in all: /'
    docker logs "$FAKE" 2>&1 | grep -c -e '" 4[0-9][0-9] ' -e '" 5[0-9][0-9] ' | sed 's/^/4xx or 5xx lines: /'
    "${PYEXEC[@]}" -c "import json, urllib.request; i = json.loads(urllib.request.urlopen('http://127.0.0.1:20000/info', timeout=5).read()); print('info streams:', json.dumps(i.get('streams')))" 2>&1
  elif [ "$SERVER" = stdlib ]; then
    "${PYEXEC[@]}" -c "import json, urllib.request; print(urllib.request.urlopen('http://127.0.0.1:20001/stats', timeout=3).read().decode())" >"$OUT/server_stats.json" 2>&1
    python3 -I -c "import json, sys; s = json.load(open(sys.argv[1])); print('predict_count', s['predict_count'], 'connections', s['connections'], 'streams', s['streams'])" "$OUT/server_stats.json" 2>&1
  else
    echo "(a real server: its container log is read by the caller)"
  fi
} >"$OUT/server_evidence.txt" 2>&1

# ---- 3. negative control -------------------------------------------------------------------------------------------------------------------
if [ "$NEG" = 1 ]; then
  log "negative control: the stock node, default backend, --no-gpu container"
  run_container ttaw-p3c-plumb-neg --no-gpu "$WS" neg neg "$STOCK_IN_CONTAINER"
fi

# ---- 4. TensorRT path unchanged (GPU, no chip) -----------------------------------------------------------------------------------------------
: >"$OUT/retries.txt"
if [ "$TRT" = 1 ]; then
  mkdir -p "$TTAW_HOME/tmp/p3c/laneB/ws_stock" "$CUDA_CACHE"
  if [ -z "$(ls -A "$CUDA_CACHE" 2>/dev/null)" ]; then
    log "filling the CUDA JIT cache (one TensorRT run, not counted)"
    param="/ws/install/autoware_tensorrt_bevdet/share/autoware_tensorrt_bevdet/config/bevdet.param.yaml"
    run_container ttaw-p3c-plumb-trt-warm --gpu "$WS" trt trt_cachefill "$param"
    rm -rf "${OUT:?}/trt_cachefill"
  fi
  mkdir -p "$OUT/alt"
  cp "$STOCK_PARAM" "$OUT/alt/a.yaml"
  cp "$STOCK_PARAM" "$OUT/alt/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.yaml"
  for spec in "patched 1" "stock 1" "patched 2" "stock 2" "stock alt_short" "stock alt_long" "patched stockpath"; do
    set -- $spec; variant="$1"; idx="$2"
    ws="$WS"; [ "$variant" = stock ] && ws="$TTAW_HOME/tmp/p3c/laneB/ws_stock"
    good=0
    for attempt in $(seq 1 "$ATTEMPTS"); do
      rd="trt_${variant}_${idx}"; rm -rf "${OUT:?}/$rd"
      log "TensorRT run, $variant node, run $idx, attempt $attempt (GPU)"
      param="/ws/install/autoware_tensorrt_bevdet/share/autoware_tensorrt_bevdet/config/bevdet.param.yaml"
      [ "$variant" = stock ] && param="/opt/autoware/autoware_tensorrt_bevdet/share/autoware_tensorrt_bevdet/config/bevdet.param.yaml"
      [ "$idx" = stockpath ] && param="/opt/autoware/autoware_tensorrt_bevdet/share/autoware_tensorrt_bevdet/config/bevdet.param.yaml"   # the PATCHED binary started with the very argument the stock node gets
      [ "$idx" = alt_short ] && param="/ttaw_out/alt/a.yaml"
      [ "$idx" = alt_long ] && param="/ttaw_out/alt/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.yaml"
      run_container "ttaw-p3c-plumb-trt-$variant" --gpu "$ws" trt "$rd" "$param"
      verdict_line="$(python3 -I - "$OUT/$rd/objects.jsonl" "$FRAMES" <<'PY'
import json, sys
path, want = sys.argv[1], int(sys.argv[2])
try:
    rows = [json.loads(l) for l in open(path)]
except OSError:
    rows = []
counts = [len(r["msg"]["objects"]) for r in rows]
empty_after_first = len(rows) > 1 and not any(counts[1:])
print("outputs %d counts %s" % (len(rows), counts), "DISCARD" if (len(rows) != want or empty_after_first) else "GOOD")
PY
)"
      echo "$variant run $idx attempt $attempt: $verdict_line" | tee -a "$OUT/retries.txt"
      if [[ "$verdict_line" == *GOOD ]]; then good=1; break; fi
      mkdir -p "$OUT/discarded"; mv "$OUT/$rd" "$OUT/discarded/${rd}_attempt$attempt" 2>/dev/null || true
    done
    [ "$good" = 1 ] || log "NOTE: no good TensorRT start of the $variant node (run $idx) in $ATTEMPTS attempts"
  done
fi

# ---- the verdict ---------------------------------------------------------------------------------------------------------------------------
write_run_args
run_verdict
exit $?
