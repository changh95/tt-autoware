#!/usr/bin/env bash
# bevformer_node_plumbing.sh - chip-free end-to-end plumbing test of the BEVFormer node with backend tt (Phase 3d; mirror of bevdet_node_plumbing.sh, self-contained: it does not need a
# replay_bevformer.sh).
#
# What it shows (every item is a check in verdict.txt):
#   1. TT RUN. The node of the patched autoware_tensorrt_bevformer (workspace --ws, patch 0005) started with the parameter file made by make_tt_bevformer_param.py, in a container WITHOUT a
#      GPU (run.sh --no-gpu, CUDA_VISIBLE_DEVICES empty, no /dev/nvidia*), on SIM TIME (the stock node publishes nothing under wall-clock replay of a bag stamped in 2019: it looks TF up at
#      now(); docs/phase3/bevformer-design.md 6), fed by a BEVFormer camera bag through `ros2 bag play --clock 100`. The 10 s camera_info / static TF lead-in of the bevformer bag lets the node
#      initialise and send its warm-up request first; a bag WITHOUT that lead-in (the older `camera` track) is primed first (the same bag, --topics /tf_static and the six camera_info). The
#      node takes the synchronised sets of six cameras + can_bus, posts them to a server and publishes one DetectedObjects per set. The server is, by default,
#        stub    the REAL server application of the TT package (tt_bevformer.server.app: FastAPI + pydantic: the real request validation, the real image / calibration decoders, the real
#                host geometry check incl. the SCA capacity 400, the real error contract) with a host-only stand-in for the model (bevformer_stub_server.py in the package's own image,
#                started WITHOUT --device). Its boxes are synthetic: NO accuracy statement is made from this run. --server-record makes it write what the REAL host code computed from
#                every request (lidar2img, can_bus after the temporal step, use_prev_bev, fresh, stream id): the PARITY check compares it with the stock host path of the node
#        stdlib  the Python fake of the package tests (test/fake_bevformer_server.py, standard library only); it records every request (K, calibration, ego, stream, images)
#        URL     a running server as seen from the container network (the real one in the measurement session: http://tt-model-bevformer-p150-default:20000)
#   2. GPU HIDDEN. No GPU device in the container; no libcuda in the node's /proc/<pid>/maps; no CUDA / TensorRT error line; the node reaches "bevformer tt: ready" and publishes every set.
#   3. NEGATIVE CONTROL. The stock node with the DEFAULT backend (stock parameter file) in the same kind of container fails on TensorRT ("createInferRuntime ... CUDA initialization failure",
#      "Failed to initialize TensorRT inference engine") and publishes nothing, so the TT run did not pass for lack of a GPU call.
#   4. PARITY (stub, the second run). With tt.parity_dump_dir the node ALSO runs the stock host path on the CPU for every frame
#      and writes what TensorRT would be given (lidar2img, can_bus after the temporal step, use_prev_bev; the float image tensor of the first frames). The check compares it, frame by frame,
#      with what the REAL server host code computed from the request the node SENT: lidar2img within 1e-6 relative, can_bus within 1e-4, use_prev_bev equal. A parity run is not a rate run
#      (about 200 ms of CPU per frame more); the rate checks read the run without the dump (--no-parity runs only that).
#   5. FORMAT. The TT messages have the types, frame_id LIDAR_TOP, front stamps, publisher QoS and constant fields of the stock node's messages (spec from the source; the TensorRT node
#      cannot run without an engine here).
#   NOT done here: the TensorRT path of the patched node on the GPU (needs an engine; the baseline lane's business), anything on the chip, any accuracy statement.
#
# USAGE   source scripts/env.sh; scripts/autoware/bevformer_node_plumbing.sh [options]
#   --bag DIR          input bag (default $TTAW_HOME/data/bags/pandaset_019_bevformer; mounted read-only; 16 key frames, 15 outputs expected)
#   --frames N         outputs expected (default 15)
#   --ws DIR           workspace with the built patched package (default $TTAW_HOME/tmp/p3d/ws_bevformer; install/ must hold autoware_tensorrt_bevformer and autoware_tt_client)
#   --server stub|stdlib|URL   (default stub)
#   --python-image IMG image with the package's code, fastapi, pydantic, numpy, PIL, uvicorn for the stub (default tt-model/bevformer-p150:1d6a797b9128, run WITHOUT --device)
#   --delay-ms N       device time the stub / stdlib fake emulates per request (default 35)
#   --timeout-ms N     tt.request_timeout_ms of the node (default 2000: the stub decodes six images and builds the geometry on the host CPU, about 150 to 300 ms)
#   --image-format jpeg|png|npy   tt.image_format (default jpeg)
#   --reference        the stub server runs the package's fp32 CPU reference network instead of synthetic boxes (REAL boxes, no chip; about 10 s per frame: the player runs at 0.04x, the deadline is
#                      60 s, the warm-up 180 s; HEAVY: 16 CPU threads, about 25 minutes; needs the weights in the HF cache, mounted from $HF_HOME or ~/.cache/huggingface)
#   --ref-time-source now|front_stamp   the node's TF reference time (default: the node's own default, `now`, the stock behaviour). With `now` the callback's clock is about 0.57 s after the key
#                      frame and bag 090 exceeds the server's SCA capacity (6,144 BEV cells per camera) in 14 of 15 frames (docs/phase3/bevformer-backend.md 7); `front_stamp` does not
#   --sca-capacity N   DIAGNOSIS ONLY (stub): let frames through that the real server would refuse with HTTP 400 (a camera that sees more than 6,144 BEV cells) and record the cell counts
#                      (server_record_*/request_*.json "sca_cells_per_camera"); a verdict of such a run is not a verdict of the real server
#   --parity / --no-parity        the parity run (default: on for the stub, off otherwise): a SECOND run of the node with tt.parity_dump_dir, at half the replay rate (the stock host path costs about 200 ms
#                      of CPU per frame, so a 2 Hz replay would drop sets); the rate checks (15 outputs, 2 Hz stamps, period p99) are made on the first run, which has no dump
#   --out DIR          output directory (default $TTAW_HOME/logs/phase3d/plumbing/<UTC>_<label>)
#   --label L          part of the default output directory name
#   --no-negative-control   skip check 3
#   --verdict-only DIR recompute verdict.txt of an earlier run directory (no container is started)
#   --keep             leave the server container running
# Containers: ttaw-p3d-fakeapp (server, restarted for every run), ttaw-p3d-plumb-{tt,tt_parity,neg} (one run each). Chip-free; it runs next to the owner's ttaw-aw-viz (RViz). HEAVY (a bag replay: wait for the HOLD_HEAVY
# file to go away). Exit codes: 0 all checks passed, 1 a check failed, 2 usage / environment. Result files in the output directory: verdict.txt, tt/, neg/ (objects.jsonl, node.log,
# env_check.txt, bag_calib.json, qos_output.txt, ...), tt_parity_parity/ (the node's dump), server_record_<run>/ (the stub's record), server_evidence_<run>.txt, <run>.param.yaml.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
BAG="$TTAW_HOME/data/bags/pandaset_019_bevformer"; FRAMES=15; SERVER=stub; WS="$TTAW_HOME/tmp/p3d/ws_bevformer"
IMAGE_PY="tt-model/bevformer-p150:1d6a797b9128"; DELAY=35; TIMEOUT=2000; WARMUP_TIMEOUT=""; FORMAT=""; OUT=""; LABEL=""; NEG=1; PARITY=""; KEEP=0; REFERENCE=0; RATE_TT=1; RATE_PARITY=0.5; SCA=0; REFSRC=""
FAKE=ttaw-p3d-fakeapp
VERDICT_ONLY=""
die() { echo "bevformer_node_plumbing.sh: $*" >&2; exit 2; }
log() { echo "[bevformer_node_plumbing $(date -u +%T)] $*"; }
run_verdict() {
TT_FORMAT_CHECK="${FORMAT:-jpeg}" python3 -I - "$OUT" "$SERVER" "$NEG" "$FRAMES" "${others:-}" "$RUNS_SPEC" <<'PY'
import json, math, os, re, struct, sys, glob
out, server, neg, frames, others, runs_spec = sys.argv[1:7]
frames = int(frames)
runs = [dict(zip(("label", "rc", "parity", "rate"), r.split(":"))) for r in runs_spec.split(",") if r]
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

def check_run(label, tt_rc, parity, rate):
    tag = "[%s] " % label
    slow = float(rate) != 1.0
    tt_env = read("%s/%s/env_check.txt" % (out, label))
    tt_log = read("%s/%s/node.log" % (out, label))
    tt = load_jsonl("%s/%s/objects.jsonl" % (out, label))
    dbg = load_jsonl("%s/%s/debug.jsonl" % (out, label))
    calib = {}
    try:
        calib = json.load(open("%s/%s/bag_calib.json" % (out, label)))
    except (OSError, ValueError):
        pass
    check(tt_rc == "0", tag + "the TT container ran to the end (exit code 0)", "exit %s" % tt_rc)
    check("nvidia device nodes in the container: []" in tt_env and "CUDA_VISIBLE_DEVICES: []" in tt_env, tag + "GPU hidden: no /dev/nvidia* in the TT container, CUDA_VISIBLE_DEVICES set and empty", tt_env.replace("\n", " | ")[:200])
    maps = read("%s/%s/node_maps.txt" % (out, label))
    m = re.search(r"mapped libcuda\.so: (\d+)", maps)
    check(m is not None and m.group(1) == "0", tag + "no CUDA driver library (libcuda.so) is mapped into the running tt node process", maps.replace("\n", " | ")[:240])
    bad_lines = [l for l in tt_log.splitlines() if re.search(r"\[ERROR\]|CUDA|cuda|\[TensorRT\]|Failed to initialize TensorRT|createInferRuntime|nvinfer|GPUassert|Traceback|detection failed|no reply within|Inference failed|-> Down|probation request failed|stream restart|warm-up failed|process has died", l)]
    check(tt_log and not bad_lines, tag + "node log: no ERROR, CUDA / TensorRT line, failed detection, client failure, Down transition, stream restart or failed warm-up", "; ".join(bad_lines[:3]) if bad_lines else "clean")
    check("backend tt: inference on" in tt_log, tag + "the node reports backend tt and its server URL", (re.search(r"backend tt: [^\n]*", tt_log) or [""])[0][:220])
    check("bevformer tt: ready" in tt_log, tag + "the warm-up request was answered: 'bevformer tt: ready'", (re.search(r"bevformer tt: ready[^\n]*", tt_log) or [""])[0][:160])
    check("All camera info and static transforms ready" in tt_log and tt_log.find("All camera info and static transforms ready") < tt_log.find("bevformer tt: ready"), tag + "six camera_info and the static TF came first, then the warm-up, then the images")
    check(len(tt) == frames, tag + "the node published one DetectedObjects per synchronised set: %d" % frames, "%d published" % len(tt))
    stamps = [tuple(r["stamp"]) for r in tt]
    check(len(set(stamps)) == len(stamps) and stamps == sorted(stamps), tag + "stamps strictly increasing, no duplicates", "first %s last %s" % (stamps[:1], stamps[-1:]))
    steps = [(b[0] - a[0]) * 1000 + (b[1] - a[1]) / 1e6 for a, b in zip(stamps, stamps[1:])]
    check(bool(steps) and all(490 <= s <= 510 for s in steps), tag + "front-camera stamps of the bag's 2 Hz key frames (the output stamp is the front image's)", "steps %.1f .. %.1f ms" % (min(steps), max(steps)) if steps else "")
    check(all(r["frame_id"] == "LIDAR_TOP" for r in tt), tag + "frame_id LIDAR_TOP on every message (hard-coded in the stock callback)")
    objs = [o for r in tt for o in r["msg"]["objects"]]
    check(len(objs) > 0 and all(r["msg"]["objects"] for r in tt), tag + "every message carries objects", "%d objects" % len(objs))
    const_fail = []
    for o in objs:
        k = o["kinematics"]
        if not (len(o["classification"]) == 1 and o["classification"][0]["probability"] > 0 and o["existence_probability"] == 0 and o["shape"]["type"] == 0 and k["has_twist"] is False
                and k["orientation_availability"] == 0 and k["has_position_covariance"] is False and k["has_twist_covariance"] is False and o["shape"]["footprint"]["points"] == []):
            const_fail.append(o)
    check(not const_fail, tag + "constant fields of the stock node's objects (one classification entry with the score as probability, existence_probability 0, BOUNDING_BOX, has_twist false, orientation_availability 0, covariances absent, footprint empty)", "%d of %d objects differ" % (len(const_fail), len(objs)))
    tw_bad = 0
    for o in objs:
        t = o["kinematics"]["twist_with_covariance"]["twist"]
        if t["linear"]["z"] != 0 or t["angular"]["x"] != 0 or t["angular"]["y"] != 0 or t["angular"]["z"] != 0:
            tw_bad += 1
    check(tw_bad == 0, tag + "twist: only linear.x and linear.y are set (the stock node's raw network velocity)", "%d objects differ" % tw_bad)
    labels = sorted({o["classification"][0]["label"] for o in objs})
    check(set(labels) <= {0, 1, 2, 5, 6, 7}, tag + "labels are of the stock node's set (UNKNOWN 0, CAR 1, TRUCK 2, MOTORCYCLE 5, BICYCLE 6, PEDESTRIAN 7; never BUS 3 or TRAILER 4)", str(labels))
    d_ok = {n: [d["data"] for d in dbg if d["name"] == n] for n in ("roundtrip_ms", "server_total_ms", "request_bytes", "encode_ms")}
    check(all(len(v) >= frames - 1 for v in d_ok.values()) and all(x > 0 for x in d_ok["request_bytes"]), tag + "the four debug/tt/* topics carry one value per frame", {k: len(v) for k, v in d_ok.items()})
    rt = d_ok["roundtrip_ms"]
    check(bool(rt) and max(rt) < int(os.environ.get("TT_TIMEOUT_CHECK", "10000")), tag + "every round trip is inside the deadline", "round trip median %.0f ms, max %.0f ms; request %.1f MB" % (sorted(rt)[len(rt) // 2], max(rt), sum(d_ok["request_bytes"]) / max(1, len(d_ok["request_bytes"])) / 1e6) if rt else "")
    rec_t = [r["recv_wall"] for r in tt]
    per = [(b - a) * 1000 for a, b in zip(rec_t, rec_t[1:])]
    if not parity and not slow:
        check(bool(per) and all(per) and sorted(per)[int(0.99 * (len(per) - 1))] <= 600.0, tag + "output period p99 <= 600 ms at 2 Hz (an observation of this rehearsal; the stub is not the chip)", "period median %.0f ms, max %.0f ms" % (sorted(per)[len(per) // 2], max(per)) if per else "")
    else:
        print("NOTE %sthe parity run also runs the stock host path on the CPU, or the replay is slowed down for a slow model: no rate check is made on it (the rate run does)" % tag)
    # server evidence
    ev = read("%s/server_evidence_%s.txt" % (out, label))
    rec_files = sorted(glob.glob("%s/server_record_%s/request_*.json" % (out, label)))
    if server == "stub":
        m1 = re.search(r"POST /predict 200 lines in the server log: (\d+)", ev)
        m2 = re.search(r"4xx or 5xx lines: (\d+)", ev)
        check(m1 and int(m1.group(1)) == frames + 1 and m2 and int(m2.group(1)) == 0, tag + "the REAL server app answered the warm-up and one request per set (%d) with 200, no 4xx / 5xx" % (frames + 1), ev.replace("\n", " | ")[:260])
        recs = [json.load(open(p)) for p in rec_files]
        if recs:
            ids = []
            for r in recs:
                if r["stream"] not in ids:
                    ids.append(r["stream"])
            check(len(recs) == frames + 1 and len(ids) == 2 and ids[0].endswith("-warmup") and ids[1] + "-warmup" == ids[0], tag + "the real host code saw exactly two stream ids: the warm-up's twin and the node's", "%d requests; %s" % (len(recs), ids))
            prod = [r for r in recs if r["stream"] == ids[-1]]
            check(len(prod) == frames and prod[0]["fresh"] is True and prod[0]["use_prev_bev"] == 0.0 and all(r["fresh"] is False and r["use_prev_bev"] == 1.0 for r in prod[1:]),
                  tag + "the node's stream: fresh with use_prev_bev 0 on its first frame, then the history on every later one (never a reset)", "fresh flags %s" % [r["fresh"] for r in prod][:6])
            pdumps = sorted(glob.glob("%s/%s_parity/frame_*.json" % (out, label)))
            if parity:
                worst_l2i = worst_cb = 0.0
                ok_use = True
                n_cmp = 0
                for k, p in enumerate(pdumps):
                    if k >= len(prod):
                        break
                    d = json.load(open(p))
                    r = prod[k]
                    n_cmp += 1
                    a, b = d["lidar2img"], r["lidar2img"]
                    worst_l2i = max(worst_l2i, max(abs(x - y) / (abs(x) + 1.0) for x, y in zip(a, b)))
                    a, b = d["can_bus_processed"], r["can_bus"]
                    worst_cb = max(worst_cb, max(abs(x - y) / (abs(x) + 1.0) for x, y in zip(a, b)))
                    ok_use = ok_use and d["use_prev_bev"] == r["use_prev_bev"]
                check(n_cmp == frames and worst_l2i <= 1e-6 and worst_cb <= 1e-4 and ok_use,
                      tag + "PARITY: for every frame the stock host path of the node (what TensorRT would get) equals what the real server host code computed from the request: lidar2img <= 1e-6, can_bus <= 1e-4, use_prev_bev equal",
                      "%d frames; worst lidar2img %.2e, worst can_bus %.2e (relative, +1 in the denominator), use_prev_bev equal %s" % (n_cmp, worst_l2i, worst_cb, ok_use))
                big = glob.glob("%s/%s_parity/frame_*.img.f32" % (out, label))
                check(bool(big) and all(os.path.getsize(f) == 6 * 3 * 736 * 1280 * 4 for f in big), tag + "the dump holds the whole float image tensor of the first frames (1 x 6 x 3 x 736 x 1280 float32)", "%d tensor files" % len(big))
    elif server == "stdlib":
        try:
            st = json.load(open("%s/server_stats_%s.json" % (out, label)))
        except (OSError, ValueError):
            st = {"requests": [], "predict_count": -1, "streams": {}}
        reqs = st["requests"]
        check(st["predict_count"] == frames + 1 and len(reqs) == frames + 1, tag + "the fake received the warm-up and one request per set (%d)" % (frames + 1), "predict_count %s" % st["predict_count"])
        if reqs:
            ids = [r["stream"]["id"] for r in reqs]
            check(ids[0].endswith("-warmup") and len(set(ids[1:])) == 1 and ids[1] + "-warmup" == ids[0], tag + "the warm-up went to <id>-warmup, every set to ONE stream id", "%s / %s" % (ids[0], ids[1]))
            check(reqs[0]["stream"].get("reset") is True and all(r["stream"].get("reset") is False for r in reqs[1:]), tag + "reset only on the warm-up, never in production")
            check(all("T_world_from_ego" in r["stream"] for r in reqs), tag + "the ego pose is in every request")
            check(all(r["scale_intrinsics"] is False and r["frame_id"] == "LIDAR_TOP" for r in reqs), tag + "scale_intrinsics false and calibration.frame_id LIDAR_TOP in every request")
            check(all(i["width"] == 1600 and i["height"] == 900 and i["kind"] == (os.environ.get("TT_FORMAT_CHECK") or "jpeg") for r in reqs for i in r["images"]), tag + "every image of every request is 1600x900 and in the configured format")
            cams = reqs[1]["calibration"]["cameras"]
            ok_k = True
            detail = []
            for slot, c in calib.items():
                sent = cams.get(slot)
                if sent is None:
                    ok_k = False
                    detail.append("slot " + slot + " missing")
                    continue
                kk = [v for row in sent["intrinsics"] for v in row]
                if [f32(v) for v in kk] != [f32(v) for v in c["k"]]:
                    ok_k = False
                    detail.append("K " + slot)
            check(len(calib) == 6 and ok_k, tag + "K on the wire is CameraInfo.k of the bag, bit for bit as float32, for all six cameras", "; ".join(detail) or "6 of 6")
            sent_order = [i["camera"] for i in reqs[1]["images"]]
            check(sent_order == ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"], tag + "the six cameras go in the node's slot order F, FR, FL, B, BL, BR", ", ".join(sent_order))
            check(len(set(json.dumps(r["calibration"], sort_keys=True) for r in reqs[1:])) > 1, tag + "the calibration changes from frame to frame (sensor2lidar follows the ego motion): the server's geometry cache cannot be keyed on a frozen calibration")
    qos = read("%s/%s/qos_output.txt" % (out, label))
    check("RELIABLE" in qos and "KEEP_LAST" in qos and "(1)" in qos, tag + "FORMAT: the tt node offers the stock QoS on the output (reliable, keep last 1)", " ".join(qos.split())[:160])

for r in runs:
    check_run(r["label"], r["rc"], r["parity"] == "1", r["rate"])
# ---- negative control
if neg == "1":
    nc = read(out + "/neg/node.log")
    check("createInferRuntime" in nc or "Failed to initialize TensorRT inference engine" in nc or "CUDA initialization failure" in nc, "negative control: the stock node with the DEFAULT backend fails on TensorRT / CUDA in the --no-gpu container", (re.search(r"[^\n]*(createInferRuntime|Failed to initialize|CUDA)[^\n]*", nc) or [""])[0][:200])
    check(len(load_jsonl(out + "/neg/objects.jsonl")) == 0, "negative control: it published nothing")
n_fail = sum(1 for r in rows if not r["ok"])
json.dump({"checks": rows, "failed": n_fail, "others_running": others}, open(out + "/verdict.json", "w"), indent=1)
print("ALL %d CHECKS PASSED" % len(rows) if n_fail == 0 else "%d of %d CHECKS FAILED" % (n_fail, len(rows)))
print("other ttaw-aw-* containers running at start: " + (others or "none"))
sys.exit(1 if n_fail else 0)
PY
}
while [ $# -gt 0 ]; do
  case "$1" in
    --bag) BAG="${2:?}"; shift 2 ;;
    --frames) FRAMES="${2:?}"; shift 2 ;;
    --ws) WS="${2:?}"; shift 2 ;;
    --server) SERVER="${2:?}"; shift 2 ;;
    --python-image) IMAGE_PY="${2:?}"; shift 2 ;;
    --delay-ms) DELAY="${2:?}"; shift 2 ;;
    --timeout-ms) TIMEOUT="${2:?}"; shift 2 ;;
    --image-format) FORMAT="${2:?}"; shift 2 ;;
    --reference) REFERENCE=1; shift ;;
    --sca-capacity) SCA="${2:?}"; shift 2 ;;
    --ref-time-source) REFSRC="${2:?}"; shift 2 ;;
    --parity) PARITY=1; shift ;;
    --no-parity) PARITY=0; shift ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --no-negative-control) NEG=0; shift ;;
    --keep) KEEP=1; shift ;;
    --verdict-only) VERDICT_ONLY="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done
if [ -n "$VERDICT_ONLY" ]; then
  [ -f "$VERDICT_ONLY/run_args.txt" ] || die "no $VERDICT_ONLY/run_args.txt"
  OUT="$(cd "$VERDICT_ONLY" && pwd -P)"
  # shellcheck disable=SC1091
  . "$OUT/run_args.txt"; run_verdict; exit $?
fi
[ -f "$BAG/metadata.yaml" ] || die "no bag at $BAG (scripts/autoware/pandaset_to_bag.py --track bevformer ...)"
WS="$(realpath -m -- "$WS")"
[ "$WS" != "$(realpath -m -- "$TTAW_HOME/aw_ws")" ] || die "refusing the TensorRT baseline workspace"
PKG_SRC="$WS/src/universe/autoware_universe/perception/autoware_tensorrt_bevformer"
[ -f "$WS/install/autoware_tensorrt_bevformer/lib/libautoware_tensorrt_bevformer.so" ] || die "the patched package is not built in $WS: scripts/autoware/build_bevformer_node.sh"
STOCK_PARAM="$PKG_SRC/config/bevformer.param.yaml"
[ -f "$STOCK_PARAM" ] || die "no $STOCK_PARAM"
[ -n "$PARITY" ] || { if [ "$SERVER" = stub ]; then PARITY=1; else PARITY=0; fi; }
[ "$PARITY" = 0 ] || [ "$SERVER" = stub ] || die "--parity needs --server stub (the comparison is with what the real server host code computed)"
[ "$REFERENCE" = 0 ] || [ "$SERVER" = stub ] || die "--reference needs --server stub"
if [ "$REFERENCE" = 1 ]; then RATE_TT=0.04; RATE_PARITY=0.04; TIMEOUT=60000; WARMUP_TIMEOUT=180000; fi
if test -e "$TTAW_HOME/tmp/HOLD_HEAVY"; then die "$TTAW_HOME/tmp/HOLD_HEAVY exists: a bag replay is heavy work, wait for the lead to remove it"; fi
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/phase3d/plumbing/$(date -u +%Y%m%dT%H%M%SZ)_${LABEL:-plumbing}"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "$OUT exists and is not empty"
mkdir -p "$OUT/inner"; OUT="$(cd "$OUT" && pwd -P)"
export TTAW_AW_QUIET=1
FAKE_STARTED=0
cleanup() { if [ "$KEEP" = 0 ] && [ "$FAKE_STARTED" = 1 ]; then docker rm -f "$FAKE" >/dev/null 2>&1 || true; fi; }
trap cleanup EXIT
others="$(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)"
# does the bag carry the camera_info / static TF lead-in (the bevformer track) or does it need the primer (the older camera track)?
LEADIN="$(python3 -I - "$BAG/metadata.yaml" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"message_count: (\d+)\n\s+topic_metadata:\n\s+name: /nuscenes/CAM_FRONT/camera_info", t)
print(1 if m and int(m.group(1)) > 20 else 0)
PY
)"

# ---- the in-container scripts (one container per run: DDS stays inside one container) ------------------------------------------------------------------
cat >"$OUT/inner/recorder.py" <<'PYEOF'
#!/usr/bin/env python3
"""recorder: DetectedObjects of the node's output (every field, wall-clock receive time), the debug/tt Float64Stamped topics, the first camera_info of each camera."""
import json, signal, sys, time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosidl_runtime_py.convert import message_to_ordereddict
from autoware_perception_msgs.msg import DetectedObjects
from autoware_internal_debug_msgs.msg import Float64Stamped
from sensor_msgs.msg import CameraInfo

objects_path, debug_path, calib_path = sys.argv[1:4]
SLOTS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


class Rec(Node):
    def __init__(self):
        super().__init__("bevformer_plumbing_recorder", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.fo = open(objects_path, "w", buffering=1)
        self.fd = open(debug_path, "w", buffering=1)
        self.calib = {}
        self.create_subscription(DetectedObjects, "/tensorrt_bevformer/output_boxes", self.on_objects, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        for name in ("roundtrip_ms", "server_total_ms", "request_bytes", "encode_ms"):
            self.create_subscription(Float64Stamped, "/tensorrt_bevformer/debug/tt/" + name, lambda m, n=name: self.on_debug(n, m), QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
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
# the stock launch file plus use_sim_time (the stock launch has no argument for it); everything else as bevformer.launch.xml
cat >"$OUT/inner/plumb.launch.xml" <<'XMLEOF'
<?xml version="1.0"?>
<launch>
  <arg name="data_path" default="$(env HOME)/autoware_data/ml_models/tensorrt_bevformer"/>
  <arg name="onnx_file" default="$(var data_path)/bevformer_small.onnx"/>
  <arg name="engine_file" default="$(var data_path)/bevformer_small.engine"/>
  <arg name="auto_convert" default="true"/>
  <arg name="precision" default="fp16"/>
  <arg name="debug_mode" default="false"/>
  <arg name="workspace_size" default="4096"/>
  <arg name="param_file" default="$(find-pkg-share autoware_tensorrt_bevformer)/config/bevformer.param.yaml"/>
  <arg name="use_sim_time" default="true"/>
  <node pkg="autoware_tensorrt_bevformer" exec="autoware_tensorrt_bevformer_node" name="tensorrt_bevformer" output="screen">
    <param from="$(var param_file)" allow_substs="true"/>
    <param name="use_sim_time" value="$(var use_sim_time)"/>
    <param name="model_params.engine_file" value="$(var engine_file)"/>
    <param name="model_params.onnx_file" value="$(var onnx_file)"/>
    <param name="model_params.auto_convert" value="$(var auto_convert)"/>
    <param name="model_params.workspace_size" value="$(var workspace_size)"/>
    <param name="model_params.precision" value="$(var precision)"/>
    <param name="post_process_params.debug_mode" value="$(var debug_mode)"/>
    <remap from="~/input/topic_img_fl" to="/nuscenes/CAM_FRONT_LEFT/image"/>
    <remap from="~/input/topic_img_f" to="/nuscenes/CAM_FRONT/image"/>
    <remap from="~/input/topic_img_fr" to="/nuscenes/CAM_FRONT_RIGHT/image"/>
    <remap from="~/input/topic_img_bl" to="/nuscenes/CAM_BACK_LEFT/image"/>
    <remap from="~/input/topic_img_b" to="/nuscenes/CAM_BACK/image"/>
    <remap from="~/input/topic_img_br" to="/nuscenes/CAM_BACK_RIGHT/image"/>
    <remap from="~/input/can_bus" to="/nuscenes/can_bus"/>
    <remap from="~/input/topic_img_fl/camera_info" to="/nuscenes/CAM_FRONT_LEFT/camera_info"/>
    <remap from="~/input/topic_img_f/camera_info" to="/nuscenes/CAM_FRONT/camera_info"/>
    <remap from="~/input/topic_img_fr/camera_info" to="/nuscenes/CAM_FRONT_RIGHT/camera_info"/>
    <remap from="~/input/topic_img_bl/camera_info" to="/nuscenes/CAM_BACK_LEFT/camera_info"/>
    <remap from="~/input/topic_img_b/camera_info" to="/nuscenes/CAM_BACK/camera_info"/>
    <remap from="~/input/topic_img_br/camera_info" to="/nuscenes/CAM_BACK_RIGHT/camera_info"/>
  </node>
</launch>
XMLEOF
cat >"$OUT/inner/inner_run.sh" <<'SHEOF'
# inner_run.sh MODE RUNDIR PARAMFILE LEADIN RATE   (runs INSIDE the container; MODE tt | neg)
set -uo pipefail
MODE="$1"; RD="/ttaw_out/$2"; PARAM="$3"; LEADIN="$4"; RATE="${5:-1}"
mkdir -p "$RD" "$RD/ros_log"
export ROS_LOG_DIR="$RD/ros_log"
PKG_PREFIX="$(ros2 pkg prefix autoware_tensorrt_bevformer 2>&1 | tail -1)"
{
  echo "nvidia device nodes in the container: [$(ls /dev/nvidia* 2>/dev/null | tr '\n' ' ')]"
  echo "CUDA_VISIBLE_DEVICES: [${CUDA_VISIBLE_DEVICES-unset}]"
  echo "package prefix: $PKG_PREFIX"
  sha256sum "$PKG_PREFIX/lib/libautoware_tensorrt_bevformer.so" 2>&1
  echo "param file: $PARAM"
} >"$RD/env_check.txt"
python3 /ttaw_out/inner/recorder.py "$RD/objects.jsonl" "$RD/debug.jsonl" "$RD/bag_calib.json" >"$RD/recorder.log" 2>&1 &
REC=$!
ros2 launch /ttaw_out/inner/plumb.launch.xml "param_file:=$PARAM" >"$RD/node.log" 2>&1 &
NODE=$!
sleep 4
if [ "$LEADIN" != 1 ]; then
  # a bag without the lead-in: camera_info and the static TF first (the node subscribes to the images only after all six camera_info and the static LIDAR_TOP transform are in)
  ros2 bag play /ttaw_bag --disable-keyboard-controls --clock 100 --topics /tf_static /nuscenes/CAM_FRONT/camera_info /nuscenes/CAM_FRONT_LEFT/camera_info /nuscenes/CAM_FRONT_RIGHT/camera_info /nuscenes/CAM_BACK/camera_info /nuscenes/CAM_BACK_LEFT/camera_info /nuscenes/CAM_BACK_RIGHT/camera_info >"$RD/prime.log" 2>&1
  sleep 12
fi
if [ "$MODE" = neg ]; then
  timeout -s INT 30 ros2 bag play /ttaw_bag --disable-keyboard-controls --clock 100 >"$RD/bag_play.log" 2>&1
else
  ros2 bag play /ttaw_bag --disable-keyboard-controls --clock 100 -r "$RATE" >"$RD/bag_play.log" 2>&1
  echo "bag play exit code $?" >>"$RD/bag_play.log"
  if [ "$RATE" = 1 ]; then sleep 5; else sleep 30; fi   # a slowed-down replay is a CPU model: the last frame may still be in the server
fi
ros2 topic info /tensorrt_bevformer/output_boxes --verbose >"$RD/qos_output.txt" 2>&1 || true
# the node process: by its executable path (no pgrep -f: it would match this very shell)
{
  for p in $(ps -eo pid,args | awk '/lib\/autoware_tensorrt_bevformer\/autoware_tensorrt_bevformer_node/ && !/awk|bash/ {print $1}'); do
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

# ---- the server (one fresh container per run: the real app's stream state and the stub's record start empty) ------------------------------------------------
start_server() {   # start_server LABEL   (sets URL)
  local label="$1"
  case "$SERVER" in
    stub|stdlib)
      docker rm -f "$FAKE" >/dev/null 2>&1 || true
      docker network inspect ttaw >/dev/null 2>&1 || docker network create ttaw >/dev/null
      if [ "$SERVER" = stub ]; then
        mkdir -p "$OUT/server_record_$label"
        MODEL_ARGS=(); HF_MOUNT=()
        if [ "$REFERENCE" = 1 ]; then
          MODEL_ARGS=(--model reference); HF_MOUNT=(-v "${HF_HOME:-$HOME/.cache/huggingface}:/hf:ro")
          log "the model behind the app is the package's fp32 CPU reference network (REAL boxes, about 10 s per frame; the replay runs at ${RATE_TT}x)"
        fi
        log "starting $FAKE for run $label: the real server app of the TT package (image $IMAGE_PY, its own code, no --device) with the host-only stand-in for the model, device time $DELAY ms"
        docker run -d --name "$FAKE" --network ttaw --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v "$SD:/ttaw_scripts:ro" -v "$OUT/server_record_$label:/ttaw_record" "${HF_MOUNT[@]}" "$IMAGE_PY" \
          /ttaw_scripts/bevformer_stub_server.py --port 20000 --delay-ms "$DELAY" --record /ttaw_record --sca-capacity "$SCA" "${MODEL_ARGS[@]}" >/dev/null || die "could not start the stub server"
        PYEXEC=(docker exec "$FAKE" python3)
      else
        TESTDIR="$PKG_SRC/test"
        [ -f "$TESTDIR/fake_bevformer_server.py" ] || die "$TESTDIR/fake_bevformer_server.py missing"
        log "starting $FAKE for run $label: the stdlib fake of the package tests, device time $DELAY ms"
        "$SD/run.sh" --detach --name "$FAKE" --no-gpu --ws "$WS" -v "$TESTDIR:/ttaw_bevformer_test:ro" -- \
          python3 -I -B /ttaw_bevformer_test/fake_bevformer_server.py --host 0.0.0.0 --port 20000 --ctl-port 20001 --service-ms "$DELAY" >/dev/null || die "could not start the stdlib fake"
        PYEXEC=("$SD/run.sh" --name "$FAKE" --exec -- python3)
      fi
      FAKE_STARTED=1
      local ready=0
      for _ in $(seq 1 $([ "$REFERENCE" = 1 ] && echo 1200 || echo 240)); do
        if "${PYEXEC[@]}" -c "import json, urllib.request, sys; h = json.loads(urllib.request.urlopen('http://127.0.0.1:20000/health', timeout=2).read()); sys.exit(0 if h.get('status') == 'ok' else 1)" 2>/dev/null; then ready=1; break; fi
        sleep 0.5
      done
      [ "$ready" = 1 ] || { docker logs "$FAKE" 2>&1 | tail -20; die "the fake server did not become healthy"; }
      URL="http://$FAKE:20000" ;;
    http://*|https://*) URL="$SERVER" ;;
    *) die "--server stub|stdlib|URL" ;;
  esac
  log "server for run $label: $URL"
}

collect_evidence() {   # collect_evidence LABEL
  local label="$1"
  {
    echo "server $URL ($SERVER), run $label"
    if [ "$SERVER" = stub ]; then
      docker logs "$FAKE" 2>&1 | grep -c 'POST /predict HTTP/1.1" 200' | sed 's/^/POST \/predict 200 lines in the server log: /'
      docker logs "$FAKE" 2>&1 | grep -c 'POST /predict' | sed 's/^/POST \/predict lines in all: /'
      docker logs "$FAKE" 2>&1 | grep -c -e '" 4[0-9][0-9] ' -e '" 5[0-9][0-9] ' | sed 's/^/4xx or 5xx lines: /'
    elif [ "$SERVER" = stdlib ]; then
      "${PYEXEC[@]}" -c "import json, urllib.request; print(urllib.request.urlopen('http://127.0.0.1:20001/stats', timeout=3).read().decode())" >"$OUT/server_stats_$label.json" 2>&1
      python3 -I -c "import json, sys; s = json.load(open(sys.argv[1])); print('predict_count', s['predict_count'], 'connections', s['connections'], 'streams', s['streams'])" "$OUT/server_stats_$label.json" 2>&1
    else
      echo "(a real server: its container log is read by the caller)"
    fi
  } >"$OUT/server_evidence_$label.txt" 2>&1
}

STOCK_IN_CONTAINER="/ws/install/autoware_tensorrt_bevformer/share/autoware_tensorrt_bevformer/config/bevformer.param.yaml"   # the installed copy of the stock file (identical to the image's: bevformer_abi_check.sh)

run_container() {   # run_container NAME WS MODE RUNDIR PARAM RATE
  local name="$1" ws="$2" mode="$3" rd="$4" param="$5" rate="$6"
  "$SD/run.sh" --no-gpu --rm --name "$name" --ws "$ws" -e CUDA_VISIBLE_DEVICES= -v "$OUT:/ttaw_out" -v "$BAG:/ttaw_bag:ro" -- bash /ttaw_out/inner/inner_run.sh "$mode" "$rd" "$param" "$LEADIN" "$rate" >"$OUT/$rd.console" 2>&1
}

# ---- 1. the TT runs: the RATE run (no dump, 2 Hz) and the PARITY run (the stock host path runs on the CPU too, at half the rate so that no set is dropped) ----------------------------
RUNS=(tt); [ "$PARITY" != 1 ] || { [ "$REFERENCE" = 1 ] && RUNS=(tt_parity) || RUNS=(tt tt_parity); }
RUNS_SPEC=""
for label in "${RUNS[@]}"; do
  par=0; rate="$RATE_TT"; [ "$label" != tt_parity ] || { par=1; rate="$RATE_PARITY"; }
  start_server "$label"
  TT_ARGS=(--server-url "$URL" --timeout-ms "$TIMEOUT")
  [ -z "$FORMAT" ] || TT_ARGS+=(--image-format "$FORMAT")
  [ -z "$WARMUP_TIMEOUT" ] || TT_ARGS+=(--warmup-timeout-ms "$WARMUP_TIMEOUT")
  [ -z "$REFSRC" ] || TT_ARGS+=(--ref-time-source "$REFSRC")
  [ "$par" != 1 ] || TT_ARGS+=(--parity-dump-dir "/ttaw_out/${label}_parity" --parity-dump-tensor-frames 2)
  python3 "$SD/make_tt_bevformer_param.py" --src "$STOCK_PARAM" --dst "$OUT/$label.param.yaml" "${TT_ARGS[@]}" >"$OUT/make_param_$label.txt" 2>&1 || { cat "$OUT/make_param_$label.txt"; die "make_tt_bevformer_param.py failed"; }
  cat "$OUT/make_param_$label.txt"
  log "TT run $label: patched node, backend tt, sim time, --no-gpu container, bag $(basename "$BAG") (lead-in in the bag: $LEADIN), parity dump: $par, replay rate ${rate}x"
  run_container "ttaw-p3d-plumb-$label" "$WS" tt "$label" "/ttaw_out/$label.param.yaml" "$rate"
  rc=$?
  log "TT run $label container exit code $rc"
  collect_evidence "$label"
  RUNS_SPEC="${RUNS_SPEC:+$RUNS_SPEC,}$label:$rc:$par:$rate"
done

# ---- 3. negative control -------------------------------------------------------------------------------------------------------------------
if [ "$NEG" = 1 ]; then
  log "negative control: the stock node, default backend, --no-gpu container"
  run_container ttaw-p3d-plumb-neg "$WS" neg neg "$STOCK_IN_CONTAINER" 1
fi

# ---- the verdict ---------------------------------------------------------------------------------------------------------------------------
cat >"$OUT/run_args.txt" <<ARGS
SERVER=$SERVER
NEG=$NEG
FRAMES=$FRAMES
RUNS_SPEC="$RUNS_SPEC"
others="$others"
FORMAT="${FORMAT:-jpeg}"
ARGS
run_verdict | tee "$OUT/verdict.txt"
exit "${PIPESTATUS[0]}"
