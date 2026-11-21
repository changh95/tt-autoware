#!/usr/bin/env bash
# yolox_node_plumbing.sh - chip-free end-to-end plumbing test of the YOLOX node with backend tt (Phase 3b; mirror of cp_node_plumbing.sh).
#
# What it shows: the node of the patched autoware_tensorrt_yolox (aw_ws_tt, patch 0003), started with the parameter file made by make_tt_yolox_param.py, in a container WITHOUT a GPU
# (run.sh --no-gpu, CUDA_VISIBLE_DEVICES empty), fed by a YOLOX camera bag through ros2 bag play on wall time, talks to a server and publishes the same topics and message types as the
# TensorRT node at the input rate; compare_yolox.py then checks the FORMAT identity against a TensorRT replay of the same bag (the GPU, no chip). The server is, by default,
#   stub    the REAL server application of the TT image (tt_yolox.server.app, FastAPI + pydantic: the real request validation and size limits) with the package's StubModel instead of
#           the device (yolox_stub_server.py in the TT image started WITHOUT --device); its boxes are synthetic: NO accuracy statement is made from this run
#   stdlib  the Python fake of the package tests (test/fake_yolox_server.py, standard library only)
#   URL     a running server as seen from the container network (the real one in the chip window: http://tt-model-yolox-p150-clip6:20000)
# A negative control starts the same node with the DEFAULT backend in a --no-gpu container: it must refuse ("GPU 0 does not exist or is not suitable"), so the TT run did not pass for
# lack of a CUDA call in the container.
#
# USAGE   source scripts/env.sh; scripts/autoware/yolox_node_plumbing.sh [options]
#   --bag DIR          input bag (default $TTAW_HOME/data/bags/pandaset_019_yolox_front; mounted read-only)
#   --server stub|stdlib|URL   (default stub)
#   --trt-run DIR      a finished TensorRT replay of the same bag (replay_yolox.sh output directory) used as the format reference; default: run one now (GPU, a minute)
#   --delay-ms N       device time the stub / stdlib fake emulates per request (default 35: about the card's served total)
#   --timeout-ms N     tt.request_timeout_ms of the node (default: the node's 100 ms)
#   --image-format jpeg|npy   tt.image_format (default jpeg); npy needs --rate 0.2 --timeout-ms 500 on a real server
#   --rate R           bag play rate (default 1.0)
#   --out DIR          output directory (default $TTAW_HOME/logs/phase3b/plumbing/<UTC>_<label>)
#   --label L          part of the default output directory name
#   --no-negative-control   skip the TensorRT-backend control
#   --keep             leave the fake server container running
# Containers: ttaw-p3b-fakeapp (fake server, TT image or Autoware image) and the replay containers of replay_yolox.sh (ttaw-p3b-plumb-*). Chip-free; it runs next to the owner's
# ttaw-aw-viz (a recorded deviation: TTAW_SIM_ALLOW_OTHER_STACKS=1 is set for the replays). Exit codes: 0 all checks passed, 1 a check failed, 2 usage / environment.
# Result files in the output directory: verdict.txt, verdict.json, trt/ and tt/ (replay_yolox.sh outputs), compare/ (compare_yolox.py), server_evidence.txt, negative_control.log.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
BAG="$TTAW_HOME/data/bags/pandaset_019_yolox_front"; SERVER=stub; TRT_RUN=""; DELAY=35; TIMEOUT=""; FORMAT=""; RATE=1.0; OUT=""; LABEL=""; NEG=1; KEEP=0
FAKE=ttaw-p3b-fakeapp; IMAGE_TT="tt-model/yolox-p150:a4a43cce1dfa"
die() { echo "yolox_node_plumbing.sh: $*" >&2; exit 2; }
log() { echo "[yolox_node_plumbing $(date -u +%T)] $*"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --bag) BAG="${2:?}"; shift 2 ;;
    --server) SERVER="${2:?}"; shift 2 ;;
    --trt-run) TRT_RUN="${2:?}"; shift 2 ;;
    --delay-ms) DELAY="${2:?}"; shift 2 ;;
    --timeout-ms) TIMEOUT="${2:?}"; shift 2 ;;
    --image-format) FORMAT="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --no-negative-control) NEG=0; shift ;;
    --keep) KEEP=1; shift ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done
[ -f "$BAG/metadata.yaml" ] || die "no bag at $BAG (scripts/autoware/pandaset_to_bag.py --track yolox ...)"
[ -d "$TTAW_HOME/aw_ws_tt/install/autoware_tensorrt_yolox" ] || die "the patched package is not installed in aw_ws_tt: scripts/autoware/build_yolox_node.sh"
[ -z "$TRT_RUN" ] || [ -f "$TRT_RUN/replay_bag/metadata.yaml" ] || die "--trt-run $TRT_RUN is not a replay output directory"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/phase3b/plumbing/$(date -u +%Y%m%dT%H%M%SZ)_${LABEL:-plumbing}"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "$OUT exists and is not empty"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd -P)"
export TTAW_AW_QUIET=1 TTAW_SIM_ALLOW_OTHER_STACKS=1
FAKE_STARTED=0
cleanup() { if [ "$KEEP" = 0 ] && [ "$FAKE_STARTED" = 1 ]; then docker rm -f "$FAKE" >/dev/null 2>&1 || true; fi; }
trap cleanup EXIT
others="$(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)"

# ---- the server ---------------------------------------------------------------------------------------------------------------------
case "$SERVER" in
  stub|stdlib)
    docker rm -f "$FAKE" >/dev/null 2>&1 || true
    docker network inspect ttaw >/dev/null 2>&1 || docker network create ttaw >/dev/null
    if [ "$SERVER" = stub ]; then
      log "starting $FAKE: the real server app of $IMAGE_TT with the StubModel (no --device), device time $DELAY ms"
      docker run -d --name "$FAKE" --network ttaw --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v "$SD:/ttaw_scripts:ro" "$IMAGE_TT" \
        /ttaw_scripts/yolox_stub_server.py --port 20000 --delay-ms "$DELAY" >/dev/null || die "could not start the stub server"
      PYEXEC=(docker exec "$FAKE" python3)
    else
      TESTDIR="$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/perception/autoware_tensorrt_yolox/test"
      [ -f "$TESTDIR/fake_yolox_server.py" ] || die "$TESTDIR/fake_yolox_server.py missing (overlay_sync.sh apply)"
      log "starting $FAKE: the stdlib fake of the package tests, device time $DELAY ms"
      "$SD/run.sh" --detach --name "$FAKE" --no-gpu --ws "$TTAW_HOME/aw_ws_tt" -v "$TESTDIR:/ttaw_yolox_test:ro" -- \
        python3 -I -B /ttaw_yolox_test/fake_yolox_server.py --host 0.0.0.0 --port 20000 --ctl-port 20001 --service-ms "$DELAY" >/dev/null || die "could not start the stdlib fake"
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

# ---- the TensorRT reference of the format check (GPU, no chip) ----------------------------------------------------------------------------
if [ -z "$TRT_RUN" ]; then
  log "TensorRT replay of $BAG (GPU)"
  "$SD/replay_yolox.sh" "$BAG" --backend tensorrt --name ttaw-p3b-plumb-trt --out "$OUT/trt" >"$OUT/trt_console.txt" 2>&1 || log "NOTE: the TensorRT replay exited $?; see $OUT/trt_console.txt"
  TRT_RUN="$OUT/trt"
else
  ln -s "$(readlink -f "$TRT_RUN")" "$OUT/trt"
fi

# ---- the TT replay -------------------------------------------------------------------------------------------------------------------------
TT_ARGS=(--backend tt --tt-url "$URL" --name ttaw-p3b-plumb-tt --out "$OUT/tt" --rate "$RATE" --param-ref "$TRT_RUN")
[ -z "$TIMEOUT" ] || TT_ARGS+=(--tt-timeout-ms "$TIMEOUT")
[ -z "$FORMAT" ] || TT_ARGS+=(--tt-image-format "$FORMAT")
log "TT replay (--no-gpu container, backend tt)"
"$SD/replay_yolox.sh" "$BAG" "${TT_ARGS[@]}" >"$OUT/tt_console.txt" 2>&1
TT_RC=$?
log "TT replay exit code $TT_RC"
log "comparing the TT replay with the TensorRT replay (format identity; the content of a stub is synthetic)"
"$SD/replay_yolox.sh" --compare --name ttaw-p3b-plumb-cmp --out "$OUT/compare" --run trt="$TRT_RUN" --run tt="$OUT/tt" --pair tt:trt:cross >"$OUT/compare_console.txt" 2>&1 || log "NOTE: compare exited $?"
# ---- server-side evidence ------------------------------------------------------------------------------------------------------------------
{
  echo "server $URL ($SERVER)"
  if [ "$SERVER" = stub ]; then
    docker logs "$FAKE" 2>&1 | grep -c 'POST /predict HTTP/1.1" 200' | sed 's/^/POST \/predict 200 lines in the server log: /'
    docker logs "$FAKE" 2>&1 | grep -c 'POST /predict' | sed 's/^/POST \/predict lines in all: /'
    docker logs "$FAKE" 2>&1 | grep -c -e '" 4[0-9][0-9] ' -e '" 5[0-9][0-9] ' | sed 's/^/4xx or 5xx lines: /'
  elif [ "$SERVER" = stdlib ]; then
    "$SD/run.sh" --name "$FAKE" --exec -- python3 -c "import json, urllib.request; s = json.loads(urllib.request.urlopen('http://127.0.0.1:20001/stats', timeout=3).read()); print('predict_count', s['predict_count'], 'connections', s['connections']); print('formats', sorted({r['kind'] for r in s['requests']}), 'sizes', sorted({(r['width'], r['height']) for r in s['requests']}), 'params', s['requests'][0]['params'] if s['requests'] else None)" 2>&1
  else
    echo "(a real server: its container log is read by the caller)"
  fi
} >"$OUT/server_evidence.txt" 2>&1
# ---- negative control: the default backend in a container without a GPU -----------------------------------------------------------------
if [ "$NEG" = 1 ]; then
  log "negative control: the stock node, default backend, --no-gpu container"
  "$SD/run.sh" --no-gpu --rm --name ttaw-p3b-plumb-neg --ws "$TTAW_HOME/aw_ws_tt" -e CUDA_VISIBLE_DEVICES= -e ROS_LOG_DIR=/ttaw_out/ros_log -v "$SD:/ttaw_scripts:ro" -v "$OUT:/ttaw_out" -- bash -c \
    'timeout -s INT 40 ros2 launch /ttaw_scripts/replay_yolox.launch.xml yolox_param_path:=$(ros2 pkg prefix --share autoware_tensorrt_yolox)/config/yolox_s_plus_opt.param.yaml > /ttaw_out/negative_control.log 2>&1; echo "exit code $?" >> /ttaw_out/negative_control.log' >/dev/null 2>&1
fi

# ---- the verdict -----------------------------------------------------------------------------------------------------------------------
python3 -I - "$OUT" "$TT_RC" "$SERVER" "$NEG" "$DELAY" "${others:-}" <<'PY'
import json, os, re, sys
out, tt_rc, server, neg, delay, others = sys.argv[1:7]
rows = []
def check(ok, what, detail=""):
    rows.append({"ok": bool(ok), "check": what, "detail": detail})
    print(("PASS " if ok else "FAIL ") + what + ("  [%s]" % detail if detail else ""))
def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None
def read(p):
    try:
        return open(p, errors="replace").read()
    except OSError:
        return ""
meta = load(out + "/tt/replay_meta.json") or {}
trt = load(out + "/trt/replay_meta.json") or {}
cmp_ = load(out + "/compare/compare.json") or {}
env = read(out + "/tt/env_check.txt")
check(tt_rc == "0", "the TT replay ran to the end (replay_yolox_inside.sh exit code 0)", "exit %s" % tt_rc)
check("nvidia device nodes in the container: []" in env and "CUDA_VISIBLE_DEVICES: []" in env, "GPU hidden: no /dev/nvidia* in the TT container, CUDA_VISIBLE_DEVICES set and empty", env.replace("\n", " | ")[:200])
n_in = meta.get("frames_in", 0)
check(n_in > 0 and meta.get("objects_out") == n_in and meta.get("masks_out") == n_in, "frames in = objects out = masks out", "%s / %s / %s" % (n_in, meta.get("objects_out"), meta.get("masks_out")))
c = meta.get("node_log_counts") or {}
bad = {k: c.get(k) for k in ("error", "process_died", "cuda_error", "traceback", "detection_failed", "inference_failed", "no_reply", "to_down", "probation_failed", "gpu_not_found") if c.get(k)}
check(meta and not bad, "node log: no ERROR, process death, CUDA error, failed detection, client failure or Down transition", json.dumps(bad) if bad else "all zero")
log = read(out + "/tt/node.log")
check("backend tt: inference on" in log, "the node reports backend tt and its server URL", (re.search(r"backend tt: [^\n]*", log) or [""])[0][:160])
check("Unknown -> Up" in log, "the first request brought the client Up", "")
pc = read(out + "/tt/param_check.txt")
check("as requested (tt)" in pc, "the effective parameters say backend tt, server_url as given", pc.splitlines()[0][:160] if pc else "")
runs = cmp_.get("runs", {})
pairs = cmp_.get("pairs", [])
p = pairs[0] if pairs else None
check(p is not None and p["frames_paired"] == n_in and p["a_only"] == 0 and p["b_only"] == 0, "every output stamp is an input stamp (TT and TRT paired frame for frame)", "paired %s, only TRT %s, only TT %s" % (p and p["frames_paired"], p and p["a_only"], p and p["b_only"]))
check(runs.get("tt", {}).get("duplicate_stamps_dropped") == 0 and runs.get("tt", {}).get("masks_without_objects_message") == 0, "no duplicate stamps, every mask has its objects message")
check(p is not None and p["format"]["identical"], "FORMAT IDENTICAL to the TensorRT node (types, frame_id, offered and publisher QoS, populated fields, mask geometry and RLE, label sets, debug topics)", "%s mismatches: %s" % (p and p["format"]["n_mismatches"], p and [m["what"] for m in p["format"]["mismatches"][:4]]))
if p:
    check(set(p["format"]["extra_debug_topics_in_b"]) == {"tt/roundtrip_ms", "tt/server_total_ms", "tt/request_bytes"}, "the three debug/tt/* topics exist next to the three stock ones", str(p["format"]["extra_debug_topics_in_b"]))
rp = runs.get("tt", {}).get("receive_period") or {}
rin = None
check(rp.get("period_ms_p99") is not None and rp["period_ms_p99"] <= 120.0, "TT output period p99 <= 120 ms at 10 Hz (an observation of this rehearsal: the node's own cost plus the fake's %s ms)" % delay, "p99 %s ms, mean rate %s Hz, max %s ms" % (rp.get("period_ms_p99"), rp.get("mean_rate_hz"), rp.get("period_ms_max")))
ev = read(out + "/server_evidence.txt")
wm = re.search(r"warmup requests: (\d+)", read(out + "/tt/warmup.txt"))
warm = int(wm.group(1)) if wm else 0
check(warm == 0 or "request %d:" % warm in read(out + "/tt/warmup.txt"), "the server was warmed before the node started (%d requests)" % warm, read(out + "/tt/warmup.txt").replace("\n", " | ")[:200])
if server == "stub":
    m = re.search(r"POST /predict 200 lines in the server log: (\d+)", ev)
    check(m and int(m.group(1)) == n_in + warm, "the real server app answered one request per frame (plus the warm-up) with 200", ev.replace("\n", " | ")[:200])
elif server == "stdlib":
    m = re.search(r"predict_count (\d+)", ev)
    check(m and int(m.group(1)) == n_in + warm, "the fake received one request per frame (plus the warm-up)", ev.replace("\n", " | ")[:200])
if neg == "1":
    nc = read(out + "/negative_control.log")
    check("does not exist or is not suitable" in nc, "negative control: the stock node with the DEFAULT backend refuses in the --no-gpu container (GPU 0 does not exist or is not suitable)", (re.search(r"\[ERROR\][^\n]*", nc) or [""])[0][:160])
verdict = "ALL %d CHECKS PASSED" % len(rows) if all(r["ok"] for r in rows) else "%d OF %d CHECKS FAILED" % (sum(1 for r in rows if not r["ok"]), len(rows))
print(verdict)
open(out + "/verdict.txt", "w").write("\n".join(("PASS " if r["ok"] else "FAIL ") + r["check"] + ("  [%s]" % r["detail"] if r["detail"] else "") for r in rows) + "\n" + verdict + "\nother ttaw-aw-* containers running at start: " + (others or "none") + "\n")
json.dump({"verdict": verdict, "checks": rows, "other_stacks": others}, open(out + "/verdict.json", "w"), indent=1)
sys.exit(0 if all(r["ok"] for r in rows) else 1)
PY
exit $?
