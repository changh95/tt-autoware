#!/usr/bin/env bash
# replay_bevformer_inside.sh - container side of the Phase 3d BEVFormer replay: ONE ATTEMPT (node start, whole-bag replay on SIM TIME, recording, node stop).
# Started by replay_bevformer.sh (docker exec), once per attempt; it is not meant to be run by hand. Mirror of replay_bevdet_inside.sh for autoware_tensorrt_bevformer.
#
# Replays the WHOLE six-camera bag of pandaset_to_bag.py --track bevformer (no --start-offset: it would swallow the transient-local /tf_static) into a STANDALONE node
# (replay_bevformer.launch.xml = the stock launch + use_sim_time) and records the node's output. No simulator, no other node. SIM TIME: the node looks its transforms up at
# this->now(), so on wall time (2019 stamps in the bag) it publishes nothing; the player makes the clock (`ros2 bag play --clock 100`, the bag carries no /clock).
#
# USAGE (inside the container, ROS sourced; replay_bevformer.sh sets the mounts and the environment)
#   bash /ttaw_scripts/replay_bevformer_inside.sh --attempt-dir DIR --backend tensorrt|tt [--precision fp16|fp32] [--score-threshold X] [--param-file F] [--expect N]
#                                                 [--rate 1.0] [--delay 3] [--settle 4] [--ready-regex RE] [--ready-timeout S] [--no-image-probe] [--negative-control]
#                                                 [--launch FILE] [--node-env K=V] [--clock-hz 100] [--node-param K=V] [--record-debug]
#   --attempt-dir  output directory of this attempt (read-write), e.g. /ttaw_out/attempts/a1
#   --param-file   a ready parameter file (HOOK for backend tt: made by lane D); it is used as it is. Without it the stock config/bevformer.param.yaml is copied and only
#                  post_process_params.score_thre is set (when asked for); the precision goes through the launch argument
#   --expect       outputs expected (default: front-camera images in the bag minus one, the ApproximateTime hold-back: 15 for the 16 key frames)
#   --ready-regex  the node log line that says the node is up (default, BOTH backends: 'BEVFormer Node Initialization Complete'). The bag is played only after it:
#                  the engine load (fp32 0.6 s, fp16 0.35 s; a build would take 38 to 83 s and is refused: engines must exist) does not eat the bag's lead-in.
#                  NOT 'bevformer tt: ready' for tt (the former default, decision O5 of docs/phase3/bevformer-matrix.md): the patched node prints it only after its warm-up request, which it sends only after it
#                  has the six camera_info and the static TF, i.e. after the player has started the lead-in; waiting for it before the player starts is a deadlock (300 s, exit 4). With the default the warm-up
#                  happens inside the bag's 10 s lead-in; the log says at the end of the play whether `bevformer tt: ready` was logged. An explicit --ready-regex still wins
#   --ready-timeout  seconds to wait for it (default 300)
#   --node-env     K=V extra environment variable of the node process (repeatable), e.g. MALLOC_PERTURB_=1
#   --negative-control  tensorrt backend in a container WITHOUT a GPU: the node is expected to fail on CUDA (the GPU-free negative control); no GPU rule check
#   --node-param   K=V a top-level parameter of the PATCHED node (repeatable; only ref_time_source=now|front_stamp and backend=tensorrt|trt): inserted as a key right below `ros__parameters:` in
#                  the copy of the stock parameter file (not with --param-file, which is used as it is), and CHECKED on the running node with `ros2 param get` after the ready line: the prebuilt
#                  node does not declare these parameters and would ignore them silently, so a missing parameter ends the attempt with exit 3
#   --record-debug  (backend tt; default off = the behaviour before this option existed) also start bevformer_debug_recorder.py: the node's four per-request debug topics
#                  /tensorrt_bevformer/debug/tt/{encode_ms, roundtrip_ms, server_total_ms, request_bytes} -> debug.jsonl (receive wall time and the message stamp per value; join rule in the recorder's
#                  header: the k-th value belongs to the k-th output). Decision L12 of docs/phase3/bevformer-decisions.md. replay_meta.json then has `debug_topic_lines`
# Mounts and environment it expects
#   /ttaw_scripts  this scripts directory (read-only)    /ttaw_in  the input bag directory (read-only)    /ttaw_out  output directory (read-write)
#   backend tensorrt: a GPU device in the container;  backend tt: NO /dev/nvidia* and CUDA_VISIBLE_DEVICES set and empty (refuses otherwise, exit 3)
#   the package under test is whatever `ros2 pkg prefix autoware_tensorrt_bevformer` finds: the image's prebuilt one, or the patched one when the workspace mounted at /ws has it installed
# What it does, in order
#   1. checks the bag (the six image topics, the key frames), the ONNX and, for tensorrt, that the engine of the precision EXISTS -> exit 2 otherwise
#   2. parameters, 3. starts the node (stdbuf -oL) and waits for the ready line, then checks that use_sim_time is really true on the node and dumps the effective parameters
#   4. starts `ros2 bag record <output topic>` (wall storage time) and bevdet_recorder.py (reused: same message type; bboxes.jsonl, images.jsonl with a receive time per message) and waits
#      until both are subscribed
#   5. plays the whole bag at --rate after --delay s with --clock (sim time starts at the bag's first stamp; the lead-in and the static TF come first)
#   6. --settle s after the player ended (the last output is released by the last set), snapshot of the node log, QoS, then stops recorders and node
#      (SIGINT; the stock node ended with exit code -11 in 5 of 5 runs of the reconnaissance: recorded, not a result)
#   7. writes replay_meta.json (counts, exit codes, ready line found, lead-in slack, log counts)
# Exit codes: 0 done (outputs recorded), 2 usage / bad input / engine missing, 3 environment refused (GPU rule; a --node-param that the running node does not have), 4 the node did not come up or died, 5 the recorder did not start,
#   6 nothing recorded on the output topic, 7 the player failed or timed out, 8 use_sim_time is not true on the node. EVERY exit after the environment check leaves a replay_meta.json.
#   The caller (replay_bevformer.sh) judges the outputs with bevformer_trt_guard.py and decides about a retry: this script never retries.
set -u
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="${TTAW_REPLAY_IN:-/ttaw_in}"
OUT=""; BACKEND=""; PREC="fp16"; THR=""; PARAM_FILE=""; EXPECT=""; RATE=1.0; DELAY=3; SETTLE=4; READY_RE=""; READY_TO=300; PROBE=1; NEG=0; LAUNCH="$SCRIPTS/replay_bevformer.launch.xml"; NODE_ENV=(); CLOCK_HZ=100; NODE_PARAMS=(); RECORD_DEBUG=0; DBG_LINES=""
while [ $# -gt 0 ]; do
  case "$1" in
    --attempt-dir) OUT="${2:?}"; shift 2 ;;
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --precision) PREC="${2:?}"; shift 2 ;;
    --score-threshold) THR="${2:?}"; shift 2 ;;
    --param-file) PARAM_FILE="${2:?}"; shift 2 ;;
    --expect) EXPECT="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --delay) DELAY="${2:?}"; shift 2 ;;
    --settle) SETTLE="${2:?}"; shift 2 ;;
    --ready-regex) READY_RE="${2:?}"; shift 2 ;;
    --ready-timeout) READY_TO="${2:?}"; shift 2 ;;
    --clock-hz) CLOCK_HZ="${2:?}"; shift 2 ;;
    --no-image-probe) PROBE=0; shift ;;
    --negative-control) NEG=1; shift ;;
    --launch) LAUNCH="${2:?}"; shift 2 ;;
    --node-env) NODE_ENV+=("${2:?}"); shift 2 ;;
    --node-param) NODE_PARAMS+=("${2:?}"); shift 2 ;;
    --record-debug) RECORD_DEBUG=1; shift ;;
    -h|--help) sed -n '2,/^set -u/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "replay_bevformer_inside.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
done
[ -n "$OUT" ] || { echo "replay_bevformer_inside.sh: --attempt-dir is required" >&2; exit 2; }
case "$BACKEND" in tensorrt|tt) ;; *) echo "replay_bevformer_inside.sh: --backend tensorrt|tt is required" >&2; exit 2 ;; esac
case "$PREC" in fp16|fp32) ;; *) echo "replay_bevformer_inside.sh: --precision fp16|fp32" >&2; exit 2 ;; esac
for e in ${NODE_ENV[@]+"${NODE_ENV[@]}"}; do [[ "$e" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || { echo "replay_bevformer_inside.sh: --node-env wants K=V, got '$e'" >&2; exit 2; }; done
for kv in ${NODE_PARAMS[@]+"${NODE_PARAMS[@]}"}; do
  case "$kv" in
    ref_time_source=now|ref_time_source=front_stamp|backend=tensorrt|backend=trt) ;;
    *) echo "replay_bevformer_inside.sh: --node-param accepts only ref_time_source=now|front_stamp and backend=tensorrt|trt, got '$kv'" >&2; exit 2 ;;
  esac
done
[ ${#NODE_PARAMS[@]} -eq 0 ] || [ -z "$PARAM_FILE" ] || { echo "replay_bevformer_inside.sh: --node-param cannot be combined with --param-file (that file is used as it is)" >&2; exit 2; }
[ "$RECORD_DEBUG" = 0 ] || [ "$BACKEND" = tt ] || { echo "replay_bevformer_inside.sh: --record-debug needs --backend tt (the debug/tt topics exist only under the tt backend)" >&2; exit 2; }
[ -n "$READY_RE" ] || READY_RE='BEVFormer Node Initialization Complete'      # the same for both backends (decision O5: 'bevformer tt: ready' needs the player, see the header)

P3D_NODE_PKG=autoware_tensorrt_bevformer
NODE=/tensorrt_bevformer
OBJ=/tensorrt_bevformer/output_boxes
CAMS=(CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT CAM_BACK_LEFT CAM_BACK CAM_BACK_RIGHT)
MODEL_DIR=/root/autoware_data/ml_models/tensorrt_bevformer
case "$PREC" in fp16) ENGINE_NAME=bevformer_small.engine ;; fp32) ENGINE_NAME=bevformer_small_fp32.engine ;; esac
mkdir -p "$OUT"
log() { echo "[replay_bevformer_inside $(date -u +%H:%M:%S)] $*" | tee -a "$OUT/replay_bevformer_inside.log"; }
n_in=""; SUT_FAIL=0; READY_SEEN=0; READY_WALL=""

# the node log line counts (key|pattern, grep -e patterns) of the file SRC -> $OUT/node_log_summary.txt
summarise() {
  local src="$1"
  cnt() { grep -c -e "$1" "$src" 2>/dev/null; }
  {
    echo "node log line counts at the end of the play, before the shutdown (backend $BACKEND); key  count:"
    while IFS='|' read -r key pat; do printf '  %-26s %s\n' "$key" "$(cnt "$pat")"; done <<'EOT'
error|\[ERROR\]
fatal|\[FATAL\]
warn|\[WARN\]
process_died|process has died
cuda_error|cudaError\|CUDA error\|GPUassert\|cudaErrorInsufficientDriver\|CUDA initialization failure
traceback|Traceback
missing_world_base_link|Missing world->base_link transform
transform_lookup_failed|Transform lookup failed
detections_lines|Detections:
detections_zero|Detections: 0$
trt_engine_lines|TRT Engine :
inference_lines|Inference :
no_reply|no reply within
detection_failed|detection failed:
up_to_down|Up -> Down
to_down|-> Down
probation_failed|probation request failed
camera_data_missing|data not available
EOT
  } >"$OUT/node_log_summary.txt"
}
# replay_meta.json: N_IN N_OBJ PLAY_RC [FAIL_RC FAIL_REASON SUT(0|1)]
write_meta() {
  python3 - "$OUT" "$BACKEND" "$PREC" "${THR:-}" "${1:-0}" "${2:-0}" "${3:--1}" "$RATE" "$DELAY" "${4:-}" "${5:-}" "${6:-0}" "${EXPECT:-}" "$NEG" "${READY_SEEN:-0}" "${READY_WALL:-}" "${DBG_LINES:-}" <<'PY'
import json, os, re, sys
out, backend, prec, thr, n_in, n_obj, play_rc, rate, delay, f_rc, f_reason, f_sut, expect, neg, ready, ready_wall = sys.argv[1:17]
dbg_lines = sys.argv[17] if len(sys.argv) > 17 else ""
counts = None
p = out + "/node_log_summary.txt"
if os.path.isfile(p):
    counts = {}
    for line in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"^  (.+?)\s+(\d+)$", line.rstrip())
        if m:
            counts[m.group(1).strip()] = int(m.group(2))
meta = {"backend": backend, "precision": prec, "score_threshold_requested": float(thr) if thr else None, "frames_in": int(n_in) if n_in else None,
        "outputs_recorded": int(n_obj), "expected_outputs": int(expect) if expect else None, "play_exit_code": int(play_rc) if play_rc != "-1" else None,
        "rate": float(rate), "play_delay_s": float(delay), "negative_control": neg == "1", "ready_line_seen": ready == "1", "ready_wall": float(ready_wall) if ready_wall else None,
        "node_log_counts": counts}
for k in ("play_start_wall",):
    pth = os.path.join(out, k + ".txt")
    if os.path.isfile(pth):
        try:
            meta[k] = float(open(pth).read().strip())
        except ValueError:
            pass
if dbg_lines:
    meta["debug_topic_lines"] = int(dbg_lines)
if f_rc:
    meta["failed"] = {"rc": int(f_rc), "reason": f_reason, "sut": f_sut == "1"}
json.dump(meta, open(out + "/replay_meta.json", "w"), indent=1)
PY
}
fail() {
  local rc="$1"; shift
  log "FAILED ($rc): $*"
  if [ -f "$OUT/node.log" ]; then cp "$OUT/node.log" "$OUT/node_log_at_failure.txt"; summarise "$OUT/node_log_at_failure.txt"; fi
  write_meta "${n_in:-0}" 0 -1 "$rc" "$*" "$SUT_FAIL" 2>/dev/null
  exit "$rc"
}
fail_sut() { SUT_FAIL=1; fail "$@"; }

# a background process started with setsid -f: stop its process group with SIGINT, KILL after 40 s
stopbg() {
  local pid; pid="$(cat "$OUT/$1.pid" 2>/dev/null)" || return 0
  [ -n "$pid" ] || return 0
  kill -INT -"$pid" 2>/dev/null
  local i
  for i in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  log "$1 did not stop within 40 s: SIGKILL"
  kill -KILL -"$pid" 2>/dev/null
}
trap 'stopbg dbg; stopbg probe; stopbg rec; stopbg node' EXIT

# ---- 0. inputs and the GPU rule
[ -f "$IN/metadata.yaml" ] || fail 2 "no $IN/metadata.yaml (is the input bag directory mounted at /ttaw_in?)"
nv="$(ls /dev/nvidia* 2>/dev/null | paste -sd' ' -)"
{
  echo "backend: $BACKEND   precision: $PREC   score_thre requested: ${THR:-node default}   negative control: $NEG"
  echo "nvidia device nodes in the container: [${nv}]"
  echo "CUDA_VISIBLE_DEVICES: [${CUDA_VISIBLE_DEVICES-unset}]"
  echo "scripts dir: $SCRIPTS"
  echo "package prefix: $(ros2 pkg prefix $P3D_NODE_PKG 2>&1 | tail -1)"
  echo "launch file: $LAUNCH"
} >"$OUT/env_check.txt" 2>&1
if [ "$BACKEND" = tt ]; then
  [ -z "$nv" ] || fail 3 "backend tt but the container has GPU device nodes: $nv (the CUDA-free rule: start the container with --no-gpu)"
  [ "${CUDA_VISIBLE_DEVICES+set}" = set ] && [ -z "$CUDA_VISIBLE_DEVICES" ] || fail 3 "backend tt needs CUDA_VISIBLE_DEVICES set and empty (got '${CUDA_VISIBLE_DEVICES-unset}')"
elif [ "$NEG" = 1 ]; then
  [ -z "$nv" ] || fail 3 "--negative-control needs a container without GPU device nodes (got: $nv)"
else
  [ -n "$nv" ] || fail 3 "backend tensorrt but the container has no GPU device node (use --negative-control for the no-GPU control)"
fi
log "backend $BACKEND ($PREC); GPU device nodes [${nv}], CUDA_VISIBLE_DEVICES [${CUDA_VISIBLE_DEVICES-unset}]; input bag $IN; output $OUT"

ros2 bag info "$IN" >"$OUT/input_bag_info.txt" 2>&1
for c in "${CAMS[@]}"; do
  grep -qF "Topic: /nuscenes/$c/image " "$OUT/input_bag_info.txt" || fail 2 "the input bag has no topic /nuscenes/$c/image (see $OUT/input_bag_info.txt): a --track bevformer bag is needed"
done
grep -qF "Topic: /nuscenes/can_bus " "$OUT/input_bag_info.txt" || fail 2 "the input bag has no topic /nuscenes/can_bus (the node's 7th input)"
HAS_CLOCK=0; grep -qF "Topic: /clock " "$OUT/input_bag_info.txt" && HAS_CLOCK=1
n_in="$(grep -F "Topic: /nuscenes/CAM_FRONT/image " "$OUT/input_bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2)"
dur="$(sed -n 's/^Duration: *\([0-9.]*\)s.*/\1/p' "$OUT/input_bag_info.txt" | head -1)"
[ -n "$EXPECT" ] || EXPECT=$((n_in - 1))
log "input bag: ${n_in:-?} key frames per camera, duration ${dur:-unknown} s, /clock in the bag: $HAS_CLOCK; expected outputs $EXPECT (last set is held back by ApproximateTime)"
[ -f "$MODEL_DIR/bevformer_small.onnx" ] || fail 2 "$MODEL_DIR/bevformer_small.onnx missing (bevformer_export_onnx.sh makes it)"
if [ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ]; then
  [ -f "$MODEL_DIR/$ENGINE_NAME" ] || fail 2 "no $PREC engine ($MODEL_DIR/$ENGINE_NAME): the node would build it (38 to 83 s) inside the attempt; build it first (scripts/autoware/bevformer_trt_smoke.sh --precision $PREC)"
fi

# ---- 1. parameters
share="$(ros2 pkg prefix --share $P3D_NODE_PKG 2>/dev/null | tail -1)"
STOCK="$share/config/bevformer.param.yaml"
[ -f "$STOCK" ] || fail 2 "stock parameter file $STOCK not found"
if [ -n "$PARAM_FILE" ]; then
  [ -f "$PARAM_FILE" ] || fail 2 "--param-file $PARAM_FILE not found"
  cp "$PARAM_FILE" "$OUT/bevformer_param.yaml"
else
  cp "$STOCK" "$OUT/bevformer_param.yaml"
  if [ -n "$THR" ]; then
    [ "$(grep -c '^      score_thre: 0.2$' "$OUT/bevformer_param.yaml")" = 1 ] || fail 2 "the stock parameter file has no single 'score_thre: 0.2' line: the file layout changed"
    sed -i 's/^      score_thre: 0.2$/      score_thre: '"$THR"'/' "$OUT/bevformer_param.yaml"
  fi
  if [ ${#NODE_PARAMS[@]} -gt 0 ]; then
    [ "$(grep -c '^  ros__parameters:$' "$OUT/bevformer_param.yaml")" = 1 ] || fail 2 "the stock parameter file has no single '  ros__parameters:' line: cannot add --node-param"
    for kv in "${NODE_PARAMS[@]}"; do
      ! grep -q "^    ${kv%%=*}:" "$OUT/bevformer_param.yaml" || fail 2 "the stock parameter file already has the key ${kv%%=*}"
      sed -i "s/^  ros__parameters:\$/&\n    ${kv%%=*}: ${kv#*=}/" "$OUT/bevformer_param.yaml"    # a top-level key of ros__parameters (4 spaces), values are plain words
    done
  fi
fi
diff "$STOCK" "$OUT/bevformer_param.yaml" >"$OUT/param_diff_vs_stock.txt" 2>&1; log "parameter file differs from the stock one in $(grep -c '^[<>]' "$OUT/param_diff_vs_stock.txt") lines (param_diff_vs_stock.txt)"

# ---- 2. the standalone node (SIM time), then wait for the ready line
NODE_ENV_Q=""; for e in ${NODE_ENV[@]+"${NODE_ENV[@]}"}; do NODE_ENV_Q+="$(printf '%q' "$e") "; done      # each K=V shell-quoted for the bash -c below (not word-joined by IFS)
setsid -f bash -c "echo \$\$ > $OUT/node.pid; exec env ${NODE_ENV_Q}stdbuf -oL -eL ros2 launch $LAUNCH bevformer_param_path:=$OUT/bevformer_param.yaml precision:=$PREC > $OUT/node.log 2>&1 < /dev/null"
t0=$SECONDS; up=0
while [ $((SECONDS - t0)) -lt 60 ]; do
  pid="$(cat "$OUT/node.pid" 2>/dev/null)"
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then fail_sut 4 "the node launch process died (see $OUT/node.log)"; fi
  if grep -q 'process has died' "$OUT/node.log" 2>/dev/null; then fail_sut 4 "the node process died (see $OUT/node.log)"; fi
  nl="$(ros2 node list 2>/dev/null)"
  if grep -qx "$NODE" <<<"$nl"; then up=1; break; fi
  sleep 1
done
[ "$up" = 1 ] || fail_sut 4 "node $NODE is not in the node list after 60 s (see $OUT/node.log)"
log "node up after $((SECONDS - t0)) s; waiting for the ready line /$READY_RE/ (at most $READY_TO s)"
t0=$SECONDS; rdy=0
while [ $((SECONDS - t0)) -lt "$READY_TO" ]; do
  if grep -qE "$READY_RE" "$OUT/node.log" 2>/dev/null; then rdy=1; break; fi
  if grep -q 'process has died' "$OUT/node.log" 2>/dev/null; then fail_sut 4 "the node process died before it was ready (see $OUT/node.log)"; fi
  if grep -qE 'Failed to build engine|Failed to initialize TensorRT|Failed to initialize modules|createInferRuntime: Error' "$OUT/node.log" 2>/dev/null && [ "$NEG" = 0 ]; then
    [ "$BACKEND" = tensorrt ] && fail_sut 4 "the node reports an engine failure (see $OUT/node.log)"
  fi
  sleep 0.5
done
[ "$rdy" = 1 ] || fail_sut 4 "the ready line /$READY_RE/ did not appear within $READY_TO s (see $OUT/node.log)"
READY_SEEN=1; READY_WALL="$(date +%s.%N)"
log "ready after $((SECONDS - t0)) s"
# use_sim_time must be true on the node (the stock launch has no such argument: replay_bevformer.launch.xml sets it)
simt="$(timeout 20 ros2 param get $NODE use_sim_time 2>&1 | tail -1)"
echo "ros2 param get $NODE use_sim_time -> $simt" >>"$OUT/env_check.txt"
case "$simt" in *True*|*true*) ;; *) fail_sut 8 "use_sim_time is not true on the node ($simt): on wall time the node publishes nothing" ;; esac
# every --node-param must really be set on the running node: only the patched package declares ref_time_source and backend, the prebuilt node ignores an unknown key without a word
check_node_params() {
  local kv k v got bad=0
  for kv in ${NODE_PARAMS[@]+"${NODE_PARAMS[@]}"}; do
    k="${kv%%=*}"; v="${kv#*=}"
    got="$(timeout 20 ros2 param get $NODE "$k" 2>&1 | tail -1)"
    echo "ros2 param get $NODE $k -> $got" >>"$OUT/env_check.txt"
    [ "$got" = "String value is: $v" ] || { log "node parameter $k is '$got', wanted '$v'"; bad=1; }
  done
  return "$bad"
}
check_node_params || fail 3 "a --node-param is not set on the running node (see env_check.txt): the package under test is not the patched one, or the key was not read"

# ---- 3. recorders (wall-clock storage times)
setsid -f bash -c "echo \$\$ > $OUT/rec.pid; exec ros2 bag record -o $OUT/replay_bag $OBJ > $OUT/rec.log 2>&1 < /dev/null"
PROBE_ARGS=(--out-dir "$OUT" --objects-topic "$OBJ" --topic-prefix /nuscenes); [ "$PROBE" = 1 ] || PROBE_ARGS+=(--no-images)
setsid -f bash -c "echo \$\$ > $OUT/probe.pid; exec python3 $SCRIPTS/bevdet_recorder.py ${PROBE_ARGS[*]} > $OUT/probe.log 2>&1 < /dev/null"
t0=$SECONDS; rec_ok=0; probe_ok=0
while [ $((SECONDS - t0)) -lt 40 ]; do
  grep -qF "Subscribed to topic '$OBJ'" "$OUT/rec.log" 2>/dev/null && rec_ok=1
  grep -qF "bevdet_recorder: up" "$OUT/probe.log" 2>/dev/null && probe_ok=1
  [ "$rec_ok" = 1 ] && [ "$probe_ok" = 1 ] && break
  for r in rec probe; do pid="$(cat "$OUT/$r.pid" 2>/dev/null)"; [ -z "$pid" ] || kill -0 "$pid" 2>/dev/null || fail 5 "the $r recorder died (see $OUT/$r.log)"; done
  sleep 1
done
[ "$rec_ok" = 1 ] && [ "$probe_ok" = 1 ] || fail 5 "a recorder did not come up (rec $rec_ok, probe $probe_ok; see rec.log, probe.log)"
if [ "$RECORD_DEBUG" = 1 ]; then      # --record-debug: the node's per-request debug topics (decision L12); absent: nothing here runs
  setsid -f bash -c "echo \$\$ > $OUT/dbg.pid; exec python3 $SCRIPTS/bevformer_debug_recorder.py --out $OUT/debug.jsonl --node $NODE > $OUT/dbg.log 2>&1 < /dev/null"
  t1=$SECONDS; dbg_ok=0
  while [ $((SECONDS - t1)) -lt 40 ]; do
    grep -qF "bevformer_debug_recorder: up" "$OUT/dbg.log" 2>/dev/null && { dbg_ok=1; break; }
    pid="$(cat "$OUT/dbg.pid" 2>/dev/null)"; [ -z "$pid" ] || kill -0 "$pid" 2>/dev/null || fail 5 "the debug recorder died (see $OUT/dbg.log)"
    sleep 1
  done
  [ "$dbg_ok" = 1 ] || fail 5 "the debug recorder did not come up (see $OUT/dbg.log)"
fi
sleep 1.5      # discovery of the probe's image subscriptions before the player publishes
log "recorders up after $((SECONDS - t0)) s"

# ---- 4. play the whole bag (the player makes the clock: sim time)
PLAY=(ros2 bag play "$IN" --disable-keyboard-controls --rate "$RATE" --delay "$DELAY")
[ "$HAS_CLOCK" = 1 ] || PLAY+=(--clock "$CLOCK_HZ")
limit="$(awk -v d="${dur:-600}" -v r="$RATE" -v dl="$DELAY" 'BEGIN { printf "%d", d / r + dl + 120 }')"
date -u +%FT%TZ >"$OUT/play_start_utc.txt"; date +%s.%N >"$OUT/play_start_wall.txt"
log "playing the whole bag $IN (duration ${dur:-unknown} s, rate $RATE, delay $DELAY s, limit $limit s, ${PLAY[*]:6})"
timeout -s INT "$limit" "${PLAY[@]}" >"$OUT/play.log" 2>&1 &
PLAY_PID=$!
sleep "$(awk -v dl="$DELAY" 'BEGIN { printf "%.1f", dl + 14 / '"$RATE"' }')"   # past the lead-in: the node is initialised and subscribed to the images
if ! grep -q 'process has died' "$OUT/node.log" 2>/dev/null; then
  { for t in /nuscenes/CAM_FRONT/image /nuscenes/CAM_FRONT/camera_info /nuscenes/can_bus $OBJ; do echo "=== ros2 topic info -v $t"; ros2 topic info -v "$t" 2>&1; done; echo "=== ros2 topic list -t"; ros2 topic list -t 2>&1; } >"$OUT/topic_info.txt" 2>&1
fi
wait "$PLAY_PID"
play_rc=$?
echo "play exit code $play_rc" >>"$OUT/play.log"
date -u +%FT%TZ >"$OUT/play_end_utc.txt"
log "play exit code $play_rc"
sleep "$SETTLE"

# ---- 5. snapshot BEFORE the shutdown (the stock node may abort at SIGINT), parameters, then stop
cp "$OUT/node.log" "$OUT/node_log_at_end_of_play.txt"
died_before=0; grep -q 'process has died' "$OUT/node_log_at_end_of_play.txt" && died_before=1
if [ "$died_before" = 0 ]; then
  timeout 20 ros2 param dump $NODE >"$OUT/bevformer_params_effective.yaml" 2>"$OUT/bevformer_params_effective.err"
  timeout 20 ros2 node info $NODE >"$OUT/node_info.txt" 2>&1
fi
stopbg dbg
stopbg probe
stopbg rec
[ "$RECORD_DEBUG" = 0 ] || DBG_LINES="$(grep -c . "$OUT/debug.jsonl" 2>/dev/null || true)"
grep -qE "$READY_RE" "$OUT/node_log_at_end_of_play.txt" && READY_SEEN=1
if [ "$BACKEND" = tt ]; then      # the warm-up line is no longer waited for (decision O5): say whether it came
  if grep -qF 'bevformer tt: ready' "$OUT/node_log_at_end_of_play.txt"; then log "the tt warm-up line 'bevformer tt: ready' is in the node log at the end of the play"
  else log "WARNING: the tt warm-up line 'bevformer tt: ready' is NOT in the node log at the end of the play: the warm-up request did not finish (see node.log)"; fi
fi
stopbg node
trap - EXIT
cp "$OUT/node.log" "$OUT/node_log_after_shutdown.txt"
grep -E 'munmap_chunk|free\(\)|invalid pointer|process has died|Segmentation|exit code|finished cleanly' "$OUT/node_log_after_shutdown.txt" | cut -c1-200 >"$OUT/node_shutdown.txt" 2>/dev/null   # how the node ends after SIGINT: recorded, not a result
ros2 bag info "$OUT/replay_bag" >"$OUT/replay_bag_info.txt" 2>&1
nobj="$(grep -F "Topic: $OBJ " "$OUT/replay_bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2)"
summarise "$OUT/node_log_at_end_of_play.txt"
{
  for k in "use_sim_time:" "backend:" "ref_time_source:" "precision:" "score_thre:" "server_url:" "request_timeout_ms:" "image_format:" "jpeg_quality:" "stream_id:"; do grep -m1 -E "^ *${k}" "$OUT/bevformer_params_effective.yaml" 2>/dev/null; done
} >"$OUT/params_effective_key_lines.txt"
write_meta "${n_in:-0}" "${nobj:-0}" "$play_rc"
log "key frames ${n_in:-?}, outputs recorded on $OBJ: ${nobj:-0} (probe: $(grep -c . "$OUT/bboxes.jsonl" 2>/dev/null) lines), ready line seen: $READY_SEEN, node died before the end of the play: $died_before"
rc=0
[ "$died_before" = 0 ] || { SUT_FAIL=1; rc=4; }
[ "${nobj:-0}" -gt 0 ] || { [ "$rc" != 0 ] || rc=6; }
[ "$play_rc" = 0 ] || { log "WARNING: the player exit code was $play_rc (124 = timed out)"; [ "$rc" != 0 ] || rc=7; }
log "done (exit $rc)"
exit "$rc"
