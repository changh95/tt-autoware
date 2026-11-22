#!/usr/bin/env bash
# replay_bevdet_inside.sh - container side of the Phase 3c BEVDet replay: ONE ATTEMPT (node start, whole-bag replay, recording, node stop).
# Started by replay_bevdet.sh (docker exec), once per attempt; it is not meant to be run by hand. Mirror of replay_yolox_inside.sh for autoware_tensorrt_bevdet.
#
# Replays the WHOLE six-camera bag of pandaset_to_bag.py --track bevdet (no --start-offset: it would swallow the transient-local /tf_static, docs/phase3/bevdet-bag.md 7)
# into a STANDALONE node (replay_bevdet.launch.xml = the stock launch) and records the node's output. No simulator, no other node, no /clock, no use_sim_time: WALL time.
#
# USAGE (inside the container, ROS sourced; replay_bevdet.sh sets the mounts and the environment)
#   bash /ttaw_scripts/replay_bevdet_inside.sh --attempt-dir DIR --backend tensorrt|tt [--precision fp16|fp32] [--score-threshold X] [--param-file F] [--expect N]
#                                              [--rate 1.0] [--delay 3] [--settle 4] [--ready-regex RE] [--no-image-probe] [--negative-control] [--launch FILE] [--node-env K=V]
#   --attempt-dir  output directory of this attempt (read-write, must exist or be creatable), e.g. /ttaw_out/attempts/a1
#   --param-file   a ready parameter file (HOOK for backend tt: made by make_tt_bevdet_param.py); it is used as it is. Without it the stock
#                  config/bevdet.param.yaml is copied and only `precision` and `post_process_params.score_threshold` are set (when asked for)
#   --expect       outputs expected (default: front-camera images in the bag minus one, the ApproximateTime hold-back: 15 for the 16 key frames)
#   --ready-regex  the node log line that says the model is built (default 'Successfully created bevdet!'; for tt: 'bevdet tt: ready')
#   --node-env     K=V extra environment variable of the node process (repeatable), e.g. MALLOC_PERTURB_=1 (the heap-content experiment that makes the stock defect more frequent)
#   --negative-control  tensorrt backend in a container WITHOUT a GPU: the node is expected to fail on CUDA (the D6 negative control); no GPU rule check
# Mounts and environment it expects
#   /ttaw_scripts  this scripts directory (read-only)    /ttaw_in  the input bag directory (read-only)    /ttaw_out  output directory (read-write)
#   backend tensorrt: a GPU device in the container;  backend tt: NO /dev/nvidia* and CUDA_VISIBLE_DEVICES set and empty (refuses otherwise, exit 3)
# What it does, in order
#   1. checks the bag (the six image topics, number of key frames), the weights and, for tensorrt, that the engine of the precision EXISTS (an engine build takes 37 to 74 s
#      on the 5090, the bag's lead-in is 10 s: build engines beforehand, bevdet_trt_smoke.sh does) -> exit 2 otherwise
#   2. parameters (above), 3. starts the node (stdbuf -oL: the vendor's printf lines are timestamp-free but ordered) and waits for it in the node list
#   4. starts `ros2 bag record /bboxes` (wall storage time: the format compare_detections.py reads) and bevdet_recorder.py (bboxes.jsonl, images.jsonl with a receive time per
#      message) and waits until both are subscribed
#   5. plays the whole bag at --rate after --delay s (the node initialises from camera_info + TF during the 10 s lead-in, subscribes to the images only after that)
#   6. --settle s after the player ended (the last output is released by the last set), snapshot of the node log, effective parameters, QoS, then stops recorders and node
#      (SIGINT; the stock node aborts at SIGINT with `free(): invalid pointer`: recorded, not a result)
#   7. writes replay_meta.json (counts, exit codes, ready line found, lead-in slack, log counts)
# Exit codes: 0 done (outputs recorded), 2 usage / bad input / engine missing, 3 environment refused (GPU rule), 4 the node did not come up or died, 5 the recorder did not start,
#   6 nothing recorded on the output topic, 7 the player failed or timed out. EVERY exit after the environment check leaves a replay_meta.json (with "failed" on a failure).
#   The caller (replay_bevdet.sh) judges the outputs with bevdet_trt_guard.py and decides about a retry: this script never retries.
set -u
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="${TTAW_REPLAY_IN:-/ttaw_in}"
OUT=""; BACKEND=""; PREC="fp16"; THR=""; PARAM_FILE=""; EXPECT=""; RATE=1.0; DELAY=3; SETTLE=4; READY_RE=""; PROBE=1; NEG=0; LAUNCH="$SCRIPTS/replay_bevdet.launch.xml"; NODE_ENV=()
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
    --no-image-probe) PROBE=0; shift ;;
    --negative-control) NEG=1; shift ;;
    --launch) LAUNCH="${2:?}"; shift 2 ;;
    --node-env) NODE_ENV+=("${2:?}"); shift 2 ;;
    -h|--help) sed -n '2,/^set -u/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "replay_bevdet_inside.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
done
[ -n "$OUT" ] || { echo "replay_bevdet_inside.sh: --attempt-dir is required" >&2; exit 2; }
case "$BACKEND" in tensorrt|tt) ;; *) echo "replay_bevdet_inside.sh: --backend tensorrt|tt is required" >&2; exit 2 ;; esac
case "$PREC" in fp16|fp32) ;; *) echo "replay_bevdet_inside.sh: --precision fp16|fp32" >&2; exit 2 ;; esac
[ -n "$READY_RE" ] || { [ "$BACKEND" = tt ] && READY_RE='bevdet tt: ready' || READY_RE='Successfully created bevdet!'; }

P3C_NODE_PKG=autoware_tensorrt_bevdet
NODE=/tensorrt_bevdet
OBJ=/bboxes
CAMS=(CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT CAM_BACK_LEFT CAM_BACK CAM_BACK_RIGHT)
MODEL_DIR=/root/autoware_data/ml_models/tensorrt_bevdet
mkdir -p "$OUT"
log() { echo "[replay_bevdet_inside $(date -u +%H:%M:%S)] $*" | tee -a "$OUT/replay_bevdet_inside.log"; }
n_in=""; SUT_FAIL=0

# the node log line counts (key|pattern, grep -e patterns) of the file SRC -> $OUT/node_log_summary.txt
summarise() {
  local src="$1"
  cnt() { grep -c -e "$1" "$src" 2>/dev/null; }
  {
    echo "node log line counts at the end of the play, before the shutdown (backend $BACKEND); key  count:"
    while IFS='|' read -r key pat; do printf '  %-24s %s\n' "$key" "$(cnt "$pat")"; done <<'EOT'
error|\[ERROR\]
fatal|\[FATAL\]
warn|\[WARN\]
process_died|process has died
cuda_error|cudaError\|CUDA error\|GPUassert\|cudaErrorInsufficientDriver
traceback|Traceback
transform_lookup_failed|Transform lookup failed
detected_zero|Detected 0 objects
inference_lines|Inference   :
no_reply|no reply within
detection_failed|detection failed:
up_to_down|Up -> Down
to_down|-> Down
probation_failed|probation request failed
EOT
  } >"$OUT/node_log_summary.txt"
}
# replay_meta.json: N_IN N_OBJ N_MASK(unused 0) PLAY_RC [FAIL_RC FAIL_REASON SUT(0|1)]
write_meta() {
  python3 - "$OUT" "$BACKEND" "$PREC" "${THR:-}" "${1:-0}" "${2:-0}" "${3:--1}" "$RATE" "$DELAY" "${4:-}" "${5:-}" "${6:-0}" "${EXPECT:-}" "$NEG" "${READY_SEEN:-0}" <<'PY'
import json, os, re, sys
out, backend, prec, thr, n_in, n_obj, play_rc, rate, delay, f_rc, f_reason, f_sut, expect, neg, ready = sys.argv[1:16]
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
        "rate": float(rate), "play_delay_s": float(delay), "negative_control": neg == "1", "ready_line_seen": ready == "1", "node_log_counts": counts}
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
trap 'stopbg probe; stopbg rec; stopbg node' EXIT

# ---- 0. inputs and the GPU rule
[ -f "$IN/metadata.yaml" ] || fail 2 "no $IN/metadata.yaml (is the input bag directory mounted at /ttaw_in?)"
nv="$(ls /dev/nvidia* 2>/dev/null | paste -sd' ' -)"
{
  echo "backend: $BACKEND   precision: $PREC   score_threshold requested: ${THR:-node default}   negative control: $NEG"
  echo "nvidia device nodes in the container: [${nv}]"
  echo "CUDA_VISIBLE_DEVICES: [${CUDA_VISIBLE_DEVICES-unset}]"
  echo "scripts dir: $SCRIPTS"
  echo "package prefix: $(ros2 pkg prefix $P3C_NODE_PKG 2>&1 | tail -1)"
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
  grep -qF "Topic: /nuscenes/$c/image " "$OUT/input_bag_info.txt" || fail 2 "the input bag has no topic /nuscenes/$c/image (see $OUT/input_bag_info.txt): a --track bevdet bag is needed"
done
n_in="$(grep -F "Topic: /nuscenes/CAM_FRONT/image " "$OUT/input_bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2)"
dur="$(sed -n 's/^Duration: *\([0-9.]*\)s.*/\1/p' "$OUT/input_bag_info.txt" | head -1)"
[ -n "$EXPECT" ] || EXPECT=$((n_in - 1))
log "input bag: ${n_in:-?} key frames per camera, duration ${dur:-unknown} s; expected outputs $EXPECT (last set is held back by ApproximateTime)"
[ -f "$MODEL_DIR/bevdet_one_lt_d.onnx" ] || fail 2 "$MODEL_DIR/bevdet_one_lt_d.onnx missing (bevdet_trt_smoke.sh fetches the weights)"
if [ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ]; then
  [ -f "$MODEL_DIR/bevdet_one_lt_d.engine_${PREC}.engine" ] || fail 2 "no $PREC engine ($MODEL_DIR/bevdet_one_lt_d.engine_${PREC}.engine): the node would build it (37 to 74 s) and the bag's lead-in is 10 s; build it first (scripts/autoware/bevdet_trt_smoke.sh --precision $PREC)"
fi

# ---- 1. parameters
share="$(ros2 pkg prefix --share $P3C_NODE_PKG 2>/dev/null | tail -1)"
STOCK="$share/config/bevdet.param.yaml"
[ -f "$STOCK" ] || fail 2 "stock parameter file $STOCK not found"
if [ -n "$PARAM_FILE" ]; then
  [ -f "$PARAM_FILE" ] || fail 2 "--param-file $PARAM_FILE not found"
  cp "$PARAM_FILE" "$OUT/bevdet_param.yaml"
else
  cp "$STOCK" "$OUT/bevdet_param.yaml"
  if [ "$PREC" != fp16 ]; then
    [ "$(grep -c '^      precision: "fp16"' "$OUT/bevdet_param.yaml")" = 1 ] || fail 2 "the stock parameter file has no single 'precision: \"fp16\"' line: the file layout changed"
    sed -i 's/^      precision: "fp16"/      precision: "'"$PREC"'"/' "$OUT/bevdet_param.yaml"
  fi
  if [ -n "$THR" ]; then
    [ "$(grep -c '^        score_threshold: 0.2$' "$OUT/bevdet_param.yaml")" = 1 ] || fail 2 "the stock parameter file has no single 'score_threshold: 0.2' line: the file layout changed"
    sed -i 's/^        score_threshold: 0.2$/        score_threshold: '"$THR"'/' "$OUT/bevdet_param.yaml"
  fi
fi
diff "$STOCK" "$OUT/bevdet_param.yaml" >"$OUT/param_diff_vs_stock.txt" 2>&1; log "parameter file differs from the stock one in $(grep -c '^[<>]' "$OUT/param_diff_vs_stock.txt") lines (param_diff_vs_stock.txt)"

# ---- 2. the standalone node (wall time: no use_sim_time)
setsid -f bash -c "echo \$\$ > $OUT/node.pid; exec env ${NODE_ENV[*]:-} stdbuf -oL -eL ros2 launch $LAUNCH bevdet_param_path:=$OUT/bevdet_param.yaml > $OUT/node.log 2>&1 < /dev/null"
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
log "node up after $((SECONDS - t0)) s (it now waits for camera_info and TF from the bag)"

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
sleep 1.5      # discovery of the probe's image subscriptions before the player publishes
log "recorders up after $((SECONDS - t0)) s"

# ---- 4. play the whole bag (wall time, no --clock)
PLAY=(ros2 bag play "$IN" --disable-keyboard-controls --rate "$RATE" --delay "$DELAY")
limit="$(awk -v d="${dur:-600}" -v r="$RATE" -v dl="$DELAY" 'BEGIN { printf "%d", d / r + dl + 120 }')"
date -u +%FT%TZ >"$OUT/play_start_utc.txt"; date +%s.%N >"$OUT/play_start_wall.txt"
log "playing the whole bag $IN (duration ${dur:-unknown} s, rate $RATE, delay $DELAY s, limit $limit s, no /clock)"
timeout -s INT "$limit" "${PLAY[@]}" >"$OUT/play.log" 2>&1 &
PLAY_PID=$!
sleep "$(awk -v dl="$DELAY" 'BEGIN { printf "%.1f", dl + 12 / '"$RATE"' }')"   # past the lead-in: the node is initialised and subscribed to the images
if ! grep -q 'process has died' "$OUT/node.log" 2>/dev/null; then
  { for t in /nuscenes/CAM_FRONT/image /nuscenes/CAM_FRONT/camera_info $OBJ; do echo "=== ros2 topic info -v $t"; ros2 topic info -v "$t" 2>&1; done; echo "=== ros2 topic list -t"; ros2 topic list -t 2>&1; } >"$OUT/topic_info.txt" 2>&1
fi
wait "$PLAY_PID"
play_rc=$?
echo "play exit code $play_rc" >>"$OUT/play.log"
date -u +%FT%TZ >"$OUT/play_end_utc.txt"
log "play exit code $play_rc"
sleep "$SETTLE"

# ---- 5. snapshot BEFORE the shutdown (the stock node aborts at SIGINT), parameters, then stop
cp "$OUT/node.log" "$OUT/node_log_at_end_of_play.txt"
died_before=0; grep -q 'process has died' "$OUT/node_log_at_end_of_play.txt" && died_before=1
if [ "$died_before" = 0 ]; then
  timeout 20 ros2 param dump $NODE >"$OUT/bevdet_params_effective.yaml" 2>"$OUT/bevdet_params_effective.err"
  timeout 20 ros2 node info $NODE >"$OUT/node_info.txt" 2>&1
fi
stopbg probe
stopbg rec
READY_SEEN=0; grep -qE "$READY_RE" "$OUT/node_log_at_end_of_play.txt" && READY_SEEN=1
stopbg node
trap - EXIT
cp "$OUT/node.log" "$OUT/node_log_after_shutdown.txt"
grep -E 'munmap_chunk|free\(\)|invalid pointer|process has died|Segmentation|exit code' "$OUT/node_log_after_shutdown.txt" | cut -c1-200 >"$OUT/node_shutdown.txt" 2>/dev/null   # the stock node aborts at SIGINT: recorded, not a result
ros2 bag info "$OUT/replay_bag" >"$OUT/replay_bag_info.txt" 2>&1
nobj="$(grep -F "Topic: $OBJ " "$OUT/replay_bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2)"
summarise "$OUT/node_log_at_end_of_play.txt"
# the backend / precision / threshold that the node actually runs with (effective parameters)
{
  for k in "backend:" "precision:" "score_threshold:" "server_url:" "request_timeout_ms:" "image_format:" "jpeg_quality:" "stream_id:"; do grep -m1 -E "^ *${k}" "$OUT/bevdet_params_effective.yaml" 2>/dev/null; done
} >"$OUT/params_effective_key_lines.txt"
write_meta "${n_in:-0}" "${nobj:-0}" "$play_rc"
log "key frames ${n_in:-?}, outputs recorded on $OBJ: ${nobj:-0} (probe: $(grep -c . "$OUT/bboxes.jsonl" 2>/dev/null) lines), ready line seen: $READY_SEEN, node died before the end of the play: $died_before"
rc=0
[ "$died_before" = 0 ] || { SUT_FAIL=1; rc=4; }
[ "${nobj:-0}" -gt 0 ] || { [ "$rc" != 0 ] || rc=6; }
[ "$play_rc" = 0 ] || { log "WARNING: the player exit code was $play_rc (124 = timed out)"; [ "$rc" != 0 ] || rc=7; }
log "done (exit $rc)"
exit "$rc"
