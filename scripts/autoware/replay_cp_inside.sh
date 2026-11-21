#!/usr/bin/env bash
# replay_cp_inside.sh - container side of the Phase 3 CenterPoint replay. Started by replay_cp.sh (docker exec); it is not meant to be run by hand.
#
# Replays the INPUT topics of a recorded bag (PandaSet bag of the converter, or the recorded Autoware sample cloud bag) into a STANDALONE CenterPoint node
# (replay_cp.launch.xml) and records the node's outputs and timing topics, so that the detection lists of the TensorRT node and the TT node can be compared
# frame by frame (compare_detections.py). No simulator, no other node.
#
# USAGE (inside the container, ROS sourced; replay_cp.sh sets the mounts and the environment)
#   bash /ttaw_scripts/replay_cp_inside.sh --backend tensorrt|tt [--profile base|tiny] [--tt-url URL] [--tt-timeout-ms N] [--rate 1.0] [--delay 3]
#                                          [--load-timeout 240] [--param-ref FILE] [--launch FILE]
# Mounts and environment it expects
#   /ttaw_scripts  this scripts directory (read-only)    /ttaw_in  the input bag directory (read-only: metadata.yaml and the db3)
#   /ttaw_out      output directory (read-write; the node's ROS logs go to /ttaw_out/ros_log when replay_cp.sh sets ROS_LOG_DIR)
#   /ttaw_pref     optional, read-only: the output directory of an earlier replay (its centerpoint_params_effective.yaml is the parameter reference)
#   backend tensorrt: a GPU device in the container;  backend tt: NO /dev/nvidia* and CUDA_VISIBLE_DEVICES set and empty (refuses otherwise, exit 3)
# What it does, in order
#   1. checks the input bag (the three input topics present, number of clouds) and the model directory ($AUTOWARE_DATA/ml_models/lidar_centerpoint/<profile>
#      as /root/autoware_data/...: ml_package.param.yaml and detection_class_remapper.param.yaml; ONNX files for tensorrt)
#   2. parameters: the stock autoware_perception_config centerpoint_common.param.yaml becomes /ttaw_out/cp_common_param.yaml; for tt, make_tt_cp_param.py
#      (unchanged) adds backend: tt, tt.server_url and, with --tt-timeout-ms, tt.request_timeout_ms (otherwise the node default stays)
#   3. starts replay_cp.launch.xml (use_sim_time true) and waits until the node has finished its constructor (the output publisher exists: it is created after the
#      TensorRT engine loading / the TT client set-up) and is in the node list. The debug publishers are NOT waited for: the DebugPublisher creates its topics lazily at
#      the first published frame, and the recorder subscribes to them when they appear (the first sample of each debug topic is therefore not recorded)
#   4. dumps the node's effective parameters, checks that the backend really is the requested one, and compares them with the reference (param_check.txt:
#      every key equal except use_sim_time, backend, tt.* and the /clock QoS keys; reference = --param-ref, else this run IS the reference)
#   5. records, with ros2 bag record WITHOUT --use-sim-time (so the bag receive times are WALL times = the real output cadence), to /ttaw_out/replay_bag:
#      the objects topic, <node>/debug/{processing_time_ms,cyclic_time_ms,pipeline_latency_ms} (tt: also tt/roundtrip_ms, tt/server_total_ms,
#      tt/request_bytes, tt/num_points) and /diagnostics
#   6. plays /sensing/lidar/concatenated/pointcloud, /tf and /tf_static of the input bag at --rate (default 1.0 = real time) with ros2 bag play --clock 100
#      after a --delay (default 3 s: DDS discovery of the late joining player is finished before the first message)
#   7. stops the recorder and the node (SIGINT), writes node_log_summary.txt, replay_meta.json (input counts, output counts, exit codes, log counts)
# Exit codes: 0 done, 2 usage / bad input, 3 environment refused (GPU rule), 4 the node did not come up or runs the wrong backend, 5 the recorder did not start,
#   6 no detection list recorded, 7 the input player failed or timed out
# EVERY exit after the environment check leaves a replay_meta.json: on a failure it carries "failed": {rc, reason, sut}; sut is true when the NODE failed (rc 4: it died, never
#   finished its constructor, is not in the node list, or its parameters do not match the requested backend: for the TT backend that is a RESULT of the run, see phase3_matrix.sh
#   classify()), and node_log_counts (counted on node.log as it was at the failure; null when there is no node.log). So a TT node that dies with a CUDA error is seen by criterion (d).
set -u
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="${TTAW_REPLAY_IN:-/ttaw_in}"
OUT="${TTAW_REPLAY_OUT:-/ttaw_out}"
PREF_DIR="${TTAW_REPLAY_PREF:-/ttaw_pref}"
BACKEND=""; PROFILE=base; TT_URL=""; TT_TIMEOUT=""; RATE=1.0; DELAY=3; LOAD_TIMEOUT=240; PARAM_REF=""; LAUNCH="$SCRIPTS/replay_cp.launch.xml"
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --profile) PROFILE="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --tt-timeout-ms) TT_TIMEOUT="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --delay) DELAY="${2:?}"; shift 2 ;;
    --load-timeout) LOAD_TIMEOUT="${2:?}"; shift 2 ;;
    --param-ref) PARAM_REF="${2:?}"; shift 2 ;;
    --launch) LAUNCH="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -u/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "replay_cp_inside.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
done
case "$BACKEND" in tensorrt|tt) ;; *) echo "replay_cp_inside.sh: --backend tensorrt|tt is required" >&2; exit 2 ;; esac
case "$PROFILE" in base|tiny) ;; *) echo "replay_cp_inside.sh: --profile base|tiny" >&2; exit 2 ;; esac
[ "$BACKEND" != tt ] || [ -n "$TT_URL" ] || { echo "replay_cp_inside.sh: --backend tt needs --tt-url" >&2; exit 2; }

NS=/perception/object_recognition/detection/centerpoint
NODE=$NS/lidar_centerpoint
OBJ=$NS/objects
DBG=$NODE/debug
INPUT_CLOUD=/sensing/lidar/concatenated/pointcloud
IN_TOPICS=($INPUT_CLOUD /tf /tf_static)
OUT_TOPICS=($OBJ $DBG/processing_time_ms $DBG/cyclic_time_ms $DBG/pipeline_latency_ms /diagnostics)
[ "$BACKEND" != tt ] || OUT_TOPICS+=($DBG/tt/roundtrip_ms $DBG/tt/server_total_ms $DBG/tt/request_bytes $DBG/tt/num_points)
MODEL_PATH=/root/autoware_data/ml_models/lidar_centerpoint/$PROFILE

mkdir -p "$OUT"
log() { echo "[replay_cp_inside $(date -u +%H:%M:%S)] $*" | tee -a "$OUT/replay_cp_inside.log"; }
n_in=""; SUT_FAIL=0
# the node log line counts (key|pattern, grep -e patterns) of the file SRC -> $OUT/node_log_summary.txt
summarise() {
  local src="$1"
  cnt() { grep -c -e "$1" "$src" 2>/dev/null; }
  {
    echo "node log line counts at the end of the play, before the shutdown (backend $BACKEND, profile $PROFILE); key  count:"
    while IFS='|' read -r key pat; do printf '  %-24s %s\n' "$key" "$(cnt "$pat")"; done <<'EOT'
error|\[ERROR\]
fatal|\[FATAL\]
warn|\[WARN\]
process_died|process has died
cuda_error|cudaError\|CUDA error\|cudaErrorInsufficientDriver
traceback|Traceback
fail_to_preprocess|Fail to preprocess
bad_point_layout|Expected PointXYZIRC
inference_failed|Inference failed\|inference failed
no_reply|no reply within
timeout_lines|[Tt]imeout\|timed out
up_to_down|Up -> Down
to_down|-> Down
probation_failed|probation request failed
down_to_up|Down -> Up
unknown_to_up|Unknown -> Up
pillars_overflow|pillars
tf_extrapolation|extrapolation
tf_no_connection|Could not find a connection
EOT
    echo "libcuda lookups (TensorRT loads libcuda.so.1 at load time; harmless without a driver): $(cnt 'libcuda')"
  } >"$OUT/node_log_summary.txt"
}
# replay_meta.json: N_IN N_OUT PLAY_RC [FAIL_RC FAIL_REASON SUT(0|1)]; node_log_counts come from node_log_summary.txt (absent -> null)
write_meta() {
  python3 - "$OUT" "$BACKEND" "$PROFILE" "${1:-0}" "${2:-0}" "${3:--1}" "$RATE" "$DELAY" "${TT_URL:-}" "${TT_TIMEOUT:-}" "${4:-}" "${5:-}" "${6:-0}" <<'PY'
import json, os, re, sys
out, backend, profile, n_in, n_out, play_rc, rate, delay, url, tmo, f_rc, f_reason, f_sut = sys.argv[1:14]
counts = None
p = out + "/node_log_summary.txt"
if os.path.isfile(p):
    counts = {}
    for line in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"^  (.+?)\s+(\d+)$", line.rstrip())
        if m:
            counts[m.group(1).strip()] = int(m.group(2))
meta = {"backend": backend, "profile": profile, "clouds_in": int(n_in), "detection_lists_out": int(n_out), "play_exit_code": int(play_rc) if play_rc != "-1" else None, "rate": float(rate),
        "play_delay_s": float(delay), "tt_url": url or None, "tt_timeout_ms_requested": int(tmo) if tmo else None, "node_log_counts": counts}
if f_rc:
    meta["failed"] = {"rc": int(f_rc), "reason": f_reason, "sut": f_sut == "1"}
json.dump(meta, open(out + "/replay_meta.json", "w"), indent=1)
PY
}
# fail RC TEXT...   log, write the meta file (a failure is a result, see the header), exit. fail_sut: the NODE failed.
fail() {
  local rc="$1"; shift
  log "FAILED ($rc): $*"
  if [ -f "$OUT/node.log" ]; then cp "$OUT/node.log" "$OUT/node_log_at_failure.txt"; summarise "$OUT/node_log_at_failure.txt"; fi
  write_meta "${n_in:-0}" 0 -1 "$rc" "$*" "$SUT_FAIL" 2>/dev/null
  exit "$rc"
}
fail_sut() { SUT_FAIL=1; fail "$@"; }

# a background process started with setsid -f: stop its process group with SIGINT (ros2 launch / bag record shut down cleanly), KILL after 40 s
stopbg() {
  local pid; pid="$(cat "$OUT/$1.pid" 2>/dev/null)" || return 0
  [ -n "$pid" ] || return 0
  kill -INT -"$pid" 2>/dev/null
  local i
  for i in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
  log "$1 did not stop within 40 s: SIGKILL"
  kill -KILL -"$pid" 2>/dev/null
}
trap 'stopbg rec; stopbg node' EXIT

# ---- 0. inputs and the GPU rule
[ -f "$IN/metadata.yaml" ] || fail 2 "no $IN/metadata.yaml (is the input bag directory mounted at /ttaw_in?)"
nv="$(ls /dev/nvidia* 2>/dev/null | paste -sd' ' -)"
{
  echo "backend: $BACKEND   profile: $PROFILE"
  echo "nvidia device nodes in the container: [${nv}]"
  echo "CUDA_VISIBLE_DEVICES: [${CUDA_VISIBLE_DEVICES-unset}]"
  echo "scripts dir: $SCRIPTS"
  echo "centerpoint package prefix: $(ros2 pkg prefix autoware_lidar_centerpoint 2>&1 | tail -1)"
  echo "launch file: $LAUNCH"
} >"$OUT/env_check.txt"
if [ "$BACKEND" = tt ]; then
  [ -z "$nv" ] || fail 3 "backend tt but the container has GPU device nodes: $nv (the CUDA-free rule: start the container with --no-gpu)"
  [ "${CUDA_VISIBLE_DEVICES+set}" = set ] && [ -z "$CUDA_VISIBLE_DEVICES" ] || fail 3 "backend tt needs CUDA_VISIBLE_DEVICES set and empty (got '${CUDA_VISIBLE_DEVICES-unset}')"
else
  [ -n "$nv" ] || fail 3 "backend tensorrt but the container has no GPU device node"
fi
log "backend $BACKEND, profile $PROFILE; GPU device nodes [${nv}], CUDA_VISIBLE_DEVICES [${CUDA_VISIBLE_DEVICES-unset}]; input bag $IN; output $OUT"

ros2 bag info "$IN" >"$OUT/input_bag_info.txt" 2>&1
for t in "${IN_TOPICS[@]}"; do
  grep -qF "Topic: $t " "$OUT/input_bag_info.txt" || fail 2 "the input bag has no topic $t (see $OUT/input_bag_info.txt)"
done
n_in="$(grep -F "Topic: $INPUT_CLOUD " "$OUT/input_bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2)"
dur="$(sed -n 's/^Duration: *\([0-9.]*\)s.*/\1/p' "$OUT/input_bag_info.txt" | head -1)"
log "input bag: ${n_in:-?} clouds, duration ${dur:-unknown} s"
for f in ml_package.param.yaml detection_class_remapper.param.yaml; do
  [ -f "$MODEL_PATH/$f" ] || fail 2 "$MODEL_PATH/$f missing (fetch the CenterPoint model bundle: scripts/data/fetch_ml_models.sh)"
done
if [ "$BACKEND" = tensorrt ]; then
  for f in pts_voxel_encoder.onnx pts_backbone_neck_head.onnx; do [ -f "$MODEL_PATH/$f" ] || fail 2 "$MODEL_PATH/$f missing (tensorrt needs the ONNX files)"; done
fi

# ---- 1. parameters
share="$(ros2 pkg prefix --share autoware_perception_config 2>/dev/null | tail -1)"
STOCK="$share/config/object_recognition/detection/lidar_model/centerpoint_common.param.yaml"
[ -f "$STOCK" ] || fail 2 "stock parameter file $STOCK not found"
if [ "$BACKEND" = tt ]; then
  TTARGS=(--src "$STOCK" --dst "$OUT/cp_common_param.yaml" --server-url "$TT_URL")
  [ -z "$TT_TIMEOUT" ] || TTARGS+=(--timeout-ms "$TT_TIMEOUT")
  python3 "$SCRIPTS/make_tt_cp_param.py" "${TTARGS[@]}" 2>&1 | tee -a "$OUT/replay_cp_inside.log"
  [ -s "$OUT/cp_common_param.yaml" ] || fail 2 "make_tt_cp_param.py produced no parameter file"
else
  cp "$STOCK" "$OUT/cp_common_param.yaml"
fi

# ---- 2. the standalone node
setsid -f bash -c "echo \$\$ > $OUT/node.pid; exec ros2 launch $LAUNCH common_param_path:=$OUT/cp_common_param.yaml model_path:=$MODEL_PATH > $OUT/node.log 2>&1 < /dev/null"
t0=$SECONDS; ready=0
pubs() { ros2 topic info "$1" 2>/dev/null | sed -n 's/^Publisher count: *//p'; }
while [ $((SECONDS - t0)) -lt "$LOAD_TIMEOUT" ]; do
  pid="$(cat "$OUT/node.pid" 2>/dev/null)"
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then fail_sut 4 "the node launch process died (see $OUT/node.log)"; fi
  if grep -q 'process has died' "$OUT/node.log" 2>/dev/null; then fail_sut 4 "the node process died (see $OUT/node.log)"; fi
  if [ "$(pubs $OBJ)" -ge 1 ] 2>/dev/null; then ready=1; break; fi
  sleep 1
done
[ "$ready" = 1 ] || fail_sut 4 "the node did not finish its constructor within ${LOAD_TIMEOUT} s: no publisher on $OBJ (see $OUT/node.log)"
sleep 2
nl=""; for _ in 1 2 3 4 5 6 7 8 9 10; do nl="$(ros2 node list 2>/dev/null)"; grep -qx "$NODE" <<<"$nl" && break; sleep 1; done
grep -qx "$NODE" <<<"$nl" || fail_sut 4 "node $NODE is not in the node list: $(tr '\n' ' ' <<<"$nl")"
log "node up after $((SECONDS - t0)) s (publishers exist)"
ros2 param get $NODE use_sim_time >"$OUT/use_sim_time.txt" 2>&1
ros2 node info $NODE >"$OUT/replay_node_info.txt" 2>&1
ros2 topic info $OBJ -v >"$OUT/objects_topic_info.txt" 2>&1
ros2 topic info $INPUT_CLOUD -v >"$OUT/input_topic_info.txt" 2>&1
log "use_sim_time: $(tr -d '\n' <"$OUT/use_sim_time.txt"); publishers on the objects topic: $(pubs $OBJ); subscriptions on the cloud topic: $(sed -n 's/^Subscription count: //p' "$OUT/input_topic_info.txt")"

# ---- 3. effective parameters: the backend is the requested one; against the reference node's parameters
ros2 param dump $NODE >"$OUT/centerpoint_params_effective.yaml" 2>"$OUT/centerpoint_params_effective.err"
REF=""
if [ -n "$PARAM_REF" ]; then REF="$PARAM_REF"; elif [ -f "$PREF_DIR/centerpoint_params_effective.yaml" ]; then REF="$PREF_DIR/centerpoint_params_effective.yaml"; fi
PCARGS=(--backend "$BACKEND" --url "$TT_URL" --eff "$OUT/centerpoint_params_effective.yaml"); [ -z "$REF" ] || PCARGS+=(--ref "$REF")
python3 "$SCRIPTS/p3_param_check.py" "${PCARGS[@]}" >"$OUT/param_check.txt" 2>&1
pc_rc=$?
log "$(head -1 "$OUT/param_check.txt")"
log "$(sed -n '2p' "$OUT/param_check.txt")"
[ "$pc_rc" = 0 ] || fail_sut 4 "the node's effective parameters do not match the requested backend (param_check.txt): the parameter file did not reach the node"

# ---- 4. recorder (wall-clock storage times)
setsid -f bash -c "echo \$\$ > $OUT/rec.pid; exec ros2 bag record -o $OUT/replay_bag ${OUT_TOPICS[*]} > $OUT/rec.log 2>&1 < /dev/null"
# the objects topic and /diagnostics exist now; the debug topics appear with the node's first published frame (lazy DebugPublisher) and are subscribed then.
# The node publishes nothing while the objects topic has no subscriber, so the recorder MUST have subscribed to it before the first cloud is played.
t0=$SECONDS; nsub=0; obj_sub=0
while [ $((SECONDS - t0)) -lt 40 ]; do
  nsub="$(grep -c 'Subscribed to topic' "$OUT/rec.log" 2>/dev/null)"
  grep -qF "Subscribed to topic '$OBJ'" "$OUT/rec.log" 2>/dev/null && obj_sub=1
  [ "$obj_sub" = 1 ] && [ "${nsub:-0}" -ge 2 ] && break
  pid="$(cat "$OUT/rec.pid" 2>/dev/null)"
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then fail 5 "the recorder died (see $OUT/rec.log)"; fi
  sleep 1
done
log "recorder subscribed to ${nsub:-0} of ${#OUT_TOPICS[@]} topics after $((SECONDS - t0)) s (the debug topics follow with the first frame)"
[ "$obj_sub" = 1 ] || fail 5 "the recorder did not subscribe to $OBJ (see $OUT/rec.log)"
sleep 2

# ---- 5. play the inputs
limit="$(awk -v d="${dur:-600}" -v r="$RATE" -v dl="$DELAY" 'BEGIN { printf "%d", d / r + dl + 90 }')"
date -u +%FT%TZ >"$OUT/play_start_utc.txt"
log "playing ${#IN_TOPICS[@]} input topics of $IN (duration ${dur:-unknown} s, rate $RATE, delay $DELAY s, limit $limit s)"
timeout -s INT "$limit" ros2 bag play "$IN" --clock 100 --disable-keyboard-controls --rate "$RATE" --delay "$DELAY" --topics "${IN_TOPICS[@]}" >"$OUT/play.log" 2>&1
play_rc=$?
echo "play exit code $play_rc" >>"$OUT/play.log"
date -u +%FT%TZ >"$OUT/play_end_utc.txt"
log "play exit code $play_rc"
sleep 3

# ---- 6. stop and summarise (the node log is snapshotted BEFORE the shutdown, so the shutdown noise of ros2 launch is not counted as a failure of the run)
cp "$OUT/node.log" "$OUT/node_log_at_end_of_play.txt"
stopbg rec
stopbg node
trap - EXIT
ros2 bag info "$OUT/replay_bag" >"$OUT/replay_bag_info.txt" 2>&1
nobj="$(grep -F "Topic: $OBJ " "$OUT/replay_bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2)"
summarise "$OUT/node_log_at_end_of_play.txt"
write_meta "${n_in:-0}" "${nobj:-0}" "$play_rc"
log "input clouds ${n_in:-?}, detection lists recorded ${nobj:-0}; node log: $(grep -c -e '\[ERROR\]' "$OUT/node_log_at_end_of_play.txt" 2>/dev/null) ERROR lines before the shutdown (node_log_summary.txt)"
rc=0
[ "${nobj:-0}" -gt 0 ] || rc=6
[ "$play_rc" = 0 ] || { log "WARNING: the player exit code was $play_rc (124 = timed out)"; [ "$rc" != 0 ] || rc=7; }
log "done (exit $rc)"
exit "$rc"
