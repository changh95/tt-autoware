#!/usr/bin/env bash
# replay_inside.sh - container side of the Phase 2 open-loop replay. Started by replay_bag.sh (docker exec); it is not meant to be run by hand.
#
# Replays the INPUTS of a TensorRT reference bag (closed-loop planning-simulator recording) into a STANDALONE Diffusion Planner node and records the
# node's outputs, so that its trajectories can be compared frame by frame with the reference (compare_trajectories.py). No simulator, no other node.
#
# USAGE (inside the container, ROS sourced; replay_bag.sh sets the mounts and the environment)
#   bash /ttaw_scripts/replay_inside.sh --backend tensorrt|tt [--tt-url URL] [--rate 1.0] [--load-timeout 180] [--no-compare]
# Mounts and environment it expects
#   /ttaw_scripts  this scripts directory (read-only)          /ttaw_run  the reference run directory (read-only: bag/, planner_params_dump.yaml, qos_overrides.yaml)
#   /ttaw_out      output directory (read-write; the planner's ROS logs go to /ttaw_out/ros_log when replay_bag.sh sets ROS_LOG_DIR)
#   backend tensorrt: a GPU device in the container;  backend tt: NO /dev/nvidia* and CUDA_VISIBLE_DEVICES set and empty (refuses otherwise, exit 3)
# What it does, in order
#   1. parameters: the reference run's `ros2 param dump` (planner_params_dump.yaml) becomes /ttaw_out/planner_params_replay.yaml with use_sim_time true;
#      for tt, make_tt_param.py (unchanged) switches model.backend to tt and sets model.tt.server_url (request_timeout_ms stays the node default, 80)
#   2. starts replay_planner.launch.xml (use_sim_time true) and waits until the model is loaded (log line "Loaded args_path=")
#   3. dumps the node's effective parameters and compares them with the reference dump (param_check.txt)
#   4. records, with ros2 bag record, to /ttaw_out/replay_bag: candidate_trajectories, output/trajectory, output/predicted_objects, /planning/turn_indicators_cmd,
#      debug/inference_time_ms, debug/processing_time_ms, /planning/planning_factors/diffusion_planner and /diagnostics (inference_status)
#   5. plays the nine input topics of the reference bag at --rate (default 1.0 = real time, the planner's 10 Hz timer follows /clock) with ros2 bag play --clock
#   6. stops the recorder and the planner, writes planner_log_summary.txt and, unless --no-compare, compare_vs_ref.json / .md / csv/ (compare_trajectories.py)
# Exit codes: 0 done, 2 usage, 3 environment refused (GPU rule), 4 the planner did not come up, 5 the recorder did not start, 6 no candidate trajectory recorded,
#   7 the input player failed or timed out
set -u
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="${TTAW_REPLAY_RUN:-/ttaw_run}"
OUT="${TTAW_REPLAY_OUT:-/ttaw_out}"
BACKEND=""; TT_URL=""; RATE=1.0; LOAD_TIMEOUT=180; COMPARE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --load-timeout) LOAD_TIMEOUT="${2:?}"; shift 2 ;;
    --no-compare) COMPARE=0; shift ;;
    -h|--help) sed -n '2,/^set -u/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "replay_inside.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
done
case "$BACKEND" in tensorrt|tt) ;; *) echo "replay_inside.sh: --backend tensorrt|tt is required" >&2; exit 2 ;; esac
[ "$BACKEND" != tt ] || [ -n "$TT_URL" ] || { echo "replay_inside.sh: --backend tt needs --tt-url" >&2; exit 2; }
LABEL=trt; [ "$BACKEND" != tt ] || LABEL=tt

PN=/planning/trajectory_generator/neural_network_based_planner/diffusion_planner_node
CAND=/planning/generator/diffusion_planner/candidate_trajectories
IN_TOPICS=(/map/vector_map /planning/mission_planning/route /localization/kinematic_state /localization/acceleration /perception/object_recognition/tracking/objects
           /perception/traffic_light_recognition/traffic_signals /vehicle/status/turn_indicators_status /tf /tf_static)
OUT_TOPICS=($CAND $PN/output/trajectory $PN/output/predicted_objects /planning/turn_indicators_cmd $PN/debug/inference_time_ms $PN/debug/processing_time_ms
            /planning/planning_factors/diffusion_planner /diagnostics)

mkdir -p "$OUT"
log() { echo "[replay_inside $(date -u +%H:%M:%S)] $*" | tee -a "$OUT/replay_inside.log"; }
fail() { local rc="$1"; shift; log "FAILED ($rc): $*"; exit "$rc"; }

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
trap 'stopbg rec; stopbg planner' EXIT

# ---- 0. inputs and the GPU rule
[ -f "$RUN/bag/metadata.yaml" ] || fail 2 "no $RUN/bag/metadata.yaml (is the reference run directory mounted at /ttaw_run?)"
[ -f "$RUN/planner_params_dump.yaml" ] || fail 2 "no $RUN/planner_params_dump.yaml"
nv="$(ls /dev/nvidia* 2>/dev/null | paste -sd' ' -)"
{
  echo "backend: $BACKEND"
  echo "nvidia device nodes in the container: [${nv}]"
  echo "CUDA_VISIBLE_DEVICES: [${CUDA_VISIBLE_DEVICES-unset}]"
  echo "scripts dir: $SCRIPTS"
  echo "planner package prefix: $(ros2 pkg prefix autoware_diffusion_planner 2>&1 | tail -1)"
} >"$OUT/env_check.txt"
if [ "$BACKEND" = tt ]; then
  [ -z "$nv" ] || fail 3 "backend tt but the container has GPU device nodes: $nv (the CUDA-free rule: start the container with --no-gpu)"
  [ "${CUDA_VISIBLE_DEVICES+set}" = set ] && [ -z "$CUDA_VISIBLE_DEVICES" ] || fail 3 "backend tt needs CUDA_VISIBLE_DEVICES set and empty (got '${CUDA_VISIBLE_DEVICES-unset}')"
else
  [ -n "$nv" ] || fail 3 "backend tensorrt but the container has no GPU device node"
fi
log "backend $BACKEND; GPU device nodes [${nv}], CUDA_VISIBLE_DEVICES [${CUDA_VISIBLE_DEVICES-unset}]; reference $RUN; output $OUT"

# ---- 1. parameters
python3 - "$RUN/planner_params_dump.yaml" "$OUT/planner_params_src.yaml" <<'PY' || fail 2 "could not convert planner_params_dump.yaml"
import sys, yaml
src, dst = sys.argv[1:3]
doc = yaml.safe_load(open(src, encoding="utf-8"))
nodes = [k for k, v in doc.items() if isinstance(v, dict) and isinstance(v.get("ros__parameters"), dict)]
if len(nodes) != 1:
    sys.exit("expected exactly one node with ros__parameters in %s, found %r" % (src, nodes))
p = doc[nodes[0]]["ros__parameters"]
backend = (p.get("model") or {}).get("backend")
if backend != "tensorrt":
    sys.exit("the reference dump has model.backend=%r, expected 'tensorrt'" % (backend,))
p["use_sim_time"] = True
with open(dst, "w", encoding="utf-8") as fh:
    fh.write("# generated by replay_inside.sh from %s (node %s): the reference run's parameters with use_sim_time true\n" % (src, nodes[0]))
    yaml.safe_dump({"/**": {"ros__parameters": p}}, fh, default_flow_style=False, sort_keys=False)
PY
if [ "$BACKEND" = tt ]; then
  python3 "$SCRIPTS/make_tt_param.py" --src "$OUT/planner_params_src.yaml" --dst "$OUT/planner_params_replay.yaml" --server-url "$TT_URL" 2>&1 | tee -a "$OUT/replay_inside.log"
  [ -s "$OUT/planner_params_replay.yaml" ] || fail 2 "make_tt_param.py produced no parameter file"
else
  cp "$OUT/planner_params_src.yaml" "$OUT/planner_params_replay.yaml"
fi

# ---- 2. the standalone planner node
setsid -f bash -c "echo \$\$ > $OUT/planner.pid; exec ros2 launch $SCRIPTS/replay_planner.launch.xml param_file:=$OUT/planner_params_replay.yaml > $OUT/planner.log 2>&1 < /dev/null"
t0=$SECONDS; ready=0
while [ $((SECONDS - t0)) -lt "$LOAD_TIMEOUT" ]; do
  pid="$(cat "$OUT/planner.pid" 2>/dev/null)"
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then fail 4 "the planner launch process died (see $OUT/planner.log)"; fi
  if grep -q 'Loaded args_path=' "$OUT/planner.log" 2>/dev/null; then ready=1; break; fi
  sleep 1
done
[ "$ready" = 1 ] || fail 4 "the planner did not finish loading its model within ${LOAD_TIMEOUT} s (see $OUT/planner.log)"
sleep 2
nl=""; for _ in 1 2 3 4 5 6 7 8 9 10; do nl="$(ros2 node list 2>/dev/null)"; grep -qx "$PN" <<<"$nl" && break; sleep 1; done
grep -qx "$PN" <<<"$nl" || fail 4 "node $PN is not in the node list: $(tr '\n' ' ' <<<"$nl")"
log "planner up after $((SECONDS - t0)) s (model loaded)"
ros2 param get $PN use_sim_time >"$OUT/use_sim_time.txt" 2>&1
ros2 node info $PN >"$OUT/replay_node_info.txt" 2>&1
ros2 topic info $CAND -v >"$OUT/cand_topic_info.txt" 2>&1
log "use_sim_time: $(tr -d '\n' <"$OUT/use_sim_time.txt"); publishers on the candidate topic: $(sed -n 's/^Publisher count: //p' "$OUT/cand_topic_info.txt")"

# ---- 3. effective parameters against the reference dump
ros2 param dump $PN >"$OUT/planner_params_effective.yaml" 2>"$OUT/planner_params_effective.err"
python3 - "$RUN/planner_params_dump.yaml" "$OUT/planner_params_effective.yaml" >"$OUT/param_check.txt" 2>&1 <<'PY'
import sys, yaml
def load(path):
    doc = yaml.safe_load(open(path, encoding="utf-8")) or {}
    nodes = [k for k, v in doc.items() if isinstance(v, dict) and isinstance(v.get("ros__parameters"), dict)]
    if len(nodes) != 1:
        sys.exit("cannot read %s (nodes with ros__parameters: %r)" % (path, nodes))
    flat = {}
    def walk(d, pre):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, pre + k + ".")
            else:
                flat[pre + k] = v
    walk(doc[nodes[0]]["ros__parameters"], "")
    return flat
ref, eff = load(sys.argv[1]), load(sys.argv[2])
IGNORED = ("use_sim_time", "model.backend", "model.tt.*", "qos_overrides./clock.*")   # changed on purpose by the replay (sim clock and the QoS parameters rclcpp declares for it, backend choice and its server)
diffs = []
for k in sorted(set(ref) | set(eff)):
    if k == "use_sim_time" or k == "model.backend" or k.startswith("model.tt.") or k.startswith("qos_overrides./clock."):
        continue
    if k not in eff:
        diffs.append("only in the reference: %s = %r" % (k, ref[k]))
    elif k not in ref:
        diffs.append("only in the replay node: %s = %r" % (k, eff[k]))
    elif ref[k] != eff[k]:
        diffs.append("differs: %s reference %r replay %r" % (k, ref[k], eff[k]))
print("effective node parameters against the reference ros2 param dump: %d reference keys, %d node keys, %d differences (ignored on purpose: %s)" % (
    len(ref), len(eff), len(diffs), ", ".join(IGNORED)))
for d in diffs[:60]:
    print("  " + d)
print("replay node: use_sim_time=%r model.backend=%r %s" % (eff.get("use_sim_time"), eff.get("model.backend"),
      " ".join("%s=%r" % (k, v) for k, v in sorted(eff.items()) if k.startswith("model.tt."))))
PY
log "$(head -1 "$OUT/param_check.txt")"
log "$(tail -1 "$OUT/param_check.txt")"

# ---- 4. recorder
QOS=(); [ ! -f "$RUN/qos_overrides.yaml" ] || QOS=(--qos-profile-overrides-path "$RUN/qos_overrides.yaml")
setsid -f bash -c "echo \$\$ > $OUT/rec.pid; exec ros2 bag record -o $OUT/replay_bag ${QOS[*]} ${OUT_TOPICS[*]} > $OUT/rec.log 2>&1 < /dev/null"
t0=$SECONDS; nsub=0
while [ $((SECONDS - t0)) -lt 40 ]; do
  nsub="$(grep -c 'Subscribed to topic' "$OUT/rec.log" 2>/dev/null)"
  [ "${nsub:-0}" -ge "${#OUT_TOPICS[@]}" ] && break
  pid="$(cat "$OUT/rec.pid" 2>/dev/null)"
  if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then fail 5 "the recorder died (see $OUT/rec.log)"; fi
  sleep 1
done
log "recorder subscribed to ${nsub:-0} of ${#OUT_TOPICS[@]} topics after $((SECONDS - t0)) s"
[ "${nsub:-0}" -gt 0 ] || fail 5 "the recorder subscribed to nothing (see $OUT/rec.log)"
sleep 2

# ---- 5. play the inputs
info="$(ros2 bag info "$RUN/bag" 2>/dev/null)"
dur="$(sed -n 's/^Duration: *\([0-9.]*\)s.*/\1/p' <<<"$info" | head -1)"
limit="$(awk -v d="${dur:-600}" -v r="$RATE" 'BEGIN { printf "%d", d / r + 90 }')"
date -u +%FT%TZ >"$OUT/play_start_utc.txt"
log "playing ${#IN_TOPICS[@]} input topics of $RUN/bag (duration ${dur:-unknown} s, rate $RATE, limit $limit s)"
timeout -s INT "$limit" ros2 bag play "$RUN/bag" --clock 100 --disable-keyboard-controls --rate "$RATE" --topics "${IN_TOPICS[@]}" >"$OUT/play.log" 2>&1
play_rc=$?
echo "play exit code $play_rc" >>"$OUT/play.log"
date -u +%FT%TZ >"$OUT/play_end_utc.txt"
log "play exit code $play_rc"
sleep 3

# ---- 6. stop, summarise, compare
stopbg rec
stopbg planner
trap - EXIT
ros2 bag info "$OUT/replay_bag" >"$OUT/replay_bag_info.txt" 2>&1
ncand="$(grep -F "Topic: $CAND " "$OUT/replay_bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2)"
{
  echo "planner.log line counts (backend $BACKEND):"
  for pat in '\[ERROR\]' '\[FATAL\]' 'process has died' 'Inference will be disabled' 'Model not loaded' 'cudaError' 'Traceback' 'Inference failed' 'Unknown -> Up' 'Up -> Down' 'Down -> Up' 'Backend tt' 'There is no input data' 'Waiting for map data'; do
    printf '  %-30s %s\n' "$pat" "$(grep -c -e "$pat" "$OUT/planner.log" 2>/dev/null)"
  done
  echo "libcuda lookups (TensorRT loads libcuda.so.1 at load time; harmless without a driver): $(grep -c 'libcuda' "$OUT/planner.log" 2>/dev/null)"
} >"$OUT/planner_log_summary.txt"
log "candidate trajectories recorded: ${ncand:-0}; planner log: $(grep -c '\[ERROR\]' "$OUT/planner.log" 2>/dev/null) ERROR lines (planner_log_summary.txt)"
rc=0
[ "${ncand:-0}" -gt 0 ] || rc=6
[ "$play_rc" = 0 ] || { log "WARNING: the player exit code was $play_rc (124 = timed out)"; [ "$rc" != 0 ] || rc=7; }
if [ "$COMPARE" = 1 ] && [ "${ncand:-0}" -gt 0 ]; then
  python3 "$SCRIPTS/compare_trajectories.py" "$RUN/bag" --replay "$LABEL=$OUT/replay_bag" --json "$OUT/compare_vs_ref.json" --md "$OUT/compare_vs_ref.md" \
    --csv "$OUT/csv" --quiet >"$OUT/compare_vs_ref.log" 2>&1 || log "WARNING: compare_trajectories.py failed (see compare_vs_ref.log)"
  [ ! -f "$OUT/compare_vs_ref.md" ] || log "comparison with the reference: $OUT/compare_vs_ref.md"
fi
log "done (exit $rc)"
exit "$rc"
