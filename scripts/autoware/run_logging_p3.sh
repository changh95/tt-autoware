#!/usr/bin/env bash
# run_logging_p3.sh - the Phase 3 INTEGRATED run: the Autoware logging simulator on the recorded sample bag with CenterPoint on TensorRT or on the TT backend, the
# detection lists RECORDED to a bag so that two such runs can be compared (compare_detections.py). NEW wrapper next to run_logging_sim.sh (which is unchanged): it
# differs in (1) --backend tensorrt|tt (tt: --no-gpu container, workspace aw_ws_tt, parameter file of the TT node, server health check), (2) the GPU-avoiding launch
# arguments for BOTH backends so that only the CenterPoint backend differs, (3) a recorder for the detection topics, (4) its own verdict (no 50 ms gate: a TT node
# includes the server round trip), (5) a CenterPoint block in the provenance and GPU-hidden evidence.
#
# Launch (recon of Phase 3): ros2 launch autoware_launch logging_simulator.launch.xml map_path:=sample-map-rosbag vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit
#   rviz:=false lidar_detection_model:=centerpoint|centerpoint/centerpoint_tiny use_traffic_light_recognition:=false occupancy_grid_map_method:=laserscan_based
#   [centerpoint_common_param_path:=<generated TT parameter file>]
#   use_traffic_light_recognition:=false and occupancy_grid_map_method:=laserscan_based are the two arguments without which a GPU-less stack fails to load the traffic-light
#   containers and the pointcloud-based occupancy grid (both need CUDA); they are used for the TensorRT run too (a recorded deviation from the stock stack: the occupancy grid is
#   not on the CenterPoint data path). The sample bag (carries /clock) is played at --rate (1.0); the pose comes from GNSS (monitor_sim_topics.py --init-gnss).
#
# USAGE   scripts/autoware/run_logging_p3.sh --backend tensorrt|tt [options]
#     --profile base|tiny        CenterPoint variant (lidar_detection_model centerpoint / centerpoint/centerpoint_tiny; tt: the server must serve it). Default base
#     --tt-url URL               tt only; default http://tt-model-centerpoint-p150-<profile>:20000 (ttserve.sh start centerpoint <profile> --attach-net ttaw)
#     --tt-timeout-ms N          tt only; tt.request_timeout_ms (default: the node's own default)
#     --param-ref DIR|FILE       a run directory (or centerpoint_params_effective.yaml) of an earlier run: reference of param_check.txt (use the first TensorRT run)
#     --rate R                   bag play rate (default 1.0)           --wait S   stack start-up limit (default 180)
#     --attempts N               restart the stack up to N times, ONLY for an infrastructure failure: the top lidar chain stays silent, or the pose initialisation from GNSS
#                                fails (default 3; see run_logging_sim.sh NOTES). An unhealthy run with a steady top lidar and an initialised pose (too few or too empty
#                                detection lists, a slow node) is a RESULT: it is recorded as such and never restarted (hard rule 9). run_meta.json lists every restart
#                                (attempts, retry_reasons). --top-wait S (60)
#     --bag DIR                  rosbag directory (default $AUTOWARE_DATA/recordings/bags/sample-rosbag)       --map NAME (sample-map-rosbag)
#     --ws DIR                   workspace (default: aw_ws for tensorrt, aw_ws_tt for tt)
#     --name NAME                container name (default ttaw-p3-sim; must start with ttaw- and not with ttaw-aw-)
#     --label TEXT               suffix of the run directory
#     --dry-run                  print the plan and the launch command, start nothing
#   Environment: SIM_LOG_ROOT (default $TTAW_HOME/logs/aw_sim, set by sim_common.sh; phase3_matrix.sh sets it to <session>/logging) is the parent of the run directory
#   <UTC>_logging_p3_<backend>_<profile>[_<label>].
# OUTPUT  run directory: launch.log, launch_command.txt, bag/ (rosbag2 of the recorded topics), monitor.json, monitor.log, verdict.txt, provenance.txt, param_check.txt,
#   centerpoint_params_effective.yaml, node info, launch_errors.txt, host_loadavg.txt, gpu_apps_host.txt (tt), tt_health.txt, run_meta.json, summary.txt;
#   launch_attemptN.log / bag_attemptN / ... of discarded attempts.
# Recorded topics (ros2 bag record --use-sim-time: storage time = the bag clock): the objects topic, <node>/debug/{processing_time_ms,cyclic_time_ms,pipeline_latency_ms}
#   (tt also tt/roundtrip_ms, tt/server_total_ms, tt/request_bytes, tt/num_points), /diagnostics, the tracker output and /perception/object_recognition/objects.
# Exit: 0 healthy (pose initialised from GNSS, >= 200 detection lists, >= 80 % non-empty); 1 unhealthy or missing; 2 stack/node did not come up; 3 refused (preflight).
#   Exit 2 after the stack was up (the CenterPoint node never appeared in the node list, or its effective parameters do not match the requested backend) writes run_meta.json with
#   "failed": {rc, reason, sut: true} first: the node failed, which phase3_matrix.sh classifies as a RESULT for the TT backend (not an infrastructure failure).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SCRIPT_DIR/sim_common.sh"
# shellcheck source=p3_common.sh
source "$SCRIPT_DIR/p3_common.sh"

BACKEND=""; PROFILE=base; TT_URL=""; TT_TIMEOUT=""; PARAM_REF=""; RATE=1.0; WAIT=180; MAX_ATTEMPTS=3; TOP_WAIT=60; LABEL=""; DRY=0; WS_SET=0
BAG="$AUTOWARE_DATA/recordings/bags/sample-rosbag"; MAP=sample-map-rosbag
SIM_NAME=ttaw-p3-sim
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
refuse() { echo "run_logging_p3.sh: REFUSED: $*" >&2; exit 3; }
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --profile) PROFILE="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --tt-timeout-ms) TT_TIMEOUT="${2:?}"; shift 2 ;;
    --param-ref) PARAM_REF="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --wait) WAIT="${2:?}"; shift 2 ;;
    --attempts) MAX_ATTEMPTS="${2:?}"; shift 2 ;;
    --top-wait) TOP_WAIT="${2:?}"; shift 2 ;;
    --bag) BAG="${2:?}"; shift 2 ;;
    --map) MAP="${2:?}"; shift 2 ;;
    --ws) SIM_WS="${2:?}"; WS_SET=1; shift 2 ;;
    --name) SIM_NAME="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) sim_die "unknown option '$1' (see --help)" ;;
  esac
done
case "$BACKEND" in tensorrt|tt) ;; *) sim_die "--backend tensorrt|tt is required" ;; esac
case "$PROFILE" in base|tiny) ;; *) sim_die "--profile base|tiny" ;; esac
[[ "$SIM_NAME" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$SIM_NAME" =~ ^ttaw-aw- ]] || sim_die "container name must start with ttaw- and not with ttaw-aw-"
[[ "$RATE" =~ ^[0-9]+([.][0-9]+)?$ ]] || sim_die "--rate must be a positive number"
if [ "$BACKEND" = tt ]; then
  [ -n "$TT_URL" ] || TT_URL="http://tt-model-centerpoint-p150-$PROFILE:20000"
  [[ "$TT_URL" =~ ^https?://[A-Za-z0-9._-]+(:[0-9]+)?(/[A-Za-z0-9._/-]*)?$ ]] || sim_die "--tt-url '$TT_URL' is not http(s)://host[:port][/path]"
  SIM_GPU=0; [ "$WS_SET" = 1 ] || SIM_WS="$TTAW_HOME/aw_ws_tt"
else
  [ -z "$TT_URL" ] && [ -z "$TT_TIMEOUT" ] || sim_die "--tt-url and --tt-timeout-ms need --backend tt"
  SIM_GPU=1; [ "$WS_SET" = 1 ] || SIM_WS="$TTAW_HOME/aw_ws"
fi
[ -z "$TT_TIMEOUT" ] || [[ "$TT_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || sim_die "--tt-timeout-ms must be a positive integer"
LIDAR_MODEL=centerpoint; [ "$PROFILE" = base ] || LIDAR_MODEL=centerpoint/centerpoint_tiny
MODEL_DIR="$AUTOWARE_DATA/ml_models/lidar_centerpoint/$PROFILE"
[ -f "$AUTOWARE_DATA/maps/$MAP/lanelet2_map.osm" ] || sim_die "map $AUTOWARE_DATA/maps/$MAP missing (scripts/data/fetch_autoware_samples.sh)"
[ -f "$BAG/metadata.yaml" ] || sim_die "rosbag $BAG missing (scripts/data/fetch_autoware_samples.sh)"
case "$BAG" in "$AUTOWARE_DATA"/*) BAG_C="/root/autoware_data/${BAG#"$AUTOWARE_DATA"/}" ;; *) sim_die "--bag must be under \$AUTOWARE_DATA ($AUTOWARE_DATA)" ;; esac
for f in ml_package.param.yaml detection_class_remapper.param.yaml; do [ -f "$MODEL_DIR/$f" ] || sim_die "$MODEL_DIR/$f missing (scripts/data/fetch_ml_models.sh)"; done
[ "$BACKEND" != tensorrt ] || [ -f "$MODEL_DIR/pts_voxel_encoder.onnx" ] || sim_die "CenterPoint '$PROFILE' ONNX missing (scripts/data/fetch_ml_models.sh)"
[ -d "$SIM_WS/install" ] || sim_die "workspace $SIM_WS/install does not exist"
PREF_C=""
if [ -n "$PARAM_REF" ]; then
  if [ -d "$PARAM_REF" ]; then PARAM_REF="$PARAM_REF/centerpoint_params_effective.yaml"; fi
  [ -f "$PARAM_REF" ] || sim_die "--param-ref: $PARAM_REF not found"
fi
BAG_DURATION_S="$(python3 - "$BAG/metadata.yaml" <<'EOF'
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"duration:\s*\n\s*nanoseconds:\s*(\d+)", t)
print(f"{int(m.group(1)) / 1e9:.1f}" if m else "30.0")
EOF
)"
WINDOW="$(python3 -c "print(int(float('$BAG_DURATION_S') / float('$RATE')) + 30)")"

NS=/perception/object_recognition/detection/centerpoint
NODE=$NS/lidar_centerpoint
OBJ=$NS/objects
DBG=$NODE/debug
REC_TOPICS=("$OBJ" "$DBG/processing_time_ms" "$DBG/cyclic_time_ms" "$DBG/pipeline_latency_ms" /diagnostics /perception/object_recognition/tracking/objects /perception/object_recognition/objects)
[ "$BACKEND" != tt ] || REC_TOPICS+=("$DBG/tt/roundtrip_ms" "$DBG/tt/server_total_ms" "$DBG/tt/request_bytes" "$DBG/tt/num_points")
RATE_RE='^/perception/object_recognition/(detection|tracking)/(centerpoint/)?(validation/)?objects$|^/perception/object_recognition/(detection/)?objects$|^/sensing/lidar/(concatenated/|top/|left/|right/)?pointcloud(_before_sync)?$|^/sensing/lidar/concatenated/pointcloud$|^/perception/obstacle_segmentation/pointcloud$|^/sensing/gnss/pose_with_covariance$|^/localization/pose_estimator/pose_with_covariance$'
TIMING_RE='lidar_centerpoint.*/debug/|/debug/(processing_time_ms|pipeline_latency_ms)$|ndt_scan_matcher/(transform_probability|nearest_voxel_transformation_likelihood)$'

LAUNCH_ARGS=(ros2 launch autoware_launch logging_simulator.launch.xml "map_path:=/root/autoware_data/maps/$MAP" vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit rviz:=false
  "lidar_detection_model:=$LIDAR_MODEL" use_traffic_light_recognition:=false occupancy_grid_map_method:=laserscan_based)
sim_dds_env
if [ "$DRY" = 1 ]; then
  echo "# dry run: nothing is started"
  echo "backend $BACKEND profile $PROFILE ws $SIM_WS gpu $SIM_GPU container $SIM_NAME log root $SIM_LOG_ROOT tt url ${TT_URL:--} dds $SIM_DDS ${SIM_ENV[*]:-}"
  echo "launch: ${LAUNCH_ARGS[*]}$([ "$BACKEND" = tt ] && echo " centerpoint_common_param_path:=<run dir>/cp_common_param.yaml (make_tt_cp_param.py)")"
  echo "record: ros2 bag record --use-sim-time ${REC_TOPICS[*]}"
  echo "play: ros2 bag play $BAG_C -r $RATE -s sqlite3 --disable-keyboard-controls (monitor window $WINDOW s)"
  exit 0
fi

# ---- preflight
docker inspect "$SIM_NAME" >/dev/null 2>&1 && refuse "a container named $SIM_NAME exists (remove it yourself if it is a leftover of yours)"
others="$(sim_other_stacks)" || refuse "cannot list the running containers (docker ps failed)"
if [ -n "$others" ]; then
  [ "${TTAW_SIM_ALLOW_OTHER_STACKS:-0}" = 1 ] || refuse "other ttaw-aw-* containers are running: $(tr '\n' ' ' <<<"$others") (TTAW_SIM_ALLOW_OTHER_STACKS=1 starts next to them anyway and records the deviation)"
  sim_log "WARNING: TTAW_SIM_ALLOW_OTHER_STACKS=1: starting next to the running containers: $(tr '\n' ' ' <<<"$others")"
fi
if [ "$BACKEND" = tensorrt ]; then
  busy="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)" || refuse "nvidia-smi failed: $busy"
  [ -z "$busy" ] || refuse "the GPU has compute processes (a TensorRT run needs it free): $busy"
fi
RMEM_NOW="$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo 0)"
[ "$RMEM_NOW" -ge 5242880 ] || sim_log "WARNING: host net.core.rmem_max=$RMEM_NOW is below 5 MB: the 760 KB messages of the 128-channel top lidar will most likely lose fragments and the run will be UNHEALTHY (see run_logging_sim.sh NOTES)"

sim_new_run_dir "logging_p3_${BACKEND}_${PROFILE}${LABEL:+_$LABEL}"
SIM_ENV+=("ROS_LOG_DIR=$SIM_RUN_CDIR/ros_log")     # the ROS logs go to the run directory, not into the workspace (aw_ws_tt may be changed only by the node author)
LOAD_PID=""
trap '[ -z "$LOAD_PID" ] || kill "$LOAD_PID" 2>/dev/null; p3_gpu_sampler_stop; sim_container_down' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
{ printf '%q ' "$0" "$@"; echo; } >"$SIM_RUN_DIR/command.txt"
sim_container_up
if [ "$BACKEND" = tt ]; then
  sim_log "checking $TT_URL (health, info) from inside the container"
  if ! p3_tt_health "$TT_URL" "$PROFILE"; then cat "$SIM_RUN_DIR/tt_health.txt" >&2; echo "run_logging_p3.sh: the TT server at $TT_URL is not healthy / not model centerpoint-p150 / serves another variant than '$PROFILE'" >&2; exit 3; fi
  sim_log "$(tr '\n' ' ' <"$SIM_RUN_DIR/tt_health.txt" | cut -c1-300)"
  p3_gpu_sampler_start
  STOCK="$(sim_exec bash -c "$p3_stock_param_cmd" </dev/null | tail -1)"
  TTARGS=(--src "$STOCK" --dst "$SIM_RUN_CDIR/cp_common_param.yaml" --server-url "$TT_URL"); [ -z "$TT_TIMEOUT" ] || TTARGS+=(--timeout-ms "$TT_TIMEOUT")
  sim_exec python3 /ttaw_scripts/make_tt_cp_param.py "${TTARGS[@]}" </dev/null 2>&1 | tee "$SIM_RUN_DIR/make_tt_cp_param.log"
  [ -s "$SIM_RUN_DIR/cp_common_param.yaml" ] || { echo "run_logging_p3.sh: make_tt_cp_param.py produced no parameter file" >&2; exit 2; }
  LAUNCH_ARGS+=("centerpoint_common_param_path:=$SIM_RUN_CDIR/cp_common_param.yaml")
fi
sim_provenance
{
  echo "--- logging p3"
  echo "backend: $BACKEND   profile: $PROFILE   container: $SIM_NAME   tt_url: ${TT_URL:--}   tt_timeout_ms_requested: ${TT_TIMEOUT:-node default}   rate: $RATE   workspace: $SIM_WS"
  echo "bag: $BAG   map: $MAP   deviations from the stock stack: use_traffic_light_recognition:=false, occupancy_grid_map_method:=laserscan_based (both backends)"
  echo "bag sha256 (db3 files and metadata):"; (cd "$BAG" && sha256sum ./*.db3 metadata.yaml 2>&1 | sed 's/^/  /')
  p3_cp_provenance
  p3_scripts_provenance run_logging_p3.sh p3_common.sh p3_param_check.py p3_logging_verdict.py monitor_sim_topics.py make_tt_cp_param.py
  echo "host: $(hostname) nproc $(nproc) loadavg at start: $(cat /proc/loadavg)"
} >>"$SIM_RUN_DIR/provenance.txt" 2>&1
echo "${LAUNCH_ARGS[*]}" >"$SIM_RUN_DIR/launch_command.txt"
sim_log "launch: ${LAUNCH_ARGS[*]}"

snapshot_launch_log() { cp "$SIM_RUN_DIR/launch.log" "$SIM_RUN_DIR/launch_at_end_of_run.log" 2>/dev/null || true; }
# run_meta.json: ATTEMPTS VERDICT NOBJ TOP_OK [FAIL_RC FAIL_REASON SUT]; counts from the launch log as it was at the end (launch_at_end_of_run.log, snapshotted BEFORE the stack is
# stopped: the shutdown of the stock stack is noisy); a failure adds "failed"
write_run_meta() {
  python3 - "$SIM_RUN_DIR" "$BACKEND" "$PROFILE" "${1:-0}" "${2:-1}" "${3:-0}" "${4:-0}" "${TT_URL:-}" "${TT_TIMEOUT:-}" "$RATE" "${5:-}" "${6:-}" "${7:-0}" <<'PY'
import json, os, re, sys
d, backend, profile, attempts, verdict, nobj, top_ok, url, tmo, rate, f_rc, f_reason, f_sut = sys.argv[1:14]
log = open(d + "/launch_at_end_of_run.log", encoding="utf-8", errors="replace").read() if os.path.exists(d + "/launch_at_end_of_run.log") else ""
# to_down / probation_failed are scoped to the CenterPoint client's logger: the stack has other nodes with state-machine log lines
pats = {"error": r"\[ERROR\]", "fatal": r"\[FATAL\]", "process_died": r"process has died", "cuda_error": r"cudaError|CUDA error|cudaErrorInsufficientDriver", "failed_to_load_node": r"Failed to load node",
        "traceback": r"Traceback", "inference_failed": r"Inference failed|inference failed", "no_reply": r"no reply within", "up_to_down": r"Up -> Down", "down_to_up": r"Down -> Up",
        "to_down": r"\[lidar_centerpoint\.tt_client\]: \w+ -> Down", "probation_failed": r"\[lidar_centerpoint\.tt_client\]: probation request failed",
        "unknown_to_up": r"Unknown -> Up", "fail_to_preprocess": r"Fail to preprocess"}
counts = {k: len(re.findall(p, log)) for k, p in pats.items()}
reasons = []
if os.path.exists(d + "/retry_reasons.txt"):
    reasons = [x.rstrip("\n") for x in open(d + "/retry_reasons.txt", encoding="utf-8", errors="replace") if x.strip()]
meta = {"kind": "logging_p3", "backend": backend, "profile": profile, "attempts": int(attempts), "retry_reasons": reasons, "healthy": verdict == "0", "top_lidar_steady_last_attempt": top_ok == "1",
        "detection_lists_recorded": int(nobj), "tt_url": url or None, "tt_timeout_ms_requested": int(tmo) if tmo else None, "rate": float(rate), "launch_log_counts": counts}
if f_rc:
    meta["failed"] = {"rc": int(f_rc), "reason": f_reason, "sut": f_sut == "1"}
json.dump(meta, open(d + "/run_meta.json", "w"), indent=1)
PY
}
# the GNSS pose initialisation of the last monitor window succeeded? (0 yes)
init_gnss_ok() { python3 -I -c 'import json, sys
try:
    sys.exit(0 if (json.load(open(sys.argv[1])).get("init_gnss") or {}).get("success") else 1)
except (OSError, ValueError):
    sys.exit(1)' "$SIM_RUN_DIR/monitor.json"; }

MON_ARGS=(--use-sim-time --seconds "$WINDOW" --rate-regex "$RATE_RE" --timing "$TIMING_RE" --report "$SIM_RUN_CDIR/monitor.json" --init-gnss)
( while sleep 1; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg)"; done >"$SIM_RUN_DIR/host_loadavg.txt" 2>/dev/null ) &
LOAD_PID=$!
sim_gpu_sampler_start
ATTEMPT=0; VERDICT=1; top_ok=0; n=0; NEED=0
while :; do
  ATTEMPT=$((ATTEMPT + 1))
  rm -f "$SIM_RUN_DIR/verdict.txt" "$SIM_RUN_DIR/monitor.json"; rm -rf "$SIM_RUN_DIR/bag"
  echo "attempt $ATTEMPT host loadavg at start: $(cut -d' ' -f1-3 /proc/loadavg)" >>"$SIM_RUN_DIR/provenance.txt"
  BAG_FLAGS=(-r "$RATE" -s sqlite3)
  sim_exec bash -c 'h="$(ros2 bag play --help 2>&1)"; grep -q -- --disable-keyboard-controls <<<"$h"' && BAG_FLAGS+=(--disable-keyboard-controls)
  sim_launch_bg launch "${LAUNCH_ARGS[@]}"
  T0=$SECONDS
  sim_wait_stack "$WAIT" /api/localization/initialize || { sim_error_summary launch; exit 2; }
  for _ in $(seq 1 60); do sim_exec bash -c "nl=\"\$(ros2 node list 2>/dev/null)\"; grep -q '$NODE' <<<\"\$nl\"" && break; sleep 3; done
  sim_exec bash -c "nl=\"\$(ros2 node list 2>/dev/null)\"; grep -q '$NODE' <<<\"\$nl\"" || { sim_log "the CenterPoint node never appeared"; sim_error_summary launch; snapshot_launch_log; write_run_meta "$ATTEMPT" 1 0 0 2 "the CenterPoint node $NODE never appeared in the node list (it failed to load, e.g. a CUDA error in the constructor)" 1; exit 2; }
  echo "attempt $ATTEMPT stack_start_s: $((SECONDS - T0))" >>"$SIM_RUN_DIR/provenance.txt"
  sleep 10   # engine deserialisation + first CUDA init (tensorrt) / client set-up (tt)
  # effective parameters of the node inside the stack, against the reference node's
  sim_exec bash -c "ros2 param dump $NODE" >"$SIM_RUN_DIR/centerpoint_params_effective.yaml" 2>"$SIM_RUN_DIR/centerpoint_params_effective.err" </dev/null
  PCARGS=(--backend "$BACKEND" --url "$TT_URL" --eff "$SIM_RUN_CDIR/centerpoint_params_effective.yaml")
  if [ -n "$PARAM_REF" ]; then cp "$PARAM_REF" "$SIM_RUN_DIR/param_reference.yaml"; PCARGS+=(--ref "$SIM_RUN_CDIR/param_reference.yaml"); fi
  sim_exec python3 /ttaw_scripts/p3_param_check.py "${PCARGS[@]}" </dev/null >"$SIM_RUN_DIR/param_check.txt" 2>&1; pc_rc=$?
  sim_log "$(head -1 "$SIM_RUN_DIR/param_check.txt")"
  [ "$pc_rc" = 0 ] || { sim_log "the node's effective parameters do not match the requested backend (param_check.txt): stopping"; snapshot_launch_log; write_run_meta "$ATTEMPT" 1 0 0 2 "the node's effective parameters do not match the requested backend (param_check.txt): the parameter file did not reach the node" 1; exit 2; }
  sim_exec bash -c "ros2 node info $NODE; ros2 topic info $OBJ -v" >"$SIM_RUN_DIR/node_info.txt" 2>&1 </dev/null

  # recorder BEFORE the player (the CenterPoint node publishes nothing while its output topic has no subscriber)
  sim_launch_bg rec ros2 bag record --use-sim-time -o "$SIM_RUN_CDIR/bag" "${REC_TOPICS[@]}"
  # with --use-sim-time the recorder subscribes only after the first /clock message, i.e. when the player starts: wait for it to be up, not for the subscriptions
  for _ in $(seq 1 15); do grep -qE 'waiting for /clock|Subscribed to topic|Recording' "$SIM_RUN_DIR/rec.log" 2>/dev/null && break; sleep 1; done
  echo "attempt $ATTEMPT recorder started (use_sim_time: it subscribes when /clock starts): $(grep -m1 -E 'waiting for /clock|Listening|Recording' "$SIM_RUN_DIR/rec.log" 2>/dev/null | cut -c1-120)" >>"$SIM_RUN_DIR/provenance.txt"

  sim_log "attempt $ATTEMPT/$MAX_ATTEMPTS: ros2 bag play $BAG_C ${BAG_FLAGS[*]}   (bag ${BAG_DURATION_S} s); monitor window ${WINDOW} s"
  sim_exec python3 /ttaw_scripts/monitor_sim_topics.py "${MON_ARGS[@]}" >"$SIM_RUN_DIR/monitor.log" 2>&1 &
  MON_PID=$!
  sleep 4
  sim_launch_bg bag ros2 bag play "$BAG_C" "${BAG_FLAGS[@]}"
  top_ok=1
  if [ "$TOP_WAIT" -gt 0 ]; then
    top_ok=0; t1=$SECONDS
    NEED="$(python3 -c "print(max(1, int(0.4 * 10 * float('$RATE') * 8)))")"
    while [ $((SECONDS - t1)) -lt "$TOP_WAIT" ]; do
      n="$(sim_exec bash -c "timeout 8 ros2 topic echo --no-arr --qos-reliability best_effort /sensing/lidar/top/pointcloud_before_sync 2>/dev/null | grep -c '^---'" || true)"
      [ "${n:-0}" -ge "$NEED" ] && { top_ok=1; break; }
    done
    sim_log "attempt $ATTEMPT: top lidar chain $([ "$top_ok" = 1 ] && echo "steady (${n} clouds in 8 s)" || echo "NOT steady (last sample ${n:-0} clouds in 8 s, need $NEED)")"
  fi
  if [ "$top_ok" = 1 ]; then
    wait "$MON_PID" || true
    python3 "$SCRIPT_DIR/p3_logging_verdict.py" "$SIM_RUN_DIR/monitor.json" >"$SIM_RUN_DIR/verdict.txt" 2>&1 && VERDICT=0 || VERDICT=1
    echo "attempt $ATTEMPT verdict: $([ $VERDICT = 0 ] && echo healthy || echo unhealthy)" >>"$SIM_RUN_DIR/provenance.txt"
  else
    VERDICT=1
    echo "attempt $ATTEMPT top lidar NOT steady" >>"$SIM_RUN_DIR/provenance.txt"
    wait "$MON_PID" 2>/dev/null || true      # the monitor ends by itself after its window
  fi
  sim_stop_bg bag
  sleep 2
  echo "attempt $ATTEMPT recorder subscribed to $(grep -c 'Subscribed to topic' "$SIM_RUN_DIR/rec.log" 2>/dev/null) of ${#REC_TOPICS[@]} topics" >>"$SIM_RUN_DIR/provenance.txt"
  sim_stop_bg rec
  # an unhealthy run is retried ONLY for an infrastructure failure (hard rule 9): the top lidar chain was not steady, or the GNSS pose initialisation failed. Anything else
  # (a steady chain and an initialised pose, but too few or too empty detection lists, a slow node, a node that does not keep the rate) is a RESULT.
  RETRY_WHY=""
  if [ "$VERDICT" != 0 ]; then
    if [ "$top_ok" != 1 ]; then RETRY_WHY="the top lidar chain was not steady (infrastructure)"
    elif ! init_gnss_ok; then RETRY_WHY="the pose initialisation from GNSS failed or monitor.json is missing (infrastructure)"; fi
  fi
  if [ "$VERDICT" != 0 ] && [ -z "$RETRY_WHY" ]; then
    sim_log "attempt $ATTEMPT is unhealthy with a steady top lidar chain and an initialised pose: this is a RESULT, not retried (see verdict.txt)"
    echo "attempt $ATTEMPT unhealthy, a result (not retried)" >>"$SIM_RUN_DIR/provenance.txt"
  fi
  if [ "$VERDICT" = 0 ] || [ -z "$RETRY_WHY" ] || [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then break; fi
  echo "attempt $ATTEMPT: $RETRY_WHY" >>"$SIM_RUN_DIR/retry_reasons.txt"
  sim_log "attempt $ATTEMPT was unhealthy ($RETRY_WHY); restarting the stack"
  sim_stop_stack
  cp "$SIM_RUN_DIR/launch.log" "$SIM_RUN_DIR/launch_attempt$ATTEMPT.log" 2>/dev/null || true
  cp "$SIM_RUN_DIR/monitor.json" "$SIM_RUN_DIR/monitor_attempt$ATTEMPT.json" 2>/dev/null || true
  cp "$SIM_RUN_DIR/verdict.txt" "$SIM_RUN_DIR/verdict_attempt$ATTEMPT.txt" 2>/dev/null || true
  [ ! -d "$SIM_RUN_DIR/bag" ] || mv "$SIM_RUN_DIR/bag" "$SIM_RUN_DIR/bag_attempt$ATTEMPT"
done
echo "attempts: $ATTEMPT" >>"$SIM_RUN_DIR/provenance.txt"
[ -z "$LOAD_PID" ] || kill "$LOAD_PID" 2>/dev/null || true
p3_gpu_sampler_stop
sim_gpu_summary
sim_error_summary launch
sim_exec bash -c "ros2 bag info $SIM_RUN_CDIR/bag" >"$SIM_RUN_DIR/bag_info.txt" 2>&1 </dev/null || true
# the launch log at the end of the run, BEFORE the stack is stopped (the shutdown of the stock stack is noisy: motion_planning_container exits with -11 at every shutdown)
cp "$SIM_RUN_DIR/launch.log" "$SIM_RUN_DIR/launch_at_end_of_run.log" 2>/dev/null || true
nobj="$(grep -F "Topic: $OBJ " "$SIM_RUN_DIR/bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2)"
write_run_meta "$ATTEMPT" "$VERDICT" "${nobj:-0}" "$top_ok"
grep -E '^attempt [0-9]+ (verdict|top lidar)' "$SIM_RUN_DIR/provenance.txt" >&2 || true
[ -s "$SIM_RUN_DIR/verdict.txt" ] && cat "$SIM_RUN_DIR/verdict.txt" || echo "CENTERPOINT_DETECTIONS MISSING: no steady top lidar stream was seen in the last attempt ($ATTEMPT of $MAX_ATTEMPTS)"
{ echo "run_logging_p3 summary: backend $BACKEND profile $PROFILE attempts $ATTEMPT healthy $([ "$VERDICT" = 0 ] && echo yes || echo NO) detection lists recorded ${nobj:-0}"; } | tee "$SIM_RUN_DIR/summary.txt" >&2
sim_log "results in $SIM_RUN_DIR (bag/, monitor.json, verdict.txt, launch.log, launch_errors.txt, param_check.txt, run_meta.json, provenance.txt)"
exit "$VERDICT"
