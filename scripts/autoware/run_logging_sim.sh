#!/usr/bin/env bash
# run_logging_sim.sh - the Autoware logging (rosbag replay) simulator on the RTX 5090 with CenterPoint on TensorRT, headless by default.
#
# Starts the container ttaw-aw-sim (scripts/autoware/run.sh, GPU through CDI, CUDA_VISIBLE_DEVICES unset), launches
#   ros2 launch autoware_launch logging_simulator.launch.xml map_path:=sample-map-rosbag vehicle_model:=sample_vehicle
#        sensor_model:=sample_sensor_kit rviz:=false [lidar_detection_model:=centerpoint/centerpoint_tiny]
# waits until the CenterPoint node is up, replays the sample rosbag
#   ros2 bag play sample-rosbag -r 1.0 -s sqlite3        (-r = --rate)
# (the bag carries /clock, raw VelodyneScan packets that sample_sensor_kit converts, GNSS, IMU, vehicle status), initialises the
# pose from GNSS through the AD API and measures, with monitor_sim_topics.py, the rates / object counts / node timings of the
# perception pipeline while the bag plays. Nothing here touches the Tenstorrent card.
# Run one simulator at a time: without --reuse a running container of the same --name is stopped first (a warning is printed), so two
# simultaneous run_*_sim.sh runs kill each other (and each one removes the container on exit).
#
# USAGE
#   scripts/autoware/run_logging_sim.sh [options] [-- extra ros2 launch args...]
#     --lidar-model centerpoint|centerpoint/centerpoint_tiny   lidar_detection_model (default centerpoint = base model)
#     --rate R                  bag playback rate (default 1.0 = real time; 0.2 is the rate the Autoware docs use). With the host net.core.rmem_max
#                               raised (see NOTES) both rates are healthy; with the Ubuntu default the 128-channel top lidar loses its clouds at any rate
#     --no-traffic-light        use_traffic_light_recognition:=false (the sample bag has no camera; default is the stock stack, which
#                               still loads the traffic-light detector/classifier TensorRT engines)
#     --no-init-gnss            do not call /api/localization/initialize (perception still runs, localization does not)
#     --rviz                    open RViz on $DISPLAY; needs an X session
#     --dds unicast|relaxed|fastrtps   DDS setup (default unicast): unicast = CycloneDDS with per-process unicast ports
#                               (cyclonedds_ttaw_unicast.xml); relaxed = whatever run.sh picks (its small-buffer config while the host rmem_max < 5 MB, the image's stock
#                               config once the admin raised it: use this one after the sysctl in run.sh NOTES);
#                               fastrtps = rmw_fastrtps_cpp. All three exist only because the host's net.core.rmem_max is 212992,
#                               which the image's stock CycloneDDS config (needs >= 5 MB) cannot work with, see run.sh NOTES
#     --attempts N              restart the stack up to N times when the top lidar chain stays silent (default 5, see NOTES)
#     --bag-first               start the bag player (paused) before the stack and resume it when the stack is up, so the player is not a late DDS joiner
#     --top-wait SEC            how long to wait for the first top lidar cloud after the bag started (default 60; 0 = no check)
#     --keep                    leave the stack and the container running (default: stop and remove both)
#     --reuse                   reuse a running ttaw-aw-sim container (mounts must be the ones this script sets)
#     --bag DIR                 rosbag directory (default $AUTOWARE_DATA/recordings/bags/sample-rosbag)
#     --map NAME                directory under $AUTOWARE_DATA/maps (default sample-map-rosbag)
#     --ws DIR                  overlay workspace (default $TTAW_HOME/aw_ws, built by build_overlay.sh)
#     --name NAME               container name (default ttaw-aw-sim)
#     --wait SEC                stack start-up limit (default 180)
#     --label TEXT              suffix of the run directory
#     -h, --help
#
# OUTPUT  $TTAW_HOME/logs/aw_sim/<UTC>_<label>/ : launch.log, bag.log, monitor.json (rates, object counts, timings, ego motion), monitor.log,
#         gpu.csv, gpu_summary.txt, gpu_apps.txt, host_loadavg.txt, verdict.txt, provenance.txt (BASELINE: yes only with the overlay from
#         build_overlay.sh; lists every attempt), launch_errors.txt, launch_attemptN.log / monitor_attemptN.json / verdict_attemptN.txt of
#         discarded attempts. monitor.json and verdict.txt are removed at the start of every attempt, so they are always the LAST attempt's
#         own result (absent when that attempt never got a steady top lidar stream; the summary then says so).
#         Exit 0 = CenterPoint published >= 200 detection lists while the bag played, >= 80 % of them non-empty, with the pose initialised from GNSS.
#
# NOTES  * Pose: the bag has no pose; the helper asks /api/localization/initialize with an empty pose list (= initialise from GNSS) and
#     retries until NDT can align. CenterPoint needs the map->base_link transform (it densifies in the map frame), so it publishes
#     nothing before that succeeded ("Fail to preprocess and skip to detect").
#   * Top lidar flake (CAUSE FOUND 2026-11-21: the CycloneDDS socket receive buffer is too small). The sample bag carries a 128-channel top
#     lidar whose messages are about 760 KB (left and right: 92 KB). With the Ubuntu default net.core.rmem_max=212992 the kernel grants a
#     receive socket 2 x 212992 = 425984 bytes; fragments of the big message are dropped, it is never reassembled, the top cloud never reaches
#     the concatenation node ("transformed_raw_points[.../top/pointcloud_before_sync] is nullptr, skipping pointcloud publish"), NDT then often
#     has "No InputSource", and CenterPoint gets (almost) empty clouds (11-42 % non-empty lists, mean 0.1-0.7 objects instead of 92-100 % and
#     10-12) even though it keeps publishing at 10 Hz. Evidence, same day and host, -r 0.2, --attempts 1 --top-wait 0, host rmem_max raised:
#       image stock config, buffer min=10MB granted (5 runs)               5 of 5 healthy, 0 "nullptr, skipping" lines, top lidar 10 Hz
#       same config with the cap max="208kB" (= the old 425984 bytes) (5)  0 of 5 healthy, 296-297 "nullptr, skipping" lines per run
#     and, still raised, the default invocation (-r 1.0, --dds unicast, whose xml asks max=10MB): 3 of 3 healthy at the first attempt.
#     Before the sysctl (small buffer): 0.2x healthy in 0 of 7 and 1 of 2 verified starts, 1.0x in 3 of 4 and 2 of 2. That rate dependence
#     is NOT explained by the buffer finding (small samples; mechanism unknown); with the buffer fixed every run so far was healthy at both rates.
#     FIX (needs root, host-global, cannot be set from a container): sudo sysctl -w net.core.rmem_max=2147483647 and persist it:
#       echo 'net.core.rmem_max=2147483647' | sudo tee /etc/sysctl.d/99-ttaw-dds.conf
#     Without it the script prints a WARNING at start and the attempts restart the stack in vain. Mitigation kept: every attempt is judged
#     (early: steady top stream within --top-wait s; late: logging_verdict.py on the detection lists) and an unhealthy one restarts the whole
#     stack, up to --attempts. Tried without effect before the cause was known: --dds unicast, --dds fastrtps, priming /clock, --bag-first.
#     Planning simulators are not affected (no big sensor messages).
# PREREQUISITES  scripts/autoware/build_overlay.sh, scripts/data/fetch_autoware_samples.sh, scripts/data/fetch_ml_models.sh
#   (lidar_centerpoint; the traffic-light bundles too unless --no-traffic-light). TensorRT engines are built on first start and cached
#   next to the ONNX files in $AUTOWARE_DATA (scripts/autoware/build_trt_engines.sh pre-builds them, ~15 min for everything).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SCRIPT_DIR/sim_common.sh"

LIDAR_MODEL=centerpoint; RATE=1.0; TLR=1; INIT_GNSS=1; RVIZ=0; TOP_WAIT=60; MAX_ATTEMPTS=5; BAG_FIRST=0
BAG="$AUTOWARE_DATA/recordings/bags/sample-rosbag"; MAP=sample-map-rosbag; WAIT=180; LABEL=""
EXTRA=()
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --lidar-model) LIDAR_MODEL="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --no-traffic-light) TLR=0; shift ;;
    --no-init-gnss) INIT_GNSS=0; shift ;;
    --dds) SIM_DDS="${2:?}"; shift 2 ;;
    --attempts) MAX_ATTEMPTS="${2:?}"; shift 2 ;;
    --bag-first) BAG_FIRST=1; shift ;;
    --top-wait) TOP_WAIT="${2:?}"; shift 2 ;;
    --rviz) RVIZ=1; SIM_X11=1; shift ;;
    --keep) SIM_KEEP=1; shift ;;
    --reuse) SIM_REUSE=1; shift ;;
    --bag) BAG="${2:?}"; shift 2 ;;
    --map) MAP="${2:?}"; shift 2 ;;
    --ws) SIM_WS="${2:?}"; shift 2 ;;
    --name) SIM_NAME="${2:?}"; shift 2 ;;
    --wait) WAIT="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) sim_die "unknown option '$1' (see --help)" ;;
  esac
done
[[ "$SIM_NAME" =~ ^ttaw- ]] || sim_die "container name must start with ttaw-"
[ -f "$AUTOWARE_DATA/maps/$MAP/lanelet2_map.osm" ] || sim_die "map $AUTOWARE_DATA/maps/$MAP missing (run scripts/data/fetch_autoware_samples.sh)"
[ -f "$BAG/metadata.yaml" ] || sim_die "rosbag $BAG missing (run scripts/data/fetch_autoware_samples.sh)"
case "$BAG" in "$AUTOWARE_DATA"/*) BAG_C="/root/autoware_data/${BAG#"$AUTOWARE_DATA"/}" ;; *) sim_die "--bag must be under \$AUTOWARE_DATA ($AUTOWARE_DATA)" ;; esac
MODEL_DIR="${LIDAR_MODEL##*/}"; [ "$MODEL_DIR" = centerpoint ] && MODEL_DIR=base || MODEL_DIR="${MODEL_DIR#centerpoint_}"
[ -f "$AUTOWARE_DATA/ml_models/lidar_centerpoint/$MODEL_DIR/pts_voxel_encoder.onnx" ] || sim_die "CenterPoint '$MODEL_DIR' ONNX missing (run scripts/data/fetch_ml_models.sh)"
[ -d "$SIM_WS/install" ] || sim_log "WARNING: $SIM_WS/install does not exist: the prebuilt image packages will be used (NOT the pinned baseline); run scripts/autoware/build_overlay.sh"

BAG_DURATION_S="$(python3 - "$BAG/metadata.yaml" <<'EOF'
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"duration:\s*\n\s*nanoseconds:\s*(\d+)", t)
print(f"{int(m.group(1)) / 1e9:.1f}" if m else "30.0")
EOF
)"
WINDOW="$(python3 -c "print(int(float('$BAG_DURATION_S') / float('$RATE')) + 30)")"

sim_dds_env   # validates --dds before anything is created
RMEM_NOW="$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo 0)"
if [ "$RMEM_NOW" -lt 5242880 ]; then
  sim_log "WARNING: host net.core.rmem_max=$RMEM_NOW is below 5 MB: the 760 KB messages of the 128-channel top lidar will most likely lose fragments and the run will be UNHEALTHY (cause of the known flake, see NOTES). Fix: sudo sysctl -w net.core.rmem_max=2147483647 (persist in /etc/sysctl.d/99-ttaw-dds.conf)"
fi
sim_new_run_dir "logging_${LIDAR_MODEL//\//-}_r${RATE}${LABEL:+_$LABEL}"
trap 'sim_container_down' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM   # a trapped signal must END the script (the EXIT trap then stops the container once)
sim_container_up
sim_provenance

LAUNCH_ARGS=(ros2 launch autoware_launch logging_simulator.launch.xml
  "map_path:=/root/autoware_data/maps/$MAP" vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit
  "rviz:=$([ "$RVIZ" = 1 ] && echo true || echo false)" "lidar_detection_model:=$LIDAR_MODEL")
[ "$TLR" = 0 ] && LAUNCH_ARGS+=(use_traffic_light_recognition:=false)
LAUNCH_ARGS+=("${EXTRA[@]}")
echo "${LAUNCH_ARGS[*]}" >"$SIM_RUN_DIR/launch_command.txt"
sim_log "launch: ${LAUNCH_ARGS[*]}"

RATE_RE='^/perception/object_recognition/(detection|tracking)/(centerpoint/)?(validation/)?objects$|^/perception/object_recognition/(detection/)?objects$|^/sensing/lidar/(concatenated/|top/|left/|right/)?pointcloud(_before_sync)?$|^/sensing/lidar/concatenated/pointcloud$|^/perception/obstacle_segmentation/pointcloud$|^/sensing/gnss/pose_with_covariance$|^/localization/pose_estimator/pose_with_covariance$'
TIMING_RE='lidar_centerpoint.*/debug/|/debug/(processing_time_ms|pipeline_latency_ms)$|ndt_scan_matcher/(transform_probability|nearest_voxel_transformation_likelihood)$'
MON_ARGS=(--use-sim-time --seconds "$WINDOW" --rate-regex "$RATE_RE" --timing "$TIMING_RE" --report "$SIM_RUN_CDIR/monitor.json")
[ "$INIT_GNSS" = 1 ] && MON_ARGS+=(--init-gnss)

# Known flake (cause: host net.core.rmem_max too small for the 760 KB top-lidar messages, see NOTES in the header): the Nebula decoder of
# the 128-channel top lidar then never (or only sporadically) produces a cloud, the concatenation node drops frames ("transformed_raw_points[top]
# is nullptr"), NDT gets no input and CenterPoint sees (almost) empty clouds. Each attempt is judged twice: early (does the top lidar chain
# deliver a steady stream within TOP_WAIT s of the bag start?) and at the end (verdict on the detection lists). An unhealthy attempt is
# logged, kept (launch_attemptN.log, monitor_attemptN.json) and the whole stack restarted, up to --attempts times.
ATTEMPT=0; rc=0
sim_gpu_sampler_start
( while sleep 1; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg)"; done >"$SIM_RUN_DIR/host_loadavg.txt" 2>/dev/null ) &
LOAD_PID=$!
trap 'kill "$LOAD_PID" 2>/dev/null || true; sim_container_down' EXIT
while :; do
  ATTEMPT=$((ATTEMPT + 1)); rc=0
  # an earlier attempt's result (kept as *_attemptN) must never be mistaken for this attempt's
  rm -f "$SIM_RUN_DIR/verdict.txt" "$SIM_RUN_DIR/monitor.json"
  echo "attempt $ATTEMPT host loadavg at start: $(cut -d' ' -f1-3 /proc/loadavg)" >>"$SIM_RUN_DIR/provenance.txt"
  BAG_FLAGS=(-r "$RATE" -s sqlite3)
  sim_exec bash -c 'ros2 bag play --help 2>&1 | grep -q -- --disable-keyboard-controls' && BAG_FLAGS+=(--disable-keyboard-controls)
  if [ "$BAG_FIRST" = 1 ]; then sim_launch_bg bag ros2 bag play "$BAG_C" "${BAG_FLAGS[@]}" --start-paused; sleep 3; fi
  sim_launch_bg launch "${LAUNCH_ARGS[@]}"
  T0=$SECONDS
  sim_wait_stack "$WAIT" /api/localization/initialize || { sim_error_summary launch; sim_gpu_summary; exit 2; }
  # the CenterPoint node loads its TensorRT engines at start (cold build ~30 s per model if not cached)
  for _ in $(seq 1 60); do
    sim_exec bash -c "ros2 node list 2>/dev/null | grep -q 'lidar_centerpoint'" && break; sleep 3
  done
  sim_exec bash -c "ros2 node list 2>/dev/null | grep -q 'lidar_centerpoint'" || { sim_log "CenterPoint node never appeared"; sim_error_summary launch; sim_gpu_summary; exit 2; }
  echo "attempt $ATTEMPT stack_start_s: $((SECONDS - T0))" >>"$SIM_RUN_DIR/provenance.txt"
  sleep 10   # engine deserialisation + first CUDA init

  sim_log "attempt $ATTEMPT/$MAX_ATTEMPTS: ros2 bag play $BAG_C ${BAG_FLAGS[*]}   (bag ${BAG_DURATION_S} s -> ~$(python3 -c "print(int(float('$BAG_DURATION_S')/float('$RATE')))") s wall); monitor window ${WINDOW} s"
  sim_exec python3 /ttaw_scripts/monitor_sim_topics.py "${MON_ARGS[@]}" >"$SIM_RUN_DIR/monitor.log" 2>&1 &
  MON_PID=$!
  sleep 4
  if [ "$BAG_FIRST" = 1 ]; then
    sim_exec bash -c "ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume '{}'" >>"$SIM_RUN_DIR/bag.log" 2>&1 || sim_log "WARNING: could not resume the bag player"
  else
    sim_launch_bg bag ros2 bag play "$BAG_C" "${BAG_FLAGS[@]}"
  fi

  # early health check: a steady top lidar stream (>= 40 % of the nominal 10 Hz x rate x 8 s clouds in an 8 s sample)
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
    (sleep $((WINDOW / 3)); sim_gpu_apps) &
    APPS_PID=$!
    wait "$MON_PID" || rc=$?
    wait "$APPS_PID" 2>/dev/null || true
    python3 "$SCRIPT_DIR/logging_verdict.py" "$SIM_RUN_DIR/monitor.json" >"$SIM_RUN_DIR/verdict.txt" 2>&1 && VERDICT=0 || VERDICT=1
    echo "attempt $ATTEMPT verdict: $([ $VERDICT = 0 ] && echo healthy || echo unhealthy)" >>"$SIM_RUN_DIR/provenance.txt"
  else
    VERDICT=1
    echo "attempt $ATTEMPT top lidar NOT steady" >>"$SIM_RUN_DIR/provenance.txt"
    sim_exec bash -c "pkill -INT -f '[m]onitor_sim_topics.py'; true" >/dev/null 2>&1 || true
    wait "$MON_PID" 2>/dev/null || true
  fi
  sim_stop_bg bag
  if [ "$VERDICT" = 0 ] || [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then break; fi
  sim_log "attempt $ATTEMPT was unhealthy; restarting the stack"
  sim_stop_stack
  cp "$SIM_RUN_DIR/launch.log" "$SIM_RUN_DIR/launch_attempt$ATTEMPT.log" 2>/dev/null || true
  cp "$SIM_RUN_DIR/monitor.json" "$SIM_RUN_DIR/monitor_attempt$ATTEMPT.json" 2>/dev/null || true
  cp "$SIM_RUN_DIR/verdict.txt" "$SIM_RUN_DIR/verdict_attempt$ATTEMPT.txt" 2>/dev/null || true
done
echo "attempts: $ATTEMPT" >>"$SIM_RUN_DIR/provenance.txt"
kill "$LOAD_PID" 2>/dev/null || true
sim_gpu_summary
sim_error_summary launch
# verdict.txt exists only when THIS (the last) attempt got a steady top lidar stream and was measured; earlier attempts are *_attemptN.
grep -E '^attempt [0-9]+ (verdict|top lidar)' "$SIM_RUN_DIR/provenance.txt" >&2 || true
if [ -s "$SIM_RUN_DIR/verdict.txt" ]; then cat "$SIM_RUN_DIR/verdict.txt"
else echo "CENTERPOINT_DETECTIONS MISSING: no steady top lidar stream was seen in the last attempt ($ATTEMPT of $MAX_ATTEMPTS; last sample ${n:-0} clouds in 8 s, needed ${NEED:-?}), so nothing was measured in it; earlier attempts: verdict_attemptN.txt / monitor_attemptN.json"; fi
sim_log "attempts: $ATTEMPT, last attempt: $([ "$top_ok" = 1 ] && echo measured || echo "top lidar NOT steady, not measured"), verdict: $([ "${VERDICT:-1}" = 0 ] && echo healthy || echo UNHEALTHY); results in $SIM_RUN_DIR (monitor.json, verdict.txt, launch.log, launch_errors.txt, gpu_summary.txt, host_loadavg.txt)"
exit "${VERDICT:-1}"
