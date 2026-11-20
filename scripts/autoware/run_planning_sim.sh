#!/usr/bin/env bash
# run_planning_sim.sh - the Autoware planning simulator on the RTX 5090 (TensorRT baseline), headless by default.
#
# Starts the container ttaw-aw-sim (scripts/autoware/run.sh, GPU through CDI, CUDA_VISIBLE_DEVICES unset), launches
#   ros2 launch autoware_launch planning_simulator.launch.xml map_path:=sample-map-planning vehicle_model:=sample_vehicle
#        sensor_model:=sample_sensor_kit rviz:=false [planning_setting:=diffusion_planner]
# then initialises the pose, sets a route and engages through the AD API (drive_planning_sim.py), drives until the route
# ends and prints rates / latencies. Needs no RViz clicks. Nothing here touches the Tenstorrent card.
# Run one simulator at a time: without --reuse a running container of the same --name is stopped first (a warning is printed), so two
# simultaneous run_*_sim.sh runs kill each other (and each one removes the container on exit).
#
# USAGE
#   scripts/autoware/run_planning_sim.sh [options] [-- extra ros2 launch args...]
#     --planner stock|diffusion_planner   rule-based planner (default) or the Diffusion Planner on TensorRT
#                                         (planning_setting:=diffusion_planner; engines are built on first use, ~35 s)
#     --route short|medium|long           sample-map-planning route (default short: ~91 m; medium ~237 m; long ~430 m)
#     --start "x y z yaw" --goal "x y z yaw"   explicit map-frame poses (then --map must be the matching map directory)
#     --dummy-vehicle METRES              put a stationary dummy car this far ahead; success = stops in front of it
#     --cuda-graph                        diffusion planner with model.use_cuda_graph: true
#     --rviz                              open RViz on $DISPLAY (NVIDIA GL through the GPU); needs an X session
#     --no-drive                          only start the stack (implies --keep)
#     --dds unicast|relaxed|fastrtps   DDS setup (default unicast): unicast = CycloneDDS with per-process unicast ports
#                               (cyclonedds_ttaw_unicast.xml); relaxed = whatever run.sh picks (its small-buffer config while the host rmem_max < 5 MB, the image's stock
#                               config once the admin raised it: use this one after the sysctl in run.sh NOTES);
#                               fastrtps = rmw_fastrtps_cpp. All three exist only because the host's net.core.rmem_max is 212992,
#                               which the image's stock CycloneDDS config (needs >= 5 MB) cannot work with, see run.sh NOTES
#     --keep                              leave the stack and the container running (default: stop and remove both)
#     --reuse                             reuse a running ttaw-aw-sim container instead of recreating it (keeps the apt
#                                         installed demo_nodes_cpp for the diffusion planner; the mounts must be the ones this script sets)
#     --map NAME                          directory under $AUTOWARE_DATA/maps (default sample-map-planning)
#     --ws DIR                            overlay workspace (default $TTAW_HOME/aw_ws, built by build_overlay.sh)
#     --name NAME                         container name (default ttaw-aw-sim)
#     --wait SEC                          stack start-up limit (default 150)
#     --drive-timeout SEC                 driving limit (default 240)
#     --min-distance M                    distance criterion: the ego travelled at least this far (default 50)
#     --accept-distance-only              exit 0 also when only the distance criterion was met, i.e. the vehicle drove >= --min-distance but the
#                                         route never reached ARRIVED (default: that is DISTANCE_ONLY and exits 1; only ARRIVED exits 0)
#     --label TEXT                        suffix of the run directory
#     -h, --help
#
# OUTPUT  $TTAW_HOME/logs/aw_sim/<UTC>_<label>/ : launch.log, drive.json (+_odom.csv), gpu.csv, gpu_summary.txt,
#         gpu_apps.txt, provenance.txt (BASELINE: yes only when the overlay from build_overlay.sh is used), launch_errors.txt.
#         Exit code 0 = the route state became ARRIVED (with --dummy-vehicle: the vehicle stopped before it; with --accept-distance-only also
#         "drove >= --min-distance"). The RESULT line names the criterion: ARRIVED, DISTANCE_ONLY (drove, did not arrive), DUMMY_STOP or NONE.
#
# PREREQUISITES  scripts/autoware/build_overlay.sh (pinned baseline; without it the prebuilt image packages are used and the
#   run is labelled NOT the baseline), scripts/data/fetch_autoware_samples.sh and fetch_ml_models.sh (diffusion planner only).
#   The diffusion planner additionally needs ros-humble-demo-nodes-cpp, which the image lacks: the script installs it with
#   apt inside the container (root in the container, no sudo; needs packages.ros.org). TTAW_SIM_APT=0 refuses to do that.
# NOTES   The final planner output topic of this Autoware version is /planning/trajectory; /planning/scenario_planning/trajectory
#   no longer exists.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SCRIPT_DIR/sim_common.sh"

PLANNER=stock; ROUTE=short; START=""; GOAL=""; DUMMY=0; CUDA_GRAPH=0; RVIZ=0; DRIVE=1
MAP=sample-map-planning; WAIT=150; DRIVE_TIMEOUT=240; MIN_DIST=50; ACCEPT_DIST=0; LABEL=""
EXTRA=()
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --planner) PLANNER="${2:?}"; shift 2 ;;
    --route) ROUTE="${2:?}"; shift 2 ;;
    --start) START="${2:?}"; shift 2 ;;
    --goal) GOAL="${2:?}"; shift 2 ;;
    --dummy-vehicle) DUMMY="${2:?}"; shift 2 ;;
    --cuda-graph) CUDA_GRAPH=1; shift ;;
    --dds) SIM_DDS="${2:?}"; shift 2 ;;
    --rviz) RVIZ=1; SIM_X11=1; shift ;;
    --no-drive) DRIVE=0; SIM_KEEP=1; shift ;;
    --keep) SIM_KEEP=1; shift ;;
    --reuse) SIM_REUSE=1; shift ;;
    --map) MAP="${2:?}"; shift 2 ;;
    --ws) SIM_WS="${2:?}"; shift 2 ;;
    --name) SIM_NAME="${2:?}"; shift 2 ;;
    --wait) WAIT="${2:?}"; shift 2 ;;
    --drive-timeout) DRIVE_TIMEOUT="${2:?}"; shift 2 ;;
    --min-distance) MIN_DIST="${2:?}"; shift 2 ;;
    --accept-distance-only) ACCEPT_DIST=1; shift ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) sim_die "unknown option '$1' (see --help)" ;;
  esac
done
case "$PLANNER" in stock|diffusion_planner) ;; *) sim_die "--planner must be stock or diffusion_planner" ;; esac
case "$ROUTE" in short|medium|long) ;; *) sim_die "--route must be short, medium or long" ;; esac
sim_dds_env   # validates --dds
[[ "$SIM_NAME" =~ ^ttaw- ]] || sim_die "container name must start with ttaw-"
[ -f "$AUTOWARE_DATA/maps/$MAP/lanelet2_map.osm" ] || sim_die "map $AUTOWARE_DATA/maps/$MAP missing (run scripts/data/fetch_autoware_samples.sh)"
if [ "$PLANNER" = diffusion_planner ]; then
  [ -f "$AUTOWARE_DATA/ml_models/diffusion_planner/v5.0/diffusion_planner_encoder.onnx" ] || sim_die "diffusion planner models missing (run scripts/data/fetch_ml_models.sh)"
fi
[ -d "$SIM_WS/install" ] || sim_log "WARNING: $SIM_WS/install does not exist: the prebuilt image packages will be used (NOT the pinned baseline); run scripts/autoware/build_overlay.sh"

DLABEL=""; [ "$DUMMY" != 0 ] && DLABEL="_dummy${DUMMY%.*}"
sim_new_run_dir "planning_${PLANNER}_${ROUTE}${DLABEL}${LABEL:+_$LABEL}"
trap 'sim_container_down' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM   # a trapped signal must END the script (the EXIT trap then stops the container once)

sim_container_up
sim_provenance

LAUNCH_ARGS=(ros2 launch autoware_launch planning_simulator.launch.xml
  "map_path:=/root/autoware_data/maps/$MAP" vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit
  "rviz:=$([ "$RVIZ" = 1 ] && echo true || echo false)")
TIMING_RE='/planning/.*/debug/processing_time_ms$|diffusion_planner.*debug/inference_time_ms$|diffusion_planner.*debug/processing_time_ms$'
if [ "$PLANNER" = diffusion_planner ]; then
  LAUNCH_ARGS+=(planning_setting:=diffusion_planner)
  # autoware_planning_launch starts a demo_nodes_cpp/parameter_blackboard for the diffusion planner; the image does not ship it.
  if ! sim_exec bash -c 'ros2 pkg prefix demo_nodes_cpp >/dev/null 2>&1'; then
    [ "${TTAW_SIM_APT:-1}" = 1 ] || sim_die "ros-humble-demo-nodes-cpp is missing and TTAW_SIM_APT=0"
    sim_log "installing ros-humble-demo-nodes-cpp inside the container (apt, no sudo; the image lacks it)"
    sim_exec bash -c "(apt-get update -qq && apt-get install -y -qq --no-install-recommends ros-humble-demo-nodes-cpp) >$SIM_RUN_CDIR/apt.log 2>&1" \
      || sim_die "apt install failed, see $SIM_RUN_DIR/apt.log"
  fi
  if [ "$CUDA_GRAPH" = 1 ]; then
    sim_exec bash -c "sed 's/use_cuda_graph: false/use_cuda_graph: true/' \$(ros2 pkg prefix autoware_diffusion_planner)/share/autoware_diffusion_planner/config/diffusion_planner.param.yaml >$SIM_RUN_CDIR/dp_cuda_graph.param.yaml"
    LAUNCH_ARGS+=("diffusion_planner_param_path:=$SIM_RUN_CDIR/dp_cuda_graph.param.yaml")
  fi
fi
LAUNCH_ARGS+=("${EXTRA[@]}")
echo "${LAUNCH_ARGS[*]}" >"$SIM_RUN_DIR/launch_command.txt"
sim_log "launch: ${LAUNCH_ARGS[*]}"

sim_gpu_sampler_start
sim_launch_bg launch "${LAUNCH_ARGS[@]}"
SECONDS_START=$SECONDS
if ! sim_wait_stack "$WAIT" /api/localization/initialize /api/routing/set_route_points /api/operation_mode/change_to_autonomous; then
  sim_error_summary launch; sim_gpu_summary; exit 2
fi
if [ "$PLANNER" = diffusion_planner ]; then
  # the node is a lifecycle-less component: give the TensorRT engines time to load (first start builds them, ~35 s)
  for _ in $(seq 1 40); do
    sim_exec bash -c "ros2 node list 2>/dev/null | grep -q diffusion_planner_node" && break; sleep 3
  done
fi
echo "stack_start_s: $((SECONDS - SECONDS_START))" >>"$SIM_RUN_DIR/provenance.txt"

if [ "$DRIVE" = 0 ]; then
  sim_log "stack is up; --no-drive. Drive it with: scripts/autoware/run.sh --name $SIM_NAME --exec -- python3 /ttaw_scripts/drive_planning_sim.py --route $ROUTE"
  trap - EXIT; if [ -n "${SIM_GPU_PID:-}" ]; then kill "$SIM_GPU_PID" 2>/dev/null || true; fi; exit 0
fi

DRIVE_ARGS=(--route "$ROUTE" --min-distance "$MIN_DIST" --drive-timeout "$DRIVE_TIMEOUT" --timing "$TIMING_RE" --report "$SIM_RUN_CDIR/drive.json")
[ -n "$START" ] && DRIVE_ARGS+=(--start "$START")
[ -n "$GOAL" ] && DRIVE_ARGS+=(--goal "$GOAL")
[ "$DUMMY" != 0 ] && DRIVE_ARGS+=(--dummy-vehicle "$DUMMY")
[ "$ACCEPT_DIST" = 1 ] && DRIVE_ARGS+=(--accept-distance-only)
(sleep 20; sim_gpu_apps) &
APPS_PID=$!
rc=0
sim_exec python3 /ttaw_scripts/drive_planning_sim.py "${DRIVE_ARGS[@]}" >"$SIM_RUN_DIR/drive.log" 2>&1 || rc=$?
wait "$APPS_PID" 2>/dev/null || true
grep -E '^\[drive\]' "$SIM_RUN_DIR/drive.log" || true
sim_gpu_summary
sim_error_summary launch
sim_log "drive exit code $rc; results in $SIM_RUN_DIR (drive.json, drive.log, gpu_summary.txt, launch_errors.txt)"
python3 - "$SIM_RUN_DIR/drive.json" <<'EOF' || true
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print("no drive.json:", e); sys.exit(0)
print(f"RESULT criterion={r.get('criterion')} success={r['success']} reason={r.get('reason')!r} travelled={r.get('travelled_m')} m in {r.get('drive_s')} s, v_max={r.get('v_max_mps')} m/s, route_state={r.get('route_state_final')}")
for t, s in sorted(r.get("rate_stats", {}).items()):
    print(f"RATE  {t}: {s.get('wall_hz')} Hz (p50 {s.get('period_ms_p50')} ms, p95 {s.get('period_ms_p95')} ms, max {s.get('period_ms_max')} ms, n={s.get('n')})")
for t, s in sorted(r.get("timing_stats", {}).items()):
    print(f"TIME  {t}: median {s['median']} mean {s['mean']} p95 {s['p95']} max {s['max']} ms (n={s['n']})")
EOF
exit "$rc"
