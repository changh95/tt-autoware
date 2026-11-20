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
#     --backend tensorrt|tt               Diffusion Planner backend (default tensorrt = the Phase 0 baseline). tt = Phase 1: the planner node
#                                         sends the 15 input tensors to the Tenstorrent server (model.backend: "tt") instead of running TensorRT.
#                                         tt implies --planner diffusion_planner and changes three defaults: --name ttaw-aw-psim-tt,
#                                         --ws $TTAW_HOME/aw_ws_tt (the Phase 1 staging workspace, built by overlay_sync.sh; it holds the
#                                         patched planner, so provenance says BASELINE: NO (planner patched ...)). Under tt the script
#                                         (1) refuses to start while any OTHER ttaw-aw-* container runs (a second Autoware stack disturbs both;
#                                         it never stops them), (2) skips the encoder-ONNX check and checks that diffusion_planner.param.json
#                                         exists instead, (3) generates the parameter file (stock diffusion_planner.param.yaml with
#                                         model.backend: "tt" and model.tt.server_url, make_tt_param.py) and passes it as
#                                         diffusion_planner_param_path:=..., (4) checks GET /health of the server from inside the container before
#                                         launching (TTAW_SIM_TT_HEALTH=0 skips it). Not combinable with --cuda-graph.
#                                         TTAW_SIM_ALLOW_OTHER_STACKS=1 turns refusal (1) into a warning (an idle RViz session of the owner
#                                         is the case it exists for; without it the default stays "refuse").
#     --tt-url URL                        server URL under --backend tt (default http://tt-model-diffusion-planner-p150-default:20000, the name
#                                         scripts/tt/ttserve.sh start ... --attach-net ttaw makes reachable from the ttaw network)
#     --no-gpu                            start the container WITHOUT a GPU device (run.sh --no-gpu), set CUDA_VISIBLE_DEVICES empty in it and do not
#                                         sample the host GPU; provenance records both and the absence of /dev/nvidia* (Phase 1 CUDA-free runs)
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
#     --ws DIR                            overlay workspace (default $TTAW_HOME/aw_ws, built by build_overlay.sh; aw_ws_tt under --backend tt)
#     --name NAME                         container name (default ttaw-aw-sim; ttaw-aw-psim-tt under --backend tt)
#     --wait SEC                          stack start-up limit (default 150)
#     --drive-timeout SEC                 driving limit (default 240)
#     --min-distance M                    distance criterion: the ego travelled at least this far (default 50)
#     --accept-distance-only              exit 0 also when only the distance criterion was met, i.e. the vehicle drove >= --min-distance but the
#                                         route never reached ARRIVED (default: that is DISTANCE_ONLY and exits 1; only ARRIVED exits 0)
#     --label TEXT                        suffix of the run directory
#     -h, --help
#
# OUTPUT  $TTAW_HOME/logs/aw_sim/<UTC>_<label>/ : launch.log, drive.json (+_odom.csv), gpu.csv, gpu_summary.txt,
#         gpu_apps.txt, provenance.txt (BASELINE: yes only when the overlay from build_overlay.sh is used; NO (planner patched ...) for the
#         Phase 1 TT variant; no gpu.csv / gpu_apps.txt under --no-gpu; under --backend tt also dp_tt.param.yaml and tt_health.txt), launch_errors.txt.
#         Exit code 0 = the route state became ARRIVED (with --dummy-vehicle: the vehicle stopped before it; with --accept-distance-only also
#         "drove >= --min-distance"). The RESULT line names the criterion: ARRIVED, DISTANCE_ONLY (drove, did not arrive), DUMMY_STOP or NONE.
#
# PHASE 1 (--backend tt)  needs the staging workspace built by scripts/autoware/overlay_sync.sh (init, apply, build) and a healthy server
#   (scripts/tt/ttserve.sh start diffusion-planner --attach-net ttaw, or the fake server of the rehearsal). Details: docs/phase1/README.md.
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
BACKEND=tensorrt; TT_URL=""; TT_URL_DEFAULT=http://tt-model-diffusion-planner-p150-default:20000; WS_SET=0; NAME_SET=0; PLANNER_SET=0
MAP=sample-map-planning; WAIT=150; DRIVE_TIMEOUT=240; MIN_DIST=50; ACCEPT_DIST=0; LABEL=""
EXTRA=()
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --planner) PLANNER="${2:?}"; PLANNER_SET=1; shift 2 ;;
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --no-gpu) SIM_GPU=0; shift ;;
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
    --ws) SIM_WS="${2:?}"; WS_SET=1; shift 2 ;;
    --name) SIM_NAME="${2:?}"; NAME_SET=1; shift 2 ;;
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
case "$BACKEND" in tensorrt|tt) ;; *) sim_die "--backend must be tensorrt or tt" ;; esac
if [ "$BACKEND" = tt ]; then
  [ "$PLANNER_SET" = 0 ] || [ "$PLANNER" = diffusion_planner ] || sim_die "--backend tt implies --planner diffusion_planner (got --planner $PLANNER)"
  PLANNER=diffusion_planner
  [ "$CUDA_GRAPH" = 0 ] || sim_die "--cuda-graph is a TensorRT option and cannot be combined with --backend tt"
  [ "$NAME_SET" = 1 ] || SIM_NAME=ttaw-aw-psim-tt
  [ "$WS_SET" = 1 ] || SIM_WS="$TTAW_HOME/aw_ws_tt"
  [ -n "$TT_URL" ] || TT_URL="$TT_URL_DEFAULT"
else
  [ -z "$TT_URL" ] || sim_die "--tt-url needs --backend tt"
fi
case "$PLANNER" in stock|diffusion_planner) ;; *) sim_die "--planner must be stock or diffusion_planner" ;; esac
case "$ROUTE" in short|medium|long) ;; *) sim_die "--route must be short, medium or long" ;; esac
sim_dds_env   # validates --dds
[[ "$SIM_NAME" =~ ^ttaw- ]] || sim_die "container name must start with ttaw-"
[ -f "$AUTOWARE_DATA/maps/$MAP/lanelet2_map.osm" ] || sim_die "map $AUTOWARE_DATA/maps/$MAP missing (run scripts/data/fetch_autoware_samples.sh)"
if [ "$BACKEND" = tt ]; then
  # no ONNX files are read under tt, only the args file (core.cpp load_model); the server holds the weights
  [ -f "$AUTOWARE_DATA/ml_models/diffusion_planner/v5.0/diffusion_planner.param.json" ] || sim_die "diffusion_planner.param.json missing under $AUTOWARE_DATA/ml_models/diffusion_planner/v5.0 (run scripts/data/fetch_ml_models.sh)"
  # one simulator stack at a time (SC:53-55); never reach SC:68-71 (docker stop of a same-named container) for somebody else's container
  others="$(sim_other_stacks | paste -sd' ' -)" || sim_die "cannot list the running containers (docker ps failed)"
  if [ -n "$others" ]; then
    [ "${TTAW_SIM_ALLOW_OTHER_STACKS:-0}" = 1 ] || sim_die "refusing to start: other ttaw-aw-* containers are running: $others (a second Autoware stack disturbs both; this script does not stop them; TTAW_SIM_ALLOW_OTHER_STACKS=1 starts next to them anyway)"
    sim_log "WARNING: TTAW_SIM_ALLOW_OTHER_STACKS=1: starting next to the running ttaw-aw-* containers: $others (not touched; the host CPU is shared, check the load)"
  fi
elif [ "$PLANNER" = diffusion_planner ]; then
  [ -f "$AUTOWARE_DATA/ml_models/diffusion_planner/v5.0/diffusion_planner_encoder.onnx" ] || sim_die "diffusion planner models missing (run scripts/data/fetch_ml_models.sh)"
fi
if [ "$BACKEND" = tt ]; then
  [ -d "$SIM_WS/install" ] || sim_die "$SIM_WS/install does not exist: build the Phase 1 variant first (scripts/autoware/overlay_sync.sh init, apply, build)"
elif [ ! -d "$SIM_WS/install" ]; then
  sim_log "WARNING: $SIM_WS/install does not exist: the prebuilt image packages will be used (NOT the pinned baseline); run scripts/autoware/build_overlay.sh"
fi

DLABEL=""; [ "$DUMMY" != 0 ] && DLABEL="_dummy${DUMMY%.*}"
sim_new_run_dir "planning_${PLANNER}$([ "$BACKEND" = tt ] && echo _tt)_${ROUTE}${DLABEL}${LABEL:+_$LABEL}"
trap 'sim_container_down' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM   # a trapped signal must END the script (the EXIT trap then stops the container once)

sim_container_up
sim_provenance
echo "planner: $PLANNER backend: $BACKEND${TT_URL:+ tt_url: $TT_URL} gpu: $SIM_GPU" >>"$SIM_RUN_DIR/provenance.txt"

LAUNCH_ARGS=(ros2 launch autoware_launch planning_simulator.launch.xml
  "map_path:=/root/autoware_data/maps/$MAP" vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit
  "rviz:=$([ "$RVIZ" = 1 ] && echo true || echo false)")
TIMING_RE='/planning/.*/debug/processing_time_ms$|diffusion_planner.*debug/inference_time_ms$|diffusion_planner.*debug/processing_time_ms$'
if [ "$PLANNER" = diffusion_planner ]; then
  LAUNCH_ARGS+=(planning_setting:=diffusion_planner)
  if [ "$BACKEND" = tt ]; then
    # before the apt step below: a missing server must fail in seconds, not after the apt install
    if [ "${TTAW_SIM_TT_HEALTH:-1}" = 1 ]; then
      sim_log "checking $TT_URL/health from inside the container"
      sim_exec python3 -c 'import json, sys, urllib.request
url = sys.argv[1].rstrip("/") + "/health"
try:
    body = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=5).read().decode()
    ok = json.loads(body).get("status") == "ok"
except Exception as exc:
    body, ok = "%s: %s" % (type(exc).__name__, exc), False
print("GET %s -> %s" % (url, body.strip()[:300]))
sys.exit(0 if ok else 1)' "$TT_URL" >"$SIM_RUN_DIR/tt_health.txt" 2>&1 || { cat "$SIM_RUN_DIR/tt_health.txt" >&2
        sim_die "the TT server at $TT_URL is not healthy (start it: scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw; TTAW_SIM_TT_HEALTH=0 skips this check)"; }
      sim_log "$(cat "$SIM_RUN_DIR/tt_health.txt")"
    else
      sim_log "WARNING: TTAW_SIM_TT_HEALTH=0: the server health check is skipped"
    fi
    sim_exec bash -c 'python3 /ttaw_scripts/make_tt_param.py --src "$(ros2 pkg prefix autoware_planning_config)/share/autoware_planning_config/config/neural_net_planner/diffusion_planner.param.yaml" --dst "$0/dp_tt.param.yaml" --server-url "$1"' \
      "$SIM_RUN_CDIR" "$TT_URL" || sim_die "could not generate the tt parameter file"
    LAUNCH_ARGS+=("diffusion_planner_param_path:=$SIM_RUN_CDIR/dp_tt.param.yaml")
  fi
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
  # the node is a lifecycle-less component: give the TensorRT engines time to load (first start builds them, ~35 s; none under tt)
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
