#!/usr/bin/env bash
# run_rviz_sim.sh - interactive planning simulator with RViz on this machine's X11 display (TensorRT on the GPU, or --backend tt: the planner
# runs on the Tenstorrent p150a).
#
# Brings up the planning simulator (sample-map-planning) and RViz and leaves everything running; nothing is driven until you do it:
#   start      toolbar "2D Pose Estimate": click on a lane (snapped to the lane centre and heading, see below)
#   goal       toolbar "2D Goal Pose": click (a drag is optional, see below)
#   go         "AUTO" in the Autoware State panel
#   others     toolbar "Add Car" (3 m/s), "Add Pedestrian", "Add Bus", "Delete All Objects"
# Differences from a plain 'run_planning_sim.sh --no-drive --rviz':
#   * the mission planner runs with enable_correct_goal_pose: true, so a goal clicked WITHOUT a drag is snapped to the lane centre and
#     lane heading. With the stock value (false) a click without a drag gives heading 0 (east) and the planner refuses it with
#     "Goal's footprint exceeds lane! Goal is not valid!" (the click is received, no route appears). The change is a read-only bind mount
#     of a patched copy of mission_planner.param.yaml inside the container; $TTAW_HOME/aw_ws is not touched.
#   * "2D Pose Estimate" is snapped to the lane under the click (position onto the centre line, heading = lane heading, map elevation) by
#     snap_initialpose.py. Needed because the mission planner can only route from an ego pose whose heading fits the lane (more than ~60
#     degrees off: "The planned route is empty" for every goal), and a click without a drag has heading 0. --no-snap turns it off.
#   * rviz_assist.py (inside the container) fixes what RViz and the simulator do not: a "2D Goal Pose" the planner refuses as a reroute while a
#     route exists (the click looked ignored) stops, clears the route and sets the new one; "Add Car" (speed above 0) drives along the lane;
#     "Add Pedestrian" with the default speed 0 walks at 1.2 m/s; 10 dummy cars roam the map by themselves and keep their distance to each
#     other, the ego and pedestrians; a collision of the ego with an object is logged and shown in RViz (red box + text); "Initialize with GNSS"
#     (not supported by the simulator, it leaves the localization UNINITIALIZED) re-initializes at the last pose; the map comes back after
#     RViz's Reset (the map displays read a periodically republished copy: patch_rviz_config.py, a bind-mounted copy of autoware.rviz).
#     RViz's Reset button also starts the scene over: the ego goes back to its start pose (the last 2D Pose Estimate), the goal and the route
#     are cleared (rviz_reset_watch.py on the host sees the click, rviz_assist.py does it).
#     Details and limits: the header of rviz_assist.py. --no-assist skips all of it (and the RViz patch).
#   * the middle/right mouse buttons are swapped while RViz has the focus (middle = zoom, right = pan), see rviz_mouse.sh; --no-mouse skips it.
# Stop with:  docker stop <name>   (and scripts/autoware/rviz_mouse.sh stop, scripts/autoware/rviz_reset_watch.py stop)
#
# USAGE  scripts/autoware/run_rviz_sim.sh [--planner diffusion_planner|stock] [--backend tensorrt|tt] [--name ttaw-aw-viz] [--no-mouse] [--no-snap]
#                                          [--no-assist] [--traffic N] [--strict-goal] [--ped-speed M/S] [--tt-url URL]
#   --backend tt    the Diffusion Planner node sends its inputs to the Tenstorrent server instead of running TensorRT (Phase 1). Uses the
#                   staging workspace $TTAW_HOME/aw_ws_tt and starts the server when none is healthy (scripts/tt/ttserve.sh start diffusion-planner
#                   --wait 1500 --attach-net ttaw: takes the shared chip lock, minutes). The container keeps the GPU device for RViz's OpenGL
#                   only; CUDA_VISIBLE_DEVICES is empty in it, so the planner cannot use CUDA. The server keeps running after the session:
#                   stop it with scripts/tt/ttserve.sh stop diffusion-planner.
#   --tt-url URL    server URL as seen from the container (default http://tt-model-diffusion-planner-p150-default:20000)
#   --traffic N     number of roaming dummy cars (default 10, 0 = none; Delete All Objects removes them, see rviz_assist.py)
#   --ped-speed V   walking speed of a pedestrian added with speed 0 (default 1.2, 0 = leave it standing)
#   --strict-goal   keep the stock enable_correct_goal_pose: false (goals need a drag in the lane direction)
#   Anything after -- is passed to run_planning_sim.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "run_rviz_sim.sh: $*" >&2; exit 1; }

PLANNER=diffusion_planner; BACKEND=tensorrt; TT_URL=http://tt-model-diffusion-planner-p150-default:20000; TT_CONT=tt-model-diffusion-planner-p150-default
NAME=ttaw-aw-viz; MOUSE=1; SNAP=1; ASSIST=1; STRICT=0; PED_SPEED=1.2; TRAFFIC=10; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --planner) PLANNER="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --no-mouse) MOUSE=0; shift ;;
    --no-snap) SNAP=0; shift ;;
    --no-assist) ASSIST=0; shift ;;
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --ped-speed) PED_SPEED="${2:?}"; shift 2 ;;
    --traffic) TRAFFIC="${2:?}"; shift 2 ;;
    --strict-goal) STRICT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done
case "$PLANNER" in stock|diffusion_planner) ;; *) die "--planner must be stock or diffusion_planner" ;; esac
case "$BACKEND" in tensorrt|tt) ;; *) die "--backend must be tensorrt or tt" ;; esac
[[ "$TRAFFIC" =~ ^[0-9]+$ ]] || die "--traffic must be a number (0 = no roaming cars)"
[ "$BACKEND" = tensorrt ] || [ "$PLANNER" = diffusion_planner ] || die "--backend tt needs --planner diffusion_planner"
[[ "$NAME" =~ ^ttaw- ]] || die "container name must start with ttaw-"
[ -n "${DISPLAY:-}" ] && [ -d /tmp/.X11-unix ] || die "needs an X11 session (DISPLAY, /tmp/.X11-unix)"

WS="${SIM_WS:-$TTAW_HOME/aw_ws}"
[ "$BACKEND" = tt ] && WS="${SIM_WS:-$TTAW_HOME/aw_ws_tt}"
LOG_ROOT="${SIM_LOG_ROOT:-$TTAW_HOME/logs/aw_sim}"
REL=autoware_planning_config/share/autoware_planning_config/config/mission_planning/mission_planner/mission_planner.param.yaml
SRC="$WS/install/$REL"
[ -f "$SRC" ] || die "$SRC missing (build the overlay: scripts/autoware/build_overlay.sh; the tt staging workspace: scripts/autoware/overlay_sync.sh init, apply, build)"
mkdir -p "$LOG_ROOT" "$TTAW_HOME/tmp/rviz_sim"

MOUNTS=(-v "$SCRIPT_DIR:/ttaw_scripts:ro" -v "$LOG_ROOT:/ttaw_logs")
if [ "$STRICT" = 0 ]; then
  PATCHED="$TTAW_HOME/tmp/rviz_sim/mission_planner.param.yaml"
  grep -q 'enable_correct_goal_pose:' "$SRC" || die "enable_correct_goal_pose not found in $SRC (parameter renamed?)"
  sed 's/\(enable_correct_goal_pose:\) *false/\1 true/' "$SRC" >"$PATCHED"
  grep -q 'enable_correct_goal_pose: *true' "$PATCHED" || die "could not patch enable_correct_goal_pose in $PATCHED"
  MOUNTS+=(-v "$PATCHED:/ws/install/$REL:ro")
fi

if [ "$ASSIST" = 1 ]; then
  RVIZ_REL=autoware_launch/share/autoware_launch/rviz/autoware.rviz
  [ -f "$WS/install/$RVIZ_REL" ] || die "$WS/install/$RVIZ_REL missing"
  python3 "$SCRIPT_DIR/patch_rviz_config.py" "$WS/install/$RVIZ_REL" "$TTAW_HOME/tmp/rviz_sim/autoware.rviz" >&2 || die "could not patch autoware.rviz (--no-assist starts RViz unpatched)"
  MOUNTS+=(-v "$TTAW_HOME/tmp/rviz_sim/autoware.rviz:/ws/install/$RVIZ_REL:ro")
fi

# a container of this name from an earlier session is replaced (ours: the name must start with ttaw-)
if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = true ]; then
  echo "[rviz_sim] stopping the running container $NAME" >&2
  docker stop -t 30 "$NAME" >/dev/null
fi
docker rm "$NAME" >/dev/null 2>&1 || true

CENV=(-e CYCLONEDDS_URI=file:///ttaw_scripts/cyclonedds_ttaw_unicast.xml)
[ "$BACKEND" = tt ] && CENV+=(-e CUDA_VISIBLE_DEVICES=)     # the GPU device stays for RViz's OpenGL; no CUDA compute for the planner
echo "[rviz_sim] starting container $NAME (GPU device for RViz, X11 $DISPLAY, planner $PLANNER, backend $BACKEND, workspace $WS)" >&2
TTAW_AW_QUIET=1 "$SCRIPT_DIR/run.sh" --detach --name "$NAME" --ws "$WS" --x11 "${CENV[@]}" "${MOUNTS[@]}" >/dev/null

if [ "$BACKEND" = tt ]; then
  # no `curl | grep -q` here: under pipefail grep -q closing the pipe early makes curl fail (SIGPIPE) and the test wrongly negative
  health="$(curl -fsS -m 3 http://127.0.0.1:20000/health 2>/dev/null || true)"
  if grep -q '"status" *: *"ok"' <<<"$health"; then
    echo "[rviz_sim] the TT server is already healthy: $health" >&2
  else
    echo "[rviz_sim] starting the TT server (takes the shared chip lock; first boot of a session takes minutes)" >&2
    rc=0; "$SCRIPT_DIR/../tt/ttserve.sh" start diffusion-planner --wait 1500 --attach-net ttaw >&2 || rc=$?
    # rc 4 = READY but the network attach failed: the docker network connect below does it again
    [ "$rc" = 0 ] || [ "$rc" = 4 ] || die "the TT server did not become ready (exit $rc; scripts/tt/ttserve.sh status diffusion-planner)"
  fi
  docker network connect ttaw "$TT_CONT" >/dev/null 2>&1 || true      # already attached is fine
fi

BARGS=(--backend "$BACKEND"); [ "$BACKEND" = tt ] && BARGS+=(--tt-url "$TT_URL" --ws "$WS")
"$SCRIPT_DIR/run_planning_sim.sh" --reuse --no-drive --rviz --planner "$PLANNER" "${BARGS[@]}" --name "$NAME" --label rviz_interactive "${EXTRA[@]}"

if [ "$STRICT" = 0 ]; then
  v="$(docker exec "$NAME" bash -c 'source /opt/ros/humble/setup.bash; source /ws/install/setup.bash 2>/dev/null; ros2 param get /planning/mission_planning/mission_planner enable_correct_goal_pose 2>&1 | head -1' || true)"
  echo "[rviz_sim] mission_planner enable_correct_goal_pose: $v" >&2
fi
if [ "$SNAP" = 1 ]; then
  docker exec -d "$NAME" bash -c 'source /opt/ros/humble/setup.bash; source /opt/autoware/setup.bash 2>/dev/null; source /ws/install/setup.bash 2>/dev/null; exec python3 /ttaw_scripts/snap_initialpose.py >/ttaw_logs/snap_initialpose.log 2>&1'
  echo "[rviz_sim] snapping 2D Pose Estimate to the lane (log: $LOG_ROOT/snap_initialpose.log)" >&2
fi
if [ "$ASSIST" = 1 ]; then
  docker exec -d "$NAME" bash -c "source /opt/ros/humble/setup.bash; source /opt/autoware/setup.bash 2>/dev/null; source /ws/install/setup.bash 2>/dev/null; exec python3 /ttaw_scripts/rviz_assist.py --ped-speed $PED_SPEED --traffic $TRAFFIC >/ttaw_logs/rviz_assist.log 2>&1"
  echo "[rviz_sim] rviz_assist: goal clicks, lane-following cars, $TRAFFIC roaming cars, walking pedestrians, collision report, GNSS-init recovery, map relay (log: $LOG_ROOT/rviz_assist.log)" >&2
fi
[ "$MOUSE" = 1 ] && "$SCRIPT_DIR/rviz_mouse.sh" start || true
if [ "$ASSIST" = 1 ]; then       # RViz's Reset button also puts the ego, the goal and the route back (rviz_reset_watch.py touches a file, rviz_assist.py does the reset)
  SIM_LOG_ROOT="$LOG_ROOT" python3 "$SCRIPT_DIR/rviz_reset_watch.py" start >&2 \
    || echo "[rviz_sim] rviz_reset_watch did not start: the Reset button only clears RViz's displays (the topic /ttaw/reset still resets the scene)" >&2
fi
echo "[rviz_sim] up. Stop with: docker stop $NAME ; $SCRIPT_DIR/rviz_mouse.sh stop ; $SCRIPT_DIR/rviz_reset_watch.py stop$([ "$BACKEND" = tt ] && echo " ; $SCRIPT_DIR/../tt/ttserve.sh stop diffusion-planner")" >&2
