#!/usr/bin/env bash
# run_rviz_sim.sh - interactive planning simulator with RViz on this machine's X11 display (GPU, TensorRT).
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
#   * the middle/right mouse buttons are swapped while RViz has the focus (middle = zoom, right = pan), see rviz_mouse.sh; --no-mouse skips it.
# Stop with:  docker stop <name>   (and scripts/autoware/rviz_mouse.sh stop)
#
# USAGE  scripts/autoware/run_rviz_sim.sh [--planner diffusion_planner|stock] [--name ttaw-aw-viz] [--no-mouse] [--no-snap] [--strict-goal]
#   --strict-goal   keep the stock enable_correct_goal_pose: false (goals need a drag in the lane direction)
#   Anything after -- is passed to run_planning_sim.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "run_rviz_sim.sh: $*" >&2; exit 1; }

PLANNER=diffusion_planner; NAME=ttaw-aw-viz; MOUSE=1; SNAP=1; STRICT=0; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --planner) PLANNER="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --no-mouse) MOUSE=0; shift ;;
    --no-snap) SNAP=0; shift ;;
    --strict-goal) STRICT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done
case "$PLANNER" in stock|diffusion_planner) ;; *) die "--planner must be stock or diffusion_planner" ;; esac
[[ "$NAME" =~ ^ttaw- ]] || die "container name must start with ttaw-"
[ -n "${DISPLAY:-}" ] && [ -d /tmp/.X11-unix ] || die "needs an X11 session (DISPLAY, /tmp/.X11-unix)"

WS="${SIM_WS:-$TTAW_HOME/aw_ws}"
LOG_ROOT="${SIM_LOG_ROOT:-$TTAW_HOME/logs/aw_sim}"
REL=autoware_planning_config/share/autoware_planning_config/config/mission_planning/mission_planner/mission_planner.param.yaml
SRC="$WS/install/$REL"
[ -f "$SRC" ] || die "$SRC missing (build the overlay: scripts/autoware/build_overlay.sh)"
mkdir -p "$LOG_ROOT" "$TTAW_HOME/tmp/rviz_sim"

MOUNTS=(-v "$SCRIPT_DIR:/ttaw_scripts:ro" -v "$LOG_ROOT:/ttaw_logs")
if [ "$STRICT" = 0 ]; then
  PATCHED="$TTAW_HOME/tmp/rviz_sim/mission_planner.param.yaml"
  grep -q 'enable_correct_goal_pose:' "$SRC" || die "enable_correct_goal_pose not found in $SRC (parameter renamed?)"
  sed 's/\(enable_correct_goal_pose:\) *false/\1 true/' "$SRC" >"$PATCHED"
  grep -q 'enable_correct_goal_pose: *true' "$PATCHED" || die "could not patch enable_correct_goal_pose in $PATCHED"
  MOUNTS+=(-v "$PATCHED:/ws/install/$REL:ro")
fi

# a container of this name from an earlier session is replaced (ours: the name must start with ttaw-)
if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = true ]; then
  echo "[rviz_sim] stopping the running container $NAME" >&2
  docker stop -t 30 "$NAME" >/dev/null
fi
docker rm "$NAME" >/dev/null 2>&1 || true

echo "[rviz_sim] starting container $NAME (GPU, X11 $DISPLAY)" >&2
TTAW_AW_QUIET=1 "$SCRIPT_DIR/run.sh" --detach --name "$NAME" --ws "$WS" --x11 \
  -e CYCLONEDDS_URI=file:///ttaw_scripts/cyclonedds_ttaw_unicast.xml "${MOUNTS[@]}" >/dev/null

"$SCRIPT_DIR/run_planning_sim.sh" --reuse --no-drive --rviz --planner "$PLANNER" --name "$NAME" --label rviz_interactive "${EXTRA[@]}"

if [ "$STRICT" = 0 ]; then
  v="$(docker exec "$NAME" bash -c 'source /opt/ros/humble/setup.bash; source /ws/install/setup.bash 2>/dev/null; ros2 param get /planning/mission_planning/mission_planner enable_correct_goal_pose 2>&1 | head -1' || true)"
  echo "[rviz_sim] mission_planner enable_correct_goal_pose: $v" >&2
fi
if [ "$SNAP" = 1 ]; then
  docker exec -d "$NAME" bash -c 'source /opt/ros/humble/setup.bash; source /opt/autoware/setup.bash 2>/dev/null; source /ws/install/setup.bash 2>/dev/null; exec python3 /ttaw_scripts/snap_initialpose.py >/ttaw_logs/snap_initialpose.log 2>&1'
  echo "[rviz_sim] snapping 2D Pose Estimate to the lane (log: $LOG_ROOT/snap_initialpose.log)" >&2
fi
[ "$MOUSE" = 1 ] && "$SCRIPT_DIR/rviz_mouse.sh" start || true
echo "[rviz_sim] up. Stop with: docker stop $NAME ; $SCRIPT_DIR/rviz_mouse.sh stop" >&2
