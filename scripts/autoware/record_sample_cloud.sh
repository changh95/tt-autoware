#!/usr/bin/env bash
# record_sample_cloud.sh - record the Phase 3 standalone-replay INPUT of the Autoware sample bag: the concatenated lidar cloud, the TF and the ego state, as an
# uncompressed rosbag2 (sqlite3) under $TTAW_HOME/data/bags/aw_sample_cloud (never in git, about 1 GB for 299 clouds of 3.3 MB).
#
# Why: the sample bag carries raw Velodyne packets; the CenterPoint node's input (/sensing/lidar/concatenated/pointcloud) is made by the sensing stack (decoder, crop,
# concatenation) and its pose by the localization stack (GNSS pose initialisation, NDT, EKF). A standalone node replay needs only the finished cloud and the TF.
# How (recon of Phase 3): a GPU-less logging simulator WITHOUT the perception, planning and control modules (perception:=false planning:=false control:=false; no CUDA user is
# left, the container has no GPU device), the pose initialised from GNSS by monitor_sim_topics.py --init-gnss, `ros2 bag record --use-sim-time` started BEFORE the player
# (storage time = the bag clock, header stamps 2020-04-03; the replay uses ros2 bag play --clock, the bag carries NO /clock), the sample bag played at 1.0.
# The clouds do not depend on the perception backend: two independent recordings gave 299/299 equal stamps and point counts (recon), the same stamps as the TensorRT
# logging run, so a TensorRT or TT replay of this bag sees the very clouds the logging simulator's CenterPoint sees.
# Recorded topics: /sensing/lidar/concatenated/pointcloud (best_effort, depth 5 as offered), /tf, /tf_static (transient_local), /localization/kinematic_state,
# /localization/acceleration. The first ~3.3 s (34 clouds) have no map->base_link (localization is not up yet): that is the same live; both backends skip those frames.
#
# USAGE   scripts/autoware/record_sample_cloud.sh [--out DIR] [--force] [--name NAME] [--wait S] [--bag DIR] [--map NAME] [--ws DIR] [--dry-run]
#   --out DIR   default $TTAW_HOME/data/bags/aw_sample_cloud (must not exist unless --force, which renames an existing one to <out>.old.<epoch>)
#   --name      container name (default ttaw-p3-rec; ttaw- prefix, not ttaw-aw-)         --ws   workspace (default $TTAW_HOME/aw_ws, the pinned baseline; only ROS logs are written to it)
# Output  <out>/ : the bag (metadata.yaml, *.db3) and record_logs/ (launch.log, rec.log, bag.log, monitor.json, provenance.txt, record_summary.txt)
# Exit    0 recorded and checked (>= 290 clouds, TF present); 1 the recording is incomplete (kept next to <out> as <out>.incomplete); 2 the stack did not come up; 3 refused
# Needs   the Autoware image, scripts/data/fetch_autoware_samples.sh (map and bag), a host net.core.rmem_max >= 5 MB (the 760 KB top-lidar messages, see run_logging_sim.sh NOTES).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SCRIPT_DIR/sim_common.sh"
OUT="$TTAW_HOME/data/bags/aw_sample_cloud"; FORCE=0; WAIT=180; DRY=0
BAG="$AUTOWARE_DATA/recordings/bags/sample-rosbag"; MAP=sample-map-rosbag
SIM_NAME=ttaw-p3-rec; SIM_GPU=0; SIM_WS="$TTAW_HOME/aw_ws"
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="${2:?}"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --name) SIM_NAME="${2:?}"; shift 2 ;;
    --wait) WAIT="${2:?}"; shift 2 ;;
    --bag) BAG="${2:?}"; shift 2 ;;
    --map) MAP="${2:?}"; shift 2 ;;
    --ws) SIM_WS="${2:?}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) sim_die "unknown option '$1' (see --help)" ;;
  esac
done
[[ "$SIM_NAME" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$SIM_NAME" =~ ^ttaw-aw- ]] || sim_die "container name must start with ttaw- and not with ttaw-aw-"
[ -f "$AUTOWARE_DATA/maps/$MAP/lanelet2_map.osm" ] || sim_die "map $AUTOWARE_DATA/maps/$MAP missing (scripts/data/fetch_autoware_samples.sh)"
[ -f "$BAG/metadata.yaml" ] || sim_die "rosbag $BAG missing (scripts/data/fetch_autoware_samples.sh)"
case "$BAG" in "$AUTOWARE_DATA"/*) BAG_C="/root/autoware_data/${BAG#"$AUTOWARE_DATA"/}" ;; *) sim_die "--bag must be under \$AUTOWARE_DATA ($AUTOWARE_DATA)" ;; esac
[ -d "$SIM_WS/install" ] || sim_die "workspace $SIM_WS/install does not exist"
if [ -e "$OUT" ] && [ "$FORCE" = 0 ] && [ "$DRY" = 0 ]; then echo "record_sample_cloud.sh: REFUSED: $OUT exists (--force renames it)" >&2; exit 3; fi
RMEM_NOW="$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo 0)"
[ "$RMEM_NOW" -ge 5242880 ] || { echo "record_sample_cloud.sh: REFUSED: host net.core.rmem_max=$RMEM_NOW is below 5 MB: the 128-channel top lidar would lose clouds and the recording would be incomplete" >&2; [ "$DRY" = 1 ] || exit 3; }
BAG_DURATION_S="$(python3 - "$BAG/metadata.yaml" <<'EOF'
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"duration:\s*\n\s*nanoseconds:\s*(\d+)", t)
print(f"{int(m.group(1)) / 1e9:.1f}" if m else "30.0")
EOF
)"
WINDOW="$(python3 -c "print(int(float('$BAG_DURATION_S')) + 12)")"      # the monitor only initialises the pose; it ends by itself after the window
REC_TOPICS=(/sensing/lidar/concatenated/pointcloud /tf /tf_static /localization/kinematic_state /localization/acceleration)
LAUNCH_ARGS=(ros2 launch autoware_launch logging_simulator.launch.xml "map_path:=/root/autoware_data/maps/$MAP" vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit rviz:=false
  perception:=false planning:=false control:=false)
sim_dds_env
if [ "$DRY" = 1 ]; then
  echo "# dry run: nothing is started"
  echo "out $OUT   container $SIM_NAME (no GPU)   ws $SIM_WS   bag $BAG_C (${BAG_DURATION_S} s)   monitor window $WINDOW s"
  echo "launch: ${LAUNCH_ARGS[*]}"
  echo "record: ros2 bag record --use-sim-time -o <stage>/bag --qos-profile-overrides-path <qos.yaml: /tf_static reliable transient_local depth 100> ${REC_TOPICS[*]}"
  echo "play:   ros2 bag play $BAG_C -r 1.0 -s sqlite3 --disable-keyboard-controls (after the recorder subscribed)"
  exit 0
fi
docker inspect "$SIM_NAME" >/dev/null 2>&1 && { echo "record_sample_cloud.sh: REFUSED: a container named $SIM_NAME exists" >&2; exit 3; }
others="$(sim_other_stacks)" || { echo "record_sample_cloud.sh: REFUSED: docker ps failed" >&2; exit 3; }
if [ -n "$others" ] && [ "${TTAW_SIM_ALLOW_OTHER_STACKS:-0}" != 1 ]; then
  echo "record_sample_cloud.sh: REFUSED: other ttaw-aw-* containers are running: $(tr '\n' ' ' <<<"$others") (TTAW_SIM_ALLOW_OTHER_STACKS=1 starts next to them: this recording is not timing-sensitive)" >&2; exit 3
fi
STAGE="$(dirname "$OUT")/.$(basename "$OUT").stage.$$"
mkdir -p "$STAGE" || exit 3
SIM_LOG_ROOT="$STAGE"
sim_new_run_dir record
SIM_ENV+=("ROS_LOG_DIR=$SIM_RUN_CDIR/ros_log")     # the ROS logs go to the staging directory, not into the workspace
trap 'sim_container_down' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
sim_container_up
sim_provenance
cat >"$SIM_RUN_DIR/qos.yaml" <<'EOF'
/tf_static:
  history: keep_last
  depth: 100
  reliability: reliable
  durability: transient_local
EOF
echo "${LAUNCH_ARGS[*]}" >"$SIM_RUN_DIR/launch_command.txt"
sim_log "launch (perception, planning and control off; no GPU): ${LAUNCH_ARGS[*]}"
sim_launch_bg launch "${LAUNCH_ARGS[@]}"
sim_wait_stack "$WAIT" /api/localization/initialize || { sim_error_summary launch; exit 2; }
sleep 5
# recorder BEFORE the player; it waits for /clock (use_sim_time)
sim_launch_bg rec ros2 bag record --use-sim-time -o "$SIM_RUN_CDIR/bag" --qos-profile-overrides-path "$SIM_RUN_CDIR/qos.yaml" "${REC_TOPICS[@]}"
# with --use-sim-time the recorder subscribes only after the first /clock message, i.e. when the player starts: wait for it to be up, not for the subscriptions
for _ in $(seq 1 15); do grep -qE 'waiting for /clock|Subscribed to topic|Recording' "$SIM_RUN_DIR/rec.log" 2>/dev/null && break; sleep 1; done
sim_log "recorder up: $(grep -m1 -E 'waiting for /clock|Listening|Recording' "$SIM_RUN_DIR/rec.log" 2>/dev/null | cut -c1-120)"
BAG_FLAGS=(-r 1.0 -s sqlite3)
sim_exec bash -c 'h="$(ros2 bag play --help 2>&1)"; grep -q -- --disable-keyboard-controls <<<"$h"' && BAG_FLAGS+=(--disable-keyboard-controls)
sim_exec python3 /ttaw_scripts/monitor_sim_topics.py --use-sim-time --seconds "$WINDOW" --init-gnss --report "$SIM_RUN_CDIR/monitor.json" >"$SIM_RUN_DIR/monitor.log" 2>&1 &
MON_PID=$!
sleep 4
sim_log "playing the sample bag: ros2 bag play $BAG_C ${BAG_FLAGS[*]} (${BAG_DURATION_S} s)"
sim_launch_bg bag ros2 bag play "$BAG_C" "${BAG_FLAGS[@]}"
# wait for the player to end (it exits when the bag is played)
t1=$SECONDS
while [ $((SECONDS - t1)) -lt "$WINDOW" ]; do
  sim_exec bash -c "kill -0 \$(cat $SIM_RUN_CDIR/bag.pid) 2>/dev/null" || break
  sleep 3
done
sleep 4
sim_log "recorder subscribed to $(grep -c 'Subscribed to topic' "$SIM_RUN_DIR/rec.log" 2>/dev/null) of ${#REC_TOPICS[@]} topics"
sim_stop_bg rec
wait "$MON_PID" 2>/dev/null || true
sim_exec bash -c "ros2 bag info $SIM_RUN_CDIR/bag" >"$SIM_RUN_DIR/bag_info.txt" 2>&1 </dev/null || true
sim_stop_stack

# ---- check the recording
count() { grep -F "Topic: $1 " "$SIM_RUN_DIR/bag_info.txt" | grep -o 'Count: [0-9]*' | head -1 | cut -d' ' -f2; }
ncl="$(count /sensing/lidar/concatenated/pointcloud)"; ntf="$(count /tf)"; nts="$(count /tf_static)"; nks="$(count /localization/kinematic_state)"
{
  echo "recorded $(date -u +%FT%TZ): clouds ${ncl:-0}, /tf ${ntf:-0}, /tf_static ${nts:-0}, kinematic_state ${nks:-0}"
  echo "sample bag: $BAG ($BAG_DURATION_S s)   expected about 299 clouds, /tf about 1600"
  grep -E 'GNSS|init' "$SIM_RUN_DIR/monitor.log" 2>/dev/null | head -5
  echo "bag info:"; sed 's/^/  /' "$SIM_RUN_DIR/bag_info.txt"
} >"$SIM_RUN_DIR/record_summary.txt"
cat "$SIM_RUN_DIR/record_summary.txt" | head -4 >&2
ok=1
[ "${ncl:-0}" -ge 290 ] || ok=0
[ "${ntf:-0}" -ge 1000 ] || ok=0
[ "${nts:-0}" -ge 1 ] || ok=0
if [ -e "$OUT" ] && [ "$FORCE" = 1 ]; then mv "$OUT" "$OUT.old.$(date +%s)"; fi
DEST="$OUT"; [ "$ok" = 1 ] || DEST="$OUT.incomplete"
[ -d "$SIM_RUN_DIR/bag" ] || { echo "record_sample_cloud.sh: no bag was written (see $SIM_RUN_DIR)" >&2; exit 1; }
mv "$SIM_RUN_DIR/bag" "$DEST" || exit 1
mkdir -p "$DEST/record_logs"
cp "$SIM_RUN_DIR"/{launch.log,rec.log,bag.log,monitor.json,monitor.log,provenance.txt,record_summary.txt,qos.yaml,launch_command.txt,bag_info.txt} "$DEST/record_logs/" 2>/dev/null || true
sim_log "recording $([ "$ok" = 1 ] && echo "OK" || echo "INCOMPLETE") -> $DEST"
trap - EXIT
sim_container_down
rm -rf "$STAGE"
[ "$ok" = 1 ] || exit 1
exit 0
