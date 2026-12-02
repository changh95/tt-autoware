#!/usr/bin/env bash
# run_meteor_demo.sh - METEOR (TIER IV's camera-only driving network) on the Tenstorrent p150, inside Autoware:
#   PandaSet bag replay -> meteor_node.py (POST /predict to the p150 server) -> Autoware messages -> RViz, recorded to mp4.
#
# USAGE
#   scripts/autoware/run_meteor_demo.sh [--seqs "019 090"] [--rate 0.5] [--record] [--x11] [--size 1920x1080] [--fps 15]
#                                       [--profile fast] [--server-url URL] [--name ttaw-aw-meteor] [--keep] [--dry-run]
#   --seqs LIST      PandaSet sequences, played one after the other (default "019 090"); bag = $TTAW_HOME/data/bags/pandaset_<seq>_meteor
#   --rate R         bag play rate (default 0.4: the 10 Hz cameras arrive every 250 ms; one frame costs about 210 ms here:
#                    30 ms decode/resize/encode, 160 ms server round trip, 15 ms publish; a set that arrives while one is in
#                    flight waits, a newer one replaces it and is counted as skipped)
#   --record         record RViz to <run dir>/meteor_demo.mp4 (offscreen Xvfb inside the container, software GL, ffmpeg x11grab)
#   --x11            show RViz on this machine's display ($DISPLAY) instead of offscreen (not with --record)
#   --profile P      serve profile of the running server (fast | accurate), only names its container (default fast)
#   --server-url U   URL of the METEOR server from inside the container (default http://tt-model-meteor-p150-<profile>:20000)
#   --keep           leave the container running at the end (default: stopped and removed)
#   --dry-run        print what would run, touch nothing
#
# Prerequisites
#   * the METEOR server is up and healthy on this machine:
#       scripts/tt/install_tt_tooling.sh --skip-cli --models changh95/meteor-p150      (pull, once)
#       scripts/tt/ttserve.sh start meteor fast --wait 2400 --attach-net ttaw          (first boot compiles kernels: minutes)
#     It takes the shared chip lock like every other server: stop the planner server first (ttserve.sh stop diffusion-planner).
#   * the bags (pandaset_to_bag.py, the full 10 Hz camera track with the original JPEGs, base_link on the road):
#       scripts/autoware/pandaset_to_bag.py --seq 019 --out "$TTAW_HOME/data/bags/pandaset_019_meteor" --track both \
#           --camera-rate 10 --image-format compressed --base-z-offset -0.29          (and the same for 090)
#
# What happens: a container (image $TTAW_AW_IMAGE, default the derived image ttaw-autoware:humble-2.0.0-dp; no GPU device) on the
# docker network ttaw; Xvfb (apt-installed into THIS container when missing; refused if apt would upgrade or remove a package),
# rviz2 with the config meteor_lib.py writes (3D view following the ego, right dock: annotated front camera + the six inputs),
# then for every sequence: meteor_node.py starts, the bag plays (player makes the clock, use_sim_time everywhere), the node
# stops (its summary goes to the run dir). ffmpeg starts once the first METEOR output is drawn and stops after the last bag.
# Output (never in the repo): $TTAW_HOME/logs/meteor/demo_<UTC>/ with meteor_demo.mp4, ffprobe.json, frames_<seq>.jsonl (one
# line per processed frame: counts, light, plan, server timing, round trip), summary_<seq>.json, node/rviz/ffmpeg/bag logs,
# meteor.rviz, server_health.json, run.txt.
# Exit: 0 ok, 2 usage / preflight, 3 the server is not healthy, 4 recording or replay failed.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

SEQS="019 090"; RATE=0.4; RECORD=0; X11=0; SIZE=1920x1080; FPS=15; PROFILE=fast; URL=""; NAME=ttaw-aw-meteor; KEEP=0; DRY=0
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "run_meteor_demo: ERROR: $*" >&2; exit "${2:-2}"; }
log() { printf '[meteor %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --seqs) SEQS="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --record) RECORD=1; shift ;;
    --x11) X11=1; shift ;;
    --size) SIZE="${2:?}"; shift 2 ;;
    --fps) FPS="${2:?}"; shift 2 ;;
    --profile) PROFILE="${2:?}"; shift 2 ;;
    --server-url) URL="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done
[[ "$NAME" =~ ^ttaw- ]] || die "--name must start with ttaw-"
[[ "$SIZE" =~ ^([0-9]+)x([0-9]+)$ ]] || die "--size must be WxH"
W="${BASH_REMATCH[1]}"; H="${BASH_REMATCH[2]}"
# RViz's menu bar (23 px) and status bar (36 px, measured at 1920 wide) are outside the recorded frame: the screen and the
# window are that much taller and ffmpeg grabs W x H from y = 23.
CHROME_TOP=23; CHROME_BOTTOM=36; WH=$((H + CHROME_TOP + CHROME_BOTTOM))
[[ "$RATE" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--rate must be a positive number"
[ "$RECORD" = 1 ] && [ "$X11" = 1 ] && die "--record records offscreen; leave out --x11"
case "$PROFILE" in fast|accurate) ;; *) die "--profile must be fast or accurate" ;; esac
SERVER="tt-model-meteor-p150-$PROFILE"
URL="${URL:-http://$SERVER:20000}"
BAGS="$TTAW_HOME/data/bags"
for s in $SEQS; do [ -f "$BAGS/pandaset_${s}_meteor/metadata.yaml" ] || die "bag $BAGS/pandaset_${s}_meteor missing (see Prerequisites in --help)"; done
IMAGE="${TTAW_AW_IMAGE:-ttaw-autoware:humble-2.0.0-dp}"
RUN="$TTAW_HOME/logs/meteor/demo_$(date -u +%Y%m%dT%H%M%SZ)"

if [ "$DRY" = 1 ]; then
  echo "run dir: $RUN"; echo "server: $URL (host check http://127.0.0.1:20000/health)"; echo "image: $IMAGE, container $NAME"
  echo "sequences: $SEQS at rate $RATE; record=$RECORD ($SIZE @ $FPS fps); x11=$X11"
  exit 0
fi

health="$(curl -fsS -m 5 http://127.0.0.1:20000/health 2>/dev/null || true)"
grep -q '"status" *: *"ok"' <<<"$health" && grep -q 'meteor' <<<"$health" \
  || die "the METEOR server is not healthy on 127.0.0.1:20000 (got: ${health:-nothing}); start it: scripts/tt/ttserve.sh start meteor $PROFILE --wait 2400 --attach-net ttaw" 3
mkdir -p "$RUN"
printf '%s\n' "$health" >"$RUN/server_health.json"
curl -fsS -m 5 http://127.0.0.1:20000/info >"$RUN/server_info.json" 2>/dev/null || true
docker network connect ttaw "$SERVER" >/dev/null 2>&1 || true
python3 -B "$SCRIPT_DIR/meteor_lib.py" --make-rviz-config "$RUN/meteor.rviz" --size "${W}x${WH}" >&2
{
  echo "date_utc: $(date -u +%Y%m%dT%H%M%SZ)"
  echo "command: $0 $*"
  echo "repo: $(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null) $(git -C "$SCRIPT_DIR" status --porcelain 2>/dev/null | wc -l) uncommitted path(s)"
  echo "image: $IMAGE; server: $URL; sequences: $SEQS; rate: $RATE; record: $RECORD $SIZE@$FPS"
  echo "host load at start: $(cat /proc/loadavg)"
} >"$RUN/run.txt"

# ---------------------------------------------------------------- container
if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = true ]; then
  log "stopping the running container $NAME"; docker stop -t 20 "$NAME" >/dev/null
fi
docker rm "$NAME" >/dev/null 2>&1 || true
XARGS=(); [ "$X11" = 1 ] && XARGS=(--x11)
log "starting container $NAME ($IMAGE, no GPU, run dir $RUN)"
TTAW_AW_IMAGE="$IMAGE" TTAW_AW_QUIET=1 "$SCRIPT_DIR/run.sh" --detach --name "$NAME" --no-gpu "${XARGS[@]}" \
  -v "$SCRIPT_DIR:/ttaw_scripts:ro" -v "$BAGS:/ttaw_bags:ro" -v "$RUN:/ttaw_out" -e ROS_LOG_DIR=/ttaw_out/ros_log >/dev/null
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "${FFMPEG_ON:-0}" = 1 ]; then cx 'pkill -INT -x ffmpeg; for i in $(seq 1 40); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done' || true; fi
  if [ "$KEEP" = 0 ]; then docker stop -t 20 "$NAME" >/dev/null 2>&1 || true; docker rm "$NAME" >/dev/null 2>&1 || true
  else log "container $NAME kept (--keep)"; fi
  echo "host load at the end: $(cat /proc/loadavg)" >>"$RUN/run.txt" || true
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
ROSENV='source /opt/ros/humble/setup.bash; source /opt/autoware/setup.bash 2>/dev/null; export ROS_LOG_DIR=/ttaw_out/ros_log'
cx() { docker exec "$NAME" bash -c "$ROSENV; $1"; }
cxd() { docker exec -d "$NAME" bash -c "$ROSENV; $1"; }

DISP=":1"
if [ "$X11" = 0 ]; then
  if ! cx 'command -v Xvfb >/dev/null'; then
    log "installing xvfb x11-utils in $NAME (apt; refused if it would upgrade or remove an installed package)"
    cx 'set -e; export DEBIAN_FRONTEND=noninteractive; timeout 300 apt-get update -qq >/ttaw_out/apt.log 2>&1;
        sim=$(apt-get install -s --no-install-recommends xvfb x11-utils 2>&1); echo "$sim" >>/ttaw_out/apt.log;
        if echo "$sim" | grep -Eq "^(Inst [^ ]+ \[|Remv )"; then echo "apt would upgrade or remove a package" >&2; exit 3; fi;
        timeout 600 apt-get install -y -qq --no-install-recommends xvfb x11-utils >>/ttaw_out/apt.log 2>&1' \
      || die "could not install Xvfb in the container (log $RUN/apt.log)" 4
  fi
  DISP=":99"
  cxd "exec Xvfb $DISP -screen 0 ${W}x${WH}x24 -nolisten tcp >/ttaw_out/xvfb.log 2>&1"
  for _ in $(seq 1 40); do cx "DISPLAY=$DISP xdpyinfo >/dev/null 2>&1" && break; sleep 0.25; done
  cx "DISPLAY=$DISP xdpyinfo >/dev/null 2>&1" || die "Xvfb did not start (log $RUN/xvfb.log)" 4
fi
GL='LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=6'
log "rviz2 on $DISP"
cxd "export DISPLAY=$DISP $GL; exec rviz2 -d /ttaw_out/meteor.rviz --ros-args -p use_sim_time:=true >/ttaw_out/rviz.log 2>&1"
ok=0
for _ in $(seq 1 120); do
  if cx "DISPLAY=$DISP xwininfo -root -tree 2>/dev/null | grep -qi 'rviz'"; then ok=1; break; fi; sleep 0.5
done
[ "$ok" = 1 ] || die "rviz2 window did not appear (log $RUN/rviz.log)" 4
sleep 8

start_recording() {   # once, when the first METEOR output is on screen (so the video does not open on empty panels)
  [ "$RECORD" = 1 ] && [ "${FFMPEG_ON:-0}" = 0 ] && [ "${RECORDED:-0}" = 0 ] || return 0
  sleep 1
  log "recording $DISP -> meteor_demo.mp4 (${W}x${H} @ $FPS fps)"
  cxd "exec nice -n 5 ffmpeg -loglevel warning -y -f x11grab -draw_mouse 0 -framerate $FPS -video_size ${W}x${H} -i $DISP.0+0,$CHROME_TOP \
       -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -r $FPS -movflags +faststart /ttaw_out/meteor_demo.mp4 >/ttaw_out/ffmpeg.log 2>&1"
  FFMPEG_ON=1; RECORDED=1
}

rc=0
for s in $SEQS; do
  log "PandaSet $s: node up, bag plays at rate $RATE"
  cxd "exec python3 /ttaw_scripts/meteor_node.py --server-url $URL --seq-label $s --log /ttaw_out/frames_$s.jsonl \
       --summary /ttaw_out/summary_$s.json --profile-label $PROFILE --ros-args -p use_sim_time:=true >/ttaw_out/node_$s.log 2>&1"
  for _ in $(seq 1 60); do grep -q 'METEOR node ready' "$RUN/node_$s.log" 2>/dev/null && break; sleep 0.5; done
  grep -q 'METEOR node ready' "$RUN/node_$s.log" || { log "node did not start (log $RUN/node_$s.log)"; rc=4; break; }
  cx "ros2 bag play /ttaw_bags/pandaset_${s}_meteor --clock 100 --rate $RATE --delay 1 --disable-keyboard-controls >/ttaw_out/bag_$s.log 2>&1" &
  bag_pid=$!
  if [ "$RECORD" = 1 ] && [ "${RECORDED:-0}" = 0 ]; then
    for _ in $(seq 1 120); do [ -s "$RUN/frames_$s.jsonl" ] && break; kill -0 "$bag_pid" 2>/dev/null || break; sleep 0.25; done
    start_recording
  fi
  wait "$bag_pid" || { log "bag play failed (log $RUN/bag_$s.log)"; rc=4; }
  sleep 3
  cx 'pkill -TERM -f "^python3 /ttaw_scripts/[m]eteor_node"; for i in $(seq 1 60); do pgrep -f "^python3 /ttaw_scripts/[m]eteor_node" >/dev/null || break; sleep 0.25; done' || true
  [ -f "$RUN/summary_$s.json" ] && log "PandaSet $s: $(tr -d '\n ' <"$RUN/summary_$s.json")"
done
sleep 2

if [ "$RECORD" = 1 ] && [ "${RECORDED:-0}" = 0 ]; then
  log "no METEOR output ever arrived: nothing recorded"; rc=4
elif [ "$RECORD" = 1 ]; then
  cx 'pkill -INT -x ffmpeg; for i in $(seq 1 80); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done'
  FFMPEG_ON=0
  if cx 'ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate:format=duration,size -of json /ttaw_out/meteor_demo.mp4' >"$RUN/ffprobe.json" 2>/dev/null; then
    log "video: $RUN/meteor_demo.mp4 ($(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); f=d['format']; print(f\"{float(f['duration']):.1f} s, {int(f['size'])/1e6:.1f} MB\")" "$RUN/ffprobe.json"))"
  else
    log "the mp4 failed the ffprobe check (log $RUN/ffmpeg.log)"; rc=4
  fi
fi
echo "result: exit $rc" >>"$RUN/run.txt"
log "done (exit $rc): $RUN"
exit "$rc"
