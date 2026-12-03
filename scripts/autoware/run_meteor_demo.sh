#!/usr/bin/env bash
# run_meteor_demo.sh - METEOR (TIER IV's camera-only driving network) on the Tenstorrent p150, inside Autoware:
#   camera bag replay -> meteor_node.py (POST /predict to the p150 server) -> Autoware messages -> RViz, recorded to mp4.
#
# USAGE
#   scripts/autoware/run_meteor_demo.sh [--data demo|pandaset] [--seqs LIST] [--rate R] [--record] [--x11] [--size 1920x1080]
#                                       [--fps 30] [--profile fast] [--model meteor|meteor2] [--form gather|npu]
#                                       [--server-url URL] [--param K=V]... [--name ttaw-aw-meteor]
#                                       [--keep] [--dry-run]
#   --data demo      (default) AutowareFoundation/meteor-demo-scenes: TIER IV's own eight-camera rig, METEOR's domain, 5 Hz;
#                    --seqs default "valday arterial_day" (both from the held-out validation day), bag = $TTAW_HOME/data/bags/meteor_<seq>
#                    (meteor_scene_to_bag.py), default --rate 1.0 (real time)
#   --data pandaset  PandaSet (outside METEOR's training data): --seqs default "019 090", bag = $TTAW_HOME/data/bags/pandaset_<seq>_meteor,
#                    default --rate 0.4
#   --seqs LIST      scenes / sequences, played one after the other
#   --param K=V      a METEOR post-processing parameter for every request (repeatable), e.g. vehicle_threshold=0.35
#   --rate R         bag play rate (a set that arrives while one is in flight waits, a newer one replaces it and is counted as
#                    skipped). PandaSet: one frame costs about 210 ms here (30 ms decode/resize/encode of six full-HD JPEGs,
#                    160 ms server round trip, 15 ms publish) against 100 ms between frames, hence 0.4. The TIER IV scenes are
#                    5 Hz (200 ms) and their 768x432 JPEGs go to the server as they are, so they replay in real time.
#   --record         record RViz to <run dir>/meteor_demo.mp4 (offscreen Xvfb inside the container, software GL, ffmpeg x11grab)
#   --fps N          RViz's render rate and the video's frame rate (default 30). The TIER IV bags carry the ego pose at 30 Hz
#                    (meteor_scene_to_bag.py --tf-hz, interpolated between the 5 Hz frames), so the 3D view follows the car
#                    smoothly; cameras and METEOR's output still change 5 times a second
#   --x11            show RViz on this machine's display ($DISPLAY) instead of offscreen (not with --record)
#   --profile P      serve profile of the running server (fast | accurate), only names its container (default fast)
#   --model M        meteor (changh95/meteor-p150, default) or meteor2 (changh95/METEOR-2-p150: the node sends the ego
#                    inputs METEOR 2 takes, draws the 6 s path and the 3D occupancy); METEOR 1's --param defaults are
#                    not sent to METEOR 2
#   --form F         meteor2: the served form, gather (default) or npu; names the container tt-model-meteor-2-p150-<form>
#   --server-url U   URL of the METEOR server from inside the container (default http://tt-model-meteor-p150-<profile>:20000)
#   --keep           leave the container running at the end (default: stopped and removed)
#   --dry-run        print what would run, touch nothing
#
# Prerequisites
#   * the METEOR server is up and healthy on this machine:
#       scripts/tt/install_tt_tooling.sh --skip-cli --models changh95/meteor-p150      (pull, once)
#       scripts/tt/ttserve.sh start meteor fast --wait 2400 --attach-net ttaw          (first boot compiles kernels: minutes)
#     It takes the shared chip lock like every other server: stop the planner server first (ttserve.sh stop diffusion-planner).
#     --model meteor2: the same with changh95/METEOR-2-p150 (ttserve.sh start changh95/METEOR-2-p150 gather|npu ...); until
#     that package is on Hugging Face, the porting bundle's bin/demo_session.sh serves it and runs this script.
#   * the bags. TIER IV scenes (hf download AutowareFoundation/meteor-demo-scenes --repo-type dataset --include "valday/*" ...):
#       scripts/autoware/meteor_scene_to_bag.py --scene-root <download>/valday --out "$TTAW_HOME/data/bags/meteor_valday"
#     PandaSet (pandaset_to_bag.py, the full 10 Hz camera track with the original JPEGs, base_link on the road):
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

DATA=demo; SEQS=""; RATE=""; PARAMS=(); RECORD=0; X11=0; SIZE=1920x1080; FPS=30; PROFILE=fast; URL=""; NAME=ttaw-aw-meteor; KEEP=0; DRY=0
MODEL=meteor; FORM=gather
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "run_meteor_demo: ERROR: $*" >&2; exit "${2:-2}"; }
log() { printf '[meteor %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --data) DATA="${2:?}"; shift 2 ;;
    --param) PARAMS+=(--param "${2:?}"); shift 2 ;;
    --seqs) SEQS="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --record) RECORD=1; shift ;;
    --x11) X11=1; shift ;;
    --size) SIZE="${2:?}"; shift 2 ;;
    --fps) FPS="${2:?}"; shift 2 ;;
    --profile) PROFILE="${2:?}"; shift 2 ;;
    --model) MODEL="${2:?}"; shift 2 ;;
    --form) FORM="${2:?}"; shift 2 ;;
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
case "$DATA" in
  demo) RIG=meteor; SEQS="${SEQS:-valday arterial_day}"; RATE="${RATE:-1.0}"; BAGFMT="meteor_%s"; LABEL="TIER IV %s"
        # METEOR's renderer default for VRU is 0.15: on valday that gives 13.6 VRU per frame, 81 % of them below 0.3. The demo
        # shows VRU from 0.4 (about 1.6 per frame); vehicles keep METEOR's 0.35. Overridden by an explicit --param.
        # METEOR 1 only: METEOR 2's server refuses METEOR 1's post-processing parameters
        if [ "$MODEL" = meteor ]; then case " ${PARAMS[*]} " in *" vru_threshold="*) ;; *) PARAMS+=(--param vru_threshold=0.4) ;; esac; fi ;;
  pandaset) RIG=pandaset; SEQS="${SEQS:-019 090}"; RATE="${RATE:-0.4}"; BAGFMT="pandaset_%s_meteor"; LABEL="PandaSet %s" ;;
  *) die "--data must be demo or pandaset" ;;
esac
[[ "$RATE" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--rate must be a positive number"
[[ "$FPS" =~ ^[1-9][0-9]?$ ]] || die "--fps must be 1-99"
[ "$RECORD" = 1 ] && [ "$X11" = 1 ] && die "--record records offscreen; leave out --x11"
case "$MODEL" in
  meteor) case "$PROFILE" in fast|accurate) ;; *) die "--profile must be fast or accurate" ;; esac
          SERVER="tt-model-meteor-p150-$PROFILE"; TTSERVE_NAME=meteor ;;
  meteor2) case "$FORM" in gather|npu) ;; *) die "--form must be gather or npu" ;; esac
           PROFILE="$FORM"; SERVER="tt-model-meteor-2-p150-$FORM"; TTSERVE_NAME=METEOR-2 ;;
  *) die "--model must be meteor or meteor2" ;;
esac
URL="${URL:-http://$SERVER:20000}"
BAGS="$TTAW_HOME/data/bags"
for s in $SEQS; do b="$(printf "$BAGFMT" "$s")"; [ -f "$BAGS/$b/metadata.yaml" ] || die "bag $BAGS/$b missing (see Prerequisites in --help)"; done
IMAGE="${TTAW_AW_IMAGE:-ttaw-autoware:humble-2.0.0-dp}"
RUN="$TTAW_HOME/logs/meteor/demo_$(date -u +%Y%m%dT%H%M%SZ)"

if [ "$DRY" = 1 ]; then
  echo "run dir: $RUN"; echo "server: $URL (host check http://127.0.0.1:20000/health)"; echo "image: $IMAGE, container $NAME"
  echo "data: $DATA (rig $RIG); sequences: $SEQS at rate $RATE; record=$RECORD ($SIZE @ $FPS fps); x11=$X11; params: ${PARAMS[*]:-none}"
  exit 0
fi

health="$(curl -fsS -m 5 http://127.0.0.1:20000/health 2>/dev/null || true)"
grep -q '"status" *: *"ok"' <<<"$health" && grep -q 'meteor' <<<"$health" \
  || die "the METEOR server is not healthy on 127.0.0.1:20000 (got: ${health:-nothing}); start it: scripts/tt/ttserve.sh start $TTSERVE_NAME $PROFILE --wait 2400 --attach-net ttaw" 3
mkdir -p "$RUN"
printf '%s\n' "$health" >"$RUN/server_health.json"
curl -fsS -m 5 http://127.0.0.1:20000/info >"$RUN/server_info.json" 2>/dev/null || true
docker network connect ttaw "$SERVER" >/dev/null 2>&1 || true
python3 -B "$SCRIPT_DIR/meteor_lib.py" --make-rviz-config "$RUN/meteor.rviz" --size "${W}x${WH}" --rig "$RIG" --frame-rate "$FPS" \
  --model "$MODEL" >&2
{
  echo "date_utc: $(date -u +%Y%m%dT%H%M%SZ)"
  echo "command: $0 $*"
  echo "repo: $(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null) $(git -C "$SCRIPT_DIR" status --porcelain 2>/dev/null | wc -l) uncommitted path(s)"
  echo "image: $IMAGE; model: $MODEL; server: $URL; data: $DATA (rig $RIG); sequences: $SEQS; rate: $RATE; params: ${PARAMS[*]:-none}; record: $RECORD $SIZE@$FPS"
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
GL='LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=12'   # software GL; 12 threads keep 30 fps at 1920x1080
log "rviz2 on $DISP"
cxd "export DISPLAY=$DISP $GL; exec rviz2 -d /ttaw_out/meteor.rviz --ros-args -p use_sim_time:=true >/ttaw_out/rviz.log 2>&1"
ok=0
for _ in $(seq 1 120); do
  if cx "DISPLAY=$DISP xwininfo -root -tree 2>/dev/null | grep -qi 'rviz'"; then ok=1; break; fi; sleep 0.5
done
[ "$ok" = 1 ] || die "rviz2 window did not appear (log $RUN/rviz.log)" 4
sleep 8

# Autoware's vehicle model made lighter for software GL (meteor_lib.decimate_dae, same placement and texture): with the
# original's 143,748 triangles RViz draws about 16 frames per second here, with the copy (about 18,000) close to 30.
# When the copy cannot be made the node uses the original.
EGO_ARGS=""
if cx 'set -e; d=$(ros2 pkg prefix autoware_sample_vehicle_description)/share/autoware_sample_vehicle_description/mesh;
       python3 -B /ttaw_scripts/meteor_lib.py --make-ego-mesh /ttaw_out/ego_mesh --mesh-src "$d/lexus.dae"' >"$RUN/ego_mesh.log" 2>&1; then
  EGO_ARGS="--ego-mesh file:///ttaw_out/ego_mesh/lexus.dae"; log "ego model: $(tail -n 1 "$RUN/ego_mesh.log")"
else
  log "WARN: the light ego model could not be made (log $RUN/ego_mesh.log): the original is used, RViz will draw slower"
fi

PARTS=()
start_recording() {   # $1 = scene: from its first METEOR output on screen to the end of its bag, so the video has no
  [ "$RECORD" = 1 ] && [ "${FFMPEG_ON:-0}" = 0 ] || return 0      # empty panels and no frozen pause between scenes
  sleep 0.5
  log "recording $DISP -> part_$1.mp4 (${W}x${H} @ $FPS fps)"
  cxd "exec nice -n 5 ffmpeg -loglevel warning -y -f x11grab -draw_mouse 0 -framerate $FPS -video_size ${W}x${H} -i $DISP.0+0,$CHROME_TOP \
       -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -r $FPS -movflags +faststart /ttaw_out/part_$1.mp4 >/ttaw_out/ffmpeg_$1.log 2>&1"
  FFMPEG_ON=1; PARTS+=("$1")
}
stop_recording() {
  [ "${FFMPEG_ON:-0}" = 1 ] || return 0
  cx 'pkill -INT -x ffmpeg; for i in $(seq 1 80); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done' || true
  FFMPEG_ON=0
}

rc=0
for s in $SEQS; do
  b="$(printf "$BAGFMT" "$s")"; label="$(printf "$LABEL" "$s")"
  note=""
  if [ "$DATA" = demo ]; then   # the dataset card: four roots from the held-out validation day, two from training recordings
    case "$s" in
      valday|arterial_day|valcurve|fast) note="TIER IV validation-day scene (not in training), 8 cameras at 5 Hz" ;;
      highway_day|mountain_day) note="TIER IV training scene (model has seen it), 8 cameras at 5 Hz" ;;
      *) note="TIER IV scene (training or validation: unknown), 8 cameras at 5 Hz" ;;
    esac
    # the bag's ego pose rate (meteor_scene_to_bag.py --tf-hz): said on screen, since the poses between frames are interpolated
    tfhz="$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("tf_hz", 5)))' "$BAGS/$b/conversion_manifest.json" 2>/dev/null || echo 5)"
    if [ "$tfhz" -gt 5 ] 2>/dev/null; then note="$note; ego pose interpolated to $tfhz Hz"; fi
  fi
  log "$label: node up, bag $b plays at rate $RATE"
  cxd "exec python3 /ttaw_scripts/meteor_node.py --model $MODEL --rig $RIG --server-url $URL --scene '$label' ${note:+--data-note '$note'} --log /ttaw_out/frames_$s.jsonl \
       --summary /ttaw_out/summary_$s.json --profile-label $PROFILE ${PARAMS[*]} $EGO_ARGS --ros-args -p use_sim_time:=true >/ttaw_out/node_$s.log 2>&1"
  for _ in $(seq 1 60); do grep -q 'METEOR node ready' "$RUN/node_$s.log" 2>/dev/null && break; sleep 0.5; done
  grep -q 'METEOR node ready' "$RUN/node_$s.log" || { log "node did not start (log $RUN/node_$s.log)"; rc=4; break; }
  cx "ros2 bag play /ttaw_bags/$b --clock 100 --rate $RATE --delay 1 --disable-keyboard-controls >/ttaw_out/bag_$s.log 2>&1" &
  bag_pid=$!
  if [ "$RECORD" = 1 ]; then
    for _ in $(seq 1 120); do [ -s "$RUN/frames_$s.jsonl" ] && break; kill -0 "$bag_pid" 2>/dev/null || break; sleep 0.25; done
    [ -s "$RUN/frames_$s.jsonl" ] && start_recording "$s"
  fi
  wait "$bag_pid" || { log "bag play failed (log $RUN/bag_$s.log)"; rc=4; }
  sleep 0.6        # the answer to the last camera set (about 0.2 s after it) on screen, then this scene's part ends
  stop_recording
  sleep 2.4
  cx 'pkill -TERM -f "^python3 /ttaw_scripts/[m]eteor_node"; for i in $(seq 1 60); do pgrep -f "^python3 /ttaw_scripts/[m]eteor_node" >/dev/null || break; sleep 0.25; done' || true
  [ -f "$RUN/summary_$s.json" ] && log "$label: $(tr -d '\n ' <"$RUN/summary_$s.json")"
done
sleep 2

if [ "$RECORD" = 1 ] && [ "${#PARTS[@]}" = 0 ]; then
  log "no METEOR output ever arrived: nothing recorded"; rc=4
elif [ "$RECORD" = 1 ]; then
  stop_recording
  printf "file 'part_%s.mp4'\n" "${PARTS[@]}" >"$RUN/parts.txt"      # the scenes' parts, same encoder settings: joined as they are
  cx 'cd /ttaw_out && ffmpeg -loglevel error -y -f concat -safe 0 -i parts.txt -c copy -movflags +faststart meteor_demo.mp4' \
    >"$RUN/ffmpeg_concat.log" 2>&1 || log "joining the parts failed (log $RUN/ffmpeg_concat.log)"
  if cx 'ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate:format=duration,size -of json /ttaw_out/meteor_demo.mp4' >"$RUN/ffprobe.json" 2>/dev/null; then
    log "video: $RUN/meteor_demo.mp4 ($(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); f=d['format']; print(f\"{float(f['duration']):.1f} s, {int(f['size'])/1e6:.1f} MB\")" "$RUN/ffprobe.json"))"
  else
    log "the mp4 failed the ffprobe check (logs $RUN/ffmpeg_*.log)"; rc=4
  fi
fi
echo "result: exit $rc" >>"$RUN/run.txt"
log "done (exit $rc): $RUN"
exit "$rc"
