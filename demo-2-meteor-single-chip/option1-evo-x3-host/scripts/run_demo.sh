#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# run_demo.sh - One-command native Autoware RViz2 demo launcher for METEOR-2 on BOS Eagle-N A0 (EVO-X3 host).
#
# Launches stock Autoware 2.0.0 (`ghcr.io/autowarefoundation/autoware:universe-humble-2.0.0`, no CUDA required),
# opens native Autoware RViz2 (with `autoware_perception_rviz_plugin/PredictedObjects`, Lexus ego mesh, 6s plan band,
# BEV lane clouds, 3D occupancy voxels, annotated front camera, 8-camera mosaic, and BOS Eagle-N A0 HUD), and streams
# live driving scenes to the BOS Eagle-N A0 METEOR-2 HTTP server (`POST /predict`).
#
# Usage:
#   ./scripts/run_demo.sh [options]
#
# Options:
#   --x11                   Show live Autoware RViz2 window on desktop $DISPLAY (default)
#   --record                Record offscreen RViz2 via Xvfb + ffmpeg to <run_dir>/meteor2_bos_a0.mp4
#   --scenes "LIST"         Scene names to play (default: "kitscenes_frankfurt")
#   --scenes-dir DIR        Directory containing downloaded scenes (auto-detected if omitted)
#   --synthetic             Play bundled synthetic_8cam sample (offline smoke test only)
#   --rate R                Replay rate multiplier (default: 1.0 = real-time 5 Hz; BOS A0 runs ~10 FPS!)
#   --loop                  Loop scenes continuously forever (DEFAULT for --x11 all-day CES playback)
#   --once, --no-loop       Play all scenes once and exit cleanly (default for --record)
#   --no-inhibit            Do not hold systemd-inhibit idle/sleep lock during --x11 playback
#   --size auto|WxH         RViz2 window size (default: auto -> fits EVO-X3 monitor; 1920x1080 for --record)
#   --fps N                 RViz2 render FPS and video FPS (default: 30)
#   --gl auto|software|dri  OpenGL backend inside container (default: auto -> llvmpipe 12T on EVO-X3 Strix Halo)
#   --port PORT             Host port of METEOR-2 BOS server (default: 20000)
#   --server-url URL        Override server URL seen from inside Autoware container
#   --use-route             Feed driven route oracle into METEOR-2 6s planning head (default: off)
#   --max-duration SEC      Stop automatically after SEC seconds (0 = loop forever in --x11, or 1 pass if --once)
#   --image IMAGE           Autoware Docker image (default: ghcr.io/autowarefoundation/autoware:universe-humble-2.0.0)
#   --name NAME             Autoware container name (default: ttaw-bos-meteor2-rviz)
#   --keep                  Leave container running on exit
#   --dry-run               Print resolved configuration without starting Docker
#   -h, --help              Show this help text
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPTION_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CFG_DIR="$OPTION_DIR/config"
SAMPLES_DIR="$OPTION_DIR/meteor2/tt_meteor2/samples"
CALIB_DIR="$OPTION_DIR/meteor2/tt_meteor2/calib"

X11=1
RECORD=0
SCENES="kitscenes_frankfurt"
SCENES_DIR="${METEOR2_SCENES_DIR:-}"
SYNTHETIC=0
RATE="1.0"
LOOP=""
INHIBIT=1
SIZE="auto"
FPS=30
GL_MODE="auto"
PORT="${METEOR2_PORT:-20000}"
SERVER_URL=""
USE_ROUTE=0
MAX_DUR=0
IMAGE="${AUTOWARE_IMAGE:-ghcr.io/autowarefoundation/autoware:universe-humble-2.0.0}"
NAME="ttaw-bos-meteor2-rviz"
KEEP=0
DRY=0
LOG_BASE="${METEOR2_DEMO_LOGS:-$HOME/.cache/tt-autoware/bos-meteor2-runs}"

log()  { printf '[meteor2-rviz %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[meteor2-rviz] ERROR: %b\n' "$1" >&2; exit "${2:-2}"; }
usage(){ sed -n '3,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --x11)          X11=1; RECORD=0; shift ;;
    --record)       RECORD=1; X11=0; shift ;;
    --scenes)       SCENES="${2:?}"; shift 2 ;;
    --scenes-dir)   SCENES_DIR="${2:?}"; shift 2 ;;
    --synthetic)    SYNTHETIC=1; shift ;;
    --rate)         RATE="${2:?}"; shift 2 ;;
    --loop)         LOOP=1; shift ;;
    --once|--no-loop) LOOP=0; shift ;;
    --no-inhibit)   INHIBIT=0; shift ;;
    --size)         SIZE="${2:?}"; shift 2 ;;
    --fps)          FPS="${2:?}"; shift 2 ;;
    --gl)           GL_MODE="${2:?}"; shift 2 ;;
    --port)         PORT="${2:?}"; shift 2 ;;
    --server-url)   SERVER_URL="${2:?}"; shift 2 ;;
    --use-route)    USE_ROUTE=1; shift ;;
    --max-duration) MAX_DUR="${2:?}"; shift 2 ;;
    --image)        IMAGE="${2:?}"; shift 2 ;;
    --name)         NAME="${2:?}"; shift 2 ;;
    --keep)         KEEP=1; shift ;;
    --dry-run)      DRY=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              usage >&2; die "Unknown option: $1" 2 ;;
  esac
done

SCENES="${SCENES//,/ }"
if [[ -z "$LOOP" ]]; then
  if [[ "$RECORD" -eq 1 ]]; then LOOP=0; else LOOP=1; fi
fi
[[ "$RATE" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--rate must be a positive number"
[[ "$FPS" =~ ^[1-9][0-9]?$ ]] || die "--fps must be 1..99"
[[ "$MAX_DUR" =~ ^[0-9]+$ ]] || die "--max-duration must be an integer >= 0"
case "$GL_MODE" in auto|software|dri) ;; *) die "--gl must be auto, software, or dri" ;; esac
[[ "$RECORD" -eq 1 && "$LOOP" -eq 1 && "$MAX_DUR" -eq 0 ]] && die "--record with --loop requires --max-duration SEC"

HOST_URL="http://127.0.0.1:${PORT}"
SERVER_URL="${SERVER_URL:-http://host.docker.internal:${PORT}}"

# Resolve display resolution for `--size auto`
detect_window_size() {
  if [[ "$RECORD" -eq 1 ]]; then
    echo "1920x1080"
    return
  fi
  local mode="" sw=1920 sh=1080
  if command -v xrandr >/dev/null 2>&1; then
    mode="$(DISPLAY="${DISPLAY:-:0}" xrandr --query 2>/dev/null | awk '/\*/{print $1; exit}' || true)"
  fi
  if [[ "$mode" =~ ^([0-9]+)x([0-9]+)$ ]]; then
    sw="${BASH_REMATCH[1]}"; sh="${BASH_REMATCH[2]}"
  fi
  local w=$(( sw - 52 ))
  (( w > 1920 )) && w=1920
  (( w < 1200 )) && w=1200
  local h
  if (( sh >= 1200 && w <= 1700 )); then
    h=860
  else
    h=$(( sh - 90 ))
    (( h > 1080 )) && h=1080
    (( h < 720 )) && h=720
  fi
  echo "${w}x${h}"
}

if [[ "$SIZE" == "auto" ]]; then
  SIZE="$(detect_window_size)"
fi
[[ "$SIZE" =~ ^([0-9]+)x([0-9]+)$ ]] || die "--size must be auto or WxH (got '$SIZE')"
W="${BASH_REMATCH[1]}"; H="${BASH_REMATCH[2]}"

# Auto-discover scenes directory when not --synthetic
find_scene_manifest() {
  local dir="$1" sc="$2"
  [[ -d "$dir/$sc" ]] && find "$dir/$sc" -maxdepth 3 -name manifest.json -print -quit 2>/dev/null
}

if [[ "$SYNTHETIC" -eq 0 ]]; then
  if [[ -z "$SCENES_DIR" ]]; then
    first_sc="${SCENES%% *}"
    for cand in \
      "$HOME/data/tt-autoware/meteor2-scenes" \
      "$HOME/experiments/BOS/METEOR-2-p150/scripts/autoware_viewer/scenes"; do
      if [[ -n "$(find_scene_manifest "$cand" "$first_sc")" ]]; then
        SCENES_DIR="$cand"
        break
      fi
    done
  fi
  [[ -n "$SCENES_DIR" && -d "$SCENES_DIR" ]] || die "No scenes directory found. Download KITScenes first:\n  ./scripts/download_kitscenes.py\n(or for TIER IV scenes: ./scripts/download_demo_scenes.py --scenes valday arterial_day)" 2
  for s in $SCENES; do
    if [[ -z "$(find_scene_manifest "$SCENES_DIR" "$s")" ]]; then
      if [[ "$s" == kitscenes* ]]; then
        die "KITScenes scene '$s' missing under $SCENES_DIR. Download it:\n  ./scripts/download_kitscenes.py --scene-name $s --out-dir \"$SCENES_DIR\"" 2
      else
        die "Scene '$s' missing under $SCENES_DIR. Download it:\n  ./scripts/download_demo_scenes.py --scenes $s --out-dir \"$SCENES_DIR\"" 2
      fi
    fi
  done
fi

# Resolve GL backend: Ubuntu 22.04 Mesa inside universe-humble-2.0.0 lacks AMD Strix Halo (Radeon 8060S)
# radeonsi support, so `auto` selects multi-threaded llvmpipe (12 AVX-512 threads on EVO-X3 Zen 5).
GL_ENV="LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=12"
USE_DRI=0
if [[ "$GL_MODE" == "dri" ]]; then
  [[ -d /dev/dri ]] || die "--gl dri requested but /dev/dri is absent"
  GL_ENV="LIBGL_ALWAYS_SOFTWARE=0"
  USE_DRI=1
fi

RUN_DIR="$LOG_BASE/demo_$(date -u +%Y%m%dT%H%M%SZ)"

if [[ "$DRY" -eq 1 ]]; then
  echo "=== METEOR-2 BOS Eagle-N A0 Autoware RViz2 DRY-RUN ==="
  echo "  image       : $IMAGE"
  echo "  container   : $NAME"
  echo "  server      : $SERVER_URL  (host health: ${HOST_URL}/health)"
  echo "  display     : x11=$X11 record=$RECORD size=${W}x${H} @ ${FPS}fps gl=${GL_MODE} (${GL_ENV})"
  echo "  scenes      : synthetic=$SYNTHETIC scenes=[$SCENES] dir=${SCENES_DIR:-n/a} rate=$RATE loop=$LOOP"
  echo "  run_dir     : $RUN_DIR"
  exit 0
fi

# 1. Verify BOS Eagle-N A0 inference server is healthy
health="$(curl -fsS -m 5 "${HOST_URL}/health" 2>/dev/null || true)"
if ! grep -q '"status" *: *"ok"' <<<"$health"; then
  die "METEOR-2 BOS server is not healthy at ${HOST_URL}/health (got: ${health:-unreachable}).\nStart it first:\n  ./scripts/serve_meteor2.sh start" 3
fi

# 2. Verify Autoware image exists locally (pull if needed)
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  log "Pulling official Autoware image: $IMAGE ..."
  docker pull "$IMAGE"
fi

mkdir -p "$RUN_DIR/ros_log"
printf '%s\n' "$health" >"$RUN_DIR/server_health.json"
curl -fsS -m 5 "${HOST_URL}/info" >"$RUN_DIR/server_info.json" 2>/dev/null || true

# 3. Generate responsive RViz2 config on host (pure stdlib python3)
RVIZ_META="$(python3 -B "$SCRIPT_DIR/meteor2_rviz_lib.py" \
  --make-rviz-config "$RUN_DIR/meteor2.rviz" --size "${W}x${H}" --frame-rate "$FPS")"
log "$RVIZ_META"
OVERLAY_W="$(sed -n 's/.*overlay_w=\([0-9]\+\)px.*/\1/p' <<<"$RVIZ_META")"
OVERLAY_W="${OVERLAY_W:-780}"

# 4. Stop any previous RViz demo container cleanly
if [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" == "true" ]]; then
  log "Stopping previous demo container '$NAME' ..."
  docker stop -t 15 "$NAME" >/dev/null
fi
docker rm "$NAME" >/dev/null 2>&1 || true

# 5. Launch isolated Autoware RViz2 container (loopback CycloneDDS + host.docker.internal -> BOS server)
RUN_ARGS=(
  docker run -d --name "$NAME" --init --user 0:0
  --shm-size 4g --ulimit nofile=1048576:1048576 --stop-timeout 20
  --cap-add NET_ADMIN
  --sysctl net.ipv4.ipfrag_time=3
  --sysctl net.ipv4.ipfrag_high_thresh=134217728
  --add-host host.docker.internal:host-gateway
  --entrypoint /bin/bash
  -e HOME=/root
  -e ROS_LOG_DIR=/demo_out/ros_log
  -e CYCLONEDDS_URI=file:///demo_cfg/cyclonedds_loopback.xml
  -v "$SCRIPT_DIR:/demo_scripts:ro"
  -v "$CFG_DIR:/demo_cfg:ro"
  -v "$RUN_DIR:/demo_out"
)
if [[ "$SYNTHETIC" -eq 0 ]]; then
  RUN_ARGS+=(-v "$SCENES_DIR:/demo_scenes:ro")
else
  RUN_ARGS+=(-v "$SAMPLES_DIR:/demo_samples:ro" -v "$CALIB_DIR:/demo_calib:ro")
fi
if [[ "$USE_DRI" -eq 1 ]]; then
  RUN_ARGS+=(--device /dev/dri:/dev/dri)
fi

DISP=":99"
if [[ "$X11" -eq 1 ]]; then
  DISP="${DISPLAY:-:0}"
  [[ -d /tmp/.X11-unix ]] || die "--x11 requires /tmp/.X11-unix"
  RUN_ARGS+=(-e "DISPLAY=$DISP" -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
  XAUTH_SRC="${XAUTHORITY:-}"
  if [[ -z "$XAUTH_SRC" || ! -f "$XAUTH_SRC" ]]; then
    XAUTH_SRC="$(ls -t "/run/user/$(id -u)"/.mutter-Xwaylandauth.* 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -z "$XAUTH_SRC" || ! -f "$XAUTH_SRC" ]] && [[ -f "$HOME/.Xauthority" ]]; then
    XAUTH_SRC="$HOME/.Xauthority"
  fi
  if [[ -n "$XAUTH_SRC" && -f "$XAUTH_SRC" ]]; then
    RUN_ARGS+=(-v "$XAUTH_SRC:/tmp/xauth:ro" -e XAUTHORITY=/tmp/xauth)
    log "X11 display=$DISP  xauth=$XAUTH_SRC"
  else
    log "WARN: No Xauthority cookie found; if RViz cannot connect, run 'xhost +local:root'"
  fi
fi

log "Starting Autoware RViz2 container '$NAME' ($IMAGE, size=${W}x${H}, gl=$GL_MODE)"
"${RUN_ARGS[@]}" "$IMAGE" -c 'ip link set lo multicast on 2>/dev/null || true; exec sleep infinity' >/dev/null

FFMPEG_ON=0
INHIBIT_PID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$INHIBIT_PID" ]]; then
    kill "$INHIBIT_PID" >/dev/null 2>&1 || true
    INHIBIT_PID=""
  fi
  if [[ "$FFMPEG_ON" -eq 1 ]]; then
    docker exec "$NAME" bash -c 'pkill -INT -x ffmpeg; for i in $(seq 1 40); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done' >/dev/null 2>&1 || true
  fi
  if [[ "$KEEP" -eq 0 ]]; then
    docker stop -t 15 "$NAME" >/dev/null 2>&1 || true
    docker rm "$NAME" >/dev/null 2>&1 || true
  else
    log "Container '$NAME' kept running (--keep)"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Keep EVO-X3 display awake during all-day exhibition playback (automatically released on exit)
if [[ "$X11" -eq 1 && "$INHIBIT" -eq 1 ]] && command -v systemd-inhibit >/dev/null 2>&1; then
  systemd-inhibit --what=idle:sleep --who="tt-autoware-meteor2" \
    --why="All-day METEOR-2 BOS Eagle-N A0 RViz2 demo" sleep infinity >/dev/null 2>&1 &
  INHIBIT_PID="$!"
  log "Display sleep/blanking inhibited while demo runs (systemd-inhibit pid=$INHIBIT_PID)"
fi

ROSENV='source /opt/ros/humble/setup.bash; source /opt/autoware/setup.bash 2>/dev/null || true; export ROS_LOG_DIR=/demo_out/ros_log'
cx()  { docker exec "$NAME" bash -c "$ROSENV; $1"; }
cxd() { docker exec -d "$NAME" bash -c "$ROSENV; $1"; }

# Verify container can reach BOS server before launching RViz2
if ! cx "curl -fsS -m 5 '${SERVER_URL}/health' >/dev/null"; then
  die "Autoware container cannot reach BOS server at ${SERVER_URL}/health" 3
fi

# Offscreen Xvfb setup when --record
if [[ "$RECORD" -eq 1 ]]; then
  if ! cx 'command -v Xvfb >/dev/null'; then
    log "Installing xvfb x11-utils inside ephemeral container '$NAME' for offscreen --record ..."
    cx 'set -e; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq >/demo_out/apt.log 2>&1;
        apt-get install -y -qq --no-install-recommends xvfb x11-utils >>/demo_out/apt.log 2>&1' \
      || die "Failed to install xvfb inside container (see $RUN_DIR/apt.log)" 4
  fi
  cxd "exec Xvfb $DISP -screen 0 ${W}x${H}x24 -nolisten tcp >/demo_out/xvfb.log 2>&1"
  for _ in $(seq 1 40); do cx "DISPLAY=$DISP xdpyinfo >/dev/null 2>&1" && break; sleep 0.25; done
  cx "DISPLAY=$DISP xdpyinfo >/dev/null 2>&1" || die "Xvfb did not start (see $RUN_DIR/xvfb.log)" 4
fi

# Decimate Autoware Lexus COLLADA mesh (143k -> ~18k triangles) for silky 30 fps software GL
EGO_ARGS=()
if cx 'set -e; d=$(ros2 pkg prefix autoware_sample_vehicle_description)/share/autoware_sample_vehicle_description/mesh;
       python3 -B /demo_scripts/meteor2_rviz_lib.py --make-ego-mesh /demo_out/ego_mesh --mesh-src "$d/lexus.dae"' >"$RUN_DIR/ego_mesh.log" 2>&1; then
  EGO_ARGS=(--ego-mesh "file:///demo_out/ego_mesh/lexus.dae")
  log "Ego Lexus mesh: $(tail -n 1 "$RUN_DIR/ego_mesh.log")"
else
  log "WARN: Lexus mesh decimation skipped; using stock mesh"
fi

# 6. Launch native Autoware RViz2
log "Launching native Autoware RViz2 (${W}x${H} on $DISP) ..."
cxd "export DISPLAY=$DISP $GL_ENV; exec rviz2 -d /demo_out/meteor2.rviz -s '' -stylesheet /demo_cfg/rviz_dark.qss >/demo_out/rviz.log 2>&1"

for _ in $(seq 1 40); do
  if cx 'pgrep -x rviz2 >/dev/null'; then break; fi
  sleep 0.25
done
cx 'pgrep -x rviz2 >/dev/null' || die "rviz2 failed to start (see $RUN_DIR/rviz.log)" 4
sleep 3

# 7. Launch METEOR-2 Autoware ROS 2 node
NODE_ARGS=(
  --server-url "$SERVER_URL"
  --rate "$RATE"
  --overlay-width "$OVERLAY_W"
  --log-dir /demo_out
)
if [[ "$SYNTHETIC" -eq 1 ]]; then
  NODE_ARGS+=(--synthetic --sample-json /demo_samples/synthetic_8cam.json --calib-dir /demo_calib)
  SCENES_DESC="synthetic_8cam"
else
  NODE_ARGS+=(--scenes-dir /demo_scenes --scenes $SCENES)
  SCENES_DESC="$SCENES"
fi
[[ "$LOOP" -eq 1 ]] && NODE_ARGS+=(--loop)
[[ "$USE_ROUTE" -eq 1 ]] && NODE_ARGS+=(--use-route)
[[ "${#EGO_ARGS[@]}" -gt 0 ]] && NODE_ARGS+=("${EGO_ARGS[@]}")

log "Starting METEOR-2 Autoware node (scenes=[${SCENES_DESC}], rate=${RATE}, loop=${LOOP}) -> ${SERVER_URL}"
cxd "exec python3 -B /demo_scripts/meteor2_autoware_node.py ${NODE_ARGS[*]} >/demo_out/node.log 2>&1"

for _ in $(seq 1 60); do
  grep -q 'METEOR2 Autoware node ready' "$RUN_DIR/node.log" 2>/dev/null && break
  cx "pgrep -f '[m]eteor2_autoware_node.py' >/dev/null" || break
  sleep 0.25
done
grep -q 'METEOR2 Autoware node ready' "$RUN_DIR/node.log" 2>/dev/null \
  || die "METEOR-2 Autoware node failed to start (see $RUN_DIR/node.log)" 4

# Optional MP4 recording
if [[ "$RECORD" -eq 1 ]]; then
  for _ in $(seq 1 80); do
    if ls "$RUN_DIR"/frames_*.jsonl >/dev/null 2>&1 && [[ -s "$(ls "$RUN_DIR"/frames_*.jsonl | head -n 1)" ]]; then
      break
    fi
    sleep 0.25
  done
  log "Recording ${W}x${H} @ ${FPS} fps -> $RUN_DIR/meteor2_bos_a0.mp4"
  cxd "exec nice -n 5 ffmpeg -loglevel warning -y -f x11grab -draw_mouse 0 -framerate $FPS -video_size ${W}x${H} -i ${DISP}.0+0,0 \
       -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -r $FPS -movflags +faststart /demo_out/meteor2_bos_a0.mp4 >/demo_out/ffmpeg.log 2>&1"
  FFMPEG_ON=1
fi

log "Demo LIVE! Close RViz2 window or press Ctrl-C to stop. Logs: $RUN_DIR"

# 8. Wait until playback finishes, RViz2 closes (user closed window), or --max-duration elapses
START_S="$(date +%s)"
while :; do
  if ! cx 'pgrep -x rviz2 >/dev/null'; then
    log "RViz2 window closed; shutting down node cleanly ..."
    cx "pkill -TERM -f '[m]eteor2_autoware_node.py'" >/dev/null 2>&1 || true
    sleep 2
    break
  fi
  if ! cx "pgrep -f '[m]eteor2_autoware_node.py' >/dev/null"; then
    log "Node finished all scenes."
    break
  fi
  NOW_S="$(date +%s)"
  if [[ "$MAX_DUR" -gt 0 ]] && (( NOW_S - START_S >= MAX_DUR )); then
    log "Reached --max-duration ${MAX_DUR}s; shutting down gracefully ..."
    cx "pkill -TERM -f '[m]eteor2_autoware_node.py'" >/dev/null 2>&1 || true
    for _ in $(seq 1 40); do
      cx "pgrep -f '[m]eteor2_autoware_node.py' >/dev/null" || break
      sleep 0.25
    done
    break
  fi
  sleep 1
done

if [[ "$FFMPEG_ON" -eq 1 ]]; then
  cx 'pkill -INT -x ffmpeg; for i in $(seq 1 60); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done' >/dev/null 2>&1 || true
  FFMPEG_ON=0
  log "Recorded video: $RUN_DIR/meteor2_bos_a0.mp4"
fi

if [[ -f "$RUN_DIR/summary.json" ]]; then
  log "Run summary ($RUN_DIR/summary.json):"
  cat "$RUN_DIR/summary.json" >&2
  echo "" >&2
fi
log "Done: $RUN_DIR"
