#!/usr/bin/env bash
# run_ces_demo.sh - One-command launcher for the QuietBox2 CES Split-Screen Autoware + RViz Demo.
#
#   LEFT-TOP    : VisionPilot 3-in-1 (AutoSteer + AutoSpeed + AutoDrive) on Blackhole Chip 0 (:20000)
#   LEFT-BOTTOM : Native Autoware 3D RViz2 Viewport (VisionPilot 3D State)
#   RIGHT (full): AutoE2E Reactive v1.0 (6-Cam BEV + Lanelet2 + GRU)     on Blackhole Chip 1 (:20001)
#   BOTTOM BAR  : Live 4-Card Comparison Scorecard (VisionPilot vs AutoE2E)
#   DATA        : KITScenes Multimodal val scenes (default: ba826f49 d96782f8)
#
# Usage:
#   ces-demo/demo-1/scripts/run_ces_demo.sh [options]
#
# Options:
#   --booth                 12-hour exhibition booth mode (= --x11 --loop --watchdog + idle/sleep inhibit)
#   --x11                   Show live single-window Autoware RViz2 on QuietBox2 display ($DISPLAY, default :0)
#   --record                Record offscreen RViz via Xvfb + ffmpeg to <run_dir>/ces_demo.mp4
#   --scenes "LIST"         KITScenes val scene IDs (default from ces_demo.ini: "ba826f49 d96782f8")
#   --data-dir DIR          KITScenes extracted scenes directory (default: ~/data/tt-autoware/ces-kitscenes)
#   --synthetic             Use built-in procedural KITScenes-like scene (smoke test without dataset files)
#   --rate R                Replay speed multiplier (default: 0.85 = smooth 0-drop AutoE2E & VisionPilot)
#   --loop                  Continuous auto-looping across scenes (exhibition booth mode)
#   --size WxH              Total window geometry (default: 2560x1440; fallback: 1920x1080)
#   --layout MODE           unified (default: single native RViz2 window) | dual-rviz
#   --fps N                 RViz render rate and video FPS (default: 30)
#   --gl auto|dri|software  OpenGL backend inside container (auto probes AMD iGPU /dev/dri then falls back)
#   --vp-url URL            Override VisionPilot server URL inside Docker net (default from ces_demo.ini)
#   --ae-url URL            Override AutoE2E server URL inside Docker net (default from ces_demo.ini)
#   --max-duration SEC      Stop after SEC seconds (recommended when pairing --loop with --record)
#   --watchdog              Enable 12-hour watchdog (auto-restarts dead RViz/nodes & unhealthy TT servers)
#   --name NAME             Autoware container name (default: ttaw-ces-viz; must start with ttaw-)
#   --config PATH           Path to ces_demo.ini
#   --keep                  Leave container running on exit
#   --dry-run               Print resolved layout and commands without invoking Docker or devices
#   -h, --help              Show this help text
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SELF")"
CES_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_PY="$SCRIPT_DIR/ces_config.py"
RVIZ_LIB="$SCRIPT_DIR/ces_rviz_lib.py"
CONFIG_FILE="${CES_DEMO_CONFIG:-$CES_ROOT/config/ces_demo.ini}"
DDS_XML="$CES_ROOT/config/cyclonedds_ces.xml"

CES_HOME="${CES_HOME:-${TTAW_HOME:-$HOME/ttaw-phase0}/ces-demo}"
DATA_DIR="${CES_DATA_DIR:-$HOME/data/tt-autoware/ces-kitscenes}"

X11=0; RECORD=0; SYNTHETIC=0; LOOP=0; WATCHDOG=0; KEEP=0; DRY=0
SCENES=""; RATE="0.85"; SIZE=""; FPS=""; GL_MODE=""; LAYOUT="unified"
VP_URL=""; AE_URL=""; MAX_DUR="0"; NAME="ttaw-ces-viz"

log()  { printf '[ces_demo %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[ces_demo] ERROR: %s\n' "$*" >&2; exit "${2:-2}"; }
usage(){ sed -n '2,/^set -euo/p' "$SELF" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --booth)        X11=1; LOOP=1; WATCHDOG=1; shift ;;
    --x11)          X11=1; shift ;;
    --record)       RECORD=1; shift ;;
    --scenes)       SCENES="${2:?}"; shift 2 ;;
    --data-dir)     DATA_DIR="${2:?}"; shift 2 ;;
    --synthetic)    SYNTHETIC=1; shift ;;
    --rate)         RATE="${2:?}"; shift 2 ;;
    --loop)         LOOP=1; shift ;;
    --size)         SIZE="${2:?}"; shift 2 ;;
    --layout)       LAYOUT="${2:?}"; shift 2 ;;
    --fps)          FPS="${2:?}"; shift 2 ;;
    --gl)           GL_MODE="${2:?}"; shift 2 ;;
    --vp-url)       VP_URL="${2:?}"; shift 2 ;;
    --ae-url)       AE_URL="${2:?}"; shift 2 ;;
    --max-duration) MAX_DUR="${2:?}"; shift 2 ;;
    --watchdog)     WATCHDOG=1; shift ;;
    --name)         NAME="${2:?}"; shift 2 ;;
    --config)       CONFIG_FILE="${2:?}"; shift 2 ;;
    --keep)         KEEP=1; shift ;;
    --dry-run)      DRY=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              usage >&2; die "unknown option: $1" ;;
  esac
done

# Load configuration from ces_demo.ini
eval "$(python3 -B "$CONFIG_PY" host --config "$CONFIG_FILE" --shell)"
eval "$(python3 -B "$CONFIG_PY" model vision-pilot --config "$CONFIG_FILE" --shell | sed 's/^MOD_/VP_/')"
eval "$(python3 -B "$CONFIG_PY" model auto-e2e --config "$CONFIG_FILE" --shell | sed 's/^MOD_/AE_/')"

SCENES="${SCENES:-$CFG_DEFAULT_SCENES}"
SCENES="${SCENES//,/ }"
SIZE="${SIZE:-$CFG_DEFAULT_SIZE}"
FPS="${FPS:-$CFG_FPS}"
GL_MODE="${GL_MODE:-$CFG_GL_MODE}"
VP_URL="${VP_URL:-$VP_IN_NETWORK_URL}"
AE_URL="${AE_URL:-$AE_IN_NETWORK_URL}"
DOCKER_NET="${CFG_NETWORK}"

[[ "$NAME" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--name must start with ttaw-"
[[ "$SIZE" =~ ^([0-9]+)x([0-9]+)$ ]] || die "--size must be WxH (got '$SIZE')"
W="${BASH_REMATCH[1]}"; H="${BASH_REMATCH[2]}"
LEFT_W=$((W / 2)); RIGHT_W=$((W - LEFT_W))
[[ "$RATE" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--rate must be a positive number"
[[ "$FPS" =~ ^[1-9][0-9]?$ ]] || die "--fps must be 1-99"
[[ "$MAX_DUR" =~ ^[0-9]+$ ]] || die "--max-duration must be an integer >= 0"
case "$GL_MODE" in auto|dri|software) ;; *) die "--gl must be auto, dri, or software" ;; esac
[ "$X11" = 1 ] && [ "$RECORD" = 1 ] && die "--x11 and --record are mutually exclusive"
[ "$RECORD" = 1 ] && [ "$LOOP" = 1 ] && [ "$MAX_DUR" = 0 ] && die "--record with --loop requires --max-duration SEC"

RUN_DIR="$CES_HOME/logs/runs/ces_$(date -u +%Y%m%dT%H%M%SZ)"

if [ "$DRY" = 1 ]; then
  echo "=== CES Split-Screen Demo DRY-RUN ==="
  echo "  config:       $CONFIG_FILE"
  echo "  run_dir:      $RUN_DIR"
  echo "  container:    $NAME  (network=$DOCKER_NET, no NVIDIA GPU, gl=$GL_MODE)"
  echo "  display:      ${W}x${H} @ ${FPS} fps  (LEFT=${LEFT_W}x${H} @ 0,0 | RIGHT=${RIGHT_W}x${H} @ ${LEFT_W},0)"
  echo "  mode:         x11=$X11  record=$RECORD  loop=$LOOP  watchdog=$WATCHDOG  max_duration=${MAX_DUR}s"
  echo "  dataset:      synthetic=$SYNTHETIC  data_dir=$DATA_DIR  scenes=[$SCENES]  rate=$RATE"
  echo "  LEFT  server: $VP_URL  (host health: $VP_HOST_URL/health, chip=$VP_CHIP)"
  echo "  RIGHT server: $AE_URL  (host health: $AE_HOST_URL/health, chip=$AE_CHIP)"
  echo "  RViz configs: $RUN_DIR/vision_pilot.rviz  +  $RUN_DIR/auto_e2e.rviz"
  exit 0
fi

# Verify dataset presence (unless --synthetic)
if [ "$SYNTHETIC" = 0 ]; then
  for s in $SCENES; do
    [ -f "$DATA_DIR/$s/frames.json" ] || die "KITScenes scene '$s' missing at $DATA_DIR/$s/frames.json (extract via kitscenes_lib.py or pass --synthetic)"
  done
fi

# Verify both TT model servers are healthy on loopback
check_server_health() {
  local label="$1" url="$2" expected="$3" body
  body="$(curl -fsS -m 5 "${url}/health" 2>/dev/null || true)"
  grep -q '"status" *: *"ok"' <<<"$body" && grep -q "$expected" <<<"$body" \
    || die "$label server not healthy at ${url}/health (got: ${body:-unreachable}); start via: ces-demo/demo-1/scripts/ces_serve.sh start all --wait" 3
  printf '%s\n' "$body"
}
mkdir -p "$RUN_DIR/ros_log"
check_server_health "VisionPilot" "$VP_HOST_URL" "vision_pilot" >"$RUN_DIR/vp_health.json"
check_server_health "AutoE2E" "$AE_HOST_URL" "auto_e2e" >"$RUN_DIR/ae_health.json"
curl -fsS -m 5 "${VP_HOST_URL}/info" >"$RUN_DIR/vp_info.json" 2>/dev/null || true
curl -fsS -m 5 "${AE_HOST_URL}/info" >"$RUN_DIR/ae_info.json" 2>/dev/null || true

# Select Autoware image (derived if present, else stock Humble 2.0.0)
IMAGE=""
if docker image inspect "$CFG_DERIVED_IMAGE" >/dev/null 2>&1; then
  IMAGE="$CFG_DERIVED_IMAGE"
elif docker image inspect "$CFG_AUTOWARE_IMAGE" >/dev/null 2>&1; then
  IMAGE="$CFG_AUTOWARE_IMAGE"
else
  die "Autoware image not found locally ($CFG_AUTOWARE_IMAGE); pull it first"
fi

# Ensure Docker bridge network exists and both servers are attached
if ! docker network inspect "$DOCKER_NET" >/dev/null 2>&1; then
  docker network create "$DOCKER_NET" >/dev/null
fi
docker network connect "$DOCKER_NET" "$VP_CONTAINER" >/dev/null 2>&1 || true
docker network connect "$DOCKER_NET" "$AE_CONTAINER" >/dev/null 2>&1 || true

# Generate Left & Right tiled RViz configs
python3 -B "$RVIZ_LIB" --make-rviz-configs "$RUN_DIR" --size "${W}x${H}" --frame-rate "$FPS" >&2

# Prepare Autoware container flags (NO NVIDIA GPU; optional AMD iGPU /dev/dri)
if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = true ]; then
  log "stopping existing container $NAME"; docker stop -t 20 "$NAME" >/dev/null
fi
docker rm "$NAME" >/dev/null 2>&1 || true

RUN_ARGS=(
  docker run -d --name "$NAME" --init --network "$DOCKER_NET" --user 0:0
  --shm-size 8g --ulimit nofile=1048576:1048576 --stop-timeout 30
  --cap-add NET_ADMIN --sysctl net.ipv4.ipfrag_time=3 --sysctl net.ipv4.ipfrag_high_thresh=134217728
  --entrypoint /bin/bash
  -e HOME=/root -e ROS_LOG_DIR=/ces_out/ros_log
  -e CYCLONEDDS_URI=file:///ces_cfg/cyclonedds_ces.xml
  -v "$SCRIPT_DIR:/ces_scripts:ro"
  -v "$CES_ROOT/config:/ces_cfg:ro"
  -v "$RUN_DIR:/ces_out"
)
if [ "$SYNTHETIC" = 0 ]; then
  RUN_ARGS+=(-v "$DATA_DIR:/ces_data:ro")
fi

USE_DRI=0
if [ "$GL_MODE" = "dri" ] || { [ "$GL_MODE" = "auto" ] && [ -d /dev/dri ]; }; then
  if [ -d /dev/dri ]; then
    RUN_ARGS+=(--device /dev/dri:/dev/dri)
    USE_DRI=1
  elif [ "$GL_MODE" = "dri" ]; then
    die "--gl dri requested but /dev/dri is absent"
  fi
fi

DISP=":0"
if [ "$X11" = 1 ]; then
  DISP="${DISPLAY:-:0}"
  [ -d /tmp/.X11-unix ] || die "--x11 requires /tmp/.X11-unix"
  RUN_ARGS+=(-e "DISPLAY=$DISP" -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
  XAUTH_SRC="${XAUTHORITY:-}"
  if [ -z "$XAUTH_SRC" ] || [ ! -f "$XAUTH_SRC" ]; then
    # GNOME Wayland / XWayland (Ubuntu 24.04 on QuietBox2) keeps the cookie under /run/user/<uid>/
    XAUTH_SRC="$(ls -t "/run/user/$(id -u)"/.mutter-Xwaylandauth.* 2>/dev/null | head -n 1 || true)"
  fi
  if [ -n "$XAUTH_SRC" ] && [ -f "$XAUTH_SRC" ]; then
    RUN_ARGS+=(-v "$XAUTH_SRC:/tmp/xauth:ro" -e "XAUTHORITY=/tmp/xauth")
  fi
else
  DISP=":99"
fi

log "starting Autoware container $NAME ($IMAGE, gl=$GL_MODE dri=$USE_DRI, run_dir=$RUN_DIR)"
"${RUN_ARGS[@]}" "$IMAGE" -c 'ip link set lo multicast on 2>/dev/null || true; exec sleep infinity' >/dev/null

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "${INHIBIT_PID:-}" ]; then
    kill "$INHIBIT_PID" >/dev/null 2>&1 || true
  fi
  if [ -n "${GNOME_INHIBIT_COOKIE:-}" ] && command -v gdbus >/dev/null 2>&1; then
    gdbus call --session --dest org.gnome.SessionManager \
      --object-path /org/gnome/SessionManager \
      --method org.gnome.SessionManager.Uninhibit "$GNOME_INHIBIT_COOKIE" >/dev/null 2>&1 || true
  fi
  if [ "${FFMPEG_ON:-0}" = 1 ]; then
    docker exec "$NAME" bash -c 'pkill -INT -x ffmpeg; for i in $(seq 1 40); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done' >/dev/null 2>&1 || true
  fi
  if [ "$KEEP" = 0 ]; then
    docker stop -t 20 "$NAME" >/dev/null 2>&1 || true
    docker rm "$NAME" >/dev/null 2>&1 || true
  else
    log "container $NAME kept (--keep)"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Prevent GNOME / systemd screen blanking, sleep & auto-lock during 12-hour live exhibition runs!
INHIBIT_PID=""
GNOME_INHIBIT_COOKIE=""
if [ "$X11" = 1 ] && { [ "$LOOP" = 1 ] || [ "$WATCHDOG" = 1 ]; }; then
  if command -v systemd-inhibit >/dev/null 2>&1; then
    systemd-inhibit --what=idle:sleep:handle-lid-switch --who="QuietBox2 CES Demo" \
      --why="12-hour continuous CES exhibition demo" sleep infinity >/dev/null 2>&1 &
    INHIBIT_PID=$!
    log "systemd idle/sleep inhibitor active (pid=$INHIBIT_PID)"
  fi
  if command -v gdbus >/dev/null 2>&1; then
    _ic="$(gdbus call --session --dest org.gnome.SessionManager \
      --object-path /org/gnome/SessionManager \
      --method org.gnome.SessionManager.Inhibit \
      "QuietBox2 CES Demo" 0 "12-hour continuous CES exhibition demo" 12 2>/dev/null || true)"
    GNOME_INHIBIT_COOKIE="$(sed -n 's/.*uint32 \([0-9]\+\).*/\1/p' <<<"$_ic")"
    [ -n "$GNOME_INHIBIT_COOKIE" ] && log "GNOME SessionManager screen-idle/suspend inhibitor active (cookie=$GNOME_INHIBIT_COOKIE)"
  fi
fi

ROSENV='source /opt/ros/humble/setup.bash; source /opt/autoware/setup.bash 2>/dev/null || true; export ROS_LOG_DIR=/ces_out/ros_log'
cx()  { docker exec "$NAME" bash -c "$ROSENV; $1"; }
cxd() { docker exec -d "$NAME" bash -c "$ROSENV; $1"; }

# Offscreen Xvfb + ffmpeg setup when not --x11
if [ "$X11" = 0 ]; then
  NEED_PKGS=()
  cx 'command -v Xvfb >/dev/null' || NEED_PKGS+=(xvfb x11-utils)
  if [ "$RECORD" = 1 ]; then
    cx 'command -v ffmpeg >/dev/null' || NEED_PKGS+=(ffmpeg)
  fi
  if [ "${#NEED_PKGS[@]}" -gt 0 ]; then
    log "installing ${NEED_PKGS[*]} inside $NAME (no package upgrades/removals permitted)"
    cx "set -e; export DEBIAN_FRONTEND=noninteractive; apt-get update -qq >/ces_out/apt.log 2>&1;
        sim=\$(apt-get install -s --no-install-recommends ${NEED_PKGS[*]} 2>&1);
        if echo \"\$sim\" | grep -Eq '^(Inst [^ ]+ \[|Remv )'; then exit 3; fi;
        apt-get install -y -qq --no-install-recommends ${NEED_PKGS[*]} >>/ces_out/apt.log 2>&1" \
      || die "failed to install ${NEED_PKGS[*]} inside container" 4
  fi
  cxd "exec Xvfb $DISP -screen 0 ${W}x${H}x24 -nolisten tcp >/ces_out/xvfb.log 2>&1"
  for _ in $(seq 1 40); do cx "DISPLAY=$DISP xdpyinfo >/dev/null 2>&1" && break; sleep 0.25; done
  cx "DISPLAY=$DISP xdpyinfo >/dev/null 2>&1" || die "Xvfb did not start (see $RUN_DIR/xvfb.log)" 4
fi

# Determine GL env inside container (auto-probe DRI vs llvmpipe software GL).
# Under Xvfb (:99) use llvmpipe software GL (Xvfb has no DRI3 screen); under --x11 use AMD RadeonSI DRI.
GL_ENV="LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=${CFG_LLVMPIPE_THREADS}"
if [ "$USE_DRI" = 1 ] && [ "$X11" = 1 ]; then
  if [ "$GL_MODE" = "dri" ]; then
    GL_ENV="LIBGL_ALWAYS_SOFTWARE=0"
  elif cx 'test -e /dev/dri/renderD128 && (ls /usr/lib/x86_64-linux-gnu/dri/radeonsi_dri.so >/dev/null 2>&1 || glxinfo -B 2>/dev/null | grep -qiE "AMD|Radeon|radeonsi")'; then
    GL_ENV="LIBGL_ALWAYS_SOFTWARE=0"
    log "AMD Radeon iGPU DRI OpenGL enabled inside container (RAPHAEL_MENDOCINO / radeonsi)"
  else
    log "AMD DRI probe fell back to software GL (llvmpipe, ${CFG_LLVMPIPE_THREADS} threads)"
  fi
elif [ "$USE_DRI" = 1 ] && [ "$GL_MODE" = "dri" ]; then
  GL_ENV="LIBGL_ALWAYS_SOFTWARE=0"
fi

# Decimate Autoware Lexus ego mesh for smooth 30 fps RViz rendering
EGO_ARGS=""
if cx 'set -e; d=$(ros2 pkg prefix autoware_sample_vehicle_description)/share/autoware_sample_vehicle_description/mesh;
       python3 -B /ces_scripts/ces_rviz_lib.py --make-ego-mesh /ces_out/ego_mesh --mesh-src "$d/lexus.dae"' >"$RUN_DIR/ego_mesh.log" 2>&1; then
  EGO_ARGS="--ego-mesh file:///ces_out/ego_mesh/lexus.dae"
  log "ego mesh: $(tail -n 1 "$RUN_DIR/ego_mesh.log")"
else
  log "WARN: ego mesh decimation skipped (using stock Lexus mesh)"
fi

# Launch visualization: default `unified` = ONE SINGLE NATIVE AUTOWARE RViz2 WINDOW!
#   LEFT-TOP    : VisionPilot 2D (Chip 0) [compressed JPEG, HF demo style]
#   LEFT-BOTTOM : Native Autoware 3D RViz2 Viewport (VisionPilot 3D State)
#   RIGHT (full): AutoE2E Reactive v1.0 (Chip 1) [compressed JPEG, HF demo style]
if [ "$LAYOUT" = "unified" ]; then
  cat >"$RUN_DIR/rviz_ces_dark.qss" <<'QSS'
QMainWindow, QWidget { background-color: #0b0f17; color: #cbd5e1; }
QMainWindow::separator { background: #243044; width: 3px; height: 3px; }
QDockWidget { color: #e2e8f0; font-weight: 600; titlebar-close-icon: none; titlebar-normal-icon: none; }
QDockWidget::title { background-color: #111722; padding: 4px 10px; border-bottom: 1px solid #243044; text-align: left; }
QMenuBar { background-color: #0d121c; color: #94a3b8; border-bottom: 1px solid #1e293b; }
QMenuBar::item:selected { background-color: #1e293b; color: #f8fafc; }
QToolBar { background-color: #0d121c; border-bottom: 1px solid #1e293b; spacing: 4px; }
QToolButton { background-color: #151c29; color: #cbd5e1; border: 1px solid #243044; border-radius: 3px; padding: 2px 6px; }
QToolButton:checked, QToolButton:hover { background-color: #1e293b; color: #f8fafc; }
QStatusBar { background-color: #0d121c; color: #94a3b8; border-top: 1px solid #1e293b; }
QPushButton { background-color: #151c29; color: #cbd5e1; border: 1px solid #243044; border-radius: 3px; padding: 2px 8px; }
QSS
  log "launching ONE SINGLE NATIVE Autoware RViz2 window (${W}x${H}) on $DISP (LEFT: VP 2D+3D | RIGHT: AutoE2E HF)"
  cxd "export DISPLAY=$DISP $GL_ENV; exec rviz2 -d /ces_out/ces_unified.rviz -s '' -stylesheet /ces_out/rviz_ces_dark.qss >/ces_out/rviz_unified.log 2>&1"
  sleep 4
else
  log "launching LEFT RViz2 (VisionPilot) and RIGHT RViz2 (AutoE2E) on $DISP (${W}x${H})"
  cxd "export DISPLAY=$DISP $GL_ENV; exec rviz2 -d /ces_out/vision_pilot.rviz >/ces_out/rviz_vp.log 2>&1"
  cxd "export DISPLAY=$DISP $GL_ENV; exec rviz2 -d /ces_out/auto_e2e.rviz >/ces_out/rviz_ae.log 2>&1"
  sleep 5
fi

# Launch 3 SEPARATE OS processes (player / visionpilot / autoe2e) -> zero Python GIL contention!
COMMON_ARGS=(
  --data-dir /ces_data
  --scenes $SCENES
  --rate "$RATE"
  --vp-url "$VP_URL"
  --ae-url "$AE_URL"
  --vp-chip "$VP_CHIP"
  --ae-chip "$AE_CHIP"
  --log-dir /ces_out
)
[ "$SYNTHETIC" = 1 ] && COMMON_ARGS+=(--synthetic)
[ "$LOOP" = 1 ] && COMMON_ARGS+=(--loop)
[ "$LAYOUT" = "unified" ] && COMMON_ARGS+=(--unified)
[ -n "$EGO_ARGS" ] && COMMON_ARGS+=($EGO_ARGS)

log "starting decoupled ROS 2 nodes (visionpilot + autoe2e + compare + player, rate=$RATE, layout=$LAYOUT)"
cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role visionpilot ${COMMON_ARGS[*]} >/ces_out/node_vp.log 2>&1"
cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role autoe2e ${COMMON_ARGS[*]} >/ces_out/node_ae.log 2>&1"
cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role compare ${COMMON_ARGS[*]} >/ces_out/node_cmp.log 2>&1"
sleep 1
cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role player ${COMMON_ARGS[*]} >/ces_out/node_player.log 2>&1"

# Wait for first output from both models before starting recording
if [ "$RECORD" = 1 ]; then
  for _ in $(seq 1 120); do
    if [ -s "$RUN_DIR/vp_frames.jsonl" ] && [ -s "$RUN_DIR/ae_frames.jsonl" ]; then break; fi
    sleep 0.5
  done
  log "recording single-window ${W}x${H} @ ${FPS} fps -> $RUN_DIR/ces_demo.mp4"
  cxd "exec nice -n 5 ffmpeg -loglevel warning -y -f x11grab -draw_mouse 0 -framerate $FPS -video_size ${W}x${H} -i ${DISP}.0+0,0 \
       -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -r $FPS -movflags +faststart /ces_out/ces_demo.mp4 >/ces_out/ffmpeg.log 2>&1"
  FFMPEG_ON=1
fi

# Monitor execution (bounded duration, full 12-hour booth watchdog, or wait until player node finishes)
START_S="$(date +%s)"
VP_FAILS=0; AE_FAILS=0
VP_RESTARTS=0; AE_RESTARTS=0
VP_LAST_RST=0; AE_LAST_RST=0
HOUR_EPOCH="$START_S"
SERVE_SH="$SCRIPT_DIR/ces_serve.sh"

recover_tt_server() {
  local mkey="$1" mcont="$2" now_s="$3" last_rst_var="$4" cnt_var="$5"
  local last_rst="${!last_rst_var}" cnt="${!cnt_var}"
  if [ $((now_s - last_rst)) -lt 30 ]; then
    return 0
  fi
  if [ "$cnt" -ge 6 ]; then
    log "WATCHDOG ERROR: $mkey hit max 6 restarts/hour; leaving alone for operator inspection"
    return 0
  fi
  log "WATCHDOG RECOVER: gracefully restarting $mkey via ces_serve.sh (SIGTERM only, never kill -9)"
  "$SERVE_SH" stop "$mkey" --config "$CONFIG_FILE" >>"$RUN_DIR/watchdog.log" 2>&1 || true
  if "$SERVE_SH" start "$mkey" --wait 180 --config "$CONFIG_FILE" >>"$RUN_DIR/watchdog.log" 2>&1; then
    docker network connect "$DOCKER_NET" "$mcont" >/dev/null 2>&1 || true
    log "WATCHDOG RECOVER: $mkey is healthy again"
  else
    log "WATCHDOG ERROR: $mkey recovery failed (see $RUN_DIR/watchdog.log)"
  fi
  eval "$last_rst_var=$now_s"
  eval "$cnt_var=$((cnt + 1))"
}

while :; do
  NOW_S="$(date +%s)"
  if [ $((NOW_S - HOUR_EPOCH)) -ge 3600 ]; then
    VP_RESTARTS=0; AE_RESTARTS=0; HOUR_EPOCH="$NOW_S"
  fi
  if ! cx 'pgrep -f "ces_replay_node.py --role player" >/dev/null'; then
    if [ "$WATCHDOG" = 1 ] && [ "$LOOP" = 1 ]; then
      log "WATCHDOG: player node exited unexpectedly; restarting"
      cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role player ${COMMON_ARGS[*]} >>/ces_out/node_player.log 2>&1"
    else
      break
    fi
  fi
  if [ "$WATCHDOG" = 1 ]; then
    # Supervise RViz2 + all ROS 2 inference/comparison nodes inside the container
    if [ "$LAYOUT" = "unified" ] && ! cx 'pgrep -x rviz2 >/dev/null'; then
      log "WATCHDOG: rviz2 exited unexpectedly; restarting unified window"
      cxd "export DISPLAY=$DISP $GL_ENV; exec rviz2 -d /ces_out/ces_unified.rviz -s '' -stylesheet /ces_out/rviz_ces_dark.qss >>/ces_out/rviz_unified.log 2>&1"
    fi
    for _r in visionpilot autoe2e compare; do
      if ! cx "pgrep -f 'ces_replay_node.py --role ${_r}' >/dev/null"; then
        log "WATCHDOG: node '${_r}' exited unexpectedly; restarting"
        cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role ${_r} ${COMMON_ARGS[*]} >>/ces_out/node_${_r}.log 2>&1"
      fi
    done
    # Supervise both Blackhole model servers (Chip 0 VisionPilot & Chip 1 AutoE2E)
    if curl -fsS -m 3 "${VP_HOST_URL}/health" 2>/dev/null | grep -q '"status" *: *"ok"'; then
      VP_FAILS=0
    else
      VP_FAILS=$((VP_FAILS + 1))
      log "WATCHDOG WARN: VisionPilot /health failure #$VP_FAILS"
      if [ "$VP_FAILS" -ge 3 ]; then
        recover_tt_server "vision-pilot" "$VP_CONTAINER" "$NOW_S" VP_LAST_RST VP_RESTARTS
        VP_FAILS=0
      fi
    fi
    if curl -fsS -m 3 "${AE_HOST_URL}/health" 2>/dev/null | grep -q '"status" *: *"ok"'; then
      AE_FAILS=0
    else
      AE_FAILS=$((AE_FAILS + 1))
      log "WATCHDOG WARN: AutoE2E /health failure #$AE_FAILS"
      if [ "$AE_FAILS" -ge 3 ]; then
        recover_tt_server "auto-e2e" "$AE_CONTAINER" "$NOW_S" AE_LAST_RST AE_RESTARTS
        AE_FAILS=0
      fi
    fi
  fi
  if [ "$MAX_DUR" -gt 0 ] && [ $(( NOW_S - START_S )) -ge "$MAX_DUR" ]; then
    log "reached --max-duration ${MAX_DUR}s; stopping gracefully"
    cx 'pkill -TERM -f "ces_replay_node.py"' || true
    sleep 2
    break
  fi
  sleep 5
done

if [ "${FFMPEG_ON:-0}" = 1 ]; then
  cx 'pkill -INT -x ffmpeg; for i in $(seq 1 60); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done' || true
  FFMPEG_ON=0
  log "recorded MP4: $RUN_DIR/ces_demo.mp4"
fi
log "CES demo session finished cleanly: $RUN_DIR"
