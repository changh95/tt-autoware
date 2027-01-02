#!/usr/bin/env bash
# run_ces_phase2.sh - One-command Phase 2 launcher: CARLA 1.0 Closed-Loop on QuietBox2 (All 4 Blackhole Chips!)
#
#   CHIP 0 (:20000) : VisionPilot 3-in-1 (AutoSteer 2.0 + AutoSpeed 2.0 + AutoDrive)
#   CHIP 1 (:20001) : AutoE2E Reactive v1.0 (6-Cam BEV + OpenDRIVE HD Map + GRU Planner)
#   CHIP 2 & CHIP 3 : CARLA 1.0 (UE 5.8) Headless Renderer via tt-raster + Mesa 26.3.0
#   DISPLAY         : Single Native Autoware RViz2 Window (ces_unified.rviz) inside ttaw-ces-viz
#
# Usage:
#   ces-demo/demo-1/scripts/run_ces_phase2.sh [options]
#
# Options:
#   --booth                       Live exhibition booth mode (= --x11 --watchdog + idle/sleep inhibit)
#   --x11                         Show live single-window Autoware RViz2 on QuietBox2 display ($DISPLAY, default :0)
#   --record                      Record offscreen RViz via Xvfb + ffmpeg to <run_dir>/ces_phase2.mp4
#   --driver MODE                 Closed-loop mode: dual-ego (default, 2 independent cars!) | auto-toggle | visionpilot | autoe2e | autopilot
#   --toggle-sec SEC              Seconds per driver phase in auto-toggle mode (default: 30)
#   --map NAME                    CARLA 1.0 map name (default: Town05_Opt)
#   --no-reload                   Skip load_world if CARLA already has the requested map loaded
#   --traffic N                   Number of CARLA Traffic Manager NPC vehicles per server (default: 12)
#   --postprocess                 Enable UE5 camera postprocess effects (default: ON; photorealistic sky + FXAA + ACES)
#   --no-postprocess              Disable UE5 camera postprocess effects
#   --photoreal                   Use Official 13GB CARLA 1.0 Deferred (real CSM shadows + 0ms SkyLight + Nanite)
#   --unload-clutter              Unload Props/StreetLights/ParkedVehicles/Decals/Particles (opt-in; default: OFF)
#   --keep-clutter                Keep all clutter layers (default: ON)
#   --unload-foliage              Also unload Foliage layer (opt-in; default: OFF)
#   --no-shadows                  Disable CSM sun shadows (r.ShadowQuality=0)
#   --cam-preset PRESET           Camera resolution preset: full (default, 1024px HD display + downscaled net input) | sharp (768/800px) | crisp (512px) | fast (384px)
#   --vp-infer-width N            Downscaled width for VisionPilot Chip 0 HTTP inference (default: 640 -> 640x320; 0 = native)
#   --ae-infer-width N            Max downscaled width for AutoE2E Chip 1 HTTP inference (default: 512 -> 512x272 front; 0 = native)
#   --quality-level TIER          CARLA quality tier: Custom (default, 100% Engine.ini authority) | Low | Medium | High | Epic
#   --delta SEC                   CARLA synchronous fixed_delta_seconds (default: 0.033333 = 30 Hz, exact 10 Hz AE history)
#   --target-speed MPS            Cruise target speed in m/s (default: 12.5)
#   --dual-carla                  Force 2 parallel CARLA servers: Chip 2 (Ego#1 VP) + Chip 3 (Ego#2 AE) [default for dual-ego]
#   --single-carla                Force 1 shared 2-chip CARLA server (TT_VISIBLE_DEVICES=2,3, TTR_LP_CHIPS=2)
#   --size WxH                    Total RViz2 window geometry (default from ces_demo.ini: 2560x1440)
#   --fps N                       RViz2 render rate and video FPS (default: 25 live / 20 record)
#   --gl auto|dri|software        OpenGL backend inside container (default from ces_demo.ini)
#   --carla-external              Connect to an already-running CARLA 1.0 server (do not launch CarlaUnreal.sh)
#   --carla-host HOST             CARLA RPC host reachable from container (default: host.docker.internal)
#   --carla-port PORT             CARLA #1 RPC port (default: 2000)
#   --ae-carla-port PORT          CARLA #2 RPC port for Dual-CARLA Chip 3 Ego#2 (default: 2010)
#   --ae-tm-port PORT             CARLA #2 Traffic Manager port (default: 8010)
#   --carla-dir DIR               CARLA 1.0 server root (default: /home/ttuser/experiments/carla-1.0/server)
#   --mesa-icd PATH               Mesa lavapipe/tt-raster Vulkan ICD JSON path
#   --vp-url URL                  Override VisionPilot server URL inside Docker network
#   --ae-url URL                  Override AutoE2E server URL inside Docker network
#   --max-duration SEC            Stop after SEC seconds (0 = nonstop)
#   --watchdog                    Enable continuous watchdog for RViz2, ROS 2 nodes & Chip 0/1 servers
#   --name NAME                   Autoware container name (default: ttaw-ces-viz; must start with ttaw-)
#   --config PATH                 Path to ces_demo.ini
#   --keep                        Leave Autoware container running on exit
#   --dry-run                     Print resolved Phase 2 topology, env vars & commands without launching anything
#   -h, --help                    Show this help text
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SELF")"
CES_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_PY="$SCRIPT_DIR/ces_config.py"
RVIZ_LIB="$SCRIPT_DIR/ces_rviz_lib.py"
CONFIG_FILE="${CES_DEMO_CONFIG:-$CES_ROOT/config/ces_demo.ini}"

CES_HOME="${CES_HOME:-${TTAW_HOME:-$HOME/ttaw-phase0}/ces-demo}"
EXPERIMENTS_DIR="${EXPERIMENTS_DIR:-$HOME/experiments}"
_FWD_CARLA_DIR="$EXPERIMENTS_DIR/carla-1.0-src/carla/Build/Package/Carla-1.0-Linux-Shipping"
if [ -z "${CARLA_DIR:-}" ]; then
  if [ -x "$_FWD_CARLA_DIR/CarlaUnreal.sh" ]; then
    CARLA_DIR="$_FWD_CARLA_DIR"
  else
    CARLA_DIR="$EXPERIMENTS_DIR/carla-1.0/server"
  fi
fi
MESA_ICD="${MESA_ICD:-$EXPERIMENTS_DIR/mesa-install-llvm/share/vulkan/icd.d/lvp_icd.x86_64.json}"
TT_METAL_HOME="${TT_METAL_HOME:-$EXPERIMENTS_DIR/tt-metal}"
TTRASTER_LIB="${TTRASTER_LIB:-$EXPERIMENTS_DIR/tt-raster/build/core/libttraster.so}"

X11=0; RECORD=0; WATCHDOG=0; KEEP=0; DRY=0; POSTPROCESS=1; PHOTOREAL=0; UNLOAD_CLUTTER=0; UNLOAD_FOLIAGE=0; SHADOWS=1; CARLA_EXT=0; NO_RELOAD=0; CARLA_DIR_SET=0
DUAL_CARLA="auto"
DRIVER="dual-ego"; TOGGLE_SEC="30"; MAP_NAME="Town05_Opt"; TRAFFIC="12"; DELTA="0.033333"; TARGET_SPEED="12.5"; QUALITY_LEVEL="Custom"; CAM_PRESET="full"
VP_INFER_WIDTH="640"; AE_INFER_WIDTH="512"
SIZE=""; FPS=""; GL_MODE=""; VP_URL=""; AE_URL=""; MAX_DUR="0"; NAME="ttaw-ces-viz"
CARLA_HOST="host.docker.internal"; CARLA_PORT="2000"; CARLA_AE_PORT="2010"; CARLA_AE_TM_PORT="8010"; AE_PORT_SET=0

log()  { printf '[ces_phase2 %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die()  { printf '[ces_phase2] ERROR: %s\n' "$*" >&2; exit "${2:-2}"; }
usage(){ sed -n '2,/^set -euo/p' "$SELF" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --booth)          X11=1; WATCHDOG=1; shift ;;
    --x11)            X11=1; shift ;;
    --record)         RECORD=1; shift ;;
    --driver)         DRIVER="${2:?}"; shift 2 ;;
    --toggle-sec)     TOGGLE_SEC="${2:?}"; shift 2 ;;
    --map)            MAP_NAME="${2:?}"; shift 2 ;;
    --no-reload)      NO_RELOAD=1; shift ;;
    --traffic)        TRAFFIC="${2:?}"; shift 2 ;;
    --postprocess)    POSTPROCESS=1; shift ;;
    --no-postprocess) POSTPROCESS=0; shift ;;
    --photoreal)      PHOTOREAL=1; POSTPROCESS=1; UNLOAD_CLUTTER=0; UNLOAD_FOLIAGE=0; shift ;;
    --unload-clutter) UNLOAD_CLUTTER=1; shift ;;
    --keep-clutter)   UNLOAD_CLUTTER=0; shift ;;
    --unload-foliage) UNLOAD_FOLIAGE=1; shift ;;
    --no-shadows)     SHADOWS=0; shift ;;
    --cam-preset)     CAM_PRESET="${2:?}"; shift 2 ;;
    --vp-infer-width) VP_INFER_WIDTH="${2:?}"; shift 2 ;;
    --ae-infer-width) AE_INFER_WIDTH="${2:?}"; shift 2 ;;
    --quality-level)  QUALITY_LEVEL="${2:?}"; shift 2 ;;
    --delta)          DELTA="${2:?}"; shift 2 ;;
    --target-speed)   TARGET_SPEED="${2:?}"; shift 2 ;;
    --dual-carla)     DUAL_CARLA=1; shift ;;
    --single-carla)   DUAL_CARLA=0; shift ;;
    --size)           SIZE="${2:?}"; shift 2 ;;
    --fps)            FPS="${2:?}"; shift 2 ;;
    --gl)             GL_MODE="${2:?}"; shift 2 ;;
    --carla-external) CARLA_EXT=1; shift ;;
    --carla-host)     CARLA_HOST="${2:?}"; shift 2 ;;
    --carla-port)     CARLA_PORT="${2:?}"; shift 2 ;;
    --ae-carla-port)  CARLA_AE_PORT="${2:?}"; AE_PORT_SET=1; shift 2 ;;
    --ae-tm-port)     CARLA_AE_TM_PORT="${2:?}"; shift 2 ;;
    --carla-dir)      CARLA_DIR="${2:?}"; CARLA_DIR_SET=1; shift 2 ;;
    --mesa-icd)       MESA_ICD="${2:?}"; shift 2 ;;
    --vp-url)         VP_URL="${2:?}"; shift 2 ;;
    --ae-url)         AE_URL="${2:?}"; shift 2 ;;
    --max-duration)   MAX_DUR="${2:?}"; shift 2 ;;
    --watchdog)       WATCHDOG=1; shift ;;
    --name)           NAME="${2:?}"; shift 2 ;;
    --config)         CONFIG_FILE="${2:?}"; shift 2 ;;
    --keep)           KEEP=1; shift ;;
    --dry-run)        DRY=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)                usage >&2; die "unknown option: $1" ;;
  esac
done

if [ "$PHOTOREAL" = 1 ] && [ "$CARLA_DIR_SET" = 0 ] && [ -x "$EXPERIMENTS_DIR/carla-1.0/server/CarlaUnreal.sh" ]; then
  CARLA_DIR="$EXPERIMENTS_DIR/carla-1.0/server"
fi

# Load Phase 1/2 shared hardware & model pins from ces_demo.ini
eval "$(python3 -B "$CONFIG_PY" host --config "$CONFIG_FILE" --shell)"
eval "$(python3 -B "$CONFIG_PY" model vision-pilot --config "$CONFIG_FILE" --shell | sed 's/^MOD_/VP_/')"
eval "$(python3 -B "$CONFIG_PY" model auto-e2e --config "$CONFIG_FILE" --shell | sed 's/^MOD_/AE_/')"

SIZE="${SIZE:-$CFG_DEFAULT_SIZE}"
if [ -z "$FPS" ]; then
  if [ "$RECORD" = 1 ]; then FPS="20"; else FPS="25"; fi
fi
GL_MODE="${GL_MODE:-$CFG_GL_MODE}"
VP_URL="${VP_URL:-$VP_IN_NETWORK_URL}"
AE_URL="${AE_URL:-$AE_IN_NETWORK_URL}"
DOCKER_NET="${CFG_NETWORK}"

case "$DRIVER" in dual-ego|auto-toggle|visionpilot|autoe2e|autopilot) ;; *) die "--driver must be dual-ego, auto-toggle, visionpilot, autoe2e, or autopilot (got '$DRIVER')" ;; esac
[[ "$TOGGLE_SEC" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--toggle-sec must be a positive number"
[[ "$NAME" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--name must start with ttaw-"
[[ "$SIZE" =~ ^([0-9]+)x([0-9]+)$ ]] || die "--size must be WxH (got '$SIZE')"
W="${BASH_REMATCH[1]}"; H="${BASH_REMATCH[2]}"
[[ "$TRAFFIC" =~ ^[0-9]+$ ]] || die "--traffic must be an integer >= 0"
[[ "$DELTA" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--delta must be a positive number"
[[ "$TARGET_SPEED" =~ ^[0-9]*\.?[0-9]+$ ]] || die "--target-speed must be a positive number"
[[ "$FPS" =~ ^[1-9][0-9]?$ ]] || die "--fps must be 1-99"
[[ "$CARLA_PORT" =~ ^[0-9]+$ ]] || die "--carla-port must be an integer"
[[ "$CARLA_AE_PORT" =~ ^[0-9]+$ ]] || die "--ae-carla-port must be an integer"
[[ "$CARLA_AE_TM_PORT" =~ ^[0-9]+$ ]] || die "--ae-tm-port must be an integer"
[[ "$MAX_DUR" =~ ^[0-9]+$ ]] || die "--max-duration must be an integer >= 0"
case "$GL_MODE" in auto|dri|software) ;; *) die "--gl must be auto, dri, or software" ;; esac
case "$QUALITY_LEVEL" in Custom|Low|Medium|High|Epic) ;; *) die "--quality-level must be Custom, Low, Medium, High, or Epic" ;; esac
case "$CAM_PRESET" in fast|crisp|sharp|full) ;; *) die "--cam-preset must be fast, crisp, sharp, or full" ;; esac
[[ "$VP_INFER_WIDTH" =~ ^[0-9]+$ ]] || die "--vp-infer-width must be an integer >= 0"
[[ "$AE_INFER_WIDTH" =~ ^[0-9]+$ ]] || die "--ae-infer-width must be an integer >= 0"
[ "$X11" = 1 ] && [ "$RECORD" = 1 ] && die "--x11 and --record are mutually exclusive"

if [ "$DUAL_CARLA" = "auto" ]; then
  if [ "$DRIVER" = "dual-ego" ] && [ "$CARLA_EXT" = 0 ]; then
    DUAL_CARLA=1
  else
    DUAL_CARLA=0
  fi
fi

CARLA_WHL="$CARLA_DIR/PythonAPI/carla/dist/carla-1.0-cp310-cp310-linux_x86_64.whl"
if [ -d "$CARLA_DIR/CarlaUnreal/Content/Carla/Maps/OpenDrive" ]; then
  CARLA_MAPS_DIR="$CARLA_DIR/CarlaUnreal/Content/Carla/Maps/OpenDrive"
elif [ -d "$CARLA_DIR/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive" ]; then
  CARLA_MAPS_DIR="$CARLA_DIR/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive"
else
  CARLA_MAPS_DIR="$EXPERIMENTS_DIR/carla-1.0/server/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive"
fi
XODR_HOST_PATH="$CARLA_MAPS_DIR/${MAP_NAME}.xodr"
RUN_DIR="$CES_HOME/logs/runs/ces_phase2_$(date -u +%Y%m%dT%H%M%SZ)"

P150_MGD="${TT_MESH_GRAPH_DESC_PATH:-$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto}"
if [ "$DUAL_CARLA" = 1 ]; then
  CARLA_LP_THREADS="${CARLA_LP_THREADS:-5}"
  CARLA_VS_THREADS="${CARLA_VS_THREADS:-6}"
else
  CARLA_LP_THREADS="${CARLA_LP_THREADS:-11}"
  CARLA_VS_THREADS="${CARLA_VS_THREADS:-12}"
fi
CARLA_FAST_MIP="${CARLA_FAST_MIP:-1}"
CARLA_RESIDENT_FBO="${CARLA_RESIDENT_FBO:-0}"
CARLA_ENV_STR="TT_METAL_HOME=${TT_METAL_HOME} TT_METAL_RUNTIME_ROOT=${TT_METAL_HOME} TTRASTER_LIB=${TTRASTER_LIB} TT_VISIBLE_DEVICES=2,3 TTR_DISPATCH_CORE=worker TTR_VK_DEVICE_TYPE=discrete TTR_LP=tensix TTR_LP_CHIPS=2 TTR_ALLOW_ZPREPASS=0 TTR_IGNORE_WRITEONLY_STENCIL=1 TTR_FAST_MIP=${CARLA_FAST_MIP} TTR_RESIDENT_FBO=${CARLA_RESIDENT_FBO} TTR_VS_THREADS=${CARLA_VS_THREADS} LP_NUM_THREADS=${CARLA_LP_THREADS} VK_ICD_FILENAMES=${MESA_ICD}"
CARLA_VP_ENV_STR="TT_METAL_HOME=${TT_METAL_HOME} TT_METAL_RUNTIME_ROOT=${TT_METAL_HOME} TT_MESH_GRAPH_DESC_PATH=${P150_MGD} TTRASTER_LIB=${TTRASTER_LIB} TT_VISIBLE_DEVICES=2 TTR_DISPATCH_CORE=worker TTR_VK_DEVICE_TYPE=discrete TTR_LP=tensix TTR_LP_CHIPS=1 TTR_ALLOW_ZPREPASS=0 TTR_IGNORE_WRITEONLY_STENCIL=1 TTR_FAST_MIP=${CARLA_FAST_MIP} TTR_RESIDENT_FBO=${CARLA_RESIDENT_FBO} TTR_VS_THREADS=${CARLA_VS_THREADS} LP_NUM_THREADS=${CARLA_LP_THREADS} VK_ICD_FILENAMES=${MESA_ICD}"
CARLA_AE_ENV_STR="TT_METAL_HOME=${TT_METAL_HOME} TT_METAL_RUNTIME_ROOT=${TT_METAL_HOME} TT_MESH_GRAPH_DESC_PATH=${P150_MGD} TTRASTER_LIB=${TTRASTER_LIB} TT_VISIBLE_DEVICES=3 TTR_DISPATCH_CORE=worker TTR_VK_DEVICE_TYPE=discrete TTR_LP=tensix TTR_LP_CHIPS=1 TTR_ALLOW_ZPREPASS=0 TTR_IGNORE_WRITEONLY_STENCIL=1 TTR_FAST_MIP=${CARLA_FAST_MIP} TTR_RESIDENT_FBO=${CARLA_RESIDENT_FBO} TTR_VS_THREADS=${CARLA_VS_THREADS} LP_NUM_THREADS=${CARLA_LP_THREADS} VK_ICD_FILENAMES=${MESA_ICD}"
CARLA_FLAGS="-RenderOffScreen -vulkan -nosound -AllowCPUDevices -quality-level=${QUALITY_LEVEL} -ansimalloc -ResX=64 -ResY=64 -windowed -carla-rpc-port=${CARLA_PORT}"
CARLA_AE_FLAGS="-RenderOffScreen -vulkan -nosound -AllowCPUDevices -quality-level=${QUALITY_LEVEL} -ansimalloc -ResX=64 -ResY=64 -windowed -carla-rpc-port=${CARLA_AE_PORT}"

if [ "$DRY" = 1 ]; then
  echo "=== CES Phase 2 (CARLA 1.0 Closed-Loop + tt-raster) DRY-RUN ==="
  echo "  config:         $CONFIG_FILE"
  echo "  run_dir:        $RUN_DIR"
  echo "  container:      $NAME  (network=$DOCKER_NET, --add-host=host.docker.internal:host-gateway, gl=$GL_MODE)"
  echo "  display:        ${W}x${H} @ ${FPS} fps  (Single Native RViz2: $RUN_DIR/ces_unified.rviz)"
  echo "  mode:           x11=$X11  record=$RECORD  watchdog=$WATCHDOG  dual_carla=$DUAL_CARLA  photoreal=$PHOTOREAL  max_duration=${MAX_DUR}s"
  echo "  closed-loop:    driver=$DRIVER  toggle_sec=${TOGGLE_SEC}s  map=$MAP_NAME  no_reload=$NO_RELOAD  delta=${DELTA}s  target_speed=${TARGET_SPEED}m/s  traffic=$TRAFFIC  postprocess=$POSTPROCESS  unload_clutter=$UNLOAD_CLUTTER  unload_foliage=$UNLOAD_FOLIAGE  shadows=$SHADOWS  cam_preset=$CAM_PRESET  vp_infer_w=$VP_INFER_WIDTH  ae_infer_w=$AE_INFER_WIDTH  quality=$QUALITY_LEVEL"
  echo "  CHIP 0 (VP):    $VP_URL  (host health: $VP_HOST_URL/health, chip=$VP_CHIP)"
  echo "  CHIP 1 (AE):    $AE_URL  (host health: $AE_HOST_URL/health, chip=$AE_CHIP)"
  if [ "$CARLA_EXT" = 1 ]; then
    echo "  CHIP 2-3 CARLA: external (${CARLA_HOST}:${CARLA_PORT})"
  elif [ "$DUAL_CARLA" = 1 ]; then
    echo "  CHIP 2 CARLA#1: $CARLA_VP_ENV_STR"
    echo "                  $CARLA_DIR/CarlaUnreal.sh $CARLA_FLAGS"
    echo "  CHIP 3 CARLA#2: $CARLA_AE_ENV_STR"
    echo "                  $CARLA_DIR/CarlaUnreal.sh $CARLA_AE_FLAGS"
  else
    echo "  CHIP 2-3 CARLA: $CARLA_ENV_STR"
    echo "                  $CARLA_DIR/CarlaUnreal.sh $CARLA_FLAGS"
  fi
  echo "  CARLA cp310 whl:$CARLA_WHL -> extracted to /ces_out/carla_py (PYTHONPATH)"
  echo "  OpenDRIVE map:  $XODR_HOST_PATH -> mounted /ces_carla_maps:ro"
  exit 0
fi

# Verify artifacts before launching anything
[ -f "$CARLA_WHL" ] || die "CARLA Python 3.10 wheel not found: $CARLA_WHL"
if [ "$CARLA_EXT" = 0 ]; then
  [ -x "$CARLA_DIR/CarlaUnreal.sh" ] || die "CarlaUnreal.sh not found/executable at $CARLA_DIR/CarlaUnreal.sh"
  [ -f "$MESA_ICD" ] || die "Mesa tt-raster ICD JSON not found at $MESA_ICD"
fi

# Verify Chip 0 (VisionPilot :20000) & Chip 1 (AutoE2E :20001) model servers are healthy
check_server_health() {
  local label="$1" url="$2" expected="$3" body
  body="$(curl -fsS -m 5 "${url}/health" 2>/dev/null || true)"
  grep -q '"status" *: *"ok"' <<<"$body" && grep -q "$expected" <<<"$body" \
    || die "$label server not healthy at ${url}/health (got: ${body:-unreachable}); start via: ces-demo/demo-1/scripts/ces_serve.sh start all --wait" 3
  printf '%s\n' "$body"
}
mkdir -p "$RUN_DIR/ros_log" "$RUN_DIR/carla_py"
check_server_health "VisionPilot (Chip $VP_CHIP)" "$VP_HOST_URL" "vision_pilot" >"$RUN_DIR/vp_health.json"
check_server_health "AutoE2E (Chip $AE_CHIP)" "$AE_HOST_URL" "auto_e2e" >"$RUN_DIR/ae_health.json"
curl -fsS -m 5 "${VP_HOST_URL}/info" >"$RUN_DIR/vp_info.json" 2>/dev/null || true
curl -fsS -m 5 "${AE_HOST_URL}/info" >"$RUN_DIR/ae_info.json" 2>/dev/null || true

# Cleanly extract carla-1.0 cp310 wheel into $RUN_DIR/carla_py (no base image modification, no apt/pip)
python3 -B -m zipfile -e "$CARLA_WHL" "$RUN_DIR/carla_py"
log "extracted CARLA 1.0 cp310 wheel into $RUN_DIR/carla_py"

# Select Autoware image (derived if present, else stock Humble 2.0.0)
IMAGE=""
if docker image inspect "$CFG_DERIVED_IMAGE" >/dev/null 2>&1; then
  IMAGE="$CFG_DERIVED_IMAGE"
elif docker image inspect "$CFG_AUTOWARE_IMAGE" >/dev/null 2>&1; then
  IMAGE="$CFG_AUTOWARE_IMAGE"
else
  die "Autoware image not found locally ($CFG_AUTOWARE_IMAGE); pull it first"
fi

# Ensure Docker bridge network exists and both Chip 0/1 servers are attached
if ! docker network inspect "$DOCKER_NET" >/dev/null 2>&1; then
  docker network create "$DOCKER_NET" >/dev/null
fi
docker network connect "$DOCKER_NET" "$VP_CONTAINER" >/dev/null 2>&1 || true
docker network connect "$DOCKER_NET" "$AE_CONTAINER" >/dev/null 2>&1 || true

# Generate Single Native Autoware RViz2 config (`ces_unified.rviz`)
python3 -B "$RVIZ_LIB" --make-rviz-configs "$RUN_DIR" --size "${W}x${H}" --frame-rate "$FPS" >&2

CARLA_PID=""
CARLA_AE_PID=""
INHIBIT_PID=""
GNOME_INHIBIT_COOKIE=""
FFMPEG_ON=0

_stop_carla_pid() {
  local pid="$1" label="$2" port="${3:-}"
  if [ -n "${pid:-}" ] && kill -0 "$pid" >/dev/null 2>&1; then
    log "sending SIGTERM to ${label} (pid=${pid})"
    kill -TERM -- "-$pid" >/dev/null 2>&1 || kill -TERM "$pid" >/dev/null 2>&1 || true
    # If CARLA was still in synchronous mode, wake FCarlaServer::Tick() once so RequestExit completes cleanly
    if [ -n "$port" ] && [ -d "$RUN_DIR/carla_py" ]; then
      PYTHONPATH="$RUN_DIR/carla_py:${PYTHONPATH:-}" python3 -c "
import carla
try:
    c = carla.Client('127.0.0.1', int('$port')); c.set_timeout(2.0)
    w = c.get_world(); s = w.get_settings(); s.synchronous_mode = False; w.apply_settings(s)
except Exception: pass
" >/dev/null 2>&1 || true
    fi
    for _ in $(seq 1 40); do
      kill -0 "$pid" >/dev/null 2>&1 || break
      sleep 0.5
    done
    if kill -0 "$pid" >/dev/null 2>&1; then
      log "WARN: ${label} still exiting after 20s; sending second SIGTERM"
      kill -TERM -- "-$pid" >/dev/null 2>&1 || kill -TERM "$pid" >/dev/null 2>&1 || true
    fi
  fi
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  log "tearing down Phase 2 session cleanly..."
  if [ -n "${INHIBIT_PID:-}" ]; then
    kill "$INHIBIT_PID" >/dev/null 2>&1 || true
  fi
  if [ -n "${GNOME_INHIBIT_COOKIE:-}" ] && command -v gdbus >/dev/null 2>&1; then
    gdbus call --session --dest org.gnome.SessionManager \
      --object-path /org/gnome/SessionManager \
      --method org.gnome.SessionManager.Uninhibit "$GNOME_INHIBIT_COOKIE" >/dev/null 2>&1 || true
  fi
  if [ "$FFMPEG_ON" = 1 ]; then
    docker exec "$NAME" bash -c 'pkill -INT -x ffmpeg; for i in $(seq 1 40); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done' >/dev/null 2>&1 || true
  fi
  # Gracefully stop closed-loop player first so CARLA synchronous settings are restored
  docker exec "$NAME" bash -c 'pkill -TERM -f "carla_closed_loop_player.py"' >/dev/null 2>&1 || true
  sleep 1
  if [ "$KEEP" = 0 ]; then
    docker stop -t 20 "$NAME" >/dev/null 2>&1 || true
    docker rm "$NAME" >/dev/null 2>&1 || true
  else
    log "container $NAME kept (--keep)"
  fi
  # Gracefully SIGTERM CARLA 1.0 server(s) on Chip 2 & 3 (never kill -9 on Blackhole chips!)
  _stop_carla_pid "${CARLA_PID:-}" "CARLA 1.0 (Chip 2)" "${CARLA_PORT:-}"
  _stop_carla_pid "${CARLA_AE_PID:-}" "CARLA 1.0 #2 (Chip 3)" "${CARLA_AE_PORT:-}"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

write_carla_engine_ini() {
  local home_root="$1"
  local ini_dir="${home_root}/.config/Epic/CarlaUnreal/Saved/Config/Linux"
  local shadow_q=2
  [ "$SHADOWS" = 0 ] && shadow_q=0
  mkdir -p "$ini_dir"
  # Symlink ~/.cache so tt-metal hits 100% of its persistent JIT kernel cache inside isolated HOME
  if [ -d "$HOME/.cache" ] && [ ! -e "${home_root}/.cache" ]; then
    ln -sfn "$HOME/.cache" "${home_root}/.cache"
  fi
  local cvars=""
  if [ "$PHOTOREAL" = 1 ]; then
    cvars="$(cat <<UEINI_PR
r.DisableMainViewportRendering=1
r.DynamicGlobalIlluminationMethod=0
r.ReflectionMethod=0
r.MegaLights.Allowed=0
r.CustomDepth=0
r.SceneColorFormat=3
r.Shadow.Virtual.Enable=0
r.ShadowQuality=${shadow_q}
r.Shadow.CSM.MaxCascades=1
r.Shadow.MaxResolution=512
r.Shadow.MaxCSMResolution=512
r.Shadow.DistanceScale=0.50
r.Shadow.CSM.TransitionScale=0.0
r.Shadow.RadiusThreshold=0.04
r.Shadow.PerObject=0
r.SkyLight.RealTimeReflectionCapture=0
r.SkylightIntensityMultiplier=1.2
r.VolumetricCloud=0
r.VolumetricFog=0
r.CARLA.EnableSegmentationRendering=0
r.DetailMode=1
r.MaterialQualityLevel=1
r.Streaming.MipBias=0
r.MaxAnisotropy=4
r.DefaultFeature.MotionBlur=0
r.MotionBlurQuality=0
r.AntiAliasingMethod=1
r.FXAA.Quality=2
r.Tonemapper.Quality=2
r.EyeAdaptationQuality=0
r.HZBOcclusion=2
r.StaticMeshLODDistanceScale=1.0
r.Foliage.LODDistanceScale=1.0
foliage.LODDistanceScale=1.0
foliage.DensityScale=1.0
r.SkeletalMeshLODBias=0
r.ViewDistanceScale=1.0
r.Nanite.MaxPixelsPerEdge=1.5
UEINI_PR
)"
  else
    cvars="$(cat <<UEINI_FWD
r.DisableMainViewportRendering=1
r.EarlyZPass=0
r.EarlyZPassOnlyMaterialMasking=0
r.HZBOcclusion=0
r.VolumetricCloud=0
r.VolumetricFog=0
r.Fog=0
r.CARLA.EnableSegmentationRendering=0
r.Shadow.Virtual.Enable=0
r.ShadowQuality=${shadow_q}
r.Shadow.CSM.MaxCascades=1
r.Shadow.MaxResolution=512
r.Shadow.MaxCSMResolution=512
r.Shadow.DistanceScale=0.50
r.Shadow.CSM.TransitionScale=0.0
r.Shadow.RadiusThreshold=0.04
r.Shadow.PerObject=0
r.LightFunctionQuality=0
r.DistanceFieldShadowing=0
r.DistanceFieldAO=0
r.SkyLight.RealTimeReflectionCapture=0
r.SkylightIntensityMultiplier=1.0
r.DetailMode=1
r.AntiAliasingMethod=1
r.FXAA.Quality=2
r.Tonemapper.Quality=2
r.EyeAdaptationQuality=0
r.DefaultFeature.MotionBlur=0
r.MotionBlurQuality=0
r.BloomQuality=0
r.DepthOfFieldQuality=0
r.AmbientOcclusionLevels=0
r.LightShaftQuality=0
r.SSR.Quality=0
r.TranslucencyLightingVolume.Blur=0
r.MaterialQualityLevel=1
r.Streaming.MipBias=0
r.MaxAnisotropy=4
r.SkyAtmosphere.FastSkyLUT.Width=64
r.SkyAtmosphere.FastSkyLUT.Height=32
r.SkyAtmosphere.AerialPerspectiveLUT.Width=16
r.SkyAtmosphere.SampleCountMax=8
r.StaticMeshLODDistanceScale=1.0
r.Foliage.LODDistanceScale=1.0
foliage.LODDistanceScale=1.0
foliage.DensityScale=1.0
r.SkeletalMeshLODBias=0
r.ViewDistanceScale=1.0
UEINI_FWD
)"
  fi
  printf '[SystemSettings]\n%s\n\n[ConsoleVariables]\n%s\n' "$cvars" "$cvars" >"$ini_dir/Engine.ini"
  cat >"$ini_dir/GameUserSettings.ini" <<SCALINI
[/Script/Engine.GameUserSettings]
bUseVSync=False
bUseDynamicResolution=False
FrameRateLimit=0.000000

[ScalabilityGroups]
sg.ResolutionQuality=100.000000
sg.ViewDistanceQuality=2
sg.AntiAliasingQuality=2
sg.ShadowQuality=${shadow_q}
sg.GlobalIlluminationQuality=0
sg.ReflectionQuality=0
sg.PostProcessQuality=1
sg.TextureQuality=2
sg.EffectsQuality=1
sg.FoliageQuality=3
sg.ShadingQuality=2
sg.LandscapeQuality=2
SCALINI
}

wait_carla_port() {
  local pid="$1" port="$2" log_path="$3" label="$4" ready=0
  for _ in $(seq 1 180); do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      die "${label} exited prematurely (see ${log_path})" 5
    fi
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', ${port}), 1.0); s.close()" 2>/dev/null; then
      ready=1
      break
    fi
    sleep 1
  done
  [ "$ready" = 1 ] || die "${label} RPC port ${port} not ready after 180s (see ${log_path})" 5
}

# Launch CARLA 1.0 on Blackhole Chip 2 & Chip 3 via tt-raster + Mesa 26.3.0 (unless --carla-external)
if [ "$CARLA_EXT" = 0 ]; then
  if [ "$DUAL_CARLA" = 1 ]; then
    [ -f "$P150_MGD" ] || die "Single-chip Blackhole mesh graph descriptor not found: $P150_MGD"
    CARLA_VP_CFG="$RUN_DIR/carla_vp_cfg"
    CARLA_AE_CFG="$RUN_DIR/carla_ae_cfg"
    if [ "${CARLA_KEEP_ENGINE_INI:-0}" != "1" ]; then
      write_carla_engine_ini "$CARLA_VP_CFG"
      write_carla_engine_ini "$CARLA_AE_CFG"
    fi
    log "launching Dual-CARLA 1.0: Chip 2 Ego#1 VP (port=$CARLA_PORT) + Chip 3 Ego#2 AE (port=$CARLA_AE_PORT)"
    CARLA_VP_PIN=(); CARLA_AE_PIN=()
    if command -v taskset >/dev/null 2>&1 && [ "$(nproc)" -ge 16 ]; then
      # Exclusive 3+3+2 physical-core partition on 8C/16T QuietBox2:
      #   Chip 2 CARLA#1 -> cores 0-2 (threads 0-2,8-10), LP=3 VS=3
      #   Chip 3 CARLA#2 -> cores 3-5 (threads 3-5,11-13), LP=3 VS=3
      #   RViz2 + ROS2 container + Chip 0/1 model servers -> cores 6-7 (threads 6-7,14-15) (zero CARLA core stealing!)
      CARLA_VP_PIN=(taskset -c 0-2,8-10)
      CARLA_AE_PIN=(taskset -c 3-5,11-13)
    fi
    CARLA_VP_CMD=(
      "${CARLA_VP_PIN[@]}"
      env
      "HOME=${CARLA_VP_CFG}"
      "TT_METAL_HOME=${TT_METAL_HOME}"
      "TT_METAL_RUNTIME_ROOT=${TT_METAL_HOME}"
      "TT_MESH_GRAPH_DESC_PATH=${P150_MGD}"
      "TTRASTER_LIB=${TTRASTER_LIB}"
      TT_VISIBLE_DEVICES=2
      TTR_DISPATCH_CORE=worker
      TTR_VK_DEVICE_TYPE=discrete
      TTR_LP=tensix
      TTR_LP_CHIPS=1
      TTR_ALLOW_ZPREPASS=0
      TTR_IGNORE_WRITEONLY_STENCIL=1
      "TTR_FAST_MIP=${CARLA_FAST_MIP}"
      "TTR_RESIDENT_FBO=${CARLA_RESIDENT_FBO}"
      "TTR_VS_THREADS=${CARLA_VS_THREADS}"
      "LP_NUM_THREADS=${CARLA_LP_THREADS}"
      "VK_ICD_FILENAMES=${MESA_ICD}"
      "$CARLA_DIR/CarlaUnreal.sh"
      -RenderOffScreen -vulkan -nosound -AllowCPUDevices
      "-quality-level=${QUALITY_LEVEL}" -ansimalloc -ResX=64 -ResY=64 -windowed
      "-carla-rpc-port=${CARLA_PORT}"
    )
    CARLA_AE_CMD=(
      "${CARLA_AE_PIN[@]}"
      env
      "HOME=${CARLA_AE_CFG}"
      "TT_METAL_HOME=${TT_METAL_HOME}"
      "TT_METAL_RUNTIME_ROOT=${TT_METAL_HOME}"
      "TT_MESH_GRAPH_DESC_PATH=${P150_MGD}"
      "TTRASTER_LIB=${TTRASTER_LIB}"
      TT_VISIBLE_DEVICES=3
      TTR_DISPATCH_CORE=worker
      TTR_VK_DEVICE_TYPE=discrete
      TTR_LP=tensix
      TTR_LP_CHIPS=1
      TTR_ALLOW_ZPREPASS=0
      TTR_IGNORE_WRITEONLY_STENCIL=1
      "TTR_FAST_MIP=${CARLA_FAST_MIP}"
      "TTR_RESIDENT_FBO=${CARLA_RESIDENT_FBO}"
      "TTR_VS_THREADS=${CARLA_VS_THREADS}"
      "LP_NUM_THREADS=${CARLA_LP_THREADS}"
      "VK_ICD_FILENAMES=${MESA_ICD}"
      "$CARLA_DIR/CarlaUnreal.sh"
      -RenderOffScreen -vulkan -nosound -AllowCPUDevices
      "-quality-level=${QUALITY_LEVEL}" -ansimalloc -ResX=64 -ResY=64 -windowed
      "-carla-rpc-port=${CARLA_AE_PORT}"
    )
    if { [ "$X11" = 0 ] || [ -z "${DISPLAY:-}" ]; } && command -v xvfb-run >/dev/null 2>&1; then
      setsid xvfb-run -a -s "-screen 0 640x480x24" "${CARLA_VP_CMD[@]}" >"$RUN_DIR/carla_server.log" 2>&1 &
      CARLA_PID=$!
      setsid xvfb-run -a -s "-screen 0 640x480x24" "${CARLA_AE_CMD[@]}" >"$RUN_DIR/carla_ae_server.log" 2>&1 &
      CARLA_AE_PID=$!
    else
      setsid "${CARLA_VP_CMD[@]}" >"$RUN_DIR/carla_server.log" 2>&1 &
      CARLA_PID=$!
      setsid "${CARLA_AE_CMD[@]}" >"$RUN_DIR/carla_ae_server.log" 2>&1 &
      CARLA_AE_PID=$!
    fi
    log "Dual-CARLA started (Chip2 pid=$CARLA_PID port=$CARLA_PORT, Chip3 pid=$CARLA_AE_PID port=$CARLA_AE_PORT); waiting for RPC ports..."
    wait_carla_port "$CARLA_PID" "$CARLA_PORT" "$RUN_DIR/carla_server.log" "CARLA #1 (Chip 2)"
    wait_carla_port "$CARLA_AE_PID" "$CARLA_AE_PORT" "$RUN_DIR/carla_ae_server.log" "CARLA #2 (Chip 3)"
    sleep 3
    log "Both Dual-CARLA RPC ports (${CARLA_PORT} on Chip 2, ${CARLA_AE_PORT} on Chip 3) are ready"
  else
    CARLA_VP_CFG="$RUN_DIR/carla_vp_cfg"
    if [ "${CARLA_KEEP_ENGINE_INI:-0}" != "1" ]; then
      write_carla_engine_ini "$CARLA_VP_CFG"
    fi
    log "launching CARLA 1.0 on Blackhole Chip 2 & Chip 3 (tt-raster + Mesa 26.3.0, port=$CARLA_PORT)"
    CARLA_CMD=(
      env
      "HOME=${CARLA_VP_CFG}"
      "TT_METAL_HOME=${TT_METAL_HOME}"
      "TT_METAL_RUNTIME_ROOT=${TT_METAL_HOME}"
      "TTRASTER_LIB=${TTRASTER_LIB}"
      TT_VISIBLE_DEVICES=2,3
      TTR_DISPATCH_CORE=worker
      TTR_VK_DEVICE_TYPE=discrete
      TTR_LP=tensix
      TTR_LP_CHIPS=2
      TTR_ALLOW_ZPREPASS=0
      TTR_IGNORE_WRITEONLY_STENCIL=1
      "TTR_FAST_MIP=${CARLA_FAST_MIP}"
      "TTR_RESIDENT_FBO=${CARLA_RESIDENT_FBO}"
      "TTR_VS_THREADS=${CARLA_VS_THREADS}"
      "LP_NUM_THREADS=${CARLA_LP_THREADS}"
      "VK_ICD_FILENAMES=${MESA_ICD}"
      "$CARLA_DIR/CarlaUnreal.sh"
      -RenderOffScreen -vulkan -nosound -AllowCPUDevices
      "-quality-level=${QUALITY_LEVEL}" -ansimalloc -ResX=64 -ResY=64 -windowed
      "-carla-rpc-port=${CARLA_PORT}"
    )
    if { [ "$X11" = 0 ] || [ -z "${DISPLAY:-}" ]; } && command -v xvfb-run >/dev/null 2>&1; then
      setsid xvfb-run -a -s "-screen 0 640x480x24" "${CARLA_CMD[@]}" >"$RUN_DIR/carla_server.log" 2>&1 &
    else
      setsid "${CARLA_CMD[@]}" >"$RUN_DIR/carla_server.log" 2>&1 &
    fi
    CARLA_PID=$!
    log "CARLA 1.0 started (pid=$CARLA_PID); waiting for RPC port 127.0.0.1:${CARLA_PORT}..."
    wait_carla_port "$CARLA_PID" "$CARLA_PORT" "$RUN_DIR/carla_server.log" "CARLA 1.0"
    sleep 4
    log "CARLA 1.0 RPC port ${CARLA_PORT} is ready"
  fi
else
  log "using external CARLA 1.0 server at ${CARLA_HOST}:${CARLA_PORT} (--carla-external)"
fi

# Prevent GNOME / systemd screen blanking during booth runs
if [ "$X11" = 1 ] && [ "$WATCHDOG" = 1 ]; then
  if command -v systemd-inhibit >/dev/null 2>&1; then
    systemd-inhibit --what=idle:sleep:handle-lid-switch --who="QuietBox2 CES Phase 2" \
      --why="CARLA 1.0 Closed-Loop exhibition demo" sleep infinity >/dev/null 2>&1 &
    INHIBIT_PID=$!
  fi
  if command -v gdbus >/dev/null 2>&1; then
    _ic="$(gdbus call --session --dest org.gnome.SessionManager \
      --object-path /org/gnome/SessionManager \
      --method org.gnome.SessionManager.Inhibit \
      "QuietBox2 CES Phase 2" 0 "CARLA 1.0 Closed-Loop exhibition demo" 12 2>/dev/null || true)"
    GNOME_INHIBIT_COOKIE="$(sed -n 's/.*uint32 \([0-9]\+\).*/\1/p' <<<"$_ic")"
  fi
fi

# Start Autoware ROS 2 Humble container (`ttaw-ces-viz`) with host.docker.internal gateway
if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = true ]; then
  log "stopping existing container $NAME"; docker stop -t 20 "$NAME" >/dev/null
fi
docker rm "$NAME" >/dev/null 2>&1 || true

RUN_ARGS=(
  docker run -d --name "$NAME" --init --network "$DOCKER_NET" --user 0:0
  --add-host=host.docker.internal:host-gateway
  --shm-size 8g --ulimit nofile=1048576:1048576 --stop-timeout 30
  --cap-add NET_ADMIN --sysctl net.ipv4.ipfrag_time=3 --sysctl net.ipv4.ipfrag_high_thresh=134217728
  --entrypoint /bin/bash
  -e HOME=/root -e ROS_LOG_DIR=/ces_out/ros_log
  -e CYCLONEDDS_URI=file:///ces_cfg/cyclonedds_ces.xml
  -v "$SCRIPT_DIR:/ces_scripts:ro"
  -v "$CES_ROOT/config:/ces_cfg:ro"
  -v "$RUN_DIR:/ces_out"
)
if [ "$DUAL_CARLA" = 1 ] && [ "$(nproc)" -ge 16 ]; then
  RUN_ARGS+=(--cpuset-cpus=2,5-7,10,13-15)
fi
if [ -d "$CARLA_MAPS_DIR" ]; then
  RUN_ARGS+=(-v "$CARLA_MAPS_DIR:/ces_carla_maps:ro")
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
    log "installing ${NEED_PKGS[*]} inside $NAME"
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

RVIZ_LP_THREADS=1
[ "$X11" = 1 ] && RVIZ_LP_THREADS="${CFG_LLVMPIPE_THREADS}"
GL_ENV="LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=${RVIZ_LP_THREADS}"
if [ "$USE_DRI" = 1 ] && [ "$X11" = 1 ]; then
  if [ "$GL_MODE" = "dri" ] || cx 'test -e /dev/dri/renderD128 && ls /usr/lib/x86_64-linux-gnu/dri/radeonsi_dri.so >/dev/null 2>&1'; then
    GL_ENV="LIBGL_ALWAYS_SOFTWARE=0"
    log "AMD Radeon iGPU DRI OpenGL enabled inside container"
  fi
elif [ "$USE_DRI" = 1 ] && [ "$GL_MODE" = "dri" ]; then
  GL_ENV="LIBGL_ALWAYS_SOFTWARE=0"
fi

# Decimate Lexus ego mesh for smooth 30 fps RViz2 rendering
EGO_ARGS=""
if cx 'set -e; d=$(ros2 pkg prefix autoware_sample_vehicle_description)/share/autoware_sample_vehicle_description/mesh;
       python3 -B /ces_scripts/ces_rviz_lib.py --make-ego-mesh /ces_out/ego_mesh --mesh-src "$d/lexus.dae"' >"$RUN_DIR/ego_mesh.log" 2>&1; then
  EGO_ARGS="--ego-mesh file:///ces_out/ego_mesh/lexus.dae"
fi

# Launch Single Native Autoware RViz2 Window (`ces_unified.rviz`)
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
log "launching Single Native Autoware RViz2 window (${W}x${H}) on $DISP"
cxd "export DISPLAY=$DISP $GL_ENV; exec nice -n 5 rviz2 -d /ces_out/ces_unified.rviz -s '' -stylesheet /ces_out/rviz_ces_dark.qss >/ces_out/rviz_unified.log 2>&1"
sleep 4

# Start Phase 1's unmodified inference + comparison nodes (`visionpilot`, `autoe2e`, `compare`)
NODE_ARGS=(
  --vp-url "$VP_URL"
  --ae-url "$AE_URL"
  --vp-chip "$VP_CHIP"
  --ae-chip "$AE_CHIP"
  --unified
  --log-dir /ces_out
)
log "starting VisionPilot (Chip $VP_CHIP), AutoE2E (Chip $AE_CHIP), and Compare ROS 2 nodes"
cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role visionpilot ${NODE_ARGS[*]} >/ces_out/node_vp.log 2>&1"
cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role autoe2e ${NODE_ARGS[*]} >/ces_out/node_ae.log 2>&1"
cxd "exec nice -n 5 python3 -B /ces_scripts/ces_replay_node.py --role compare ${NODE_ARGS[*]} >/ces_out/node_cmp.log 2>&1"
sleep 1

# Start Phase 2 CARLA 1.0 Closed-Loop Player with mounted carla-1.0 cp310 wheel on PYTHONPATH
PLAYER_ARGS=(
  --carla-host "$CARLA_HOST"
  --carla-port "$CARLA_PORT"
  --map "$MAP_NAME"
  --delta "$DELTA"
  --driver "$DRIVER"
  --toggle-sec "$TOGGLE_SEC"
  --target-speed "$TARGET_SPEED"
  --traffic "$TRAFFIC"
  --log-dir /ces_out
)
if [ "$DUAL_CARLA" = 1 ] || [ "$AE_PORT_SET" = 1 ]; then
  PLAYER_ARGS+=(--ae-carla-port "$CARLA_AE_PORT" --ae-tm-port "$CARLA_AE_TM_PORT")
fi
[ "$NO_RELOAD" = 1 ] && PLAYER_ARGS+=(--no-reload)
[ "$POSTPROCESS" = 1 ] && PLAYER_ARGS+=(--postprocess)
[ "$UNLOAD_CLUTTER" = 1 ] && PLAYER_ARGS+=(--unload-clutter)
[ "$UNLOAD_FOLIAGE" = 1 ] && PLAYER_ARGS+=(--unload-foliage)
PLAYER_ARGS+=(
  --cam-preset "$CAM_PRESET"
  --vp-infer-width "$VP_INFER_WIDTH"
  --ae-infer-width "$AE_INFER_WIDTH"
  --ram-dir /dev/shm/ces_carla_ram
)
[ -n "$EGO_ARGS" ] && PLAYER_ARGS+=($EGO_ARGS)
if [ -f "$XODR_HOST_PATH" ]; then
  PLAYER_ARGS+=(--xodr "/ces_carla_maps/${MAP_NAME}.xodr")
fi

log "starting carla_closed_loop_player.py (driver=$DRIVER, dual_carla=$DUAL_CARLA, map=$MAP_NAME, traffic=$TRAFFIC)"
cxd "export PYTHONPATH=/ces_out/carla_py:\${PYTHONPATH:-}; exec python3 -B /ces_scripts/carla_closed_loop_player.py ${PLAYER_ARGS[*]} >/ces_out/node_carla_player.log 2>&1"

# Start offscreen ffmpeg recording once both Blackhole models produce their first live frame
if [ "$RECORD" = 1 ]; then
  for _ in $(seq 1 180); do
    if [ -s "$RUN_DIR/vp_frames.jsonl" ] && [ -s "$RUN_DIR/ae_frames.jsonl" ]; then break; fi
    sleep 0.5
  done
  log "recording single-window ${W}x${H} @ ${FPS} fps -> $RUN_DIR/ces_phase2.mp4"
  cxd "exec nice -n 12 ffmpeg -loglevel warning -y -f x11grab -draw_mouse 0 -framerate $FPS -video_size ${W}x${H} -i ${DISP}.0+0,0 \
       -c:v libx264 -preset ultrafast -threads 1 -crf 22 -pix_fmt yuv420p -r $FPS -movflags +faststart /ces_out/ces_phase2.mp4 >/ces_out/ffmpeg.log 2>&1"
  FFMPEG_ON=1
fi

# Monitor execution loop
START_S="$(date +%s)"
while :; do
  NOW_S="$(date +%s)"
  if [ "$CARLA_EXT" = 0 ] && [ -n "${CARLA_PID:-}" ] && ! kill -0 "$CARLA_PID" >/dev/null 2>&1; then
    log "CARLA 1.0 server (Chip 2) exited unexpectedly (see $RUN_DIR/carla_server.log)"
    break
  fi
  if [ "$CARLA_EXT" = 0 ] && [ -n "${CARLA_AE_PID:-}" ] && ! kill -0 "$CARLA_AE_PID" >/dev/null 2>&1; then
    log "CARLA 1.0 server #2 (Chip 3) exited unexpectedly (see $RUN_DIR/carla_ae_server.log)"
    break
  fi
  if ! cx 'pgrep -f "carla_closed_loop_player.py" >/dev/null'; then
    if [ "$WATCHDOG" = 1 ]; then
      log "WATCHDOG: carla_closed_loop_player exited; restarting"
      cxd "export PYTHONPATH=/ces_out/carla_py:\${PYTHONPATH:-}; exec python3 -B /ces_scripts/carla_closed_loop_player.py ${PLAYER_ARGS[*]} >>/ces_out/node_carla_player.log 2>&1"
    else
      break
    fi
  fi
  if [ "$WATCHDOG" = 1 ]; then
    if ! cx 'pgrep -x rviz2 >/dev/null'; then
      log "WATCHDOG: rviz2 exited; restarting unified window"
      cxd "export DISPLAY=$DISP $GL_ENV; exec nice -n 5 rviz2 -d /ces_out/ces_unified.rviz -s '' -stylesheet /ces_out/rviz_ces_dark.qss >>/ces_out/rviz_unified.log 2>&1"
    fi
    for _r in visionpilot autoe2e compare; do
      if ! cx "pgrep -f 'ces_replay_node.py --role ${_r}' >/dev/null"; then
        log "WATCHDOG: node '${_r}' exited; restarting"
        cxd "exec python3 -B /ces_scripts/ces_replay_node.py --role ${_r} ${NODE_ARGS[*]} >>/ces_out/node_${_r}.log 2>&1"
      fi
    done
  fi
  if [ "$MAX_DUR" -gt 0 ] && [ $((NOW_S - START_S)) -ge "$MAX_DUR" ]; then
    log "reached --max-duration ${MAX_DUR}s; stopping gracefully"
    break
  fi
  sleep 5
done

if [ "$FFMPEG_ON" = 1 ]; then
  cx 'pkill -INT -x ffmpeg; for i in $(seq 1 60); do pgrep -x ffmpeg >/dev/null || break; sleep 0.25; done' || true
  FFMPEG_ON=0
  log "recorded MP4: $RUN_DIR/ces_phase2.mp4"
fi
log "CES Phase 2 session finished cleanly: $RUN_DIR"
