#!/usr/bin/env bash
# run.sh - the single launcher for the Autoware container (tt-autoware, track A).
#
# Every stage that needs Autoware (colcon build, simulators, probes) starts it through this script.
# Later stages call it and must not edit it; ask for a change instead.
#
# USAGE
#   run.sh [options] [-- cmd args...]
#
#   --name NAME     container name, must start with "ttaw-" (e.g. ttaw-aw-sim). Default: ttaw-aw-<pid>
#   --gpu           pass the NVIDIA GPU through CDI (default)
#   --no-gpu        no GPU device at all (stronger than CUDA_VISIBLE_DEVICES="")
#   --x11           forward the X11 socket + DISPLAY (RViz and other GUI clients)
#   --net NET       docker network (default: ttaw, created if missing). "host" is allowed, see NOTES.
#   --ws DIR        host overlay workspace, mounted at /ws and used as the working dir
#                   (default: $TTAW_HOME/aw_ws). /ws/install/setup.bash is sourced when present.
#   --rm            foreground; the container is removed on exit (default)
#   --detach        run in the background and keep the container after it exits (docker logs works);
#                   without a command the container idles (sleep infinity) so you can --exec into it.
#                   A stale stopped container of the same name is removed automatically.
#   --exec          run cmd inside the already-running container --name NAME instead of starting one
#   --image IMG     override the image (or set TTAW_AW_IMAGE)
#   -e, --env K=V   extra environment variable (repeatable, wins over the defaults below)
#   -v, --volume S:D[:opts]   extra bind mount (repeatable)
#   --dry-run       print the docker command instead of running it
#   -h, --help      this text
#   --              everything after is the command (default: an interactive bash)
#
# EXAMPLES
#   scripts/autoware/run.sh -- nvidia-smi
#   scripts/autoware/run.sh -- ros2 pkg list
#   scripts/autoware/run.sh --x11 -- rviz2
#   scripts/autoware/run.sh --detach --name ttaw-aw-sim -- ros2 launch autoware_launch planning_simulator.launch.xml ...
#   scripts/autoware/run.sh --name ttaw-aw-sim --exec -- ros2 topic list
#   docker logs ttaw-aw-sim ; docker stop ttaw-aw-sim
#
# WHAT THE CONTAINER LOOKS LIKE
#   image        ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0 (ROS 2 humble, CUDA 12.8,
#                TensorRT 10.8, prebuilt Autoware universe 0.53 / core 1.10 under /opt/autoware)
#   user         root inside = the host user in rootless Docker, so files created in bind mounts belong to the
#                host user. The image's docker-entrypoint.sh (usermod, gosu) is bypassed on purpose: this
#                script sets the entrypoint to bash and sources ROS itself.
#   environment  /opt/ros/humble/setup.bash, /opt/autoware/setup.bash, /ws/install/setup.bash (if present)
#   HOME         /root;  $AUTOWARE_DATA is mounted at /root/autoware_data, so Autoware's default
#                data_path ($(env HOME)/autoware_data/ml_models) resolves; TensorRT engines are written next
#                to the ONNX files there, so they persist on the host.
#   mounts       $AUTOWARE_DATA -> /root/autoware_data, --ws -> /ws, $TTAW_HOME/ccache -> /ccache (CCACHE_DIR),
#                $TTAW_DATA -> /ttaw_data, X11 socket (with --x11)
#   ROS logs     ROS_LOG_DIR=/ws/ros_log, i.e. on the host inside --ws
#   CUDA builds  CUDAARCHS=120 (TTAW_AW_CUDA_ARCH to change): CMake's default CUDA arch in this image is 52 and the
#                image's CMAKE_CUDA_ARCHITECTURES env var (...;110) is NOT read by CMake and nvcc 12.8 rejects sm_110.
#                An explicit -DCMAKE_CUDA_ARCHITECTURES=... still wins over CUDAARCHS.
#   limits       --init, --shm-size 8g (TTAW_AW_SHM), nofile=1048576, --stop-timeout 30, no --privileged,
#                only one extra capability (NET_ADMIN, see NOTES)
#
# NOTES (measured on this host, rootless Docker 28.5.2)
#   * DDS: the image pins CycloneDDS to the "lo" interface and needs multicast on it. NET_ADMIN lets the
#     wrapper run "ip link set lo multicast on" inside the container's own netns (no sudo needed), and
#     "--sysctl net.ipv4.ipfrag_*" applies the documented fragment tuning to that netns as well.
#   * net.core.rmem_max cannot be set from a container (host-global). With the Ubuntu default (212992) the
#     image's CycloneDDS config (min 10MB receive buffer) makes EVERY ROS 2 node fail with
#     "failed to create domain". So when the host rmem_max is below 5242880 this script points
#     CYCLONEDDS_URI at cyclonedds_ttaw.xml (same config, small minimum buffer). After the host admin runs
#       sudo sysctl -w net.core.rmem_max=2147483647
#     the stock config is used again automatically. The small buffer is not just a workaround: it is the cause of the logging
#     simulator's lost top-lidar clouds (760 KB messages, see run_logging_sim.sh NOTES), so raise rmem_max for perception work.
#     Override with TTAW_AW_DDS=stock|relaxed|auto;
#     TTAW_AW_QUIET=1 silences the note run.sh prints when it picks the relaxed config.
#   * DDS stays inside one container (lo only). To run several processes, use --detach + --exec.
#     --net host is accepted but then neither NET_ADMIN nor --sysctl is applied and the host's lo has no
#     multicast, so the stock DDS config does not work there; prefer the ttaw bridge.
#   * rtprio and memlock ulimits above the daemon's hard limits are refused by this Docker, so they are not set.
#   * GPU compute and graphics come from the host CDI spec (nvidia.com/gpu=all); NVIDIA_DRIVER_CAPABILITIES=all
#     is set as well but CDI ignores it. --x11 without --gpu falls back to software (llvmpipe) GL.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

IMAGE="${TTAW_AW_IMAGE:-ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0}"
NAME="ttaw-aw-$$"
GPU=1
X11=0
NET="ttaw"
WS="$TTAW_HOME/aw_ws"
MODE="rm"        # rm | detach | exec
DRY=0
EXTRA_ENV=()
EXTRA_VOL=()
CMD=()

die() { echo "run.sh: $*" >&2; exit 1; }
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --name)    [ $# -ge 2 ] || die "--name needs a value"; NAME="$2"; shift 2 ;;
    --gpu)     GPU=1; shift ;;
    --no-gpu)  GPU=0; shift ;;
    --x11)     X11=1; shift ;;
    --net)     [ $# -ge 2 ] || die "--net needs a value"; NET="$2"; shift 2 ;;
    --ws)      [ $# -ge 2 ] || die "--ws needs a value"; WS="$2"; shift 2 ;;
    --rm)      MODE="rm"; shift ;;
    --detach)  MODE="detach"; shift ;;
    --exec)    MODE="exec"; shift ;;
    --image)   [ $# -ge 2 ] || die "--image needs a value"; IMAGE="$2"; shift 2 ;;
    -e|--env)  [ $# -ge 2 ] || die "$1 needs K=V"; EXTRA_ENV+=("$2"); shift 2 ;;
    -v|--volume) [ $# -ge 2 ] || die "$1 needs SRC:DST"; EXTRA_VOL+=("$2"); shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --)        shift; CMD=("$@"); break ;;
    *)         die "unknown option '$1' (commands go after --; see --help)" ;;
  esac
done

[[ "$NAME" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "container name '$NAME' must match ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$"

# Real Docker only: the podman shim on the default PATH has no CDI and is not supported.
command -v docker >/dev/null 2>&1 || die "docker not found; source scripts/env.sh (needs \$TTAW_HOME/env.local.sh)"
# (capture first: "docker --version | grep -q" under pipefail loses to SIGPIPE when the shim writes twice)
docker_ver="$(docker --version 2>&1 || true)"
case "$docker_ver" in
  *[Pp]odman*) die "'docker' is the podman shim; set the real Docker in \$TTAW_HOME/env.local.sh (PATH + DOCKER_HOST)" ;;
esac

# The wrapper runs inside the container as the entrypoint: tune lo, source the ROS workspaces, exec the command.
read -r -d '' WRAPPER <<'EOS' || true
if [ "${TTAW_NET_TUNE:-0}" = 1 ]; then
  ip link set lo multicast on >/dev/null 2>&1 || echo "[run.sh] WARN: cannot enable multicast on lo; DDS discovery may fail" >&2
fi
for f in "/opt/ros/${ROS_DISTRO:-humble}/setup.bash" /opt/autoware/setup.bash /ws/install/setup.bash; do
  if [ -f "$f" ]; then . "$f" || echo "[run.sh] WARN: failed to source $f" >&2; fi
done
exec "$@"
EOS

# Default command.
if [ ${#CMD[@]} -eq 0 ]; then
  if [ "$MODE" = detach ]; then CMD=(sleep infinity); else CMD=(bash); fi
fi

# TTY / stdin flags.
IO=()
if [ "$MODE" != detach ]; then
  if [ -t 0 ] && [ -t 1 ]; then IO=(-it); elif [ -p /dev/stdin ] || [ -f /dev/stdin ]; then IO=(-i); fi
fi

# ---- exec into a running container ------------------------------------------------------------------------------
if [ "$MODE" = exec ]; then
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = true ] \
    || die "container '$NAME' is not running (start it with --detach --name $NAME)"
  EXEC_ARGS=("${IO[@]}" --workdir /ws)
  for e in "${EXTRA_ENV[@]}"; do EXEC_ARGS+=(-e "$e"); done
  if [ "$DRY" = 1 ]; then printf '%q ' docker exec "${EXEC_ARGS[@]}" "$NAME" /bin/bash -c "$WRAPPER" ttaw-aw "${CMD[@]}"; echo; exit 0; fi
  exec docker exec "${EXEC_ARGS[@]}" "$NAME" /bin/bash -c "$WRAPPER" ttaw-aw "${CMD[@]}"
fi

# ---- start a new container --------------------------------------------------------------------------------------
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image '$IMAGE' not present; run: docker pull $IMAGE"

if [ "$GPU" = 1 ]; then
  docker_info="$(docker info 2>/dev/null || true)"   # captured, not piped into grep -q (SIGPIPE under pipefail)
  case "$docker_info" in
    *nvidia.com/gpu*) ;;
    *) die "no CDI device nvidia.com/gpu in 'docker info'; use --no-gpu or regenerate the CDI spec (nvidia-ctk cdi generate)" ;;
  esac
fi

# Network: create the ttaw* user-defined bridge on demand; other names must already exist.
case "$NET" in
  host|none|bridge) ;;
  *) if ! docker network inspect "$NET" >/dev/null 2>&1; then
       [[ "$NET" == ttaw* ]] || die "network '$NET' does not exist (only ttaw* networks are created automatically)"
       # tolerate a concurrent run.sh creating it first
       [ "$DRY" = 1 ] || docker network create "$NET" >/dev/null 2>&1 || docker network inspect "$NET" >/dev/null 2>&1 \
         || die "cannot create docker network '$NET'"
     fi ;;
esac

# Name collision: a stale (stopped) ttaw- container is replaced, a running one is an error.
if state="$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)"; then
  if [ "$state" = true ]; then die "container '$NAME' is already running (use --exec, or: docker stop $NAME)"; fi
  [ "$DRY" = 1 ] || docker rm "$NAME" >/dev/null
fi

mkdir -p "$WS" "$AUTOWARE_DATA" "$TTAW_DATA" "$TTAW_HOME/ccache"
WS="$(cd "$WS" && pwd -P)"
AUTOWARE_DATA="$(cd "$AUTOWARE_DATA" && pwd -P)"

ARGS=(--name "$NAME" --init --network "$NET" --user 0:0 --workdir /ws
      --shm-size "${TTAW_AW_SHM:-8g}" --ulimit nofile=1048576:1048576 --stop-timeout 30
      --entrypoint /bin/bash
      -e HOME=/root -e CCACHE_DIR=/ccache -e ROS_LOG_DIR=/ws/ros_log -e CUDAARCHS="${TTAW_AW_CUDA_ARCH:-120}"
      -v "$WS:/ws" -v "$AUTOWARE_DATA:/root/autoware_data" -v "$TTAW_HOME/ccache:/ccache" -v "$TTAW_DATA:/ttaw_data")
if [ "$MODE" = detach ]; then ARGS+=(--detach); else ARGS+=(--rm); fi

if [ "$GPU" = 1 ]; then ARGS+=(--device nvidia.com/gpu=all -e NVIDIA_DRIVER_CAPABILITIES=all); fi

# DDS: loopback multicast + fragment tuning inside the container netns (not possible with --net host).
if [ "$NET" != host ]; then
  ARGS+=(--cap-add NET_ADMIN --sysctl net.ipv4.ipfrag_time=3 --sysctl net.ipv4.ipfrag_high_thresh=134217728 -e TTAW_NET_TUNE=1)
fi
RMEM="$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo 0)"
case "${TTAW_AW_DDS:-auto}" in
  stock)   ;;
  relaxed) ARGS+=(-v "$SCRIPT_DIR/cyclonedds_ttaw.xml:/etc/ttaw/cyclonedds.xml:ro" -e CYCLONEDDS_URI=file:///etc/ttaw/cyclonedds.xml) ;;
  auto)    if [ "$RMEM" -lt 5242880 ]; then
             [ "$DRY" = 1 ] || [ "${TTAW_AW_QUIET:-0}" = 1 ] || echo "[run.sh] host net.core.rmem_max=$RMEM < 5242880: using relaxed CycloneDDS config (cyclonedds_ttaw.xml). The small receive buffer makes the 128-channel top lidar of the logging-simulator sample bag lose clouds; raise it: sudo sysctl -w net.core.rmem_max=2147483647 (see --help NOTES)" >&2
             ARGS+=(-v "$SCRIPT_DIR/cyclonedds_ttaw.xml:/etc/ttaw/cyclonedds.xml:ro" -e CYCLONEDDS_URI=file:///etc/ttaw/cyclonedds.xml)
           fi ;;
  *)       die "TTAW_AW_DDS must be stock, relaxed or auto" ;;
esac

if [ "$X11" = 1 ]; then
  [ -n "${DISPLAY:-}" ] || die "--x11 needs DISPLAY"
  [ -d /tmp/.X11-unix ] || die "--x11 needs /tmp/.X11-unix"
  ARGS+=(-e DISPLAY="$DISPLAY" -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix)
  if [ -n "${XAUTHORITY:-}" ] && [ -f "$XAUTHORITY" ]; then ARGS+=(-v "$XAUTHORITY:$XAUTHORITY:ro" -e XAUTHORITY="$XAUTHORITY"); fi
fi

# User supplied -e/-v come last so they override the defaults above.
for e in "${EXTRA_ENV[@]}"; do ARGS+=(-e "$e"); done
for v in "${EXTRA_VOL[@]}"; do ARGS+=(-v "$v"); done

if [ "$DRY" = 1 ]; then printf '%q ' docker run "${IO[@]}" "${ARGS[@]}" "$IMAGE" -c "$WRAPPER" ttaw-aw "${CMD[@]}"; echo; exit 0; fi
exec docker run "${IO[@]}" "${ARGS[@]}" "$IMAGE" -c "$WRAPPER" ttaw-aw "${CMD[@]}"
