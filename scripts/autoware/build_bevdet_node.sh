#!/usr/bin/env bash
# build_bevdet_node.sh - build (and test) ONLY autoware_tensorrt_bevdet in the staging workspace aw_ws_tt, in a --no-gpu container (Phase 3c; copy of build_yolox_node.sh
# with the package name changed). Do not use it on a machine where the owner's RViz session is rebuilding: it installs ONLY install/autoware_tensorrt_bevdet.
#
# Why not `overlay_sync.sh build`: that command rebuilds the planner and autoware_tt_client as well (all three are pinned) and a plain build
# after a `--tests` build flips them from BUILD_TESTING=ON back to OFF, which re-installs both packages. The owner's RViz session runs the
# planner and the client from aw_ws_tt/install, so Phase 3 touches nothing but install/autoware_tensorrt_bevdet (docs/phase3/centerpoint-backend.md section 3, docs/phase3/bevdet-backend.md).
# The cmake arguments are the ones build_overlay.sh uses (Release, CUDA arch from CUDAARCHS, compile commands), BUILD_TESTING per --tests.
#
# USAGE
#   source scripts/env.sh
#   scripts/autoware/build_bevdet_node.sh [--tests] [--jobs N] [--name NAME] [--ws DIR]
#     --tests     configure with -DBUILD_TESTING=ON, build, then `colcon test` for this package only (a later build WITHOUT --tests flips it back)
#     --jobs N    make jobs (default 4); the whole job runs under nice -n 10
#     --name N    container name (default ttaw-p3c-build; must start with ttaw-)
#     --ws DIR    staging workspace (default $TTAW_HOME/aw_ws_tt; the baseline aw_ws is refused)
# Exit codes: the colcon build exit code, then 5 when tests ran and some failed. Output: stdout; the colcon logs stay in <ws>/log.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

TESTS=0; JOBS=4; NAME=ttaw-p3c-build; WS="$TTAW_HOME/aw_ws_tt"
die() { echo "build_bevdet_node.sh: $*" >&2; exit 1; }
while [ $# -gt 0 ]; do
  case "$1" in
    --tests) TESTS=1; shift ;;
    --jobs)  [ $# -ge 2 ] || die "--jobs needs a value"; JOBS="$2"; shift 2 ;;
    --name)  [ $# -ge 2 ] || die "--name needs a value"; NAME="$2"; shift 2 ;;
    --ws)    [ $# -ge 2 ] || die "--ws needs a value"; WS="$2"; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1'" ;;
  esac
done
[[ "$JOBS" =~ ^[0-9]+$ ]] || die "--jobs must be a number"
WS="$(realpath -m -- "$WS")"
[ "$WS" != "$(realpath -m -- "$TTAW_HOME/aw_ws")" ] || die "refusing the TensorRT baseline workspace $TTAW_HOME/aw_ws"
[ -d "$WS/install/autoware_tt_client" ] || die "$WS/install/autoware_tt_client is missing: run overlay_sync.sh apply and build in the staging workspace first"
[ -d "$WS/src/universe/autoware_universe/perception/autoware_tensorrt_bevdet" ] || die "the BEVDet package is not in $WS/src"

TESTING=OFF; [ "$TESTS" = 0 ] || TESTING=ON
INNER='
set -uo pipefail
cd /ws
export MAKEFLAGS="-j'"$JOBS"'" CUDAARCHS="${CUDAARCHS:-120}" CUDA_VISIBLE_DEVICES=
echo "[build_bevdet_node] gpu devices in the container: $(ls /dev/nvidia* 2>/dev/null | wc -l)"
nice -n 10 colcon build --base-paths src --packages-select autoware_tensorrt_bevdet --parallel-workers 1 \
  --event-handlers console_cohesion+ summary+ desktop_notification- \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING='"$TESTING"' "-DCMAKE_CUDA_ARCHITECTURES=$CUDAARCHS" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
RC=$?
echo "[build_bevdet_node] colcon build rc=$RC"
[ "$RC" = 0 ] || exit "$RC"
if [ "'"$TESTS"'" = 1 ]; then
  set +u; . /ws/install/setup.bash; set -u
  nice -n 10 colcon test --base-paths src --packages-select autoware_tensorrt_bevdet --parallel-workers 1 \
    --event-handlers console_cohesion+ summary+ desktop_notification-
  TRC=$?
  colcon test-result --test-result-base build/autoware_tensorrt_bevdet --all
  RES=$?
  echo "[build_bevdet_node] colcon test rc=$TRC, test-result rc=$RES"
  [ "$TRC" = 0 ] && [ "$RES" = 0 ] || exit 5
fi
'
echo "[build_bevdet_node] $(date -u +%FT%TZ) ws=$WS tests=$TESTS jobs=$JOBS container=$NAME"
exec "$SCRIPT_DIR/run.sh" --name "$NAME" --no-gpu --ws "$WS" --rm -e CUDA_VISIBLE_DEVICES= -- bash -c "$INNER"
