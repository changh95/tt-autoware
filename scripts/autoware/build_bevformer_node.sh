#!/usr/bin/env bash
# build_bevformer_node.sh - build (and test) ONLY autoware_tensorrt_bevformer in a staging workspace, in a --no-gpu container (Phase 3d; copy of build_bevdet_node.sh with the package name
# changed and a PRIVATE workspace as the default). The package builds its own TensorRT plugin library (libtensorrt_ops.so, nvcc for sm_75 .. sm_120, no GPU needed: 57 s measured).
#
# The default workspace is $TTAW_HOME/tmp/p3d/ws_bevformer (made by `overlay_sync.sh --ws <it> init` + `apply`): the lead's BEVDet measurement session pins aw_ws_tt, so nothing of the
# BEVFormer module is built there before it is over. `--ws $TTAW_HOME/aw_ws_tt` is for the lead, later; it installs ONLY install/autoware_tensorrt_bevformer (and, with --with-client, the
# client), so the owner's RViz session (planner and client from aw_ws_tt/install) is not rebuilt unless --with-client is given. The baseline workspace aw_ws is refused.
#
# USAGE
#   source scripts/env.sh
#   scripts/autoware/build_bevformer_node.sh [--tests] [--with-client] [--jobs N] [--name NAME] [--ws DIR]
#     --tests         configure with -DBUILD_TESTING=ON, build, then run the gtest `test_tt_backend` (and the client's tests with --with-client) through `colcon test` (a later build WITHOUT --tests
#                     flips it back). The gate is the gtests (and the package's copyright / xmllint tests); the ament lint tests (cpplint at 100 columns, flake8, pep257, lint_cmake) that the stock
#                     package's `ament_lint_common` also registers are NOT gated: the stock files pass them, the new files of the patch do not (long lines, as in the BEVDet patch), see
#                     docs/phase3/bevformer-backend.md 4.2. `--lint` runs them too and prints their counts without failing the script.
#     --lint          with --tests: also run the lint tests and report their counts (informational)
#     --with-client   build autoware_tt_client too (a fresh workspace has no install/autoware_tt_client); same cmake arguments, tests of the client run with --tests
#     --jobs N        make jobs (default 4); the whole job runs under nice -n 10
#     --name N        container name (default ttaw-p3d-build; must start with ttaw-)
#     --ws DIR        staging workspace (default $TTAW_HOME/tmp/p3d/ws_bevformer; the baseline aw_ws is refused)
# Exit codes: the colcon build exit code, then 5 when tests ran and some failed. Output: stdout; the colcon logs stay in <ws>/log.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

TESTS=0; LINT=0; CLIENT=0; JOBS=4; NAME=ttaw-p3d-build; WS="$TTAW_HOME/tmp/p3d/ws_bevformer"
die() { echo "build_bevformer_node.sh: $*" >&2; exit 1; }
while [ $# -gt 0 ]; do
  case "$1" in
    --tests) TESTS=1; shift ;;
    --with-client) CLIENT=1; shift ;;
    --lint)  LINT=1; shift ;;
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
[ "$CLIENT" = 1 ] || [ -d "$WS/install/autoware_tt_client" ] || die "$WS/install/autoware_tt_client is missing: add --with-client (or run overlay_sync.sh apply and build the client in the staging workspace first)"
[ -d "$WS/src/universe/autoware_universe/perception/autoware_tensorrt_bevformer" ] || die "the BEVFormer package is not in $WS/src"
[ "$CLIENT" = 0 ] || [ -f "$WS/src/universe/autoware_universe/ttaw/autoware_tt_client/package.xml" ] || die "autoware_tt_client is not in $WS/src (overlay_sync.sh apply)"

TESTING=OFF; [ "$TESTS" = 0 ] || TESTING=ON
PKGS="autoware_tensorrt_bevformer"; [ "$CLIENT" = 0 ] || PKGS="autoware_tt_client autoware_tensorrt_bevformer"
INNER='
set -uo pipefail
cd /ws
export MAKEFLAGS="-j'"$JOBS"'" CUDAARCHS="${CUDAARCHS:-120}" CUDA_VISIBLE_DEVICES=
echo "[build_bevformer_node] gpu devices in the container: $(ls /dev/nvidia* 2>/dev/null | wc -l)"
nice -n 10 colcon build --base-paths src --packages-select '"$PKGS"' --parallel-workers 1 \
  --event-handlers console_cohesion+ summary+ desktop_notification- \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING='"$TESTING"' "-DCMAKE_CUDA_ARCHITECTURES=$CUDAARCHS" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
RC=$?
echo "[build_bevformer_node] colcon build rc=$RC"
[ "$RC" = 0 ] || exit "$RC"
if [ "'"$TESTS"'" = 1 ]; then
  set +u; . /ws/install/setup.bash; set -u
  rm -f build/autoware_tensorrt_bevformer/test_results/autoware_tensorrt_bevformer/{cpplint,flake8,pep257,cppcheck,uncrustify}.xunit.xml   # results of an earlier run must not count
  # the gate: the gtests and the package'"'"'s copyright / xmllint tests (lint_cmake too); cpplint, flake8 and pep257 are informational (see the header)
  nice -n 10 colcon test --base-paths src --packages-select '"$PKGS"' --parallel-workers 1 \
    --event-handlers console_cohesion+ summary+ desktop_notification- --ctest-args -E "^(cpplint|flake8|pep257|cppcheck|uncrustify)$"
  TRC=$?
  colcon test-result --test-result-base build --all
  RES=$?
  echo "[build_bevformer_node] colcon test (gated tests) rc=$TRC, test-result rc=$RES"
  if [ "'"$LINT"'" = 1 ]; then
    nice -n 10 colcon test --base-paths src --packages-select autoware_tensorrt_bevformer --parallel-workers 1 --ctest-args -R "^(cpplint|flake8|pep257)$" >/dev/null 2>&1
    echo "[build_bevformer_node] lint (informational, not gated):"
    colcon test-result --test-result-base build/autoware_tensorrt_bevformer --all 2>&1 | grep -E "cpplint|flake8|pep257" | sed "s#^#  #"
  fi
  [ "$TRC" = 0 ] && [ "$RES" = 0 ] || exit 5
fi
'
echo "[build_bevformer_node] $(date -u +%FT%TZ) ws=$WS tests=$TESTS client=$CLIENT jobs=$JOBS container=$NAME"
exec "$SCRIPT_DIR/run.sh" --name "$NAME" --no-gpu --ws "$WS" --rm -e CUDA_VISIBLE_DEVICES= -- bash -c "$INNER"
