#!/usr/bin/env bash
# yolox_contract_check.sh - Phase 3b chip window, step 1 after the server is READY: the wire contract against the REAL server (yolox_contract_check.py, host, stdlib HTTP) and then the
# real node on a camera bag against it (yolox_node_plumbing.sh --server URL: the real request writer, the real replies, the format identity with a TensorRT replay).
# Mirror of cp_contract_check.sh. Run it BEFORE anything else talks to the fresh server: it times the first request.
#
# USAGE   source scripts/env.sh; scripts/autoware/yolox_contract_check.sh [options]
#   --url URL          the server as seen from the HOST (default http://127.0.0.1:20000, the port ttserve.sh publishes)
#   --server URL       the server as seen from the container network (default http://tt-model-yolox-p150-clip6:20000, needs ttserve.sh start --attach-net ttaw)
#   --bag DIR          the camera bag (default $TTAW_HOME/data/bags/pandaset_019_yolox_front)
#   --trt-run DIR      a finished TensorRT replay of that bag: the format reference of the node step (default: the node step runs its own TensorRT replay first)
#   --out DIR          output directory (default $TTAW_HOME/logs/phase3b/contract/<UTC>)
#   --fake             the server is a fake (a stdlib fake or the stub app): accuracy checks against the stored reference are WARN
#   --no-first         the server was used before: do not report the first request time as such
#   --skip-node        step 1 only                       --skip-check   step 2 only (a fake server that has no host port)
# Step 1 output: contract.json / contract.txt; step 2: node/ (yolox_node_plumbing.sh output). Exit code: 0 both steps passed, 1 a step failed, 2 usage.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
URL="http://127.0.0.1:20000"; SERVER="http://tt-model-yolox-p150-clip6:20000"; BAG="$TTAW_HOME/data/bags/pandaset_019_yolox_front"; TRT_RUN=""; OUT=""; FAKE=0; FIRST=1; SKIP_NODE=0; SKIP_CHECK=0
IMAGE_TT="tt-model/yolox-p150:a4a43cce1dfa"
die() { echo "yolox_contract_check.sh: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --url) URL="${2:?}"; shift 2 ;;
    --server) SERVER="${2:?}"; shift 2 ;;
    --bag) BAG="${2:?}"; shift 2 ;;
    --trt-run) TRT_RUN="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --fake) FAKE=1; shift ;;
    --no-first) FIRST=0; shift ;;
    --skip-node) SKIP_NODE=1; shift ;;
    --skip-check) SKIP_CHECK=1; shift ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done
[ -f "$BAG/metadata.yaml" ] || die "no bag at $BAG"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/phase3b/contract/$(date -u +%Y%m%dT%H%M%SZ)"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "$OUT exists and is not empty"
mkdir -p "$OUT/sample"; OUT="$(cd "$OUT" && pwd -P)"
echo "[contract] sample image and stored reference out of $IMAGE_TT (no device)"
docker run --rm --entrypoint tar "$IMAGE_TT" -C /opt/tt-metal/tt_yolox/samples -cf - test_image.jpg test_image.clip6.reference.json 2>/dev/null | tar -xf - -C "$OUT/sample" || die "cannot read the sample files from the image"
ARGS=(--url "$URL" --sample-dir "$OUT/sample" --bag "$BAG" --out "$OUT" --wait 30)
[ "$FIRST" = 0 ] || ARGS+=(--first)
[ "$FAKE" = 0 ] || ARGS+=(--fake)
rc1=0
if [ "$SKIP_CHECK" = 0 ]; then
  echo "[contract] step 1: python3 yolox_contract_check.py ${ARGS[*]}"
  (cd "$OUT" && python3 "$SD/yolox_contract_check.py" "${ARGS[@]}") 2>&1 | tee "$OUT/step1_console.txt"
  rc1=${PIPESTATUS[0]}
fi
[ "$SKIP_NODE" = 0 ] || exit "$rc1"
NODE_ARGS=(--server "$SERVER" --bag "$BAG" --out "$OUT/node" --no-negative-control)
[ -z "$TRT_RUN" ] || NODE_ARGS+=(--trt-run "$TRT_RUN")
echo "[contract] step 2: yolox_node_plumbing.sh ${NODE_ARGS[*]}"
"$SD/yolox_node_plumbing.sh" "${NODE_ARGS[@]}" 2>&1 | tee "$OUT/step2_console.txt"
rc2=${PIPESTATUS[0]}
echo "[contract] step 1 exit $rc1, step 2 exit $rc2"
[ "$rc1" = 0 ] && [ "$rc2" = 0 ] && exit 0
exit 1
