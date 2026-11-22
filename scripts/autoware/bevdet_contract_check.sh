#!/usr/bin/env bash
# bevdet_contract_check.sh - Phase 3c chip window, step 1 after the BEVDet server is READY: the wire contract against the REAL server (bevdet_contract_check.py, host python3, stdlib HTTP), and the same
# script as a chip-free REHEARSAL against the real server application with a model that needs no chip (--rehearse). Mirror of yolox_contract_check.sh. Run it BEFORE anything else talks to a fresh server:
# it times the first request (the node's warm-up request).
#
# USAGE   source scripts/env.sh; scripts/autoware/bevdet_contract_check.sh [options]
#   --url URL          the server as seen from the HOST (default http://127.0.0.1:20000, the port ttserve.sh publishes)   [--rehearse: http://127.0.0.1:20011]
#   --bag DIR          the BEVDet bag whose frames and calibration the node would send (default $TTAW_HOME/data/bags/pandaset_019_bevdet)
#   --bag2 DIR         a second bag: the cost of a calibration the server has not seen (default $TTAW_HOME/data/bags/pandaset_090_bevdet; "" = skip)
#   --out DIR          output directory (default $TTAW_HOME/logs/phase3c/contract/<UTC>)
#   --kind K           chip (default) | reference | stub: what the server runs (see bevdet_contract_check.py); --rehearse sets it from --model
#   --first            this is the first client of the server: the warm-up request is the first request after the start
#   --no-evict         skip the stream-table eviction check
#   --rehearse         NO CHIP: start the real server application of the TT image in a container WITHOUT any device (bevdet_contract_server.py), check it, remove it
#       --model stub|reference   stub (default): the package's StubModel + a stream emulation; reference: the package's fp32 CPU reference behind the real app (about 1 s per request)
#       --port P                 host port of the rehearsal server (default 20011: port 20000 belongs to the chip's tenant and is never used here)
#       --keep                   leave the rehearsal container running (it is named ttaw-p3c-contract-<model>)
#       --mutate LIST            NEGATIVE CONTROL: start the rehearsal server with deliberate defects (bevdet_contract_server.py --mutate: frame0, noreset, noevict, labels, wrongmodel, sortscore);
#                                the contract check must then FAIL (exit 1)
#   --image TAG        the TT image (default tt-model/bevdet-p150:ab6668853281)
# Step output: <out>/contract.json, contract.txt, step1_console.txt; the exported request material is cached in $TTAW_HOME/tmp/p3c/contract_frames/. Exit code: 0 no FAIL, 1 a FAIL, 2 usage.
# The chip itself is NEVER touched by this script: no ttserve.sh, no tt-smi, no --device. Against the real server (no --rehearse) it only sends HTTP requests to --url.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
URL=""; BAG="$TTAW_HOME/data/bags/pandaset_019_bevdet"; BAG2="$TTAW_HOME/data/bags/pandaset_090_bevdet"; OUT=""; KIND="chip"; FIRST=0; NOEVICT=0; REHEARSE=0; MODEL="stub"; PORT=20011; KEEP=0; MUTATE=""
IMAGE="tt-model/bevdet-p150:ab6668853281"
die() { echo "bevdet_contract_check.sh: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --url) URL="${2:?}"; shift 2 ;;
    --bag) BAG="${2:?}"; shift 2 ;;
    --bag2) BAG2="${2-}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --kind) KIND="${2:?}"; shift 2 ;;
    --first) FIRST=1; shift ;;
    --no-evict) NOEVICT=1; shift ;;
    --rehearse) REHEARSE=1; shift ;;
    --model) MODEL="${2:?}"; shift 2 ;;
    --port) PORT="${2:?}"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --mutate) MUTATE="${2:?}"; shift 2 ;;
    --image) IMAGE="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done
case "$KIND" in chip|reference|stub) ;; *) die "--kind chip|reference|stub" ;; esac
case "$MODEL" in stub|reference) ;; *) die "--model stub|reference" ;; esac
[ -f "$BAG/metadata.yaml" ] || die "no bag at $BAG"
[ -z "$BAG2" ] || [ -f "$BAG2/metadata.yaml" ] || die "no bag at $BAG2"
DV="$(docker version --format '{{.Server.Version}}' 2>/dev/null)" || die "the real Docker is not reachable (source scripts/env.sh)"
[ "${DV%%.*}" -ge 25 ] 2>/dev/null || die "Docker >= 25 required (got $DV)"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE is not loaded (scripts/tt/install_tt_tooling.sh --models changh95/bevdet-p150)"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/phase3c/contract/$(date -u +%Y%m%dT%H%M%SZ)"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "$OUT exists and is not empty"
mkdir -p "$OUT/sample"; OUT="$(cd "$OUT" && pwd -P)"
CACHE="$TTAW_HOME/tmp/p3c/contract_frames"; mkdir -p "$CACHE"
MODELS_DIR="$AUTOWARE_DATA/ml_models/tensorrt_bevdet"

# ---- the package's shipped sample, out of the image (no device)
echo "[contract] sample, stored reference and calibration preset out of $IMAGE (no device)"
docker run --rm --entrypoint tar "$IMAGE" -C /opt/tt-metal/tt_bevdet -cf - samples calib 2>/dev/null | tar -xf - -C "$OUT/sample" || die "cannot read the sample files from the image"

# ---- the request material of the bag, exactly as the node would send it (NODE-side encoders: cv2.imencode bytes, identical to the node's OpenCV 4.5.4) - cached
export_frames() { # <bag> <name> <transport> <max-frames>
  local bag="$1" name="$2" transport="$3" max="${4:-}" dir="$CACHE/$(basename "$1")/$2"
  if [ ! -f "$dir/frames.json" ]; then
    mkdir -p "$dir"
    echo "[contract] export $(basename "$bag") $name ($transport) -> $dir" >&2
    docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v "$bag:/ttaw_in:ro" -v "$SD:/ttaw_scripts:ro" -v "$dir:/ttaw_out" "$IMAGE" \
      /ttaw_scripts/ref_bevdet_cpu.py --bag /ttaw_in --out /ttaw_out --transport "$transport" --export-frames ${max:+--max-frames "$max"} >&2 || die "export of $name failed"
  fi
  echo "$dir"
}
NPY="$(export_frames "$BAG" npy lossless)" || exit 2
JPG="$(export_frames "$BAG" jpeg95 jpeg:95)" || exit 2
CALIB2=""
if [ -n "$BAG2" ]; then
  C2DIR="$(export_frames "$BAG2" npy_first lossless 1)" || exit 2
  CALIB2="$C2DIR/calibration.json"
fi

# ---- the rehearsal server: the REAL tt_bevdet.server.app, a model without a chip, NO --device
CONT=""
cleanup() { if [ -n "$CONT" ] && [ "$KEEP" = 0 ]; then docker rm -f "$CONT" >/dev/null 2>&1; fi; }
trap cleanup EXIT
if [ "$REHEARSE" = 1 ]; then
  [ -n "$URL" ] || URL="http://127.0.0.1:$PORT"
  [ "$MODEL" = reference ] && KIND="reference" || KIND="stub"
  [ "$PORT" != 20000 ] || die "port 20000 belongs to the chip's tenant: the rehearsal never uses it"
  CONT="ttaw-p3c-contract-$MODEL"
  docker rm -f "$CONT" >/dev/null 2>&1
  ARGS=(--model "$MODEL")
  [ -z "$MUTATE" ] || ARGS+=(--mutate "$MUTATE")
  MNT=()
  [ "$MODEL" != reference ] || { [ -f "$MODELS_DIR/bevdet_one_lt_d.onnx" ] || die "no ONNX at $MODELS_DIR"; MNT=(-v "$MODELS_DIR:/ttaw_models:ro"); }
  docker run -d --name "$CONT" --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=8 -p "127.0.0.1:$PORT:20000" -v "$SD:/ttaw_scripts:ro" "${MNT[@]}" "$IMAGE" \
    /ttaw_scripts/bevdet_contract_server.py "${ARGS[@]}" >/dev/null || die "cannot start the rehearsal server"
  # the chip-free proof: no device passed to the container, no tenstorrent node visible in it
  DEVS="$(docker inspect --format '{{len .HostConfig.Devices}} {{.HostConfig.Privileged}}' "$CONT")"
  VIS="$(docker exec "$CONT" sh -c 'ls /dev | grep -c "^tenstorrent" || true' 2>/dev/null)"
  echo "[contract] rehearsal container $CONT: host devices passed / privileged = '$DEVS'; tenstorrent nodes visible inside = ${VIS:-0}" | tee "$OUT/chip_free_proof.txt"
  [ "$DEVS" = "0 false" ] && [ "${VIS:-0}" = "0" ] || { echo "the rehearsal container sees a device: refusing" >&2; exit 2; }
fi
[ -n "$URL" ] || URL="http://127.0.0.1:20000"

ARGS=(--url "$URL" --sample-dir "$OUT/sample" --frames-npy "$NPY" --frames-jpeg "$JPG" --out "$OUT" --kind "$KIND" --wait 600)
[ -z "$CALIB2" ] || ARGS+=(--calib2 "$CALIB2")
[ "$FIRST" = 0 ] || ARGS+=(--first)
[ "$NOEVICT" = 0 ] || ARGS+=(--no-evict)
[ "$REHEARSE" = 0 ] || ARGS+=(--first)
echo "[contract] python3 bevdet_contract_check.py ${ARGS[*]}"
python3 "$SD/bevdet_contract_check.py" "${ARGS[@]}" 2>&1 | tee "$OUT/step1_console.txt"
rc=${PIPESTATUS[0]}
if [ "$REHEARSE" = 1 ]; then docker logs "$CONT" > "$OUT/rehearsal_server.log" 2>&1; fi
echo "[contract] exit $rc (out: $OUT)"
exit "$rc"
