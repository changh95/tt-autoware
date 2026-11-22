#!/usr/bin/env bash
# bevformer_contract_check.sh - Phase 3d measurement session, step 1 after the BEVFormer server is READY: the wire contract against the REAL server (bevformer_contract_check.py, host python3, stdlib HTTP), and
# the same script as a chip-free REHEARSAL against the real server application with a model that needs no chip (--rehearse). Mirror of bevdet_contract_check.sh. Run it BEFORE anything else talks to a fresh
# server: it times the first request (the node's warm-up request).
#
# USAGE   source scripts/env.sh; scripts/autoware/bevformer_contract_check.sh [options]
#   --url URL          the server as seen from the HOST (default http://127.0.0.1:20000, the port ttserve.sh publishes)   [--rehearse: http://127.0.0.1:20012]
#   --bag DIR          the BEVFormer bag whose frames and calibration the node would send (default $TTAW_HOME/data/bags/pandaset_019_bevformer)
#   --bag2 DIR         a second bag, a few frames: its calibrations must be accepted (default $TTAW_HOME/data/bags/pandaset_090_bevformer; "" = skip)
#   --out DIR          output directory (default $TTAW_HOME/logs/phase3d/contract/<UTC>)
#   --kind K           chip (default) | reference | stub: what the server runs (see bevformer_contract_check.py); --rehearse sets it from --model
#   --first            this is the first client of the server: the warm-up request is the first request after the start
#   --no-evict         skip the stream-table eviction check
#   --n-idle N / --idle-passes P   the idle round-trip leg: at least N requests (default 30) over P walks of the bag (default 2; --rehearse --model reference: 15 and 1, about 10 s per request)
#   --ref-latency-s S  ref_time model of the export (ref_bevformer_cpu.py, default 0.003)
#   --rehearse         NO CHIP: start the real server application of the TT image in a container WITHOUT any device (bevformer_contract_server.py), check it, remove it
#       --model stub|reference   stub (default): the package's StubModel + a stream emulation; reference: the package's fp32 CPU reference behind the real app (about 10 s per request: heavy, waits for
#                                $TTAW_HOME/tmp/HOLD_HEAVY to disappear)
#       --port P                 host port of the rehearsal server (default 20012: port 20000 belongs to the chip's tenant and is never used here)
#       --keep                   leave the rehearsal container running (it is named ttaw-p3d-contract-<model>)
#       --mutate LIST            NEGATIVE CONTROL: start the rehearsal server with deliberate defects (bevformer_contract_server.py --mutate: nohistory, noreset, noevict, nogap, labels, wrongmodel, sortscore,
#                                frameid, nocapacity); the contract check must then FAIL (exit 1)
#       --threads N              torch threads of the reference server (default 16)
#   --image TAG        the TT image (default tt-model/bevformer-p150:1d6a797b9128)
# Step output: <out>/contract.json, contract.txt, step1_console.txt; the exported request material is cached in $TTAW_HOME/tmp/p3d/contract_frames/. Exit code: 0 no FAIL, 1 a FAIL, 2 usage.
# The chip itself is NEVER touched by this script: no ttserve.sh, no tt-smi, no --device. Against the real server (no --rehearse) it only sends HTTP requests to --url.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
URL=""; BAG="$TTAW_HOME/data/bags/pandaset_019_bevformer"; BAG2="$TTAW_HOME/data/bags/pandaset_090_bevformer"; OUT=""; KIND="chip"; FIRST=0; NOEVICT=0; REHEARSE=0; MODEL="stub"; PORT=20012; KEEP=0; MUTATE=""
IMAGE="tt-model/bevformer-p150:1d6a797b9128"; NIDLE=""; PASSES=""; LAT="0.003"; THREADS=16
die() { echo "bevformer_contract_check.sh: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --url) URL="${2:?}"; shift 2 ;;
    --bag) BAG="${2:?}"; shift 2 ;;
    --bag2) BAG2="${2-}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --kind) KIND="${2:?}"; shift 2 ;;
    --first) FIRST=1; shift ;;
    --no-evict) NOEVICT=1; shift ;;
    --n-idle) NIDLE="${2:?}"; shift 2 ;;
    --idle-passes) PASSES="${2:?}"; shift 2 ;;
    --ref-latency-s) LAT="${2:?}"; shift 2 ;;
    --rehearse) REHEARSE=1; shift ;;
    --model) MODEL="${2:?}"; shift 2 ;;
    --port) PORT="${2:?}"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --mutate) MUTATE="${2:?}"; shift 2 ;;
    --threads) THREADS="${2:?}"; shift 2 ;;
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
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE is not loaded (scripts/tt/install_tt_tooling.sh --models changh95/bevformer-p150)"
if [ "$REHEARSE" = 1 ] && [ "$MODEL" = reference ]; then
  [ -n "$PASSES" ] || PASSES=1
  [ -n "$NIDLE" ] || NIDLE=15          # one walk of the bag: 15 requests of about 10 s each; the n >= 30 rule is for the chip run
  while test -e "$TTAW_HOME/tmp/HOLD_HEAVY"; do echo "[contract] HOLD_HEAVY present: the reference rehearsal is heavy; waiting 120 s"; sleep 120; done
fi
[ -n "$PASSES" ] || PASSES=2
[ -n "$NIDLE" ] || NIDLE=30
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/phase3d/contract/$(date -u +%Y%m%dT%H%M%SZ)"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "$OUT exists and is not empty"
mkdir -p "$OUT/sample"; OUT="$(cd "$OUT" && pwd -P)"
CACHE="$TTAW_HOME/tmp/p3d/contract_frames"; mkdir -p "$CACHE"
HF_HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"

# ---- the package's shipped sample, out of the image (no device)
echo "[contract] sample, stored reference and calibration preset out of $IMAGE (no device)"
docker run --rm --entrypoint tar "$IMAGE" -C /opt/tt-metal/tt_bevformer -cf - samples calib 2>/dev/null | tar -xf - -C "$OUT/sample" || die "cannot read the sample files from the image"

# ---- the request material of the bag, exactly as the node would send it (JPEG: PIL gives the bytes of the node's OpenCV 4.5.4) - cached by bag, transport and latency
export_frames() { # <bag> <name> <transport> <max-frames>
  local bag="$1" name="$2" transport="$3" max="${4:-}" dir="$CACHE/$(basename "$1")/$2-lat$LAT"
  if [ ! -f "$dir/frames.json" ]; then
    mkdir -p "$dir"
    echo "[contract] export $(basename "$bag") $name ($transport) -> $dir" >&2
    docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=2 -v "$bag:/ttaw_in:ro" -v "$SD:/ttaw_scripts:ro" -v "$dir:/ttaw_out" "$IMAGE" \
      /ttaw_scripts/ref_bevformer_cpu.py --bag /ttaw_in --out /ttaw_out --transport "$transport" --export-frames --ref-latency-s "$LAT" ${max:+--max-frames "$max"} >&2 || die "export of $name failed"
  fi
  echo "$dir"
}
NPY="$(export_frames "$BAG" npy lossless)" || exit 2
JPG="$(export_frames "$BAG" jpeg95 jpeg:95)" || exit 2
BAG2FR=""
if [ -n "$BAG2" ]; then BAG2FR="$(export_frames "$BAG2" jpeg95_first3 jpeg:95 3)" || exit 2; fi

# ---- the rehearsal server: the REAL tt_bevformer.server.app, a model without a chip, NO --device
CONT=""
cleanup() { if [ -n "$CONT" ] && [ "$KEEP" = 0 ]; then docker rm -f "$CONT" >/dev/null 2>&1; fi; }
trap cleanup EXIT
if [ "$REHEARSE" = 1 ]; then
  [ -n "$URL" ] || URL="http://127.0.0.1:$PORT"
  [ "$MODEL" = reference ] && KIND="reference" || KIND="stub"
  [ "$PORT" != 20000 ] || die "port 20000 belongs to the chip's tenant: the rehearsal never uses it"
  CONT="ttaw-p3d-contract-$MODEL"
  docker rm -f "$CONT" >/dev/null 2>&1
  ARGS=(--model "$MODEL" --threads "$THREADS")
  [ -z "$MUTATE" ] || ARGS+=(--mutate "$MUTATE")
  MNT=()
  [ "$MODEL" != reference ] || { [ -d "$HF_HUB/models--changh95--bevformer-small-weights" ] || die "no weights cache at $HF_HUB"; MNT=(-v "$HF_HUB:/ttaw_hf:ro"); }
  docker run -d --name "$CONT" --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS="$THREADS" -p "127.0.0.1:$PORT:20000" -v "$SD:/ttaw_scripts:ro" "${MNT[@]}" "$IMAGE" \
    /ttaw_scripts/bevformer_contract_server.py "${ARGS[@]}" >/dev/null || die "cannot start the rehearsal server"
  # the chip-free proof: no device passed to the container, no tenstorrent node visible in it
  DEVS="$(docker inspect --format '{{len .HostConfig.Devices}} {{.HostConfig.Privileged}}' "$CONT")"
  VIS="$(docker exec "$CONT" sh -c 'ls /dev | grep -c "^tenstorrent" || true' 2>/dev/null)"
  echo "[contract] rehearsal container $CONT: host devices passed / privileged = '$DEVS'; tenstorrent nodes visible inside = ${VIS:-0}" | tee "$OUT/chip_free_proof.txt"
  [ "$DEVS" = "0 false" ] && [ "${VIS:-0}" = "0" ] || { echo "the rehearsal container sees a device: refusing" >&2; exit 2; }
fi
[ -n "$URL" ] || URL="http://127.0.0.1:20000"

ARGS=(--url "$URL" --sample-dir "$OUT/sample" --frames-npy "$NPY" --frames-jpeg "$JPG" --out "$OUT" --kind "$KIND" --wait 900 --n-idle "$NIDLE" --idle-passes "$PASSES")
[ -z "$BAG2FR" ] || ARGS+=(--frames-bag2 "$BAG2FR")
[ "$FIRST" = 0 ] || ARGS+=(--first)
[ "$NOEVICT" = 0 ] || ARGS+=(--no-evict)
[ "$REHEARSE" = 0 ] || ARGS+=(--first)
echo "[contract] python3 bevformer_contract_check.py ${ARGS[*]}"
python3 "$SD/bevformer_contract_check.py" "${ARGS[@]}" 2>&1 | tee "$OUT/step1_console.txt"
rc=${PIPESTATUS[0]}
if [ "$REHEARSE" = 1 ]; then docker logs "$CONT" > "$OUT/rehearsal_server.log" 2>&1; fi
echo "[contract] exit $rc (out: $OUT)"
exit "$rc"
