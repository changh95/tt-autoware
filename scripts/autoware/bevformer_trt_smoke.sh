#!/usr/bin/env bash
# bevformer_trt_smoke.sh - TensorRT baseline smoke test of Autoware's camera 3D detector (autoware_tensorrt_bevformer, STOCK prebuilt node) on the local GPU
# (tt-autoware, Phase 3d, lane A). No Tenstorrent chip, no TT server, no tt-smi is touched. Mirror of bevdet_trt_smoke.sh.
#
# The ONNX the node loads is the RECONSTRUCTION made by bevformer_export_onnx.sh (Autoware's own file cannot be downloaded): it must exist at
# $AUTOWARE_DATA/ml_models/tensorrt_bevformer/bevformer_small.onnx (the stock launch's default; /root/autoware_data/... in the container). Nothing here modifies the node.
#
# What it does (everything lands under $OUT, nothing in the repo)
#   1. checks the ONNX (sha256 recorded; it is checked against $PLACED.PROVENANCE.txt when present);
#   2. copies the TT package's synthetic six-camera sample, its calibration preset and its reference boxes OUT of the TT image (pinned tag; sha256 of every file checked);
#   3. makes, or reuses from $TTAW_HOME/tmp/p3d/smoke_ref/, the package's fp32 CPU references for frame 1 and frame 2 (smoke_reference.py in the TT image, no device, CPU only);
#   4. starts ONE Autoware container (run.sh, GPU, name ttaw-p3d-smoke), records GPU, toolchain and the CUDA architectures of the plugin library (cuobjdump);
#   5. for each precision (default fp32 then fp16) and each of --starts starts: starts the stock node (ros2 launch autoware_tensorrt_bevformer bevformer.launch.xml precision:=P:
#      the node builds its engine itself the first time, there is no build_only mode; --fresh-engine moves the existing engines aside first), feeds it --frames frames of the sample every
#      --period s (bevformer_synth_pub.py), records the DetectedObjects, stops the node with SIGINT and keeps its log. One start = one node process = one restart;
#   6. bevformer_smoke_report.py: per precision the starts that answered, EMPTY outputs (the BEVDet node's uninitialised-memory defect: counted here too), nodes that died, how the node
#      ends after SIGINT (exit code), engine build time and size, the node's own timing lines, determinism across restarts, agreement with the references, fp16 against fp32.
#
# USAGE
#   scripts/autoware/bevformer_trt_smoke.sh [--precision fp32|fp16|both] [--starts N] [--frames N] [--period S] [--fresh-engine] [--out DIR] [--keep-container]
#                                           [--node-env K=V] [--ref-dir DIR] [--no-refs] [--wait-hold]
#     --starts N        node starts per precision (default 3; the defect count of the task uses 20)
#     --frames N        frames per start (default 3: frame 1 has use_prev_bev 0, frames 2 and 3 use the previous BEV of the same start)
#     --period S        seconds between frames (default 1.5)
#     --fresh-engine    move the existing engine of each precision aside first so that the first start builds one (restored if the build fails)
#     --node-env K=V    extra environment variable for the node process (repeatable), e.g. MALLOC_PERTURB_=1 (the heap-content experiment that exposes uninitialised memory)
#     --ref-dir DIR     references directory (default $TTAW_HOME/tmp/p3d/smoke_ref); --no-refs skips them
#     --wait-hold       with $TTAW_HOME/tmp/HOLD_HEAVY present: wait (120 s polls, up to 3 h) instead of exiting 5
# Exit 0 only if every start answered every frame. The determinism and defect verdicts are in the report; they do not change the exit status.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

STARTS=3; FRAMES=3; PERIOD=1.5; PRECS="fp32 fp16"; FRESH=0; KEEP=0; OUT=""; NODE_ENV=(); REF_DIR="$TTAW_HOME/tmp/p3d/smoke_ref"; NOREFS=0; WAIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --starts) STARTS="$2"; shift 2 ;;
    --frames) FRAMES="$2"; shift 2 ;;
    --period) PERIOD="$2"; shift 2 ;;
    --precision) case "$2" in fp16|fp32) PRECS="$2" ;; both) PRECS="fp32 fp16" ;; *) echo "--precision fp16|fp32|both" >&2; exit 2 ;; esac; shift 2 ;;
    --fresh-engine) FRESH=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --node-env) NODE_ENV+=("$2"); shift 2 ;;
    --ref-dir) REF_DIR="$2"; shift 2 ;;
    --no-refs) NOREFS=1; shift ;;
    --wait-hold) WAIT=1; shift ;;
    --keep-container) KEEP=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
[[ "$STARTS" =~ ^[1-9][0-9]*$ ]] && [[ "$FRAMES" =~ ^[1-9][0-9]*$ ]] || { echo "--starts and --frames are positive integers" >&2; exit 2; }
[ "$FRAMES" -ge 2 ] || echo "note: --frames 1 gives no frame-2 comparison" >&2

TT_IMAGE="tt-model/bevformer-p150:1d6a797b9128"
SAMPLE_PIN="CAM_BACK_LEFT.png 9494d2c307899e6ff04d74e6c6ea2f56d859c9db1df4ab5d5dd718035fe62203
CAM_BACK.png 1e7043bbc5d5accc2becabe7cbbf2a6d84ecfaa4a364f729a78d75d196872a16
CAM_BACK_RIGHT.png 7d3efdebdac5e71a36159a1145bc67ca6278e7b769fe9b866ebd51c89987dc1e
CAM_FRONT_LEFT.png e9086d44fd2ad39fab53c828fc907272993a3fc4e01652a98781e552960a65b3
CAM_FRONT.png a073a1233dfbd6a58cc73cb756cebcc462b63e906110de71d87054a3f44cd37d
CAM_FRONT_RIGHT.png d73cf803d276656dc26c691def0cd23794d29a374a82fbe02c41464b257a7aa8
synthetic_6cam.reference.json e95ec5eacccdeeb38f988671c25d5a6030113ced41216ae7ff9d09b69d7a5c0a
synthetic_6cam.json 01b681a72f3ecc8a39f8aa3b4798fb3203e6f9bc9a844000fa99cfda24e144be"
WEIGHTS_URL="https://huggingface.co/changh95/bevformer-small-weights/resolve/0e6d9d9/bevformer_small_epoch_24.safetensors"
WEIGHTS_SHA=51ba31289d85df5b90da32126bea21f284b03f08521323f6765459f1663c95d7
MODEL_DIR="$AUTOWARE_DATA/ml_models/tensorrt_bevformer"
ONNX="$MODEL_DIR/bevformer_small.onnx"
engine_of() { case "$1" in fp16) echo "$MODEL_DIR/bevformer_small.engine" ;; fp32) echo "$MODEL_DIR/bevformer_small_fp32.engine" ;; esac; }   # the node inserts _fp32 before the last '.'
CNAME=ttaw-p3d-smoke
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT:-$TTAW_HOME/tmp/p3d/smoke_$STAMP}"
say() { printf '[bevformer_smoke %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '[bevformer_smoke] ERROR: %s\n' "$*" >&2; exit "${RC:-1}"; }
ctr() { "$SCRIPT_DIR/run.sh" --name "$CNAME" --exec -- "$@"; }

if [ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ]; then
  if [ "$WAIT" = 1 ]; then say "HOLD_HEAVY present: waiting"; for _ in $(seq 1 90); do [ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] || break; sleep 120; done; fi
  [ ! -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] || { RC=5 die "heavy work is held ($TTAW_HOME/tmp/HOLD_HEAVY exists)"; }
fi
mkdir -p "$OUT/ws/logs" "$OUT/sample"
OUT="$(cd "$OUT" && pwd -P)"

# --- 1. the ONNX -----------------------------------------------------------------------------------------------------------------
[ -f "$ONNX" ] || die "$ONNX missing: run scripts/autoware/bevformer_export_onnx.sh first (Autoware's own file cannot be downloaded)"
ONNX_SHA="$(sha256sum "$ONNX" | cut -d' ' -f1)"
say "ONNX (a RECONSTRUCTION, see bevformer_export_onnx.sh): $(stat -c %s "$ONNX") B sha256 $ONNX_SHA"
if [ -f "$ONNX.PROVENANCE.txt" ] && ! grep -q "$ONNX_SHA" "$ONNX.PROVENANCE.txt"; then die "$ONNX does not match $ONNX.PROVENANCE.txt (another file was placed over it?)"; fi

# --- 2. sample, calibration, shipped reference: out of the TT image ---------------------------------------------------------------
if [ ! -s "$OUT/sample/synthetic_6cam.json" ]; then
  docker run --rm --user root --entrypoint /bin/sh -v "$OUT/sample:/out" "$TT_IMAGE" -c 'cp /opt/tt-metal/tt_bevformer/samples/synthetic_6cam/*.png /out/ && cp /opt/tt-metal/tt_bevformer/samples/synthetic_6cam.reference.json /opt/tt-metal/tt_bevformer/calib/synthetic_6cam.json /out/' \
    || die "could not copy the sample out of $TT_IMAGE"
fi
( cd "$OUT/sample" && while read -r f h; do echo "$h  $f"; done <<<"$SAMPLE_PIN" | sha256sum -c --quiet - ) || die "the sample files do not match the pinned sha256 list"
( cd "$OUT/sample" && sha256sum ./*.png ./*.json >SHA256SUMS )
say "sample ok (image $TT_IMAGE; sha256 list in $OUT/sample/SHA256SUMS)"

# --- 3. references (fp32 CPU, TT image, no device) --------------------------------------------------------------------------------
REF1=""; REF2=""
if [ "$NOREFS" = 0 ]; then
  mkdir -p "$REF_DIR"
  if [ ! -s "$REF_DIR/ref_frame2_dets.json" ]; then
    W="$REF_DIR/bevformer_small_epoch_24.safetensors"
    OLDW="$TTAW_HOME/tmp/p3d/export/w/bevformer_small_epoch_24.safetensors"
    if [ ! -f "$W" ] && [ -f "$OLDW" ] && [ "$(sha256sum "$OLDW" | cut -d' ' -f1)" = "$WEIGHTS_SHA" ]; then cp "$OLDW" "$W"; fi
    [ -f "$W" ] || { say "fetching the weights mirror (238 MB)"; curl -sfL -o "$W" "$WEIGHTS_URL" || die "weights download failed"; }
    [ "$(sha256sum "$W" | cut -d' ' -f1)" = "$WEIGHTS_SHA" ] || die "sha256 of $W is not $WEIGHTS_SHA"
    say "computing the fp32 CPU references (TT image, no device, 16 threads, about 30 s)"
    docker run --rm --user root --entrypoint /opt/tt-venv/bin/python3 -v "$REF_DIR:/ref" -v "$SCRIPT_DIR/bevformer_export/smoke_reference.py:/smoke_reference.py:ro" "$TT_IMAGE" \
      /smoke_reference.py --weights /ref/bevformer_small_epoch_24.safetensors --out /ref --threads 16 >"$REF_DIR/smoke_reference.log" 2>&1 || { tail "$REF_DIR/smoke_reference.log"; die "reference run failed"; }
  fi
  REF1="$REF_DIR/ref_frame1_dets.json"; REF2="$REF_DIR/ref_frame2_dets.json"
  say "references: $REF1 and $REF2 (sha256 $(sha256sum "$REF2" | cut -c1-16)...)"
fi

# --- 4. container -----------------------------------------------------------------------------------------------------------------
ENGINE_BAKS=()
cleanup() {
  rc=$?
  for pair in "${ENGINE_BAKS[@]:-}"; do
    [ -n "$pair" ] || continue
    bak="${pair%%|*}"; eng="${pair##*|}"
    if [ -e "$bak" ]; then if [ -s "$eng" ]; then rm -f "$bak"; else rm -f "$eng"; mv -f "$bak" "$eng"; say "old engine restored: $eng"; fi; fi
  done
  [ "$KEEP" = 1 ] || docker rm -f "$CNAME" >/dev/null 2>&1 || true
  exit $rc
}
trap cleanup EXIT
docker rm -f "$CNAME" >/dev/null 2>&1 || true
"$SCRIPT_DIR/run.sh" --detach --name "$CNAME" --ws "$OUT/ws" -v "$SCRIPT_DIR:/scripts:ro" -v "$OUT/sample:/sample:ro" >/dev/null
sleep 2
{
  echo "== gpu"; ctr nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
  echo "== gpu compute processes before the run (should be none)"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1
  echo "== toolchain"; ctr bash -c 'nvcc --version | tail -2; dpkg -l | grep -E "^.. +libnvinfer10 " | head -1'
  echo "== node package"; ctr bash -c 'p="$(ros2 pkg prefix autoware_tensorrt_bevformer)"; echo "$p"; sha256sum "$p"/lib/autoware_tensorrt_bevformer/autoware_tensorrt_bevformer_node "$p"/lib/libtensorrt_ops.so 2>&1; ls "$p"/lib'
  echo "== libtensorrt_ops.so architectures (cuobjdump)"
  ctr bash -c 'L="$(ros2 pkg prefix autoware_tensorrt_bevformer)/lib/libtensorrt_ops.so"; echo "cubin:"; cuobjdump --list-elf $L | sed "s/.*\\.\\(sm_[0-9a-z]*\\)\\..*/\\1/" | sort | uniq -c; echo "ptx:"; cuobjdump --list-ptx $L | sed "s/.*\\.\\(sm_[0-9a-z]*\\)\\..*/\\1/" | sort | uniq -c'
  echo "== onnx"; ls -l "$ONNX"; echo "sha256 $ONNX_SHA"; cat "$ONNX.PROVENANCE.txt" 2>/dev/null
} 2>&1 | tee "$OUT/env.txt"

# --- 5. runs ----------------------------------------------------------------------------------------------------------------------
: >"$OUT/manifest.jsonl"; fail=0
for P in $PRECS; do
  ENGINE="$(engine_of "$P")"
  if [ "$FRESH" = 1 ] && [ -e "$ENGINE" ]; then bak="$ENGINE.bak.$STAMP"; mv -f "$ENGINE" "$bak"; ENGINE_BAKS+=("$bak|$ENGINE"); say "existing $P engine moved to $bak"; fi
  for i in $(seq 1 "$STARTS"); do
    tag="${P}_s$i"
    say "$P start $i/$STARTS (engine: $([ -s "$ENGINE" ] && echo "exists, $(stat -c %s "$ENGINE") B" || echo "absent: the node builds it, 38 to 83 s"))"
    rm -f "$OUT/ws/logs/node.pid"
    ( ctr bash -c "cd /ws; echo \$\$ > logs/node.pid; exec env ${NODE_ENV[*]:-} stdbuf -oL -eL ros2 launch autoware_tensorrt_bevformer bevformer.launch.xml precision:=$P" > "$OUT/$tag.node.log" 2>&1 ) &
    NODE_PID=$!
    set +e
    ctr python3 /scripts/bevformer_synth_pub.py --sample-dir /sample --calib /sample/synthetic_6cam.json --out "/ws/logs/$tag.jsonl" \
        --frames "$FRAMES" --period "$PERIOD" 2>&1 | tee "$OUT/$tag.feeder.log" | grep -E "ERROR|got |done code|subscribers ready" | sed 's/^/    /'
    rc=${PIPESTATUS[0]}
    set -e
    [ "$rc" = 0 ] || { say "$tag: feeder exit $rc"; fail=1; }
    ctr bash -c 'kill -INT $(cat /ws/logs/node.pid)' || true
    wait "$NODE_PID" || true
    cp "$OUT/ws/logs/$tag.jsonl" "$OUT/$tag.jsonl" 2>/dev/null || : >"$OUT/$tag.jsonl"
    ebytes="$([ -s "$ENGINE" ] && stat -c %s "$ENGINE" || echo 0)"
    printf '{"precision":"%s","idx":%s,"jsonl":"%s","node_log":"%s","feeder_rc":%s,"frames":%s,"engine_file":"%s","engine_bytes":%s}\n' \
      "$P" "$i" "$OUT/$tag.jsonl" "$OUT/$tag.node.log" "$rc" "$FRAMES" "$ENGINE" "$ebytes" >>"$OUT/manifest.jsonl"
    say "$tag: $(grep -c . "$OUT/$tag.jsonl") outputs; $(grep -E 'Engine built and saved|process has died' "$OUT/$tag.node.log" | sed 's/.*\]: //' | tr '\n' ';')"
  done
  # a good new engine makes the backup of the old one unnecessary; without one the EXIT trap puts the old engine back
  if [ -s "$ENGINE" ] && [ -e "$ENGINE.bak.$STAMP" ]; then rm -f "$ENGINE.bak.$STAMP"; ENGINE_BAKS=("${ENGINE_BAKS[@]/$ENGINE.bak.$STAMP|$ENGINE}"); fi
done

# --- 6. report --------------------------------------------------------------------------------------------------------------------
python3 -I - "$OUT/manifest.jsonl" "$OUT/manifest.json" <<'PY'
import json, sys
json.dump({"runs": [json.loads(l) for l in open(sys.argv[1]) if l.strip()]}, open(sys.argv[2], "w"), indent=1)
PY
RA=(--manifest "$OUT/manifest.json" --json "$OUT/report.json" --md "$OUT/report.txt")
[ -z "$REF1" ] || RA+=(--ref1 "$REF1" --ref2 "$REF2")
python3 -I "$SCRIPT_DIR/bevformer_smoke_report.py" "${RA[@]}" | tee "$OUT/report_console.txt"
say "results in $OUT (report.txt, report.json, <prec>_s<N>.jsonl, <prec>_s<N>.node.log, manifest.json, env.txt)"
[ "$fail" = 0 ] || die "at least one start did not answer every frame"
