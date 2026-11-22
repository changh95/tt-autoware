#!/usr/bin/env bash
# bevdet_trt_smoke.sh - TensorRT baseline smoke test of Autoware's camera 3D detector (autoware_tensorrt_bevdet) on the local GPU
# (tt-autoware, Phase 3c). No Tenstorrent chip, no TT server, no tt-smi is touched.
#
# What it does, from scratch (everything lands under $OUT, nothing in the repo):
#   1. fetches AutowareFoundation/tensorrt_bevdet @ 391466349a1b39c93b9865364a8088110ca8d97b (bevdet_one_lt_d.onnx, 305 MB,
#      sha256 checked) into $AUTOWARE_DATA/ml_models/tensorrt_bevdet (where the node's launch file looks) unless already verified;
#   2. fetches the TT package's synthetic six-camera sample + calibration preset from changh95/bevdet-p150 (pinned revision);
#   3. starts ONE Autoware container (run.sh, GPU, name ttaw-p3c-smoke) and records which GPU architectures the prebuilt
#      bevdet_vendor library carries (cuobjdump);
#   4. for each run: starts the stock node (ros2 launch autoware_tensorrt_bevdet tensorrt_bevdet.launch.xml, precision from
#      --precision), feeds it the sample on the launch file's own topics with a matching camera_info + static TF
#      (bevdet_synth_pub.py), records the DetectedObjects on /bboxes, stops the node (SIGINT);
#      the node builds its TensorRT engine itself the first time (there is no build_only mode): --fresh-engine moves an existing
#      engine aside first so the build is part of the run (the old one is put back unless the new one is good);
#   5. bevdet_smoke_report.py: per-frame timing, run-to-run determinism (bit-identical output after a node restart), agreement with
#      the fp32 CPU reference of the TT package.
#
# USAGE
#   scripts/autoware/bevdet_trt_smoke.sh [--runs N] [--frames N] [--period S] [--precision fp16|fp32] [--fresh-engine]
#                                        [--out DIR] [--keep-container]
#     --runs N          node starts (default 2: restart + same sequence = the determinism check)
#     --frames N        frames per run (default 12; the node fuses the last 8 BEV frames, so >= 9)
#     --period S        seconds between frames (default 2.0)
#     --precision P     fp16 (node default) or fp32 (writes a scratch param file; engine <name>.engine_fp32.engine)
#     --fresh-engine    rebuild the engine in the first run (moves the existing one to .bak, restores it if the build fails)
#     --node-env K=V    extra environment variable for the node process (repeatable), e.g. MALLOC_PERTURB_=1
#     --out DIR         result directory (default $TTAW_HOME/tmp/p3c/smoke_<time>)
# Exit 0 only if every run produced one output message per frame. The determinism verdict is printed by the report (DETERMINISM lines),
# it does not change the exit status.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

RUNS=2; FRAMES=12; PERIOD=2.0; PRECISION=fp16; FRESH=0; KEEP=0; OUT=""; NODE_ENV=()
while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS="$2"; shift 2 ;;
    --frames) FRAMES="$2"; shift 2 ;;
    --period) PERIOD="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --fresh-engine) FRESH=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --node-env) NODE_ENV+=("$2"); shift 2 ;;
    --keep-container) KEEP=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option $1 (see --help)" >&2; exit 1 ;;
  esac
done
case "$PRECISION" in fp16|fp32) ;; *) echo "--precision must be fp16 or fp32" >&2; exit 1 ;; esac

HF_REPO=AutowareFoundation/tensorrt_bevdet
HF_REV=391466349a1b39c93b9865364a8088110ca8d97b
ONNX_SHA=47f156cb63ca97fa1d47b5d46eba648d4bbe71c95a08af14d3d0fdf53d800d77
TT_REV=f9463c446e1544a81887156e2df784561d34e84e          # changh95/bevdet-p150 (the revision these files were fetched at)
TT_BASE="https://huggingface.co/changh95/bevdet-p150/resolve/$TT_REV/code/tt_bevdet"
MODEL_DIR="$AUTOWARE_DATA/ml_models/tensorrt_bevdet"
ONNX="$MODEL_DIR/bevdet_one_lt_d.onnx"
ENGINE="$MODEL_DIR/bevdet_one_lt_d.engine_${PRECISION}.engine"   # the node appends _<precision>.engine to the configured engine_path
CNAME=ttaw-p3c-smoke
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT:-$TTAW_HOME/tmp/p3c/smoke_$STAMP}"
mkdir -p "$OUT/ws/logs" "$OUT/sample"
OUT="$(cd "$OUT" && pwd -P)"
say() { printf '[bevdet_smoke] %s\n' "$*"; }
die() { printf '[bevdet_smoke] ERROR: %s\n' "$*" >&2; exit 1; }
ctr() { "$SCRIPT_DIR/run.sh" --name "$CNAME" --exec -- "$@"; }

# --- 1. weights ----------------------------------------------------------------------------------------------------------------
HF=("${HF_BIN:-hf}")
if [ ! -f "$ONNX" ] || [ "$(sha256sum "$ONNX" | cut -d' ' -f1)" != "$ONNX_SHA" ]; then
  say "downloading $HF_REPO@$HF_REV -> $MODEL_DIR"
  mkdir -p "$MODEL_DIR"
  "${HF[@]}" download "$HF_REPO" --revision "$HF_REV" --local-dir "$MODEL_DIR" --quiet >/dev/null
fi
got="$(sha256sum "$ONNX" | cut -d' ' -f1)"
[ "$got" = "$ONNX_SHA" ] || die "sha256 of $ONNX is $got, expected $ONNX_SHA"
say "ONNX ok: $(stat -c %s "$ONNX") B sha256 $got"

# --- 2. sample -----------------------------------------------------------------------------------------------------------------
for c in CAM_FRONT_LEFT CAM_FRONT CAM_FRONT_RIGHT CAM_BACK_LEFT CAM_BACK CAM_BACK_RIGHT; do
  [ -s "$OUT/sample/$c.png" ] || curl -sfL -o "$OUT/sample/$c.png" "$TT_BASE/samples/synthetic_6cam/$c.png"
done
[ -s "$OUT/sample/synthetic_6cam.json" ] || curl -sfL -o "$OUT/sample/synthetic_6cam.json" "$TT_BASE/calib/synthetic_6cam.json"
[ -s "$OUT/sample/synthetic_6cam.reference.json" ] || curl -sfL -o "$OUT/sample/synthetic_6cam.reference.json" "$TT_BASE/samples/synthetic_6cam.reference.json"
( cd "$OUT/sample" && sha256sum ./*.png ./*.json > SHA256SUMS )
say "sample fetched (sha256 list in $OUT/sample/SHA256SUMS)"

# --- 3. container --------------------------------------------------------------------------------------------------------------
cleanup() {
  rc=$?
  if [ -n "${ENGINE_BAK:-}" ] && [ -e "$ENGINE_BAK" ]; then
    if [ -s "$ENGINE" ] && [ "${ENGINE_OK:-0}" = 1 ]; then rm -f "$ENGINE_BAK"; else rm -f "$ENGINE"; mv -f "$ENGINE_BAK" "$ENGINE"; say "old engine restored"; fi
  fi
  [ "$KEEP" = 1 ] || docker rm -f "$CNAME" >/dev/null 2>&1 || true
  exit $rc
}
trap cleanup EXIT
docker rm -f "$CNAME" >/dev/null 2>&1 || true
"$SCRIPT_DIR/run.sh" --detach --name "$CNAME" --ws "$OUT/ws" -v "$SCRIPT_DIR:/scripts:ro" -v "$OUT/sample:/sample:ro" >/dev/null
sleep 2
{
  echo "== gpu"; ctr nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
  echo "== toolchain"; ctr bash -c 'nvcc --version | tail -2; dpkg -l | grep -E "^.. +libnvinfer10 " | head -1'
  echo "== bevdet_vendor architectures (cuobjdump)"
  ctr bash -c 'L=/opt/autoware/bevdet_vendor/lib/libbevdet_vendor.so; echo "cubin:"; cuobjdump --list-elf $L | sed "s/.*\\.\\(sm_[0-9a-z]*\\)\\..*/\\1/" | sort | uniq -c; echo "ptx:"; cuobjdump --list-ptx $L | sed "s/.*\\.\\(sm_[0-9a-z]*\\)\\..*/\\1/" | sort | uniq -c; cuobjdump --dump-ptx $L 2>/dev/null | grep -E "^\\.version|^\\.target" | sort | uniq -c'
} 2>&1 | tee "$OUT/env.txt"

# precision -> param file (the stock one has precision: fp16)
PARAM_ARG=""
if [ "$PRECISION" = fp32 ]; then
  ctr bash -c 'sed "s/precision: \"fp16\"/precision: \"fp32\"/" /opt/autoware/autoware_tensorrt_bevdet/share/autoware_tensorrt_bevdet/config/bevdet.param.yaml > /ws/bevdet.fp32.param.yaml; grep precision /ws/bevdet.fp32.param.yaml'
  PARAM_ARG="param_file:=/ws/bevdet.fp32.param.yaml"
fi

# --- 4. runs -------------------------------------------------------------------------------------------------------------------
ENGINE_BAK=""; ENGINE_OK=0
if [ "$FRESH" = 1 ] && [ -e "$ENGINE" ]; then ENGINE_BAK="$ENGINE.bak.$STAMP"; mv -f "$ENGINE" "$ENGINE_BAK"; say "existing engine moved to $ENGINE_BAK"; fi
RUN_ARGS=(); LOG_ARGS=(); fail=0
for i in $(seq 1 "$RUNS"); do
  say "run $i/$RUNS: starting the node (precision $PRECISION)"
  rm -f "$OUT/ws/logs/node.pid"
  ( ctr bash -c "cd /ws; date +%s.%N > logs/run$i.node_start; echo \$\$ > logs/node.pid; exec env ${NODE_ENV[*]:-} stdbuf -oL -eL ros2 launch autoware_tensorrt_bevdet tensorrt_bevdet.launch.xml $PARAM_ARG" > "$OUT/run$i.node.log" 2>&1 ) &
  NODE_PID=$!
  set +e
  ctr python3 /scripts/bevdet_synth_pub.py --sample-dir /sample --calib /sample/synthetic_6cam.json --out /ws/logs/run$i.jsonl \
      --frames "$FRAMES" --period "$PERIOD" 2>&1 | tee "$OUT/run$i.feeder.log"
  rc=${PIPESTATUS[0]}
  set -e
  [ "$rc" = 0 ] || { say "run $i: feeder exit $rc"; fail=1; }
  ctr bash -c 'kill -INT $(cat /ws/logs/node.pid)' || true
  wait "$NODE_PID" || true
  cp "$OUT/ws/logs/run$i.jsonl" "$OUT/run$i.jsonl" 2>/dev/null || true
  [ "$i" != 1 ] || { [ -s "$ENGINE" ] && ENGINE_OK=1; }
  RUN_ARGS+=(--run "$OUT/run$i.jsonl"); LOG_ARGS+=(--node-log "$OUT/run$i.node.log")
  if [ "$i" = 1 ]; then
    say "run 1: $(grep -c 'Could not find' "$OUT/run1.node.log" || true) engine build(s) in the node log; engine: $(ls -l --time-style=full-iso "$ENGINE" 2>/dev/null | awk '{print $5" B, "$6" "$7}')"
  fi
done

# --- 5. report -----------------------------------------------------------------------------------------------------------------
python3 -I "$SCRIPT_DIR/bevdet_smoke_report.py" --reference "$OUT/sample/synthetic_6cam.reference.json" "${RUN_ARGS[@]}" "${LOG_ARGS[@]}" \
  --json "$OUT/report.json" | tee "$OUT/report.txt"
say "results in $OUT (report.txt, report.json, run*.jsonl, run*.node.log)"
[ "$fail" = 0 ] || die "at least one run did not produce one output per frame"
