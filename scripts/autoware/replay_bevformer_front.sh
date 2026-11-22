#!/usr/bin/env bash
# replay_bevformer_front.sh - Phase 3d wave 2 (task trt-front): the TensorRT baseline cells of the PATCHED BEVFormer node (autoware_tensorrt_bevformer of aw_ws_tt, patch 0005, backend tensorrt)
# with ref_time_source=front_stamp (decisions L3 and L4 of docs/phase3/bevformer-decisions.md), the regression cells with the default ref_time_source (now) against the stock node, and their
# analysis. Everything runs through replay_bevformer.sh (--stack patched --ws-install-ro: the installed packages of the workspace are bound READ-ONLY in the container, the owner's simulator
# reads them); nothing touches a TT server, the chip or tt-smi. The engines (bevformer_small.engine fp16, bevformer_small_fp32.engine) must exist and are never rebuilt: their md5 go into
# every run's provenance.txt. Timing numbers are informative only while other jobs share the host (TTAW_SIM_ALLOW_OTHER_STACKS=1 is set, as in trt_prep).
#
# USAGE   scripts/autoware/replay_bevformer_front.sh run      [--root DIR] [--seqs "019 090"] [--only CELLS] [--wait-hold]    the replay matrix (default root $TTAW_HOME/logs/phase3d/trt_front)
#         scripts/autoware/replay_bevformer_front.sh analyze  [--root DIR] [--seqs "019 090"] [--stock DIR]                   tables, determinism, pairs, regression (writes ROOT/analysis/)
#         scripts/autoware/replay_bevformer_front.sh cardrule [--root DIR] [--seqs "019 090"] [--stock DIR]                  the card-rule comparison of bevformer_compare.sh (writes ROOT/analysis/cmpbf_p<seq>/)
#         scripts/autoware/replay_bevformer_front.sh install-hash OUT_PREFIX [--ws DIR]                                      sha256 of every file, link and directory of <ws>/install (safety listing)
#         scripts/autoware/replay_bevformer_front.sh linkcheck [--out FILE]                                                  ldd / readelf / nm of the prebuilt and the patched TensorRT path (no GPU container)
# Cells per bag (directory names ROOT/p<seq>_<cell>; every cell: score threshold 0.1, the patched node with backend tensorrt, guard on):
#   now_fp32_r1 now_fp32_r2        ref_time_source NOT passed (the node's default = now = stock timing), fp32 engine, rate 0.5: the REGRESSION cells against the stock cells of trt_prep and the
#                                  stock-timing contrast of the front_stamp cells
#   fs_fp32_r1 .. r3, fs_fp16_r1 .. r3   --ref-time-source front_stamp --node-param backend=tensorrt, rate 0.5 (all 15 sets are processed), 3 repeats per engine
#   fs_fp32_rt1 rt2, fs_fp16_rt1 rt2     the same at rate 1.0 (the 2 Hz of the bag: real time) for the rate row; ONE attempt each and no selection: the node loses the second key frame when its first
#                                        callback is longer than the period (docs/phase3/bevformer-baseline.md 7.3), so 14 or 15 outputs are both recorded (the guard is told 14: a run with 15 is
#                                        'not accepted' by it, which only means 'not the usual count'; the files are kept and the output count is in every table)
#   now_fp32_r3 fs_fp32_r4 now_fp32_r4 fs_fp32_r5   (run in this order, after the cells above, normally with --only) the alternating timing check: whether the longer host pre-processing of the
#                                  stock-timing cells (about 90 ms on bag 019) follows the timing source or the time of day / the load of the shared host
#   stock_fp32_r1 stock_fp32_r2    the STOCK prebuilt node of the image (--stack prebuilt, fp32, rate 0.5, threshold 0.1) run again now, next to the cells above: a control for the regression check, because the
#                                  stock cells of trt_prep were recorded in another hour of a shared host
#   --only now_fp32_r1,fs_fp16_r2   run only those cells; an existing cell directory is never overwritten (replay_bevformer.sh refuses a non-empty --out): the run skips it.
# Heavy (ros2 bag replays of 415 MB bags, the GPU): refuses to start while $TTAW_HOME/tmp/HOLD_HEAVY exists (exit 5); --wait-hold polls every 120 s up to 3 h.
# The scripts are copied to $TTAW_HOME/tmp/p3d/frozen/<UTC>/ first (bash reads scripts lazily and the container mounts the directory), and the run uses that copy.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
MODE="${1:-}"; shift || true
case "$MODE" in -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;; esac
ROOT="$TTAW_HOME/logs/phase3d/trt_front"; SEQS="019 090"; ONLY=""; WAIT=0; STOCK="$TTAW_HOME/logs/phase3d/trt_prep"; WSDIR="$TTAW_HOME/aw_ws_tt"; OUTF=""
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="${2:?}"; shift 2 ;;
    --seqs) SEQS="${2:?}"; shift 2 ;;
    --only) ONLY="${2:?}"; shift 2 ;;
    --stock) STOCK="${2:?}"; shift 2 ;;
    --ws) WSDIR="${2:?}"; shift 2 ;;
    --out) OUTF="${2:?}"; shift 2 ;;
    --wait-hold) WAIT=1; shift ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "replay_bevformer_front.sh: unknown option '$1'" >&2; exit 2 ;;
    *) POS+=("$1"); shift ;;
  esac
done
CELLS=(now_fp32_r1 now_fp32_r2 fs_fp32_r1 fs_fp32_r2 fs_fp32_r3 fs_fp16_r1 fs_fp16_r2 fs_fp16_r3 fs_fp32_rt1 fs_fp32_rt2 fs_fp16_rt1 fs_fp16_rt2
       now_fp32_r3 fs_fp32_r4 now_fp32_r4 fs_fp32_r5    # these four run alternately (stock timing, front_stamp, stock timing, front_stamp): the timing check of the addendum
       stock_fp32_r1 stock_fp32_r2)                       # the STOCK prebuilt node again, in the conditions of the cells above (control of the regression check)
cell_args() {   # cell -> replay_bevformer.sh options
  local base="--backend tensorrt --stack patched --ws-install-ro --score-threshold 0.1"
  case "$1" in
    now_fp32_r[1-9]) echo "$base --precision fp32 --rate 0.5 --max-attempts 20" ;;
    stock_fp32_r[1-9]) echo "--backend tensorrt --stack prebuilt --score-threshold 0.1 --precision fp32 --rate 0.5 --max-attempts 20" ;;
    fs_fp32_r[1-9]) echo "$base --precision fp32 --rate 0.5 --max-attempts 20 --ref-time-source front_stamp --node-param backend=tensorrt" ;;
    fs_fp16_r[1-9]) echo "$base --precision fp16 --rate 0.5 --max-attempts 20 --ref-time-source front_stamp --node-param backend=tensorrt" ;;
    fs_fp32_rt[1-9]) echo "$base --precision fp32 --rate 1.0 --expect 14 --max-attempts 1 --ref-time-source front_stamp --node-param backend=tensorrt" ;;
    fs_fp16_rt[1-9]) echo "$base --precision fp16 --rate 1.0 --expect 14 --max-attempts 1 --ref-time-source front_stamp --node-param backend=tensorrt" ;;
    *) return 1 ;;
  esac
}

if [ "$MODE" = install-hash ]; then
  PFX="${POS[0]:?usage: install-hash OUT_PREFIX [--ws DIR]}"
  ( cd "$WSDIR" && find install -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) >"$PFX.files.sha256"
  ( cd "$WSDIR" && find install -type l -printf '%p -> %l\n' | LC_ALL=C sort ) >"$PFX.links.txt"
  ( cd "$WSDIR" && find install -type d | LC_ALL=C sort ) >"$PFX.dirs.txt"
  echo "$(wc -l <"$PFX.files.sha256") files, $(wc -l <"$PFX.links.txt") links, $(wc -l <"$PFX.dirs.txt") directories of $WSDIR/install -> $PFX.{files.sha256,links.txt,dirs.txt}"
  exit 0
fi

if [ "$MODE" = run ]; then
  if [ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ]; then
    if [ "$WAIT" = 1 ]; then echo "HOLD_HEAVY present: waiting (120 s polls, up to 3 h)"; for _ in $(seq 1 90); do [ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] || break; sleep 120; done; fi
    [ ! -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] || { echo "replay_bevformer_front.sh: heavy work is held ($TTAW_HOME/tmp/HOLD_HEAVY exists)" >&2; exit 5; }
  fi
  [ -d "$WSDIR/install/autoware_tensorrt_bevformer" ] || { echo "replay_bevformer_front.sh: $WSDIR/install/autoware_tensorrt_bevformer is missing (overlay_sync.sh apply, then build_bevformer_node.sh --ws $WSDIR)" >&2; exit 2; }
  FROZEN="$TTAW_HOME/tmp/p3d/frozen/$(date -u +%Y%m%dT%H%M%SZ)_front"
  mkdir -p "$FROZEN/scripts" "$ROOT"
  cp -a "$SD" "$FROZEN/scripts/autoware" && cp -a "$SD/../env.sh" "$FROZEN/scripts/env.sh"
  rm -rf "$FROZEN/scripts/autoware/__pycache__"
  echo "frozen scripts: $FROZEN (sha256 of the tree: $(cd "$FROZEN/scripts/autoware" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1))" | tee -a "$ROOT/matrix.log"
  echo "engines: $(md5sum "$AUTOWARE_DATA/ml_models/tensorrt_bevformer/bevformer_small.engine" "$AUTOWARE_DATA/ml_models/tensorrt_bevformer/bevformer_small_fp32.engine" | awk '{print $1, $2}' | sed "s#$AUTOWARE_DATA/ml_models/tensorrt_bevformer/##" | paste -sd';' -)" | tee -a "$ROOT/matrix.log"
  export TTAW_SIM_ALLOW_OTHER_STACKS=1
  for seq in $SEQS; do
    for cell in "${CELLS[@]}"; do
      if [ -n "$ONLY" ] && ! grep -qx "$cell" < <(tr ',' '\n' <<<"$ONLY"); then continue; fi
      out="$ROOT/p${seq}_${cell}"
      if [ -e "$out" ]; then echo "skip $out (exists)" | tee -a "$ROOT/matrix.log"; continue; fi
      read -r -a extra <<<"$(cell_args "$cell")"
      echo "=== $(date -u +%FT%TZ) p$seq $cell  load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$ROOT/matrix.log"
      "$FROZEN/scripts/autoware/replay_bevformer.sh" "$TTAW_HOME/data/bags/pandaset_${seq}_bevformer" "${extra[@]}" --out "$out" --label "$cell" >"$ROOT/p${seq}_${cell}.console" 2>&1
      rc=$?
      echo "    exit $rc; $(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print("accepted", m["accepted_attempt"], "scored attempts", m["scored_attempts"], "retries", m["retries"], m["discard_reasons"], "node_params", m.get("node_params"))' "$out/run_meta.json" 2>&1)" | tee -a "$ROOT/matrix.log"
    done
  done
  exit 0
fi

if [ "$MODE" = linkcheck ]; then
  # what the patched TensorRT path links against, next to the prebuilt one: NEEDED entries (readelf -d), resolved libraries (ldd), the CUDA / TensorRT symbols each library imports (nm -D)
  [ -d "$WSDIR/install/autoware_tensorrt_bevformer" ] || { echo "replay_bevformer_front.sh: no patched package in $WSDIR" >&2; exit 2; }
  OUTF="${OUTF:-$ROOT/linkcheck.txt}"; mkdir -p "$(dirname "$OUTF")"
  W="$(mktemp -d "$TTAW_HOME/tmp/p3d/linkcheck.XXXXXX")"; trap 'rm -rf "$W"' EXIT
  cat >"$W/inner.sh" <<'INNER'
set -u
OLD=/opt/autoware/autoware_tensorrt_bevformer; NEW=/ws/install/autoware_tensorrt_bevformer
echo "prebuilt prefix: $OLD"; echo "patched prefix:  $NEW  (ros2 pkg prefix says: $(ros2 pkg prefix autoware_tensorrt_bevformer 2>&1 | tail -1))"
fail=0
for f in lib/libautoware_tensorrt_bevformer.so lib/libtensorrt_ops.so lib/autoware_tensorrt_bevformer/autoware_tensorrt_bevformer_node; do
  echo; echo "=== $f"
  for w in OLD NEW; do
    p="${!w}/$f"
    readelf -d "$p" 2>/dev/null | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort >"/work/$w.needed"
    ldd "$p" 2>&1 | sed 's/ (0x[0-9a-f]*)//' | awk '{print $1, $2, $3}' | sed "s#${!w}#<PKG>#g" | sort >"/work/$w.ldd"
    nm -D --undefined-only "$p" 2>/dev/null | awk '{print $2}' | sed 's/@.*//' | grep -iE 'cuda|nvinfer|nvonnx|createInfer|cublas|cudnn' | sort -u >"/work/$w.gpusyms"
    echo "  $w: $(wc -l <"/work/$w.needed") NEEDED, $(wc -l <"/work/$w.ldd") ldd lines, $(wc -l <"/work/$w.gpusyms") CUDA/TensorRT symbols imported; not found by ldd: $(grep -c 'not found' "/work/$w.ldd")"
  done
  for k in needed ldd gpusyms; do
    if diff "/work/OLD.$k" "/work/NEW.$k" >/work/d.txt; then echo "  SAME $k"; else echo "  DIFFERENT $k  (< prebuilt, > patched):"; sed 's/^/    /' /work/d.txt | head -30; fi
  done
done
echo; echo "=== NEEDED of the patched component library, in full"; readelf -d "$NEW/lib/libautoware_tensorrt_bevformer.so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/  \1/p'
echo; echo "=== the libraries that appear in the patched library's NEEDED list and not in the prebuilt one (the tt backend's additions)"
readelf -d "$OLD/lib/libautoware_tensorrt_bevformer.so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort >/work/o.n; readelf -d "$NEW/lib/libautoware_tensorrt_bevformer.so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort >/work/n.n
comm -13 /work/o.n /work/n.n | sed 's/^/  + /'; comm -23 /work/o.n /work/n.n | sed 's/^/  - /'
echo; echo "=== sha256 and sizes"; sha256sum "$OLD"/lib/*.so "$OLD"/lib/autoware_tensorrt_bevformer/* "$NEW"/lib/*.so "$NEW"/lib/autoware_tensorrt_bevformer/* | sed "s#$OLD#<prebuilt>#; s#$NEW#<patched>#"
INNER
  mkdir -p "$TTAW_HOME/tmp/p3d/emptyws"
  { TTAW_AW_QUIET=1 "$SD/run.sh" --no-gpu --rm --name ttaw-p3d-linkcheck --ws "$WSDIR" -v "$WSDIR/install:/ws/install:ro" -e CUDA_VISIBLE_DEVICES= -v "$W:/work" -- bash /work/inner.sh </dev/null; } 2>&1 | tee "$OUTF"
  exit "${PIPESTATUS[0]}"
fi

if [ "$MODE" = cardrule ]; then
  # the card-rule comparison (bevformer_compare.sh, compare_bevformer.py): per bag one comparison of the stock cells of trt_prep (S1, S2), the stock node run again in this task (T1, T2), the patched node with the default timing (N1, N2), the front_stamp fp32
  # repeats (F1..F5) and the front_stamp fp16 repeats (H1..H3); NOISE pairs are same-engine repeats, CROSS pairs the object of the comparison. Output ROOT/analysis/cmpbf_p<seq>/
  for seq in $SEQS; do
    args=(); pairs=(); labels=" "
    add() { if [ -f "$2/replay_bag/metadata.yaml" ]; then args+=(--run "$1=$2"); labels="$labels$1 "; fi; }
    add S1 "$STOCK/p${seq}_fp32_t0.1_r1"; add S2 "$STOCK/p${seq}_fp32_t0.1_r2"; add T1 "$ROOT/p${seq}_stock_fp32_r1"; add T2 "$ROOT/p${seq}_stock_fp32_r2"
    for k in 1 2 3 4; do add "N$k" "$ROOT/p${seq}_now_fp32_r$k"; done
    for k in 1 2 3 4 5; do add "F$k" "$ROOT/p${seq}_fs_fp32_r$k"; done
    for k in 1 2 3; do add "H$k" "$ROOT/p${seq}_fs_fp16_r$k"; done
    have() { case "$labels" in *" $1 "*) return 0 ;; esac; return 1; }
    pair() { local b="${1%%:*}" r="${1#*:}"; r="${r%%:*}"; if have "$b" && have "$r"; then pairs+=(--pair "$1"); fi; }
    pair S2:S1:noise; pair N2:N1:noise; pair N3:N1:noise; pair N4:N3:noise; pair F2:F1:noise; pair F3:F1:noise; pair F3:F2:noise; pair F4:F1:noise; pair F5:F1:noise; pair H2:H1:noise; pair H3:H1:noise
    pair T2:T1:noise; pair N1:S1:cross; pair N1:S2:cross; pair N2:S1:cross; pair N2:S2:cross; pair N3:T1:cross; pair N3:T2:cross; pair N4:T1:cross; pair N4:T2:cross; pair F1:N1:cross; pair F1:S1:cross; pair H1:F1:cross; pair H2:F2:cross; pair H3:F3:cross
    mkdir -p "$ROOT/analysis"
    "$SD/bevformer_compare.sh" --out "$ROOT/analysis/cmpbf_p$seq" --name "ttaw-p3d-compare$seq" "${args[@]}" "${pairs[@]}" >"$ROOT/analysis/cmpbf_p$seq.console" 2>&1
    echo "bag $seq: exit $? -> $ROOT/analysis/cmpbf_p$seq/compare.md"
  done
  exit 0
fi

if [ "$MODE" = analyze ]; then
  A="$ROOT/analysis"; mkdir -p "$A"
  python3 -I "$SD/replay_bevformer_front_analysis.py" --root "$ROOT" --seqs "$SEQS" --stock "$STOCK" --guard "$SD/bevformer_trt_guard.py" --out "$A"
  exit $?
fi
echo "usage: replay_bevformer_front.sh run|analyze|cardrule|install-hash|linkcheck [--root DIR] [--seqs \"019 090\"] [--only CELLS] [--wait-hold] [--stock DIR] [--ws DIR] [--out FILE]" >&2
exit 2
