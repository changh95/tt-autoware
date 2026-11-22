#!/usr/bin/env bash
# bevdet_trt_prep.sh - the chip-free TensorRT passes of Phase 3c on the two real BEVDet bags (lane A): the as-deployed baseline (fp16 engine), its repeat, the 0.1 score threshold,
# the fp32 bracket, and the analysis of the recorded outputs. Everything runs the stock prebuilt node through replay_bevdet.sh (with its guard); nothing touches a TT server,
# the chip or tt-smi. Timing numbers of these runs are informative only (the owner's RViz container is up next to them, TTAW_SIM_ALLOW_OTHER_STACKS=1).
#
# USAGE   scripts/autoware/bevdet_trt_prep.sh run     [--root DIR] [--seqs "019 090"] [--only CELLS]    the replay matrix (default root $TTAW_HOME/logs/phase3c/trt_prep)
#         scripts/autoware/bevdet_trt_prep.sh analyze [--root DIR] [--seqs "019 090"]                  determinism, threshold subset, fp16 versus fp32 (writes DIR/analysis/)
# Cells per bag (directory names DIR/p<seq>_<cell>):  fp16_t0.2_r1  fp16_t0.2_r2  fp16_t0.1_r1  fp16_t0.1_r2  fp32_t0.1_r1
#   --only fp16_t0.2_r1,fp32_t0.1_r1   run only those cells. An existing cell directory is never overwritten (replay_bevdet.sh refuses a non-empty --out): the run skips it.
# The scripts are copied to $TTAW_HOME/tmp/p3c/frozen/<UTC>/ first (bash reads scripts lazily and the container mounts the directory), and the run uses that copy.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
MODE="${1:-}"; shift || true
ROOT="$TTAW_HOME/logs/phase3c/trt_prep"; SEQS="019 090"; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="${2:?}"; shift 2 ;;
    --seqs) SEQS="${2:?}"; shift 2 ;;
    --only) ONLY="${2:?}"; shift 2 ;;
    *) echo "bevdet_trt_prep.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
done
CELLS=(fp16_t0.2_r1 fp16_t0.2_r2 fp16_t0.1_r1 fp16_t0.1_r2 fp32_t0.1_r1)
cell_args() {   # cell -> replay_bevdet.sh options
  case "$1" in
    fp16_t0.2_r1|fp16_t0.2_r2) echo "--precision fp16 --score-threshold 0.2" ;;
    fp16_t0.1_r1|fp16_t0.1_r2) echo "--precision fp16 --score-threshold 0.1" ;;
    fp32_t0.1_r1) echo "--precision fp32 --score-threshold 0.1" ;;
    *) return 1 ;;
  esac
}

if [ "$MODE" = run ]; then
  FROZEN="$TTAW_HOME/tmp/p3c/frozen/$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$FROZEN/scripts" "$ROOT"
  cp -a "$SD" "$FROZEN/scripts/autoware" && cp -a "$SD/../env.sh" "$FROZEN/scripts/env.sh"
  rm -rf "$FROZEN/scripts/autoware/__pycache__"
  echo "frozen scripts: $FROZEN (sha256 of the tree: $(cd "$FROZEN/scripts/autoware" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1))" | tee -a "$ROOT/matrix.log"
  export TTAW_SIM_ALLOW_OTHER_STACKS=1
  for seq in $SEQS; do
    for cell in "${CELLS[@]}"; do
      if [ -n "$ONLY" ] && ! grep -qx "$cell" < <(tr ',' '\n' <<<"$ONLY"); then continue; fi
      out="$ROOT/p${seq}_${cell}"
      if [ -e "$out" ]; then echo "skip $out (exists)" | tee -a "$ROOT/matrix.log"; continue; fi
      read -r -a extra <<<"$(cell_args "$cell")"
      echo "=== $(date -u +%FT%TZ) p$seq $cell" | tee -a "$ROOT/matrix.log"
      "$FROZEN/scripts/autoware/replay_bevdet.sh" "$TTAW_HOME/data/bags/pandaset_${seq}_bevdet" --backend tensorrt "${extra[@]}" --out "$out" --label "$cell" >"$ROOT/p${seq}_${cell}.console" 2>&1
      rc=$?
      echo "    exit $rc; $(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print("accepted", m["accepted_attempt"], "scored attempts", m["scored_attempts"], "retries", m["retries"], m["discard_reasons"])' "$out/run_meta.json" 2>&1)" | tee -a "$ROOT/matrix.log"
    done
  done
  exit 0
fi

if [ "$MODE" = analyze ]; then
  A="$ROOT/analysis"; mkdir -p "$A"; G="$SD/bevdet_trt_guard.py"
  for seq in $SEQS; do
    p="$ROOT/p$seq"
    g() { python3 -I "$G" "$@"; }
    # per-run summaries (also in each run directory)
    for cell in "${CELLS[@]}"; do [ -d "${p}_$cell" ] && g summary --run "${p}_$cell" --json "$A/p${seq}_${cell}_summary.json" --md "$A/p${seq}_${cell}_summary.txt" >/dev/null; done
    # determinism: r2 against r1 (exact), at both thresholds
    for t in 0.2 0.1; do [ -d "${p}_fp16_t${t}_r2" ] && g compare --a "${p}_fp16_t${t}_r1" --b "${p}_fp16_t${t}_r2" --json "$A/p${seq}_det_fp16_t${t}.json" --md "$A/p${seq}_det_fp16_t${t}.txt" >/dev/null; done
    # the 0.2 list equals the >= 0.2 subset of the 0.1 run
    [ -d "${p}_fp16_t0.1_r1" ] && g compare --a "${p}_fp16_t0.2_r1" --b "${p}_fp16_t0.1_r1" --b-min-score 0.2 --json "$A/p${seq}_thr_subset_fp16_r1.json" --md "$A/p${seq}_thr_subset_fp16_r1.txt" >/dev/null
    # fp16 against fp32 (the precision effect on real frames), both at the 0.1 threshold; the baseline (A) is fp16, as deployed; also the band >= 0.2 only on both sides
    if [ -d "${p}_fp32_t0.1_r1" ]; then
      g compare --a "${p}_fp16_t0.1_r1" --b "${p}_fp32_t0.1_r1" --json "$A/p${seq}_fp16_vs_fp32_t0.1.json" --md "$A/p${seq}_fp16_vs_fp32_t0.1.txt" >/dev/null
      g compare --a "${p}_fp16_t0.1_r1" --b "${p}_fp32_t0.1_r1" --a-min-score 0.2 --b-min-score 0.2 --json "$A/p${seq}_fp16_vs_fp32_ge0.2.json" --md "$A/p${seq}_fp16_vs_fp32_ge0.2.txt" >/dev/null
      g compare --a "${p}_fp16_t0.1_r1" --b "${p}_fp32_t0.1_r1" --dist 1.0 --json "$A/p${seq}_fp16_vs_fp32_t0.1_d1.0.json" --md "$A/p${seq}_fp16_vs_fp32_t0.1_d1.0.txt" >/dev/null
    fi
  done
  ls "$A"
  exit 0
fi
echo "usage: bevdet_trt_prep.sh run|analyze [--root DIR] [--seqs \"019 090\"] [--only CELLS]" >&2
exit 2
