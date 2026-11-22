#!/usr/bin/env bash
# bevformer_trt_prep.sh - the chip-free TensorRT passes of Phase 3d on the two real BEVFormer bags (lane A): the fp16 engine (the node's default) and the fp32 engine (the gating
# baseline), two repeats each, at the node's own score threshold 0.2 and at the accuracy threshold 0.1, and the analysis of the recorded outputs. Everything runs the stock prebuilt node
# through replay_bevformer.sh (with its guard); nothing touches a TT server, the chip or tt-smi. The ONNX is the RECONSTRUCTION of bevformer_export_onnx.sh; the engines must exist
# (bevformer_trt_smoke.sh builds them). Timing numbers are informative only when other containers (the owner's RViz) run next to them (TTAW_SIM_ALLOW_OTHER_STACKS=1).
#
# USAGE   scripts/autoware/bevformer_trt_prep.sh run     [--root DIR] [--seqs "019 090"] [--only CELLS]     the replay matrix (default root $TTAW_HOME/logs/phase3d/trt_prep)
#         scripts/autoware/bevformer_trt_prep.sh analyze [--root DIR] [--seqs "019 090"]                   determinism, threshold subset, fp16 versus fp32 (writes ROOT/analysis/)
# Cells per bag (directory names ROOT/p<seq>_<cell>):
#   the baseline pass, replay rate 0.5 (every one of the 15 sets is processed; see below):
#         fp32_t0.2_r1 fp32_t0.2_r2 fp32_t0.1_r1 fp32_t0.1_r2 fp16_t0.2_r1 fp16_t0.2_r2 fp16_t0.1_r1 fp16_t0.1_r2
#   the real-time pass, replay rate 1.0 (the 2 Hz of the bag): fp32_t0.2_rt1 fp16_t0.2_rt1  (expect 14 outputs, see below)
#   the clock-rate check, replay rate 0.5 with the player's /clock at 1000 Hz instead of 100: fp32_t0.1_c1000_r1 fp32_t0.1_c1000_r2 fp16_t0.1_c1000_r1 fp16_t0.1_c1000_r2
# WHY RATE 0.5 FOR THE BASELINE. At rate 1.0 the FIRST callback of the stock node takes 540 to 660 ms (first TensorRT enqueue, first-frame host work), longer than the 500 ms period,
# and the next set is lost: 14 outputs instead of 15 in 10 of 10 attempts (docs/phase3/bevformer-baseline.md). A baseline that skips key frame 2 cannot be compared frame by frame
# with a backend that does not, and its temporal history has a gap. At rate 0.5 the period is 1 s wall and all 15 sets are processed; the sim-time geometry is the same (the player
# scales the clock with the rate). The real-time cells keep the 14-output behaviour on record.
#   --only fp16_t0.2_r1,fp32_t0.1_r1   run only those cells. An existing cell directory is never overwritten (replay_bevformer.sh refuses a non-empty --out): the run skips it.
# Heavy (ros2 bag replays of 415 MB bags, a GPU): refuses to start while $TTAW_HOME/tmp/HOLD_HEAVY exists (exit 5); --wait-hold polls every 120 s up to 3 h.
# The scripts are copied to $TTAW_HOME/tmp/p3d/frozen/<UTC>/ first (bash reads scripts lazily and the container mounts the directory), and the run uses that copy.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
MODE="${1:-}"; shift || true
ROOT="$TTAW_HOME/logs/phase3d/trt_prep"; SEQS="019 090"; ONLY=""; WAIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT="${2:?}"; shift 2 ;;
    --seqs) SEQS="${2:?}"; shift 2 ;;
    --only) ONLY="${2:?}"; shift 2 ;;
    --wait-hold) WAIT=1; shift ;;
    *) echo "bevformer_trt_prep.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
done
CELLS=(fp32_t0.2_r1 fp32_t0.2_r2 fp32_t0.1_r1 fp32_t0.1_r2 fp16_t0.2_r1 fp16_t0.2_r2 fp16_t0.1_r1 fp16_t0.1_r2 fp32_t0.2_rt1 fp16_t0.2_rt1 fp32_t0.1_c1000_r1 fp32_t0.1_c1000_r2 fp16_t0.1_c1000_r1 fp16_t0.1_c1000_r2)
cell_args() {   # cell -> replay_bevformer.sh options (the stock defect guard allows 20 attempts for every cell: counted in retries.json)
  case "$1" in
    fp16_t0.2_r[1-9]) echo "--precision fp16 --score-threshold 0.2 --rate 0.5 --max-attempts 20" ;;
    fp16_t0.1_r[1-9]) echo "--precision fp16 --score-threshold 0.1 --rate 0.5 --max-attempts 20" ;;
    fp32_t0.2_r[1-9]) echo "--precision fp32 --score-threshold 0.2 --rate 0.5 --max-attempts 20" ;;
    fp32_t0.1_r[1-9]) echo "--precision fp32 --score-threshold 0.1 --rate 0.5 --max-attempts 20" ;;
    fp32_t0.2_rt[1-9]) echo "--precision fp32 --score-threshold 0.2 --rate 1.0 --expect 14 --max-attempts 20" ;;
    fp16_t0.2_rt[1-9]) echo "--precision fp16 --score-threshold 0.2 --rate 1.0 --expect 14 --max-attempts 20" ;;
    fp32_t0.1_c1000_r[1-9]) echo "--precision fp32 --score-threshold 0.1 --rate 0.5 --clock-hz 1000 --max-attempts 20" ;;
    fp16_t0.1_c1000_r[1-9]) echo "--precision fp16 --score-threshold 0.1 --rate 0.5 --clock-hz 1000 --max-attempts 20" ;;
    *) return 1 ;;
  esac
}

if [ "$MODE" = run ]; then
  if [ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ]; then
    if [ "$WAIT" = 1 ]; then echo "HOLD_HEAVY present: waiting (120 s polls, up to 3 h)"; for _ in $(seq 1 90); do [ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] || break; sleep 120; done; fi
    [ ! -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] || { echo "bevformer_trt_prep.sh: heavy work is held ($TTAW_HOME/tmp/HOLD_HEAVY exists)" >&2; exit 5; }
  fi
  FROZEN="$TTAW_HOME/tmp/p3d/frozen/$(date -u +%Y%m%dT%H%M%SZ)"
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
      "$FROZEN/scripts/autoware/replay_bevformer.sh" "$TTAW_HOME/data/bags/pandaset_${seq}_bevformer" --backend tensorrt "${extra[@]}" --out "$out" --label "$cell" >"$ROOT/p${seq}_${cell}.console" 2>&1
      rc=$?
      echo "    exit $rc; $(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print("accepted", m["accepted_attempt"], "scored attempts", m["scored_attempts"], "retries", m["retries"], m["discard_reasons"])' "$out/run_meta.json" 2>&1)" | tee -a "$ROOT/matrix.log"
    done
  done
  exit 0
fi

if [ "$MODE" = analyze ]; then
  A="$ROOT/analysis"; mkdir -p "$A"; G="$SD/bevformer_trt_guard.py"
  g() { python3 -I "$G" "$@"; }
  for seq in $SEQS; do
    p="$ROOT/p$seq"
    for cell in "${CELLS[@]}"; do [ -d "${p}_$cell/replay_bag" ] && g summary --run "${p}_$cell" --json "$A/p${seq}_${cell}_summary.json" --md "$A/p${seq}_${cell}_summary.txt" >/dev/null; done
    # determinism: r2 against r1 (exact), per precision and threshold
    for prec in fp32 fp16; do for t in 0.2 0.1; do
      [ -d "${p}_${prec}_t${t}_r2" ] && g compare --a "${p}_${prec}_t${t}_r1" --b "${p}_${prec}_t${t}_r2" --json "$A/p${seq}_det_${prec}_t${t}.json" --md "$A/p${seq}_det_${prec}_t${t}.txt" >/dev/null
    done; done
    # the 0.2 list equals the >= 0.2 subset of the 0.1 run
    for prec in fp32 fp16; do
      [ -d "${p}_${prec}_t0.1_r1" ] && [ -d "${p}_${prec}_t0.2_r1" ] && g compare --a "${p}_${prec}_t0.2_r1" --b "${p}_${prec}_t0.1_r1" --b-min-score 0.2 --json "$A/p${seq}_thr_subset_${prec}_r1.json" --md "$A/p${seq}_thr_subset_${prec}_r1.txt" >/dev/null
    done
    # fp16 against fp32 (the precision effect on real frames): baseline A = fp32 (the gating baseline), at 0.1, the band >= 0.2 on both sides, and with a 1.0 m radius
    if [ -d "${p}_fp32_t0.1_r1" ] && [ -d "${p}_fp16_t0.1_r1" ]; then
      g compare --a "${p}_fp32_t0.1_r1" --b "${p}_fp16_t0.1_r1" --json "$A/p${seq}_fp16_vs_fp32_t0.1.json" --md "$A/p${seq}_fp16_vs_fp32_t0.1.txt" >/dev/null
      g compare --a "${p}_fp32_t0.1_r1" --b "${p}_fp16_t0.1_r1" --a-min-score 0.2 --b-min-score 0.2 --json "$A/p${seq}_fp16_vs_fp32_ge0.2.json" --md "$A/p${seq}_fp16_vs_fp32_ge0.2.txt" >/dev/null
      g compare --a "${p}_fp32_t0.1_r1" --b "${p}_fp16_t0.1_r1" --dist 1.0 --json "$A/p${seq}_fp16_vs_fp32_t0.1_d1.0.json" --md "$A/p${seq}_fp16_vs_fp32_t0.1_d1.0.txt" >/dev/null
      g compare --a "${p}_fp32_t0.1_r1" --b "${p}_fp16_t0.1_r1" --any-class --json "$A/p${seq}_fp16_vs_fp32_t0.1_anyclass.json" --md "$A/p${seq}_fp16_vs_fp32_t0.1_anyclass.txt" >/dev/null
    fi
    # the clock-rate check: two repeats with the player's /clock at 1000 Hz (smaller jitter of the node's reference time) against each other, and the real-time cells against the baseline r1
    for prec in fp32 fp16; do
      [ -d "${p}_${prec}_t0.1_c1000_r2/replay_bag" ] && g compare --a "${p}_${prec}_t0.1_c1000_r1" --b "${p}_${prec}_t0.1_c1000_r2" --json "$A/p${seq}_det_${prec}_t0.1_c1000.json" --md "$A/p${seq}_det_${prec}_t0.1_c1000.txt" >/dev/null
    done
    [ -d "${p}_fp32_t0.1_c1000_r1/replay_bag" ] && [ -d "${p}_fp16_t0.1_c1000_r1/replay_bag" ] && g compare --a "${p}_fp32_t0.1_c1000_r1" --b "${p}_fp16_t0.1_c1000_r1" --json "$A/p${seq}_fp16_vs_fp32_t0.1_c1000.json" --md "$A/p${seq}_fp16_vs_fp32_t0.1_c1000.txt" >/dev/null
    for prec in fp32 fp16; do
      [ -d "${p}_${prec}_t0.2_rt1/replay_bag" ] && g compare --a "${p}_${prec}_t0.2_r1" --b "${p}_${prec}_t0.2_rt1" --json "$A/p${seq}_rt1_vs_r0.5_${prec}_t0.2.json" --md "$A/p${seq}_rt1_vs_r0.5_${prec}_t0.2.txt" >/dev/null
    done
    # fp32 repeats against each other (the B32 noise floor candidates) at 0.1
    [ -d "${p}_fp32_t0.1_r2" ] && g compare --a "${p}_fp32_t0.1_r1" --b "${p}_fp32_t0.1_r2" --dist 0.5 --json "$A/p${seq}_fp32_r2_vs_r1_d0.5.json" --md "$A/p${seq}_fp32_r2_vs_r1_d0.5.txt" >/dev/null
  done
  python3 -I - "$ROOT" "$SEQS" <<'PY'
import glob, json, os, sys
root, seqs = sys.argv[1], sys.argv[2].split()
A = os.path.join(root, "analysis")
def jl(p):
    try: return json.load(open(p))
    except Exception: return None
tsv = ["bag\tcell\tprecision\tthreshold\taccepted_attempt\tscored_attempts\tretries\tdiscard_reasons\tmessages\tobjects_total\tobjects_per_frame\tcallback_ms_p50\tcallback_ms_max\tcallbacks_over_500ms\ttrt_ms_after_first_p50"]
md = []
for seq in seqs:
    for c in sorted(glob.glob(os.path.join(root, "p%s_fp*_t0.*" % seq))):
        if not os.path.isdir(c): continue
        cell = os.path.basename(c)[len("p%s_" % seq):]
        m = jl(os.path.join(c, "run_meta.json")) or {}
        s = jl(os.path.join(c, "summary.json")) or {}
        prec, thr = cell.split("_")[0], cell.split("_")[1][1:]
        tsv.append("\t".join(str(x) for x in (seq, cell, prec, thr, m.get("accepted_attempt"), m.get("scored_attempts"), m.get("retries"), m.get("discard_reasons"), s.get("messages"), s.get("objects_total"),
                  s.get("objects_per_frame"), (s.get("callback_ms_all") or {}).get("p50"), (s.get("callback_ms_all") or {}).get("max"), s.get("callbacks_over_period_500ms"), (s.get("trt_ms_after_first") or {}).get("p50"))))
    md.append("### bag %s" % seq)
    md.append("| pair (B vs A) | frames paired | identical (ordered / any order) | objects only in A / only in B | recall / precision (0.5 m, same label) | centre err p50 / max (m) | score err p50 / max |")
    md.append("| --- | --- | --- | --- | --- | --- | --- |")
    for f in sorted(glob.glob(os.path.join(A, "p%s_*.json" % seq))):
        if "_summary" in f: continue
        r = jl(f)
        if not r or "frames_paired" not in r: continue
        b = r["bands"]["all"]; pe = r["pair_errors"]
        md.append("| %s | %d | %d / %d | %d / %d | %s / %s | %s / %s | %s / %s |" % (os.path.basename(f)[:-5], r["frames_paired"], r["frames_identical_ordered"], r["frames_identical_as_multiset"], r["objects_only_in_a"], r["objects_only_in_b"],
              ("%.4f" % b["recall"]) if b["recall"] is not None else "-", ("%.4f" % b["precision"]) if b["precision"] is not None else "-",
              (pe.get("centre_xy_m") or {}).get("p50"), (pe.get("centre_xy_m") or {}).get("max"), (pe.get("score") or {}).get("p50"), (pe.get("score") or {}).get("max")))
    md.append("")
open(os.path.join(A, "runs.tsv"), "w").write("\n".join(tsv) + "\n")
open(os.path.join(A, "pairs.md"), "w").write("\n".join(md) + "\n")
print("\n".join(tsv)); print(); print("\n".join(md))
PY
  exit 0
fi
echo "usage: bevformer_trt_prep.sh run|analyze [--root DIR] [--seqs \"019 090\"] [--only CELLS] [--wait-hold]" >&2
exit 2
