#!/usr/bin/env bash
# bevdet_trt_prep.sh - the chip-free TensorRT passes of Phase 3c on the two real BEVDet bags (lane A): the as-deployed baseline (fp16 engine), its repeat, the 0.1 score threshold,
# the fp32 bracket, and the analysis of the recorded outputs. Everything runs the stock prebuilt node through replay_bevdet.sh (with its guard); nothing touches a TT server,
# the chip or tt-smi. Timing numbers of these runs are informative only (the owner's RViz container is up next to them, TTAW_SIM_ALLOW_OTHER_STACKS=1).
#
# USAGE   scripts/autoware/bevdet_trt_prep.sh analyze-b32 [--root $TTAW_HOME/logs/phase3c/trt_prep_b32] [--seqs "019 090"]   the B32 floor (pairwise agreement of the accepted fp32 repeats; writes ROOT/analysis/b32_floor.{json,md}, b32_runs.tsv)
#         scripts/autoware/bevdet_trt_prep.sh run     [--root DIR] [--seqs "019 090"] [--only CELLS]    the replay matrix (default root $TTAW_HOME/logs/phase3c/trt_prep)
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
# Cells of the B32 floor (Phase 3c, task T; bevdet-baseline.md "TRT fp32 repeats (B32 floor)"): the repeats of the fp32 engine (gating baseline B32) at the accuracy threshold 0.1 and one run at 0.2.
# They are listed last and are NOT run by default: run them with  --only fp32_t0.1_r2,fp32_t0.1_r3,fp32_t0.1_r4,fp32_t0.2_r1  and  --root $TTAW_HOME/logs/phase3c/trt_prep_b32  (r1 of the fp32 engine is lane A's run
# in trt_prep: the b32 root holds a symlink p<seq>_fp32_t0.1_r1 to it; created by the run mode when missing). The fp32 cells allow 20 attempts (the stock defect hits fp32 too).
CELLS=(fp16_t0.2_r1 fp16_t0.2_r2 fp16_t0.1_r1 fp16_t0.1_r2 fp32_t0.1_r1)
B32_CELLS=(fp32_t0.1_r2 fp32_t0.1_r3 fp32_t0.1_r4 fp32_t0.2_r1)
cell_args() {   # cell -> replay_bevdet.sh options
  case "$1" in
    fp16_t0.2_r1|fp16_t0.2_r2) echo "--precision fp16 --score-threshold 0.2" ;;
    fp16_t0.1_r1|fp16_t0.1_r2) echo "--precision fp16 --score-threshold 0.1" ;;
    fp32_t0.1_r1) echo "--precision fp32 --score-threshold 0.1" ;;
    fp32_t0.1_r[2-9]) echo "--precision fp32 --score-threshold 0.1 --max-attempts 20" ;;
    fp32_t0.2_r[1-9]) echo "--precision fp32 --score-threshold 0.2 --max-attempts 20" ;;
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
  LANE_A="$TTAW_HOME/logs/phase3c/trt_prep"
  for seq in $SEQS; do
    # B32 floor: r1 of the fp32 engine is lane A's accepted run (symlink, never copied or rewritten)
    if [ -n "$ONLY" ] && [ "$(readlink -f "$ROOT")" != "$(readlink -f "$LANE_A")" ] && [ -d "$LANE_A/p${seq}_fp32_t0.1_r1" ] && [ ! -e "$ROOT/p${seq}_fp32_t0.1_r1" ] \
       && grep -q fp32_t0 <<<"$ONLY"; then ln -s "$LANE_A/p${seq}_fp32_t0.1_r1" "$ROOT/p${seq}_fp32_t0.1_r1"; fi
    for cell in "${CELLS[@]}" "${B32_CELLS[@]}"; do
      [ -n "$ONLY" ] || { case " ${B32_CELLS[*]} " in *" $cell "*) continue ;; esac; }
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
if [ "$MODE" = analyze-b32 ]; then
  # The B32 floor: pairwise agreement among the accepted fp32 runs at threshold 0.1 (r1 = lane A's run via the symlink; r2.. = the new ones) and the 0.2 run against the >= 0.2 subset of r1.
  # Writes ROOT/analysis/{p<seq>_pair_*.json, cd_p<seq>/ (compare_detections.py --profile bevdet via bevdet_compare.sh), b32_floor.json, b32_floor.md, b32_runs.tsv}.
  A="$ROOT/analysis"; mkdir -p "$A"; G="$SD/bevdet_trt_guard.py"
  for seq in $SEQS; do
    p="$ROOT/p$seq"; runs=(); for r in 1 2 3 4 5 6 7 8 9; do [ -d "${p}_fp32_t0.1_r$r/replay_bag" ] && runs+=("$r"); done
    [ "${#runs[@]}" -ge 2 ] || { echo "p$seq: fewer than two fp32 t0.1 runs" >&2; continue; }
    for r in "${runs[@]}"; do python3 -I "$G" summary --run "${p}_fp32_t0.1_r$r" --json "$A/p${seq}_fp32_t0.1_r${r}_summary.json" --md "$A/p${seq}_fp32_t0.1_r${r}_summary.txt" >/dev/null; done
    [ -d "${p}_fp32_t0.2_r1/replay_bag" ] && python3 -I "$G" summary --run "${p}_fp32_t0.2_r1" --json "$A/p${seq}_fp32_t0.2_r1_summary.json" --md "$A/p${seq}_fp32_t0.2_r1_summary.txt" >/dev/null
    for ((i = 0; i < ${#runs[@]}; i++)); do for ((j = i + 1; j < ${#runs[@]}; j++)); do
      a="${runs[$i]}"; b="${runs[$j]}"
      for d in 0.5 1.0; do python3 -I "$G" compare --a "${p}_fp32_t0.1_r$a" --b "${p}_fp32_t0.1_r$b" --dist "$d" --json "$A/p${seq}_pair_r${b}_vs_r${a}_d$d.json" --md "$A/p${seq}_pair_r${b}_vs_r${a}_d$d.txt" >/dev/null; done
    done; done
    [ -d "${p}_fp32_t0.2_r1/replay_bag" ] && python3 -I "$G" compare --a "${p}_fp32_t0.2_r1" --b "${p}_fp32_t0.1_r1" --b-min-score 0.2 --json "$A/p${seq}_thr_subset_fp32_r1.json" --md "$A/p${seq}_thr_subset_fp32_r1.txt" >/dev/null
    # the card-rule comparison (profile bevdet): all pairs of the accepted t0.1 runs, noise kind; the baseline A of a pair is the earlier run
    cargs=(); pargs=(); for r in "${runs[@]}"; do cargs+=(--run "r$r=${p}_fp32_t0.1_r$r"); done
    for ((i = 0; i < ${#runs[@]}; i++)); do for ((j = i + 1; j < ${#runs[@]}; j++)); do pargs+=(--pair "r${runs[$j]}:r${runs[$i]}:noise"); done; done
    if [ -d "${p}_fp32_t0.2_r1/replay_bag" ]; then cargs+=(--run "t02=${p}_fp32_t0.2_r1"); pargs+=(--pair "t02:r1:other"); fi
    [ -e "$A/cd_p$seq" ] && [ -n "$(ls -A "$A/cd_p$seq" 2>/dev/null)" ] && { echo "skip $A/cd_p$seq (exists)"; continue; }
    "$SD/bevdet_compare.sh" --out "$A/cd_p$seq" --name "ttaw-p3c-compare" "${cargs[@]}" "${pargs[@]}" >"$A/cd_p$seq.console" 2>&1 || echo "bevdet_compare.sh failed for p$seq (see $A/cd_p$seq.console)" >&2
  done
  python3 -I - "$ROOT" "$SEQS" <<'PY'
import glob, json, os, re, sys
root, seqs = sys.argv[1], sys.argv[2].split()
A = os.path.join(root, "analysis")
def jl(p):
    try: return json.load(open(p))
    except Exception: return None
out = {"root": root, "bags": {}}
tsv = ["bag\tcell\tprecision\tthreshold\taccepted_attempt\tscored_attempts\tretries\tobjects_per_frame_p50\tobjects_total\trun_dir"]
md = []
for seq in seqs:
    cells = sorted(glob.glob(os.path.join(root, "p%s_fp32_t0.*_r[0-9]" % seq)))
    bag = {"runs": {}, "pairs": []}
    for c in cells:
        cell = os.path.basename(c)[len("p%s_" % seq):]
        m = jl(os.path.join(c, "run_meta.json")) or {}
        rt = jl(os.path.join(c, "retries.json")) or {}
        sm = jl(os.path.join(c, "summary.json")) or {}
        opf = None
        for a in rt.get("attempts", []):
            if a.get("accepted"): opf = a.get("objects_per_frame")
        srt = sorted(opf or [])
        p50 = srt[len(srt)//2] if srt else None
        row = {"run_dir": os.path.realpath(c), "link": c, "accepted_attempt": m.get("accepted_attempt"), "scored_attempts": m.get("scored_attempts"), "retries": m.get("retries"), "discard_reasons": m.get("discard_reasons"),
               "objects_per_frame": opf, "objects_total": sum(opf) if opf else None, "objects_per_frame_p50": p50}
        bag["runs"][cell] = row
        thr = "0.1" if "t0.1" in cell else "0.2"
        tsv.append("\t".join(str(x) for x in (seq, cell, "fp32", thr, row["accepted_attempt"], row["scored_attempts"], row["retries"], p50, row["objects_total"], c)))
    # pairs from the guard compare (dist 0.5 and 1.0) and from compare_detections (card rule)
    cd = jl(os.path.join(A, "cd_p%s" % seq, "compare.json")) or {"comparisons": []}
    cdm = {x["name"]: x for x in cd["comparisons"]}
    for f in sorted(glob.glob(os.path.join(A, "p%s_pair_r*_vs_r*_d0.5.json" % seq))):
        mm = re.search(r"_pair_r(\d+)_vs_r(\d+)_d0\.5\.json", f); b, a = mm.group(1), mm.group(2)
        g5 = jl(f); g10 = jl(f.replace("_d0.5.json", "_d1.0.json"))
        c = cdm.get("r%s vs r%s" % (b, a)) or {}
        card = c.get("card_rule_by_distance_m", {})
        mbd = c.get("match_by_distance_m", {})
        err = c.get("errors_matched_pairs_ge0.2", {})
        errall = c.get("errors_matched_pairs_all", {})
        row = {"pair": "r%s vs r%s" % (b, a), "frames_paired": g5["frames_paired"],
               "identical_ordered_frames": g5["frames_identical_ordered"], "identical_any_order_frames": g5["frames_identical_as_multiset"], "identical_all_any_order": g5["identical_all_frames_any_order"],
               "identical_all_ordered": g5["identical_all_frames"], "counts_equal_frames": g5["frames_counts_equal"], "objects_only_in_a": g5["objects_only_in_a"], "objects_only_in_b": g5["objects_only_in_b"],
               "a_objects": g5["bands"]["all"]["a_objects"], "b_objects": g5["bands"]["all"]["b_objects"], "max_abs_field_diff_sorted": g5.get("max_abs_field_diff_sorted_equal_counts"),
               "guard_bands_d0.5": g5["bands"], "guard_bands_d1.0": g10["bands"] if g10 else None, "guard_pair_errors_d0.5": g5.get("pair_errors"),
               "card_rule_d0.5": card.get("0.5"), "card_rule_d1.0": card.get("1"), "ge0.5_d0.5": mbd.get("0.5", {}).get("ge0.5"), "ge0.5_d1.0": mbd.get("1", {}).get("ge0.5") or mbd.get("1.0", {}).get("ge0.5"),
               "centre_err_ge0.2": err.get("center_bev_m"), "score_err_note": "card_rule_d*.score_err_p95 / score_err_max", "class_agreement": c.get("class_agreement_at_primary_dist", {}).get("agreement"),
               "strict_format_identical": (c.get("format") or {}).get("strict_identical")}
        bag["pairs"].append(row)
    t = cdm.get("t02 vs r1")
    s = jl(os.path.join(A, "p%s_thr_subset_fp32_r1.json" % seq))
    if s: bag["thr_subset"] = {"identical_all_any_order": s["identical_all_frames_any_order"], "frames_identical_any_order": s["frames_identical_as_multiset"], "frames_paired": s["frames_paired"], "objects_only_in_a": s["objects_only_in_a"], "objects_only_in_b": s["objects_only_in_b"], "a_objects": s["bands"]["all"]["a_objects"], "b_objects": s["bands"]["all"]["b_objects"], "max_abs_field_diff_sorted": s.get("max_abs_field_diff_sorted_equal_counts")}
    out["bags"][seq] = bag
    md.append("### bag %s" % seq)
    md.append("| pair (B vs A) | objects A / B | frames identical (ordered / any order) of %s | only in A / only in B | card rule 0.5 m recall / precision | card rule 1.0 m | ge0.5 band 0.5 m recall / precision | card score err p95 / max | centre err p50 / p95 / max (ge0.2, matched) | strict format |" % (bag["pairs"][0]["frames_paired"] if bag["pairs"] else "?"))
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    def rp(d, k1="recall", k2="precision"): return "%s / %s" % (("%.4f" % d[k1]) if d and d.get(k1) is not None else "-", ("%.4f" % d[k2]) if d and d.get(k2) is not None else "-")
    for r in bag["pairs"]:
        c5 = r["card_rule_d0.5"] or {}; ce = r["centre_err_ge0.2"] or {}
        md.append("| %s | %s / %s | %s / %s | %s / %s | %s | %s | %s | %s / %s | %s / %s / %s | %s |" % (
            r["pair"], r["a_objects"], r["b_objects"], r["identical_ordered_frames"], r["identical_any_order_frames"], r["objects_only_in_a"], r["objects_only_in_b"], rp(c5), rp(r["card_rule_d1.0"]), rp(r["ge0.5_d0.5"]),
            c5.get("score_err_p95"), c5.get("score_err_max"), ce.get("p50"), ce.get("p95"), ce.get("max"), r["strict_format_identical"]))
    md.append("")
json.dump(out, open(os.path.join(A, "b32_floor.json"), "w"), indent=1)
open(os.path.join(A, "b32_floor.md"), "w").write("\n".join(md) + "\n")
open(os.path.join(A, "b32_runs.tsv"), "w").write("\n".join(tsv) + "\n")
print("\n".join(md)); print("\n".join(tsv))
PY
  exit 0
fi
echo "usage: bevdet_trt_prep.sh run|analyze|analyze-b32 [--root DIR] [--seqs \"019 090\"] [--only CELLS]" >&2
exit 2
