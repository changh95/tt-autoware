#!/usr/bin/env python3
"""phase3c_report.py - the report of the Phase 3c BEVDet chip window: TT versus TensorRT, per cell, with PRE-REGISTERED criteria (the BEVDet mirror of phase3b_report.py).

==========================================================================================================================================================
PRE-REGISTRATION (written BEFORE any TT BEVDet output exists; these criteria are OURS: the PLAN has no numeric target for Phase 3, only "a TT-versus-TensorRT comparison table
per module, each module GPU-free"). The full text, the reasons and the list of what had been seen are in docs/phase3/bevdet-criteria.md and the last section of
docs/phase3/bevdet-backend.md ("Pre-registration"); this header is the short form.

  REVISION 3: 2026-11-22, task FIX (the corrections after the SECOND reading: three independent readers, S1 chip-window orchestration, S2 report logic, G GPU regression of the TensorRT path; the list finding by finding
  is in docs/phase3/bevdet-criteria.md section 15). Still before any TT output; NO threshold, floor, margin or CRIT number changed (the CRIT block hash is the same as at revision 2). What changed INSIDE the frozen
  logic block, each a plain bug and none of them makes a criterion easier: (F2) when the in-session bf16 proxy run is missing, a FAIL against the FROZEN floor stays a FAIL (it was INCOMPLETE; a PASS is still not claimed:
  INCOMPLETE); (F4) criterion d is INCOMPLETE, not PASS, when the replay container's pids were never seen in the host samples (the comparison was vacuous); (F6) a NaN in the in-session floor is a drift and a NaN in a B32
  repeat pair makes c0 UNDETERMINED (min() and `>` ignored it); (F7) the "only c10" headline is used only when every other criterion is PASS; (F15) worst() maps a status outside the order to INCOMPLETE, and a4 FAILS below
  the absolute 1.9 Hz even when B32's rate is unknown; (F12, display only) thresholds and values are printed to 6 decimals. Outside the blocks: the report adds a runtime digest of the criteria in force (CRIT, the frozen
  constants and the source of the frozen functions as bound at run time) that catches a redefinition after the END marker, an INTEGRITY note in the headline and the unexplained list (changed hash or digest, dirty
  criteria files, a contract check that was not the chip's in a session not marked as a rehearsal), and criterion k in the unexplained list. Old values: REVISION 2 CRIT 8c170a94b1d7d8b1, FROZEN LOGIC af3bae518a6a8e65.
  REVISION 2: 2026-11-22, task FM (the corrections after the independent review, docs/phase3/bevdet-criteria-critique.md; the list finding by finding is in docs/phase3/bevdet-criteria.md section 14). Revision 1
  was never committed or run against anything but the synthetic data, so the revision count is bookkeeping; the old values are kept here: REVISION 1 CRIT 138e40dcafc0e768, FROZEN LOGIC 8e983fb018d9f971.
  What changed in the two hashed blocks (all before any TT output; none of it makes a criterion easier): (M1) the floors are FROZEN NUMBERS (FROZEN_FLOORS, from the TT-blind proxy runs at 8 threads) and the
  in-session proxy runs are a DRIFT CHECK: a floor-relative criterion that would PASS is UNDETERMINED when the in-session floor differs from the frozen one by more than floor_drift_tol; (M3) a FAIL is never
  turned into INCOMPLETE by a missing gated cell; (M4) when c0 is UNDETERMINED every criterion that reads B32 (b, c1..c6, j1..j3) is UNDETERMINED, the FAIL can come only from criteria that do not read B32;
  (M5) the headline carries the numeric deviations ("PASS (NOT UNDER PRE-REGISTERED CONDITIONS: ...)"); (m1) criterion d counts only parseable sampler lines and is INCOMPLETE above 10 percent unparsed; (m2) the
  node's "implausible box(es) left out" line is a client failure of a2; (m3) a missing tt_jpeg_2 is INCOMPLETE for a1, a3, a4; (m9) b_twist_round_speed 0.0007 -> 0.0005 (the reply's 1 mm/s resolution: a value
  below 0.0005 rounds to zero; stricter); (m10) the headline strings; (M6) the manifest keeps the FIRST completed attempt of a run and lists the later ones as discarded. Margins and thresholds of the criteria
  are NOT changed. REVISION 1: 2026-11-22, written by the Phase 3c matrix workflow (task M). NOTHING IS COMMITTED BY THE WORKFLOW: the lead commits this file, docs/phase3/bevdet-criteria.md and
  phase3c_matrix.sh BEFORE the chip window and records the commit id; phase3c_matrix.sh preflight refuses a real window while any of them is uncommitted. Nothing in CRIT below, and
  no line of the FROZEN LOGIC block, may change after the first TT BEVDet output exists. A later change is a NEW revision line here with its date and the reason; the old values stay
  in a comment; the report prints the revision count and both hashes. TWO hashes are checked by the report itself (`phase3c_report.py --crit-hash`): the sha256 prefix of the CRIT
  block (the text from the line that starts with `CRIT = {` up to and including the first `}` at the end of a line, the method of phase3b_report.py) AND the sha256 prefix of the
  FROZEN LOGIC block (every line between the two marker comments: the roles, the pairs, the metric readers, the threshold formulas, the criteria and the exit rule). phase3b hashed only
  the constants and had to explain afterwards that the formulas were outside the hash (its REVISION 2): here a change of a formula changes a hash.

  What had been SEEN when the numbers were chosen (full list in docs/phase3/bevdet-criteria.md section 1): TensorRT-only data (the stock node, fp16 engine B16 and fp32 engine B32, 15
  outputs on PandaSet 019 and 090; per bag 4 fp16 runs and 5 fp32 runs), the package's fp32 CPU reference on the same frames, its JPEG q90 / q95 / q100 sensitivity, the repeat noise of B32 (4 accepted runs per bag at threshold 0.1),
  the root cause of the fp16 engine's disagreement with fp32 (two defects of the vendor TensorRT plugins in fp16 mode), and a whole-network bfloat16 CPU emulation of the reference
  (ref_bevdet_bf16.py: a pessimistic chip-free proxy of "bf16 activations") on lossless and JPEG q95 frames: TT-BLIND data only. NO TT BEVDet OUTPUT OF ANY KIND EXISTS: no chip run, no
  server output, no fake-server output was used to choose a number. The choice of B32 (not B16) as the gating baseline (lead decision D1') and the choice of the bf16 proxy as the
  floor (this task's refinement of the lead's guidance, which named the fp32 reference) were both made AFTER seeing that data and BEFORE any TT data; the reasons are in the document.

  The numbers 0.02 (margin), 0.85 / 0.70 (absolute minima that do not bind on the data seen), 0.05 (score cap), 0.05 m, 2 deg, 0.03 (geometry margins, unchanged from the design draft),
  0.95 (rate share), 1.9 Hz, 600 ms, 0.99 (instrument sanity) are choices of this design; none of them was adjusted to a TT result.

  MATCHING (ONE primary reading; the others are reported): the model card's agreement rule as implemented in compare_detections.py --profile bevdet `card_rule_by_distance_m`: same class,
  BEV centre distance <= 0.5 m, recall = every A box with score >= 0.2 takes the nearest unused same-class box of ALL boxes of B (the nodes run at score_threshold 0.1, so B holds every box
  the decoder keeps), precision = every B box >= 0.2 takes one of ALL of A: two independent greedy matchings, summed over the 15 outputs. Reported next to it and NOT gated: the strict
  variant (both lists cut at 0.2 before matching), the tool's single-greedy `match_by_distance_m` ge0.2 band, the 1.0 m radius, the ge0.5 band, per class, first-8 versus later outputs.

  FLOORS (all measured by the same tool on the same frames, blind to TT, in the same session): the distance of an IDEAL implementation of the same numerics from the baseline.
  T_L (lossless transport) is judged against `bf16` vs B32 (the CPU reference with the whole network in bfloat16), T_J (JPEG q95) against `bf16_j95` vs B32. The fp32 reference against B32
  and the B32 repeats (0.99+) are INSTRUMENT checks (c0), and the TT distance to the fp32-class floor is REPORTED. The as-deployed fp16 engine B16 is reported with its own floor
  (reference vs B16) and is NOT gated: it is far from fp32 because of two defects of the vendor's fp16 TensorRT plugins (docs/phase3/bevdet-fp16-note.md), so a TT-versus-B16 number
  measures the distance of a correct model to a defective engine.
==========================================================================================================================================================

USAGE
  phase3c_report.py --session DIR [--out DIR]   reads DIR/manifest.json, DIR/compare/<cell>/compare.json (+ guard_*.json) and the run directories, writes report.md and report.json
  phase3c_report.py --selftest                  every criterion on synthetic pass / fail / incomplete data, the floor rule, the hash tamper check (no ROS, no chip, no docker)
  phase3c_report.py --crit-hash                 sha256 prefixes of the CRIT block and of the FROZEN LOGIC block of THIS file and the values written down at the pre-registration
  phase3c_report.py --pairs                     the comparison pairs "B:A:kind" (one per line) that phase3c_matrix.sh hands to bevdet_compare.sh: the single source of the pair list
  phase3c_report.py --print-crit                the numbers of CRIT as key=value lines (phase3c_matrix.sh reads its deadlines, rates and thread count from here: one source)
  phase3c_report.py --print-files               the files of the measurement chain and the criteria (phase3c_matrix.sh: commit check, per-file pins)
Exit codes: 0 report written; 1 usage / unreadable session; 3 (--crit-hash) a hash differs from the pre-registered one; the verdicts are in the report, not in the exit code.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys

REVISIONS = 3
PREREGISTERED_CRIT_SHA16 = "8c170a94b1d7d8b1"      # sha256 prefix of the CRIT block as written at revision 2 (revision 1: 138e40dcafc0e768); see crit_block_hash()
PREREGISTERED_RUNTIME_SHA16 = "24d6c240f461ef8b"     # revision 3: runtime_digest() as written at the pre-registration of revision 3 (RECORDED AT THE END OF THE EDIT)
PREREGISTERED_LOGIC_SHA16 = "94875ea95dc06ca0"     # sha256 prefix of the FROZEN LOGIC block as written at revision 2 (revision 1: 8e983fb018d9f971); see logic_block_hash()
# the measurement chain and the criteria: what phase3c_matrix.sh refuses to run with uncommitted, what --print-pins pins file by file, what the report's git check lists (NOT in a hashed block: a change here is
# visible as a change of this file, which is itself pinned and committed). Everything that produces or reads a number of a gated criterion.
CRITERIA_FILES = (
    "scripts/autoware/phase3c_report.py", "scripts/autoware/phase3c_matrix.sh", "scripts/autoware/phase3c_pins.sh", "scripts/autoware/test_phase3c_report.py",
    "scripts/autoware/ref_bevdet_bf16.py", "scripts/autoware/ref_bevdet_cpu.py", "scripts/autoware/compare_detections.py", "scripts/autoware/bevdet_compare.sh",
    "scripts/autoware/make_tt_bevdet_param.py", "scripts/autoware/replay_bevdet.sh", "scripts/autoware/replay_bevdet_inside.sh", "scripts/autoware/replay_bevdet.launch.xml",
    "scripts/autoware/bevdet_recorder.py", "scripts/autoware/bevdet_trt_guard.py", "scripts/autoware/bevdet_contract_check.sh", "scripts/autoware/bevdet_contract_check.py",
    "scripts/autoware/bevdet_contract_server.py", "scripts/autoware/p3c_common.sh", "scripts/autoware/p3_common.sh", "scripts/autoware/sim_common.sh", "scripts/tt/ttserve.sh",
    "overlay/patches/0004-bevdet-tt-backend.patch", "docs/phase3/bevdet-criteria.md", "docs/phase3/bevdet-backend.md",
    "scripts/autoware/run.sh", "scripts/env.sh", "scripts/autoware/cyclonedds_ttaw_unicast.xml",      # revision 3 (S1-m13): they decide the replay container and DDS; hashed per run before, now pinned and commit-checked too
)
NUMERICS_SPREAD = 0.0107     # recall of the bf16 proxy on p090 between 1, 3, 8 and 16 threads (0.9093 .. 0.9201): printed next to a recall / precision FAIL, never a threshold (docs/phase3/bevdet-criteria.md 3)

# ---- THE PRE-REGISTERED CRITERIA (change only by a new REVISION, see the header) -------------------------------------------------------------------------
CRIT = {
    "radius_m": 0.5,                  # primary radius of the card rule (1.0 m is reported)
    "band_lo": 0.2,                   # the criterion band: boxes with score >= 0.2 (both nodes run at score_threshold 0.1)
    "expected_outputs": 15,           # 16 key frames, the node publishes 15 sets (ApproximateTime hold-back); frames 0..70 of the bag
    "floor_margin": 0.02,             # c1, c2, c3, c6, c9, j1..j3: floor minus / plus this
    "c1_recall_min": 0.85,            # lossless pass: absolute minima (they bind only when a floor is lower than 0.87)
    "c2_precision_min": 0.85,
    "c3_score_p95_cap": 0.05,         # score error p95 <= min(this, floor + margin); 0.05 is the model card's own gate for the max against the reference
    "c4_centre_margin_m": 0.05,       # BEV centre error p95 of matched pairs <= floor + this
    "c5_yaw_margin_deg": 2.0,         # wrapped yaw error p95 <= floor + this
    "c5_size_margin": 0.03,           # relative size error p95 (max of length, width, height) <= floor + this
    "c6_class_min": 0.95,             # class agreement of class-agnostic matched pairs >= max(this, floor - margin)
    "c9_recall_min": 0.85,            # TT lossless against the fp32 CPU reference, floor = bf16 proxy against the reference
    "c9_precision_min": 0.85,
    "j1_recall_min": 0.70,            # JPEG pass: absolute minima (never bind on the data seen: floors 0.82 to 0.91)
    "j2_precision_min": 0.70,
    "j3_score_p95_cap": 0.10,
    "a1_period_p99_ms": 600.0,        # output period p99, JPEG pass at 2 Hz: 1.2 x the 500.07 ms input period (3b: 120 ms for 100 ms)
    "a3_missing_frames": 0,           # frames B32 publishes and TT does not
    "a4_rate_share": 0.95,            # TT mean output rate >= 95 % of B32's ...
    "a4_rate_hz": 1.9,                # ... and >= 1.9 Hz (95 % of 2 Hz)
    "b_twist_round_speed": 0.0005,    # b: the reply rounds velocity to 1 mm/s, so a box whose B32 twist.linear.x is below this (m/s: half the resolution) is published with a zero twist by TT ... (revision 2: 0.0007 -> 0.0005)
    "b_twist_round_margin": 0.05,     # ... and the share of matched pairs that differ in "twist populated" may be at most B32's own share of such boxes plus this
    "c0_instrument_min": 0.99,        # instrument sanity: fp32 reference against B32 and every B32 repeat pair, card rule at the primary radius
    "c10_identical_frames": 15,       # TT lossless repeat: frames identical in published order and bit for bit
    "deadline_idle_p99_ms": 200.0,    # deadline rule (docs/phase3/bevdet-design.md 5.3 a): tt.request_timeout_ms stays 300 iff the contract check's idle round trip p99 <= 200 ms ...
    "deadline_default_ms": 300,
    "deadline_cap_ms": 450,           # ... else it is raised to this (cap = 500 ms period - 45 ms non-inference share, rounded down), decided BEFORE any replay
    "lossless_timeout_ms": 3000,      # the lossless pass: phase3c_matrix.sh reads these (and the deadlines above) from `--print-crit`
    "lossless_rate": 0.2,
    "jpeg_rate": 1.0,                 # the JPEG pass replays the 2 Hz bag at 1.0x
    "ref_threads": 8,                 # OMP threads of the CPU reference and of the floor proxy: the floors were measured at 8 (the recall of the proxy moves by 0.011 between 1 and 16 threads)
    "floor_drift_tol": 0.002,         # M1: the in-session floor (recall, precision, score p95, class agreement) must equal the frozen one within this, else a floor-relative PASS is UNDETERMINED
    "floor_drift_tol_centre_m": 0.002,
    "floor_drift_tol_yaw_deg": 0.25,
    "floor_drift_tol_size": 0.002,
    "d_unparsed_max_share": 0.10,     # m1: criterion d is INCOMPLETE when more than this share of the sampler lines are not parseable
}

# ==== FROZEN LOGIC BEGIN (every line down to the END marker is covered by the second hash)
GATED_CELLS = ("p019", "p090")
# THE FROZEN FLOORS (M1): the distance of the whole-network-bfloat16 CPU proxy (ref_bevdet_bf16.py, 8 threads, the TT image without a device) from the baselines, measured TT-blind BEFORE any TT output by
# bevdet_compare.sh on the real runs ($TTAW_HOME/logs/phase3c/m/floor_bf16/p019|p090/compare.json, sha256 ba5b9d3acac96461 / 1373bbf8d6e8212f), card rule, 0.5 m, band >= 0.2, A = B32 (L: bf16 on lossless frames,
# J: bf16 on JPEG q95 frames) or A = the fp32 reference (N: bf16 against it). The thresholds are computed from THESE numbers; the in-session proxy runs only serve as a drift check (floor_drift below).
# Order of keys: recall, precision, score error p95, BEV centre error p95 (m), wrapped yaw error p95 (deg), relative size error p95, class agreement.
FROZEN_FLOORS = {
    "p019": {
        "L": {"recall": 0.96928, "precision": 0.969697, "score_p95": 0.00936, "centre_p95": 0.010097, "yaw_deg_p95": 5.223771, "size_rel_p95": 0.009253, "class_agreement": 0.999183},
        "J": {"recall": 0.90816, "precision": 0.910521, "score_p95": 0.027998, "centre_p95": 0.027405, "yaw_deg_p95": 17.746222, "size_rel_p95": 0.023088, "class_agreement": 0.998207},
        "N": {"recall": 0.96868, "precision": 0.970016, "score_p95": 0.009354, "centre_p95": 0.009907, "yaw_deg_p95": 5.095142, "size_rel_p95": 0.009184, "class_agreement": 0.999183},
    },
    "p090": {
        "L": {"recall": 0.916515, "precision": 0.917042, "score_p95": 0.012279, "centre_p95": 0.016614, "yaw_deg_p95": 3.827816, "size_rel_p95": 0.007418, "class_agreement": 1.0},
        "J": {"recall": 0.816697, "precision": 0.808134, "score_p95": 0.0334, "centre_p95": 0.040943, "yaw_deg_p95": 10.50753, "size_rel_p95": 0.022552, "class_agreement": 1.0},
        "N": {"recall": 0.914701, "precision": 0.915239, "score_p95": 0.012337, "centre_p95": 0.01656, "yaw_deg_p95": 3.849302, "size_rel_p95": 0.007442, "class_agreement": 1.0},
    },
}
DRIFT_KEYS = (("recall", "floor_drift_tol"), ("precision", "floor_drift_tol"), ("score_p95", "floor_drift_tol"), ("class_agreement", "floor_drift_tol"),
              ("centre_p95", "floor_drift_tol_centre_m"), ("yaw_deg_p95", "floor_drift_tol_yaw_deg"), ("size_rel_p95", "floor_drift_tol_size"))
B32_READING = ("b", "c1", "c2", "c3", "c4", "c5", "c6", "j1", "j2", "j3")      # criteria whose numbers read the B32 run: not decidable when c0 says the baseline is anomalous
ORDER = {"PASS": 0, "UNDETERMINED": 1, "INCOMPLETE": 2, "FAIL": 3}
GUARDED = (TypeError, KeyError, ValueError, AttributeError, IndexError, ZeroDivisionError)
TT_ROLES = ("tt_lossless_1", "tt_lossless_2", "tt_jpeg_1", "tt_jpeg_2")
JPEG_ROLES = ("tt_jpeg_1", "tt_jpeg_2")
E_RUN_ROLES = ("b32",) + TT_ROLES
E_PAIRS = (("tt_lossless_1", "b32"), ("tt_jpeg_1", "b32"), ("tt_lossless_1", "ref"), ("ref", "b32"), ("bf16", "b32"), ("bf16_j95", "b32"))
# the failure lines of the node log (a2): the logger keys of replay_bevdet_inside.sh and the texts of the backend (docs/phase3/bevdet-backend.md section 3)
TT_FAIL_KEYS = ("no_reply", "detection_failed", "to_down", "probation_failed")
TT_FAIL_TEXTS = (("stream_restart", r"bevdet tt: stream restart"), ("warmup_failed", r"bevdet tt: warm-up failed"), ("stream_jump", r"bevdet tt: stream:"),
                 ("implausible_box", r"bevdet tt: \d+ implausible box"))      # the last: the node edited the reply (patch 0004: "N implausible box(es) left out of this set"), the reply was not published as sent
# every comparison B:A:kind (A = the baseline); the matrix hands exactly these to bevdet_compare.sh
PAIRS = (
    ("ref", "b32", "other"), ("bf16", "b32", "other"), ("ref_j95", "b32", "other"), ("bf16_j95", "b32", "other"), ("bf16", "ref", "other"),
    ("b32_r2", "b32", "noise"), ("b32_r3", "b32", "noise"), ("b32_r4", "b32", "noise"), ("b32_r3", "b32_r2", "noise"), ("b32_r4", "b32_r2", "noise"), ("b32_r4", "b32_r3", "noise"),
    ("b16", "b32", "other"), ("ref", "b16", "other"), ("b16_r2", "b16", "noise"), ("bf16", "b16", "other"),
    ("tt_lossless_1", "b32", "cross"), ("tt_lossless_1", "b32_r2", "other"), ("tt_lossless_1", "b32_r3", "other"), ("tt_lossless_1", "b32_r4", "other"),
    ("tt_lossless_1", "ref", "other"), ("tt_lossless_1", "bf16", "other"), ("tt_lossless_1", "b16", "other"), ("tt_lossless_2", "tt_lossless_1", "noise"),
    ("tt_jpeg_1", "b32", "cross"), ("tt_jpeg_1", "tt_lossless_1", "other"), ("tt_jpeg_1", "ref_j95", "other"), ("tt_jpeg_1", "bf16_j95", "other"), ("tt_jpeg_1", "b16", "other"),
    ("tt_jpeg_2", "tt_jpeg_1", "noise"), ("tt_jpeg_2", "b32", "other"),
)
GUARD_PAIRS = (("tt_lossless_2", "tt_lossless_1"), ("tt_jpeg_2", "tt_jpeg_1"))      # exact identity (bevdet_trt_guard.py compare), written as compare/<cell>/guard_<b>__<a>.json
B32_REPEAT_PAIRS = (("b32_r2", "b32"), ("b32_r3", "b32"), ("b32_r4", "b32"), ("b32_r3", "b32_r2"), ("b32_r4", "b32_r2"), ("b32_r4", "b32_r3"))
EXPECTED_ROLES = tuple(sorted({r for p in PAIRS for r in p[:2]}))


def dkey(d):
    return "%g" % d


def worst(statuses):
    statuses = [s if s in ORDER else "INCOMPLETE" for s in statuses]      # revision 3 (F15): a status nobody foresaw is INCOMPLETE, it never vanishes from the worst-of
    return max(statuses, key=lambda s: ORDER[s]) if statuses else "INCOMPLETE"


def get_pair(compare, b, a):
    for c in (compare or {}).get("comparisons", []):
        if c.get("b") == b and c.get("a") == a:
            return c
    return None


def pct_of(stats, key="p95"):
    return None if not stats or not stats.get("n") else stats.get(key)


def metrics(c, radius=None):
    """The numbers of one comparison (B against A) at a radius, from compare.json of compare_detections.py --profile bevdet. None when the pair is missing or A has no box >= 0.2.
    DEGENERATE OUTPUT IS SCORED, not skipped: a B list without a box scores recall 0 and precision 0, and an error that does not exist (no matched pair) stays None (its criterion FAILs)."""
    if c is None:
        return None
    rad = CRIT["radius_m"] if radius is None else radius
    k = dkey(rad)
    card = (c.get("card_rule_by_distance_m") or {}).get(k)
    if not card or not card.get("n_a"):
        return None
    recall, precision = card.get("recall"), card.get("precision")
    if not card.get("n_b"):
        recall, precision = 0.0, 0.0
    if recall is None or precision is None:
        raise ValueError("card rule recall / precision missing")
    err = c.get("errors_matched_pairs_ge0.2") or {}
    size = [pct_of(err.get(n)) for n in ("length_rel", "width_rel", "height_rel")]
    yaw = pct_of(err.get("yaw_rad"))
    strict = (c.get("strict_both_cut_at_0.2_by_distance_m") or {}).get(k) or {}
    single = (((c.get("match_by_distance_m") or {}).get(k) or {}).get("ge0.2")) or {}
    one = (c.get("card_rule_by_distance_m") or {}).get("1") or {}
    pf = c.get("per_frame") or {}
    fr = c.get("frames") or {}
    return {"recall": recall, "precision": precision, "n_a": card["n_a"], "n_b": card["n_b"], "recalled": card.get("recalled"), "precise": card.get("precise"), "b_empty": not card.get("n_b"),
            "score_p95": card.get("score_err_p95"), "score_max": card.get("score_err_max"), "centre_p95": pct_of(err.get("center_bev_m")),
            "yaw_deg_p95": None if yaw is None else math.degrees(yaw), "size_rel_p95": None if any(s is None for s in size) else max(size),
            "class_agreement": (c.get("class_agreement_at_primary_dist") or {}).get("agreement"),
            "strict_recall": strict.get("recall"), "strict_precision": strict.get("precision"), "single_recall": single.get("recall"), "single_precision": single.get("precision"),
            "recall_1m": one.get("recall"), "precision_1m": one.get("precision"), "velocity_p95": pct_of(((c.get("bevdet_velocity_vector_error_mps") or {}).get("ge0.2"))),
            "format_identical": (c.get("format") or {}).get("strict_identical"), "format_differences": ((c.get("format") or {}).get("differences") or [])[:4],
            "frames_paired": fr.get("paired"), "a_only": fr.get("a_only"), "b_only": fr.get("b_only"), "complete": pf.get("complete"), "history_groups": pf.get("history_groups"),
            "n_pairs": (err.get("center_bev_m") or {}).get("n")}


def floor_drift(frozen, live, keys=None):
    """M1: the in-session floor against the frozen one. Returns the list of metrics that differ by more than the tolerance of CRIT (empty = the instrument reproduces the pre-registered floor)."""
    out = []
    for k, tk in DRIFT_KEYS:
        if keys is not None and k not in keys:
            continue
        a, b = (frozen or {}).get(k), (live or {}).get(k)
        if a is None and b is None:
            continue
        if a is None or b is None or not (abs(a - b) <= CRIT[tk] + 1e-12):      # revision 3 (F6): written so that a NaN is a drift (abs(nan) > tol is False)
            out.append("%s frozen %s, in session %s" % (k, "-" if a is None else "%.4f" % a, "-" if b is None else "%.4f" % b))
    return out


def load_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def run_info(session, run):
    d = os.path.join(session, run["dir"]) if run.get("dir") else None
    return d, (load_json(os.path.join(d, "replay_meta.json")) if d else None)


def node_log_text(d):
    """The node log up to the end of the play (before the shutdown: the stock node aborts at SIGINT, which is not a result)."""
    for name in ("node_log_at_end_of_play.txt", "node.log"):
        t = read_text(os.path.join(d, name)) if d else None
        if t is not None:
            return t
    return None


def fail_lines(text):
    """Counts of the failure patterns of criterion a2 in a node log text."""
    return {k: len(re.findall(p, text)) for k, p in TT_FAIL_TEXTS}


RE_APP_ENTRY = re.compile(r"^\d+\s*,\s*[^,]+(,\s*\S.*)?$")        # nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader: "1234, /usr/bin/python3, 800 MiB"


def parse_gpu_apps(text):
    """gpu_apps_host.txt: one line every 3 s "<epoch> apps: <pid, name, mem;...> | container_pids: <pid pid ...>". Returns (samples, offending, unparsed). A sample counts only when its apps field is
    `none` or every entry parses as "pid, name, memory": an error text of nvidia-smi in that field is NOT evidence of an idle GPU (m1)."""
    n, bad, unparsed = 0, [], 0
    for line in text.splitlines():
        m = re.match(r"^(\d+) apps: (.*?) \| container_pids: (.*)$", line)
        if not m:
            if line.strip():
                unparsed += 1
            continue
        entries = [a.strip() for a in m.group(2).split(";") if a.strip()]
        if entries and entries != ["none"] and not all(RE_APP_ENTRY.match(a) for a in entries):
            unparsed += 1
            continue
        n += 1
        pids = set(m.group(3).split())
        apps = {a.split(",")[0].strip() for a in entries if a != "none"}
        if apps & pids:
            bad.append(m.group(1))
    return n, bad, unparsed


def gpu_hidden(run_dir, meta):
    """Criterion d for one TT run: no GPU device nodes in the container, CUDA_VISIBLE_DEVICES set and empty, no CUDA error line in the node log, no compute pid of the container on the host GPU."""
    why, ok = [], True
    t = read_text(os.path.join(run_dir, "env_check.txt")) if run_dir else None
    if t is None:
        return "INCOMPLETE", ["no env_check.txt"]
    m = re.search(r"nvidia device nodes in the container: \[(.*)\]", t)
    if not m or m.group(1).strip():
        ok = False
        why.append("GPU device nodes in the container: [%s]" % (m.group(1) if m else "unknown"))
    m = re.search(r"CUDA_VISIBLE_DEVICES: \[(.*)\]", t)
    if not m or m.group(1) != "":
        ok = False
        why.append("CUDA_VISIBLE_DEVICES [%s] (must be set and empty)" % (m.group(1) if m else "unknown"))
    counts = (meta or {}).get("node_log_counts") or {}
    if counts.get("cuda_error", 0):
        ok = False
        why.append("%d CUDA error lines in the node log" % counts["cuda_error"])
    incomplete = False
    ga = read_text(os.path.join(run_dir, "gpu_apps_host.txt"))
    if ga is not None:
        n, bad, unparsed = parse_gpu_apps(ga)
        if n == 0 and unparsed:
            incomplete = True
            why.append("gpu_apps_host.txt has no parseable sample (%d unparsed lines: nvidia-smi error text?): the host-side evidence is missing" % unparsed)
        elif n == 0:
            ok = False
            why.append("gpu_apps_host.txt has no sample (the host-side sampler did not work)")
        elif bad:
            ok = False
            why.append("a compute process of the container's pids on the host GPU in %d of %d samples" % (len(bad), n))
        elif unparsed > CRIT["d_unparsed_max_share"] * (n + unparsed):
            incomplete = True
            why.append("%d of %d sampler lines are not parseable (nvidia-smi error text?): the host-side evidence is incomplete" % (unparsed, n + unparsed))
        elif not re.search(r"container_pids: (?!none)\d", ga):      # revision 3 (F4): when the container's pids were never seen (docker top failed) the samples compare nothing
            incomplete = True
            why.append("the container's pids were never seen in the %d host samples (docker top failed): the samples compare nothing" % n)
        else:
            why.append("%d host samples every 3 s: no compute pid of the container%s" % (n, "" if not unparsed else " (%d unparsed lines)" % unparsed))
    else:
        why.append("no gpu_apps_host.txt (the host-side sampler did not run)")
        ok = False
    return ("FAIL" if not ok else ("INCOMPLETE" if incomplete else "PASS")), why


def server_gpu_hidden(session):
    """m1: the TT SERVER container (where the inference runs) is part of criterion d in a real session: its docker inspect must show no NVIDIA device or device request, and the host samples of its pids
    (phase3c_matrix.sh writes server/container_devices.json and server/gpu_apps_server.txt during the window) must show no compute pid. None when the session is a rehearsal with a fake server (nothing to check)."""
    man = load_json(os.path.join(session, "manifest.json"))
    if man is None or man.get("fake_server"):
        return None
    dev = load_json(os.path.join(session, "server", "container_devices.json"))
    ga = read_text(os.path.join(session, "server", "gpu_apps_server.txt"))
    if dev is None or ga is None:
        return "INCOMPLETE", "server container: no server/container_devices.json or server/gpu_apps_server.txt (the TT server container was not checked for a GPU)"
    if "nvidia" in json.dumps(dev).lower():
        return "FAIL", "server container: an NVIDIA device or device request in its docker inspect: %s" % json.dumps(dev)[:200]
    n, bad, unparsed = parse_gpu_apps(ga)
    if n == 0:
        return "FAIL", "server container: no parseable host sample of its pids (%d unparsed lines)" % unparsed
    if bad:
        return "FAIL", "server container: a compute process of the server's pids on the host GPU in %d of %d samples" % (len(bad), n)
    if unparsed > CRIT["d_unparsed_max_share"] * (n + unparsed):
        return "INCOMPLETE", "server container: %d of %d sampler lines are not parseable" % (unparsed, n + unparsed)
    if not re.search(r"container_pids: (?!none)\d", ga):
        return "INCOMPLETE", "server container: its pids were never seen (docker top failed): the samples compare nothing"
    return "PASS", "server container: no NVIDIA device in its docker inspect, %d host samples of its pids, no compute pid" % n


def completeness(runs, compare, session):
    """Criterion e: RUN COMPLETENESS and non-degeneracy. FAIL when a run that feeds a criterion failed, died or lost outputs, or a comparison that feeds one paired fewer than all outputs;
    INCOMPLETE when the information needed to tell is missing; UNDETERMINED when B32 itself is degenerate (median objects per frame < 2); PASS otherwise."""
    problems, missing, rows_runs, rows_pairs = [], [], [], []
    runs_cmp = (compare or {}).get("runs", {})
    n_out = CRIT["expected_outputs"]
    for role in E_RUN_ROLES:
        r = runs.get(role)
        if r is None:
            if role == "b32":
                missing.append("no B32 run")
            continue
        _d, meta = run_info(session, r)
        meta = meta or {}
        counts = meta.get("node_log_counts") or {}
        cr = runs_cmp.get(role) or {}
        failed = meta.get("failed")
        row = {"role": role, "status": r.get("status"), "frames_in": meta.get("frames_in"), "outputs": meta.get("outputs_recorded"), "expected": meta.get("expected_outputs"),
               "process_died": counts.get("process_died"), "failed": (failed or {}).get("reason"), "duplicate_stamps": cr.get("duplicate_stamps_dropped"), "ready_line": meta.get("ready_line_seen"),
               "attempt": r.get("attempt")}
        rows_runs.append(row)
        if r.get("status") == "bad_result":
            problems.append("%s: the run is recorded as bad_result (%s)" % (role, r.get("reason") or "no reason recorded"))
        elif r.get("status") != "ok":
            missing.append("%s: run status %s" % (role, r.get("status")))
        if not meta:
            missing.append("%s: no replay_meta.json" % role)
            continue
        if failed:
            problems.append("%s: the run failed (rc %s, node failed: %s): %s" % (role, failed.get("rc"), "yes" if failed.get("sut") else "no", failed.get("reason")))
        if meta.get("node_log_counts") is None:
            missing.append("%s: no node_log_counts" % role)
        elif role in TT_ROLES and counts.get("process_died", 0):
            problems.append("%s: the node process died (%d 'process has died' lines)" % (role, counts["process_died"]))
        oo, fi = meta.get("outputs_recorded"), meta.get("frames_in")
        if not isinstance(fi, int) or fi <= 0:
            problems.append("%s: no frame went into the node (frames_in %s)" % (role, fi))
        elif oo != n_out or (meta.get("expected_outputs") not in (None, n_out)):
            problems.append("%s: %s outputs recorded (expected %s, the criteria want %d)" % (role, oo, meta.get("expected_outputs"), n_out))
        if role in TT_ROLES and meta.get("ready_line_seen") is not True:
            problems.append("%s: the node never logged 'bevdet tt: ready' (the warm-up was not answered)" % role)
        if cr.get("duplicate_stamps_dropped"):
            problems.append("%s: %d duplicate stamps in the recording" % (role, cr["duplicate_stamps_dropped"]))
    for b, a in E_PAIRS:
        if b not in runs or a not in runs:
            continue
        p = get_pair(compare, b, a)
        if p is None:
            missing.append("no comparison %s against %s" % (b, a))
            continue
        fr, pf = p.get("frames") or {}, p.get("per_frame") or {}
        rows_pairs.append({"b": b, "a": a, "frames_paired": fr.get("paired"), "a_only": fr.get("a_only"), "b_only": fr.get("b_only"), "complete": pf.get("complete")})
        short = []
        if fr.get("paired") != n_out:
            short.append("%s of %d outputs paired" % (fr.get("paired"), n_out))
        if fr.get("a_only"):
            short.append("%d outputs only in %s" % (fr["a_only"], a))
        if fr.get("b_only"):
            short.append("%d outputs only in %s" % (fr["b_only"], b))
        if pf.get("complete") is not True and not short:
            short.append("the per-output-index check says the pair is not complete")
        if short:
            problems.append("%s against %s: %s" % (b, a, ", ".join(short)))
    p50 = ((runs_cmp.get("b32") or {}).get("objects_per_frame") or {}).get("p50")
    degenerate = p50 is not None and p50 < 2
    if not any(r in runs for r in TT_ROLES):
        status, note = "INCOMPLETE", "no TT run"
    elif problems:
        status, note = "FAIL", "; ".join(problems[:6]) + (" (+%d more)" % (len(problems) - 6) if len(problems) > 6 else "")
    elif missing:
        status, note = "INCOMPLETE", "; ".join(missing[:6])
    elif degenerate:
        status, note = "UNDETERMINED", "B32 publishes a median of %s objects per frame (< 2): the cell compares nothing" % p50
    else:
        status, note = "PASS", "every run ok, %d outputs each, ready line seen, no dead node, no duplicate; every comparison paired all outputs" % n_out
    return status, note, {"runs": rows_runs, "pairs": rows_pairs, "problems": problems, "missing": missing}


RE_TWIST_POP = re.compile(r"^matched pairs: (\d+) of (\d+) differ in twist populated$")


def slow_share(bboxes_path):
    """Share of the boxes of a run (bboxes.jsonl of bevdet_recorder.py) whose twist.linear.x is below the rounding resolution of the TT reply (velocity is rounded to 1 mm/s): TT publishes a zero twist
    for them where the stock node publishes a tiny non-zero one. None when the file cannot be read."""
    n = slow = 0
    try:
        with open(bboxes_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                m = json.loads(line)
                for o in m.get("objects") or []:
                    n += 1
                    slow += abs(o.get("vx", 0.0)) < CRIT["b_twist_round_speed"]
    except (OSError, ValueError):
        return None
    return None if n == 0 else slow / n


def format_verdict(fmt_block, slow):
    """Criterion b for one pair: the tool's strict format identity with ONE tolerated difference, the matched-pair check "twist populated", whose differing share must not exceed `slow` + margin.
    Returns (ok, problems, twist_share). Every other difference (message type, frame_id, QoS, a field populated in one run and empty in the other, value sets, per-pair structure) is a problem."""
    diffs = list(fmt_block.get("differences") or [])
    problems, share = [], 0.0
    for d in diffs:
        m = RE_TWIST_POP.match(d)
        if m:
            share = int(m.group(1)) / max(1, int(m.group(2)))
        else:
            problems.append(d)
    if fmt_block["strict_identical"] is None:
        problems.append("no strict verdict (a run without objects)")
    if slow is None:
        problems.append("no B32 bboxes.jsonl: the rounding allowance of twist populated cannot be computed")
    elif share > slow + CRIT["b_twist_round_margin"]:
        problems.append("%.1f %% of the matched pairs differ in twist populated, more than B32's own %.1f %% of boxes below the reply's 1 mm/s resolution + %.0f points" % (100 * share, 100 * slow, 100 * CRIT["b_twist_round_margin"]))
    return not problems, problems, share


def floor_thresholds(F, mins, kind):
    """The threshold formulas of c1..c6 (kind 'L'), c9 ('N' = against the reference) and j1..j3 ('J'). F = the metrics of the floor pair."""
    m = CRIT["floor_margin"]
    t = {"recall": max(mins[0], F["recall"] - m), "precision": max(mins[1], F["precision"] - m)}
    t["score_p95"] = min(mins[2], (F["score_p95"] if F["score_p95"] is not None else 0.0) + m)
    if kind == "L":
        t["centre_p95"] = None if F["centre_p95"] is None else F["centre_p95"] + CRIT["c4_centre_margin_m"]
        t["yaw_deg_p95"] = None if F["yaw_deg_p95"] is None else F["yaw_deg_p95"] + CRIT["c5_yaw_margin_deg"]
        t["size_rel_p95"] = None if F["size_rel_p95"] is None else F["size_rel_p95"] + CRIT["c5_size_margin"]
        t["class_agreement"] = max(CRIT["c6_class_min"], (F["class_agreement"] if F["class_agreement"] is not None else 1.0) - m)
    return t


def evaluate_cell(cell, runs, compare, session, floors=None):
    """runs: {role: {"dir", "status", "attempt"...}}; compare: the compare.json of the cell (compare_detections.py --profile bevdet through bevdet_compare.sh).
    floors: {cell: {"L"|"J"|"N": metrics}} the frozen floors; None = FROZEN_FLOORS (the selftest injects its own to exercise the formulas)."""
    floors = FROZEN_FLOORS if floors is None else floors
    res = {"cell": cell, "gated": cell in GATED_CELLS, "criteria": {}, "reported": {}, "thresholds": {}, "floor_drift": {}, "margins": {}}
    C = res["criteria"]
    runs_cmp = (compare or {}).get("runs", {})

    def crit(name, status, value=None, limit=None, note=""):
        C[name] = {"status": status, "value": value, "limit": limit, "note": note}

    def guarded(names, fn):
        """One group of criteria. A number that is missing or malformed in a way nobody foresaw is a FAIL with the reason, never an exception that ends the report."""
        try:
            fn()
        except GUARDED as e:
            for k in names:
                if k not in C:
                    crit(k, "FAIL", note="could not be evaluated (%s: %s): counted as FAIL" % (type(e).__name__, e))

    def have(role):
        r = runs.get(role)
        return r is not None and r.get("status") in ("ok", "bad_result")

    def pair(b, a):
        return get_pair(compare, b, a)

    def mt(b, a, radius=None):
        return metrics(pair(b, a), radius)

    def fnum(x, nd=6):      # revision 3 (F12): thresholds and values are printed to the 6 decimals the comparison carries ("0.9493 >= 0.9493" cannot FAIL any more)
        return "-" if x is None else ("%." + str(nd) + "f") % x

    # ---- a: rate and failures (JPEG pass at 2 Hz) ----
    def group_a():
        jr = [r for r in JPEG_ROLES if have(r) and r in runs_cmp]
        if not jr:
            for k in ("a1", "a3", "a4"):
                crit(k, "INCOMPLETE", note="the JPEG pass of the TT node did not run or was not compared")
            return
        base_rate = (runs_cmp.get("b32", {}).get("receive_period") or {}).get("mean_rate_hz")
        v1, v3, v4, s1, s3, s4 = [], [], [], [], [], []
        for r in jr:
            rp = runs_cmp[r].get("receive_period") or {}
            p99 = rp.get("period_ms_p99")
            v1.append(p99)
            s1.append("UNDETERMINED" if p99 is None else ("PASS" if p99 <= CRIT["a1_period_p99_ms"] else "FAIL"))
            p = pair(r, "b32")
            ao = None if p is None else (p.get("frames") or {}).get("a_only")
            v3.append(ao)
            s3.append("INCOMPLETE" if ao is None else ("PASS" if ao <= CRIT["a3_missing_frames"] else "FAIL"))
            rate = rp.get("mean_rate_hz")
            v4.append(rate)
            if rate is not None and rate < CRIT["a4_rate_hz"]:      # revision 3 (F15): below the absolute floor of the rule fails whatever B32's rate is (even when it is unknown)
                s4.append("FAIL")
            elif rate is None or base_rate is None:
                s4.append("UNDETERMINED")
            else:
                s4.append("PASS" if rate >= max(CRIT["a4_rate_share"] * base_rate, CRIT["a4_rate_hz"]) else "FAIL")
        absent = [r for r in JPEG_ROLES if r not in jr]      # m3: the JPEG repeat is part of the criteria: a missing run is INCOMPLETE, never a silent PASS
        if absent:
            s1.append("INCOMPLETE")
            s3.append("INCOMPLETE")
            s4.append("INCOMPLETE")
        miss = (" MISSING JPEG run(s): %s (INCOMPLETE)." % ", ".join(absent)) if absent else ""
        crit("a1", worst(s1), v1, "<= %g ms (every JPEG run)" % CRIT["a1_period_p99_ms"], "output period p99 from the receive times: " + ", ".join(jr) + "." + miss)
        crit("a3", worst(s3), v3, "<= %d" % CRIT["a3_missing_frames"], "outputs B32 publishes and TT does not (A-only), every JPEG run." + miss)
        crit("a4", worst(s4), v4, ">= max(%g x B32 %s, %g) Hz" % (CRIT["a4_rate_share"], fnum(base_rate, 3), CRIT["a4_rate_hz"]), "mean output rate from the receive times, every JPEG run." + miss)
    guarded(("a1", "a3", "a4"), group_a)

    # ---- a2: no client failure line in any TT node log ----
    def group_a2():
        bad, missing = [], []
        present = [r for r in TT_ROLES if r in runs]
        for role in present:
            d, meta = run_info(session, runs[role])
            counts = (meta or {}).get("node_log_counts")
            text = node_log_text(d)
            if counts is None or text is None:
                missing.append(role)
                continue
            n = {k: counts.get(k, 0) for k in TT_FAIL_KEYS}
            n.update(fail_lines(text))
            tot = sum(n.values())
            if tot:
                bad.append("%s: %d (%s)" % (role, tot, ", ".join("%s %d" % (k, v) for k, v in n.items() if v)))
        if not any(r in runs for r in ("tt_jpeg_1", "tt_lossless_1")):
            crit("a2", "INCOMPLETE", note="no TT run")
        else:
            crit("a2", "FAIL" if bad else ("INCOMPLETE" if missing else "PASS"), len(bad), "0 lines in every TT run",
                 "; ".join(bad) or ("no node log or log counts for " + ", ".join(missing) if missing else "no_reply, detection failed, -> Down, probation failed, stream restart, warm-up failed, stream jump, implausible box left out: all 0 in %d runs" % len(present)))
    guarded(("a2",), group_a2)

    # ---- b: strict format identity (TT against B32, both passes), with the rounding of the reply's velocity tolerated and bounded ----
    def group_b():
        ps = [(r, pair(r, "b32")) for r in ("tt_jpeg_1", "tt_lossless_1") if have(r)]
        if not ps:
            crit("b", "INCOMPLETE", note="no TT run")
            return
        if any(p is None for _r, p in ps) or "b32" not in runs:
            crit("b", "INCOMPLETE", note="no comparison of a TT run against B32, or no B32 run")
            return
        d32, _m = run_info(session, runs["b32"])
        slow = slow_share(os.path.join(d32, "bboxes.jsonl")) if d32 else None
        res["reported"]["b32_slow_share"] = slow
        oks, notes, shares = [], [], {}
        for r, p in ps:
            ok, problems, share = format_verdict(p["format"], slow)
            oks.append(ok)
            shares[r] = share
            notes += ["%s: %s" % (r, x) for x in problems[:3]]
        res["reported"]["twist_populated_differing_share"] = shares
        crit("b", "PASS" if all(oks) else "FAIL", [None if shares.get(r) is None else round(shares[r], 4) for r, _p in ps], "strict format identity in every TT pass, except `twist populated` of matched pairs <= B32's share of boxes below 0.5 mm/s, half the reply's resolution (%s) + %g" % (
            "-" if slow is None else "%.3f" % slow, CRIT["b_twist_round_margin"]), "; ".join(notes) or "type, frame_id, stamps, QoS, field population and value sets identical; twist-populated differences (the reply's 1 mm/s rounding) %s" % json.dumps({k: round(v, 4) for k, v in shares.items()}))
    guarded(("b",), group_b)

    # ---- c0: the instruments agree (not a TT result: a baseline that is off makes the cell UNDETERMINED) ----
    def group_c0():
        ref, rows = mt("ref", "b32"), [mt(b, a) for b, a in B32_REPEAT_PAIRS if pair(b, a) is not None]
        res["reported"]["ref_vs_b32"] = ref
        if ref is None:
            crit("c0", "INCOMPLETE", note="no fp32 reference against B32 (the instrument check)")
            return
        vals = [ref["recall"], ref["precision"]] + [x for m_ in rows if m_ for x in (m_["recall"], m_["precision"])]
        ok = all(v >= CRIT["c0_instrument_min"] for v in vals)      # revision 3 (F6): min() ignores a NaN, all(>=) does not
        res["reported"]["b32_repeat_min"] = None if not rows else min(min(m_["recall"], m_["precision"]) for m_ in rows if m_)
        crit("c0", "PASS" if ok else "UNDETERMINED", [ref["recall"], ref["precision"], res["reported"]["b32_repeat_min"]], ">= %g (fp32 reference and every B32 repeat pair against B32)" % CRIT["c0_instrument_min"],
             "recall, precision of the fp32 reference against B32, and the minimum over %d B32 repeat pairs" % len(rows) + ("" if ok else ": the baseline or the reference is anomalous, the TT numbers below do not mean what they should"))
    guarded(("c0",), group_c0)

    def drift_gate(names, kind, drift):
        """M1: a floor-relative criterion that would PASS is UNDETERMINED when the in-session floor differs from the frozen one (the instrument did not reproduce); a FAIL against the frozen floor stays a FAIL."""
        if not drift:
            return
        for k in names:
            if k in C and C[k]["status"] == "PASS":
                C[k] = dict(C[k], status="UNDETERMINED", note="FLOOR DRIFT (the in-session floor %s differs from the frozen one: %s): the PASS is not claimed. " % (kind, "; ".join(drift[:3])) + C[k]["note"])

    def floors_for(kind, b, a, keys=None):
        """(frozen floor, in-session floor, drift list); the criteria use the frozen one."""
        fz, live = (floors.get(cell) or {}).get(kind), mt(b, a)
        drift = floor_drift(fz, live, keys) if fz is not None and live is not None else []
        res["floor_drift"][kind] = drift if (fz is None or live is not None) else ["NOT CHECKED: no in-session proxy run of this floor"]
        return fz, live, drift

    def live_gate(names, kind, live):
        """Revision 3 (F2): the criteria are evaluated against the FROZEN floor whenever the TT numbers exist; when the in-session proxy run (the drift check) is missing a PASS cannot be claimed (INCOMPLETE, as
        before) but a FAIL against the frozen floor stays a FAIL (the rule of the drift check: a FAIL is never turned into anything else)."""
        if live is not None:
            return
        for k in names:
            if k in C and C[k]["status"] == "PASS":
                C[k] = dict(C[k], status="INCOMPLETE", note="NO IN-SESSION FLOOR (the bf16 proxy run of the floor %s is missing, so the drift check of the frozen floor could not be made): the PASS is not claimed. " % kind + C[k]["note"])

    def margin(name, tt_value, thr_value):
        res["margins"][name] = None if tt_value is None or thr_value is None else tt_value - thr_value

    # ---- c1..c6: lossless pass against B32, floor = the FROZEN bf16 proxy against B32 (the in-session proxy run is the drift check) ----
    def group_c():
        floor, floor_live, drift = floors_for("L", "bf16", "b32")
        tt = mt("tt_lossless_1", "b32")
        res["floor_L"], res["floor_L_in_session"], res["tt_lossless_vs_b32"] = floor, floor_live, tt
        names = ("c1", "c2", "c3", "c4", "c5", "c6")
        if floor is None or tt is None:
            why = "the frozen floor of this cell" if floor is None else "the lossless TT pass against B32"
            for k in names:
                crit(k, "INCOMPLETE" if (tt is None and not have("tt_lossless_1")) or floor is None else "UNDETERMINED", note="no pair: " + why + " (pair missing, or B32 has no box >= 0.2)")
            return
        thr = floor_thresholds(floor, (CRIT["c1_recall_min"], CRIT["c2_precision_min"], CRIT["c3_score_p95_cap"]), "L")
        res["thresholds"]["L"] = thr
        margin("c1", tt["recall"], thr["recall"])
        margin("c2", tt["precision"], thr["precision"])
        deg = " TT LIST EMPTY (no box in any frame): scored as 0." if tt["b_empty"] else ""
        crit("c1", "PASS" if tt["recall"] >= thr["recall"] else "FAIL", tt["recall"], ">= %s (frozen floor %s)" % (fnum(thr["recall"]), fnum(floor["recall"])), "card-rule recall at %g m of TT (lossless) against B32." % CRIT["radius_m"] + deg)
        crit("c2", "PASS" if tt["precision"] >= thr["precision"] else "FAIL", tt["precision"], ">= %s (frozen floor %s)" % (fnum(thr["precision"]), fnum(floor["precision"])), "card-rule precision." + deg)
        crit("c3", "PASS" if tt["score_p95"] is not None and tt["score_p95"] <= thr["score_p95"] else "FAIL", tt["score_p95"], "<= %s (frozen floor %s)" % (fnum(thr["score_p95"]), fnum(floor["score_p95"])),
             "score error p95 of the recalled pairs." + (" No matched pair, so no score error: FAIL." if tt["score_p95"] is None else ""))
        crit("c4", "PASS" if tt["centre_p95"] is not None and thr["centre_p95"] is not None and tt["centre_p95"] <= thr["centre_p95"] else "FAIL", tt["centre_p95"],
             "<= %s m (frozen floor %s + %g)" % (fnum(thr["centre_p95"]), fnum(floor["centre_p95"]), CRIT["c4_centre_margin_m"]), "BEV centre error p95 of matched pairs (single-greedy matching at the primary radius).")
        ok5 = (tt["yaw_deg_p95"] is not None and thr["yaw_deg_p95"] is not None and tt["yaw_deg_p95"] <= thr["yaw_deg_p95"]
               and tt["size_rel_p95"] is not None and thr["size_rel_p95"] is not None and tt["size_rel_p95"] <= thr["size_rel_p95"])
        crit("c5", "PASS" if ok5 else "FAIL", [tt["yaw_deg_p95"], tt["size_rel_p95"]], "yaw <= %s deg, size <= %s (frozen floor %s deg, %s)" % (fnum(thr["yaw_deg_p95"], 2), fnum(thr["size_rel_p95"]), fnum(floor["yaw_deg_p95"], 2), fnum(floor["size_rel_p95"])),
             "wrapped yaw error p95 (deg) and relative size error p95 (max of length, width, height) of matched pairs.")
        crit("c6", "PASS" if tt["class_agreement"] is not None and tt["class_agreement"] >= thr["class_agreement"] else "FAIL", tt["class_agreement"], ">= %s (frozen floor %s)" % (fnum(thr["class_agreement"]), fnum(floor["class_agreement"])),
             "share of class-agnostic matched pairs with equal published labels (UNKNOWN merges construction_vehicle, barrier and traffic_cone).")
        drift_gate(names, "L", drift)
        live_gate(names, "L", floor_live)
    guarded(("c1", "c2", "c3", "c4", "c5", "c6"), group_c)

    # ---- c9: TT lossless against the fp32 CPU reference, floor = the FROZEN bf16 proxy against the reference ----
    def group_c9():
        floor, floor_live, drift = floors_for("N", "bf16", "ref", ("recall", "precision", "score_p95"))
        tt = mt("tt_lossless_1", "ref")
        res["floor_N"], res["floor_N_in_session"], res["tt_lossless_vs_ref"] = floor, floor_live, tt
        if floor is None or tt is None:
            crit("c9", "INCOMPLETE" if (floor is None or not have("tt_lossless_1")) else "UNDETERMINED", note="no TT lossless against the reference pair, or no frozen floor of the cell")
            return
        thr = floor_thresholds(floor, (CRIT["c9_recall_min"], CRIT["c9_precision_min"], CRIT["c3_score_p95_cap"]), "N")
        res["thresholds"]["N"] = thr
        margin("c9 recall", tt["recall"], thr["recall"])
        margin("c9 precision", tt["precision"], thr["precision"])
        ok = tt["recall"] >= thr["recall"] and tt["precision"] >= thr["precision"] and tt["score_p95"] is not None and tt["score_p95"] <= thr["score_p95"]
        res["reported"]["card_gate_vs_ref"] = {"recall>=0.95": tt["recall"] >= 0.95, "precision>=0.95": tt["precision"] >= 0.95, "score_p95<=0.05": tt["score_p95"] is not None and tt["score_p95"] <= 0.05}
        crit("c9", "PASS" if ok else "FAIL", [tt["recall"], tt["precision"], tt["score_p95"]], "recall >= %s, precision >= %s, score p95 <= %s (frozen floor %s / %s / %s)" % (
            fnum(thr["recall"]), fnum(thr["precision"]), fnum(thr["score_p95"]), fnum(floor["recall"]), fnum(floor["precision"]), fnum(floor["score_p95"])),
            "TT lossless against the fp32 CPU reference (sanity: an independent implementation of the same network)." + (" TT LIST EMPTY: scored as 0." if tt["b_empty"] else ""))
        drift_gate(("c9",), "N", drift)
        live_gate(("c9",), "N", floor_live)
    guarded(("c9",), group_c9)

    # ---- c10: the lossless repeat is bit-identical ----
    def group_c10():
        g = load_json(os.path.join(session, "compare", cell, "guard_tt_lossless_2__tt_lossless_1.json"))
        if g is None:
            crit("c10", "INCOMPLETE", note="no exact comparison of the two lossless runs (guard_tt_lossless_2__tt_lossless_1.json)")
            return
        ident = g.get("frames_identical_ordered")
        ok = ident == CRIT["c10_identical_frames"] and g.get("frames_paired") == CRIT["c10_identical_frames"] and not g.get("objects_only_in_a") and not g.get("objects_only_in_b")
        crit("c10", "PASS" if ok else "FAIL", [ident, g.get("objects_only_in_a"), g.get("objects_only_in_b")], "%d of %d frames identical in published order, 0 objects only in one run" % (CRIT["c10_identical_frames"], CRIT["c10_identical_frames"]),
             "bevdet_trt_guard.py compare of tt_lossless_2 against tt_lossless_1 (every field bit for bit; also frames identical after sorting: %s)" % g.get("frames_identical_sorted"))
    guarded(("c10",), group_c10)

    # ---- j1..j3: the JPEG pass (deployment transport) against B32, floor = the FROZEN bf16 proxy on JPEG q95 pixels against B32 ----
    def group_j():
        floor, floor_live, drift = floors_for("J", "bf16_j95", "b32", ("recall", "precision", "score_p95"))
        tt = mt("tt_jpeg_1", "b32")
        res["floor_J"], res["floor_J_in_session"], res["tt_jpeg_vs_b32"] = floor, floor_live, tt
        names = ("j1", "j2", "j3")
        if floor is None or tt is None:
            for k in names:
                crit(k, "INCOMPLETE" if floor is None or not have("tt_jpeg_1") else "UNDETERMINED", note="no TT JPEG against B32 pair, or no frozen floor of the cell")
            return
        thr = floor_thresholds(floor, (CRIT["j1_recall_min"], CRIT["j2_precision_min"], CRIT["j3_score_p95_cap"]), "J")
        res["thresholds"]["J"] = thr
        margin("j1", tt["recall"], thr["recall"])
        margin("j2", tt["precision"], thr["precision"])
        crit("j1", "PASS" if tt["recall"] >= thr["recall"] else "FAIL", tt["recall"], ">= %s (frozen floor %s)" % (fnum(thr["recall"]), fnum(floor["recall"])), "card-rule recall of the JPEG q95 pass against B32. A statement about TRANSPORT-INDUCED change on top of an ideal bf16 implementation, NOT about the transport being harmless (see the reported JPEG sensitivity).")
        crit("j2", "PASS" if tt["precision"] >= thr["precision"] else "FAIL", tt["precision"], ">= %s (frozen floor %s)" % (fnum(thr["precision"]), fnum(floor["precision"])), "card-rule precision of the JPEG q95 pass against B32.")
        crit("j3", "PASS" if tt["score_p95"] is not None and tt["score_p95"] <= thr["score_p95"] else "FAIL", tt["score_p95"], "<= %s (frozen floor %s)" % (fnum(thr["score_p95"]), fnum(floor["score_p95"])), "score error p95 of the recalled pairs.")
        drift_gate(names, "J", drift)
        live_gate(names, "J", floor_live)
    guarded(("j1", "j2", "j3"), group_j)

    # ---- d: GPU hidden, every TT run ----
    def group_d():
        stat, notes = [], []
        for role in TT_ROLES:
            if role not in runs:
                continue
            d, meta = run_info(session, runs[role])
            s, why = gpu_hidden(d, meta) if d else ("INCOMPLETE", ["no run directory"])
            stat.append(s)
            notes.append("%s: %s (%s)" % (role, s, "; ".join(why)))
        sv = server_gpu_hidden(session)
        if sv is not None:
            stat.append(sv[0])
            notes.append(sv[1])
        crit("d", worst(stat) if stat else "INCOMPLETE", len(stat), "every TT run and the TT server container GPU-free", "; ".join(notes) or "no TT run")
    guarded(("d",), group_d)

    # ---- e: run completeness ----
    def group_e():
        status, note, details = completeness(runs, compare, session)
        res["completeness"] = details
        crit("e", status, len(details["problems"]), "0 problems: every run ok, %d outputs each, all comparisons paired all outputs" % CRIT["expected_outputs"], note)
    guarded(("e",), group_e)

    # ---- M4: a baseline that c0 calls anomalous cannot be the reference of a verdict: what reads B32 is UNDETERMINED, a FAIL can come only from criteria that do not read B32 ----
    if C.get("c0", {}).get("status") == "UNDETERMINED":
        for k in B32_READING:
            if k in C and C[k]["status"] in ("PASS", "FAIL"):
                C[k] = dict(C[k], status="UNDETERMINED", note="BASELINE ANOMALOUS (c0 UNDETERMINED): this criterion reads B32, it was %s before this rule. " % C[k]["status"] + (C[k]["note"] or ""))

    # ---- reported, not gated ----
    def group_reported():
        R = res["reported"]
        R["jpeg_vs_lossless"] = mt("tt_jpeg_1", "tt_lossless_1")
        R["jpeg_vs_ref_j95"] = mt("tt_jpeg_1", "ref_j95")
        R["jpeg_vs_bf16_j95"] = mt("tt_jpeg_1", "bf16_j95")
        R["jpeg_effect_on_proxy"] = mt("bf16_j95", "bf16")
        R["jpeg_effect_on_ref"] = mt("ref_j95", "ref")
        R["jpeg_repeat"] = mt("tt_jpeg_2", "tt_jpeg_1")
        R["jpeg_2_vs_b32"] = mt("tt_jpeg_2", "b32")
        R["lossless_vs_b32_1m"] = None if res.get("tt_lossless_vs_b32") is None else {"recall": res["tt_lossless_vs_b32"]["recall_1m"], "precision": res["tt_lossless_vs_b32"]["precision_1m"]}
        R["jpeg_vs_b32_1m"] = None if res.get("tt_jpeg_vs_b32") is None else {"recall": res["tt_jpeg_vs_b32"]["recall_1m"], "precision": res["tt_jpeg_vs_b32"]["precision_1m"]}
        R["lossless_vs_b32_other_variants"] = {r: mt("tt_lossless_1", r) for r in ("b32_r2", "b32_r3", "b32_r4") if pair("tt_lossless_1", r) is not None}
        R["floor_ref_fp32"] = mt("ref", "b32")
        # the fp32-class tier: the TT distance to B32 against the fp32 reference's own distance minus the margin (a statement, not a gate)
        F, T = R["floor_ref_fp32"], res.get("tt_lossless_vs_b32")
        if F and T:
            m = CRIT["floor_margin"]
            R["fp32_class"] = {"threshold_recall": F["recall"] - m, "threshold_precision": F["precision"] - m, "met": T["recall"] >= F["recall"] - m and T["precision"] >= F["precision"] - m,
                               "note": "TT lossless within the margin of the fp32 reference's own distance to B32 (NOT gated: bf16 activations are not expected to reach it, the bf16 proxy does not)"}
        # B16, the as-deployed fp16 engine: its own floor (precision alone / the reference against it); reported, not gated
        f16, t16 = mt("ref", "b16"), mt("tt_lossless_1", "b16")
        R["b16"] = {"floor_ref_vs_b16": f16, "b32_vs_b16": mt("b16", "b32"), "tt_lossless_vs_b16": t16, "tt_jpeg_vs_b16": mt("tt_jpeg_1", "b16"), "b16_repeat": mt("b16_r2", "b16")}
        if f16 and t16:
            m = CRIT["floor_margin"]
            R["b16"]["not_worse_than_floor_minus_margin"] = bool(t16["recall"] >= f16["recall"] - m and t16["precision"] >= f16["precision"] - m)
            R["b16"]["note"] = ("A weak statement: the floor is the fp32 reference's own distance to a defective engine (about 0.25 / 0.21 on 019 and 0.13 / 0.15 on 090); any correct model reaches it. "
                                "Reported because the as-deployed engine is the one the stock node ships; not gated.")
        R["strict_lossless_vs_b32"] = None if not res.get("tt_lossless_vs_b32") else {"recall": res["tt_lossless_vs_b32"]["strict_recall"], "precision": res["tt_lossless_vs_b32"]["strict_precision"]}
        R["single_greedy_lossless_vs_b32"] = None if not res.get("tt_lossless_vs_b32") else {"recall": res["tt_lossless_vs_b32"]["single_recall"], "precision": res["tt_lossless_vs_b32"]["single_precision"]}
        R["history_groups_lossless_vs_b32"] = None if not res.get("tt_lossless_vs_b32") else res["tt_lossless_vs_b32"]["history_groups"]
        R["tt_repeat_lossless_card"] = mt("tt_lossless_2", "tt_lossless_1")
        R["receive_period"] = {r: (runs_cmp.get(r) or {}).get("receive_period") for r in ("b32",) + TT_ROLES if r in runs_cmp}
        R["lat_next_set_ms"] = {}
        for r in ("b32",) + JPEG_ROLES + ("tt_lossless_1",):
            if r in runs:
                d, _m = run_info(session, runs[r])
                sj = load_json(os.path.join(d, "summary.json")) if d else None
                if sj:
                    R["lat_next_set_ms"][r] = sj.get("output_after_first_image_of_next_set_ms")
        R["warmup"] = {}
        for r in TT_ROLES:
            if r in runs:
                d, _m = run_info(session, runs[r])
                t = node_log_text(d) or ""
                m_ = re.search(r"bevdet tt: ready \(warm-up (\d+) ms, server total (\d+) ms, request (\d+) bytes\)", t)
                R["warmup"][r] = None if not m_ else {"warmup_ms": int(m_.group(1)), "server_total_ms": int(m_.group(2)), "request_bytes": int(m_.group(3))}
    try:
        group_reported()
    except GUARDED as e:
        res["reported"]["error"] = "the reported (not gated) numbers could not be read (%s: %s)" % (type(e).__name__, e)
    return res


GATED_CRITERIA = ("a1", "a2", "a3", "a4", "b", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c9", "c10", "j1", "j2", "j3", "d", "e")


def cell_verdict(res):
    return worst([res["criteria"].get(k, {"status": "INCOMPLETE"})["status"] for k in GATED_CRITERIA])


def contract_criterion(contract, manifest):
    """Criterion k (session level): the contract check against the real server, the first client of the window, has no FAIL."""
    if contract is None:
        return {"status": "INCOMPLETE", "value": None, "limit": "0 FAIL", "note": "no contract.json (the contract check did not run or was not copied into the session)"}
    failed, warned, kind = contract.get("failed"), contract.get("warned"), contract.get("kind")
    n = len(contract.get("checks") or [])
    if not isinstance(failed, int) or n == 0:
        return {"status": "INCOMPLETE", "value": None, "limit": "0 FAIL", "note": "contract.json has no check rows"}
    note = "%d checks, %d FAIL, %s WARN, server kind %s" % (n, failed, warned, kind)
    if kind != "chip":
        note += ": NOT the chip (a rehearsal or a stand-in): the device and numerics checks were only WARN"
    return {"status": "PASS" if failed == 0 else "FAIL", "value": [n, failed, warned], "limit": "0 FAIL of all checks (C0 to C10)", "note": note}


def deadline_rule(contract):
    """The rule of docs/phase3/bevdet-design.md 5.3 (a), decided BEFORE any replay from the contract check's idle round trips: 300 ms iff idle p99 <= 200 ms, else the cap 450 ms."""
    p99 = (((contract or {}).get("idle_roundtrip")) or {}).get("p99_ms")
    if p99 is None:
        return {"decision": "UNDETERMINED", "default_ms": CRIT["deadline_default_ms"], "note": "needs the contract check's idle round trips"}
    keep = p99 <= CRIT["deadline_idle_p99_ms"]
    return {"decision": "keep %d ms" % CRIT["deadline_default_ms"] if keep else "use %d ms" % CRIT["deadline_cap_ms"], "idle_p99_ms": p99,
            "note": "the loaded-host legs of the rule (loaded p99 <= 250 ms, loaded max < 300 ms) are reported, not decided before the replays"}


def exit_verdict(cells, contract_c):
    """The worst of every gated cell present and of k. A gated cell that is missing from the manifest makes the verdict INCOMPLETE at best, but a FAIL that exists is never hidden by it (M3)."""
    gated = [cells[c]["verdict"] for c in GATED_CELLS if c in cells]
    w = worst(gated + [contract_c["status"]])
    if len(gated) < len(GATED_CELLS):
        return "FAIL" if w == "FAIL" else "INCOMPLETE"
    return w


NUMERIC_DEVIATION = "[numeric] "      # the matrix writes this prefix for every departure that changes a number, a deadline, a rate, an instrument or the way a result is chosen (M5)


def numeric_deviations(deviations):
    return [d[len(NUMERIC_DEVIATION):] for d in deviations if d.startswith(NUMERIC_DEVIATION)]


def headline(verdict, cells, kc, deviations):
    """The words printed for the exit verdict (M5, m8, m10). A PASS is only 'within the pre-registered tolerance of the bf16 floor'; a numeric deviation makes either verdict 'NOT UNDER PRE-REGISTERED CONDITIONS'."""
    nd = numeric_deviations(deviations)
    if nd:
        return "%s (NOT UNDER PRE-REGISTERED CONDITIONS: %s)" % (verdict, "; ".join(nd)[:700])
    if verdict == "PASS":
        return "PASS (within the pre-registered tolerance of the bf16 floor; see section 7 of docs/phase3/bevdet-criteria.md for what that does not mean)"
    if verdict == "FAIL":
        bad = {k for c in cells.values() for k in GATED_CRITERIA if c["criteria"].get(k, {"status": "INCOMPLETE"})["status"] == "FAIL"} | ({"k"} if kc["status"] == "FAIL" else set())
        notpass = {k for c in cells.values() for k in GATED_CRITERIA if c["criteria"].get(k, {"status": "INCOMPLETE"})["status"] != "PASS"} | ({"k"} if kc["status"] != "PASS" else set())
        if bad == {"c10"} and notpass == {"c10"}:      # revision 3 (F7): the c10-only wording is used only when EVERY other criterion is PASS
            return "FAIL (only c10, the determinism criterion of the lossless repeat: a finding about the server or the node, not about accuracy)"
        if bad == {"c10"}:
            return "FAIL (c10, the determinism criterion of the lossless repeat, is the only FAIL, but these criteria are not PASS either: %s; read the criteria table)" % ", ".join(sorted(notpass - {"c10"}))
    return verdict
# ==== FROZEN LOGIC END


def crit_block_hash(source_text):
    """sha256 (hex, first 16 characters) of the text from the line `CRIT = {` up to and including the first `}` that ends a line: the block of the pre-registered numbers."""
    a = source_text.index("\nCRIT = {\n") + 1          # the line that starts the block (not a mention of it inside the header text)
    b = source_text.index("}\n", a) + 2
    return hashlib.sha256(source_text[a:b].encode("utf-8")).hexdigest()[:16]


def logic_block_hash(source_text):
    """sha256 prefix of every line between the two marker comment lines (the markers themselves included)."""
    a = source_text.index("\n# ==== FROZEN LOGIC " + "BEGIN") + 1
    end = "\n# ==== FROZEN LOGIC " + "END"
    b = source_text.index(end, a) + len(end)
    return hashlib.sha256(source_text[a:b].encode("utf-8")).hexdigest()[:16]


RUNTIME_FUNCS = ("worst", "metrics", "floor_drift", "fail_lines", "parse_gpu_apps", "gpu_hidden", "server_gpu_hidden", "completeness", "slow_share", "format_verdict", "floor_thresholds", "evaluate_cell",
                 "cell_verdict", "contract_criterion", "deadline_rule", "exit_verdict", "headline")
RUNTIME_CONSTS = ("GATED_CELLS", "FROZEN_FLOORS", "DRIFT_KEYS", "B32_READING", "ORDER", "TT_ROLES", "JPEG_ROLES", "E_RUN_ROLES", "E_PAIRS", "TT_FAIL_KEYS", "TT_FAIL_TEXTS", "PAIRS", "GUARD_PAIRS", "B32_REPEAT_PAIRS", "GATED_CRITERIA")


def runtime_digest():
    """Revision 3 (F1): sha256 prefix of what is IN FORCE when the report runs: CRIT, the frozen constants and the source of the frozen functions as they are bound in this module now. The two block hashes read
    the TEXT of the file, so a redefinition after the END marker (`CRIT["c4_centre_margin_m"] = 0.5`, a second `def worst`) leaves them unchanged; this digest does not. None when the source cannot be read."""
    import inspect
    try:
        h = hashlib.sha256()
        h.update(json.dumps({"CRIT": CRIT, **{k: globals()[k] for k in RUNTIME_CONSTS}}, sort_keys=True, default=list).encode("utf-8"))
        for n in RUNTIME_FUNCS:
            h.update(inspect.getsource(globals()[n]).encode("utf-8"))
        return h.hexdigest()[:16]
    except (OSError, TypeError, KeyError):
        return None


def integrity_notes(check, git, contract, man):
    """Revision 3 (F1, F5): facts that say the verdict above was NOT computed by the frozen criteria in a clean checkout, or that the contract check was not the chip's in a session that claims to be real. They are
    printed after the headline and in `unexplained`; they never change a status."""
    L = []
    if not check["unchanged"]:
        L.append("the CRIT / FROZEN LOGIC hashes CHANGED since the pre-registration")
    if check.get("runtime_digest_now") != check.get("runtime_digest_preregistered"):
        L.append("the criteria IN FORCE at run time (digest %s) are not the pre-registered ones (%s): a redefinition after the frozen block, or an edit not yet re-recorded" % (check.get("runtime_digest_now"), check.get("runtime_digest_preregistered")))
    if git and git.get("dirty_or_untracked"):
        L.append("criteria / measurement-chain files dirty or untracked at report time: %s" % "; ".join(git["dirty_or_untracked"][:6]))
    kind = (contract or {}).get("kind")
    if contract is not None and not man.get("fake_server") and kind != "chip":
        L.append("criterion k: the contract check ran against a server of kind '%s', not the chip, in a session that is not marked as a rehearsal" % kind)
    return L


def own_hashes():
    try:
        with open(os.path.abspath(__file__), encoding="utf-8") as fh:
            t = fh.read()
        return crit_block_hash(t), logic_block_hash(t)
    except (OSError, ValueError):
        return None, None


def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


def git_info(path_hint):
    """Commit facts of the criteria files (read-only git): the commit that last touched them and whether they are clean."""
    out = {}
    try:
        where = os.environ.get("TTAW_P3C_REPO") or os.path.dirname(os.path.abspath(path_hint))      # phase3c_matrix.sh exports the checkout: the report runs from a frozen copy outside it
        root = subprocess.run(["git", "-C", where, "rev-parse", "--show-toplevel"], capture_output=True, text=True, timeout=20).stdout.strip()
        if not root:
            return None
        files = list(CRITERIA_FILES)
        st = subprocess.run(["git", "-C", root, "status", "--porcelain", "--"] + files, capture_output=True, text=True, timeout=20).stdout
        log = subprocess.run(["git", "-C", root, "log", "-1", "--format=%H %cI", "--", files[0]], capture_output=True, text=True, timeout=20).stdout.strip()
        out = {"dirty_or_untracked": [l for l in st.splitlines() if l.strip()], "last_commit_of_report": log or None}
    except (OSError, subprocess.SubprocessError):
        return None
    return out


# ----------------------------------------------------------------------------------------------------------------- unexplained
def unexplained(session, man, cells):
    """Everything the pre-registration has no rule for and the lead must explain before any claim: runs with more than one attempt or a status other than ok, ERROR / WARN lines of the TT node
    logs, deviations, missing comparisons, criteria that are not PASS. An empty list is NOT a claim that nothing went wrong."""
    L = []
    for r in man.get("runs", []):
        if r.get("status") != "ok":
            L.append("run %s/%s has status %s (%s)" % (r.get("cell"), r.get("role"), r.get("status"), r.get("reason")))
        elif (r.get("attempt") or 1) > 1:
            L.append("run %s/%s needed %s attempts (the earlier attempts did not complete: an infrastructure failure; they are listed under discarded attempts)" % (r.get("cell"), r.get("role"), r.get("attempt")))
    for r in man.get("runs_discarded", []):
        L.append("discarded attempt %s attempt %s status %s (%s): the FIRST completed attempt of a run is the run, a later one never replaces it" % (r.get("id"), r.get("attempt"), r.get("status"), r.get("reason")))
    for dv in man.get("deviations", []):
        L.append("deviation: " + dv)
    seen_roles = {(r.get("cell"), r.get("role")) for r in man.get("runs", [])}
    for cell in GATED_CELLS:
        for role in TT_ROLES:
            if (cell, role) not in seen_roles:
                L.append("gated cell %s has no run %s" % (cell, role))
    for r in man.get("runs", []):
        if not str(r.get("role", "")).startswith("tt_") or r.get("status") not in ("ok", "bad_result"):
            continue
        d = os.path.join(session, r["dir"]) if r.get("dir") else None
        t = node_log_text(d) if d else None
        if t is None:
            continue
        lines = [l.strip() for l in t.splitlines() if "[ERROR]" in l or "[WARN]" in l or "Traceback" in l]
        for l in lines[:6]:
            L.append("%s/%s node log: %s" % (r.get("cell"), r.get("role"), l[:200]))
        if len(lines) > 6:
            L.append("%s/%s node log: %d more ERROR/WARN lines" % (r.get("cell"), r.get("role"), len(lines) - 6))
    for cell, c in cells.items():
        for k, v in c["criteria"].items():
            if k in GATED_CRITERIA and v["status"] != "PASS":
                L.append("%s %s is %s: %s" % (cell, k, v["status"], (v["note"] or "")[:160]))
        if c["reported"].get("error"):
            L.append("%s: %s" % (cell, c["reported"]["error"]))
    return L


# ----------------------------------------------------------------------------------------------------------------- the whole session
def evaluate_session(session):
    man = load_json(os.path.join(session, "manifest.json"))
    if man is None:
        raise ValueError("%s has no readable manifest.json" % session)
    contract = load_json(os.path.join(session, "contract", "contract.json"))
    by_cell = {}
    for r in man.get("runs", []):
        by_cell.setdefault(r["cell"], {})[r["role"]] = r
    cells = {}
    for cell in sorted(by_cell):
        compare = load_json(os.path.join(session, "compare", cell, "compare.json"))
        cells[cell] = evaluate_cell(cell, by_cell[cell], compare, session)
        cells[cell]["verdict"] = cell_verdict(cells[cell])
    kc = contract_criterion(contract, man)
    plan = {"table_exists": bool(cells), "gpu_free": all(c["criteria"].get("d", {}).get("status") == "PASS" for c in cells.values()) if cells else False}
    plan["verdict"] = "table present and GPU hidden in every TT run: %s (says nothing about accuracy)" % ("yes" if plan["table_exists"] and plan["gpu_free"] else "no")
    if man.get("fake_server"):
        plan["verdict"] = "not applicable (rehearsal: the TT server was a fake)"
    elif numeric_deviations(man.get("deviations", [])):
        plan["verdict"] = "not applicable (numeric deviations from the pre-registered conditions: see the deviation list)"
    ch, lh = own_hashes()
    check = {"crit_sha256_16_now": ch, "crit_sha256_16_preregistered": PREREGISTERED_CRIT_SHA16, "logic_sha256_16_now": lh, "logic_sha256_16_preregistered": PREREGISTERED_LOGIC_SHA16,
             "unchanged": ch == PREREGISTERED_CRIT_SHA16 and lh == PREREGISTERED_LOGIC_SHA16, "runtime_digest_now": runtime_digest(), "runtime_digest_preregistered": PREREGISTERED_RUNTIME_SHA16}
    ev = exit_verdict(cells, kc)
    git = git_info(__file__)
    integrity = integrity_notes(check, git, contract, man)
    hl = headline(ev, cells, kc, man.get("deviations", []))
    if integrity:
        hl += " [INTEGRITY: %s]" % "; ".join(integrity)
    unexp = unexplained(session, man, cells)
    for cell in cells:      # revision 3 (S2-F11): one bevdet_compare.sh process reads all runs of a cell; when it died there is no compare.json and every numeric criterion of the cell is INCOMPLETE: say why
        if load_json(os.path.join(session, "compare", cell, "compare.json")) is None:
            tail = (read_text(os.path.join(session, "console", "compare_%s.txt" % cell)) or "no console/compare_%s.txt" % cell).strip().splitlines()[-3:]
            unexp.append("cell %s has no compare.json (bevdet_compare.sh failed or did not run; one unreadable run kills the comparison of the whole cell; console/compare_%s.txt ends: %s)" % (cell, cell, " | ".join(t.strip()[:160] for t in tail)))
    if kc["status"] != "PASS":
        unexp.append("k is %s: %s" % (kc["status"], (kc["note"] or "")[:200]))
    unexp += ["INTEGRITY: " + x for x in integrity]
    return {"session": session, "revisions": REVISIONS, "crit": CRIT, "hash_check": check, "integrity": integrity, "exit_condition": {"gated_cells": list(GATED_CELLS), "present": [c for c in GATED_CELLS if c in cells], "verdict": ev,
                                                                                                          "headline": hl},
            "contract_criterion": kc, "plan_wording": plan, "cells": cells, "deadline_rule": deadline_rule(contract), "contract": None if contract is None else {k: contract.get(k) for k in ("kind", "failed", "warned", "idle_roundtrip", "first_real_request_ms", "new_calibration_ms")},
            "unexplained": unexp, "git": git,
            "manifest_summary": {"runs": len(man.get("runs", [])), "deviations": man.get("deviations", []), "fake_server": man.get("fake_server"), "jpeg_timeout_ms": man.get("jpeg_timeout_ms"),
                                 "lossless_timeout_ms": man.get("lossless_timeout_ms"), "session_started_utc": man.get("started_utc"), "criteria_commit": man.get("criteria_commit"),
                                 "ref_threads": man.get("ref_threads"), "cpu_model": man.get("cpu_model"), "runs_discarded": man.get("runs_discarded", []), "criteria_diff_vs_freeze_tag": man.get("criteria_diff_vs_freeze_tag")}}


def render_md(rep):
    ms = rep["manifest_summary"]
    L = ["# Phase 3c: BEVDet on Tenstorrent versus TensorRT - report", ""]
    if ms.get("fake_server"):
        L += ["> **REHEARSAL, NOT A TT RESULT.** The TT server of this session was a fake (%s): no chip was used, every TT row below is the output of that stand-in run through the real patched node. "
              "What this session proves is the harness, not the model." % ms["fake_server"], ""]
    hc = rep["hash_check"]
    L += ["Session `%s`. **These criteria are OURS** (the PLAN has no numeric target); they were written down in `phase3c_report.py` (revision %d) before any TT BEVDet output existed, with the disclosure of the TensorRT-only "
          "and chip-free data that had been seen (docs/phase3/bevdet-criteria.md section 1)." % (rep["session"], rep["revisions"]),
          "CRIT block sha256 prefix %s (pre-registered %s), FROZEN LOGIC block %s (pre-registered %s): **%s**." % (hc["crit_sha256_16_now"], hc["crit_sha256_16_preregistered"], hc["logic_sha256_16_now"], hc["logic_sha256_16_preregistered"],
                                                                                                         "unchanged" if hc["unchanged"] else "CHANGED SINCE THE PRE-REGISTRATION: the criteria of this report are not the pre-registered ones")
          + " Runtime digest of the criteria in force %s (pre-registered %s): **%s**." % (hc.get("runtime_digest_now"), hc.get("runtime_digest_preregistered"), "unchanged" if hc.get("runtime_digest_now") == hc.get("runtime_digest_preregistered") else "DIFFERENT"),
          "Criteria commit recorded by the matrix: %s. Git now: %s" % (ms.get("criteria_commit") or "none recorded", json.dumps(rep["git"]) if rep.get("git") else "not available"), ""]
    L += ["## Exit condition (pre-registered): **%s**" % rep["exit_condition"].get("headline", rep["exit_condition"]["verdict"]), "",
          "> **A PASS means** that, on 15 outputs of two PandaSet scenes (019 and 090), the TT BEVDet agreement with the stock node's **fp32** TensorRT engine (card rule, 0.5 m, band >= 0.2, both nodes at score threshold 0.1) is not worse than the "
          "frozen agreement of an emulated whole-network-bfloat16 implementation minus 0.02, and the geometry, score, class, format, rate, client-failure and GPU-hidden checks hold, and the contract check passed against the real server. "
          "**A PASS does not mean** that TT reproduces the fp32 engine (the fp32-class tier is printed below and is expected not to be met), that TT matches the as-deployed fp16 engine (a defective engine), that the JPEG q95 transport is acceptable "
          "(an ideal implementation loses 8 to 17 percent of the boxes >= 0.2 at 0.5 m to it), that detection quality is good (the model is off-distribution on this rig), that the result holds on other scenes, another day or a loaded host, or that the "
          "margin 0.02 is tight (it is about the size of the numerics spread, section 3 of the criteria). **A FAIL means** that at least one pre-registered criterion was missed under the conditions of the manifest; a recall or precision FAIL by less than the "
          "numerics spread (%.4f) is inconclusive pending a second scene, not a defect. With a numeric deviation in the list neither verdict is under the pre-registered conditions." % NUMERICS_SPREAD, "",
          "Gated cells: %s (present: %s). FAIL > INCOMPLETE > UNDETERMINED > PASS over the criteria %s of every gated cell and the contract criterion k. Reported, not gated: the fp32-class tier, the B16 rows, "
          "1.0 m, strict and single-greedy readings, the JPEG repeat, per-class and first-8-versus-later splits, timing." % (", ".join(rep["exit_condition"]["gated_cells"]), ", ".join(rep["exit_condition"]["present"]) or "none", ", ".join(GATED_CRITERIA)), "",
          "The PLAN's wording (\"a TT-versus-TensorRT comparison table per module, each module GPU-free\"), reported separately from the pre-registered verdict: **%s**." % rep["plan_wording"]["verdict"], ""]
    kc = rep["contract_criterion"]
    rows = [["session", "k contract check", kc["status"], fmt(kc["value"]) if not isinstance(kc["value"], list) else ", ".join(fmt(x) for x in kc["value"]), kc["limit"], kc["note"][:160]]]
    for cell, c in rep["cells"].items():
        for k, v in c["criteria"].items():
            val = v["value"]
            val = ", ".join(fmt(x) for x in val) if isinstance(val, list) else fmt(val)
            rows.append([cell + (" (gated)" if c["gated"] else ""), k, v["status"], val, v["limit"] or "", (v["note"] or "")[:160]])
    L += ["## Criteria per cell", "", "| cell | criterion | result | value | limit | note |", "| --- | --- | --- | --- | --- | --- |"]
    L += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    for cell, c in rep["cells"].items():
        L += ["", "Cell verdict **%s**: %s" % (cell, c["verdict"])]
    L += ["", "## Floors and TT against B32 (card rule, %g m, band >= %g, same class, both lists at node threshold 0.1)" % (CRIT["radius_m"], CRIT["band_lo"]), "",
          "| cell | pair | recall | precision | score p95 | centre p95 m | yaw p95 deg | size rel p95 | class agreement | 1.0 m recall / precision | strict recall / precision | A >= 0.2 | B >= 0.2 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        R = c["reported"]
        for name, m in (("floor L (FROZEN): bf16 proxy vs B32", c.get("floor_L")), ("floor L in session (drift check)", c.get("floor_L_in_session")), ("TT lossless vs B32 (gated)", c.get("tt_lossless_vs_b32")), ("instrument: fp32 ref vs B32", R.get("ref_vs_b32")),
                        ("floor N (FROZEN): bf16 proxy vs ref", c.get("floor_N")), ("floor N in session", c.get("floor_N_in_session")),
                        ("TT lossless vs ref (gated)", c.get("tt_lossless_vs_ref")), ("floor J (FROZEN): bf16 proxy JPEG q95 vs B32", c.get("floor_J")), ("floor J in session", c.get("floor_J_in_session")), ("TT JPEG vs B32 (gated)", c.get("tt_jpeg_vs_b32")),
                        ("TT JPEG vs TT lossless", R.get("jpeg_vs_lossless")), ("TT JPEG vs ref JPEG q95", R.get("jpeg_vs_ref_j95")), ("TT JPEG vs bf16 proxy JPEG q95", R.get("jpeg_vs_bf16_j95")),
                        ("JPEG effect on the bf16 proxy", R.get("jpeg_effect_on_proxy")), ("JPEG effect on the fp32 ref", R.get("jpeg_effect_on_ref")), ("TT lossless repeat", R.get("tt_repeat_lossless_card")),
                        ("TT JPEG repeat", R.get("jpeg_repeat")), ("TT JPEG r2 vs B32", R.get("jpeg_2_vs_b32"))):
            if m:
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s | %s | %s |" % (cell, name, fmt(m["recall"]), fmt(m["precision"]), fmt(m["score_p95"]), fmt(m["centre_p95"]), fmt(m["yaw_deg_p95"], 2), fmt(m["size_rel_p95"]),
                                                                                                    fmt(m["class_agreement"]), fmt(m.get("recall_1m")), fmt(m.get("precision_1m")), fmt(m.get("strict_recall")), fmt(m.get("strict_precision")), fmt(m.get("n_a")), fmt(m.get("n_b"))))
    L += ["", "Thresholds derived from the FROZEN floors (FROZEN_FLOORS in phase3c_report.py, margin %g): " % CRIT["floor_margin"] + "; ".join("%s %s: %s" % (cell, k, json.dumps({kk: (None if vv is None else round(vv, 4)) for kk, vv in v.items()})) for cell, c in rep["cells"].items() for k, v in c["thresholds"].items()), ""]
    for cell, c in rep["cells"].items():
        dr = c.get("floor_drift") or {}
        L.append("Floor drift check, %s (in-session proxy run against the frozen floor, tolerance %g): %s" % (cell, CRIT["floor_drift_tol"], "; ".join("%s: %s" % (k, "reproduced" if not v else "DRIFT " + ", ".join(v)) for k, v in sorted(dr.items())) or "not checked"))
        mg = c.get("margins") or {}
        if mg:
            L.append("Margin to the threshold, %s (TT minus threshold; a recall or precision FAIL smaller than %.4f in size is inside the measured numerics spread of the floor): %s" % (cell, NUMERICS_SPREAD, ", ".join("%s %+.4f" % (k, v) for k, v in sorted(mg.items()) if v is not None)))
    L.append("")
    L += ["## Reported, not gated", ""]
    for cell, c in rep["cells"].items():
        R = c["reported"]
        L.append("**%s**" % cell)
        fc = R.get("fp32_class")
        if fc:
            L.append("- fp32-class tier: TT lossless vs B32 within the margin of the fp32 reference's own distance (>= %.4f / %.4f): **%s**" % (fc["threshold_recall"], fc["threshold_precision"], "met" if fc["met"] else "not met"))
        b16 = R.get("b16") or {}
        if b16.get("tt_lossless_vs_b16"):
            t, f = b16["tt_lossless_vs_b16"], b16["floor_ref_vs_b16"]
            L.append("- B16 (as-deployed fp16 engine, not gated): TT lossless vs B16 recall / precision %s / %s; floor (fp32 reference vs B16) %s / %s; B32 vs B16 %s / %s; no worse than floor - margin: **%s**. %s" % (
                fmt(t["recall"]), fmt(t["precision"]), fmt(f and f["recall"]), fmt(f and f["precision"]), fmt((b16.get("b32_vs_b16") or {}).get("recall")), fmt((b16.get("b32_vs_b16") or {}).get("precision")),
                b16.get("not_worse_than_floor_minus_margin"), b16.get("note", "")))
        L.append("- other B32 variants (r2..r4), TT lossless recall / precision: %s" % (json.dumps({k: [fmt(v["recall"]), fmt(v["precision"])] for k, v in (R.get("lossless_vs_b32_other_variants") or {}).items()}) or "none"))
        L.append("- single-greedy reading of the tool (lossless vs B32): %s; strict: %s; first-8 / later outputs: %s" % (json.dumps(R.get("single_greedy_lossless_vs_b32")), json.dumps(R.get("strict_lossless_vs_b32")), json.dumps(R.get("history_groups_lossless_vs_b32"))))
        L.append("- receive period (B32 and TT): %s" % json.dumps(R.get("receive_period")))
        L.append("- node latency after the next set's first image (ms, p50 / p95 / max): %s; warm-up: %s" % (json.dumps({k: (v and [v.get("p50"), v.get("p95"), v.get("max")]) for k, v in (R.get("lat_next_set_ms") or {}).items()}), json.dumps(R.get("warmup"))))
    L += ["", "## Run completeness (criterion e: what the other criteria were computed from)", "",
          "| cell | run | status | attempt | frames in | outputs | expected | process died lines | ready line | failed | duplicate stamps |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        for r in (c.get("completeness") or {}).get("runs", []):
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (cell, r["role"], r["status"], fmt(r["attempt"]), fmt(r["frames_in"]), fmt(r["outputs"]), fmt(r["expected"]), fmt(r["process_died"]), fmt(r["ready_line"]), (r["failed"] or "-")[:80], fmt(r["duplicate_stamps"])))
    L += ["", "| cell | pair (B against A) | outputs paired | only in A | only in B | complete |", "| --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        for r in (c.get("completeness") or {}).get("pairs", []):
            L.append("| %s | %s against %s | %s | %s | %s | %s |" % (cell, r["b"], r["a"], fmt(r["frames_paired"]), fmt(r["a_only"]), fmt(r["b_only"]), fmt(r["complete"])))
    L += ["", "## Deadline rule (decided before any replay from the contract check)", "", "```", json.dumps(rep["deadline_rule"], indent=1), "```",
          "Deadlines actually used: JPEG pass %s ms, lossless pass %s ms." % (fmt(ms.get("jpeg_timeout_ms")), fmt(ms.get("lossless_timeout_ms"))), ""]
    L += ["## Unexplained (everything the pre-registration has no rule for: explain each before any claim; an empty list is not a claim that nothing went wrong)", ""]
    L += ["- " + u for u in rep["unexplained"]] or ["- none"]
    L += ["", "## Discarded attempts (the first completed attempt of a run is the run; a later one never replaces it)", ""]
    L += ["- %s attempt %s: %s (%s), directory %s" % (r.get("id"), r.get("attempt"), r.get("status"), r.get("reason"), r.get("dir")) for r in ms.get("runs_discarded") or []] or ["- none"]
    L += ["", "## Run counts", "", "%d runs in the manifest; deviations: %s" % (ms["runs"], "; ".join(ms["deviations"]) or "none"),
          "Reference threads %s (pre-registered %s); host CPU: %s; criteria diff against the freeze tag: %s" % (ms.get("ref_threads"), CRIT["ref_threads"], ms.get("cpu_model") or "not recorded", ms.get("criteria_diff_vs_freeze_tag") or "none recorded"), ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--crit-hash", action="store_true", help="print the sha256 prefixes of the CRIT block and the FROZEN LOGIC block of this file, the runtime digest of the criteria in force, and the pre-registered values (exit 3 if any differs)")
    ap.add_argument("--pairs", action="store_true", help="print the comparison pairs B:A:kind, one per line")
    ap.add_argument("--print-crit", action="store_true", help="print the numbers of CRIT as key=value lines")
    ap.add_argument("--print-files", action="store_true", help="print the files of the measurement chain and the criteria, one per line")
    a = ap.parse_args(argv)
    if a.print_crit:
        for k, v in CRIT.items():
            print("%s=%s" % (k, v))
        return 0
    if a.print_files:
        for f in CRITERIA_FILES:
            print(f)
        return 0
    if a.pairs:
        for b, x, k in PAIRS:
            print("%s:%s:%s" % (b, x, k))
        return 0
    if a.crit_hash:
        ch, lh = own_hashes()
        rd = runtime_digest()
        same = (ch, lh, rd) == (PREREGISTERED_CRIT_SHA16, PREREGISTERED_LOGIC_SHA16, PREREGISTERED_RUNTIME_SHA16)
        print("CRIT block sha256 prefix:         %s\npre-registered:                   %s\nFROZEN LOGIC block sha256 prefix: %s\npre-registered:                   %s\n"
              "runtime digest in force:          %s\nruntime digest pre-registered:    %s\n%s" % (ch, PREREGISTERED_CRIT_SHA16, lh, PREREGISTERED_LOGIC_SHA16, rd, PREREGISTERED_RUNTIME_SHA16, "unchanged" if same else "CHANGED"))
        return 0 if same else 3
    if a.selftest:
        return selftest()
    if not a.session:
        ap.error("--session DIR or --selftest")
    try:
        rep = evaluate_session(a.session)
    except ValueError as e:
        print("phase3c_report.py: %s" % e, file=sys.stderr)
        return 1
    out = a.out or a.session
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(render_md(rep) + "\n")
    print(render_md(rep))
    return 0


# ----------------------------------------------------------------------------------------------------------------- self-test
def _stats(p95, n=100):
    return {"n": n, "mean": p95 / 2, "p50": p95 / 3, "p95": p95, "p99": p95, "max": p95 * 1.2, "min": 0.0}


def _comp(b, a, recall, precision, score_p95=0.01, centre=0.01, yaw_rad=0.05, size=0.01, cls=0.999, n_a=1000, n_b=1000, paired=15, a_only=0, b_only=0, identical=True, complete=True,
          r1=None, p1=None, strict=None, single=None, fmt_diffs=None):
    r1 = recall if r1 is None else r1
    p1 = precision if p1 is None else p1
    card = lambda r, p: {"threshold": 0.2, "n_a": n_a, "recalled": int(round(r * n_a)), "recall": r, "n_b": n_b, "precise": int(round(p * n_b)), "precision": p, "score_err_max": None if score_p95 is None else score_p95 * 3, "score_err_p95": score_p95}
    return {"a": a, "b": b, "name": "%s vs %s" % (b, a), "kind": "x", "primary_dist_m": 0.5,
            "frames": {"a_total": paired + a_only, "b_total": paired + b_only, "paired": paired, "a_only": a_only, "b_only": b_only, "a_duplicates": 0, "b_duplicates": 0},
            "match_by_distance_m": {"0.5": {"ge0.2": {"n_a": n_a, "recall": (single or (recall, precision))[0], "n_b": n_b, "precision": (single or (recall, precision))[1]}}},
            "card_rule_by_distance_m": {"0.5": card(recall, precision), "1": card(r1, p1)},
            "strict_both_cut_at_0.2_by_distance_m": {"0.5": {"n_a": n_a, "recall": (strict or (recall, precision))[0], "n_b": n_b, "precision": (strict or (recall, precision))[1]}},
            "errors_matched_pairs_ge0.2": {"center_bev_m": _stats(centre) if centre is not None else {"n": 0}, "yaw_rad": _stats(yaw_rad), "length_rel": _stats(size), "width_rel": _stats(size * 0.6), "height_rel": _stats(size * 0.4), "score": _stats(score_p95 or 0.0)},
            "class_agreement_at_primary_dist": {"agreement": cls}, "bevdet_velocity_vector_error_mps": {"ge0.2": _stats(0.5)},
            "format": {"strict_identical": identical and not fmt_diffs, "differences": list(fmt_diffs or []) if (identical and fmt_diffs) else ([] if identical else ["field x"])},
            "per_frame": {"complete": complete, "paired_outputs": paired, "history_groups": {"first_8_outputs_history_filling": {"frames": 8, "recall": recall, "precision": precision}}}}


BASE = dict(
    floor_L=(0.969, 0.970, 0.0094, 0.0101, 0.0912, 0.0093, 0.9992), floor_N=(0.9687, 0.9700, 0.0094, 0.0099, 0.0889, 0.0092, 0.9992), floor_J=(0.9082, 0.9105, 0.0280, 0.0274, 0.3097, 0.0231, 0.9982),
    tt_L=(0.965, 0.965, 0.0100, 0.0110, 0.0950, 0.0100, 0.999), tt_N=(0.965, 0.965, 0.0100, 0.0110, 0.0950, 0.0100, 0.999), tt_J=(0.900, 0.905, 0.0300, 0.0290, 0.3200, 0.0240, 0.998),
    ref_b32=(0.9987, 0.9974), repeat=(1.0, 1.0), jpeg_p99=505.0, jpeg_rate=2.0, b32_rate=2.008, a_only=0, identical=True, counts={}, cuda=0, env_nv="", env_cuda="", apps="", with_jpeg=True, with_bf16=True,
    with_repeat=True, with_guard=True, twist_share=0.0, fmt_extra=(), guard_identical=15, texts=(), ready=True, b32_p50=253.0, n_out=15, paired=15, status_tt="ok", meta_extra=None,
    live_L=None, live_N=None, live_J=None, skip_roles=())


def _floor_dict(t):
    """A floor tuple of the synthetic cells (recall, precision, score p95, centre p95, yaw p95 in RADIANS, size p95, class agreement) as the metrics dict the report's floors use."""
    return {"recall": t[0], "precision": t[1], "score_p95": t[2], "centre_p95": t[3], "yaw_deg_p95": math.degrees(t[4]), "size_rel_p95": t[5], "class_agreement": t[6]}


def _floor_tuple(f):
    return (f["recall"], f["precision"], f["score_p95"], f["centre_p95"], math.radians(f["yaw_deg_p95"]), f["size_rel_p95"], f["class_agreement"])


def _synthetic_cell(session, cell, **kw):
    """Builds the run directories of one cell and its compare.json; returns (runs, compare). kw overrides single numbers to make criteria fail."""
    d = dict(BASE)
    d.update(kw)
    runs, cmp_runs = {}, {}
    roles = ["b32", "ref", "b16"] + (["bf16", "bf16_j95", "ref_j95"] if d["with_bf16"] else []) + (["b32_r2", "b32_r3", "b32_r4"] if d["with_repeat"] else []) + ["tt_lossless_1", "tt_lossless_2"] + (["tt_jpeg_1", "tt_jpeg_2"] if d["with_jpeg"] else [])
    roles = [r for r in roles if r not in d["skip_roles"]]
    for role in roles:
        rd = os.path.join("runs", cell, role)
        os.makedirs(os.path.join(session, rd), exist_ok=True)
        is_tt = role.startswith("tt_")
        counts = {k: 0 for k in ("error", "warn", "process_died", "cuda_error", "traceback", "detected_zero", "no_reply", "detection_failed", "to_down", "probation_failed")}
        text = "[INFO] fine\n" + "".join(t + "\n" for t in d["texts"])
        if is_tt:
            counts.update(d["counts"])
            counts["cuda_error"] = d["cuda"]
            with open(os.path.join(session, rd, "env_check.txt"), "w") as fh:
                fh.write("backend: tt\nnvidia device nodes in the container: [%s]\nCUDA_VISIBLE_DEVICES: [%s]\n" % (d["env_nv"], d["env_cuda"]))
            with open(os.path.join(session, rd, "gpu_apps_host.txt"), "w") as fh:
                fh.write("".join("%d apps: %s | container_pids: 100 101 102\n" % (1000 + i, d["apps"] or "none") for i in range(5)))
            text += "bevdet tt: ready (warm-up 125 ms, server total 121 ms, request 189381 bytes)\n"
        with open(os.path.join(session, rd, "node_log_at_end_of_play.txt"), "w") as fh:
            fh.write(text)
        if role == "b32":
            with open(os.path.join(session, rd, "bboxes.jsonl"), "w") as fh:
                fh.write(json.dumps({"kind": "objects", "idx": 0, "objects": [{"vx": 0.0 if i < 15 else 1.0} for i in range(100)]}) + "\n")
        meta = {"backend": "tt" if is_tt else "tensorrt", "frames_in": 16, "outputs_recorded": d["n_out"], "expected_outputs": 15, "ready_line_seen": d["ready"], "node_log_counts": counts}
        if is_tt and d["meta_extra"]:
            meta.update(d["meta_extra"])
        with open(os.path.join(session, rd, "replay_meta.json"), "w") as fh:
            json.dump(meta, fh)
        runs[role] = {"cell": cell, "role": role, "dir": rd, "status": d["status_tt"] if is_tt else "ok", "attempt": 1}
        cmp_runs[role] = {"label": role, "duplicate_stamps_dropped": 0, "objects_per_frame": {"p50": d["b32_p50"]}, "receive_period": {"mean_rate_hz": d["jpeg_rate"] if role in JPEG_ROLES else d["b32_rate"], "period_ms_p99": d["jpeg_p99"] if role in JPEG_ROLES else 501.0}}
    P = lambda b, a, t, **k: _comp(b, a, t[0], t[1], score_p95=t[2], centre=t[3], yaw_rad=t[4], size=t[5], cls=t[6], **k)
    pairs = [_comp("ref", "b32", *d["ref_b32"], n_a=3125, n_b=3129), _comp("ref", "b16", 0.249, 0.215), _comp("b16", "b32", 0.247, 0.215), _comp("tt_lossless_1", "b16", 0.24, 0.21), _comp("tt_jpeg_1", "b16", 0.24, 0.21)]
    if d["with_bf16"]:
        pairs += [P("bf16", "b32", d["live_L"] or d["floor_L"]), P("bf16", "ref", d["live_N"] or d["floor_N"]), P("bf16_j95", "b32", d["live_J"] or d["floor_J"]), _comp("ref_j95", "b32", 0.917, 0.915), _comp("bf16_j95", "bf16", 0.919, 0.919), _comp("ref_j95", "ref", 0.917, 0.915)]
    if d["with_repeat"]:
        pairs += [_comp(b, a, *d["repeat"]) for b, a in B32_REPEAT_PAIRS]
    tdiff = (["matched pairs: %d of 1000 differ in twist populated" % int(round(d["twist_share"] * 1000))] if d["twist_share"] else []) + list(d["fmt_extra"])
    pairs += [P("tt_lossless_1", "b32", d["tt_L"], paired=d["paired"], identical=d["identical"], fmt_diffs=tdiff), P("tt_lossless_1", "ref", d["tt_N"]), _comp("tt_lossless_2", "tt_lossless_1", 1.0, 1.0, score_p95=0.0, centre=0.0, yaw_rad=0.0, size=0.0)]
    if d["with_jpeg"]:
        pairs += [P("tt_jpeg_1", "b32", d["tt_J"], a_only=d["a_only"], identical=d["identical"], fmt_diffs=tdiff), _comp("tt_jpeg_1", "tt_lossless_1", 0.92, 0.92), _comp("tt_jpeg_2", "tt_jpeg_1", 1.0, 1.0), _comp("tt_jpeg_2", "b32", 0.9, 0.9)]
    os.makedirs(os.path.join(session, "compare", cell), exist_ok=True)
    if d["with_guard"]:
        with open(os.path.join(session, "compare", cell, "guard_tt_lossless_2__tt_lossless_1.json"), "w") as fh:
            json.dump({"frames_paired": 15, "frames_identical_ordered": d["guard_identical"], "frames_identical_sorted": 15, "objects_only_in_a": 0 if d["guard_identical"] == 15 else 3, "objects_only_in_b": 0 if d["guard_identical"] == 15 else 3}, fh)
    return runs, {"runs": cmp_runs, "comparisons": pairs}


def selftest():
    import copy
    import shutil
    import tempfile
    n_ok = [0]

    def check(cond, what):
        n_ok[0] += 1
        print(("PASS " if cond else "FAIL ") + what)
        if not cond:
            raise SystemExit("selftest failed: " + what)

    tmp = tempfile.mkdtemp(prefix="phase3c_report_selftest_")
    try:
        counter = [0]

        def run_case(post=None, cell="p019", real=False, **kw):
            """real=True: the floors of the synthetic cell ARE the frozen numbers of the cell and the report uses FROZEN_FLOORS itself; otherwise the floors of the synthetic cell (BASE or kw) are injected as the frozen ones,
            so that the formulas can be exercised with any floor (a drift is made with live_L / live_N / live_J: only the in-session comparison moves)."""
            counter[0] += 1
            sess = os.path.join(tmp, "s%d" % counter[0])
            if real:
                kw.update({"floor_" + k: _floor_tuple(FROZEN_FLOORS[cell][k]) for k in ("L", "J", "N")})
                inj = None
            else:
                dd = dict(BASE)
                dd.update(kw)
                inj = {cell: {k: _floor_dict(dd["floor_" + k]) for k in ("L", "J", "N")}}
            runs, cmp = _synthetic_cell(sess, cell, **kw)
            if post:
                post(sess, runs, cmp)
            os.makedirs(os.path.join(sess, "compare", cell), exist_ok=True)
            with open(os.path.join(sess, "compare", cell, "compare.json"), "w") as fh:
                json.dump(cmp, fh)
            res = evaluate_cell(cell, runs, cmp, sess, floors=inj)
            res["verdict"] = cell_verdict(res)
            return res

        def st(res, k):
            return res["criteria"][k]["status"]

        ok = run_case()
        check(ok["verdict"] == "PASS" and all(st(ok, k) == "PASS" for k in GATED_CRITERIA), "a good cell passes every gated criterion: %s" % ", ".join(GATED_CRITERIA))
        thr = ok["thresholds"]["L"]
        check(abs(thr["recall"] - 0.949) < 1e-9 and abs(thr["precision"] - 0.950) < 1e-9 and abs(thr["score_p95"] - 0.0294) < 1e-9 and abs(thr["centre_p95"] - 0.0601) < 1e-9,
              "floor rule on the bf16-proxy numbers of 019 (0.969 / 0.970 / 0.0094 / 0.0101): thresholds 0.949 / 0.950 / 0.0294 / 0.0601 m")
        check(abs(thr["yaw_deg_p95"] - (math.degrees(0.0912) + 2.0)) < 1e-6, "yaw threshold is the floor's yaw error p95 (0.0912 rad = 5.23 deg) + 2 deg")
        # c1..c6, one at a time
        check(st(run_case(tt_L=(0.940, 0.965, 0.01, 0.011, 0.095, 0.01, 0.999)), "c1") == "FAIL", "c1: recall 0.940 is below floor - 0.02 = 0.949")
        check(st(run_case(tt_L=(0.965, 0.940, 0.01, 0.011, 0.095, 0.01, 0.999)), "c2") == "FAIL", "c2: precision 0.940 is below 0.950")
        check(st(run_case(tt_L=(0.965, 0.965, 0.040, 0.011, 0.095, 0.01, 0.999)), "c3") == "FAIL", "c3: score error p95 0.040 is above floor + 0.02 = 0.0294")
        check(st(run_case(tt_L=(0.965, 0.965, 0.01, 0.080, 0.095, 0.01, 0.999)), "c4") == "FAIL", "c4: centre error p95 0.080 m is above floor + 0.05 = 0.0601 m")
        check(st(run_case(tt_L=(0.965, 0.965, 0.01, 0.011, 0.30, 0.01, 0.999)), "c5") == "FAIL", "c5: yaw error p95 above floor + 2 deg fails")
        check(st(run_case(tt_L=(0.965, 0.965, 0.01, 0.011, 0.095, 0.06, 0.999)), "c5") == "FAIL", "c5: relative size error p95 0.06 above floor + 0.03 fails")
        check(st(run_case(tt_L=(0.965, 0.965, 0.01, 0.011, 0.095, 0.01, 0.90)), "c6") == "FAIL", "c6: class agreement 0.90 is below max(0.95, floor - 0.02)")
        low = run_case(floor_L=(0.70, 0.70, 0.05, 0.1, 0.3, 0.1, 0.99), tt_L=(0.80, 0.80, 0.05, 0.1, 0.3, 0.1, 0.99))
        check(low["thresholds"]["L"]["recall"] == 0.85 and st(low, "c1") == "FAIL", "a poor floor does not license a poor TT: the absolute minimum 0.85 holds (recall 0.80 fails against floor 0.70)")
        perfect = run_case(floor_L=(0.999, 0.999, 0.0, 0.0, 0.0, 0.0, 1.0), tt_L=(0.975, 0.99, 0.0, 0.0, 0.0, 0.0, 1.0))
        check(st(perfect, "c1") == "FAIL", "a perfect floor is not an excuse either: floor 0.999 - 0.02 = 0.979 > recall 0.975")
        # the floor is the bf16 proxy: without it there is no verdict
        nof = run_case(with_bf16=False)
        check(all(st(nof, k) == "INCOMPLETE" for k in ("c1", "c2", "c3", "c4", "c5", "c6", "c9", "j1", "j2", "j3")) and nof["verdict"] == "INCOMPLETE", "no bf16 proxy: c1..c6, c9, j1..j3 are INCOMPLETE (the floor does not exist: no verdict)")
        # revision 3 (F2): without the in-session proxy a PASS is not claimed (INCOMPLETE, above), but a FAIL against the FROZEN floor stays a FAIL
        nof2 = run_case(with_bf16=False, tt_L=(0.50, 0.965, 0.01, 0.011, 0.095, 0.01, 0.999), tt_J=(0.50, 0.905, 0.03, 0.029, 0.32, 0.024, 0.998), tt_N=(0.50, 0.965, 0.01, 0.011, 0.095, 0.01, 0.999))
        check(st(nof2, "c1") == "FAIL" and st(nof2, "c9") == "FAIL" and st(nof2, "j1") == "FAIL" and st(nof2, "c2") == "INCOMPLETE" and nof2["verdict"] == "FAIL" and "NOT CHECKED" in nof2["floor_drift"]["L"][0],
              "F2 (revision 3): no in-session bf16 proxy and TT recall 0.50: c1, c9, j1 FAIL against the frozen floor (not INCOMPLETE), the criteria that would PASS stay INCOMPLETE, the cell is FAIL")
        # c9
        check(st(run_case(tt_N=(0.90, 0.965, 0.01, 0.011, 0.095, 0.01, 0.999)), "c9") == "FAIL", "c9: recall 0.90 against the reference is below floor - 0.02 = 0.9487")
        check(st(run_case(tt_N=(0.965, 0.965, 0.04, 0.011, 0.095, 0.01, 0.999)), "c9") == "FAIL", "c9: score error p95 0.04 against the reference fails")
        # c10
        check(st(run_case(guard_identical=14), "c10") == "FAIL" and st(run_case(with_guard=False), "c10") == "INCOMPLETE" and st(ok, "c10") == "PASS", "c10: 14 of 15 identical frames fail, no exact comparison is INCOMPLETE, 15 pass")
        # revision 3 (F6): a NaN is never a PASS
        nan = float("nan")
        def nan_live(sess, runs, cmp):
            get_pair(cmp, "bf16", "b32")["card_rule_by_distance_m"]["0.5"]["recall"] = nan
        def nan_repeat(sess, runs, cmp):
            get_pair(cmp, "b32_r2", "b32")["card_rule_by_distance_m"]["0.5"]["recall"] = nan
        check(len(floor_drift({"recall": 0.9}, {"recall": nan}, None)) == 1 and st(run_case(nan_live), "c1") == "UNDETERMINED" and "FLOOR DRIFT" in run_case(nan_live)["criteria"]["c1"]["note"],
              "F6 (revision 3): a NaN in the in-session floor is a drift (the PASS is UNDETERMINED), not 'no drift'")
        check(st(run_case(nan_repeat), "c0") == "UNDETERMINED" and st(run_case(nan_repeat), "c1") == "UNDETERMINED", "F6 (revision 3): a NaN in a B32 repeat pair makes c0 UNDETERMINED (min() ignored it)")
        # revision 3 (F15): worst() keeps an unforeseen status, a4 has an absolute floor
        check(worst(["PASS", "BOGUS"]) == "INCOMPLETE" and worst(["PASS", "PASS", None]) == "INCOMPLETE", "F15 (revision 3): a status outside the order is INCOMPLETE, it does not vanish from the worst-of")
        no_base = lambda s_, r, c: c["runs"]["b32"]["receive_period"].pop("mean_rate_hz")
        check(st(run_case(post=no_base, jpeg_rate=1.5), "a4") == "FAIL" and st(run_case(post=no_base, jpeg_rate=2.0), "a4") == "UNDETERMINED",
              "F15 (revision 3): a4 with B32's rate unknown: 1.5 Hz is below the absolute 1.9 Hz and FAILs, 2.0 Hz stays UNDETERMINED")
        # revision 3 (F4): criterion d is vacuous when the container's pids were never seen
        def no_pids(sess, runs, cmp):
            for role in TT_ROLES:
                with open(os.path.join(sess, runs[role]["dir"], "gpu_apps_host.txt"), "w") as fh:
                    fh.write("".join("%d apps: 4242, python3, 800 MiB; | container_pids: none\n" % (1000 + i) for i in range(5)))
        d_np = run_case(post=no_pids)
        check(st(d_np, "d") == "INCOMPLETE" and "never seen" in d_np["criteria"]["d"]["note"], "F4 (revision 3): host samples in which the replay container's pids were never seen (docker top failed) compare nothing: d is INCOMPLETE, not PASS")
        # j1..j3
        check(st(run_case(tt_J=(0.86, 0.905, 0.03, 0.029, 0.32, 0.024, 0.998)), "j1") == "FAIL" and st(run_case(tt_J=(0.90, 0.86, 0.03, 0.029, 0.32, 0.024, 0.998)), "j2") == "FAIL", "j1 / j2: recall or precision below the JPEG floor - 0.02 (0.888 / 0.8905) fail")
        check(st(run_case(tt_J=(0.90, 0.905, 0.06, 0.029, 0.32, 0.024, 0.998)), "j3") == "FAIL", "j3: JPEG score error p95 0.06 is above floor + 0.02 = 0.048")
        # a1, a3, a4
        check(st(run_case(jpeg_p99=650.0), "a1") == "FAIL" and st(ok, "a1") == "PASS", "a1: output period p99 650 ms exceeds 600 ms")
        check(st(run_case(a_only=1), "a3") == "FAIL" and st(ok, "a3") == "PASS", "a3: one output that B32 publishes and TT does not fails; none passes")
        check(st(run_case(jpeg_rate=1.85), "a4") == "FAIL" and st(run_case(jpeg_rate=1.95, b32_rate=2.2), "a4") == "FAIL" and st(run_case(jpeg_rate=1.95), "a4") == "PASS",
              "a4: below 1.9 Hz fails, below 95 % of B32's rate fails (1.95 of 2.2), 1.95 of 2.008 passes")
        check(st(run_case(post=lambda s, r, c: c["runs"]["tt_jpeg_2"]["receive_period"].update(period_ms_p99=700.0)), "a1") == "FAIL", "a1 covers the JPEG repeat too: one slow run fails the criterion")
        # a2
        a2 = run_case(counts={"detection_failed": 2})
        check(st(a2, "a2") == "FAIL" and "detection_failed" in a2["criteria"]["a2"]["note"], "a2: a 'detection failed:' line in a TT node log fails")
        check(st(run_case(counts={"to_down": 1}), "a2") == "FAIL" and st(run_case(counts={"probation_failed": 1}), "a2") == "FAIL", "a2: '-> Down' and 'probation request failed' lines fail")
        check(st(run_case(texts=("[ERROR] [tensorrt_bevdet]: bevdet tt: stream restart: counter went back to 0",)), "a2") == "FAIL", "a2: a stream restart line fails (only visible in the log text, not in the counters)")
        check(st(run_case(texts=("[ERROR] bevdet tt: warm-up failed: timeout",)), "a2") == "FAIL" and st(run_case(texts=("[WARN] bevdet tt: stream: first reply is frame 3",)), "a2") == "FAIL", "a2: a failed warm-up and a stream jump fail")
        # b
        check(st(run_case(identical=False), "b") == "FAIL", "b: a format mismatch fails")
        rnd = run_case(twist_share=0.135)
        check(st(rnd, "b") == "PASS" and abs(rnd["reported"]["b32_slow_share"] - 0.15) < 1e-9, "b: the reply's 1 mm/s rounding is tolerated: 13.5 % of the matched pairs differ in `twist populated` where B32 has 15 % of boxes below the resolution (limit 20 %)")
        check(st(run_case(twist_share=0.40), "b") == "FAIL", "b: 40 % of the matched pairs differing in `twist populated` is more than the rounding explains (15 % + 5 points): FAIL")
        check(st(run_case(fmt_extra=("header.frame_id sets differ: ['base_link'] vs ['map']",)), "b") == "FAIL" and st(run_case(fmt_extra=("field kinematics.twist.linear: A always (3841 of 3841), B never (0 of 3845)",)), "b") == "FAIL",
              "b: any other difference (frame_id, a field populated in one run and empty in the other) fails even next to tolerated twist rounding")
        check(st(run_case(post=lambda s_, r, c: os.remove(os.path.join(s_, r["b32"]["dir"], "bboxes.jsonl"))), "b") == "FAIL", "b: without B32's own bboxes.jsonl the rounding allowance cannot be computed: FAIL with the reason")
        # c0
        check(st(run_case(ref_b32=(0.95, 0.99)), "c0") == "UNDETERMINED" and st(run_case(repeat=(0.98, 1.0)), "c0") == "UNDETERMINED", "c0: a fp32 reference or a B32 repeat pair below 0.99 makes the cell UNDETERMINED (an anomalous baseline), not FAIL")
        # M4: the anomalous-baseline rule: what reads B32 is UNDETERMINED, only criteria that do not read B32 can FAIL
        anom = run_case(ref_b32=(0.95, 0.99), tt_L=(0.60, 0.60, 0.01, 0.011, 0.095, 0.01, 0.999))
        check(st(anom, "c0") == "UNDETERMINED" and all(st(anom, k) == "UNDETERMINED" for k in B32_READING) and anom["verdict"] == "UNDETERMINED" and "BASELINE ANOMALOUS" in anom["criteria"]["c1"]["note"],
              "M4: an anomalous baseline (c0 UNDETERMINED) with a poor TT: b, c1..c6, j1..j3 are UNDETERMINED (not FAIL) and the cell verdict is UNDETERMINED")
        anom2 = run_case(ref_b32=(0.95, 0.99), jpeg_p99=700.0, tt_L=(0.60, 0.60, 0.01, 0.011, 0.095, 0.01, 0.999))
        check(st(anom2, "a1") == "FAIL" and anom2["verdict"] == "FAIL", "M4: a criterion that does not read B32 (a1) still FAILs the cell next to an anomalous baseline")
        # M1: the frozen floors and the drift check
        for cl in ("p019", "p090"):
            rl = run_case(cell=cl, real=True)
            check(rl["verdict"] == "PASS" and abs(rl["thresholds"]["L"]["recall"] - (FROZEN_FLOORS[cl]["L"]["recall"] - 0.02)) < 1e-9 and rl["floor_drift"] == {"L": [], "N": [], "J": []},
                  "M1: %s on the FROZEN floors (the in-session proxy equal to them): every gated criterion PASS, thresholds are frozen floor - 0.02, no drift" % cl)
        drifted = run_case(live_L=(0.9593, 0.970, 0.0094, 0.0101, 0.0912, 0.0093, 0.9992))
        check(st(drifted, "c1") == "UNDETERMINED" and "FLOOR DRIFT" in drifted["criteria"]["c1"]["note"] and drifted["verdict"] == "UNDETERMINED" and drifted["thresholds"]["L"]["recall"] == 0.969 - 0.02,
              "M1: an in-session floor 0.0097 below the frozen one (recall 0.9593 against 0.969): c1..c6 that would PASS are UNDETERMINED, and the thresholds are still the frozen ones")
        check(st(run_case(live_L=(0.9593, 0.970, 0.0094, 0.0101, 0.0912, 0.0093, 0.9992), tt_L=(0.940, 0.965, 0.01, 0.011, 0.095, 0.01, 0.999)), "c1") == "FAIL", "M1: a drift does not turn a FAIL against the frozen floor into anything else")
        check(st(run_case(live_J=(0.9082, 0.9105, 0.0280, 0.0274, 0.3097, 0.0231, 0.9982)), "j1") == "PASS" and st(run_case(live_J=(0.8582, 0.9105, 0.0280, 0.0274, 0.3097, 0.0231, 0.9982)), "j1") == "UNDETERMINED",
              "M1: the same for the JPEG floor and c9 (drift on j1)")
        check(floor_drift({"recall": 0.9}, {"recall": 0.9015}, None) == [] and len(floor_drift({"recall": 0.9}, {"recall": 0.9031}, None)) == 1 and len(floor_drift({"recall": 0.9}, {"recall": None}, None)) == 1,
              "M1: floor_drift tolerance 0.002 (inclusive), a missing metric is a drift")
        check(set(FROZEN_FLOORS) == set(GATED_CELLS) and all(set(FROZEN_FLOORS[c]) == {"L", "J", "N"} and len(FROZEN_FLOORS[c]["L"]) == 7 for c in FROZEN_FLOORS), "M1: a frozen floor exists for every gated cell and every kind, with the 7 metrics")
        # m3 and m2
        check(st(run_case(skip_roles=("tt_jpeg_2",)), "a1") == "INCOMPLETE" and st(run_case(skip_roles=("tt_jpeg_2",)), "a3") == "INCOMPLETE" and st(run_case(skip_roles=("tt_jpeg_2",)), "a4") == "INCOMPLETE", "m3: a missing tt_jpeg_2 makes a1, a3, a4 INCOMPLETE (never a silent PASS)")
        check(st(run_case(texts=("[WARN] [tensorrt_bevdet]: bevdet tt: 2 implausible box(es) left out of this set, the rest is used (x)",)), "a2") == "FAIL", "m2: the node's 'implausible box(es) left out' line is a client failure of a2")
        # d
        check(st(run_case(apps="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."), "d") == "INCOMPLETE", "m1: an nvidia-smi error text in the sampler is not evidence: d is INCOMPLETE, not PASS")
        check(st(run_case(apps="100, python3, 400 MiB;"), "d") == "FAIL" and st(run_case(apps="777, other, 10 MiB;"), "d") == "PASS", "m1: well-formed sampler entries are still read (a pid of the container fails, another pid passes)")
        check(st(run_case(env_nv="/dev/nvidia0"), "d") == "FAIL" and st(run_case(env_cuda="unset"), "d") == "FAIL" and st(run_case(cuda=1), "d") == "FAIL", "d: a GPU device node, an unset CUDA_VISIBLE_DEVICES, a CUDA error line each fail")
        check(st(run_case(apps="101, python3, 400 MiB;"), "d") == "FAIL" and st(run_case(apps="777, other, 10 MiB;"), "d") == "PASS", "d: a compute pid of the container on the host GPU fails, an unrelated pid does not")
        # e
        check(st(run_case(status_tt="bad_result"), "e") == "FAIL", "e: a run recorded as bad_result fails")
        check(st(run_case(n_out=14), "e") == "FAIL", "e: 14 outputs recorded instead of 15 fails")
        check(st(run_case(ready=False), "e") == "FAIL", "e: a TT node that never logged the ready line fails")
        check(st(run_case(paired=14), "e") == "FAIL", "e: a comparison that paired 14 of 15 outputs fails (the card rule's sums would not show it)")
        check(st(run_case(meta_extra={"failed": {"rc": 4, "reason": "x", "sut": True}}), "e") == "FAIL", "e: a `failed` block in replay_meta fails")
        check(st(run_case(meta_extra={"node_log_counts": {"process_died": 1}}), "e") == "FAIL", "e: a 'process has died' line in a TT node log fails")
        check(st(run_case(status_tt="infra_failed"), "e") == "INCOMPLETE", "e: an infrastructure failure is INCOMPLETE (nothing is known), not FAIL")
        check(st(run_case(b32_p50=1.0), "e") == "UNDETERMINED", "e: a B32 with fewer than 2 objects per frame compares nothing: UNDETERMINED")
        check(st(run_case(post=lambda s, r, c: c["comparisons"].remove(get_pair(c, "tt_lossless_1", "b32"))), "e") == "INCOMPLETE", "e: a missing comparison is INCOMPLETE")
        # degenerate TT output
        empty = run_case(post=lambda s, r, c: c["comparisons"].__setitem__(c["comparisons"].index(get_pair(c, "tt_lossless_1", "b32")), _comp("tt_lossless_1", "b32", 0.0, 0.0, n_b=0, score_p95=None, centre=None)))
        check(st(empty, "c1") == "FAIL" and st(empty, "c2") == "FAIL" and "EMPTY" in empty["criteria"]["c1"]["note"] and empty["verdict"] == "FAIL", "an empty TT list on a baseline that has boxes: c1 FAIL (recall 0), the cell is FAIL, not INCOMPLETE")
        # malformed comparison: caught, other criteria kept
        def malformed(sess, runs, cmp):
            del get_pair(cmp, "tt_jpeg_1", "b32")["format"]
        mal = run_case(malformed)
        check(st(mal, "b") == "FAIL" and "could not be evaluated" in mal["criteria"]["b"]["note"] and st(mal, "a1") == "PASS", "a criterion that cannot be evaluated is FAIL with the reason (KeyError caught), the others are kept")
        # reported rows
        R = ok["reported"]
        check(R["b16"]["tt_lossless_vs_b16"]["recall"] == 0.24 and R["b16"]["not_worse_than_floor_minus_margin"] is True and "weak statement" in R["b16"]["note"], "B16 is reported with its own floor and the weak-statement note, not gated")
        check(R["fp32_class"]["met"] is False and abs(R["fp32_class"]["threshold_recall"] - 0.9787) < 1e-9, "the fp32-class tier is a reported statement: 0.965 against 0.9987 - 0.02 = 0.9787 is not met, and nothing fails because of it")
        check("b16" not in GATED_CRITERIA and "fp32_class" not in GATED_CRITERIA, "neither B16 nor the fp32-class tier is a gated criterion")
        # contract criterion and deadline rule
        okc = {"kind": "chip", "failed": 0, "warned": 1, "checks": [{"status": "PASS"}] * 58, "idle_roundtrip": {"p99_ms": 150.0}}
        check(contract_criterion(okc, {})["status"] == "PASS" and contract_criterion(dict(okc, failed=2), {})["status"] == "FAIL" and contract_criterion(None, {})["status"] == "INCOMPLETE", "k: the contract check passes with 0 FAIL, fails with FAIL rows, is INCOMPLETE when absent")
        check("NOT the chip" in contract_criterion(dict(okc, kind="reference"), {})["note"], "k: a rehearsal server is labelled in the note")
        check(deadline_rule(okc)["decision"] == "keep 300 ms" and deadline_rule(dict(okc, idle_roundtrip={"p99_ms": 230.0}))["decision"] == "use 450 ms" and deadline_rule({})["decision"] == "UNDETERMINED", "deadline rule: idle p99 150 ms keeps 300 ms, 230 ms moves it to the cap 450 ms")
        check(worst(["PASS", "UNDETERMINED"]) == "UNDETERMINED" and worst(["FAIL", "INCOMPLETE", "PASS"]) == "FAIL" and worst(["INCOMPLETE", "UNDETERMINED"]) == "INCOMPLETE", "FAIL > INCOMPLETE > UNDETERMINED > PASS")
        check(sorted(EXPECTED_ROLES) == sorted(set(EXPECTED_ROLES)) and len(PAIRS) == len(set(PAIRS)) and all(a != b for b, a, _k in PAIRS), "the pair list has no duplicate and no self pair")

        # ---- the hashes: the pre-registration
        src = open(os.path.abspath(__file__), encoding="utf-8").read()
        ch, lh = own_hashes()
        check(ch == PREREGISTERED_CRIT_SHA16, "the CRIT block of this file has the pre-registered sha256 prefix %s" % PREREGISTERED_CRIT_SHA16)
        check(lh == PREREGISTERED_LOGIC_SHA16, "the FROZEN LOGIC block of this file has the pre-registered sha256 prefix %s" % PREREGISTERED_LOGIC_SHA16)
        check(runtime_digest() == PREREGISTERED_RUNTIME_SHA16, "the runtime digest of the criteria in force (CRIT, the frozen constants, the source of the frozen functions) is the pre-registered %s" % PREREGISTERED_RUNTIME_SHA16)
        _fm = CRIT["floor_margin"]
        try:
            CRIT["floor_margin"] = 0.03
            digest_tampered = runtime_digest()
        finally:
            CRIT["floor_margin"] = _fm
        check(digest_tampered != runtime_digest(), "TAMPER (revision 3, F1): a CRIT number changed AFTER the frozen block, at run time, changes the runtime digest although the text hashes would not see it")
        check(crit_block_hash(src.replace('"floor_margin": 0.02', '"floor_margin": 0.03')) != PREREGISTERED_CRIT_SHA16 and logic_block_hash(src.replace('"floor_margin": 0.02', '"floor_margin": 0.03')) == lh,
              "TAMPER: changing one number of the CRIT block changes the CRIT hash and leaves the logic hash")
        check(logic_block_hash(src.replace('"recall": max(mins[0], F["recall"] - m)', '"recall": max(mins[0], F["recall"] - 2 * m)')) != lh and logic_block_hash(src.replace("GATED_CELLS = (\"p019\", \"p090\")", "GATED_CELLS = (\"p019\",)")) != lh
              and logic_block_hash(src.replace(' "c0", "c1"', ' "c1"')) != lh, "TAMPER: a change of a threshold formula, of the gated cells or of the gated criteria changes the logic hash")
        check(crit_block_hash(src.replace("REVISIONS = 3", "REVISIONS = 4")) == ch and logic_block_hash(src.replace("REVISIONS = 3", "REVISIONS = 4")) == lh, "changing anything outside the two blocks (the revision count, the renderer) changes neither hash")
        check(logic_block_hash(src.replace('"recall": 0.96928,', '"recall": 0.95928,')) != lh and crit_block_hash(src.replace('"b_twist_round_speed": 0.0005', '"b_twist_round_speed": 0.0007')) != ch and logic_block_hash(src.replace("return \"FAIL\" if w == \"FAIL\" else \"INCOMPLETE\"", "return \"INCOMPLETE\"")) != lh,
              "TAMPER: a frozen floor number and the exit rule are inside the logic hash, the twist resolution inside the CRIT hash")

        # ---- a whole session: two gated cells, the exit verdict is the worst of them, the report renders
        sess = os.path.join(tmp, "full")
        runs_all = []
        for cell, kw in (("p019", {}), ("p090", {"tt_L": (0.85, 0.88, 0.01, 0.011, 0.095, 0.01, 0.999)})):
            kw = dict(kw, **{"floor_" + k: _floor_tuple(FROZEN_FLOORS[cell][k]) for k in ("L", "J", "N")})      # the in-session proxy equals the frozen floor: no drift
            runs, cmp = _synthetic_cell(sess, cell, **kw)
            runs_all += list(runs.values())
            os.makedirs(os.path.join(sess, "compare", cell), exist_ok=True)
            with open(os.path.join(sess, "compare", cell, "compare.json"), "w") as fh:
                json.dump(cmp, fh)
        os.makedirs(os.path.join(sess, "contract"), exist_ok=True)
        with open(os.path.join(sess, "contract", "contract.json"), "w") as fh:
            json.dump(okc, fh)
        os.makedirs(os.path.join(sess, "server"), exist_ok=True)
        with open(os.path.join(sess, "server", "container_devices.json"), "w") as fh:
            json.dump({"Devices": [{"PathOnHost": "/dev/tenstorrent/0", "PathInContainer": "/dev/tenstorrent/0"}], "DeviceRequests": None}, fh)
        with open(os.path.join(sess, "server", "gpu_apps_server.txt"), "w") as fh:
            fh.write("".join("%d apps: none | container_pids: 900 901\n" % (2000 + i) for i in range(6)))
        man = {"runs": runs_all, "deviations": ["synthetic"], "started_utc": "2026-11-22T00:00:00Z", "jpeg_timeout_ms": 300, "lossless_timeout_ms": 3000}
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man, fh)
        rep = evaluate_session(sess)
        check(rep["exit_condition"]["verdict"] == "FAIL" and rep["cells"]["p019"]["verdict"] == "PASS" and rep["cells"]["p090"]["verdict"] == "FAIL", "exit condition: one failing gated cell makes the exit verdict FAIL")
        check(rep["plan_wording"]["verdict"].startswith("table present and GPU hidden in every TT run: yes") and "says nothing about accuracy" in rep["plan_wording"]["verdict"], "the PLAN's wording is reported separately and says what it does not cover (m10)")
        md = render_md(rep)
        check("A PASS means" in md and "A PASS does not mean" in md and "Discarded attempts" in md, "m10: the report prints what a PASS and a FAIL mean and the discarded attempts")
        check("These criteria are OURS" in md and "Exit condition (pre-registered): **FAIL" in md and "p090 (gated)" in md and "## Unexplained" in md and "**unchanged**" in md, "the report says the criteria are ours, names the verdict, the gated cells, the hash check and prints the unexplained section")
        check(any("p090 c1 is FAIL" in u for u in rep["unexplained"]) and any("deviation: synthetic" in u for u in rep["unexplained"]), "the unexplained list holds the failing criterion and the deviation")
        check("| p019 | tt_lossless_1 | ok | 1 | 16 | 15 | 15 |" in md, "the report prints run status, attempt and counts of criterion e")
        man2 = copy.deepcopy(man)
        man2["fake_server"] = "reference"
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man2, fh)
        rep2 = evaluate_session(sess)
        check(rep2["plan_wording"]["verdict"].startswith("not applicable") and "REHEARSAL, NOT A TT RESULT" in render_md(rep2), "a rehearsal does not print 'met' for the PLAN's wording")
        man3 = copy.deepcopy(man)
        man3["runs"] = [r for r in runs_all if r["cell"] != "p090"]
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man3, fh)
        check(evaluate_session(sess)["exit_condition"]["verdict"] == "INCOMPLETE", "a gated cell missing from the manifest (the present one passing): the exit condition is INCOMPLETE")
        man3b = copy.deepcopy(man)
        man3b["runs"] = [r for r in runs_all if r["cell"] != "p019"]
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man3b, fh)
        check(evaluate_session(sess)["exit_condition"]["verdict"] == "FAIL", "M3: a gated cell missing from the manifest does NOT hide the FAIL of the one that is present (p090 fails, p019 absent: FAIL, not INCOMPLETE)")
        man3c = copy.deepcopy(man3)
        os.makedirs(os.path.join(sess, "contract"), exist_ok=True)
        with open(os.path.join(sess, "contract", "contract.json"), "w") as fh:
            json.dump(dict(okc, failed=3), fh)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man3c, fh)
        check(evaluate_session(sess)["exit_condition"]["verdict"] == "FAIL", "M3: a failing contract check with a gated cell missing is FAIL (an aborted window is exactly where cells are missing)")
        with open(os.path.join(sess, "contract", "contract.json"), "w") as fh:
            json.dump(okc, fh)
        # M5: a numeric deviation is in the headline, the PLAN wording does not apply; M6: discarded attempts are listed
        man5 = copy.deepcopy(man)
        man5["deviations"] = ["[numeric] lossless pass at --rate 1.0 instead of 0.2 (option)", "[numeric] --rerun p019.tt_lossless_1"]
        man5["runs_discarded"] = [{"id": "p019.tt_lossless_1", "attempt": 2, "status": "ok", "reason": "exit code 0", "dir": "replay/p019__tt_lossless_1.rerun2"}]
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man5, fh)
        rep5 = evaluate_session(sess)
        md5 = render_md(rep5)
        check(rep5["exit_condition"]["headline"].startswith("FAIL (NOT UNDER PRE-REGISTERED CONDITIONS: lossless pass at --rate 1.0") and "NOT UNDER PRE-REGISTERED CONDITIONS" in md5 and rep5["plan_wording"]["verdict"].startswith("not applicable (numeric"),
              "M5: numeric deviations make the headline 'NOT UNDER PRE-REGISTERED CONDITIONS' and the PLAN wording 'not applicable'")
        check(any("discarded attempt p019.tt_lossless_1 attempt 2" in u for u in rep5["unexplained"]) and "replay/p019__tt_lossless_1.rerun2" in md5, "M6: a later attempt is listed as discarded (unexplained and the discarded-attempts table), never silently the run")
        check(headline("PASS", {}, {"status": "PASS"}, []).startswith("PASS (within the pre-registered tolerance") and headline("PASS", {}, {"status": "PASS"}, ["note without the numeric prefix"]).startswith("PASS (within"), "m10: a PASS is worded as 'within the pre-registered tolerance of the bf16 floor'; a non-numeric deviation does not change the headline")
        c10only = {"p019": run_case(guard_identical=14)}
        check(headline("FAIL", c10only, {"status": "PASS"}, []).startswith("FAIL (only c10") and headline("FAIL", c10only, {"status": "FAIL"}, []) == "FAIL", "m8: a FAIL caused by c10 alone is worded as a determinism finding; not when another criterion (here k) failed too")
        c10x = {"p019": run_case(guard_identical=14, live_L=(0.9593, 0.970, 0.0094, 0.0101, 0.0912, 0.0093, 0.9992))}
        check(headline("FAIL", c10x, {"status": "PASS"}, []).startswith("FAIL (c10, the determinism criterion") and "c1" in headline("FAIL", c10x, {"status": "PASS"}, []) and not headline("FAIL", c10x, {"status": "PASS"}, []).startswith("FAIL (only c10"),
              "F7 (revision 3): c10 FAIL next to criteria that are UNDETERMINED is NOT worded 'only c10' (it names the criteria that are not PASS)")
        # revision 3 (F1, F5): the integrity notes (hashes, runtime digest, dirty tree, contract kind) reach the headline and the unexplained list, never a status
        clean = {"unchanged": True, "runtime_digest_now": "a", "runtime_digest_preregistered": "a"}
        check(integrity_notes(clean, {"dirty_or_untracked": []}, {"kind": "chip"}, {}) == [] and integrity_notes(dict(clean, unchanged=False), None, None, {})
              and integrity_notes(dict(clean, runtime_digest_now="b"), None, None, {}) and integrity_notes(clean, {"dirty_or_untracked": [" M x"]}, None, {})
              and integrity_notes(clean, None, {"kind": "reference"}, {}) and not integrity_notes(clean, None, {"kind": "reference"}, {"fake_server": "reference"}),
              "F1 / F5 (revision 3): integrity notes for changed hashes, a runtime digest that differs, a dirty tree and a non-chip contract kind in a session not marked as a rehearsal; none for a clean session or a marked rehearsal")
        with open(os.path.join(sess, "contract", "contract.json"), "w") as fh:
            json.dump(dict(okc, kind="reference"), fh)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man, fh)
        repk = evaluate_session(sess)
        check("[INTEGRITY:" in repk["exit_condition"]["headline"] and any(u.startswith("INTEGRITY: criterion k") for u in repk["unexplained"]) and repk["exit_condition"]["verdict"] == "FAIL",
              "F5 (revision 3): a real (not rehearsal) session whose contract kind is not 'chip' carries the integrity note in the headline and the unexplained list; the verdict is not changed by it")
        with open(os.path.join(sess, "contract", "contract.json"), "w") as fh:
            json.dump(dict(okc, failed=1), fh)
        repf = evaluate_session(sess)
        check(any(u.startswith("k is FAIL") for u in repf["unexplained"]), "F8 (revision 3): a failing criterion k is in the unexplained list (it was only in the criteria table)")
        cj = os.path.join(sess, "compare", "p019", "compare.json")
        os.rename(cj, cj + ".bak")
        try:
            repn = evaluate_session(sess)
        finally:
            os.rename(cj + ".bak", cj)
        check(any(u.startswith("cell p019 has no compare.json") for u in repn["unexplained"]) and repn["cells"]["p019"]["verdict"] == "INCOMPLETE",
              "F11 (revision 3): a cell without compare.json (bevdet_compare.sh died) has the cell verdict INCOMPLETE and the unexplained list says why")
        with open(os.path.join(sess, "contract", "contract.json"), "w") as fh:
            json.dump(okc, fh)
        # m1: the TT server container is part of d in a real session
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man, fh)
        check(server_gpu_hidden(sess)[0] == "PASS", "m1: server container with a tenstorrent device and no compute pid: PASS")
        with open(os.path.join(sess, "server", "container_devices.json"), "w") as fh:
            json.dump({"Devices": None, "DeviceRequests": [{"Driver": "cdi", "DeviceIDs": ["nvidia.com/gpu=all"]}]}, fh)
        check(server_gpu_hidden(sess)[0] == "FAIL", "m1: a server container started with an NVIDIA device request: FAIL")
        with open(os.path.join(sess, "server", "container_devices.json"), "w") as fh:
            json.dump({"Devices": [], "DeviceRequests": None}, fh)
        with open(os.path.join(sess, "server", "gpu_apps_server.txt"), "w") as fh:
            fh.write("".join("%d apps: 901, python3, 100 MiB; | container_pids: 900 901\n" % (2000 + i) for i in range(6)))
        check(server_gpu_hidden(sess)[0] == "FAIL", "m1: a compute pid of the server container on the host GPU: FAIL")
        with open(os.path.join(sess, "server", "gpu_apps_server.txt"), "w") as fh:
            fh.write("".join("%d apps: none | container_pids: none\n" % (2000 + i) for i in range(6)))
        check(server_gpu_hidden(sess)[0] == "INCOMPLETE", "m1: samples in which the server container's pids were never seen compare nothing: INCOMPLETE")
        os.remove(os.path.join(sess, "server", "gpu_apps_server.txt"))
        check(server_gpu_hidden(sess)[0] == "INCOMPLETE", "m1: no server-side samples in a real session: INCOMPLETE")
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(dict(man, fake_server="reference"), fh)
        check(server_gpu_hidden(sess) is None, "m1: a rehearsal with a fake server has no server container to check")
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man, fh)
        check(evaluate_session(sess)["cells"]["p019"]["criteria"]["d"]["status"] == "INCOMPLETE", "m1: criterion d of a real session without server-side evidence is INCOMPLETE")
        man4 = copy.deepcopy(man)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man4, fh)
        os.remove(os.path.join(sess, "contract", "contract.json"))
        check(evaluate_session(sess)["contract_criterion"]["status"] == "INCOMPLETE", "no contract.json: criterion k is INCOMPLETE")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("selftest: %d checks passed" % n_ok[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
