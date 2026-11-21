#!/usr/bin/env python3
"""phase3b_report.py - the report of the Phase 3b YOLOX chip window: TT versus TensorRT, per cell, with PRE-REGISTERED criteria.

==========================================================================================================================================================
PRE-REGISTRATION (written BEFORE any TT YOLOX output exists; these criteria are OURS: the PLAN has no numeric target for Phase 3, only "a TT-versus-TensorRT
comparison table per module, each module GPU-free")

  REVISION 1: 2026-11-22 03:58 KST (= 2026-11-21 18:58 UTC), written by the Phase 3b build workflow: the file was created at 03:58:03 KST; the only later edit before this text
  was frozen was this line's timestamp (03:58 KST, 13 seconds later), no criterion was touched. The sha256 of the CRIT block below is recorded in docs/phase3/yolox-backend.md.
  Nothing in CRIT below may change after the first TT YOLOX output
  exists. A later change is a NEW revision line here with its date and the reason, the old values stay in a comment, and the report prints the revision count.
  The criteria are the design of docs/phase3/yolox-design.md section 7 (written 2026-11-22 before any code), unchanged here.

  REVISION 2: 2026-11-22, edited between about 05:15 and 06:00 KST by the Phase 3b review-fix workflow (nothing is committed, so no external timestamp exists), STILL BEFORE ANY TT YOLOX OUTPUT (the chip was not used by either workflow). LOGIC ONLY: the CRIT block,
  the floor-relative formulas, the exit rule, GATED_CELLS and TT_FAIL_KEYS are unchanged (the sha256 prefix of the CRIT block, f1dadc6596bbdd2a, is checked by the report itself:
  `phase3b_report.py --crit-hash` prints it, the method is "the text from the line that starts with `CRIT = {` up to and including the first `}` at the end of a line"). Two independent reviewers found
  that revision 1 could read PASS from an incomplete or failed TT run (a run with status bad_result, a dead node, or only half of the frames paired was never looked at) and that a
  degenerate TT output (zero ROIs, no masks) made a criterion INCOMPLETE or crashed the report instead of failing. This revision adds (1) the criterion e, RUN COMPLETENESS, part of the
  exit verdict like a1..d: every run that feeds a criterion (the TT runs and TRT r1) has status ok, no `failed` block, process_died 0, objects_out = masks_out = frames_in, no
  duplicate stamps and no mask without an objects message; and the comparisons that feed c1..c5, a3, a4 and b (TT JPEG and TT lossless against TRT r1, the fp32 reference against TRT r1,
  TT lossless against the reference) paired ALL frames (frames_paired = frames_in of TRT r1, no frame in only one of the runs, no paired frame without a mask): recall and precision
  are summed over the frames present in BOTH runs, so a lost frame would otherwise leave the sums silently; (2) degenerate output is a failure: a TT list with zero ROIs on a baseline
  that has ROIs scores recall 0 and precision 0, a missing mask agreement scores 0.0, and any criterion that still cannot be evaluated because a number is missing or malformed is FAIL with the reason
  (never an exception, never INCOMPLETE for degenerate TT output; INCOMPLETE stays for a run or comparison that was not made); (3) the line "verdict by the PLAN's wording" is "not applicable" when the TT server was a fake; (4) the report prints the run
  status, the frame counts and the CRIT hash check. The deadline procedure of the JPEG pass (design 6.6) is stated in docs/phase3/yolox-backend.md section 9. No criterion that could make a PASS out of a
  FAIL was added or loosened; the new ones can only turn a PASS into FAIL or INCOMPLETE. The JPEG-pass deadline is now decided by phase3b_matrix.sh from the contract check
  before any replay (docs/phase3/yolox-backend.md section 9); the rule's numbers (80 / 100 ms, 100 / 150 ms) are unchanged. Correction of the REVISION 1 text above: the file's birth
  time (`stat -c %w`) is 03:58:20.387 KST, not 03:58:03; the file times are the only evidence of the moment of writing (nothing is committed): COMMIT THIS FILE BEFORE THE CHIP WINDOW.

  What had been SEEN when the margins and minima were chosen (and again at this revision): (1) TensorRT int8 and fp32 CPU-reference outputs on 16 frames of
  PandaSet 019 front at 2 Hz and the JPEG sensitivity on 3 frames (design recon, docs/phase3/yolox-design.md B3 to B5, T5); (2) AFTER the design and BEFORE this
  file, during the development of the replay and comparison tools, two 80-frame TensorRT int8 replays of the 019 front bag (the prebuilt package and the patched
  package with backend tensorrt: identical outputs, 2,949 ROIs, 10.4 Hz mean receive rate, receive period p99 103.6 ms): TensorRT data only. NO TT YOLOX output of any
  kind exists: no chip run, no fake-server output was used to choose a number; the fp32 reference on the 80-frame cells had not been run. The numbers 0.02 (margin),
  0.90 / 0.95 (absolute minima), 120 ms, 9.5 Hz, 0.95 (rate share), 100 / 80 ms (deadline rule) are choices of this design; 0.95 / 0.95 / 0.05 / 0.99 and IoU 0.5
  are the model card's own smoke-test gates (relaxed from a maximum to the 95th percentile for the score difference).

  WHY floor-relative: TensorRT int8 is deterministic (two runs are identical: noise floor exactly 0, docs/phase3/yolox-design.md B3), so a TRT-versus-TRT floor
  says nothing. The honest yardstick is the distance of an IDEAL-precision implementation of the same numerics (the package's fp32 CPU reference, clip6) from the
  int8 engine, F, measured by the same tool on the same frames and blind to TT. A flat "recall and precision >= 0.95 against TensorRT" would be unfair: on the
  16-frame recon the floor itself was 0.954 / 0.949, so an ideal TT would sit on the line. A TT result "at the floor minus 0.02" is as close to TensorRT as an
  ideal implementation can be expected to be; the absolute minima keep a poor floor from licensing a poor TT.

  MATCHING (the Phase 3a ambiguity between a full-list and a strict reading is NOT repeated): a ROI is (x_offset, y_offset, width, height) with the Autoware label
  AFTER the node's class remap; the matching runs on ALL ROIs of BOTH lists (the node's score_threshold 0.35 is the only score filter), the baseline (A) ROIs in
  descending score each take the unused B ROI of the same label with the highest IoU >= 0.5; recall = matched / |A|, precision = matched / |B|, summed over the frames
  of the cell. compare_yolox.py reports the strict variant (both lists reduced to score >= 0.5 first) and the class-agnostic one next to it; they are not gated.
==========================================================================================================================================================

USAGE
  phase3b_report.py --session DIR [--out DIR]       reads DIR/manifest.json, DIR/compare/<cell>/compare.json and the run directories, writes report.md and report.json
  phase3b_report.py --selftest                      every criterion on synthetic pass / fail / incomplete data, including the floor rule (no ROS, no chip)
  phase3b_report.py --crit-hash                     sha256 prefix of the CRIT block of THIS file and the value written down at the pre-registration
Exit codes: 0 report written; 1 usage / unreadable session; 3 (--crit-hash) the CRIT block differs from the pre-registered one; the verdicts are in the report, not in the exit code (like phase3_report.py).
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys

REVISIONS = 2
PREREGISTERED_CRIT_SHA16 = "f1dadc6596bbdd2a"     # sha256 prefix of the CRIT block as written at revision 1 (2026-11-22 03:58 KST); see crit_block_hash()

# ---- THE PRE-REGISTERED CRITERIA (change only by a new REVISION, see the header) -------------------------------------------------------------------------
CRIT = {
    "iou": 0.5,                      # matching threshold (also the model card's)
    "a1_period_p99_ms": 120.0,       # output period p99, JPEG pass (the input is 100.1 ms)
    "a3_missing_frames": 0,          # frames TRT r1 publishes and TT does not
    "a4_rate_share": 0.95,           # TT mean output rate >= 95 % of TRT's ...
    "a4_rate_hz": 9.5,               # ... and >= 9.5 Hz
    "floor_margin": 0.02,            # c1-c4: floor minus / plus this
    "c1_recall_min": 0.90,
    "c2_precision_min": 0.90,
    "c3_score_p95_max": 0.10,
    "c4_mask_min": 0.95,
    "c5_recall_min": 0.95,           # TT versus the CPU reference: the model card's own gates
    "c5_precision_min": 0.95,
    "c5_score_p95_max": 0.05,
    "c5_mask_min": 0.99,
    "deadline_idle_p99_ms": 80.0,    # deadline rule (reported, not gated): tt.request_timeout_ms stays 100 iff idle round trip p99 <= 80 ms ...
    "deadline_max_ms": 100.0,        # ... and the largest round trip of the 10 Hz pass is below 100 ms with zero timeout lines; otherwise 150 ms
    "deadline_default_ms": 100,
    "deadline_fallback_ms": 150,
}
GATED_CELLS = ("p019_front", "p090_front")
REPORTED_CELLS = ("p019_front_left", "p019_front_right", "p090_front_left", "p090_front_right")
TT_FAIL_KEYS = ("no_reply", "inference_failed", "detection_failed", "to_down", "probation_failed")     # criterion a2: the node log lines, all must be 0
ORDER = {"PASS": 0, "UNDETERMINED": 1, "INCOMPLETE": 2, "FAIL": 3}
# criterion e (REVISION 2): the runs that feed a criterion, and the comparisons that must have paired ALL frames
E_RUN_ROLES = ("trt_r1", "tt_jpeg_1", "tt_lossless_1", "tt_lossless_2")
E_PAIRS = (("tt_jpeg_1", "trt_r1"), ("tt_lossless_1", "trt_r1"), ("ref_clip6", "trt_r1"), ("tt_lossless_1", "ref_clip6"))
GUARDED = (TypeError, KeyError, ValueError, AttributeError, IndexError, ZeroDivisionError)


def crit_block_hash(source_text):
    """sha256 (hex, first 16 characters) of the text from the line `CRIT = {` up to and including the first `}` that ends a line: the block of the pre-registered numbers."""
    a = source_text.index("\nCRIT = {\n") + 1          # the line that starts the block (not a mention of it inside the header text)
    b = source_text.index("}\n", a) + 2
    return hashlib.sha256(source_text[a:b].encode("utf-8")).hexdigest()[:16]


def own_crit_hash():
    try:
        with open(os.path.abspath(__file__), encoding="utf-8") as fh:
            return crit_block_hash(fh.read())
    except (OSError, ValueError):
        return None


def worst(statuses):
    statuses = [s for s in statuses if s in ORDER]
    return max(statuses, key=lambda s: ORDER[s]) if statuses else "INCOMPLETE"


def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


# ----------------------------------------------------------------------------------------------------------------- reading a cell
def get_pair(compare, b, a):
    for p in (compare or {}).get("pairs", []):
        if p["b"] == b and p["a"] == a:
            return p
    return None


def gated(pair, key="iou0.5", var="same_label_all_rois"):
    try:
        return pair["matching"][key][var]
    except (KeyError, TypeError):
        return None


def metrics(pair):
    """recall, precision, score-difference p95, mask agreement of a pair. None when the pair is missing or the baseline (A) has no ROIs at all (nothing to recall: not a TT result).
    DEGENERATE OUTPUT IS SCORED, not skipped (REVISION 2): a B list without a single ROI against a baseline that has some is recall 0 and precision 0 (compare_yolox gives precision
    None for n_b = 0), and a mask agreement that does not exist (no frame with a mask on both sides) is 0.0 with mask_missing set; the criteria then FAIL on the numbers."""
    g = gated(pair)
    if g is None or not g.get("n_a"):
        return None
    recall, precision = g.get("recall"), g.get("precision")
    if not g.get("n_b"):
        recall, precision = 0.0, 0.0
    sd = g.get("score_diff") or {}
    mask = (pair.get("mask") or {}).get("agreement_mean")
    return {"recall": recall, "precision": precision, "score_p95": sd.get("p95"), "score_max": sd.get("max"),
            "mask": 0.0 if mask is None else mask, "mask_missing": mask is None, "b_empty": not g.get("n_b"),
            "n_a": g["n_a"], "n_b": g["n_b"], "matched": g["matched"], "label_agreement": g.get("label_agreement"),
            "class_agnostic_recall": (gated(pair, var="class_agnostic") or {}).get("recall"), "format_identical": (pair.get("format") or {}).get("identical"),
            "a_only": pair.get("a_only"), "b_only": pair.get("b_only"), "frames_paired": pair.get("frames_paired")}


def parse_gpu_apps(text, container_pids_ok=True):
    """gpu_apps_host.txt: one line every 3 s "<epoch> apps: <pid, name, mem;...> | container_pids: <pid pid ...>". Returns (samples, offending) where
    offending = samples in which a compute-app pid of the host GPU is a pid of the container."""
    n, bad = 0, []
    for line in text.splitlines():
        m = re.match(r"^(\d+) apps: (.*?) \| container_pids: (.*)$", line)
        if not m:
            continue
        n += 1
        pids = set(m.group(3).split())
        apps = {a.split(",")[0].strip() for a in m.group(2).split(";") if a.strip() and "no running" not in a.lower() and a.strip() != "none" and a.split(",")[0].strip().isdigit()}
        if apps & pids:
            bad.append(m.group(1))
    return n, bad


def gpu_hidden(run_dir, meta):
    """Criterion d for one TT run: no GPU device nodes in the container, CUDA_VISIBLE_DEVICES set and empty, no CUDA error line in the node log, no compute pid of the container."""
    why, ok = [], True
    env = os.path.join(run_dir, "env_check.txt")
    if not os.path.isfile(env):
        return "INCOMPLETE", ["no env_check.txt"]
    t = open(env, encoding="utf-8", errors="replace").read()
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
    ga = os.path.join(run_dir, "gpu_apps_host.txt")
    if os.path.isfile(ga):
        n, bad = parse_gpu_apps(open(ga, encoding="utf-8", errors="replace").read())
        if bad:
            ok = False
            why.append("a compute process of the container's pids on the host GPU in %d of %d samples" % (len(bad), n))
        else:
            why.append("%d host samples every 3 s: no compute pid of the container" % n)
    else:
        why.append("no gpu_apps_host.txt (the host-side sampler did not run)")
    return ("PASS" if ok else "FAIL"), why


def load_json(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_info(session, run):
    d = os.path.join(session, run["dir"]) if run.get("dir") else None
    meta = load_json(os.path.join(d, "replay_meta.json")) if d else None
    return d, meta


def completeness(runs, compare, session):
    """Criterion e (REVISION 2): RUN COMPLETENESS. Returns (status, note, details). FAIL when a run that feeds a criterion failed or lost frames, or a comparison paired fewer
    than all frames; INCOMPLETE when the information needed to tell is missing; PASS otherwise. recall and precision are sums over the frames present in BOTH runs of a pair, so
    without this criterion a frame that TensorRT published and TT did not would drop out of the denominators silently."""
    problems, missing, rows_runs, rows_pairs = [], [], [], []
    runs_cmp = (compare or {}).get("runs", {})
    n_frames = None
    for role in E_RUN_ROLES:
        r = runs.get(role)
        if r is None:
            continue
        _d, meta = run_info(session, r)
        meta = meta or {}
        counts = meta.get("node_log_counts") or {}
        cr = runs_cmp.get(role) or {}
        failed = meta.get("failed")
        row = {"role": role, "status": r.get("status"), "frames_in": meta.get("frames_in"), "objects_out": meta.get("objects_out"), "masks_out": meta.get("masks_out"),
               "process_died": counts.get("process_died"), "failed": (failed or {}).get("reason"), "duplicate_stamps": cr.get("duplicate_stamps_dropped"),
               "masks_without_objects": cr.get("masks_without_objects_message")}
        rows_runs.append(row)
        if role == "trt_r1" and isinstance(meta.get("frames_in"), int):
            n_frames = meta["frames_in"]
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
        elif counts.get("process_died", 0):
            problems.append("%s: the node process died (%d 'process has died' lines)" % (role, counts["process_died"]))
        fi, oo, mo = meta.get("frames_in"), meta.get("objects_out"), meta.get("masks_out")
        if not isinstance(fi, int) or fi <= 0:
            problems.append("%s: no frame went into the node (frames_in %s)" % (role, fi))
        elif oo != fi or mo != fi:
            problems.append("%s: %s objects messages and %s masks out of %d frames in" % (role, oo, mo, fi))
        if cr.get("duplicate_stamps_dropped"):
            problems.append("%s: %d duplicate stamps in the recording" % (role, cr["duplicate_stamps_dropped"]))
        if cr.get("masks_without_objects_message"):
            problems.append("%s: %d masks without an objects message" % (role, cr["masks_without_objects_message"]))
    for b, a in E_PAIRS:
        if b not in runs or a not in runs:
            continue
        p = get_pair(compare, b, a)
        if p is None:
            missing.append("no comparison %s against %s" % (b, a))
            continue
        fwm = (p.get("mask") or {}).get("frames_without_mask")
        rows_pairs.append({"b": b, "a": a, "frames_paired": p.get("frames_paired"), "a_only": p.get("a_only"), "b_only": p.get("b_only"), "frames_without_mask": fwm})
        short = []
        if n_frames is not None and p.get("frames_paired") != n_frames:
            short.append("%s of %d frames paired" % (p.get("frames_paired"), n_frames))
        if p.get("a_only"):
            short.append("%d frames only in %s" % (p["a_only"], a))
        if p.get("b_only"):
            short.append("%d frames only in %s" % (p["b_only"], b))
        if fwm:
            short.append("%d paired frames without a mask on one side (not scored in the mask agreement)" % fwm)
        if short:
            problems.append("%s against %s: %s" % (b, a, ", ".join(short)))
    if not any(r in runs for r in ("tt_jpeg_1", "tt_lossless_1")):
        status, note = "INCOMPLETE", "no TT run"
    elif problems:
        status, note = "FAIL", "; ".join(problems[:6]) + (" (+%d more)" % (len(problems) - 6) if len(problems) > 6 else "")
    elif missing:
        status, note = "INCOMPLETE", "; ".join(missing[:6])
    else:
        status, note = "PASS", "every run ok, objects = masks = frames in, no dead node, no duplicate; every comparison paired all frames"
    return status, note, {"runs": rows_runs, "pairs": rows_pairs, "problems": problems, "missing": missing}


# ----------------------------------------------------------------------------------------------------------------- one cell
def evaluate_cell(cell, runs, compare, session, contract=None):
    """runs: {role: {"dir", "status", ...}} with roles trt_r1, trt_r2, ref_clip6, ref_relu, tt_lossless_1, tt_lossless_2, tt_jpeg_1; compare: the compare.json of the cell."""
    res = {"cell": cell, "gated": cell in GATED_CELLS, "criteria": {}, "reported": {}}
    C = res["criteria"]

    def crit(name, status, value=None, limit=None, note=""):
        C[name] = {"status": status, "value": value, "limit": limit, "note": note}

    def guarded(names, fn):
        """One group of criteria. A number that is missing or malformed in a way nobody foresaw is a FAIL with the reason (REVISION 2), never an exception that ends the report."""
        try:
            fn()
        except GUARDED as e:
            for k in names:
                if k not in C:
                    crit(k, "FAIL" if k != "c6" else "UNDETERMINED", note="could not be evaluated (%s: %s): counted as FAIL" % (type(e).__name__, e))

    def have(role):
        r = runs.get(role)
        return r is not None and r.get("status") in ("ok", "bad_result")

    def pair(b, a):
        return get_pair(compare, b, a)

    runs_cmp = (compare or {}).get("runs", {})

    # ---- a: rate and failures (JPEG pass at 10 Hz) ----
    def group_a():
        if not have("tt_jpeg_1") or "tt_jpeg_1" not in runs_cmp:
            for k in ("a1", "a3", "a4", "b"):
                crit(k, "INCOMPLETE", note="the JPEG pass of the TT node did not run or was not compared")
            return
        rp = runs_cmp["tt_jpeg_1"].get("receive_period") or {}
        p99 = rp.get("period_ms_p99")
        crit("a1", "PASS" if p99 is not None and p99 <= CRIT["a1_period_p99_ms"] else ("FAIL" if p99 is not None else "UNDETERMINED"), p99, "<= %g ms" % CRIT["a1_period_p99_ms"], "output period p99 from the receive times")
        p = pair("tt_jpeg_1", "trt_r1")
        if p is None:
            for k in ("a3", "a4", "b"):
                crit(k, "INCOMPLETE", note="no TT-JPEG against TRT pair (TRT r1 missing?)")
            return
        crit("a3", "PASS" if p["a_only"] <= CRIT["a3_missing_frames"] else "FAIL", p["a_only"], "<= %d" % CRIT["a3_missing_frames"], "frames TRT r1 publishes and TT does not (A-only)")
        tr = (runs_cmp.get("trt_r1", {}).get("receive_period") or {}).get("mean_rate_hz")
        tt = rp.get("mean_rate_hz")
        if tr is None or tt is None:
            crit("a4", "UNDETERMINED", note="no mean rate")
        else:
            ok = tt >= CRIT["a4_rate_share"] * tr and tt >= CRIT["a4_rate_hz"]
            crit("a4", "PASS" if ok else "FAIL", tt, ">= max(%g x TRT %.3f, %g) Hz" % (CRIT["a4_rate_share"], tr, CRIT["a4_rate_hz"]), "mean output rate from the receive times")
        crit("b", "PASS" if p["format"]["identical"] else "FAIL", p["format"]["n_mismatches"], "0 mismatches", "; ".join(m["what"] for m in p["format"]["mismatches"][:5]))
    guarded(("a1", "a3", "a4", "b"), group_a)

    # ---- a2: no client failure line in any TT node log ----
    def group_a2():
        a2_bad, a2_missing = [], []
        for role in ("tt_jpeg_1", "tt_lossless_1", "tt_lossless_2"):
            if role not in runs:
                continue
            _d, meta = run_info(session, runs[role])
            counts = (meta or {}).get("node_log_counts")
            if counts is None:
                a2_missing.append(role)
                continue
            n = sum(counts.get(k, 0) for k in TT_FAIL_KEYS)
            if n:
                a2_bad.append("%s: %d (%s)" % (role, n, ", ".join("%s %d" % (k, counts.get(k, 0)) for k in TT_FAIL_KEYS if counts.get(k, 0))))
        if not any(r in runs for r in ("tt_jpeg_1", "tt_lossless_1")):
            crit("a2", "INCOMPLETE", note="no TT run")
        else:
            crit("a2", "FAIL" if a2_bad else ("INCOMPLETE" if a2_missing else "PASS"), 0 if not a2_bad else len(a2_bad), "0 lines", "; ".join(a2_bad) or ("no node log counts for " + ", ".join(a2_missing) if a2_missing else "no_reply, inference_failed, detection_failed, -> Down, probation_failed: all 0"))
    guarded(("a2",), group_a2)

    # ---- c: accuracy of the lossless pass against TRT, with the floor ----
    def group_c():
        floor = metrics(pair("ref_clip6", "trt_r1"))
        noise = metrics(pair("trt_r2", "trt_r1"))
        cross = metrics(pair("tt_lossless_1", "trt_r1"))
        res["floor"], res["noise"], res["cross_lossless"] = floor, noise, cross
        if noise is not None:
            ident = noise["recall"] == 1.0 and noise["precision"] == 1.0 and noise["mask"] == 1.0 and (noise["score_p95"] or 0.0) == 0.0
            crit("c6", "PASS" if ident else "UNDETERMINED", [noise["recall"], noise["precision"], noise["mask"], noise["score_p95"]], "identical (1, 1, 1, 0)",
                 "TRT r2 against r1" + ("" if ident else ": NOT identical, the difference widens the floor below and is reported"))
            widen = {"recall": 1.0 - noise["recall"], "precision": 1.0 - noise["precision"], "mask": 1.0 - noise["mask"], "score_p95": noise["score_p95"] or 0.0}
        else:
            crit("c6", "UNDETERMINED", note="no TRT repeat on this cell (r2 only runs on the gated cells)")
            widen = {"recall": 0.0, "precision": 0.0, "mask": 0.0, "score_p95": 0.0}
        if floor is None or cross is None:
            why = "the fp32 reference (ref_clip6) against TRT" if floor is None else "the lossless TT pass against TRT"
            for k in ("c1", "c2", "c3", "c4"):
                crit(k, "INCOMPLETE" if (cross is None or not have("ref_clip6")) else "UNDETERMINED", note="no pair: " + why + " (pair missing, or the TensorRT baseline has no ROIs)")
            res["thresholds"] = None
            return
        m = CRIT["floor_margin"]
        thr = {"c1": max(CRIT["c1_recall_min"], floor["recall"] - m - widen["recall"]), "c2": max(CRIT["c2_precision_min"], floor["precision"] - m - widen["precision"]),
               "c3": min(CRIT["c3_score_p95_max"], (floor["score_p95"] or 0.0) + m + widen["score_p95"]), "c4": max(CRIT["c4_mask_min"], floor["mask"] - m - widen["mask"])}
        res["thresholds"] = thr
        degenerate = (" TT LIST EMPTY (no ROI in any frame): scored as 0." if cross["b_empty"] else "") + (" NO MASK AGREEMENT (no frame with a mask on both sides): scored as 0.0." if cross["mask_missing"] else "")
        crit("c1", "PASS" if cross["recall"] >= thr["c1"] else "FAIL", cross["recall"], ">= %.4f (floor %.4f)" % (thr["c1"], floor["recall"]), "recall of TT (lossless) against TRT r1." + degenerate)
        crit("c2", "PASS" if cross["precision"] >= thr["c2"] else "FAIL", cross["precision"], ">= %.4f (floor %.4f)" % (thr["c2"], floor["precision"]), "precision." + degenerate)
        crit("c3", "PASS" if cross["score_p95"] is not None and cross["score_p95"] <= thr["c3"] else "FAIL", cross["score_p95"], "<= %.4f (floor %s)" % (thr["c3"], fmt(floor["score_p95"])),
             "score difference p95." + (" No matched pair, so no score difference: FAIL." if cross["score_p95"] is None else ""))
        crit("c4", "PASS" if cross["mask"] >= thr["c4"] else "FAIL", cross["mask"], ">= %.4f (floor %.4f)" % (thr["c4"], floor["mask"]), "mask pixel agreement, mean over frames." + degenerate)
    guarded(("c1", "c2", "c3", "c4", "c6"), group_c)

    def group_c5():
        ref5 = metrics(pair("tt_lossless_1", "ref_clip6"))
        res["tt_vs_ref"] = ref5
        if ref5 is None:
            crit("c5", "INCOMPLETE" if not (have("tt_lossless_1") and have("ref_clip6")) else "UNDETERMINED", note="no TT-lossless against the CPU reference pair (pair missing, or the reference has no ROIs)")
            return
        ok = (ref5["recall"] >= CRIT["c5_recall_min"] and ref5["precision"] >= CRIT["c5_precision_min"] and ref5["score_p95"] is not None and ref5["score_p95"] <= CRIT["c5_score_p95_max"]
              and ref5["mask"] >= CRIT["c5_mask_min"])
        crit("c5", "PASS" if ok else "FAIL", [ref5["recall"], ref5["precision"], ref5["score_p95"], ref5["mask"]],
             "recall >= %g, precision >= %g, score p95 <= %g, mask >= %g" % (CRIT["c5_recall_min"], CRIT["c5_precision_min"], CRIT["c5_score_p95_max"], CRIT["c5_mask_min"]),
             "TT lossless against the fp32 clip6 reference (the model card's own gates)" + (". TT LIST EMPTY: scored as 0." if ref5["b_empty"] else "") + (". NO MASK AGREEMENT: scored as 0.0." if ref5["mask_missing"] else ""))
    guarded(("c5",), group_c5)

    # ---- d: GPU hidden, every TT run ----
    def group_d():
        d_stat, d_notes = [], []
        for role in ("tt_jpeg_1", "tt_lossless_1", "tt_lossless_2"):
            if role not in runs:
                continue
            d, meta = run_info(session, runs[role])
            s, why = gpu_hidden(d, meta) if d else ("INCOMPLETE", ["no run directory"])
            d_stat.append(s)
            d_notes.append("%s: %s (%s)" % (role, s, "; ".join(why)))
        crit("d", worst(d_stat) if d_stat else "INCOMPLETE", len(d_stat), "every TT run GPU-free", "; ".join(d_notes) or "no TT run")
    guarded(("d",), group_d)

    # ---- e: run completeness (REVISION 2) ----
    def group_e():
        status, note, details = completeness(runs, compare, session)
        res["completeness"] = details
        crit("e", status, len(details["problems"]), "0 problems: every run ok, objects = masks = frames in, all frames paired", note)
    guarded(("e",), group_e)

    # ---- reported, not gated ----
    def group_reported():
        R = res["reported"]
        R["jpeg_vs_trt"] = metrics(pair("tt_jpeg_1", "trt_r1"))
        R["jpeg_vs_lossless"] = metrics(pair("tt_jpeg_1", "tt_lossless_1"))
        R["tt_repeat_lossless"] = metrics(pair("tt_lossless_2", "tt_lossless_1"))
        R["relu_negative_control"] = metrics(pair("ref_relu", "trt_r1"))
        R["strict_ge0.5_lossless_vs_trt"] = (lambda g: None if g is None else {"recall": g["recall"], "precision": g["precision"]})(gated(pair("tt_lossless_1", "trt_r1"), var="strict_ge0.5_both"))
        R["strict_ge0.5_floor"] = (lambda g: None if g is None else {"recall": g["recall"], "precision": g["precision"]})(gated(pair("ref_clip6", "trt_r1"), var="strict_ge0.5_both"))
        R["iou0.7_lossless_vs_trt"] = (lambda g: None if g is None else {"recall": g["recall"], "precision": g["precision"]})(gated(pair("tt_lossless_1", "trt_r1"), key="iou0.7"))
        series = {}
        for role in ("tt_jpeg_1", "tt_lossless_1", "trt_r1"):
            s = (runs_cmp.get(role) or {}).get("debug_series") or {}
            series[role] = {k: {"n": v["n"], "p50": (v["after_first"] or {}).get("p50"), "p95": (v["after_first"] or {}).get("p95"), "p99": (v["after_first"] or {}).get("p99"),
                                "max": (v["after_first"] or {}).get("max")} for k, v in s.items() if not k.startswith("pipeline_latency")}
        R["timing_ms"] = series
        for role in ("tt_jpeg_1", "tt_lossless_1", "trt_r1"):
            rp = (runs_cmp.get(role) or {}).get("receive_period")
            if rp:
                R.setdefault("receive_period", {})[role] = rp
    try:
        group_reported()
    except GUARDED as e:
        res["reported"]["error"] = "the reported (not gated) numbers could not be read (%s: %s)" % (type(e).__name__, e)
    res["verdict"] = worst([c["status"] for k, c in C.items() if k != "c6"])
    res["criteria_that_decide"] = [k for k, c in C.items() if k != "c6" and c["status"] != "PASS"]
    return res


def deadline_rule(cells, contract):
    """The frozen rule of docs/phase3/yolox-design.md 6.6 (reported, not gated)."""
    idle = ((contract or {}).get("idle_roundtrip") or {}) if contract else {}
    p99 = idle.get("p99_ms")
    mx = [((c["reported"].get("timing_ms") or {}).get("tt_jpeg_1") or {}).get("tt/roundtrip_ms", {}).get("max") for c in cells.values()]
    mx = [x for x in mx if x is not None]
    timeouts = 0
    for c in cells.values():
        a2 = c["criteria"].get("a2", {})
        if a2.get("status") == "FAIL":
            timeouts += 1
    if p99 is None or not mx:
        return {"decision": "UNDETERMINED", "default_ms": CRIT["deadline_default_ms"], "note": "needs the contract check's idle round trips and the 10 Hz passes"}
    keep = p99 <= CRIT["deadline_idle_p99_ms"] and max(mx) < CRIT["deadline_max_ms"] and timeouts == 0
    return {"decision": "keep %d ms" % CRIT["deadline_default_ms"] if keep else "use %d ms" % CRIT["deadline_fallback_ms"], "idle_p99_ms": p99, "max_roundtrip_10hz_ms": max(mx), "cells_with_client_failures": timeouts}


# ----------------------------------------------------------------------------------------------------------------- the whole session
def evaluate_session(session):
    man = load_json(os.path.join(session, "manifest.json"))
    if man is None:
        raise ValueError("%s has no readable manifest.json" % session)
    contract = load_json(os.path.join(session, "contract", "contract.json"))
    cells = {}
    by_cell = {}
    for r in man.get("runs", []):
        by_cell.setdefault(r["cell"], {})[r["role"]] = r
    for cell in sorted(by_cell):
        compare = load_json(os.path.join(session, "compare", cell, "compare.json"))
        cells[cell] = evaluate_cell(cell, by_cell[cell], compare, session, contract)
    gated_cells = [c for c in GATED_CELLS if c in cells]
    exit_verdict = worst([cells[c]["verdict"] for c in GATED_CELLS]) if all(c in cells for c in GATED_CELLS) else "INCOMPLETE"
    plan = {"table_exists": bool(cells), "gpu_free": all(c["criteria"].get("d", {}).get("status") == "PASS" for c in cells.values()) if cells else False}
    plan["verdict"] = "met" if plan["table_exists"] and plan["gpu_free"] else "not met"
    if man.get("fake_server"):      # REVISION 2: a rehearsal's table is made of a fake's output; the line must not read "met" if it is copied out of context
        plan["verdict"] = "not applicable (rehearsal: the TT server was a fake)"
    crit_now = own_crit_hash()
    crit_check = {"sha256_16_now": crit_now, "sha256_16_preregistered": PREREGISTERED_CRIT_SHA16, "unchanged": crit_now == PREREGISTERED_CRIT_SHA16}
    return {"session": session, "revisions": REVISIONS, "crit": CRIT, "crit_check": crit_check, "exit_condition": {"gated_cells": list(GATED_CELLS), "present": gated_cells, "verdict": exit_verdict},
            "plan_wording": plan, "cells": cells, "deadline_rule": deadline_rule(cells, contract), "contract": contract, "manifest_summary": {"runs": len(man.get("runs", [])), "deviations": man.get("deviations", []), "fake_server": man.get("fake_server")}}


def render_md(rep):
    L = ["# Phase 3b: YOLOX on Tenstorrent versus TensorRT - report", ""]
    if rep["manifest_summary"].get("fake_server"):
        L += ["> **REHEARSAL, NOT A TT RESULT.** The TT server of this session was a fake (%s): no chip was used, every TT row below is the fake's output (synthetic boxes) run through the real node. "
              "What this session proves is the harness, not the model." % rep["manifest_summary"]["fake_server"], ""]
    L += [
         "Session `%s`. **These criteria are OURS** (the PLAN has no numeric target); they were written down in `phase3b_report.py` (revision %d of the file; REVISION 2 only added completeness logic) before any TT YOLOX output existed, "
         "with the disclosure of the TensorRT-only data that had been seen (header of the script)." % (rep["session"], rep["revisions"]),
         "CRIT block sha256 prefix %s, pre-registered %s: **%s**." % (rep["crit_check"]["sha256_16_now"], rep["crit_check"]["sha256_16_preregistered"],
                                                                      "unchanged" if rep["crit_check"]["unchanged"] else "CHANGED SINCE THE PRE-REGISTRATION: the criteria of this report are not the pre-registered ones"), "",
         "## Exit condition (pre-registered): **%s**" % rep["exit_condition"]["verdict"], "",
         "Gated cells: %s (present: %s). FAIL > INCOMPLETE > UNDETERMINED > PASS over the criteria a1..a4, b, c1..c5, d, e of every gated cell." % (", ".join(rep["exit_condition"]["gated_cells"]), ", ".join(rep["exit_condition"]["present"]) or "none"), "",
         "Verdict by the PLAN's wording (\"a TT-versus-TensorRT comparison table per module, each module GPU-free\"): **%s** (reported separately from the pre-registered verdict)." % rep["plan_wording"]["verdict"], ""]
    rows = []
    for cell, c in rep["cells"].items():
        for k, v in c["criteria"].items():
            val = v["value"]
            val = ", ".join(fmt(x) for x in val) if isinstance(val, list) else fmt(val)
            rows.append([cell + (" (gated)" if c["gated"] else ""), k, v["status"], val, v["limit"] or "", (v["note"] or "")[:160]])
    L += ["## Criteria per cell", "", "| cell | criterion | result | value | limit | note |", "| --- | --- | --- | --- | --- | --- |"]
    L += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    L += ["", "## Run completeness (criterion e: what the other criteria were computed from)", "",
          "Recall and precision are summed over the frames present in BOTH runs of a pair; a frame that one run lost is only visible here and in criterion e.", "",
          "| cell | run | status | frames in | objects out | masks out | process died lines | failed | duplicate stamps | masks without objects |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        for r in (c.get("completeness") or {}).get("runs", []):
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (cell, r["role"], r["status"], fmt(r["frames_in"]), fmt(r["objects_out"]), fmt(r["masks_out"]), fmt(r["process_died"]),
                                                                          (r["failed"] or "-")[:80], fmt(r["duplicate_stamps"]), fmt(r["masks_without_objects"])))
    L += ["", "| cell | pair (B against A) | frames paired | only in A | only in B | paired frames without a mask |", "| --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        for r in (c.get("completeness") or {}).get("pairs", []):
            L.append("| %s | %s against %s | %s | %s | %s | %s |" % (cell, r["b"], r["a"], fmt(r["frames_paired"]), fmt(r["a_only"]), fmt(r["b_only"]), fmt(r["frames_without_mask"])))
    L += ["", "## Floor and TT against TensorRT (lossless pass), IoU >= 0.5, same label, ALL ROIs of both lists", "",
          "| cell | pair | recall | precision | score diff p95 | mask agreement | A ROIs | B ROIs | class-agnostic recall | label agreement |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        for name, m in (("floor: fp32 clip6 ref vs TRT", c.get("floor")), ("TRT r2 vs r1 (repeat)", c.get("noise")), ("TT lossless vs TRT", c.get("cross_lossless")), ("TT lossless vs fp32 ref", c.get("tt_vs_ref")),
                        ("TT jpeg vs TRT", c["reported"].get("jpeg_vs_trt")), ("TT jpeg vs TT lossless", c["reported"].get("jpeg_vs_lossless")), ("TT repeat (lossless r2 vs r1)", c["reported"].get("tt_repeat_lossless")),
                        ("negative control: relu ref vs TRT", c["reported"].get("relu_negative_control"))):
            if m:
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (cell, name, fmt(m["recall"]), fmt(m["precision"]), fmt(m["score_p95"]), fmt(m["mask"]), m["n_a"], m["n_b"], fmt(m["class_agnostic_recall"]), fmt(m["label_agreement"])))
    L += ["", "Thresholds derived from the floor (c1..c4): " + "; ".join("%s %s: %s" % (cell, "", json.dumps({k: round(v, 4) for k, v in c["thresholds"].items()}) if c.get("thresholds") else "n/a") for cell, c in rep["cells"].items()), ""]
    L += ["## Deadline rule (reported)", "", "```", json.dumps(rep["deadline_rule"], indent=1), "```", ""]
    L += ["## Run counts", "", "%d runs in the manifest; deviations: %s" % (rep["manifest_summary"]["runs"], "; ".join(rep["manifest_summary"]["deviations"]) or "none"), ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--crit-hash", action="store_true", help="print the sha256 prefix of the CRIT block of this file and the pre-registered value")
    a = ap.parse_args(argv)
    if a.crit_hash:
        now = own_crit_hash()
        print("CRIT block sha256 prefix: %s\npre-registered:          %s\n%s" % (now, PREREGISTERED_CRIT_SHA16, "unchanged" if now == PREREGISTERED_CRIT_SHA16 else "CHANGED"))
        return 0 if now == PREREGISTERED_CRIT_SHA16 else 3
    if a.selftest:
        return selftest()
    if not a.session:
        ap.error("--session DIR or --selftest")
    try:
        rep = evaluate_session(a.session)
    except ValueError as e:
        print("phase3b_report.py: %s" % e, file=sys.stderr)
        return 1
    out = a.out or a.session
    os.makedirs(out, exist_ok=True)
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(render_md(rep) + "\n")
    print(render_md(rep))
    return 0


# ----------------------------------------------------------------------------------------------------------------- self-test
def _pair(b, a, recall, precision, p95, mask, n_a=100, n_b=100, a_only=0, identical=True, mism=0, strict=None, agn=None, paired=80, b_only=0, fwm=0):
    g = {"n_a": n_a, "n_b": n_b, "matched": int(round(recall * n_a)), "recall": recall, "precision": precision, "score_diff": {"p95": p95, "max": (p95 or 0) * 1.5}, "label_agreement": 0.99}
    m = {"iou0.5": {"same_label_all_rois": g, "class_agnostic": dict(g, recall=agn if agn is not None else recall)}, "iou0.7": {"same_label_all_rois": g}}
    if strict:
        m["iou0.5"]["strict_ge0.5_both"] = {"recall": strict[0], "precision": strict[1], "score_diff": {"p95": p95}}
    return {"a": a, "b": b, "kind": "x", "frames_paired": paired, "a_only": a_only, "b_only": b_only, "matching": m, "mask": {"agreement_mean": mask, "frames_without_mask": fwm},
            "format": {"identical": identical, "n_mismatches": mism, "mismatches": [{"what": "field x"}] * mism}}


def _synthetic_cell(session, cell, **kw):
    """Builds the run directories of one cell and its compare.json; returns (runs, compare). kw overrides single numbers to make criteria fail."""
    d = dict(floor=(0.954, 0.949, 0.038, 0.982), cross=(0.95, 0.945, 0.040, 0.975), ttref=(0.97, 0.97, 0.03, 0.995), noise=(1.0, 1.0, 0.0, 1.0), jpeg_p99=104.0, jpeg_rate=10.3, trt_rate=10.4,
             a_only=0, identical=True, counts={}, cuda=0, nodes="", env_nv="", env_cuda="", with_jpeg=True, with_ref=True, with_r2=True, apps="", cross_n_b=100, ttref_n_b=100)
    d.update(kw)
    runs, cmp_runs = {}, {}
    roles = ["trt_r1"] + (["trt_r2"] if d["with_r2"] else []) + (["ref_clip6", "ref_relu"] if d["with_ref"] else []) + ["tt_lossless_1", "tt_lossless_2"] + (["tt_jpeg_1"] if d["with_jpeg"] else [])
    for role in roles:
        rd = os.path.join("runs", cell, role)
        os.makedirs(os.path.join(session, rd), exist_ok=True)
        counts = {k: 0 for k in ("error", "warn", "cuda_error")}
        counts.update({k: 0 for k in TT_FAIL_KEYS})
        if role.startswith("tt_"):
            counts.update(d["counts"])
            counts["cuda_error"] = d["cuda"]
            open(os.path.join(session, rd, "env_check.txt"), "w").write("backend: tt\nnvidia device nodes in the container: [%s]\nCUDA_VISIBLE_DEVICES: [%s]\n" % (d["env_nv"], d["env_cuda"]))
            open(os.path.join(session, rd, "gpu_apps_host.txt"), "w").write("".join("%d apps: %s | container_pids: 100 101 102\n" % (1000 + i, d["apps"] or "none") for i in range(5)))
        json.dump({"backend": "tt" if role.startswith("tt_") else "tensorrt", "frames_in": 80, "objects_out": 80, "masks_out": 80, "node_log_counts": counts}, open(os.path.join(session, rd, "replay_meta.json"), "w"))
        runs[role] = {"cell": cell, "role": role, "dir": rd, "status": "ok"}
        rate = d["jpeg_rate"] if role == "tt_jpeg_1" else d["trt_rate"]
        cmp_runs[role] = {"label": role, "receive_period": {"mean_rate_hz": rate, "period_ms_p99": d["jpeg_p99"] if role == "tt_jpeg_1" else 103.0}, "debug_series": {
            "tt/roundtrip_ms": {"n": 79, "first": 90.0, "after_first": {"p50": 41.0, "p95": 48.0, "p99": 52.0, "max": 60.0}}} if role.startswith("tt_") else {}}
    pairs = [_pair("ref_clip6", "trt_r1", *d["floor"]) if d["with_ref"] else None, _pair("trt_r2", "trt_r1", *d["noise"]) if d["with_r2"] else None, _pair("tt_lossless_1", "trt_r1", *d["cross"], strict=(0.93, 0.93), n_b=d["cross_n_b"]),
             _pair("tt_lossless_1", "ref_clip6", *d["ttref"], n_b=d["ttref_n_b"]) if d["with_ref"] else None, _pair("tt_lossless_2", "tt_lossless_1", 1.0, 1.0, 0.0, 1.0),
             _pair("ref_relu", "trt_r1", 0.92, 0.60, 0.03, 0.97) if d["with_ref"] else None,
             _pair("tt_jpeg_1", "trt_r1", 0.93, 0.93, 0.04, 0.97, a_only=d["a_only"], identical=d["identical"], mism=0 if d["identical"] else 2) if d["with_jpeg"] else None,
             _pair("tt_jpeg_1", "tt_lossless_1", 0.97, 0.97, 0.03, 0.99) if d["with_jpeg"] else None]
    return runs, {"runs": cmp_runs, "pairs": [p for p in pairs if p]}


def selftest():
    import shutil
    import tempfile
    n_ok = [0]

    def check(cond, what):
        n_ok[0] += 1
        print(("PASS " if cond else "FAIL ") + what)
        if not cond:
            raise SystemExit("selftest failed: " + what)

    tmp = tempfile.mkdtemp(prefix="phase3b_report_selftest_")
    try:
        def run_case(post=None, **kw):
            sess = os.path.join(tmp, "s%d" % n_ok[0])
            runs, cmp = _synthetic_cell(sess, "p019_front", **kw)
            if post:
                post(sess, runs, cmp)
            os.makedirs(os.path.join(sess, "compare", "p019_front"), exist_ok=True)
            json.dump(cmp, open(os.path.join(sess, "compare", "p019_front", "compare.json"), "w"))
            return evaluate_cell("p019_front", runs, cmp, sess)

        ok = run_case()
        check(ok["verdict"] == "PASS" and ok["criteria_that_decide"] == [], "a good cell passes every criterion (a1..a4, b, c1..c5, d); c6 is reported")
        check(abs(ok["thresholds"]["c1"] - 0.934) < 1e-9 and abs(ok["thresholds"]["c2"] - 0.929) < 1e-9 and abs(ok["thresholds"]["c3"] - 0.058) < 1e-9 and abs(ok["thresholds"]["c4"] - 0.962) < 1e-9,
              "floor rule on the recon numbers 0.954 / 0.949 / 0.038 / 0.982: thresholds 0.934 / 0.929 / 0.058 / 0.962 (design 7.4)")
        check(run_case(cross=(0.93, 0.945, 0.040, 0.975))["criteria"]["c1"]["status"] == "FAIL", "c1: recall 0.93 is below floor - 0.02 = 0.934")
        check(run_case(cross=(0.95, 0.92, 0.040, 0.975))["criteria"]["c2"]["status"] == "FAIL", "c2: precision 0.92 is below 0.929")
        check(run_case(cross=(0.95, 0.945, 0.07, 0.975))["criteria"]["c3"]["status"] == "FAIL", "c3: score p95 0.07 is above floor + 0.02 = 0.058")
        check(run_case(cross=(0.95, 0.945, 0.040, 0.955))["criteria"]["c4"]["status"] == "FAIL", "c4: mask agreement 0.955 is below 0.962")
        low = run_case(floor=(0.80, 0.80, 0.2, 0.90), cross=(0.85, 0.85, 0.15, 0.93))
        check(low["thresholds"]["c1"] == 0.90 and low["thresholds"]["c3"] == 0.10 and low["thresholds"]["c4"] == 0.95 and low["criteria"]["c1"]["status"] == "FAIL",
              "a poor floor does not license a poor TT: the absolute minima 0.90 / 0.10 / 0.95 hold (recall 0.85 fails)")
        check(run_case(floor=(0.999, 0.999, 0.0, 1.0), cross=(0.975, 0.99, 0.0, 0.999))["criteria"]["c1"]["status"] == "FAIL", "a perfect floor is not an excuse either: floor 0.999 - 0.02 = 0.979 > recall 0.975")
        wid = run_case(noise=(0.99, 0.99, 0.01, 0.99), cross=(0.93, 0.945, 0.040, 0.975))
        check(wid["criteria"]["c6"]["status"] == "UNDETERMINED" and wid["criteria"]["c1"]["status"] == "PASS" and abs(wid["thresholds"]["c1"] - 0.924) < 1e-9,
              "c6: a TRT repeat that is not identical is reported and widens the floor (recall threshold 0.934 -> 0.924)")
        check(run_case(ttref=(0.94, 0.97, 0.03, 0.995))["criteria"]["c5"]["status"] == "FAIL", "c5: recall 0.94 against the CPU reference is below the card's 0.95")
        check(run_case(ttref=(0.97, 0.97, 0.06, 0.995))["criteria"]["c5"]["status"] == "FAIL", "c5: score p95 0.06 above the card's 0.05")
        check(run_case(ttref=(0.97, 0.97, 0.03, 0.985))["criteria"]["c5"]["status"] == "FAIL", "c5: mask 0.985 below the card's 0.99")
        check(run_case(jpeg_p99=125.0)["criteria"]["a1"]["status"] == "FAIL", "a1: output period p99 125 ms exceeds 120 ms")
        check(run_case(a_only=1)["criteria"]["a3"]["status"] == "FAIL" and run_case(a_only=0)["criteria"]["a3"]["status"] == "PASS", "a3: one frame that TRT publishes and TT does not fails; none passes")
        check(run_case(jpeg_rate=9.4)["criteria"]["a4"]["status"] == "FAIL" and run_case(jpeg_rate=9.9, trt_rate=10.6)["criteria"]["a4"]["status"] == "FAIL"
              and run_case(jpeg_rate=9.9, trt_rate=10.4)["criteria"]["a4"]["status"] == "PASS", "a4: below 9.5 Hz fails, below 95 % of TRT's rate fails (9.9 of 10.6), 9.9 of 10.4 passes")
        a2 = run_case(counts={"detection_failed": 2})
        check(a2["criteria"]["a2"]["status"] == "FAIL" and "detection_failed" in a2["criteria"]["a2"]["note"], "a2: a 'detection failed:' line in a TT node log fails")
        check(run_case(counts={"to_down": 1})["criteria"]["a2"]["status"] == "FAIL" and run_case(counts={"probation_failed": 1})["criteria"]["a2"]["status"] == "FAIL", "a2: '-> Down' and 'probation request failed' lines fail")
        check(run_case(identical=False)["criteria"]["b"]["status"] == "FAIL", "b: a format mismatch fails")
        check(run_case(env_nv="/dev/nvidia0")["criteria"]["d"]["status"] == "FAIL", "d: a GPU device node in a TT container fails")
        check(run_case(env_cuda="unset")["criteria"]["d"]["status"] == "FAIL", "d: CUDA_VISIBLE_DEVICES not set and empty fails")
        check(run_case(cuda=1)["criteria"]["d"]["status"] == "FAIL", "d: a CUDA error line in the node log fails")
        check(run_case(apps="101, python3, 400 MiB;")["criteria"]["d"]["status"] == "FAIL" and run_case(apps="777, other, 10 MiB;")["criteria"]["d"]["status"] == "PASS",
              "d: a compute pid of the container on the host GPU fails, an unrelated pid does not")
        inc = run_case(with_jpeg=False)
        check(inc["verdict"] == "INCOMPLETE" and all(inc["criteria"][k]["status"] == "INCOMPLETE" for k in ("a1", "a3", "a4", "b")), "no JPEG pass: a1, a3, a4, b are INCOMPLETE and the cell verdict is INCOMPLETE")
        inc = run_case(with_ref=False)
        check(inc["criteria"]["c1"]["status"] == "INCOMPLETE" and inc["criteria"]["c5"]["status"] == "INCOMPLETE", "no CPU reference: c1..c5 are INCOMPLETE (no floor: no verdict)")
        check(worst(["PASS", "UNDETERMINED"]) == "UNDETERMINED" and worst(["FAIL", "INCOMPLETE", "PASS"]) == "FAIL" and worst(["INCOMPLETE", "UNDETERMINED"]) == "INCOMPLETE", "FAIL > INCOMPLETE > UNDETERMINED > PASS")
        check(ok["reported"]["strict_ge0.5_lossless_vs_trt"] == {"recall": 0.93, "precision": 0.93} and ok["reported"]["jpeg_vs_lossless"]["recall"] == 0.97, "the strict variant and the JPEG effect are reported, not gated")
        # ---- REVISION 2: completeness (criterion e) and degenerate output
        def set_meta(sess, runs, role, counts=None, **upd):
            path = os.path.join(sess, runs[role]["dir"], "replay_meta.json")
            m = json.load(open(path))
            m.update(upd)
            if counts:
                m["node_log_counts"].update(counts)
            json.dump(m, open(path, "w"))

        def pair_of(cmp, b, a):
            return get_pair(cmp, b, a)

        check(ok["criteria"]["e"]["status"] == "PASS" and len(ok["completeness"]["runs"]) == 4 and len(ok["completeness"]["pairs"]) == 4, "e: a good cell passes; the report keeps the 4 run rows and the 4 pair rows it was computed from")

        def half_lossless(sess, runs, cmp):      # the synthetic cell of the second reviewer: a dead node, bad_result, half of the frames paired
            runs["tt_lossless_1"]["status"] = "bad_result"
            runs["tt_lossless_1"]["reason"] = "node died"
            set_meta(sess, runs, "tt_lossless_1", counts={"process_died": 1}, objects_out=40, masks_out=40, failed={"rc": 4, "reason": "node died", "sut": True})
            p = pair_of(cmp, "tt_lossless_1", "trt_r1")
            p["frames_paired"], p["a_only"] = 40, 40
        bad = run_case(half_lossless)
        check(bad["criteria"]["e"]["status"] == "FAIL" and bad["verdict"] == "FAIL" and all(bad["criteria"][k]["status"] == "PASS" for k in ("c1", "c2", "c3", "c4", "c5", "a1", "a3", "b")),
              "e: bad_result + a dead node + 40 of 80 frames paired is FAIL although c1..c5, a1, a3 and b read PASS on the frames that remain (this cell was PASS before REVISION 2)")
        note = bad["criteria"]["e"]["note"]
        check("bad_result" in note and "node failed: yes" in note and "died" in note and "40 of 80 frames paired" in note and "40 frames only in trt_r1" in note, "e: the note names every reason (bad_result, failed, died, 40 of 80 paired, 40 only in the baseline)")

        def one(post):
            return run_case(post)["criteria"]["e"]
        check(one(lambda s_, r, c: r["tt_lossless_1"].update(status="bad_result"))["status"] == "FAIL", "e: a run recorded as bad_result alone fails")
        check(one(lambda s_, r, c: set_meta(s_, r, "tt_jpeg_1", failed={"rc": 4, "reason": "x", "sut": True}))["status"] == "FAIL", "e: a `failed` block in replay_meta alone fails")
        check(one(lambda s_, r, c: set_meta(s_, r, "tt_lossless_2", counts={"process_died": 2}))["status"] == "FAIL", "e: process_died lines in the node log alone fail (also on the TT repeat)")
        check(one(lambda s_, r, c: set_meta(s_, r, "tt_jpeg_1", objects_out=79))["status"] == "FAIL" and one(lambda s_, r, c: set_meta(s_, r, "trt_r1", masks_out=79))["status"] == "FAIL",
              "e: objects_out or masks_out below frames_in fails (the TT run and the TensorRT baseline alike)")
        check(one(lambda s_, r, c: set_meta(s_, r, "tt_jpeg_1", frames_in=0))["status"] == "FAIL", "e: no frame in fails")
        check(one(lambda s_, r, c: pair_of(c, "tt_lossless_1", "trt_r1").update(frames_paired=79, a_only=1))["status"] == "FAIL", "e: one frame of TRT that the lossless TT run did not publish fails (c1..c4 would not have seen it)")
        check(one(lambda s_, r, c: pair_of(c, "ref_clip6", "trt_r1").update(frames_paired=79, b_only=1))["status"] == "FAIL", "e: the floor pair is held to all frames too")
        check(one(lambda s_, r, c: pair_of(c, "tt_jpeg_1", "trt_r1")["mask"].update(frames_without_mask=2))["status"] == "FAIL", "e: paired frames without a mask are not silently left out of the mask agreement")
        check(one(lambda s_, r, c: c["runs"]["tt_jpeg_1"].update(duplicate_stamps_dropped=2))["status"] == "FAIL" and one(lambda s_, r, c: c["runs"]["tt_lossless_1"].update(masks_without_objects_message=1))["status"] == "FAIL",
              "e: duplicate stamps and masks without an objects message fail")
        check(one(lambda s_, r, c: r["tt_lossless_1"].update(status="infra_failed"))["status"] == "INCOMPLETE" and one(lambda s_, r, c: os.remove(os.path.join(s_, r["tt_jpeg_1"]["dir"], "replay_meta.json")))["status"] == "INCOMPLETE",
              "e: an infrastructure failure or a missing replay_meta.json is INCOMPLETE (nothing is known), not FAIL")
        check(one(lambda s_, r, c: c["pairs"].remove(pair_of(c, "tt_lossless_1", "trt_r1")))["status"] == "INCOMPLETE", "e: a missing comparison is INCOMPLETE")
        check(run_case(with_jpeg=False)["criteria"]["e"]["status"] == "PASS", "e: the criteria of the missing JPEG pass are INCOMPLETE on their own; e only looks at the runs that exist")

        # degenerate TT output is a failure, not missing data and not a crash
        empty = run_case(cross=(0.0, None, None, 0.0), cross_n_b=0, ttref=(0.0, None, None, 0.0), ttref_n_b=0)
        check(empty["verdict"] == "FAIL" and all(empty["criteria"][k]["status"] == "FAIL" for k in ("c1", "c2", "c3", "c4", "c5")) and "EMPTY" in empty["criteria"]["c1"]["note"],
              "a TT list without a single ROI on a baseline that has some: c1..c5 FAIL (recall 0, precision 0), the cell is FAIL, not INCOMPLETE (was INCOMPLETE / UNDETERMINED before REVISION 2)")
        check(empty["cross_lossless"]["recall"] == 0.0 and empty["cross_lossless"]["precision"] == 0.0 and empty["cross_lossless"]["b_empty"], "the empty list is scored recall 0.0 and precision 0.0 in the table too")
        nomask = run_case(cross=(0.95, 0.945, 0.04, None), ttref=(0.97, 0.97, 0.03, None))
        check(nomask["criteria"]["c4"]["status"] == "FAIL" and nomask["criteria"]["c5"]["status"] == "FAIL" and "NO MASK AGREEMENT" in nomask["criteria"]["c4"]["note"] and nomask["verdict"] == "FAIL",
              "no mask agreement (published objects but no masks): c4 and c5 FAIL with the reason, the report is written (this raised a TypeError before REVISION 2)")
        nofloormask = run_case(floor=(0.954, 0.949, 0.038, None))
        check(nofloormask["thresholds"]["c4"] == CRIT["c4_mask_min"] and nofloormask["criteria"]["c4"]["status"] == "PASS", "a floor without mask agreement falls back to the absolute minimum of c4, no exception")

        def malformed(sess, runs, cmp):
            del pair_of(cmp, "tt_jpeg_1", "trt_r1")["format"]
        mal = run_case(malformed)
        check(mal["criteria"]["b"]["status"] == "FAIL" and "could not be evaluated" in mal["criteria"]["b"]["note"] and mal["criteria"]["a1"]["status"] == "PASS" and mal["verdict"] == "FAIL",
              "a criterion that cannot be evaluated is FAIL with the reason (KeyError caught), the others are kept, the report is still written")

        # the CRIT block and the pre-registration
        check(own_crit_hash() == PREREGISTERED_CRIT_SHA16, "the CRIT block of this file has the pre-registered sha256 prefix %s" % PREREGISTERED_CRIT_SHA16)
        src = open(os.path.abspath(__file__), encoding="utf-8").read()
        check(crit_block_hash(src.replace('"floor_margin": 0.02', '"floor_margin": 0.03')) != PREREGISTERED_CRIT_SHA16 and crit_block_hash(src.replace("REVISIONS = 2", "REVISIONS = 3")) == PREREGISTERED_CRIT_SHA16,
              "changing one number of the CRIT block changes the hash; changing anything outside it does not")

        # a whole session: two gated cells, the exit verdict is the worst of them, the report renders
        sess = os.path.join(tmp, "full")
        runs_all = []
        for cell, kw in (("p019_front", {}), ("p090_front", {"cross": (0.90, 0.945, 0.04, 0.975)})):
            runs, cmp = _synthetic_cell(sess, cell, **kw)
            runs_all += list(runs.values())
            os.makedirs(os.path.join(sess, "compare", cell), exist_ok=True)
            json.dump(cmp, open(os.path.join(sess, "compare", cell, "compare.json"), "w"))
        json.dump({"runs": runs_all, "deviations": ["synthetic"]}, open(os.path.join(sess, "manifest.json"), "w"))
        os.makedirs(os.path.join(sess, "contract"), exist_ok=True)
        json.dump({"idle_roundtrip": {"p99_ms": 70.0}}, open(os.path.join(sess, "contract", "contract.json"), "w"))
        rep = evaluate_session(sess)
        check(rep["exit_condition"]["verdict"] == "FAIL" and rep["cells"]["p019_front"]["verdict"] == "PASS" and rep["cells"]["p090_front"]["verdict"] == "FAIL", "exit condition: one failing gated cell makes the exit verdict FAIL")
        check(rep["plan_wording"]["verdict"] == "met", "the PLAN's wording is reported separately (table exists, GPU hidden in every TT run: met)")
        check(rep["deadline_rule"]["decision"] == "keep 100 ms", "deadline rule: idle p99 70 ms and 10 Hz maximum 60 ms keep 100 ms")
        md = render_md(rep)
        check("These criteria are OURS" in md and "Exit condition (pre-registered): **FAIL**" in md and "p090_front (gated)" in md, "the report says the criteria are ours, names the verdict and the gated cells")
        check("## Run completeness" in md and "| p019_front | tt_lossless_1 | ok | 80 | 80 | 80 |" in md and "tt_jpeg_1 against trt_r1 | 80 | 0 | 0 | 0 |" in md,
              "the report prints the run status, the frame counts and frames paired / only in A / only in B")
        check("**unchanged**" in md and rep["crit_check"]["unchanged"], "the report states that the CRIT block is unchanged since the pre-registration")
        man_fake = json.load(open(os.path.join(sess, "manifest.json")))
        man_fake["fake_server"] = "stub"
        json.dump(man_fake, open(os.path.join(sess, "manifest.json"), "w"))
        rep_fake = evaluate_session(sess)
        check(rep_fake["plan_wording"]["verdict"].startswith("not applicable") and "**not applicable" in render_md(rep_fake) and "REHEARSAL, NOT A TT RESULT" in render_md(rep_fake),
              "a rehearsal does not print 'met' for the PLAN's wording")
        man_fake.pop("fake_server")
        json.dump(man_fake, open(os.path.join(sess, "manifest.json"), "w"))
        part = {k: v for k, v in rep.items()}
        check(evaluate_session(sess)["revisions"] == REVISIONS, "the revision count is printed")
        shutil.rmtree(os.path.join(sess, "compare", "p090_front"))
        check(evaluate_session(sess)["exit_condition"]["verdict"] in ("INCOMPLETE", "FAIL"), "a missing comparison makes the cell INCOMPLETE (never a silent PASS)")
        miss = {"runs": runs_all[:0]}
        json.dump(miss, open(os.path.join(sess, "manifest.json"), "w"))
        check(evaluate_session(sess)["exit_condition"]["verdict"] == "INCOMPLETE", "no gated cell in the manifest: the exit condition is INCOMPLETE")
        json.dump({"idle_roundtrip": {"p99_ms": 95.0}}, open(os.path.join(sess, "contract", "contract.json"), "w"))
        check(deadline_rule(rep["cells"], {"idle_roundtrip": {"p99_ms": 95.0}})["decision"] == "use 150 ms", "deadline rule: idle p99 95 ms > 80 ms moves the deadline to 150 ms")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("selftest: %d checks passed" % n_ok[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
