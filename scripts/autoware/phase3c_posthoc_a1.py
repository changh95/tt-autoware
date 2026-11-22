#!/usr/bin/env python3
"""Phase 3c, BEVDet: the post-hoc revision of criterion a1, printed next to the pre-registered verdict.

WHAT THIS IS. The measurement session p3c_w1 ended with the pre-registered verdict FAIL because of one criterion, a1 (output period p99 of every
JPEG run <= 1.2 x the nominal input period; limit 600 ms in report.json). On 2026-11-22, AFTER the result was known, the owner chose option (c) of
docs/phase3/bevdet-results.md section 1 (change a1 afterwards, as was done for the CenterPoint rate criteria). The owner chose option (c) only and
named no number: the factor and the limit below were set by applying the CenterPoint rule (scripts/autoware/phase3_report.py CRIT:
a_period_p99_factor_of_nominal 1.5) and are not a number the owner stated or confirmed (the owner can change it: --factor, or REVISED_FACTOR):

    a1' = output period p99 of every JPEG run <= 1.5 x the nominal input period, the same limit in every cell.

The factor 1.5 is borrowed from that precedent. It was NOT fitted to the failing value, but it was chosen after the data were seen, so the margin of
the failing value to the new limit is not evidence of anything. The revision does not explain the late output and is not evidence that it is
harmless (docs/phase3/bevdet-results.md section 5.1). Nothing else changes: every other criterion keeps its pre-registered limit and its
stored verdict, copied unchanged from report.json. The original verdict (FAIL) and the original numbers stay in the record: this script never
touches report.md or report.json, and the frozen report tool (phase3c_report.py, tag p3c-freeze) is not imported and not changed.

WHAT IT DOES. Reads <session>/report.json, takes the a1 rows (the output period p99 of each JPEG run, per cell), and prints both verdicts side by side
(ORIGINAL: a1 <= the stored limit; REVISED: a1' <= 1.5 x nominal) per cell and overall. It recomputes nothing about accuracy. It writes two NEW
files next to the report: report_posthoc.md and report_posthoc.json (deterministic: the same session gives the same bytes).

WHERE THE NUMBERS COME FROM.
  - original limit: report.json "crit"."a1_period_p99_ms" (600.0), as the frozen report stored it.
  - the p99 values: report.json "cells".<cell>."reported"."receive_period".<run>."period_ms_p99"; they must equal "criteria"."a1"."value".
  - nominal input period: report.json does NOT store it. The frozen tool names it in the comment of its CRIT block ("1.2 x the 500.07 ms input
    period") and docs/phase3/bevdet-criteria.md names it in the a1 row. This script READS that number from those two files (text only, read-only,
    not imported; both must agree) or takes --nominal-period-ms. It is cross-checked against the original limit (1.2 x nominal must round to the
    stored limit) and against the CAM_FRONT stamps the session recorded (informational, within 1 ms or the script stops).
  - the new factor: --factor, default 1.5 (the constant REVISED_FACTOR, the recorded rule). scripts/autoware/phase3_report.py is read for the CenterPoint
    precedent's factor when readable; a difference from the factor in use is printed as a note, not an error. A factor other than the default writes
    report_posthoc_factor<F>.md / .json, so the recorded report_posthoc.md / .json (factor 1.5) are never overwritten by another factor.

FAILS LOUDLY (nonzero exit, nothing written): exit 2 = report.json lacks something this script needs; exit 3 = the pre-registered verdict is not
reproduced (the stored a1 status, a stored cell verdict or the stored exit_condition verdict differs from what the stored numbers give under the
original limit), or the report's own hash check is not "unchanged", or the nominal period is inconsistent with the stored limit.

Standard library only. Run as: python3 -I scripts/autoware/phase3c_posthoc_a1.py --session <dir>      (python3 -I ... --selftest for the self-test)
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys

SCHEMA = "phase3c_posthoc_a1/1"
OUT_MD = "report_posthoc.md"
OUT_JSON = "report_posthoc.json"
PROTECTED = ("report.md", "report.json")                    # never written, never edited

ORDER = {"PASS": 0, "UNDETERMINED": 1, "INCOMPLETE": 2, "FAIL": 3}      # same order as the frozen tool: FAIL > INCOMPLETE > UNDETERMINED > PASS
GATED_CRITERIA = ("a1", "a2", "a3", "a4", "b", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c9", "c10", "j1", "j2", "j3", "d", "e")      # per gated cell (the frozen tool's list)
ORIGINAL_FACTOR = 1.2                                       # the pre-registered rule: a1 <= 1.2 x nominal (bevdet-criteria.md, row a1; CRIT comment)
REVISED_FACTOR = 1.5                                        # the post-hoc rule: a1' <= 1.5 x nominal (CenterPoint precedent, phase3_report.py CRIT); default of --factor
LIMIT_ROUNDING_TOL_MS = 0.5                                 # 1.2 x 500.07 = 600.084 is stored as 600.0 (whole milliseconds)
INPUT_PERIOD_TOL_MS = 1.0                                   # sanity bound of the session's own recorded input stamps against the nominal period
DECISION = {"who": "owner", "date": "2026-11-22", "answer": "c", "post_hoc": True, "owner_stated_factor": False,
            "text": "change a1 afterwards, as for the CenterPoint rate criteria; the owner chose option (c) only and gave no number: the factor and the limit "
                    "were set by applying the CenterPoint rule and are not a number the owner stated or confirmed"}
PASS_QUALIFIER = "post-hoc a1'; within the pre-registered tolerance of the bf16 floor, see docs/phase3/bevdet-criteria.md section 7"   # the frozen tool's PASS wording (headline(), m10)
LATE_OUTPUT_NOTE = ("The revision does not explain the late output (%s; the results page records one output of 15 with the cause undetermined, "
                    "docs/phase3/bevdet-results.md section 5.1; REPORTED there, not recomputed here) and is not evidence that it is harmless.")

NOMINAL_RE = re.compile(r"1\.2 x the ([0-9]+(?:\.[0-9]+)?) ms input period")
PRECEDENT_RE = re.compile(r'"a_period_p99_factor_of_nominal"\s*:\s*([0-9]+(?:\.[0-9]+)?)')


class Fatal(Exception):
    def __init__(self, code, msg):
        Exception.__init__(self, msg)
        self.code = code
        self.msg = msg


def worst(statuses):
    statuses = [s if s in ORDER else "INCOMPLETE" for s in statuses]
    return max(statuses, key=lambda s: ORDER[s]) if statuses else "INCOMPLETE"


# ------------------------------------------------------------------------------------------------------------------ reading what the report stores
def need(d, *path):
    """d[path[0]][path[1]]... or Fatal(2) naming the missing key."""
    cur = d
    for i, k in enumerate(path):
        if not isinstance(cur, dict) or k not in cur:
            raise Fatal(2, "report.json lacks %s" % "/".join(str(p) for p in path[:i + 1]))
        cur = cur[k]
    return cur


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None


def nominal_from_texts(tool_text, doc_text):
    """The nominal input period named by the frozen tool's CRIT comment and by the criteria doc. Returns (value, source text). Fatal(2) when the
    tool names none, Fatal(3) when the two files name different numbers."""
    vals = []
    for label, text in (("scripts/autoware/phase3c_report.py (CRIT comment of a1_period_p99_ms)", tool_text), ("docs/phase3/bevdet-criteria.md (row a1)", doc_text)):
        if text is None:
            continue
        m = NOMINAL_RE.search(text)
        if m:
            vals.append((label, float(m.group(1))))
    if not vals:
        raise Fatal(2, "the nominal input period is not stored in report.json and could not be read from the frozen tool or the criteria doc; give --nominal-period-ms")
    if len(set(v for _, v in vals)) != 1:
        raise Fatal(3, "the frozen tool and the criteria doc name different nominal periods: %s" % "; ".join("%s: %g" % lv for lv in vals))
    return vals[0][1], "; ".join(l for l, _ in vals)


def precedent_factor(text):
    """The CenterPoint precedent's factor as phase3_report.py stores it, or None when it cannot be read."""
    if text is None:
        return None
    m = PRECEDENT_RE.search(text)
    return float(m.group(1)) if m else None


def mean_input_period_ms(image_lines):
    """Mean CAM_FRONT stamp period (ms) over the image rows of one run (images.jsonl), or None."""
    stamps = set()
    for ln in image_lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict) and r.get("cam") == "CAM_FRONT" and isinstance(r.get("stamp_ns"), int):
            stamps.add(r["stamp_ns"])
    s = sorted(stamps)
    if len(s) < 2:
        return None
    return (s[-1] - s[0]) / 1e6 / (len(s) - 1)


# ------------------------------------------------------------------------------------------------------------------ the evaluation (pure)
def status_of(p99, limit):
    return "UNDETERMINED" if p99 is None else ("PASS" if p99 <= limit else "FAIL")


def evaluate(report, nominal_ms, revised_factor=REVISED_FACTOR):
    """Both verdicts from the numbers a report.json stores. Pure: no file access. Raises Fatal."""
    orig_limit = need(report, "crit", "a1_period_p99_ms")
    if not is_num(orig_limit) or not is_num(nominal_ms) or nominal_ms <= 0:
        raise Fatal(2, "crit.a1_period_p99_ms or the nominal period is not a number")
    if not is_num(revised_factor) or not math.isfinite(revised_factor) or revised_factor <= 0:
        raise Fatal(2, "the revised factor %r is not a positive number" % (revised_factor,))
    if abs(ORIGINAL_FACTOR * nominal_ms - orig_limit) > LIMIT_ROUNDING_TOL_MS:
        raise Fatal(3, "the stored original limit %.3f ms is not %g x the nominal period %.3f ms (= %.3f ms) within %.1f ms"
                    % (orig_limit, ORIGINAL_FACTOR, nominal_ms, ORIGINAL_FACTOR * nominal_ms, LIMIT_ROUNDING_TOL_MS))
    rev_limit = revised_factor * nominal_ms

    ex = need(report, "exit_condition")
    stored_exit = need(ex, "verdict")
    gated_cells = need(ex, "gated_cells")
    present = need(ex, "present")
    if not isinstance(gated_cells, list) or not gated_cells or not isinstance(present, list):
        raise Fatal(2, "report.json exit_condition lacks gated_cells / present")
    kstat = need(report, "contract_criterion", "status")
    hc = need(report, "hash_check")
    if hc.get("unchanged") is not True:
        raise Fatal(3, "report.json hash_check.unchanged is not true: the report was not made by the unchanged frozen tool")
    if report.get("integrity") not in ([], None):
        raise Fatal(3, "report.json lists integrity notes: %s" % json.dumps(report.get("integrity"))[:300])
    cells_in = need(report, "cells")

    cells = {}
    for cell in gated_cells:
        if cell not in present:
            continue                                         # a gated cell that is not present: the frozen exit rule below handles it
        c = need(cells_in, cell)
        crit = need(c, "criteria")
        if sorted(crit.keys()) != sorted(GATED_CRITERIA):
            raise Fatal(2, "report.json cell %s criteria are %s, this script expects %s" % (cell, sorted(crit), sorted(GATED_CRITERIA)))
        stored = {k: need(crit, k, "status") for k in GATED_CRITERIA}
        a1 = need(crit, "a1")
        rp = need(c, "reported", "receive_period")
        roles = sorted(r for r in rp if r.startswith("tt_jpeg_"))
        if roles != ["tt_jpeg_1", "tt_jpeg_2"]:
            raise Fatal(2, "report.json cell %s has JPEG runs %s, expected tt_jpeg_1 and tt_jpeg_2 (a1 covers both)" % (cell, roles))
        p99 = [need(rp, r, "period_ms_p99") for r in roles]
        if not all(is_num(v) for v in p99):
            raise Fatal(2, "report.json cell %s: a JPEG run has no numeric period_ms_p99 (%s)" % (cell, p99))
        if a1.get("value") != p99:
            raise Fatal(3, "cell %s: criteria.a1.value %s differs from the receive_period p99 values %s" % (cell, a1.get("value"), p99))
        if stored["a1"] not in ("PASS", "FAIL"):
            raise Fatal(3, "cell %s: the stored a1 status is %s, not a PASS or FAIL that a changed limit could revise" % (cell, stored["a1"]))
        runs = []
        for r, v in zip(roles, p99):
            runs.append({"run": r, "p99_ms": v,
                         "original": {"limit_ms": orig_limit, "margin_ms": round(orig_limit - v, 3), "status": status_of(v, orig_limit)},
                         "revised": {"limit_ms": rev_limit, "margin_ms": round(rev_limit - v, 3), "status": status_of(v, rev_limit)}})
        a1_orig = worst([x["original"]["status"] for x in runs])
        a1_rev = worst([x["revised"]["status"] for x in runs])
        if a1_orig != stored["a1"]:
            raise Fatal(3, "cell %s: the stored a1 status is %s, the stored p99 values %s give %s under the original limit %g ms"
                        % (cell, stored["a1"], p99, a1_orig, orig_limit))
        v_stored = need(c, "verdict")
        v_orig = worst([a1_orig if k == "a1" else stored[k] for k in GATED_CRITERIA])
        if v_orig != v_stored:
            raise Fatal(3, "cell %s: the stored cell verdict is %s, the stored criteria give %s" % (cell, v_stored, v_orig))
        v_rev = worst([a1_rev if k == "a1" else stored[k] for k in GATED_CRITERIA])
        others = {k: crit[k] for k in GATED_CRITERIA if k != "a1"}
        cells[cell] = {"runs": runs, "a1": {"original": a1_orig, "revised": a1_rev, "stored": stored["a1"]},
                       "a3": {"status": stored["a3"], "value": crit["a3"].get("value"), "limit": crit["a3"].get("limit")},
                       "criteria_unchanged": {k: {"status": o["status"], "value": o.get("value"), "limit": o.get("limit")} for k, o in others.items()},
                       "n_criteria": len(GATED_CRITERIA),
                       "n_pass": {"original": sum(1 for k in GATED_CRITERIA if (a1_orig if k == "a1" else stored[k]) == "PASS"),
                                  "revised": sum(1 for k in GATED_CRITERIA if (a1_rev if k == "a1" else stored[k]) == "PASS")},
                       "verdict": {"original": v_orig, "revised": v_rev, "stored": v_stored}}

    def exit_of(which):
        # the frozen tool's rule (exit_verdict): the worst of the gated cells present and of k; a gated cell missing makes it INCOMPLETE at best, a FAIL is never hidden
        w = worst([cells[c]["verdict"][which] for c in cells] + [kstat])
        if len(cells) < len(gated_cells):
            return "FAIL" if w == "FAIL" else "INCOMPLETE"
        return w

    exit_orig, exit_rev = exit_of("original"), exit_of("revised")
    if exit_orig != stored_exit:
        raise Fatal(3, "the stored exit_condition verdict is %s, the stored cells and k give %s under the original limit" % (stored_exit, exit_orig))
    n_crit = sum(c["n_criteria"] for c in cells.values()) + 1
    n_pass = {w: sum(c["n_pass"][w] for c in cells.values()) + (1 if kstat == "PASS" else 0) for w in ("original", "revised")}
    return {"rule": {"nominal_period_ms": nominal_ms, "original_factor": ORIGINAL_FACTOR, "original_limit_ms": orig_limit, "original_limit_exact_ms": round(ORIGINAL_FACTOR * nominal_ms, 3),
                     "revised_factor": revised_factor, "revised_limit_ms": rev_limit},
            "cells": cells, "k": {"status": kstat, "value": report["contract_criterion"].get("value")},
            "exit": {"original": exit_orig, "stored": stored_exit, "revised": exit_rev},
            "counts": {"criteria": n_crit, "pass_original": n_pass["original"], "pass_revised": n_pass["revised"]},
            "changed_criteria": sorted("%s %s" % (cl, k) for cl, c in cells.items() for k in ("a1",) if c["a1"]["original"] != c["a1"]["revised"])}


# ------------------------------------------------------------------------------------------------------------------ rendering
def f3(x):
    return "-" if x is None else "%.3f" % x


def revised_words(verdict):
    """The words printed for the revised verdict. A PASS carries the same qualifier as the frozen tool's PASS (headline(), finding m10): it is not self-explaining."""
    return "PASS (%s)" % PASS_QUALIFIER if verdict == "PASS" else "%s (post-hoc a1')" % verdict


def late_output_note(res):
    """The sentence that says the revision does not explain the late output, or None when no run is beyond the original limit."""
    late = ["%s `%s` %s ms" % (cell, x["run"], f3(x["p99_ms"])) for cell, c in res["cells"].items() for x in c["runs"] if x["original"]["status"] == "FAIL"]
    return LATE_OUTPUT_NOTE % ", ".join(late) if late else None


def factor_sentence(r):
    """What the record says about where the factor comes from: the recorded factor (REVISED_FACTOR) or one given with --factor for this run."""
    if r["revised_factor"] == REVISED_FACTOR:
        return ("The owner chose option (c) only; the factor %g and the limit %s ms were set by applying the CenterPoint rule (`phase3_report.py`) and are not a number the owner stated or confirmed (the owner can change it). "
                "The factor is taken from the CenterPoint precedent, not fitted to the failing value, but it was chosen after the data were seen, so the margin of the failing value to the new limit is not evidence of anything."
                % (r["revised_factor"], f3(r["revised_limit_ms"])))
    return ("This run used `--factor %g`, not the recorded factor %g (REVISED_FACTOR, from the CenterPoint precedent): it is an exploration with another factor, not the recorded revision. "
            "The owner chose option (c) only and stated no number. Any factor was chosen after the data were seen, so the margin of the failing value to the limit is not evidence of anything."
            % (r["revised_factor"], REVISED_FACTOR))


def render_md(res, meta):
    r = res["rule"]
    note = late_output_note(res)
    L = ["# Phase 3c BEVDet: criterion a1, pre-registered and post-hoc revised, side by side", "",
         "Session `%s`. Source: `report.json` of the session (sha256 `%s`), untouched. Written by `scripts/autoware/phase3c_posthoc_a1.py`; `report.md` and `report.json` of the session are not modified." % (meta["session"], meta["report_json_sha256"]), "",
         "**Pre-registered exit condition: %s. Under the post-hoc revision a1' (owner's option (c)): %s; %d of %d criteria PASS (pre-registered: %d of %d).**"
         % (res["exit"]["original"], revised_words(res["exit"]["revised"]), res["counts"]["pass_revised"], res["counts"]["criteria"], res["counts"]["pass_original"], res["counts"]["criteria"]), "",
         "The revision is a **post-hoc** decision: on %s, after the result was known, the owner answered `%s` to the options of docs/phase3/bevdet-results.md section 1 (%s). The original FAIL and every original number stay in the record. %s"
         % (DECISION["date"], DECISION["answer"], "change a1 afterwards, as for the CenterPoint rate criteria", factor_sentence(r)), ""] + \
        ([note, ""] if note else []) + \
        ["## The rule", "",
         "| | original (pre-registered) | revised a1' (post-hoc) |", "| --- | --- | --- |",
         "| rule | output period p99 of every JPEG run <= %g x nominal input period | output period p99 of every JPEG run <= %g x nominal input period, the same limit in every cell |" % (r["original_factor"], r["revised_factor"]),
         "| nominal input period | %s ms | %s ms (same) |" % (f3(r["nominal_period_ms"]), f3(r["nominal_period_ms"])),
         "| limit | %s ms (as stored in report.json; %g x nominal = %s ms) | %s ms (= %g x %s) |" % (f3(r["original_limit_ms"]), r["original_factor"], f3(r["original_limit_exact_ms"]), f3(r["revised_limit_ms"]), r["revised_factor"], f3(r["nominal_period_ms"])), "",
         "Nominal period source: %s. Original limit: `report.json` `crit.a1_period_p99_ms`. Factor %g: %s." % (meta["nominal_source"], r["revised_factor"], meta["factor_source"]), "",
         "## a1 per cell and JPEG run (margin = limit minus value; negative = beyond the limit)", "",
         "| cell | run | output period p99 [ms] | original limit [ms] | original margin [ms] | original verdict | revised limit [ms] | revised margin [ms] | revised verdict |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell, c in res["cells"].items():
        for x in c["runs"]:
            L.append("| %s | %s | %s | <= %s | %s | %s | <= %s | %s | %s |" % (cell, x["run"], f3(x["p99_ms"]), f3(x["original"]["limit_ms"]), f3(x["original"]["margin_ms"]), x["original"]["status"],
                                                                         f3(x["revised"]["limit_ms"]), f3(x["revised"]["margin_ms"]), x["revised"]["status"]))
    L += ["", "## Verdicts per cell and overall", "", "| scope | original (pre-registered) | stored in report.json | revised (a1', post-hoc) | criteria PASS original -> revised |", "| --- | --- | --- | --- | --- |"]
    for cell, c in res["cells"].items():
        L.append("| cell %s, a1 | %s | %s | %s | |" % (cell, c["a1"]["original"], c["a1"]["stored"], c["a1"]["revised"]))
        L.append("| cell %s, all %d criteria | %s | %s | %s | %d -> %d of %d |" % (cell, c["n_criteria"], c["verdict"]["original"], c["verdict"]["stored"], c["verdict"]["revised"], c["n_pass"]["original"], c["n_pass"]["revised"], c["n_criteria"]))
    L.append("| k (contract check of the real server) | %s | %s | %s | |" % (res["k"]["status"], res["k"]["status"], res["k"]["status"]))
    L.append("| **exit condition** | **%s** | **%s** | **%s** | **%d -> %d of %d** |" % (res["exit"]["original"], res["exit"]["stored"], res["exit"]["revised"], res["counts"]["pass_original"], res["counts"]["pass_revised"], res["counts"]["criteria"]))
    L += ["", "The original column is recomputed here from the stored p99 values and the stored limit and equals the verdict stored in report.json at every row (the script stops otherwise).", "",
          "## Every other criterion: copied from report.json, unchanged", "",
          "Only a1 differs between the two verdicts (changed: %s). a3 (outputs B32 publishes that TT does not) already passes with 0 missing outputs in every JPEG run, so no a3' is needed." % ", ".join(res["changed_criteria"] or ["none"]), "",
          "| cell | criterion | stored status | value | limit |", "| --- | --- | --- | --- | --- |"]
    for cell, c in res["cells"].items():
        for k, o in c["criteria_unchanged"].items():
            L.append("| %s | %s | %s | %s | %s |" % (cell, k, o["status"], json.dumps(o["value"]).replace("|", "/"), str(o["limit"]).replace("|", "/")))
    L.append("| session | k | %s | %s | 0 FAIL of all checks |" % (res["k"]["status"], json.dumps(res["k"]["value"])))
    L += ["", "## Checks made before anything was written", ""] + ["- %s" % c for c in meta["checks"]]
    return "\n".join(L) + "\n"


def console(res, meta):
    r = res["rule"]
    out = ["session: %s" % meta["session"], "report.json sha256: %s" % meta["report_json_sha256"],
           "nominal input period %s ms (%s)" % (f3(r["nominal_period_ms"]), meta["nominal_source"]),
           "ORIGINAL a1 <= %s ms (stored; %g x nominal = %s)    REVISED a1' <= %g x nominal = %s ms (post-hoc revision, owner's option (%s) of %s)"
           % (f3(r["original_limit_ms"]), r["original_factor"], f3(r["original_limit_exact_ms"]), r["revised_factor"], f3(r["revised_limit_ms"]), DECISION["answer"], DECISION["date"]),
           factor_sentence(r), ""]
    out.append("%-6s %-11s %10s | %-10s %9s %-5s | %-10s %9s %-5s" % ("cell", "run", "p99 [ms]", "orig lim", "margin", "orig", "rev lim", "margin", "rev"))
    for cell, c in res["cells"].items():
        for x in c["runs"]:
            out.append("%-6s %-11s %10s | %10s %9s %-5s | %10s %9s %-5s" % (cell, x["run"], f3(x["p99_ms"]), f3(x["original"]["limit_ms"]), f3(x["original"]["margin_ms"]), x["original"]["status"],
                                                                     f3(x["revised"]["limit_ms"]), f3(x["revised"]["margin_ms"]), x["revised"]["status"]))
    out.append("")
    for cell, c in res["cells"].items():
        out.append("cell %s: a1 original %s -> revised %s; cell verdict original %s (stored %s) -> revised %s; criteria PASS %d -> %d of %d"
                   % (cell, c["a1"]["original"], c["a1"]["revised"], c["verdict"]["original"], c["verdict"]["stored"], c["verdict"]["revised"], c["n_pass"]["original"], c["n_pass"]["revised"], c["n_criteria"]))
    out.append("k (contract check): %s (copied)" % res["k"]["status"])
    out.append("a3: %s" % ", ".join("%s %s %s" % (cell, c["a3"]["status"], c["a3"]["value"]) for cell, c in res["cells"].items()))
    out.append("changed criteria (original -> revised): %s; every other criterion copied from report.json unchanged" % (", ".join(res["changed_criteria"]) or "none"))
    out.append("")
    out.append("EXIT CONDITION  original (pre-registered): %s (stored in report.json: %s)   revised: %s   criteria PASS %d -> %d of %d"
               % (res["exit"]["original"], res["exit"]["stored"], revised_words(res["exit"]["revised"]), res["counts"]["pass_original"], res["counts"]["pass_revised"], res["counts"]["criteria"]))
    note = late_output_note(res)
    if note:
        out.append(note)
    for c in meta["checks"]:
        out.append("check: %s" % c)
    return "\n".join(out)


def safe_out_paths(out_dir, factor=REVISED_FACTOR):
    """The two output files. The recorded factor writes report_posthoc.md / .json; another factor (--factor) writes report_posthoc_factor<F>.md / .json, so the
    recorded files are not overwritten by an exploration. Never report.md or report.json."""
    suffix = "" if factor == REVISED_FACTOR else "_factor%g" % factor
    names = ("%s%s.md" % (OUT_MD[:-3], suffix), "%s%s.json" % (OUT_JSON[:-5], suffix))
    for n in names:
        if n in PROTECTED:
            raise Fatal(2, "refusing to write %s" % n)
    return os.path.join(out_dir, names[0]), os.path.join(out_dir, names[1])


# ------------------------------------------------------------------------------------------------------------------ session level
def default_session():
    home = os.environ.get("TTAW_HOME")
    if not home:
        raise Fatal(2, "no --session given and TTAW_HOME is not set (source scripts/env.sh)")
    cands = []
    base = os.path.join(home, "logs", "phase3c")
    try:
        names = sorted(os.listdir(base))
    except OSError:
        names = []
    for n in names:
        p = os.path.join(base, n)
        if n.startswith("p3c_w1") and os.path.isfile(os.path.join(p, "report.json")):
            cands.append((os.path.getmtime(os.path.join(p, "report.json")), p))
    if not cands:
        raise Fatal(2, "no p3c_w1* session with a report.json under %s" % base)
    return max(cands)[1]


def factor_source_text(pf, factor):
    """Where the factor comes from, for the record. A difference from the CenterPoint precedent is a printed note, not an error."""
    if factor != REVISED_FACTOR:
        base = "given with --factor for this run (the recorded rule is %g, REVISED_FACTOR, the CenterPoint rule)" % REVISED_FACTOR
    else:
        base = "the CenterPoint rule (phase3_report.py CRIT a_period_p99_factor_of_nominal), applied in this revision; the owner stated no number"
    if pf is None:
        return base + "; the precedent's factor was not re-checked (phase3_report.py not readable or names no factor)"
    if pf == factor:
        return base + "; phase3_report.py a_period_p99_factor_of_nominal = %g was read and equals it" % pf
    return base + "; NOTE: differs from the CenterPoint precedent (phase3_report.py a_period_p99_factor_of_nominal = %g)" % pf


def run(session, nominal_override, here, write=True, factor=REVISED_FACTOR):
    rp = os.path.join(session, "report.json")
    raw = None
    try:
        with open(rp, "rb") as f:
            raw = f.read()
        report = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as e:
        raise Fatal(2, "cannot read %s: %s" % (rp, e))
    if not isinstance(report, dict):
        raise Fatal(2, "%s is not a JSON object" % rp)
    repo = os.path.normpath(os.path.join(here, "..", ".."))
    checks = []
    if nominal_override is not None:
        nominal, nsrc = nominal_override, "--nominal-period-ms (explicit)"
    else:
        nominal, nsrc = nominal_from_texts(read_text(os.path.join(here, "phase3c_report.py")), read_text(os.path.join(repo, "docs", "phase3", "bevdet-criteria.md")))
    fsrc = factor_source_text(precedent_factor(read_text(os.path.join(here, "phase3_report.py"))), factor)
    res = evaluate(report, nominal, factor)
    r = res["rule"]
    checks.append("1.2 x nominal %s ms = %s ms rounds to the stored original limit %s ms (tolerance %.1f ms)" % (f3(nominal), f3(r["original_limit_exact_ms"]), f3(r["original_limit_ms"]), LIMIT_ROUNDING_TOL_MS))
    checks.append("the stored a1 status, every stored cell verdict and the stored exit_condition verdict (%s) are reproduced from the stored p99 values under the original limit" % res["exit"]["stored"])
    checks.append("report.json hash_check.unchanged is true (CRIT %s, FROZEN LOGIC %s, runtime digest %s) and integrity is empty" % (report["hash_check"].get("crit_sha256_16_now"), report["hash_check"].get("logic_sha256_16_now"), report["hash_check"].get("runtime_digest_now")))
    for cell in res["cells"]:                                   # informational cross-check against the input stamps the session recorded
        for x in res["cells"][cell]["runs"]:
            t = read_text(os.path.join(session, "replay", "%s__%s" % (cell, x["run"]), "images.jsonl"))
            m = None if t is None else mean_input_period_ms(t.splitlines())
            if m is None:
                checks.append("input stamps of %s %s: not available (not checked)" % (cell, x["run"]))
                continue
            if abs(m - nominal) > INPUT_PERIOD_TOL_MS:
                raise Fatal(3, "%s %s: the recorded CAM_FRONT stamps give a mean input period of %.3f ms, not within %.1f ms of the nominal %.3f ms" % (cell, x["run"], m, INPUT_PERIOD_TOL_MS, nominal))
            x["recorded_input_period_ms"] = round(m, 3)
            checks.append("input stamps of %s %s (images.jsonl, CAM_FRONT): mean period %.3f ms, within %.1f ms of the nominal period" % (cell, x["run"], m, INPUT_PERIOD_TOL_MS))
    meta = {"session": session, "report_json_sha256": hashlib.sha256(raw).hexdigest(), "nominal_source": nsrc, "factor_source": fsrc, "checks": checks}
    doc = {"schema": SCHEMA, "session": session, "source_report_json_sha256": meta["report_json_sha256"], "decision": DECISION, "nominal_period_source": nsrc, "revised_factor_source": fsrc,
           "rule": res["rule"], "cells": res["cells"], "k": res["k"], "exit": res["exit"], "counts": res["counts"], "changed_criteria": res["changed_criteria"], "checks": checks}
    if write:
        pmd, pjs = safe_out_paths(session, factor)
        with open(pmd, "w", encoding="utf-8") as f:
            f.write(render_md(res, meta))
        with open(pjs, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
        meta["written"] = [pmd, pjs]
    return res, meta


# ------------------------------------------------------------------------------------------------------------------ self-test
def synth(p99, nominal=500.07, orig_limit=600.0, other=None, exit_override=None, cell_override=None, a1_override=None, k="PASS", unchanged=True, cells=("p019", "p090"), extra_cells=None):
    """A report.json-shaped dict. p99 = {cell: [tt_jpeg_1, tt_jpeg_2]}; the stored a1 status and verdicts follow the ORIGINAL rule (as the frozen tool stores them)
    unless overridden; other = {(cell, criterion): status} replaces the status of another criterion."""
    other = other or {}
    cl = {}
    for cell in cells:
        v = p99[cell]
        a1s = "PASS" if all(x <= orig_limit for x in v) else "FAIL"
        if a1_override and cell in a1_override:
            a1s = a1_override[cell]
        crit = {}
        for key in GATED_CRITERIA:
            crit[key] = {"status": other.get((cell, key), "PASS"), "value": None, "limit": "synthetic"}
        crit["a1"] = {"status": a1s, "value": list(v), "limit": "<= %g ms (every JPEG run)" % orig_limit}
        crit["a3"]["value"] = [0, 0]
        verdict = worst([c["status"] for c in crit.values()])
        if cell_override and cell in cell_override:
            verdict = cell_override[cell]
        cl[cell] = {"gated": True, "criteria": crit, "verdict": verdict,
                    "reported": {"receive_period": {"b32": {"period_ms_p99": 502.0}, "tt_lossless_1": {"period_ms_p99": 2500.0}, "tt_jpeg_1": {"period_ms_p99": v[0]}, "tt_jpeg_2": {"period_ms_p99": v[1]}}}}
    allv = [cl[c]["verdict"] for c in cells] + [k]
    ex = worst(allv)
    if extra_cells:
        cl.update(extra_cells)
    return {"crit": {"a1_period_p99_ms": orig_limit}, "hash_check": {"unchanged": unchanged}, "integrity": [],
            "exit_condition": {"gated_cells": list(cells), "present": list(cells), "verdict": exit_override or ex, "headline": exit_override or ex},
            "contract_criterion": {"status": k, "value": [58, 0, 0]}, "cells": cl}


def selftest():
    fails = []
    n = [0]

    def check(cond, msg):
        n[0] += 1
        if not cond:
            fails.append(msg)
            print("  FAIL %s" % msg)

    def expect_fatal(code, fn, msg):
        n[0] += 1
        try:
            fn()
        except Fatal as e:
            if e.code != code:
                fails.append(msg)
                print("  FAIL %s (exit code %d, expected %d: %s)" % (msg, e.code, code, e.msg))
            return
        fails.append(msg)
        print("  FAIL %s (no Fatal raised)" % msg)

    N = 500.07
    OL = 600.0
    RL = REVISED_FACTOR * N
    check(REVISED_FACTOR == 1.5 and abs(RL - 750.105) < 1e-9, "the recorded rule: REVISED_FACTOR = 1.5, revised limit = 1.5 x 500.07 = 750.105 ms exactly (the one check that pins the numbers: update it together with REVISED_FACTOR)")
    good = {"p019": [500.0, 501.0], "p090": [502.0, 503.0]}
    e = evaluate(synth(good), N)
    check(e["exit"] == {"original": "PASS", "stored": "PASS", "revised": "PASS"} and e["counts"] == {"criteria": 39, "pass_original": 39, "pass_revised": 39}, "all runs near nominal: both verdicts PASS, 39 of 39")
    # the real case: one run at 661.967 ms
    e = evaluate(synth({"p019": [661.967, 506.787], "p090": [506.747, 509.936]}), N)
    c = e["cells"]["p019"]
    check(e["exit"] == {"original": "FAIL", "stored": "FAIL", "revised": "PASS"} and c["verdict"] == {"original": "FAIL", "stored": "FAIL", "revised": "PASS"}, "p019 661.967 ms: original FAIL (stored FAIL), revised PASS")
    check(c["runs"][0]["original"]["margin_ms"] == -61.967 and abs(c["runs"][0]["revised"]["margin_ms"] - round(RL - 661.967, 3)) < 1e-9, "margins: -61.967 ms to the original limit, revised limit minus 661.967 ms to the revised limit")
    check(e["cells"]["p090"]["verdict"] == {"original": "PASS", "stored": "PASS", "revised": "PASS"} and e["counts"] == {"criteria": 39, "pass_original": 38, "pass_revised": 39}, "p090 unchanged PASS; 38 -> 39 of 39 criteria PASS")
    check(e["changed_criteria"] == ["p019 a1"], "only p019 a1 changes status")
    # just under / over the ORIGINAL limit (600 ms)
    for v, o, r in ((600.0, "PASS", "PASS"), (600.001, "FAIL", "PASS")):
        e = evaluate(synth({"p019": [v, 500.0], "p090": [500.0, 500.0]}), N)
        check(e["cells"]["p019"]["a1"]["original"] == o and e["cells"]["p019"]["a1"]["revised"] == r and e["exit"]["original"] == o and e["exit"]["revised"] == r, "p99 %.3f ms: original %s, revised %s" % (v, o, r))
    # just under / over the REVISED limit (REVISED_FACTOR x nominal = 750.105 ms)
    for v, r in ((RL, "PASS"), (round(RL + 0.001, 3), "FAIL")):
        e = evaluate(synth({"p019": [500.0, 500.0], "p090": [500.0, v]}), N)
        check(e["cells"]["p090"]["a1"]["original"] == "FAIL" and e["cells"]["p090"]["a1"]["revised"] == r and e["exit"]["original"] == "FAIL" and e["exit"]["revised"] == r, "p99 %.3f ms in the JPEG repeat: original FAIL, revised %s" % (v, r))
    # the repeat run counts too (a1 covers both JPEG runs)
    e = evaluate(synth({"p019": [500.0, RL + 50.0], "p090": [500.0, 500.0]}), N)
    check(e["cells"]["p019"]["a1"]["revised"] == "FAIL" and e["exit"]["revised"] == "FAIL", "one JPEG run above the revised limit fails a1' for the cell and the exit")
    # nothing else changes: another failing criterion keeps the revised exit FAIL
    e = evaluate(synth({"p019": [661.967, 506.787], "p090": [506.747, 509.936]}, other={("p090", "c1"): "FAIL"}), N)
    check(e["cells"]["p019"]["verdict"]["revised"] == "PASS" and e["cells"]["p090"]["verdict"]["revised"] == "FAIL" and e["exit"]["original"] == "FAIL" and e["exit"]["revised"] == "FAIL", "a c1 FAIL in p090 is copied unchanged: revised exit stays FAIL")
    e = evaluate(synth({"p019": [661.967, 506.787], "p090": [506.747, 509.936]}, k="FAIL"), N)
    check(e["exit"]["revised"] == "FAIL", "a failing contract check (k) is copied unchanged: revised exit stays FAIL")
    e = evaluate(synth({"p019": [661.967, 506.787], "p090": [506.747, 509.936]}, other={("p019", "c10"): "UNDETERMINED"}), N)
    check(e["cells"]["p019"]["verdict"]["revised"] == "UNDETERMINED" and e["exit"]["revised"] == "UNDETERMINED", "another criterion that is not PASS is copied: the revised verdict is that status, not PASS")
    # a different original verdict stored in the report: loud failure, code 3
    p = {"p019": [661.967, 506.787], "p090": [506.747, 509.936]}
    expect_fatal(3, lambda: evaluate(synth(p, exit_override="PASS"), N), "stored exit PASS while the stored numbers give FAIL: not reproduced (exit 3)")
    expect_fatal(3, lambda: evaluate(synth(good, exit_override="FAIL"), N), "stored exit FAIL while the stored numbers give PASS: not reproduced (exit 3)")
    expect_fatal(3, lambda: evaluate(synth(p, a1_override={"p019": "PASS"}), N), "stored a1 PASS for a 661.967 ms period: not reproduced (exit 3)")
    expect_fatal(3, lambda: evaluate(synth(p, cell_override={"p090": "FAIL"}), N), "stored cell verdict FAIL where the stored statuses give PASS: not reproduced (exit 3)")
    expect_fatal(3, lambda: evaluate(synth(p, unchanged=False), N), "hash_check.unchanged false: not the frozen tool's report (exit 3)")
    expect_fatal(3, lambda: evaluate(synth(p), 400.0), "a nominal period inconsistent with the stored limit (1.2 x 400 = 480 ms vs 600 ms): exit 3")
    expect_fatal(3, lambda: evaluate(synth(p, a1_override={"p019": "INCOMPLETE"}), N), "a stored a1 that is not PASS or FAIL cannot be revised (exit 3)")
    # missing parts: loud failure, code 2
    r = synth(p)
    del r["crit"]["a1_period_p99_ms"]
    expect_fatal(2, lambda: evaluate(r, N), "no crit.a1_period_p99_ms: exit 2")
    r = synth(p)
    del r["cells"]["p019"]["reported"]["receive_period"]["tt_jpeg_2"]
    expect_fatal(2, lambda: evaluate(r, N), "a JPEG run missing from receive_period: exit 2")
    r = synth(p)
    del r["exit_condition"]["verdict"]
    expect_fatal(2, lambda: evaluate(r, N), "no exit_condition.verdict: exit 2")
    r = synth(p)
    del r["cells"]["p090"]["criteria"]["c4"]
    expect_fatal(2, lambda: evaluate(r, N), "a criterion missing from a cell: exit 2")
    r = synth(p)
    r["cells"]["p019"]["criteria"]["a1"]["value"] = [1.0, 2.0]
    expect_fatal(3, lambda: evaluate(r, N), "a1.value that differs from the receive_period p99 values: exit 3")
    # a cell that is not gated does not enter the verdict
    e = evaluate(synth(p, extra_cells={"p999": {"gated": False, "criteria": {}, "verdict": "FAIL", "reported": {}}}), N)
    check("p999" not in e["cells"] and e["exit"]["revised"] == "PASS", "a cell outside exit_condition.gated_cells is ignored")
    # a gated cell that is not present: INCOMPLETE at best, a FAIL is never hidden (the frozen tool's rule)
    r = synth({"p019": [500.0, 500.0], "p090": [500.0, 500.0]})
    r["exit_condition"]["gated_cells"] = ["p019", "p090", "p123"]
    r["exit_condition"]["verdict"] = "INCOMPLETE"
    check(evaluate(r, N)["exit"] == {"original": "INCOMPLETE", "stored": "INCOMPLETE", "revised": "INCOMPLETE"}, "a gated cell that is not present: INCOMPLETE in both verdicts")
    # the sources of the nominal period
    tool = '"a1_period_p99_ms": 600.0,        # output period p99, JPEG pass at 2 Hz: 1.2 x the 500.07 ms input period (3b: 120 ms for 100 ms)'
    doc = "| a1 | ... | <= 600 ms | (...) | 1.2 x the 500.07 ms input period, as 3b |"
    check(nominal_from_texts(tool, doc)[0] == 500.07 and nominal_from_texts(tool, None)[0] == 500.07 and nominal_from_texts(None, doc)[0] == 500.07, "the nominal period is read from the tool comment and the criteria doc")
    expect_fatal(3, lambda: nominal_from_texts(tool, doc.replace("500.07", "500.0")), "the two sources disagree: exit 3")
    expect_fatal(2, lambda: nominal_from_texts("nothing here", None), "no source names a nominal period: exit 2")
    check(precedent_factor('"a_period_p99_factor_of_nominal": 1.5, "a_nominal_input_period_ms": 100.0,') == 1.5 and precedent_factor("x") is None and precedent_factor(None) is None, "the CenterPoint precedent's factor is parsed (1.5), absent -> None")
    st = [json.dumps({"cam": "CAM_FRONT", "stamp_ns": 1000000000 + i * 500070000}) for i in range(16)] + [json.dumps({"cam": "CAM_BACK", "stamp_ns": 5})]
    check(abs(mean_input_period_ms(st) - 500.07) < 1e-6 and mean_input_period_ms([]) is None, "mean input period from CAM_FRONT stamps")
    # the report files are never the output; another factor never overwrites the recorded files
    pm, pj = safe_out_paths("/x")
    check(pm.endswith("report_posthoc.md") and pj.endswith("report_posthoc.json") and OUT_MD not in PROTECTED and OUT_JSON not in PROTECTED, "output files are report_posthoc.md / .json, never report.md / report.json")
    pm4, pj4 = safe_out_paths("/x", 1.4)
    check(pm4.endswith("report_posthoc_factor1.4.md") and pj4.endswith("report_posthoc_factor1.4.json") and pm4 != pm and pj4 != pj, "another factor writes report_posthoc_factor<F>.md / .json, not the recorded files")
    # --factor: the factor is a parameter, not a constant that stops the script
    real = {"p019": [661.967, 506.787], "p090": [506.747, 509.936]}
    e14 = evaluate(synth(real), N, 1.4)
    check(abs(e14["rule"]["revised_limit_ms"] - 700.098) < 1e-9 and e14["exit"]["revised"] == "PASS" and e14["exit"]["original"] == "FAIL", "factor 1.4: limit 700.098 ms, 661.967 ms passes, the original verdict is unchanged (FAIL)")
    e13 = evaluate(synth(real), N, 1.3)
    check(abs(e13["rule"]["revised_limit_ms"] - 650.091) < 1e-9 and e13["cells"]["p019"]["a1"]["revised"] == "FAIL" and e13["exit"]["revised"] == "FAIL" and e13["exit"]["original"] == "FAIL", "factor 1.3: limit 650.091 ms, 661.967 ms fails a1', the original verdict is unchanged (FAIL)")
    expect_fatal(2, lambda: evaluate(synth(real), N, 0), "factor 0: exit 2")
    expect_fatal(2, lambda: evaluate(synth(real), N, float("nan")), "factor nan: exit 2")
    # the precedent comparison is a printed note, never an error
    check("equals it" in factor_source_text(1.5, 1.5) and "NOTE: differs from the CenterPoint precedent" in factor_source_text(1.5, 1.4) and "NOTE: differs" in factor_source_text(2.0, 1.5)
          and "not re-checked" in factor_source_text(None, 1.5) and "--factor" in factor_source_text(1.5, 1.4) and "stated no number" in factor_source_text(1.5, 1.5), "the precedent's factor is compared and a difference is a note (no exception)")
    # the rendering carries both verdicts, the post-hoc wording, who chose what, the PASS qualifier and the late-output sentence
    e = evaluate(synth(real), N)
    meta = {"session": "/s", "report_json_sha256": "0" * 64, "nominal_source": "test", "factor_source": "test", "checks": ["c"]}
    md = render_md(e, meta)
    check("Pre-registered exit condition: FAIL" in md and "; 39 of 39 criteria PASS (pre-registered: 38 of 39)." in md and "post-hoc" in md and "661.967" in md and "750.105" in md, "the markdown states both verdicts, the numbers and that the decision is post-hoc")
    check("PASS (post-hoc a1'; within the pre-registered tolerance of the bf16 floor, see docs/phase3/bevdet-criteria.md section 7)" in md and "owner's post-hoc revision" not in md, "the revised PASS carries the frozen tool's qualifier; the revision is 'post-hoc revision a1' (owner's option (c))', not the owner's own number")
    check("The owner chose option (c) only; the factor 1.5 and the limit 750.105 ms were set by applying the CenterPoint rule" in md and "not a number the owner stated or confirmed" in md, "the markdown says the owner chose (c) only and did not state or confirm 1.5 / 750.105 ms")
    check("does not explain the late output (p019 `tt_jpeg_1` 661.967 ms;" in md and "cause undetermined" in md and "not evidence that it is harmless" in md, "the markdown says the revision does not explain the late output and is not evidence that it is harmless")
    con = console(e, meta)
    check("PASS (post-hoc a1'; within the pre-registered tolerance of the bf16 floor" in con and "not a number the owner stated or confirmed" in con and "does not explain the late output" in con and "owner's option (c)" in con, "the console carries the same wording")
    e_ok = evaluate(synth(good), N)
    check("does not explain the late output" not in render_md(e_ok, meta) and late_output_note(e_ok) is None, "no late-output sentence when no run is beyond the original limit")
    check("--factor 1.4" in render_md(e14, meta) and "not the recorded revision" in render_md(e14, meta) and "taken from the CenterPoint precedent" not in render_md(e14, meta), "a factor given with --factor is labelled as an exploration, not as the recorded revision")
    check(revised_words("FAIL") == "FAIL (post-hoc a1')" and revised_words("PASS").startswith("PASS (post-hoc a1'"), "only a PASS gets the qualifier")
    print("selftest: %d checks, %d FAIL" % (n[0], len(fails)))
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 3c BEVDet: criterion a1 (pre-registered) and a1' (post-hoc revision, owner's option (c); default 1.5 x nominal, the CenterPoint rule), side by side. Reads <session>/report.json; writes report_posthoc.md and report_posthoc.json next to it.")
    ap.add_argument("--session", help="session directory (default: the newest p3c_w1* with a report.json under $TTAW_HOME/logs/phase3c)")
    ap.add_argument("--nominal-period-ms", type=float, help="nominal input period; default: read from the frozen tool's CRIT comment and the criteria doc (report.json does not store it)")
    ap.add_argument("--factor", type=float, default=REVISED_FACTOR, help="factor of a1' (limit = factor x nominal period); default %g, the recorded rule (CenterPoint precedent). Another factor writes report_posthoc_factor<F>.md / .json instead" % REVISED_FACTOR)
    ap.add_argument("--no-write", action="store_true", help="print only; write no file")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        session = a.session or default_session()
        res, meta = run(session, a.nominal_period_ms, here, write=not a.no_write, factor=a.factor)
    except Fatal as e:
        sys.stderr.write("phase3c_posthoc_a1: %s\n" % e.msg)
        return e.code
    print(console(res, meta))
    for p in meta.get("written", []):
        print("written: %s" % p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
