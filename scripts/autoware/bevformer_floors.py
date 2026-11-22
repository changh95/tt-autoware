#!/usr/bin/env python3
"""bevformer_floors.py - the TT-BLIND noise floors of the BEVFormer comparison with ref_time_source=front_stamp (Phase 3d, docs/phase3/bevformer-floors.md).

"TT-blind": every input is a TensorRT cell, a reference run or a comparison of the two; no output of the Tenstorrent backend is read, no chip is touched, and nothing here proposes a number. The script only
re-arranges the numbers of compare_bevformer.py (through bevformer_compare.sh) and of the node logs into tables and a machine-readable file, the same way every time.

USAGE
    python3 bevformer_floors.py commands --trt-root DIR --ref-root DIR --compare-dir DIR [--bags 019 090]
        prints one bevformer_compare.sh command per bag (the run list and the pair list are defined in this file: RUNS_TRT, RUNS_REF, PAIRS). Run them (source scripts/env.sh first: real Docker); each writes
        <compare-dir>/<bag>/compare.json, compare.md and csv/.
    python3 bevformer_floors.py report --trt-root DIR --ref-root DIR --compare-dir DIR --out DIR [--bags 019 090]
        reads the compare.json files, the node logs, the recorders (bboxes.jsonl), the serialized messages of the bags (sqlite3) and the reference run files, and writes <out>/floors.json and <out>/floors.md.
        stdlib only (imports compare_bevformer, which imports compare_detections); needs no ROS and no Docker; python3 -I is fine.
    python3 bevformer_floors.py --selftest        the tests of test_bevformer_floors.py (synthetic data)

CONVENTIONS (the tool's own, compare_detections.py)
    A = the BASELINE of a pair, B = the run that is compared against it (B:A on the --pair line). Recall = the share of A's objects that have a partner in B, precision = the share of B's objects that have one in A.
    Matching: greedy by A score, same published label, BEV centre distance <= 0.5 m (primary) / 0.25 / 1.0 / 2.0 m. Both runs are made at the node score threshold 0.1: band ">= 0.1" is every object, band
    ">= 0.2" is the objects whose OWN run's score is at least 0.2 (matching still runs on all objects); "strict >= 0.2" cuts both lists at 0.2 BEFORE matching. Differences are those of matched pairs
    (B minus A for signed quantities). p95 / p99 of the comparison are the tool's nearest-rank rule (compare_detections.pct); medians of timings are statistics.median.
"""
import argparse
import collections
import copy
import itertools
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_detections as cd  # noqa: E402
import compare_bevformer as cb  # noqa: E402

FORMAT = "ttaw-bevformer-floors/1"
BAGS = ("019", "090")
DISTS = ("0.25", "0.5", "1", "2")
BANDS = (("ge0.1", "all"), ("ge0.2", "ge0.2"))          # (name in the output, band of compare_detections)
TOPIC = "/tensorrt_bevformer/output_boxes"
NOMINAL_INPUT_PERIOD_MS = 500.07                         # 2 Hz bags (compare.json a_period_ms 500.09, the stamps of the recorder 500.07)
CRIT_LO = cb.PROFILE["crit_lo"]                          # 0.2, the lower score edge of the criterion band (NOT cd.CRIT_LO, which follows the active profile)
LOADED_AT = 5.0                                          # a cell whose mean 1-minute load average is at least this ran on a shared (loaded) host

# --- the runs of one bag (label -> where). TensorRT cells: <trt-root>/p<bag>_<cell>; reference runs: <ref-root>/<bag>/<variant>
RUNS_TRT = (("F1", "fs_fp32_r1"), ("F2", "fs_fp32_r2"), ("F3", "fs_fp32_r3"), ("F4", "fs_fp32_r4"), ("F5", "fs_fp32_r5"),
            ("H1", "fs_fp16_r1"), ("H2", "fs_fp16_r2"), ("H3", "fs_fp16_r3"),
            ("FR1", "fs_fp32_rt1"), ("FR2", "fs_fp32_rt2"), ("HR1", "fs_fp16_rt1"), ("HR2", "fs_fp16_rt2"),
            ("N1", "now_fp32_r1"), ("N2", "now_fp32_r2"), ("N3", "now_fp32_r3"), ("N4", "now_fp32_r4"),
            ("S1", "stock_fp32_r1"), ("S2", "stock_fp32_r2"))
RUNS_REF = (("R", "lossless"), ("R2", "lossless_r2"), ("RJ95", "jpeg_q95"), ("RJ90", "jpeg_q90"))
NAMES = {"F": "B32 (fp32 engine, front_stamp, rate 0.5)", "H": "B16 (fp16 engine, front_stamp, rate 0.5)", "FR": "B32 real time (rate 1.0)", "HR": "B16 real time (rate 1.0)",
         "N": "patched node, stock timing (now), B32", "S": "stock prebuilt node, B32", "R": "R (fp32 CPU reference, lossless pixels)", "RJ95": "R on JPEG q95 pixels", "RJ90": "R on JPEG q90 pixels"}

# --- the pairs: (id, B, A, kind, section, text). B is compared against A (the baseline).
PAIRS = (
    ("a1_b32_r2", "F2", "F1", "noise", "a1", "B32 repeat 2 vs 1"), ("a1_b32_r3", "F3", "F1", "noise", "a1", "B32 repeat 3 vs 1"),
    ("a1_b32_r4", "F4", "F1", "noise", "a1", "B32 repeat 4 vs 1"), ("a1_b32_r5", "F5", "F1", "noise", "a1", "B32 repeat 5 vs 1"),
    ("a2_b16_r2", "H2", "H1", "noise", "a2", "B16 repeat 2 vs 1"), ("a2_b16_r3", "H3", "H1", "noise", "a2", "B16 repeat 3 vs 1"),
    ("a3_ref_r2", "R2", "R", "noise", "a3", "R repeat 2 vs 1"),
    ("b_ref_vs_b32", "R", "F1", "cross", "b", "R vs B32"),
    ("c_b16_vs_b32", "H1", "F1", "cross", "c", "B16 vs B32"),
    ("d_ref_vs_b16", "R", "H1", "cross", "d", "R vs B16"),
    ("e1_rj95_vs_ref", "RJ95", "R", "other", "e1", "R-jpeg q95 vs R"), ("e1_rj90_vs_ref", "RJ90", "R", "other", "e1", "R-jpeg q90 vs R"),
    ("e2_rj95_vs_b32", "RJ95", "F1", "other", "e2", "R-jpeg q95 vs B32"), ("e2_rj90_vs_b32", "RJ90", "F1", "other", "e2", "R-jpeg q90 vs B32"),
    ("f1_b32_rt1_vs_r", "FR1", "F1", "other", "f1", "B32 real time run 1 vs B32 rate 0.5 run 1"), ("f1_b32_rt2_vs_rt1", "FR2", "FR1", "noise", "f1", "B32 real time run 2 vs run 1"),
    ("f2_b16_rt1_vs_r", "HR1", "H1", "other", "f2", "B16 real time run 1 vs B16 rate 0.5 run 1"), ("f2_b16_rt2_vs_rt1", "HR2", "HR1", "noise", "f2", "B16 real time run 2 vs run 1"),
    ("g1_fs_vs_now1", "F1", "N1", "other", "g1", "front_stamp B32 vs stock timing (now) run 1 (loaded host)"), ("g1_fs_vs_now3", "F1", "N3", "other", "g1", "front_stamp B32 vs stock timing (now) run 3 (idle host)"),
    ("g1_fs_vs_stock1", "F1", "S1", "other", "g1", "front_stamp B32 vs stock prebuilt node run 1"), ("g1_fs_vs_stock2", "F1", "S2", "other", "g1", "front_stamp B32 vs stock prebuilt node run 2"),
    ("g2_now_r2", "N2", "N1", "noise", "g2", "stock timing repeat 2 vs 1 (both loaded)"), ("g2_now_r4", "N4", "N3", "noise", "g2", "stock timing repeat 4 vs 3 (both idle)"),
    ("g2_stock_r2", "S2", "S1", "noise", "g2", "stock prebuilt node repeat 2 vs 1"),
)
SECTIONS = (("a1", "(a) B32 repeats (same engine, same node, same inputs)"), ("a2", "(a) B16 repeats"), ("a3", "(a) R repeat (the same reference run again)"),
            ("b", "(b) R vs B32"), ("c", "(c) B16 vs B32"), ("d", "(d) R vs B16"),
            ("e1", "(e) JPEG on R: R on JPEG pixels vs R on lossless pixels"), ("e2", "(e) R on JPEG pixels vs B32 (lossless pixels)"),
            ("f1", "(f) real time (rate 1.0) B32 against rate 0.5 B32"), ("f2", "(f) real time (rate 1.0) B16 against rate 0.5 B16"),
            ("g1", "(g) stock timing against front_stamp, B32 (the effect of ref_time itself)"), ("g2", "(g) context: repeats with the stock timing (now), B32"))
INDEPENDENT = (("b_ref_vs_b32", "R vs B32"), ("c_b16_vs_b32", "B16 vs B32"), ("d_ref_vs_b16", "R vs B16"))
REPEAT_IDS = ("a1_b32_r2", "a1_b32_r3", "a1_b32_r4", "a1_b32_r5", "a2_b16_r2", "a2_b16_r3", "a3_ref_r2")


# ----------------------------------------------------------------------------------------------------------------- small helpers
def fx(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return str(v)
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    return ("%." + str(nd) + "f") % v


def rp(a, b, nd=4):
    return "%s / %s" % (fx(a, nd), fx(b, nd))


def jload(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def tstats(values, nd=1):
    """p50 (a true median), p95, p99 (nearest rank, the rule of compare_detections.pct), min, max, mean of a timing list."""
    v = sorted(float(x) for x in values if x is not None)
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": round(v[0], nd), "median": round(statistics.median(v), nd), "p95": round(cd.pct(v, .95), nd), "p99": round(cd.pct(v, .99), nd), "max": round(v[-1], nd), "mean": round(statistics.mean(v), nd)}


def tcell(s, keys=("median", "p95", "p99", "max"), nd=1):
    return " / ".join(fx(s.get(k), nd) for k in keys) if s and s.get("n") else "-"


def pick(e, key):
    s = (e or {}).get(key)
    if not s or not s.get("n"):
        return None
    return {k: s.get(k) for k in ("n", "p50", "p95", "p99", "max")}


# ----------------------------------------------------------------------------------------------------------------- the compare command
def cell_dir(trt_root, bag, cell):
    return os.path.join(trt_root, "p%s_%s" % (bag, cell))


def ref_dir(ref_root, bag, variant):
    return os.path.join(ref_root, bag, variant)


def commands(trt_root, ref_root, compare_dir, bags):
    out = []
    for bag in bags:
        runs = ["--run %s=%s" % (lb, cell_dir(trt_root, bag, c)) for lb, c in RUNS_TRT] + ["--run %s=%s" % (lb, ref_dir(ref_root, bag, v)) for lb, v in RUNS_REF]
        pairs = ["--pair %s:%s:%s" % (b, a, k) for _, b, a, k, _, _ in PAIRS]
        out.append("scripts/autoware/bevformer_compare.sh --out %s --name ttaw-p3d-floors-%s %s %s" % (os.path.join(compare_dir, bag), bag, " ".join(runs), " ".join(pairs)))
    return out


# ----------------------------------------------------------------------------------------------------------------- one comparison -> flat record
def pair_record(c):
    """The numbers of one comparison of compare.json (one entry of "comparisons") that the floors tables use."""
    pdk = "%g" % c["primary_dist_m"]
    mm = c["match_by_distance_m"]
    rec = {"name": c["name"], "a": c["a"], "b": c["b"], "kind": c.get("kind"), "primary_dist_m": c["primary_dist_m"],
           "frames": {k: c["frames"].get(k) for k in ("paired", "a_total", "b_total", "a_only", "b_only", "start_skew_ms_b_minus_a")},
           "objects": {"a_total": c["objects"]["a_total"], "b_total": c["objects"]["b_total"]}}
    rec["match"] = {}
    for bname, key in BANDS:
        rec["match"][bname] = {d: {k: mm[d][key].get(k) for k in ("recall", "precision", "n_a", "matched_a", "n_b", "matched_b")} for d in mm}
    st = c.get("strict_both_cut_at_0.2_by_distance_m")
    rec["strict_ge0.2"] = {d: dict(v) for d, v in st.items()} if st else None
    cr = c.get("card_rule_by_distance_m")
    rec["card"] = {"ge0.2": {d: {k: v.get(k) for k in ("n_a", "recalled", "recall", "n_b", "precise", "precision", "score_err_p95", "score_err_max")} for d, v in cr.items()}} if cr else {}
    bf = c.get("bevformer") or {}
    vel = bf.get("velocity_error_mps") or {}
    rec["errors"] = {}
    for bname, key, vkey in (("ge0.1", "errors_matched_pairs_all", "all"), ("ge0.2", "errors_matched_pairs_ge0.2", "ge0.2")):
        e = c.get(key) or {}
        rec["errors"][bname] = {"pairs": (e.get("score") or {}).get("n", 0), "score": pick(e, "score"), "centre": pick(e, "center_bev_m"), "yaw": pick(e, "yaw_rad"),
                                "size_rel": {"dim_x": pick(e, "length_rel"), "dim_y": pick(e, "width_rel"), "dim_z": pick(e, "height_rel")}, "bev_iou": pick(e, "bev_iou"), "velocity": pick(vel, vkey)}
    ca = c.get("class_agreement_at_primary_dist") or {}
    rec["label_agreement"] = {"matched_class_agnostic": ca.get("matched_class_agnostic"), "same_label": ca.get("same_label"), "agreement": ca.get("agreement"), "confusion_a_label_b_label": ca.get("confusion_a_label_b_label") or []}
    rec["per_class"] = c.get("per_class_at_primary_dist") or {}
    rows = []
    for r in bf.get("rows") or []:
        rows.append({"index": r["index"], "keyframe": r.get("keyframe"), "n_a": r["n_a"], "n_b": r["n_b"], "pairs": r.get("pairs"),
                     "recall_ge0.1": cd.rnd(cd.ratio(r.get("pairs"), r["n_a"])) if r.get("pairs") is not None else None,
                     "precision_ge0.1": cd.rnd(cd.ratio(r.get("pairs"), r["n_b"])) if r.get("pairs") is not None else None,
                     "n_a_ge0.2": r["n_a_crit"], "n_b_ge0.2": r["n_b_crit"], "recall_ge0.2@" + pdk: r.get("recall@" + pdk), "precision_ge0.2@" + pdk: r.get("precision@" + pdk),
                     "recall_ge0.2@1": r.get("recall@1"), "precision_ge0.2@1": r.get("precision@1"), "centre_err_max": r.get("centre_err_max"), "dx_median": r.get("dx_median"), "dy_median": r.get("dy_median")})
    rec["per_index"] = rows
    rec["frame0"] = next((r for r in rows if r["index"] == 0), None)
    rec["outputs_1_and_later_ge0.2"] = {k: bf.get("outputs_1_and_later_history", {}).get(k) for k in ("frames", "recall", "precision")} if bf else None
    rec["output_0_ge0.2"] = {k: bf.get("output_0_alone_no_history", {}).get(k) for k in ("frames", "recall", "precision")} if bf else None
    rec["displacement"] = bf.get("common_displacement_b_minus_a_m")
    rec["verdicts"] = bf.get("verdicts")
    rec["complete"] = bf.get("complete")
    return rec


def load_pairs(compare_dir, bag):
    """(records by pair id, problems). A pair that is not in compare.json is a problem, not a crash."""
    doc = jload(os.path.join(compare_dir, bag, "compare.json"))
    if not doc:
        return {}, ["%s: no readable compare.json" % os.path.join(compare_dir, bag)]
    by_name = {c["name"]: c for c in doc["comparisons"]}
    out, prob = {}, []
    for pid, b, a, k, sec, txt in PAIRS:
        c = by_name.get("%s vs %s" % (b, a))
        if c is None:
            prob.append("pair %s (%s vs %s) is not in compare.json" % (pid, b, a))
            continue
        r = pair_record(c)
        r.update({"id": pid, "section": sec, "text": txt, "kind": k, "source": "%s :: comparisons['%s vs %s']" % (os.path.join(compare_dir, bag, "compare.json"), b, a)})
        out[pid] = r
    return out, prob


# ----------------------------------------------------------------------------------------------------------------- recorders, messages, determinism
RAW_KEYS = ("label", "score", "cls_prob", "x", "y", "z", "qx", "qy", "qz", "qw", "l", "w", "h", "vx", "vy", "vz", "wz", "has_twist", "orient_av", "n_cls")


def raw_frames(path):
    """{stamp_ns: [tuple of every recorded field]} in published order, from a recorder directory (bboxes.jsonl) or a reference run-file directory (detections_run.json)."""
    out = {}
    rj = os.path.join(path, "bboxes.jsonl")
    if os.path.isfile(rj):
        for line in open(rj, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            if m.get("kind") != "objects":
                continue
            out.setdefault(m["stamp_ns"], [tuple(o.get(k) for k in RAW_KEYS) for o in m["objects"]])
        return out
    doc = jload(os.path.join(path, cd.RUN_FILE))
    if doc:
        for f in doc["frames"]:
            out.setdefault(f["stamp"], [tuple(json.dumps(o[k]) for k in cd.OBJ_FIELDS) for o in f["objs"]])
    return out


def cdr_blobs(path):
    """The serialized messages of the output topic of a replay_bag directory in storage order (header, object ids and every field), or None when no bag can be read."""
    out = None
    d = os.path.join(path, "replay_bag")
    for db in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if not db.endswith(".db3"):
            continue
        try:
            c = sqlite3.connect("file:%s?mode=ro" % os.path.join(d, db), uri=True)
            out = [bytes(r[0]) for r in c.execute("select m.data from messages m join topics t on m.topic_id = t.id where t.name = ? order by m.timestamp", (TOPIC,))]
            c.close()
        except sqlite3.Error:
            return None
    return out


def bit_equal_pair(fa, fb, ba=None, bb=None):
    """B against A: frames paired by stamp, equal when the same number of objects and every recorded field of every object is equal in published order; and the serialized messages by position."""
    both = sorted(set(fa) & set(fb))
    eq = [s for s in both if fa[s] == fb[s]]
    first = next((i for i, s in enumerate(both) if fa[s] != fb[s]), None)
    res = {"frames_paired": len(both), "a_only": len(set(fa) - set(fb)), "b_only": len(set(fb) - set(fa)), "frames_bit_equal": len(eq), "first_differing_index": first,
           "all_bit_equal": bool(both) and len(eq) == len(both) and fa.keys() == fb.keys(), "cdr_equal": None, "cdr_total": None}
    if ba is not None and bb is not None:
        res["cdr_equal"], res["cdr_total"] = sum(1 for x, y in zip(ba, bb) if x == y), max(len(ba), len(bb))
    return res


def determinism(trt_root, ref_root, bag):
    """Bit equality of every pair of repeats of a group: (timing, engine, rate) of the TensorRT cells, and R against R repeat."""
    groups = collections.defaultdict(list)
    for lb, cell in RUNS_TRT:
        d = cell_dir(trt_root, bag, cell)
        m = re.match(r"^(now|fs|stock)_(fp32|fp16)_(r|rt)(\d+)$", cell)
        if m and os.path.isfile(os.path.join(d, "bboxes.jsonl")):
            groups["%s_%s_%s" % (m.group(1), m.group(2), "rate0.5" if m.group(3) == "r" else "rate1.0")].append((lb, d))
    res = {}
    for g, cells in sorted(groups.items()):
        if len(cells) < 2:
            continue
        raw = {lb: (raw_frames(d), cdr_blobs(d)) for lb, d in cells}
        prs = []
        for (la, _), (lb_, _) in itertools.combinations(cells, 2):
            r = bit_equal_pair(raw[la][0], raw[lb_][0], raw[la][1], raw[lb_][1])
            r.update({"a": la, "b": lb_})
            prs.append(r)
        res[g] = {"cells": [lb for lb, _ in cells], "pairs": prs, "all_pairs_bit_equal": all(p["all_bit_equal"] for p in prs), "all_cdr_equal": all(p["cdr_equal"] == p["cdr_total"] for p in prs if p["cdr_total"])}
    # the real-time cells against the first rate-0.5 cell of the same engine: is the output of the replay rate itself independent? (frames paired by stamp: a lost set shows as a_only)
    for eng in ("fp32", "fp16"):
        base, rts = groups.get("fs_%s_rate0.5" % eng), groups.get("fs_%s_rate1.0" % eng)
        if not base or not rts:
            continue
        b0 = base[0]
        raw0 = (raw_frames(b0[1]), cdr_blobs(b0[1]))
        prs = []
        for lb, d in rts:
            r = bit_equal_pair(raw0[0], raw_frames(d), raw0[1], cdr_blobs(d))
            r.update({"a": b0[0], "b": lb})
            prs.append(r)
        res["fs_%s_rate1.0_vs_rate0.5" % eng] = {"cells": [b0[0]] + [lb for lb, _ in rts], "pairs": prs, "all_pairs_bit_equal": all(p["all_bit_equal"] for p in prs), "all_cdr_equal": all(p["cdr_equal"] == p["cdr_total"] for p in prs if p["cdr_total"])}
    ra, rb = raw_frames(ref_dir(ref_root, bag, "lossless")), raw_frames(ref_dir(ref_root, bag, "lossless_r2"))
    if ra and rb:
        r = bit_equal_pair(ra, rb)
        r.update({"a": "R", "b": "R2"})
        res["ref_lossless_rate_n/a"] = {"cells": ["R", "R2"], "pairs": [r], "all_pairs_bit_equal": r["all_bit_equal"], "all_cdr_equal": None}
    return res


# ----------------------------------------------------------------------------------------------------------------- node logs, timing
LOG_RE = re.compile(r"\[(\d+\.\d+)\] \[tensorrt_bevformer\]: (.*?)\s*$")


def node_frames(log_text):
    """per processed frame: pre_ms, trt_ms, inf_ms, post_ms, det, callback_ms = the time from the start of the callback to the end of the decode. The callback started pre_ms before its 'Pre-processing' line
    and ends at the 'Detections' line (the same reconstruction as bevformer_smoke_report.frames_from_log, docs/phase3/bevformer-baseline.md section 6)."""
    out, cur = [], {}
    for line in log_text.splitlines():
        m = LOG_RE.search(line)
        if not m:
            continue
        t, msg = float(m.group(1)), m.group(2)
        mm = re.match(r"Pre-processing : (\d+) ms", msg)
        if mm:
            cur = {"pre_ms": float(mm.group(1)), "t_pre": t}
            continue
        mm = re.match(r"TRT Engine : ([0-9.]+) ms", msg)
        if mm and cur:
            cur["trt_ms"] = float(mm.group(1))
            continue
        mm = re.match(r"Inference : (\d+) ms", msg)
        if mm and cur:
            cur["inf_ms"] = float(mm.group(1))
            continue
        mm = re.match(r"Post-processing : (\d+) ms", msg)
        if mm and cur:
            cur["post_ms"] = float(mm.group(1))
            continue
        mm = re.match(r"Detections: (\d+)", msg)
        if mm and cur:
            cur["det"] = int(mm.group(1))
            cur["callback_ms"] = (t - cur["t_pre"]) * 1e3 + cur["pre_ms"]
            out.append(cur)
            cur = {}
    return out


def recv_periods_ms(path):
    """Time between the receive times of consecutive outputs (ms), in arrival order, from the recorder."""
    ts = []
    for line in open(os.path.join(path, "bboxes.jsonl"), encoding="utf-8"):
        line = line.strip()
        if line:
            m = json.loads(line)
            if m.get("kind") == "objects" and m.get("t_recv_wall") is not None:
                ts.append(float(m["t_recv_wall"]))
    return [(b - a) * 1e3 for a, b in zip(ts, ts[1:])]


def loadavg_mean(path):
    v = []
    try:
        for line in open(os.path.join(path, "loadavg.txt"), encoding="utf-8"):
            p = line.split()
            if len(p) >= 2:
                v.append(float(p[1]))
    except (OSError, ValueError):
        pass
    return round(statistics.mean(v), 1) if v else None


def engine_md5(path):
    try:
        txt = open(os.path.join(path, "provenance.txt"), errors="replace", encoding="utf-8").read()
    except OSError:
        return None
    m = re.search(r"engine \((fp\d\d)\):.*?md5 ([0-9a-f]{32})", txt)
    return m.group(2) if m else None


def cell_facts(trt_root, bag, label, cell):
    d = cell_dir(trt_root, bag, cell)
    if not os.path.isfile(os.path.join(d, "bboxes.jsonl")):
        return None
    m = re.match(r"^(now|fs|stock)_(fp32|fp16)_(r|rt)(\d+)$", cell)
    timing, engine, rate = m.group(1), m.group(2), ("0.5" if m.group(3) == "r" else "1.0")
    try:
        log = open(os.path.join(d, "node.log"), errors="replace", encoding="utf-8").read()
    except OSError:
        log = ""
    fr = node_frames(log)
    nobj = []
    stamps = []
    for line in open(os.path.join(d, "bboxes.jsonl"), encoding="utf-8"):
        line = line.strip()
        if line:
            mm = json.loads(line)
            if mm.get("kind") == "objects":
                nobj.append(mm["n"])
                stamps.append(mm["stamp_ns"])
    meta = jload(os.path.join(d, "run_meta.json")) or {}
    load = loadavg_mean(d)
    cb_all = [f["callback_ms"] for f in fr if "callback_ms" in f]
    wall_period = NOMINAL_INPUT_PERIOD_MS / float(rate)
    return {"label": label, "cell": cell, "dir": d, "timing": timing, "engine": engine, "rate": rate, "outputs": len(nobj), "objects": sum(nobj), "objects_per_frame": nobj,
            "ref_time_source": (meta.get("node_params") or {}).get("ref_time_source", "default (now)"), "load_mean": load, "regime": "loaded" if (load or 0.0) >= LOADED_AT else "idle", "engine_md5": engine_md5(d), "node_params": meta.get("node_params"),
            "frames_processed": len(fr), "callback_first_ms": round(fr[0]["callback_ms"], 1) if fr and "callback_ms" in fr[0] else None,
            "callback_later_ms": [round(f["callback_ms"], 1) for f in fr[1:] if "callback_ms" in f], "pre_first_ms": fr[0].get("pre_ms") if fr else None,
            "pre_later_ms": [f["pre_ms"] for f in fr[1:] if "pre_ms" in f], "trt_first_ms": fr[0].get("trt_ms") if fr else None, "trt_later_ms": [f["trt_ms"] for f in fr[1:] if "trt_ms" in f],
            "period_ms": [round(p, 2) for p in recv_periods_ms(d)], "wall_period_nominal_ms": round(wall_period, 1),
            "callbacks_over_500ms": sum(1 for v in cb_all if v > 500.0), "callbacks_over_wall_period": sum(1 for v in cb_all if v > wall_period), "stamps": stamps}


def timing_groups(cells):
    """Pool the repeats of one (timing, engine, rate, regime): first callback per repeat, later callbacks pooled (frames 2 to 15 of every repeat), engine time, output period."""
    g = collections.defaultdict(list)
    for c in cells.values():
        g[(c["timing"], c["engine"], c["rate"], c["regime"])].append(c)
    out = {}
    for (timing, engine, rate, regime), cs in sorted(g.items()):
        cs.sort(key=lambda c: c["label"])
        out["%s_%s_rate%s_%s" % (timing, engine, rate, regime)] = {
            "timing": timing, "engine": engine, "rate": rate, "regime": regime, "cells": [c["label"] for c in cs], "outputs": [c["outputs"] for c in cs], "load_mean": [c["load_mean"] for c in cs],
            "callback_first_ms": [c["callback_first_ms"] for c in cs], "callback_later": tstats([v for c in cs for v in c["callback_later_ms"]]),
            "pre_later": tstats([v for c in cs for v in c["pre_later_ms"]]), "trt_first_ms": [c["trt_first_ms"] for c in cs], "trt_later": tstats([v for c in cs for v in c["trt_later_ms"]], 2),
            "period": tstats([v for c in cs for v in c["period_ms"]]), "callbacks_over_500ms": sum(c["callbacks_over_500ms"] for c in cs), "callbacks_over_wall_period": sum(c["callbacks_over_wall_period"] for c in cs),
            "wall_period_nominal_ms": cs[0]["wall_period_nominal_ms"]}
    return out


# ----------------------------------------------------------------------------------------------------------------- the card rule at threshold 0 (every object), in process
def load_runs(trt_root, ref_root, bag):
    """RunData of every TensorRT cell (recorder bboxes.jsonl) and reference run (run file) of a bag that exists. Call inside `with cb.installed(): cd.use_profile(cb.PROFILE_NAME)` (score = classification probability)."""
    runs = {}
    for lb, cell in RUNS_TRT:
        d = cell_dir(trt_root, bag, cell)
        if os.path.isfile(os.path.join(d, cd.RECORDER_FILE)):
            runs[lb] = cd.read_recorder_jsonl(lb, d)
    for lb, v in RUNS_REF:
        d = ref_dir(ref_root, bag, v)
        if os.path.isfile(os.path.join(d, cd.RUN_FILE)):
            runs[lb] = cd.read_run_file(lb, d)
    return runs


def card_rule_pair(ra, rb, thresholds=(0.0, 0.2), dists=(0.25, 0.5, 1.0, 2.0)):
    """The model card's two-sided rule of compare_detections.card_into, at several score thresholds: every A object with a score >= thr takes the nearest unused same-label object of ALL of B within d
    (recall), every B object with a score >= thr takes one of ALL of A (precision); two independent greedy matchings, summed over the paired frames. Threshold 0.0 = every object (the band >= 0.1 of
    runs made at the node score threshold 0.1); the tool computes this only at 0.2, which this function reproduces (checked against compare.json by card_check)."""
    fa, fb = {f.stamp: f for f in ra.frames}, {f.stamp: f for f in rb.frames}
    out = {}
    for thr in thresholds:
        for d in dists:
            na = ma = nb = mb = 0
            for s in sorted(set(fa) & set(fb)):
                A, B = fa[s].objs, fb[s].objs
                Ap, Bp = [a for a in A if a.score >= thr], [b for b in B if b.score >= thr]
                ma += len(cd.greedy_match(Ap, B, cd.dist_cost, lambda c, d=d: c <= d))
                mb += len(cd.greedy_match(Bp, A, cd.dist_cost, lambda c, d=d: c <= d))
                na += len(Ap)
                nb += len(Bp)
            out.setdefault("%g" % thr, {})["%g" % d] = {"n_a": na, "recalled": ma, "recall": cd.rnd(cd.ratio(ma, na)), "n_b": nb, "precise": mb, "precision": cd.rnd(cd.ratio(mb, nb))}
    return out


def card_check(tool_card, mine):
    """The tool's card block (threshold 0.2, from compare.json) against the in-process one at 0.2: the list of distances at which any of the six numbers differs."""
    bad = []
    for d, t in (tool_card or {}).items():
        m = (mine.get("0.2") or {}).get(d)
        if m is None or any(t.get(k) != m.get(k) for k in ("n_a", "recalled", "recall", "n_b", "precise", "precision")):
            bad.append(d)
    return bad


# ----------------------------------------------------------------------------------------------------------------- the stock timing: one translation per frame
def align_translation(A, B, vote_min=0.3, cell=0.25, window=25.0, dist=0.5):
    """B against A after removing ONE translation (dx, dy) per frame. The shift is the mode of the displacements B_j - A_i of same-label objects with a score >= vote_min (histogram cells of 0.25 m, window
    +-25 m), refined by the median of the displacements within `dist` of the mode; A's objects are then moved by it and matched (same label, `dist`, all objects). Returns None when nothing votes."""
    votes = collections.Counter()
    for a in A:
        if a.score < vote_min:
            continue
        for b in B:
            if b.score < vote_min or b.label != a.label:
                continue
            dx, dy = b.x - a.x, b.y - a.y
            if abs(dx) < window and abs(dy) < window:
                votes[(round(dx / cell), round(dy / cell))] += 1
    if not votes:
        return None
    (kx, ky), nv = votes.most_common(1)[0]
    sel = [(b.x - a.x, b.y - a.y) for a in A if a.score >= vote_min for b in B if b.score >= vote_min and b.label == a.label and math.hypot(b.x - a.x - kx * cell, b.y - a.y - ky * cell) <= dist]
    mdx, mdy = statistics.median(v[0] for v in sel), statistics.median(v[1] for v in sel)
    A2 = []
    for o in A:
        n = copy.copy(o)
        n.x, n.y = o.x + mdx, o.y + mdy
        A2.append(n)
    pr = cd.greedy_match(A2, B, cd.dist_cost, lambda c: c <= dist)
    ma, mb = {i for i, _, _ in pr}, {j for _, j, _ in pr}
    lo = CRIT_LO
    return {"dx": mdx, "dy": mdy, "votes": nv, "n_a": len(A), "n_b": len(B), "matched": len(pr), "n_a_ge0.2": sum(1 for a in A if a.score >= lo), "n_b_ge0.2": sum(1 for b in B if b.score >= lo),
            "matched_a_ge0.2": sum(1 for i in ma if A[i].score >= lo), "matched_b_ge0.2": sum(1 for j in mb if B[j].score >= lo), "centre_errs": [c for _, _, c in pr]}


def shift_report(ra, rb):
    """B against A over the paired frames, one translation removed per frame."""
    fa, fb = {f.stamp: f for f in ra.frames}, {f.stamp: f for f in rb.frames}
    rows, errs = [], []
    tot = collections.Counter()
    for s in sorted(set(fa) & set(fb)):
        r = align_translation(fa[s].objs, fb[s].objs)
        if r is None:
            continue
        errs += r.pop("centre_errs")
        for k in ("n_a", "n_b", "matched", "n_a_ge0.2", "n_b_ge0.2", "matched_a_ge0.2", "matched_b_ge0.2"):
            tot[k] += r[k]
        rows.append({"stamp": s, "dx": cd.rnd(r["dx"], 3), "dy": cd.rnd(r["dy"], 3), "shift_m": cd.rnd(math.hypot(r["dx"], r["dy"]), 3), "votes": r["votes"]})
    sh = [r["shift_m"] for r in rows]
    return {"frames": len(rows), "shift_m": tstats(sh, 3), "dx_median": cd.rnd(statistics.median(r["dx"] for r in rows), 3) if rows else None,
            "dy_median": cd.rnd(statistics.median(r["dy"] for r in rows), 3) if rows else None,
            "recall": cd.rnd(cd.ratio(tot["matched"], tot["n_a"]), 4), "precision": cd.rnd(cd.ratio(tot["matched"], tot["n_b"]), 4),
            "recall_ge0.2": cd.rnd(cd.ratio(tot["matched_a_ge0.2"], tot["n_a_ge0.2"]), 4), "precision_ge0.2": cd.rnd(cd.ratio(tot["matched_b_ge0.2"], tot["n_b_ge0.2"]), 4),
            "centre_err_after_shift": tstats(errs, 3), "per_frame": rows}


SHIFT_PAIRS = (("g1_fs_vs_now1", "F1", "N1", "g1_fs_vs_now1"), ("g1_fs_vs_now3", "F1", "N3", "g1_fs_vs_now3"), ("g1_fs_vs_stock1", "F1", "S1", "g1_fs_vs_stock1"), ("g1_fs_vs_stock2", "F1", "S2", "g1_fs_vs_stock2"),
               ("control_now_r2", "N2", "N1", "g2_now_r2"), ("control_now_r4", "N4", "N3", "g2_now_r4"), ("control_b16_vs_b32", "H1", "F1", "c_b16_vs_b32"))


def shifts(runs):
    """One translation per frame removed, for SHIFT_PAIRS whose two runs exist (RunData by label from load_runs)."""
    out = {}
    for sid, b, a, pid in SHIFT_PAIRS:
        if a in runs and b in runs:
            r = shift_report(runs[a], runs[b])
            r.update({"b": b, "a": a, "pair_id": pid})
            out[sid] = r
    return out


# ----------------------------------------------------------------------------------------------------------------- build
def ref_facts(ref_root, bag):
    out = {}
    for lb, v in RUNS_REF:
        d = ref_dir(ref_root, bag, v)
        info = jload(os.path.join(d, "ref_run_info.json"))
        if info is None:
            continue
        out[lb] = {"dir": d, "transport": info.get("transport"), "decode_threshold": info.get("decode_threshold"), "frames_run": info.get("frames_run"), "ref_times_file": info.get("ref_times_file"),
                   "torch": info.get("torch"), "threads": info.get("threads"), "weights_sha256": info.get("weights_sha256"), "total_wall_s": info.get("total_wall_s"), "total_cpu_s": info.get("total_cpu_s"),
                   "image_tag": info.get("image_tag"), "ref_time_source": info.get("ref_time_source")}
    return out


def quantities(rec):
    """The scalar quantities of one pair that the floor inventory compares. card_* = the model card's two-sided rule (the criterion rule of the design page, c1); band_* = the tool's band counts (one matching);
    strict_* = both lists cut at 0.2 before matching; per-index and frame 0 values are band counts of the criterion band >= 0.2 at 0.5 m."""
    def g(*path):
        v = rec
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
            if v is None:
                return None
        return v
    q = {}
    for band in ("ge0.1", "ge0.2"):
        for d, dn in (("0.25", "0.25"), ("0.5", "0.5"), ("1", "1.0"), ("2", "2.0")):
            q["card_recall_%s@%s" % (band, dn)] = g("card", band, d, "recall")
            q["card_precision_%s@%s" % (band, dn)] = g("card", band, d, "precision")
        q["band_recall_%s@0.5" % band] = g("match", band, "0.5", "recall")
        q["band_precision_%s@0.5" % band] = g("match", band, "0.5", "precision")
        q["score_diff_p95_%s" % band] = g("errors", band, "score", "p95")
        q["score_diff_max_%s" % band] = g("errors", band, "score", "max")
        q["centre_diff_p95_m_%s" % band] = g("errors", band, "centre", "p95")
        q["centre_diff_max_m_%s" % band] = g("errors", band, "centre", "max")
        q["yaw_diff_p95_rad_%s" % band] = g("errors", band, "yaw", "p95")
        q["velocity_diff_p95_mps_%s" % band] = g("errors", band, "velocity", "p95")
        sz = [g("errors", band, "size_rel", k, "p95") for k in ("dim_x", "dim_y", "dim_z")]
        q["size_rel_diff_p95_max_of_xyz_%s" % band] = max((v for v in sz if v is not None), default=None)
    q["strict_recall_ge0.2@0.5"] = g("strict_ge0.2", "0.5", "recall")
    q["strict_precision_ge0.2@0.5"] = g("strict_ge0.2", "0.5", "precision")
    q["label_agreement"] = g("label_agreement", "agreement")
    q["frame0_recall_ge0.1@0.5"] = g("frame0", "recall_ge0.1")
    q["frame0_precision_ge0.1@0.5"] = g("frame0", "precision_ge0.1")
    q["frame0_recall_ge0.2@0.5"] = g("output_0_ge0.2", "recall")
    q["frame0_precision_ge0.2@0.5"] = g("output_0_ge0.2", "precision")
    q["outputs_1_and_later_recall_ge0.2@0.5"] = g("outputs_1_and_later_ge0.2", "recall")
    q["outputs_1_and_later_precision_ge0.2@0.5"] = g("outputs_1_and_later_ge0.2", "precision")
    q["common_displacement_abs_max_dx_m"] = g("displacement", "dx_abs_max_over_frames")
    q["common_displacement_abs_max_dy_m"] = g("displacement", "dy_abs_max_over_frames")
    pi = [r.get("recall_ge0.2@0.5") for r in rec.get("per_index") or [] if r.get("recall_ge0.2@0.5") is not None]
    q["per_index_min_recall_ge0.2@0.5"] = min(pi) if pi else None
    pp = [r.get("precision_ge0.2@0.5") for r in rec.get("per_index") or [] if r.get("precision_ge0.2@0.5") is not None]
    q["per_index_min_precision_ge0.2@0.5"] = min(pp) if pp else None
    return q


def perfect_value(name):
    """The value of a quantity when two runs agree exactly: 1 for rates and agreements, 0 for differences."""
    return 1.0 if name.startswith(("card_", "band_", "strict_", "label_", "frame0_", "outputs_1", "per_index")) else 0.0


def implications(bags_out):
    """For every scalar quantity and bag: the values of the repeat pairs, and of each independent pair. Nothing is chosen here: the output says whether the repeat pairs give exactly the perfect value (zero
    spread: useless as a margin base) and what the independent pairs give."""
    inv = {}
    for bag, b in bags_out.items():
        pairs = b["pairs"]
        qs = {pid: quantities(r) for pid, r in pairs.items()}
        for n in sorted({k for q in qs.values() for k in q}):
            pv = perfect_value(n)
            rep32 = [qs[p].get(n) for p in ("a1_b32_r2", "a1_b32_r3", "a1_b32_r4", "a1_b32_r5") if p in qs and qs[p].get(n) is not None]
            rep16 = [qs[p].get(n) for p in ("a2_b16_r2", "a2_b16_r3") if p in qs and qs[p].get(n) is not None]
            repref = [qs[p].get(n) for p in ("a3_ref_r2",) if p in qs and qs[p].get(n) is not None]
            d = inv.setdefault(n, {"perfect_value": pv, "bags": {}})
            d["bags"][bag] = {"repeat_b32": rep32, "repeat_b16": rep16, "repeat_ref": repref, "repeat_b32_is_perfect": bool(rep32) and all(v == pv for v in rep32),
                              "independent": {lab: qs[pid].get(n) for pid, lab in INDEPENDENT if pid in qs}, "jpeg_on_ref_q95": qs.get("e1_rj95_vs_ref", {}).get(n), "jpeg_on_ref_q90": qs.get("e1_rj90_vs_ref", {}).get(n)}
    return inv


def pooled_timing(bags_out):
    """front_stamp cells of all bags and both rates pooled per (engine, host regime): the table the callback time of another node is compared with. Rate and bag are pooled because the idle-host groups of the two rates
    agree (see the per-bag tables); the per-bag groups stay in timing_groups."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for bag, b in bags_out.items():
        for c in b["cells"].values():
            if c["timing"] != "fs":
                continue
            a = acc[(c["engine"], c["regime"])]
            a["cells"].append("%s/%s" % (bag, c["label"]))
            a["cb_later"] += c["callback_later_ms"]
            a["cb_first"].append(c["callback_first_ms"])
            a["trt_later"] += c["trt_later_ms"]
            a["trt_first"].append(c["trt_first_ms"])
            a["pre_later"] += c["pre_later_ms"]
            a["over500"].append(c["callbacks_over_500ms"])
    out = {}
    for (engine, regime), a in sorted(acc.items()):
        out["fs_%s_%s" % (engine, regime)] = {"engine": engine, "regime": regime, "cells": a["cells"], "callback_later": tstats(a["cb_later"]), "callback_first": tstats(a["cb_first"]), "pre_later": tstats(a["pre_later"]),
                                              "trt_later": tstats(a["trt_later"], 2), "trt_first": tstats(a["trt_first"], 1), "callbacks_over_500ms": sum(a["over500"])}
    return out


def run_labels():
    """label -> {"cell": directory name, "meaning": words} for every run of a bag (the labels of the tables, the compare.json and this file)."""
    out = {}
    for lb, cell in RUNS_TRT:
        m = re.match(r"^([A-Z]+)\d+$", lb)
        out[lb] = {"cell": "p<bag>_" + cell, "meaning": NAMES[m.group(1)]}
    for lb, v in RUNS_REF:
        out[lb] = {"cell": "<bag>/" + v, "meaning": NAMES[lb] if lb in NAMES else NAMES["R"] + (", repeat" if lb == "R2" else "")}
    return out


SOURCES = {"detection tables (band counts, strict, differences, labels, frame 0, per output index, displacement)": "<compare-dir>/<bag>/compare.json (compare_bevformer.py through bevformer_compare.sh, bag files of the cells and run files of R)",
           "card rule, band >= 0.2": "the same compare.json, card_rule_by_distance_m", "card rule, band >= 0.1": "bevformer_floors.card_rule_pair on <cell>/bboxes.jsonl and <ref>/detections_run.json (checked equal to the tool at 0.2)",
           "bit equality of repeats": "<cell>/bboxes.jsonl (every recorded field, published order) and <cell>/replay_bag/*.db3 (serialized messages)",
           "callback time, engine-only time (TRT Engine line), pre-processing": "<cell>/node.log (Pre-processing, TRT Engine, Inference, Post-processing, Detections lines)",
           "output period, output count": "<cell>/bboxes.jsonl (t_recv_wall, one line per output)", "host load": "<cell>/loadavg.txt (mean of the 1-minute column over the run)",
           "engine md5": "<cell>/provenance.txt", "stock timing translation": "<cell>/bboxes.jsonl of the compared cells"}


def sha256_file(path):
    import hashlib
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def build(trt_root, ref_root, compare_dir, bags=BAGS, with_shift=True):
    out = {"format": FORMAT, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tool": "bevformer_floors.py", "ref_time_source": "front_stamp",
           "tt_output_used": False, "chip_touched": False,
           "inputs": {"trt_root": trt_root, "ref_root": ref_root, "compare_dir": compare_dir, "compare_json_sha256": {bag: sha256_file(os.path.join(compare_dir, bag, "compare.json")) for bag in bags}},
           "sources": SOURCES, "run_labels": run_labels(), "conventions": {"A": "baseline of a pair (B32 or B16 cell)", "B": "the run compared against A (the TT run will be B)",
           "bands": "ge0.1 = every object (node score threshold 0.1); ge0.2 = objects whose own run's score is >= 0.2",
           "match": "band_* (key 'match'): one greedy matching over all objects, the objects of the band counted (compare_detections band counters); card_* (key 'card'): the model card's two-sided rule at the band threshold "
                    "(the criterion rule of the design page); strict_ge0.2: both lists cut at 0.2 before matching",
           "card_ge0.2_source": "compare.json card_rule_by_distance_m (the tool)", "card_ge0.1_source": "bevformer_floors.card_rule_pair at threshold 0 (same code as the tool's card rule, checked against the tool at 0.2)",
           "percentiles": "p95, p99 of comparisons: nearest rank (compare_detections.pct); timing median: statistics.median", "loaded_host_load_at_least": LOADED_AT}, "bags": {}, "problems": []}
    for bag in bags:
        cells = {}
        for lb, cell in RUNS_TRT:
            f = cell_facts(trt_root, bag, lb, cell)
            if f is None:
                out["problems"].append("bag %s: TensorRT cell %s (%s) not found" % (bag, lb, cell))
            else:
                cells[lb] = f
        pairs, prob = load_pairs(compare_dir, bag)
        out["problems"] += ["bag %s: %s" % (bag, p) for p in prob]
        with cb.installed():
            cd.use_profile(cb.PROFILE_NAME)
            runs = load_runs(trt_root, ref_root, bag)
            checked, bad = 0, {}
            for pid, r in pairs.items():
                ra, rb = runs.get(r["a"]), runs.get(r["b"])
                if ra is None or rb is None:
                    out["problems"].append("bag %s: pair %s: a run is missing for the in-process card rule" % (bag, pid))
                    continue
                mine = card_rule_pair(ra, rb)
                r["card"]["ge0.1"] = mine["0"]
                if not r["card"].get("ge0.2"):
                    r["card"]["ge0.2"] = mine["0.2"]
                else:
                    checked += 1
                    bd = card_check(r["card"]["ge0.2"], mine)
                    if bd:
                        bad[pid] = bd
            sh = shifts(runs) if with_shift else {}
        out["problems"] += ["bag %s: pair %s: the in-process card rule at 0.2 differs from compare.json at radius %s" % (bag, pid, ", ".join(bd)) for pid, bd in bad.items()]
        b = {"cells": {lb: {k: v for k, v in c.items() if k not in ("stamps",)} for lb, c in cells.items()}, "ref_runs": ref_facts(ref_root, bag), "pairs": pairs,
             "card_check": {"pairs_checked": checked, "pairs_with_a_difference": sorted(bad)}, "determinism": determinism(trt_root, ref_root, bag), "timing_groups": timing_groups(cells), "shift": sh}
        md5 = collections.defaultdict(set)
        for c in cells.values():
            md5[c["engine"]].add(c["engine_md5"])
        b["engine_md5"] = {k: sorted(x for x in v if x) for k, v in md5.items()}
        b["engine_md5_consistent"] = all(len(v) == 1 and None not in v for v in md5.values())
        out["bags"][bag] = b
    out["implications"] = implications(out["bags"])
    out["pooled_timing"] = pooled_timing(out["bags"])
    return out


# ----------------------------------------------------------------------------------------------------------------- markdown
def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def collapsed(recs, cellfn):
    """Rows of a table, one per pair (in PAIRS order); consecutive pairs of one section whose cells are identical become one row labelled with all the pair texts."""
    rows = []
    for r in recs:
        c = cellfn(r)
        if rows and rows[-1][0] == r["section"] and rows[-1][2] == c:
            rows[-1][1].append(r["text"])
        else:
            rows.append([r["section"], [r["text"]], c])
    return [["(%s) %s%s" % (sec[0], "; ".join(t), " (identical rows)" if len(t) > 1 else "")] + c for sec, t, c in rows]


def ordered(b):
    return [b["pairs"][pid] for pid, *_ in PAIRS if pid in b["pairs"]]


def unrelated(r):
    """Two lists that are not the same scene to within the radius (the card recall of band >= 0.1 at 0.5 m below one half, e.g. the stock timing against front_stamp): their matched-pair differences,
    label agreement and displacement come from a few chance matches and are not reported as floors."""
    m = ((r.get("card") or {}).get("ge0.1") or {}).get("0.5") or {}
    return m.get("recall") is not None and m["recall"] < 0.5


def chance_cells(r, n):
    return ["unrelated lists (card recall %s at 0.5 m): see the shift table" % fx((((r.get("card") or {}).get("ge0.1") or {}).get("0.5") or {}).get("recall"), 3)] + ["-"] * (n - 1)


def render_card(b, band):
    def cells(r):
        m = (r.get("card") or {}).get(band)
        if not m:
            return ["-"] * 6
        return ["%s / %s" % (m["0.5"]["n_a"], m["0.5"]["n_b"]), r["frames"]["paired"]] + [rp(m[d]["recall"], m[d]["precision"]) for d in DISTS]
    return md_table(["pair (B vs A)", "objects A / B", "frames paired", "0.25 m recall / precision", "0.5 m (primary)", "1.0 m", "2.0 m"], collapsed(ordered(b), cells))


def render_band_strict(b):
    def cells(r):
        m1, m2, st = r["match"]["ge0.1"], r["match"]["ge0.2"], r.get("strict_ge0.2") or {}
        return [rp(m1["0.5"]["recall"], m1["0.5"]["precision"]), rp(m2["0.5"]["recall"], m2["0.5"]["precision"]), rp(m2["1"]["recall"], m2["1"]["precision"]),
                rp((st.get("0.5") or {}).get("recall"), (st.get("0.5") or {}).get("precision")), rp((st.get("1") or {}).get("recall"), (st.get("1") or {}).get("precision"))]
    return md_table(["pair (B vs A)", "band >= 0.1, 0.5 m", "band >= 0.2, 0.5 m", "band >= 0.2, 1.0 m", "strict >= 0.2, 0.5 m", "strict >= 0.2, 1.0 m"], collapsed(ordered(b), cells))


def render_errors(b, band):
    def cells(r):
        if unrelated(r):
            return chance_cells(r, 6)
        e = r["errors"][band]
        s, c, y, v = e.get("score") or {}, e.get("centre") or {}, e.get("yaw") or {}, e.get("velocity") or {}
        sz = e.get("size_rel") or {}
        return [e.get("pairs"), "%s / %s" % (fx(s.get("p95")), fx(s.get("max"))), "%s / %s" % (fx(c.get("p95")), fx(c.get("max"))), fx(y.get("p95")),
                " / ".join(fx((sz.get(k) or {}).get("p95")) for k in ("dim_x", "dim_y", "dim_z")), fx(v.get("p95"))]
    return md_table(["pair (B vs A)", "matched pairs", "score diff p95 / max", "centre diff p95 / max (m)", "yaw diff p95 (rad)", "size relative diff p95 (dim x / y / z)", "velocity diff p95 (m/s)"], collapsed(ordered(b), cells))


def render_labels(b):
    def cells(r):
        if unrelated(r):
            return chance_cells(r, 6)
        la, pc = r["label_agreement"], r["per_class"]

        def cls(n, band):
            v = (pc.get(n) or {}).get(band)
            return "%s / %s (n %s / %s)" % (fx(v.get("recall")), fx(v.get("precision")), v.get("n_a", "-"), v.get("n_b", "-")) if v else "-"
        conf = "; ".join("%s x%s" % (k, n) for k, n in la["confusion_a_label_b_label"][:4]) or "none"
        return ["%s of %s = %s" % (la["same_label"], la["matched_class_agnostic"], fx(la["agreement"])), cls("TRUCK", "all"), cls("TRUCK", "ge0.2"), cls("UNKNOWN", "all"), cls("UNKNOWN", "ge0.2"), conf]
    return md_table(["pair (B vs A)", "label agreement (class-agnostic matching, 0.5 m)", "TRUCK >= 0.1 recall / precision", "TRUCK >= 0.2", "UNKNOWN >= 0.1", "UNKNOWN >= 0.2", "label confusions (A -> B)"],
                    collapsed(ordered(b), cells))


def render_frame0(b):
    def cells(r):
        if unrelated(r):
            return chance_cells(r, 8)
        f0 = r.get("frame0") or {}
        d = r.get("displacement") or {}
        o1 = r.get("outputs_1_and_later_ge0.2") or {}
        return ["%s / %s" % (f0.get("n_a", "-"), f0.get("n_b", "-")), rp(f0.get("recall_ge0.1"), f0.get("precision_ge0.1")), rp(f0.get("recall_ge0.2@0.5"), f0.get("precision_ge0.2@0.5")),
                rp(f0.get("recall_ge0.2@1"), f0.get("precision_ge0.2@1")), fx(f0.get("centre_err_max")), rp(o1.get("recall"), o1.get("precision")),
                "%s / %s" % (fx(d.get("dx_abs_max_over_frames")), fx(d.get("dy_abs_max_over_frames"))), "%s / %s" % (fx(d.get("dx_median_of_frame_medians"), 5), fx(d.get("dy_median_of_frame_medians"), 5))]
    return md_table(["pair (B vs A)", "frame 0 objects A / B", "frame 0, band >= 0.1 (0.5 m)", "frame 0, band >= 0.2 (0.5 m)", "frame 0, band >= 0.2 (1.0 m)", "frame 0 centre diff max (m)",
                     "outputs 1 and later, band >= 0.2 (0.5 m)", "common displacement: largest per-frame abs dx / abs dy (m)", "median over frames of the per-frame dx / dy (m)"], collapsed(ordered(b), cells))


KEY_PAIRS = ("b_ref_vs_b32", "c_b16_vs_b32", "d_ref_vs_b16", "e1_rj95_vs_ref")


def key_records(b):
    return [b["pairs"][p] for p in KEY_PAIRS if p in b["pairs"] and b["pairs"][p].get("per_index")]


def render_per_index(b, band="ge0.2"):
    """one table: rows = output index, columns = the key pairs, cell = recall / precision at 0.5 m of one band (one matching); band >= 0.1 is the pairs of the frame over its objects"""
    recs = key_records(b)
    if not recs:
        return []
    rk, pk = ("recall_ge0.2@0.5", "precision_ge0.2@0.5") if band == "ge0.2" else ("recall_ge0.1", "precision_ge0.1")
    idxs = sorted({row["index"] for r in recs for row in r["per_index"]})
    by = [{row["index"]: row for row in r["per_index"]} for r in recs]
    rows = [[i] + [rp(x[i].get(rk), x[i].get(pk), 3) if i in x else "-" for x in by] for i in idxs]
    return md_table(["output index"] + [r["text"] for r in recs], rows)


def render_displacement(b):
    """per output index: the median (dx, dy) of the matched pairs of B against A, in millimetres, for the key pairs"""
    recs = key_records(b)
    if not recs:
        return []
    idxs = sorted({row["index"] for r in recs for row in r["per_index"]})
    by = [{row["index"]: row for row in r["per_index"]} for r in recs]

    def mm(v):
        return "-" if v is None else "%.1f" % (v * 1000.0)
    rows = [[i] + ["%s / %s" % (mm(x[i].get("dx_median")), mm(x[i].get("dy_median"))) if i in x else "-" for x in by] for i in idxs]
    return md_table(["output index"] + [r["text"] + " (dx / dy, mm)" for r in recs], rows)


def render_cells(b):
    rows = []
    for lb, c in b["cells"].items():
        rows.append([lb, c["cell"], c["engine"], c["rate"], c["ref_time_source"], c["outputs"], c["objects"], "%s (%s)" % (c["load_mean"], c["regime"]), fx(c["callback_first_ms"], 0)])
    for lb, r in b["ref_runs"].items():
        rows.append([lb, "ref_front/%s" % os.path.basename(r["dir"]), "fp32 CPU reference", "-", r.get("ref_time_source"), r.get("frames_run"), "-", "-", "-"])
    return md_table(["label", "cell or run", "engine", "rate", "ref_time source", "outputs (frames)", "objects", "host load (regime)", "first callback (ms)"], rows)


def render_determinism(b):
    rows = []
    for g, d in sorted(b["determinism"].items()):
        n = len(d["pairs"])
        eq = sum(1 for p in d["pairs"] if p["all_bit_equal"])
        fr = sum(p["frames_bit_equal"] for p in d["pairs"])
        fp = sum(p["frames_paired"] for p in d["pairs"])
        ce = sum(p["cdr_equal"] or 0 for p in d["pairs"])
        ct = sum(p["cdr_total"] or 0 for p in d["pairs"])
        rows.append([g, ", ".join(d["cells"]), "%d of %d" % (eq, n), "%d of %d" % (fr, fp), ("%d of %d" % (ce, ct)) if ct else "n/a (run file)"])
    return md_table(["group", "cells", "pairs with every frame bit-equal", "frames bit-equal", "serialized messages byte-equal"], rows)


def render_rt(b):
    rows = []
    for k, g in sorted(b["timing_groups"].items()):
        if g["timing"] != "fs":
            continue
        rows.append([g["engine"], g["rate"], g["regime"], ", ".join(g["cells"]), ", ".join(str(o) for o in g["outputs"]), ", ".join(str(x) for x in g["load_mean"]), g["period"].get("n", 0),
                     tcell(g["period"], ("median", "p95", "p99", "max")), ", ".join(fx(v, 0) for v in g["callback_first_ms"]), "%s; %s" % (g["callback_later"].get("n", 0), tcell(g["callback_later"])),
                     g["callbacks_over_500ms"], g["wall_period_nominal_ms"]])
    return md_table(["engine", "rate", "host", "cells", "outputs per cell", "host load", "period n", "output period median / p95 / p99 / max (ms)", "first callback per cell (ms)",
                     "later callbacks (n; median / p95 / p99 / max, ms)", "callbacks over 500 ms", "nominal wall period of an output (ms)"], rows)


def render_callbacks(b, timings=("fs", "now", "stock")):
    rows = []
    for k, g in sorted(b["timing_groups"].items()):
        if g["timing"] not in timings:
            continue
        nm = {"fs": "front_stamp", "now": "stock timing (now), patched node", "stock": "stock prebuilt node"}[g["timing"]]
        rows.append([nm, g["engine"], g["rate"], g["regime"], ", ".join(g["cells"]), ", ".join(fx(v, 0) for v in g["callback_first_ms"]), g["callback_later"].get("n", 0), tcell(g["callback_later"]),
                     fx(g["pre_later"].get("median"), 1), ", ".join(fx(v, 1) for v in g["trt_first_ms"]), tcell(g["trt_later"], ("median", "p95", "p99", "max")), ", ".join(str(x) for x in g["load_mean"])])
    return md_table(["timing source", "engine", "rate", "host", "cells", "first callback per cell (ms)", "later callbacks n", "later callbacks median / p95 / p99 / max (ms)", "pre-processing median (ms)",
                     "engine call 'TRT Engine' first per cell (ms)", "later engine calls median / p95 / p99 / max (ms)", "host load per cell"], rows)


def render_shift(b):
    rows = []
    for sid, s in b["shift"].items():
        rr = b["pairs"].get(s.get("pair_id"), {})
        m = ((rr.get("match") or {}).get("ge0.1") or {}).get("0.5") or {}
        rows.append([sid, "%s vs %s" % (s["b"], s["a"]), s["frames"], tcell(s["shift_m"], ("min", "median", "p95", "max"), 2) if s["shift_m"].get("n") else "-", "%s / %s" % (fx(s["dx_median"], 3), fx(s["dy_median"], 3)),
                     rp(m.get("recall"), m.get("precision")), rp(s["recall"], s["precision"]), rp(s["recall_ge0.2"], s["precision_ge0.2"]),
                     " / ".join(fx(s["centre_err_after_shift"].get(k), 3) for k in ("median", "p95", "max")) if s["centre_err_after_shift"].get("n") else "-"])
    return md_table(["id", "pair (B vs A, A moved onto B)", "frames", "shift per frame min / median / p95 / max (m)", "median dx / dy (m)", "recall / precision before the shift (band >= 0.1, 0.5 m, one matching)",
                     "after the shift (>= 0.1)", "after the shift (>= 0.2)", "centre diff after the shift median / p95 / max (m)"], rows)


def render_pooled(pt):
    rows = []
    for k, g in sorted(pt.items()):
        rows.append([g["engine"], g["regime"], len(g["cells"]), g["callback_later"].get("n", 0), tcell(g["callback_later"]), "%s; %s" % (g["callback_first"].get("n", 0), tcell(g["callback_first"], ("min", "median", "max"), 0)),
                     fx(g["pre_later"].get("median"), 1), tcell(g["trt_later"], ("median", "p95", "p99", "max"), 1), tcell(g["trt_first"], ("min", "median", "max"), 1), g["callbacks_over_500ms"]])
    return md_table(["engine", "host", "cells", "later callbacks n", "later callbacks median / p95 / p99 / max (ms)", "first callbacks (n; min / median / max, ms)", "pre-processing median (ms)",
                     "later engine calls median / p95 / p99 / max (ms)", "first engine call min / median / max (ms)", "callbacks over 500 ms"], rows)


IMPL_ROWS = ("card_recall_ge0.2@0.5", "card_precision_ge0.2@0.5", "card_recall_ge0.2@0.25", "card_precision_ge0.2@0.25", "card_recall_ge0.2@1.0", "card_precision_ge0.2@1.0", "card_recall_ge0.1@0.5",
             "card_precision_ge0.1@0.5", "strict_recall_ge0.2@0.5", "strict_precision_ge0.2@0.5", "score_diff_p95_ge0.2", "score_diff_max_ge0.2", "centre_diff_p95_m_ge0.2", "centre_diff_max_m_ge0.2",
             "yaw_diff_p95_rad_ge0.2", "size_rel_diff_p95_max_of_xyz_ge0.2", "velocity_diff_p95_mps_ge0.2", "score_diff_p95_ge0.1", "centre_diff_p95_m_ge0.1", "label_agreement",
             "frame0_recall_ge0.2@0.5", "frame0_precision_ge0.2@0.5", "per_index_min_recall_ge0.2@0.5", "per_index_min_precision_ge0.2@0.5", "common_displacement_abs_max_dx_m", "common_displacement_abs_max_dy_m")


def render_implications(inv):
    rows = []
    for n in IMPL_ROWS:
        d = inv.get(n)
        if not d:
            continue
        for bag, v in sorted(d["bags"].items()):
            ind = v["independent"]
            rows.append([n, bag, ", ".join(fx(x, 5) for x in v["repeat_b32"]) or "-", "yes" if v["repeat_b32_is_perfect"] else "no", fx(ind.get("R vs B32"), 5), fx(ind.get("B16 vs B32"), 5), fx(ind.get("R vs B16"), 5),
                         fx(v["jpeg_on_ref_q95"], 5)])
    return md_table(["quantity", "bag", "B32 repeats (4 pairs)", "repeat value is the perfect value", "R vs B32", "B16 vs B32", "R vs B16", "R-jpeg q95 vs R"], rows)


def render_md(rep):
    L = ["# BEVFormer TT-blind floors, ref_time_source=front_stamp: generated tables", "",
         "Generated by `bevformer_floors.py report` (%s). No Tenstorrent output is read. A = baseline of a pair, B = compared; recall = share of A found in B, precision = share of B found in A; matching greedy by A score, "
         "same published label, BEV centre distance. Band >= 0.1 = every object (node threshold 0.1); band >= 0.2 = objects whose own run's score is >= 0.2. The rate tables use the model card's two-sided rule "
         "(the criterion rule of the design page); the band counts (one matching) and the strict variant (both lists cut at 0.2 before matching) are in their own table. Rows whose numbers are identical are merged." % rep["generated_utc"], ""]
    if rep["problems"]:
        L += ["## Problems (inputs that were not found or checks that failed)", ""] + ["* %s" % p for p in rep["problems"]] + [""]
    for bag, b in rep["bags"].items():
        L += ["## Bag %s" % bag, "", "Engine md5 per engine (identical in every cell of an engine: %s): %s. In-process card rule equals compare.json at 0.2 for %d of %d pairs." % (
            b["engine_md5_consistent"], json.dumps(b["engine_md5"]), b["card_check"]["pairs_checked"] - len(b["card_check"]["pairs_with_a_difference"]), b["card_check"]["pairs_checked"]), "",
            "### Runs used", ""] + render_cells(b) + ["", "### Determinism of repeats", ""] + render_determinism(b) + ["", "### Recall / precision, card rule, band >= 0.1 (every object)", ""] + render_card(b, "ge0.1") + [
            "", "### Recall / precision, card rule, band >= 0.2", ""] + render_card(b, "ge0.2") + ["", "### Band counts (one matching) and the strict variant", ""] + render_band_strict(b) + [
            "", "### Differences of matched pairs at 0.5 m, band >= 0.1", ""] + render_errors(b, "ge0.1") + ["", "### Differences of matched pairs at 0.5 m, band >= 0.2", ""] + render_errors(b, "ge0.2") + [
            "", "### Labels", ""] + render_labels(b) + ["", "### Frame 0 alone, outputs 1 and later, common displacement (B minus A)", ""] + render_frame0(b) + [
            "", "### Per-output-index agreement (band >= 0.2, 0.5 m, one matching, recall / precision)", ""] + render_per_index(b, "ge0.2") + [
            "", "### Per-output-index agreement (band >= 0.1, 0.5 m, recall / precision)", ""] + render_per_index(b, "ge0.1") + [
            "", "### Common displacement per output index (median dx / dy of the matched pairs, B minus A, band >= 0.1, 0.5 m)", ""] + render_displacement(b) + ["", "### Real-time cells against the rate 0.5 cells (front_stamp)", ""] + render_rt(b) + [
            "", "### Callback time and engine-only time of the TensorRT node", ""] + render_callbacks(b) + [""]
        if b["shift"]:
            L += ["### Stock timing against front_stamp: one translation per frame removed", ""] + render_shift(b) + [""]
    L += ["## Callback time of the TensorRT node, front_stamp cells pooled over both bags and both rates (the table another node's callback time is compared with)", ""] + render_pooled(rep["pooled_timing"]) + [""]
    L += ["## Floor inventory (values only; nothing is chosen)", "", "Repeat value 'perfect' = every pair of B32 repeats gives exactly the perfect value (rate 1, a difference 0); a perfect repeat floor has no spread and cannot be a margin base.", ""] + render_implications(rep["implications"]) + [""]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------------------------- main
def default_roots():
    h = os.environ.get("TTAW_HOME") or os.path.expanduser("~/ttaw-phase0")
    base = os.path.join(h, "logs", "phase3d")
    return os.path.join(base, "trt_front"), os.path.join(base, "ref_front"), os.path.join(base, "floors_front", "compare"), os.path.join(base, "floors_front")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in argv:
        import test_bevformer_floors as t
        return t.main()
    trt, ref, cmpd, out = default_roots()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("commands", "report"))
    ap.add_argument("--trt-root", default=trt)
    ap.add_argument("--ref-root", default=ref)
    ap.add_argument("--compare-dir", default=cmpd)
    ap.add_argument("--out", default=out)
    ap.add_argument("--bags", nargs="+", default=list(BAGS))
    ap.add_argument("--no-shift", action="store_true", help="skip the per-frame translation analysis (stock timing)")
    a = ap.parse_args(argv)
    if a.cmd == "commands":
        for c in commands(a.trt_root, a.ref_root, a.compare_dir, a.bags):
            print(c)
        return 0
    rep = build(a.trt_root, a.ref_root, a.compare_dir, tuple(a.bags), with_shift=not a.no_shift)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "floors.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1, sort_keys=False)
        fh.write("\n")
    with open(os.path.join(a.out, "floors.md"), "w", encoding="utf-8") as fh:
        fh.write(render_md(rep))
    print("wrote %s and %s (%d problems)" % (os.path.join(a.out, "floors.json"), os.path.join(a.out, "floors.md"), len(rep["problems"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
