#!/usr/bin/env python3
"""replay_bevformer_front_analysis.py - the analysis of the cells of replay_bevformer_front.sh (Phase 3d wave 2, task trt-front). stdlib only; run with python3 -I.

Reads ROOT/p<seq>_<cell>/ (cells: now_fp32_r<k>, fs_fp32_r<k>, fs_fp16_r<k>, fs_fp32_rt<k>, fs_fp16_rt<k>) and the stock cells of trt_prep (STOCK/p<seq>_fp32_t0.1_r<k>) and writes OUT/:
  cells.md / cells.tsv  one row per cell: outputs, guard verdict, retries, objects, callback time (first, later p50 / p95 / p99 / max), TensorRT time, host load, effective parameters, engine md5
  groups.md        per (bag, engine, timing source, rate) group: the repeats pooled: callback and TensorRT time of the first frame and of the later frames
  determinism.md   every pair of repeats of a group: bit-equal frames (bit-equal fields, published order), first differing frame, size of the difference, greedy match (0.5 m, same label)
  cross.md         the regression of the patched node (default timing) against the stock cells and the stock noise, the effect of the timing source, of the precision and of the rate
  loglines.md      the node log lines of the stock cells against the patched node with the default timing (templates and counts)
  rate_row.md      the rate-1.0 cells: outputs, output period p50 / p95 / p99 / max against 1.5 x the nominal input period
  analysis.json    all numbers of the tables
Bit equality is the guard's: every numeric field of every object (label, class probability, x, y, z, quaternion, l, w, h, vx, vy, vz, wz) equal as Python floats (the recorder stores the
float32 fields of the message at full precision) and the same published order. The object ids (UUIDs) of the message are not recorded and not compared.
"""
import argparse
import glob
import itertools
import json
import math
import os
import re
import statistics
import sys


def load_modules(guard):
    d = os.path.dirname(os.path.abspath(guard))
    sys.path.insert(0, d)
    import bevformer_trt_guard as BG   # noqa: E402
    import bevformer_smoke_report as SR  # noqa: E402
    return BG, SR


def jl(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def stats(v, nd=1):
    v = [float(x) for x in v if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": round(min(v), nd), "p50": round(pct(v, .5), nd), "p95": round(pct(v, .95), nd), "p99": round(pct(v, .99), nd), "max": round(max(v), nd), "mean": round(statistics.mean(v), nd)}


def fmt(s, keys=("p50", "p95", "p99", "max")):
    if not s or not s.get("n"):
        return "-"
    return " / ".join(str(s[k]) for k in keys)


def cell_parts(cell):
    """now_fp32_r1 -> (timing, precision, rate_key, repeat)"""
    m = re.match(r"^(now|fs|stock)_(fp32|fp16)_(r|rt)(\d+)$", cell)
    if not m:
        return None
    return m.group(1), m.group(2), "0.5" if m.group(3) == "r" else "1.0", int(m.group(4))


def read_provenance(d):
    out = {"engine_md5": None, "node_sha256": None, "prefix": None}
    try:
        txt = open(os.path.join(d, "provenance.txt"), errors="replace").read()
    except OSError:
        return out
    m = re.search(r"engine \((fp\d\d)\):.*?md5 ([0-9a-f]{32})", txt)
    out["engine_md5"] = m.group(2) if m else None
    m = re.search(r"node package prefix: (\S+)", txt)
    out["prefix"] = m.group(1) if m else None
    m = re.search(r"\n  [0-9a-f]{32}  ([0-9a-f]{64})  \S*autoware_tensorrt_bevformer_node", txt)
    out["node_sha256"] = m.group(1) if m else None
    return out


def loadavg(d):
    v = []
    try:
        for line in open(os.path.join(d, "loadavg.txt")):
            p = line.split()
            if len(p) >= 2:
                v.append(float(p[1]))
    except (OSError, ValueError):
        pass
    return round(statistics.mean(v), 1) if v else None


def key_lines(d):
    try:
        return " ; ".join(l.strip() for l in open(os.path.join(d, "params_effective_key_lines.txt")) if l.strip())
    except OSError:
        return ""


def frame_identity(BG, ra, rb):
    """per paired frame (stamp order): (stamp, identical in published order, n_a, n_b, max abs field difference or None when the counts differ)"""
    G = BG.G
    fa = {m["stamp_ns"]: m for m in ra["msgs"]}
    fb = {m["stamp_ns"]: m for m in rb["msgs"]}
    rows = []
    for sn in sorted(set(fa) & set(fb)):
        A, B = fa[sn]["objects"], fb[sn]["objects"]
        same = G.identical(A, B)
        md = None
        if len(A) == len(B):
            md = max((abs(float(a[k]) - float(b[k])) for a, b in zip(A, B) for k in G.FIELDS), default=0.0)
        rows.append((sn, same, len(A), len(B), md))
    return rows


_RAW = {}


def raw_messages(d):
    """the serialized (CDR) messages of the output topic of a run directory in storage order (sqlite3 of the rosbag2; header, object ids and every field included)"""
    if d in _RAW:
        return _RAW[d]
    import sqlite3
    out = None
    for db in glob.glob(os.path.join(d, "replay_bag", "*.db3")):
        try:
            c = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
            out = [bytes(r[0]) for r in c.execute("select m.data from messages m join topics t on m.topic_id = t.id where t.name = ? order by m.timestamp", ("/tensorrt_bevformer/output_boxes",))]
            c.close()
        except sqlite3.Error:
            out = None
    _RAW[d] = out
    return out


def raw_equal(ra, rb):
    """(equal messages, total) by position; (None, None) when a bag cannot be read; messages of different count are compared by position up to the shorter list"""
    A, B = raw_messages(ra["dir"]), raw_messages(rb["dir"])
    if A is None or B is None:
        return None, None
    return sum(1 for x, y in zip(A, B) if x == y), max(len(A), len(B))


def pair_report(BG, ra, rb):
    """B against A: bit equality and the differences"""
    G = BG.G
    res = G.compare_runs(ra, rb, 0.5, 0.0, 0.0, True)
    fi = frame_identity(BG, ra, rb)
    n = len(fi)
    ident = sum(1 for r in fi if r[1])
    first = next((i for i, r in enumerate(fi) if not r[1]), None)
    b = res["bands"]["all"]
    pe = res["pair_errors"]
    sh = BG.shift_stats(ra, rb, 0.5, 0.0, 0.0, True)
    out = {"frames_paired": n, "frames_bit_equal": ident, "all_bit_equal": ident == n and n > 0 and not res["a_only"] and not res["b_only"], "a_only": res["a_only"], "b_only": res["b_only"],
           "first_differing_frame": first, "frames_equal_counts": res["frames_counts_equal"],
           "frame_counts_a": [r[2] for r in fi], "frame_counts_b": [r[3] for r in fi],
           "objects_only_in_a": res["objects_only_in_a"], "objects_only_in_b": res["objects_only_in_b"],
           "recall": b["recall"], "precision": b["precision"],
           "centre_xy_m": pe.get("centre_xy_m"), "score_err": pe.get("score"),
           "common_shift_median_m": sh["median_shift_m_over_frames"], "centre_after_shift_removed_m": sh["centre_err_after_removing_frame_median_shift_m"]}
    for band in ("ge0.2", "ge0.5"):
        bb = res["bands"].get(band)
        if bb:
            out["recall_" + band] = bb["recall"]
            out["precision_" + band] = bb["precision"]
    return out


def align_report(BG, ra, rb, vote_min=0.3, cell=0.25, window=25.0, dist=0.5):
    """B against A after removing ONE translation (dx, dy) per frame. The shift is the mode of the displacements B_j - A_i of same-label boxes with a score >= vote_min (histogram cells of 0.25 m,
    window +-25 m), refined by the median of the displacements within 0.5 m of the mode; A's boxes are then moved by it and matched greedily (same label, 0.5 m, all boxes)."""
    import collections
    G = BG.G
    fa = {m["stamp_ns"]: m for m in ra["msgs"]}
    fb = {m["stamp_ns"]: m for m in rb["msgs"]}
    rows, tot_a, tot_b, tot_m, errs = [], 0, 0, 0, []
    for sn in sorted(set(fa) & set(fb)):
        A, B = fa[sn]["objects"], fb[sn]["objects"]
        votes = collections.Counter()
        for a in A:
            if a["score"] < vote_min:
                continue
            for b in B:
                if b["score"] < vote_min or b["label"] != a["label"]:
                    continue
                dx, dy = b["x"] - a["x"], b["y"] - a["y"]
                if abs(dx) < window and abs(dy) < window:
                    votes[(round(dx / cell), round(dy / cell))] += 1
        if not votes:
            continue
        (kx, ky), nv = votes.most_common(1)[0]
        sel = [(b["x"] - a["x"], b["y"] - a["y"]) for a in A if a["score"] >= vote_min for b in B if b["score"] >= vote_min and b["label"] == a["label"]
               and math.hypot(b["x"] - a["x"] - kx * cell, b["y"] - a["y"] - ky * cell) <= dist]
        mdx, mdy = statistics.median(v[0] for v in sel), statistics.median(v[1] for v in sel)
        A2 = [dict(o, x=o["x"] + mdx, y=o["y"] + mdy) for o in A]
        pr = G.match_frame(A2, B, dist, True)
        errs += [math.hypot(A2[i]["x"] - B[j]["x"], A2[i]["y"] - B[j]["y"]) for i, j in pr]
        tot_a += len(A2); tot_b += len(B); tot_m += len(pr)
        rows.append({"stamp_ns": sn, "dx": round(mdx, 3), "dy": round(mdy, 3), "shift_m": round(math.hypot(mdx, mdy), 3), "votes": nv, "recall": round(len(pr) / len(A2), 4) if A2 else None})
    sh = [r["shift_m"] for r in rows]
    return {"frames": len(rows), "shift_m": stats(sh, 3), "dx_median": round(statistics.median(r["dx"] for r in rows), 3) if rows else None, "dy_median": round(statistics.median(r["dy"] for r in rows), 3) if rows else None,
            "recall": round(tot_m / tot_a, 4) if tot_a else None, "precision": round(tot_m / tot_b, 4) if tot_b else None, "centre_err_after_shift": stats(errs, 3), "per_frame": rows}


def pair_row(label, r):
    c = r.get("centre_xy_m") or {}
    s = r.get("score_err") or {}
    return "| %s | %d | %d of %d%s | %s | %s / %s | %s / %s | %s / %s / %s | %s / %s |" % (
        label, r["frames_paired"], r["frames_bit_equal"], r["frames_paired"], " (all)" if r["all_bit_equal"] else "",
        ("frame %d" % r["first_differing_frame"]) if r["first_differing_frame"] is not None else "-",
        r["objects_only_in_a"], r["objects_only_in_b"],
        ("%.4f" % r["recall"]) if r["recall"] is not None else "-", ("%.4f" % r["precision"]) if r["precision"] is not None else "-",
        c.get("p50", "-"), c.get("p95", "-"), c.get("max", "-"), s.get("p50", "-"), s.get("max", "-"))


PAIR_HEAD = ["| pair (B against A) | frames paired | bit-equal frames | first differing | objects with no bit-equal twin: in A / in B | recall / precision (0.5 m, same label) | centre error p50 / p95 / max (m) | score error p50 / max |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--seqs", default="019 090")
    ap.add_argument("--stock", required=True)
    ap.add_argument("--guard", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    BG, SR = load_modules(a.guard)
    os.makedirs(a.out, exist_ok=True)
    seqs = a.seqs.split()
    runs, cells = {}, {}      # runs: (seq, cell) -> loaded run; cells: rows
    tsv = ["bag\tcell\ttiming\tprecision\trate\tattempts\tretries\taccepted\toutputs\texpected\tobjects_total\tcallback_first_ms\tcallback_later_p50\tcallback_later_p95\tcallback_later_p99\tcallback_later_max\t"
           "trt_first_ms\ttrt_later_p50\ttrt_later_p95\ttrt_later_p99\ttrt_later_max\tpre_later_p50\tcallbacks_over_wall_period\tload_mean\tnode_errors\teffective_params\tengine_md5\tnode_prefix\tnode_sha256"]
    frames = {}
    for seq in seqs:
        for d in sorted(glob.glob(os.path.join(a.root, "p%s_*" % seq))):
            if not os.path.isdir(d):
                continue
            cell = os.path.basename(d)[len("p%s_" % seq):]
            cp = cell_parts(cell)
            if not cp or not os.path.isfile(os.path.join(d, "bboxes.jsonl")):
                continue
            run = BG.load_run(d)
            runs[(seq, cell)] = run
            fr = SR.frames_from_log(run["log"])
            frames[(seq, cell)] = fr
            s = jl(os.path.join(d, "summary.json")) or {}
            m = jl(os.path.join(d, "run_meta.json")) or {}
            later_cb = [f["callback_ms"] for f in fr[1:] if "callback_ms" in f]
            later_trt = [f["trt_ms"] for f in fr[1:] if "trt_ms" in f]
            later_pre = [f["pre_ms"] for f in fr[1:] if "pre_ms" in f]
            sc, st_t, st_p = stats(later_cb), stats(later_trt, 2), stats(later_pre)
            pv = read_provenance(d)
            row = {"seq": seq, "cell": cell, "timing": cp[0], "precision": cp[1], "rate": cp[2], "repeat": cp[3], "outputs": s.get("messages"), "expected": s.get("expected"),
                   "attempts": m.get("scored_attempts"), "retries": m.get("retries"), "accepted": m.get("accepted_attempt"), "objects": s.get("objects_total"), "per_frame": s.get("objects_per_frame"),
                   "cb_first": (fr[0].get("callback_ms") if fr else None), "cb_later": sc, "trt_first": (fr[0].get("trt_ms") if fr else None), "trt_later": st_t, "pre_later": st_p,
                   "over_wall": s.get("callbacks_over_wall_period"), "load": loadavg(d), "errors": s.get("node_log_errors"), "params": key_lines(d), "period": s.get("period_recv_ms"),
                   "engine_md5": pv["engine_md5"], "prefix": pv["prefix"], "node_sha256": pv["node_sha256"], "frames_processed": len(fr)}
            cells[(seq, cell)] = row
            tsv.append("\t".join(str(x) for x in (seq, cell, cp[0], cp[1], cp[2], row["attempts"], row["retries"], row["accepted"], row["outputs"], row["expected"], row["objects"],
                                                   row["cb_first"], sc.get("p50"), sc.get("p95"), sc.get("p99"), sc.get("max"), row["trt_first"], st_t.get("p50"), st_t.get("p95"), st_t.get("p99"),
                                                   st_t.get("max"), st_p.get("p50"), row["over_wall"], row["load"], row["errors"], row["params"], row["engine_md5"], row["prefix"], row["node_sha256"])))
    open(os.path.join(a.out, "cells.tsv"), "w").write("\n".join(tsv) + "\n")
    ml = ["# cells (one row per run; times in ms from the node log: callback = start of the callback to the end of the decode; TRT = the `TRT Engine` line, enqueue and synchronisation only)", "",
          "| bag | cell | outputs / expected | guard (attempts, accepted) | objects | first callback | later callbacks p50 / p95 / p99 / max | first TRT | later TRT p50 / p95 / p99 / max | callbacks over the wall period | load |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (seq, cell), row in sorted(cells.items()):
        ml.append("| %s | %s | %s / %s | %s, %s | %s | %s | %s | %s | %s | %s | %s |" % (seq, cell, row["outputs"], row["expected"], row["attempts"], row["accepted"], row["objects"],
                                                                                    round(row["cb_first"]) if row["cb_first"] else "-", fmt(row["cb_later"]), round(row["trt_first"], 1) if row["trt_first"] else "-",
                                                                                    fmt(row["trt_later"]), row["over_wall"], row["load"]))
    open(os.path.join(a.out, "cells.md"), "w").write("\n".join(ml) + "\n")

    # ------------------------------------------------------------------ groups: repeats pooled
    gl = ["# groups: the repeats of one (bag, timing source, engine, rate) pooled", "",
          "callback = the time from the start of the node callback to the end of its decode (node log time stamps), ms. First = the first frame of each run (no history, first TensorRT call). Later = frames 2 to 15 of every repeat pooled.",
          "Columns p50 / p95 / p99 / max.", "",
          "| bag | group | repeats | outputs per repeat | first callback per repeat (ms) | later callbacks (n; p50 / p95 / p99 / max) | first TensorRT call per repeat (ms) | later TensorRT calls (p50 / p95 / p99 / max) | host load (mean 1-min) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    # the host is shared: the cells ran at a load average of 16 to 18 (other jobs of the lead) or of 1 to 3 (idle host); pooling across the two would mix two conditions, so a group is split by regime
    def regime(r):
        return "loaded host (load >= 5)" if (r["load"] or 0) >= 5 else "idle host (load < 5)"
    groups = {}
    for (seq, cell), row in sorted(cells.items()):
        groups.setdefault((seq, row["timing"], row["precision"], row["rate"], regime(row)), []).append(row)
    gj = {}
    gl[5:7] = ["| bag | group | host | repeats | outputs per repeat | first callback per repeat (ms) | later callbacks (n; p50 / p95 / p99 / max) | pre-processing of later frames (p50) | first TensorRT call per repeat (ms) | later TensorRT calls (p50 / p95 / p99 / max) | host load (mean 1-min) |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (seq, timing, prec, rate, reg), rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["repeat"])
        cb_l = [f["callback_ms"] for r in rows for f in frames[(seq, r["cell"])][1:] if "callback_ms" in f]
        trt_l = [f["trt_ms"] for r in rows for f in frames[(seq, r["cell"])][1:] if "trt_ms" in f]
        pre_l = [f["pre_ms"] for r in rows for f in frames[(seq, r["cell"])][1:] if "pre_ms" in f]
        cbs, ts, pres = stats(cb_l), stats(trt_l, 2), stats(pre_l)
        name = "%s %s rate %s" % ({"now": "patched node, stock timing (now)", "fs": "front_stamp", "stock": "STOCK prebuilt node (run again)"}[timing], prec, rate)
        gj["%s|%s|%s|%s|%s" % (seq, timing, prec, rate, reg)] = {"repeats": [r["cell"] for r in rows], "outputs": [r["outputs"] for r in rows], "cb_first": [r["cb_first"] for r in rows], "cb_later": cbs, "pre_later": pres,
                                                                 "trt_first": [r["trt_first"] for r in rows], "trt_later": ts, "load": [r["load"] for r in rows]}
        gl.append("| %s | %s | %s | %d | %s | %s | %d; %s | %s | %s | %s | %s |" % (seq, name, reg, len(rows), ", ".join(str(r["outputs"]) for r in rows), ", ".join(str(round(r["cb_first"])) if r["cb_first"] else "-" for r in rows),
                                                                               cbs.get("n", 0), fmt(cbs), pres.get("p50", "-"), ", ".join(str(round(r["trt_first"], 1)) if r["trt_first"] else "-" for r in rows), fmt(ts), ", ".join(str(r["load"]) for r in rows)))
    open(os.path.join(a.out, "groups.md"), "w").write("\n".join(gl) + "\n")

    # ------------------------------------------------------------------ determinism: every pair inside a group (rate 0.5 and 1.0)
    dl = ["# determinism: pairs of repeats of the same group", "",
          "Bit equal = every numeric field of every object equal as Python floats (float32 message fields at full precision), same published order (`bevdet_trt_guard.compare_runs`, `frames_identical_ordered`).", ""]
    dj = {}
    dgroups = {}
    for (seq, cell), row in sorted(cells.items()):
        dgroups.setdefault((seq, row["timing"], row["precision"], row["rate"]), []).append(row)
    for (seq, timing, prec, rate), rows in sorted(dgroups.items()):
        rows.sort(key=lambda r: r["repeat"])
        if len(rows) < 2:
            continue
        dl += ["### bag %s, %s, %s, rate %s" % (seq, {"now": "patched node, stock timing (now)", "fs": "front_stamp", "stock": "STOCK prebuilt node (run again)"}[timing], prec, rate), ""] + PAIR_HEAD
        for ra_row, rb_row in itertools.combinations(rows, 2):
            r = pair_report(BG, runs[(seq, ra_row["cell"])], runs[(seq, rb_row["cell"])])
            lab = "%s against %s" % (rb_row["cell"], ra_row["cell"])
            r["raw_messages_equal"], r["raw_messages_total"] = raw_equal(runs[(seq, ra_row["cell"])], runs[(seq, rb_row["cell"])])
            dj["%s|%s|%s|%s|%s" % (seq, timing, prec, rate, lab)] = r
            dl.append(pair_row(lab, r))
            dl.append("|   serialized messages (the whole CDR blob: header, object ids, every field) equal by position: %s of %s | | | | | | | |" % (r["raw_messages_equal"], r["raw_messages_total"]))
            if not r["all_bit_equal"]:
                dl.append("|   per-frame object counts A / B: %s / %s; frames with the same object count: %s of %s | | | | | | | |" % (r["frame_counts_a"], r["frame_counts_b"], r["frames_equal_counts"], r["frames_paired"]))
                dl.append("|   common shift of a frame (median B-A displacement, m): %s; centre error after removing it: %s | | | | | | | |" % (r["common_shift_median_m"], r["centre_after_shift_removed_m"]))
        dl.append("")
    open(os.path.join(a.out, "determinism.md"), "w").write("\n".join(dl) + "\n")

    # ------------------------------------------------------------------ cross comparisons
    def stock_run(seq, k):
        d = os.path.join(a.stock, "p%s_fp32_t0.1_r%d" % (seq, k))
        return BG.load_run(d) if os.path.isfile(os.path.join(d, "bboxes.jsonl")) else None

    def rr(seq, cell):
        return runs.get((seq, cell))

    cl = ["# cross comparisons (B against A; A is the reference side of the pair)", "",
          "Pairs are matched by header stamp (frame k of the bag); greedy matching by descending score, same label, BEV centre within 0.5 m (`bevformer_trt_guard.py compare`); the card rule of",
          "`bevformer_compare.sh` is in `cmpbf_*` next to this file. STOCK = the stock prebuilt node, fp32 engine, rate 0.5, threshold 0.1, trt_prep cells r1, r2.", ""]
    cj = {}
    for seq in seqs:
        cl += ["## bag %s" % seq, ""]
        s1, s2 = stock_run(seq, 1), stock_run(seq, 2)
        blocks = []
        # regression: noise pairs and cross pairs; S = stock cells of trt_prep, T = the stock node run again in this task, N = the patched node with the default timing
        Sr = [("STOCK(trt_prep) r%d" % k, st) for k, st in ((1, s1), (2, s2))]
        Tr = [("STOCK(new) r%d" % k, rr(seq, "stock_fp32_r%d" % k)) for k in (1, 2)]
        Nr = [("PATCHED now r%d" % k, rr(seq, "now_fp32_r%d" % k)) for k in (1, 2, 3, 4)]
        reg = []
        for grp, nm in ((Sr, "STOCK(trt_prep)"), (Tr, "STOCK(new)"), (Nr[:2], "PATCHED now"), (Nr[2:], "PATCHED now")):
            if len(grp) == 2:
                reg.append(("noise: %s %s against %s" % (nm, grp[1][0].split()[-1], grp[0][0].split()[-1]), grp[0][1], grp[1][1]))
        for nl, nr in Nr:
            for sl, sr in Sr + Tr:
                reg.append(("cross: %s against %s" % (nl, sl), sr, nr))
        blocks.append(("regression of the patched node with the default timing (now) against the stock node, fp32, rate 0.5 (noise = two runs of the same node, cross = patched against stock)", reg))
        blocks.append(("front_stamp against the stock timing, fp32, rate 0.5 (what the reference time changes)", [
            ("fs r1 against STOCK r1", s1, rr(seq, "fs_fp32_r1")), ("fs r1 against STOCK r2", s2, rr(seq, "fs_fp32_r1")), ("fs r1 against PATCHED now r1", rr(seq, "now_fp32_r1"), rr(seq, "fs_fp32_r1")),
            ("fs r1 against PATCHED now r2", rr(seq, "now_fp32_r2"), rr(seq, "fs_fp32_r1"))]))
        blocks.append(("precision under front_stamp: fp16 against fp32 (B16 against B32), rate 0.5", [
            ("fp16 r1 against fp32 r1", rr(seq, "fs_fp32_r1"), rr(seq, "fs_fp16_r1")), ("fp16 r2 against fp32 r2", rr(seq, "fs_fp32_r2"), rr(seq, "fs_fp16_r2")),
            ("fp16 r3 against fp32 r3", rr(seq, "fs_fp32_r3"), rr(seq, "fs_fp16_r3"))]))
        blocks.append(("rate under front_stamp: real time (rate 1.0) against rate 0.5 (14 frames pair when the set at the second key frame was lost)", [
            ("fp32 rt1 against fp32 r1", rr(seq, "fs_fp32_r1"), rr(seq, "fs_fp32_rt1")), ("fp32 rt2 against fp32 r1", rr(seq, "fs_fp32_r1"), rr(seq, "fs_fp32_rt2")),
            ("fp16 rt1 against fp16 r1", rr(seq, "fs_fp16_r1"), rr(seq, "fs_fp16_rt1")), ("fp16 rt2 against fp16 r1", rr(seq, "fs_fp16_r1"), rr(seq, "fs_fp16_rt2"))]))
        al = [("fs r1 against PATCHED now r1", rr(seq, "now_fp32_r1"), rr(seq, "fs_fp32_r1")), ("fs r1 against STOCK r1", s1, rr(seq, "fs_fp32_r1")), ("fs r1 against STOCK r2", s2, rr(seq, "fs_fp32_r1")),
              ("(control) PATCHED now r2 against PATCHED now r1", rr(seq, "now_fp32_r1"), rr(seq, "now_fp32_r2")), ("(control) fp16 r1 against fp32 r1, both front_stamp", rr(seq, "fs_fp32_r1"), rr(seq, "fs_fp16_r1"))]
        cl += ["### front_stamp against the stock timing after removing ONE translation per frame (the LIDAR_TOP frame of the stock timing sits where the ego is at now(), not at the image stamp)", "",
               "Per frame the translation (dx, dy) that B's boxes are moved by is estimated from the same-label boxes with a score >= 0.3 (mode of the displacements, 0.25 m cells, then the median of those within 0.5 m); then greedy matching (same label, 0.5 m, all boxes).", "",
               "| pair (B against A, A moved onto B) | frames | shift per frame (m): min / p50 / p95 / max | median dx / dy (m) | recall / precision after the shift | centre error after the shift p50 / p95 / max (m) |", "| --- | --- | --- | --- | --- | --- |"]
        for lab, ra, rb in al:
            if ra is None or rb is None:
                cl.append("| %s | (a run is missing) | | | | |" % lab)
                continue
            r = align_report(BG, ra, rb)
            cj["%s|aligned|%s" % (seq, lab)] = r
            ce = r["centre_err_after_shift"]
            cl.append("| %s | %d | %s / %s / %s / %s | %s / %s | %s / %s | %s / %s / %s |" % (lab, r["frames"], r["shift_m"].get("min"), r["shift_m"].get("p50"), r["shift_m"].get("p95"), r["shift_m"].get("max"), r["dx_median"], r["dy_median"],
                                                                                        r["recall"], r["precision"], ce.get("p50"), ce.get("p95"), ce.get("max")))
        cl.append("")
        for title, pairs in blocks:
            cl += ["### " + title, ""] + PAIR_HEAD
            for lab, ra, rb in pairs:
                if ra is None or rb is None:
                    cl.append("| %s | (a run is missing) | | | | | | |" % lab)
                    continue
                r = pair_report(BG, ra, rb)
                cj["%s|%s|%s" % (seq, title[:40], lab)] = r
                cl.append(pair_row(lab, r))
            cl.append("")
    open(os.path.join(a.out, "cross.md"), "w").write("\n".join(cl) + "\n")

    # ------------------------------------------------------------------ node log lines: stock cells against the patched node with the default timing
    def templates(path):
        out = {}
        try:
            lines = open(path, errors="replace").read().splitlines()
        except OSError:
            return None
        for ln in lines:
            m = re.match(r"^\[autoware_tensorrt_bevformer_node-1\] \[(\w+)\] \[[\d.]+\] \[([^\]]+)\]: (.*)$", ln)
            if not m:
                continue
            msg = re.sub(r"\d+(\.\d+)?", "N", m.group(3))
            msg = re.sub(r"/(opt/autoware|ws/install)/autoware_tensorrt_bevformer", "<PKG>", msg)     # the stock node runs from /opt/autoware, the patched one from /ws/install: by design
            key = "[%s] [%s] %s" % (m.group(1), m.group(2), msg)
            out[key] = out.get(key, 0) + 1
        return out

    ll = ["# node log lines: the stock node against the patched node with the default timing (ref_time_source now)", "",
          "Each line of the node log is reduced to a template (time stamp removed, numbers replaced by N, the package prefix replaced by <PKG>: the stock node runs from /opt/autoware, the patched one from /ws/install).",
          "Counts per run; fp32, rate 0.5, threshold 0.1. A template that is in one group and not in the other is listed.", ""]
    for seq in seqs:
        sets = {"STOCK r1": templates(os.path.join(a.stock, "p%s_fp32_t0.1_r1" % seq, "node_log_at_end_of_play.txt")), "STOCK r2": templates(os.path.join(a.stock, "p%s_fp32_t0.1_r2" % seq, "node_log_at_end_of_play.txt")),
                "STOCK again r1": templates(os.path.join(a.root, "p%s_stock_fp32_r1" % seq, "node_log_at_end_of_play.txt")), "STOCK again r2": templates(os.path.join(a.root, "p%s_stock_fp32_r2" % seq, "node_log_at_end_of_play.txt"))}
        for k in (1, 2, 3, 4):
            sets["PATCHED now r%d" % k] = templates(os.path.join(a.root, "p%s_now_fp32_r%d" % (seq, k), "node_log_at_end_of_play.txt"))
        have = {k: v for k, v in sets.items() if v is not None}
        if len(have) < 2:
            continue
        alltpl = sorted(set(t for v in have.values() for t in v))
        ll += ["## bag %s" % seq, "", "| template | " + " | ".join(have) + " |", "| --- | " + " | ".join("---" for _ in have) + " |"]
        only = []
        for t in alltpl:
            cnts = [have[k].get(t, 0) for k in have]
            if t.startswith("[INFO] [tensorrt_bevformer] Detections") or "Pre-processing" in t or "TRT Engine" in t or "Inference :" in t or "Post-processing" in t or len(set(cnts)) > 1:
                ll.append("| `%s` | %s |" % (t.replace("|", "/"), " | ".join(str(c) for c in cnts)))
            stock_present = any(have[k].get(t, 0) for k in have if k.startswith("STOCK"))
            patched_present = any(have[k].get(t, 0) for k in have if k.startswith("PATCHED"))
            if stock_present != patched_present:
                only.append("%s: `%s`" % ("stock only" if stock_present else "patched only", t))
        n_tt = sum(c for k, v in have.items() if k.startswith("PATCHED") for t, c in v.items() if "bevformer tt" in t or "detection failed" in t)
        ll += ["", "templates present in one side only: %s" % ("none" if not only else "; ".join(only)), "lines mentioning the tt backend or a failed detection in the patched runs: %d" % n_tt, "distinct templates: %s" % ", ".join("%s %d" % (k, len(v)) for k, v in have.items()), ""]
    open(os.path.join(a.out, "loglines.md"), "w").write("\n".join(ll) + "\n")

    # ------------------------------------------------------------------ rate row
    rl = ["# the rate row: rate 1.0 (real time) cells, front_stamp", "",
          "Output period = time between the receive times of consecutive outputs (ms); nominal input period 500.07 ms (2 Hz); criterion L10 of the decisions page: p99 <= 1.5 x nominal = 750.1 ms (strict reading 1.2 x = 600.1 ms).", "",
          "| bag | cell | outputs | first callback (ms) | later callbacks p50 / p95 / p99 / max | callbacks over 500 ms | output period n | p50 / p95 / p99 / max (ms) | p99 against 750.1 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (seq, cell), row in sorted(cells.items()):
        if row["rate"] != "1.0":
            continue
        p = row["period"] or {}
        verdict = "-"
        if p.get("n"):
            verdict = "%s (%s)" % ("within" if p["p99"] <= 750.1 else "OVER", p["p99"])
        rl.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (seq, cell, row["outputs"], round(row["cb_first"]) if row["cb_first"] else "-", fmt(row["cb_later"]), row["over_wall"], p.get("n", "-"),
                                                                     fmt(p), verdict))
    open(os.path.join(a.out, "rate_row.md"), "w").write("\n".join(rl) + "\n")
    json.dump({"cells": {"%s|%s" % k: v for k, v in cells.items()}, "groups": gj, "determinism": dj, "cross": cj}, open(os.path.join(a.out, "analysis.json"), "w"), indent=1, default=str)
    print("\n".join(gl)); print(); print("\n".join(dl)); print(); print("\n".join(cl)); print(); print("\n".join(ll)); print(); print("\n".join(rl))
    return 0


if __name__ == "__main__":
    sys.exit(main())
