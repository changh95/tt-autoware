#!/usr/bin/env python3
"""bevformer_smoke_report.py - evaluate the runs of bevformer_trt_smoke.sh (host side, standard library only).

  bevformer_smoke_report.py --manifest manifest.json [--ref1 synthetic_6cam.reference.json] [--ref2 frame2_dets.json] [--json OUT] [--md OUT]

manifest.json (written by the shell script):
  {"runs": [{"precision": "fp32", "idx": 1, "jsonl": "...", "node_log": "...", "feeder_rc": 0, "frames": 3, "engine_file": "...", "engine_bytes": N}, ...]}

Per precision it reports
  * starts, starts that answered every frame, frames with ZERO objects (the BEVDet stock node had an uninitialised-memory defect that gave empty outputs after some starts: this
    counts the same thing here), starts that produced fewer outputs than frames, starts where the node died before it was stopped;
  * the shutdown: how the stock node ends after SIGINT (launch line 'process has died ... exit code N' or 'finished cleanly'), counted;
  * the engine: build time and bytes of the first start that built one ('Engine built and saved successfully in N seconds', 'Successfully wrote N bytes'), load time of the others;
  * the node's own timing lines per frame (Pre-processing / TRT Engine / Inference / Post-processing, ms) split into first frame and later frames, and the callback time
    reconstructed from the log time stamps (the 'Detections: N' line time minus the 'Pre-processing' line time plus its ms);
  * determinism across restarts: per frame index, the number of DISTINCT published object lists over the starts (bit-equal fields), and the largest field difference between starts;
  * agreement with the fp32 CPU reference of the TT package on frame 1 (ref1, the package's shipped file) and frame 2 (ref2: same images, use_prev_bev 1, zero ego delta):
    per reference box (score >= 0.2, what the node publishes) the nearest published box of the same Autoware label: centre and score difference; unmatched; extra published boxes;
  * stability of frames 3.. (same input again) against frame 2 of the same start.
and fp16 against fp32 (first start of each, frame by frame, nearest box of the same label).
"""
import argparse
import collections
import json
import math
import re
import statistics

LABEL = {"UNKNOWN": 0, "CAR": 1, "TRUCK": 2, "BUS": 3, "TRAILER": 4, "MOTORCYCLE": 5, "BICYCLE": 6, "PEDESTRIAN": 7}
FIELDS = ["label", "score", "x", "y", "z", "yaw", "l", "w", "h", "vx", "vy"]
NODE_RE = re.compile(r"\[(\d+\.\d+)\] \[tensorrt_bevformer\]: (.*)")


def load(p):
    try:
        return [json.loads(x) for x in open(p) if x.strip()]
    except OSError:
        return []


def st(v, nd=3):
    v = [float(x) for x in v if x is not None]
    if not v:
        return {"n": 0}
    s = sorted(v)
    return {"n": len(v), "min": round(s[0], nd), "p50": round(statistics.median(s), nd), "mean": round(statistics.mean(s), nd), "max": round(s[-1], nd)}


def node_lines(log):
    """[(wall_s, message)] of the node's own log lines."""
    return [(float(m.group(1)), m.group(2)) for m in NODE_RE.finditer(log)]


def frames_from_log(log):
    """per processed frame: dict(pre_ms, trt_ms, inf_ms, post_ms, det, callback_ms) from the node's lines, in order."""
    out, cur = [], {}
    for t, msg in node_lines(log):
        m = re.match(r"Pre-processing : (\d+) ms", msg)
        if m:
            cur = {"pre_ms": float(m.group(1)), "t_pre": t}
            continue
        m = re.match(r"TRT Engine : ([0-9.]+) ms", msg)
        if m and cur:
            cur["trt_ms"] = float(m.group(1))
            continue
        m = re.match(r"Inference : (\d+) ms", msg)
        if m and cur:
            cur["inf_ms"] = float(m.group(1))
            continue
        m = re.match(r"Post-processing : (\d+) ms", msg)
        if m and cur:
            cur["post_ms"] = float(m.group(1))
            continue
        m = re.match(r"Detections: (\d+)", msg)
        if m and cur:
            cur["det"] = int(m.group(1))
            # the callback started pre_ms before its 'Pre-processing' line; it ends at the 'Detections' line (post_process() runs between the 'Post-processing' line and this one)
            cur["callback_ms"] = (t - cur["t_pre"]) * 1e3 + cur["pre_ms"]
            out.append(cur)
            cur = {}
    return out


def ref_boxes(path, kind):
    if not path:
        return None
    d = json.load(open(path))
    recs = d["detections"] if isinstance(d, dict) else d
    out = []
    for r in recs:
        if "center" in r:
            x, y, z = r["center"]
            lab = LABEL.get(r.get("label"), -1)
        else:
            x, y, z = r["x"], r["y"], r["z"]
            lab = LABEL.get(r.get("autoware_label"), -1)
        out.append({"label": lab, "score": float(r["score"]), "x": x, "y": y, "z": z})
    return out


def match(refs, got, thr=0.2):
    """per reference box with score >= thr: the nearest unused published box of the same label"""
    used, rows = set(), []
    for rb in sorted([r for r in refs if r["score"] >= thr], key=lambda r: -r["score"]):
        best, bd = None, 1e9
        for j, g in enumerate(got):
            if j in used or g["label"] != rb["label"]:
                continue
            d = math.hypot(g["x"] - rb["x"], g["y"] - rb["y"])
            if d < bd:
                best, bd = j, d
        if best is not None and bd <= 1.0:
            used.add(best)
            rows.append({"matched": True, "centre_m": bd, "score_diff": abs(got[best]["score"] - rb["score"]), "z_diff": abs(got[best]["z"] - rb["z"])})
        else:
            rows.append({"matched": False})
    return rows, len(got) - len(used)


def ref_stats(frames_of_runs, refs, idx):
    """frames_of_runs: list of lists of messages; idx: frame index; refs: reference boxes"""
    cs, ss, zs, um, extra, n = [], [], [], 0, [], 0
    for fr in frames_of_runs:
        if len(fr) <= idx:
            continue
        rows, ex = match(refs, fr[idx]["objects"])
        n += 1
        extra.append(ex)
        for r in rows:
            if r["matched"]:
                cs.append(r["centre_m"] * 1000)
                ss.append(r["score_diff"])
                zs.append(r["z_diff"] * 1000)
            else:
                um += 1
    return {"starts_evaluated": n, "reference_boxes_ge0.2": sum(1 for r in refs if r["score"] >= 0.2), "unmatched_reference_boxes": um, "extra_published_boxes_max": max(extra) if extra else None,
            "centre_diff_mm": st(cs, 2), "z_diff_mm": st(zs, 2), "score_diff": st(ss, 5)}


def same(A, B):
    return len(A) == len(B) and all(all(a[k] == b[k] for k in FIELDS) for a, b in zip(A, B))


def maxdiff(A, B):
    if len(A) != len(B):
        return None
    return max([abs(a[k] - b[k]) for a, b in zip(A, B) for k in FIELDS if k != "label"] + [0.0])


def nearest_diff(A, B):
    """A against B by nearest same-label centre within 1 m: (centre mm list, score diffs, unmatched A, extra B)"""
    used, cs, ss, un = set(), [], [], 0
    for a in sorted(A, key=lambda o: -o["score"]):
        best, bd = None, 1e9
        for j, b in enumerate(B):
            if j in used or b["label"] != a["label"]:
                continue
            d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            if d < bd:
                best, bd = j, d
        if best is not None and bd <= 1.0:
            used.add(best)
            cs.append(bd * 1000)
            ss.append(abs(a["score"] - B[best]["score"]))
        else:
            un += 1
    return cs, ss, un, len(B) - len(used)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ref1")
    ap.add_argument("--ref2")
    ap.add_argument("--json")
    ap.add_argument("--md")
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    ref1, ref2 = ref_boxes(a.ref1, 1), ref_boxes(a.ref2, 2)
    by = collections.OrderedDict()
    for r in man["runs"]:
        by.setdefault(r["precision"], []).append(r)
    res = {"precisions": {}}
    first = {}
    for prec, runs in by.items():
        P = {"starts": len(runs)}
        msgs = [load(r["jsonl"]) for r in runs]
        logs = []
        for r in runs:
            try:
                logs.append(open(r["node_log"], errors="replace").read())
            except OSError:
                logs.append("")
        want = [r.get("frames") for r in runs]
        P["starts_all_frames_answered"] = sum(1 for m, w in zip(msgs, want) if w and len(m) >= w)
        P["starts_with_fewer_outputs"] = [r["idx"] for r, m, w in zip(runs, msgs, want) if w and len(m) < w]
        P["feeder_exit_codes"] = dict(collections.Counter(r.get("feeder_rc") for r in runs))
        P["objects_per_frame_by_start"] = {str(r["idx"]): [x["n"] for x in m] for r, m in zip(runs, msgs)}
        zero = [(r["idx"], i) for r, m in zip(runs, msgs) for i, x in enumerate(m) if x["n"] == 0]
        P["frames_with_zero_objects"] = len(zero)
        P["starts_with_empty_output"] = sorted({i for i, _ in zero})
        died_before, shutdown = [], collections.Counter()
        for r, log in zip(runs, logs):
            cut = log.find("user interrupted with ctrl-c")
            pre = log if cut < 0 else log[:cut]
            post = "" if cut < 0 else log[cut:]
            if "process has died" in pre:
                died_before.append(r["idx"])
            m = re.search(r"process has died \[pid \d+, exit code (-?\d+)", post)
            shutdown["exit code " + m.group(1) if m else ("finished cleanly" if "finished cleanly" in post else "no end line")] += 1
        P["starts_node_died_before_stop"] = died_before
        P["shutdown_after_sigint"] = dict(shutdown)
        # engine
        eb = [(r["idx"], re.search(r"Engine built and saved successfully in (\d+) seconds", lg), re.search(r"Successfully wrote (\d+) bytes", lg)) for r, lg in zip(runs, logs)]
        built = [(i, int(m.group(1)), int(w.group(1)) if w else None) for i, m, w in eb if m]
        P["engine_builds"] = [{"start": i, "build_s": s, "bytes": b} for i, s, b in built]
        P["engine_bytes"] = next((r.get("engine_bytes") for r in runs if r.get("engine_bytes")), None)
        loads = []
        for lg in logs:
            ls = node_lines(lg)
            t0 = next((t for t, m in ls if m.startswith("Reading engine file")), None)
            t1 = next((t for t, m in ls if m.startswith("Successfully built/loaded engine")), None)
            if t0 and t1:
                loads.append(t1 - t0)
        P["engine_load_s"] = st(loads, 3)
        ready = []
        for lg in logs:
            ls = node_lines(lg)
            t0 = ls[0][0] if ls else None
            t1 = next((t for t, m in ls if "BEVFormer Node Initialization Complete" in m), None)      # the line the replay harness waits for (p3d_common.sh P3D_TRT_READY_RE); it follows 'BEVFormer initialization complete' by about 3 ms
            if t0 and t1:
                ready.append(t1 - t0)
        P["node_start_to_initialised_s"] = st(ready, 2)
        # timing
        fr = [frames_from_log(lg) for lg in logs]
        f1 = [x[0] for x in fr if x]
        late = [y for x in fr for y in x[1:]]
        P["node_frames_logged"] = [len(x) for x in fr]
        for key in ("pre_ms", "trt_ms", "inf_ms", "post_ms", "callback_ms"):
            P[key + "_first_frame"] = st([f.get(key) for f in f1], 1)
            P[key + "_later_frames"] = st([f.get(key) for f in late], 1)
        P["node_detections_line_per_frame_first_start"] = [f.get("det") for f in (fr[0] if fr else [])]
        # determinism across restarts
        variants, md = [], 0.0
        nfr = min((len(m) for m in msgs), default=0)
        for i in range(nfr):
            vs = []
            for m in msgs:
                if not any(same(m[i]["objects"], v) for v in vs):
                    vs.append(m[i]["objects"])
            variants.append(len(vs))
            for m in msgs[1:]:
                if not same(m[i]["objects"], msgs[0][i]["objects"]):
                    cs, ss, un, ex = nearest_diff(msgs[0][i]["objects"], m[i]["objects"])
                    md = max(md, max(cs + [0.0]) / 1000.0, 1e3 if (un or ex) else 0.0)
        P["distinct_outputs_per_frame_index_over_starts"] = variants
        P["bit_identical_across_all_starts"] = bool(variants) and all(v == 1 for v in variants)
        P["max_centre_diff_m_between_starts_when_not_bit_equal"] = md if nfr else None
        # references
        if ref1:
            P["frame1_vs_reference"] = ref_stats(msgs, ref1, 0)
        if ref2:
            P["frame2_vs_reference"] = ref_stats(msgs, ref2, 1)
        stab, scs = [], []
        unm = 0
        for m in msgs:
            for i in range(2, len(m)):
                cs, ss, un, ex = nearest_diff(m[1]["objects"], m[i]["objects"])
                stab.append(max(cs + [0.0]))
                scs.append(max(ss + [0.0]))
                unm += un + ex
        P["frames3plus_vs_frame2_same_start"] = {"compared": len(stab), "unmatched_or_extra_boxes": unm, "centre_diff_mm_max": max(stab, default=None), "score_diff_max": max(scs, default=None)}
        first[prec] = msgs[0] if msgs else []
        res["precisions"][prec] = P
    if "fp16" in first and "fp32" in first:
        rows = []
        for i in range(min(len(first["fp16"]), len(first["fp32"]))):
            cs, ss, un, ex = nearest_diff(first["fp32"][i]["objects"], first["fp16"][i]["objects"])
            rows.append({"frame": i + 1, "fp32_boxes": first["fp32"][i]["n"], "fp16_boxes": first["fp16"][i]["n"], "unmatched_fp32": un, "extra_fp16": ex,
                         "centre_mm_max": round(max(cs), 1) if cs else None, "score_diff_max": round(max(ss), 4) if ss else None})
        res["fp16_vs_fp32_first_start"] = rows
    txt = json.dumps(res, indent=1)
    if a.json:
        open(a.json, "w").write(txt + "\n")
    L = []
    for prec, P in res["precisions"].items():
        L.append("== %s: %d starts" % (prec, P["starts"]))
        L.append("   starts that answered every frame: %d; fewer outputs: %s; feeder exit codes %s" % (P["starts_all_frames_answered"], P["starts_with_fewer_outputs"], P["feeder_exit_codes"]))
        L.append("   EMPTY OUTPUTS: %d frames with zero objects, in starts %s; node died before it was stopped: starts %s" % (P["frames_with_zero_objects"], P["starts_with_empty_output"], P["starts_node_died_before_stop"]))
        L.append("   shutdown after SIGINT: %s" % P["shutdown_after_sigint"])
        L.append("   engine builds: %s (file %s B); engine load s: %s; node start to initialised s: %s" % (P["engine_builds"], P["engine_bytes"], P["engine_load_s"], P["node_start_to_initialised_s"]))
        for key in ("pre_ms", "trt_ms", "inf_ms", "callback_ms"):
            L.append("   %-12s first frame %s | later frames %s" % (key, P[key + "_first_frame"], P[key + "_later_frames"]))
        L.append("   objects per frame (start 1): %s" % list(P["objects_per_frame_by_start"].values())[0] if P["objects_per_frame_by_start"] else "   no output")
        L.append("   determinism over restarts: distinct outputs per frame index %s; bit-identical %s; max centre diff between starts %s m" % (
            P["distinct_outputs_per_frame_index_over_starts"], P["bit_identical_across_all_starts"], P["max_centre_diff_m_between_starts_when_not_bit_equal"]))
        for k in ("frame1_vs_reference", "frame2_vs_reference"):
            if k in P:
                v = P[k]
                L.append("   %s: ref boxes >=0.2: %s, unmatched %s, extra published max %s, centre mm %s, score %s" % (k, v["reference_boxes_ge0.2"], v["unmatched_reference_boxes"], v["extra_published_boxes_max"], v["centre_diff_mm"], v["score_diff"]))
        L.append("   frames 3+ against frame 2 of the same start: %s" % P["frames3plus_vs_frame2_same_start"])
    for r in res.get("fp16_vs_fp32_first_start", []):
        L.append("fp16 vs fp32, frame %(frame)d: boxes fp32 %(fp32_boxes)d fp16 %(fp16_boxes)d, unmatched fp32 %(unmatched_fp32)d, extra fp16 %(extra_fp16)d, centre max %(centre_mm_max)s mm, score max %(score_diff_max)s" % r)
    out = "\n".join(L)
    if a.md:
        open(a.md, "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
