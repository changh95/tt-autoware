#!/usr/bin/env python3
"""bevdet_trt_guard.py - guard, statistics and run-to-run comparison of the BEVDet replay (Phase 3c). Standard library only (host or container python3).

Reads the files bevdet_recorder.py writes (bboxes.jsonl, images.jsonl) and the node log of a replay attempt; knows nothing about ROS.

  bevdet_trt_guard.py verdict  --attempt DIR --expect N [--out FILE]        the GUARD of the TensorRT runs (lead decision D1)
  bevdet_trt_guard.py retries  --run DIR [--out FILE]                       collect DIR/attempts/*/verdict.json into the retry record
  bevdet_trt_guard.py summary  --run DIR [--expect N] [--ready-regex RE] [--json FILE] [--md FILE]
  bevdet_trt_guard.py compare  --a DIR --b DIR [--a-min-score S] [--b-min-score S] [--dist 0.5] [--json FILE] [--md FILE]
  bevdet_trt_guard.py selftest

THE GUARD (verdict). The stock autoware_tensorrt_bevdet node has an uninitialised-memory defect (ego2global_* of camParams, docs/phase3/bevdet-baseline.md 5): some
starts publish a DetectedObjects with 0 objects on every frame after the first (or on every frame). The harness does NOT patch the node; it discards such a run and
restarts the node (replay_bevdet.sh), counting and recording every retry. An attempt is ACCEPTED when
    (1) it produced exactly N messages (N = key frames of the bag minus one: ApproximateTime never delivers the last set; default 15), and
    (2) at least one of the messages after the first one carries a detection.
Exit code of verdict: 0 accepted, 10 rejected (wrong number of messages; also none at all), 11 rejected (empty after frame 0). The reason is in the JSON.
The same code applies to a tt run only as a RECORD (replay_bevdet.sh never retries a tt run): an empty TT output is a result, not a defect to hide.

compare: frames paired by equal header.stamp; objects matched greedily by descending score of A, same label, BEV centre distance <= --dist (the card's rule,
nearest unused B object of the same label); recall = matched A / A, precision = matched B / B, per band by the object's own score; pair errors; exact identity
(same order and bit-equal fields, and the same after sorting). --a-min-score / --b-min-score drop objects below the score first (to test that the 0.2 list of a
default run equals the >=0.2 subset of the 0.1 run).
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import statistics
import sys

LABELS = {0: "UNKNOWN", 1: "CAR", 2: "TRUCK", 3: "BUS", 4: "TRAILER", 5: "MOTORCYCLE", 6: "BICYCLE", 7: "PEDESTRIAN"}
FIELDS = ("label", "score", "cls_prob", "x", "y", "z", "qx", "qy", "qz", "qw", "l", "w", "h", "vx", "vy", "vz", "wz")
BANDS = (("all", 0.0), ("ge0.2", 0.2), ("ge0.3", 0.3), ("ge0.5", 0.5))


# ----------------------------------------------------------------------------------------------------------------- reading
def read_jsonl(path):
    out = []
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass          # a torn last line of a killed recorder
    return out


def load_run(d):
    """{'msgs': [...], 'imgs': [...], 'log': text, 'dir': d}; d is a run directory or an attempt directory."""
    log = ""
    for name in ("node_log_at_end_of_play.txt", "node.log"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                log = fh.read()
            break
    return {"dir": d, "msgs": read_jsonl(os.path.join(d, "bboxes.jsonl")), "imgs": read_jsonl(os.path.join(d, "images.jsonl")), "log": log}


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def st(v, nd=4):
    v = [float(x) for x in v if x is not None and not math.isnan(float(x))]
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": round(min(v), nd), "p50": round(pct(v, .5), nd), "p95": round(pct(v, .95), nd), "p99": round(pct(v, .99), nd),
            "max": round(max(v), nd), "mean": round(statistics.mean(v), nd)}


def yaw_of(o):
    return math.atan2(2 * (o["qw"] * o["qz"] + o["qx"] * o["qy"]), 1 - 2 * (o["qy"] ** 2 + o["qz"] ** 2))


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ----------------------------------------------------------------------------------------------------------------- guard
def verdict(msgs, expect):
    counts = [m["n"] for m in msgs]
    stamps = [m["stamp_ns"] for m in msgs]
    dup = len(stamps) - len(set(stamps))
    after = sum(counts[1:])
    v = {"messages": len(msgs), "expected": expect, "objects_per_frame": counts, "objects_after_frame0": after, "duplicate_stamps": dup,
         "accepted": False, "reason": None, "exit_code": 10}
    if len(msgs) != expect:
        v["reason"] = "wrong_message_count (%d, expected %d)" % (len(msgs), expect)
        v["exit_code"] = 10
    elif after == 0:
        v["reason"] = "empty_after_frame0 (frame 0 has %d objects, frames 1..%d none)" % (counts[0], len(msgs) - 1)
        v["exit_code"] = 11
    else:
        v["accepted"] = True
        v["reason"] = "ok"
        v["exit_code"] = 0
    return v


def cmd_verdict(a):
    run = load_run(a.attempt)
    v = verdict(run["msgs"], a.expect)
    v["attempt"] = os.path.basename(os.path.normpath(a.attempt))
    log = run["log"]
    # the vendor's own line "Detected N objects" is the engine's head output at the decode threshold, before the node's score filter
    v["detected_lines"] = [int(x) for x in re.findall(r"Detected (\d+) objects", log)]
    v["node_died_before_end_of_play"] = bool(re.search(r"process has died", log))
    txt = json.dumps(v, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    print(txt)
    return v["exit_code"]


def cmd_retries(a):
    rows = []
    for p in sorted(glob.glob(os.path.join(a.run, "attempts", "*", "verdict.json")), key=lambda p: os.path.basename(os.path.dirname(p))):
        v = json.load(open(p))
        rows.append(v)
    scored = [r for r in rows if not r.get("prime")]
    acc = [r for r in scored if r.get("accepted")]
    rec = {"attempts": [{"attempt": r.get("attempt"), "prime": bool(r.get("prime")), "accepted": r.get("accepted"), "reason": r.get("reason"),
                         "messages": r.get("messages"), "objects_per_frame": r.get("objects_per_frame"), "detected_lines": r.get("detected_lines"),
                         "node_died_before_end_of_play": r.get("node_died_before_end_of_play")} for r in rows],
           "scored_attempts": len(scored), "retries": max(0, len(scored) - 1) if acc else len(scored),
           "accepted_attempt": acc[0]["attempt"] if acc else None, "discarded": [r["attempt"] for r in scored if not r.get("accepted")],
           "discard_reasons": [r.get("reason") for r in scored if not r.get("accepted")], "ok": bool(acc)}
    txt = json.dumps(rec, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0 if acc else 1


# ----------------------------------------------------------------------------------------------------------------- summary
def log_walls(log, regex):
    """wall times (seconds) of the node log lines that match regex: '[INFO] [<sec.nsec>] [tensorrt_bevdet]: ...'"""
    out = []
    for m in re.finditer(r"\[(\d+\.\d+)\] \[tensorrt_bevdet\]: (.*)", log):
        if re.search(regex, m.group(2)):
            out.append(float(m.group(1)))
    return out


def arrivals_near(imgs_by_cam, stamp_ns, window_ns=250_000_000):
    """{cam: receive time of the probe's image whose stamp is nearest to stamp_ns within the window}"""
    arr = {}
    for cam, lst in imgs_by_cam.items():
        c = [i for i in lst if abs(i["stamp_ns"] - stamp_ns) <= window_ns]
        if c:
            arr[cam] = min(c, key=lambda i: abs(i["stamp_ns"] - stamp_ns))["t_recv_wall"]
    return arr


def associate_sets(msgs, imgs):
    """per output message: the receive times of the six images of its set (images whose stamp lies within 0.25 s of the output's front stamp)."""
    by_cam = collections.defaultdict(list)
    for i in imgs:
        if i.get("stamp_ns") is not None:
            by_cam[i["cam"]].append(i)
    return [arrivals_near(by_cam, m["stamp_ns"]) for m in msgs], by_cam


def summarize(run, expect=None, ready_regex=r"Successfully created bevdet!"):
    msgs, imgs, log = run["msgs"], run["imgs"], run["log"]
    counts = [m["n"] for m in msgs]
    objs = [o for m in msgs for o in m["objects"]]
    scores = [o["score"] for o in objs]
    s = {"messages": len(msgs), "expected": expect, "objects_per_frame": counts, "frames_with_boxes": sum(1 for c in counts if c > 0),
         "objects_total": len(objs), "objects_after_frame0": sum(counts[1:]), "median_objects_per_frame": statistics.median(counts) if counts else None,
         "labels": {LABELS.get(k, str(k)): v for k, v in sorted(collections.Counter(o["label"] for o in objs).items())},
         "score": st(scores), "score_lt0.2": sum(1 for x in scores if x < 0.2), "score_ge0.5": sum(1 for x in scores if x >= 0.5),
         "duplicate_stamps": len(msgs) - len({m["stamp_ns"] for m in msgs}), "frame_ids": sorted({m["frame_id"] for m in msgs}),
         "has_twist_all": all(o["has_twist"] for o in objs) if objs else None}
    # output cadence from the receive times (wall) and from the header stamps (input cadence)
    tr = [m["t_recv_wall"] for m in msgs]
    s["period_recv_ms"] = st([(b - a) * 1e3 for a, b in zip(tr, tr[1:])], 2)
    sg = [m["stamp_ns"] for m in msgs]
    s["period_stamp_ms"] = st([(b - a) / 1e6 for a, b in zip(sg, sg[1:])], 2)
    s["first_stamp_ns"], s["last_stamp_ns"] = (sg[0], sg[-1]) if sg else (None, None)
    # Output delays against the probe's image arrivals. The ApproximateTime synchroniser HOLDS A SET BACK until a later message arrives, so the output of set k is released
    # about one period after its own images: the delay after the LAST image of the own set is about 440 ms on the 2 Hz bag whatever the node does (VERIFIED, bevdet-baseline.md
    # 'Real-bag TensorRT passes'), and it is NOT the callback time. The callback itself is not observable from outside; the vendor's 'Inference' lines (below) are its device part.
    sets, by_cam = associate_sets(msgs, imgs)
    d_first, d_last, spread, rel, full = [], [], [], [], 0
    for k, (m, arr) in enumerate(zip(msgs, sets)):
        if len(arr) == 6:
            full += 1
        if arr:
            d_first.append((m["t_recv_wall"] - min(arr.values())) * 1e3)
            d_last.append((m["t_recv_wall"] - max(arr.values())) * 1e3)
            spread.append((max(arr.values()) - min(arr.values())) * 1e3)
        nxt = (msgs[k + 1]["stamp_ns"] if k + 1 < len(msgs) else m["stamp_ns"] + int(round((statistics.median([b["stamp_ns"] - a["stamp_ns"] for a, b in zip(msgs, msgs[1:])]) if len(msgs) > 1 else 5e8))))
        na = arrivals_near(by_cam, nxt)
        if na:
            rel.append((m["t_recv_wall"] - min(na.values())) * 1e3)
    s["output_delay_after_first_image_of_own_set_ms"] = st(d_first, 2)
    s["output_delay_after_last_image_of_own_set_ms"] = st(d_last, 2)
    s["output_after_first_image_of_next_set_ms"] = st(rel, 2)
    s["image_sets_with_six_probe_arrivals"] = full
    s["image_arrival_spread_ms"] = st(spread, 2)
    # sets the probe saw but the node did not publish (the probe has its own depth-1 queues: a lower bound on losses, not a count)
    fronts = [i for i in imgs if i["cam"] == "CAM_FRONT"]
    s["probe_front_images"] = len(fronts)
    # the node's own timing lines (vendor printf): 'TRT-Engine', 'Postprocess', 'Inference' (ms), per processed frame, in order
    for key, rx in (("trt_engine_ms", r"TRT-Engine\s*:\s*([0-9.]+) ms"), ("postprocess_ms", r"Postprocess\s*:\s*([0-9.]+) ms"), ("inference_ms", r"Inference\s*:\s*([0-9.]+) ms")):
        v = [float(x) for x in re.findall(rx, log)]
        s[key + "_first"] = v[0] if v else None
        s[key + "_after_first"] = st(v[1:], 3)
    s["frames_processed_by_node"] = len(re.findall(r"Inference\s*:\s*[0-9.]+ ms", log))
    s["detected_lines"] = [int(x) for x in re.findall(r"Detected (\d+) objects", log)]
    # lead-in slack: node ready (log line) against the first image arrival at the probe
    ready = log_walls(log, ready_regex)
    first_img = min((i["t_recv_wall"] for i in imgs), default=None)
    s["node_ready_wall"] = ready[0] if ready else None
    s["first_image_wall"] = first_img
    s["lead_in_slack_s"] = round(first_img - ready[0], 3) if ready and first_img else None
    init_done = log_walls(log, r"Camera Info and TF Transform Initialization completed")
    s["camera_info_tf_ready_wall"] = init_done[0] if init_done else None
    s["model_build_s"] = round(ready[0] - init_done[0], 3) if ready and init_done else None
    s["node_log_errors"] = len(re.findall(r"\[ERROR\]|GPUassert|Transform lookup failed", log))
    return s


def md_summary(s):
    L = ["messages %s (expected %s), frames with boxes %d, objects %d (after frame 0: %d), median per frame %s" % (
        s["messages"], s["expected"], s["frames_with_boxes"], s["objects_total"], s["objects_after_frame0"], s["median_objects_per_frame"]),
        "objects per frame: %s" % s["objects_per_frame"], "labels: %s" % s["labels"],
        "score: %s; below 0.2: %d, at least 0.5: %d" % (s["score"], s["score_lt0.2"], s["score_ge0.5"]),
        "output period (recv, ms): %s" % s["period_recv_ms"], "input period (stamp, ms): %s" % s["period_stamp_ms"],
        "output delay after the first image of its own set (ms, includes the ApproximateTime hold-back of about one period): %s" % s["output_delay_after_first_image_of_own_set_ms"],
        "output delay after the last image of its own set (ms): %s" % s["output_delay_after_last_image_of_own_set_ms"],
        "output after the first image of the NEXT set (ms; the release of set k is triggered by the next set): %s" % s["output_after_first_image_of_next_set_ms"],
        "node timing lines (ms): TRT-Engine first %s then %s; Postprocess first %s then %s; Inference first %s then %s" % (
            s["trt_engine_ms_first"], s["trt_engine_ms_after_first"].get("p50"), s["postprocess_ms_first"], s["postprocess_ms_after_first"].get("p50"),
            s["inference_ms_first"], s["inference_ms_after_first"]),
        "frames processed by the node (Inference lines) %d; 'Detected N' lines: %s" % (s["frames_processed_by_node"], s["detected_lines"]),
        "lead-in: camera_info+TF ready -> model built %s s; model ready -> first image at the probe: slack %s s" % (s["model_build_s"], s["lead_in_slack_s"])]
    return "\n".join(L)


def cmd_summary(a):
    run = load_run(a.run)
    s = summarize(run, a.expect, a.ready_regex)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(s, fh, indent=1)
    txt = md_summary(s)
    if a.md:
        with open(a.md, "w") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0


# ----------------------------------------------------------------------------------------------------------------- compare
def match_frame(A, B, dist, same_label=True):
    """greedy by descending A score; same label; nearest unused B object within dist (BEV centre). Returns list of (ia, ib)."""
    used, pairs = set(), []
    for ia in sorted(range(len(A)), key=lambda i: -A[i]["score"]):
        best, bd = None, None
        for ib, b in enumerate(B):
            if ib in used or (same_label and b["label"] != A[ia]["label"]):
                continue
            d = math.hypot(A[ia]["x"] - b["x"], A[ia]["y"] - b["y"])
            if d <= dist and (bd is None or d < bd):
                best, bd = ib, d
        if best is not None:
            used.add(best)
            pairs.append((ia, best))
    return pairs


def identical(A, B):
    if len(A) != len(B):
        return False
    return all(all(a[k] == b[k] for k in FIELDS) for a, b in zip(A, B))


def sort_key(o):
    return (o["label"], -o["score"], o["x"], o["y"])


def compare_runs(ra, rb, dist=0.5, a_min=0.0, b_min=0.0, same_label=True):
    fa = {m["stamp_ns"]: m for m in ra["msgs"]}
    fb = {m["stamp_ns"]: m for m in rb["msgs"]}
    common = sorted(set(fa) & set(fb))
    res = {"frames_a": len(fa), "frames_b": len(fb), "frames_paired": len(common), "a_only": len(set(fa) - set(fb)), "b_only": len(set(fb) - set(fa)),
           "dist_m": dist, "same_label": same_label, "a_min_score": a_min, "b_min_score": b_min}
    ident_ordered = ident_sorted = ident_multiset = 0
    only_a_total = only_b_total = 0
    diff_frames = []
    counts_equal = 0
    per_frame, errs = [], collections.defaultdict(list)
    tot = {b: {"a": 0, "a_m": 0, "b": 0, "b_m": 0} for b, _ in BANDS}
    maxdiff = 0.0
    for s in common:
        A = [o for o in fa[s]["objects"] if o["score"] >= a_min]
        B = [o for o in fb[s]["objects"] if o["score"] >= b_min]
        if len(A) == len(B):
            counts_equal += 1
        if identical(A, B):
            ident_ordered += 1
        ca = collections.Counter(tuple(o[k] for k in FIELDS) for o in A)
        cb = collections.Counter(tuple(o[k] for k in FIELDS) for o in B)
        oa, ob = ca - cb, cb - ca
        if not oa and not ob:
            ident_multiset += 1
        else:
            only_a_total += sum(oa.values())
            only_b_total += sum(ob.values())
            diff_frames.append({"stamp_ns": s, "only_a": [dict(zip(FIELDS, t)) for t in list(oa)[:3]], "only_b": [dict(zip(FIELDS, t)) for t in list(ob)[:3]],
                                "n_only_a": sum(oa.values()), "n_only_b": sum(ob.values())})
        As, Bs = sorted(A, key=sort_key), sorted(B, key=sort_key)
        if identical(As, Bs):
            ident_sorted += 1
        if len(As) == len(Bs):
            for x, y in zip(As, Bs):
                for k in FIELDS:
                    maxdiff = max(maxdiff, abs(x[k] - y[k]))
        pairs = match_frame(A, B, dist, same_label)
        ma = {i for i, _ in pairs}
        mb = {j for _, j in pairs}
        for b, thr in BANDS:
            tot[b]["a"] += sum(1 for o in A if o["score"] >= thr)
            tot[b]["a_m"] += sum(1 for i in ma if A[i]["score"] >= thr)
            tot[b]["b"] += sum(1 for o in B if o["score"] >= thr)
            tot[b]["b_m"] += sum(1 for j in mb if B[j]["score"] >= thr)
        for i, j in pairs:
            x, y = A[i], B[j]
            errs["score"].append(abs(x["score"] - y["score"]))
            errs["score_signed_b_minus_a"].append(y["score"] - x["score"])
            errs["centre_xy_m"].append(math.hypot(x["x"] - y["x"], x["y"] - y["y"]))
            errs["z_m"].append(abs(x["z"] - y["z"]))
            errs["yaw_deg"].append(abs(math.degrees(wrap_pi(yaw_of(x) - yaw_of(y)))))
            errs["size_rel"].append(max(abs(x[k] - y[k]) / max(abs(x[k]), 1e-9) for k in ("l", "w", "h")))
        per_frame.append({"stamp_ns": s, "a": len(A), "b": len(B), "matched": len(pairs), "recall": (len(pairs) / len(A)) if A else None,
                          "precision": (len(pairs) / len(B)) if B else None})
    res["frames_counts_equal"] = counts_equal
    res["frames_identical_ordered"] = ident_ordered
    res["frames_identical_sorted"] = ident_sorted
    res["frames_identical_as_multiset"] = ident_multiset       # same objects with bit-equal fields, in any order
    res["objects_only_in_a"] = only_a_total
    res["objects_only_in_b"] = only_b_total
    res["frames_with_object_differences"] = diff_frames
    res["identical_all_frames_any_order"] = bool(common) and ident_multiset == len(common) and not res["a_only"] and not res["b_only"]
    res["identical_all_frames"] = bool(common) and ident_ordered == len(common) and not res["a_only"] and not res["b_only"]
    res["max_abs_field_diff_sorted_equal_counts"] = maxdiff
    res["bands"] = {b: {"a_objects": t["a"], "b_objects": t["b"], "recall": (t["a_m"] / t["a"]) if t["a"] else None,
                        "precision": (t["b_m"] / t["b"]) if t["b"] else None, "a_matched": t["a_m"], "b_matched": t["b_m"]} for b, t in tot.items()}
    res["pair_errors"] = {k: st(v, 5) for k, v in errs.items()}
    res["per_frame"] = per_frame
    return res


def md_compare(res, la="A", lb="B"):
    L = ["%s (baseline) vs %s: %d frames paired (%d / %d frames, a-only %d, b-only %d), match: %s, BEV centre <= %.2f m, A score >= %.2f, B score >= %.2f" % (
        la, lb, res["frames_paired"], res["frames_a"], res["frames_b"], res["a_only"], res["b_only"], "same label" if res.get("same_label", True) else "ANY label", res["dist_m"], res["a_min_score"], res["b_min_score"]),
        "identical: %d of %d frames bit-equal in published order; %d frames hold exactly the same objects with bit-equal fields in ANY order (%d objects only in A, %d only in B); counts equal on %d" % (
            res["frames_identical_ordered"], res["frames_paired"], res["frames_identical_as_multiset"], res["objects_only_in_a"], res["objects_only_in_b"], res["frames_counts_equal"]),
        "band  A objs  B objs  recall(B vs A)  precision"]
    for b, v in res["bands"].items():
        f = lambda x: "-" if x is None else "%.4f" % x
        L.append("%-6s %6d %7d  %s  %s" % (b, v["a_objects"], v["b_objects"], f(v["recall"]), f(v["precision"])))
    for k, v in res["pair_errors"].items():
        L.append("%-24s n %s p50 %s p95 %s max %s" % (k, v.get("n"), v.get("p50"), v.get("p95"), v.get("max")))
    return "\n".join(L)


def cmd_compare(a):
    res = compare_runs(load_run(a.a), load_run(a.b), a.dist, a.a_min_score, a.b_min_score, not a.any_class)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    txt = md_compare(res)
    if a.md:
        with open(a.md, "w") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0


# ----------------------------------------------------------------------------------------------------------------- selftest
def _obj(label, score, x, y, **kw):
    o = {"label": label, "score": score, "cls_prob": 1.0, "x": x, "y": y, "z": 0.5, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0, "l": 4.0, "w": 2.0, "h": 1.5,
         "vx": 0.0, "vy": 0.0, "vz": 0.0, "wz": 0.0, "has_twist": True}
    o.update(kw)
    return o


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print("%s %s" % ("PASS" if cond else "FAIL", name))
        ok = ok and cond

    def msgs(counts, base=0):
        return [{"stamp_ns": base + i * 500_000_000, "n": c, "objects": [_obj(1, 0.9 - 0.05 * j, 10.0 + j * 5, 0.0) for j in range(c)], "t_recv_wall": 100.0 + i * 0.5,
                 "frame_id": "base_link"} for i, c in enumerate(counts)]

    check("accepted: 15 messages, boxes after frame 0", verdict(msgs([3] * 15), 15)["exit_code"] == 0)
    check("accepted: frame 0 empty but later frames not", verdict(msgs([0] + [2] * 14), 15)["exit_code"] == 0)
    check("rejected: empty after frame 0", verdict(msgs([4] + [0] * 14), 15)["exit_code"] == 11)
    check("rejected: all empty", verdict(msgs([0] * 15), 15)["exit_code"] == 11)
    check("rejected: 14 messages", verdict(msgs([3] * 14), 15)["exit_code"] == 10)
    check("rejected: no message", verdict([], 15)["exit_code"] == 10)
    check("rejected: 16 messages", verdict(msgs([3] * 16), 15)["exit_code"] == 10)
    a, b = msgs([3] * 15), msgs([3] * 15)
    r = compare_runs({"msgs": a}, {"msgs": b})
    check("compare: identical runs", r["identical_all_frames"] and r["identical_all_frames_any_order"] and r["bands"]["all"]["recall"] == 1.0 and r["bands"]["all"]["precision"] == 1.0)
    b[2]["objects"][0]["x"] += 0.3
    b[3]["objects"][1]["score"] -= 0.01
    r = compare_runs({"msgs": a}, {"msgs": b})
    check("compare: any-order identity sees a reordered frame as identical", compare_runs({"msgs": a}, {"msgs": [dict(m, objects=list(reversed(m["objects"]))) for m in a]})["identical_all_frames_any_order"])
    check("compare: perturbed runs are not identical", not r["identical_all_frames"] and r["frames_identical_ordered"] == 13)
    check("compare: still fully matched at 0.5 m", r["bands"]["all"]["recall"] == 1.0)
    check("compare: pair error max 0.3 m", abs(r["pair_errors"]["centre_xy_m"]["max"] - 0.3) < 1e-6)
    r = compare_runs({"msgs": a}, {"msgs": b}, dist=0.1)
    check("compare: radius 0.1 m loses the shifted object", r["bands"]["all"]["recall"] < 1.0)
    c = msgs([3] * 15)
    for m in c:
        m["objects"].append(_obj(1, 0.15, 50.0, 5.0))
        m["n"] += 1
    r = compare_runs({"msgs": a}, {"msgs": c}, b_min=0.2)
    check("compare: b-min-score 0.2 removes the extra low-score object (identical again)", r["identical_all_frames"])
    r = compare_runs({"msgs": a}, {"msgs": c})
    check("compare: without the filter the extra object lowers precision", r["bands"]["all"]["precision"] < 1.0)
    im = []
    for i, m in enumerate(a):
        for k, cam in enumerate(["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]):
            im.append({"cam": cam, "stamp_ns": m["stamp_ns"] + (k - 1) * 10_000_000, "t_recv_wall": 99.9 + i * 0.5 + k * 0.01})
    s = summarize({"msgs": a, "imgs": im, "log": "[x] [INFO] [100.5] [tensorrt_bevdet]: Successfully created bevdet!\nInference   : 3.0 ms\n"}, 15)
    check("summary: delay after the last image of the own set = 0.1 - 0.05 s = 50 ms", abs(s["output_delay_after_last_image_of_own_set_ms"]["p50"] - 50.0) < 1e-6)
    check("summary: delay after the first image of the own set = 100 ms", abs(s["output_delay_after_first_image_of_own_set_ms"]["p50"] - 100.0) < 1e-6)
    check("summary: six probe arrivals per set", s["image_sets_with_six_probe_arrivals"] == 15)
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("verdict")
    p.add_argument("--attempt", required=True)
    p.add_argument("--expect", type=int, default=15)
    p.add_argument("--out")
    p = sub.add_parser("retries")
    p.add_argument("--run", required=True)
    p.add_argument("--out")
    p = sub.add_parser("summary")
    p.add_argument("--run", required=True)
    p.add_argument("--expect", type=int, default=15)
    p.add_argument("--ready-regex", default=r"Successfully created bevdet!")
    p.add_argument("--json")
    p.add_argument("--md")
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--a-min-score", type=float, default=0.0)
    p.add_argument("--b-min-score", type=float, default=0.0)
    p.add_argument("--dist", type=float, default=0.5)
    p.add_argument("--any-class", action="store_true", help="match regardless of the label (the class-agnostic matching: how much of the disagreement is the class)")
    p.add_argument("--json")
    p.add_argument("--md")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    return {"verdict": cmd_verdict, "retries": cmd_retries, "summary": cmd_summary, "compare": cmd_compare, "selftest": lambda _: selftest()}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
