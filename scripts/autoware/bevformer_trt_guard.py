#!/usr/bin/env python3
"""bevformer_trt_guard.py - guard, statistics and run-to-run comparison of the BEVFormer replay (Phase 3d). Standard library only (host or container python3).

The BEVFormer twin of bevdet_trt_guard.py, which it IMPORTS as a library (verdict, retry record, matching and comparison code are the same; bevdet_trt_guard.py is not changed).
What differs for this node:
  * the score of a published object is classification[0].probability (the node never sets existence_probability): bevdet_recorder.py writes it as "cls_prob"; every command here
    maps it onto "score" before it hands the run to the shared code;
  * the node log: name tensorrt_bevformer; per processed frame the lines 'Pre-processing : N ms', 'TRT Engine : X ms', 'Inference : N ms', 'Post-processing : N ms', 'Detections: N'
    (src/bevformer_node.cpp). 'Pre-processing' covers the callback from its start (TF lookups at now(), sensor2lidar, the six image clones, host preprocessing); 'Inference' from there to
    the end of the engine call and the previous-BEV copy; 'Post-processing' only the setup of the post-processor (the decode itself runs between that line and 'Detections'). The callback
    time is therefore reconstructed from the log time stamps: (time of 'Detections' - time of 'Pre-processing') + the pre-processing ms. Log time stamps are wall time even under sim time;
  * ready line 'BEVFormer Node Initialization Complete' (tensorrt) or 'bevformer tt: ready' (tt, DRAFT).

  bevformer_trt_guard.py verdict  --attempt DIR --expect N [--out FILE]        the GUARD (exit 0 accepted, 10 wrong message count, 11 empty after frame 0)
  bevformer_trt_guard.py retries  --run DIR [--out FILE]                       collect DIR/attempts/*/verdict.json into the retry record
  bevformer_trt_guard.py summary  --run DIR [--expect N] [--ready-regex RE] [--json FILE] [--md FILE]
  bevformer_trt_guard.py compare  --a DIR --b DIR [--a-min-score S] [--b-min-score S] [--dist 0.5] [--json FILE] [--md FILE]
  bevformer_trt_guard.py selftest
"""
import argparse
import json
import math
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I does not put the script's directory on sys.path
import bevdet_trt_guard as G  # noqa: E402
import bevformer_smoke_report as SR  # noqa: E402

PERIOD_MS = 500.0


def load_run(d):
    run = G.load_run(d)
    for m in run["msgs"]:
        for o in m["objects"]:
            o["existence"] = o.get("score")
            o["score"] = o.get("cls_prob", 0.0)
    return run


def cmd_verdict(a):
    run = load_run(a.attempt)
    v = G.verdict(run["msgs"], a.expect)
    v["attempt"] = os.path.basename(os.path.normpath(a.attempt))
    log = run["log"]
    v["detected_lines"] = [int(x) for x in re.findall(r"Detections: (\d+)", log)]
    v["node_died_before_end_of_play"] = bool(re.search(r"process has died", log))
    v["missing_transform_warnings"] = len(re.findall(r"Missing world->base_link transform|Transform lookup failed", log))
    txt = json.dumps(v, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    print(txt)
    return v["exit_code"]


def log_walls(log, regex):
    out = []
    for m in re.finditer(r"\[(\d+\.\d+)\] \[tensorrt_bevformer\]: (.*)", log):
        if re.search(regex, m.group(2)):
            out.append(float(m.group(1)))
    return out


def summarize(run, expect, ready_regex):
    s = G.summarize(run, expect, ready_regex="@@never@@")
    log = run["log"]
    # per frame timing from the node's own lines
    fr = SR.frames_from_log(log)
    s["frames_processed_by_node"] = len(fr)
    for key in ("pre_ms", "trt_ms", "inf_ms", "post_ms", "callback_ms"):
        s[key + "_first"] = fr[0].get(key) if fr else None
        s[key + "_after_first"] = G.st([f.get(key) for f in fr[1:]], 1)
    cb = [f["callback_ms"] for f in fr if "callback_ms" in f]
    s["callback_ms_all"] = G.st(cb, 1)
    rate = 1.0
    try:
        rate = float(json.load(open(os.path.join(run["dir"], "replay_meta.json"))).get("rate") or 1.0)
    except (OSError, ValueError):
        pass
    s["replay_rate"] = rate
    s["period_wall_ms"] = PERIOD_MS / rate
    s["callbacks_over_period_500ms"] = sum(1 for x in cb if x > PERIOD_MS)
    s["callbacks_over_wall_period"] = sum(1 for x in cb if x > PERIOD_MS / rate)
    s["first_callback_over_wall_period"] = bool(cb) and cb[0] > PERIOD_MS / rate
    s["callback_over_period_note"] = ("callback_ms from the log time stamps; the period of the 2 Hz bag is 500 ms (wall period 500/rate at replay rate %s); a callback longer than the wall period "
                                      "makes the next set queue behind it (single-threaded executor, ApproximateTime queue)" % rate)
    s["detections_lines"] = [f.get("det") for f in fr]
    for key in ("trt_engine_ms_first", "postprocess_ms_first", "inference_ms_first"):
        s.pop(key, None)
    for key in ("trt_engine_ms_after_first", "postprocess_ms_after_first", "inference_ms_after_first"):
        s.pop(key, None)
    s["detected_lines"] = s["detections_lines"]
    ready = log_walls(log, ready_regex)
    first_img = min((i["t_recv_wall"] for i in run["imgs"]), default=None)
    s["node_ready_wall"] = ready[0] if ready else None
    s["first_image_wall"] = first_img
    s["lead_in_slack_s"] = round(first_img - ready[0], 3) if ready and first_img else None
    active = log_walls(log, r"Image processing pipeline is now active")
    s["image_pipeline_active_wall"] = active[0] if active else None
    s["image_pipeline_slack_s"] = round(first_img - active[0], 3) if active and first_img else None   # how long BEFORE the first image the node subscribed to the images: the lead-in margin
    s["model_build_s"] = None
    s["node_log_errors"] = len(re.findall(r"\[ERROR\]|CUDA|Transform lookup failed|Missing world->base_link", log))
    s["missing_transform_warnings"] = len(re.findall(r"Missing world->base_link transform|Transform lookup failed", log))
    s["camera_data_missing"] = len(re.findall(r"data not available", log))
    return s


def md_summary(s):
    L = ["messages %s (expected %s), frames with boxes %d, objects %d (after frame 0: %d), median per frame %s" % (
        s["messages"], s["expected"], s["frames_with_boxes"], s["objects_total"], s["objects_after_frame0"], s["median_objects_per_frame"]),
        "objects per frame: %s" % s["objects_per_frame"], "labels: %s" % s["labels"],
        "score (classification probability): %s; below 0.2: %d, at least 0.5: %d" % (s["score"], s["score_lt0.2"], s["score_ge0.5"]),
        "frame ids: %s; has_twist true on every object: %s (the node never sets it)" % (s["frame_ids"], s["has_twist_all"]),
        "output period (recv, ms): %s" % s["period_recv_ms"], "input period (stamp, ms): %s" % s["period_stamp_ms"],
        "output delay after the first image of its own set (ms, includes the ApproximateTime hold-back of about one period): %s" % s["output_delay_after_first_image_of_own_set_ms"],
        "output delay after the last image of its own set (ms): %s" % s["output_delay_after_last_image_of_own_set_ms"],
        "node timing lines (ms), first frame then later frames (p50): pre %s then %s; TRT %s then %s; inference %s then %s" % (
            s["pre_ms_first"], s["pre_ms_after_first"].get("p50"), s["trt_ms_first"], s["trt_ms_after_first"].get("p50"), s["inf_ms_first"], s["inf_ms_after_first"].get("p50")),
        "callback time (ms, from log time stamps): first %s, later frames %s; callbacks longer than 500 ms: %d of %d; longer than the wall period %.0f ms (replay rate %s): %d (first callback over it: %s)" % (
            s["callback_ms_first"], s["callback_ms_after_first"], s["callbacks_over_period_500ms"], s["frames_processed_by_node"], s["period_wall_ms"], s["replay_rate"], s["callbacks_over_wall_period"], s["first_callback_over_wall_period"]),
        "frames processed by the node %d; 'Detections: N' lines: %s" % (s["frames_processed_by_node"], s["detections_lines"]),
        "missing-transform warnings %d, 'data not available' %d, node log error-ish lines %d; node ready -> first image at the probe %s s; the node subscribed to the images %s s before the first image (lead-in margin)" % (
            s["missing_transform_warnings"], s["camera_data_missing"], s["node_log_errors"], s["lead_in_slack_s"], s["image_pipeline_slack_s"])]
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


def shift_stats(ra, rb, dist, a_min, b_min, same_label=True):
    """Per paired frame: the median displacement (B minus A, BEV x/y, metres) of the matched objects and the residual centre error after removing it. A common shift of all boxes of a
    frame is what a different reference time of the node (its pose lookup at now() jitters by the clock quantisation of the player, about 11 to 17 m/s * 5 to 10 ms) produces; the
    residual is what is left (detector noise: precision, nondeterministic kernels)."""
    fa = {m["stamp_ns"]: m for m in ra["msgs"]}
    fb = {m["stamp_ns"]: m for m in rb["msgs"]}
    rows, raw, resid = [], [], []
    for sn in sorted(set(fa) & set(fb)):
        A = [o for o in fa[sn]["objects"] if o["score"] >= a_min]
        B = [o for o in fb[sn]["objects"] if o["score"] >= b_min]
        pr = G.match_frame(A, B, dist, same_label)
        if not pr:
            continue
        dx = [B[j]["x"] - A[i]["x"] for i, j in pr]
        dy = [B[j]["y"] - A[i]["y"] for i, j in pr]
        mx, my = statistics.median(dx), statistics.median(dy)
        res = [math.hypot(x - mx, y - my) for x, y in zip(dx, dy)]
        rows.append({"stamp_ns": sn, "matched": len(pr), "median_dx": round(mx, 4), "median_dy": round(my, 4), "median_shift_m": round(math.hypot(mx, my), 4),
                     "residual_p50": round(statistics.median(res), 4), "residual_p95": round(G.pct(res, .95), 4)})
        raw += [math.hypot(x, y) for x, y in zip(dx, dy)]
        resid += res
    return {"per_frame": rows, "centre_err_raw_m": G.st(raw, 4), "centre_err_after_removing_frame_median_shift_m": G.st(resid, 4),
            "median_shift_m_over_frames": G.st([r["median_shift_m"] for r in rows], 4)}


def cmd_compare(a):
    ra, rb = load_run(a.a), load_run(a.b)
    res = G.compare_runs(ra, rb, a.dist, a.a_min_score, a.b_min_score, not a.any_class)
    res["shift_analysis"] = shift_stats(ra, rb, a.dist, a.a_min_score, a.b_min_score, not a.any_class)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    sa = res["shift_analysis"]
    txt = G.md_compare(res) + "\ncommon shift of the frame (median B-A displacement): %s m; centre error raw %s -> after removing it %s" % (
        sa["median_shift_m_over_frames"], sa["centre_err_raw_m"], sa["centre_err_after_removing_frame_median_shift_m"])
    if a.md:
        with open(a.md, "w") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0


def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print("%s %s" % ("PASS" if cond else "FAIL", name))
        ok = ok and cond

    def msg(i, n, base=0, score=0.9):
        objs = [dict(G._obj(1, 0.0, 10.0 + j * 5, 0.0), cls_prob=score - 0.05 * j, has_twist=False) for j in range(n)]
        return {"stamp_ns": base + i * 500_000_000, "n": n, "objects": objs, "t_recv_wall": 100.0 + i * 0.5, "frame_id": "LIDAR_TOP"}

    import tempfile
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "bboxes.jsonl"), "w") as fh:
        for i in range(15):
            fh.write(json.dumps(msg(i, 3)) + "\n")
    run = load_run(d)
    check("score is the classification probability", abs(run["msgs"][0]["objects"][0]["score"] - 0.9) < 1e-12 and run["msgs"][0]["objects"][0]["existence"] == 0.0)
    check("verdict accepts 15 messages with boxes", G.verdict(run["msgs"], 15)["exit_code"] == 0)
    check("verdict rejects an empty run after frame 0", G.verdict([msg(0, 2)] + [msg(i, 0) for i in range(1, 15)], 15)["exit_code"] == 11)
    log = ("[x] [INFO] [100.000] [tensorrt_bevformer]: BEVFormer Node Initialization Complete\n"
           "[x] [INFO] [101.200] [tensorrt_bevformer]: Pre-processing : 200 ms\n[x] [INFO] [101.300] [tensorrt_bevformer]: TRT Engine : 46.1 ms\n"
           "[x] [INFO] [101.330] [tensorrt_bevformer]: Inference : 130 ms\n[x] [INFO] [101.335] [tensorrt_bevformer]: Post-processing : 4 ms\n[x] [INFO] [101.345] [tensorrt_bevformer]: Detections: 3\n"
           "[x] [INFO] [101.700] [tensorrt_bevformer]: Pre-processing : 190 ms\n[x] [INFO] [101.790] [tensorrt_bevformer]: Inference : 120 ms\n[x] [INFO] [101.840] [tensorrt_bevformer]: Detections: 3\n")
    fr = SR.frames_from_log(log)
    check("two frames parsed from the node log", len(fr) == 2 and fr[0]["pre_ms"] == 200 and fr[0]["det"] == 3)
    check("callback time = (Detections - Pre-processing line) + pre ms = 145 + 200", abs(fr[0]["callback_ms"] - 345.0) < 1e-6)
    run["log"] = log
    s = summarize(run, 15, r"BEVFormer Node Initialization Complete")
    check("summary: frames and callback", s["frames_processed_by_node"] == 2 and s["callbacks_over_period_500ms"] == 0 and abs(s["callback_ms_all"]["max"] - 345.0) < 1.0)
    check("summary: ready time found", s["node_ready_wall"] == 100.0)
    a_, b_ = load_run(d), load_run(d)
    r = G.compare_runs(a_, b_)
    check("compare: identical runs", r["identical_all_frames"])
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
    p.add_argument("--ready-regex", default=r"BEVFormer Node Initialization Complete")
    p.add_argument("--json")
    p.add_argument("--md")
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--a-min-score", type=float, default=0.0)
    p.add_argument("--b-min-score", type=float, default=0.0)
    p.add_argument("--dist", type=float, default=0.5)
    p.add_argument("--any-class", action="store_true")
    p.add_argument("--json")
    p.add_argument("--md")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    return {"verdict": cmd_verdict, "retries": G.cmd_retries, "summary": cmd_summary, "compare": cmd_compare, "selftest": lambda _: selftest()}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
