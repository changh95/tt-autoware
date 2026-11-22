#!/usr/bin/env python3
"""bevformer_jpeg_sensitivity.py - the chip-free JPEG sensitivity (and the ref_time sensitivity) of the BEVFormer detections (Phase 3d, docs/phase3/bevformer-design.md 4.1 and 10.3,
docs/phase3/bevformer-reference.md). The BEVFormer twin of bevdet_jpeg_sensitivity.py.

The deployment pass of the TT backend sends JPEG q95 (the node's cv::imencode of the 1600x900 frame); the accuracy pass sends lossless pixels. BEVFormer reads every pixel (resize x0.8 of the whole image) and
its temporal BEV history is recurrent over the whole sequence, so a small pixel difference of frame k reaches every later frame. This tool measures what JPEG does to the DETECTIONS with the package's own fp32
CPU reference: reference(JPEG-decoded pixels) against reference(lossless pixels), per quality, on both bags, with the matching of compare_detections.py through compare_bevformer.py (profile bevformer). It
also measures the sensitivity of the reference to the one modelled input, ref_time (--latency variants): the same lossless frames with the delay between the release of a set and the node's now() moved by
-3 ms (0.000 s) and +7 ms (0.010 s) from the default 0.003 s (the delays fitted to the TensorRT node's boxes span 0.5 to 12 ms on bag 019 and -1.5 to 6 ms on bag 090, i.e. -4.5 to +9 ms from the default; the two test points are
asymmetric because a slower delivery than modelled is likelier than a faster one). No chip, no GPU. HEAVY: about 3.3 minutes per variant on this host (10.5 s per frame, 15 frames); the `run` command waits for
$TTAW_HOME/tmp/HOLD_HEAVY to disappear.

  source scripts/env.sh
  python3 scripts/autoware/bevformer_jpeg_sensitivity.py run     --out $TTAW_HOME/logs/phase3d/ref [--seqs 019 090] [--qualities 90 95 100] [--threads 16] [--latency-variants] [--force]
  python3 scripts/autoware/bevformer_jpeg_sensitivity.py analyze --out $TTAW_HOME/logs/phase3d/ref [--seqs 019 090]
  python3 scripts/autoware/bevformer_jpeg_sensitivity.py floors  --trt-root $TTAW_HOME/logs/phase3d/trt_prep --ref-root $TTAW_HOME/logs/phase3d/ref --out $TTAW_HOME/logs/phase3d/floors [--seqs 019 090] [--dry-run]
  python3 scripts/autoware/bevformer_jpeg_sensitivity.py --selftest

`run` starts one container per variant from the pulled TT image (NO --device, never) with ref_bevformer_cpu.py, for every sequence: lossless, lossless_r2 (the same run again: the determinism of the instrument),
jpeg_q<Q> for every quality, and with --latency-variants lossless_lat0000 and lossless_lat0100. Layout: <out>/<seq>/<variant>/detections_run.json (+ s0.2/, detections_ext.json, ref_run_info.json).
`floors` runs bevformer_compare.sh (an Autoware container, no GPU) once per sequence over the TensorRT cells of lane A (bevformer_trt_prep.sh: <root>/p<seq>_<fp32|fp16>_t<0.1|0.2>_r<1|2>) and the reference runs of `run`:
the repeat floors B32 r2 against r1 and B16 r2 against r1 (TensorRT against itself), the reference (model ref_time) and the reference with the per-output ref_times fitted from B32 run 1 (`reffit`: run `ref_bevformer_cpu.py --fit-ref-time` and `run --fit-ref-times-dir` first) against B32, its repeat and B16,
B16 against B32, the JPEG q95 references against B32 and, at the node's default threshold 0.2, the cut references (s0.2/) against the 0.2 cells. Output <out>/<seq>/<set>/compare.{json,md} and <out>/floors.{json,md}. It states numbers; it proposes no criterion.
`analyze` (host python, stdlib; imports compare_bevformer) writes <out>/jpeg_sensitivity.json and .md: per variant against lossless, band ge0.2 at 0.5 m and 1.0 m by the model card's rule, the strict
variant, the matched-pair errors, the common displacement, and the split output 0 (no history) versus outputs 1 and later.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = "tt-model/bevformer-p150:1d6a797b9128"
SEQS = ("019", "090")
KEYFRAME_STEP = 5            # the bags carry key frames 0, 5, ..., 75 of the 10 Hz sequence (2 Hz)
EXPECT_OUTPUTS = 15          # 16 key frames, the node publishes 15 sets (ApproximateTime holds the newest back)
LATENCIES = (("lossless_lat0000", 0.0), ("lossless_lat0100", 0.0100))      # the default delay 0.003 s moved by -3 and +7 ms (a node whose delivery is slower than modelled is likelier than a faster one)


def home():
    h = os.environ.get("TTAW_HOME")
    if not h:
        raise SystemExit("TTAW_HOME is not set: source scripts/env.sh first")
    return h


def variants(qualities, latency=False, fit=False):
    """(name, transport, ref latency or None, uses the fitted per-output ref_times)"""
    v = [("lossless", "lossless", None, False), ("lossless_r2", "lossless", None, False)] + [("jpeg_q%d" % q, "jpeg:%d" % q, None, False) for q in qualities]
    if latency:
        v += [(n, "lossless", s, False) for n, s in LATENCIES]
    if fit:
        v += [("lossless_fit", "lossless", None, True), ("jpeg_q95_fit", "jpeg:95", None, True)]
    return v


def docker_ok():
    p = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True)
    if p.returncode != 0 or int(p.stdout.strip().split(".")[0] or 0) < 25:
        raise SystemExit("the real Docker (>= 25) is not reachable (source scripts/env.sh): %s" % (p.stdout + p.stderr).strip())


def wait_for_release(poll_s=120):
    flag = os.path.join(home(), "tmp", "HOLD_HEAVY")
    while os.path.exists(flag):
        print("[run] %s exists: heavy work waits (%d s)" % (flag, poll_s), flush=True)
        time.sleep(poll_s)


def run_one(seq, name, transport, latency, fit_dir, out, threads, force, image, bag_tpl, wait=True):
    d = os.path.join(out, seq, name)
    if os.path.isfile(os.path.join(d, "detections_run.json")) and not force:
        print("[run] %s/%s exists, skipped (--force to redo)" % (seq, name))
        return d
    if wait:
        wait_for_release()
    os.makedirs(d, exist_ok=True)
    bag = os.path.join(home(), "data", "bags", bag_tpl % seq)
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    cmd = ["docker", "run", "--rm", "--user", "0:0", "--entrypoint", "python3", "-e", "PYTHONPATH=/opt/tt-metal", "-e", "OMP_NUM_THREADS=%d" % threads, "-e", "TTAW_IMAGE_TAG=%s" % image,
           "-v", "%s:/ttaw_in:ro" % bag, "-v", "%s:/ttaw_scripts:ro" % HERE, "-v", "%s:/ttaw_hf:ro" % hub, "-v", "%s:/ttaw_out" % d, image,
           "/ttaw_scripts/ref_bevformer_cpu.py", "--bag", "/ttaw_in", "--out", "/ttaw_out", "--transport", transport, "--threads", str(threads), "--label", name]
    if latency is not None:
        cmd += ["--ref-latency-s", str(latency)]
    if fit_dir:
        rt = os.path.join(fit_dir, seq)
        if not os.path.isfile(os.path.join(rt, "ref_times.json")):
            raise SystemExit("no %s: run ref_bevformer_cpu.py --fit-ref-time first" % os.path.join(rt, "ref_times.json"))
        i = cmd.index(image)
        cmd[i:i] = ["-v", "%s:/ttaw_rt:ro" % rt]
        cmd += ["--ref-times", "/ttaw_rt/ref_times.json"]
    assert "--device" not in cmd
    t0 = time.time()
    print("[run] %s/%s: %s%s" % (seq, name, transport, "" if latency is None else " ref-latency %g" % latency), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    open(os.path.join(d, "console.txt"), "w").write(p.stdout + p.stderr)
    if p.returncode != 0:
        print(p.stdout[-2000:] + p.stderr[-2000:])
        raise SystemExit("reference run %s/%s failed (rc %d)" % (seq, name, p.returncode))
    print("      done in %.0f s: %s" % (time.time() - t0, p.stdout.strip().splitlines()[-1]), flush=True)
    return d


def cmp_cfg(cb):
    return {"dists": cb.cd.DEFAULT_DISTS, "ious": cb.cd.DEFAULT_IOUS, "primary_dist": 0.5, "primary_iou": 0.5, "topic": "run files", "extras": set(cb.PROFILE["extras"]),
            "frame_step": KEYFRAME_STEP, "expect_frames": EXPECT_OUTPUTS, "frame0_ns": None}


def analyze(out, seqs):
    sys.path.insert(0, HERE)
    import compare_bevformer as cb
    cd = cb.cd
    res = {"tool": "bevformer_jpeg_sensitivity.py", "image": IMAGE, "criterion": "band ge0.2, class aware", "sequences": {}}
    with cb.installed():
        cd.use_profile(cb.PROFILE_NAME)
        for seq in seqs:
            base = cd.read_run("lossless", os.path.join(out, seq, "lossless"))
            names = sorted(n for n in os.listdir(os.path.join(out, seq)) if os.path.isfile(os.path.join(out, seq, n, "detections_run.json")) and n != "lossless")
            info = {"lossless": run_info(os.path.join(out, seq, "lossless"))}
            entry = {"runs": info, "vs_lossless": {}}
            for n in names:
                run = cd.read_run(n, os.path.join(out, seq, n))
                c, _rows = cd.compare_pair(base, run, cmp_cfg(cb))
                entry["vs_lossless"][n] = digest(c)
                info[n] = run_info(os.path.join(out, seq, n))
            res["sequences"][seq] = entry
    json.dump(res, open(os.path.join(out, "jpeg_sensitivity.json"), "w"), indent=1)
    md = render(res)
    open(os.path.join(out, "jpeg_sensitivity.md"), "w").write(md)
    print(md)
    return res


def run_info(d):
    p = os.path.join(d, "ref_run_info.json")
    if not os.path.isfile(p):
        return {}
    j = json.load(open(p))
    return {k: j.get(k) for k in ("transport", "frames_run", "total_wall_s", "total_cpu_s", "model_load_s", "threads", "torch", "weights_sha256", "ref_latency_s", "device_nodes_visible")}


def digest(c):
    """The numbers of one comparison that this tool reports (everything else stays in the compare JSON, which is not written here)."""
    crit = c["errors_matched_pairs_ge0.2"]
    card = c["card_rule_by_distance_m"]
    strict = c["strict_both_cut_at_0.2_by_distance_m"]
    b = c["bevformer"]
    return {"frames_paired": c["frames"]["paired"], "objects_a": c["objects"]["a_total"], "objects_b": c["objects"]["b_total"],
            "card_rule": {d: {k: card[d][k] for k in ("n_a", "recall", "n_b", "precision", "score_err_p95", "score_err_max")} for d in ("0.5", "1")},
            "strict": {d: strict[d] for d in ("0.5", "1")},
            "match_ge0.5": {d: {k: c["match_by_distance_m"][d]["ge0.5"][k] for k in ("n_a", "recall", "n_b", "precision")} for d in ("0.5", "1")},
            "errors_ge0.2": {k: crit.get(k, {}) for k in ("center_bev_m", "yaw_rad", "length_rel", "width_rel", "height_rel", "score")},
            "class_agreement": c["class_agreement_at_primary_dist"]["agreement"], "velocity_error_mps": b["velocity_error_mps"][c["criterion_band"]],
            "output_0": b["output_0_alone_no_history"], "outputs_1_and_later": b["outputs_1_and_later_history"], "common_displacement": b["common_displacement_b_minus_a_m"],
            "rows": [{k: r.get(k) for k in ("index", "n_a_crit", "n_b_crit", "recall@0.5", "precision@0.5", "recall@1", "precision@1", "dx_median", "dy_median")} for r in b["rows"]], "complete": b.get("complete")}


def f(x, nd=4):
    return "-" if x is None else ("%." + str(nd) + "f") % x


def render(res):
    L = ["# BEVFormer JPEG and ref_time sensitivity, chip-free (the fp32 CPU reference on variant inputs against the same reference on lossless pixels)", "",
         "Band ge0.2, class aware, the model card's rule at 0.5 m (primary) and 1.0 m; the runs are made at the decode threshold 0.1 so a box that crosses 0.2 still has a partner. Reference = A (lossless), variant = B. "
         "The history is recurrent: output 0 has none, so its row is the per-frame numerics alone.", ""]
    for seq, e in res["sequences"].items():
        L += ["## PandaSet %s" % seq, "", "| variant | recall 0.5 m | precision 0.5 m | recall 1.0 m | precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p95 / max m | yaw err p95 rad | size err p95 (w / l / h) | "
              "velocity err p95 m/s | class agreement | common shift dx / dy m | CPU s |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for n, d in e["vs_lossless"].items():
            c5, c1, st = d["card_rule"]["0.5"], d["card_rule"]["1"], d["strict"]["0.5"]
            er = d["errors_ge0.2"]
            cdp = d["common_displacement"]
            L.append("| %s | %s | %s | %s | %s | %s / %s | %s / %s | %s / %s | %s | %s / %s / %s | %s | %s | %s / %s | %s |" % (
                n, f(c5["recall"]), f(c5["precision"]), f(c1["recall"]), f(c1["precision"]), f(st["recall"]), f(st["precision"]), f(c5["score_err_p95"]), f(c5["score_err_max"]),
                f((er["center_bev_m"] or {}).get("p95")), f((er["center_bev_m"] or {}).get("max")), f((er["yaw_rad"] or {}).get("p95")), f((er["length_rel"] or {}).get("p95")), f((er["width_rel"] or {}).get("p95")),
                f((er["height_rel"] or {}).get("p95")), f((d["velocity_error_mps"] or {}).get("p95")), f(d["class_agreement"]), f(cdp["dx_median_of_frame_medians"]), f(cdp["dy_median_of_frame_medians"]),
                f((e["runs"].get(n) or {}).get("total_cpu_s"), 0)))
        L += ["", "Band ge0.5 (the confident objects):", "", "| variant | A >= 0.5 | recall 0.5 m | precision 0.5 m | recall 1.0 m | precision 1.0 m |", "| --- | --- | --- | --- | --- | --- |"]
        for n, d in e["vs_lossless"].items():
            g5, g1 = d["match_ge0.5"]["0.5"], d["match_ge0.5"]["1"]
            L.append("| %s | %d | %s | %s | %s | %s |" % (n, g5["n_a"], f(g5["recall"]), f(g5["precision"]), f(g1["recall"]), f(g1["precision"])))
        L += ["", "Objects in the paired frames (A = lossless, per variant B): " + "; ".join("%s: %d / %d" % (n, d["objects_a"], d["objects_b"]) for n, d in e["vs_lossless"].items()), "",
              "Output 0 (no history) versus outputs 1 and later (history), recall / precision at 0.5 m of the criterion band:", "", "| variant | output 0 | outputs 1 and later |", "| --- | --- | --- |"]
        for n, d in e["vs_lossless"].items():
            L.append("| %s | %s / %s | %s / %s |" % (n, f(d["output_0"]["recall"]), f(d["output_0"]["precision"]), f(d["outputs_1_and_later"]["recall"]), f(d["outputs_1_and_later"]["precision"])))
        L += ["", "Recall at 0.5 m by output index (the history is recurrent: look for a fall from output 1 on):", ""]
        names = list(e["vs_lossless"])
        L += ["| index | " + " | ".join(names) + " |", "| --- | " + " | ".join("---" for _ in names) + " |"]
        idxs = sorted({r["index"] for d in e["vs_lossless"].values() for r in d["rows"] if r["index"] is not None})
        for i in idxs:
            cells = []
            for n in names:
                row = next((r for r in e["vs_lossless"][n]["rows"] if r["index"] == i), None)
                cells.append("-" if row is None else "%s / %s" % (f(row["recall@0.5"], 3), f(row["precision@0.5"], 3)))
            L.append("| %d | %s |" % (i, " | ".join(cells)))
        L.append("")
    return "\n".join(L) + "\n"


FLOOR_SETS = (
    # (set name, threshold of the TensorRT cells, [(label, kind, path template)], [pairs B:A:KIND])
    ("t0.1", "0.1", [("b32", "trt:fp32_t0.1_r1"), ("b32r", "trt:fp32_t0.1_r2"), ("b16", "trt:fp16_t0.1_r1"), ("b16r", "trt:fp16_t0.1_r2"), ("ref", "ref:lossless"), ("refj95", "ref:jpeg_q95"),
                     ("reffit", "ref:lossless_fit"), ("reffitj95", "ref:jpeg_q95_fit")],
     ["b32r:b32:noise", "b16r:b16:noise", "ref:b32:cross", "b16:b32:cross", "ref:b16:cross", "refj95:b32:cross", "ref:b32r:cross", "reffit:b32:cross", "reffit:b32r:cross", "reffit:b16:cross", "reffitj95:b32:cross",
      "reffitj95:b32r:cross"]),
    ("t0.2", "0.2", [("b32", "trt:fp32_t0.2_r1"), ("b32r", "trt:fp32_t0.2_r2"), ("b16", "trt:fp16_t0.2_r1"), ("b16r", "trt:fp16_t0.2_r2"), ("ref", "ref:lossless/s0.2"), ("refj95", "ref:jpeg_q95/s0.2"),
                     ("reffit", "ref:lossless_fit/s0.2"), ("reffitj95", "ref:jpeg_q95_fit/s0.2")],
     ["b32r:b32:noise", "b16r:b16:noise", "ref:b32:cross", "b16:b32:cross", "ref:b16:cross", "refj95:b32:cross", "reffit:b32:cross", "reffit:b32r:cross", "reffitj95:b32:cross"]),
)


def floors(a):
    """Run the comparisons of the floors (see the module docstring) and write floors.json / floors.md."""
    results = {"tool": "bevformer_jpeg_sensitivity.py floors", "trt_root": a.trt_root, "ref_root": a.ref_root, "sequences": {}}
    for seq in a.seqs:
        for name, _thr, runs, pairs in FLOOR_SETS:
            cmd = [os.path.join(HERE, "bevformer_compare.sh"), "--out", os.path.join(a.out, seq, name), "--name", "ttaw-p3d-floors-%s-%s" % (seq, name.replace(".", ""))]
            missing = []
            for label, spec in runs:
                kind, rest = spec.split(":", 1)
                path = os.path.join(a.trt_root if kind == "trt" else os.path.join(a.ref_root, seq), "p%s_%s" % (seq, rest) if kind == "trt" else rest)
                if not os.path.isdir(path):
                    missing.append(path)
                    continue
                cmd += ["--run", "%s=%s" % (label, path)]
            have = {r.split("=")[0] for r in cmd if "=" in r and not r.startswith("--")}
            use_pairs = [p for p in pairs if p.split(":")[0] in have and p.split(":")[1] in have]
            for p in use_pairs:
                cmd += ["--pair", p]
            entry = {"missing_runs": missing, "pairs": use_pairs, "command": cmd}
            results["sequences"].setdefault(seq, {})[name] = entry
            if len([1 for r in cmd if r == "--run"]) < 2 or not use_pairs:
                entry["status"] = "not run: fewer than two runs exist"
                continue
            if a.dry_run:
                print(" ".join(cmd))
                entry["status"] = "dry run"
                continue
            if os.path.exists(os.path.join(a.out, seq, name, "compare.json")) and not a.force:
                entry["status"] = "exists"
            else:
                p = subprocess.run(cmd, capture_output=True, text=True)
                os.makedirs(os.path.join(a.out, seq, name), exist_ok=True)
                open(os.path.join(a.out, seq, name, "console.txt"), "w").write(p.stdout + p.stderr)
                entry["status"] = "rc %d" % p.returncode
                if p.returncode != 0:
                    continue
            entry["compare"] = [digest_floor(c) for c in json.load(open(os.path.join(a.out, seq, name, "compare.json")))["comparisons"]]
    if not a.dry_run:
        os.makedirs(a.out, exist_ok=True)
        json.dump(results, open(os.path.join(a.out, "floors.json"), "w"), indent=1)
        md = render_floors(results)
        open(os.path.join(a.out, "floors.md"), "w").write(md)
        print(md)
    return 0


def digest_floor(c):
    b = c["bevformer"]
    card = c["card_rule_by_distance_m"]
    er = c["errors_matched_pairs_ge0.2"]
    return {"name": c["name"], "kind": c["kind"], "frames_paired": c["frames"]["paired"], "complete": b.get("complete"), "a_only": c["frames"]["a_only"], "b_only": c["frames"]["b_only"],
            "objects_a": c["objects"]["a_total"], "objects_b": c["objects"]["b_total"], "card_rule": {d: {k: card[d][k] for k in ("n_a", "recall", "n_b", "precision", "score_err_p95", "score_err_max")} for d in ("0.5", "1")},
            "strict_0.5": c["strict_both_cut_at_0.2_by_distance_m"]["0.5"], "class_agreement": c["class_agreement_at_primary_dist"]["agreement"],
            "errors_ge0.2": {k: er.get(k, {}) for k in ("center_bev_m", "yaw_rad", "length_rel", "width_rel", "height_rel", "score")}, "velocity_error_mps": b["velocity_error_mps"][c["criterion_band"]],
            "output_0": b["output_0_alone_no_history"], "outputs_1_and_later": b["outputs_1_and_later_history"], "common_displacement": b["common_displacement_b_minus_a_m"], "verdicts": b["verdicts"],
            "format_identical": c["format"]["strict_identical"]}


def render_floors(res):
    L = ["# BEVFormer floors: reference and TensorRT baselines against each other (numbers only: no criterion is proposed here)", "",
         "A = the baseline of each pair, B = compared against it. Band ge0.2 (score by the object's own run), class aware, the card's rule at 0.5 m (primary) and 1.0 m. b32 / b16 = the stock node on the "
         "reconstructed ONNX, fp32 / fp16 engine (lane A, run 1; r2 = the repeat); ref = the fp32 CPU reference (lossless pixels); refj95 = the same on JPEG q95 pixels.", ""]
    for seq, sets in res["sequences"].items():
        for name, e in sets.items():
            L += ["## PandaSet %s, node score threshold %s" % (seq, name[1:]), ""]
            if e.get("missing_runs"):
                L += ["Missing runs: " + ", ".join("`%s`" % m for m in e["missing_runs"]), ""]
            if "compare" not in e:
                L += ["Status: %s" % e.get("status"), ""]
                continue
            L += ["| pair | kind | frames | recall / precision 0.5 m | recall / precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p50 / p95 / max m | yaw err p95 rad | velocity err p95 m/s | "
                  "class agreement | common shift dx / dy m | output 0 recall / precision | outputs 1+ recall / precision |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for d in e["compare"]:
                c5, c1, st, er, cdp = d["card_rule"]["0.5"], d["card_rule"]["1"], d["strict_0.5"], d["errors_ge0.2"], d["common_displacement"]
                cb_ = er.get("center_bev_m") or {}
                L.append("| %s | %s | %d%s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s / %s | %s | %s | %s | %s / %s | %s / %s | %s / %s |" % (
                    d["name"], d["kind"], d["frames_paired"], "" if d["complete"] else " (INCOMPLETE)", f(c5["recall"]), f(c5["precision"]), f(c1["recall"]), f(c1["precision"]), f(st["recall"]), f(st["precision"]),
                    f(c5["score_err_p95"]), f(c5["score_err_max"]), f(cb_.get("p50")), f(cb_.get("p95")), f(cb_.get("max")), f((er.get("yaw_rad") or {}).get("p95")), f((d["velocity_error_mps"] or {}).get("p95")),
                    f(d["class_agreement"]), f(cdp["dx_median_of_frame_medians"]), f(cdp["dy_median_of_frame_medians"]), f(d["output_0"]["recall"]), f(d["output_0"]["precision"]),
                    f(d["outputs_1_and_later"]["recall"]), f(d["outputs_1_and_later"]["precision"])))
            L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    fl = sub.add_parser("floors")
    fl.add_argument("--trt-root", required=True)
    fl.add_argument("--ref-root", required=True)
    fl.add_argument("--out", required=True)
    fl.add_argument("--seqs", nargs="+", default=list(SEQS))
    fl.add_argument("--dry-run", action="store_true")
    fl.add_argument("--force", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--seqs", nargs="+", default=list(SEQS))
    r.add_argument("--qualities", nargs="+", type=int, default=[90, 95, 100])
    r.add_argument("--threads", type=int, default=16)
    r.add_argument("--latency-variants", action="store_true")
    r.add_argument("--fit-ref-times-dir", default=None, help="directory with <seq>/ref_times.json (ref_bevformer_cpu.py --fit-ref-time): adds the variants lossless_fit and jpeg_q95_fit")
    r.add_argument("--force", action="store_true")
    r.add_argument("--image", default=IMAGE)
    r.add_argument("--bag-template", default="pandaset_%s_bevformer", help="directory name under $TTAW_HOME/data/bags with %%s = the sequence")
    r.add_argument("--no-wait", action="store_true", help="do not wait for HOLD_HEAVY (never use while the measurement session runs)")
    an = sub.add_parser("analyze")
    an.add_argument("--out", required=True)
    an.add_argument("--seqs", nargs="+", default=list(SEQS))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.cmd == "run":
        docker_ok()
        for seq in a.seqs:
            for name, tr, lat, fit in variants(a.qualities, a.latency_variants, bool(a.fit_ref_times_dir)):
                run_one(seq, name, tr, lat, a.fit_ref_times_dir if fit else None, a.out, a.threads, a.force, a.image, a.bag_template, wait=not a.no_wait)
        analyze(a.out, a.seqs)
        return 0
    if a.cmd == "analyze":
        analyze(a.out, a.seqs)
        return 0
    if a.cmd == "floors":
        return floors(a)
    ap.error("a command (run | analyze) or --selftest is required")


def selftest():
    """Synthetic run files: a 'lossless' run and perturbed 'jpeg' and 'latency' runs, the analysis end to end (no docker, no torch)."""
    import copy
    import random
    import tempfile
    sys.path.insert(0, HERE)
    import compare_bevformer as cb
    cd = cb.cd
    fails = []
    rng = random.Random(5)
    t0 = 1_557_540_817_350_000_000
    frames = []
    for k in range(EXPECT_OUTPUTS):
        objs = [cd.Obj(score=0.1 + 0.8 * rng.random(), label=rng.choice((1, 1, 2, 7)), x=rng.uniform(-50, 50), y=rng.uniform(-50, 50), z=0.7, yaw=rng.uniform(-3, 3), length=1.9, width=4.5, height=1.6,
                       n_cls=1, cls_prob=0.5, has_twist=False, lin=(rng.uniform(-3, 3), rng.uniform(-3, 3), 0.0)) for _ in range(40)]
        for o in objs:
            o.cls_prob = o.score
        frames.append(cd.Frame(t0 + k * 500_100_000, None, "LIDAR_TOP", objs))
    with tempfile.TemporaryDirectory() as td:
        for name, sig, dx in (("lossless", 0.0, 0.0), ("lossless_r2", 0.0, 0.0), ("jpeg_q95", 0.05, 0.0), ("lossless_lat0335", 0.0, 0.1)):
            run = cd.RunData(name, "synthetic")
            run.type_str = "autoware_perception_msgs/msg/DetectedObjects"
            r = random.Random(1)
            for f_ in frames:
                run.frames.append(cd.Frame(f_.stamp, None, "LIDAR_TOP", [_perturb(o, r, sig, dx, copy) for o in f_.objs]))
            cd.write_run_file(run, os.path.join(td, "019", name), meta={"transport": name})
        res = analyze(td, ["019"])
        e = res["sequences"]["019"]["vs_lossless"]
        fails += [] if e["lossless_r2"]["card_rule"]["0.5"]["recall"] == 1.0 and e["lossless_r2"]["card_rule"]["0.5"]["precision"] == 1.0 else ["identical runs must agree 1.0"]
        fails += [] if e["jpeg_q95"]["card_rule"]["0.5"]["recall"] == 1.0 and e["jpeg_q95"]["errors_ge0.2"]["center_bev_m"]["p95"] > 0 else ["a 5 cm perturbation matches at 0.5 m with a non-zero centre error"]
        fails += [] if e["jpeg_q95"]["complete"] is True and e["jpeg_q95"]["frames_paired"] == EXPECT_OUTPUTS else ["15 outputs expected and paired"]
        fails += [] if abs(e["lossless_lat0335"]["common_displacement"]["dx_median_of_frame_medians"] - 0.1) < 1e-6 else ["a 0.1 m common shift must show as dx 0.1"]
        fails += [] if os.path.isfile(os.path.join(td, "jpeg_sensitivity.md")) else ["md written"]
        fails += [] if cb.cd.obj_from_msg is cb.cd.obj_from_msg and "bevformer" not in cd.PROFILES else ["the profile must be uninstalled again"]
    print("selftest: %s" % ("PASS" if not fails else "FAIL " + "; ".join(fails)))
    return 0 if not fails else 1


def _perturb(o, r, sig, dx, copy):
    import compare_bevformer as cb
    p = cb.bf_obj(o)
    if sig:
        p.x += r.gauss(0, sig)
        p.y += r.gauss(0, sig)
        p.score = p.cls_prob = min(1.0, max(0.05, o.score + r.gauss(0, 0.004)))
    p.x += dx
    return p


if __name__ == "__main__":
    sys.exit(main())
