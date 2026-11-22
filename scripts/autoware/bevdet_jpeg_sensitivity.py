#!/usr/bin/env python3
"""bevdet_jpeg_sensitivity.py - the chip-free JPEG sensitivity of the BEVDet detections (Phase 3c, docs/phase3/bevdet-design.md 8.6, docs/phase3/bevdet-reference.md).

The deployment pass of the TT backend sends JPEG q95 (the node's cv::imencode of the 1600x900 frame); the accuracy pass sends lossless pixels. The network reads single pixels (nearest
sampling), so JPEG is not harmless (design 4.1: at q95 56 % of the samples the network reads change, mean 0.86/255). This tool measures what that does to the DETECTIONS with the package's own
fp32 CPU reference: reference(JPEG-decoded pixels) against reference(lossless pixels), per quality, on both bags, with the matching of compare_detections.py (profile bevdet). No chip, no GPU.

  source scripts/env.sh
  python3 scripts/autoware/bevdet_jpeg_sensitivity.py run     --out $TTAW_HOME/logs/phase3c/ref [--seqs 019 090] [--qualities 90 95 100] [--threads 8] [--no-blank] [--force]
  python3 scripts/autoware/bevdet_jpeg_sensitivity.py analyze --out $TTAW_HOME/logs/phase3c/ref [--seqs 019 090]
  python3 scripts/autoware/bevdet_jpeg_sensitivity.py --selftest

`run` starts one container per variant from the pulled TT image (NO --device, never) with ref_bevdet_cpu.py, for every sequence: lossless, lossless_r2 (the same run again: the determinism of the
instrument), jpeg_q<Q> for every quality, jpeg_q95_blank (rows 0..315 zeroed, the unread rows: the tail-fix option, D3) and jpeg_q95_blank16 (rows 0..303: MCU aligned, so the decoded pixels of the rows the network reads stay identical to jpeg_q95). Layout: <out>/<seq>/<variant>/detections_run.json (+ s0.2/ and ref_run_info.json).
`analyze` (host python, stdlib; imports compare_detections) writes <out>/jpeg_sensitivity.json and .md: per variant against lossless, band ge0.2 at 0.5 m and 1.0 m by the model card's rule, the
strict variant, the matched-pair errors, and the ring-filling split (first 8 outputs versus the rest).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = "tt-model/bevdet-p150:ab6668853281"
SEQS = ("019", "090")
KEYFRAME_STEP = 5            # the bags carry key frames 0, 5, ..., 75 of the 10 Hz sequence
EXPECT_OUTPUTS = 15          # 16 key frames, the node publishes 15 sets (ApproximateTime holds the newest back)


def home():
    h = os.environ.get("TTAW_HOME")
    if not h:
        raise SystemExit("TTAW_HOME is not set: source scripts/env.sh first")
    return h


def variants(qualities, blank=True):
    v = [("lossless", "lossless"), ("lossless_r2", "lossless")] + [("jpeg_q%d" % q, "jpeg:%d" % q) for q in qualities]
    if blank:
        v += [("jpeg_q95_blank", "jpeg:95:blank"), ("jpeg_q95_blank16", "jpeg:95:blank16")]
    return v


def docker_ok():
    p = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True)
    if p.returncode != 0 or int(p.stdout.strip().split(".")[0] or 0) < 25:
        raise SystemExit("the real Docker (>= 25) is not reachable (source scripts/env.sh): %s" % (p.stdout + p.stderr).strip())


def run_one(seq, name, transport, out, threads, force, image=IMAGE):
    d = os.path.join(out, seq, name)
    if os.path.isfile(os.path.join(d, "detections_run.json")) and not force:
        print("[run] %s/%s exists, skipped (--force to redo)" % (seq, name))
        return d
    os.makedirs(d, exist_ok=True)
    bag = os.path.join(home(), "data", "bags", "pandaset_%s_bevdet" % seq)
    models = os.path.join(os.environ.get("AUTOWARE_DATA", os.path.expanduser("~/autoware_data")), "ml_models", "tensorrt_bevdet")
    cmd = ["docker", "run", "--rm", "--user", "0:0", "--entrypoint", "python3", "-e", "PYTHONPATH=/opt/tt-metal", "-e", "OMP_NUM_THREADS=%d" % threads, "-e", "TTAW_IMAGE_TAG=%s" % image,
           "-v", "%s:/ttaw_in:ro" % bag, "-v", "%s:/ttaw_scripts:ro" % HERE, "-v", "%s:/ttaw_models:ro" % models, "-v", "%s:/ttaw_out" % d, image,
           "/ttaw_scripts/ref_bevdet_cpu.py", "--bag", "/ttaw_in", "--out", "/ttaw_out", "--transport", transport, "--threads", str(threads), "--label", name]
    assert "--device" not in cmd
    t0 = time.time()
    print("[run] %s/%s: %s" % (seq, name, transport), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    open(os.path.join(d, "console.txt"), "w").write(p.stdout + p.stderr)
    if p.returncode != 0:
        print(p.stdout[-2000:] + p.stderr[-2000:])
        raise SystemExit("reference run %s/%s failed (rc %d)" % (seq, name, p.returncode))
    print("      done in %.0f s: %s" % (time.time() - t0, p.stdout.strip().splitlines()[-1]), flush=True)
    return d


def cmp_cfg(cd):
    return {"dists": cd.DEFAULT_DISTS, "ious": cd.DEFAULT_IOUS, "primary_dist": 0.5, "primary_iou": 0.5, "topic": "run files",
            "extras": set(cd.PROFILES["bevdet"]["extras"]), "frame_step": KEYFRAME_STEP, "expect_frames": EXPECT_OUTPUTS}


def analyze(out, seqs, qualities=None):
    sys.path.insert(0, HERE)
    import compare_detections as cd
    cd.use_profile("bevdet")
    res = {"tool": "bevdet_jpeg_sensitivity.py", "image": IMAGE, "criterion": "band ge0.2, class aware", "sequences": {}}
    for seq in seqs:
        base = cd.read_run("lossless", os.path.join(out, seq, "lossless"))
        names = sorted(n for n in os.listdir(os.path.join(out, seq)) if os.path.isfile(os.path.join(out, seq, n, "detections_run.json")) and n != "lossless")
        info = {"lossless": run_info(os.path.join(out, seq, "lossless"))}
        entry = {"runs": info, "vs_lossless": {}}
        runs = {}
        for n in names:
            runs[n] = cd.read_run(n, os.path.join(out, seq, n))
            c, _rows = cd.compare_pair(base, runs[n], cmp_cfg(cd))
            entry["vs_lossless"][n] = digest(c)
            info[n] = run_info(os.path.join(out, seq, n))
        entry["blank_vs_plain_q95"] = {}
        for n in ("jpeg_q95_blank", "jpeg_q95_blank16"):
            if n in runs and "jpeg_q95" in runs:
                c, _rows = cd.compare_pair(runs["jpeg_q95"], runs[n], cmp_cfg(cd))
                entry["blank_vs_plain_q95"][n] = digest(c)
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
    return {k: j.get(k) for k in ("transport", "frames_run", "total_wall_s", "total_cpu_s", "model_load_s", "threads", "torch", "onnx_sha256", "device_nodes_visible")}


def digest(c):
    """The numbers of one comparison that this tool reports (everything else stays in the compare_detections JSON, which is not written here)."""
    crit = c["errors_matched_pairs_ge0.2"]
    card = c["card_rule_by_distance_m"]
    strict = c["strict_both_cut_at_0.2_by_distance_m"]
    pf = c["per_frame"]
    return {"frames_paired": c["frames"]["paired"], "objects_a": c["objects"]["a_total"], "objects_b": c["objects"]["b_total"],
            "card_rule": {d: {k: card[d][k] for k in ("n_a", "recall", "n_b", "precision", "score_err_p95", "score_err_max")} for d in ("0.5", "1")},
            "strict": {d: strict[d] for d in ("0.5", "1")},
            "match_ge0.2": {d: {k: c["match_by_distance_m"][d]["ge0.2"][k] for k in ("recall", "precision")} for d in ("0.5", "1")},
            "match_ge0.5": {d: {k: c["match_by_distance_m"][d]["ge0.5"][k] for k in ("n_a", "recall", "n_b", "precision")} for d in ("0.5", "1")},
            "errors_ge0.2": {k: crit.get(k, {}) for k in ("center_bev_m", "yaw_rad", "length_rel", "width_rel", "height_rel", "score")},
            "class_agreement": c["class_agreement_at_primary_dist"]["agreement"], "velocity_vector_error_mps": c["bevdet_velocity_vector_error_mps"]["ge0.2"],
            "history_groups": pf["history_groups"], "complete": pf.get("complete")}


def f(x, nd=4):
    return "-" if x is None else ("%." + str(nd) + "f") % x


def render(res):
    L = ["# BEVDet JPEG sensitivity, chip-free (the fp32 CPU reference on JPEG-decoded pixels against the same reference on lossless pixels)", "",
         "Band ge0.2, class aware, the model card's rule at 0.5 m (primary) and 1.0 m; the runs are made at the decode threshold 0.1 so a box that crosses 0.2 still has a partner. Reference = A (lossless), variant = B.", ""]
    for seq, e in res["sequences"].items():
        L += ["## PandaSet %s" % seq, "", "| variant | recall 0.5 m | precision 0.5 m | recall 1.0 m | precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p95 m | yaw err p95 rad | size err p95 (l / w / h) | class agreement | CPU s |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for n, d in e["vs_lossless"].items():
            c5, c1, st = d["card_rule"]["0.5"], d["card_rule"]["1"], d["strict"]["0.5"]
            er = d["errors_ge0.2"]
            L.append("| %s | %s | %s | %s | %s | %s / %s | %s / %s | %s | %s | %s / %s / %s | %s | %s |" % (
                n, f(c5["recall"]), f(c5["precision"]), f(c1["recall"]), f(c1["precision"]), f(st["recall"]), f(st["precision"]), f(c5["score_err_p95"]), f(c5["score_err_max"]),
                f((er["center_bev_m"] or {}).get("p95")), f((er["yaw_rad"] or {}).get("p95")), f((er["length_rel"] or {}).get("p95")), f((er["width_rel"] or {}).get("p95")),
                f((er["height_rel"] or {}).get("p95")), f(d["class_agreement"]), f((e["runs"].get(n) or {}).get("total_cpu_s"), 0)))
        L += ["", "Band ge0.5 (the confident objects; the class-aware matching of the tool, B against A):", "", "| variant | A >= 0.5 | recall 0.5 m | precision 0.5 m | recall 1.0 m | precision 1.0 m |", "| --- | --- | --- | --- | --- | --- |"]
        for n, d in e["vs_lossless"].items():
            g5, g1 = d["match_ge0.5"]["0.5"], d["match_ge0.5"]["1"]
            L.append("| %s | %d | %s | %s | %s | %s |" % (n, g5["n_a"], f(g5["recall"]), f(g5["precision"]), f(g1["recall"]), f(g1["precision"])))
        if e.get("blank_vs_plain_q95"):
            L += ["", "Zeroed rows against the plain JPEG q95 (A = jpeg_q95; recall 1.0 and precision 1.0 mean the detections are identical):", "", "| variant | recall 0.5 m | precision 0.5 m | score err max | centre err p95 m |", "| --- | --- | --- | --- | --- |"]
            for n, d in e["blank_vs_plain_q95"].items():
                L.append("| %s | %s | %s | %s | %s |" % (n, f(d["card_rule"]["0.5"]["recall"]), f(d["card_rule"]["0.5"]["precision"]), f(d["card_rule"]["0.5"]["score_err_max"]), f((d["errors_ge0.2"]["center_bev_m"] or {}).get("p95"))))
        L += ["", "Objects in the paired frames (A = lossless, per variant B): " + "; ".join("%s: %d / %d" % (n, d["objects_a"], d["objects_b"]) for n, d in e["vs_lossless"].items()),
              "", "First 8 outputs (the history ring fills) versus the rest, recall / precision at 0.5 m by the class-aware matching:", ""]
        L += ["| variant | outputs 0-7 recall / precision | outputs 8+ recall / precision |", "| --- | --- | --- |"]
        for n, d in e["vs_lossless"].items():
            g = d["history_groups"]
            a, b = g.get("first_8_outputs_history_filling", {}), g.get("outputs_8_and_later", {})
            L.append("| %s | %s / %s | %s / %s |" % (n, f(a.get("recall")), f(a.get("precision")), f(b.get("recall")), f(b.get("precision"))))
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--seqs", nargs="+", default=list(SEQS))
    r.add_argument("--qualities", nargs="+", type=int, default=[90, 95, 100])
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--no-blank", action="store_true")
    r.add_argument("--force", action="store_true")
    r.add_argument("--image", default=IMAGE)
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
            for name, tr in variants(a.qualities, not a.no_blank):
                run_one(seq, name, tr, a.out, a.threads, a.force, a.image)
        analyze(a.out, a.seqs)
        return 0
    if a.cmd == "analyze":
        analyze(a.out, a.seqs)
        return 0
    ap.error("a command (run | analyze) or --selftest is required")


def selftest():
    """Synthetic run files: a 'lossless' run and a perturbed 'jpeg' run, the analysis end to end (no docker, no torch)."""
    import copy
    import random
    import tempfile
    sys.path.insert(0, HERE)
    import compare_detections as cd
    fails = []
    rng = random.Random(5)
    t0 = 1_557_540_817_250_000_000
    frames = []
    for k in range(EXPECT_OUTPUTS):
        objs = [cd.Obj(score=0.1 + 0.8 * rng.random(), label=rng.choice((1, 1, 2, 7)), x=rng.uniform(-50, 50), y=rng.uniform(-50, 50), z=0.7, yaw=rng.uniform(-3, 3), length=4.5, width=1.9, height=1.6,
                       n_cls=1, cls_prob=1.0, has_twist=True, lin=(2.0, 0, 0), ang=(0, 0, 0.4)) for _ in range(40)]
        frames.append(cd.Frame(t0 + k * 500_000_000, None, "base_link", objs))
    with tempfile.TemporaryDirectory() as td:
        for name, sig in (("lossless", 0.0), ("lossless_r2", 0.0), ("jpeg_q95", 0.05)):
            run = cd.RunData(name, "synthetic")
            run.type_str = "autoware_perception_msgs/msg/DetectedObjects"
            r = random.Random(1)
            for f_ in frames:
                run.frames.append(cd.Frame(f_.stamp, None, "base_link", [_perturb(o, r, sig, copy) for o in f_.objs]))
            cd.write_run_file(run, os.path.join(td, "019", name), meta={"transport": name})
        res = analyze(td, ["019"])
        e = res["sequences"]["019"]["vs_lossless"]
        fails += [] if e["lossless_r2"]["card_rule"]["0.5"]["recall"] == 1.0 and e["lossless_r2"]["card_rule"]["0.5"]["precision"] == 1.0 else ["identical runs must agree 1.0"]
        fails += [] if e["jpeg_q95"]["card_rule"]["0.5"]["recall"] == 1.0 and e["jpeg_q95"]["errors_ge0.2"]["center_bev_m"]["p95"] > 0 else ["a 5 cm perturbation matches at 0.5 m with a non-zero centre error"]
        fails += [] if e["jpeg_q95"]["complete"] is True and e["jpeg_q95"]["frames_paired"] == EXPECT_OUTPUTS else ["15 outputs expected and paired"]
        fails += [] if os.path.isfile(os.path.join(td, "jpeg_sensitivity.md")) else ["md written"]
    print("selftest: %s" % ("PASS" if not fails else "FAIL " + "; ".join(fails)))
    return 0 if not fails else 1


def _perturb(o, r, sig, copy):
    p = copy.copy(o)
    if sig:
        p.x += r.gauss(0, sig)
        p.y += r.gauss(0, sig)
        p.score = min(1.0, max(0.05, o.score + r.gauss(0, 0.004)))
    return p


if __name__ == "__main__":
    sys.exit(main())
