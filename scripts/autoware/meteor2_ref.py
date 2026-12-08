#!/usr/bin/env python3
"""meteor2_ref.py - METEOR 2 (both forms) with onnxruntime on the CPU over the TIER IV demo scenes (AutowareFoundation/
meteor-demo-scenes at tag v1.0, all six scenes by default; the 10 Hz 1280x720 main revision is not what the models
run at): the reference that
the p150 port (changh95/METEOR-2-p150) and the Autoware demo are checked against, and the first accuracy comparison
of the two forms. No chip, no ROS, no network.

  ~/ttaw-phase0/venv/meteor2-ref/bin/python -B scripts/autoware/meteor2_ref.py \
      [--forms gather npu] [--scenes valday arterial_day valcurve fast highway_day mountain_day] [--route none recorded] [--frames N] [--threads 8]

  ... meteor2_ref.py --compare <run A>/outputs/gather_none <run B>/outputs/npu_none [--json FILE]
      agreement of two saved output sets frame by frame (two forms, two runs, or later the p150 against this CPU run)

Needs numpy, onnxruntime and cv2 (the venv above: onnxruntime 1.23.2, the version the model card checked with).
Inputs are built by meteor2_lib.py exactly as tier4/METEOR's validation pipeline builds them (its docstring).

Per frame, form and route mode it records:
  cpu_ms        onnxruntime session.run time on this host (the CPU, `--threads` intra-op threads; not a p150 number)
  ade3 / fde3   chosen ego path (highest score of 3) against the scene's recorded 3 s future `wp` (ego_motion.npz,
                6 waypoints at 0.5 s), m
  minade3       best of the 3 candidates against `wp`, m
  ade6 / fde6   chosen 6 s path (ego_path_6s) against the future interpolated from the scene's poses, m; only frames
                with 6 s of recording left
  tl, boxes     traffic light class and the number of decoded boxes per class (meteor2_lib.decode_boxes)
and with both forms the agreement of the forms on the same frame (path difference, lane / occupancy argmax).
`--route recorded` feeds the DRIVEN path as the route (a navigation oracle; see meteor2_lib.route_input).

Output: $TTAW_HOME/logs/meteor2_ref/<UTC stamp>/ with run.json (inputs, versions, checksums), rows.jsonl (one line
per frame x form x route), summary.json / summary.txt, and per frame the compact outputs
outputs/<form>_<route>/<scene>_<frame>.npz (ego, ego_path_6s, tl, boxes, lane and occupancy argmax) unless
--no-save.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meteor2_lib as M2  # noqa: E402

REVISION = "0f10c8ee02b8ecb622ebc7b5daf1ecf8636db464"   # AutowareFoundation/meteor2 v1.0
DATA = os.path.expanduser("~/data/tt-autoware")
DEF_MODEL_DIR = os.path.join(DATA, "meteor2", REVISION)
DEF_SCENES_ROOT = os.path.join(DATA, "meteor-demo-scenes")
ROUTE_MODES = ("none", "recorded")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def checksums(model_dir: str):
    """{file: sha256} from SHA256SUMS (the release's own list)."""
    out = {}
    p = os.path.join(model_dir, "SHA256SUMS")
    if os.path.isfile(p):
        for line in open(p):
            parts = line.split()
            if len(parts) == 2:
                out[parts[1].lstrip("*")] = parts[0]
    return out


def scene_dir(root: str, name: str) -> str:
    """<root>/<name>/<recording>/ (the dataset's layout: one recording directory per scene)."""
    base = os.path.join(root, name)
    subs = sorted(d for d in os.listdir(base) if os.path.isfile(os.path.join(base, d, "manifest.json")))
    if len(subs) != 1:
        raise SystemExit(f"{base}: expected one recording directory with a manifest.json, found {subs}")
    return os.path.join(base, subs[0])


def load_scene(path: str):
    man = json.load(open(os.path.join(path, "manifest.json")))
    z = np.load(os.path.join(path, "ego_motion.npz"))
    em = {k: np.asarray(z[k]) for k in z.files}
    cams = man["cams"]
    h0, w0 = (int(v) for v in man["img_hw"]) if "img_hw" in man else (432, 768)
    s = M2.NET_W / float(w0)
    if abs(M2.NET_H / float(h0) - s) > 1e-9:
        raise SystemExit(f"{path}: image size {w0}x{h0} does not scale uniformly to {M2.NET_W}x{M2.NET_H}")
    K = np.stack([M2.scale_K(cams[c]["K"], s) for c in M2.METEOR2_CAMERAS])[None]
    T = np.stack([M2.cam_ego(cams[c]["T_ego_cam"]) for c in M2.METEOR2_CAMERAS])[None]
    dt = M2.frame_dt(em["pose"], em["v0"])
    return man, em, K.astype(np.float32), T.astype(np.float32), dt, (w0, h0), s


def load_images(path: str, frame):
    import cv2
    out = []
    for c in M2.METEOR2_CAMERAS:
        bgr = cv2.imread(os.path.join(path, frame["imgs"][c]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"cannot read {frame['imgs'][c]} in {path}")
        out.append(M2.upscale(bgr[:, :, ::-1]).transpose(2, 0, 1))
    return np.stack(out)[None]                     # [1, 8, 3, 648, 1152] uint8


def make_session(path: str, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def summarize(rows, forms, routes, full_history_only=False):
    """Per form / route / scene (and all scenes): mean, median, p90 of the row metrics. full_history_only keeps the
    frames whose ego history has all 8 rows (4.5 s into the scene); the first frames of a scene run with a partly
    empty history, which the model card says is not characterised."""
    if full_history_only:
        rows = [r for r in rows if r.get("hist_rows") == 8]

    def stats(vals):
        v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], np.float64)
        if v.size == 0:
            return None
        return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}

    out = {}
    scenes = sorted({r["scene"] for r in rows})
    for f in forms:
        for rm in routes:
            for sc in scenes + ["all"]:
                rr = [r for r in rows if r["form"] == f and r["route"] == rm and (sc == "all" or r["scene"] == sc)]
                if not rr:
                    continue
                out[f"{f}/{rm}/{sc}"] = {k: stats([r.get(k) for r in rr])
                                         for k in ("cpu_ms", "ade3", "fde3", "minade3", "ade6", "fde6")}
                out[f"{f}/{rm}/{sc}"]["frames"] = len(rr)
                for k in ("agree_path_m", "agree_lane", "agree_occ"):
                    s_ = stats([r.get(k) for r in rr])
                    if s_:
                        out[f"{f}/{rm}/{sc}"][k] = s_
    return out


def table(summary, title) -> str:
    lines = [title, f"{'form/route/scene':34s} {'frames':>6s} {'ADE3':>7s} {'FDE3':>7s} {'minADE3':>8s} {'ADE6':>7s} "
             f"{'FDE6':>7s} {'n6':>4s} {'CPU ms':>8s}"]

    def g(d, k, f="mean"):
        return float("nan") if not d.get(k) else d[k][f]

    for key, d in summary.items():
        lines.append(f"{key:34s} {d['frames']:6d} {g(d, 'ade3'):7.3f} {g(d, 'fde3'):7.3f} {g(d, 'minade3'):8.3f} "
                     f"{g(d, 'ade6'):7.3f} {g(d, 'fde6'):7.3f} {(d['ade6'] or {}).get('n', 0):4d} "
                     f"{g(d, 'cpu_ms', 'median'):8.0f}")
    lines.append("ADE/FDE in m (means over frames; ADE6 only on frames with 6 s of recording left), CPU ms = median "
                 "onnxruntime run on this host's CPU.")
    return "\n".join(lines)


def compare_dirs(dir_a: str, dir_b: str, out_json: str = "") -> dict:
    """Agreement of two output directories (outputs/<form>_<route>/ of two runs, or a CPU run and a p150 run saved in
    the same npz format), frame by frame on the files both have (<scene>_<frame>.npz), per scene and over all."""
    names = sorted(set(os.listdir(dir_a)) & set(os.listdir(dir_b)))
    names = [n for n in names if n.endswith(".npz")]
    if not names:
        raise SystemExit(f"no common <scene>_<frame>.npz files in {dir_a} and {dir_b}")
    per = []
    for n in names:
        with np.load(os.path.join(dir_a, n)) as za, np.load(os.path.join(dir_b, n)) as zb:
            r = M2.compare_outputs(dict(za), dict(zb))
        r["scene"] = n.rsplit("_", 1)[0]
        per.append(r)
    keys = [k for k in per[0] if k != "scene"]
    res = {"a": dir_a, "b": dir_b, "frames": len(per), "per_scene": {}}
    for sc in sorted({r["scene"] for r in per}) + ["all"]:
        rr = [r for r in per if sc == "all" or r["scene"] == sc]
        res["per_scene"][sc] = {"frames": len(rr), **{k: float(np.nanmean([r[k] for r in rr])) for k in keys}}
    print(f"A = {dir_a}\nB = {dir_b}")
    print(f"{'scene':14s} {'frames':>6s} {'path m':>7s} {'same best':>9s} {'same TL':>7s} {'lane':>7s} {'occ':>7s} "
          f"{'box A in B':>10s} {'box B in A':>10s} {'boxes A':>7s} {'boxes B':>7s}")
    for sc, d in res["per_scene"].items():
        print(f"{sc:14s} {d['frames']:6d} {d['path_m']:7.3f} {d['same_best']:9.3f} {d['same_tl']:7.3f} {d['lane']:7.4f} "
              f"{d['occ']:7.4f} {d['box_recall_a_in_b']:10.3f} {d['box_recall_b_in_a']:10.3f} {d['boxes_a']:7.1f} {d['boxes_b']:7.1f}")
    print("path m = mean distance between the two chosen 6 s paths; lane / occ = argmax agreement; box X in Y = share of "
          "X's boxes with a same-class box of Y within 3 m (vehicle) / 1.5 m (VRU). Means over frames.")
    if out_json:
        json.dump(res, open(out_json, "w"), indent=1)
    return res


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        cp = argparse.ArgumentParser(prog="meteor2_ref.py --compare")
        cp.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"), required=True)
        cp.add_argument("--json", default="", help="also write the result here")
        c = cp.parse_args()
        compare_dirs(c.compare[0], c.compare[1], c.json)
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=DEF_MODEL_DIR)
    ap.add_argument("--scenes-root", default=DEF_SCENES_ROOT)
    ap.add_argument("--scenes", nargs="+",          # meteor-demo-scenes v1.0: validation day, then training recordings
                    default=["valday", "arterial_day", "valcurve", "fast", "highway_day", "mountain_day"])
    ap.add_argument("--forms", nargs="+", choices=M2.FORMS, default=list(M2.FORMS))
    ap.add_argument("--route", nargs="+", choices=ROUTE_MODES, default=list(ROUTE_MODES))
    ap.add_argument("--frames", type=int, default=0, help="first N frames of each scene (0 = all)")
    ap.add_argument("--threads", type=int, default=8, help="onnxruntime intra-op threads (keep the host usable)")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-save", action="store_true", help="do not keep the per-frame outputs")
    a = ap.parse_args()

    import onnxruntime as ort
    import cv2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = a.out or os.path.join(os.environ.get("TTAW_HOME", os.path.expanduser("~/ttaw-phase0")), "logs", "meteor2_ref", stamp)
    os.makedirs(out, exist_ok=True)
    sums = checksums(a.model_dir)
    run = {"started_utc": stamp, "model_dir": a.model_dir, "revision": REVISION, "forms": a.forms, "routes": a.route,
           "scenes": a.scenes, "frames_limit": a.frames, "threads": a.threads, "inputs_follow": M2.SOURCE,
           "onnxruntime": ort.__version__, "numpy": np.__version__, "cv2": cv2.__version__, "python": platform.python_version(),
           "host_load_1m": os.getloadavg()[0], "cpus": os.cpu_count(), "onnx": {}}
    sessions = {}
    for f in a.forms:
        p = os.path.join(a.model_dir, f"meteor2_{f}.onnx")
        got = sha256(p)
        want = sums.get(os.path.basename(p))
        if want and got != want:
            raise SystemExit(f"{p}: sha256 {got} does not match SHA256SUMS {want}")
        t0 = time.time()
        sessions[f] = make_session(p, a.threads)
        run["onnx"][f] = {"file": os.path.basename(p), "sha256": got, "listed": bool(want),
                          "load_s": round(time.time() - t0, 1),
                          "inputs": {i.name: i.shape for i in sessions[f].get_inputs()},
                          "outputs": [o.name for o in sessions[f].get_outputs()]}
        print(f"[meteor2_ref] {f}: loaded in {run['onnx'][f]['load_s']} s, inputs {list(run['onnx'][f]['inputs'])}", flush=True)
    json.dump(run, open(os.path.join(out, "run.json"), "w"), indent=1)

    rows = []
    rowf = open(os.path.join(out, "rows.jsonl"), "w")
    for sc in a.scenes:
        path = scene_dir(a.scenes_root, sc)
        man, em, K, T, dt, (w0, h0), s = load_scene(path)
        frames = man["frames"][: a.frames] if a.frames else man["frames"]
        pose = np.asarray(em["pose"], np.float64)
        print(f"[meteor2_ref] {sc}: {len(frames)} frames, {w0}x{h0} -> {M2.NET_W}x{M2.NET_H} (x{s}), dt {dt:.3f} s", flush=True)
        for fr in frames:
            fi = int(fr["frame"])
            imgs = load_images(path, fr)
            hist = M2.ego_hist(pose, fi, dt)
            hist_rows = int(np.any(hist.reshape(8, 4) != 0, axis=1).sum())
            base = {"imgs": imgs, "K": K, "T_cam_ego": T,
                    "v0": np.asarray([em["v0"][fi]], np.float32),
                    "acc": np.asarray([[M2.causal_acc(em["v0"], fi, dt)]], np.float32),
                    "ego_hist": hist[None]}
            gt3 = np.asarray(em["wp"][fi], np.float64) if bool(em.get("valid", np.ones(len(pose)))[fi]) else np.full((6, 2), np.nan)
            gt6 = M2.future_path(pose, fi, dt, 12)
            for rm in a.route:
                feed_all = dict(base, route=M2.route_input(pose, fi, rm == "recorded")[None])
                per_form = {}
                for f in a.forms:
                    sess = sessions[f]
                    feed = {i.name: feed_all[i.name] for i in sess.get_inputs()}
                    t0 = time.perf_counter()
                    vals = sess.run(None, feed)
                    ms = (time.perf_counter() - t0) * 1000.0
                    o = dict(zip([x.name for x in sess.get_outputs()], vals))
                    eg = M2.decode_ego(o["ego"])
                    p6 = np.asarray(o["ego_path_6s"], np.float32)[0]                 # [3, 12, 2]
                    layout = float(np.abs(p6[:, :6] - eg["paths"]).max())             # ego and ego_path_6s share 0..3 s
                    best = eg["best"]
                    ade3, fde3, _ = M2.path_errors(eg["paths"][best], gt3)
                    minade3 = min(M2.path_errors(eg["paths"][k], gt3)[0] for k in range(3))
                    ade6, fde6, n6 = M2.path_errors(p6[best], gt6)
                    boxes = M2.decode_boxes(o["hm"], o["reg"], o.get("stationary"))
                    lane = np.argmax(o["lane_logit"][0], axis=0).astype(np.uint8)
                    occ = np.argmax(o["occ_logit"][0], axis=0).astype(np.uint8)
                    tl = int(np.argmax(o["tl"][0]))
                    per_form[f] = {"best_path": p6[best], "lane": lane, "occ": occ}
                    row = {"scene": sc, "frame": fi, "form": f, "route": rm, "cpu_ms": round(ms, 1),
                           "v0": round(float(em["v0"][fi]), 3), "hist_rows": hist_rows, "ade3": ade3, "fde3": fde3, "minade3": minade3,
                           "ade6": ade6 if n6 == 12 else None, "fde6": fde6 if n6 == 12 else None,
                           "best": best, "scores": [round(float(x), 4) for x in eg["scores"]],
                           "tl": M2.TL_CLASSES[tl], "n_vehicle": int((boxes[:, 0] == 0).sum()),
                           "n_vru": int((boxes[:, 0] == 1).sum()), "layout_check": layout,
                           "steer": eg["steer"], "accel": eg["accel"], "brake": eg["brake"]}
                    if not a.no_save:
                        d = os.path.join(out, "outputs", f"{f}_{rm}")
                        os.makedirs(d, exist_ok=True)
                        np.savez_compressed(os.path.join(d, f"{sc}_{fi:04d}.npz"), ego=o["ego"], ego_path_6s=o["ego_path_6s"],
                                            tl=o["tl"], boxes=boxes, lane=lane, occ=occ)
                    rows.append(row)
                if len(per_form) == 2:
                    g, n = per_form["gather"], per_form["npu"]
                    agree = {"agree_path_m": float(np.linalg.norm(g["best_path"] - n["best_path"], axis=1).mean()),
                             "agree_lane": float((g["lane"] == n["lane"]).mean()),
                             "agree_occ": float((g["occ"] == n["occ"]).mean())}
                    for r in rows[-2:]:
                        r.update(agree)
                for r in rows[-len(per_form):]:
                    rowf.write(json.dumps(r) + "\n")
                rowf.flush()
            last = rows[-1]
            print(f"[meteor2_ref] {sc} {fi:4d} " + "  ".join(
                f"{r['form']}/{r['route']}: {r['cpu_ms']:.0f} ms ade3 {r['ade3']:.2f}"
                for r in rows[-len(a.forms) * len(a.route):]) + f"  layout {last['layout_check']:.1e}", flush=True)
    rowf.close()
    summary = {"full_history": summarize(rows, a.forms, a.route, True), "all_frames": summarize(rows, a.forms, a.route)}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    txt = (table(summary["full_history"], "Frames with the full 4 s ego history (from 4.5 s into each scene):") + "\n\n"
           + table(summary["all_frames"], "All frames (the first 4.5 s of a scene run with a partly empty history):"))
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"[meteor2_ref] wrote {out}")


if __name__ == "__main__":
    main()
