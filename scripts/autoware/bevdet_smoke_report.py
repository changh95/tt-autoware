#!/usr/bin/env python3
"""bevdet_smoke_report.py - evaluate the recorded runs of bevdet_trt_smoke.sh (host side, standard library only).

  bevdet_smoke_report.py --reference synthetic_6cam.reference.json --run run1.jsonl [--run run2.jsonl ...]
                         [--node-log run1.node.log ...] [--json OUT]

Prints (and optionally writes as JSON):
  * per run: frames, objects per frame, the node's own per-frame timing lines (TRT-Engine / Postprocess / Inference, ms) from
    its stdout, and the feeder-side latencies;
  * run-to-run determinism: for run i against run 1, frame by frame, whether the published objects are bit-identical
    (every field, same order) and the largest absolute difference;
  * agreement of frame 0 of run 1 with the fp32 CPU reference shipped with the TT package (matched per reference box to the
    nearest published box of the same Autoware label within 1 m).
"""
import argparse
import json
import math
import re
import statistics

# autoware_perception_msgs/ObjectClassification
LABEL = {"UNKNOWN": 0, "CAR": 1, "TRUCK": 2, "BUS": 3, "TRAILER": 4, "MOTORCYCLE": 5, "BICYCLE": 6, "PEDESTRIAN": 7}
FIELDS = ["label", "score", "x", "y", "z", "yaw", "qx", "qy", "qz", "qw", "l", "w", "h", "vlin", "wz"]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def node_timing(path):
    """The node prints, per frame, 'TRT-Engine : a ms', 'Postprocess : b ms', 'Inference   : c ms' (BEVDet::DoInfer)."""
    out, cur = [], {}
    for line in open(path, errors="replace"):
        m = re.search(r"(TRT-Engine|Postprocess|Inference)\s*:\s*([0-9.]+) ms", line)
        if m:
            cur[m.group(1)] = float(m.group(2))
            if m.group(1) == "Inference":
                out.append(cur)
                cur = {}
    return out


def ang_diff(a, b):
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(d)


def stats(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return {"n": len(xs), "min": xs[0], "median": statistics.median(xs), "mean": sum(xs) / len(xs), "max": xs[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference")
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--node-log", action="append", default=[])
    ap.add_argument("--json")
    a = ap.parse_args()
    runs = [load(p) for p in a.run]
    res = {"runs": [], "determinism": [], "reference": None}
    for i, r in enumerate(runs):
        d = {"file": a.run[i], "frames": len(r), "objects_per_frame": [x["n"] for x in r]}
        lat = [x["latency_s"] * 1000 for x in r if x.get("latency_s") is not None]
        d["sent_to_output_ms"] = stats(lat)
        d["output_after_probe_arrival_ms"] = stats([x["output_after_probe_arrival_s"] * 1000 for x in r if x.get("output_after_probe_arrival_s") is not None])
        d["publish_call_ms"] = stats([x["publish_call_s"] * 1000 for x in r if x.get("publish_call_s") is not None])
        if i < len(a.node_log):
            t = node_timing(a.node_log[i])
            d["node_frames_logged"] = len(t)
            d["node_first_frame_ms"] = t[0] if t else None
            for k in ("TRT-Engine", "Postprocess", "Inference"):
                d["node_steady_" + k + "_ms"] = stats([x[k] for x in t[1:] if k in x])
        res["runs"].append(d)
    base = runs[0]
    for i in range(1, len(runs)):
        other = runs[i]
        ident, maxd, nfr = 0, 0.0, min(len(base), len(other))
        per_frame = []
        for f in range(nfr):
            A, B = base[f]["objects"], other[f]["objects"]
            same = len(A) == len(B) and all(all(x[k] == y[k] for k in FIELDS) for x, y in zip(A, B))
            md = None
            if len(A) == len(B):
                md = max([abs(x[k] - y[k]) for x, y in zip(A, B) for k in FIELDS if k != "label"] + [0.0])
                maxd = max(maxd, md)
            ident += same
            per_frame.append({"frame": f, "identical": same, "n_a": len(A), "n_b": len(B), "max_abs_diff": md})
        res["determinism"].append({"run": a.run[i], "against": a.run[0], "frames_compared": nfr, "frames_bit_identical": ident,
                                   "max_abs_diff_over_equal_count_frames": maxd, "per_frame": per_frame})
    if a.reference:
        ref = json.load(open(a.reference))
        refs = [{"label": LABEL[d["autoware_label"]], "score": d["score"], "x": d["center"][0], "y": d["center"][1], "z": d["center"][2],
                 "l": d["size"][0], "w": d["size"][1], "h": d["size"][2], "yaw": d["yaw"], "name": d["label"]} for d in ref["detections"]]
        rows = []
        used = set()
        # reference threshold in the file is 0.1, the node publishes >= 0.2: only reference boxes >= 0.2 are expected
        got = base[0]["objects"]
        for rb in sorted(refs, key=lambda r: -r["score"]):
            best, bd = None, 1e9
            for j, g in enumerate(got):
                if j in used or g["label"] != rb["label"]:
                    continue
                dist = math.hypot(g["x"] - rb["x"], g["y"] - rb["y"])
                if dist < bd:
                    best, bd = j, dist
            row = {"ref": rb["name"], "ref_score": rb["score"], "expected_published": rb["score"] >= 0.2}
            if best is not None and bd <= 1.0:
                used.add(best)
                g = got[best]
                row.update(matched=True, score=round(g["score"], 4), score_diff=round(g["score"] - rb["score"], 4), centre_dist_xy_m=round(bd, 3),
                           dz_m=round(g["z"] - rb["z"], 3), yaw_diff_rad=round(ang_diff(g["yaw"], rb["yaw"]), 4),
                           size_diff_lwh=[round(g["l"] - rb["l"], 3), round(g["w"] - rb["w"], 3), round(g["h"] - rb["h"], 3)])
            else:
                row["matched"] = False
            rows.append(row)
        extra = [{"label": got[j]["label"], "score": round(got[j]["score"], 4), "x": round(got[j]["x"], 2), "y": round(got[j]["y"], 2)}
                 for j in range(len(got)) if j not in used]
        res["reference"] = {"file": a.reference, "ref_boxes": len(refs), "published_frame0": len(got), "rows": rows, "unmatched_published": extra,
                            "note": "frame 0 of run 1 is the first frame after a node start (flag=1 with a zeroed history); the reference is a fresh stream, fp32 CPU"}
    txt = json.dumps(res, indent=1)
    if a.json:
        open(a.json, "w").write(txt + "\n")
    # compact print
    for d in res["runs"]:
        print(f"RUN {d['file']}: frames={d['frames']} objects/frame={sorted(set(d['objects_per_frame']))}")
        for k in ("sent_to_output_ms", "output_after_probe_arrival_ms", "publish_call_ms", "node_steady_TRT-Engine_ms", "node_steady_Postprocess_ms", "node_steady_Inference_ms"):
            if d.get(k + "") or d.get(k):
                s = d[k]
                print(f"   {k}: n={s['n']} min={s['min']:.2f} median={s['median']:.2f} mean={s['mean']:.2f} max={s['max']:.2f}")
        if d.get("node_first_frame_ms"):
            print(f"   node_first_frame_ms: {d['node_first_frame_ms']}")
    for d in res["determinism"]:
        print(f"DETERMINISM {d['run']} vs {d['against']}: {d['frames_bit_identical']}/{d['frames_compared']} frames bit-identical, max abs diff {d['max_abs_diff_over_equal_count_frames']}")
    if res["reference"]:
        r = res["reference"]
        print(f"REFERENCE: {r['ref_boxes']} reference boxes, {r['published_frame0']} published in frame 0")
        for row in r["rows"]:
            print("   ", row)
        print("    unmatched published:", r["unmatched_published"])


if __name__ == "__main__":
    main()
