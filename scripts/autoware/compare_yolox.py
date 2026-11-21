#!/usr/bin/env python3
"""compare_yolox.py - compare the outputs of two or more recorded runs of the YOLOX node (autoware_tensorrt_yolox) that had IDENTICAL input
(Phase 3b: TensorRT versus the TT backend; TensorRT versus TensorRT; either versus the fp32 CPU reference). Mirror of compare_detections.py for the
2-D camera detector: DetectedObjectsWithFeature (the ROIs) and the segmentation mask Image (run-length encoded) instead of 3-D boxes.

USAGE (inside a ROS container for a bag; `scripts/autoware/replay_yolox.sh --compare ...` starts one. The metric code needs numpy only)
    python3 compare_yolox.py --run LABEL=PATH [--run LABEL=PATH ...] [--pair B:A[:KIND] ...] [--input-bag BAG] [--json OUT.json] [--md OUT.md] [--csv DIR] [--quiet]
    python3 compare_yolox.py dump --run LABEL=BAG --out DIR       write DIR/yolox_run.json + DIR/masks.npz (a bag -> the ROS-free run file below)
    python3 compare_yolox.py --selftest                           synthetic data only, needs neither ROS nor a bag (any host python3 with numpy)
    --run     a rosbag2 directory of the node's outputs (the replay_bag/ of replay_yolox.sh, or the replay output directory that contains it), OR a run file
              directory (yolox_run.json + masks.npz: written by `dump`, and by ref_yolox_cpu.py for the fp32 reference of the TT image, which has no ROS)
    --pair    "B:A": A is the baseline (the reference rows of the matching), B is compared against it. KIND is cross (default), noise (a repeat of the same
              backend: for TensorRT int8 it is identical, docs/phase3/yolox-design.md B3), floor (the fp32 reference against TensorRT: the yardstick of the
              TT gates) or other. Default (no --pair): every later run against the first one, kind other.
    --input-bag   the INPUT bag: its image stamps are the frames that should come out (missing_from_input in the timing block)
    --iou     IoU thresholds of the matching (default 0.5,0.7; the first is the primary one)

WHAT IS COMPARED (per pair of runs)
 Frames are paired by EXACT header.stamp (the node copies the input header). A-only and B-only counts are reported (frames_paired, a_only, b_only in the JSON and in the
 markdown of every pair). EVERY SUM BELOW (recall, precision, score difference, mask agreement) RUNS OVER THE FRAMES PRESENT IN BOTH RUNS: a frame that A has and B lacks is NOT in
 the denominators of recall or precision, it only shows up in a_only. A caller that needs "all frames" must check frames_paired == the frames that went in and a_only == b_only == 0
 itself; phase3b_report.py does (criterion e, REVISION 2). A paired frame with a mask on only one side is counted in mask.frames_without_mask and left out of the mask mean.
 MATCHING SEMANTICS (the Phase 3a report had an ambiguity between a full-list and a strict score-band reading; here it is fixed):
   * ROI = (x_offset, y_offset, width, height) in pixels and its Autoware label (classification[0].label, i.e. AFTER the node's class remap).
   * The matching runs on ALL ROIs of BOTH lists of a frame. The node's own score_threshold (0.35) is the only score filter; there is NO second score band.
   * The A ROIs are taken in DESCENDING score (ties: bag order); each takes the still unused B ROI of the SAME label with the highest IoU, provided
     IoU >= the threshold. recall = matched / |A|, precision = matched / |B|, summed over the frames of the cell (not a mean of per-frame ratios).
 Reported next to the gated numbers, never instead of them:
   class_agnostic   the same greedy matching without the label condition; label_agreement = matched pairs with equal labels / all matched pairs
                    (the near-tie between two classes that int8 / bf16 numerics can move, docs/phase3/yolox-design.md 7.1)
   strict_ge0.5     both lists FIRST reduced to ROIs with score >= 0.5, then matched as above (the stricter literal reading of Phase 3a's criterion c)
   iou 0.7, per-frame minima of recall and precision, the number of ROIs per frame.
 score difference |score_A - score_B| over the matched (same label, primary IoU) pairs: n / mean / p50 / p95 / p99 / max; IoU of the matched pairs.
 MASK agreement: the published mask Image carries its run-length encoding in `data` (5-byte runs: uint8 value, int32 count, row-major); it is decoded and the
 FRACTION OF EQUAL PIXELS of the two masks is taken per frame (both masks are the published ones, i.e. after the node's ROI overlay); mean / min / p5 over the
 frames. Geometry mismatches (different height / width) count as agreement 0 and are listed. Class-pixel histograms of both masks are reported too.
 FORMAT identity: message type strings, frame_id sets, header stamps strictly increasing, offered QoS in the bag metadata (objects, mask), the QoS of the PUBLISHER
 endpoints of the replay (topic_info.txt next to the bag: objects, mask, debug image, debug topics), the set of debug topics (B must publish every one A
 publishes; extra tt/* topics are listed), the population state of every field of feature_objects[] (never / some / always populated; discrete fields as value
 sets), the mask Image geometry (height, width, encoding, step, RLE runs summing to height * width), the label value sets of objects and masks.
 TIMING: output period (from the bag RECEIVE times = wall clock of the recorder: p50 / p95 / p99 / max / min, mean rate, gaps above 120 / 150 ms), frames missing
 inside the stamp span, frames of the input bag that this run did not publish (--input-bag), and the node's own timing topics (n, p50, p95, p99, max, first
 sample separately).
 Output: markdown on stdout (and --md), JSON with --json, per-pair per-frame CSV with --csv DIR.
Exit codes: 0 done, 2 usage or unreadable run. Percentile = the sorted value at index round(q * (n - 1)) (the convention of compare_trajectories.py).
"""
import argparse
import collections
import csv
import json
import math
import os
import re
import statistics
import sys

import numpy as np

OBJ_TOPIC = "/perception/object_recognition/detection/rois0"
MASK_TOPIC = "/perception/object_recognition/detection/mask0"
DEBUG_PREFIX = "/tensorrt_yolox/debug/"
IMG_OUT_TOPIC = "/tensorrt_yolox/out/image"
LABELS = {0: "UNKNOWN", 1: "CAR", 2: "TRUCK", 3: "BUS", 4: "TRAILER", 5: "MOTORCYCLE", 6: "BICYCLE", 7: "PEDESTRIAN", 8: "ANIMAL", 9: "HAZARD"}
OVER_MS = (120.0, 150.0)
DEFAULT_IOUS = (0.5, 0.7)
SEG_CLASSES = 16
GEOMETRY_FIELDS = ("feature.roi.x_offset", "feature.roi.y_offset", "feature.roi.width", "feature.roi.height")
RUN_FILE = "yolox_run.json"
MASK_FILE = "masks.npz"


# ----------------------------------------------------------------------------------------------------------------- numbers
def rnd(x, nd=6):
    return None if x is None else round(float(x), nd)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def stats(v, nd=6):
    v = [float(x) for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": rnd(statistics.mean(v), nd), "p50": rnd(pct(v, .5), nd), "p95": rnd(pct(v, .95), nd), "p99": rnd(pct(v, .99), nd),
            "max": rnd(max(v), nd), "min": rnd(min(v), nd)}


def ratio(num, den):
    return None if not den else num / den


def label_name(i):
    return LABELS.get(int(i), "LABEL_%d" % int(i))


# ----------------------------------------------------------------------------------------------------------------- run-length encoding
def rle_decode(data, height, width):
    """The node's mask encoding (perception_utils::runLengthEncoder as written by TrtYoloXDetector::detect): 5-byte runs (uint8 value, int32 little-endian count), row-major.
    Returns (mask uint8 (height, width), problem or None). A run list that does not sum to height * width is a problem (the mask is padded / cut, never trusted)."""
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    if len(raw) % 5:
        return np.zeros((height, width), np.uint8), "RLE payload of %d bytes is not a multiple of 5" % len(raw)
    runs = raw.reshape(-1, 5)
    values = runs[:, 0]
    counts = runs[:, 1:5].copy().view("<i4").reshape(-1).astype(np.int64)
    problem = None
    if (counts < 0).any():
        return np.zeros((height, width), np.uint8), "negative run length"
    total = int(counts.sum())
    flat = np.repeat(values, counts)
    if total != height * width:
        problem = "RLE runs sum to %d, the image has %d pixels" % (total, height * width)
        flat = np.resize(flat, height * width) if total else np.zeros(height * width, np.uint8)
    return flat.reshape(height, width).astype(np.uint8), problem


def rle_encode(mask):
    """Inverse of rle_decode (the node's encoder: runs of equal values over the row-major pixel sequence), for the self-test and for run files."""
    flat = np.asarray(mask, np.uint8).reshape(-1)
    if flat.size == 0:
        return b""
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], change))
    counts = np.diff(np.concatenate((starts, [flat.size]))).astype("<i4")
    out = np.zeros((len(starts), 5), np.uint8)
    out[:, 0] = flat[starts]
    out[:, 1:5] = counts.view(np.uint8).reshape(-1, 4)
    return out.tobytes()


# ----------------------------------------------------------------------------------------------------------------- ROIs and runs
class Roi:
    """One published object: the ROI, the Autoware label and the score (plain Python numbers), plus every other populated field for the format check."""
    __slots__ = ("x", "y", "w", "h", "label", "score", "extra")

    def __init__(self, x, y, w, h, label, score, extra=None):
        self.x, self.y, self.w, self.h, self.label, self.score = int(x), int(y), int(w), int(h), int(label), float(score)
        self.extra = extra or {}


def iou(a, b):
    ix = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    iy = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


class Frame:
    __slots__ = ("stamp", "t_bag", "frame_id", "rois", "mask_stamp", "mask_t_bag", "mask_frame_id", "mask_geom", "mask", "mask_problem")

    def __init__(self, stamp, t_bag, frame_id, rois):
        self.stamp, self.t_bag, self.frame_id, self.rois = stamp, t_bag, frame_id, rois
        self.mask_stamp = self.mask_t_bag = self.mask_frame_id = self.mask_geom = self.mask = self.mask_problem = None


class RunData:
    def __init__(self, label, path=""):
        self.label, self.path = label, path
        self.frames = []                 # Frame in bag order (first message of every stamp)
        self.duplicates = 0              # objects messages whose stamp was already seen (dropped, counted)
        self.mask_duplicates = 0
        self.masks_without_objects = 0
        self.type_obj = self.type_mask = None
        self.qos_obj = self.qos_mask = None       # offered QoS from metadata.yaml {"reliability":..., ...}
        self.pub_qos = {}                         # topic -> {"reliability":..., "history":..., "depth":..., "durability":...} of the node's publisher (topic_info.txt)
        self.series = collections.defaultdict(list)    # debug topic suffix -> [value] in bag order
        self.topic_counts = {}
        self.source = "bag"


def stamp_ns(s):
    return s.sec * 10 ** 9 + s.nanosec


def parse_offered_qos(meta_text, topic):
    """{reliability, durability, history, depth} of the offered QoS of `topic` from the rosbag2 metadata.yaml (best effort)."""
    i = meta_text.find("name: %s\n" % topic)
    if i < 0:
        return None
    seg = meta_text[i:i + 3000]
    j = seg.find("offered_qos_profiles:")
    if j < 0:
        return None
    block = seg[j:]
    block = block[:block.find("message_count")] if "message_count" in block else block
    out = {}
    for key in ("reliability", "durability", "history", "depth"):
        mm = re.search(r"\b%s:\s*(\w+)" % key, block)
        if mm:
            out[key] = mm.group(1)
    return out or None


def parse_topic_info(text):
    """topic -> publisher QoS from the `ros2 topic info -v` sections of topic_info.txt (replay_yolox_inside.sh): {"reliability", "history", "depth", "durability"}."""
    out = {}
    for sec in re.split(r"^=== ros2 topic info -v ", text, flags=re.M)[1:]:
        topic, _, body = sec.partition("\n")
        topic = topic.strip()
        for ep in re.split(r"\n(?=Node name:)", body):
            if "Endpoint type: PUBLISHER" not in ep:
                continue
            rel = re.search(r"Reliability:\s*(\w+)", ep)
            hist = re.search(r"History \(Depth\):\s*(\w+)\s*\((\d+)\)", ep)
            dur = re.search(r"Durability:\s*(\w+)", ep)
            node = re.search(r"Node name:\s*(\S+)", ep)
            if node and node.group(1) == "rosbag2_player":
                continue                                           # the player publishes the INPUT topic; the node's endpoints are the subject
            out[topic] = {"reliability": rel.group(1) if rel else None, "history": hist.group(1) if hist else None,
                          "depth": hist.group(2) if hist else None, "durability": dur.group(1) if dur else None}
    return out


# a message flattened to {path: value} for the field-population check; arrays of messages are indexed by position of the element 0 only (the objects are looped over by the caller)
def flatten(msg, prefix=""):
    out = {}
    fields = msg.get_fields_and_field_types() if hasattr(msg, "get_fields_and_field_types") else None
    if fields is None:
        out[prefix.rstrip(".")] = msg
        return out
    for name in fields:
        out.update(flatten(getattr(msg, name), prefix + name + "."))
    return out


def roi_from_msg(o):
    cls = o.object.classification
    label = int(cls[0].label) if len(cls) else -1
    extra = {"n_classification": len(cls), "cls_probability": float(cls[0].probability) if len(cls) else None}
    extra.update({k: v for k, v in flatten(o).items() if k not in ("object.existence_probability",)})
    return Roi(o.feature.roi.x_offset, o.feature.roi.y_offset, o.feature.roi.width, o.feature.roi.height, label, o.object.existence_probability, extra)


def read_bag(label, path, debug_prefix=DEBUG_PREFIX):
    """Read the objects topic, the mask topic and the node's debug topics of a rosbag2 directory (needs ROS: rosbag2_py, rclpy)."""
    topdir = path
    if os.path.isfile(os.path.join(path, "replay_bag", "metadata.yaml")):
        path = os.path.join(path, "replay_bag")
    meta = os.path.join(path, "metadata.yaml")
    if not os.path.isfile(meta):
        raise ValueError("%s is not a rosbag2 directory (no metadata.yaml)" % path)
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    text = open(meta, encoding="utf-8").read()
    m = re.search(r"^\s*storage_identifier:\s*(\S+)", text, re.M)
    storage = m.group(1) if m else "sqlite3"
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if OBJ_TOPIC not in types:
        raise ValueError("%s has no %s (topics: %s)" % (path, OBJ_TOPIC, ", ".join(sorted(types)) or "none"))
    run = RunData(label, path)
    run.type_obj, run.type_mask = types.get(OBJ_TOPIC), types.get(MASK_TOPIC)
    run.qos_obj, run.qos_mask = parse_offered_qos(text, OBJ_TOPIC), parse_offered_qos(text, MASK_TOPIC)
    ti = os.path.join(topdir, "topic_info.txt")
    if os.path.isfile(ti):
        run.pub_qos = parse_topic_info(open(ti, encoding="utf-8", errors="replace").read())
    wanted = {t for t in (OBJ_TOPIC, MASK_TOPIC) if t in types} | {t for t in types if t.startswith(debug_prefix)}
    reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(wanted)))
    msgcls = {t: get_message(types[t]) for t in wanted}
    counts = collections.Counter()
    by_stamp = {}
    masks = {}
    while reader.has_next():
        t_name, data, t = reader.read_next()
        counts[t_name] += 1
        msg = deserialize_message(data, msgcls[t_name])
        if t_name == OBJ_TOPIC:
            s = stamp_ns(msg.header.stamp)
            if s in by_stamp:
                run.duplicates += 1
                continue
            fr = Frame(s, t, msg.header.frame_id, [roi_from_msg(o) for o in msg.feature_objects])
            by_stamp[s] = fr
            run.frames.append(fr)
        elif t_name == MASK_TOPIC:
            s = stamp_ns(msg.header.stamp)
            if s in masks:
                run.mask_duplicates += 1
                continue
            arr, problem = rle_decode(msg.data, msg.height, msg.width)
            masks[s] = (t, msg.header.frame_id, {"height": int(msg.height), "width": int(msg.width), "encoding": msg.encoding, "step": int(msg.step),
                                                 "is_bigendian": int(msg.is_bigendian), "data_len": len(msg.data)}, arr, problem)
        else:
            run.series[t_name[len(debug_prefix):]].append(float(msg.data))
    for s, (t, fid, geom, arr, problem) in masks.items():
        fr = by_stamp.get(s)
        if fr is None:
            run.masks_without_objects += 1
            continue
        fr.mask_stamp, fr.mask_t_bag, fr.mask_frame_id, fr.mask_geom, fr.mask, fr.mask_problem = s, t, fid, geom, arr, problem
    run.topic_counts = dict(counts)
    return run


def read_run_file(label, path):
    """A run file directory (yolox_run.json + masks.npz): what `dump` and ref_yolox_cpu.py write."""
    doc = json.load(open(os.path.join(path, RUN_FILE), encoding="utf-8"))
    run = RunData(label, path)
    run.source = doc.get("source", "run file")
    run.type_obj, run.type_mask = doc.get("type_obj"), doc.get("type_mask")
    run.qos_obj, run.qos_mask, run.pub_qos = doc.get("qos_obj"), doc.get("qos_mask"), doc.get("pub_qos") or {}
    run.series.update({k: list(v) for k, v in (doc.get("series") or {}).items()})
    run.topic_counts = doc.get("topic_counts") or {}
    run.duplicates, run.mask_duplicates = doc.get("duplicates", 0), doc.get("mask_duplicates", 0)
    run.masks_without_objects = doc.get("masks_without_objects", 0)
    npz = np.load(os.path.join(path, MASK_FILE)) if os.path.isfile(os.path.join(path, MASK_FILE)) else None
    for i, f in enumerate(doc["frames"]):
        fr = Frame(int(f["stamp"]), f.get("t_bag"), f.get("frame_id"),
                   [Roi(r["x"], r["y"], r["w"], r["h"], r["label"], r["score"], r.get("extra")) for r in f["rois"]])
        if npz is not None and ("m%d" % i) in npz.files:
            fr.mask = npz["m%d" % i]
            fr.mask_stamp, fr.mask_t_bag, fr.mask_frame_id = fr.stamp, f.get("t_bag"), f.get("frame_id")
            fr.mask_geom = f.get("mask_geom") or {"height": int(fr.mask.shape[0]), "width": int(fr.mask.shape[1]), "encoding": "mono8", "step": int(fr.mask.shape[1]),
                                                  "is_bigendian": 0, "data_len": None}
            fr.mask_problem = f.get("mask_problem")
        run.frames.append(fr)
    return run


def write_run_file(run, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    frames, arrays = [], {}
    for i, fr in enumerate(run.frames):
        rec = {"stamp": fr.stamp, "t_bag": fr.t_bag, "frame_id": fr.frame_id, "mask_geom": fr.mask_geom, "mask_problem": fr.mask_problem,
               "rois": [{"x": r.x, "y": r.y, "w": r.w, "h": r.h, "label": r.label, "score": r.score, "extra": {k: v for k, v in r.extra.items() if isinstance(v, (int, float, str, bool, type(None)))}}
                        for r in fr.rois]}
        frames.append(rec)
        if fr.mask is not None:
            arrays["m%d" % i] = fr.mask
    doc = {"source": "dump of %s" % run.path, "type_obj": run.type_obj, "type_mask": run.type_mask, "qos_obj": run.qos_obj, "qos_mask": run.qos_mask, "pub_qos": run.pub_qos,
           "series": {k: list(v) for k, v in run.series.items()}, "topic_counts": run.topic_counts, "duplicates": run.duplicates, "mask_duplicates": run.mask_duplicates,
           "masks_without_objects": run.masks_without_objects, "frames": frames}
    json.dump(doc, open(os.path.join(out_dir, RUN_FILE), "w"), indent=0)
    np.savez_compressed(os.path.join(out_dir, MASK_FILE), **arrays)


def read_run(label, path):
    if os.path.isfile(os.path.join(path, RUN_FILE)):
        return read_run_file(label, path)
    return read_bag(label, path)


# ----------------------------------------------------------------------------------------------------------------- matching
def greedy_match(A, B, thr, same_label=True):
    """The A ROIs in descending score each take the unused B ROI (same label when SAME_LABEL) with the highest IoU, provided IoU >= thr.
    Returns [(index in A, index in B, iou)] in A's score order."""
    used = set()
    out = []
    for i in sorted(range(len(A)), key=lambda k: -A[k].score):                # sorted() is stable: ties keep the bag order
        best, best_iou = None, 0.0
        for j, b in enumerate(B):
            if j in used or (same_label and b.label != A[i].label):
                continue
            v = iou(A[i], b)
            if v >= thr and v > best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
            out.append((i, best, best_iou))
    return out


class Counter_:
    """Sums of one matching over the frames of a pair."""

    def __init__(self):
        self.n_a = self.n_b = self.matched = 0
        self.per_frame_recall, self.per_frame_precision = [], []
        self.score_diff, self.ious = [], []
        self.by_label = collections.defaultdict(lambda: [0, 0, 0])      # label -> [n_a, n_b, matched] (matched counted for the A label)
        self.label_equal = self.label_total = 0
        self.confusion = collections.Counter()

    def add(self, A, B, pairs):
        self.n_a += len(A)
        self.n_b += len(B)
        self.matched += len(pairs)
        self.per_frame_recall.append(ratio(len(pairs), len(A)))
        self.per_frame_precision.append(ratio(len(pairs), len(B)))
        for a in A:
            self.by_label[a.label][0] += 1
        for b in B:
            self.by_label[b.label][1] += 1
        for i, j, v in pairs:
            self.by_label[A[i].label][2] += 1
            self.score_diff.append(abs(A[i].score - B[j].score))
            self.ious.append(v)
            self.label_total += 1
            if A[i].label == B[j].label:
                self.label_equal += 1
            else:
                self.confusion[(A[i].label, B[j].label)] += 1

    def finish(self):
        pr = [x for x in self.per_frame_precision if x is not None]
        rc = [x for x in self.per_frame_recall if x is not None]
        return {"n_a": self.n_a, "n_b": self.n_b, "matched": self.matched, "recall": rnd(ratio(self.matched, self.n_a)), "precision": rnd(ratio(self.matched, self.n_b)),
                "per_frame_recall_min": rnd(min(rc)) if rc else None, "per_frame_precision_min": rnd(min(pr)) if pr else None,
                "score_diff": stats(self.score_diff), "iou_of_matched": stats(self.ious),
                "label_agreement": rnd(ratio(self.label_equal, self.label_total)), "label_flips": self.label_total - self.label_equal,
                "confusion": [{"a": label_name(a), "b": label_name(b), "n": n} for (a, b), n in self.confusion.most_common(8)],
                "per_label": {label_name(k): {"n_a": v[0], "n_b": v[1], "matched": v[2], "recall": rnd(ratio(v[2], v[0]))} for k, v in sorted(self.by_label.items())}}


def match_variants(frames_a, frames_b, ious):
    """For every IoU threshold: the gated matching (all ROIs, same label), the class-agnostic one and, at the primary threshold, the strict >= 0.5 variant."""
    out = {}
    for k, thr in enumerate(ious):
        same, agn = Counter_(), Counter_()
        strict = Counter_() if k == 0 else None
        for fa, fb in zip(frames_a, frames_b):
            A, B = fa.rois, fb.rois
            same.add(A, B, greedy_match(A, B, thr, True))
            agn.add(A, B, greedy_match(A, B, thr, False))
            if strict is not None:
                As, Bs = [r for r in A if r.score >= 0.5], [r for r in B if r.score >= 0.5]
                strict.add(As, Bs, greedy_match(As, Bs, thr, True))
        key = "iou%g" % thr
        out[key] = {"same_label_all_rois": same.finish(), "class_agnostic": agn.finish()}
        if strict is not None:
            out[key]["strict_ge0.5_both"] = strict.finish()
    return out


# ----------------------------------------------------------------------------------------------------------------- masks
def mask_agreement(frames_a, frames_b):
    per, bad_geom, problems, missing = [], [], [], 0
    hist_a, hist_b = np.zeros(256, np.int64), np.zeros(256, np.int64)
    for fa, fb in zip(frames_a, frames_b):
        if fa.mask is None or fb.mask is None:
            missing += 1
            continue
        if fa.mask_problem or fb.mask_problem:
            problems.append({"stamp": fa.stamp, "a": fa.mask_problem, "b": fb.mask_problem})
        hist_a += np.bincount(fa.mask.reshape(-1), minlength=256)
        hist_b += np.bincount(fb.mask.reshape(-1), minlength=256)
        if fa.mask.shape != fb.mask.shape:
            bad_geom.append({"stamp": fa.stamp, "a": list(fa.mask.shape), "b": list(fb.mask.shape)})
            per.append(0.0)
            continue
        per.append(float((fa.mask == fb.mask).mean()))
    return {"frames": len(per), "frames_without_mask": missing, "agreement": stats(per), "agreement_mean": rnd(statistics.mean(per)) if per else None,
            "agreement_min": rnd(min(per)) if per else None, "geometry_mismatches": bad_geom[:8], "n_geometry_mismatches": len(bad_geom), "rle_problems": problems[:8],
            "n_rle_problems": len(problems),
            "class_pixels_a": {str(i): int(n) for i, n in enumerate(hist_a) if n}, "class_pixels_b": {str(i): int(n) for i, n in enumerate(hist_b) if n}}


# ----------------------------------------------------------------------------------------------------------------- format identity
def populated(v):
    if isinstance(v, (list, tuple, bytes, str)):
        return len(v) > 0
    if isinstance(v, (int, float, bool)):
        return v != 0 and v == v
    return v is not None


def pop_state(values):
    n = sum(1 for v in values if populated(v))
    return "never" if n == 0 else ("always" if n == len(values) else "some")


def field_profile(rois):
    """path -> {"state": never|some|always, "values": sorted value set when the field is discrete (<= 12 distinct, not floats)} over all ROIs of a run."""
    cols = collections.defaultdict(list)
    for r in rois:
        for k, v in r.extra.items():
            if k not in GEOMETRY_FIELDS:                   # the box itself: 0 is a legitimate value, its "population" is data, not format
                cols[k].append(v)
        cols["object.existence_probability"].append(r.score)
    out = {}
    for k, vals in sorted(cols.items()):
        d = {"state": pop_state(vals)}
        if all(isinstance(v, (int, bool, str)) or v is None for v in vals):
            vs = sorted({str(v) for v in vals})
            if len(vs) <= 12:
                d["values"] = vs
        out[k] = d
    return out


def format_identity(ra, rb):
    mism = []

    def cmp(what, a, b):
        if a != b:
            mism.append({"what": what, "a": a, "b": b})

    cmp("objects message type", ra.type_obj, rb.type_obj)
    cmp("mask message type", ra.type_mask, rb.type_mask)
    fa, fb = ra.frames, rb.frames
    cmp("objects frame_id set", sorted({f.frame_id for f in fa}), sorted({f.frame_id for f in fb}))
    cmp("mask frame_id set", sorted({f.mask_frame_id for f in fa if f.mask_frame_id is not None}), sorted({f.mask_frame_id for f in fb if f.mask_frame_id is not None}))
    cmp("offered QoS of the objects topic (bag metadata)", ra.qos_obj, rb.qos_obj)
    cmp("offered QoS of the mask topic (bag metadata)", ra.qos_mask, rb.qos_mask)
    for t in sorted(set(ra.pub_qos) & set(rb.pub_qos)):
        cmp("publisher QoS of %s" % t, ra.pub_qos[t], rb.pub_qos[t])
    pa, pb = ra.pub_qos, rb.pub_qos
    if pa and pb:
        missing = sorted(t for t in pa if t not in pb)
        if missing:
            mism.append({"what": "topics published by A and not by B", "a": missing, "b": None})
    ser_a, ser_b = set(ra.series), set(rb.series)
    if ser_a - ser_b:
        mism.append({"what": "debug topics recorded for A and not for B", "a": sorted(ser_a - ser_b), "b": None})
    for name, fr in (("A", fa), ("B", fb)):
        stamps = [f.stamp for f in fr]
        if any(y <= x for x, y in zip(stamps, stamps[1:])):
            mism.append({"what": "header stamps not strictly increasing in %s" % name, "a": None, "b": None})
    ga, gb = {tuple(sorted((k, str(v)) for k, v in (f.mask_geom or {}).items() if k != "data_len")) for f in fa if f.mask_geom}, \
        {tuple(sorted((k, str(v)) for k, v in (f.mask_geom or {}).items() if k != "data_len")) for f in fb if f.mask_geom}
    cmp("mask Image geometry (height, width, encoding, step, endianness)", sorted(ga), sorted(gb))
    cmp("mask RLE valid in every frame (runs sum to height * width)", all(not f.mask_problem for f in fa), all(not f.mask_problem for f in fb))
    ids_ok = lambda frames: all(int(f.mask.max()) < SEG_CLASSES for f in frames if f.mask is not None and f.mask.size)      # noqa: E731
    cmp("every mask class id is below %d (the segmentation head has %d classes)" % (SEG_CLASSES, SEG_CLASSES), ids_ok(fa), ids_ok(fb))
    prof_a, prof_b = field_profile([r for f in fa for r in f.rois]), field_profile([r for f in fb for r in f.rois])
    for k in sorted(set(prof_a) | set(prof_b)):
        a, b = prof_a.get(k), prof_b.get(k)
        if a is None or b is None:
            if (a or b)["state"] != "never":
                mism.append({"what": "field %s exists in only one run" % k, "a": a, "b": b})
        elif a != b:
            mism.append({"what": "field %s" % k, "a": a, "b": b})
    labels = (sorted({r.label for f in fa for r in f.rois}), sorted({r.label for f in fb for r in f.rois}))
    extra_tt = sorted(s for s in ser_b - ser_a if s.startswith("tt/"))
    return {"identical": not mism, "mismatches": mism[:40], "n_mismatches": len(mism), "label_sets": {"a": [label_name(x) for x in labels[0]], "b": [label_name(x) for x in labels[1]]},
            "extra_debug_topics_in_b": extra_tt, "objects_fields_checked": len(prof_a)}


# ----------------------------------------------------------------------------------------------------------------- timing
def gap_stats(ts_ns):
    if len(ts_ns) < 3:
        return None
    gaps = [(b - a) / 1e6 for a, b in zip(ts_ns, ts_ns[1:])]
    span = (ts_ns[-1] - ts_ns[0]) / 1e9
    out = {"n": len(ts_ns), "span_s": rnd(span, 3), "mean_rate_hz": rnd((len(ts_ns) - 1) / span, 4) if span > 0 else None, "period_ms_p50": rnd(pct(gaps, .5), 3),
           "period_ms_p95": rnd(pct(gaps, .95), 3), "period_ms_p99": rnd(pct(gaps, .99), 3), "period_ms_max": rnd(max(gaps), 3), "period_ms_min": rnd(min(gaps), 3)}
    for lim in OVER_MS:
        out["gaps_over_%gms" % lim] = sum(1 for g in gaps if g > lim)
    return out


def missing_in_span(stamps_ns):
    if len(stamps_ns) < 3:
        return None
    s = sorted(stamps_ns)
    gaps = [b - a for a, b in zip(s, s[1:])]
    med = statistics.median(gaps)
    if med <= 0:
        return None
    return sum(int(round(g / med)) - 1 for g in gaps if g > 1.5 * med)


def run_summary(run, input_stamps=None):
    fr = run.frames
    out = {"label": run.label, "path": run.path, "source": run.source, "frames": len(fr), "duplicate_stamps_dropped": run.duplicates,
           "masks_without_objects_message": run.masks_without_objects, "empty_messages": sum(1 for f in fr if not f.rois), "message_type_objects": run.type_obj,
           "message_type_mask": run.type_mask, "offered_qos_objects": run.qos_obj, "offered_qos_mask": run.qos_mask, "publisher_qos": run.pub_qos,
           "frame_ids": sorted({f.frame_id for f in fr if f.frame_id is not None}), "rois_per_frame": stats([len(f.rois) for f in fr], 3),
           "rois_total": sum(len(f.rois) for f in fr), "topic_message_counts": dict(sorted(run.topic_counts.items()))}
    labels = collections.Counter(label_name(r.label) for f in fr for r in f.rois)
    out["rois_by_label"] = dict(sorted(labels.items()))
    if fr:
        out["first_stamp_ns"], out["last_stamp_ns"] = fr[0].stamp, fr[-1].stamp
    out["stamp_period"] = gap_stats([f.stamp for f in fr])
    out["receive_period"] = gap_stats([f.t_bag for f in fr if f.t_bag is not None])
    out["frames_missing_inside_stamp_span"] = missing_in_span([f.stamp for f in fr])
    if input_stamps:
        got = {f.stamp for f in fr}
        out["input_frames"] = len(input_stamps)
        out["missing_from_input"] = sum(1 for s in input_stamps if s not in got)
        first = fr[0].stamp if fr else None
        out["missing_from_input_after_first_output"] = sum(1 for s in input_stamps if first is not None and s >= first and s not in got)
        out["input_stamps_not_output"] = [s for s in input_stamps if s not in got][:10]
    series = {}
    for k, v in sorted(run.series.items()):
        series[k] = {"n": len(v), "first": rnd(v[0]) if v else None, "all": stats(v, 4), "after_first": stats(v[1:], 4)}
    out["debug_series"] = series
    return out


def read_input_stamps(path):
    """Header stamps (ns) of the images of an input bag (needs ROS); the topic is the one with sensor_msgs/msg/Image and `image` in its name."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    topic = "/sensing/camera/camera0/image_rect_color"
    if topic not in types:
        cand = [t for t, ty in types.items() if ty == "sensor_msgs/msg/Image"]
        if len(cand) != 1:
            raise ValueError("cannot tell which topic of %s is the camera image (%s)" % (path, cand))
        topic = cand[0]
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    cls = get_message(types[topic])
    out = []
    while reader.has_next():
        _n, data, _t = reader.read_next()
        out.append(stamp_ns(deserialize_message(data, cls).header.stamp))
    return out


# ----------------------------------------------------------------------------------------------------------------- one pair
def compare_pair(ra, rb, cfg):
    sa = {f.stamp: f for f in ra.frames}
    sb = {f.stamp: f for f in rb.frames}
    common = sorted(set(sa) & set(sb))
    only_a, only_b = sorted(set(sa) - set(sb)), sorted(set(sb) - set(sa))
    fa, fb = [sa[s] for s in common], [sb[s] for s in common]
    start = max(ra.frames[0].stamp, rb.frames[0].stamp) if ra.frames and rb.frames else None
    res = {"a": ra.label, "b": rb.label, "frames_paired": len(common), "a_only": len(only_a), "b_only": len(only_b),
           "a_only_from_common_start": sum(1 for s in only_a if start is not None and s >= start), "b_only_from_common_start": sum(1 for s in only_b if start is not None and s >= start),
           "a_only_stamps": only_a[:10], "b_only_stamps": only_b[:10],
           "first_stamp_a": ra.frames[0].stamp if ra.frames else None, "first_stamp_b": rb.frames[0].stamp if rb.frames else None}
    res["matching"] = match_variants(fa, fb, cfg["ious"])
    res["mask"] = mask_agreement(fa, fb)
    res["format"] = format_identity(ra, rb)
    res["frames_a_rois"], res["frames_b_rois"] = sum(len(f.rois) for f in fa), sum(len(f.rois) for f in fb)
    res["_per_frame"] = [(f1.stamp, len(f1.rois), len(f2.rois), len(greedy_match(f1.rois, f2.rois, cfg["ious"][0], True)),
                          float((f1.mask == f2.mask).mean()) if f1.mask is not None and f2.mask is not None and f1.mask.shape == f2.mask.shape else None) for f1, f2 in zip(fa, fb)]
    return res


def parse_pairs(specs, labels):
    pairs = []
    for s in specs:
        parts = s.split(":")
        if len(parts) not in (2, 3) or parts[0] not in labels or parts[1] not in labels:
            raise ValueError("--pair wants B:A[:KIND] with both labels among --run (%s), got '%s'" % (", ".join(labels), s))
        kind = parts[2] if len(parts) == 3 else "cross"
        if kind not in ("cross", "noise", "floor", "other"):
            raise ValueError("--pair KIND must be cross, noise, floor or other, got '%s'" % kind)
        pairs.append((parts[0], parts[1], kind))
    return pairs


def compare_runs(runs, pairs, cfg, input_stamps=None):
    by = {r.label: r for r in runs}
    if not pairs:
        pairs = [(r.label, runs[0].label, "other") for r in runs[1:]]
    res = {"config": {"ious": list(cfg["ious"]), "primary_iou": cfg["ious"][0], "matching": "ALL ROIs of both lists, same Autoware label, A in descending score, highest IoU >= threshold, no second score band"},
           "runs": {r.label: run_summary(r, input_stamps) for r in runs}, "pairs": []}
    for b, a, kind in pairs:
        p = compare_pair(by[a], by[b], cfg)
        p["kind"] = kind
        res["pairs"].append(p)
    return res


# ----------------------------------------------------------------------------------------------------------------- output
def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(fmt(c) if not isinstance(c, str) else c for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_md(res):
    L = ["# YOLOX comparison", "",
         "Matching: " + res["config"]["matching"] + ". IoU thresholds " + ", ".join("%g" % x for x in res["config"]["ious"]) + " (the first is the primary one).", ""]
    L += ["## Runs", ""]
    rows = []
    for lab, s in res["runs"].items():
        rp = s.get("receive_period") or {}
        rows.append([lab, s["frames"], s["rois_total"], fmt((s["rois_per_frame"] or {}).get("p50"), 1), fmt(rp.get("mean_rate_hz"), 3), fmt(rp.get("period_ms_p50"), 1), fmt(rp.get("period_ms_p99"), 1),
                     fmt(rp.get("period_ms_max"), 1), s.get("missing_from_input", "-"), s["frames_missing_inside_stamp_span"]])
    L += [table(["run", "frames", "ROIs", "ROIs/frame p50", "rate Hz", "period p50 ms", "p99 ms", "max ms", "missing from input", "missing in span"], rows), ""]
    for p in res["pairs"]:
        L += ["## %s against %s (%s)" % (p["b"], p["a"], p["kind"]), "",
              "frames paired %d, only in A %d (from the common start %d), only in B %d (from the common start %d); ROIs A %d, B %d" % (
                  p["frames_paired"], p["a_only"], p["a_only_from_common_start"], p["b_only"], p["b_only_from_common_start"], p["frames_a_rois"], p["frames_b_rois"]), ""]
        rows = []
        for key, m in p["matching"].items():
            for var, v in m.items():
                sd = v["score_diff"]
                rows.append(["%s %s" % (key, var), v["n_a"], v["n_b"], v["matched"], fmt(v["recall"], 4), fmt(v["precision"], 4), fmt(sd.get("p50"), 4), fmt(sd.get("p95"), 4), fmt(sd.get("max"), 4),
                             fmt(v["label_agreement"], 4), fmt(v["per_frame_recall_min"], 3), fmt(v["per_frame_precision_min"], 3)])
        L += [table(["matching", "A", "B", "matched", "recall", "precision", "score diff p50", "p95", "max", "label agreement", "min frame recall", "min frame precision"], rows), ""]
        mk = p["mask"]
        pfm = [x[4] for x in p["_per_frame"] if x[4] is not None]
        L += ["Mask agreement over %d frames: mean %s, min %s, p5 %s; geometry mismatches %d, RLE problems %d" % (
            mk["frames"], fmt(mk["agreement_mean"], 5), fmt(mk["agreement_min"], 5), fmt(pct(pfm, 0.05) if pfm else None, 5), mk["n_geometry_mismatches"], mk["n_rle_problems"]), ""]
        f = p["format"]
        L += ["Format identity: **%s** (%d mismatches; %d object fields checked); label sets A %s, B %s" % ("IDENTICAL" if f["identical"] else "DIFFERENT", f["n_mismatches"], f["objects_fields_checked"],
                                                                                                         f["label_sets"]["a"], f["label_sets"]["b"])]
        for mm in f["mismatches"][:10]:
            L.append("- %s: A %s, B %s" % (mm["what"], json.dumps(mm["a"])[:160], json.dumps(mm["b"])[:160]))
        if f["extra_debug_topics_in_b"]:
            L.append("- extra debug topics in B: " + ", ".join(f["extra_debug_topics_in_b"]))
        L.append("")
    L += ["## Node timing topics (ms)", ""]
    rows = []
    for lab, s in res["runs"].items():
        for k, v in s["debug_series"].items():
            a = v["after_first"]
            rows.append([lab, k, v["n"], fmt(a.get("p50"), 3), fmt(a.get("p95"), 3), fmt(a.get("p99"), 3), fmt(a.get("max"), 3), fmt(v["first"], 3)])
    L += [table(["run", "topic", "n", "p50", "p95", "p99", "max", "first sample"], rows), ""]
    return "\n".join(L)


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog="See the module docstring for the matching semantics.")
    ap.add_argument("cmd", nargs="?", choices=("dump",), help="dump: write run files from bags")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--pair", action="append", default=[])
    ap.add_argument("--input-bag", default=None)
    ap.add_argument("--iou", default=",".join("%g" % x for x in DEFAULT_IOUS))
    ap.add_argument("--json")
    ap.add_argument("--md")
    ap.add_argument("--csv")
    ap.add_argument("--out", help="dump: the directory of the run file")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    try:
        ious = tuple(float(x) for x in a.iou.split(","))
    except ValueError:
        ap.error("--iou wants numbers separated by commas")
    if not ious or any(not 0 < x <= 1 for x in ious):
        ap.error("--iou thresholds must lie in (0, 1]")
    runs = []
    for spec in a.run:
        if "=" not in spec:
            ap.error("--run wants LABEL=PATH, got '%s'" % spec)
        label, path = spec.split("=", 1)
        try:
            runs.append(read_run(label, path))
        except (ValueError, OSError, KeyError) as e:
            print("compare_yolox.py: %s: %s" % (label, e), file=sys.stderr)
            return 2
    if a.cmd == "dump":
        if len(runs) != 1 or not a.out:
            ap.error("dump wants exactly one --run and --out DIR")
        write_run_file(runs[0], a.out)
        print("wrote %s/%s and %s (%d frames)" % (a.out, RUN_FILE, MASK_FILE, len(runs[0].frames)))
        return 0
    if len(runs) < 2:
        ap.error("at least two --run LABEL=PATH are needed")
    if len({r.label for r in runs}) != len(runs):
        ap.error("run labels must be distinct")
    try:
        pairs = parse_pairs(a.pair, [r.label for r in runs])
    except ValueError as e:
        ap.error(str(e))
    input_stamps = None
    if a.input_bag:
        try:
            input_stamps = read_input_stamps(a.input_bag)
        except Exception as e:  # noqa: BLE001
            print("compare_yolox.py: input bag: %s" % e, file=sys.stderr)
            return 2
    res = compare_runs(runs, pairs, {"ious": ious}, input_stamps)
    pf = {i: p.pop("_per_frame") for i, p in enumerate(res["pairs"])}
    md = render_md(dict(res, pairs=[dict(p, _per_frame=pf[i]) for i, p in enumerate(res["pairs"])]))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(md + "\n")
    if a.csv:
        os.makedirs(a.csv, exist_ok=True)
        for i, p in enumerate(res["pairs"]):
            write_csv(os.path.join(a.csv, "frames_%s_vs_%s.csv" % (p["b"], p["a"])), ["stamp_ns", "rois_a", "rois_b", "matched_same_label_iou_primary", "mask_agreement"], pf[i])
    if not a.quiet:
        print(md)
    return 0


# ----------------------------------------------------------------------------------------------------------------- self-test
def _frame(stamp, rois, mask=None, t=None, fid="CAM_FRONT"):
    f = Frame(stamp, t, fid, rois)
    if mask is not None:
        f.mask, f.mask_stamp, f.mask_frame_id = mask, stamp, fid
        f.mask_geom = {"height": mask.shape[0], "width": mask.shape[1], "encoding": "mono8", "step": mask.shape[1], "is_bigendian": 0, "data_len": 5}
    return f


def _run(label, frames, **kw):
    r = RunData(label)
    r.frames = frames
    r.type_obj, r.type_mask = "tier4_perception_msgs/msg/DetectedObjectsWithFeature", "sensor_msgs/msg/Image"
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def selftest():
    n_ok = [0]

    def check(cond, what):
        n_ok[0] += 1
        print(("PASS " if cond else "FAIL ") + what)
        if not cond:
            raise SystemExit("selftest failed: " + what)

    # 1. RLE round trip and the node's layout (value byte, int32 little endian count)
    rng = np.random.default_rng(1)
    for shape in ((6, 9), (1, 1), (540, 960)):
        m = (rng.integers(0, 3, shape) * (rng.random(shape) > 0.5)).astype(np.uint8)
        dec, problem = rle_decode(rle_encode(m), *shape)
        check(problem is None and np.array_equal(dec, m), "RLE encode -> decode is the identity for a %dx%d mask" % shape)
    data = bytes([7]) + (5).to_bytes(4, "little") + bytes([2]) + (4).to_bytes(4, "little")
    dec, problem = rle_decode(data, 3, 3)
    check(problem is None and dec.reshape(-1).tolist() == [7] * 5 + [2] * 4, "RLE layout: 5-byte runs, uint8 value then int32 little-endian count, row-major")
    dec, problem = rle_decode(data, 3, 4)
    check(problem is not None and "sum to 9" in problem, "a run list that does not sum to height * width is reported")
    check(rle_decode(b"\x01\x02\x03", 1, 1)[1] is not None, "an RLE payload that is not a multiple of 5 bytes is reported")
    # 2. IoU and the greedy matching
    a = Roi(0, 0, 10, 10, 1, 0.9)
    check(abs(iou(a, Roi(0, 0, 10, 10, 1, 0.5)) - 1.0) < 1e-12 and iou(a, Roi(20, 20, 5, 5, 1, 0.5)) == 0.0 and abs(iou(a, Roi(5, 0, 10, 10, 1, 0.5)) - 50 / 150) < 1e-12, "IoU: identical 1, disjoint 0, half overlap 1/3")
    A = [Roi(0, 0, 10, 10, 1, 0.9), Roi(50, 50, 20, 20, 7, 0.8), Roi(100, 100, 10, 10, 2, 0.4)]
    B = [Roi(1, 0, 10, 10, 1, 0.88), Roi(50, 50, 20, 20, 1, 0.81), Roi(300, 300, 5, 5, 3, 0.5)]
    pairs = greedy_match(A, B, 0.5, True)
    check([(i, j) for i, j, _ in pairs] == [(0, 0)], "same-label matching: A0 takes B0, the label flip A1 (PEDESTRIAN) vs B1 (CAR) is no match, A2 is missing")
    pairs = greedy_match(A, B, 0.5, False)
    check([(i, j) for i, j, _ in pairs] == [(0, 0), (1, 1)], "class-agnostic matching also matches the flipped ROI")
    # greedy by A score: the higher-scoring A ROI takes the contested B ROI even when the lower one overlaps it more
    A2 = [Roi(0, 0, 10, 10, 1, 0.5), Roi(2, 0, 10, 10, 1, 0.9)]
    B2 = [Roi(1, 0, 10, 10, 1, 0.7)]
    check([(i, j) for i, j, _ in greedy_match(A2, B2, 0.3, True)] == [(1, 0)], "A ROIs are taken in descending score: the 0.9 ROI takes the only B ROI")
    # a B ROI is used at most once
    A3 = [Roi(0, 0, 10, 10, 1, 0.9), Roi(0, 0, 10, 10, 1, 0.8)]
    check(len(greedy_match(A3, [Roi(0, 0, 10, 10, 1, 0.5)], 0.5, True)) == 1, "a B ROI is matched at most once")
    # 3. the matching variants and what enters them (the full-list versus strict ambiguity of Phase 3a, fixed)
    A = [Roi(0, 0, 10, 10, 1, 0.9), Roi(50, 50, 20, 20, 7, 0.45)]
    B = [Roi(0, 0, 10, 10, 1, 0.92), Roi(50, 50, 20, 20, 7, 0.55)]
    v = match_variants([_frame(1, A)], [_frame(1, B)], (0.5, 0.7))
    check(v["iou0.5"]["same_label_all_rois"]["recall"] == 1.0 and v["iou0.5"]["same_label_all_rois"]["n_a"] == 2, "the gated matching takes ALL ROIs of both lists (a 0.45 A ROI matches a 0.55 B ROI)")
    check(v["iou0.5"]["strict_ge0.5_both"]["n_a"] == 1 and v["iou0.5"]["strict_ge0.5_both"]["n_b"] == 2 and v["iou0.5"]["strict_ge0.5_both"]["recall"] == 1.0
          and v["iou0.5"]["strict_ge0.5_both"]["precision"] == 0.5, "the strict variant reduces BOTH lists to score >= 0.5 first (A keeps 1 ROI, B keeps 2)")
    check(abs(v["iou0.5"]["same_label_all_rois"]["score_diff"]["max"] - 0.1) < 1e-9, "score difference over the matched pairs (max 0.10)")
    check("iou0.7" in v and "strict_ge0.5_both" not in v["iou0.7"], "IoU 0.7 is reported next to 0.5 (the strict variant only at the primary threshold)")
    # sums over frames, not a mean of ratios
    f1 = _frame(1, [Roi(0, 0, 10, 10, 1, 0.9)] * 1)
    f2 = _frame(2, [Roi(0, 0, 10, 10, 1, 0.9), Roi(40, 40, 10, 10, 1, 0.8), Roi(80, 80, 10, 10, 1, 0.7), Roi(120, 120, 10, 10, 1, 0.6)])
    g1, g2 = _frame(1, [Roi(0, 0, 10, 10, 1, 0.9)]), _frame(2, [Roi(0, 0, 10, 10, 1, 0.9)])
    v = match_variants([f1, f2], [g1, g2], (0.5,))["iou0.5"]["same_label_all_rois"]
    check(v["n_a"] == 5 and v["matched"] == 2 and abs(v["recall"] - 0.4) < 1e-9 and abs(v["per_frame_recall_min"] - 0.25) < 1e-9, "recall is the sum over the frames (2/5), the per-frame minimum is reported (0.25)")
    # label agreement and confusion
    A = [Roi(0, 0, 10, 10, 1, 0.9), Roi(50, 50, 20, 20, 7, 0.8)]
    B = [Roi(0, 0, 10, 10, 1, 0.9), Roi(50, 50, 20, 20, 1, 0.8)]
    v = match_variants([_frame(1, A)], [_frame(1, B)], (0.5,))["iou0.5"]["class_agnostic"]
    check(v["matched"] == 2 and v["label_agreement"] == 0.5 and v["label_flips"] == 1 and v["confusion"][0]["a"] == "PEDESTRIAN" and v["confusion"][0]["b"] == "CAR",
          "class-agnostic matching reports label agreement 0.5 and the PEDESTRIAN -> CAR confusion")
    # 4. mask agreement
    m0 = np.zeros((4, 6), np.uint8)
    m1 = m0.copy()
    m1[0, :3] = 5
    ag = mask_agreement([_frame(1, [], m0), _frame(2, [], m0)], [_frame(1, [], m0), _frame(2, [], m1)])
    check(abs(ag["agreement_mean"] - (1.0 + 21 / 24) / 2) < 1e-9 and abs(ag["agreement_min"] - 21 / 24) < 1e-9, "mask agreement: fraction of equal pixels per frame, mean and min over the frames")
    ag = mask_agreement([_frame(1, [], m0)], [_frame(1, [], np.zeros((4, 7), np.uint8))])
    check(ag["n_geometry_mismatches"] == 1 and ag["agreement_mean"] == 0.0, "a mask of another geometry counts as agreement 0 and is listed")
    ag = mask_agreement([_frame(1, [])], [_frame(1, [], m0)])
    check(ag["frames_without_mask"] == 1 and ag["frames"] == 0, "a frame without a mask is counted, not averaged")
    # 5. format identity
    def fr(stamp, rois, mask):
        return _frame(stamp, rois, mask)
    ra = _run("a", [fr(1, [Roi(0, 0, 4, 4, 1, 0.9, {"object.classification": 1, "feature.roi.do_rectify": 0})], m0), fr(2, [], m0)], qos_obj={"reliability": "RELIABLE", "depth": "1"})
    rb = _run("b", [fr(1, [Roi(0, 0, 4, 4, 1, 0.8, {"object.classification": 1, "feature.roi.do_rectify": 0})], m0), fr(2, [], m0)], qos_obj={"reliability": "RELIABLE", "depth": "1"})
    check(format_identity(ra, rb)["identical"], "format check: equal types, QoS, geometry and populated fields are IDENTICAL")
    rz = _run("z", [fr(1, [Roi(9, 9, 5, 5, 1, 0.8, {"object.classification": 1, "feature.roi.do_rectify": 0, "feature.roi.x_offset": 9, "feature.roi.width": 5})], m0)], qos_obj=ra.qos_obj)
    ry = _run("y", [fr(1, [Roi(0, 0, 4, 4, 1, 0.8, {"object.classification": 1, "feature.roi.do_rectify": 0, "feature.roi.x_offset": 0, "feature.roi.width": 4})], m0)], qos_obj=ra.qos_obj)
    check(format_identity(ry, rz)["identical"], "format check: the box coordinates (0 versus non-zero) are data, not format")
    rb2 = _run("b", [fr(1, [Roi(0, 0, 4, 4, 1, 0.8, {"object.classification": 1, "feature.roi.do_rectify": 1})], m0), fr(2, [], m0)], qos_obj={"reliability": "RELIABLE", "depth": "1"})
    check(not format_identity(ra, rb2)["identical"], "format check: a changed field value set is a mismatch")
    rb3 = _run("b", rb.frames, qos_obj={"reliability": "BEST_EFFORT", "depth": "1"})
    check(not format_identity(ra, rb3)["identical"], "format check: another offered QoS is a mismatch")
    rb4 = _run("b", [fr(1, rb.frames[0].rois, m0), fr(2, [], np.zeros((4, 7), np.uint8))], qos_obj=ra.qos_obj)
    check(not format_identity(ra, rb4)["identical"], "format check: another mask geometry is a mismatch")
    rb5 = _run("b", rb.frames, qos_obj=ra.qos_obj)
    rb5.frames = [_frame(f.stamp, f.rois, f.mask, fid="other") for f in rb.frames]
    check(not format_identity(ra, rb5)["identical"], "format check: another frame_id is a mismatch")
    rb6 = _run("b", rb.frames, qos_obj=ra.qos_obj, series={"tt/roundtrip_ms": [1.0]})
    ra6 = _run("a", ra.frames, qos_obj=ra.qos_obj, series={"processing_time_ms": [1.0]})
    rb6.series["processing_time_ms"] = [2.0]
    fi = format_identity(ra6, rb6)
    check(fi["identical"] and fi["extra_debug_topics_in_b"] == ["tt/roundtrip_ms"], "format check: extra tt/* debug topics in B are allowed and listed")
    rb7 = _run("b", rb.frames, qos_obj=ra.qos_obj)
    check(not format_identity(ra6, rb7)["identical"], "format check: a debug topic of A that B does not publish is a mismatch")
    ti = parse_topic_info("=== ros2 topic info -v /x\nType: t\n\nPublisher count: 1\n\nNode name: tensorrt_yolox\nEndpoint type: PUBLISHER\nQoS profile:\n  Reliability: RELIABLE\n  History (Depth): KEEP_LAST (1)\n  Durability: VOLATILE\n"
                          "\nSubscription count: 1\n\nNode name: rec\nEndpoint type: SUBSCRIPTION\nQoS profile:\n  Reliability: BEST_EFFORT\n")
    check(ti == {"/x": {"reliability": "RELIABLE", "history": "KEEP_LAST", "depth": "1", "durability": "VOLATILE"}}, "topic_info.txt: the QoS of the node's PUBLISHER endpoints is parsed, subscriptions ignored")
    # 6. timing
    ts = [int(i * 100e6 + (7e6 if i == 5 else 0)) for i in range(20)]
    g = gap_stats(ts)
    check(g["n"] == 20 and abs(g["period_ms_max"] - 107.0) < 1e-6 and g["gaps_over_120ms"] == 0 and abs(g["mean_rate_hz"] - 19 / (ts[-1] / 1e9)) < 1e-3, "period statistics from receive times")
    check(missing_in_span([0, 100, 200, 400, 500, 600]) == 1 and missing_in_span([0, 100, 200, 300]) == 0, "frames missing inside the stamp span")
    # 7. a whole pair, the noise / floor kinds, the CSV frames, JSON round trip, markdown
    frames_a = [_frame(1000 + i, [Roi(10 * i, 0, 20, 20, 1, 0.9), Roi(0, 100, 30, 30, 7, 0.6)], m0, t=int(i * 100e6)) for i in range(5)]
    frames_b = [_frame(1000 + i, [Roi(10 * i + 1, 0, 20, 20, 1, 0.85)], m1, t=int(i * 100e6 + 3e6)) for i in (0, 1, 2, 3)]
    runs = [_run("trt", frames_a), _run("tt", frames_b), _run("trt2", [_frame(f.stamp, list(f.rois), f.mask, f.t_bag) for f in frames_a])]
    res = compare_runs(runs, parse_pairs(["tt:trt:cross", "trt2:trt:noise"], ["trt", "tt", "trt2"]), {"ious": (0.5, 0.7)}, input_stamps=[1000 + i for i in range(6)])
    p = res["pairs"][0]
    check(p["frames_paired"] == 4 and p["a_only"] == 1 and p["b_only"] == 0 and p["a_only_from_common_start"] == 1, "pair: 4 frames paired, 1 A-only frame counted")
    mt = p["matching"]["iou0.5"]["same_label_all_rois"]
    check(mt["n_a"] == 8 and mt["n_b"] == 4 and mt["matched"] == 4 and mt["recall"] == 0.5 and mt["precision"] == 1.0, "pair: recall 0.5 (the PEDESTRIAN ROI is not found), precision 1.0")
    check(abs(p["mask"]["agreement_mean"] - 21 / 24) < 1e-9, "pair: mask agreement 21/24")
    n = res["pairs"][1]
    check(n["kind"] == "noise" and n["matching"]["iou0.5"]["same_label_all_rois"]["recall"] == 1.0 and n["mask"]["agreement_mean"] == 1.0, "a repeat of identical data: the noise pair has recall 1 and mask agreement 1")
    check(res["runs"]["tt"]["missing_from_input"] == 2 and res["runs"]["trt"]["missing_from_input"] == 1, "frames of the input bag that a run did not publish are counted")
    pf = {i: q.pop("_per_frame") for i, q in enumerate(res["pairs"])}
    check(len(pf[0]) == 4 and pf[0][0][4] == 21 / 24, "per-frame rows (stamp, ROIs A, ROIs B, matched, mask agreement)")
    json.dumps(res)
    md = render_md(dict(res, pairs=[dict(q, _per_frame=pf[i]) for i, q in enumerate(res["pairs"])]))
    check("## tt against trt (cross)" in md and "recall" in md and "Format identity" in md, "markdown renders (tables, format line)")
    # 8. run files (dump -> read) keep everything the comparison needs
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp(prefix="compare_yolox_selftest_")
    try:
        r0 = runs[0]
        r0.qos_obj = {"reliability": "RELIABLE", "depth": "1"}
        write_run_file(r0, os.path.join(tmp, "r"))
        r1 = read_run("trt", os.path.join(tmp, "r"))
        res2 = compare_runs([r1, runs[1]], [("tt", "trt", "cross")], {"ious": (0.5, 0.7)})
        q = res2["pairs"][0]
        q.pop("_per_frame")
        check(q["matching"]["iou0.5"]["same_label_all_rois"] == p["matching"]["iou0.5"]["same_label_all_rois"] and abs(q["mask"]["agreement_mean"] - 21 / 24) < 1e-9 and r1.qos_obj == r0.qos_obj,
              "a run file written by dump reads back and gives the same numbers")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # 9. argument handling
    try:
        parse_pairs(["x:y"], ["a", "b"])
        check(False, "unknown labels in --pair are refused")
    except ValueError:
        check(True, "unknown labels in --pair are refused")
    try:
        parse_pairs(["a:b:weird"], ["a", "b"])
        check(False, "an unknown pair kind is refused")
    except ValueError:
        check(True, "an unknown pair kind is refused")
    print("selftest: %d checks passed" % n_ok[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
