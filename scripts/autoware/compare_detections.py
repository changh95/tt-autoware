#!/usr/bin/env python3
"""compare_detections.py - compare the CenterPoint detection lists (autoware_perception_msgs/DetectedObjects) of two or more recorded runs that
had IDENTICAL input (Phase 3: TensorRT versus the TT backend, TensorRT versus TensorRT = the noise floor, base versus tiny).

USAGE (inside a ROS container, ROS sourced: `scripts/autoware/replay_cp.sh --compare ...` starts one; the metric code needs no ROS)
    python3 compare_detections.py --run LABEL=BAG [--run LABEL=BAG ...] [--pair B:A[:KIND] ...] [--topic T] [--debug-prefix P]
            [--dist 0.25,0.5,1.0,2.0] [--primary-dist 0.5] [--iou 0.3,0.5,0.7] [--primary-iou 0.5]
            [--json OUT.json] [--md OUT.md] [--csv DIR] [--quiet]
    python3 compare_detections.py --selftest [--no-ros]      synthetic data only, needs no ROS (run on any host python3)
    --run     a rosbag2 directory of the detection topic (the replay_bag/ of replay_cp.sh, or the replay output directory that contains it), with a label
    --pair    "B vs A": A is the baseline (the reference rows of the matching), B is compared against it. KIND is cross (default), noise or other.
              The NOISE FLOOR design: the same-backend repeat pair (e.g. --pair trt2:trt:noise, TensorRT against TensorRT of the same input) is
              reported next to the cross pair (--pair tt:trt:cross), because TensorRT itself is not deterministic (std::rand() shuffle of the points of
              over-full pillars, time-seeded), so a match rate below 1.0 between two TensorRT runs is the floor of what any other backend can reach.
              Default (no --pair): every later run against the first one, kind other.
    --topic   the detection topic (default /perception/object_recognition/detection/centerpoint/objects)
    --debug-prefix   Float64Stamped timing topics of the node (default .../lidar_centerpoint/debug/): processing_time_ms, cyclic_time_ms,
              pipeline_latency_ms and, TT only, tt/roundtrip_ms, tt/server_total_ms, tt/request_bytes, tt/num_points
    exact stamps only: frames are paired by EQUAL header.stamp (the node copies the input cloud's header); A-only and B-only counts are reported and
    the stamps of the first few are listed. Nothing is dropped silently (duplicate stamps and empty messages are counted too). The start-up transition is
    reported separately: a node publishes only from the first cloud that has a TF, and while it waits for the TF in its callback the subscription queue
    overflows, so which of the first frames each run publishes depends on timing: first_stamp_a/b, start_skew_ms_b_minus_a, and A-only / B-only counted
    FROM THE COMMON START (the later of the two first published stamps) on.

WHAT IS COMPARED (per pair of runs, on the paired frames)
    Matching: greedy by score, class aware (the model card's own rule: the A rows in descending score order each take the cheapest unused B row of
    the SAME label; accepted when the BEV centre distance is within the threshold). Done at every --dist threshold, and the same with BEV IoU of the
    rotated boxes (accepted when IoU >= the threshold; the IoU is computed by convex polygon clipping, not by an axis-aligned approximation).
    Recall of B against A = matched A objects / A objects, precision = matched B objects / B objects, both per score band: an object counts in a
    band by ITS OWN run's score (A score for recall, B score for precision); the matching itself is done on the full lists. Bands: all, lt0.5, ge0.5
    (the Phase 3 criterion band), 0.5-0.7, 0.7-0.9, ge0.9. Per class (same matching) too.
    Matched pairs (at --primary-dist, class aware): centre error (BEV, z, 3D), size error (length, width, height; absolute and relative), yaw error
    (wrapped absolute, and modulo pi), BEV IoU, score error, velocity error (only when either object has has_twist), all as n / median / p95 / max.
    Class agreement: a second, class-AGNOSTIC matching at --primary-dist; the share of matched pairs with equal labels and the confusion pairs.
    Message-format identity: message type string, frame_id set, header stamp order, QoS offered in the bag metadata, and the population state of every
    field (never / some / always populated, per run; discrete fields as value sets, orientation_availability per class), plus the same field states
    compared object by object on the matched pairs. A field populated in one run and empty in the other, or different value sets, is a mismatch.
    Timing of the output: period p50/p95/p99/max, mean rate and the number of gaps above 120 / 150 ms, from the header stamps (the input cadence, the
    same in both runs) and from the bag RECEIVE times (the real output cadence when the recorder ran on the wall clock), frames missing inside
    the stamp span, and the node's own timing topics (median / p95 / p99 / max, first sample separately).
    Output: markdown on stdout (and --md), JSON with --json, per-frame and per-matched-object CSV per pair with --csv DIR.

PROFILES (Phase 3c, BEVDet; the default profile `centerpoint` is the tool exactly as before: same numbers, same JSON keys, same markdown)
    --profile bevdet   the camera 3D detector autoware_tensorrt_bevdet (docs/phase3/bevdet-design.md 8.2, docs/phase3/bevdet-reference.md):
        score bands all / lt0.2 / ge0.2 (the criterion band: the BEVDet card's rule counts a reference box with score >= 0.2 as recalled when a same-class box of the other run
        lies within the radius WHATEVER its score above the decode threshold 0.1, so the runs are made with the node threshold 0.1 and the 0.2 band is applied here) / 0.2-0.5 / ge0.5 / ge0.9;
        radius 0.5 m primary, 0.25 / 1.0 / 2.0 m reported (the 0.5 to 1.0 m difference is the NMS-winner-moves-to-the-neighbouring-BEV-cell rate); default topic /bboxes, no debug timing topics;
        extra blocks in every comparison: `strict` (both lists cut at 0.2 before matching), `card_rule` (two independent greedy matchings of the card: recall of A >= 0.2 into all of B,
        precision of B >= 0.2 into all of A, max / p95 score error of the recalled pairs), `bevdet_velocity` (velocity VECTOR error: the node publishes twist.linear.x = |v| and
        twist.angular.z = 2 (atan2(vy, vx) - yaw), so theta = angular.z / 2 + yaw and (vx, vy) = |v| (cos theta, sin theta)), and `per_frame` (one row per output index and the first-8-versus-later
        summary: the 8-slot history fills over the first 8 outputs).
    --per-frame / --velocity-vector / --strict / --card-rule   switch those blocks on for any profile (default profile: off, so its output does not change)
    --frame0-ns NS --frame-step K --expect-frames N   frame index = round((stamp - frame0) / A's median period), default frame0 = the first stamp of either run; K labels the key frame (BEVDet: 5 = every
        5th frame of the 10 Hz sequence); N = the outputs expected (BEVDet: 15 of 16 key frames): the comparison is complete only when all N are paired
    --run LABEL=DIR   DIR is a rosbag2 directory, or a RUN-FILE directory (detections_run.json, written by write_run_file(): ref_bevdet_cpu.py, the fp32 CPU reference), or a directory with the
        probe recorder's bboxes.jsonl (bevdet_recorder.py; the object fields are read at full precision, the format-identity fields it does not record are filled with the node's own values)

Exit codes: 0 done, 2 usage or unreadable bag. Percentile = sorted value at index round(q * (n - 1)) (the convention of compare_trajectories.py).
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

DEF_TOPIC = "/perception/object_recognition/detection/centerpoint/objects"
DEF_DEBUG_PREFIX = "/perception/object_recognition/detection/centerpoint/lidar_centerpoint/debug/"
DIAG = "/diagnostics"
LABELS = {0: "UNKNOWN", 1: "CAR", 2: "TRUCK", 3: "BUS", 4: "TRAILER", 5: "MOTORCYCLE", 6: "BICYCLE", 7: "PEDESTRIAN", 8: "ANIMAL", 9: "HAZARD",
          10: "OVER_DRIVABLE", 11: "UNDER_DRIVABLE"}
BANDS = (("all", 0.0, math.inf), ("lt0.5", 0.0, 0.5), ("ge0.5", 0.5, math.inf), ("0.5-0.7", 0.5, 0.7), ("0.7-0.9", 0.7, 0.9), ("ge0.9", 0.9, math.inf))
CRIT_BAND = "ge0.5"
CRIT_LO = 0.5                         # the lower score edge of CRIT_BAND
MD_BANDS = ("all", "ge0.5", "lt0.5", "0.5-0.7", "0.7-0.9", "ge0.9")       # the order of the bands in the markdown tables
DIAG_FILTER = "centerpoint"           # /diagnostics statuses of the node are the ones whose name contains this ("" = none are read)
MD_TITLE = "CenterPoint detection comparison"
PROFILE = "centerpoint"
DEF_TOPIC_BEVDET = "/bboxes"
PROFILES = {
    "centerpoint": {"bands": BANDS, "crit_band": "ge0.5", "crit_lo": 0.5, "md_bands": MD_BANDS, "diag_filter": "centerpoint", "title": MD_TITLE, "topic": DEF_TOPIC,
                    "debug_prefix": DEF_DEBUG_PREFIX, "extras": (), "primary_dist": 0.5},
    "bevdet": {"bands": (("all", 0.0, math.inf), ("lt0.2", 0.0, 0.2), ("ge0.2", 0.2, math.inf), ("0.2-0.5", 0.2, 0.5), ("ge0.5", 0.5, math.inf), ("ge0.9", 0.9, math.inf)),
               "crit_band": "ge0.2", "crit_lo": 0.2, "md_bands": ("all", "ge0.2", "lt0.2", "0.2-0.5", "ge0.5", "ge0.9"), "diag_filter": "", "title": "BEVDet detection comparison",
               "topic": DEF_TOPIC_BEVDET, "debug_prefix": "", "extras": ("strict", "card_rule", "velocity_vector", "per_frame"), "primary_dist": 0.5},
}
DEFAULT_DISTS = (0.25, 0.5, 1.0, 2.0)
DEFAULT_IOUS = (0.3, 0.5, 0.7)
OVER_MS = (120.0, 150.0)


# ----------------------------------------------------------------------------------------------------------------- numbers
def use_profile(name):
    """Switch the module to a profile of PROFILES (the bands, the criterion band, the markdown title and the /diagnostics filter). Returns the profile dict."""
    global BANDS, CRIT_BAND, CRIT_LO, MD_BANDS, DIAG_FILTER, MD_TITLE, PROFILE
    pr = PROFILES[name]
    BANDS, CRIT_BAND, CRIT_LO, MD_BANDS, DIAG_FILTER, MD_TITLE, PROFILE = pr["bands"], pr["crit_band"], pr["crit_lo"], pr["md_bands"], pr["diag_filter"], pr["title"], name
    return pr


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


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def label_name(i):
    return LABELS.get(int(i), "LABEL_%d" % int(i))


def ratio(num, den):
    return None if not den else num / den


# ----------------------------------------------------------------------------------------------------------------- objects and runs
class Obj:
    """One DetectedObject, reduced to what the comparison needs (all plain Python numbers)."""
    __slots__ = ("score", "label", "n_cls", "cls_prob", "x", "y", "z", "yaw", "qnorm", "q_default", "length", "width", "height", "shape_type", "n_foot",
                 "orient_av", "has_pos_cov", "has_twist", "has_twist_cov", "lin", "ang", "cov_nz", "tcov_nz", "nonfinite")

    def __init__(self, score=0.5, label=1, x=0.0, y=0.0, z=0.0, yaw=0.0, length=4.0, width=2.0, height=1.5, n_cls=1, cls_prob=1.0, shape_type=0, n_foot=0,
                 orient_av=0, has_pos_cov=False, has_twist=False, has_twist_cov=False, lin=(0.0, 0.0, 0.0), ang=(0.0, 0.0, 0.0), cov_nz=False,
                 tcov_nz=False, qnorm=1.0, q_default=False, nonfinite=False):
        self.score, self.label, self.x, self.y, self.z, self.yaw = float(score), int(label), float(x), float(y), float(z), float(yaw)
        self.length, self.width, self.height = float(length), float(width), float(height)
        self.n_cls, self.cls_prob, self.shape_type, self.n_foot, self.orient_av = n_cls, float(cls_prob), shape_type, n_foot, orient_av
        self.has_pos_cov, self.has_twist, self.has_twist_cov = bool(has_pos_cov), bool(has_twist), bool(has_twist_cov)
        self.lin, self.ang, self.cov_nz, self.tcov_nz = tuple(lin), tuple(ang), bool(cov_nz), bool(tcov_nz)
        self.qnorm, self.q_default, self.nonfinite = float(qnorm), bool(q_default), bool(nonfinite)


def obj_from_msg(o):
    """autoware_perception_msgs/DetectedObject -> Obj"""
    cls = list(o.classification)
    pose = o.kinematics.pose_with_covariance.pose
    q = pose.orientation
    tw = o.kinematics.twist_with_covariance.twist
    dim = o.shape.dimensions
    vals = [o.existence_probability, pose.position.x, pose.position.y, pose.position.z, q.x, q.y, q.z, q.w, dim.x, dim.y, dim.z,
            tw.linear.x, tw.linear.y, tw.linear.z, tw.angular.x, tw.angular.y, tw.angular.z]
    qn = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    return Obj(score=o.existence_probability, label=cls[0].label if cls else -1, x=pose.position.x, y=pose.position.y, z=pose.position.z,
               yaw=yaw_of(q.x, q.y, q.z, q.w) if qn > 0 else 0.0, length=dim.x, width=dim.y, height=dim.z, n_cls=len(cls),
               cls_prob=cls[0].probability if cls else 0.0, shape_type=int(o.shape.type), n_foot=len(o.shape.footprint.points),
               orient_av=int(o.kinematics.orientation_availability), has_pos_cov=o.kinematics.has_position_covariance, has_twist=o.kinematics.has_twist,
               has_twist_cov=o.kinematics.has_twist_covariance, lin=(tw.linear.x, tw.linear.y, tw.linear.z), ang=(tw.angular.x, tw.angular.y, tw.angular.z),
               cov_nz=any(c != 0.0 for c in o.kinematics.pose_with_covariance.covariance),
               tcov_nz=any(c != 0.0 for c in o.kinematics.twist_with_covariance.covariance), qnorm=qn,
               q_default=(q.x == 0.0 and q.y == 0.0 and q.z == 0.0 and q.w == 1.0), nonfinite=any(not math.isfinite(float(v)) for v in vals))


class Frame:
    __slots__ = ("stamp", "t_bag", "frame_id", "objs")

    def __init__(self, stamp, t_bag, frame_id, objs):
        self.stamp, self.t_bag, self.frame_id, self.objs = stamp, t_bag, frame_id, objs


class RunData:
    def __init__(self, label, path=""):
        self.label, self.path = label, path
        self.frames = []                 # Frame in bag order (first message of every stamp)
        self.duplicates = 0              # messages whose stamp was already seen (dropped, counted)
        self.type_str = None
        self.qos = None                  # {"reliability":..., "durability":..., "history":..., "depth":...} from metadata.yaml
        self.qos_text = None
        self.series = collections.defaultdict(list)    # debug topic suffix -> [value] in bag order
        self.series_topics = {}
        self.diag = []                   # (level, name, message)
        self.topic_counts = {}
        self.source = None               # free text: where the run came from (run files)
        self.meta = None                 # free dict: run-file metadata


def stamp_ns(s):
    return s.sec * 10 ** 9 + s.nanosec


RUN_FILE = "detections_run.json"
RUN_FORMAT = "ttaw-detections-run/1"
RECORDER_FILE = "bboxes.jsonl"
OBJ_FIELDS = ("score", "label", "x", "y", "z", "yaw", "length", "width", "height", "n_cls", "cls_prob", "shape_type", "n_foot", "orient_av", "has_pos_cov", "has_twist", "has_twist_cov", "lin", "ang",
              "cov_nz", "tcov_nz", "qnorm", "q_default", "nonfinite")


def write_run_file(run, out_dir, meta=None):
    """Write a run (frames of Obj) as <out_dir>/detections_run.json, the run-file format read_run() takes in place of a rosbag2 directory (the fp32 CPU reference has no bag)."""
    os.makedirs(out_dir, exist_ok=True)
    doc = {"format": RUN_FORMAT, "label": run.label, "source": run.source, "type": run.type_str, "qos": run.qos, "meta": meta or run.meta or {},
           "frames": [{"stamp": f.stamp, "frame_id": f.frame_id, "objs": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in ((k, getattr(o, k)) for k in OBJ_FIELDS)} for o in f.objs]} for f in run.frames]}
    with open(os.path.join(out_dir, RUN_FILE), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=0)
        fh.write("\n")


def read_run_file(label, path):
    doc = json.load(open(os.path.join(path, RUN_FILE), encoding="utf-8"))
    if doc.get("format") != RUN_FORMAT:
        raise ValueError("%s: not a %s run file" % (path, RUN_FORMAT))
    run = RunData(label, path)
    run.type_str, run.qos, run.source, run.meta = doc.get("type"), doc.get("qos"), doc.get("source"), doc.get("meta")
    seen = set()
    for f in doc["frames"]:
        if f["stamp"] in seen:
            run.duplicates += 1
            continue
        seen.add(f["stamp"])
        objs = []
        for d in f["objs"]:
            d = dict(d)
            d["lin"], d["ang"] = tuple(d["lin"]), tuple(d["ang"])
            o = Obj(score=d["score"], label=d["label"], x=d["x"], y=d["y"], z=d["z"], yaw=d["yaw"], length=d["length"], width=d["width"], height=d["height"])
            for k in OBJ_FIELDS:
                setattr(o, k, d[k])
            objs.append(o)
        run.frames.append(Frame(f["stamp"], None, f["frame_id"], objs))
    run.topic_counts = {"run file": len(run.frames)}
    return run


def read_recorder_jsonl(label, path):
    """The probe recorder's bboxes.jsonl (bevdet_recorder.py): full-precision objects in arrival order, with the receive wall time. The fields the recorder does not carry (shape type, footprint, covariance,
    classification count, the QoS) are filled with what the BEVDet node publishes, so the FORMAT verdict of such a run says nothing about the node: compare formats on rosbag2 directories."""
    run = RunData(label, path)
    run.type_str = "autoware_perception_msgs/msg/DetectedObjects"
    run.source = "probe recorder %s" % os.path.join(path, RECORDER_FILE)
    seen = set()
    for line in open(os.path.join(path, RECORDER_FILE), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        if m.get("kind") != "objects":
            continue
        if m["stamp_ns"] in seen:
            run.duplicates += 1
            continue
        seen.add(m["stamp_ns"])
        objs = []
        for o in m["objects"]:
            q = (o["qx"], o["qy"], o["qz"], o["qw"])
            qn = math.sqrt(sum(c * c for c in q))
            vals = [o["score"], o["x"], o["y"], o["z"], o["l"], o["w"], o["h"], o["vx"], o["vy"], o["vz"], o["wz"]] + list(q)
            objs.append(Obj(score=o["score"], label=o["label"], x=o["x"], y=o["y"], z=o["z"], yaw=yaw_of(*q) if qn > 0 else 0.0, length=o["l"], width=o["w"], height=o["h"], n_cls=1,
                            cls_prob=o.get("cls_prob", 1.0), shape_type=0, n_foot=0, orient_av=o.get("orient_av", 0), has_twist=o.get("has_twist", True), lin=(o["vx"], o["vy"], o["vz"]),
                            ang=(0.0, 0.0, o["wz"]), qnorm=qn, q_default=(q == (0.0, 0.0, 0.0, 1.0)), nonfinite=any(not math.isfinite(float(v)) for v in vals)))
        run.frames.append(Frame(m["stamp_ns"], int(m["t_recv_wall"] * 1e9) if m.get("t_recv_wall") else None, m.get("frame_id", "base_link"), objs))
    run.topic_counts = {"bboxes.jsonl": len(run.frames)}
    return run


def read_run(label, path, topic=DEF_TOPIC, debug_prefix=DEF_DEBUG_PREFIX):
    """Read the detection topic, the node's debug topics and /diagnostics of a rosbag2 directory (needs ROS: rosbag2_py, rclpy), or a run-file directory (detections_run.json), or a probe
    recorder directory (bboxes.jsonl, used only when the directory is no rosbag2 directory)."""
    if os.path.isfile(os.path.join(path, RUN_FILE)):
        return read_run_file(label, path)
    if os.path.isfile(os.path.join(path, "replay_bag", "metadata.yaml")):
        path = os.path.join(path, "replay_bag")
    meta = os.path.join(path, "metadata.yaml")
    if not os.path.isfile(meta) and os.path.isfile(os.path.join(path, RECORDER_FILE)):
        return read_recorder_jsonl(label, path)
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
    if topic not in types:
        raise ValueError("%s has no %s (topics: %s)" % (path, topic, ", ".join(sorted(types)) or "none"))
    run = RunData(label, path)
    run.type_str = types[topic]
    run.qos_text, run.qos = parse_offered_qos(text, topic)
    wanted = {topic} | ({t for t in types if t.startswith(debug_prefix)} if debug_prefix else set()) | ({DIAG} if DIAG in types and DIAG_FILTER else set())
    reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(wanted)))
    msgcls = {t: get_message(types[t]) for t in wanted}
    counts = collections.Counter()
    seen = set()
    while reader.has_next():
        t_name, data, t = reader.read_next()
        counts[t_name] += 1
        msg = deserialize_message(data, msgcls[t_name])
        if t_name == topic:
            s = stamp_ns(msg.header.stamp)
            if s in seen:
                run.duplicates += 1
                continue
            seen.add(s)
            run.frames.append(Frame(s, t, msg.header.frame_id, [obj_from_msg(o) for o in msg.objects]))
        elif t_name == DIAG:
            for st in msg.status:
                if DIAG_FILTER and DIAG_FILTER in st.name.lower():          # the node's own status ("lidar_centerpoint: centerpoint_trt"); the stack's other statuses are not ours
                    lv = st.level if isinstance(st.level, int) else st.level[0]
                    run.diag.append((int(lv), st.name, st.message))
        else:
            key = t_name[len(debug_prefix):]
            run.series[key].append(float(msg.data))
            run.series_topics[key] = t_name
    run.topic_counts = dict(counts)
    return run


def parse_offered_qos(meta_text, topic):
    """(text, {reliability, durability, history, depth}) of the offered QoS of `topic` from the rosbag2 metadata.yaml (best effort)."""
    i = meta_text.find("name: %s\n" % topic)
    if i < 0:
        return None, None
    seg = meta_text[i:i + 3000]
    j = seg.find("offered_qos_profiles:")
    if j < 0:
        return None, None
    block = seg[j:]
    block = block[:block.find("message_count")] if "message_count" in block else block      # this topic's entry ends at its message_count
    out = {}
    for key in ("reliability", "durability", "history", "depth"):
        mm = re.search(r"\b%s:\s*(\w+)" % key, block)
        if mm:
            out[key] = mm.group(1)
    return " ".join(block.split())[:300], (out or None)


# ----------------------------------------------------------------------------------------------------------------- geometry
def box_corners(x, y, length, width, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2.0, width / 2.0
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]     # counter-clockwise


def poly_area(p):
    s = 0.0
    for i in range(len(p)):
        x1, y1 = p[i]
        x2, y2 = p[(i + 1) % len(p)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def clip_polygon(subject, clipper):
    """Sutherland-Hodgman: `subject` clipped by the convex counter-clockwise polygon `clipper`."""
    out = list(subject)
    for i in range(len(clipper)):
        p, q = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        if not inp:
            break

        def inside(pt):
            return (q[0] - p[0]) * (pt[1] - p[1]) - (q[1] - p[1]) * (pt[0] - p[0]) >= -1e-12

        def cross_pt(a, b):
            dx, dy = b[0] - a[0], b[1] - a[1]
            ex, ey = q[0] - p[0], q[1] - p[1]
            den = dx * ey - dy * ex
            if abs(den) < 1e-18:
                return b
            t = ((p[0] - a[0]) * ey - (p[1] - a[1]) * ex) / den
            return (a[0] + t * dx, a[1] + t * dy)
        s = inp[-1]
        for e in inp:
            if inside(e):
                if not inside(s):
                    out.append(cross_pt(s, e))
                out.append(e)
            elif inside(s):
                out.append(cross_pt(s, e))
            s = e
    return out


def bev_iou(a, b):
    """IoU of the two oriented BEV rectangles (length along the yaw direction, width across) of Obj a and b."""
    if a.length <= 0 or a.width <= 0 or b.length <= 0 or b.width <= 0:
        return 0.0
    ra = 0.5 * math.hypot(a.length, a.width)
    rb = 0.5 * math.hypot(b.length, b.width)
    if math.hypot(a.x - b.x, a.y - b.y) > ra + rb:
        return 0.0
    inter = clip_polygon(box_corners(a.x, a.y, a.length, a.width, a.yaw), box_corners(b.x, b.y, b.length, b.width, b.yaw))
    ia = poly_area(inter) if len(inter) >= 3 else 0.0
    union = a.length * a.width + b.length * b.width - ia
    return ia / union if union > 0 else 0.0


# ----------------------------------------------------------------------------------------------------------------- matching
def greedy_match(A, B, cost, accept, same_label=True):
    """The model card's rule (ttaw smoke): A rows in descending score order (stable) each take the cheapest unused B row (of the same label when
    same_label); accepted when accept(cost). Returns [(index in A, index in B, cost)]."""
    used = [False] * len(B)
    out = []
    for i in sorted(range(len(A)), key=lambda k: -A[k].score):
        a = A[i]
        best, bc = -1, math.inf
        for j, b in enumerate(B):
            if used[j] or (same_label and b.label != a.label):
                continue
            c = cost(a, b)
            if c < bc:
                best, bc = j, c
        if best >= 0 and accept(bc):
            used[best] = True
            out.append((i, best, bc))
    return out


def dist_cost(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def iou_cost(a, b):
    return 1.0 - bev_iou(a, b)


def new_counters():
    return {name: {"n_a": 0, "m_a": 0, "n_b": 0, "m_b": 0} for name, _, _ in BANDS}


def count_into(cnt, A, B, pairs):
    ma = {i for i, _, _ in pairs}
    mb = {j for _, j, _ in pairs}
    for name, lo, hi in BANDS:
        c = cnt[name]
        for i, a in enumerate(A):
            if lo <= a.score < hi:
                c["n_a"] += 1
                c["m_a"] += i in ma
        for j, b in enumerate(B):
            if lo <= b.score < hi:
                c["n_b"] += 1
                c["m_b"] += j in mb


def finish_counters(cnt):
    out = {}
    for name, c in cnt.items():
        out[name] = {"n_a": c["n_a"], "matched_a": c["m_a"], "recall": rnd(ratio(c["m_a"], c["n_a"])), "n_b": c["n_b"], "matched_b": c["m_b"],
                     "precision": rnd(ratio(c["m_b"], c["n_b"]))}
    return out


# ----------------------------------------------------------------------------------------------------------------- format identity
POP_FIELDS = (   # (name, predicate on an Obj: is the field populated, i.e. non-default / non-empty / non-zero)
    ("existence_probability", lambda o: o.score > 0.0),
    ("classification (non-empty list)", lambda o: o.n_cls > 0),
    ("classification[0].probability", lambda o: o.cls_prob > 0.0),
    ("kinematics.pose.position.x", lambda o: o.x != 0.0),
    ("kinematics.pose.position.y", lambda o: o.y != 0.0),
    ("kinematics.pose.position.z", lambda o: o.z != 0.0),
    ("kinematics.pose.orientation (not the default identity)", lambda o: not o.q_default),
    ("kinematics.pose.orientation is a unit quaternion", lambda o: abs(o.qnorm - 1.0) < 1e-3),
    ("kinematics.pose_with_covariance.covariance", lambda o: o.cov_nz),
    ("kinematics.twist.linear", lambda o: any(v != 0.0 for v in o.lin)),
    ("kinematics.twist.angular", lambda o: any(v != 0.0 for v in o.ang)),
    ("kinematics.twist_with_covariance.covariance", lambda o: o.tcov_nz),
    ("shape.dimensions.x (length)", lambda o: o.length != 0.0),
    ("shape.dimensions.y (width)", lambda o: o.width != 0.0),
    ("shape.dimensions.z (height)", lambda o: o.height != 0.0),
    ("shape.footprint.points (non-empty)", lambda o: o.n_foot > 0),
)
DISC_FIELDS = (   # (name, value of an Obj; the value SET of a run is compared)
    ("classification.length", lambda o: o.n_cls),
    ("kinematics.has_position_covariance", lambda o: o.has_pos_cov),
    ("kinematics.has_twist", lambda o: o.has_twist),
    ("kinematics.has_twist_covariance", lambda o: o.has_twist_cov),
    ("shape.type", lambda o: o.shape_type),
    ("shape.footprint.points.length", lambda o: o.n_foot),
)
# kinematics.orientation_availability is compared per class (CAR/TRUCK/BUS/TRAILER get SIGN_UNKNOWN in the CenterPoint node, the rest UNAVAILABLE)


def all_objs(run):
    return [o for f in run.frames for o in f.objs]


def pop_state(objs, pred):
    n = len(objs)
    if n == 0:
        return "no data", 0, 0
    k = sum(1 for o in objs if pred(o))
    return ("never" if k == 0 else "always" if k == n else "some"), k, n


def run_format_profile(run):
    objs = all_objs(run)
    prof = {"objects": len(objs), "pop": {}, "disc": {}, "orient_av_by_class": {}, "nonfinite_objects": sum(1 for o in objs if o.nonfinite),
            "messages": len(run.frames), "empty_messages": sum(1 for f in run.frames if not f.objs), "frame_ids": sorted({f.frame_id for f in run.frames}),
            "stamps_non_decreasing": all(b.stamp >= a.stamp for a, b in zip(run.frames, run.frames[1:])), "message_type": run.type_str, "qos": run.qos}
    for name, pred in POP_FIELDS:
        st, k, n = pop_state(objs, pred)
        prof["pop"][name] = {"state": st, "populated": k, "of": n}
    for name, fn in DISC_FIELDS:
        prof["disc"][name] = sorted(collections.Counter(fn(o) for o in objs).items(), key=lambda kv: str(kv[0]))
    by_cls = collections.defaultdict(collections.Counter)
    for o in objs:
        by_cls[label_name(o.label)][o.orient_av] += 1
    prof["orient_av_by_class"] = {c: dict(sorted(v.items())) for c, v in sorted(by_cls.items())}
    return prof


def format_identity(ra, rb, pairs_objs):
    """Compare the format profiles of run A and run B and the field states of the matched object pairs. -> dict with a strict verdict."""
    pa, pb = run_format_profile(ra), run_format_profile(rb)
    diffs, notes = [], []
    if pa["message_type"] != pb["message_type"]:
        diffs.append("message type differs: %s vs %s" % (pa["message_type"], pb["message_type"]))
    if pa["frame_ids"] != pb["frame_ids"]:
        diffs.append("header.frame_id sets differ: %s vs %s" % (pa["frame_ids"], pb["frame_ids"]))
    if not pa["stamps_non_decreasing"] or not pb["stamps_non_decreasing"]:
        notes.append("header stamps are not non-decreasing in bag order in %s" % ("A" if not pa["stamps_non_decreasing"] else "B"))
    if pa["qos"] != pb["qos"] and (pa["qos"] is not None and pb["qos"] is not None):
        diffs.append("offered QoS in the bag metadata differs: %s vs %s" % (pa["qos"], pb["qos"]))
    elif pa["qos"] is None or pb["qos"] is None:
        notes.append("offered QoS not readable from the metadata of one of the bags")
    if pa["nonfinite_objects"] or pb["nonfinite_objects"]:
        diffs.append("objects with NaN/Inf values: A %d, B %d" % (pa["nonfinite_objects"], pb["nonfinite_objects"]))
    fields = {}
    for name, _ in POP_FIELDS:
        a, b = pa["pop"][name], pb["pop"][name]
        if "no data" in (a["state"], b["state"]):
            status = "no data"
        elif (a["state"] == "never") != (b["state"] == "never"):
            status = "MISMATCH (populated in one run, empty in the other)"
            diffs.append("field %s: A %s (%d of %d), B %s (%d of %d)" % (name, a["state"], a["populated"], a["of"], b["state"], b["populated"], b["of"]))
        elif a["state"] != b["state"]:
            status = "differs in degree (some vs always)"
            notes.append("field %s: A %s, B %s (both populated)" % (name, a["state"], b["state"]))
        else:
            status = "same"
        fields[name] = {"a": a, "b": b, "status": status}
    for name, _ in DISC_FIELDS:
        va, vb = {str(k) for k, _ in pa["disc"][name]}, {str(k) for k, _ in pb["disc"][name]}
        if not va or not vb:
            status = "no data"
        elif va != vb:
            status = "MISMATCH (value sets differ)"
            diffs.append("field %s: value sets differ, A %s, B %s" % (name, sorted(va), sorted(vb)))
        else:
            status = "same"
        fields[name] = {"a": pa["disc"][name], "b": pb["disc"][name], "status": status}
    oa, ob = pa["orient_av_by_class"], pb["orient_av_by_class"]
    oav = {}
    for c in sorted(set(oa) & set(ob)):
        sa, sb = set(oa[c]), set(ob[c])
        oav[c] = {"a": oa[c], "b": ob[c], "status": "same" if sa == sb else "MISMATCH (value sets differ)"}
        if sa != sb:
            diffs.append("kinematics.orientation_availability of class %s: A %s, B %s" % (c, sorted(sa), sorted(sb)))
    fields["kinematics.orientation_availability (per class, classes present in both runs)"] = {"a": oa, "b": ob, "status": "same" if all(
        v["status"] == "same" for v in oav.values()) else "MISMATCH (value sets differ)", "per_class": oav}
    # object by object on the matched pairs
    pairs_diff = collections.OrderedDict()
    npairs = len(pairs_objs)
    checks = [("orientation_availability", lambda a, b: a.orient_av == b.orient_av), ("shape.type", lambda a, b: a.shape_type == b.shape_type),
              ("classification.length", lambda a, b: a.n_cls == b.n_cls), ("has_position_covariance", lambda a, b: a.has_pos_cov == b.has_pos_cov),
              ("has_twist", lambda a, b: a.has_twist == b.has_twist), ("has_twist_covariance", lambda a, b: a.has_twist_cov == b.has_twist_cov),
              ("footprint empty-ness", lambda a, b: (a.n_foot > 0) == (b.n_foot > 0)), ("pose covariance populated", lambda a, b: a.cov_nz == b.cov_nz),
              ("twist covariance populated", lambda a, b: a.tcov_nz == b.tcov_nz),
              ("twist populated", lambda a, b: any(a.lin) == any(b.lin) and any(a.ang) == any(b.ang)),
              ("existence_probability populated", lambda a, b: (a.score > 0) == (b.score > 0))]
    for name, fn in checks:
        bad = sum(1 for a, b in pairs_objs if not fn(a, b))
        pairs_diff[name] = {"pairs_differing": bad, "of": npairs}
        if bad:
            diffs.append("matched pairs: %d of %d differ in %s" % (bad, npairs, name))
    strict = None if (not pa["objects"] or not pb["objects"]) else (not diffs)
    return {"strict_identical": strict, "differences": diffs, "notes": notes, "a_profile": {k: pa[k] for k in ("message_type", "frame_ids", "qos", "messages",
            "empty_messages", "objects", "stamps_non_decreasing")}, "b_profile": {k: pb[k] for k in ("message_type", "frame_ids", "qos", "messages",
            "empty_messages", "objects", "stamps_non_decreasing")}, "fields": fields, "matched_pairs_field_equality": pairs_diff}


# ----------------------------------------------------------------------------------------------------------------- timing of a run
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
    """Frames missing inside the stamp span: gaps above 1.5 median periods count round(gap / median) - 1 frames each."""
    if len(stamps_ns) < 3:
        return None
    s = sorted(stamps_ns)
    gaps = [b - a for a, b in zip(s, s[1:])]
    med = statistics.median(gaps)
    if med <= 0:
        return None
    return sum(int(round(g / med)) - 1 for g in gaps if g > 1.5 * med)


def run_summary(run):
    fr = run.frames
    out = {"label": run.label, "path": run.path, "frames": len(fr), "duplicate_stamps_dropped": run.duplicates, "empty_messages": sum(1 for f in fr if not f.objs),
           "message_type": run.type_str, "offered_qos": run.qos, "frame_ids": sorted({f.frame_id for f in fr}),
           "objects_per_frame": stats([len(f.objs) for f in fr], 3), "topic_message_counts": dict(sorted(run.topic_counts.items()))}
    if fr:
        out["first_stamp_ns"], out["last_stamp_ns"] = fr[0].stamp, fr[-1].stamp
    out["stamp_period"] = gap_stats([f.stamp for f in fr])
    out["receive_period"] = gap_stats([f.t_bag for f in fr if f.t_bag is not None])
    out["frames_missing_inside_stamp_span"] = missing_in_span([f.stamp for f in fr])
    series = {}
    for k, v in sorted(run.series.items()):
        series[k] = {"topic": run.series_topics.get(k), "n": len(v), "first": rnd(v[0]) if v else None, "all": stats(v, 4), "after_first": stats(v[1:], 4)}
    out["debug_series"] = series
    if run.diag:
        lv = collections.Counter(l for l, _, _ in run.diag)
        out["diagnostics"] = {"messages": len(run.diag), "levels": {{0: "OK", 1: "WARN", 2: "ERROR", 3: "STALE"}.get(k, str(k)): v for k, v in sorted(lv.items())},
                              "non_ok_messages": collections.Counter("%s: %s" % (n, m) for l, n, m in run.diag if l != 0).most_common(8)}
    return out


# ----------------------------------------------------------------------------------------------------------------- one pair of runs
def want_extra(name, cfg):
    """Optional result blocks (Phase 3c): on in the bevdet profile or by flag; off in the default profile, whose output must not change."""
    return name in (cfg.get("extras") or ())


def bevdet_velocity(o):
    """(vx, vy) of a BEVDet object from the DetectedObject twist as the node publishes it: linear.x = |v|, angular.z = 2 (atan2(vy, vx) - yaw), so atan2(vy, vx) = angular.z / 2 + yaw (exact: the
    node does not wrap)."""
    th = o.ang[2] / 2.0 + o.yaw
    return o.lin[0] * math.cos(th), o.lin[0] * math.sin(th)


def card_into(cnt, A, B, d):
    """The BEVDet card's agreement rule (host/agreement.py): every A box >= CRIT_LO takes the nearest unused same-label box of ALL of B within d (recall), every B box >= CRIT_LO takes one of ALL of A
    (precision): two independent greedy matchings; the score error is the one of the recalled pairs."""
    Ap = [a for a in A if a.score >= CRIT_LO]
    Bp = [b for b in B if b.score >= CRIT_LO]
    rec = greedy_match(Ap, B, dist_cost, lambda c: c <= d)
    pre = greedy_match(Bp, A, dist_cost, lambda c: c <= d)
    cnt["n_a"] += len(Ap)
    cnt["m_a"] += len(rec)
    cnt["n_b"] += len(Bp)
    cnt["m_b"] += len(pre)
    cnt["score_err"] += [abs(Ap[i].score - B[j].score) for i, j, _ in rec]


def per_frame_row(stamp, A, B, dists, pd):
    """One paired frame: object counts and the criterion-band recall / precision of the class-aware matching at the primary radius and at 1.0 m (when it is one of the radii)."""
    row = {"stamp": stamp, "n_a": len(A), "n_b": len(B), "n_a_crit": sum(1 for a in A if a.score >= CRIT_LO), "n_b_crit": sum(1 for b in B if b.score >= CRIT_LO)}
    for d in sorted({pd, 1.0} & set(dists)):
        pr = greedy_match(A, B, dist_cost, lambda c, d=d: c <= d)
        ma, mb = {i for i, _, _ in pr}, {j for _, j, _ in pr}
        row["m_a_crit@%g" % d] = sum(1 for i in ma if A[i].score >= CRIT_LO)
        row["m_b_crit@%g" % d] = sum(1 for j in mb if B[j].score >= CRIT_LO)
    return row


def per_frame_summary(rows, fa, fb, both, cfg, pd):
    """Per OUTPUT INDEX report. index = round((stamp - frame0) / period), frame0 = cfg frame0_ns or the first stamp of either run, period = the median stamp gap of A (else B). The 8-slot history ring of
    BEVDet fills over the first 8 outputs, so the first 8 are summarised apart from the rest; `complete` means every expected output is paired and no output is A-only or B-only."""
    allst = sorted(set(fa) | set(fb))
    gaps = [b - a for a, b in zip(sorted(fa), sorted(fa)[1:])] or [b - a for a, b in zip(sorted(fb), sorted(fb)[1:])]
    period = statistics.median(gaps) if gaps else None
    f0 = cfg.get("frame0_ns") if cfg.get("frame0_ns") is not None else (allst[0] if allst else None)
    step = cfg.get("frame_step") or 1
    exp = cfg.get("expect_frames")
    out_rows = []
    for r in sorted(rows, key=lambda r: r["stamp"]):
        idx = int(round((r["stamp"] - f0) / period)) if period and f0 is not None else None
        d = dict(r, index=idx, keyframe=None if idx is None else idx * step)
        for k in [k for k in d if k.startswith("m_a_crit@")]:
            dd = k.split("@")[1]
            d["recall@" + dd] = rnd(ratio(d[k], d["n_a_crit"]))
            d["precision@" + dd] = rnd(ratio(d["m_b_crit@" + dd], d["n_b_crit"]))
        out_rows.append(d)

    def agg(sel, dd):
        na, ma = sum(r["n_a_crit"] for r in sel), sum(r["m_a_crit@" + dd] for r in sel)
        nb, mb = sum(r["n_b_crit"] for r in sel), sum(r["m_b_crit@" + dd] for r in sel)
        return {"frames": len(sel), "n_a_crit": na, "recall": rnd(ratio(ma, na)), "n_b_crit": nb, "precision": rnd(ratio(mb, nb))}
    pdk = "%g" % pd
    groups = {}
    if pdk in {k.split("@")[1] for r in out_rows for k in r if k.startswith("m_a_crit@")}:
        groups = {"first_8_outputs_history_filling": agg([r for r in out_rows if r["index"] is not None and r["index"] < 8], pdk),
                  "outputs_8_and_later": agg([r for r in out_rows if r["index"] is not None and r["index"] >= 8], pdk)}
    idxs = {r["index"] for r in out_rows}
    res = {"criterion_band": CRIT_BAND, "primary_dist_m": pd, "frame0_ns": f0, "period_ms": rnd(period / 1e6, 3) if period else None, "frame_step": step, "expected_outputs": exp,
           "paired_outputs": len(both), "a_outputs": len(fa), "b_outputs": len(fb), "rows": out_rows, "history_groups": groups}
    if exp is not None:
        res["missing_indices"] = sorted(set(range(exp)) - idxs)
        res["complete"] = bool(len(both) == exp and len(fa) == exp and len(fb) == exp and not res["missing_indices"])
    return res


def err_stats(lists):
    return {k: stats(v) for k, v in lists.items()}


def compare_pair(ra, rb, cfg):
    """B against A (A = baseline). Returns (dict, private rows) with the private rows under the keys '_frames' and '_objects' (CSV)."""
    fa, fb = {f.stamp: f for f in ra.frames}, {f.stamp: f for f in rb.frames}
    both = sorted(set(fa) & set(fb))
    only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
    # start-up transition: a node can only publish from the first cloud that has a TF; while it waits for TF in its callback the subscription queue overflows, so which of the
    # first frames each run publishes depends on timing. The frames from the COMMON START (the later of the two first published stamps) on are the ones that must agree.
    first_a, first_b = (min(fa) if fa else None), (min(fb) if fb else None)
    common = max(first_a, first_b) if first_a is not None and first_b is not None else None
    gaps_a = [(y - x) / 1e6 for x, y in zip(sorted(fa), sorted(fa)[1:])]
    period_ms = statistics.median(gaps_a) if gaps_a else None
    a_only_after = [x for x in only_a if common is not None and x >= common]
    b_only_after = [x for x in only_b if common is not None and x >= common]
    skew_ms = (first_b - first_a) / 1e6 if common is not None else None
    dists, ious, pd, pi = cfg["dists"], cfg["ious"], cfg["primary_dist"], cfg["primary_iou"]
    cnt_d = {d: new_counters() for d in dists}
    cnt_i = {t: new_counters() for t in ious}
    per_class = collections.defaultdict(lambda: {"all": {"n_a": 0, "m_a": 0, "n_b": 0, "m_b": 0}, CRIT_BAND: {"n_a": 0, "m_a": 0, "n_b": 0, "m_b": 0}})
    err_all, err_crit = collections.defaultdict(list), collections.defaultdict(list)
    agn = {"matched": 0, "same_label": 0, "confusion": collections.Counter(), "n_a": 0, "n_b": 0}
    rows_f, rows_o, pair_objs = [], [], []
    unmatched_a_scores, unmatched_b_scores = [], []
    empty_vs_non = 0
    na_total = nb_total = 0
    na_list, nb_list = [], []
    pf_rows, vel_vec, vel_vec_crit = [], [], []
    strict_cnt = {d: {"n_a": 0, "m_a": 0, "n_b": 0, "m_b": 0} for d in dists}
    card_cnt = {d: {"n_a": 0, "m_a": 0, "n_b": 0, "m_b": 0, "score_err": []} for d in dists}
    for s in both:
        A, B = fa[s].objs, fb[s].objs
        na_total += len(A)
        nb_total += len(B)
        na_list.append(len(A))
        nb_list.append(len(B))
        if bool(A) != bool(B):
            empty_vs_non += 1
        for d in dists:
            pr = greedy_match(A, B, dist_cost, lambda c, d=d: c <= d)
            count_into(cnt_d[d], A, B, pr)
            if d == pd:
                prim = pr
        for t in ious:
            count_into(cnt_i[t], A, B, greedy_match(A, B, iou_cost, lambda c, t=t: 1.0 - c >= t))
        ma, mb = {i for i, _, _ in prim}, {j for _, j, _ in prim}
        unmatched_a_scores += [A[i].score for i in range(len(A)) if i not in ma]
        unmatched_b_scores += [B[j].score for j in range(len(B)) if j not in mb]
        # per class (class aware primary matching)
        for i, a in enumerate(A):
            pc = per_class[label_name(a.label)]
            for key, ok in (("all", True), (CRIT_BAND, a.score >= CRIT_LO)):
                if ok:
                    pc[key]["n_a"] += 1
                    pc[key]["m_a"] += i in ma
        for j, b in enumerate(B):
            pc = per_class[label_name(b.label)]
            for key, ok in (("all", True), (CRIT_BAND, b.score >= CRIT_LO)):
                if ok:
                    pc[key]["n_b"] += 1
                    pc[key]["m_b"] += j in mb
        # errors of the matched pairs
        for i, j, c in prim:
            a, b = A[i], B[j]
            iou = bev_iou(a, b)
            vel = None
            if a.has_twist or b.has_twist:
                vel = math.sqrt(sum((p - q) ** 2 for p, q in zip(a.lin, b.lin)))
            e = {"center_bev_m": c, "center_z_m": abs(a.z - b.z), "center_3d_m": math.sqrt(c * c + (a.z - b.z) ** 2), "length_m": abs(a.length - b.length),
                 "width_m": abs(a.width - b.width), "height_m": abs(a.height - b.height),
                 "length_rel": abs(a.length - b.length) / a.length if a.length else None, "width_rel": abs(a.width - b.width) / a.width if a.width else None,
                 "height_rel": abs(a.height - b.height) / a.height if a.height else None, "yaw_rad": abs(wrap_pi(a.yaw - b.yaw)),
                 "yaw_mod_pi_rad": abs(wrap_pi(2 * (a.yaw - b.yaw))) / 2.0, "bev_iou": iou, "score": abs(a.score - b.score), "score_signed_b_minus_a": b.score - a.score}
            if vel is not None:
                e["velocity_mps"] = vel
            for k, v in e.items():
                err_all[k].append(v)
                if a.score >= CRIT_LO:
                    err_crit[k].append(v)
            pair_objs.append((a, b))
            rows_o.append([s, label_name(a.label), "%.4f" % a.score, "%.4f" % b.score, "%.4f" % c, "%.4f" % e["center_z_m"], "%.4f" % e["length_m"], "%.4f" % e["width_m"],
                           "%.4f" % e["height_m"], "%.5f" % e["yaw_rad"], "%.4f" % iou])
        # class-agnostic matching: class agreement
        pr2 = greedy_match(A, B, dist_cost, lambda c: c <= pd, same_label=False)
        agn["n_a"] += len(A)
        agn["n_b"] += len(B)
        for i, j, _ in pr2:
            agn["matched"] += 1
            if A[i].label == B[j].label:
                agn["same_label"] += 1
            else:
                agn["confusion"][(label_name(A[i].label), label_name(B[j].label))] += 1
        crit_a = [a for a in A if a.score >= CRIT_LO]
        crit_b = [b for b in B if b.score >= CRIT_LO]
        rows_f.append([s, len(A), len(B), len(prim), len(crit_a), sum(1 for i in ma if A[i].score >= CRIT_LO), len(crit_b), sum(1 for j in mb if B[j].score >= CRIT_LO)])
        if want_extra("per_frame", cfg):
            pf_rows.append(per_frame_row(s, A, B, dists, pd))
        if want_extra("strict", cfg):
            Ac, Bc = [a for a in A if a.score >= CRIT_LO], [b for b in B if b.score >= CRIT_LO]
            for d in dists:
                c = strict_cnt[d]
                pr_s = greedy_match(Ac, Bc, dist_cost, lambda x, d=d: x <= d)
                c["n_a"] += len(Ac)
                c["m_a"] += len(pr_s)
                c["n_b"] += len(Bc)
                c["m_b"] += len(pr_s)
        if want_extra("card_rule", cfg):
            for d in dists:
                card_into(card_cnt[d], A, B, d)
        if want_extra("velocity_vector", cfg):
            for i, j, _ in prim:
                if A[i].has_twist and B[j].has_twist:
                    (ax, ay), (bx, by) = bevdet_velocity(A[i]), bevdet_velocity(B[j])
                    vel_vec.append(math.hypot(ax - bx, ay - by))
                    if A[i].score >= CRIT_LO:
                        vel_vec_crit.append(vel_vec[-1])
    match_d = {("%g" % d): finish_counters(c) for d, c in cnt_d.items()}
    match_i = {("%g" % t): finish_counters(c) for t, c in cnt_i.items()}
    pcl = {}
    for name, v in sorted(per_class.items()):
        pcl[name] = {key: {"n_a": c["n_a"], "matched_a": c["m_a"], "recall": rnd(ratio(c["m_a"], c["n_a"])), "n_b": c["n_b"], "matched_b": c["m_b"],
                           "precision": rnd(ratio(c["m_b"], c["n_b"]))} for key, c in v.items()}
    res = {"name": "%s vs %s" % (rb.label, ra.label), "a": ra.label, "b": rb.label, "kind": cfg.get("kinds", {}).get((rb.label, ra.label), "other"),
           "primary_dist_m": pd, "primary_iou": pi, "criterion_band": CRIT_BAND,
           "frames": {"a_total": len(fa), "b_total": len(fb), "paired": len(both), "a_only": len(only_a), "b_only": len(only_b), "a_duplicates": ra.duplicates,
                      "b_duplicates": rb.duplicates, "a_only_stamps_first": only_a[:5], "b_only_stamps_first": only_b[:5], "empty_in_one_run_only": empty_vs_non,
                      "first_stamp_a_ns": first_a, "first_stamp_b_ns": first_b, "start_skew_ms_b_minus_a": rnd(skew_ms, 3), "a_period_ms": rnd(period_ms, 3),
                      "start_skew_frames_b_minus_a": rnd(skew_ms / period_ms, 2) if skew_ms is not None and period_ms else None,
                      "a_only_from_common_start": len(a_only_after), "b_only_from_common_start": len(b_only_after),
                      "a_only_from_common_start_stamps_first": a_only_after[:5], "b_only_from_common_start_stamps_first": b_only_after[:5]},
           "objects": {"a_total": na_total, "b_total": nb_total, "a_per_frame": stats(na_list, 3), "b_per_frame": stats(nb_list, 3)},
           "match_by_distance_m": match_d, "match_by_bev_iou": match_i, "per_class_at_primary_dist": pcl,
           "class_agreement_at_primary_dist": {"matched_class_agnostic": agn["matched"], "same_label": agn["same_label"], "agreement": rnd(ratio(agn["same_label"], agn["matched"])),
                                               "confusion_a_label_b_label": [["%s -> %s" % k, v] for k, v in agn["confusion"].most_common(8)]},
           "errors_matched_pairs_all": err_stats(err_all), "errors_matched_pairs_" + CRIT_BAND: err_stats(err_crit),
           "unmatched_a_scores": stats(unmatched_a_scores, 4), "unmatched_b_scores": stats(unmatched_b_scores, 4),
           "format": format_identity(ra, rb, pair_objs)}
    if want_extra("strict", cfg):
        res["strict_both_cut_at_%g_by_distance_m" % CRIT_LO] = {("%g" % d): {"n_a": c["n_a"], "recall": rnd(ratio(c["m_a"], c["n_a"])), "n_b": c["n_b"], "precision": rnd(ratio(c["m_b"], c["n_b"]))}
                                                                  for d, c in strict_cnt.items()}
    if want_extra("card_rule", cfg):
        res["card_rule_by_distance_m"] = {("%g" % d): {"threshold": CRIT_LO, "n_a": c["n_a"], "recalled": c["m_a"], "recall": rnd(ratio(c["m_a"], c["n_a"])), "n_b": c["n_b"], "precise": c["m_b"],
                                                      "precision": rnd(ratio(c["m_b"], c["n_b"])), "score_err_max": rnd(max(c["score_err"])) if c["score_err"] else None,
                                                      "score_err_p95": rnd(pct(c["score_err"], .95)) if c["score_err"] else None} for d, c in card_cnt.items()}
    if want_extra("velocity_vector", cfg):
        res["bevdet_velocity_vector_error_mps"] = {"all": stats(vel_vec), CRIT_BAND: stats(vel_vec_crit),
                                                   "note": "theta = angular.z / 2 + yaw, (vx, vy) = linear.x (cos theta, sin theta): the node's twist formula inverted; pairs where both objects have has_twist"}
    if want_extra("per_frame", cfg):
        res["per_frame"] = per_frame_summary(pf_rows, fa, fb, both, cfg, pd)
    return res, {"_frames": rows_f, "_objects": rows_o}


# ----------------------------------------------------------------------------------------------------------------- run everything
def parse_pairs(specs, labels):
    pairs, kinds = [], {}
    for p in specs:
        parts = p.split(":")
        if len(parts) not in (2, 3) or parts[0] not in labels or parts[1] not in labels or (len(parts) == 3 and parts[2] not in ("cross", "noise", "other")):
            raise ValueError("--pair wants B:A[:cross|noise|other] with known labels (%s), got %r" % (", ".join(labels), p))
        pairs.append((parts[0], parts[1]))
        kinds[(parts[0], parts[1])] = parts[2] if len(parts) == 3 else "cross"
    return pairs, kinds


def compare_runs(runs, pairs, cfg):
    """runs: {label: RunData}; pairs: [(b_label, a_label)] -> result dict and the private CSV rows per pair"""
    res = {"tool": "compare_detections.py", "topic": cfg.get("topic"), "settings": {"dists_m": list(cfg["dists"]), "primary_dist_m": cfg["primary_dist"],
           "bev_iou_thresholds": list(cfg["ious"]), "primary_iou": cfg["primary_iou"], "bands": [b[0] for b in BANDS], "criterion_band": CRIT_BAND,
           "matching": "greedy by A score, same label (class aware), cheapest unused B row (the model card's rule)"},
           "runs": {l: run_summary(r) for l, r in runs.items()}, "comparisons": []}
    if PROFILE != "centerpoint":
        res["settings"]["profile"] = PROFILE
        res["settings"]["extras"] = sorted(cfg.get("extras") or ())
    rows = {}
    for lb, la in pairs:
        c, priv = compare_pair(runs[la], runs[lb], cfg)
        res["comparisons"].append(c)
        rows[(lb, la)] = priv
    return res, rows


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def st_cell(s, keys=("p50", "p95", "max"), nd=4):
    if not s or not s.get("n"):
        return "-"
    return " / ".join(fmt(s.get(k), nd) for k in keys)


def render_extras(c):
    """Markdown of the optional blocks of a comparison (strict, card rule, velocity vector, per output index); nothing when they were not asked for."""
    L = []
    key = [k for k in c if k.startswith("strict_both_cut_at_")]
    if key:
        rows = [[d, v["n_a"], fmt(v["recall"], 4), v["n_b"], fmt(v["precision"], 4)] for d, v in c[key[0]].items()]
        L += ["### Strict variant: both lists cut at %g BEFORE matching" % CRIT_LO, "", table(["radius m", "A objects", "recall", "B objects", "precision"], rows), ""]
    if "card_rule_by_distance_m" in c:
        rows = [[d, v["n_a"], v["recalled"], fmt(v["recall"], 4), v["n_b"], v["precise"], fmt(v["precision"], 4), fmt(v["score_err_p95"], 4), fmt(v["score_err_max"], 4)] for d, v in c["card_rule_by_distance_m"].items()]
        L += ["### The model card's agreement rule (A >= %g into ALL of B, B >= %g into ALL of A, two independent greedy matchings)" % (CRIT_LO, CRIT_LO), "",
              table(["radius m", "A >= thr", "recalled", "recall", "B >= thr", "precise", "precision", "score err p95", "score err max"], rows), ""]
    if "bevdet_velocity_vector_error_mps" in c:
        v = c["bevdet_velocity_vector_error_mps"]
        L += ["### BEVDet velocity vector error (m/s, decoded from the twist: %s)" % "theta = angular.z / 2 + yaw", "",
              table(["band", "n", "p50 / p95 / max"], [["all", v["all"].get("n", 0), st_cell(v["all"], ("p50", "p95", "max"), 4)], [CRIT_BAND, v[CRIT_BAND].get("n", 0), st_cell(v[CRIT_BAND], ("p50", "p95", "max"), 4)]]), ""]
    pf = c.get("per_frame")
    if pf:
        pdk = "%g" % pf["primary_dist_m"]
        rows = [[r["index"], r["keyframe"], r["n_a"], r["n_b"], r["n_a_crit"], r["n_b_crit"], fmt(r.get("recall@" + pdk), 3), fmt(r.get("precision@" + pdk), 3), fmt(r.get("recall@1"), 3), fmt(r.get("precision@1"), 3)]
                for r in pf["rows"]]
        L += ["### Per output index (frame0 = first stamp, period %s ms; expected outputs %s, paired %d, complete: %s)" % (fmt(pf["period_ms"], 1), pf["expected_outputs"], pf["paired_outputs"], pf.get("complete", "n/a")), "",
              table(["index", "key frame", "A", "B", "A >= thr", "B >= thr", "recall @%s m" % pdk, "precision @%s m" % pdk, "recall @1 m", "precision @1 m"], rows), ""]
        if pf["history_groups"]:
            L += [table(["outputs", "frames", "A >= thr", "recall", "B >= thr", "precision"], [[k, g["frames"], g["n_a_crit"], fmt(g["recall"], 4), g["n_b_crit"], fmt(g["precision"], 4)] for k, g in pf["history_groups"].items()]), ""]
    return L


def render_md(res):
    L = ["# %s" % MD_TITLE, "",
         "Topic `%s`. Matching: %s. Primary threshold: BEV centre distance %g m (same label) and BEV IoU %g. Criterion band: score >= %g by the object's own run." % (
             res.get("topic"), res["settings"]["matching"], res["settings"]["primary_dist_m"], res["settings"]["primary_iou"], CRIT_LO), ""]
    L += ["## Runs", "", table(["label", "path", "frames", "dups", "objects/frame p50 (max)", "type", "frame_id", "stamp period p50 / max ms", "receive period p50 / p99 / max ms",
                                "gaps >120 / >150 ms (receive)", "missing frames in span"],
                               [[r["label"], "`%s`" % r["path"], r["frames"], r["duplicate_stamps_dropped"], "%s (%s)" % (fmt(r["objects_per_frame"].get("p50"), 1), fmt(r["objects_per_frame"].get("max"), 0)),
                                 r["message_type"], ",".join(r["frame_ids"]), "%s / %s" % (fmt((r["stamp_period"] or {}).get("period_ms_p50"), 1), fmt((r["stamp_period"] or {}).get("period_ms_max"), 1)),
                                 "%s / %s / %s" % tuple(fmt((r["receive_period"] or {}).get(k), 1) for k in ("period_ms_p50", "period_ms_p99", "period_ms_max")),
                                 "%s / %s" % tuple(fmt((r["receive_period"] or {}).get(k)) for k in ("gaps_over_120ms", "gaps_over_150ms")), fmt(r["frames_missing_inside_stamp_span"])]
                                for r in res["runs"].values()]), ""]
    tim = []
    for r in res["runs"].values():
        for k, s in r["debug_series"].items():
            tim.append([r["label"], "`%s`" % k, s["n"], fmt(s["first"], 2), st_cell(s["after_first"], ("p50", "p95", "p99", "max"), 2)])
    if tim:
        L += ["### Node timing topics (debug/*, ms or count; first sample separate, statistics over the samples after the first)", "",
              table(["run", "topic", "n", "first", "p50 / p95 / p99 / max (after first)"], tim), ""]
    diag = [[r["label"], r["diagnostics"]["messages"], json.dumps(r["diagnostics"]["levels"]), "; ".join("%s (%d)" % (m, n) for m, n in r["diagnostics"]["non_ok_messages"][:3])]
            for r in res["runs"].values() if "diagnostics" in r]
    if diag:
        L += ["### /diagnostics statuses of the %s nodes" % ("lidar / centerpoint" if DIAG_FILTER == "centerpoint" else DIAG_FILTER), "", table(["run", "messages", "levels", "non-OK messages"], diag), ""]
    pd = "%g" % res["settings"]["primary_dist_m"]
    pi = "%g" % res["settings"]["primary_iou"]
    L += ["## Pairs side by side (primary thresholds; the NOISE rows are the same-backend repeats, the floor of what the CROSS rows can reach)", ""]
    rows = []
    for c in sorted(res["comparisons"], key=lambda c: ({"cross": 0, "noise": 1}.get(c["kind"], 2), c["name"])):
        d, i = c["match_by_distance_m"].get(pd, {}), c["match_by_bev_iou"].get(pi, {})
        g = lambda t, band, k: fmt((t.get(band) or {}).get(k), 4)
        rows.append([c["kind"].upper(), c["name"], c["frames"]["paired"], "%d / %d" % (c["frames"]["a_only"], c["frames"]["b_only"]),
                     g(d, CRIT_BAND, "recall"), g(d, CRIT_BAND, "precision"), g(d, "all", "recall"), g(d, "all", "precision"), g(i, CRIT_BAND, "recall"), g(i, CRIT_BAND, "precision"),
                     fmt(c["class_agreement_at_primary_dist"]["agreement"], 4), st_cell(c["errors_matched_pairs_" + CRIT_BAND].get("center_bev_m"), ("p50", "p95", "max"), 3),
                     st_cell(c["errors_matched_pairs_" + CRIT_BAND].get("score"), ("p95", "max"), 4), "strict-identical" if c["format"]["strict_identical"] else
                     ("NOT identical (%d)" % len(c["format"]["differences"]) if c["format"]["strict_identical"] is False else "no data")])
    L += [table(["kind", "pair", "frames paired", "A-only / B-only", "recall %s @%sm" % (CRIT_BAND, pd), "precision %s @%sm" % (CRIT_BAND, pd), "recall all @%sm" % pd, "precision all @%sm" % pd,
                 "recall %s IoU>=%s" % (CRIT_BAND, pi), "precision %s IoU>=%s" % (CRIT_BAND, pi), "class agreement", "centre err %s p50/p95/max m" % CRIT_BAND, "score err %s p95/max" % CRIT_BAND, "format"], rows), ""]
    for c in res["comparisons"]:
        L += ["## %s (%s; A = %s is the baseline)" % (c["name"], c["kind"], c["a"]), ""]
        f, o = c["frames"], c["objects"]
        L += ["Frames: %d in A, %d in B, **%d paired by equal header.stamp**, A-only %d (%d from the common start on), B-only %d (%d from the common start on), duplicates dropped A %d / B %d, one run empty and the other not in %d paired frames. "
              "Start-up: B starts %s ms (%s frames) after A (the first frames can only be published once a TF exists; which of them each run publishes depends on timing). First A-only stamps: %s; first B-only stamps: %s." % (
            f["a_total"], f["b_total"], f["paired"], f["a_only"], f.get("a_only_from_common_start", 0), f["b_only"], f.get("b_only_from_common_start", 0), f["a_duplicates"], f["b_duplicates"],
            f["empty_in_one_run_only"], fmt(f.get("start_skew_ms_b_minus_a"), 1), fmt(f.get("start_skew_frames_b_minus_a"), 1), f["a_only_stamps_first"] or "-", f["b_only_stamps_first"] or "-"),
              "Objects in the paired frames: A %d (p50 %s per frame), B %d (p50 %s per frame)." % (o["a_total"], fmt(o["a_per_frame"].get("p50"), 1), o["b_total"], fmt(o["b_per_frame"].get("p50"), 1)), ""]
        rows = []
        for key, name in (("match_by_distance_m", "centre distance <= %s m"), ("match_by_bev_iou", "BEV IoU >= %s")):
            for thr, bands in c[key].items():
                for band in MD_BANDS:
                    b = bands[band]
                    rows.append([name % thr, band, b["n_a"], b["matched_a"], fmt(b["recall"], 4), b["n_b"], b["matched_b"], fmt(b["precision"], 4)])
        L += ["### Match rate (recall = matched A / A, precision = matched B / B; B against A)", "",
              table(["threshold", "score band", "A objects", "matched A", "recall", "B objects", "matched B", "precision"], rows), ""]
        rows = [[k, v["all"]["n_a"], fmt(v["all"]["recall"], 4), v["all"]["n_b"], fmt(v["all"]["precision"], 4), v[CRIT_BAND]["n_a"], fmt(v[CRIT_BAND]["recall"], 4),
                 v[CRIT_BAND]["n_b"], fmt(v[CRIT_BAND]["precision"], 4)] for k, v in c["per_class_at_primary_dist"].items()]
        L += ["### Per class at %s m (class aware)" % pd, "", table(["class", "A all", "recall all", "B all", "precision all", "A %s" % CRIT_BAND, "recall %s" % CRIT_BAND, "B %s" % CRIT_BAND, "precision %s" % CRIT_BAND], rows), ""]
        ca = c["class_agreement_at_primary_dist"]
        L += ["Class agreement of class-agnostic matches at %s m: %s of %s same label (%s); confusions (A -> B): %s." % (
            pd, ca["same_label"], ca["matched_class_agnostic"], fmt(ca["agreement"], 4), "; ".join("%s x%d" % tuple(x) for x in ca["confusion_a_label_b_label"]) or "none"),
            "Scores of unmatched A objects (missing in B): %s; of unmatched B objects (extra in B): %s (n / mean / p50 / p95 / max)." % (
                st_cell(c["unmatched_a_scores"], ("n", "mean", "p50", "p95", "max"), 3), st_cell(c["unmatched_b_scores"], ("n", "mean", "p50", "p95", "max"), 3)), ""]
        rows = []
        for k in ("center_bev_m", "center_z_m", "center_3d_m", "length_m", "width_m", "height_m", "length_rel", "width_rel", "height_rel", "yaw_rad", "yaw_mod_pi_rad", "bev_iou", "score",
                  "score_signed_b_minus_a", "velocity_mps"):
            a, b = c["errors_matched_pairs_all"].get(k), c["errors_matched_pairs_" + CRIT_BAND].get(k)
            if (a and a.get("n")) or (b and b.get("n")):
                rows.append([k, a.get("n") if a else 0, st_cell(a, ("p50", "p95", "max"), 4), b.get("n") if b else 0, st_cell(b, ("p50", "p95", "max"), 4)])
        L += ["### Matched pairs (class aware, centre distance <= %s m): error of B against A" % pd, "", table(["quantity", "n (all)", "p50 / p95 / max (all)", "n (A score >= %g)" % CRIT_LO,
              "p50 / p95 / max (A score >= %g)" % CRIT_LO], rows), ""]
        L += render_extras(c)
        fm = c["format"]
        L += ["### Message-format identity", "", "Strict verdict: **%s**." % ({True: "IDENTICAL (no field populated in one run and empty in the other, equal value sets, equal on every matched pair)", False: "NOT identical",
                                                                              None: "no data"}[fm["strict_identical"]])]
        for d in fm["differences"]:
            L.append("- DIFFERENCE: " + d)
        for n in fm["notes"]:
            L.append("- note: " + n)
        L += ["", table(["field", "A", "B", "status"], [[k, v["a"] if not isinstance(v["a"], dict) or "state" not in v["a"] else "%s (%d of %d)" % (v["a"]["state"], v["a"]["populated"], v["a"]["of"]),
                                                          v["b"] if not isinstance(v["b"], dict) or "state" not in v["b"] else "%s (%d of %d)" % (v["b"]["state"], v["b"]["populated"], v["b"]["of"]),
                                                          v["status"]] for k, v in fm["fields"].items()]), "",
              table(["field on matched pairs", "pairs differing", "of"], [[k, v["pairs_differing"], v["of"]] for k, v in fm["matched_pairs_field_equality"].items()]), ""]
    return "\n".join(L) + "\n"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], metavar="LABEL=BAG", help="a run (rosbag2 directory) with a label (repeatable)")
    ap.add_argument("--pair", action="append", default=None, metavar="B:A[:KIND]", help="B against A, KIND cross|noise|other (repeatable)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="centerpoint", help="centerpoint (default, the tool as before) or bevdet (docs/phase3/bevdet-reference.md)")
    ap.add_argument("--topic", default=None, help="the detection topic (default: the profile's: %s / %s)" % (DEF_TOPIC, DEF_TOPIC_BEVDET))
    ap.add_argument("--debug-prefix", default=None, help="the node's Float64Stamped timing topics (default: the profile's; bevdet: none)")
    ap.add_argument("--per-frame", action="store_true", help="per output index report (on in the bevdet profile)")
    ap.add_argument("--velocity-vector", action="store_true", help="BEVDet velocity vector error decoded from the twist (on in the bevdet profile)")
    ap.add_argument("--strict", action="store_true", help="also match with both lists cut at the criterion threshold first (on in the bevdet profile)")
    ap.add_argument("--card-rule", action="store_true", help="also the model card's two-sided agreement rule (on in the bevdet profile)")
    ap.add_argument("--frame0-ns", type=int, default=None, help="stamp of output index 0 (default: the first stamp of either run)")
    ap.add_argument("--frame-step", type=int, default=1, help="key-frame number of output index k = k * STEP (BEVDet bags: 5)")
    ap.add_argument("--expect-frames", type=int, default=None, help="outputs expected (BEVDet 2 Hz bag: 15); the comparison is complete only when all of them are paired")
    ap.add_argument("--dist", default=",".join("%g" % d for d in DEFAULT_DISTS), help="BEV centre-distance thresholds in m, comma separated")
    ap.add_argument("--primary-dist", type=float, default=None)
    ap.add_argument("--iou", default=",".join("%g" % d for d in DEFAULT_IOUS), help="BEV IoU thresholds, comma separated")
    ap.add_argument("--primary-iou", type=float, default=0.5)
    ap.add_argument("--json", metavar="FILE")
    ap.add_argument("--md", metavar="FILE")
    ap.add_argument("--csv", metavar="DIR")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="run the self-test on synthetic data (no ROS) and exit")
    ap.add_argument("--no-ros", action="store_true", help="with --selftest: accepted for clarity (the self-test never imports ROS)")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    prof = use_profile(a.profile)
    if a.topic is None:
        a.topic = prof["topic"]
    if a.debug_prefix is None:
        a.debug_prefix = prof["debug_prefix"]
    if a.primary_dist is None:
        a.primary_dist = prof["primary_dist"]
    extras = set(prof["extras"]) | {n for n, on in (("per_frame", a.per_frame), ("velocity_vector", a.velocity_vector), ("strict", a.strict), ("card_rule", a.card_rule)) if on}
    if len(a.run) < 2:
        ap.error("at least two --run LABEL=BAG are required (or --selftest)")
    try:
        dists = tuple(float(x) for x in a.dist.split(",") if x)
        ious = tuple(float(x) for x in a.iou.split(",") if x)
    except ValueError:
        ap.error("--dist and --iou are comma separated numbers")
    if a.primary_dist not in dists:
        dists = tuple(sorted(set(dists) | {a.primary_dist}))
    if a.primary_iou not in ious:
        ious = tuple(sorted(set(ious) | {a.primary_iou}))
    labels, paths = [], {}
    for r in a.run:
        if "=" not in r:
            ap.error("--run wants LABEL=BAG, got %r" % r)
        l, p = r.split("=", 1)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", l) or l in paths:
            ap.error("label %r must match [A-Za-z0-9_.-]+ and be unique" % l)
        labels.append(l)
        paths[l] = p
    try:
        if a.pair is None:
            pairs, kinds = [(l, labels[0]) for l in labels[1:]], {}
        else:
            pairs, kinds = parse_pairs(a.pair, labels)
        runs = {l: read_run(l, paths[l], a.topic, a.debug_prefix) for l in labels}
        cfg = {"dists": dists, "ious": ious, "primary_dist": a.primary_dist, "primary_iou": a.primary_iou, "kinds": kinds, "topic": a.topic}
        if extras:
            cfg.update({"extras": extras, "frame0_ns": a.frame0_ns, "frame_step": a.frame_step, "expect_frames": a.expect_frames})
        res, rows = compare_runs(runs, pairs, cfg)
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        print("compare_detections.py: %s" % e, file=sys.stderr)
        return 2
    md = render_md(res)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
            fh.write("\n")
    if a.md:
        with open(a.md, "w", encoding="utf-8") as fh:
            fh.write(md)
    if a.csv:
        os.makedirs(a.csv, exist_ok=True)
        for (lb, la), priv in rows.items():
            write_csv(os.path.join(a.csv, "frames_%s_vs_%s.csv" % (lb, la)), ["stamp_ns", "n_a", "n_b", "matched_primary", "n_a_" + CRIT_BAND, "matched_a_" + CRIT_BAND, "n_b_" + CRIT_BAND, "matched_b_" + CRIT_BAND],
                      priv["_frames"])
            write_csv(os.path.join(a.csv, "pairs_%s_vs_%s.csv" % (lb, la)), ["stamp_ns", "class", "score_a", "score_b", "center_bev_m", "center_z_m", "length_m", "width_m", "height_m",
                                                                         "yaw_rad", "bev_iou"], priv["_objects"])
    if not a.quiet:
        print(md)
    return 0


# ----------------------------------------------------------------------------------------------------------------- self-test (synthetic data, no ROS)
def _frame(stamp, objs, t_bag=None):
    return Frame(stamp, stamp + 50_000_000 if t_bag is None else t_bag, "base_link", objs)


def _run(label, frames):
    r = RunData(label, "synthetic:" + label)
    r.frames = frames
    r.type_str = "autoware_perception_msgs/msg/DetectedObjects"
    r.qos = {"reliability": "1", "durability": "2", "history": "1", "depth": "1"}
    return r


def selftest():
    import copy
    import random
    import tempfile
    fails = []

    def check(name, cond, detail=""):
        if not cond:
            fails.append("%s %s" % (name, detail))
        print("%s %s %s" % ("ok  " if cond else "FAIL", name, detail))

    def mk(x, y, yaw, l, w):
        return Obj(x=x, y=y, yaw=yaw, length=l, width=w)
    # --- rotated-box IoU
    check("iou identical", abs(bev_iou(mk(0, 0, 0.3, 4, 2), mk(0, 0, 0.3, 4, 2)) - 1.0) < 1e-9)
    check("iou half-length shift = 1/3", abs(bev_iou(mk(0, 0, 0, 4, 2), mk(2, 0, 0, 4, 2)) - 1 / 3) < 1e-9)
    check("iou disjoint", bev_iou(mk(0, 0, 0, 4, 2), mk(10, 0, 0, 4, 2)) == 0.0)
    check("iou square rotated 45 deg = 1/sqrt2", abs(bev_iou(mk(0, 0, 0, 1, 1), mk(0, 0, math.pi / 4, 1, 1)) - 1 / math.sqrt(2)) < 1e-9, "%.6f" % bev_iou(mk(0, 0, 0, 1, 1), mk(0, 0, math.pi / 4, 1, 1)))
    check("iou 90 deg turned 4x2 box: inter 2x2 / union 12", abs(bev_iou(mk(0, 0, 0, 4, 2), mk(0, 0, math.pi / 2, 4, 2)) - 4 / 12) < 1e-9)
    check("iou yaw + pi (same box)", abs(bev_iou(mk(1, 1, 0.5, 5, 2), mk(1, 1, 0.5 + math.pi, 5, 2)) - 1.0) < 1e-9)
    check("iou symmetric", abs(bev_iou(mk(0, 0, 0.2, 4, 2), mk(0.7, 0.4, 1.1, 3, 1.5)) - bev_iou(mk(0.7, 0.4, 1.1, 3, 1.5), mk(0, 0, 0.2, 4, 2))) < 1e-12)
    # rotated reference against a Monte Carlo estimate
    rnd_ = random.Random(1)
    a, b = mk(0, 0, 0.4, 4, 2), mk(0.8, 0.5, 1.2, 3, 1.6)
    ca, cb = box_corners(a.x, a.y, a.length, a.width, a.yaw), box_corners(b.x, b.y, b.length, b.width, b.yaw)

    def inside_poly(p, c):
        return all((c[(i + 1) % 4][0] - c[i][0]) * (p[1] - c[i][1]) - (c[(i + 1) % 4][1] - c[i][1]) * (p[0] - c[i][0]) >= 0 for i in range(4))
    n_in = n_un = 0
    for _ in range(200000):
        p = (rnd_.uniform(-4, 4), rnd_.uniform(-3, 3))
        ia, ib = inside_poly(p, ca), inside_poly(p, cb)
        n_in += ia and ib
        n_un += ia or ib
    check("iou vs Monte Carlo (200k points)", abs(bev_iou(a, b) - n_in / n_un) < 0.01, "%.4f vs %.4f" % (bev_iou(a, b), n_in / n_un))
    # --- greedy matching rule of the model card: A by descending score, same label, nearest unused
    A = [Obj(score=0.9, label=1, x=0, y=0), Obj(score=0.6, label=1, x=0.4, y=0)]
    B = [Obj(score=0.8, label=1, x=0.3, y=0)]
    pr = greedy_match(A, B, dist_cost, lambda c: c <= 0.5)
    check("greedy: the higher-score A row takes the only B row", pr == [(0, 0, 0.3)], str(pr))
    check("greedy: other label never matches", greedy_match([Obj(label=1)], [Obj(label=2)], dist_cost, lambda c: c <= 5) == [])
    check("greedy: class agnostic matches across labels", len(greedy_match([Obj(label=1)], [Obj(label=2)], dist_cost, lambda c: c <= 5, same_label=False)) == 1)

    # --- synthetic runs: A = "TensorRT", A2 = TensorRT again (noise), B = "TT" with small differences
    rng = random.Random(7)
    framesA = []
    for k in range(40):
        objs = []
        for n in range(12):
            lbl = (1, 1, 1, 2, 3, 6, 7)[n % 7]
            sc = 0.36 + 0.6 * (n / 11.0)
            objs.append(Obj(score=sc, label=lbl, x=rng.uniform(-70, 70), y=rng.uniform(-70, 70), z=-1.0 + rng.uniform(0, 0.5), yaw=rng.uniform(-4, 4), length=4.5 if lbl != 7 else 0.8,
                            width=1.9 if lbl != 7 else 0.7, height=1.6, orient_av=1 if lbl in (1, 2, 3, 4) else 0, cov_nz=False))
        framesA.append(_frame(1_600_000_000_000_000_000 + k * 100_000_000, objs))
    runA = _run("trt", framesA)

    def perturb(frames, seed, sigma, drop_below=None, swap_class=0, twist=False, drop_frames=(), add_stamps=()):
        r = random.Random(seed)
        out = []
        for i, f in enumerate(frames):
            if i in drop_frames:
                continue
            objs = []
            for o in f.objs:
                if drop_below is not None and o.score < drop_below and r.random() < 0.5:
                    continue
                p = copy.copy(o)
                p.x += r.gauss(0, sigma)
                p.y += r.gauss(0, sigma)
                p.score = min(1.0, max(0.01, o.score + r.gauss(0, 0.005)))
                p.yaw = o.yaw + r.gauss(0, 0.01)
                if swap_class and r.random() < swap_class:
                    p.label = 2 if o.label == 1 else 1
                if twist:
                    p.has_twist, p.lin = True, (1.0, 0.0, 0.0)
                objs.append(p)
            out.append(_frame(f.stamp, objs))
        return out
    runA2 = _run("trt2", perturb(framesA, 11, 0.02, drop_below=0.40))
    runB = _run("tt", perturb(framesA, 12, 0.03, drop_below=0.38))
    cfg = {"dists": DEFAULT_DISTS, "ious": DEFAULT_IOUS, "primary_dist": 0.5, "primary_iou": 0.5, "kinds": {("tt", "trt"): "cross", ("trt2", "trt"): "noise"}, "topic": DEF_TOPIC}
    res, rows = compare_runs({"trt": runA, "trt2": runA2, "tt": runB}, [("tt", "trt"), ("trt2", "trt")], cfg)
    cross, noise = res["comparisons"]
    crit = cross["match_by_distance_m"]["0.5"]["ge0.5"]
    check("synthetic cross pair: 40 frames paired, none unmatched", cross["frames"]["paired"] == 40 and cross["frames"]["a_only"] == 0 and cross["frames"]["b_only"] == 0)
    check("score>=0.5 recall at 0.5 m is 1.0 (only objects below 0.40 were dropped)", crit["recall"] == 1.0 and crit["precision"] == 1.0, str(crit))
    allb = cross["match_by_distance_m"]["0.5"]["all"]
    check("all-score recall below 1.0 (dropped low-score objects), precision 1.0", allb["recall"] < 1.0 and allb["precision"] == 1.0, "%s %s" % (allb["recall"], allb["precision"]))
    check("recall at 0.25 m below recall at 0.5 m or equal (monotone)", cross["match_by_distance_m"]["0.25"]["all"]["recall"] <= allb["recall"] + 1e-12)
    check("recall at 2 m >= recall at 0.5 m (monotone)", cross["match_by_distance_m"]["2"]["all"]["recall"] >= allb["recall"] - 1e-12)
    check("centre error p95 below 0.5 m", cross["errors_matched_pairs_all"]["center_bev_m"]["p95"] < 0.5)
    check("class agreement 1.0 without swaps", cross["class_agreement_at_primary_dist"]["agreement"] == 1.0)
    check("format identical when only values differ", cross["format"]["strict_identical"] is True, str(cross["format"]["differences"]))
    check("noise pair is of kind noise and listed second", noise["kind"] == "noise" and noise["name"] == "trt2 vs trt")
    # a missing frame, a duplicate stamp, a class swap and a populated twist field are all detected
    framesC = perturb(framesA, 13, 0.01, swap_class=0.2, twist=True, drop_frames=(5, 6))
    runC = _run("bad", framesC + [framesC[0]])
    runC.duplicates = 1
    extra = _frame(1_600_000_000_000_000_000 + 99 * 100_000_000, [Obj()])
    runC.frames.append(extra)
    cc, _ = compare_pair(runA, runC, cfg)
    check("unmatched frames are counted both ways", cc["frames"]["a_only"] == 2 and cc["frames"]["b_only"] == 1 and cc["frames"]["paired"] == 38, str(cc["frames"]))
    check("class swaps lower the class-aware recall and the agreement", cc["class_agreement_at_primary_dist"]["agreement"] < 0.95, str(cc["class_agreement_at_primary_dist"]["agreement"]))
    check("populated twist in only one run is a format mismatch", cc["format"]["strict_identical"] is False and any("twist" in d for d in cc["format"]["differences"]),
          str(cc["format"]["differences"][:3]))
    # start-up transition: B starts 3 frames after A (TF only available later): A-only 3, but 0 from the common start on; a hole in the middle counts from the common start on
    runD = _run("late", perturb(framesA, 14, 0.01, drop_frames=(0, 1, 2, 20)))
    cd2, _ = compare_pair(runA, runD, cfg)
    fr = cd2["frames"]
    check("start-up skew: B starts 3 frames (300 ms) after A, 4 A-only in all, 1 from the common start on", fr["a_only"] == 4 and fr["a_only_from_common_start"] == 1 and abs(fr["start_skew_frames_b_minus_a"] - 3.0) < 1e-6 and fr["start_skew_ms_b_minus_a"] == 300.0, str(fr))
    # empty run and a run with other frame_id
    runE = _run("empty", [_frame(f.stamp, []) for f in framesA])
    runE.frames[0].frame_id = "map"
    ce, _ = compare_pair(runA, runE, cfg)
    check("empty run: recall 0, precision undefined, frame_id difference reported", ce["match_by_distance_m"]["0.5"]["all"]["recall"] == 0.0 and ce["match_by_distance_m"]["0.5"]["all"]["precision"] is None and
          any("frame_id" in d for d in ce["format"]["differences"]) and ce["format"]["strict_identical"] is None)
    # timing summary: a 10 Hz run with one 250 ms gap and one frame missing
    ts = [i * 100_000_000 for i in range(50)]
    ts[30:] = [t + 150_000_000 for t in ts[30:]]
    gs = gap_stats(ts)
    check("gap stats: max 250 ms, one gap over 150 ms, p50 100 ms", gs["period_ms_max"] == 250.0 and gs["gaps_over_150ms"] == 1 and gs["period_ms_p50"] == 100.0, str(gs))
    check("missing_in_span counts the frames inside a long gap", missing_in_span([i * 100_000_000 for i in range(50) if i != 20]) == 1 and missing_in_span([i * 100_000_000 for i in range(50)]) == 0)
    # outputs: markdown, JSON round trip, CSV
    md = render_md(res)
    check("markdown renders with the noise pair beside the cross pair", "NOISE" in md and "CROSS" in md and "Message-format identity" in md)
    with tempfile.TemporaryDirectory() as td:
        jp = os.path.join(td, "c.json")
        json.dump(res, open(jp, "w"))
        back = json.load(open(jp))
        check("json round trip", back["comparisons"][0]["match_by_distance_m"]["0.5"]["ge0.5"]["recall"] == 1.0)
        write_csv(os.path.join(td, "f.csv"), ["a"], rows[("tt", "trt")]["_frames"])
        check("csv rows written", len(open(os.path.join(td, "f.csv")).read().splitlines()) == 41)
    print("selftest: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
    for f in fails:
        print("  FAILED: " + f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
