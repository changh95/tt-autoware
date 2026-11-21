#!/usr/bin/env python3
"""compare_trajectories.py - compare the Diffusion Planner trajectories of a reference bag with one or more replay bags
(Phase 2, open-loop replay; generalises the earlier GPU-only compare_replay.py).

USAGE (inside a ROS container, ROS sourced: `scripts/autoware/replay_bag.sh --compare ...` starts one, or see below)
    python3 compare_trajectories.py REF_BAG --replay LABEL=BAG [--replay LABEL=BAG ...]
            [--ref-label ref] [--pair B:A ...] [--json OUT.json] [--md OUT.md] [--csv DIR]
            [--tol-ms 30] [--stop-speed 0.5] [--stop-points 10]
    REF_BAG   rosbag2 directory of the TensorRT reference run (its bag/, closed loop, recorded 2026-11-20)
    --replay  a replay bag (the node outputs recorded by replay_inside.sh), with a short label, e.g. --replay trt=.../replay_bag --replay tt=.../replay_bag
    --pair B:A  one extra comparison "B vs A" by label (A is the baseline; "ref" is the reference); repeatable. Default: every replay vs the
              reference, then every pair of replays in the order given (later vs earlier: with --replay trt=.. --replay tt=.. that is "tt vs trt").
              `--pair none` switches the replay-vs-replay comparisons off.
    The three comparisons of Phase 2: "trt vs ref" (the noise floor: TensorRT against its own earlier closed-loop run), "tt vs ref" and "tt vs trt".

WHAT IS COMPARED
    candidate_trajectories[0] of /planning/generator/diffusion_planner/candidate_trajectories (80 points, 0.1 s apart, map frame), matched by
    header.stamp (= the stamp of the /localization/kinematic_state sample the frame was built from). Two pairings, both reported:
      exact    equal stamps (the primary figure; what compare_replay.py did)
      nearest  every A frame with the nearest B frame within --tol-ms (default 30 ms; the odometry period is 25 ms). A replay node's 10 Hz timer
               can sit on another odometry sample than the live run (4 phases, 25 ms apart), then no stamp matches exactly although the planner
               did the same job: those pairs differ by up to 25 ms of ego motion (about v * 0.025 m, which is in the plain position error), so read the
               crosstrack, velocity and stop/go figures there.
    Per matched frame: position error (Euclidean, point i of A against point i of B) mean / max / at the last point; crosstrack error (distance of
    the B points to the A path, insensitive to a time shift along the path); heading error (wrapped, abs) mean / max / last; longitudinal velocity
    error mean / max / at point 0; acceleration error max; turn-indicator command agreement (the command inside the candidate and the message on
    /planning/turn_indicators_cmd with the same stamp); stop/go agreement: a trajectory is "stop" when its mean planned speed over the first
    --stop-points points (default 10 = 1 s) is below --stop-speed (default 0.5 m/s). Summary over frames: n, mean, p50, p95, p99, max (percentile =
    sorted value at index round(q * (n - 1)), the convention of compare_replay.py). Also: matched and unmatched frame counts both ways, threshold
    counts, per-horizon error profile, timing and diagnostics of every bag (inference_time_ms, processing_time_ms, candidate publication period
    from the bag receive times, inference_status levels). Timing of the REFERENCE was recorded under CPU load: not a benchmark.
    A is the baseline, B the other: "tt vs ref" has A = ref, B = tt.
    Output: markdown on stdout (and --md), JSON with --json, per-frame CSV per comparison and pairing with --csv DIR.

EXAMPLE (the short pair, chip-free, in a --no-gpu container; mounts like replay_bag.sh --compare does)
    scripts/autoware/run.sh --no-gpu --rm --name ttaw-p2-cmp --ws $TTAW_HOME/aw_ws_tt -e ROS_LOG_DIR=/tmp/ros_log \\
        -v $PWD/scripts/autoware:/ttaw_scripts:ro -v $TTAW_HOME/logs/ref_tensorrt:/ttaw_ref:ro -- \\
        python3 /ttaw_scripts/compare_trajectories.py /ttaw_ref/<run>/bag --replay trt=/ttaw_ref/<run>/replay_trt/replay_bag
    python3 /ttaw_scripts/test_compare_trajectories.py   # the self-test (separate file, synthetic data only)

Exit codes: 0 done, 2 usage or unreadable bag. The metric code needs no ROS (only reading bags does), so it can be unit-tested anywhere.
"""
import argparse
import bisect
import collections
import json
import math
import os
import re
import statistics
import sys

CAND = "/planning/generator/diffusion_planner/candidate_trajectories"
TURN = "/planning/turn_indicators_cmd"
PN = "/planning/trajectory_generator/neural_network_based_planner/diffusion_planner_node"
INF_T = PN + "/debug/inference_time_ms"
PROC_T = PN + "/debug/processing_time_ms"
DIAG = "/diagnostics"
WANTED = {CAND, TURN, INF_T, PROC_T, DIAG}

THRESHOLDS_M = (1e-3, 1e-2, 1e-1, 0.5, 1.0)
PROFILE_IDX = (0, 4, 9, 19, 29, 39, 59, 79)       # horizon points of the per-horizon table (clipped to the trajectory length)
METRICS = (  # (key, unit text) in table order
    ("pos_mean_m", "position error mean over the horizon [m]"),
    ("pos_max_m", "position error max over the horizon [m]"),
    ("pos_last_m", "position error at the last point [m]"),
    ("crosstrack_mean_m", "crosstrack error mean (distance to the A path) [m]"),
    ("crosstrack_max_m", "crosstrack error max [m]"),
    ("yaw_mean_rad", "heading error mean [rad]"),
    ("yaw_max_rad", "heading error max [rad]"),
    ("yaw_last_rad", "heading error at the last point [rad]"),
    ("vel_mean_mps", "longitudinal velocity error mean [m/s]"),
    ("vel_max_mps", "longitudinal velocity error max [m/s]"),
    ("vel_first_mps", "longitudinal velocity error at point 0 [m/s]"),
    ("vel_first_k_mps", "error of the mean speed over the first --stop-points points [m/s]"),
    ("acc_max_mps2", "acceleration error max [m/s2]"),
)


# ----------------------------------------------------------------------------------------------------------------- numbers

def rnd(x, nd=9):
    return None if x is None else round(float(x), nd)


def pct(v, q):
    """Percentile as compare_replay.py had it: the sorted value at index round(q * (n - 1))."""
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def stats(v):
    v = [float(x) for x in v if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": rnd(statistics.mean(v)), "p50": rnd(pct(v, .5)), "p95": rnd(pct(v, .95)), "p99": rnd(pct(v, .99)), "max": rnd(max(v))}


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_ns(stamp):
    return stamp.sec * 10 ** 9 + stamp.nanosec


def dur_ns(d):
    return d.sec * 10 ** 9 + d.nanosec


# ----------------------------------------------------------------------------------------------------------------- frames

class Frame:
    """One candidate trajectory (the first of the message): header stamp [ns], bag receive time [ns], per-point lists, turn command."""
    __slots__ = ("stamp", "t_bag", "x", "y", "yaw", "v", "acc", "tfs", "turn", "turn_topic", "n_cand")

    def __init__(self, stamp, x, y, yaw, v, acc, tfs=None, turn=None, t_bag=None, n_cand=1):
        self.stamp, self.t_bag, self.x, self.y, self.yaw, self.v, self.acc = stamp, t_bag, list(x), list(y), list(yaw), list(v), list(acc)
        self.tfs = list(tfs) if tfs is not None else [(i + 1) * 100_000_000 for i in range(len(self.x))]
        self.turn, self.turn_topic, self.n_cand = turn, None, n_cand


class BagData:
    def __init__(self, path):
        self.path = path
        self.frames = []                 # Frame in bag order
        self.turn_msgs = []              # (stamp_ns, command, t_bag) of /planning/turn_indicators_cmd
        self.inf, self.proc = [], []     # debug timings [ms]
        self.diag = []                   # (t_bag, level, message) of the inference_status statuses
        self.empty_msgs = 0
        self.duplicate_stamps = 0
        self.topic_counts = {}


def read_bag(path):
    """Read the topics this tool needs from a rosbag2 directory (needs ROS: rosbag2_py, rclpy, rosidl_runtime_py)."""
    meta = os.path.join(path, "metadata.yaml")
    if not os.path.isfile(meta):
        raise ValueError("%s is not a rosbag2 directory (no metadata.yaml)" % path)
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    storage = "sqlite3"
    if os.path.isfile(meta):
        m = re.search(r"^\s*storage_identifier:\s*(\S+)", open(meta, encoding="utf-8").read(), re.M)
        if m:
            storage = m.group(1)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    present = [t for t in WANTED if t in types]
    if CAND not in types:
        raise ValueError("%s has no %s (topics: %s)" % (path, CAND, ", ".join(sorted(types)) or "none"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=present))
    msgcls = {t: get_message(types[t]) for t in present}
    bag = BagData(path)
    counts = collections.Counter()
    seen = set()
    while reader.has_next():
        topic, data, t = reader.read_next()
        counts[topic] += 1
        m = deserialize_message(data, msgcls[topic])
        if topic == CAND:
            if not m.candidate_trajectories:
                bag.empty_msgs += 1
                continue
            c = m.candidate_trajectories[0]
            s = stamp_ns(c.header.stamp)
            if s in seen:
                bag.duplicate_stamps += 1
                continue
            seen.add(s)
            pts = c.points
            f = Frame(s, [p.pose.position.x for p in pts], [p.pose.position.y for p in pts], [yaw_of(p.pose.orientation) for p in pts],
                      [p.longitudinal_velocity_mps for p in pts], [p.acceleration_mps2 for p in pts], [dur_ns(p.time_from_start) for p in pts],
                      c.turn_indicators_command.command, t, len(m.candidate_trajectories))
            bag.frames.append(f)
        elif topic == TURN:
            bag.turn_msgs.append((stamp_ns(m.stamp), m.command, t))
        elif topic == INF_T:
            bag.inf.append(float(m.data))
        elif topic == PROC_T:
            bag.proc.append(float(m.data))
        elif topic == DIAG:
            for s in m.status:
                if "inference_status" in s.name:
                    lv = s.level if isinstance(s.level, int) else s.level[0]
                    bag.diag.append((t, int(lv), s.message))
    bag.topic_counts = dict(counts)
    attach_turn_topic(bag)
    return bag


def attach_turn_topic(bag):
    by_stamp = {}
    for s, cmd, _ in bag.turn_msgs:
        by_stamp.setdefault(s, cmd)
    for f in bag.frames:
        f.turn_topic = by_stamp.get(f.stamp)


def bag_summary(bag, label, is_reference=False):
    fr = bag.frames
    out = {"label": label, "path": bag.path, "frames": len(fr), "duplicate_stamps_dropped": bag.duplicate_stamps, "empty_messages": bag.empty_msgs,
           "points_per_trajectory": sorted(collections.Counter(len(f.x) for f in fr).items()),
           "messages_with_more_than_one_candidate": sum(1 for f in fr if f.n_cand > 1),
           "topic_message_counts": {k.replace(PN, "<node>"): v for k, v in sorted(bag.topic_counts.items())}}
    if fr:
        out["first_stamp_ns"], out["last_stamp_ns"] = min(f.stamp for f in fr), max(f.stamp for f in fr)
        out["stamp_span_s"] = rnd((out["last_stamp_ns"] - out["first_stamp_ns"]) / 1e9, 3)
        out["candidate_turn_command_values"] = dict(sorted(collections.Counter(f.turn for f in fr).items(), key=lambda kv: str(kv[0])))
    out["turn_topic_messages"] = len(bag.turn_msgs)
    out["turn_topic_command_values"] = dict(sorted(collections.Counter(c for _, c, _ in bag.turn_msgs).items()))
    times = [f.t_bag for f in fr if f.t_bag is not None]
    if len(times) > 2:
        gaps = [(b - a) / 1e6 for a, b in zip(times, times[1:])]
        out["candidate_period_ms"] = {"p50": rnd(pct(gaps, .5), 3), "p95": rnd(pct(gaps, .95), 3), "p99": rnd(pct(gaps, .99), 3), "max": rnd(max(gaps), 3),
                                      "gaps_over_150_ms": sum(1 for g in gaps if g > 150.0), "n": len(gaps)}
    out["inference_time_ms"] = stats(bag.inf)
    out["processing_time_ms"] = stats(bag.proc)
    if is_reference:
        out["timing_note"] = "reference recorded under concurrent CPU load: the timing fields are NOT valid benchmarks (inputs and trajectories are)"
    if bag.diag:
        lv = collections.Counter(l for _, l, _ in bag.diag)
        out["inference_status"] = {"messages": len(bag.diag), "levels": {{0: "OK", 1: "WARN", 2: "ERROR", 3: "STALE"}.get(k, str(k)): v for k, v in sorted(lv.items())},
                                   "non_ok_messages": collections.Counter(m for _, l, m in bag.diag if l != 0).most_common(8)}
    return out


# ----------------------------------------------------------------------------------------------------------------- metrics

def crosstrack_py(ax, ay, bx, by, extend=1.0):
    """Distance of every B point to the polyline through the A points (extended tangentially by `extend` m at both ends)."""
    px, py = list(ax), list(ay)
    if len(px) >= 2:
        for first in (True, False):
            i, j = (0, 1) if first else (len(px) - 1, len(px) - 2)
            dx, dy = px[i] - px[j], py[i] - py[j]
            n = math.hypot(dx, dy)
            if n > 1e-9 and extend > 0:
                ex, ey = px[i] + dx / n * extend, py[i] + dy / n * extend
                if first:
                    px.insert(0, ex), py.insert(0, ey)
                else:
                    px.append(ex), py.append(ey)
    out = []
    for qx, qy in zip(bx, by):
        best = math.inf
        if len(px) == 1:
            best = math.hypot(qx - px[0], qy - py[0])
        for k in range(len(px) - 1):
            sx, sy = px[k + 1] - px[k], py[k + 1] - py[k]
            L2 = sx * sx + sy * sy
            u = 0.0 if L2 < 1e-18 else max(0.0, min(1.0, ((qx - px[k]) * sx + (qy - py[k]) * sy) / L2))
            d = math.hypot(qx - (px[k] + u * sx), qy - (py[k] + u * sy))
            if d < best:
                best = d
        out.append(best)
    return out


def crosstrack(ax, ay, bx, by, extend=1.0):
    try:
        import numpy as np
    except ImportError:
        return crosstrack_py(ax, ay, bx, by, extend)
    px, py = np.asarray(ax, float), np.asarray(ay, float)
    if len(px) >= 2:
        d0 = np.array([px[0] - px[1], py[0] - py[1]]); n0 = np.hypot(*d0)
        d1 = np.array([px[-1] - px[-2], py[-1] - py[-2]]); n1 = np.hypot(*d1)
        head = [px[0] + d0[0] / n0 * extend] if n0 > 1e-9 and extend > 0 else []
        headv = [py[0] + d0[1] / n0 * extend] if n0 > 1e-9 and extend > 0 else []
        tail = [px[-1] + d1[0] / n1 * extend] if n1 > 1e-9 and extend > 0 else []
        tailv = [py[-1] + d1[1] / n1 * extend] if n1 > 1e-9 and extend > 0 else []
        px, py = np.concatenate([head, px, tail]), np.concatenate([headv, py, tailv])
    qx, qy = np.asarray(bx, float)[:, None], np.asarray(by, float)[:, None]
    if len(px) == 1:
        return list(np.hypot(qx[:, 0] - px[0], qy[:, 0] - py[0]))
    sx, sy = (px[1:] - px[:-1])[None, :], (py[1:] - py[:-1])[None, :]
    L2 = sx * sx + sy * sy
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(L2 < 1e-18, 0.0, ((qx - px[:-1][None, :]) * sx + (qy - py[:-1][None, :]) * sy) / np.where(L2 < 1e-18, 1.0, L2))
    u = np.clip(u, 0.0, 1.0)
    d = np.hypot(qx - (px[:-1][None, :] + u * sx), qy - (py[:-1][None, :] + u * sy))
    return list(d.min(axis=1))


def go_stop(f, k, thr):
    n = max(1, min(k, len(f.v)))
    return "stop" if sum(f.v[:n]) / n < thr else "go"


def pair_metrics(a, b, stop_k=10, stop_speed=0.5):
    """Metrics of frame b against frame a (a = baseline). None when the point counts differ."""
    n = len(a.x)
    if n == 0 or n != len(b.x):
        return None
    d = [math.hypot(p - q, r - s) for p, q, r, s in zip(a.x, b.x, a.y, b.y)]
    yw = [abs(wrap_pi(p - q)) for p, q in zip(a.yaw, b.yaw)]
    dv = [abs(p - q) for p, q in zip(a.v, b.v)]
    k = max(1, min(stop_k, n))
    ct = [float(x) for x in crosstrack(a.x, a.y, b.x, b.y)]
    return {"d": d, "pos_mean_m": sum(d) / n, "pos_max_m": max(d), "pos_last_m": d[-1],
            "crosstrack_mean_m": sum(ct) / n, "crosstrack_max_m": max(ct),
            "yaw_mean_rad": sum(yw) / n, "yaw_max_rad": max(yw), "yaw_last_rad": yw[-1],
            "vel_mean_mps": sum(dv) / n, "vel_max_mps": max(dv), "vel_first_mps": dv[0],
            "vel_first_k_mps": abs(sum(a.v[:k]) - sum(b.v[:k])) / k,
            "acc_max_mps2": max(abs(p - q) for p, q in zip(a.acc, b.acc)),
            "tfs_differ": a.tfs != b.tfs,
            "turn_candidate_agree": a.turn == b.turn, "turn_candidate": (a.turn, b.turn),
            "turn_topic_agree": None if a.turn_topic is None or b.turn_topic is None else a.turn_topic == b.turn_topic,
            "turn_topic": (a.turn_topic, b.turn_topic),
            "stop_go": (go_stop(a, stop_k, stop_speed), go_stop(b, stop_k, stop_speed))}


def pair_exact(A, B):
    """-> (pairs [(a, b, offset_ns)], a_only, b_only) by equal header stamp."""
    bs = {f.stamp: f for f in B}
    pairs, a_only = [], []
    for a in A:
        b = bs.pop(a.stamp, None)
        if b is None:
            a_only.append(a)
        else:
            pairs.append((a, b, 0))
    return pairs, a_only, list(bs.values())


def pair_nearest(A, B, tol_ns):
    """Every A frame with the nearest B frame within tol_ns, one B frame at most once (the closer A wins)."""
    Bs = sorted(B, key=lambda f: f.stamp)
    keys = [f.stamp for f in Bs]
    cand = {}
    for ai, a in enumerate(A):
        i = bisect.bisect_left(keys, a.stamp)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(keys):
                off = keys[j] - a.stamp
                if abs(off) <= tol_ns and (best is None or abs(off) < abs(best[1])):
                    best = (j, off)
        if best is not None:
            j, off = best
            if j not in cand or abs(off) < abs(cand[j][2]):
                cand[j] = (ai, a, off)
    used_a = {v[0] for v in cand.values()}
    pairs = sorted(((a, Bs[j], off) for j, (ai, a, off) in cand.items()), key=lambda t: t[0].stamp)
    a_only = [a for ai, a in enumerate(A) if ai not in used_a]
    b_only = [Bs[j] for j in range(len(Bs)) if j not in cand]
    return pairs, a_only, b_only


def nearest_offset_histogram(A, B, bin_ms=12.5):
    """Distance [ms] of each A stamp to the nearest B stamp, in bins (the histogram compare_replay.py printed)."""
    keys = sorted(f.stamp for f in B)
    hist = collections.Counter()
    for a in A:
        i = bisect.bisect_left(keys, a.stamp)
        c = [abs(keys[j] - a.stamp) for j in (i - 1, i) if 0 <= j < len(keys)]
        if c:
            hist[round(min(c) / 1e6 / bin_ms) * bin_ms] += 1
    return {str(k): v for k, v in sorted(hist.items())}


def summarize(pairs, a_only, b_only, A, B, labels, stop_k, stop_speed):
    """Summary of one pairing. A, B are all frames of both bags (for the counts)."""
    la, lb = labels
    ms, differ_pts, differ_tfs = [], 0, 0
    for a, b, off in pairs:
        m = pair_metrics(a, b, stop_k, stop_speed)
        if m is None:
            differ_pts += 1
            continue
        m["_a"], m["_b"], m["_off_ms"] = a, b, off / 1e6
        ms.append(m)
        differ_tfs += m["tfs_differ"]
    res = {"matched": len(pairs), "compared": len(ms), "%s_only" % la: len(a_only), "%s_only" % lb: len(b_only),
           "points_per_trajectory_differs_in_frames": differ_pts, "time_from_start_differs_in_frames": differ_tfs}
    res["metrics"] = {k: stats([m[k] for m in ms]) for k, _ in METRICS}
    pm = [m["pos_max_m"] for m in ms]
    res["frames_with_pos_max_below_m"] = {("%g" % t): sum(1 for x in pm if x < t) for t in THRESHOLDS_M}
    res["frames_with_pos_max_at_least_m"] = {("%g" % t): sum(1 for x in pm if x >= t) for t in (1e-1, 0.5, 1.0)}
    first_bad = next((m["_a"].stamp for m in ms if m["pos_max_m"] > 1e-2), None)
    res["first_frame_with_pos_max_above_1e-2_m_s_since_first_%s_frame" % la] = (
        None if first_bad is None or not A else rnd((first_bad - min(f.stamp for f in A)) / 1e9, 2))
    if ms:
        offs = [abs(m["_off_ms"]) for m in ms]
        res["pair_stamp_offset_ms"] = {"abs_max": rnd(max(offs), 3), "abs_mean": rnd(sum(offs) / len(offs), 3), "exactly_equal": sum(1 for o in offs if o == 0)}
    # turn indicator agreement: the command inside the candidate, and /planning/turn_indicators_cmd with the same stamp
    tc = [m for m in ms]
    res["turn_command_in_candidate"] = {"compared": len(tc), "agree": sum(1 for m in tc if m["turn_candidate_agree"]),
                                        "disagree": sum(1 for m in tc if not m["turn_candidate_agree"]),
                                        "pairs_%s_to_%s" % (la, lb): dict(collections.Counter("%s->%s" % m["turn_candidate"] for m in tc))}
    tt = [m for m in ms if m["turn_topic_agree"] is not None]
    res["turn_command_on_topic"] = {"compared": len(tt), "agree": sum(1 for m in tt if m["turn_topic_agree"]), "disagree": sum(1 for m in tt if not m["turn_topic_agree"]),
                                    "not_comparable_missing_message": len(ms) - len(tt)}
    sg = collections.Counter("%s=%s,%s=%s" % (la, m["stop_go"][0], lb, m["stop_go"][1]) for m in ms)
    agree = sum(v for k, v in sg.items() if k.split(",")[0].split("=")[1] == k.split(",")[1].split("=")[1])
    res["stop_go"] = {"rule": "stop = mean planned speed over the first %d points < %g m/s" % (stop_k, stop_speed), "compared": len(ms), "agree": agree,
                      "agree_fraction": rnd(agree / len(ms)) if ms else None, "confusion": dict(sorted(sg.items())),
                      "%s_stop_frames" % la: sum(1 for m in ms if m["stop_go"][0] == "stop"), "%s_stop_frames" % lb: sum(1 for m in ms if m["stop_go"][1] == "stop")}
    # position error along the horizon
    if ms:
        n = min(len(m["d"]) for m in ms)
        prof = []
        for i in sorted({min(i, n - 1) for i in PROFILE_IDX}):
            col = [m["d"][i] for m in ms]
            t_s = ms[0]["_a"].tfs[i] / 1e9 if i < len(ms[0]["_a"].tfs) else None
            prof.append({"point": i, "time_from_start_s": rnd(t_s, 3), "mean_m": rnd(statistics.mean(col)), "p95_m": rnd(pct(col, .95)), "max_m": rnd(max(col))})
        res["position_error_by_horizon_point"] = prof
    res["_ms"] = ms
    return res


def compare(A, B, labels, tol_ms, stop_k, stop_speed):
    la, lb = labels
    ex = summarize(*pair_exact(A, B), A, B, labels, stop_k, stop_speed)
    ne = summarize(*pair_nearest(A, B, int(tol_ms * 1e6)), A, B, labels, stop_k, stop_speed)
    return {"a": la, "b": lb, "a_frames": len(A), "b_frames": len(B),
            "%s_stamp_to_nearest_%s_stamp_offset_ms_histogram_(12.5 ms bins)" % (la, lb): nearest_offset_histogram(A, B),
            "exact": ex, "nearest_within_%gms" % tol_ms: ne}


# ----------------------------------------------------------------------------------------------------------------- output

def strip_private(o):
    if isinstance(o, dict):
        return {k: strip_private(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [strip_private(v) for v in o]
    return o


def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x if abs(x) >= 1e-4 or x == 0 else "%.1e" % x
    return str(x)


def render_md(res):
    L = []
    L.append("# Trajectory comparison")
    L.append("")
    L.append("Reference `%s`: `%s`  " % (res["ref"]["label"], res["ref"]["path"]))
    for r in res["replays"]:
        L.append("Replay `%s`: `%s`  " % (r["label"], r["path"]))
    s = res["settings"]
    L.append("")
    L.append("Pairing: exact = equal header stamp; nearest = nearest stamp within %g ms (one B frame at most once). Stop rule: mean planned speed over the first %d points < %g m/s. "
             "Percentile = sorted value at index round(q (n-1)). Errors are |B - A| with A the baseline." % (s["tol_ms"], s["stop_points"], s["stop_speed"]))
    L.append("")
    L.append("## Bags")
    L.append("")
    L.append("| bag | frames | span s | cand. period p50 / p99 / max ms | inference_time_ms p50 / p95 / p99 / max | processing_time_ms p50 / p95 / p99 / max | inference_status |")
    L.append("| --- | ---: | ---: | --- | --- | --- | --- |")
    for label, b in res["bags"].items():
        cp = b.get("candidate_period_ms")
        it, pt = b["inference_time_ms"], b["processing_time_ms"]
        st = b.get("inference_status")
        L.append("| %s%s | %d | %s | %s | %s | %s | %s |" % (
            label, " (reference, timing not valid)" if label == res["ref"]["label"] else "", b["frames"], fmt(b.get("stamp_span_s"), 1),
            "%s / %s / %s" % (fmt(cp["p50"], 1), fmt(cp["p99"], 1), fmt(cp["max"], 1)) if cp else "-",
            "%s / %s / %s / %s" % tuple(fmt(it.get(k), 1) for k in ("p50", "p95", "p99", "max")) if it["n"] else "-",
            "%s / %s / %s / %s" % tuple(fmt(pt.get(k), 1) for k in ("p50", "p95", "p99", "max")) if pt["n"] else "-",
            ", ".join("%s %d" % kv for kv in st["levels"].items()) if st else "not recorded"))
    L.append("")
    L.append("## Headline")
    L.append("")
    L.append("| comparison | pairing | matched / A only / B only | pos max p50 / p95 / max [m] | pos last p95 / max [m] | crosstrack max p95 / max [m] | yaw max p95 [deg] | vel max p95 / max [m/s] | turn agree | stop/go agree |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for c in res["comparisons"]:
        for key, pair in c["pairings"].items():
            m = pair["metrics"]
            la, lb = c["a"], c["b"]
            if not pair["compared"]:
                L.append("| %s | %s | %d / %d / %d | no frame compared | | | | | | |" % (c["name"], key, pair["matched"], pair["%s_only" % la], pair["%s_only" % lb]))
                continue
            L.append("| %s | %s | %d / %d / %d | %s / %s / %s | %s / %s | %s / %s | %s | %s / %s | %d of %d | %d of %d |" % (
                c["name"], key, pair["matched"], pair["%s_only" % la], pair["%s_only" % lb],
                fmt(m["pos_max_m"]["p50"]), fmt(m["pos_max_m"]["p95"]), fmt(m["pos_max_m"]["max"]),
                fmt(m["pos_last_m"]["p95"]), fmt(m["pos_last_m"]["max"]), fmt(m["crosstrack_max_m"]["p95"]), fmt(m["crosstrack_max_m"]["max"]),
                fmt(math.degrees(m["yaw_max_rad"]["p95"]), 3), fmt(m["vel_max_mps"]["p95"]), fmt(m["vel_max_mps"]["max"]),
                pair["turn_command_in_candidate"]["agree"], pair["turn_command_in_candidate"]["compared"], pair["stop_go"]["agree"], pair["stop_go"]["compared"]))
    L.append("")
    for c in res["comparisons"]:
        L.append("## %s" % c["name"])
        L.append("")
        L.append("A = `%s` (%d frames), B = `%s` (%d frames). Stamp of each A frame to the nearest B stamp, histogram (ms: count): %s" % (
            c["a"], c["a_frames"], c["b"], c["b_frames"], json.dumps(c["offset_histogram_12.5ms"])))
        for key, pair in c["pairings"].items():
            L.append("")
            L.append("### %s pairing: %d matched, %d only in %s, %d only in %s" % (key, pair["matched"], pair["%s_only" % c["a"]], c["a"], pair["%s_only" % c["b"]], c["b"]))
            if not pair["compared"]:
                continue
            L.append("")
            L.append("| metric over %d frames | mean | p50 | p95 | p99 | max |" % pair["compared"])
            L.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for k, desc in METRICS:
                s = pair["metrics"][k]
                L.append("| %s | %s | %s | %s | %s | %s |" % (desc, fmt(s["mean"]), fmt(s["p50"]), fmt(s["p95"]), fmt(s["p99"]), fmt(s["max"])))
            L.append("")
            L.append("Frames with max position error below 1e-3 / 1e-2 / 1e-1 / 0.5 / 1 m: %s; at least 0.1 / 0.5 / 1 m: %s. Points per trajectory differ in %d frames, time_from_start in %d." % (
                " / ".join(str(v) for v in pair["frames_with_pos_max_below_m"].values()), " / ".join(str(v) for v in pair["frames_with_pos_max_at_least_m"].values()),
                pair["points_per_trajectory_differs_in_frames"], pair["time_from_start_differs_in_frames"]))
            fb = [v for k, v in pair.items() if k.startswith("first_frame_with_pos_max_above")]
            if fb and fb[0] is not None:
                L.append("First frame with a position error above 1 cm: %s s after the first %s frame." % (fb[0], c["a"]))
            tc, tt = pair["turn_command_in_candidate"], pair["turn_command_on_topic"]
            L.append("")
            L.append("Turn indicator command: in the candidate %d of %d agree (%s); on /planning/turn_indicators_cmd (same stamp) %d of %d agree (%d not comparable)." % (
                tc["agree"], tc["compared"], json.dumps(tc["pairs_%s_to_%s" % (c["a"], c["b"])]), tt["agree"], tt["compared"], tt["not_comparable_missing_message"]))
            sg = pair["stop_go"]
            L.append("Stop/go (%s): %d of %d frames agree (%s); %s stop in %d frames, %s stop in %d frames." % (
                sg["rule"], sg["agree"], sg["compared"], json.dumps(sg["confusion"]), c["a"], sg["%s_stop_frames" % c["a"]], c["b"], sg["%s_stop_frames" % c["b"]]))
            if pair.get("position_error_by_horizon_point"):
                L.append("")
                L.append("| horizon point (time_from_start s) | " + " | ".join("%d (%s)" % (p["point"], fmt(p["time_from_start_s"], 1)) for p in pair["position_error_by_horizon_point"]) + " |")
                L.append("| --- | " + " | ".join("---:" for _ in pair["position_error_by_horizon_point"]) + " |")
                for k, nm in (("mean_m", "position error mean [m]"), ("p95_m", "p95 [m]"), ("max_m", "max [m]")):
                    L.append("| %s | " % nm + " | ".join(fmt(p[k]) for p in pair["position_error_by_horizon_point"]) + " |")
        L.append("")
    return "\n".join(L) + "\n"


CSV_COLS = ("a_stamp_ns", "b_stamp_ns", "offset_ms", "pos_mean_m", "pos_max_m", "pos_last_m", "crosstrack_mean_m", "crosstrack_max_m", "yaw_mean_rad",
            "yaw_max_rad", "yaw_last_rad", "vel_mean_mps", "vel_max_mps", "vel_first_mps", "acc_max_mps2", "turn_candidate_a", "turn_candidate_b",
            "stop_go_a", "stop_go_b")


def write_csv(path, ms):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(CSV_COLS) + "\n")
        for m in ms:
            row = [m["_a"].stamp, m["_b"].stamp, "%.3f" % m["_off_ms"]] + ["%.9g" % m[k] for k in CSV_COLS[3:15]] + [
                m["turn_candidate"][0], m["turn_candidate"][1], m["stop_go"][0], m["stop_go"][1]]
            fh.write(",".join(str(x) for x in row) + "\n")


def run(ref_path, replays, ref_label="ref", pairs=None, tol_ms=30.0, stop_k=10, stop_speed=0.5, csv_dir=None, loader=read_bag):
    """replays: [(label, path)]. pairs: None = automatic, [] = none, or [(b_label, a_label)]. -> result dict (JSON-able)."""
    labels = [ref_label] + [l for l, _ in replays]
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be distinct: %s" % labels)
    bags = {ref_label: loader(ref_path)}
    for l, p in replays:
        bags[l] = loader(p)
    plan = [(l, ref_label) for l, _ in replays]
    if pairs is None:
        plan += [(replays[j][0], replays[i][0]) for i in range(len(replays)) for j in range(i + 1, len(replays))]
    else:
        plan += pairs
    res = {"tool": "compare_trajectories.py", "ref": {"label": ref_label, "path": ref_path}, "replays": [{"label": l, "path": p} for l, p in replays],
           "settings": {"tol_ms": tol_ms, "stop_points": stop_k, "stop_speed": stop_speed},
           "bags": {l: bag_summary(b, l, l == ref_label) for l, b in bags.items()}, "comparisons": []}
    for lb, la in plan:
        if la not in bags or lb not in bags:
            raise ValueError("--pair %s:%s names an unknown label (known: %s)" % (lb, la, ", ".join(bags)))
        c = compare(bags[la].frames, bags[lb].frames, (la, lb), tol_ms, stop_k, stop_speed)
        pairings = {"exact": c["exact"], "nearest_within_%gms" % tol_ms: c["nearest_within_%gms" % tol_ms]}
        hist = c["%s_stamp_to_nearest_%s_stamp_offset_ms_histogram_(12.5 ms bins)" % (la, lb)]
        res["comparisons"].append({"name": "%s vs %s" % (lb, la), "a": la, "b": lb, "a_frames": c["a_frames"], "b_frames": c["b_frames"],
                                   "offset_histogram_12.5ms": hist, "pairings": pairings})
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
        for c in res["comparisons"]:
            for key, pair in c["pairings"].items():
                write_csv(os.path.join(csv_dir, "%s_vs_%s_%s.csv" % (c["b"], c["a"], key.split("_")[0])), pair["_ms"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref_bag", help="reference rosbag2 directory")
    ap.add_argument("--replay", action="append", default=[], metavar="LABEL=BAG", help="replay bag with a label (repeatable)")
    ap.add_argument("--ref-label", default="ref")
    ap.add_argument("--pair", action="append", default=None, metavar="B:A", help="comparison B vs A by label (repeatable; 'none' = no replay-vs-replay)")
    ap.add_argument("--json", metavar="FILE")
    ap.add_argument("--md", metavar="FILE")
    ap.add_argument("--csv", metavar="DIR", help="write the per-frame metrics of every comparison and pairing here")
    ap.add_argument("--tol-ms", type=float, default=30.0)
    ap.add_argument("--stop-speed", type=float, default=0.5)
    ap.add_argument("--stop-points", type=int, default=10)
    ap.add_argument("--quiet", action="store_true", help="do not print the markdown")
    a = ap.parse_args(argv)
    if not a.replay:
        ap.error("at least one --replay LABEL=BAG is required")
    replays = []
    for r in a.replay:
        if "=" not in r:
            ap.error("--replay wants LABEL=BAG, got %r" % r)
        l, p = r.split("=", 1)
        replays.append((l, p))
    pairs = None
    if a.pair is not None:
        pairs = []
        for p in a.pair:
            if p == "none":
                continue
            if ":" not in p:
                ap.error("--pair wants B:A, got %r" % p)
            pairs.append(tuple(p.split(":", 1)))
    try:
        res = run(a.ref_bag, replays, a.ref_label, pairs if a.pair is not None else None, a.tol_ms, a.stop_points, a.stop_speed, a.csv)
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        print("compare_trajectories.py: %s" % e, file=sys.stderr)
        return 2
    md = render_md(res)
    out = strip_private(res)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    if a.md:
        with open(a.md, "w", encoding="utf-8") as fh:
            fh.write(md)
    if not a.quiet:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
