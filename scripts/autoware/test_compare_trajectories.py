#!/usr/bin/env python3
"""test_compare_trajectories.py - self-test of compare_trajectories.py with SYNTHETIC data only (no real bag, no chip, no GPU).

USAGE (inside a --no-gpu Autoware container, ROS sourced; the second part writes tiny rosbag2 bags to a temp directory)
    scripts/autoware/run.sh --no-gpu --rm --name ttaw-p2-selftest --ws $TTAW_HOME/aw_ws_tt -e ROS_LOG_DIR=/tmp/ros_log \\
        -v $PWD/scripts/autoware:/ttaw_scripts:ro -- python3 /ttaw_scripts/test_compare_trajectories.py
    python3 test_compare_trajectories.py --no-ros       # only the metric code (needs no ROS; numpy optional)
Part 1 (no ROS): percentile convention, wrap-around of the heading error, exact and nearest stamp pairing, every per-frame metric against a known
synthetic offset (position, crosstrack, heading, velocity, acceleration, turn command, stop/go), the numpy and the pure-Python
crosstrack agree. Part 2 (ROS): three synthetic bags (reference; replay "a" with two missing frames, one extra frame, a 1 cm position offset, two turn
commands that differ and inference_status diagnostics; replay "b" with every stamp 25 ms later and the same path) are written with rosbag2_py, read back
and compared through run() and through the command line (JSON, markdown and csv written, unknown label and missing bag refused).
Exit code 0 only if every test passed; prints one PASS/FAIL line per test.
"""
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_trajectories as ct  # noqa: E402

RESULTS = []


def test(fn):
    RESULTS.append(fn)
    return fn


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def line_frame(stamp, x0=0.0, v=4.0, n=80, dt=0.1, y0=0.0, yaw=0.0, turn=1, turn_topic=None, acc=0.0):
    """A straight trajectory along x at speed v: point i at time_from_start (i + 1) * dt."""
    f = ct.Frame(stamp, [x0 + v * dt * (i + 1) for i in range(n)], [y0] * n, [yaw] * n, [v] * n, [acc] * n,
                 [int(round((i + 1) * dt * 1e9)) for i in range(n)], turn, stamp + 30_000_000)
    f.turn_topic = turn if turn_topic is None else turn_topic
    return f


# ----------------------------------------------------------------------------------------------------------------- part 1

@test
def t_percentile_convention():
    v = list(range(1, 6))
    check(ct.pct(v, .5) == 3 and ct.pct(v, 1.0) == 5 and ct.pct(v, 0.0) == 1, "pct of 1..5")
    v = [float(i) for i in range(85)]
    check(ct.pct(v, .95) == 80.0, "p95 of 85 values is the value at index round(.95 * 84) = 80, got %r" % ct.pct(v, .95))
    s = ct.stats([0.0, 1.0, 2.0, 3.0])
    check(s["n"] == 4 and close(s["mean"], 1.5) and s["max"] == 3.0 and s["p50"] == 2.0, "stats %r" % s)
    check(ct.stats([]) == {"n": 0}, "empty stats")
    check(ct.stats([None, 1.0])["n"] == 1, "None values are skipped")


@test
def t_heading_wrap_and_quaternion():
    check(close(ct.wrap_pi(3.2), 3.2 - 2 * math.pi), "wrap_pi(3.2)")
    a, b = line_frame(0, yaw=3.1), line_frame(0, yaw=-3.1)
    m = ct.pair_metrics(a, b)
    check(close(m["yaw_max_rad"], 2 * math.pi - 6.2, 1e-9), "heading difference across +-pi is 0.083 rad, got %r" % m["yaw_max_rad"])

    class Q:
        x = y = 0.0
        z, w = math.sin(0.4), math.cos(0.4)
    check(close(ct.yaw_of(Q), 0.8), "yaw of a quaternion about z by 0.8 rad")


@test
def t_pair_metrics_known_offsets():
    a = line_frame(0, turn=1, acc=0.5)
    # position: every point 0.5 m further along x, but 0.7 m at point 0 and 0.9 m at point 40 (mean, max and last differ); heading +0.1, +0.3 at point 10;
    # speed +0.3, +0.5 at point 0 and +0.6 at point 5; acceleration -0.2
    b = line_frame(0, v=4.0, turn=1, acc=0.3, yaw=0.1)
    b.x = [p + (0.7 if i == 0 else 0.9 if i == 40 else 0.5) for i, p in enumerate(a.x)]
    b.yaw[10] = 0.3
    b.v = [4.0 + (0.5 if i == 0 else 0.6 if i == 5 else 0.3) for i in range(80)]
    m = ct.pair_metrics(a, b)
    check(close(m["pos_mean_m"], 0.5 + 0.6 / 80) and close(m["pos_max_m"], 0.9) and close(m["pos_last_m"], 0.5), "position %r %r %r" % (m["pos_mean_m"], m["pos_max_m"], m["pos_last_m"]))
    check(close(m["crosstrack_max_m"], 0.0, 1e-9), "an offset along the path has no crosstrack error: %r" % m["crosstrack_max_m"])
    check(close(m["yaw_mean_rad"], 0.1 + 0.2 / 80) and close(m["yaw_max_rad"], 0.3) and close(m["yaw_last_rad"], 0.1), "heading %r %r %r" % (m["yaw_mean_rad"], m["yaw_max_rad"], m["yaw_last_rad"]))
    check(close(m["vel_mean_mps"], 0.3 + (0.2 + 0.3) / 80, 1e-9) and close(m["vel_max_mps"], 0.6, 1e-9) and close(m["vel_first_mps"], 0.5, 1e-9)
          and close(m["vel_first_k_mps"], (0.5 + 0.6 + 8 * 0.3) / 10, 1e-9), "velocity %r %r %r %r" % (m["vel_mean_mps"], m["vel_max_mps"], m["vel_first_mps"], m["vel_first_k_mps"]))
    check(close(m["acc_max_mps2"], 0.2), "acceleration")
    check(m["turn_candidate_agree"] and m["turn_topic_agree"] and not m["tfs_differ"], "turn agree, same time_from_start")
    check(m["stop_go"] == ("go", "go"), "stop/go %r" % (m["stop_go"],))
    # lateral offset: crosstrack = the offset
    c = line_frame(0, y0=0.3)
    m = ct.pair_metrics(a, c)
    check(close(m["crosstrack_mean_m"], 0.3) and close(m["crosstrack_max_m"], 0.3), "lateral offset 0.3 gives crosstrack 0.3, got %r" % m["crosstrack_max_m"])
    # turn command and stop/go disagreement
    d = line_frame(0, v=0.2, turn=2, turn_topic=3)
    m = ct.pair_metrics(a, d)
    check(not m["turn_candidate_agree"] and m["turn_candidate"] == (1, 2) and m["turn_topic_agree"] is False, "turn disagreement")
    check(m["stop_go"] == ("go", "stop"), "stop/go disagreement %r" % (m["stop_go"],))
    e = line_frame(0)
    e.turn_topic = None
    check(ct.pair_metrics(a, e)["turn_topic_agree"] is None, "a missing topic message is 'not comparable', not a disagreement")
    check(ct.pair_metrics(a, line_frame(0, n=79)) is None, "different point counts are not compared")
    f = line_frame(0)
    f.tfs[3] += 1
    check(ct.pair_metrics(a, f)["tfs_differ"], "time_from_start difference is flagged")


@test
def t_crosstrack_numpy_equals_python():
    rnd = random.Random(7)
    ax = [i * 0.4 for i in range(80)]
    ay = [math.sin(i * 0.05) for i in range(80)]
    bx = [x + rnd.uniform(-0.3, 0.3) for x in ax]
    by = [y + rnd.uniform(-0.3, 0.3) for y in ay]
    p = ct.crosstrack_py(ax, ay, bx, by)
    try:
        import numpy  # noqa: F401
    except ImportError:
        check(max(p) < 1.0, "pure Python path works (numpy not installed)")
        return
    n = ct.crosstrack(ax, ay, bx, by)
    check(max(abs(float(u) - float(v)) for u, v in zip(p, n)) < 1e-9, "numpy and pure-Python crosstrack differ")
    check(max(ct.crosstrack_py([0.0] * 3, [0.0] * 3, [1.0], [1.0])) > 1.4, "a stationary reference path is a point")


@test
def t_pairing_exact_and_nearest():
    ms = 1_000_000
    A = [line_frame(k * 100 * ms) for k in range(10)]
    # B: frames 0..3 exact, 4..7 shifted by +25 ms, frame 8 and 9 missing, three extra frames at 950, 960 and 970 ms (50 ms or more from every A frame)
    B = [line_frame(k * 100 * ms) for k in range(4)] + [line_frame(k * 100 * ms + 25 * ms) for k in range(4, 8)] + [line_frame(950 * ms), line_frame(960 * ms), line_frame(970 * ms)]
    pairs, a_only, b_only = ct.pair_exact(A, B)
    check(len(pairs) == 4 and len(a_only) == 6 and len(b_only) == 7, "exact: %d matched, %d A only, %d B only" % (len(pairs), len(a_only), len(b_only)))
    pairs, a_only, b_only = ct.pair_nearest(A, B, 30 * ms)
    offs = sorted({round(o / ms) for _, _, o in pairs})
    check(len(pairs) == 8 and offs == [0, 25] and len(a_only) == 2 and len(b_only) == 3, "nearest: %d pairs, offsets %r, %d A only, %d B only" % (len(pairs), offs, len(a_only), len(b_only)))
    # a B frame is used at most once: two A frames 10 ms apart share one nearby B frame, the closer A wins
    A2 = [line_frame(100 * ms), line_frame(110 * ms)]
    B2 = [line_frame(108 * ms)]
    pairs, a_only, b_only = ct.pair_nearest(A2, B2, 30 * ms)
    check(len(pairs) == 1 and pairs[0][0].stamp == 110 * ms and len(a_only) == 1 and not b_only, "one B frame at most once")
    # two B frames within the tolerance: the nearer one is taken, the offset keeps its sign (B - A)
    pairs, a_only, b_only = ct.pair_nearest([line_frame(100 * ms)], [line_frame(90 * ms), line_frame(115 * ms)], 30 * ms)
    check(len(pairs) == 1 and pairs[0][2] == -10 * ms and len(b_only) == 1 and b_only[0].stamp == 115 * ms, "nearest of two candidates: offset %r" % (pairs[0][2] if pairs else None))
    hist = ct.nearest_offset_histogram(A, B)
    check(sum(hist.values()) == 10 and hist["0.0"] == 4 and hist["25.0"] == 4 and hist["50.0"] == 1 and hist["75.0"] == 1, "offset histogram %r" % hist)


@test
def t_summarize_counts():
    ms = 1_000_000
    A = [line_frame(k * 100 * ms, v=(0.0 if k < 3 else 4.0), turn=(2 if k >= 6 else 1)) for k in range(10)]
    B = [line_frame(k * 100 * ms, x0=0.01, v=(0.0 if k < 3 else 4.0), turn=(2 if k >= 7 else 1)) for k in range(10) if k != 5]
    for f in B:
        f.x = [p + 0.01 for p in line_frame(f.stamp, v=(0.0 if f.v[0] == 0.0 else 4.0)).x]
    s = ct.summarize(*ct.pair_exact(A, B), A, B, ("ref", "x"), 10, 0.5)
    check(s["matched"] == 9 and s["ref_only"] == 1 and s["x_only"] == 0, "counts %r" % {k: s[k] for k in ("matched", "ref_only", "x_only")})
    check(close(s["metrics"]["pos_max_m"]["p50"], 0.01, 1e-9) and close(s["metrics"]["pos_max_m"]["max"], 0.01, 1e-9), "position error 1 cm")
    check(s["frames_with_pos_max_below_m"]["0.001"] == 0 and s["frames_with_pos_max_below_m"]["0.1"] == 9, "threshold counts %r" % s["frames_with_pos_max_below_m"])
    check(s["turn_command_in_candidate"]["disagree"] == 1 and s["turn_command_in_candidate"]["agree"] == 8, "turn agreement %r" % s["turn_command_in_candidate"])
    check(s["stop_go"]["agree"] == 9 and s["stop_go"]["ref_stop_frames"] == 3 and s["stop_go"]["x_stop_frames"] == 3, "stop/go %r" % s["stop_go"])
    check(len(s["position_error_by_horizon_point"]) == len(ct.PROFILE_IDX) and s["position_error_by_horizon_point"][-1]["point"] == 79, "horizon profile")
    check(close(s["position_error_by_horizon_point"][0]["time_from_start_s"], 0.1, 1e-9), "profile time of point 0 is 0.1 s")


# ----------------------------------------------------------------------------------------------------------------- part 2

def write_bags(tmp):
    import rosbag2_py
    from rclpy.serialization import serialize_message
    from autoware_internal_planning_msgs.msg import CandidateTrajectories, CandidateTrajectory, GeneratorInfo
    from autoware_planning_msgs.msg import TrajectoryPoint
    from autoware_vehicle_msgs.msg import TurnIndicatorsCommand
    from builtin_interfaces.msg import Duration, Time
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
    from std_msgs.msg import Float64

    def stamp_msg(ns):
        return Time(sec=ns // 10 ** 9, nanosec=ns % 10 ** 9)

    def cand_msg(f):
        c = CandidateTrajectory()
        c.header.stamp = stamp_msg(f.stamp)
        c.header.frame_id = "map"
        for i in range(len(f.x)):
            p = TrajectoryPoint()
            p.time_from_start = Duration(sec=f.tfs[i] // 10 ** 9, nanosec=f.tfs[i] % 10 ** 9)
            p.pose.position.x, p.pose.position.y = f.x[i], f.y[i]
            p.pose.orientation.z, p.pose.orientation.w = math.sin(f.yaw[i] / 2), math.cos(f.yaw[i] / 2)
            p.longitudinal_velocity_mps, p.acceleration_mps2 = f.v[i], f.acc[i]
            c.points.append(p)
        c.turn_indicators_command.stamp = stamp_msg(f.stamp)
        c.turn_indicators_command.command = f.turn
        m = CandidateTrajectories()
        m.candidate_trajectories.append(c)
        m.generator_info.append(GeneratorInfo())
        return m

    def write(name, frames, turn_topic_cmds, diag_levels=(), duplicate_of=None):
        path = os.path.join(tmp, name)
        w = rosbag2_py.SequentialWriter()
        w.open(rosbag2_py.StorageOptions(uri=path, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
        topics = {ct.CAND: "autoware_internal_planning_msgs/msg/CandidateTrajectories", ct.TURN: "autoware_vehicle_msgs/msg/TurnIndicatorsCommand",
                  ct.INF_T: "std_msgs/msg/Float64", ct.DIAG: "diagnostic_msgs/msg/DiagnosticArray"}
        for t, ty in topics.items():
            try:
                w.create_topic(rosbag2_py.TopicMetadata(name=t, type=ty, serialization_format="cdr"))
            except TypeError:
                w.create_topic(rosbag2_py.TopicMetadata(name=t, type=ty, serialization_format="cdr", offered_qos_profiles=""))
        for i, f in enumerate(frames):
            w.write(ct.CAND, serialize_message(cand_msg(f)), f.t_bag)
            t = TurnIndicatorsCommand()
            t.stamp, t.command = stamp_msg(f.stamp), turn_topic_cmds[i]
            w.write(ct.TURN, serialize_message(t), f.t_bag + 10_000)
            w.write(ct.INF_T, serialize_message(Float64(data=40.0 + i)), f.t_bag + 20_000)
        if duplicate_of is not None:          # the same candidate message published twice (a replay glitch): the second one must be dropped
            w.write(ct.CAND, serialize_message(cand_msg(frames[duplicate_of])), frames[duplicate_of].t_bag + 5_000_000)
        for i, lv in enumerate(diag_levels):
            d = DiagnosticArray()
            s = DiagnosticStatus()
            s.name, s.level, s.message = "diffusion_planner: inference_status", bytes([lv]), ("OK" if lv == 0 else "synthetic message %d" % lv)
            d.status.append(s)
            s2 = DiagnosticStatus()
            s2.name, s2.level = "other_node: something_else", bytes([2])
            d.status.append(s2)
            w.write(ct.DIAG, serialize_message(d), frames[0].t_bag + i * 1000)
        del w
        return path

    ms = 1_000_000
    t0 = 1_700_000_000 * 10 ** 9
    n = 20
    ref = [line_frame(t0 + k * 100 * ms, v=(0.0 if k < 4 else 4.0), x0=(0.0 if k < 4 else 4.0 * 0.1 * (k - 4)), turn=(2 if k >= 10 else 1)) for k in range(n)]
    ref_cmds = [f.turn for f in ref]
    # replay a: frames 5 and 6 missing, one extra frame, x + 1 cm, the turn command (candidate and topic) differs in frames 12 and 13
    a = []
    for k in range(n):
        if k in (5, 6):
            continue
        f = line_frame(t0 + k * 100 * ms, v=ref[k].v[0], x0=0.0, turn=(1 if k in (12, 13) else ref[k].turn))
        f.x = [p + 0.01 for p in ref[k].x]
        a.append(f)
    extra = line_frame(t0 + n * 100 * ms, v=4.0)
    a.append(extra)
    a_cmds = [3 if round((f.stamp - t0) / (100 * ms)) == 14 else f.turn for f in a]      # frame 14: the topic message differs although the candidate command agrees
    # replay b: every stamp 25 ms later, the same path in time: its points are the reference path's points 25 ms further on
    b = []
    for k in range(n):
        sh = 0.025 * ref[k].v[0]
        f = line_frame(t0 + k * 100 * ms + 25 * ms, v=ref[k].v[0], turn=ref[k].turn)
        f.x = [p + sh for p in ref[k].x]
        b.append(f)
    b_cmds = [f.turn for f in b]
    return (write("ref", ref, ref_cmds), write("a", a, a_cmds, diag_levels=(1, 1, 0, 0, 2, 0), duplicate_of=3), write("b", b, b_cmds), ref, a, b)


@test
def t_bags_roundtrip_and_run():
    try:
        import rosbag2_py  # noqa: F401
    except ImportError:
        raise AssertionError("rosbag2_py is not importable: run this inside the Autoware container (or pass --no-ros)")
    tmp = tempfile.mkdtemp(prefix="cmp_selftest_")
    try:
        pref, pa, pb, ref, a, b = write_bags(tmp)
        bag = ct.read_bag(pa)
        check(len(bag.frames) == 19 and len(bag.turn_msgs) == 19 and len(bag.inf) == 19, "bag a read back: %d frames, %d turn msgs, %d inference times" % (len(bag.frames), len(bag.turn_msgs), len(bag.inf)))
        check(bag.duplicate_stamps == 1 and bag.topic_counts[ct.CAND] == 20, "a duplicate candidate stamp is dropped and counted: %d dropped of %d messages" % (bag.duplicate_stamps, bag.topic_counts[ct.CAND]))
        check(len(bag.frames[0].x) == 80 and bag.frames[0].tfs[0] == 100_000_000 and bag.frames[0].turn_topic == bag.frames[0].turn, "frame fields read back")
        check([lv for _, lv, _ in bag.diag] == [1, 1, 0, 0, 2, 0], "only the inference_status statuses are kept, levels %r" % [lv for _, lv, _ in bag.diag])
        res = ct.run(pref, [("a", pa), ("b", pb)], tol_ms=30.0, csv_dir=os.path.join(tmp, "csv"))
        names = [c["name"] for c in res["comparisons"]]
        check(names == ["a vs ref", "b vs ref", "b vs a"], "comparisons %r" % names)
        ca, cb, cba = res["comparisons"]
        ex = ca["pairings"]["exact"]
        check(ex["matched"] == 18 and ex["ref_only"] == 2 and ex["a_only"] == 1, "a vs ref exact counts %r" % {k: ex[k] for k in ("matched", "ref_only", "a_only")})
        check(close(ex["metrics"]["pos_max_m"]["max"], 0.01, 1e-8) and close(ex["metrics"]["pos_max_m"]["p50"], 0.01, 1e-8), "a vs ref: 1 cm everywhere")
        check(ex["turn_command_in_candidate"]["disagree"] == 2 and ex["turn_command_in_candidate"]["agree"] == 16, "turn command in the candidate: frames 12 and 13 differ, %r" % ex["turn_command_in_candidate"])
        check(ex["turn_command_on_topic"]["disagree"] == 3 and ex["turn_command_on_topic"]["compared"] == 18, "turn command on the topic: frames 12, 13 and 14 differ, %r" % ex["turn_command_on_topic"])
        check(ex["stop_go"]["agree"] == 18, "stop/go agree in all 18 frames")
        exb, neb = cb["pairings"]["exact"], cb["pairings"]["nearest_within_30ms"]
        check(exb["matched"] == 0 and exb["ref_only"] == 20 and exb["b_only"] == 20, "b vs ref: no exact stamp matches (25 ms shift)")
        check(neb["matched"] == 20 and neb["ref_only"] == 0 and neb["b_only"] == 0, "b vs ref nearest: all 20 matched, got %r" % neb["matched"])
        check(0.0 < neb["metrics"]["pos_max_m"]["max"] <= 0.1001 and close(neb["metrics"]["pos_max_m"]["p95"], 0.1, 1e-6), "plain error is 25 ms of 4 m/s: %r" % neb["metrics"]["pos_max_m"])
        check(neb["metrics"]["crosstrack_max_m"]["max"] < 1e-6 and neb["turn_command_in_candidate"]["disagree"] == 0, "crosstrack 0, turn agree")
        check(neb["pair_stamp_offset_ms"]["abs_max"] == 25.0, "pair offset 25 ms")
        check(cba["a"] == "a" and cba["b"] == "b" and cba["pairings"]["nearest_within_30ms"]["matched"] == 18 and cba["pairings"]["nearest_within_30ms"]["a_only"] == 1, "b vs a nearest: 18 of a's 19 frames (the extra frame has no partner)")
        check(res["bags"]["a"]["inference_status"]["levels"] == {"OK": 3, "WARN": 2, "ERROR": 1}, "inference_status levels %r" % res["bags"]["a"]["inference_status"])
        check(res["bags"]["a"]["inference_time_ms"]["max"] == 58.0 and res["bags"]["ref"]["timing_note"], "timing stats and the reference note")
        check(os.path.isfile(os.path.join(tmp, "csv", "a_vs_ref_exact.csv")) and os.path.isfile(os.path.join(tmp, "csv", "b_vs_a_nearest.csv")), "csv files written")
        md = ct.render_md(res)
        check("## a vs ref" in md and "## b vs ref" in md and "## b vs a" in md and "## Headline" in md, "markdown sections")
        # command line: JSON, markdown, exit codes
        jp, mp = os.path.join(tmp, "o.json"), os.path.join(tmp, "o.md")
        r = subprocess.run([sys.executable, os.path.join(HERE, "compare_trajectories.py"), pref, "--replay", "a=" + pa, "--replay", "b=" + pb, "--json", jp, "--md", mp,
                            "--pair", "none", "--quiet"], capture_output=True, text=True)
        check(r.returncode == 0, "CLI exit %d: %s" % (r.returncode, r.stderr[-300:]))
        import json
        d = json.load(open(jp))
        check([c["name"] for c in d["comparisons"]] == ["a vs ref", "b vs ref"] and "## Headline" in open(mp).read(), "--pair none drops the replay-vs-replay comparison; JSON and markdown written")
        check('"_ms"' not in json.dumps(d) and '"_a"' not in json.dumps(d), "private per-frame data is not in the JSON")
        r = subprocess.run([sys.executable, os.path.join(HERE, "compare_trajectories.py"), pref, "--replay", "a=" + pa, "--pair", "zz:ref", "--quiet"], capture_output=True, text=True)
        check(r.returncode == 2 and "unknown label" in r.stderr, "an unknown label is refused with exit 2: %d %s" % (r.returncode, r.stderr[-200:]))
        r = subprocess.run([sys.executable, os.path.join(HERE, "compare_trajectories.py"), os.path.join(tmp, "nobag"), "--replay", "a=" + pa, "--quiet"], capture_output=True, text=True)
        check(r.returncode == 2, "a missing bag is refused with exit 2: %d" % r.returncode)
        r = subprocess.run([sys.executable, os.path.join(HERE, "compare_trajectories.py"), pref, "--replay", "ref=" + pa, "--quiet"], capture_output=True, text=True)
        check(r.returncode == 2 and "distinct" in r.stderr, "a replay label equal to the reference label is refused")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    no_ros = "--no-ros" in sys.argv
    failed = 0
    for fn in RESULTS:
        if no_ros and fn.__name__ == "t_bags_roundtrip_and_run":
            print("SKIP  %s (--no-ros)" % fn.__name__)
            continue
        try:
            fn()
            print("PASS  %s" % fn.__name__)
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print("FAIL  %s: %s" % (fn.__name__, e))
            if not isinstance(e, AssertionError):
                traceback.print_exc()
    n = len(RESULTS) - (1 if no_ros else 0)
    print("%d passed, %d failed%s" % (n - failed, failed, " (the bag tests were skipped: --no-ros)" if no_ros else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
