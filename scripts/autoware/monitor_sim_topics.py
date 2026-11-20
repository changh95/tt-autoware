#!/usr/bin/env python3
"""monitor_sim_topics.py - measure topic rates, object counts and *_time_ms timings of a running Autoware stack (run INSIDE the container).

Used by run_logging_sim.sh while a rosbag is replayed; works on any running stack:
    python3 /ttaw_scripts/monitor_sim_topics.py --use-sim-time --seconds 160 --init-gnss \
        --rate-regex '^/perception/object_recognition/(detection|tracking)?/?(centerpoint/)?objects$' \
        --objects-regex 'objects$' --timing 'lidar_centerpoint.*/debug/' --report /ws/ttaw_sim/run/monitor.json

What it records over the window (wall clock seconds)
  rates     per matched topic: message count, wall-clock Hz, node-clock Hz (= simulation time when --use-sim-time, i.e. the rate the
            node sees relative to the bag), period p50/p95/max in ms
  objects   for every matched topic whose message has an `objects` list: how many messages were non-empty, mean / median / max count
  timing    min / median / mean / p95 / max of std_msgs Float64/Float32 (+Stamped) topics matched by --timing (ms values published by
            the nodes themselves, e.g. lidar_centerpoint processing_time_ms)
  ego       first/last pose of /localization/kinematic_state (did localization run and move the ego?)
With --init-gnss it first waits for /sensing/gnss/pose_with_covariance and then calls /api/localization/initialize with an
empty pose list, which Autoware answers by initialising the pose from GNSS (what the "Initial pose by GNSS" button does).
"""
import argparse
import json
import math
import re
import statistics
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message

BEST_EFFORT = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
NUMERIC = ("/Float64", "/Float64Stamped", "/Float32", "/Float32Stamped")


def pctl(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


class Monitor(Node):
    def __init__(self, a):
        super().__init__("ttaw_monitor_sim_topics")
        if a.use_sim_time:
            self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.a = a
        self.subs = {}
        self.wall = {}
        self.ros = {}
        self.objs = {}
        self.timing = {}
        self.ego = []
        self.gnss_seen = False
        self.t_start = None

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_msg(self, topic, m):
        if self.t_start is None:
            return
        self.wall.setdefault(topic, []).append(time.monotonic())
        self.ros.setdefault(topic, []).append(self.now_s())
        if hasattr(m, "objects"):
            self.objs.setdefault(topic, []).append(len(m.objects))

    def on_num(self, topic, m):
        if self.t_start is not None:
            self.timing.setdefault(topic, []).append(float(m.data))

    def on_ego(self, m):
        if self.t_start is not None:
            p = m.pose.pose.position
            self.ego.append((time.monotonic(), p.x, p.y, m.twist.twist.linear.x))
        self.on_msg("/localization/kinematic_state", m)

    def discover(self):
        for name, types in self.get_topic_names_and_types():
            if name in self.subs:
                continue
            ty = types[0]
            try:
                if name == "/sensing/gnss/pose_with_covariance":
                    self.subs[name] = self.create_subscription(get_message(ty), name, lambda m: setattr(self, "gnss_seen", True), BEST_EFFORT)
                elif name == "/localization/kinematic_state":
                    self.subs[name] = self.create_subscription(get_message(ty), name, self.on_ego, BEST_EFFORT)
                elif name in self.a.rate_topic or any(re.search(r, name) for r in self.a.rate_regex):
                    # raw=True: count big sensor messages without paying for their Python deserialisation
                    raw = ty.endswith(("/PointCloud2", "/Image", "/CompressedImage"))
                    self.subs[name] = self.create_subscription(get_message(ty), name, lambda m, n=name: self.on_msg(n, m), BEST_EFFORT, raw=raw)
                elif any(re.search(r, name) for r in self.a.timing) and ty.endswith(NUMERIC):
                    self.subs[name] = self.create_subscription(get_message(ty), name, lambda m, n=name: self.on_num(n, m), BEST_EFFORT)
            except Exception as e:  # unknown message type in this image
                self.get_logger().warn(f"cannot subscribe to {name} [{ty}]: {e}")

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=min(0.05, max(0.0, end - time.monotonic())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60.0, help="wall-clock length of the measurement window")
    ap.add_argument("--use-sim-time", action="store_true", help="node clock = /clock (rosbag replay)")
    ap.add_argument("--rate-topic", action="append", default=[], help="exact topic name (repeatable)")
    ap.add_argument("--rate-regex", action="append", default=[], help="regex of topic names to measure (repeatable)")
    ap.add_argument("--timing", action="append", default=[], help="regex of numeric timing topics to summarise (repeatable)")
    ap.add_argument("--init-gnss", action="store_true", help="initialise the pose from GNSS once /sensing/gnss/pose_with_covariance arrives")
    ap.add_argument("--init-wait", type=float, default=90.0, help="max wall seconds to wait for GNSS before giving up on --init-gnss")
    ap.add_argument("--init-retry", type=float, default=6.0, help="seconds between GNSS initialisation attempts")
    ap.add_argument("--init-attempts", type=int, default=12, help="maximum number of GNSS initialisation attempts")
    ap.add_argument("--report", help="write the JSON report here")
    a = ap.parse_args()

    rclpy.init()
    m = Monitor(a)
    rep = {"window_wall_s": a.seconds, "init_gnss": None}
    m.discover()
    m.spin_for(1.0)
    t_begin = time.monotonic()
    t_end = t_begin + a.seconds
    last_disc = 0.0
    init_done = not a.init_gnss
    next_init = 0.0
    m.t_start = time.monotonic()          # start counting immediately; the bag may already be playing
    t0_ros = m.now_s()
    cli = None
    if a.init_gnss:
        from autoware_adapi_v1_msgs.srv import InitializeLocalization
        cli = m.create_client(InitializeLocalization, "/api/localization/initialize")
    while time.monotonic() < t_end and rclpy.ok():
        m.spin_for(0.1)
        now = time.monotonic()
        if now - last_disc > 3.0:
            m.discover()
            last_disc = now
        # GNSS initialisation: NDT needs a concatenated point cloud (it arrives ~0.5 s of bag time after the GNSS fix), so a first attempt can
        # answer ERROR_ESTIMATION "align server failed"; retry every --init-retry s until it succeeds or --init-attempts are used.
        if not init_done and (m.gnss_seen or now - t_begin > a.init_wait) and now >= next_init:
            st = rep["init_gnss"] = rep["init_gnss"] or {"gnss_pose_seen": m.gnss_seen, "t_first_attempt_wall": round(now - t_begin, 1), "attempts": []}
            if not m.gnss_seen or not cli.wait_for_service(timeout_sec=5.0):
                init_done = True
            else:
                fut = cli.call_async(InitializeLocalization.Request())     # empty pose list = initialise from GNSS
                end = time.monotonic() + 30
                while not fut.done() and time.monotonic() < end:
                    rclpy.spin_once(m, timeout_sec=0.1)
                res = None
                if fut.done():
                    r = fut.result().status
                    res = {"success": bool(r.success), "code": r.code, "message": r.message}
                st["attempts"].append({"t_wall": round(time.monotonic() - t_begin, 1), "result": res})
                print("[monitor] init-gnss attempt", len(st["attempts"]), res, flush=True)
                if (res and res["success"]) or len(st["attempts"]) >= a.init_attempts:
                    st["success"] = bool(res and res["success"])
                    st["t_success_wall"] = round(time.monotonic() - t_begin, 1) if st["success"] else None
                    init_done = True
                next_init = time.monotonic() + a.init_retry
    wall_total = time.monotonic() - t_begin
    ros_total = m.now_s() - t0_ros
    rep["wall_s"] = round(wall_total, 1)
    rep["node_clock_s"] = round(ros_total, 1)
    rep["rate_stats"], rep["object_stats"], rep["timing_stats"] = {}, {}, {}
    for topic, ts in sorted(m.wall.items()):
        ros = m.ros[topic]
        d = {"n": len(ts)}
        if len(ts) >= 2:
            dt = [b - x for x, b in zip(ts, ts[1:])]
            d.update({"wall_hz": round((len(ts) - 1) / (ts[-1] - ts[0]), 3) if ts[-1] > ts[0] else None,
                      "node_clock_hz": round((len(ts) - 1) / (ros[-1] - ros[0]), 3) if ros[-1] > ros[0] else None,
                      "period_wall_ms_p50": round(1e3 * pctl(dt, 0.5), 1), "period_wall_ms_p95": round(1e3 * pctl(dt, 0.95), 1),
                      "period_wall_ms_max": round(1e3 * max(dt), 1), "span_wall_s": round(ts[-1] - ts[0], 1)})
            rd = [b - x for x, b in zip(ros, ros[1:]) if b >= x]
            if rd:
                d["period_node_ms_p50"] = round(1e3 * pctl(rd, 0.5), 1)
                d["period_node_ms_max"] = round(1e3 * max(rd), 1)
        rep["rate_stats"][topic] = d
    for topic, c in sorted(m.objs.items()):
        nz = [x for x in c if x > 0]
        rep["object_stats"][topic] = {"n": len(c), "non_empty": len(nz), "non_empty_frac": round(len(nz) / len(c), 3),
                                      "mean": round(statistics.mean(c), 2), "median": statistics.median(c), "max": max(c),
                                      "mean_when_non_empty": round(statistics.mean(nz), 2) if nz else 0}
    for topic, v in sorted(m.timing.items()):
        v2 = v[2:] if len(v) > 6 else v
        rep["timing_stats"][topic] = {"n": len(v), "min": round(min(v2), 3), "median": round(statistics.median(v2), 3),
                                      "mean": round(statistics.mean(v2), 3), "p95": round(pctl(v2, 0.95), 3), "max": round(max(v2), 3)}
    if m.ego:
        rep["ego"] = {"n": len(m.ego), "first_xy": [round(m.ego[0][1], 2), round(m.ego[0][2], 2)], "last_xy": [round(m.ego[-1][1], 2), round(m.ego[-1][2], 2)],
                      "displacement_m": round(math.dist(m.ego[0][1:3], m.ego[-1][1:3]), 2),
                      "path_length_m": round(sum(math.dist(p[1:3], q[1:3]) for p, q in zip(m.ego, m.ego[1:])), 2),
                      "v_max_mps": round(max(e[3] for e in m.ego), 2)}
    print(json.dumps(rep, indent=1))
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    m.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
