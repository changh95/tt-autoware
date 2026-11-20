#!/usr/bin/env python3
"""outage_recorder.py - timestamped record of what a running Autoware planning stack does around a server outage (run INSIDE the container).

Written for the node-level outage rehearsal N (design 7.3, work item P1-5b) and reusable for the P1-7 run B drill. It only listens; it never
publishes, never calls a service and never touches the planner. One JSON object per line (wall-clock `t` = time.time() when the message
reached this process, the same host clock as `date -u +%s.%N` and the ROS log stamps):

  k=sub    a topic was subscribed (topic, type)
  k=traj   autoware_planning_msgs/Trajectory below /planning: n points, first/last position, first and max point velocity, header stamp
  k=cand   CandidateTrajectories below /planning: number of candidates, points of the first one, its first velocity, header stamp
  k=ctrl   /control/command/control_cmd: velocity, acceleration, steering
  k=ego    /localization/kinematic_state, at most 20 per second: x, y, vx
  k=diag   /diagnostics statuses whose name matches --diag-regex: name, level, message (every message for inference_status, so the first OK after an
           ERROR is exact; the others when level or message change)
  k=state  API / fail-safe state topics (operation mode, MRM, route): the message as a flat dict, when it changes
  k=trigger  written once when the ego has been faster than --trigger-speed for --trigger-hold seconds (or --fallback-s seconds after
           autonomous mode began, whichever comes first); the file --trigger-file is created at the same moment (the host drill script waits for it)

Usage (inside the container, same DDS environment as the stack):
    python3 /ttaw_scripts/outage_recorder.py --out /ttaw_logs/<run>/recorder.jsonl --trigger-file /ttaw_logs/<run>/outage_trigger
Stops on SIGTERM / SIGINT or after --seconds.
"""
import argparse
import json
import re
import signal
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message

STATE_TOPICS = {"/api/operation_mode/state", "/api/fail_safe/mrm_state", "/api/routing/state", "/system/fail_safe/mrm_state",
                "/planning/mission_planning/route_state"}
AUTONOMOUS = 2   # autoware_adapi_v1_msgs/OperationModeState.AUTONOMOUS


def stamp_s(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def flat(d, prefix="", out=None):
    out = {} if out is None else out
    for k, v in d.items():
        key = prefix + k
        if isinstance(v, dict):
            flat(v, key + ".", out)
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], dict):
            out[key] = "[%d items]" % len(v)
        elif isinstance(v, (list, tuple)) and len(v) > 8:
            out[key] = "[%d items]" % len(v)
        else:
            out[key] = v if isinstance(v, (int, float, str, bool, list, tuple)) or v is None else str(v)
    return out


class Recorder(Node):
    def __init__(self, a):
        super().__init__("ttaw_outage_recorder")
        self.a = a
        self.f = open(a.out, "w", buffering=1)
        self.diag_re = re.compile(a.diag_regex)
        self.subs = {}
        self.last_ego = 0.0
        self.fast_since = None
        self.auto_since = None
        self.triggered = False
        self.last_state = {}
        self.last_diag = {}
        self.diag_names = set()

    def emit(self, **kw):
        kw["t"] = time.time()
        self.f.write(json.dumps(kw, separators=(",", ":")) + "\n")

    # ---- message handlers ------------------------------------------------------------------------------------------------
    def on_traj(self, topic, m):
        p = m.points
        if not p:
            self.emit(k="traj", topic=topic, stamp=stamp_s(m.header), n=0)
            return
        self.emit(k="traj", topic=topic, stamp=stamp_s(m.header), n=len(p), x0=round(p[0].pose.position.x, 3), y0=round(p[0].pose.position.y, 3),
                  xl=round(p[-1].pose.position.x, 3), yl=round(p[-1].pose.position.y, 3), v0=round(p[0].longitudinal_velocity_mps, 3),
                  vmax=round(max(q.longitudinal_velocity_mps for q in p), 3))

    def on_cand(self, topic, m):
        c = list(m.candidate_trajectories)
        first = c[0].points if c else []
        self.emit(k="cand", topic=topic, stamp=stamp_s(c[0].header) if c else None, ncand=len(c), n=len(first),
                  v0=round(first[0].longitudinal_velocity_mps, 3) if first else None)

    def on_ctrl(self, m):
        lon, lat = getattr(m, "longitudinal", None), getattr(m, "lateral", None)
        self.emit(k="ctrl", v=round(getattr(lon, "velocity", float("nan")), 3), acc=round(getattr(lon, "acceleration", float("nan")), 3),
                  steer=round(getattr(lat, "steering_tire_angle", float("nan")), 4))

    def on_ego(self, m):
        now = time.time()
        v = m.twist.twist.linear.x
        if now - self.last_ego >= 0.05:
            self.last_ego = now
            self.emit(k="ego", x=round(m.pose.pose.position.x, 3), y=round(m.pose.pose.position.y, 3), v=round(v, 3))
        if self.a.trigger_file and not self.triggered:
            if v >= self.a.trigger_speed:
                self.fast_since = self.fast_since or now
                if now - self.fast_since >= self.a.trigger_hold:
                    self.fire("ego speed %.2f m/s for %.1f s" % (v, now - self.fast_since))
            else:
                self.fast_since = None

    def on_diag(self, m):
        for s in m.status:
            self.diag_names.add(s.name)
            if self.diag_re.search(s.name):
                lv = s.level[0] if isinstance(s.level, (bytes, bytearray)) else int(s.level)
                # inference_status is written for every message (the first OK after an ERROR must be exact); the rest only when level or message change
                if "inference_status" in s.name or self.last_diag.get(s.name) != (lv, s.message):
                    self.emit(k="diag", name=s.name, level=lv, msg=s.message)
                self.last_diag[s.name] = (lv, s.message)

    def on_state(self, topic, m):
        d = flat(message_to_ordereddict(m))
        d.pop("stamp.sec", None)
        d.pop("stamp.nanosec", None)
        if self.last_state.get(topic) != d:
            self.last_state[topic] = d
            self.emit(k="state", topic=topic, d=d)
        if topic == "/api/operation_mode/state" and d.get("mode") == AUTONOMOUS and self.auto_since is None:
            self.auto_since = time.time()

    def fire(self, why):
        self.triggered = True
        if self.a.trigger_file:
            with open(self.a.trigger_file, "w") as f:
                f.write("%.6f %s\n" % (time.time(), why))
        self.emit(k="trigger", why=why)

    def check_fallback(self):
        if self.a.trigger_file and not self.triggered and self.auto_since and time.time() - self.auto_since >= self.a.fallback_s:
            self.fire("fallback: %.0f s since autonomous mode began, the ego never reached %.1f m/s" % (self.a.fallback_s, self.a.trigger_speed))

    # ---- discovery -------------------------------------------------------------------------------------------------------------
    def qos_for(self, topic):
        durability = DurabilityPolicy.VOLATILE
        try:
            for info in self.get_publishers_info_by_topic(topic):
                if info.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL:
                    durability = DurabilityPolicy.TRANSIENT_LOCAL
        except Exception:  # noqa: BLE001
            pass
        return QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=durability, history=HistoryPolicy.KEEP_LAST, depth=10)

    def discover(self):
        for name, types in self.get_topic_names_and_types():
            if name in self.subs:
                continue
            ty = types[0]
            cb = None
            if name == "/localization/kinematic_state":
                cb = self.on_ego
            elif name == "/control/command/control_cmd":
                cb = self.on_ctrl
            elif name == "/diagnostics":
                cb = self.on_diag
            elif name in STATE_TOPICS:
                cb = lambda m, n=name: self.on_state(n, m)  # noqa: E731
            elif name.startswith("/planning/") and ty.endswith("/msg/Trajectory"):
                cb = lambda m, n=name: self.on_traj(n, m)  # noqa: E731
            elif name.startswith("/planning/") and ty.endswith("/msg/CandidateTrajectories"):
                cb = lambda m, n=name: self.on_cand(n, m)  # noqa: E731
            if cb is None:
                continue
            try:
                self.subs[name] = self.create_subscription(get_message(ty), name, cb, self.qos_for(name))
                self.emit(k="sub", topic=name, type=ty)
            except Exception as e:  # noqa: BLE001  unknown message type in this image
                self.subs[name] = None
                self.emit(k="sub_error", topic=name, type=ty, err=str(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="JSON-lines output file")
    ap.add_argument("--seconds", type=float, default=3600.0, help="stop after this long (default: until SIGTERM)")
    ap.add_argument("--diag-regex", default=r"inference_status|planning_validator|trajectory|diffusion_planner|control_validator|topic_state_monitor|mrm|emergency",
                    help="regex of /diagnostics status names to record")
    ap.add_argument("--trigger-file", help="create this file when the trigger condition holds (the host drill waits for it)")
    ap.add_argument("--trigger-speed", type=float, default=3.0, help="ego speed in m/s that arms the trigger (default 3.0)")
    ap.add_argument("--trigger-hold", type=float, default=1.0, help="seconds the speed must hold (default 1.0)")
    ap.add_argument("--fallback-s", type=float, default=25.0, help="fire anyway this long after autonomous mode began (default 25)")
    a = ap.parse_args()

    rclpy.init()
    r = Recorder(a)
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append(1))
    end, next_disc = time.time() + a.seconds, 0.0
    r.emit(k="start")
    while not stop and time.time() < end and rclpy.ok():
        if time.time() >= next_disc:
            r.discover()
            next_disc = time.time() + 1.0
        r.check_fallback()
        rclpy.spin_once(r, timeout_sec=0.05)
    r.emit(k="end", diag_names=sorted(r.diag_names))
    r.f.close()
    r.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
