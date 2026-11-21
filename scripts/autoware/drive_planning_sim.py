#!/usr/bin/env python3
"""drive_planning_sim.py - headless "initialise, route, engage, drive" helper for the Autoware planning simulator.

Runs INSIDE the Autoware container (rclpy + autoware_adapi_v1_msgs are in the image); normally started by
scripts/autoware/run_planning_sim.sh, which mounts this directory at /ttaw_scripts:
    python3 /ttaw_scripts/drive_planning_sim.py --route short --report /ws/ttaw_sim/run/drive.json

It replaces the RViz clicks of the official planning-simulator tutorial with the AD API:
  1. /api/localization/initialize          initial pose on the sample map (waits for state INITIALIZED)
  2. /api/routing/set_route_points         goal pose (waits for route state SET)
  3. /api/operation_mode/change_to_autonomous   (retried until Autoware reports autonomous mode available)
  4. watches /localization/kinematic_state until the ego has travelled --min-distance metres, or the route state
     becomes ARRIVED, or --drive-timeout expires.
While driving it records, per monitored topic, message count / mean rate / period percentiles, and for the *_time_ms
Float64 timing topics selected with --timing REGEX the min/median/mean/max. Optionally (--dummy-vehicle D) it places a
stationary dummy car D metres ahead of the ego on its heading (dummy perception publisher) and reports the final gap.

Route presets (sample-map-planning, map frame, MGRS 54SVE local metres; yaw in radians; computed from lanelet2_map.osm):
  short   lanelet 103   (~91 m, straight, the route the A2 stage validated)       default
  medium  lanelets 8 -> 137 -> 91 -> 103 (~237 m, one left bend)
  long    lanelets 133 -> 27 -> 115 -> 21 -> 9232 -> 8 -> 137 -> 91 -> 103 (~430 m)
  or --start "x y z yaw" --goal "x y z yaw" for any other map.

Exit code 0 = the route state became ARRIVED (criterion ARRIVED; with --dummy-vehicle: stopped before the dummy, criterion
DUMMY_STOP), 1 = driving criterion not met, 2 = setup failed (no service, initialisation / route / engage refused). Having
travelled >= --min-distance WITHOUT arriving is criterion DISTANCE_ONLY and exits 1 unless --accept-distance-only (or
--until distance, which asks for exactly that) is given. The last line printed ("[drive] RESULT criterion=...") and the JSON report
(--report: success, reason, criterion, the numbers) always say which criterion was met.
"""
import argparse
import json
import math
import re
import statistics
import sys
import time
import uuid

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message

from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, OperationModeState, RouteState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, InitializeLocalization, SetRoutePoints
from geometry_msgs.msg import Pose, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry

PRESETS = {
    "short": ("3639.794 73596.619 19.58 -1.44394", "3651.339 73505.982 18.97 -1.44418"),
    "medium": ("3730.700 73674.600 19.56 -2.66066", "3651.339 73505.982 18.97 -1.44418"),
    "long": ("3900.000 73763.400 19.48 -2.65990", "3651.339 73505.982 18.97 -1.44418"),
}
BEST_EFFORT = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)

DEFAULT_RATE_TOPICS = [
    "/planning/trajectory",
    "/planning/scenario_planning/lane_driving/trajectory",
    "/planning/scenario_planning/velocity_smoother/trajectory",
    "/control/command/control_cmd",
    "/localization/kinematic_state",
    "/planning/generator/diffusion_planner/candidate_trajectories",
]


def parse_pose(s):
    x, y, z, yaw = (float(v) for v in s.replace(",", " ").split())
    return x, y, z, yaw


def make_pose(x, y, z, yaw):
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.z, p.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
    return p


def pctl(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


class Driver(Node):
    def __init__(self, a):
        super().__init__("ttaw_drive_planning_sim")
        self.a = a
        if a.use_sim_time:
            self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.odom = None
        self.loc_state = None
        self.route_state = None
        self.op_state = None
        self.odom_log = []          # (t_wall, x, y, v) at <= 5 Hz
        self.arrivals = {}          # topic -> [t_wall]
        self.arrivals_ros = {}      # topic -> [ros time s]
        self.timing = {}            # topic -> [value]
        self.subs = []
        self.measuring = False
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_odom, BEST_EFFORT)
        self.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                 lambda m: setattr(self, "loc_state", m.state), LATCHED)
        self.create_subscription(RouteState, "/api/routing/state", lambda m: setattr(self, "route_state", m.state), LATCHED)
        self.create_subscription(OperationModeState, "/api/operation_mode/state", lambda m: setattr(self, "op_state", m), LATCHED)
        self.cli_init = self.create_client(InitializeLocalization, "/api/localization/initialize")
        self.cli_route = self.create_client(SetRoutePoints, "/api/routing/set_route_points")
        self.cli_auto = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_autonomous")
        self.cli_clear = self.create_client(ClearRoute, "/api/routing/clear_route")

    # ---- plumbing ----------------------------------------------------------------------------------------------
    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=min(0.05, max(0.0, end - time.monotonic())))

    def wait_for(self, cond, timeout, what):
        end = time.monotonic() + timeout
        while time.monotonic() < end and rclpy.ok():
            if cond():
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().error(f"timeout ({timeout:.0f} s) waiting for {what}")
        return False

    def call(self, client, req, timeout=30.0):
        if not client.wait_for_service(timeout_sec=timeout):
            return None
        fut = client.call_async(req)
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        return fut.result() if fut.done() else None

    def on_odom(self, m):
        self.odom = m
        t = time.monotonic()
        v = m.twist.twist.linear.x
        if not self.odom_log or t - self.odom_log[-1][0] >= 0.2:
            self.odom_log.append((t, m.pose.pose.position.x, m.pose.pose.position.y, v))
        if self.measuring:
            self.on_msg("/localization/kinematic_state", m)

    def on_msg(self, topic, _m):
        if not self.measuring:
            return
        self.arrivals.setdefault(topic, []).append(time.monotonic())
        self.arrivals_ros.setdefault(topic, []).append(self.get_clock().now().nanoseconds * 1e-9)

    def on_timing(self, topic, m):
        if self.measuring:
            self.timing.setdefault(topic, []).append(float(m.data))

    # ---- discovery of monitor subscriptions ----------------------------------------------------------------------
    def refresh_monitors(self, rate_topics, timing_regexes):
        have = {s[0] for s in self.subs}
        for name, types in self.get_topic_names_and_types():
            if name in have or name == "/localization/kinematic_state":
                continue
            ty = types[0]
            if name in rate_topics:
                self.subs.append((name, self.create_subscription(get_message(ty), name, lambda m, n=name: self.on_msg(n, m), BEST_EFFORT)))
            elif any(re.search(r, name) for r in timing_regexes) and (ty.endswith("/Float64") or ty.endswith("/Float64Stamped")):
                self.subs.append((name, self.create_subscription(get_message(ty), name, lambda m, n=name: self.on_timing(n, m), BEST_EFFORT)))

    # ---- stats -----------------------------------------------------------------------------------------------------
    def rate_stats(self):
        out = {}
        for topic, ts in self.arrivals.items():
            if len(ts) < 2:
                out[topic] = {"n": len(ts)}
                continue
            dt = [b - a for a, b in zip(ts, ts[1:])]
            span = ts[-1] - ts[0]
            ros = self.arrivals_ros[topic]
            out[topic] = {
                "n": len(ts), "wall_hz": round((len(ts) - 1) / span, 3) if span > 0 else None,
                "ros_hz": round((len(ts) - 1) / (ros[-1] - ros[0]), 3) if ros[-1] > ros[0] else None,
                "period_ms_p50": round(1e3 * pctl(dt, 0.5), 2), "period_ms_p95": round(1e3 * pctl(dt, 0.95), 2),
                "period_ms_p99": round(1e3 * pctl(dt, 0.99), 2), "n_over_110ms": sum(1 for x in dt if x > 0.110),   # Phase 2: p99 and cycles above 110 ms
                "period_ms_max": round(1e3 * max(dt), 2), "span_s": round(span, 2)}
        return out

    def timing_stats(self):
        out = {}
        for topic, v in self.timing.items():
            v2 = v[2:] if len(v) > 6 else v
            out[topic] = {"n": len(v), "min": round(min(v2), 3), "median": round(statistics.median(v2), 3),
                          "mean": round(statistics.mean(v2), 3), "p95": round(pctl(v2, 0.95), 3), "p99": round(pctl(v2, 0.99), 3), "max": round(max(v2), 3)}
        return out

    # ---- dummy object -----------------------------------------------------------------------------------------------
    def watch_tracked_objects(self):
        """Remember the latest tracked-object positions so a run can report where perception put the dummy car."""
        name = "/perception/object_recognition/tracking/objects"
        for n, types in self.get_topic_names_and_types():
            if n == name:
                self._tracked = []
                self.create_subscription(get_message(types[0]), name, self._on_tracked, BEST_EFFORT)
                return True
        return False

    def _on_tracked(self, m):
        self._tracked = [(o.kinematics.pose_with_covariance.pose.position.x, o.kinematics.pose_with_covariance.pose.position.y)
                         for o in getattr(m, "objects", [])]

    def dummy_msg_type(self):
        """The dummy-object message moved from tier4_simulation_msgs/DummyObject to autoware_simulation_msgs/SimulatedObject."""
        try:
            from autoware_simulation_msgs.msg import SimulatedObject
            return SimulatedObject, "DELETE_ALL"
        except ImportError:
            from tier4_simulation_msgs.msg import DummyObject
            return DummyObject, "DELETEALL"

    def dummy_pub(self):
        if getattr(self, "_dummy_pub", None) is None:
            cls, _ = self.dummy_msg_type()
            self._dummy_pub = self.create_publisher(cls, "/simulation/dummy_perception_publisher/object_info",
                                                    QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=100))
        return self._dummy_pub

    def delete_dummies(self):
        """Remove dummy objects left over from an earlier run on the same stack."""
        cls, delete_all = self.dummy_msg_type()
        m = cls()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.action = getattr(cls, delete_all)
        pub = self.dummy_pub()
        self.spin_for(1.0)      # let the publisher match the dummy_perception_publisher subscription
        pub.publish(m)
        self.spin_for(0.3)

    def spawn_dummy(self, distance):
        from autoware_perception_msgs.msg import ObjectClassification, Shape
        cls, _ = self.dummy_msg_type()
        pub = self.dummy_pub()
        o = self.odom.pose.pose
        yaw = 2.0 * math.atan2(o.orientation.z, o.orientation.w)
        x, y = o.position.x + distance * math.cos(yaw), o.position.y + distance * math.sin(yaw)
        m = cls()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.id.uuid = list(uuid.uuid4().bytes)
        m.action = cls.ADD
        m.initial_state.pose_covariance.pose = make_pose(x, y, o.position.z, yaw)
        m.classification.label = ObjectClassification.CAR
        m.classification.probability = 1.0
        m.shape.type = Shape.BOUNDING_BOX
        m.shape.dimensions.x, m.shape.dimensions.y, m.shape.dimensions.z = 4.0, 1.8, 2.0
        m.max_velocity, m.min_velocity = 33.3, -33.3
        for _ in range(2):
            pub.publish(m)
            self.spin_for(0.3)
        return (x, y), m.id


def track_metrics(log, p0, goal_xy):
    """Ride-quality numbers from the 5 Hz odometry log: cross-track error against the straight start->goal line (a proxy that is
    only meaningful for the 'short' route, which is straight), longitudinal acceleration and jerk from finite differences."""
    out = {}
    if len(log) < 5:
        return out
    gx, gy = goal_xy[0] - p0[0], goal_xy[1] - p0[1]
    n = math.hypot(gx, gy) or 1.0
    xt = [abs((x - p0[0]) * gy - (y - p0[1]) * gx) / n for _, x, y, _ in log]
    out["cross_track_to_start_goal_line_max_m"] = round(max(xt), 3)
    out["cross_track_to_start_goal_line_mean_m"] = round(statistics.mean(xt), 3)
    acc = [(log[i + 1][3] - log[i][3]) / (log[i + 1][0] - log[i][0]) for i in range(len(log) - 1) if log[i + 1][0] > log[i][0]]
    if acc:
        out["accel_min_mps2"] = round(min(acc), 2)
        out["accel_max_mps2"] = round(max(acc), 2)
        jerk = [(acc[i + 1] - acc[i]) / 0.2 for i in range(len(acc) - 1)]
        if jerk:
            out["jerk_abs_p95_mps3"] = round(pctl([abs(j) for j in jerk], 0.95), 2)
    moving = [v for _, _, _, v in log if v > 0.5]
    if moving:
        out["v_mean_moving_mps"] = round(statistics.mean(moving), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", choices=sorted(PRESETS), default="short")
    ap.add_argument("--start", help='"x y z yaw" in the map frame (overrides --route)')
    ap.add_argument("--goal", help='"x y z yaw" in the map frame (overrides --route)')
    ap.add_argument("--min-distance", type=float, default=50.0,
                    help="distance criterion: ego travelled at least this far (m), default 50. Alone it is DISTANCE_ONLY, which is not a success unless --accept-distance-only")
    ap.add_argument("--accept-distance-only", action="store_true",
                    help="exit 0 also when the ego travelled >= --min-distance but the route did not reach ARRIVED (criterion DISTANCE_ONLY)")
    ap.add_argument("--drive-timeout", type=float, default=240.0, help="seconds to drive before giving up (default 240)")
    ap.add_argument("--setup-timeout", type=float, default=60.0, help="seconds allowed for each setup step (default 60)")
    ap.add_argument("--until", choices=["arrival", "distance"], default="arrival",
                    help="stop driving at route arrival (default) or as soon as --min-distance is reached (implies --accept-distance-only)")
    ap.add_argument("--no-engage", action="store_true", help="initialise and set the route only")
    ap.add_argument("--stop-at-arrival", type=float, default=3.0, help="keep sampling this long after ARRIVED (s)")
    ap.add_argument("--rate-topic", action="append", default=[], help="extra topic to measure (repeatable)")
    ap.add_argument("--timing", action="append", default=[], help="regex of Float64/Float64Stamped timing topics to summarise (repeatable)")
    ap.add_argument("--dummy-vehicle", type=float, default=0.0, help="place a stationary dummy car this many metres ahead of the ego at engage time")
    ap.add_argument("--ego-front-extent", type=float, default=3.79,
                    help="base_link (rear axle) to front bumper in m, sample_vehicle: wheel_base 2.79 + front_overhang 1.0 (used for the dummy-vehicle gap)")
    ap.add_argument("--dummy-length", type=float, default=4.0, help="length of the dummy car in m (default 4.0)")
    ap.add_argument("--use-sim-time", action="store_true")
    ap.add_argument("--report", help="write the JSON report here (a .csv of the odometry track is written beside it)")
    a = ap.parse_args()

    start_s, goal_s = PRESETS[a.route]
    start = parse_pose(a.start or start_s)
    goal = parse_pose(a.goal or goal_s)
    rate_topics = set(DEFAULT_RATE_TOPICS + a.rate_topic)

    rclpy.init()
    d = Driver(a)
    rep = {"route": a.route if not (a.start or a.goal) else "custom", "start": start, "goal": goal, "steps": {}, "success": False,
           "reason": None, "criterion": "NONE", "t_wall_start": time.time()}
    t0 = time.monotonic()

    def finish(code, reason):
        rep["reason"] = reason
        rep["success"] = code == 0
        rep["rate_stats"] = d.rate_stats()
        rep["timing_stats"] = d.timing_stats()
        rep["wall_s"] = round(time.monotonic() - t0, 1)
        print(json.dumps(rep, indent=1))
        print(f"[drive] RESULT criterion={rep['criterion']} success={code == 0} exit={code} reason={reason!r}", flush=True)
        if a.report:
            with open(a.report, "w") as f:
                json.dump(rep, f, indent=1)
            with open(re.sub(r"\.json$", "", a.report) + "_odom.csv", "w") as f:
                f.write("t_s,x,y,v_mps\n")
                for t, x, y, v in d.odom_log:
                    f.write(f"{t - t0:.2f},{x:.3f},{y:.3f},{v:.3f}\n")
        d.destroy_node()
        rclpy.shutdown()
        sys.exit(code)

    def step(name, t_start):
        rep["steps"][name] = round(time.monotonic() - t_start, 2)

    # 0. wait for the stack
    ts = time.monotonic()
    if not d.wait_for(lambda: d.cli_init.service_is_ready() or d.cli_init.wait_for_service(timeout_sec=0.2), a.setup_timeout * 2, "/api/localization/initialize"):
        finish(2, "AD API services never appeared (is the planning simulator running?)")
    d.wait_for(lambda: d.loc_state is not None, 15, "localization initialization state")
    step("wait_for_api", ts)

    # 1. initial pose
    ts = time.monotonic()
    ok = False
    for attempt in range(1, 6):
        req = InitializeLocalization.Request()
        pc = PoseWithCovarianceStamped()
        pc.header.frame_id = "map"
        pc.header.stamp = d.get_clock().now().to_msg()
        pc.pose.pose = make_pose(*start)
        pc.pose.covariance[0] = pc.pose.covariance[7] = 0.25
        pc.pose.covariance[14] = pc.pose.covariance[21] = pc.pose.covariance[28] = 0.01
        pc.pose.covariance[35] = 0.0685
        req.pose = [pc]
        res = d.call(d.cli_init, req, 30)
        if res is not None and res.status.success:
            ok = True
            break
        rep["steps"].setdefault("initialize_errors", []).append(None if res is None else f"{res.status.code}: {res.status.message}")
        d.spin_for(3.0)
    if not ok:
        finish(2, "InitializeLocalization refused: %s" % rep["steps"].get("initialize_errors"))
    if not d.wait_for(lambda: d.loc_state == LocalizationInitializationState.INITIALIZED, a.setup_timeout, "localization INITIALIZED"):
        finish(2, f"localization state stuck at {d.loc_state}")
    d.wait_for(lambda: d.odom is not None, 20, "/localization/kinematic_state")
    # the simulator applies the pose asynchronously: route from where the ego really is, not from a stale odometry
    if not d.wait_for(lambda: d.odom is not None and math.dist((d.odom.pose.pose.position.x, d.odom.pose.pose.position.y), start[:2]) < 2.0,
                      a.setup_timeout, "ego odometry at the requested start pose"):
        finish(2, "the simulator never moved the ego to the requested start pose")
    d.wait_for(lambda: d.route_state is not None, 15, "route state")
    step("initialize", ts)
    if d.odom is not None:
        rep["pose_after_init"] = [round(d.odom.pose.pose.position.x, 3), round(d.odom.pose.pose.position.y, 3)]

    d.delete_dummies()

    # 2. route. A route left over from an earlier run on the same stack (state SET / ARRIVED) is cleared first so the
    # helper can be re-run; "route is already set" is retried after a clear as well.
    ts = time.monotonic()
    ok = False

    def clear_route():
        res = d.call(d.cli_clear, ClearRoute.Request(), 15)
        rep["steps"].setdefault("clear_route", []).append(None if res is None else bool(res.status.success))
        d.wait_for(lambda: d.route_state == RouteState.UNSET, 10, "route state UNSET after clear_route")

    if d.route_state not in (None, RouteState.UNSET):
        clear_route()
    for attempt in range(1, 8):
        req = SetRoutePoints.Request()
        req.header.frame_id = "map"
        req.header.stamp = d.get_clock().now().to_msg()
        req.option.allow_goal_modification = False
        req.goal = make_pose(*goal)
        res = d.call(d.cli_route, req, 30)
        if res is not None and res.status.success:
            ok = True
            break
        rep["steps"].setdefault("route_errors", []).append(None if res is None else f"{res.status.code}: {res.status.message}")
        if res is not None and res.status.code == SetRoutePoints.Response.ERROR_INVALID_STATE:
            clear_route()
        d.spin_for(2.0)
    if not ok:
        finish(2, "SetRoutePoints refused: %s" % rep["steps"].get("route_errors"))
    if not d.wait_for(lambda: d.route_state in (RouteState.SET, RouteState.ARRIVED), a.setup_timeout, "route state SET"):
        finish(2, f"route state stuck at {d.route_state}")
    step("set_route", ts)

    # 3. engage
    if a.no_engage:
        rep["criterion"] = "SETUP_ONLY"
        finish(0, "route set, --no-engage")
    ts = time.monotonic()
    ok = False
    end = time.monotonic() + a.setup_timeout
    while time.monotonic() < end:
        d.spin_for(0.5)
        if d.op_state is not None and not d.op_state.is_autonomous_mode_available:
            continue
        res = d.call(d.cli_auto, ChangeOperationMode.Request(), 15)
        if res is not None and res.status.success:
            ok = True
            break
        rep["steps"].setdefault("engage_errors", []).append(None if res is None else f"{res.status.code}: {res.status.message}")
        d.spin_for(1.5)
    if not ok:
        finish(2, "change_to_autonomous never accepted: %s" % rep["steps"].get("engage_errors", [])[-3:])
    d.wait_for(lambda: d.op_state is not None and d.op_state.mode == OperationModeState.AUTONOMOUS and not d.op_state.is_in_transition,
               a.setup_timeout, "operation mode AUTONOMOUS")
    step("engage", ts)
    rep["op_mode_after_engage"] = None if d.op_state is None else {"mode": d.op_state.mode, "control_enabled": d.op_state.is_autoware_control_enabled}

    # 4. drive and measure
    d.refresh_monitors(rate_topics, a.timing)
    d.measuring = True
    p0 = (d.odom.pose.pose.position.x, d.odom.pose.pose.position.y)
    rep["ego_at_engage"] = [round(p0[0], 3), round(p0[1], 3)]
    dummy_xy = None
    if a.dummy_vehicle > 0:
        d.watch_tracked_objects()
        dummy_xy, _ = d.spawn_dummy(a.dummy_vehicle)
        rep["dummy_vehicle_xy"] = [round(dummy_xy[0], 3), round(dummy_xy[1], 3)]
    t_drive = time.monotonic()
    last_refresh = t_drive
    travelled, last_xy, t_arrived, vmax, t_first_move = 0.0, p0, None, 0.0, None
    min_gap, last_print, t_still = (1e9, 0.0, None)
    reason = None
    while time.monotonic() - t_drive < a.drive_timeout:
        d.spin_for(0.1)
        now = time.monotonic()
        if now - last_refresh > 5.0:
            d.refresh_monitors(rate_topics, a.timing)
            last_refresh = now
        o = d.odom.pose.pose
        xy = (o.position.x, o.position.y)
        travelled += math.dist(xy, last_xy)
        last_xy = xy
        v = d.odom.twist.twist.linear.x
        vmax = max(vmax, v)
        if t_first_move is None and v > 0.2:
            t_first_move = now - t_drive
        if dummy_xy:
            min_gap = min(min_gap, math.dist(xy, dummy_xy))
        if now - last_print > 10.0:
            last_print = now
            print(f"[drive] t={now - t_drive:5.1f}s travelled={travelled:6.1f} m v={v:4.1f} m/s route_state={d.route_state} to_goal={math.dist(xy, goal[:2]):6.1f} m", flush=True)
        if d.route_state == RouteState.ARRIVED and t_arrived is None:
            t_arrived = now
            print(f"[drive] route ARRIVED after {now - t_drive:.1f} s, {travelled:.1f} m", flush=True)
        if t_arrived is not None and now - t_arrived >= a.stop_at_arrival:
            reason = "arrived"
            break
        if v < 0.05 and t_first_move is not None:
            t_still = t_still or now
        else:
            t_still = None
        if dummy_xy and t_still is not None and now - t_still >= 8.0 and d.route_state != RouteState.ARRIVED:
            reason = "stopped for 8 s before the dummy vehicle"
            break
        if a.until == "distance" and travelled >= a.min_distance:
            reason = "travelled >= min-distance (--until distance)"
            break
    d.measuring = False
    o = d.odom.pose.pose
    rep["travelled_m"] = round(travelled, 2)
    rep["displacement_m"] = round(math.dist(p0, (o.position.x, o.position.y)), 2)
    rep["v_max_mps"] = round(vmax, 2)
    rep["v_final_mps"] = round(d.odom.twist.twist.linear.x, 3)
    rep["time_to_first_motion_s"] = None if t_first_move is None else round(t_first_move, 2)
    rep["drive_s"] = round(time.monotonic() - t_drive, 1)
    tm = track_metrics([r for r in d.odom_log if r[0] >= t_drive], p0, goal[:2])
    if a.route != "short" or a.start or a.goal:      # the start->goal line is only a lane centre line on the straight 'short' route
        tm = {k: v for k, v in tm.items() if not k.startswith("cross_track")}
    rep.update(tm)
    rep["route_state_final"] = d.route_state
    rep["distance_to_goal_m"] = round(math.dist((o.position.x, o.position.y), goal[:2]), 2)
    if dummy_xy:
        final_c = math.dist((o.position.x, o.position.y), dummy_xy)
        min_c = min_gap
        # bumper-to-bumper gap, assuming the ego is aligned with the dummy (true for the straight 'short' route): negative = the ego's
        # footprint overlaps the dummy's (the simulator has no collision model, the ego simply drives through)
        rep["min_gap_to_dummy_center_m"] = round(min_c, 2)
        rep["final_gap_to_dummy_center_m"] = round(final_c, 2)
        rep["final_bumper_gap_m"] = round(final_c - a.dummy_length / 2 - a.ego_front_extent, 2)
        rep["min_bumper_gap_m"] = round(min_c - a.dummy_length / 2 - a.ego_front_extent, 2)
        tr = getattr(d, "_tracked", None)
        if tr:
            near = min(tr, key=lambda p: math.dist(p, dummy_xy))
            rep["tracked_object_nearest_to_dummy_offset_m"] = round(math.dist(near, dummy_xy), 2)
            rep["tracked_objects_in_last_msg"] = len(tr)
    arrived = d.route_state == RouteState.ARRIVED
    accept_distance = a.accept_distance_only or a.until == "distance"
    if dummy_xy:
        ok = reason is not None and rep["min_bumper_gap_m"] > 0.0      # stopped (or went around it) without footprint overlap
        rep["criterion"] = ("ARRIVED" if arrived else "DUMMY_STOP") if ok else "NONE"
    else:
        # ARRIVED = the route state reached ARRIVED. DISTANCE_ONLY = travelled >= --min-distance but no arrival: only a success on request.
        rep["criterion"] = "ARRIVED" if arrived else ("DISTANCE_ONLY" if travelled >= a.min_distance else "NONE")
        ok = rep["criterion"] == "ARRIVED" or (rep["criterion"] == "DISTANCE_ONLY" and accept_distance)
    if reason is None:
        if arrived:
            reason = "arrived"
        elif rep["criterion"] == "DISTANCE_ONLY":
            reason = "DISTANCE_ONLY: travelled %.1f m (>= %.1f) but no arrival within %.0f s%s" % (
                travelled, a.min_distance, a.drive_timeout, "" if ok else " (not accepted; pass --accept-distance-only)")
        else:
            reason = "travelled %.1f m (< %.1f required) before the %.0f s timeout" % (travelled, a.min_distance, a.drive_timeout)
    finish(0 if ok else 1, reason)


if __name__ == "__main__":
    main()
