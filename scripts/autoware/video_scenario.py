#!/usr/bin/env python3
"""video_scenario.py - one recorded take for a demo video: route start -> checkpoint(s) -> goal, scripted bus / pedestrian / car interventions,
live captions, and a verdict computed from what was measured (never edited).

Runs INSIDE the Autoware container of a running planning simulator (scripts mounted at /ttaw_scripts); record_rviz_video.sh starts it
(detached) while a second, offscreen RViz is being recorded. The pure logic (map, placement, monitor, captions, verdict) is video_lib.py,
tested on the host by test_video_scenario.py. --check, --pick-route, --make-rviz-config and --traffic-from-log need no ROS and also run on
the host.

  python3 -B /ttaw_scripts/video_scenario.py --scenario showcase_1 --out /ttaw_logs/video_work/x/report      # a take
  python3 -B scripts/autoware/video_scenario.py --scenario showcase_1 --check                                  # host: validate + timeline
  python3 -B scripts/autoware/video_scenario.py --pick-route --seed 3 --min-len 300 --max-len 450               # an arbitrary route, as JSON
  python3 -B scripts/autoware/video_scenario.py --traffic-from-log logs/aw_sim/rviz_assist.log                   # counts to restore
  ... --start "x y z yaw" --checkpoint "x y z yaw" --goal "x y z yaw" [--interventions FILE.json]               # route without a file
  ... --emergency-cleanup --restore-traffic N --restore-buses N --restore-pedestrians N                          # DELETE_ALL + counts

Sequence of a take: STOP if AUTONOMOUS -> /api/localization/initialize at the start -> clean scene: DELETE_ALL and the roaming cars, buses and
pedestrians of rviz_assist.py set to --traffic / --buses / --pedestrians (default 0; the bus and pedestrian topics are only subscribed by the
scene-seeding rviz_assist.py, publishing to nobody is harmless; --traffic keep touches nothing) -> clear_route -> set_route_points (goal +
checkpoints as waypoints) -> the planned lanelets (/api/routing/route) give the route centre line -> objects that appear "at_start" are put
in (standing) -> pre-roll caption -> engage -> crossing objects appear when the ego passes their trigger, placed relative to the ego's
ACTUAL position and speed then; vehicles that appeared earlier start moving at their trigger -> end at ARRIVED (+ post-roll), a standstill of
stuck_s seconds, timeout_s, or no motion after AUTO -> verdict caption -> own objects deleted, STOP, the three counts restored
(--restore-traffic / --restore-buses / --restore-pedestrians) -> report.

Ground truth (what the verdict uses): the ego footprint (3.79 m ahead / 1.1 m behind base_link, half width 0.95 m) against every object of
/perception/object_recognition/objects (what the planner sees; same method as obstacle_scenario.py) AND against the commanded pose of each
intervention object (where the simulator puts it); gap < 0 = overlap. Interventions are matched to perception objects by position.
Verdict: PASS only if the take arrived (route ARRIVED, the ego within 2 m of the scenario goal, every checkpoint passed) and no footprint
overlap happened with ANY object; FAIL with the reasons otherwise; SETUP_FAILED / ERROR. verdict_text qualifies a PASS that is not a clean
showcase ("PASS (1 of 5 not encountered)", "PASS (2 pedestrians gave way)"); showcase_ok is true only for a plain PASS.
Per intervention also: min gaps, yielded (ego below 0.5 m/s, object ahead within 15 m and within 3.5 m of its line or heading into it),
followed, left its lane away from it, ped_reacted (a pedestrian walked by rviz_assist stopped or turned near the ego), encountered at all.

Honest limits: the simulator has no collision model (an overlap is reported here, nothing stops); vehicles of a take do not react to the ego;
pedestrians walked by rviz_assist.py stop or step around a standing or slow ego (recorded as ped_reacted, never credited to the ego); the
Diffusion Planner yields and follows but does not swerve, and drives into a stationary object in its lane (kind blocked_in_lane, category
hard, refused without --allow-hard).

Outputs: <out>.json (report, written on every exit path) and <out>.events.jsonl (one line per event: t_wall, t_ros, t_take).
Exit codes: 0 take PASS (also with notes: see showcase_ok), 1 take FAIL (arrived with overlap, or did not arrive, or aborted while driving),
2 setup failed / invalid scenario / internal error (verdict SETUP_FAILED or ERROR).
"""
import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
import uuid

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import video_lib as vl  # noqa: E402

CONTAINER_MAP = "/root/autoware_data/maps/sample-map-planning/lanelet2_map.osm"


def default_map():
    if os.path.exists(CONTAINER_MAP):
        return CONTAINER_MAP
    return os.path.join(os.environ.get("AUTOWARE_DATA", os.path.expanduser("~/autoware_data")), "maps/sample-map-planning/lanelet2_map.osm")


def resolve_scenario(arg):
    if os.path.isfile(arg):
        return arg
    cand = os.path.join(HERE, "video_scenarios", arg if arg.endswith(".json") else arg + ".json")
    if os.path.isfile(cand):
        return cand
    raise SystemExit(f"video_scenario: no scenario file {arg!r} (nor {cand})")


def load_scenario(a):
    """(scenario dict, source text or None, source path or None)"""
    if a.scenario:
        path = resolve_scenario(a.scenario)
        text = open(path).read()
        sc = json.loads(text)
        sc.setdefault("name", os.path.splitext(os.path.basename(path))[0])
        return sc, text, path
    if not (a.start and a.goal):
        raise SystemExit("video_scenario: give --scenario, or --start and --goal")
    sc = {"name": a.name or "cli", "start": a.start, "checkpoints": a.checkpoint or [], "goal": a.goal, "interventions": []}
    if a.interventions:
        sc["interventions"] = json.load(open(a.interventions))
    return sc, None, None


# ---- commands without ROS --------------------------------------------------------------------------------------------------------------
def cmd_pick_route(a):
    lm = vl.LaneMap.from_osm(a.map, a.grid)
    r = vl.pick_route(lm, a.seed, a.min_len, a.max_len, require_turn_deg=a.require_turn)
    check = {"lanelet2": "not available here (host, or import failed)"}
    try:                                                          # cross-check with the real lanelet2 routing graph when it exists
        import lanelet2
        from autoware_lanelet2_extension_python.projection import MGRSProjector
        m = lanelet2.io.load(a.map, MGRSProjector(lanelet2.io.Origin(0.0, 0.0)))
        rules = lanelet2.traffic_rules.create(lanelet2.traffic_rules.Locations.Germany, lanelet2.traffic_rules.Participants.Vehicle)
        g = lanelet2.routing.RoutingGraph(m, rules)
        ll = lambda i: m.laneletLayer[i]  # noqa: E731
        rt = g.getRouteVia(ll(r["start_lanelet"]), [ll(r["checkpoint_lanelet"])], ll(r["goal_lanelet"]))
        ids = [x.id for x in rt.shortestPath()] if rt is not None else None
        check = {"lanelet2_shortest_path": ids, "same_as_picked": ids == r["lanelets"]}
    except Exception as e:  # noqa: BLE001 - only a cross-check
        check["error"] = f"{type(e).__name__}: {e}"
    out = {"name": a.name or f"picked_seed{a.seed}", "description": "picked by video_scenario.py --pick-route; add interventions, then FREEZE it",
           "status": "UNVERIFIED: not driven yet", "map": os.path.basename(os.path.dirname(a.map)),
           "start": r["start"], "checkpoints": r["checkpoints"], "goal": r["goal"], "traffic": 0,
           "route_hint": {"lanelets": r["lanelets"], "length_m": r["length_m"], "checkpoint_s_m": r["checkpoint_s_m"],
                          "max_turn_deg_per_25m": r["max_turn_deg_per_25m"], "routing_check": check},
           "how_chosen": r["rule"], "interventions": []}
    print(json.dumps(out, indent=1))
    return 0


def cmd_check(a):
    sc, text, path = load_scenario(a)
    sc, errs = vl.validate_scenario(sc, allow_hard=a.allow_hard)
    if errs:
        print("video_scenario: INVALID scenario:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 2
    lm = vl.LaneMap.from_osm(a.map, a.grid)
    try:
        ids, path_ = vl.scenario_route(lm, sc)
    except ValueError as e:
        print(f"video_scenario: route: {e}", file=sys.stderr)
        return 2
    errs = vl.check_against_route(sc, path_.length) + vl.check_appear_distances(sc, path_)
    hint = (sc.get("route_hint") or {}).get("lanelets")
    out = {"scenario": sc.get("name"), "file": path, "route_lanelets": ids, "route_length_m": round(path_.length, 1),
           "route_hint_matches": None if hint is None else hint == ids, "max_turn_deg_per_25m": round(path_.max_turn_deg(), 1),
           "timeline_at_4.2_mps": vl.timeline(sc, path_), "errors": errs,
           "categories": sorted({iv["category"] for iv in sc["interventions"]})}
    print(json.dumps(out, indent=1))
    if hint is not None and hint != ids:
        print("video_scenario: WARNING the route along successors differs from route_hint.lanelets", file=sys.stderr)
    return 2 if errs else 0


def cmd_rviz_config(a):
    src, dst = a.make_rviz_config
    w, h = (int(v) for v in a.size.lower().split("x"))
    text, kept = vl.video_rviz_config(open(src).read(), w, h, fps=a.fps, view=a.view, span_m=a.span)
    with open(dst, "w") as f:
        f.write(text)
    print(f"video_scenario: wrote {dst} ({w}x{h}, {a.fps} fps, view {a.view}); displays kept: " + ", ".join(kept))
    return 0


COUNT_TOPICS = {"car": "/ttaw/traffic/count", "bus": "/ttaw/buses/count", "ped": "/ttaw/pedestrians/count"}
IN_VIEW_M = 60.0                                  # an object placed before AUTO gets its caption label when it comes this close to the ego


def cmd_traffic_from_log(a):
    """host side of record_rviz_video.sh: the counts to restore after a take, from rviz_assist.log (no ROS)"""
    try:
        lines = open(a.traffic_from_log, errors="replace").read().splitlines()
    except OSError:
        lines = []
    print(json.dumps(vl.parse_traffic_log(lines)))
    return 0


def ros_imports():
    import rclpy
    try:                                                    # our own SIGINT/SIGTERM handling: the report and the cleanup must run
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()
    return rclpy


def cmd_emergency_cleanup(a):
    """record_rviz_video.sh's last resort when a take left no report: DELETE_ALL on the dummy-object topic (the take's own objects would
    otherwise keep moving on their last speed in the owner's RViz) and the three roaming-object counts restored"""
    rclpy = ros_imports()
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from autoware_simulation_msgs.msg import SimulatedObject
    from std_msgs.msg import Int32
    qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=20)
    node = Node("ttaw_video_emergency_cleanup")
    pub = node.create_publisher(SimulatedObject, "/simulation/dummy_perception_publisher/object_info", qos)
    pubs = {k: node.create_publisher(Int32, t, qos) for k, t in COUNT_TOPICS.items()}

    def spin(sec, cond=None):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if cond is not None and cond():
                return True
            rclpy.spin_once(node, timeout_sec=0.05)
        return cond() if cond is not None else True
    out = {"delete_all": spin(5.0, lambda: pub.get_subscription_count() > 0), "restored": {}}
    m = SimulatedObject()
    m.header.frame_id = "map"
    m.action = SimulatedObject.DELETE_ALL
    for _ in range(3):
        m.header.stamp = node.get_clock().now().to_msg()
        pub.publish(m)
        spin(0.2)
    for k, n in (("car", a.restore_traffic), ("bus", a.restore_buses), ("ped", a.restore_pedestrians)):
        if n is None:
            continue
        spin(3.0 if k == "car" else 1.0, lambda: pubs[k].get_subscription_count() > 0)
        for _ in range(3):
            pubs[k].publish(Int32(data=int(n)))
            spin(0.2)
        out["restored"][k] = {"count": n, "subscribers": pubs[k].get_subscription_count()}
    print(json.dumps(out))
    node.destroy_node()
    rclpy.shutdown()
    return 0


# ---- the take ---------------------------------------------------------------------------------------------------------------------------
def run_take(a):
    sc_raw, text, sc_path = load_scenario(a)
    sc, errs = vl.validate_scenario(sc_raw, allow_hard=a.allow_hard)
    out_prefix = a.out or f"/ttaw_logs/video_take_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    rep = {"tool": "video_scenario.py", "report_version": 2, "argv": sys.argv,
           "scenario": {"name": sc_raw.get("name"), "file": sc_path, "sha256": hashlib.sha256(text.encode()).hexdigest() if text else None},
           "verdict": "SETUP_FAILED", "verdict_text": "SETUP_FAILED", "verdict_reasons": [], "showcase_ok": False, "exit": 2}
    if errs:
        rep["verdict_reasons"] = errs
        write_report(out_prefix, rep)
        print("video_scenario: INVALID scenario:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 2
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    rep["scenario"].update({k: sc.get(k) for k in ("start", "checkpoints", "goal", "traffic", "timeout_s", "stuck_s", "route_hint", "status")})
    rep["scenario"]["interventions"] = sc["interventions"]
    lm = vl.LaneMap.from_osm(a.map, a.grid)

    rclpy = ros_imports()
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, OperationModeState, Route, RouteState
    from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, InitializeLocalization, SetRoutePoints
    from autoware_perception_msgs.msg import ObjectClassification, PredictedObjects, Shape
    from autoware_simulation_msgs.msg import SimulatedObject
    from geometry_msgs.msg import Pose, PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry
    from rcl_interfaces.srv import GetParameters
    from std_msgs.msg import Int32
    from visualization_msgs.msg import Marker, MarkerArray

    BEST_EFFORT = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
    RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=100)
    LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST,
                         depth=1)
    CLS = {"CAR": ObjectClassification.CAR, "BUS": ObjectClassification.BUS, "PEDESTRIAN": ObjectClassification.PEDESTRIAN}
    LABEL_NAMES = {ObjectClassification.CAR: "car", ObjectClassification.BUS: "bus", ObjectClassification.PEDESTRIAN: "pedestrian",
                   ObjectClassification.TRUCK: "truck", ObjectClassification.MOTORCYCLE: "motorcycle", ObjectClassification.BICYCLE: "bicycle"}

    def make_pose(x, y, z, yaw):
        p = Pose()
        p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
        p.orientation.z, p.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        return p

    def yaw_of(q):
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    class Obj:
        """one intervention object. Times here are on the take's internal clock (Take.clock(), seconds since the node started), which
        also runs before AUTO (objects that appear 'at_start')."""

        def __init__(self, iv, plan, now, driver):
            self.iv, self.plan, self.name = iv, plan, iv["name"]
            self.key = uuid.uuid4().bytes
            self.alive, self.t_spawn, self.t_removed, self.t_removed_take, self.removed_reason = True, now, None, None, None
            self.driver = driver
            self.ext = None           # (x, y, yaw, v, t) from a MODIFY of another node (rviz_assist walking a pedestrian)
            self.perc = None          # (x, y, yaw, v, t) of the matched perception object
            self.s_obj = plan["s_ref"]
            self.last_rel = (plan["s_ref"], 0.0)
            self.n, self.n_ov, self.min_gap, self.t_min = 0, 0, None, None              # perception
            self.n_cmd, self.n_ov_cmd, self.min_gap_cmd, self.t_min_cmd = 0, 0, None, None
            self.pose_at_removal = None
            self.announced = False                # its label was shown (spawned while driving, or came within IN_VIEW_M)

        def mark_removed(self, tc, t_take, reason):
            self.pose_at_removal = self.gt(tc) or (self.perc[:4] if self.perc is not None else None)
            self.alive, self.t_removed, self.t_removed_take, self.removed_reason = False, tc, t_take, reason

        def gt(self, t):
            """commanded pose (x, y, yaw, v) now, or None when it is not known: a pedestrian walked by another node (rviz_assist) whose
            pose updates stopped (it may have been turned around or removed there) is not extrapolated as a straight line"""
            if self.ext is not None:
                if t - self.ext[4] > 1.0:
                    return None
                x, y, yaw, v, te = self.ext
                d = v * max(0.0, t - te)
                return x + d * math.cos(yaw), y + d * math.sin(yaw), yaw, v
            x, y, _, yaw, v, _ = vl.plan_state(self.plan, t)
            return x, y, yaw, v

    class Take(Node):
        def __init__(self):
            super().__init__("ttaw_video_scenario")
            self.t_base = time.monotonic()
            self.odom = self.loc_state = self.route_state = self.op_state = self.route_msg = None
            self.t0 = None
            self.objs, self.others = [], {}
            self.abort = None
            self.mon = None
            self.events_f = open(out_prefix + ".events.jsonl", "w")
            self.cap_events = []
            self.create_subscription(Odometry, "/localization/kinematic_state", lambda m: setattr(self, "odom", m), BEST_EFFORT)
            self.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state",
                                     lambda m: setattr(self, "loc_state", m.state), LATCHED)
            self.create_subscription(RouteState, "/api/routing/state", lambda m: setattr(self, "route_state", m.state), LATCHED)
            self.create_subscription(OperationModeState, "/api/operation_mode/state", lambda m: setattr(self, "op_state", m), LATCHED)
            self.create_subscription(Route, "/api/routing/route", lambda m: setattr(self, "route_msg", m), LATCHED)
            self.create_subscription(PredictedObjects, "/perception/object_recognition/objects", self.on_objects, BEST_EFFORT)
            self.create_subscription(SimulatedObject, "/simulation/dummy_perception_publisher/object_info", self.on_object_info, RELIABLE)
            self.pub_obj = self.create_publisher(SimulatedObject, "/simulation/dummy_perception_publisher/object_info", RELIABLE)
            cq = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=20)
            self.pub_count = {k: self.create_publisher(Int32, topic, cq) for k, topic in COUNT_TOPICS.items()}
            self.pub_cap = self.create_publisher(MarkerArray, vl.CAPTION_TOPIC, QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                                                                         history=HistoryPolicy.KEEP_LAST, depth=5))
            self.cli_init = self.create_client(InitializeLocalization, "/api/localization/initialize")
            self.cli_route = self.create_client(SetRoutePoints, "/api/routing/set_route_points")
            self.cli_clear = self.create_client(ClearRoute, "/api/routing/clear_route")
            self.cli_auto = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_autonomous")
            self.cli_stop = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_stop")

        # ---- plumbing (as drive_planning_sim.py) ----
        def spin_for(self, seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=min(0.05, max(0.0, end - time.monotonic())))

        def wait_for(self, cond, timeout):
            end = time.monotonic() + timeout
            while time.monotonic() < end and rclpy.ok() and self.abort is None:
                if cond():
                    return True
                rclpy.spin_once(self, timeout_sec=0.1)
            return bool(cond())

        def call(self, client, req, timeout=30.0):
            if not client.wait_for_service(timeout_sec=timeout):
                return None
            fut = client.call_async(req)
            end = time.monotonic() + timeout
            while not fut.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.1)
            return fut.result() if fut.done() else None

        def clock(self):
            return time.monotonic() - self.t_base

        def take_t(self):
            return None if self.t0 is None else time.monotonic() - self.t0

        def event(self, what, **kw):
            t = self.take_t()
            rec = {"t_wall": round(time.time(), 3), "t_ros": round(self.get_clock().now().nanoseconds * 1e-9, 3),
                   "t_take": None if t is None else round(t, 2), "event": what}
            rec.update({k: v for k, v in kw.items() if k not in ("t", "t_wall", "t_ros", "t_take", "event")})
            self.events_f.write(json.dumps(vl.jsonable(rec)) + "\n")
            self.events_f.flush()
            if t is not None:
                self.cap_events.append(dict(rec, t=t, t_take=t))
            print(f"[video] {what} " + " ".join(f"{k}={v}" for k, v in kw.items() if k != "t"), flush=True)

        def ego(self):
            o = self.odom.pose.pose
            return o.position.x, o.position.y, yaw_of(o.orientation), self.odom.twist.twist.linear.x

        # ---- dummy objects ----
        def obj_msg(self, o, action, x, y, z, yaw, v):
            m = SimulatedObject()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            m.id.uuid = list(o.key)
            m.action = action
            m.movement_model = SimulatedObject.STRAIGHT_LINE
            m.initial_state.pose_covariance.pose = make_pose(x, y, z, yaw)
            m.initial_state.twist_covariance.twist.linear.x = float(v)
            m.classification.label = CLS[o.iv["class"]]
            m.classification.probability = 1.0
            L, W, H = o.iv["size"]
            m.shape.type = Shape.CYLINDER if o.iv["class"] == "PEDESTRIAN" else Shape.BOUNDING_BOX
            m.shape.dimensions.x, m.shape.dimensions.y, m.shape.dimensions.z = float(L), float(W), float(H)
            vmax = max(v, o.iv["speed_mps"], o.iv.get("exit_speed_mps") or 0.0, 0.1)
            m.max_velocity, m.min_velocity = float(vmax + 0.5), -0.1
            return m

        def spawn(self, iv, moving):
            """put the object into the simulator: from the ego's ACTUAL position and speed now (crossing objects), or at its route
            position (route / static objects; moving=False: standing at its start until its trigger)"""
            tc = self.clock()
            v_e = self.ego()[3] if self.odom is not None else 0.0
            plan = vl.spawn_plan(iv, self.path, self.s_e, v_e, tc, moving=moving)
            motion, cls = plan["motion"], iv["class"]
            if cls == "PEDESTRIAN":
                driver = ("rviz_assist.py Walker (keeps its heading and speed, stops or steps around a standing or slow vehicle or ego in "
                          "its way; such a departure from the plan near the ego is recorded as ped_reacted)" if self.assist
                          else "dummy publisher straight line")
            elif motion == "cross":
                driver = "dummy publisher straight line (added with speed 0, then MODIFY with its speed, so rviz_assist does not put it on a lane)"
            elif motion == "route":
                driver = "this script: MODIFY at 10 Hz along the route centre line (added with speed 0 so rviz_assist leaves it alone)"
            else:
                driver = "static (speed 0)"
            o = Obj(iv, plan, tc, driver)
            o.announced = self.t0 is not None                       # spawned while driving: the 'spawned' caption is its label
            x, y, z, yaw, v, _ = vl.plan_state(plan, tc)
            if cls == "PEDESTRIAN":
                self.pub_obj.publish(self.obj_msg(o, SimulatedObject.ADD, x, y, z, yaw, v))
            else:
                self.pub_obj.publish(self.obj_msg(o, SimulatedObject.ADD, x, y, z, yaw, 0.0))
                if motion == "cross":
                    self.spin_for(0.15)
                    plan["t0"] = self.clock()
                    self.pub_obj.publish(self.obj_msg(o, SimulatedObject.MODIFY, x, y, z, yaw, v))
            self.objs.append(o)
            self.event("spawned", name=iv["name"], kind=iv["kind"], category=iv["category"], cls=cls, xy=[x, y], yaw=yaw, v_mps=v,
                       moving=plan["t0"] is not None, s_ego=self.s_e, v_ego=v_e, object_s=plan["s_ref"], driver=driver, label=iv["label"],
                       uuid=o.key.hex())

        def delete(self, o, reason):
            if not o.alive:
                return
            o.mark_removed(self.clock(), self.take_t(), reason)            # first: our own DELETE comes back on the topic we listen to
            m = SimulatedObject()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            m.id.uuid = list(o.key)
            m.action = SimulatedObject.DELETE
            for _ in range(2):
                self.pub_obj.publish(m)
            self.event("removed", name=o.name, reason=reason)

        def delete_all(self):
            m = SimulatedObject()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            m.action = SimulatedObject.DELETE_ALL
            self.pub_obj.publish(m)
            self.spin_for(0.3)

        def on_object_info(self, m):
            """MODIFY of one of our pedestrians = rviz_assist walking it (we never MODIFY pedestrians); DELETE / DELETE_ALL while we still
            think an object is alive = another node removed it (rviz_assist's walker watchdog, Delete All Objects in RViz)"""
            tc = self.clock()
            if m.action == SimulatedObject.DELETE_ALL:
                for o in self.objs:
                    if o.alive:
                        o.mark_removed(tc, self.take_t(), "deleted by another node (DELETE_ALL)")
                        self.event("removed", name=o.name, reason=o.removed_reason)
                return
            key = bytes(m.id.uuid)
            for o in self.objs:
                if o.key != key:
                    continue
                if m.action == SimulatedObject.DELETE and o.alive:
                    o.mark_removed(tc, self.take_t(), "deleted by another node")
                    self.event("removed", name=o.name, reason=o.removed_reason)
                elif m.action == SimulatedObject.MODIFY and o.iv["class"] == "PEDESTRIAN":
                    p = m.initial_state.pose_covariance.pose
                    x, y, yaw, v = p.position.x, p.position.y, yaw_of(p.orientation), m.initial_state.twist_covariance.twist.linear.x
                    o.ext = (x, y, yaw, v, tc)
                    if self.t0 is not None and self.odom is not None and o.alive and self.mon is not None:
                        gap = vl.footprint_gap(self.ego()[:3], (x, y, yaw), o.iv["size"][0], o.iv["size"][1])
                        info = vl.ped_departure(o.plan["yaw"], o.plan["v"], yaw, v, gap)
                        if info is not None:
                            ev = self.mon.note_ped_reacted(o.name, self.take_t(), info)
                            if ev is not None:
                                ev.pop("t", None)
                                self.event(ev.pop("event"), **ev)

        def set_count(self, kind, n):
            """publish a roaming-object count; returns the number of subscribers (0: nobody listens, e.g. the bus / pedestrian topics
            with the rviz_assist.py that has no scene seeding: harmless)"""
            pub = self.pub_count[kind]
            self.wait_for(lambda: pub.get_subscription_count() > 0, 3.0 if kind == "car" else 1.0)
            for _ in range(3):
                pub.publish(Int32(data=int(n)))
                self.spin_for(0.2)
            return pub.get_subscription_count()

        # ---- ground truth ----
        def on_objects(self, m):
            if self.t0 is None or self.odom is None:
                return
            tc = self.clock()
            ex, ey, eyaw, _ = self.ego()
            cands = [o for o in self.objs if o.alive or (o.t_removed is not None and tc - o.t_removed < 1.0)]
            dets = []
            for ob in m.objects:
                lab = max(ob.classification, key=lambda c: c.probability).label if ob.classification else ObjectClassification.UNKNOWN
                p = ob.kinematics.initial_pose_with_covariance.pose
                dx = max(ob.shape.dimensions.x, 0.3)
                dy = max(ob.shape.dimensions.y, 0.3) if ob.shape.type == Shape.BOUNDING_BOX else dx
                dets.append((bytes(ob.object_id.uuid).hex()[:8], LABEL_NAMES.get(lab, "unknown"), p.position.x, p.position.y,
                             yaw_of(p.orientation), ob.kinematics.initial_twist_with_covariance.twist.linear.x, dx, dy))
            pairs = []
            for k, d in enumerate(dets):
                for o in cands:
                    refs = [o.gt(tc) or (o.perc[:2] + (0.0, 0.0) if o.perc is not None and tc - o.perc[4] < 0.5 else None)]
                    if not o.alive:
                        refs.append(o.pose_at_removal)
                    dists = [math.hypot(d[2] - g[0], d[3] - g[1]) for g in refs if g is not None]
                    if dists and min(dists) < 2.0 + 0.25 * o.iv["size"][0]:
                        pairs.append((min(dists), k, id(o), o))
            used_d, used_o = set(), set()
            t = self.take_t()
            for dist, k, oid, o in sorted(pairs, key=lambda p: p[0]):
                if k in used_d or oid in used_o:
                    continue
                used_d.add(k)
                used_o.add(oid)
                key, lab, x, y, yaw, v, dx, dy = dets[k]
                g = vl.footprint_gap((ex, ey, eyaw), (x, y, yaw), dx, dy)
                o.perc = (x, y, yaw, v, tc)
                o.n += 1
                if o.min_gap is None or g < o.min_gap:
                    o.min_gap, o.t_min = g, t
                if g <= 0:
                    o.n_ov += 1
            for k, d in enumerate(dets):
                if k in used_d:
                    continue
                key, lab, x, y, yaw, v, dx, dy = d
                g = vl.footprint_gap((ex, ey, eyaw), (x, y, yaw), dx, dy)
                st = self.others.setdefault(key, {"label": lab, "min_gap_m": None, "t_min_s": None, "overlap_samples": 0, "samples": 0,
                                                  "first_xy": [round(x, 1), round(y, 1)]})
                st["samples"] += 1
                if st["min_gap_m"] is None or g < st["min_gap_m"]:
                    st["min_gap_m"], st["t_min_s"] = g, t
                if g <= 0:
                    st["overlap_samples"] += 1

        # ---- captions ----
        def publish_caption(self, text, col, final=False, second=None):
            if self.odom is None:
                return
            ex, ey, _, _ = self.ego()
            ez = self.odom.pose.pose.position.z
            arr = MarkerArray()
            stamp = self.get_clock().now().to_msg()

            def mk(ns, mid, mtype, x, y, z, size, rgb, txt="", life=1.0):
                mm = Marker()
                mm.header.frame_id, mm.header.stamp = "map", stamp
                mm.ns, mm.id, mm.type, mm.action = ns, mid, mtype, Marker.ADD
                mm.pose.position.x, mm.pose.position.y, mm.pose.position.z = float(x), float(y), float(z)
                mm.pose.orientation.w = 1.0
                mm.scale.x = mm.scale.y = size if mtype != Marker.TEXT_VIEW_FACING else 1.0
                mm.scale.z = size if mtype == Marker.TEXT_VIEW_FACING else 0.1
                mm.color.r, mm.color.g, mm.color.b = rgb
                mm.color.a = 1.0 if mtype == Marker.TEXT_VIEW_FACING else 0.6
                mm.text = txt
                mm.lifetime.sec = int(life)
                mm.lifetime.nanosec = int((life % 1.0) * 1e9)
                return mm
            ox, oy, oz = a.caption_offset
            life = 5.0 if final else 1.0
            arr.markers.append(mk("caption", 0, Marker.TEXT_VIEW_FACING, ex + ox, ey + oy, ez + oz, a.caption_size, vl.CAPTION_COLORS[col],
                                  text, life))
            if second:                                       # the verdict's reasons: their own line under the verdict
                arr.markers.append(mk("caption", 1, Marker.TEXT_VIEW_FACING, ex + ox, ey + oy - 1.4 * a.caption_size, ez + oz,
                                      0.75 * a.caption_size, vl.CAPTION_COLORS[col], second, life))
            tc = self.clock()
            for k, o in enumerate(self.objs):
                g = o.gt(tc) if o.alive else None
                if g is not None:
                    arr.markers.append(mk("objects", k, Marker.TEXT_VIEW_FACING, g[0], g[1], ez + 3.0, 1.4, (1.0, 0.85, 0.3),
                                          o.iv["class"].lower(), 1.0))
            for k, (p, txt) in enumerate([(c, "CHECKPOINT") for c in sc["checkpoints"]] + [(sc["goal"], "GOAL")]):
                rgb = (0.3, 0.6, 1.0) if txt != "GOAL" else (0.3, 1.0, 0.4)
                arr.markers.append(mk("route_marks", 2 * k, Marker.CYLINDER, p[0], p[1], p[2] + 0.05, 3.0, rgb, life=2.0))
                arr.markers.append(mk("route_marks", 2 * k + 1, Marker.TEXT_VIEW_FACING, p[0], p[1], p[2] + 2.5, 1.6, rgb, txt, 2.0))
            self.pub_cap.publish(arr)

        def clear_markers(self):
            arr = MarkerArray()
            mm = Marker()
            mm.header.frame_id = "map"
            mm.action = Marker.DELETEALL
            arr.markers.append(mm)
            self.pub_cap.publish(arr)

    # ---- main body ---------------------------------------------------------------------------------------------------------------------
    d = Take()

    def on_signal(signum, _frame):
        d.abort = f"signal {signum}"
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    d.assist = False
    d.path = None
    d.s_e = 0.0
    traffic = a.traffic if a.traffic is not None else str(sc.get("traffic", 0))
    set_counts = None if traffic == "keep" else {"car": int(traffic), "bus": a.buses or 0, "ped": a.pedestrians or 0}
    restore = {"car": a.restore_traffic, "bus": a.restore_buses, "ped": a.restore_pedestrians}
    rep["take"] = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "traffic": traffic, "counts_during_take": set_counts,
                   "counts_to_restore": restore, "map": a.map, "pre_roll_s": a.pre_roll, "post_roll_s": a.post_roll}
    state = {"counts_touched": False}
    labels = {iv["name"]: iv["label"] for iv in sc["interventions"]}
    mon = vl.EncounterMonitor(sc["interventions"])
    d.mon = mon
    arrived, end_reason = False, None
    trace = []

    def intervention_summary():
        ivs = {}
        for iv in sc["interventions"]:
            st = mon.st[iv["name"]]
            o = next((x for x in d.objs if x.name == iv["name"]), None)
            r = {"kind": iv["kind"], "category": iv["category"], "class": iv["class"], "label": iv["label"],
                 "evidence": vl.KINDS[iv["kind"]]["evidence"], "trigger_s": iv.get("trigger_s"), "appear": iv.get("appear"),
                 "spawned": o is not None, "driver": None if o is None else o.driver,
                 "spawn_plan": None if o is None else {k: v for k, v in o.plan.items() if k not in ("path",)},
                 "removed": None if o is None else {"t_s": o.t_removed_take, "reason": o.removed_reason},
                 "min_gap_m": None if o is None else o.min_gap, "t_min_gap_s": None if o is None else o.t_min,
                 "overlap_samples_perception": 0 if o is None else o.n_ov, "samples": 0 if o is None else o.n,
                 "min_gap_commanded_m": None if o is None else o.min_gap_cmd, "overlap_samples_commanded": 0 if o is None else o.n_ov_cmd,
                 "encountered": st["encountered"], "yield_spans_s": st["yield_spans"], "follow_spans_s": st["follow_spans"],
                 "overlap_spans_s": st["overlap_spans"], "left_lane_near_it": st["left_lane"], "ped_reacted": st["ped_reacted"],
                 "min_ego_speed_within_15m_mps": st["min_v_near"], "behaviour": vl.behaviour_of(st) if o is not None else "not_spawned"}
            # an overlap in either source is an overlap: the perception output the planner sees, and the commanded pose
            r["overlap_samples"] = r["overlap_samples_perception"] + r["overlap_samples_commanded"]
            gaps = [g for g in (r["min_gap_m"], r["min_gap_commanded_m"]) if g is not None]
            r["min_gap_any_m"] = min(gaps) if gaps else None
            ivs[iv["name"]] = r
        return ivs

    def restore_counts():
        if not state["counts_touched"]:
            return
        done = {}
        for k in ("car", "bus", "ped"):
            if restore[k] is None:
                rep.setdefault("warnings", []).append(f"the {k} count was changed and no restore value was given: not restored")
                continue
            done[k] = {"count": restore[k], "subscribers": d.set_count(k, restore[k])}
        rep["counts_restored"] = done
        rep["traffic_restored_to"] = done.get("car", {}).get("count")
        d.event("counts_restored", counts={k: v["count"] for k, v in done.items()})
        state["counts_touched"] = False

    def finish(code_, reason, error=False):
        t_end = d.take_t()
        mon.close(t_end or 0.0)
        ivs = intervention_summary()
        if error:
            verdict, reasons = "ERROR", [reason]
        elif code_ == 2:
            verdict, reasons = "SETUP_FAILED", [reason]
        else:
            verdict, reasons = vl.compute_verdict(arrived, end_reason or reason,
                                                  {n: {"overlap_samples": r["overlap_samples"], "min_gap_m": r["min_gap_any_m"]} for n, r in ivs.items()},
                                                  d.others)
            code_ = 0 if verdict == "PASS" else 1
        short, notes = vl.verdict_notes(ivs) if d.t0 is not None else ([], [])
        text_ = vl.verdict_text(verdict, short)
        rep.update({"verdict": verdict, "verdict_text": text_, "verdict_reasons": reasons, "verdict_notes": notes,
                    "showcase_ok": verdict == "PASS" and not notes, "exit": code_, "arrived": arrived, "end_reason": end_reason or reason,
                    "duration_s": t_end, "interventions": ivs, "other_objects": d.others,
                    "any_overlap": any(r["overlap_samples"] > 0 for r in ivs.values()) or any(v["overlap_samples"] > 0 for v in d.others.values()),
                    "all_interventions_encountered": all(r["spawned"] and r["encountered"] for r in ivs.values()),
                    "ego_trace_t_x_y_v_s_l": trace[::2],
                    "notes": ["gaps are footprint rectangles: ego 3.79 m ahead / 1.1 m behind base_link, half width 0.95 m; objects: their "
                              "box (pedestrian: a 0.6 m square); gap < 0 = overlap",
                              "min_gap_m: against the perception output the planner sees; min_gap_commanded_m: against the pose this "
                              "script commanded (or rviz_assist walked); an overlap in either is an overlap",
                              "the simulator has no collision model; vehicles of the take do not react to the ego; pedestrians walked by "
                              "rviz_assist stop or step around a standing or slow ego: recorded as ped_reacted, and then not credited to the ego",
                              f"yielded = ego below {vl.YIELD_SPEED} m/s with the object ahead within {vl.YIELD_RADIUS_M:.0f} m and within "
                              f"{vl.YIELD_LATERAL_M} m of its line (or heading into it); followed = behind it in the same lane at its speed "
                              f"(+-{vl.FOLLOW_DV} m/s) for {vl.FOLLOW_MIN_S:.0f} s; evaded = the ego centre more than {vl.LANE_HALF_W} m off "
                              "the route centre line near it, away from it",
                              "verdict PASS = arrived at the scenario goal after every checkpoint, no overlap; showcase_ok = PASS and every "
                              "intervention encountered and no pedestrian gave way itself (verdict_text says which)"]})
        if d.odom is not None:
            x, y, yaw, v = d.ego()
            rep["session_after"] = {"ego_xy": [x, y], "ego_v": v, "route_state": d.route_state,
                                    "op_mode": None if d.op_state is None else d.op_state.mode}
        if d.odom is not None:                             # the verdict on screen while the objects are still there (also SETUP_FAILED)
            line1, line2 = vl.verdict_lines(text_, reasons, notes)
            col = vl.select_caption([], 0, {}, "ended", verdict=line1, verdict_ok=rep["showcase_ok"])[1]
            end = time.monotonic() + a.post_roll
            while time.monotonic() < end:
                d.publish_caption(line1, col, final=True, second=line2)
                d.spin_for(0.2)
        for o in d.objs:
            d.delete(o, "end of take")
        for o in d.objs:                                   # the summary above was built before these deletions
            ivs[o.name]["removed"] = {"t_s": o.t_removed_take, "reason": o.removed_reason}
        if a.leave_mode == "stop" and d.op_state is not None and d.op_state.mode == OperationModeState.AUTONOMOUS:
            res = d.call(d.cli_stop, ChangeOperationMode.Request(), 10)
            rep["left_in_stop_mode"] = res is not None and res.status.success
        restore_counts()
        if d.odom is not None:
            d.clear_markers()
            d.spin_for(0.2)
        d.event("finished", verdict=verdict, verdict_text=text_, exit=code_, reasons=reasons)
        write_report(out_prefix, rep)
        d.events_f.close()
        print(f"[video] RESULT verdict={text_} exit={code_} reasons={reasons} notes={notes}", flush=True)
        d.destroy_node()
        rclpy.shutdown()
        return code_

    try:
        # 0. the stack
        if not d.cli_init.wait_for_service(timeout_sec=30.0):
            return finish(2, "AD API services never appeared (is the planning simulator running?)")
        d.wait_for(lambda: d.loc_state is not None and d.op_state is not None, 20.0)     # not odometry: an unlocalized ego has none
        d.spin_for(1.5)                                                    # node discovery
        names = d.get_node_names()
        d.assist = "ttaw_rviz_assist" in names
        planner = {"node": None, "backend": None}
        for n, ns in sorted(d.get_node_names_and_namespaces()):
            if "diffusion_planner" not in n:
                continue
            fqn = ("" if ns == "/" else ns.rstrip("/")) + "/" + n
            planner["node"] = planner["node"] or fqn
            cli = d.create_client(GetParameters, fqn + "/get_parameters")
            req = GetParameters.Request()
            req.names = ["model.backend", "model.tt.server_url"]
            res = d.call(cli, req, 5.0)
            d.destroy_client(cli)
            if res is not None and len(res.values) == 2 and res.values[0].string_value:
                planner.update(node=fqn, backend=res.values[0].string_value, tt_server_url=res.values[1].string_value or None)
                break
        rep["planner"] = planner
        if a.planner_label:
            plabel = a.planner_label
        elif planner["backend"] == "tt":
            plabel = "Diffusion Planner on Tenstorrent p150a"
        elif planner["backend"] == "tensorrt":
            plabel = "Diffusion Planner (TensorRT on the GPU)"
        elif planner["node"]:
            plabel = "Diffusion Planner (backend not confirmed)"
        else:
            plabel = "no Diffusion Planner node found"
        rep["planner"]["caption_label"] = plabel
        rep["session_before"] = {"rviz_assist_running": d.assist, "loc_state": d.loc_state, "route_state": d.route_state,
                                 "op_mode": None if d.op_state is None else d.op_state.mode,
                                 "ego_xy": None if d.odom is None else list(d.ego()[:2]),
                                 "dummy_publisher_subscribers": d.pub_obj.get_subscription_count()}
        d.event("session", **rep["session_before"], planner=planner)
        if not d.wait_for(lambda: d.pub_obj.get_subscription_count() > 0, 10.0):
            return finish(2, "nobody subscribes /simulation/dummy_perception_publisher/object_info (dummy perception publisher not running)")
        # 1. STOP (an earlier AUTO would make the ego drive off as soon as the route exists)
        if d.op_state is not None and d.op_state.mode == OperationModeState.AUTONOMOUS:
            d.call(d.cli_stop, ChangeOperationMode.Request(), 15)
            if not d.wait_for(lambda: d.op_state.mode == OperationModeState.STOP and not d.op_state.is_in_transition, 20):
                return finish(2, "could not leave the autonomous mode")
        # 2. ego to the start
        start, goal = sc["start"], sc["goal"]
        ok = False
        for _ in range(5):
            req = InitializeLocalization.Request()
            pc = PoseWithCovarianceStamped()
            pc.header.frame_id, pc.header.stamp = "map", d.get_clock().now().to_msg()
            pc.pose.pose = make_pose(*start)
            pc.pose.covariance[0] = pc.pose.covariance[7] = 0.25
            pc.pose.covariance[14] = pc.pose.covariance[21] = pc.pose.covariance[28] = 0.01
            pc.pose.covariance[35] = 0.0685
            req.pose = [pc]
            res = d.call(d.cli_init, req, 30)
            if res is not None and res.status.success:
                ok = True
                break
            d.spin_for(3.0)
        if not ok:
            return finish(2, "InitializeLocalization refused")
        if not d.wait_for(lambda: d.loc_state == LocalizationInitializationState.INITIALIZED and d.odom is not None
                          and math.dist(d.ego()[:2], start[:2]) < 2.0, 60):
            return finish(2, "the ego never reached the start pose")
        d.event("at_start", xy=list(d.ego()[:2]))
        # 3. roaming objects of rviz_assist.py and leftovers: a clean scene = DELETE_ALL + the three counts (cars, buses, pedestrians)
        if set_counts is not None:
            d.delete_all()
            state["counts_touched"] = True
            subs = {k: d.set_count(k, n) for k, n in set_counts.items()}
            rep["take"]["count_subscribers"] = subs
            d.event("counts_set", counts=set_counts, subscribers=subs, delete_all=True)
        # 4. route
        d.wait_for(lambda: d.route_state is not None, 15)

        def clear_route():
            for _ in range(8):
                res = d.call(d.cli_clear, ClearRoute.Request(), 15)
                if res is not None and res.status.success and d.wait_for(lambda: d.route_state == RouteState.UNSET, 10):
                    return True
                d.spin_for(1.0)
            return d.route_state == RouteState.UNSET
        if d.route_state not in (None, RouteState.UNSET) and not clear_route():
            return finish(2, f"could not clear the old route (state {d.route_state})")
        d.route_msg = None
        ok, errs_r = False, []
        for _ in range(7):
            req = SetRoutePoints.Request()
            req.header.frame_id, req.header.stamp = "map", d.get_clock().now().to_msg()
            req.option.allow_goal_modification = False
            req.goal = make_pose(*goal)
            req.waypoints = [make_pose(*c) for c in sc["checkpoints"]]
            res = d.call(d.cli_route, req, 30)
            if res is not None and res.status.success:
                ok = True
                break
            errs_r.append(None if res is None else f"{res.status.code}: {res.status.message}")
            if res is not None and res.status.code == SetRoutePoints.Response.ERROR_INVALID_STATE:
                clear_route()
            d.spin_for(2.0)
        if not ok:
            return finish(2, f"SetRoutePoints refused: {errs_r[-3:]}")
        if not d.wait_for(lambda: d.route_state == RouteState.SET, 60):
            return finish(2, f"route state stuck at {d.route_state}")
        d.wait_for(lambda: d.route_msg is not None and len(d.route_msg.data) > 0, 10)
        if d.route_msg is not None and d.route_msg.data:
            ids = [seg.preferred.id for seg in d.route_msg.data[0].segments]
            src = "/api/routing/route"
        else:
            ids = (sc.get("route_hint") or {}).get("lanelets")
            src = "route_hint (no /api/routing/route message)"
        if not ids or any(i not in lm.lanes for i in ids):
            return finish(2, f"cannot build the route centre line from lanelets {ids} ({src})")
        d.path = lm.route_path(ids, d.ego()[:2], goal[:2])
        hint = (sc.get("route_hint") or {}).get("lanelets")
        rep["route"] = {"lanelets": ids, "source": src, "length_m": d.path.length, "route_hint_lanelets": hint,
                        "matches_hint": None if hint is None else hint == ids}
        d.event("route_set", lanelets=ids, length_m=d.path.length, source=src)
        errs_r = vl.check_against_route(sc, d.path.length) + vl.check_appear_distances(sc, d.path)
        if errs_r:
            return finish(2, "; ".join(errs_r))
        # 5. objects that are part of the scene from the start (they stand until their trigger); the scene is ready: record_rviz_video.sh
        # starts ffmpeg on <out>.ready and answers with <out>.recording; then pre-roll and engage
        for iv in sc["interventions"]:
            if iv.get("appear") == "at_start":
                d.spawn(iv, moving=vl.KINDS[iv["kind"]]["motion"] == "static")
        with open(out_prefix + ".ready", "w") as f:
            f.write(json.dumps({"t_wall": time.time()}) + "\n")
        d.event("ready", file=out_prefix + ".ready")
        if a.wait_recording > 0:
            end = time.monotonic() + a.wait_recording
            while not os.path.exists(out_prefix + ".recording") and time.monotonic() < end and d.abort is None:
                d.publish_caption(*vl.select_caption([], 0, labels, "setup", route_len=d.path.length, n_checkpoints=len(sc["checkpoints"])))
                d.spin_for(0.2)
            if os.path.exists(out_prefix + ".recording"):
                d.event("recording")
            else:
                d.event("recording_not_seen", waited_s=a.wait_recording)
                rep.setdefault("warnings", []).append(f"no {out_prefix}.recording within {a.wait_recording:.0f} s: the start may be missing in the video")
        end = time.monotonic() + a.pre_roll
        while time.monotonic() < end and d.abort is None:
            d.publish_caption(*vl.select_caption([], 0, labels, "setup", route_len=d.path.length, n_checkpoints=len(sc["checkpoints"])))
            d.spin_for(0.2)
        ok, end = False, time.monotonic() + 60
        while time.monotonic() < end and d.abort is None:
            d.spin_for(0.5)
            if d.op_state is not None and not d.op_state.is_autonomous_mode_available:
                d.publish_caption(*vl.select_caption([], 0, labels, "setup", route_len=d.path.length, n_checkpoints=len(sc["checkpoints"])))
                continue
            res = d.call(d.cli_auto, ChangeOperationMode.Request(), 15)
            if res is not None and res.status.success:
                ok = True
                break
            d.spin_for(1.5)
        if d.abort is not None:
            return finish(2, f"aborted during setup ({d.abort})")
        if not ok:
            return finish(2, "change_to_autonomous never accepted (autonomous mode not available)")
        d.t0 = time.monotonic()
        d.event("engaged", label=plabel)

        # 6. drive
        cps = list(sc["checkpoints"])
        t_last_mod = t_last_cap = t_last_trace = -1.0
        first_move, still_since, t_arrived, max_s = None, None, None, 0.0
        while True:
            d.spin_for(0.05)
            t, tc = d.take_t(), d.clock()
            if d.abort is not None:
                end_reason = f"aborted ({d.abort}) at s={d.s_e:.1f} m"
                d.event("aborted", reason=d.abort)
                break
            x, y, yaw, v = d.ego()
            pr = d.path.project(x, y, d.s_e - 10.0, d.s_e + 30.0)
            d.s_e, l_e = pr[0], pr[1]
            max_s = max(max_s, d.s_e)
            if t - t_last_trace >= 0.2:
                trace.append([round(t, 2), round(x, 2), round(y, 2), round(v, 2), round(d.s_e, 1), round(l_e, 2)])
                t_last_trace = t
            if first_move is None and v > 0.2:
                first_move = t
                d.event("first_motion")
            for iv in sc["interventions"]:                                  # appear (from the ego's actual position), then start to move
                o = next((x_ for x_ in d.objs if x_.name == iv["name"]), None)
                motion = vl.KINDS[iv["kind"]]["motion"]
                if o is None and iv.get("appear") != "at_start":
                    if d.s_e >= (iv["appear"] if iv.get("appear") is not None else iv["trigger_s"]):
                        d.spawn(iv, moving=motion != "route" or d.s_e >= iv["trigger_s"])
                elif o is not None and o.alive and o.plan["t0"] is None and d.s_e >= iv["trigger_s"]:
                    vl.start_motion(o.plan, tc)
                    d.event("started", name=iv["name"], s_ego=d.s_e)
            for c in list(cps):
                if math.hypot(x - c[0], y - c[1]) < 4.0:
                    cps.remove(c)
                    d.event("checkpoint", xy=c[:2], s=d.s_e)
            if t - t_last_mod >= 0.1:                                        # scripted objects: 10 Hz
                t_last_mod = t
                for o in d.objs:
                    if o.alive and o.plan["motion"] == "route" and o.plan["t0"] is not None:
                        ox, oy, oz, oyaw, ov, _ = vl.plan_state(o.plan, tc)
                        d.pub_obj.publish(d.obj_msg(o, SimulatedObject.MODIFY, ox, oy, oz, oyaw, ov))
            meas = {}
            for o in d.objs:
                if not o.alive and (o.t_removed is None or tc - o.t_removed > 0.5):
                    continue
                fresh = o.perc is not None and tc - o.perc[4] < 0.5
                g = o.gt(tc) if o.alive else None
                gcmd = None
                if g is not None:
                    gcmd = vl.footprint_gap((x, y, yaw), g[:3], o.iv["size"][0], o.iv["size"][1])
                    o.n_cmd += 1
                    if o.min_gap_cmd is None or gcmd < o.min_gap_cmd:
                        o.min_gap_cmd, o.t_min_cmd = gcmd, t
                    if gcmd <= 0:
                        o.n_ov_cmd += 1
                gp = vl.footprint_gap((x, y, yaw), o.perc[:3], o.iv["size"][0], o.iv["size"][1]) if fresh else None
                pos = g if g is not None else (o.perc if fresh else None)
                if pos is None:                                      # nothing known about it now
                    if o.alive:
                        why = vl.removal_reason(o.plan, tc, d.s_e, o.s_obj, None, o.iv["lifetime_s"], o.iv["remove_behind_m"],
                                                o.iv["remove_ahead_m"])
                        if why:
                            d.delete(o, why)
                    else:                                            # removed (by us or another node): close its encounter
                        meas[o.name] = {"gap": None, "rel_s": o.last_rel[0], "rel_l": o.last_rel[1], "v_obj": 0.0,
                                        "length": o.iv["size"][0], "alive": False}
                    continue
                prj = d.path.project(pos[0], pos[1], o.s_obj - 40.0, o.s_obj + 40.0)
                o.s_obj = prj[0]
                o.last_rel = (prj[0] - d.s_e, prj[1] - l_e)
                if o.alive and not o.announced and math.hypot(pos[0] - x, pos[1] - y) < IN_VIEW_M:
                    o.announced = True                                # placed before AUTO: its label when it comes into the picture
                    d.event("in_view", name=o.name, dist=math.hypot(pos[0] - x, pos[1] - y))
                v_obj = o.perc[3] if fresh else g[3]
                v_lat = v_obj * math.sin(vl.wrap(pos[2] - prj[2]))     # lateral speed relative to the route (> 0: to the left)
                toward = (o.last_rel[1] > 0 and v_lat < -0.2) or (o.last_rel[1] < 0 and v_lat > 0.2)
                gaps = [v_ for v_ in (gcmd, gp) if v_ is not None]
                meas[o.name] = {"gap": min(gaps) if gaps else None, "rel_s": o.last_rel[0], "rel_l": o.last_rel[1], "v_obj": v_obj,
                                "toward": toward, "length": o.iv["size"][0], "alive": o.alive}
                if o.alive:
                    s_rm = vl.plan_state(o.plan, tc)[5] if o.plan["motion"] == "route" else o.s_obj   # beyond the route end too
                    why = vl.removal_reason(o.plan, tc, d.s_e, s_rm, math.hypot(pos[0] - x, pos[1] - y), o.iv["lifetime_s"],
                                            o.iv["remove_behind_m"], o.iv["remove_ahead_m"])
                    if why:
                        d.delete(o, why)
            for e in mon.update(t, v, l_e, meas):
                ev = dict(e)
                ev.pop("t", None)
                d.event(ev.pop("event"), **ev)
            if t - t_last_cap >= 0.1:
                t_last_cap = t
                phase = "arrived" if t_arrived is not None else "driving"
                d.publish_caption(*vl.select_caption(d.cap_events, t, labels, phase, planner_label=plabel))
            if d.route_state == RouteState.ARRIVED and t_arrived is None:
                ok_a, why_a = vl.arrival_check((x, y), goal[:2], cps)
                if not ok_a:
                    end_reason = why_a
                    d.event("stopped", reason=why_a)
                    break
                t_arrived = t
                arrived = True
                d.event("arrived", s=d.s_e, route_length_m=d.path.length)
            if t_arrived is not None and t - t_arrived >= a.post_roll:
                end_reason = "arrived"
                break
            if first_move is not None and abs(v) < 0.05 and t_arrived is None:
                still_since = still_since if still_since is not None else t
                if t - still_since > sc["stuck_s"]:
                    end_reason = f"stood still for {sc['stuck_s']:.0f} s at s={d.s_e:.1f} m of {d.path.length:.0f} m"
                    d.event("stopped", reason=end_reason)
                    break
            else:
                still_since = None
            if first_move is None and t > a.first_motion_timeout:
                end_reason = f"never started to move ({a.first_motion_timeout:.0f} s after AUTO was accepted)"
                d.event("stopped", reason=end_reason)
                break
            if t > sc["timeout_s"]:
                end_reason = f"timeout {sc['timeout_s']:.0f} s at s={d.s_e:.1f} m of {d.path.length:.0f} m"
                d.event("stopped", reason=end_reason)
                break
        rep["ego"] = {"time_to_first_motion_s": first_move, "max_progress_m": max_s, "route_length_m": d.path.length,
                      "time_to_arrival_s": t_arrived, "max_speed_mps": max((r[3] for r in trace), default=None),
                      "max_abs_lateral_from_route_m": max((abs(r[5]) for r in trace), default=None)}
        return finish(1, end_reason)
    except Exception as e:  # noqa: BLE001 - the report and the cleanup must happen on every exit path
        import traceback
        traceback.print_exc()
        rep["exception"] = f"{type(e).__name__}: {e}"
        try:
            return finish(2, f"exception: {type(e).__name__}: {e}", error=True)
        except Exception as e2:  # noqa: BLE001 - finish itself failed: best-effort cleanup, verdict ERROR
            traceback.print_exc()
            rep.update({"verdict": "ERROR", "verdict_text": "ERROR", "showcase_ok": False, "exit": 2,
                        "verdict_reasons": [f"exception: {type(e).__name__}: {e}", f"finish failed: {type(e2).__name__}: {e2}"]})
            for o in getattr(d, "objs", []):
                try:
                    d.delete(o, "error cleanup")
                except Exception:  # noqa: BLE001
                    pass
            try:
                restore_counts()
            except Exception:  # noqa: BLE001
                rep.setdefault("warnings", []).append("the counts could not be restored after the error: record_rviz_video.sh does it")
            write_report(out_prefix, rep)
            return 2


def write_report(prefix, rep):
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    with open(prefix + ".json", "w") as f:
        f.write(vl.dumps(rep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", help="scenario name (scripts/autoware/video_scenarios/NAME.json) or a JSON file")
    ap.add_argument("--start", help='"x y z yaw" (with --goal, instead of --scenario)')
    ap.add_argument("--checkpoint", action="append", help='"x y z yaw" waypoint (repeatable)')
    ap.add_argument("--goal", help='"x y z yaw"')
    ap.add_argument("--interventions", help="JSON file with a list of interventions (with --start/--goal)")
    ap.add_argument("--name", help="scenario name for --start/--goal or --pick-route")
    ap.add_argument("--pick-route", action="store_true", help="print an arbitrary route (seeded) as a scenario JSON and exit")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-len", type=float, default=250.0)
    ap.add_argument("--max-len", type=float, default=450.0)
    ap.add_argument("--require-turn", type=float, default=45.0, help="--pick-route: the route must turn by this many degrees within 25 m (0: no)")
    ap.add_argument("--check", action="store_true", help="validate the scenario against the map, print the route and a timeline, exit (no ROS)")
    ap.add_argument("--make-rviz-config", nargs=2, metavar=("SRC", "DST"), help="write the offscreen RViz config and exit (no ROS)")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--view", choices=["topdown", "follow"], default="topdown")
    ap.add_argument("--span", type=float, default=120.0, help="topdown view: metres across the image width (default 120: +-60 m)")
    ap.add_argument("--map", default=default_map())
    ap.add_argument("--grid", help="MGRS 100 km square of the map (default: from the map's mgrs_code tags)")
    ap.add_argument("--out", help="output prefix: <out>.json and <out>.events.jsonl (default /ttaw_logs/video_take_<UTC>)")
    ap.add_argument("--traffic", help="roaming dummy cars during the take: N or 'keep' (default: the scenario's 'traffic', 0 = clean scene)")
    ap.add_argument("--buses", type=int, help="roaming buses during the take (/ttaw/buses/count; default 0 unless --traffic keep)")
    ap.add_argument("--pedestrians", type=int, help="roaming pedestrians during the take (/ttaw/pedestrians/count; default 0 unless --traffic keep)")
    ap.add_argument("--restore-traffic", type=int, help="publish this /ttaw/traffic/count after the take (the value before it)")
    ap.add_argument("--restore-buses", type=int, help="publish this /ttaw/buses/count after the take")
    ap.add_argument("--restore-pedestrians", type=int, help="publish this /ttaw/pedestrians/count after the take")
    ap.add_argument("--traffic-from-log", metavar="RVIZ_ASSIST_LOG", help="print the counts to restore, read from rviz_assist.log, and exit (no ROS)")
    ap.add_argument("--emergency-cleanup", action="store_true",
                    help="DELETE_ALL on the dummy-object topic and publish the --restore-* counts, then exit (record_rviz_video.sh's last resort)")
    ap.add_argument("--allow-hard", action="store_true", help="allow interventions of category 'hard' (blocked_in_lane)")
    ap.add_argument("--pre-roll", type=float, default=3.0, help="seconds of the start caption before AUTO (once recording, if waited for)")
    ap.add_argument("--post-roll", type=float, default=4.0, help="seconds kept after ARRIVED, and of the verdict caption at the end")
    ap.add_argument("--first-motion-timeout", type=float, default=45.0)
    ap.add_argument("--wait-recording", type=float, default=0.0,
                    help="after <out>.ready is written (scene set, objects placed), wait up to this many s for <out>.recording "
                         "(record_rviz_video.sh starts ffmpeg on ready and then touches it) before the pre-roll; 0 = do not wait")
    ap.add_argument("--leave-mode", choices=["stop", "keep"], default="stop",
                    help="after the take: stop = change_to_stop if AUTONOMOUS (default, the ego cannot drive off later), keep = leave it")
    ap.add_argument("--planner-label", help="caption text for the planner (default: from the node's model.backend parameter)")
    ap.add_argument("--caption-offset", type=lambda s: tuple(float(v) for v in s.split()), default=(0.0, -22.0, 3.0),
                    help='"dx dy dz" of the caption from the ego in the map frame (default "0 -22 3": below the ego in a north-up top view)')
    ap.add_argument("--caption-size", type=float, default=2.6, help="caption text height in metres")
    a = ap.parse_args()
    if a.traffic is not None and a.traffic != "keep" and not a.traffic.isdigit():
        ap.error("--traffic is a number or 'keep'")
    if a.make_rviz_config:
        return cmd_rviz_config(a)
    if a.traffic_from_log:
        return cmd_traffic_from_log(a)
    if a.emergency_cleanup:
        return cmd_emergency_cleanup(a)
    if a.pick_route:
        return cmd_pick_route(a)
    if a.check:
        return cmd_check(a)
    return run_take(a)


if __name__ == "__main__":
    sys.exit(main())
