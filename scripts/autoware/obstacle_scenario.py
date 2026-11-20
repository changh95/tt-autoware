#!/usr/bin/env python3
"""obstacle_scenario.py - dummy cars and pedestrians in the Autoware planning simulator, and what the planner does about them.

Puts the ego on the straight 'short' route (91 m, lanelet 103, heading -1.444 rad), spawns dummy objects through
/simulation/dummy_perception_publisher/object_info, engages, and measures against the objects the planner actually sees
(/perception/object_recognition/objects): the smallest gap between the ego footprint and each object, whether the footprints ever overlapped,
the ego speed profile, whether it stopped, and whether it arrived. The dummy objects have NO reaction and the simulator has NO collision model:
an overlap is reported by this script, the simulator does not stop.

Scene 'mixed' (s = metres along the route from the start, l = metres to the left of the lane centre):
  lead_car     CAR, s=28, l=0, 3.0 m/s ahead of the ego in its lane (the ego has to follow it or pass it)
  parked_car   CAR, s=62, l=+3.8, stationary beside the lane (must be passed without touching)
  ped_stand    PEDESTRIAN, s=40, l=-3.2, standing at the road edge (must be passed)
  ped_cross_1  PEDESTRIAN, spawned when the ego passed s=22, from the left (l=+4.0), walking across the lane at 1.3 m/s, timed to be in the lane
               about 10 m in front of the ego
  ped_cross_2  PEDESTRIAN, same from the right when the ego passed s=50
Harder single-obstacle scenes: 'blocked' = a stationary CAR in the ego lane (s=55, l=0); 'ped_block' = a standing PEDESTRIAN in the ego lane
(s=55, l=0); 'lead_slow' = a CAR in the lane at s=20 driving 1.2 m/s (the ego, 4.4 m/s at most, has to follow it or pass it).
Scene 'peds' = the two crossing pedestrians only; scene 'cars' = lead_car and parked_car only; scene 'none' = empty road.

Run inside the Autoware container of a running planning simulator (scripts are mounted at /ttaw_scripts):
  scripts/autoware/run.sh --name ttaw-aw-viz --exec -- python3 /ttaw_scripts/obstacle_scenario.py --scene mixed --label dp --report /ttaw_logs/obs_dp.json
Exit code 0 = arrived without any footprint overlap, 1 = arrived with an overlap or stopped before the goal, 2 = setup failed.
"""
import argparse
import json
import math
import os
import sys
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rclpy  # noqa: E402
import drive_planning_sim as dps  # noqa: E402
from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, OperationModeState, RouteState  # noqa: E402
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, InitializeLocalization, SetRoutePoints  # noqa: E402
from autoware_perception_msgs.msg import ObjectClassification, PredictedObjects, Shape  # noqa: E402
from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: E402

EGO_FRONT, EGO_REAR, EGO_HALF_W = 3.79, 1.1, 0.95     # sample_vehicle, base_link = rear axle; the width is rounded up a little
LABELS = {ObjectClassification.CAR: "car", ObjectClassification.PEDESTRIAN: "pedestrian"}


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def rect(x, y, yaw, front, rear, hw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in ((front, hw), (front, -hw), (-rear, -hw), (-rear, hw))]


def seg_dist(p, a, b):
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def gap(A, B):
    """distance between two convex polygons; negative = they overlap (penetration depth along the best separating axis)"""
    pen = float("inf")
    for poly in (A, B):
        for i in range(len(poly)):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
            nx, ny = y1 - y2, x2 - x1
            n = math.hypot(nx, ny)
            if n == 0:
                continue
            nx, ny = nx / n, ny / n
            pa = [px * nx + py * ny for px, py in A]
            pb = [px * nx + py * ny for px, py in B]
            ov = min(max(pa), max(pb)) - max(min(pa), min(pb))
            if ov <= 0:
                return min(min(seg_dist(p, q[j], q[(j + 1) % len(q)]) for j in range(len(q))) for p, q in
                           [(p, B) for p in A] + [(p, A) for p in B])
            pen = min(pen, ov)
    return -pen


class Scenario(dps.Driver):
    def __init__(self, a):
        super().__init__(argparse.Namespace(use_sim_time=False))
        self.a = a
        self.objs = None
        self.create_subscription(PredictedObjects, "/perception/object_recognition/objects", self.on_objs, dps.BEST_EFFORT)
        self.tracks = {}       # uuid -> dict(label, min_gap, t_min, first_xy, overlap_s, seen)
        self.min_gap_by = {"car": None, "pedestrian": None}
        self.t0 = None
        self.cli_stop = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_stop")

    def on_objs(self, m):
        self.objs = m
        if self.t0 is None or self.odom is None:
            return
        t = time.monotonic() - self.t0
        o = self.odom.pose.pose
        ego = rect(o.position.x, o.position.y, yaw_of(o.orientation), EGO_FRONT, EGO_REAR, EGO_HALF_W)
        for ob in m.objects:
            if not ob.classification:
                continue
            lab = LABELS.get(max(ob.classification, key=lambda c: c.probability).label)
            if lab is None:
                continue
            p = ob.kinematics.initial_pose_with_covariance.pose
            dx = max(ob.shape.dimensions.x, 0.3)
            dy = max(ob.shape.dimensions.y, 0.3) if ob.shape.type == Shape.BOUNDING_BOX else dx
            g = gap(ego, rect(p.position.x, p.position.y, yaw_of(p.orientation), dx / 2, dx / 2, dy / 2))
            key = bytes(ob.object_id.uuid).hex()[:8]
            tr = self.tracks.setdefault(key, {"label": lab, "min_gap_m": 1e9, "t_min_s": None, "first_xy": [round(p.position.x, 1), round(p.position.y, 1)],
                                              "overlap_samples": 0, "samples": 0})
            tr["samples"] += 1
            if g < tr["min_gap_m"]:
                tr["min_gap_m"], tr["t_min_s"] = g, t
            if g <= 0:
                tr["overlap_samples"] += 1
            cur = self.min_gap_by[lab]
            if cur is None or g < cur[0]:
                self.min_gap_by[lab] = (g, t)

    # ---- spawning ---------------------------------------------------------------------------------------------------------------
    def spawn(self, name, kind, x, y, z, yaw, v, log):
        cls, _ = self.dummy_msg_type()
        m = cls()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.id.uuid = list(uuid.uuid4().bytes)
        m.action = cls.ADD
        m.initial_state.pose_covariance.pose = dps.make_pose(x, y, z, yaw)
        m.initial_state.twist_covariance.twist.linear.x = v
        m.classification.probability = 1.0
        if kind == "car":
            m.classification.label = ObjectClassification.CAR
            m.shape.type = Shape.BOUNDING_BOX
            m.shape.dimensions.x, m.shape.dimensions.y, m.shape.dimensions.z = 4.0, 1.8, 1.8
        else:
            m.classification.label = ObjectClassification.PEDESTRIAN
            m.shape.type = Shape.CYLINDER
            m.shape.dimensions.x, m.shape.dimensions.y, m.shape.dimensions.z = 0.6, 0.6, 1.8
        m.max_velocity, m.min_velocity = max(v, 0.1), -0.1
        pub = self.dummy_pub()
        for _ in range(2):
            pub.publish(m)
            self.spin_for(0.15)
        log.append({"t_s": None if self.t0 is None else round(time.monotonic() - self.t0, 1), "spawn": name, "kind": kind,
                    "xy": [round(x, 1), round(y, 1)], "v_mps": v})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=["mixed", "peds", "cars", "none", "blocked", "ped_block", "lead_slow"], default="mixed")
    ap.add_argument("--route", choices=["short"], default="short", help="only the straight short route has the geometry the scene assumes")
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds of driving before giving up")
    ap.add_argument("--stuck", type=float, default=15.0, help="stop after the ego stood still this long (s)")
    ap.add_argument("--label", default="", help="free text copied into the report (which planner)")
    ap.add_argument("--report", help="write the JSON report here")
    ap.add_argument("--no-engage", action="store_true")
    a = ap.parse_args()

    start = dps.parse_pose(dps.PRESETS[a.route][0])
    goal = dps.parse_pose(dps.PRESETS[a.route][1])
    x0, y0, z0, th = start
    cth, sth = math.cos(th), math.sin(th)

    def at(s, l):
        return x0 + s * cth - l * sth, y0 + s * sth + l * cth

    rclpy.init()
    d = Scenario(a)
    rep = {"scene": a.scene, "label": a.label, "route": a.route, "events": [], "success": False, "reason": None}

    def finish(code, reason):
        rep["reason"] = reason
        rep["exit"] = code
        print(json.dumps(rep, indent=1))
        if a.report:
            with open(a.report, "w") as f:
                json.dump(rep, f, indent=1)
        d.destroy_node()
        rclpy.shutdown()
        sys.exit(code)

    d.wait_for(lambda: d.loc_state is not None, 20, "localization state")
    # 0. the ego must stand still until WE engage: an earlier AUTO (RViz or a script) leaves the operation mode AUTONOMOUS and the ego would
    # drive off as soon as the route is set, before the scene exists
    d.wait_for(lambda: d.op_state is not None, 15, "operation mode state")
    if d.op_state is not None and d.op_state.mode == OperationModeState.AUTONOMOUS:
        d.call(d.cli_stop, ChangeOperationMode.Request(), 15)
        if not d.wait_for(lambda: d.op_state.mode == OperationModeState.STOP and not d.op_state.is_in_transition, 20, "operation mode STOP"):
            finish(2, "could not leave the autonomous mode")
    # 1. ego to the start pose
    ok = False
    for _ in range(5):
        req = InitializeLocalization.Request()
        pc = PoseWithCovarianceStamped()
        pc.header.frame_id, pc.header.stamp = "map", d.get_clock().now().to_msg()
        pc.pose.pose = dps.make_pose(*start)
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
        finish(2, "InitializeLocalization refused")
    d.wait_for(lambda: d.loc_state == LocalizationInitializationState.INITIALIZED, 60, "localization INITIALIZED")
    if not d.wait_for(lambda: d.odom is not None and math.dist((d.odom.pose.pose.position.x, d.odom.pose.pose.position.y), start[:2]) < 2.0, 60,
                      "ego at the start pose"):
        finish(2, "ego never reached the start pose")
    d.delete_dummies()
    # 2. route
    d.wait_for(lambda: d.route_state is not None, 15, "route state")
    if d.route_state not in (None, RouteState.UNSET):
        d.call(d.cli_clear, ClearRoute.Request(), 15)
        d.wait_for(lambda: d.route_state == RouteState.UNSET, 10, "route UNSET")
    ok = False
    for _ in range(6):
        req = SetRoutePoints.Request()
        req.header.frame_id, req.header.stamp = "map", d.get_clock().now().to_msg()
        req.option.allow_goal_modification = False
        req.goal = dps.make_pose(*goal)
        res = d.call(d.cli_route, req, 30)
        if res is not None and res.status.success:
            ok = True
            break
        rep["events"].append({"route_error": None if res is None else f"{res.status.code}: {res.status.message}"})
        d.spin_for(2.0)
    if not ok:
        finish(2, "SetRoutePoints refused")
    d.wait_for(lambda: d.route_state in (RouteState.SET, RouteState.ARRIVED), 60, "route SET")

    # 3. static part of the scene
    ev = rep["events"]
    z = z0
    if a.scene in ("mixed", "cars"):
        x, y = at(62, 3.8)
        d.spawn("parked_car", "car", x, y, z, th, 0.0, ev)
    if a.scene == "mixed":
        x, y = at(40, -3.2)
        d.spawn("ped_stand", "pedestrian", x, y, z, th, 0.0, ev)
    if a.scene == "blocked":
        x, y = at(55, 0.0)
        d.spawn("blocker_car", "car", x, y, z, th, 0.0, ev)
    if a.scene == "ped_block":
        x, y = at(55, 0.0)
        d.spawn("blocker_ped", "pedestrian", x, y, z, th, 0.0, ev)
    d.spin_for(1.0)

    # 4. engage
    if a.no_engage:
        finish(0, "scene placed, not engaged")
    end = time.monotonic() + 60
    ok = False
    while time.monotonic() < end:
        d.spin_for(0.5)
        if d.op_state is not None and not d.op_state.is_autonomous_mode_available:
            continue
        res = d.call(d.cli_auto, ChangeOperationMode.Request(), 15)
        if res is not None and res.status.success:
            ok = True
            break
        d.spin_for(1.5)
    if not ok:
        finish(2, "change_to_autonomous never accepted")
    d.t0 = time.monotonic()
    ev.append({"t_s": 0.0, "engaged": True})
    if a.scene in ("mixed", "cars"):          # a moving object starts moving when it is spawned: spawn it at engage time
        x, y = at(28, 0.0)
        d.spawn("lead_car", "car", x, y, z, th, 3.0, ev)
    if a.scene == "lead_slow":
        x, y = at(20, 0.0)
        d.spawn("lead_car_slow", "car", x, y, z, th, 1.2, ev)

    # 5. drive, trigger the crossing pedestrians, measure
    pending = []
    if a.scene in ("mixed", "peds"):
        pending = [("ped_cross_1", 22.0, +4.0, -math.pi / 2), ("ped_cross_2", 50.0, -4.0, +math.pi / 2)]
    v_ped, ahead = 1.3, 10.0
    speeds, still_since, max_s, arrived_t, reason = [], None, 0.0, None, None
    while True:
        d.spin_for(0.05)
        t = time.monotonic() - d.t0
        if d.odom is None:
            continue
        o = d.odom.pose.pose
        s_e = (o.position.x - x0) * cth + (o.position.y - y0) * sth
        max_s = max(max_s, s_e)
        v = d.odom.twist.twist.linear.x
        speeds.append((round(t, 2), round(s_e, 2), round(v, 3)))
        for item in list(pending):
            name, trig, l0, dyaw = item
            if s_e >= trig:
                pending.remove(item)
                t_cross = abs(l0) / v_ped
                s_c = s_e + max(v, 2.0) * t_cross + ahead
                x, y = at(s_c, l0)
                d.spawn(name, "pedestrian", x, y, z, th + dyaw, v_ped, ev)
        if d.route_state == RouteState.ARRIVED:
            arrived_t = arrived_t or t
            if t - arrived_t > 2.0:
                reason = "arrived"
                break
        if t > 8.0 and abs(v) < 0.05:
            still_since = still_since or t
            if t - still_since > a.stuck:
                reason = f"stopped (v < 0.05 m/s for {a.stuck:.0f} s) at s={s_e:.1f} m of {math.dist(start[:2], goal[:2]):.0f} m"
                break
        else:
            still_since = None
        if t > a.timeout:
            reason = f"timeout {a.timeout:.0f} s at s={s_e:.1f} m"
            break

    arrived = reason == "arrived"
    overlap = any(tr["overlap_samples"] > 0 for tr in d.tracks.values())
    v_after = [v for t_, s_, v in speeds if t_ > 3.0]
    rep.update({
        "arrived": arrived, "reason": reason, "duration_s": round(time.monotonic() - d.t0, 1), "max_progress_m": round(max_s, 1),
        "ego": {"max_speed_mps": max(v_after) if v_after else None, "min_speed_after_3s_mps": min(v_after) if v_after else None,
                "mean_speed_mps": round(sum(v_after) / len(v_after), 2) if v_after else None},
        "min_gap_m": {k: (None if v is None else {"gap": round(v[0], 2), "t_s": round(v[1], 1)}) for k, v in d.min_gap_by.items()},
        "any_overlap": overlap,
        "tracks": d.tracks,
        "footprint_note": f"ego rectangle {EGO_FRONT} m ahead / {EGO_REAR} m behind base_link, half width {EGO_HALF_W} m; gap < 0 = overlap",
        "speed_profile_t_s_progress_m_v": speeds[::10],
    })
    finish(0 if (arrived and not overlap) else 1, reason)


if __name__ == "__main__":
    main()
