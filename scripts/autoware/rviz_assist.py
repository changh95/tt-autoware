#!/usr/bin/env python3
"""rviz_assist.py - make RViz's "2D Goal Pose", "Add Car" and "Add Pedestrian" tools useful in the planning simulator.

Three problems of the stock tools, each fixed here (run inside the Autoware container, run_rviz_sim.sh does it):

1. 2D Goal Pose does nothing once a route exists.
   With a route already SET, the routing adaptor turns the click into a REROUTE request (/api/routing/change_route_points). The planner
   refuses it ("Cannot reroute as the planner is not in lane following.", also when the ego stands still behind an obstacle) and nobody shows
   the answer, so the click looks ignored. Fix: 2.5 s after a goal click, if the route's goal is not the clicked one, the node does what the
   "Clear route" button plus a new goal would do: change_to_stop, clear_route, set_route_points(goal). The ego then waits in STOP; press AUTO.
   If the new route is refused too (unreachable goal, wrong heading) the planner's message is written to the log of this node.

2. "Add Car" drives straight on (the dummy perception publisher extrapolates a straight line from the clicked pose and heading).
   Fix: a car, truck or bus that is added with a speed above 0.1 m/s is put on the lane under the click (nearest lane whose direction is
   within 100 degrees of the drag direction) and driven along the lane centre line at that speed: at every junction it takes the lane that
   keeps going straightest, at the end of the road it is deleted. The node does this by re-sending the object's pose (MODIFY with the same
   id, 10 Hz). A car added next to no lane (more than --max-dist from any lane) keeps the stock straight-line movement.
   (The dummy publisher also has a PREDICTED_PATH movement model; measured: an object using it disappears after 2 s here.)

3. "Add Pedestrian" has the default velocity 0, so the pedestrian just stands there.
   Fix: a pedestrian added with a speed below 0.1 m/s gets --ped-speed (default 1.2 m/s, a walk) in its drag direction. --ped-speed 0 keeps
   the stock behaviour. A pedestrian added with a speed of its own keeps it.

Delete All Objects (DELETE_ALL) and single deletes are followed. The node only sends MODIFY/DELETE for objects it follows or fixes.

  python3 /ttaw_scripts/rviz_assist.py [--map FILE] [--max-dist 5.0] [--ped-speed 1.2] [--no-goal] [--no-cars] [--route-wait 2.5]
"""
import argparse
import bisect
import math
import threading
import time

import lanelet2
import rclpy
from autoware_adapi_v1_msgs.msg import OperationModeState, Route, RouteState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, SetRoutePoints
from autoware_lanelet2_extension_python.projection import MGRSProjector
from autoware_perception_msgs.msg import ObjectClassification
from autoware_simulation_msgs.msg import SimulatedObject
from geometry_msgs.msg import PoseStamped
from lanelet2.core import BasicPoint2d
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

DEFAULT_MAP = "/root/autoware_data/maps/sample-map-planning/lanelet2_map.osm"
VEHICLES = (ObjectClassification.CAR, ObjectClassification.TRUCK, ObjectClassification.BUS, ObjectClassification.TRAILER)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=20)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def project(pts, x, y):
    """closest point of the polyline pts [(x, y, z)] to (x, y): (distance, segment index, t, px, py, pz, tangent yaw)"""
    best = None
    for i, ((x0, y0, z0), (x1, y1, z1)) in enumerate(zip(pts, pts[1:])):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0.0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
        px, py, pz = x0 + t * dx, y0 + t * dy, z0 + t * (z1 - z0)
        d = math.hypot(x - px, y - py)
        if best is None or d < best[0]:
            best = (d, i, t, px, py, pz, math.atan2(dy, dx))
    return best


class Path:
    """polyline with arc length; pose_at(s) gives the position and a smoothed heading"""

    def __init__(self, pts):
        self.pts = pts
        self.s = [0.0]
        for a, b in zip(pts, pts[1:]):
            self.s.append(self.s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.length = self.s[-1]

    def point(self, s):
        s = max(0.0, min(self.length, s))
        i = min(max(bisect.bisect_right(self.s, s) - 1, 0), len(self.pts) - 2)
        seg = self.s[i + 1] - self.s[i]
        t = 0.0 if seg <= 0.0 else (s - self.s[i]) / seg
        a, b = self.pts[i], self.pts[i + 1]
        return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])

    def pose_at(self, s):
        x, y, z = self.point(s)
        x0, y0, _ = self.point(s - 1.5)
        x1, y1, _ = self.point(s + 1.5)
        return x, y, z, math.atan2(y1 - y0, x1 - x0)


class Lanes:
    def __init__(self, map_path):
        self.map = lanelet2.io.load(map_path, MGRSProjector(lanelet2.io.Origin(0.0, 0.0)))
        rules = lanelet2.traffic_rules.create(lanelet2.traffic_rules.Locations.Germany, lanelet2.traffic_rules.Participants.Vehicle)
        self.graph = lanelet2.routing.RoutingGraph(self.map, rules)

    @staticmethod
    def centre(ll):
        return [(p.x, p.y, p.z) for p in ll.centerline]

    def pick(self, x, y, yaw, max_dist, max_turn):
        """the lanelet under (x, y) whose direction fits yaw: (lanelet, projection) or None"""
        near = lanelet2.geometry.findNearest(self.map.laneletLayer, BasicPoint2d(x, y), 8)
        if not near:
            return None
        dmin = min(d for d, _ in near)
        if dmin > max_dist:
            return None
        cands = []
        for d, ll in near:
            if d > dmin + 1.5:
                continue
            pts = self.centre(ll)
            if len(pts) < 2:
                continue
            pr = project(pts, x, y)
            turn = abs(wrap(pr[6] - yaw))
            if turn <= max_turn:
                cands.append((turn, ll, pr))
        if not cands:
            return None
        _, ll, pr = min(cands, key=lambda c: c[0])
        return ll, pr

    def chain(self, ll, pr, length):
        """centre line from the projection point on ll to the end of the straightest chain of following lanelets, at least `length` m"""
        pts = self.centre(ll)
        _, i, _, px, py, pz, _ = pr
        out = [(px, py, pz)] + pts[i + 1:]
        total = Path(out).length
        seen = {ll.id: 1}
        cur = ll
        while total < length:
            nxt = [n for n in self.graph.following(cur, False)]
            if not nxt:
                break
            last = math.atan2(out[-1][1] - out[-2][1], out[-1][0] - out[-2][0]) if len(out) > 1 else 0.0

            def turn(n):
                c = self.centre(n)
                return abs(wrap(math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]) - last)) if len(c) > 1 else 9.0
            nxt.sort(key=lambda n: (seen.get(n.id, 0), turn(n)))      # a lanelet already used is the last choice (loops)
            cur = nxt[0]
            seen[cur.id] = seen.get(cur.id, 0) + 1
            c = self.centre(cur)
            out += c[1:] if out and math.hypot(c[0][0] - out[-1][0], c[0][1] - out[-1][1]) < 0.5 else c
            total = Path(out).length
        return Path(out)


class Follower:
    def __init__(self, msg, path, v, now):
        self.msg, self.path, self.v, self.s, self.t = msg, path, v, 0.0, now


class Assist(Node):
    def __init__(self, a):
        super().__init__("ttaw_rviz_assist")
        self.a = a
        self.lanes = Lanes(a.map)
        self.get_logger().info(f"map {a.map}: {len(self.lanes.map.laneletLayer)} lanelets; goal fallback {'off' if a.no_goal else 'on'}, "
                               f"lane-following cars {'off' if a.no_cars else 'on'}, pedestrian speed {a.ped_speed} m/s")
        self.lock = threading.Lock()
        self.followers = {}                                   # uuid bytes -> Follower
        self.pub = self.create_publisher(SimulatedObject, "/simulation/dummy_perception_publisher/object_info", RELIABLE)
        self.create_subscription(SimulatedObject, "/simulation/dummy_perception_publisher/object_info", self.on_object, RELIABLE)
        self.create_timer(0.1, self.tick)
        # goal fallback
        self.route_state = RouteState.UNKNOWN
        self.route_goal = None
        self.mode = OperationModeState.UNKNOWN
        self.create_subscription(RouteState, "/api/routing/state", lambda m: setattr(self, "route_state", m.state), LATCHED)
        self.create_subscription(Route, "/api/routing/route", self.on_route, LATCHED)
        self.create_subscription(OperationModeState, "/api/operation_mode/state", lambda m: setattr(self, "mode", m.mode), LATCHED)
        self.create_subscription(PoseStamped, "/planning/mission_planning/goal", self.on_goal, RELIABLE)
        self.cli_stop = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_stop")
        self.cli_clear = self.create_client(ClearRoute, "/api/routing/clear_route")
        self.cli_set = self.create_client(SetRoutePoints, "/api/routing/set_route_points")
        self.goal_seq = 0

    # ---- goal fallback ------------------------------------------------------------------------------------------------------------
    def on_route(self, m):
        self.route_goal = (m.data[0].goal.position.x, m.data[0].goal.position.y) if m.data else None

    def on_goal(self, msg):
        if self.a.no_goal:
            return
        self.goal_seq += 1
        threading.Thread(target=self.goal_worker, args=(self.goal_seq, msg), daemon=True).start()

    def call(self, cli, req, timeout=5.0):
        ev = threading.Event()
        fut = cli.call_async(req)
        fut.add_done_callback(lambda _: ev.set())
        return fut.result() if ev.wait(timeout) else None

    def wait_for(self, pred, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return True
            time.sleep(0.1)
        return pred()

    def goal_worker(self, seq, msg):
        gx, gy = msg.pose.position.x, msg.pose.position.y
        time.sleep(self.a.route_wait)
        if seq != self.goal_seq:
            return                                            # a newer click replaces this one
        self.wait_for(lambda: self.route_state != RouteState.CHANGING, 5.0)
        if self.route_goal is not None and math.hypot(self.route_goal[0] - gx, self.route_goal[1] - gy) < self.a.goal_tol:
            self.get_logger().info(f"goal ({gx:.1f}, {gy:.1f}): the route was set normally")
            return
        log = self.get_logger()
        log.info(f"goal ({gx:.1f}, {gy:.1f}) did not become the route (route state {self.route_state}, goal now {self.route_goal}): "
                 f"stop, clear the route, set the new one")
        if self.route_state != RouteState.UNSET:
            if self.mode == OperationModeState.AUTONOMOUS and self.cli_stop.wait_for_service(1.0):
                r = self.call(self.cli_stop, ChangeOperationMode.Request())
                log.info(f"change_to_stop: {r.status.success if r else 'no answer'} {r.status.message if r else ''}")
            if self.cli_clear.wait_for_service(1.0):
                r = self.call(self.cli_clear, ClearRoute.Request())
                log.info(f"clear_route: {r.status.success if r else 'no answer'} {r.status.message if r else ''}")
            if not self.wait_for(lambda: self.route_state == RouteState.UNSET, 4.0):
                log.warn("the route did not become UNSET within 4 s")
        if seq != self.goal_seq:
            return
        req = SetRoutePoints.Request()
        req.header = msg.header
        req.header.stamp.sec = req.header.stamp.nanosec = 0
        req.goal = msg.pose
        req.option.allow_goal_modification = False
        if not self.cli_set.wait_for_service(1.0):
            log.warn("set_route_points is not available")
            return
        r = self.call(self.cli_set, req)
        if r is None:
            log.warn("set_route_points: no answer")
        elif r.status.success:
            log.info(f"new route to ({gx:.1f}, {gy:.1f}) is set: press AUTO to drive")
        else:
            log.warn(f"the planner refused the goal ({gx:.1f}, {gy:.1f}): code {r.status.code} '{r.status.message}' "
                     f"(check that the goal is on a lane ahead of the ego and its heading follows the lane)")

    # ---- dummy objects ------------------------------------------------------------------------------------------------------------
    def label_of(self, m):
        return m.classification.label

    def on_object(self, m):
        key = bytes(m.id.uuid)
        if m.action == SimulatedObject.DELETE_ALL:
            with self.lock:
                self.followers.clear()
            return
        if m.action == SimulatedObject.DELETE:
            with self.lock:
                self.followers.pop(key, None)
            return
        if m.action != SimulatedObject.ADD or m.movement_model != SimulatedObject.STRAIGHT_LINE:
            return
        p = m.initial_state.pose_covariance.pose
        v = m.initial_state.twist_covariance.twist.linear.x
        x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        lab = self.label_of(m)
        if lab == ObjectClassification.PEDESTRIAN:
            if self.a.ped_speed > 0.0 and abs(v) < 0.1:
                out = SimulatedObject()
                out.header = m.header
                out.header.stamp = self.get_clock().now().to_msg()
                out.id, out.action, out.classification, out.shape = m.id, SimulatedObject.MODIFY, m.classification, m.shape
                out.initial_state = m.initial_state
                out.initial_state.twist_covariance.twist.linear.x = self.a.ped_speed
                out.max_velocity, out.min_velocity = max(m.max_velocity, self.a.ped_speed), m.min_velocity
                out.movement_model = SimulatedObject.STRAIGHT_LINE
                self.pub.publish(out)
                self.get_logger().info(f"pedestrian at ({x:.1f}, {y:.1f}) added with speed 0: walks at {self.a.ped_speed} m/s")
            return
        if self.a.no_cars or lab not in VEHICLES or v < 0.1:
            return
        hit = self.lanes.pick(x, y, yaw, self.a.max_dist, math.radians(100.0))
        if hit is None:
            self.get_logger().info(f"vehicle at ({x:.1f}, {y:.1f}) yaw {yaw:+.2f}: no lane within {self.a.max_dist} m in that direction, "
                                   f"it keeps the straight-line movement")
            return
        ll, pr = hit
        path = self.lanes.chain(ll, pr, max(200.0, v * 120.0))
        f = Follower(m, path, v, time.monotonic())
        with self.lock:
            self.followers[bytes(m.id.uuid)] = f
        self.get_logger().info(f"vehicle at ({x:.1f}, {y:.1f}) v={v:.1f} -> lanelet {ll.id}, follows the lane for {path.length:.0f} m")

    def tick(self):
        now = time.monotonic()
        done = []
        with self.lock:
            items = list(self.followers.items())
        for key, f in items:
            f.s += f.v * (now - f.t)
            f.t = now
            out = SimulatedObject()
            out.header.frame_id = "map"
            out.header.stamp = self.get_clock().now().to_msg()
            out.id.uuid = list(key)
            if f.s >= f.path.length - 1.0:
                out.action = SimulatedObject.DELETE
                done.append(key)
            else:
                x, y, z, yaw = f.path.pose_at(f.s)
                out.action = SimulatedObject.MODIFY
                pose = out.initial_state.pose_covariance.pose
                pose.position.x, pose.position.y, pose.position.z = x, y, z
                pose.orientation.z, pose.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
                out.initial_state.twist_covariance.twist.linear.x = f.v
                out.classification, out.shape = f.msg.classification, f.msg.shape
                out.max_velocity, out.min_velocity = f.msg.max_velocity, f.msg.min_velocity
                out.movement_model = SimulatedObject.STRAIGHT_LINE
            self.pub.publish(out)
        if done:
            with self.lock:
                for key in done:
                    self.followers.pop(key, None)
            self.get_logger().info(f"{len(done)} vehicle(s) reached the end of the road and were removed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--max-dist", type=float, default=5.0, help="a vehicle farther than this from every lane keeps the straight-line movement")
    ap.add_argument("--ped-speed", type=float, default=1.2, help="speed [m/s] of a pedestrian added with speed 0 (0 = leave it standing)")
    ap.add_argument("--no-goal", action="store_true", help="do not take over goal clicks the planner refused as reroute")
    ap.add_argument("--no-cars", action="store_true", help="do not make dummy vehicles follow the lane")
    ap.add_argument("--route-wait", type=float, default=2.5, help="seconds to wait for the normal reaction to a goal click before taking over")
    ap.add_argument("--goal-tol", type=float, default=8.0, help="a route whose goal is this close to the click counts as set by the click")
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Assist(a)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
