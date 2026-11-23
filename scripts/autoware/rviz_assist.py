#!/usr/bin/env python3
"""rviz_assist.py - make the planning simulator's RViz session useful: goal clicks, dummy cars, pedestrians, traffic, collision report.

Run inside the Autoware container (run_rviz_sim.sh does it). Eight things, each a fix for something the stock tools do not do:

1. 2D Goal Pose does nothing once a route exists.
   With a route already SET, the routing adaptor turns the click into a REROUTE request (/api/routing/change_route_points). The planner
   can refuse it ("Cannot reroute as the planner is not in lane following.") and nobody shows the answer, so the click looks ignored. Fix: 2.5 s
   after a goal click, if the route's goal is not the clicked one, the node does what the "Clear route" button plus a new goal would do:
   change_to_stop, clear_route, set_route_points(goal). The ego then waits in STOP; press AUTO. If the new route is refused too (unreachable
   goal, wrong heading) the planner's message is written to the log of this node.

2. "Add Car" drives straight on (the dummy perception publisher extrapolates a straight line from the clicked pose and heading).
   Fix: a car, truck or bus that is added with a speed above 0.1 m/s is put on the lane under the click (nearest lane whose direction is
   within 100 degrees of the drag direction, at most --max-dist away) and driven along the lane centre line at that speed, taking at every
   junction the lane that keeps going straightest and removed at the end of the road. The node re-sends the object's pose (MODIFY with the same id,
   10 Hz). Measured: at most 0.12 m off the centre line over a 180 degree turn. (The dummy publisher's PREDICTED_PATH movement model is not
   usable: an object using it disappears after 2 s.)

3. "Add Pedestrian" has the default velocity 0, so the pedestrian just stands there (and the planner waits in front of it for good).
   Fix: a pedestrian added with a speed below 0.1 m/s gets --ped-speed (default 1.2 m/s) in its drag direction. 0 keeps the stock behaviour.
   Pedestrians also walk THROUGH cars (the dummy publisher moves them on a straight line and has no collision model), so this node drives every
   pedestrian that walks (added with a speed or given --ped-speed) itself, 10 Hz, like the cars: it keeps its drag direction, does not walk up to a
   parked car or the stopped ego (it stops closing in at about 0.35 m from the body, never into it), slides around the side of the vehicle in its
   way and walks on in its direction. Only the vehicle poses at that moment count: a car or the ego that drives INTO a pedestrian is not
   predicted (the cars brake for pedestrians, the ego's planner has to). A pedestrian that no heading frees waits; one is removed after 300 m.
   Rules and tests: ped_walk.py, test_ped_walk.py. Pedestrians added BEFORE this node started are not known to it (they keep the straight line).
   --no-ped-avoid restores the old behaviour.

4. Traffic: --traffic N (default 10) dummy cars roam the map on their own. They start on random lanes (not near the ego), take a random lane at
   every junction, drive at 4 to 8 m/s, and when one reaches the end of its route or is stuck for --stuck-timeout seconds (default 10) it is replaced by a new one elsewhere.
   Every lane-following car (traffic and "Add Car") keeps its distance like a human driver (IDM: it brakes for the car, the ego, the pedestrian
   or any other object on its path and for objects about to cross it) so the dummy cars do not drive through each other, through the ego or
   through pedestrians. Not covered: right of way at junctions (two cars may block each other; the stuck rule resolves it), lane changes, overtaking.
   When the ego is moved by a 2D Pose Estimate, the traffic cars within 15 m of its new position are replaced. "Delete All Objects" also removes
   the traffic and it stays away; bring it back with
     ros2 topic pub --once /ttaw/traffic/count std_msgs/msg/Int32 '{data: 10}'     (0 removes it again)

5. Collision report. The simulator has no collision model: the ego drives through whatever the planner does not avoid and nothing says so.
   The node compares the ego footprint (3.79 m ahead of base_link, 1.1 m behind, half width 0.95 m) with every object of
   /perception/object_recognition/objects at 10 Hz; on an overlap it logs "COLLISION" once per object, and publishes a red box and a text on
   /ttaw/collision/markers (shown in RViz as the display "TT collision" when run_rviz_sim.sh started RViz; it stays for 3 s). The ego is not stopped.

6. "Initialize with GNSS" breaks the localization. The planning simulator has no GNSS ("GNSS is not supported." from pose_initializer), but the
   failed request leaves the localization UNINITIALIZED and the whole stack back in Initializing until a 2D Pose Estimate is given. Fix: when
   the localization falls from INITIALIZED/INITIALIZING to UNINITIALIZED, the node initializes it again at the last pose the ego had while it
   was initialized (what a working GNSS would give in the simulator) and, if a route existed a moment before, sets the same goal again. At
   most 2 recoveries per minute. The mode is not touched: press AUTO again.

7. RViz "Reset" makes the map vanish. The map topics (/map/vector_map_marker, /map/pointcloud_map) are published once; Reset clears the
   displays and nothing sends the map again. The node republishes both on /ttaw/map/... (--map-relay, --pcd-relay), and
   run_rviz_sim.sh points the two map displays of RViz at those topics (patch_rviz_config.py), so the map is back within a few seconds (the 28 MB point cloud: --pcd-relay, 6 s).

8. RViz "Reset" starts the scene over. RViz itself only clears its displays: the car, the planner's route lanes and the dummy cars stayed.
   The trigger is the file /ttaw_logs/rviz_reset.trigger (--reset-file): rviz_reset_watch.py on the host touches it when the Reset button of the RViz
   window is clicked (run_rviz_sim.sh starts it), and the topic /ttaw/reset (std_msgs/Empty) does the same by hand:
     ros2 topic pub --once /ttaw/reset std_msgs/msg/Empty '{}'
   The node does: change_to_stop when the mode is AUTONOMOUS; PARK THE EGO far off the map (--park, default 0 0 0 0, through
   /api/localization/initialize: the simulator cannot un-initialize, and with the car away the planner's lane markers and the dummy cars, which are
   only published around the ego, disappear from RViz; --reset-ego start puts it back at the start pose instead: the last 2D Pose Estimate, else the
   first initialized pose, or --home "x y z yaw"); clear_route and wait for UNSET; publish an EMPTY route on /planning/mission_planning/route (the
   Diffusion Planner node keeps its last route after clear_route, goes on drawing its route lanes and planning along it, until a new route arrives);
   remove every dummy car and pedestrian (Delete All Objects). A goal click that was still being worked on is dropped. The mode stays STOP. The next
   2D Pose Estimate puts the car back, starts the traffic again and becomes the start pose; then set a goal and press AUTO. --no-reset turns it off.

  python3 /ttaw_scripts/rviz_assist.py [--traffic 10] [--stuck-timeout 10] [--seed N] [--ped-speed 1.2] [--no-ped-avoid] [--no-goal] [--no-cars] [--no-collision] [--no-loc-recover]
                                       [--map-relay 3.0] [--pcd-relay 6.0] [--map FILE] [--max-dist 5.0] [--route-wait 2.5]
                                       [--no-reset] [--reset-ego park|start] [--park "x y z yaw"] [--home "x y z yaw"] [--reset-file /ttaw_logs/rviz_reset.trigger]
"""
import argparse
import bisect
import collections
import math
import os
import random
import signal
import threading
import time

import lanelet2
import rclpy
from autoware_adapi_v1_msgs.msg import LocalizationInitializationState, OperationModeState, Route, RouteState
from autoware_adapi_v1_msgs.srv import ChangeOperationMode, ClearRoute, InitializeLocalization, SetRoutePoints
from autoware_lanelet2_extension_python.projection import MGRSProjector
from autoware_perception_msgs.msg import ObjectClassification, PredictedObjects, Shape
from autoware_planning_msgs.msg import LaneletRoute
from autoware_simulation_msgs.msg import SimulatedObject
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from lanelet2.core import BasicPoint2d
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Empty, Int32
from visualization_msgs.msg import Marker, MarkerArray

from ped_walk import Watchdog, ped_heading                            # next to this file (the script directory is on sys.path)

DEFAULT_MAP = "/root/autoware_data/maps/sample-map-planning/lanelet2_map.osm"
VEHICLES = (ObjectClassification.CAR, ObjectClassification.TRUCK, ObjectClassification.BUS, ObjectClassification.TRAILER)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=20)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
EGO_FRONT, EGO_REAR, EGO_HALF_W = 3.79, 1.1, 0.95          # sample_vehicle, base_link = rear axle
CAR_DIMS = (4.0, 1.8, 1.8)
IDM_A, IDM_B, IDM_T, IDM_S0 = 2.0, 3.0, 1.2, 2.0           # IDM: max acceleration, comfortable braking, time headway, standstill gap
LOOK = 70.0                                                # m ahead on the own path that are searched for obstacles
PED_MAX_WALK = 300.0                                       # m: a walking pedestrian is removed after this distance (the map is smaller)
LOC = LocalizationInitializationState
LABEL_NAMES = {ObjectClassification.CAR: "car", ObjectClassification.TRUCK: "truck", ObjectClassification.BUS: "bus",
               ObjectClassification.PEDESTRIAN: "pedestrian", ObjectClassification.MOTORCYCLE: "motorcycle",
               ObjectClassification.BICYCLE: "bicycle", ObjectClassification.TRAILER: "trailer"}


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rect(x, y, yaw, front, rear, hw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in ((front, hw), (front, -hw), (-rear, -hw), (-rear, hw))]


def sat_gap(P, Q):
    """separating-axis gap of two convex polygons: > 0 apart (lower bound of the distance), <= 0 overlapping (penetration depth)"""
    best = -1e9
    for poly in (P, Q):
        for i in range(len(poly)):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % len(poly)]
            nx, ny = y1 - y0, -(x1 - x0)
            n = math.hypot(nx, ny)
            if n == 0.0:
                continue
            nx, ny = nx / n, ny / n
            p = [px * nx + py * ny for px, py in P]
            q = [px * nx + py * ny for px, py in Q]
            best = max(best, max(min(q) - max(p), min(p) - max(q)))
    return best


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

    def project_near(self, x, y, s_lo, s_hi):
        """closest point to (x, y) on the part of the path between arc lengths s_lo and s_hi: (s, lateral distance, tangent yaw) or None"""
        n = len(self.pts)
        if n < 2:
            return None
        i0 = max(bisect.bisect_right(self.s, s_lo) - 1, 0)
        i1 = min(bisect.bisect_right(self.s, s_hi), n - 2)
        best = None
        for i in range(i0, i1 + 1):
            (x0, y0, _), (x1, y1, _) = self.pts[i], self.pts[i + 1]
            dx, dy = x1 - x0, y1 - y0
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 == 0.0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
            d = math.hypot(x - x0 - t * dx, y - y0 - t * dy)
            if best is None or d < best[1]:
                best = (self.s[i] + t * math.sqrt(L2), d, math.atan2(dy, dx))
        return best


class Lanes:
    def __init__(self, map_path):
        self.map = lanelet2.io.load(map_path, MGRSProjector(lanelet2.io.Origin(0.0, 0.0)))
        self.rules = lanelet2.traffic_rules.create(lanelet2.traffic_rules.Locations.Germany, lanelet2.traffic_rules.Participants.Vehicle)
        self.graph = lanelet2.routing.RoutingGraph(self.map, self.rules)
        self.roads = [ll for ll in self.map.laneletLayer if self.rules.canPass(ll) and len(ll.centerline) >= 2]

    @staticmethod
    def centre(ll):
        return [(p.x, p.y, p.z) for p in ll.centerline]

    def pick(self, x, y, yaw, max_dist, max_turn):
        """the lanelet under (x, y) whose direction fits yaw: (lanelet, projection) or None"""
        near = [(d, ll) for d, ll in lanelet2.geometry.findNearest(self.map.laneletLayer, BasicPoint2d(x, y), 8) if self.rules.canPass(ll)]
        if not near:                                          # crosswalks, walkways and shoulders are not roads for a car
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

    def chain(self, ll, pr, length, rng=None):
        """centre line from the projection point on ll along following lanelets until it is `length` m long or the road ends.
        At a junction: the straightest lane (rng None) or a random one (rng = a random.Random); a lanelet used before is the last choice."""
        pts = self.centre(ll)
        _, i, _, px, py, pz, _ = pr
        out = [(px, py, pz)] + pts[i + 1:]
        total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(out, out[1:]))
        seen = {ll.id: 1}
        cur = ll
        while total < length:
            nxt = list(self.graph.following(cur, False))
            if not nxt:
                break
            last = math.atan2(out[-1][1] - out[-2][1], out[-1][0] - out[-2][0]) if len(out) > 1 else 0.0

            def turn(n):
                c = self.centre(n)
                return abs(wrap(math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]) - last)) if len(c) > 1 else 9.0
            fewest = min(seen.get(n.id, 0) for n in nxt)
            nxt = [n for n in nxt if seen.get(n.id, 0) == fewest]
            cur = rng.choice(nxt) if rng is not None else min(nxt, key=turn)
            seen[cur.id] = seen.get(cur.id, 0) + 1
            c = self.centre(cur)
            if len(c) < 2:
                break
            if math.hypot(c[0][0] - out[-1][0], c[0][1] - out[-1][1]) < 0.5:
                c = c[1:]
            prev = out[-1]
            for q in c:
                total += math.hypot(q[0] - prev[0], q[1] - prev[1])
                prev = q
            out += c
        return Path(out)


class Agent:
    """something a car must not hit: centre pose, footprint, speed along its heading"""
    __slots__ = ("key", "x", "y", "yaw", "length", "width", "v", "label")

    def __init__(self, key, x, y, yaw, length, width, v, label):
        self.key, self.x, self.y, self.yaw, self.length, self.width, self.v, self.label = key, x, y, yaw, length, width, v, label


class Follower:
    """a dummy vehicle driven along a lane path; kind 'user' (added in RViz) or 'traffic' (spawned here)"""

    def __init__(self, key, kind, msg, path, v0, v, now):
        self.key, self.kind, self.msg, self.path = key, kind, msg, path
        self.v0, self.v, self.s, self.t = v0, v, 0.0, now
        self.length, self.width = msg.shape.dimensions.x or CAR_DIMS[0], msg.shape.dimensions.y or CAR_DIMS[1]
        self.stuck_since = None


class Walker:
    """a dummy pedestrian that walks at its goal heading and goes around vehicles (ped_walk.py); added in RViz"""

    def __init__(self, key, msg, x, y, z, yaw, v0, now):
        self.key, self.msg = key, msg
        self.x, self.y, self.z = x, y, z
        self.goal_yaw, self.yaw, self.v0 = yaw, yaw, v0
        d = msg.shape.dimensions
        self.r = min(0.5, max(0.2, 0.5 * max(d.x, d.y)))      # body radius from the shape RViz sent (0.6 x 0.6 gives 0.3)
        self.side = None                                      # +1 / -1 while it goes around something, see ped_heading
        self.moved = 0.0
        self.t = now
        self.waiting = False
        self.dog = Watchdog(x, y, now)                        # no headway for a while: walk back out, later give up


def idm(v, v0, gap, v_lead):
    free = 1.0 - (v / v0) ** 4 if v0 > 0.1 else 0.0
    if gap is None:
        a = IDM_A * free
    else:
        s_star = IDM_S0 + max(0.0, v * IDM_T + v * (v - v_lead) / (2.0 * math.sqrt(IDM_A * IDM_B)))
        a = IDM_A * (free - (s_star / max(gap, 0.1)) ** 2)
    return max(-8.0, min(IDM_A, a))


class Assist(Node):
    def __init__(self, a):
        super().__init__("ttaw_rviz_assist")
        self.a = a
        self.seed = a.seed if a.seed is not None else random.randrange(1, 10 ** 6)
        self.rng = random.Random(self.seed)
        self.lanes = Lanes(a.map)
        self.get_logger().info(
            f"map {a.map}: {len(self.lanes.map.laneletLayer)} lanelets ({len(self.lanes.roads)} drivable); goal fallback {'off' if a.no_goal else 'on'}, "
            f"lane-following cars {'off' if a.no_cars else 'on'}, pedestrian speed {a.ped_speed} m/s, traffic {a.traffic} cars (seed {self.seed}), "
            f"collision report {'off' if a.no_collision else 'on'}")
        self.lock = threading.Lock()
        self.followers = {}                                   # uuid bytes -> Follower
        self.walkers = {}                                     # uuid bytes -> Walker (pedestrians added in RViz, driven here)
        self.spawned = collections.deque(maxlen=500)          # ids of the traffic cars this node added (their ADD comes back on the topic)
        self.traffic_target = 0 if a.no_cars else a.traffic
        self.t_start = time.monotonic()
        self.t_spawn = 0.0
        self.pub = self.create_publisher(SimulatedObject, "/simulation/dummy_perception_publisher/object_info", RELIABLE)
        self.create_subscription(SimulatedObject, "/simulation/dummy_perception_publisher/object_info", self.on_object, RELIABLE)
        self.create_subscription(Int32, "/ttaw/traffic/count", self.on_count, RELIABLE)
        self.create_timer(0.1, self.tick)
        # what is around
        self.ego = None                                       # (x, y, yaw, v)
        self.ego_prev = None
        self.replace_ego_t = None                             # when the traffic near the ego is to be replaced (after a localization initialization)
        self.perc = []                                        # Agents from /perception/object_recognition/objects
        self.perc_t = 0.0
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_ego, 10)
        self.create_subscription(PredictedObjects, "/perception/object_recognition/objects", self.on_perception, qos_profile_sensor_data)
        # collision report
        self.mpub = self.create_publisher(MarkerArray, "/ttaw/collision/markers", RELIABLE)
        self.hits = {}                                        # object key -> last time it overlapped the ego
        self.n_collisions = 0
        self.last_hit = None                                  # (monotonic time, text)
        self.marker_on = False
        # goal fallback
        self.route_state = RouteState.UNKNOWN
        self.route_goal = None
        self.mode = OperationModeState.UNKNOWN
        self.route_goal_pose = None                           # geometry_msgs/Pose of the last route's goal
        self.route_left_set_t = None                          # last time the route state left SET/CHANGING
        self.create_subscription(RouteState, "/api/routing/state", self.on_route_state, LATCHED)
        self.create_subscription(Route, "/api/routing/route", self.on_route, LATCHED)
        self.create_subscription(OperationModeState, "/api/operation_mode/state", lambda m: setattr(self, "mode", m.mode), LATCHED)
        self.create_subscription(PoseStamped, "/planning/mission_planning/goal", self.on_goal, RELIABLE)
        self.cli_stop = self.create_client(ChangeOperationMode, "/api/operation_mode/change_to_stop")
        self.cli_clear = self.create_client(ClearRoute, "/api/routing/clear_route")
        self.cli_set = self.create_client(SetRoutePoints, "/api/routing/set_route_points")
        self.goal_seq = 0
        # localization recovery
        self.loc_state = LOC.UNKNOWN
        self.good_pose = None                                 # last ego pose (x, y, z, qx, qy, qz, qw) while the localization was INITIALIZED
        self.loc_recoveries = []
        self.create_subscription(LocalizationInitializationState, "/api/localization/initialization_state", self.on_loc, LATCHED)
        self.cli_init = self.create_client(InitializeLocalization, "/api/localization/initialize")
        # reset (RViz's Reset button, docstring item 8)
        self.home = self.parse_home(a.home) if a.home else None   # start pose (x, y, z, qx, qy, qz, qw)
        self.reset_lock = threading.Lock()                    # held while a reset runs
        self.park = self.parse_home(a.park)                   # where a reset parks the ego (off the map)
        self.parked = False                                   # the ego was parked by a reset and no 2D Pose Estimate has put it back yet
        self.traffic_pending = False                          # a reset removed the traffic: it comes back with the next 2D Pose Estimate
        self.traffic_restore = 0
        self.pub_route = self.create_publisher(LaneletRoute, "/planning/mission_planning/route", LATCHED)
        self.reset_file_mtime = self.reset_mtime()            # a trigger file that is already there is old news
        if not a.no_reset:
            self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_initialpose, RELIABLE)
            self.create_subscription(Empty, "/ttaw/reset", lambda _m: self.start_reset("topic /ttaw/reset"), RELIABLE)
            self.create_timer(0.5, self.poll_reset_file)
        # map relay (RViz Reset clears the latched map displays; see the docstring)
        self.map_msgs, self.map_pubs = {}, {}
        self.relay_cg = MutuallyExclusiveCallbackGroup()
        for topic, typ in (("/map/vector_map_marker", MarkerArray), ("/map/pointcloud_map", PointCloud2)):
            self.map_pubs[topic] = self.create_publisher(typ, "/ttaw" + topic, LATCHED)
            self.create_subscription(typ, topic, lambda m, t=topic: self.on_map(t, m), LATCHED, callback_group=self.relay_cg)
        # the point cloud map is 28 MB: it is republished less often than the lanelet markers
        self.relay_every = {"/map/vector_map_marker": a.map_relay, "/map/pointcloud_map": a.pcd_relay}
        self.relay_last = {}
        self.create_timer(1.0, self.relay_map, callback_group=self.relay_cg)

    # ---- map relay ----------------------------------------------------------------------------------------------------------------
    def on_map(self, topic, m):
        first = topic not in self.map_msgs
        self.map_msgs[topic] = m
        if first:
            size = len(m.data) if hasattr(m, "data") else len(m.markers)
            self.get_logger().info(f"map relay: got {topic} ({size} {'bytes' if hasattr(m, 'data') else 'markers'}), republished on /ttaw{topic} every {self.relay_every[topic]} s (0 = once)")
            self.map_pubs[topic].publish(m)

    def relay_map(self):
        now = time.monotonic()
        for topic, m in list(self.map_msgs.items()):
            every = self.relay_every[topic]
            if every > 0.0 and now - self.relay_last.get(topic, 0.0) >= every - 0.5:
                self.relay_last[topic] = now
                self.map_pubs[topic].publish(m)

    # ---- localization recovery ----------------------------------------------------------------------------------------------------
    def on_loc(self, m):
        prev, self.loc_state = self.loc_state, m.state
        if m.state == LOC.INITIALIZED and prev != LOC.INITIALIZED:
            self.replace_ego_t = time.monotonic() + 0.5       # traffic that stands where the ego now is is replaced (after the odometry moved)
        if self.a.no_loc_recover or m.state != LOC.UNINITIALIZED or prev not in (LOC.INITIALIZED, LOC.INITIALIZING) or self.good_pose is None:
            return
        if self.reset_lock.locked():
            return                                            # the reset initializes the localization itself
        now = time.monotonic()
        self.loc_recoveries = [t for t in self.loc_recoveries if now - t < 60.0]
        if len(self.loc_recoveries) >= 2:
            self.get_logger().warn("the localization fell to UNINITIALIZED again (2 recoveries in the last minute already): give a 2D Pose Estimate")
            return
        self.loc_recoveries.append(now)
        # was there a route? (the state may already be UNSET when the fall is seen: the route was cleared together with it)
        had_route = self.route_state in (RouteState.SET, RouteState.CHANGING) or (self.route_left_set_t is not None and now - self.route_left_set_t < 10.0)
        threading.Thread(target=self.recover_worker, args=(self.route_goal_pose if had_route else None,), daemon=True).start()

    @staticmethod
    def init_request(pose):
        """InitializeLocalization request for pose = (x, y, z, qx, qy, qz, qw) in the map frame, the covariance of a 2D Pose Estimate"""
        x, y, z, qx, qy, qz, qw = pose
        ps = PoseWithCovarianceStamped()
        ps.header.frame_id = "map"
        ps.pose.pose.position.x, ps.pose.pose.position.y, ps.pose.pose.position.z = x, y, z
        ps.pose.pose.orientation.x, ps.pose.pose.orientation.y, ps.pose.pose.orientation.z, ps.pose.pose.orientation.w = qx, qy, qz, qw
        cov = [0.0] * 36
        for i, v in ((0, 0.25), (7, 0.25), (14, 0.01), (21, 0.01), (28, 0.01), (35, 0.0685)):
            cov[i] = v
        ps.pose.covariance = cov
        req = InitializeLocalization.Request()
        req.pose = [ps]
        return req

    def recover_worker(self, goal):
        log = self.get_logger()
        time.sleep(1.0)                                       # let the failed request finish; the user may also have clicked a pose already
        if self.loc_state != LOC.UNINITIALIZED:
            return
        x, y = self.good_pose[0], self.good_pose[1]
        req = self.init_request(self.good_pose)
        if not self.cli_init.wait_for_service(2.0):
            log.warn("/api/localization/initialize is not available")
            return
        r = self.call(self.cli_init, req, 10.0)
        if r is None or not r.status.success:
            log.warn(f"the localization fell to UNINITIALIZED and re-initializing it at ({x:.1f}, {y:.1f}) failed: "
                     f"{r.status.message if r else 'no answer'}; give a 2D Pose Estimate")
            return
        log.info(f"the localization fell to UNINITIALIZED (\"Initialize with GNSS\" is not supported here): initialized again at the last pose ({x:.1f}, {y:.1f})")
        if goal is None or not self.wait_for(lambda: self.loc_state == LOC.INITIALIZED, 8.0):
            return
        self.wait_for(lambda: self.route_state == RouteState.UNSET, 3.0)
        if self.route_state == RouteState.SET:
            return                                            # the route survived
        req2 = SetRoutePoints.Request()
        req2.header.frame_id = "map"
        req2.goal = goal
        req2.option.allow_goal_modification = False
        r2 = self.call(self.cli_set, req2) if self.cli_set.wait_for_service(1.0) else None
        log.info(f"the previous route was set again: {r2.status.success if r2 else 'no answer'} {r2.status.message if r2 else ''} (press AUTO to drive)")

    # ---- reset (RViz's Reset button) ------------------------------------------------------------------------------------------------
    @staticmethod
    def parse_home(text):
        """'x y z yaw' (map frame, yaw in radians) -> (x, y, z, qx, qy, qz, qw)"""
        x, y, z, yaw = (float(v) for v in text.replace(",", " ").split())
        return (x, y, z, 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))

    def on_initialpose(self, m):
        """every 2D Pose Estimate (the raw click, then the lane-snapped one of snap_initialpose.py) is the new start pose: the last one wins.
        It also puts the car back after a reset parked it, and the traffic starts again"""
        self.parked = False
        if self.traffic_pending:
            self.traffic_pending = False
            self.traffic_target = self.traffic_restore
            if self.traffic_target:
                self.get_logger().info(f"reset: the car is placed again, the traffic starts again ({self.traffic_target} cars)")
        if self.a.home:
            return
        p = m.pose.pose
        self.home = (p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)

    def reset_mtime(self):
        try:
            return os.stat(self.a.reset_file).st_mtime_ns
        except OSError:
            return None

    def poll_reset_file(self):
        t = self.reset_mtime()
        if t != self.reset_file_mtime:
            self.reset_file_mtime = t
            if t is not None:
                self.start_reset("click on RViz Reset")

    def start_reset(self, why):
        if self.a.no_reset:
            return
        if not self.reset_lock.acquire(blocking=False):
            self.get_logger().info(f"reset ({why}): one is running already")
            return
        self.goal_seq += 1                                    # a goal click that still waits for its route is dropped
        threading.Thread(target=self.reset_worker, args=(why,), daemon=True).start()

    def reset_worker(self, why):
        log = self.get_logger()
        try:
            t0 = time.monotonic()
            park = self.a.reset_ego == "park"
            log.info(f"RESET ({why}): the scene starts over: route and goal cleared, every dummy car and pedestrian removed, the ego "
                     f"{'parked off the map (a 2D Pose Estimate puts it back)' if park else 'back at its start pose'}")
            if self.mode == OperationModeState.AUTONOMOUS and self.cli_stop.wait_for_service(1.0):
                r = self.call(self.cli_stop, ChangeOperationMode.Request())
                log.info(f"reset: change_to_stop: {r.status.success if r else 'no answer'} {r.status.message if r else ''}")
                self.wait_for(lambda: self.mode != OperationModeState.AUTONOMOUS, 3.0)
            pose_ok = self.reset_pose()
            route_ok = self.reset_route()
            self.reset_objects()
            e = self.ego
            log.info(f"RESET done in {time.monotonic() - t0:.1f} s: ego {'at the target pose' if pose_ok else 'NOT moved' if pose_ok is False else 'left where it is (no start pose known)'}"
                     f"{f' ({e[0]:.1f}, {e[1]:.1f}, {e[3]:.1f} m/s)' if e else ''}, route {'cleared' if route_ok else 'NOT cleared'} (state {self.route_state}), "
                     f"dummy objects removed; set a goal and press AUTO to drive")
        except Exception as exc:                              # a thread dies silently otherwise
            log.error(f"reset failed: {exc!r}")
        finally:
            self.reset_lock.release()

    def reset_pose(self):
        """initialize the localization at the park pose (--reset-ego park) or the start pose (start) -> True (the ego is there), False (failed), None (no start pose known)"""
        log = self.get_logger()
        park = self.a.reset_ego == "park"
        target = self.park if park else self.home             # read once: a 2D Pose Estimate that arrives now must not split the pose and the check
        if target is None:
            log.warn("reset: no start pose known (give a 2D Pose Estimate once): the ego stays where it is")
            return None
        x, y = target[0], target[1]
        if not self.cli_init.wait_for_service(2.0):
            log.warn("reset: /api/localization/initialize is not available")
            return False
        self.parked = park                                    # before the call: the fallback start pose must not take the parking spot
        r = self.call(self.cli_init, self.init_request(target), 10.0)
        if r is None or not r.status.success:
            self.parked = False
            log.warn(f"reset: initializing the localization at ({x:.1f}, {y:.1f}) failed: {r.status.message if r else 'no answer'}")
            return False
        ok = self.wait_for(lambda: self.loc_state == LOC.INITIALIZED and self.ego is not None
                           and math.hypot(self.ego[0] - x, self.ego[1] - y) < 2.0 and abs(self.ego[3]) < 0.5, 8.0)
        if not ok:
            log.warn(f"reset: the ego is not at ({x:.1f}, {y:.1f}) 8 s after the initialization (ego {self.ego}, localization {self.loc_state})")
        if not park:
            self.replace_ego_t = time.monotonic() + 0.5       # traffic that stands at the start pose is replaced
        return ok

    def reset_route(self):
        """clear the route (the goal goes with it) and make the Diffusion Planner forget it -> True when the route state is UNSET"""
        log = self.get_logger()
        if self.route_state != RouteState.UNSET:
            if self.cli_clear.wait_for_service(1.0):
                end = time.monotonic() + 6.0
                while True:                                   # the routing node refuses until it has seen STOP and a stopped vehicle
                    r = self.call(self.cli_clear, ClearRoute.Request())
                    ok = r is not None and r.status.success
                    log.info(f"reset: clear_route: {r.status.success if r else 'no answer'} {r.status.message if r else ''}")
                    if ok or time.monotonic() > end:
                        break
                    time.sleep(0.5)
            else:
                log.warn("reset: /api/routing/clear_route is not available")
        ok = self.wait_for(lambda: self.route_state == RouteState.UNSET, 4.0)
        if ok:
            # The Diffusion Planner node replaces its route only when a new one arrives: after clear_route it still draws its route lanes
            # (debug/route_marker, 10 Hz) and plans along the old route. An empty route makes it forget (checked live: 20 markers -> 0).
            m = LaneletRoute()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            self.pub_route.publish(m)
            self.route_goal = self.route_goal_pose = self.route_left_set_t = None
        return ok

    def reset_objects(self):
        """remove every dummy object like the Delete All Objects button; the traffic starts again with the next 2D Pose Estimate (start mode: at once)"""
        if not self.traffic_pending:
            self.traffic_restore = self.traffic_target        # a second reset must not forget the target while the traffic is waiting
        m = SimulatedObject()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.action = SimulatedObject.DELETE_ALL
        self.pub.publish(m)
        time.sleep(0.5)                                       # on_object sees it and sets the traffic target to 0
        if self.a.reset_ego == "start":
            self.traffic_pending = False
            self.traffic_target = self.traffic_restore
        else:
            self.traffic_pending = True

    # ---- goal fallback ------------------------------------------------------------------------------------------------------------
    def on_route(self, m):
        self.route_goal = (m.data[0].goal.position.x, m.data[0].goal.position.y) if m.data else None
        if m.data:
            self.route_goal_pose = m.data[0].goal

    def on_route_state(self, m):
        if self.route_state in (RouteState.SET, RouteState.CHANGING) and m.state not in (RouteState.SET, RouteState.CHANGING):
            self.route_left_set_t = time.monotonic()
        self.route_state = m.state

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
                # the routing node refuses clear_route ("cannot be cleared while it is in use") until it has seen the STOP mode and a stopped vehicle
                self.wait_for(lambda: self.mode != OperationModeState.AUTONOMOUS, 3.0)
            if self.cli_clear.wait_for_service(1.0):
                end = time.monotonic() + 4.0
                while True:
                    r = self.call(self.cli_clear, ClearRoute.Request())
                    ok = r is not None and r.status.success
                    log.info(f"clear_route: {r.status.success if r else 'no answer'} {r.status.message if r else ''}")
                    if ok or time.monotonic() > end or seq != self.goal_seq:
                        break
                    time.sleep(0.5)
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

    # ---- what is around -----------------------------------------------------------------------------------------------------------
    def on_ego(self, m):
        p = m.pose.pose
        self.ego = (p.position.x, p.position.y, yaw_of(p.orientation), m.twist.twist.linear.x)
        if self.loc_state == LOC.INITIALIZED:
            self.good_pose = (p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
            if self.home is None and not self.a.no_reset and not self.parked:     # no 2D Pose Estimate seen by this node (initialized by the API, or the node started later)
                self.home = self.good_pose
                self.get_logger().info(f"reset: start pose = the ego pose now ({p.position.x:.1f}, {p.position.y:.1f}), the first one seen while initialized")

    def on_perception(self, m):
        out = []
        for o in m.objects:
            p = o.kinematics.initial_pose_with_covariance.pose
            lab = max(o.classification, key=lambda c: c.probability).label if o.classification else ObjectClassification.UNKNOWN
            d = o.shape.dimensions
            if o.shape.type == Shape.BOUNDING_BOX:
                length, width = max(d.x, 0.3), max(d.y, 0.3)
            else:
                length = width = max(d.x, 0.3)
            out.append(Agent(bytes(o.object_id.uuid).hex()[:8], p.position.x, p.position.y, yaw_of(p.orientation), length, width,
                             o.kinematics.initial_twist_with_covariance.twist.linear.x, lab))
        self.perc, self.perc_t = out, time.monotonic()

    def ego_agent(self):
        if self.ego is None:
            return None
        x, y, yaw, v = self.ego
        c = (EGO_FRONT - EGO_REAR) / 2.0
        return Agent("ego", x + c * math.cos(yaw), y + c * math.sin(yaw), yaw, EGO_FRONT + EGO_REAR, 2.0 * EGO_HALF_W, v, -1)

    def follower_agent(self, f):
        x, y, _, yaw = f.path.pose_at(f.s)
        return Agent(f.key.hex()[:8] + "-own", x, y, yaw, f.length, f.width, f.v, ObjectClassification.CAR)

    def all_agents(self):
        ag = list(self.perc) if time.monotonic() - self.perc_t < 1.0 else []
        e = self.ego_agent()
        if e is not None:
            ag.append(e)
        with self.lock:
            ag += [self.follower_agent(f) for f in self.followers.values()]
        return ag

    # ---- dummy objects ------------------------------------------------------------------------------------------------------------
    def on_count(self, m):
        if self.a.no_cars:
            return
        self.traffic_target = max(0, int(m.data))
        self.get_logger().info(f"traffic target set to {self.traffic_target} cars")
        if self.traffic_target == 0:
            self.remove_traffic("traffic count 0")

    def remove_traffic(self, why):
        with self.lock:
            keys = [k for k, f in self.followers.items() if f.kind == "traffic"]
            for k in keys:
                self.followers.pop(k, None)
        for k in keys:
            self.send_delete(k)
        if keys:
            self.get_logger().info(f"removed {len(keys)} traffic car(s): {why}")

    def shutdown_cleanup(self):
        """the dummy publisher keeps moving an object in a straight line when nobody updates it: remove the cars this node drives"""
        with self.lock:
            keys = list(self.followers) + list(self.walkers)
            self.followers.clear()
            self.walkers.clear()
        for k in keys:
            self.send_delete(k)
        time.sleep(0.3)
        if keys:
            self.get_logger().info(f"stopping: removed {len(keys)} car(s) and pedestrian(s) this node was driving")

    def send_delete(self, key):
        out = SimulatedObject()
        out.header.frame_id = "map"
        out.header.stamp = self.get_clock().now().to_msg()
        out.id.uuid = list(key)
        out.action = SimulatedObject.DELETE
        self.pub.publish(out)

    def on_object(self, m):
        key = bytes(m.id.uuid)
        if m.action == SimulatedObject.DELETE_ALL:
            with self.lock:
                self.followers.clear()
                self.walkers.clear()
            if self.reset_lock.locked():
                self.get_logger().info("reset: every dummy object is removed")
            elif self.traffic_target:
                self.get_logger().info("Delete All Objects: the traffic is gone and stays away (ros2 topic pub --once /ttaw/traffic/count "
                                       "std_msgs/msg/Int32 '{data: 10}' brings it back)")
            self.traffic_target = 0
            return
        if m.action == SimulatedObject.DELETE:
            with self.lock:
                self.followers.pop(key, None)
                self.walkers.pop(key, None)
            return
        if m.action != SimulatedObject.ADD or m.movement_model != SimulatedObject.STRAIGHT_LINE:
            return
        with self.lock:
            if key in self.followers or key in self.spawned:
                return                                        # our own traffic car
        p = m.initial_state.pose_covariance.pose
        v = m.initial_state.twist_covariance.twist.linear.x
        x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        lab = m.classification.label
        if lab == ObjectClassification.PEDESTRIAN and not self.a.no_ped_avoid:
            speed = self.a.ped_speed if abs(v) < 0.1 else v
            if speed < 0.1:
                return                                        # --ped-speed 0 (or a backwards speed): the stock straight-line object
            if not (math.isfinite(speed) and math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
                return
            w = Walker(key, m, x, y, p.position.z, yaw, speed, time.monotonic())
            with self.lock:
                if key in self.walkers:
                    return                                    # an ADD that arrives twice
                self.walkers[key] = w
            self.get_logger().info(f"pedestrian at ({x:.1f}, {y:.1f}) added: walks at {speed:g} m/s and goes around vehicles")
            return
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
        f = Follower(key, "user", m, path, v, v, time.monotonic())
        with self.lock:
            self.followers[key] = f
        self.get_logger().info(f"vehicle at ({x:.1f}, {y:.1f}) v={v:.1f} -> lanelet {ll.id}, follows the lane for {path.length:.0f} m")

    # ---- traffic ------------------------------------------------------------------------------------------------------------------
    def clear_at(self, x, y, others):
        e = self.ego
        if e is not None and math.hypot(e[0] - x, e[1] - y) < 25.0:
            return False
        return all(math.hypot(a.x - x, a.y - y) > 12.0 for a in others)

    def spawn_traffic(self):
        others = self.all_agents()
        for _ in range(30):
            ll = self.rng.choice(self.lanes.roads)
            pts = self.lanes.centre(ll)
            total = Path(pts).length
            if total < 6.0:
                continue
            pr = project(pts, *self.point_on(pts, self.rng.uniform(0.0, total * 0.7)))
            x, y, yaw = pr[3], pr[4], pr[6]
            if not self.clear_at(x, y, others):
                continue
            # a random walk over the lanes often ends in a dead end: of a few walks keep the longest, so the cars do not vanish at once
            path = max((self.lanes.chain(ll, pr, 1500.0, self.rng) for _ in range(6)), key=lambda p: p.length)
            if path.length < 150.0:
                continue
            v0 = self.rng.uniform(4.0, 8.0)
            m = SimulatedObject()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            key = bytes(self.rng.getrandbits(8) for _ in range(16))
            m.id.uuid = list(key)
            m.action = SimulatedObject.ADD
            m.movement_model = SimulatedObject.STRAIGHT_LINE
            x0, y0, z0, yaw0 = path.pose_at(0.0)
            pose = m.initial_state.pose_covariance.pose
            pose.position.x, pose.position.y, pose.position.z = x0, y0, z0
            pose.orientation.z, pose.orientation.w = math.sin(yaw0 / 2.0), math.cos(yaw0 / 2.0)
            m.initial_state.twist_covariance.twist.linear.x = 0.8 * v0
            m.classification.label, m.classification.probability = ObjectClassification.CAR, 1.0
            m.shape.type = Shape.BOUNDING_BOX
            m.shape.dimensions.x, m.shape.dimensions.y, m.shape.dimensions.z = CAR_DIMS
            m.max_velocity, m.min_velocity = v0 + 1.0, -0.1
            f = Follower(key, "traffic", m, path, v0, 0.8 * v0, time.monotonic())
            with self.lock:
                self.followers[key] = f
                self.spawned.append(key)
            self.pub.publish(m)
            return True
        return False

    @staticmethod
    def point_on(pts, s):
        p = Path(pts).point(s)
        return p[0], p[1]

    # ---- the 10 Hz loop -----------------------------------------------------------------------------------------------------------
    def leader(self, f, agents):
        """(gap, speed of the obstacle along our path) of the nearest obstacle ahead on the path of f, or (None, 0)"""
        px, py, _, _ = f.path.pose_at(f.s)
        own = f.key.hex()[:8] + "-own"
        best = (None, 0.0)
        for a in agents:
            if a.key == own or math.hypot(a.x - px, a.y - py) < 1.5 + 0.2 * f.v:
                continue                                      # ourselves (also as seen by the perception)
            # an object that is moving across the path is also looked at where it will be soon
            tests = [(a.x, a.y)]
            if abs(a.v) > 0.5:
                tests.append((a.x + a.v * math.cos(a.yaw) * 1.2, a.y + a.v * math.sin(a.yaw) * 1.2))
            for k, (tx, ty) in enumerate(tests):
                pr = f.path.project_near(tx, ty, f.s - 2.0, f.s + LOOK)
                if pr is None:
                    continue
                sa, lat, tyaw = pr
                dth = wrap(a.yaw - tyaw)
                if k == 1 and abs(math.sin(dth)) < 0.5:
                    continue                                  # same direction: its position now is what counts
                ext_lat = abs(a.length / 2.0 * math.sin(dth)) + abs(a.width / 2.0 * math.cos(dth))
                ext_lon = abs(a.length / 2.0 * math.cos(dth)) + abs(a.width / 2.0 * math.sin(dth))
                if lat - (f.width / 2.0 + ext_lat) > 0.4 or sa < f.s:
                    continue
                gap = sa - f.s - f.length / 2.0 - ext_lon
                if best[0] is None or gap < best[0]:
                    best = (gap, a.v * math.cos(dth) if k == 0 else 0.0)
        return best

    def tick(self):
        now = time.monotonic()
        agents = self.all_agents()
        jump = self.ego is not None and (self.ego_prev is None or math.hypot(self.ego[0] - self.ego_prev[0], self.ego[1] - self.ego_prev[1]) > 15.0)
        due = self.replace_ego_t is not None and self.ego is not None and now >= self.replace_ego_t
        if due:
            self.replace_ego_t = None
        if jump or due:
            self.replace_near_ego()
        self.ego_prev = self.ego
        with self.lock:
            items = list(self.followers.items())
        done = []
        for key, f in items:
            dt = min(now - f.t, 0.3)
            f.t = now
            gap, v_lead = self.leader(f, agents)
            acc = idm(f.v, f.v0, gap, v_lead)
            v_new = max(0.0, f.v + acc * dt)
            f.s += 0.5 * (f.v + v_new) * dt
            f.v = v_new
            if f.v < 0.2:
                f.stuck_since = f.stuck_since or now
            else:
                f.stuck_since = None
            out = SimulatedObject()
            out.header.frame_id = "map"
            out.header.stamp = self.get_clock().now().to_msg()
            out.id.uuid = list(key)
            if f.s >= f.path.length - 1.0:
                out.action = SimulatedObject.DELETE
                done.append((key, "reached the end of its route"))
            elif f.kind == "traffic" and f.stuck_since is not None and now - f.stuck_since > self.a.stuck_timeout:
                out.action = SimulatedObject.DELETE
                done.append((key, f"stuck for {self.a.stuck_timeout:g} s"))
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
                for key, _ in done:
                    self.followers.pop(key, None)
            for _, why in done:
                self.get_logger().info(f"a vehicle {why}: removed")
        # keep the traffic at its target, one new car per second, after the first 3 s
        if now - self.t_start > 3.0 and now - self.t_spawn > 1.0:
            with self.lock:
                n = sum(1 for f in self.followers.values() if f.kind == "traffic")
            if n < self.traffic_target and self.lanes.roads:
                self.t_spawn = now
                if self.spawn_traffic() and n + 1 == self.traffic_target:
                    self.get_logger().info(f"traffic: {self.traffic_target} cars are driving")
        self.tick_walkers(now, agents)
        if not self.a.no_collision:
            self.collision_check(now, agents)

    def tick_walkers(self, now, agents):
        """10 Hz: move every pedestrian added in RViz along its goal heading, around vehicles and the ego; re-send its pose like the cars"""
        with self.lock:
            items = list(self.walkers.items())
        if not items:
            return
        obstacles = [(a.x, a.y, a.yaw, a.length, a.width) for a in agents
                     if a.label != ObjectClassification.PEDESTRIAN and all(map(math.isfinite, (a.x, a.y, a.yaw, a.length, a.width)))]
        done = []
        for key, w in items:
            dt = min(now - w.t, 0.3)
            w.t = now
            out = SimulatedObject()
            out.header.frame_id = "map"
            out.header.stamp = self.get_clock().now().to_msg()
            out.id.uuid = list(key)
            try:
                yaw, w.side = ped_heading(w.x, w.y, w.goal_yaw, w.r, obstacles, w.side, step=w.v0 * dt)
            except Exception as exc:                          # one bad pedestrian must not stop the 10 Hz loop (traffic, goal, collision report)
                self.get_logger().error(f"pedestrian at ({w.x:.1f}, {w.y:.1f}): {exc!r}: removed")
                out.action = SimulatedObject.DELETE
                self.pub.publish(out)
                done.append((key, "failed"))
                continue
            verdict = w.dog.update(w.x, w.y, now)
            if verdict == "turn":
                w.goal_yaw = math.atan2(-math.sin(w.goal_yaw), -math.cos(w.goal_yaw))
                w.side = None
                self.get_logger().info(f"pedestrian at ({w.x:.1f}, {w.y:.1f}) makes no headway between vehicles: turns around")
            if w.moved > PED_MAX_WALK or verdict == "give_up":
                out.action = SimulatedObject.DELETE
                done.append((key, f"walked {PED_MAX_WALK:g} m" if w.moved > PED_MAX_WALK else "was stuck between vehicles"))
            else:
                if yaw is None:
                    v = 0.0                                   # enclosed by vehicles on every side: wait until one moves
                    if not w.waiting:
                        self.get_logger().info(f"pedestrian at ({w.x:.1f}, {w.y:.1f}) is enclosed by vehicles and waits")
                else:
                    v = w.v0
                    w.yaw = yaw
                    w.x += v * dt * math.cos(yaw)
                    w.y += v * dt * math.sin(yaw)
                    w.moved += v * dt
                w.waiting = yaw is None
                out.action = SimulatedObject.MODIFY
                pose = out.initial_state.pose_covariance.pose
                pose.position.x, pose.position.y, pose.position.z = w.x, w.y, w.z
                pose.orientation.z, pose.orientation.w = math.sin(w.yaw / 2.0), math.cos(w.yaw / 2.0)
                out.initial_state.twist_covariance.twist.linear.x = v
                out.classification, out.shape = w.msg.classification, w.msg.shape
                out.max_velocity, out.min_velocity = max(w.msg.max_velocity, w.v0), w.msg.min_velocity
                out.movement_model = SimulatedObject.STRAIGHT_LINE
            self.pub.publish(out)
        if done:
            with self.lock:
                for key, _ in done:
                    self.walkers.pop(key, None)
            for _, why in done:
                self.get_logger().info(f"a pedestrian {why}: removed")

    def replace_near_ego(self):
        x, y, _, _ = self.ego
        with self.lock:
            keys = [k for k, f in self.followers.items() if f.kind == "traffic" and math.hypot(f.path.pose_at(f.s)[0] - x, f.path.pose_at(f.s)[1] - y) < 15.0]
            for k in keys:
                self.followers.pop(k, None)
        for k in keys:
            self.send_delete(k)
        if keys:
            self.get_logger().info(f"the ego was moved: {len(keys)} traffic car(s) within 15 m were replaced")

    # ---- collision report ---------------------------------------------------------------------------------------------------------
    def collision_check(self, now, agents):
        e = self.ego_agent()
        if e is None:
            return
        ego_poly = rect(e.x, e.y, e.yaw, e.length / 2.0, e.length / 2.0, e.width / 2.0)
        hitting = []
        for a in agents:
            if a.key == "ego" or a.key.endswith("-own"):
                continue                                      # the perception sees our own cars too; they are checked there
            if sat_gap(ego_poly, rect(a.x, a.y, a.yaw, a.length / 2.0, a.length / 2.0, a.width / 2.0)) <= 0.0:
                hitting.append(a)
        for a in hitting:
            if a.key not in self.hits:
                self.n_collisions += 1
                name = LABEL_NAMES.get(a.label, "object")
                self.get_logger().warn(f"COLLISION #{self.n_collisions}: the ego overlaps a {name} at ({a.x:.1f}, {a.y:.1f}), ego speed {self.ego[3]:.1f} m/s")
            self.hits[a.key] = now
        for k in [k for k, t in self.hits.items() if now - t > 2.0]:
            del self.hits[k]
        if hitting:
            names = ", ".join(sorted({LABEL_NAMES.get(a.label, "object") for a in hitting}))
            self.last_hit = (now, f"COLLISION with {names} (#{self.n_collisions})")
        if self.last_hit is not None and now - self.last_hit[0] < 3.0:
            ma = MarkerArray()
            box = Marker()
            box.header.frame_id, box.ns, box.id, box.type, box.action = "map", "ttaw_collision", 0, Marker.CUBE, Marker.ADD
            box.pose.position.x, box.pose.position.y, box.pose.position.z = e.x, e.y, 0.8
            box.pose.orientation.z, box.pose.orientation.w = math.sin(e.yaw / 2.0), math.cos(e.yaw / 2.0)
            box.scale.x, box.scale.y, box.scale.z = e.length + 0.4, e.width + 0.4, 1.8
            box.color.r, box.color.g, box.color.b, box.color.a = 1.0, 0.0, 0.0, 0.5
            box.lifetime.sec = 1
            txt = Marker()
            txt.header.frame_id, txt.ns, txt.id, txt.type, txt.action = "map", "ttaw_collision", 1, Marker.TEXT_VIEW_FACING, Marker.ADD
            txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = e.x, e.y, 4.0
            txt.scale.z = 2.0
            txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 0.2, 0.2, 1.0
            txt.text = self.last_hit[1]
            txt.lifetime.sec = 1
            ma.markers = [box, txt]
            self.mpub.publish(ma)
            self.marker_on = True
        elif self.marker_on:
            clear = Marker()
            clear.header.frame_id, clear.action = "map", Marker.DELETEALL
            self.mpub.publish(MarkerArray(markers=[clear]))
            self.marker_on = False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--max-dist", type=float, default=5.0, help="an added vehicle farther than this from every lane keeps the straight-line movement")
    ap.add_argument("--ped-speed", type=float, default=1.2, help="speed [m/s] of a pedestrian added with speed 0 (0 = leave it standing)")
    ap.add_argument("--no-ped-avoid", action="store_true", help="a pedestrian keeps the stock straight-line movement and walks through vehicles")
    ap.add_argument("--traffic", type=int, default=10, help="number of roaming dummy cars (0 = none)")
    ap.add_argument("--stuck-timeout", type=float, default=10.0, help="a traffic car that stands (below 0.2 m/s) this many seconds is replaced")
    ap.add_argument("--seed", type=int, default=None, help="random seed of the traffic (default: random, logged)")
    ap.add_argument("--no-goal", action="store_true", help="do not take over goal clicks the planner refused as reroute")
    ap.add_argument("--no-cars", action="store_true", help="no lane-following cars at all (also no traffic)")
    ap.add_argument("--no-collision", action="store_true", help="no collision report")
    ap.add_argument("--no-loc-recover", action="store_true", help="do not re-initialize the localization after a failed Initialize with GNSS")
    ap.add_argument("--map-relay", type=float, default=3.0, help="seconds between republishing the lanelet map markers on /ttaw/map/... for RViz (0 = only once)")
    ap.add_argument("--pcd-relay", type=float, default=6.0, help="the same for the 28 MB point cloud map (0 = only once)")
    ap.add_argument("--no-reset", action="store_true", help="RViz's Reset button / the topic /ttaw/reset do not reset the ego, the goal and the route")
    ap.add_argument("--home", default=None, help='fixed start pose for the reset, "x y z yaw" in the map frame (default: the last 2D Pose Estimate)')
    ap.add_argument("--reset-ego", choices=["park", "start"], default="park",
                    help="what a reset does with the ego: park it off the map (default; a 2D Pose Estimate puts it back) or put it back at the start pose")
    ap.add_argument("--park", default="0 0 0 0", help='parking pose for --reset-ego park, "x y z yaw" in the map frame (far outside the map; default 0 0 0 0)')
    ap.add_argument("--reset-file", default="/ttaw_logs/rviz_reset.trigger", help="the file whose change means 'Reset was clicked' (touched by rviz_reset_watch.py on the host)")
    ap.add_argument("--route-wait", type=float, default=2.5, help="seconds to wait for the normal reaction to a goal click before taking over")
    ap.add_argument("--goal-tol", type=float, default=8.0, help="a route whose goal is this close to the click counts as set by the click")
    a, ros_args = ap.parse_known_args()
    for opt, val in (("--home", a.home), ("--park", a.park)):
        if val:
            try:
                Assist.parse_home(val)
            except ValueError:
                ap.error(f'{opt} must be "x y z yaw" (four numbers)')
    rclpy.init(args=ros_args)
    node = Assist(a)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    for sig in (signal.SIGTERM, signal.SIGINT):               # docker stop, kill PID and Ctrl-C all end here, before rclpy shuts the context down
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    try:
        node.shutdown_cleanup()
    except Exception as exc:                                  # the context may already be shut down by rclpy's own signal handler
        print(f"cleanup failed: {exc}")
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
