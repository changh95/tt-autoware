"""rviz_assist_stub.py - run rviz_assist.py's node on the host: fake rclpy and message packages, a fake clock, Lanes read from the sample map's .osm
without lanelet2, and a fake dummy perception publisher. Used by test_rviz_scene.py (and by hand for long runs); no ROS, no container, no RViz.

  ra = load("scripts/autoware/rviz_assist.py")     the module, imported with the fakes
  sim = Sim(ra, ["--seed", "3"])                   a node built by the module's own main() argument parsing; sim.node is the Assist
  sim.pose_estimate(x, y, yaw); sim.step(n)        a 2D Pose Estimate; n ticks of 0.1 s (odometry, perception, tick, message delivery)
  sim.delete_all(); sim.reset(); sim.count(topic, n); sim.add(label, x, y, yaw, v)     RViz's buttons, the count topics, an object added in RViz
  sim.world.objs                                   what the dummy publisher holds now; sim.tracked() what the node drives

The node's own topic is looped back like DDS does (the node sees its own ADD / DELETE / DELETE_ALL), messages are delivered after each tick and
during time.sleep(). Coordinates: UTM (Krueger series) inside the MGRS 100 km square, as lanelet2's MGRSProjector gives them in the container;
centre lines are the resampled mean of the two bounds (lanelet2 computes them a little differently).
"""
import copy
import importlib.util
import math
import os
import sys
import types
import xml.etree.ElementTree as ET

PERCEPTION_RANGE = 100.0          # m around the ego that the fake perception reports (an assumption: the real range was not measured)
START = (3714.7, 73730.2, 2.02)   # the start pose of docs/phase0/autoware.md (lanelet 9235)


def default_map():
    return os.path.join(os.environ.get("AUTOWARE_DATA") or os.path.expanduser("~/autoware_data"), "maps", "sample-map-planning", "lanelet2_map.osm")


# ---- fake time, messages, rclpy ------------------------------------------------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t, self.on_sleep = 1000.0, None

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += dt
        if self.on_sleep:
            self.on_sleep()


CLOCK = Clock()


class Msg:
    """a message: fields appear when they are first read (nested messages) or set"""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        v = Msg()
        object.__setattr__(self, name, v)
        return v


def mtype(name, **consts):
    return type(name, (Msg,), dict(consts))


def ser(x):
    """a comparable copy of a message"""
    if isinstance(x, Msg):
        return tuple(sorted((k, ser(v)) for k, v in vars(x).items()))
    if isinstance(x, (list, tuple)):
        return tuple(ser(v) for v in x)
    return repr(x) if isinstance(x, float) else x


class Bus:
    def __init__(self):
        self.subs, self.queue, self.log, self.record = {}, [], [], False

    def deliver(self):
        while self.queue:
            topic, m = self.queue.pop(0)
            for cb in list(self.subs.get(topic, ())):
                cb(m)


BUS = Bus()


class Pub:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, m):
        if BUS.record:
            BUS.log.append((self.topic, ser(m)))
        BUS.queue.append((self.topic, copy.deepcopy(m)))


class Logger:
    def __init__(self):
        self.lines = []                                       # (time, level, text)

    def info(self, t):
        self.lines.append((CLOCK.t, "I", t))

    def warn(self, t):
        self.lines.append((CLOCK.t, "W", t))

    warning = warn

    def error(self, t):
        self.lines.append((CLOCK.t, "E", t))


class Node:
    def __init__(self, name):
        self._logger = Logger()

    def create_publisher(self, typ, topic, qos):
        return Pub(topic)

    def create_subscription(self, typ, topic, cb, qos, callback_group=None):
        BUS.subs.setdefault(topic, []).append(cb)

    def create_timer(self, period, cb, callback_group=None):
        pass

    def create_client(self, typ, name):
        return types.SimpleNamespace(wait_for_service=lambda *a: False)

    def get_logger(self):
        return self._logger

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: Msg(sec=int(CLOCK.t), nanosec=int(CLOCK.t % 1.0 * 1e9))))

    def destroy_node(self):
        pass


def install_fakes():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    ns = types.SimpleNamespace
    srv = lambda n: type(n, (), {"Request": mtype(n + "Request")})  # noqa: E731
    so = mtype("SimulatedObject", ADD=0, MODIFY=1, DELETE=2, DELETE_ALL=3, STRAIGHT_LINE=0, RANDOM_WALK=1, PREDICTED_PATH=2)
    so.__init__ = lambda self, **kw: (Msg.__init__(self, **kw), setattr(self, "id", Msg(uuid=[0] * 16)))[0]     # ROS: a zero uuid
    mod("rclpy", init=lambda **k: None, ok=lambda: True, shutdown=lambda: None)
    mod("rclpy.node", Node=Node)
    mod("rclpy.callback_groups", MutuallyExclusiveCallbackGroup=lambda: None)
    mod("rclpy.executors", MultiThreadedExecutor=lambda **k: None)
    mod("rclpy.qos", DurabilityPolicy=ns(TRANSIENT_LOCAL=1), HistoryPolicy=ns(KEEP_LAST=1), ReliabilityPolicy=ns(RELIABLE=1),
        QoSProfile=lambda **k: k, qos_profile_sensor_data=None)
    for pkg in ("autoware_adapi_v1_msgs", "autoware_lanelet2_extension_python", "autoware_perception_msgs", "autoware_planning_msgs",
                "autoware_simulation_msgs", "geometry_msgs", "nav_msgs", "sensor_msgs", "std_msgs", "visualization_msgs"):
        mod(pkg)
    mod("autoware_adapi_v1_msgs.msg", LocalizationInitializationState=mtype("LIS", UNKNOWN=0, UNINITIALIZED=1, INITIALIZING=2, INITIALIZED=3),
        OperationModeState=mtype("OMS", UNKNOWN=0, STOP=1, AUTONOMOUS=2, LOCAL=3, REMOTE=4), Route=mtype("Route"),
        RouteState=mtype("RouteState", UNKNOWN=0, UNSET=1, SET=2, ARRIVED=3, CHANGING=4))
    mod("autoware_adapi_v1_msgs.srv", ChangeOperationMode=srv("ChangeOperationMode"), ClearRoute=srv("ClearRoute"),
        InitializeLocalization=srv("InitializeLocalization"), SetRoutePoints=srv("SetRoutePoints"))
    mod("autoware_lanelet2_extension_python.projection", MGRSProjector=lambda *a: None)
    mod("autoware_perception_msgs.msg", ObjectClassification=mtype("OC", UNKNOWN=0, CAR=1, TRUCK=2, BUS=3, TRAILER=4, MOTORCYCLE=5, BICYCLE=6, PEDESTRIAN=7),
        PredictedObjects=mtype("PredictedObjects"), Shape=mtype("Shape", BOUNDING_BOX=0, CYLINDER=1, POLYGON=2))
    mod("autoware_planning_msgs.msg", LaneletRoute=mtype("LaneletRoute"))
    mod("autoware_simulation_msgs.msg", SimulatedObject=so)
    mod("geometry_msgs.msg", PoseStamped=mtype("PoseStamped"), PoseWithCovarianceStamped=mtype("PoseWithCovarianceStamped"))
    mod("lanelet2", io=None, traffic_rules=None, routing=None, geometry=None)
    mod("lanelet2.core", BasicPoint2d=lambda x, y: (x, y))
    mod("nav_msgs.msg", Odometry=mtype("Odometry"))
    mod("sensor_msgs.msg", PointCloud2=mtype("PointCloud2"))
    mod("std_msgs.msg", Empty=mtype("Empty"), Int32=mtype("Int32"))
    mod("visualization_msgs.msg", Marker=mtype("Marker", CUBE=1, TEXT_VIEW_FACING=9, ADD=0, DELETEALL=3), MarkerArray=mtype("MarkerArray"))


# ---- the map without lanelet2 ---------------------------------------------------------------------------------------------------------------
def utm(lat, lon, zone):
    a, f, k0 = 6378137.0, 1.0 / 298.257223563, 0.9996
    n = f / (2.0 - f)
    A = a / (1.0 + n) * (1.0 + n * n / 4.0 + n ** 4 / 64.0)
    al = (n / 2.0 - 2.0 * n * n / 3.0 + 5.0 * n ** 3 / 16.0, 13.0 * n * n / 48.0 - 3.0 * n ** 3 / 5.0, 61.0 * n ** 3 / 240.0)
    phi, lam = math.radians(lat), math.radians(lon - (zone * 6 - 183))
    c = 2.0 * math.sqrt(n) / (1.0 + n)
    t = math.sinh(math.atanh(math.sin(phi)) - c * math.atanh(c * math.sin(phi)))
    xi, eta = math.atan(t / math.cos(lam)), math.atanh(math.sin(lam) / math.sqrt(1.0 + t * t))
    E = 500000.0 + k0 * A * (eta + sum(q * math.cos(2 * j * xi) * math.sinh(2 * j * eta) for j, q in enumerate(al, 1)))
    N = k0 * A * (xi + sum(q * math.sin(2 * j * xi) * math.cosh(2 * j * eta) for j, q in enumerate(al, 1)))
    return E, N


def resample(pts, n):
    s = [0.0]
    for p, q in zip(pts, pts[1:]):
        s.append(s[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
    out, j = [], 0
    for i in range(n):
        t = s[-1] * i / (n - 1)
        while j < len(s) - 2 and s[j + 1] < t:
            j += 1
        u = 0.0 if s[j + 1] <= s[j] else (t - s[j]) / (s[j + 1] - s[j])
        out.append(tuple(pts[j][k] + u * (pts[j + 1][k] - pts[j][k]) for k in range(3)))
    return out


class P:
    __slots__ = ("x", "y", "z")

    def __init__(self, p):
        self.x, self.y, self.z = p


class LineString(list):
    def __init__(self, pts, lid, typ):
        super().__init__(P(p) for p in pts)
        self.id = int(lid)
        self.attributes = {"type": typ} if typ else {}


class Lanelet:
    def __init__(self, lid, subtype, left, right, left_id, right_id, left_type, right_type, left_nodes, right_nodes):
        n = max(len(left), len(right), 2) * 2
        L, R = resample(left, n), resample(right, n)
        self.id = int(lid)
        self.centerline = [P(tuple((a[k] + b[k]) / 2.0 for k in range(3))) for a, b in zip(L, R)]
        self.leftBound, self.rightBound = LineString(left, left_id, left_type), LineString(right, right_id, right_type)
        self.attributes = {"subtype": subtype} if subtype else {}
        self.left_nodes, self.right_nodes = left_nodes, right_nodes


_MAPS = {}


def read_map(path, zone=54):
    """lanelets of an Autoware .osm -> (all lanelets {id: Lanelet}, following {id: [Lanelet]} of the road lanelets)"""
    if path in _MAPS:
        return _MAPS[path]
    root = ET.parse(path).getroot()
    nodes = {}
    for nd in root.findall("node"):
        tags = {t.get("k"): t.get("v") for t in nd.findall("tag")}
        E, N = utm(float(nd.get("lat")), float(nd.get("lon")), zone)
        nodes[nd.get("id")] = (E % 100000.0, N % 100000.0, float(tags.get("ele", 0.0)))
    ways = {}
    for w in root.findall("way"):
        tags = {t.get("k"): t.get("v") for t in w.findall("tag")}
        ways[w.get("id")] = ([r.get("ref") for r in w.findall("nd")], tags.get("type"))
    lls = {}
    for rel in root.findall("relation"):
        tags = {t.get("k"): t.get("v") for t in rel.findall("tag")}
        mem = {m.get("role"): m.get("ref") for m in rel.findall("member") if m.get("type") == "way"}
        if tags.get("type") != "lanelet" or "left" not in mem or "right" not in mem:
            continue
        (ln, lt), (rn, rt) = ways[mem["left"]], ways[mem["right"]]
        left, right = [nodes[i] for i in ln], [nodes[i] for i in rn]
        # lanelet2 turns a bound that runs against the lanelet; orient the right bound like the left one
        if math.dist(left[0][:2], right[-1][:2]) + math.dist(left[-1][:2], right[0][:2]) < math.dist(left[0][:2], right[0][:2]) + math.dist(left[-1][:2], right[-1][:2]):
            right, rn = right[::-1], rn[::-1]
        lls[rel.get("id")] = Lanelet(rel.get("id"), tags.get("subtype"), left, right, mem["left"], mem["right"], lt, rt, ln, rn)
    roads = {k: ll for k, ll in lls.items() if ll.attributes.get("subtype") == "road"}
    by_start = {}
    for k, ll in roads.items():
        by_start.setdefault((ll.left_nodes[0], ll.right_nodes[0]), []).append(ll)
    following = {k: by_start.get((ll.left_nodes[-1], ll.right_nodes[-1]), []) for k, ll in roads.items()}
    _MAPS[path] = (lls, following)
    return _MAPS[path]


def fake_lanes(base, path):
    class FakeLanes(base):
        """rviz_assist.Lanes on the host map: the real chain() and scene_geometry(); pick() without lanelet2 (nearest road lanelet that fits)"""

        def __init__(self, _map_path):
            lls, following = read_map(path)
            self.map = types.SimpleNamespace(laneletLayer=list(lls.values()))
            self.graph = types.SimpleNamespace(following=lambda ll, _w: list(following.get(str(ll.id), ())))
            self.roads = [ll for k, ll in sorted(lls.items(), key=lambda kv: int(kv[0])) if str(ll.id) in following and len(ll.centerline) >= 2]

        def pick(self, x, y, yaw, max_dist, max_turn):
            ra = sys.modules[base.__module__]
            best = None
            for ll in self.roads:
                pr = ra.project(self.centre(ll), x, y)
                if pr[0] <= max_dist and abs(ra.wrap(pr[6] - yaw)) <= max_turn and (best is None or pr[0] < best[1][0]):
                    best = (ll, pr)
            return best
    return FakeLanes


def load(path, map_path=None, name="rviz_assist_under_test"):
    install_fakes()
    d = os.path.dirname(os.path.abspath(path))
    sys.path.insert(0, d)
    for m in ("scene_seed", "ped_walk", name):
        sys.modules.pop(m, None)
    spec = importlib.util.spec_from_file_location(name, path)
    ra = importlib.util.module_from_spec(spec)
    sys.modules[name] = ra
    spec.loader.exec_module(ra)
    sys.path.remove(d)
    ra.time = types.SimpleNamespace(monotonic=CLOCK.monotonic, sleep=CLOCK.sleep, time=CLOCK.monotonic)
    ra.Lanes = fake_lanes(ra.Lanes, map_path or default_map())
    return ra


class _Stop(Exception):
    pass


def parse_args(ra, argv):
    """the module's own main() up to the node: its real argparse (and resolve_counts)"""
    got, orig = {}, ra.Assist

    class Capture:
        parse_home = staticmethod(orig.parse_home)

        def __new__(cls, a):
            got["a"] = a
            raise _Stop()
    ra.Assist, old_argv = Capture, sys.argv
    sys.argv = ["rviz_assist.py"] + list(argv)
    try:
        ra.main()
    except _Stop:
        pass
    finally:
        sys.argv, ra.Assist = old_argv, orig
    return got["a"]


# ---- the world: a fake dummy perception publisher --------------------------------------------------------------------------------------------
TOPIC = "/simulation/dummy_perception_publisher/object_info"


class World:
    def __init__(self, ra):
        self.ra, self.objs, self.modify_unknown = ra, {}, 0
        BUS.subs.setdefault(TOPIC, []).append(self.on_object)

    def on_object(self, m):
        S = self.ra.SimulatedObject
        if m.action == S.DELETE_ALL:
            self.objs.clear()
            return
        key = bytes(m.id.uuid)
        if m.action == S.DELETE:
            self.objs.pop(key, None)
        elif m.action in (S.ADD, S.MODIFY):
            if m.action == S.MODIFY and key not in self.objs:
                self.modify_unknown += 1                      # assumed: the real publisher ignores it (not looked up)
                return
            p = m.initial_state.pose_covariance.pose
            d = m.shape.dimensions
            self.objs[key] = dict(label=m.classification.label, x=p.position.x, y=p.position.y, length=d.x, width=d.y,
                                  yaw=math.atan2(2.0 * p.orientation.w * p.orientation.z, 1.0 - 2.0 * p.orientation.z ** 2),
                                  v=m.initial_state.twist_covariance.twist.linear.x)

    def perception(self, ego):
        objs = []
        for key, o in self.objs.items():
            if ego is None or math.hypot(o["x"] - ego[0], o["y"] - ego[1]) > PERCEPTION_RANGE:
                continue
            q = Msg()
            q.object_id.uuid = list(key)
            q.classification = [Msg(label=o["label"], probability=1.0)]
            q.shape.type = 1 if o["label"] == 7 else 0
            q.shape.dimensions.x, q.shape.dimensions.y = o["length"], o["width"]
            pp = q.kinematics.initial_pose_with_covariance.pose
            pp.position.x, pp.position.y, pp.position.z = o["x"], o["y"], 0.0
            pp.orientation.x, pp.orientation.y, pp.orientation.z, pp.orientation.w = 0.0, 0.0, math.sin(o["yaw"] / 2), math.cos(o["yaw"] / 2)
            q.kinematics.initial_twist_with_covariance.twist.linear.x = o["v"]
            objs.append(q)
        return Msg(objects=objs)


class Sim:
    def __init__(self, ra, argv):
        BUS.subs.clear()
        BUS.queue.clear()
        BUS.log.clear()
        CLOCK.t, CLOCK.on_sleep = 1000.0, BUS.deliver
        self.ra = ra
        self.a = parse_args(ra, argv)
        self.node = ra.Assist(self.a)
        self.world = World(ra)
        self.ego = None                                       # (x, y, yaw, v)

    def odom(self):
        if self.ego is not None:
            x, y, yaw, v = self.ego
            m = Msg()
            p = m.pose.pose
            p.position.x, p.position.y, p.position.z = x, y, 0.0
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
            m.twist.twist.linear.x = v
            self.node.on_ego(m)

    def step(self, n=1, each=None):
        for _ in range(n):
            CLOCK.t += 0.1
            BUS.deliver()
            self.odom()
            self.node.on_perception(self.world.perception(self.ego))
            self.node.tick()
            BUS.deliver()
            if each is not None:
                each()

    def pose_estimate(self, x, y, yaw):
        m = Msg()
        p = m.pose.pose
        p.position.x, p.position.y, p.position.z = x, y, 0.0
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
        if not self.a.no_reset:
            self.node.on_initialpose(m)
        self.ego = (x, y, yaw, 0.0)
        self.node.on_loc(Msg(state=self.ra.LOC.INITIALIZING))
        self.node.on_loc(Msg(state=self.ra.LOC.INITIALIZED))

    def delete_all(self):
        m = self.ra.SimulatedObject()
        m.action = self.ra.SimulatedObject.DELETE_ALL
        Pub(TOPIC).publish(m)
        BUS.deliver()

    def reset(self):
        """RViz Reset (park): the object part of the reset worker, with the ego parked at (0, 0)"""
        self.node.reset_lock.acquire()
        try:
            self.ego = (0.0, 0.0, 0.0, 0.0)
            self.odom()
            self.node.parked = True
            self.node.reset_objects()
        finally:
            self.node.reset_lock.release()

    def count(self, topic, n):
        Pub(topic).publish(Msg(data=n))
        BUS.deliver()

    def add(self, label, x, y, yaw, v, dims, key):
        """an object added with an RViz toolbar tool (ADD, straight-line model)"""
        m = self.ra.SimulatedObject()
        m.id.uuid = list(key)
        m.action, m.movement_model = self.ra.SimulatedObject.ADD, self.ra.SimulatedObject.STRAIGHT_LINE
        q = m.initial_state.pose_covariance.pose
        q.position.x, q.position.y, q.position.z = x, y, 0.0
        q.orientation.x, q.orientation.y, q.orientation.z, q.orientation.w = 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
        m.initial_state.twist_covariance.twist.linear.x = v
        m.classification.label, m.classification.probability = label, 1.0
        m.shape.type = 1 if label == 7 else 0
        m.shape.dimensions.x, m.shape.dimensions.y, m.shape.dimensions.z = dims
        m.max_velocity, m.min_velocity = 33.3, -33.3
        Pub(TOPIC).publish(m)
        BUS.deliver()

    def tracked(self):
        return set(self.node.followers) | set(self.node.walkers)

    def live(self):
        with self.node.lock:
            return self.node.live_counts()

    def lines(self, text, level=None):
        return [t for _, lvl, t in self.node.get_logger().lines if text in t and (level is None or lvl == level)]
