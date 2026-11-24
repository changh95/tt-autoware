"""video_lib.py - the pure logic of video_scenario.py: no rclpy, no lanelet2, standard library only (+ PyYAML for the RViz config copy),
so it is tested on any host (scripts/autoware/test_video_scenario.py) and used unchanged inside the Autoware container.

What is here:
  * map: the Lanelet2 OSM file read with xml.etree, latitude/longitude projected to the map frame like Autoware's MGRSProjector
    (UTM by the 6th-order Krueger series, minus the origin of the 100 km MGRS square, e.g. 54SVE); lanelet centre lines (both bounds resampled
    to the same number of points and averaged); the successor relation of lanelet2's routing graph (B follows A when A's left and right bounds end
    in the first points of B's bounds); no lane changes. Checked against the route presets of drive_planning_sim.py: the 'short' start and goal
    lie within 1 mm of lanelet 103's centre line, the chains 8-137-91-103 and 133-27-115-21-9232-8 are successor chains.
  * Path: a polyline with arc length; (s, l) <-> (x, y) with l > 0 to the LEFT of the driving direction.
  * route picking (seeded, deterministic), scenario validation (including the video-frame rules: vehicles and parked objects appear >= 75 m
    from the ego, nothing is removed inside the frame), where an intervention object is put when it is triggered and how a scripted object
    moves, the live encounter monitor (yield / follow / pass / overlap / pedestrian-reaction events), the caption chosen from those events,
    the arrival rule and the take verdict (with its notes).
  * what rviz_assist.py's log says about its roaming cars, buses and pedestrians (both node versions), to restore them after a take.
  * the offscreen RViz config: a copy of the session's autoware.rviz with the window size, a view that follows the ego, only the displays a
    video needs, and a MarkerArray display for the captions.
"""
import bisect
import copy
import heapq
import json
import math
import random
import re
import xml.etree.ElementTree as ET

# ---- constants ------------------------------------------------------------------------------------------------------------------------
EGO_FRONT, EGO_REAR, EGO_HALF_W = 3.79, 1.1, 0.95      # sample_vehicle, base_link = rear axle (same numbers as obstacle_scenario.py / rviz_assist.py)
LANE_HALF_W = 1.6                                       # an ego centre more than this off the route centre line has left its lane
KNOWN_NON_DRIVING_STARTS = [(3700.0, 73726.2)]          # memory 2026-11-24: from here the Diffusion Planner outputs ~0 m/s, AUTO "not available"
NON_DRIVING_RADIUS_M = 20.0
DEFAULT_GRID = "54SVE"
YIELD_SPEED = 0.5                                       # m/s: the ego "stopped" for an object below this
YIELD_RESUME = 1.0                                      # m/s: hysteresis, the yield ends above this
YIELD_RADIUS_M = 15.0                                   # footprint gap within which a stop counts as a yield to that object
FOLLOW_RADIUS_M = 30.0
FOLLOW_DV = 1.0                                         # |v_ego - v_obj| below this while behind it in the same lane = following
FOLLOW_MIN_S = 2.0
ENCOUNTER_RADIUS_M = 20.0                               # an intervention that never came closer than this did not take place as intended
OFF_ROAD_M = 6.0                                        # an object more than this to the side of the ego when the ego is past it has gone off the road
YIELD_LATERAL_M = 3.5                                   # a stop is a yield only to an object this close to the ego's line (or heading into the lane)
OFFSCREEN_M = 70.0                                      # beyond this an object is outside the default frame (+-60 x +-33.75 m, corner 68.8 m)
APPEAR_MIN_M = 75.0                                     # a vehicle / parked object that appears while driving appears at least this far ahead
PED_REACT_DEG = 10.0                                    # a walked pedestrian that turns more than this off its plan, or stops,
PED_REACT_RADIUS_M = 15.0                               # ... within this footprint gap of the ego made (part of) the gap itself
TRAFFIC_FALLBACK = {"scene": {"car": 10, "bus": 2, "ped": 6},   # rviz_assist.py with the scene seeding (its defaults)
                    "old": {"car": 10, "bus": 0, "ped": 0},     # the current rviz_assist.py: cars only (run_rviz_sim.sh's --traffic 10)
                    "unknown": {"car": 10, "bus": 2, "ped": 6}}  # no log: the scene defaults (the old node ignores the bus/pedestrian topics)

SHAPES = {                                              # (type, length, width, height); CAR/PEDESTRIAN as obstacle_scenario.py, BUS: the RViz tool size
    "CAR": ("box", 4.0, 1.8, 1.8),
    "BUS": ("box", 10.5, 2.5, 3.5),
    "PEDESTRIAN": ("cylinder", 0.6, 0.6, 1.8),
}

# category 'showcase': expected to be handled well; 'hard': known to go wrong, only with --allow-hard.
# evidence: what was measured with the Diffusion Planner, or 'unmeasured'.
KINDS = {
    "ped_cross": dict(category="showcase", classes=("PEDESTRIAN",), motion="cross", label="Pedestrian crossing ahead",
                      evidence="measured with ahead 10 m: obstacle_scenario 'peds'/'mixed' (docs/phase2/README.md section 7): stops or slows, "
                               "min gap 4.5-5.1 m; the default here (ahead about 3 m: a non-reacting ego overlaps) is harder and unmeasured"),
    "bus_cross": dict(category="showcase", classes=("BUS", "CAR"), motion="cross", label="{cls} crossing ahead",
                      evidence="unmeasured: no crossing vehicle was ever run with the Diffusion Planner"),
    "car_cut_in": dict(category="showcase", classes=("CAR", "BUS"), motion="route", label="{cls} cutting in",
                       evidence="unmeasured: cutting-in cars were not covered (docs/phase2/README.md)"),
    "lead_car_slow": dict(category="showcase", classes=("CAR", "BUS"), motion="route", label="Slow {cls_l} ahead",
                          evidence="measured: 'lead_slow' (1.2 m/s): followed at 4.6-5.1 m; 'cars' (3 m/s): no overlap"),
    "parked_beside": dict(category="showcase", classes=("CAR", "BUS"), motion="static", label="Parked {cls_l} beside the lane",
                          evidence="measured for a CAR at l=+3.8 m ('cars'/'mixed': clearance 1.85-1.94 m); a BUS is unmeasured"),
    "oncoming_bus": dict(category="showcase", classes=("BUS", "CAR"), motion="route", label="Oncoming {cls_l}",
                         evidence="unmeasured: oncoming traffic was not covered (docs/phase2/README.md)"),
    "blocked_in_lane": dict(category="hard", classes=("CAR", "BUS"), motion="static", label="{cls} standing in the lane",
                            evidence="measured: the Diffusion Planner DRIVES INTO a stationary car in its lane (overlap -1.8 m, 3 of 3 Phase 0 runs, "
                                     "Phase 2 TT -1.77 m); the stock planner stops 4.9 m before it"),
}
# what each kind needs in "placement" and its defaults
PLACEMENT_DEFAULTS = {
    "ped_cross": dict(ahead_m=3.0, lateral_m=4.5),
    "bus_cross": dict(ahead_m=14.0, lateral_m=12.0),
    "car_cut_in": dict(ahead_m=80.0, lateral_m=3.5, merge_m=18.0),        # vehicles and parked objects: >= APPEAR_MIN_M (no pop-in)
    "lead_car_slow": dict(ahead_m=80.0, lateral_m=0.0),
    "parked_beside": dict(ahead_m=80.0, lateral_m=3.6),
    "oncoming_bus": dict(ahead_m=80.0, lateral_m=-3.0),
    "blocked_in_lane": dict(ahead_m=80.0, lateral_m=0.0),
}
SPEED_DEFAULTS = {"ped_cross": 1.3, "bus_cross": 3.0, "car_cut_in": 3.0, "lead_car_slow": 2.0, "parked_beside": 0.0, "oncoming_bus": 4.0,
                  "blocked_in_lane": 0.0}
IV_KEYS = {"name", "kind", "class", "size", "trigger", "placement", "speed_mps", "lifetime_s", "remove_behind_m", "remove_ahead_m", "travel_m",
           "exit_speed_mps", "exit_turn", "note", "expect", "label", "appear"}
PLACEMENT_KEYS = {"ahead_m", "lateral_m", "heading_rel_deg", "merge_m", "at_s", "turn_radius_m"}
TOP_KEYS = {"name", "description", "map", "start", "checkpoints", "goal", "interventions", "route_hint", "traffic", "timeout_s", "stuck_s",
            "notes", "how_chosen", "status", "allow_hard", "_comment"}


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---- polygons (copied from obstacle_scenario.py, which must not be edited) -------------------------------------------------------------
def rect(x, y, yaw, front, rear, hw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in ((front, hw), (front, -hw), (-rear, -hw), (-rear, hw))]


def _seg_dist(p, a, b):
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def poly_gap(A, B):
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
                return min(min(_seg_dist(p, q[j], q[(j + 1) % len(q)]) for j in range(len(q))) for p, q in
                           [(p, B) for p in A] + [(p, A) for p in B])
            pen = min(pen, ov)
    return -pen


def ego_rect(x, y, yaw):
    return rect(x, y, yaw, EGO_FRONT, EGO_REAR, EGO_HALF_W)


def object_rect(x, y, yaw, length, width):
    return rect(x, y, yaw, length / 2.0, length / 2.0, width / 2.0)


def footprint_gap(ego_pose, obj_pose, length, width):
    """ego (x, y, yaw of base_link) to an object (centre x, y, yaw) of length x width; < 0 = overlap"""
    return poly_gap(ego_rect(*ego_pose), object_rect(obj_pose[0], obj_pose[1], obj_pose[2], max(length, 0.3), max(width, 0.3)))


# ---- Path -----------------------------------------------------------------------------------------------------------------------------
class Path:
    """polyline [(x, y, z)] with arc length s; beyond its ends it continues straight along the end tangents"""

    def __init__(self, pts):
        out = []
        for p in pts:
            p = (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
            if out and math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) < 1e-6:
                continue
            out.append(p)
        if len(out) < 2:
            raise ValueError("a path needs at least two distinct points")
        self.pts = out
        self.s = [0.0]
        for a, b in zip(out, out[1:]):
            self.s.append(self.s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.length = self.s[-1]

    def _seg(self, s):
        return min(max(bisect.bisect_right(self.s, s) - 1, 0), len(self.pts) - 2)

    def point(self, s):
        i = self._seg(s)
        a, b = self.pts[i], self.pts[i + 1]
        seg = self.s[i + 1] - self.s[i]
        t = (s - self.s[i]) / seg if seg > 0 else 0.0       # t < 0 or > 1 beyond the ends: straight continuation
        return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + max(0.0, min(1.0, t)) * (b[2] - a[2])

    def heading(self, s, half=1.5):
        lo, hi = max(0.0, s - half), min(self.length, s + half)
        if hi - lo < 1e-6:
            i = self._seg(s)
            a, b = self.pts[i], self.pts[i + 1]
            return math.atan2(b[1] - a[1], b[0] - a[0])
        x0, y0, _ = self.point(lo)
        x1, y1, _ = self.point(hi)
        return math.atan2(y1 - y0, x1 - x0)

    def pose_at(self, s):
        x, y, z = self.point(s)
        return x, y, z, self.heading(s)

    def to_world(self, s, l, heading_rel=0.0):
        """(x, y, z, yaw) of the point l metres to the left of the path at arc length s, yaw = path heading + heading_rel"""
        x, y, z, th = self.pose_at(s)
        return x - l * math.sin(th), y + l * math.cos(th), z, wrap(th + heading_rel)

    def project(self, x, y, s_lo=None, s_hi=None):
        """closest point of the path (between s_lo and s_hi when given): (s, l, tangent yaw, distance); l > 0 = left of the path"""
        n = len(self.pts)
        i0 = 0 if s_lo is None else max(bisect.bisect_right(self.s, s_lo) - 1, 0)
        i1 = n - 2 if s_hi is None else min(bisect.bisect_right(self.s, s_hi), n - 2)
        best = None
        for i in range(i0, i1 + 1):
            (x0, y0, _), (x1, y1, _) = self.pts[i], self.pts[i + 1]
            dx, dy = x1 - x0, y1 - y0
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 == 0.0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
            fx, fy = x0 + t * dx, y0 + t * dy
            d = math.hypot(x - fx, y - fy)
            if best is None or d < best[3]:
                th = math.atan2(dy, dx)
                l = -math.sin(th) * (x - fx) + math.cos(th) * (y - fy)
                best = (self.s[i] + t * math.sqrt(L2), l, th, d)
        return best

    def max_turn_deg(self, window=25.0, step=2.0):
        """largest heading change over any stretch of `window` metres (a junction turn is 60-90 degrees)"""
        best, s = 0.0, 0.0
        while s + window <= self.length + 1e-9:
            best = max(best, abs(math.degrees(wrap(self.heading(s + window) - self.heading(s)))))
            s += step
        return best


# ---- map --------------------------------------------------------------------------------------------------------------------------------
_A, _F = 6378137.0, 1.0 / 298.257223563


def utm_forward(lat, lon, zone):
    """WGS84 latitude/longitude (deg) to UTM easting/northing (northern hemisphere), Krueger series to 6th order (Karney 2011), sub-mm"""
    n = _F / (2.0 - _F)
    e = math.sqrt(_F * (2.0 - _F))
    A = _A / (1.0 + n) * (1.0 + n ** 2 / 4.0 + n ** 4 / 64.0 + n ** 6 / 256.0)
    al = (0.0,
          n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16 + 41 * n ** 4 / 180 - 127 * n ** 5 / 288 + 7891 * n ** 6 / 37800,
          13 * n ** 2 / 48 - 3 * n ** 3 / 5 + 557 * n ** 4 / 1440 + 281 * n ** 5 / 630 - 1983433 * n ** 6 / 1935360,
          61 * n ** 3 / 240 - 103 * n ** 4 / 140 + 15061 * n ** 5 / 26880 + 167603 * n ** 6 / 181440,
          49561 * n ** 4 / 161280 - 179 * n ** 5 / 168 + 6601661 * n ** 6 / 7257600,
          34729 * n ** 5 / 80640 - 3418889 * n ** 6 / 1995840,
          212378941 * n ** 6 / 319334400)
    phi = math.radians(lat)
    lam = math.radians(lon - (zone * 6 - 183))
    t = math.sinh(math.atanh(math.sin(phi)) - e * math.atanh(e * math.sin(phi)))
    xi_p = math.atan2(t, math.cos(lam))
    eta_p = math.atanh(math.sin(lam) / math.sqrt(1.0 + t * t))
    xi = xi_p + sum(al[j] * math.sin(2 * j * xi_p) * math.cosh(2 * j * eta_p) for j in range(1, 7))
    eta = eta_p + sum(al[j] * math.cos(2 * j * xi_p) * math.sinh(2 * j * eta_p) for j in range(1, 7))
    return 500000.0 + 0.9996 * A * eta, 0.9996 * A * xi


def mgrs_square_origin(grid):
    """'54SVE' -> (zone 54, easting 400000, northing of the square modulo 2000 km)"""
    zone, col, row = int(grid[:2]), grid[3], grid[4]
    s = (zone - 1) % 6 + 1
    e0 = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")[(s - 1) % 3].index(col) + 1
    k = ("ABCDEFGHJKLMNPQRSTUV".index(row) - (5 if s % 2 == 0 else 0)) % 20
    return zone, e0 * 100000.0, k * 100000.0


def mgrs_local(lat, lon, grid=DEFAULT_GRID):
    zone, e0, n0 = mgrs_square_origin(grid)
    E, N = utm_forward(lat, lon, zone)
    return E - e0, (N - n0) % 2000000.0


def _resample(pts, n):
    s = [0.0]
    for a, b in zip(pts, pts[1:]):
        s.append(s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    out, i = [], 0
    for k in range(n):
        target = s[-1] * k / (n - 1)
        while i < len(s) - 2 and s[i + 1] < target:
            i += 1
        seg = s[i + 1] - s[i]
        u = 0.0 if seg <= 0 else (target - s[i]) / seg
        a, b = pts[i], pts[i + 1]
        out.append(tuple(a[j] + u * (b[j] - a[j]) for j in range(3)))
    return out


class Lane:
    __slots__ = ("id", "left", "right", "centre", "path", "length", "succ", "pred", "subtype", "turn_direction", "tags", "poly")

    def __init__(self, lid, left, right, tags):
        self.id, self.left, self.right, self.tags = lid, left, right, tags
        self.subtype = tags.get("subtype", "")
        self.turn_direction = tags.get("turn_direction")
        self.succ, self.pred = [], []


class LaneMap:
    """lanelets of an OSM Lanelet2 map in the map frame. Only vehicle lanes (subtype road/highway) take part in routing."""

    def __init__(self, nodes, lanes, grid):
        self.nodes, self.lanes, self.grid = nodes, lanes, grid
        self.roads = sorted(i for i, ll in lanes.items() if ll.subtype in ("road", "highway"))

    @classmethod
    def from_osm(cls, path, grid=None):
        root = ET.parse(path).getroot()
        nodes, codes = {}, set()
        raw = []
        for nd in root.iter("node"):
            tags = {t.get("k"): t.get("v") for t in nd.iter("tag")}
            if "mgrs_code" in tags:
                codes.add(tags["mgrs_code"][:5])
            raw.append((int(nd.get("id")), float(nd.get("lat")), float(nd.get("lon")), tags))
        need_grid = any(not ("local_x" in tags and "local_y" in tags) for _, _, _, tags in raw)
        if grid is None and need_grid:
            if len(codes) != 1:
                raise ValueError(f"cannot tell the MGRS grid square of {path} (mgrs_code tags: {sorted(codes) or 'none'}); pass it")
            grid = codes.pop()
        for nid, lat, lon, tags in raw:
            if "local_x" in tags and "local_y" in tags:
                x, y = float(tags["local_x"]), float(tags["local_y"])
            else:
                x, y = mgrs_local(lat, lon, grid)
            nodes[nid] = (x, y, float(tags.get("ele", 0.0)))
        ways = {int(w.get("id")): [int(r.get("ref")) for r in w.iter("nd")] for w in root.iter("way")}
        lanes = {}
        for rel in root.iter("relation"):
            tags = {t.get("k"): t.get("v") for t in rel.iter("tag")}
            if tags.get("type") != "lanelet":
                continue
            mem = {m.get("role"): int(m.get("ref")) for m in rel.iter("member") if m.get("type") == "way"}
            if "left" not in mem or "right" not in mem or mem["left"] not in ways or mem["right"] not in ways:
                continue
            left, right = list(ways[mem["left"]]), list(ways[mem["right"]])
            P = lambda k: nodes[k]  # noqa: E731
            d = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])  # noqa: E731
            # bounds stored against each other: the right one is turned (46 lanelets of the sample map); then the direction is the one in
            # which the left bound lies on the left
            if d(P(left[0]), P(right[0])) + d(P(left[-1]), P(right[-1])) > d(P(left[0]), P(right[-1])) + d(P(left[-1]), P(right[0])):
                right.reverse()
            ll = Lane(int(rel.get("id")), left, right, tags)
            cls._geometry(ll, nodes)
            lm, rm = nodes[left[len(left) // 2]], nodes[right[len(right) // 2]]
            th = ll.path.heading(ll.length / 2.0)
            if math.cos(th) * (lm[1] - rm[1]) - math.sin(th) * (lm[0] - rm[0]) < 0:
                ll.left, ll.right = left[::-1], right[::-1]
                cls._geometry(ll, nodes)
            lanes[ll.id] = ll
        m = cls(nodes, lanes, grid)
        m._link()
        return m

    @staticmethod
    def _geometry(ll, nodes):
        L = [nodes[k] for k in ll.left]
        R = [nodes[k] for k in ll.right]
        n = max(len(L), len(R), 2) * 3
        a, b = _resample(L, n), _resample(R, n)
        ll.centre = [tuple((p[j] + q[j]) / 2.0 for j in range(3)) for p, q in zip(a, b)]
        ll.path = Path(ll.centre)
        ll.length = ll.path.length
        ll.poly = [(p[0], p[1]) for p in L] + [(p[0], p[1]) for p in reversed(R)]

    def _link(self):
        starts = {}
        for i in self.roads:
            ll = self.lanes[i]
            starts.setdefault((ll.left[0], ll.right[0]), []).append(i)
        for i in self.roads:
            ll = self.lanes[i]
            for j in starts.get((ll.left[-1], ll.right[-1]), []):
                if j != i:
                    ll.succ.append(j)
                    self.lanes[j].pred.append(i)
        for ll in self.lanes.values():
            ll.succ.sort()
            ll.pred.sort()

    # ---- queries --------------------------------------------------------------------------------------------------------------------
    def nearest_lane(self, x, y, yaw=None, max_turn=math.radians(60.0), ids=None):
        """(lane id, s, l, distance) of the vehicle lane whose centre line is nearest to (x, y) and whose heading there fits yaw"""
        best = None
        for i in (ids if ids is not None else self.roads):
            ll = self.lanes[i]
            s, l, th, d = ll.path.project(x, y)
            if yaw is not None and abs(wrap(ll.path.heading(s) - yaw)) > max_turn:
                continue
            if best is None or d < best[3]:
                best = (i, s, l, d)
        return best

    def lanes_at(self, x, y):
        """vehicle lanes whose polygon contains (x, y)"""
        out = []
        for i in self.roads:
            poly = self.lanes[i].poly
            inside = False
            for k in range(len(poly)):
                (x1, y1), (x2, y2) = poly[k], poly[k - 1]
                if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
            if inside:
                out.append(i)
        return out

    def side_info(self, path, s, l, yaw_ref=None):
        """what is at lateral offset l from the path at s: 'same' (a lane in the same direction), 'opposite', or 'none' (off the road)"""
        x, y, _, th = path.to_world(s, l)
        th = path.heading(s) if yaw_ref is None else yaw_ref
        ids = self.lanes_at(x, y)
        if not ids:
            return "none", []
        kinds = []
        for i in ids:
            ll = self.lanes[i]
            ls, _, _, _ = ll.path.project(x, y)
            kinds.append("same" if math.cos(wrap(ll.path.heading(ls) - th)) > 0 else "opposite")
        return ("same" if "same" in kinds else "opposite"), ids

    def upstream(self, lid, need):
        """longest distance (capped at need) that can be driven INTO lanelet lid along predecessors"""
        return self._reach(lid, need, "pred")

    def downstream(self, lid, need):
        return self._reach(lid, need, "succ")

    def _reach(self, lid, need, attr):
        best, stack = 0.0, [(lid, 0.0, (lid,))]
        while stack:
            i, d, seen = stack.pop()
            best = max(best, d)
            if best >= need:
                return need
            for j in getattr(self.lanes[i], attr):
                if j not in seen:
                    stack.append((j, d + self.lanes[j].length, seen + (j,)))
        return best

    def shortest(self, a, b):
        """lanelet ids of the shortest successor chain from a to b (both included), or None"""
        if a == b:
            return [a]
        dist, prev, pq = {a: 0.0}, {}, [(0.0, a)]
        while pq:
            d, i = heapq.heappop(pq)
            if i == b:
                break
            if d > dist.get(i, 1e18):
                continue
            for j in self.lanes[i].succ:
                nd = d + self.lanes[i].length
                if nd < dist.get(j, 1e18):
                    dist[j], prev[j] = nd, i
                    heapq.heappush(pq, (nd, j))
        if b not in prev:
            return None
        out = [b]
        while out[-1] != a:
            out.append(prev[out[-1]])
        return out[::-1]

    def route_path(self, ids, start_xy, goal_xy):
        """centre line along the lanelets ids, from the projection of start_xy on the first to the projection of goal_xy on the last.
        A lateral jump between consecutive lanelets (a lane change inside the route) is joined by a straight piece."""
        pts = []
        for i in ids:
            c = self.lanes[i].centre
            if pts and math.hypot(c[0][0] - pts[-1][0], c[0][1] - pts[-1][1]) < 0.5:
                c = c[1:]
            pts += c
        full = Path(pts)
        s0 = self.lanes[ids[0]].path.project(*start_xy)[0]
        tail = sum(self.lanes[i].length for i in ids[:-1])
        s1 = tail + self.lanes[ids[-1]].path.project(*goal_xy)[0]
        return sub_path(full, s0, s1)

    def pose_on(self, lid, s):
        x, y, z, th = self.lanes[lid].path.pose_at(s)
        return [round(x, 3), round(y, 3), round(z, 3), round(th, 5)]


def sub_path(path, s0, s1, step=1.0):
    s0, s1 = max(0.0, s0), min(path.length, s1)
    if s1 - s0 < 0.5:
        raise ValueError(f"empty route piece ({s0:.1f}..{s1:.1f} m)")
    pts = [path.point(s0)]
    for i, s in enumerate(path.s):
        if s0 + 1e-6 < s < s1 - 1e-6:
            pts.append(path.pts[i])
    pts.append(path.point(s1))
    return Path(pts)


# ---- route picking --------------------------------------------------------------------------------------------------------------------
def _usable(lm, lid, min_len):
    ll = lm.lanes[lid]
    return ll.turn_direction is None and ll.length >= min_len


def pick_route(lm, seed, min_len=250.0, max_len=450.0, edge_margin=20.0, require_turn_deg=45.0, avoid=None, avoid_radius=NON_DRIVING_RADIUS_M,
               max_starts=400):
    """an arbitrary but reproducible (seeded) route: start lanelet, goal reachable along successors with a route length in [min_len, max_len],
    one checkpoint lanelet on the way (near the middle), at least one stretch turning by require_turn_deg over 25 m (0 = no turn needed).
    Start, checkpoint and goal are lane centre points with the lane heading, never on an intersection lanelet (turn_direction tag).
    Refused starts: less than edge_margin metres of road behind them (map edge), within avoid_radius of a known non-driving start.
    Refused goals: less than edge_margin metres of road after them (dead end). Returns a dict or raises ValueError."""
    avoid = KNOWN_NON_DRIVING_STARTS if avoid is None else avoid
    rng = random.Random(seed)
    starts = [i for i in lm.roads if _usable(lm, i, 12.0)]
    rng.shuffle(starts)
    tried = 0
    for a in starts[:max_starts]:
        tried += 1
        A = lm.lanes[a]
        sa = max(4.0, min(A.length - 4.0, A.length * 0.5))
        pa = lm.pose_on(a, sa)
        if any(math.hypot(pa[0] - ax, pa[1] - ay) < avoid_radius for ax, ay in avoid):
            continue
        if lm.upstream(a, edge_margin) + sa < edge_margin:
            continue
        # distances from the start point to the start of every reachable lanelet
        dist, pq = {a: -sa}, [(-sa, a)]
        while pq:
            d, i = heapq.heappop(pq)
            if d > dist[i] or d > max_len:
                continue
            for j in lm.lanes[i].succ:
                nd = d + lm.lanes[i].length
                if nd < dist.get(j, 1e18):
                    dist[j] = nd
                    heapq.heappush(pq, (nd, j))
        cands = []
        for g in sorted(dist):
            if g == a or not _usable(lm, g, 12.0):
                continue
            G = lm.lanes[g]
            sg = max(4.0, min(G.length - 4.0, G.length * 0.5))
            L = dist[g] + sg
            if not (min_len <= L <= max_len):
                continue
            if lm.downstream(g, edge_margin) + (G.length - sg) < edge_margin:
                continue
            cands.append((g, sg, L))
        rng.shuffle(cands)
        for g, sg, L in cands:
            ids = lm.shortest(a, g)
            if ids is None or len(set(ids)) != len(ids):
                continue
            pg = lm.pose_on(g, sg)
            path = lm.route_path(ids, pa[:2], pg[:2])
            turn = path.max_turn_deg()
            if turn < require_turn_deg:
                continue
            # checkpoint: a non-intersection lanelet strictly inside the route, its middle nearest to a random fraction of the length
            frac = rng.uniform(0.35, 0.65)
            inner, acc = [], -sa
            for k, i in enumerate(ids):
                ll = lm.lanes[i]
                if 0 < k < len(ids) - 1 and _usable(lm, i, 8.0):
                    inner.append((abs(acc + ll.length / 2.0 - frac * L), i, acc + ll.length / 2.0))
                acc += ll.length
            if not inner:
                continue
            _, c, sc = min(inner)
            return {"seed": seed, "start_lanelet": a, "checkpoint_lanelet": c, "goal_lanelet": g, "lanelets": ids,
                    "start": pa, "checkpoints": [lm.pose_on(c, lm.lanes[c].length / 2.0)], "goal": pg,
                    "length_m": round(path.length, 1), "checkpoint_s_m": round(sc, 1), "max_turn_deg_per_25m": round(turn, 1),
                    "starts_tried": tried, "rule": f"start/goal/checkpoint = lane centre, lane heading; route {min_len:.0f}-{max_len:.0f} m; "
                                                   f">= {edge_margin:.0f} m of road before the start and after the goal; "
                                                   f"turn >= {require_turn_deg:.0f} deg; seed {seed}"}
    raise ValueError(f"no route found with seed {seed} ({tried} starts tried)")


# ---- scenario ---------------------------------------------------------------------------------------------------------------------------
def parse_pose(v):
    """[x, y, z, yaw] or "x y z yaw" -> tuple of 4 floats"""
    if isinstance(v, str):
        v = v.replace(",", " ").split()
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise ValueError(f"a pose is 4 numbers x y z yaw, got {v!r}")
    out = tuple(float(x) for x in v)
    if not all(math.isfinite(x) for x in out):
        raise ValueError(f"a pose must be finite, got {v!r}")
    return out


def kind_label(kind, cls):
    return KINDS[kind]["label"].format(cls=cls.capitalize(), cls_l=cls.lower())


def validate_scenario(sc, allow_hard=False):
    """check a scenario dict. Returns (normalised copy, list of errors). The copy has poses as tuples and every default filled in."""
    errs = []
    if not isinstance(sc, dict):
        return None, ["the scenario must be a JSON object"]
    out = copy.deepcopy(sc)
    for k in sorted(set(sc) - TOP_KEYS):
        errs.append(f"unknown top-level key {k!r}")
    for key in ("start", "goal"):
        if key not in sc:
            errs.append(f"missing {key!r}")
            continue
        try:
            out[key] = parse_pose(sc[key])
        except (ValueError, TypeError) as e:
            errs.append(f"{key}: {e}")
    cps = sc.get("checkpoints", [])
    if not isinstance(cps, list):
        errs.append("checkpoints must be a list of poses")
        cps = []
    out["checkpoints"] = []
    for k, c in enumerate(cps):
        try:
            out["checkpoints"].append(parse_pose(c))
        except (ValueError, TypeError) as e:
            errs.append(f"checkpoints[{k}]: {e}")
    if isinstance(out.get("start"), tuple):
        for bx, by in KNOWN_NON_DRIVING_STARTS:
            d = math.hypot(out["start"][0] - bx, out["start"][1] - by)
            if d < NON_DRIVING_RADIUS_M:
                errs.append(f"start is {d:.1f} m from ({bx}, {by}), a known start from which the Diffusion Planner did not drive "
                            f"(2026-11-24, cause unknown); pick another start")
    for k, default, lo in (("traffic", 0, 0), ("timeout_s", 420.0, 10.0), ("stuck_s", 40.0, 5.0)):
        v = sc.get(k, default)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v < lo:
            errs.append(f"{k} must be a number >= {lo}, got {v!r}")
        out[k] = v
    ivs = sc.get("interventions", [])
    if not isinstance(ivs, list):
        return out, errs + ["interventions must be a list"]
    names, last_trig, norm = set(), None, []
    for k, iv in enumerate(ivs):
        where = f"interventions[{k}]"
        if not isinstance(iv, dict):
            errs.append(f"{where} must be an object")
            continue
        n = dict(iv)
        where = f"{where} ({iv.get('name', '?')})"
        for key in sorted(set(iv) - IV_KEYS):
            errs.append(f"{where}: unknown key {key!r}")
        for key in ("name", "kind", "trigger"):
            if key not in iv:
                errs.append(f"{where}: missing {key!r}")
        kind = iv.get("kind")
        if kind is not None and kind not in KINDS:
            errs.append(f"{where}: unknown kind {kind!r} (known: {', '.join(sorted(KINDS))})")
            kind = None
        if iv.get("name") in names:
            errs.append(f"{where}: duplicate name")
        names.add(iv.get("name"))
        if kind is not None:
            meta = KINDS[kind]
            n["category"] = meta["category"]
            if meta["category"] == "hard" and not allow_hard:
                errs.append(f"{where}: kind {kind!r} is category 'hard' ({meta['evidence']}); it is used only on request: --allow-hard")
            cls = iv.get("class", meta["classes"][0])
            if cls not in meta["classes"]:
                errs.append(f"{where}: class {cls!r} is not allowed for {kind} (allowed: {', '.join(meta['classes'])})")
                cls = meta["classes"][0]
            n["class"] = cls
            shape = SHAPES[cls]
            size = iv.get("size", list(shape[1:]))
            if not (isinstance(size, list) and len(size) == 3 and all(isinstance(v, (int, float)) and v > 0 for v in size)):
                errs.append(f"{where}: size must be [length, width, height] > 0")
                size = list(shape[1:])
            n["size"] = [float(v) for v in size]
            pl = dict(PLACEMENT_DEFAULTS[kind])
            given = iv.get("placement", {})
            if not isinstance(given, dict):
                errs.append(f"{where}: placement must be an object")
                given = {}
            for key in sorted(set(given) - PLACEMENT_KEYS):
                errs.append(f"{where}: unknown placement key {key!r}")
            pl.update(given)
            for key, v in pl.items():
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                    errs.append(f"{where}: placement.{key} must be a number")
            n["placement"] = pl
            v = iv.get("speed_mps", SPEED_DEFAULTS[kind])
            if not isinstance(v, (int, float)) or v < 0 or v > 15:
                errs.append(f"{where}: speed_mps must be 0..15")
                v = SPEED_DEFAULTS[kind]
            if meta["motion"] in ("cross", "route") and kind != "lead_car_slow" and v <= 0.05:
                errs.append(f"{where}: {kind} needs speed_mps > 0")
            if kind == "lead_car_slow" and v <= 0.05:
                errs.append(f"{where}: a lead car with speed 0 is a stationary object in the lane: use blocked_in_lane (category hard)")
            if meta["motion"] == "static" and v != 0:
                errs.append(f"{where}: {kind} is stationary, speed_mps must be 0")
            n["speed_mps"] = float(v)
            if kind in ("ped_cross", "bus_cross") and abs(pl.get("lateral_m", 0) or 0) < 2.0:
                errs.append(f"{where}: a crossing object must start beside the lane (|placement.lateral_m| >= 2)")
            if kind == "parked_beside":
                half = n["size"][1] / 2.0
                if abs(pl["lateral_m"]) - half < LANE_HALF_W + 0.2:
                    errs.append(f"{where}: lateral_m {pl['lateral_m']} puts the parked object into the ego lane (needs |l| - width/2 >= "
                                f"{LANE_HALF_W + 0.2:.1f} m); a stationary object in the lane is blocked_in_lane (hard)")
            if kind == "blocked_in_lane" and abs(pl["lateral_m"]) > 1.0:
                errs.append(f"{where}: blocked_in_lane is IN the lane (|lateral_m| <= 1)")
            enters = kind in ("car_cut_in", "lead_car_slow")
            if "turn_radius_m" in given:
                r = given["turn_radius_m"]
                if not enters:
                    errs.append(f"{where}: placement.turn_radius_m is only for car_cut_in / lead_car_slow (turning in from a side street)")
                elif not isinstance(r, (int, float)) or not 3.0 <= r <= 30.0:
                    errs.append(f"{where}: placement.turn_radius_m must be 3..30 m")
            if "merge_m" in given and (not enters or not isinstance(given["merge_m"], (int, float)) or given["merge_m"] <= 0):
                errs.append(f"{where}: placement.merge_m (> 0) is only for car_cut_in / lead_car_slow")
            if kind == "lead_car_slow" and abs(pl.get("lateral_m", 0) or 0) > 1e-6 and "merge_m" not in pl and "turn_radius_m" not in pl:
                errs.append(f"{where}: a lead car that starts beside the lane (lateral_m != 0) needs placement.merge_m or turn_radius_m")
            ex = iv.get("exit_turn")
            if ex is not None:
                if not enters:
                    errs.append(f"{where}: exit_turn is only for car_cut_in / lead_car_slow")
                elif not (isinstance(ex, dict) and set(ex) == {"at_s", "side", "radius_m"} and ex["side"] in ("left", "right")
                          and isinstance(ex["at_s"], (int, float)) and isinstance(ex["radius_m"], (int, float)) and 3.0 <= ex["radius_m"] <= 30.0):
                    errs.append(f"{where}: exit_turn must be {{\"at_s\": s, \"side\": \"left\"|\"right\", \"radius_m\": 3..30}}")
                else:
                    if "exit_speed_mps" in iv:
                        errs.append(f"{where}: give exit_turn or exit_speed_mps, not both")
                    if "at_s" in pl and ex["at_s"] <= pl["at_s"] + (pl.get("turn_radius_m") or pl.get("merge_m") or 0.0):
                        errs.append(f"{where}: exit_turn.at_s must be after the point where it is in the lane")
            if kind in ("lead_car_slow", "car_cut_in", "oncoming_bus", "blocked_in_lane") and "at_s" not in pl and pl.get("ahead_m", 0) <= 0:
                errs.append(f"{where}: placement.ahead_m must be > 0 (or give placement.at_s)")
            lab = iv.get("label", kind_label(kind, cls))
            if not isinstance(lab, str) or not lab.strip() or len(lab) > 60:
                errs.append(f"{where}: label must be a short text (it says what the OBJECT does; what the ego does is always computed)")
                lab = kind_label(kind, cls)
            elif any(w in lab.lower() for w in ("ego", "yield", "follow", "evade", "avoid", "swerve")):
                errs.append(f"{where}: label {lab!r} must describe the object only; words about the ego's behaviour are added from measurements")
            n["label"] = lab
            # removal happens out of the video frame: behind >= OFFSCREEN_M, ahead >= APPEAR_MIN_M (see removal_reason)
            for key, default, lo in (("lifetime_s", 60.0, 1.0), ("remove_behind_m", OFFSCREEN_M, OFFSCREEN_M),
                                     ("remove_ahead_m", 90.0, APPEAR_MIN_M)):
                v = iv.get(key, default)
                if not isinstance(v, (int, float)) or isinstance(v, bool) or v < lo:
                    errs.append(f"{where}: {key} must be >= {lo:g}" + (" (removal must happen outside the video frame)" if lo > 1 else ""))
                    v = default
                n[key] = float(v)
            for key in ("travel_m", "exit_speed_mps"):
                if key in iv and (not isinstance(iv[key], (int, float)) or iv[key] < 0):
                    errs.append(f"{where}: {key} must be >= 0")
        trig = iv.get("trigger")
        s_trig = None
        if isinstance(trig, dict) and set(trig) == {"when_ego_passes_s"} and isinstance(trig["when_ego_passes_s"], (int, float)):
            s_trig = float(trig["when_ego_passes_s"])
            if s_trig < 0:
                errs.append(f"{where}: trigger.when_ego_passes_s must be >= 0")
        elif "trigger" in iv:
            errs.append(f"{where}: trigger must be {{\"when_ego_passes_s\": <metres along the route>}}")
        if s_trig is not None:
            if last_trig is not None and s_trig < last_trig:
                errs.append(f"{where}: triggers must not decrease in list order ({s_trig} after {last_trig})")
            last_trig = s_trig
            n["trigger_s"] = s_trig
        if kind is not None:
            _check_appear(iv, n, kind, s_trig, where, errs)
        norm.append(n)
    out["interventions"] = norm
    return out, errs


def _check_appear(iv, n, kind, s_trig, where, errs):
    """when the object appears (n['appear']: 'at_start' = before AUTO, or the ego s) and the rule that keeps vehicles and parked objects
    from popping into the video frame: appearing while driving, they appear at least APPEAR_MIN_M ahead of the ego. Crossing objects
    (pedestrians, a crossing bus) appear with their trigger at the road edge; that pop-in is accepted and documented."""
    motion = KINDS[kind]["motion"]
    ap = iv.get("appear")
    if ap is not None and motion == "cross":
        errs.append(f"{where}: 'appear' is for vehicles and parked objects; a crossing object appears with its trigger")
        return
    if ap is None:
        n["appear"] = s_trig
    elif ap == "at_start":
        n["appear"] = "at_start"
    elif isinstance(ap, dict) and set(ap) == {"when_ego_passes_s"} and isinstance(ap["when_ego_passes_s"], (int, float)) \
            and not isinstance(ap["when_ego_passes_s"], bool) and ap["when_ego_passes_s"] >= 0:
        n["appear"] = float(ap["when_ego_passes_s"])
        if s_trig is not None and n["appear"] > s_trig:
            errs.append(f"{where}: appear ({n['appear']:g}) must not be after the trigger ({s_trig:g}): it starts moving at the trigger")
    else:
        errs.append(f"{where}: appear must be \"at_start\" or {{\"when_ego_passes_s\": <metres along the route>}}")
        return
    if motion == "cross" or n["appear"] in ("at_start", None):
        return
    pl = n["placement"]
    if "at_s" in pl:
        dist = pl["at_s"] - n["appear"]
        if dist < APPEAR_MIN_M:
            errs.append(f"{where}: it would appear {dist:.0f} m ahead of the ego, inside the video frame; appear at least {APPEAR_MIN_M:.0f} m "
                        f"before it (appear.when_ego_passes_s <= {pl['at_s'] - APPEAR_MIN_M:g}) or \"appear\": \"at_start\"")
    elif pl.get("ahead_m", 0) < APPEAR_MIN_M:
        errs.append(f"{where}: ahead_m {pl.get('ahead_m', 0):g} would make it appear inside the video frame; use ahead_m >= {APPEAR_MIN_M:.0f}, "
                    f"or placement.at_s with an earlier 'appear'")


def scenario_route(lm, sc, max_off=2.0):
    """the lanelets a route start -> checkpoints -> goal takes along successors (no lane changes) and its centre line.
    Raises ValueError when a pose is not on a vehicle lane with a fitting heading, or a lanelet is not reachable from the previous one."""
    pts = [sc["start"]] + list(sc["checkpoints"]) + [sc["goal"]]
    lanes = []
    for k, p in enumerate(pts):
        hit = lm.nearest_lane(p[0], p[1], p[3])
        if hit is None or hit[3] > max_off:
            raise ValueError(f"pose {k} ({p[0]:.1f}, {p[1]:.1f}, yaw {p[3]:+.2f}) is not on a vehicle lane with that heading "
                             f"(nearest: {None if hit is None else f'lanelet {hit[0]}, {hit[3]:.1f} m off'})")
        lanes.append(hit[0])
    ids = [lanes[0]]
    for a, b in zip(lanes, lanes[1:]):
        if a == b:
            continue
        seg = lm.shortest(a, b)
        if seg is None:
            raise ValueError(f"lanelet {b} cannot be reached from lanelet {a} along the lanes (no lane changes considered)")
        ids += seg[1:]
    return ids, lm.route_path(ids, sc["start"][:2], sc["goal"][:2])


def timeline(sc, path, v_cruise=4.2):
    """where each intervention is expected to appear, if the ego passes its trigger at v_cruise (planning aid; the real take uses the
    ego's actual position and speed at the trigger)"""
    out = []
    for iv in sc["interventions"]:
        if iv.get("trigger_s") is None:
            continue
        ap = iv.get("appear", iv["trigger_s"])
        s_ap = 0.0 if ap == "at_start" else (iv["trigger_s"] if ap is None else ap)
        p = spawn_plan(iv, path, s_ap, 0.0 if ap == "at_start" else v_cruise, 0.0)
        x, y, _, yaw, v, s_ref = plan_state(p, 0.0)
        out.append({"name": iv["name"], "kind": iv["kind"], "category": iv["category"], "class": iv["class"], "appear": ap,
                    "trigger_s": iv["trigger_s"], "object_s": round(s_ref, 1), "distance_from_ego_at_appearance_m": round(math.hypot(
                        x - path.pose_at(s_ap)[0], y - path.pose_at(s_ap)[1]), 1),
                    "object_xy": [round(x, 1), round(y, 1)], "object_yaw": round(yaw, 3), "speed_mps": iv["speed_mps"],
                    "label": iv["label"], "evidence": KINDS[iv["kind"]]["evidence"]})
    return out


def check_appear_distances(sc, path):
    """the frame rule with the real geometry: a vehicle or parked object that appears while driving must be at least APPEAR_MIN_M from
    the ego in a STRAIGHT LINE too (around a bend, 75 m along the route can be much closer in the picture). Returns errors."""
    errs = []
    for iv in sc["interventions"]:
        ap = iv.get("appear")
        if KINDS[iv["kind"]]["motion"] == "cross" or ap in ("at_start", None):
            continue
        p = spawn_plan(iv, path, ap, 4.2, 0.0, moving=False)
        x, y = plan_state(p, 0.0)[:2]
        ex, ey = path.pose_at(ap)[:2]
        d = math.hypot(x - ex, y - ey)
        if d < APPEAR_MIN_M:
            errs.append(f"{iv['name']}: appears {d:.0f} m from the ego in a straight line (route distance {p['s_ref'] - ap:.0f} m), "
                        f"inside the video frame; needs >= {APPEAR_MIN_M:.0f} m")
    return errs


# the RViz window chrome around the 3D render panel, in pixels (left, right, top, bottom): measured on frame40.png of the first real take
# (2026-11-25, 1920x1080, Qt in the Autoware image): menu bar + tool bar 71 px, status bar 38 px, dock handles 25 px on each side
CHROME = (25, 25, 71, 38)
RENDER_BG = (15, 20, 23)                                  # 'Background Color' of autoware.rviz: the padding blends into the scene


def crop_box(width, height, chrome=CHROME):
    """(crop_w, crop_h, x, y, pad_x, pad_y) that cut the 3D render panel out of a width x height RViz window and centre it in a
    width x height video (even sizes for yuv420p; the panel keeps its pixels, nothing is scaled)"""
    left, right, top, bottom = chrome
    cw = (width - left - right) // 2 * 2
    ch = (height - top - bottom) // 2 * 2
    return cw, ch, left, top, (width - cw) // 2, (height - ch) // 2


def crop_filter(width, height, chrome=CHROME):
    cw, ch, x, y, px, py = crop_box(width, height, chrome)
    return f"crop={cw}:{ch}:{x}:{y},pad={width}:{height}:{px}:{py}:color=0x{RENDER_BG[0]:02x}{RENDER_BG[1]:02x}{RENDER_BG[2]:02x}"


def caption_in_frame(width, height, span_m, offset_y_m, text_m, chrome=CHROME):
    """does a caption offset_y_m below (< 0) the ego, text_m high, lie inside the cropped panel of the top-down view (span_m across the
    window width, the ego at the panel centre)? returns (inside, pixels from the panel centre, half panel height)"""
    ppm = width / float(span_m)
    cw, ch = crop_box(width, height, chrome)[:2]
    dy = abs(offset_y_m) * ppm + text_m * ppm / 2.0
    return dy < ch / 2.0, dy, ch / 2.0


def check_against_route(sc, route_len):
    """errors for interventions that cannot happen on a route of route_len metres"""
    errs = []
    for iv in sc["interventions"]:
        t = iv.get("trigger_s")
        if t is not None and t > route_len - 10.0:
            errs.append(f"{iv['name']}: trigger at s={t:.0f} m is not before the last 10 m of the {route_len:.0f} m route")
        at = iv.get("placement", {}).get("at_s")
        if at is not None and not (0.0 <= at <= route_len):
            errs.append(f"{iv['name']}: placement.at_s={at:.0f} m is outside the {route_len:.0f} m route")
    return errs


# ---- spawning and motion ------------------------------------------------------------------------------------------------------------------
def spawn_plan(iv, path, s_ego, v_ego, t_now, v_floor=2.0, moving=True):
    """where and how an intervention object appears when the ego (base_link at arc length s_ego, speed v_ego) passes its trigger
    (or its 'appear' point: then moving=False, the object stands at its start pose until start_motion(plan, t) at the trigger).
    Returns a plan dict; plan_state(plan, t) gives the object's pose and speed at any later time t.
      cross   (ped_cross, bus_cross): starts lateral_m beside the route and walks/drives across it (heading_rel default: towards the other side);
              its centre reaches the route centre line ahead_m in front of where the ego would be by then (like ped_cross_1 of
              obstacle_scenario.py: s = s_ego + max(v_ego, 2) * |l| / v + ahead_m). Straight line, world-fixed heading.
      route   (lead_car_slow, car_cut_in, oncoming_bus): moves along the route centre line, s(t) at speed_mps (oncoming: s decreasing,
              heading reversed); car_cut_in moves from lateral_m to the lane centre over merge_m metres (smooth step). After travel_m metres
              (if given) it speeds up to exit_speed_mps at 1.5 m/s^2.
      static  (parked_beside, blocked_in_lane): at s = placement.at_s if given, else s_ego + ahead_m."""
    kind = iv["kind"]
    pl = iv["placement"]
    motion = KINDS[kind]["motion"]
    v = iv["speed_mps"]
    l0 = float(pl.get("lateral_m", 0.0))
    plan = {"name": iv["name"], "kind": kind, "class": iv["class"], "size": iv["size"], "motion": motion, "t0": t_now if moving else None,
            "t_appear": t_now, "v": v, "s_ego_at_spawn": s_ego, "v_ego_at_spawn": v_ego, "path": path}
    if motion == "cross":
        side = 1.0 if l0 >= 0 else -1.0
        hrel = math.radians(pl["heading_rel_deg"]) if "heading_rel_deg" in pl else -side * math.pi / 2.0
        t_cross = abs(l0) / max(v, 0.1)
        s_c = s_ego + max(v_ego, v_floor) * t_cross + pl["ahead_m"]
        x, y, z, yaw = path.to_world(s_c, l0, hrel)
        plan.update(x0=x, y0=y, z0=z, yaw=yaw, s_ref=s_c, l0=l0, t_cross_s=round(t_cross, 2))
    elif motion == "route":
        sign = -1.0 if kind == "oncoming_bus" else 1.0
        s0 = pl["at_s"] if "at_s" in pl else s_ego + pl["ahead_m"]
        enters = kind in ("car_cut_in", "lead_car_slow") and abs(l0) > 1e-6
        l1 = 0.0 if enters else l0
        turn_r = float(pl["turn_radius_m"]) if enters and "turn_radius_m" in pl else 0.0
        merge = float(pl.get("merge_m", 0.0)) if enters and not turn_r else 0.0
        plan.update(s0=s0, l0=l0, l1=l1, sign=sign, merge_m=merge, turn_r=turn_r, exit_turn=iv.get("exit_turn"),
                    travel_m=iv.get("travel_m"), exit_v=iv.get("exit_speed_mps"), s_ref=s0)
    else:
        s0 = pl["at_s"] if "at_s" in pl else s_ego + pl["ahead_m"]
        hrel = math.radians(pl.get("heading_rel_deg", 0.0))
        x, y, z, yaw = path.to_world(s0, l0, hrel)
        plan.update(x0=x, y0=y, z0=z, yaw=yaw, s_ref=s0, l0=l0)
    return plan


def turn_in(s0, l0, l1, radius, d):
    """a vehicle turning in from a side street, in route coordinates, after d metres of its own path: it starts at (s0, l0) pointing
    across the road towards l1, drives straight until it is `radius` from l1, then a quarter circle of that radius into the lane
    (ending at s0 + radius, l1, heading along the route), then along the lane. Returns (s, l, heading relative to the route)."""
    side = 1.0 if l1 > l0 else -1.0
    r = min(radius, abs(l1 - l0))
    d_a = abs(l1 - l0) - r
    arc = 0.5 * math.pi * r
    if d < d_a:
        return s0, l0 + side * d, side * 0.5 * math.pi
    if d < d_a + arc:
        phi = (d - d_a) / r
        return s0 + r * (1.0 - math.cos(phi)), l0 + side * (d_a + r * math.sin(phi)), side * (0.5 * math.pi - phi)
    return s0 + r + (d - d_a - arc), l1, 0.0


def _smoothstep(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _route_progress(plan, dt):
    """distance travelled along the route and the speed after dt seconds (constant speed, then the exit acceleration)"""
    v, travel, exit_v, acc = plan["v"], plan.get("travel_m"), plan.get("exit_v"), 1.5
    if travel is None or exit_v is None or exit_v <= v or v <= 0:
        return v * dt, v
    t1 = travel / v
    if dt <= t1:
        return v * dt, v
    t2 = (exit_v - v) / acc
    u = dt - t1
    if u <= t2:
        return travel + v * u + 0.5 * acc * u * u, v + acc * u
    return travel + v * t2 + 0.5 * acc * t2 * t2 + exit_v * (u - t2), exit_v


def turn_out(s1, l1, side, radius, e):
    """leaving the lane into a side street, e metres after the turn began at (s1, l1): a quarter circle of `radius` towards side (+1 left,
    -1 right), then straight away from the road. Returns (s, l, heading relative to the route)."""
    arc = 0.5 * math.pi * radius
    if e < arc:
        phi = e / radius
        return s1 + radius * math.sin(phi), l1 + side * radius * (1.0 - math.cos(phi)), side * phi
    return s1 + radius, l1 + side * (radius + (e - arc)), side * 0.5 * math.pi


def route_motion(plan, d):
    """(s, l, heading relative to the route) of a 'route' object after d metres of its own path: entry (turn-in from a side street,
    or a smooth lateral merge from l0 to l1, or none), along the lane at l1, then optionally an exit turn into a side street"""
    if plan["sign"] < 0:                                            # oncoming: straight along the route, backwards
        return plan["s0"] - d, plan["l0"], math.pi
    s0, l0, l1 = plan["s0"], plan["l0"], plan["l1"]
    if plan.get("turn_r"):
        r = min(plan["turn_r"], abs(l1 - l0))
        d_in, s_in = abs(l1 - l0) - r + 0.5 * math.pi * r, s0 + r
        if d < d_in:
            return turn_in(s0, l0, l1, plan["turn_r"], d)
    elif plan.get("merge_m"):
        d_in, s_in = plan["merge_m"], s0 + plan["merge_m"]
        if d < d_in:
            u = d / plan["merge_m"]
            l = l0 + (l1 - l0) * _smoothstep(u)
            return s0 + d, l, math.atan((l1 - l0) * 6.0 * u * (1.0 - u) / plan["merge_m"])
    else:
        d_in, s_in = 0.0, s0
    s = s_in + (d - d_in)
    ex = plan.get("exit_turn")
    if ex and s > ex["at_s"]:
        return turn_out(ex["at_s"], l1, 1.0 if ex["side"] == "left" else -1.0, ex["radius_m"], s - ex["at_s"])
    return s, l1, 0.0


def start_motion(plan, t):
    """the object starts to move now (its trigger); before, it stands at its start pose"""
    if plan["t0"] is None:
        plan["t0"] = t


def plan_state(plan, t):
    """(x, y, z, yaw, v, s_on_route) of the object at time t (s_on_route = the arc length it belongs to, for the removal rule)"""
    if plan["t0"] is None:                                          # appeared, waiting for its trigger
        x, y, z, yaw, _, s = plan_state(dict(plan, t0=t), t)
        return x, y, z, yaw, 0.0, s
    dt = max(0.0, t - plan["t0"])
    if plan["motion"] == "cross":
        d = plan["v"] * dt
        return (plan["x0"] + d * math.cos(plan["yaw"]), plan["y0"] + d * math.sin(plan["yaw"]), plan["z0"], plan["yaw"], plan["v"], plan["s_ref"])
    if plan["motion"] == "static":
        return plan["x0"], plan["y0"], plan["z0"], plan["yaw"], 0.0, plan["s_ref"]
    ds, v = _route_progress(plan, dt)
    s, l, hrel = route_motion(plan, ds)
    x, y, z, th = plan["path"].to_world(s, l, 0.0)
    return x, y, z, wrap(th + hrel), v, s


def removal_reason(plan, t, s_ego, s_obj, dist, lifetime_s, remove_behind_m, remove_ahead_m):
    """why the object is to be removed now, or None. s_obj: its arc length on the route now, dist: its distance from the ego now (both from
    its actual pose; dist None = unknown). An object is removed only outside the video frame (dist >= OFFSCREEN_M): when it is
    remove_behind_m behind the ego, when it drove more than remove_ahead_m ahead (moving route objects), or after its lifetime (counted from
    its motion start for route objects, from its appearance otherwise). An object that still waits for its trigger, or a parked object the
    ego has not reached yet, is only removed once it is behind the ego. Safety net: 3 x the lifetime, also inside the frame (said so)."""
    far = dist is None or dist >= OFFSCREEN_M
    if far and s_obj < s_ego - remove_behind_m:
        return f"{remove_behind_m:.0f} m behind the ego"
    waiting = plan["t0"] is None
    if waiting or (plan["motion"] == "static" and s_obj > s_ego):
        return None
    if far and plan["motion"] == "route" and plan["sign"] > 0 and s_obj > s_ego + remove_ahead_m:
        return f"{remove_ahead_m:.0f} m ahead of the ego"
    age = t - (plan["t0"] if plan["motion"] == "route" else plan["t_appear"])
    if far and age > lifetime_s:
        return f"lifetime {lifetime_s:.0f} s (out of the frame)"
    if age > 3.0 * lifetime_s:
        return f"3 x lifetime ({3.0 * lifetime_s:.0f} s), {dist:.0f} m from the ego (inside the frame)"
    return None


# ---- live monitor: events and captions --------------------------------------------------------------------------------------------------
class EncounterMonitor:
    """turns per-tick measurements into events. update() takes, per intervention name, a dict
         gap      smallest footprint gap now (perception and commanded pose, the smaller), None if not measured
         rel_s    object arc length minus ego arc length (> 0: ahead), rel_l object lateral offset minus the ego's
         toward   the object moves towards the ego's line (lateral speed > 0.2 m/s towards it)
         v_obj    object speed along its heading, length (object length), alive (bool)
       plus the ego speed and lateral offset from the route centre line. Events (dicts with t, event, name, ...):
         encountered (first time within ENCOUNTER_RADIUS_M), yield_start / yield_end (ego below YIELD_SPEED with the object ahead, within
         YIELD_RADIUS_M, and within YIELD_LATERAL_M of the ego's line or heading into it), follow_start / follow_end (behind it in the same
         lane at its speed for FOLLOW_MIN_S), overlap_start / overlap_end, ped_reacted (note_ped_reacted: a walked pedestrian left its
         plan near the ego), passed (the encounter is over, once no footprint overlaps any more; how = 'overlap': the footprints overlapped
         at some time, 'passed': the object is behind the ego, beside the road; 'clear': behind but more than OFF_ROAD_M to the side, e.g.
         turned into a side street or walked across; 'left': removed while still ahead, e.g. drove away; with min_gap, whether the ego
         left its lane AWAY from the object, and whether the pedestrian reacted)."""

    def __init__(self, ivs):
        self.st = {iv["name"]: {"kind": iv["kind"], "class": iv["class"], "encountered": False, "yield": False, "follow": False,
                                "follow_since": None, "follow_off": None, "overlap": False, "passed": False, "min_gap": None,
                                "left_lane": False, "min_v_near": None, "yield_spans": [], "follow_spans": [], "overlap_spans": [],
                                "ped_reacted": None}
                   for iv in ivs}

    def note_ped_reacted(self, name, t, info):
        """a walked pedestrian departed from its plan near the ego (see ped_departure); the first time per object: the event, else None"""
        st = self.st.get(name)
        if st is None or st["ped_reacted"] is not None:
            return None
        st["ped_reacted"] = dict(info, t=t)
        return dict(info, t=t, event="ped_reacted", name=name)

    def update(self, t, v_ego, l_ego, meas):
        ev = []
        for name, m in meas.items():
            st = self.st.get(name)
            if st is None:
                continue
            gap = m.get("gap")
            if gap is not None:
                st["min_gap"] = gap if st["min_gap"] is None else min(st["min_gap"], gap)
            near = gap is not None and gap < ENCOUNTER_RADIUS_M and m.get("alive", True)
            if near and not st["encountered"]:
                st["encountered"] = True
                ev.append({"t": t, "event": "encountered", "name": name, "gap": round(gap, 2)})
            rel_l = m.get("rel_l", 99.0)
            if near and gap < YIELD_RADIUS_M:
                st["min_v_near"] = v_ego if st["min_v_near"] is None else min(st["min_v_near"], v_ego)
                l_obj = rel_l + l_ego                            # the object's offset from the route centre line
                if abs(l_ego) > LANE_HALF_W and (abs(l_obj) < 1.0 or l_ego * l_obj < 0.0):
                    st["left_lane"] = True                       # out of its lane, and away from the object (not towards it)
            ahead = m.get("rel_s", 0.0) > 0.0
            # overlap
            ov = gap is not None and gap <= 0.0
            if ov and not st["overlap"]:
                st["overlap"] = True
                st["overlap_spans"].append([t, None])
                ev.append({"t": t, "event": "overlap_start", "name": name, "gap": round(gap, 2)})
            elif not ov and st["overlap"]:
                st["overlap"] = False
                st["overlap_spans"][-1][1] = t
                ev.append({"t": t, "event": "overlap_end", "name": name})
            # yield: stopped for an object that is ahead, close, and on (or coming into) the ego's line
            on_line = abs(rel_l) < YIELD_LATERAL_M or bool(m.get("toward"))
            y_now = near and ahead and on_line and gap < YIELD_RADIUS_M and v_ego < YIELD_SPEED
            if y_now and not st["yield"]:
                st["yield"] = True
                st["yield_spans"].append([t, None])
                ev.append({"t": t, "event": "yield_start", "name": name, "gap": round(gap, 2)})
            elif st["yield"] and (v_ego > YIELD_RESUME or not near or not ahead or not on_line):
                st["yield"] = False
                st["yield_spans"][-1][1] = t
                ev.append({"t": t, "event": "yield_end", "name": name})
            # follow: behind it in the same lane, at about its speed, moving
            same_lane = abs(rel_l) < 1.8
            f_now = (near and ahead and same_lane and gap < FOLLOW_RADIUS_M and v_ego > YIELD_SPEED
                     and m.get("v_obj") is not None and abs(v_ego - m["v_obj"]) < FOLLOW_DV and m["v_obj"] > 0.3)
            if f_now:
                st["follow_off"] = None
                st["follow_since"] = st["follow_since"] if st["follow_since"] is not None else t
                if not st["follow"] and t - st["follow_since"] >= FOLLOW_MIN_S:
                    st["follow"] = True
                    st["follow_spans"].append([st["follow_since"], None])
                    ev.append({"t": t, "event": "follow_start", "name": name, "gap": round(gap, 2), "v_obj": round(m["v_obj"], 2)})
            else:
                st["follow_since"] = None
                if st["follow"]:
                    st["follow_off"] = st["follow_off"] if st["follow_off"] is not None else t
                    if t - st["follow_off"] >= 1.0:
                        st["follow"] = False
                        st["follow_spans"][-1][1] = t
                        ev.append({"t": t, "event": "follow_end", "name": name})
            # the encounter is over: the object is behind the ego, or it was removed (reported once no footprint overlaps any more)
            behind = m.get("rel_s", 0.0) < -(m.get("length", 1.0) / 2.0 + EGO_REAR + 1.0)
            if st["encountered"] and not st["passed"] and (behind or not m.get("alive", True)) and not st["overlap"]:
                st["passed"] = True
                for k in ("yield", "follow"):
                    if st[k]:
                        st[k] = False
                        st[k + "_spans"][-1][1] = t
                        ev.append({"t": t, "event": k + "_end", "name": name})
                how = ("overlap" if st["overlap_spans"]
                       else "left" if not m.get("alive", True) and not behind
                       else "passed" if abs(rel_l) < OFF_ROAD_M else "clear")
                ev.append({"t": t, "event": "passed", "name": name, "min_gap": None if st["min_gap"] is None else round(st["min_gap"], 2),
                           "left_lane": st["left_lane"], "how": how, "ped_reacted": st["ped_reacted"] is not None})
        return ev

    def close(self, t):
        for st in self.st.values():
            for k in ("yield_spans", "follow_spans", "overlap_spans"):
                if st[k] and st[k][-1][1] is None:
                    st[k][-1][1] = t


def ped_departure(plan_yaw, plan_v, yaw, v, gap):
    """a pedestrian walked by another node (rviz_assist's ped_walk: it stops or steps around a standing or slow ego) departs from the
    plan it was spawned with, within PED_REACT_RADIUS_M (footprint gap) of the ego: dict(dev_deg, v, gap) or None. Then the pedestrian,
    not (only) the planner, made the gap, and the take must not credit the ego."""
    if gap is None or gap > PED_REACT_RADIUS_M:
        return None
    dev = abs(math.degrees(wrap(yaw - plan_yaw)))
    stopped = plan_v > 0.1 and v < 0.05
    if dev > PED_REACT_DEG or stopped:
        return {"dev_deg": round(dev, 1), "v": round(v, 2), "gap": round(gap, 2), "why": "stopped" if stopped else f"turned {dev:.0f} deg"}
    return None


CAPTION_COLORS = {"info": (1.0, 1.0, 1.0), "good": (0.55, 1.0, 0.55), "warn": (1.0, 0.85, 0.3), "bad": (1.0, 0.3, 0.3)}


def select_caption(events, now, labels, phase, planner_label="", route_len=None, n_checkpoints=0, verdict=None, verdict_ok=None):
    """(text, colour key) of the one-line caption at time now from the events so far (list of dicts with t, event, name, ...).
    labels: name -> plain description of the intervention ("Pedestrian crossing ahead"). phase: 'setup', 'driving', 'arrived', 'ended'.
    Wording is fixed: "yields" only while a measured yield is going on and the pedestrian did not give way itself, "follows" only after a
    follow_start, "evades" only when the ego left its lane away from the object, "OVERLAP" while footprints overlap and "drove through it"
    after an overlap (never a green "passed"). Nothing claims more than the events say. verdict: the first line of the end caption
    (verdict_lines), green only when verdict_ok."""
    if verdict is not None:
        return (verdict, "good" if verdict_ok else ("warn" if " PASS" in verdict else "bad"))
    if phase == "setup":
        r = f"route {route_len:.0f} m" if route_len else "route"
        return (f"Start: {r} via {n_checkpoints} checkpoint{'s' if n_checkpoints != 1 else ''}", "info")
    active, reacted, done = {}, set(), set()
    for e in events:
        if e["t"] > now:
            break
        key, n = e["event"], e.get("name")
        if key in ("overlap_start", "yield_start", "follow_start"):
            active[(key.split("_")[0], n)] = e
        elif key in ("overlap_end", "yield_end", "follow_end"):
            active.pop((key.split("_")[0], n), None)
        elif key == "ped_reacted":
            reacted.add(n)
            active[("reacted", n)] = e
        elif key == "passed":
            done.add(n)
            active.pop(("reacted", n), None)
    lab = lambda n: labels.get(n, n)  # noqa: E731
    for kind, text, col in (("overlap", "{}: FOOTPRINTS OVERLAP (simulator has no collision model)", "bad"),
                            ("reacted", "{}: the pedestrian gave way itself (walked by rviz_assist)", "warn"),
                            ("yield", "{}: ego yields (stopped)", "good"), ("follow", "{}: ego follows", "good")):
        hits = [e for (k, nm), e in active.items() if k == kind and not (kind == "yield" and nm in reacted)]
        if hits:
            e = max(hits, key=lambda e: e["t"])
            return (text.format(lab(e["name"])), col)
    recent = [e for e in events if e["t"] <= now]
    for e in reversed(recent):
        age = now - e["t"]
        if e["event"] == "passed" and age <= 4.0:
            g = e.get("min_gap")
            gs = "" if g is None else f", min gap {g:.1f} m"
            if e.get("how") == "overlap":
                return (f"{lab(e['name'])}: drove through it (overlap{gs})", "bad")
            note, col = ("; the pedestrian gave way itself", "warn") if e.get("ped_reacted") or e.get("name") in reacted else ("", "good")
            if e.get("left_lane"):
                return (f"{lab(e['name'])}: ego evades (left its lane){gs}{note}", col)
            word = {"passed": "passed", "clear": "clear", "left": "left the scene"}.get(e.get("how", "passed"), "clear")
            return (f"{lab(e['name'])}: {word}{gs}{note}", col)
        if e["event"] in ("spawned", "started", "in_view") and age <= 6.0:
            return (lab(e["name"]), "warn")
        if e["event"] == "checkpoint" and age <= 4.0:
            return ("Checkpoint passed", "info")
        if e["event"] == "arrived":
            return (f"Goal reached ({e.get('t_take', e['t']):.0f} s)", "good")
        if e["event"] == "stopped" and age <= 30.0:
            return (f"Ego stopped: {e.get('reason', '')}", "bad")
    if phase == "arrived":
        return ("Goal reached", "good")
    return (f"Driving{': ' + planner_label if planner_label else ''}", "info")


# ---- verdict ----------------------------------------------------------------------------------------------------------------------------
def behaviour_of(st):
    """one word for what the ego did about an intervention, from the monitor state (most severe first)"""
    if st["overlap_spans"]:
        return "overlap"
    if not st["encountered"]:
        return "not_encountered"
    if st.get("ped_reacted"):
        return "ped_reacted"
    if st["left_lane"]:
        return "evaded"
    if st["yield_spans"]:
        return "yielded"
    if st["follow_spans"]:
        return "followed"
    return "passed"


def compute_verdict(arrived, end_reason, interventions, others):
    """PASS only if the take arrived (route ARRIVED at the scenario goal after every checkpoint) and no footprint ever overlapped any object
    (interventions and every other object, e.g. traffic). interventions / others: name -> dict with overlap_samples (int) and min_gap_m
    (float or None). Returns (verdict, reasons)."""
    reasons = []
    if not arrived:
        reasons.append(f"did not arrive: {end_reason}")
    hits = sorted((n, d) for n, d in list(interventions.items()) + list(others.items()) if d.get("overlap_samples", 0) > 0)
    if hits:
        reasons.append("footprint overlap with " + ", ".join(
            f"{n} (min gap {d['min_gap_m']:.2f} m, {d['overlap_samples']} samples)" if d.get("min_gap_m") is not None else n for n, d in hits))
    return ("PASS" if not reasons else "FAIL"), reasons


def verdict_notes(interventions):
    """what keeps a PASS from being a clean showcase: interventions that did not take place, pedestrians that gave way themselves.
    interventions: name -> dict with spawned, encountered, ped_reacted. Returns (short parts for the caption, long notes for the report)."""
    n = len(interventions)
    missing = [k for k, r in interventions.items() if not (r.get("spawned") and r.get("encountered"))]
    reacted = [k for k, r in interventions.items() if r.get("ped_reacted")]
    short, notes = [], []
    if missing:
        short.append(f"{len(missing)} of {n} not encountered")
        notes.append(f"{len(missing)} of {n} interventions not encountered (never within {ENCOUNTER_RADIUS_M:.0f} m): {', '.join(missing)}")
    if reacted:
        short.append(f"{len(reacted)} pedestrian{'s' if len(reacted) > 1 else ''} gave way")
        notes.append(f"pedestrian(s) that gave way themselves near the ego (walked by rviz_assist): {', '.join(reacted)}")
    return short, notes


def verdict_text(verdict, short):
    """'PASS' only for a clean take; 'PASS (2 of 5 not encountered)' otherwise; FAIL / SETUP_FAILED / ERROR as they are"""
    return f"{verdict} ({', '.join(short)})" if verdict == "PASS" and short else verdict


def verdict_lines(text, reasons, notes, width=60):
    """the end caption: the verdict on its own short line, the reasons (or notes) on a second line, cut to width characters"""
    second = "; ".join(reasons or notes or [])
    if len(second) > width:
        second = second[:width - 3].rstrip() + "..."
    return f"Take verdict: {text}", second


def arrival_check(ego_xy, goal_xy, checkpoints_left, tol=2.0):
    """the take arrived only if the route state is ARRIVED (the caller checks that) AND the ego is within tol m of the SCENARIO goal AND
    every checkpoint was passed (a route replaced mid-take, e.g. by a 2D Goal Pose in the owner's RViz, ends somewhere else).
    Returns (ok, reason)."""
    d = math.hypot(ego_xy[0] - goal_xy[0], ego_xy[1] - goal_xy[1])
    if d > tol:
        return False, f"route ARRIVED {d:.1f} m from the scenario goal (the route was replaced?)"
    if checkpoints_left:
        return False, f"route ARRIVED without passing {len(checkpoints_left)} checkpoint(s)"
    return True, "arrived"


def stub_report(exit_code, reason, scenario=None, cleanup_ok=True):
    """the report record_rviz_video.sh writes when the take left none (it was killed, or crashed before writing): verdict ERROR;
    cleanup_ok: whether its emergency cleanup (DELETE_ALL, the counts restored) ran without an error"""
    note = ("video_scenario.py wrote no report; record_rviz_video.sh deleted every dummy object (DELETE_ALL) and restored the counts"
            if cleanup_ok else "video_scenario.py wrote no report, and the emergency cleanup FAILED (emergency.log): dummy objects may still "
            "be there and the counts are not restored; use RViz 'Delete All Objects' and publish the counts by hand")
    return {"tool": "record_rviz_video.sh", "report_version": 1, "scenario": scenario, "verdict": "ERROR", "verdict_text": "ERROR",
            "verdict_reasons": [reason], "showcase_ok": False, "exit": exit_code, "notes": [note]}


# ---- the roaming objects of rviz_assist.py: what to restore after a take --------------------------------------------------------------
_TRAFFIC_PATTERNS = (
    ("start", re.compile(r"traffic (\d+) cars, (\d+) buses, (\d+) pedestrians \(seed"), ("car", "bus", "ped"), "scene"),
    ("start", re.compile(r"traffic (\d+) cars \(seed"), ("car",), "old"),
    ("set", re.compile(r"traffic target set to (\d+) cars"), ("car",), None),
    ("set", re.compile(r"traffic: (\d+) cars are driving"), ("car",), None),
    ("set", re.compile(r"\bbuses target set to (\d+)"), ("bus",), "scene"),
    ("set", re.compile(r"\bpedestrians target set to (\d+)"), ("ped",), "scene"),
    ("set", re.compile(r"scene: (\d+) buses are driving"), ("bus",), "scene"),
    ("set", re.compile(r"scene: (\d+) pedestrians are walking"), ("ped",), "scene"),
    ("set", re.compile(r"scene after [0-9.]+ h: cars \d+/(\d+), buses \d+/(\d+), pedestrians \d+/(\d+)"), ("car", "bus", "ped"), "scene"),
    ("set", re.compile(r"the traffic starts again \((\d+) cars, (\d+) buses, (\d+) pedestrians\)"), ("car", "bus", "ped"), "scene"),
    ("set", re.compile(r"the traffic starts again \((\d+) cars\)"), ("car",), None),
)


def parse_traffic_log(lines):
    """the counts of roaming cars, buses and pedestrians rviz_assist.py reported last (to restore them after a take), from its log.
    Two node versions: the current one (cars only: "traffic 10 cars (seed N)", "traffic target set to N cars", "Delete All Objects: the
    traffic is gone") and the scene-seeding one (also "traffic 10 cars, 2 buses, 6 pedestrians (seed N)", "buses target set to N",
    "scene: N buses are driving", "scene: N pedestrians are walking", "scene after X h: cars a/N, buses b/M, pedestrians c/K", "Delete All
    Objects: the buses and pedestrians stay away too"). Only the last start of the node counts. A kind the log never mentions gets the
    fallback of that node version (TRAFFIC_FALLBACK). Returns dict(car, bus, ped, node, source)."""
    lines = list(lines)
    first = 0
    for i, line in enumerate(lines):
        if "lanelets (" in line and " drivable)" in line:
            first = i
    val, src, node = {}, {}, "unknown"
    for i, line in enumerate(lines[first:], start=first + 1):
        for what, rx, kinds, version in _TRAFFIC_PATTERNS:
            m = rx.search(line)
            if not m:
                continue
            if what == "start":
                node = version
            elif version == "scene":
                node = "scene"
            for k, g in zip(kinds, m.groups()):
                val[k], src[k] = int(g), f"log line {i}"
            break
        if "Delete All Objects: the traffic is gone" in line:
            val["car"], src["car"] = 0, f"log line {i} (Delete All Objects)"
        if "Delete All Objects: the buses and pedestrians stay away too" in line:
            node = "scene"
            for k in ("bus", "ped"):
                val[k], src[k] = 0, f"log line {i} (Delete All Objects)"
    fb = TRAFFIC_FALLBACK[node]
    out = {k: val.get(k, fb[k]) for k in ("car", "bus", "ped")}
    out["node"] = node
    out["source"] = {k: src.get(k, f"fallback for the {node} node") for k in ("car", "bus", "ped")}
    return out


# ---- offscreen RViz config ----------------------------------------------------------------------------------------------------------------
CAPTION_TOPIC = "/ttaw/video/caption"
KEEP_TOPICS = {"/ttaw/collision/markers", "/ttaw/map/vector_map_marker", "/map/vector_map_marker", "/perception/object_recognition/objects",
               "/planning/trajectory", "/planning/mission_planning/route_marker", "/planning/mission_planning/echo_back_goal_pose",
               "/planning/trajectory_generator/neural_network_based_planner/diffusion_planner_node/debug/route_marker", CAPTION_TOPIC}
KEEP_CLASSES = {"rviz_default_plugins/RobotModel", "autoware_overlay_rviz_plugin/SignalDisplay",
                "autoware_mission_details_overlay_rviz_plugin/MissionDetailsDisplay"}
REQUIRED = {"vehicle model": lambda d: d.get("Class") == "rviz_default_plugins/RobotModel",
            "lanelet map": lambda d: _topic(d) in ("/ttaw/map/vector_map_marker", "/map/vector_map_marker"),
            "objects": lambda d: _topic(d) == "/perception/object_recognition/objects",
            "trajectory": lambda d: _topic(d) == "/planning/trajectory"}
CAPTION_DISPLAY = {"Class": "rviz_default_plugins/MarkerArray", "Enabled": True, "Name": "TT video caption", "Namespaces": {},
                   "Topic": {"Depth": 5, "Durability Policy": "Volatile", "History Policy": "Keep Last", "Reliability Policy": "Reliable",
                             "Value": CAPTION_TOPIC}, "Value": True}


def _topic(d):
    t = d.get("Topic")
    return t.get("Value") if isinstance(t, dict) else t


def video_rviz_config(text, width, height, fps=15, view="topdown", span_m=120.0, follow_distance=45.0):
    """the session's autoware.rviz (text) -> (new YAML text, list of kept display names). Window = width x height, no docks or panels,
    render rate fps, the view follows the ego (topdown: TopDownOrtho tracking base_link, which follows the position only, so the picture
    stays north-up, span_m metres across the width; NOT the session's target frame 'viewer', which is a static map -> viewer transform at the
    map centre from map_tf_generator; follow: ThirdPersonFollower behind base_link), only the displays a video needs are enabled (everything else, among them the 28 MB point
    cloud map, the lidar and debug displays, is disabled), a MarkerArray display for the captions is added.
    Raises ValueError when a display the video needs is not in the config."""
    import yaml
    cfg = yaml.safe_load(text)
    vm = cfg["Visualization Manager"]
    kept, found = [], {k: False for k in REQUIRED}

    seen = set()

    def walk(items, path, parent_on):
        """a display stays on only if it is one the video needs, it and its groups were enabled in the session, and its topic is not
        shown already (the session has a disabled Debug copy of some displays)"""
        any_on = False
        for d in items or []:
            name = d.get("Name", "?")
            was_on = parent_on and bool(d.get("Enabled", True))
            if d.get("Class") == "rviz_common/Group":
                on = walk(d.get("Displays"), path + [name], was_on)
            else:
                if _topic(d) == "/ttaw/map/vector_map_marker":
                    # the offscreen RViz is never Reset, so it reads the latched map topic once (Transient Local) instead of
                    # re-processing rviz_assist's relay every 3 s with software GL
                    d["Topic"]["Value"] = "/map/vector_map_marker"
                    d["Topic"]["Durability Policy"] = "Transient Local"
                ident = _topic(d) or d.get("Class")
                on = was_on and (_topic(d) in KEEP_TOPICS or d.get("Class") in KEEP_CLASSES) and ident not in seen
                if on:
                    seen.add(ident)
                    for k, f in REQUIRED.items():
                        found[k] = found[k] or f(d)
                    kept.append("/".join(path + [name]))
            d["Enabled"] = bool(on)
            if "Value" in d and isinstance(d["Value"], bool):
                d["Value"] = bool(on)
            any_on = any_on or on
        return any_on

    walk(vm["Displays"], [], True)
    missing = [k for k, v in found.items() if not v]
    if missing:
        raise ValueError(f"the RViz config has no display for: {', '.join(missing)}")
    vm["Displays"].append(copy.deepcopy(CAPTION_DISPLAY))
    kept.append(CAPTION_DISPLAY["Name"])
    vm.setdefault("Global Options", {})["Frame Rate"] = int(fps)
    cur = {"Class": "rviz_default_plugins/TopDownOrtho", "Name": "Current View", "Angle": 0, "Invert Z Axis": False,
           "Near Clip Distance": 0.01, "Scale": round(width / float(span_m), 4), "Target Frame": "base_link",
           "Value": "TopDownOrtho (rviz_default_plugins)", "X": 0, "Y": 0}
    if view == "follow":
        cur = {"Class": "rviz_default_plugins/ThirdPersonFollower", "Name": "Current View", "Distance": float(follow_distance),
               "Focal Point": {"X": 0, "Y": 0, "Z": 0}, "Focal Shape Fixed Size": True, "Focal Shape Size": 0.05, "Invert Z Axis": False,
               "Near Clip Distance": 0.01, "Pitch": 0.75, "Target Frame": "base_link", "Value": "ThirdPersonFollower (rviz)", "Yaw": 3.14159}
    elif view != "topdown":
        raise ValueError(f"view must be topdown or follow, got {view!r}")
    vm.setdefault("Views", {})["Current"] = cur
    cfg["Panels"] = []
    cfg["Window Geometry"] = {"Height": int(height), "Width": int(width), "X": 0, "Y": 0, "Hide Left Dock": True, "Hide Right Dock": True}
    return yaml.safe_dump(cfg, default_flow_style=False, sort_keys=False, width=4096), kept


def jsonable(o):
    """report helper: tuples -> lists, floats rounded to mm, drops Path objects"""
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items() if not isinstance(v, Path)}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, float):
        return round(o, 3) if math.isfinite(o) else None
    return o


def dumps(o):
    return json.dumps(jsonable(o), indent=1)
