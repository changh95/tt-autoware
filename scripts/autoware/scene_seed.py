"""scene_seed.py - the scene rviz_assist.py puts on the map by itself: roaming cars, buses and walking pedestrians (no ROS, no lanelet2 here,
so every rule can be tested on any host: test_scene_seed.py).

rviz_assist.py keeps the ROS side (messages, the 10 Hz loop, lanelet2); this module holds the decisions:
  * the numbers: --traffic N cars, --buses N, --pedestrians N, or a preset --scene off|light|demo (an explicit count wins over the preset);
    Targets keeps them across the runtime topics /ttaw/{traffic,buses,pedestrians}/count, Delete All Objects, RViz Reset and the next 2D Pose
    Estimate, with the same semantics for the three kinds (those the cars always had);
  * where a bus may start (spot_clear; the car rule is the one rviz_assist.py always used);
  * where a pedestrian walks (PedRoutes): across a crosswalk of the map (from 2 m before its near end to 2 m beyond its far end), or along a
    road edge, 1.2 m outside the curb (2.5 to 4 m from the lane centre line) on the side of a lane that has no neighbour lane. Without crosswalks
    in the map it crosses a lane at a random place instead (straight across, sidewalk to sidewalk). A spot is used only away from the ego and its
    start pose, the vehicles and the other pedestrians; at most a third of the pedestrians (at least one) cross at a time, a crosswalk is not
    used again for CROSS_GAP seconds, and no crossing starts while a vehicle is near the crosswalk;
  * what it does at the end of its route (next_route): after a crossing it walks on along the road edge there, at the end of a road edge it
    crosses at a crosswalk that starts there (same crossing rules); otherwise it is replaced;
  * how a pedestrian follows its route (follow) and when it is replaced (end of the route with nothing to walk on to, pushed more than MAX_DEV
    off it, off the map, older than its deadline; the caller adds: stuck, see ped_walk.Watchdog);
  * which objects go when a count is lowered (excess_keys: the farthest from the ego) and when the ego is put down (near_keys);
  * spawn retries with back-off (Backoff) and the periodic summary line of a long run (Stats).
All random choices take a random.Random the caller seeds from --seed, so a run is repeatable.
"""
import bisect
import collections
import math

KINDS = ("car", "bus", "ped")
NAMES = {"car": "cars", "bus": "buses", "ped": "pedestrians"}
TOPICS = {"car": "/ttaw/traffic/count", "bus": "/ttaw/buses/count", "ped": "/ttaw/pedestrians/count"}
DEFAULTS = {"car": 10, "bus": 2, "ped": 6}                     # = --scene demo
SCENES = {"off": {"car": 0, "bus": 0, "ped": 0}, "light": {"car": 5, "bus": 1, "ped": 3}, "demo": dict(DEFAULTS)}
MAX_COUNT = {"car": 100, "bus": 20, "ped": 50}                 # a count topic cannot ask for more (bounded load on the 10 Hz loop)

# vehicles: speed band [m/s], no spawn within ego_r of the ego (and, buses, of its start pose), none within r of another object's centre,
# a random lane walk shorter than min_path is not used, replaced when the ego is put down within replace_r. The car values are the old ones.
VEHICLE = {
    "car": dict(speed=(4.0, 8.0), ego_r=25.0, r=12.0, min_path=150.0, replace_r=15.0),
    "bus": dict(speed=(3.0, 6.0), ego_r=30.0, r=18.0, min_path=150.0, replace_r=20.0),
}

# pedestrians
PED_SPEED = (0.9, 1.5)            # m/s, drawn per pedestrian
PED_EGO_R = 20.0                  # no pedestrian starts this close to the ego or its start pose; a crossing keeps this far from them
PED_VEHICLE_R = 8.0               # ... or this close to a vehicle centre
PED_PED_R = 3.0                   # ... or to another pedestrian
PED_REPLACE_R = 12.0              # replaced when the ego is put down this close
CROSS_SHARE = 0.35                # share of new pedestrians that cross (when crossings exist and the crossing limit allows)
CROSS_GAP = 20.0                  # s: a crosswalk is not used for a new crossing this long after the last one started there
CROSS_EXT = 2.0                   # m: a crossing starts and ends this far beyond the ends of the crosswalk (shortened if that is on a road)
CROSS_VEHICLE_R = 15.0            # no crossing starts while a vehicle centre is this close to the middle of the crosswalk
CONT_R = 6.0                      # m: at the end of its route a pedestrian walks on along a road edge (or a crossing) that starts this close
MAX_TURN = math.radians(120.0)    # ... turning at most this much (round a corner, not back the same way)
VANISH_R = 30.0                   # m: a pedestrian this close to the ego does not vanish at a dead end, it walks back (any direction)
SIDE_GAP = 1.2                    # m outside the curb: where a pedestrian walks along the road
SIDE_OFFSET = (2.5, 4.0)          # m from the lane centre line: the offset is clamped to this band
CURB_GAP = 0.5                    # a sidewalk point is outside every drivable lanelet and at least this far from its left/right bound
WALK_LEN = (25.0, 80.0)           # m: length of one walk along the road
MIN_WALK = 15.0                   # m: shorter sidewalk pieces are not used
MAX_DEV = 6.0                     # m off its route: the pedestrian was pushed away (vehicles), it is replaced
LOOKAHEAD = 2.0                   # m: a pedestrian heads for the route point this far ahead
MAP_MARGIN = 30.0                 # m around the drivable lanelets: farther out is off the map
MID_CROSS_EVERY = 15.0            # m: candidate places of the mid-block crossings (map without crosswalks)
MID_CROSS_MAX = 12.0              # m: from the lane centre outwards, looking for the sidewalk on each side

REASONS = ("end", "stuck", "ego", "count", "delete_all", "reset", "off_route", "off_map", "too_old", "failed")


def clamp_count(kind, n):
    return max(0, min(MAX_COUNT[kind], int(n)))


# ---- options --------------------------------------------------------------------------------------------------------------------------------
def add_args(ap):
    """the scene options of rviz_assist.py (here so that the host test parses exactly what the node parses)"""
    ap.add_argument("--traffic", type=int, default=None, help=f"number of roaming dummy cars (default {DEFAULTS['car']} or the --scene preset; 0 = none)")
    ap.add_argument("--buses", type=int, default=None, help=f"number of roaming dummy buses (default {DEFAULTS['bus']} or the --scene preset; 0 = none)")
    ap.add_argument("--pedestrians", type=int, default=None,
                    help=f"number of walking dummy pedestrians: crosswalks and road edges (default {DEFAULTS['ped']} or the --scene preset; 0 = none)")
    ap.add_argument("--scene", choices=sorted(SCENES), default=None,
                    help="preset for the three counts: off (none), light (5 cars, 1 bus, 3 pedestrians), demo (the defaults); an explicit count wins")
    ap.add_argument("--stats-every", type=float, default=5.0, help="minutes between two scene summary lines in the log (0 = none)")


def resolve_counts(a):
    """explicit --traffic/--buses/--pedestrians > --scene preset > DEFAULTS; clamped to 0..MAX_COUNT. Writes the ints back to a and returns them.
    Without --scene, --map-relay 0 --pcd-relay 0 (no RViz to relay to: only run_obstacle_scenes.sh, the headless Phase 2 'traffic' scene, passes
    both) defaults buses and pedestrians to 0, so that scene stays 'N cars' as it was measured. a.scene_note says so (for the start-up line)."""
    headless = a.scene is None and getattr(a, "map_relay", None) == 0 and getattr(a, "pcd_relay", None) == 0
    preset = SCENES[a.scene] if a.scene else dict(DEFAULTS, bus=0, ped=0) if headless else DEFAULTS
    out, zeroed = {}, []
    for kind, opt in (("car", "traffic"), ("bus", "buses"), ("ped", "pedestrians")):
        v = getattr(a, opt)
        out[kind] = clamp_count(kind, preset[kind] if v is None else v)
        setattr(a, opt, out[kind])
        if headless and v is None and kind != "car":
            zeroed.append(NAMES[kind])
    a.scene_note = f"--map-relay 0 --pcd-relay 0 (headless, the Phase 2 traffic scene): no {' and no '.join(zeroed)} unless asked for" if zeroed else ""
    return out


# ---- counts -----------------------------------------------------------------------------------------------------------------------------------
class Targets:
    """the wanted number of each kind. Same rules for cars, buses and pedestrians:
      set(kind, n)      runtime topic; 0 removes them (the caller trims) and keeps them away until set again; while a parking reset waits
                        for the 2D Pose Estimate it also replaces the remembered count (the old traffic code brought the count before the reset back)
      delete_all()      Delete All Objects (or the reset's own DELETE_ALL): every target 0, they stay away
      reset_begin()     before the reset deletes everything: remember the targets (a second reset while waiting keeps the first memory)
      reset_end(start)  after it: --reset-ego start brings them back at once, park waits for the next 2D Pose Estimate
      pose_estimate()   a 2D Pose Estimate after a parking reset brings the remembered targets back
    A disabled kind (--no-cars: cars and buses, --no-ped-avoid: pedestrians) stays 0."""

    def __init__(self, counts, disabled=()):
        self.disabled = set(disabled)
        self.target = {k: (0 if k in self.disabled else clamp_count(k, counts.get(k, 0))) for k in KINDS}
        self.restore = dict(self.target)
        self.pending = False

    def disable(self, kind):
        """turn a kind off for good (the scene code failed): 0 now and after any reset or 2D Pose Estimate, its count topic is refused"""
        self.disabled.add(kind)
        self.target[kind] = self.restore[kind] = 0

    def set(self, kind, n):
        if kind in self.disabled:
            return None
        self.target[kind] = clamp_count(kind, n)
        if self.pending:                  # sent while the ego is parked by a reset: also what the next 2D Pose Estimate brings back
            self.restore[kind] = self.target[kind]
        return self.target[kind]

    def delete_all(self):
        before = dict(self.target)
        for k in KINDS:
            self.target[k] = 0
        return before

    def reset_begin(self):
        if not self.pending:
            self.restore = dict(self.target)

    def reset_end(self, start_mode):
        if start_mode:
            self.pending = False
            self.target = self.restored()
        else:
            self.pending = True

    def pose_estimate(self):
        if not self.pending:
            return False
        self.pending = False
        self.target = self.restored()
        return True

    def restored(self):
        """the remembered targets, a disabled kind always 0 (disable() may have raced with a reset_begin() in another thread)"""
        return {k: (0 if k in self.disabled else v) for k, v in self.restore.items()}

    def missing(self, kind, live):
        return max(0, self.target[kind] - live)

    def trim(self, kind, items, ego=None):
        """items [(key, x, y)] of one kind -> the keys to remove so that at most the target remains (excess_keys)"""
        return excess_keys(items, self.target[kind], ego)


def excess_keys(items, target, ego=None):
    """items [(key, x, y)] of one kind in insertion order -> the keys to remove so that at most target remain: all of them (in order) for 0,
    else the farthest from the ego (the newest when the ego is unknown)"""
    if target <= 0:
        return [k for k, _, _ in items]
    n = len(items) - target
    if n <= 0:
        return []
    if ego is None:
        return [k for k, _, _ in items[::-1][:n]]
    far = sorted(items, key=lambda it: -math.hypot(it[1] - ego[0], it[2] - ego[1]))
    return [k for k, _, _ in far[:n]]


def near_keys(items, ego, r):
    """items [(key, x, y)] -> the keys closer than r to ego (x, y)"""
    return [k for k, x, y in items if math.hypot(x - ego[0], y - ego[1]) < r]


def spot_clear(x, y, ego, others, ego_r, r, home=None):
    """a vehicle may start at (x, y): not within ego_r of the ego (x, y) or the start pose home (x, y), not within r of any other (x, y)"""
    if ego is not None and math.hypot(ego[0] - x, ego[1] - y) < ego_r:
        return False
    if home is not None and math.hypot(home[0] - x, home[1] - y) < ego_r:
        return False
    return all(math.hypot(ox - x, oy - y) > r for ox, oy in others)


class Breaker:
    """trips when `n` failures fall within `window` seconds (record() -> True once, at the trip); bounded memory"""

    def __init__(self, n, window):
        self.n, self.window, self.times, self.tripped = n, window, collections.deque(maxlen=n), False

    def record(self, now):
        self.times.append(now)
        if not self.tripped and len(self.times) == self.n and now - self.times[0] <= self.window:
            self.tripped = True
            return True
        return False


class Backoff:
    """spawn attempts: every `base` seconds while they succeed; after n failures in a row the next one waits min(cap, base * 2**n)"""

    def __init__(self, base, cap, start=0.0):
        self.base, self.cap, self.next_t, self.fails = base, cap, start, 0

    def due(self, now):
        return now >= self.next_t

    def record(self, ok, now):
        if ok:
            self.fails = 0
            self.next_t = now + self.base
        else:
            self.fails = min(self.fails + 1, 30)
            self.next_t = now + min(self.cap, self.base * 2 ** self.fails)


class Stats:
    """counters of a long run and the summary line every `every` seconds (0 = never)"""

    def __init__(self, every, now):
        self.every, self.t0, self.last = every, now, now
        self.added = {k: 0 for k in KINDS}
        self.removed = {k: {r: 0 for r in REASONS + ("other",)} for k in KINDS}
        self.failed_spawns = {k: 0 for k in KINDS}

    def add(self, kind):
        self.added[kind] += 1

    def remove(self, kind, reason, n=1):
        self.removed[kind][reason if reason in REASONS else "other"] += n

    def spawn_failed(self, kind):
        self.failed_spawns[kind] += 1

    def due(self, now):
        if self.every <= 0.0 or now - self.last < self.every:
            return False
        self.last = now
        return True

    def line(self, now, live, target, user, sizes):
        parts = [f"{NAMES[k]} {live[k]}/{target[k]}" for k in KINDS]
        rem = []
        for k in KINDS:
            r = ", ".join(f"{why} {n}" for why, n in self.removed[k].items() if n)
            rem.append(f"{NAMES[k]} +{self.added[k]} -{sum(self.removed[k].values())}" + (f" ({r})" if r else ""))
        fails = ", ".join(f"{NAMES[k]} {n}" for k, n in self.failed_spawns.items() if n) or "none"
        size = ", ".join(f"{k} {v}" for k, v in sizes.items())
        return (f"scene after {(now - self.t0) / 3600.0:.2f} h: {', '.join(parts)} (live/target; added in RViz: {user['vehicles']} vehicles, "
                f"{user['pedestrians']} pedestrians); since start: {'; '.join(rem)}; failed spawn attempts: {fails}; tracked: {size}")


# ---- geometry ---------------------------------------------------------------------------------------------------------------------------------
class Polyline:
    """[(x, y, z)] with arc length"""

    def __init__(self, pts):
        out = []
        for p in pts:
            p = (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
            if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-6:
                out.append(p)
        self.pts = out
        self.s = [0.0]
        for a, b in zip(out, out[1:]):
            self.s.append(self.s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.length = self.s[-1]

    def point(self, s):
        if len(self.pts) == 1:
            return self.pts[0]
        s = max(0.0, min(self.length, s))
        i = min(max(bisect.bisect_right(self.s, s) - 1, 0), len(self.pts) - 2)
        seg = self.s[i + 1] - self.s[i]
        t = 0.0 if seg <= 0.0 else (s - self.s[i]) / seg
        a, b = self.pts[i], self.pts[i + 1]
        return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])

    def heading(self, s):
        x0, y0, _ = self.point(s - 0.5)
        x1, y1, _ = self.point(s + 0.5)
        return math.atan2(y1 - y0, x1 - x0)

    def project(self, x, y, s_lo=None, s_hi=None):
        """closest point to (x, y) between the arc lengths s_lo and s_hi -> (s, distance)"""
        n = len(self.pts)
        if n < 2:
            return 0.0, math.hypot(x - self.pts[0][0], y - self.pts[0][1])
        i0 = 0 if s_lo is None else max(bisect.bisect_right(self.s, s_lo) - 1, 0)
        i1 = n - 2 if s_hi is None else min(bisect.bisect_right(self.s, s_hi), n - 2)
        best = None
        for i in range(i0, i1 + 1):
            (x0, y0, _), (x1, y1, _) = self.pts[i], self.pts[i + 1]
            dx, dy = x1 - x0, y1 - y0
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 == 0.0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
            d = math.hypot(x - x0 - t * dx, y - y0 - t * dy)
            if best is None or d < best[1]:
                best = (self.s[i] + t * math.sqrt(L2), d)
        return best

    def sub(self, s0, s1):
        """the piece from s0 to s1 (s1 < s0: walked backwards)"""
        lo, hi = max(0.0, min(s0, s1)), min(self.length, max(s0, s1))
        pts = [self.point(lo)] + [p for p, s in zip(self.pts, self.s) if lo < s < hi] + [self.point(hi)]
        return Polyline(pts if s1 >= s0 else pts[::-1])


def offset_line(pts, d):
    """the polyline shifted by d to the left of its direction (d < 0: right); vertex normals are the mean of the two segment normals"""
    n = len(pts)
    out = []
    for i in range(n):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        if L == 0.0:
            continue
        nx, ny = -dy / L, dx / L
        z = pts[i][2] if len(pts[i]) > 2 else 0.0
        out.append((pts[i][0] + d * nx, pts[i][1] + d * ny, z))
    return out


def mean_dist(a, b, n=9):
    """mean distance between two polylines sampled at n equal fractions of their length"""
    pa, pb = Polyline(a), Polyline(b)
    if pa.length == 0.0 or pb.length == 0.0:
        return 0.0
    return sum(math.hypot(pa.point(pa.length * i / (n - 1))[0] - pb.point(pb.length * i / (n - 1))[0],
                          pa.point(pa.length * i / (n - 1))[1] - pb.point(pb.length * i / (n - 1))[1]) for i in range(n)) / n


def resample(pts, step):
    """points every `step` m along the polyline (end point included)"""
    pl = Polyline(pts)
    if pl.length == 0.0:
        return list(pl.pts)
    k = max(1, int(math.ceil(pl.length / step)))
    return [pl.point(pl.length * i / k) for i in range(k + 1)]


class RoadIndex:
    """the drivable lanelets as polygons (left bound + reversed right bound) with a grid, for 'is this point on a road' and 'how far to a curb'"""
    CELL = 20.0

    def __init__(self, roads):
        self.polys, self.boxes = [], []
        self.poly_grid, self.seg_grid = {}, {}
        xs, ys = [], []
        for r in roads:
            poly = [(p[0], p[1]) for p in r["left"]] + [(p[0], p[1]) for p in r["right"][::-1]]
            if len(poly) < 3:
                continue
            i = len(self.polys)
            self.polys.append(poly)
            bx = (min(p[0] for p in poly), min(p[1] for p in poly), max(p[0] for p in poly), max(p[1] for p in poly))
            self.boxes.append(bx)
            xs += [bx[0], bx[2]]
            ys += [bx[1], bx[3]]
            for c in self.cells(bx):
                self.poly_grid.setdefault(c, []).append(i)
            for bound in (r["left"], r["right"]):
                for a, b in zip(bound, bound[1:]):
                    seg = (a[0], a[1], b[0], b[1])
                    for c in self.cells((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))):
                        self.seg_grid.setdefault(c, []).append(seg)
        self.bbox = (min(xs), min(ys), max(xs), max(ys)) if xs else (0.0, 0.0, 0.0, 0.0)

    def cells(self, box):
        c = self.CELL
        for i in range(int(math.floor(box[0] / c)), int(math.floor(box[2] / c)) + 1):
            for j in range(int(math.floor(box[1] / c)), int(math.floor(box[3] / c)) + 1):
                yield (i, j)

    def inside(self, x, y):
        for i in self.poly_grid.get((int(math.floor(x / self.CELL)), int(math.floor(y / self.CELL))), ()):
            b = self.boxes[i]
            if b[0] <= x <= b[2] and b[1] <= y <= b[3] and point_in_poly(x, y, self.polys[i]):
                return True
        return False

    def curb_dist(self, x, y):
        """distance to the nearest left/right bound segment, at most CELL"""
        best = self.CELL
        ci, cj = int(math.floor(x / self.CELL)), int(math.floor(y / self.CELL))
        for i in (ci - 1, ci, ci + 1):
            for j in (cj - 1, cj, cj + 1):
                for x0, y0, x1, y1 in self.seg_grid.get((i, j), ()):
                    best = min(best, seg_dist(x, y, x0, y0, x1, y1))
        return best

    def sidewalk(self, x, y):
        return not self.inside(x, y) and self.curb_dist(x, y) >= CURB_GAP

    def on_map(self, x, y):
        b = self.bbox
        return b[0] - MAP_MARGIN <= x <= b[2] + MAP_MARGIN and b[1] - MAP_MARGIN <= y <= b[3] + MAP_MARGIN


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def seg_dist(x, y, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0.0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
    return math.hypot(x - x0 - t * dx, y - y0 - t * dy)


def valid_runs(pts, ok, min_len):
    """split pts at the points that fail ok(x, y): the runs of at least min_len m"""
    runs, cur = [], []
    for p in pts:
        if ok(p[0], p[1]):
            cur.append(p)
        else:
            if len(cur) > 1 and Polyline(cur).length >= min_len:
                runs.append(cur)
            cur = []
    if len(cur) > 1 and Polyline(cur).length >= min_len:
        runs.append(cur)
    return runs


def chain_pieces(pieces, join=1.5, max_turn=math.radians(45.0)):
    """join polylines whose end meets the start of another (within `join` m, turning less than max_turn) into longer ones"""
    pieces = [list(p) for p in pieces if len(p) >= 2]
    starts = {}
    for i, p in enumerate(pieces):
        starts.setdefault((round(p[0][0] / join), round(p[0][1] / join)), []).append(i)
    used, has_pred = set(), set()
    nxt = {}
    for i, p in enumerate(pieces):
        ex, ey = p[-1][0], p[-1][1]
        h_end = math.atan2(p[-1][1] - p[-2][1], p[-1][0] - p[-2][0])
        best = None
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for j in starts.get((round(ex / join) + di, round(ey / join) + dj), ()):
                    if j == i or j in has_pred:
                        continue
                    q = pieces[j]
                    d = math.hypot(q[0][0] - ex, q[0][1] - ey)
                    turn = abs(math.atan2(math.sin(math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]) - h_end),
                                          math.cos(math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]) - h_end)))
                    if d <= join and turn <= max_turn and (best is None or d < best[0]):
                        best = (d, j)
        if best is not None:
            nxt[i] = best[1]
            has_pred.add(best[1])
    out = []
    for i in range(len(pieces)):
        if i in has_pred or i in used:
            continue
        line, k = [], i
        while k is not None and k not in used:
            used.add(k)
            line += pieces[k] if not line else pieces[k][1:]
            k = nxt.get(k)
        out.append(line)
    for i in range(len(pieces)):                       # closed loops: every piece has a predecessor
        if i in used:
            continue
        line, k = [], i
        while k is not None and k not in used:
            used.add(k)
            line += pieces[k] if not line else pieces[k][1:]
            k = nxt.get(k)
        out.append(line)
    return out


class PedRoutes:
    """where the pedestrians of the scene walk, built once from the map:
      roads       [dict(id, centre, left, right, left_id, right_id, left_virtual, right_virtual)]  drivable lanelets, points (x, y, z),
                  bounds in the driving direction; a bound is a road edge when no other drivable lanelet uses the same line (id) and it is not
                  a virtual line (junction areas)
      crosswalks  [dict(id, centre)]  crosswalk lanelets, centre line from one side of the road to the other
    """

    def __init__(self, roads, crosswalks):
        self.index = RoadIndex(roads)
        self.crossings = []                           # (tag, Polyline), both directions
        for cw in crosswalks:
            for pts in (list(cw["centre"]), list(cw["centre"])[::-1]):
                route = self.crossing_route(pts)
                if route is not None:
                    self.crossings.append((f"crosswalk {cw['id']}", route))
        self.sidewalks = self.build_sidewalks(roads)
        if not crosswalks:
            self.crossings = self.mid_crossings(roads)
        self.walk_cum = []
        total = 0.0
        for s in self.sidewalks:
            total += s.length
            self.walk_cum.append(total)
        self.last_cross = {}                          # crossing tag -> time a crossing last started there (bounded by the crossings)

    # -- building
    def crossing_route(self, pts):
        """the crosswalk centre line, extended by up to CROSS_EXT m at both ends while the extension stays off the roads"""
        if len(pts) < 2:
            return None
        pl = Polyline(pts)
        if pl.length < 2.0:
            return None
        ends = []
        for s, sign in ((0.0, -1.0), (pl.length, 1.0)):
            x, y, z = pl.point(s)
            h = pl.heading(s)
            ext = 0.0
            for e in (CROSS_EXT, 1.5, 1.0, 0.5):
                ex, ey = x + sign * e * math.cos(h), y + sign * e * math.sin(h)
                if not self.index.inside(ex, ey):
                    ext = e
                    break
            ends.append((x + sign * ext * math.cos(h), y + sign * ext * math.sin(h), z))
        return Polyline([ends[0]] + pl.pts[1:-1] + [ends[1]])

    def build_sidewalks(self, roads):
        use = {}
        for r in roads:
            use[r["left_id"]] = use.get(r["left_id"], 0) + 1
            use[r["right_id"]] = use.get(r["right_id"], 0) + 1
        pieces = []
        for r in roads:
            for side, sign in (("left", 1.0), ("right", -1.0)):
                if use[r[side + "_id"]] != 1 or r.get(side + "_virtual"):
                    continue
                half = mean_dist(r["centre"], r[side])
                d = max(SIDE_OFFSET[0], min(SIDE_OFFSET[1], half + SIDE_GAP))
                line = offset_line(resample(r["centre"], 1.0), sign * d)
                if len(line) >= 2:
                    pieces.append(line)
        out = []
        for line in chain_pieces(pieces):
            for run in valid_runs(resample(line, 1.0), self.index.sidewalk, MIN_WALK):
                out.append(Polyline(run))
        return out

    def mid_crossings(self, roads):
        """a map without crosswalks: straight across a lane every MID_CROSS_EVERY m where both sides end on a sidewalk within MID_CROSS_MAX m"""
        out = []
        for r in roads:
            pl = Polyline(r["centre"])
            k = int(pl.length // MID_CROSS_EVERY)
            for i in range(1, k + 1):
                s = i * MID_CROSS_EVERY - MID_CROSS_EVERY / 2.0
                x, y, z = pl.point(s)
                h = pl.heading(s)
                nx, ny = -math.sin(h), math.cos(h)
                ends = []
                for sign in (1.0, -1.0):
                    d = 0.5
                    while d <= MID_CROSS_MAX and not self.index.sidewalk(x + sign * d * nx, y + sign * d * ny):
                        d += 0.5
                    if d > MID_CROSS_MAX:
                        break
                    ends.append((x + sign * d * nx, y + sign * d * ny, z))
                if len(ends) == 2:
                    tag = f"lanelet {r['id']} at {s:.0f} m"
                    out.append((tag, Polyline([ends[0], (x, y, z), ends[1]])))
                    out.append((tag, Polyline([ends[1], (x, y, z), ends[0]])))
        return out

    # -- choosing
    def pick(self, rng, now, ego, home, vehicles, peds, crossing_now, crossing_max, tries=20):
        """a route for a new pedestrian -> (Polyline, 'cross' | 'walk', tag) or None (nothing free now: try again later)
        ego, home: (x, y) or None; vehicles, peds: [(x, y)]; crossing_now: pedestrians crossing now"""
        want_cross = bool(self.crossings) and crossing_now < crossing_max and rng.random() < CROSS_SHARE
        for attempt in range(tries):
            if want_cross and attempt < tries // 2:
                tag, route = self.crossings[rng.randrange(len(self.crossings))]
                if not self.crossing_ok(tag, route, now, ego, home, vehicles):
                    continue
                x, y, _ = route.point(0.0)
                if any(math.hypot(px - x, py - y) < PED_PED_R for px, py in peds):
                    continue
                return route, "cross", tag
            if not self.sidewalks:
                continue
            i = bisect.bisect_left(self.walk_cum, rng.random() * self.walk_cum[-1])
            side = self.sidewalks[min(i, len(self.sidewalks) - 1)]
            s0 = rng.uniform(0.0, side.length)
            length = rng.uniform(*WALK_LEN)
            sign = 1.0 if rng.random() < 0.5 else -1.0
            if (side.length - s0 if sign > 0 else s0) < length and (s0 if sign > 0 else side.length - s0) > (side.length - s0 if sign > 0 else s0):
                sign = -sign                                  # the other way has more room: fewer short walks (and replacements)
            route = side.sub(s0, s0 + sign * length)
            if route.length < MIN_WALK:
                continue
            x, y, _ = route.point(0.0)
            if not self.free([(x, y)], ego, home, PED_EGO_R):
                continue
            if any(math.hypot(vx - x, vy - y) < PED_VEHICLE_R for vx, vy in vehicles):
                continue
            if any(math.hypot(px - x, py - y) < PED_PED_R for px, py in peds):
                continue
            return route, "walk", "road edge"
        return None

    def crossing_ok(self, tag, route, now, ego, home, vehicles):
        """a crossing may start now: the crosswalk was not used in the last CROSS_GAP s, the whole crossing keeps PED_EGO_R from the ego and its
        start pose, and no vehicle is within CROSS_VEHICLE_R of its middle"""
        if now - self.last_cross.get(tag, -1e18) < CROSS_GAP:
            return False
        if not self.free(route.pts, ego, home, PED_EGO_R):
            return False
        mx, my, _ = route.point(route.length / 2.0)
        return not any(math.hypot(vx - mx, vy - my) < CROSS_VEHICLE_R for vx, vy in vehicles)

    @staticmethod
    def free(pts, ego, home, r):
        for c in (ego, home):
            if c is not None and any(math.hypot(p[0] - c[0], p[1] - c[1]) < r for p in pts):
                return False
        return True

    def note_crossing(self, tag, now):
        self.last_cross[tag] = now

    def off_road_step(self, x, y, sx, sy):
        """the straight step from (x, y) to (sx, sy) stays off the roads (sampled every 0.5 m)"""
        steps = max(1, int(math.hypot(sx - x, sy - y) / 0.5))
        return not any(self.index.inside(x + (sx - x) * i / steps, y + (sy - y) * i / steps) for i in range(1, steps + 1))

    def continuation(self, rng, x, y, z=0.0, heading=None):
        """walk on along a road edge that passes within CONT_R m of (x, y), in a direction at most MAX_TURN off `heading` (None: any; after a
        crossing: left or right at random; at the end of a road edge: on round the corner, never back), reached by a straight step that stays
        off the roads -> Polyline or None"""
        cands = []
        for side in self.sidewalks:
            s0, d = side.project(x, y)
            if d > CONT_R:
                continue
            for sign, room in ((1.0, side.length - s0), (-1.0, s0)):
                if room < MIN_WALK:
                    continue
                h = side.heading(s0) if sign > 0 else side.heading(s0) + math.pi
                if heading is not None and abs(math.atan2(math.sin(h - heading), math.cos(h - heading))) > MAX_TURN:
                    continue
                cands.append((side, s0, sign, room))
        rng.shuffle(cands)
        for side, s0, sign, room in cands:
            walk = side.sub(s0, s0 + sign * min(room, rng.uniform(*WALK_LEN)))
            sx, sy, _ = walk.point(0.0)
            if self.off_road_step(x, y, sx, sy):
                return Polyline([(x, y, z)] + walk.pts)
        return None

    def next_route(self, rng, now, x, y, z, walk, heading, ego, home, vehicles, crossing_now, crossing_max):
        """what a pedestrian at the end of its route does next -> (Polyline, 'cross' | 'walk', tag) or None (it is replaced): after a crossing it
        walks on along the road edge there (continuation); at the end of a road edge it crosses, half of the time, at a crosswalk that starts
        within CONT_R m when the crossing rules of pick allow it (crossing limit, CROSS_GAP, the ego, vehicles near the crosswalk), else it walks
        on round the corner (continuation in its walking direction)"""
        if walk != "cross" and crossing_now < crossing_max and rng.random() < 0.5:
            cands = [(tag, route) for tag, route in self.crossings
                     if math.hypot(route.pts[0][0] - x, route.pts[0][1] - y) <= CONT_R and self.crossing_ok(tag, route, now, ego, home, vehicles)]
            rng.shuffle(cands)
            for tag, route in cands:
                if self.off_road_step(x, y, route.pts[0][0], route.pts[0][1]):
                    return Polyline([(x, y, z)] + route.pts), "cross", tag
        route = self.continuation(rng, x, y, z, None if walk == "cross" else heading)
        return (route, "walk", "road edge") if route is not None else None


def follow(route, x, y, s):
    """a pedestrian at (x, y) that has come s m along its route -> (goal heading or None, new s, 'walk' | 'end' | 'off_route')
    It heads for the route point LOOKAHEAD m ahead of its progress; the progress never goes back."""
    s_new, lat = route.project(x, y, s - 1.0, s + 2.0 * LOOKAHEAD)
    s_new = max(s, s_new)
    if s_new >= route.length - 0.3:
        return None, s_new, "end"
    if lat > MAX_DEV:
        return None, s_new, "off_route"
    tx, ty, _ = route.point(s_new + LOOKAHEAD)
    if math.hypot(tx - x, ty - y) < 1e-6:
        return route.heading(s_new), s_new, "walk"
    return math.atan2(ty - y, tx - x), s_new, "walk"


def ped_deadline(route, v):
    """seconds a pedestrian may take for its route before it is replaced: twice the walking time plus a minute"""
    return 2.0 * route.length / max(v, 0.1) + 60.0
