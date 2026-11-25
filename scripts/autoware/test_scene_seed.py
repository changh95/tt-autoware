#!/usr/bin/env python3
"""test_scene_seed.py - checks of scene_seed.py, the scene population of rviz_assist.py (pure Python, no ROS, no lanelet2):

  python3 -B -I scripts/autoware/test_scene_seed.py

Options and defaults, the count bookkeeping over Delete All / Reset / 2D Pose Estimate sequences (also against the old traffic code of
rviz_assist.py as a reference model), spawn rules on synthetic lane geometry, pedestrian routes (crosswalks, road edges, mid-block crossings),
route following together with ped_walk.py, replacement, back-off, seeding, and a 100000-step simulated run that must stay bounded.
"""
import argparse
import collections
import contextlib
import io
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ped_walk as pw  # noqa: E402
import scene_seed as ss  # noqa: E402

N = 0
FAILS = []


def check(ok, what):
    global N
    N += 1
    if not ok:
        FAILS.append(what)
        print("FAIL " + what)


def parse(argv):
    ap = argparse.ArgumentParser()
    ss.add_args(ap)
    ap.add_argument("--map-relay", type=float, default=3.0)          # as in rviz_assist.py (test_rviz_scene.py parses with the real parser)
    ap.add_argument("--pcd-relay", type=float, default=6.0)
    a, rest = ap.parse_known_args(argv)
    return ss.resolve_counts(a), a, rest


# ---- options -------------------------------------------------------------------------------------------------------------------------------
c, a, _ = parse([])
check(c == {"car": 10, "bus": 2, "ped": 6}, f"no options: 10 cars, 2 buses, 6 pedestrians ({c})")
check((a.traffic, a.buses, a.pedestrians, a.stats_every) == (10, 2, 6, 5.0), "resolve_counts writes the ints back; summary every 5 min")
c, _, rest = parse(["--ped-speed", "1.2", "--traffic", "10"])            # what run_rviz_sim.sh passes
check(c == {"car": 10, "bus": 2, "ped": 6} and rest == ["--ped-speed", "1.2"], f"run_rviz_sim.sh's command line gets the new defaults ({c})")
c, a, _ = parse(["--traffic", "4", "--seed", "1", "--pcd-relay", "0", "--map-relay", "0"])   # run_obstacle_scenes.sh (Phase 2 'traffic' scene)
check(c == {"car": 4, "bus": 0, "ped": 0} and "headless" in a.scene_note and "buses" in a.scene_note and "pedestrians" in a.scene_note,
      f"run_obstacle_scenes.sh (both relays 0): cars only, as the Phase 2 scene was measured ({c}, note: {a.scene_note})")
c, a, _ = parse(["--traffic", "10", "--ped-speed", "1.2"])
check(a.scene_note == "", "run_rviz_sim.sh's command line: no note")
for argv, want in ((["--map-relay", "0"], (10, 2, 6)), (["--pcd-relay", "0"], (10, 2, 6)), (["--map-relay", "0", "--pcd-relay", "0", "--buses", "3"], (10, 3, 0)),
                   (["--map-relay", "0", "--pcd-relay", "0", "--scene", "demo"], (10, 2, 6)), (["--map-relay", "0", "--pcd-relay", "0", "--scene", "light"], (5, 1, 3))):
    c, a, _ = parse(argv)
    check((c["car"], c["bus"], c["ped"]) == want, f"{' '.join(argv)} -> {want} ({c}; note '{a.scene_note}')")
c, a, _ = parse(["--map-relay", "0", "--pcd-relay", "0", "--buses", "3"])
check("pedestrians" in a.scene_note and "buses" not in a.scene_note, "the note names only what the headless default turned off")
for scene, want in (("off", (0, 0, 0)), ("light", (5, 1, 3)), ("demo", (10, 2, 6))):
    c, _, _ = parse(["--scene", scene])
    check((c["car"], c["bus"], c["ped"]) == want, f"--scene {scene} -> {want} ({c})")
c, _, _ = parse(["--scene", "light", "--traffic", "7"])
check(c == {"car": 7, "bus": 1, "ped": 3}, "an explicit count wins over the preset")
c, _, _ = parse(["--scene", "off", "--pedestrians", "2"])
check(c == {"car": 0, "bus": 0, "ped": 2}, "--scene off --pedestrians 2: only pedestrians")
c, _, _ = parse(["--buses", "-3", "--pedestrians", "1000", "--traffic", "0"])
check(c == {"car": 0, "bus": 0, "ped": ss.MAX_COUNT["ped"]}, f"counts are clamped to 0..MAX_COUNT ({c})")
err = io.StringIO()
try:
    with contextlib.redirect_stderr(err):
        parse(["--scene", "busy"])
    check(False, "an unknown --scene is refused")
except SystemExit as e:
    check(e.code == 2, "an unknown --scene is refused")
c, a, _ = parse(["--stats-every", "0"])
check(a.stats_every == 0.0, "--stats-every 0 is accepted (no summary)")

# ---- count bookkeeping -----------------------------------------------------------------------------------------------------------------------
T = ss.Targets({"car": 10, "bus": 2, "ped": 6})
check(T.target == {"car": 10, "bus": 2, "ped": 6} and not T.pending, "start: the configured targets")
check(T.set("bus", 3) == 3 and T.target["bus"] == 3, "set a count")
check(T.set("ped", 0) == 0 and T.target["ped"] == 0, "count 0")
check(T.set("car", 10 ** 6) == ss.MAX_COUNT["car"], "a count topic is clamped too")
T.set("car", 10)
check(T.missing("car", 7) == 3 and T.missing("car", 12) == 0, "missing() is never negative")
T = ss.Targets({"car": 10, "bus": 2, "ped": 6}, disabled=("car", "bus"))
check(T.target == {"car": 0, "bus": 0, "ped": 6} and T.set("bus", 4) is None and T.target["bus"] == 0, "--no-cars: cars and buses stay 0, their topics are refused")
T.reset_begin()
T.delete_all()
T.reset_end(False)
T.pose_estimate()
check(T.target == {"car": 0, "bus": 0, "ped": 6}, "a disabled kind stays 0 through a reset")

# Delete All Objects: everything stays away, a 2D Pose Estimate does not bring it back, the topic does
T = ss.Targets({"car": 10, "bus": 2, "ped": 6})
before = T.delete_all()
check(before == {"car": 10, "bus": 2, "ped": 6} and T.target == {"car": 0, "bus": 0, "ped": 0}, "Delete All: every target 0 (returns the old ones)")
check(not T.pose_estimate() and T.target == {"car": 0, "bus": 0, "ped": 0}, "Delete All: a 2D Pose Estimate does not bring them back")
T.set("ped", 4)
check(T.target == {"car": 0, "bus": 0, "ped": 4}, "Delete All: the count topic brings one kind back")

# RViz Reset (park): DELETE_ALL echo, then pending until the next 2D Pose Estimate
T = ss.Targets({"car": 10, "bus": 2, "ped": 6})
T.reset_begin()
T.delete_all()                 # the reset's own DELETE_ALL comes back on the topic
T.reset_end(False)
check(T.pending and T.target == {"car": 0, "bus": 0, "ped": 0}, "reset (park): nothing while the ego is parked")
check(T.pose_estimate() and T.target == {"car": 10, "bus": 2, "ped": 6}, "reset (park): the next 2D Pose Estimate brings all three back")
check(not T.pose_estimate() and T.target == {"car": 10, "bus": 2, "ped": 6}, "a further 2D Pose Estimate changes nothing")
# two resets before the pose estimate: the first memory is kept
T.reset_begin(); T.delete_all(); T.reset_end(False)
T.reset_begin(); T.delete_all(); T.reset_end(False)
check(T.pose_estimate() and T.target == {"car": 10, "bus": 2, "ped": 6}, "two resets in a row: the targets before the first come back")
# reset (start mode): back at once
T = ss.Targets({"car": 3, "bus": 1, "ped": 2})
T.reset_begin(); T.delete_all(); T.reset_end(True)
check(not T.pending and T.target == {"car": 3, "bus": 1, "ped": 2}, "reset (start): the targets are back at once")
# 50 reset / pose estimate cycles and a Delete All in between: never more than configured
T = ss.Targets({"car": 10, "bus": 2, "ped": 6})
ok = True
for i in range(50):
    T.reset_begin(); T.delete_all(); T.reset_end(i % 3 == 0)
    T.pose_estimate()
    ok &= all(T.target[k] <= {"car": 10, "bus": 2, "ped": 6}[k] for k in ss.KINDS)
check(ok and T.target == {"car": 10, "bus": 2, "ped": 6}, "50 reset cycles: the targets never exceed the configured ones and come back each time")


class LegacyTraffic:
    """the traffic bookkeeping of rviz_assist.py before scene_seed.py (copied logic): the reference the three kinds must follow"""

    def __init__(self, n):
        self.traffic_target, self.traffic_pending, self.traffic_restore = n, False, 0

    def on_count(self, n):
        self.traffic_target = max(0, int(n))
        if self.traffic_pending:          # the one deliberate change (see Targets.set): a count sent while parked is what the pose estimate brings back
            self.traffic_restore = self.traffic_target

    def delete_all(self):
        self.traffic_target = 0

    def reset(self, start):
        if not self.traffic_pending:
            self.traffic_restore = self.traffic_target
        self.delete_all()
        if start:
            self.traffic_pending = False
            self.traffic_target = self.traffic_restore
        else:
            self.traffic_pending = True

    def pose(self):
        self.parked = False
        if self.traffic_pending:
            self.traffic_pending = False
            self.traffic_target = self.traffic_restore


rng = random.Random(7)
same = True
for run in range(200):
    n0 = rng.randrange(0, 20)
    L = LegacyTraffic(n0)
    T = ss.Targets({"car": n0, "bus": n0 % 5, "ped": n0 % 7})
    for _ in range(50):
        ev = rng.choice(("count", "delete", "reset_park", "reset_start", "pose", "pose"))
        if ev == "count":
            n = rng.randrange(0, 30)
            L.on_count(n)
            for k in ss.KINDS:
                T.set(k, n)
        elif ev == "delete":
            L.delete_all()
            T.delete_all()
        elif ev.startswith("reset"):
            L.reset(ev == "reset_start")
            T.reset_begin(); T.delete_all(); T.reset_end(ev == "reset_start")
        else:
            L.pose()
            T.pose_estimate()
        same &= (L.traffic_target == T.target["car"] and L.traffic_pending == T.pending)
check(same, "10000 random events: the car target follows the old traffic bookkeeping (count, Delete All, reset park/start, pose; one deliberate change)")
T = ss.Targets({"car": 10, "bus": 2, "ped": 6})
T.reset_begin(); T.delete_all(); T.reset_end(False)
T.set("car", 3)
check(T.target["car"] == 3 and T.pose_estimate() and T.target == {"car": 3, "bus": 2, "ped": 6},
      "a count sent while the ego is parked takes effect at once and is kept by the next 2D Pose Estimate (before: the old count came back)")

# ---- excess / near / spot rules ----------------------------------------------------------------------------------------------------------
items = [("a", 0.0, 0.0), ("b", 50.0, 0.0), ("c", 10.0, 0.0), ("d", 100.0, 0.0)]
check(ss.excess_keys(items, 0, (0.0, 0.0)) == ["a", "b", "c", "d"], "count 0: all of them, in their order (the old removal order)")
check(ss.excess_keys(items, 4, (0.0, 0.0)) == [] and ss.excess_keys(items, 9, None) == [], "at or under the target: none")
check(ss.excess_keys(items, 2, (0.0, 0.0)) == ["d", "b"], "lowered count: the farthest from the ego go")
check(ss.excess_keys(items, 3, None) == ["d"], "lowered count, no ego: the newest goes")
check(ss.near_keys(items, (0.0, 0.0), 15.0) == ["a", "c"], "near_keys: within the radius")
rng = random.Random(3)
legacy_same = True
for _ in range(5000):
    ego = (rng.uniform(-50, 50), rng.uniform(-50, 50)) if rng.random() < 0.8 else None
    others = [(rng.uniform(-50, 50), rng.uniform(-50, 50)) for _ in range(rng.randrange(0, 8))]
    x, y = rng.uniform(-50, 50), rng.uniform(-50, 50)
    old = not (ego is not None and math.hypot(ego[0] - x, ego[1] - y) < 25.0) and all(math.hypot(ox - x, oy - y) > 12.0 for ox, oy in others)
    legacy_same &= old == ss.spot_clear(x, y, ego, others, ss.VEHICLE["car"]["ego_r"], ss.VEHICLE["car"]["r"])
check(legacy_same, "5000 random spots: the car spawn rule is the old clear_at (ego 25 m, others 12 m)")
check(not ss.spot_clear(0.0, 0.0, None, [], 30.0, 18.0, home=(10.0, 0.0)) and ss.spot_clear(0.0, 0.0, None, [], 30.0, 18.0, home=(40.0, 0.0)),
      "a bus does not start near the ego's start pose")
check(not ss.spot_clear(0.0, 0.0, (100.0, 0.0), [(17.0, 0.0)], 30.0, 18.0) and ss.spot_clear(0.0, 0.0, (100.0, 0.0), [(19.0, 0.0)], 30.0, 18.0),
      "a bus keeps 18 m from other object centres")
check(ss.VEHICLE["bus"]["speed"][1] < ss.VEHICLE["car"]["speed"][1] and ss.VEHICLE["bus"]["r"] > ss.VEHICLE["car"]["r"], "buses: slower band, more room")

# ---- back-off --------------------------------------------------------------------------------------------------------------------------------
B = ss.Backoff(2.0, 30.0, start=4.0)
check(not B.due(3.9) and B.due(4.0), "back-off: first attempt at the start time")
t, waits = 4.0, []
for _ in range(7):
    B.record(False, t)
    waits.append(B.next_t - t)
    t = B.next_t
check(waits == [4.0, 8.0, 16.0, 30.0, 30.0, 30.0, 30.0], f"back-off after failures: 4, 8, 16, capped at 30 s ({waits})")
B.record(True, t)
check(B.next_t - t == 2.0 and B.fails == 0, "a success resets the back-off")
for _ in range(1000):
    B.record(False, t)
check(B.fails <= 30 and B.next_t - t == 30.0, "the failure count is bounded")

# ---- stats -----------------------------------------------------------------------------------------------------------------------------------
S = ss.Stats(300.0, 0.0)
check(not S.due(299.0) and S.due(300.0) and not S.due(301.0) and S.due(600.5), "summary every 5 minutes")
check(not ss.Stats(0.0, 0.0).due(1e9), "--stats-every 0: never")
S.add("car"); S.add("car"); S.remove("car", "end"); S.remove("ped", "something new"); S.spawn_failed("bus")
line = S.line(3600.0, {"car": 1, "bus": 0, "ped": 0}, {"car": 10, "bus": 2, "ped": 6}, {"vehicles": 0, "pedestrians": 1}, {"followers": 1, "walkers": 1})
check("cars 1/10" in line and "buses 0/2" in line and "pedestrians 0/6" in line and "1.00 h" in line and "cars +2 -1 (end 1)" in line
      and "other 1" in line and "buses 1" in line and "followers 1" in line, f"summary line: {line}")
rng = random.Random(5)
for _ in range(100000):
    S.remove(rng.choice(ss.KINDS), rng.choice(ss.REASONS + ("x", "y", "z")))
check(all(len(v) == len(ss.REASONS) + 1 for v in S.removed.values()), "the counters do not grow with new reason texts")


# ---- synthetic map ---------------------------------------------------------------------------------------------------------------------------
def line(x0, y0, x1, y1, n=21, z=0.0):
    return [(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1), z) for i in range(n)]


def road(lid, x0, y0, x1, y1, left_id, right_id, half=1.5, left_virtual=False, right_virtual=False):
    """one lane from (x0, y0) to (x1, y1), bounds `half` m to the left and right"""
    L = math.hypot(x1 - x0, y1 - y0)
    nx, ny = -(y1 - y0) / L * half, (x1 - x0) / L * half
    return dict(id=lid, centre=line(x0, y0, x1, y1), left=line(x0 + nx, y0 + ny, x1 + nx, y1 + ny), right=line(x0 - nx, y0 - ny, x1 - nx, y1 - ny),
                left_id=left_id, right_id=right_id, left_virtual=left_virtual, right_virtual=right_virtual)


# a two-way road along x (0..200; lanes at y -1.5 eastbound and +1.5 westbound, the middle line y 0 shared), and a two-way road from the south
# (x 147..153, y -100..-3) that meets it; a crosswalk across the long road at x 60
# (each direction of the long road is two consecutive lanelets with their own bound lines, as in a real map)
ROADS = [road(1, 0, -1.5, 100, -1.5, 10, 11), road(5, 100, -1.5, 200, -1.5, 13, 14), road(2, 200, 1.5, 100, 1.5, 13, 12), road(6, 100, 1.5, 0, 1.5, 10, 15),
         road(3, 151.5, -100, 151.5, -3, 20, 21), road(4, 148.5, -3, 148.5, -100, 20, 22)]
CW = [dict(id=500, centre=line(60, -3.2, 60, 3.2, n=5))]
R = ss.PedRoutes(ROADS, CW)
I = R.index
check(I.inside(10, -1) and I.inside(10, 2.9) and not I.inside(10, 3.1) and not I.inside(10, -4) and I.inside(150, -50), "road index: inside / outside")
check(abs(I.curb_dist(10, -4.0) - 1.0) < 1e-9 and abs(I.curb_dist(10, 4.2) - 1.2) < 1e-9, "road index: distance to the curb")
check(I.sidewalk(10, -4.2) and not I.sidewalk(10, -3.2) and not I.sidewalk(10, 0.0), "sidewalk: off the road and 0.5 m from the curb")
check(I.on_map(-20, 0) and not I.on_map(-40, 0) and not I.on_map(100, 140), "on_map: the lanelets plus 30 m")

centres = [Polyline_c for Polyline_c in (ss.Polyline(r["centre"]) for r in ROADS)]
side_ok, offs = True, []
for sw in R.sidewalks:
    for p in sw.pts:
        side_ok &= I.sidewalk(p[0], p[1])
        offs.append(min(c.project(p[0], p[1])[1] for c in centres))
check(len(R.sidewalks) >= 4 and side_ok, f"sidewalks: {len(R.sidewalks)} pieces, every point off the roads and away from the curbs")
check(all(ss.SIDE_OFFSET[0] - 1e-6 <= d <= ss.SIDE_OFFSET[1] + 1e-6 for d in offs), f"sidewalks: 2.5 to 4 m from the nearest lane centre line ({min(offs):.2f}..{max(offs):.2f})")
check(not any(abs(p[1]) < 3.0 for sw in R.sidewalks for p in sw.pts if p[0] < 140), "no sidewalk on the shared middle line")
check(any(p[1] > 4.0 for sw in R.sidewalks for p in sw.pts) and any(p[1] < -4.0 for sw in R.sidewalks for p in sw.pts if p[0] < 140),
      "sidewalks on both sides of the two-way road")
check(not any(146.0 < p[0] < 154.0 and -6.0 < p[1] < 0.0 for sw in R.sidewalks for p in sw.pts), "the sidewalk stops before the side road (no walking across it)")
check(any(146.0 < p[0] < 154.0 and p[1] > 4.0 for sw in R.sidewalks for p in sw.pts), "... and goes on along the far side of the T junction")
long_sw = max(R.sidewalks, key=lambda s: s.length)
check(long_sw.length > 140.0, f"the pieces of consecutive lanes are joined (longest {long_sw.length:.0f} m)")
R_virtual = ss.PedRoutes([road(1, 0, -1.5, 200, -1.5, 10, 11, right_virtual=True), road(2, 200, 1.5, 0, 1.5, 10, 12)], [])
check(any(p[1] > 4.0 for sw in R_virtual.sidewalks for p in sw.pts), "... the other side still has its sidewalk")
check(not any(p[1] < 0 for sw in R_virtual.sidewalks for p in sw.pts), "a virtual bound (junction area) is no road edge")

check(len(R.crossings) == 2 and {t for t, _ in R.crossings} == {"crosswalk 500"}, "the crosswalk gives two crossings (both directions)")
for tag, cr in R.crossings:
    x0, y0, _ = cr.point(0.0)
    x1, y1, _ = cr.point(cr.length)
    check(not I.inside(x0, y0) and not I.inside(x1, y1) and I.inside(*cr.point(cr.length / 2.0)[:2]), f"{tag}: starts and ends off the road, crosses it")
    check(abs(cr.length - (6.4 + 2 * ss.CROSS_EXT)) < 1e-6, f"{tag}: crosswalk plus {ss.CROSS_EXT} m at both ends ({cr.length:.2f} m)")
R_mid = ss.PedRoutes(ROADS[:4], [])
check(len(R_mid.crossings) > 10, f"no crosswalk in the map: mid-block crossings instead ({len(R_mid.crossings)})")
IM = R_mid.index
check(all(IM.sidewalk(*cr.point(0.0)[:2]) and IM.sidewalk(*cr.point(cr.length)[:2]) and IM.inside(*cr.point(cr.length / 2.0)[:2]) and cr.length < 2 * ss.MID_CROSS_MAX
          for _, cr in R_mid.crossings), "mid-block crossings: sidewalk to sidewalk, straight across, bounded length")
check(not any(146.0 < cr.pts[0][0] < 154.0 for _, cr in R.crossings) and not R.crossings[0][0].startswith("lanelet"), "with a crosswalk in the map: no mid-block crossings")

# ---- picking spots ---------------------------------------------------------------------------------------------------------------------------
rng = random.Random(11)
ego, home = (30.0, -1.5), (100.0, 1.5)
vehicles = [(ego[0], ego[1]), (120.0, -1.5), (5.0, 1.5)]
peds = [(10.0, -4.2)]
kinds = collections.Counter()
rules_ok, cross_ok = True, True
for i in range(3000):
    got = R.pick(rng, 1000.0 + i * 30.0, ego, home, vehicles, peds, 0, 2)
    if got is None:
        continue
    route, kind, tag = got
    kinds[kind] += 1
    x, y, _ = route.point(0.0)
    rules_ok &= math.hypot(x - ego[0], y - ego[1]) >= ss.PED_EGO_R and math.hypot(x - home[0], y - home[1]) >= ss.PED_EGO_R
    rules_ok &= all(math.hypot(x - vx, y - vy) >= ss.PED_VEHICLE_R for vx, vy in vehicles) or kind == "cross"
    rules_ok &= all(math.hypot(x - px, y - py) >= ss.PED_PED_R for px, py in peds)
    rules_ok &= route.length >= ss.MIN_WALK if kind == "walk" else True
    if kind == "cross":
        cross_ok &= all(math.hypot(p[0] - c[0], p[1] - c[1]) >= ss.PED_EGO_R for p in route.pts for c in (ego, home))
        mx, my, _ = route.point(route.length / 2.0)
        cross_ok &= all(math.hypot(mx - vx, my - vy) >= ss.CROSS_VEHICLE_R for vx, vy in vehicles)
check(rules_ok, "3000 picks: no start near the ego, its start pose, a vehicle or another pedestrian; walks at least 15 m")
check(cross_ok and kinds["cross"] > 0, f"crossings keep away from the ego and start only with no vehicle near the crosswalk ({dict(kinds)})")
share = kinds["cross"] / max(1, sum(kinds.values()))
check(0.25 < share < 0.45, f"about {ss.CROSS_SHARE:.0%} of the new pedestrians cross ({share:.1%})")
rng = random.Random(12)
got = [R.pick(rng, 5000.0 + i * 30, None, None, [], [], 2, 2) for i in range(300)]
check(all(g is None or g[1] == "walk" for g in got), "the crossing limit reached: no new crossing")
R.note_crossing("crosswalk 500", 100.0)
rng = random.Random(13)
got = [R.pick(rng, 110.0, None, None, [], [], 0, 5) for _ in range(300)]
check(all(g is None or g[1] == "walk" for g in got), "a crosswalk is not used again within CROSS_GAP seconds")
got = [R.pick(rng, 121.0, None, None, [], [], 0, 5) for _ in range(300)]
check(any(g is not None and g[1] == "cross" for g in got), "... and is used again afterwards")
check(R.pick(random.Random(1), 0.0, None, None, [(x, y) for x in range(-40, 260, 4) for y in range(-110, 30, 4)], [], 0, 2) is None,
      "vehicles everywhere: no spot (None, the caller backs off)")
check(len(R.last_cross) <= len(R.crossings), "the crossing memory is bounded by the crossings of the map")


def walk_route(route, v=1.2, dt=0.1, obstacles=(), seconds=300.0):
    """drive a pedestrian along its route like rviz_assist.tick_walkers does for the scene pedestrians"""
    x, y, _ = route.point(0.0)
    s, side, t, state = 0.0, None, 0.0, "walk"
    worst = math.inf
    while t < seconds:
        goal, s, state = ss.follow(route, x, y, s)
        if state != "walk":
            break
        yaw, side = pw.ped_heading(x, y, goal, 0.3, list(obstacles), side, step=v * dt)
        if yaw is not None:
            x += v * dt * math.cos(yaw)
            y += v * dt * math.sin(yaw)
        if obstacles:
            worst = min(worst, pw.margin(x, y, 0.3, list(obstacles))[0])
        t += dt
    return state, t, (x, y), worst


tag, cr = R.crossings[0]
state, t, end, _ = walk_route(cr)
check(state == "end" and abs(t - cr.length / 1.2) < 1.0, f"a crossing ends at the far side after length / speed ({t:.1f} s for {cr.length:.1f} m)")
x_end, y_end, _ = cr.point(cr.length)
rng = random.Random(4)
conts = [R.continuation(rng, x_end, y_end) for _ in range(40)]
check(all(c is not None and c.length >= ss.MIN_WALK and abs(c.pts[0][0] - x_end) < 1e-9 and abs(c.pts[0][1] - y_end) < 1e-9 for c in conts),
      "after a crossing the pedestrian walks on along the road edge from where it is")
check(all(not I.inside(*c.point(t)[:2]) for c in conts for t in [i * 0.25 for i in range(int(c.length * 4) + 1)]),
      "... and the walk on (with the step onto the road edge) never enters a road")
check(len({round(c.pts[-1][0]) > x_end for c in conts}) == 2, "... to the left or the right")
check(R.continuation(random.Random(1), 60.0, -40.0) is None, "no road edge near: no walk on (replaced)")
R2 = ss.PedRoutes(ROADS, CW)                                   # fresh crossing memory
nr = R2.next_route(random.Random(3), 500.0, 58.0, -4.2, 0.0, "walk", 0.0, None, None, [], 0, 2)
check(nr is not None and nr[1] == "cross" and nr[2] == "crosswalk 500" and nr[0].pts[0][:2] == (58.0, -4.2) and nr[0].pts[-1][1] > 4.0,
      "a road-edge walk that ends at a crosswalk goes on across it")
check(all(R2.next_route(random.Random(i), 500.0, 58.0, -4.2, 0.0, "walk", 0.0, None, None, [], 2, 2)[1] == "walk" for i in range(20)),
      "... not when the crossing limit is reached (it walks on instead)")
check(all(R2.next_route(random.Random(i), 500.0, 58.0, -4.2, 0.0, "walk", 0.0, None, None, [(60.0, 1.5)], 0, 2)[1] == "walk" for i in range(20)),
      "... not with a vehicle near the crosswalk")
check(all(R2.next_route(random.Random(i), 500.0, 58.0, -4.2, 0.0, "walk", 0.0, (70.0, -1.5), None, [], 0, 2)[1] == "walk" for i in range(20)),
      "... not near the ego")
R2.note_crossing("crosswalk 500", 495.0)
check(all(R2.next_route(random.Random(i), 500.0, 58.0, -4.2, 0.0, "walk", 0.0, None, None, [], 0, 2)[1] == "walk" for i in range(20)),
      "... not within CROSS_GAP of the last crossing there")
nr = R2.next_route(random.Random(2), 500.0, 20.0, -4.2, 0.0, "walk", 0.0, None, None, [], 0, 2)
check(nr is not None and nr[1] == "walk" and nr[0].pts[-1][0] > 20.0 + ss.MIN_WALK - 1.0, "a road-edge walk that ends in the middle walks on in its direction")
nr = [R2.next_route(random.Random(i), 500.0, 146.0, -4.2, 0.0, "walk", 0.0, None, None, [], 0, 2) for i in range(20)]
check(all(g is not None and g[1] == "walk" and g[0].pts[-1][1] < -4.2 - ss.MIN_WALK + 1.0 and abs(g[0].pts[-1][0] - 145.8) < 0.5 for g in nr),
      "at the end of the road edge (junction) it walks on round the corner, down the side road, never back")
check(R2.next_route(random.Random(2), 500.0, 60.0, -40.0, 0.0, "walk", 0.0, None, None, [], 0, 2) is None, "nothing to walk on to: replaced")
nr = R2.next_route(random.Random(2), 500.0, 60.0, 5.2, 0.0, "cross", math.pi / 2, None, None, [], 0, 2)
check(nr is not None and nr[1] == "walk" and nr[0].length >= ss.MIN_WALK, "a crossing that ends goes on along the road edge")
sw = ss.Polyline([(0.0, -4.2, 0.0), (40.0, -4.2, 0.0)])
car_on_sidewalk = (20.0, -4.2, 0.0, 4.0, 1.8)
state, t, end, worst = walk_route(sw, obstacles=[car_on_sidewalk])
check(state == "end" and worst > 0.0, f"a car parked on the sidewalk: the pedestrian goes around it and reaches the end ({t:.1f} s, margin {worst:.2f} m)")
goal, s, st = ss.follow(sw, 10.0, 3.0, 9.0)
check(st == "off_route", "pushed more than MAX_DEV off the route: replaced")
goal, s, st = ss.follow(sw, 12.0, -4.2, 15.0)
check(st == "walk" and s == 15.0, "the progress never goes back")
goal, s, st = ss.follow(sw, 12.0, -6.2, 12.0)
check(st == "walk" and goal > 0.0, "off to the side: it heads back to the route")
check(ss.ped_deadline(sw, 1.2) > 40.0 / 1.2 and ss.ped_deadline(sw, 0.0) < 1e9, "deadline: longer than the walk, finite")

# ---- review round 2: rules the first tests did not pin down ------------------------------------------------------------------------------
# a crossing does not start on a pedestrian who stands at its start
Rp = ss.PedRoutes(ROADS, CW)
starts = [cr.pts[0][:2] for _, cr in Rp.crossings]
rng = random.Random(21)
got = [Rp.pick(rng, 1e5 + i * 50.0, None, None, [], starts, 0, 9) for i in range(400)]
rng = random.Random(21)
ctrl = [Rp.pick(rng, 1e5 + i * 50.0, None, None, [], [], 0, 9) for i in range(400)]
check(not any(g is not None and g[1] == "cross" for g in got) and any(g is not None and g[1] == "cross" for g in ctrl),
      "a crossing does not start where another pedestrian stands (and does without one)")
# the start pose (home) keeps crossings away like the ego does
tag0, cr0 = Rp.crossings[0]
check(not Rp.crossing_ok(tag0, cr0, 1e6, None, (70.0, 0.0), []) and Rp.crossing_ok(tag0, cr0, 1e6, None, (100.0, 0.0), []),
      "crossing_ok: no crossing within 20 m of the ego's start pose")
check(not Rp.crossing_ok(tag0, cr0, 1e6, (70.0, 0.0), None, []), "crossing_ok: no crossing within 20 m of the ego")
# a narrow one-lane road (2.4 m) with road edges on both sides (2.5 m from the centre) and a crosswalk at x 50: the other side is only 5 m away
R3 = ss.PedRoutes([road(1, 0, 0, 100, 0, 30, 31, half=1.2)], [dict(id=600, centre=line(50, -1.3, 50, 1.3, n=3))])
check(len(R3.sidewalks) == 2 and {round(sw.pts[0][1], 1) for sw in R3.sidewalks} == {2.5, -2.5}, "narrow road: a road edge on each side, 2.5 m out")
ok_c = True
for i in range(40):
    c = R3.continuation(random.Random(i), 90.0, 2.5, 0.0, math.pi)
    ok_c &= c is not None and c.pts[1][1] > 0.0
check(ok_c, "walk on: never across the road to the road edge on the other side (the step would cross the lane)")
crosses, ok_d = 0, True
for i in range(60):
    nr = R3.next_route(random.Random(i), 1e6, 50.0, 2.5, 0.0, "walk", 0.0, None, None, [], 0, 2)
    if nr is not None and nr[1] == "cross":
        crosses += 1
        (x0, y0, _), (x1, y1, _) = nr[0].pts[0], nr[0].pts[1]
        ok_d &= y1 > 0.0 and not any(R3.index.inside(x0 + (x1 - x0) * i / 20.0, y0 + (y1 - y0) * i / 20.0) for i in range(21))
check(crosses > 5 and ok_d, f"at a crosswalk: it crosses from its own side, never first walks over the lane to the far start ({crosses} crossings)")
# deadline: exactly twice the walking time plus a minute
check(abs(ss.ped_deadline(ss.Polyline([(0.0, 0.0, 0.0), (12.0, 0.0, 0.0)]), 1.2) - (2.0 * 12.0 / 1.2 + 60.0)) < 1e-9, "deadline = 2 x walking time + 60 s")
# a walk heads the way with more room: it never ends at a road-edge end while the other way had more room than it walked
rng = random.Random(8)
viol, walks = 0, 0
for i in range(600):
    g = R3.pick(rng, 1e6 + i, None, None, [], [], 9, 9)
    if g is None or g[1] != "walk":
        continue
    walks += 1
    route = g[0]
    side = min(R3.sidewalks, key=lambda sw: sw.project(*route.pts[0][:2])[1])
    s0, se = side.project(*route.pts[0][:2])[0], side.project(*route.pts[-1][:2])[0]
    at_end = (se > s0 and abs(se - side.length) < 1e-6) or (se < s0 and se < 1e-6)
    other = s0 if se > s0 else side.length - s0
    viol += at_end and other > route.length + 1e-6
check(walks > 300 and viol == 0, f"walks take the side with more room ({viol} of {walks} walks ran into a road-edge end with more room the other way)")
# turning a kind off for good (the node does it when its scene code fails)
T = ss.Targets({"car": 10, "bus": 2, "ped": 6})
T.reset_begin(); T.delete_all(); T.reset_end(False)
T.disable("ped")
check(T.pose_estimate() and T.target == {"car": 10, "bus": 2, "ped": 0} and T.set("ped", 4) is None, "disable: 0 at once, after the 2D Pose Estimate, and the topic is refused")
T.reset_begin(); T.delete_all(); T.reset_end(True)
check(T.target["ped"] == 0 and T.target["bus"] == 2, "disable: a later reset does not bring it back")
check(T.trim("car", [("a", 0.0, 0.0), ("b", 9.0, 0.0)], (0.0, 0.0)) == [] and T.trim("ped", [("a", 0.0, 0.0)], None) == ["a"], "Targets.trim = excess_keys at the target")
# disable() runs in another thread than the reset: if a reset_begin() copied the target just before, the remembered count may still be there
T = ss.Targets({"car": 10, "bus": 2, "ped": 6})
T.reset_begin(); T.delete_all(); T.reset_end(False)
T.disable("bus")
T.restore["bus"] = 2                                                  # what the race leaves behind
check(T.pose_estimate() and T.target["bus"] == 0, "a disabled kind stays 0 even if a racing reset remembered its count (2D Pose Estimate)")
T.reset_begin()
T.restore["bus"] = 2                                                  # the race again, this time with --reset-ego start
T.delete_all(); T.reset_end(True)
check(T.target["bus"] == 0 and T.target["car"] == 10, "... and after a reset that puts everything back at once")
# the breaker class under its own parameters: 20 failures within 60 s trip it, once (the node uses Breaker(20, 600 s), pinned by test_rviz_scene.py)
B2 = ss.Breaker(20, 60.0)
trips = [B2.record(t * 3.5) for t in range(19)]                      # 19 failures in 63 s
check(not any(trips), "breaker: 19 failures do not trip it")
B2 = ss.Breaker(20, 60.0)
trips = [B2.record(t * 4.0) for t in range(40)]                      # one every 4 s: 20 span 76 s
check(not any(trips), "breaker: 20 failures spread over more than 60 s do not trip it")
B2 = ss.Breaker(20, 60.0)
trips = [B2.record(t * 1.0) for t in range(40)]
check(trips.count(True) == 1 and trips.index(True) == 19 and len(B2.times) == 20, "breaker: the 20th failure within 60 s trips it, once; memory bounded")

# ---- seeding ---------------------------------------------------------------------------------------------------------------------------------


def picks(seed, n=200):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        g = R.pick(rng, 1e6 + i * 50.0, (30.0, -1.5), None, [], [], 0, 2)
        out.append(None if g is None else (g[1], g[2], tuple(round(v, 6) for p in g[0].pts for v in p)))
    return out


check(picks(20261125) == picks(20261125), "the same seed gives the same pedestrians")
check(picks(20261125) != picks(20261126), "another seed gives others")
check(random.Random("20261125:ped").random() == random.Random("20261125:ped").random(), "string seeds (per kind) are repeatable")

# ---- a long run --------------------------------------------------------------------------------------------------------------------------------
# The node's scene bookkeeping as pure calls, 100000 steps of 0.1 s (2.8 h): objects come and go (end, stuck, pushed off), the count topics,
# Delete All, resets (park and start) and 2D Pose Estimates arrive at random; spawning goes through Backoff and PedRoutes.pick.
# Each step: never more objects than the target, the spawned-id ring and every map stay bounded, added - removed = live.
rng = random.Random(99)
CONF = {"car": 10, "bus": 2, "ped": 6}
T = ss.Targets(CONF)
live = {k: collections.OrderedDict() for k in ss.KINDS}       # key -> (x, y, crossing?)
spawned = collections.deque(maxlen=500)
offs = {"car": 3.0, "bus": 4.0, "ped": 5.0}
back = {k: ss.Backoff({"car": 1.0, "bus": 2.0, "ped": 1.0}[k], 30.0, start=offs[k]) for k in ss.KINDS}
S = ss.Stats(300.0, 0.0)
ego = (30.0, -1.5)
over, max_live, summaries, n_key = 0, 0, 0, 0
for step in range(100000):
    now = step * 0.1
    ev = rng.random()
    if ev < 0.0002:                                           # Delete All Objects
        for k in ss.KINDS:
            S.remove(k, "delete_all", len(live[k]))
            live[k].clear()
        T.delete_all()
    elif ev < 0.0004:                                         # RViz Reset
        T.reset_begin()
        for k in ss.KINDS:
            S.remove(k, "reset", len(live[k]))
            live[k].clear()
        T.delete_all()
        T.reset_end(rng.random() < 0.3)
    elif ev < 0.0008:                                         # 2D Pose Estimate somewhere: the objects near it are replaced
        ego = (rng.uniform(0, 200), rng.choice((-1.5, 1.5)))
        T.pose_estimate()
        for k in ss.KINDS:
            for key in T.trim(k, [(q, p[0], p[1]) for q, p in live[k].items()], ego):
                live[k].pop(key)
                S.remove(k, "count")
            r = ss.VEHICLE[k]["replace_r"] if k != "ped" else ss.PED_REPLACE_R
            for key in ss.near_keys([(q, p[0], p[1]) for q, p in live[k].items()], ego, r):
                live[k].pop(key)
                S.remove(k, "ego")
    elif ev < 0.0010:                                         # a count topic (also 0 and absurd values)
        k = rng.choice(ss.KINDS)
        if T.set(k, rng.choice((0, 1, 3, CONF[k], 500))) is not None:
            for key in T.trim(k, [(q, p[0], p[1]) for q, p in live[k].items()], ego):
                live[k].pop(key)
                S.remove(k, "count")
    for k in ss.KINDS:                                        # objects end, get stuck, are pushed off
        for key in [q for q in live[k] if rng.random() < 0.002]:
            live[k].pop(key)
            S.remove(k, rng.choice(("end", "stuck", "off_route", "too_old")))
    for k in ss.KINDS:                                        # spawning
        if T.missing(k, len(live[k])) and back[k].due(now):
            if k == "ped":
                vehicles = [(p[0], p[1]) for kk in ("car", "bus") for p in live[kk].values()] + [ego]
                got = R.pick(rng, now, ego, None, vehicles, [(p[0], p[1]) for p in live["ped"].values()],
                             sum(1 for p in live["ped"].values() if p[2]), max(1, T.target["ped"] // 3))
                ok = got is not None
                if ok:
                    x, y, _ = got[0].point(0.0)
                    if got[1] == "cross":
                        R.note_crossing(got[2], now)
                    pos = (x, y, got[1] == "cross")
            else:
                ok = rng.random() < 0.7
                pos = (rng.uniform(0, 200), rng.choice((-1.5, 1.5)), False)
            back[k].record(ok, now)
            if ok:
                n_key += 1
                key = n_key.to_bytes(16, "big")
                live[k][key] = pos
                spawned.append(key)
                S.add(k)
            else:
                S.spawn_failed(k)
    over += sum(1 for k in ss.KINDS if len(live[k]) > T.target[k])
    max_live = max(max_live, sum(len(v) for v in live.values()))
    if S.due(now):
        summaries += 1
check(over == 0, f"100000 steps: never more objects of a kind than its target ({over} violations)")
check(max_live <= sum(ss.MAX_COUNT.values()) and len(spawned) <= 500 and len(R.last_cross) <= len(R.crossings),
      f"100000 steps: bounded (at most {max_live} objects, id ring {len(spawned)}, crossing memory {len(R.last_cross)})")
check(all(S.added[k] - sum(S.removed[k].values()) == len(live[k]) for k in ss.KINDS), "100000 steps: added - removed = live for every kind")
check(summaries == int(100000 * 0.1 // 300), f"a summary line every 5 minutes ({summaries} in 2.8 h)")
check(sum(S.added.values()) > 1000, f"100000 steps: the scene kept being replenished ({S.added})")

print(f"test_scene_seed: {N - len(FAILS)} checks passed" + (f", {len(FAILS)} FAILED" if FAILS else ""))
sys.exit(1 if FAILS else 0)
