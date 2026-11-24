#!/usr/bin/env python3
"""test_video_scenario.py - host tests of the demo-video tooling (no ROS, no lanelet2, no docker, no container):
    python3 -B -I scripts/autoware/test_video_scenario.py
video_lib.py (geometry, map, route picking, scenario validation, placement and motion, monitor, captions, verdict, RViz config copy),
video_scenario.py's ROS-free commands (--check, --pick-route, --make-rviz-config), and record_rviz_video.sh (bash -n, shellcheck when
installed, --dry-run with a docker on PATH that fails if it is called). Checks that need the sample map (~/autoware_data or $AUTOWARE_DATA)
or the session's RViz config ($TTAW_HOME/tmp/rviz_sim/autoware.rviz) are skipped, and listed, when those files are missing.
Writes only to a temporary directory. Prints "test_video_scenario: N checks passed" and exits 0, or lists the failures and exits 1.
"""
import glob
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import video_lib as vl  # noqa: E402

PASSED, FAILED, SKIPPED = [], [], []
HOME = os.path.expanduser("~")
REAL_MAP = os.path.join(os.environ.get("AUTOWARE_DATA", os.path.join(HOME, "autoware_data")), "maps/sample-map-planning/lanelet2_map.osm")
SESSION_RVIZ = os.path.join(os.environ.get("TTAW_HOME", os.path.join(HOME, "ttaw-phase0")), "tmp/rviz_sim/autoware.rviz")
SCRIPT = os.path.join(HERE, "video_scenario.py")
RECORDER = os.path.join(HERE, "record_rviz_video.sh")


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    if not cond:
        print(f"FAIL: {what}")


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def skip(what, why):
    SKIPPED.append(f"{what} ({why})")


# ---- synthetic map ------------------------------------------------------------------------------------------------------------------
def arc_pts(cx, cy, r, a0, a1, n=12):
    """(x, y, tangent heading) along a circle arc from angle a0 to a1 (counter-clockwise when a1 > a0)"""
    turn = math.pi / 2 if a1 > a0 else -math.pi / 2
    return [(cx + r * math.cos(a), cy + r * math.sin(a), a + turn) for a in (a0 + (a1 - a0) * k / n for k in range(n + 1))]


def line_pts(x0, y0, x1, y1, n=6):
    th = math.atan2(y1 - y0, x1 - x0)
    return [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n, th) for k in range(n + 1)]


def synth_osm(path):
    """one-way lanelets (3 m wide) given by their centre lines; bounds are the centre line offset by +-1.5 m, and lanelets that meet share
    the bound nodes (same coordinates -> same node), which is what makes them successors.
      L0 (-16,0)->(0,0) map edge | L1 (0,0)->(60,0) | L2 ->(120,0) | L3 ->(180,0) | J1 left turn (r 15) ->(195,15) | L4 ->(195,75) |
      L5 ->(195,135) | L6 ->(195,195) | S1 straight junction (180,0)->(195,0) | L7 ->(255,0) | L8 ->(315,0) |
      D1 dead end from (120,0): right turn r 10, then 10 m south (no successor)"""
    lanes = {
        10: (line_pts(-16, 0, 0, 0, 2), {}), 11: (line_pts(0, 0, 60, 0), {}), 12: (line_pts(60, 0, 120, 0), {}), 13: (line_pts(120, 0, 180, 0), {}),
        14: (arc_pts(180, 15, 15, -math.pi / 2, 0), {"turn_direction": "left"}), 15: (line_pts(195, 15, 195, 75), {}),
        16: (line_pts(195, 75, 195, 135), {}), 17: (line_pts(195, 135, 195, 195), {}),
        18: (line_pts(180, 0, 195, 0, 2), {"turn_direction": "straight"}), 19: (line_pts(195, 0, 255, 0), {}), 20: (line_pts(255, 0, 315, 0), {}),
        21: (arc_pts(120, -10, 10, math.pi / 2, 0) + line_pts(130, -10, 130, -20, 2)[1:], {}),
    }
    node_id, nodes, ways, rels = {}, [], [], []

    def nid(x, y):
        k = (round(x, 3), round(y, 3))
        if k not in node_id:
            node_id[k] = len(node_id) + 1
            nodes.append(f"  <node id='{node_id[k]}' lat='0' lon='0'><tag k='local_x' v='{x:.4f}'/><tag k='local_y' v='{y:.4f}'/>"
                         f"<tag k='ele' v='10.0'/></node>")
        return node_id[k]

    wid = 1000
    for lid, (pts, tags) in lanes.items():
        bounds = []
        for side in (1.0, -1.0):
            ids = []
            for x, y, th in pts:
                ids.append(nid(x - side * 1.5 * math.sin(th), y + side * 1.5 * math.cos(th)))
            wid += 1
            ways.append(f"  <way id='{wid}'>" + "".join(f"<nd ref='{i}'/>" for i in ids) + "</way>")
            bounds.append(wid)
        t = {"type": "lanelet", "subtype": "road", "one_way": "yes"}
        t.update(tags)
        rels.append(f"  <relation id='{lid}'><member type='way' ref='{bounds[0]}' role='left'/><member type='way' ref='{bounds[1]}' role='right'/>"
                    + "".join(f"<tag k='{k}' v='{v}'/>" for k, v in t.items()) + "</relation>")
    with open(path, "w") as f:
        f.write("<?xml version='1.0' encoding='UTF-8'?>\n<osm version='0.6'>\n" + "\n".join(nodes + ways + rels) + "\n</osm>\n")


def straight_path(length=200.0, yaw=0.0):
    return vl.Path([(k * math.cos(yaw), k * math.sin(yaw), 0.0) for k in range(0, int(length) + 1, 5)])


def base_scenario(**over):
    sc = {"name": "t", "start": [0.0, 0.0, 0.0, 0.0], "checkpoints": [[50.0, 0.0, 0.0, 0.0]], "goal": [150.0, 0.0, 0.0, 0.0],
          "interventions": [
              {"name": "p1", "kind": "ped_cross", "trigger": {"when_ego_passes_s": 20}},
              {"name": "b1", "kind": "car_cut_in", "class": "BUS", "appear": "at_start", "trigger": {"when_ego_passes_s": 40},
               "placement": {"at_s": 70, "lateral_m": -20, "turn_radius_m": 10}, "exit_turn": {"at_s": 120, "side": "right", "radius_m": 9}},
              {"name": "c1", "kind": "parked_beside", "appear": "at_start", "trigger": {"when_ego_passes_s": 60},
               "placement": {"at_s": 100, "lateral_m": 3.8}}]}
    sc.update(over)
    return sc


# ---- tests --------------------------------------------------------------------------------------------------------------------------
def test_geometry():
    p = straight_path(100.0)
    x, y, z, yaw = p.to_world(30.0, 2.0)
    check(close(x, 30.0) and close(y, 2.0) and close(yaw, 0.0), "Path.to_world: l > 0 is to the LEFT of the driving direction (+y when heading east)")
    s, l, th, d = p.project(30.0, -2.5)
    check(close(s, 30.0) and close(l, -2.5) and close(d, 2.5), "Path.project inverts to_world (right side: l < 0)")
    x, y, _, _ = p.pose_at(110.0)
    check(close(x, 110.0) and close(y, 0.0), "Path.point continues straight beyond the end")
    q = vl.Path([(0, 0, 0), (50, 0, 0), (50, 50, 0)])
    x, y, _, yaw = q.to_world(60.0, 1.0)
    check(close(x, 49.0) and close(y, 10.0) and close(yaw, math.pi / 2), "Path.to_world after a 90 degree corner: left of north is west")
    check(close(q.max_turn_deg(), 90.0, 1.0), "Path.max_turn_deg finds the 90 degree corner")
    u = vl.Path([(0, 0, 0), (100, 0, 0), (100, 4, 0), (0, 4, 0)])          # a U: the return leg runs 4 m beside the outgoing leg
    s_far = u.project(30.0, 3.5, 150.0, 210.0)[0]
    s_near = u.project(30.0, 3.5, 0.0, 60.0)[0]
    check(s_far > 150.0 and s_near < 60.0, "Path.project with a window picks the leg the ego is on, not the nearest leg of a U")
    sp = vl.sub_path(q, 10.0, 80.0)
    check(close(sp.length, 70.0, 1e-6), "sub_path has the requested length")
    e = vl.ego_rect(0, 0, 0)
    check(close(vl.poly_gap(e, vl.object_rect(10.79, 0, 0, 4.0, 1.8)), 5.0, 1e-9), "footprint gap: front bumper (3.79 m) to a car 5 m ahead")
    check(vl.poly_gap(e, vl.object_rect(4.5, 0, 0, 4.0, 1.8)) < 0, "footprint gap: overlapping boxes give a negative gap")
    check(close(vl.footprint_gap((0, 0, 0), (0, 3.0, 0), 0.6, 0.6), 3.0 - 0.95 - 0.3, 1e-9), "footprint gap to a pedestrian beside the ego")


def test_projection():
    E, N = vl.utm_forward(0.0, 141.0, 54)
    check(close(E, 500000.0, 1e-6) and close(N, 0.0, 1e-6), "UTM: the central meridian of zone 54 at the equator is (500000, 0)")
    # independent reference: on the central meridian the northing is k0 times the meridian arc, integrated numerically here (Simpson)
    a, f = 6378137.0, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    phi, n = math.radians(36.0), 2000
    fm = [a * (1 - e2) / (1 - e2 * math.sin(phi * k / n) ** 2) ** 1.5 for k in range(n + 1)]
    arc = phi / n / 3.0 * (fm[0] + fm[-1] + 4 * sum(fm[1:-1:2]) + 2 * sum(fm[2:-1:2]))
    E2, N2 = vl.utm_forward(36.0, 141.0, 54)
    check(close(E2, 500000.0, 1e-6) and close(N2, 0.9996 * arc, 0.001), "UTM: northing at 36 deg on the central meridian = k0 x meridian arc (1 mm)")
    check(vl.mgrs_square_origin("54SVE") == (54, 400000.0, 1900000.0), "MGRS 54SVE square origin: easting 400 km, northing 1900 km (mod 2000 km)")
    check(vl.mgrs_square_origin("33TWN") == (33, 500000.0, 1200000.0), "MGRS 33TWN square origin (odd zone, no row offset)")


def test_synthetic_map(tmp):
    path = os.path.join(tmp, "synth.osm")
    synth_osm(path)
    lm = vl.LaneMap.from_osm(path)
    check(len(lm.lanes) == 12 and lm.grid is None, "synthetic map: 12 lanelets, local_x/local_y used, no MGRS grid needed")
    check(lm.lanes[13].succ == [14, 18] and lm.lanes[12].succ == [13, 21], "successors from shared bound end nodes (two branches each)")
    check(lm.lanes[21].succ == [] and lm.lanes[10].pred == [], "dead end and map edge have no successor / predecessor")
    check(lm.shortest(11, 16) == [11, 12, 13, 14, 15, 16], "shortest successor chain through the left turn")
    check(lm.shortest(15, 11) is None, "no route against the lane direction")
    rp = lm.route_path([11, 12, 13, 14, 15], (10.0, 0.0), (195.0, 50.0))
    check(abs(rp.length - (170.0 + 15 * math.pi / 2 + 35.0)) < 0.5, "route_path length: trimmed at the start and goal projections")
    hit = lm.nearest_lane(100.0, 0.3, 0.0)
    check(hit[0] == 12 and close(hit[2], 0.3, 1e-6), "nearest_lane with heading")
    check(lm.nearest_lane(100.0, 0.3, math.pi) is None, "nearest_lane refuses a heading against the lane")
    check(lm.lanes_at(100.0, 1.0) == [12] and lm.lanes_at(100.0, 2.0) == [], "lanes_at: inside the 3 m lane, outside beyond 1.5 m")
    sc, errs = vl.validate_scenario({"start": [30.0, 0.0, 10.0, 0.0], "checkpoints": [[150.0, 0.0, 10.0, 0.0]], "goal": [195.0, 100.0, 10.0, math.pi / 2]})
    ids, sp = vl.scenario_route(lm, sc)
    check(not errs and ids == [11, 12, 13, 14, 15, 16], "scenario_route: start -> checkpoint -> goal along successors")
    bad, _ = vl.validate_scenario({"start": [30.0, 0.0, 10.0, math.pi], "goal": [195.0, 100.0, 10.0, math.pi / 2]})
    try:
        vl.scenario_route(lm, bad)
        ok = False
    except ValueError:
        ok = True
    check(ok, "scenario_route refuses a start whose heading does not fit its lane")
    return lm


def test_pick_route(lm):
    a = vl.pick_route(lm, 5, 120.0, 260.0, edge_margin=20.0, require_turn_deg=45.0, avoid=[])
    b = vl.pick_route(lm, 5, 120.0, 260.0, edge_margin=20.0, require_turn_deg=45.0, avoid=[])
    check(a == b, "pick_route is deterministic for a seed")
    starts, ok_len, ok_turn, ok_cp, ok_edge, ok_goal = set(), True, True, True, True, True
    for seed in range(1, 31):
        r = vl.pick_route(lm, seed, 120.0, 260.0, edge_margin=20.0, require_turn_deg=45.0, avoid=[])
        starts.add((r["start_lanelet"], r["goal_lanelet"]))
        ok_len &= 120.0 <= r["length_m"] <= 260.0
        ok_turn &= r["max_turn_deg_per_25m"] >= 45.0 and 14 in r["lanelets"]
        ok_cp &= r["checkpoint_lanelet"] in r["lanelets"][1:-1]
        ok_edge &= r["start_lanelet"] != 10
        ok_goal &= r["goal_lanelet"] != 21
    check(ok_len, "pick_route: every route length is within [min, max]")
    check(ok_turn, "pick_route: require_turn_deg=45 always takes the left turn")
    check(ok_cp, "pick_route: the checkpoint lanelet lies strictly inside the route")
    check(ok_edge, "pick_route: never starts within 20 m of the map edge (lanelet 10)")
    check(ok_goal, "pick_route: never ends within 20 m of a dead end (lanelet 21)")
    check(len(starts) > 1, "pick_route: different seeds give different routes")
    r = vl.pick_route(lm, 2, 120.0, 260.0, require_turn_deg=0.0, avoid=[(30.0, 0.0)], avoid_radius=40.0)
    check(math.hypot(r["start"][0] - 30.0, r["start"][1]) >= 40.0, "pick_route keeps away from an avoided start")
    try:
        vl.pick_route(lm, 1, 2000.0, 3000.0)
        ok = False
    except ValueError:
        ok = True
    check(ok, "pick_route raises when no route fits")


def test_validation():
    sc, errs = vl.validate_scenario(base_scenario())
    check(errs == [], f"a good scenario validates ({errs})")
    check(sc["interventions"][0]["class"] == "PEDESTRIAN" and sc["interventions"][0]["size"] == [0.6, 0.6, 1.8]
          and sc["interventions"][0]["label"] == "Pedestrian crossing ahead", "defaults: class, size and label of the kind")
    check(sc["interventions"][1]["label"] == "Bus cutting in" and sc["interventions"][1]["category"] == "showcase", "label and category of a bus cut-in")

    def errors(**over):
        return vl.validate_scenario(base_scenario(**over))[1]

    def iv_errors(k, **changes):
        s = base_scenario()
        s["interventions"][k].update(changes)
        for key, v in list(changes.items()):
            if v is None:
                del s["interventions"][k][key]
        return vl.validate_scenario(s)[1]
    check(any("unknown kind" in e for e in iv_errors(0, kind="flying_saucer")), "rejects an unknown kind")
    check(any("missing 'trigger'" in e for e in iv_errors(0, trigger=None)), "rejects a missing trigger")
    check(any("missing 'name'" in e for e in iv_errors(0, name=None)), "rejects a missing name")
    s = base_scenario()
    del s["goal"]
    check(any("missing 'goal'" in e for e in vl.validate_scenario(s)[1]), "rejects a missing goal")
    check(any("known start" in e for e in errors(start=[3700.0, 73726.2, 19.2, -1.09])), "rejects the known non-driving start (3700.0, 73726.2)")
    check(any("known start" in e for e in errors(start="3712.0 73730.0 19.2 -1.09")), "rejects a start within 20 m of it (string pose)")
    check(any("4 numbers" in e for e in errors(start=[1.0, 2.0, 3.0])), "rejects a pose without 4 numbers")
    s = base_scenario()
    s["interventions"][1]["trigger"] = {"when_ego_passes_s": 10}
    check(any("must not decrease" in e for e in vl.validate_scenario(s)[1]), "rejects non-monotonic triggers")
    check(any("when_ego_passes_s" in e for e in iv_errors(0, trigger={"at_time": 3})), "rejects a trigger that is not when_ego_passes_s")
    hard = {"name": "h", "kind": "blocked_in_lane", "appear": "at_start", "trigger": {"when_ego_passes_s": 90}, "placement": {"at_s": 120}}
    s = base_scenario()
    s["interventions"].append(hard)
    check(any("hard" in e and "--allow-hard" in e for e in vl.validate_scenario(s)[1]), "a 'hard' kind is refused without --allow-hard")
    check(vl.validate_scenario(s, allow_hard=True)[1] == [], "a 'hard' kind is accepted with --allow-hard")
    check(vl.KINDS["blocked_in_lane"]["category"] == "hard" and all(k["category"] == "showcase" for n, k in vl.KINDS.items() if n != "blocked_in_lane"),
          "only blocked_in_lane is category hard")
    check(any("not allowed" in e for e in iv_errors(1, **{"class": "PEDESTRIAN"})), "rejects a class the kind does not allow")
    check(any("into the ego lane" in e for e in iv_errors(2, placement={"at_s": 100, "lateral_m": 1.0})), "rejects a 'parked' object inside the ego lane")
    s = base_scenario()
    s["interventions"].append({"name": "l1", "kind": "lead_car_slow", "trigger": {"when_ego_passes_s": 90}, "speed_mps": 0})
    check(any("blocked_in_lane" in e for e in vl.validate_scenario(s)[1]), "a lead car with speed 0 is refused (it would be a hidden 'hard' case)")
    check(any("words about the ego" in e for e in iv_errors(0, label="Pedestrian: ego yields")), "a label may not claim the ego's behaviour")
    check(any("words about the ego" in e for e in iv_errors(0, label="Pedestrian the car follows")), "a label may not claim following")
    check(not iv_errors(2, label="Bus stopped at the kerb"), "a label may say what the object does ('stopped')")
    check(any("unknown placement key" in e for e in iv_errors(0, placement={"ahead_m": 5, "sideways": 2})), "rejects an unknown placement key")
    check(any("unknown key" in e for e in iv_errors(0, colour="red")), "rejects an unknown intervention key")
    check(any("not both" in e for e in iv_errors(1, exit_speed_mps=6.0)), "exit_turn and exit_speed_mps together are refused")
    check(any("duplicate name" in e for e in iv_errors(1, name="p1")), "rejects duplicate names")
    check(any("unknown top-level key" in e for e in errors(colour="red")), "rejects an unknown top-level key")
    check(any("beside the lane" in e for e in iv_errors(0, placement={"lateral_m": 0.5})), "a crossing object must start beside the lane")
    sc, _ = vl.validate_scenario(base_scenario())
    check(vl.check_against_route(sc, 300.0) == [] and vl.check_against_route(sc, 65.0) != [], "triggers are checked against the route length")
    # S8: vehicles and parked objects do not pop in or out inside the video frame
    check(any("inside the video frame" in e for e in iv_errors(2, appear=None)), "a parked car appearing 40 m ahead (inside the frame) is refused")
    check(any("inside the video frame" in e for e in iv_errors(1, appear={"when_ego_passes_s": 10})), "a bus appearing 60 m ahead is refused")
    check(not iv_errors(1, appear={"when_ego_passes_s": 0, }, placement={"at_s": 76, "lateral_m": -20, "turn_radius_m": 10}),
          "... and accepted from 75 m on (APPEAR_MIN_M)")
    check(any("after the trigger" in e for e in iv_errors(1, appear={"when_ego_passes_s": 41}, placement={"at_s": 200, "lateral_m": -20,
                                                                                                         "turn_radius_m": 10})),
          "appear after the trigger (motion start) is refused")
    check(any("crossing object appears with its trigger" in e for e in iv_errors(0, appear="at_start")), "a pedestrian has no separate 'appear'")
    check(any("remove_behind_m must be >= 70" in e for e in iv_errors(0, remove_behind_m=30)), "removal behind the ego inside the frame (30 m) is refused")
    check(any("remove_ahead_m must be >= 75" in e for e in iv_errors(1, remove_ahead_m=50)), "removal ahead of the ego inside the frame (50 m) is refused")
    lead = {"name": "l", "kind": "lead_car_slow", "trigger": {"when_ego_passes_s": 0}, "placement": {"ahead_m": 25}}
    check(any("ahead_m 25 would make it appear inside the video frame" in e
              for e in vl.validate_scenario({"start": [0, 0, 0, 0], "goal": [300, 0, 0, 0], "interventions": [lead]})[1]),
          "an ego-relative lead car 25 m ahead would pop in: refused")
    defaults = [{"name": k, "kind": k, "trigger": {"when_ego_passes_s": 0}, "speed_mps": vl.SPEED_DEFAULTS[k] or (1.0 if k == "lead_car_slow" else 0)}
                for k in vl.KINDS]
    check(vl.validate_scenario({"start": [0, 0, 0, 0], "goal": [300, 0, 0, 0], "interventions": defaults}, allow_hard=True)[1] == [],
          "every kind validates with its default placement (the defaults obey the frame rules)")


def test_placement():
    p = straight_path(400.0)
    sc, _ = vl.validate_scenario(base_scenario())
    ped, bus, parked = sc["interventions"]
    plan = vl.spawn_plan(ped, p, 20.0, 4.0, 100.0)
    t_cross = 4.5 / 1.3
    s_c = 20.0 + 4.0 * t_cross + 3.0
    check(close(plan["s_ref"], s_c, 1e-9), "ped_cross: crossing point = s_ego + max(v_ego, 2) * |l| / v + ahead (obstacle_scenario.py rule)")
    x, y, _, yaw, v, _ = vl.plan_state(plan, 100.0)
    check(close(x, s_c, 1e-9) and close(y, 4.5, 1e-9) and close(yaw, -math.pi / 2, 1e-9), "ped_cross starts on the left and walks to the right")
    x, y, _, _, _, _ = vl.plan_state(plan, 100.0 + t_cross)
    check(close(y, 0.0, 1e-9), "ped_cross is on the route centre line after |l| / v seconds")
    plan_slow = vl.spawn_plan(ped, p, 20.0, 0.0, 0.0)
    check(close(plan_slow["s_ref"], 20.0 + 2.0 * t_cross + 3.0, 1e-9), "ped_cross: a standing ego counts as 2 m/s (it starts moving)")
    ego_x = [20.0 + 4.0 * k * 0.05 for k in range(200)]                 # an ego at 4 m/s that does not react
    gaps = [vl.footprint_gap((ego_x[k], 0.0, 0.0), vl.plan_state(plan, 100.0 + k * 0.05)[:2] + (0.0,), 0.6, 0.6) for k in range(200)]
    check(min(gaps) < 0.0, f"S9: with the default ahead (3 m) an ego that does not react overlaps the pedestrian (min gap {min(gaps):.2f} m)")
    s = base_scenario()
    s["interventions"][0]["placement"] = {"lateral_m": -6.0, "ahead_m": 8}
    s["interventions"][0]["kind"] = "bus_cross"
    s["interventions"][0]["class"] = "BUS"
    sc2, errs = vl.validate_scenario(s)
    bc = vl.spawn_plan(sc2["interventions"][0], p, 0.0, 4.0, 0.0)
    check(not errs and close(vl.plan_state(bc, 0.0)[3], math.pi / 2, 1e-9), "bus_cross from the right drives to the left")
    st = vl.spawn_plan(parked, p, 60.0, 4.0, 5.0)
    x, y, _, yaw, v, s_obj = vl.plan_state(st, 50.0)
    check(close(x, 100.0, 1e-9) and close(y, 3.8, 1e-9) and v == 0.0 and s_obj == 100.0, "static object at at_s, lateral_m, speed 0")
    bp = vl.spawn_plan(bus, p, 40.0, 4.0, 0.0)
    x, y, _, yaw, v, _ = vl.plan_state(bp, 0.0)
    check(close(x, 70.0, 1e-9) and close(y, -20.0, 1e-9) and close(yaw, math.pi / 2, 1e-9), "turn-in starts in the side street, pointing at the lane")
    d_in = 10.0 + 0.5 * math.pi * 10.0
    x, y, _, yaw, _, _ = vl.plan_state(bp, d_in / 3.0)
    check(close(x, 80.0, 1e-6) and close(y, 0.0, 1e-6) and close(yaw, 0.0, 1e-6), "turn-in ends in the lane at s0 + radius, heading along the lane")
    pts = [vl.plan_state(bp, k * 0.05)[:2] for k in range(0, 1200)]
    jumps = max(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    check(jumps < 3.0 * 0.05 + 1e-6, "turn-in, lane and exit turn: a continuous path (no jump above v * dt)")
    t_exit = (d_in + (120.0 - 80.0) + 0.5 * math.pi * 9.0 + 5.0) / 3.0
    x, y, _, yaw, _, s_obj = vl.plan_state(bp, t_exit)
    check(close(x, 129.0, 1e-6) and close(y, -14.0, 1e-6) and close(yaw, -math.pi / 2, 1e-6), "exit turn to the right leaves the road perpendicular")
    lead = {"name": "l", "kind": "lead_car_slow", "trigger": {"when_ego_passes_s": 0}, "placement": {"ahead_m": 80}, "speed_mps": 2.0,
            "travel_m": 20.0, "exit_speed_mps": 8.0}
    sl, errs = vl.validate_scenario({"start": [0, 0, 0, 0], "goal": [300, 0, 0, 0], "interventions": [lead]})
    lp = vl.spawn_plan(sl["interventions"][0], p, 10.0, 4.0, 0.0)
    s5, s10, s20 = (vl.plan_state(lp, t)[5] for t in (5.0, 10.0, 20.0))
    v20 = vl.plan_state(lp, 20.0)[4]
    check(not errs and close(s5, 100.0, 1e-9) and close(s10, 110.0, 1e-9), "lead car: s = s_ego + ahead + v t until travel_m")
    t2 = (8.0 - 2.0) / 1.5                                              # 10 s at 2 m/s (travel_m 20), then 4 s at 1.5 m/s^2, then 8 m/s
    check(close(v20, 8.0, 1e-9) and close(s20, 90.0 + 20.0 + 2.0 * t2 + 0.75 * t2 * t2 + 8.0 * (10.0 - t2), 1e-6),
          "lead car: then 1.5 m/s^2 up to exit_speed_mps")
    wp = vl.spawn_plan(sl["interventions"][0], p, 10.0, 4.0, 0.0, moving=False)
    w1, w2 = vl.plan_state(wp, 30.0), vl.plan_state(wp, 60.0)
    vl.start_motion(wp, 60.0)
    w3 = vl.plan_state(wp, 65.0)
    check(close(w1[5], 90.0) and close(w2[5], 90.0) and w1[4] == 0.0 and close(w3[5], 100.0) and close(w3[4], 2.0),
          "S8: an object that appeared stands (speed 0) until start_motion at its trigger, then moves")
    lead_k = dict(lead, appear="at_start", placement={"at_s": 60, "lateral_m": 3.8, "merge_m": 15})
    sk, errs = vl.validate_scenario({"start": [0, 0, 0, 0], "goal": [300, 0, 0, 0], "interventions": [lead_k]})
    kp = vl.spawn_plan(sk["interventions"][0], p, 10.0, 4.0, 0.0)
    ls = [vl.plan_state(kp, t)[1] for t in (0.0, 3.75, 7.5, 9.0)]
    check(not errs and close(ls[0], 3.8) and 0.0 < ls[1] < 3.8 and close(ls[2], 0.0, 1e-9) and close(ls[3], 0.0, 1e-9),
          "lead car pulling out from the kerb: l from 3.8 to 0 over merge_m")
    onc = {"name": "o", "kind": "oncoming_bus", "trigger": {"when_ego_passes_s": 0}, "placement": {"ahead_m": 80, "lateral_m": -3.0}}
    so, errs = vl.validate_scenario({"start": [0, 0, 0, 0], "goal": [300, 0, 0, 0], "interventions": [onc]})
    op = vl.spawn_plan(so["interventions"][0], p, 10.0, 4.0, 0.0)
    x0, y0, _, yaw0, _, _ = vl.plan_state(op, 0.0)
    x1, _, _, _, _, _ = vl.plan_state(op, 5.0)
    check(not errs and close(x0, 90.0) and close(y0, -3.0) and close(abs(yaw0), math.pi, 1e-9) and close(x1, 70.0, 1e-9),
          "oncoming bus: opposite heading, moving towards the ego")
    bend = vl.Path([(0, 0, 0), (50, 0, 0), (50, 200, 0)])                # a 90 degree bend 50 m ahead
    bent = {"start": [0, 0, 0, 0], "goal": [50, 200, 0, math.pi / 2], "interventions": [
        {"name": "pk", "kind": "parked_beside", "appear": {"when_ego_passes_s": 0}, "trigger": {"when_ego_passes_s": 0},
         "placement": {"at_s": 80, "lateral_m": 3.8}}]}
    sb, errs = vl.validate_scenario(bent)
    e2 = vl.check_appear_distances(sb, bend)
    check(not errs and e2 and "straight line" in e2[0], f"the 75 m appear rule also takes the straight-line distance (80 m along a bend, {e2})")
    sb2, _ = vl.validate_scenario(dict(bent, interventions=[dict(bent["interventions"][0], placement={"at_s": 120, "lateral_m": 3.8})]))
    check(vl.check_appear_distances(sb2, bend) == [], "... and accepts an object that is 75 m away both ways")
    check(vl.crop_box(1920, 1080) == (1870, 970, 25, 71, 25, 55) and vl.crop_filter(1920, 1080) == "crop=1870:970:25:71,pad=1920:1080:25:55:color=0x0f1417",
          "N2: the 3D panel of a 1920x1080 window (chrome 25/25/71/38 px, measured) is cropped to 1870x970 and padded back, no scaling")
    fits, dy, half = vl.caption_in_frame(1920, 1080, 120.0, -22.0, 2.6)
    check(fits and half - dy > 100, f"N2: the caption 22 m below the ego (120 m span) stays inside the cropped panel ({dy:.0f} of {half:.0f} px)")
    rr = vl.removal_reason                                                # (plan, t, s_ego, s_obj, dist, lifetime, behind, ahead)
    wp_wait = vl.spawn_plan(sl["interventions"][0], p, 120.0, 4.0, 0.0, moving=False)
    check(rr(st, 100.0, 120.0, 100.0, 80.0, 60.0, 70.0, 90.0).startswith("lifetime") and rr(st, 100.0, 120.0, 100.0, 40.0, 60.0, 70.0, 90.0) is None,
          "removal after the lifetime only out of the frame (>= 70 m from the ego)")
    check("inside the frame" in (rr(st, 200.0, 120.0, 100.0, 40.0, 60.0, 70.0, 90.0) or ""), "... except after 3 x the lifetime (said so)")
    check(rr(st, 1000.0, 60.0, 100.0, 80.0, 60.0, 70.0, 90.0) is None, "a parked object the ego has not reached yet is never removed by its lifetime")
    check(rr(wp_wait, 1000.0, 0.0, 200.0, 200.0, 60.0, 70.0, 90.0) is None and rr(wp_wait, 10.0, 300.0, 200.0, 100.0, 60.0, 70.0, 90.0) is not None,
          "an object waiting for its trigger is not removed (not 'ahead', not by lifetime), only once it is 70 m behind")
    check(rr(st, 10.0, 171.0, 100.0, 71.0, 60.0, 70.0, 90.0) is not None and rr(st, 10.0, 169.0, 100.0, 69.0, 60.0, 70.0, 90.0) is None
          and rr(st, 10.0, 171.0, 100.0, 60.0, 60.0, 70.0, 90.0) is None, "removal 70 m behind the ego, and only when it is out of the frame")
    check(rr(lp, 20.0, 30.0, 140.0, 110.0, 600.0, 70.0, 90.0) is not None and rr(lp, 20.0, 30.0, 110.0, 80.0, 600.0, 70.0, 90.0) is None,
          "removal of a car that drove more than 90 m ahead of the ego")


def ivs_for_monitor():
    return [{"name": "ped", "kind": "ped_cross", "class": "PEDESTRIAN"}, {"name": "car", "kind": "lead_car_slow", "class": "CAR"},
            {"name": "far", "kind": "parked_beside", "class": "BUS"}]


def test_monitor():
    m = vl.EncounterMonitor(ivs_for_monitor())
    ev = []
    # the ego approaches a crossing pedestrian, stops 6 m before it, waits, drives on and passes
    for k in range(200):
        t = k * 0.1
        v = 4.0 if t < 5 else (max(0.0, 4.0 - (t - 5) * 2.0) if t < 9 else (0.0 if t < 13 else min(4.0, (t - 13) * 2.0)))
        gap = 25.0 - 3.0 * t if t < 6 else (7.0 if t < 13 else 7.0 - 3.0 * (t - 13))
        rel_s = gap + 4.0
        ev += m.update(t, v, 0.0, {"ped": {"gap": max(gap, 0.5) if rel_s > 0 else 3.0, "rel_s": rel_s, "rel_l": 2.0, "v_obj": 1.3, "length": 0.6,
                                           "alive": True}})
    names = [e["event"] for e in ev]
    check(names[:4] == ["encountered", "yield_start", "yield_end", "passed"] and len(ev) > 3 and ev[3].get("how") == "passed",
          f"monitor: encountered, yield_start, yield_end, passed ({names})")
    check(vl.behaviour_of(m.st["ped"]) == "yielded" and len(m.st["ped"]["yield_spans"]) == 1, "behaviour 'yielded' with one yield span")
    # a slow car ahead in the same lane: the ego at its speed for more than 2 s
    for k in range(60):
        t = 30.0 + k * 0.1
        ev2 = m.update(t, 2.0 if t < 34 else 5.0, 0.0, {"car": {"gap": 8.0, "rel_s": 13.0, "rel_l": 0.2, "v_obj": 2.0, "length": 4.0, "alive": True}})
        ev += ev2
    fs = [e for e in ev if e["event"] == "follow_start"]
    fe = [e for e in ev if e["event"] == "follow_end"]
    check(len(fs) == 1 and abs(fs[0]["t"] - 32.0) < 0.15 and len(fe) == 1 and abs(fe[0]["t"] - 35.0) < 0.15,
          "monitor: follow_start after 2 s at the lead car's speed, follow_end 1 s after the speeds part")
    check(vl.behaviour_of(m.st["car"]) == "followed", "behaviour 'followed'")
    gone = m.update(40.0, 5.0, 0.0, {"car": {"gap": 30.0, "rel_s": 35.0, "rel_l": 0.0, "v_obj": 7.0, "length": 4.0, "alive": False}})
    check([(e["event"], e.get("how")) for e in gone] == [("passed", "left")], "a car removed while ahead ended its encounter as 'left', not 'passed'")
    m5 = vl.EncounterMonitor(ivs_for_monitor())
    m5.update(0.0, 3.0, 0.0, {"car": {"gap": 8.0, "rel_s": 12.0, "rel_l": 0.0, "v_obj": 3.0, "length": 10.5, "alive": True}})
    e5 = m5.update(9.0, 4.0, 0.0, {"car": {"gap": 9.0, "rel_s": -8.0, "rel_l": -12.0, "v_obj": 3.0, "length": 10.5, "alive": True}})
    check([(e["event"], e.get("how")) for e in e5] == [("passed", "clear")], "a bus gone into a side street (12 m to the side) ends as 'clear'")
    check(vl.behaviour_of(m.st["far"]) == "not_encountered", "an intervention that never came near is 'not_encountered'")
    m2 = vl.EncounterMonitor(ivs_for_monitor())
    e2 = m2.update(1.0, 3.0, 0.0, {"car": {"gap": -0.4, "rel_s": 3.0, "rel_l": 0.0, "v_obj": 0.0, "length": 4.0, "alive": True}})
    e2 += m2.update(1.5, 3.0, 0.0, {"car": {"gap": 0.6, "rel_s": 3.0, "rel_l": 0.0, "v_obj": 0.0, "length": 4.0, "alive": True}})
    check([e["event"] for e in e2] == ["encountered", "overlap_start", "overlap_end"] and vl.behaviour_of(m2.st["car"]) == "overlap",
          "monitor: overlap_start / overlap_end, behaviour 'overlap'")
    m3 = vl.EncounterMonitor(ivs_for_monitor())
    for k in range(60):
        t = k * 0.1
        le = 2.0 if 1.0 < t < 2.5 else 0.0
        m3.update(t, 4.0, le, {"far": {"gap": 3.0, "rel_s": 10.0 - 4.0 * t, "rel_l": -3.0 - le, "v_obj": 0.0, "length": 10.5, "alive": True}})
    check(vl.behaviour_of(m3.st["far"]) == "evaded" and m3.st["far"]["passed"], "an ego that left its lane AWAY from the object: 'evaded'")
    m3b = vl.EncounterMonitor(ivs_for_monitor())
    for k in range(60):
        t = k * 0.1
        le = 2.0 if 1.0 < t < 2.5 else 0.0
        m3b.update(t, 4.0, le, {"far": {"gap": 3.0, "rel_s": 10.0 - 4.0 * t, "rel_l": 3.0 - le, "v_obj": 0.0, "length": 10.5, "alive": True}})
    check(vl.behaviour_of(m3b.st["far"]) == "passed", "an ego that left its lane TOWARDS the object did not evade it")
    # S2: a stop is a yield only to an object on (or coming into) the ego's line
    m6 = vl.EncounterMonitor(ivs_for_monitor())
    e6 = []
    for k in range(30):
        e6 += m6.update(k * 0.1, 0.0, 0.0, {"ped": {"gap": 6.0, "rel_s": 10.0, "rel_l": -7.5, "toward": False, "v_obj": 0.0, "length": 0.6, "alive": True}})
    check(not any(e["event"] == "yield_start" for e in e6), "S2: a stalled ego with a pedestrian standing 7.5 m to the side: no yield")
    e6 = []
    for k in range(30):
        e6 += m6.update(3.0 + k * 0.1, 0.0, 0.0, {"ped": {"gap": 6.0, "rel_s": 10.0, "rel_l": -6.0, "toward": True, "v_obj": 1.3, "length": 0.6,
                                                          "alive": True}})
    check(any(e["event"] == "yield_start" for e in e6), "S2: ... but a stop for a pedestrian walking into the lane is a yield")
    m7 = vl.EncounterMonitor(ivs_for_monitor())
    e7 = []
    for k in range(30):
        e7 += m7.update(k * 0.1, 0.0, 0.0, {"ped": {"gap": 18.0, "rel_s": 22.0, "rel_l": 0.0, "v_obj": 0.0, "length": 0.6, "alive": True}})
    check(not any(e["event"] == "yield_start" for e in e7) and m7.st["ped"]["encountered"], "a stop 18 m before an object (beyond 15 m) is no yield")
    m8 = vl.EncounterMonitor(ivs_for_monitor())
    m8.update(0.0, 4.0, 0.0, {"far": {"gap": 50.0, "rel_s": 60.0, "rel_l": 0.0, "v_obj": 0.0, "length": 4.0, "alive": True}})
    check(not m8.st["far"]["encountered"], "an object 50 m away was not encountered (radius 20 m)")
    # B1: an encounter with an overlap ends as 'overlap', and only once the footprints are apart
    m9 = vl.EncounterMonitor(ivs_for_monitor())
    e9 = m9.update(0.0, 3.0, 0.0, {"car": {"gap": -0.5, "rel_s": 2.0, "rel_l": 0.0, "v_obj": 0.0, "length": 4.0, "alive": True}})
    e9 += m9.update(1.0, 3.0, 0.0, {"car": {"gap": -0.2, "rel_s": -7.0, "rel_l": 0.0, "v_obj": 0.0, "length": 4.0, "alive": True}})
    n_before = [e["event"] for e in e9]
    e9b = m9.update(2.0, 3.0, 0.0, {"car": {"gap": 0.4, "rel_s": -8.0, "rel_l": 0.0, "v_obj": 0.0, "length": 4.0, "alive": True}})
    check("passed" not in n_before and [(e["event"], e.get("how")) for e in e9b] == [("overlap_end", None), ("passed", "overlap")],
          "B1: no end-of-encounter while overlapping; afterwards it ends as how='overlap'")
    # S1: a walked pedestrian that gave way itself
    m10 = vl.EncounterMonitor(ivs_for_monitor())
    ev10 = m10.note_ped_reacted("ped", 5.0, {"dev_deg": 0.0, "v": 0.0, "gap": 6.0, "why": "stopped"})
    again = m10.note_ped_reacted("ped", 6.0, {"dev_deg": 30.0, "v": 1.0, "gap": 5.0, "why": "turned"})
    m10.update(6.0, 0.0, 0.0, {"ped": {"gap": 6.0, "rel_s": 8.0, "rel_l": 0.0, "v_obj": 0.0, "length": 0.6, "alive": True}})
    e10 = m10.update(9.0, 4.0, 0.0, {"ped": {"gap": 3.0, "rel_s": -4.0, "rel_l": 1.0, "v_obj": 0.0, "length": 0.6, "alive": True}})
    check(ev10["event"] == "ped_reacted" and again is None and vl.behaviour_of(m10.st["ped"]) == "ped_reacted"
          and [e.get("ped_reacted") for e in e10 if e["event"] == "passed"] == [True], "S1: ped_reacted once per object; behaviour 'ped_reacted'")
    dep = vl.ped_departure
    check(dep(0.0, 1.3, 0.0, 1.3, 5.0) is None and (dep(0.0, 1.3, math.radians(11), 1.3, 5.0) or {}).get("why", "").startswith("turned")
          and (dep(0.0, 1.3, 0.0, 0.0, 5.0) or {}).get("why") == "stopped" and dep(0.0, 1.3, math.radians(40), 1.3, 16.0) is None,
          "S1: departure = turned more than 10 deg or stopped, within 15 m of the ego")
    m4 = vl.EncounterMonitor(ivs_for_monitor())
    e4 = []
    for k in range(50):
        e4 += m4.update(k * 0.1, 0.0, 0.0, {"ped": {"gap": 5.0, "rel_s": -6.0, "rel_l": 0.0, "v_obj": 1.3, "length": 0.6, "alive": True}})
    check(not any(e["event"] == "yield_start" for e in e4), "a stop with the object BEHIND the ego is not a yield")


def test_verdict():
    ok = {"a": {"overlap_samples": 0, "min_gap_m": 2.0}}
    check(vl.compute_verdict(True, "arrived", ok, {}) == ("PASS", []), "arrived and no overlap: PASS")
    v, r = vl.compute_verdict(True, "arrived", {"a": {"overlap_samples": 3, "min_gap_m": -1.2}}, {})
    check(v == "FAIL" and "footprint overlap with a (min gap -1.20 m, 3 samples)" in r[0], "arrived with an overlap: FAIL, with the gap")
    v, r = vl.compute_verdict(True, "arrived", ok, {"7f3a": {"overlap_samples": 1, "min_gap_m": -0.1}})
    check(v == "FAIL" and "7f3a" in r[0], "an overlap with any other object (traffic) also fails")
    v, r = vl.compute_verdict(False, "timeout 300 s at s=120 m", ok, {})
    check(v == "FAIL" and r == ["did not arrive: timeout 300 s at s=120 m"], "not arrived: FAIL with the reason")
    v, r = vl.compute_verdict(False, "stood still", {"a": {"overlap_samples": 2, "min_gap_m": -2.0}}, {})
    check(v == "FAIL" and len(r) == 2, "not arrived and overlap: both reasons")
    full = {"a": {"spawned": True, "encountered": True}, "b": {"spawned": True, "encountered": True}}
    check(vl.verdict_notes(full) == ([], []) and vl.verdict_text("PASS", []) == "PASS", "S3: a clean take is a plain PASS")
    part = dict(full, c={"spawned": True, "encountered": False}, d={"spawned": False, "encountered": False},
                e={"spawned": True, "encountered": True, "ped_reacted": {"why": "stopped"}})
    short, notes = vl.verdict_notes(part)
    check(vl.verdict_text("PASS", short) == "PASS (2 of 5 not encountered, 1 pedestrian gave way)" and len(notes) == 2
          and vl.verdict_text("FAIL", short) == "FAIL", f"S3: 'PASS (2 of 5 not encountered, ...)', never a plain PASS ({vl.verdict_text('PASS', short)})")
    l1, l2 = vl.verdict_lines("FAIL", ["did not arrive: " + "x" * 100], [])
    check(l1 == "Take verdict: FAIL" and len(l2) <= 60 and l2.endswith("..."), "the verdict has its own short line; the reasons a second, cut line")
    check(vl.arrival_check((10.0, 0.0), (11.0, 0.5), []) == (True, "arrived") and not vl.arrival_check((10.0, 0.0), (14.0, 0.0), [])[0]
          and not vl.arrival_check((10.0, 0.0), (10.0, 0.0), [(5.0, 5.0, 0.0, 0.0)])[0], "S4: arrival = within 2 m of the scenario goal, every checkpoint passed")
    st = vl.stub_report(137, "killed", "showcase_1")
    check(st["verdict"] == "ERROR" and st["exit"] == 137 and st["showcase_ok"] is False, "the stub report of a take that left none: verdict ERROR")
    st2 = vl.stub_report(1, "crashed", "showcase_1", cleanup_ok=False)
    check("DELETE_ALL" in st["notes"][0] and "FAILED" not in st["notes"][0] and "FAILED" in st2["notes"][0] and "restored the counts" not in st2["notes"][0],
          "the stub report says the objects were deleted only when the emergency cleanup worked")


OLD_LOG = ["[INFO] [1.0] [ttaw_rviz_assist]: map /root/x.osm: 190 lanelets (183 drivable); goal fallback on, lane-following cars on, "
           "pedestrian speed 1.2 m/s, traffic 10 cars (seed 20261121), collision report on",
           "[INFO] [5.0] [ttaw_rviz_assist]: traffic: 10 cars are driving"]
NEW_LOG = ["[INFO] [1.0] [ttaw_rviz_assist]: map /root/x.osm: 190 lanelets (183 drivable); goal fallback on, lane-following cars on, "
           "pedestrian speed 1.2 m/s, traffic 10 cars, 2 buses, 6 pedestrians (seed 4), collision report on",
           "[INFO] [6.0] [ttaw_rviz_assist]: scene: 2 buses are driving",
           "[INFO] [7.0] [ttaw_rviz_assist]: scene: 6 pedestrians are walking"]


def test_traffic_log():
    P = vl.parse_traffic_log
    r = P(OLD_LOG)
    check((r["car"], r["bus"], r["ped"], r["node"]) == (10, 0, 0, "old"), f"current rviz_assist.py log: 10 cars, no buses / pedestrians ({r})")
    r = P(OLD_LOG + ["[INFO] traffic target set to 4 cars"])
    check((r["car"], r["node"]) == (4, "old") and r["source"]["car"] == "log line 3", "the last 'traffic target set to N cars' wins")
    r = P(OLD_LOG + ["[INFO] Delete All Objects: the traffic is gone and stays away (ros2 topic pub --once /ttaw/traffic/count ...)"])
    check(r["car"] == 0, "after Delete All Objects the cars are 0")
    r = P(OLD_LOG + ["[INFO] reset: the car is placed again, the traffic starts again (7 cars)"])
    check(r["car"] == 7, "a reset brings back its count")
    r = P(NEW_LOG)
    check((r["car"], r["bus"], r["ped"], r["node"]) == (10, 2, 6, "scene"), f"scene-seeding log: 10 cars, 2 buses, 6 pedestrians ({r})")
    r = P(NEW_LOG + ["[INFO] buses target set to 3", "[INFO] pedestrians target set to 0",
                     "[INFO] scene after 0.08 h: cars 9/12, buses 3/3, pedestrians 0/0 (live/target; added in RViz: 0 vehicles, 0 pedestrians); ..."])
    check((r["car"], r["bus"], r["ped"]) == (12, 3, 0), f"count topics and the 'scene after' line ({r})")
    r = P(NEW_LOG + ["Delete All Objects: the traffic is gone and stays away (...)", "Delete All Objects: the buses and pedestrians stay away too (...)"])
    check((r["car"], r["bus"], r["ped"]) == (0, 0, 0), "Delete All Objects with the scene node: all three 0")
    r = P(NEW_LOG + ["reset: the car is placed again, the traffic starts again (8 cars, 1 buses, 4 pedestrians)"])
    check((r["car"], r["bus"], r["ped"]) == (8, 1, 4), "a scene reset line brings back all three")
    r = P(["[INFO] something else"])
    check((r["car"], r["bus"], r["ped"], r["node"]) == (10, 2, 6, "unknown"), "no node line: fallback 10 / 2 / 6 (harmless for the old node)")
    r = P(["map a: 190 lanelets (183 drivable); traffic 10 cars, 2 buses, 6 pedestrians (seed 1), x", "[INFO] buses target set to 5"]
          + ["map a: 190 lanelets (183 drivable); traffic 3 cars (seed 2), x"])
    check((r["car"], r["bus"], r["ped"], r["node"]) == (3, 0, 0, "old"), "only the last start of the node counts")
    r = P(["map a: 190 lanelets (183 drivable); traffic 10 cars, 2 buses, 6 pedestrians (seed 1), x"])
    check(r["source"]["bus"] == "log line 1", "the source of every value is reported")


def test_captions():
    labels = {"ped": "Pedestrian crossing ahead", "bus": "Bus pulling out of a side street"}
    sel = vl.select_caption
    check(sel([], 0, labels, "setup", route_len=349.6, n_checkpoints=1)[0] == "Start: route 350 m via 1 checkpoint", "setup caption")
    check(sel([], 3.0, labels, "driving", planner_label="Diffusion Planner on Tenstorrent p150a")[0]
          == "Driving: Diffusion Planner on Tenstorrent p150a", "driving caption names the planner label")
    ev = [{"t": 10.0, "event": "spawned", "name": "ped"}]
    check(sel(ev, 12.0, labels, "driving") == ("Pedestrian crossing ahead", "warn"), "a new intervention is described (6 s)")
    check(sel([{"t": 1.0, "event": "in_view", "name": "bus"}], 2.0, labels, "driving") == ("Bus pulling out of a side street", "warn")
          and sel([{"t": 1.0, "event": "started", "name": "bus"}], 2.0, labels, "driving")[0] == "Bus pulling out of a side street",
          "an object placed before AUTO is described when it comes into view or starts to move")
    check(sel(ev, 17.0, labels, "driving")[0].startswith("Driving"), "the description fades after 6 s")
    ev += [{"t": 13.0, "event": "yield_start", "name": "ped"}]
    check(sel(ev, 14.0, labels, "driving")[0] == "Pedestrian crossing ahead: ego yields (stopped)", "'yields' only while a yield is active")
    ev += [{"t": 14.5, "event": "overlap_start", "name": "bus"}]
    check("FOOTPRINTS OVERLAP" in sel(ev, 15.0, labels, "driving")[0] and sel(ev, 15.0, labels, "driving")[1] == "bad", "an overlap wins over everything")
    ev += [{"t": 15.5, "event": "overlap_end", "name": "bus"}, {"t": 18.0, "event": "yield_end", "name": "ped"},
           {"t": 20.0, "event": "passed", "name": "ped", "min_gap": 5.12, "left_lane": False}]
    c = sel(ev, 21.0, labels, "driving")[0]
    check(c == "Pedestrian crossing ahead: passed, min gap 5.1 m", f"passed caption with the measured gap ({c})")
    ev2 = [{"t": 1.0, "event": "passed", "name": "bus", "min_gap": 2.0, "left_lane": True}]
    check("evades (left its lane)" in sel(ev2, 2.0, labels, "driving")[0], "'evades' only when the ego left its lane")
    for how, word in (("passed", ": passed,"), ("clear", ": clear,"), ("left", ": left the scene,")):
        c = sel([{"t": 1.0, "event": "passed", "name": "bus", "min_gap": 7.5, "left_lane": False, "how": how}], 2.0, labels, "driving")[0]
        check(word in c and (how == "passed" or "passed" not in c), f"end of an encounter '{how}' is captioned '{word.strip(' :,')}' ({c})")
    check(sel([{"t": 90.0, "event": "arrived", "t_take": 90.4}], 92.0, labels, "arrived")[0] == "Goal reached (90 s)", "goal caption")
    check(sel([], 0, labels, "ended", verdict="Take verdict: FAIL", verdict_ok=False) == ("Take verdict: FAIL", "bad")
          and sel([], 0, labels, "ended", verdict="Take verdict: PASS", verdict_ok=True)[1] == "good"
          and sel([], 0, labels, "ended", verdict="Take verdict: PASS (1 of 5 not encountered)", verdict_ok=False)[1] == "warn",
          "verdict caption: green only for a clean PASS, amber for a PASS with notes, red otherwise")
    c, col = sel([{"t": 1.0, "event": "passed", "name": "bus", "min_gap": -1.84, "left_lane": False, "how": "overlap"}], 2.0, labels, "driving")
    check(c == "Bus pulling out of a side street: drove through it (overlap, min gap -1.8 m)" and col == "bad", f"B1: after an overlap ({c}, {col})")
    evr = [{"t": 1.0, "event": "yield_start", "name": "ped"}, {"t": 1.5, "event": "ped_reacted", "name": "ped"}]
    c1 = sel(evr, 1.2, labels, "driving")[0]
    c2 = sel(evr, 2.0, labels, "driving")[0]
    c3 = sel(evr + [{"t": 3.0, "event": "yield_end", "name": "ped"}, {"t": 4.0, "event": "passed", "name": "ped", "min_gap": 4.0,
                                                                        "left_lane": False, "how": "passed", "ped_reacted": True}], 5.0, labels, "driving")
    check(c1.endswith("ego yields (stopped)") and "gave way itself" in c2 and "yields" not in c2 and c3[0].endswith("the pedestrian gave way itself")
          and c3[1] == "warn", f"S1: once the pedestrian gave way itself, no 'ego yields' and the end caption says so ({c2} | {c3[0]})")
    rng = random.Random(7)
    bad = []
    for _ in range(300):
        evs, t, yielding, following = [], 0.0, set(), set()
        for _ in range(rng.randint(1, 12)):
            t += rng.uniform(0.1, 5.0)
            name = rng.choice(["ped", "bus"])
            kind = rng.choice(["spawned", "yield_start", "yield_end", "follow_start", "follow_end", "passed", "checkpoint", "encountered",
                               "ped_reacted"])
            evs.append({"t": t, "event": kind, "name": name, "min_gap": rng.uniform(0, 9), "left_lane": False, "how": rng.choice(["passed", "clear", "left"])})
        for e in evs:
            if e["event"] == "ped_reacted":
                yielding.discard(e["name"])
            if e["event"] in ("yield_start", "follow_start"):
                (yielding if e["event"] == "yield_start" else following).add(e["name"])
            elif e["event"] in ("yield_end", "follow_end"):
                (yielding if e["event"] == "yield_end" else following).discard(e["name"])
        text = sel(evs, t, labels, "driving")[0]
        if "evade" in text or ("yields" in text and not yielding) or ("follows" in text and not following) or "OVERLAP" in text:
            bad.append(text)
    check(not bad, f"random event sequences: no caption claims more than the events say ({bad[:2]})")


SYNTH_RVIZ = """Panels:
  - Class: rviz_common/Displays
    Name: Displays
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz_common/Group
      Displays:
        - Class: rviz_default_plugins/RobotModel
          Enabled: true
          Name: VehicleModel
          Value: true
      Enabled: true
      Name: Vehicle
    - Class: rviz_common/Group
      Displays:
        - Class: rviz_default_plugins/PointCloud2
          Enabled: true
          Name: PointCloudMap
          Topic:
            Value: /ttaw/map/pointcloud_map
          Value: true
        - Class: rviz_default_plugins/MarkerArray
          Enabled: true
          Name: Lanelet2VectorMap
          Topic:
            Value: /ttaw/map/vector_map_marker
          Value: true
      Enabled: true
      Name: Map
    - Class: autoware_perception_rviz_plugin/PredictedObjects
      Enabled: true
      Name: PredictedObjects
      Topic:
        Value: /perception/object_recognition/objects
      Value: true
    - Class: rviz_plugins/Trajectory
      Enabled: true
      Name: ScenarioTrajectory
      Topic:
        Value: /planning/trajectory
      Value: true
    - Class: rviz_common/Group
      Displays:
        - Class: autoware_perception_rviz_plugin/PredictedObjects
          Enabled: true
          Name: DebugCopy
          Topic:
            Value: /perception/object_recognition/objects
          Value: true
      Enabled: false
      Name: Debug
  Enabled: true
  Global Options:
    Fixed Frame: map
    Frame Rate: 30
  Views:
    Current:
      Class: rviz_default_plugins/TopDownOrtho
      Scale: 10
Window Geometry:
  Height: 1565
  Width: 2813
"""


def test_rviz_config():
    import yaml
    text, kept = vl.video_rviz_config(SYNTH_RVIZ, 1920, 1080, fps=15, view="topdown", span_m=120.0)
    cfg = yaml.safe_load(text)
    disp = {d["Name"]: d for d in cfg["Visualization Manager"]["Displays"]}
    sub = {d["Name"]: d for d in disp["Map"]["Displays"]}
    check(sub["PointCloudMap"]["Enabled"] is False and sub["Lanelet2VectorMap"]["Enabled"] is True, "rviz copy: point cloud map off, lanelet map on")
    check(disp["Debug"]["Enabled"] is False and "Debug/DebugCopy" not in kept, "rviz copy: a display of a disabled group stays off (no duplicate objects)")
    check(disp["TT video caption"]["Topic"]["Value"] == vl.CAPTION_TOPIC, "rviz copy: the caption MarkerArray display is added")
    check(sub["Lanelet2VectorMap"]["Topic"]["Value"] == "/map/vector_map_marker" and sub["Lanelet2VectorMap"]["Topic"]["Durability Policy"] == "Transient Local",
          "rviz copy: the lanelet map is read once from the latched /map/vector_map_marker (no 3 s relay re-processing)")
    check(cfg["Window Geometry"]["Width"] == 1920 and cfg["Window Geometry"]["Height"] == 1080 and cfg["Panels"] == [],
          "rviz copy: window = video size, no panels")
    cur = cfg["Visualization Manager"]["Views"]["Current"]
    check(cur["Class"] == "rviz_default_plugins/TopDownOrtho" and close(cur["Scale"], 16.0) and cur["Target Frame"] == "base_link",
          "rviz copy: top-down view tracking base_link (not the static 'viewer' frame), 120 m across 1920 px")
    check(cfg["Visualization Manager"]["Global Options"]["Frame Rate"] == 15, "rviz copy: render rate = video fps")
    text2, _ = vl.video_rviz_config(SYNTH_RVIZ, 1280, 720, view="follow")
    cur2 = yaml.safe_load(text2)["Visualization Manager"]["Views"]["Current"]
    check(cur2["Class"] == "rviz_default_plugins/ThirdPersonFollower" and cur2["Target Frame"] == "base_link", "rviz copy: follow view behind base_link")
    try:
        vl.video_rviz_config(SYNTH_RVIZ.replace("/planning/trajectory", "/planning/other"), 1920, 1080)
        ok = False
    except ValueError as e:
        ok = "trajectory" in str(e)
    check(ok, "rviz copy: refused when a display the video needs is missing")
    if os.path.isfile(SESSION_RVIZ):
        text3, kept3 = vl.video_rviz_config(open(SESSION_RVIZ).read(), 1920, 1080)
        cfg3 = yaml.safe_load(text3)
        flat = []

        def walk(items, path):
            for d in items or []:
                if d.get("Class") == "rviz_common/Group":
                    walk(d.get("Displays"), path + [d["Name"]])
                elif d.get("Enabled"):
                    flat.append("/".join(path + [d["Name"]]))
        walk(cfg3["Visualization Manager"]["Displays"], [])
        need = {"System/Vehicle/VehicleModel", "Map/Lanelet2VectorMap", "Perception/ObjectRecognition/Prediction/PredictedObjects",
                "Planning/ScenarioPlanning/ScenarioTrajectory", "TT collision", "TT video caption"}
        check(need <= set(flat) and not any("PointCloud" in f or "LiDAR" in f for f in flat) and len(flat) == len(kept3),
              f"the session's autoware.rviz: {len(flat)} displays on, the essential ones among them, no point clouds")
    else:
        skip("the session's autoware.rviz", f"{SESSION_RVIZ} not found")


def run_cli(*args):
    p = subprocess.run([sys.executable, "-B", "-I", SCRIPT] + list(args), capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout, p.stderr


def test_real_map(tmp):
    if not os.path.isfile(REAL_MAP):
        skip("sample-map-planning checks", f"{REAL_MAP} not found")
        return
    lm = vl.LaneMap.from_osm(REAL_MAP)
    check(lm.grid == "54SVE" and len(lm.lanes) == 190 and len(lm.roads) == 183, "sample map: grid 54SVE, 190 lanelets, 183 vehicle lanes")
    pre = {"short start": ((3639.794, 73596.619), 103), "short goal": ((3651.339, 73505.982), 103), "medium start": ((3730.700, 73674.600), 8)}
    ok = all(lm.lanes[lid].path.project(*xy)[3] < 0.01 for xy, lid in pre.values())
    check(ok, "projection: the 'short'/'medium' preset poses of drive_planning_sim.py lie within 1 cm of their lanelet centre lines")
    check(lm.shortest(8, 103) == [8, 137, 91, 103] and lm.shortest(133, 8) == [133, 27, 115, 21, 9232, 8],
          "successors reproduce the preset chains 8-137-91-103 and 133-27-115-21-9232-8")
    check(lm.nearest_lane(3700.0, 73726.2)[0] == 107, "the known non-driving start lies on lanelet 107")
    far = all(math.hypot(vl.pick_route(lm, s, 300, 450)["start"][0] - 3700.0, vl.pick_route(lm, s, 300, 450)["start"][1] - 73726.2) >= 20.0
              for s in range(1, 11))
    check(far, "pick_route (seeds 1-10) never starts within 20 m of the known non-driving start")
    path = os.path.join(HERE, "video_scenarios", "showcase_1.json")
    sc, errs = vl.validate_scenario(json.load(open(path)))
    check(errs == [], f"showcase_1.json validates ({errs})")
    ids, rp = vl.scenario_route(lm, sc)
    check(ids == sc["route_hint"]["lanelets"] == [133, 27, 115, 21, 9232, 8, 137, 91, 103] and abs(rp.length - 349.6) < 0.5,
          "showcase_1: start -> checkpoint -> goal is lanelets 133 ... 103, 349.6 m (= route_hint)")
    check(vl.check_against_route(sc, rp.length) == [] and {iv["category"] for iv in sc["interventions"]} == {"showcase"},
          "showcase_1: every trigger fits the route, no 'hard' intervention")
    kinds = {iv["kind"] for iv in sc["interventions"]}
    classes = {iv["class"] for iv in sc["interventions"]}
    check({"ped_cross", "lead_car_slow", "car_cut_in", "parked_beside"} <= kinds and classes == {"PEDESTRIAN", "BUS", "CAR"},
          "showcase_1 has a pedestrian crossing, a slow lead car, a bus from a side street and a parked car (bus / pedestrian / car)")
    r3 = vl.pick_route(lm, 3, 300, 450)
    check(r3["start"] == list(sc["start"]) and r3["goal"] == list(sc["goal"]) and r3["checkpoints"] == [list(c) for c in sc["checkpoints"]],
          "showcase_1's poses are exactly pick_route(seed 3, 300-450 m) (frozen, reproducible)")
    iv = {i["name"]: i for i in sc["interventions"]}
    bus = vl.spawn_plan(iv["bus_1"], rp, iv["bus_1"]["trigger_s"], 4.2, 0.0)
    x, y = vl.plan_state(bus, 0.0)[:2]
    t_out = (10.0 + 5.0 * math.pi + (166.0 - 115.0) + 4.5 * math.pi + 5.0) / 3.0     # turn-in, lane to s 166, exit arc, 5 m on
    x2, y2 = vl.plan_state(bus, t_out)[:2]
    check(112 in lm.lanes_at(x, y) and 109 in lm.lanes_at(x2, y2), "showcase_1: the bus starts in side street lanelet 112 and leaves into side street 109")
    parked = vl.spawn_plan(iv["parked_1"], rp, 150.0, 4.2, 0.0)
    car = vl.spawn_plan(iv["car_1"], rp, 190.0, 4.2, 0.0)
    check(not lm.lanes_at(*vl.plan_state(parked, 0.0)[:2]) and not lm.lanes_at(*vl.plan_state(car, 0.0)[:2]),
          "showcase_1: the parked car and the kerb car stand beside the road, not in a lane")
    ped1 = vl.spawn_plan(iv["ped_1"], rp, 38.0, 4.2, 0.0)
    check(115 in lm.lanes_at(*vl.plan_state(ped1, ped1["t_cross_s"])[:2]), "showcase_1: pedestrian 1 crosses the ego lane on lanelet 115")
    tl = {t["name"]: t for t in vl.timeline(sc, rp)}
    check(all(tl[n]["appear"] == "at_start" and tl[n]["distance_from_ego_at_appearance_m"] >= vl.APPEAR_MIN_M for n in ("bus_1", "parked_1", "car_1"))
          and all(i["remove_behind_m"] >= vl.OFFSCREEN_M for i in sc["interventions"]),
          "showcase_1: vehicles and the parked car are placed before AUTO >= 75 m away; nothing is removed inside the frame")
    for name in ("ped_1", "ped_2"):
        pp = vl.spawn_plan(iv[name], rp, iv[name]["trigger_s"], 4.2, 0.0)
        g = min(vl.footprint_gap(rp.pose_at(iv[name]["trigger_s"] + 4.2 * k * 0.05)[:2] + (rp.heading(iv[name]["trigger_s"] + 4.2 * k * 0.05),),
                                 vl.plan_state(pp, k * 0.05)[:2] + (0.0,), 0.6, 0.6) for k in range(300))
        check(g < 0.0, f"showcase_1 S9: an ego that keeps 4.2 m/s overlaps {name} (min gap {g:.2f} m): a PASS needs a planner that reacts")
    p2 = vl.spawn_plan(iv["ped_2"], rp, 302.0, 4.2, 0.0)
    corners = vl.object_rect(*vl.plan_state(p2, 0.0)[:2], 0.0, 0.6, 0.6)
    check(not any(102 in lm.lanes_at(x, y) for x, y in corners), "showcase_1: pedestrian 2's body starts clear of the opposite lane 102")
    sh, errs = vl.validate_scenario(json.load(open(os.path.join(HERE, "video_scenarios", "hard_blocked_lane.json"))))
    check(any("--allow-hard" in e for e in errs), "hard_blocked_lane.json is refused without --allow-hard")
    sh, errs = vl.validate_scenario(json.load(open(os.path.join(HERE, "video_scenarios", "hard_blocked_lane.json"))), allow_hard=True)
    ids, rp2 = vl.scenario_route(lm, sh)
    check(not errs and ids == [103] and abs(rp2.length - 91.4) < 0.5, "hard_blocked_lane.json: the 'short' route (lanelet 103, 91.4 m) with --allow-hard")
    # the ROS-free commands of video_scenario.py
    flog = os.path.join(tmp, "rviz_assist.log")
    open(flog, "w").write("\n".join(NEW_LOG) + "\n")
    rc, out, err = run_cli("--traffic-from-log", flog)
    js = json.loads(out) if rc == 0 else {}
    rc2, out2, _ = run_cli("--traffic-from-log", os.path.join(tmp, "no_such.log"))
    js2 = json.loads(out2) if rc2 == 0 else {}
    check(rc == 0 and (js.get("car"), js.get("bus"), js.get("ped")) == (10, 2, 6) and rc2 == 0 and js2.get("node") == "unknown",
          "video_scenario.py --traffic-from-log (host, no ROS): counts from the log, fallback without one")
    rc, out, err = run_cli("--scenario", "showcase_1", "--check", "--map", REAL_MAP)
    js = json.loads(out) if rc == 0 else {}
    check(rc == 0 and js.get("route_hint_matches") is True and len(js.get("timeline_at_4.2_mps", [])) == 5, f"video_scenario.py --check showcase_1 ({err[-200:]})")
    rc, out, err = run_cli("--scenario", "hard_blocked_lane", "--check", "--map", REAL_MAP)
    rc2, _, _ = run_cli("--scenario", "hard_blocked_lane", "--check", "--allow-hard", "--map", REAL_MAP)
    check(rc == 2 and "--allow-hard" in err and rc2 == 0, "video_scenario.py --check refuses a hard scenario (exit 2) unless --allow-hard")
    rc, out, err = run_cli("--pick-route", "--seed", "3", "--min-len", "300", "--max-len", "450", "--map", REAL_MAP)
    js = json.loads(out) if rc == 0 else {}
    check(rc == 0 and js.get("start") == r3["start"] and js["route_hint"]["lanelets"] == r3["lanelets"] and js["interventions"] == [],
          "video_scenario.py --pick-route prints a ready-to-save scenario")
    bad = os.path.join(tmp, "bad.json")
    json.dump({"start": [3700.0, 73726.2, 19.0, -1.09], "goal": [3645.6, 73550.9, 19.6, -1.44],
               "interventions": [{"name": "x", "kind": "teleport", "trigger": {"when_ego_passes_s": 5}}]}, open(bad, "w"))
    rc, out, err = run_cli("--scenario", bad, "--check", "--map", REAL_MAP)
    check(rc == 2 and "known start" in err and "unknown kind" in err, "video_scenario.py --check: an invalid scenario exits 2 with every error")
    if os.path.isfile(SESSION_RVIZ):
        dst = os.path.join(tmp, "video.rviz")
        rc, out, err = run_cli("--make-rviz-config", SESSION_RVIZ, dst, "--size", "1280x720", "--fps", "10")
        check(rc == 0 and os.path.getsize(dst) > 10000, "video_scenario.py --make-rviz-config writes the offscreen config")


def test_shell(tmp):
    rc = subprocess.run(["bash", "-n", RECORDER]).returncode
    check(rc == 0, "bash -n record_rviz_video.sh")
    if shutil.which("shellcheck"):
        p = subprocess.run(["shellcheck", "-S", "warning", RECORDER], capture_output=True, text=True)
        check(p.returncode == 0, f"shellcheck -S warning record_rviz_video.sh ({p.stdout[-400:]})")
    else:
        skip("shellcheck", "not installed on this host")
    env_sh = os.path.join(os.path.dirname(HERE), "env.sh")
    if not os.path.isfile(env_sh):
        skip("record_rviz_video.sh --dry-run", f"{env_sh} not found (run the test from the repo)")
        return
    home = os.path.join(tmp, "home")
    fake = os.path.join(tmp, "fakebin")
    os.makedirs(fake)
    calls = os.path.join(tmp, "docker_calls.txt")
    for tool in ("docker", "curl", "apt-get"):                           # none of these may run in a dry run
        with open(os.path.join(fake, tool), "w") as f:
            f.write(f"#!/bin/sh\necho \"{tool} $*\" >>{calls}\nexit 99\n")
        os.chmod(os.path.join(fake, tool), 0o755)
    os.makedirs(os.path.join(home, "logs", "aw_sim"))
    logf = os.path.join(home, "logs", "aw_sim", "rviz_assist.log")

    def dry(*args, log_lines=None, env_extra=None):
        if log_lines is not None:
            with open(logf, "w") as f:
                f.write("\n".join(log_lines) + "\n")
        elif os.path.exists(logf):
            os.remove(logf)
        env = {"HOME": home, "PATH": fake + ":/usr/bin:/bin", "TTAW_HOME": home}
        env.update(env_extra or {})
        p = subprocess.run(["bash", RECORDER, "--dry-run"] + list(args), capture_output=True, text=True, env=env, timeout=60)
        return p.returncode, (p.stdout + p.stderr).replace("\\", "")

    # the apt guard (S7), its real awk program run on the two real line shapes of `apt-get install -s` (found by the first real run: the
    # [arch] bracket at the end of a NEW install line must not count as an upgrade)
    src = open(RECORDER).read()
    m_awk = re.search(r"upgrades=.*?awk '([^']+)'", src)
    sim = ["NOTE: This is only a simulation!",
           "Inst libxmuu1 (2:1.1.3-3 Ubuntu:22.04/jammy [amd64])",                 # verbatim from this image (coordinator, 2026-11-25)
           "Inst xauth (1:1.1-1build2 Ubuntu:22.04/jammy [amd64])",                # same shape; these versions are illustrative
           "Inst libfontenc1 (1:1.1.4-1build3 Ubuntu:22.04/jammy [amd64])",
           "Inst libxfont2 (1:2.0.5-1build1 Ubuntu:22.04/jammy [amd64])",
           "Inst libxkbfile1 (1:1.1.0-1build3 Ubuntu:22.04/jammy [amd64])",
           "Inst libxxf86dga1 (2:1.1.5-0ubuntu3 Ubuntu:22.04/jammy [amd64])",
           "Inst x11-utils (7.7+5build2 Ubuntu:22.04/jammy [amd64])",
           "Inst x11-xkb-utils (7.7+5build4 Ubuntu:22.04/jammy [amd64])",
           "Inst xserver-common (2:21.1.4-2ubuntu1.7~22.04.12 Ubuntu:22.04/jammy-updates [all])",
           "Inst xvfb (2:21.1.4-2ubuntu1.7~22.04.12 Ubuntu:22.04/jammy-updates [amd64])",
           "Conf libxmuu1 (2:1.1.3-3 Ubuntu:22.04/jammy [amd64])", "Conf xvfb (2:21.1.4-2ubuntu1.7~22.04.12 Ubuntu:22.04/jammy-updates [amd64])"]
    upg = "Inst libssl3 [3.0.2-0ubuntu1.10] (3.0.2-0ubuntu1.12 Ubuntu:22.04/jammy-updates [amd64])"   # verbatim (coordinator)

    def awk_upgrades(lines):
        p = subprocess.run(["awk", m_awk.group(1)], input="\n".join(lines) + "\n", capture_output=True, text=True)
        return p.stdout.split()
    check(m_awk is not None and awk_upgrades(sim) == [], "S7 apt guard: new installs ('Inst PKG (VER SUITE [arch])', 10 real lines) are not upgrades")
    check(m_awk is not None and awk_upgrades(sim + [upg]) == ["libssl3"], "S7 apt guard: 'Inst PKG [OLDVER] (NEWVER ...)' is an upgrade (libssl3)")
    check(m_awk is not None and awk_upgrades([]) == [], "S7 apt guard: an empty simulation has no upgrades")
    check(m_awk is not None and awk_upgrades(sim + ["Remv libxkbcommon0 [1.4.0-1]"]) == ["libxkbcommon0"],
          "S7 apt guard: a 'Remv PKG [VER]' line (apt would remove an installed package) is refused too")

    rc, out = dry("--scenario", "showcase_1")
    cmds = [line for line in out.splitlines() if line.startswith("+ ")]
    joined = "\n".join(cmds)
    check(rc == 0 and len(cmds) >= 25, f"--dry-run exits 0 and prints the commands ({len(cmds)} lines)")
    check(not os.path.exists(calls), "--dry-run never calls docker, curl or apt-get")
    created = [os.path.join(dp, f) for dp, dn, fn in os.walk(home) for f in dn + fn]
    check(sorted(created) == [os.path.join(home, "logs"), os.path.join(home, "logs", "aw_sim")], f"--dry-run creates no file or directory ({created})")
    for what, pat in (("one take at a time (flock)", "flock -n " + os.path.join(home, "tmp", "record_rviz_video.lock")),
                      ("Xvfb on :99", "exec Xvfb :99 -screen 0 1920x1080x24 -nolisten tcp"),
                      ("the display search starts at :99", "for n in $(seq 99 140); do [ -e /tmp/.X11-unix/X$n ]"),
                      ("the Xvfb wait checks OUR Xvfb", "kill -0 $(cat /ttaw_logs/video_work/"),
                      ("rviz2 offscreen with software GL", "export DISPLAY=:99 LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4"),
                      ("rviz2 at nice 10 with the offscreen config", "exec nice -n 10 rviz2 -d /ttaw_logs/video_work/"),
                      ("window wait with xwininfo", "xwininfo -display :99 -root -tree"),
                      ("ffmpeg x11grab", "-f x11grab -draw_mouse 0 -framerate 15 -video_size 1920x1080 -i :99.0"),
                      ("ffmpeg H.264 yuv420p faststart", "-c:v libx264 -preset veryfast -crf 23 -threads 2 -pix_fmt yuv420p -r 15 -vsync cfr -movflags +faststart"),
                      ("N2: ffmpeg crops to the 3D panel and pads back (default size)",
                       "-i :99.0 -vf crop=1870:970:25:71,pad=1920:1080:25:55:color=0x0f1417 -c:v libx264"),
                      ("N1: the take waits up to 30 s for the recording", "--wait-recording 30 >/ttaw_logs/video_work/"),
                      ("N1: report.recording is touched once ffmpeg runs", "touch /ttaw_logs/video_work/"),
                      ("ffmpeg stopped with SIGINT via its pid file", "ffmpeg.pid 2>/dev/null) || exit 0; kill -0 $p 2>/dev/null || exit 0; kill -INT $p"),
                      ("ffprobe check", "ffprobe -v error -count_frames"),
                      ("the take, detached, with pid / log / exit files",
                       "python3 -B /ttaw_scripts/video_scenario.py --scenario /ttaw_scripts/video_scenarios/showcase_1.json --out"),
                      ("... exit code file", "& echo $! >/ttaw_logs/video_work/"),
                      ("clean scene: three counts 0, unknown log: restore 10 / 2 / 6",
                       "--traffic 0 --buses 0 --pedestrians 0 --restore-traffic 10 --restore-buses 2 --restore-pedestrians 6"),
                      ("rviz2 stopped via its pid file", "rviz.pid 2>/dev/null) || exit 0; kill -0 $p 2>/dev/null || exit 0; kill -TERM $p"),
                      ("Xvfb stopped via its pid file", "xvfb.pid 2>/dev/null) || exit 0; kill -0 $p 2>/dev/null || exit 0; kill -TERM $p"),
                      ("the Xvfb socket removed only when our Xvfb is gone",
                       'if [ -n "$p" ] && ! kill -0 $p 2>/dev/null; then rm -f /tmp/.X11-unix/X99 /tmp/.X99-lock; fi'),
                      ("work directory removed", "rm -rf /ttaw_logs/video_work/"),
                      ("tools checked before apt", "command -v $c"),
                      ("script hashes compared", "cd /ttaw_scripts && sha256sum video_scenario.py video_lib.py"),
                      ("server health", "curl -fsS -m 3 http://127.0.0.1:20000/health")):
        check(pat in joined, f"--dry-run shows: {what}")
    check("--emergency-cleanup" not in joined and "take.pid 2>/dev/null) || exit 0; kill -0 $p 2>/dev/null || exit 0; kill -TERM" not in joined,
          "a take that ends normally is not killed and needs no emergency cleanup")
    check(not re.search(r"DISPLAY=:1\b", joined) and "pkill" not in joined, "--dry-run: no command uses the owner's display :1, no pkill")
    order = [next((k for k, c in enumerate(cmds) if pat in c), -1) for pat in
             ("rviz.pid", "--wait-recording", "report.ready exists", "exec nice -n 10 ffmpeg", "report.recording", "ffmpeg.pid 2>/dev/null) || exit 0")]
    check(-1 not in order and order == sorted(order),
          f"N1: rviz2 (warm-up), then the take, then wait for report.ready, then ffmpeg, then report.recording, then ffmpeg stopped ({order})")
    rc, out = dry("--scenario", "showcase_1", "--size", "1280x720")
    check(rc == 0 and ("-vf " + vl.crop_filter(1280, 720) + " ") in out, f"N2: the crop follows --size (1280x720: {vl.crop_filter(1280, 720)})")
    rc, out = dry("--scenario", "showcase_1", "--crop", "none")
    check(rc == 0 and " -vf " not in out, "N2: --crop none records the whole window")
    rc, out = dry("--scenario", "showcase_1", "--crop", "1,2,3")
    rc2, out2 = dry("--scenario", "showcase_1", "--crop", "900,900,71,38")
    check(rc == 2 and rc2 == 2, "N2: a malformed crop, or one that leaves no picture, is refused (exit 2)")
    rc, out = dry("--scenario", "showcase_1", env_extra={"TTAW_VIDEO_TEST_INTERRUPT": "take"})
    j = "\n".join(line for line in out.splitlines() if line.startswith("+ "))
    check(rc == 130 and "take.pid 2>/dev/null) || exit 0; kill -0 $p 2>/dev/null || exit 0; kill -TERM $p; for i in $(seq 80)" in j
          and "--emergency-cleanup --restore-traffic 10 --restore-buses 2 --restore-pedestrians 6" in j
          and "exec nice -n 10 ffmpeg" not in j and "rm -f /tmp/.X11-unix/X99" in j and "rm -rf /ttaw_logs/video_work/" in j,
          "S5: Ctrl-C right after the take started (before ffmpeg): exit 130, the take gets SIGTERM (40 s), DELETE_ALL + counts by "
          "--emergency-cleanup, Xvfb cleaned up, no ffmpeg started")
    lines = open(RECORDER).read().splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("cleanup() {"))
    check(lines[i + 1].strip().startswith("trap '' INT TERM"), "S5: cleanup() first ignores further INT/TERM")
    check("mv -f" in open(RECORDER).read() and "cmp -s" in open(RECORDER).read() and "is KEPT (nothing deleted)" in open(RECORDER).read(),
          "S6: files are moved (or copied and compared) out; the work directory is kept when one fails")
    rc, out = dry("--scenario", "showcase_1", "--keep-traffic")
    j2 = "\n".join(line for line in out.splitlines() if line.startswith("+ "))
    check(rc == 0 and "--traffic keep --caption" in j2 and "--restore-traffic" not in j2 and "/ttaw/traffic/count" not in j2, "--keep-traffic leaves the counts alone")
    rc, out = dry("--scenario", "showcase_1", log_lines=OLD_LOG + ["[INFO] traffic target set to 0 cars", "[INFO] traffic target set to 4 cars"])
    check(rc == 0 and "--restore-traffic 4 --restore-buses 0 --restore-pedestrians 0" in out, "the current rviz_assist.py log: restore its last car count, 0 buses / pedestrians")
    rc, out = dry("--scenario", "showcase_1", log_lines=OLD_LOG + ["Delete All Objects: the traffic is gone and stays away"])
    check(rc == 0 and "--restore-traffic 0 --restore-buses 0" in out, "after Delete All Objects the car count to restore is 0")
    rc, out = dry("--scenario", "showcase_1", log_lines=NEW_LOG + ["[INFO] buses target set to 3"])
    check(rc == 0 and "--restore-traffic 10 --restore-buses 3 --restore-pedestrians 6" in out, "the scene-seeding log: restore 10 cars / 3 buses / 6 pedestrians")
    rc, out = dry("--scenario", "showcase_1", "--restore-traffic", "3", "--restore-pedestrians", "1", "--view", "follow", "--size", "1280x720", "--fps", "10",
                  "--traffic", "2", "--buses", "1", log_lines=NEW_LOG)
    check(rc == 0 and "--traffic 2 --buses 1 --pedestrians 0 --restore-traffic 3 --restore-buses 2 --restore-pedestrians 1" in out
          and "--view follow" in out and "-video_size 1280x720" in out and "--caption-offset='0 0 9'" in out,
          "options reach the right commands (counts, restore values, view, size, caption position)")
    rc, out = dry("--scenario", "showcase_1", "--caption-offset", "0 30 2")
    check(rc == 0 and "--caption-offset='0 30 2'" in out, "--caption-offset reaches the take")
    rc, out = dry("--scenario", "showcase_1", "--allow-hard")
    check(rc == 0 and out.count("--allow-hard") >= 2, "--allow-hard reaches --check and the take")
    repo = os.path.dirname(os.path.dirname(HERE))
    for args, why in ((["--out", os.path.join(repo, "videos")], "an output directory inside the repo"), (["--fps", "0"], "--fps 0"),
                      (["--size", "1921x1080"], "an odd frame size"), (["--scenario", "no_such_scenario"], "an unknown scenario"),
                      (["--traffic", "many"], "--traffic many"), (["--buses", "-1"], "--buses -1"), (["--name", "owner-session"], "a container not named ttaw-*"),
                      (["--caption-offset", "up"], "a caption offset that is not three numbers")):
        rc, out = dry(*args)
        check(rc == 2, f"record_rviz_video.sh refuses {why} (exit 2)")
    if shutil.which("flock"):
        lock = os.path.join(tmp, "held.lock")
        holder = subprocess.Popen(["flock", lock, "sleep", "5"])
        try:
            import time as _t
            for _ in range(50):
                if os.path.exists(lock):
                    break
                _t.sleep(0.05)
            env = {"HOME": home, "PATH": fake + ":/usr/bin:/bin", "TTAW_HOME": home, "TTAW_VIDEO_LOCK": lock}
            p = subprocess.run(["bash", RECORDER, "--scenario", "showcase_1"], capture_output=True, text=True, env=env, timeout=60)
            check(p.returncode == 3 and "another take is running" in p.stderr and not os.path.exists(calls),
                  "a second take while one runs is refused (exit 3) before anything else")
        finally:
            holder.terminate()
            holder.wait()
    else:
        skip("the lock against concurrent takes", "flock not installed")


# ---- a fake container: record_rviz_video.sh for real (not --dry-run) against a stub `docker` -------------------------------------------
# The stub runs each `docker exec ... bash -c CMD` as a local bash, with the container paths mapped into a temporary directory
# (/ttaw_logs, /ttaw_scripts, the RViz config, swrast_dri.so, /opt/ros/humble/setup.bash, /tmp/.X11-unix, /tmp/.X*-lock) and stub X / RViz /
# ffmpeg / apt tools first on PATH, so no real Xvfb, RViz, ffmpeg, docker or display is ever used. A guard `rclpy` package makes every
# real ROS import fail. The take is the real video_scenario.py (case a) or a small fake (the others).
CONTAINER_DOCKER = r"""
import glob, json, os, subprocess, sys
cfg = json.load(open(os.environ["FAKE_DOCKER_CFG"]))
args = sys.argv[1:]
with open(cfg["log"], "a") as f:
    f.write(json.dumps(args) + "\n")
if args[:1] == ["inspect"]:
    if "State.Running" in args[2]:
        print("true")
    elif "Mounts" in args[2]:
        print("/ttaw_logs " + cfg["logs"])
        print("/ttaw_scripts " + cfg["scripts"])
    else:
        print("sha256:fake-image")
    sys.exit(0)
if args[:1] != ["exec"]:
    sys.exit(97)
detach = args[1] == "-d"
name, shell, flag, cmd = args[2:] if detach else args[1:]
if shell != "bash" or flag != "-c":
    sys.exit(98)
if cfg.get("fake_take") and " --out " in cmd:
    cmd = cmd.replace("python3 -B /ttaw_scripts/video_scenario.py --scenario", "python3 -B " + cfg["fake_take"] + " --scenario")
for a, b in cfg["map"]:
    cmd = cmd.replace(a, b)
env = dict(os.environ, PATH=cfg["path"], PYTHONPATH=cfg["guard"], FAKE_TOOLS_LOG=cfg["tools_log"])
if detach:
    p = subprocess.Popen(["bash", "-c", cmd], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    with open(cfg["pids"], "a") as f:
        f.write(f"{p.pid}\n")
    sys.exit(0)
rc = subprocess.run(["bash", "-c", cmd], env=env).returncode
if cfg.get("lock_on") and cfg["lock_on"] in cmd:
    for d in glob.glob(cfg["lock_glob"]):
        os.chmod(d, 0o555)
sys.exit(rc)
"""
CONTAINER_TAKE = r"""
import json, os, signal, sys, time
args = sys.argv[1:]
out = args[args.index("--out") + 1]


def rep(code, verdict, why):
    json.dump({"tool": "fake take", "verdict": verdict, "verdict_text": verdict, "verdict_reasons": [why] if why else [], "verdict_notes": [],
               "showcase_ok": code == 0, "exit": code}, open(out + ".json", "w"))
    with open(out + ".events.jsonl", "w") as f:
        f.write(json.dumps({"event": "take_end", "verdict": verdict}) + "\n")


def term(sig, frm):
    print("fake take: SIGTERM", flush=True)
    rep(3, "ERROR", "stopped by SIGTERM")
    sys.exit(3)


signal.signal(signal.SIGTERM, term)
wait = float(args[args.index("--wait-recording") + 1])
open(out + ".ready", "w").close()
print("fake take: ready", flush=True)
end = time.monotonic() + wait
while not os.path.exists(out + ".recording") and time.monotonic() < end:
    time.sleep(0.1)
print("fake take: recording seen" if os.path.exists(out + ".recording") else "fake take: no recording", flush=True)
time.sleep(1.0)
if os.environ.get("FAKE_TAKE_MODE") == "crash":
    sys.exit(1)
rep(0, "PASS", None)
"""
CONTAINER_TOOLS = {
    "Xvfb": 'echo "Xvfb $*" >>"$FAKE_TOOLS_LOG"\ntrap \'exit 0\' INT TERM\nwhile :; do sleep 0.2; done\n',
    "rviz2": 'echo "rviz2 $*" >>"$FAKE_TOOLS_LOG"\ntrap \'exit 0\' INT TERM\nwhile :; do sleep 0.2; done\n',
    "ffmpeg": 'f="${!#}"\nif [ -e "$(dirname "$f")/report.ready" ]; then r=yes; else r=no; fi\necho "ffmpeg ready=$r $*" >>"$FAKE_TOOLS_LOG"\n'
              'head -c 80000 /dev/urandom >"$f"\ntrap \'exit 0\' INT TERM\nwhile :; do sleep 0.2; done\n',
    "ffprobe": 'f="${!#}"\necho "ffprobe $*" >>"$FAKE_TOOLS_LOG"\ns=$(stat -c %s "$f" 2>/dev/null || echo 0)\n'
               'printf \'{"streams": [{"codec_name": "h264", "width": 1920, "height": 1080, "pix_fmt": "yuv420p", "nb_read_frames": "150", '
               '"r_frame_rate": "15/1"}], "format": {"duration": "10.0", "size": "%s"}}\\n\' "$s"\n',
    "xdpyinfo": 'echo "xdpyinfo $*" >>"$FAKE_TOOLS_LOG"\n',
    "xwininfo": 'echo "xwininfo $*" >>"$FAKE_TOOLS_LOG"\necho \'  0x400007 "rviz2": ("rviz2" "rviz2")  1920x1080+0+0\'\n',
    "apt-get": 'echo "apt-get $*" >>"$FAKE_TOOLS_LOG"\nexit 100\n',
}


def test_container(tmp):
    env_sh = os.path.join(os.path.dirname(HERE), "env.sh")
    if not (os.path.isfile(env_sh) and os.path.isfile(REAL_MAP) and shutil.which("flock")):
        skip("record_rviz_video.sh against a fake container", "needs scripts/env.sh, the sample map and flock")
        return
    c = os.path.join(tmp, "container")
    home, dbin, tbin, guard, fix = (os.path.join(c, d) for d in ("home", "dockerbin", "toolbin", "guard", "fixtures"))
    logs = os.path.join(home, "logs", "aw_sim")
    for d in (logs, dbin, tbin, os.path.join(guard, "rclpy"), fix, os.path.join(c, "x11unix"), os.path.join(c, "xlock")):
        os.makedirs(d)

    def write(path, text, mode=0o644):
        with open(path, "w") as f:
            f.write(text)
        os.chmod(path, mode)
    write(os.path.join(dbin, "docker"), f"#!{sys.executable} -IB\n" + CONTAINER_DOCKER, 0o755)
    for tool, body in CONTAINER_TOOLS.items():
        write(os.path.join(tbin, tool), "#!/bin/bash\n" + body, 0o755)
    write(os.path.join(guard, "rclpy", "__init__.py"), 'raise ImportError("test_video_scenario: no ROS in the fake container")\n')
    fake_take = os.path.join(fix, "fake_take.py")
    write(fake_take, CONTAINER_TAKE)
    write(os.path.join(fix, "autoware.rviz"), SYNTH_RVIZ)
    write(os.path.join(fix, "swrast_dri.so"), "")
    write(os.path.join(fix, "ros_setup.bash"), "")
    aw_data = os.path.dirname(os.path.dirname(os.path.dirname(REAL_MAP)))
    base_cfg = {"logs": logs, "scripts": HERE, "guard": guard, "path": tbin + ":/usr/bin:/bin",
                "map": [["/ttaw_logs", logs], ["/ttaw_scripts", HERE],
                        ["/ws/install/autoware_launch/share/autoware_launch/rviz/autoware.rviz", os.path.join(fix, "autoware.rviz")],
                        ["/usr/lib/x86_64-linux-gnu/dri/swrast_dri.so", os.path.join(fix, "swrast_dri.so")],
                        ["/opt/ros/humble/setup.bash", os.path.join(fix, "ros_setup.bash")],
                        ["/tmp/.X11-unix", os.path.join(c, "x11unix")], ["/tmp/.X", os.path.join(c, "xlock", ".X")]]}

    def procs_of(pgids):                                                  # live (not zombie) processes in the sessions the stub started
        found = []
        for e in os.listdir("/proc"):
            if not e.isdigit():
                continue
            try:
                st = open(f"/proc/{e}/stat").read().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if st[0] != "Z" and int(st[2]) in pgids:
                found.append(int(e))
        return found

    def record(case, take_no, mode=None, lock=False, env_extra=None):
        out_root = os.path.join(c, f"out_{case}")
        cfg = dict(base_cfg, log=os.path.join(c, f"docker_{case}.log"), tools_log=os.path.join(c, f"tools_{case}.log"),
                   pids=os.path.join(c, f"pids_{case}.txt"), fake_take=fake_take if mode else None,
                   lock_on="rviz.pid 2>/dev/null) || exit 0" if lock else None, lock_glob=os.path.join(out_root, "video_*"))
        write(os.path.join(c, f"cfg_{case}.json"), json.dumps(cfg))
        env = {"HOME": home, "PATH": dbin + ":/usr/bin:/bin", "TTAW_HOME": home, "TTAW_VIDEO_LOCK": os.path.join(c, "video.lock"),
               "AUTOWARE_DATA": aw_data, "FAKE_DOCKER_CFG": os.path.join(c, f"cfg_{case}.json"), "FAKE_TAKE_MODE": mode or ""}
        env.update(env_extra or {})
        pgids = set()
        try:
            p = subprocess.run(["bash", RECORDER, "--scenario", "showcase_1", "--take", str(take_no), "--out", out_root, "--no-server-check",
                                "--warmup", "0"], capture_output=True, text=True, env=env, timeout=240)
        finally:
            if os.path.exists(cfg["pids"]):
                pgids = {int(x) for x in open(cfg["pids"]).read().split()}
            for _ in range(30):                                           # a stopped process may take a moment to be reaped
                left = procs_of(pgids)
                if not left:
                    break
                time.sleep(0.1)
            for pg in pgids if left else ():                              # never leave one behind, whatever the checks say
                try:
                    if c in open(f"/proc/{pg}/cmdline").read():
                        os.killpg(pg, signal.SIGKILL)
                except OSError:
                    pass
        outs = glob.glob(os.path.join(out_root, "video_*"))
        o = outs[0] if len(outs) == 1 else os.path.join(out_root, "missing")
        wh = glob.glob(os.path.join(logs, "video_work", f"*_take{take_no}"))
        calls = [json.loads(x)[-1] for x in open(cfg["log"]).read().splitlines()] if os.path.exists(cfg["log"]) else []
        tools = open(cfg["tools_log"]).read().splitlines() if os.path.exists(cfg["tools_log"]) else []

        def rd(name):
            try:
                return open(os.path.join(o, name)).read()
            except OSError:
                return ""
        return p.returncode, p.stderr, o, wh, calls, tools, left, rd

    ff_crop = "-vf crop=1870:970:25:71,pad=1920:1080:25:55:color=0x0f1417 "
    # (a) the real video_scenario.py, which cannot import rclpy here: it ends before it set the scene, without a report
    rc, err, o, wh, calls, tools, left, rd = record("a", 1)
    rep = json.loads(rd("report.json") or "{}")
    check(rc == 2 and rep.get("verdict") == "ERROR" and rep.get("tool") == "record_rviz_video.sh" and "FAILED" in (rep.get("notes") or [""])[0],
          f"fake container (a): a take that left no report.json -> stub report, verdict ERROR, exit 2; it says the emergency cleanup failed (rc {rc})")
    check(any("--emergency-cleanup --restore-traffic 10 --restore-buses 2 --restore-pedestrians 6" in x for x in calls)
          and "the take wrote no report.json" in err and "no ROS in the fake container" in rd("emergency.log"),
          "fake container (a): ... and the emergency cleanup (DELETE_ALL, counts) was run (non-dry branch)")
    check(not any(t.startswith("ffmpeg") for t in tools) and "no video" in err and "no ROS in the fake container" in rd("take_console.log"),
          "fake container (a): no report.ready -> ffmpeg never started, no video; the take's console is kept")
    check(wh == [] and not left and not any(t.startswith("apt-get") for t in tools) and os.path.isfile(os.path.join(o, "xvfb.log")),
          f"fake container (a): files moved, work directory removed, every process stopped, no apt ({wh}, {left})")
    # (c) a take that sets the scene and passes
    rc, err, o, wh, calls, tools, left, rd = record("c", 3, mode="ok")
    ffl = [t for t in tools if t.startswith("ffmpeg ")]
    check(rc == 0 and json.loads(rd("report.json") or "{}").get("verdict") == "PASS" and os.path.getsize(os.path.join(o, "video.mp4")) >= 50000
          and rd("events.jsonl") and '"nb_read_frames": "150"' in rd("ffprobe.json") and "fake take: ready" in rd("take.log"),
          f"fake container (c): a passing take -> exit 0, video.mp4, report.json, events.jsonl, ffprobe.json and take.log in the take directory (rc {rc})")
    check(len(ffl) == 1 and ffl[0].startswith("ffmpeg ready=yes ") and ff_crop in ffl[0] and "fake take: recording seen" in rd("take_console.log"),
          "fake container (c): N1/N2 ffmpeg started only after report.ready, cropped to the 3D panel; the take saw report.recording")
    check(wh == [] and not left and not any("--emergency-cleanup" in x for x in calls),
          f"fake container (c): work directory removed, every process stopped, no emergency cleanup ({wh}, {left})")
    # (b) the same take, but the take directory turns read-only before the files are moved: the work directory must stay
    if os.geteuid() == 0:
        skip("fake container (b): a failed move", "root ignores the read-only take directory")
    else:
        try:
            rc, err, o, wh, calls, tools, left, rd = record("b", 4, mode="ok", lock=True)
            kept = wh[0] if wh else ""
            check(rc == 4 and "is KEPT" in err and kept and os.path.getsize(os.path.join(kept, "video.mp4")) >= 50000
                  and os.path.isfile(os.path.join(kept, "report.json")) and not any(x.startswith("rm -rf") for x in calls) and not left,
                  f"fake container (b): a move that fails keeps the work directory with the video and the report, exit 4 (rc {rc}, kept {kept})")
        finally:
            for d in glob.glob(os.path.join(c, "out_b", "video_*")):
                os.chmod(d, 0o755)
    # (d) Ctrl-C right after the take started: the take gets SIGTERM and writes its report, or (killed too early) the emergency cleanup runs
    rc, err, o, wh, calls, tools, left, rd = record("d", 5, mode="ok", env_extra={"TTAW_VIDEO_TEST_INTERRUPT": "take"})
    rep = json.loads(rd("report.json") or "{}")
    em = any("--emergency-cleanup" in x for x in calls)
    check(rc == 130 and not left and wh == [] and not any(t.startswith("ffmpeg") for t in tools)
          and ((rep.get("verdict_reasons") == ["stopped by SIGTERM"] and not em) or (rep.get("tool") == "record_rviz_video.sh" and em)),
          f"fake container (d): interrupted -> exit 130, the take stopped (its own report, else the emergency cleanup), no ffmpeg (rc {rc}, emergency {em})")


# ---- a fake ROS stack: video_scenario.py's take, end to end, on a simulated clock -------------------------------------------------------
class Msg:
    """message stand-in: attributes spring into existence when first used, so nested fields can be set like on the real messages"""

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        v = Msg()
        object.__setattr__(self, name, v)
        return v


def _consts(name, **c):
    return type(name, (Msg,), dict(c))


COUNT_TOPICS = {"/ttaw/traffic/count": "car", "/ttaw/buses/count": "bus", "/ttaw/pedestrians/count": "ped"}


class FakeWorld:
    """the planning simulator as video_scenario.py sees it: AD API services, odometry, latched states, the dummy-object topic and a
    perception output that reports the dummy objects; a crude planner:
      planner 'dp'    stops 6 m before pedestrians near its path, follows moving vehicles in its path, DRIVES INTO stationary vehicles in
                      its lane (as the Diffusion Planner does); 'stock' also stops for stationary vehicles; 'blind' as 'dp' but ignores
                      pedestrians.
    Options (all off by default):
      assist_walkers      rviz_assist walks the pedestrians: MODIFY at 10 Hz from another node (default on)
      walker_gives_way    ... and a walker stops when the ego is within 9 m of it (what ped_walk does for a standing or slow ego)
      external_delete_at  s after engage: the first pedestrian is deleted by another node (DELETE on the topic)
      ghost_ped           the first pedestrian stops ON the ego's line (last MODIFY speed 0) and then silently vanishes (no DELETE, no
                          more MODIFY): a stale pose must not be extrapolated into a false overlap
      perc_drop_peds      perception never reports pedestrians; perc_shift {i: (ds, dl)} shifts (route coordinates) what perception reports
                          for the i-th object added; perc_noise metres of constant offset (x) for every object;
                          perc_lag seconds a deleted object is still reported
      foreign_car_s       a car of somebody else stands in the ego lane at this route s (unknown to the take: 'other_objects')
      replace_goal_at_s   the route is replaced when the ego passes this s and ends 30 m later (a 2D Goal Pose by somebody else)
      crash_at / crash_after_arrival   an exception from the simulator at engage + t, or after ARRIVED
      never_move          the ego does not move after AUTO
      old_node            nobody subscribes /ttaw/buses/count and /ttaw/pedestrians/count (the current rviz_assist.py)
      ignore_waypoints    the route goes start -> goal, whatever the waypoints are
      odom_after_init     no odometry before the localization is initialized (an unlocalized ego publishes none)
      host_ack            plays record_rviz_video.sh: 1 s after <out>.ready appears it creates <out>.recording
      auto_never          change_to_autonomous is always refused
      refuse_route / abort_at   SetRoutePoints refused / SIGTERM at engage + t"""

    def __init__(self, lm, planner="dp", refuse_route=False, abort_at=None, assist_walkers=True, external_delete_at=None,
                 walker_gives_way=False, ghost_ped=False, perc_drop_peds=False, perc_shift=None, perc_noise=0.0, perc_lag=0.0,
                 foreign_car_s=None, replace_goal_at_s=None, crash_at=None, crash_after_arrival=False, never_move=False, old_node=False,
                 ignore_waypoints=False, odom_after_init=False, host_ack=False, auto_never=False):
        self.lm, self.planner, self.refuse_route, self.abort_at = lm, planner, refuse_route, abort_at
        self.assist_walkers, self.external_delete_at, self.walker_gives_way, self.ghost_ped = assist_walkers, external_delete_at, walker_gives_way, ghost_ped
        self.perc_drop_peds, self.perc_shift, self.perc_noise, self.perc_lag = perc_drop_peds, perc_shift or {}, perc_noise, perc_lag
        self.foreign_car_s, self.replace_goal_at_s = foreign_car_s, replace_goal_at_s
        self.crash_at, self.crash_after_arrival, self.never_move, self.old_node = crash_at, crash_after_arrival, never_move, old_node
        self.ignore_waypoints = ignore_waypoints
        self.odom_after_init, self.host_ack, self.auto_never = odom_after_init, host_ack, auto_never
        self.out, self.ready_seen = None, None                # run_fake_take sets out (the take's --out prefix)
        self.clock = 1000.0
        self.ego = (0.0, 0.0, 0.0, 0.0)
        self.loc, self.route, self.mode = 1, 1, 1
        self.path, self.ids, self.s, self.t_engage, self.end_s = None, None, 0.0, None, None
        self.objs, self.subs, self.gone = {}, {}, []
        self.order = []                                  # keys in ADD order
        self.log = {"count": {"car": [], "bus": [], "ped": []}, "delete": 0, "delete_all": 0, "captions": [], "second_lines": [], "modify": 0}
        self.t_perc = 0.0
        self.ghosted = False

    # topics
    def subscribe(self, topic, cb):
        self.subs.setdefault(topic, []).append(cb)
        latched = {"/api/localization/initialization_state": self.loc_msg, "/api/routing/state": self.route_msg,
                   "/api/operation_mode/state": self.mode_msg, "/api/routing/route": self.route_data_msg}
        if topic in latched and latched[topic]() is not None:
            cb(latched[topic]())

    def subscribers(self, topic):
        return 0 if self.old_node and topic in ("/ttaw/buses/count", "/ttaw/pedestrians/count") else 1

    def deliver(self, topic, m):
        for cb in self.subs.get(topic, []):
            cb(m)

    def loc_msg(self):
        return Msg(state=self.loc)

    def route_msg(self):
        return Msg(state=self.route)

    def mode_msg(self):
        return Msg(mode=self.mode, is_in_transition=False, is_autonomous_mode_available=self.route == 2)

    def route_data_msg(self):
        if not self.ids:
            return None
        return Msg(data=[Msg(segments=[Msg(preferred=Msg(id=i)) for i in self.ids])])

    def publish(self, topic, m):
        if topic == "/simulation/dummy_perception_publisher/object_info":
            key = bytes(m.id.uuid) if m.action != 3 else None
            if m.action in (0, 1):
                if m.action == 1 and key not in self.objs:
                    return
                p = m.initial_state.pose_covariance.pose
                yaw = 2.0 * math.atan2(p.orientation.z, p.orientation.w)
                if m.action == 0:
                    self.order.append(key)
                self.objs[key] = {"x": p.position.x, "y": p.position.y, "yaw": yaw, "v": m.initial_state.twist_covariance.twist.linear.x,
                                  "cls": m.classification.label, "L": m.shape.dimensions.x, "W": m.shape.dimensions.y,
                                  "v0": self.objs.get(key, {}).get("v0", m.initial_state.twist_covariance.twist.linear.x)}
                self.log["modify"] += m.action == 1
            elif m.action == 2:
                self.log["delete"] += 1
                if key in self.objs:
                    self.gone.append((self.clock, key, dict(self.objs.pop(key))))
            else:
                self.log["delete_all"] += 1
                self.objs.clear()
        elif topic in COUNT_TOPICS:
            self.log["count"][COUNT_TOPICS[topic]].append(m.data)
        elif topic == vl.CAPTION_TOPIC:
            self.log["captions"] += [mm.text for mm in m.markers if getattr(mm, "ns", "") == "caption" and getattr(mm, "id", 0) == 0]
            self.log["second_lines"] += [mm.text for mm in m.markers if getattr(mm, "ns", "") == "caption" and getattr(mm, "id", 0) == 1]
        self.deliver(topic, m)

    # services
    def service(self, name, req):
        ok = Msg(status=Msg(success=True, code=0, message=""))
        if name.endswith("/initialize"):
            p = req.pose[0].pose.pose
            self.ego = (p.position.x, p.position.y, 2.0 * math.atan2(p.orientation.z, p.orientation.w), 0.0)
            self.loc = 3
            self.deliver("/api/localization/initialization_state", self.loc_msg())
            return ok
        if name.endswith("/clear_route"):
            self.route, self.ids = 1, None
            self.deliver("/api/routing/state", self.route_msg())
            return ok
        if name.endswith("/set_route_points"):
            if self.refuse_route or self.route != 1:
                return Msg(status=Msg(success=False, code=3, message="The planned route is empty."))
            pts = [(self.ego[0], self.ego[1], 0.0, self.ego[2])] + [(w.position.x, w.position.y, 0.0, 2.0 * math.atan2(w.orientation.z, w.orientation.w))
                                                                     for w in list(req.waypoints) + [req.goal]]
            sc = {"start": pts[0], "checkpoints": [] if self.ignore_waypoints else pts[1:-1], "goal": pts[-1]}
            self.ids, self.path = vl.scenario_route(self.lm, sc)
            self.end_s = self.path.length
            self.route, self.s = 2, 0.0
            if self.foreign_car_s is not None:
                x, y, _, th = self.path.pose_at(self.foreign_car_s)
                self.objs[b"foreign-car-0001"] = {"x": x, "y": y, "yaw": th, "v": 0.0, "cls": 1, "L": 4.0, "W": 1.8, "v0": 0.0}
            self.deliver("/api/routing/state", self.route_msg())
            self.deliver("/api/routing/route", self.route_data_msg())
            self.deliver("/api/operation_mode/state", self.mode_msg())
            return ok
        if name.endswith("/change_to_autonomous"):
            if self.route != 2 or self.auto_never:
                return Msg(status=Msg(success=False, code=1, message="not available"))
            self.mode, self.t_engage = 2, self.clock
            self.deliver("/api/operation_mode/state", self.mode_msg())
            return ok
        if name.endswith("/change_to_stop"):
            self.mode = 1
            self.deliver("/api/operation_mode/state", self.mode_msg())
            return ok
        if name.endswith("/get_parameters"):
            return Msg(values=[Msg(string_value="tt"), Msg(string_value="http://tt-model:20000")])
        raise AssertionError(f"unexpected service {name}")

    # time
    def peds(self):
        return [k for k in self.order if k in self.objs and self.objs[k]["cls"] == 7]

    def step(self, dt):
        self.clock += dt
        te = None if self.t_engage is None else self.clock - self.t_engage
        if self.crash_at is not None and te is not None and te > self.crash_at:
            self.crash_at = None
            raise RuntimeError("injected simulator crash")
        if self.crash_after_arrival and self.route == 3:
            self.crash_after_arrival = False
            raise RuntimeError("injected crash after arrival")
        x_e, y_e, yaw_e, v_e = self.ego
        for k, o in self.objs.items():
            if o["cls"] == 7 and self.walker_gives_way and self.assist_walkers and o["v0"] > 0.1:
                g = vl.footprint_gap((x_e, y_e, yaw_e), (o["x"], o["y"], o["yaw"]), 0.6, 0.6)
                o["v"] = 0.0 if g < 9.0 else o["v0"]                    # ped_walk: does not walk up to the (slow) ego
            o["x"] += o["v"] * dt * math.cos(o["yaw"])
            o["y"] += o["v"] * dt * math.sin(o["yaw"])
        if self.ghost_ped and not self.ghosted and self.path is not None:
            for k in self.peds()[:1]:
                o = self.objs[k]
                so = self.path.project(o["x"], o["y"])
                if abs(so[1]) < 0.4:                                       # on the ego's line: last MODIFY with speed 0, then gone silently
                    self.ghosted = True
                    self.deliver("/simulation/dummy_perception_publisher/object_info", self.walker_modify(k, dict(o, v=0.0)))
                    self.objs.pop(k)
        if self.mode == 2 and self.path is not None and self.route == 2 and not self.never_move:
            self.drive(dt)
        x, y, yaw, v = self.ego
        if not self.odom_after_init or self.loc == 3:
            self.deliver("/localization/kinematic_state", Msg(pose=Msg(pose=Msg(position=Msg(x=x, y=y, z=19.5), orientation=Msg(
                x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0)))), twist=Msg(twist=Msg(linear=Msg(x=v)))))
        if self.host_ack and self.out and os.path.exists(self.out + ".ready") and not os.path.exists(self.out + ".recording"):
            self.ready_seen = self.ready_seen or self.clock
            if self.clock - self.ready_seen > 1.0:
                open(self.out + ".recording", "w").close()
        if self.clock - self.t_perc >= 0.1 and self.assist_walkers:      # rviz_assist walks the pedestrians: MODIFY at 10 Hz from another node
            for k in self.peds():
                self.deliver("/simulation/dummy_perception_publisher/object_info", self.walker_modify(k, self.objs[k]))
        if self.external_delete_at is not None and te is not None and te > self.external_delete_at:
            peds = self.peds()
            if peds:                                                     # rviz_assist's walker watchdog removes a pedestrian
                self.external_delete_at = None
                self.objs.pop(peds[0])
                self.deliver("/simulation/dummy_perception_publisher/object_info", Msg(action=2, id=Msg(uuid=list(peds[0]))))
        if self.clock - self.t_perc >= 0.1:
            self.t_perc = self.clock
            self.gone = [g for g in self.gone if self.clock - g[0] < self.perc_lag]
            objs = []
            for k, o in list(self.objs.items()) + [(g[1], g[2]) for g in self.gone]:
                if o["cls"] == 7 and self.perc_drop_peds:
                    continue
                idx = self.order.index(k) if k in self.order else -1
                px, py = o["x"] + self.perc_noise, o["y"]
                if idx in self.perc_shift and self.path is not None:          # (ds, dl) in route coordinates
                    so = self.path.project(o["x"], o["y"])
                    px, py = self.path.to_world(so[0] + self.perc_shift[idx][0], so[1] + self.perc_shift[idx][1])[:2]
                objs.append(Msg(object_id=Msg(uuid=list(k)), classification=[Msg(label=o["cls"], probability=1.0)],
                                kinematics=Msg(initial_pose_with_covariance=Msg(pose=Msg(position=Msg(x=px, y=py, z=19.5), orientation=Msg(
                                    x=0.0, y=0.0, z=math.sin(o["yaw"] / 2.0), w=math.cos(o["yaw"] / 2.0)))),
                                    initial_twist_with_covariance=Msg(twist=Msg(linear=Msg(x=o["v"])))),
                                shape=Msg(type=1 if o["cls"] == 7 else 0, dimensions=Msg(x=o["L"], y=o["W"], z=1.8))))
            self.deliver("/perception/object_recognition/objects", Msg(objects=objs))
        if self.abort_at is not None and te is not None and te > self.abort_at:
            self.abort_at = None
            import signal
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    def walker_modify(self, k, o):
        return Msg(action=1, id=Msg(uuid=list(k)), initial_state=Msg(pose_covariance=Msg(pose=Msg(
            position=Msg(x=o["x"], y=o["y"], z=19.5), orientation=Msg(x=0.0, y=0.0, z=math.sin(o["yaw"] / 2.0), w=math.cos(o["yaw"] / 2.0)))),
            twist_covariance=Msg(twist=Msg(linear=Msg(x=o["v"])))))

    def drive(self, dt):
        x, y, yaw, v = self.ego
        s = self.s
        if self.replace_goal_at_s is not None and s >= self.replace_goal_at_s:
            self.replace_goal_at_s, self.end_s = None, s + 30.0             # somebody set another goal 30 m ahead
        v_des, stop_at = 4.2, None
        probe = vl.rect(*self.path.pose_at(s)[:2], self.path.heading(s), vl.EGO_FRONT + 14.0, vl.EGO_REAR, vl.EGO_HALF_W + 0.3)
        for o in self.objs.values():
            so = self.path.project(o["x"], o["y"], s - 20.0, s + 60.0)
            ahead = so[0] - s
            if ahead <= 0 or ahead > 40:
                continue
            if o["cls"] == 7:
                if self.planner != "blind" and abs(so[1]) < 4.0 and ahead < 25.0:
                    stop_at = min(stop_at if stop_at is not None else 1e9, ahead - 6.0 - vl.EGO_FRONT)
                continue
            g = vl.poly_gap(probe, vl.object_rect(o["x"], o["y"], o["yaw"], o["L"], o["W"]))
            if g > 0.3:
                continue
            v_along = o["v"] * math.cos(vl.wrap(o["yaw"] - self.path.heading(so[0])))
            if v_along > 0.3:
                v_des = min(v_des, v_along if ahead < 20.0 else v_des)
            elif o["v"] > 0.3 or self.planner == "stock":
                stop_at = min(stop_at if stop_at is not None else 1e9, ahead - o["L"] / 2.0 - vl.EGO_FRONT - 4.0)
        if stop_at is not None:
            v_des = 0.0 if stop_at < 0.5 else min(v_des, math.sqrt(2.0 * 2.0 * stop_at))
        v = min(v + 1.5 * dt, v_des) if v < v_des else max(v - 3.0 * dt, v_des)
        s = min(s + v * dt, self.end_s)
        self.s = s
        px, py, _, th = self.path.pose_at(s)
        self.ego = (px, py, th, v)
        if s >= self.end_s - 0.2:
            self.ego = (px, py, th, 0.0)
            self.route = 3
            self.deliver("/api/routing/state", self.route_msg())


def fake_ros_modules(world):
    """sys.modules entries for everything video_scenario.py imports from ROS"""
    import types
    mods = {}

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        mods[name] = m
        return m

    class Pub:
        def __init__(self, topic):
            self.topic = topic

        def publish(self, m):
            world.publish(self.topic, m)

        def get_subscription_count(self):
            return world.subscribers(self.topic)

    class Fut:
        def __init__(self, r):
            self.r = r

        def done(self):
            return True

        def result(self):
            return self.r

    class Cli:
        def __init__(self, name):
            self.name = name

        def wait_for_service(self, timeout_sec=None):
            return True

        def service_is_ready(self):
            return True

        def call_async(self, req):
            return Fut(world.service(self.name, req))

    class Clock:
        def now(self):
            ns = int(world.clock * 1e9)
            return Msg(nanoseconds=ns, to_msg=lambda: Msg(sec=ns // 10 ** 9, nanosec=ns % 10 ** 9))

    class Node:
        def __init__(self, name):
            self.name = name

        def create_subscription(self, typ, topic, cb, qos, **kw):
            world.subscribe(topic, cb)

        def create_publisher(self, typ, topic, qos):
            return Pub(topic)

        def create_client(self, typ, name):
            return Cli(name)

        def destroy_client(self, c):
            pass

        def destroy_node(self):
            pass

        def get_clock(self):
            return Clock()

        def get_logger(self):
            return Msg(info=print, warn=print, error=print)

        def get_node_names(self):
            return ["ttaw_rviz_assist", "diffusion_planner_node", "ttaw_video_scenario"]

        def get_node_names_and_namespaces(self):
            return [("ttaw_rviz_assist", "/"), ("diffusion_planner_node", "/planning/trajectory_generator/neural_network_based_planner")]

    state = {"ok": True}

    def spin_once(node, timeout_sec=0.05):
        world.step(max(timeout_sec or 0.0, 0.01))

    srv = lambda name, **c: type(name, (), dict(Request=type("Request", (Msg,), {}), Response=_consts("Response", **c)))  # noqa: E731
    mod("rclpy", init=lambda **kw: state.update(ok=True), shutdown=lambda: state.update(ok=False), ok=lambda: state["ok"], spin_once=spin_once)
    mod("rclpy.node", Node=Node)
    mod("rclpy.qos", DurabilityPolicy=Msg(TRANSIENT_LOCAL=1, VOLATILE=2), HistoryPolicy=Msg(KEEP_LAST=1),
        ReliabilityPolicy=Msg(RELIABLE=1, BEST_EFFORT=2), QoSProfile=lambda **kw: Msg(**kw))
    mod("rclpy.signals", SignalHandlerOptions=Msg(NO=0))
    mod("autoware_adapi_v1_msgs")
    mod("autoware_adapi_v1_msgs.msg", LocalizationInitializationState=_consts("L", UNKNOWN=0, UNINITIALIZED=1, INITIALIZING=2, INITIALIZED=3),
        OperationModeState=_consts("O", UNKNOWN=0, STOP=1, AUTONOMOUS=2, LOCAL=3, REMOTE=4), Route=Msg,
        RouteState=_consts("R", UNKNOWN=0, UNSET=1, SET=2, ARRIVED=3, CHANGING=4))
    mod("autoware_adapi_v1_msgs.srv", ChangeOperationMode=srv("C"), ClearRoute=srv("CR"), InitializeLocalization=srv("I"),
        SetRoutePoints=srv("S", ERROR_INVALID_STATE=1))
    mod("autoware_perception_msgs")
    mod("autoware_perception_msgs.msg", ObjectClassification=_consts("OC", UNKNOWN=0, CAR=1, TRUCK=2, BUS=3, TRAILER=4, MOTORCYCLE=5, BICYCLE=6,
                                                                     PEDESTRIAN=7), PredictedObjects=Msg, Shape=_consts("Sh", BOUNDING_BOX=0, CYLINDER=1))
    mod("autoware_simulation_msgs")
    mod("autoware_simulation_msgs.msg", SimulatedObject=_consts("SO", ADD=0, MODIFY=1, DELETE=2, DELETE_ALL=3, STRAIGHT_LINE=0, PREDICTED_PATH=1))
    mod("geometry_msgs")
    mod("geometry_msgs.msg", Pose=Msg, PoseWithCovarianceStamped=lambda: Msg(pose=Msg(covariance=[0.0] * 36)))
    mod("nav_msgs")
    mod("nav_msgs.msg", Odometry=Msg)
    mod("rcl_interfaces")
    mod("rcl_interfaces.srv", GetParameters=srv("G"))
    mod("std_msgs")
    mod("std_msgs.msg", Int32=Msg)
    mod("visualization_msgs")
    mod("visualization_msgs.msg", Marker=_consts("M", TEXT_VIEW_FACING=9, CYLINDER=3, ADD=0, DELETEALL=3), MarkerArray=lambda: Msg(markers=[]))
    return mods


def run_fake_take(lm, tmp, args, **world_kw):
    """video_scenario.main() in this process against FakeWorld, on a simulated clock; returns (exit code, report, events, world)"""
    import signal
    import time as _time
    import video_scenario as vs
    world = FakeWorld(lm, **world_kw)
    mods = fake_ros_modules(world)
    saved_mods = {k: sys.modules.get(k) for k in mods}
    saved = (_time.monotonic, _time.time, sys.argv, signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    out = os.path.join(tmp, f"take_{len(os.listdir(tmp))}")
    world.out = out
    sys.modules.update(mods)
    _time.monotonic = lambda: world.clock
    _time.time = lambda: 1.79e9 + world.clock
    sys.argv = ["video_scenario.py", "--out", out, "--map", REAL_MAP] + list(args)
    try:
        code = vs.main()
    finally:
        _time.monotonic, _time.time, sys.argv = saved[0], saved[1], saved[2]
        signal.signal(signal.SIGTERM, saved[3])
        signal.signal(signal.SIGINT, saved[4])
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    rep = json.load(open(out + ".json"))
    events = [json.loads(line) for line in open(out + ".events.jsonl")] if os.path.exists(out + ".events.jsonl") else []
    return code, rep, events, world


RESTORE = ["--restore-traffic", "10", "--restore-buses", "2", "--restore-pedestrians", "6"]


def test_fake_take(tmp):
    if not os.path.isfile(REAL_MAP):
        skip("takes against the fake ROS stack", f"{REAL_MAP} not found")
        return
    lm = vl.LaneMap.from_osm(REAL_MAP)
    import io
    import contextlib

    def take(args, **kw):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return run_fake_take(lm, tmp, args, **kw)

    def scen(**top):
        """a copy of showcase_1 with top-level keys changed, as a file"""
        sc = json.load(open(os.path.join(HERE, "video_scenarios", "showcase_1.json")))
        sc.update(top)
        p = os.path.join(tmp, f"scen_{len(os.listdir(tmp))}.json")
        json.dump(sc, open(p, "w"))
        return p

    # -- the default take: a planner that yields and follows
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE)
    names = [e["event"] for e in ev]
    ivs = rep.get("interventions", {})
    check(code == 0 and rep["verdict"] == "PASS" and rep["verdict_text"] == "PASS" and rep["showcase_ok"] and rep["arrived"],
          f"fake stack, showcase_1: clean PASS, exit 0 ({rep.get('verdict_reasons')} {rep.get('verdict_notes')})")
    check(rep["route"]["lanelets"] == [133, 27, 115, 21, 9232, 8, 137, 91, 103] and rep["route"]["matches_hint"], "the take built its route from /api/routing/route")
    check(all(r["spawned"] and r["encountered"] for r in ivs.values()) and rep["all_interventions_encountered"], "every intervention was spawned and encountered")
    check(ivs["ped_1"]["behaviour"] == "yielded" and ivs["ped_2"]["behaviour"] == "yielded", f"the pedestrians were yielded to ({ivs['ped_1']['behaviour']}, {ivs['ped_2']['behaviour']})")
    check(ivs["car_1"]["behaviour"] == "followed" and ivs["bus_1"]["behaviour"] == "followed", f"bus and slow car were followed ({ivs['bus_1']['behaviour']}, {ivs['car_1']['behaviour']})")
    check(ivs["parked_1"]["behaviour"] == "passed" and ivs["parked_1"]["min_gap_m"] > 1.0, "the parked car was passed beside the lane")
    pos = {n: (names.index(n) if n in names else -1) for n in ("spawned", "engaged", "arrived", "finished")}
    check(names.count("spawned") == 5 and -1 not in pos.values() and pos["spawned"] < pos["engaged"] < pos["arrived"] < pos["finished"]
          and names.count("started") == 2 and "checkpoint" in names, "events: 3 objects placed before AUTO, 2 start moving later, checkpoint, arrived, finished")
    check(all(set(e) >= {"t_wall", "t_ros", "t_take", "event"} for e in ev), "every event line has wall time, ROS time and take time")
    spawned = {e["name"]: e for e in ev if e["event"] == "spawned"}
    check(all(abs(ivs[n]["spawn_plan"]["s_ego_at_spawn"] - e["s_ego"]) < 1e-9 and abs(ivs[n]["spawn_plan"]["v_ego_at_spawn"] - e["v_ego"]) < 1e-9
              for n, e in spawned.items()) and abs(spawned["ped_1"]["s_ego"] - 38.0) > 1e-6,
          "objects are placed from the ego's ACTUAL s and speed at the trigger (not the trigger value)")
    ego_xy = {e["name"]: math.dist(e["xy"], rep["ego_trace_t_x_y_v_s_l"][0][1:3]) for e in ev if e["event"] == "spawned"}
    check(all(ego_xy[n] >= vl.APPEAR_MIN_M for n in ("bus_1", "parked_1", "car_1")), f"vehicles and the parked car appear >= 75 m from the ego ({ego_xy})")
    rem = {e["name"]: e for e in ev if e["event"] == "removed" and e["reason"] != "end of take"}
    check(all(n in rem for n in ("ped_1", "bus_1", "parked_1")), f"objects the ego left behind were removed during the take ({sorted(rem)})")
    check(w.log["count"]["car"][:1] == [0] and w.log["count"]["bus"][:1] == [0] and w.log["count"]["ped"][:1] == [0]
          and [w.log["count"][k][-1] for k in ("car", "bus", "ped")] == [10, 2, 6] and w.log["delete_all"] == 1
          and {k: v["count"] for k, v in rep["counts_restored"].items()} == {"car": 10, "bus": 2, "ped": 6},
          "clean scene: DELETE_ALL + cars/buses/pedestrians 0 at the start, 10 / 2 / 6 restored at the end")
    check(not w.objs and w.log["delete"] >= 10, "every object of the take is deleted (twice) by the end")
    check(w.mode == 1 and rep.get("left_in_stop_mode") is True, "the ego is left in STOP mode")
    caps = w.log["captions"]
    check(len(caps) > 500 and caps[0].startswith("Start: route 350 m") and any("ego yields (stopped)" in c for c in caps)
          and bool(caps)
          and any("ego follows" in c for c in caps) and caps[-1] == "Take verdict: PASS" and not any("evade" in c for c in caps)
          and not any("drove through" in c for c in caps), "captions: start, yields, follows, the verdict on its own line; never 'evades'")
    check(not any(c.startswith("Slow car pulling out ahead: passed") for c in caps)
          and any(c.startswith("Slow car pulling out ahead: left the scene") for c in caps),
          "the slow car that drove away is captioned 'left the scene', never 'passed'")
    check(rep["planner"]["backend"] == "tt" and rep["planner"]["caption_label"] == "Diffusion Planner on Tenstorrent p150a",
          "the planner label comes from the node's model.backend parameter")
    check(rep["other_objects"] == {}, "no foreign object in a clean take")
    check(all(any(c == lab for c in caps) for lab in ("Parked car beside the lane", "Bus pulling out of a side street", "Slow car pulling out ahead")),
          "objects placed before AUTO get their label when they come into view / start (not only pedestrians)")
    check(all((r["removed"] or {}).get("reason") for r in ivs.values()) and ivs["ped_2"]["removed"]["reason"] == "end of take",
          "report.json 'removed' is filled for every object, also those deleted at the end of the take")
    # -- S9: a planner that ignores pedestrians FAILs (the placement tests the planner)
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, planner="blind", assist_walkers=False)
    p1, p2 = rep["interventions"]["ped_1"], rep["interventions"]["ped_2"]
    check(code == 1 and rep["verdict"] == "FAIL" and p1["overlap_samples"] > 0 and p2["overlap_samples"] > 0,
          f"a planner that ignores pedestrians FAILs showcase_1 (ped_1 {p1['min_gap_any_m']}, ped_2 {p2['min_gap_any_m']})")
    caps = w.log["captions"]
    check(bool(caps) and any(c.startswith("Pedestrian crossing ahead: drove through it (overlap") for c in caps)
          and not any(c.startswith("Pedestrian crossing ahead: passed") for c in caps) and caps[-1] == "Take verdict: FAIL"
          and w.log["second_lines"] and "footprint overlap" in w.log["second_lines"][-1],
          "B1: after an overlap the caption says 'drove through it' (red), never a green 'passed'; the reasons on a second line")
    # -- overlap sources, each alone
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, planner="blind", assist_walkers=False, perc_drop_peds=True)
    p1 = rep["interventions"]["ped_1"]
    check(code == 1 and p1["overlap_samples_perception"] == 0 and p1["overlap_samples_commanded"] > 0 and p1["overlap_samples"] > 0
          and "ped_1" in rep["verdict_reasons"][-1], "an overlap seen only through the commanded pose (perception drops pedestrians) fails the take")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, perc_shift={0: (0.0, -2.5)})      # parked_1, added first
    pk = rep["interventions"]["parked_1"]
    check(code == 1 and pk["overlap_samples_perception"] > 0 and pk["overlap_samples_commanded"] == 0 and rep["other_objects"] == {}
          and any("parked_1" in r for r in rep["verdict_reasons"]),
          "an overlap seen only by perception (object reported 2.5 m into the lane) fails the take and is attributed to it (association)")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, foreign_car_s=140.0)
    oth = rep["other_objects"]
    check(code == 1 and len(oth) == 1 and list(oth.values())[0]["overlap_samples"] > 0 and any("footprint overlap" in r for r in rep["verdict_reasons"]),
          "an overlap with an object the take did not place (a foreign car in the lane) fails the take")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, perc_noise=1.0, perc_lag=0.6)
    check(code == 0 and rep["other_objects"] == {} and all(r["samples"] > 0 for r in rep["interventions"].values()),
          "perception 1 m off and still reporting deleted objects for 0.6 s: everything matched to its intervention, nothing 'other'")
    # -- S1: the pedestrian gave way itself (walked by rviz_assist): never 'ego yields'
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, planner="blind", walker_gives_way=True)
    pr = [e for e in ev if e["event"] == "ped_reacted"]
    p1 = rep["interventions"]["ped_1"]
    caps = w.log["captions"]
    check(pr and p1["ped_reacted"] and p1["behaviour"] in ("ped_reacted", "overlap") and not rep["showcase_ok"]
          and not any(c.startswith("Pedestrian crossing ahead: ego yields") for c in caps)
          and any("the pedestrian gave way itself" in c for c in caps),
          f"S1: a pedestrian that stops for a blind ego is recorded as ped_reacted and never captioned 'ego yields' ({p1['behaviour']}, {rep['verdict_text']})")
    check(rep["verdict"] != "PASS" or "gave way" in rep["verdict_text"], f"... and the verdict text says so ({rep['verdict_text']})")
    # -- the stationary car in the lane, planners that drive into it / stop for good
    code, rep, ev, w = take(["--scenario", "hard_blocked_lane", "--allow-hard"] + RESTORE)
    caps = w.log["captions"]
    check(code == 1 and rep["verdict"] == "FAIL" and any("footprint overlap with blocker_1" in r for r in rep["verdict_reasons"])
          and rep["interventions"]["blocker_1"]["behaviour"] == "overlap" and not any("standing in the lane: passed" in c for c in caps)
          and any("standing in the lane: drove through it" in c for c in caps), "stationary car in the lane, planner drives into it: FAIL, 'drove through it'")
    code, rep, ev, w = take(["--scenario", "hard_blocked_lane", "--allow-hard"] + RESTORE, planner="stock")
    check(code == 1 and rep["verdict"] == "FAIL" and rep["arrived"] is False and "stood still" in rep["end_reason"]
          and rep["interventions"]["blocker_1"]["overlap_samples"] == 0, "a planner that stops for it for good: FAIL, did not arrive, no overlap")
    # -- end conditions
    code, rep, ev, w = take(["--scenario", scen(timeout_s=40)] + RESTORE)
    check(code == 1 and rep["end_reason"].startswith("timeout 40 s"), f"timeout_s ends the take ({rep['end_reason']})")
    code, rep, ev, w = take(["--scenario", "showcase_1", "--first-motion-timeout", "10"] + RESTORE, never_move=True)
    check(code == 1 and rep["end_reason"].startswith("never started to move"), f"an ego that never moves ends the take ({rep['end_reason']})")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, replace_goal_at_s=150.0)
    check(code == 1 and rep["arrived"] is False and "from the scenario goal" in rep["end_reason"],
          f"S4: ARRIVED at a goal somebody else set is not an arrival ({rep['end_reason']})")
    sc_cp = scen(checkpoints=[lm.pose_on(124, lm.lanes[124].length / 2.0)])  # on another road; the fake routes start -> goal only
    code, rep, ev, w = take(["--scenario", sc_cp] + RESTORE, ignore_waypoints=True)
    check(code == 1 and "checkpoint" in rep["end_reason"], f"S4: ARRIVED without passing the checkpoint is not an arrival ({rep['end_reason']})")
    # -- S3: interventions that did not take place
    sc_far = scen(interventions=json.load(open(os.path.join(HERE, "video_scenarios", "showcase_1.json")))["interventions"] + [
        {"name": "far_1", "kind": "parked_beside", "class": "CAR", "appear": "at_start", "trigger": {"when_ego_passes_s": 310},
         "placement": {"at_s": 340, "lateral_m": 30.0}, "label": "Car far off the road"}])
    code, rep, ev, w = take(["--scenario", sc_far] + RESTORE)
    check(code == 0 and rep["verdict"] == "PASS" and not rep["showcase_ok"] and rep["verdict_text"] == "PASS (1 of 6 not encountered)"
          and w.log["captions"][-1:] == ["Take verdict: PASS (1 of 6 not encountered)"],
          f"S3: an intervention that never came near: 'PASS (1 of 6 not encountered)', never a plain PASS ({rep['verdict_text']})")
    # -- errors, aborts, other nodes
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, crash_at=30.0)
    check(code == 2 and rep["verdict"] == "ERROR" and not w.objs and w.log["count"]["car"][-1] == 10, "an exception while driving: verdict ERROR, objects deleted, counts restored")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, crash_after_arrival=True)
    check(code == 2 and rep["verdict"] == "ERROR", f"an exception after ARRIVED is still ERROR, never PASS ({rep['verdict']})")
    code, rep, ev, w = take(["--scenario", "showcase_1", "--restore-traffic", "7", "--restore-buses", "0", "--restore-pedestrians", "0"], refuse_route=True)
    check(code == 2 and rep["verdict"] == "SETUP_FAILED" and "SetRoutePoints refused" in rep["verdict_reasons"][0] and w.log["count"]["car"][-1] == 7,
          "route refused: exit 2, SETUP_FAILED report, counts still restored")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, abort_at=40.0)
    check(code == 1 and "aborted" in rep["end_reason"] and not w.objs and w.log["count"]["ped"][-1] == 6 and "aborted" in [e["event"] for e in ev],
          "SIGTERM while driving: exit 1, objects deleted, counts restored, report written")
    # N1: the scene is set before the recording starts; no wait for odometry before the initialization
    code, rep, ev, w = take(["--scenario", "showcase_1", "--wait-recording", "20"] + RESTORE, odom_after_init=True, host_ack=True)
    names = [e["event"] for e in ev]
    ix = {n: (names.index(n) if n in names else -1) for n in ("session", "at_start", "route_set", "ready", "recording", "engaged")}
    t_s = {e["event"]: e["t_wall"] for e in ev if e["event"] == "at_start"}
    last_spawn = max(i for i, n in enumerate(names) if n == "spawned" and ev[i].get("t_take") is None)
    check(code == 0 and -1 not in ix.values() and ix["route_set"] < last_spawn < ix["ready"] < ix["recording"] < ix["engaged"],
          f"N1: route set and objects placed, then report.ready, then (the recorder's) report.recording, then AUTO ({ix})")
    t0 = 1.79e9 + 1000.0                                      # the fake clock at the start of the take (FakeWorld.clock, time.time patch)
    check(t_s["at_start"] - t0 < 8.0, f"N1: no 20 s wait for odometry of an unlocalized ego (start pose set {t_s['at_start'] - t0:.1f} s into the take)")
    code, rep, ev, w = take(["--scenario", "showcase_1", "--wait-recording", "5"] + RESTORE)
    check(code == 0 and "recording_not_seen" in [e["event"] for e in ev] and any("recording" in x for x in rep.get("warnings", [])),
          "N1: without the recorder's answer the take goes on after --wait-recording and says so")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, auto_never=True)
    check(code == 2 and rep["verdict"] == "SETUP_FAILED" and w.log["captions"][-1:] == ["Take verdict: SETUP_FAILED"]
          and any("change_to_autonomous" in x for x in w.log["second_lines"]),
          "a take that never engaged shows 'Take verdict: SETUP_FAILED' with the reason on the second line")
    code, rep, ev, w = take(["--scenario", "showcase_1", "--traffic", "keep"])
    check(code == 0 and all(v == [] for v in w.log["count"].values()) and w.log["delete_all"] == 0, "--traffic keep: no count message, no DELETE_ALL")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, old_node=True)
    check(code == 0 and rep["take"]["count_subscribers"] == {"car": 1, "bus": 0, "ped": 0}
          and rep["counts_restored"]["bus"]["subscribers"] == 0, "with the current rviz_assist.py (no bus / pedestrian topics) the take works, publishing to nobody")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, external_delete_at=13.0, perc_drop_peds=True)
    p1 = rep["interventions"]["ped_1"]
    t_rm = next((e["t_take"] for e in ev if e["event"] == "removed" and e.get("name") == "ped_1"), None)
    t_ys = [e["t_take"] for e in ev if e["event"] == "yield_start" and e.get("name") == "ped_1"]
    t_ye = [e["t_take"] for e in ev if e["event"] == "yield_end" and e.get("name") == "ped_1"]
    check(code == 0 and (p1["removed"] or {}).get("reason") == "deleted by another node" and p1["overlap_samples"] == 0 and t_rm is not None
          and len(t_ys) == 1 and t_ys[0] < t_rm and len(t_ye) == 1 and t_ye[0] - t_rm <= 0.5,
          f"a pedestrian removed by another node mid-yield (perception blind to it): yield closed at the removal (start {t_ys}, removed {t_rm}, end {t_ye})")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, ghost_ped=True)
    p1 = rep["interventions"]["ped_1"]
    check(w.ghosted and p1["overlap_samples_commanded"] == 0 and p1["overlap_samples"] == 0,
          f"a walked pedestrian whose updates stop (gone silently) is not extrapolated into a false overlap (commanded overlaps {p1['overlap_samples_commanded']})")
    code, rep, ev, w = take(["--scenario", "showcase_1"] + RESTORE, assist_walkers=False)
    check(code == 0 and rep["interventions"]["ped_1"]["behaviour"] == "yielded", "without rviz_assist (no walker MODIFYs) the straight-line pedestrians work too")


def main():
    with tempfile.TemporaryDirectory(prefix="ttaw_video_test_") as tmp:
        test_geometry()
        test_projection()
        lm = test_synthetic_map(tmp)
        test_pick_route(lm)
        test_validation()
        test_placement()
        test_monitor()
        test_verdict()
        test_traffic_log()
        test_captions()
        test_rviz_config()
        test_real_map(tmp)
        test_fake_take(tmp)
        test_shell(tmp)
        test_container(tmp)
    for s in SKIPPED:
        print(f"skipped: {s}")
    if FAILED:
        print(f"test_video_scenario: {len(PASSED)} checks passed, {len(FAILED)} FAILED")
        return 1
    print(f"test_video_scenario: {len(PASSED)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
