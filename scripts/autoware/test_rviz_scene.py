#!/usr/bin/env python3
"""test_rviz_scene.py - the scene glue of rviz_assist.py (docstring item 9) run under stubbed ROS on the sample map (rviz_assist_stub.py; no ROS,
no lanelet2, no container):

  python3 -B -I scripts/autoware/test_rviz_scene.py [--map .../sample-map-planning/lanelet2_map.osm]

The map defaults to $AUTOWARE_DATA (else ~/autoware_data)/maps/sample-map-planning/lanelet2_map.osm; without it the test prints a "skipped:" line
and passes, unless AUTOWARE_DATA or --map named it (then it fails). Covers the count topics and trimming, Delete All
Objects, RViz Reset (also the reset racing a spawn), 2D Pose Estimates, the stuck rule for buses, the walking rules of the scene pedestrians, the
pedestrians in the cars' braking, failures in the scene code (the node goes on, the kind is turned off), the long-vehicle footprint rule with buses
added in RViz, options, seeding, and a dense random run that checks after every tick: never more than the targets, nothing left behind.
"""
import math
import os
import random
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rviz_assist_stub as S  # noqa: E402

MAP = sys.argv[sys.argv.index("--map") + 1] if "--map" in sys.argv else S.default_map()
if not os.path.isfile(MAP):
    if "--map" in sys.argv or os.environ.get("AUTOWARE_DATA"):                     # asked for explicitly: a missing map is an error
        print(f"test_rviz_scene: the sample map {MAP} is missing")
        sys.exit(1)
    print(f"skipped: everything (the sample map {MAP} is missing; set AUTOWARE_DATA or pass --map)")
    print("test_rviz_scene: 0 checks passed")
    sys.exit(0)
N, FAILS = [0], []
BUS_DIMS, PED_DIMS, CAR_DIMS = (10.5, 2.5, 3.5), (0.6, 0.6, 2.0), (4.0, 1.8, 2.0)


def check(ok, what):
    N[0] += 1
    if not ok:
        FAILS.append(what)
        print("FAIL " + what)


def session(argv, pose=True, ticks=0):
    ra = S.load(os.path.join(HERE, "rviz_assist.py"), MAP)
    sim = S.Sim(ra, argv)
    if pose:
        sim.pose_estimate(*S.START)
    sim.step(ticks)
    return ra, sim


def consistent(sim):
    return set(sim.world.objs) == sim.tracked()


class Watch:
    """after every tick: never more scene objects of a kind than its target; every 10 ticks: what the dummy publisher holds is what the node drives
    (objects added in RViz that the node does not drive, standing or off the lanes, are left out: `rviz` is the set of their keys)"""

    def __init__(self, sim, rviz=()):
        self.sim, self.n, self.over, self.mismatch, self.rviz = sim, 0, [], [], rviz

    def __call__(self):
        sim = self.sim
        self.n += 1
        live, t = sim.live(), sim.node.targets.target
        self.over += [(self.n, k, live[k], t[k]) for k in live if live[k] > t[k]]
        if self.n % 10 == 0:
            held, tracked = set(sim.world.objs) - set(self.rviz), sim.tracked()
            if held - tracked or tracked - set(sim.world.objs):
                self.mismatch.append((self.n, len(held - tracked), len(tracked - set(sim.world.objs))))


def scene_walkers(node):
    return [w for w in node.walkers.values() if w.kind == "scene"]


def buses(node):
    return [f for f in node.followers.values() if f.kind == "bus"]


# ---- 1. the default scene ------------------------------------------------------------------------------------------------------------------
ra, sim = session(["--seed", "3", "--ped-speed", "1.2", "--traffic", "10"])        # what run_rviz_sim.sh passes
node = sim.node
watch = Watch(sim)
sim.step(250, watch)
check(sim.live() == {"car": 10, "bus": 2, "ped": 6} and consistent(sim), f"defaults: 10 cars, 2 buses, 6 pedestrians within 25 s ({sim.live()})")
check(sim.lines("traffic 10 cars, 2 buses, 6 pedestrians (seed 3)") and sim.lines("scene pedestrians: 8 crossings at crosswalks")
      and not sim.lines("no crosswalk"), "start-up lines: the counts, 8 crossings at the crosswalks, no crosswalk warning")
check(all(abs(f.msg.shape.dimensions.x - 10.5) < 1e-9 and f.msg.classification.label == ra.ObjectClassification.BUS for f in buses(node)),
      "the buses are 10.5 m BUS objects")
check(all(w.msg.shape.type == ra.Shape.CYLINDER and w.msg.classification.label == ra.ObjectClassification.PEDESTRIAN for w in scene_walkers(node)),
      "the pedestrians are PEDESTRIAN cylinders")

# the pedestrians this node drives are obstacles for the cars, also where the perception does not report them
ag = node.all_agents()
check({w.key.hex()[:8] + "-own" for w in node.walkers.values()} <= {a.key for a in ag}, "all_agents holds every pedestrian this node drives")
f = next(f for f in node.followers.values() if f.kind == "traffic" and f.path.length - f.s > 40.0)
w = scene_walkers(node)[0]
saved = (w.x, w.y, sim.ego)
w.x, w.y, _ = f.path.point(f.s + 12.0)
sim.ego, node.perc = (0.0, 0.0, 0.0, 0.0), []                                       # no perception around the car
gap, _ = node.leader(f, node.all_agents())
check(gap is not None and gap < 12.0, f"a car brakes for a pedestrian of the scene on its lane far from the ego (gap {gap})")
w.x, w.y, sim.ego = saved

# the crossing count goes into the choice of a new pedestrian
calls = []
orig_pick = node.ped_routes.pick


def recording_pick(rng, now, ego, home, vehicles, peds, crossing_now, crossing_max, tries=20):
    calls.append((crossing_now, sum(1 for q in node.walkers.values() if q.walk == "cross"), crossing_max))
    return orig_pick(rng, now, ego, home, vehicles, peds, crossing_now, crossing_max, tries)


node.ped_routes.pick = recording_pick
for q in scene_walkers(node)[:2]:
    q.walk = "cross"
sim.count("/ttaw/pedestrians/count", 7)
sim.step(30, watch)
node.ped_routes.pick = orig_pick
check(calls and all(c[0] == c[1] for c in calls) and calls[0][0] >= 2 and calls[0][2] == 2, f"a new pedestrian knows how many cross now ({calls[:2]})")

# a scene pedestrian that makes no headway is replaced (it does not turn around); it has no 300 m limit
w = scene_walkers(node)[0]
stuck0 = node.stats.removed["ped"]["stuck"]
w.dog = types.SimpleNamespace(update=lambda x, y, t: "turn")
sim.step(1, watch)
check(w.key not in node.walkers and w.key not in sim.world.objs and node.stats.removed["ped"]["stuck"] == stuck0 + 1 and not sim.lines("turns around"),
      "a scene pedestrian without headway is replaced, not turned around")
w = scene_walkers(node)[0]
w.moved = 1000.0
sim.step(5, watch)
check(w.key in node.walkers, "a scene pedestrian is not removed after 300 m (it is not removed next to the ego for walking far)")
# at a dead end (nothing to walk on to) a scene pedestrian near the ego walks back instead of vanishing; far from it, it is replaced


def dead_end(dist, which):
    """a scene pedestrian put 3 m before the end of a road-edge piece `dist` m (about) from the ego, with nothing to walk on to"""
    for sw in node.ped_routes.sidewalks:
        for i in range(int(sw.length) - 3, 3, -1):
            x, y, _ = sw.point(float(i))
            if abs(math.hypot(x - sim.ego[0], y - sim.ego[1]) - dist) < 2.0:
                w = scene_walkers(node)[which]
                w.route, w.s, w.walk, w.deadline = sw.sub(i - 3.0, float(i)), 0.0, "walk", S.CLOCK.t + 1e6
                w.x, w.y, _ = w.route.point(0.0)
                return w
    return None


orig_next = node.ped_routes.next_route
node.ped_routes.next_route = lambda *a_, **k_: None
w = dead_end(25.0, 0)
sim.step(60, watch)
check(w is not None and w.key in node.walkers and w.route.length > 10.0, "a dead end 25 m from the ego: the pedestrian walks back, it does not vanish")
w = dead_end(60.0, 1)
end0 = node.stats.removed["ped"]["end"]
for _ in range(200):
    sim.step(1, watch)
    if w is None or w.key not in node.walkers:
        break
check(w is not None and w.key not in node.walkers and node.stats.removed["ped"]["end"] >= end0 + 1, "a dead end 60 m from the ego: replaced")
node.ped_routes.next_route = orig_next
sim.step(30, watch)
key_user = bytes([77] * 16)
sim.add(7, S.START[0] + 30.0, S.START[1], 0.0, 0.0, PED_DIMS, key_user)
sim.step(3, watch)
check(key_user in node.walkers and node.walkers[key_user].kind == "user" and sim.live()["ped"] == 7, "a pedestrian added in RViz walks and is not counted")
node.walkers[key_user].moved = 1000.0
sim.step(2, watch)
check(key_user not in node.walkers and sim.lines("walked 300 m"), "a pedestrian added in RViz still ends after 300 m")

# a bus that stands is replaced by the stuck rule like the traffic cars
b = buses(node)[0]
b.v0 = b.v = 0.0
stuck0 = node.stats.removed["bus"]["stuck"]
sim.step(int(sim.a.stuck_timeout * 10) + 15, watch)
check(b.key not in node.followers and node.stats.removed["bus"]["stuck"] == stuck0 + 1, "a standing bus is replaced after --stuck-timeout")
sim.step(60, watch)
check(sim.live()["bus"] == 2, "... and another bus comes")

# counts: lower removes the farthest at once, higher refills
sim.count("/ttaw/pedestrians/count", 2)
sim.count("/ttaw/traffic/count", 4)
check(sim.live()["ped"] == 2 and sim.live()["car"] == 4 and consistent(sim), "lower counts remove the extra objects at once")
sim.count("/ttaw/pedestrians/count", 6)
sim.count("/ttaw/traffic/count", 10)
sim.step(150, watch)
check(sim.live() == {"car": 10, "bus": 2, "ped": 6}, f"higher counts refill ({sim.live()})")

# a 2D Pose Estimate on a bus and on a pedestrian: they are replaced (tables and dummy publisher)
b = buses(node)[0]
bx, by, _, byaw = b.path.pose_at(b.s)
ego0 = node.stats.removed["bus"]["ego"]
sim.pose_estimate(bx, by, byaw)
sim.step(8, watch)
check(b.key not in node.followers and b.key not in sim.world.objs and node.stats.removed["bus"]["ego"] > ego0 and consistent(sim),
      "the bus where the ego is put down is replaced (removed from the tables and the dummy publisher)")
w = scene_walkers(node)[0]
pego0 = node.stats.removed["ped"]["ego"]
sim.pose_estimate(w.x + 3.0, w.y, 0.0)
sim.step(8, watch)
check(w.key not in node.walkers and w.key not in sim.world.objs and node.stats.removed["ped"]["ego"] > pego0 and consistent(sim),
      "the pedestrian where the ego is put down is replaced")
sim.pose_estimate(*S.START)
sim.step(100, watch)

# trim after the 2D Pose Estimate that ends a parking reset (never more than the target, whatever changed the remembered numbers)
sim.reset()
sim.step(5, watch)
check(sim.live() == {"car": 0, "bus": 0, "ped": 0} and node.targets.pending and not sim.world.objs, "reset: everything removed, waiting for a pose")
sim.count("/ttaw/pedestrians/count", 6)                                             # sent while parked: they come at once (and are remembered)
sim.step(150, watch)
check(sim.live()["ped"] == 6, "a count sent while parked takes effect at once")
node.targets.restore["ped"] = 2
sim.pose_estimate(*S.START)
check(sim.live()["ped"] == 2, "the 2D Pose Estimate trims to the remembered target")
sim.step(150, watch)
check(sim.live() == {"car": 10, "bus": 2, "ped": 2} and consistent(sim), f"after the pose: the remembered numbers ({sim.live()})")

# Delete All Objects: all three stay away, also after a 2D Pose Estimate; the log tells how to bring them back
sim.delete_all()
sim.step(100, watch)
check(sim.live() == {"car": 0, "bus": 0, "ped": 0} and not sim.world.objs and sim.lines("buses and pedestrians stay away too"), "Delete All Objects")
sim.pose_estimate(*S.START)
sim.step(50, watch)
check(sim.live() == {"car": 0, "bus": 0, "ped": 0}, "a 2D Pose Estimate after Delete All does not bring them back")
check(not watch.over and not watch.mismatch and sim.world.modify_unknown == 0,
      f"never more than the target, nothing left behind ({len(watch.over)} over, {len(watch.mismatch)} mismatches, {sim.world.modify_unknown} MODIFY of unknown ids)")

# ---- 2. the reset racing a spawn: no object may slip in between the DELETE_ALL and its echo ----------------------------------------------------
ra, sim = session(["--seed", "4"], ticks=250)
node = sim.node
with node.lock:
    gone_key = next(k for k, q in node.followers.items() if q.kind == "traffic")
    node.followers.pop(gone_key)                                                    # a car just ended: the next tick wants a new one
sim.world.objs.pop(gone_key, None)
spawned = []


zero_in_hold = []


def tick_in_between():                                                              # the 10 Hz loop runs before the DELETE_ALL echo arrives
    node.t_spawn = 0.0
    spawned.append(node.spawn_traffic())
    spawned.append(node.spawn_pedestrian(S.CLOCK.t, 6))
    zero_in_hold.append(dict(node.targets.target))
    node.tick()
    S.BUS.deliver()


S.CLOCK.on_sleep = tick_in_between
sim.reset()
S.CLOCK.on_sleep = S.BUS.deliver
check(spawned[:2] == [False, False] and not sim.world.objs and not sim.tracked(),
      f"a reset: no car and no pedestrian is added between the DELETE_ALL and its echo (no ghost) ({spawned})")
check(zero_in_hold and zero_in_hold[0] == {"car": 0, "bus": 0, "ped": 0}, f"a reset: the targets are 0 before the DELETE_ALL goes out ({zero_in_hold[:1]})")
check(sim.world.modify_unknown == 0, "a reset: no pose update is sent after the DELETE_ALL either (the dummy publisher gets no MODIFY for a deleted object)")
sim.pose_estimate(*S.START)
sim.step(250)
check(sim.live() == {"car": 10, "bus": 2, "ped": 6} and consistent(sim), "and the next 2D Pose Estimate brings the scene back")
held, sleeps = [], [0]


def late_echo():                                                                    # the echo of the DELETE_ALL comes only after 0.8 s
    sleeps[0] += 1
    held.append(node.spawn_hold)
    if S.CLOCK.t - t_reset >= 0.8:
        S.BUS.deliver()


t_reset = S.CLOCK.t
S.CLOCK.on_sleep = late_echo
sim.reset()
S.CLOCK.on_sleep = S.BUS.deliver
check(all(held) and sleeps[0] > 1 and not sim.tracked() and not node.spawn_hold, f"a late echo: the reset holds every new object until it has seen it "
      f"({sleeps[0]} waits)")

# the DELETE_ALL of a reset cannot be sent (rclpy failing at shutdown, say): the hold is released, the 10 Hz loop goes on
sim.pose_estimate(*S.START)
sim.step(250)
orig_publish, raised = node.pub.publish, []


def publish_fails_once(m):
    if m.action == ra.SimulatedObject.DELETE_ALL and not raised:
        raised.append(1)
        raise RuntimeError("synthetic publish failure")
    orig_publish(m)


node.pub.publish = publish_fails_once
try:
    sim.reset()                                                                     # reset_worker logs "reset failed" in the node
    reset_raised = False
except RuntimeError:
    reset_raised = True
node.pub.publish = orig_publish
before = {k: f.s for k, f in node.followers.items()}
sim.step(50)
moved = sum(1 for k, f in node.followers.items() if k in before and f.s > before[k] + 1.0)
check(reset_raised and not node.spawn_hold and moved >= len(before) // 2 > 0,
      f"the reset's DELETE_ALL cannot be sent: the hold is released and the vehicles move on ({moved} of {len(before)} moved in 5 s)")
sim.pose_estimate(*S.START)
sim.step(150)
check(sim.live() == {"car": 10, "bus": 2, "ped": 6} and consistent(sim), "... and a 2D Pose Estimate brings the scene back to its numbers")

# ---- 3. failures in the scene code: the node goes on, the failing kind is turned off -------------------------------------------------------------


def boom(*_a, **_k):
    raise ValueError("synthetic failure")


ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
node.ped_routes.pick = boom
sim.count("/ttaw/pedestrians/count", 7)
try:
    sim.step(30)
    survived = True
except Exception:
    survived = False
check(survived and "ped" in node.targets.disabled and sim.live()["ped"] == 0 and sim.live()["bus"] == 2 and sim.live()["car"] == 10 and consistent(sim),
      "adding a pedestrian fails: the node goes on, the pedestrians are off and removed, cars and buses go on")
err = sim.lines("adding a pedestrian failed", "E")
check(len(err) == 1 and "Traceback" in err[0] and "synthetic failure" in err[0] and sim.lines("turned off for good", "E"), "one ERROR line with the traceback")
sim.count("/ttaw/pedestrians/count", 6)
sim.reset()
sim.pose_estimate(*S.START)
sim.step(200)
check(sim.live()["ped"] == 0 and sim.lines("/ttaw/pedestrians/count ignored") and sim.live()["car"] == 10, "turned off for good: not back by the topic or a reset")
check(sim.lines("or turned off after a failure"), "the refused topic says the pedestrians may have been turned off after a failure")

for stop in (KeyboardInterrupt, SystemExit):                                       # Ctrl-C, docker stop: these must reach main(), not be swallowed
    ra, sim = session(["--seed", "5"], ticks=250)
    node = sim.node

    def interrupt(*_a, stop=stop, **_k):
        raise stop()
    node.ped_routes.pick = interrupt
    sim.count("/ttaw/pedestrians/count", 7)
    try:
        sim.step(30)
        passed_through = False
    except stop:
        passed_through = True
    check(passed_through and "ped" not in node.targets.disabled and not sim.lines("failed", "E"),
          f"{stop.__name__} inside the scene code is not caught (the node stops as asked)")

ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
node.rng_bus.choice = boom                                                          # only the buses' spawning fails
sim.count("/ttaw/buses/count", 3)
sim.step(40)
check("bus" in node.targets.disabled and sim.live()["bus"] == 0 and sim.live()["car"] == 10 and sim.live()["ped"] == 6 and consistent(sim),
      "adding a bus fails: buses off, cars and pedestrians go on")

ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
orig_follow = ra.ss.follow
ra.ss.follow = boom                                                                 # every scene pedestrian fails at its next step
sim.step(5)
check(6 <= node.stats.removed["ped"]["failed"] < 20 and "ped" not in node.targets.disabled and sim.live()["ped"] < 6,
      "single pedestrians failing are replaced; a few failures do not turn the scene pedestrians off")
sim.step(400)
ra.ss.follow = orig_follow
err = sim.lines("moving a scene pedestrian failed", "E")
check("ped" in node.targets.disabled and len(err) == 1 and "Traceback" in err[0] and len(sim.lines("turned off for good", "E")) == 1 and consistent(sim),
      f"pedestrians failing one by one: one traceback, and 20 failures within 10 min turn them off, once ({node.stats.removed['ped']['failed']} failed)")
check(node.stats.removed["ped"]["failed"] == 20 and sim.live() == {"car": 10, "bus": 2, "ped": 0}, "... at the 20th; then no pedestrian is left or added")
ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
node.ped_routes.next_route = boom                                                   # fails only at the end of a route (about 10 a minute)
t_off = None
for i in range(1800):
    sim.step()
    if "ped" in node.targets.disabled:
        t_off = (i + 1) / 10.0
        break
check(t_off is not None and len(sim.lines("moving a scene pedestrian failed", "E")) == 1,
      f"a failure at the end of each route (the slow kind): logged once, the pedestrians are off within 3 min ({t_off} s; "
      f"20 in 60 s would never trip)")

ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
orig_items = node.scene_items
node.scene_items = lambda kind: boom() if kind == "ped" else orig_items(kind)
sim.count("/ttaw/pedestrians/count", 2)                                             # trim fails
sim.count("/ttaw/traffic/count", 4)
node.scene_items = orig_items
check("ped" in node.targets.disabled and sim.live()["car"] == 4 and sim.lines("removing pedestrians above the target failed", "E"),
      "trimming fails: the pedestrians are off, the traffic count still works")
node.scene_items = lambda kind: boom() if kind == "car" else orig_items(kind)
sim.count("/ttaw/traffic/count", 2)
node.scene_items = orig_items
check("car" not in node.targets.disabled and sim.lines("removing cars above the target failed", "E"), "trimming the cars fails: logged, the cars stay on")

ra, sim = session(["--seed", "5", "--stats-every", "0.05"], ticks=250)
node = sim.node
orig_near = ra.ss.near_keys
ra.ss.near_keys = boom
cars_near = sum(1 for q in node.followers.values() if q.kind == "traffic")
b = buses(node)[0]
bx, by, _, byaw = b.path.pose_at(b.s)
sim.pose_estimate(bx, by, byaw)
sim.step(8)
ra.ss.near_keys = orig_near
check({"bus", "ped"} <= node.targets.disabled and sim.lines("replacing the buses and pedestrians near the ego failed", "E") and consistent(sim),
      "replacing near the ego fails: buses and pedestrians off, the node goes on")
node.stats.line = boom
sim.step(40)
check(len(sim.lines("the scene summary line failed", "E")) == 1 and sim.live()["car"] == 10, "the summary line fails: logged once, nothing else changes")

# a failure in the old parts of the 10 Hz loop (the car following, the car spawning): logged once per place, the loop goes on
# one vehicle whose step raises (leader() for that vehicle only): it is removed, every other vehicle goes on, the summary line still comes
ra, sim = session(["--seed", "5", "--stats-every", "0.1"], ticks=250)
node = sim.node
orig_leader = node.leader
bad = list(node.followers)[3]                                                      # the 4th in the table: those after it must not be stuck
node.leader = lambda f, agents: boom() if f.key == bad else orig_leader(f, agents)
before = {k: f.s for k, f in node.followers.items() if k != bad}
summaries0 = len(sim.lines("scene after"))
try:
    sim.step(30)
    survived = True
except Exception:
    survived = False
moved = sum(1 for k, f in node.followers.items() if k in before and f.s > before[k] + 1.0)
err = sim.lines("the 10 Hz loop failed in", "E")
check(survived and bad not in node.followers and bad not in sim.world.objs and consistent(sim) and moved >= len(before) - 2
      and node.stats.removed["car"]["failed"] + node.stats.removed["bus"]["failed"] == 1,
      f"leader() raising for one vehicle: that one is removed (DELETE sent), the others move on ({moved} of {len(before)} moved in 3 s)")
sim.step(70)
check(len(err) == 1 and "Traceback" in err[0] and "synthetic failure" in err[0] and "ValueError" in err[0] and len(sim.lines("scene after")) > summaries0
      and sim.lines("10 Hz loop failures so far: 1"), "... one ERROR line with the traceback; the summary line still comes and counts the failure")
node.leader = orig_leader
sim.step(60)
check(sim.live()["car"] == 10 and sim.live()["bus"] == 2, "... and the scene refills")

# leader() raising for every vehicle: each one is removed at its failing step (no ghost driving straight on), one ERROR line in all
node.leader = boom
sim.step(30)
node.leader = orig_leader
check(len(sim.lines("the 10 Hz loop failed in", "E")) == 1 and consistent(sim) and not sim.world.modify_unknown,
      f"leader() raising for every vehicle: they are removed, nothing is left driving unseen, still one ERROR line ({node.tick_failures} failures)")
sim.step(150)
check(sim.live()["car"] == 10 and sim.live()["bus"] == 2, "... and once it works again the scene refills")
orig_spawn = node.spawn_traffic
node.spawn_traffic = lambda kind="car": boom() if kind == "car" else orig_spawn(kind)
sim.count("/ttaw/traffic/count", 11)
sim.step(30)
node.spawn_traffic = orig_spawn
check(len(sim.lines("the 10 Hz loop failed in", "E")) == 2 and sim.live()["car"] == 10, "the car spawning raising: logged once for that place, nothing else")

# a failure early in every tick (all_agents): the summary line is never reached, so a WARN every 5 minutes carries the count
ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
node.all_agents = boom
sim.step(7300)                                                                     # 12 min 10 s
warns = sim.lines("the 10 Hz loop has failed", "W")
n_warned = [int(w.split("failed ")[1].split(" times")[0]) for w in warns]
check(len(sim.lines("the 10 Hz loop failed in", "E")) == 1 and len(warns) == 2 and 2990 <= n_warned[0] <= 3010 and 5990 <= n_warned[1] <= 6010 and "tick_body:" in warns[-1]
      and "ValueError" in warns[-1] and node.tick_failures == 7300, f"every tick failing: one ERROR, a WARN every 5 minutes with the count and the place "
      f"({warns})")

# the same place, another exception type: shown once more (the place alone would hide it)
ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
calls = [0]


def value_then_key(*_a, **_k):
    calls[0] += 1
    raise ValueError("first") if calls[0] == 1 else KeyError("second")


node.all_agents = value_then_key
sim.step(20)
err = sim.lines("the 10 Hz loop failed in", "E")
check(len(err) == 2 and "ValueError" in err[0] and "KeyError" in err[1], "a second exception type at the same place gets its own ERROR line")

# reset_end raising: the hold is released all the same (else nothing would move again)
ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
node.targets.reset_end = boom
try:
    sim.reset()
except ValueError:
    pass
check(not node.spawn_hold, "reset_end raising: the reset still releases the hold")

# a disable() racing with a reset can leave a target for a moment: tick_scene adds nothing of a disabled kind
ra, sim = session(["--seed", "5"], ticks=250)
node = sim.node
node.targets.disable("bus")
with node.lock:
    gone = [k for k, q in node.followers.items() if q.kind == "bus"]
for k in gone:
    node.followers.pop(k)
    sim.world.objs.pop(k, None)
node.targets.target["bus"] = 2                                                    # what the race leaves behind
sim.step(60)
check(sim.live()["bus"] == 0, "a disabled kind is not added even if its target is not 0 for a moment")

# ---- 4. the long-vehicle footprint rule and buses added in RViz --------------------------------------------------------------------------------


def lane_pose(sim, ll, frac):
    p = sim.ra.Path(sim.node.lanes.centre(ll))
    return p.pose_at(p.length * frac)


def rviz_buses(seed, ticks):
    """4 buses added in RViz at 5 m/s on random lanes 40 m or more from the start, the default scene around them -> longest standstill per bus [s]"""
    ra, sim = session(["--seed", str(seed)], ticks=50)
    rng, keys = random.Random(1), []
    while len(keys) < 4:
        ll = rng.choice(sim.node.lanes.roads)
        if ra.Path(sim.node.lanes.centre(ll)).length < 10.0:
            continue
        x, y, _, yaw = lane_pose(sim, ll, 0.5)
        if math.hypot(x - S.START[0], y - S.START[1]) < 40.0:
            continue
        keys.append(bytes([len(keys) + 1] * 16))
        sim.add(3, x, y, yaw, 5.0, BUS_DIMS, keys[-1])
    stand, worst = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
    for _ in range(ticks):
        sim.step()
        for k in keys:
            q = sim.node.followers.get(k)
            stand[k] = stand[k] + 1 if q is not None and q.v < 0.2 else 0
            worst[k] = max(worst[k], stand[k])
    return [round(worst[k] / 10.0) for k in keys], sim


worst, sim = rviz_buses(5, 2400)
check(max(worst) < 30, f"4 buses added in RViz, 4 min with the scene: none stands for long (longest standstill per bus {worst} s)")

# two buses added in RViz on the merging lanelets 35 and 31 (the review's case: both held for good by the first version of the footprint rule)


def merging_rviz_buses(long_body):
    ra, sim = session(["--seed", "6", "--buses", "0", "--pedestrians", "0", "--traffic", "0"], ticks=20)
    ra.LONG_BODY = long_body
    node = sim.node
    byid = {ll.id: ll for ll in node.lanes.roads}
    pa, pb = ra.Path(node.lanes.centre(byid[35])), ra.Path(node.lanes.centre(byid[31]))
    body = lambda p, s_: ra.rect(*(lambda q: (q[0], q[1], q[3]))(p.pose_at(s_)), 5.25, 5.25, 1.25)  # noqa: E731
    da, db = next((da, db) for da in range(4, 40) for db in range(4, 40) if abs(da - db) <= 3 and pa.length >= da and pb.length >= db
                  and 0.5 < ra.sat_gap(body(pa, pa.length - da), body(pb, pb.length - db)) < 2.0)       # side by side, 0.5 to 2 m apart
    keys = [bytes([31] * 16), bytes([32] * 16)]
    for p, d, k in ((pa, da, keys[0]), (pb, db, keys[1])):
        x, y, _, h = p.pose_at(p.length - d)
        sim.add(3, x, y, h, 4.0, BUS_DIMS, k)
    stand, worst = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
    for _ in range(600):
        sim.step()
        for k in keys:
            q = node.followers.get(k)
            stand[k] = stand[k] + 1 if q is not None and q.v < 0.2 else 0
            worst[k] = max(worst[k], stand[k])
    return [v / 10.0 for v in worst.values()]


merge_rule, merge_plain = merging_rviz_buses(6.0), merging_rviz_buses(1e9)
check(merge_rule == merge_plain and max(merge_rule) < 30, f"two buses added in RViz side by side on merging lanelets 35 and 31: not held, the same "
      f"as without the footprint rule (longest standstill {merge_rule} s)")


# the footprint rule itself: a scene vehicle yields to a long body only when that body's centre is ahead; vehicles added in RViz never
def footprint_case(kind, ahead, v=3.0, oncoming=False):
    """f (a bus of `kind`) at the start of a turn; a long body beside it, moving at v (along f's heading, or against it when oncoming), whose
    side f's footprint 1.5 m ahead would come within 0.3 m of, its centre ahead of f's centre or behind it -> (leader with the rule, without)"""
    ra, sim = session(["--seed", "6", "--buses", "0", "--pedestrians", "0", "--traffic", "0"], pose=False)
    node = sim.node
    m = ra.SimulatedObject()
    m.shape.dimensions.x, m.shape.dimensions.y, m.shape.dimensions.z = BUS_DIMS
    for ll in node.lanes.roads:
        pts = node.lanes.centre(ll)
        path = ra.Path(pts)
        if path.length < 8.0 or abs(ra.wrap(path.pose_at(path.length - 1.0)[3] - path.pose_at(1.0)[3])) < 1.2:
            continue
        f = ra.Follower(b"f" * 16, kind, m, node.lanes.chain(ll, ra.project(pts, pts[0][0], pts[0][1]), 100.0), 4.0, 4.0, S.CLOCK.t)
        f.s = 1.0
        px, py, _, h = f.path.pose_at(f.s)
        body = [ra.rect(*(lambda p: (p[0], p[1], p[3]))(f.path.pose_at(s_)), 5.25, 5.25, 1.25) for s_ in (f.s, f.s + max(1.5, f.v))]
        for dx in ([1.0, 2.0, 3.0, 4.0, 5.0] if ahead else [-1.0, -2.0, -3.0, -4.0, -5.0]):
            for dy in [sg * (2.6 + 0.2 * i) for i in range(12) for sg in (1.0, -1.0)]:
                for dyaw in [0.1 * i for i in range(-10, 11)]:
                    x, y = px + dx * math.cos(h) - dy * math.sin(h), py + dx * math.sin(h) + dy * math.cos(h)
                    other = ra.Agent("other", x, y, h + dyaw + (math.pi if oncoming else 0.0), 10.5, 2.5, v, ra.ObjectClassification.BUS)
                    orect = ra.rect(x, y, other.yaw, 5.25, 5.25, 1.25)
                    g_ahead, g_now = ra.sat_gap(body[1], orect), ra.sat_gap(body[0], orect)
                    if 0.0 < g_ahead < 0.3 and g_ahead < g_now - 1e-3:
                        with_rule = node.leader(f, [other])
                        ra.LONG_BODY = 1e9
                        plain = node.leader(f, [other])
                        ra.LONG_BODY = 6.0
                        return with_rule, plain
    return None


ahead, behind, user = footprint_case("bus", True), footprint_case("bus", False), footprint_case("user", True)
standing, oncoming = footprint_case("bus", False, v=0.0), footprint_case("bus", False, oncoming=True)
check(ahead is not None and ahead[0] == (0.0, 0.0) and ahead[1] != (0.0, 0.0), f"a scene bus stops for a long body ahead whose side its footprint would touch {ahead}")
check(behind is not None and behind[0] == behind[1], f"... but not for one behind its centre moving its way: of two, one goes on {behind}")
check(standing is not None and standing[0] == (0.0, 0.0) and oncoming is not None and oncoming[0] == (0.0, 0.0),
      f"... and for one behind that stands or comes the other way, it stops {standing} {oncoming}")
check(user is not None and user[0] == user[1], f"a bus added in RViz is never held by the footprint rule {user}")

# a bus added in RViz that swings past a standing ego in a turn (the review's case): the footprint rule has no part in what it does


def swing(long_body):
    ra, sim = session(["--seed", "7", "--buses", "0", "--pedestrians", "0", "--traffic", "0"], ticks=20)
    ra.LONG_BODY = long_body
    node = sim.node
    best = None
    for ll in node.lanes.roads:
        pts = node.lanes.centre(ll)
        path = ra.Path(pts)
        if path.length < 8.0 or abs(ra.wrap(path.pose_at(path.length - 1.0)[3] - path.pose_at(1.0)[3])) < 1.2:
            continue                                                                # a turn of 70 degrees or more
        x, y, _, h = path.pose_at(path.length / 2.0)
        side = 1.0 if ra.wrap(path.pose_at(path.length - 1.0)[3] - path.pose_at(1.0)[3]) > 0 else -1.0   # the inside of the turn
        run = node.lanes.chain(ll, ra.project(pts, *path.pose_at(0.5)[:2]), 120.0)
        sweep = [ra.rect(*(lambda p: (p[0], p[1], p[3]))(run.pose_at(i * 0.5)), 5.25, 5.25, 1.25) for i in range(int(min(run.length, 60.0) / 0.5))]
        for off in [2.6 + 0.05 * i for i in range(60)]:
            ex, ey = x - side * off * math.sin(h), y + side * off * math.cos(h)
            g = min(ra.sat_gap(r, ra.rect(ex, ey, h, 2.445, 2.445, 0.95)) for r in sweep)
            if 0.1 < g < 0.25:
                best = (ll, ex, ey, h, g)
                break
        if best:
            break
    if best is None:
        return None
    ll, ex, ey, eh, g = best
    c = (ra.EGO_FRONT - ra.EGO_REAR) / 2.0
    sim.pose_estimate(ex - c * math.cos(eh), ey - c * math.sin(eh), eh)            # base_link such that the ego body is centred at (ex, ey)
    sim.step(10)
    px, py, _, ph = lane_pose(sim, ll, 0.15)                                        # on the turn lanelet, before the apex
    key = bytes([50] * 16)
    sim.add(3, px, py, ph, 5.0, BUS_DIMS, key)
    stand, worst, track = 0, 0, []
    for _ in range(400):
        sim.step()
        q = node.followers.get(key)
        if q is None:
            break
        stand = stand + 1 if q.v < 0.2 else 0
        worst = max(worst, stand)
        track.append(round(q.s, 6))
    return ll.id, g, worst / 10.0, track


with_rule, without = swing(6.0), swing(1e9)
check(with_rule is not None and with_rule == without and with_rule[2] < 3.0, f"a bus added in RViz swinging past a standing ego (body gap "
      f"{with_rule[1]:.2f} m in the turn of lanelet {with_rule[0]}) drives on, exactly as without the footprint rule (longest standstill {with_rule[2]} s)")

# ---- 5. options ----------------------------------------------------------------------------------------------------------------------------------
ra, sim = session(["--traffic", "4", "--seed", "1", "--pcd-relay", "0", "--map-relay", "0"], ticks=250)          # run_obstacle_scenes.sh
check(sim.live() == {"car": 4, "bus": 0, "ped": 0} and sim.lines("traffic 4 cars, 0 buses, 0 pedestrians (seed 1; --map-relay 0 --pcd-relay 0 (headless"),
      "the Phase 2 traffic scene's command line: cars only, said in the start-up line")
headless_log = [t for _, _, t in sim.node.get_logger().lines]                       # read by the demo video tooling's parser below
ra, sim = session(["--seed", "3", "--no-cars"], ticks=200)
sim.count("/ttaw/buses/count", 3)
sim.step(50)
check(sim.live() == {"car": 0, "bus": 0, "ped": 6} and sim.lines("/ttaw/buses/count ignored"), "--no-cars: no cars, no buses, their topic refused")
ra, sim = session(["--seed", "3", "--no-ped-avoid"], ticks=200)
check(sim.node.ped_routes is None and sim.live() == {"car": 10, "bus": 2, "ped": 0}, "--no-ped-avoid: no scene pedestrians")
ra, sim = session(["--seed", "3", "--scene", "light"], ticks=250)
check(sim.live() == {"car": 5, "bus": 1, "ped": 3}, "--scene light: 5 cars, 1 bus, 3 pedestrians")
ra, sim = session(["--seed", "3", "--reset-ego", "start"], ticks=250)
sim.node.reset_lock.acquire()
sim.node.reset_objects()
sim.node.reset_lock.release()
check(not sim.node.targets.pending and not sim.node.spawn_hold, "--reset-ego start: the targets are back right after the reset")
sim.step(250)
check(sim.live() == {"car": 10, "bus": 2, "ped": 6} and consistent(sim), "... and the scene refills")
old_sub = S.Lanelet.__init__


def no_subtype(self, *a, **k):
    old_sub(self, *a, **k)
    self.attributes.pop("subtype", None)


S._MAPS.clear()
S.Lanelet.__init__ = no_subtype
try:
    ra, sim = session(["--seed", "3"], ticks=0)
    check(sim.lines("no crosswalk (the subtype of", "W"), "unreadable lanelet subtypes: a WARN line says why there are no crosswalk crossings")
finally:
    S.Lanelet.__init__ = old_sub
    S._MAPS.clear()


# ---- the log lines the demo video tooling reads back (video_lib.parse_traffic_log restores the counts after a take) ----------------------------
if os.path.isfile(os.path.join(HERE, "video_lib.py")):
    import video_lib  # noqa: E402
    got = video_lib.parse_traffic_log(headless_log)
    check((got["car"], got["bus"], got["ped"], got["node"]) == (4, 0, 0, "scene"), f"video_lib reads the headless start-up line ({got})")
    ra, sim = session(["--seed", "3"], ticks=250)
    sim.count("/ttaw/buses/count", 3)
    sim.count("/ttaw/pedestrians/count", 4)
    sim.step(100)
    got = video_lib.parse_traffic_log([t for _, _, t in sim.node.get_logger().lines])
    check((got["car"], got["bus"], got["ped"], got["node"]) == (10, 3, 4, "scene"), f"video_lib reads the counts from this node's log ({got})")
    sim.delete_all()
    got = video_lib.parse_traffic_log([t for _, _, t in sim.node.get_logger().lines])
    check((got["car"], got["bus"], got["ped"]) == (0, 0, 0), f"... and Delete All Objects ({got})")
    sim.count("/ttaw/traffic/count", 10)
    sim.count("/ttaw/buses/count", 2)
    sim.count("/ttaw/pedestrians/count", 6)
    sim.reset()
    sim.pose_estimate(*S.START)
    sim.step(30)
    got = video_lib.parse_traffic_log([t for _, _, t in sim.node.get_logger().lines])
    check((got["car"], got["bus"], got["ped"]) == (10, 2, 6), f"... and a reset with the 2D Pose Estimate after it ({got})")
else:
    print("test_rviz_scene: video_lib.py not found next to this test: the log contract with the demo video tooling is not checked")

# ---- 6. seeding and a dense random run through the real glue ----------------------------------------------------------------------------------
def stream(seed):
    ra, sim = session(["--seed", str(seed)], pose=True)
    S.BUS.record = True
    sim.step(300)
    S.BUS.record = False
    return [m for t, m in S.BUS.log if t == S.TOPIC]


check(stream(11) == stream(11) and stream(11) != stream(12), "the same --seed gives the same scene, another seed another one")

ra, sim = session(["--seed", "9"], ticks=100)
node = sim.node
added = set()
watch = Watch(sim, added)
rng = random.Random(9)
for i in range(3000):
    if i % 25 == 0:
        ev = rng.random()
        if ev < 0.1:
            sim.delete_all()
        elif ev < 0.2:
            sim.reset()
        elif ev < 0.45:
            ll = rng.choice(node.lanes.roads)
            sim.pose_estimate(*(lambda p: (p[0], p[1], p[3]))(lane_pose(sim, ll, rng.random())))
        elif ev < 0.8:
            sim.count(rng.choice(("/ttaw/traffic/count", "/ttaw/buses/count", "/ttaw/pedestrians/count")), rng.choice((0, 1, 2, 6, 10, 500)))
        elif ev < 0.9:
            key = bytes(rng.getrandbits(8) for _ in range(16))
            added.add(key)
            sim.add(rng.choice((1, 3, 7)), S.START[0] + rng.uniform(-60, 60), S.START[1] + rng.uniform(-60, 60), rng.uniform(-3, 3),
                    rng.choice((0.0, 3.0)), rng.choice((CAR_DIMS, BUS_DIMS, PED_DIMS)), key)
    sim.step(1, watch)
sizes = (len(node.followers), len(node.walkers), len(node.spawned), len(node.hits), len(node.ped_routes.last_cross))
check(not watch.over and not watch.mismatch and not sim.lines("failed", "E"),
      f"3000 ticks with an event every 2.5 s (Delete All, resets, poses, counts up to 500, RViz objects): never over a target, nothing left behind, "
      f"no error ({len(watch.over)} over, {len(watch.mismatch)} mismatches)")
check(sizes[0] <= 100 + 20 + 40 and sizes[1] <= 50 + 40 and sizes[2] <= 500 and sizes[4] <= 8, f"tables bounded (followers, walkers, id ring, hits, crossings: {sizes})")

print(f"test_rviz_scene: {N[0] - len(FAILS)} checks passed" + (f", {len(FAILS)} FAILED" if FAILS else ""))
sys.exit(1 if FAILS else 0)
