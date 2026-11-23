#!/usr/bin/env python3
"""test_ped_walk.py - unit and kinematic simulation tests of ped_walk.py (pure Python, no ROS): python3 scripts/autoware/test_ped_walk.py"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ped_walk as pw  # noqa: E402

R = 0.3                      # pedestrian radius
V = 1.2                      # walking speed
DT = 0.1                     # the rviz_assist tick


def walk(start, goal_yaw, obstacles, seconds=60.0, until=None, r=R, watchdog=False):
    """simulate one pedestrian like rviz_assist.tick_walkers; returns dict(min_margin, waited, flips, end, t_end, path, turns, gave_up)
    watchdog=True: the stuck rule of the node (turn the goal heading around, give up after 3 turns)"""
    x, y = start
    side = None
    t = 0.0
    min_m, waited, flips, last_side = math.inf, 0, 0, None
    path = [(x, y)]
    dog = pw.Watchdog(x, y, 0.0)
    turns, gave_up = 0, False
    while t < seconds:
        yaw, side = pw.ped_heading(x, y, goal_yaw, r, obstacles, side, step=V * DT)
        if side is not None and last_side is not None and side != last_side:
            flips += 1
        if side is not None:
            last_side = side
        if yaw is None:
            waited += 1
        else:
            x += V * DT * math.cos(yaw)
            y += V * DT * math.sin(yaw)
        m, _ = pw.margin(x, y, r, obstacles)
        min_m = min(min_m, m)
        path.append((x, y))
        t += DT
        if watchdog:
            verdict = dog.update(x, y, t)
            if verdict == "turn":
                goal_yaw += math.pi
                side = None
                turns += 1
            elif verdict == "give_up":
                gave_up = True
                break
        if until is not None and until(x, y):
            break
    return dict(min_margin=min_m, waited=waited, flips=flips, end=(x, y), t_end=t, path=path, turns=turns, gave_up=gave_up)


def beyond(goal_yaw, origin, dist):
    """predicate: the point is at least dist along goal_yaw from origin"""
    c, s = math.cos(goal_yaw), math.sin(goal_yaw)
    return lambda x, y: (x - origin[0]) * c + (y - origin[1]) * s >= dist


CAR = (0.0, 0.0, 0.0, 4.5, 1.9)            # x, y, yaw, length, width
EGO = (0.0, 0.0, 0.0, 4.89, 1.9)
BUS = (0.0, 0.0, 0.0, 12.0, 2.5)


class Rules(unittest.TestCase):
    def test_rect_dist(self):
        ob = (10.0, 5.0, math.pi / 2, 4.0, 2.0)   # rotated: occupies x 9..11, y 3..7
        self.assertAlmostEqual(pw.rect_dist(10.0, 5.0, ob), -1.0)      # inside: minus the depth to the nearest side
        self.assertAlmostEqual(pw.rect_dist(12.0, 5.0, ob), 1.0)
        self.assertAlmostEqual(pw.rect_dist(10.0, 9.0, ob), 2.0)
        self.assertAlmostEqual(pw.rect_dist(12.0, 9.0, ob), math.hypot(1.0, 2.0))

    def test_no_obstacle_keeps_goal(self):
        self.assertEqual(pw.ped_heading(0, 0, 0.7, R, [], None), (0.7, None))

    def test_far_obstacle_keeps_goal(self):
        self.assertEqual(pw.ped_heading(-30.0, 0.0, 0.0, R, [CAR], None), (0.0, None))

    def test_parallel_beside_car_is_not_deflected(self):
        # walking along the side of a parked car 1.5 m away: not getting closer, no deflection
        yaw, side = pw.ped_heading(-8.0, 2.4, 0.0, R, [CAR], None)
        self.assertEqual((yaw, side), (0.0, None))

    def test_moving_away_is_free(self):
        # next to a car and walking away from it
        yaw, side = pw.ped_heading(0.0, 1.3, math.pi / 2, R, [CAR], None)
        self.assertEqual((yaw, side), (math.pi / 2, None))


class Simulation(unittest.TestCase):
    def check_around(self, start, goal_yaw, obstacles, dist, seconds=60.0, label=""):
        res = walk(start, goal_yaw, obstacles, seconds, until=beyond(goal_yaw, start, dist))
        self.assertGreater(res["min_margin"], 0.0, f"{label}: the pedestrian touched a vehicle (margin {res['min_margin']:.2f})")
        self.assertLess(res["t_end"], seconds - DT, f"{label}: the pedestrian did not get past it in {seconds:.0f} s (stopped at {res['end']})")
        self.assertEqual(res["waited"], 0, f"{label}: the pedestrian had to wait")
        self.assertLessEqual(res["flips"], 2, f"{label}: the pedestrian changed sides {res['flips']} times")
        return res

    def test_head_on_into_the_side_of_a_parked_car(self):
        r = self.check_around((0.0, -8.0), math.pi / 2, [CAR], 16.0, label="side of a car")
        self.assertGreater(r["min_margin"], 0.1)

    def test_head_on_into_the_front_of_the_stopped_ego(self):
        self.check_around((-12.0, 0.0), 0.0, [EGO], 24.0, label="front of the ego")

    def test_into_the_rear_of_the_stopped_ego(self):
        self.check_around((12.0, 0.0), math.pi, [EGO], 24.0, label="rear of the ego")

    def test_into_a_bus(self):
        self.check_around((0.0, -8.0), math.pi / 2, [BUS], 16.0, label="side of a bus")
        self.check_around((-16.0, 0.0), 0.0, [BUS], 32.0, label="front of a bus")

    def test_many_angles_and_offsets(self):
        n = 0
        for ang in range(0, 360, 15):
            for off in (-2.0, -0.7, 0.0, 0.7, 2.0):
                a = math.radians(ang)
                # start 9 m before the car centre on a line that passes the centre at lateral offset off
                sx = -9.0 * math.cos(a) - off * math.sin(a)
                sy = -9.0 * math.sin(a) + off * math.cos(a)
                self.check_around((sx, sy), a, [CAR], 18.0, label=f"angle {ang} offset {off}")
                n += 1
        self.assertEqual(n, 120)

    def test_gap_between_two_parked_cars_too_narrow(self):
        a = (-2.5, 0.0, 0.0, 4.5, 1.9)
        b = (2.5, 0.0, 0.0, 4.5, 1.9)       # 0.5 m gap along x: too narrow for a pedestrian of 0.6 m
        res = walk((0.0, -8.0), math.pi / 2, [a, b], 60.0, until=beyond(math.pi / 2, (0.0, -8.0), 16.0))
        self.assertGreater(res["min_margin"], 0.0)
        self.assertLess(res["t_end"], 59.0, "it did not get past two parked cars")

    def test_pedestrian_dropped_inside_a_vehicle_walks_out(self):
        res = walk((0.2, 0.1), 0.0, [CAR], 30.0, until=lambda x, y: pw.rect_dist(x, y, CAR) > 1.0)
        self.assertLess(res["t_end"], 29.0, "a pedestrian inside a car did not get out")

    def test_walks_on_in_the_goal_direction_after_the_car(self):
        # it returns to the goal heading: after passing a car it is back on the original line within 1.5 m
        res = walk((0.0, -8.0), math.pi / 2, [CAR], 60.0, until=beyond(math.pi / 2, (0.0, -8.0), 30.0))
        self.assertLess(abs(res["end"][0]), 4.5)

    def test_channel_between_two_cars_nose_to_tail(self):
        # review finding: gaps of 1.1 to 1.3 m between two cars made the pedestrian sway in front of them for ever
        for gap in (1.0, 1.1, 1.15, 1.2, 1.25, 1.3, 1.5, 2.0):
            a = (-(2.25 + gap / 2), 0.0, 0.0, 4.5, 1.9)
            b = ((2.25 + gap / 2), 0.0, 0.0, 4.5, 1.9)
            res = walk((0.0, -8.0), math.pi / 2, [a, b], 90.0, until=beyond(math.pi / 2, (0.0, -8.0), 16.0))
            self.assertGreater(res["min_margin"], 0.0, f"gap {gap}: touched a car")
            self.assertLess(res["t_end"], 89.0, f"gap {gap}: did not get past the two cars (stopped at {res['end']})")

    def test_l_shape_of_cars(self):
        # a car across the path and one beside it: the pocket between them opens away from some goal headings (a dead end for the local rule).
        # The pedestrian must never touch a car; it either gets past or, after the watchdog turned it around, walks away from the pocket.
        cars = [(0.0, 0.0, 0.0, 4.5, 1.9), (3.0, 3.0, math.pi / 2, 4.5, 1.9)]
        for ang in range(0, 360, 30):
            a = math.radians(ang)
            start = (-9.0 * math.cos(a), -9.0 * math.sin(a))
            past = beyond(a, start, 18.0)
            res = walk(start, a, cars, 120.0, until=lambda x, y: past(x, y) or math.hypot(x, y) > 20.0, watchdog=True)
            self.assertGreater(res["min_margin"], 0.0, f"angle {ang}: touched a car")
            self.assertFalse(res["gave_up"], f"angle {ang}: gave up after {res['turns']} turns at {res['end']}")
            self.assertLess(res["t_end"], 119.0, f"angle {ang}: still in the pocket at {res['end']}")

    def test_watchdog(self):
        d = pw.Watchdog(0.0, 0.0, 0.0)
        self.assertEqual(d.update(0.1, 0.0, 3.0), "ok")                  # window not over
        self.assertEqual(d.update(8.0, 0.0, 6.5), "ok")                  # moved 8 m
        self.assertEqual(d.update(8.2, 0.0, 12.6), "turn")               # 0.2 m in 6 s
        self.assertEqual(d.update(8.3, 0.0, 18.7), "turn")
        self.assertEqual(d.update(8.4, 0.0, 24.8), "turn")
        self.assertEqual(d.update(8.4, 0.0, 30.9), "give_up")
        self.assertEqual(d.update(20.0, 0.0, 37.0), "ok")                # headway again resets the count

    def test_car_parked_next_to_the_stopped_ego(self):
        cars = [EGO, (0.0, 3.1, 0.0, 4.5, 1.9)]                          # 1.2 m between the two bodies
        for start, yaw in (((0.0, -8.0), math.pi / 2), ((-12.0, 1.5), 0.0), ((9.0, 4.5), math.pi)):
            res = walk(start, yaw, cars, 90.0, until=beyond(yaw, start, 20.0))
            self.assertGreater(res["min_margin"], 0.0, f"{start}: touched a car")
            self.assertLess(res["t_end"], 89.0, f"{start}: stuck at {res['end']}")

    def test_dropped_against_a_vehicle_never_goes_in(self):
        # review finding: a pedestrian that starts within 0.1 m of a car cut the corner between the sample points
        for ang in range(0, 360, 20):
            a = math.radians(ang)
            for off in (-2.2, -1.0, 0.0, 1.0, 2.2):
                # on the long side or the corner of CAR, 0.05 m from the body, walking at heading a (any direction)
                sx, sy = off, -(0.95 + R + 0.05)
                res = walk((sx, sy), a, [CAR], 20.0)
                self.assertGreater(res["min_margin"], -1e-6, f"start ({sx}, {sy}) heading {ang}: went into the car ({res['min_margin']:.2f})")

    def test_inside_a_vehicle_leaves_by_the_nearest_side(self):
        res = walk((0.0, 0.5), 0.0, [CAR], 30.0, until=lambda x, y: pw.rect_dist(x, y, CAR) > 0.5)
        self.assertLess(res["t_end"], 4.0, f"it took {res['t_end']:.1f} s to get out, should be the short way through the near side")
        self.assertGreater(res["end"][1], 0.9, "it left by the long side nearest to it")

    def test_fast_pedestrian_does_not_tunnel_through_a_thin_vehicle(self):
        thin = (0.0, 0.0, 0.0, 0.4, 0.4)
        x, y, side = -3.0, 0.0, None
        for _ in range(80):
            yaw, side = pw.ped_heading(x, y, 0.0, R, [thin], side, step=2.0)
            self.assertIsNotNone(yaw)
            x += 2.0 * math.cos(yaw)
            y += 2.0 * math.sin(yaw)
            self.assertGreater(pw.margin(x, y, R, [thin])[0], -1e-9)

    def test_headings_are_never_nan(self):
        for ang in range(0, 360, 5):
            yaw, side = pw.ped_heading(1.0, 1.4, math.radians(ang), R, [CAR, EGO, BUS], None)
            self.assertTrue(yaw is None or math.isfinite(yaw))


if __name__ == "__main__":
    unittest.main(verbosity=2)
