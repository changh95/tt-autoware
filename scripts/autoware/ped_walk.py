"""ped_walk.py - how a dummy pedestrian walks around vehicles (no ROS here, so it can be tested on any host).

The Autoware dummy perception publisher moves a pedestrian on a straight line and knows nothing about the map, the ego or other cars, so a pedestrian
walks through a parked car or through the stopped ego. rviz_assist.py drives each pedestrian itself instead (10 Hz) and asks this module for the heading.
Only the POSE of a vehicle at this tick is used: parked cars and the stopped (or slow) ego are avoided, a vehicle that drives towards the pedestrian
is not predicted (the cars brake for pedestrians themselves, see rviz_assist.py).

Rule (a pedestrian is a disc of radius r, a vehicle is a rectangle):
  * the pedestrian wants to keep its goal heading (the direction it was dragged in RViz);
  * a heading is blocked when, somewhere along the next max(1.6 m, 1.5 steps) (sampled every 0.1 m), the body would be closer than CLEAR to a
    vehicle AND closer than it is now. So it may keep walking along a car at a distance below CLEAR (it is not getting closer) and may walk away
    from a car it stands next to;
  * if the goal heading is blocked it tries the headings 2 degrees, 4 degrees ... away from the goal, cheapest first; a heading on the other side
    than the one it already uses costs SIDE_PENALTY more, so it does not flip sides every tick; the first free heading wins, which makes it slide
    along the side of the car and walk on in the goal direction as soon as that is free again;
  * a body that already overlaps a vehicle (dropped on it) leaves by the nearest side;
  * if no heading is free (a gap narrower than the pedestrian needs) it takes the heading that keeps the most clearance, and waits (None) only if
    even that would touch a vehicle;
  * the rule looks at the poses of this tick only, so a dead end (a pocket between two vehicles that opens away from the goal) can hold a pedestrian:
    Watchdog notices a pedestrian that moved less than STUCK_DIST in STUCK_WINDOW seconds; the caller then turns its goal heading around (walks
    back out), and gives up (removes it) after 3 turns without headway.
"""
import math

CLEAR = 0.35
LOOK_MAX = 1.6
SAMPLE = 0.1
EPS = 0.001
TURN_DEG = 2
SIDE_PENALTY = math.radians(60)
TURNS = tuple(math.radians(d) for d in range(TURN_DEG, 181, TURN_DEG))
LOOK = (0.5, 1.0, 1.6)                          # kept so that old tests / tools that import it still work
STUCK_WINDOW = 6.0                              # s: a walking pedestrian that moved less than STUCK_DIST in this time makes no headway
STUCK_DIST = 1.0                                # m (walking at 1.2 m/s covers 7 m in 6 s)


class Watchdog:
    """notices a pedestrian that makes no headway; update() -> 'ok' | 'turn' (walk back out) | 'give_up' (3 turns in a row without headway)"""

    def __init__(self, x, y, t):
        self.x, self.y, self.t, self.n = x, y, t, 0

    def update(self, x, y, t):
        if t - self.t < STUCK_WINDOW:
            return "ok"
        moved = math.hypot(x - self.x, y - self.y)
        self.x, self.y, self.t = x, y, t
        if moved >= STUCK_DIST:
            self.n = 0
            return "ok"
        self.n += 1
        return "turn" if self.n <= 3 else "give_up"


def rect_dist(px, py, ob):
    """signed distance [m] from the point to the rectangle ob = (x, y, yaw, length, width): negative inside (depth to the nearest side)"""
    x, y, yaw, length, width = ob
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - x, py - y
    lx, ly = dx * c + dy * s, -dx * s + dy * c
    ox, oy = abs(lx) - length / 2.0, abs(ly) - width / 2.0
    if ox <= 0.0 and oy <= 0.0:
        return max(ox, oy)
    return math.hypot(max(ox, 0.0), max(oy, 0.0))


def exit_heading(px, py, ob):
    """heading that leaves the rectangle ob by the nearest side (point inside) or straight away from it (point outside, body overlapping)"""
    x, y, yaw, length, width = ob
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - x, py - y
    lx, ly = dx * c + dy * s, -dx * s + dy * c
    ox, oy = abs(lx) - length / 2.0, abs(ly) - width / 2.0
    if ox <= 0.0 and oy <= 0.0:
        loc = (math.copysign(1.0, lx), 0.0) if -ox < -oy else (0.0, math.copysign(1.0, ly))   # nearest side = smaller depth
    else:
        loc = (lx - max(-length / 2.0, min(length / 2.0, lx)), ly - max(-width / 2.0, min(width / 2.0, ly)))
    return yaw + math.atan2(loc[1], loc[0])


def margin(px, py, r, obstacles):
    best, who = math.inf, None
    for ob in obstacles:
        d = rect_dist(px, py, ob) - r
        if d < best:
            best, who = d, ob
    return best, who


def blocked(x, y, yaw, r, obstacles, m0, look_max=LOOK_MAX):
    c, s = math.cos(yaw), math.sin(yaw)
    n = int(math.ceil(look_max / SAMPLE))
    for i in range(1, n + 1):
        look = min(i * SAMPLE, look_max)
        m, _ = margin(x + look * c, y + look * s, r, obstacles)
        if m < CLEAR and m < m0 - EPS:
            return True
    return False


def ped_heading(x, y, goal_yaw, r, obstacles, side=None, step=0.0):
    if not obstacles:
        return goal_yaw, None
    look_max = max(LOOK_MAX, 1.5 * step)
    reach = look_max + CLEAR + r + 0.5
    near = [ob for ob in obstacles if math.hypot(ob[0] - x, ob[1] - y) < 0.5 * math.hypot(ob[3], ob[4]) + reach]
    if not near:
        return goal_yaw, None
    m0, who0 = margin(x, y, r, near)
    if m0 < 0.0 and who0 is not None:                    # F8: the body overlaps a vehicle: leave by the nearest side, then the normal rule
        esc = exit_heading(x, y, who0)
        if not blocked(x, y, esc, r, near, m0, look_max):
            return esc, None
    if not blocked(x, y, goal_yaw, r, near, m0, look_max):
        return goal_yaw, None
    if side is None:
        _, who = margin(x + math.cos(goal_yaw), y + math.sin(goal_yaw), r, near)
        cross = math.cos(goal_yaw) * (who[1] - y) - math.sin(goal_yaw) * (who[0] - x)
        side = -1 if cross > 0.0 else 1
    cand = []
    for turn in TURNS:
        for sd in (1, -1):
            cand.append((turn + (0.0 if sd == side else SIDE_PENALTY), turn, sd))
    cand.sort()
    for _, turn, sd in cand:
        yaw = goal_yaw + sd * turn
        if not blocked(x, y, yaw, r, near, m0, look_max):
            return yaw, sd
    # nothing is clear: take the heading with the largest minimum margin along its path if it does not touch a vehicle (narrow gap, pocket)
    best, best_yaw, best_sd = 0.01, None, side
    n = int(math.ceil(look_max / SAMPLE))
    for turn in (0.0,) + TURNS:
        for sd in (1, -1):
            yaw = goal_yaw + sd * turn
            c, s_ = math.cos(yaw), math.sin(yaw)
            worst = min(margin(x + min(i * SAMPLE, look_max) * c, y + min(i * SAMPLE, look_max) * s_, r, near)[0] for i in range(1, n + 1))
            worst = min(worst, m0 + 0.0)
            # prefer going away: worst is capped by m0, so only headings that do not lose clearance qualify; ties -> smaller turn
            if worst > best + 1e-9 or (best_yaw is None and worst >= best):
                best, best_yaw, best_sd = worst, yaw, (sd if turn else side)
    if best_yaw is not None:
        return best_yaw, best_sd
    return None, side
