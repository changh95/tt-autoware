#!/usr/bin/env python3
"""map_reachable.py - which places can the ego route to from a start pose? Explains "Failed to find a proper route!" in the planning simulator.

The mission planner only accepts a goal whose lanelet can be reached from the ego's lanelet by driving forward along the lanes (lane changes
between neighbouring lanes in the same direction are allowed), so a goal on the opposite carriageway, behind the ego or on a disconnected piece
of road is refused. This tool loads the Lanelet2 map with the Autoware MGRS projector (map frame coordinates = what RViz shows), builds a
routing graph and reports, for a start and for goals, which lanelets are reachable. It also draws a top-down picture (x east, y north):
grey = all lanes, green = lanes reachable from the start, red = start, blue = goals (filled: reachable, hollow: not).

Run it inside the Autoware container (scripts are mounted at /ttaw_scripts, see run_rviz_sim.sh):
  scripts/autoware/run.sh --name ttaw-aw-viz --exec -- python3 /ttaw_scripts/map_reachable.py --start 3714.66 73730.2 \
      --goal 3880.85 73828 --goal 3849.89 73834.1 --png /ttaw_logs/reachable.png
  --start X Y        start position in the map frame (the lanelet nearest to it is used, or give --start-lane ID)
  --start-lane ID    start lanelet id (the mission planner prints "start lane ids" when it fails)
  --goal X Y         a goal position to test (repeatable)
  --suggest N        list N reachable lane centre points (spread over the reachable lanes, with the lane heading) to click as goals
  --map FILE         lanelet2_map.osm (default: the sample planning map)
  --png FILE         write the picture
"""
import argparse
import math
import sys

import lanelet2
from lanelet2.core import BasicPoint2d
from autoware_lanelet2_extension_python.projection import MGRSProjector

DEFAULT_MAP = "/root/autoware_data/maps/sample-map-planning/lanelet2_map.osm"


def centre(ll):
    return [(p.x, p.y) for p in ll.centerline]


def lane_dist(ll, x, y):
    return lanelet2.geometry.distance(ll, BasicPoint2d(x, y)) if hasattr(lanelet2.geometry, "distance") else 0.0


def nearest(m, x, y, k=4):
    res = lanelet2.geometry.findNearest(m.laneletLayer, BasicPoint2d(x, y), k)
    return [(d, ll) for d, ll in res]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"))
    ap.add_argument("--start-lane", type=int)
    ap.add_argument("--goal", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    ap.add_argument("--suggest", type=int, default=0)
    ap.add_argument("--png")
    a = ap.parse_args()
    if a.start is None and a.start_lane is None:
        ap.error("give --start X Y or --start-lane ID")

    proj = MGRSProjector(lanelet2.io.Origin(0.0, 0.0))
    m = lanelet2.io.load(a.map, proj)
    rules = lanelet2.traffic_rules.create(lanelet2.traffic_rules.Locations.Germany, lanelet2.traffic_rules.Participants.Vehicle)
    graph = lanelet2.routing.RoutingGraph(m, rules)

    if a.start_lane is not None:
        start = m.laneletLayer[a.start_lane]
        sc = start.centerline[0]
        print(f"start lanelet {start.id} (from --start-lane), begins at ({sc.x:.1f}, {sc.y:.1f})")
    else:
        cands = nearest(m, a.start[0], a.start[1])
        start = cands[0][1]
        print(f"start ({a.start[0]:.1f}, {a.start[1]:.1f}): nearest lanelets " + ", ".join(f"{ll.id} ({d:.1f} m)" for d, ll in cands))
        print(f"using lanelet {start.id}")
    reach = {ll.id: ll for ll in graph.reachableSet(start, 1e7, 0)}
    reach[start.id] = start
    print(f"{len(reach)} of {len(m.laneletLayer)} lanelets are reachable from lanelet {start.id}")

    goals = []
    for gx, gy in a.goal:
        cands = nearest(m, gx, gy)
        ok = [ll for d, ll in cands if ll.id in reach]
        near = ", ".join(f"{ll.id}{'*' if ll.id in reach else ''} ({d:.1f} m)" for d, ll in cands)
        verdict = "REACHABLE" if ok else "NOT reachable"
        print(f"goal ({gx:.1f}, {gy:.1f}): {verdict}; nearest lanelets {near}   (* = reachable)")
        goals.append((gx, gy, bool(ok)))

    if a.suggest:
        ids = sorted(reach)
        step = max(1, len(ids) // a.suggest)
        print(f"suggested goals (centre of reachable lanes; click here, the heading is the lane direction):")
        for i in ids[::step][: a.suggest]:
            pts = centre(reach[i])
            mid = pts[len(pts) // 2]
            nxt = pts[min(len(pts) // 2 + 1, len(pts) - 1)]
            yaw = math.atan2(nxt[1] - mid[1], nxt[0] - mid[0])
            print(f"  lanelet {i:5d}: x={mid[0]:9.2f} y={mid[1]:9.2f} yaw={yaw:+.2f} rad")

    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 11))
        for ll in m.laneletLayer:
            pts = centre(ll)
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            if ll.id in reach:
                ax.plot(xs, ys, color="#2ca02c", lw=2.0, zorder=2)
                k = len(pts) // 2
                if k + 1 < len(pts):
                    ax.annotate("", xy=pts[k + 1], xytext=pts[k], arrowprops=dict(arrowstyle="->", color="#1b6e1b", lw=1.5), zorder=3)
            else:
                ax.plot(xs, ys, color="#bbbbbb", lw=1.0, zorder=1)
        sp = start.centerline[len(start.centerline) // 2]
        ax.plot([sp.x], [sp.y], "o", color="red", ms=11, zorder=5, label="start lanelet")
        if a.start:
            ax.plot([a.start[0]], [a.start[1]], "*", color="red", ms=16, zorder=6, label="start pose")
        for gx, gy, ok in goals:
            ax.plot([gx], [gy], "o", ms=11, zorder=6, mfc="#1f77b4" if ok else "none", mec="#1f77b4", mew=2)
            ax.annotate(f"({gx:.0f},{gy:.0f}) {'OK' if ok else 'no route'}", (gx, gy), textcoords="offset points", xytext=(6, 6), fontsize=8)
        ax.set_aspect("equal")
        ax.set_xlabel("map x (east) [m]")
        ax.set_ylabel("map y (north) [m]")
        ax.set_title("green = reachable from the start (arrows: lane direction), grey = not reachable; goal circles filled = routable")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
        fig.savefig(a.png, dpi=110, bbox_inches="tight")
        print(f"wrote {a.png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
