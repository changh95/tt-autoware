#!/usr/bin/env python3
"""snap_initialpose.py - make RViz's "2D Pose Estimate" forgiving in the planning simulator.

Why: the mission planner can only route from an ego pose whose heading fits the lane. In the sample map a start whose heading is more than
about 60 degrees off the lane gives "The planned route is empty" / "Failed to find a proper route!" for EVERY goal (measured on lane 9235:
ego yaw 1.0 and 3.14 rad route, 0.0 and -1.1 rad do not, lane heading 2.03 rad). A "2D Pose Estimate" click without a drag has heading 0.

What: listens to /initialpose (what RViz publishes), finds the lanelet under the click (among the lanelets about as close as the closest one
it takes the one whose heading is nearest to the heading you dragged), moves the pose onto its centre line, sets the lane heading and the map
elevation, and republishes it on /initialpose. The corrected message carries a marker (covariance[14] = 0.0123456) so it is not corrected again.
The simulator initialises twice (raw, then corrected); the corrected pose is the last one. A click farther than --max-dist from any lane is left alone.

Run inside the Autoware container (run_rviz_sim.sh does it):
  python3 /ttaw_scripts/snap_initialpose.py [--map FILE] [--max-dist 5.0]
"""
import argparse
import math

import lanelet2
import rclpy
from autoware_lanelet2_extension_python.projection import MGRSProjector
from geometry_msgs.msg import PoseWithCovarianceStamped
from lanelet2.core import BasicPoint2d
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

MARK = 0.0123456
DEFAULT_MAP = "/root/autoware_data/maps/sample-map-planning/lanelet2_map.osm"


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def project(pts, x, y):
    """closest point of the polyline pts [(x, y, z)] to (x, y): (distance, px, py, pz, tangent_yaw)"""
    best = None
    for (x0, y0, z0), (x1, y1, z1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0.0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
        px, py, pz = x0 + t * dx, y0 + t * dy, z0 + t * (z1 - z0)
        d = math.hypot(x - px, y - py)
        if best is None or d < best[0]:
            best = (d, px, py, pz, math.atan2(dy, dx))
    return best


class Snap(Node):
    def __init__(self, map_path, max_dist):
        super().__init__("ttaw_snap_initialpose")
        self.max_dist = max_dist
        self.map = lanelet2.io.load(map_path, MGRSProjector(lanelet2.io.Origin(0.0, 0.0)))
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", qos)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.cb, qos)
        self.get_logger().info(f"snapping /initialpose to lanes of {map_path} ({len(self.map.laneletLayer)} lanelets)")

    def cb(self, msg):
        if abs(msg.pose.covariance[14] - MARK) < 1e-9:
            return
        p = msg.pose.pose
        x, y, uyaw = p.position.x, p.position.y, yaw_of(p.orientation)
        near = lanelet2.geometry.findNearest(self.map.laneletLayer, BasicPoint2d(x, y), 8)
        if not near:
            return
        dmin = min(d for d, _ in near)
        if dmin > self.max_dist:
            self.get_logger().warn(f"click ({x:.1f}, {y:.1f}) is {dmin:.1f} m from the nearest lane: left unchanged")
            return
        cands = []
        for d, ll in near:
            if d > dmin + 1.0:
                continue
            pts = [(q.x, q.y, q.z) for q in ll.centerline]
            if len(pts) < 2:
                continue
            dc, px, py, pz, tyaw = project(pts, x, y)
            cands.append((abs(wrap(tyaw - uyaw)), dc, ll.id, px, py, pz, tyaw))
        if not cands:
            return
        _, _, lid, px, py, pz, tyaw = min(cands)
        out = PoseWithCovarianceStamped()
        out.header = msg.header
        out.pose.covariance = list(msg.pose.covariance)
        out.pose.covariance[14] = MARK
        out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = px, py, pz
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(tyaw / 2.0), math.cos(tyaw / 2.0)
        self.get_logger().info(
            f"click ({x:.1f}, {y:.1f}) yaw {uyaw:+.2f} -> lanelet {lid}: ({px:.1f}, {py:.1f}, {pz:.1f}) yaw {tyaw:+.2f} "
            f"(heading corrected by {math.degrees(wrap(tyaw - uyaw)):+.0f} deg)")
        self.pub.publish(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--max-dist", type=float, default=5.0)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Snap(a.map, a.max_dist)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
