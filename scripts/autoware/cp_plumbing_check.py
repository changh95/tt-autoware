#!/usr/bin/env python3
"""cp_plumbing_check.py - observer of the CenterPoint node plumbing test (Phase 3). Runs INSIDE the Autoware container, ROS sourced.

It subscribes to what the node's tests care about, while a bag player feeds the node, and writes one JSON summary:
  - the input cloud topic          : stamps and point counts of every cloud the player publishes (the reference of the check)
  - the node's detection list      : header stamp, number of objects, wall time of arrival
  - the node's debug topics        : processing_time_ms, cyclic_time_ms, pipeline_latency_ms and, under backend tt, tt/{roundtrip_ms, server_total_ms,
                                     request_bytes, num_points}
  - /diagnostics                   : levels and messages of the status named *centerpoint_trt*
It stops when the cloud topic has been silent for --idle seconds after at least one cloud, or after --timeout seconds.

  python3 cp_plumbing_check.py --out /ttaw_out/check.json [--idle 3] [--timeout 120] [--min-clouds 1]
Exit code 0 always when the summary was written (the verdict is made by cp_node_plumbing.sh from the summary), 2 on usage errors.
"""
import argparse
import json
import statistics
import sys
import time

import rclpy
from autoware_internal_debug_msgs.msg import Float64Stamped
from autoware_perception_msgs.msg import DetectedObjects
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2

CLOUD = "/sensing/lidar/concatenated/pointcloud"
OBJECTS = "/perception/object_recognition/detection/centerpoint/objects"
DEBUG = "/perception/object_recognition/detection/centerpoint/lidar_centerpoint/debug/"
DEBUG_NAMES = ["processing_time_ms", "cyclic_time_ms", "pipeline_latency_ms",
               "tt/roundtrip_ms", "tt/server_total_ms", "tt/request_bytes", "tt/num_points"]


def stamp_key(stamp):
    return "%d.%09d" % (stamp.sec, stamp.nanosec)


def stats(values):
    v = sorted(float(x) for x in values)
    if not v:
        return {"n": 0}
    pick = lambda q: v[min(len(v) - 1, int(round(q * (len(v) - 1))))]
    return {"n": len(v), "mean": round(statistics.mean(v), 3), "p50": round(pick(.5), 3), "p95": round(pick(.95), 3),
            "max": round(v[-1], 3), "min": round(v[0], 3)}


class Observer(Node):
    def __init__(self):
        super().__init__("cp_plumbing_check", parameter_overrides=[])
        self.clouds = []      # (wall, stamp key, points)
        self.objects = []     # (wall, stamp key, n objects, frame_id)
        self.debug = {n: [] for n in DEBUG_NAMES}
        self.diag = []        # (wall, level, message)
        self.create_subscription(PointCloud2, CLOUD, self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(DetectedObjects, OBJECTS, self.on_objects, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        for name in DEBUG_NAMES:
            self.create_subscription(Float64Stamped, DEBUG + name, lambda m, n=name: self.debug[n].append(m.data), 10)
        self.create_subscription(DiagnosticArray, "/diagnostics", self.on_diag, 100)

    def on_cloud(self, msg):
        self.clouds.append((time.monotonic(), stamp_key(msg.header.stamp), msg.width * msg.height))

    def on_objects(self, msg):
        self.objects.append((time.monotonic(), stamp_key(msg.header.stamp), len(msg.objects), msg.header.frame_id))

    def on_diag(self, msg):
        for s in msg.status:
            if "centerpoint_trt" in s.name:
                self.diag.append((time.monotonic(), int(s.level[0]) if isinstance(s.level, bytes) else int(s.level), s.message))


def rate(times):
    return round((len(times) - 1) / (times[-1] - times[0]), 3) if len(times) > 1 and times[-1] > times[0] else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--idle", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--min-clouds", type=int, default=1)
    args = ap.parse_args()
    rclpy.init()
    node = Observer()
    start = time.monotonic()
    print("cp_plumbing_check: observing", flush=True)
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        now = time.monotonic()
        if now - start > args.timeout:
            break
        if len(node.clouds) >= args.min_clouds and now - node.clouds[-1][0] > args.idle:
            break
    time.sleep(0.5)
    rclpy.spin_once(node, timeout_sec=0.1)

    cloud_walls = [c[0] for c in node.clouds]
    obj_walls = [o[0] for o in node.objects]
    cloud_stamps = [c[1] for c in node.clouds]
    obj_stamps = [o[1] for o in node.objects]
    periods = [b - a for a, b in zip(obj_walls, obj_walls[1:])]
    summary = {
        "clouds": len(node.clouds), "cloud_hz": rate(cloud_walls), "cloud_points": stats([c[2] for c in node.clouds]),
        "detection_lists": len(node.objects), "detection_hz": rate(obj_walls),
        "detection_period_ms": stats([p * 1e3 for p in periods]),
        "objects_per_list": stats([o[2] for o in node.objects]),
        "frame_ids": sorted({o[3] for o in node.objects}),
        "stamps_not_in_input": sorted(set(obj_stamps) - set(cloud_stamps))[:10],
        "duplicate_output_stamps": len(obj_stamps) - len(set(obj_stamps)),
        "input_clouds_without_output": len(set(cloud_stamps) - set(obj_stamps)),
        "first_clouds_without_output": [s for s in cloud_stamps if s not in set(obj_stamps)][:5],
        "debug": {n: stats(v) for n, v in node.debug.items()},
        "diagnostics": {"messages": len(node.diag), "errors": sum(1 for d in node.diag if d[1] == 2),
                        "warnings": sum(1 for d in node.diag if d[1] == 1),
                        "error_texts": sorted({d[2] for d in node.diag if d[1] == 2})[:5]},
        "observed_s": round(time.monotonic() - start, 2),
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    print("cp_plumbing_check: %d clouds, %d detection lists, %s Hz in / %s Hz out -> %s" % (
        summary["clouds"], summary["detection_lists"], summary["cloud_hz"], summary["detection_hz"], args.out), flush=True)
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
