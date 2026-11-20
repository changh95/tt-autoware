#!/usr/bin/env python3
"""rt_topic_stats.py - sample numeric ROS 2 timing topics for a while and print min/median/mean/max (run INSIDE the container).

USAGE: python3 rt_topic_stats.py REGEX [--seconds 20]
  Subscribes (best effort) to every topic whose name matches REGEX and whose type is std_msgs/msg/Float64 or
  *debug_msgs/msg/Float64Stamped (data field), e.g. 'diffusion_planner_node/debug/(inference|processing)_time_ms'.
  Prints one line per topic:  STAT <topic> n=.. min=.. median=.. mean=.. max=.. (first=..)  in the message's unit (ms).
"""
import argparse
import re
import statistics
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rosidl_runtime_py.utilities import get_message

ap = argparse.ArgumentParser()
ap.add_argument("regex")
ap.add_argument("--seconds", type=float, default=20)
a = ap.parse_args()
rclpy.init()
node = rclpy.create_node("ttaw_topic_stats")
qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
data = {}
t_end = time.time() + 6
subs = []
subscribed = set()
while time.time() < t_end + a.seconds:
    if time.time() < t_end:   # discovery window
        for name, types in node.get_topic_names_and_types():
            if name in subscribed or not re.search(a.regex, name):
                continue
            for ty in types:
                if ty.endswith("Float64") or ty.endswith("Float64Stamped"):
                    data[name] = []
                    subs.append(node.create_subscription(get_message(ty), name, (lambda m, n=name: data[n].append(m.data)), qos))
                    subscribed.add(name)
                    break
    rclpy.spin_once(node, timeout_sec=0.1)
for n, v in sorted(data.items()):
    if v:
        v2 = v[2:] if len(v) > 6 else v
        print(f"STAT {n} n={len(v)} min={min(v2):.2f} median={statistics.median(v2):.2f} mean={statistics.mean(v2):.2f} max={max(v2):.2f} (first={v[0]:.2f})")
    else:
        print(f"STAT {n} n=0")
if not data:
    print("STAT none-matched")
