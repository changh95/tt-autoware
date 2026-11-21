#!/usr/bin/env python3
"""test_p3_make_bag.py - write a tiny SYNTHETIC input bag (rosbag2, sqlite3) in the layout of the Phase 3 contract, for the plumbing tests of replay_cp.sh.
Runs inside the Autoware container (rosbag2_py, rclpy, numpy).

    python3 test_p3_make_bag.py --out DIR [--frames 20] [--blobs 7] [--points-per-blob 400] [--skip-tf-frames 2]

Content (contract of the converter / the recorded sample bag): /sensing/lidar/concatenated/pointcloud (PointCloud2, base_link, PointXYZIRC step 16, offered QoS
best_effort/volatile/depth 5), /tf (world -> base_link at every stamp, the ego drives along x at 10 m/s), /tf_static (map -> world identity, offered QoS
transient_local); header stamps 1557540817.3 + 0.1 k (PandaSet-like); storage time of /tf = the stamp, of the cloud = stamp + 0.05 s (so the TF is there when the
cloud arrives); NO /clock. With --skip-tf-frames N the first N clouds get no TF (like the sample bag, whose first 3.3 s have no map -> base_link).
The 'world' is made of fixed blobs of points, so what the clouds see in base_link moves with the ego.
"""
import argparse
import os

import numpy as np
import rosbag2_py
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import serialize_message
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage

QOS_TMPL = ("- history: 1\n  depth: %d\n  reliability: %d\n  durability: %d\n  deadline:\n    sec: 9223372036\n    nsec: 854775807\n  lifespan:\n    sec: 9223372036\n"
            "    nsec: 854775807\n  liveliness: 1\n  liveliness_lease_duration:\n    sec: 9223372036\n    nsec: 854775807\n  avoid_ros_namespace_conventions: false")
DT = np.dtype({"names": ["x", "y", "z", "intensity", "return_type", "channel"], "formats": ["<f4", "<f4", "<f4", "u1", "u1", "<u2"], "offsets": [0, 4, 8, 12, 13, 14],
               "itemsize": 16})
T0 = 1557540817.3


def stamp(t):
    s = int(t)
    return Time(sec=s, nanosec=int(round((t - s) * 1e9)))


def tf_msg(t, parent, child, x=0.0):
    m = TransformStamped()
    m.header.stamp, m.header.frame_id, m.child_frame_id = stamp(t), parent, child
    m.transform.translation.x = x
    m.transform.rotation.w = 1.0
    return TFMessage(transforms=[m])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--blobs", type=int, default=7)
    ap.add_argument("--points-per-blob", type=int, default=400)
    ap.add_argument("--skip-tf-frames", type=int, default=2)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit("%s exists" % a.out)
    rng = np.random.RandomState(5)
    centers = np.stack([rng.uniform(15, 60, a.blobs) + 10.0 * 0, rng.uniform(-30, 30, a.blobs), rng.uniform(-1.0, 0.5, a.blobs)], axis=1)
    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=a.out, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
    w.create_topic(rosbag2_py.TopicMetadata("/sensing/lidar/concatenated/pointcloud", "sensor_msgs/msg/PointCloud2", "cdr", QOS_TMPL % (5, 2, 2)))
    w.create_topic(rosbag2_py.TopicMetadata("/tf", "tf2_msgs/msg/TFMessage", "cdr", QOS_TMPL % (100, 1, 2)))
    w.create_topic(rosbag2_py.TopicMetadata("/tf_static", "tf2_msgs/msg/TFMessage", "cdr", QOS_TMPL % (1, 1, 1)))
    ns = lambda t: int(round(t * 1e9))      # noqa: E731
    w.write("/tf_static", serialize_message(tf_msg(T0 - 0.001, "map", "world")), ns(T0 - 0.001))
    for k in range(a.frames):
        t = T0 + 0.1 * k
        ego_x = 10.0 * (t - T0)
        if k >= a.skip_tf_frames:
            w.write("/tf", serialize_message(tf_msg(t, "world", "base_link", ego_x)), ns(t))
        pts = []
        for c in centers:
            pts.append(c + rng.normal(0, 1.2, (a.points_per_blob, 3)) * np.array([1.0, 1.0, 0.3]))
        pts.append(np.stack([rng.uniform(-40, 80, 1500), rng.uniform(-40, 40, 1500), rng.normal(-1.7, 0.03, 1500)], axis=1))
        world = np.concatenate(pts)
        base = world - np.array([ego_x, 0.0, 0.0])
        arr = np.zeros(len(base), dtype=DT)
        arr["x"], arr["y"], arr["z"] = base[:, 0], base[:, 1], base[:, 2]
        arr["intensity"] = rng.randint(0, 255, len(base))
        m = PointCloud2()
        m.header.stamp, m.header.frame_id = stamp(t), "base_link"
        m.height, m.width, m.point_step, m.is_dense, m.is_bigendian = 1, len(base), 16, True, False
        m.row_step = 16 * len(base)
        m.fields = [PointField(name="x", offset=0, datatype=7, count=1), PointField(name="y", offset=4, datatype=7, count=1), PointField(name="z", offset=8, datatype=7, count=1),
                    PointField(name="intensity", offset=12, datatype=2, count=1), PointField(name="return_type", offset=13, datatype=2, count=1),
                    PointField(name="channel", offset=14, datatype=4, count=1)]
        m.data = arr.tobytes()
        w.write("/sensing/lidar/concatenated/pointcloud", serialize_message(m), ns(t + 0.05))
    del w
    print("wrote %s: %d clouds, TF for %d of them" % (a.out, a.frames, max(0, a.frames - a.skip_tf_frames)))


if __name__ == "__main__":
    main()
