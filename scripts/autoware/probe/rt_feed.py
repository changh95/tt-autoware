#!/usr/bin/env python3
"""rt_feed.py - drive a running Autoware perception node with synthetic input and print what comes back (run INSIDE the container).

Proves that the node's whole inference path (CUDA pre-processing, TensorRT engines, post-processing) runs on this GPU, and
collects the node's own timing topics (autoware_utils debug publishers: *_time_ms / *_latency_ms) as an in-node latency number.

USAGE (inside the Autoware container, ROS sourced; start the node first, e.g. in the background):
  python3 rt_feed.py lidar (--pcd MAP.pcd | --kitti SCAN.bin) [--z-offset 1.7] [--seconds 25] [--hz 10]
        [--cloud-topic /sensing/lidar/pointcloud] [--objects-topic /objects] [--debug-prefix /lidar_centerpoint/debug]
        publishes a PointCloud2 (x y z intensity, frame base_link) at --hz and a static TF map->base_link. The cloud is either a
        crop (+-70 m) of a map PCD around its centroid, or a real lidar scan in KITTI .bin layout (float32 x y z intensity,
        z shifted by --z-offset so the ground sits near z=0 like base_link). Reports #objects per message and the
        min/median/mean/max of every <debug-prefix>/* Float64Stamped timing topic.
  python3 rt_feed.py image --image-topic /sensing/camera/camera0/image_rect_color --seconds 25 [--image-npy IMG.npy | --width 1280 --height 720]
        --objects-topic /perception/object_recognition/detection/rois0 --objects-type tier4_perception_msgs/msg/DetectedObjectsWithFeature
        --debug-prefix /tensorrt_yolox/debug
        publishes an RGB8 image (the .npy array, or a synthetic gradient + rectangles) and reports the detections count and debug timings.
Needs numpy, rclpy, sensor_msgs_py, autoware_internal_debug_msgs (all in the Autoware image).
"""
import argparse
import statistics
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, PointField, Image
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster


def read_pcd_xyz(path):
    with open(path, "rb") as f:
        hdr = {}
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            k, _, v = line.partition(" ")
            hdr[k] = v
            if k == "DATA":
                break
        if hdr["DATA"] != "binary":
            raise SystemExit("only binary PCD supported")
        fields = hdr["FIELDS"].split()
        sizes = [int(x) for x in hdr["SIZE"].split()]
        counts = [int(x) for x in hdr["COUNT"].split()]
        types = hdr["TYPE"].split()
        dt = []
        for n, s, c, t in zip(fields, sizes, counts, types):
            base = {"F": "f", "U": "u", "I": "i"}[t] + str(s)
            dt.append((n, base) if c == 1 else (n, base, (c,)))
        arr = np.fromfile(f, dtype=np.dtype(dt), count=int(hdr["POINTS"]))
    return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)


class Feeder(Node):
    def __init__(self, a):
        super().__init__("ttaw_rt_feed")
        self.a = a
        self.objs = []
        self.timing = {}
        self.t0 = time.time()
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        if a.mode == "lidar":
            self.pub = self.create_publisher(PointCloud2, a.cloud_topic, qos)
            self.tf = StaticTransformBroadcaster(self)
            for child in ("base_link",):
                t = TransformStamped()
                t.header.stamp = self.get_clock().now().to_msg()
                t.header.frame_id = "map"
                t.child_frame_id = child
                t.transform.rotation.w = 1.0
                self.tf.sendTransform(t)
            if a.kitti:
                pts = np.fromfile(a.kitti, dtype=np.float32).reshape(-1, 4).copy()
                pts[:, 2] += a.z_offset
                self.points = pts
                self.get_logger().info(f"cloud: {len(self.points)} points from {a.kitti}")
            else:
                xyz = read_pcd_xyz(a.pcd)
                c = np.median(xyz, axis=0)
                p = xyz - c
                keep = (np.abs(p[:, 0]) < 70) & (np.abs(p[:, 1]) < 70) & (p[:, 2] > -3) & (p[:, 2] < 8)
                p = p[keep]
                self.points = np.concatenate([p, np.zeros((len(p), 1), np.float32)], axis=1).astype(np.float32)
                self.get_logger().info(f"cloud: {len(self.points)} points (map {len(xyz)} points, centroid {c})")
        else:
            self.pub = self.create_publisher(Image, a.image_topic, qos)
            if a.image_npy:
                self.img = np.ascontiguousarray(np.load(a.image_npy).astype(np.uint8))   # HxWx3 RGB
            else:
                h, w = a.height, a.width
                yy, xx = np.mgrid[0:h, 0:w]
                img = np.stack([(xx * 255 // w), (yy * 255 // h), ((xx + yy) * 255 // (w + h))], axis=2).astype(np.uint8)
                img[h // 3: h // 2, w // 4: w // 2] = (200, 30, 30)
                img[h // 2: 2 * h // 3, w // 2: 3 * w // 4] = (30, 30, 200)
                self.img = img
        if a.mode == "lidar":
            rec = np.zeros(len(self.points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("return_type", "u1"), ("channel", "<u2")])
            rec["x"], rec["y"], rec["z"] = self.points[:, 0], self.points[:, 1], self.points[:, 2]
            inten = self.points[:, 3]
            rec["intensity"] = np.clip(inten * (255.0 if inten.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
            self.packed = rec.tobytes()
        self.create_timer(1.0 / a.hz, self.tick)

    def attach_subs(self, objects_msg_type):
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(objects_msg_type, self.a.objects_topic, self.on_obj, qos)

    def on_obj(self, m):
        n = len(m.objects) if hasattr(m, "objects") else len(m.feature_objects)
        self.objs.append(n)

    def tick(self):
        now = self.get_clock().now().to_msg()
        if self.a.mode == "lidar":
            m = PointCloud2()
            m.header.stamp = now
            m.header.frame_id = "base_link"
            m.height = 1
            m.width = len(self.points)
            # Autoware PointXYZIRC layout (point_step 16): x y z float32, intensity u8, return_type u8, channel u16
            f32, u8, u16 = PointField.FLOAT32, PointField.UINT8, PointField.UINT16
            m.fields = [PointField(name="x", offset=0, datatype=f32, count=1), PointField(name="y", offset=4, datatype=f32, count=1),
                        PointField(name="z", offset=8, datatype=f32, count=1), PointField(name="intensity", offset=12, datatype=u8, count=1),
                        PointField(name="return_type", offset=13, datatype=u8, count=1), PointField(name="channel", offset=14, datatype=u16, count=1)]
            m.is_bigendian = False
            m.point_step = 16
            m.row_step = 16 * m.width
            m.is_dense = True
            m.data = self.packed
            self.pub.publish(m)
        else:
            m = Image()
            m.header.stamp = now
            m.header.frame_id = "camera0/camera_link"
            m.height, m.width = self.img.shape[:2]
            m.encoding = "rgb8"
            m.step = 3 * m.width
            m.data = self.img.tobytes()
            self.pub.publish(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["lidar", "image"])
    ap.add_argument("--pcd")
    ap.add_argument("--kitti", help="KITTI velodyne .bin scan (float32 x y z intensity)")
    ap.add_argument("--z-offset", type=float, default=1.7)
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--hz", type=float, default=10)
    ap.add_argument("--cloud-topic", default="/sensing/lidar/pointcloud")
    ap.add_argument("--image-topic", default="/sensing/camera/camera0/image_rect_color")
    ap.add_argument("--objects-topic", default="/objects")
    ap.add_argument("--objects-type", default="autoware_perception_msgs/msg/DetectedObjects",
                    help="DetectedObjects for centerpoint, tier4_perception_msgs/msg/DetectedObjectsWithFeature for yolox")
    ap.add_argument("--debug-prefix", default="/lidar_centerpoint/debug")
    ap.add_argument("--image-npy", help="HxWx3 uint8 RGB array (.npy) to publish instead of the synthetic image")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    if a.mode == "lidar" and not (a.pcd or a.kitti):
        sys.exit("--pcd or --kitti is required for lidar mode")
    rclpy.init()
    node = Feeder(a)
    from rosidl_runtime_py.utilities import get_message
    node.attach_subs(get_message(a.objects_type))
    # timing topics: autoware_internal_debug_msgs/Float64Stamped (data field)
    from autoware_internal_debug_msgs.msg import Float64Stamped
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)
    subs = []
    for name in ("cyclic_time_ms", "processing_time_ms", "pipeline_latency_ms", "exe_time_ms", "preprocess_time_ms", "inference_time_ms", "postprocess_time_ms"):
        topic = f"{a.debug_prefix}/{name}"
        node.timing[topic] = []
        subs.append(node.create_subscription(Float64Stamped, topic, (lambda m, t=topic: node.timing[t].append(m.data)), qos))
    end = time.time() + a.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    print(f"RT_FEED mode={a.mode} seconds={a.seconds} frames_with_objects_msgs={len(node.objs)} objects_per_msg_median={statistics.median(node.objs) if node.objs else 'n/a'} max={max(node.objs) if node.objs else 'n/a'}")
    for t, v in node.timing.items():
        if v:
            v2 = v[2:] if len(v) > 6 else v   # drop first frames (CUDA/cuBLAS lazy init)
            print(f"RT_TIMING {t} n={len(v)} min={min(v2):.2f} median={statistics.median(v2):.2f} mean={statistics.mean(v2):.2f} max={max(v2):.2f} ms (first={v[0]:.2f})")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if node.objs or any(node.timing.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
