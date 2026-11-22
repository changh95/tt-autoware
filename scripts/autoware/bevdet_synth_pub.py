#!/usr/bin/env python3
"""bevdet_synth_pub.py - feed the autoware_tensorrt_bevdet node a synthetic six-camera frame and record its output.

Runs INSIDE the Autoware container (rclpy, tf2_ros, numpy, cv2 are in the image). Used by bevdet_trt_smoke.sh.

What it publishes (the launch file's default topic names of autoware_tensorrt_bevdet; override with --topic-prefix):
  /nuscenes/<CAM>/camera_info   sensor_msgs/CameraInfo  (K from the calibration preset, 1600x900, frame_id = <CAM>), 2 Hz from the start
  /nuscenes/<CAM>/image         sensor_msgs/Image bgr8  (the six PNGs of the sample), N frames at --period s, identical stamp for all six
  /tf_static                    base_link -> <CAM>      (T_ref_from_camera of the preset: camera optical frame -> base_link)
What it records: every DetectedObjects message on --output-topic (default /bboxes), one JSON line per message with the
  full-precision object fields, the header stamp, the wall time it was received and the wall time the matching frame was sent.

The node subscribes to the images only after it has all six camera_info + TF and has built/loaded its engine (a first start
builds the TensorRT engine: minutes), so frames are held back until every image topic has a subscriber.

Exit code 0 only if every sent frame produced exactly one output message.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from autoware_perception_msgs.msg import DetectedObjects
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]


def rot_to_quat(r):
    """3x3 rotation matrix -> (x, y, z, w), numerically stable (Shepperd)."""
    t = r[0, 0] + r[1, 1] + r[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([r[0, 0], r[1, 1], r[2, 2]]))
    if i == 0:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        return (0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        return ((r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s)
    s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
    return ((r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s)


class Feeder(Node):
    def __init__(self, a):
        super().__init__("bevdet_synth_pub")
        self.a = a
        calib = json.load(open(a.calib))["cameras"]
        self.imgs = {}
        for c in CAMS:
            im = cv2.imread(os.path.join(a.sample_dir, c + ".png"), cv2.IMREAD_COLOR)  # BGR
            if im is None:
                raise SystemExit(f"cannot read {a.sample_dir}/{c}.png")
            self.imgs[c] = im
        self.h, self.w = self.imgs[CAMS[0]].shape[:2]
        self.calib = calib
        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)
        self.img_pubs = {c: self.create_publisher(Image, f"{a.topic_prefix}/{c}/image", sensor_qos) for c in CAMS}
        self.info_pubs = {c: self.create_publisher(CameraInfo, f"{a.topic_prefix}/{c}/camera_info", sensor_qos) for c in CAMS}
        self.tf_bc = StaticTransformBroadcaster(self)
        self.publish_tf()
        self.info_msgs = {c: self.make_info(c) for c in CAMS}
        self.create_timer(0.5, self.pub_info)
        out_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=50)
        self.sub = self.create_subscription(DetectedObjects, a.output_topic, self.on_objs, out_qos)
        # probe: a second subscriber on the image that is published LAST of each frame, to estimate where the time goes
        # (publish -> delivery vs node work after delivery). INFERENCE-grade: the probe has its own deserialisation cost.
        self.probe_arrival = {}  # stamp_ns -> wall time the probe saw the last image of that frame
        self.probe = self.create_subscription(
            Image, f"{a.topic_prefix}/{CAMS[-1]}/image", self.on_probe,
            QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1))
        self.sent = []          # (stamp_ns, wall_sent, wall_publish_done)
        self.recv = []          # dict per output message
        self.out = open(a.out, "w")
        self.t_start = time.time()
        self.t_ready = None
        self.next_frame = 0
        self.last_send = 0.0
        self.timer = self.create_timer(0.02, self.tick)
        self.done = False
        self.t_last_activity = time.time()

    def publish_tf(self):
        msgs = []
        for c in CAMS:
            T = np.array(self.calib[c]["T_ref_from_camera"], dtype=np.float64)
            qx, qy, qz, qw = rot_to_quat(T[:3, :3])
            m = TransformStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "base_link"
            m.child_frame_id = c
            m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, T[:3, 3])
            m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = qx, qy, qz, qw
            msgs.append(m)
        self.tf_bc.sendTransform(msgs)

    def make_info(self, c):
        K = np.array(self.calib[c]["intrinsics"], dtype=np.float64)
        m = CameraInfo()
        m.header.frame_id = c
        m.width, m.height = self.w, self.h
        m.k = [float(x) for x in K.flatten()]
        m.p = [K[0, 0], 0.0, K[0, 2], 0.0, 0.0, K[1, 1], K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
        m.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        m.distortion_model = "plumb_bob"
        m.d = [0.0] * 5
        return m

    def pub_info(self):
        now = self.get_clock().now().to_msg()
        for c in CAMS:
            m = self.info_msgs[c]
            m.header.stamp = now
            self.info_pubs[c].publish(m)

    def ready(self):
        return all(self.img_pubs[c].get_subscription_count() > 0 for c in CAMS)

    def send_frame(self):
        now = self.get_clock().now()
        stamp = now.to_msg()
        wall = time.time()
        for c in CAMS:
            m = Image()
            m.header.stamp = stamp
            m.header.frame_id = c
            m.height, m.width = self.h, self.w
            m.encoding = "bgr8"
            m.is_bigendian = 0
            m.step = self.w * 3
            m.data = self.imgs[c].tobytes()
            self.img_pubs[c].publish(m)
        self.sent.append((stamp.sec * 10**9 + stamp.nanosec, wall, time.time()))
        self.next_frame += 1
        self.last_send = time.time()
        self.t_last_activity = time.time()

    def tick(self):
        t = time.time()
        if self.t_ready is None:
            if self.ready():
                self.t_ready = t
                self.get_logger().info(f"all six image topics have a subscriber after {t - self.t_start:.1f} s")
                time.sleep(self.a.settle)
            elif t - self.t_start > self.a.ready_timeout:
                self.get_logger().error(f"no subscriber on the image topics after {self.a.ready_timeout} s")
                self.finish(2)
            return
        if self.next_frame < self.a.frames and t - self.last_send >= self.a.period:
            self.send_frame()
        if self.next_frame >= self.a.frames and len(self.recv) >= self.a.frames:
            self.finish(0)
        elif self.next_frame >= self.a.frames and t - self.last_send > self.a.drain_timeout:
            self.get_logger().error(f"got {len(self.recv)} of {self.a.frames} outputs {self.a.drain_timeout} s after the last frame")
            self.finish(3)

    def on_probe(self, msg):
        self.probe_arrival[msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec] = time.time()

    def on_objs(self, msg):
        t = time.time()
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        objs = []
        for o in msg.objects:
            p = o.kinematics.pose_with_covariance.pose
            q = p.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            d = o.shape.dimensions
            tw = o.kinematics.twist_with_covariance.twist
            objs.append({
                "label": int(o.classification[0].label) if o.classification else -1,
                "score": float(o.existence_probability),
                "x": p.position.x, "y": p.position.y, "z": p.position.z, "yaw": yaw,
                "qx": q.x, "qy": q.y, "qz": q.z, "qw": q.w,
                "l": d.x, "w": d.y, "h": d.z,
                "vlin": tw.linear.x, "wz": tw.angular.z,
            })
        srec = next(((w, d) for s, w, d in self.sent if s == stamp), None)
        sent = srec[0] if srec else None
        pdone = srec[1] if srec else None
        parr = self.probe_arrival.get(stamp)
        rec = {"idx": len(self.recv), "frame_id": msg.header.frame_id, "stamp_ns": stamp, "wall_recv": t,
               "wall_sent": sent, "latency_s": (t - sent) if sent is not None else None,
               "publish_call_s": (pdone - sent) if sent is not None else None,
               "probe_arrival_after_send_s": (parr - sent) if (parr and sent) else None,
               "output_after_probe_arrival_s": (t - parr) if parr else None, "n": len(objs), "objects": objs}
        self.recv.append(rec)
        self.out.write(json.dumps(rec) + "\n")
        self.out.flush()
        self.t_last_activity = t

    def finish(self, rc):
        if self.done:
            return
        self.done = True
        self.out.close()
        lat = [r["latency_s"] for r in self.recv if r["latency_s"] is not None]
        summ = {"frames_sent": len(self.sent), "outputs": len(self.recv), "ready_after_s": (self.t_ready - self.t_start) if self.t_ready else None,
                "latency_ms_sent_to_output": [round(1000 * x, 1) for x in lat],
                "publish_call_ms": [round(1000 * r["publish_call_s"], 1) for r in self.recv if r["publish_call_s"] is not None],
                "probe_arrival_after_send_ms": [round(1000 * r["probe_arrival_after_send_s"], 1) for r in self.recv if r["probe_arrival_after_send_s"] is not None],
                "output_after_probe_arrival_ms": [round(1000 * r["output_after_probe_arrival_s"], 1) for r in self.recv if r["output_after_probe_arrival_s"] is not None]}
        print("SUMMARY " + json.dumps(summ), flush=True)
        self.rc = rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-dir", required=True, help="directory with the six <CAM>.png")
    ap.add_argument("--calib", required=True, help="calibration preset json (cameras.<CAM>.intrinsics / T_ref_from_camera)")
    ap.add_argument("--out", required=True, help="JSONL file for the recorded DetectedObjects messages")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--period", type=float, default=0.5, help="seconds between frames")
    ap.add_argument("--topic-prefix", default="/nuscenes")
    ap.add_argument("--output-topic", default="/bboxes")
    ap.add_argument("--ready-timeout", type=float, default=1800.0, help="seconds to wait for the node (engine build!)")
    ap.add_argument("--drain-timeout", type=float, default=20.0)
    ap.add_argument("--settle", type=float, default=1.0)
    a = ap.parse_args()
    rclpy.init()
    n = Feeder(a)
    n.rc = None
    try:
        while rclpy.ok() and n.rc is None:
            rclpy.spin_once(n, timeout_sec=0.05)
    finally:
        rc = n.rc if n.rc is not None else 130
        n.destroy_node()
        rclpy.shutdown()
    ok = rc == 0 and len(n.sent) == len(n.recv) == a.frames
    sys.exit(0 if ok else (rc or 1))


if __name__ == "__main__":
    main()
