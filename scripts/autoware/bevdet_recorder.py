#!/usr/bin/env python3
"""bevdet_recorder.py - probe recorder of the BEVDet replay (Phase 3c; runs INSIDE the Autoware container, rclpy).

Next to `ros2 bag record /bboxes` (the format compare_detections.py reads, storage time = wall receive time) this writes two JSON-lines files that the
host side (bevdet_trt_guard.py, stdlib only) reads without ROS, with full-precision object fields and a receive timestamp per message:

  bboxes.jsonl   one line per autoware_perception_msgs/DetectedObjects message on --objects-topic, in arrival order:
                 {"kind":"objects","idx":N,"stamp_ns":header.stamp in ns,"frame_id":..,"t_recv_wall":time.time(),"t_recv_mono":time.monotonic(),
                  "n":len(objects),"objects":[{"label","score"(existence_probability),"cls_prob","x","y","z","qx","qy","qz","qw","l","w","h",
                  "vx","vy","vz"(twist.linear),"wz"(twist.angular.z),"has_twist","orient_av"}...]}
  images.jsonl   one line per image message of the six camera topics (the node's inputs; best-effort depth-1 raw subscriptions, NOT deserialised:
                 only the header stamp is read from the CDR bytes, so the probe costs one memcpy per image):
                 {"cam":"CAM_FRONT",...,"stamp_ns":..,"t_recv_wall":..,"t_recv_mono":..,"bytes":N}
Both files are flushed per line. The probe never publishes. It stops on SIGINT/SIGTERM (and when --max-seconds is over).

  python3 bevdet_recorder.py --out-dir DIR [--objects-topic /bboxes] [--topic-prefix /nuscenes] [--no-images] [--max-seconds S]
"""
import argparse
import json
import os
import signal
import struct
import sys
import time

import rclpy
from autoware_perception_msgs.msg import DetectedObjects
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]


def cdr_stamp_ns(raw):
    """header.stamp of a serialised sensor_msgs/Image (CDR: 4 byte encapsulation header, then int32 sec, uint32 nanosec)."""
    if len(raw) < 12:
        return None
    little = raw[1] & 1
    sec, nsec = struct.unpack("<iI" if little else ">iI", raw[4:12])
    return sec * 10 ** 9 + nsec


class Recorder(Node):
    def __init__(self, a):
        super().__init__("bevdet_recorder")
        self.fo = open(os.path.join(a.out_dir, "bboxes.jsonl"), "w", buffering=1)
        self.fi = None if a.no_images else open(os.path.join(a.out_dir, "images.jsonl"), "w", buffering=1)
        self.n_obj = 0
        self.n_img = 0
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=50)
        self.create_subscription(DetectedObjects, a.objects_topic, self.on_objs, qos)
        if self.fi is not None:
            iq = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=1)
            for c in CAMS:
                self.create_subscription(Image, f"{a.topic_prefix}/{c}/image", (lambda raw, c=c: self.on_img(c, raw)), iq, raw=True)

    def on_objs(self, m):
        tw, tm = time.time(), time.monotonic()
        objs = []
        for o in m.objects:
            p = o.kinematics.pose_with_covariance.pose
            t = o.kinematics.twist_with_covariance.twist
            cl = list(o.classification)
            objs.append({
                "label": int(cl[0].label) if cl else -1, "score": float(o.existence_probability), "cls_prob": float(cl[0].probability) if cl else 0.0,
                "x": p.position.x, "y": p.position.y, "z": p.position.z,
                "qx": p.orientation.x, "qy": p.orientation.y, "qz": p.orientation.z, "qw": p.orientation.w,
                "l": o.shape.dimensions.x, "w": o.shape.dimensions.y, "h": o.shape.dimensions.z,
                "vx": t.linear.x, "vy": t.linear.y, "vz": t.linear.z, "wz": t.angular.z,
                "has_twist": bool(o.kinematics.has_twist), "orient_av": int(o.kinematics.orientation_availability), "n_cls": len(cl)})
        self.fo.write(json.dumps({"kind": "objects", "idx": self.n_obj, "stamp_ns": m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec,
                                  "frame_id": m.header.frame_id, "t_recv_wall": tw, "t_recv_mono": tm, "n": len(objs), "objects": objs}) + "\n")
        self.n_obj += 1

    def on_img(self, cam, raw):
        tw, tm = time.time(), time.monotonic()
        self.fi.write(json.dumps({"cam": cam, "stamp_ns": cdr_stamp_ns(raw), "t_recv_wall": tw, "t_recv_mono": tm, "bytes": len(raw)}) + "\n")
        self.n_img += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--objects-topic", default="/bboxes")
    ap.add_argument("--topic-prefix", default="/nuscenes")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rclpy.init()
    node = Recorder(a)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    t0 = time.monotonic()
    print(f"bevdet_recorder: up (objects {a.objects_topic}, images {'off' if a.no_images else a.topic_prefix + '/<CAM>/image'})", flush=True)
    while not stop["flag"] and (a.max_seconds <= 0 or time.monotonic() - t0 < a.max_seconds):
        rclpy.spin_once(node, timeout_sec=0.05)
    print(f"bevdet_recorder: stopping, {node.n_obj} objects messages, {node.n_img} image messages", flush=True)
    node.fo.close()
    if node.fi:
        node.fi.close()
    node.destroy_node()
    try:
        rclpy.shutdown()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
