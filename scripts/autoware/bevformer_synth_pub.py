#!/usr/bin/env python3
"""bevformer_synth_pub.py - feed the STOCK autoware_tensorrt_bevformer node the TT package's synthetic six-camera sample and record its output (Phase 3d smoke test).

Runs INSIDE the Autoware container (rclpy), on wall time. Topics: the node's launch defaults (/nuscenes/<CAM>/image, /nuscenes/<CAM>/camera_info, /nuscenes/can_bus) and the output
/tensorrt_bevformer/output_boxes. What it publishes: a static TF (base_link <- six cameras from the calibration preset, base_link <- LIDAR_TOP at (0, 0, 1.84) rotated as the
nuScenes lidar, world <- base_link identity), the six camera_info every 0.5 s, and per frame (every --period s) one KinematicState (identity pose) and the six images, all with the SAME
stamp (= now) so the node's ApproximateTime synchroniser releases the set at once. Every frame carries the same pixels and the ego does not move, so frame 1 has use_prev_bev = 0 and
frames 2.. have use_prev_bev = 1 with a zero ego delta (what the references of bevformer_trt_smoke.sh compute).
Records one JSON line per DetectedObjects message (--out): idx, frame_id, stamp_ns, wall_recv, send_wall (of the frame whose stamp the message carries), n, objects[] with
label (Autoware ObjectClassification), score (= classification[0].probability: this node never sets existence_probability), existence, x, y, z, yaw, l, w, h, vx, vy.
Exit codes: 0 every frame answered, 2 no subscriber appeared, 3 fewer outputs than frames (the number received is logged).
"""
import argparse, json, math, os, sys, time
import cv2, numpy as np, rclpy
from autoware_localization_msgs.msg import KinematicState
from autoware_perception_msgs.msg import DetectedObjects
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

CAMS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
T_BASE_FROM_VIRTUAL_LIDAR = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 1.84], [0, 0, 0, 1.0]])


def rot_to_quat(r):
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


def tf_msg(parent, child, T, stamp):
    qx, qy, qz, qw = rot_to_quat(T[:3, :3])
    m = TransformStamped()
    m.header.stamp = stamp; m.header.frame_id = parent; m.child_frame_id = child
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, T[:3, 3])
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = qx, qy, qz, qw
    return m


class Feeder(Node):
    def __init__(self, a):
        super().__init__("bevformer_synth_pub")
        self.a = a
        self.calib = json.load(open(a.calib))["cameras"]
        self.imgs = {c: cv2.imread(os.path.join(a.sample_dir, c + ".png"), cv2.IMREAD_COLOR) for c in CAMS}
        self.h, self.w = self.imgs[CAMS[0]].shape[:2]
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)
        P = a.topic_prefix
        self.img_pubs = {c: self.create_publisher(Image, f"{P}/{c}/image", qos) for c in CAMS}
        self.info_pubs = {c: self.create_publisher(CameraInfo, f"{P}/{c}/camera_info", qos) for c in CAMS}
        self.can_pub = self.create_publisher(KinematicState, f"{P}/can_bus", qos)
        self.tf_bc = StaticTransformBroadcaster(self)
        st = self.get_clock().now().to_msg()
        msgs = [tf_msg("base_link", c, np.array(self.calib[c]["T_ref_from_camera"], np.float64), st) for c in CAMS]
        msgs.append(tf_msg("base_link", "LIDAR_TOP", T_BASE_FROM_VIRTUAL_LIDAR, st))
        msgs.append(tf_msg("world", "base_link", np.eye(4), st))
        self.tf_bc.sendTransform(msgs)
        self.info_msgs = {c: self.make_info(c) for c in CAMS}
        self.create_timer(0.5, self.pub_info)
        out_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=50)
        self.create_subscription(DetectedObjects, a.output_topic, self.on_objs, out_qos)
        self.out = open(a.out, "w"); self.recv = []; self.sent = 0; self.sent_by_stamp = {}
        self.t_start = time.time(); self.t_ready = None; self.last_send = 0.0
        self.create_timer(0.05, self.tick)

    def make_info(self, c):
        K = np.array(self.calib[c]["intrinsics"], dtype=np.float64)
        m = CameraInfo(); m.header.frame_id = c; m.width, m.height = self.w, self.h
        m.k = [float(x) for x in K.flatten()]
        m.p = [K[0, 0], 0.0, K[0, 2], 0.0, 0.0, K[1, 1], K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
        m.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; m.distortion_model = "plumb_bob"; m.d = [0.0] * 5
        return m

    def pub_info(self):
        now = self.get_clock().now().to_msg()
        for c in CAMS:
            self.info_msgs[c].header.stamp = now; self.info_pubs[c].publish(self.info_msgs[c])

    def send_frame(self):
        stamp = self.get_clock().now().to_msg()
        k = KinematicState(); k.header.stamp = stamp; k.header.frame_id = "world"; k.child_frame_id = "base_link"
        k.pose_with_covariance.pose.orientation.w = 1.0
        self.can_pub.publish(k)
        for c in CAMS:
            m = Image(); m.header.stamp = stamp; m.header.frame_id = c; m.height, m.width = self.h, self.w
            m.encoding = "bgr8"; m.step = self.w * 3; m.data = self.imgs[c].tobytes()
            self.img_pubs[c].publish(m)
        self.sent_by_stamp[stamp.sec * 10 ** 9 + stamp.nanosec] = time.time()
        self.sent += 1; self.last_send = time.time()

    def tick(self):
        t = time.time()
        if self.t_ready is None:
            if all(self.img_pubs[c].get_subscription_count() > 0 for c in CAMS) and self.can_pub.get_subscription_count() > 0:
                self.t_ready = t; self.get_logger().info(f"subscribers ready after {t - self.t_start:.1f} s"); time.sleep(1.0)
            elif t - self.t_start > self.a.ready_timeout:
                self.get_logger().error("no subscribers"); self.finish(2)
            return
        if self.sent < self.a.frames and t - self.last_send >= self.a.period:
            self.send_frame()
        if self.sent >= self.a.frames and len(self.recv) >= self.a.frames:
            self.finish(0)
        elif self.sent >= self.a.frames and t - self.last_send > self.a.drain_timeout:
            self.get_logger().error(f"got {len(self.recv)} of {self.a.frames}"); self.finish(3)

    def on_objs(self, msg):
        objs = []
        for o in msg.objects:
            p = o.kinematics.pose_with_covariance.pose; q = p.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            d = o.shape.dimensions; tw = o.kinematics.twist_with_covariance.twist
            objs.append({"label": int(o.classification[0].label) if o.classification else -1, "score": float(o.classification[0].probability) if o.classification else -1.0, "existence": float(o.existence_probability),
                         "x": p.position.x, "y": p.position.y, "z": p.position.z, "yaw": yaw, "l": d.x, "w": d.y, "h": d.z,
                         "vx": tw.linear.x, "vy": tw.linear.y})
        sns = msg.header.stamp.sec * 10 ** 9 + msg.header.stamp.nanosec
        rec = {"idx": len(self.recv), "frame_id": msg.header.frame_id, "stamp_ns": sns, "wall_recv": time.time(), "send_wall": self.sent_by_stamp.get(sns), "n": len(objs), "objects": objs}
        self.recv.append(rec); self.out.write(json.dumps(rec) + "\n"); self.out.flush()

    def finish(self, code):
        self.out.close(); self.get_logger().info(f"done code={code}"); os._exit(code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", default="/sample")
    ap.add_argument("--calib", default="/sample/synthetic_6cam.json")
    ap.add_argument("--topic-prefix", default="/nuscenes"); ap.add_argument("--output-topic", default="/tensorrt_bevformer/output_boxes")
    ap.add_argument("--frames", type=int, default=2); ap.add_argument("--period", type=float, default=2.0)
    ap.add_argument("--ready-timeout", type=float, default=600); ap.add_argument("--drain-timeout", type=float, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rclpy.init(); n = Feeder(a)
    try: rclpy.spin(n)
    except SystemExit: pass
if __name__ == "__main__": main()
