#!/usr/bin/env python3
"""test_p3_standin_node.py - a STAND-IN for the TT variant of the CenterPoint node, for the chip-free plumbing test of replay_cp.sh (test_replay_cp_plumbing.sh).
It is NOT the real node (that one is C++, autoware_lidar_centerpoint with backend: tt): it reads the same parameter file (backend, tt.server_url,
tt.request_timeout_ms), subscribes to the cloud with SensorDataQoS, looks up the TF map -> frame at the cloud stamp, POSTs the cloud as base64 float32 x,y,z in a
"stream" request to the server (the Phase 3 wire contract) and publishes the reply as autoware_perception_msgs/DetectedObjects (QoS reliable, depth 1) plus the
debug topics the real node publishes (processing_time_ms, cyclic_time_ms, pipeline_latency_ms and tt/roundtrip_ms, tt/server_total_ms, tt/request_bytes,
tt/num_points) and a /diagnostics status. Used with test_p3_fake_cp_server.py. Started by test_p3_standin.launch.xml with the node name, namespace and parameter
file of the real node. Needs rclpy, tf2_ros, numpy (the Autoware container).
"""
import base64
import json
import math
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import rclpy
import tf2_ros
from autoware_internal_debug_msgs.msg import Float64Stamped
from autoware_perception_msgs.msg import DetectedObject, DetectedObjects, ObjectClassification
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2

NS = "/perception/object_recognition/detection/centerpoint"
CLOUD = "/sensing/lidar/concatenated/pointcloud"
DT = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [0, 4, 8], "itemsize": 16})


class StandIn(Node):
    def __init__(self):
        super().__init__("lidar_centerpoint", automatically_declare_parameters_from_overrides=True)
        for name, default in (("backend", "tensorrt"), ("tt.server_url", ""), ("tt.request_timeout_ms", 150), ("model_path", "")):
            if not self.has_parameter(name):
                self.declare_parameter(name, default)
        self.backend = self.get_parameter("backend").value
        self.url = self.get_parameter("tt.server_url").value.rstrip("/")
        self.timeout = self.get_parameter("tt.request_timeout_ms").value / 1e3
        if self.backend != "tt":
            raise SystemExit("stand-in node: only backend tt is implemented (got %r)" % self.backend)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.sub = self.create_subscription(PointCloud2, CLOUD, self.on_cloud, qos_profile_sensor_data)
        self.pub = self.create_publisher(DetectedObjects, NS + "/objects", QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                                                                                    history=HistoryPolicy.KEEP_LAST))
        self.dbg = {}       # created lazily at the first published frame, like the DebugPublisher of the real node
        self.diag = self.create_publisher(DiagnosticArray, "/diagnostics", 1)
        self.last_cb = None
        self.first = True
        self.last_stamp = None
        self.n_ok = self.n_fail = self.n_skip = 0
        self.get_logger().info("stand-in node up: backend %s, server %s, timeout %.0f ms" % (self.backend, self.url, self.timeout * 1e3))

    def put(self, key, stamp, v):
        if key not in self.dbg:
            self.dbg[key] = self.create_publisher(Float64Stamped, NS + "/lidar_centerpoint/debug/" + key, 1)
        m = Float64Stamped()
        m.stamp = stamp
        m.data = float(v)
        self.dbg[key].publish(m)

    def on_cloud(self, msg):
        t0 = time.perf_counter()
        if self.pub.get_subscription_count() < 1:
            return                                     # like the real node: nothing while nobody listens
        if msg.point_step != 16 or len(msg.fields) != 6:
            self.get_logger().error("Expected PointXYZIRC (point_step 16)", once=True)
            return
        try:
            tf = self.tf_buffer.lookup_transform("map", msg.header.frame_id, msg.header.stamp, Duration(seconds=0.05))
        except Exception as e:      # noqa: BLE001
            self.n_skip += 1
            self.get_logger().warn("Fail to preprocess and skip to detect: %s" % str(e)[:80], throttle_duration_sec=2.0)
            return
        arr = np.frombuffer(bytes(msg.data), dtype=DT)
        xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype("<f4")
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        reset = self.first or (self.last_stamp is not None and stamp_s < self.last_stamp)
        self.first, self.last_stamp = False, stamp_s
        t = tf.transform
        body = json.dumps({"points": {"format": "bin", "data": base64.b64encode(xyz.tobytes()).decode(), "fields": ["x", "y", "z"], "dtype": "float32",
                                      "frame_id": msg.header.frame_id},
                           "stream": {"id": self.get_fully_qualified_name(), "timestamp_s": float("%.17g" % stamp_s),
                                      "T_world_from_ego": {"translation": [t.translation.x, t.translation.y, t.translation.z],
                                                           "rotation_xyzw": [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]}, "reset": bool(reset)},
                           "params": {"iou_nms_threshold": 1.0, "remap_classes": False}}).encode()
        t1 = time.perf_counter()
        try:
            req = urllib.request.Request(self.url + "/predict", data=body, headers={"Content-Type": "application/json"})
            reply = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=self.timeout).read().decode())
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.n_fail += 1
            self.get_logger().error("Inference failed: tt: no reply within %.0f ms (%s)" % (self.timeout * 1e3, type(e).__name__))
            return
        rtt = (time.perf_counter() - t1) * 1e3
        out = DetectedObjects()
        out.header = msg.header
        for d in reply["detections"]:
            o = DetectedObject()
            o.existence_probability = float(d["score"])
            c = ObjectClassification()
            c.label, c.probability = int(d["label_id"]), 1.0
            o.classification = [c]
            o.kinematics.pose_with_covariance.pose.position.x, o.kinematics.pose_with_covariance.pose.position.y, o.kinematics.pose_with_covariance.pose.position.z = d["center"]
            q = o.kinematics.pose_with_covariance.pose.orientation
            q.x, q.y, q.z, q.w = 0.0, 0.0, math.sin(d["yaw"] / 2.0), math.cos(d["yaw"] / 2.0)
            o.kinematics.orientation_availability = 1 if int(d["label_id"]) in (1, 2, 3, 4) else 0
            o.shape.type = 0
            o.shape.dimensions.x, o.shape.dimensions.y, o.shape.dimensions.z = d["size"]
            out.objects.append(o)
        self.pub.publish(out)
        self.n_ok += 1
        now = self.get_clock().now()
        st = now.to_msg()
        self.put("processing_time_ms", st, (time.perf_counter() - t0) * 1e3)
        if self.last_cb is not None:
            self.put("cyclic_time_ms", st, (t0 - self.last_cb) * 1e3)
        self.last_cb = t0
        self.put("pipeline_latency_ms", st, (now.nanoseconds - (msg.header.stamp.sec * 10 ** 9 + msg.header.stamp.nanosec)) / 1e6)
        self.put("tt/roundtrip_ms", st, rtt)
        self.put("tt/server_total_ms", st, reply["timing_ms"]["total"])
        self.put("tt/request_bytes", st, len(body))
        self.put("tt/num_points", st, len(xyz))
        da = DiagnosticArray()
        da.header.stamp = st
        s = DiagnosticStatus()
        s.name, s.message, s.level = "lidar_centerpoint: centerpoint_trt", "OK", DiagnosticStatus.OK
        da.status = [s]
        self.diag.publish(da)


def main():
    rclpy.init(args=sys.argv)
    node = StandIn()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info("stand-in node ends: %d ok, %d failed, %d skipped (no TF)" % (node.n_ok, node.n_fail, node.n_skip))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
