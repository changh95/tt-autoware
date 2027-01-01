#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""meteor2_autoware_node.py - Native Autoware ROS 2 Humble node streaming live driving scenes
to the BOS Eagle-N A0 METEOR-2 inference server (`POST /predict`) and publishing genuine
Autoware messages for RViz2.

Runs INSIDE `ghcr.io/autowarefoundation/autoware:universe-humble-2.0.0` (ROS 2 Humble, rclpy).

Published ROS 2 / Autoware Topics:
  /tf, /tf_static                                          30 Hz smooth Catmull-Rom ego pose + camera extrinsics
  /perception/object_recognition/detection/meteor/objects  autoware_perception_msgs/DetectedObjects (base_link)
  /perception/object_recognition/meteor/objects            autoware_perception_msgs/PredictedObjects (base_link)
  /planning/meteor/trajectory                              autoware_planning_msgs/Trajectory (map, 6 s horizon)
  /meteor/plan_modes                                       visualization_msgs/MarkerArray (6 s green band + alt modes)
  /meteor/lane/road, /meteor/lane/markings                 sensor_msgs/PointCloud2 (x y z rgb, base_link)
  /meteor/occupancy                                        sensor_msgs/PointCloud2 (3D foreground voxels, base_link)
  /meteor/ego_marker                                       visualization_msgs/MarkerArray (Autoware Lexus .dae)
  /meteor_demo/logged_path                                 nav_msgs/Path (yellow actual 6 s driven trajectory)
  /meteor/debug/front_image                                sensor_msgs/Image (bgr8 960x540 annotated front camera)
  /meteor/debug/cameras                                    sensor_msgs/Image (bgr8 2x4 8-camera surround mosaic)
  /meteor/overlay_title, /meteor/overlay                   rviz_2d_overlay_msgs/OverlayText (BOS Eagle-N A0 HUD)
"""
from __future__ import annotations

import argparse
import array
from collections import deque
import gc
import http.client
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from autoware_perception_msgs.msg import (
    DetectedObject,
    DetectedObjects,
    ObjectClassification,
    PredictedObject,
    PredictedObjects,
    PredictedPath,
    Shape,
)
from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
from builtin_interfaces.msg import Duration as DurationMsg, Time as TimeMsg
from geometry_msgs.msg import Point, Pose, PoseStamped, TransformStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args
from rviz_2d_overlay_msgs.msg import OverlayText
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from unique_identifier_msgs.msg import UUID
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meteor2_rviz_lib as RL  # noqa: E402

FRONT_OUT_W, FRONT_OUT_H = 960, 540
DEFAULT_EGO_MESH = "package://autoware_sample_vehicle_description/mesh/lexus.dae"


def _hdr(stamp: TimeMsg, frame_id: str) -> Header:
    h = Header()
    h.stamp = stamp
    h.frame_id = frame_id
    return h


def _col(r: float, g: float, b: float, a: float = 1.0) -> ColorRGBA:
    c = ColorRGBA()
    c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
    return c


def _pose(x: float, y: float, z: float, yaw: float) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    qx, qy, qz, qw = RL.yaw_quat(yaw)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
    return p


def _dur(s: float) -> DurationMsg:
    d = DurationMsg()
    d.sec = int(math.floor(s))
    d.nanosec = int(round((s - math.floor(s)) * 1e9))
    return d


class PersistentHttpClient:
    """Persistent HTTP keep-alive POST client with 1 automatic reconnect retry."""

    def __init__(self, url: str, timeout_s: float = 10.0):
        self.url = url.rstrip("/")
        u = urllib.parse.urlparse(self.url)
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or (443 if u.scheme == "https" else 80)
        self.timeout_s = float(timeout_s)
        self._conn: Optional[http.client.HTTPConnection] = None

    def post_predict(self, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], float, int]:
        body = json.dumps(payload).encode("utf-8")
        t0 = time.monotonic()
        for attempt in (0, 1):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
                self._conn.request("POST", "/predict", body, {"Content-Type": "application/json"})
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    if resp.status >= 500:
                        self.close()
                    raise RuntimeError(f"POST {self.url}/predict -> HTTP {resp.status}: {raw[:300]!r}")
                rtt_ms = (time.monotonic() - t0) * 1e3
                return json.loads(raw), rtt_ms, len(body)
            except (http.client.HTTPException, ConnectionError, TimeoutError, OSError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None


class Meteor2AutowareNode(Node):
    def __init__(self, args: argparse.Namespace, scenes: List[Dict[str, Any]]):
        super().__init__("meteor2_bos_autoware")
        self.args = args
        self.scenes = scenes
        self.http = PersistentHttpClient(args.server_url, timeout_s=args.timeout)
        self.tf_br = TransformBroadcaster(self)
        self.tf_static_br = StaticTransformBroadcaster(self)

        qos = QoSProfile(
            depth=2,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.pub_det = self.create_publisher(DetectedObjects, "/perception/object_recognition/detection/meteor/objects", qos)
        self.pub_pred = self.create_publisher(PredictedObjects, "/perception/object_recognition/meteor/objects", qos)
        self.pub_traj = self.create_publisher(Trajectory, "/planning/meteor/trajectory", qos)
        self.pub_modes = self.create_publisher(MarkerArray, "/meteor/plan_modes", qos)
        self.pub_road = self.create_publisher(PointCloud2, "/meteor/lane/road", qos)
        self.pub_marks = self.create_publisher(PointCloud2, "/meteor/lane/markings", qos)
        self.pub_occ = self.create_publisher(PointCloud2, "/meteor/occupancy", qos)
        self.pub_ego = self.create_publisher(MarkerArray, "/meteor/ego_marker", qos)
        self.pub_logged = self.create_publisher(PathMsg, "/meteor_demo/logged_path", qos)
        self.pub_front = self.create_publisher(Image, "/meteor/debug/front_image", qos)
        self.pub_mosaic = self.create_publisher(Image, "/meteor/debug/cameras", qos)
        self.pub_title = self.create_publisher(OverlayText, "/meteor/overlay_title", qos)
        self.pub_text = self.create_publisher(OverlayText, "/meteor/overlay", qos)

        self.cond = threading.Condition()
        self.pending: Optional[Dict[str, Any]] = None
        self.stop_evt = threading.Event()
        self.player_done = threading.Event()

        self.frames_ok = 0
        self.dropped = 0
        self.failed = 0
        self.loops_completed = 0
        # Bounded rolling windows keep RAM strictly O(1) during all-day (10+ hour) infinite-loop exhibition runs
        self.rtts: deque = deque(maxlen=4096)
        self.dev_ms_list: deque = deque(maxlen=4096)
        self.max_rtt_ms = 0.0
        self.max_dev_ms = 0.0
        self.per_scene: Dict[str, Dict[str, Any]] = {}

        self.io_pool = ThreadPoolExecutor(max_workers=8)
        self.out_pool = ThreadPoolExecutor(max_workers=1)
        self.out_job = None

        self.log_dir = Path(args.log_dir) if args.log_dir else None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_files: Dict[str, Any] = {}
        self._log_bytes: Dict[str, int] = {}
        self._max_jsonl_bytes = 10 * 1024 * 1024  # 10 MiB rotate cap (~20 MiB max disk across multi-day runs)

        self.worker = threading.Thread(target=self._infer_loop, daemon=True)
        self.player = threading.Thread(target=self._play_loop, daemon=True)
        self.worker.start()
        self.player.start()
        self.get_logger().info(
            f"METEOR2 Autoware node ready: scenes={[s['name'] for s in scenes]}, "
            f"server={args.server_url}, rate={args.rate}, loop={args.loop}, overlay_w={args.overlay_width}"
        )

    def _write_jsonl(self, scene_name: str, line: str) -> None:
        if self.log_dir is None:
            return
        path = self.log_dir / f"frames_{scene_name}.jsonl"
        f = self._log_files.get(scene_name)
        if f is None:
            f = open(path, "a", buffering=1, encoding="utf-8")
            self._log_files[scene_name] = f
            self._log_bytes[scene_name] = path.stat().st_size if path.exists() else 0
        encoded_len = len(line.encode("utf-8"))
        if self._log_bytes[scene_name] + encoded_len > self._max_jsonl_bytes:
            f.close()
            bak = self.log_dir / f"frames_{scene_name}.jsonl.1"
            try:
                path.replace(bak)
            except OSError:
                pass
            f = open(path, "w", buffering=1, encoding="utf-8")
            self._log_files[scene_name] = f
            self._log_bytes[scene_name] = 0
        f.write(line)
        self._log_bytes[scene_name] += encoded_len

    def _write_summary_snapshot(self) -> None:
        if self.log_dir is None:
            return
        try:
            tmp = self.log_dir / "summary.json.tmp"
            tmp.write_text(json.dumps(self.summary(), indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.log_dir / "summary.json")
        except OSError:
            pass

    def _publish_static(self, sc: Dict[str, Any], stamp: TimeMsg) -> None:
        tfs = []
        for cam, T in sc["T_ego_cam"].items():
            qx, qy, qz, qw = RL.mat_to_quat(T[:3, :3])
            t = TransformStamped()
            t.header = _hdr(stamp, "base_link")
            t.child_frame_id = cam
            t.transform.translation.x = float(T[0, 3])
            t.transform.translation.y = float(T[1, 3])
            t.transform.translation.z = float(T[2, 3])
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = qx, qy, qz, qw
            tfs.append(t)
        self.tf_static_br.sendTransform(tfs)

    def _publish_ego_mesh(self) -> None:
        zero_stamp = TimeMsg()
        eg = MarkerArray()
        car = Marker(header=_hdr(zero_stamp, "base_link"), ns="ego", id=0, type=Marker.MESH_RESOURCE, action=Marker.ADD)
        car.pose = _pose(RL.EGO_LEXUS_X_OFFSET, 0.0, 0.0, 0.0)
        qx, qy, qz, qw = RL.mat_to_quat(RL.matmul3(
            RL.quat_to_mat(0.0, 0.0, 1.0, 0.0),
            RL.quat_to_mat(math.sin(math.pi / 4.0), 0.0, 0.0, math.cos(math.pi / 4.0)),
        ))
        car.pose.orientation.x, car.pose.orientation.y, car.pose.orientation.z, car.pose.orientation.w = qx, qy, qz, qw
        car.scale.x = car.scale.y = car.scale.z = 1.0
        car.mesh_resource = self.args.ego_mesh
        car.mesh_use_embedded_materials = True
        car.color = _col(0.0, 0.0, 0.0, 0.0)
        car.frame_locked = True
        eg.markers.append(car)
        self.pub_ego.publish(eg)

    def _publish_tf(self, stamp: TimeMsg, x: float, y: float, yaw: float) -> None:
        t = TransformStamped()
        t.header = _hdr(stamp, "map")
        t.child_frame_id = "base_link"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), 0.0
        qx, qy, qz, qw = RL.yaw_quat(yaw)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = qx, qy, qz, qw
        self.tf_br.sendTransform(t)

    def _publish_logged_path(self, gt_future: Any) -> None:
        zero_stamp = TimeMsg()
        pm = PathMsg(header=_hdr(zero_stamp, "base_link"))
        if gt_future is not None:
            pts = [(0.0, 0.0)]
            for row in gt_future:
                if math.isfinite(float(row[0])) and math.isfinite(float(row[1])):
                    pts.append((float(row[0]), float(row[1])))
            hs = RL.heading_along(pts)
            for (gx, gy), gh in zip(pts, hs):
                pm.poses.append(PoseStamped(header=_hdr(zero_stamp, "base_link"), pose=_pose(gx, gy, 0.12, gh)))
        self.pub_logged.publish(pm)

    def _play_loop(self) -> None:
        loop_num = 0
        # Brief pause so RViz2 finishes subscribing to all topics before frame 0 arrives
        time.sleep(1.5)
        try:
            while not self.stop_evt.is_set() and rclpy.ok():
                loop_num += 1
                for sc in self.scenes:
                    if self.stop_evt.is_set() or not rclpy.ok():
                        break
                    frames = sc["frames"]
                    if not frames:
                        continue
                    dt_real = sc["dt"] / max(0.05, self.args.rate)
                    tf_sub = max(1, int(round(dt_real * 30.0)))
                    smooth = RL.interp_poses_cubic(sc["poses_xyy"], sub=tf_sub)
                    stamp0 = self.get_clock().now().to_msg()
                    self._publish_static(sc, stamp0)
                    self._publish_ego_mesh()
                    gc.collect()
                    self.get_logger().info(
                        f"playing scene '{sc['name']}' ({len(frames)} frames, dt={sc['dt']:.2f}s, "
                        f"tf_sub={tf_sub}, loop={loop_num})"
                    )

                    for i, fr in enumerate(frames):
                        if self.stop_evt.is_set() or not rclpy.ok():
                            break
                        t_frame0 = time.monotonic()
                        x, y, yaw = fr["pose_xyy"]
                        self._publish_tf(self.get_clock().now().to_msg(), x, y, yaw)

                        gt_future = RL.future_path(sc["pose"], i, sc["dt"], n=12) if sc["has_gt_path"] else None
                        self._publish_logged_path(gt_future)

                        # Queue frame for BOS Eagle-N A0 inference worker (latest wins if busy)
                        item = {
                            "scene": sc,
                            "frame": fr,
                            "index": i,
                            "total": len(frames),
                            "loop": loop_num,
                            "gt_future": gt_future,
                            "T_map_base": RL.pose_to_T(x, y, yaw, 0.0),
                        }
                        with self.cond:
                            if self.pending is not None:
                                self.dropped += 1
                            self.pending = item
                            self.cond.notify()

                        # Smooth 30 Hz sub-frame TF interpolation between 5 Hz camera frames
                        if i + 1 < len(frames):
                            for sub_k in range(1, tf_sub):
                                target_t = t_frame0 + dt_real * (sub_k / tf_sub)
                                rem = target_t - time.monotonic()
                                if rem > 0.0:
                                    if self.stop_evt.wait(rem):
                                        break
                                if self.stop_evt.is_set() or not rclpy.ok():
                                    break
                                sx, sy, syaw = smooth[i * tf_sub + sub_k]
                                self._publish_tf(self.get_clock().now().to_msg(), sx, sy, syaw)
                        rem_end = (t_frame0 + dt_real) - time.monotonic()
                        if rem_end > 0.0:
                            self.stop_evt.wait(rem_end)

                    # Let the last frame of the scene finish rendering before switching scenes
                    if not self.stop_evt.is_set():
                        self.stop_evt.wait(0.35)
                if not self.stop_evt.is_set() and rclpy.ok():
                    with self.cond:
                        self.loops_completed = loop_num
                    self._write_summary_snapshot()
                if not self.args.loop:
                    break
        finally:
            self.player_done.set()
            with self.cond:
                self.cond.notify_all()
            self.get_logger().info("scene playback complete")

    @staticmethod
    def _read_and_decode(cam_path: Tuple[str, str]) -> Tuple[str, bytes, Any]:
        cam, p = cam_path
        raw = Path(p).read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"failed to decode {cam} from {p}")
        return cam, raw, img

    def _infer_loop(self) -> None:
        while True:
            with self.cond:
                while self.pending is None and not self.stop_evt.is_set() and not self.player_done.is_set():
                    self.cond.wait(0.25)
                if self.pending is None:
                    if self.stop_evt.is_set() or self.player_done.is_set():
                        return
                    continue
                item = self.pending
                self.pending = None
                dropped_snap = self.dropped

            try:
                t0 = time.monotonic()
                sc = item["scene"]
                fr = item["frame"]
                idx = item["index"]

                futs = [self.io_pool.submit(self._read_and_decode, (c, fr["imgs"][c])) for c in RL.METEOR2_CAMERAS]
                img_bytes: Dict[str, bytes] = {}
                img_bgr: Dict[str, Any] = {}
                for fut in futs:
                    c, raw, bgr = fut.result()
                    img_bytes[c] = raw
                    img_bgr[c] = bgr

                acc = RL.causal_acc(sc["v0"], idx, sc["dt"])
                eh = RL.ego_hist(sc["pose"], idx, sc["dt"])
                rt = RL.route_input(sc["pose"], idx, use_route=self.args.use_route)
                req = RL.build_predict_request(
                    img_bytes,
                    sc["calib_payload"],
                    ego_speed=fr["v0"],
                    acc=acc,
                    ego_hist_vec=eh,
                    route_vec=rt,
                )
                prep_ms = (time.monotonic() - t0) * 1e3
                raw_resp, rtt_ms, nbytes = self.http.post_predict(req)
                if self.stop_evt.is_set() or not rclpy.ok():
                    return
                resp = RL.parse_response(raw_resp)
                with self.cond:
                    self.frames_ok += 1
                    frames_n = self.frames_ok
                    self.rtts.append(rtt_ms)
                    if rtt_ms > self.max_rtt_ms:
                        self.max_rtt_ms = rtt_ms
                    dev_ms = float(resp["timing_ms"].get("device", float("nan")))
                    if math.isfinite(dev_ms):
                        self.dev_ms_list.append(dev_ms)
                        if dev_ms > self.max_dev_ms:
                            self.max_dev_ms = dev_ms
                    st = self.per_scene.setdefault(
                        sc["name"], {"frames": 0, "rtts": deque(maxlen=4096), "devs": deque(maxlen=4096)}
                    )
                    st["frames"] += 1
                    st["rtts"].append(rtt_ms)
                    if math.isfinite(dev_ms):
                        st["devs"].append(dev_ms)

                if self.out_job is not None:
                    self.out_job.result()
                self.out_job = self.out_pool.submit(
                    self._publish_frame, item, resp, img_bgr, rtt_ms, prep_ms, nbytes, dropped_snap, frames_n
                )
            except Exception as exc:  # noqa: BLE001
                if self.stop_evt.is_set() or not rclpy.ok():
                    return
                with self.cond:
                    self.failed += 1
                    fail_n = self.failed
                self.get_logger().error(f"inference frame failed (#{fail_n}): {type(exc).__name__}: {exc}")
                try:
                    self.pub_title.publish(self._overlay(RL.title_text("reconnecting"), 10, 10, self.args.overlay_width, 32, 13.5, (1.0, 0.9, 0.4, 1.0)))
                    self.pub_text.publish(self._overlay(
                        f"[RECONNECTING] {self.args.server_url}\n{type(exc).__name__}: {exc}",
                        10, 44, self.args.overlay_width, 84, 10.0, (1.0, 0.55, 0.35, 1.0),
                    ))
                except Exception:  # noqa: BLE001
                    pass
                self.stop_evt.wait(0.5)

    def _publish_frame(
        self,
        item: Dict[str, Any],
        resp: Dict[str, Any],
        img_bgr: Dict[str, Any],
        rtt_ms: float,
        prep_ms: float,
        nbytes: int,
        dropped_snap: int,
        frames_n: int,
    ) -> None:
        try:
            t_pub0 = time.monotonic()
            sc = item["scene"]
            fr = item["frame"]
            idx = item["index"]
            zero_stamp = TimeMsg()
            now_stamp = self.get_clock().now().to_msg()

            def hb() -> Header:
                return _hdr(zero_stamp, "base_link")

            # 1. Autoware DetectedObjects & PredictedObjects (3D bounding boxes + future paths)
            det = DetectedObjects(header=hb())
            pred = PredictedObjects(header=hb())
            for o in resp["detections"]:
                h = RL.ASSUMED_HEIGHT.get(o["label"], 1.6)
                cls = ObjectClassification()
                cls.label = ObjectClassification.CAR if o["label"] == "VEHICLE" else ObjectClassification.PEDESTRIAN
                cls.probability = 1.0
                shape = Shape()
                shape.type = Shape.BOUNDING_BOX
                shape.dimensions.x, shape.dimensions.y, shape.dimensions.z = float(o["size"][0]), float(o["size"][1]), float(h)

                d = DetectedObject()
                d.existence_probability = float(o["score"])
                d.classification = [cls]
                d.kinematics.pose_with_covariance.pose = _pose(o["center"][0], o["center"][1], h / 2.0, o["yaw"])
                d.kinematics.orientation_availability = 1
                d.shape = shape
                det.objects.append(d)

                p = PredictedObject()
                p.object_id = UUID(uuid=list(uuid.uuid4().bytes))
                p.existence_probability = float(o["score"])
                p.classification = [cls]
                p.shape = shape
                p.kinematics.initial_pose_with_covariance.pose = _pose(o["center"][0], o["center"][1], h / 2.0, o["yaw"])
                if o["future"] and o["label"] == "VEHICLE" and not o["stationary"]:
                    pts = [(o["center"][0], o["center"][1])] + [tuple(f) for f in o["future"]]
                    hs = RL.heading_along(pts)
                    path = PredictedPath()
                    path.time_step = _dur(0.5)
                    path.confidence = 1.0
                    path.path = [_pose(px, py, h / 2.0, pyaw) for (px, py), pyaw in zip(pts, hs)]
                    p.kinematics.predicted_paths = [path]
                pred.objects.append(p)
            self.pub_det.publish(det)
            self.pub_pred.publish(pred)

            # 2. Autoware Trajectory (map frame, 6 s horizon)
            plan = resp["plan"]
            path_sel = resp.get("trajectory_6s") or resp["trajectory"]
            paths = plan.get("paths_6s") or plan["paths"]
            tr = Trajectory(header=_hdr(now_stamp, "map"))
            for ts, x, y, z, yaw, v in RL.trajectory_to_map(item["T_map_base"], path_sel, plan["dt"] or 0.5):
                q = TrajectoryPoint()
                q.time_from_start = _dur(ts)
                q.pose = _pose(x, y, z, yaw)
                q.longitudinal_velocity_mps = float(v)
                tr.points.append(q)
            self.pub_traj.publish(tr)

            # 3. 6 s Plan Ribbon + Centerline + Waypoint Spheres + Alternate Modes (base_link)
            ma = MarkerArray()
            ma.markers.append(Marker(header=hb(), action=Marker.DELETEALL))
            sel_path = [(0.0, 0.0)] + [tuple(p) for p in path_sel]
            band = Marker(header=hb(), ns="plan_band", id=0, type=Marker.TRIANGLE_LIST, action=Marker.ADD)
            band.frame_locked = True
            band.pose.orientation.w = 1.0
            band.scale.x = band.scale.y = band.scale.z = 1.0
            band.color = _col(0.18, 0.90, 0.38, 0.72)
            band.points = [Point(x=px, y=py, z=pz) for px, py, pz in RL.ribbon(sel_path, 1.8, 0.10)]
            ma.markers.append(band)

            line = Marker(header=hb(), ns="plan_line", id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
            line.frame_locked = True
            line.pose.orientation.w = 1.0
            line.scale.x = 0.22
            line.color = _col(0.55, 1.0, 0.65, 1.0)
            line.points = [Point(x=float(px), y=float(py), z=0.14) for px, py in sel_path]
            ma.markers.append(line)

            dots = Marker(header=hb(), ns="plan_steps", id=0, type=Marker.SPHERE_LIST, action=Marker.ADD)
            dots.frame_locked = True
            dots.pose.orientation.w = 1.0
            dots.scale.x = dots.scale.y = dots.scale.z = 0.55
            dots.color = _col(0.55, 1.0, 0.65, 1.0)
            dots.points = [Point(x=float(px), y=float(py), z=0.20) for px, py in sel_path[1:]]
            ma.markers.append(dots)

            for i_m, mpath in enumerate(paths):
                if i_m == plan["mode"] or not mpath:
                    continue
                prob = plan["mode_probs"][i_m] if i_m < len(plan["mode_probs"]) else 0.0
                m = Marker(header=hb(), ns="plan_other_modes", id=i_m, type=Marker.LINE_STRIP, action=Marker.ADD)
                m.frame_locked = True
                m.pose.orientation.w = 1.0
                m.scale.x = 0.12
                m.color = _col(0.80, 0.85, 0.90, 0.25 + 0.5 * prob)
                m.points = [Point(x=0.0, y=0.0, z=0.12)] + [Point(x=float(a), y=float(b), z=0.12) for a, b in mpath]
                ma.markers.append(m)
            self.pub_modes.publish(ma)

            # 4. BEV Lane Map PointClouds (road areas + crisp lane markings)
            lane = RL.decode_lane(resp.get("lane"))
            for pub, classes, stride, z in (
                (self.pub_road, RL.LANE_AREAS, 2, -0.08),
                (self.pub_marks, RL.LANE_LINES, 1, 0.0),
            ):
                if lane is None:
                    xyz, cls = np.zeros((0, 3), np.float32), np.zeros(0, np.uint8)
                else:
                    xyz, cls = RL.lane_cells(lane, classes, stride, z)
                pub.publish(self._cloud(hb(), xyz, RL.pack_rgb_table(cls, RL.LANE_RGB)))

            # 5. 3D Semantic Occupancy PointCloud2 (foreground voxels)
            occ = RL.decode_occupancy(resp.get("occupancy"))
            if occ is None:
                occ_xyz, occ_cls = np.zeros((0, 3), np.float32), np.zeros(0, np.uint8)
            else:
                occ_xyz, occ_cls = RL.occupancy_cells(occ)
            occ_voxels = len(occ_xyz)
            self.pub_occ.publish(self._cloud(hb(), occ_xyz, RL.pack_rgb_table(occ_cls, RL.OCC_RGB)))

            # 6. Annotated Front Camera (960x540) + 8-Camera 2x4 Surround Mosaic
            front = img_bgr["CAM_FRONT_WIDE"]
            h0, w0 = front.shape[:2]
            front_out = cv2.resize(
                front,
                (FRONT_OUT_W, FRONT_OUT_H),
                interpolation=cv2.INTER_AREA if w0 > FRONT_OUT_W else cv2.INTER_LINEAR,
            )
            K_img = RL.scale_K(sc["K"]["CAM_FRONT_WIDE"], (w0, h0), (FRONT_OUT_W, FRONT_OUT_H))
            ann = RL.annotate_front(
                front_out,
                K_img,
                sc["T_ego_cam"]["CAM_FRONT_WIDE"],
                resp,
                (FRONT_OUT_W / float(w0), FRONT_OUT_H / float(h0)),
            )
            self.pub_front.publish(self._image(_hdr(now_stamp, "CAM_FRONT_WIDE"), ann))

            mos = RL.mosaic(img_bgr, resp, tile=(288, 162))
            self.pub_mosaic.publish(self._image(_hdr(now_stamp, "CAM_FRONT_WIDE"), mos))

            # 7. BOS Eagle-N A0 HUD Overlay
            ade_3s = RL.path_ade(resp["trajectory"], item["gt_future"], n=6)
            ov_w = self.args.overlay_width
            title_sz = 13.0 if ov_w >= 760 else 11.0
            body_sz = 9.5 if ov_w >= 760 else 8.5
            self.pub_title.publish(self._overlay(
                RL.title_text(resp.get("form") or "gather"), 10, 10, ov_w, 32, title_sz, (1.0, 1.0, 1.0, 1.0)
            ))
            self.pub_text.publish(self._overlay(
                RL.summary_text(
                    resp,
                    scene=sc["label"],
                    frame=idx + 1,
                    total_frames=item["total"],
                    speed_mps=fr["v0"],
                    round_trip_ms=rtt_ms,
                    dropped=dropped_snap,
                    data_note=sc["data_note"],
                    occ_voxels=occ_voxels,
                    ade_3s=ade_3s,
                    has_gt_path=sc["has_gt_path"],
                ),
                10, 44, ov_w, 126, body_sz, (0.86, 0.91, 0.96, 1.0),
            ))

            pub_ms = (time.monotonic() - t_pub0) * 1e3
            if self.log_dir is not None:
                rec = {
                    "scene": sc["name"],
                    "frame": idx,
                    "loop": item["loop"],
                    "n_det": len(resp["detections"]),
                    "n_vehicle": sum(1 for o in resp["detections"] if o["label"] == "VEHICLE"),
                    "occ_voxels": occ_voxels,
                    "traffic_light": resp["traffic_light"].get("state"),
                    "plan_mode": plan["mode"],
                    "ade_3s_m": round(ade_3s, 3) if ade_3s is not None else None,
                    "timing_ms": resp["timing_ms"],
                    "round_trip_ms": round(rtt_ms, 1),
                    "prep_ms": round(prep_ms, 1),
                    "publish_ms": round(pub_ms, 1),
                    "request_bytes": nbytes,
                    "skipped": dropped_snap,
                }
                self._write_jsonl(sc["name"], json.dumps(rec, sort_keys=True) + "\n")

            if frames_n == 1 or frames_n % 50 == 0:
                t_ms = resp["timing_ms"]
                self.get_logger().info(
                    f"frame {frames_n} (loop {item['loop']}, {sc['name']} #{idx + 1}/{item['total']}): "
                    f"{len(resp['detections'])} objs, {occ_voxels} occ, light={resp['traffic_light'].get('state')}, "
                    f"device={t_ms.get('device', 0):.1f}ms, server={t_ms.get('total', 0):.1f}ms, "
                    f"rtt={rtt_ms:.1f}ms, skipped={dropped_snap}"
                )
        except Exception as exc:  # noqa: BLE001
            with self.cond:
                self.failed += 1
            self.get_logger().error(f"publish failed: {type(exc).__name__}: {exc}")

    @staticmethod
    def _overlay(text: str, x: int, y: int, w: int, h: int, size: float, fg: Tuple[float, float, float, float]) -> OverlayText:
        ot = OverlayText()
        ot.action = OverlayText.ADD
        ot.width, ot.height = int(w), int(h)
        ot.horizontal_distance, ot.vertical_distance = int(x), int(y)
        ot.horizontal_alignment, ot.vertical_alignment = OverlayText.LEFT, OverlayText.TOP
        ot.bg_color = _col(0.03, 0.05, 0.08, 0.76)
        ot.fg_color = _col(*fg)
        ot.line_width = 2
        ot.text_size = float(size)
        ot.font = "DejaVu Sans"
        ot.text = text
        return ot

    @staticmethod
    def _image(hdr: Header, bgr: Any) -> Image:
        im = Image()
        im.header = hdr
        im.height, im.width = int(bgr.shape[0]), int(bgr.shape[1])
        im.encoding, im.step = "bgr8", int(bgr.shape[1]) * 3
        im.data = array.array("B", np.ascontiguousarray(bgr).tobytes())
        return im

    @staticmethod
    def _cloud(hdr: Header, xyz: Any, rgb: Any) -> PointCloud2:
        c = PointCloud2()
        c.header = hdr
        c.height, c.width = 1, len(xyz)
        c.fields = [
            PointField(name=n, offset=o, datatype=PointField.FLOAT32, count=1)
            for n, o in (("x", 0), ("y", 4), ("z", 8), ("rgb", 12))
        ]
        c.is_bigendian = False
        c.point_step, c.row_step = 16, 16 * len(xyz)
        c.is_dense = True
        c.data = array.array("B", RL.cloud_bytes(xyz, rgb))
        return c

    def summary(self) -> Dict[str, Any]:
        with self.cond:
            r = sorted(self.rtts)
            d = sorted(self.dev_ms_list)
            frames, dropped, failed = self.frames_ok, self.dropped, self.failed
            loops = self.loops_completed
            max_d = round(self.max_dev_ms, 1) if d else None
            max_r = round(self.max_rtt_ms, 1) if r else None
            per_sc = {}
            for k, v in self.per_scene.items():
                rs, ds = sorted(v["rtts"]), sorted(v["devs"])
                per_sc[k] = {
                    "frames": v["frames"],
                    "rtt_p50_ms": round(rs[len(rs) // 2], 1) if rs else None,
                    "device_p50_ms": round(ds[len(ds) // 2], 1) if ds else None,
                }
        pct = lambda arr, q: round(arr[min(len(arr) - 1, int(q * len(arr)))], 1) if arr else None
        return {
            "frames": frames,
            "loops_completed": loops,
            "skipped": dropped,
            "failed": failed,
            "device_ms": {"p50": pct(d, 0.5), "p90": pct(d, 0.9), "max": max_d},
            "round_trip_ms": {"p50": pct(r, 0.5), "p90": pct(r, 0.9), "max": max_r},
            "per_scene": per_sc,
        }

    def shutdown(self) -> None:
        self.stop_evt.set()
        with self.cond:
            self.cond.notify_all()
        self.player.join(timeout=5)
        self.worker.join(timeout=10)
        if self.out_job is not None:
            try:
                self.out_job.result(timeout=5)
            except Exception:  # noqa: BLE001
                pass
        self.io_pool.shutdown(wait=False)
        self.out_pool.shutdown(wait=True)
        self.http.close()
        for f in self._log_files.values():
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass


def main() -> int:
    argv = remove_ros_args(sys.argv)[1:]
    ap = argparse.ArgumentParser(description="METEOR-2 BOS Eagle-N A0 native Autoware RViz2 node")
    ap.add_argument("--server-url", default="http://host.docker.internal:20000")
    ap.add_argument("--scenes-dir", type=Path, default=Path("/demo_scenes"))
    ap.add_argument("--scenes", nargs="+", default=["kitscenes_frankfurt"])
    ap.add_argument("--synthetic", action="store_true", help="Play bundled synthetic_8cam offline sample")
    ap.add_argument("--sample-json", type=Path, default=Path("/demo_samples/synthetic_8cam.json"))
    ap.add_argument("--calib-dir", type=Path, default=Path("/demo_calib"))
    ap.add_argument("--rate", type=float, default=1.0, help="Replay speed multiplier (1.0 = real-time 5 Hz)")
    ap.add_argument("--loop", action="store_true", help="Loop scenes continuously until SIGTERM/SIGINT")
    ap.add_argument("--use-route", action="store_true", help="Pass driven route oracle into METEOR-2 6s head")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--ego-mesh", default=DEFAULT_EGO_MESH)
    ap.add_argument("--overlay-width", type=int, default=780)
    ap.add_argument("--log-dir", default="/demo_out")
    args = ap.parse_args(argv)

    if args.synthetic:
        scenes = [RL.load_synthetic_scene(args.sample_json, calib_dir=args.calib_dir)]
    else:
        scenes = [RL.load_meteor_scene(args.scenes_dir, s) for s in args.scenes]

    rclpy.init(args=sys.argv)
    node = Meteor2AutowareNode(args, scenes)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    try:
        while rclpy.ok() and not done.is_set() and not (node.player_done.is_set() and not node.worker.is_alive()):
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    node.shutdown()
    s = node.summary()
    node.get_logger().info(f"summary: {json.dumps(s)}")
    if args.log_dir:
        (Path(args.log_dir) / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    node.destroy_node()
    rclpy.try_shutdown()
    return 0 if s["frames"] > 0 and s["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
