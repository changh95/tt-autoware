#!/usr/bin/env python3
"""meteor_node.py - METEOR (TIER IV's camera-only driving network, AutowareFoundation/meteor v157) served on a Tenstorrent
p150 (changh95/meteor-p150), as an Autoware perception + planning node for a PandaSet replay.

Runs INSIDE the Autoware container (ROS 2 Humble, rclpy). There is no Autoware package for METEOR, so this node is the
integration: it subscribes to the six camera topics of a pandaset_to_bag.py bag (--track both --image-format compressed),
sends every complete camera set to the METEOR server (POST /predict) and publishes the answer as Autoware messages:

  /perception/object_recognition/detection/meteor/objects   autoware_perception_msgs/DetectedObjects  (base_link)
  /perception/object_recognition/meteor/objects              autoware_perception_msgs/PredictedObjects (base_link; METEOR's
                                                             agent futures, 0.5-3 s, vehicles that are not stationary)
  /planning/meteor/trajectory                                autoware_planning_msgs/Trajectory (map; METEOR's selected ego
                                                             path, 6 points at 0.5 s from the ego, speed from the spacing)
  /meteor/plan_modes                                         visualization_msgs/MarkerArray (the three plan modes, base_link)
  /meteor/lane/road, /meteor/lane/markings                   sensor_msgs/PointCloud2 x y z rgb (the BEV lane map, base_link)
  /meteor/debug/front_image                                  sensor_msgs/Image bgr8 960x540 (front camera: path, boxes, light)
  /meteor/debug/cameras                                      sensor_msgs/Image bgr8 1152x432 (the six inputs, 2D boxes)
  /meteor/overlay                                            rviz_2d_overlay_msgs/OverlayText (counts, light, plan, timing)
  /meteor/ego_marker                                         visualization_msgs/MarkerArray (the ego car, base_link)
  /meteor/box_fill                                           visualization_msgs/MarkerArray (translucent 3D boxes, base_link)

The rig mapping, the virtual front-narrow crop and the resize are in meteor_lib.py. METEOR predicts no box height, no z
and no velocity: boxes are drawn with assumed heights (1.6 m vehicle, 1.7 m VRU) standing on the road, velocity 0.
Classes: VEHICLE -> CAR, VRU (pedestrians and cyclists) -> PEDESTRIAN.

Pacing: one request in flight. A set that completes while a request runs waits; a newer set replaces it (counted as
skipped). Replay the bag slower than real time (run_meteor_demo.sh --rate) so that every frame is processed.
Stream: METEOR's host temporal state (seg fusion, yaw smoothing, plan-mode hysteresis) is keyed by a stream id; a jump
of the camera stamps (a new bag) starts a new stream with reset.

USAGE (inside the container, sourced ROS + Autoware):
  python3 /ttaw_scripts/meteor_node.py --server-url http://tt-model-meteor-p150-fast:20000 --seq-label 019 \
      --log /ttaw_out/meteor_frames.jsonl --ros-args -p use_sim_time:=true
  --profile-label TEXT   what the overlay calls the serve profile (default: read from the server's /info, else "fast")
  --jpeg-quality Q       JPEG quality of the 768x432 camera images sent (default 95); --png sends lossless PNG instead
  --timeout S            HTTP timeout per request (default 5)
"""
from __future__ import annotations

import argparse
import array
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
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import rclpy
from autoware_perception_msgs.msg import (DetectedObject, DetectedObjects, ObjectClassification, PredictedObject,
                                          PredictedObjects, PredictedPath, Shape)
from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Point, Pose
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from rviz_2d_overlay_msgs.msg import OverlayText
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, Header
from unique_identifier_msgs.msg import UUID
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meteor_lib as ML  # noqa: E402

FRONT_OUT_W, FRONT_OUT_H = 960, 540
SET_SPREAD_MAX_S = 0.15        # PandaSet's six cameras of one frame span 81 ms (back -100 ms .. right -19 ms of the lidar)
STREAM_JUMP_S = 1.0            # a camera stamp that goes back, or forward by more than this, starts a new stream


def pose_msg(x: float, y: float, z: float, yaw: float) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    qx, qy, qz, qw = ML.yaw_quat(yaw)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
    return p


def tf_to_mat(t) -> np.ndarray:
    tr, q = t.transform.translation, t.transform.rotation
    return ML.transform_matrix((tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w))


def color(r: float, g: float, b: float, a: float = 1.0) -> ColorRGBA:
    c = ColorRGBA()
    c.r, c.g, c.b, c.a = float(r), float(g), float(b), float(a)
    return c


def duration_msg(s: float) -> DurationMsg:
    d = DurationMsg()
    d.sec = int(math.floor(s))
    d.nanosec = int(round((s - math.floor(s)) * 1e9))
    return d


class MeteorNode(Node):
    def __init__(self, a: argparse.Namespace):
        super().__init__("meteor_tt")
        self.a = a
        u = urllib.parse.urlparse(a.server_url)
        self.host, self.port = u.hostname, u.port or 80
        self.conn: Optional[http.client.HTTPConnection] = None
        self.buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30))
        self.listener = tf2_ros.TransformListener(self.buffer, self)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST)
        self.latest: Dict[str, Tuple[int, bytes]] = {}
        self.done_ns: Dict[str, int] = {s: -1 for s in ML.BAG_SLOTS}
        self.K: Dict[str, np.ndarray] = {}
        self.odom: list = []
        self.lock = threading.Condition()
        self.pending = None
        self.stop = False
        self.dropped = 0
        self.failed = 0
        self.frames = 0
        self.stream_n = 0
        self.stream_last_s: Optional[float] = None
        self.frame_in_stream = 0
        self.rtts: list = []
        self.static: Dict[str, np.ndarray] = {}
        self.pool = ThreadPoolExecutor(max_workers=len(ML.BAG_SLOTS))
        self.zero_png = cv2.imencode(".png", np.zeros((ML.NET_H, ML.NET_W, 3), np.uint8))[1].tobytes()
        for slot in ML.BAG_SLOTS:
            self.create_subscription(CompressedImage, f"/nuscenes/{slot}/image/compressed",
                                     lambda m, s=slot: self.on_image(s, m), rel)
            self.create_subscription(CameraInfo, f"/nuscenes/{slot}/camera_info", lambda m, s=slot: self.on_info(s, m), rel)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.on_odom, rel)
        lat = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.pub_det = self.create_publisher(DetectedObjects, "/perception/object_recognition/detection/meteor/objects", lat)
        self.pub_pred = self.create_publisher(PredictedObjects, "/perception/object_recognition/meteor/objects", lat)
        self.pub_traj = self.create_publisher(Trajectory, "/planning/meteor/trajectory", lat)
        self.pub_modes = self.create_publisher(MarkerArray, "/meteor/plan_modes", lat)
        self.pub_road = self.create_publisher(PointCloud2, "/meteor/lane/road", lat)
        self.pub_marks = self.create_publisher(PointCloud2, "/meteor/lane/markings", lat)
        self.pub_img = self.create_publisher(Image, "/meteor/debug/front_image", lat)
        self.pub_mosaic = self.create_publisher(Image, "/meteor/debug/cameras", lat)
        self.pub_text = self.create_publisher(OverlayText, "/meteor/overlay", lat)
        self.pub_ego = self.create_publisher(MarkerArray, "/meteor/ego_marker", lat)
        self.pub_fill = self.create_publisher(MarkerArray, "/meteor/box_fill", lat)
        self.log_f = open(a.log, "a", buffering=1) if a.log else None
        self.profile = a.profile_label or self.server_profile() or "fast"
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()
        self.get_logger().info(f"METEOR node ready: server {a.server_url} (profile {self.profile}), sequence label "
                               f"{a.seq_label}, waiting for the six cameras")

    # ------------------------------------------------------------ inputs
    def server_profile(self) -> Optional[str]:
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=3)
            c.request("GET", "/info")
            info = json.loads(c.getresponse().read() or b"{}")
            c.close()
            for k in ("profile", "serve_profile"):
                if isinstance(info.get(k), str):
                    return info[k]
            knobs = info.get("variant") or info.get("runtime_params") or {}
            if isinstance(knobs, dict) and isinstance(knobs.get("profile"), str):
                return knobs["profile"]
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"GET /info failed: {e}")
        return None

    def on_info(self, slot: str, m: CameraInfo) -> None:
        if slot not in self.K:
            self.K[slot] = np.array(m.k, dtype=np.float64).reshape(3, 3)
            self.get_logger().info(f"{slot}: K fx {m.k[0]:.1f}, {m.width}x{m.height}")

    def on_odom(self, m: Odometry) -> None:
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)
        with self.lock:
            self.odom.append((t, v))
            del self.odom[:-50]

    def speed_at(self, t: float) -> float:
        with self.lock:
            if not self.odom:
                return 0.0
            return min(self.odom, key=lambda e: abs(e[0] - t))[1]

    def on_image(self, slot: str, m: CompressedImage) -> None:
        ns = Time.from_msg(m.header.stamp).nanoseconds
        with self.lock:
            self.latest[slot] = (ns, bytes(m.data))
            if len(self.latest) < len(ML.BAG_SLOTS):
                return
            if any(self.latest[s][0] <= self.done_ns[s] for s in ML.BAG_SLOTS):
                return
            stamps = [self.latest[s][0] for s in ML.BAG_SLOTS]
            if (max(stamps) - min(stamps)) * 1e-9 > SET_SPREAD_MAX_S:
                return
            for s in ML.BAG_SLOTS:
                self.done_ns[s] = self.latest[s][0]
            if self.pending is not None:
                self.dropped += 1
            self.pending = dict(self.latest)
            self.lock.notify()

    # ------------------------------------------------------------ worker
    def work(self) -> None:
        while True:
            with self.lock:
                while self.pending is None and not self.stop:
                    self.lock.wait(0.5)
                if self.stop:
                    return
                cams, self.pending = self.pending, None
            try:
                self.process(cams)
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    self.failed += 1
                self.get_logger().error(f"frame failed: {type(e).__name__}: {e}")

    def static_tf(self, slot: str) -> np.ndarray:
        if slot not in self.static:
            self.static[slot] = tf_to_mat(self.buffer.lookup_transform("base_link", slot, Time(),
                                                                       timeout=Duration(seconds=2.0)))
        return self.static[slot]

    def post(self, body: bytes) -> dict:
        for attempt in (0, 1):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.a.timeout)
                self.conn.request("POST", "/predict", body, {"Content-Type": "application/json"})
                r = self.conn.getresponse()
                data = r.read()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
                return json.loads(data)
            except (http.client.HTTPException, ConnectionError, OSError):
                if self.conn is not None:
                    self.conn.close()
                self.conn = None
                if attempt:
                    raise
        raise RuntimeError("unreachable")

    def process(self, cams: Dict[str, Tuple[int, bytes]]) -> None:
        if any(s not in self.K for s in ML.BAG_SLOTS):
            self.get_logger().warn("camera_info missing for some cameras, frame skipped")
            return
        t_start = time.monotonic()
        stamp_ns = cams[ML.NARROW_SOURCE][0]
        stamp = Time(nanoseconds=stamp_ns)
        t = stamp_ns * 1e-9
        T_map_base = tf_to_mat(self.buffer.lookup_transform("map", "base_link", stamp, timeout=Duration(seconds=0.5)))
        reset = self.stream_last_s is None or t < self.stream_last_s or t - self.stream_last_s > STREAM_JUMP_S
        if reset:
            self.stream_n += 1
            self.frame_in_stream = 0
        self.stream_last_s = t
        self.frame_in_stream += 1
        enc = [cv2.IMWRITE_PNG_COMPRESSION, 1] if self.a.png else [cv2.IMWRITE_JPEG_QUALITY, self.a.jpeg_quality]
        ext = ".png" if self.a.png else ".jpg"
        images, Ks, Ts, smalls = {}, {}, {}, {}
        front_full = None

        def prep(slot):   # decode, resize, encode one camera (cv2 releases the GIL: the six run in parallel)
            img = cv2.imdecode(np.frombuffer(cams[slot][1], dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"{slot}: JPEG did not decode")
            small = cv2.resize(img, (ML.NET_W, ML.NET_H), interpolation=cv2.INTER_AREA)
            res = {"img": img, "small": small, "enc": cv2.imencode(ext, small, enc)[1].tobytes()}
            if slot == ML.NARROW_SOURCE:
                h, w = img.shape[:2]
                (x0, y0, cw, ch), Kc = ML.narrow_crop(self.K[slot], (w, h))
                crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (ML.NET_W, ML.NET_H), interpolation=cv2.INTER_AREA)
                res.update(narrow=cv2.imencode(ext, crop, enc)[1].tobytes(), K_narrow=ML.scale_K(Kc, (cw, ch)))
            return slot, res

        for slot, res in self.pool.map(prep, ML.BAG_SLOTS):
            h, w = res["img"].shape[:2]
            name = ML.SLOT_MAP[slot]
            images[name] = res["enc"]
            smalls[name] = res["small"]
            Ks[name] = ML.scale_K(self.K[slot], (w, h))
            Ts[name] = self.static_tf(slot)
            if slot == ML.NARROW_SOURCE:
                front_full = res["img"]
                images["CAM_FRONT_NARROW"] = res["narrow"]
                Ks["CAM_FRONT_NARROW"] = res["K_narrow"]
                Ts["CAM_FRONT_NARROW"] = Ts[name]
        # CAM_BACK_NARROW: METEOR's absent camera = an all-zero image (PNG, so it stays exactly zero); the server replaces
        # its K and pose by the donor's (CAM_BACK_WIDE), sent here too because the HTTP route wants all eight entries
        images["CAM_BACK_NARROW"] = self.zero_png
        Ks["CAM_BACK_NARROW"] = Ks["CAM_BACK_WIDE"]
        Ts["CAM_BACK_NARROW"] = Ts["CAM_BACK_WIDE"]
        stream = ML.stream_entry(f"pandaset_{self.a.seq_label}_{self.stream_n}", reset, t, T_map_base)
        req = ML.build_request(images, Ks, Ts, self.speed_at(t), stream)
        body = json.dumps(req).encode()
        t0 = time.monotonic()
        prep_ms = (t0 - t_start) * 1e3
        resp = ML.parse_response(self.post(body))
        rtt = (time.monotonic() - t0) * 1e3
        with self.lock:
            self.rtts.append(rtt)
            self.frames += 1
        hdr = Header()
        hdr.stamp = stamp.to_msg()
        hdr.frame_id = "base_link"
        t1 = time.monotonic()
        self.publish(resp, hdr, T_map_base, front_full, smalls, rtt)
        pub_ms = (time.monotonic() - t1) * 1e3
        if self.log_f:
            rep = json.loads(ML.frame_report(resp, stamp=t, seq=self.a.seq_label, frame=self.frame_in_stream,
                                             round_trip_ms=rtt, request_bytes=len(body), dropped=self.dropped))
            rep.update(prep_ms=round(prep_ms, 1), publish_ms=round(pub_ms, 1), stream=self.stream_n)
            self.log_f.write(json.dumps(rep, sort_keys=True) + "\n")
        if self.frames == 1 or self.frames % 20 == 0:
            self.get_logger().info(f"frame {self.frames}: {len(resp['detections'])} objects, light "
                                   f"{resp['traffic_light'].get('state')}, round trip {rtt:.0f} ms, server "
                                   f"{resp['timing_ms'].get('total', 0):.0f} ms, skipped {self.dropped}")

    # ------------------------------------------------------------ outputs
    def publish(self, resp: dict, hdr: Header, T_map_base: np.ndarray, front_full: np.ndarray,
                smalls: Dict[str, np.ndarray], rtt: float) -> None:
        det = DetectedObjects()
        det.header = hdr
        pred = PredictedObjects()
        pred.header = hdr
        for o in resp["detections"]:
            h = ML.ASSUMED_HEIGHT.get(o["label"], 1.6)
            cls = ObjectClassification()
            cls.label = ObjectClassification.CAR if o["label"] == "VEHICLE" else ObjectClassification.PEDESTRIAN
            cls.probability = 1.0
            shape = Shape()
            shape.type = Shape.BOUNDING_BOX
            shape.dimensions.x, shape.dimensions.y, shape.dimensions.z = o["size"][0], o["size"][1], h
            pose = pose_msg(o["center"][0], o["center"][1], h / 2.0, o["yaw"])
            d = DetectedObject()
            d.existence_probability = o["score"]
            d.classification = [cls]
            d.kinematics.pose_with_covariance.pose = pose
            d.kinematics.orientation_availability = 1  # SIGN_UNKNOWN: METEOR's yaw has no reliable heading sign
            d.shape = shape
            det.objects.append(d)
            p = PredictedObject()
            p.object_id = UUID(uuid=list(uuid.uuid4().bytes))
            p.existence_probability = o["score"]
            p.classification = [cls]
            p.shape = shape
            p.kinematics.initial_pose_with_covariance.pose = pose
            if o["future"] and o["label"] == "VEHICLE" and not o["stationary"]:
                pts = [(o["center"][0], o["center"][1])] + [tuple(f) for f in o["future"]]
                hs = ML.heading_along(pts)
                path = PredictedPath()
                path.time_step = duration_msg(0.5)
                path.confidence = 1.0
                path.path = [pose_msg(x, y, h / 2.0, yaw) for (x, y), yaw in zip(pts, hs)]
                p.kinematics.predicted_paths = [path]
            pred.objects.append(p)
        self.pub_det.publish(det)
        self.pub_pred.publish(pred)
        fill = MarkerArray()
        clr = Marker()
        clr.header = hdr
        clr.action = Marker.DELETEALL
        fill.markers.append(clr)
        for i, o in enumerate(resp["detections"]):
            h = ML.ASSUMED_HEIGHT.get(o["label"], 1.6)
            m = Marker()
            m.header = hdr
            m.ns = "meteor_boxes"
            m.id = i
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose = pose_msg(o["center"][0], o["center"][1], h / 2.0, o["yaw"])
            m.scale.x, m.scale.y, m.scale.z = max(o["size"][0], 0.3), max(o["size"][1], 0.3), h
            m.color = color(1.0, 0.63, 0.12, 0.45) if o["label"] == "VEHICLE" else color(1.0, 0.27, 0.27, 0.6)
            fill.markers.append(m)
        self.pub_fill.publish(fill)

        plan = resp["plan"]
        tr = Trajectory()
        tr.header.stamp = hdr.stamp
        tr.header.frame_id = "map"
        for ts, x, y, z, yaw, v in ML.trajectory_to_map(T_map_base, resp["trajectory"], plan["dt"] or 0.5):
            q = TrajectoryPoint()
            q.time_from_start = duration_msg(ts)
            q.pose = pose_msg(x, y, z, yaw)
            q.longitudinal_velocity_mps = float(v)
            tr.points.append(q)
        self.pub_traj.publish(tr)

        ma = MarkerArray()
        clear = Marker()
        clear.header = hdr
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        for i, path in enumerate(plan["paths"]):
            m = Marker()
            m.header = hdr
            m.ns = "plan_modes"
            m.id = i
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            sel = i == plan["mode"]
            m.scale.x = 0.35 if sel else 0.15
            prob = plan["mode_probs"][i] if i < len(plan["mode_probs"]) else 0.0
            m.color = color(0.25, 1.0, 0.35, 0.95) if sel else color(0.85, 0.85, 0.85, 0.35 + 0.5 * prob)
            m.points = [Point(x=0.0, y=0.0, z=0.15)] + [Point(x=float(a), y=float(b), z=0.15) for a, b in path]
            ma.markers.append(m)
            if not sel:
                continue
            t = Marker()
            t.header = hdr
            t.ns = "plan_mode_prob"
            t.id = i
            t.type = Marker.TEXT_VIEW_FACING
            t.action = Marker.ADD
            if path:
                t.pose.position.x, t.pose.position.y, t.pose.position.z = path[-1][0], path[-1][1], 1.0
            t.pose.orientation.w = 1.0
            t.scale.z = 1.2
            t.color = color(0.25, 1.0, 0.35) if sel else color(0.85, 0.85, 0.85, 0.8)
            t.text = f"plan mode {i}: p {prob:.2f}"
            ma.markers.append(t)
        self.pub_modes.publish(ma)

        lane = ML.decode_lane(resp.get("lane"))
        # road 8 cm below base_link, markings 2 cm above, the path 10 cm above (trajectory_to_map): kept apart so the
        # translucent road never draws over the path
        for pub, classes, stride, z in ((self.pub_road, (1,), 2, -0.08), (self.pub_marks, (2, 3, 4, 5, 6, 7, 8), 1, 0.02)):
            if lane is None:     # no lane map in this answer: clear the display instead of leaving the last one
                xyz, cls = np.zeros((0, 3), np.float32), np.zeros(0, np.uint8)
            else:
                xyz, cls = ML.lane_cells(lane, classes, stride, z)
            pub.publish(self.cloud(hdr, xyz, ML.pack_rgb(cls)))

        if front_full is not None:
            small = cv2.resize(front_full, (FRONT_OUT_W, FRONT_OUT_H), interpolation=cv2.INTER_AREA)
            h0, w0 = front_full.shape[:2]
            K_img = ML.scale_K(self.K[ML.NARROW_SOURCE], (w0, h0), (FRONT_OUT_W, FRONT_OUT_H))
            ann = ML.annotate_front(small, K_img, self.static_tf(ML.NARROW_SOURCE), resp,
                                    (FRONT_OUT_W / ML.NET_W, FRONT_OUT_H / ML.NET_H))
            im = Image()
            im.header = hdr
            im.header.frame_id = ML.NARROW_SOURCE
            im.height, im.width, im.encoding, im.step = FRONT_OUT_H, FRONT_OUT_W, "bgr8", FRONT_OUT_W * 3
            im.data = array.array("B", ann.tobytes())   # array.array: rclpy's fast path (bytes are checked one by one)
            self.pub_img.publish(im)
        if smalls:
            self.pub_mosaic.publish(self.image(hdr, ML.mosaic(smalls, resp)))

        ot = OverlayText()
        ot.action = OverlayText.ADD
        ot.width, ot.height = 800, 150
        ot.horizontal_distance, ot.vertical_distance = 10, 10
        ot.horizontal_alignment, ot.vertical_alignment = OverlayText.LEFT, OverlayText.TOP
        ot.bg_color = color(0.05, 0.07, 0.09, 0.75)
        ot.fg_color = color(0.92, 0.95, 0.98, 1.0)
        ot.line_width = 2
        ot.text_size = 10.5
        ot.font = "DejaVu Sans Mono"
        ot.text = ML.summary_text(resp, seq=self.a.seq_label, frame=self.frame_in_stream, round_trip_ms=rtt,
                                  profile=self.profile, dropped=self.dropped)
        self.pub_text.publish(ot)

        eg = MarkerArray()
        body = Marker()
        body.header = hdr
        body.ns = "ego"
        body.id = 0
        body.type = Marker.CUBE
        body.action = Marker.ADD
        body.pose = pose_msg(1.35, 0.0, 0.8, 0.0)
        body.scale.x, body.scale.y, body.scale.z = 4.8, 1.95, 1.6
        body.color = color(0.95, 0.95, 0.95, 0.55)
        eg.markers.append(body)
        self.pub_ego.publish(eg)

    @staticmethod
    def image(hdr: Header, bgr: np.ndarray) -> Image:
        im = Image()
        im.header = hdr
        im.height, im.width = bgr.shape[:2]
        im.encoding, im.step = "bgr8", bgr.shape[1] * 3
        im.data = array.array("B", np.ascontiguousarray(bgr).tobytes())
        return im

    @staticmethod
    def cloud(hdr: Header, xyz: np.ndarray, rgb: np.ndarray) -> PointCloud2:
        c = PointCloud2()
        c.header = hdr
        c.height, c.width = 1, len(xyz)
        c.fields = [PointField(name=n, offset=o, datatype=PointField.FLOAT32, count=1)
                    for n, o in (("x", 0), ("y", 4), ("z", 8), ("rgb", 12))]
        c.is_bigendian = False
        c.point_step, c.row_step = 16, 16 * len(xyz)
        c.is_dense = True
        c.data = array.array("B", ML.cloud_bytes(xyz, rgb))
        return c

    def summary(self) -> dict:
        with self.lock:
            r = sorted(self.rtts)
            frames, dropped, failed, streams = self.frames, self.dropped, self.failed, self.stream_n
        pct = (lambda q: round(r[min(len(r) - 1, int(q * len(r)))], 1) if r else None)
        return {"frames": frames, "skipped_sets": dropped, "failed": failed, "streams": streams,
                "round_trip_ms": {"p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99), "max": r[-1] if r else None}}


def main() -> int:
    argv = remove_ros_args(sys.argv)[1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server-url", default="http://tt-model-meteor-p150-fast:20000")
    ap.add_argument("--seq-label", default="pandaset")
    ap.add_argument("--log", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--profile-label", default="")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--timeout", type=float, default=5.0)
    a = ap.parse_args(argv)
    rclpy.init(args=sys.argv)
    node = MeteorNode(a)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    try:
        while rclpy.ok() and not done.is_set():
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    with node.lock:
        node.stop = True
        node.lock.notify()
    node.worker.join(timeout=10)
    node.pool.shutdown(wait=False)
    if node.conn is not None:
        node.conn.close()
    if node.log_f:
        node.log_f.close()
    s = node.summary()
    node.get_logger().info(f"summary: {json.dumps(s)}")
    if a.summary:
        with open(a.summary, "w") as f:
            json.dump(s, f, indent=1)
    node.destroy_node()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
