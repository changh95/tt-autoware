#!/usr/bin/env python3
"""meteor_node.py - METEOR (TIER IV's camera-only driving network, AutowareFoundation/meteor v157) served on a Tenstorrent
p150 (changh95/meteor-p150), as an Autoware perception + planning node for a camera replay. ``--model meteor2``: METEOR 2
(AutowareFoundation/meteor2 v1.0, changh95/METEOR-2-p150): the same outputs, plus the ego inputs METEOR 2 takes (v0,
acc and the 0.5 s ego history from the odometry seen so far; no route), the 6 s path as the trajectory and the 3D
occupancy on /meteor/occupancy (sensor_msgs/PointCloud2 x y z rgb, base_link: occupied voxels of the obstacle,
vehicle, two-wheeler, pedestrian and pole / sign classes; meteor_lib.OCC_SHOWN).

Runs INSIDE the Autoware container (ROS 2 Humble, rclpy). There is no Autoware package for METEOR, so this node is the
integration: it subscribes to the camera topics of a replay, sends every complete camera set to the METEOR server
(POST /predict) and publishes the answer as Autoware messages. Two rigs (meteor_lib.RIGS):
  --rig meteor    TIER IV's eight-camera rig (AutowareFoundation/meteor-demo-scenes, meteor_scene_to_bag.py): METEOR's domain;
                  /sensing/camera/<CAM>/image_raw/compressed, the 768x432 JPEGs are sent as they are
  --rig pandaset  six PandaSet cameras (pandaset_to_bag.py --track both --image-format compressed) + a virtual front narrow:
                  outside METEOR's training data

Outputs (stamp = the front camera's stamp):
  /perception/object_recognition/detection/meteor/objects   autoware_perception_msgs/DetectedObjects  (base_link)
  /perception/object_recognition/meteor/objects              autoware_perception_msgs/PredictedObjects (base_link; METEOR's
                                                             agent futures, 0.5-3 s, vehicles that are not stationary)
  /planning/meteor/trajectory                                autoware_planning_msgs/Trajectory (map; METEOR's selected ego
                                                             path, 6 points at 0.5 s from the ego, speed from the spacing)
  /meteor/plan_modes                                         visualization_msgs/MarkerArray (the selected plan as a band, the
                                                             other two modes as thin lines, base_link)
  /meteor/lane/road, /meteor/lane/markings                   sensor_msgs/PointCloud2 x y z rgb (the BEV lane map, base_link)
  /meteor/debug/front_image                                  sensor_msgs/Image bgr8 960x540 (front camera: path, boxes, light)
  /meteor/debug/cameras                                      sensor_msgs/Image bgr8 (all inputs as sent, with METEOR's 2D boxes)
  /meteor/overlay_title, /meteor/overlay                     rviz_2d_overlay_msgs/OverlayText
  /meteor/ego_marker                                         visualization_msgs/MarkerArray (Autoware's Lexus model, base_link)

METEOR predicts no box height, no z and no velocity: boxes are drawn with assumed heights (1.6 m vehicle, 1.7 m VRU)
standing on the road, velocity 0. Classes: VEHICLE -> CAR, VRU (pedestrians and cyclists) -> PEDESTRIAN.
Pacing: one request in flight. A set that completes while a request runs waits; a newer set replaces it (counted as
skipped). Stream: METEOR's host temporal state (seg fusion, yaw smoothing, plan-mode hysteresis) is keyed by a stream id; a
jump of the camera stamps (a new bag) starts a new stream with reset.

USAGE (inside the container, sourced ROS + Autoware):
  python3 /ttaw_scripts/meteor_node.py --rig meteor --server-url http://tt-model-meteor-p150-fast:20000 \
      --scene "TIER IV valday" --log /ttaw_out/frames_valday.jsonl --ros-args -p use_sim_time:=true
  --profile-label TEXT   what the title calls the serve profile (default fast)
  --param K=V            a METEOR post-processing parameter sent with every request (e.g. vehicle_threshold=0.35)
  --data-note TEXT       the overlay's line about the data (run_meteor_demo.sh sets it per scene)
  --jpeg-quality Q       JPEG quality of images the node re-encodes (pandaset rig; default 95); --png sends lossless PNG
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
STREAM_JUMP_S = 1.0            # a camera stamp that goes back, or forward by more than this, starts a new stream
EGO_MESH = "package://autoware_sample_vehicle_description/mesh/lexus.dae"


def pose_msg(x: float, y: float, z: float, yaw: float) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    qx, qy, qz, qw = ML.yaw_quat(yaw)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
    return p


def header(stamp, frame_id: str) -> Header:
    """A NEW header for every message: messages must never share one (a later frame_id change would move them all)."""
    h = Header()
    h.stamp = stamp
    h.frame_id = frame_id
    return h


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


def parse_params(items) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not k or not _:
            raise SystemExit(f"--param wants K=V, got {it!r}")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


class MeteorNode(Node):
    def __init__(self, a: argparse.Namespace):
        super().__init__("meteor_tt")
        self.a = a
        self.rig = ML.RIGS[a.rig]
        self.params = parse_params(a.param)
        u = urllib.parse.urlparse(a.server_url)
        self.host, self.port = u.hostname, u.port or 80
        self.conn: Optional[http.client.HTTPConnection] = None
        self.buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30))
        self.listener = tf2_ros.TransformListener(self.buffer, self)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST)
        self.latest: Dict[str, Tuple[int, bytes]] = {}
        self.done_ns: Dict[str, int] = {s: -1 for s in self.rig.slots}
        self.K: Dict[str, np.ndarray] = {}
        self.odom: list = []
        self.ego_hist = ML.EgoHistory(0.2) if a.model == "meteor2" else None   # METEOR 2's ego inputs (past only)
        self.lock = threading.Condition()
        self.pending = None
        self.stop = False
        self.dropped = 0
        self.failed = 0
        self.frames = 0
        self.lane_points: dict = {}       # points per lane cloud of the last frame (the frames log)
        self.stream_n = 0
        self.ego_stream = -1              # the stream the ego model was last sent in
        self.stream_last_s: Optional[float] = None
        self.frame_in_stream = 0
        self.rtts: list = []
        self.static: Dict[str, np.ndarray] = {}
        self.pool = ThreadPoolExecutor(max_workers=len(self.rig.slots))
        self.out_pool = ThreadPoolExecutor(max_workers=1)   # one frame's outputs while the next request runs (output())
        self.out_job = None
        self.zero_png = cv2.imencode(".png", np.zeros((ML.NET_H, ML.NET_W, 3), np.uint8))[1].tobytes()
        for slot in self.rig.slots:
            self.create_subscription(CompressedImage, self.rig.image_topic.format(slot=slot),
                                     lambda m, s=slot: self.on_image(s, m), rel)
            self.create_subscription(CameraInfo, self.rig.info_topic.format(slot=slot),
                                     lambda m, s=slot: self.on_info(s, m), rel)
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
        self.pub_title = self.create_publisher(OverlayText, "/meteor/overlay_title", lat)
        self.pub_text = self.create_publisher(OverlayText, "/meteor/overlay", lat)
        self.pub_ego = self.create_publisher(MarkerArray, "/meteor/ego_marker", lat)
        self.pub_occ = (self.create_publisher(PointCloud2, "/meteor/occupancy", lat)
                        if a.model == "meteor2" and not a.no_occupancy else None)
        self.log_f = open(a.log, "a", buffering=1) if a.log else None
        self.profile = a.profile_label
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()
        self.get_logger().info(f"METEOR node ready: model {a.model}, rig {self.rig.name}, server {a.server_url} "
                               f"(profile {self.profile}), "
                               f"scene {a.scene!r}, params {self.params}, waiting for {len(self.rig.slots)} cameras")

    # ------------------------------------------------------------ inputs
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
            if self.ego_hist is not None:
                q = m.pose.pose.orientation
                yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                self.ego_hist.add(t, m.pose.pose.position.x, m.pose.pose.position.y, yaw, m.twist.twist.linear.x)

    def speed_at(self, t: float) -> float:
        with self.lock:
            if not self.odom:
                return 0.0
            return min(self.odom, key=lambda e: abs(e[0] - t))[1]

    def on_image(self, slot: str, m: CompressedImage) -> None:
        ns = Time.from_msg(m.header.stamp).nanoseconds
        with self.lock:
            self.latest[slot] = (ns, bytes(m.data))
            if len(self.latest) < len(self.rig.slots):
                return
            if any(self.latest[s][0] <= self.done_ns[s] for s in self.rig.slots):
                return
            stamps = [self.latest[s][0] for s in self.rig.slots]
            if (max(stamps) - min(stamps)) * 1e-9 > self.rig.spread_s:
                return
            for s in self.rig.slots:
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

    def prep(self, slot: str, data: bytes, ext: str, enc: list) -> Tuple[str, dict]:
        """Decode one camera; the bytes to send (as they are when the image already has the network size and is a JPEG),
        the 768x432 image (for drawing) and, for the virtual narrow camera, its crop. cv2 releases the GIL: the
        cameras run in parallel."""
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"{slot}: JPEG did not decode")
        h, w = img.shape[:2]
        if (w, h) == (ML.NET_W, ML.NET_H) and data[:2] == b"\xff\xd8":
            small, enc_bytes = img, data
        else:
            small = cv2.resize(img, (ML.NET_W, ML.NET_H), interpolation=cv2.INTER_AREA)
            enc_bytes = cv2.imencode(ext, small, enc)[1].tobytes()
        res = {"img": img, "small": small, "enc": enc_bytes}
        if slot == self.rig.narrow_source:
            (x0, y0, cw, ch), Kc = ML.narrow_crop(self.K[slot], (w, h))
            crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (ML.NET_W, ML.NET_H), interpolation=cv2.INTER_AREA)
            res.update(narrow=cv2.imencode(ext, crop, enc)[1].tobytes(), K_narrow=ML.scale_K(Kc, (cw, ch)),
                       narrow_small=crop)
        return slot, res

    def process(self, cams: Dict[str, Tuple[int, bytes]]) -> None:
        t_start = time.monotonic()
        if any(s not in self.K for s in self.rig.slots):
            self.get_logger().warn("camera_info missing for some cameras, frame skipped")
            return
        stamp_ns = cams[self.rig.front_slot][0]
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
        jobs = [self.pool.submit(self.prep, slot, cams[slot][1], ext, enc) for slot in self.rig.slots]
        for job in jobs:
            slot, res = job.result()
            h, w = res["img"].shape[:2]
            name = self.rig.slot_map[slot]
            images[name] = res["enc"]
            smalls[name] = res["small"]
            Ks[name] = ML.scale_K(self.K[slot], (w, h))
            Ts[name] = self.static_tf(slot)
            if slot == self.rig.front_slot:
                front_full = res["img"]
            if slot == self.rig.narrow_source:
                images["CAM_FRONT_NARROW"] = res["narrow"]
                Ks["CAM_FRONT_NARROW"] = res["K_narrow"]
                Ts["CAM_FRONT_NARROW"] = Ts[name]
                smalls["CAM_FRONT_NARROW"] = res["narrow_small"]
        if "CAM_BACK_NARROW" not in images:
            # METEOR's absent camera = an all-zero image (PNG, so it stays exactly zero); the server replaces its K and
            # pose by the donor's (CAM_BACK_WIDE), sent here too because the HTTP route wants all eight entries
            images["CAM_BACK_NARROW"] = self.zero_png
            Ks["CAM_BACK_NARROW"] = Ks["CAM_BACK_WIDE"]
            Ts["CAM_BACK_NARROW"] = Ts["CAM_BACK_WIDE"]
        if self.ego_hist is not None:              # METEOR 2: v0, acc and the 0.5 s ego history from the odometry seen
            with self.lock:
                ego = self.ego_hist.inputs(t)
            req = ML.build_request(images, Ks, Ts, ego.pop("ego_speed"), None, self.params or None, ego=ego)
        else:
            stream = ML.stream_entry(f"{self.rig.name}_{self.a.scene}_{self.stream_n}", reset, t, T_map_base)
            req = ML.build_request(images, Ks, Ts, self.speed_at(t), stream, self.params or None)
        body = json.dumps(req).encode()
        t0 = time.monotonic()
        prep_ms = (t0 - t_start) * 1e3
        resp = ML.parse_response(self.post(body))
        rtt = (time.monotonic() - t0) * 1e3
        with self.lock:
            self.rtts.append(rtt)
            self.frames += 1
            dropped = self.dropped
        ctx = {"frame": self.frame_in_stream, "stream": self.stream_n, "dropped": dropped}
        if self.out_job is not None:
            self.out_job.result()                       # one frame's outputs at a time, in order
        self.out_job = self.out_pool.submit(self.output, resp, stamp, t, T_map_base, front_full, smalls, rtt, prep_ms,
                                            len(body), ctx)

    def output(self, resp: dict, stamp, t: float, T_map_base: np.ndarray, front_full: np.ndarray,
               smalls: Dict[str, np.ndarray], rtt: float, prep_ms: float, nbytes: int, ctx: dict) -> None:
        """Publish one answer and log it, on the output thread, while the worker already sends the next camera set. One
        after the other (about 165 ms round trip + 8 ms preparing + 28 ms publishing) they filled the 200 ms between the
        TIER IV frames, and a few sets per scene were skipped."""
        try:
            t1 = time.monotonic()
            self.publish(resp, stamp.to_msg(), T_map_base, front_full, smalls, rtt, ctx)
            pub_ms = (time.monotonic() - t1) * 1e3
            if self.log_f:
                rep = json.loads(ML.frame_report(resp, stamp=t, seq=self.a.scene, frame=ctx["frame"],
                                                 round_trip_ms=rtt, request_bytes=nbytes, dropped=ctx["dropped"]))
                rep.update(prep_ms=round(prep_ms, 1), publish_ms=round(pub_ms, 1), stream=ctx["stream"],
                           lane_points=dict(self.lane_points),
                           scores=[[o["label"], round(o["score"], 3)] for o in resp["detections"]])
                self.log_f.write(json.dumps(rep, sort_keys=True) + "\n")
            with self.lock:
                frames = self.frames
            if frames == 1 or frames % 20 == 0:
                self.get_logger().info(f"frame {frames}: {len(resp['detections'])} objects, light "
                                       f"{resp['traffic_light'].get('state')}, round trip {rtt:.0f} ms, server "
                                       f"{resp['timing_ms'].get('total', 0):.0f} ms, skipped {ctx['dropped']}")
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.failed += 1
            self.get_logger().error(f"output failed: {type(e).__name__}: {e}")

    # ------------------------------------------------------------ outputs
    def publish(self, resp: dict, stamp, T_map_base: np.ndarray, front_full: np.ndarray,
                smalls: Dict[str, np.ndarray], rtt: float, ctx: dict) -> None:
        """ctx: frame, stream and skipped count as they were when this frame was sent (the worker moves on meanwhile)."""
        def hb():
            return header(stamp, "base_link")

        det = DetectedObjects(header=hb())
        pred = PredictedObjects(header=hb())
        for o in resp["detections"]:
            h = ML.ASSUMED_HEIGHT.get(o["label"], 1.6)
            cls = ObjectClassification()
            cls.label = ObjectClassification.CAR if o["label"] == "VEHICLE" else ObjectClassification.PEDESTRIAN
            cls.probability = 1.0
            shape = Shape()
            shape.type = Shape.BOUNDING_BOX
            shape.dimensions.x, shape.dimensions.y, shape.dimensions.z = o["size"][0], o["size"][1], h
            d = DetectedObject()
            d.existence_probability = o["score"]
            d.classification = [cls]
            d.kinematics.pose_with_covariance.pose = pose_msg(o["center"][0], o["center"][1], h / 2.0, o["yaw"])
            d.kinematics.orientation_availability = 1  # SIGN_UNKNOWN: METEOR's yaw has no reliable heading sign
            d.shape = shape        # shape and cls are shared with the PredictedObject below: never mutate them after this
            det.objects.append(d)
            p = PredictedObject()
            p.object_id = UUID(uuid=list(uuid.uuid4().bytes))
            p.existence_probability = o["score"]
            p.classification = [cls]
            p.shape = shape
            p.kinematics.initial_pose_with_covariance.pose = pose_msg(o["center"][0], o["center"][1], h / 2.0, o["yaw"])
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

        plan = resp["plan"]
        path_sel = resp.get("trajectory_6s") or resp["trajectory"]        # METEOR 2: 12 points, 6 s
        paths = plan.get("paths_6s") or plan["paths"]
        tr = Trajectory(header=header(stamp, "map"))
        for ts, x, y, z, yaw, v in ML.trajectory_to_map(T_map_base, path_sel, plan["dt"] or 0.5):
            q = TrajectoryPoint()
            q.time_from_start = duration_msg(ts)
            q.pose = pose_msg(x, y, z, yaw)
            q.longitudinal_velocity_mps = float(v)
            tr.points.append(q)
        self.pub_traj.publish(tr)

        ma = MarkerArray()
        clear = Marker(header=hb(), action=Marker.DELETEALL)
        ma.markers.append(clear)
        sel_path = [(0.0, 0.0)] + [tuple(p) for p in path_sel]
        band = Marker(header=hb(), ns="plan_band", id=0, type=Marker.TRIANGLE_LIST, action=Marker.ADD)
        band.pose.orientation.w = 1.0
        band.scale.x = band.scale.y = band.scale.z = 1.0
        band.color = color(0.18, 0.90, 0.38, 0.7)
        band.points = [Point(x=x, y=y, z=z) for x, y, z in ML.ribbon(sel_path, 1.8, 0.10)]
        ma.markers.append(band)
        line = Marker(header=hb(), ns="plan_line", id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
        line.pose.orientation.w = 1.0
        line.scale.x = 0.22
        line.color = color(0.55, 1.0, 0.65, 1.0)
        line.points = [Point(x=float(x), y=float(y), z=0.14) for x, y in sel_path]
        ma.markers.append(line)
        dots = Marker(header=hb(), ns="plan_steps", id=0, type=Marker.SPHERE_LIST, action=Marker.ADD)
        dots.pose.orientation.w = 1.0
        dots.scale.x = dots.scale.y = dots.scale.z = 0.55
        dots.color = color(0.55, 1.0, 0.65, 1.0)
        dots.points = [Point(x=float(x), y=float(y), z=0.2) for x, y in sel_path[1:]]
        ma.markers.append(dots)
        for i, path in enumerate(paths):
            if i == plan["mode"] or not path:
                continue
            prob = plan["mode_probs"][i] if i < len(plan["mode_probs"]) else 0.0
            m = Marker(header=hb(), ns="plan_other_modes", id=i, type=Marker.LINE_STRIP, action=Marker.ADD)
            m.pose.orientation.w = 1.0
            m.scale.x = 0.12
            m.color = color(0.80, 0.85, 0.90, 0.25 + 0.5 * prob)
            m.points = [Point(x=0.0, y=0.0, z=0.12)] + [Point(x=float(a), y=float(b), z=0.12) for a, b in path]
            ma.markers.append(m)
        self.pub_modes.publish(ma)

        lane = ML.decode_lane(resp.get("lane"))
        # areas (ML.LANE_AREAS) every other cell, 8 cm below base_link; lines (ML.LANE_LINES) every cell at 0; the plan 10-20 cm
        # above: kept apart so no layer draws over another
        for pub, classes, stride, z in ((self.pub_road, ML.LANE_AREAS, 2, -0.08), (self.pub_marks, ML.LANE_LINES, 1, 0.0)):
            if lane is None:     # no lane map in this answer: clear the display instead of leaving the last one
                xyz, cls = np.zeros((0, 3), np.float32), np.zeros(0, np.uint8)
            else:
                xyz, cls = ML.lane_cells(lane, classes, stride, z)
            self.lane_points[pub.topic_name.rsplit("/", 1)[-1]] = len(xyz)
            pub.publish(self.cloud(hb(), xyz, ML.pack_rgb(cls)))

        if self.pub_occ is not None:
            occ = ML.decode_occupancy(resp.get("occupancy"))
            if occ is None:
                xyz, cls = np.zeros((0, 3), np.float32), np.zeros(0, np.uint8)
            else:
                xyz, cls = ML.occupancy_cells(occ)
            self.lane_points["occupancy"] = len(xyz)
            self.pub_occ.publish(self.cloud(hb(), xyz, ML.pack_rgb_table(cls, ML.OCC_RGB)))

        if front_full is not None:
            small = cv2.resize(front_full, (FRONT_OUT_W, FRONT_OUT_H),
                               interpolation=cv2.INTER_AREA if front_full.shape[1] > FRONT_OUT_W else cv2.INTER_LINEAR)
            h0, w0 = front_full.shape[:2]
            K_img = ML.scale_K(self.K[self.rig.front_slot], (w0, h0), (FRONT_OUT_W, FRONT_OUT_H))
            ann = ML.annotate_front(small, K_img, self.static_tf(self.rig.front_slot), resp,
                                    (FRONT_OUT_W / ML.NET_W, FRONT_OUT_H / ML.NET_H))
            self.pub_img.publish(self.image(header(stamp, self.rig.front_slot), ann))
        if smalls:
            mos = ML.mosaic(smalls, resp, layout=self.rig.mosaic, titles=ML.MOSAIC_TITLE[self.rig.name],
                            tile=(288, 162) if max(len(r) for r in self.rig.mosaic) > 3 else (384, 216))
            self.pub_mosaic.publish(self.image(header(stamp, self.rig.front_slot), mos))

        self.pub_title.publish(self.overlay(ML.title_text(self.profile, self.a.model), 10, 10, 900, 34, 15.0,
                                            (1.0, 1.0, 1.0, 1.0)))
        self.pub_text.publish(self.overlay(
            ML.summary_text(resp, scene=self.a.scene, frame=ctx["frame"], round_trip_ms=rtt,
                            dropped=ctx["dropped"], data_note=self.a.data_note or self.rig.data_note,
                            logged_path=self.rig.name == "meteor",
                            vru_threshold=self.params.get("vru_threshold")),
            10, 46, 900, 132, 10.0, (0.86, 0.90, 0.95, 1.0)))

        if self.ego_stream == ctx["stream"]:
            return
        # the ego model once per stream: it is frame_locked (RViz moves it with every TF), and every new copy makes RViz
        # (software GL) rebuild the mesh: sent with each frame it cut RViz from 27 to 16 frames per second. A new stream is
        # a new bag or a jump back in time, where RViz resets its displays and needs it again.
        self.ego_stream = ctx["stream"]
        eg = MarkerArray()
        car = Marker(header=hb(), ns="ego", id=0, type=Marker.MESH_RESOURCE, action=Marker.ADD)
        car.pose = pose_msg(self.rig.ego_mesh_x, 0.0, 0.0, 0.0)
        # Autoware's vehicle model: the URDF of autoware_sample_vehicle_description puts lexus.dae at rpy (pi/2, 0, pi)
        qx, qy, qz, qw = ML.mat_to_quat(ML.quat_to_mat(0.0, 0.0, 1.0, 0.0) @ ML.quat_to_mat(math.sin(math.pi / 4), 0.0, 0.0,
                                                                                         math.cos(math.pi / 4)))
        car.pose.orientation.x, car.pose.orientation.y, car.pose.orientation.z, car.pose.orientation.w = qx, qy, qz, qw
        car.scale.x = car.scale.y = car.scale.z = 1.0
        car.mesh_resource = self.a.ego_mesh
        car.mesh_use_embedded_materials = True
        car.color = color(0.0, 0.0, 0.0, 0.0)        # all zero: the mesh's own materials, untinted
        car.frame_locked = True
        eg.markers.append(car)
        self.pub_ego.publish(eg)

    @staticmethod
    def overlay(text: str, x: int, y: int, w: int, h: int, size: float, fg) -> OverlayText:
        ot = OverlayText()
        ot.action = OverlayText.ADD
        ot.width, ot.height = w, h
        ot.horizontal_distance, ot.vertical_distance = x, y
        ot.horizontal_alignment, ot.vertical_alignment = OverlayText.LEFT, OverlayText.TOP
        ot.bg_color = color(0.03, 0.04, 0.06, 0.72)
        ot.fg_color = color(*fg)
        ot.line_width = 2
        ot.text_size = size
        ot.font = "DejaVu Sans"
        ot.text = text
        return ot

    @staticmethod
    def image(hdr: Header, bgr: np.ndarray) -> Image:
        im = Image()
        im.header = hdr
        im.height, im.width = bgr.shape[:2]
        im.encoding, im.step = "bgr8", bgr.shape[1] * 3
        im.data = array.array("B", np.ascontiguousarray(bgr).tobytes())   # array.array: rclpy's fast path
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
    ap.add_argument("--rig", choices=sorted(ML.RIGS), default="meteor")
    ap.add_argument("--model", choices=("meteor", "meteor2"), default="meteor",
                    help="meteor: changh95/meteor-p150 (v157); meteor2: changh95/METEOR-2-p150 (ego inputs from the "
                         "odometry, 6 s path, occupancy)")
    ap.add_argument("--no-occupancy", action="store_true", help="meteor2: do not publish /meteor/occupancy")
    ap.add_argument("--server-url", default="http://tt-model-meteor-p150-fast:20000")
    ap.add_argument("--scene", "--seq-label", dest="scene", default="replay")
    ap.add_argument("--log", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--profile-label", default="fast")
    ap.add_argument("--param", action="append", default=[])
    ap.add_argument("--data-note", default="", help="the overlay's line about the data (default: the rig's)")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--ego-mesh", default=EGO_MESH, help="mesh of the ego model (run_meteor_demo.sh passes a lighter copy)")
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
    node.out_pool.shutdown(wait=True)                   # the last frame's outputs and log line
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
