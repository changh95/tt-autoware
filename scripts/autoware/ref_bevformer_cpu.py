#!/usr/bin/env python3
"""ref_bevformer_cpu.py - the fp32 CPU reference of BEVFormer-small on the frames of a BEVFormer camera bag, fed as the stock Autoware node (autoware_tensorrt_bevformer 0.53.0) feeds its
engine. NO DEVICE, no GPU, no ROS: it runs INSIDE the TT image (tt-model/bevformer-p150:1d6a797b9128) with the package's own ``tt_bevformer.reference.BEVFormerReference`` (host preprocess,
the fp32 torch network, the temporal state, the node's host decode) and reads the bag straight out of the .db3 (sqlite3 + a small CDR reader). Phase 3d, docs/phase3/bevformer-reference.md.

  docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=16 \\
      -v $TTAW_HOME/data/bags/BAG:/ttaw_in:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro \\
      -v ~/.cache/huggingface/hub:/ttaw_hf:ro -v $OUT:/ttaw_out tt-model/bevformer-p150:1d6a797b9128 \\
      /ttaw_scripts/ref_bevformer_cpu.py --bag /ttaw_in --out /ttaw_out/lossless [--transport jpeg:95] [--threads 16] [--max-frames N]
  (never pass --device: the TT chip is not touched; this script refuses to run when /dev/tenstorrent exists)

What "as the node" means (docs/phase3/bevformer-design.md 2 to 6, docs/phase3/bevformer-reference.md has the evidence):
  * images: the bag's bgr8 frames; every image that is not 1600x900 goes through the node's cv::resize INTER_LINEAR (the package's bit-exact emulation, inside the reference); the pixels the
    network sees are the ones the node's float tensor is made from. K = the FIRST CameraInfo.k of each camera as floats (fx, cx, fy, cy; the node ignores skew and never rescales K:
    ``calibration.scale_intrinsics = false``), so a geometry-consistent bag (images resized in the converter, K scaled) is needed for a physically right result; this tool does not correct a bag.
  * calibration: ``frame_id = LIDAR_TOP``; ``T_ref_from_camera`` = the node's per-frame ``sensor2lidar`` (calculateSensor2LidarTransformsFromTF): ego2global at each camera's image stamp, ego2global
    at ``ref_time``, the static ``base_link <- CAM_*`` and ``base_link <- LIDAR_TOP``; a lookup that fails at a camera stamp is the node's SILENT identity pose.
  * ref_time = this->now() in the node: under sim time (/clock from ``ros2 bag play --clock 100``) it is the clock at the moment the 7-input ApproximateTime synchroniser releases the set, i.e. when the
    FIRST message of the NEXT set arrives (the candidate of set k is then provably optimal: message_filters approximate_time.h): ref_time(k) = earliest storage time of the seven messages of set k+1 +
    --ref-latency-s (default 0.003 s: delivery and callback start, fitted to the TensorRT baseline's boxes of the lane-B bags: mean 0.0044 s on 019 and 0.0018 s on 090, spread -1.5 to +12 ms; the
    0.0285 s measured with the node's own dump on the old camera bag is another case: its messages of a set were stored at one instant and were 6 MB each). It is the one input that is a model and not a read value; ``--ref-latency-s`` varies it, ``--ref-times FILE`` replaces it per
    output (a log of the TT node, or ``--fit-ref-time``, which estimates it from a TensorRT run's boxes); the sensitivity is in the doc.
  * --ref-time-source front_stamp (wave 2; the node parameter ref_time_source=front_stamp of overlay/patches/0005-bevformer-tt-backend.patch): the node then sets
    ``ref_time = rclcpp::Time(msg_f_img->header.stamp)``, the header stamp of the FRONT camera image of the set, instead of ``this->now()``. The reference does exactly that: the ref_time of output k is
    the front camera stamp of key frame k in exact integer nanoseconds (no modelled input is left: it takes no --ref-latency-s and no --ref-times, and gives an error if one is given), the ego pose
    ``world <- base_link`` is looked up at it, and the six camera poses at their own image stamps, all through the same tf2 linear / slerp interpolation, with the lookups at the exact nanoseconds that tf2 gets from
    rclcpp::Time (the node-model path keeps its float-second round trip, 0.24 us of resolution, so that its output stays byte-identical to wave 1). Everything else (the can_bus, the history, the decode) is
    unchanged. Default --ref-time-source node-model: the behaviour above, byte-identical to before this option existed.
  * can_bus: [0:3] position and [3:7] quaternion (w, x, y, z) of the TF ``world <- base_link`` at ref_time (the TF quaternion as it is, NOT forced to w >= 0), [7:10] twist.linear, [10:13] twist.angular,
    [13:16] accel.linear of the KinematicState of the set (the NATURAL fields: the node's own order, which is not the training layout), [16] / [17] the patch angle (rad / deg) from that quaternion. The temporal
    step is the package's (first frame: use_prev_bev 0 and zero position / angle; later: differences to the previous frame, the yaw difference is not wrapped; float64 then float32): the node's rule.
  * history: ONE stream per run, ``reset`` never after the first frame (the node never resets), the previous bev_embed as ``prev_bev``; zeros on the first frame (the node feeds random numbers and
    use_prev_bev 0: VERIFIED bit-identical outputs, docs/phase3/bevformer-baseline-recon.md R1).
  * frames: the node publishes N-1 sets of an N-key-frame bag (the synchroniser holds the newest set back): the reference runs the first N-1 (--sets all runs every key frame; under node-model the last one with an extrapolated ref_time, under front_stamp with its own front stamp, which the TF of the lane-B bags reaches).
  * score: decode threshold 0.1 and publication threshold 0.1 (the node run for the comparison uses score_thre 0.1 too); <out>/s0.2/ holds the same run cut at the node's default 0.2.
--transport lossless      the pixels as they are
--transport jpeg:Q        what the deployment pass sends: the 1600x900 frame encoded as JPEG quality Q and decoded like the server decodes it (PIL). PIL (libjpeg-turbo 3 in the TT image) produces the SAME bytes as
                          the OpenCV 4.5.4 of the node (cv::imencode on the BGR frame) at q90 / 95 / 100 (VERIFIED on two frames, one with added noise): there is no OpenCV in the TT image and none is needed
--export-frames           no reference run (no torch, no weights): write the request material of the bag to <out>: the six images of every set as the node would send them (lossless: <i>_<camera>.npy RGB uint8 after
                          the node's resize; jpeg:Q: the JPEG bytes), frames.json (per frame: stamps, ref_time, the calibration block of the TT request with THIS frame's sensor2lidar and the raw K, the stream pose
                          T_world_from_ego, the ego dynamics under the SWAPPED names of design D2, the node's can_bus before the temporal step). bevformer_contract_check.py and the later adapter tests read it.
--verify-dump DIR         compare this tool's port of the node's host arithmetic with the values the real node dumped (runs/e_dump of the design task: f000.json ...): ref_time is taken from the dump, so only the
                          arithmetic is tested. Needs the TT image (the package's lidar2img code). Exit 1 when a difference exceeds the tolerances.
--fit-ref-time RUN_DIR    estimate the node's ref_time per output from a TensorRT (or TT) run's boxes: --ref-run REF_DIR (a run of this tool made with the model ref_time) --out DIR -> ref_times.json
--ref-time-source SRC     node-model (default) | front_stamp: the TF reference time is the front camera stamp of the key frame (the node parameter ref_time_source of patch 0005); a run, an export or --sca-capacity
--ref-times FILE          use those ref_times (per output) instead of the model in a run, an export or --sca-capacity (node-model source only)
--sca-capacity            [--lidar-z Z] for every set of the bag: the number of BEV cells each camera sees under the node's per-frame calibration, against the SCA capacity of the TT server (6,144 per camera; a calibration above it
                          is an HTTP 400 and no output for that set), and the coverage of the 22,500 BEV cells. Needs the TT image (the package's own host.geometry); seconds.
--no-network              build every frame's request (images, calibration, can_bus) but do not run the network: the path and the numbers up to the network input, in seconds
Output: <out>/detections_run.json (run-file format of compare_detections.py: frames keyed by the FRONT camera stamp, frame_id LIDAR_TOP, label = the Autoware label after the node's class mapping,
score and classification[0].probability = the score, twist.linear = (vx, vy) of the network, has_twist false as the node), <out>/s0.2/detections_run.json, <out>/detections_ext.json (network class, query, raw
rot, vx, vy: what the message does not carry), <out>/ref_run_info.json (versions, hashes, wall and CPU time per frame, the fed numbers per frame).
"""
import argparse
import hashlib
import json
import math
import os
import sqlite3
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref_bevdet_cpu import Cdr  # noqa: E402  (the CDR cursor of the BEVDet reference: only the cursor is reused; nothing of it is modified)

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")   # the node's slot order = the package's CAMERA_ORDER (hard-coded in the node, design 2)
IMG_TOPIC = "/nuscenes/%s/image"
INFO_TOPIC = "/nuscenes/%s/camera_info"
CAN_TOPIC = "/nuscenes/can_bus"
AW_LABEL_ID = {"UNKNOWN": 0, "CAR": 1, "TRUCK": 2, "BUS": 3, "TRAILER": 4, "MOTORCYCLE": 5, "BICYCLE": 6, "PEDESTRIAN": 7}   # autoware_perception_msgs ObjectClassification
MAX_SET_SPREAD_S = 0.25
DEFAULT_LATENCY_S = 0.003
REF_NODE_MODEL, REF_FRONT_STAMP = "node-model", "front_stamp"      # --ref-time-source: the modelled now() of the stock node (wave 1) | the node parameter ref_time_source=front_stamp of patch 0005
REF_SOURCES = (REF_NODE_MODEL, REF_FRONT_STAMP)
PINNED_WEIGHTS_SHA256 = "51ba31289d85df5b90da32126bea21f284b03f08521323f6765459f1663c95d7"
PINNED_WEIGHTS_REVISION = "0e6d9d9c7b8aca95820b264491e19a72d10f0608"
NODE_HW = (900, 1600)
TOL = {"ref_pose_t": 1e-5, "ref_pose_q": 1e-7, "s2l_R": 1e-6, "s2l_t": 1e-4, "can_init": 1e-3, "lidar2img_rel": 1e-5}    # --verify-dump: float32 level of the node's own arithmetic


# ----------------------------------------------------------------------------------------------------------------- CDR readers of the types the BEVDet reference does not read
def read_image_header_cdr(buf):
    """sensor_msgs/msg/Image header only -> (stamp_ns, frame_id)"""
    return Cdr(buf).header()


def read_tf_stamped_cdr(buf):
    """tf2_msgs/msg/TFMessage -> [(stamp_ns, parent, child, (tx, ty, tz), (qx, qy, qz, qw))] (the BEVDet reader drops the stamps)"""
    c = Cdr(buf)
    out = []
    for _ in range(c.u32()):
        stamp, parent = c.header()
        child = c.string()
        t = c.f64(3)
        q = c.f64(4)
        out.append((stamp, parent, child, tuple(t), tuple(q)))
    return out


def read_kinematic_state_cdr(buf):
    """autoware_localization_msgs/msg/KinematicState (header, child_frame_id, PoseWithCovariance, TwistWithCovariance, AccelWithCovariance) ->
    dict(stamp_ns, frame_id, child_frame_id, position, quat_xyzw, twist_linear, twist_angular, accel_linear, accel_angular)"""
    c = Cdr(buf)
    stamp, fid = c.header()
    child = c.string()
    pose = c.f64(7)
    c.f64(36)
    tw = c.f64(6)
    c.f64(36)
    ac = c.f64(6)
    c.f64(36)
    return {"stamp_ns": stamp, "frame_id": fid, "child_frame_id": child, "position": list(pose[0:3]), "quat_xyzw": list(pose[3:7]), "twist_linear": list(tw[0:3]), "twist_angular": list(tw[3:6]),
            "accel_linear": list(ac[0:3]), "accel_angular": list(ac[3:6])}


def read_camera_info_k_cdr(buf):
    """sensor_msgs/msg/CameraInfo -> (stamp_ns, frame_id, height, width, k (9 doubles))"""
    c = Cdr(buf)
    stamp, fid = c.header()
    h, w = c.u32(), c.u32()
    c.string()
    nd = c.u32()
    if nd:
        c.f64(nd)
    return stamp, fid, h, w, list(c.f64(9))


def read_image_cdr(buf):
    """sensor_msgs/msg/Image -> (stamp_ns, frame_id, height, width, encoding, step, data bytes)"""
    c = Cdr(buf)
    stamp, fid = c.header()
    h, w = c.u32(), c.u32()
    enc = c.string()
    c.u8()
    step = c.u32()
    n = c.u32()
    data = bytes(c.b[c.pos:c.pos + n])
    if len(data) != n:
        raise ValueError("truncated image payload")
    return stamp, fid, h, w, enc, step, data


# ----------------------------------------------------------------------------------------------------------------- the bag
def quat_to_rot(w, x, y, z):
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, u):
    """tf2 / Bullet slerp of unit quaternions (w, x, y, z), shortest path"""
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - u) * th) * q0 + math.sin(u * th) * q1) / math.sin(th)


def T4(t, q_wxyz):
    M = np.eye(4)
    M[:3, :3] = quat_to_rot(*q_wxyz)
    M[:3, 3] = t
    return M


class TfError(Exception):
    """The node's tf2 lookup would throw (extrapolation): the callback WARNs and publishes nothing."""


class NodeHost:
    """The node's host path on a bag: the data the node consumes (static TF, the dynamic world <- base_link TF, the first CameraInfo of every camera, the images and the KinematicState of every set)
    and the arithmetic of ``callback()`` steps 1 to 5 (docs/phase3/bevformer-design.md 2): ego pose at ``ref_time`` and at each camera stamp, ``sensor2lidar``, the can_bus before its temporal step."""

    def __init__(self, bag, cams=CAMERAS, img_topic=IMG_TOPIC, info_topic=INFO_TOPIC, can_topic=CAN_TOPIC, base="base_link", world="world", lidar="LIDAR_TOP", lidar_z=None):
        self.bag, self.cams, self.base, self.world, self.lidar = bag, tuple(cams), base, world, lidar
        db = [os.path.join(bag, f) for f in sorted(os.listdir(bag)) if f.endswith(".db3")]
        if len(db) != 1:
            raise SystemExit("expected one .db3 in %s, found %d" % (bag, len(db)))
        self.con = sqlite3.connect("file:%s?mode=ro" % db[0], uri=True)
        self.topics = {n: (i, t) for i, n, t in self.con.execute("select id, name, type from topics")}
        for need in ("/tf", "/tf_static", can_topic) + tuple(img_topic % c for c in self.cams) + tuple(info_topic % c for c in self.cams):
            if need not in self.topics:
                raise SystemExit("bag has no topic %s" % need)
        self.img_topic, self.can_topic = img_topic, can_topic
        # static TF (the node: static buffer, the last message of a pair wins)
        self.static = {}
        for _ts, buf in self._msgs("/tf_static"):
            for _st, parent, child, t, q in read_tf_stamped_cdr(buf):
                self.static[(parent, child)] = (np.array(t), np.array([q[3], q[0], q[1], q[2]]))
        # dynamic TF world <- base_link
        rows = {}
        for _ts, buf in self._msgs("/tf"):
            for st, parent, child, t, q in read_tf_stamped_cdr(buf):
                if parent == world and child == base:
                    rows[st] = (np.array(t), np.array([q[3], q[0], q[1], q[2]]))
        if len(rows) < 2:
            raise SystemExit("bag has fewer than two %s <- %s transforms" % (world, base))
        self.tf_t = np.array(sorted(rows), dtype=np.int64)
        self.tf_p = np.array([rows[s][0] for s in self.tf_t])
        self.tf_q = np.array([rows[s][1] for s in self.tf_t])
        if (base, lidar) not in self.static:
            raise SystemExit("no static TF %s <- %s" % (base, lidar))
        if lidar_z is not None:                                  # a what-if of --sca-capacity only: the LIDAR_TOP height above base_link (the bag's own value is 1.55 m in the BEVFormer bags)
            t, q = self.static[(base, lidar)]
            self.static[(base, lidar)] = (np.array([t[0], t[1], float(lidar_z)]), q)
        # camera_info: the FIRST message of each camera (the node reads it once)
        self.k, self.cam_frame = {}, {}
        for cam in self.cams:
            first = next(iter(self._msgs(info_topic % cam)), None)
            if first is None:
                raise SystemExit("no camera_info of %s" % cam)
            _st, fid, h, w, k = read_camera_info_k_cdr(first[1])
            if (base, fid) not in self.static:
                raise SystemExit("no static TF %s <- %s (the frame_id of %s)" % (base, fid, cam))
            self.cam_frame[cam] = fid
            self.k[cam] = {"k": k, "height": h, "width": w}
        # image index: (rowid, storage ts, header stamp) per camera, in storage order; the first 64 bytes hold the header
        self.img_idx = {}
        for cam in self.cams:
            tid = self.topics[img_topic % cam][0]
            lst = []
            for rid, ts, head in self.con.execute("select id, timestamp, substr(data, 1, 64) from messages where topic_id = ? order by timestamp, id", (tid,)):
                lst.append((rid, ts, read_image_header_cdr(bytes(head))[0]))
            self.img_idx[cam] = lst
        self.n_sets = min(len(v) for v in self.img_idx.values())
        cid = self.topics[can_topic][0]
        self.can_idx = [(rid, ts) for rid, ts in self.con.execute("select id, timestamp from messages where topic_id = ? order by timestamp, id", (cid,))]
        if len(self.can_idx) < self.n_sets:
            raise SystemExit("%d key frames of images but only %d %s messages" % (self.n_sets, len(self.can_idx), can_topic))

    def _msgs(self, topic):
        for ts, data in self.con.execute("select timestamp, data from messages where topic_id = ? order by timestamp, id", (self.topics[topic][0],)):
            yield ts, memoryview(data)

    # ---- sets -------------------------------------------------------------------------------------------------------------------------------
    def set_stamps(self, k):
        """The six image header stamps (ns) of set k in slot order, the storage times, and the stamp spread in s (the n-th image of every camera is one set: checked)."""
        st = [self.img_idx[c][k][2] for c in self.cams]
        spread = (max(st) - min(st)) / 1e9
        if spread > MAX_SET_SPREAD_S:
            raise SystemExit("key frame %d: the six image stamps span %.3f s: the n-th-image pairing is not valid for this bag" % (k, spread))
        return st, spread

    def release_ts(self, k):
        """Storage time (ns) at which the node first SEES a message of set k: the earliest of the six images and the KinematicState of the set. The ApproximateTime policy of the node releases set k - 1 at
        that moment, not when set k is complete: a message of set k has a stamp so much later than the candidate of set k - 1 that no later candidate can be better ("provably optimal" branch of
        message_filters approximate_time.h), so the candidate is published at once. (In the old camera bag all seven messages of a set were stored at the same time, so first = last there.)"""
        return min([self.img_idx[c][k][1] for c in self.cams] + [self.can_idx[k][1]])

    def last_ts(self, k):
        """Storage time (ns) of the LAST of the seven messages of set k (what a wait for the complete set would use; kept for the record)."""
        return max([self.img_idx[c][k][1] for c in self.cams] + [self.can_idx[k][1]])

    def ref_time_s(self, k, latency_s=DEFAULT_LATENCY_S):
        """ref_time of set k: the clock when set k + 1 starts to arrive (the synchroniser releases set k then) plus the delivery delay; the last set has no successor: its release is extrapolated by the
        median set period (the node would never publish it: --sets all only)."""
        if k + 1 < self.n_sets:
            rel = self.release_ts(k + 1)
        else:
            per = float(np.median(np.diff([self.release_ts(i) for i in range(self.n_sets)]))) if self.n_sets > 1 else 0.0
            rel = self.release_ts(k) + per
        return rel / 1e9 + latency_s

    def read_set(self, k):
        """The six decoded images of set k {cam: (stamp_ns, h, w, encoding, step, data)} and the KinematicState dict."""
        imgs = {}
        for c in self.cams:
            rid = self.img_idx[c][k][0]
            (data,), = self.con.execute("select data from messages where id = ?", (rid,))
            st, _f, h, w, enc, step, raw = read_image_cdr(memoryview(data))
            imgs[c] = (st, h, w, enc, step, raw)
        (data,), = self.con.execute("select data from messages where id = ?", (self.can_idx[k][0],))
        return imgs, read_kinematic_state_cdr(memoryview(data))

    # ---- tf2 -----------------------------------------------------------------------------------------------------------------------------------
    def pose_at(self, t_s):
        """tf2 lookup world <- base_link at t (seconds as a float): linear translation, slerp rotation between the two samples around t; TfError outside the cache (the node: extrapolation exception).
        A float64 holds a stamp of 1.5e9 s to about 0.24 us only: the node-model path keeps this float round trip (its output is the reference of the wave 1 floors and stays byte-identical);
        ``pose_at_ns`` takes the integer nanoseconds tf2 itself receives (the front_stamp path)."""
        return self.pose_at_ns(int(round(t_s * 1e9)))

    def pose_at_ns(self, tn):
        """The same lookup at an exact integer time in nanoseconds (what tf2 gets from ``rclcpp::Time(msg->header.stamp)``)."""
        tn = int(tn)
        if tn < self.tf_t[0] or tn > self.tf_t[-1]:
            raise TfError("t=%.3f outside [%.3f, %.3f]" % (tn / 1e9, self.tf_t[0] / 1e9, self.tf_t[-1] / 1e9))
        i = min(int(np.searchsorted(self.tf_t, tn, side="right") - 1), len(self.tf_t) - 2)
        u = (tn - self.tf_t[i]) / float(self.tf_t[i + 1] - self.tf_t[i])
        return (1 - u) * self.tf_p[i] + u * self.tf_p[i + 1], slerp(self.tf_q[i], self.tf_q[i + 1], u)

    # ---- the node's callback, steps 1 to 5 ----------------------------------------------------------------------------------------------------
    def node_frame(self, k, ref_time_s=None, latency_s=DEFAULT_LATENCY_S, kin=None, stamps_ns=None, ref_source=REF_NODE_MODEL):
        """The numbers the node derives for set k: ``ref_time``, ``ego2global`` at it, the six ``sensor2lidar`` (4x4 camera -> LIDAR_TOP, float32 rounded like the node's members), the node's
        can_bus BEFORE the temporal step (18 floats), the raw K of every camera as floats, and the count of cameras whose TF lookup failed (the node's silent identity pose).

        ``ref_source`` is the node parameter ``ref_time_source`` of patch 0005. ``node-model`` (default): ``now()`` of the stock node, a model (``ref_time_s`` / ``latency_s``), float-second lookups, the
        wave 1 behaviour. ``front_stamp``: ``rclcpp::Time(msg_f_img->header.stamp)``, the FRONT camera's header stamp of this key frame (slot 0 of ``stamps_ns``), in exact integer nanoseconds; the lookups of the
        camera stamps are exact too (tf2 gets integer nanoseconds from ``rclcpp::Time``); no modelled input is left (``ref_time_s`` and ``latency_s`` must not be given)."""
        if stamps_ns is None:
            stamps_ns, _ = self.set_stamps(k)
        if kin is None:
            _imgs, kin = self.read_set(k)
        front = ref_source == REF_FRONT_STAMP
        if ref_source not in REF_SOURCES:
            raise ValueError("ref_source must be one of %s, got %r" % (REF_SOURCES, ref_source))
        if front:
            if ref_time_s is not None:
                raise ValueError("ref_time_source front_stamp takes no ref_time_s (the stamp of the front camera is the ref_time)")
            ref_ns = int(stamps_ns[0])                                # image_msgs[0] of the node's callback is the FRONT camera (CAMERAS[0])
            ref = ref_ns / 1e9
            e2g_t, e2g_q = self.pose_at_ns(ref_ns)                    # TfError: the node warns and publishes nothing for this set
        else:
            ref = self.ref_time_s(k, latency_s) if ref_time_s is None else ref_time_s
            e2g_t, e2g_q = self.pose_at(ref)                          # TfError: the node warns and publishes nothing for this set
        T_el = T4(*self.static[(self.base, self.lidar)])
        T_wl = T4(e2g_t, e2g_q) @ T_el
        inv_wl = np.linalg.inv(T_wl)
        s2l, silent = {}, 0
        for cam, st in zip(self.cams, stamps_ns):
            try:
                pt, pq = self.pose_at_ns(st) if front else self.pose_at(st / 1e9)
            except TfError:
                pt, pq, silent = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), silent + 1     # the node: a failed lookup at a camera stamp is an identity ego pose, without an error
            T = inv_wl @ T4(pt, pq) @ T4(*self.static[(self.base, self.cam_frame[cam])])
            s2l[cam] = T.astype(np.float32).astype(np.float64)
        cb = np.zeros(18, np.float32)
        cb[0:3], cb[3:7] = e2g_t, e2g_q
        cb[7:10], cb[10:13], cb[13:16] = kin["twist_linear"], kin["twist_angular"], kin["accel_linear"]
        w, x, y, z = (float(v) for v in cb[3:7])
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        pa = np.float32(np.float32(yaw) / np.float32(math.pi) * np.float32(180.0))
        if pa < 0:
            pa += np.float32(360.0)
        cb[16] = pa / np.float32(180.0) * np.float32(math.pi)
        cb[17] = pa
        K = {}
        for cam in self.cams:
            k9 = self.k[cam]["k"]
            K[cam] = [[float(np.float32(k9[0])), 0.0, float(np.float32(k9[2]))], [0.0, float(np.float32(k9[4])), float(np.float32(k9[5]))], [0.0, 0.0, 1.0]]
        nf = {"ref_time_s": ref, "e2g_t": e2g_t, "e2g_q_wxyz": e2g_q, "s2l": s2l, "can_bus": cb, "K": K, "silent_identity_cameras": silent}
        if front:
            nf["ref_time_ns"] = ref_ns
        return nf


def calibration_block(nf, cams=CAMERAS):
    """The calibration block of the TT request for one frame (and what ``prepare_request`` takes): the node's K, ``T_ref_from_camera`` = the node's sensor2lidar, frame LIDAR_TOP, no K scaling."""
    return {"frame_id": "LIDAR_TOP", "scale_intrinsics": False, "cameras": {c: {"intrinsics": nf["K"][c], "T_ref_from_camera": nf["s2l"][c].tolist()} for c in cams}}


def ego_block(nf):
    """The dynamics under the SWAPPED names of design D2: the package reads accel / rotation_rate / velocity into can_bus [7:10] / [10:13] / [13:16] (training layout); the node's slots hold twist.linear /
    twist.angular / accel.linear there, so accel <- can_bus[7:10], rotation_rate <- [10:13], velocity <- [13:16]."""
    cb = nf["can_bus"].astype(np.float64)
    return {"accel": cb[7:10].tolist(), "rotation_rate": cb[10:13].tolist(), "velocity": cb[13:16].tolist()}


def pose_matrix(nf):
    return T4(nf["e2g_t"], nf["e2g_q_wxyz"]).tolist()


# ----------------------------------------------------------------------------------------------------------------- transports
def parse_transport(spec):
    """'lossless' | 'jpeg:Q' -> (kind, quality)"""
    parts = spec.split(":")
    if parts == ["lossless"]:
        return "lossless", None
    if len(parts) == 2 and parts[0] == "jpeg" and parts[1].isdigit() and 1 <= int(parts[1]) <= 100:
        return "jpeg", int(parts[1])
    raise SystemExit("--transport wants lossless | jpeg:Q, got %r" % spec)


def frame_rgb(img_tuple, resize=None):
    """(stamp, h, w, enc, step, data) -> RGB uint8 HxWx3, at 1600x900: another size goes through the node's cv::resize (the package's bit-exact emulation: ``resize`` is its function)."""
    _st, h, w, enc, step, data = img_tuple
    if enc not in ("bgr8", "rgb8") or step != w * 3 or len(data) != h * w * 3:
        raise SystemExit("encoding %s step %d size %d is not a packed bgr8 / rgb8 image" % (enc, step, len(data)))
    a = np.frombuffer(data, np.uint8).reshape(h, w, 3)
    bgr = np.ascontiguousarray(a if enc == "bgr8" else a[:, :, ::-1])
    if (h, w) != NODE_HW:
        if resize is None:
            raise SystemExit("image is %dx%d: the node resizes to 1600x900 and this run has no resize function (needs the TT image)" % (w, h))
        bgr = resize(bgr)
    return np.ascontiguousarray(bgr[:, :, ::-1])


def encode_jpeg(rgb, quality):
    import io
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=int(quality))
    return b.getvalue()


def transport_images(rgb_by_cam, transport):
    """RGB arrays -> what the request carries: the arrays (lossless) or the JPEG BYTES the server decodes with PIL."""
    kind, q = transport
    if kind == "lossless":
        return dict(rgb_by_cam), {c: int(a.nbytes) for c, a in rgb_by_cam.items()}
    out = {c: encode_jpeg(a, q) for c, a in rgb_by_cam.items()}
    return out, {c: len(b) for c, b in out.items()}


def node_resize():
    """The package's emulation of cv::resize INTER_LINEAR on uint8 (None when the package is not importable)."""
    try:
        from tt_bevformer.host.preprocess import node_transport
        return node_transport
    except ImportError:
        return None


# ----------------------------------------------------------------------------------------------------------------- reference output -> the published-message equivalents
def node_objects(det, cd, C=None):
    """BEVFormer Detections -> [compare_detections.Obj] equal to what box3DToDetectedObjects publishes (design 3.2): position z = gravity centre, orientation = setRPY(0, 0, -rot + pi), dimensions
    (x: w, y: l, z: h), ONE classification entry with probability = the score and the node's Autoware label, BOUNDING_BOX, existence_probability 0, twist.linear = (vx, vy, 0) of the network with has_twist
    false (the node never sets it), everything else default. ``Obj.score`` carries classification[0].probability (compare_bevformer.py reads the same field from the node's messages)."""
    if C is None:
        from tt_bevformer.reference import config as C
    objs, ext = [], []
    ya = det.yaw_autoware
    for i in range(len(det)):
        name = C.AUTOWARE_LABELS[int(det.label[i])]
        yaw = float(ya[i])
        sc = float(det.score[i])
        objs.append(cd.Obj(score=sc, label=AW_LABEL_ID[name], x=float(det.x[i]), y=float(det.y[i]), z=float(det.z[i]), yaw=yaw, length=float(det.w[i]), width=float(det.l[i]), height=float(det.h[i]),
                           n_cls=1, cls_prob=sc, shape_type=0, n_foot=0, orient_av=0, has_pos_cov=False, has_twist=False, has_twist_cov=False, lin=(float(det.vx[i]), float(det.vy[i]), 0.0), ang=(0.0, 0.0, 0.0),
                           cov_nz=False, tcov_nz=False, qnorm=1.0, q_default=(yaw == 0.0)))
        ext.append({"label_id": int(det.label[i]), "class": C.CLASS_NAMES[int(det.label[i])], "autoware": name, "query": int(det.query[i]), "rot": float(det.rot[i]), "score": sc,
                    "x": float(det.x[i]), "y": float(det.y[i]), "z": float(det.z[i]), "w": float(det.w[i]), "l": float(det.l[i]), "h": float(det.h[i]), "vx": float(det.vx[i]), "vy": float(det.vy[i])})
    return objs, ext


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ref_times(path):
    """--ref-times FILE: a JSON list of ref_time seconds per output index, or {"ref_time_s": [...]} or the rows of --fit-ref-time ({"rows": [{"k", "ref_time_s"}]}); None when no file is given."""
    if not path:
        return None
    d = json.load(open(path))
    if isinstance(d, dict) and "rows" in d:
        return {int(r["k"]): float(r["ref_time_s"]) for r in d["rows"]}
    if isinstance(d, dict):
        d = d["ref_time_s"]
    return {i: float(v) for i, v in enumerate(d)}


def ref_time_for(host, i, a, table):
    """ref_time_s to hand to node_frame: the table entry when --ref-times names one, else None (the model)."""
    return None if table is None else table.get(i)


def node_frame_for(host, i, a, table, kin, stamps):
    """host.node_frame for output i under the options of the command line: ``--ref-time-source``, ``--ref-times`` (a table of the node-model source only) and ``--ref-latency-s``."""
    return host.node_frame(i, ref_time_s=ref_time_for(host, i, a, table), latency_s=a.ref_latency_s, kin=kin, stamps_ns=stamps, ref_source=a.ref_time_source)


def check_ref_time_options(a, ap=None):
    """Resolve and check ``--ref-time-source`` against the options that only the node-model source reads. ``a.ref_latency_s`` is None when the command line did not give it (the default 0.003 s is applied
    here); an option that the front_stamp source cannot use is an error, not silently ignored: the run would say front_stamp and use a delay."""
    def fail(msg):
        if ap is not None:
            ap.error(msg)
        raise SystemExit(msg)
    given_latency = a.ref_latency_s is not None
    if a.ref_latency_s is None:
        a.ref_latency_s = DEFAULT_LATENCY_S
    if a.ref_time_source == REF_FRONT_STAMP:
        if a.ref_times:
            fail("--ref-time-source front_stamp takes no --ref-times (the ref_time of output k is the front camera stamp of key frame k)")
        if given_latency:
            fail("--ref-time-source front_stamp takes no --ref-latency-s (there is no delay to model: the ref_time is the front camera stamp)")
    return a


def n_run_sets(host, sets, max_frames):
    n = host.n_sets if sets == "all" else host.n_sets - 1
    return min(n, max_frames) if max_frames else n


# ----------------------------------------------------------------------------------------------------------------- export
def export_frames(a, transport):
    """The request material of the bag (see --export-frames): <i>_<camera>.npy|jpg, frames.json."""
    os.makedirs(a.out, exist_ok=True)
    host = NodeHost(a.bag)
    resize = node_resize()
    table = load_ref_times(a.ref_times)
    frames = []
    for i in range(n_run_sets(host, a.sets, a.max_frames)):
        stamps, spread = host.set_stamps(i)
        imgs, kin = host.read_set(i)
        try:
            nf = node_frame_for(host, i, a, table, kin, stamps)
        except TfError as e:
            print("  set %d: the node would publish nothing (no TF at ref_time: %s): skipped" % (i, e))
            continue
        rgb = {c: frame_rgb(imgs[c], resize) for c in CAMERAS}
        send, _sizes = transport_images(rgb, transport)
        files = {}
        for cam in CAMERAS:
            if transport[0] == "lossless":
                name, fmt = "%03d_%s.npy" % (i, cam), "npy"
                np.save(os.path.join(a.out, name), rgb[cam], allow_pickle=False)
            else:
                name, fmt = "%03d_%s.jpg" % (i, cam), "jpeg"
                open(os.path.join(a.out, name), "wb").write(send[cam])
            files[cam] = {"file": name, "format": fmt, "bytes": os.path.getsize(os.path.join(a.out, name))}
        fr = {"index": i, "stamp_ns": stamps[0], "ref_time_s": nf["ref_time_s"], "set_spread_s": round(spread, 4), "images": files, "calibration": calibration_block(nf),
              "stream": {"T_world_from_ego": pose_matrix(nf)}, "ego": ego_block(nf), "can_bus_node": [float(v) for v in nf["can_bus"]],
              "silent_identity_cameras": nf["silent_identity_cameras"]}
        if "ref_time_ns" in nf:                                  # front_stamp only: the exact nanoseconds (a float64 of seconds holds 0.24 us); the node-model export keeps its keys
            fr["ref_time_ns"] = nf["ref_time_ns"]
        frames.append(fr)
    doc = {"format": "ttaw-bevformer-frames/1", "bag": os.path.basename(os.path.normpath(a.bag)), "transport": a.transport, "key_frames_in_bag": host.n_sets, "node_sets": host.n_sets - 1,
           "camera_order": list(CAMERAS), "ref_latency_s": a.ref_latency_s if a.ref_time_source == REF_NODE_MODEL else None, "frames": frames}
    if a.ref_time_source != REF_NODE_MODEL:
        doc["ref_time_source"] = a.ref_time_source
    json.dump(doc, open(os.path.join(a.out, "frames.json"), "w"), indent=1)
    print("exported %d frames x 6 cameras (%s) with their per-frame calibration, pose and ego dynamics to %s" % (len(frames), a.transport, a.out))
    return 0


# ----------------------------------------------------------------------------------------------------------------- verify against the real node's dump
def _dump_frame(path, d, host):
    """One dump file of the real node -> (k, dump values). Two formats: ``f<nnn>.json`` of the private rebuild of the stock node (design 4.6: ref_time, cam_stamps, can_bus_initial, s2l_R, s2l_t, lidar2img,
    e2g_t, e2g_q; ``ref_time`` is the node's now() and is taken from the dump) and ``frame_<nnnn>.json`` of the parity dump of patch 0005 (``tt.parity_dump_dir``: ref_time_s, front_stamp_ns,
    camera_stamps_ns, ego_translation, ego_rotation_wxyz, cameras[].{k, sensor2lidar_rotation, sensor2lidar_translation}, can_bus_initial, lidar2img; the set is found by its front stamp)."""
    if "cam_stamps" in d:
        return {"format": "f", "k": int(os.path.basename(path)[1:4]), "ref_time": d["ref_time"], "stamps": [int(round(s * 1e9)) for s in d["cam_stamps"]], "e2g_t": d["e2g_t"], "e2g_q": d["e2g_q"],
                "s2l_R": d["s2l_R"], "s2l_t": d["s2l_t"], "lidar2img": d["lidar2img"], "can_init": d["can_bus_initial"]}
    ks = [i for i in range(host.n_sets) if host.set_stamps(i)[0][0] == int(d["front_stamp_ns"])]
    if len(ks) != 1:
        raise SystemExit("%s: no unique key frame with the front stamp %s" % (path, d["front_stamp_ns"]))
    cams = d["cameras"]
    if [c["name"] for c in cams] != list(CAMERAS):
        raise SystemExit("%s: the cameras of the dump are not in the node's slot order" % path)
    return {"format": "frame", "k": ks[0], "ref_time": d["ref_time_s"], "front_stamp_ns": int(d["front_stamp_ns"]), "stamps": [int(x) for x in d["camera_stamps_ns"]], "e2g_t": d["ego_translation"],
            "e2g_q": d["ego_rotation_wxyz"], "s2l_R": [v for c in cams for v in c["sensor2lidar_rotation"]], "s2l_t": [v for c in cams for v in c["sensor2lidar_translation"]],
            "lidar2img": d["lidar2img"], "can_init": d["can_bus_initial"]}


def verify_dump(a):
    """Port against the node. The dump files are those of the real node (``_dump_frame``). With ``--ref-time-source node-model`` (default) ref_time is taken from the dump (the node's now(), which this tool only
    models): the arithmetic is tested. With ``--ref-time-source front_stamp`` the dumps must be the parity dumps of a node run with ref_time_source=front_stamp: ref_time is NOT taken from the dump, it is computed
    here (the front camera stamp), so ref_time, the ego pose at it, sensor2lidar and the can_bus are all tested end to end, and the dump's own ref_time_s must be that stamp."""
    from tt_bevformer.host import calib as hcal
    host = NodeHost(a.bag)
    files = sorted(f for f in os.listdir(a.verify_dump) if ((f.startswith("f") and f.endswith(".json") and len(f) == 9) or (f.startswith("frame_") and f.endswith(".json"))))
    if not files:
        raise SystemExit("no f<nnn>.json or frame_<nnnn>.json in %s" % a.verify_dump)
    front = a.ref_time_source == REF_FRONT_STAMP
    worst = {k: 0.0 for k in TOL}
    worst_ref_ns, worst_ref_dump_s = 0, 0.0
    n, stamp_diff, ref_err = 0, 0, []
    for f in files:
        d = _dump_frame(os.path.join(a.verify_dump, f), json.load(open(os.path.join(a.verify_dump, f))), host)
        k = d["k"]
        if front:
            if d["format"] != "frame":
                raise SystemExit("--ref-time-source front_stamp needs the parity dump (frame_<nnnn>.json) of a node run with ref_time_source=front_stamp")
            nf = host.node_frame(k, stamps_ns=d["stamps"], ref_source=REF_FRONT_STAMP)
            worst_ref_ns = max(worst_ref_ns, abs(nf["ref_time_ns"] - d["front_stamp_ns"]))
            worst_ref_dump_s = max(worst_ref_dump_s, abs(d["ref_time"] - d["front_stamp_ns"] / 1e9))
        else:
            nf = host.node_frame(k, ref_time_s=d["ref_time"], stamps_ns=d["stamps"])
            ref_err.append(host.ref_time_s(k, a.ref_latency_s) - d["ref_time"])
        stamp_diff += int(max(abs(x - y) for x, y in zip(host.set_stamps(k)[0], d["stamps"])) > 2000)              # the pairing of the n-th images gives the stamps the node saw
        worst["ref_pose_t"] = max(worst["ref_pose_t"], float(np.abs(nf["e2g_t"] - np.array(d["e2g_t"])).max()))
        worst["ref_pose_q"] = max(worst["ref_pose_q"], float(np.abs(nf["e2g_q_wxyz"] - np.array(d["e2g_q"])).max()))
        for i, cam in enumerate(CAMERAS):
            R, t = nf["s2l"][cam][:3, :3], nf["s2l"][cam][:3, 3]
            worst["s2l_R"] = max(worst["s2l_R"], float(np.abs(R - np.array(d["s2l_R"][9 * i:9 * i + 9]).reshape(3, 3)).max()))
            worst["s2l_t"] = max(worst["s2l_t"], float(np.abs(t - np.array(d["s2l_t"][3 * i:3 * i + 3])).max()))
        l2i = np.stack([hcal.lidar2img_from_sensor2lidar(nf["s2l"][c][:3, :3], nf["s2l"][c][:3, 3], np.array(nf["K"][c])) for c in CAMERAS]).astype(np.float32).reshape(-1)
        node = np.array(d["lidar2img"], np.float32)
        worst["lidar2img_rel"] = max(worst["lidar2img_rel"], float((np.abs(l2i - node) / np.maximum(np.abs(node), 1.0)).max()))
        worst["can_init"] = max(worst["can_init"], float(np.abs(nf["can_bus"] - np.array(d["can_init"], np.float32)).max()))
        n += 1
    ok = all(worst[k] <= TOL[k] for k in TOL)
    print("verify-dump: %d frames of the real node against this port (%s):" % (n, "ref_time computed here: the front camera stamp" if front else "ref_time from the dump"))
    for k, v in worst.items():
        print("  %-14s worst %.3g   tolerance %.1g   %s" % (k, v, TOL[k], "ok" if v <= TOL[k] else "EXCEEDED"))
    print("  the six camera stamps of the n-th-image pairing equal the node's in %d of %d frames" % (n - stamp_diff, n))
    if front:
        print("  ref_time computed here minus the node's front stamp: worst %d ns; the dump's own ref_time_s minus that stamp: worst %.2g s (tolerance 1e-6: a float64 of seconds holds 0.24 us)" % (worst_ref_ns, worst_ref_dump_s))
        ok = ok and worst_ref_ns == 0 and worst_ref_dump_s <= 1e-6
    else:
        print("  ref_time MODEL (release of the next set + %g s) minus the node's now(): min %.4f, max %.4f, mean %.4f s (a model, not a read value)" % (a.ref_latency_s, min(ref_err), max(ref_err), sum(ref_err) / len(ref_err)))
    ok = ok and stamp_diff == 0
    print("verify-dump: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------------------- estimate the node's ref_time from a TensorRT run
def read_boxes(path):
    """Per output (in stamp order): [(label, x, y, score)] from a recorder directory (bboxes.jsonl: classification probability as the score) or a run-file directory (detections_run.json)."""
    out = []
    jl = os.path.join(path, "bboxes.jsonl")
    if os.path.isfile(jl):
        for line in open(jl):
            line = line.strip()
            if line:
                m = json.loads(line)
                if m.get("kind") == "objects":
                    out.append((m["stamp_ns"], [(o["label"], o["x"], o["y"], o["cls_prob"]) for o in m["objects"]]))
    else:
        for f in json.load(open(os.path.join(path, "detections_run.json")))["frames"]:
            out.append((f["stamp"], [(o["label"], o["x"], o["y"], o["score"]) for o in f["objs"]]))
    return out


def fit_ref_time(a):
    """Estimate the node's ref_time per output from a TensorRT (or TT) run. The boxes of the run are in the LIDAR_TOP frame of the node's ref_time; those of a reference run made with a MODEL ref_time are in
    the frame of that time. The rigid motion between the two LIDAR_TOP frames is known from the TF for any trial time t: the reference boxes are moved into the frame of t; the cost of t is the sum over the
    run's boxes (score >= 0.3 on both sides) of the distance to the nearest same-class reference box, truncated at 0.5 m; the estimate is the median of the 1 ms trial times whose cost is within 2 % of the minimum.
    The network is not exactly shift-equivariant (the BEV grid cell is 0.68 m), so the estimate is good when the reference run is already close in time (run it twice: the second pass with the fit-window 0.05 0.05). No torch, seconds. The estimate has a precision of a few ms; the node does not log ref_time,
    so this is an ESTIMATE of an input of the baseline from the baseline's own output (a calibration of the one modelled input, not a comparison)."""
    host = NodeHost(a.bag)
    ref_info = json.load(open(os.path.join(a.ref_run, "ref_run_info.json")))
    ref_boxes = read_boxes(a.ref_run)
    run_boxes = read_boxes(a.fit_ref_time)
    T_el = T4(*host.static[(host.base, host.lidar)])

    def Twl(t):
        p, q = host.pose_at(t)
        return T4(p, q) @ T_el
    rows = []
    for k in range(min(len(ref_boxes), len(run_boxes), len(ref_info["frames"]))):
        if ref_boxes[k][0] != run_boxes[k][0]:
            raise SystemExit("output %d: stamps differ between the reference run and %s: the runs are not of the same bag" % (k, a.fit_ref_time))
        A = [(l, x, y) for l, x, y, sc in run_boxes[k][1] if sc >= 0.3]
        B = [(l, x, y) for l, x, y, sc in ref_boxes[k][1] if sc >= 0.3]
        t_old = ref_info["frames"][k]["ref_time_s"]
        Bl = np.array([b[0] for b in B])
        Bxy1 = np.array([[b[1], b[2], 0.0, 1.0] for b in B])
        best, curve = None, []
        for t in np.arange(t_old - a.fit_window[0], t_old + a.fit_window[1], 0.001):
            try:
                M = np.linalg.inv(Twl(t)) @ Twl(t_old)
            except TfError:
                continue
            P = (Bxy1 @ M.T)[:, :2]
            cost, n = 0.0, 0
            for l, x, y in A:                                       # nearest same-class reference box, distance truncated at 0.5 m (a missing partner costs 0.5)
                d = np.hypot(P[:, 0] - x, P[:, 1] - y)
                d[Bl != l] = 9e9
                dm = float(d.min()) if len(d) else 9e9
                cost += min(dm, 0.5)
                n += dm < 0.5
            curve.append((float(t), cost, n))
            if best is None or cost < best[0]:
                best = (cost, float(t), n)
        t_hat = best[1]
        near = [t for t, c, _n in curve if c <= best[0] * 1.02 + 1e-9]
        best = (best[2], [t_hat] if not near else near)
        t_hat = float(np.median(near)) if near else t_hat
        first_next = host.release_ts(k + 1) / 1e9 if k + 1 < host.n_sets else None
        rows.append({"k": k, "stamp_ns": run_boxes[k][0], "ref_time_s": round(t_hat, 4), "matches": best[0], "of": len(A), "within_2pct_of_best_cost_ms": round(1e3 * (max(best[1]) - min(best[1])), 1), "model_ref_time_s": round(t_old, 4),
                     "estimate_minus_first_message_of_next_set_s": None if first_next is None else round(t_hat - first_next, 4)})
        print("  output %2d: ref_time %.4f (model %.4f), %d of %d matched, delay after the first message of the next set %s s" % (k, t_hat, t_old, best[0], len(A), rows[-1]["estimate_minus_first_message_of_next_set_s"]))
    d = [r["estimate_minus_first_message_of_next_set_s"] for r in rows if r["estimate_minus_first_message_of_next_set_s"] is not None]
    summ = {"mean": round(sum(d) / len(d), 4), "median": round(sorted(d)[len(d) // 2], 4), "min": min(d), "max": max(d)} if d else {}
    print("fit-ref-time: %d outputs; delay after the first message of the next set: %s" % (len(rows), summ))
    os.makedirs(a.out, exist_ok=True)
    json.dump({"format": "ttaw-bevformer-ref-times/1", "bag": a.bag, "from_run": a.fit_ref_time, "reference_run": a.ref_run, "delay_after_first_message_of_next_set_s": summ, "rows": rows}, open(os.path.join(a.out, "ref_times.json"), "w"), indent=1)
    return 0


# ----------------------------------------------------------------------------------------------------------------- SCA capacity of the node's calibrations
def sca_capacity(a):
    """The server refuses a calibration with a camera that sees more than SCA_CAPACITY BEV cells (design 4.3): the per-frame numbers for this bag, from the package's own point sampling."""
    from tt_bevformer.host import calib as hcal
    from tt_bevformer.host import geometry as hgeo
    from tt_bevformer.reference import config as C

    host = NodeHost(a.bag, lidar_z=a.lidar_z)
    table = load_ref_times(a.ref_times)
    rows, worst_cam, worst_cov, over = [], 0, C.NUM_QUERY_BEV, 0
    for i in range(n_run_sets(host, a.sets, a.max_frames)):
        stamps, _ = host.set_stamps(i)
        kin = host.read_set(i)[1]
        try:
            nf = node_frame_for(host, i, a, table, kin, stamps)
        except TfError as e:
            print("  set %d: no TF at ref_time (%s): skipped" % (i, e))
            continue
        l2i = np.stack([hcal.lidar2img_from_sensor2lidar(nf["s2l"][c][:3, :3], nf["s2l"][c][:3, 3], np.array(nf["K"][c])) for c in CAMERAS]).astype(np.float32)[None]
        _ref_cam, valid = hgeo.point_sampling(l2i)
        m = valid.any(-1) if valid.ndim == 3 else valid
        counts = m.sum(1).astype(int).tolist()
        cov = int(m.any(0).sum())
        seen_max = int(m.sum(0).max())
        refused = max(counts) > C.SCA_CAPACITY or seen_max > C.SCA_MAX_CAMS_PER_QUERY
        over += int(refused)
        worst_cam, worst_cov = max(worst_cam, max(counts)), min(worst_cov, cov)
        rows.append({"set": i, "cells_per_camera": counts, "max_cells": max(counts), "coverage_cells": cov, "max_cameras_seeing_a_cell": seen_max, "refused": bool(refused)})
        print("  set %2d: cells per camera %s, coverage %d of %d, max cameras per cell %d%s" % (i, counts, cov, C.NUM_QUERY_BEV, seen_max, "  REFUSED" if refused else ""))
    print("sca-capacity: %d sets, largest camera %d of %d cells (margin %.1f %%), smallest coverage %d of %d, refused sets %d" % (
        len(rows), worst_cam, C.SCA_CAPACITY, 100.0 * (C.SCA_CAPACITY - worst_cam) / C.SCA_CAPACITY, worst_cov, C.NUM_QUERY_BEV, over))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump({"bag": a.bag, "capacity": C.SCA_CAPACITY, "max_cells": worst_cam, "min_coverage": worst_cov, "refused_sets": over, "rows": rows}, open(os.path.join(a.out, "sca_capacity.json"), "w"), indent=1)
    return 1 if over else 0


# ----------------------------------------------------------------------------------------------------------------- the reference run
def find_weights(wdir):
    from tt_bevformer.reference.weights import WEIGHTS_FILE
    for root in (wdir, os.path.join(wdir, "snapshots", PINNED_WEIGHTS_REVISION), os.path.join(wdir, "models--changh95--bevformer-small-weights", "snapshots", PINNED_WEIGHTS_REVISION)):
        p = os.path.join(root, WEIGHTS_FILE)
        if os.path.isfile(p):
            return p
    raise SystemExit("no %s under %s (mount ~/.cache/huggingface/hub there: its snapshot files are symlinks into hub/blobs)" % (WEIGHTS_FILE, wdir))


def run_reference(a, transport):
    if os.path.exists("/dev/tenstorrent"):
        raise SystemExit("/dev/tenstorrent is visible: this tool must run with NO device (docker run without --device)")
    import compare_detections as cd
    import torch
    from tt_bevformer.host import postprocess as hpost
    from tt_bevformer.host import temporal as htmp
    from tt_bevformer.host.inputs import prepare_request
    from tt_bevformer.reference import config as C

    torch.set_num_threads(a.threads)
    host = NodeHost(a.bag)
    n_run = n_run_sets(host, a.sets, a.max_frames)
    resize = node_resize()
    table = load_ref_times(a.ref_times)
    ref = None
    sha = None
    t_load = 0.0
    if not a.no_network:
        from tt_bevformer.reference.pipeline import BEVFormerReference
        wpath = find_weights(a.weights_dir)
        sha = file_sha256(wpath)
        if sha != PINNED_WEIGHTS_SHA256:
            raise SystemExit("weights sha256 %s is not the pinned %s" % (sha, PINNED_WEIGHTS_SHA256))
        t_load = time.time()
        ref = BEVFormerReference(wpath)
        t_load = time.time() - t_load
    label = a.label or ("ref_" + a.transport.replace(":", "_"))
    stream = {"id": a.stream_id or "ttaw-ref-%s-%d" % (os.path.basename(os.path.normpath(a.bag)), int(time.time() * 1000))}
    run = cd.RunData(label, a.bag)
    run.type_str = "autoware_perception_msgs/msg/DetectedObjects"
    run.source = "fp32 CPU reference of tt_bevformer.reference (BEVFormerReference), frames of %s, transport %s, stream %s (one stream, reset only on the first frame), %s" % (
        a.bag, a.transport, stream["id"], "ref_latency_s %g" % a.ref_latency_s if a.ref_time_source == REF_NODE_MODEL else "ref_time_source front_stamp")
    rows, ext, ext_frames = [], [], []
    t0 = time.time()
    prev_abs = None
    for i in range(n_run):
        stamps, spread = host.set_stamps(i)
        imgs, kin = host.read_set(i)
        try:
            nf = node_frame_for(host, i, a, table, kin, stamps)
        except TfError as e:
            print("  set %d: the node would publish nothing (no TF at ref_time: %s): skipped" % (i, e))
            continue
        rgb = {c: frame_rgb(imgs[c], resize) for c in CAMERAS}
        send, sizes = transport_images(rgb, transport)
        cal = calibration_block(nf)
        fs = prepare_request([{"camera": c, "image": send[c]} for c in CAMERAS], cal, {"id": stream["id"], "reset": i == 0, "T_world_from_ego": pose_matrix(nf)}, ego_block(nf))
        # the node's own can_bus (raw TF quaternion, natural slots) replaces the package's (w >= 0, training layout): the package's request path is kept as a cross-check
        pkg_abs = np.array(fs.can_bus_abs, np.float64)
        node_abs = nf["can_bus"].astype(np.float64)
        fs.can_bus_abs = node_abs
        d_can = float(np.abs(pkg_abs - node_abs).max())
        cb_step, use = htmp.temporal_can_bus(node_abs, prev_abs)
        prev_abs = node_abs
        row = {"frame": i, "stamp_ns": stamps[0], "ref_time_s": round(nf["ref_time_s"], 4), "use_prev_bev": float(use[0]), "can_bus_step": [float(v) for v in cb_step], "lidar2img_sum": float(fs.lidar2img.astype(np.float64).sum()),
               "request_can_bus_vs_node_max_abs": d_can, "quat_w": float(nf["e2g_q_wxyz"][0]), "silent_identity_cameras": nf["silent_identity_cameras"], "bytes_total": sum(sizes.values()),
               "set_spread_s": round(spread, 4)}
        if "ref_time_ns" in nf:                                  # front_stamp only: the exact ref_time (the key above is rounded to 0.1 ms)
            row["ref_time_ns"] = nf["ref_time_ns"]
        if ref is None:
            rows.append(row)
            print("  frame %d/%d (no network): can_bus step %s" % (i + 1, n_run, np.round(cb_step[[0, 1, 2, 16, 17]], 3).tolist()), flush=True)
            continue
        w0, c0 = time.perf_counter(), time.process_time()
        res = ref.step(fs, reset=(i == 0))
        wall, cpu = time.perf_counter() - w0, time.process_time() - c0
        det = hpost.decode(res.outputs_classes, res.outputs_coords, score_threshold=a.decode_threshold)
        objs, ex = node_objects(det, cd)
        run.frames.append(cd.Frame(stamps[0], None, "LIDAR_TOP", objs))
        ext_frames.append({"stamp_ns": stamps[0], "objects": ex})
        row.update({"objects": len(objs), "objects_ge0.2": sum(1 for o in objs if o.score >= 0.2), "wall_s": round(wall, 3), "cpu_s": round(cpu, 3)})
        rows.append(row)
        print("  frame %d/%d: %d objects (%d >= 0.2), %.1f s wall, %.1f s cpu" % (i + 1, n_run, len(objs), row["objects_ge0.2"], wall, cpu), flush=True)
    meta = {"tool": "ref_bevformer_cpu.py", "transport": a.transport, "stream_id": stream["id"], "sets": a.sets, "key_frames_in_bag": host.n_sets, "frames_run": len(run.frames), "decode_threshold": a.decode_threshold,
            "ref_latency_s": a.ref_latency_s, "ref_times_file": a.ref_times, "threads": a.threads, "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "weights_sha256": sha, "weights_revision": PINNED_WEIGHTS_REVISION,
            "image_tag": os.environ.get("TTAW_IMAGE_TAG"), "device_nodes_visible": [p for p in os.listdir("/dev") if p.startswith(("tenstorrent", "nvidia"))], "model_load_s": round(t_load, 2),
            "total_wall_s": round(time.time() - t0, 2), "total_cpu_s": round(sum(r.get("cpu_s", 0.0) for r in rows), 2), "no_network": ref is None, "camera_order": list(CAMERAS),
            "k_raw": {c: host.k[c] for c in CAMERAS}, "frames": rows}
    if a.ref_time_source != REF_NODE_MODEL:                      # the node-model run keeps its keys and values (byte-identical to wave 1); a front_stamp run has no delay to model
        meta["ref_time_source"] = a.ref_time_source
        meta["ref_latency_s"] = None
    if ref is None:
        os.makedirs(a.out, exist_ok=True)
        json.dump(meta, open(os.path.join(a.out, "ref_run_info.json"), "w"), indent=1)
        print("wrote %s/ref_run_info.json (no network)" % a.out)
        return 0
    cd.write_run_file(run, a.out, meta=meta)
    cut = cd.RunData(label + "_ge0.2", a.bag)
    cut.type_str, cut.source = run.type_str, run.source + " (cut at the node's default score threshold 0.2)"
    cut.frames = [cd.Frame(f.stamp, None, f.frame_id, [o for o in f.objs if o.score >= 0.2]) for f in run.frames]
    cd.write_run_file(cut, os.path.join(a.out, "s0.2"), meta=dict(meta, cut_at=0.2))
    json.dump({"format": "ttaw-bevformer-detections-ext/1", "frames": ext_frames}, open(os.path.join(a.out, "detections_ext.json"), "w"))
    json.dump(meta, open(os.path.join(a.out, "ref_run_info.json"), "w"), indent=1)
    print("wrote %s: %d frames, %d objects (%d >= 0.2), %.1f s wall, %.1f s cpu (transport %s, fp32 CPU, no device)" % (
        a.out, len(run.frames), sum(len(f.objs) for f in run.frames), sum(r["objects_ge0.2"] for r in rows), meta["total_wall_s"], meta["total_cpu_s"], a.transport))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bag")
    ap.add_argument("--out")
    ap.add_argument("--weights-dir", default="/ttaw_hf", help="the Hugging Face hub cache directory (it holds models--changh95--bevformer-small-weights/snapshots/<rev>/, whose files are symlinks into hub/blobs) or a directory holding bevformer_small_epoch_24.safetensors")
    ap.add_argument("--transport", default="lossless", help="lossless | jpeg:Q")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--sets", choices=("node", "all"), default="node", help="node: the N-1 sets the node publishes (default); all: every key frame (the last one with an extrapolated ref_time)")
    ap.add_argument("--ref-time-source", choices=REF_SOURCES, default=REF_NODE_MODEL,
                    help="the TF reference time of output k, as the node parameter ref_time_source of patch 0005: node-model (default, the wave 1 behaviour: a MODEL of the stock node's now(), see --ref-latency-s / --ref-times) | "
                         "front_stamp (exactly the header stamp of the FRONT camera image of key frame k: deterministic, nothing is modelled; takes no --ref-latency-s and no --ref-times)")
    ap.add_argument("--ref-latency-s", type=float, default=None, help="node-model source: delay between the first message of the NEXT set (the release of this set) and the node's now(): default 0.003")
    ap.add_argument("--stream-id", default=None)
    ap.add_argument("--decode-threshold", type=float, default=0.1)
    ap.add_argument("--label", default=None)
    ap.add_argument("--export-frames", action="store_true")
    ap.add_argument("--verify-dump", default=None, metavar="DIR")
    ap.add_argument("--no-network", action="store_true")
    ap.add_argument("--sca-capacity", action="store_true")
    ap.add_argument("--ref-times", default=None, metavar="FILE", help="per-output ref_time seconds (a JSON list, or ref_times.json of --fit-ref-time) instead of the model")
    ap.add_argument("--fit-ref-time", default=None, metavar="RUN_DIR", help="estimate the node's ref_time per output from this run's boxes (needs --ref-run and --out; no torch)")
    ap.add_argument("--fit-window", type=float, nargs=2, default=(0.25, 0.05), metavar=("BEFORE", "AFTER"), help="--fit-ref-time: trial times from model - BEFORE to model + AFTER seconds (default 0.25 0.05; use 0.05 0.05 when the reference run already uses a good model)")
    ap.add_argument("--ref-run", default=None, help="--fit-ref-time: the reference run (made with the model ref_time) whose boxes are moved to the trial frames")
    ap.add_argument("--lidar-z", type=float, default=None, help="--sca-capacity what-if: the height of LIDAR_TOP above base_link (default: the bag's)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    check_ref_time_options(a, ap)
    transport = parse_transport(a.transport)
    if a.ref_time_source != REF_NODE_MODEL and a.fit_ref_time:
        ap.error("--ref-time-source front_stamp has no meaning for --fit-ref-time (it estimates a modelled ref_time from a run's boxes)")
    if a.verify_dump:
        if not a.bag:
            ap.error("--bag is required")
        return verify_dump(a)
    if a.sca_capacity:
        if not a.bag:
            ap.error("--bag is required")
        return sca_capacity(a)
    if a.fit_ref_time:
        if not (a.bag and a.ref_run and a.out):
            ap.error("--fit-ref-time needs --bag, --ref-run and --out")
        return fit_ref_time(a)
    if not a.bag or not a.out:
        ap.error("--bag and --out are required (or --selftest)")
    if a.export_frames:
        return export_frames(a, transport)
    return run_reference(a, transport)


# ----------------------------------------------------------------------------------------------------------------- self-test (numpy only: no package, no torch, no bag)
def _hdr(b, sec, nsec, fid):
    b += struct.pack("<iI", sec, nsec)
    s = fid.encode() + b"\x00"
    b += struct.pack("<I", len(s)) + s


def _al(b, n):
    while (len(b) - 4) % n:
        b += b"\x00"


def selftest():
    ok_all = True

    def ck(name, cond, detail=""):
        nonlocal ok_all
        print("%s %s %s" % ("ok  " if cond else "FAIL", name, detail))
        ok_all &= bool(cond)
    # KinematicState with frame_id lengths 0 to 9 (every alignment case) and distinguishable values
    for fid in ("", "a", "world", "odom12345"):
        for child in ("", "base_link"):
            b = bytearray(b"\x00\x01\x00\x00")
            _hdr(b, 1557540817, 450004053, fid)
            _al(b, 4)
            s = child.encode() + b"\x00"
            b += struct.pack("<I", len(s)) + s
            _al(b, 8)
            pose = [1.5, -2.5, 3.5, 0.0, 0.0, 0.7071067811865476, 0.7071067811865476]
            b += struct.pack("<7d", *pose) + struct.pack("<36d", *([0.0] * 36))
            b += struct.pack("<6d", 11.0, 12.0, 13.0, 21.0, 22.0, 23.0) + struct.pack("<36d", *([0.0] * 36))
            b += struct.pack("<6d", 31.0, 32.0, 33.0, 41.0, 42.0, 43.0) + struct.pack("<36d", *([0.0] * 36))
            k = read_kinematic_state_cdr(bytes(b))
            ck("KinematicState reader (frame_id %r, child %r)" % (fid, child), k["frame_id"] == fid and k["child_frame_id"] == child and k["position"] == pose[:3] and k["quat_xyzw"] == pose[3:]
               and k["twist_linear"] == [11.0, 12.0, 13.0] and k["twist_angular"] == [21.0, 22.0, 23.0] and k["accel_linear"] == [31.0, 32.0, 33.0] and k["stamp_ns"] == 1557540817 * 10 ** 9 + 450004053)
    b = bytearray(b"\x00\x01\x00\x00")
    b += struct.pack("<I", 2)
    for st, child, t, q in ((1000, "base_link", (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)), (2000, "LIDAR_TOP", (0.0, 0.0, 1.5), (0.0, 0.0, 0.7071067811865476, 0.7071067811865476))):
        _al(b, 4)
        _hdr(b, 0, st, "world")
        _al(b, 4)
        s = child.encode() + b"\x00"
        b += struct.pack("<I", len(s)) + s
        _al(b, 8)
        b += struct.pack("<3d", *t) + struct.pack("<4d", *q)
    tf = read_tf_stamped_cdr(bytes(b))
    ck("stamped TFMessage reader", tf[0][:3] == (1000, "world", "base_link") and tf[1][0] == 2000 and tf[1][2] == "LIDAR_TOP" and tf[1][3] == (0.0, 0.0, 1.5))
    # the node arithmetic on a synthetic host (no bag: a bare object with the attributes node_frame uses)
    h = NodeHost.__new__(NodeHost)
    h.cams, h.base, h.world, h.lidar = CAMERAS, "base_link", "world", "LIDAR_TOP"
    ts = np.array([0, 100_000_000, 200_000_000, 300_000_000, 400_000_000, 500_000_000, 600_000_000, 700_000_000], dtype=np.int64)
    h.tf_t = ts + 10 ** 9
    h.tf_p = np.stack([np.array([5.0 * i, 0.5 * i, 0.0]) for i in range(len(ts))])
    yaws = [0.1 * i for i in range(len(ts))]
    h.tf_q = np.array([[math.cos(y / 2), 0.0, 0.0, math.sin(y / 2)] for y in yaws])
    h.static = {("base_link", "LIDAR_TOP"): (np.array([0.0, 0.0, 1.55]), np.array([1.0, 0.0, 0.0, 0.0])),
                **{("base_link", c): (np.array([1.0, 0.1 * i, 1.0]), np.array([0.5, -0.5, 0.5, -0.5])) for i, c in enumerate(CAMERAS)}}
    h.cam_frame = {c: c for c in CAMERAS}
    h.k = {c: {"k": [1000.0, 0, 800.0, 0, 1001.0, 450.0, 0, 0, 1], "height": 900, "width": 1600} for c in CAMERAS}
    kin = {"twist_linear": [1.0, 2.0, 3.0], "twist_angular": [4.0, 5.0, 6.0], "accel_linear": [7.0, 8.0, 9.0]}
    ref = 1.25
    stamps = [int(1.2 * 1e9)] * 6
    nf = h.node_frame(0, ref_time_s=ref, kin=kin, stamps_ns=stamps)
    p, q = h.pose_at(ref)
    ck("pose_at interpolates between samples (t = 1.25: halfway between 1.2 and 1.3: yaw 0.25 rad, position 12.5 / 1.25)", np.allclose(p, [12.5, 1.25, 0.0]) and abs(q[0] - math.cos(0.125)) < 1e-6 and abs(q[3] - math.sin(0.125)) < 1e-6)
    ck("pose_at at an exact sample is that sample", np.allclose(h.pose_at(1.3)[0], [15.0, 1.5, 0.0]) and np.allclose(h.pose_at(1.3)[1], h.tf_q[3]))
    try:
        h.pose_at(0.5)
        ck("pose_at outside the cache raises TfError", False)
    except TfError:
        ck("pose_at outside the cache raises TfError", True)
    ck("can_bus slots: [7:10] twist.linear, [10:13] twist.angular, [13:16] accel.linear (the node's natural order), [0:3] the ego position at ref_time",
       list(nf["can_bus"][7:16]) == [1, 2, 3, 4, 5, 6, 7, 8, 9] and np.allclose(nf["can_bus"][0:3], p, atol=1e-6))
    yaw_deg = math.degrees(2 * math.atan2(q[3], q[0]))
    ck("can_bus [17] is the yaw in degrees in [0, 360), [16] the same in radians", abs(nf["can_bus"][17] - yaw_deg) < 1e-4 and abs(nf["can_bus"][16] - math.radians(yaw_deg)) < 1e-6 and 0 <= nf["can_bus"][17] < 360)
    eg = ego_block(nf)
    ck("ego block under the swapped names: accel = can_bus[7:10], velocity = can_bus[13:16]", eg == {"accel": [1.0, 2.0, 3.0], "rotation_rate": [4.0, 5.0, 6.0], "velocity": [7.0, 8.0, 9.0]})
    # with an unmoving ego the camera pose in LIDAR_TOP is the static composition
    h2 = NodeHost.__new__(NodeHost)
    h2.__dict__.update(h.__dict__)
    h2.tf_p = np.zeros_like(h.tf_p) + np.array([3.0, 4.0, 0.0])
    h2.tf_q = np.array([[1.0, 0, 0, 0]] * len(ts))
    nf2 = h2.node_frame(0, ref_time_s=ref, kin=kin, stamps_ns=stamps)
    want = np.linalg.inv(T4(*h.static[("base_link", "LIDAR_TOP")])) @ T4(*h.static[("base_link", "CAM_FRONT")])
    ck("static ego: sensor2lidar = inv(base_link <- LIDAR_TOP) @ (base_link <- camera)", np.allclose(nf2["s2l"]["CAM_FRONT"], want, atol=1e-6))
    # ego motion between the camera stamp and ref_time moves the camera in the LIDAR_TOP frame by that motion (translation along the heading, here yaw 0)
    h3 = NodeHost.__new__(NodeHost)
    h3.__dict__.update(h.__dict__)
    h3.tf_p = np.array([[10.0 * i, 0.0, 0.0] for i in range(len(ts))])
    h3.tf_q = np.array([[1.0, 0, 0, 0]] * len(ts))
    nf3 = h3.node_frame(0, ref_time_s=1.4, kin=kin, stamps_ns=[int(1.3 * 1e9)] * 6)       # the camera stamp is 0.1 s BEFORE ref_time: the ego moved +10 m: the camera is 10 m behind in LIDAR_TOP
    ck("ego motion from the camera stamp to ref_time: the camera sits 10 m behind in the LIDAR_TOP frame of ref_time", abs(nf3["s2l"]["CAM_FRONT"][0, 3] - (nf2["s2l"]["CAM_FRONT"][0, 3] - 10.0)) < 1e-5)
    nf4 = h3.node_frame(0, ref_time_s=1.4, kin=kin, stamps_ns=[int(0.5 * 1e9)] + [int(1.3 * 1e9)] * 5)    # a camera stamp the cache does not cover: the node's SILENT identity pose
    ck("a failed TF lookup at a camera stamp is the silent identity pose and is counted", nf4["silent_identity_cameras"] == 1 and nf3["silent_identity_cameras"] == 0
       and not np.allclose(nf4["s2l"]["CAM_FRONT"], nf3["s2l"]["CAM_FRONT"]))
    ck("sensor2lidar is rounded to float32 like the node's members", np.array_equal(nf["s2l"]["CAM_FRONT"], nf["s2l"]["CAM_FRONT"].astype(np.float32).astype(np.float64)))
    # ref_time model
    h5 = NodeHost.__new__(NodeHost)
    h5.cams, h5.n_sets = CAMERAS, 3
    h5.img_idx = {c: [(0, 10 ** 9 + k * 5 * 10 ** 8 + (2 * 10 ** 6 if c == "CAM_BACK" else 0), 0) for k in range(3)] for c in CAMERAS}
    h5.can_idx = [(0, 10 ** 9 + k * 5 * 10 ** 8 + 1 * 10 ** 6) for k in range(3)]
    ck("release_ts is the FIRST of the 7 messages of the set (the node releases the previous set when it arrives), last_ts the last", h5.release_ts(0) == 10 ** 9 and h5.last_ts(0) == 10 ** 9 + 2 * 10 ** 6)
    ck("ref_time(k) = first message of set k+1 + latency", abs(h5.ref_time_s(0, 0.028) - (1.5 + 0.028)) < 1e-9 and abs(h5.ref_time_s(1, 0.0) - 2.0) < 1e-9)
    ck("ref_time of the last set extrapolates by the median period", abs(h5.ref_time_s(2, 0.0) - 2.5) < 1e-9)
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"rows": [{"k": 0, "ref_time_s": 9.5}, {"k": 2, "ref_time_s": 8.5}]}, fh)
    tab = load_ref_times(fh.name)
    os.unlink(fh.name)
    ck("--ref-times: a table by output index; an output without an entry falls back to the model", tab == {0: 9.5, 2: 8.5} and ref_time_for(None, 0, None, tab) == 9.5 and ref_time_for(None, 1, None, tab) is None and ref_time_for(None, 1, None, None) is None)
    ck("transport parser", parse_transport("lossless") == ("lossless", None) and parse_transport("jpeg:95") == ("jpeg", 95))
    cal = calibration_block(nf)
    ck("calibration block: LIDAR_TOP, no K scaling, K as floats (fx, cx, fy, cy, no skew), six cameras with 4x4 T_ref_from_camera", cal["frame_id"] == "LIDAR_TOP" and cal["scale_intrinsics"] is False and list(cal["cameras"]) == list(CAMERAS)
       and cal["cameras"]["CAM_FRONT"]["intrinsics"] == [[1000.0, 0.0, 800.0], [0.0, 1001.0, 450.0], [0.0, 0.0, 1.0]] and len(cal["cameras"]["CAM_FRONT"]["T_ref_from_camera"]) == 4)
    try:
        import io
        from PIL import Image
        arr = (np.arange(64 * 64 * 3) % 251).astype(np.uint8).reshape(64, 64, 3)
        enc = encode_jpeg(arr, 95)
        dec = np.asarray(Image.open(io.BytesIO(enc)).convert("RGB"))
        ck("JPEG q95 round trip through PIL decodes to the right shape and is lossy-close", dec.shape == arr.shape and abs(dec.astype(int) - arr.astype(int)).mean() < 12)
    except ImportError:
        ck("JPEG round trip (PIL not installed: skipped)", True)
    # --fit-ref-time on a synthetic scene: static objects seen from an ego that moves and turns; the "reference" boxes are in the LIDAR_TOP frame of a model time, the "run" boxes in the frame of the true time
    import tempfile
    host_t = NodeHost.__new__(NodeHost)
    host_t.cams, host_t.base, host_t.world, host_t.lidar = CAMERAS, "base_link", "world", "LIDAR_TOP"
    tn = np.arange(0, 5_000_000_000, 100_000_000, dtype=np.int64) + 10 ** 9
    host_t.tf_t = tn
    sec = (tn - tn[0]) / 1e9
    host_t.tf_p = np.stack([np.array([8.0 * x, 0.5 * x * x, 0.0]) for x in sec])
    yaw_t = 0.05 * sec + 0.02 * sec ** 2
    host_t.tf_q = np.array([[math.cos(y / 2), 0.0, 0.0, math.sin(y / 2)] for y in yaw_t])
    host_t.static = {("base_link", "LIDAR_TOP"): (np.array([0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0, 0.0]))}
    host_t.n_sets = 4
    host_t.img_idx = {c: [(0, 10 ** 9 + k * 5 * 10 ** 8, 0) for k in range(4)] for c in CAMERAS}
    host_t.can_idx = [(0, 10 ** 9 + k * 5 * 10 ** 8) for k in range(4)]
    rng = np.random.default_rng(3)
    world_pts = rng.uniform(-30, 60, (25, 2)) + np.array([10.0, 5.0])
    labels = rng.integers(0, 3, 25)

    def boxes_at(t):
        T_el = T4(*host_t.static[("base_link", "LIDAR_TOP")])
        p, q = host_t.pose_at(t)
        M = np.linalg.inv(T4(p, q) @ T_el)
        P = np.c_[world_pts, np.zeros(25), np.ones(25)] @ M.T
        return [(int(l), float(x), float(y), 0.9) for l, (x, y) in zip(labels, P[:, :2])]
    true_delay = 0.007
    with tempfile.TemporaryDirectory() as td:
        ref_dir, run_dir, out_dir = (os.path.join(td, n) for n in ("ref", "run", "out"))
        for d in (ref_dir, run_dir):
            os.makedirs(d)
        frames_info, ref_frames, run_lines = [], [], []
        for k in range(3):
            first_next = host_t.release_ts(k + 1) / 1e9
            t_model, t_true = first_next + 0.020, first_next + true_delay           # the reference was made with a delay 13 ms too long
            frames_info.append({"frame": k, "ref_time_s": t_model})
            ref_frames.append({"stamp": 1000 + k, "frame_id": "LIDAR_TOP", "objs": [{"label": l, "x": x, "y": y, "score": sc} for l, x, y, sc in boxes_at(t_model)]})
            run_lines.append(json.dumps({"kind": "objects", "stamp_ns": 1000 + k, "objects": [{"label": l, "x": x, "y": y, "cls_prob": sc} for l, x, y, sc in boxes_at(t_true)]}))
        json.dump({"frames": ref_frames}, open(os.path.join(ref_dir, "detections_run.json"), "w"))
        json.dump({"frames": frames_info}, open(os.path.join(ref_dir, "ref_run_info.json"), "w"))
        open(os.path.join(run_dir, "bboxes.jsonl"), "w").write("\n".join(run_lines) + "\n")
        real_host, globals()["NodeHost"] = NodeHost, (lambda bag, **kw: host_t)
        try:
            import io
            import contextlib
            args = argparse.Namespace(bag="x", fit_ref_time=run_dir, ref_run=ref_dir, out=out_dir, fit_window=(0.05, 0.05))
            with contextlib.redirect_stdout(io.StringIO()):
                rc = fit_ref_time(args)
        finally:
            globals()["NodeHost"] = real_host
        fit = json.load(open(os.path.join(out_dir, "ref_times.json")))
        errs = [abs(r["estimate_minus_first_message_of_next_set_s"] - true_delay) for r in fit["rows"]]
        ck("--fit-ref-time recovers the delay of a synthetic run (true 7 ms, reference made with 20 ms) to 2 ms on every output", rc == 0 and len(errs) == 3 and max(errs) <= 0.002, "errors %s" % [round(e * 1e3, 2) for e in errs])
        ck("ref_times.json rows feed --ref-times", load_ref_times(os.path.join(out_dir, "ref_times.json")).keys() == {0, 1, 2})
    # --ref-time-source front_stamp: the node parameter ref_time_source=front_stamp of patch 0005 (ref_time = the front camera's header stamp, exact nanoseconds, no modelled input)
    front_ns = 1_250_000_137
    st_f = [front_ns, front_ns + 3_000_000, front_ns + 6_000_000, front_ns - 40_000_000, front_ns - 40_000_000, front_ns - 40_000_000]      # slot 0 = CAM_FRONT; the back cameras 40 ms earlier
    nfs = h.node_frame(0, kin=kin, stamps_ns=st_f, ref_source=REF_FRONT_STAMP)
    pf, qf = h.pose_at_ns(front_ns)
    ck("front_stamp: ref_time is the front camera stamp in exact nanoseconds, ref_time_s its seconds", nfs["ref_time_ns"] == front_ns and nfs["ref_time_s"] == front_ns / 1e9 and "ref_time_ns" not in nf)
    ck("front_stamp: the ego pose is the TF at that stamp (not at a modelled time)", np.array_equal(nfs["e2g_t"], pf) and np.array_equal(nfs["e2g_q_wxyz"], qf) and np.allclose(pf, [12.5, 1.25, 0.0], atol=1e-6))
    ck("front_stamp: the front camera does not move between its stamp and ref_time: its sensor2lidar is the static composition",
       np.allclose(nfs["s2l"]["CAM_FRONT"], want, atol=1e-6) and not np.allclose(nfs["s2l"]["CAM_BACK"], want, atol=1e-3))
    pb, _qb = h.pose_at_ns(front_ns - 40_000_000)
    ck("front_stamp: a camera 40 ms earlier sits behind by the ego motion of those 40 ms (the pose at ITS OWN stamp, relative to the pose at ref_time)",
       np.linalg.norm(pf - pb) > 1.5 and abs(np.linalg.norm(nfs["s2l"]["CAM_BACK"][:3, 3] - np.linalg.inv(T4(*h.static[("base_link", "LIDAR_TOP")])).dot(T4(*h.static[("base_link", "CAM_BACK")]))[:3, 3]) - np.linalg.norm(pf - pb)) < 0.05)
    for bad in (dict(ref_time_s=1.3), ):
        try:
            h.node_frame(0, kin=kin, stamps_ns=st_f, ref_source=REF_FRONT_STAMP, **bad)
            ck("front_stamp refuses a ref_time_s", False)
        except ValueError:
            ck("front_stamp refuses a ref_time_s (nothing is modelled)", True)
    try:
        h.node_frame(0, kin=kin, stamps_ns=st_f, ref_source="later")
        ck("an unknown ref_source is refused", False)
    except ValueError:
        ck("an unknown ref_source is refused", True)
    try:
        h.node_frame(0, kin=kin, stamps_ns=[int(0.5 * 1e9)] + st_f[1:], ref_source=REF_FRONT_STAMP)
        ck("front_stamp: a front stamp outside the TF cache raises TfError (the node publishes nothing)", False)
    except TfError:
        ck("front_stamp: a front stamp outside the TF cache raises TfError (the node publishes nothing)", True)
    # the exact-nanosecond lookup against the float-second one at a real stamp size (1.56e9 s: a float64 holds 0.24 us): the position of a straight drive at 8 m/s is linear in time
    hb = NodeHost.__new__(NodeHost)
    hb.tf_t = np.arange(10, dtype=np.int64) * 100_000_000 + 1_557_540_817_000_000_000
    hb.tf_p = np.stack([np.array([0.8 * i, 0.0, 0.0]) for i in range(10)])
    hb.tf_q = np.array([[1.0, 0.0, 0.0, 0.0]] * 10)
    tn_b = 1_557_540_817_450_004_053
    x_exact = 8.0 * (tn_b - hb.tf_t[0]) / 1e9
    e_ns = abs(float(hb.pose_at_ns(tn_b)[0][0]) - x_exact)
    e_fl = abs(float(hb.pose_at(tn_b / 1e9)[0][0]) - x_exact)
    ck("pose_at_ns reproduces a 1.56e9 s stamp exactly (position error < 1e-9 m); the float-second path loses up to 1 um of it (kept for the byte-identity of the node-model path)", e_ns < 1e-9 and 0.0 <= e_fl < 2e-6, "exact %.2e m, float path %.2e m" % (e_ns, e_fl))
    ck("pose_at is pose_at_ns of the rounded nanoseconds (same arithmetic)", np.array_equal(h.pose_at(1.25)[0], h.pose_at_ns(1_250_000_000)[0]) and np.array_equal(h.pose_at(1.25)[1], h.pose_at_ns(1_250_000_000)[1]))
    # the option rules: front_stamp takes no delay and no table; the default applies the 0.003 s delay and changes nothing
    ns = argparse.Namespace
    r = check_ref_time_options(ns(ref_time_source=REF_NODE_MODEL, ref_latency_s=None, ref_times=None))
    ck("default node-model: the delay becomes 0.003 s", r.ref_latency_s == DEFAULT_LATENCY_S)
    r = check_ref_time_options(ns(ref_time_source=REF_NODE_MODEL, ref_latency_s=0.01, ref_times="x.json"))
    ck("node-model keeps --ref-latency-s and --ref-times", r.ref_latency_s == 0.01 and r.ref_times == "x.json")
    r = check_ref_time_options(ns(ref_time_source=REF_FRONT_STAMP, ref_latency_s=None, ref_times=None))
    ck("front_stamp with no delay and no table is accepted", r.ref_time_source == REF_FRONT_STAMP)
    for kw, what in ((dict(ref_latency_s=0.0, ref_times=None), "--ref-latency-s"), (dict(ref_latency_s=None, ref_times="x.json"), "--ref-times")):
        try:
            check_ref_time_options(ns(ref_time_source=REF_FRONT_STAMP, **kw))
            ck("front_stamp refuses %s" % what, False)
        except SystemExit as e:
            ck("front_stamp refuses %s" % what, what in str(e))
    print("selftest: %s" % ("PASS" if ok_all else "FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
