#!/usr/bin/env python3
"""pandaset_to_bag.py - PandaSet sequences (019, 090) -> a rosbag2 (sqlite3, uncompressed) that Autoware on ROS 2 Humble plays.

Phase 3 converter. Implements docs/phase0/data.md section 6 as refined by the Phase 3 recon. Host python3, chip-free, GPU-free,
nothing in the repository or in the dataset is written; the bag goes under $TTAW_HOME/data/bags/ (never git).

USAGE (plain python3, NOT "python3 -I": numpy, rosbags and Pillow live in the user site; start it from a cwd OUTSIDE the data tree)
  source scripts/env.sh
  scripts/autoware/pandaset_to_bag.py --seq 019 --out "$TTAW_HOME/data/bags/pandaset_019"                 # lidar track (default)
  scripts/autoware/pandaset_to_bag.py --seq 090 --out "$TTAW_HOME/data/bags/pandaset_090_d01" --track lidar --lidar-sensors 0,1   # variant dir: pandaset_090 stays the d=0 bag
  scripts/autoware/pandaset_to_bag.py --seq 019 --out "$TTAW_HOME/data/bags/pandaset_019_camera" --track camera   # BEVFormer-style, not consumed by a node yet
  scripts/autoware/pandaset_to_bag.py --seq 019 --out "$TTAW_HOME/data/bags/pandaset_019_yolox_front" --track yolox --cameras CAM_FRONT   # Phase 3b: YOLOX camera bag, 80 frames at 10 Hz
  scripts/autoware/pandaset_to_bag.py --seq 019 --out "$TTAW_HOME/data/bags/pandaset_019_bevdet" --track bevdet   # Phase 3c: the six-camera input of autoware_tensorrt_bevdet, 16 key frames at 2 Hz
  scripts/autoware/pandaset_to_bag.py --seq 019 --out "$TTAW_HOME/data/bags/pandaset_019_bevformer" --track bevformer   # Phase 3d: the input of autoware_tensorrt_bevformer, 16 key frames at 2 Hz
  scripts/autoware/pandaset_to_bag.py --selftest                                                          # no dataset needed for most checks
Options (defaults are the recon's choices; every open question of data.md 6.5 is a parameter, none is decided silently)
  --seq 019|090        sequence under --root (default root $TTAW_DATA/pandaset)
  --out DIR            the bag directory (must not exist; written as DIR.partial first and renamed; must not be inside the dataset tree).
                       --force replaces a previous output of THIS tool (a directory holding conversion_manifest.json), but only AFTER the
                       new bag is complete: the old one is parked as DIR.old, the new one is moved in, then DIR.old is deleted; on any failure
                       before that (dataset missing, sha256 mismatch, write error, SIGINT) the old bag is left exactly as it was
  --track lidar|camera|both|yolox|bevdet|bevformer     lidar = point cloud + TF + ego state; camera = 6 cameras + camera_info + can_bus + TF; both = one bag with all;
                       yolox (Phase 3b) = ONLY images + camera_info of the chosen cameras on the stock Autoware camera topics (no TF, no can_bus, no lidar):
                       the input of autoware_tensorrt_yolox, see "YOLOX camera bag" below;
                       bevdet (Phase 3c) = the six cameras resized to 1600x900 with camera_info (K scaled) and the STATIC base_link -> camera TF, on the topics of the
                       stock launch of autoware_tensorrt_bevdet: the input of that node, see "BEVDet camera bag" below;
                       bevformer (Phase 3d) = the six cameras at 1600x900 (K scaled), camera_info, static TF, dynamic world -> base_link and the can_bus KinematicState on the topics of the
                       stock launch of autoware_tensorrt_bevformer: the input of that node, see "BEVFormer camera bag" below (docs/phase3/bevformer-bag.md)
  --lidar-sensors 0|0,1         PandaSet sensor ids put into the cloud: 0 = Pandar64 spinning only (default; about 96k-107k points/frame, matches the
                                 p150 card's 2 x 106k), 0,1 adds the forward solid-state PandarGT (about 150k-171k/frame)
  --base-z-offset M    (default 0.0) the base_link origin sits M metres along the pose-frame z axis from the PandaSet pose origin. The pose
                       origin is about 0.29 m ABOVE the road, so M = -0.29 puts the road at z = 0 in base_link. Points: z_b = z_pose - M;
                       /tf translation t_wb = t_wl + R_wl * (0,0,M). Default 0: matches the existing TT-server PandaSet evidence in tt.md
  --lidar-top-xyz X Y Z    pose of the virtual LIDAR_TOP frame in base_link (rotation fixed Rz(-90 deg): x right / y forward / z up like nuScenes).
                       Default = the PandaSet pose frame itself = (0, 0, -M). The p150 BEVFormer package's convention is about 1.84 m above the road:
                       pass e.g. "0 0 1.84" to follow it (open decision, see data.md 6.4)
  --cloud-delay S      (default 0.05) a cloud is STORED S seconds after its header.stamp (its TF is stored AT the stamp): without that, a replayed
                       cloud overtakes the TF with the same stamp and 9 of 20 lookups fail (recon measurement)
  --cam-delay S        (default 0.05) the same for images / camera_info / can_bus: stored at lidar stamp + S
  --camera-first-frame K, --camera-step N   key frames K, K+N, ... (default 1 and 5: 16 frames at 2 Hz; K=1 because the camera stamp of frame 0
                       is 50 ms BEFORE the first TF, which would make the first world->base_link lookup at the camera stamp fail; K = 0 for --track yolox and
                       --track bevdet: neither looks anything up at the image stamp, so frame 0 is kept: bevdet = frames 0, 5, ..., 75; bevformer = frame 2: the node looks the ego pose up at every
                       camera stamp, frame 0 is before the first /tf sample and frame 1 is inside it by 0.1 to 0.3 ms only (back camera): frames 2, 7, ..., 77)
  --camera-rate HZ     (Phase 3b) the same as --camera-step 10/HZ (PandaSet is a 10 Hz dataset: HZ must be 10, 5, 2, 1, ...; 10 = every frame). Not with --camera-step.
                       The first key frame stays --camera-first-frame (default 1, except for --track yolox where it is 0: no TF is looked up, all 80 frames are kept)
  --cameras SLOTS      (Phase 3b) comma separated nuScenes slots to write (default all six), e.g. CAM_FRONT or CAM_FRONT,CAM_FRONT_LEFT. camera i of the list is camera<i>
                       on the Autoware topics (--camera-topics autoware). --track bevdet needs all six and takes no list
  --camera-topics nuscenes|autoware     nuscenes (default, unchanged) = /nuscenes/<SLOT>/{image,camera_info}; autoware = /sensing/camera/camera<i>/{image_rect_color,camera_info}
                       (default for --track yolox). frame_id stays the slot name (CAM_FRONT) in both
  --image-format raw|compressed|both    raw (default, unchanged) = sensor_msgs/Image <encoding>; compressed = sensor_msgs/CompressedImage format "bgr8; jpeg compressed bgr8"
                       carrying the ORIGINAL JPEG bytes of the dataset (no re-encoding, lossless; <image topic>/compressed: what autoware_image_transport_decompressor
                       turns into the raw topic); both = the two topics next to each other
  --camera-storage lidar|camera         storage time of the images: lidar stamp + --cam-delay (default, unchanged) or the camera's own stamp + --cam-delay (default for --track
                       yolox and bevdet: the replay cadence is then the camera's own cadence, independent of the lidar)
  --camera-info-lead-ms MS (default 1.0)  every camera_info is stored MS before its image, so a replay delivers it before the image (it used to share the image's
                       storage time and the order between the two was not defined: the camera_info of the DEFAULT camera track is therefore stored 1 ms earlier than
                       before Phase 3b, on purpose; the lidar track is untouched). 0 = the old behaviour exactly (same storage time, written after the image)
  --image-encoding bgr8|rgb8    (default bgr8; the BEVFormer node reads bgr8). Images are 1920x1080, full resolution, decoded from the JPEG with Pillow
                       (--track bevdet and bevformer: 1600x900, see below; bgr8 only)
  --bevformer-lead-s S    (Phase 3d, --track bevformer only, default 10.0) a camera_info of each camera every 0.5 s during the S seconds before the first image (the node reads only the first one
                       per camera, so the repeats rescue a node that is not subscribed yet); 0 = none
  --bevformer-static-preroll-s S  (Phase 3d, --track bevformer only, default 3.0) /tf_static is stored S seconds BEFORE the first camera_info: the node's cameraInfoCallback looks the static TF
                       up WITHOUT a try/catch, so a camera_info that overtakes the static TF throws out of the callback (docs/phase3/bevformer-design.md 6.3)
  --can-bus-layout natural|training  (Phase 3d, --track bevformer only, default natural) natural = twist.linear is the velocity and accel.linear the acceleration (what the node reads into
                       can_bus[7:10] and [13:16]); training = the two swapped (BEVFormer's training layout has acceleration in [7:10]); both sides of a comparison see the same numbers either way
  --bevdet-lead-s S    (Phase 3c, --track bevdet only, default 10.0) the images start S seconds after the first message of the bag: the static TF and a camera_info of each
                       camera every 0.5 s fill the lead-in, because the node subscribes to the images only AFTER it has all six camera_info and has built its model
                       (messages sent earlier are lost for good). 0 = no lead-in (camera_info of the first key frame only, stored 1 ms before its image)
  --velocity-source diff|gps    twist.linear of /localization/kinematic_state and can_bus: central differences of the TF poses (default; agrees with
                       the TF by construction) or meta/gps.json (forward = yvel, left = -xvel, up = 0)
  --write-clock HZ     also write a /clock topic at HZ (default 0 = none; the contract: replay with `ros2 bag play --clock 100`; with a /clock
                       topic in the bag the player must NOT get --clock)
  --max-frames N       convert only the first N lidar frames (tests)
  --no-verify-inputs   skip the sha256 check of every input file against $TTAW_DATA/pandaset.provenance/SHA256SUMS (default: checked)

What is written (rosbag2 metadata version 8: version 9, the rosbags default, is unreadable by Humble's ros2 bag)
  lidar track  /sensing/lidar/concatenated/pointcloud  sensor_msgs/msg/PointCloud2  base_link, PointXYZIRC point_step 16 (x y z f32 @0 4 8,
                 intensity u8 @12 = the raw 0..255 value, return_type u8 @13 = 0, channel u16 @14 = 0), 10 Hz, offered best_effort/volatile/5
               /tf  world -> base_link at every lidar stamp (R_wb = R_wl * Rz(+90 deg), the pose frame is x right / y forward);  reliable/100
               /tf_static  map -> world identity, base_link -> LIDAR_TOP (transient_local)
               /localization/kinematic_state  nav_msgs/msg/Odometry (frame map, child base_link; pose = the TF pose, twist = body frame)
               /localization/acceleration  geometry_msgs/msg/AccelWithCovarianceStamped (frame base_link; differences, noisy, no gravity)
  camera track (implemented and replay-checked, but NOT consumed yet: no BEVFormer node has run on it)
               /nuscenes/CAM_{FRONT,FRONT_LEFT,FRONT_RIGHT,BACK_LEFT,BACK_RIGHT,BACK}/image  sensor_msgs/msg/Image (offered RELIABLE: the BEVFormer
                 node subscribes with QoS{1}), .../camera_info, /nuscenes/can_bus  autoware_localization_msgs/msg/KinematicState (frame world),
                 /tf_static adds base_link -> CAM_* (per-camera median of inverse(T_world_base(t_cam)) * T_world_cam over the sequence, see below)
  common       header.stamp = lidar/timestamps.json[frame] with ONE conversion (sec = floor, nanosec = round) for cloud, TF, odometry and can_bus
               (per the recon that stamp is the END of the Pandar64 sweep: the per-point times span stamp-0.101 .. stamp+0.002 s);
               storage time = stamp (TF, odometry, acceleration), stamp + delay (cloud, images). NO /clock unless --write-clock.
  YOLOX camera bag (--track yolox, Phase 3b; docs/phase3/yolox-backend.md)
               /sensing/camera/camera<i>/image_rect_color  sensor_msgs/msg/Image bgr8 1920x1080, header.stamp = the camera's own stamp, frame_id CAM_FRONT, offered reliable/volatile/10
                 (and, with --image-format compressed|both, .../image_rect_color/compressed CompressedImage), /sensing/camera/camera<i>/camera_info (before the first image),
                 NO /tf, NO /clock, NO can_bus: the node reads one image topic only. Replay on WALL time: `ros2 bag play BAG --delay 3 --disable-keyboard-controls` (no --clock)
  BEVDet camera bag (--track bevdet, Phase 3c; docs/phase3/bevdet-bag.md has the contract table and the evidence from the node's source)
               /nuscenes/CAM_{FRONT_LEFT,FRONT,FRONT_RIGHT,BACK_LEFT,BACK,BACK_RIGHT}/image  sensor_msgs/msg/Image bgr8 1600x900 (the node's src_size; resized from the
                 1920x1080 JPEG with cv2.INTER_LINEAR, reproduced bit for bit in numpy, so the node's own resize is a no-op), header.stamp = the camera's own stamp, frame_id =
                 the slot name, offered reliable/volatile/10, at 2 Hz by default (frames 0, 5, ..., 75 = 16 key frames; --camera-rate 5|10 gives 40|80, not recommended);
               /nuscenes/CAM_*/camera_info  K, P = the dataset intrinsics x 1600/1920 (the node keeps CameraInfo.k raw and never rescales it: the intrinsics must belong to
                 the 1600x900 image it is given), width 1600, height 900; one before the first image of each camera, repeated every 0.5 s in the lead-in and with every key
                 frame (the node reads only the FIRST message per camera but retries its TF lookup on the next one, so a repeat costs nothing and rescues a lost one);
               /tf_static  base_link -> CAM_* ONLY (transient_local; the per-camera median extrinsic of the camera track, optical frames: x right / y down / z forward);
               NO /tf, NO /clock, NO can_bus, NO lidar: the node reads no ego pose, no dynamic TF and no clock (it looks the static TF up at Time(0)).
               Replay on WALL time: `ros2 bag play BAG --delay 3 --disable-keyboard-controls` (no --clock) with the node already started; play the WHOLE bag, never --start-offset (it skips the
               stored /tf_static and the node then never initialises).
  BEVFormer camera bag (--track bevformer, Phase 3d; docs/phase3/bevformer-bag.md has the contract table and the evidence from the node's source)
               /nuscenes/CAM_*/image  bgr8 1600x900 (cv2.INTER_LINEAR reproduced bit for bit, K scaled by 1600/1920, as for bevdet), header.stamp = the camera's own stamp, 2 Hz key frames
                 2, 7, ..., 77 (16: the first key frame is frame 2, not 0 or 1: the node looks the ego pose up at every camera stamp and a stamp before the first /tf sample silently becomes an identity pose),
               /nuscenes/CAM_*/camera_info  (one before each image + a lead-in every 0.5 s), /nuscenes/can_bus  autoware_localization_msgs/msg/KinematicState (frame world, stamp = the lidar stamp
                 of the key frame, stored 50 ms later), /tf world -> base_link at 10 Hz over the whole sequence, /tf_static map -> world, base_link -> LIDAR_TOP (default (0, 0, 1.55): 1.84 m above the road)
                 and base_link -> CAM_* (stored --bevformer-static-preroll-s before the first camera_info). NO /clock: the node needs sim time, the PLAYER makes the clock:
                 `ros2 bag play BAG --clock 100` with `use_sim_time:=true` on the node.
  next to it   conversion_manifest.json (arguments, counts, statistics, input hashes) and ATTRIBUTION.txt (PandaSet terms, data.md 5.6)
Check a result:  scripts/autoware/pandaset_bag_check.py host BAG   (decode and compare, host) and  ... ros BAG   (replay into a subscriber in the Autoware container); see its header.
Replay (recon contract): ros2 bag play BAG --clock 100 --disable-keyboard-controls --rate 1.0 [--topics ...] and start recorders FIRST; a single pass
(a looped 7.9 s bag restarts /clock and the poses; the first frame of every loop would densify against the stale last frame of the previous loop).

Rules (data.md 5.5): the lidar *.pkl.gz are NEVER unpickled; the two raw buffers are cut out of the opcode stream by scripts/data/pandaset_inspect.load_cloud
(pickletools.genops, nothing constructed) and the layout is asserted. The camera JPEGs are decoded with Pillow (sha256-checked against the extraction record
first). Camera extrinsic improvement over data.md 6.4: the ego pose is INTERPOLATED to each camera stamp (cameras precede the lidar stamp by 50 ms, at 11-17 m/s
that is 0.55-0.85 m of motion) before inverse(T_world_base) * T_world_cam is formed.
PandaSet licence: CC BY 4.0 plus the Dataset Terms; the output is derived data, keep it out of git and do not re-host it.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from importlib import util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOL_VERSION = "1.0"

# ---------------------------------------------------------------------------------------------------- constants
T_CLOUD = "/sensing/lidar/concatenated/pointcloud"
T_TF = "/tf"
T_TF_STATIC = "/tf_static"
T_CLOCK = "/clock"
T_ODOM = "/localization/kinematic_state"
T_ACCEL = "/localization/acceleration"
T_CAN_BUS = "/nuscenes/can_bus"
# PandaSet camera directory -> nuScenes slot name (geometric mapping, data.md 6.4)
CAMERAS = (("front_camera", "CAM_FRONT"), ("front_left_camera", "CAM_FRONT_LEFT"), ("front_right_camera", "CAM_FRONT_RIGHT"),
           ("left_camera", "CAM_BACK_LEFT"), ("right_camera", "CAM_BACK_RIGHT"), ("back_camera", "CAM_BACK"))
IMG_W, IMG_H = 1920, 1080
BEVDET_W, BEVDET_H = 1600, 900                    # data_config.src_size [900, 1600] of the node's bevdet_r50_4dlongterm_depth.yaml (the size cloneAndResize() resizes to)
BEVDET_INFO_PERIOD = 0.5                          # s between the camera_info repeats of the lead-in (BEVDet and BEVFormer tracks)
BEVFORMER_LIDAR_TOP_ABOVE_POSE_ORIGIN = 1.55      # m: nuScenes' LIDAR_TOP is about 1.84 m above the road, the PandaSet pose origin about 0.29 m above it (docs/phase0/data.md 5.4)
CAM_SLOTS = tuple(slot for _cdir, slot in CAMERAS)
JPEG_FORMAT = "bgr8; jpeg compressed bgr8"       # what image_transport's compressed plugin publishes for a bgr8 source; cv::imdecode returns BGR for any JPEG


def camera_topics(topic_style, index, slot):
    """(image topic, compressed image topic, camera_info topic) of camera INDEX / SLOT in the chosen topic style."""
    if topic_style == "autoware":
        base = f"/sensing/camera/camera{index}"
        return f"{base}/image_rect_color", f"{base}/image_rect_color/compressed", f"{base}/camera_info"
    return f"/nuscenes/{slot}/image", f"/nuscenes/{slot}/image/compressed", f"/nuscenes/{slot}/camera_info"
RZ90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])        # base_link axes (x fwd, y left) expressed in the pose frame (x right, y fwd)
Q_Z90 = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))              # (w, x, y, z) of Rz(+90 deg)
Q_ZM90 = (math.cos(math.pi / 4), 0.0, 0.0, -math.sin(math.pi / 4))
KS_TYPE = "autoware_localization_msgs/msg/KinematicState"
KS_MSG = ("# KinematicState represents an estimate of a position, velocity and acceleration in free space.\n"
          "# The pose_with_covariance is in the coordinate frame given by header.frame_id\n"
          "# The twist_with_covariance and accel_with_covariance are in the coordinate frame given by the child_frame_id\n"
          "std_msgs/Header header\nstring child_frame_id\ngeometry_msgs/PoseWithCovariance pose_with_covariance\n"
          "geometry_msgs/TwistWithCovariance twist_with_covariance\ngeometry_msgs/AccelWithCovariance accel_with_covariance\n")   # autoware_msgs KinematicState.msg
ATTRIBUTION = (
    "Contains PandaSet data by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd., licensed under CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/) together with the PandaSet Dataset Terms of Use. "
    "Source: https://huggingface.co/datasets/georghess/pandaset (unofficial mirror of https://pandaset.org). "
    "The data were modified: converted to ROS 2 messages (poses re-expressed in a base_link frame, points moved into that frame, "
    "images re-encoded) and may be subsampled and overlaid with model output. Scale AI and Hesai are not affiliated with and do not endorse this work.\n"
    "This bag is derived data: keep it out of git, do not re-host it publicly, and do not show its camera frames without a decision "
    "(docs/phase0/data.md 5.6).\n")


def die(msg, rc=2):
    print(f"pandaset_to_bag.py: {msg}", file=sys.stderr)
    sys.exit(rc)


# ---------------------------------------------------------------------------------------------------- geometry (all quaternions are (w, x, y, z))
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    """Rotation matrix -> unit quaternion (w, x, y, z) with w >= 0 (Shepperd's method)."""
    R = np.asarray(R, float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = ((0.25 * s), (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)
    q = np.array(q, float)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_mul(a, b):
    """Hamilton product a (x) b, left operand first (rotation b is applied first)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def slerp(q0, q1, u):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - u) * th) * q0 + math.sin(u * th) * q1) / math.sin(th)


def rotvec_from_quat(q):
    q = np.asarray(q, float)
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-12:
        return 2.0 * q[1:]
    return q[1:] / s * (2.0 * math.atan2(s, q[0]))


def project_to_so3(R):
    u, _s, vt = np.linalg.svd(R)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def ddt(x, t):
    """Derivative of a series x (N, k) sampled at t (N,): central differences (non-uniform), one-sided at the ends."""
    x = np.asarray(x, float)
    t = np.asarray(t, float)
    out = np.empty_like(x)
    if len(t) < 2:
        out[:] = 0.0
        return out
    out[1:-1] = (x[2:] - x[:-2]) / (t[2:] - t[:-2])[:, None]
    out[0] = (x[1] - x[0]) / (t[1] - t[0])
    out[-1] = (x[-1] - x[-2]) / (t[-1] - t[-2])
    return out


def stamp_parts(t):
    """The ONE seconds -> (sec, nanosec) conversion used for every header and storage time (exact stamp equality across topics)."""
    sec = int(math.floor(t))
    nsec = int(round((t - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec, nsec = sec + 1, nsec - 1_000_000_000
    return sec, nsec


def stamp_ns(t):
    s, n = stamp_parts(t)
    return s * 1_000_000_000 + n


# ---------------------------------------------------------------------------------------------------- pure conversion functions
def base_poses(lidar_pos, lidar_q, z_offset):
    """PandaSet lidar poses (pose frame x right / y forward / z up) -> base_link poses in the world frame.
    R_wb = R_wl * Rz(+90 deg), q_wb = q_wl (x) q_z(+90 deg) (Hamilton, left operand first), t_wb = t_wl + R_wl * (0, 0, z_offset)."""
    n = len(lidar_pos)
    q_wb = np.empty((n, 4))
    R_wb = np.empty((n, 3, 3))
    t_wb = np.empty((n, 3))
    for i in range(n):
        ql = np.asarray(lidar_q[i], float)
        ql = ql / np.linalg.norm(ql)
        Rl = quat_to_mat(ql)
        qb = quat_mul(ql, Q_Z90)
        qb /= np.linalg.norm(qb)
        q_wb[i] = qb if qb[0] >= 0 else -qb
        R_wb[i] = Rl @ RZ90
        t_wb[i] = np.asarray(lidar_pos[i], float) + Rl @ np.array([0.0, 0.0, z_offset])
    return q_wb, R_wb, t_wb


def cloud_to_base(xyz_world, R_wb, t_wb):
    """p_b = R_wb^T (p_w - t_wb) for every row (float64 in, float64 out)."""
    return (np.asarray(xyz_world, float) - t_wb) @ R_wb


PC_DTYPE = np.dtype({"names": ["x", "y", "z", "intensity", "return_type", "channel"], "formats": ["<f4", "<f4", "<f4", "u1", "u1", "<u2"],
                     "offsets": [0, 4, 8, 12, 13, 14], "itemsize": 16})
PC_FIELDS = (("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 2), ("return_type", 13, 2), ("channel", 14, 4))   # name, offset, datatype (FLOAT32 7, UINT8 2, UINT16 4)


def pack_xyzirc(xyz, intensity, return_type=0, channel=0):
    arr = np.zeros(len(xyz), PC_DTYPE)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["intensity"] = intensity
    arr["return_type"] = return_type
    arr["channel"] = channel
    return arr


def select_points(f64, d, sensors):
    """f64 = (5, N) x y z i t (world frame), d = (N,) sensor id. Returns (xyz_world float64 (M, 3), intensity uint8 (M,), stats); the file
    order is kept. Rows with a non-finite coordinate are dropped (is_dense = true needs that); nothing else is filtered."""
    keep = np.isin(d, np.asarray(sensors, np.int64))
    xyz = f64[:3].T[keep]
    inten = f64[3][keep]
    finite = np.isfinite(xyz).all(axis=1) & np.isfinite(inten)
    non_int = int(np.count_nonzero(inten[finite] != np.rint(inten[finite])))
    out_of_range = int(np.count_nonzero((inten[finite] < 0) | (inten[finite] > 255)))
    stats = {"selected": int(keep.sum()), "non_finite_dropped": int((~finite).sum()), "intensity_non_integer": non_int,
             "intensity_out_of_0_255": out_of_range}
    return xyz[finite], np.clip(np.rint(inten[finite]), 0, 255).astype(np.uint8), stats


def interp_pose(ts, pos, quats, t):
    """Pose at time t between samples (linear position, slerp rotation); None outside [ts[0], ts[-1]] (no extrapolation)."""
    if t < ts[0] or t > ts[-1]:
        return None
    j = int(np.searchsorted(ts, t, side="right")) - 1
    j = min(max(j, 0), len(ts) - 2)
    u = (t - ts[j]) / (ts[j + 1] - ts[j])
    return (1 - u) * pos[j] + u * pos[j + 1], slerp(quats[j], quats[j + 1], u)


def camera_extrinsics(lidar_t, q_wb, t_wb, cam_t, cam_pos, cam_q, interpolate=True):
    """T_base_cam for every camera frame whose stamp lies inside the lidar stamp range: inverse(T_world_base(t_cam)) * T_world_cam[f].
    interpolate=False pairs frame f with the lidar pose f (the naive pairing of data.md 6.4). Returns (frames, R (k,3,3), t (k,3))."""
    frames, Rs, ts_ = [], [], []
    for f in range(len(cam_t)):
        if interpolate:
            ip = interp_pose(lidar_t, t_wb, q_wb, cam_t[f])
            if ip is None:
                continue
            tb, qb = ip
        else:
            if f >= len(lidar_t):
                break
            tb, qb = t_wb[f], q_wb[f]
        Rb = quat_to_mat(qb / np.linalg.norm(qb))
        Rc = quat_to_mat(np.asarray(cam_q[f], float) / np.linalg.norm(cam_q[f]))
        frames.append(f)
        Rs.append(Rb.T @ Rc)
        ts_.append(Rb.T @ (np.asarray(cam_pos[f], float) - tb))
    return np.array(frames), np.array(Rs), np.array(ts_)


def median_extrinsic(Rs, ts_):
    """Per-camera median: translation component-wise, rotation = element-wise median of the matrices projected back onto SO(3)."""
    return project_to_so3(np.median(Rs, axis=0)), np.median(ts_, axis=0)


def extrinsic_spread(Rs, ts_, Rm, tm):
    """Largest translation deviation (m) and largest rotation deviation (deg) of the samples from the median extrinsic."""
    dt = np.linalg.norm(ts_ - tm, axis=1)
    ang = []
    for R in Rs:
        c = (np.trace(Rm.T @ R) - 1.0) / 2.0
        ang.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return float(dt.max()), float(max(ang)), float(np.sqrt(np.mean(dt ** 2)))


def _linear_taps(n_src, n_dst):
    """One axis of cv2.resize(..., INTER_LINEAR) for uint8: first source index and the two 11-bit coefficients of every destination index
    (pixel-centre mapping (d + 0.5) * n_src / n_dst - 0.5 in float32, edge clamp, coefficients round(w * 2048) like saturate_cast<short>)."""
    scale = n_src / n_dst
    idx, a0, a1 = np.empty(n_dst, np.int64), np.empty(n_dst, np.int64), np.empty(n_dst, np.int64)
    for d in range(n_dst):
        fx = np.float32((d + 0.5) * scale - 0.5)
        sx = int(np.floor(fx))
        fx = np.float32(fx - np.float32(sx))
        if sx < 0:
            sx, fx = 0, np.float32(0)
        if sx >= n_src - 1:
            sx, fx = n_src - 1, np.float32(0)
        idx[d] = sx
        a0[d] = int(np.rint(np.float32(np.float32(1) - fx) * np.float32(2048)))
        a1[d] = int(np.rint(fx * np.float32(2048)))
    return idx, a0, a1


def resize_linear_u8(img, w, h):
    """img (H, W, C) uint8 -> (h, w, C) uint8, bit for bit what cv::resize(img, Size(w, h)) (the default INTER_LINEAR, the call of the BEVDet node's cloneAndResize)
    returns in the node image's OpenCV 4.5.4 (the SIMD path: horizontal pass with 11-bit weights in int32, vertical pass ((a >> 4) * b >> 16 + ... + 2) >> 2).
    Pillow cannot stand in: its BILINEAR filter is antialiased, cv2's is not. Verified against cv2 inside the Autoware image (docs/phase3/bevdet-bag.md): max difference 0."""
    height, width = img.shape[:2]
    xi, xa0, xa1 = _linear_taps(width, w)
    yi, ya0, ya1 = _linear_taps(height, h)
    x1, y1 = np.minimum(xi + 1, width - 1), np.minimum(yi + 1, height - 1)
    src = img.astype(np.int64)
    hz = src[:, xi, :] * xa0[None, :, None] + src[:, x1, :] * xa1[None, :, None]
    t0, t1 = hz[yi], hz[y1]
    out = (((t0 >> 4) * ya0[:, None, None]) >> 16) + (((t1 >> 4) * ya1[:, None, None]) >> 16)
    return np.clip((out + 2) >> 2, 0, 255).astype(np.uint8)


def kinematics(t, q_wb, R_wb, t_wb, gps_vel=None):
    """Body-frame twist and acceleration per frame from the base_link poses. t (N,), q_wb (N, 4), R_wb (N, 3, 3), t_wb (N, 3).
    Linear velocity: central differences of the position rotated into the body frame (or gps_vel = (N, 3) body-frame values). Angular velocity: the
    rotation vector of q[k-1]^* q[k+1] over the time difference (body frame). Acceleration: differences of the world velocity rotated into the body frame
    (the second difference of 10 Hz poses is noisy; gravity is not included)."""
    v_w = ddt(t_wb, t)
    v_b = np.einsum("nji,nj->ni", R_wb, v_w) if gps_vel is None else np.asarray(gps_vel, float)
    n = len(t)
    w_b = np.zeros((n, 3))
    for k in range(n):
        a, b = (k - 1, k + 1) if 0 < k < n - 1 else ((0, 1) if k == 0 else (n - 2, n - 1))
        if n < 2:
            break
        w_b[k] = rotvec_from_quat(quat_mul(quat_conj(q_wb[a]), q_wb[b])) / (t[b] - t[a])
    a_w = ddt(v_w, t)
    a_b = np.einsum("nji,nj->ni", R_wb, a_w)
    return v_b, w_b, a_b


# ---------------------------------------------------------------------------------------------------- the sequence abstraction (real or synthetic)
@dataclass
class Sequence:
    name: str
    lidar_t: np.ndarray                       # (N,) Unix seconds
    lidar_pos: np.ndarray                     # (N, 3) world
    lidar_q: np.ndarray                       # (N, 4) w x y z
    gps_vel: object = None                    # (N, 2) xvel, yvel, or None
    load_cloud: object = None                 # frame -> (f64 (5, M), d (M,))
    cams: dict = field(default_factory=dict)  # PandaSet cam dir -> {"fx","fy","cx","cy","t","pos","q","image": frame -> uint8 RGB (H, W, 3)}
    inputs: list = field(default_factory=list)  # relative paths of every input file (for the sha256 check / manifest)


def _load_inspect():
    path = HERE.parent / "data" / "pandaset_inspect.py"
    sys.dont_write_bytecode = True
    spec = util.spec_from_file_location("pandaset_inspect", path)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)            # only defines functions; main() is guarded by __name__
    return mod


def _poses(path):
    p = json.loads(Path(path).read_text())
    pos = np.array([[e["position"][k] for k in "xyz"] for e in p], float)
    q = np.array([[e["heading"][k] for k in "wxyz"] for e in p], float)
    return pos, q


def default_root():
    return Path(os.environ.get("TTAW_DATA", str(Path.home() / "data" / "tt-autoware"))) / "pandaset"


def load_sequence(root, seq, want_cameras, max_frames=None):
    """Read PandaSet sequence SEQ under ROOT. Lidar clouds are read lazily and only through pandaset_inspect.load_cloud (never unpickled)."""
    base = Path(root) / seq
    if not (base / "lidar" / "poses.json").is_file():
        die(f"{base}/lidar/poses.json not found (extract with scripts/data/pandaset_extract.py first)")
    pi = _load_inspect()
    lidar_t = np.array(json.loads((base / "lidar" / "timestamps.json").read_text()), float)
    lidar_pos, lidar_q = _poses(base / "lidar" / "poses.json")
    n = len(lidar_t) if max_frames is None else min(len(lidar_t), max_frames)
    inputs = [f"{seq}/lidar/poses.json", f"{seq}/lidar/timestamps.json"] + [f"{seq}/lidar/{i:02d}.pkl.gz" for i in range(n)]
    gps = None
    gp = base / "meta" / "gps.json"
    if gp.is_file():
        g = json.loads(gp.read_text())
        gps = np.array([[e["xvel"], e["yvel"]] for e in g], float)[:n]
        inputs.append(f"{seq}/meta/gps.json")

    def load_cloud(frame):
        return pi.load_cloud(str(base / "lidar" / f"{frame:02d}.pkl.gz"))

    cams = {}
    if want_cameras:
        from PIL import Image                                     # noqa: PLC0415 (only the camera track needs Pillow)

        for cdir, _slot in CAMERAS:
            cb = base / "camera" / cdir
            intr = json.loads((cb / "intrinsics.json").read_text())
            ct = np.array(json.loads((cb / "timestamps.json").read_text()), float)
            cpos, cq = _poses(cb / "poses.json")
            inputs += [f"{seq}/camera/{cdir}/{x}" for x in ("intrinsics.json", "timestamps.json", "poses.json")]

            def image(frame, _cb=cb, _Image=Image):
                with _Image.open(_cb / f"{frame:02d}.jpg") as im:
                    im.load()
                    if im.size != (IMG_W, IMG_H):
                        die(f"{_cb}/{frame:02d}.jpg is {im.size}, expected {(IMG_W, IMG_H)}")
                    return np.asarray(im.convert("RGB"))

            def jpeg(frame, _cb=cb):
                return (_cb / f"{frame:02d}.jpg").read_bytes()          # the dataset's own JPEG bytes (--image-format compressed)

            cams[cdir] = {"fx": intr["fx"], "fy": intr["fy"], "cx": intr["cx"], "cy": intr["cy"], "t": ct,
                          "pos": cpos, "q": cq, "image": image, "jpeg": jpeg}
    return Sequence(seq, lidar_t[:n], lidar_pos[:n], lidar_q[:n], gps, load_cloud, cams, inputs)


def camera_inputs_for_frames(seq_name, frames, slots=None):
    """The JPEG files a conversion reads (all six cameras unless SLOTS, an iterable of nuScenes slot names, limits them)."""
    return [f"{seq_name}/camera/{cdir}/{f:02d}.jpg" for cdir, slot in CAMERAS if slots is None or slot in slots for f in frames]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(root, rel_paths, sums_path):
    sums = {}
    for line in Path(sums_path).read_text().splitlines():
        if line.strip():
            h, _, p = line.partition("  ")
            sums[p.strip()] = h
    bad = []
    for rp in rel_paths:
        if rp not in sums:
            bad.append(f"{rp}: not in {sums_path}")
        elif sha256_file(Path(root) / rp) != sums[rp]:
            bad.append(f"{rp}: sha256 differs from the extraction record")
    if bad:
        die("input verification failed:\n  " + "\n  ".join(bad[:20]), 3)
    return len(rel_paths)


# ---------------------------------------------------------------------------------------------------- the bag writer
@dataclass
class Opts:
    track: str = "lidar"
    sensors: tuple = (0,)
    base_z: float = 0.0
    lidar_top_xyz: object = None
    cloud_delay: float = 0.05
    cam_delay: float = 0.05
    cam_first: int = 1
    cam_step: int = 5
    image_encoding: str = "bgr8"
    velocity: str = "diff"
    clock_hz: float = 0.0
    cam_slots: tuple = CAM_SLOTS            # which cameras are written (the order gives camera<i> on the Autoware topics)
    cam_topics: str = "nuscenes"            # nuscenes | autoware
    image_format: str = "raw"               # raw | compressed | both
    cam_storage: str = "lidar"              # lidar | camera: storage time of the images = that stamp + cam_delay
    cam_info_lead: float = 0.001            # seconds: camera_info is stored this long before its image
    bevdet_lead: float = 10.0               # --track bevdet: seconds of static TF + camera_info only before the first image
    bevformer_lead: float = 10.0            # --track bevformer: seconds of camera_info repeats before the first image
    bevformer_preroll: float = 3.0          # --track bevformer: /tf_static is stored this long before the first camera_info
    can_bus_layout: str = "natural"         # --track bevformer: natural | training (twist.linear and accel.linear swapped)


def write_bag(seq, out_dir, o, log=print):
    """Write SEQ to OUT_DIR (must not exist) with the rosbags Writer, metadata version 8. Returns the manifest dict."""
    from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability, QosTime
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    ks_msg, ks_type = KS_MSG, KS_TYPE
    ts.register(get_types_from_msg(ks_msg, ks_type))        # not in the Humble typestore: registered from the autoware_msgs definition

    Time, Header = T["builtin_interfaces/msg/Time"], T["std_msgs/msg/Header"]
    V3, Pt, Q4 = T["geometry_msgs/msg/Vector3"], T["geometry_msgs/msg/Point"], T["geometry_msgs/msg/Quaternion"]
    TF, TFS, Tr = T["tf2_msgs/msg/TFMessage"], T["geometry_msgs/msg/TransformStamped"], T["geometry_msgs/msg/Transform"]
    PF, PC2 = T["sensor_msgs/msg/PointField"], T["sensor_msgs/msg/PointCloud2"]
    Pose, PoseC = T["geometry_msgs/msg/Pose"], T["geometry_msgs/msg/PoseWithCovariance"]
    Twist, TwistC = T["geometry_msgs/msg/Twist"], T["geometry_msgs/msg/TwistWithCovariance"]
    Accel, AccelC, AccelCS = T["geometry_msgs/msg/Accel"], T["geometry_msgs/msg/AccelWithCovariance"], T["geometry_msgs/msg/AccelWithCovarianceStamped"]
    Odom, Clk, KS = T["nav_msgs/msg/Odometry"], T["rosgraph_msgs/msg/Clock"], T[ks_type]
    Img, CI, ROI = T["sensor_msgs/msg/Image"], T["sensor_msgs/msg/CameraInfo"], T["sensor_msgs/msg/RegionOfInterest"]
    CImg = T["sensor_msgs/msg/CompressedImage"]

    inf = QosTime(9223372036, 854775807)

    def qos(rel, dur, depth):
        return [Qos(QosHistory.KEEP_LAST, depth, rel, dur, inf, inf, QosLiveliness.AUTOMATIC, inf, False)]

    q_sensor = qos(QosReliability.BEST_EFFORT, QosDurability.VOLATILE, 5)       # the live concatenated cloud: best_effort / volatile / keep_last 5
    q_tf = qos(QosReliability.RELIABLE, QosDurability.VOLATILE, 100)
    q_static = qos(QosReliability.RELIABLE, QosDurability.TRANSIENT_LOCAL, 1)
    q_rel = qos(QosReliability.RELIABLE, QosDurability.VOLATILE, 10)
    q_clock = qos(QosReliability.BEST_EFFORT, QosDurability.VOLATILE, 1)

    def tm(t):
        s, n = stamp_parts(t)
        return Time(sec=s, nanosec=n)

    def hdr(t, frame):
        return Header(stamp=tm(t), frame_id=frame)

    def tfs(t, parent, child, xyz, qwxyz):
        return TFS(header=hdr(t, parent), child_frame_id=child,
                   transform=Tr(translation=V3(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])),
                                rotation=Q4(x=float(qwxyz[1]), y=float(qwxyz[2]), z=float(qwxyz[3]), w=float(qwxyz[0]))))

    def ser(msg, typ):
        return ts.serialize_cdr(msg, typ)

    lidar_t, N = seq.lidar_t, len(seq.lidar_t)
    do_lidar, do_cam = o.track in ("lidar", "both"), o.track in ("camera", "both", "yolox", "bevdet", "bevformer")
    bevdet = o.track == "bevdet"
    bevformer = o.track == "bevformer"
    resized = bevdet or bevformer                                       # 1600x900 images with K scaled (the size both nodes' cloneAndResize() resizes to)
    do_tf = o.track != "yolox"                                          # static transforms (the YOLOX camera bag carries images and camera_info only)
    do_dyn = do_tf and not bevdet                                       # dynamic world -> base_link and can_bus (the BEVDet node reads neither, the BEVFormer node both)
    img_w, img_h = (BEVDET_W, BEVDET_H) if resized else (IMG_W, IMG_H)  # size of the images (and of the intrinsics K) in the bag
    k_scale = img_w / IMG_W                                             # 1.0 except for the BEVDet and BEVFormer tracks: K is scaled with the image
    slot_dir = {slot: cdir for cdir, slot in CAMERAS}
    cams_sel = [(slot_dir[slot], slot) for slot in o.cam_slots]         # (PandaSet dir, slot) in the order that gives camera<i>
    want_raw, want_jpeg = o.image_format in ("raw", "both"), o.image_format in ("compressed", "both")
    tt_img = {slot: camera_topics(o.cam_topics, i, slot) for i, (_cdir, slot) in enumerate(cams_sel)}
    q_wb, R_wb, t_wb = base_poses(seq.lidar_pos, seq.lidar_q, o.base_z)
    top_xyz = (0.0, 0.0, 0.0 - o.base_z) if o.lidar_top_xyz is None else tuple(o.lidar_top_xyz)
    gps_body = None
    if o.velocity == "gps":
        if seq.gps_vel is None:
            die("--velocity-source gps but meta/gps.json is not available")
        gps_body = np.stack([seq.gps_vel[:, 1], -seq.gps_vel[:, 0], np.zeros(N)], axis=1)   # forward = yvel, left = -xvel, up = 0
    v_b, w_b, a_b = kinematics(lidar_t, q_wb, R_wb, t_wb, gps_body)

    # static transforms ---------------------------------------------------------------------------------------------------------
    t0 = float(lidar_t[0])
    statics = [tfs(t0 - 0.001, "map", "world", (0, 0, 0), (1, 0, 0, 0)), tfs(t0 - 0.001, "base_link", "LIDAR_TOP", top_xyz, Q_ZM90)]
    if bevdet:
        statics = []                                                    # BEVDet: base_link -> CAM_* only (stamped with the bag's first storage time below)
    cam_extr, cam_report, kf = {}, {}, []
    if do_cam:
        kf = [f for f in range(o.cam_first, N, o.cam_step)]
        if not kf:
            die("no camera key frame inside the converted frames")
        for cdir, slot in (cams_sel if do_tf else []):
            c = seq.cams[cdir]
            fr, Rs, ts_ = camera_extrinsics(lidar_t, q_wb, t_wb, c["t"], c["pos"], c["q"], interpolate=True)
            Rm, tm_ = median_extrinsic(Rs, ts_)
            fr_n, Rs_n, ts_n = camera_extrinsics(lidar_t, q_wb, t_wb, c["t"], c["pos"], c["q"], interpolate=False)
            Rm_n, tm_n = median_extrinsic(Rs_n, ts_n)
            sp, sp_n = extrinsic_spread(Rs, ts_, Rm, tm_), extrinsic_spread(Rs_n, ts_n, Rm_n, tm_n)
            cam_extr[slot] = (Rm, tm_)
            statics.append(tfs(t0 - 0.001, "base_link", slot, tm_, mat_to_quat(Rm)))      # (the BEVDet track re-stamps these, see t_static_ns)
            ax = Rm[:, 2]                                                      # optical axis (z of the camera frame) in base_link
            cam_report[slot] = {"pandaset_dir": cdir, "translation_base_link_m": [round(float(v), 4) for v in tm_],
                                "optical_axis_yaw_deg": round(math.degrees(math.atan2(ax[1], ax[0])), 2),
                                "samples": int(len(fr)),
                                "translation_naive_pairing_median_m": [round(float(v), 4) for v in tm_n],
                                "spread_interpolated": {"max_translation_m": round(sp[0], 4), "rms_translation_m": round(sp[2], 4), "max_rotation_deg": round(sp[1], 4)},
                                "spread_naive_pairing": {"max_translation_m": round(sp_n[0], 4), "rms_translation_m": round(sp_n[2], 4), "max_rotation_deg": round(sp_n[1], 4)}}

    counts = {}
    stats = {"points_per_frame": [], "cloud_stats": {"non_finite_dropped": 0, "intensity_non_integer": 0, "intensity_out_of_0_255": 0}}
    out_dir = Path(out_dir)
    with Writer(out_dir, version=8) as w:
        def conn(topic, typ, qos_=()):
            counts[topic] = 0
            return w.add_connection(topic, typ, typestore=ts, offered_qos_profiles=qos_)

        c_tf = conn(T_TF, "tf2_msgs/msg/TFMessage", q_tf) if do_dyn else None
        c_ts = conn(T_TF_STATIC, "tf2_msgs/msg/TFMessage", q_static) if do_tf else None
        c_clock = conn(T_CLOCK, "rosgraph_msgs/msg/Clock", q_clock) if o.clock_hz > 0 else None
        c_pc = conn(T_CLOUD, "sensor_msgs/msg/PointCloud2", q_sensor) if do_lidar else None
        c_od = conn(T_ODOM, "nav_msgs/msg/Odometry", q_rel) if do_lidar else None
        c_ac = conn(T_ACCEL, "geometry_msgs/msg/AccelWithCovarianceStamped", q_rel) if do_lidar else None
        c_can = conn(T_CAN_BUS, ks_type, q_rel) if do_cam and do_dyn else None
        c_img, c_jpg, c_info = {}, {}, {}
        if do_cam:
            for _cdir, slot in cams_sel:
                t_raw, t_jpg, t_info = tt_img[slot]
                if want_raw:
                    c_img[slot] = conn(t_raw, "sensor_msgs/msg/Image", q_rel)
                if want_jpeg:
                    c_jpg[slot] = conn(t_jpg, "sensor_msgs/msg/CompressedImage", q_rel)
                c_info[slot] = conn(t_info, "sensor_msgs/msg/CameraInfo", q_rel)

        def put(c, ns, msg, typ):
            w.write(c, ns, ser(msg, typ))
            counts[c.topic] += 1

        zeros36 = np.zeros(36)
        cloud_delay_ns, cam_delay_ns = int(round(o.cloud_delay * 1e9)), int(round(o.cam_delay * 1e9))
        info_lead_ns = int(round(o.cam_info_lead * 1e9))
        t_static_ns = stamp_ns(t0 - 0.001)

        def storage_ns(c, f):
            """Storage time of the images of camera c at frame f."""
            return (stamp_ns(float(c["t"][f])) if o.cam_storage == "camera" else stamp_ns(float(lidar_t[f]))) + cam_delay_ns

        def make_info(slot, tc, c):
            """CameraInfo of the image of this camera at stamp tc: the dataset intrinsics, scaled with the image (k_scale 1.0 = untouched except for --track bevdet and bevformer)."""
            fx, fy, cx, cy = (c[k] * k_scale for k in ("fx", "fy", "cx", "cy"))
            K = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
            P = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
            return CI(header=hdr(tc, slot), height=img_h, width=img_w, distortion_model="plumb_bob", d=np.zeros(5), k=np.array(K, float),
                      r=np.eye(3).reshape(-1), p=np.array(P, float), binning_x=0, binning_y=0, roi=ROI(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))

        if resized:
            # the node needs the static TF and all six camera_info BEFORE it subscribes to the images, and builds its model in between: a lead-in of static TF + camera_info.
            # BEVFormer: the node's cameraInfoCallback looks the static TF up without a try/catch, so /tf_static is stored a pre-roll (default 3 s) before the first camera_info.
            lead_s = o.bevdet_lead if bevdet else o.bevformer_lead
            first_img_ns = min(storage_ns(seq.cams[cdir], kf[0]) for cdir, _slot in cams_sel)
            lead_ns = int(round(lead_s * 1e9))
            t_static_ns = first_img_ns - max(lead_ns, info_lead_ns) - (1_000_000 if bevdet else int(round(o.bevformer_preroll * 1e9)))
            if lead_ns > 0:
                for k in range(int(round(lead_s / BEVDET_INFO_PERIOD))):
                    for cdir, slot in cams_sel:
                        c = seq.cams[cdir]
                        put(c_info[slot], first_img_ns - lead_ns + int(round(k * BEVDET_INFO_PERIOD * 1e9)), make_info(slot, float(c["t"][kf[0]]), c), "sensor_msgs/msg/CameraInfo")
        if do_tf:
            put(c_ts, t_static_ns, TF(transforms=statics), "tf2_msgs/msg/TFMessage")
        fields = [PF(name=n_, offset=off, datatype=dt, count=1) for n_, off, dt in PC_FIELDS]
        for f in range(N):
            t = float(lidar_t[f])
            ns = stamp_ns(t)
            if do_dyn:
                put(c_tf, ns, TF(transforms=[tfs(t, "world", "base_link", t_wb[f], q_wb[f])]), "tf2_msgs/msg/TFMessage")
            if do_lidar:
                f64, d = seq.load_cloud(f)
                xyz_w, inten, st = select_points(f64, d, o.sensors)
                xyz_b = cloud_to_base(xyz_w, R_wb[f], t_wb[f]).astype(np.float32)
                arr = pack_xyzirc(xyz_b, inten)
                n = len(arr)
                stats["points_per_frame"].append(n)
                for k in ("non_finite_dropped", "intensity_non_integer", "intensity_out_of_0_255"):
                    stats["cloud_stats"][k] += st[k]
                pc = PC2(header=hdr(t, "base_link"), height=1, width=n, fields=fields, is_bigendian=False, point_step=16, row_step=16 * n,
                         data=np.frombuffer(arr.tobytes(), np.uint8), is_dense=True)
                put(c_pc, ns + cloud_delay_ns, pc, "sensor_msgs/msg/PointCloud2")
                pose = Pose(position=Pt(x=float(t_wb[f][0]), y=float(t_wb[f][1]), z=float(t_wb[f][2])),
                            orientation=Q4(x=float(q_wb[f][1]), y=float(q_wb[f][2]), z=float(q_wb[f][3]), w=float(q_wb[f][0])))
                tw = Twist(linear=V3(x=float(v_b[f][0]), y=float(v_b[f][1]), z=float(v_b[f][2])), angular=V3(x=float(w_b[f][0]), y=float(w_b[f][1]), z=float(w_b[f][2])))
                put(c_od, ns, Odom(header=hdr(t, "map"), child_frame_id="base_link", pose=PoseC(pose=pose, covariance=zeros36),
                                   twist=TwistC(twist=tw, covariance=zeros36)), "nav_msgs/msg/Odometry")
                ac = Accel(linear=V3(x=float(a_b[f][0]), y=float(a_b[f][1]), z=float(a_b[f][2])), angular=V3(x=0.0, y=0.0, z=0.0))
                put(c_ac, ns, AccelCS(header=hdr(t, "base_link"), accel=AccelC(accel=ac, covariance=zeros36)), "geometry_msgs/msg/AccelWithCovarianceStamped")
            if do_cam and f in kf:
                if do_dyn:
                    pose = Pose(position=Pt(x=float(t_wb[f][0]), y=float(t_wb[f][1]), z=float(t_wb[f][2])),
                                orientation=Q4(x=float(q_wb[f][1]), y=float(q_wb[f][2]), z=float(q_wb[f][3]), w=float(q_wb[f][0])))
                    v_lin, a_lin = (v_b[f], a_b[f]) if o.can_bus_layout == "natural" else (a_b[f], v_b[f])      # "training": the node's can_bus[7:10] gets the acceleration
                    tw = Twist(linear=V3(x=float(v_lin[0]), y=float(v_lin[1]), z=float(v_lin[2])), angular=V3(x=float(w_b[f][0]), y=float(w_b[f][1]), z=float(w_b[f][2])))
                    ac = Accel(linear=V3(x=float(a_lin[0]), y=float(a_lin[1]), z=float(a_lin[2])), angular=V3(x=0.0, y=0.0, z=0.0))
                    put(c_can, ns + cam_delay_ns,
                        KS(header=hdr(t, "world"), child_frame_id="base_link", pose_with_covariance=PoseC(pose=pose, covariance=zeros36),
                           twist_with_covariance=TwistC(twist=tw, covariance=zeros36), accel_with_covariance=AccelC(accel=ac, covariance=zeros36)), ks_type)
                for cdir, slot in cams_sel:
                    c = seq.cams[cdir]
                    tc = float(c["t"][f])
                    ns_img = (stamp_ns(tc) if o.cam_storage == "camera" else ns) + cam_delay_ns

                    def put_info(_slot=slot, _tc=tc, _c=c, _t=ns_img - info_lead_ns):
                        put(c_info[_slot], _t, make_info(_slot, _tc, _c), "sensor_msgs/msg/CameraInfo")
                    # camera_info FIRST: stored info_lead before its image (and written before it), so a replay hands it to the subscriber first.
                    # With --camera-info-lead-ms 0 the order is the one before Phase 3b (image, then camera_info, same storage time): the messages are the ones the old tool wrote (topic, storage time, bytes, order).
                    if info_lead_ns > 0:
                        put_info()
                    if want_raw:
                        rgb = c["image"](f)
                        if resized:
                            rgb = resize_linear_u8(rgb, img_w, img_h)
                        img = rgb[:, :, ::-1] if o.image_encoding == "bgr8" else rgb
                        data = np.ascontiguousarray(img).reshape(-1)
                        put(c_img[slot], ns_img,
                            Img(header=hdr(tc, slot), height=img_h, width=img_w, encoding=o.image_encoding, is_bigendian=0, step=img_w * 3, data=data),
                            "sensor_msgs/msg/Image")
                    if want_jpeg:
                        put(c_jpg[slot], ns_img,
                            CImg(header=hdr(tc, slot), format=JPEG_FORMAT, data=np.frombuffer(c["jpeg"](f), np.uint8)),
                            "sensor_msgs/msg/CompressedImage")
                    if info_lead_ns == 0:
                        put_info()
        if c_clock is not None:
            step = 1.0 / o.clock_hz
            tc = t0 - 0.001
            end = float(lidar_t[-1]) + max(o.cloud_delay, o.cam_delay)
            while tc <= end + 1e-9:
                put(c_clock, stamp_ns(tc), Clk(clock=tm(tc)), "rosgraph_msgs/msg/Clock")
                tc += step
    n_pts = stats["points_per_frame"]
    manifest = {
        "tool": f"pandaset_to_bag.py {TOOL_VERSION}", "sequence": seq.name, "frames": N, "first_stamp": float(lidar_t[0]), "last_stamp": float(lidar_t[-1]),
        "options": {"track": o.track, "lidar_sensors": list(o.sensors), "base_z_offset_m": o.base_z, "lidar_top_xyz_in_base_link": list(top_xyz),
                    "cloud_delay_s": o.cloud_delay, "cam_delay_s": o.cam_delay, "camera_first_frame": o.cam_first, "camera_step": o.cam_step,
                    "image_encoding": o.image_encoding, "velocity_source": o.velocity, "write_clock_hz": o.clock_hz,
                    "camera_slots": list(o.cam_slots), "camera_topics": o.cam_topics, "image_format": o.image_format, "camera_storage": o.cam_storage,
                    "camera_info_lead_s": o.cam_info_lead},
        "camera_topic_map": {slot: list(v) for slot, v in tt_img.items()} if do_cam else {},
        "rosbag2_metadata_version": 8, "message_counts": counts,
        "frame0_q_wb_wxyz": [round(float(v), 6) for v in q_wb[0]], "frame0_t_wb": [round(float(v), 6) for v in t_wb[0]],
        "camera_key_frames": kf, "camera_extrinsics": cam_report,
        "attribution": ATTRIBUTION.strip(), "input_files_sha256_verified": len(seq.inputs)}
    if bevformer:
        manifest["options"].update({"bevformer_lead_s": o.bevformer_lead, "bevformer_static_preroll_s": o.bevformer_preroll, "can_bus_layout": o.can_bus_layout})
        manifest["bevformer"] = {
            "image_size_wh": [img_w, img_h], "source_size_wh": [IMG_W, IMG_H], "intrinsics_scale": k_scale,
            "resize": "cv2.resize INTER_LINEAR (reproduced bit for bit with numpy by resize_linear_u8; the node's cloneAndResize() is then a no-op)",
            "camera_info_period_in_lead_in_s": BEVDET_INFO_PERIOD,
            "camera_info_k_in_bag": {slot: [round(seq.cams[cdir][k] * k_scale, 6) for k in ("fx", "fy", "cx", "cy")] for cdir, slot in cams_sel},
            "static_tf_storage_ns": t_static_ns, "first_image_storage_ns": first_img_ns, "first_tf_stamp_ns": stamp_ns(t0), "last_tf_stamp_ns": stamp_ns(float(lidar_t[-1])),
            "lidar_top_xyz_in_base_link": list(top_xyz), "can_bus_layout": o.can_bus_layout,
            "node_slot_order_images": ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"],
            "node_slot_order_camera_info": ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]}
    if bevdet:
        manifest["options"]["bevdet_lead_s"] = o.bevdet_lead
        manifest["bevdet"] = {
            "image_size_wh": [img_w, img_h], "source_size_wh": [IMG_W, IMG_H], "intrinsics_scale": k_scale,
            "resize": "cv2.resize INTER_LINEAR (reproduced bit for bit with numpy by resize_linear_u8; the node's cloneAndResize() is then a no-op)",
            "camera_info_period_in_lead_in_s": BEVDET_INFO_PERIOD,
            "camera_info_k_in_bag": {slot: [round(seq.cams[cdir][k] * k_scale, 6) for k in ("fx", "fy", "cx", "cy")] for cdir, slot in cams_sel},
            "static_tf_storage_ns": t_static_ns, "first_image_storage_ns": first_img_ns,
            "node_slot_order": ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]}
    if do_lidar:
        manifest["points_per_frame"] = {"min": int(min(n_pts)), "max": int(max(n_pts)), "mean": float(np.mean(n_pts)), "list": n_pts}
        manifest["cloud_stats"] = stats["cloud_stats"]
    (out_dir / "conversion_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out_dir / "ATTRIBUTION.txt").write_text(ATTRIBUTION)
    log(f"wrote {out_dir}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return manifest


# ---------------------------------------------------------------------------------------------------- self-test
def _synthetic_jpeg(value):
    """A small real JPEG (the bytes stand for a dataset file: the compressed track must pass them through unchanged)."""
    import io

    from PIL import Image                                                      # noqa: PLC0415
    buf = io.BytesIO()
    Image.fromarray(np.full((16, 32, 3), value, np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _synthetic_sequence(n=12, with_cams=True, seed=3):
    """A small straight-then-turning drive with random world points and fake 1920x1080 images; exercises every code path of write_bag."""
    rng = np.random.default_rng(seed)
    t = 1557540817.299819 + np.arange(n) * 0.1
    yaw = 0.35 + 0.05 * np.arange(n)                                                   # pose frame yaw (x right, y forward) in world
    pos = np.stack([-0.7 * np.arange(n) + 0.01 * np.arange(n) ** 2, 0.8 * np.arange(n), -0.01 * np.arange(n)], 1)
    q = np.array([[math.cos(y / 2), 0.0, 0.0, math.sin(y / 2)] for y in yaw])
    clouds = []
    for _ in range(n):
        m = 500
        f64 = np.zeros((5, m))
        f64[0], f64[1], f64[2] = rng.uniform(-60, 60, m), rng.uniform(-60, 60, m), rng.uniform(-1, 3, m)
        f64[3] = rng.integers(0, 256, m)
        f64[4] = 0.0
        d = np.concatenate([np.zeros(m // 2, np.int64), np.ones(m - m // 2, np.int64)])
        clouds.append((f64, d))
    cams = {}
    if with_cams:
        # world camera poses made from a KNOWN T_base_cam and the interpolated base pose, so camera_extrinsics must recover it exactly
        q_wb, R_wb, t_wb = base_poses(pos, q, 0.0)
        for ci, (cdir, _slot) in enumerate(CAMERAS):
            ang = math.radians(60 * ci)
            R_bc = RZ90 @ np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1.0]])
            t_bc = np.array([0.1 * ci, 0.3, 1.5])
            ct = t - 0.05
            cpos, cq = [], []
            for f in range(n):
                ip = interp_pose(t, t_wb, q_wb, ct[f]) or (t_wb[0], q_wb[0])
                Rb = quat_to_mat(ip[1] / np.linalg.norm(ip[1]))
                cpos.append(Rb @ t_bc + ip[0])
                cq.append(mat_to_quat(Rb @ R_bc))
            cams[cdir] = {"fx": 1970.0, "fy": 1970.0, "cx": 970.0, "cy": 483.3, "t": ct, "pos": np.array(cpos), "q": np.array(cq),
                          "image": (lambda frame, _c=ci: np.full((IMG_H, IMG_W, 3), 10 * _c + frame, np.uint8)),
                          "jpeg": (lambda frame, _c=ci: _synthetic_jpeg(10 * _c + frame)),
                          "_truth": (R_bc, t_bc)}
    return Sequence("synthetic", t, pos, q, np.stack([np.zeros(n), 11.0 + 0 * t], 1), lambda f: clouds[f], cams, []), clouds


def selftest_force_safety(check):
    """--force / install_bag on scratch directories and a 2-frame fake dataset: every failure leaves the previous bag byte for byte as it was."""
    import contextlib
    import gzip
    import io

    tmp = Path(tempfile.mkdtemp(prefix="pandaset_to_bag_force_"))

    def mk_bag(d, marker):
        d.mkdir(parents=True)
        (d / "conversion_manifest.json").write_text("{}")
        (d / "metadata.yaml").write_text("rosbag2_bagfile_information: {}\n")
        (d / "marker.txt").write_text(marker)

    def snap(d):
        return None if not d.exists() else sorted((p.name, p.read_bytes()) for p in d.iterdir())

    def run(argv):
        """main() with stderr captured: returns the exit code (int) or the exception class name."""
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = main(argv)
        except SystemExit as e:
            return e.code
        except BaseException as e:                                     # noqa: BLE001 (a failing write is an expected outcome here)
            return type(e).__name__
        return rc

    try:
        # install_bag, unit level
        out = tmp / "u" / "bag"
        mk_bag(out, "old")
        mk_bag(tmp / "u" / "stage" / "bag", "new")
        before = snap(out)
        try:
            install_bag(tmp / "u" / "stage" / "missing", out, True)       # the move of the new bag fails after the old one was parked
            raised = False
        except FileNotFoundError:
            raised = True
        check(raised and snap(out) == before and not old_dir_of(out).exists(), "install_bag: a failing move puts the previous bag back unchanged (no OUT.old left)")
        install_bag(tmp / "u" / "stage" / "bag", out, True)
        check((out / "marker.txt").read_text() == "new" and not old_dir_of(out).exists(), "install_bag: success replaces the previous bag and deletes OUT.old")
        mk_bag(tmp / "u" / "stage2" / "bag", "newer")
        shutil.rmtree(out)
        install_bag(tmp / "u" / "stage2" / "bag", out, False)
        check((out / "marker.txt").read_text() == "newer", "install_bag: plain rename when there is nothing to replace")
        # CLI, --force with failures before / during the write
        out = tmp / "o" / "bag"
        mk_bag(out, "precious")
        before = snap(out)
        partial = Path(str(out) + ".partial")

        def intact(what):
            check(snap(out) == before and not partial.exists() and not old_dir_of(out).exists(), f"--force and {what}: the previous bag is intact, no .partial / .old left")

        rc = run(["--seq", "019", "--out", str(out), "--force", "--root", str(tmp / "nonexistent")])
        check(rc == 2, f"--force with a missing dataset exits 2 (got {rc!r})")
        intact("a missing dataset")
        root = tmp / "ds" / "pandaset"
        lid = root / "019" / "lidar"
        lid.mkdir(parents=True)
        (lid / "timestamps.json").write_text(json.dumps([1557540817.3, 1557540817.4]))
        (lid / "poses.json").write_text(json.dumps([{"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "heading": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}] * 2))
        for i in range(2):
            with gzip.open(lid / f"{i:02d}.pkl.gz", "wb") as fh:
                fh.write(b"not a point cloud")                          # valid gzip, but load_cloud must reject it
        good = {f"019/lidar/{p.name}": sha256_file(p) for p in lid.iterdir()}
        sums = tmp / "ds" / "SHA256SUMS"
        sums.write_text("".join(f"{h}  {p}\n" for p, h in good.items()))
        bad = dict(good)
        bad["019/lidar/00.pkl.gz"] = "0" * 64
        sums_bad = tmp / "ds" / "SHA256SUMS.bad"
        sums_bad.write_text("".join(f"{h}  {p}\n" for p, h in bad.items()))
        rc = run(["--seq", "019", "--out", str(out), "--force", "--root", str(root), "--sums", str(sums_bad)])
        check(rc == 3, f"--force with a sha256 mismatch exits 3 (got {rc!r})")
        intact("a sha256 mismatch")
        rc = run(["--seq", "019", "--out", str(out), "--force", "--root", str(root), "--sums", str(sums)])
        check(rc not in (0, None, 2, 3), f"--force with a cloud that cannot be read fails inside write_bag (got {rc!r})")
        intact("a failure inside write_bag")
        rc = run(["--seq", "019", "--out", str(out), "--root", str(root), "--sums", str(sums)])
        check(rc == 2, f"an existing --out without --force exits 2 (got {rc!r})")
        intact("no --force")
        rc = run(["--seq", "019", "--out", str(root / "019" / "bag"), "--root", str(root), "--sums", str(sums)])
        check(rc == 2 and not (root / "019" / "bag").exists(), f"--out inside the dataset tree is refused (got {rc!r})")
        rc = run(["--seq", "019", "--out", str(tmp / "mf" / "bag"), "--root", str(root), "--max-frames", "0"])
        check(rc == 2 and not (tmp / "mf").exists(), f"--max-frames 0 is refused (got {rc!r})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def selftest_yolox_track(check, seq, t_cloud, t_tf):
    """Phase 3b additions: --track yolox on the synthetic sequence, camera_info ordering, the CompressedImage passthrough, the option defaults and refusals."""
    import contextlib
    import io

    import yaml
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    n = len(seq.lidar_t)
    tmp = Path(tempfile.mkdtemp(prefix="pandaset_to_bag_yolox_"))
    try:
        out = tmp / "yolox"
        o = Opts(track="yolox", cam_first=0, cam_step=1, cam_slots=("CAM_FRONT", "CAM_FRONT_LEFT"), cam_topics="autoware", image_format="both", cam_storage="camera")
        man = write_bag(seq, out, o, log=lambda *_: None)
        meta = yaml.safe_load((out / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        got = {t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]}
        want = {}
        for i in (0, 1):
            for leaf in ("image_rect_color", "image_rect_color/compressed", "camera_info"):
                want[f"/sensing/camera/camera{i}/{leaf}"] = n
        check(got == want, f"yolox track: exactly {len(want)} topics (image, compressed image, camera_info of camera0 and camera1), {n} messages each, no /tf, /tf_static, can_bus, cloud or /nuscenes topic")
        check("reliability: 1" in str([t for t in meta["topics_with_message_count"] if t["topic_metadata"]["name"].endswith("image_rect_color")][0]["topic_metadata"]["offered_qos_profiles"]),
              "yolox track: images are offered RELIABLE (compatible with the node's best_effort subscription)")
        rows = {}
        with Reader(out) as rd:
            for c, t_ns, raw in rd.messages():
                rows.setdefault(c.topic, []).append((t_ns, ts.deserialize_cdr(raw, c.msgtype)))
        img0, jpg0, inf0 = (rows[f"/sensing/camera/camera0/{x}"] for x in ("image_rect_color", "image_rect_color/compressed", "camera_info"))
        cam_t = seq.cams["front_camera"]["t"]
        stamp_of = lambda m: m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec            # noqa: E731
        check(all(abs(stamp_of(m) - stamp_ns(cam_t[f])) <= 1 and m.header.frame_id == "CAM_FRONT" for f, (_t, m) in enumerate(img0)),
              "yolox track: header.stamp = the camera's own stamp (not the lidar's), frame_id CAM_FRONT")
        check(all(img0[f][0] == stamp_ns(cam_t[f]) + 50_000_000 for f in range(n)) and all(jpg0[f][0] == img0[f][0] for f in range(n)),
              "yolox track with --camera-storage camera: storage time = camera stamp + 50 ms for the image and the compressed image")
        check(all(inf0[f][0] == img0[f][0] - 1_000_000 for f in range(n)) and all(inf0[f][1].header.stamp == img0[f][1].header.stamp for f in range(n)),
              "camera_info is stored 1 ms BEFORE its image (default --camera-info-lead-ms) and carries the image's stamp")
        first = sorted(((t_ns, topic) for topic, v in rows.items() for t_ns, _m in v if topic.startswith("/sensing/camera/camera0/")))[0][1]
        check(first.endswith("camera_info"), f"the first message a player would deliver for camera0 is its camera_info (got {first})")
        stamps = [stamp_of(m) for _t, m in img0]
        period = np.diff(stamps) / 1e9
        check(np.allclose(period, np.diff(cam_t), atol=2e-9) and len(img0) == n and (0.0999 < period).all() and (period < 0.1001).all(),
              f"10 Hz: all {n} frames, period {period.min() * 1e3:.3f} to {period.max() * 1e3:.3f} ms (the synthetic dataset's own stamps)")
        m0 = img0[3][1]
        check(m0.encoding == "bgr8" and m0.width == IMG_W and m0.height == IMG_H and m0.step == IMG_W * 3 and int(m0.data[0]) == 3,
              "raw image: bgr8 1920x1080, pixel of the synthetic frame 3")
        j = jpg0[5][1]
        check(bytes(j.data) == seq.cams["front_camera"]["jpeg"](5) and j.format == JPEG_FORMAT and bytes(j.data[:2]) == b"\xff\xd8",
              f"CompressedImage: the dataset's JPEG bytes unchanged (SOI marker), format '{JPEG_FORMAT}'")
        j1 = rows["/sensing/camera/camera1/image_rect_color/compressed"][2][1]
        check(bytes(j1.data) == seq.cams["front_left_camera"]["jpeg"](2) and j1.header.frame_id == "CAM_FRONT_LEFT", "camera1 is the second slot of --cameras (CAM_FRONT_LEFT), its own JPEG")
        check(man["options"]["camera_topics"] == "autoware" and man["options"]["image_format"] == "both" and man["message_counts"][f"/sensing/camera/camera0/camera_info"] == n,
              "manifest records the new options and the message counts")
        # the default camera track keeps its topics and gets camera_info first as well
        out2 = tmp / "cam"
        write_bag(seq, out2, Opts(track="camera", cam_first=1, cam_step=5), log=lambda *_: None)
        rows2 = {}
        with Reader(out2) as rd:
            for c, t_ns, raw in rd.messages():
                rows2.setdefault(c.topic, []).append(t_ns)
        check(len(rows2["/nuscenes/CAM_FRONT/image"]) == len(range(1, n, 5)) and all(
            i < m for i, m in zip(rows2["/nuscenes/CAM_FRONT/camera_info"], rows2["/nuscenes/CAM_FRONT/image"])) and t_tf in rows2,
            "default camera track unchanged (nuscenes topics, TF present) and its camera_info is now stored before the image")

        # --camera-info-lead-ms 0: the order of the tool before Phase 3b (write order: the image, then its camera_info, at the SAME storage time); the default is camera_info first, 1 ms earlier
        def write_order(bag):
            import sqlite3
            con = sqlite3.connect(str(next(Path(bag).glob("*.db3"))))
            names = dict(con.execute("select id, name from topics"))
            return [(names[tid], ts) for tid, ts in con.execute("select topic_id, timestamp from messages order by id")]
        out3 = tmp / "cam0"
        write_bag(seq, out3, Opts(track="camera", cam_first=1, cam_step=5, cam_info_lead=0.0), log=lambda *_: None)
        w0, w1 = write_order(out3), write_order(out2)
        i_img0, i_inf0 = w0.index(next(r for r in w0 if r[0] == "/nuscenes/CAM_FRONT/image")), w0.index(next(r for r in w0 if r[0] == "/nuscenes/CAM_FRONT/camera_info"))
        i_img1, i_inf1 = w1.index(next(r for r in w1 if r[0] == "/nuscenes/CAM_FRONT/image")), w1.index(next(r for r in w1 if r[0] == "/nuscenes/CAM_FRONT/camera_info"))
        check(i_img0 < i_inf0 and w0[i_img0][1] == w0[i_inf0][1] and i_inf1 < i_img1 and w1[i_img1][1] - w1[i_inf1][1] == 1_000_000,
              "--camera-info-lead-ms 0 writes the image first and the camera_info at the same storage time (the order before Phase 3b); the default writes camera_info first, 1 ms earlier")

        # option defaults and refusals (main), on the synthetic data nothing is written
        def run(argv):
            err = io.StringIO()
            try:
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    rc = main(argv)
            except SystemExit as e:
                return e.code
            except BaseException as e:                                  # noqa: BLE001
                return type(e).__name__
            return rc

        base = ["--seq", "019", "--root", str(tmp / "nodata"), "--out", str(tmp / "r" / "bag")]
        check(run(base + ["--track", "yolox", "--camera-rate", "3"]) == 2, "--camera-rate 3 is refused (not a divisor of the 10 Hz dataset)")
        check(run(base + ["--track", "yolox", "--camera-rate", "10", "--camera-step", "1"]) == 2, "--camera-rate together with --camera-step is refused")
        check(run(base + ["--track", "yolox", "--cameras", "CAM_FRONT,CAM_X"]) == 2, "--cameras with an unknown slot is refused")
        check(run(base + ["--track", "yolox", "--cameras", "CAM_FRONT,CAM_FRONT"]) == 2, "--cameras with a repeated slot is refused")
        check(run(base + ["--track", "lidar", "--image-format", "both"]) == 2, "--image-format on the lidar track is refused")
        check(run(base + ["--track", "yolox", "--camera-first-frame", "-1"]) == 2, "--camera-first-frame -1 is refused")
        check(not (tmp / "r").exists(), "the refusals wrote nothing")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def selftest_bevdet_track(check, seq):
    """Phase 3c additions: resize_linear_u8 properties and --track bevdet on the synthetic sequence (topics, TF, camera_info lead-in, scaled intrinsics, 1600x900 images), the refusals."""
    import contextlib
    import io

    import yaml
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    # resize_linear_u8 = cv2.resize INTER_LINEAR (bit-exact against OpenCV 4.5.4 in the Autoware image, docs/phase3/bevdet-bag.md); here only its algebra
    rng = np.random.default_rng(5)
    a = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
    check(np.array_equal(resize_linear_u8(a, 16, 12), a), "resize_linear_u8 to the same size is the identity")
    check(np.array_equal(resize_linear_u8(np.full((9, 12, 3), 77, np.uint8), 8, 6), np.full((6, 8, 3), 77, np.uint8)), "resize_linear_u8 keeps a constant image constant")
    half = resize_linear_u8(a, 8, 6)
    avg = ((a[0::2, 0::2].astype(int) + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2] + 2) // 4)
    check(np.abs(half.astype(int) - avg).max() <= 1, "resize_linear_u8 to half size = the average of every 2x2 block (cv2 INTER_LINEAR is not antialiased: exact at 2x, up to the 11-bit rounding)")
    ramp = np.tile(np.arange(60, dtype=np.uint8) * 4, (6, 1))[:, :, None].repeat(3, axis=2)
    rr = resize_linear_u8(ramp, 50, 5)
    check(rr.shape == (5, 50, 3) and bool(np.all(np.diff(rr[0, :, 0].astype(int)) >= 0)) and rr.dtype == np.uint8, "resize_linear_u8 of a horizontal ramp stays monotone, shape (h, w, 3), uint8")
    ts = get_typestore(Stores.ROS2_HUMBLE)
    n = len(seq.lidar_t)
    tmp = Path(tempfile.mkdtemp(prefix="pandaset_to_bag_bevdet_"))
    try:
        out = tmp / "bevdet"
        o = Opts(track="bevdet", cam_first=0, cam_step=5, cam_topics="nuscenes", cam_storage="camera", bevdet_lead=2.0)
        man = write_bag(seq, out, o, log=lambda *_: None)
        kf = list(range(0, n, 5))
        meta = yaml.safe_load((out / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        got = {t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]}
        want = {T_TF_STATIC: 1}
        for slot in CAM_SLOTS:
            want[f"/nuscenes/{slot}/image"] = len(kf)
            want[f"/nuscenes/{slot}/camera_info"] = len(kf) + 4
        check(got == want, f"bevdet track: exactly 13 topics ({len(kf)} images, {len(kf)} + 4 lead-in camera_info per camera, one /tf_static), no /tf, no can_bus, no /clock, no LIDAR_TOP")
        check(man["camera_key_frames"] == kf and man["bevdet"]["image_size_wh"] == [BEVDET_W, BEVDET_H] and "bevdet" not in man["options"], "bevdet track: key frames 0, 5, ... and the manifest's bevdet block")
        rows, order = {}, []
        with Reader(out) as rd:
            for c, t_ns, raw in rd.messages():
                m = ts.deserialize_cdr(raw, c.msgtype)
                rows.setdefault(c.topic, []).append((t_ns, m))
                order.append((t_ns, c.topic))
        check(min(order)[1] == T_TF_STATIC, "bevdet track: the first message of the bag is /tf_static")
        tfs_ = rows[T_TF_STATIC][0][1].transforms
        check(sorted(t.child_frame_id for t in tfs_) == sorted(CAM_SLOTS) and all(t.header.frame_id == "base_link" for t in tfs_), "bevdet track: /tf_static holds base_link -> CAM_* for the six slots and nothing else")
        r_bc = {slot: seq.cams[cdir]["_truth"] for cdir, slot in CAMERAS}
        ok_tf = True
        for t in tfs_:
            Rg = quat_to_mat(np.array([t.transform.rotation.w, t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z]))
            tg = np.array([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z])
            ok_tf = ok_tf and np.allclose(Rg, r_bc[t.child_frame_id][0], atol=1e-6) and np.allclose(tg, r_bc[t.child_frame_id][1], atol=1e-6)
        check(ok_tf, "bevdet track: the static camera extrinsics are the known synthetic T_base_cam (the same recipe as the camera track)")
        info, img = rows["/nuscenes/CAM_FRONT/camera_info"], rows["/nuscenes/CAM_FRONT/image"]
        k = info[0][1]
        check(k.width == BEVDET_W and k.height == BEVDET_H and np.isclose(k.k[0], 1970.0 * BEVDET_W / IMG_W) and np.isclose(k.k[2], 970.0 * BEVDET_W / IMG_W)
              and np.isclose(k.k[5], 483.3 * BEVDET_W / IMG_W) and np.isclose(k.p[0], k.k[0]) and k.k[8] == 1.0, "bevdet track: camera_info 1600x900 with K, P scaled by 1600/1920")
        check(len(img) == len(kf) and img[1][1].width == BEVDET_W and img[1][1].height == BEVDET_H and img[1][1].step == BEVDET_W * 3 and img[1][1].encoding == "bgr8"
              and bytes(img[1][1].data[:3]) == bytes([5, 5, 5]) and len(img[1][1].data) == BEVDET_W * BEVDET_H * 3, "bevdet track: raw image bgr8 1600x900 step 4800 (the resized constant frame 5 of the synthetic camera 0)")
        pre = info[:4]
        check(np.allclose(np.diff([t for t, _m in pre]) / 1e9, 0.5) and abs((img[0][0] - pre[0][0]) / 1e9 - 2.0) < 1e-9 and info[4][0] == img[0][0] - 1_000_000
              and all(m.header.stamp == img[0][1].header.stamp for _t, m in pre), "bevdet track: lead-in camera_info every 0.5 s starting 2 s before the first image, then one 1 ms before each image")
        check(rows[T_TF_STATIC][0][0] < pre[0][0] and all(img[i][0] == stamp_ns(seq.cams["front_camera"]["t"][f]) + 50_000_000 for i, f in enumerate(kf)),
              "bevdet track: /tf_static stored before every camera_info; image storage time = camera stamp + 50 ms")
        # lead-in 0: no repeats, static TF before the first camera_info
        out2 = tmp / "bevdet0"
        write_bag(seq, out2, Opts(track="bevdet", cam_first=0, cam_step=5, cam_topics="nuscenes", cam_storage="camera", bevdet_lead=0.0), log=lambda *_: None)
        rows2 = {}
        with Reader(out2) as rd:
            for c, t_ns, _raw in rd.messages():
                rows2.setdefault(c.topic, []).append(t_ns)
        check(len(rows2["/nuscenes/CAM_BACK/camera_info"]) == len(kf) and rows2[T_TF_STATIC][0] < min(rows2["/nuscenes/CAM_BACK/camera_info"]), "bevdet track with --bevdet-lead-s 0: one camera_info per image, /tf_static first")

        def run(argv):
            err = io.StringIO()
            try:
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    rc = main(argv)
            except SystemExit as e:
                return e.code
            except BaseException as e:                                  # noqa: BLE001
                return type(e).__name__
            return rc

        base = ["--seq", "019", "--root", str(tmp / "nodata"), "--out", str(tmp / "r" / "bag"), "--track", "bevdet"]
        check(run(base + ["--cameras", "CAM_FRONT"]) == 2, "--track bevdet --cameras is refused (the node needs all six)")
        check(run(base + ["--image-format", "both"]) == 2 and run(base + ["--image-format", "compressed"]) == 2, "--track bevdet with CompressedImage is refused (raw 1600x900 only)")
        check(run(base + ["--camera-topics", "autoware"]) == 2, "--track bevdet --camera-topics autoware is refused (the node's own /nuscenes topics)")
        check(run(base + ["--image-encoding", "rgb8"]) == 2 and run(base + ["--bevdet-lead-s", "-1"]) == 2, "--track bevdet with rgb8 or a negative lead-in is refused")
        check(run(["--seq", "019", "--root", str(tmp / "nodata"), "--out", str(tmp / "r" / "bag"), "--track", "camera", "--bevdet-lead-s", "3"]) == 2, "--bevdet-lead-s on another track is refused")
        check(not (tmp / "r").exists(), "the refusals wrote nothing")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def selftest_bevformer_track(check, seq):
    """Phase 3d additions: --track bevformer on the synthetic sequence (topic set, static TF with LIDAR_TOP, pre-roll, lead-in, can_bus layouts, 1600x900 images, refusals)."""
    import contextlib
    import io

    import yaml
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    from rosbags.typesys import get_types_from_msg

    ts = get_typestore(Stores.ROS2_HUMBLE)
    ts.register(get_types_from_msg(KS_MSG, KS_TYPE))
    n = len(seq.lidar_t)
    tmp = Path(tempfile.mkdtemp(prefix="pandaset_to_bag_bevformer_"))
    try:
        def read(out):
            rows, order = {}, []
            with Reader(out) as rd:
                for c, t_ns, raw in rd.messages():
                    rows.setdefault(c.topic, []).append((t_ns, ts.deserialize_cdr(raw, c.msgtype)))
                    order.append((t_ns, c.topic))
            return rows, order

        out = tmp / "bevformer"
        top = (0.0, 0.0, 1.55)
        o = Opts(track="bevformer", cam_first=2, cam_step=5, cam_topics="nuscenes", cam_storage="camera", bevformer_lead=2.0, bevformer_preroll=1.5, lidar_top_xyz=top)
        man = write_bag(seq, out, o, log=lambda *_: None)
        kf = list(range(2, n, 5))
        meta = yaml.safe_load((out / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        got = {t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]}
        want = {T_TF_STATIC: 1, T_TF: n, T_CAN_BUS: len(kf)}
        for slot in CAM_SLOTS:
            want[f"/nuscenes/{slot}/image"] = len(kf)
            want[f"/nuscenes/{slot}/camera_info"] = len(kf) + 4
        check(got == want, f"bevformer track: exactly 15 topics (/tf at every lidar stamp, /tf_static, can_bus and {len(kf)} images + {len(kf)} + 4 lead-in camera_info per camera), no /clock, no cloud, no odometry")
        check(man["camera_key_frames"] == kf and man["bevformer"]["image_size_wh"] == [BEVDET_W, BEVDET_H] and "bevdet" not in man and man["options"]["can_bus_layout"] == "natural",
              "bevformer track: key frames 2, 7, ... and the manifest's bevformer block")
        rows, order = read(out)
        check(min(order)[1] == T_TF_STATIC, "bevformer track: the first message of the bag is /tf_static")
        info0 = min(t for slot in CAM_SLOTS for t, _m in rows[f"/nuscenes/{slot}/camera_info"])
        check(abs((info0 - rows[T_TF_STATIC][0][0]) / 1e9 - 1.5) < 1e-6, "bevformer track: the first camera_info is stored 1.5 s (--bevformer-static-preroll-s) after /tf_static")
        tfs_ = rows[T_TF_STATIC][0][1].transforms
        pairs = sorted((t.header.frame_id, t.child_frame_id) for t in tfs_)
        check(pairs == sorted([("map", "world"), ("base_link", "LIDAR_TOP")] + [("base_link", s_) for s_ in CAM_SLOTS]), "bevformer track: /tf_static = map -> world, base_link -> LIDAR_TOP and base_link -> the six CAM_*")
        lt = [t for t in tfs_ if t.child_frame_id == "LIDAR_TOP"][0].transform
        check(np.allclose([lt.translation.x, lt.translation.y, lt.translation.z], top) and np.allclose(quat_to_mat(np.array([lt.rotation.w, lt.rotation.x, lt.rotation.y, lt.rotation.z])), RZ90.T, atol=1e-9),
              "bevformer track: LIDAR_TOP at (0, 0, 1.55) in base_link with Rz(-90 deg) (x right / y forward / z up like nuScenes)")
        r_bc = {slot: seq.cams[cdir]["_truth"] for cdir, slot in CAMERAS}
        ok_tf = True
        for t in tfs_:
            if t.child_frame_id in r_bc:
                Rg = quat_to_mat(np.array([t.transform.rotation.w, t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z]))
                tg = np.array([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z])
                ok_tf = ok_tf and np.allclose(Rg, r_bc[t.child_frame_id][0], atol=1e-6) and np.allclose(tg, r_bc[t.child_frame_id][1], atol=1e-6)
        check(ok_tf, "bevformer track: the static camera extrinsics are the known synthetic T_base_cam")
        tf_rows = rows[T_TF]
        stamp_of = lambda m: m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec            # noqa: E731
        check(all(stamp_of(m.transforms[0]) == stamp_ns(float(seq.lidar_t[i])) and t_ == stamp_ns(float(seq.lidar_t[i])) and m.transforms[0].header.frame_id == "world"
                  and m.transforms[0].child_frame_id == "base_link" for i, (t_, m) in enumerate(tf_rows)), "bevformer track: /tf world -> base_link at every lidar stamp, stored at the stamp")
        img, info = rows["/nuscenes/CAM_FRONT/image"], rows["/nuscenes/CAM_FRONT/camera_info"]
        k = info[0][1]
        check(k.width == BEVDET_W and k.height == BEVDET_H and np.isclose(k.k[0], 1970.0 * BEVDET_W / IMG_W) and np.isclose(k.k[2], 970.0 * BEVDET_W / IMG_W) and np.isclose(k.k[5], 483.3 * BEVDET_W / IMG_W),
              "bevformer track: camera_info 1600x900 with K scaled by 1600/1920")
        check(len(img) == len(kf) and img[1][1].width == BEVDET_W and img[1][1].height == BEVDET_H and img[1][1].encoding == "bgr8" and len(img[1][1].data) == BEVDET_W * BEVDET_H * 3
              and bytes(img[1][1].data[:3]) == bytes([7, 7, 7]), "bevformer track: raw image bgr8 1600x900 (the resized constant frame 7 of the synthetic camera 0)")
        ct = seq.cams["front_camera"]["t"]
        check(all(img[i][0] == stamp_ns(ct[f]) + 50_000_000 and stamp_of(img[i][1]) == stamp_ns(ct[f]) for i, f in enumerate(kf)), "bevformer track: image header.stamp = the camera's own stamp, storage time = stamp + 50 ms")
        pre = info[:4]
        check(np.allclose(np.diff([t for t, _m in pre]) / 1e9, 0.5) and abs((img[0][0] - pre[0][0]) / 1e9 - 2.0) < 1e-9 and info[4][0] == img[0][0] - 1_000_000,
              "bevformer track: lead-in camera_info every 0.5 s starting 2 s before the first image, then one 1 ms before each image")
        can = rows[T_CAN_BUS]
        q_wb, R_wb, t_wb = base_poses(seq.lidar_pos, seq.lidar_q, 0.0)
        v_b, w_b, a_b = kinematics(seq.lidar_t, q_wb, R_wb, t_wb)
        c0 = can[0][1]
        check(len(can) == len(kf) and can[0][0] == stamp_ns(float(seq.lidar_t[2])) + 50_000_000 and stamp_of(c0) == stamp_ns(float(seq.lidar_t[2])) and c0.header.frame_id == "world",
              "bevformer track: can_bus KinematicState stamped with the lidar stamp of the key frame (frame world), stored 50 ms later")
        tl, al = c0.twist_with_covariance.twist.linear, c0.accel_with_covariance.accel.linear
        pz = c0.pose_with_covariance.pose
        check(np.allclose([tl.x, tl.y, tl.z], v_b[2]) and np.allclose([al.x, al.y, al.z], a_b[2]) and np.allclose([pz.position.x, pz.position.y, pz.position.z], t_wb[2])
              and np.allclose([pz.orientation.w, pz.orientation.x, pz.orientation.y, pz.orientation.z], q_wb[2], atol=1e-9),
              "bevformer track, layout natural: twist.linear = velocity (the node's can_bus[7:10]), accel.linear = acceleration ([13:16]), pose = the /tf pose")
        out_t = tmp / "bevformer_training"
        write_bag(seq, out_t, Opts(track="bevformer", cam_first=2, cam_step=5, cam_topics="nuscenes", cam_storage="camera", bevformer_lead=0.0, bevformer_preroll=1.0, can_bus_layout="training"), log=lambda *_: None)
        rows_t, _o = read(out_t)
        ct0 = rows_t[T_CAN_BUS][0][1]
        check(np.allclose([ct0.twist_with_covariance.twist.linear.x, ct0.twist_with_covariance.twist.linear.y], a_b[2][:2]) and np.allclose([ct0.accel_with_covariance.accel.linear.x, ct0.accel_with_covariance.accel.linear.y], v_b[2][:2])
              and np.allclose([ct0.twist_with_covariance.twist.angular.z], [w_b[2][2]]), "bevformer track, layout training: twist.linear and accel.linear swapped, angular velocity unchanged")
        check(len(rows_t["/nuscenes/CAM_BACK/camera_info"]) == len(kf) and rows_t[T_TF_STATIC][0][0] < min(rows_t["/nuscenes/CAM_BACK/camera_info"])[0], "bevformer track with --bevformer-lead-s 0: one camera_info per image, /tf_static first")

        def run(argv):
            err = io.StringIO()
            try:
                with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                    rc = main(argv)
            except SystemExit as e:
                return e.code
            except BaseException as e:                                  # noqa: BLE001
                return type(e).__name__
            return rc

        base = ["--seq", "019", "--root", str(tmp / "nodata"), "--out", str(tmp / "r" / "bag"), "--track", "bevformer"]
        check(run(base + ["--cameras", "CAM_FRONT"]) == 2, "--track bevformer --cameras is refused (the node needs all six)")
        check(run(base + ["--image-format", "both"]) == 2 and run(base + ["--camera-topics", "autoware"]) == 2 and run(base + ["--image-encoding", "rgb8"]) == 2, "--track bevformer with CompressedImage, autoware topics or rgb8 is refused")
        check(run(base + ["--write-clock", "100"]) == 2, "--track bevformer --write-clock is refused (the player makes the clock)")
        check(run(base + ["--bevformer-lead-s", "-1"]) == 2 and run(base + ["--bevformer-static-preroll-s", "-1"]) == 2, "--track bevformer with a negative lead-in or pre-roll is refused")
        check(run(["--seq", "019", "--root", str(tmp / "nodata"), "--out", str(tmp / "r" / "bag"), "--track", "camera", "--can-bus-layout", "training"]) == 2
              and run(["--seq", "019", "--root", str(tmp / "nodata"), "--out", str(tmp / "r" / "bag"), "--track", "bevdet", "--bevformer-lead-s", "3"]) == 2, "--can-bus-layout / --bevformer-lead-s on another track is refused")
        check(not (tmp / "r").exists(), "the refusals wrote nothing")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def selftest():
    ok = {"n": 0}

    def check(cond, what):
        ok["n"] += 1
        print(("PASS " if cond else "FAIL ") + what)
        if not cond:
            raise SystemExit(f"selftest failed: {what}")

    rng = np.random.default_rng(0)
    # 1. quaternion / rotation algebra
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_mat(q)
        check_ = np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1.0)
        q2 = mat_to_quat(R)
        check_ = check_ and (np.allclose(q2, q if q[0] >= 0 else -q, atol=1e-9))
        if not check_:
            check(False, "quaternion <-> matrix round trip")
    check(True, "quaternion <-> matrix round trip (50 random rotations)")
    a, b = rng.normal(size=4), rng.normal(size=4)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    check(np.allclose(quat_to_mat(quat_mul(a, b)), quat_to_mat(a) @ quat_to_mat(b), atol=1e-12), "Hamilton product: R(a (x) b) = R(a) R(b), left operand first")
    check(np.allclose(quat_to_mat(Q_Z90), RZ90, atol=1e-15), "Q_Z90 is Rz(+90 deg) = RZ90 (base_link axes in the pose frame)")
    check(np.allclose(RZ90.T @ np.array([1.0, 0, 0]), [0, -1, 0]) and np.allclose(RZ90.T @ np.array([0, 1.0, 0]), [1, 0, 0]),
          "pose-frame right (+x) is base_link -y, pose-frame forward (+y) is base_link +x")
    check(np.allclose(quat_to_mat(Q_ZM90), RZ90.T, atol=1e-15), "LIDAR_TOP rotation Rz(-90 deg) = inverse of Rz(+90 deg)")
    q0, q1 = np.array([1.0, 0, 0, 0]), mat_to_quat(np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    check(np.allclose(quat_to_mat(slerp(q0, q1, 0.5)) @ quat_to_mat(slerp(q0, q1, 0.5)), RZ90, atol=1e-12), "slerp halfway twice = the full 90 deg rotation")
    # 2. stamps
    for tt in (1557540817.299819, 1557593232.000264, 1557540818.0, 1557540817.9999999996, 0.5):
        s, n = stamp_parts(tt)
        check(0 <= n < 1_000_000_000 and abs((s + n * 1e-9) - tt) < 1e-6 + 1e-9, f"stamp_parts({tt!r}) = ({s}, {n})")
    # 3. cloud layout
    check(PC_DTYPE.itemsize == 16 and PC_DTYPE.fields["intensity"][1] == 12 and PC_DTYPE.fields["channel"][1] == 14, "PointXYZIRC dtype: point_step 16, offsets 0 4 8 12 13 14")
    arr = pack_xyzirc(np.array([[1.0, 2, 3]], np.float32), np.array([255], np.uint8))
    raw = arr.tobytes()
    check(len(raw) == 16 and raw[12] == 255 and raw[13] == 0 and raw[14:16] == b"\x00\x00", "packed row: intensity byte 255 at offset 12, return_type 0, channel 0")
    f64 = np.zeros((5, 4))
    f64[0] = [1, np.nan, 3, 4]
    f64[1], f64[2], f64[3] = 1.0, 1.0, [0, 17, 255, 300]
    xyz, inten, st = select_points(f64, np.array([0, 0, 1, 1]), (0,))
    check(len(xyz) == 1 and st["non_finite_dropped"] == 1 and st["selected"] == 2, "select_points: sensor filter and non-finite row dropped")
    xyz, inten, st = select_points(f64, np.array([0, 0, 1, 1]), (0, 1))
    check(len(xyz) == 3 and inten.tolist() == [0, 255, 255] and st["intensity_out_of_0_255"] == 1, "select_points: intensity clipped to 0..255 and counted")
    # 4. world -> base_link (the pose-frame facts of data.md)
    pos = np.array([[5.0, -2.0, 0.3]])
    q = np.array([[math.cos(0.4), 0.0, 0.0, math.sin(0.4)]])
    q_wb, R_wb, t_wb = base_poses(pos, q, 0.0)
    pw = np.array([[8.0, 1.0, 0.5], [5.0, -2.0, 0.3]])
    pb = cloud_to_base(pw, R_wb[0], t_wb[0])
    p_pose = (pw - pos[0]) @ quat_to_mat(q[0])                                       # R_wl^T (p_w - t)
    check(np.allclose(pb[:, 0], p_pose[:, 1]) and np.allclose(pb[:, 1], -p_pose[:, 0]) and np.allclose(pb[:, 2], p_pose[:, 2]), "x_b = y_pose, y_b = -x_pose, z unchanged")
    check(np.allclose(R_wb[0] @ pb.T + t_wb[0][:, None], pw.T, atol=1e-12), "R_wb p_b + t_wb returns the world point")
    check(np.allclose(quat_to_mat(q_wb[0]), R_wb[0], atol=1e-12), "q_wb = q_wl (x) q_z90 agrees with R_wl * Rz90")
    q_wb2, R_wb2, t_wb2 = base_poses(pos, q, -0.29)
    pb2 = cloud_to_base(pw, R_wb2[0], t_wb2[0])
    check(np.allclose(pb2[:, 2], pb[:, 2] + 0.29) and np.allclose(pb2[:, :2], pb[:, :2]) and np.allclose(R_wb2, R_wb), "--base-z-offset -0.29 lowers base_link by 0.29 m: z_b = z_pose + 0.29")
    # 5. kinematics: constant forward speed along a circle
    n, v, om, dt = 21, 8.0, 0.2, 0.1
    tt = np.arange(n) * dt
    yaw_ = om * tt                                                                     # base_link yaw
    pos_ = np.stack([v / om * np.sin(yaw_), v / om * (1 - np.cos(yaw_)), 0 * tt], 1)
    qb = np.array([[math.cos(y / 2), 0, 0, math.sin(y / 2)] for y in yaw_])
    Rb = np.array([quat_to_mat(x) for x in qb])
    vb, wb, ab = kinematics(tt, qb, Rb, pos_)
    check(np.allclose(vb[1:-1, 0], v, rtol=2e-3) and np.allclose(vb[1:-1, 1], 0, atol=0.05) and np.allclose(wb[1:-1, 2], om, rtol=1e-3),
          "kinematics: circle at 8 m/s, 0.2 rad/s -> body twist (8, 0, 0), yaw rate 0.2 rad/s")
    check(np.allclose(ab[2:-2, 1], v * om, rtol=0.03) and np.allclose(ab[2:-2, 0], 0, atol=0.05), "kinematics: centripetal acceleration v*omega to the LEFT in the body frame")
    # 6. camera extrinsics recovered exactly from synthetic data
    seq, clouds = _synthetic_sequence()
    q_wb, R_wb, t_wb = base_poses(seq.lidar_pos, seq.lidar_q, 0.0)
    for cdir, _ in CAMERAS:
        c = seq.cams[cdir]
        fr, Rs, ts_ = camera_extrinsics(seq.lidar_t, q_wb, t_wb, c["t"], c["pos"], c["q"])
        Rm, tm_ = median_extrinsic(Rs, ts_)
        Rt, tt_ = c["_truth"]
        sp = extrinsic_spread(Rs, ts_, Rm, tm_)
        check(len(fr) == len(seq.lidar_t) - 1 and np.allclose(Rm, Rt, atol=1e-9) and np.allclose(tm_, tt_, atol=1e-9) and sp[0] < 1e-8,
              f"camera_extrinsics {cdir}: frame 0 skipped (stamp before the first pose), the known T_base_cam is recovered, spread {sp[0]:.1e} m")
    # 7. bag round trip through the real writer
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    import yaml

    tmp = Path(tempfile.mkdtemp(prefix="pandaset_to_bag_selftest_"))
    try:
        out = tmp / "bag"
        o = Opts(track="both", sensors=(0, 1), cam_first=1, cam_step=5, clock_hz=100.0, velocity="gps")
        man = write_bag(seq, out, o, log=lambda *_: None)
        meta = yaml.safe_load((out / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        check(meta["version"] == 8 and meta["storage_identifier"] == "sqlite3" and not meta["compression_format"], "metadata: version 8, sqlite3, uncompressed")
        n = len(seq.lidar_t)
        exp_kf = list(range(1, n, 5))
        exp = {T_CLOUD: n, T_TF: n, T_TF_STATIC: 1, T_ODOM: n, T_ACCEL: n, T_CAN_BUS: len(exp_kf)}
        for _c, slot in CAMERAS:
            exp[f"/nuscenes/{slot}/image"] = exp[f"/nuscenes/{slot}/camera_info"] = len(exp_kf)
        got = {t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]}
        check(all(got.get(k) == v for k, v in exp.items()) and got.get(T_CLOCK, 0) > 100, f"message counts {n} clouds / tf / odom / accel, 1 tf_static, {len(exp_kf)} key frames x 6 cameras + can_bus, /clock present")
        qos_meta = {t["topic_metadata"]["name"]: t["topic_metadata"]["offered_qos_profiles"] for t in meta["topics_with_message_count"]}
        check("durability: 1" in qos_meta[T_TF_STATIC] and "reliability: 2" in qos_meta[T_CLOUD] and "depth: 5" in qos_meta[T_CLOUD] and "reliability: 1" in qos_meta["/nuscenes/CAM_FRONT/image"],
              "offered QoS: /tf_static transient_local, cloud best_effort depth 5, images reliable")
        ts = get_typestore(Stores.ROS2_HUMBLE)
        ts.register(get_types_from_msg(KS_MSG, KS_TYPE))
        seen, tf_by_stamp, cloud0 = {}, {}, None
        stamps = {}
        with Reader(out) as rd:
            for c, t_ns, raw in rd.messages():
                m = ts.deserialize_cdr(raw, c.msgtype)
                seen[c.topic] = seen.get(c.topic, 0) + 1
                if c.topic == T_TF:
                    tr = m.transforms[0]
                    tf_by_stamp[(tr.header.stamp.sec, tr.header.stamp.nanosec)] = (tr, t_ns)
                elif c.topic == T_CLOUD:
                    stamps.setdefault("cloud", []).append((m.header.stamp.sec, m.header.stamp.nanosec, t_ns))
                    if cloud0 is None:
                        cloud0 = m
                elif c.topic == T_ODOM:
                    stamps.setdefault("odom", []).append((m.header.stamp.sec, m.header.stamp.nanosec, t_ns))
                elif c.topic == "/nuscenes/CAM_FRONT/image":
                    stamps.setdefault("img", []).append((m.header.stamp.sec, m.header.stamp.nanosec, t_ns, m.encoding, m.width, m.height, m.step, int(m.data[0]), len(m.data)))
                elif c.topic == T_CAN_BUS:
                    stamps.setdefault("can", []).append((m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id))
        check(seen == got, "every message deserialises (typestore incl. the registered KinematicState)")
        check(all(k[:2] in tf_by_stamp for k in stamps["cloud"]) and all(k[2] - (k[0] * 10 ** 9 + k[1]) == 50_000_000 for k in stamps["cloud"]),
              "every cloud stamp has a /tf message with the IDENTICAL stamp; cloud storage time = stamp + 50 ms")
        check(all(tf_by_stamp[k[:2]][1] == k[0] * 10 ** 9 + k[1] for k in stamps["cloud"]) and all(k[2] == k[0] * 10 ** 9 + k[1] for k in stamps["odom"]),
              "TF and odometry are stored AT their stamp")
        check(cloud0.point_step == 16 and cloud0.row_step == 16 * cloud0.width and cloud0.height == 1 and cloud0.is_dense and not cloud0.is_bigendian
              and [(f.name, f.offset, f.datatype, f.count) for f in cloud0.fields] == [(a, b, c_, 1) for a, b, c_ in PC_FIELDS] and cloud0.header.frame_id == "base_link",
              "cloud message: height 1, point_step 16, row_step, is_dense, fields x y z intensity return_type channel, frame base_link")
        pts = np.frombuffer(bytes(cloud0.data), PC_DTYPE)
        xyz_w, inten, _st = select_points(clouds[0][0], clouds[0][1], (0, 1))
        ref = cloud_to_base(xyz_w, R_wb[0], t_wb[0]).astype(np.float32)
        check(len(pts) == len(ref) and np.array_equal(np.stack([pts["x"], pts["y"], pts["z"]], 1), ref) and np.array_equal(pts["intensity"], inten),
              "decoded cloud equals the independent in-memory computation bit for bit")
        im = stamps["img"][0]
        check(im[3] == "bgr8" and im[4] == IMG_W and im[5] == IMG_H and im[6] == IMG_W * 3 and im[8] == IMG_W * IMG_H * 3 and im[7] == 0 + 1,
              "image: bgr8 1920x1080 step 5760, payload size, pixel value of the synthetic key frame 1")
        check(stamps["can"][0][2] == "world" and stamps["img"][0][:2] != stamps["can"][0][:2],
              "can_bus is in frame world with the lidar stamp, the image carries the (earlier) camera stamp")
        check(man["message_counts"][T_CLOUD] == n and (out / "conversion_manifest.json").is_file() and (out / "ATTRIBUTION.txt").is_file(), "manifest and attribution written next to the bag")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # 7a. Phase 3b: the YOLOX camera track (images + camera_info on the stock Autoware topics, 10 Hz, CompressedImage, camera_info first)
    selftest_yolox_track(check, seq, T_CLOUD, T_TF)
    # 7a'. Phase 3c: the BEVDet camera track (six cameras at 1600x900, static camera TF only, camera_info lead-in)
    selftest_bevdet_track(check, seq)
    # 7a''. Phase 3d: the BEVFormer camera track (six cameras at 1600x900, /tf, can_bus, LIDAR_TOP, pre-roll)
    selftest_bevformer_track(check, seq)
    # 7b. --force must never destroy the previous output before the new bag is complete (review blocker); CLI guards
    selftest_force_safety(check)
    # 8. the real data, when present: the recon's unit-test value (seq 019 frame 0)
    root = default_root()
    if (root / "019" / "lidar" / "poses.json").is_file():
        pos, q = _poses(root / "019" / "lidar" / "poses.json")
        qb, _R, _t = base_poses(pos[:1], q[:1], 0.0)
        check(np.allclose(qb[0], [0.416812, 0.001282, 0.021125, 0.908746], atol=2e-6), f"seq 019 frame 0: q_wb (w,x,y,z) = {np.round(qb[0], 6).tolist()} equals the recon value (0.416812, 0.001282, 0.021125, 0.908746)")
        pi = _load_inspect()
        f64, d = pi.load_cloud(str(root / "019" / "lidar" / "40.pkl.gz"))
        x, inten, st = select_points(f64, d, (0,))
        check(st["intensity_non_integer"] == 0 and st["intensity_out_of_0_255"] == 0 and st["non_finite_dropped"] == 0 and len(x) > 90000,
              f"seq 019 frame 40 sensor 0: {len(x)} points, intensity integer-valued within 0..255, no non-finite row")
    else:
        print(f"SKIP real-data checks ({root} not extracted)")
    print(f"selftest: {ok['n']} checks passed")
    return 0


# ---------------------------------------------------------------------------------------------------- CLI
def old_dir_of(out):
    """Where install_bag parks a previous output while the new one is moved in (OUT.old)."""
    return out.with_name(out.name + ".old")


def install_bag(new_dir, out, replace_old):
    """Move the COMPLETE new bag NEW_DIR to OUT. With REPLACE_OLD a previous output is replaced, but only now: the new bag is already written and
    complete, and the previous one is first renamed to OUT.old and deleted only after the new one is in place; if the move fails the previous
    bag is renamed back (so a missing dataset, a sha256 mismatch, a write error or a SIGINT can never destroy the only copy)."""
    if not replace_old:
        new_dir.rename(out)
        return
    old = old_dir_of(out)
    out.rename(old)
    try:
        new_dir.rename(out)
    except BaseException:
        if not out.exists():
            old.rename(out)
        raise
    shutil.rmtree(old)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog="See the module docstring (head of this file) for the full usage.")
    ap.add_argument("--selftest", action="store_true", help="run the chip-free self-test and exit")
    ap.add_argument("--seq", choices=("019", "090"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--root", type=Path, default=None, help="PandaSet subset (default $TTAW_DATA/pandaset)")
    ap.add_argument("--track", choices=("lidar", "camera", "both", "yolox", "bevdet", "bevformer"), default="lidar")
    ap.add_argument("--lidar-sensors", default="0", help="0 or 0,1")
    ap.add_argument("--base-z-offset", type=float, default=0.0)
    ap.add_argument("--lidar-top-xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    ap.add_argument("--cloud-delay", type=float, default=0.05)
    ap.add_argument("--cam-delay", type=float, default=0.05)
    ap.add_argument("--camera-first-frame", type=int, default=None, help="default 1 (0 for --track yolox and bevdet, 2 for bevformer)")
    ap.add_argument("--camera-step", type=int, default=None, help="default 5 (2 Hz); not with --camera-rate")
    ap.add_argument("--camera-rate", type=float, default=None, metavar="HZ", help="key frame rate: 10, 5, 2, 1 (the dataset is 10 Hz); same as --camera-step 10/HZ")
    ap.add_argument("--cameras", default=None, metavar="SLOTS", help="comma separated nuScenes slots (default all six; --track yolox: CAM_FRONT)")
    ap.add_argument("--camera-topics", choices=("nuscenes", "autoware"), default=None, help="topic names of the camera track (default nuscenes; autoware for --track yolox)")
    ap.add_argument("--image-format", choices=("raw", "compressed", "both"), default="raw", help="raw Image, CompressedImage (the original JPEG bytes) or both")
    ap.add_argument("--camera-storage", choices=("lidar", "camera"), default=None, help="storage time of the images: lidar stamp or the camera's own stamp (+ --cam-delay); camera for --track yolox")
    ap.add_argument("--camera-info-lead-ms", type=float, default=1.0, help="camera_info is stored this many ms before its image (default 1.0: the camera_info of the default camera track is stored 1 ms earlier than before Phase 3b; 0 = the old storage time AND the old order, image then camera_info, so the messages are the ones the tool wrote before Phase 3b: topic, storage time, bytes, order)")
    ap.add_argument("--bevdet-lead-s", type=float, default=10.0, help="--track bevdet: seconds of static TF + camera_info (every 0.5 s) before the first image (default 10; 0 = none)")
    ap.add_argument("--bevformer-lead-s", type=float, default=10.0, help="--track bevformer: seconds of camera_info repeats (every 0.5 s) before the first image (default 10; 0 = none)")
    ap.add_argument("--bevformer-static-preroll-s", type=float, default=3.0, help="--track bevformer: /tf_static is stored this many seconds before the first camera_info (default 3)")
    ap.add_argument("--can-bus-layout", choices=("natural", "training"), default="natural", help="--track bevformer: natural (twist.linear = velocity, accel.linear = acceleration) or training (swapped)")
    ap.add_argument("--image-encoding", choices=("bgr8", "rgb8"), default="bgr8")
    ap.add_argument("--velocity-source", choices=("diff", "gps"), default="diff")
    ap.add_argument("--write-clock", type=float, default=0.0, metavar="HZ")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-verify-inputs", action="store_true")
    ap.add_argument("--sums", type=Path, default=None, help="SHA256SUMS of the extraction (default <root>/../pandaset.provenance/SHA256SUMS)")
    ap.add_argument("--force", action="store_true", help="replace a previous output of this tool")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.seq or not a.out:
        ap.error("--seq and --out are required (or --selftest)")
    try:
        sensors = tuple(sorted({int(s) for s in a.lidar_sensors.split(",")}))
    except ValueError:
        ap.error("--lidar-sensors must be 0 or 0,1")
    if not set(sensors) <= {0, 1}:
        ap.error("--lidar-sensors: only the PandaSet sensor ids 0 and 1 exist")
    yolox = a.track == "yolox"
    bevdet = a.track == "bevdet"
    bevformer = a.track == "bevformer"
    if a.camera_rate is not None and a.camera_step is not None:
        ap.error("--camera-rate and --camera-step say the same thing: give one")
    if a.camera_rate is not None:
        if not a.camera_rate > 0 or abs(10.0 / a.camera_rate - round(10.0 / a.camera_rate)) > 1e-9 or round(10.0 / a.camera_rate) < 1:
            ap.error("--camera-rate must divide the dataset's 10 Hz (10, 5, 2, 1, ...)")
        cam_step = int(round(10.0 / a.camera_rate))
    else:
        cam_step = 5 if a.camera_step is None else a.camera_step
    cam_first = a.camera_first_frame if a.camera_first_frame is not None else (0 if yolox or bevdet else 2 if bevformer else 1)
    cam_topics = a.camera_topics or ("autoware" if yolox else "nuscenes")
    cam_storage = a.camera_storage or ("camera" if yolox or bevdet or bevformer else "lidar")
    if bevdet:
        if a.cameras is not None:
            ap.error("--track bevdet takes all six cameras (the node needs every one of them): no --cameras")
        if a.image_format != "raw":
            ap.error("--track bevdet writes raw sensor_msgs/Image only (the node subscribes to Image, and the dataset JPEG is 1920x1080, not the 1600x900 the intrinsics belong to)")
        if cam_topics != "nuscenes":
            ap.error("--track bevdet uses the node's own topics (/nuscenes/<SLOT>/image, /nuscenes/<SLOT>/camera_info): no --camera-topics autoware")
        if a.image_encoding != "bgr8":
            ap.error("--track bevdet writes bgr8 (the node converts with toCvShare(msg, \"bgr8\"))")
        if a.bevdet_lead_s < 0:
            ap.error("--bevdet-lead-s must be >= 0")
    elif a.bevdet_lead_s != 10.0:
        ap.error("--bevdet-lead-s needs --track bevdet")
    if bevformer:
        if a.cameras is not None:
            ap.error("--track bevformer takes all six cameras (the node needs every one of them): no --cameras")
        if a.image_format != "raw":
            ap.error("--track bevformer writes raw sensor_msgs/Image only (the node subscribes to Image at 1600x900, the size its intrinsics belong to)")
        if cam_topics != "nuscenes":
            ap.error("--track bevformer uses the node's own topics (/nuscenes/<SLOT>/image, /nuscenes/<SLOT>/camera_info): no --camera-topics autoware")
        if a.image_encoding != "bgr8":
            ap.error("--track bevformer writes bgr8 (the node converts with toCvShare(msg, \"bgr8\"))")
        if a.bevformer_lead_s < 0 or a.bevformer_static_preroll_s < 0:
            ap.error("--bevformer-lead-s and --bevformer-static-preroll-s must be >= 0")
        if a.write_clock != 0.0:
            ap.error("--track bevformer has no /clock in the bag: the player makes it (ros2 bag play BAG --clock 100), a second clock would make the node's time jump")
    elif a.bevformer_lead_s != 10.0 or a.bevformer_static_preroll_s != 3.0 or a.can_bus_layout != "natural":
        ap.error("--bevformer-lead-s, --bevformer-static-preroll-s and --can-bus-layout need --track bevformer")
    if a.cameras is None:
        cam_slots = ("CAM_FRONT",) if yolox else CAM_SLOTS
    else:
        cam_slots = tuple(x.strip() for x in a.cameras.split(",") if x.strip())
        if not cam_slots or len(set(cam_slots)) != len(cam_slots) or not set(cam_slots) <= set(CAM_SLOTS):
            ap.error(f"--cameras: a comma separated list of distinct slots out of {', '.join(CAM_SLOTS)}")
    if cam_step < 1 or cam_first < 0 or a.cam_delay < 0 or a.cloud_delay < 0 or a.write_clock < 0 or a.camera_info_lead_ms < 0:
        ap.error("--camera-step must be >= 1, --camera-first-frame >= 0, the delays / the info lead / the clock rate >= 0")
    if a.track in ("lidar",) and (a.cameras is not None or a.camera_rate is not None or a.image_format != "raw"):
        ap.error("--cameras, --camera-rate and --image-format need a camera track (--track camera|both|yolox|bevdet)")
    root = (a.root or default_root()).resolve()
    if Path.cwd().resolve() == root or root in Path.cwd().resolve().parents:
        die(f"cwd {Path.cwd()} is inside the dataset tree {root}: start the converter from outside it (data.md 5.5)")
    if a.max_frames is not None and a.max_frames < 1:
        ap.error("--max-frames must be >= 1")
    out = a.out.resolve()
    if out == root or root in out.parents:
        die(f"--out {out} is inside the dataset tree {root}: the converter never writes into the dataset (data.md 5.5)")
    replace_old = False
    if out.exists():
        if a.force and (out / "conversion_manifest.json").is_file() and (out / "metadata.yaml").is_file():
            replace_old = True                           # the previous output is NOT touched here: only after the new bag is complete (install_bag)
        else:
            die(f"{out} exists (use --force to replace an earlier output of this tool)")
    old = old_dir_of(out)
    if replace_old and old.exists():
        die(f"{old} exists (left by an interrupted --force replacement): check it, then remove or restore it yourself; nothing was changed")
    stage = Path(str(out) + ".partial")               # the Writer names the .db3 after the bag directory: write to STAGE/<name>, then rename
    if stage.exists():
        if stage.is_dir() and all(p.name == out.name for p in stage.iterdir()):
            shutil.rmtree(stage)
        else:
            die(f"{stage} exists and does not look like an earlier partial output of this tool; remove it yourself")
    lidar_top = a.lidar_top_xyz
    if bevformer and lidar_top is None:
        lidar_top = (0.0, 0.0, BEVFORMER_LIDAR_TOP_ABOVE_POSE_ORIGIN - a.base_z_offset)       # LIDAR_TOP 1.84 m above the road whatever the base_link height
    o = Opts(track=a.track, sensors=sensors, base_z=a.base_z_offset, lidar_top_xyz=lidar_top, cloud_delay=a.cloud_delay, cam_delay=a.cam_delay,
             cam_first=cam_first, cam_step=cam_step, image_encoding=a.image_encoding, velocity=a.velocity_source, clock_hz=a.write_clock,
             cam_slots=cam_slots, cam_topics=cam_topics, image_format=a.image_format, cam_storage=cam_storage, cam_info_lead=a.camera_info_lead_ms / 1000.0,
             bevdet_lead=a.bevdet_lead_s, bevformer_lead=a.bevformer_lead_s, bevformer_preroll=a.bevformer_static_preroll_s, can_bus_layout=a.can_bus_layout)
    seq = load_sequence(root, a.seq, a.track in ("camera", "both", "yolox", "bevdet", "bevformer"), a.max_frames)
    if not a.no_verify_inputs:
        inputs = list(seq.inputs)
        if a.track in ("camera", "both", "yolox", "bevdet", "bevformer"):
            kf = list(range(o.cam_first, len(seq.lidar_t), o.cam_step))
            inputs += camera_inputs_for_frames(a.seq, kf, cam_slots)
        if a.track in ("camera", "yolox", "bevdet", "bevformer"):
            inputs = [p for p in inputs if "/lidar/" not in p or p.endswith(("poses.json", "timestamps.json"))]
        sums = a.sums or (root.parent / "pandaset.provenance" / "SHA256SUMS")
        if not Path(sums).is_file():
            die(f"{sums} not found (use --no-verify-inputs to skip the input check)")
        n = verify_inputs(root, inputs, sums)
        seq.inputs = inputs
        print(f"inputs verified against {sums}: {n} files")
    else:
        seq.inputs = []
    out.parent.mkdir(parents=True, exist_ok=True)
    stage.mkdir()
    try:
        write_bag(seq, stage / out.name, o)
        install_bag(stage / out.name, out, replace_old)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    stage.rmdir()
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
