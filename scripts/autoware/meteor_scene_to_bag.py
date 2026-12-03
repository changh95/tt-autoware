#!/usr/bin/env python3
"""meteor_scene_to_bag.py - one scene of AutowareFoundation/meteor-demo-scenes -> a rosbag2 (sqlite3, metadata version 8)
that the METEOR Autoware demo (meteor_node.py --rig meteor, run_meteor_demo.sh --data demo) replays.

The dataset: six short scenes recorded by TIER IV's eight-camera rig in Japan (the rig METEOR was trained on), 5 Hz, made
to demonstrate the released METEOR model; `valday`, `arterial_day`, `valcurve` and `fast` are from the held-out validation
day, `highway_day` and `mountain_day` from training recordings (the dataset card says so). Licence: the card says CC BY 4.0
and, until the METEOR repository licence is final, "research and demonstration use only"; faces and plates are blurred.
The data are never in git; the bag goes under $TTAW_HOME/data/bags/.

USAGE (host python3 with numpy and rosbags, as pandaset_to_bag.py; start it from a cwd outside the data tree)
  scripts/autoware/meteor_scene_to_bag.py --scene-root ~/data/tt-autoware/meteor-demo-scenes/valday \
      --out "$TTAW_HOME/data/bags/meteor_valday" [--force] [--max-frames N] [--tf-hz 30]

What is written (stamps: the scene's recording start from its name, + 0.2 s per frame; storage time = stamp + 10 ms)
  /sensing/camera/<CAM>/image_raw/compressed   sensor_msgs/CompressedImage, the dataset's own 768x432 JPEG bytes (no
                                               re-encoding), frame_id <CAM> (optical: x right, y down, z forward), 8 cameras
  /sensing/camera/<CAM>/camera_info            K of the 768x432 image (from manifest.json), one 1 ms before every image and a
                                               lead-in every 0.25 s during the 1 s before the first image
  /tf                                          map -> base_link at --tf-hz (30): ego_motion.npz pose (x, y, yaw), z = 0, at every
                                               frame as recorded and in between on a cubic spline through the 5 Hz poses
                                               (interp_poses), so that RViz's view follows the car smoothly; the cameras,
                                               METEOR and everything else stay at 5 Hz
                                               (base_link = METEOR's ego frame: x forward, y left, z up, origin on the road)
  /tf_static                                   base_link -> <CAM> = manifest T_ego_cam (camera -> ego), stored 1.5 s first
  /localization/kinematic_state                nav_msgs/Odometry (map / base_link): pose, twist.linear.x = ego_motion v0
  /sensing/lidar/bev_raster                    sensor_msgs/PointCloud2 x y z intensity (base_link): the scene's LiDAR raster
                                               (lidar_bev/<frame>.npz: 0.4 m cells, ch1 max z), only cells whose max z is
                                               above --obstacle-z (0.3 m): what stands on the road, for context. Not a model input here.
  /meteor_demo/logged_path                     nav_msgs/Path (base_link): the recorded ego's next 3 s (ego_motion.npz wp, 6 points
                                               at 0.5 s), i.e. where the car really drove: the reference for METEOR's plan
next to it: conversion_manifest.json (arguments, counts, input sha256) and ATTRIBUTION.txt.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

CAMS = ("CAM_FRONT_WIDE", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_WIDE", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
        "CAM_FRONT_NARROW", "CAM_BACK_NARROW")
DT = 0.2                     # the scenes are 5 Hz (ego pose step / speed, median, both validation scenes)
IMG_W, IMG_H = 768, 432
GH, GW, RES = 400, 250, 0.4  # LiDAR raster: rows = (80 - x) / 0.4, cols = (50 - y) / 0.4 (bevlane/extract_lidar_bev.py)
ATTRIBUTION = """Derived from AutowareFoundation/meteor-demo-scenes (https://huggingface.co/datasets/AutowareFoundation/meteor-demo-scenes),
revision {rev}, scene {scene}: TIER IV Co-MLOps Data Recording System recordings on public roads in Japan (faces and licence plates
blurred). Dataset card: CC BY 4.0; until the METEOR repository licence is final, research and demonstration use only. Do not
redistribute frames out of this context. This bag repackages the scene's images, calibration, ego motion and LiDAR raster
for an Autoware replay; nothing was altered except the container format.
"""


def die(msg: str, rc: int = 2) -> None:
    print(f"meteor_scene_to_bag: ERROR: {msg}", file=sys.stderr)
    sys.exit(rc)


def scene_start_epoch(name: str) -> float:
    """'Pct6CqsV_2026-01-23T15-26-01+0900_142' -> epoch seconds of 2026-01-23 15:26:01 +09:00 (0 when absent)."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})([+-]\d{4})", name)
    if not m:
        return 1.7e9
    d, hh, mm, ss, tz = m.groups()
    t = dt.datetime.strptime(f"{d} {hh}:{mm}:{ss} {tz}", "%Y-%m-%d %H:%M:%S %z")
    return t.timestamp()


def mat_to_quat(R: np.ndarray):
    """3x3 -> (w, x, y, z) (pandaset_to_bag.py's order; meteor_lib.mat_to_quat returns ROS's (x, y, z, w))."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s


def raster_points(lb: np.ndarray, obstacle_z: float) -> np.ndarray:
    """[4, 400, 250] raster -> float32 (N, 4) x y z intensity of the cells whose max z (ch1) is above obstacle_z;
    z = max z, intensity = log1p(point count) (ch0)."""
    lb = np.asarray(lb, dtype=np.float32)
    if lb.shape != (4, GH, GW):
        raise ValueError(f"raster must be (4, {GH}, {GW}), got {lb.shape}")
    occ = (lb[3] > 0) & (lb[1] > obstacle_z)
    r, c = np.nonzero(occ)
    x = 80.0 - RES * (r + 0.5)
    y = 50.0 - RES * (c + 0.5)
    return np.stack([x, y, lb[1][r, c], lb[0][r, c]], axis=1).astype(np.float32)


def interp_poses(pose: np.ndarray, sub: int) -> np.ndarray:
    """(N, 3) x, y, yaw at DT -> ((N - 1) * sub + 1, 3) at DT / sub: a cubic Hermite spline through the samples with
    Catmull-Rom tangents (one-sided at the ends), yaw unwrapped first and wrapped back to [-pi, pi). Row k * sub is sample k
    exactly (copied, not recomputed). Only for drawing: nothing the model gets comes from the rows in between."""
    p = np.asarray(pose, dtype=np.float64).reshape(-1, 3)
    if sub < 1:
        raise ValueError(f"sub must be >= 1, got {sub}")
    if sub == 1 or len(p) < 2:
        return p.copy()
    q = p.copy()
    q[:, 2] = np.unwrap(q[:, 2])
    m = np.empty_like(q)
    m[1:-1] = 0.5 * (q[2:] - q[:-2])
    m[0], m[-1] = q[1] - q[0], q[-1] - q[-2]
    u = (np.arange(sub, dtype=np.float64) / sub)[:, None]
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    out = np.concatenate([h00 * q[i] + h10 * m[i] + h01 * q[i + 1] + h11 * m[i + 1] for i in range(len(q) - 1)] + [q[-1:]])
    out[:, 2] = (out[:, 2] + math.pi) % (2 * math.pi) - math.pi
    out[::sub] = p
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_scene(root: Path):
    scenes = (root / "scenes.txt").read_text().split()
    if not scenes:
        die(f"{root}/scenes.txt lists no scene")
    sd = root / scenes[0]
    man = json.loads((sd / "manifest.json").read_text())
    ego = np.load(sd / "ego_motion.npz", allow_pickle=False)
    ego = {k: np.asarray(ego[k]) for k in ego.files}
    for k in ("pose", "v0", "wp"):
        if k not in ego:
            die(f"ego_motion.npz has no '{k}'")
    for c in CAMS:
        if c not in man["cams"]:
            die(f"manifest has no camera {c}")
    if list(man.get("img_hw", [IMG_H, IMG_W])) != [IMG_H, IMG_W]:
        die(f"images are {man.get('img_hw')}, expected [432, 768]")
    return scenes[0], sd, man, ego


def write_bag(root: Path, out: Path, max_frames: int, obstacle_z: float, revision: str, tf_sub: int = 6) -> dict:
    from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability, QosTime
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    scene, sd, man, ego = load_scene(root)
    frames = man["frames"][: max_frames or None]
    n = min(len(frames), len(ego["pose"]), len(ego["v0"]), len(ego["wp"]))
    frames = frames[:n]
    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    Time, Header = T["builtin_interfaces/msg/Time"], T["std_msgs/msg/Header"]
    V3, Pt, Q4 = T["geometry_msgs/msg/Vector3"], T["geometry_msgs/msg/Point"], T["geometry_msgs/msg/Quaternion"]
    TF, TFS, Tr = T["tf2_msgs/msg/TFMessage"], T["geometry_msgs/msg/TransformStamped"], T["geometry_msgs/msg/Transform"]
    PF, PC2 = T["sensor_msgs/msg/PointField"], T["sensor_msgs/msg/PointCloud2"]
    Pose, PoseC, PoseS = T["geometry_msgs/msg/Pose"], T["geometry_msgs/msg/PoseWithCovariance"], T["geometry_msgs/msg/PoseStamped"]
    Twist, TwistC = T["geometry_msgs/msg/Twist"], T["geometry_msgs/msg/TwistWithCovariance"]
    Odom, CI, ROI, CImg = T["nav_msgs/msg/Odometry"], T["sensor_msgs/msg/CameraInfo"], T["sensor_msgs/msg/RegionOfInterest"], \
        T["sensor_msgs/msg/CompressedImage"]
    PathM = T["nav_msgs/msg/Path"]
    inf = QosTime(9223372036, 854775807)

    def qos(rel, dur, depth):
        return [Qos(QosHistory.KEEP_LAST, depth, rel, dur, inf, inf, QosLiveliness.AUTOMATIC, inf, False)]

    q_rel = qos(QosReliability.RELIABLE, QosDurability.VOLATILE, 10)
    q_tf = qos(QosReliability.RELIABLE, QosDurability.VOLATILE, 100)
    q_static = qos(QosReliability.RELIABLE, QosDurability.TRANSIENT_LOCAL, 1)
    q_sensor = qos(QosReliability.BEST_EFFORT, QosDurability.VOLATILE, 5)

    def tm(t):
        s = int(math.floor(t))
        return Time(sec=s, nanosec=int(round((t - s) * 1e9)) % 1_000_000_000)

    def hdr(t, frame):
        return Header(stamp=tm(t), frame_id=frame)

    def quat_yaw(yaw):
        return Q4(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))

    def pose(x, y, z, q):
        return Pose(position=Pt(x=float(x), y=float(y), z=float(z)), orientation=q)

    t0 = scene_start_epoch(scene)
    counts: dict = {}
    if out.exists():
        die(f"{out} exists (use --force)")
    with Writer(out, version=8) as w:
        def conn(topic, typ, q):
            counts[topic] = 0
            return w.add_connection(topic, typ, typestore=ts, offered_qos_profiles=q)

        def put(c, t_store, msg, typ):
            w.write(c, int(round(t_store * 1e9)), ts.serialize_cdr(msg, typ))
            counts[c.topic] += 1

        c_tf, c_ts = conn("/tf", "tf2_msgs/msg/TFMessage", q_tf), conn("/tf_static", "tf2_msgs/msg/TFMessage", q_static)
        c_od = conn("/localization/kinematic_state", "nav_msgs/msg/Odometry", q_rel)
        c_lb = conn("/sensing/lidar/bev_raster", "sensor_msgs/msg/PointCloud2", q_sensor)
        c_path = conn("/meteor_demo/logged_path", "nav_msgs/msg/Path", q_rel)
        c_img = {c: conn(f"/sensing/camera/{c}/image_raw/compressed", "sensor_msgs/msg/CompressedImage", q_rel) for c in CAMS}
        c_inf = {c: conn(f"/sensing/camera/{c}/camera_info", "sensor_msgs/msg/CameraInfo", q_rel) for c in CAMS}

        statics = []
        for c in CAMS:
            Tm = np.asarray(man["cams"][c]["T_ego_cam"], dtype=np.float64)
            qw, qx, qy, qz = mat_to_quat(Tm[:3, :3])
            statics.append(TFS(header=hdr(t0 - 1.5, "base_link"), child_frame_id=c,
                               transform=Tr(translation=V3(x=float(Tm[0, 3]), y=float(Tm[1, 3]), z=float(Tm[2, 3])),
                                            rotation=Q4(x=qx, y=qy, z=qz, w=qw))))
        put(c_ts, t0 - 1.5, TF(transforms=statics), "tf2_msgs/msg/TFMessage")

        def info(c, t):
            K = np.asarray(man["cams"][c]["K"], dtype=np.float64).reshape(3, 3)
            P = np.zeros((3, 4))
            P[:3, :3] = K
            return CI(header=hdr(t, c), height=IMG_H, width=IMG_W, distortion_model="plumb_bob", d=np.zeros(5),
                      k=K.reshape(-1), r=np.eye(3).reshape(-1), p=P.reshape(-1), binning_x=0, binning_y=0,
                      roi=ROI(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))

        for k in range(4):                                     # camera_info lead-in: 1.0, 0.75, 0.5, 0.25 s before frame 0
            tl = t0 - 1.0 + 0.25 * k
            for c in CAMS:
                put(c_inf[c], tl, info(c, tl), "sensor_msgs/msg/CameraInfo")

        pts_total = 0
        smooth = interp_poses(np.asarray(ego["pose"][:n], dtype=np.float64), tf_sub)
        for i, fr in enumerate(frames):
            t = t0 + DT * i
            x, y, yaw = (float(v) for v in ego["pose"][i])
            q = quat_yaw(yaw)
            put(c_tf, t, TF(transforms=[TFS(header=hdr(t, "map"), child_frame_id="base_link",
                                            transform=Tr(translation=V3(x=x, y=y, z=0.0), rotation=q))]),
                "tf2_msgs/msg/TFMessage")
            od = Odom(header=hdr(t, "map"), child_frame_id="base_link",
                      pose=PoseC(pose=pose(x, y, 0.0, q), covariance=np.zeros(36)),
                      twist=TwistC(twist=Twist(linear=V3(x=float(ego["v0"][i]), y=0.0, z=0.0),
                                               angular=V3(x=0.0, y=0.0, z=0.0)), covariance=np.zeros(36)))
            put(c_od, t, od, "nav_msgs/msg/Odometry")
            wp = np.asarray(ego["wp"][i], dtype=np.float64).reshape(-1, 2)
            pts = [(0.0, 0.0)] + [tuple(p) for p in wp]
            poses = []
            for j, (px, py) in enumerate(pts):
                nx, ny = pts[min(j + 1, len(pts) - 1)]
                hx, hy = (nx - px, ny - py) if j + 1 < len(pts) else (px - pts[j - 1][0], py - pts[j - 1][1])
                poses.append(PoseS(header=hdr(t, "base_link"), pose=pose(px, py, 0.05, quat_yaw(math.atan2(hy, hx)))))
            put(c_path, t + 0.005, PathM(header=hdr(t, "base_link"), poses=poses), "nav_msgs/msg/Path")
            lbp = fr.get("lidar_bev")
            if lbp and (sd / lbp).is_file():
                arr = raster_points(np.load(sd / lbp, allow_pickle=False)["lb"], obstacle_z)
                fields = [PF(name=nm, offset=4 * k, datatype=7, count=1) for k, nm in enumerate(("x", "y", "z", "intensity"))]
                put(c_lb, t + 0.01, PC2(header=hdr(t, "base_link"), height=1, width=len(arr), fields=fields, is_bigendian=False,
                                        point_step=16, row_step=16 * len(arr), data=np.frombuffer(arr.tobytes(), np.uint8), is_dense=True),
                    "sensor_msgs/msg/PointCloud2")
                pts_total += len(arr)
            for c in CAMS:
                rel = fr["imgs"][c] if "imgs" in fr else f"img/{i:04d}_{c}.jpg"
                data = (sd / rel).read_bytes()
                if data[:2] != b"\xff\xd8":
                    die(f"{sd / rel} is not a JPEG")
                put(c_inf[c], t + 0.009, info(c, t), "sensor_msgs/msg/CameraInfo")
                put(c_img[c], t + 0.01, CImg(header=hdr(t, c), format="bgr8; jpeg compressed bgr8",
                                             data=np.frombuffer(data, dtype=np.uint8)), "sensor_msgs/msg/CompressedImage")
            if i + 1 < n:                                          # the drawn-only poses between this frame and the next
                for k in range(1, tf_sub):
                    tk = t + DT * k / tf_sub
                    xk, yk, yawk = (float(v) for v in smooth[i * tf_sub + k])
                    put(c_tf, tk, TF(transforms=[TFS(header=hdr(tk, "map"), child_frame_id="base_link",
                                                     transform=Tr(translation=V3(x=xk, y=yk, z=0.0), rotation=quat_yaw(yawk)))]),
                        "tf2_msgs/msg/TFMessage")
    manifest = {"tool": "meteor_scene_to_bag.py", "scene_root": str(root), "scene": scene, "dataset_revision": revision,
                "frames": n, "dt_s": DT, "t0": t0, "obstacle_z_m": obstacle_z, "counts": counts,
                "tf_hz": round(tf_sub / DT), "tf_between_frames": "cubic Hermite spline (Catmull-Rom) through the frame poses, "
                "for drawing only" if tf_sub > 1 else "none",
                "lidar_points_per_frame_mean": round(pts_total / max(n, 1), 1),
                "inputs_sha256": {"manifest.json": sha256(sd / "manifest.json"), "ego_motion.npz": sha256(sd / "ego_motion.npz")}}
    (out / "conversion_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "ATTRIBUTION.txt").write_text(ATTRIBUTION.format(rev=revision, scene=scene))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-root", type=Path, required=True, help="a root of the dataset, e.g. .../meteor-demo-scenes/valday")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="replace an earlier output of this tool")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--obstacle-z", type=float, default=0.3)
    ap.add_argument("--dataset-revision", default="258f9b2f842ab970d8f1faadb20fd699bbd7c259")
    ap.add_argument("--tf-hz", type=int, default=30, help="rate of map -> base_link, a multiple of 5 (5 = the frames only)")
    a = ap.parse_args()
    if a.tf_hz < 5 or a.tf_hz % 5:
        die("--tf-hz must be a multiple of 5")
    root, out = a.scene_root.resolve(), a.out.resolve()
    if root in out.parents or out == root:
        die("--out must not be inside the dataset")
    if out.exists():
        if not a.force or not (out / "conversion_manifest.json").is_file():
            die(f"{out} exists (--force replaces an earlier output of this tool only)")
    stage = out.with_name(out.name + ".partial")
    if stage.exists():
        shutil.rmtree(stage)
    m = write_bag(root, stage, a.max_frames, a.obstacle_z, a.dataset_revision, a.tf_hz // 5)
    if out.exists():
        shutil.rmtree(out)
    stage.rename(out)
    print(f"wrote {out}: {m['frames']} frames at {1 / DT:.0f} Hz, /tf at {m['tf_hz']} Hz, {json.dumps(m['counts'])}, "
          f"lidar raster {m['lidar_points_per_frame_mean']} points/frame")
    return 0


if __name__ == "__main__":
    sys.exit(main())
