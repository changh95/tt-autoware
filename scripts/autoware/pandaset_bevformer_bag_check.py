#!/usr/bin/env python3
"""pandaset_bevformer_bag_check.py - verify a BEVFormer camera bag written by `pandaset_to_bag.py --track bevformer` (Phase 3d). Chip-free, GPU-free, host python.

  python3 scripts/autoware/pandaset_bevformer_bag_check.py host "$TTAW_HOME/data/bags/pandaset_019_bevformer" [--root "$TTAW_DATA/pandaset"] [--json OUT.json]
  python3 scripts/autoware/pandaset_bevformer_bag_check.py --selftest

Host python3 with numpy, rosbags, PyYAML and Pillow (NOT -I: they live in the user site); start it from a directory OUTSIDE the dataset tree. Reads the db3 directly (rosbags)
and checks, against the manifest and the dataset (docs/phase3/bevformer-bag.md has the contract table these checks come from; the sibling of pandaset_bevdet_bag_check.py):
  * metadata: rosbag2 version 8, sqlite3, uncompressed; message counts equal the manifest; the manifest is a --track bevformer conversion
  * the topic set is exactly {/tf, /tf_static, /nuscenes/can_bus, /nuscenes/<SLOT>/image, /nuscenes/<SLOT>/camera_info for the six slots}: no /clock (the player makes it), no
    compressed image, no cloud, no odometry; types and offered QoS
  * key frames = the dataset frames first, first+step, ... (16 frames at 2 Hz: 2, 7, ..., 77); per camera header.stamp = the dataset camera stamp, strictly increasing, storage time =
    camera stamp + cam_delay; the stamp spread of the SEVEN inputs of the node's ApproximateTime (six cameras and the can_bus) inside one key frame is reported and must be less than
    half the key frame period
  * camera_info: K and P = the dataset intrinsics x 1600/1920, size 1600x900, D 0, R identity; the lead-in repeats before the first image, one 1 ms before each image; frame_id = slot
  * raw Image: bgr8, 1600x900, step 4800; PIXEL-EXACT against the dataset JPEG decoded with Pillow and resized with the converter's resize_linear_u8 (= cv2.resize INTER_LINEAR, verified
    against OpenCV 4.5.4 in docs/phase3/bevdet-bag.md), plus an independent sanity check against Pillow's BILINEAR resize
  * /tf: world -> base_link at EVERY lidar stamp (stored at the stamp), equal to the pose recomputed from the dataset; the TF covers every camera stamp of every key frame (the node
    looks the ego pose up at each camera stamp; a stamp before the first sample would silently become an identity pose) and the node's reference time of the last delivered set
  * /nuscenes/can_bus: one KinematicState per key frame, stamp = the lidar stamp of the key frame, stored cam_delay later, pose = the /tf pose, twist.linear / accel.linear equal to the
    velocity / acceleration recomputed from the dataset in the layout the manifest names (natural: twist.linear = velocity; training: swapped), w > 0, no 0/360 deg wrap of the yaw
  * /tf_static: map -> world identity, base_link -> LIDAR_TOP (rotation Rz(-90 deg), 1.84 m above the road), six base_link -> CAM_* equal to the extrinsic recomputed from the dataset,
    optical axes at the PandaSet yaws; it is the FIRST message of the bag and is stored at least 1 s before the first camera_info (the node looks the static TF up without a try/catch)
Reported, not gated: the number of sets the node will emit (key frames - 1) and their front-camera stamps, the stamp spread, the can_bus slot ranges, the bag size and duration.
Exit code 0 only when every check passed. Not a replay test: the consumer tests are in docs/phase3/bevformer-bag.md.
"""
import argparse
import io
import json
import math
import sys
from importlib import util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NODE_ORDER = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")        # the order of the node's image synchroniser
YAW_DEG = {"CAM_FRONT": 0.0, "CAM_FRONT_LEFT": 58.0, "CAM_FRONT_RIGHT": -57.0, "CAM_BACK_LEFT": 92.0, "CAM_BACK_RIGHT": -88.0, "CAM_BACK": 178.0}   # data.md 5.4, measured
MIN_PREROLL_S = 1.0                  # /tf_static must be stored at least this long before the first camera_info
MIN_TF_MARGIN_S = 0.05               # every camera stamp must lie at least this far inside the /tf samples (frame 1's back camera is 0.1 ms inside: too close)
REF_TIME_MARGIN_S = 0.1              # the node's now() at the callback of a set is its next set's last storage time plus this much (measured 0.57 to 0.58 s after the stamp: design 6.2)


def _load(name, fname):
    spec = util.spec_from_file_location(name, HERE / fname)
    mod = util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    return mod


class Report:
    def __init__(self):
        self.rows, self.failed = [], 0

    def check(self, cond, what, detail=""):
        self.rows.append({"ok": bool(cond), "check": what, "detail": detail})
        print(("PASS " if cond else "FAIL ") + what + (f"  [{detail}]" if detail else ""))
        if not cond:
            self.failed += 1
        return bool(cond)

    def info(self, what, value):
        self.rows.append({"info": what, "value": value})
        print(f"INFO {what}: {value}")


def pct(values, q):
    """Repository convention: the sorted value at index round(q * (n - 1))."""
    v = sorted(values)
    return v[int(round(q * (len(v) - 1)))]


def host(a):
    import yaml
    from PIL import Image
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    C = _load("pandaset_to_bag", "pandaset_to_bag.py")
    r = Report()
    bag = Path(a.bag)
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    man = json.loads((bag / "conversion_manifest.json").read_text())
    opt, bev = man["options"], man.get("bevformer", {})
    seq = a.seq or man["sequence"]
    root = Path(a.root) if a.root else C.default_root()
    r.check(meta["version"] == 8 and meta["storage_identifier"] == "sqlite3" and not meta["compression_format"], "metadata: rosbag2 version 8, sqlite3, uncompressed",
            f"version {meta['version']}, {meta['storage_identifier']}")
    got = {t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]}
    types = {t["topic_metadata"]["name"]: t["topic_metadata"]["type"] for t in meta["topics_with_message_count"]}
    qos = {t["topic_metadata"]["name"]: t["topic_metadata"]["offered_qos_profiles"] for t in meta["topics_with_message_count"]}
    r.check(got == man["message_counts"], "metadata message counts equal the manifest", str(got)[:160])
    topic_map = man.get("camera_topic_map", {})
    r.check(opt.get("track") == "bevformer" and bev and set(topic_map) == set(NODE_ORDER), "the manifest is a --track bevformer conversion with the six slots", str(opt.get("track")))
    want_topics = {C.T_TF, C.T_TF_STATIC, C.T_CAN_BUS}
    for slot in NODE_ORDER:
        want_topics |= {f"/nuscenes/{slot}/image", f"/nuscenes/{slot}/camera_info"}
    r.check(set(got) == want_topics and all(topic_map.get(s, [None, None, None])[0] == f"/nuscenes/{s}/image" and topic_map[s][2] == f"/nuscenes/{s}/camera_info" for s in NODE_ORDER),
            "exactly the 15 expected topics: /tf, /tf_static, /nuscenes/can_bus and image + camera_info of the six slots on the node's stock topics (no /clock, compressed image, cloud, odometry)",
            ", ".join(sorted(set(got) ^ want_topics)))
    r.info("duration_s", round(meta["duration"]["nanoseconds"] / 1e9, 4))
    r.info("bag_bytes", sum(p.stat().st_size for p in bag.glob("*.db3")))

    ts = get_typestore(Stores.ROS2_HUMBLE)
    ts.register(get_types_from_msg(C.KS_MSG, C.KS_TYPE))
    msgs = {}
    order = []
    with Reader(bag) as rd:
        for conn, t_ns, raw in rd.messages():
            m = ts.deserialize_cdr(raw, conn.msgtype)
            msgs.setdefault(conn.topic, []).append((t_ns, m))
            order.append((t_ns, conn.topic))

    def hstamp(m):
        return m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec

    W, H = bev.get("image_size_wh", [0, 0])
    r.check([W, H] == [C.BEVDET_W, C.BEVDET_H] and bev.get("intrinsics_scale") == W / C.IMG_W, f"image size {C.BEVDET_W}x{C.BEVDET_H} (the node's input_width x input_height) and intrinsics scale {C.BEVDET_W}/{C.IMG_W}", f"{W}x{H}")
    first, step = opt["camera_first_frame"], opt["camera_step"]
    delay_ns = int(round(opt["cam_delay_s"] * 1e9))
    lead_info = int(round(opt.get("camera_info_lead_s", 0.0) * 1e9))
    lead_s = opt.get("bevformer_lead_s", 0.0)
    preroll_s = opt.get("bevformer_static_preroll_s", 0.0)
    layout = opt.get("can_bus_layout", "")
    cam_dirs = {slot: cdir for cdir, slot in C.CAMERAS}
    period_s = step / 10.0
    frames = None
    per_frame_stamps = {}
    first_img_store, first_info_store, last_img_store = [], [], []
    cam_stamp_ns = {}
    sums = {"jpeg_exact": 0, "n_images": 0}
    for slot in NODE_ORDER:
        cdir = cam_dirs[slot]
        base = root / seq / "camera" / cdir
        ct = json.loads((base / "timestamps.json").read_text())
        intr = json.loads((base / "intrinsics.json").read_text())
        frames = list(range(first, len(ct), step))
        n = len(frames)
        t_img, t_info = f"/nuscenes/{slot}/image", f"/nuscenes/{slot}/camera_info"
        img, info = msgs.get(t_img, []), msgs.get(t_info, [])
        n_prelude = int(round(lead_s / C.BEVDET_INFO_PERIOD)) if lead_s > 0 else 0
        r.check(len(img) == n and len(info) == n + n_prelude, f"{slot}: {n} images and {n} + {n_prelude} (lead-in) camera_info", f"images {len(img)}, camera_info {len(info)}")
        stamps = [hstamp(m) for _t, m in img]
        want = [C.stamp_ns(ct[f]) for f in frames]
        r.check(stamps == want, f"{slot}: header.stamp of every image = the dataset camera stamp of key frames {frames[0]}, {frames[1]}, ..., {frames[-1]}", f"first {stamps[0]}, last {stamps[-1]}")
        d = np.diff(stamps) / 1e6
        r.check(bool(np.all(d > 0)), f"{slot}: header stamps strictly increasing")
        r.info(f"{slot} stamp period ms (p50 / p99 / max / min)", [round(float(pct(d, 0.5)), 3), round(float(pct(d, 0.99)), 3), round(float(d.max()), 3), round(float(d.min()), 3)])
        per_frame_stamps[slot] = stamps
        cam_stamp_ns[slot] = stamps
        r.check(all(t == w + delay_ns for (t, _m), w in zip(img, want)), f"{slot}: storage time = camera stamp + {delay_ns / 1e6:g} ms (the replay cadence is the camera's own)")
        pre, inkf = info[:n_prelude], info[n_prelude:]
        r.check(all(i[0] == m[0] - lead_info for i, m in zip(inkf, img)) and all(hstamp(i[1]) == hstamp(m[1]) for i, m in zip(inkf, img)) and lead_info > 0,
                f"{slot}: one camera_info stored {lead_info / 1e6:g} ms before every image and carrying its stamp")
        if n_prelude:
            gaps = np.diff([t for t, _m in pre]) / 1e9
            r.check(len(pre) == n_prelude and np.allclose(gaps, C.BEVDET_INFO_PERIOD, atol=1e-6) and all(hstamp(m) == want[0] for _t, m in pre)
                    and lead_s - 1e-6 <= (img[0][0] - pre[0][0]) / 1e9 <= lead_s + 0.1 and pre[-1][0] < img[0][0] - lead_info,
                    f"{slot}: lead-in of {n_prelude} camera_info every {C.BEVDET_INFO_PERIOD} s, the first {lead_s:g} s (to +0.1 s: the camera's stamp offset) before its first image, all before its first image's camera_info")
        first_img_store.append(img[0][0])
        last_img_store.append(img[-1][0])
        first_info_store.append(info[0][0])
        r.check(all(m.header.frame_id == slot for _t, m in img + info), f"{slot}: frame_id {slot} on every message")
        K = info[0][1]
        s = C.BEVDET_W / C.IMG_W
        want_k = [intr["fx"] * s, 0.0, intr["cx"] * s, 0.0, intr["fy"] * s, intr["cy"] * s, 0.0, 0.0, 1.0]
        want_p = [intr["fx"] * s, 0.0, intr["cx"] * s, 0.0, 0.0, intr["fy"] * s, intr["cy"] * s, 0.0, 0.0, 0.0, 1.0, 0.0]
        same = all(np.array_equal(i[1].k, K.k) and np.array_equal(i[1].p, K.p) for i in info)
        r.check(np.allclose(K.k, want_k, atol=1e-9, rtol=0) and np.allclose(K.p, want_p, atol=1e-9, rtol=0) and K.width == C.BEVDET_W and K.height == C.BEVDET_H and same,
                f"{slot}: camera_info K, P = intrinsics.json x {C.BEVDET_W}/{C.IMG_W}, size {C.BEVDET_W}x{C.BEVDET_H}, identical in every repeat", f"fx {K.k[0]:.3f} fy {K.k[4]:.3f} cx {K.k[2]:.3f} cy {K.k[5]:.3f}")
        r.check(K.distortion_model == "plumb_bob" and not np.any(K.d) and np.array_equal(K.r, np.eye(3).reshape(-1)) and K.binning_x == 0 and K.roi.width == 0, f"{slot}: camera_info D = 0, R = identity, no binning, no ROI")
        r.info(f"{slot} horizontal / vertical field of view deg (from K)", [round(math.degrees(2 * math.atan(W / 2 / K.k[0])), 1), round(math.degrees(2 * math.atan(H / 2 / K.k[4])), 1)])
        lay = all(m.encoding == "bgr8" and m.width == W and m.height == H and m.step == W * 3 and len(m.data) == W * H * 3 and not m.is_bigendian for _t, m in img)
        r.check(lay, f"{slot}: every raw image bgr8 {W}x{H}, step {W * 3}, payload {W * H * 3} bytes")
        q = qos[t_img] + qos[t_info]
        r.check(q.count("reliability: 1") == 2 and q.count("durability: 2") == 2 and q.count("depth: 10") == 2 and types[t_img] == "sensor_msgs/msg/Image" and types[t_info] == "sensor_msgs/msg/CameraInfo",
                f"{slot}: image and camera_info typed Image / CameraInfo and offered reliable / volatile / depth 10 (the node subscribes with QoS{{1}} = reliable)")
        bad_px, mad = [], []
        for k, f in enumerate(frames):
            with Image.open(base / f"{f:02d}.jpg") as im:
                rgb = np.asarray(im.convert("RGB"))
                ref_pil = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR))
            exp = C.resize_linear_u8(rgb, W, H)[:, :, ::-1]
            got_px = np.frombuffer(bytes(img[k][1].data), np.uint8).reshape(H, W, 3)
            if not np.array_equal(got_px, exp):
                bad_px.append(f)
            mad.append(float(np.abs(got_px[:, :, ::-1].astype(np.int16) - ref_pil.astype(np.int16)).mean()))
        sums["n_images"] += n
        sums["jpeg_exact"] += n - len(bad_px)
        r.check(not bad_px, f"{slot}: every image is PIXEL-EXACT against the dataset JPEG (Pillow decode) resized by resize_linear_u8 ({n} frames)", f"differing frames {bad_px[:5]}")
        r.check(max(mad) <= 2.0, f"{slot}: independent sanity: mean |difference| to Pillow's BILINEAR resize at most 2 levels (max over frames {max(mad):.3f})")
    n_f = len(frames)
    # ----- the lidar stamps / poses of the dataset: the /tf, the can_bus and the ego motion
    exp_seq = C.load_sequence(root, seq, True, None)
    N = len(exp_seq.lidar_t)
    q_wb, R_wb, t_wb = C.base_poses(exp_seq.lidar_pos, exp_seq.lidar_q, opt["base_z_offset_m"])
    lidar_ns = [C.stamp_ns(float(t)) for t in exp_seq.lidar_t]
    # ----- /tf
    tfr = msgs.get(C.T_TF, [])
    r.check(len(tfr) == N and all(len(m.transforms) == 1 for _t, m in tfr), f"/tf: one message with one transform for each of the {N} lidar frames", str(len(tfr)))
    ok_tf = len(tfr) == N
    max_dt, max_dr = 0.0, 0.0
    if ok_tf:
        for i, (t_, m) in enumerate(tfr):
            tr = m.transforms[0]
            ok_tf = ok_tf and tr.header.frame_id == "world" and tr.child_frame_id == "base_link" and hstamp(tr) == lidar_ns[i] and t_ == lidar_ns[i]
            tg = np.array([tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z])
            qq = tr.transform.rotation
            max_dt = max(max_dt, float(np.abs(tg - t_wb[i]).max()))
            max_dr = max(max_dr, float(np.abs(C.quat_to_mat(np.array([qq.w, qq.x, qq.y, qq.z])) - R_wb[i]).max()))
    r.check(ok_tf and max_dt < 1e-9 and max_dr < 1e-9, "/tf: world -> base_link at every lidar stamp, stored at the stamp, equal to the pose recomputed from the dataset (base_link = pose frame x Rz(+90 deg))",
            f"max translation difference {max_dt:.2e} m, rotation {max_dr:.2e}")
    r.check("reliability: 1" in qos.get(C.T_TF, "") and "durability: 2" in qos.get(C.T_TF, "") and types.get(C.T_TF) == "tf2_msgs/msg/TFMessage", "/tf typed TFMessage and offered reliable / volatile")
    tf_first, tf_last = lidar_ns[0], lidar_ns[-1]
    min_margin = min((s_ - tf_first) / 1e9 for s in cam_stamp_ns.values() for s_ in s)
    max_cam = max(s_ for s in cam_stamp_ns.values() for s_ in s)
    r.check(min_margin >= MIN_TF_MARGIN_S and max_cam <= tf_last,
            f"/tf covers every camera stamp of every key frame with at least {MIN_TF_MARGIN_S * 1e3:g} ms to spare at the start (the node's lookup at a camera stamp falls back to an identity pose without a sample before it)",
            f"earliest camera stamp is {min_margin * 1e3:.1f} ms after the first /tf sample")
    # ----- /nuscenes/can_bus
    can = msgs.get(C.T_CAN_BUS, [])
    r.check(len(can) == n_f and types.get(C.T_CAN_BUS) == C.KS_TYPE and "reliability: 1" in qos.get(C.T_CAN_BUS, ""), f"/nuscenes/can_bus: {n_f} {C.KS_TYPE} messages offered reliable (the node subscribes with QoS{{1}})", str(len(can)))
    r.check(layout in ("natural", "training"), "the manifest names the can_bus layout (natural or training)", layout)
    v_b, w_b, a_b = C.kinematics(exp_seq.lidar_t, q_wb, R_wb, t_wb, None if opt["velocity_source"] == "diff" else
                                  np.stack([exp_seq.gps_vel[:, 1], -exp_seq.gps_vel[:, 0], np.zeros(N)], axis=1))
    ok_c = len(can) == n_f
    err_pose = err_lin = err_acc = err_ang = 0.0
    slots = []
    yaws = []
    ref_stamps = []
    if ok_c:
        for k, f in enumerate(frames):
            t_, m = can[k]
            ok_c = ok_c and hstamp(m) == lidar_ns[f] and t_ == lidar_ns[f] + delay_ns and m.header.frame_id == "world" and m.child_frame_id == "base_link"
            p = m.pose_with_covariance.pose
            err_pose = max(err_pose, float(np.abs(np.array([p.position.x, p.position.y, p.position.z]) - t_wb[f]).max()),
                           float(np.abs(np.array([p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z]) - q_wb[f]).max()))
            tl, al, ta = m.twist_with_covariance.twist.linear, m.accel_with_covariance.accel.linear, m.twist_with_covariance.twist.angular
            v_exp, a_exp = (v_b[f], a_b[f]) if layout == "natural" else (a_b[f], v_b[f])
            err_lin = max(err_lin, float(np.abs(np.array([tl.x, tl.y, tl.z]) - v_exp).max()))
            err_acc = max(err_acc, float(np.abs(np.array([al.x, al.y, al.z]) - a_exp).max()))
            err_ang = max(err_ang, float(np.abs(np.array([ta.x, ta.y, ta.z]) - w_b[f]).max()))
            slots.append([tl.x, tl.y, tl.z, ta.x, ta.y, ta.z, al.x, al.y, al.z])
            w_, x_, y_, z_ = p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z
            yaw = math.degrees(math.atan2(2 * (w_ * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_)))
            yaws.append(yaw + 360.0 if yaw < 0 else yaw)
    r.check(ok_c, f"/nuscenes/can_bus: header.stamp = the lidar stamp of the key frame, stored {delay_ns / 1e6:g} ms later, frame world, child base_link, for key frames {frames[0]}, ..., {frames[-1]}")
    r.check(ok_c and err_pose < 1e-9 and err_lin < 1e-9 and err_acc < 1e-9 and err_ang < 1e-9,
            f"/nuscenes/can_bus: pose = the /tf pose; twist.linear and accel.linear = the velocity / acceleration recomputed from the dataset in layout '{layout}'; angular velocity too",
            f"max difference: pose {err_pose:.1e}, twist.linear {err_lin:.1e}, accel.linear {err_acc:.1e}, angular {err_ang:.1e}")
    if ok_c:
        sl = np.array(slots)
        speed = np.linalg.norm(v_b[frames], axis=1)
        r.check(float(speed.min()) > 1.0 and float(speed.max()) < 40.0 and float(np.abs(a_b[frames]).max()) < 15.0, "ego speed 1..40 m/s and acceleration below 15 m/s^2 at the key frames (plausible)",
                f"speed {speed.min():.1f} to {speed.max():.1f} m/s, |a| max {np.abs(a_b[frames]).max():.2f}")
        r.check(all(m.pose_with_covariance.pose.orientation.w > 0 for _t, m in can), "can_bus quaternion w > 0 at every key frame (the TT server forces w >= 0, the node uses the TF quaternion as given: they agree)")
        dy = np.abs(np.diff(yaws))
        r.check(float(dy.max()) < 90.0 and 0.0 < min(yaws) and max(yaws) < 360.0, "the patch angle (yaw in degrees, 0..360) does not wrap between key frames (the node differences it without wrapping)",
                f"yaw {min(yaws):.1f} to {max(yaws):.1f} deg, largest step {dy.max():.2f} deg")
        r.info("the node's can_bus[7:16] over the key frames (min / max per slot: twist.linear xyz, twist.angular xyz, accel.linear xyz)", [[round(float(v), 3) for v in sl.min(axis=0)], [round(float(v), 3) for v in sl.max(axis=0)]])
    # ----- sets across the seven inputs
    sp = []
    for k in range(n_f):
        st = [per_frame_stamps[s][k] for s in NODE_ORDER] + ([hstamp(can[k][1])] if len(can) == n_f else [])
        sp.append((max(st) - min(st)) / 1e6)
    r.check(max(sp) * 2 < period_s * 1e3, f"stamp spread of the seven inputs (six cameras and the can_bus) inside a key frame ({max(sp):.1f} ms) is less than half the key frame period ({period_s * 1e3:g} ms): an unambiguous ApproximateTime pairing",
            f"min {min(sp):.1f} ms, max {max(sp):.1f} ms")
    r.info("key frames / sets the node will emit (ApproximateTime holds the last set back)", [n_f, n_f - 1])
    r.info("key frame rate Hz", round(1.0 / period_s, 3))
    front_stamps = per_frame_stamps["CAM_FRONT"]
    r.info("front-camera stamps (ns) of the sets the node will emit = header.stamp of its outputs", front_stamps[:-1])
    # the node's reference time of the LAST delivered set is about the last storage time of the next (held-back) set plus the callback latency
    last_store = max(max(last_img_store), can[-1][0] if can else 0)
    ref_last = (last_store + int(REF_TIME_MARGIN_S * 1e9)) if can else 0
    r.check(ref_last <= tf_last, f"/tf reaches the node's reference time of the last delivered set (about the held-back set's last storage time + {REF_TIME_MARGIN_S * 1e3:g} ms)",
            f"/tf ends {(tf_last - last_store) / 1e9 * 1e3:.0f} ms after the last stored input")
    # ----- /tf_static
    tfm = msgs.get(C.T_TF_STATIC, [])
    r.check(len(tfm) == 1, "/tf_static: exactly one message", str(len(tfm)))
    tfl = tfm[0][1].transforms if tfm else []
    r.check(sorted((t.header.frame_id, t.child_frame_id) for t in tfl) == sorted([("map", "world"), ("base_link", "LIDAR_TOP")] + [("base_link", s) for s in NODE_ORDER]),
            "/tf_static: exactly map -> world, base_link -> LIDAR_TOP and the six base_link -> CAM_*", ", ".join(f"{t.header.frame_id}->{t.child_frame_id}" for t in tfl))
    r.check(bool(tfm) and tfm[0][0] < min(first_info_store) and tfm[0][0] < min(first_img_store), "/tf_static is stored before the first camera_info and the first image")
    pre_s = (min(first_info_store) - tfm[0][0]) / 1e9 if tfm else 0.0
    r.check(pre_s >= MIN_PREROLL_S and abs(pre_s - preroll_s) < 1e-6,
            f"/tf_static is stored at least {MIN_PREROLL_S:g} s before the first camera_info, as the manifest says (the node's cameraInfoCallback looks it up without a try/catch)", f"{pre_s:.3f} s (manifest pre-roll {preroll_s:g} s)")
    r.check("durability: 1" in qos.get(C.T_TF_STATIC, "") and "reliability: 1" in qos.get(C.T_TF_STATIC, ""), "/tf_static offered reliable / transient_local")
    r.check(bool(order) and min(order)[1] == C.T_TF_STATIC, "the first message of the bag is /tf_static")
    for t in tfl:
        slot = t.child_frame_id
        qq = t.transform.rotation
        Rg = C.quat_to_mat(np.array([qq.w, qq.x, qq.y, qq.z]))
        tg = np.array([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z])
        if slot == "world":
            r.check(t.header.frame_id == "map" and np.allclose(Rg, np.eye(3), atol=1e-12) and np.allclose(tg, 0.0, atol=1e-12), "map -> world is the identity")
            continue
        if slot == "LIDAR_TOP":
            want_z = C.BEVFORMER_LIDAR_TOP_ABOVE_POSE_ORIGIN - opt["base_z_offset_m"]
            r.check(np.allclose(Rg, C.RZ90.T, atol=1e-9) and np.allclose(tg, [0.0, 0.0, want_z], atol=1e-9), "base_link -> LIDAR_TOP: rotation Rz(-90 deg) (x right / y forward / z up like nuScenes), translation (0, 0, 1.55 - base_z_offset)", f"t = {np.round(tg, 3).tolist()}")
            above_road = tg[2] - (-0.29 - opt["base_z_offset_m"])
            r.check(abs(above_road - 1.84) < 0.01 or not getattr(a, "rig_checks", True), "LIDAR_TOP is 1.84 m above the road (the road is 0.29 m below the PandaSet pose origin, data.md 5.4; nuScenes' lidar height, the TT package's convention)", f"{above_road:.3f} m")
            continue
        if slot not in cam_dirs:
            continue
        c = exp_seq.cams[cam_dirs[slot]]
        _fr, Rs, ts_ = C.camera_extrinsics(exp_seq.lidar_t, q_wb, t_wb, c["t"], c["pos"], c["q"], interpolate=True)
        Rm, tm = C.median_extrinsic(Rs, ts_)
        r.check(np.allclose(Rg, Rm, atol=1e-9) and np.allclose(tg, tm, atol=1e-9), f"{slot}: base_link -> {slot} equals the extrinsic recomputed from the dataset (interpolated ego pose, per-camera median)", f"t = {np.round(tg, 3).tolist()}")
        r.check(np.allclose(Rg @ Rg.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(Rg) - 1) < 1e-9, f"{slot}: rotation orthonormal, det +1")
        ax = Rg[:, 2]
        yaw = math.degrees(math.atan2(ax[1], ax[0]))
        dyaw = (yaw - YAW_DEG[slot] + 180) % 360 - 180
        if getattr(a, "rig_checks", True):                     # the synthetic rig of the self-test is not the PandaSet rig
            r.check(abs(dyaw) <= 5.0 and abs(ax[2]) < 0.2, f"{slot}: optical axis (z of the camera frame) at yaw {yaw:.1f} deg (PandaSet {YAW_DEG[slot]:g}), nearly horizontal (z {ax[2]:.3f})")
            r.check(Rg[:, 1] @ np.array([0, 0, -1.0]) > 0.9, f"{slot}: camera y axis points down (OpenCV optical frame: x right, y down, z forward)")
            Kc = msgs[f"/nuscenes/{slot}/camera_info"][0][1].k
            gz = -0.29 - opt["base_z_offset_m"]                   # the road in base_link: the pose origin is about 0.29 m above it (data.md 5.4)
            p_b = 10.0 * np.array([math.cos(math.radians(YAW_DEG[slot])), math.sin(math.radians(YAW_DEG[slot])), 0.0]) + np.array([0.0, 0.0, gz])
            p_c = Rg.T @ (p_b - tg)
            u, v = Kc[0] * p_c[0] / p_c[2] + Kc[2], Kc[4] * p_c[1] / p_c[2] + Kc[5]
            r.check(p_c[2] > 0 and 0 < u < W and Kc[5] < v < H,
                    f"{slot}: a road point 10 m away along the camera's yaw projects into the lower half of the {W}x{H} image with the bag's K and TF", f"u {u:.0f}, v {v:.0f}")
    r.check(not any(t == "/clock" for t in got), "no /clock in the bag: the node needs sim time and the player makes it (ros2 bag play --clock 100); a second clock would make the node's time jump")
    r.info("images pixel-exact", f"{sums['jpeg_exact']} of {sums['n_images']}")
    r.info("failed checks", r.failed)
    if a.json:
        Path(a.json).write_text(json.dumps({"bag": str(bag), "failed": r.failed, "rows": r.rows}, indent=1))
    print(("ALL CHECKS PASSED" if not r.failed else f"{r.failed} CHECK(S) FAILED"))
    return 0 if not r.failed else 1


def selftest():
    """Round trip on a tiny synthetic dataset and bag made by the converter's own synthetic sequence: the check passes, then corrupted copies must fail."""
    import contextlib
    import shutil
    import sqlite3
    import tempfile

    from PIL import Image

    C = _load("pandaset_to_bag", "pandaset_to_bag.py")
    n_ok = 0
    tmp = Path(tempfile.mkdtemp(prefix="bevformer_bag_check_selftest_"))
    try:
        n = 12
        seq, _clouds = C._synthetic_sequence(n=n)
        root = tmp / "ds" / "pandaset"
        sroot = root / "synthetic"
        (sroot / "lidar").mkdir(parents=True)
        (sroot / "lidar" / "timestamps.json").write_text(json.dumps([float(x) for x in seq.lidar_t]))
        (sroot / "lidar" / "poses.json").write_text(json.dumps([{"position": dict(zip("xyz", map(float, p))), "heading": dict(zip("wxyz", map(float, q)))} for p, q in zip(seq.lidar_pos, seq.lidar_q)]))
        rng = np.random.default_rng(1)
        for ci, (cdir, _slot) in enumerate(C.CAMERAS):
            base = sroot / "camera" / cdir
            base.mkdir(parents=True)
            cam = seq.cams[cdir]
            (base / "timestamps.json").write_text(json.dumps([float(x) + 0.004 * ci for x in cam["t"]]))     # a per-camera stamp offset like the real rig
            (base / "intrinsics.json").write_text(json.dumps({"fx": cam["fx"], "fy": cam["fy"], "cx": cam["cx"], "cy": cam["cy"]}))
            (base / "poses.json").write_text(json.dumps([{"position": dict(zip("xyz", map(float, p))), "heading": dict(zip("wxyz", map(float, q)))} for p, q in zip(cam["pos"], cam["q"])]))
            for f in range(n):
                noise = rng.integers(0, 256, (C.IMG_H // 8, C.IMG_W // 8, 3), dtype=np.uint8)
                Image.fromarray(noise).resize((C.IMG_W, C.IMG_H), Image.BICUBIC).save(base / f"{f:02d}.jpg", "JPEG", quality=95)
            cam["t"] = np.array([float(x) + 0.004 * ci for x in cam["t"]])
            cam["image"] = lambda frame, _b=base: np.asarray(Image.open(_b / f"{frame:02d}.jpg").convert("RGB"))

        def opts(**kw):
            d = dict(track="bevformer", cam_first=2, cam_step=5, cam_topics="nuscenes", cam_storage="camera", bevformer_lead=2.0, bevformer_preroll=1.5, lidar_top_xyz=(0.0, 0.0, 1.55))
            d.update(kw)
            return C.Opts(**d)

        out = tmp / "bag"
        C.write_bag(seq, out, opts(), log=lambda *_: None)

        def run(bag):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = host(argparse.Namespace(bag=str(bag), seq="synthetic", root=str(root), json=None, rig_checks=False))
            return rc, buf.getvalue()

        def fails(txt):
            return [ln for ln in txt.splitlines() if ln.startswith("FAIL")]

        rc, txt = run(out)
        n_ok += 1
        print(("PASS" if rc == 0 else "FAIL") + f" a good synthetic bag passes every check ({txt.count('PASS ')} checks)")
        if rc != 0:
            print("\n".join(fails(txt)))
            return 1

        def expect(label, rc_, txt_, needle):
            nonlocal n_ok
            bad = fails(txt_)
            good = rc_ != 0 and any(needle in b for b in bad)
            n_ok += 1
            print(("PASS" if good else "FAIL") + f" {label} is detected ({len(bad)} failing checks)")
            if not good:
                print("\n".join(bad))
            return good

        # 1. one source JPEG replaced after the conversion: the pixel-exact check must fail
        keep = (sroot / "camera" / "back_camera" / "07.jpg").read_bytes()
        Image.fromarray(np.full((C.IMG_H, C.IMG_W, 3), 99, np.uint8)).save(sroot / "camera" / "back_camera" / "07.jpg", "JPEG", quality=95)
        rc2, txt2 = run(out)
        ok1 = expect("a changed source JPEG", rc2, txt2, "PIXEL-EXACT")
        (sroot / "camera" / "back_camera" / "07.jpg").write_bytes(keep)
        # 2. a camera pose of the dataset changed after the conversion: the recomputed extrinsic must differ
        pj = sroot / "camera" / "front_camera" / "poses.json"
        keep_p = pj.read_text()
        poses = json.loads(keep_p)
        for e in poses:
            e["position"]["z"] += 0.5
        pj.write_text(json.dumps(poses))
        rc3, txt3 = run(out)
        ok2 = expect("a changed camera extrinsic", rc3, txt3, "equals the extrinsic recomputed")
        pj.write_text(keep_p)
        # 3. the dataset's camera stamps moved after the conversion
        for cdir, _slot in C.CAMERAS:
            tj = sroot / "camera" / cdir / "timestamps.json"
            tj.write_text(json.dumps([float(x) + 0.08 for x in json.loads(tj.read_text())]))
        rc4, txt4 = run(out)
        ok3 = expect("camera stamps that moved after the conversion", rc4, txt4, "header.stamp of every image")
        for cdir, _slot in C.CAMERAS:
            tj = sroot / "camera" / cdir / "timestamps.json"
            tj.write_text(json.dumps([float(x) - 0.08 for x in json.loads(tj.read_text())]))
        # 4. a lidar pose of the dataset changed after the conversion: /tf and can_bus no longer equal the dataset
        lj = sroot / "lidar" / "poses.json"
        keep_l = lj.read_text()
        lp = json.loads(keep_l)
        lp[4]["position"]["x"] += 0.01
        lj.write_text(json.dumps(lp))
        rc5, txt5 = run(out)
        ok4 = expect("a lidar pose changed after the conversion", rc5, txt5, "/tf: world -> base_link at every lidar stamp")
        lj.write_text(keep_l)
        # 5. the manifest names the other can_bus layout than the bag carries (velocity and acceleration swapped)
        mp = out / "conversion_manifest.json"
        keep_m = mp.read_text()
        man = json.loads(keep_m)
        man["options"]["can_bus_layout"] = "training"
        mp.write_text(json.dumps(man))
        rc6, txt6 = run(out)
        ok5 = expect("a can_bus whose twist.linear / accel.linear are swapped against the declared layout", rc6, txt6, "twist.linear and accel.linear")
        mp.write_text(keep_m)
        # 6. the same bag written in the training layout and declared so passes
        out_t = tmp / "bag_training"
        C.write_bag(seq, out_t, opts(can_bus_layout="training"), log=lambda *_: None)
        rc7, txt7 = run(out_t)
        n_ok += 1
        print(("PASS" if rc7 == 0 else "FAIL") + " a bag in the training layout, declared as such, passes")
        # 7. no pre-roll: /tf_static stored 1 ms before the first camera_info
        out_p = tmp / "bag_nopreroll"
        C.write_bag(seq, out_p, opts(bevformer_preroll=0.001), log=lambda *_: None)
        rc8, txt8 = run(out_p)
        ok7 = expect("a /tf_static stored only 1 ms before the first camera_info", rc8, txt8, "stored at least")
        # 8. the first key frame 0: the camera stamps lie before the first /tf sample
        out_f = tmp / "bag_frame0"
        C.write_bag(seq, out_f, opts(cam_first=0), log=lambda *_: None)
        rc9, txt9 = run(out_f)
        ok8 = expect("key frame 0 (camera stamps before the first /tf sample)", rc9, txt9, "/tf covers every camera stamp")
        # 9. a /clock topic in the bag
        out_c = tmp / "bag_clock"
        C.write_bag(seq, out_c, opts(clock_hz=100.0), log=lambda *_: None)
        rc10, txt10 = run(out_c)
        ok9 = expect("a /clock topic in the bag", rc10, txt10, "exactly the 15 expected topics")
        # 10. a dropped /tf message (a hole in the ego poses)
        out_d = tmp / "bag_tfhole"
        shutil.copytree(out, out_d)
        db = next(out_d.glob("*.db3"))
        con = sqlite3.connect(str(db))
        tid = con.execute("select id from topics where name = '/tf'").fetchone()[0]
        con.execute("delete from messages where id = (select id from messages where topic_id = ? order by id limit 1 offset 3)", (tid,))
        con.commit()
        con.close()
        rc11, txt11 = run(out_d)
        ok10 = expect("a missing /tf sample", rc11, txt11, "/tf: one message with one transform")
        if not all([ok1, ok2, ok3, ok4, ok5, ok7, ok8, ok9, ok10]) or rc7 != 0:
            return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"selftest: {n_ok} checks passed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="mode")
    h = sub.add_parser("host", help="decode and compare on the host")
    h.add_argument("bag")
    h.add_argument("--root", default=None, help="PandaSet subset (default $TTAW_DATA/pandaset)")
    h.add_argument("--seq", default=None)
    h.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.mode != "host":
        ap.error("host BAG (or --selftest)")
    return host(a)


if __name__ == "__main__":
    sys.exit(main())
