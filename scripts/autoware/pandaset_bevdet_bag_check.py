#!/usr/bin/env python3
"""pandaset_bevdet_bag_check.py - verify a BEVDet camera bag written by `pandaset_to_bag.py --track bevdet` (Phase 3c). Chip-free, GPU-free, host python.

  python3 scripts/autoware/pandaset_bevdet_bag_check.py host "$TTAW_HOME/data/bags/pandaset_019_bevdet" [--root "$TTAW_DATA/pandaset"] [--json OUT.json]
  python3 scripts/autoware/pandaset_bevdet_bag_check.py --selftest

Host python3 with numpy, rosbags, PyYAML and Pillow (NOT -I: they live in the user site); start it from a directory OUTSIDE the dataset tree. Reads the db3
directly (rosbags) and checks, against the manifest and the dataset (docs/phase3/bevdet-bag.md has the contract table these checks come from):
  * metadata: rosbag2 version 8, sqlite3, uncompressed; message counts equal the manifest; the manifest is a --track bevdet conversion with the six slots
  * the topic set is exactly {/tf_static, /nuscenes/<SLOT>/image, /nuscenes/<SLOT>/camera_info for the six slots}: no /tf, /clock, can_bus, compressed image, cloud
  * key frames = the dataset frames first, first+step, ... (16 frames at 2 Hz: 0, 5, ..., 75); per camera header.stamp = the dataset camera stamp (the converter's sec / nanosec
    conversion), strictly increasing, storage time = camera stamp + cam_delay; the stamp spread of the six cameras inside one key frame is reported and must be less than
    half the key frame period (an unambiguous ApproximateTime pairing; a 10 Hz bag fails this on purpose)
  * camera_info: K and P = the dataset intrinsics x 1600/1920, size 1600x900, D 0, R identity; before the first image of each camera (lead-in of --bevdet-lead-s with one
    every 0.5 s, then one 1 ms before each image); frame_id = the slot name on every message
  * raw Image: bgr8, 1600x900, step 4800, offered reliable / volatile / depth 10; PIXEL-EXACT against the dataset JPEG decoded with Pillow and resized with the converter's
    resize_linear_u8 (= cv2.resize INTER_LINEAR, verified bit for bit against OpenCV 4.5.4 inside the Autoware image in docs/phase3/bevdet-bag.md); plus an independent sanity check
    against Pillow's own BILINEAR resize (mean absolute difference <= 2 levels: it catches a flipped, shifted or wrong-slot image that the pixel-exact check would share with the converter)
  * /tf_static: exactly six transforms base_link -> CAM_*, equal to the extrinsic recomputed from the dataset (interpolated ego pose, per-camera median), orthonormal, optical axes
    at the PandaSet yaws (front 0, front-left +58, front-right -57, left +92, right -88, back 178 deg, 5 deg tolerance), offered transient_local; stored before every camera_info
Reported, not gated: the number of sets the node will emit (ApproximateTime holds the last set back: key frames - 1), the intrinsics FOV, the bag size and duration.
Exit code 0 only when every check passed. Not a replay test: the consumer tests are in docs/phase3/bevdet-bag.md (the real node in a --no-gpu container reaches "Camera Info and TF
Transform Initialization completed!", a stand-in with the node's own subscriber code receives every set).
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
NODE_ORDER = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
YAW_DEG = {"CAM_FRONT": 0.0, "CAM_FRONT_LEFT": 58.0, "CAM_FRONT_RIGHT": -57.0, "CAM_BACK_LEFT": 92.0, "CAM_BACK_RIGHT": -88.0, "CAM_BACK": 178.0}   # data.md 5.4, measured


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
    from rosbags.typesys import Stores, get_typestore

    C = _load("pandaset_to_bag", "pandaset_to_bag.py")
    r = Report()
    bag = Path(a.bag)
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    man = json.loads((bag / "conversion_manifest.json").read_text())
    opt, bev = man["options"], man.get("bevdet", {})
    seq = a.seq or man["sequence"]
    root = Path(a.root) if a.root else C.default_root()
    r.check(meta["version"] == 8 and meta["storage_identifier"] == "sqlite3" and not meta["compression_format"], "metadata: rosbag2 version 8, sqlite3, uncompressed",
            f"version {meta['version']}, {meta['storage_identifier']}")
    got = {t["topic_metadata"]["name"]: t["message_count"] for t in meta["topics_with_message_count"]}
    types = {t["topic_metadata"]["name"]: t["topic_metadata"]["type"] for t in meta["topics_with_message_count"]}
    qos = {t["topic_metadata"]["name"]: t["topic_metadata"]["offered_qos_profiles"] for t in meta["topics_with_message_count"]}
    r.check(got == man["message_counts"], "metadata message counts equal the manifest", str(got)[:160])
    topic_map = man.get("camera_topic_map", {})
    r.check(opt.get("track") == "bevdet" and bev and set(topic_map) == set(NODE_ORDER), "the manifest is a --track bevdet conversion with the six slots", str(opt.get("track")))
    want_topics = {C.T_TF_STATIC}
    for slot in NODE_ORDER:
        want_topics |= {f"/nuscenes/{slot}/image", f"/nuscenes/{slot}/camera_info"}
    r.check(set(got) == want_topics and all(topic_map.get(s, [None, None, None])[0] == f"/nuscenes/{s}/image" and topic_map[s][2] == f"/nuscenes/{s}/camera_info" for s in NODE_ORDER),
            "exactly the 13 expected topics: /tf_static and image + camera_info of the six slots on the node's stock topics (no /tf, /clock, can_bus, compressed image, cloud)",
            ", ".join(sorted(set(got) ^ want_topics)))
    r.info("duration_s", round(meta["duration"]["nanoseconds"] / 1e9, 4))
    r.info("bag_bytes", sum(p.stat().st_size for p in bag.glob("*.db3")))

    ts = get_typestore(Stores.ROS2_HUMBLE)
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
    r.check([W, H] == [C.BEVDET_W, C.BEVDET_H] and bev.get("intrinsics_scale") == W / C.IMG_W, f"image size {C.BEVDET_W}x{C.BEVDET_H} (the node's src_size) and intrinsics scale {C.BEVDET_W}/{C.IMG_W}", f"{W}x{H}")
    first, step = opt["camera_first_frame"], opt["camera_step"]
    delay_ns = int(round(opt["cam_delay_s"] * 1e9))
    lead_info = int(round(opt.get("camera_info_lead_s", 0.0) * 1e9))
    lead_s = opt.get("bevdet_lead_s", 0.0)
    cam_dirs = {slot: cdir for cdir, slot in C.CAMERAS}
    period_s = step / 10.0
    frames = None
    per_frame_stamps = {}
    first_img_store, first_info_store = [], []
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
                f"{slot}: image and camera_info typed Image / CameraInfo and offered reliable / volatile / depth 10 (compatible with the node's best_effort keep_last 1)")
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
    # ----- sets across the cameras
    n_f = len(frames)
    spreads = [(max(per_frame_stamps[s][k] for s in NODE_ORDER) - min(per_frame_stamps[s][k] for s in NODE_ORDER)) / 1e6 for k in range(n_f)]
    r.check(max(spreads) * 2 < period_s * 1e3, f"stamp spread of the six cameras inside a key frame ({max(spreads):.1f} ms) is less than half the key frame period ({period_s * 1e3:g} ms): an unambiguous ApproximateTime pairing",
            f"min {min(spreads):.1f} ms, max {max(spreads):.1f} ms")
    r.info("key frames / sets the node will emit (ApproximateTime holds the last set back)", [n_f, n_f - 1])
    r.info("key frame rate Hz", round(1.0 / period_s, 3))
    # ----- /tf_static
    tfm = msgs.get(C.T_TF_STATIC, [])
    r.check(len(tfm) == 1, "/tf_static: exactly one message", str(len(tfm)))
    tfl = tfm[0][1].transforms if tfm else []
    r.check(sorted((t.header.frame_id, t.child_frame_id) for t in tfl) == sorted(("base_link", s) for s in NODE_ORDER),
            "/tf_static: exactly six transforms base_link -> CAM_* (no map -> world, no LIDAR_TOP, nothing else)", ", ".join(f"{t.header.frame_id}->{t.child_frame_id}" for t in tfl))
    r.check(bool(tfm) and tfm[0][0] < min(first_info_store) and tfm[0][0] < min(first_img_store), "/tf_static is stored before the first camera_info and the first image")
    r.check("durability: 1" in qos.get(C.T_TF_STATIC, "") and "reliability: 1" in qos.get(C.T_TF_STATIC, ""), "/tf_static offered reliable / transient_local")
    r.check(bool(order) and min(order)[1] == C.T_TF_STATIC, "the first message of the bag is /tf_static")
    exp_seq = C.load_sequence(root, seq, True, None)
    q_wb, _R_wb, t_wb = C.base_poses(exp_seq.lidar_pos, exp_seq.lidar_q, opt["base_z_offset_m"])
    for t in tfl:
        slot = t.child_frame_id
        if slot not in cam_dirs:
            continue
        c = exp_seq.cams[cam_dirs[slot]]
        _fr, Rs, ts_ = C.camera_extrinsics(exp_seq.lidar_t, q_wb, t_wb, c["t"], c["pos"], c["q"], interpolate=True)
        Rm, tm = C.median_extrinsic(Rs, ts_)
        qq = t.transform.rotation
        Rg = C.quat_to_mat(np.array([qq.w, qq.x, qq.y, qq.z]))
        tg = np.array([t.transform.translation.x, t.transform.translation.y, t.transform.translation.z])
        r.check(np.allclose(Rg, Rm, atol=1e-9) and np.allclose(tg, tm, atol=1e-9), f"{slot}: base_link -> {slot} equals the extrinsic recomputed from the dataset (interpolated ego pose, per-camera median)",
                f"t = {np.round(tg, 3).tolist()}")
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
    import tempfile

    from PIL import Image

    C = _load("pandaset_to_bag", "pandaset_to_bag.py")
    n_ok = 0
    tmp = Path(tempfile.mkdtemp(prefix="bevdet_bag_check_selftest_"))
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
        out = tmp / "bag"
        C.write_bag(seq, out, C.Opts(track="bevdet", cam_first=0, cam_step=5, cam_topics="nuscenes", cam_storage="camera", bevdet_lead=2.0), log=lambda *_: None)

        def run(bag):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = host(argparse.Namespace(bag=str(bag), seq="synthetic", root=str(root), json=None, rig_checks=False))
            return rc, buf.getvalue()

        rc, txt = run(out)
        n_ok += 1
        print(("PASS" if rc == 0 else "FAIL") + f" a good synthetic bag passes every check ({txt.count('PASS ')} checks)")
        if rc != 0:
            print("\n".join(ln for ln in txt.splitlines() if ln.startswith("FAIL")))
            return 1
        # 1. one source JPEG replaced after the conversion: the pixel-exact check must fail
        keep = (sroot / "camera" / "back_camera" / "05.jpg").read_bytes()
        Image.fromarray(np.full((C.IMG_H, C.IMG_W, 3), 99, np.uint8)).save(sroot / "camera" / "back_camera" / "05.jpg", "JPEG", quality=95)
        rc2, txt2 = run(out)
        bad = [ln for ln in txt2.splitlines() if ln.startswith("FAIL")]
        n_ok += 1
        print(("PASS" if rc2 != 0 and any("PIXEL-EXACT" in b and "CAM_BACK" in b for b in bad) else "FAIL") + f" a changed source JPEG is detected ({len(bad)} failing checks)")
        (sroot / "camera" / "back_camera" / "05.jpg").write_bytes(keep)
        if rc2 == 0:
            return 1
        # 2. a camera pose of the dataset changed after the conversion: the recomputed extrinsic must differ
        pj = sroot / "camera" / "front_camera" / "poses.json"
        keep_p = pj.read_text()
        poses = json.loads(keep_p)
        for e in poses:
            e["position"]["z"] += 0.5
        pj.write_text(json.dumps(poses))
        rc3, txt3 = run(out)
        bad3 = [ln for ln in txt3.splitlines() if ln.startswith("FAIL")]
        n_ok += 1
        print(("PASS" if rc3 != 0 and any("equals the extrinsic recomputed" in b for b in bad3) else "FAIL") + f" a changed extrinsic is detected ({len(bad3)} failing checks)")
        pj.write_text(keep_p)
        if rc3 == 0:
            return 1
        # 3. the dataset's camera stamps moved after the conversion: header.stamp no longer equals the dataset's
        for cdir, _slot in C.CAMERAS:
            tj = sroot / "camera" / cdir / "timestamps.json"
            tj.write_text(json.dumps([float(x) + 0.08 for x in json.loads(tj.read_text())]))
        rc4, txt4 = run(out)
        n_ok += 1
        print(("PASS" if rc4 != 0 and any("header.stamp of every image" in ln for ln in txt4.splitlines() if ln.startswith("FAIL")) else "FAIL") + " a dataset whose camera stamps moved after the conversion is detected")
        if rc4 == 0:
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
