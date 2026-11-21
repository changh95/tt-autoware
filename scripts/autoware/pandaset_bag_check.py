#!/usr/bin/env python3
"""pandaset_bag_check.py - verify a bag written by pandaset_to_bag.py. Two modes, both chip-free and GPU-free.

  host  (host python3 with numpy + rosbags, NOT -I, cwd outside the dataset)
    python3 scripts/autoware/pandaset_bag_check.py host "$TTAW_HOME/data/bags/pandaset_019" [--root "$TTAW_DATA/pandaset"] [--cp-frame 40] [--json OUT.json]
    Reads the db3 directly (rosbags): metadata and message counts, stamps (strictly increasing, period), cloud layout of EVERY cloud (PointXYZIRC, step 16,
    intensity range), the tf chain (an identical-stamp world->base_link for every cloud; every cloud moved back to the world frame with the TF returns the
    original PandaSet points), /tf_static and the ego-state topics, and the independent comparison with scripts/tt/make_cp_cloud.py for --cp-frame (that tool
    builds the same frame in the PandaSet pose frame by a different code path). A camera bag additionally: image/camera_info/can_bus counts and stamps,
    pixel-exact image check against the source JPEG, K against intrinsics.json, the camera extrinsics (optical axes in base_link) and a ground-point projection check.
  ros   (inside the Autoware container, ROS sourced; this script starts ros2 bag play itself and subscribes with a tf2 buffer on sim time)
    scripts/autoware/run.sh --no-gpu --rm --name ttaw-p3-conv -e CYCLONEDDS_URI=file:///ttaw_scripts/cyclonedds_ttaw_unicast.xml -e ROS_LOG_DIR=/ttaw_out/ros_log \\
        -v "$PWD/scripts/autoware:/ttaw_scripts:ro" -v "$TTAW_HOME/data/bags:/bags:ro" -v "$OUT:/ttaw_out" -- \\
        python3 /ttaw_scripts/pandaset_bag_check.py ros /bags/pandaset_019 --rate 1.0 --json /ttaw_out/replay_019.json
    Replays the bag at --rate with `ros2 bag play --clock 100 --disable-keyboard-controls`, counts what a subscriber receives (wall-clock arrival rates and
    header-stamp rates per topic, /clock), looks up map->base_link at every cloud stamp (immediately, like a node with a 0 s wait), and with --loop-seconds S
    replays with -l for S seconds to measure the loop seam (clock jumps back, cloud stamps jump back, TF lookups around the seam).
Exit code 0 only when every check passed (host) / the replay ran (ros; read the JSON for the rest).
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from importlib import util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _conv():
    spec = util.spec_from_file_location("pandaset_to_bag", HERE / "pandaset_to_bag.py")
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


# ------------------------------------------------------------------------------------------------------------------------------ host mode
def host(a):
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore
    import yaml

    C = _conv()
    r = Report()
    bag = Path(a.bag)
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    man = json.loads((bag / "conversion_manifest.json").read_text())
    seq = a.seq or man["sequence"]
    opt = man["options"]
    root = Path(a.root) if a.root else C.default_root()
    r.check(meta["version"] == 8 and meta["storage_identifier"] == "sqlite3" and not meta["compression_format"],
            "metadata: rosbag2 version 8, sqlite3, uncompressed", f"version {meta['version']}, {meta['storage_identifier']}")
    got = {t["topic_metadata"]["name"]: (t["topic_metadata"]["type"], t["message_count"]) for t in meta["topics_with_message_count"]}
    r.check({k: v[1] for k, v in got.items()} == man["message_counts"], "metadata message counts equal the manifest", str({k: v[1] for k, v in got.items()}))
    r.info("duration_s", round(meta["duration"]["nanoseconds"] / 1e9, 4))
    r.info("topics", {k: v[0] for k, v in got.items()})
    r.info("bag_bytes", sum(p.stat().st_size for p in bag.glob("*.db3")))

    ts = get_typestore(Stores.ROS2_HUMBLE)
    ts.register(get_types_from_msg(C.KS_MSG, C.KS_TYPE))
    msgs = {}
    with Reader(bag) as rd:
        for conn, t_ns, raw in rd.messages():
            msgs.setdefault(conn.topic, []).append((t_ns, ts.deserialize_cdr(raw, conn.msgtype)))

    def hstamp(m):
        return m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec

    # ---- stamps -------------------------------------------------------------------------------------------------------------
    for topic, lst in msgs.items():
        if topic == C.T_TF_STATIC:
            continue
        if topic == C.T_TF:
            hs = [m.transforms[0].header.stamp.sec * 10 ** 9 + m.transforms[0].header.stamp.nanosec for _t, m in lst]
        elif hasattr(lst[0][1], "header"):
            hs = [hstamp(m) for _t, m in lst]
        else:
            hs = [t for t, _m in lst]                       # /clock: the storage time
        d = np.diff(hs) / 1e9 if len(hs) > 1 else np.array([0.1])
        r.check(bool(np.all(d > 0)), f"{topic}: header stamps strictly increasing", f"n {len(hs)}, period mean {d.mean():.4f} s, min {d.min():.4f}, max {d.max():.4f}")
        st = np.array([t for t, _m in lst])
        r.check(bool(np.all(np.diff(st) >= 0)), f"{topic}: storage times non-decreasing (as written)")

    clouds, tfs = msgs.get(C.T_CLOUD, []), msgs.get(C.T_TF, [])
    tf_by_stamp = {}
    for t_ns, m in tfs:
        tr = m.transforms[0]
        tf_by_stamp[(tr.header.stamp.sec, tr.header.stamp.nanosec)] = (tr, t_ns)
    base = Path(a.root or C.default_root()) / seq

    # ---- static tf ----------------------------------------------------------------------------------------------------------
    statics = {}
    for _t, m in msgs[C.T_TF_STATIC]:
        for tr in m.transforms:
            tt = tr.transform
            statics[(tr.header.frame_id, tr.child_frame_id)] = (np.array([tt.translation.x, tt.translation.y, tt.translation.z]),
                                                                  np.array([tt.rotation.w, tt.rotation.x, tt.rotation.y, tt.rotation.z]))
    r.check(("map", "world") in statics and np.allclose(statics[("map", "world")][1], [1, 0, 0, 0]) and not np.any(statics[("map", "world")][0]), "/tf_static: map -> world is the identity")
    r.check(("base_link", "LIDAR_TOP") in statics, "/tf_static: base_link -> LIDAR_TOP present", f"{statics[('base_link', 'LIDAR_TOP')][0].tolist()} q_wxyz {np.round(statics[('base_link', 'LIDAR_TOP')][1], 4).tolist()}")
    r.info("tf_static frames", sorted(f"{p}->{c}" for p, c in statics))

    # ---- lidar track --------------------------------------------------------------------------------------------------------
    if clouds:
        sens = tuple(opt["lidar_sensors"])
        sensor_arg = "both" if sens == (0, 1) or list(sens) == [0, 1] else str(sens[0])
        lay_ok, steps, inten_lo, inten_hi, npts, nonfinite = True, set(), 255, 0, [], 0
        for _t, m in clouds:
            f = [(x.name, x.offset, x.datatype, x.count) for x in m.fields]
            lay_ok &= (f == [(n, o, d, 1) for n, o, d in C.PC_FIELDS] and m.point_step == 16 and m.height == 1 and m.row_step == 16 * m.width
                       and len(m.data) == 16 * m.width and m.is_dense and not m.is_bigendian and m.header.frame_id == "base_link")
            arr = np.frombuffer(bytes(m.data), C.PC_DTYPE)
            steps.add(m.point_step)
            inten_lo, inten_hi = min(inten_lo, int(arr["intensity"].min())), max(inten_hi, int(arr["intensity"].max()))
            nonfinite += int(np.count_nonzero(~np.isfinite(np.stack([arr["x"], arr["y"], arr["z"]], 1))))
            npts.append(len(arr))
        r.check(lay_ok, f"all {len(clouds)} clouds: PointXYZIRC (x y z f32 @0 4 8, intensity u8 @12, return_type u8 @13, channel u16 @14), point_step 16, height 1, is_dense, frame base_link")
        r.check(nonfinite == 0, "no non-finite coordinate in any cloud")
        r.check(0 <= inten_lo and inten_hi <= 255 and inten_hi > 100, f"intensity stored as uint8 with the raw range", f"min {inten_lo}, max {inten_hi} (not scaled to [0,1])")
        r.info("points per cloud", {"min": min(npts), "max": max(npts), "mean": round(float(np.mean(npts)), 1)})
        miss = [k for k in ((m.header.stamp.sec, m.header.stamp.nanosec) for _t, m in clouds) if k not in tf_by_stamp]
        r.check(not miss, "every cloud stamp has a /tf world->base_link with the identical stamp", f"missing {len(miss)}")
        delay = {t_ns - hstamp(m) for t_ns, m in clouds}
        r.check(delay == {int(round(opt["cloud_delay_s"] * 1e9))}, f"cloud storage time = stamp + {opt['cloud_delay_s']} s for every cloud", str(sorted(delay)[:3]))
        # chain: moved back to the world frame with the bag's own TF, the cloud must equal the PandaSet points
        if (base / "lidar" / "poses.json").is_file():
            pi = C._load_inspect()
            worst, worst_f, nrows = 0.0, -1, 0
            for f, (_t, m) in enumerate(clouds):
                tr, _ = tf_by_stamp[(m.header.stamp.sec, m.header.stamp.nanosec)]
                q = tr.transform.rotation
                Rm = C.quat_to_mat((q.w, q.x, q.y, q.z))
                tv = np.array([tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z])
                arr = np.frombuffer(bytes(m.data), C.PC_DTYPE)
                pb = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
                f64, d = pi.load_cloud(str(base / "lidar" / f"{f:02d}.pkl.gz"))
                xyz_w, inten, _s = C.select_points(f64, d, tuple(sens))
                back = pb @ Rm.T + tv
                if len(xyz_w) != len(back):
                    r.check(False, f"frame {f}: point count {len(back)} vs dataset {len(xyz_w)}")
                    continue
                e = float(np.abs(back - xyz_w).max())
                nrows += len(back)
                if e > worst:
                    worst, worst_f = e, f
                if not np.array_equal(arr["intensity"], inten):
                    r.check(False, f"frame {f}: intensity differs from the dataset")
            r.check(worst < 1e-4, f"all {len(clouds)} clouds moved back to the world frame with the bag's TF equal the PandaSet points", f"{nrows} points, max |error| {worst:.2e} m (frame {worst_f}); float32 ulp at 100 m is 7.6e-6")
            # independent comparison with make_cp_cloud.py (a different code path, pose frame) for one frame
            f = a.cp_frame if 1 <= a.cp_frame < len(clouds) else max(1, len(clouds) // 2)      # a truncated test bag has fewer frames
            outdir = Path(a.tmp) if a.tmp else Path(os.environ.get("TTAW_HOME", str(Path.home() / "ttaw-phase0"))) / "tmp" / "p3_conv_check"
            outdir.mkdir(parents=True, exist_ok=True)
            binp = outdir / f"{seq}_f{f}.bin"
            subprocess.run([sys.executable, str(HERE.parent / "tt" / "make_cp_cloud.py"), "--root", str(root), "--seq", seq, "--frame", str(f),
                            "--sensor", sensor_arg, "--out", str(binp)], check=True, capture_output=True, text=True, cwd=str(outdir))
            mj = json.loads(Path(str(binp) + ".json").read_text())
            n_cur = mj["sweeps"][0]["points_kept"]
            rows = np.fromfile(binp, "<f4").reshape(-1, 4)[:n_cur]                      # the current sweep, x y z (pose frame) + time_lag 0
            mb = np.frombuffer(bytes(clouds[f][1].data), C.PC_DTYPE)
            mine = np.stack([mb["x"], mb["y"], mb["z"]], 1)
            z_off = opt["base_z_offset_m"]
            ref = np.stack([rows[:, 1], -rows[:, 0], rows[:, 2] - np.float32(z_off)], 1)   # pose frame -> base_link: x_b = y, y_b = -x, z_b = z - M
            n_file = mj["sweeps"][0]["points_in_file"]
            r.info(f"make_cp_cloud.py frame {f}", f"{n_cur} current-sweep rows (the file holds {n_file} points over both sensors; sensor selection {sensor_arg}); bag cloud {len(mine)} points")
            if len(mine) == len(ref):
                dd = np.abs(mine - ref)
                r.check(float(dd.max()) < 2e-5, f"frame {f}: bag cloud equals make_cp_cloud.py (pose frame, x_b = y, y_b = -x) row by row",
                        f"max |diff| {dd.max():.2e} m, rows differing by more than 1e-6: {int((dd.max(axis=1) > 1e-6).sum())} of {len(dd)}; the intensity is not in that file")
            else:
                r.check(False, f"frame {f}: row counts differ, bag {len(mine)} vs make_cp_cloud {len(ref)}",
                        "make_cp_cloud.py also drops rows at exactly (0,0,0); the converter only drops non-finite rows")
    # ---- ego state ----------------------------------------------------------------------------------------------------------
    odo, acc = msgs.get(C.T_ODOM, []), msgs.get(C.T_ACCEL, [])
    if odo:
        pe = max(float(np.abs(np.array([m.pose.pose.position.x - tf_by_stamp[(m.header.stamp.sec, m.header.stamp.nanosec)][0].transform.translation.x,
                                        m.pose.pose.position.y - tf_by_stamp[(m.header.stamp.sec, m.header.stamp.nanosec)][0].transform.translation.y,
                                        m.pose.pose.position.z - tf_by_stamp[(m.header.stamp.sec, m.header.stamp.nanosec)][0].transform.translation.z])).max()) for _t, m in odo)
        r.check(pe < 1e-12 and odo[0][1].header.frame_id == "map" and odo[0][1].child_frame_id == "base_link",
                "/localization/kinematic_state: frame map / base_link, pose equals the TF at the same stamp", f"max position difference {pe:.1e}")
        sp = np.array([m.twist.twist.linear.x for _t, m in odo])
        lat = np.array([m.twist.twist.linear.y for _t, m in odo])
        vz = np.array([m.twist.twist.linear.z for _t, m in odo])
        r.info("body-frame twist.linear", {"x mean": round(float(sp.mean()), 3), "x min/max": [round(float(sp.min()), 3), round(float(sp.max()), 3)], "|y| max": round(float(np.abs(lat).max()), 3), "|z| max": round(float(np.abs(vz).max()), 3)})
        r.check(sp.min() > 5 and np.abs(lat).max() < 1.0, "forward speed positive along base_link +x, lateral speed small (the pose-frame rotation is right)")
        if (base / "meta" / "gps.json").is_file():
            g = np.array([e["yvel"] for e in json.loads((base / "meta" / "gps.json").read_text())])[:len(sp)]
            r.info("mean |twist.linear.x - gps yvel| (m/s)", round(float(np.abs(sp - g).mean()), 3))
        r.check(len(acc) == len(odo) and acc[0][1].header.frame_id == "base_link", "/localization/acceleration: same count, frame base_link")
    # ---- camera track -------------------------------------------------------------------------------------------------------
    can = msgs.get(C.T_CAN_BUS, [])
    if can:
        kf = man["camera_key_frames"]
        lidar_t = json.loads((base / "lidar" / "timestamps.json").read_text())
        r.check(len(can) == len(kf) and can[0][1].header.frame_id == "world" and can[0][1].child_frame_id == "base_link", f"/nuscenes/can_bus: {len(kf)} key frames, frame world, child base_link")
        r.check(all(hstamp(m) == C.stamp_ns(lidar_t[f]) for (_t, m), f in zip(can, kf)), "can_bus stamps equal the lidar stamps of the key frames")
        r.info("key frames / rate", f"{kf[:4]}..., {len(kf)} frames, period {np.diff([lidar_t[f] for f in kf]).mean():.3f} s (2 Hz needs 0.5)")
        for cdir, slot in C.CAMERAS:
            imgs, infos = msgs[f"/nuscenes/{slot}/image"], msgs[f"/nuscenes/{slot}/camera_info"]
            ct = json.loads((base / "camera" / cdir / "timestamps.json").read_text())
            intr = json.loads((base / "camera" / cdir / "intrinsics.json").read_text())
            m0 = imgs[0][1]
            ok = (len(imgs) == len(infos) == len(kf) and m0.encoding == opt["image_encoding"] and (m0.width, m0.height, m0.step) == (C.IMG_W, C.IMG_H, 3 * C.IMG_W)
                  and len(m0.data) == 3 * C.IMG_W * C.IMG_H and m0.header.frame_id == slot
                  and all(hstamp(m) == C.stamp_ns(ct[f]) for (_t, m), f in zip(imgs, kf)))
            K = np.array(infos[0][1].k).reshape(3, 3)
            ok_k = (np.allclose(K, [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1]]) and infos[0][1].distortion_model == "plumb_bob"
                    and not np.any(infos[0][1].d) and infos[0][1].header.frame_id == slot)
            r.check(ok and ok_k, f"{slot}: {len(imgs)} images {m0.width}x{m0.height} {m0.encoding}, camera_info K = intrinsics.json, D = 0, camera stamps")
        # pixel-exact: key frame kf[0] of the front camera against the source JPEG
        try:
            from PIL import Image
            with Image.open(base / "camera" / "front_camera" / f"{kf[0]:02d}.jpg") as im:
                rgb = np.asarray(im.convert("RGB"))
            m0 = msgs["/nuscenes/CAM_FRONT/image"][0][1]
            arr = np.frombuffer(bytes(m0.data), np.uint8).reshape(C.IMG_H, C.IMG_W, 3)
            exp = rgb[:, :, ::-1] if opt["image_encoding"] == "bgr8" else rgb
            r.check(np.array_equal(arr, exp) and not np.array_equal(arr, rgb[:, :, ::-1] if opt["image_encoding"] != "bgr8" else rgb),
                    f"CAM_FRONT key frame {kf[0]}: pixels equal the decoded JPEG in {opt['image_encoding']} channel order (and differ from the other order)")
        except ImportError:
            r.info("pixel check", "skipped: Pillow missing")
        # extrinsics and a ground projection check
        for slot in [s for _c, s in C.CAMERAS]:
            t_bc, q_bc = statics[("base_link", slot)]
            ax = C.quat_to_mat(q_bc)[:, 2]
            r.info(f"{slot} optical axis yaw in base_link (deg) / position", f"{math.degrees(math.atan2(ax[1], ax[0])):+.1f} / {np.round(t_bc, 3).tolist()}")
        pi = C._load_inspect()
        f = kf[len(kf) // 2]
        tr, _ = tf_by_stamp[(lambda s: (s[0], s[1]))(C.stamp_parts(lidar_t[f]))]
        q = tr.transform.rotation
        Rm = C.quat_to_mat((q.w, q.x, q.y, q.z))
        tv = np.array([tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z])
        f64, d = pi.load_cloud(str(base / "lidar" / f"{f:02d}.pkl.gz"))
        xyz_w, _i, _s = C.select_points(f64, d, (0,))
        pb = (xyz_w - tv) @ Rm                                                           # base_link
        t_bc, q_bc = statics[("base_link", "CAM_FRONT")]
        Rbc = C.quat_to_mat(q_bc)
        pc = (pb - t_bc) @ Rbc                                                           # camera optical frame
        z_ground = np.percentile(pb[(np.abs(pb[:, 1]) < 1.5) & (pb[:, 0] > 8) & (pb[:, 0] < 30), 2], 10)
        sel = (np.abs(pb[:, 1]) < 1.5) & (pb[:, 0] > 8) & (pb[:, 0] < 40) & (np.abs(pb[:, 2] - z_ground) < 0.25) & (pc[:, 2] > 1)
        K = np.array(msgs["/nuscenes/CAM_FRONT/camera_info"][0][1].k).reshape(3, 3)
        uv = (pc[sel] @ K.T)
        uv = uv[:, :2] / uv[:, 2:3]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < C.IMG_W) & (uv[:, 1] >= 0) & (uv[:, 1] < C.IMG_H)
        below = uv[:, 1] > K[1, 2]
        slope = np.polyfit(1.0 / pc[sel][:, 2], uv[:, 1], 1)
        h_est = slope[0] / K[1, 1]
        r.check(sel.sum() > 200 and inside.mean() > 0.9 and below.mean() > 0.99 and abs(uv[:, 0].mean() - K[0, 2]) < 150,
                f"front camera, frame {f}: {int(sel.sum())} road points 8..40 m ahead project inside the image ({100 * inside.mean():.0f}%), below the horizon ({100 * below.mean():.0f}%), around the principal column",
                f"u mean {uv[:, 0].mean():.0f} (cx {K[0, 2]:.0f}); fitted camera height above the road {h_est:.2f} m vs extrinsic z - road z = {t_bc[2] - z_ground:.2f} m")
    print(f"\n{'ALL CHECKS PASSED' if r.failed == 0 else str(r.failed) + ' CHECK(S) FAILED'} ({sum(1 for x in r.rows if 'ok' in x)} checks)")
    if a.json:
        Path(a.json).write_text(json.dumps({"bag": str(bag), "failed": r.failed, "rows": r.rows}, indent=1, default=str))
    return 1 if r.failed else 0


# ------------------------------------------------------------------------------------------------------------------------------ ros mode
def ros(a):
    import rclpy
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import PointCloud2
    import tf2_ros
    import yaml

    bag = Path(a.bag)
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    topics = [t["topic_metadata"]["name"] for t in meta["topics_with_message_count"]]
    cam_topics = [t for t in topics if t.startswith("/nuscenes/") and t.endswith("/image")]
    play = ["ros2", "bag", "play", str(bag), "--clock", "100", "--disable-keyboard-controls", "--rate", str(a.rate)]
    if a.loop_seconds:
        play.append("-l")
    if a.topics:
        play += ["--topics"] + a.topics

    class V(Node):
        def __init__(self):
            super().__init__("ttaw_p3_bagcheck")
            self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
            self.buf = tf2_ros.Buffer()
            self.lst = tf2_ros.TransformListener(self.buf, self, spin_thread=True)        # TF callbacks must not queue behind 6 MB image callbacks
            self.rec = {}                                      # topic -> list of (wall, header stamp s)
            self.cloud_info = None
            self.tf_ok, self.tf_fail, self.tf_err = 0, 0, []
            self.tf_log = []                                   # (wall, stamp, ok)
            self.clock = []
            self.cam_log = []
            self.back_jumps = []
            sd = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
            self.create_subscription(PointCloud2, "/sensing/lidar/concatenated/pointcloud", self.cb_cloud, sd)
            self.create_subscription(Clock, "/clock", lambda m: self.clock.append((time.monotonic(), m.clock.sec + m.clock.nanosec * 1e-9)),
                                     QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=100))
            from nav_msgs.msg import Odometry
            from geometry_msgs.msg import AccelWithCovarianceStamped
            rel = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)
            self.create_subscription(Odometry, "/localization/kinematic_state", lambda m: self.note("/localization/kinematic_state", m), rel)
            self.create_subscription(AccelWithCovarianceStamped, "/localization/acceleration", lambda m: self.note("/localization/acceleration", m), rel)
            if cam_topics:
                from sensor_msgs.msg import CameraInfo, Image
                from autoware_localization_msgs.msg import KinematicState
                for t in cam_topics:
                    self.create_subscription(Image, t, (lambda m, _t=t: self.note(_t, m)), rel)
                    self.create_subscription(CameraInfo, t.replace("/image", "/camera_info"), (lambda m, _t=t.replace("/image", "/camera_info"): self.note(_t, m)), rel)
                self.create_subscription(KinematicState, "/nuscenes/can_bus", self.cb_can, rel)

        def cb_can(self, m):
            """What the BEVFormer node does at its callback: world->base_link at its own clock (now) and at the image stamp, no waiting."""
            self.note("/nuscenes/can_bus", m)
            now = self.get_clock().now()
            row = {"now_ns": now.nanoseconds, "stamp_s": round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 3), "imm_stamp_ok": True, "imm_now_ok": True}
            for key, tm in (("imm_stamp_ok", Time.from_msg(m.header.stamp)), ("imm_now_ok", now)):
                try:
                    self.buf.lookup_transform("world", "base_link", tm, Duration(seconds=0.0))
                except Exception as e:                             # noqa: BLE001
                    row[key] = False
                    row.setdefault("errors", {})[key] = str(e)[:240]
            self.cam_log.append(row)

        def note(self, topic, m):
            self.rec.setdefault(topic, []).append((time.monotonic(), m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))

        def cb_cloud(self, m):
            now = time.monotonic()
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            lst = self.rec.setdefault("/sensing/lidar/concatenated/pointcloud", [])
            if lst and t < lst[-1][1]:
                self.back_jumps.append({"wall": now, "from": lst[-1][1], "to": t})
            lst.append((now, t))
            if self.cloud_info is None:
                self.cloud_info = {"frame_id": m.header.frame_id, "fields": [(f.name, f.offset, f.datatype, f.count) for f in m.fields], "point_step": m.point_step,
                                   "width": m.width, "height": m.height, "is_dense": m.is_dense, "bytes": len(m.data)}
            try:
                self.buf.lookup_transform("map", m.header.frame_id, Time.from_msg(m.header.stamp), Duration(seconds=0.0))
                self.tf_ok += 1
                self.tf_log.append((now, t, True))
            except Exception as e:                                 # noqa: BLE001 (every tf2 exception counts as a failed lookup)
                self.tf_fail += 1
                self.tf_log.append((now, t, False))
                if len(self.tf_err) < 3:
                    self.tf_err.append(str(e)[:200])

    rclpy.init()
    v = V()
    player = subprocess.Popen(play, stdout=open(os.devnull, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    t_start = time.monotonic()
    deadline = t_start + (a.loop_seconds if a.loop_seconds else 10 * (meta["duration"]["nanoseconds"] / 1e9) / a.rate + 60)
    exited = None
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(v, timeout_sec=0.02)
        if exited is None and player.poll() is not None:
            exited = time.monotonic()
        if exited is not None and time.monotonic() > exited + a.settle:
            break
    try:
        os.killpg(player.pid, signal.SIGINT)
    except ProcessLookupError:
        pass
    try:
        player.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(player.pid, signal.SIGTERM)

    def stats(lst):
        if not lst:
            return {"n": 0}
        w = np.array([x[0] for x in lst])
        h = np.array([x[1] for x in lst])
        dw, dh = np.diff(w), np.diff(h)
        out = {"n": len(lst), "wall_span_s": round(float(w[-1] - w[0]), 3), "header_span_s": round(float(h[-1] - h[0]), 3)}
        if len(lst) > 2:
            fwd = dh > 0
            out.update({"wall_rate_hz": round(float((len(lst) - 1) / (w[-1] - w[0])), 3),
                        "wall_period_ms_mean_p99_max": [round(float(dw.mean() * 1e3), 1), round(float(np.percentile(dw, 99) * 1e3), 1), round(float(dw.max() * 1e3), 1)],
                        "header_period_s_mean_of_forward_steps": round(float(dh[fwd].mean()), 4) if fwd.any() else None,
                        "header_backward_jumps": int((~fwd).sum())})
        return out

    cam_extra = None
    if v.cam_log:
        later_ok = 0
        for row in v.cam_log:
            try:
                v.buf.lookup_transform("world", "base_link", Time(nanoseconds=row["now_ns"]), Duration(seconds=0.0))
                later_ok += 1
            except Exception:                                      # noqa: BLE001
                pass
        static_ok = []
        for fr in ("LIDAR_TOP", "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK"):
            try:
                v.buf.lookup_transform("base_link", fr, Time(), Duration(seconds=0.0))
                static_ok.append(fr)
            except Exception:                                      # noqa: BLE001
                pass
        cam_extra = {"can_bus_callbacks": len(v.cam_log),
                     "world_to_base_link_at_image_stamp_immediately_ok": sum(r["imm_stamp_ok"] for r in v.cam_log),
                     "image_stamp_lookup_failed_at_can_bus_stamps": [(r["stamp_s"], r.get("errors", {}).get("imm_stamp_ok")) for r in v.cam_log if not r["imm_stamp_ok"]],
                     "world_to_base_link_at_node_clock_now_immediately_ok": sum(r["imm_now_ok"] for r in v.cam_log),
                     "world_to_base_link_at_node_clock_now_ok_after_the_replay_(buffer_complete)": later_ok,
                     "static_base_link_to_X_ok": static_ok}
    clk = np.array([x[1] for x in v.clock]) if v.clock else np.array([])
    out = {"bag": str(bag), "player": " ".join(play), "rate": a.rate, "loop_seconds": a.loop_seconds,
           "topics": {t: stats(v.rec.get(t, [])) for t in topics if t not in ("/tf", "/tf_static", "/clock")},
           "cloud_msg": v.cloud_info, "tf_lookup_map_to_base_link_at_cloud_stamp": {"ok": v.tf_ok, "fail": v.tf_fail, "first_errors": v.tf_err},
           "clock": {"n": int(len(clk)), "first": float(clk[0]) if len(clk) else None, "last": float(clk[-1]) if len(clk) else None,
                     "backward_jumps": int((np.diff(clk) < 0).sum()) if len(clk) > 1 else 0,
                     "backward_jump_details": [{"index": int(i), "from": float(clk[i]), "to": float(clk[i + 1]),
                                               "wall_since_first_s": round(v.clock[i + 1][0] - v.clock[0][0], 3)} for i in np.nonzero(np.diff(clk) < 0)[0][:5]],
                     "rate_hz_wall": round(float((len(clk) - 1) / (v.clock[-1][0] - v.clock[0][0])), 1) if len(clk) > 2 else None},
           "cloud_stamp_backward_jumps": v.back_jumps, "camera_track": cam_extra}
    if a.loop_seconds and v.back_jumps:
        # lookups in the first 3 cloud messages after each seam
        seam = []
        for j in v.back_jumps:
            after = [x for x in v.tf_log if x[0] >= j["wall"]][:3]
            seam.append({"jump": [round(j["from"], 3), round(j["to"], 3)], "next_lookups_ok": [x[2] for x in after]})
        out["loop_seam"] = seam
    txt = json.dumps(out, indent=1, default=str)
    print(txt)
    if a.json:
        Path(a.json).write_text(txt)
    rclpy.shutdown()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="mode", required=True)
    h = sp.add_parser("host")
    h.add_argument("bag")
    h.add_argument("--seq", choices=("019", "090"))
    h.add_argument("--root")
    h.add_argument("--cp-frame", type=int, default=40)
    h.add_argument("--tmp", help="scratch directory for the make_cp_cloud.py output (default $TTAW_HOME/tmp/p3_conv_check)")
    h.add_argument("--json")
    rr = sp.add_parser("ros")
    rr.add_argument("bag")
    rr.add_argument("--rate", type=float, default=1.0)
    rr.add_argument("--topics", nargs="+")
    rr.add_argument("--loop-seconds", type=float, default=0.0)
    rr.add_argument("--settle", type=float, default=3.0, help="seconds to keep listening after the player exited")
    rr.add_argument("--json")
    a = ap.parse_args()
    return host(a) if a.mode == "host" else ros(a)


if __name__ == "__main__":
    sys.exit(main())
