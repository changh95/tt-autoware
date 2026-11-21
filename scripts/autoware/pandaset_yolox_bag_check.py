#!/usr/bin/env python3
"""pandaset_yolox_bag_check.py - verify a YOLOX camera bag written by `pandaset_to_bag.py --track yolox` (Phase 3b). Chip-free, GPU-free, host python.

  python3 scripts/autoware/pandaset_yolox_bag_check.py host "$TTAW_HOME/data/bags/pandaset_019_yolox_front" [--root "$TTAW_DATA/pandaset"] [--json OUT.json]
  python3 scripts/autoware/pandaset_yolox_bag_check.py --selftest

Host python3 with numpy, rosbags and Pillow (NOT -I: they live in the user site); start it from a directory OUTSIDE the dataset tree. Reads the db3
directly (rosbags) and checks, for every camera of the manifest's `camera_topic_map`:
  * metadata: rosbag2 version 8, sqlite3, uncompressed; message counts equal the manifest and the frame count equals the dataset's (all frames at --camera-rate 10)
  * the topic set is exactly {image, [compressed image], camera_info} of the manifest's cameras: no /tf, /tf_static, /clock, can_bus, cloud
  * header.stamp strictly increasing and EQUAL to the dataset's camera stamp (timestamps.json, same sec/nanosec conversion as the converter); the period
    statistics (p50, p99, max in ms) are reported, because the replay cadence is the input of the node's rate criterion
  * storage time = camera stamp + cam_delay (camera storage) and camera_info stored before its image
  * raw Image: bgr8, 1920x1080, step 5760, payload size, offered QoS reliable / volatile / 10; PIXEL-EXACT against the dataset JPEG decoded with Pillow (every frame)
  * CompressedImage (when present): the bytes are the dataset's own JPEG file (equal bytes), format "bgr8; jpeg compressed bgr8", and decoding them gives the raw image
  * camera_info: K, P and the size against intrinsics.json
Exit code 0 only when every check passed. Not a replay test: the TensorRT replay of the same bag (replay_yolox.sh) is the consumer test.
"""
import argparse
import json
import sys
from importlib import util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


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
    import io

    import yaml
    from PIL import Image
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    C = _load("pandaset_to_bag", "pandaset_to_bag.py")
    r = Report()
    bag = Path(a.bag)
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    man = json.loads((bag / "conversion_manifest.json").read_text())
    opt = man["options"]
    seq = a.seq or man["sequence"]
    root = Path(a.root) if a.root else C.default_root()
    r.check(meta["version"] == 8 and meta["storage_identifier"] == "sqlite3" and not meta["compression_format"], "metadata: rosbag2 version 8, sqlite3, uncompressed",
            f"version {meta['version']}, {meta['storage_identifier']}")
    got = {t["topic_metadata"]["name"]: (t["topic_metadata"]["type"], t["message_count"]) for t in meta["topics_with_message_count"]}
    r.check({k: v[1] for k, v in got.items()} == man["message_counts"], "metadata message counts equal the manifest", str({k: v[1] for k, v in got.items()}))
    topic_map = man.get("camera_topic_map", {})
    r.check(man["options"]["track"] == "yolox" and topic_map, "the manifest is a --track yolox conversion with a camera_topic_map", str(opt.get("track")))
    want_topics = set()
    for _slot, (t_raw, t_jpg, t_info) in topic_map.items():
        if opt["image_format"] in ("raw", "both"):
            want_topics.add(t_raw)
        if opt["image_format"] in ("compressed", "both"):
            want_topics.add(t_jpg)
        want_topics.add(t_info)
    r.check(set(got) == want_topics, f"exactly the expected {len(want_topics)} topics (no /tf, /tf_static, /clock, can_bus, cloud)", ", ".join(sorted(got)))
    r.info("duration_s", round(meta["duration"]["nanoseconds"] / 1e9, 4))
    r.info("bag_bytes", sum(p.stat().st_size for p in bag.glob("*.db3")))
    types = {t["topic_metadata"]["name"]: t["topic_metadata"]["type"] for t in meta["topics_with_message_count"]}
    qos = {t["topic_metadata"]["name"]: t["topic_metadata"]["offered_qos_profiles"] for t in meta["topics_with_message_count"]}

    ts = get_typestore(Stores.ROS2_HUMBLE)
    msgs = {}
    with Reader(bag) as rd:
        for conn, t_ns, raw in rd.messages():
            msgs.setdefault(conn.topic, []).append((t_ns, ts.deserialize_cdr(raw, conn.msgtype)))

    def hstamp(m):
        return m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec

    cam_dirs = {slot: cdir for cdir, slot in C.CAMERAS}
    for slot, (t_raw, t_jpg, t_info) in topic_map.items():
        cdir = cam_dirs[slot]
        base = root / seq / "camera" / cdir
        ct = json.loads((base / "timestamps.json").read_text())
        intr = json.loads((base / "intrinsics.json").read_text())
        first, step = opt["camera_first_frame"], opt["camera_step"]
        frames = list(range(first, len(ct), step))
        n = len(frames)
        r.check(n == len(ct) and step == 1 and first == 0, f"{slot}: ALL {len(ct)} dataset frames at 10 Hz (first frame {first}, step {step})", f"{n} key frames")
        info = msgs.get(t_info, [])
        raw = msgs.get(t_raw, []) if t_raw in got else []
        jpg = msgs.get(t_jpg, []) if t_jpg in got else []
        main_list = raw or jpg
        r.check(len(info) == n and len(main_list) == n, f"{slot}: {n} camera_info and {n} images", f"info {len(info)}, raw {len(raw)}, compressed {len(jpg)}")
        stamps = [hstamp(m) for _t, m in main_list]
        want = [C.stamp_ns(ct[f]) for f in frames]
        r.check(stamps == want, f"{slot}: header.stamp of every image = the dataset camera stamp (timestamps.json, the converter's conversion)", f"first {stamps[0]}, last {stamps[-1]}")
        d = np.diff(stamps) / 1e6
        r.check(bool(np.all(d > 0)), f"{slot}: header stamps strictly increasing")
        r.info(f"{slot} stamp period ms (p50 / p99 / max / min)", [round(float(pct(d, 0.5)), 3), round(float(pct(d, 0.99)), 3), round(float(d.max()), 3), round(float(d.min()), 3)])
        delay_ns = int(round(opt["cam_delay_s"] * 1e9))
        stor = [t for t, _m in main_list]
        if opt["camera_storage"] == "camera":
            r.check(all(s == w + delay_ns for s, w in zip(stor, want)), f"{slot}: storage time = camera stamp + {delay_ns / 1e6:g} ms")
        else:
            r.info(f"{slot} storage", "lidar stamp based (not --camera-storage camera)")
        lead = int(round(opt.get("camera_info_lead_s", 0.0) * 1e9))
        r.check(lead > 0 and all(i[0] == m[0] - lead for i, m in zip(info, main_list)) and all(hstamp(i[1]) == hstamp(m[1]) for i, m in zip(info, main_list)),
                f"{slot}: camera_info stored {lead / 1e6:g} ms before its image and carrying its stamp (first delivered message is camera_info)")
        r.check(all(m.header.frame_id == slot for _t, m in main_list + info), f"{slot}: frame_id {slot} on every message")
        K = info[0][1]
        want_k = [intr["fx"], 0.0, intr["cx"], 0.0, intr["fy"], intr["cy"], 0.0, 0.0, 1.0]
        r.check(np.allclose(K.k, want_k) and K.width == C.IMG_W and K.height == C.IMG_H, f"{slot}: camera_info K, size match intrinsics.json")
        if raw:
            lay = all(m.encoding == opt["image_encoding"] and m.width == C.IMG_W and m.height == C.IMG_H and m.step == C.IMG_W * 3 and len(m.data) == C.IMG_W * C.IMG_H * 3
                      and not m.is_bigendian for _t, m in raw)
            r.check(lay, f"{slot}: every raw image {opt['image_encoding']} {C.IMG_W}x{C.IMG_H}, step {C.IMG_W * 3}, payload {C.IMG_W * C.IMG_H * 3} bytes")
            q = qos[t_raw]
            r.check("reliability: 1" in q and "durability: 2" in q and "depth: 10" in q, f"{slot}: raw image offered reliable / volatile / depth 10", " ".join(q.split())[:120])
            r.check(types[t_raw] == "sensor_msgs/msg/Image", f"{slot}: raw image type sensor_msgs/msg/Image")
        bad_px, bad_jpg, bad_dec = [], [], []
        for k, f in enumerate(frames):
            src = (base / f"{f:02d}.jpg").read_bytes()
            with Image.open(io.BytesIO(src)) as im:
                rgb = np.asarray(im.convert("RGB"))
            exp = rgb[:, :, ::-1] if opt["image_encoding"] == "bgr8" else rgb
            if raw:
                if not np.array_equal(np.frombuffer(bytes(raw[k][1].data), np.uint8).reshape(C.IMG_H, C.IMG_W, 3), exp):
                    bad_px.append(f)
            if jpg:
                m = jpg[k][1]
                if bytes(m.data) != src or m.format != C.JPEG_FORMAT:
                    bad_jpg.append(f)
                if raw:
                    with Image.open(io.BytesIO(bytes(m.data))) as im2:
                        if not np.array_equal(np.asarray(im2.convert("RGB"))[:, :, ::-1] if opt["image_encoding"] == "bgr8" else np.asarray(im2.convert("RGB")),
                                              np.frombuffer(bytes(raw[k][1].data), np.uint8).reshape(C.IMG_H, C.IMG_W, 3)):
                            bad_dec.append(f)
        if raw:
            r.check(not bad_px, f"{slot}: every raw image is PIXEL-EXACT against the dataset JPEG decoded with Pillow ({n} frames)", f"differing frames {bad_px[:5]}")
        if jpg:
            r.check(not bad_jpg, f"{slot}: every CompressedImage carries the dataset's JPEG file byte for byte, format '{C.JPEG_FORMAT}' ({n} frames)", f"differing frames {bad_jpg[:5]}")
            if raw:
                r.check(not bad_dec, f"{slot}: decoding the CompressedImage gives the raw image exactly ({n} frames)", f"differing frames {bad_dec[:5]}")
    r.info("failed checks", r.failed)
    if a.json:
        Path(a.json).write_text(json.dumps({"bag": str(bag), "failed": r.failed, "rows": r.rows}, indent=1))
    print(("ALL CHECKS PASSED" if not r.failed else f"{r.failed} CHECK(S) FAILED"))
    return 0 if not r.failed else 1


def selftest():
    """Round trip on a tiny synthetic bag made by the converter's own synthetic sequence: the check passes, then a corrupted copy must fail."""
    import shutil
    import tempfile

    C = _load("pandaset_to_bag", "pandaset_to_bag.py")
    n_ok = 0
    tmp = Path(tempfile.mkdtemp(prefix="yolox_bag_check_selftest_"))
    try:
        seq, _clouds = C._synthetic_sequence(n=6)
        root = tmp / "ds" / "pandaset"
        base = root / "synthetic" / "camera" / "front_camera"
        base.mkdir(parents=True)
        from PIL import Image
        for f in range(6):
            Image.fromarray(np.full((C.IMG_H, C.IMG_W, 3), f, np.uint8)).save(base / f"{f:02d}.jpg", "JPEG", quality=95)
        (base / "timestamps.json").write_text(json.dumps([float(x) for x in seq.cams["front_camera"]["t"]]))
        (base / "intrinsics.json").write_text(json.dumps({"fx": 1970.0, "fy": 1970.0, "cx": 970.0, "cy": 483.3}))
        # the synthetic sequence's images and jpeg callables stand for these files
        cam = seq.cams["front_camera"]
        cam["image"] = lambda frame, _b=base: np.asarray(Image.open(_b / f"{frame:02d}.jpg").convert("RGB"))
        cam["jpeg"] = lambda frame, _b=base: (_b / f"{frame:02d}.jpg").read_bytes()
        out = tmp / "bag"
        C.write_bag(seq, out, C.Opts(track="yolox", cam_first=0, cam_step=1, cam_slots=("CAM_FRONT",), cam_topics="autoware", image_format="both", cam_storage="camera"), log=lambda *_: None)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = host(argparse.Namespace(bag=str(out), seq="synthetic", root=str(root), json=None))
        n_ok += 1
        print(("PASS" if rc == 0 else "FAIL") + " a good synthetic bag passes every check (" + str(buf.getvalue().count("PASS ")) + " checks)")
        if rc != 0:
            print(buf.getvalue())
            return 1
        # replace one JPEG of the dataset by another valid one after the conversion: the byte-for-byte and pixel checks must fail
        Image.fromarray(np.full((C.IMG_H, C.IMG_W, 3), 99, np.uint8)).save(base / "03.jpg", "JPEG", quality=95)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc2 = host(argparse.Namespace(bag=str(out), seq="synthetic", root=str(root), json=None))
        n_ok += 1
        bad = [ln for ln in buf.getvalue().splitlines() if ln.startswith("FAIL")]
        print(("PASS" if rc2 != 0 and bad else "FAIL") + f" a changed source JPEG is detected ({len(bad)} failing checks)")
        if rc2 == 0 or not bad:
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
