#!/usr/bin/env python3
"""ref_bevdet_cpu.py - the fp32 CPU reference of the BEVDet model on the frames of a BEVDet camera bag, fed exactly as the Autoware node feeds its engine. NO DEVICE, no GPU, no ROS:
it runs INSIDE the TT image (tt-model/bevdet-p150:ab6668853281) with the package's own ``tt_bevdet.reference.BEVDetReference`` (host preprocess, the fp32 torch network, the BEVPool, the
8-slot history ring, the exact host decode / Scale-NMS / node filter, the node's twist formula) and reads the bag straight out of the .db3 (sqlite3 + a small CDR reader), so the pixels,
the K and the extrinsics are the ones the node received.

  docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=8 \\
      -v $TTAW_HOME/data/bags/pandaset_019_bevdet:/ttaw_in:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro \\
      -v ~/autoware_data/ml_models/tensorrt_bevdet:/ttaw_models:ro -v $OUT:/ttaw_out tt-model/bevdet-p150:ab6668853281 \\
      /ttaw_scripts/ref_bevdet_cpu.py --bag /ttaw_in --out /ttaw_out/lossless [--transport jpeg:95] [--threads 8] [--max-frames N]
  (never pass --device: the TT chip is not touched; `docker run` without --device cannot open /dev/tenstorrent; this script also refuses to run when /dev/tenstorrent exists)

What "exactly as the node" means (docs/phase3/bevdet-reference.md has the evidence):
  * images: the bag's 1600x900 bgr8 frames, converted to RGB (the node's cvtColor); the node's resize is a no-op on this bag (the script refuses any other size: the quirk of docs/phase3/bevdet-design.md
    4.2 does not apply, D2); K = the FIRST CameraInfo.k of each camera (float32, as the node keeps it), ``calibration.scale_intrinsics = false``; T_ref_from_camera = the static TF base_link <- camera
    frame (the node's lookupTransform(base_link, frame, Time(0)); quaternion as float32).
  * stream: ONE stream per run, a fresh id, ``reset`` never, no ``T_world_from_ego`` (the deployed node has no ego alignment): the package's TemporalState then starts like the node's adjFrame
    (zero ring, flag 1 on every frame, the first frame fuses 8 zero maps, the first save fills all 8 slots: checked against bevdet_vendor 0.2.1 ``bevdet.h``/``bevdet.cpp``).
  * frames: the node publishes N-1 sets of an N-key-frame bag (ApproximateTime holds the newest candidate back): the reference runs the first N-1 (--sets all runs every key frame).
  * score: the run is made with the decode threshold 0.1 and the publication threshold 0.1 (every box the vendor decodes); <out>/s0.2/ holds the same run cut at the node's own 0.2.
--transport lossless      the pixels as they are (the accuracy baseline)
--transport jpeg:Q[:blank|:blank16] what the deployment pass sends: cv2.imencode(.jpg, quality Q) of the 1600x900 BGR frame, decoded like the server does (PIL, tt_bevdet.ttaw.io.decode_image);
                          ``:blank`` zeroes rows 0..315 (the rows the network never reads: first read row 318) before encoding, ``:blank16`` rows 0..303 (a multiple of the 16-row JPEG MCU of 4:2:0, so the
                          decoded pixels of every row the network reads stay bit-identical to the plain JPEG: DCT blocks are coded independently) - the documented tail-fix option, D3: NOT the default
--export-frames           no reference run (no torch, no weights needed): write the request material of the bag to <out>: the six images of every key frame as the NODE would send them (--transport
                          lossless: .npy RGB uint8 HxWx3, jpeg:Q: the bytes of cv2.imencode on the BGR frame, bit-identical to the node's OpenCV 4.5.4 encoder: checked on six PandaSet frames at
                          q90 / 95 / 100 against the Autoware image), frames.json (stamps, file names) and calibration.json (the calibration block of the TT request). bevdet_contract_check.py reads it.
Output: <out>/detections_run.json in the run-file format of compare_detections.py (frames paired by the FRONT camera stamp; label = the Autoware label after the node's class mapping; twist = the node's
formula, in float32), plus <out>/s0.2/detections_run.json and <out>/ref_run_info.json (versions, hashes, wall and CPU time per frame).
"""
import argparse
import hashlib
import json
import os
import sqlite3
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NODE_CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")    # data_params.cams of the node: the order of its slots
IMG_TOPIC = "/nuscenes/%s/image"
INFO_TOPIC = "/nuscenes/%s/camera_info"
TF_TOPIC = "/tf_static"
AW_LABEL_ID = {"UNKNOWN": 0, "CAR": 1, "TRUCK": 2, "BUS": 3, "TRAILER": 4, "MOTORCYCLE": 5, "BICYCLE": 6, "PEDESTRIAN": 7}     # autoware_perception_msgs ObjectClassification
MAX_SET_SPREAD_S = 0.25         # the six stamps of one key frame differ by 81.4 ms in the bags; a pairing that is wider than half the 500 ms period is refused
PINNED_ONNX_SHA256 = "47f156cb63ca97fa1d47b5d46eba648d4bbe71c95a08af14d3d0fdf53d800d77"


# ----------------------------------------------------------------------------------------------------------------- CDR (little endian, ROS 2 Humble)
class Cdr:
    """A cursor over a CDR stream (4-byte encapsulation header, alignment relative to the byte after it)."""

    def __init__(self, buf):
        if buf[1] != 1:
            raise ValueError("big-endian CDR is not supported")
        self.b, self.pos, self.base = memoryview(buf), 4, 4

    def align(self, n):
        self.pos += (-(self.pos - self.base)) % n

    def u8(self):
        v = self.b[self.pos]
        self.pos += 1
        return v

    def u32(self):
        self.align(4)
        v = struct.unpack_from("<I", self.b, self.pos)[0]
        self.pos += 4
        return v

    def i32(self):
        self.align(4)
        v = struct.unpack_from("<i", self.b, self.pos)[0]
        self.pos += 4
        return v

    def f64(self, n=1):
        self.align(8)
        v = struct.unpack_from("<%dd" % n, self.b, self.pos)
        self.pos += 8 * n
        return v

    def string(self):
        n = self.u32()
        s = bytes(self.b[self.pos:self.pos + n - 1]).decode("utf-8", "replace") if n else ""
        self.pos += n
        return s

    def header(self):
        sec, nsec = self.i32(), self.u32()
        return sec * 10 ** 9 + nsec, self.string()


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


def read_camera_info_cdr(buf):
    """sensor_msgs/msg/CameraInfo -> dict(stamp_ns, frame_id, height, width, k (9 doubles), p (12 doubles), d (list))"""
    c = Cdr(buf)
    stamp, fid = c.header()
    h, w = c.u32(), c.u32()
    model = c.string()
    nd = c.u32()
    d = list(c.f64(nd)) if nd else []
    k = c.f64(9)
    r = c.f64(9)
    p = c.f64(12)
    return {"stamp_ns": stamp, "frame_id": fid, "height": h, "width": w, "distortion_model": model, "d": d, "k": list(k), "r": list(r), "p": list(p)}


def read_tf_cdr(buf):
    """tf2_msgs/msg/TFMessage -> [(parent, child, (tx, ty, tz), (qx, qy, qz, qw))]"""
    c = Cdr(buf)
    out = []
    for _ in range(c.u32()):
        _stamp, parent = c.header()
        child = c.string()
        t = c.f64(3)
        q = c.f64(4)
        out.append((parent, child, tuple(t), tuple(q)))
    return out


# ----------------------------------------------------------------------------------------------------------------- the bag
def _db(bag):
    db = [os.path.join(bag, f) for f in sorted(os.listdir(bag)) if f.endswith(".db3")]
    if len(db) != 1:
        raise SystemExit("expected one .db3 in %s, found %d" % (bag, len(db)))
    return sqlite3.connect("file:%s?mode=ro" % db[0], uri=True)


def _messages(con, topic, want_type):
    row = con.execute("select id, type from topics where name = ?", (topic,)).fetchone()
    if row is None or row[1] != want_type:
        raise SystemExit("bag has no %s topic %s" % (want_type, topic))
    for (data,) in con.execute("select data from messages where topic_id = ? order by timestamp, id", (row[0],)):
        yield memoryview(data)


def read_calibration(bag):
    """The node's calibration capture: the FIRST camera_info per camera (K row-major) and the static TF base_link <- the camera frame.
    -> {camera: {"k": 3x3 list, "t": [x, y, z], "q_xyzw": [x, y, z, w], "frame_id", "width", "height"}}"""
    con = _db(bag)
    tf = {}
    for buf in _messages(con, TF_TOPIC, "tf2_msgs/msg/TFMessage"):
        for parent, child, t, q in read_tf_cdr(buf):
            if parent == "base_link":
                tf.setdefault(child, (t, q))
    cal = {}
    for cam in NODE_CAMS:
        info = next(iter(_messages(con, INFO_TOPIC % cam, "sensor_msgs/msg/CameraInfo")), None)
        if info is None:
            raise SystemExit("no camera_info of %s" % cam)
        ci = read_camera_info_cdr(info)
        if ci["frame_id"] not in tf:
            raise SystemExit("no static TF base_link -> %s" % ci["frame_id"])
        t, q = tf[ci["frame_id"]]
        k = ci["k"]
        cal[cam] = {"k": [k[0:3], k[3:6], k[6:9]], "t": list(t), "q_xyzw": list(q), "frame_id": ci["frame_id"], "width": ci["width"], "height": ci["height"]}
    return cal


def read_key_frames(bag, max_frames=None):
    """Yield (front_stamp_ns, {camera: (height, width, encoding, step, data)}, spread_s) per key frame: the n-th image of every camera (the bags store the six images of a key frame together;
    the pairing is checked by the stamp spread)."""
    con = _db(bag)
    its = {cam: _messages(con, IMG_TOPIC % cam, "sensor_msgs/msg/Image") for cam in NODE_CAMS}
    n = 0
    while True:
        got = {}
        for cam in NODE_CAMS:
            buf = next(its[cam], None)
            if buf is None:
                return
            got[cam] = read_image_cdr(buf)
        stamps = [g[0] for g in got.values()]
        spread = (max(stamps) - min(stamps)) / 1e9
        if spread > MAX_SET_SPREAD_S:
            raise SystemExit("key frame %d: the six image stamps span %.3f s: the n-th-image pairing is not valid for this bag" % (n, spread))
        yield got["CAM_FRONT"][0], {cam: g[2:] for cam, g in got.items()}, spread
        n += 1
        if max_frames and n >= max_frames:
            return


def count_key_frames(bag):
    con = _db(bag)
    return min(con.execute("select count(*) from messages where topic_id = (select id from topics where name = ?)", (IMG_TOPIC % c,)).fetchone()[0] for c in NODE_CAMS)


# ----------------------------------------------------------------------------------------------------------------- transports and the request the node would build
def frame_rgb(img_tuple):
    h, w, enc, step, data = img_tuple
    if enc not in ("bgr8", "rgb8") or step != w * 3 or len(data) != h * w * 3:
        raise SystemExit("encoding %s step %d size %d is not a packed bgr8 / rgb8 image" % (enc, step, len(data)))
    if (h, w) != (900, 1600):
        raise SystemExit("image is %dx%d: the node's resize is only a no-op at 1600x900 (this tool does not model the raw-K quirk)" % (w, h))
    a = np.frombuffer(data, np.uint8).reshape(h, w, 3)
    return np.ascontiguousarray(a[:, :, ::-1] if enc == "bgr8" else a)


BLANK_ROWS = {"blank": 316, "blank16": 304}


def parse_transport(spec):
    """'lossless' | 'jpeg:Q' | 'jpeg:Q:blank' | 'jpeg:Q:blank16' -> (kind, quality, rows zeroed before encoding: 0 = none)"""
    parts = spec.split(":")
    if parts[0] == "lossless" and len(parts) == 1:
        return "lossless", None, 0
    if parts[0] == "jpeg" and len(parts) in (2, 3) and parts[1].isdigit() and 1 <= int(parts[1]) <= 100 and (len(parts) == 2 or parts[2] in BLANK_ROWS):
        return "jpeg", int(parts[1]), BLANK_ROWS[parts[2]] if len(parts) == 3 else 0
    raise SystemExit("--transport wants lossless | jpeg:Q | jpeg:Q:blank | jpeg:Q:blank16, got %r" % spec)


def first_read_row(cfg=None):
    """The first row of the 1600x900 image the network reads: round(crop_h / resize_radio) = round(140 / 0.44) = 318 (host/preprocess.py, bevdet-design.md 4.1.1)."""
    return int(round(140 / 0.44)) if cfg is None else int(np.float32(cfg.crop_hw[0]) / cfg.resize + 0.5)


def transport_images(rgb_by_cam, transport):
    """RGB uint8 arrays -> what the request carries: the arrays themselves (lossless) or the JPEG BYTES of the BGR frame (the node's imencode) that the server decodes with PIL."""
    kind, q, blank = transport
    if kind == "lossless":
        return dict(rgb_by_cam), {c: int(a.nbytes) for c, a in rgb_by_cam.items()}
    import cv2
    out, sizes = {}, {}
    for cam, rgb in rgb_by_cam.items():
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        if blank:
            bgr[:blank] = 0
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise SystemExit("cv2.imencode failed")
        out[cam] = enc.tobytes()
        sizes[cam] = len(out[cam])
    return out, sizes


def build_calibration(cal):
    """The calibration block as the TT request carries it (and as ``BEVDetReference.__call__`` takes it): K as float32 (the node keeps floats), quaternion as float32."""
    cams = {}
    for cam, c in cal.items():
        qx, qy, qz, qw = (float(np.float32(v)) for v in c["q_xyzw"])
        cams[cam] = {"intrinsics": [[float(np.float32(v)) for v in row] for row in c["k"]],
                     "T_ref_from_camera": {"translation": [float(np.float32(v)) for v in c["t"]], "rotation_wxyz": [qw, qx, qy, qz]}}
    return {"cameras": cams, "scale_intrinsics": False, "frame_id": "base_link"}


# ----------------------------------------------------------------------------------------------------------------- reference output -> the published-message equivalents
def node_objects(det, cd):
    """BEVDetDetections -> [compare_detections.Obj] equal to what box3DToDetectedObjects publishes: position z = the gravity centre, yaw straight from the head, one classification entry with
    probability 1.0 and the Autoware label, BOUNDING_BOX, has_twist with linear.x = |v| and angular.z = 2 (atan2(vy, vx) - yaw) in float32, everything else default."""
    objs = []
    names = det.autoware_label_names
    f32 = np.float32
    for (x, y, z, l, w, h, yaw), sc, v, aw in zip(det.boxes.tolist(), det.scores.tolist(), det.velocities.tolist(), names):
        vx, vy, r = f32(v[0]), f32(v[1]), f32(yaw)
        lin = float(np.sqrt(vx * vx + vy * vy, dtype=f32))
        ang = float(f32(2.0) * (np.arctan2(vy, vx).astype(f32) - r))
        objs.append(cd.Obj(score=sc, label=AW_LABEL_ID[aw], x=x, y=y, z=z, yaw=yaw, length=l, width=w, height=h, n_cls=1, cls_prob=1.0, shape_type=0, n_foot=0, orient_av=0,
                           has_pos_cov=False, has_twist=True, has_twist_cov=False, lin=(lin, 0.0, 0.0), ang=(0.0, 0.0, ang), cov_nz=False, tcov_nz=False, qnorm=1.0, q_default=False))
    return objs


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def export_frames(a, transport):
    """The request material of the bag (see --export-frames): files <index>_<camera>.jpg|npy, frames.json, calibration.json."""
    os.makedirs(a.out, exist_ok=True)
    cal = read_calibration(a.bag)
    n_key = count_key_frames(a.bag)
    frames = []
    for i, (stamp, imgs, spread) in enumerate(read_key_frames(a.bag, a.max_frames)):
        rgb = {cam: frame_rgb(t) for cam, t in imgs.items()}
        send, sizes = transport_images(rgb, transport)
        files = {}
        for cam in NODE_CAMS:
            if transport[0] == "lossless":
                name = "%03d_%s.npy" % (i, cam)
                np.save(os.path.join(a.out, name), rgb[cam], allow_pickle=False)
                fmt = "npy"
            else:
                name = "%03d_%s.jpg" % (i, cam)
                open(os.path.join(a.out, name), "wb").write(send[cam])
                fmt = "jpeg"
            files[cam] = {"file": name, "format": fmt, "bytes": os.path.getsize(os.path.join(a.out, name))}
        frames.append({"index": i, "stamp_ns": stamp, "images": files, "set_spread_s": round(spread, 4)})
    json.dump({"bag": os.path.basename(os.path.normpath(a.bag)), "transport": a.transport, "key_frames_in_bag": n_key, "node_sets": n_key - 1, "camera_order": list(NODE_CAMS), "frames": frames},
              open(os.path.join(a.out, "frames.json"), "w"), indent=1)
    json.dump(build_calibration(cal), open(os.path.join(a.out, "calibration.json"), "w"), indent=1)
    print("exported %d frames x 6 cameras (%s) and the calibration to %s" % (len(frames), a.transport, a.out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-dir", default="/ttaw_models", help="directory with bevdet_one_lt_d.onnx (or the file)")
    ap.add_argument("--transport", default="lossless", help="lossless | jpeg:Q | jpeg:Q:blank")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--sets", choices=("node", "all"), default="node", help="node: the N-1 sets the node publishes (default); all: every key frame")
    ap.add_argument("--stream-id", default=None)
    ap.add_argument("--decode-threshold", type=float, default=0.1)
    ap.add_argument("--label", default=None)
    ap.add_argument("--export-frames", action="store_true", help="write the request material (images as the node sends them, frames.json, calibration.json) instead of running the reference")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    transport = parse_transport(a.transport)
    if a.export_frames:
        return export_frames(a, transport)
    if os.path.exists("/dev/tenstorrent"):
        raise SystemExit("/dev/tenstorrent is visible: this tool must run with NO device (docker run without --device)")
    sys.path.insert(0, HERE)
    import compare_detections as cd
    from tt_bevdet.reference.pipeline import BEVDetReference
    from tt_bevdet.reference.weights import ONNX_SHA256, find_onnx
    import torch

    onnx = find_onnx(a.weights_dir)
    if onnx is None:
        raise SystemExit("no bevdet_one_lt_d.onnx in %s" % a.weights_dir)
    sha = file_sha256(str(onnx))
    if sha != ONNX_SHA256 or sha != PINNED_ONNX_SHA256:
        raise SystemExit("onnx sha256 %s is not the pinned %s" % (sha, ONNX_SHA256))
    cal = read_calibration(a.bag)
    calibration = build_calibration(cal)
    n_key = count_key_frames(a.bag)
    n_run = n_key if a.sets == "all" else n_key - 1
    if a.max_frames:
        n_run = min(n_run, a.max_frames)
    t_load = time.time()
    ref = BEVDetReference(str(onnx), threads=a.threads)
    t_load = time.time() - t_load
    label = a.label or ("ref_" + a.transport.replace(":", "_"))
    stream = {"id": a.stream_id or "ttaw-ref-%s-%d" % (os.path.basename(os.path.normpath(a.bag)), int(time.time() * 1000))}       # fresh id, no reset, no ego pose
    run = cd.RunData(label, a.bag)
    run.type_str = "autoware_perception_msgs/msg/DetectedObjects"
    run.source = "fp32 CPU reference of tt_bevdet.reference (BEVDetReference), frames of %s, transport %s, stream %s (fresh, no reset, no ego pose)" % (a.bag, a.transport, stream["id"])
    rows = []
    t0 = time.time()
    for i, (stamp, imgs, spread) in enumerate(read_key_frames(a.bag, n_run)):
        rgb = {cam: frame_rgb(t) for cam, t in imgs.items()}
        send, sizes = transport_images(rgb, transport)
        images = [{"camera": cam, "image": send[cam]} for cam in NODE_CAMS]
        w0, c0 = time.perf_counter(), time.process_time()
        det = ref(images=images, calibration=calibration, stream=stream, score_threshold=a.decode_threshold, decode_score_threshold=a.decode_threshold)
        wall, cpu = time.perf_counter() - w0, time.process_time() - c0
        objs = node_objects(det, cd)
        run.frames.append(cd.Frame(stamp, None, "base_link", objs))
        rows.append({"frame": i, "stamp_ns": stamp, "objects": len(objs), "objects_ge0.2": sum(1 for o in objs if o.score >= 0.2), "wall_s": round(wall, 3), "cpu_s": round(cpu, 3), "stream": det.meta.get("stream", {}).get("frame"),
                     "flag": det.meta.get("stream", {}).get("flag"), "bytes_total": sum(sizes.values()), "set_spread_s": round(spread, 4)})
        print("  frame %d/%d: %d objects (%d >= 0.2), %.1f s wall, %.1f s cpu" % (i + 1, n_run, len(objs), rows[-1]["objects_ge0.2"], wall, cpu), flush=True)
    meta = {"tool": "ref_bevdet_cpu.py", "transport": a.transport, "stream_id": stream["id"], "sets": a.sets, "key_frames_in_bag": n_key, "frames_run": len(run.frames), "decode_threshold": a.decode_threshold,
            "threads": a.threads, "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "onnx_sha256": sha, "image_tag": os.environ.get("TTAW_IMAGE_TAG"),
            "device_nodes_visible": [p for p in os.listdir("/dev") if p.startswith(("tenstorrent", "nvidia"))], "model_load_s": round(t_load, 2), "total_wall_s": round(time.time() - t0, 2),
            "total_cpu_s": round(sum(r["cpu_s"] for r in rows), 2), "calibration": {c: {"k": v["k"], "t": v["t"], "q_xyzw": v["q_xyzw"], "frame_id": v["frame_id"]} for c, v in cal.items()}, "frames": rows}
    cd.write_run_file(run, a.out, meta=meta)
    cut = cd.RunData(label + "_ge0.2", a.bag)
    cut.type_str, cut.source = run.type_str, run.source + " (cut at the node's score threshold 0.2)"
    cut.frames = [cd.Frame(f.stamp, None, f.frame_id, [o for o in f.objs if o.score >= 0.2]) for f in run.frames]
    cd.write_run_file(cut, os.path.join(a.out, "s0.2"), meta=dict(meta, cut_at=0.2))
    json.dump(meta, open(os.path.join(a.out, "ref_run_info.json"), "w"), indent=1)
    print("wrote %s: %d frames, %d objects (%d >= 0.2), %.1f s wall, %.1f s cpu (transport %s, fp32 CPU, no device)" % (
        a.out, len(run.frames), sum(len(f.objs) for f in run.frames), sum(r["objects_ge0.2"] for r in rows), meta["total_wall_s"], meta["total_cpu_s"], a.transport))
    return 0


# ----------------------------------------------------------------------------------------------------------------- self-test (no tt_bevdet, no torch)
def _enc_header(b, stamp_sec, stamp_nsec, frame_id):
    b += struct.pack("<iI", stamp_sec, stamp_nsec)
    s = frame_id.encode() + b"\x00"
    b += struct.pack("<I", len(s)) + s


def _align(b, n):
    while (len(b) - 4) % n:
        b += b"\x00"


def selftest():
    """The CDR readers against messages built by the layout rules (frame_id lengths 0 to 9 so every alignment case occurs)."""
    ok = True
    for fid in ("", "a", "CAM_FRONT", "CAM_BACK_RIGHT", "abcdefg"):
        b = bytearray(b"\x00\x01\x00\x00")
        _enc_header(b, 1557540817, 250004053, fid)
        _align(b, 4)
        b += struct.pack("<II", 900, 1600)
        enc = b"bgr8\x00"
        b += struct.pack("<I", len(enc)) + enc
        b += b"\x00"
        _align(b, 4)
        data = bytes(range(12))
        b += struct.pack("<II", 4800, len(data)) + data
        got = read_image_cdr(bytes(b))
        ok &= got == (1557540817 * 10 ** 9 + 250004053, fid, 900, 1600, "bgr8", 4800, data)
        # CameraInfo
        k = [1641.678, 0.0, 808.334, 0.0, 1641.674, 402.749, 0.0, 0.0, 1.0]
        p = [1641.678, 0.0, 808.334, 0.0, 0.0, 1641.674, 402.749, 0.0, 0.0, 0.0, 1.0, 0.0]
        b = bytearray(b"\x00\x01\x00\x00")
        _enc_header(b, 5, 6, fid)
        _align(b, 4)
        b += struct.pack("<II", 900, 1600)
        m = b"plumb_bob\x00"
        b += struct.pack("<I", len(m)) + m
        _align(b, 4)
        b += struct.pack("<I", 0)                                 # d: empty sequence
        _align(b, 8)
        b += struct.pack("<9d", *k) + struct.pack("<9d", *([1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0])) + struct.pack("<12d", *p)
        b += struct.pack("<II", 1, 1) + struct.pack("<IIIIB", 0, 0, 0, 0, 0)
        ci = read_camera_info_cdr(bytes(b))
        ok &= ci["frame_id"] == fid and ci["k"] == k and ci["p"] == p and ci["width"] == 1600 and ci["height"] == 900 and ci["d"] == []
        # TFMessage with two transforms
        b = bytearray(b"\x00\x01\x00\x00")
        b += struct.pack("<I", 2)
        for child, t, q in (("CAM_FRONT", (0.8552, 0.0017, 1.8157), (-0.5, 0.5, -0.5, 0.5)), ("CAM_BACK", (-0.1, 0.2, 1.7), (0.0, 0.0, 1.0, 0.0))):
            _align(b, 4)
            _enc_header(b, 0, 0, "base_link")
            _align(b, 4)
            s = child.encode() + b"\x00"
            b += struct.pack("<I", len(s)) + s
            _align(b, 8)
            b += struct.pack("<3d", *t) + struct.pack("<4d", *q)
        tf = read_tf_cdr(bytes(b))
        ok &= tf == [("base_link", "CAM_FRONT", (0.8552, 0.0017, 1.8157), (-0.5, 0.5, -0.5, 0.5)), ("base_link", "CAM_BACK", (-0.1, 0.2, 1.7), (0.0, 0.0, 1.0, 0.0))]
    print("%s selftest: the CDR readers (Image, CameraInfo, TFMessage) over 5 frame_id lengths" % ("PASS" if ok else "FAIL"))
    t = [parse_transport(s) for s in ("lossless", "jpeg:95", "jpeg:90:blank", "jpeg:95:blank16")]
    ok &= t == [("lossless", None, 0), ("jpeg", 95, 0), ("jpeg", 90, 316), ("jpeg", 95, 304)] and first_read_row() == 318 and BLANK_ROWS["blank"] == first_read_row() - 2
    cal = build_calibration({"CAM_FRONT": {"k": [[1.0, 0, 2.0], [0, 3.0, 4.0], [0, 0, 1.0]], "t": [1, 2, 3], "q_xyzw": [0, 0, 0, 1]}})
    ok &= cal["scale_intrinsics"] is False and cal["cameras"]["CAM_FRONT"]["T_ref_from_camera"]["rotation_wxyz"] == [1.0, 0.0, 0.0, 0.0]
    print("%s selftest: transport parser, first read row 318, calibration block (scale_intrinsics false, wxyz order)" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
