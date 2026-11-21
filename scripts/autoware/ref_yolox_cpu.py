#!/usr/bin/env python3
"""ref_yolox_cpu.py - the fp32 CPU reference of the YOLOX model on the frames of a YOLOX camera bag. NO DEVICE, no GPU, no ROS: it runs INSIDE the TT image
(tt-model/yolox-p150:a4a43cce1dfa) with the package's own ``tt_yolox.reference.ReferencePipeline`` (host letterbox, the fp32 torch network, the exact host decode / NMS /
mask, the ROI overlay) and reads the bag's own raw images straight from the .db3 (sqlite3 + a small CDR reader), so the frames are the bytes the TensorRT node received.

  docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal \\
      -v $TTAW_HOME/data/bags/pandaset_019_yolox_front:/ttaw_in:ro -v scripts/autoware:/ttaw_scripts:ro \\
      -v ~/autoware_data/ml_models/tensorrt_yolox:/ttaw_models:ro -v $OUT:/ttaw_out tt-model/yolox-p150:a4a43cce1dfa \\
      /ttaw_scripts/ref_yolox_cpu.py --bag /ttaw_in --numerics clip6 --out /ttaw_out/clip6 [--threads 8] [--max-frames N]
  (never pass --device: the TT chip is not touched; `docker run` without --device cannot open /dev/tenstorrent)

--numerics clip6   Autoware's int8 / clip_value 6 saturation without the quantisation noise = what the chip serves AND what the int8 engine approximates: the FLOOR and the
                   sanity baseline of the Phase 3b criteria (docs/phase3/yolox-design.md 7.2)
--numerics relu    the ONNX as shipped: the NEGATIVE CONTROL only (a numerics-mode mistake would show as a precision of about 0.6 against TensorRT, design B4)
Output: --out/yolox_run.json + masks.npz in the run-file format of compare_yolox.py (frames paired by the bag's header stamps; ROI label = the Autoware label after the node's
class remap; the mask is the published one, i.e. with the ROI overlay, like the node's). The parameters are the node's stock values (score 0.35, NMS 0.7, overlay on, 0.3).
"""
import argparse
import json
import os
import sqlite3
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STOCK_TOPIC = "/sensing/camera/camera0/image_rect_color"


def read_image_cdr(buf):
    """sensor_msgs/msg/Image CDR (little endian, ROS 2 Humble) -> (stamp_ns, frame_id, height, width, encoding, step, data bytes)."""
    if buf[1] != 1:
        raise ValueError("big-endian CDR is not supported")
    base, pos = 4, 4                      # alignment is relative to the start of the stream after the 4-byte encapsulation header

    def align(n):
        nonlocal pos
        pos += (-(pos - base)) % n

    def u32():
        nonlocal pos
        align(4)
        v = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        return v

    sec = struct.unpack_from("<i", buf, 4)[0]
    nsec = struct.unpack_from("<I", buf, 8)[0]
    pos = 12
    n = u32()
    frame_id = bytes(buf[pos:pos + n - 1]).decode("utf-8", "replace") if n else ""
    pos += n
    height, width = u32(), u32()
    n = u32()
    encoding = bytes(buf[pos:pos + n - 1]).decode("utf-8", "replace") if n else ""
    pos += n
    pos += 1                              # is_bigendian (uint8)
    step = u32()
    n = u32()
    data = bytes(buf[pos:pos + n])
    if len(data) != n:
        raise ValueError("truncated image payload")
    return sec * 10 ** 9 + nsec, frame_id, height, width, encoding, step, data


def read_bag_images(bag, topic=STOCK_TOPIC):
    db = [os.path.join(bag, f) for f in sorted(os.listdir(bag)) if f.endswith(".db3")]
    if len(db) != 1:
        raise SystemExit("expected one .db3 in %s, found %d" % (bag, len(db)))
    con = sqlite3.connect("file:%s?mode=ro" % db[0], uri=True)
    row = con.execute("select id, type from topics where name = ?", (topic,)).fetchone()
    if row is None or row[1] != "sensor_msgs/msg/Image":
        raise SystemExit("%s has no sensor_msgs/msg/Image topic %s" % (bag, topic))
    for (data,) in con.execute("select data from messages where topic_id = ? order by timestamp, id", (row[0],)):
        yield read_image_cdr(memoryview(data))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bag", required=True)
    ap.add_argument("--topic", default=STOCK_TOPIC)
    ap.add_argument("--numerics", choices=("clip6", "relu"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-dir", default="/ttaw_models")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    sys.path.insert(0, HERE)
    import compare_yolox as cy
    from tt_yolox.reference.pipeline import ReferencePipeline

    ref = ReferencePipeline(weights_dir=a.weights_dir, numerics=a.numerics, threads=a.threads)
    run = cy.RunData("ref_" + a.numerics, a.bag)
    run.source = "fp32 CPU reference of tt_yolox.reference (numerics %s), frames of %s" % (a.numerics, a.bag)
    t0 = time.time()
    n = 0
    for stamp, frame_id, h, w, enc, step, data in read_bag_images(a.bag, a.topic):
        if enc not in ("bgr8", "rgb8") or step != w * 3 or len(data) != h * w * 3:
            raise SystemExit("frame %d: encoding %s step %d size %d is not a packed bgr8 / rgb8 image" % (n, enc, step, len(data)))
        img = np.frombuffer(data, np.uint8).reshape(h, w, 3)
        rgb = img[:, :, ::-1] if enc == "bgr8" else img
        out, _raw = ref(np.ascontiguousarray(rgb))
        rois = out.extras["rois"]
        fr = cy.Frame(stamp, None, frame_id, [cy.Roi(r["x_offset"], r["y_offset"], r["width"], r["height"], r["autoware_label"], r["score"]) for r in rois])
        mask = np.asarray(out.extras["semseg"].mask, np.uint8)
        fr.mask, fr.mask_stamp, fr.mask_frame_id = mask, stamp, frame_id
        fr.mask_geom = {"height": int(mask.shape[0]), "width": int(mask.shape[1]), "encoding": "mono8", "step": int(mask.shape[1]), "is_bigendian": 0, "data_len": None}
        run.frames.append(fr)
        n += 1
        if n % 10 == 0 or n == 1:
            print("  frame %d (%.1f s elapsed): %d ROIs" % (n, time.time() - t0, len(rois)), flush=True)
        if a.max_frames and n >= a.max_frames:
            break
    cy.write_run_file(run, a.out)
    print("wrote %s/%s: %d frames, %d ROIs, %.1f s (numerics %s, fp32 CPU, no device)" % (a.out, cy.RUN_FILE, n, sum(len(f.rois) for f in run.frames), time.time() - t0, a.numerics))
    return 0


def selftest():
    """CDR reader against a message made by the same layout rules (no tt_yolox needed): run with --selftest on any host python3 with numpy."""
    def cdr_image(sec, nsec, frame_id, h, w, enc, data):
        b = bytearray(b"\x00\x01\x00\x00")
        b += struct.pack("<iI", sec, nsec)
        fid = frame_id.encode() + b"\x00"
        b += struct.pack("<I", len(fid)) + fid
        while (len(b) - 4) % 4:
            b += b"\x00"
        b += struct.pack("<II", h, w)
        e = enc.encode() + b"\x00"
        b += struct.pack("<I", len(e)) + e
        b += b"\x00"                     # is_bigendian (uint8): no padding between a string and a following octet
        while (len(b) - 4) % 4:           # step (uint32) is aligned to 4
            b += b"\x00"
        b += struct.pack("<I", w * 3) + struct.pack("<I", len(data)) + data
        return bytes(b)
    for fid, enc in (("CAM_FRONT", "bgr8"), ("c", "rgb8"), ("", "bgr8"), ("abcdefg", "bgr8")):
        data = bytes(range(2 * 2 * 3))
        got = read_image_cdr(memoryview(cdr_image(1557540817, 250004053, fid, 2, 2, enc, data)))
        assert got == (1557540817 * 10 ** 9 + 250004053, fid, 2, 2, enc, 6, data), got
    print("selftest: the CDR reader reads 4 layouts (frame_id lengths 0 to 9 bytes, both encodings)")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
