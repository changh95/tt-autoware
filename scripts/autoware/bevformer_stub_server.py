#!/usr/bin/env python3
"""bevformer_stub_server.py - the REAL server application of changh95/bevformer-p150 (tt_bevformer.server.app: FastAPI + pydantic, the request validation, the size limits, the error
contract, the reply encoders, the calibration and image decoders of the package) with a stand-in for the model instead of the device: NO CHIP, no weights, no --device. The package's host
tests use the same idea (tt_bevformer/tests/stubs.py StubModel, tests/test_*_host.py).

  docker run -d --name ttaw-p3d-fakeapp --network ttaw --entrypoint python3 -e PYTHONPATH=/opt/tt-metal \\
      -v $PWD/scripts/autoware:/ttaw_scripts:ro tt-model/bevformer-p150:1d6a797b9128 \\
      /ttaw_scripts/bevformer_stub_server.py [--port 20000] [--delay-ms D] [--first-delay-ms D]
  (bevformer_node_plumbing.sh does exactly that: the TT image of the package is already pulled and holds the code at /opt/tt-metal/tt_bevformer, numpy, PIL, numba, fastapi, uvicorn)

What it is: the wire contract of the real server, checked by the real code (pydantic extra="forbid", io.load_cameras, host.inputs.prepare_request, BEVFormer.validate_params, the 400 /
422 / 503 contract, the JSON encoders of Detections3D) AND the real per-calibration geometry check (host.geometry.point_sampling + sca_tables: a calibration whose cameras see more than
6,144 BEV cells is refused with HTTP 400 `calibration not supported: ...`, exactly as BEVFormer._geometry_for does). What it is NOT: a model. The boxes are up to three synthetic ones derived
from the images and the calibration (the package's own StubModel recipe), with a raw angle `rot` and a decoder `query` made up per box, so the reply has the real shape but no accuracy
statement can be made from it. The stream bookkeeping mirrors BEVFormer._prepare_stream (the host half of the real model: a TemporalState per stream id, at most 4 ids with least-recently-used
eviction, `fresh` on a new id, `stream.reset`, a timestamp that goes back or jumps by more than 2 s) and the real `meta.stream {id, fresh, use_prev_bev}`; it is NOT the device banks. The
timings are the host stages of the real app plus the delays asked for here (--delay-ms emulates device time inside the model lock, --first-delay-ms the one-off cost of the first request).
--record DIR writes, per request, what the real host code computed from it (lidar2img, can_bus after the temporal step, use_prev_bev, fresh, stream id) as JSON: the parity check of the node
(`tt.parity_dump_dir`) compares them with the stock host path, and they show the stream ids and the `fresh` flags the real host code saw (the real BEVFormer `/info` does
not list the streams, so this is the only server-side evidence of the stream bookkeeping).
"""
import argparse
import json
import math
import os
import sys
import threading
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--delay-ms", type=float, default=0.0, help="sleep inside every model call (device time emulation)")
    ap.add_argument("--first-delay-ms", type=float, default=0.0, help="extra sleep in the first model call (the first-request cost of a real server)")
    ap.add_argument("--model", choices=("stub", "reference"), default="stub",
                    help="stub: synthetic boxes (no weights). reference: the package's fp32 CPU reference network (tt_bevformer.reference.BEVFormerReference, weights from --weights or the "
                         "HF cache), about 10 s per frame on 16 threads: REAL boxes without any chip (HEAVY: respect the HOLD_HEAVY file; replay at 0.04x with a deadline of 60 s)")
    ap.add_argument("--weights", default="", help="reference: the .safetensors file (default: the newest snapshot of changh95/bevformer-small-weights under /hf/hub)")
    ap.add_argument("--sca-capacity", type=int, default=0, help="DIAGNOSIS ONLY: a larger SCA capacity than the real server's 6,144 BEV cells per camera, so that frames the real server would refuse (HTTP 400) are let through "
                    "and their cell counts can be read from the record; 0 = the real capacity (the default, and the only value a verdict may use)")
    ap.add_argument("--record", default="", help="directory: one JSON file per request with the host values the real code computed (lidar2img, can_bus, use_prev_bev, fresh, stream)")
    a = ap.parse_args()
    import collections

    import numpy as np
    from tt_bevformer.api import BEVFormer, Output
    from tt_bevformer.host import geometry as hgeo
    from tt_bevformer.host import postprocess as hpost
    from tt_bevformer.host import temporal as htmp
    from tt_bevformer.host.inputs import prepare_request
    from tt_bevformer.reference.config import CLASS_NAMES
    from tt_bevformer.server.app import app
    from tt_bevformer.tests.stubs import StubModel
    from tt_bevformer.ttaw import io as tio

    ref = None
    if a.model == "reference":
        import glob

        from tt_bevformer.reference.pipeline import BEVFormerReference

        wp = a.weights or (sorted(glob.glob("/hf/hub/models--changh95--bevformer-small-weights/snapshots/*/bevformer_small_epoch_24.safetensors")) or [""])[-1]
        if not wp or not os.path.exists(wp):
            sys.exit("bevformer_stub_server.py --model reference: no weights file (--weights, or mount the HF cache at /hf)")
        print("loading the fp32 reference from %s" % wp, flush=True)
        ref = BEVFormerReference(wp)
    max_streams = 4        # BEVFORMER_MAX_STREAMS
    max_gap_s = 2.0        # BEVFORMER_MAX_GAP_S
    state = {"n": 0}
    lock = threading.Lock()
    streams = collections.OrderedDict()    # stream id -> {"temporal": TemporalState, "ts": last timestamp}
    if a.record:
        os.makedirs(a.record, exist_ok=True)

    def wrap_pi(x):
        r = math.fmod(x + math.pi, 2 * math.pi)
        if r < 0:
            r += 2 * math.pi
        r -= math.pi
        return math.pi if r == -math.pi else r

    class StubBEVFormer(StubModel):
        def __call__(self, points=None, *, images=None, calibration=None, stream=None, ego=None, **params):
            with lock:
                state["n"] += 1
                first = state["n"] == 1
            if points is not None:
                raise tio.InputError("this model takes six camera images, not a point cloud")
            p = BEVFormer.validate_params(params)
            frame = prepare_request(images, calibration, stream, ego)            # the real decode + calibration + can_bus of the package
            try:
                _, valid = hgeo.point_sampling(frame.lidar2img)                  # the real per-calibration geometry (BEVFormer._geometry_for)
                v_ = np.asarray(valid, bool)
                cells = (v_.any(-1) if v_.ndim == 3 else v_).sum(1)               # BEV cells each camera sees (the SCA capacity is 6,144 per camera)
                hgeo.sca_tables(valid, capacity=a.sca_capacity) if a.sca_capacity else hgeo.sca_tables(valid)
            except hgeo.SCAOverflow as e:
                raise tio.InputError("calibration not supported: %s" % e) from None
            st = dict(stream or {})
            sid = str(st.get("id", "default"))
            reset = st.get("reset", False)
            if not isinstance(reset, bool):
                raise tio.InputError("stream.reset must be a boolean")
            ts = st.get("timestamp_s")
            if ts is not None:
                try:
                    ts = float(ts)
                except (TypeError, ValueError):
                    raise tio.InputError("stream.timestamp_s must be a number") from None
            if a.delay_ms or (first and a.first_delay_ms):
                time.sleep((a.delay_ms + (a.first_delay_ms if first else 0.0)) / 1e3)
            with lock:
                fresh = bool(reset) or sid not in streams
                if sid not in streams:
                    streams[sid] = {"temporal": htmp.TemporalState(), "ts": None}
                    while len(streams) > max_streams:
                        streams.popitem(last=False)
                streams.move_to_end(sid)
                entry = streams[sid]
                if not fresh and ts is not None and entry["ts"] is not None and (ts < entry["ts"] or ts - entry["ts"] > max_gap_s):
                    fresh = True
                if ts is not None:
                    entry["ts"] = ts
                if ref is None:
                    can_bus, use = entry["temporal"].step(frame.can_bus_abs, reset=fresh)
                else:
                    # the REAL network on the CPU: the reference steps the temporal state itself (can_bus, use_prev_bev) and keeps the previous bev_embed per stream
                    ref.temporal, ref.prev_bev = entry["temporal"], entry.get("prev_bev")
                    res = ref.step(frame, reset=fresh, workers=4)
                    entry["prev_bev"] = ref.prev_bev
                    can_bus, use = res.inputs["can_bus"], res.inputs["use_prev_bev"]
            if ref is not None:
                dets = hpost.decode(res.outputs_classes, res.outputs_coords, score_threshold=p["score_threshold"], max_num=p["max_num"])
                out = hpost.to_output(dets, model=BEVFormer.MODEL_NAME, physical=p["physical_boxes"], timing_ms={"device": 1.0})
                out.meta["stream"] = {"id": sid, "fresh": bool(fresh), "use_prev_bev": float(np.asarray(use).reshape(-1)[0])}
                if a.record:
                    rec = {"stream": sid, "fresh": bool(fresh), "use_prev_bev": float(np.asarray(use).reshape(-1)[0]), "can_bus": [float(v) for v in can_bus],
                           "lidar2img": [float(v) for v in np.asarray(frame.lidar2img, np.float32).reshape(-1)], "n": state["n"]}
                    with open(os.path.join(a.record, "request_%05d.json" % state["n"]), "w") as fh:
                        json.dump(rec, fh)
                return out
            n = 3
            boxes = np.zeros((n, 7), np.float32)
            boxes[:, 0] = [float(im.mean()) / 10.0 for im in frame.images_bgr[:n]]    # x from the brightness of F, FR, FL
            boxes[:, 1] = frame.lidar2img[0, :n, 2, 3]                                 # y from the calibration
            boxes[:, 3:6] = (1.9, 4.5, 1.6)                                            # size [w, l, h]
            rot = 0.3 + 0.7 * np.arange(n)
            boxes[:, 6] = [wrap_pi(-r + math.pi) for r in rot]                         # the yaw of the node's message: -rot + pi
            scores = np.linspace(0.9, 0.5, n)
            keep = scores >= p["score_threshold"]
            keep &= np.arange(n) < p["max_num"]
            labels = (np.arange(n) % len(BEVFormer.LABELS))[keep]
            out = Output(boxes[keep], scores[keep], labels, velocities=np.zeros((int(keep.sum()), 2), np.float32), labels=BEVFormer.LABELS, model=BEVFormer.MODEL_NAME,
                         frame_id="LIDAR_TOP", timing_ms={"device": 1.0},
                         meta={"class_names": list(CLASS_NAMES), "box_convention": "autoware",
                               "rot": [round(float(r), 5) for r in rot[keep]], "query": [int(q) for q in (np.arange(n) * 37 % 900)[keep]],
                               "stream": {"id": sid, "fresh": bool(fresh), "use_prev_bev": float(np.asarray(use).reshape(-1)[0])}})
            if a.record:
                rec = {"stream": sid, "fresh": bool(fresh), "use_prev_bev": float(np.asarray(use).reshape(-1)[0]), "can_bus": [float(v) for v in can_bus],
                       "lidar2img": [float(v) for v in np.asarray(frame.lidar2img, np.float32).reshape(-1)], "n": state["n"], "sca_cells_per_camera": [int(v) for v in cells]}
                with open(os.path.join(a.record, "request_%05d.json" % state["n"]), "w") as fh:
                    json.dump(rec, fh)
            return out

    app.state.ttaw.model_factory = StubBEVFormer
    import uvicorn

    print("bevformer stub server (real tt_bevformer.server.app + a host-only stand-in for the model, no device) on %s:%d" % (a.host, a.port), flush=True)
    uvicorn.run(app, host=a.host, port=a.port, lifespan="on", log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
