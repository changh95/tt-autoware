#!/usr/bin/env python3
"""bevdet_contract_server.py - the REAL server application of tt-model/bevdet-p150 (tt_bevdet.server.app: FastAPI + pydantic with extra=forbid, the request decoding, the size limits, the error
contract 400 / 422 / 503 / 500, the reply encoders) with a model that needs NO CHIP and no device: the rehearsal server of bevdet_contract_check.py (Phase 3c, docs/phase3/bevdet-reference.md).

  docker run -d --name ttaw-p3c-contract --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -p 127.0.0.1:20011:20000 -v $PWD/scripts/autoware:/ttaw_scripts:ro \\
      [-v ~/autoware_data/ml_models/tensorrt_bevdet:/ttaw_models:ro] tt-model/bevdet-p150:ab6668853281 /ttaw_scripts/bevdet_contract_server.py --model stub|reference [--delay-ms D] [--first-delay-ms D]
  (no --device, never; bevdet_contract_check.sh --rehearse does exactly this, on host port 20011: port 20000 belongs to the chip's tenant)

--model stub        the package authors' own tt_bevdet.tests.stubs.StubModel (decodes the six cameras and the calibration with the real host code, three boxes derived from the crop and the calibration),
                    plus a stream emulation of ours (the package's stub has none): meta.stream {id, frame, flag}, reset, an LRU of BEVDET_MAX_STREAMS = 4 ids, /info streams. Fast (no torch network).
--model reference   the package's own fp32 CPU reference (tt_bevdet.reference.BEVDetReference) behind the same model interface: REAL detections from the real network and the real temporal state
                    (the package's TemporalState ring: zero history on a fresh id, flag 0 after reset), about 1 s per request; the stream table (LRU of 4) is emulated around it. Needs the ONNX
                    (--weights-dir, default /ttaw_models). This is the closest chip-free stand-in of the served model: every numerical check of the contract check runs on it.
What it is NOT: the chip. No dispatch, no trace, no bf16 activations, no device timing: /info says dispatch "cpu-stub" and grid "none", the timings are the host stages of the real app plus --delay-ms.
"""
import argparse
import collections
import sys
import threading
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--model", choices=("stub", "reference"), default="stub")
    ap.add_argument("--weights-dir", default="/ttaw_models")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--delay-ms", type=float, default=0.0, help="sleep inside every model call (device time emulation)")
    ap.add_argument("--first-delay-ms", type=float, default=0.0, help="extra sleep in the first model call of the process")
    ap.add_argument("--max-streams", type=int, default=4)
    ap.add_argument("--mutate", default="", help="NEGATIVE CONTROLS of the contract check (comma list): frame0 (the frame counter never advances), noreset (reset keeps flag 1), noevict (no LRU eviction), "
                    "labels (a wrong autoware_labels in meta), wrongmodel (model name), sortscore (detections in ascending score order)")
    a = ap.parse_args()
    from tt_bevdet.api import BEVDet
    from tt_bevdet.server.app import app
    from tt_bevdet.tests.stubs import StubModel

    state = {"n": 0}
    lock = threading.Lock()
    streams = collections.OrderedDict()          # id -> frames seen (LRU, least recently used first)
    mut = {m for m in a.mutate.split(",") if m}

    def stream_step(stream):
        """The server's stream table: a new id starts at frame 0 with flag 1, reset: flag 0 on that frame; a fifth id evicts the least recently used one. -> (id, frame, flag, evicted ids)"""
        s = dict(stream or {})
        sid = str(s.get("id", "default"))
        evicted = []
        frame = streams.pop(sid, 0)
        flag = 1 if ("noreset" in mut or not s.get("reset")) else 0
        streams[sid] = 0 if "frame0" in mut else frame + 1
        while len(streams) > (10 ** 6 if "noevict" in mut else a.max_streams):
            evicted.append(streams.popitem(last=False)[0])
        return sid, frame, flag, evicted

    def pause():
        with lock:
            state["n"] += 1
            first = state["n"] == 1
        if a.delay_ms or (first and a.first_delay_ms):
            time.sleep((a.delay_ms + (a.first_delay_ms if first else 0.0)) / 1e3)

    CPU_DEVICE = {"dispatch": "cpu-stub", "dispatch_requested": "cpu-stub", "fallback": None, "grid": "none", "grid_x": 0, "grid_y": 0, "cores": 0, "arch": "none", "eth_patch": False,
                  "device_id": -1, "num_command_queues": 0}

    def mutate_out(out):
        if "labels" in mut:
            out.meta["autoware_labels"] = list(reversed(BEVDet.AUTOWARE_LABELS))
        if "wrongmodel" in mut:
            out.model = "bevdet-p151"
        if "sortscore" in mut and len(out.scores) > 1:
            out.scores = out.scores[::-1].copy()
            out.boxes, out.label_ids = out.boxes[::-1].copy(), out.label_ids[::-1].copy()
            if out.velocities is not None:
                out.velocities = out.velocities[::-1].copy()
            out.__dict__["_ttaw_unsorted"] = True
        return out

    class StreamStub(StubModel):
        device_info = CPU_DEVICE

        def __call__(self, points=None, *, images=None, calibration=None, stream=None, **params):
            pause()
            out = super().__call__(points, images=images, calibration=calibration, stream=stream, **params)
            sid, frame, flag, _ev = stream_step(stream)
            out.meta = dict(out.meta or {})
            out.meta["stream"] = {"id": sid, "frame": frame, "flag": flag}
            # the package's StubModel puts only class_names into meta; the real model also reports the Autoware labels and the threshold (SERVING.md 3.2): added so the reply contract is the real one
            out.meta.setdefault("autoware_labels", list(BEVDet.AUTOWARE_LABELS))
            out.meta.setdefault("score_threshold", BEVDet.validate_params(params)["score_threshold"])
            return mutate_out(out)

        def extra_info(self):
            return {"streams": {"max_streams": a.max_streams, "history_stride": 1, "policy": "lru (emulated by bevdet_contract_server.py)", "ids": list(streams)},
                    "knobs": {"emulation": "stub"}}

    class ReferenceModel(StubModel):
        device_info = CPU_DEVICE

        def __init__(self, cfg=None):
            super().__init__(cfg)
            import torch
            from tt_bevdet.reference.pipeline import BEVDetReference
            from tt_bevdet.reference.weights import find_onnx

            torch.set_num_threads(a.threads)
            onnx = find_onnx(a.weights_dir)
            if onnx is None:
                raise RuntimeError("no bevdet_one_lt_d.onnx in %s" % a.weights_dir)
            self.ref = BEVDetReference(str(onnx), threads=a.threads)

        def __call__(self, points=None, *, images=None, calibration=None, stream=None, **params):
            pause()
            from tt_bevdet import io as tio

            if points is not None:
                raise tio.InputError("this model takes six camera images, not a point cloud")
            p = BEVDet.validate_params(params)
            sid, frame, flag, evicted = stream_step(stream)
            for e in evicted:
                self.ref.reset(e)                # the table forgets the evicted id: its next frame starts like a fresh node
            if frame == 0:
                self.ref.reset(sid)              # an id the table did not know (new or evicted) starts with a zero ring
            out = self.ref(images=images, calibration=calibration, stream=stream, **p)
            out.meta = dict(out.meta or {})
            out.meta["stream"] = {"id": sid, "frame": frame, "flag": flag}
            out.meta["class_names"] = list(BEVDet.LABELS)
            out.meta["autoware_labels"] = list(BEVDet.AUTOWARE_LABELS)
            out.meta["score_threshold"] = p["score_threshold"]
            return mutate_out(out)

        def extra_info(self):
            return {"streams": {"max_streams": a.max_streams, "history_stride": 1, "policy": "lru (emulated by bevdet_contract_server.py)", "ids": list(streams)},
                    "knobs": {"emulation": "fp32 CPU reference"}}

    import uvicorn

    factory = ReferenceModel if a.model == "reference" else StreamStub
    app.state.ttaw.model_factory = factory
    print("bevdet contract server (real tt_bevdet.server.app + %s, NO device) on %s:%d" % (factory.__name__, a.host, a.port), flush=True)
    uvicorn.run(app, host=a.host, port=a.port, lifespan="on", log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
