#!/usr/bin/env python3
"""bevformer_contract_server.py - the REAL server application of tt-model/bevformer-p150 (tt_bevformer.server.app: FastAPI + pydantic with extra=forbid, the request decoding, the size limits, the error
contract 400 / 422 / 503 / 500, the reply encoders) with a model that needs NO CHIP and no device: the rehearsal server of bevformer_contract_check.py (Phase 3d, docs/phase3/bevformer-reference.md).
It is the BEVFormer twin of bevdet_contract_server.py, which cannot be reused: that file imports tt_bevdet (another package, another image).

  docker run -d --name ttaw-p3d-contract --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -p 127.0.0.1:20012:20000 -v $PWD/scripts/autoware:/ttaw_scripts:ro \\
      [-v ~/.cache/huggingface/hub:/ttaw_hf:ro] tt-model/bevformer-p150:1d6a797b9128 /ttaw_scripts/bevformer_contract_server.py --model stub|reference [--delay-ms D] [--first-delay-ms D]
  (no --device, never; bevformer_contract_check.sh --rehearse does exactly this, on host port 20012: port 20000 belongs to the chip's tenant)

--model stub        the package authors' own tt_bevformer.tests.stubs.StubModel (decodes the six cameras, the calibration, the stream pose and the ego dynamics with the real host code, up to three boxes
                    derived from the input), plus the stream table of the real server emulated (the package's stub has none): meta.stream {id, fresh, use_prev_bev}, reset, the 2 s timestamp gap,
                    the LRU of BEVFORMER_MAX_STREAMS = 4 ids, /info streams. Fast (no torch network).
--model reference   the package's own fp32 CPU reference (tt_bevformer.reference.BEVFormerReference) behind the same model interface: REAL detections from the real network, the real temporal state
                    (host TemporalState per stream, the previous bev_embed per stream), the real SCA-capacity refusal (a calibration whose cameras see more than 6,144 BEV cells each is a 400), about 10 s
                    per request; the stream table (LRU of 4) is emulated around it. Needs the weights (--weights-dir, default /ttaw_hf). The closest chip-free stand-in of the served model.
What it is NOT: the chip. No dispatch, no trace, no bf16 activations, no device timing: /info says dispatch "cpu-stub" and grid "none", the timings are the host stages of the real app plus --delay-ms.
"""
import argparse
import collections
import os
import sys
import threading
import time

PINNED_REVISION = "0e6d9d9c7b8aca95820b264491e19a72d10f0608"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--model", choices=("stub", "reference"), default="stub")
    ap.add_argument("--weights-dir", default="/ttaw_hf")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--delay-ms", type=float, default=0.0, help="sleep inside every model call (device time emulation)")
    ap.add_argument("--first-delay-ms", type=float, default=0.0, help="extra sleep in the first model call of the process")
    ap.add_argument("--max-streams", type=int, default=4)
    ap.add_argument("--max-gap-s", type=float, default=2.0)
    ap.add_argument("--mutate", default="", help="NEGATIVE CONTROLS of the contract check (comma list): nohistory (every request starts a fresh history), noreset (reset:true is ignored), noevict (no LRU eviction), "
                    "nogap (a timestamp gap does not restart), labels (the Autoware labels reversed), wrongmodel (model name), sortscore (detections in ascending score order), frameid (frame_id base_link), "
                    "nocapacity (the SCA capacity is not checked; reference model only)")
    a = ap.parse_args()
    from tt_bevformer import io as tio
    from tt_bevformer.api import BEVFormer
    from tt_bevformer.reference import config as C
    from tt_bevformer.server.app import app
    from tt_bevformer.tests.stubs import StubModel

    state = {"n": 0}
    lock = threading.Lock()
    mut = {m for m in a.mutate.split(",") if m}

    class Streams:
        """The semantics of ttaw.trace.StreamBanks.select with on_full='evict' and max_gap_s (read from the package source, checked by the contract check's own stream tests)."""

        def __init__(self):
            self.used = collections.OrderedDict()      # id -> last use (least recently used first)
            self.last_t = {}

        def select(self, stream):
            s = dict(stream or {})
            sid = str(s.get("id", "default"))
            reset = False if "noreset" in mut else bool(s.get("reset", False))
            ts = s.get("timestamp_s")
            fresh, evicted = reset, []
            if sid not in self.used:
                fresh = True
                while len(self.used) >= (10 ** 6 if "noevict" in mut else a.max_streams):
                    old, _ = self.used.popitem(last=False)
                    self.last_t.pop(old, None)
                    evicted.append(old)
            if not fresh and ts is not None and sid in self.last_t and "nogap" not in mut:
                dt = float(ts) - self.last_t[sid]
                fresh = dt < 0 or dt > a.max_gap_s
            if "nohistory" in mut:
                fresh = True
            if ts is not None:
                self.last_t[sid] = float(ts)
            elif fresh:
                self.last_t.pop(sid, None)
            self.used.pop(sid, None)
            self.used[sid] = time.time()
            return sid, fresh, evicted

        def describe(self):
            return {"max_streams": a.max_streams, "on_full": "evict", "max_gap_s": a.max_gap_s, "states": ["prev_bev"], "active": None, "streams": list(reversed(self.used)),
                    "emulated_by": "bevformer_contract_server.py"}
    streams = Streams()

    def pause():
        with lock:
            state["n"] += 1
            first = state["n"] == 1
        if a.delay_ms or (first and a.first_delay_ms):
            time.sleep((a.delay_ms + (a.first_delay_ms if first else 0.0)) / 1e3)

    CPU_DEVICE = {"dispatch": "cpu-stub", "dispatch_requested": "cpu-stub", "fallback": None, "grid": "none", "grid_x": 0, "grid_y": 0, "cores": 0, "arch": "none", "eth_patch": False, "device_id": -1,
                  "num_command_queues": 0}

    def mutate_out(out):
        if "labels" in mut:
            out.labels = list(reversed(list(out.labels)))
        if "wrongmodel" in mut:
            out.model = "bevformer-p151"
        if "frameid" in mut:
            out.frame_id = "base_link"
        if "sortscore" in mut and len(out.scores) > 1:
            out.scores, out.boxes, out.label_ids = out.scores[::-1].copy(), out.boxes[::-1].copy(), out.label_ids[::-1].copy()
            if out.velocities is not None:
                out.velocities = out.velocities[::-1].copy()
        return out

    def stream_meta(sid, fresh):
        return {"id": sid, "fresh": bool(fresh), "use_prev_bev": 0.0 if fresh else 1.0}

    class StreamStub(StubModel):
        device_info = CPU_DEVICE

        def __call__(self, points=None, *, images=None, calibration=None, stream=None, ego=None, **params):
            pause()
            out = super().__call__(points, images=images, calibration=calibration, stream=stream, ego=ego, **params)
            sid, fresh, _ev = streams.select(stream)
            out.meta = dict(out.meta or {})
            n = len(out)
            # the real model reports the convention and the raw angle and decoder query of every box (SERVING.md 3.2); the package's stub puts only class_names into meta
            out.meta.setdefault("box_convention", "autoware")
            out.meta.setdefault("rot", [round(float(3.1416 - y), 5) for y in out.boxes[:, 6]])
            out.meta.setdefault("query", list(range(n)))
            out.meta["stream"] = stream_meta(sid, fresh)
            return mutate_out(out)

        def extra_info(self):
            return {"streams": streams.describe(), "knobs": {"emulation": "stub"}}

    class ReferenceModel(StubModel):
        device_info = CPU_DEVICE

        def __init__(self, cfg=None):
            super().__init__(cfg)
            import torch
            from tt_bevformer.reference.pipeline import BEVFormerReference
            from tt_bevformer.reference.weights import WEIGHTS_FILE

            torch.set_num_threads(a.threads)
            wpath = None
            for root in (a.weights_dir, os.path.join(a.weights_dir, "snapshots", PINNED_REVISION), os.path.join(a.weights_dir, "models--changh95--bevformer-small-weights", "snapshots", PINNED_REVISION)):
                if os.path.isfile(os.path.join(root, WEIGHTS_FILE)):
                    wpath = os.path.join(root, WEIGHTS_FILE)
                    break
            if wpath is None:
                raise RuntimeError("no %s under %s" % (WEIGHTS_FILE, a.weights_dir))
            self.ref = BEVFormerReference(wpath)
            self.states = {}                     # id -> (TemporalState, prev_bev)

        def __call__(self, points=None, *, images=None, calibration=None, stream=None, ego=None, **params):
            pause()
            from tt_bevformer.host import geometry as hgeo
            from tt_bevformer.host import postprocess as hpost
            from tt_bevformer.host.inputs import prepare_request
            from tt_bevformer.host.temporal import TemporalState

            if points is not None:
                raise tio.InputError("this model takes six camera images, not a point cloud")
            p = BEVFormer.validate_params(params)
            frame = prepare_request(images, calibration, stream, ego)           # the real host code: the same client errors as the real model
            if "nocapacity" not in mut:
                _ref_cam, valid = hgeo.point_sampling(frame.lidar2img)
                try:
                    hgeo.sca_tables(valid)
                except hgeo.SCAOverflow as e:                                   # the real model: api.BEVFormer._geometry_for
                    raise tio.InputError("calibration not supported: %s" % e) from None
            sid, fresh, evicted = streams.select(stream)
            for e in evicted:
                self.states.pop(e, None)
            if fresh or sid not in self.states:
                self.states[sid] = (TemporalState(), None)
            self.ref.temporal, self.ref.prev_bev = self.states[sid]
            res = self.ref.step(frame, reset=bool(fresh))
            self.states[sid] = (self.ref.temporal, self.ref.prev_bev)
            dets = hpost.decode(res.outputs_classes, res.outputs_coords, score_threshold=p["score_threshold"], max_num=p["max_num"])
            out = hpost.to_output(dets, model=BEVFormer.MODEL_NAME, physical=p["physical_boxes"])
            out.meta["stream"] = stream_meta(sid, fresh)
            return mutate_out(out)

        def extra_info(self):
            return {"streams": streams.describe(), "knobs": {"emulation": "fp32 CPU reference"}}

    import uvicorn

    factory = ReferenceModel if a.model == "reference" else StreamStub
    app.state.ttaw.model_factory = factory
    print("bevformer contract server (real tt_bevformer.server.app + %s, NO device) on %s:%d; class names %s" % (factory.__name__, a.host, a.port, len(C.CLASS_NAMES)), flush=True)
    uvicorn.run(app, host=a.host, port=a.port, lifespan="on", log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
