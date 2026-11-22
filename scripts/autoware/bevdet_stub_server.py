#!/usr/bin/env python3
"""bevdet_stub_server.py - the REAL server application of changh95/bevdet-p150 (tt_bevdet.server.app: FastAPI + pydantic, the request validation, the size limits, the error contract,
the reply encoders, the calibration and image decoders of the package) with the package authors' own StubModel instead of the device: NO CHIP, no weights, no --device. The package's host
tests use the same pair (tt_bevdet/tests/stubs.py, tests/test_server_host.py).

  docker run -d --name ttaw-p3c-fakeapp --network ttaw --entrypoint python3 -e PYTHONPATH=/bevdet_code:/opt/tt-metal \\
      -v $TTAW_HOME/tmp/p3c/laneB/hf_head/code:/bevdet_code:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro <python image with fastapi, pydantic, numpy, PIL, uvicorn> \\
      /ttaw_scripts/bevdet_stub_server.py [--port 20000] [--delay-ms D] [--first-delay-ms D]
  (bevdet_node_plumbing.sh does exactly that; the code root is the checkout of the package at the pinned revision, see bevdet_node_plumbing.sh --help)

What it is: the wire contract of the real server, checked by the real code (pydantic extra="forbid", io.decode_cameras, host.inputs.prepare_frame, BEVDet.validate_params, the 400 / 422 / 503
contract, the JSON encoders of BEVDetDetections). What it is NOT: a model. The package's StubModel returns up to three boxes derived from the crop and the calibration, so the reply has the
real shape but no accuracy statement can be made from it. Two things the StubModel does not do are added here so that the node's stream bookkeeping can be rehearsed (they are a mirror of
the real model's per-stream frame counter and NOT the device): `meta.stream {id, frame, flag}` (a counter per stream id, flag 0 on a reset frame, at most 4 ids, the least recently used is
forgotten) and the real reply's `meta.score_threshold` / `meta.autoware_labels`. The timings are the host stages of the real app plus the delays asked for here (--delay-ms emulates device
time inside the model lock, --first-delay-ms the one-off cost of the first request with a new calibration).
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
    ap.add_argument("--delay-ms", type=float, default=0.0, help="sleep inside every model call (device time emulation)")
    ap.add_argument("--first-delay-ms", type=float, default=0.0, help="extra sleep in the first model call (the table build of a new calibration)")
    a = ap.parse_args()
    from tt_bevdet.api import BEVDet
    from tt_bevdet.server.app import app
    from tt_bevdet.tests.stubs import StubModel

    state = {"n": 0}
    lock = threading.Lock()
    streams = collections.OrderedDict()          # stream id -> frames seen (the real model's TemporalState counter)
    max_streams = 4                              # BEVDET_MAX_STREAMS

    class DelayedStub(StubModel):
        def __call__(self, *args, stream=None, **kw):
            with lock:
                state["n"] += 1
                first = state["n"] == 1
            if a.delay_ms or (first and a.first_delay_ms):
                time.sleep((a.delay_ms + (a.first_delay_ms if first else 0.0)) / 1e3)
            out = super().__call__(*args, stream=stream, **kw)
            s = dict(stream or {})
            sid = str(s.get("id", "default"))
            with lock:
                if sid not in streams:
                    streams[sid] = -1
                    while len(streams) > max_streams:
                        streams.popitem(last=False)
                streams.move_to_end(sid)
                streams[sid] += 1
                frame = streams[sid]
            out.meta.update({"autoware_labels": list(BEVDet.AUTOWARE_LABELS), "score_threshold": float(kw.get("score_threshold", 0.2)),
                             "stream": {"id": sid, "frame": frame, "flag": 0 if s.get("reset") else 1}})
            return out

        def extra_info(self):
            with lock:
                return {"streams": {"max_streams": max_streams, "ids": list(streams)}}

    app.state.ttaw.model_factory = DelayedStub
    import uvicorn

    print("bevdet stub server (real tt_bevdet.server.app + StubModel, no device) on %s:%d" % (a.host, a.port), flush=True)
    uvicorn.run(app, host=a.host, port=a.port, lifespan="on", log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
