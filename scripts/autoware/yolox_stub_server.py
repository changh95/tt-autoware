#!/usr/bin/env python3
"""yolox_stub_server.py - the REAL server application of tt-model/yolox-p150 (tt_yolox.server.app: FastAPI + pydantic, the request validation, the size limits, the error contract,
the reply encoders) with the package authors' own StubModel instead of the device: NO CHIP, no weights, no --device. The package's host tests use the same pair.

  docker run -d --name ttaw-p3b-fakeapp --network ttaw --entrypoint python3 -e PYTHONPATH=/opt/tt-metal \\
      -v $PWD/scripts/autoware:/ttaw_scripts:ro tt-model/yolox-p150:a4a43cce1dfa /ttaw_scripts/yolox_stub_server.py [--port 20000] [--delay-ms D] [--first-delay-ms D]
  (yolox_node_plumbing.sh and phase3b_matrix.sh --fake-server do exactly that)

What it is: the wire contract of the real server, checked by the real code. What it is NOT: a model. The stub returns three boxes at fixed fractions of the image (CAR, BUS, MOTORBIKE,
scores 0.9 / 0.7 / 0.5) and a class map derived from the green channel of the image (16 classes), through the same output builder as the real model (host/output.py), so the
reply has the real shape (detections, rois, semseg PNG, meta, timing_ms). No accuracy statement can be made from it; the timings are the host stages of the real app plus the delays
asked for here (--delay-ms emulates device time inside the model lock, --first-delay-ms the one-off first request).
"""
import argparse
import sys
import threading
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20000)
    ap.add_argument("--delay-ms", type=float, default=0.0, help="sleep inside every model call (device time emulation)")
    ap.add_argument("--first-delay-ms", type=float, default=0.0, help="extra sleep in the first model call")
    a = ap.parse_args()
    from tt_yolox.host import fast
    from tt_yolox.server.app import app
    from tt_yolox.tests.stubs import StubModel

    fast.warm_up()
    state = {"n": 0}
    lock = threading.Lock()

    class DelayedStub(StubModel):
        def __call__(self, *args, **kw):
            with lock:
                state["n"] += 1
                first = state["n"] == 1
            if a.delay_ms or (first and a.first_delay_ms):
                time.sleep((a.delay_ms + (a.first_delay_ms if first else 0.0)) / 1e3)
            return super().__call__(*args, **kw)

    app.state.ttaw.model_factory = DelayedStub
    import uvicorn

    print("yolox stub server (real tt_yolox.server.app + StubModel, no device) on %s:%d" % (a.host, a.port), flush=True)
    uvicorn.run(app, host=a.host, port=a.port, lifespan="on", log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
