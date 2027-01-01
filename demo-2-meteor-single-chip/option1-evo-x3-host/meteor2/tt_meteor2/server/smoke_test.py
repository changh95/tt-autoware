#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke test of a running METEOR-2-p150 server (standard library only; any Python 3.9+, no numpy).

    python3 code/tt_meteor2/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800
    # a served container package, one serve profile (what code/scripts/container_smoke.sh runs):
    python3 code/tt_meteor2/server/smoke_test.py --url http://127.0.0.1:20000 --wait 600 \
        --manifest <out>/meteor-2-p150/tt_kernel_manifest.json [--profile <name>] --out /tmp/meteor.json

Checks (all failures are collected; prints ONE line ``PASS ...`` / ``FAIL ...``, exit code 0 / 1):
  * ``/health`` reports ``ok`` (waiting up to ``--wait`` seconds), ``/info`` and ``/v1/models`` answer;
  * ``/info`` reports WORKER dispatch and the 5x4 grid by default on BOS Eagle-N A0 (0 ETH cores);
    pass ``--expect-dispatch eth --expect-grid 12x10`` when checking a Tenstorrent p150a server;
  * with ``--manifest``: ``/info`` runs what the staged package pins for the serve profile (``METEOR2_DISPATCH``,
    ``METEOR2_NUM_CQS``, ``METEOR2_VARIANT``, the weights revision);
  * ``POST /predict`` of the shipped sample answers 200 with the documented fields and passes this model's output
    gates (:func:`output_gates`; ``--expect LABEL:N`` minimum detections per label);
  * the served output agrees with the stored CPU-reference output of the sample within :data:`REFERENCE_GATES`:
    ``--reference``, else the first of ``<sample stem>.<profile>.reference.json``,
    ``<stem>.<variant>.reference.json``, ``<stem>.reference.json`` next to the sample (skipped when none exists);
  * a malformed request answers 400 (not 500).

The checks themselves are the vendored ``ttaw/server/client.py`` and ``ttaw/server/smoke.py`` (stdlib only, loaded
by path); this file holds the model-specific parts: the sample request, the output gates and their thresholds.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ttaw" / "server"))
import client as ttaw_client  # noqa: E402  (stdlib-only modules of the vendored ttaw)
import smoke as ttaw_smoke  # noqa: E402

MODEL = "meteor-2-p150"
ENV_PREFIX = "METEOR2"
EXPECT_DISPATCH, EXPECT_GRID = "worker", "5x4"  # BOS Eagle-N A0 (5x4 worker grid, 0 ETH cores)
DEFAULT_INPUT = HERE.parent / "samples" / "synthetic_8cam.json"   # the shipped sample (synthetic, Apache-2.0)
DEFAULT_EXPECT = ""  # the synthetic sample is not a driving scene: agreement with its CPU reference is the gate
# Agreement with the stored CPU reference (names of ttaw_smoke.DEFAULT_GATES): boxes matched within 0.5 m (>= 95 %),
# integer maps (lane PNG, occupancy classes) >= 97 % equal (occupancy flips at its display gate are the weakest), ego
# path ADE / FDE <= 0.3 / 0.6 m.
REFERENCE_GATES: Dict[str, Optional[float]] = {"max_center_dist": 0.5, "min_recall": 0.95, "min_precision": 0.95,
                                               "max_score_err": 0.05, "min_label_agreement": 0.97, "max_ade": 0.3,
                                               "max_fde": 0.6}
# Boxes within SCORE_EDGE of the served threshold (0.30) are dropped from BOTH bodies before the comparison: bf16
# noise moves a score by ~0.01-0.02 (dscore), so a box at 0.30 +- 0.02 may be on either side of the threshold.
SCORE_EDGE = 0.05
BOX_THRESHOLD = 0.30


def drop_threshold_edge(body: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(body)
    out["detections"] = [d for d in body.get("detections", []) if d.get("score", 0.0) >= BOX_THRESHOLD + SCORE_EDGE]
    out["num_detections"] = len(out["detections"])
    return out


REQUIRED_KEYS = ("model", "form", "frame_id", "timing_ms", "num_detections", "detections", "trajectory",
                 "trajectory_6s", "plan", "lane", "traffic_light", "occupancy")


def build_sample_request(path: Path) -> Dict[str, Any]:
    """The ``/predict`` body for a sample manifest ``samples/<name>.json`` (eight camera files relative to it, a
    calibration preset or inline calibration, ``ego_speed`` and the stream with its ego pose): what
    ``tt_meteor2.load_sample`` feeds the Python API, as ``<stem>.reference.json`` was produced."""
    path = Path(path)
    spec = json.loads(path.read_text())
    images = [f"{cam}={(path.parent / rel).resolve()}" for cam, rel in spec["images"].items()]
    calib = spec.get("calibration") or {}
    preset = calib.get("preset")
    beside = path.parent.parent / "calib" / f"{preset}.json"
    packaged = HERE.parent / "calib" / f"{preset}.json"
    if preset and not packaged.is_file() and beside.is_file():      # a staged sample: its preset is not served
        calib = dict(json.loads(beside.read_text()), **{k: v for k, v in calib.items() if k != "preset"})
        preset = None
    req = ttaw_client.build_request(images=images, calib_preset=preset)
    if preset is None:
        req["calibration"] = calib
    req["ego_speed"] = float(spec["ego_speed"])
    for k in ("acc", "ego_hist", "route"):
        if k in spec:
            req[k] = spec[k]
    return req


def output_gates(body: Dict[str, Any], expect: str) -> List[str]:
    """This model's plausibility gates on a 200 response: scores in (0, 1], finite boxes, and the ``expect``
    minimum count per label (adapt per output family, e.g. per-point labels or a mask)."""
    fails: List[str] = []
    counts: Dict[str, int] = {}
    for d in body.get("detections", []):
        counts[d.get("label")] = counts.get(d.get("label"), 0) + 1
        score = d.get("score", -1)
        if not 0.0 < score <= 1.0:
            fails.append(f"score {score} out of (0, 1]")
        if not all(math.isfinite(v) for v in d.get("center", []) + d.get("size", []) + [d.get("yaw", 0.0)]):
            fails.append("non-finite box")
    path = body.get("trajectory") or []
    if len(path) != 6 or not all(math.isfinite(v) for p in path for v in p):
        fails.append(f"ego path must be 6 finite waypoints, got {path!r:.80}")
    for part in filter(None, (p.strip() for p in expect.split(","))):
        label, _, n = part.partition(":")
        if counts.get(label, 0) < int(n or 1):
            fails.append(f"expected >= {n or 1} {label}, got {counts.get(label, 0)}")
    return fails


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="sample to POST (default: the shipped one)")
    ap.add_argument("--expect", default=DEFAULT_EXPECT, help="LABEL:N[,LABEL:N] minimum detections")
    ap.add_argument("--reference", type=Path, help="stored CPU-reference /predict body of --input "
                                                   "(default: looked up next to it)")
    ap.add_argument("--manifest", type=Path, help="staged tt_kernel_manifest.json: /info must run what it pins")
    ap.add_argument("--profile", help="serve profile being smoke-tested (default: the package's default)")
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for /health == ok")
    ap.add_argument("--expect-dispatch", default=EXPECT_DISPATCH, help="expected dispatch mode (default: worker)")
    ap.add_argument("--expect-grid", default=EXPECT_GRID, help="expected compute grid (default: 5x4)")
    ap.add_argument("--out", type=Path, help="write the /predict response here")
    a = ap.parse_args(argv)
    base = a.url.rstrip("/")

    health = ttaw_client.wait_ready(base, wait_s=a.wait)
    if health.get("status") != "ok":
        print(ttaw_client.smoke_line(MODEL, f"/health status={health.get('status')!r}",
                                     [f"not ready after {a.wait:.0f} s (error: {health.get('error')})"]))
        return 1
    info, fails = ttaw_client.check_service(base, expect_dispatch=a.expect_dispatch, expect_grid=a.expect_grid)
    if not info:
        print(ttaw_client.smoke_line(MODEL, "/info unreachable", fails))
        return 1
    profile = a.profile
    if a.manifest:
        try:
            pinned = ttaw_smoke.pinned_config(a.manifest, a.profile)
        except (OSError, ValueError) as e:
            fails.append(f"manifest: {e}")
        else:
            profile = pinned["profile"]
            fails += ttaw_smoke.check_pinned(info, pinned, ENV_PREFIX)

    code, body = 0, {}
    t0 = time.perf_counter()
    try:
        code, body = ttaw_client.post(base, build_sample_request(a.input))
    except (OSError, ValueError) as e:  # unreadable sample, unknown suffix, server gone
        fails.append(f"/predict: {type(e).__name__}: {e}")
    rtt_ms = (time.perf_counter() - t0) * 1e3
    if a.out:
        a.out.write_text(json.dumps(body, indent=1))
    ref_summary = "none"
    if code and code != 200:
        fails.append(f"/predict HTTP {code}: {str(body)[:300]}")
    elif code == 200:
        fails += [f"missing key {k!r}" for k in REQUIRED_KEYS if k not in body]
        fails += output_gates(body, a.expect)
        ref_path = a.reference or ttaw_smoke.find_reference(a.input, profile, info.get("variant"))
        if ref_path:
            try:
                metrics, more = ttaw_smoke.compare_with_reference(drop_threshold_edge(body),
                                                                  drop_threshold_edge(ttaw_smoke.load_json(ref_path)),
                                                                  gates=REFERENCE_GATES)
            except (OSError, ValueError) as e:
                metrics, more = {}, [f"reference {ref_path}: {e}"]
            fails += more
            ref_summary = f"{ref_path.name} ({ttaw_smoke.describe_metrics(metrics)})"
    try:
        bad = ttaw_client.check_bad_request(base)
    except OSError as e:
        bad = f"malformed-request check: {type(e).__name__}: {e}"
    if bad:
        fails.append(bad)

    device, timing = info.get("device") or {}, body.get("timing_ms") or {}
    summary = (f"profile={profile or '-'} variant={info.get('variant')} dispatch={device.get('dispatch')} "
               f"grid={device.get('grid')} cqs={device.get('num_command_queues')} n={body.get('num_detections')} "
               f"reference={ref_summary} device_ms={timing.get('device')} total_ms={timing.get('total')} "
               f"rtt_ms={rtt_ms:.1f}")
    print(ttaw_client.smoke_line(MODEL, summary, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
