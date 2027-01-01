#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BOS Eagle-N A0 bringup, FP32 reference accuracy check, determinism check, and latency benchmark for METEOR 2."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # .../option1-evo-x3-host/meteor2
SAMPLE = ROOT / "tt_meteor2" / "samples" / "synthetic_8cam.json"
REF = ROOT / "tt_meteor2" / "samples" / "synthetic_8cam.gather.reference.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tt_meteor2" / "ttaw" / "server"))
sys.path.insert(0, str(ROOT / "tt_meteor2" / "server"))
import smoke as ttaw_smoke  # noqa: E402
import smoke_test as meteor_smoke  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="gather", choices=("gather", "npu"))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--device-iters", type=int, default=10)
    ap.add_argument("--tracy", action="store_true", help="Run minimal timed replay for Tracy device profiling")
    ap.add_argument("--no-trace", action="store_true", help="Run eager forward() once (for per-stage device timing)")
    ap.add_argument("--dump-json", type=Path, default=None)
    args = ap.parse_args()

    import ttnn
    from tt_meteor2 import METEOR2, load_sample

    sample = load_sample(SAMPLE)
    t_load0 = time.perf_counter()
    with METEOR2.from_pretrained(variant=args.variant) as model:
        load_s = time.perf_counter() - t_load0
        info = model.info() if callable(getattr(model, "info", None)) else getattr(model, "info", {})
        print(f"Loaded in {load_s:.2f}s | device={info.get('device')} | knobs={info.get('knobs')}", flush=True)

        if args.no_trace:
            ttnn.synchronize_device(model.device)
            ttnn.ReadDeviceProfiler(model.device)
            prep = model._prepare(**sample)
            model.dev.set_calibration(prep["tables"])
            host = model.dev.host_image(prep["frame"].img, as_bf16=model.dev._img_bf16)
            slot_img = model.dev.runner._slot("img")
            ttnn.copy_host_to_device_tensor(host, slot_img.buffers[0], cq_id=0)
            from tt_meteor2.ttaw.trace import TraceContext
            ctx = TraceContext(model.dev.runner, "frame", 0, capturing=False)
            out1 = model.dev._frame(ctx)
            ttnn.synchronize_device(model.device)
            model.dev.runner._free_transient(out1)
            ttnn.ReadDeviceProfiler(model.device)

            from tt_meteor2.ttaw.ops.conv import FeatureMap
            from tt_meteor2.ttaw.trace import PACK_ROW_ELEMS
            tabs = {t: ctx[t] for t in model.dev._tables} or None
            img = ctx["img"]
            if not model.dev.model.fused_stem:
                img = ttnn.reshape(img, (1, 1, 8 * 327 * 579, 12))
            fm_img = FeatureMap(img, *model.dev.geo)

            t0 = time.perf_counter()
            c1, fx = model.dev.model.image(fm_img)
            ttnn.synchronize_device(model.device)
            t_img = (time.perf_counter() - t0) * 1e3
            ttnn.ReadDeviceProfiler(model.device)

            t1 = time.perf_counter()
            c_ctx, prob, paint = model.dev.model.heads2d(c1, fx)
            c1.deallocate()
            fx.deallocate()
            ttnn.synchronize_device(model.device)
            t_h2d = (time.perf_counter() - t1) * 1e3

            t2 = time.perf_counter()
            pol = model.dev.model.polar(c_ctx, prob)
            c_ctx.deallocate()
            prob.deallocate()
            ttnn.synchronize_device(model.device)
            t_pol = (time.perf_counter() - t2) * 1e3

            t3 = time.perf_counter()
            lift = model.dev.model.lift_gather(pol, tabs)
            ttnn.deallocate(pol)
            pbev = model.dev.model.paint_gather(paint, tabs)
            paint.deallocate()
            ttnn.synchronize_device(model.device)
            t_gws = (time.perf_counter() - t3) * 1e3
            ttnn.ReadDeviceProfiler(model.device)

            t4 = time.perf_counter()
            targets = {"rows_hi": ctx["rows_hi"], "rows_lo": ctx["rows_lo"]} if model.dev.model.fused else None
            bev_out = model.dev.model.bev(
                lift, pbev, out_targets=targets,
                pack_row_elems=PACK_ROW_ELEMS if model.dev.model.fused else 0,
            )
            lift.deallocate()
            pbev.deallocate()
            ttnn.synchronize_device(model.device)
            t_bev = (time.perf_counter() - t4) * 1e3
            for k, v in list(bev_out.items()):
                if k not in ("rows_hi", "rows_lo"):
                    ttnn.deallocate(v)
            ttnn.ReadDeviceProfiler(model.device)
            tot = t_img + t_h2d + t_pol + t_gws + t_bev
            print(
                f"STAGE_EAGER_MS: total={tot:.2f} | image={t_img:.2f} | heads2d={t_h2d:.2f} | "
                f"polar={t_pol:.2f} | lift+paint={t_gws:.2f} | bev={t_bev:.2f}",
                flush=True,
            )
            return 0

        # 1. Accuracy vs FP32 CPU reference
        out = model(**sample)
        body = out.to_dict()
        if args.dump_json:
            args.dump_json.write_text(json.dumps(body, indent=1))

        ref_body = ttaw_smoke.load_json(REF)
        fails = meteor_smoke.output_gates(body, "")
        metrics, ref_fails = ttaw_smoke.compare_with_reference(
            meteor_smoke.drop_threshold_edge(body),
            meteor_smoke.drop_threshold_edge(ref_body),
            gates=meteor_smoke.REFERENCE_GATES,
        )
        fails += ref_fails
        print(f"ACCURACY: {'PASS' if not fails else 'FAIL'} | {ttaw_smoke.describe_metrics(metrics)}", flush=True)
        if fails:
            for f in fails:
                print(f"  FAIL: {f}", flush=True)

        if args.tracy:
            ttnn.synchronize_device(model.device)
            ttnn.ReadDeviceProfiler(model.device)
            t0 = time.perf_counter()
            model.dev.runner.replay("frame", n=1)
            ttnn.synchronize_device(model.device)
            ms = (time.perf_counter() - t0) * 1e3
            ttnn.ReadDeviceProfiler(model.device)
            print(f"TRACY_REPLAY_FRAME_MS={ms:.2f}", flush=True)
            return 1 if fails else 0

        # 2. Determinism check
        out2 = model(**sample).to_dict()
        det_ok = (
            body["detections"] == out2["detections"]
            and body["trajectory"] == out2["trajectory"]
            and body["lane"] == out2["lane"]
            and body["occupancy"] == out2["occupancy"]
        )
        print(f"DETERMINISM: {'PASS' if det_ok else 'DIFF'}", flush=True)

        # 3. Pure device trace replay timing (frame + gather)
        for _ in range(args.warmup):
            model.dev.runner.replay("frame", n=1)
        ttnn.synchronize_device(model.device)
        t0 = time.perf_counter()
        model.dev.runner.replay("frame", n=args.device_iters)
        ttnn.synchronize_device(model.device)
        frame_dev_ms = (time.perf_counter() - t0) * 1e3 / args.device_iters

        for _ in range(args.warmup):
            model.dev.runner.replay("gather", n=1)
        ttnn.synchronize_device(model.device)
        t0 = time.perf_counter()
        model.dev.runner.replay("gather", n=args.device_iters)
        ttnn.synchronize_device(model.device)
        gather_dev_ms = (time.perf_counter() - t0) * 1e3 / args.device_iters

        # 4. End-to-end timing (host prep + upload + frame + readback + peaks + gather + ego)
        for _ in range(args.warmup):
            model(**sample)
        e2e_times = []
        dev_times = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            r = model(**sample)
            e2e_times.append((time.perf_counter() - t0) * 1e3)
            tm = r.to_dict().get("timing_ms") or {}
            if "device" in tm:
                dev_times.append(float(tm["device"]))

        e2e_med = sorted(e2e_times)[len(e2e_times) // 2]
        dev_med = sorted(dev_times)[len(dev_times) // 2] if dev_times else 0.0
        print(
            f"BENCH: device_frame={frame_dev_ms:.2f}ms ({1000.0/frame_dev_ms:.2f} FPS) | "
            f"device_gather={gather_dev_ms:.2f}ms | "
            f"api_device_med={dev_med:.2f}ms | "
            f"e2e_med={e2e_med:.2f}ms ({1000.0/e2e_med:.2f} FPS) | "
            f"e2e_min={min(e2e_times):.2f}ms",
            flush=True,
        )
        return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
