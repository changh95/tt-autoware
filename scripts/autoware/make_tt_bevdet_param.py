#!/usr/bin/env python3
"""make_tt_bevdet_param.py - copy the stock BEVDet parameter file and switch the node to the TT backend, or change the stock keys a comparison run needs (Phase 3c; mirror of
make_tt_yolox_param.py).

  make_tt_bevdet_param.py --src <stock bevdet.param.yaml> --dst <out.yaml> [--backend tt|tensorrt]
                          [--server-url http://host:port] [--timeout-ms N] [--warmup-timeout-ms N] [--image-format jpeg|png|npy] [--jpeg-quality N] [--png-compression N]
                          [--blank-unread-rows] [--stream-id ID] [--new-stream-after-failure] [--reset-on-stamp-regression]
                          [--score-threshold X] [--precision fp16|fp32]

The stock file is autoware_tensorrt_bevdet/config/bevdet.param.yaml. It is handed to the node launch through the existing argument `param_file:=<out.yaml>`
(tensorrt_bevdet.launch.xml; the wrapper camera_bev_detector.launch.xml of autoware_perception_launch does NOT forward it, docs/phase3/bevdet-design.md 1.2 item 1), so no launch file
changes. Keys added (the parameters TRTBEVDetNode declares in code, docs/phase3/bevdet-backend.md; each only when given, otherwise the node's default applies):
    backend: tt                                  (with --backend tensorrt the key is not written: the stock node)
    tt.server_url: <--server-url>                default of the node: http://tt-model-bevdet-p150-default:20000
    tt.request_timeout_ms: <--timeout-ms>        default of the node: 300, the unmeasured draft (the deadline of one request; lossless pass: 3000); a NOTE is printed when it is left out
    tt.warmup_timeout_ms: <--warmup-timeout-ms>  default of the node: 10000
    tt.image_format: <--image-format>            default of the node: jpeg (the lossy deployment pass); npy / png = lossless (the accuracy pass)
    tt.jpeg_quality: <--jpeg-quality>            default of the node: 95
    tt.png_compression: <--png-compression>      default of the node: 1
    tt.blank_unread_rows: true                   (only with --blank-unread-rows; default of the node: false, the frames are sent as they are)
    tt.stream_id: <--stream-id>                  default of the node: <node fqn>-<start ms>-<pid>, unique per node process (a fixed id lets a restarted node inherit the history ring)
    tt.new_stream_after_failure: true / tt.reset_on_stamp_regression: true   (only with the flag; defaults false: never reset)
Keys of the STOCK file that may be changed (for either backend, so that both nodes of a comparison run with the same value):
    post_process_params.score_threshold: <--score-threshold>   (the accuracy pass runs both nodes at 0.1 and applies the 0.2 band offline)
    precision: <--precision>                                    (fp32: the TensorRT floor bracket; ignored by the tt backend)
The source must not set `backend` (or set it to tensorrt) and must not already hold a `tt` section, else the script fails: the file layout changed. Everything else is kept as is;
YAML comments are not preserved.
"""
import argparse
import re
import sys

import yaml


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--backend", choices=("tt", "tensorrt"), default="tt")
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--timeout-ms", type=int, default=None)
    ap.add_argument("--warmup-timeout-ms", type=int, default=None)
    ap.add_argument("--image-format", choices=("jpeg", "png", "npy"), default=None)
    ap.add_argument("--jpeg-quality", type=int, default=None)
    ap.add_argument("--png-compression", type=int, default=None)
    ap.add_argument("--blank-unread-rows", action="store_true")
    ap.add_argument("--stream-id", default=None)
    ap.add_argument("--new-stream-after-failure", action="store_true")
    ap.add_argument("--reset-on-stamp-regression", action="store_true")
    ap.add_argument("--score-threshold", type=float, default=None)
    ap.add_argument("--precision", choices=("fp16", "fp32"), default=None)
    args = ap.parse_args(argv)
    name = "make_tt_bevdet_param"
    tt_flags = [args.server_url, args.timeout_ms, args.warmup_timeout_ms, args.image_format, args.jpeg_quality, args.png_compression, args.stream_id]
    if args.backend == "tensorrt" and (any(v is not None for v in tt_flags) or args.blank_unread_rows or args.new_stream_after_failure or args.reset_on_stamp_regression):
        sys.exit(f"{name}: tt.* options given with --backend tensorrt")
    if args.server_url is not None and not re.fullmatch(r"https?://[A-Za-z0-9._-]+(:[0-9]+)?(/[A-Za-z0-9._/-]*)?", args.server_url):
        sys.exit(f"{name}: --server-url '{args.server_url}' is not http(s)://host[:port][/path]")
    for opt, val in (("--timeout-ms", args.timeout_ms), ("--warmup-timeout-ms", args.warmup_timeout_ms)):
        if val is not None and val <= 0:
            sys.exit(f"{name}: {opt} must be positive (got {val})")
    if args.jpeg_quality is not None and not 1 <= args.jpeg_quality <= 100:
        sys.exit(f"{name}: --jpeg-quality must lie in [1, 100] (got {args.jpeg_quality})")
    if args.png_compression is not None and not 0 <= args.png_compression <= 9:
        sys.exit(f"{name}: --png-compression must lie in [0, 9] (got {args.png_compression})")
    if args.stream_id is not None and not args.stream_id.strip():
        sys.exit(f"{name}: --stream-id must not be empty (leave it out for the per-process default)")
    if args.score_threshold is not None and not 0.0 <= args.score_threshold <= 1.0:
        sys.exit(f"{name}: --score-threshold must lie in [0, 1] (got {args.score_threshold})")
    with open(args.src, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    try:
        params = doc["/**"]["ros__parameters"]
        params["precision"]
        params["post_process_params"]["score_threshold"]
        params["data_params"]["cams"]
    except (KeyError, TypeError):
        sys.exit(f"{name}: {args.src} has no /**: ros__parameters: with precision, data_params.cams and post_process_params.score_threshold (is it bevdet.param.yaml?)")
    if params.get("backend", "tensorrt") != "tensorrt" or "tt" in params:
        sys.exit(f"{name}: {args.src} already sets backend={params.get('backend')!r} / tt={params.get('tt')!r}, expected the stock file")
    tt = {}
    if args.server_url is not None:
        tt["server_url"] = args.server_url
    if args.timeout_ms is not None:
        tt["request_timeout_ms"] = args.timeout_ms
    if args.warmup_timeout_ms is not None:
        tt["warmup_timeout_ms"] = args.warmup_timeout_ms
    if args.image_format is not None:
        tt["image_format"] = args.image_format
    if args.jpeg_quality is not None:
        tt["jpeg_quality"] = args.jpeg_quality
    if args.png_compression is not None:
        tt["png_compression"] = args.png_compression
    if args.blank_unread_rows:
        tt["blank_unread_rows"] = True
    if args.stream_id is not None:
        tt["stream_id"] = args.stream_id
    if args.new_stream_after_failure:
        tt["new_stream_after_failure"] = True
    if args.reset_on_stamp_regression:
        tt["reset_on_stamp_regression"] = True
    changes = []
    if args.score_threshold is not None:
        params["post_process_params"]["score_threshold"] = args.score_threshold
        changes.append(f"post_process_params.score_threshold={args.score_threshold}")
    if args.precision is not None:
        params["precision"] = args.precision
        changes.append(f"precision={args.precision}")
    if args.backend == "tt":
        params["backend"] = "tt"
        if tt:
            params["tt"] = tt
        changes.insert(0, "backend=tt")
        changes += [f"tt.{k}={v}" for k, v in tt.items()]
    note = ", ".join(changes) if changes else "no change"
    with open(args.dst, "w", encoding="utf-8") as fh:
        fh.write(f"# generated by make_tt_bevdet_param.py from {args.src}: {note}\n")
        yaml.safe_dump(doc, fh, default_flow_style=False, sort_keys=False)
    print(f"{name}: wrote {args.dst} ({note}{'; all tt.* keys at the node defaults' if args.backend == 'tt' and not tt else ''})")
    if args.backend == "tt" and args.timeout_ms is None:
        # review finding F1 of the F1 fix pass: the draft default is not a measured deadline; the node's start line says so too
        print(f"{name}: NOTE tt.request_timeout_ms is not set: the node uses its draft default of 300 ms, which no real server has been measured against "
              "(docs/phase3/bevdet-design.md 5.3); pass --timeout-ms after the idle round-trip measurement (lossless pass: 3000)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
