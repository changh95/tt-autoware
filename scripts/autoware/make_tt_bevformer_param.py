#!/usr/bin/env python3
"""make_tt_bevformer_param.py - copy the stock BEVFormer parameter file and switch the node to the TT backend, or change the stock keys a comparison run needs (Phase 3d; mirror of
make_tt_bevdet_param.py).

  make_tt_bevformer_param.py --src <stock bevformer.param.yaml> --dst <out.yaml> [--backend tt|tensorrt]
                             --timeout-ms N                       (REQUIRED with --backend tt: the node refuses to start without tt.request_timeout_ms)
                             [--server-url http://host:port] [--warmup-timeout-ms N] [--image-format jpeg|png|npy] [--jpeg-quality N] [--png-compression N]
                             [--stream-id ID] [--ego-names node|training] [--send-timestamp]
                             [--parity-dump-dir DIR] [--parity-dump-tensor-frames N]
                             [--score-thre X] [--ref-time-source now|front_stamp]

The stock file is autoware_tensorrt_bevformer/config/bevformer.param.yaml. It is handed to the node launch through the existing argument `param_file:=<out.yaml>`
(bevformer.launch.xml; the launch also passes model_params.{engine_file, onnx_file, auto_convert, workspace_size, precision} and post_process_params.debug_mode as launch arguments AFTER
the file, so `precision:=fp32` and the other launch arguments win over the file: that is why this tool has no --precision). The stock launch does not set use_sim_time and has no argument
for it: a replay on a bag stamped in 2019 needs sim time (docs/phase3/bevformer-design.md 6), i.e. the replay harness' own launch file. No launch file changes here.
Keys added (the parameters TRTBEVFormerNode declares in code, docs/phase3/bevformer-backend.md 3; each only when given, otherwise the node's default applies):
    backend: tt                                  (with --backend tensorrt the key is not written: the stock node)
    tt.request_timeout_ms: <--timeout-ms>        NO default in the node: it stops without it (the deadline has to come from a round-trip measurement against the server)
    tt.server_url: <--server-url>                default of the node: http://tt-model-bevformer-p150-default:20000
    tt.warmup_timeout_ms: <--warmup-timeout-ms>  default of the node: 20000
    tt.image_format: <--image-format>            default of the node: jpeg (the lossy deployment pass); npy / png = lossless (the accuracy pass)
    tt.jpeg_quality: <--jpeg-quality>            default of the node: 95
    tt.png_compression: <--png-compression>      default of the node: 1
    tt.stream_id: <--stream-id>                  default of the node: <node fqn>-<start ms>-<pid>, unique per node process (a fixed id lets a restarted node inherit the history)
    tt.ego_names: <--ego-names>                  default of the node: node (the node's can_bus slots go to the server under the swapped names, so the network gets what TensorRT gets)
    tt.send_timestamp: true                      (only with --send-timestamp; default false: the stock node never restarts its history on a time gap)
    tt.parity_dump_dir: <--parity-dump-dir>      default of the node: empty = off (a parity pass: the stock host path runs on the CPU too, about 180 ms per frame)
    tt.parity_dump_tensor_frames: <N>            default of the node: 2 (the first N frames also get the whole float image tensor, 68 MB each)
Key of the STOCK file that may be changed (for either backend, so that both nodes of a comparison run with the same value):
    post_process_params.score_thre: <--score-thre>   (the accuracy pass runs both nodes at 0.1 and applies the 0.2 band offline)
Key added to the file for EITHER backend (the node declares it in code, default `now` = the stock behaviour):
    ref_time_source: <--ref-time-source>             `now`: the TF reference time is the node's clock at the callback (about 0.57 s after the key frame at 2 Hz, with about 12 ms of jitter);
                                                     `front_stamp`: the front camera's stamp (deterministic, the same in every run and backend). It moves the LIDAR_TOP frame and so the number of
                                                     BEV cells each camera sees (the TT server refuses a camera above 6,144; docs/phase3/bevformer-backend.md 7). Both nodes of a comparison must use the same value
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
    ap.add_argument("--stream-id", default=None)
    ap.add_argument("--ego-names", choices=("node", "training"), default=None)
    ap.add_argument("--send-timestamp", action="store_true")
    ap.add_argument("--parity-dump-dir", default=None)
    ap.add_argument("--parity-dump-tensor-frames", type=int, default=None)
    ap.add_argument("--score-thre", type=float, default=None)
    ap.add_argument("--ref-time-source", choices=("now", "front_stamp"), default=None)
    args = ap.parse_args(argv)
    name = "make_tt_bevformer_param"
    tt_flags = [args.server_url, args.timeout_ms, args.warmup_timeout_ms, args.image_format, args.jpeg_quality, args.png_compression, args.stream_id, args.ego_names,
                args.parity_dump_dir, args.parity_dump_tensor_frames]
    if args.backend == "tensorrt" and (any(v is not None for v in tt_flags) or args.send_timestamp):
        sys.exit(f"{name}: tt.* options given with --backend tensorrt")
    if args.backend == "tt" and args.timeout_ms is None:
        sys.exit(f"{name}: --timeout-ms is required with --backend tt: the node stops without tt.request_timeout_ms (no default: the draft deadlines of the other tt backends were "
                 "too short for the real servers; docs/phase3/bevformer-design.md 8.1 suggests 450 ms for the 2 Hz stream and 3000 ms for a lossless pass at 0.2x)")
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
    if args.parity_dump_dir is not None and not args.parity_dump_dir.strip():
        sys.exit(f"{name}: --parity-dump-dir must not be empty (leave it out for no dump)")
    if args.parity_dump_tensor_frames is not None and args.parity_dump_tensor_frames < 0:
        sys.exit(f"{name}: --parity-dump-tensor-frames must not be negative (got {args.parity_dump_tensor_frames})")
    if args.score_thre is not None and not 0.0 <= args.score_thre <= 1.0:
        sys.exit(f"{name}: --score-thre must lie in [0, 1] (got {args.score_thre})")
    with open(args.src, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    try:
        params = doc["/**"]["ros__parameters"]
        params["post_process_params"]["score_thre"]
        params["post_process_params"]["class_names"]
        params["data_params"]["CAM_NUM"]
        params["model_params"]["bev_h"]
    except (KeyError, TypeError):
        sys.exit(f"{name}: {args.src} has no /**: ros__parameters: with data_params.CAM_NUM, model_params.bev_h and post_process_params.{{score_thre, class_names}} (is it bevformer.param.yaml?)")
    if params.get("backend", "tensorrt") != "tensorrt" or "tt" in params:
        sys.exit(f"{name}: {args.src} already sets backend={params.get('backend')!r} / tt={params.get('tt')!r}, expected the stock file")
    tt = {}
    if args.timeout_ms is not None:
        tt["request_timeout_ms"] = args.timeout_ms
    if args.server_url is not None:
        tt["server_url"] = args.server_url
    if args.warmup_timeout_ms is not None:
        tt["warmup_timeout_ms"] = args.warmup_timeout_ms
    if args.image_format is not None:
        tt["image_format"] = args.image_format
    if args.jpeg_quality is not None:
        tt["jpeg_quality"] = args.jpeg_quality
    if args.png_compression is not None:
        tt["png_compression"] = args.png_compression
    if args.stream_id is not None:
        tt["stream_id"] = args.stream_id
    if args.ego_names is not None:
        tt["ego_names"] = args.ego_names
    if args.send_timestamp:
        tt["send_timestamp"] = True
    if args.parity_dump_dir is not None:
        tt["parity_dump_dir"] = args.parity_dump_dir
    if args.parity_dump_tensor_frames is not None:
        tt["parity_dump_tensor_frames"] = args.parity_dump_tensor_frames
    changes = []
    if args.ref_time_source is not None:
        params["ref_time_source"] = args.ref_time_source
        changes.append(f"ref_time_source={args.ref_time_source}")
    if args.score_thre is not None:
        params["post_process_params"]["score_thre"] = args.score_thre
        changes.append(f"post_process_params.score_thre={args.score_thre}")
    if args.backend == "tt":
        params["backend"] = "tt"
        params["tt"] = tt
        changes.insert(0, "backend=tt")
        changes += [f"tt.{k}={v}" for k, v in tt.items()]
    note = ", ".join(changes) if changes else "no change"
    with open(args.dst, "w", encoding="utf-8") as fh:
        fh.write(f"# generated by make_tt_bevformer_param.py from {args.src}: {note}\n")
        yaml.safe_dump(doc, fh, default_flow_style=False, sort_keys=False)
    print(f"{name}: wrote {args.dst} ({note})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
