# Phase 3c: the TensorRT baseline of the camera 3D detector BEVDet (`autoware_tensorrt_bevdet`) on the RTX 5090

Written 2026-11-22 on Machine 1 (RTX 5090, driver 580.126.18, CUDA 12.8, TensorRT 10.8.0.43). Nothing here touched the Tenstorrent chip, a TT server or `tt-smi`.
Tags: **VERIFIED** = seen in command output or source during this task; **REPORTED** = read in a document, not re-checked; **INFERENCE** = deduced, not tested.
Raw outputs (outside git): `$TTAW_HOME/tmp/p3c/` (`smoke_*` result directories with `run*.jsonl`, `run*.node.log`, `report.txt`, `report.json`, `env.txt`; `smoke_*.console`; `node1_firstever.log`, `run1_firstever.jsonl` for the very first run; the source copy used for the scratch fix is `smoke_fixed/ws/src/`).

## 1. Verdict

**The TensorRT baseline works on the RTX 5090 (sm_120), with one stock defect that makes it unreliable.** VERIFIED:

- The stock prebuilt node of the image (`/opt/autoware/autoware_tensorrt_bevdet`, `bevdet_vendor`) builds its engine from `bevdet_one_lt_d.onnx` on sm_120 (fp16: 72 to 74 s, 160 MB; fp32: 37 s, 333 MB), loads it, and publishes `DetectedObjects` for the TT package's synthetic six-camera sample.
- The vendor library carries **only `sm_52`** (7 cubins, 7 PTX `.version 8.7`, no sm_120 SASS and no sm_120 PTX). It runs on sm_120 through driver PTX JIT (first frame after a fresh container 2.05 to 2.34 s, then 18 to 19 ms for the first frame with a warm JIT cache; steady state 3.3 ms).
- **The sm_52-PTX kernels are numerically right.** The fp32 engine (TensorRT's default TF32 math) reproduces the TT package's fp32 CPU reference to 0.0002 in score and 1 mm in centre on all 10 reference boxes, with no extra box. The fp16 engine (the node's default) differs from that reference by more (section 6); that is fp16 precision, not a kernel fault (INFERENCE for the cause; the fp32 match is the evidence).
- **Stock defect, not specific to sm_120 (INFERENCE for the arch part; the mechanism is read in source, the effect is measured):** the node leaves `ego2global_rot` / `ego2global_trans` of its inference input uninitialised, and after some node starts the BEV temporal fusion produces no detections at all. Stock node: **6 of 18 starts** (fp16) published 0 objects on every frame (2 starts) or on every frame after the first (4 starts). Every other start was bit-identical to every other. A scratch copy of the node with two initialising lines: **0 of 18 fp16 starts and 0 of 2 fp32 starts failed**, and its output is bit-identical to the stock node's good starts (section 5). The stock package is unchanged; the fix is only in a scratch workspace.
- Another stock defect: every stop of the node by SIGINT ended in `free(): invalid pointer` (exit -6, or -11): 39 of 39 stops in the seven smoke-script series (stock and scratch node). Cause INFERENCE: `~TRTBEVDetNode` does `delete imgs_dev_` on a `cudaMalloc` pointer.

## 2. What was run

`scripts/autoware/bevdet_trt_smoke.sh` (new), with `bevdet_synth_pub.py` (rclpy feeder and recorder) and `bevdet_smoke_report.py` (host-side evaluation). Reproduces everything of sections 4 to 6 from nothing:

```
scripts/autoware/bevdet_trt_smoke.sh --runs 2 --frames 12 --fresh-engine     # ~3.5 min, fetch + engine build + 2 node starts
scripts/autoware/bevdet_trt_smoke.sh --runs 10 --frames 4 --period 1.0       # restart statistics (the defect of section 5)
scripts/autoware/bevdet_trt_smoke.sh --precision fp32 --runs 2               # the fp32 engine
scripts/autoware/bevdet_trt_smoke.sh --node-env MALLOC_PERTURB_=1 ...        # heap-content experiment
```

VERIFIED: the script was run end to end from an empty `AUTOWARE_DATA` (download with sha256 check, sample fetch, container, engine build, two node starts, report): 2m20s, 10 of 10 frames per start, 10 of 10 frames bit-identical between the two starts (that start pair happened to be a good pair).

Steps of the script, and the Phase 0 conventions it follows (VERIFIED against `docs/phase0/autoware.md` and `scripts/autoware/run.sh`):

- Real rootless Docker through `scripts/env.sh`; the container is started by `run.sh` (GPU through CDI, `CUDAARCHS=120`, `$AUTOWARE_DATA` mounted at `/root/autoware_data`). The container name is `ttaw-p3c-smoke`; the workspace is a scratch directory, never `aw_ws` or `aw_ws_tt`, so the prebuilt packages of the image are what runs.
- The weights are at `$AUTOWARE_DATA/ml_models/tensorrt_bevdet/`, where the launch file's `data_path` default (`$(env HOME)/autoware_data/ml_models`) + `model_path` default (`.../tensorrt_bevdet`) points, fetched like `scripts/data/fetch_ml_models.sh` does it (`hf download AutowareFoundation/<repo> --revision <pin> --local-dir ...`; the bundle is not yet listed in that script, which this task did not edit). Engines are written next to the ONNX (Phase 0 "Engine caching"); the bundle's own `.gitignore` ignores `*.engine`. No engine, weight or log is in git.
- Deviation from Phase 0: `scripts/autoware/build_trt_engines.sh` cannot pre-warm this engine, because the node has no `build_only` mode. It builds the engine in its constructor path after it has received all six `camera_info` and the TF (section 3), so the smoke script lets the node do it (`--fresh-engine` moves an existing engine aside and restores it if the new one is not good).

## 3. The weights, the node and the vendor library (what they do)

VERIFIED unless tagged.

**Weights.** `AutowareFoundation/tensorrt_bevdet` at `391466349a1b39c93b9865364a8088110ca8d97b`: `bevdet_one_lt_d.onnx` 304,801,539 B, sha256 `47f156cb63ca97fa1d47b5d46eba648d4bbe71c95a08af14d3d0fdf53d800d77` (equals the pinned LFS oid), `deploy_metadata.yaml` (`version: v1.0`), `README.md`, `.gitignore`. The downloaded `README.md` of the bundle states the model is BEVDet-R50-4DLongterm-Depth (REPORTED, not checked against training).

**Source read.** Node: `perception/autoware_tensorrt_bevdet` of autoware_universe `9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd` (`$TTAW_HOME/tmp/universe-9ceaccf-shallow`); the package's launch and config files have the same md5 as the ones installed in the image. Vendor library: `bevdet_vendor` tag `0.2.1` (`dd65290a01a6b330b2e596a1d2dd95a22f400ea9`, as pinned in `phase0.repos`), cloned to `$TTAW_HOME/tmp/p3c/src/bevdet_vendor`. That the image's `libbevdet_vendor.so` was built from exactly this tag is INFERENCE (same pinned tag and the same kernel names; the binary was not rebuilt and compared).

**Engine build (`BEVDet::exportEngine`).** ONNX parsed with `nvonnxparser`; flags: `kEXPLICIT_BATCH`, `kFP16` only when `precision: fp16` (the node's default, `config/bevdet.param.yaml`), otherwise none (TensorRT enables TF32 by default, as in Phase 0 finding 1); workspace memory-pool limit `3UL << 32` = 12 GiB; one optimisation profile (12 inputs: `images` 6x3x900x400, `mean`, `std`, `cam_params` 1x6x27, `ranks_depth/feat/bev` min 200000 / opt 356760 / max 370000, `interval_starts/lengths` 8000 / 13360 / 14000, `adj_feats` 1x8x80x128x128, `transforms` 1x8x6, `flag` 1x1); **no timing cache, no calibration, no int8**. Plugins (four creators, `REGISTER_TENSORRT_PLUGIN`, linked into `libbevdet_vendor.so`, no separate plugin library): Preprocess, BEVPool (BEVPoolv2), AlignBEV, GatherBEV; they honour a global `bevdet_precision` flag set from the node's `precision` (fp16 or fp32). The build log shows ~64 `gather : fp32` and 3 `gather : fp16` lines and two harmless `IElementWiseLayer ... Half ... Float` warnings.

**Engine file naming.** The launch file passes `engine_path = $(var model_path)/$(var model_name).engine`; the node appends `_fp16.engine` or `_fp32.engine` to that string, so the file is **`bevdet_one_lt_d.engine_fp16.engine`** (and `...engine_fp32.engine`) in `ml_models/tensorrt_bevdet/`. If the file exists it is loaded, otherwise it is built; there is no staleness check against the ONNX and no `.json` profile file.

**Start-up.** The node declares parameters, subscribes to the six `camera_info` topics (SensorDataQoS) and, on each, looks up `base_link <- <camera frame_id>` at `Time(0)`; only when all six succeeded (poll every 100 ms, camera_info taken once per camera) it builds the model: `InitViewTransformer` (CPU frustum voxelisation, ~10 ms, 355,907 valid points, 12,498 BEV cells for the sample rig), engine build or load, buffers (19 bindings); only then it subscribes to the six images.

**Per frame (`TRTBEVDetNode::callback` and `BEVDet::DoInfer`).** Six `sensor_msgs/Image` with an `ApproximateTime` synchroniser (queue 10, `bgr8`), each cloned and, if not 1600x900, resized (CPU) -> `cvtColor` BGR2RGB, one `cudaMemcpy` host to device per camera, a `convert_RGBHWC_to_BGRCHW` kernel -> `DoInfer`: device copy of the images, camera parameters (intrinsics, post-rotation, camera-to-ego) copied, previous BEV features and 3x3 BEV transforms copied from the 8-frame history (`adjFrame`), `executeV2` (resize/crop/normalise plugin, ResNet-50 + FPN image encoder with depth net, BEVPool lift-splat, history alignment and fusion plugins, BEV encoder and CenterPoint-style head), the current BEV feature is saved into the history, `PostprocessGPU` (BEV decode, radix sort, scale-NMS with rotated IoU on the GPU), `cudaDeviceSynchronize`. The node keeps boxes with score >= `post_process_params.score_threshold` (0.2), maps the 10 nuScenes classes to Autoware labels (construction_vehicle, barrier, traffic_cone become UNKNOWN), publishes `DetectedObjects` on `~/output/boxes` (frame `base_link`, stamp of the front image, `QoS(1)`, reliable). The stamp spread of the six images is not checked beyond the synchroniser.

**Temporal fusion as deployed.** The node never sets `scene_token` (stays ""), never sets the ego pose, and the inference input is built with `camParams(intrinsics, rotations, translations)`, whose converting constructor leaves `ego2global_rot`, `ego2global_trans` and `timestamp` uninitialised (Eigen's `Quaternion()` and `Translation()` constructors are empty: seen in the image's headers). `adjFrame` starts zeroed; the first frame is processed with `flag = 1` and an all-zero history, and then fills all 8 history slots with its own BEV feature. With the same (garbage) value in the current and every history slot the 'current to adjacent' transform is meant to be the identity; that is the section-5 defect.

## 4. The sm_120 verdict for the vendor library

VERIFIED (`cuobjdump` inside the container, `env.txt`):

| | |
| --- | --- |
| `libbevdet_vendor.so` (2,954,056 B) | 7 cubins `sm_52`, 7 PTX `.target sm_52` `.version 8.7`; no other architecture |
| kernels in it | preprocess (float, half), `convert_RGBHWC_to_BGRCHW`, BEVPool v2 (4 type combinations), AlignBEV (4), copy_feat (2), BEV decode, box assign, `NmsKernel`, `RotatedNmsKernel`, `RotatedNmsWithIndicesKernel`, IoU/overlap kernels, plus CUB radix sort and Thrust tabulate kernels |
| runs on sm_120? | **yes, through driver PTX JIT** (sm_52 cubins cannot run on sm_120; the PTX is JIT-compiled by the driver) |
| consequence for latency | first frame of a fresh container: engine part 133 to 179 ms, post-processing 1.90 to 2.17 s (total 2.05 to 2.34 s in the eight cold first frames seen, one per series); with the JIT cache of that container warm (`/root/.nv/ComputeCache`, lives as long as the container) the first frame is 18 to 19 ms. A production deployment should persist the cache or rebuild the vendor library for sm_120; **rebuilding was not needed and was not done** (the fallback `CMAKE_CUDA_ARCHITECTURES=120` scratch build of the vendor library was not tried) |
| the rest | TensorRT's own kernels in the engine come from TensorRT 10.8 (native sm_120); the four plugins are inside the library above, so they are JIT'ed too |

Phase 0 already recorded that this library is sm_52-only and that the BEV plugins had not been exercised (`docs/phase0/autoware.md`, "CUDA architectures" and finding 3); this task exercised them.

## 5. Determinism, and the defect of the stock node

Method: start the node, feed the same 4 to 12 frames (the same sample, all six cameras, stamps increasing, one frame per 1 to 2 s), record every published message at full precision (`run*.jsonl`), stop the node, start it again, compare frame by frame, field by field, with exact equality (`bevdet_smoke_report.py`). Engine: the fp16 engine of the first fresh build in each series.

| series (fp16, stock node unless noted) | starts | starts with output on every frame | starts with 0 objects on every frame after the first | starts with 0 objects on every frame |
| --- | ---: | ---: | ---: | ---: |
| `smoke_fp16_main` (3 starts, 12 frames) | 3 | 2 | 1 | 0 |
| `smoke_restart10` (10 starts, 4 frames) | 10 | 7 | 1 | 2 |
| `smoke_perturb` (`MALLOC_PERTURB_=1`, 4 starts) | 4 | 2 | 2 | 0 |
| first-ever run (first start in the first container) | 1 | 1 | 0 | 0 |
| **stock total** | **18** | **12** | **4** | **2** |
| scratch node with the two-line fix (`smoke_fixed`, 12 starts + `smoke_fixed_perturb`, 6 starts with `MALLOC_PERTURB_=1`) | 18 | **18** | 0 | 0 |

- **Every start with output (11 stock starts of the three series on one engine, 18 scratch-fix starts; the first-ever run used another engine and is excluded from the comparison) is bit-identical, on all frames, to every other one** (exact equality of label, score, position, quaternion, size, twist; max abs difference 0.0), including between the stock and the scratch node. Frame 0 (empty history) and frames 1..N (history) differ from each other, as they should (`run1`: frame 0 and frame 1 differ, frames 1..11 are identical to each other because the input does not change).
- The failing starts are not near-misses: the node's own log prints `Detected 0 objects` from the engine's heads (not a post-filter effect).
- Mechanism (INFERENCE, consistent with all of the above, not traced in a debugger): with garbage in `ego2global_*` the current-to-adjacent transform is garbage or NaN for a start whose heap happened to contain such bytes at that address, which depends on allocation history before the node object is created; the alignment kernel then feeds nothing usable into the BEV encoder. The pattern 'frame 0 fine, later frames empty' fits a first frame with an all-zero history (the garbage multiplies zeros); 'all frames empty' fits a first frame where the garbage already poisons the current frame's own transform. The scratch fix initialises `ego2global_rot` to identity and `ego2global_trans` to zero right after the `camParams(...)` line of `initModel()` in `bevdet_node.cpp` and gave output in 20 of 20 starts (18 fp16 + 2 fp32), against 12 of 18 for the stock node, which is the evidence for the cause.
- A fix for a production node belongs in the overlay (a new patch), not in this scratch copy. Not done here.

## 6. Numbers

Single machine, one engine per precision, one sample, the GPU shared with RViz (about 0.8 GB). Not statistics.

**Engine.**

| | fp16 (node default) | fp32 (TF32 default) |
| --- | ---: | ---: |
| build time, node log 'initialization completed' to engine file written | 71.8 s (first run), 74.1 s (smoke, `--fresh-engine`), ~72 s (from-scratch run) | 37.0 s |
| size | 160,055,988 / 160,439,412 / 159,904,500 B (three builds: **not bit-reproducible**, as Phase 0 saw for CenterPoint) | 332,608,796 B |
| node ready (engine loaded, buffers allocated) after the build | +0.4 s | +0.6 s |
| start with an existing engine, feeder to first subscriber | 1.0 s | 1.3 s |

**Per frame, steady state** (the node's own `DoInfer` lines: `TRT-Engine` = `executeV2` call, `Postprocess` = decode + sort + NMS, `Inference` = from the device copy to after `cudaDeviceSynchronize`, so a wall time to completion; `n` = frames 2..N of a start):

| | TRT-Engine median (max) | Postprocess median | Inference median (max) |
| --- | ---: | ---: | ---: |
| fp16, `smoke_fp16_main` start 1 (n=11) | 2.80 ms (3.19) | 0.49 ms | 3.32 ms (3.93) |
| fp16, `smoke_fp16_main` start 3 (n=11) | 2.80 ms (5.77) | 0.44 ms | 3.26 ms (6.24) |
| fp32 (TF32), `smoke_fixed_fp32` start 1 (n=11) | 7.94 ms (8.92) | 0.47 ms | 8.53 ms (9.53) |

First frame of a start: fp16 cold (new container, empty JIT cache) 2,046 to 2,339 ms (7 series); warm 18.3 to 19.0 ms (second and later starts in a container); fp32 cold 2,050 ms, warm 18.0 ms.

**Node callback time.** The node does not log it. The closest measurement is the feeder's probe subscriber on the image published last in a frame: time from its arrival to the node's output message, **median 10.6 to 12.4 ms** (fp16, three series, 10 to 12 frames each; max 42 ms) and 17.3 ms (fp32). INFERENCE grade: it contains the probe's own deserialisation and the receive path, and includes the CPU `clone`/`cvtColor`, the six host-to-device copies, `DoInfer` and the publish; it excludes the DDS delivery of the six 4.3 MB images. The first frame after a cold start was 3,240 ms / 2,256 ms by the same measure.

**Not measured:** throughput at the real camera rate. The Python feeder needs 1.23 s per frame just to publish six 1600x900 `bgr8` images (`publish_call_ms`), so the sent-to-output latency of 1.24 to 1.28 s in the results is the feeder's, not the node's, and no frame rate above about 0.8 Hz was run. GPU memory of the node was not recorded.

**Agreement with the TT package's fp32 CPU reference** (`synthetic_6cam.reference.json`, 10 boxes, produced on a fresh stream, decode threshold 0.1; the node publishes score >= 0.2, all 10 reference boxes are above that). Frame 0 of the first start (empty history, like the reference), matching per reference box the nearest published box of the same Autoware label within 1 m:

| engine | published | matched | score diff (min / max) | centre xy distance (max) | yaw diff (max) | unmatched published |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| fp32 / TF32, scratch-fix node | 10 | 10 / 10 | -0.0002 / 0.0 | 0.001 m | 0.0005 rad | none |
| fp16 (default), stock and scratch node | 11 | 10 / 10 | -0.266 (truck) / +0.078 (bicycle) | 0.177 m (truck) | 1.363 rad (truck) | one UNKNOWN box at (-21.2, -2.2), score 0.22 (not in the reference, which keeps every box >= 0.1) |

fp16 details (from `report.txt`): scores of the cone, three cars, pedestrian and first bicycle within -0.036 to -0.001, bus -0.136, z of boxes 0.02 to 0.62 m lower than the reference, the truck's yaw is 78 degrees off and its score 0.45 against 0.72. So on this synthetic test pattern the fp16 TensorRT baseline is **not** within a tight tolerance of fp32; any TT-versus-TensorRT comparison should state which engine it uses, and a 0.2 publication threshold sits between a 0.22 box and the 0.2 cut (an object that can appear or vanish with precision). The sample is an optimised test pattern, not a real scene (the package README says so): these numbers say nothing about accuracy on driving data.

## 7. How the sample was fed

Published by `bevdet_synth_pub.py` inside the container on the launch file's default topics (`/nuscenes/<CAM>/image`, `/nuscenes/<CAM>/camera_info`, output `/bboxes`), the real topics of the node's own launch, not Autoware's camera topics. Images: the six PNGs of `changh95/bevdet-p150@f9463c446e1544a81887156e2df784561d34e84e` (`code/tt_bevdet/samples/synthetic_6cam/`), 1600x900, sent as `bgr8` with one stamp per frame; `camera_info.k` from `code/tt_bevdet/calib/synthetic_6cam.json` (`intrinsics`), `frame_id` = camera name; a latched `/tf_static` `base_link -> <camera>` from `T_ref_from_camera` (camera optical frame to `base_link`, which is what the node's `lookupTransform("base_link", frame)` returns). `camera_info` is published at 2 Hz from the start; frames are held back until all six image topics have a subscriber (the node subscribes only after its engine is ready). Sha256 of the sample files: `sample/SHA256SUMS` in each result directory. The calibration preset is the one the TT package's reference was made with, so the reference comparison of section 6 is meaningful; PandaSet data were not used here.

## 8. What was not done

- The vendor library was not rebuilt for sm_120 (PTX JIT worked, so the scratch rebuild was not needed); the node was rebuilt once, in a scratch workspace (`smoke_fixed/ws`, host code only), only for the section-5 experiment.
- No other GPU or driver, no other TensorRT version, no fp16 engine built with a different workspace or tactic set, no timing-cache experiment.
- The defect of section 5 was not traced with a debugger or sanitizer (no `ego2global` value was printed); the cause is the source reading plus the fix experiment.
- The shutdown abort (`free(): invalid pointer`) was not investigated beyond the log line and the source.
- No real camera data (PandaSet bags), no rate test, no TT server, no comparison against TT output, no integration with `autoware_launch`.
- `scripts/data/fetch_ml_models.sh`, `build_trt_engines.sh`, the overlay and `PLAN.md` were not edited.

## 9. Files

New: `scripts/autoware/bevdet_trt_smoke.sh`, `scripts/autoware/bevdet_synth_pub.py`, `scripts/autoware/bevdet_smoke_report.py`, this page. Outside git: weights and both engines under `$AUTOWARE_DATA/ml_models/tensorrt_bevdet/` (the fp32 engine, 333 MB, can be deleted), everything else under `$TTAW_HOME/tmp/p3c/`.
