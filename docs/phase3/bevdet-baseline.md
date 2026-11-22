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

## 10. Real-bag TensorRT passes (Phase 3c, lane A; run 2026-11-22 02:20 to 02:43 UTC)

Written after the recon sections above; sections 1 to 9 are unchanged. Tags as above. Chip-free: the 5090 only; no TT server, no `tt-smi`, nothing in `aw_ws` or `aw_ws_tt` was written. Timing numbers are informative only (the owner's RViz container, about 0.8 GB of the GPU, and two other lanes' containers were running next to these runs; host load average 1.9 to 3.9 on 32 logical CPUs).
Raw outputs (outside git): `$TTAW_HOME/logs/phase3c/trt_prep/` (one directory per cell `p<seq>_<precision>_t<threshold>_r<n>`, `matrix.log`, `negctl_p019_nogpu/`, `analysis/`). Scripts were run from a frozen copy, `$TTAW_HOME/tmp/p3c/frozen/20261122T022026Z` (tree sha256 `990d685a...34f4`).

### 10.1 What was built (new files, `scripts/autoware/`)

| File | Role |
| --- | --- |
| `replay_bevdet.sh` (host), `replay_bevdet_inside.sh` (container, one attempt), `replay_bevdet.launch.xml` | the replay harness in the style of `replay_yolox*.sh`: one container, **node first**, the **whole** bag with `ros2 bag play` (no `--start-offset`), wall time, no `/clock`, recorder, guard, provenance; `--compare` runs `compare_detections.py --topic /bboxes` |
| `bevdet_recorder.py` | container-side probe: `bboxes.jsonl` (every `DetectedObjects` message at full precision, header stamp, wall receive time) and `images.jsonl` (receive time and header stamp of every input image of the six cameras, read from the CDR bytes without deserialising) |
| `bevdet_trt_guard.py` | stdlib only: `verdict` (the guard), `retries`, `summary`, `compare` (exact identity in any order, matching, pair errors; `--a-min-score/--b-min-score`, `--any-class`), `selftest` (18 checks pass) |
| `p3c_common.sh` | provenance block, engine path, read-only TT health check (hook) |
| `bevdet_trt_prep.sh` | the matrix of this section (`run`) and its analysis (`analyze`) |

**Command line.** `source scripts/env.sh; TTAW_SIM_ALLOW_OTHER_STACKS=1 scripts/autoware/replay_bevdet.sh $TTAW_HOME/data/bags/pandaset_019_bevdet --backend tensorrt [--precision fp16|fp32] [--score-threshold 0.1] [--out DIR] [--label L] [--max-attempts 10] [--no-gpu (negative control)]`. The tt hook: `--backend tt --param-file F [--tt-url URL] [--rate 0.2 --settle 10]`; `F` is made by lane B's `make_tt_bevdet_param.py` and passed through **unchanged** (it excludes `--precision` and `--score-threshold`); the harness then forces a `--no-gpu` container with `CUDA_VISIBLE_DEVICES` empty, uses `aw_ws_tt`, waits for the log line `bevdet tt: ready`, never retries and starts a host-side sampler of GPU compute apps. The tt path was only dry-run (argument plumbing); it was **not** run (no patched package was used, nothing to serve).

**Output layout of a run directory** (what other lanes read): `replay_bag/` = rosbag2 sqlite3 of `/bboxes` (`autoware_perception_msgs/DetectedObjects`, storage time = wall receive time; **the format `compare_detections.py` reads**: `compare_detections.py --run L=<run dir> --topic /bboxes`, or `replay_bevdet.sh --compare --out DIR --run L=<run dir> ...`), `bboxes.jsonl`, `images.jsonl`, `node.log`, `node_log_at_end_of_play.txt` (snapshot before the shutdown), `node_shutdown.txt`, `bevdet_param.yaml` (the file used; `param_diff_vs_stock.txt` shows the diff to the stock one), `bevdet_params_effective.yaml` (`ros2 param dump` at the end), `replay_meta.json`, `run_meta.json`, `retries.json`, `summary.json|txt`, `provenance.txt`, `attempts/<aK>/` (every attempt with its `verdict.json`).

**Provenance of these runs** (`provenance.txt`, VERIFIED): image `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0`, image id `sha256:75e77219...a9f3`, repo digest `sha256:0a807380...612c`; node binary md5 `9d0d8df4fbde84a26394a945d6a48ceb`, component library md5 `ae7c60fa5ff4b967e72a5d488f19ac77`, `libbevdet_vendor.so` md5 `798ba1c990177162e13dfbb2826364f7`; ONNX sha256 `47f156cb...0d77`; **fp16 engine md5 `fd6c2f5af7521169c077dac3b9542aa5` (160,439,412 B, one engine for every fp16 run: engines are not bit-reproducible between builds, so the md5 is the identity of this baseline), fp32 engine** 332,608,796 B; bags: 019 db3 sha256 `12df4fb2...1f13`, 090 as in `bevdet-bag.md`; params = the stock `bevdet.param.yaml` with only `precision` and/or `post_process_params.score_threshold` changed (the node's effective parameters confirm the values).

### 10.2 The harness facts that matter for the TT runs (all VERIFIED unless tagged)

- **Lead-in is long enough for a TensorRT start with an existing engine and too short for an engine build.** Node ready (`Successfully created bevdet!`) 0.51 to 0.81 s after `Camera Info and TF Transform Initialization completed!`; the first image reaches the probe 8.9 to 9.2 s later (slack, all 10 cells). A cold engine build takes 37 s (fp32) to 74 s (fp16, section 6), so the harness **refuses** a missing engine (exit 3). For a tt node the lead-in has to cover the warm-up request (design 5.4, deadline up to 10 s, first request with a new calibration 0.2 to 1.6 s on the card): **INFERENCE: it fits if the warm-up is under about 9 s; if the log shows `bevdet tt: ready` later than the first image (`lead_in_slack_s` in `summary.json` is negative), the bag must be converted with a longer `--bevdet-lead-s`**.
- **The first frame of a node in a fresh container costs about 2 s (JIT of the sm_52 PTX, section 4) and loses 4 of the 15 outputs.** The prime attempt on a cold cache gave **11 of 15** outputs (`$TTAW_HOME/tmp/p3c/h/test2/attempts/a0_prime`). The harness therefore mounts a persistent CUDA cache (`$TTAW_HOME/cache/nv_compute_cache`, 3.4 MB after the prime) and runs an unscored prime attempt when it is empty; with the warm cache the first frame is 18 to 30 ms (`Inference first`). This is a deliberate deviation from "as deployed on a fresh machine" and the same for every TT-versus-TensorRT run. The 10 cells of this section all ran with the warm cache; the prime attempt is outside `trt_prep/`.
- **The stock node still aborts at SIGINT** (`munmap_chunk(): invalid pointer` or `free(): invalid pointer`; exit code -6 in 8 of the 10 final stops, -11 in 2). The harness snapshots the log and parameters before it stops the node, so the abort does not touch a result.
- **The node's callback time cannot be read from outside.** The node logs none, and the six-image `ApproximateTime` synchroniser (queue 10, the bag's 81 ms stamp spread against a 500 ms period) **holds a set back until the next set arrives**: the output of set k is published 10 to 66 ms after the first image of set k+1 reached the probe (median 13 to 33 ms over the cells), at a median of 433 to 454 ms after the last image of its own set and 513 to 534 ms (max 567 ms) after its first. That delay is the synchroniser's, not the model's. Evidence of the callback size: the vendor's own `Inference` lines (device copy to after `cudaDeviceSynchronize`): **fp16 3.2 to 3.5 ms median (max 4.6), fp32 8.5 to 8.8 ms (max 9.6)** (R2: medians per cell over the 15 `Inference` lines), `TRT-Engine` 2.8 and 8.0 ms, `Postprocess` 0.4 to 0.5 ms; the host part of the callback (clone, `cvtColor`, six host-to-device copies, publish) is **not measured here**. The earlier smoke measurement (10.6 to 12.4 ms) used a feeder with identical stamps and is the only whole-callback figure. Against the 500 ms period: **15 of 15 outputs in every cell and every accepted attempt, no set lost, output period (receive times) p50 491.6 to 500.5 ms, p99 502.0 to 525.0 ms, max 525.0 ms** (input period 499.75 to 500.33 ms).
- **Both bags give 15 outputs from 16 key frames** (frames 0 to 70; the last set is held back), as the bag document says.

### 10.3 The guard and its statistics (lead decision D1)

The guard accepts an attempt that gives exactly 15 messages and at least one detection after frame 0; otherwise the node is restarted (same container, whole bag again, the failed attempt kept under `attempts/`). Counts of the 10 cells (`retries.json` per cell, scored attempts only):

| bag | scored attempts | discarded | all frames empty | frame 0 normal, frames 1..14 empty | cells that needed a retry |
| --- | ---: | ---: | ---: | ---: | --- |
| 019 | 5 | **0** | 0 | 0 | none |
| 090 | 13 | **8** | 3 | 5 | `fp16_t0.2_r2` (4 retries), `fp16_t0.1_r2` (3), `fp32_t0.1_r1` (1) |
| total | 18 | 8 (44 %) | 3 | 5 | |

- Every discarded attempt was the section-5 signature (the vendor line `Detected 0 objects` on 14 or 15 of 15 frames); **no accepted attempt had a single `Detected 0 objects` line, and no attempt of either kind had a node death before the end of play or a short count; apart from the SIGINT shutdown abort that ends every attempt (`process has died ... exit code -6` or `-11`, 10.2) the only warning-class log lines of any of the 18 attempts are 3 `Transform lookup failed` warnings (a start-up race, the node recovers on the next camera_info) in the first discarded attempt of `p090_fp16_t0.2_r2`** (VERIFIED from `retries.json`, the per-attempt `replay_meta.json` and `node.log`; re-derived in R2). The guard therefore separates the two modes cleanly on these data. The fp32 engine shows the same defect (1 of 2 attempts on 090), so it is not an fp16 effect.
- **All 8 failures are on bag 090 and none on bag 019** (13 against 5 attempts, so a difference that could be chance at these sizes: Fisher exact two-sided p = 0.036 on 8/13 against 0/5, a tiny sample, not a finding). INFERENCE: the uninitialised bytes depend on the heap history of the process, which includes what the node reads from the bag before the model is built (camera_info content), so a rate per bag is possible; **not tested**. Failures also came in runs of up to four in a row inside one container (restarts are not independent draws). The earlier smoke series (section 5) gave 6 of 18 starts failing; the harness statistic is **8 of 18 over both bags**. The consequence for a TT-versus-TensorRT comparison: the guard needed at most 4 restarts per cell and `--max-attempts 10` was never reached; every retry is in `retries.json`.
- **Retried runs are not different from first-try runs.** `p090_fp16_t0.1_r2` (accepted at attempt 4) and `p090_fp16_t0.2_r2` (attempt 5) contain exactly the same objects as their r1 runs, bit for bit (section 10.4).
- Negative control for D6 (the TensorRT node in a `--no-gpu` container, `negctl_p019_nogpu/`): the node died at its model constructor with `GPUassert: CUDA driver version is insufficient for CUDA runtime version`, 0 outputs. (A tt node must not do this; that is for lane B to show.)

### 10.4 What the TensorRT fp16 baseline does on the two real bags

Counts per frame (objects published, 15 outputs):

| bag, engine, node threshold | objects per frame | median (min to max) | all frames carry boxes | score p50 / p95 / max | boxes with score >= 0.5 |
| --- | --- | --- | --- | --- | ---: |
| 019 fp16, 0.2 | 182 172 122 165 203 169 166 242 204 225 143 133 125 100 163 | 166 (100 to 242), 2,514 total | 15 of 15 | 0.291 / 0.593 / 0.818 | 237 |
| 019 fp16, 0.1 | 225 242 216 210 252 259 220 264 238 253 217 215 233 214 262 | 233 (210 to 264), 3,520 | 15 of 15 | 0.245 / 0.543 / 0.818 | 237 |
| 019 fp32, 0.1 | 254 253 239 243 254 260 242 249 246 252 269 266 241 270 303 | 253 (239 to 303), 3,841 | 15 of 15 | 0.242 / 0.491 / 0.807 | 181 |
| 090 fp16, 0.2 | 63 50 48 46 65 68 69 84 80 104 109 106 93 106 73 | 73 (46 to 109), 1,164 | 15 of 15 | 0.306 / 0.619 / 0.857 | 164 |
| 090 fp16, 0.1 | 133 104 104 132 133 122 118 122 117 136 152 160 154 166 145 | 133 (104 to 166), 1,998 | 15 of 15 | 0.222 / 0.566 / 0.857 | 164 |
| 090 fp32, 0.1 | 100 113 118 114 103 113 97 102 96 91 98 106 94 96 97 | 100 (91 to 118), 1,538 | 15 of 15 | 0.240 / 0.551 / 0.809 | 116 |

- **Every accepted run has boxes on all 15 frames, with 46 to 303 per frame** (the criterion-e degenerate-output guard of the design, "TRT r1 median objects per frame >= 2", is met by a wide margin). **Most are low-confidence**: only 237 of 2,514 (019) and 164 of 1,164 (090) are at 0.5 or above, at most 28 per frame; the 0.2 to 0.3 band holds the bulk. So an object-matching comparison on these bags is dominated by low-score boxes unless a score band is used (the design's `ge0.5` / `ge0.2` bands).
- **Classes (published label, fp16 at 0.2):** 019: PEDESTRIAN 1,077, UNKNOWN 1,089, CAR 228, BICYCLE 94, TRUCK 20, MOTORCYCLE 5, TRAILER 1; 090: UNKNOWN 591, CAR 462, TRUCK 86, PEDESTRIAN 18, BICYCLE 3, MOTORCYCLE 2, TRAILER 2. UNKNOWN is the sum of construction_vehicle, barrier and traffic_cone (the node's mapping): about 43 % of the 019 boxes and 51 % of the 090 boxes. No box has another frame id than `base_link`; every object has a twist.
- **The 0.1 threshold is exposed as the node parameter `post_process_params.score_threshold`** (in the stock `config/bevdet.param.yaml`); the harness writes it into the parameter file and the effective parameters confirm it. At 0.1 the node publishes 1.4 times (019) and 1.7 times (090) as many boxes as at 0.2. **The 0.2 list of a default run equals the >= 0.2 subset of the 0.1 run** (design 8.2 claim, VERIFIED for r1 on both bags: 090 identical in 15 of 15 frames, 019 in 14 of 15 frames with one box that moved by 0.38 m, the NMS effect of the next bullet).
- **Determinism.** Same node, same bag, fresh start (r2 against r1, accepted attempts): **090: bit-identical (all 15 frames hold exactly the same objects with bit-equal fields) at both thresholds. 019: not identical**: at 0.2, 2,514 against 2,513 boxes (one frame has 2 boxes in r1 where r2 has 1, a box pair at (13.2, 37.1) and (12.4, 37.2) against one at (13.9, 36.5)); at 0.1 equal counts but one box moved by 0.38 m (3D; 0.375 m in the BEV plane, same score and label) in one frame (output 4). Everything else is bit-equal (14 of 15 frames at each threshold, raw JSON compared; R2). The four 019 fp16 starts give three distinct outputs: the 0.2 r1 run equals the 0.1 r2 run on the >= 0.2 band, so the 019 difference between a 0.2 run and the >= 0.2 subset of a 0.1 run (above) is this run-to-run variation, not a threshold effect. Recall / precision of r2 against r1 at 0.5 m (same label, all scores): **019 0.9992 / 0.9996 at 0.2 and 1.0000 / 1.0000 at 0.1; 090 1.0000 / 1.0000**; `compare_detections.py` reports the same 0.9992 / 0.9996 (cross-check of the recorded bags and of the two tools). **The published order of the boxes within a frame is not stable** (r1 and r2 bit-equal in published order in only 1 to 11 of 15 frames, though they hold the same objects), so any comparison must be order-independent; the greedy matcher is. INFERENCE for the cause: the GPU NMS and the radix sort of the vendor's postprocess (ties and atomics), a neighbouring-cell NMS winner is the effect the design lists as R6. **Consequence for criterion c8 of the design ("TRT repeat identical"): it fails on 019 by one box in 2,514 and passes on 090**; the floor of any comparison on 019 is therefore below 1.0 by about 0.0008.

### 10.5 fp16 against fp32 on real PandaSet frames (the first real-scene evidence)

fp16 (the as-deployed engine, baseline A) against fp32 (TF32 default, B), both at node threshold 0.1, one run each, matching as in the tool (same label, greedy by score, BEV centre within the radius), the frames paired by stamp (15 of 15):

| bag | radius | recall / precision, all boxes | >= 0.2 | >= 0.3 | >= 0.5 |
| --- | --- | --- | --- | --- | --- |
| 019 | 0.5 m | 0.209 / 0.192 | 0.247 / 0.215 | 0.361 / 0.396 | **0.629 / 0.652** (237 fp16, 181 fp32 boxes) |
| 019 | 1.0 m | 0.282 / 0.258 | 0.331 / 0.286 | 0.472 / 0.500 | 0.878 / 0.917 |
| 090 | 0.5 m | 0.093 / 0.121 | 0.129 / 0.153 | 0.203 / 0.282 | **0.463 / 0.569** (164 fp16, 116 fp32 boxes) |
| 090 | 1.0 m | 0.197 / 0.256 | 0.255 / 0.319 | 0.380 / 0.548 | 0.787 / 0.905 |

- **On real PandaSet frames the fp16 and fp32 TensorRT engines of the same model disagree strongly.** Even the confident boxes (score >= 0.5) match at 0.5 m for only 46 to 65 % of them (recall and precision), and the first frame, which has no history at all (so the temporal path is not the cause), shows the same: frame 0 at >= 0.5 (both lists cut at 0.5 before matching), 019 recall 0.67 / precision 1.00 (12 against 8 boxes), 090 0.58 / 0.58 (12 against 12; 0.67 / 0.67 with the single greedy over all boxes used by the table above). Matched pairs at 0.5 m (all scores): score difference p50 0.066, p95 0.23 to 0.29 (max 0.40 to 0.46), centre p50 0.08 to 0.09 m, **z p50 0.43 to 0.46 m**, yaw difference median (not mod pi) **72.5 deg (019) and 9.6 deg (090)** (44 percent of the 019 pairs and 15 percent of the 090 pairs have the heading flipped by more than 90 degrees; R2), size relative (the largest of the three relative differences l, w, h) p50 0.05 to 0.12. The matched pairs sit at the same place in the plane but differ in height, yaw and size. Ignoring the label barely helps (any-class matching at 0.5 m, all boxes: 019 0.232 / 0.213, 090 0.099 / 0.128; >= 0.5: 0.646 / 0.657 and 0.470 / 0.578), so the disagreement is the boxes themselves, not only the class.
- **The class mix differs.** 019: fp16 has 1,520 UNKNOWN and 1,529 PEDESTRIAN boxes of 3,520, fp32 has 4 UNKNOWN and 3,250 PEDESTRIAN of 3,841 (CAR 292 against 499); 090: fp16 UNKNOWN 952 / CAR 755, fp32 UNKNOWN 3 / CAR 1,402. The fp16 engine predicts barrier, traffic cone or construction vehicle (the three classes the node maps to UNKNOWN; the message does not say which) far more often than the fp32 engine. **Not established: that these are the boxes the fp32 engine labels car or pedestrian** (the earlier wording): R2 found that only 6 percent (019) and 1 percent (090) of the fp16 UNKNOWN boxes >= 0.2 have any fp32 box within 1 m (of those, 48 of 68 are PEDESTRIAN, 13 CAR on 019), so they are mostly extra detections at places where the fp32 engine has none (per-class tables: `bevdet-reference.md` 6b). (The 10 reference boxes of the synthetic sample did not show this: there fp32 matched the package's reference to 0.0002 and fp16 was within 0.036 in score for most boxes, section 6.)
- **Which of the two is closer to the truth is not known**: there is no ground truth here and no reference run in this section. What this says for the comparison design: (1) the **baseline of the exit table is fp16 (D1), and the fp16-versus-fp32 distance is itself large, so the floor F (reference against fp16 TensorRT) is likely to be far below the 0.90 floor-relative limit the DRAFT criteria assume (`max(0.90, F - 0.02)`)** unless the package's CPU reference (not run in this lane) sits closer to fp16 than fp32 does; INFERENCE, to be settled by measuring F; (2) a TT-versus-TensorRT-fp16 comparison on these bags cannot be expected to agree better than the fp32 engine does, which is the "bracket" of D5; (3) the confident-box band (>= 0.5) is the only one where the two engines agree at all (46 to 65 %, 0.79 to 0.92 at 1.0 m), so the band choice moves any pass/fail verdict. The cause (fp16 precision of the image encoder / depth net against a TF32 engine, the FP16 plugins, or the engine build) was not investigated; this task did not test an fp16 engine built another way and did not compare against the reference.
- One run per engine and bag: the fp32 engine's own repeat was not run (the fp16 repeat is bit-identical on 090 and differs by one box on 019, so the fp32 repeat is expected to be of that size, INFERENCE).

### 10.6 What was not done in this section

No tt run, no run with the patched package (`--stack patched` with `backend tensorrt`, the regression run of the patch, is wired but was not run: `aw_ws_tt` belongs to lane B), no CPU-reference run, no 10 Hz bag, no `bevdet_bag_check`-level re-check of the bags (the db3 hashes of the provenance equal those of `bevdet-bag.md`: 019 `12df4fb2...`), no GPU memory record, no run of the harness under CPU load, no test of the stock node's defect rate per bag beyond the 18 attempts above, no look at the first-frame (cold JIT) output of the 090 bag. The tool `compare_detections.py` was used read-only; the additions the design asks for (band `ge0.2`, velocity decoding) are not in this lane.

### 10.7 R2: independent re-derivation of section 10 (own code, `$TTAW_HOME/tmp/p3c/r2/`; VERIFIED)

Reproduced from the raw files (cell directories, `attempts/*/verdict.json`, `retries.json`, `bboxes.jsonl`, `images.jsonl`, `node.log`): the guard statistics of 10.3 (10 cells, 18 scored attempts, 8 discarded, 3 + 5, the per-cell retry counts, Fisher p = 0.036, no accepted attempt with a `Detected 0 objects` line, the top-level files equal the accepted attempt's), the counts, medians, totals, score percentiles (nearest rank), >= 0.5 counts and the class counts of 10.4, the determinism facts (090 raw-JSON bit-identical at both thresholds, 019 one box), the whole table of 10.5 (single greedy over all boxes, band counted afterwards), the shutdown exit codes (8 of the 10 final stops -6, 2 of 10 -11), the engine md5 identity of all eight fp16 cells, the set-hold-back delays of 10.2 (10 to 66 ms after the next set's first image; medians 13 to 33; 433 to 454 and 513 to 534 ms; max 568 against the printed 567) and the output-period percentiles (p50 491.5 to 500.5, p99 502.0 to 525.0). Corrected above: the error-line sentence (every attempt ends with the shutdown abort), the 019 any-class precision 0.658 to 0.657 (119 / 181), the frame-0 convention, the fp16 and fp32 `Inference` medians (3.2 to 3.5, 8.5 to 8.8 ms) and the label reading of the class mix. Not re-derived: build times and sizes (logs of other runs), the lead-in timings of 10.2 (`Camera Info ... completed` to first image), the cold-JIT numbers, the 6-of-18 smoke statistic of 10.3.

## 11. TRT fp32 repeats (B32 floor)

Written 2026-11-22 (runs 03:41 to 03:58 UTC, Machine 1, RTX 5090; GPU only, no TT server, chip or `tt-smi`). Tags as above (VERIFIED = seen in output of this task). Purpose: the gating baseline B32 (lead decision D1': the TensorRT **fp32** engine of the same ONNX in the stock image node; chosen after seeing TensorRT-only data and before any TT data; the as-deployed fp16 engine B16 keeps its own floor, section 10.4) needs its own noise floor. Nothing in section 10 was changed.

### 11.1 What was run

`scripts/autoware/bevdet_trt_prep.sh run --root $TTAW_HOME/logs/phase3c/trt_prep_b32 --only fp32_t0.1_r2,fp32_t0.1_r3,fp32_t0.1_r4,fp32_t0.2_r1` (new cells `fp32_t0.1_r2..r4`, `fp32_t0.2_r1`, `--max-attempts 20`; the harness, the guard, the persistent JIT cache and the engine are lane A's, unchanged: same frozen-copy mechanism, same fp32 engine file, node threshold `post_process_params.score_threshold` 0.1 or 0.2). `analyze-b32` is the new analysis mode (pair table, `analysis/b32_floor.{json,md}`, `analysis/b32_runs.tsv`; `compare_detections.py --profile bevdet` through `bevdet_compare.sh`, `bevdet_trt_guard.py compare` for exact identity). `fp32_t0.1_r1` in the b32 root is a **symlink** to lane A's accepted run in `trt_prep/` (never copied or rewritten). Every accepted run has 15 outputs with boxes on 15 of 15 frames.

| bag | cell | run directory (`$TTAW_HOME/logs/phase3c/trt_prep_b32/`) | accepted attempt | scored attempts | discarded | boxes (total; p50 per frame) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 019 | fp32 t0.1 r1 | `p019_fp32_t0.1_r1` (lane A, symlink) | a1 | 1 | 0 | 3,841; 253 |
| 019 | fp32 t0.1 r2 | `p019_fp32_t0.1_r2` | a2 | 2 | 1 | 3,841; 253 |
| 019 | fp32 t0.1 r3 | `p019_fp32_t0.1_r3` | a2 | 2 | 1 | 3,841; 253 |
| 019 | fp32 t0.1 r4 | `p019_fp32_t0.1_r4` | a1 | 1 | 0 | 3,841; 253 |
| 019 | fp32 t0.2 r1 | `p019_fp32_t0.2_r1` | a1 | 1 | 0 | 3,125; 214 |
| 090 | fp32 t0.1 r1 | `p090_fp32_t0.1_r1` (lane A, symlink) | a2 | 2 | 1 | 1,538; 100 |
| 090 | fp32 t0.1 r2 | `p090_fp32_t0.1_r2` | a1 | 1 | 0 | 1,538; 100 |
| 090 | fp32 t0.1 r3 | `p090_fp32_t0.1_r3` | a3 | 3 | 2 | 1,538; 100 |
| 090 | fp32 t0.1 r4 | `p090_fp32_t0.1_r4` | a1 | 1 | 0 | 1,538; 100 |
| 090 | fp32 t0.2 r1 | `p090_fp32_t0.2_r1` | a1 | 1 | 0 | 1,102; 74 |

The same table in machine-readable form: `$TTAW_HOME/logs/phase3c/trt_prep_b32/analysis/b32_runs.tsv` (columns bag, cell, precision, threshold, accepted_attempt, scored_attempts, retries, objects_per_frame_p50, objects_total, run_dir). Each run directory has the standard layout of 10.2 (`replay_bag/` for `compare_detections.py`, `bboxes.jsonl`, `retries.json`, `attempts/aK/`, `provenance.txt`). Per-frame counts of the 0.1 runs equal those of 10.4's "fp32, 0.1" rows (019: 254 253 239 ... 303; 090: 100 113 118 ... 97) in every accepted run.

### 11.2 Discards (the stock defect on fp32)

fp32 scored attempts over lane A's two runs and the 8 new cells: **15 attempts, 10 accepted, 5 discarded (33 %)**; 019: 7 attempts, 2 discarded (r2 a1 all 15 frames empty; r3 a1 frame 0 normal, 1..14 empty); 090: 8 attempts, 3 discarded (lane A's r1 a1 all empty; r3 a1 and a2 frame 0 with 100 objects, 1..14 empty). Every discarded attempt is the section 10.3 signature (the vendor line `Detected 0 objects` 72 times in the 5 discarded attempts = 15 + 14 + 14 + 15 + 14; **0 such lines in the 10 accepted attempts**; no `Transform lookup failed`, no node death, no short count). With lane A's earlier fp32 attempt the discard rate on 090 is 3 of 8 and on 019 2 of 7, both too small to say the bags differ (the fp16 data of 10.3 gave 8 of 13 on 090 and 0 of 5 on 019). No run needed more than 3 attempts. The guard (15 outputs, boxes after frame 0) accepted exactly the runs that had no `Detected 0 objects` line. Operational side fact: **42 cell starts of this task were refused by the harness preflight (exit 3, nothing started, no run directory) because another lane's `python3 build1.py` was holding a compute context on the GPU** (`matrix.log` records each; I re-ran the missing cells in a wrapper loop `$TTAW_HOME/tmp/p3c/b32_loop.sh` until the GPU was free; the harness skips existing run directories, so a refused cell leaves nothing behind).

### 11.3 Determinism: not bit-identical across starts, but only two output variants and the difference is float noise

`scripts/autoware/bevdet_trt_guard.py compare` and `compare_detections.py --profile bevdet` (VERIFIED, all 6 pairs of the 4 runs per bag, `analysis/p<seq>_pair_*`):

- **Frame 0 (no history) is bit-identical in all 4 runs of each bag.** Frames 1 to 14 come in **two variants** per bag, each variant bit-identical to itself **including the published box order** (equal hash of the ordered object lists): **019: {r1} and {r2, r3, r4}; 090: {r1, r2, r3} and {r4}**. Between the variants only frame 0 is identical (in published order and as a multiset); the other 14 frames differ in the last bits of nearly every box. Counts per frame are always equal (3,841 and 1,538 boxes; 15 of 15 frames).
- **Size of the variant difference (matched pairs, same label, all 3,841 / 1,538 boxes):** 019: score difference p50 1e-5, p95 2e-5, max 9e-5; BEV centre p50 1e-5 m, p95 4e-5 m, max 1.0e-4 m; yaw max 0.15 deg; size ratio max 1.4e-4. 090 (r4 against r1, r2 or r3): score p95 2e-5, max 5e-5, centre p50 1e-5 m, p95 4e-5 m, **one box at output 5 (label 1, score 0.469 in both runs) moved by 0.265 m and 1.76 deg** (a peak or NMS tie flipped), size ratio max 0.030; all other boxes within 8.4e-5 m.
- **Which variant a start falls into is not predictable from what the logs show.** The node logs `scenes_token : , timestamp : <value>` per frame from an uninitialised field; the value is `0` or `8386118574347080789` per process; the variant does not follow it (019 r4 logs the garbage value and equals r2 and r3, which log 0; 090 r1 logs it and equals r2 and r3). Not related to the attempt number either (019: r1 a1 is the odd one, r4 a1 is not; 090: r4 a1 is the odd one, r2 a1 is not). INFERENCE (not tested): other uninitialised bytes of the stock node (the section 5 `ego2global_*` family) perturb the temporal alignment slightly in some starts without breaking the output; the guard cannot see this.
- **Threshold 0.2 against 0.1 (fp32):** the 0.2 run is the >= 0.2 subset of the 0.1 run on 090 (bit-identical in 15 of 15 frames, 1,102 boxes each); on 019 the box counts are equal in every frame (3,125 = 3,125) but only frame 0 is bit-identical (the 0.2 run falls into the {r2, r3, r4} variant, r1 into the other): card rule 1.0000 / 1.0000, score difference max 8.8e-5 (the variant effect, not a threshold effect). The vendor log's `Detected N` is the pre-threshold count (equal to the 0.1 counts in the 0.2 runs); the published list is what is filtered.

### 11.4 The pairwise floor (B32 against B32; every pair of the accepted fp32 t0.1 runs, B against A = the earlier run)

`compare_detections.py --profile bevdet` (card rule: threshold 0.2 on both lists, same label, greedy by score, BEV centre within 0.5 m or 1.0 m; strict = both lists cut at 0.2 first). VERIFIED; the full per-pair tables are `analysis/b32_floor.md`, `b32_floor.json`, `cd_p019/compare.md`, `cd_p090/compare.md`.

| bag | pair (B vs A) | frames identical (published order / any order) of 15 | card rule 0.5 m recall / precision | 1.0 m | band >= 0.5, 0.5 m | band >= 0.2 and >= 0.5 at 1.0 m | card score err p95 / max | centre err p50 / p95 / max (matched, >= 0.2) | strict format |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | r2 vs r1, r3 vs r1, r4 vs r1 | 1 / 1 | 1.0000 / 1.0000 (3,125 of 3,125) | 1.0000 / 1.0000 | 1.0000 / 1.0000 (181) | 1.0000 / 1.0000 | 2.2e-5 / 8.8e-5 | 1.3e-5 / 3.7e-5 / 9.7e-5 m | identical |
| 019 | r3 vs r2, r4 vs r2, r4 vs r3 | **15 / 15** | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0 / 0 | 0 / 0 / 0 | identical |
| 090 | r4 vs r1, r4 vs r2, r4 vs r3 | 1 / 1 | 1.0000 / 1.0000 (1,102 of 1,102) | 1.0000 / 1.0000 | 1.0000 / 1.0000 (116) | 1.0000 / 1.0000 | 2.1e-5 / 5.1e-5 | 1.3e-5 / 3.7e-5 / **0.265 m** | identical |
| 090 | r2 vs r1, r3 vs r1, r3 vs r2 | **15 / 15** | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0 / 0 | 0 / 0 / 0 | identical |

At the tighter 0.25 m radius the worst pair is 090 r4 against the others: card rule recall and precision **0.9991** (1,101 of 1,102; the box that moved 0.265 m); all other pairs 1.0000. The floor of B32 against itself at the 0.5 m and 1.0 m radii, in the bands >= 0.2 and >= 0.5, is therefore **1.0000 / 1.0000 on every pair of both bags** (minimum over 6 + 6 pairs; **all pairs, not the best one**), and 0.9991 at 0.25 m. Class agreement of matched pairs 1.0, format strictly identical (same type, `base_link`, QoS) in every pair.

INFERENCE (not a decision): the floor is at the ceiling, so a floor-relative limit of the form `max(0.90, F - 0.02)` saturates at 0.98 for B32 on these two bags; what limits the TT-versus-B32 comparison is the distance of the TT implementation from the fp32 engine, not the TensorRT run-to-run noise. The same rule against B16 would start from the fp16 repeat floor (10.4: 1.000 / 1.000 on 090, 0.9992 / 0.9996 on 019 at 0.2).

### 11.5 Anomalous accepted runs

**0 anomalous accepted runs among the 10 accepted fp32 runs** (8 at 0.1, 2 at 0.2): every accepted run has the same box count in every frame as its siblings (the 0.1 runs: identical per-frame counts, the 0.2 runs: counts consistent with the >= 0.2 subset), boxes on 15 of 15 frames, no `Detected 0 objects` line, and every pair agrees at 1.0000 / 1.0000 (0.5 m). The only deviation is the float-noise variant of 11.3 (one of four runs on each bag, max 1e-4 m except the one 0.265 m box on 090), which is not the kind of anomaly the lead's note describes (a non-empty start with strongly different content, seen once in 29 good fp16 runs of lane B). So the count is 0 of 10 here (rule of three: an upper bound of about 3 of 10 at 95 %, i.e. no evidence about a rate below 10 %).

### 11.6 What was not done

No cold-JIT or fresh-machine run (persistent cache primed, as in 10.2), no run under CPU load, no fp32 0.2 repeat (one run per bag, as asked), no test of the variant cause (INFERENCE above), no comparison of B32 with the CPU reference or with B16 in this section (sections 10.5 and `bevdet-reference.md` hold those), no engine rebuild (the fp32 engine file of lane A, md5 `2afe7c506a0c62ece29f4f8af8a5345c`, equal in the `provenance.txt` of all 10 fp32 runs, was used for all runs). Timing of these runs is not evidence (the owner's RViz container and another lane's GPU build ran alongside).
