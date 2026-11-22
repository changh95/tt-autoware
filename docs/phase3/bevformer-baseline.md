# Phase 3d: the TensorRT baseline of the camera 3D detector BEVFormer (`autoware_tensorrt_bevformer`) on the RTX 5090

Written 2026-11-22 on Machine 1 (RTX 5090, driver 580.126.18, CUDA 12.8, TensorRT 10.8.0.43). Nothing here touched the Tenstorrent chip, a TT server, `tt-smi` or `/dev/tenstorrent`. `aw_ws`, `aw_ws_tt`, the shared BEVDet scripts and `bevformer-baseline-recon.md` were not modified (every file of this page is new).
Tags: **VERIFIED** = seen in command output or in a file read during this task; **REPORTED** = taken from another document, not re-checked; **INFERENCE** = deduced, not tested.
Raw outputs (outside git): smoke tests `$TTAW_HOME/tmp/p3d/smoke_a` (20 starts per precision), `smoke_perturb`, `smoke_perturb85`; export `$TTAW_HOME/tmp/p3d/export_a`; replay passes `$TTAW_HOME/logs/phase3d/trt_prep` (`matrix.log`, `p<seq>_<cell>/`, `analysis/`); fp16 probe `$TTAW_HOME/tmp/p3d/fp16probe`; debugging runs `$TTAW_HOME/logs/phase3d/dbg1` (rate 1.0, ten attempts), `dbg2`, `neg1` (negative control).

## 1. Verdict

1. **The TensorRT baseline of BEVFormer exists and is reproducible from nothing in one script.** `scripts/autoware/bevformer_export_onnx.sh` makes the ONNX that the stock node loads from the official checkpoint in 3 minutes (installing the pinned wheels included), and the result is **byte-identical** to the file of the reconnaissance run (sha256 `91e36a98156c9649e40c8a4ed3498c4e4b6018c7662860d5990027e5c729b2dc`, 248,218,070 B; the raw export before the four-node fix is identical too). VERIFIED.
2. **It is a reconstruction, not Autoware's file.** Autoware's `bevformer_small.onnx` was never seen and has no known hash. Every table of this page and every later report has to say: *"BEVFormer-small, official checkpoint `bevformer_small_epoch_24` (sha256 `4ebc5810...74bc5`), exported with DerryHub/BEVFormer_tensorrt at `303d314` (config `bevformer_small_trt_p`) on the CPU with torch 1.12.1, four no-op nodes replaced by `Identity`, run by the stock `autoware_tensorrt_bevformer` 0.53.0 on TensorRT 10.8: a reconstruction of the ONNX that Autoware deploys."*
3. **The stock node runs it on sm_120 without any defect that needs a workaround.** Over 76 node starts on the synthetic sample (including two heap-content experiments) and 45 replay attempts on the real bags (34 of the matrix, 11 debugging), no start published an empty output, every output of a start with the same inputs was **bit-identical** (both precisions), and every one of 121 stops by SIGINT ended cleanly (the exit code -11 seen by the design reconnaissance came from runs without a GPU; with a working engine it did not occur). The plugin library carries sm_120 binaries (no JIT delay). VERIFIED.
4. **One property of the stock node decides how the baseline has to be played: the first callback is longer than the 500 ms period.** The first frame costs 390 to 660 ms (host pre-processing about 300 ms, first TensorRT call 70 to 190 ms), the later ones 280 to 480 ms. At the real-time rate 1.0 the next set queues behind the first callback and is lost: **14 outputs instead of 15 in 12 of 12 fp32 runs and in 2 of 8 fp16 runs.** A baseline that skips key frame 2 cannot be compared frame by frame with a backend that does not, so **the gating baseline is played at rate 0.5** (period 1 s wall, same sim-time geometry): all 24 runs at that rate gave 15 outputs at the first attempt. The real-time runs stay on record (section 7.3).
5. **The repeat noise of the baseline is real and comes from the inputs, not from the engine.** With fixed inputs the engine is bit-deterministic (item 3); with the bag replayed twice, two fp32 runs differ (card-rule agreement 0.995 / 0.994 on bag 019, 0.997 / 0.997 on bag 090; the common shift of a frame is 0 to 9 cm). The node looks the ego pose up at `now()` of the player's simulated clock, and that value jitters from run to run (INFERENCE from the three facts: fixed-input determinism, the size of the common shift of 3 cm median at 11 to 17 m/s = 2 to 3 ms, and the shrinking of the median shift with a 1000 Hz clock on bag 019 but not on bag 090). Every TT-versus-TensorRT acceptance criterion needs a floor measured from such repeats (section 7.4).
6. **fp16 against fp32 on real frames is precision, not a plugin defect (bounded investigation, section 8).** Card-rule agreement 0.986 / 0.988 (019) and 0.987 / 0.984 (090), the same as the repeat noise of the fp16 engine itself (0.988 / 0.986, 0.993 / 0.996); on identical inputs the fp16 engine's `bev_embed` is within 2.3 % (PCC 0.9997) of the fp32 engine on all four frames tested, no frame stands out, and a part of the fp16 box centres lie on the fp16 grid. Unlike the BEVDet engine, no stage shows a defect. Two limits: the multi-scale deformable attention plugin could not be forced to fp32 (TensorRT: no supported formats), and an fp16 engine rebuilt from the same ONNX differs from the stock fp16 engine by a third of that difference (**engine files are not reproducible: the md5 identifies the baseline**).

## 2. What the baseline is, and what it is not

| | |
| --- | --- |
| Node | stock prebuilt `autoware_tensorrt_bevformer` 0.53.0 of `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0` (image id `sha256:75e77219...`), node binary sha256 `7628230b...`, plugin library `libtensorrt_ops.so` sha256 `dea84a41...` (24 cubins: sm_75, 86, 87, 89, 101 and **120**, four each, and four PTX sm_120). No code of the node was changed. VERIFIED |
| ONNX | the reconstruction above, placed at `$AUTOWARE_DATA/ml_models/tensorrt_bevformer/bevformer_small.onnx` (host `/home/deepgadget/autoware_data/...`; `/root/autoware_data/...` in the container), the stock launch's default `onnx_file`: no parameter and no code change. `bevformer_small.onnx.PROVENANCE.txt` next to it |
| Engines | built by the node itself at its first start (there is no build-only mode): `bevformer_small.engine` (fp16, the node's default precision, **141,328,364 B, md5 `4d1e6a60e06d323a023fd82e47d1a336`**, 109 s to build) and `bevformer_small_fp32.engine` (the node inserts `_fp32` before the last `.`; **273,847,156 B, md5 `67575824b4c054fc93860f3d0f6907e7`**, 54 s; the node's `fp32` is TensorRT's default TF32 math). The reconnaissance measured 38 s and 77 to 83 s on an idle host; this host ran at a load average of 14 to 17 (other lanes, the owner's containers). The node loads an existing engine **without checking it against the ONNX**. VERIFIED |
| Baselines of the lead's decision E1 | **B32** = this node, fp32 engine (the gating baseline); **B16** = the same ONNX as fp16 engine (the node's default); **R** = the TT package's PyTorch fp32 CPU reference (`ref_bevformer_cpu.py`, not part of this page) |
| What it cannot show | that Autoware's deployed graph behaves the same (not provable), accuracy against labels (no labels used), anything on a CUDA machine with the original toolchain (the export was done on the CPU with the pure-torch forward of the three plugin ops; the exported node comes from each function's own `symbolic()`) |

## 3. Commands (everything from scratch; heavy steps refuse to start while `$TTAW_HOME/tmp/HOLD_HEAVY` exists, `--wait-hold` polls)

```
scripts/autoware/bevformer_export_onnx.sh [--ckpt FILE]                 # venv, DerryHub@303d314 + patch, export, Identity surgery, checks, placement (3 min)
scripts/autoware/bevformer_trt_smoke.sh --starts 20 --frames 3          # synthetic sample, both precisions, engine builds, 20 restarts each (14 min with the builds)
scripts/autoware/bevformer_trt_smoke.sh --starts 10 --node-env MALLOC_PERTURB_=1   # heap-content experiment
scripts/autoware/replay_bevformer.sh BAG --backend tensorrt --precision fp32 --score-threshold 0.1 --rate 0.5 --out DIR   # one replay (70 s)
scripts/autoware/bevformer_trt_prep.sh run [--only CELLS]               # the matrix of section 7 (14 cells per bag, 28 runs, 33 min)
scripts/autoware/bevformer_trt_prep.sh analyze                          # determinism, threshold subset, fp16 against fp32 (writes ROOT/analysis/)
scripts/autoware/replay_bevformer.sh BAG --backend tt --param-file F --tt-url URL    # the hook for lane D (no GPU in the container)
python3 -I scripts/autoware/bevformer_trt_guard.py selftest             # unit tests of the guard and the log parser (8 checks)
```

### 3.1 The export (`bevformer_export_onnx.sh`, VERIFIED run 2026-11-22 17:26 to 17:29 KST)

- Python 3.10 venv from `bevformer_export/requirements-routeA.txt`: 53 packages, every one pinned with the sha256 of the installed file (`pip --require-hashes --no-deps`; torch `1.12.1+cpu` from `download.pytorch.org/whl/cpu`, mmcv-full `1.6.1` CPU build from `download.openmmlab.com/mmcv/dist/cpu/torch1.12.0`, mmdet 2.25.1, onnx 1.13.1, numpy 1.23.5, protobuf 3.20.3). The file's own sha256 is `f15a972e...`. Only `pip` itself is upgraded unhashed (24.3.1). `pip freeze` of the result is kept.
- DerryHub/BEVFormer_tensorrt cloned, switched to `303d3140c14016047c07f9db73312af364f0dd7c`, then `bevformer_export/derryhub_cpu_trace.patch` (sha256 `dece33e8...`) applied with `git apply`: four `assert value.is_cuda` become `assert True` and four empty stub modules replace the compiled CUDA extensions (`iou3d_cuda`, `roiaware_pool3d_ext`, `voxel_layer`, `bev_pool_v2_ext`). `export_driver.py` also stubs `tensorrt`, `pycuda`, `pytorch_quantization` and the `ctypes.CDLL` load of DerryHub's own plugin library, and replaces the `forward()` of the plugin autograd functions by the pure-torch ops of `reference/ops.py` of the TT package `changh95/bevformer-p150@ebb837a` (sha256 `7d20ca13...`, equal to the file in the TT image). It then runs `det2trt.convert.pytorch2onnx` (opset 13, the config of upstream `pth2onnx.sh`), 115 s on 32 cores.
- `identity_surgery.py`: four `resolve_conj` / `resolve_neg` nodes (domain `org.pytorch.aten`, left by the `ONNX_FALLTHROUGH` export of torch 1.12.1 on the integer `spatial_shapes` tensor that feeds three attention nodes; identities for an integer tensor) become `Identity`; TensorRT 10.8's parser refuses the aten domain. INFERENCE: Autoware's file cannot contain them, so it was produced or cleaned differently; the graph around them is the same.
- `check_onnx.py` (all six checks pass): inputs `image` [1,6,3,736,1280], `prev_bev` [22500,1,256], `use_prev_bev` [1], `can_bus` [18], `lidar2img` [1,6,4,4]; outputs `bev_embed`, `outputs_classes`, `outputs_coords` (the tensor names the node binds); 8,243 nodes; 26 `ModulatedDeformableConv2dTRT`, 12 `MultiScaleDeformableAttnTRT`, 1 `RotateTRT`, 26 `BatchNormalization`, 6 `Softmax`, 4 `Identity`; opset 13 only.
- Provenance in `export_a/out/provenance.json` and `SHA256SUMS`: raw export sha256 `1f06dbcd107bf86d84aaf33440a978011a2c36e766763a07194f37afe50cb5a3`, final `91e36a98...`.
- A different file at the placement target is never overwritten (`--force-place` moves it aside), because the engines next to it would be stale.

## 4. The smoke test on the TT package's synthetic sample (`bevformer_trt_smoke.sh`, VERIFIED)

Six 1600x900 images of the package's sample (`synthetic_6cam`, copied out of the TT image `tt-model/bevformer-p150:1d6a797b9128`, sha256 of the eight files checked), the node's launch topics, a static TF, wall time, `bevformer_synth_pub.py` as feeder and recorder. Frame 1 has `use_prev_bev` 0, frames 2 and 3 use the previous BEV of the same start with a zero ego delta. References: the package's fp32 CPU reference for frame 1 (its shipped file, 6 boxes) and for frame 2 (`smoke_reference.py`, in the TT image without a device, 10 boxes).

| | fp32 (B32) | fp16 (B16) |
| --- | --- | --- |
| starts / starts that answered all 3 frames / frames with zero objects | 20 / 20 / 0 | 20 / 20 / 0 |
| same, with `MALLOC_PERTURB_=1` (10 starts) and `=85` (8 starts) | 18 / 18 / 0 | 18 / 18 / 0 |
| objects per frame | 6, 10, 10 | 6, 10, 10 |
| distinct output lists over the 20 starts (frames 1, 2, 3) | 1, 1, 1 (bit-identical) | 1, 1, 1 (bit-identical) |
| the heap-content runs against the plain run | bit-identical | bit-identical |
| stops by SIGINT | 38 of 38 "finished cleanly" | 38 of 38 "finished cleanly" |
| frame 1 against the package's reference: boxes matched / unmatched / extra; centre; score | 6 of 6 / 0 / 0; max 6.4 mm; max 0.0001 | 6 of 6 / 0 / 0; **max 174 mm** (p50 39 mm); max 0.0002 |
| frame 2 against the reference | 10 of 10; max 5.0 mm; max 0.0018 | 10 of 10; **max 165 mm**; max 0.027 |
| engine load (p50) / node start to initialised (p50) | 1.03 s / 1.36 s | 0.63 s / 0.96 s |
| node log, steady frames: pre-processing / TensorRT / "inference" / callback (p50) | 191 / 45.0 / 74 / **271 ms** | 196 / 25.0 / 55 / **260 ms** |
| node log, first frame of a start (p50, max) | pre 303, TensorRT 167, callback **527, 573 ms** | pre 306, TensorRT 99, callback **468, 525 ms** |

- **First frame and `prev_bev`.** The node fills `prev_bev` with 5,760,000 random normal numbers seeded by `std::random_device` at every start (source `bevformer_data_manager.cpp`) and sets `use_prev_bev` 0. The first-frame output was identical in all 38 starts of each precision, so the random values never reach the output (the graph ignores `prev_bev` when `use_prev_bev` is 0; the reconnaissance had shown the same on one pair). The first frame is the slow one (log line "First frame detected, using random BEV"): pre-processing about 100 ms longer and the first TensorRT call about 4 times slower than the later ones.
- **Frame 3 (same input again) differs from frame 2** (per start 4 boxes without a counterpart within 1 m in one of the two frames; centre up to 0.29 m and score up to 0.63 on single boxes): the history is a recurrence, so the same image with the previous BEV of a different step gives a different answer. Nothing is wrong; it means that frame-by-frame agreement must be read by output index.
- fp16 against fp32 on frame 1: 6 boxes each, centre up to 178 mm, score up to 0.0003; frame 2: up to 169 mm and 0.025. The reconnaissance had centre 0.17 m and score 0.031 for fp16, the same.
- Build log lines (both precisions, from the node): one TensorRT warning that `RotateTRT` has no `center` attribute (it is an input in DerryHub's graph; harmless) and the note that layernorm after self-attention runs its Reduce/Pow in fp32 in fp16 mode.
- Engine rebuild (the "do not rebuild" claim): rebuilt with the node's builder settings (scratch harness), the fp32 engine differs from the stock one by 4e-4 relative (centre at most 8 mm, 1 to 4 mm typical); the fp16 engine by 0.6 to 0.8 % in `bev_embed` (centre p95 0.06 to 0.11 m, at most 0.25 m, score up to 0.06). The size also differs (fp32 273,527,244 B, fp16 141,865,196 B). The node's own rebuilds behave the same way: two more fp32 engines built by the node (`--fresh-engine` path of the smoke script, 272,333,812 B and 273,503,620 B, 55 to 57 s on an idle host) differ from the stock fp32 engine on the synthetic sample by at most 4.6 mm in centre and 0.0004 in score, and are not bit-identical to it.

## 5. The replay harness (`replay_bevformer.sh`, `replay_bevformer_inside.sh`, `replay_bevformer.launch.xml`, `p3d_common.sh`, `bevformer_trt_guard.py`, `bevformer_trt_prep.sh`)

The BEVFormer twin of the BEVDet harness; where a design or BEVDet practice differs, the choice and the reason:

| Topic | Choice | Reason |
| --- | --- | --- |
| Clock | node with `use_sim_time` true (own launch file: `<set_parameter>` plus the stock launch; checked in the running node with `ros2 param get`, exit 8 if not true), player `ros2 bag play --clock 100`, whole bag, no `--start-offset`, no loop. The bag has no `/clock` (lane B); if one does, the harness does not pass `--clock` | the node looks its transforms up at `now()`; on wall time with 2019 stamps it publishes nothing (design 6.1). Follows the design and the bag page, differs from BEVDet (wall time) |
| Order | node first, **wait for the log line "BEVFormer Node Initialization Complete"** (engine loaded, 1 s), recorders, then the player after `--delay 3` | the bag page asks for it; BEVDet started the player after the node appeared in the node list and relied on a 10 s lead-in for the engine |
| Lead-in | not needed for the engine; the node subscribed to the images 10 s (rate 1.0) or 20 s (rate 0.5) before the first image | measured from the node log (`image_pipeline_slack_s` of the summary) |
| JIT priming | none | the plugin library has sm_120 cubins; the BEVDet vendor library had sm_52 PTX and a 2 s first frame |
| Output | topic `/tensorrt_bevformer/output_boxes`, frame `LIDAR_TOP`, the score is `classification[0].probability`; `ros2 bag record` plus `bevdet_recorder.py` **reused** (same message type, the topic is an argument, it already records `cls_prob`, the full-precision fields and a receive time per message); `bevformer_trt_guard.py` maps `cls_prob` onto the score | no new recorder needed |
| Guard | as BEVDet: an attempt with a wrong number of outputs (expected 15) or empty after frame 0 is discarded and the node restarted, every attempt kept, retries counted in `retries.json`, at most 10 (20 in the matrix); never for `tt` | cheap, and the retries are counted, not hidden; the BEVDet defect itself was not found (section 4) |
| Rate | the baseline at `--rate 0.5`, real time at 1.0 only as a record | section 7.3; differs from the design's 2 Hz deployment pass, which is right for the `tt` side (its first call is warmed up) |
| `--clock-hz` | default 100, option up to 1000 | `bevformer-bag.md` 6a |
| GPU rule | `tensorrt` needs a GPU device in the container and no compute process on the GPU (override `TTAW_P3D_ALLOW_GPU_BUSY=1`, recorded); `tt` needs no `/dev/nvidia*` and an empty `CUDA_VISIBLE_DEVICES` (exit 3 otherwise); `--no-gpu` with `tensorrt` is the negative control | E6. VERIFIED negative control (`neg1`): the stock node in a container without GPU dies with `CUDA Error ... bevformer_inference_engine.cpp:222 - CUDA driver version is insufficient`, `createInferRuntime: Error Code 6`, publishes nothing |
| Preflight | refuses next to another replay container or a `ttaw-r3*`, `ttaw-p3cs*` measurement container; next to the owner's `ttaw-aw-*` only with `TTAW_SIM_ALLOW_OTHER_STACKS=1` (recorded) | as BEVDet, plus the measurement containers |
| Provenance | image id and digest, sha256 and md5 of the node and the plugin library, TensorRT version, ONNX sha256 and its provenance text, engine md5, bag sha256 and manifest, sha256 of the scripts and the tree, load average | `provenance.txt` of every run |
| Parameter name | the node's threshold is `post_process_params.score_thre` (not `score_threshold`); the harness edits that line of a copy of the stock file, refuses a file that changed layout | |
| No `--compare` mode | host-side `bevformer_trt_guard.py compare` (jsonl) and lane C's `bevformer_compare.sh` read the runs | `compare_detections.py` reads the score from `existence_probability`, which is 0 here |

Recorded output of a run (`$TTAW_HOME/logs/replay_bevformer/<UTC>_<bag>_<backend>_<precision>_t<thr>[_label]` or `--out`): `replay_bag/` (rosbag2 of the output topic, storage time = wall receive time), `bboxes.jsonl` (one line per message: `idx`, `stamp_ns`, `frame_id`, `t_recv_wall`, `n`, `objects[]` with `label`, `cls_prob` (the score), `score` (= existence, 0), `x, y, z, qx..qw, l, w, h, vx, vy, vz, wz, has_twist`), `images.jsonl` (arrival of the six image topics), `node.log`, `node_log_at_end_of_play.txt`, `node_shutdown.txt`, `replay_meta.json`, `bevformer_param.yaml` and `bevformer_params_effective.yaml`, `provenance.txt`, `loadavg.txt`, `attempts/aK/` with `verdict.json`, `retries.json`, `run_meta.json`, `summary.json` and `summary.txt` (timing, callback time from the log, objects per frame, margins).

## 6. What the node does with time (VERIFIED from 45 replay attempts, node logs)

- The log lines of a frame: `Pre-processing : N ms` (from the start of the callback: TF lookups at `now()`, `sensor2lidar`, six image clones, host pre-processing), `TRT Engine : X ms` (only `enqueueV3` and its synchronisation), `Inference : N ms` (to the end of the engine call and the copy of the previous BEV), `Post-processing : N ms` (only the construction of the post-processor), `Detections: N`. The decode itself runs after the `Post-processing` line, so the **callback time is reconstructed from the log time stamps**: time of `Detections` minus time of `Pre-processing` plus its milliseconds. Log time stamps are wall time under sim time.
- Callback time at rate 0.5, both bags, host load 14 to 17: fp32 **later frames p50 360 ms, p95 419, p99 456, max 481** (168 callbacks), **first frame p50 598 ms (456 to 659)** (12 runs); fp16 later frames p50 353, p95 391, p99 423, max 427, first frame p50 568 (392 to 632). Bag 090's fp32 runs were faster (later frames p50 291 ms, first frame p50 468) than bag 019's (374 and 637): the host load, not the bag. The pre-processing alone is 204 to 376 ms (p50 274 ms fp32, 286 ms fp16; it varies with the load of the host), TensorRT 45 ms (fp32) or 25 ms (fp16), p99 51 and 32 ms. **The callback time is dominated by the host work, not by TensorRT** (the fp32 / fp16 difference is only about 20 ms).
- The output of set k is released by the arrival of set k+1 (ApproximateTime): the delay after the last image of its own set is 1.1 to 1.2 s at rate 0.5 (0.55 to 0.6 s of bag time) and about 0.75 s at rate 1.0 (`dbg1`).

## 7. The real-bag passes (`bevformer_trt_prep.sh run`; 2026-11-22 08:56 to 09:37 UTC; bags `pandaset_019_bevformer`, `pandaset_090_bevformer`, 16 key frames, 15 outputs expected)

### 7.1 What was run and what the guard did

Per bag 14 runs: **fp32 and fp16, each at score threshold 0.2 and 0.1, two repeats** (rate 0.5, clock 100 Hz); the **real-time** runs (rate 1.0, fp32 and fp16, 0.2); the **1000 Hz clock** runs (rate 0.5, threshold 0.1, fp32 and fp16, two repeats each). Prebuilt node, the two engines of section 2, `TTAW_SIM_ALLOW_OTHER_STACKS=1` (the owner's RViz container and other lanes' containers were running: **load average 14 to 17, so the timings are informative**).

- **Retries: none at rate 0.5** (24 of 24 cells accepted at the first attempt, 15 outputs each, no frame without objects, no transform warning, no error line). The only discards are the real-time cells, whose guard expected 14 outputs: fp16 gave 15 outputs in 4 of 5 attempts (019) and 2 of 3 (090) before one with 14; fp32 gave 14 at the first attempt on both bags, and 10 of 10 in the debugging run `dbg1` (019, fp32, rate 1.0, `wrong_message_count (14, expected 15)` ten times).
- No `process has died` and no CUDA line in any run; every stop ended `finished cleanly`. One warning per run: `tf2_buffer: Detected jump back in time. Clearing TF buffer.` when the player's clock starts (harmless).

### 7.2 Objects per frame (frame 0 has no history; each later frame depends on the one before)

| bag, run | objects per frame (outputs 0 to 14) | total |
| --- | --- | --- |
| 019 fp32, 0.2, r1 | 25 49 65 65 63 64 57 54 56 70 61 64 56 55 56 | 860 |
| 019 fp32, 0.2, r2 | 25 49 66 67 63 66 59 55 54 70 61 64 55 54 56 | 864 |
| 019 fp32, 0.1, r1 | 69 106 119 117 106 112 104 90 85 120 123 103 96 95 92 | 1,537 |
| 019 fp16, 0.2, r1 | 25 50 62 66 61 67 59 54 55 70 61 65 55 55 56 | 861 |
| 019 fp16, 0.1, r1 | 68 102 115 118 105 113 104 88 85 114 124 104 96 96 89 | 1,521 |
| 090 fp32, 0.2, r1 | 29 46 46 44 59 53 61 63 54 43 40 44 33 33 26 | 674 |
| 090 fp32, 0.1, r1 | 71 104 88 103 107 127 139 145 103 103 89 79 70 70 52 | 1,450 |
| 090 fp16, 0.2, r1 | 29 47 46 42 57 54 62 63 56 47 39 43 33 36 26 | 680 |
| 090 fp16, 0.1, r1 | 73 104 89 103 108 125 137 145 106 100 89 81 72 71 54 | 1,457 |

Median per frame 57 to 59 (019) and 44 to 46 (090) at 0.2, 100 to 105 at 0.1. The classes of the messages (019 fp32 0.2: CAR 376, PEDESTRIAN 401, TRUCK 44, BICYCLE 32, UNKNOWN 7 of 860 objects in `dbg2`) show four network classes sharing TRUCK and two sharing UNKNOWN (design 3.2). Scores: p50 0.37, p95 0.96. `frame_id` `LIDAR_TOP` on every message, `has_twist` false on every object (the node never sets it). The list of the 0.2 run equals the `>= 0.2` part of the 0.1 run only up to the noise of section 7.4 (greedy agreement 0.96 to 0.99, last paragraph of 7.4): the two are different runs of a jittering input, not a filtered copy.

### 7.3 The first callback and the real-time rate

At rate 1.0 the 2 Hz bag gives the node 500 ms per set. Its first callback takes 456 to 659 ms (fp32, p50 598 at rate 0.5; the same code runs at rate 1.0), so the next set arrives while it runs and is dropped by the ApproximateTime queue: the output sequence skips the second key frame (stamps `...817.450`, then `...818.451`, the set at `...817.950` is missing), the history has a gap of one step, and the later frames differ from the rate-0.5 run (greedy rule, 14 frames paired: 0.91 / 0.93 (019) and 0.94 / 0.93 (090) for fp16 against its own rate-0.5 run, 0.91 / 0.92 and 0.91 / 0.89 for fp32). fp16's shorter first callback (392 to 632 ms) loses the set only sometimes (2 of 8 runs). Consequences: **(a)** the stock node is not real-time capable at 2 Hz on this host at its first frame; a `tt` backend that warms up before the bag does not have this problem and would produce 15 outputs with consecutive history; **(b)** the TensorRT baseline for the comparison must be the rate-0.5 run (all 15 sets, consecutive history); **(c)** the sim-time geometry does not depend on the rate (the player scales the clock), so the `tt` run at rate 1.0 or 0.2 sees the same inputs up to the clock jitter.

### 7.4 Determinism, repeat noise, threshold subset (same engine, same bag, two runs; frames paired by header stamp, 15 of 15)

No two runs are bit-identical (0 of 15 frames identical in any pair; the engine itself is, section 4), so the **repeat noise is part of the baseline**. Greedy matching by descending score, same label, BEV centre within 0.5 m (`bevformer_trt_guard.py compare`; stricter than the card rule); in brackets the card rule of `bevformer_compare.sh` (recall / precision, all boxes, `score_thre` 0.1 runs):

| pair (B against A) | bag 019 | bag 090 |
| --- | --- | --- |
| fp32 r2 against r1 | 0.983 / 0.980 (0.995 / 0.994); centre p50 34 mm, p95 132 mm; common shift of a frame median 33 mm, max 85 mm | 0.994 / 0.995 (0.997 / 0.997); centre p50 0.6 mm, p95 99 mm; shift median 0.1 mm, max 88 mm |
| fp16 r2 against r1 | 0.979 / 0.972 (0.988 / 0.986); centre p50 50 mm | 0.970 / 0.976 (0.993 / 0.996); centre p50 63 mm |
| fp32 at 1000 Hz clock, r2 against r1 | 0.982 / 0.985 (0.992 / 0.994); centre p50 18 mm; shift median 12 mm | 0.984 / 0.981 (0.994 / 0.996); centre p50 28 mm; shift median 18 mm |
| fp16 at 1000 Hz clock, r2 against r1 | 0.979 / 0.979; centre p50 51 mm | 0.986 / 0.985; centre p50 47 mm |
| score difference of matched pairs (fp32 repeat) | p50 0.0018, p95 0.0275 (card: p95 0.034); a few pairs differ by up to 0.86 (a box near the threshold in one run) | p50 5e-5, p95 0.0152 (card) |

- The repeats are not equal even where the engine is: 019's median common shift of 33 mm at 11 to 17 m/s is 2 to 3 ms of the node's reference time, and the residual after removing it (p50 22 mm, p95 132 mm) is the recurrence of the history and boxes near the threshold. Bag 090's first two fp32 pairs were nearly identical (centre p50 0.6 mm): when the host was quiet and the callbacks regular, two runs saw almost the same reference times. **The floor depends on the timing of the host, the 1000 Hz clock did not shrink it consistently, and each comparison needs its own repeat pairs.**
- The threshold subset (the 0.2 run against the `>= 0.2` part of the 0.1 run): 0.985 / 0.979 (019 fp32), 0.976 / 0.976 (019 fp16), 0.993 / 0.984 (090 fp32), 0.962 / 0.965 (090 fp16) with the greedy rule.

### 7.5 fp16 against fp32 on the real frames (baseline A = fp32 at 0.1, rate 0.5, r1)

| | bag 019 | bag 090 |
| --- | --- | --- |
| greedy, same label, 0.5 m | 0.963 / 0.973 (objects 1,537 / 1,521) | 0.962 / 0.957 (1,450 / 1,457) |
| with 1.0 m | 0.970 / 0.980 | 0.972 / 0.968 |
| class-agnostic matching | identical to the same-label numbers (no class flips among the matched) | identical |
| only boxes `>= 0.2` on both sides | 0.968 / 0.972 | 0.953 / 0.956 |
| card rule (r1 against r1; r2 against r2) | 0.986 / 0.988; 0.995 / 0.996 | 0.987 / 0.984; 0.996 / 0.994 |
| centre error p50 / p95 / max (m) | 0.081 / 0.211 / 0.499 | 0.088 / 0.243 / 0.490 |
| the same with the 1000 Hz runs | 0.970 / 0.974; centre p50 0.065 | 0.977 / 0.981; centre p50 0.060 |

fp16 is no worse than its own repeat noise by more than the quantisation of its output (section 8). The `>= 0.5` band agrees at 0.997 to 1.000.

## 8. The bounded fp16 investigation (VERIFIED; scratch `$TTAW_HOME/tmp/p3d/fp16probe`, about 1 hour)

Why: BEVDet's fp16 engine disagreed with fp32 because of two defects of the vendor plugins (`bevdet-fp16-note.md`). Is there such a defect here?

- **Source read** (`TensorRT/plugin` of the node): `MultiScaleDeformableAttnPlugin::supportsFormatCombination` requires the value, reference points, offsets and weights to share one type (float or half; no mismatch of the kind that broke BEVDet's AlignBEV). Read for this plugin only; the deformable-convolution and rotate plugins were not read for fp16 handling. One cost, not a defect: with an INT64 `spatial_shapes` input the plugin does a `cudaMalloc`, a synchronous device-to-host copy and a `cudaFree` inside every call (12 calls per frame). The DCN float kernel never adds the bias input (found by the reconnaissance; the Route A graph has no bias input, so it is not reached).
- **Engine level, identical inputs.** The five inputs of the first four sets of bag 019 were made as the node does (`ref_bevformer_cpu.py` host path in the TT image, no device), the previous BEV chained from the fp32 engine, and both stock engines run in a harness (the node's plugin library, the node's builder settings). fp16 against fp32: `bev_embed` relative L2 **0.0221 to 0.0230**, PCC 0.99974 to 0.99976, last-layer class scores relative L2 0.005 to 0.008, coordinates 0.004 to 0.005; for the boxes above 0.1: centre difference p50 0.036 to 0.048 m, p95 0.13 to 0.21 m, max 0.27 to 0.50 m; score difference p50 0.002 to 0.003, max 0.02 to 0.05 (one box 0.23). All four frames alike, frame 0 without history included: **no stage or frame stands out**.
- **Where the fp16 centre error comes from**: coordinates of the published boxes, written as `(x + 51.2) / 102.4`, lie exactly on the fp16 grid (2^-11 for values in [0.5, 1)) for 21 % of the values in the fp16 run of bag 019 and 0.2 % in the fp32 run (1,666 and 1,687 values). One step of that grid is 0.05 m, the p50 centre difference of every fp16 pair. So a part of the fp16 disagreement is the precision of the network's own output, which no host code can remove.
- **Plugin precision.** An engine with the 26 deformable-convolution plugins forced to fp32 (all else fp16) gives `bev_embed` relative L2 0.0215 to 0.0224: no change, so the DCN plugin in fp16 is not the cause. Forcing the 12 multi-scale deformable attention plugins (or all 39) to fp32 failed at build time: `No supported formats for MultiScaleDeformableAttnTRT_1524`, so that plugin's share is not measured.
- **Rebuild.** See section 4: an fp16 engine rebuilt from the same ONNX differs from the stock fp16 engine by 0.6 to 0.8 % in `bev_embed`, a third of the fp16-fp32 difference, so the md5 of the engine file is part of the baseline's identity.

Conclusion (INFERENCE from the above): the fp16 difference is ordinary half precision (about 2 % in the BEV features, 0.05 to 0.1 m in box centres, scores within 0.03), not a defect of the kind found in BEVDet. Not shown: the contribution of the multi-scale deformable attention plugin, and anything on another GPU or TensorRT version.

## 9. Not done, open items

- Nothing of the TT side (server, backend, parity) and no TT-versus-TensorRT table; the interfaces below are for lane D and lane C.
- The reference time (`ref_time`) of each callback was not logged, so the jitter explanation of section 7.4 is not proven directly. An instrument would be a recorder of `/clock` at each output.
- The matrix has two repeats per cell (the lead's decision). A floor with more repeats (BEVDet used four) would need `bevformer_trt_prep.sh run --only fp32_t0.1_r3,...` after adding the cells.
- Engines were built once; the baseline is these two files (md5 in section 2). Rebuilding makes every earlier run incomparable.
- Whether Autoware's own ONNX gives the same boxes (never seen); asking MulticoreWare (autoware_universe issue #13038) is the remaining lead.
- The reconstruction was exported on the CPU; a run on a CUDA 11.6 machine with the original toolchain was not tried (the graph structure does not depend on it, INFERENCE).
- Real-time (rate 1.0) behaviour of fp32 is a loss of one set; whether the 2 Hz deployment is meant to tolerate that is the owner's decision. A faster first callback would need a patch of the TensorRT path (not allowed here).

## 10. Interfaces for the other lanes

| What | Where |
| --- | --- |
| ONNX (reconstruction) | `$AUTOWARE_DATA/ml_models/tensorrt_bevformer/bevformer_small.onnx`, sha256 `91e36a98156c9649e40c8a4ed3498c4e4b6018c7662860d5990027e5c729b2dc`; made by `scripts/autoware/bevformer_export_onnx.sh` |
| Engines | `bevformer_small.engine` (fp16, md5 `4d1e6a60...`), `bevformer_small_fp32.engine` (fp32, md5 `67575824...`) next to it; built by the node |
| Replay, TensorRT | `scripts/autoware/replay_bevformer.sh BAG --backend tensorrt [--precision fp16\|fp32] [--score-threshold 0.1] [--rate 0.5] [--clock-hz 100] [--out DIR]` |
| Replay, TT hook | `scripts/autoware/replay_bevformer.sh BAG --backend tt --param-file F [--tt-url URL] [--rate R] [--ws DIR] [--settle S]`: container without GPU, workspace `--ws` (default `aw_ws_tt` when the package is installed there, else `$TTAW_HOME/tmp/p3d/ws_bevformer`), ready line `bevformer tt: ready` (changeable with `--ready-regex`), not retried; the parameter file is passed through unchanged |
| Node name, topics | node `/tensorrt_bevformer`; output `/tensorrt_bevformer/output_boxes` (`DetectedObjects`, `LIDAR_TOP`, score in `classification[0].probability`); inputs the stock launch's `/nuscenes/...` |
| Baseline runs (B32 and B16, rate 0.5, clock 100 Hz) | `$TTAW_HOME/logs/phase3d/trt_prep/p{019,090}_{fp32,fp16}_t{0.2,0.1}_r{1,2}/` (`replay_bag/`, `bboxes.jsonl`, `summary.json`); the 1000 Hz runs `..._t0.1_c1000_r{1,2}`; the real-time runs `..._t0.2_rt1` (14 or 15 outputs); analysis `.../analysis/` (`runs.tsv`, `pairs.md`, one JSON per pair, `cmpbf_p019/`, `cmpbf_p090/` from `bevformer_compare.sh`) |
| Pair comparison on the jsonl | `python3 -I scripts/autoware/bevformer_trt_guard.py compare --a RUN --b RUN [--a-min-score S --b-min-score S --dist 0.5]` (adds the common-shift analysis); `summary --run RUN` |
| Smoke test | `scripts/autoware/bevformer_trt_smoke.sh` (needs the ONNX); references in `$TTAW_HOME/tmp/p3d/smoke_ref/` |

## 11. Files (all new, `scripts/autoware/` unless noted)

`bevformer_export_onnx.sh`, `bevformer_export/{requirements-routeA.txt, derryhub_cpu_trace.patch, export_driver.py, identity_surgery.py, check_onnx.py, smoke_reference.py}`, `bevformer_trt_smoke.sh`, `bevformer_synth_pub.py`, `bevformer_smoke_report.py`, `p3d_common.sh`, `replay_bevformer.sh`, `replay_bevformer_inside.sh`, `replay_bevformer.launch.xml`, `bevformer_trt_guard.py`, `bevformer_trt_prep.sh`, `docs/phase3/bevformer-baseline.md`. The recorder is `bevdet_recorder.py`, reused unchanged. The shared tools (`compare_detections.py`, `p3c_common.sh`, `replay_bevdet*.sh`, ...) are imported or read, never edited.
