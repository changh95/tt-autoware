# Phase 3d: the TensorRT baseline of the camera 3D detector BEVFormer (`autoware_tensorrt_bevformer`) on the RTX 5090

Written 2026-11-22 on Machine 1 (RTX 5090, driver 580.126.18, CUDA 12.8, TensorRT 10.8.0.43). Nothing here touched the Tenstorrent chip, a TT server, `tt-smi` or `/dev/tenstorrent`. `aw_ws`, `aw_ws_tt`, the shared BEVDet scripts and `bevformer-baseline-recon.md` were not modified (every file of this page is new). **Wave 2 (section 13) installed the patched node into `aw_ws_tt` and measured the baseline with `ref_time_source=front_stamp`; where section 13 and the text below disagree, section 13 wins.**
Tags: **VERIFIED** = seen in command output or in a file read during this task; **REPORTED** = taken from another document, not re-checked; **INFERENCE** = deduced, not tested.
Raw outputs (outside git): smoke tests `$TTAW_HOME/tmp/p3d/smoke_a` (20 starts per precision), `smoke_perturb`, `smoke_perturb85`; export `$TTAW_HOME/tmp/p3d/export_a`; replay passes `$TTAW_HOME/logs/phase3d/trt_prep` (`matrix.log`, `p<seq>_<cell>/`, `analysis/`); fp16 probe `$TTAW_HOME/tmp/p3d/fp16probe`; debugging runs `$TTAW_HOME/logs/phase3d/dbg1` (rate 1.0, ten attempts), `dbg2`, `neg1` (negative control); wave 2 (section 13): `$TTAW_HOME/logs/phase3d/trt_front`.

## 1. Verdict

1. **The TensorRT baseline of BEVFormer exists and is reproducible from nothing in one script.** `scripts/autoware/bevformer_export_onnx.sh` makes the ONNX that the stock node loads from the official checkpoint in 3 minutes (installing the pinned wheels included), and the result is **byte-identical** to the file of the reconnaissance run (sha256 `91e36a98156c9649e40c8a4ed3498c4e4b6018c7662860d5990027e5c729b2dc`, 248,218,070 B; the raw export before the four-node fix is identical too). VERIFIED.
2. **It is a reconstruction, not Autoware's file.** Autoware's `bevformer_small.onnx` was never seen and has no known hash. Every table of this page and every later report has to say: *"BEVFormer-small, official checkpoint `bevformer_small_epoch_24` (sha256 `4ebc5810...74bc5`), exported with DerryHub/BEVFormer_tensorrt at `303d314` (config `bevformer_small_trt_p`) on the CPU with torch 1.12.1, four no-op nodes replaced by `Identity`, run by the stock `autoware_tensorrt_bevformer` 0.53.0 on TensorRT 10.8: a reconstruction of the ONNX that Autoware deploys."*
3. **The stock node runs it on sm_120 without any defect that needs a workaround.** Over 76 node starts on the synthetic sample (including two heap-content experiments) and 45 replay attempts on the real bags (34 of the matrix, 11 debugging), no start published an empty output, every output of a start with the same inputs was **bit-identical** (both precisions), and every one of 121 stops by SIGINT ended cleanly (the exit code -11 seen by the design reconnaissance came from runs without a GPU; with a working engine it did not occur). The plugin library carries sm_120 binaries (no JIT delay). VERIFIED.
4. **One property of the stock node decides how the baseline has to be played: the first callback is longer than the 500 ms period.** The first frame costs 390 to 660 ms (host pre-processing about 300 ms, first TensorRT call 70 to 190 ms), the later ones 280 to 480 ms. At the real-time rate 1.0 the next set queues behind the first callback and is lost: **14 outputs instead of 15 in 12 of 12 fp32 runs and in 2 of 8 fp16 runs.** A baseline that skips key frame 2 cannot be compared frame by frame with a backend that does not, so **the gating baseline is played at rate 0.5** (period 1 s wall, same sim-time geometry): all 24 runs at that rate gave 15 outputs at the first attempt. The real-time runs stay on record (section 7.3).
5. **The repeat noise of the baseline is real and comes from the inputs, not from the engine.** With fixed inputs the engine is bit-deterministic (item 3); with the bag replayed twice, two fp32 runs differ (card-rule agreement 0.995 / 0.994 on bag 019, 0.997 / 0.997 on bag 090; the common shift of a frame is 0 to 9 cm). The node looks the ego pose up at `now()` of the player's simulated clock, and that value jitters from run to run (INFERENCE from the three facts: fixed-input determinism, the size of the common shift of 3 cm median at 11 to 17 m/s = 2 to 3 ms, and the shrinking of the median shift with a 1000 Hz clock on bag 019 but not on bag 090). Every TT-versus-TensorRT acceptance criterion needs a floor measured from such repeats (section 7.4). **Wave 2 tested the suspicion directly (section 13.5.2): with `ref_time_source=front_stamp` all 30 pairs of repeats are bit-identical (every field, and the serialized messages byte for byte); with the stock timing none of the 14 pairs of wave 2 is, and none of wave 1 was (section 7.4).**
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
- `identity_surgery.py`: four `resolve_conj` / `resolve_neg` nodes (domain `org.pytorch.aten`, left by the `ONNX_FALLTHROUGH` export of torch 1.12.1 on the integer `spatial_shapes` tensor that feeds three attention nodes; identities for an integer tensor) become `Identity`; TensorRT 10.8's parser refuses the aten domain. INFERENCE: Autoware's file cannot contain them, so it was produced or cleaned differently; the graph around them is the same. The script exits 1 and writes no file when the number of replaced nodes is not 4 (wave 2; before, it only printed a warning).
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
| engine load (p50) / node start to initialised (p50) | 1.03 s / 1.37 s | 0.63 s / 0.97 s |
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
- The reference time (`ref_time`) of each callback was not logged, so the jitter explanation of section 7.4 is not proven directly. An instrument would be a recorder of `/clock` at each output. (Wave 2: replacing the reference time by the front camera's stamp removed every run-to-run difference, section 13.5.2; the reference time itself is still not logged.)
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
| Patched node, front_stamp cells (wave 2) | `scripts/autoware/replay_bevformer.sh BAG --backend tensorrt --stack patched --ws-install-ro --ref-time-source front_stamp --node-param backend=tensorrt ...`; the cells `$TTAW_HOME/logs/phase3d/trt_front/p{019,090}_{fs_fp32_r1..r5,fs_fp16_r1..r3,fs_fp32_rt1,rt2,fs_fp16_rt1,rt2,now_fp32_r1..r4,stock_fp32_r1,r2}/`; analysis `.../trt_front/analysis/`; section 13.8 |

## 11. Files (all new, `scripts/autoware/` unless noted)

`bevformer_export_onnx.sh`, `bevformer_export/{requirements-routeA.txt, derryhub_cpu_trace.patch, export_driver.py, identity_surgery.py, check_onnx.py, smoke_reference.py}`, `bevformer_trt_smoke.sh`, `bevformer_synth_pub.py`, `bevformer_smoke_report.py`, `p3d_common.sh`, `replay_bevformer.sh`, `replay_bevformer_inside.sh`, `replay_bevformer.launch.xml`, `bevformer_trt_guard.py`, `bevformer_trt_prep.sh`, `docs/phase3/bevformer-baseline.md`. The recorder is `bevdet_recorder.py`, reused unchanged. The shared tools (`compare_detections.py`, `p3c_common.sh`, `replay_bevdet*.sh`, ...) are imported or read, never edited.

## 12. Review corrections (wave 2)

Four independent reviewers read the wave-1 scripts and this page. Each claim was re-checked before it was acted on; what changed, and why:

| Id (reviewer) | What was found | Change |
| --- | --- | --- |
| W2 (scripts-measure) | VERIFIED in the node log of `p019_fp32_t0.2_r1`: the node prints `BEVFormer initialization complete` and 3.35 ms later `=== BEVFormer Node Initialization Complete ===`. The replay harness and the guard wait for the second line; `bevformer_smoke_report.py` measured "node start to initialised" up to the first. | The report now uses the line the replay waits for. Re-run on the saved smoke runs (`$TTAW_HOME/tmp/p3d/smoke_a`, read only, output in a scratch directory): p50 1.36 s becomes 1.37 s (fp32) and 0.96 s becomes 0.97 s (fp16); the table in section 4 is updated. The saved `report.txt` of the smoke run is left as it was written. |
| W3 (scripts-measure) | `replay_bevformer_inside.sh` put `${NODE_ENV[*]}` into a `bash -c` string, joined by IFS. Safe only because `replay_bevformer.sh` limits the characters of `--node-env`; the inside script itself had no check, so `--node-env -i` would have been handed to `env` as an option. | Each entry is now shell-quoted with `printf %q` before it enters the `bash -c` string, and the inside script itself refuses an entry that is not `NAME=value`. Tested with the real `setsid` line against a stub `ros2`: no entry, two plain entries, and entries with a space, a quote, `$(...)` and `;` all reach the child as one environment variable each, with no command run. The host script's stricter character check is unchanged. |
| W4 (scripts-measure) | `identity_surgery.py` printed a warning and exited 0 when the number of replaced nodes was not 4, so a standalone run could produce a file from a changed graph. | It prints an error, exits 1 and writes no output when the count is not 4 (`bevformer_export_onnx.sh` runs it under `set -o pipefail` with `|| die`, so the export stops). VERIFIED: on the raw export it still replaces 4 nodes and the output has sha256 `91e36a98...b2dc`, equal to the pinned ONNX; on the already-processed ONNX (0 nodes) it exits 1 and writes nothing. |
| W1 (scripts-measure and reference-bag-contract) | `bevformer_jpeg_sensitivity.py` docstring said the latency variants move the `ref_time` delay by -4.5 and +5.5 ms; the code and `bevformer-reference.md` (section 6) have -3 and +7 ms (0.000 s and 0.010 s from the default 0.003 s). | Docstring corrected (code and the reference page were right). VERIFIED from the `ref_times.json` files: the fitted delays span 0.5 to 12 ms on bag 019 and -1.5 to 6 ms on bag 090, that is -4.5 to +9 ms from the default; the two test points are asymmetric on purpose. |
| W5 (scripts-measure) | `test_compare_bevformer.py` imports `ref_bevformer_cpu.py`, and through `test_compare_bevdet.py` `ref_bevdet_cpu.py`, which need numpy; on a Python without numpy (`python3 -I` here: numpy lives in the user site) it stopped at import. | The two imports are optional; the three tests that need them report `SKIP` (never `PASS`) and the other 14 run. VERIFIED: normal run 17 tests, 0 failed; `python3 -I` run 17 tests, 0 failed, 3 SKIPPED. A run with SKIP lines is a partial run. |

Not changed on this page: the numbers of sections 4 and 7 other than the one in the table above; the saved logs under `$TTAW_HOME/logs/phase3d` and `$TTAW_HOME/tmp/p3d`.

## 13. Addendum (wave 2): the patched node and the front_stamp cells

Task trt-front of the wave-2 workflow, 2026-11-22, Machine 1 (RTX 5090). The cells ran from 20:24 to 21:04 KST (11:24 to 12:04 UTC). **VERIFIED** = seen in command output of this task, **REPORTED** = read in a document, **INFERENCE** = deduced. The Tenstorrent chip, a TT server, `tt-smi`, `/dev/tenstorrent` and port 20000 were not touched; the owner's containers `ttaw-aw-viz` and `tt-model-diffusion-planner-p150-default` ran throughout and appear only in `docker ps` listings. `aw_ws` (the pristine TensorRT baseline workspace) was not touched: no file below it is newer than the start of this task.
Raw outputs (outside git): `$TTAW_HOME/logs/phase3d/trt_front/`, the layout of `trt_prep`: `p<seq>_<cell>/` (`replay_bag/`, `bboxes.jsonl`, `summary.json`, `node.log`, `provenance.txt`, `params_effective_key_lines.txt`, `attempts/`), `p<seq>_<cell>.console`, `matrix.log`, `matrix_run{1,2,3}.console`, `analysis/` (`cells.{md,tsv}`, `groups.md`, `determinism.md`, `cross.md`, `loglines.md`, `rate_row.md`, `analysis.json`, `cmpbf_p019/`, `cmpbf_p090/`), `safety/` (the install listings), `build/`, `linkcheck.txt`, `abi_check.txt`, `overlay_check_verify.txt`.

### 13.1 Results in short

1. **The patched `autoware_tensorrt_bevformer` is installed and built in `aw_ws_tt` and nothing else of the install changed.** `overlay_sync.sh apply`, then `build_bevformer_node.sh --ws aw_ws_tt` (only this package, 21 s). All 2,652 files of `aw_ws_tt/install` that existed before are present with the same sha256 after the build and after all 36 replays; the only new files are the 65 of `install/autoware_tensorrt_bevformer`. The five packages that the task names as read by the owner's simulator (planner, client, CenterPoint, YOLOX, BEVDet) have identical tree hashes before and after (13.2, 13.6).
2. **The harness runs the node from the `aw_ws_tt` install with `ref_time_source` and an explicit `backend`**, installed read-only in the container; default behaviour unchanged; 40 offline checks, 6 mutations caught (13.3).
3. **Regression: the patched node with the default timing (`now`) reproduces the stock node within the recorded noise.** Same engine, both bags, rate 0.5, threshold 0.1, fp32: 15 outputs in every run; the node log has the same 53 line templates in every run, with the same counts; at the same idle host the callback time is equal (later frames p50 284 and 286 ms against 286 and 288 ms for the stock node); the library set is the same apart from the three libraries of the tt backend, and the CUDA and TensorRT symbols are the same. The detection lists agree with the stock cells as well as two stock cells agree with each other on bag 019; **on bag 090 four of eight patched-against-stock pairs lie slightly below the lowest noise pair** (by up to 0.0074 in three of the four match rates), all four in pairs with the two patched runs that ran at a host load of 17 (13.4). Not bit-identical (neither are two stock runs).
4. **The front_stamp repeats ARE bit-identical: 30 of 30 pairs, 449 of 449 frame pairs, and the serialized messages (header, object ids, every field) are byte-equal in 449 of 449** (fp32 5 repeats and fp16 3 repeats per bag at rate 0.5, 2 repeats per engine and bag at rate 1.0; the host load was 16 to 18 for some repeats and 1 to 3 for others). With the stock timing (`now`) no frame of 12 pairs of the patched node and of 2 pairs of the stock node is bit-equal (0 of 210). **The stock `now()` reference time is the source of the repeat noise of wave 1** (13.5.2); the TensorRT engine adds none on these inputs.
5. **front_stamp also removes about 100 ms of host time per callback**: fp32 later frames p50 186 to 192 ms against 283 to 286 ms (alternating cells at an idle host, both bags; pre-processing 116 to 122 against 216 to 218 ms), first callback 345 to 355 against 445 to 449 ms. The engine time is the same (fp32 about 45 ms, fp16 about 25 ms) (13.5.3). Cause of the 100 ms: INFERENCE (the stock timing waits in `canTransform` for a transform at the node's own clock, 13.5.3).
6. **The two timing sources do not give the same boxes**: the stock timing publishes them in the LIDAR_TOP frame of the moment `now()` (a translation of 5.2 to 5.8 m per frame on bag 019 and 7.2 to 8.8 m on bag 090, along the direction of travel); after removing that translation only 42 to 45 % of the boxes match. Every TT-versus-TensorRT comparison therefore needs both sides on the same `ref_time_source` (decision L3) (13.5.4).
7. **B16 against B32 under front_stamp is one number per bag, not a distribution** (the repeats are bit-identical): card rule recall / precision at 0.5 m for scores of at least 0.2: 0.9988 / 0.9977 (019), 0.9971 / 0.9915 (090); all boxes 0.9845 / 0.9820 and 0.9848 / 0.9809 (13.5.5). The repeat floor of the TensorRT baseline under front_stamp is exactly zero (INFERENCE for the pre-registration: valid for these inputs, this engine, this GPU and driver).
8. **Rate row (real time, rate 1.0)**: fp32 on bag 019 lost the second key frame in both runs (14 outputs, host load 17, first callback 561 and 602 ms, over the 500 ms period); all other rate-1.0 cells gave 15 outputs. Output period p99 is within 750.1 ms in 7 of 8 cells (one fp32 run of bag 019: 770 ms) (13.5.6).

### 13.2 Installing and building the patched package in `aw_ws_tt` (VERIFIED)

The owner's simulator runs from `aw_ws_tt/install` (diffusion planner, `autoware_tt_client`, CenterPoint, YOLOX, BEVDet). Nothing of them may change. In order:

1. **Listing before anything was touched** (`safety/before_install.{files.sha256,links.txt,dirs.txt}`): sha256 of the 2,652 files of `aw_ws_tt/install`, its 1 symbolic link (`autoware_tensorrt_yolox/.../yolox.launch.xml`) and its 1,238 directories (the five packages above have 65, 43, 56, 56 and 41 files); the sha256 of the 7 stamp files of the workspace; the `git status` of the source tree (78 changed or new paths) with the sha256 of those files (`before_src_*`).
2. **How patch 0004 was installed** (read in `bevdet-backend.md` and the headers of `overlay_sync.sh` and `build_overlay.sh`): `overlay_sync.sh apply`, then a one-package `colcon build` in a `--no-gpu` container (`build_bevdet_node.sh`). `overlay_sync.sh build` was **not** used: it calls `build_overlay.sh --ws ... --pin autoware_diffusion_planner --pin autoware_lidar_centerpoint [--pin autoware_tt_client]`, and `--pin` replaces the default pin list as a whole, so it would rebuild the 56 packages of the plan, the planner the simulator runs among them. The BEVFormer twin is `build_bevformer_node.sh`.
3. `scripts/autoware/overlay_sync.sh apply`: patches 0001 to 0004 "already applied" (left alone), **0005 applied** (sha256 `c99d58db...bd1df88`, the revision after the wave-2 review), `autoware_tt_client` synced (unchanged), `overlay_patch.sha256` rewritten by the script (it now says "bevformer worktree equals the tracked patch"). The source tree changed in 15 `git status` lines, **all below `perception/autoware_tensorrt_bevformer`**; the 78 files modified before are byte-identical.
4. `nice -n 10 scripts/autoware/build_bevformer_node.sh --ws $TTAW_HOME/aw_ws_tt --jobs 8 --name ttaw-p3d-trtfront-build` in the background (`--no-gpu` container, `CUDA_VISIBLE_DEVICES` empty, `colcon build --packages-select autoware_tensorrt_bevformer`, Release, `BUILD_TESTING=OFF`, CUDA architectures 120): **rc 0, `Finished <<< autoware_tensorrt_bevformer [21.2s]`**, 0 GPU devices in the container, no `--with-client` (the client is installed and was not rebuilt). No test was run in `aw_ws_tt` (a test build flips the package to `BUILD_TESTING=ON`; the 59 gtests ran in the private workspace, REPORTED in `bevformer-backend.md` section 10).
5. **After the build** (`safety/after_build_install.*`): 2,717 files, 2,652 before. **Every one of the 2,652 lines of the before listing is present unchanged** (sorted `comm`: 0 missing or changed); the 65 new files are all below `install/autoware_tensorrt_bevformer/`; the link listing is identical; no directory was added outside the new package and none is missing. The ten generated top-level scripts of colcon (`setup.*`, `local_setup.*`, `_local_setup_util_*.py`) were rewritten by colcon with **identical content** (only the modification time moved; their hashes are in the listing). The stamp files other than `overlay_patch.sha256` (`overlay_fingerprint.txt`, `overlay_plan.json`, `overlay_packages.txt`, `overlay.repos`, `overlay_build_history.log`, `overlay_test_result.txt`) are byte-identical (sha256 checked); `overlay_patch.sha256` is the one changed stamp, written by `overlay_sync.sh apply` as intended. `overlay_check.py verify` (container, `install/` bound read-only, existing fingerprint and plan; `overlay_check_verify.txt`): every check PASS; the NOTE now lists `autoware_tensorrt_bevformer` together with `autoware_tensorrt_bevdet` and `autoware_tensorrt_yolox` as installed packages that are not in the plan but have a source in `src/` (the status of the other two patched packages; the plan and the fingerprint were deliberately not regenerated).
6. Other changes colcon made (all outside what the simulator reads): `build/autoware_tensorrt_bevformer/` created, `build/compile_commands.json` rewritten, `log/build_2026-11-22_11-19-28/` added and `log/latest*` moved. The modification time of one 150 MB git pack of the source tree (`.git/objects/pack/pack-b74b3a1e...pack`) moved to 20:19:18 (INFERENCE: git touches a pack when `overlay_sync.sh` re-writes an object that it already holds; the content was not re-hashed; the `.idx` is unchanged).
7. Installed binaries (`safety/bevformer_installed_binaries.sha256`): `libautoware_tensorrt_bevformer.so` `573f108d...`, `libtensorrt_ops.so` `f9b4786a...`, `autoware_tensorrt_bevformer_node` `020f98b4...`; the prebuilt files of the image have `0e368286...`, `dea84a41...`, `7628230b...`. They differ, as they must (another build and the patch). All 36 `provenance.txt` files show the patched node binary `020f98b4...` for the patched cells and `7628230b...` for the stock control cells.
8. **A side effect to know**: a container that sources `aw_ws_tt/install` now finds the patched package before the image's prebuilt one (`ros2 pkg prefix` says `/ws/install/autoware_tensorrt_bevformer`). With the default parameters it behaves like the stock node (13.4). None of `run_planning_sim.sh`, `run_rviz_sim.sh`, `sim_common.sh`, `drive_planning_sim.py`, `obstacle_scenario.py`, `run_logging_sim.sh` mentions BEVFormer (grep), so the owner's simulator does not launch it as far as the scripts show (the running containers were not inspected).

### 13.3 The replay harness: what was added (additive; default behaviour unchanged)

`scripts/autoware/replay_bevformer.sh` already had `--stack patched [--ws DIR]` (the node of the workspace's `install`; default `$TTAW_HOME/aw_ws_tt` when the package is installed there). Added:

| Option | What it does |
| --- | --- |
| `--ref-time-source now\|front_stamp` | with `--stack patched`: writes `ref_time_source: <value>` as a top-level key into the copy of the stock parameter file (right below `ros__parameters:`) and **checks it on the running node** with `ros2 param get` (exit 3 when the node does not have the value). The prebuilt node does not declare the parameter and would ignore it silently, so the option is refused with `--stack prebuilt`, with `--param-file` (that file is passed through unchanged) and with `--backend tt`. Without the option nothing is written and the node's own default (`now`) applies. |
| `--node-param K=V` | the general form, repeatable: `ref_time_source=now\|front_stamp` and `backend=tensorrt\|trt` (an explicit backend; the default is `tensorrt` anyway), same checks. |
| `--ws-install-ro` | binds `<ws>/install` read-only over `/ws/install` in the container (a nested bind over the rw workspace mount of `run.sh`), so nothing a replay does can write into the installed packages. Off by default. All patched cells of this task use it. VERIFIED in a throwaway container: `/proc/mounts` shows `/ws` as `rw` and `/ws/install` as `ro` (`ro_mount_check.txt`). |

Also: `provenance.txt` and `run_meta.json` carry the node parameters and the read-only flag, `params_effective_key_lines.txt` lists `ref_time_source` next to `backend`, `env_check.txt` holds the `ros2 param get` answers (in every front_stamp cell: `ref_time_source -> String value is: front_stamp`, `backend -> String value is: tensorrt`). The engines are only read (md5 in every `provenance.txt`: `4d1e6a60e06d323a023fd82e47d1a336` fp16 and `67575824b4c054fc93860f3d0f6907e7` fp32, equal to section 2 in all 36 runs; **no engine was built**).

**Default behaviour unchanged** (VERIFIED): for five invocations (prebuilt fp32 and fp16, patched with `--ws`, `--no-gpu`, and one with `--clock-hz`, `--node-env`, `--max-attempts`, `--expect`) the `--dry-run` output of the edited script equals the output of the script of commit `7dac0cb` line by line (after replacing the scripts directory path), except for the one added info line `node params: none   workspace install read-only: no`.

**Test**: `scripts/autoware/replay_bevformer_test.sh` (no container, no ROS, no docker call): **40 checks, all pass**. Host side by `--dry-run`: default unchanged, forwarding of the options, the read-only mount, the refusals; container side: the parameter-file block and `check_node_params` are cut out of the REAL `replay_bevformer_inside.sh` by their marker lines and run against stubs (stock file byte-identical without options; with options exactly the inserted lines, YAML parsed back with PyYAML; an existing key and a missing `ros__parameters` line refused with exit 2; `check_node_params` passes a node that has the values and fails for a wrong value and for an undeclared parameter, which is what the prebuilt node answers; bad arguments exit 2 before anything is created). **Six mutations** of the two scripts (indentation of the inserted key, `check_node_params` always true, prebuilt stack allowed, default read-only mount, node params not forwarded, duplicate key allowed) were each caught by one to three checks. Not tested offline: the real `docker` mount and `ros2 param get`; they ran in every cell below. The guard's `selftest` (`bevformer_trt_guard.py`) and `test_compare_bevformer.py` (17 tests, 3 skipped without numpy under `-I`) still pass.

**New files**: `scripts/autoware/replay_bevformer_front.sh` (modes `run`, `analyze`, `cardrule`, `install-hash`, `linkcheck`; the scripts are frozen to `$TTAW_HOME/tmp/p3d/frozen/<UTC>_front/` before a run), `replay_bevformer_front_analysis.py` (stdlib, `python3 -I`), `replay_bevformer_test.sh`.

### 13.4 Regression: the patched node with the default timing against the stock node

**What the patch changes on the TensorRT path** (read in the patch, VERIFIED by reading): one line of `callback()` (`ref_time = ref_time_front_stamp_ ? front stamp : this->now()`), `if (use_tt_)` branches (`initModel`, `checkInitialization`, `callback`) that are skipped, and the constructor declares `ref_time_source` and `backend`. Nothing else of the stock path moves.

**Cells**: the patched node, no `ref_time_source` passed (so the node's default `now`; `params_effective_key_lines.txt`: `ref_time_source: now`, `backend: tensorrt`), fp32 engine, rate 0.5, threshold 0.1: `now_fp32_r1`, `r2` (run first, host load 17) and `r3`, `r4` (alternating with the front_stamp cells, idle host). Against them the stock cells of `trt_prep` (`p<seq>_fp32_t0.1_r1`, `r2`; REPORTED load 14 to 17) and, as a control in the conditions of `r3`, `r4`, the stock prebuilt node run again (`stock_fp32_r1`, `r2`, idle host, `--stack prebuilt`). Comparison with `bevformer_compare.sh` (card rule, `analysis/cmpbf_p019/`, `cmpbf_p090/`); `cross.md` has the same pairs with the greedy rule of the guard.

* **Outputs and log lines**: 15 outputs in all 12 runs of this task (patched `now`: 4 per bag; stock again: 2 per bag) and in the 4 stock runs of `trt_prep`; the node log of each of those 16 runs reduces to **53 line templates** (time stamp removed, numbers replaced, the package prefix replaced), the same 53 in the stock and in the patched runs, with the same counts (15 of each of `Pre-processing`, `TRT Engine`, `Inference`, `Post-processing`, `Detections`; 1 warning: the `tf2_buffer` jump back in time when the player's clock starts); no line mentions the tt backend or a failed detection (`analysis/loglines.md`, runs of `trt_prep` and `trt_front`). No node error line in any of the 36 runs; 36 of 36 stops "finished cleanly".
* **Timing at the same conditions** (idle host, later frames, ms; first callback): patched `now` 284.3 / 286.1 p50 (019 / 090), first 445, 448 and 448, 449; stock again 286.0 / 288.0 p50, first 452, 456 and 454, 456; engine time p50 44.7 / 46.9 against 46.1 / 46.8. Equal within a few ms.
* **Links** (`linkcheck.txt`; `ldd`, `readelf -d`, `nm -D` in a `--no-gpu` container, prebuilt against patched): `libtensorrt_ops.so` identical NEEDED list (6) and `ldd` output, same 4 CUDA / TensorRT symbols imported; the node executable the same (7 NEEDED, 0 CUDA symbols); `libautoware_tensorrt_bevformer.so` 26 against 29 NEEDED: **the three added are `libautoware_tt_client.so`, `libautoware_internal_debug_msgs__rosidl_typesupport_cpp.so` and `libopencv_imgcodecs.so.4.5d`** (the tt backend), `libnvinfer.so.10` and `libnvonnxparser.so.10` stay, and the 3 CUDA / TensorRT symbols the library imports are the same set. `bevformer_abi_check.sh --ws aw_ws_tt`: **ALL ABI CHECKS PASSED** (every exported symbol of the package's own namespaces still exported, `libtensorrt_ops.so` exports the same 381 symbols, registration, launch file and parameter file byte-identical to the prebuilt package's, no CUDA or TensorRT symbol in `tt_backend.cpp.o`).
* **Detection lists** (not bit-identical, as no two runs with the `now` timing are). Recall / precision at 0.5 m, same label, from the band counts of ONE greedy matching (`match_by_distance_m` of `compare.json`: the objects of the band are counted among the pairs of that matching). **Correction of 2026-11-23:** this table was first labelled "card rule"; it is not. The card rule of `bevformer_compare.sh` matches the band against ALL boxes of the other list (two independent matchings) and differs from this table in 8 of the 26 pairs, by 0.0007 to 0.0029 in one precision value each (independent re-derivation from the raw `bboxes.jsonl`, wave 3). The numbers below reproduce exactly under the definition just given; centre error of matched pairs with a score of at least 0.2:

| pair (B against A) | kind | recall / precision, score >= 0.2 | recall / precision, all boxes | score error >= 0.2 p95 / max | centre error >= 0.2 p50 / p95 / max (m) |
| --- | --- | --- | --- | --- | --- |
| **bag 019** | | | | | |
| PATCHED now r2 against PATCHED now r1 | noise | 0.9965 / 0.9965 | 0.9805 / 0.9798 | 0.0261 / 0.5673 | 0.037 / 0.157 / 0.390 |
| PATCHED now r3 against PATCHED now r1 | noise | 1.0000 / 0.9988 | 0.9824 / 0.9805 | 0.0290 / 0.6385 | 0.041 / 0.179 / 0.479 |
| PATCHED now r4 against PATCHED now r3 | noise | 1.0000 / 1.0000 | 0.9993 / 1.0000 | 0.0023 / 0.0164 | 0.004 / 0.009 / 0.400 |
| STOCK trt_prep r2 against STOCK trt_prep r1 | noise | 0.9954 / 0.9942 | 0.9831 / 0.9799 | 0.0343 / 0.8594 | 0.035 / 0.125 / 0.449 |
| STOCK again r2 against STOCK again r1 | noise | 1.0000 / 1.0000 | 0.9941 / 0.9922 | 0.0132 / 0.3747 | 0.021 / 0.048 / 0.402 |
| PATCHED now r1 against STOCK trt_prep r1 | cross | 0.9965 / 0.9977 | 0.9818 / 0.9824 | 0.0338 / 0.5971 | 0.052 / 0.193 / 0.448 |
| PATCHED now r1 against STOCK trt_prep r2 | cross | 0.9965 / 0.9965 | 0.9812 / 0.9850 | 0.0287 / 0.6345 | 0.022 / 0.144 / 0.307 |
| PATCHED now r2 against STOCK trt_prep r1 | cross | 0.9954 / 0.9954 | 0.9831 / 0.9831 | 0.0290 / 0.6174 | 0.032 / 0.126 / 0.459 |
| PATCHED now r2 against STOCK trt_prep r2 | cross | 0.9954 / 0.9965 | 0.9851 / 0.9883 | 0.0248 / 0.6294 | 0.021 / 0.114 / 0.456 |
| PATCHED now r3 against STOCK again r1 | cross | 1.0000 / 1.0000 | 0.9928 / 0.9916 | 0.0156 / 0.4266 | 0.025 / 0.051 / 0.358 |
| PATCHED now r3 against STOCK again r2 | cross | 1.0000 / 1.0000 | 0.9981 / 0.9987 | 0.0032 / 0.0237 | 0.006 / 0.013 / 0.409 |
| PATCHED now r4 against STOCK again r1 | cross | 1.0000 / 1.0000 | 0.9928 / 0.9922 | 0.0136 / 0.3748 | 0.022 / 0.048 / 0.384 |
| PATCHED now r4 against STOCK again r2 | cross | 1.0000 / 1.0000 | 0.9981 / 0.9993 | 0.0010 / 0.0073 | 0.002 / 0.004 / 0.037 |
| **bag 090** | | | | | |
| PATCHED now r2 against PATCHED now r1 | noise | 0.9897 / 0.9911 | 0.9725 / 0.9718 | 0.0507 / 0.5386 | 0.072 / 0.231 / 0.374 |
| PATCHED now r3 against PATCHED now r1 | noise | 0.9956 / 0.9985 | 0.9821 / 0.9808 | 0.0444 / 0.5194 | 0.052 / 0.181 / 0.421 |
| PATCHED now r4 against PATCHED now r3 | noise | 1.0000 / 1.0000 | 0.9979 / 0.9986 | 0.0069 / 0.0914 | 0.005 / 0.060 / 0.266 |
| STOCK trt_prep r2 against STOCK trt_prep r1 | noise | 0.9971 / 0.9970 | 0.9938 / 0.9952 | 0.0152 / 0.4804 | 0.000 / 0.100 / 0.316 |
| STOCK again r2 against STOCK again r1 | noise | 0.9970 / 0.9956 | 0.9938 / 0.9931 | 0.0172 / 0.4398 | 0.001 / 0.100 / 0.424 |
| PATCHED now r1 against STOCK trt_prep r1 | cross | 0.9926 / 0.9897 | 0.9752 / 0.9732 | 0.0488 / 0.7408 | 0.061 / 0.211 / 0.451 |
| PATCHED now r1 against STOCK trt_prep r2 | cross | 0.9896 / 0.9867 | 0.9731 / 0.9697 | 0.0659 / 0.7408 | 0.087 / 0.233 / 0.425 |
| PATCHED now r2 against STOCK trt_prep r1 | cross | 0.9882 / 0.9896 | 0.9779 / 0.9752 | 0.0479 / 0.5874 | 0.032 / 0.219 / 0.496 |
| PATCHED now r2 against STOCK trt_prep r2 | cross | 0.9881 / 0.9837 | 0.9738 / 0.9697 | 0.0520 / 0.5881 | 0.039 / 0.262 / 0.500 |
| PATCHED now r3 against STOCK again r1 | cross | 0.9985 / 0.9956 | 0.9869 / 0.9842 | 0.0410 / 0.7461 | 0.055 / 0.104 / 0.351 |
| PATCHED now r3 against STOCK again r2 | cross | 0.9985 / 0.9985 | 0.9890 / 0.9869 | 0.0367 / 0.7283 | 0.045 / 0.101 / 0.349 |
| PATCHED now r4 against STOCK again r1 | cross | 0.9970 / 0.9956 | 0.9848 / 0.9828 | 0.0322 / 0.7282 | 0.056 / 0.104 / 0.362 |
| PATCHED now r4 against STOCK again r2 | cross | 0.9985 / 0.9985 | 0.9876 / 0.9862 | 0.0301 / 0.7282 | 0.037 / 0.100 / 0.360 |

  Ranges (band counts of one matching, as the table above; VERIFIED from the table; the label "card rule" of the first version was wrong, see the correction above): **bag 019**: the five noise pairs (two of the stock node, three of the patched node) span recall 0.9805 to 0.9993 and precision 0.9798 to 1.0 (all boxes); the eight patched-against-stock pairs span 0.9812 to 0.9981 and 0.9824 to 0.9993: inside. With scores of at least 0.2 the noise spans 0.9954 to 1.0 and the cross pairs 0.9954 to 1.0: inside. **Bag 090**: noise 0.9725 to 0.9979 (recall) and 0.9718 to 0.9986 (precision), all boxes; cross 0.9731 to 0.9890 and 0.9697 to 0.9869: recall inside, the lowest precision (`PATCHED now r1 against STOCK trt_prep r2`, 0.9697) is 0.0021 below the lowest noise pair. With scores of at least 0.2 the cross pairs reach down to 0.9881 (recall) and 0.9837 (precision) against 0.9897 and 0.9911 for the lowest noise pair: **0.0016 and 0.0074 below**. The four pairs that fall below the noise range are the four of `PATCHED now r1` and `r2` (host load 17) against the `trt_prep` stock cells; the four pairs of `r3`, `r4` against the stock node run again in the same conditions (idle host) are inside the range, and the patched node's own pair `r2` against `r1` has the lowest noise of the table (0.9725 / 0.9718), so the loaded host gives larger differences between two runs of either node. **Under the real card rule** (independent re-derivation, wave 3, 2026-11-23) the same eight patched-against-stock pairs of bag 090 give: with scores of at least 0.2, 3 of 8 pairs below the lowest noise pair and at most 0.0045 below (the table's band counts: 4 of 8 and 0.0074); all boxes, 2 of 8 and at most 0.0007 below (band counts: 2 of 8 and 0.0021). The qualitative result is the same under both definitions: bag 019 inside the noise; bag 090 a few patched-against-stock pairs slightly below the lowest noise pair, all involving the two loaded-host patched runs `r1`, `r2`; with 8 cross pairs per bag a small systematic difference of the patched node under load can be neither excluded nor shown.
* **How to read it**: the noise of the `now` timing depends on the host (recall of all boxes between two runs: the two stock cells of bag 090 in `trt_prep` 0.9938, the two patched runs at load 17 0.9725, the two patched runs back to back at an idle host 0.9979). INFERENCE: with the same code on the TensorRT path the patched node should show the same spread, and the data are consistent with that; **no systematic difference was found, and none of the size of the lowest cross pair of bag 090 (about 0.002 to 0.007 of the match rate) can be excluded with 8 cross pairs per bag**. The regression claim of decision L4 holds in this form: "equal within the noise of the stock timing, not bit-identical".

### 13.5 The front_stamp cells

**What ran.** Per bag (`pandaset_019_bevformer`, `pandaset_090_bevformer`, 16 key frames, 15 outputs expected), score threshold 0.1, the patched node with `--ref-time-source front_stamp --node-param backend=tensorrt` (checked on the node in every cell): fp32 engine 5 repeats at rate 0.5 (`fs_fp32_r1` to `r3` as asked, `r4`, `r5` from the alternating timing check below), fp16 engine 3 repeats at rate 0.5 (`fs_fp16_r1` to `r3`), real time (rate 1.0) fp32 x2 and fp16 x2 (`fs_*_rt1`, `rt2`, **one attempt each, no selection**: the guard was told 14 outputs, so a run with 15 is "not accepted" by it, the files and the count are kept), the stock-timing cells (13.4). The matrix ran in three calls of `replay_bevformer_front.sh run` (the main matrix of 24 cells at host load 16 to 18 until the lead's other jobs ended during bag 090 and 1 to 3 afterwards, the alternating check and the stock control at idle). **36 runs, every one at its first attempt, no retry, 0 node error lines, 36 of 36 clean stops**; the guard's only "not accepted" are the six rate-1.0 cells that gave 15 outputs instead of the 14 it was told. The pre-processing and the TensorRT times in the tables are from the node's own log lines (callback time reconstructed from log time stamps, section 6); the host was shared with the lead's other jobs, so each row carries its host load (1-minute load average over the run, 32 logical CPUs).

#### 13.5.1 Per cell (outputs, guard, objects, callback time, engine time)

Times in ms. Callback = start of the callback to the end of the decode; TRT = the `TRT Engine` line (enqueue and synchronisation only). "Later" = frames 2 to 15 of that run (14 values, so p95, p99 and max are the top two values: read them as a range, not as tail estimates).

| bag | cell | outputs / expected | guard (attempts, accepted) | objects | first callback | later callbacks p50 / p95 / p99 / max | first TRT | later TRT p50 / p95 / p99 / max | callbacks over the wall period | load |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | fs_fp16_r1 | 15 / 15 | 1, a1 | 1552 | 457 | 270.5 / 315.0 / 341.5 / 341.5 | 91.0 | 26.98 / 29.31 / 31.74 / 31.74 | 0 | 16.3 |
| 019 | fs_fp16_r2 | 15 / 15 | 1, a1 | 1552 | 484 | 272.9 / 300.7 / 337.5 / 337.5 | 93.3 | 27.07 / 30.49 / 37.04 / 37.04 | 0 | 16.4 |
| 019 | fs_fp16_r3 | 15 / 15 | 1, a1 | 1552 | 481 | 258.1 / 278.9 / 302.6 / 302.6 | 107.5 | 26.04 / 29.16 / 30.59 / 30.59 | 0 | 17.5 |
| 019 | fs_fp16_rt1 | 15 / 14 | 1, None | 1552 | 494 | 273.4 / 321.9 / 329.5 / 329.5 | 100.0 | 26.9 / 29.25 / 29.67 / 29.67 | 0 | 17.7 |
| 019 | fs_fp16_rt2 | 15 / 14 | 1, None | 1552 | 493 | 273.4 / 291.1 / 300.4 / 300.4 | 129.6 | 26.05 / 29.64 / 30.36 / 30.36 | 0 | 16.7 |
| 019 | fs_fp32_r1 | 15 / 15 | 1, a1 | 1548 | 621 | 306.7 / 338.8 / 341.8 / 341.8 | 179.3 | 47.38 / 50.3 / 52.22 / 52.22 | 0 | 17.9 |
| 019 | fs_fp32_r2 | 15 / 15 | 1, a1 | 1548 | 562 | 290.6 / 331.5 / 336.3 / 336.3 | 175.7 | 47.9 / 51.48 / 54.78 / 54.78 | 0 | 16.8 |
| 019 | fs_fp32_r3 | 15 / 15 | 1, a1 | 1548 | 496 | 281.1 / 330.1 / 334.8 / 334.8 | 166.1 | 47.95 / 50.54 / 52.7 / 52.7 | 0 | 16.3 |
| 019 | fs_fp32_r4 | 15 / 15 | 1, a1 | 1548 | 351 | 185.7 / 188.8 / 199.4 / 199.4 | 119.5 | 45.0 / 46.97 / 47.09 / 47.09 | 0 | 1.6 |
| 019 | fs_fp32_r5 | 15 / 15 | 1, a1 | 1548 | 355 | 188.3 / 191.4 / 201.5 / 201.5 | 120.6 | 46.2 / 46.84 / 47.2 / 47.2 | 0 | 1.7 |
| 019 | fs_fp32_rt1 | 14 / 14 | 1, a1 | 1466 | 561 | 295.9 / 321.0 / 326.1 / 326.1 | 191.9 | 48.35 / 50.39 / 55.09 / 55.09 | 1 | 17.1 |
| 019 | fs_fp32_rt2 | 14 / 14 | 1, a1 | 1466 | 602 | 283.9 / 319.5 / 325.9 / 325.9 | 187.7 | 48.45 / 51.24 / 52.08 / 52.08 | 1 | 17.2 |
| 019 | now_fp32_r1 | 15 / 15 | 1, a1 | 1536 | 663 | 390.2 / 421.8 / 431.9 / 431.9 | 216.6 | 49.06 / 50.4 / 50.55 / 50.55 | 0 | 16.7 |
| 019 | now_fp32_r2 | 15 / 15 | 1, a1 | 1537 | 659 | 389.5 / 410.4 / 425.5 / 425.5 | 174.0 | 49.75 / 52.78 / 53.5 / 53.5 | 0 | 17.7 |
| 019 | now_fp32_r3 | 15 / 15 | 1, a1 | 1539 | 445 | 285.0 / 287.8 / 302.5 / 302.5 | 122.3 | 44.71 / 46.11 / 46.29 / 46.29 | 0 | 1.8 |
| 019 | now_fp32_r4 | 15 / 15 | 1, a1 | 1538 | 448 | 283.4 / 293.6 / 298.8 / 298.8 | 121.8 | 44.4 / 47.01 / 47.16 / 47.16 | 0 | 1.4 |
| 019 | stock_fp32_r1 | 15 / 15 | 1, a1 | 1537 | 452 | 285.4 / 288.3 / 296.4 / 296.4 | 119.5 | 44.66 / 47.16 / 47.21 / 47.21 | 0 | 1.8 |
| 019 | stock_fp32_r2 | 15 / 15 | 1, a1 | 1540 | 456 | 286.0 / 288.2 / 294.9 / 294.9 | 122.7 | 46.07 / 47.16 / 47.38 / 47.38 | 0 | 1.4 |
| 090 | fs_fp16_r1 | 15 / 15 | 1, a1 | 1518 | 316 | 167.3 / 176.8 / 179.9 / 179.9 | 72.3 | 24.4 / 24.77 / 24.86 / 24.86 | 0 | 7.0 |
| 090 | fs_fp16_r2 | 15 / 15 | 1, a1 | 1518 | 297 | 173.5 / 178.0 / 185.8 / 185.8 | 71.1 | 24.9 / 25.78 / 25.91 / 25.91 | 0 | 3.2 |
| 090 | fs_fp16_r3 | 15 / 15 | 1, a1 | 1518 | 315 | 171.1 / 172.2 / 181.9 / 181.9 | 71.6 | 24.9 / 25.66 / 25.71 / 25.71 | 0 | 2.3 |
| 090 | fs_fp16_rt1 | 15 / 14 | 1, None | 1518 | 309 | 165.4 / 174.4 / 185.7 / 185.7 | 71.8 | 25.01 / 25.7 / 25.81 / 25.81 | 0 | 2.0 |
| 090 | fs_fp16_rt2 | 15 / 14 | 1, None | 1518 | 301 | 168.1 / 170.7 / 182.9 / 182.9 | 71.5 | 25.14 / 25.84 / 28.09 / 28.09 | 0 | 1.7 |
| 090 | fs_fp32_r1 | 15 / 15 | 1, a1 | 1512 | 545 | 287.2 / 307.8 / 316.7 / 316.7 | 180.4 | 48.42 / 50.83 / 53.39 / 53.39 | 0 | 17.4 |
| 090 | fs_fp32_r2 | 15 / 15 | 1, a1 | 1512 | 534 | 302.7 / 356.5 / 364.5 / 364.5 | 199.8 | 48.88 / 53.74 / 57.74 / 57.74 | 0 | 18.4 |
| 090 | fs_fp32_r3 | 15 / 15 | 1, a1 | 1512 | 569 | 294.9 / 337.6 / 338.3 / 338.3 | 209.1 | 50.24 / 52.38 / 53.79 / 53.79 | 0 | 10.9 |
| 090 | fs_fp32_r4 | 15 / 15 | 1, a1 | 1512 | 353 | 187.9 / 190.7 / 198.4 / 198.4 | 121.4 | 47.52 / 47.88 / 47.88 / 47.88 | 0 | 1.7 |
| 090 | fs_fp32_r5 | 15 / 15 | 1, a1 | 1512 | 345 | 191.7 / 196.2 / 197.9 / 197.9 | 119.4 | 46.13 / 47.28 / 47.29 / 47.29 | 0 | 2.5 |
| 090 | fs_fp32_rt1 | 15 / 14 | 1, None | 1512 | 350 | 189.3 / 193.5 / 202.7 / 202.7 | 119.8 | 45.33 / 46.39 / 47.27 / 47.27 | 0 | 2.1 |
| 090 | fs_fp32_rt2 | 15 / 14 | 1, None | 1512 | 353 | 195.0 / 202.9 / 203.9 / 203.9 | 120.9 | 44.81 / 47.23 / 47.25 / 47.25 | 0 | 2.1 |
| 090 | now_fp32_r1 | 15 / 15 | 1, a1 | 1453 | 513 | 395.3 / 457.4 / 465.6 / 465.6 | 140.1 | 49.2 / 51.12 / 51.41 / 51.41 | 0 | 16.8 |
| 090 | now_fp32_r2 | 15 / 15 | 1, a1 | 1454 | 627 | 382.3 / 415.6 / 435.4 / 435.4 | 180.3 | 46.8 / 50.62 / 50.66 / 50.66 | 0 | 16.2 |
| 090 | now_fp32_r3 | 15 / 15 | 1, a1 | 1455 | 448 | 286.3 / 288.8 / 300.4 / 300.4 | 120.5 | 46.92 / 47.43 / 48.02 / 48.02 | 0 | 1.6 |
| 090 | now_fp32_r4 | 15 / 15 | 1, a1 | 1454 | 449 | 285.1 / 296.8 / 297.7 / 297.7 | 122.3 | 46.11 / 49.49 / 49.61 / 49.61 | 0 | 2.3 |
| 090 | stock_fp32_r1 | 15 / 15 | 1, a1 | 1451 | 454 | 289.2 / 297.2 / 303.4 / 303.4 | 121.6 | 46.49 / 47.15 / 47.42 / 47.42 | 0 | 1.7 |
| 090 | stock_fp32_r2 | 15 / 15 | 1, a1 | 1452 | 456 | 284.5 / 291.5 / 304.5 / 304.5 | 118.9 | 45.97 / 47.41 / 47.5 / 47.5 | 0 | 1.9 |

Guard column: `1, a1` = one attempt, accepted; `1, None` = one attempt, not accepted because the guard expected 14 outputs and the run gave 15 (`fs_*_rt*`). Outputs 14 on bag 019, fp32, rate 1.0: the second key frame was lost (section 7.3); on bag 090 the first callback was 350 ms at an idle host and no set was lost.

**Pooled by host condition** (the repeats of a group pooled; `analysis/groups.md`):

| bag | group | host | repeats | outputs per repeat | first callback per repeat (ms) | later callbacks (n; p50 / p95 / p99 / max) | pre-processing of later frames (p50) | first TensorRT call per repeat (ms) | later TensorRT calls (p50 / p95 / p99 / max) | host load (mean 1-min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | front_stamp fp16 rate 0.5 | loaded host (load >= 5) | 3 | 15, 15, 15 | 457, 484, 481 | 42; 265.0 / 315.0 / 341.5 / 341.5 | 201.0 | 91.0, 93.3, 107.5 | 26.93 / 30.59 / 37.04 / 37.04 | 16.3, 16.4, 17.5 |
| 019 | front_stamp fp16 rate 1.0 | loaded host (load >= 5) | 2 | 15, 15 | 494, 493 | 28; 274.3 / 321.9 / 329.5 / 329.5 | 211.0 | 100.0, 129.6 | 26.9 / 29.67 / 30.36 / 30.36 | 17.7, 16.7 |
| 019 | front_stamp fp32 rate 0.5 | idle host (load < 5) | 2 | 15, 15 | 351, 355 | 28; 187.8 / 199.4 / 201.5 / 201.5 | 117.0 | 119.5, 120.6 | 46.2 / 47.09 / 47.2 / 47.2 | 1.6, 1.7 |
| 019 | front_stamp fp32 rate 0.5 | loaded host (load >= 5) | 3 | 15, 15, 15 | 621, 562, 496 | 42; 293.3 / 338.6 / 341.8 / 341.8 | 202.0 | 179.3, 175.7, 166.1 | 47.9 / 52.22 / 54.78 / 54.78 | 17.9, 16.8, 16.3 |
| 019 | front_stamp fp32 rate 1.0 | loaded host (load >= 5) | 2 | 14, 14 | 561, 602 | 26; 290.5 / 325.9 / 326.1 / 326.1 | 208.0 | 191.9, 187.7 | 48.35 / 52.08 / 55.09 / 55.09 | 17.1, 17.2 |
| 019 | patched node, stock timing (now) fp32 rate 0.5 | idle host (load < 5) | 2 | 15, 15 | 445, 448 | 28; 284.3 / 298.8 / 302.5 / 302.5 | 217.0 | 122.3, 121.8 | 44.7 / 47.01 / 47.16 / 47.16 | 1.8, 1.4 |
| 019 | patched node, stock timing (now) fp32 rate 0.5 | loaded host (load >= 5) | 2 | 15, 15 | 663, 659 | 28; 391.7 / 425.5 / 431.9 / 431.9 | 305.0 | 216.6, 174.0 | 49.45 / 52.78 / 53.5 / 53.5 | 16.7, 17.7 |
| 019 | STOCK prebuilt node (run again) fp32 rate 0.5 | idle host (load < 5) | 2 | 15, 15 | 452, 456 | 28; 286.0 / 294.9 / 296.4 / 296.4 | 218.0 | 119.5, 122.7 | 46.07 / 47.21 / 47.38 / 47.38 | 1.8, 1.4 |
| 090 | front_stamp fp16 rate 0.5 | idle host (load < 5) | 2 | 15, 15 | 297, 315 | 28; 172.2 / 181.9 / 185.8 / 185.8 | 124.0 | 71.1, 71.6 | 24.92 / 25.78 / 25.91 / 25.91 | 3.2, 2.3 |
| 090 | front_stamp fp16 rate 0.5 | loaded host (load >= 5) | 1 | 15 | 316 | 14; 167.3 / 176.8 / 179.9 / 179.9 | 118.0 | 72.3 | 24.4 / 24.77 / 24.86 / 24.86 | 7.0 |
| 090 | front_stamp fp16 rate 1.0 | idle host (load < 5) | 2 | 15, 15 | 309, 301 | 28; 166.8 / 182.9 / 185.7 / 185.7 | 120.0 | 71.8, 71.5 | 25.16 / 25.84 / 28.09 / 28.09 | 2.0, 1.7 |
| 090 | front_stamp fp32 rate 0.5 | idle host (load < 5) | 2 | 15, 15 | 353, 345 | 28; 189.7 / 197.9 / 198.4 / 198.4 | 119.0 | 121.4, 119.4 | 46.81 / 47.88 / 47.88 / 47.88 | 1.7, 2.5 |
| 090 | front_stamp fp32 rate 0.5 | loaded host (load >= 5) | 3 | 15, 15, 15 | 545, 534, 569 | 42; 296.1 / 353.9 / 364.5 / 364.5 | 207.0 | 180.4, 199.8, 209.1 | 49.27 / 53.74 / 57.74 / 57.74 | 17.4, 18.4, 10.9 |
| 090 | front_stamp fp32 rate 1.0 | idle host (load < 5) | 2 | 15, 15 | 350, 353 | 28; 192.1 / 202.9 / 203.9 / 203.9 | 124.0 | 119.8, 120.9 | 45.33 / 47.25 / 47.27 / 47.27 | 2.1, 2.1 |
| 090 | patched node, stock timing (now) fp32 rate 0.5 | idle host (load < 5) | 2 | 15, 15 | 448, 449 | 28; 286.1 / 297.7 / 300.4 / 300.4 | 217.0 | 120.5, 122.3 | 46.92 / 49.49 / 49.61 / 49.61 | 1.6, 2.3 |
| 090 | patched node, stock timing (now) fp32 rate 0.5 | loaded host (load >= 5) | 2 | 15, 15 | 513, 627 | 28; 391.9 / 457.4 / 465.6 / 465.6 | 303.0 | 140.1, 180.3 | 48.67 / 51.12 / 51.41 / 51.41 | 16.8, 16.2 |
| 090 | STOCK prebuilt node (run again) fp32 rate 0.5 | idle host (load < 5) | 2 | 15, 15 | 454, 456 | 28; 288.0 / 303.4 / 304.5 / 304.5 | 220.0 | 121.6, 118.9 | 46.76 / 47.42 / 47.5 / 47.5 | 1.7, 1.9 |

#### 13.5.2 Are the front_stamp repeats bit-identical? Yes

Every pair of repeats of a group, bit equality as the guard defines it (every numeric field of every object equal as a float, published order) and, stronger, the **serialized message blobs** of the rosbag (header, object ids and every field) compared byte for byte by position (`analysis/determinism.md`):

| timing source | engine | rate | pairs | pairs with all frames bit-equal | bit-equal frames | byte-equal serialized messages |
| --- | --- | --- | --- | --- | --- | --- |
| front_stamp | fp16 | 0.5 | 6 | 6 of 6 | 90 of 90 | 90 of 90 |
| front_stamp | fp16 | 1.0 | 2 | 2 of 2 | 30 of 30 | 30 of 30 |
| front_stamp | fp32 | 0.5 | 20 | 20 of 20 | 300 of 300 | 300 of 300 |
| front_stamp | fp32 | 1.0 | 2 | 2 of 2 | 29 of 29 | 29 of 29 |
| PATCHED, now (default) | fp32 | 0.5 | 12 | 0 of 12 | 0 of 180 | 0 of 180 |
| STOCK, run again (now) | fp32 | 0.5 | 2 | 0 of 2 | 0 of 30 | 0 of 30 |

* **All 30 front_stamp pairs are bit-identical**, including pairs whose runs had a host load of 17 and of 2, and the rate-1.0 pairs (14 or 15 outputs each). Replaying the bag at rate 1.0 instead of 0.5 gives the **same bytes** when no set is lost (fp16 on both bags, fp32 on bag 090: 15 of 15 frames bit-equal to the rate-0.5 run of the same engine); when the second set is lost (fp32 on bag 019, 14 outputs) frame 1 differs and the rest follows from the changed history (`cross.md`: 1 of 14 frames bit-equal, recall / precision 0.925 / 0.914).
* With the stock timing none is: 12 pairs of the patched node (`now_fp32_r1` to `r4`, six per bag) and 2 of the stock node run again: **0 of 210 frames bit-equal**. Recall / precision of the patched pairs (greedy rule, 0.5 m): 0.9725 to 0.9994 and 0.9718 to 1.0000; the two back-to-back runs at an idle host (`r4` against `r3`) are almost identical (0.9994 / 1.0000 and 0.9979 / 0.9986; 14 and 10 of 15 frames with the same object count) but not bit-equal:

| bag | pair | bit-equal frames | frames with the same object count | recall / precision | centre error p50 (m) |
| --- | --- | --- | --- | --- | --- |
| 019 | r2 vs r1 | 0 of 15 | 2 of 15 | 0.9805 / 0.9798 | 0.03648 |
| 019 | r3 vs r1 | 0 of 15 | 1 of 15 | 0.9824 / 0.9805 | 0.04006 |
| 019 | r4 vs r1 | 0 of 15 | 1 of 15 | 0.9805 / 0.9792 | 0.04355 |
| 019 | r3 vs r2 | 0 of 15 | 5 of 15 | 0.9889 / 0.9877 | 0.01699 |
| 019 | r4 vs r2 | 0 of 15 | 5 of 15 | 0.9876 / 0.9870 | 0.02129 |
| 019 | r4 vs r3 | 0 of 15 | 14 of 15 | 0.9994 / 1.0000 | 0.00404 |
| 090 | r2 vs r1 | 0 of 15 | 4 of 15 | 0.9725 / 0.9718 | 0.06791 |
| 090 | r3 vs r1 | 0 of 15 | 3 of 15 | 0.9821 / 0.9808 | 0.0486 |
| 090 | r4 vs r1 | 0 of 15 | 4 of 15 | 0.9814 / 0.9807 | 0.04954 |
| 090 | r3 vs r2 | 0 of 15 | 4 of 15 | 0.9821 / 0.9814 | 0.03885 |
| 090 | r4 vs r2 | 0 of 15 | 2 of 15 | 0.9821 / 0.9821 | 0.04109 |
| 090 | r4 vs r3 | 0 of 15 | 10 of 15 | 0.9979 / 0.9986 | 0.00444 |

* **Conclusion** (the question of lane A, INFERENCE from an intervention): changing only the reference time of the TF lookup from `this->now()` to the front camera's stamp turns "no two runs equal" into "all runs byte-equal", at an idle and at a loaded host, at rate 0.5 and 1.0, for both engines. So the stock repeat noise (card rule 0.992 to 0.997, section 7.4) comes from the reference time and not from the engine, not from the inputs, not from the host load as such (it only changes how large the jitter of `now()` is), and not from nondeterministic kernels, on these two bags (15 frames each) with these two engines on this GPU. Which part of the `now()` path is the source (the 100 Hz quantisation of the player's `/clock`, the interpolation of the TF buffer at a time that falls between two samples, the wait for a transform that has not arrived) is not separated: the reference time was still not logged.

#### 13.5.3 Timing: front_stamp against the stock timing, and the engine time

* **front_stamp saves about 100 ms of host time per callback.** Alternating cells at an idle host (`now_fp32_r3`, `fs_fp32_r4`, `now_fp32_r4`, `fs_fp32_r5` per bag, run in this order within 5 minutes; load 1.3 to 2.5): later-frame callback p50 **283 to 286 ms (now) against 186 to 192 ms (front_stamp)**, pre-processing p50 216 to 218 ms against 116 to 122 ms, first callback 445 to 449 ms against 345 to 355 ms; engine time unchanged (44 to 48 ms). The same ratio shows in the loaded cells (bag 019, load 17: 390 ms against 281 to 307 ms; bag 090: 382 to 395 ms against 287 to 303 ms). **The difference follows the timing source, not the time of day or the load** (VERIFIED by the alternation; the stock prebuilt node run again at the same idle host: 284 to 289 ms, pre-processing p50 218 to 220 ms, i.e. the same as the patched node with `now`).
* INFERENCE for the cause: the callback calls `tf_buffer_->canTransform("world", "base_link", ref_time, 0.5 s)` (read in `bevformer_node.cpp`); at `ref_time = now()` the buffer may not hold the transform yet and the call waits for it, at the front stamp (the set is released about one period later) it is there. The wait was not instrumented.
* **Engine time** (`TRT Engine` line, later frames): fp32 44.4 to 50.2 ms p50 per run (idle host 44.4 to 47.5, loaded 46.8 to 50.2), p99 up to 57.7 ms; fp16 24.4 to 27.1 ms p50, p99 up to 37.0 ms; the first call of a run: fp32 119 to 123 ms at an idle host (140 to 217 ms loaded), fp16 71 to 72 ms (91 to 130 ms loaded). The callback is dominated by the host work, as in section 6.
* **The first callback** (the one that decides whether the 500 ms period is met at rate 1.0): fp32 345 to 355 ms (front_stamp, idle host) and 445 to 456 ms (stock timing, idle host); 496 to 621 ms for front_stamp at a loaded host (load 16 to 18). fp16: 297 to 316 ms idle, 457 to 494 ms loaded.

#### 13.5.4 Front_stamp against the stock timing: not the same boxes

The stock-timing and the front_stamp outputs of the same engine differ by almost a whole frame of detections: recall and precision at 0.5 m of `fs_fp32_r1` against any stock-timing run are 0.03 to 0.04 (card rule: 0.0312 to 0.0338 with scores of at least 0.2 on bag 019, 0.0529 on bag 090). The difference is a translation of the whole scene: per frame the shift that moves one list onto the other (mode of the displacements of same-label boxes, 0.25 m cells, refined by the median within 0.5 m; `analysis/cross.md`):

| bag | pair (A moved onto B) | shift per frame (m): min / p50 / p95 / max | median dx / dy (m) | recall / precision after the shift |
| --- | --- | --- | --- | --- |
| 019 | fs r1 against PATCHED now r1 | 5.196 / 5.564 / 5.77 / 5.843 | -0.0 / 5.564 | 0.4225 / 0.4193 |
| 019 | fs r1 against STOCK r1 | 5.193 / 5.579 / 5.745 / 8.755 | 0.006 / 5.514 | 0.4177 / 0.4147 |
| 019 | fs r1 against STOCK r2 | 5.19 / 5.555 / 5.796 / 5.835 | -0.004 / 5.554 | 0.4274 / 0.4257 |
| 019 | (control) PATCHED now r2 against PATCHED now r1 | 0.021 / 0.032 / 0.136 / 0.149 | 0.001 / 0.021 | 0.9805 / 0.9798 |
| 019 | (control) fp16 r1 against fp32 r1, both front_stamp | 0.003 / 0.011 / 0.02 / 0.02 | -0.002 / -0.003 | 0.9851 / 0.9826 |
| 090 | fs r1 against PATCHED now r1 | 7.218 / 8.518 / 8.805 / 8.808 | -0.071 / 8.518 | 0.4474 / 0.4299 |
| 090 | fs r1 against STOCK r1 | 7.173 / 8.461 / 8.706 / 8.712 | -0.069 / 8.461 | 0.451 / 0.4325 |
| 090 | fs r1 against STOCK r2 | 7.173 / 8.461 / 8.636 / 8.692 | -0.073 / 8.461 | 0.4503 / 0.4312 |
| 090 | (control) PATCHED now r2 against PATCHED now r1 | 0.01 / 0.074 / 0.198 / 0.217 | 0.001 / 0.065 | 0.9738 / 0.9732 |
| 090 | (control) fp16 r1 against fp32 r1, both front_stamp | 0.003 / 0.008 / 0.021 / 0.027 | -0.001 / -0.0 | 0.9848 / 0.9809 |

(The 8.755 m maximum of `fs r1 against STOCK r1` is one frame whose vote picked another mode; the other 14 frames lie at 5.19 to 5.84 m.) **Estimator dependence (independent re-derivation, wave 3, 2026-11-23):** the printed digits hold for the estimator described above only. Over nine variants of the cell size (0.25, 0.5, 1.0 m) and the refine radius (0.5, 0.75, 1.0 m) the median dy spans 5.44 to 5.62 m (bag 019) and 8.43 to 8.54 m (bag 090); a smoothed-histogram vote gives 5.48 to 5.56 m and 8.45 to 8.52 m, with 43 to 46 % of the boxes matching after the shift. The 8.75 m maxima disappear with that estimator (INFERENCE: an estimator artifact, not a second ego-motion mode). Quote the headline as **about 5.5 m (bag 019) and about 8.5 m (bag 090)** with this spread. The shift is purely along the y axis of LIDAR_TOP (the direction of travel; dx about 0), median 5.56 m on bag 019 (5.2 to 5.8 m per frame) and 8.46 to 8.52 m on bag 090 (7.2 to 8.8 m per frame, the speed changes within the bag), and it is close to zero between two runs of the same timing (0.03 and 0.07 m median) and between the two engines of the same timing (0.01 m). INFERENCE: the stock node expresses its boxes in the LIDAR_TOP frame at its own `now()` (REPORTED by decision L3: about 0.57 s after the key frame), so the shift is ego speed times that delay (5.56 m would be 9.8 m/s, 8.5 m 14.9 m/s; the ego speed of the bags was not looked up in this task), while the header carries the image stamp. After removing the translation only 42 to 45 % of the boxes match, so it is not a pure shift of the output (INFERENCE: the BEV grid of the network sits 5 to 9 m ahead of where the cameras were, so the network sees the scene on a different grid). **Consequence: gating cells of both backends must use the same `ref_time_source` (decision L3 is necessary, not only convenient); the stock-timing cells are a reported contrast and are not comparable box by box with front_stamp cells.**

#### 13.5.5 fp16 against fp32 under front_stamp (B16 against B32)

Because the repeats are bit-identical, the three repeats of fp16 against the three of fp32 give the **same number**; card rule (`cmpbf_p019`, `cmpbf_p090`, pairs `H1 vs F1`, `H2 vs F2`, `H3 vs F3`), 15 frames paired, no frame only in one run:

| bag | recall / precision, score >= 0.2, 0.5 m | all boxes, 0.5 m | score >= 0.2, BEV IoU >= 0.5 | class agreement | centre error >= 0.2 p50 / p95 / max (m) | score error >= 0.2 p95 / max | format |
| --- | --- | --- | --- | --- | --- | --- |
| 019 | 0.9988 / 0.9977 | 0.9845 / 0.9820 | 0.9756 / 0.9733 | 0.9980 | 0.045 / 0.152 / 0.448 | 0.0319 / 0.4026 | strict-identical |
| 090 | 0.9971 / 0.9915 | 0.9848 / 0.9809 | 1.0000 / 0.9943 | 0.9960 | 0.044 / 0.138 / 0.264 | 0.0195 / 0.4709 | strict-identical |

Section 7.5 had 0.986 / 0.988 and 0.995 / 0.996 (019, `>= 0.2`) and 0.987 / 0.984 and 0.996 / 0.994 (090) for two stock-timing repeats: the spread of those numbers was the `now()` noise; the precision effect alone is what is tabulated here. Agreement of the boxes `>= 0.2`: 0.9988 / 0.9977 and 0.9971 / 0.9915. The fp16 engine publishes 1,552 (019) and 1,518 (090) objects against 1,548 and 1,512 for fp32.

#### 13.5.6 The rate row (real time, rate 1.0, front_stamp)

Output period = time between the receive times of consecutive outputs; criterion L10: p99 <= 1.5 x the nominal input period 500.07 ms = 750.1 ms (strict reading 1.2 x = 600.1 ms; the p99 of 13 or 14 intervals is its maximum). One attempt per cell.

| bag | cell | outputs | first callback (ms) | later callbacks p50 / p95 / p99 / max | callbacks over 500 ms | output period n | p50 / p95 / p99 / max (ms) | p99 against 750.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | fs_fp16_rt1 | 15 | 494 | 273.4 / 321.9 / 329.5 / 329.5 | 0 | 14 | 496.25 / 531.37 / 596.1 / 596.1 | within (596.1) |
| 019 | fs_fp16_rt2 | 15 | 493 | 273.4 / 291.1 / 300.4 / 300.4 | 0 | 14 | 505.82 / 519.61 / 558.17 / 558.17 | within (558.17) |
| 019 | fs_fp32_rt1 | 14 | 561 | 295.9 / 321.0 / 326.1 / 326.1 | 1 | 13 | 502.22 / 557.1 / 770.16 / 770.16 | OVER (770.16) |
| 019 | fs_fp32_rt2 | 14 | 602 | 283.9 / 319.5 / 325.9 / 325.9 | 1 | 13 | 506.33 / 599.57 / 719.36 / 719.36 | within (719.36) |
| 090 | fs_fp16_rt1 | 15 | 309 | 165.4 / 174.4 / 185.7 / 185.7 | 0 | 14 | 500.59 / 503.45 / 510.13 / 510.13 | within (510.13) |
| 090 | fs_fp16_rt2 | 15 | 301 | 168.1 / 170.7 / 182.9 / 182.9 | 0 | 14 | 497.92 / 509.92 / 515.42 / 515.42 | within (515.42) |
| 090 | fs_fp32_rt1 | 15 | 350 | 189.3 / 193.5 / 202.7 / 202.7 | 0 | 14 | 499.15 / 504.44 / 517.48 / 517.48 | within (517.48) |
| 090 | fs_fp32_rt2 | 15 | 353 | 195.0 / 202.9 / 203.9 / 203.9 | 0 | 14 | 497.76 / 509.79 / 516.28 / 516.28 | within (516.28) |

* 6 of 8 cells gave 15 outputs, the 2 fp32 cells of bag 019 gave 14 (second key frame lost, first callback 561 and 602 ms at a host load of 17). Whether the real-time rate loses a set depends on the host: the first callback of fp32 is 350 ms at an idle host and 561 to 602 ms at a loaded one (the stock node at an idle host: 452 to 456 ms), against a 500 ms period.
* p99 within 750.1 ms in 7 of 8 cells (all of bag 090: 510 to 517 ms; fp16 of bag 019: 558 and 596 ms; fp32 of bag 019: 719 ms and **770 ms, over**), within the strict 600.1 ms in 6 of 8 (the 719 ms and 770 ms cells are the two with a lost set; the fp16 596 ms is inside). The later callbacks (p99 at most 330 ms at a loaded host, 204 ms at an idle one) are well inside the period: only the first callback is the problem (section 7.3).
* For the TT comparison: the TensorRT real-time row at an idle host is output period p50 about 500 ms, p99 about 510 to 520 ms, 15 outputs; it is not a property of the engine but of the host work (INFERENCE: the 100 ms of `canTransform` waiting, 13.5.3, is gone under front_stamp).

### 13.6 Final safety check after all replays (VERIFIED)

`replay_bevformer_front.sh install-hash` after the last replay (`safety/after_matrix_install.*`): 2,717 files, 1 link, 1,259 directories. Against the listing before the build: **0 of the 2,652 before lines missing or changed**; against the listing after the build: **0 differences**; the 65 new files are all below `install/autoware_tensorrt_bevformer`; links identical; no directory added outside that package, none missing. Tree hashes (sha256 of the sorted per-file listing of the package, first 16 hex digits) before and after: `autoware_diffusion_planner` (65 files) `b73e5a220c92a278` = `b73e5a220c92a278`; `autoware_tt_client` (43) `9e7aebad79c856de`; `autoware_lidar_centerpoint` (56) `941afc8db83f8aa3`; `autoware_tensorrt_yolox` (56) `62f641d06f72b570`; `autoware_tensorrt_bevdet` (41) `fae31c8ea7e2ac99`, **all five identical**. All patched replays bound `install/` read-only; the stock control cells use an empty private workspace and mount nothing of `aw_ws_tt`. Five files of `aw_ws_tt/ros_log` are newer than the start of the task: they belong to the owner's running simulator (`component_container_mt`, the diffusion planner node, the trajectory modifier, a `python3` node and a `launch.log`, written 20:58 to 21:05 KST; INFERENCE from names and times: no container of this task writes there, the replays set `ROS_LOG_DIR` to their own output). `aw_ws`: no file newer than the start of the task.

### 13.7 Open items, limits, what was not done

* **Bit identity is shown for two bags of 15 frames, two engine files, one GPU and driver** (RTX 5090, 580.126.18, TensorRT 10.8.0.43). It is not shown for other inputs, an engine rebuilt from the ONNX (the engine files are not bit-reproducible, section 4), another GPU or driver. The repeats of the engines themselves with fixed inputs were bit-identical in wave 1 (section 4) and now with the real bags.
* The `now()` jitter is shown to be the source by intervention; the reference time of a callback was **still not logged**, so the sub-cause (clock quantisation, TF interpolation, `canTransform` wait) is not separated, and the 100 ms saving is attributed to the wait by INFERENCE only.
* The stock-timing contrast cells are fp32 only (the task asked for fp32): there are no `now` cells for the fp16 engine. The stock `now` cells of bag 090 at the loaded host are 4 runs (2 patched, and the two `trt_prep` cells); the regression comparison has 8 cross pairs per bag (13.4).
* The timing numbers depend on the shared host: the loaded cells (load 16 to 18, the lead's other jobs) and the idle cells differ by about 100 ms of callback time. Use the idle-host rows for engine and callback time, the loaded rows only as a record. The rate-1.0 cells were measured once each; the lost second key frame of fp32 on bag 019 is a statement about that host load.
* The B16 against B32 numbers of 13.5.5 replace the stock-timing ones of section 7.5 for gating purposes (those carry the `now()` noise); they are a single deterministic number per bag, not a distribution, so a floor "from repeats" is zero for the TensorRT side. The pre-registration must say whether it keeps the wave-1 floors (stock timing) or these.
* Not done: a test run in `aw_ws_tt` (see 13.2), a refresh of `overlay_plan.json` / `overlay_fingerprint.txt` (not needed: the package is outside the plan like BEVDet and YOLOX), a look into the owner's running containers, the TT side (no server, no chip, no TT cell).
* Commit hints for the lead: `scripts/autoware/replay_bevformer.sh`, `replay_bevformer_inside.sh` (also holds the wave-2 review fix W3), `replay_bevformer_front.sh`, `replay_bevformer_front_analysis.py`, `replay_bevformer_test.sh` and this page. The patch `0005` was not modified by this task (sha256 `c99d58db...`).

### 13.8 Commands

```
source scripts/env.sh
scripts/autoware/overlay_sync.sh apply                                           # applies 0005 (0001-0004 already applied), rewrites overlay_patch.sha256
nice -n 10 scripts/autoware/build_bevformer_node.sh --ws $TTAW_HOME/aw_ws_tt --jobs 8 --name ttaw-p3d-trtfront-build   # ONLY this package
scripts/autoware/replay_bevformer_front.sh install-hash PREFIX                   # sha256 listing of aw_ws_tt/install (before / after)
scripts/autoware/replay_bevformer_front.sh run [--only CELLS]                    # the 36 cells; matrix_run1 = the first 24, run2 = --only now_fp32_r3,fs_fp32_r4,now_fp32_r4,fs_fp32_r5, run3 = --only stock_fp32_r1,stock_fp32_r2
scripts/autoware/replay_bevformer_front.sh analyze                               # analysis/*.md, analysis.json
scripts/autoware/replay_bevformer_front.sh cardrule                              # analysis/cmpbf_p019, cmpbf_p090 (bevformer_compare.sh)
scripts/autoware/replay_bevformer_front.sh linkcheck                             # linkcheck.txt
scripts/autoware/bevformer_abi_check.sh --ws $TTAW_HOME/aw_ws_tt                 # ABI
scripts/autoware/replay_bevformer_test.sh                                        # 40 offline checks of the harness options
scripts/autoware/replay_bevformer.sh BAG --backend tensorrt --stack patched --ws-install-ro --ref-time-source front_stamp --node-param backend=tensorrt --precision fp32 --score-threshold 0.1 --rate 0.5 --out DIR
```
