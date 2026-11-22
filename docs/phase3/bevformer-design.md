# Phase 3d: BEVFormer (camera 3D detection) on Tenstorrent - design of the `tt` backend of `autoware_tensorrt_bevformer`

## Status block, 2026-11-22 (update, wave 3): read this first

**This page is the design as it stood before the build lanes. The decisions L1 to L12 of `bevformer-decisions.md` and the build and measurement pages listed below win where they disagree with it.** The old text and every old measurement are kept. A sentence that is superseded stays in place and carries an "[update (wave 3): ...]" marker; the marked places are sections 0 (items 1 and 4), 1 (D10), 1.2 (item 2), 2 (two bullets), 4.3, 6.2, 7, 8.1, 8.3, 9.1, 9.4, 10.1 to 10.5, 11, 12, 13.1, 13.2 and 14. Tags in this block: **VERIFIED** = seen in command output in the wave-3 documentation task (`sha256sum`, `wc -l`, `ls`, `git tag -l`); **REPORTED** = read in the page named, not re-run in this task.

1. **A TensorRT baseline exists, as a reconstruction (decisions L1, L2).** Autoware's `bevformer_small.onnx` is still unobtainable (dead link, upstream issue #13038). `scripts/autoware/bevformer_export_onnx.sh` rebuilds an ONNX from the official checkpoint (DerryHub/BEVFormer_tensorrt `303d314`, CPU export, four no-op nodes replaced by `Identity`, sha256 `91e36a98...b2dc`), and the stock node builds engines from it on the RTX 5090 (sm_120): **B32** = fp32 engine (md5 `67575824...`, the gating baseline), **B16** = fp16 engine (md5 `4d1e6a60...`, reported), **R** = the TT package's own fp32 CPU reference (PyTorch, labelled "not TensorRT", reported and the sanity row). The file is NOT proven to be Autoware's: every table that uses it says "reconstructed ONNX". REPORTED: `bevformer-baseline.md` sections 1 and 2, `bevformer-baseline-recon.md`.
2. **`ref_time_source: front_stamp` (decision L3, answers Q9).** Patch 0005 declares `ref_time_source` for both backends: `now` (the stock behaviour, the default) or `front_stamp` (opt-in). The gated cells run both backends with `front_stamp`. Under it the TensorRT baseline is bit-deterministic (30 of 30 pairs of repeats equal in every field; with the stock `now` none are), so the repeat noise floor of the baseline is exactly zero and no acceptance margin can be based on it. REPORTED: `bevformer-floors.md` section 1, `bevformer-baseline.md` section 13.1.
3. **The node's real first callback and the rate-0.5 baseline (decision L9).** Measured with an engine (section 2 of this page said the node's own inference time was not known, and section 8.1 estimated the callback): at the stock timing the first callback takes 390 to 660 ms, longer than the 500 ms input period, so at the real-time rate 1.0 the stock node loses key frame 2 (14 outputs instead of 15 in 12 of 12 fp32 runs) and the gating TensorRT cells are played at rate 0.5 (all 15 sets). Under `front_stamp` the first callback is 345 to 355 ms at an idle host and 496 to 621 ms at a loaded one, later callbacks have a median of 189 ms (idle) and 295 ms (loaded), the engine alone takes 46 to 49 ms (fp32) and 25 to 27 ms (fp16). REPORTED: `bevformer-baseline.md` sections 1 and 7.3, `bevformer-floors.md` section 5.
4. **PandaSet 090 is refused by the TT server at the stock timing (decision L3).** With the node's own `now()` the busiest camera of bag 090 sees 6,133 to 6,261 BEV cells against the server's static capacity of 6,144: the real capacity code refuses 14 of 15 sets (HTTP 400, no output for them); bag 019 passes with a 2.3 % margin. With `front_stamp` both bags have 5,679 to 5,686 cells (7.5 % margin). The stock-timing cells are measured and reported, the refusal is a finding about the TT server. The capacity table of section 4.3 of this page was computed for a reference time at the key frame's own stamp, which is the `front_stamp` case. REPORTED: `bevformer-backend.md` section 5.4, `bevformer-reference.md` section 3.
5. **Patch 0005 exists.** `overlay/patches/0005-bevformer-tt-backend.patch`, revision 2: 6,018 lines, sha256 `c99d58db...bd1df88` (VERIFIED here); 59 gtests, built and installed into `aw_ws_tt` (REPORTED). Where it differs from sections 9.1 and 9.4: `tt.request_timeout_ms` has no default (a required parameter) and the serve containers are named `tt-model-bevformer-p150-accurate` and `-fast`, not `-default` (`bevformer-backend.md` sections 1.2 and 3, `bevformer-matrix.md` section 1).
6. **The bag, and the 0.57 s figure.** The new bags `pandaset_019_bevformer` and `pandaset_090_bevformer` (`pandaset_to_bag.py --track bevformer`: 1600x900, K x 5/6, camera_info lead-in, key frames from converter frame 2, no `/clock` in the bag) gate (decision L5). On them `ref_time` is **0.495 to 0.525 s after the front camera stamp** (0.445 to 0.475 s after the lidar stamp), not the 0.57 s of sections 1.2 and 6.2, which belongs to the old `camera` bag. REPORTED: `bevformer-bag.md` sections 2.2 and 2.4.
7. **Noise floors measured without any TT output** (R against B32, B16 against B32, R on JPEG q95 and q90, real-time against rate-0.5 cells, stock timing against `front_stamp`) are in `bevformer-floors.md`. The margins of the acceptance criteria are chosen in the pre-registration (decision L11), not on that page.
8. **The measurement-session harness exists** (`scripts/autoware/phase3d_matrix.sh`, `phase3d_pins.sh`, `test_phase3d_matrix.sh`), tested against a fake `ttserve.sh` and rehearsed against the real server application with a stand-in model; it has not run on the chip. REPORTED: `bevformer-matrix.md`.
9. **State.** Build waves 1 and 2 are done and reviewed once (commits `0c639a1`, `7dac0cb`, `12ca079`); nothing is frozen. The pre-registration is in progress: `docs/phase3/bevformer-criteria.md` and `scripts/autoware/phase3d_report.py` do not exist yet and there is no `p3d-freeze` tag (VERIFIED by `ls` and `git tag -l`). **The measurement session (exclusive chip use) is pending: no BEVFormer server has been started, no TT output exists, and neither this page nor its update contains a TT result.**

Pages that carry the current state: `bevformer-decisions.md` (L1 to L12), `bevformer-baseline.md` and `bevformer-baseline-recon.md` (the TensorRT baseline), `bevformer-bag.md` (the bags), `bevformer-reference.md` (the CPU reference, the comparison tool, the contract check), `bevformer-floors.md` (the noise floors), `bevformer-matrix.md` (the measurement session), `bevformer-backend.md` and `bevformer-backend-diff.md` (the patch). The summary for the whole phase is section 20 of `docs/phase3/README.md`.

Written 2026-11-22 on Machine 1 as TASK B3 of the Phase 3d workflow. **Status: design plus chip-free measurements. No patch, no gtest, no repo tool was written. Nothing was built into `aw_ws` or `aw_ws_tt`. No TT server was started; `tt-smi`, `/dev/tenstorrent`, port 20000 and the owner's containers were not touched; the GPU was not used (every container ran with `--no-gpu`, or as a plain `python3` entry point of the TT image without `--device`).** Scratch files (scripts, dumps, logs) are in `$TTAW_HOME/tmp/p3d/b3` (outside git; list in section 14). **[update (wave 3): the status sentence at the start of this paragraph ("no patch, no gtest, no repo tool", "nothing was built into `aw_ws_tt`") is the state when the page was written; the patch, the tests and the tools exist now, see the status block above.]**

Decision of the owner that this page follows: the camera 3D module of Phase 3 is **BEVFormer itself** (the model the PLAN names), not a substitute. BEVDet (`bevdet-design.md`) stays as the parallel effort.

Tags: **VERIFIED** = seen in command output or source during this task. **REPORTED** = read in a document (TT card, `SERVING.md`, earlier phase docs), not re-checked. **INFERENCE** = derived, not measured. Where this page corrects an earlier document it says so (section 1.2). Words used on purpose: "run on the chip" = a run that needs exclusive use of the Tenstorrent card (the Diffusion Planner server holds it today); "chip-free" = needs neither the card nor the GPU.

## 0. Summary for the owner

1. **[Superseded by wave 3, see the marker at the end of this item.] Nothing in the TensorRT path of this node can be run today, because the ONNX file is gone.** Autoware's `bevformer_small.onnx` link is dead (section 10.1: HTTP 302, then an error page). The weights mirror's own card says the file "is no longer downloadable". The TT package is a re-implementation of the TensorRT export graph on the official checkpoint; it was compared with its own fp32 CPU run, never with Autoware's engine. So a "TT versus TensorRT" table for BEVFormer is **not possible as things stand**. Section 10 says what can be claimed instead and what cannot. **[update (wave 3): superseded. An ONNX was rebuilt from the official checkpoint (`bevformer_export_onnx.sh`), the stock node builds and runs TensorRT engines from it on the RTX 5090, and a TT-versus-TensorRT table is possible, with every row labelled "reconstructed ONNX" (decisions L1 and L2 of `bevformer-decisions.md`; `bevformer-baseline.md`). What stays true: Autoware's own `bevformer_small.onnx` is still unobtainable and the reconstruction is not proven to be that file.]**
2. **The part that does not depend on TensorRT is checked, and it holds.** I ran the real, unmodified Autoware node (prebuilt in the image) in a container without a GPU: it executes its whole host path (camera_info, TF, can_bus, per-camera calibration, resize, normalisation) and stops at "engine not initialised". With a copy of the node that only adds a dump, I took the numbers it would hand to TensorRT and compared them with what the TT package computes from the same node-side numbers: the 6 projection matrices agree to 1.2e-7 relative, the 18-slot can_bus vector to 2.6e-5 (float rounding), and the image tensor is **identical element for element** after the bf16 cast that the chip does anyway (16,957,440 of 16,957,440 values, two frames). So *what the chip sees as input equals what TensorRT would see*; that part of a comparison is not in doubt (section 4.6).
3. **What changed compared with BEVDet** (details in the sections named): the node needs sim time and a clock, otherwise it publishes nothing (section 6); its output uses a different convention (frame `LIDAR_TOP`, score in `classification.probability`, bus/trailer/construction vehicle all published as TRUCK, section 3); the calibration is recomputed for every frame from TF, so the TT request carries new matrices each frame (section 4.3); the temporal history is one previous BEV that the TT server keeps on the device (section 5); the host work of the stock node alone is about 200 ms per frame (section 2), and the TT server does about 110 ms of host work (image decode 55, pre-processing 11, projection tables 43) before the chip starts (section 8).
4. **Effort**: about 12 working days of chip-free work before the first run on the chip, 15 to 18 days to a table (section 11, mostly inference from the BEVDet lanes). The chip itself is needed for roughly one run of 60 to 90 minutes (section 12). **[update (wave 3): `phase3d_matrix.sh --dry-run all` estimates the chip hold at 41 to 77 minutes, 47 to 91 minutes with longer cold boots (`bevformer-matrix.md` section 10); INFERENCE, no BEVFormer server has been booted on this host.]**

---

## 1. Decisions at a glance, and corrections

"(ours)" = decided by this design, not given by the PLAN or the owner. Open choices are in section 13.

| # | Decision | Section |
| --- | --- | --- |
| D1 | The seam is inside `TRTBEVFormerNode::callback()`: everything up to and including the node's own `processCanBus()` stays (TF at `now()`, per-camera `sensor2lidar`, `cloneAndResize`, can_bus). The TT call replaces `preprocessImages`, the temporal bookkeeping (`getUsePrevBev` ... `updatePrevFrameInfo`), `runInference` and the `PostProcessor`. `box3DToDetectedObjects` stays and builds the message (ours) | 3 |
| D2 | The request carries the node's own numbers: images as the node resized them (1600x900), `calibration.frame_id = "LIDAR_TOP"` with the node's `sensor2lidar` of that frame as `T_ref_from_camera`, K = the node's raw `CameraInfo.k`, `scale_intrinsics: false`; `stream.T_world_from_ego` = the node's `ego2global` at its `ref_time`; `ego` = the node's can_bus slots `[7:16]` under swapped field names (ours) | 4 |
| D3 | The box angle is taken from the reply's `meta.rot` (the raw network angle) and put into the vendor-style `Box3D.r`, so the node's own `box3DToDetectedObjects` applies `-r + pi` (ours) | 3.3 |
| D4 | Stream mode = the node's: no `timestamp_s`, `reset` never, one stream id per node process, unique per start (ours) | 5 |
| D5 | Wire format: JPEG q95 at 1600x900 for the rate pass; a lossless format for the accuracy pass. There is no "unread rows" trick (BEVFormer reads every pixel). JPEG costs recall and precision of about 0.95 on its own (section 4.1) (ours) | 4.1 |
| D6 | Bag: a new `--track bevformer` (1600x900 images, K scaled, dynamic and static TF, can_bus, camera_info lead-in, 2 Hz, `/clock`), not a change of the existing `camera` track (ours) | 7 |
| D7 | Replay on **sim time**: node with `use_sim_time:=true`, `ros2 bag play --clock 100` (ours, forced by a measurement) | 6 |
| D8 | Failure policy, Down gate, drain guard and `FailureLogGate` as in the other `tt` backends; no TensorRT fallback (ours, inherited) | 8.3 |
| D9 | Patch `overlay/patches/0005-bevformer-tt-backend.patch` limited to `perception/autoware_tensorrt_bevformer`; `autoware_tt_client` unchanged (ours) | 9 |
| D10 | Comparison: because no TensorRT baseline exists, the gated comparison is **TT against the package's fp32 CPU reference on identical inputs**, plus a new **input-parity check** against the stock node's own host path; a TensorRT row is added only if an ONNX is obtained (ours, DRAFT) **[update (wave 3): superseded by decisions L1 and L2: a TensorRT baseline exists (a reconstruction), B32 is the gating baseline and the fp32 CPU reference R is a reported sanity row; the input-parity check stays]** | 10 |

### 1.2 Corrections and additions to earlier documents (all VERIFIED here)

1. `docs/phase3/README.md` 14.2 item 4 says the immediate `world -> base_link` lookup at the image stamp failed on the first key frame in 4 of 4 runs, cause not established. **With the real node and the real bag the per-camera lookups at the image stamps never failed** (0 of 14 and 0 of 15 callbacks, debug log, section 6). What goes wrong is different and larger: under wall-clock time the lookup at `this->now()` fails for **every** frame because the bag carries 2019 stamps (section 6.1).
2. The same item says a lookup at `now()` "succeeds after the TF catches up". True under sim time. The extra finding: `now()` is **0.57 to 0.58 s after the key frame's stamp**, because the 7-input `ApproximateTime` synchroniser only releases a set when the next one arrives (section 6.2). **[update (wave 3): the 0.57 to 0.58 s belongs to the old `camera` bag, where all six images of the next set are stored at one instant; on the new `bevformer` bags `ref_time` is 0.495 to 0.525 s after the FRONT camera stamp (0.445 to 0.475 s after the lidar stamp; 0.4998 to 0.5041 s at 0.2x replay), `bevformer-bag.md` section 2.4. The "true under sim time" and "never failed" statements of items 1 and 2 stand.]**
3. `docs/phase3/README.md` 14.3 item 4 estimated "5 to 7 days" and said `compare_detections.py` is reusable "if it accepts frame LIDAR_TOP (unchecked)". Checked now: the matching does not use the frame, but the tool reads the score from `existence_probability`, which this node never sets (always 0), and ignores velocities when `has_twist` is false, which this node never sets either. A profile is needed (section 10.4).
4. `docs/phase3/README.md` 14.2 item 3 and `docs/phase0/data.md` 6.4 say the node's can_bus order differs from the training layout and that the TT client must map it; I measured how much it matters: sending the natural names (`accel` <- acceleration, `velocity` <- twist) differs from what the node feeds by up to 11.6 (bag 019) and 17.4 (bag 090) in the vector, the swapped names by 1.6e-5 and 2.4e-5 (section 4.5).
5. `PLAN.md` line 220 says BEVFormer needs "a converter that maps PandaSet to the BEVFormer input contract". The existing `camera` track is **not** enough: it gives 1920x1080 images with a K that the node does not rescale (geometry wrong by 20 %), no lead-in for `camera_info`, no `/clock`, no LIDAR_TOP height decision (section 7).
6. The package `autoware_tensorrt_bevformer` is not like `autoware_tensorrt_bevdet`: it contains its own TensorRT/CUDA code (the engine wrapper in `src/`, 840 + 163 lines, and the plugin library in `TensorRT/`, 6,565 lines of C++/CUDA; `wc -l`), so the "lines of TensorRT code replaced" number for a booth sentence is real for this module (section 9.3).

---

## 2. What the node does, end to end (VERIFIED from source, and by running the real node)

Pin: `autoware_universe` `9ceaccf026c3`, `$TTAW_HOME/aw_ws/src/universe/autoware_universe/perception/autoware_tensorrt_bevformer` (clean worktree). Prebuilt in the image at `/opt/autoware/autoware_tensorrt_bevformer`. The package is not built in `aw_ws` or `aw_ws_tt`.

```
startup
  ctor: declare params (data_params.*, model_params.*, post_process_params.*), TF buffer + listener, publisher ~/output_boxes (QoS 1),
        markers only in debug_mode; initModel(): BEVFormerDataManager, BEVFormerInferenceEngine (creates the TensorRT runtime), BEVFormerPreprocessor,
        engine build/load (buildEngineFromOnnx or initialize), prev_bev = 22,500 x 256 random-normal floats on the HOST; 6 CameraInfo subscriptions (QoS 1); 100 ms timer
  cameraInfoCallback(i), FIRST message per camera only: K = (k[0], k[2], k[4], k[5]) raw; lookupTransform("base_link", frame_id, Time(0)) WITHOUT try/catch (lines 346-348:
        a missing static TF throws out of the callback); when the 6th camera is in: calculateStaticLidar2EgoTransform() ONCE (canTransform base_link <- LIDAR_TOP at now(), 1 s wait)
  checkInitialization (timer): all six + static lidar2ego -> startImageSubscription()
        6 images + the can_bus topic, all QoS{1} (reliable), ApproximateTime(queue 10, no max interval), 7 inputs
every synchronised set  callback():
  1. extractCanBusFromKinematicState(msg)  -> 18 floats: pose [0:7], twist.linear [7:10], twist.angular [10:13], accel.linear [13:16], 0, 0
  2. ref_time = this->now()   (!)  canTransform(world, base_link, ref_time, 0.5 s) else WARN and return (nothing published);  ego2global = lookup at ref_time
  3. calculateSensor2LidarTransformsFromTF(): per camera, ego2global at the CAMERA stamp (0.1 s wait, on failure a SILENT identity pose),
        sensor2lidar = nuScenes-converter formula from (cam2ego, lidar2ego static, ego2global(cam stamp), ego2global(ref_time))
  4. cloneAndResize x6: cv_bridge toCvShare(bgr8) + clone, cv::resize to 1600x900 INTER_LINEAR only if the size differs
  5. processCanBus(ego2global translation, rotation, can_bus): [0:3] = ego2global translation at ref_time, [3:7] = its quaternion (w,x,y,z), [16] = patch angle rad, [17] = degrees
  --- SEAM ---
  6. preprocessImages (HOST, OpenCV): float conversion, mean subtract (BGR 103.53/116.28/123.675, std 1), resize x0.8 (1280x720), pad to 1280x736, CHW, lidar2img = diag(.8,.8,1,1) * viewpad(K) * [R|t]
  7. getUsePrevBev (0 on the first frame, then 1); processCanbusWithTemporal: [0:3] and [17] minus the previous frame's (first frame: 0); the yaw difference is not wrapped
  8. runInference (TensorRT: inputs image, prev_bev, use_prev_bev, can_bus, lidar2img; outputs bev_embed, outputs_classes, outputs_coords);
     updatePrevBev(bev_embed) (D2H copy of 23 MB, kept on the host); updatePrevFrameInfo()
  9. PostProcessor (HOST, float64): last decoder layer, sigmoid, top-300 of 900 x 10 scores, threshold score > 0.2 and centre inside post_center_range, no NMS
 10. header: frame_id "LIDAR_TOP" (hard-coded), stamp = FRONT camera image stamp; box3DToDetectedObjects; publish; markers in debug_mode
```

Facts that shape the design:

* **The host path is heavy and is not on the GPU.** Steps 1 to 7 and 9 run on the CPU (the log timer covers 1 to 6). With the real node on this host (no GPU, engine missing; the log line `Pre-processing : N ms` covers steps 1 to 6): **median 200 ms** (run `d_sim_primed`: 190 to 266 ms, first frame 266; `c_sim_dbg`: 194 to 267; `e_dump`: 181 to 253; 14 or 15 frames each, other jobs running on the host at the same time). Of that, the TF stage (`Ref time Initialized` to `Transform functions done`) is 20 ms median (20 to 30 ms), and the rest (sensor2lidar, 1080p-to-900p resize, preprocessing) about 180 ms. The TensorRT node therefore spends most of a 500 ms period before TensorRT starts; its own inference time is not known here (no engine). **[update (wave 3): with an engine the numbers are measured. `front_stamp` fp32, later callbacks pooled over both bags and both rates: median 189.3 ms and p99 202.9 ms at an idle host (load < 5), median 295.4 ms and p99 356.5 ms at a loaded host; first callback 345 to 355 ms idle and 496 to 621 ms loaded; engine alone (`TRT Engine` line) 46 to 49 ms (fp32) and 25 to 27 ms (fp16). At the stock timing the callback is about 100 ms longer. REPORTED: `bevformer-floors.md` section 5, `bevformer-baseline.md` section 13.5.3.]**
* **The camera slot order in the node is not the config's.** `data_params.cams` is declared but not used. The code uses the hard-coded order F, FR, FL, B, BL, BR (`camera_names` at line 398, `image_msgs` at 526, `cameraInfoCallback` indices 0..5). This equals the TT server's `CAMERA_ORDER` (`reference/config.py`). A camera is assigned to its slot by **topic** (`~/input/topic_img_f` etc.), not by `frame_id` or position.
* **Calibration is per frame.** Steps 2 and 3 use ego motion: the ego pose at each camera's own stamp and at `ref_time`. So `lidar2img` changes every frame (by up to 81 ms of motion across the six cameras, plus the `ref_time` offset of section 6.2).
* **No time handling in the temporal part.** `grep stamp|scene|gap|reset` over the node: the only uses of a stamp are the per-camera TF lookups and the output header. A gap, a looped bag or a backwards stamp changes `can_bus[0:3]` by an unbounded amount and `can_bus[17]` by an unwrapped angle; the node does not reset.
* **The first frame:** `prev_bev` is random normal and `use_prev_bev` = 0 (the graph is built to ignore it; REPORTED by the package, not checkable here).
* **Stock shutdown**: the node process ended with exit code -11 on SIGINT in 5 of 5 runs of this task (also in the unmodified image build). Do not read its exit code as a TT result. **[update (wave 3): the exit code -11 came from the runs without a GPU (no engine); with a working engine the stock node ended cleanly in 121 of 121 stops by SIGINT (`bevformer-baseline.md` section 1 item 3, REPORTED). Do not read the exit code of a TT replay as a result anyway.]**

---

## 3. The seam, the outputs, and the field mapping

### 3.1 Where TensorRT is replaced

Between step 5 and step 6 above (`bevformer_node.cpp`, after `processCanBus`, before `preprocessImages`, lines 581 to 590). Not run under `backend: tt`: `preprocessImages`, `data_manager_` temporal calls, `inference_engine_`, `PostProcessor`. Under `tt`, `initModel()` must **not** construct `BEVFormerInferenceEngine`: in a container without a GPU the constructor prints `[TensorRT] createInferRuntime: Error Code 6 ... CUDA initialization failure with error: 35` (VERIFIED in all five runs; the node survives), and these lines would break the "GPU hidden, no CUDA error line" criterion. The node's parameters `data_params.*` and `model_params.*` stay declared (the TT adapter reads `post_process_params.*`).

The class `TRTBEVFormerNode` is used by no other package (INFERENCE: not grepped across the whole workspace; the package has no installed headers: `install(DIRECTORY src ...)` ships sources only), so members may be added.

### 3.2 What the node publishes (VERIFIED, `src/ros_utils.cpp` 56-123 and `bevformer_node.cpp` 675-681)

`autoware_perception_msgs/DetectedObjects`; topic `~/output_boxes` (launch default, i.e. `/tensorrt_bevformer/output_boxes`; INFERENCE from the launch file, not listed with `ros2 topic list`); QoS depth 1.

| Field | Value in the TensorRT node |
| --- | --- |
| `header.frame_id` | **`LIDAR_TOP`** (hard-coded), not `base_link` |
| `header.stamp` | the FRONT camera image stamp of the set |
| `existence_probability` | **never set: 0** |
| `classification` | one entry; **`probability = box.score`** (this is where the score is); `label`: car CAR, truck TRUCK, **construction_vehicle TRUCK, bus TRUCK, trailer TRUCK**, bicycle BICYCLE, motorcycle MOTORCYCLE, pedestrian PEDESTRIAN, **barrier and traffic_cone UNKNOWN** (so four network classes share TRUCK and two share UNKNOWN) |
| `position` | `(x, y, z + h/2)` in LIDAR_TOP; the box `z` of `Box3D` is the bottom, so the value is the network's centre `cz` |
| `orientation` | `setRPY(0, 0, -r + pi)`, normalised, `r = atan2(sin, cos)` of the head (the TT package: "the true heading minus 90 degrees") |
| `shape` | `BOUNDING_BOX`, `dimensions = (x: w, y: l, z: h)` (width first) |
| `twist` | `linear.x = vx`, `linear.y = vy` (raw network velocity in LIDAR_TOP axes); `has_twist` is **not set** (false) although `has_twist` the parameter is true |
| everything else | defaults: covariances 0, `orientation_availability` 0, footprint empty |

### 3.3 What the TT JSON provides, field by field (VERIFIED from `SERVING.md`, `ttaw/outputs.py`, `host/postprocess.py`)

Reply of `POST /predict`: `model`, `frame_id` (`LIDAR_TOP`), `num_detections`, `detections[]` (`label` = the Autoware label as the node publishes it, `label_id` = network class, `score` 4 decimals, `center` 3 decimals = gravity centre, `size` = `[w, l, h]` 3 decimals, `yaw` 4 decimals = `-rot + pi` wrapped, `velocity` `[vx, vy]` 3 decimals), `meta` (`class_names`, `box_convention`, **`rot`** = the raw network angle per box to 5 decimals, `query` per box, `stream {id, fresh, use_prev_bev}`), `timing_ms` (`decode`, `preprocess`, `device`, `postprocess`, `model_call`, `total`).

| Node field | TT field | Mapping |
| --- | --- | --- |
| `classification[0].probability` | `score` | exact within 5e-5 |
| `classification[0].label` | `label_id` | the node maps `class_names_[label_id]` with its own code (same result as the reply's `label`); `post_process_params.class_names` must equal `meta.class_names` (10 names, same order): checked at the first reply |
| `position.x, .y` | `center[0], center[1]` | 0.5 mm |
| `position.z` | `center[2]` | adapter sets `Box3D.z = center[2] - h/2` so that the node's `z + h*0.5f` returns it (1 float ulp) |
| `orientation` | `meta.rot[i]` | adapter sets `Box3D.r = meta.rot[i]`; the node computes `-r + pi` itself (D3). Using the reply's `yaw` instead would also work (wrapped version of the same angle) but would duplicate the formula |
| `shape.dimensions` | `size = [w, l, h]` | `Box3D.w, l, h`, 1 mm |
| `twist.linear.x, .y` | `velocity` | 1 mm/s |
| header | not in the reply | node code: `LIDAR_TOP`, front stamp; the reply's `frame_id` must equal `LIDAR_TOP` (contract check) |

Nothing that the stock node publishes is missing from the TT reply. What the reply cannot give: boxes below the node's threshold (use `score_thre` 0.1 in both runs for the comparison, section 10.4); the order of equal scores; precision beyond the rounding.

---

## 4. The request

### 4.1 Six images: encoding, bytes, time (MEASURED here)

Setup: PandaSet 019 frame 7, six 1920x1080 frames (from `$TTAW_HOME/tmp/p3c/frames`, extracted by the BEVDet lane), resized to 1600x900 by `cv::resize` INTER_LINEAR; node-side encode with the Autoware image's OpenCV 4.5.4, one thread, median of 3 to 5; server-side with the package's own `ttaw.io.b64decode` and `decode_image` in the **TT BEVFormer image** (PIL 13.0.0, numpy 1.26.4, Python 3.12), one thread, median of 7. This host: 32 cores, load 3 to 12 (other jobs). The card's host has 8 vCPUs and is slower. Totals are for the **six** images.

| Format (1600x900) | Body (base64) | Node encode, six | Server b64decode + image decode, six |
| --- | --- | --- | --- |
| jpeg q90 | 2.56 MB | 20.8 ms | 17.4 + 27.0 = 44.4 ms |
| **jpeg q95** | **3.64 MB** | **23.0 ms** | **25.0 + 30.3 = 55.3 ms** |
| png level 1 | 15.84 MB | 361 ms | 109 + 145 = 254 ms |
| npy (RGB uint8) | 34.56 MB | 24 ms (BEVDet lane, same frames) | about 312 ms (BEVDet lane, PIL 9; not re-measured with PIL 13) |
| (1920x1080 originals) jpeg q95 / png 1 | 4.03 / 20.74 MB | 25.5 / 490 ms | 27.3 + 37.2 = 64.5 / 143 + 194 = 337 ms |

BEVFormer reads every pixel (resize x0.8 on the whole image), so the BEVDet trick of zeroing the unread top rows does not apply. The server's own pre-processing of six 1600x900 images (the fused numba kernel `host.fast.preprocess_rows_bf16`, the path the server uses) takes **11.4 ms median with 4 threads** (first call 2.7 s of JIT compile; 8.6 ms with 8 threads); the plain numpy path `host.preprocess.preprocess_images` takes 263 ms (1 thread) or 140 ms (4 threads) and is not the served path.

**JPEG is not free for this network.** Chip-free instrument: the package's fp32 CPU reference on the first 4 key frames of PandaSet 019 (K scaled, node layout, LIDAR_TOP z 1.55), once with the lossless 1600x900 frames and once with the same frames after JPEG q95 encode and decode (OpenCV). Same-label matching, centre within 0.5 m, boxes with score >= 0.2 (all of them, the reference decodes at 0.2):

| | recall | precision | score difference p95 / max | centre difference p95 / max |
| --- | --- | --- | --- | --- |
| JPEG q95 versus lossless, 0.5 m | 0.9444 (204/216) | 0.9623 (204/212) | 0.045 / 0.103 | 0.276 m / 0.383 m |
| same, 1.0 m | 0.9537 | 0.9717 | | 0.284 m / 0.929 m |

Four frames, one sequence: indicative, not statistics. It says that roughly 4 to 6 % of the detections near the threshold change with a q95 JPEG of the input, **before the chip adds anything**. Consequence: JPEG q95 is the deployment candidate and is reported, not gated; the accuracy pass uses a lossless format (PNG level 1: 11.9 MB for the six images, 361 ms to encode in one thread, about 254 ms to decode on the server; or npy). A criterion of 0.95 for the lossless pass has to leave room for the threshold sensitivity (section 10.5).

**Decision D5.** `jpeg` q95 (default, rate pass), a lossless format for the accuracy pass, pre-registered after the contract check measured both on the real server (Q3). Estimated PNG pass: node encode 60 to 90 ms with a 6-way `cv::parallel_for_` (INFERENCE), upload 12 MB, server decode 254 ms: it runs at a reduced replay rate with a long deadline, as in 3b.

### 4.2 The images the node sends

The images of the bag are published at 1600x900 (section 7), so `cloneAndResize` is a no-op and the node's float tensor and the server's tensor come from the same pixels. The adapter sends the frames after `cloneAndResize` (the same `cv::Mat` that `preprocessImages` would receive), `imencode` takes BGR directly (no colour copy), and the camera names in the node's order F, FR, FL, B, BL, BR (the server accepts any order and requires each of the six once).

### 4.3 Calibration: the node's per-frame numbers, `frame_id = LIDAR_TOP`

What the server does (VERIFIED, `host/inputs.py`, `host/calib.py`): `calibration.frame_id = "LIDAR_TOP"` means `T_ref_from_camera` is already camera -> network frame; `lidar2img = diag(.8,.8,1,1) * viewpad(K) * [R|t]^-1` in the node's operation order, float64, rounded once to float32. With `scale_intrinsics: false` the K is used as given.

What the adapter sends (D2):

* `calibration.cameras.<name>.intrinsics` = `cams_intrin_[i]` (the node's raw `CameraInfo.k`, which belongs to the 1600x900 image in the new bag).
* `T_ref_from_camera` = the 4x4 built from `sensor2lidar_rotation_[i]` and `sensor2lidar_translation_[i]`, the node's own members after `calculateSensor2LidarTransformsFromTF()`. This includes a silent identity ego pose if a lookup at a camera stamp failed: the TT request then carries the same wrong geometry as TensorRT would get, which is what a faithful comparison needs.
* `scale_intrinsics: false`, `frame_id: "LIDAR_TOP"`.

**VERIFIED parity** (section 4.6): with these inputs the package computes `lidar2img` equal to the real node's within 1.2e-7 relative, 81 and 83 of 96 entries bit-identical (two frames).

The geometry cache of the server is keyed by the bytes of `lidar2img` (8 entries): with a calibration that changes every frame, **every frame is a cache miss**. Measured host cost of the miss: `point_sampling` 40.7 ms median, `sca_tables` 0.5 ms, `frame_geometry` 43 ms (TT image, numpy 1.26, this host); this is inside the card's served time, not additional to it.

**SCA capacity** (the server refuses a calibration with a camera that sees more than 6,144 BEV cells, HTTP 400; the card says PandaSet 019 was tested and 090 was not). VERIFIED chip-free: the node's arithmetic (my literal numpy port, checked against the composed 4x4 form to 3.5e-14 and against the real node, section 4.6) applied to the TF and camera_info of both bags, then the package's own `host.geometry.point_sampling` and `sca_tables`, for every key frame:

| bag | K | LIDAR_TOP | max cells per camera | min coverage of the 22,500 cells | overflow frames |
| --- | --- | --- | --- | --- | --- |
| 019 | K x 5/6 (the new bag) | bag default (z 0) / 1.55 / 1.84 | 5,710 / 5,715 / 5,715 | 22,273 / 22,304 / 22,295 | 0 of 16 in all |
| 090 | K x 5/6 | same | 5,693 / 5,697 / 5,696 | 22,192 / 22,225 / 22,221 | 0 of 16 in all |
| 019 / 090 | raw K on 1600x900 images (the quirk) | z 0 / 1.55 / 1.84 | 5,044 to 5,055 / 5,094 to 5,101 | 20,715 to 20,776 | 0 |

The margin is 7 % (5,715 against 6,144); the card quotes 5,704 for its shipped PandaSet frame, which agrees. A frame outside this range (a looped replay, another sequence) would give HTTP 400 and no output for that frame; the adapter logs the server's text. **[update (wave 3): the table above and its 7 % margin hold for a reference time at the key frame's own stamp, which is what `ref_time_source=front_stamp` gives (5,679 to 5,686 cells on both bags, 7.5 % margin). They do NOT hold for the stock timing: with the node's own `now()` (0.495 to 0.525 s after the front stamp) the busiest camera sees 5,961 to 6,003 cells on bag 019 (2.3 % margin, 0 sets refused) and 6,133 to 6,261 cells on bag 090 (negative margin: 14 of 15 sets refused by the real capacity code, VERIFIED chip-free by the backend lane). Decision L3: the gated cells use `front_stamp`; the stock-timing cells are reported, and the refusal is a finding about the TT server. REPORTED: `bevformer-backend.md` section 5.4, `bevformer-reference.md` section 3.]**

### 4.4 Stream, reset, history

See section 5. `stream = {id, reset: false, T_world_from_ego}`; no `timestamp_s`.

### 4.5 Ego pose and the can_bus layout

The server builds `can_bus` from `stream.T_world_from_ego` (pose: `[0:3]` position, `[3:7]` quaternion with w >= 0, `[16]`, `[17]` yaw) and from `ego = {accel, rotation_rate, velocity}` (`[7:10]`, `[10:13]`, `[13:16]`, the TRAINING layout of BEVFormer; the server env `BEVFORMER_CAN_BUS_LAYOUT=autoware` would switch to the node's order for the whole server). The network reads **all 18 slots** (`can_bus_mlp`, 18 -> 128 -> 256 added to the BEV queries; the TSA shift and the rotation of the previous BEV use `[0:2]`, `[16]`, `[17]`; VERIFIED in `reference/model.py`).

The node fills `[7:10]` with `twist.linear` (velocity), `[10:13]` with `twist.angular`, `[13:16]` with `accel.linear` (acceleration). BEVFormer's training data has acceleration in `[7:10]` and velocity in `[13:16]`. The package says the MCW dataset bridge swaps them before the node sees them (REPORTED). So **the node fed with natural KinematicState fields feeds the network the velocity in the acceleration slot.**

To give TT exactly what the node gives TensorRT, without a server restart, the adapter sends the node's slots under swapped names: `ego.accel` <- `can_bus[7:10]` (the node's twist.linear), `ego.rotation_rate` <- `[10:13]`, `ego.velocity` <- `[13:16]` (the node's accel.linear) (D2).

VERIFIED (numpy, `canbus_check.py`, 16 key frames of each bag, all 18 slots after the temporal differencing): max difference between the node's vector and the TT package's vector: swapped names 1.62e-5 (019) and 2.44e-5 (090); server layout `autoware` with natural names the same; **natural names with the default layout 11.6 (019) and 17.4 (090)**. And on the real node's dumped values (15 frames, section 4.6): 2.6e-5. A trap checked: the server takes the quaternion from the 4x4 pose and forces w >= 0; the node uses the TF quaternion as given. In both bags the TF quaternion has w > 0 (019: 0.4168 to 0.4511; 090: 0.9837 to 0.9861), so the two agree; a sequence with w < 0 would differ in `can_bus[3:7]`, to be checked per bag.

Which layout the *bag* should carry is an owner decision (Q4): option A = natural fields (what the converter writes today; the node then feeds velocity in the acceleration slot, the same in TensorRT and TT); option B = the bridge's convention (the converter writes acceleration into `twist.linear` and velocity into `accel.linear`, so the network gets the training layout). Measured effect on the package's fp32 reference, first 4 key frames of 019 (K scaled, LIDAR_TOP z 1.55): detections with score >= 0.2 per frame 46, 52, 52, 66 (A) against 40, 67, 74, 88 (B): the layout changes the output materially, so the choice must be made and written down before any comparison. Both are valid for a TT-versus-reference comparison because both sides see the same vector; B is closer to what the network was trained for.

### 4.6 Input parity against the real node (chip-free, VERIFIED)

Method. (1) A copy of the node in a private workspace (`$TTAW_HOME/tmp/p3d/b3/ws_bf`; `aw_ws` and `aw_ws_tt` untouched) with one addition: before the "engine initialised?" check, write `ref_time`, `use_prev_bev`, the initial and processed can_bus, `lidar2img_flat`, the ego pose, the six `sensor2lidar`, the camera stamps and (first two frames) the whole float image tensor to files. (2) That node, built in a `--no-gpu` container (57 s for the unmodified package; 19 to 23 s for rebuilds), ran on the existing `pandaset_019_camera` bag in a container without any `/dev/nvidia*`, sim time, `ros2 bag play --clock 100`, camera_info and static TF primed first (section 6.3). 15 callbacks, 15 dump files. (3) Offline, my numpy port of the node's arithmetic, then the TT package's own request path in the TT image (no device), were fed the node's own `sensor2lidar` and the bag's images and compared.

| Quantity | Result |
| --- | --- |
| ego pose at `ref_time` (my port against the node's) | 1.8e-6 (translation), 3.5e-9 (quaternion) |
| `sensor2lidar` R, t | 2.4e-8, 2.4e-6 |
| can_bus initial vector (18 slots) | 2.3e-5 |
| `lidar2img` (96 numbers), my port | 4.5e-6 relative |
| `lidar2img` from the **package's request path** given the node's `sensor2lidar`, raw K, `scale_intrinsics: false` | max abs 4.9e-4 on entries up to 5,857, **1.2e-7 relative**; 81 and 83 of 96 identical (frames 0, 1) |
| can_bus after the temporal step, package versus node's formulas, 15 frames | 2.6e-5; `use_prev_bev` equal on all 15 |
| image tensor, 16,957,440 floats, numpy path of the package against the node's OpenCV result | max difference 7.6e-6, 99.98 % of elements bit-identical (frames 0, 1) |
| image tensor, **the served path** (fused bf16 rows) against the node's tensor rounded to bf16 | **identical: 16,957,440 of 16,957,440 values, both frames** |

Limits: two frames for the tensors, 15 for the scalars; one sequence; the temporal differencing of the node (done after inference) cannot show in a no-engine run, so that part is the node's source formula (section 2 step 7) compared with the package's code. The instrument is a patched private copy; for the gate it becomes a parameter of the TT patch (section 9.1, `tt.parity_dump_dir`), so the check runs on the requests the adapter really sends.

---

## 5. The temporal BEV history: node versus TT server

| | TensorRT node | TT server |
| --- | --- | --- |
| Where it lives | `prev_bev` vector of 22,500 x 256 floats (23 MB) on the HOST, copied to the GPU and back every frame | the previous `bev_embed` on the device (a bank per stream id), never leaves the chip |
| First frame | random-normal `prev_bev`, `use_prev_bev = 0`, `can_bus[0:3]` and `[17]` set to 0 | `use_prev_bev = 0` masks the bank, same `can_bus` handling (VERIFIED equal, 4.6) |
| Later frames | `use_prev_bev = 1`; `can_bus[0:3]` and `[17]` = difference to the previous frame the node processed | the same differencing in float64 on the host, then cast (code in `host/temporal.py`) |
| Ego motion information | TF `world -> base_link` at `ref_time` (pose) + the KinematicState message (dynamics) | `stream.T_world_from_ego` (default identity = static ego!) + `ego`; **a request without `T_world_from_ego` has zero shift and zero rotation, unlike the node** |
| Time gap, backwards stamp, looped bag | nothing: no stamp is read; delta position and unwrapped yaw difference are used as they come | only if `stream.timestamp_s` is sent: a jump of more than 2 s (`BEVFORMER_MAX_GAP_S`) or backwards restarts the history. Not sending it = the node's behaviour |
| Frame dropped by the synchroniser | the history simply does not see it | same (history advances per request) |
| Failed or timed-out request | n/a | the server may or may not have advanced its history (a client timeout does not cancel the work); a run with any client failure is not a comparison run |
| Restart | new process = fresh zero state | a new stream id = fresh state; **a fixed id would let a restarted node inherit the old history**, so the id is unique per node start (D4) |
| Capacity | one | `BEVFORMER_MAX_STREAMS` = 4 ids, least recently used evicted; the TT node uses two (production and warm-up) |

The history is **recurrent over the whole sequence**, not a ring of 8 as in BEVDet: each frame depends on the previous BEV, so small differences compound. Reports must show agreement by frame index; frame 0 (no history) isolates the per-frame numerics (section 10.4).

---

## 6. The TF reference time, and why the replay needs sim time

### 6.1 Measured: wall-clock replay gives no output at all

Real stock node, `--no-gpu`, existing `pandaset_019_camera` bag, `ros2 bag play` on wall time (no `/clock`, node without `use_sim_time`): the node initialises (all six camera_info and the static TF arrive), then for every set `Missing world->base_link transform at time 1795327921.838...` (the wall clock of 2026, the TF stamps are 2019) after the 0.5 s wait: 10 warnings, **0 outputs** (`runs/a_wall`). With `use_sim_time:=true` and `ros2 bag play --clock 100`: 14 callbacks all past the TF stage (`runs/b_sim`, `c_sim_dbg`). The stock `bevformer.launch.xml` has no `use_sim_time` argument; my probe adds `<param name="use_sim_time" .../>` in a copy of the launch file. The harness needs its own launch file (like `replay_bevdet.launch.xml`).

### 6.2 Measured: `ref_time` is the next key frame's time, not this one's

The 15 dumps give `ref_time` minus the can_bus (lidar) stamp of the same key frame: 0.5725 to 0.5845 s (median about 0.574). Cause (VERIFIED from the mechanism, not instrumented): `ApproximateTime` over 7 topics only releases a set after the next set has arrived (the same reason the last key frame is never delivered), so the callback starts about one period later and `now()` is that late. Consequences:

* The node's LIDAR_TOP frame (boxes, BEV centre, can_bus pose) is the ego pose 0.57 s **after** the key frame, about 6 to 7 m ahead at 11 m/s. The per-camera `sensor2lidar` compensates for it correctly (the geometry is consistent), but the boxes are published with the stamp of the front image in a frame that is 0.57 s later. A consumer that looks up `LIDAR_TOP` at the message stamp is off by that motion. (INFERENCE for the consumer side; the 0.57 s is measured.) At 10 Hz live images the offset would be about 0.1 s; the node was written for live data.
* Both backends share it, so it is not a comparison problem, **if** the two runs have the same `ref_time`. The jitter of `ref_time` between callbacks is 12 ms in this run (the player paces the replay on wall time, `/clock` at 100 Hz). Two runs differ by up to that much: at 11 to 16 m/s about 0.13 to 0.2 m of common shift of all boxes in LIDAR_TOP. This sits inside the 0.5 m radius but is systematic; the comparison reports the median displacement vector per frame (10.4) so that it is visible, and the TT adapter logs its `ref_time` per frame.
* A TT callback must not run so long that sets queue up (the executor is single-threaded): then the synchroniser's release time and `now()` drift from the TensorRT run. At 2 Hz and about 300 ms per callback they do not (section 8.1).

Option to remove the jitter (Q9): a parameter `ref_time_source: now|front_stamp_plus_period` in the patch, default `now`; not recommended before the jitter has shown to matter. **[update (wave 3): (a) the 0.5725 to 0.5845 s above and the "about 0.57 s" and "6 to 7 m ahead" in the bullets belong to the old `camera` bag; on the new `bevformer` bags `ref_time` is 0.495 to 0.525 s after the FRONT camera stamp (0.445 to 0.475 s after the lidar stamp; 0.4998 to 0.5041 s at 0.2x replay, `bevformer-bag.md` section 2.4), and the translation that the stock `now()` adds to the boxes in LIDAR_TOP, measured against `front_stamp`, is a median 5.50 to 5.56 m on bag 019 and 8.45 to 8.53 m on bag 090 (`bevformer-floors.md` section 1, REPORTED). (b) Q9 is answered (decision L3). The parameter was built as `ref_time_source: now|front_stamp` (not `front_stamp_plus_period`), default `now` = stock, and the jitter did matter: with `now` no pair of repeats of the same engine is bit-equal (0 of 105 frames per bag in the floors page), with `front_stamp` all 30 pairs are, and bag 090 exceeds the server's capacity at the stock timing (section 4.3). The jitter of `ref_time` was 20 ms over 15 sets at `--clock 100` on the new bag (0.495 to 0.515 s) and not smaller at `--clock 1000` (`bevformer-bag.md` section 7 item 1). REPORTED: `bevformer-floors.md` section 1, `bevformer-baseline.md` section 13.5.2.]**

### 6.3 The start-up gates (VERIFIED)

* The node subscribes to the images only after all six camera_info **and** the static `base_link <- LIDAR_TOP` are in; a replay that starts at the same instant loses the first key frame: **14 callbacks from 16 key frames** (first lost, last held by the synchroniser; two runs). With camera_info and `/tf_static` played first (a primer: the same bag, `--topics /tf_static` and the six camera_info) and the images afterwards: **15 callbacks** (two runs). The bag contract of section 7 builds the lead-in into the bag, as the BEVDet track does.
* `cameraInfoCallback` has **no try/catch** around `lookupTransform`: if the static TF is not there when the first camera_info arrives, the exception leaves the callback (INFERENCE: the node dies; not provoked here). The static TF must therefore be delivered **before** the first camera_info with margin (the existing camera bag has 150 ms; the new track uses seconds).
* `calculateStaticLidar2EgoTransform()` runs once, at the sixth camera_info; if it fails (no static LIDAR_TOP yet) `lidar2ego_transforms_ready_` stays false forever, because later camera_info messages return early. Same remedy: static TF first.
* `tf2_buffer: Detected jump back in time. Clearing TF buffer.` appears once when `/clock` starts; harmless.

---

## 7. The bag: contract changes for a `bevformer` track

Facts about the existing bags (VERIFIED by reading `pandaset_019_camera`, 289 messages: `/tf` 80, `/tf_static` 1, `/nuscenes/can_bus` 16, six `Image` and six `CameraInfo` topics with 16 each; the 090 bag has the same counts): images `bgr8` 1920x1080, `K` of the 1920x1080 image (CAM_FRONT fx 1970.0, the others 929.8 to 934.7), key frames at converter frames 1, 6, ..., 76 (first image stamp 1557540817.350 for the front camera, period 500.1 ms), all six images and `can_bus` stored at the same time (lidar stamp + 0.05 s), `camera_info` stored at the image time, `can_bus` stamp = the lidar stamp (about 0.05 s after the front image), `/tf` `world -> base_link` at 10 Hz from 1557540817.300 to 825.201, `/tf_static` with `map -> world`, `base_link -> LIDAR_TOP` at (0, 0, 0), six `base_link -> CAM_*`. Offered QoS reliable (the node subscribes with QoS 1 = reliable: compatible).

Changes (D6):

| # | Change | Why | Source |
| --- | --- | --- | --- |
| 1 | Images resized to **1600x900** (the converter's bit-exact numpy `cv::resize`), `bgr8`; `CameraInfo` width/height 1600x900 and **K x 5/6** | the node resizes to 1600x900 and keeps the raw K: 1080p images with the 1920 K give geometry wrong by 20 %; with 1600x900 data the node's resize is a no-op and TT sends identical pixels | node `cloneAndResize`, `getCameraIntrinsics`; the BEVDet track does the same |
| 2 | **Lead-in**: `/tf_static` first (several seconds before the first camera_info), then the six camera_info repeated every 0.5 s for a configurable time (default 10 s), then the images; every key frame also carries a camera_info | start-up gates, section 6.3; avoids 14 versus 15 callbacks and a possible crash | measured |
| 3 | **`/clock`** at 100 Hz in the bag (`--write-clock 100`; then the player must not get `--clock`) or `--clock 100` at play time; the node runs with `use_sim_time:=true` | section 6.1 | measured |
| 4 | Dynamic `/tf` `world -> base_link` at 10 Hz kept, covering from the first camera stamp to `ref_time` of the last key frame (about 0.6 s past its stamp) | the node looks up at the camera stamps and at `now()` | measured |
| 5 | `/tf_static` carries `base_link -> LIDAR_TOP` at a decided height: nuScenes' LIDAR_TOP is about 1.84 m above the road; the pose frame of the bags is about 0.29 m above it (REPORTED, `data.md` 5.4; the converter measured the front camera at 2.09 m above the road and 1.816 m in `base_link`, i.e. about 0.27 to 0.29 m): `--lidar-top-xyz 0 0 1.55` with `--base-z-offset 0`, or `1.84` with `--base-z-offset -0.29` (INFERENCE for 1.55) | the network assumes it (anchors in z) | `data.md` 6.4 |
| 6 | `/nuscenes/can_bus` `KinematicState` at 2 Hz, stamp = lidar stamp, frame `world`, in layout A or B (section 4.5) | Q4 | |
| 7 | 2 Hz, key frames starting at converter frame 1 (frame 0's camera stamps are before the first TF sample: the lookup at a camera stamp fails and the node **silently uses an identity pose** for that camera) | | source lines 415-439 |
| 8 | A checker like `pandaset_bevdet_bag_check.py`, and the manifest | | |

**[update (wave 3): the converter track was built as `pandaset_to_bag.py --track bevformer` with a checker (`pandaset_bevformer_bag_check.py`), and the bags `pandaset_{019,090}_bevformer` exist (REPORTED, `bevformer-bag.md`). Where the built bag differs from the table above: row 3, there is no `/clock` in the bag, the player makes it (`ros2 bag play --clock 100`; a bag with a `/clock` topic must never be played with `--clock`); row 5, `base_link -> LIDAR_TOP` is at (0, 0, 1.55); row 6, layout A (decision L6); row 7, the first key frame is converter frame 2, not 1, so the key frames are 2, 7, ..., 77: frame 1's back camera stamp is only 0.1 ms inside the `/tf` range and the node would fall back to an identity pose silently; the lead-in is 3 s of static TF, then camera_info every 0.5 s for 10 s (rows 2 and 4 as designed).]** Expected output count with the lead-in: **15** (frames 1 to 71 in converter numbering, the last key frame is never delivered) **[update (wave 3): 15 holds; key frames 2 to 72 are delivered, the output stamp k is the front camera stamp of key frame 2 + 5k, k = 0 to 14]**. Disk: 16 x 6 x 4.32 MB = 415 MB per sequence (as BEVDet). DDS load 52 MB/s at 2 Hz.

How the existing camera bag looks to the node (the "quirk" cell, VERIFIED counts): with raw K on a 1600x900 image the node's geometry is wrong by 1.2 in angle; it still produces boxes (package reference, section 4.5 and next table). Two geometries are worth keeping: the **quirk** (the existing `camera` bag as it is; what the deployed node computes on a 1080p rig) and the **scaled** one (the new track). Which gates is Q1. **[update (wave 3): Q1 is answered by decision L5: the new `--track bevformer` bags gate; the old `camera` bag is not used, and the quirk geometry is not a gated or reported cell.]**

Effect of the input choices on the package's fp32 reference, first 4 key frames of 019 (detections with score >= 0.2 / >= 0.4 per frame; all non-degenerate; no accuracy statement: no labels used):

| K | layout | LIDAR_TOP | >= 0.2 per frame | >= 0.4 per frame |
| --- | --- | --- | --- | --- |
| raw (quirk) | node (A) | z 1.55 | 42, 44, 53, 55 | 10, 21, 26, 23 |
| scaled | node (A) | z 1.55 | 46, 52, 52, 66 | 12, 22, 25, 28 |
| scaled | training (B) | z 1.55 | 40, 67, 74, 88 | 10, 19, 24, 30 |
| scaled | node (A) | bag default (z 0) | 38, 49, 52, 65 | 11, 22, 24, 29 |
| raw (quirk) | node (A) | bag default (z 0) | 37, 32, 32, 37 | 11, 10, 14, 16 |

---

## 8. Deadline, rate, GPU-free, failure handling

### 8.1 Cadence and time budget

2 Hz only (period 500.1 ms). BEVFormer was trained on 2 Hz key frames and the server says "send frames at about 2 Hz"; a 10 Hz rate claim is neither possible (the stock node's host path alone is 200 ms) nor meaningful. There is **no 10 Hz criterion**.

Estimate of one `tt` callback (INFERENCE assembled from measurements above and the card; **no server was run**; this host, JPEG q95, 1600x900):

| Stage | ms |
| --- | --- |
| TF at `ref_time` (measured, node) | 20 to 30 |
| `sensor2lidar`, six `toCvShare` clones (no resize) | about 5 |
| JPEG encode six (23 ms in one thread; about 5 ms with a 6-way `cv::parallel_for_`) + base64 + JSON assembly | 10 to 30 |
| upload of 3.6 MB (8 ms/MB from the card's loopback difference) | about 30 |
| server: decode 55 + pre-processing 11 + per-frame geometry 43 + device 49 (`fast`) or 80 (`accurate`) + decode/post 2 | about 160 (`fast`), 190 (`accurate`) |
| reply parse | < 2 |
| **node callback** | **about 250 to 290 (`fast`), 280 to 320 (`accurate`)** |

The card's own served total for six 1920x1080 JPEGs is 189 to 192 ms (`fast`), 218 to 222 ms (`accurate`) on its slower 8-vCPU host, "about 120 ms of it base64 and image decode" (REPORTED); the sum above is consistent with it once this host's faster decode is taken into account (my measured decode is 55 ms against the card's 120). The stock TensorRT node's host work alone is about 200 ms (section 2).

Deadline (rule 4.7 of `docs/phase1/design.md`): cap = period 500 - non-inference share (about 60 to 80 ms: TF, clones, encode, parse) = about 420 ms. DRAFT: `tt.request_timeout_ms` 400, kept only if, with at least 30 PandaSet frames after the warm-up on the real server, (a) idle p99 of the round trip is at most 280 ms, (b) loaded p99 (about 8 busy host cores) at most 340 ms, (c) no loaded request reaches 400 ms; otherwise raise toward the cap and say so. The three bounds are 1.3 to 1.4 times the estimate above: chosen limits, not derived. The lossless pass runs at 0.2x replay with a deadline of 3000 ms. **[update (wave 3): the estimate table above is INFERENCE and has not been checked against a server. The draft deadline of 400 ms was replaced: `tt.request_timeout_ms` has no default in patch 0005 (a required parameter, suggested start 450 ms for the 2 Hz pass and 3000 ms for the lossless pass), and `phase3d_matrix.sh` decides the deadline once per serve profile from that profile's contract check (JPEG pass: 450 ms while 1.5 x the idle round-trip p99 fits, otherwise raised to that value but never above the cap `--jpeg-cap-ms`, default 450; lossless pass: 3000 ms or 4 x the PNG level 1 round trip rounded up to 500 ms), `bevformer-matrix.md` section 1.2. Whether the 450 ms cap fits decision L10 (output period p99 up to 750.1 ms) is open decision O1 of that page. The rate is 2 Hz only; there is no 10 Hz claim (Q8).]**

### 8.2 First request, warm-up, readiness

The first request after a server boot takes about 6 s on the card's host; on this host the numba compile of the server's pre-processing alone took 2.7 s (measured). A request that new would time out at 400 ms, arm the drain guard and lose the next frames (the 3a lesson). So, as in BEVDet: `initModel()` sends one **warm-up request** (black 1600x900 frames, the calibration computed with an identity ego pose from the static TF, `stream.id = <id>-warmup`, `reset: true`) through a second client with `tt.warmup_timeout_ms` 20000; the node logs `bevformer tt: ready`. Sending 1600x900 also avoids the card's one-off 6 s compile of the resize kernel for a new image size (that kernel is for non-1600x900 inputs).

### 8.3 GPU-free, failure handling

* The unmodified node **loads and runs its host path without a GPU** (VERIFIED, five runs, 0 `/dev/nvidia*`, `CUDA_VISIBLE_DEVICES=''`; the TensorRT runtime creation prints an error and the node continues). The component library links `libcudart`/`libnvinfer`/`libnvonnxparser` and the plugin library (`-Wl,--no-undefined`), which are only needed to *load* it; the image has them. Under `tt` nothing of them is called. Evidence to produce with the patch (as in 3b): `nm -C --undefined-only` of `tt_backend.cpp.o` has no `cuda`, `nvinfer`, `Inference` symbol; a `tt` node runs the bag in a `--no-gpu` container with no CUDA/TensorRT error line; the default backend in the same container fails (**negative control already observed**: `createInferRuntime: Error Code 6`, `Failed to initialize TensorRT inference engine`, no output). **[update (wave 3): the evidence was produced: the ABI check of the built patch (`scripts/autoware/bevformer_abi_check.sh`, `bevformer-backend.md` section 4.4), the node plumbing against the real server application with a stand-in model, and a negative-control replay (`bevformer-matrix.md` section 9.3), all REPORTED.]**
* Failure policy as the other backends (D8): server down, 503, wrong model, Down gate with backoff, drain guard after a timeout, 400/422 (including the SCA capacity refusal of 4.3), contract breaks of the reply: **nothing is published for that set**, an error line through the `FailureLogGate` (the fourth copy; Q12), no TensorRT fallback, no hold-last. The stock node never publishes "nothing"; this is the same contract as the other TT backends.
* The node sets `has_twist` neither in TensorRT nor in TT; the adapter must not "improve" it.

---

## 9. Patch layout, build recipe, tests

### 9.1 Files of `overlay/patches/0005-bevformer-tt-backend.patch` (package `perception/autoware_tensorrt_bevformer`)

| File | New / edited | Content |
| --- | --- | --- |
| `src/tt_backend.hpp`, `src/tt_backend.cpp` | new | no CUDA/TensorRT include: `TtBackendConfig`, `TtBox` (x, y, z_centre, w, l, h, rot, vx, vy, score, label_id), `build_tt_request`, `build_tt_warmup_request`, `parse_tt_reply` (strict contract), `FailureLogGate`, `TtBackend` (two `Client`s, warm-up, `infer`) |
| `src/bevformer_node.hpp`, `src/bevformer_node.cpp` | edited | parameters; constructor `backend` selection and refusals; `initModel()` branch that skips `BEVFormerInferenceEngine`, `BEVFormerPreprocessor`, the data manager; `callback()` branch at the seam: `infer`, `TtBox -> Box3D`, the unchanged `box3DToDetectedObjects`; `debug/tt/*` timing topics (`autoware_internal_debug_msgs`, as 3b); the parity dump |
| `CMakeLists.txt`, `package.xml` | edited | the new source file in `SOURCES`; `autoware_tt_client`, `nlohmann-json`; gtest targets under `BUILD_TESTING` (the package has none today); the existing `else()` branch (no CUDA/TensorRT: skip the package) stays |
| `README.md` | edited | a `tt` section |
| `test/*` | new | gtests, fake server, fixtures (9.4) |

Parameters (declared with defaults): `backend` (`tensorrt` default | `tt`), `tt.server_url` (default `http://tt-model-bevformer-p150-default:20000`, INFERENCE: the container name pattern of `ttserve.sh`), `tt.request_timeout_ms` 400, `tt.warmup_timeout_ms` 20000, `tt.image_format` (`jpeg` | `png` | `npy`), `tt.jpeg_quality` 95, `tt.stream_id` (default `<fqn>-<start ms>`), `tt.ego_names` (`node` = swapped names, default; `training`), `tt.send_timestamp` false, `tt.parity_dump_dir` (empty = off; when set, the node also runs the stock host path on the CPU and writes the TensorRT-side inputs next to the request it sent). Refusals under `tt`: `CAM_NUM != 6`, `class_names` not the server's ten, `input_width/height != 1600/900`, `scale_factor != 0.8`, `pad_divisor != 32`, `bev_h/bev_w != 150`, unknown `backend`, a URL that is not http(s), a format or quality out of range. Parameter delivery: `make_tt_bevformer_param.py` (a copy of `make_tt_bevdet_param.py`) writes a parameter file for a replay launch; the stock launch is not changed. **[update (wave 3): as built, REPORTED in `bevformer-backend.md` sections 1.2 and 3: `tt.request_timeout_ms` has no default (required; the draft value 400 above is dropped); `tt.server_url` defaults to `http://tt-model-bevformer-p150-default:20000`, a container that does not exist (the serve containers are `tt-model-bevformer-p150-accurate` and `-fast`), so every parameter file of the measurement session carries the profile's URL (`bevformer-matrix.md` section 1); `ref_time_source` (`now` default | `front_stamp`) is declared for both backends; the data manager is constructed under `tt` (host-only code), only `BEVFormerInferenceEngine` is skipped; the stream-restart parameters of BEVDet are not implemented. The patch is `overlay/patches/0005-bevformer-tt-backend.patch`, revision 2, 6,018 lines, sha256 `c99d58db...bd1df88`.]**

### 9.2 Build recipe (VERIFIED for the unmodified package)

`colcon build --base-paths src --packages-select autoware_tensorrt_bevformer --parallel-workers 1 --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON` in `run.sh --no-gpu --ws <workspace>`, `MAKEFLAGS=-j4`, under `nice`: **57.3 s, rc 0** in a private workspace holding a copy of the package (0 `/dev/nvidia*`); installs `libautoware_tensorrt_bevformer.so`, the node, and `libtensorrt_ops.so` (the package's own plugin library, nvcc for sm_75 to sm_120 compiled without any GPU). A rebuild of the node after an edit: 19 to 23 s. The script for `aw_ws_tt` is a copy of `build_bevdet_node.sh` with the package name changed (`build_bevformer_node.sh`): it refuses `aw_ws`, requires `install/autoware_tt_client`, builds only this package and installs only `install/autoware_tensorrt_bevformer`, so the owner's RViz session (planner and client from `aw_ws_tt/install`) is not rebuilt. `aw_ws_tt/src` has the package source (listed); the plugin library is built there too (no way to skip it without a CMake change; not needed).

### 9.3 Overlay tooling and the line count

`overlay_sync.sh`: `MODULES="planner centerpoint yolox bevdet bevformer"`, `module_pkg`, `module_patch`, `module_allowed` (`^$pkg/(src/|test/|CMakeLists[.]txt$|package[.]xml$|README[.]md$)`: note `src/` here, not `include/`). `overlay_check.py`, `overlay_plan.py`, `build_overlay.sh` need no change (the package is outside the overlay plan, as YOLOX and BEVDet). `install_tt_tooling.sh`: add `changh95/bevformer-p150@ebb837a0ae52c3e62e65eea55866f0f189842509` to the pins (the image is already pulled). `count_backend_diff_bevformer.sh` (a copy): row **B1 = the package's own TensorRT/CUDA code, which this module has**: `src/bevformer_inference_engine.{cpp,hpp}` 840 + 163 lines and `TensorRT/` 6,565 lines of plugins; the node glue is separate. The booth sentence for this module can therefore state a real replaced-code count.

### 9.4 Tests (gtests and fakes to write; working titles)

Fixtures come from the TT image with the real `Detections3D.to_dict()` (`tests/stubs.py` is in the image: VERIFIED). A stub server script runs the **real** `tt_bevformer.server.app` with the package's `StubModel` in the BEVFormer image with `--entrypoint python3`, no `--device` (the image has fastapi 0.143.3, pydantic 2.14.1, uvicorn 0.54.0, numpy, PIL, numba: VERIFIED), so the real request validation (`extra=forbid`, 400/422), `prepare_request` and the SCA-capacity 400 are exercised.

1. T1 request keys exactly `images` (6), `calibration` (`frame_id`, `cameras`, `scale_intrinsics: false`), `stream` (`id`, `reset: false`, `T_world_from_ego`), `ego`, `params`; no unknown key; no `timestamp_s` by default.
2. T2 camera names and order F, FR, FL, B, BL, BR; each image has `camera`, `data`, `format`.
3. T3 JPEG markers and size, quality changes the size; PNG round trip exact; npy header and RGB order.
4. T4 calibration: K row-major bit-equal to the node's; `T_ref_from_camera` equals `[sensor2lidar_rotation_[i] | sensor2lidar_translation_[i]]` for a known pair; the identity-pose fallback is forwarded unchanged.
5. T5 ego: `ego.accel` carries `can_bus[7:10]` (swapped names), `T_world_from_ego` is the node's `ego2global` at `ref_time`; with `tt.ego_names: training` the natural names.
6. T6 stream: id stable across frames and different per instance; the warm-up id differs from the production id; `reset` is false on every production request (the warm-up request has its own id and `reset: true`).
7. T7 reply parser: the sample reply -> `TtBox` -> `Box3D` (with `Box3D.z = center_z - h/2`, `r = meta.rot[i]`) -> `box3DToDetectedObjects` **equals the stock function's message on the same boxes** field by field (a TU that includes `ros_utils.hpp`: it needs the CUDA/TensorRT headers, which the image has); empty reply -> empty message with `LIDAR_TOP` and the front stamp.
8. T8 about a dozen contract breaks refused: wrong `model`, `frame_id != LIDAR_TOP`, `num_detections` != length, `label` != `class_names_[label_id]`, `label_id` out of range, non-finite numbers, `size <= 0`, score outside [0, 1], missing `meta.rot` or a length different from `detections`, more than 300 detections, `meta.class_names` differs.
9. T9 client against the fake: success, timeout inside the deadline, drain guard, outage and recovery, 400/422/503/500 texts, probation, a slow first request absorbed by the warm-up.
10. T10 node tests (rclcpp): six images + camera_info + TF + can_bus in, one `DetectedObjects` out with `frame_id LIDAR_TOP` and the **front** stamp; QoS 1; later camera_info ignored; GPU hidden (no `BEVFormerInferenceEngine` constructed).
11. S1 to S3 against the stub (real app): the wire contract, the SCA-capacity 400 with a deliberately extreme calibration, `validate_params` rejection.
12. Mutation check as in 3a/3b: K scaled by 5/6 on already-scaled data, BGR/RGB swap in npy, camera order rotated, `z` not converted, `rot` taken from `yaw` and `-r + pi` applied twice, natural can_bus names (the 11.6 difference of 4.5), `T_world_from_ego` missing, `reset: true` on the first request, fixed stream id, `sensor2lidar` recomputed from a different time.

Expected size: 30 to 35 gtests. The stock package has none. **[update (wave 3): built: 59 gtests in `test_tt_backend` (REPORTED, `bevformer-backend.md` sections 4.2 and 10.1), a mutation check and a stub server that runs the real server application (`scripts/autoware/bevformer_stub_server.py`).]**

---

## 10. The comparison design (DRAFT; every criterion is OURS)

### 10.1 What exists as a TensorRT baseline (VERIFIED where marked)

The full search (Wayback, Autoware's download list, Hugging Face listings, the open autoware_universe issue) is in `docs/phase3/bevformer-baseline-recon.md`, written by another task in parallel; its first findings agree with the three requests I repeated here:

* The node README's download link for `bevformer_small.onnx` (a SharePoint personal-site link of the contributor): `curl -L` ends at `https://multicorewareinc1-my.sharepoint.com/_layouts/15/sharepointerror.aspx?scenario=UnlicensedPersonalSiteArchived`: HTTP/2 **302** to that URL, then **200** with the HTML error page (an archived personal site), not the file.
* `https://huggingface.co/changh95/bevformer-small-weights/resolve/main/README.md` (HTTP 200, head `0e6d9d9c7b8aca95820b264491e19a72d10f0608`, file `bevformer_small_epoch_24.safetensors` with sha256 `51ba31289d85...63c95d7`, equal to `WEIGHTS_SHA256` of the package; the cached local copy has the same hash): "`bevformer_small.onnx` was exported from this checkpoint with DerryHub/BEVFormer_tensorrt, and that ONNX file is no longer downloadable."
* `https://huggingface.co/api/models/AutowareFoundation/tensorrt_bevformer` and `.../bevformer`: HTTP **401** (Hugging Face answers 401 for a repository that does not exist or is not public: not proof of absence by itself; the BEVDet bundle `AutowareFoundation/tensorrt_bevdet` answers 200).
* The TT package states it was compared with the fp32 CPU reference, "not with the node's fp16 TensorRT engine" (README, Limitations; REPORTED).
* Another task has a directory `$TTAW_HOME/tmp/p3d/export` (an attempt to re-export an ONNX from the official checkpoint, judging by its name). I did not read or touch it; **this design does not depend on its result**. If an ONNX appears, the stock node runs on it unchanged on the RTX 5090: the image has the plugin library for sm_120 (the CMake gencode list includes `compute_120`; `/opt/autoware/autoware_tensorrt_bevformer/lib/libtensorrt_ops.so` is loaded by the node: VERIFIED in the logs), and the file must have the tensor names the engine wrapper looks up (`runInference`: inputs `image`, `prev_bev`, `use_prev_bev`, `can_bus`, `lidar2img`; outputs `bev_embed`, `outputs_classes`, `outputs_coords`; shapes `prev_bev` 22,500 x 1 x 256 floats, `outputs_*` 6 x 1 x 900 x 10). An ONNX that is "not provably Autoware's graph" would be reported as such. **[update (wave 3): superseded for this last bullet (the export it did not read became the baseline, and "if an ONNX appears" happened). The directory `$TTAW_HOME/tmp/p3d/export` was the re-export that succeeded: `docs/phase3/bevformer-baseline-recon.md` (section "Re-export feasibility") and `bevformer-baseline.md` describe it, `scripts/autoware/bevformer_export_onnx.sh` repeats it from nothing in about 3 minutes, and the stock node runs engines of the result on the RTX 5090. The result is labelled "reconstructed ONNX" (sha256 `91e36a98...b2dc`), exactly as this bullet requires. The three requests repeated above (HTTP 302 to the archived-site error page, the weights card, the 401 answers) and the statement that Autoware's own file is unobtainable stand.]**

### 10.2 What can be claimed without a TensorRT engine, and what cannot

| Claim | Basis | Status |
| --- | --- | --- |
| The TT backend sends the network the same inputs the TensorRT node computes (images after bf16 cast, `lidar2img`, `can_bus`, `use_prev_bev`) | input-parity check of 4.6 and its gate (9.1) | **chip-free, strong**: shown on 2 to 15 frames now, to be run on every frame of the final runs |
| The TT output agrees with the **fp32 CPU re-implementation** of the export graph on identical inputs | package reference run on the bags (10.3) | gated, with floors (10.5) |
| The messages the node publishes under `tt` have the stock node's format | gtest T7 on the stock function, plus the source-derived field spec | gated |
| The TT node runs without a GPU, keeps 2 Hz, fails safely | as in 3a/3b | gated |
| The TT output agrees with **Autoware's fp16 TensorRT engine** | no engine | **cannot be claimed** (unless an ONNX is obtained) **[update (wave 3): an ONNX was obtained as a reconstruction, so "TT agrees with the TensorRT engines B32 (fp32) and B16 (fp16) of the reconstructed ONNX" can be claimed once the measurement session has run; "agrees with Autoware's own engine" still cannot]** |
| The weights are the official checkpoint's | sha256 of the mirror equals the package constant (VERIFIED) and the mirror's card says it is the official `bevformer_small_epoch_24` (REPORTED) | claim "same weights", **not** "same graph as Autoware's ONNX" (REPORTED: a re-implementation of the DerryHub export graph) |
| Detection accuracy on PandaSet | none (no labels used; the card: 22 of 63 published boxes match one of 78 annotations on frame 40, REPORTED) | not claimed |

**[update (wave 3): the table lists what could be claimed before a baseline existed. The gated comparison is now TT against B32, the fp32 TensorRT engine of the reconstructed ONNX (decision L2); the fp32 CPU reference R is a reported sanity row, "not TensorRT". R agrees with B32 to the resolution of the primary measure (card rule, band >= 0.2, 0.5 m: recall and precision 1.0000 on both bags), REPORTED in `bevformer-floors.md` section 1. Nothing about TT is claimed anywhere yet.]**

### 10.3 Floors and baselines

| Baseline | What it is | Role |
| --- | --- | --- |
| **fp32 CPU reference** | `tt_bevformer.reference.BEVFormerReference` in the TT image, no device, weights from the local HF cache; fed the node's own request material (`sensor2lidar`, raw or scaled K, `T_world_from_ego`, dynamics in the node's slots), stateful per stream | the reference of the gate (c-criteria) |
| fp32 reference on JPEG pixels | same, input decoded from a q95 JPEG | measures the JPEG effect: first sample in 4.1 (0.944 / 0.962) |
| chip-free bf16 proxy | the same reference with bf16 activations (`torch.autocast` on CPU or a dtype switch in a copy of `reference/model.py`; the package has **no** dtype option: `BEVFormerNet` is fp32 only, and its device emulator `tests/fake_tt_ops.py` needs the authors' `fake_ttnn_plugin`, which is not in the repository) | the "what bf16 does to these frames" floor, like `ref_bevdet_bf16.py`; effort and fidelity uncertain (section 11, F) |
| TT `accurate` and TT `fast` | the new backend on the chip, `--profile accurate` (fp32 weights, HiFi4) and `fast` (the default) | the objects of the comparison: `accurate` as the gated one (card: PandaSet 019, 3 frames, recall 0.983, precision 1.000, max score difference 0.049), `fast` as the deployment candidate (0.952, 0.971, 0.156) |
| TensorRT fp16 / fp32 | only with an obtained ONNX | would add the TRT-versus-TRT repeat floor (c8 below) and the TRT column |

**[update (wave 3): rows of the table above that changed. (a) The row "TensorRT fp16 / fp32 | only with an obtained ONNX" is now real: B16 and B32 of the reconstructed ONNX exist (decision L2) and B32 is the gating baseline; their repeat floor is exactly zero under `front_stamp` (30 of 30 pairs of repeats bit-identical, REPORTED, `bevformer-floors.md` section 1), so the "TRT-versus-TRT repeat floor" cannot be the base of a margin. (b) The row "fp32 CPU reference" is no longer "the reference of the gate": it is R, reported and the sanity row; the gate is TT against B32. (c) The row "chip-free bf16 proxy" was not built (there is no such file in `scripts/autoware`, VERIFIED by `ls`); the independent half-precision spread of the floors is B16 against B32 (and R against B16), `bevformer-floors.md` section 6.3. (d) The floors that exist are in `bevformer-floors.md`: R against B32, B16 against B32, R on JPEG q95 and q90 (JPEG is the larger spread on the difference statistics), real-time against rate-0.5 cells, stock timing against `front_stamp`.]**

Package reference run time: **10.5 s per frame** (16 torch threads, this host; `step 0` of the shipped sample reproduces the stored reference: 6 detections, scores 0.981, 0.978, 0.974, 0.968 against the stored 0.9807, 0.9784, 0.9743, 0.9685; 2 steps, 23.9 s including the container start). One bag of 16 key frames takes about 3 minutes.

### 10.4 The comparison tool: `compare_detections.py --profile bevformer`

Reuse the tool (matching, bands, per-pair statistics, period, format identity, run files). Additions, each small and the old profiles unaffected:

1. **Score field**: `classification[0].probability` (the node leaves `existence_probability` at 0; the tool's `obj_from_msg` reads the latter). A profile key `score_field`.
2. **Frame**: both runs publish `LIDAR_TOP`; matching does not use the frame; the format check requires it equal (and equal to the string `LIDAR_TOP`).
3. **Class set**: the published labels CAR, TRUCK (four network classes), BICYCLE, MOTORCYCLE, PEDESTRIAN, UNKNOWN (two). A class-agnostic second matching reports label agreement; label flips inside TRUCK or UNKNOWN are invisible in the messages (the run-file reader of the reference may carry the network class).
4. **Velocity**: `twist.linear.x, y` directly (no decoding); the tool must read it although `has_twist` is false in both runs (a profile flag).
5. **Bands**: both runs use `post_process_params.score_thre` 0.1; the band `ge0.2` is applied offline. (The node uses one parameter for the decode threshold and the publish threshold; `max_num` is fixed at 300 because the parameter is read with `get_parameter_or` without a declaration.)
6. **Radius**: primary 0.5 m (the card's own value for PandaSet), report 0.25, 1.0, 2.0 m. BEVFormer decodes without NMS: the failure mode is not a neighbouring-cell winner but two queries on one object swapping rank.
7. **Per-frame block**: one row per output index; frame 0 separately (no history: the per-frame numerics alone); because the history is recurrent (section 5), the agreement by index is the main diagnostic.
8. **Common displacement per frame**: the median (dx, dy) of matched pairs, to expose a `ref_time` difference (6.2) as a shift of 0.1 to 0.2 m along the heading.
9. `--expect-frames 15 --frame-step 5`.

The reference runner `ref_bevformer_cpu.py` writes the tool's run-file format (as `ref_bevdet_cpu.py`), reading the bag exactly as the node does: the same TF interpolation and formulas (my `parity_host.py` / `export_frames.py` are the starting point: they reproduce the node to 1e-6), no `timestamp_s`, a fresh stream id per run. **[update (wave 3): built, but not as a profile of `compare_detections.py`. The comparison is `scripts/autoware/compare_bevformer.py`, a separate tool that imports `compare_detections.py` as a library and edits nothing in it (`test_compare_bevformer.py`, 17 tests; the wrapper for an Autoware container without GPU is `scripts/autoware/bevformer_compare.sh`). The reference runner is `scripts/autoware/ref_bevformer_cpu.py` (with `--ref-time-source front_stamp`). The profile covers the items above (score field, frame check, class set, velocity without `has_twist`, bands and radii, per-output rows with output 0 apart, common displacement per frame); `--expect-frames 15 --frame-step 5` are set by `bevformer_compare.sh`. REPORTED in `bevformer-reference.md` sections 2, 5 and 12.]**

### 10.5 Criteria sketch (DRAFT, floor-relative, numbers have no data behind them yet)

**[update (wave 3): this sketch is DRAFT and is superseded where it conflicts with decisions L2, L3, L5 and L7 to L11 of `bevformer-decisions.md`: (1) the gated cells are `p019` and `p090` of the new `bevformer` bags; (2) the baseline of the c-rows is B32, not R (R is the reported sanity row); (3) both backends run with `ref_time_source=front_stamp`; (4) the TensorRT baseline is played at rate 0.5, the TT lossless pass at 0.2x with PNG level 1 and the TT JPEG pass at 1.0 (2 Hz); (5) the rate row a1 is output period p99 <= 1.5 x the nominal input period = 750.1 ms from the start, with the strict 1.2 x reading (600.1 ms) reported (L10); (6) the numeric thresholds of the c-rows are placeholders without data and are set in the pre-registration from floors measured without TT output (L11); the floors exist now (`bevformer-floors.md`), and the repeat floor of the TensorRT baseline is zero, so a margin cannot be based on it. The pre-registration (`docs/phase3/bevformer-criteria.md`, `scripts/autoware/phase3d_report.py`) does not exist yet.]**

Gated cells: `p019_cam` and `p090_cam` (16 key frames, 15 outputs each), the geometry that Q1 selects. Passes: **lossless** (accuracy; 0.2x replay; `score_thre` 0.1 in the node) and **JPEG q95** (rate and format; 2 Hz; `score_thre` 0.2 default; object agreement reported, not gated).

| # | Criterion | Pass | Threshold | Reason |
| --- | --- | --- | --- | --- |
| a1 | output period p99 (receive times) | JPEG | <= 600 ms | 1.2 x the 500.1 ms input period |
| a2 | no client failure (`no reply within`, `Inference failed`, `-> Down`, `probation`, 400 lines), no stream restart line | both | 0 | a failed request can desynchronise the history |
| a3 | outputs = 15 per bag, stamps = the front image stamps of key frames 1 to 15 | JPEG | all | measured stock count with the lead-in (15) |
| a4 | mean output rate | JPEG | >= 1.9 Hz | ours |
| b | format identity with the stock node's spec: type, `frame_id LIDAR_TOP`, stamp rule, QoS 1, `existence_probability` 0, one classification with `probability` = score, `BOUNDING_BOX`, `has_twist` false, covariance 0, `orientation_availability` 0, label value set; extra topics only `debug/tt/*` | JPEG | equal | T7 plus the run |
| p | **input parity**: for every frame of the run, the node's `parity_dump` of its stock host path against the request it sent: `lidar2img` <= 1e-6 relative, `can_bus` <= 1e-4, `use_prev_bev` equal; server-side image tensor bf16-identical on a sample of frames (offline, as 4.6) | lossless | all frames | the strong chip-free claim |
| c1 | recall of TT (`accurate`, lossless) against the reference, band `ge0.2`, 0.5 m, same label | lossless | >= 0.90 | 0.98 expected from the card; 0.90 is the card's own nuScenes gate; leaves room for the 4 to 6 % threshold flips of 4.1 |
| c2 | precision | lossless | >= 0.90 | same |
| c3 | score difference p95 (matched pairs) | lossless | <= 0.10 | card: max 0.049 (`accurate`) |
| c4 | BEV centre difference p95 | lossless | <= 0.25 m | 4.1: 0.28 m p95 from JPEG alone; to be set after the floors |
| c5 | yaw difference p95, size relative difference p95 | lossless | reported first, gated after the floors | new for 3D |
| c6 | frame 0 alone (no history) recall and precision | lossless | >= 0.90 | isolates the per-frame numerics |
| c7 | `fast` against the reference | lossless | reported, not gated (card: 0.952 / 0.971 / 0.156) | deployment candidate |
| c8 | TRT repeat identical | TRT | only with an ONNX | **[update (wave 3): measured, not gated: 30 of 30 pairs of repeats are bit-identical under `front_stamp` (REPORTED, `bevformer-floors.md` section 1)]** |
| d | GPU hidden: container without GPU device, `CUDA_VISIBLE_DEVICES` empty, no `/dev/nvidia*`, no CUDA/TensorRT error line, no compute process of the container on the host GPU | both | as 3a/3b | |
| e | completeness and non-degeneracy: every feeding run ok, no dead process (exit codes of the node are not read: stock shutdown crash), `frames_in = frames_out`, no duplicate stamp, every comparison pairs all 15 frames; reference median detections per frame >= 2 (else UNDETERMINED) | all | as 3b e | |
| exit | gated cells: a, b, p, c1 to c4, c6, d, e all PASS; FAIL > INCOMPLETE > UNDETERMINED > PASS | | | |

Reported, not gated: the JPEG effect on the chip (TT-JPEG against TT-lossless, and the chip-free instrument), TT repeatability, agreement by frame index, the common displacement per frame, the per-class table, the round trip and the server's `timing_ms`, the deadline rule, the host load, `fast` versus `accurate`, the quirk cell if the scaled one gates (or the other way round).

With an obtained ONNX the table gets the BEVDet-style rows (TRT repeats floor, TT against TRT with floor-relative margins) and the reference rows move to "sanity". **[update (wave 3): this is the case now (decision L2): the TT-against-B32 rows gate and R is the sanity row; the TRT repeat floor is zero (see the marker above the table), so the margins are chosen in the pre-registration from the independent spreads of `bevformer-floors.md` section 6.3.]**

---

## 11. Chip-free work that can be done now (no TensorRT baseline needed), with effort

Effort in working days; every number is INFERENCE from the size of the BEVDet equivalents (patch 1,233 production lines and 3,343 test lines; 15 days for the lanes) and from what I wrote here in about one working day of scratch scripts. "Exists" = a scratch script in `$TTAW_HOME/tmp/p3d/b3/scripts` that proves the idea and still has to be turned into a repo tool with tests.

| # | Item | What is already shown | Effort |
| --- | --- | --- | --- |
| A | Converter `--track bevformer` (1600x900, K x 5/6, `/tf`, static TF with LIDAR_TOP height, can_bus layout A or B, lead-in, `/clock`) + a checker like `pandaset_bevdet_bag_check.py`; regenerate 019 and 090; run the stock node on them chip-free (probe below) | the node accepts the existing bag; 15 callbacks with the primer | 1.5 |
| B | Stock-node probe `bevformer_node_probe.sh` (real node, `--no-gpu`, sim time, primer, optional dump build) as a repo script | `node_probe.sh` and the dump patch work (5 runs) | 0.5 |
| C | `ref_bevformer_cpu.py` (reads the bag as the node does, node-literal inputs, writes run files) and its run on both bags in the variants of 4.5 and 7 (layout A/B, K, LIDAR_TOP) | the numpy port reproduces the node to 1e-6; the reference runs at 10.5 s per frame | 1.0 + 1 h of compute |
| D | `compare_detections.py --profile bevformer` + tests (10.4) | the need is shown (score field, has_twist) | 1.0 |
| E | JPEG-sensitivity sweep (q90, q95, q100 against lossless; both bags; all frames) | 4 frames, q95: 0.944 / 0.962 | 0.5 |
| F | Chip-free bf16 proxy of the reference (autocast or dtype switch in a copy) | the package has no dtype option; fidelity unknown | 1.5, uncertain: the deformable-attention and DCN ops are custom fp32 loops (`reference/ops.py`), so a pure bf16 network is not simply available |
| G | The `tt` backend patch 0005 (adapter, parity dump, parameters, README) + the gtests and the fake server + `bevformer_stub_server.py` | the request contract and the mapping are read and verified in 3, 4 | 5.0 (+ 1.0 for two independent reviews and their fixes) |
| H | Node plumbing in a `--no-gpu` container against the real server app: (a) with the package's `StubModel`; (b) with the package's fp32 CPU reference behind the app (`bevformer_contract_server.py --model reference`, as `bevdet_contract_server.py` does): 10.5 s per request, so a long deadline and a replay at 0.04x; the TT node then publishes real boxes without any chip | the image has the app, `StubModel` and the reference; the reference runs without a device | 1.5 |
| I | Contract check script (the first client in the hardware run: health, `/info`, the shipped sample against its stored reference, JPEG against lossless, error paths, first-request time, n >= 30 round trips for the deadline rule, a restart of a stream id) and its rehearsal against H(b) | `tests/smoke_test.py` of the package is the model | 1.0 |
| J | Report tool and the pre-registered criteria (a frozen copy before any TT output; the floors measured TT-blind from C, E, F) | | 2.0 |
| | **Subtotal before the first run on the chip** | | **about 12.5 to 14** |
| K | The run on the chip (section 12) and its analysis | | 1.5 to 2 |
| | **Total to a table** | | **about 15 to 18** |

If an ONNX is obtained, add: engine build on the 5090 and a TensorRT baseline cell with repeats (1 to 1.5 days).

**[update (wave 3): status of the items above (the day counts are the old estimates and were not tracked). A = the converter track and its checker: `pandaset_to_bag.py --track bevformer`, `pandaset_bevformer_bag_check.py`, bags `pandaset_{019,090}_bevformer` (`bevformer-bag.md`). B = the stock-node runs: `bevformer_trt_smoke.sh`, `replay_bevformer.sh`, `replay_bevformer_front.sh` (`bevformer-baseline.md`). C = `ref_bevformer_cpu.py`, run on both bags with `ref_time_source=front_stamp` (`bevformer-reference.md` section 12). D = `compare_bevformer.py` (a separate tool, not a profile; section 10.4). E = `bevformer_jpeg_sensitivity.py` (`run`, `analyze`, `floors`). F = not built (section 10.3 marker). G = patch 0005, 59 gtests, `bevformer_stub_server.py`, `build_bevformer_node.sh`, `bevformer_abi_check.sh` (`bevformer-backend.md`); the patched package is installed in `aw_ws_tt`. H = `bevformer_node_plumbing.sh` against the real server application with the package's stand-in model; the variant with the fp32 CPU reference behind the app (H(b)) is implemented and was not run (`bevformer-backend.md` section 7 item 2). I = `bevformer_contract_check.py` and `.sh`, rehearsed against the real server application with a stand-in model; the real check is the first client of the measurement session (`bevformer-reference.md` section 8). J = the floors are measured (`bevformer_floors.py`, `bevformer-floors.md`); the report tool `phase3d_report.py` and the pre-registered criteria are NOT written yet (VERIFIED by `ls`); the harness for the session is `phase3d_matrix.sh` (`bevformer-matrix.md`). K = the measurement session: pending.]**

---

## 12. What the run on the chip needs (not run here)

`ttserve.sh start bevformer fast --wait 1800 --attach-net ttaw` (the model is pulled: `~/.cache/tt-model/pulled/changh95__bevformer-p150`; `ttserve.sh` is model-generic; profile `fast` or `accurate`, one at a time). Cold JIT is unmeasured on this host (the card says "several minutes"; the other models booted faster here than on the card: CenterPoint 30 s against 58 s, YOLOX 54.5 s against 222 s), each profile boots cold at least once (INFERENCE). Order: the contract check as the first client; `ttserve.sh smoke bevformer -n 1`; the gated cells with `accurate` (lossless pass, then JPEG pass), then `fast`; `ttserve.sh stop`. The lead stops the owner's RViz and the Diffusion Planner server first and restarts them after; nothing in this workflow does. Estimated hold of the card: 60 to 90 minutes (INFERENCE: two profiles, two bags, two passes, plus two cold boots). Package pin: `changh95/bevformer-p150@ebb837a0ae52c3e62e65eea55866f0f189842509` (HF API head, `lastModified` 2026-11-15T08:19:32Z, checked 2026-11-22); the image `tt-model/bevformer-p150:1d6a797b9128` was built 2026-10-17 (`docker image inspect`); ten files of `code/tt_bevformer/` at that revision (api.py, host/{temporal,calib,inputs,postprocess,geometry,preprocess}.py, server/app.py, ttaw/io.py, reference/pipeline.py) are **byte-identical** to the image's copies (VERIFIED with `cmp`; the whole tree was not compared). **[update (wave 3): this section is superseded by `bevformer-matrix.md` sections 1 and 10 and by the script `scripts/autoware/phase3d_matrix.sh`, which runs the order described here with the lead's decisions applied: `accurate` first (the gating profile, L7), then `fast` (reported); per profile `ttserve.sh start bevformer <profile> --wait 1800 --attach-net ttaw`, then the contract check as the first client, then `ttserve.sh smoke bevformer <profile> -n 1`, then the cells, then `ttserve.sh stop bevformer <profile>`; the lead stops the owner's RViz and Diffusion Planner server with `--stop-viz` and `--stop-dp-server`. The estimate of the chip hold is 41 to 77 minutes in the harness (INFERENCE). Nothing of this has run: the measurement session is pending.]**

---

## 13. Risks, and open questions

### 13.1 Risks

| # | Risk | Tag | Handling |
| --- | --- | --- | --- |
| R1 | No TensorRT baseline | VERIFIED | section 10; an ONNX from another task would change only the baseline rows |
| R2 | `ref_time` is `now()` 0.57 s after the key frame; boxes published in a frame 6 m ahead of the stamp | VERIFIED value, INFERENCE consequence | same in both backends; common-displacement diagnostic; Q9 |
| R3 | Wall-clock replay gives no output | VERIFIED | sim time (D7) |
| R4 | Start-up gates: 14 versus 15 callbacks; missing static TF at the first camera_info may kill the node | VERIFIED (14/15), INFERENCE (crash) | lead-in (section 7) |
| R5 | can_bus layout and quaternion sign | VERIFIED numerics | swapped names; check `w > 0` per bag |
| R6 | JPEG q95 changes 4 to 6 % of near-threshold detections of the same network | VERIFIED (4 frames) | accuracy pass lossless; JPEG reported |
| R7 | SCA capacity margin 7 % (5,715 of 6,144); a different rig or a looped replay can be refused with HTTP 400 | VERIFIED | log the server text; no output for that frame |
| R8 | The history is recurrent: differences compound along the sequence; 16 key frames only (15 outputs) | INFERENCE | report by frame index; frame 0 separately |
| R9 | PandaSet is not the nuScenes rig (front lens 52 deg, side cameras at 90 deg yaw, cameras about 2.1 m above the road); the card: published boxes are poorly matched to labels | REPORTED | the comparison is agreement on identical input, not accuracy |
| R10 | Licence and privacy: weights trained on nuScenes (CC BY-NC-SA); PandaSet camera frames are not anonymised | REPORTED | no frames in git or booth material; data stays under `$TTAW_HOME` |
| R11 | Per-frame server geometry (43 ms) and decode (55 ms) are host work competing with RViz and the other servers | INFERENCE | loaded-host leg of the deadline rule |
| R12 | `fast` profile moves scores up to 0.156 on PandaSet frames (card) | REPORTED | `accurate` gates; `fast` reported |
| R13 | Cold boot time of two profiles unknown; hold of the card longer than for YOLOX | INFERENCE | section 12 |
| R14 | The stock node's shutdown crashes (exit -11, 5 of 5) | VERIFIED | exit codes not read |
| R15 | The patched `tt` node's TF stage (20 to 30 ms, a wait on the 10 Hz TF) stays in the callback | VERIFIED | counted in 8.1 |

**[update (wave 3): R1 is mitigated: a reconstructed baseline exists (L1). R2 is handled by decision L3 (`ref_time_source=front_stamp` for the gated cells); on the new bags the offset is 0.495 to 0.525 s after the front stamp, not 0.57 s. R3 and R4 are handled in the bags (no `/clock` in the bag, the player makes it; lead-in). R7: the 7 % margin holds only under `front_stamp` (7.5 %); at the stock timing bag 019 has 2.3 % and bag 090 is refused for 14 of 15 sets (section 4.3 marker). R14: the exit code -11 came from runs without a GPU; with an engine 121 of 121 stops were clean (`bevformer-baseline.md`). New risks the build found, REPORTED in `bevformer-matrix.md` section 11: the cold boot of two profiles is unmeasured, the replay scripts' default ready line for `tt` deadlocks (worked around by `--ready-regex` in the matrix), and the deadline cap of 450 ms against the rate criterion of L10.]**

### 13.2 Open questions for the owner or the lead

* **Q1 Geometry that gates**: the existing `camera` bag as it is (the node's raw-K quirk on 1080p data: what a 1080p rig really gets) or the new scaled track? Recommendation: the new track gates, the quirk is a reported cell; look at the reference object counts of both first (7 gives the sample). **Answer (wave 3), decision L5: the new `--track bevformer` bags gate; the old `camera` bag is not used.**
* **Q2 JPEG**: gate it or report it? Recommendation: report, with the instrument of E. **Answer (wave 3), decision L8: the rate pass uses JPEG q95; the object agreement of the JPEG pass is reported, not gated; its rate, format and stability are gated.**
* **Q3 Lossless format**: PNG level 1 with parallel encode or npy? Measure both in the contract check, then fix one. **Answer (wave 3), decision L8: PNG level 1 for the accuracy pass (the package gives identical replies for PNG and `.npy`, contract check C8); the contract check still measures both transports.**
* **Q4 can_bus layout in the bag**: A (natural fields) or B (bridge convention)? Both sides see the same numbers either way; B is closer to the training data. Decide before any run. **Answer (wave 3), decision L6: A, the natural fields as converted; the TT adapter sends the node's slots under swapped names so both sides see the same 18 numbers.**
* **Q5 Margins**: 0.90, 0.10, 0.25 m and the c5 numbers are placeholders; fix after the floors, before any TT output. **Answer (wave 3), decision L11: set in the pre-registration from floors measured without any TT output (they exist now: `bevformer-floors.md`); no number is fixed yet.**
* **Q6 Profile that gates**: `accurate` (recommended) or `fast`? **Answer (wave 3), decision L7: `accurate` gates, `fast` (the package default, bf16) is reported with its own floor; accurate first, one profile per server start.**
* **Q7 Ego pose**: always sent (needed for parity; the node uses it). No option to omit it. **Built as said (`bevformer-backend.md` section 1.1 item 2).**
* **Q8 10 Hz**: not offered. **Unchanged: the rate criterion is at 2 Hz (decision L10).**
* **Q9 `ref_time` option** (`now` default or a deterministic one): only if the jitter matters in the first data. **Answer (wave 3), decision L3: built as `ref_time_source` (`now` default, `front_stamp` opt-in); the gated cells use `front_stamp` on both backends (section 6.2 marker).**
* **Q10 Pin**: `ebb837a...` (the revision of the pulled image). **Answer (wave 3): `scripts/autoware/phase3d_pins.sh` pins the image `tt-model/bevformer-p150:1d6a797b9128` and its image id, the weights revision and sha256, the sha256 of the pulled `tt_kernel_manifest.json`, the patch, the ONNX, the two engines and the bags (`bevformer-matrix.md` section 5).**
* **Q11 Integrated run**: `autoware_launch` does not include this node (README 14.1); the module comparison needs a standalone replay launch. **Answer (wave 3): built as `scripts/autoware/replay_bevformer.launch.xml` (the stock launch plus sim time); the integrated launch is not covered (`bevformer-backend.md` section 7 item 8).**
* **Q12 `FailureLogGate`** is copied a fourth time; moving it into `autoware_tt_client` would rebuild the planner package that the owner's RViz session runs. **Answer (wave 3): the fourth copy is in patch 0005; `autoware_tt_client` is unchanged (`bevformer-backend.md` section 7 item 11).**
* **Q13 Is an ONNX baseline worth waiting for?** It changes the claim ("TT against TensorRT"), not the work: the node, bag and tools are the same. **Answer (wave 3), decision L1: an ONNX baseline was built as a reconstruction without waiting; the claim becomes "TT against the TensorRT engines of a reconstructed ONNX", not "against Autoware's file". Asking MulticoreWare for the original file (issue #13038) is still the only way to remove the word "reconstructed".**

---

## 14. What was run for this page (all outside git, `$TTAW_HOME/tmp/p3d/b3`)

Real rootless Docker through `source scripts/env.sh`; scratch workspace `ws_empty` (probe logs) and `ws_bf` (private build); `aw_ws` and `aw_ws_tt` were only read. Containers `ttaw-p3d-b3-*`, all `--rm`, none left running. No TT server, no chip, no GPU.

| What | Files |
| --- | --- |
| Source reading: node (all files), TT package code (image copy at `img/tt_bevformer`, HF `README.md`, `SERVING.md`, `tt-model.yaml` in `hf/`), converter, earlier phase docs | |
| HTTP checks of 10.1 and the revision check of 12 | `web/sp.hdr`, `web/wcard.md`, `web/code/` |
| Existing bag read (messages, stamps, can_bus, TF) | `scripts/export_frames.py` (also `bagdump.py`) |
| Stock node, no GPU: wall clock, sim time, debug, primed, dump | `scripts/node_probe.sh`, `node_probe_dump.sh`, `bevformer_simtime.launch.xml`; `runs/a_wall`, `b_sim`, `c_sim_dbg`, `d_sim_primed`, `e_dump` |
| Build of the unmodified package (57.3 s) and of the dump variant | `scripts/build_inner.sh`; `runs/build_bevformer*.log`; `ws_bf` |
| Geometry feasibility (SCA capacity), both bags, 7 variants | `scripts/geom_feasibility.py`; `runs/geom_019.json`, `geom_090.json` |
| can_bus mapping numerics | `scripts/canbus_check.py`, `parity_cb.py` |
| Input parity against the real node | `scripts/parity_host.py`, `parity_tt.py`; `runs/e_dump/dump`, `parity_rows.json` |
| Wire costs | `scripts/wire_make.py` (Autoware image), `wire_server.py`, `wire_server2.py` (TT image), `geom_time.py` |
| Package fp32 reference: smoke, variants, JPEG sensitivity | `scripts/ref_smoke.py`, `ref_variants.py`, `ref_jpeg.py`; `runs/ref/ref_variants.json`, `ref_jpeg.json`, `ref_jpeg.log` |

**Not run, not claimed:** any request to a BEVFormer server (no round trip, no real server decode of the node's request, no cold boot, no first-request time, no device time on this host: the card's numbers are as reported); the TensorRT path of the node on any model; any TT detection; the patch, its tests, its build into `aw_ws_tt`; the 090 bag with the node or the reference (only its geometry and can_bus numerics); more than 4 frames of the reference sweeps and 2 frames of the tensor parity; the 10 Hz case; the crash that a missing static TF may cause (source reading only).

**[update (wave 3): of this "not run" list, these now exist or ran: the TensorRT path of the node on a model (B32 and B16, `bevformer-baseline.md`), the patch, its tests and its build into `aw_ws_tt` (`bevformer-backend.md`), the 090 bag with the node and with the reference (`bevformer-floors.md` has both bags). Still not run, as of 2026-11-22: any request to a BEVFormer server on the chip, any TT detection, the cold boot of the server, the first-request time, the device time on this host, the 10 Hz case, and the crash that a missing static TF may cause.]**
