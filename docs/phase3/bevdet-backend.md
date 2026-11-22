# Phase 3c: the `tt` backend of the BEVDet node (`autoware_tensorrt_bevdet`, `backend: tt`), build, tests and plumbing

**Revision 2 (2026-11-22, fix pass F1 after the independent review R1): the patch, counts and test numbers on this page are those of revision 2 unless a line says revision 1; what changed and which review findings were accepted or rejected is section 8.** Written 2026-11-22 by lane B of the Phase 3c workflow on Machine 1 (RTX 5090 + one shared p150a). **Status: the patch, the tests and the chip-free plumbing exist and pass; no BEVDet server was started, the chip, port 20000, `tt-smi` and every TT server container
(the Diffusion Planner server `tt-model-diffusion-planner-p150-default` included) were not touched, and nothing here says anything about the accuracy, speed or stability of the model on the chip.** The GPU (RTX 5090) was used for the TensorRT path
check of section 5.4 (about 60 runs of about 30 s each, the existing engine, never rebuilt) and nothing else. The design is `docs/phase3/bevdet-design.md` (this page lists where the implementation deviates, section 1.2); the TensorRT baseline and its defects are `docs/phase3/bevdet-baseline.md`,
the bags `docs/phase3/bevdet-bag.md`; the template of this page is `docs/phase3/yolox-backend.md`.

Tags: **VERIFIED** = seen in command output or source during this task; **REPORTED** = read in a document (the TT card, `SERVING.md`, earlier phase documents), not re-checked; **INFERENCE** = derived, not measured.

Pinned universe `9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd`. The patch is `overlay/patches/0004-bevdet-tt-backend.patch`: **5,329 lines, sha256 `7e5c966cf186a81818339f7997c31ea9aa3b8422502e8bf95cf4fe04d573c53b`** (revision 2 after the review of section 8; revision 1 was 4,906 lines, sha256 `3222b24aac25...`). `0001` to `0003` are untouched (`overlay_sync.sh export --module planner|centerpoint|yolox` print `patch unchanged`, sha256
prefixes `f8ba72a367b0`, `06a8a260e31e`, `95cd185c4f40`: VERIFIED, run again at the end of this task). `overlay/src/autoware_tt_client` is **not changed** (`git status` shows nothing below `overlay/src`), it was not rebuilt in `aw_ws_tt`; its 46 gtests (27 + 12 + 7) ran green in the fresh scratch workspace of section 4.1.
Server source read: `huggingface.co/changh95/bevdet-p150` at head `f9463c446e1544a81887156e2df784561d34e84e` (lastModified 2026-11-15, VERIFIED by the Hub API during this task; `SERVING.md`, `code/tt_bevdet/server/app.py`, `ttaw/server/app.py`, `host/{inputs,calib,outputs,postprocess,preprocess}.py`,
`tests/stubs.py`, `api.py`); the TT Docker image `tt-model/bevdet-p150` is **not pulled**, so everything about the real server is REPORTED or read from that source. Raw outputs (outside git): `$TTAW_HOME/tmp/p3c/laneB/` (`build*.log`, `mutations/`, `s3_check.out`, `hf_head/` = the server code),
`$TTAW_HOME/logs/phase3c/plumbing/<UTC>_<label>/` (every plumbing run).

## 1. What was built

### 1.1 The design in ten lines

1. **The seam** is the middle of `TRTBEVDetNode::callback()`: after the six `cloneAndResize` calls and instead of `imageTransport` + `bevdet_->DoInfer`. Under `backend: tt` `initModel()` does not construct `BEVDet` and does not `cudaMalloc` (D6; no GPU DEVICE is needed, but the CUDA and TensorRT user-space libraries must still be installed: the component library keeps load-time dependencies on `libcudart.so.12` and `libbevdet_vendor.so`, review finding F8): it builds the `TtBackend` from the camera
   parameters the node captured, sends the warm-up request and logs `bevdet tt: ready`. Camera_info and TF capture, the `ApproximateTime` synchronisation, the header (`frame_id base_link`, the FRONT camera's stamp), `box3DToDetectedObjects`, the publisher and the markers are the node's own code, untouched.
2. **The reply becomes the vendor `Box`** (`toVendorBoxes`: `z = centre z - h/2`, `label = label_id`, `r = yaw`, `vx, vy`) and goes through the node's own `box3DToDetectedObjects`, so label mapping (UNKNOWN for construction_vehicle, barrier, traffic_cone), the twist formula and the orientation are the stock code.
3. **Request** (`build_tt_request`): six frames in the order of `data_params.cams` (the node's slot order FL, F, FR, BL, B, BR), `calibration` = the node's `K` (row-major, shortest float text, bit-equal to `CameraInfo.k` as float32) and `T_ref_from_camera` = the TF `base_link <- camera` as
   `{translation, rotation_wxyz}`, frozen once and identical in every request, `scale_intrinsics: false` and `frame_id: base_link`; `stream {id, reset: false}`, **never** `T_world_from_ego`, never `reset` in normal operation; `params` = the node's `post_process_params.score_threshold` and the values of the model config
   `test_cfg` (decode threshold 0.1, NMS IoU 0.2, `max_per_img` 500, `post_max_size` 500, the ten `nms_rescale_factor`). The images are the 1600 x 900 BGR frames of the node (D2: the bevdet bags carry 1600 x 900 with K scaled by 5/6, so the node's resize is a no-op), encoded in parallel
   (`cv::parallel_for_`) as JPEG q95 (default), PNG level 1 or `.npy` (RGB uint8, numpy's own header).
4. **Stream** (D4): the id is `<node fully qualified name>-<start ms>-<pid>` (unique per node process; `tt.stream_id` overrides), the warm-up uses `<id>-warmup`, the reply's `meta.stream.frame` is tracked: a counter that goes back to 0 is logged as `bevdet tt: stream restart`, a jump as `bevdet tt: stream`.
   `tt.new_stream_after_failure` and `tt.reset_on_stamp_regression` exist, both off.
5. **Transport** (D3): JPEG q95 for the deployment pass, `.npy` (or `png`) for the lossless pass; **the unread top rows are not zeroed by default** (`tt.blank_unread_rows: false`); the option is there and proven exact for the server's preprocessing (section 5.5).
6. **Deadline** `tt.request_timeout_ms` 300 (rule 4.7 of `docs/phase1/design.md`, the 2 Hz draft of the design), `tt.warmup_timeout_ms` 10000 on a second `autoware_tt_client::Client`. The first request with a calibration the server has not seen costs 0.2 to 1.6 s (REPORTED), so the node pays it before the first frame.
7. **Failure policy** (as CenterPoint and YOLOX): a server that is down, too slow or answers badly gives `detection failed: <reason>` and **nothing is published** for that set; the Down gate (3 failures, probation, 200 ms drain guard after a timeout) is the client's, unchanged; the line is rate limited
   (`FailureLogGate`, the third copy of that class). No TensorRT fallback. The reply is checked against the contract before use (43 breaks are refused in the tests).
8. **Selection**: `backend` (`tensorrt` default, alias `trt`, or `tt`) and ten `tt.*` parameters declared in code with defaults, so the stock YAML is not edited and the stock behaviour is unchanged when they are absent (section 5.4 checks it on the GPU).
   `scripts/autoware/make_tt_bevdet_param.py` writes a copy of the stock `bevdet.param.yaml` with the keys for the launch argument `param_file:=`.
9. **Refusals** (before anything is contacted, as YOLOX: log, `rclcpp::shutdown()`, return): an unknown `backend`, a deadline `<= 0`, a URL that is not http(s), an image format, a quality or compression out of range, `camera_count != 6`, `data_params.cams` that are not the server's six names, `class_names` that are not the server's ten,
   a threshold outside [0, 1], a model config that is not 900 x 1600 with `use_adj` and `adj_num 8`.
10. **Debug topics** under `tt` (`Float64Stamped`, `~/debug/tt/...`): `roundtrip_ms`, `server_total_ms`, `request_bytes`, `encode_ms` (new dependency `autoware_internal_debug_msgs`, in the image).

### 1.2 Where this deviates from `bevdet-design.md` (every item is a decision of the lead or a finding of the build)

| # | Design | Built | Why |
| --- | --- | --- | --- |
| 1 | `tt.blank_unread_rows` default true | **default false** | lead decision D3 (documented tail-fix option) |
| 2 | stream id `<fqn>-<start ms>` | `<fqn>-<start ms>-<pid>` | two nodes started in the same millisecond in different containers cannot collide |
| 3 | `backend` values `tensorrt` or `tt` | also the alias `trt` | the lead's notes call the stock path "trt" |
| 4 | lossless transport PNG or npy, PNG recommended | `jpeg`, `png` and `npy` all implemented, parallel encode for all three | D3 makes `.npy` the lossless pass; PNG costs 20 lines and one test |
| 5 | warm-up with black frames, "a few KB as JPEG" | black frames in the CONFIGURED format | the first request also warms the decoder path of the format in use (an `.npy` warm-up is 34 MB once) |
| 6 | tests T1 to T18 (about 25 to 30) | 63 gtests (section 4.2; 51 before the review of section 8) | |
| 7 | `FailureLogGate` "third copy" | third copy | Q12 of the design: moving it would rebuild the planner package the RViz session runs |
| 8 | reply contract list T12 | also bounds the design did not list: boxes within 200 m x 200 m x 50 m of the vehicle, sizes in (0, 100] m, speed below 100 m/s, `yaw` in [-pi, pi], `twist.linear_x` equal to the speed within 2 mm/s, `twist.angular_z` equal to the node's formula within 0.01 when the speed is at least 0.5 m/s | cheap guards against a garbage reply; the numbers are mine, not the server's |
| 9 | `TtBackend` built in the constructor | built in `initModel()` (the calibration exists only then); the configuration is validated in the constructor (`check_tt_config`, `check_tt_model_config`), so the refusals still come before anything is contacted | |
| 10 | `meta.stream.frame == 0` logged once | `stream_restart` (counter back to 0) is an ERROR line `bevdet tt: stream restart: ...`, a counter jump or a first reply that is not frame 0 a WARN line `bevdet tt: stream: ...` | the harness criterion "no stream restart line" needs a stable text |

## 2. What is where

| Path (package `perception/autoware_tensorrt_bevdet`, all in `overlay/patches/0004-bevdet-tt-backend.patch`) | Content |
| --- | --- |
| `include/autoware/tensorrt_bevdet/tt_backend.hpp`, `src/tt_backend.cpp` | new; **no vendor, CUDA or TensorRT include**: `TtBackendConfig`, `TtRequestParams`, `TtModelConfig` + `load_tt_model_config`, `TtCamera`, `TtBox`, `build_tt_calibration_json`, `build_tt_params_json`, `build_tt_request`, `parse_tt_reply`, `default_stream_id`, `check_tt_config`, `check_tt_model_config`, `FailureLogGate`, `TtBackend` (two `Client`s, frozen calibration, `warm_up`, `infer`) |
| `src/bevdet_node.cpp`, `include/.../bevdet_node.hpp` | edited: parameters and refusals in the constructor, `initTtBackend()`, the `if (use_tt_)` branch of `callback()` (the TensorRT statements are moved into the `else`, unchanged), `toVendorBoxes`, the four debug publishers |
| `CMakeLists.txt`, `package.xml` | the new source file, `autoware_tt_client` and `autoware_internal_debug_msgs` dependencies, the gtest target `test_tt_backend` under `BUILD_TESTING` (the early `return()` without `bevdet_vendor` stays) |
| `README.md` | a `tt` section |
| `test/tt_backend_test.cpp`, `test/fake_bevdet_server.py`, `test/data/{bevdet_reply_sample,bevdet_reply_empty,bevdet_npy_fixture,bevdet_calib_fixture}.json`, `test/data/gen_bevdet_fixtures.py` | tests; the fixtures were written by the generator with the REAL output class of the server package (`tt_bevdet.host.outputs.BEVDetDetections.to_dict()`, `tt_bevdet.ttaw.io.parse_transform`) |

Repository files of this lane (outside the patch): `scripts/autoware/{build_bevdet_node.sh, make_tt_bevdet_param.py, test_make_tt_bevdet_param.py, bevdet_abi_check.sh, bevdet_node_plumbing.sh, bevdet_stub_server.py, count_backend_diff_bevdet.sh}`, the `bevdet` module in `scripts/autoware/overlay_sync.sh`
(`MODULES`, `module_pkg`, `module_patch`, `module_allowed`: `src/ include/ test/ CMakeLists.txt package.xml README.md`; `overlay_check.py` and `overlay_plan.py` have no allow-list and are unchanged), `overlay/patches/README.md`, `overlay/README.md`, this page and `docs/phase3/bevdet-backend-diff.md`.

## 3. The interface for the other lanes and the chip window

**Parameters** (all read by `TRTBEVDetNode`; the dotted names are ROS parameter names, in a YAML file `tt: {server_url: ...}`):

| Name | Type | Default | Notes |
| --- | --- | --- | --- |
| `backend` | string | `tensorrt` | `tensorrt`, `trt` or `tt`; anything else stops the node |
| `tt.server_url` | string | `""` = `http://tt-model-bevdet-p150-default:20000` | the container name of the package's one serve profile is INFERENCE (the image is not pulled) |
| `tt.request_timeout_ms` | int | `300` | lossless pass: 3000 at 0.2x replay (D3). 300 is the draft default and NOT measured (section 8, F1): set it explicitly in every param file of the chip window; the start line says `(the draft default, not measured ...)` while the parameter is not set, and `make_tt_bevdet_param.py` prints a NOTE when `--timeout-ms` is left out |
| `tt.warmup_timeout_ms` | int | `10000` | |
| `tt.image_format` | string | `jpeg` | `jpeg`, `png`, `npy` |
| `tt.jpeg_quality` / `tt.png_compression` | int | `95` / `1` | 1..100 / 0..9 |
| `tt.blank_unread_rows` | bool | `false` | zero the unread top rows before encoding: `png`/`npy` rows `[0, 316)` (318 - 2, computed from the model config); `jpeg` rows `[0, 304)` (rounded down to a multiple of 16, section 8 F2) |
| `tt.stream_id` | string | `""` = `<fqn>-<start ms>-<pid>` | |
| `tt.new_stream_after_failure` / `tt.reset_on_stamp_regression` | bool | `false` / `false` | opt-in; never reset otherwise |
| `post_process_params.score_threshold` | float | `0.2` | stock key, also sent to the server; the accuracy pass runs BOTH nodes at 0.1 |
| `precision` | string | `fp16` | stock key, ignored under `tt` (`fp32` for the TensorRT floor bracket) |

**Files and commands**

- Param file: `python3 scripts/autoware/make_tt_bevdet_param.py --src <stock bevdet.param.yaml> --dst <out.yaml> [--backend tt|tensorrt] [--server-url URL] [--timeout-ms N] [--warmup-timeout-ms N] [--image-format jpeg|png|npy] [--jpeg-quality N] [--png-compression N] [--blank-unread-rows] [--stream-id ID] [--new-stream-after-failure] [--reset-on-stamp-regression] [--score-threshold X] [--precision fp16|fp32]`;
  `--backend tensorrt` writes only the stock-key changes (`--score-threshold 0.1`, `--precision fp32`) for the TensorRT runs. The stock file in the staging workspace: `$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/perception/autoware_tensorrt_bevdet/config/bevdet.param.yaml`.
- Launch: `ros2 launch autoware_tensorrt_bevdet tensorrt_bevdet.launch.xml param_file:=<out.yaml>` (the standalone launch of the package has `param_file`; the wrapper `camera_bev_detector.launch.xml` does not forward it). Node name `tensorrt_bevdet` (fully qualified `/tensorrt_bevdet`), output `/bboxes` (QoS reliable, volatile, keep last 1),
  debug topics `/tensorrt_bevdet/debug/tt/{roundtrip_ms, server_total_ms, request_bytes, encode_ms}`, inputs `/nuscenes/CAM_*/image` and `.../camera_info` (no remap needed for the bevdet bags).
- Installed patched package: `$TTAW_HOME/aw_ws_tt/install/autoware_tensorrt_bevdet` (the library `libautoware_tensorrt_bevdet_component.so` shadows the image's as soon as `/ws/install` is sourced, which `run.sh --ws $TTAW_HOME/aw_ws_tt` does). Build and test: `scripts/autoware/build_bevdet_node.sh [--tests] [--jobs N]`;
  ABI: `scripts/autoware/bevdet_abi_check.sh`; plumbing: `scripts/autoware/bevdet_node_plumbing.sh`; stub server: `scripts/autoware/bevdet_stub_server.py`; the fake of the package tests: `.../perception/autoware_tensorrt_bevdet/test/fake_bevdet_server.py` (installed nowhere, read from the staging source).
- Against a real server: `scripts/autoware/bevdet_node_plumbing.sh --server http://tt-model-bevdet-p150-default:20000 --no-trt-check --no-negative-control` runs the same TT checks (container without GPU, warm-up, 15 outputs, format, stream ids; the checks that read recorded requests exist only for `--server stdlib`); `--verdict-only DIR` recomputes a verdict from a run directory.
- **Log lines the harness can wait for or count** (node logger `tensorrt_bevdet`): `Camera Info and TF Transform Initialization completed!` (stock), `backend tt: inference on <url>, deadline <n> ms, <fmt> upload, stream <id>`, **`bevdet tt: ready (warm-up ...)`** (the warm-up was answered; the player may start), `bevdet tt: warm-up failed: ...`
  (ERROR; the node continues), `detection failed: <kind>: ...` (ERROR, rate limited to one per second with `(N failure(s) since the last line not logged)`), `bevdet tt: stream restart: ...` (ERROR), `bevdet tt: stream: ...` (WARN: counter jump or first reply not frame 0), `bevdet tt: the front camera stamp went backwards ...` (WARN).
  The client's own lines (logger `tensorrt_bevdet.tt_client`): `Unknown -> Up`, `Up -> Down: ...`, `still Down: ...`, `probation request failed, staying Down: ...`, `request rejected by the server: client_4xx: ...`. The stock path never logs a failure (it exits on a CUDA error). For the criterion "no client failure" the patterns are
  `detection failed:`, `-> Down`, `probation request failed`, `bevdet tt: stream restart`, `bevdet tt: warm-up failed`; the strings `no reply within` and `Inference failed` of the design's draft criterion a2 do not occur in this node (the timeout shows as `detection failed: timeout: ...`).
- **What the harness must know about the node and the TensorRT path (all VERIFIED in section 5)**: (a) the stock node's `ApproximateTime` synchroniser emits a set when the NEXT set arrives, so a 16-frame bag gives 15 outputs and the last frame never reaches the callback (both backends); (b) a fresh GPU container pays about 2 s of PTX JIT in the first
  TensorRT frame (the vendor library carries only sm_52 code) and the 2 Hz stream then loses its first four sets (11 of 15 published): give the TensorRT runs a persistent `CUDA_CACHE_PATH` (the plumbing script does: `-e CUDA_CACHE_PATH=/ttaw_cuda_cache -e CUDA_CACHE_MAXSIZE=4294967296` and a mounted directory);
  (c) the TensorRT node is not bit-deterministic between two starts: objects with equal fp16 scores change order and one object of one frame can differ (section 5.4), on top of the uninitialised-ego-pose defect of `bevdet-baseline.md`; (d) a node started by `ros2 launch` in a background job of a non-interactive shell ignores SIGINT (inherited `SIG_IGN`): stop it with SIGTERM.

## 4. Build, tests, mutation check, ABI

### 4.1 Build (VERIFIED)

`scripts/autoware/build_bevdet_node.sh [--tests]` (a copy of `build_yolox_node.sh`, case A: a `--no-gpu` container, `CUDA_VISIBLE_DEVICES` empty, `colcon build --packages-select autoware_tensorrt_bevdet` with the cmake arguments of `build_overlay.sh`, only `install/autoware_tensorrt_bevdet` is touched, the baseline workspace `aw_ws` is refused):

| Step | Result |
| --- | --- |
| `build_bevdet_node.sh` (no tests), first build of the package | `colcon build` rc 0, `Finished <<< autoware_tensorrt_bevdet [24.4s]`, `Summary: 1 package finished [25.0s]`; 0 GPU devices in the container (the script prints it); no compiler warning in the log (`grep -c warning` 0). The package compiles with the flags of `autoware_package()`. |
| `build_bevdet_node.sh --tests` | build plus `colcon test`: about 55 s (25 s of them the 63 gtests); `colcon test rc=0, test-result rc=0`, `Summary: 91 tests, 0 errors, 0 failures, 9 skipped` (revision 1: 51 gtests, 79 tests; revision 2: three runs in a row, 63 gtests each, 0 failures). |
| **A fresh scratch workspace** (`$TTAW_HOME/tmp/p3c/laneB/ws_patchcheck`: `git archive` of the PRISTINE pinned package, the tracked patch applied with `git apply`, `autoware_tt_client` copied from `overlay/src`; the scratch package tree is `diff -r` equal to the staging worktree) | `colcon build --packages-up-to autoware_tensorrt_bevdet` rc 0 (client 16.6 s, BEVDet 11.0 s); `colcon test`: **128 tests, 0 errors, 0 failures, 9 skipped** (revision 1; revision 2, scratch workspace `$TTAW_HOME/tmp/p3c/f1/ws`, `git apply` of the new patch to the pristine package, `diff -r` equal to the staging worktree: **140 tests, 0 errors, 0 failures, 9 skipped**, the BEVDet package 63 gtests, the client 27 + 12 + 7): the BEVDet package 51 gtests + 11 copyright + 1 cmake lint + 2 xmllint (+ 9 skipped cppcheck), and `autoware_tt_client` **27 + 12 + 7 = 46 gtests** in its three test binaries, 0 failures (the client was built with tests in this workspace and not changed). |
| `overlay_sync.sh export --module bevdet` | wrote the patch (two routes agree: `git diff --numstat` and `git apply --numstat`; applies to the pristine pinned tree; reverses on the worktree); `export` of the other three modules: `patch unchanged` |
| all four patches against the pristine pinned tree | each `git apply --cached --check` passes alone, and all four applied one after the other to a throwaway index (56 files, +13,661 -33) |
| `overlay_check.py verify` in a container with `/ws/install` sourced (`aw_ws_tt`, existing fingerprint and plan) | every check PASS (both repos at their pins, 56 overlay packages resolve to `/ws/install`, no stale package, 446 packages resolve to the underlay, reverse-dependency closure); the `NOTE` lists `autoware_tensorrt_bevdet` and `autoware_tensorrt_yolox` as installed packages that are not in the plan but have a source in `src/` (the same status as the YOLOX package; `overlay_plan.json` and `overlay_check.py` need no change, as the design predicted) |


### 4.2 Tests (VERIFIED)

`test_tt_backend` (gtest, 63 tests since revision 2 (51 in revision 1; the 12 new ones are listed in section 8), no GPU, no chip, no real server; the Python fake `test/fake_bevdet_server.py` runs as a child process): `TtRequest` 12 (the request writer: exact body keys and slot order; the six JPEGs decode to their own frames; quality and PNG level are used; PNG lossless and BGR to RGB; `.npy` against numpy's own header of (900, 1600, 3) and RGB layout; the unread rows zeroed only on request and the read rows byte-identical; K and TF bit for bit and stable across requests; the quaternion order against the server's own `parse_transform` (fixture made with the real function); `params` from the YAML values in shortest text; a model config the server cannot serve; frames that are not what the server reads; an uninitialised calibration),
`TtReply` 5 (the sample reply made by the real output class maps field by field; the empty reply; 500 detections accepted and 501 refused; **43 contract breaks** each refused with its reason; the autoware-label table equals the node's `getSemanticType`),
`TtHandOver` 2 (reply to `Box` to the stock `box3DToDetectedObjects`: all ten sample objects field by field, UNKNOWN for the three classes without an Autoware label, twist against the server's own twist, the stock score filter; the vendor `Box` fields),
`TtBackendConfig` 1 (defaults, 31 refusals, a permutation of the camera names),
`TtBackendTest` 16 against the fake (contract shape of a real request; `.npy` and PNG lossless; one kept-alive connection, a frozen calibration and a frame counter that advances once per request; the warm-up on its own stream with a 1.2 s first request, and the control that the same first request misses a 300 ms deadline without it; a failed warm-up; stream ids unique per process and instance; a server restart seen as a stream restart; a first reply that is not frame 0; a request the client gave up on that the server processed, seen as a counter jump; `new_stream_after_failure`; stamp regression with and without `reset_on_stamp_regression`; eight server error texts; a starting server; a slow server (timeout inside the deadline, drain guard without I/O, recovery); an outage and the recovery; a frame that cannot be encoded never reaches the server),
`FailureLogGate` 2,
`NodeTest` 11 (rclcpp, six camera_info + static TF + six images in, `DetectedObjects` out: front stamp, `frame_id`, QoS keep last 1, stock fields, stream ids and the debug topics; the node's camera_info and TF reach the request and later camera_info are ignored; a 1080p set is resized by the node and the raw K is sent with `scale_intrinsics false`; the node's threshold and the model config reach every request; the frames reach the server exactly as the node holds them by default (`.npy` crc32) and with the unread rows zeroed on request; a dead server gives one ERROR line per second and publishes nothing; a failed cycle publishes nothing and the stream resumes; nothing is contacted before all six camera_info are in; a failed warm-up is logged and the node comes up; the default backend creates no tt object and contacts no server),
`NodeRefusalTest` 2 (eleven configurations and three model configs that stop the node before anything is contacted).

The fake is the wire contract of the real server written down (standard library only): it validates a request like the real app (pydantic `extra="forbid"` gives 422 with a list `detail`, `io.InputError` gives 400 with a string; the six cameras exactly once, base64, JPEG / PNG / `.npy` headers strictly, per-camera `intrinsics` and `T_ref_from_camera`, `scale_intrinsics` a boolean,
the six `params` with their ranges), answers with a reply of the real shape, keeps a per-stream-id frame counter (at most 4 ids, LRU) and offers fault injection (delay, hang, 4xx / 5xx, drop, wrong model, patches of the reply, a restart that forgets all streams). The other lint tests of the package: `copyright` 11 tests pass, `lint_cmake` 1, `xmllint` 2, `cppcheck` 9 skipped (the tool is not in the image); `ament_uncrustify`, `ament_cpplint`, `ament_flake8` and `ament_pep257` are not installed either and did not run (the stock package had no test target and no lint test, so there is no baseline to compare with).
Repetition (revision 1): the 51 gtests ran **5 times in a row without a failure** on an idle host (about 21 s each), twice more under 16 busy loops (23 s, 51 passed each) and once under 32 busy loops (51 passed; a second 32-loop run was cut by the 110 s wrapper timeout of the command that started it, so it is inconclusive, not a failure). Timing-sensitive tests (the 150 to 400 ms deadlines) use deadlines of 400 ms or more and wait for the server instead of assuming it, after the lesson of Phase 3b.

### 4.3 Mutation check (VERIFIED, `$TTAW_HOME/tmp/p3c/laneB/mutate.py`, results in `mutations/results.jsonl`)

One deliberate defect at a time was applied to the backend sources in `aw_ws_tt`, the package was rebuilt and `test_tt_backend` run; the sources were restored (sha256 checked) after every mutation:

22 defects, 22 caught after the second look (one was missed by the first 49 tests: the node's own default of `tt.blank_unread_rows`, the config struct's default was tested but not the parameter the node declares). Mutation 7 (a different stream id for every frame) fails 19 tests.

| # | Defect applied | File | Result | Tests that failed |
| --- | --- | --- | --- | --- |
| 1 | K scaled by 5/6 | `src/tt_backend.cpp` | CAUGHT (5 failing) | `NodeTest.A1080pCameraSetIsResizedByTheNodeAndTheRequestCarriesTheRawK`, `NodeTest.TheNodesCameraInfoAndTfReachTheRequestAndLaterCameraInfosAreIgnored`, `TtBackendConfig.DefaultsAndRefusals` and 2 more |
| 2 | npy not converted to RGB (BGR sent) | `src/tt_backend.cpp` | CAUGHT (2 failing) | `TtBackendTest.NpyUploadIsLosslessAndPngToo`, `TtRequest.NpyBodyIsNumpysOwnBytesInRgbOrder` |
| 3 | camera names rotated by one slot | `src/tt_backend.cpp` | CAUGHT (4 failing) | `NodeTest.A1080pCameraSetIsResizedByTheNodeAndTheRequestCarriesTheRawK`, `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields`, `TtBackendTest.InferReturnsTheServersBoxesAndTheRequestHasTheContractShape` and 1 more |
| 4 | z not converted (centre sent as bottom) | `src/bevdet_node.cpp` | CAUGHT (3 failing) | `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields`, `TtHandOver.TheStockFunctionPublishesWhatTheServerSaid`, `TtHandOver.TheVendorBoxFieldsAreFilledAsTheStockDecoderFillsThem` |
| 5 | reset true on the first request | `src/tt_backend.cpp` | CAUGHT (4 failing) | `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields`, `TtBackendTest.AStampThatGoesBackwardsIsReportedAndResetsOnlyWhenAsked`, `TtBackendTest.InferReturnsTheServersBoxesAndTheRequestHasTheContractShape` and 1 more |
| 6 | fixed stream id (node name only) | `src/tt_backend.cpp` | CAUGHT (2 failing) | `TtBackendTest.StreamIdsAreUniquePerProcessAndPerInstance`, `TtBackendTest.WarmUpUsesItsOwnStreamAndTakesTheFirstRequestHit` |
| 7 | a different stream id per frame | `src/tt_backend.cpp` | CAUGHT (19 failing) | `NodeTest.A1080pCameraSetIsResizedByTheNodeAndTheRequestCarriesTheRawK`, `NodeTest.ADownServerLogsOneFailureLinePerSecondNotOnePerSetAndPublishesNothing`, `NodeTest.AFailedCyclePublishesNothingAndTheStreamResumes` and 16 more |
| 8 | score_threshold not forwarded (default 0.2 sent) | `src/tt_backend.cpp` | CAUGHT (2 failing) | `NodeTest.ThresholdsAndTheModelConfigGoIntoEveryRequest`, `TtRequest.ParamsAreTheNodesAndTheModelConfigsAndTheShortestFloatText` |
| 9 | calibration changes per request (cache miss) | `src/tt_backend.cpp` | CAUGHT (5 failing) | `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields`, `TtBackendTest.OneConnectionIsKeptAliveAndTheCalibrationIsTheSameInEveryRequest`, `TtBackendTest.WarmUpUsesItsOwnStreamAndTakesTheFirstRequestHit` and 2 more |
| 10 | warm-up on the production stream | `src/tt_backend.cpp` | CAUGHT (2 failing) | `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields`, `TtBackendTest.WarmUpUsesItsOwnStreamAndTakesTheFirstRequestHit` |
| 11 | class label shifted by one | `src/bevdet_node.cpp` | CAUGHT (3 failing) | `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields`, `TtHandOver.TheStockFunctionPublishesWhatTheServerSaid`, `TtHandOver.TheVendorBoxFieldsAreFilledAsTheStockDecoderFillsThem` |
| 12 | yaw sign flipped | `src/bevdet_node.cpp` | CAUGHT (3 failing) | `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields`, `TtHandOver.TheStockFunctionPublishesWhatTheServerSaid`, `TtHandOver.TheVendorBoxFieldsAreFilledAsTheStockDecoderFillsThem` |
| 13 | scale_intrinsics true | `src/tt_backend.cpp` | CAUGHT (4 failing) | `NodeTest.A1080pCameraSetIsResizedByTheNodeAndTheRequestCarriesTheRawK`, `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields`, `TtBackendTest.InferReturnsTheServersBoxesAndTheRequestHasTheContractShape` and 1 more |
| 14 | ego pose sent in the stream | `src/tt_backend.cpp` | CAUGHT (2 failing) | `TtBackendTest.InferReturnsTheServersBoxesAndTheRequestHasTheContractShape`, `TtRequest.BodyHasExactlyTheContractKeysAndTheSixCamerasInSlotOrder` |
| 15 | header stamp from the front-left image | `src/bevdet_node.cpp` | CAUGHT (2 failing) | `NodeTest.AFailedCyclePublishesNothingAndTheStreamResumes`, `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields` |
| 16 | unread rows blanked by default | `src/bevdet_node.cpp` | CAUGHT (1 failing) (first run, against the 49 gtests of that time: **NOT caught**; the two node tests `TheFramesAreSentAsTheyAreByDefault...` and `TheUnreadTopRowsAreZeroedWhenTheParameterAsksForIt` were added (51) and the mutation re-run: caught) | `NodeTest.TheFramesAreSentAsTheyAreByDefaultAndTheUnreadRowsAreBlankedOnlyOnRequest` |
| 17 | warm-up never sent | `src/bevdet_node.cpp` | CAUGHT (4 failing) | `NodeTest.AFailedCyclePublishesNothingAndTheStreamResumes`, `NodeTest.AWarmUpThatFailsIsLoggedAndTheNodeStillComesUp`, `NodeTest.SixCamerasInOneDetectedObjectsOutWithTheFrontStampAndTheStockFields` and 1 more |
| 18 | failure line not rate limited | `src/bevdet_node.cpp` | CAUGHT (1 failing) | `NodeTest.ADownServerLogsOneFailureLinePerSecondNotOnePerSetAndPublishesNothing` |
| 19 | autoware_label of the reply not cross-checked | `src/tt_backend.cpp` | CAUGHT (1 failing) | `TtReply.AReplyThatBreaksTheContractIsRefused` |
| 20 | meta.class_names not compared | `src/tt_backend.cpp` | CAUGHT (1 failing) | `TtReply.AReplyThatBreaksTheContractIsRefused` |
| 21 | node's score threshold not passed on | `src/bevdet_node.cpp` | CAUGHT (2 failing) | `NodeRefusalTest.ConfigurationThatCannotBeServedStopsTheNodeBeforeAnythingIsContacted`, `NodeTest.ThresholdsAndTheModelConfigGoIntoEveryRequest` |
| 22 | model-config params replaced by constants (max_pre_nms 500 -> 400) | `src/tt_backend.cpp` | CAUGHT (1 failing) | `TtRequest.ParamsAreTheNodesAndTheModelConfigsAndTheShortestFloatText` |


### 4.4 ABI and GPU symbols (VERIFIED, `scripts/autoware/bevdet_abi_check.sh`)

Nothing else in the image is built against this package (no other file includes `autoware/tensorrt_bevdet/` headers or names `TRTBEVDetNode`: the grep of the design, repeated by the script on the prebuilt libraries), so there is no class layout to protect. The script (a `--no-gpu` container, nothing built) checks:

- **1.** every one of the 80 symbols that the prebuilt `libautoware_tensorrt_bevdet_component.so` exports from the package's own namespace is still exported by the patched library (258 new ones, revision 2; the two inline `rclcpp::experimental::SubscriptionIntraProcessBase` constructors that the prebuilt library happens to export are not emitted by the new build: instances of another library's template, not the package's ABI);
- **2.** the `rclcpp_components` registration (`autoware::tensorrt_bevdet::TRTBEVDetNode;lib/libautoware_tensorrt_bevdet_component.so`), `launch/tensorrt_bevdet.launch.xml` and both stock YAML files are byte-identical to the prebuilt package's (md5 `1f7429b70aaf`, `c565f39ffa18`, `cff35a45f7ef`, `56b5fbe18411`); the patched package installs the same three files (library, executable, registration);
- **3.** no other library or executable under `/opt/autoware/*/lib` mentions `libautoware_tensorrt_bevdet_component` (shadowing it breaks nobody);
- **4.** `nm -C --undefined-only` of `tt_backend.cpp.o` (the whole tt backend): 144 undefined symbols (revision 2; 143 in revision 1), **none** mentions `cuda`, `CUDA`, `nvinfer`, `NvInfer`, `BEVDet::`, `bevdet_vendor`, `DoInfer` or `imageTransport` (6 are `autoware::tt_client`), no defined symbol mentions cuda; `tt_backend.hpp` and `tt_backend.cpp` include no vendor, CUDA or TensorRT header;
- **5.** the 8 CUDA / vendor symbols that the whole component library references (the vendor's `BEVDet` constructor, `DoInfer`, destructor, `convert_RGBHWC_to_BGRCHW` and four `cuda*` functions) are the same set as in the prebuilt library: the patch adds none (they are called only on the TensorRT branch).

Output of the last run: `$TTAW_HOME/tmp/p3c/laneB/abi_final.txt`: `ALL ABI CHECKS PASSED`.


## 5. Plumbing runs and the TensorRT path

### 5.1 What `bevdet_node_plumbing.sh` does

The patched node (`aw_ws_tt`, parameter file from `make_tt_bevdet_param.py`) runs in ONE container without a GPU (`run.sh --no-gpu`, `CUDA_VISIBLE_DEVICES` empty, no `/dev/nvidia*`) next to a recorder (rclpy: every field of `/bboxes`, the `debug/tt` topics, the first camera_info and the TF of each camera) while `ros2 bag play` plays the real bag
`pandaset_019_bevdet` on wall time (the 10 s lead-in of the bag lets the node initialise first). The server is a separate container on the network `ttaw`: **`stub`** = the REAL server application of the TT package (`tt_bevdet.server.app`, FastAPI + pydantic, the package's request validation, image and calibration decoders and error contract) with the package's own
`StubModel` instead of the device (`bevdet_stub_server.py`; no `--device`; code of the pinned revision mounted read-only; Python image of the YOLOX model package because the bevdet image is not pulled: Python 3.12, fastapi 0.143.3, pydantic 2.14.1, numpy 1.26.4, Pillow 12.3.0, no OpenCV, which the stub does not need for 1600 x 900 frames), or **`stdlib`**
(`test/fake_bevdet_server.py`, records every request). The stub's boxes are synthetic (up to three boxes derived from the crop and the calibration) and its device time is a sleep: **no accuracy and no timing statement comes from these runs.** Two things the `StubModel` lacks are added in `bevdet_stub_server.py` so that the stream bookkeeping can be rehearsed:
`meta.stream {id, frame, flag}` (a per-id counter, flag 0 on a reset, 4 ids, LRU) and the real reply's `meta.score_threshold` and `meta.autoware_labels`.

### 5.2 Run 1: the real server app with the StubModel (`20261122T033018Z_final3_stub`, bag `pandaset_019_bevdet`, JPEG q95, deadline 1000 ms, stub device time 35 ms)

`scripts/autoware/bevdet_node_plumbing.sh --label final3_stub`. Verdict file (`verdict.txt`, details cut to 170 characters here):

```
PASS the TT container ran to the end (exit code 0)  [exit 0]
PASS GPU hidden: no /dev/nvidia* in the TT container, CUDA_VISIBLE_DEVICES set and empty  [nvidia device nodes in the container: [] | CUDA_VISIBLE_DEVICES: [] | packag...
PASS no CUDA driver library (libcuda.so) is mapped into the running tt node process  [node pid 54: mapped libcuda.so: 0 ; mapped libcudart: 4 ; mapped libnvinfer.so: 4...
PASS node log: no ERROR, CUDA error, failed detection, client failure, Down transition or stream restart  [clean]
PASS the node reports backend tt and its server URL  [backend tt: inference on http://ttaw-p3c-fakeapp:20000, deadline 1000 ms, jpeg upload, stream /tensorrt_bevdet-17...
PASS the warm-up request was answered: 'bevdet tt: ready'  [bevdet tt: ready (warm-up 125 ms, server total 121 ms, request 189381 bytes)]
PASS six camera_info and TF came first, then the warm-up
PASS the node published one DetectedObjects per synchronised set: 15  [15 published]
PASS stamps strictly increasing, no duplicates  [first [(1557540817, 250004053)] last [(1557540824, 250823021)]]
PASS front-camera stamps of the bag's 2 Hz key frames (the output stamp is the front image's)  [steps 499.7 .. 500.3 ms]
PASS frame_id base_link on every message
PASS every message carries objects (the stub's three boxes at the node's threshold)  [45 objects]
PASS constant fields of the node's objects (one classification entry of probability 1.0, BOUNDING_BOX, has_twist, orientation_availability 0, covariances absent, footp...
PASS twist components other than linear.x and angular.z are zero (the node's formula)  [0 objects differ]
PASS the four debug/tt/* topics carry one value per frame  [{'roundtrip_ms': 15, 'server_total_ms': 15, 'request_bytes': 15, 'encode_ms': 15}]
PASS every round trip is inside the deadline  [round trip median 115 ms, max 117 ms; request 3.5 MB]
PASS output period p99 <= 600 ms at 2 Hz (an observation of this rehearsal, the draft criterion a1 of the design; the stub is not the chip)  [period median 499 ms, max...
PASS the REAL server app answered the warm-up and one request per set (16) with 200, no 4xx / 5xx  [server http://ttaw-p3c-fakeapp:20000 (stub) | POST /predict 200 lin...
PASS /info of the real app lists exactly two stream ids: the node's and its -warmup twin  [{"max_streams": 4, "ids": ["/tensorrt_bevdet-1795318225558-54-warmup", "/ten...
PASS negative control: the stock node with the DEFAULT backend fails on CUDA in the --no-gpu container  [[autoware_tensorrt_bevdet_node-1] GPUassert: CUDA driver versi...
PASS negative control: it published nothing
PASS all seven TensorRT runs (patched x2, stock x2, stock with a short and with a long parameter-file path, patched with the stock path) are good runs of 15 outputs; 2...
PASS the patched run used the node of aw_ws_tt, the stock run the prebuilt node of the image  [package prefix: /ws/install/autoware_tensorrt_bevdet | package prefix: /...
PASS the patched node with the stock parameters runs the TensorRT path (no tt line, 'Successfully created bevdet!')  [Using precision mode: fp16]
PASS stamps and frame_id of the 15 messages are identical in all seven runs
PASS enough regular TensorRT runs to compare (anomalous starts excluded: none)  [7 regular of 7 runs; an anomalous start is a non-empty run whose object sets agree wit...
PASS TENSORRT PATH UNCHANGED: the worst frame of any patched-vs-stock pair agrees (object-set overlap) at least as well as the worst frame of two runs of the SAME node...
PASS the TensorRT node's offered QoS on /bboxes is unchanged by the patch  [[('Reliability', 'RELIABLE'), ('History (Depth)', 'KEEP_LAST (1)'), ('Durability', 'VOLATIL...
PASS FORMAT: the tt node offers the same QoS on /bboxes as the TensorRT node  [tt [('Reliability', 'RELIABLE'), ('History (Depth)', 'KEEP_LAST (1)'), ('Durability', 'V...
PASS FORMAT: every constant field of the tt objects is the TensorRT node's (set of constants identical)  [{(1, 1.0, 0, True, 0, False, False, True, True, 0)}]
PASS FORMAT: the tt message has exactly the fields of the TensorRT message
ALL 31 CHECKS PASSED
other ttaw-aw-* containers running at start: ttaw-aw-viz
```

What the TT part of it says (VERIFIED): the patched node starts in a container with **no `/dev/nvidia*`** and `CUDA_VISIBLE_DEVICES` empty, takes the six camera_info and the TF of the real bag, builds the backend, sends the warm-up request to `<id>-warmup`, logs `bevdet tt: ready`, and then publishes one `DetectedObjects` for each of the 15 synchronised sets (the bag has 16 key frames: the stock synchroniser emits a set when the next one arrives, so the
16th never reaches the callback); the real server app (FastAPI, pydantic, the package's decoders) answered 16 requests with 200 and no 4xx / 5xx; `/info` of the real app lists exactly two stream ids; the stamps are the 2 Hz front-camera stamps of the bag; `libcuda.so` is not mapped into the node process (`libcudart` and `libnvinfer` are: the component library links them, they are loaded and never called under `tt`).
The negative control (the stock node, default backend, stock parameter file, the same kind of container) dies in the vendor constructor with `GPUassert: CUDA driver version is insufficient for CUDA runtime version .../postprocess.cu 106` and publishes nothing, so the TT run did not pass for lack of a CUDA call. Round trips of the rehearsal (median about 110 ms with the 35 ms sleep of the stub, 3.5 MB per request) are **the host stages of the stub plus a sleep**, not a statement about the chip.

### 5.3 Run 2: the standard-library fake, which records every request (`20261122T033533Z_final3_stdlib`)

`scripts/autoware/bevdet_node_plumbing.sh --label final3_stdlib --server stdlib --no-trt-check`:

```
PASS the TT container ran to the end (exit code 0)  [exit 0]
PASS GPU hidden: no /dev/nvidia* in the TT container, CUDA_VISIBLE_DEVICES set and empty  [nvidia device nodes in the container: [] | CUDA_VISIBLE_DEVICES: [] | packag...
PASS no CUDA driver library (libcuda.so) is mapped into the running tt node process  [node pid 54: mapped libcuda.so: 0 ; mapped libcudart: 4 ; mapped libnvinfer.so: 4...
PASS node log: no ERROR, CUDA error, failed detection, client failure, Down transition or stream restart  [clean]
PASS the node reports backend tt and its server URL  [backend tt: inference on http://ttaw-p3c-fakeapp:20000, deadline 1000 ms, jpeg upload, stream /tensorrt_bevdet-17...
PASS the warm-up request was answered: 'bevdet tt: ready'  [bevdet tt: ready (warm-up 37 ms, server total 36 ms, request 189381 bytes)]
PASS six camera_info and TF came first, then the warm-up
PASS the node published one DetectedObjects per synchronised set: 15  [15 published]
PASS stamps strictly increasing, no duplicates  [first [(1557540817, 250004053)] last [(1557540824, 250823021)]]
PASS front-camera stamps of the bag's 2 Hz key frames (the output stamp is the front image's)  [steps 499.7 .. 500.3 ms]
PASS frame_id base_link on every message
PASS every message carries objects (the stub's three boxes at the node's threshold)  [45 objects]
PASS constant fields of the node's objects (one classification entry of probability 1.0, BOUNDING_BOX, has_twist, orientation_availability 0, covariances absent, footp...
PASS twist components other than linear.x and angular.z are zero (the node's formula)  [0 objects differ]
PASS the four debug/tt/* topics carry one value per frame  [{'roundtrip_ms': 15, 'server_total_ms': 15, 'request_bytes': 15, 'encode_ms': 15}]
PASS every round trip is inside the deadline  [round trip median 50 ms, max 52 ms; request 3.5 MB]
PASS output period p99 <= 600 ms at 2 Hz (an observation of this rehearsal, the draft criterion a1 of the design; the stub is not the chip)  [period median 500 ms, max...
PASS the fake received the warm-up and one request per set (16)  [predict_count 16]
PASS the warm-up went to <id>-warmup, every set to ONE stream id  [/tensorrt_bevdet-1795318540373-54-warmup / /tensorrt_bevdet-1795318540373-54]
PASS no reset and no ego pose in any request
PASS scale_intrinsics false in every request
PASS every image of every request is 1600x900 and in the configured format
PASS the calibration object is identical in every request (the server's cache key is stable)
PASS K on the wire is CameraInfo.k of the bag, bit for bit as float32, for all six cameras  [6 of 6]
PASS T_ref_from_camera on the wire is the TF base_link <- camera of the bag (translation and rotation_wxyz, within 2e-6)  [6 of 6]
PASS the six cameras go in the node's slot order  [CAM_FRONT_LEFT, CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK_LEFT, CAM_BACK, CAM_BACK_RIGHT]
PASS negative control: the stock node with the DEFAULT backend fails on CUDA in the --no-gpu container  [[autoware_tensorrt_bevdet_node-1] GPUassert: CUDA driver versi...
PASS negative control: it published nothing
ALL 28 CHECKS PASSED
other ttaw-aw-* containers running at start: ttaw-aw-viz
```

The three checks that only this run can make: **K on the wire is `CameraInfo.k` of the bag bit for bit as float32 and `T_ref_from_camera` is the TF `base_link <- camera` of the bag, for all six cameras** (the recorder subscribes to the same topics as the node), every image is 1600 x 900, the six cameras go in the node's slot order, and the warm-up and the 15 sets use two stream ids that differ by `-warmup`, with no reset and no ego pose.


### 5.4 The TensorRT path is unchanged (VERIFIED on the GPU, with the limits stated)

**Claim:** with the stock parameter file (no `backend` key) the patched node behaves as the stock node of the image on the TensorRT engine, within the run-to-run variation that the stock node itself has. **Not claimed:** bit-identical messages (the stock node does not have that property).

**The source.** `git diff -U0 -w` of `src/bevdet_node.cpp` removes exactly one line, `std::vector<Box> ego_boxes;`, which moves into the new `else` branch together with the four statements that were already there (`imageTransport`, the `imgs_dev` assignment, `float inference_duration`, `bevdet_->DoInfer`): the TensorRT branch of `callback()` is the same code in the same order; `initModel()` returns early under `tt` before the first stock statement; the constructor declares one more parameter. (VERIFIED: the diff.)

**What ran** (`bevdet_node_plumbing.sh`, section 4 of its header; `20261122T033018Z_final3_stub`, GPU, the existing fp16 engine `$AUTOWARE_DATA/ml_models/tensorrt_bevdet/bevdet_one_lt_d.engine_fp16.engine`, never rebuilt, bag `pandaset_019_bevdet`, 15 outputs expected): the patched node (`aw_ws_tt`) with the stock parameter file and the stock prebuilt node of the image (an empty workspace, so `/opt/autoware`'s node runs) twice each, the stock node with copies of the parameter file under a short and a long path, and the patched node started with the stock node's path. Each start is a new container. The guard of D1 is applied and counted: a start whose output is empty after frame 0, or that does not give 15 outputs, is discarded and restarted (`retries.txt`).

**Result of that run (VERIFIED, 31 checks of the run passed; the TensorRT ones are):** all seven runs gave 15 outputs with identical stamps and `frame_id`; the object counts of the 15 frames are 182, 172, 122, 165, 203, 169, 166, 242, 204, 224 (225 in two runs), 143, 133, 125, 100, 163; the worst frame of any patched-vs-stock pair has object-set overlap 0.9911 (one object of 225), exactly the worst frame of two stock runs (0.9911, at most 1 frame of 15 differs) and of two patched runs (0.9911); the offered QoS of `/bboxes` is reliable, volatile, keep last 1 for the stock node, the patched node and the tt node; every constant field of the objects is the same set of constants and the message has the same fields (FORMAT).

**What the data of this task show about the TensorRT path in general** (29 good runs pooled over the plumbing runs of this task: 16 stock, 13 patched; VERIFIED, `$TTAW_HOME/logs/phase3c/plumbing/*`):

| Finding | Numbers |
| --- | --- |
| The stock defect (uninitialised ego pose) | the guard discarded **13 stock starts** (empty after frame 0) next to 16 good ones, and 4 patched starts next to 13 good ones (the patched node has the same defect: the same source; 5 more patched starts were cold-JIT starts with 11 outputs, below). About 37 % of all starts (17 of 46 without the cold ones) were empty. |
| The TensorRT path is not deterministic | among the 28 regular runs two frames (4 and 9) have two states each: stock 14 / 2 runs in the two states of frame 4 and 12 / 4 in frame 9, patched 9 / 3 and 7 / 5. The differences are objects near the 0.2 threshold and which of several near-identical boxes wins the NMS (one object of one frame); the order of equal fp16 scores also differs between starts (an exact comparison of the published order of two runs fails in most frames). The same stock binary gives 224 or 225 objects in frame 9 under nothing but a different parameter-file path length |
| Anomalous starts exist that the guard cannot see | 1 of the 29 good runs (a patched run) is non-empty but different in 14 of 15 frames (frame 0 is the same; from frame 1 on, where the history enters, some frames share no object at all with the other runs): the uninitialised ego pose in another state (INFERENCE). A harness that wants a clean TensorRT baseline needs a comparison of several starts (criterion c8 of the design), not only the guard of D1 |
| Cold JIT | the vendor library carries only sm_52 code; in a fresh container the first frame costs about 2 s of driver PTX JIT and the 2 Hz stream then loses sets: **11 of 15** published in the first 5 starts of this task (counts `[182, 170, 167, 243, ...]`, `not 15 outputs`). With a persistent `CUDA_CACHE_PATH` (and `CUDA_CACHE_MAXSIZE=4294967296`) every start gives 15. The plumbing script fills the cache once and says so |
| `MALLOC_MMAP_THRESHOLD_=1` | an experiment, not used in any check: with this variable (every allocation fresh from the kernel) **6 of 6 starts were non-empty** (stock 3, patched 3), against 17 empty of 46 without it; nondeterminism stayed (stock 225 vs 224 in frame 9) and the one anomalous run above was among them. INFERENCE: the empty starts depend on heap garbage; not a recommended change to the baseline (D1 keeps the stock node as deployed) |

**How the check got its form (disclosure).** The first version of the check demanded identical messages from the patched and the stock node: it failed (13 of 15 messages differed: ties reordered, one object). The second demanded that the patched-vs-stock difference not exceed the difference between two runs of the same node, counted in frames and objects: it failed on a sample of 2 + 2 runs by one object, while the stock runs differed among themselves by the same one object in other pairs. The final criterion (above and in the script header: object-set overlap of the worst frame, anomalous starts set aside, tolerance 0.02) was written **after** that data had been seen; it is a rehearsal check of this task, not a pre-registered criterion, and with 7 runs per check it has little power. The 29-run pool is the better evidence: in every class of pair (stock-stock 120 pairs, patched-patched 66, patched-stock 192) the worst frame agrees at 0.9911 and at most 2 of 15 frames differ.


### 5.5 The server side of the unread rows, the error contract and the stream counter (VERIFIED against the real app with the StubModel, `s3_check.out`)

Run with `bevdet_stub_server.py` in a Python container next to the server (`$TTAW_HOME/tmp/p3c/laneB/s3_check.py`, output `s3_check.out`), PNG requests of six random 1600 x 900 images:

```
original: 200 [('car', [12.757, 0.0, 0.0]), ('truck', [12.743, 0.0, 0.0]), ('construction_vehicle', [12.74, 0.0, 0.0])]
rows [0, 316) zeroed: status 200, detections identical to the original: True
rows [0, 400) zeroed: status 200, detections identical to the original: False
rows [0, 600) zeroed: status 200, detections identical to the original: False
package preprocess: crop_u8 equal with rows [0, 316) zeroed: True
package preprocess: crop_u8 equal with rows [0, 317) zeroed: True
package preprocess: crop_u8 equal with rows [0, 318) zeroed: True
package preprocess: crop_u8 equal with rows [0, 400) zeroed: False
tiny focal length (frustum beyond the BEVPool capacities): 200 None
camera given twice: 400 duplicate camera names in images[]
unknown stream field: 422 [{'type': 'extra_forbidden', 'loc': ['body', 'stream', 'bogus'], 'msg': 'Extra inputs are not permit
score_threshold 7: 400 parameter 'score_threshold'=7.0 is outside [0.0, 1.0]
a camera without extrinsics: 400 camera 'CAM_BACK' needs 'intrinsics' and 'T_ref_from_camera' (inline or in calibration)
stream s4-count request 0 -> frame 0 flag 1
stream s4-count request 1 -> frame 1 flag 1
stream s4-count request 2 -> frame 2 flag 1
reset request -> {'id': 's4-count', 'frame': 3, 'flag': 0}
```

- **Unread rows (design 4.1.1, tail-fix option).** Rows `[0, 316)` zeroed give the **identical reply** of the real server app (the stub's boxes depend on the crop), rows `[0, 400)` or more do not, and the package's own `prepare_images` gives a bit-identical `crop_u8` up to row 318 and a different one at 400: the option is exact for this server's preprocessing (`sampling: nearest`, `crop [140, 0]`, `resize_radio 0.44`) and the margin of two rows is real. It is off by default (D3).
- **Error contract.** Duplicate camera 400 with its text, unknown stream field 422 with the pydantic list, `score_threshold` 7 400, a camera without extrinsics 400: the texts reach the node through `autoware_tt_client` (`client_4xx: ...`, tested against the fake). **A calibration beyond the BEVPool capacities is NOT refused by the stub** (status 200 above): that check lives in the real model's `_prepare`, which the StubModel does not run; so the 400 of `SERVING.md` 3.4 is REPORTED, not observed.
- **Stream counter.** The stub's counter (a mirror of the real model's `TemporalState`, not the device) gives frames 0, 1, 2 for one id, flag 1, and flag 0 on a reset request; the node's stream bookkeeping is tested against it and against the fake.


## 6. Changed lines

`docs/phase3/bevdet-backend-diff.md` (generated by `scripts/autoware/count_backend_diff_bevdet.sh`, two routes that must agree): H = **1426 raw / 1233 code** lines of production code in six files (`tt_backend.{hpp,cpp}` 1181 raw, the node edits 245 raw of which 5 are removed lines: the four statements of the TensorRT branch that moved into the `else` and a declaration), tests T 3699 raw, glue 1361 raw, `autoware_tt_client` 0 (revision 2 after the review of section 8; revision 1 was H 1326 / 1153, T 3388, glue 1351; the glue base of the count script is now the commit `1939d2e`, F9). The design estimated H at 600 to 750 lines from the YOLOX patch (INFERENCE); it came out about 2 times that because the six-frame request writer with the frozen calibration, the stream bookkeeping, the model-config reader, the second client and the warm-up and a longer reply contract are part of this adapter and have no counterpart in the one-image YOLOX adapter. **The package has no TensorRT or CUDA code of its own** (B1: 856 lines of ROS glue, all kept); the TensorRT/CUDA implementation is the vendor library `bevdet_vendor` 0.2.1 (V: 4677 lines in `src/` + `include/`, 1767 of them in the five engine and kernel files), kept and not called under `tt`: the booth sentence needs that qualifier.

## 7. Not run, not claimed, open items

1. **No BEVDet server, no chip, no real image.** Everything about the real server is from its source at `f9463c44` (REPORTED: the image `tt-model/bevdet-p150:ab6668853281` is not pulled, so its `code/` digest `434224b18fba83a3` was not compared with the head). The real model's own checks (the BEVPool capacities, the device ring, the first-request cost of 0.2 to 1.6 s, the 0.5 s after a start) were not exercised; the first real request, the deadline rule of the design (300 ms at 2 Hz: idle p99 <= 200 ms, loaded p99 <= 250 ms) and every timing of the server are for the chip window.
2. **The stub and the fake are not the model.** Reply content is synthetic; the stub's stream counter is a mirror written here; the Python environment of the stub is the one of the YOLOX model image (Python 3.12, no OpenCV) because the bevdet image is not pulled. The real image has OpenCV, which the server uses for images that are not 1600 x 900 (the node always sends 1600 x 900, so that path is not used).
3. **JPEG is lossy and its effect on the detections is not measured** (design R8: 56 % of the samples the network reads change at q95, mean 0.86 / 255); the lossless transports are implemented and tested, the `.npy` body is 25.9 MB raw (34.6 MB base64) per request, whose upload through the client and the server's decode (about 300 ms in Python, design 4.1) are chip-window facts. The 3000 ms deadline of the lossless pass and the 0.2x replay rate are the lead's decision D3; nothing here checks that a real server keeps up.
4. **The deadline is a parameter with a default that follows the design's draft rule**, not a measured value (and the reviewer's reading of the server card makes the draft look too short, section 8 F1). The warm-up deadline (10 s) is absorbed by the node before the first frame; a failed warm-up does not stop the node.
5. **TensorRT path (5.4).** The comparison is an agreement statistic over 7 good runs of one bag and one engine, the criterion was fixed after the data had been seen (a first version demanded identical messages and failed: the TensorRT path is not deterministic), and 1 of 29 good runs is a non-empty run that is different in every frame after the first. It shows no systematic difference between the patched and the stock node; it cannot show bit-identity, because the stock node does not have it.
6. **The integrated launch is not covered.** `camera_bev_detector.launch.xml` of `autoware_perception_launch` does not forward `param_file` (design Q11), so an integrated Autoware run with `backend: tt` needs a launch edit in that pinned package or defaults in the node's code; the standalone launch (used here) works. Not needed for the module comparison.
7. **The tests do not run the GPU-gated stock tests** (there are none in this package) and the lint tools of Autoware's CI that are not in the image did not run (4.2).
8. **Shutdown.** The plumbing stops the node with SIGTERM through `ros2 launch` (exit 143). Whether the tt node leaves cleanly on SIGINT in an interactive launch was not examined; the stock node aborts with `free(): invalid pointer` on SIGINT (`bevdet-baseline.md`), and `delete imgs_dev_` is a `delete nullptr` under `tt`.
9. **Open items from the design that this build does not close:** Q7 (ego-pose mode, informational pass: not implemented), Q10 (which revision of `changh95/bevdet-p150` to pin and `install_tt_tooling.sh`: not touched, not in this lane), Q13 (`autoware_internal_debug_msgs` was taken, as in YOLOX), Q14 (unique stream id per process: implemented).

## 8. Review corrections (the fix pass F1 after the independent review R1; patch revision 2)

Written 2026-11-22. The reviewer R1 read the patch (revision 1, sha256 `3222b24aac25...`) against the real server code, ran it end to end chip-free against the real server app with the fp32 CPU reference model (15/15 outputs, boxes equal to the TensorRT fp32 engine at float noise: recall 0.9978, precision 0.9958 on bag 019) and reported no blocker and no wire-contract defect, 1 major, 8 minor and 3 nit findings (reviewer's numbers: REPORTED here, they come from the review, not from a run of this pass). Each finding was checked by this pass first (by reading the code, by the card at `$TTAW_HOME/tmp/p3c/r1/SERVING.md`, or by a test). Tags as above.

**Method.** Sources changed in `aw_ws_tt`, tests added, `build_bevdet_node.sh --tests` (VERIFIED: three runs in a row, 63 gtests, 0 failures), then **ten mutations** of the fixed sources (`$TTAW_HOME/tmp/p3c/f1/mutate.py`, `mutations.log`): each re-introduces one defect, rebuilds and runs all 63 gtests; each one is caught by the test(s) named below and by nothing else (VERIFIED, `mutations.log`; the first run of the mutations M6 to M10 had a stale object file of M5 because the restored sources carried old modification times; the run was repeated with fresh times, the stale run is kept as `mutations_run1_stale_mtime.log`, and the table below is the clean one). Then the patch was regenerated (`overlay_sync.sh export --module bevdet`; `export` of the other three modules: `patch unchanged`, sha256 prefixes `f8ba72a367b0`, `06a8a260e31e`, `95cd185c4f40`), applied with `git apply` on the pristine pinned tree after 0001 to 0003 (all four together: 56 files, +14110 -33; 0004 alone 14 files, +5120 -5, VERIFIED), and the fresh scratch workspace of 4.1 rebuilt from it (140 tests, 0 failures, the 46 client gtests among them). `bevdet_abi_check.sh`: ALL ABI CHECKS PASSED. `bevdet_node_plumbing.sh --server stub --no-trt-check` (`20261122T041936Z_f1_stub`): ALL 21 CHECKS PASSED; `--server stdlib` (`20261122T042031Z_f1_stdlib`): ALL 26 CHECKS PASSED (K and TF on the wire bit for bit, slot order); `test_make_tt_bevdet_param.py`: 26 checks passed. **Not re-run:** the GPU check of 5.4 (the TensorRT branch of `callback()` and the stock constructor path are textually unchanged by this pass: the node diff between revision 1 and 2 touches only the `tt` block of the constructor, `initTtBackend` and the `if (use_tt_)` branch of `callback()`; REPORTED by the diff, not by a GPU run), and nothing with a chip or a real server.

| # | Finding (reviewer's severity) | Checked | Decision and change | Test that fails without it (mutation) |
| --- | --- | --- | --- | --- |
| F1 | 300 ms default deadline looks too short (major) | CONFIRMED as a risk: the card's own sample reports `model_call` 180.6 ms (`device` 101.4, `preprocess` 60.6), `total` 584.6 ms and a smoke `rtt_ms` 769 (VERIFIED in the card copy); the design's 31 to 34 ms (`bevdet-design.md` 5.2, the card's "Python `model()` call" of another table) does not agree with it (INFERENCE: probably a different measurement, not resolved here). The rule of the design (idle p99 <= 200 ms keeps 300) will then probably fail. Not a code bug. | **Default NOT changed** (the lead's decision D3 keeps the draft rule; the number is for the chip window to measure). Changed: the node's start line now says `deadline 300 ms (the draft default, not measured: set tt.request_timeout_ms after the idle round-trip measurement ...)` when the parameter is not set (detected from the parameter overrides); `make_tt_bevdet_param.py` prints a NOTE when `--timeout-ms` is left out; README and section 3 say it. **Rule for the chip window: every param file passes `--timeout-ms` explicitly; the first run starts at the cap (455 ms at 2 Hz) or at the value the contract check C10 supports, and the value is recorded; "300 ms" is never reported as the deployment configuration before that measurement.** | `NodeTest.TheStartLineSaysWhenTheDeadlineIsTheUnmeasuredDefault` (M6); `TheStartLineOfAnExplicitDeadlineHasNoDefaultNote`; the script test of the NOTE |
| F2 | `blank_unread_rows` with jpeg blanks 316 rows, not exact (minor) | CONFIRMED by the card's own transport facts and by a new test with a noise picture: a JPEG block is 8 x 8 (luma) and the 4:2:0 chroma MCU 16 x 16, so a blank that ends at row 316 leaks into rows 318 and 319, which the network reads; the reviewer's PIL repro (2 of 256 read rows change at 316, none at 304) is REPORTED. | `tt_effective_unread_rows(config)`: jpeg rounds the blank down to a multiple of 16 (316 -> 304); png and npy stay exact at 316. Comments, README and section 3 corrected. Default (no blanking) unchanged. | `TtRequest.AJpegBlanksWholeSixteenRowBlocksSoThatTheRowsTheNetworkReadsStayExact` (M1) |
| F3 | a failed warm-up is never retried (minor) | CONFIRMED by reading: `warm_up()` was called once, a failure only logged | `TtBackend` remembers a failed warm-up and `infer()` repeats it (twin stream, the warm-up client's own deadline and backoff) before any real frame is sent; while it fails, the frame is reported as `detection failed: tt: no frame is sent before the warm-up has succeeded (...)` through the rate-limited failure line; on success the node logs `bevdet tt: ready (late warm-up ...)`. A backend that never called `warm_up()` is unaffected (the unit tests that do not warm up keep working). Cost, stated: while the warm-up keeps failing, an `infer()` call can block up to the warm-up client's probe time (at most about 1.5 s) once per its backoff (0.2 to 2 s), and no real frame leaves the node. | `TtBackendTest.AWarmUpThatFailedIsRepeatedBeforeTheFirstRealFrameIsSent`, `NodeTest.AWarmUpThatFailsIsLoggedAndTheNodeStillComesUp` (extended: late ready line, two streams) (M2, M10); `ABackendThatNeverWarmedUpSendsItsFirstRealFrameAsBefore` (control) |
| F4 | request encoded although the client answers Backoff (minor) | CONFIRMED by reading: `build_tt_request` ran before `predict` | `infer()` reads `client_->status()` first (drain guard or Down with the backoff pending) and returns the same `backoff: ...` text without encoding. | `TtBackendTest.ABlockedClientDoesNotEncodeTheFrame` (M3): frames that cannot be encoded are answered with the client's backoff, not the encoder's complaint |
| F5 | one implausible box fails the whole set, "counts toward the Down gate" (minor) | The first half CONFIRMED. **The second half is WRONG** and is rejected: the Down gate counts failed CALLS of the client; a reply that the node refuses after a successful call is not seen by the client (VERIFIED by a new test: five refused replies in a row leave the client Up with 0 consecutive failures). | Plausibility bounds (size outside (0, 100] m, centre beyond 200 / 200 / 50 m, a velocity component beyond 100 m/s) now DROP the offending box (counted in `dropped_boxes`, first one named), the other boxes are used, and a rate-limited WARN line `bevdet tt: N implausible box(es) left out of this set ...` says so; a non-empty reply in which EVERY box is implausible is refused (a systematically wrong server must not look like an empty scene). Everything else (shape, types, labels, meta, yaw range, twist consistency) is still refused as a whole. A dropped box is not held to the twist check. The six refusal cases of the old table moved to the new drop test. | `TtReply.AnImplausibleBoxIsLeftOutNotTheFrame`, `TtBackendTest.ImplausibleBoxesCostTheBoxNotTheFrameAndNeverTheDownGate`, `NodeTest.OneImplausibleBoxIsLeftOutOfTheSetAndTheRestIsPublished` (M5) |
| F6 | `new_stream_after_failure`: a frame that fails while building the request keeps bumping the generation (minor) | CONFIRMED by reading (the bump was at the top of `infer()` and the build error set the failure flag again) | The new stream id is committed only after the request has been built; a build error neither starts a generation nor sets the failure flag; a `Backoff` answer is not a failure of a sent request. | `TtBackendTest.AFrameThatCannotBeEncodedDoesNotStartAStreamGeneration` (M4: the old order moves the stream on for frames that were never sent) |
| F7 | untested: stamp-regression boundary, warm-up frame content (minor) | CONFIRMED (mutations M8 and M9 passed all 51 gtests of revision 1, as the reviewer found) | Two tests added | `TtBackendTest.AnEqualStampIsNotARegression` (M8), `TtBackendTest.TheWarmUpFramesAreBlack` (M9: frames of ones; the fake records the crc32 of the decoded `.npy` pixels) |
| F8 | "GPU-free" is true for the device only (minor) | CONFIRMED: this page's plumbing check 2 itself lists `mapped libcudart: 4 ; mapped libnvinfer.so: 4` (revision 1 output above); the reviewer's `readelf` result is REPORTED | Documentation: README, section 1.1 and the deployment notes say that the CUDA and TensorRT user-space libraries (`libcudart.so.12`, `libbevdet_vendor.so` -> `libnvinfer.so.10`, `libnvonnxparser.so.10`) must be installed even for `backend: tt`; a CPU-only base image (Phase 6) needs them or a build that leaves the vendor code out. No code change. | none (documentation) |
| F9 | `count_backend_diff_bevdet.sh --base` defaults to `HEAD`, which now holds the Phase 3c work (minor) | CONFIRMED by the reviewer's run (REPORTED); the fix reproduces the committed table (VERIFIED: G2 629 raw as in the committed page; G1 differs only by the lines this pass added to its files) | Default base `1939d2e` (the Phase 3c recon commit, the last before the glue); the script now FAILS when a named glue file does not exist or has no diff against the base. `bevdet-backend-diff.md` regenerated. | none (a script; ran it) |
| F10 | direct dependencies missing from `package.xml` (nit) | CONFIRMED by reading the includes | Added `libexpected-dev`, `nlohmann-json-dev`, `yaml-cpp` (depend) and `ament_cmake_gtest`, `ament_index_cpp`, `python3`, `rcutils`, `tf2`, `tf2_ros` (test_depend); `message_filters`, Eigen and similar stock-package omissions are not ours and were left. The package builds and `xmllint` accepts the file (VERIFIED). rosdep resolution of the keys was not run. | none |
| F11 | refusals call `rclcpp::shutdown()`; a YAML double for an integer parameter throws (nit) | CONFIRMED by reading | The `tt.*` declarations are wrapped: a wrong type or value is a clean refusal (`backend tt: a tt.* parameter has the wrong type or value: ...`), not an exception out of the constructor. The standalone-only assumption of `rclcpp::shutdown()` is documented in the README (same pattern as the other backends, not changed). | `NodeRefusalTest.ConfigurationThatCannotBeServedStopsTheNodeBeforeAnythingIsContacted` (two new cases: a YAML double deadline, a string for a bool) (M7) |
| F12 | `data_params.cams` is checked as a set, not an order (nit) | CONFIRMED correct as built (names travel with their image and calibration slot) | None, as the reviewer said; documented here so nobody turns it into a stricter refusal. | none |

Not changed on purpose (not findings): the 300 ms default value (F1, above), whole-reply refusal for structural contract breaks, the opt-in nature of `tt.new_stream_after_failure` and `tt.reset_on_stamp_regression`. Open and not touched: the reviewer's list of things that only the chip window can show (bf16 activations on the device, the real server's timing, the stock TensorRT path on the GPU after this pass).

The 12 new gtests: `TtRequest` +1 (F2), `TtReply` +1 (F5; the old refusal table lost six entries to it), `TtBackendTest` +7 (F3 x2, F7 x2, F4, F6, F5), `NodeTest` +3 (F1 x2, F5); two existing tests extended (`NodeTest.AWarmUpThatFails...` for F3, `NodeRefusalTest...` for F11).

## 9. Pre-registration

Written 2026-11-22 by task M of the Phase 3c workflow, **before any TT BEVDet output exists** (no chip run, no server output; the chip, port 20000, `tt-smi` and every TT server container were not touched). The full text is `docs/phase3/bevdet-criteria.md`; the code is `scripts/autoware/phase3c_report.py` (criteria and report), `phase3c_matrix.sh` (orchestrator: `--dry-run`, `--resume`, preflight with pins, frozen copy, deviation log), `phase3c_pins.sh` (generated pins), `ref_bevdet_bf16.py` (the floor proxy) and `test_phase3c_report.py` (21 tests; the report's own selftest has 94 checks). The pre-registration was **corrected after an independent review** (`bevdet-criteria-critique.md`; every finding answered in `bevdet-criteria.md` section 14, REVISION 2). Criteria are **OURS**; the PLAN has no numeric target for Phase 3.

**Frozen.** REVISION 2, 2026-11-22 (REVISION 1 was never committed: CRIT `138e40dcafc0e768`, FROZEN LOGIC `8e983fb018d9f971`). `phase3c_report.py --crit-hash`: CRIT block sha256 prefix `8c170a94b1d7d8b1`, FROZEN LOGIC block `af3bae518a6a8e65` (both checked by the report and by the matrix preflight; a change of a number OR of a formula changes a hash). The lead commits the report, the matrix, the pins, the test file, `bevdet-criteria.md`, this file **and the whole measurement chain** (`phase3c_report.py --print-files`: the comparison tool, the reference scripts, `make_tt_bevdet_param.py`, the replay harness, the recorder, the guard, the contract check, `p3c_common.sh`, `p3_common.sh`, `ttserve.sh`, patch `0004`; `make_tt_bevdet_param.py` and the patch are modified and uncommitted at the time of writing) **before the chip window**, after regenerating the pins (`phase3c_matrix.sh --print-pins > scripts/autoware/phase3c_pins.sh`: 21 files are pinned by sha256), and tags the commit `p3c-freeze`; the matrix preflight refuses a real window while any of them is uncommitted or differs from its pin.

**The criteria in one table** (cells `p019` and `p090`, both gated; card rule at 0.5 m, band >= 0.2, same class, both nodes at score threshold 0.1; m = 0.02; F = the floor pair; exit = worst of all, FAIL > INCOMPLETE > UNDETERMINED > PASS):

| # | Criterion | Pass |
| --- | --- | --- |
| a1 / a3 / a4 | JPEG pass at 2 Hz (both JPEG runs; a missing repeat is INCOMPLETE): output period p99; outputs B32 publishes and TT does not; mean rate | <= 600 ms; 0; >= max(0.95 x B32's rate, 1.9 Hz) |
| a2 | no `detection failed:`, `no reply within`, `-> Down`, `probation request failed`, `bevdet tt: stream restart` / `warm-up failed` / `stream:` / `N implausible box(es) left out` line in any TT node log | 0 |
| b | strict format identity of TT lossless and TT JPEG against B32 (type, `base_link`, front stamp, QoS, field population, value sets) | identical, except `twist populated` of matched pairs (the reply rounds velocity to 1 mm/s): <= B32's own share of boxes below half that resolution (0.0005 m/s) + 0.05 |
| c0 | instrument sanity: fp32 reference and every B32 repeat pair against B32 | >= 0.99 (else UNDETERMINED, and then b, c1..c6, j1..j3 are UNDETERMINED too) |
| c1 / c2 | recall / precision of TT lossless (`npy`, 0.2x, 3000 ms) against **B32**; F = the **bf16 CPU proxy** against B32, **frozen numbers** (the in-session proxy run is a drift check) | >= max(0.85, F - m) |
| c3 | score error p95 | <= min(0.05, F + m) |
| c4 / c5 / c6 | BEV centre error p95; yaw error p95 and relative size error p95; class agreement | <= F + 0.05 m; <= F + 2 deg and <= F + 0.03; >= max(0.95, F - m) |
| c9 | TT lossless against the fp32 CPU reference (F = bf16 proxy against the reference) | recall, precision >= max(0.85, F - m), score p95 <= min(0.05, F + m) |
| c10 | the lossless repeat is bit-identical (published order, 15 of 15 frames) | identical |
| j1 / j2 / j3 | TT JPEG q95 against B32; F = the bf16 proxy on JPEG q95 pixels against B32 | >= max(0.70, F - m) (both), score p95 <= min(0.10, F + m) |
| d | GPU hidden in every TT run and in the TT server container (no `/dev/nvidia*`, `CUDA_VISIBLE_DEVICES` empty, no CUDA error, no compute pid of the container among the host samples; the server container's devices and pids are checked too) | PASS |
| e | run completeness: every run ok, 15 outputs, ready line, no dead node; every comparison paired all 15 outputs; B32 median >= 2 objects per frame | PASS |
| k | contract check, the first client of the real server: 0 FAIL | 0 FAIL |

Reported, not gated: the fp32-class tier, **B16** (the as-deployed fp16 engine, with its own floor: the reference against B16 reads 0.249 / 0.215 on 019 and 0.129 / 0.153 on 090 because of two plugin defects of the fp16 engine, not because of precision), 1.0 m, strict and single-greedy readings, TT against the other B32 variants, the JPEG repeat, the JPEG effect on the chip against the same effect on the proxy (an ideal implementation loses 8 to 17 percent of the boxes >= 0.2 at 0.5 m to a q95 JPEG: a limitation of the deployment transport, not a verdict on the chip), first-8 versus later outputs, timing.

**What had been seen before freezing**: the TensorRT fp16 and fp32 runs on both bags, the fp16-versus-fp32 gap and its cause, the fp32 CPU reference (0.999 / 0.996 against B32), its chip-free JPEG sensitivity, the B32 repeats (1.0000), and a whole-network bfloat16 CPU emulation of the reference (0.969 / 0.917 against B32). **No TT output of any kind.** Two choices depended on that data and depart from the lead's guidance and the 3b template (reasons and the way back in `bevdet-criteria.md` 3 and 11): the **floor is the bf16 proxy, not the fp32 reference** (an ideal bf16 implementation fails the fp32 floor of 0.979 on both bags, so that criterion would pre-register a FAIL for correct hardware; the fp32-class tier is printed instead), and the **absolute minima are 0.85 / 0.70, not 0.95** (they bind on no floor seen). The baseline is B32 (lead decision D1'). Nothing was tuned to a TT result because none exists.

**Chip window**: preflight (pins, commit check, selftests, load) -> adopt the pinned TensorRT baselines -> CPU references (8 runs of about 20 s) -> `ttserve.sh start bevdet --wait 1500 --attach-net ttaw` -> contract check as the first client -> the deadline rule (idle round-trip p99 <= 200 ms keeps 300 ms, else 450 ms, before any replay) -> `ttserve.sh smoke bevdet -n 1` -> per cell `tt_lossless_1`, `tt_lossless_2`, `tt_jpeg_1`, `tt_jpeg_2` -> `ttserve.sh stop bevdet`; expected chip hold 25 to 35 minutes; command lines in `bevdet-criteria.md` 9.

**What a PASS means** (full paragraph in `bevdet-criteria.md` 7, printed by the report): agreement with the stock fp32 engine not worse than an emulated whole-network-bf16 implementation minus 0.02, plus the format, rate, client-failure, GPU-hidden and contract checks; not that TT reproduces fp32, not that JPEG q95 is acceptable, not that detection quality is good. The margin 0.02 is about the size of the numerics spread (0.011 over thread counts), so a recall or precision FAIL smaller than that is inconclusive pending a second scene. A deviation of the numeric kind makes either verdict "NOT UNDER PRE-REGISTERED CONDITIONS".

**Limits**: two bags, 15 outputs each, one gated pass plus one repeat per transport, a threshold-sensitive model (55 percent of the fp32 engine's boxes sit at scores 0.15 to 0.25), a floor that is a pessimistic proxy and not the chip's numerics, B32 not bit-reproducible (r1 gates), a host that is shared. The independent review of revision 1 happened and its findings are fixed (`bevdet-criteria.md` 14); the revision-2 diff has not been read by a second person.
