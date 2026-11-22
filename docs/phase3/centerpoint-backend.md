# Phase 3: the `tt` backend of the CenterPoint node (`autoware_lidar_centerpoint`, `backend: tt`)

Written 2026-11-21 by the node author of the Phase 3 CenterPoint work. Everything here was built and run chip-free: no real TT server, no chip, no GPU. What was run is
marked with its command; everything else is listed under "Not verified". Pinned universe `9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd`; the patch is
`overlay/patches/0002-centerpoint-tt-backend.patch` (`0001` is untouched: `overlay_sync.sh export` still prints `patch unchanged`, sha256 `f8ba72a367b0`).

## 1. Design in ten lines

1. `backend: tt` is a host-only `TtDetector` inside the existing `LidarCenterPointNode`. Under `tt` no `CenterPointTRT`, no `CudaBlackboardSubscriber` and no CUDA
   object is constructed (`TtDetector` lives in `lib/tt_detector.cpp`, built into the existing `_lib`). The TensorRT path is not touched except for the selection:
   `node.cpp` has +118/-6 lines, the 6 removed lines are the TensorRT constructor and subscriber re-indented under `if/else` (`git diff -w` shows 0 removed).
2. Selection by three node parameters, declared in code with defaults (no stock YAML key changes):
   `backend` (`tensorrt` default | `tt`), `tt.server_url` (default `http://tt-model-centerpoint-p150-<variant>:20000`, `<variant>` = last directory of `model_path`:
   `base` or `tiny`; `sigma`, `short_range` and anything else are refused under `tt`), `tt.request_timeout_ms` (default **150**, provisional, section 5).
3. Delivery: `scripts/autoware/make_tt_cp_param.py --src <stock centerpoint_common.param.yaml> --dst <out.yaml> --server-url URL [--timeout-ms N]` writes a copy with the keys
   added; it goes in through the existing launch argument `centerpoint_common_param_path:=<out.yaml>` (no launch file edit). `lidar_detection_model:=centerpoint` or
   `centerpoint/centerpoint_tiny` keeps working: it sets `model_path` (the variant) and the node derives the server container from it.
4. Wire format, "stream mode": the node looks the pose up in TF (`world_frame_id` to `header.frame_id` at the cloud stamp, waits up to 0.5 s like Autoware; a failure
   skips the frame, nothing is sent) and POSTs the CURRENT cloud as little-endian float32 x, y, z (12 B per usable point, base64 inside JSON) plus
   `stream = {id = node name, timestamp_s, T_world_from_ego{translation, rotation_xyzw}, reset}` and `params`. The server densifies (`num_past_frames` 1, per stream id) and runs
   everything up to circle NMS. `num_past_frames` 0 sends no stream object and needs no TF. Rows that are not finite or all-zero are dropped while packing (the server drops them too).
5. `reset` is true for the first request and again until one reply has come back, and whenever the stamp goes backwards (a looped bag). So a first request that never reached the
   server (outage) does not lose its reset.
6. `params` carry the node's own parameters on every request (score thresholds per class and distance bin in the node's `class + bin * num_classes` layout, bins, yaw-norm gates,
   circle NMS distance) plus `iou_nms_threshold 1.0` and `remap_classes false`: **IoU-BEV NMS and the class remapper run once, in the node's existing code**, on the
   `DetectedObject` list built from the reply (same stage `CenterPointTRT` hands over as `Box3D`).
7. Reply to message: `existence_probability` = score, one classification entry `{label_id, 1.0}`, position = box centre incl. z, orientation from `yaw` as it is (the server
   already gives `yaw_ros = -yaw_net - pi/2`, unwrapped; values below -pi occur), `shape.dimensions = (length, width, height)`, `SIGN_UNKNOWN` for car-like labels, no twist,
   no covariance, no footprint. The gtest compares this with `box3DToDetectedObject` on the same boxes.
8. Topics are unchanged: input `~/input/pointcloud` (now a plain `PointCloud2` subscription with `SensorDataQoS`, the QoS of the concatenated-cloud publisher), output
   `~/output/objects` (QoS 1), header = input cloud header, debug topics `debug/{cyclic_time_ms, processing_time_ms, pipeline_latency_ms}` plus `debug/tt/{roundtrip_ms,
   server_total_ms, request_bytes, num_points}`, diagnostics `centerpoint_trt` with `is_num_pillars_within_range`.
9. Shared client `overlay/src/autoware_tt_client` is reused unchanged (`predict(body)`, `expected_model` `centerpoint-p150`, deadline, `/health` probe, Up/Down, drain guard).
   Its 49 tests and the owner's installed planner/client are not touched.
10. Case A as in Phase 1: the CenterPoint component still links the TensorRT/CUDA libraries (they load without a driver); a node with `backend: tt` runs with no GPU device and
    `CUDA_VISIBLE_DEVICES` empty. A node with the default backend in the same container fails on CUDA (negative control below).

### Failure policy (the Phase 1 policy)

| Situation | `detect()` | Node |
| --- | --- | --- |
| cloud is not PointXYZIRC (point_step 16), or no finite non-zero point | `Skipped` | error log once, nothing published, no diagnostic (as the TensorRT path) |
| TF map to base_link missing after 0.5 s | `Skipped`, warn log | frame skipped, not sent (Autoware's TF failure) |
| server down, `/health` not ok, 503, timeout, 5xx, wrong model or variant, reply breaks the contract | `Server` failure with the client's text | nothing published for that cloud, `ERROR` on `centerpoint_trt`, never longer than the deadline |
| inside the 200 ms drain guard after a timeout, or Down with the backoff pending | `Server` failure `backoff: ...` | as above, no network I/O |
| 400/422 | `Server` failure with the server's `detail` | as above (a request bug, logged by the client) |
| anything throws inside `detect()` | `Server` failure `unexpected exception` | as above, the node keeps running |

The constructor never contacts the server. No TensorRT fallback, no hold-last-detections. The client logs only transitions (Unknown/Up/Down). The objects gate of the TensorRT
callback is kept: while nobody subscribes to the objects topic nothing is sent.

## 2. What is where

| File (all in the patch unless noted) | Content |
| --- | --- |
| `include/autoware/lidar_centerpoint/tt_detector.hpp`, `lib/tt_detector.cpp` | `TtDetectorConfig`, `build_tt_params_json`, `build_tt_request` (request writer), `parse_tt_reply` (mapper), `TtDetector` (stream/reset state, TF, client) |
| `src/node.cpp`, `include/.../node.hpp` | parameters, the `tt` branch of the constructor, `ttPointCloudCallback` next to the unchanged `pointCloudCallback` |
| `CMakeLists.txt`, `package.xml`, `schema/centerpoint_common.schema.json`, `README.md` | source and test entries, `<depend>autoware_tt_client</depend>`, the three keys, a README section |
| `test/tt_detector_test.cpp` (19 gtests), `test/fake_cp_server.py`, `test/data/{cp_request_fixture,cp_reply_sample,cp_reply_overlap}.json`, `test/data/gen_cp_fixtures.py` | tests, the Python fake of the server (stdlib only), fixtures and their generator |
| `scripts/autoware/make_tt_cp_param.py` | parameter file delivery (new, not in the patch) |
| `scripts/autoware/build_cp_node.sh` | build/test ONLY this package in `aw_ws_tt`, `--no-gpu` container (new) |
| `scripts/autoware/overlay_sync.sh` | **existing script, edited** (section 3) |
| `scripts/autoware/cp_node_plumbing.sh`, `cp_plumbing_check.py` | chip-free end-to-end test of the node (new) |
| `scripts/autoware/cp_contract_check.sh`, `cp_contract_check.py`, `cp_stream_offline_check.py` | chip-session contract check against the real server, and its chip-free premise check (new) |
| `scripts/autoware/count_backend_diff_cp.sh`, `docs/phase3/centerpoint-backend-diff.md` | the changed-lines table (new; generated) |
| `overlay/README.md`, `overlay/patches/README.md` | one row / one section for patch 0002 (existing docs, edited) |

## 3. Tooling: how 0002 fits the Phase 1 procedure

Two things in the Phase 1 tooling could not carry a second patch, and one command would have hurt the owner's session.

* **`overlay_sync.sh` was planner-only** (`export` refused any edit outside the planner paths, so with CenterPoint edits in `aw_ws_tt` even the planner export failed). It is
  generalised in place, backward compatible: a module table (`planner` = 0001, `centerpoint` = 0002); `export [--module planner|centerpoint] [--out FILE]` (default
  planner, so every old invocation behaves as before; verified: with CenterPoint edits present it prints `patch unchanged` for 0001); `apply`, `revert`, `status` and the
  provenance stamp loop over both modules (planner first: `sim_common.sh` reads the first `*.patch` line of `overlay_patch.sha256`); the `export` tree comparison for
  `overlay/src` ignores `__pycache__` (an ignored `test/__pycache__` in `overlay/src/autoware_tt_client` made it fail). `bash -n` clean; `status`, `export`, `export
  --module centerpoint` and `apply` (idempotent: "patch already applied" twice) were run on the real staging workspace.
  Size and checks (added in the verification review of 2026-11-22): the edit is **133 changed lines against `HEAD`** (86 added, 47 removed; 115 without blanks and comments, row G1 in section 6), a generalisation so that the tool handles a second patch, not a small change.
  Backward compatibility for the planner patch was checked by the node author as listed above, and re-run on 2026-11-22 by the author of the docs revision on the same workspace: `bash -n`, `status`, `export --module planner --out <scratch>` and `export --module centerpoint --out <scratch>` ran through, and the written patches are byte-identical to the tracked 0001 (sha256 `f8ba72a367b0`) and 0002 (`06a8a260e31e`). Not re-run by anyone after the edit: `init`, `build`, `revert`, and `apply` of the planner patch alone on a fresh workspace; the script was not independently reviewed.
* **`overlay_sync.sh build`** pins planner, CenterPoint and client, and (documented in `docs/phase1/README.md`) a build without `--tests` after a `--tests` build flips BUILD_TESTING back and
  rebuilds the packages that had tests, i.e. re-installs planner and client, which the owner's RViz session (`ttaw-aw-viz`, mounts `aw_ws_tt` as `/ws`) runs. `scripts/autoware/build_cp_node.sh` therefore runs
  `colcon build --packages-select autoware_lidar_centerpoint` (the cmake arguments of `build_overlay.sh`: Release, CUDA arch from `CUDAARCHS`, compile commands, `BUILD_TESTING` per
  `--tests`) in a `--no-gpu` container and, with `--tests`, `colcon test` for that package. Checked after all builds: no file of `install/autoware_diffusion_planner`,
  `install/autoware_tt_client`, `build/autoware_diffusion_planner`, `build/autoware_tt_client` is newer than the start of this work; the only shared files colcon rewrites are the
  top-level `install/setup.*` / `local_setup.*` (same content, new mtime; unavoidable with `colcon build`). A later `overlay_sync.sh build` flips the CenterPoint package back to
  `BUILD_TESTING=OFF` (reconfigure, rebuild) as it does for the planner.

* **`overlay_check.py`** (fingerprint and verify) is unchanged and works with the second patch: `scripts/autoware/build_overlay.sh --ws $TTAW_HOME/aw_ws_tt --verify --name ttaw-p3-cpverify` (no build; it
  refreshes `aw_ws_tt/overlay_fingerprint.txt` and verifies) printed 10 PASS lines; the fingerprint now says `dirty` for `autoware_lidar_centerpoint` (it said `clean`), next to the planner and the client.
  `sim_common.sh` still reads only the planner row for the `BASELINE: NO (planner patched ...)` verdict (it is already `dirty` in this workspace) and copies only the planner and client rows into
  `provenance.txt`: a TT CenterPoint run from `aw_ws_tt` is labelled correctly through the planner row, but a CenterPoint row is not in the provenance file (the matrix author's scripts hash the
  CenterPoint binary themselves). `overlay_sync.sh revert` was edited (loops over both modules) but NOT run: it removes the synced client and its install, which the owner's session uses.

## 4. Verification record

All containers `--no-gpu` (`run.sh --no-gpu`, no `/dev/nvidia*`, `CUDA_VISIBLE_DEVICES` empty), `nice -n 10`, `--parallel-workers 1`, make `-j6`.

### 4.1 Build and tests

```
source scripts/env.sh
scripts/autoware/build_cp_node.sh --tests --jobs 6
#   = colcon build --base-paths src --packages-select autoware_lidar_centerpoint --parallel-workers 1 --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
#       -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ; colcon test --packages-select autoware_lidar_centerpoint ; colcon test-result
```

Result of the final run (`colcon test rc=0`): **111 tests, 0 errors, 0 failures, 35 skipped** (the skipped are `cppcheck`, as in Phase 1). Breakdown, counted on 2026-11-22 from the xunit files in `aw_ws_tt/build/autoware_lidar_centerpoint/test_results` (file times 22:37:47 to 22:37:56 KST, after the last source edit at 22:37:40): 103 testcases in 8 xunit files (12 testsuites) = 28 gtests (`test_tt_detector` 19, remapper 1, ml_package_version 4, ros_utils 4) + copyright 37 + cppcheck 35 (skipped) + xmllint 2 + lint_cmake 1, and the 8 ctest targets that `colcon test-result` counts as well (all passed): 103 + 8 = 111. The package had 3 gtest targets before
(remapper 1, ml_package_version 4, ros_utils 4: all pass); new: `test_tt_detector` with **19 tests**, plus `copyright` (37, includes the new files), `lint_cmake`, `xmllint`
pass. The 19 tests (the node tests run the real `LidarCenterPointNode` in the `--no-gpu` container against the fake server; all 19 take about 8 s):

| Group | Tests |
| --- | --- |
| request writer (5) | byte layout against the numpy-made fixture (base64 data byte for byte, every number exact, quaternion within 1e-14); dropped rows (NaN, inf, zero, negative zero) and 12 B per point; stamp/pose keep 17 digits (exact round trip) and the quaternion is normalised; params carry the node's values in the right index order and switch the server's IoU NMS and remapper off; only the declared rows are sent when the buffer is longer |
| reply mapper (2) | field-by-field equal to `box3DToDetectedObject` for the same 6 boxes (label, score, position incl. z, quaternion, dimensions, SIGN_UNKNOWN rule, no twist/covariance); a reply that breaks the contract in 13 ways is refused |
| constructor (1) | defaults and 22 refusals (variant, downsample/variant pairing, timeout, URL, num_past_frames, 7-class model, twist/variance, range, voxel, thresholds, ...); the constructor does not contact the server |
| `TtDetector` with the fake (7) | pose, stamp, reset flag, one connection, no `Expect`, params per request over 5 frames including a time jump back; single sweep without TF; missing transform skips (waits 0.5 s, 0 requests); unusable clouds skipped (4 cases, 0 requests); 8 kinds of server error named in the failure text; slow server: timeout inside 150 ms + 120 ms, then the drain guard with no I/O, then recovery; outage: fails fast, backoff without I/O, restart on the same port, the reset is repeated until a reply came back |
| node (4) | 12 clouds in, 12 lists out with the cloud stamps, objects, debug topics, one request per cloud, reset only first; IoU NMS and the remapper act on the server's list (duplicate car dropped, CAR 20 m2 to TRUCK, CAR 40 m2 to TRAILER); a failed cycle publishes nothing, sets ERROR, and the objects resume after the server is back; constructor refusals (unknown backend, timeout 0, `sigma`, `tiny` directory with the base manifest, trailing slash accepted) |

Mutation check (the tests can fail): 16 deliberate defects were put into `tt_detector.cpp` / `node.cpp` at once (scratch script, not in the repository), the package rebuilt and tested:
15 of the 18 then-existing tests failed (the colcon summary line says 16: it counts the ctest target too); every defect was caught by at least one test: IoU threshold 0.1 instead of 1.0 (M1), transposed score index (M2), yaw sign (M3),
SIGN_UNKNOWN removed (M4), length/width swapped (M5), zero rows kept (M6), no reset when time goes back (M7), reset cleared before a reply (M8), TF failure reported as a server error (M9),
variant check removed (M11), label bound relaxed (M12), 9-digit timestamp (M13), fixed 3 s deadline (M16), no ERROR diagnostic (M10), node IoU NMS skipped (M14). The remapper-skipped
defect (M15) was hidden behind the first `ASSERT` of the node test in that run; the test was changed to compare the label list first and M15 alone was run: caught
(`labels {1,1,1}` instead of `{CAR, TRUCK, TRAILER}`). The sources were restored (`overlay_sync.sh export --module centerpoint` printed `patch unchanged` before the final rebuild).

### 4.2 The fixtures and the stream premise, against the REAL server code (no chip)

* `python3 test/data/gen_cp_fixtures.py` (numpy) writes the request fixture and the two reply fixtures. The replies are made by the real server's own `Detections3D.to_dict()`
  (`tt_centerpoint/ttaw/outputs.py`), so field names, label ids and rounding are the server's. The request fixture's body is pushed through the server's own input code
  (`io.decode_points`, `geometry.as_transform`, `pointcloud.StreamDensifiers`): 8 of 13 rows kept, two frames 0.1 s apart densify to 16 rows with time lags `[0.0, 0.0999999]`.
* `python3 scripts/autoware/cp_stream_offline_check.py`: the PandaSet 2-sweep cloud of `docs/phase0/tt.md` (107,146 current + 107,155 past rows) through
  `CenterPointPreprocessor.densified_points` of the real server code, once pre-densified and once as the node's stream pair (past sweep with reset, current sweep
  0.09996795654296875 s later, identity pose): **identical (214,301 x 4) float32 arrays, max abs difference 0.0, for base and tiny.** This is the premise of the contract check C3d.

### 4.3 CUDA-free evidence

* The node container: no GPU device nodes, `CUDA_VISIBLE_DEVICES=` empty, 0 `libcuda.so.1` entries (`container_facts.txt` of every run).
* `nm -C --undefined-only tt_detector.cpp.o`: 103 undefined symbols, none mentions cuda, nvinfer or tensorrt (5 are `autoware::tt_client`); `libautoware_lidar_centerpoint_lib.so`
  exports 11 `TtDetector` symbols. The TensorRT branch is still compiled into `node.cpp.o` (`CenterPointTRT::CenterPointTRT` is referenced): case A.
* Negative control (same container, default backend, stock parameter file): `terminate called ... cudaErrorInsufficientDriver (35) ... cuda_utils.hpp#L80`. The `tt` node in the same
  container ran 80 clouds. As in Phase 1, the loader probes `libcuda.so.1` while the component loads (it links `libautoware_tensorrt_common.so`); that is why "case A" and not "the loader
  never asks".

### 4.4 End-to-end plumbing run (real PandaSet bag, fake server)

```
scripts/autoware/cp_node_plumbing.sh --label final        # base; --profile tiny --label tiny was run as well
```

Containers `ttaw-p3-cpfake` (fake server, `test/fake_cp_server.py`) and `ttaw-p3-cpnode` (`--no-gpu`, workspace `aw_ws_tt`), both removed afterwards. Input: `$TTAW_HOME/data/bags/pandaset_019`
(the converter's lidar bag, 80 clouds of about 106,400 points, mounted read-only, `ros2 bag play --clock 100`). The node was started like in the stack (namespace
`/perception/object_recognition/detection/centerpoint`, name `lidar_centerpoint`, same remaps) with the parameter file made by `make_tt_cp_param.py`. Result directory
`$TTAW_HOME/logs/p3_cpnode/20261121T133810Z_final_base/` (`verdict.txt`: **ALL 19 CHECKS PASSED**):

| Check | Observed |
| --- | --- |
| containers | no GPU device, `CUDA_VISIBLE_DEVICES` empty; the node reports `backend tt`, the fake's URL, 150 ms |
| lists out per cloud in | 80 clouds in, 80 detection lists out, every output stamp is an input stamp, 0 duplicates, frame `base_link`, 6 objects each (the canned reply) |
| rate | 10.062 Hz in, 10.067 Hz out (100.0 %), output period p50 99.9 ms, p95 102.0 ms |
| debug topics | `processing_time_ms` p50 10.8 ms, `tt/roundtrip_ms` p50 8.7, `tt/server_total_ms` p50 7.6, `tt/request_bytes` p50 1,708,761 (about 16 B per point: 12 B x 4/3), `tt/num_points` p50 106,728 = the cloud |
| diagnostics | 80 messages, 0 ERROR, 0 WARN |
| server side (fake's records) | 80 POST /predict on one kept-alive connection (the fake counted 2: the script's own readiness probe), `reset` true for the first request only, stream id = the node's name, point counts = `tt/num_points` |
| node log | `backend tt: inference on ..., deadline 150 ms`, `Unknown -> Up: first request succeeded`, no CUDA error |
| negative control | the default backend aborts on `cudaErrorInsufficientDriver (35)` |

Node-side cost (medians, 106k points, a fake server that takes 7.6 ms): `processing_time_ms` 10.8 minus `tt/roundtrip_ms` 8.7 is about 2 ms for TF lookup, packing 1.3 MB, base64, parsing,
IoU NMS and publishing. This is NOT a benchmark of the real chip path: the real server's request decode alone is extrapolated to about 16 ms for 107k points (31.8 ms measured for 214k points in `tt.md`, halved).

## 5. Chip measurement session: ready commands

The server is started by the caller (CenterPoint needs the chip; the Diffusion Planner server and the owner's RViz container have to be stopped by the lead first; this author's scripts
start and stop nothing on the chip and take no lock):

```
source scripts/env.sh
scripts/tt/ttserve.sh start centerpoint base --wait 600 --attach-net ttaw      # warm boot about 12 s, cold 24 to 30 s
scripts/autoware/cp_contract_check.sh --profile base                           # a few minutes (estimate), output $TTAW_HOME/logs/p3_cpnode/<UTC>_contract_base/
scripts/tt/ttserve.sh stop centerpoint base
# for tiny: ttserve.sh start centerpoint tiny ... ; cp_contract_check.sh --profile tiny ; ttserve.sh stop centerpoint tiny
```

`cp_contract_check.sh` step 1 (`cp_contract_check.py`, host, stdlib, `http://127.0.0.1:20000`, run it before anything else talks to the fresh server: it times the first request) checks C1 health,
C2 `/info` (variant, host defaults against the node's stock values), **C3 the stream pair gives the detections of the pre-densified request (identical lists; the count against the 93 base / 78 tiny
of `tt.md`)**, C4 the node's params accepted and the fields the node reads, C5 reset/single sweep, C6 the 422/400 answers. Step 2 runs `cp_node_plumbing.sh --server
http://tt-model-centerpoint-p150-<profile>:20000` (the real server, the PandaSet bag; needs `--attach-net ttaw`): the real run of the node with the real wire format and replies. Its rate check will say
whether the server keeps 10 Hz on this cloud. The Python self-test of step 1 against the fake server passes (18 checks; the fake is not the real server and the 93/78 comparison is a warning there).
Frozen rule for the deadline (recon, to be fixed BEFORE the chip data): at 10 Hz a call longer than 100 ms only delays frames while the mean stays below 100 ms; the default stays 150 ms
unless (a) idle client RTT p99 <= 100 ms, (b) with about 8 busy host cores p99 <= 120 ms, (c) loaded max below the deadline, and the detection rate stays >= 9.5 Hz with zero client timeout lines.

## 6. Changed lines

Generated by `scripts/autoware/count_backend_diff_cp.sh` (two routes agree for every file: `git diff --no-index --numstat` of the pinned package against the worktree, and
`git apply --numstat` of the patch); the full table with the per-file rows is `docs/phase3/centerpoint-backend-diff.md`. Raw = added + removed; code = without blank and comment-only lines.

| Row | Content | Files | Added | Removed | Raw | Code | Raw -w | Code -w |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | new adapter files (`tt_detector.hpp`, `lib/tt_detector.cpp`) | 2 | 587 | 0 | 587 | 469 | 587 | 469 |
| H2 | edits in existing production files (node.cpp/.hpp, CMakeLists.txt, package.xml, schema) | 5 | 153 | 6 | 159 | 147 | 147 | 135 |
| **H** | **Autoware node, production code (H1 + H2)** | 7 | 740 | 6 | **746** | **616** | 734 | 604 |
| T | tests (gtest, fake server, fixtures, generator) and README section | 7 | 2639 | 0 | 2639 | 2365 | 2639 | 2365 |
| C | `autoware_tt_client` (unchanged by Phase 3) | 0 | | | 0 | | | |
| G1 | glue: overlay_sync.sh (two patches), build_cp_node.sh, make_tt_cp_param.py, this script | 4 | | | 558 | 451 | | |
| G2 | glue: cp_node_plumbing.sh, cp_plumbing_check.py, cp_contract_check.sh/.py, cp_stream_offline_check.py | 5 | | | 683 | 554 | | |
| F | H + T + C + G | | | | 4626 | 3986 | | |
| B1 | baseline, NOT removed: TensorRT/CUDA files of the pinned package (`wc -l`, 15 files) | 15 | | | 1985 | | | |

Reading it: the headline is **H = the Autoware node, production code** (new adapter plus edits to existing files). The TensorRT/CUDA code (B1) is not removed, the server's Python
is not counted, the client is not counted (unchanged, shared with the planner). The estimate of the recon was about 360 (H1 about 300, H2 about 60); the measured adapter is larger because it
validates the model parameters it relies on (22 refusals), keeps the reset/stream state, and parses the reply defensively. The Phase 1 planner patch needed H = 439 raw / 333 code; H next to the
ONNX Runtime backend of the planner (600) is the comparison that Phase 1 used, there is no second backend in this package to compare with.

## 7. Not verified, deviations, decisions for the lead

**Update 2026-11-22: the chip measurement session `p3_w1` ran most of the items below** (results and numbers in `docs/phase3/README.md`): against the REAL server the contract check passed (18 of 18 checks plus the real node on PandaSet 019, 12 of 12, for base and tiny); the sample-bag latency and rate were measured (node callback p50 75.8 ms, p99 81.6 ms, round trip max 79.1 ms against the 150 ms deadline; the 80 to 90 ms below was an extrapolation); the integrated logging simulator ran with the TT node loaded into `pointcloud_container` (`use_pointcloud_container true`); tiny ran against a real tiny server (replay and contract check, not in the integrated stack). Still not run: a cold first request by the node (the contract check made it first: 168.1 ms measured by the client on base against the 150 ms default deadline), outage drills, 503 / 500 replies, the other bullets as written.

NOT verified (nothing of this ran):

* **Anything against the real CenterPoint server.** The request writer and the reply parser are verified against the Python fake, against fixtures made with numpy and the real server's response class,
  and (the stream premise) against the real server's densification code; the HTTP behaviour of the real server (422/400 texts, keep-alive, `Expect`, body limits, the first-request cost of
  135 to 143 ms) is only read from `tt.md` and the code. `cp_contract_check.sh` is the check for the chip measurement session.
* **Latency and rate on the Autoware sample bag.** The sample bag's cloud is about 205k points per message (3.3 MB, 2.46 MB raw xyz, 3.3 MB base64 in stream mode); the recon extrapolates 80 to 90 ms of 100 for the
  real server (decode about 23 ms, densify about 5.5, voxelise 410k points about 11, device about 19). This is NOT measured; the 150 ms default and the freeze rule are provisional. Pre-densified upload
  (the fallback of the contract, 16 B x 2 sweeps = 8.8 MB) is NOT implemented in the node: if stream mode misbehaves on the real server, that is a small change in `build_tt_request`/`detect()`.
* **The logging simulator with the TT node** (stock launch, `centerpoint_common_param_path`, `use_traffic_light_recognition:=false occupancy_grid_map_method:=laserscan_based`): not run by this author; the
  node's topics, names and QoS are those the stack expects (the plumbing test used the stack's names and remaps) but the integrated run belongs to the matrix author.
* `backend: tt` with `lidar_detection_model:=centerpoint_tiny` against a real tiny server: the tiny path was run with the fake (`--profile tiny`, the fake reports variant `tiny`, the node accepted the real tiny
  `ml_package.param.yaml` with `downsample_factor 2`); `default_server_url("tiny")` is unit tested.
* The node with `use_pointcloud_container true` (component container, intra-process): the plumbing test runs the node as its own process; the subscription is a normal `PointCloud2` subscription and works
  with intra-process communication, but this was not run.
* A bag whose clouds carry a different `row_step` padding, big-endian or organised clouds: rejected or read as the TensorRT path would; not run.
* `BUILD_TESTING=ON` on a machine with a GPU: the TensorRT-path tests (remapper, ml_package_version, ros_utils) pass here; the commented-out GPU tests were not enabled.
* Bag-loop behaviour of the server (the stale sweep at a loop point): the node sends `reset=true` when the stamp goes backwards (tested with a 2 s jump); how a looped PandaSet bag behaves in TF is the converter author's open item.

Deviations from the rules, recorded: (1) the plumbing runs and the builds ran next to the owner's idle `ttaw-aw-viz` container and, at times, containers of the other Phase 3 authors (`ttaw-p3-*`);
all were chip-free and GPU-free, not timing-sensitive (the same as `TTAW_SIM_ALLOW_OTHER_STACKS=1` would record). (2) `overlay_sync.sh` (existing) was edited as described in section 3 and
`overlay/README.md`, `overlay/patches/README.md` got a row/section. (3) Colcon rewrote `aw_ws_tt/install/setup.*` and `local_setup.*` (same content). (4) The fake server and the fixtures live in the patch
(CenterPoint test directory), not in the client package, so the client and its 49 tests stay byte-identical.

**Shutdown of the integrated stack (investigated 2026-11-22; harness, 192 stack runs (132 full-stack, 60 isolated-node) and crash reports in `$TTAW_HOME/logs/phase3/p3_shutdown_investigation`, outside git; chip-free, fake server).** At ctrl-c the
`pointcloud_container` that hosts this node sometimes exits with -11 (the `p3_w1` TT run; 3 of the 4 integrated TT runs before this investigation, fake or real server; 0 of 51 earlier TensorRT/stock
runs with the CenterPoint component loaded).
It is NOT a `TtDetector` / client teardown defect: (1) the crashing threads are Cyclone DDS threads that run in an address range that is already unmapped, 1 ms after `librmw_implementation` unloads
`librmw_cyclonedds_cpp.so` (and with it `libddsc`) in its static destructor at exit while the container's DDS domain is still alive (the crash reports' memory maps contain neither library; at the unload
the container still has its `gc`, `dq.*`, `tev`, `recv`, `recvUC` threads, single-node processes have none). (2) The same crash (same signature: instruction pointer = fault address, `rax` 0x6e) happens in the pristine TensorRT stack (`aw_ws`) as soon as the
process lives 600 ms longer after that unload (3 of 3 stock TensorRT runs, 3 of 3 TT runs). (3) Never unloading the rmw library removes it (0 of 14 TT runs; `motion_planning_container` still crashes
14 of 14, that is the stock `rclcpp::CallbackGroup` destructor crash after the unload of component libraries, at least 221 identical kernel records at one offset since 2026-11-20, counted by the verifier; the investigator's 92 did not reproduce). (4) The node alone, standalone or in a
`component_container_mt`, SIGINTed while the bag plays and a request is in flight (fake server with 400 ms per request): 40 of 40 clean exits with code 0 (20 of 20 more with the bag stopped first;
no other stack component loaded in these). TT does raise the odds: without any instrumentation 5 of 20 fresh full-stack runs died against 0 of 20 with TensorRT (one-sided Fisher p 0.024, recomputed); the TT
container reaches the unload about 0.4 s earlier (median 0.9 s against 1.3 s after SIGINT, presumably because it has no CUDA/TensorRT teardown), while the other processes' shutdown traffic is still
arriving; delaying the unload of a TT container by 0.4 to 0.8 s gave 0 of 12. Why the earlier unload is hit is an inference from these timings, not a traced cause. Consequence: the exit code of this container at
shutdown carries no information about the node; do not read it as a TT result. No change to the patch.
Verification review (2026-11-22): the counts above were re-derived from the raw launch logs and the per-run `results.tsv` (TT 5 of 20 = 2 of 8 + 3 of 12, TensorRT 0 of 20, the 60 isolated-node runs 0 of 60 with every node / container "finished cleanly", 0 of 14, 0 of 7, 0 of 12, 3 of 3 and 3 of 3, 0 of 51 and 3 of 4 in the earlier launch logs, the Fisher p); the timings come from the investigator's `analyze.py`, whose output `summary_all_runs.txt` reproduces byte for byte from the raw logs. **Not re-derived:** the crash-report details (instruction pointer equal to the fault address, `rax`, memory maps), the kernel-journal count (the investigator's 92 did not reproduce; the verifier counted at least 221, a lower bound), and that a request is in flight at the SIGINT in the 400 ms runs (inferred from the 10 Hz clouds). The harness counter `process_died` of `run_logging_p3.sh` reads `launch_at_end_of_run.log`, a snapshot from before the ctrl-c, and therefore missed this death in the `p3_w1` run; it is not changed. Since no code changed (patch sha256, the H count of section 6 and the installed library `b666ec16665d` as before), the integrated chip-session runs are runs of the unchanged code. The investigator's containers wrote ROS log files into `aw_ws/ros_log` and `aw_ws_tt/ros_log` (logs only, nothing under `src`, `build` or `install`).

Decisions for the owner or the lead (from the recon, still open): the occupancy-grid override for the GPU-less TT run; whether a node-side range crop or a server raw-octet route is wanted if the sample-bag run
misses the rate criterion; the numeric acceptance rule for "TT equals TensorRT" (matching by exact stamp, then BEV centre distance per class, against a TRT-vs-TRT noise floor); whether the first request after a
server boot is warmed by the matrix script (`ttserve.sh smoke centerpoint <profile> -n 1`) or tolerated by the node (probation, 150 ms against 135 to 143 ms).

**Update 2026-11-22 (rate criteria, REVISION 2; `docs/phase3/centerpoint-criteria-revision.md`, `docs/phase3/README.md` section 3.1).** The sample-bag run did miss the original rate criteria (a1: output period p99 128.2 ms against 120 and, in the integrated run, 131.9 ms against 130; a3: one frame lost in the start-up backlog), so the question above is answered: the owner decided on 2026-11-22, after seeing the results, to relax the rate criteria instead of reducing the p99 output period (the node-side crop and the raw-octet route were not built); the TT path on a p150a cannot be as fast as TensorRT on an RTX 5090. The revised criteria are a1' (output period p99 <= 1.5 x the nominal 100 ms = 150 ms, the same in every cell) and a3' (missing frames counted after the first 2 outputs); the same data are PASS under them and FAIL under the original ones, and the tool prints both. This was decided after the results were known and is recorded as such. The latency of the TT output behind TensorRT (median difference 87.9 ms from output 40 on in the integrated run, about 88 ms) is a real cost of this backend and is reported, not gated. Nothing in this document's design, tests or deadline rule changed (`tt.request_timeout_ms` stays 150 ms, provisional; the deadline rule above is a separate, ungated rule).
