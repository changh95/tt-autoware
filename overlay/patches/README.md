# overlay/patches/

`0001-diffusion-planner-tt-backend.patch` is the one tracked patch against the pinned `autoware_universe` checkout
(`9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd`), limited to `planning/autoware_diffusion_planner`. Do not hand-edit it: change the files in
`$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/planning/autoware_diffusion_planner` and run `scripts/autoware/overlay_sync.sh export`
(it checks the allowed paths, compares two line counts, and proves the patch applies to the pristine pinned tree).
`overlay_sync.sh apply` applies it to a fresh staging workspace.

Content (P1-5): `TtInference` (`include/.../inference/tt_inference.hpp`, `src/inference/tt_inference.cpp`), the `tt` branch of
`DiffusionPlannerCore::load_model`, the node changes (two parameters, `tt` in the backend check, normalisation skipped under `tt`, guidance services
answer `success=false`), the schema enum, CMake and package.xml entries, the planner tests (`test/tt_backend_test.cpp`, `test/data/`) and a README
section. The line counts of the patch (design 5.4 rows H1, H2, T) are in `docs/phase1/README.md`, section "P1-5".

## 0002-centerpoint-tt-backend.patch (Phase 3)

The second tracked patch against the same pinned checkout, limited to `perception/autoware_lidar_centerpoint` and independent of 0001 (the two touch different
packages and each applies to the pristine tree on its own). Do not hand-edit it: change the files in
`$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/perception/autoware_lidar_centerpoint` and run `scripts/autoware/overlay_sync.sh export --module centerpoint`
(same checks as for 0001; `export` without `--module` still writes 0001). `overlay_sync.sh apply` applies both patches.

Content: `TtDetector` (`include/.../tt_detector.hpp`, `lib/tt_detector.cpp`: request writer, reply mapper, stream state, deadline and Down handling on
`autoware_tt_client`), the `backend` selection in `node.cpp`/`node.hpp` (parameters `backend`, `tt.server_url`, `tt.request_timeout_ms`; a plain `PointCloud2`
subscription and a `ttPointCloudCallback` next to the unchanged TensorRT callback), CMake and package.xml entries, the schema keys, the README section and the tests
(`test/tt_detector_test.cpp`, the Python fake server `test/fake_cp_server.py`, `test/data/`). Design, parameters, failure policy, line counts and what is not
verified: `docs/phase3/centerpoint-backend.md`. Build and test only this package with `scripts/autoware/build_cp_node.sh [--tests]` (not `overlay_sync.sh build`,
which also rebuilds the planner and the client that the owner's RViz session uses).

## 0003-yolox-tt-backend.patch (Phase 3b)

The third tracked patch against the same pinned checkout, limited to `perception/autoware_tensorrt_yolox` and independent of 0001 and 0002 (each applies to the pristine tree on its own,
and all three together). Do not hand-edit it: change the files in `$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/perception/autoware_tensorrt_yolox` and run
`scripts/autoware/overlay_sync.sh export --module yolox` (same checks as for 0001 and 0002; `export` without `--module` still writes 0001). `overlay_sync.sh apply` applies all three.

Content: `TtBackend` (`include/.../tt_backend.hpp`, `src/tt_backend.cpp`: request writer for one JPEG or `.npy` image, reply mapper, deadline and Down handling on `autoware_tt_client`; no
TensorRT or CUDA include), `TrtYoloXDetector::HostOnly` (a constructor that builds no engine) and `TrtYoloXDetector::detect_with` (the stock `detect()` body with the inference supplied by the
caller; `detect()` calls it), the `backend` selection and the five parameters in `tensorrt_yolox_node.cpp` (`backend`, `tt.server_url`, `tt.request_timeout_ms`, `tt.image_format`,
`tt.jpeg_quality`; `debug/tt/*` topics), CMake and package.xml entries, the schema keys, the README section and the tests (`test/tt_backend_test.cpp`, the Python fake server
`test/fake_yolox_server.py`, `test/data/` made by `gen_yolox_fixtures.py` inside the model image). `TrtYoloX`, `Object`, `TrtYoloXDetector` and `TrtYoloXDetectorConfig` keep their layout on purpose
(the prebuilt `autoware_traffic_light_pipeline` holds a `TrtYoloXDetector` by value). Design, parameters, tests, line counts and what is not verified: `docs/phase3/yolox-backend.md`.
Build and test only this package with `scripts/autoware/build_yolox_node.sh [--tests]` (not `overlay_sync.sh build`, which also rebuilds the planner and the client that the owner's RViz session uses).

## 0004-bevdet-tt-backend.patch (Phase 3c)

The fourth tracked patch against the same pinned checkout, limited to `perception/autoware_tensorrt_bevdet` and independent of 0001 to 0003 (each applies to the pristine tree on its own, and all four together). Do not hand-edit it:
change the files in `$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/perception/autoware_tensorrt_bevdet` and run `scripts/autoware/overlay_sync.sh export --module bevdet` (same checks as for the others;
`export` without `--module` still writes 0001). `overlay_sync.sh apply` applies all four.

Content: `TtBackend` (`include/.../tt_backend.hpp`, `src/tt_backend.cpp`: request writer for six JPEG, PNG or `.npy` frames with the frozen calibration, stream id and params, reply mapper, warm-up request, stream bookkeeping,
deadline and Down handling on `autoware_tt_client`; no vendor, TensorRT or CUDA include), the `backend` selection and the `tt.*` parameters in `bevdet_node.cpp`/`.hpp` (the seam is `TRTBEVDetNode::callback()` between the six
`cloneAndResize` calls and `box3DToDetectedObjects`; the `BEVDet` vendor object and `cudaMalloc` are not touched under `tt`; `debug/tt/*` topics), CMake and package.xml entries, the README section and the tests
(`test/tt_backend_test.cpp`, the Python fake server `test/fake_bevdet_server.py`, `test/data/` made by `gen_bevdet_fixtures.py` with the real output class of the server package). The class `TRTBEVDetNode` may change (nothing else
includes it). Design, parameters, tests, line counts and what is not verified: `docs/phase3/bevdet-backend.md`. Build and test only this package with `scripts/autoware/build_bevdet_node.sh [--tests]` (not `overlay_sync.sh build`,
which also rebuilds the planner and the client that the owner's RViz session uses).
