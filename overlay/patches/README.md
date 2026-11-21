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

