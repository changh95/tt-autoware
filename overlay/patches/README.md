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
