# overlay/: what Phase 1 adds to the pinned Autoware overlay

The Phase 0 overlay workspace `$TTAW_HOME/aw_ws` (universe `9ceaccf`, launch `f8385426`, TensorRT backend) is the baseline Phase 2
compares against and is never edited. The Phase 1 changes live here, in the repository, and are synced by
`scripts/autoware/overlay_sync.sh` into a separate staging workspace `$TTAW_HOME/aw_ws_tt` that is never promoted.

| Path | Content | Where it ends up in `aw_ws_tt/src/universe/autoware_universe/` |
| --- | --- | --- |
| `src/<package>/` | new ROS 2 packages (`autoware_tt_client`) | `ttaw/<package>/` (below an imported repo on purpose: `overlay_check.py` resolves the package to that repo) |
| `src/autoware_tt/` | Phase 4: launch-only package, the backend choice wrapper (`ros2 launch autoware_tt autoware_tt.launch.xml backend:=tt`); covers the Diffusion Planner and CenterPoint only; UNVERIFIED end to end (`src/autoware_tt/README.md`) | `ttaw/autoware_tt/` (synced by `overlay_sync.sh apply` like any `src/<package>/`) |
| `patches/0001-diffusion-planner-tt-backend.patch` | changes to `planning/autoware_diffusion_planner` (`TtInference`, the `tt` backend branch, tests, README) | applied with `git apply` at the pinned commit; written by `overlay_sync.sh export` |
| `patches/0002-centerpoint-tt-backend.patch` | Phase 3: changes to `perception/autoware_lidar_centerpoint` (`TtDetector`, the `backend` selection in the node, tests, fake server) | applied with `git apply` next to 0001; written by `overlay_sync.sh export --module centerpoint` |
| `patches/0003-yolox-tt-backend.patch` | Phase 3b: changes to `perception/autoware_tensorrt_yolox` (`TtBackend`, `TrtYoloXDetector::detect_with` + the host-only constructor, the `backend` selection in the node, schema, tests, fake server, fixtures) | applied with `git apply` next to 0001 and 0002; written by `overlay_sync.sh export --module yolox` |
| `patches/0004-bevdet-tt-backend.patch` | Phase 3c: changes to `perception/autoware_tensorrt_bevdet` (`TtBackend`, the `backend` selection and the tt branch of `TRTBEVDetNode::callback`, tests, fake server, fixtures) | applied with `git apply` next to 0001 to 0003; written by `overlay_sync.sh export --module bevdet` |
| `patches/0005-bevformer-tt-backend.patch` | Phase 3d: changes to `perception/autoware_tensorrt_bevformer` (`TtBackend`, the `backend` selection and the tt branch of `TRTBEVFormerNode::callback`, the parity dump, tests, fake server, fixtures) | applied with `git apply` next to 0001 to 0004; written by `overlay_sync.sh export --module bevformer` |

Workflow, plain-command equivalents and the rules: `docs/phase1/README.md`; design: `docs/phase1/design.md` section 5.2. The CenterPoint patch: `docs/phase3/centerpoint-backend.md`; the YOLOX patch: `docs/phase3/yolox-backend.md`
(build and test only that package with `scripts/autoware/build_yolox_node.sh [--tests]`, check the class layouts and exported symbols with `scripts/autoware/yolox_abi_check.sh`); the BEVDet patch:
`docs/phase3/bevdet-backend.md` (`scripts/autoware/build_bevdet_node.sh [--tests]`, `scripts/autoware/bevdet_abi_check.sh`, `scripts/autoware/bevdet_node_plumbing.sh`); the BEVFormer patch:
`docs/phase3/bevformer-backend.md` (`scripts/autoware/build_bevformer_node.sh [--tests] [--with-client]`, `scripts/autoware/bevformer_abi_check.sh`, `scripts/autoware/bevformer_node_plumbing.sh`).
`overlay/src` is the source of truth for new packages (edit here, then `overlay_sync.sh apply`); the planner patch is the source of truth
for planner changes (edit in `aw_ws_tt`, then `overlay_sync.sh export`).
Phase 4 packaging (`autoware_tt`, `bin/autoware-tt`, the backend-switch diff for the demo screen): `docs/phase4/README.md`.
