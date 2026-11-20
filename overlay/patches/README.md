# overlay/patches/

`0001-diffusion-planner-tt-backend.patch` is the one tracked patch against the pinned `autoware_universe` checkout
(`9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd`), limited to `planning/autoware_diffusion_planner`. Do not hand-edit it: change the files in
`$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/planning/autoware_diffusion_planner` and run `scripts/autoware/overlay_sync.sh export`
(it checks the allowed paths, compares two line counts, and proves the patch applies to the pristine pinned tree).
`overlay_sync.sh apply` applies it to a fresh staging workspace. This file exists so that the directory is tracked before the patch is.
