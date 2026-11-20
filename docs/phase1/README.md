# Phase 1: backend replacement pattern (`backend: tt`) - working page

Skeleton written 2026-11-21 with work item P1-3 (scaffolding, staging workspace, build and provenance tooling). The specification is
`design.md` (sections 0-10); this page says how to use what exists, records what P1-3 verified, and has empty rows for the items that are
still to come (P1-4 to P1-8 fill them; nothing below claims a result of those items). Everything not marked as run is UNVERIFIED.

## Status

| Item | State | Evidence / where |
| --- | --- | --- |
| P1-1 CUDA-free load probe | done, see `design.md` section 6 (RESULT line) | `$TTAW_HOME/logs/p1_1/launch.log` |
| P1-2 derived image | not part of this page | `scripts/autoware/Dockerfile.derived`, `build_derived_image.sh` (written by another lane; not reviewed here) |
| **P1-3 scaffolding, staging workspace, build tooling, provenance, simulator flags** | **done, verified below (a)-(e)** | this page, "P1-3 verification record" |
| P1-4 `autoware_tt_client`, probe CLI, fake server, rehearsal R | TODO | fills "Client" below |
| P1-5 `TtInference`, planner patch, tests | TODO | `overlay/patches/0001-diffusion-planner-tt-backend.patch` does not exist yet |
| P1-5b node-level outage rehearsal N | TODO | |
| P1-6, P1-7 chip window W1 | TODO | |
| P1-8 measure and record (`count_backend_diff.sh`, `backend-diff.md`, PLAN.md) | TODO | `count_backend_diff.sh` is not written yet |

## The two workspaces and the rule between them

| Workspace | Content | Written by |
| --- | --- | --- |
| `$TTAW_HOME/aw_ws` ("AW_WS") | the Phase 0 TensorRT baseline overlay (universe `9ceaccf`, launch `f8385426`, 55 packages). Phase 2 compares against it | `build_overlay.sh` in Phase 0 only. **Not written by Phase 1.** Every container that mounts it as `/ws` still writes ROS logs to `aw_ws/ros_log`, the one exception |
| `$TTAW_HOME/aw_ws_tt` | the Phase 1 variant: a `cp -a` of `aw_ws/src`, plus the patched planner and `autoware_tt_client`, built fresh into its own `build/ install/ log/`. Marker file `.ttaw-no-promote` | `scripts/autoware/overlay_sync.sh` |

Why not the same workspace: promotion into `aw_ws` is impossible (`build_overlay.sh --promote-to` refuses when `install/` exists) and editing
`aw_ws/src` in place would change the baseline unlabelled (design V4, 5.2). `overlay_sync.sh` refuses `--ws` equal to the baseline, and
`build_overlay.sh --promote-to` refuses any workspace that holds `.ttaw-no-promote`.

## Workflow (`scripts/autoware/overlay_sync.sh`)

```
source scripts/env.sh
scripts/autoware/overlay_sync.sh init                      # once: seed aw_ws_tt/src from aw_ws/src (no network)
scripts/autoware/overlay_sync.sh apply                     # patch + overlay/src/* into aw_ws_tt (idempotent)
scripts/autoware/overlay_sync.sh build [--tests PKG...]    # build_overlay.sh in aw_ws_tt with the Phase 1 pins; nice -n 10
#   ... edit planning/autoware_diffusion_planner in aw_ws_tt, or overlay/src/autoware_tt_client in the repo, build, test ...
scripts/autoware/overlay_sync.sh export                    # planner worktree -> overlay/patches/0001-diffusion-planner-tt-backend.patch
scripts/autoware/overlay_sync.sh status | revert           # read-only state / undo apply
```

Source of truth: `overlay/src/<package>/` for new packages (edit in the repo, `apply` rsyncs it into
`aw_ws_tt/src/universe/autoware_universe/ttaw/<package>/`, `export` refuses when the copy differs), the tracked patch for planner changes
(edit in `aw_ws_tt`, `export` writes it). The new package goes below an imported repo on purpose: `overlay_check.py` resolves a package to
the manifest repo that contains it, so fingerprint and verify work unchanged and the package shows up as `dirty`, which is the truth.

### Plain-command equivalents

Each subcommand is a wrapper; what it does without the script (`UNI=$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe`,
`PKG=planning/autoware_diffusion_planner`, `REPO` = this repository):

| Subcommand | Plain commands |
| --- | --- |
| `init` | `df -h $TTAW_HOME` (needs about 2.8 GiB: 2 x the baseline's src+build+install+log); `mkdir -p $TTAW_HOME/aw_ws_tt && cp -a $TTAW_HOME/aw_ws/src $TTAW_HOME/aw_ws_tt/src`; `touch $TTAW_HOME/aw_ws_tt/.ttaw-no-promote`; check `git -C $UNI status --porcelain -- $PKG` is empty and `git -C $UNI rev-parse HEAD` is `9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd`. No git command may run in `aw_ws/src` (it refreshes the index) |
| `apply` | `git -C $UNI apply --check $REPO/overlay/patches/0001-diffusion-planner-tt-backend.patch && git -C $UNI apply $REPO/overlay/patches/0001-diffusion-planner-tt-backend.patch`; `mkdir -p $UNI/ttaw && rsync -a --delete $REPO/overlay/src/autoware_tt_client/ $UNI/ttaw/autoware_tt_client/`; the provenance file: `sha256sum` of the patch and of the client tree into `$TTAW_HOME/aw_ws_tt/overlay_patch.sha256` |
| `build` | `scripts/autoware/build_overlay.sh --ws $TTAW_HOME/aw_ws_tt --pin autoware_diffusion_planner --pin autoware_lidar_centerpoint --pin autoware_tt_client [--tests PKG]`. The third pin only when the client is in the staging src (on the unpatched copy it does not exist and `overlay_plan.py` would stop); all pins are needed once it exists, because `--pin` replaces the default list as a whole and the client is selected only when pinned |
| `export` | `cd $UNI && git add -N $PKG && git diff HEAD --full-index --binary -- $PKG > $REPO/overlay/patches/0001-diffusion-planner-tt-backend.patch` (the script does this in a throwaway index, so the staging checkout's own index is untouched), then `git diff --numstat HEAD -- $PKG` against `git apply --numstat <patch>` (must agree), `git diff -w --numstat` for whitespace churn, `git apply --cached --check` of the patch against the pristine pinned tree |
| `revert` | `git -C $UNI apply -R <patch>`; `rm -rf $UNI/ttaw $TTAW_HOME/aw_ws_tt/{install,build}/autoware_tt_client` |

`export` accepts changes only below `$PKG/{src,include,test,schema/*.json,CMakeLists.txt,package.xml,README.md}` (production code, tests, docs:
design 5.4 counts the three groups separately and the tests must be in the patch) and fails on anything else modified in the checkout.

## Building and testing in `aw_ws_tt`

`overlay_sync.sh build` runs the six steps of `build_overlay.sh` (import, plan, rosdep, colcon, fingerprint, verify) in a `--no-gpu` container
named `ttaw-aw-build`, colcon under `nice -n 10`, default 8 workers x 6 jobs. Do not build while a simulator run is in progress (design 6).

`--tests "PKG..."` (new in `build_overlay.sh`): after the normal build (`BUILD_TESTING=OFF` everywhere), only the named packages are rebuilt
with `-DBUILD_TESTING=ON`, then `colcon test` and `colcon test-result --all` run for them. Result file `$TTAW_HOME/aw_ws_tt/overlay_test_result.txt`
(overwritten by every `--tests` run), a `tests=[...] test_rc=` field in `overlay_build_history.log`. Exit code 4 = test build failed, 5 = tests
failed (steps 5 and 6 still ran). The next build without `--tests` flips those packages back to `BUILD_TESTING=OFF` (reconfigure, rebuild).

Reference result of the existing planner tests (UNPATCHED copy, P1-3 (b)); P1-5 must show the same list passing with the patch:
`docs/phase1/planner-gtest-reference.txt` (118 gtest cases of `test_diffusion_planner`, all PASS; sha256 of the sorted case list
`9a533ca055d21e6435b81778956a58d1c6cc4dce08971f65a5e974df300503b2`).

## Provenance: what a simulator run says about its workspace

`sim_common.sh` copies into `provenance.txt`: the `repo` and `pkg` rows of `overlay_fingerprint.txt` for `autoware_diffusion_planner` and
`autoware_tt_client` (the `pkg` row has the worktree state `clean|dirty` in column 6), the contents of `<ws>/overlay_patch.sha256`
(`overlay_sync.sh` writes it on `apply`, `export` and `build`: the sha256 of the tracked patch if it is applied, of the client tree, and a
comment saying whether the planner worktree equals the tracked patch), and, under `--no-gpu`, `gpu: none`, the (empty) `CUDA_VISIBLE_DEVICES`
and the (empty) list of `/dev/nvidia*` nodes in the container. The last line is the verdict, a pure function of that file
(`sim_baseline_verdict`):

| Planner row | Prefixes | Verdict |
| --- | --- | --- |
| absent (every Phase 0 file) or `clean` | all five key packages under `/ws/install` | `BASELINE: yes (...)` |
| `dirty` | all under `/ws/install` | `BASELINE: NO (planner patched: autoware_diffusion_planner worktree is dirty, TT variant, patch sha256 <12 hex>)` |
| `dirty` | some under `/opt/autoware` | `BASELINE: NO (prebuilt image packages, not the overlay: ...; planner patched: ...)` |
| any | one missing or `NOT FOUND` | `BASELINE: UNKNOWN (...)`, which wins over the others |

Runs from `aw_ws` therefore keep `BASELINE: yes`. `scripts/autoware/test_sim_baseline_verdict.sh` tests the function (no container).

## Running the planning simulator with `backend: tt`

`scripts/autoware/run_planning_sim.sh` (all new flags; defaults unchanged when they are absent):

| Flag | Effect |
| --- | --- |
| `--backend tensorrt\|tt` | default `tensorrt`. `tt` implies `--planner diffusion_planner` (an explicit `--planner stock` is an error) and changes the defaults `--name` to `ttaw-aw-psim-tt` and `--ws` to `$TTAW_HOME/aw_ws_tt`; it refuses `--cuda-graph` and a workspace without `install/` |
| `--tt-url URL` | server URL, default `http://tt-model-diffusion-planner-p150-default:20000`; written as `model.tt.server_url` into the generated parameter file (the rehearsal N points it at `http://ttaw-fake-dp:20000`). Needs `--backend tt` |
| `--no-gpu` | container without any GPU device (`run.sh --no-gpu`), `CUDA_VISIBLE_DEVICES=` (empty) in it, no host `nvidia-smi` sampling. Independent of `--backend` |

Under `tt` the script, in this order: refuses to start while any other `ttaw-aw-*` container is running (it never stops one; this is what keeps
it away from the logging simulator's `ttaw-aw-sim`), checks that `diffusion_planner.param.json` exists under
`$AUTOWARE_DATA/ml_models/diffusion_planner/v5.0` instead of the ONNX files, starts the container, writes the provenance, checks `GET /health` of the
server from inside the container (status must be `ok`; `TTAW_SIM_TT_HEALTH=0` skips it), generates `<run dir>/dp_tt.param.yaml` from the stock
`autoware_planning_config/.../diffusion_planner.param.yaml` with `model.backend: tt` (`scripts/autoware/make_tt_param.py`) and passes it as
`diffusion_planner_param_path:=...`. The run directory name gets a `_tt` marker.

```
source scripts/env.sh
scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw       # chip window only (design 7.3)
scripts/autoware/run_planning_sim.sh --backend tt --no-gpu --route short          # uses aw_ws_tt, container ttaw-aw-psim-tt
```

## P1-3 verification record

Run on Machine 1, 2026-11-21 (system clock UTC 2026-11-20 18:37 to 18:55), no simulator stack, no GPU, no chip. Scratch material (a skeleton client
and a trial patch, +5 -0 lines in `package.xml` and `README.md`) lived outside the repository and was reverted.

(a) `init`. `cp -a` of `aw_ws/src` (609 MB) took 0.7 s; free disk 378 GB against 2.75 GB required. In the copy: universe HEAD
`9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd` (= pin), `git status --porcelain -- planning/autoware_diffusion_planner` empty, `refs/ttaw/underlay`
`815d3f1b...` and `ttaw.underlay-version = 0.53.1` present. `aw_ws` before/after: `find aw_ws -maxdepth 2 | sort | sha256sum` =
`a51b557092920215...` (8,094 entries, including `ros_log`) before and after `init`; the same for a full stat listing (path, type, size, mtime of
24,674 entries excluding `ros_log`, `6e3876a9e80259ec...`). The comparison after the whole P1-3 session is the last paragraph of this record.

(b) `overlay_sync.sh build --tests autoware_diffusion_planner` on the UNPATCHED copy. Step 1: `filtered manifest: 2 of 30 repos ... to clone now: 0`;
both repos at their pins; step 2: 55 packages selected; step 3 rosdep: all dependencies satisfied; step 4: colcon rc 0, 196 s (warm ccache; the
Phase 0 cold figure is 430 s); step 4b: planner rebuilt with `BUILD_TESTING=ON`; `colcon test` rc 0; steps 5 and 6: 10 PASS lines. Exit code 0, 4 min 17 s
wall. Test result (`overlay_test_result.txt`): `Summary: 266 tests, 0 errors, 0 failures, 70 skipped`, of which `test_diffusion_planner.gtest.xml` is
118 tests, 0 failures, 0 skipped (the 70 skipped are `cppcheck` lint entries: "Test Skipped due to cppcheck 2.7 performance issues"). This also closes the UNVERIFIED
item "whether the existing planner gtests need a GPU": they pass in a `--no-gpu` container with no `/dev/nvidia*`. Case list: `planner-gtest-reference.txt`.

(c) Skeleton client plus trial patch, full `build` (no `--tests`): 56 packages selected (the client only because it is pinned), colcon rc 0 in 34 s
(49 s total), steps 5 and 6 pass: fingerprint rows `autoware_diffusion_planner ... dirty pinned` and `autoware_tt_client ... dirty pinned`
(`autoware_lidar_centerpoint ... clean pinned`), `ros2 pkg prefix autoware_tt_client` and `overlay_check.py verify` resolve under `/ws/install`, 10 PASS
lines including "no stale package". Then `revert` (sources, `install/autoware_tt_client`, `build/autoware_tt_client` removed) and an unpatched rebuild:
55 packages, 10 PASS, planner `clean pinned` again. The staging workspace was left in that state: unpatched, built, verified.

(d) `export` writes the patch and proves `git apply --cached --check` against the pristine pinned tree (throwaway index), reverse-applicability on the
worktree and agreement of `git diff --numstat` with `git apply --numstat`; `apply` runs `git apply --check` first on the staging checkout. Negative
cases run and refused as intended: a file outside the whitelist, a client copy that differs from `overlay/src`, an edit inside a patched hunk (`apply` and
`revert`), an extra edit beyond the patch (`revert`; `export` includes it), `--ws` equal to the baseline, `build --ws/--promote-to`,
`build_overlay.sh --promote-to` from the staging workspace. A whitespace-only change shows `+6 -1 = 7 ... (-w) +5 -0 = 5 <- whitespace churn of 2 lines`.

(e) `scripts/autoware/test_sim_baseline_verdict.sh`: 13 checks passed, 0 failed: hand-made provenance files for every verdict case in the table above;
the 67 real Phase 0 `provenance.txt` files under `$TTAW_HOME/logs/aw_sim` all give the same line as the Phase 0 function from git HEAD; provenance
assembled from the real fingerprints gives `BASELINE: yes` for `aw_ws` (planner `clean`) and `BASELINE: NO (planner patched: ... patch sha256 66b26b43315e)`
for `aw_ws_tt` with the trial patch. End to end without a stack: `run_planning_sim.sh --backend tt --no-gpu --tt-url http://ttaw-p13-nonexistent:20000`
started the `--no-gpu` container `ttaw-aw-psim-tt`, wrote a provenance with `CUDA_VISIBLE_DEVICES in container: []`, `nvidia device nodes in container: []`
and that NO verdict, stopped at the health check (`Temporary failure in name resolution`) and removed the container (run directory
`$TTAW_HOME/logs/aw_sim/20261120T185327Z_planning_diffusion_planner_tt_short_p13flagtest`); with `ttaw-aw-build` running, the same command was refused naming it.

NOT run (UNVERIFIED): the parameter-file generation inside the container (`make_tt_param.py` was run on the host against the real stock file only), the
`/health` success path, a simulator launch with `backend: tt` (needs the P1-5 patch and a server), and the staging `init` on a machine without the
`refs/ttaw/underlay` ref. Whether `overlay_plan.py` ever touched the network in these runs was not measured: with 0 repos to clone and the ref and
`ttaw.underlay-version` present in the copy, its code path does not fetch (read, not traced).

`aw_ws` after the whole P1-3 session (all builds, tests and the container run above): `find aw_ws -maxdepth 2 -not -path '*/ros_log*' | sort | sha256sum` is
`925719c522e28647...` before and after, and the full stat listing excluding `ros_log` is again `6e3876a9e80259ec...` (24,674 entries): identical. The
plain `find aw_ws -maxdepth 2 | sort | sha256sum` went from `a51b557092920215...` (8,094 entries) to `bcdd11bc3e390913...` (8,330 entries): 236 new entries,
all below `aw_ws/ros_log` (new ROS log directories and `aggregator_node_*` logs timestamped 18:45 to 18:54 UTC), none removed. No P1-3 container mounted
`aw_ws` (they used `aw_ws_tt` and a scratch workspace), so these logs come from other containers that use the default `--ws` (a `ttaw-gpu-ref` container was running
at the time; not traced further). Design 5.2 names `ros_log` as the one allowed exception. No git command was run in `aw_ws/src` except one read-only
`git config --get ttaw.underlay-version`.

## Client (P1-4), planner patch (P1-5), rehearsals and chip window (P1-5b, P1-6, P1-7), measurements (P1-8)

Empty on purpose: each item adds its section here with the command that produced every number (design P1-8: every number in the docs cites the run).
