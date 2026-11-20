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
| **P1-5 `TtInference`, planner patch, planner tests, README section** | **done, verified below ("P1-5")** | `overlay/patches/0001-diffusion-planner-tt-backend.patch` (sha256 `f8ba72a367b0`); scratch harness `$TTAW_HOME/logs/p1_5/` |
| **P1-5b node-level outage rehearsal N** | **done (4 drills against the fake server, all chip-free), see "Rehearsal N results" at the end** | `scripts/autoware/outage_{rehearsal.sh,recorder.py,analyze.py}`; run directories `$TTAW_HOME/logs/aw_sim/*_planning_diffusion_planner_tt_short_{n0base,n1,n2,n4h5,n5h10}/` |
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

## P1-5: `TtInference` and the planner patch

Run on Machine 1, 2026-11-21 (system clock UTC 2026-11-20 19:57 to 20:30), container CPU only: every container `--no-gpu`, no chip, no GPU, no real server.
Everything below was run unless it says UNVERIFIED. The patch is `overlay/patches/0001-diffusion-planner-tt-backend.patch` (written by `overlay_sync.sh export`,
sha256 `f8ba72a367b0...`), built in `$TTAW_HOME/aw_ws_tt` with `overlay_sync.sh build --tests "autoware_diffusion_planner autoware_tt_client"`.

What the patch contains (all below `planning/autoware_diffusion_planner`):

| File | Change |
| --- | --- |
| `include/.../inference/tt_inference.hpp`, `src/inference/tt_inference.cpp` (new) | `TtInference : Inference` and `TtInferenceConfig{server_url, request_timeout_ms}`: checks the 15 tensors (all present, sizes of batch 1, `ego_current_state[0..3] == 0,0,1,0`), writes a stored npz, base64, builds the body by concatenation, calls `Client::predict`, parses the reply (`frame_id`, `meta.force_stop == false`, `meta.predicted_agent_rows` against the rows of `neighbor_agents_past` computed locally, `arrays.poses` `[80,7]`, `predicted_agents` `[n,80,5]`, 5 logits, finite poses and logits) and fills `[1,321,80,4]` (ego = agent 0 from x, y, cos, sin; neighbour k at agent `rows[k]+1`), `is_denormalized = true` |
| `src/diffusion_planner_core.cpp`, `.hpp` | `tt` branch of `load_model()` (throws `std::invalid_argument` for `batch_size != 1`, WARN for `dpm_solver_steps != 10`), two fields `tt_server_url`, `tt_request_timeout_ms` in `DiffusionPlannerParams` |
| `src/diffusion_planner_node.cpp` | parameters `model.tt.server_url` (default `http://tt-model-diffusion-planner-p150-default:20000`) and `model.tt.request_timeout_ms` (80), declared in code; `tt` accepted by the backend check; reload when they change under `tt`; `normalize_input_data` skipped under `tt`; no ONNX hash lines under `tt`; the three guidance services answer `success=false` |
| `CMakeLists.txt`, `package.xml`, `schema/diffusion_planner.schema.json` | the source file and the test file, `<depend>autoware_tt_client</depend>`, `"tt"` in the backend enum. No YAML edit: the two new parameters have defaults in code (`run_planning_sim.sh --backend tt` writes the `tt` values into its generated parameter file) |
| `README.md`, `test/tt_backend_test.cpp`, `test/data/{gen_tt_parity.py,tt_parity_synthetic.json}` | package README section; 21 gtests; the parity fixture and its generator |

Outside the patch: `overlay/src/autoware_tt_client/CMakeLists.txt` installs `test/fake_ttaw_server.py` and `test/data/` to `share/autoware_tt_client/test/` (the planner tests start the
fake server from there, through `AMENT_PREFIX_PATH` or `$TTAW_FAKE_SERVER`); one README line. P1-5 changed nothing else of the client (the other uncommitted client edits in the working tree are P1-4's).

### Tests (container, `--no-gpu`, `nice -n 10`, `--workers 2 --jobs 4`)

- `build --tests`: `colcon test` rc 0. Planner: `test_diffusion_planner.gtest.xml` **139 tests, 0 failures**: the 118 cases of `planner-gtest-reference.txt` are all present and PASS (the sorted
  list of their `case PASS` lines hashes to the P1-3 reference sha256 prefix `9a533ca055d21e64`), plus 21 new. 20 of the new run; `TtParityTest.NodePostprocessingEqualsTheServerOnRecordedResponses`
  skips when `TTAW_FIXTURES` is unset (the xunit summary counts it as passed; gtest says SKIPPED). Lint: `copyright` 74 (70 + the 4 new files), `lint_cmake`, `xmllint` pass; `cppcheck` is
  skipped as before (73). Client: 49 tests, 0 failures (unchanged).
- The 21 new tests: `TtInferenceTest` (12): the 15 raw tensors reach the server bit for bit (CRC32 of every tensor, `params`, `output_format`, no `Expect`, POST /predict), output assembly
  (ego and neighbours by `rows`, logits, `is_denormalized`, all other agents zero), a numpy-written reply of the real server's format, local-rows mismatch, `force_stop`, ten malformed replies (one with turn indicator logits that overflow to inf),
  normalised input or a NaN ego pose refused before any request (0 requests, 0 connections), missing/short/batch-2 tensors, constructor checks, unreachable server (errors in under 300 ms per call, then `Down`),
  recovery after `starting`, a slow server (deadline, then the drain guard with no I/O). `TtParityTest` (4): see below. `TtCoreTest` (2): the core loads `tt` with the server down,
  `run_inference` + `create_planner_output` give an 80-point trajectory equal to the reply and the raw logits reach the turn-indicator manager (`ENABLE_LEFT`); batch size 2, a bad URL are refused,
  `dpm_solver_steps` 20 loads. `TtNodeTest` (3): the real node (parameters from overrides, server on loopback): the three guidance services answer `success=false` under `tt` and `success=true`
  ("Start guidance enabled") under the default backend, `model.backend` `bogus` is refused with a message naming `'tt'`, a timeout of 0 or a `ftp://` URL fails the reload, both corrected in one call work.
  The default-backend node test runs a `tensorrt` node without model files in the `--no-gpu` container: it logs `cudaErrorInsufficientDriver (35)` and keeps running, as in P1-1.
- Parity (design section 3): made-up raw poses (3 plans: a curve, braking to a stop, a creep with the force stop disabled; cos/sin of length 0.9 to 1.08 like the network's) go through the
  server's own `trajectory_from_poses` twice (`gen_tt_parity.py`, imports the server code extract): with the tt parameters (that is the reply) and with the node defaults. The node's
  `parse_predictions` + `create_ego_trajectory` on the reply gives the server's default-parameter columns with a largest difference of 0 m (position), 0 m/s (velocity), 0 m/s^2
  (acceleration) and 1.4e-8 rad (yaw, from different `atan2` arguments); with a rotated and translated ego-to-map transform (map-sized coordinates) the ego-frame positions differ by
  1.5e-11 m. The force stop fires in one plan (`braking_to_stop`) and is correctly absent when disabled. Negative control: the node run with window 1 and threshold 0 differs from the default
  columns by more than 0.5 m/s and 0.1 m (the comparison can fail). With `TTAW_FIXTURES` set to a directory in the P1-6 layout (`<case>.inputs.npz` stored npz, `<case>.tt.response.json`,
  `<case>.default.response.json`) the same comparison runs on recorded responses; run here on files made by `gen_tt_parity.py --fixture-dir` (made up, JSON rounded to 4 decimals):
  differences 5e-5 m, 5e-5 m/s, 5e-5 m/s^2. UNVERIFIED on real recorded responses (none exist yet).
- Mutation check (design wants tests that can fail): ten deliberate defects were applied at once to the staging worktree (scratch script `$TTAW_HOME/logs/p1_5/mutate.py`), the planner rebuilt and `test_diffusion_planner` run: neighbours placed at `rows[k]` instead of `rows[k]+1` (M1), the local-rows check removed (M2), the `force_stop` guard removed (M3), the normalised-input guard removed (M4), cos/sin read from the wrong columns (M5), the logits replaced by zeros (M6), the `batch_size` check weakened to `< 1` (M7), the guidance refusal never firing under `tt` (M8), the `frame_id` check removed (M9), a timeout of 0 accepted (M10). 12 of the 21 new tests failed and every defect is caught by at least one of them (M1: `AssemblesTheOutputFromTheReply`, `ReadsTheNumpyWrittenReply...`; M2: `NeighbourRowsOfTheReply...`; M3: `ForceStopReply...`, `MalformedReplies...`; M4: `NormalisedInputsAreRefused...`; M5: `Assembles...`, `ReadsTheNumpy...`, `NodePostprocessingEqualsTheServerOnSyntheticPlans`, `TtCoreTest.Loads...`; M6: `Assembles...`, `TtCoreTest.Loads...`; M7: `OnlyBatchSizeOne...`; M8: `GuidanceServicesAnswerSuccessFalseUnderTt`; M9: `MalformedReplies...`; M10: `ConstructorChecks...`, `ParameterCallbackKnows...`); the 118 old cases still passed. The files were restored, `export` printed `patch unchanged`, and the unmutated tree was rebuilt and re-tested (last bullet of this section).

- Final state: after the mutation run the sources were restored (`overlay_sync.sh export` printed `patch unchanged`, `status` says the planner worktree equals the tracked patch) and
  `overlay_sync.sh build --tests "autoware_diffusion_planner autoware_tt_client" --workers 2 --jobs 4` was run again: exit 0, 56 packages, planner `colcon test` 294 tests (139 gtest) 0 failures,
  client 49 tests 0 failures, steps 5 and 6 pass.

### Changed lines (design 5.4; `git diff --numstat` of the patch against the pin and `git apply --numstat` agree, `export` checks it)

Counts are added + removed lines; "code" drops blank and comment-only lines (`//`, `/* */` continuation lines, `#`). Raw `-w` total 2,311 against 2,313: the one re-indented
`normalize_input_data` line. Produced by `$TTAW_HOME/logs/p1_5/count_lines.py` from the exported patch (scratch).

| Row | Content | Files | Added | Removed | Raw | Code |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | new adapter files (`tt_inference.hpp`, `tt_inference.cpp`) | 2 | 360 | 0 | 360 | 259 |
| H2 | edits in existing production files (core, node, CMake, package.xml, schema) | 6 | 70 | 9 | 79 | 74 |
| **H** | **Autoware node, production code (H1 + H2)** | 8 | 430 | 9 | **439** | **333** |
| T | planner tests (1,159), parity fixture and generator (677: 516 of them the JSON fixture, one pose row per line), README section (38) | 4 | 1,874 | 0 | 1,874 | 1,668 |
| C | `autoware_tt_client` as it is now (`wc -l`: source 1,950, tests 2,343, package files 90; README 115 not counted) | 21 | 4,383 | 0 | 4,383 | 3,768 |
| G | repository glue (`overlay_sync.sh`, `build_overlay.sh --tests`, `sim_common.sh`, `run_planning_sim.sh`, `make_tt_param.py`, ...) | | | | not measured here | |
| B1 | baseline: TensorRT backend files, pinned, live `wc -l` (269+439+159+110+112+127), NOT removed | | | | 1,216 | |
| B2 | baseline: ONNX Runtime backend files (499 + 101), the precedent for "a second backend"; not compiled in this overlay | | | | 600 | |

Against the design estimates (ESTIMATE, to be replaced by P1-8): H1 about 200 -> 360 raw / 259 code, H2 about 50 -> 79 raw / 74 code, H about 250 -> 439 / 333, T about 120 -> 1,874 (the
fixture and the 21 tests were not in that estimate), C about 570 -> 4,383 (already so in P1-4). H next to B2 (raw lines both): 439 lines (333 without blank and comment-only lines) for the TT backend in
this node against 600 for the ONNX Runtime backend.

### CUDA-free node (design 5.3, chip-free)

Harness (scratch, outside git, `$TTAW_HOME/logs/p1_5/p1_5_node_proof.sh`, results `node_proof_run3/`): a standalone planner node (`backend: tt`, `model.tt.server_url http://ttaw-p15-fake:20000`,
the parameter set of the TensorRT reference run, `use_sim_time`) in the container `ttaw-p15-node` (`--no-gpu`, `CUDA_VISIBLE_DEVICES=` empty, no `/dev/nvidia*`, workspace `aw_ws_tt`), fed by
`ros2 bag play --clock 100` of the 7 input topics of the TensorRT reference recording `ref_tensorrt/20261120T184842Z_short` (empty road, 48 s, the closed-loop TensorRT scene replayed open loop),
against the repo's fake server in the container `ttaw-p15-fake` on the `ttaw` network (replays `response_empty_scene.json`: a constant 5 m/s plan, no neighbours; a copy of it records the raw
request tensors). No simulator stack, no `run_planning_sim.sh` (it refuses while the user's `ttaw-aw-viz` runs, correctly).

- The node starts, logs `Backend tt: inference on the server ...` and `Unknown -> Up: first request succeeded` (client), and publishes: **413 trajectories of 80 points** on `.../diffusion_planner_node/output/trajectory`
  (the TensorRT reference run published 413 as well), 413 `inference_status` OK, the first ones WARN (`Map data not loaded` 1, `No input data available for inference` 71, the start-up before odometry and route).
  No `cudaError`, no `Inference will be disabled`, no `Model not loaded` in the node log.
- The server got **413 `POST /predict` and 1 `GET /health` on one kept-alive TCP connection**; bodies 1,756,457 bytes (the 1.75 MB of the design); `params` `{velocity_smoothing_window 1, stopping_threshold 0.0}`,
  `output_format npz`, all 15 tensor names.
- Built from the synthetic reply: for all 413 trajectories (paired by exact header stamp with the `/localization/kinematic_state` message of the reference bag) every one of the 80 points equals the ego position plus the
  rotation of the odometry quaternion applied to the reply's pose, largest difference 1.5e-11 m; velocity equals the reply's 5.0 m/s to 3.3e-6 m/s. (A first comparison that rebuilt the rotation from the yaw only
  differed by up to 5.6 mm because the odometry quaternion has a small roll/pitch: a flaw of the checker, not of the node.)
- RAW tensors really are sent: the recording server saw `ego_current_state[0:4]` = (0, 0, 1, 0) in all 413 requests (normalised it would start with -0.5), `ego_current_state[4]` (vx) from 0 to 4.38 m/s,
  `goal_pose` x from 0.9 to 91.4 m and lane coordinates up to 152 m (unnormalised metres), neighbour rows 0.
- Evidence that no CUDA object is created, and its limits. (1) `tt_inference.cpp.o` has no undefined symbol that mentions cuda, nvinfer or tensorrt (74 undefined symbols: std, `autoware::tt_client`,
  nlohmann, rclcpp); `libautoware_diffusion_planner_component.so` exports 9 `TtInference` symbols (`nm -DC`). It does not list `libcudart` or `libnvinfer` as NEEDED (`readelf -d`): they are loaded through `libautoware_tensorrt_common.so` (NEEDED `libcudart.so.12`, `libnvinfer.so.10`, `libnvinfer_plugin.so.10`, `libnvonnxparser.so.10`), which the component links (case A, `ldd` still shows them). The CUDA runtime calls of the component's own code are statically linked: the component has no undefined `cuda*` symbol (`nm -D --undefined-only`); `libautoware_tensorrt_common.so` has exactly one, `cudaSetDeviceFlags`. (2) The control run, the same container
  type and parameters with `backend: tensorrt`, logs `cudaErrorInsufficientDriver (35)@cuda_unique_ptr.hpp#L44` and then `Model not loaded. Inference is disabled.`, as the unmodified node did in P1-1; the `tt` run logs
  neither. In a container without a driver any CUDA runtime call that reaches the driver fails, so 413 successful inference cycles are 413 cycles without such a call. (3) `LD_DEBUG=libs` on the node process:
  the loader looks for the driver library `libcuda.so.1` **twice in the `tt` run and three times in the TensorRT run**. The two common ones are inside the initialisation of `libnvinfer.so.10` while the component
  library is loaded (same line numbers 51239 and 51720 in both loader logs; between them the loader prints `symbol lookup error: undefined symbol: InitializeInjectionCaskEnhanced`, a failed optional lookup that has no effect), i.e. before any node code runs; the third, only in the TensorRT run, is the cudart's
  lazy `dlopen` at the first `cudaMalloc` of the model constructor. So under case A the linked TensorRT libraries probe for the driver at load time even with `backend: tt` (harmless without a driver, as P1-1
  found); only a case B build (no TensorRT libraries linked) removes that. (4) NOT evidence: an `LD_PRELOAD` interposer on the `libcudart.so` entry points read 0 calls in both runs, because the CUDA runtime calls of the
  component's own code are statically linked (no undefined `cuda*` symbol in the component, see (1); CMake `find_package(CUDA)` default); that spy was dropped. A first version that also wrapped `getPluginRegistry` crashed the node at start-up (libnvinfer_plugin calls it from its
  static initialiser while class_loader `dlopen`s the component): host-side plugin registration at load, not a CUDA call.
- `inference_time_ms` median 17.7 ms (p95 19.3, max 22.7) and `processing_time_ms` median 21.6 ms are not benchmarks: the "server" is a Python fake that validates the 1.75 MB body (zip CRC32, npy headers), on a
  machine shared with a running RViz simulator and other lanes. The outage path (server detached mid-run) is P1-5b; nothing here exercised it in the node.

### Verification round (fix pass after an independent verifier)

The verifier reproduced the changed-line numbers by two routes (and `-w`), built the pinned planner plus the exported patch from scratch in a `--no-gpu` container (294 tests, 0 failures, the 118
reference cases unchanged), fed the real node 55 scripted malformed replies (no crash, every bad reply an ERROR cycle without a publication, recovery on the next good reply), and found no blocker and no
major defect. Three minor findings, all handled:

1. **Non-finite turn indicator logits were accepted** (a JSON number such as `1e39` becomes `inf` as a float; the node published and the turn signal command was 0 for about a second). Fixed:
   `parse_reply` refuses them (`the reply holds non-finite turn indicator logits`). Test: a tenth case in `MalformedRepliesAreErrorsNotCrashes`, which also checks the message.
2. **The raw-input guard let a NaN ego pose through** (`abs(NaN - 0) > eps` is false). Not reachable from the node (`check_input_map` runs first); fixed anyway, one expression
   (`!(abs(x - raw) <= 1e-4)`); the message now says "looks normalised or is not finite". Test: a NaN in each of the four positions is refused before any request (0 requests, 0 connections), in
   `NormalisedInputsAreRefusedBeforeAnyRequest`.
3. **Wording about the CUDA libraries** (README said both "links `libcudart`, `libnvinfer*`" and "links the CUDA runtime statically"). Measured again in a `--no-gpu` container: the component has NO
   `libcudart`/`libnvinfer` in its NEEDED list (`readelf -d`) and no undefined `cuda*` symbol; `libautoware_tensorrt_common.so` NEEDs `libcudart.so.12`, `libnvinfer.so.10`, `libnvinfer_plugin.so.10`,
   `libnvonnxparser.so.10` and has exactly one undefined `cuda*` symbol, `cudaSetDeviceFlags`; `ldd` of the component lists the three through it. Reworded here and in the one design 5.3 sentence about the interposer.

Checks after the fixes (all `--no-gpu`, `nice -n 10`, `--workers 2 --jobs 4`):
- Mutation check of the two new guards (scratch `$TTAW_HOME/logs/p1_5/fix/mutate_fix.py`): M11 logits guard removed, M12 ego guard back to the old form. `overlay_sync.sh build --tests autoware_diffusion_planner`:
  `test_diffusion_planner.gtest.xml` 139 tests, 2 failures (`MalformedRepliesAreErrorsNotCrashes` at the `non-finite logits` case, `NormalisedInputsAreRefusedBeforeAnyRequest` at the NaN case; colcon's summary
  line prints 3 failures), the other 137 pass, the 118 reference cases all PASS. Sources restored (no `if (false)` left), `export` rebuilt the patch.
- Final unmutated rebuild and tests: exit 0, planner 294 tests 0 failures (139 gtest, 118 reference cases PASS, sorted-list sha256 prefix `9a533ca055d21e6435b8` = reference, 21 new PASS of which one needs
  `TTAW_FIXTURES`), client 49 tests 0 failures. `overlay_sync.sh export` proved the new patch (`f8ba72a367b0`, 2,525 lines) applies to the pristine pin and reverses; the two line counts agree; a second `export` says `patch unchanged`.
- CUDA-free node proof repeated with the final binary (`p1_5_node_proof.sh run4`, results `node_proof_run4/`): 413 trajectories of 80 points, largest position difference to the synthetic reply 1.5e-11 m, 413 OK
  `inference_status`; the fake server saw 413 `POST /predict` + 1 `GET /health` on one connection, 1,756,457-byte bodies, `ego_current_state[0:4]` = (0, 0, 1, 0) in all 413; no `cudaError`, `Inference will be disabled` or
  `Model not loaded` in the `tt` node log; the TensorRT control again logs `cudaErrorInsufficientDriver (35)` and `Model not loaded`; `libcuda.so.1` lookups 2 (`tt`) against 3 (TensorRT), as before.
  `inference_time_ms` median 18.0 ms (a Python fake, not a benchmark).
- Not repeated: the 4x flake loop of the `Tt*` tests (they passed in both clean full runs of this round; the mutated run failed only the two tests named above).

### NOT run (UNVERIFIED), and deviations from the design

UNVERIFIED: anything against the real server (the `output_format: npz` reply layout is read from `SRV/ttaw/outputs.py` and matches the committed fixtures, it was not observed); the parity test on
recorded real responses; the node-level outage rehearsal and the downstream reaction (P1-5b); `run_planning_sim.sh --backend tt` end to end (it refuses while the user's `ttaw-aw-viz` runs; needs P1-5b's
window); `BUILD_TESTING=ON` on a machine with a GPU. The unit tests read a synthetic `diffusion_planner.param.json`; in the node harness the node read the real v5.0 file under `$AUTOWARE_DATA` (it loaded;
its log line `Loaded args_path= (hash=<failed to open>)` is an upstream quirk: the node logs its own never-resolved copy of the path).

Deviations from the design (small): (1) the two parameters are not in the schema or any YAML, only the enum value (design 2 already said so; they are documented in the package README section);
(2) the client's CMake installs its fake server for the planner tests (3 lines, not in the design); (3) the node's guidance refusal is one helper in the anonymous namespace of `diffusion_planner_node.cpp`
called from the three handlers; (4) `TtInference` does not set `expected_model` (empty = accept any): the reply shapes, `frame_id` and the row cross-check guard the contract, and the model name of other chip
layouts is not known yet; (5) the build ran with `--workers 2 --jobs 4` because the user's RViz simulator `ttaw-aw-viz` was running throughout (design 6 calls the reduced-load form an owner decision; no
simulator-affecting effect was looked for, load average stayed below 2.5); (6) the CUDA-free proof used a standalone node on a replayed bag instead of `run_planning_sim.sh` (task text allowed it; the script
refuses next to another `ttaw-aw-*` container by design).

Final state of `aw_ws_tt`: planner patched with the tracked patch (`overlay_patch.sha256` says the worktree equals it), client synced, built with `BUILD_TESTING=ON` for those two packages (a later plain `build`
flips them back to OFF), `overlay_test_result.txt` holds the last `--tests` result.

## Client (P1-4), rehearsals and chip window (P1-5b, P1-6, P1-7), measurements (P1-8)

Empty on purpose: each item adds its section here with the command that produced every number (design P1-8: every number in the docs cites the run). P1-5b has its section below ("Rehearsal N results").

## Rehearsal N results

Work item P1-5b (design 7.3, "Node-level rehearsal N"). Run on Machine 1, 2026-11-21 (system clock UTC 2026-11-20 21:08 to 21:28), container CPU only: every container `--no-gpu`
(each `provenance.txt` says `gpu: none`, `CUDA_VISIBLE_DEVICES in container: []`, `nvidia device nodes in container: []`), no chip, no GPU, no real server, no `ttserve.sh`. The planner is the P1-5
patch (`overlay/patches/0001-diffusion-planner-tt-backend.patch`, sha256 `f8ba72a367b0`; `BASELINE: NO (planner patched ...)` in every provenance) built in `aw_ws_tt`. Everything below was run unless it
says UNVERIFIED. All numbers come from the run directories `$TTAW_HOME/logs/aw_sim/<UTC>_planning_diffusion_planner_tt_short_<label>/` (labels `n0base`, `n1`, `n2`, `n4h5`, `n5h10`; each holds
`outage_report.txt` and `outage_report.json` made by `outage_analyze.py`, plus `launch.log`, `recorder.jsonl`, `drill.txt`, the fake server's own request records `drill_fake_stats_*.json`,
`provenance.txt`, `drive.json`).

### What was run

New scripts (repository glue, row G; the design's "scripts for P1-5b" did not list them): `scripts/autoware/outage_rehearsal.sh` (the whole sequence), `outage_recorder.py` (in the simulator container: timestamps of
the planner's trajectory and candidate-trajectory topics, `/planning/trajectory`, the control command, ego speed, `inference_status` and the other diagnostics, MRM and operation-mode state; it only listens),
`outage_analyze.py` (host: the numbers below). Command lines (the first is the baseline without a drill, `n1` is the primary run, the others vary the hold):

```
source scripts/env.sh
export TTAW_SIM_ALLOW_OTHER_STACKS=1        # the owner's idle ttaw-aw-viz was running (deviation 2 below)
scripts/autoware/outage_rehearsal.sh --no-drill --label n0base --settle 15
scripts/autoware/outage_rehearsal.sh --hold 8  --settle 25 --drive-timeout 80 --label n1
scripts/autoware/outage_rehearsal.sh --hold 8  --settle 25 --drive-timeout 75 --label n2
scripts/autoware/outage_rehearsal.sh --hold 5  --settle 25 --drive-timeout 75 --label n4h5
scripts/autoware/outage_rehearsal.sh --hold 10 --settle 25 --drive-timeout 75 --label n5h10
```

Sequence of one run: (1) the P1-4 fake server (`overlay/src/autoware_tt_client/test/fake_ttaw_server.py`, replaying `data/response_empty_scene.json`, no neighbours, a 5 m/s plan) in the container
`ttaw-p15b-fake` on the `ttaw` network; (2) `run_planning_sim.sh --backend tt --no-gpu --route short --ws $TTAW_HOME/aw_ws_tt --tt-url http://ttaw-p15b-fake:20000 --name ttaw-p15b-psim --label <label>
--drive-timeout <s>` in the background (stack start, `/health` check from inside the container, parameter file, launch, initialise, route, engage and drive by `drive_planning_sim.py`); (3) the recorder in the simulator container;
(4) trigger: the ego has been faster than 3 m/s for 1 s (4.00 to 4.03 m/s in all four drills; a 25 s fallback after the engage was never needed); (5) the drill, from the host, on the fake container: `docker network disconnect ttaw ttaw-p15b-fake`,
stamp `date -u +%s.%N` when the command returns, hold measured from that stamp, `docker network connect ttaw ttaw-p15b-fake`, stamp when it returns (design 7.3 definitions); `docker inspect`, the fake's own counters, a loopback `/health` inside the fake container and
the simulator container's own view (name lookup, TCP connect to the old address) are taken before, in the middle of the hold, at its end and after; (6) 25 s more of observation, the drive runs to its timeout, `run_planning_sim.sh` stops the stack and removes its container, the script removes the fake container;
(7) `outage_analyze.py`. Client log lines carry the logger's wall-clock stamp, the recorder uses `time.time()`, the drill stamps use `date`: one host clock.

Deviations from the P1-5b row and the design text (all small; the sequence and commands are the designed ones):
1. Container names `ttaw-p15b-fake` (design: `ttaw-fake-dp`) and `ttaw-p15b-psim` (design default: `ttaw-aw-psim-tt`): the task rule is `ttaw-<item>-<something>`.
2. `run_planning_sim.sh --backend tt` refuses while another `ttaw-aw-*` container runs, and the owner's RViz session `ttaw-aw-viz` (a planning stack with the diffusion planner from `aw_ws`, started 04:12 KST) was running and idle (`docker stats` 0.00 % CPU, host load average 0.4 to 1.0
   before the runs) for the whole task. I added the opt-in `TTAW_SIM_ALLOW_OTHER_STACKS=1` to `run_planning_sim.sh` (the default stays "refuse"; with it set the script prints a warning and goes on), started the stack next to it and never touched it. Each container has its own network
   namespace and DDS runs on its loopback, so the two stacks do not see each other. Load during the four drills (1-minute average, sampled every 5 s): 0.5 to 2.1, so nothing like the load of the second logging stack of `SC:53-55`; the effect on the owner's session was not measured but it showed no CPU use
   before or after. Design 6 makes a second stack next to a running simulator an owner decision (default: no): the owner should confirm or revert this deviation.
3. Holds 5 s and 10 s were added to the designed 8 s (two runs each of 8, one of 5, one of 10): with the 8 s hold the next backoff probe falls 1.9 s after the reconnect (see below), so 8 s alone would only sample the worst case of the recovery time.
4. `--drive-timeout 75` to `80` (default 240): the replayed plan never makes the vehicle arrive (below), so the drive ends at its timeout. A run labelled `n3` (hold 8) was stopped by me before its trigger so that the holds 5 and 10 could be used instead; its directory was deleted.

### Baseline run without a drill (`n0base`)

The loop works against the fake server: `Unknown -> Up: first request succeeded` at the stack start, 939 candidate trajectories of 80 points in the 94 s of the run, `inference_status` WARN `No input data available for inference` (82 messages) until
the first request and OK for all 939 messages after it, the planning validator answered `validated.` in all its statuses, no `process has died`, no `cudaError`, no `Inference will be disabled`. The vehicle moved (engaged, 4 m/s about 5.6 s later, v_max 4.53 m/s) but did
not follow the route to ARRIVED: `drive.json` criterion `DISTANCE_ONLY`, 363.9 m travelled in 90 s, and its odometry log shows a heading change of 5.28 rad and a loop about 106 m across: the synthetic plan curves to the left (yaw 0 to 0.64 rad over its 80 points at 5 m/s) and is
re-anchored to the ego at every cycle, so the ego circles. So "synthetic replies that make the vehicle move are not needed" held in the sense that matters: the vehicle moves at about 4.4 m/s when the outage starts, which is what the downstream chain needs to react to. It is not a
driving test and ARRIVED is not a criterion (design P1-5b).

### Drill results

Definitions of design 7.3. `T0` is the stamp of `docker network disconnect` (returned), `T1` that of `docker network connect`. Times with a sign are seconds after `T0`.

| Run | hold T1-T0 | detection delay (`Up -> Down` - T0) | recovery (`Down -> Up` - T1) | logged outage (probes) | `inference_status` first ERROR / last ERROR / first OK | planner trajectory gap (last before, first after) |
| --- | --- | --- | --- | --- | --- | --- |
| `n1` | 8.154 s | 0.370 s | 1.927 s | 9.71 s (7) | +0.050 / +9.970 / +10.085 s | -0.117 / +10.085 s (10.20 s) |
| `n2` | 8.155 s | 0.311 s | 1.868 s | 9.71 s (7) | +0.010 / +9.911 / +10.027 s | -0.174 / +10.026 s (10.20 s) |
| `n4h5` | 5.141 s | 0.349 s | 0.718 s | 5.51 s (5) | +0.028 / +5.748 / +5.864 s | -0.139 / +5.864 s (6.00 s) |
| `n5h10` | 10.220 s | 0.277 s | 1.869 s | 11.81 s (8) | +0.076 / +11.976 / +12.093 s | -0.209 / +12.093 s (12.30 s) |

- Detection delay 0.277 to 0.370 s (design: within 1 s, estimate 0.3 to 0.5 s). Recovery 0.718 to 1.927 s against the design bound of 2 s plus one 100 ms cycle = 2.1 s: met in all four, with 0.17 s to spare in the worst. With the designed 8 s hold the recovery is deterministic
  (1.93 and 1.87 s): the probes fall at about +0.67, +1.17, +2.07, +3.77, +5.87, +7.97 and +10.07 s (intervals 0.3, 0.5, 0.9, 1.7, 2.1, 2.1 s = the 0.2 to 2 s backoff plus one 100 ms cycle), and the reconnect at +8.15 s lands 0.2 s after the +7.97 s probe, so the next one comes 1.9 s later;
  the hold of 5 s lands 0.7 s before the +5.87 s probe (recovery 0.72 s). The recovery time is the time to the next scheduled probe: anywhere from about 0 to 2.1 s depending on where the reconnect falls, and the 8 s hold of the real drill samples the upper end.
- Cross-check of 7.3: logged outage = hold + recovery - detection delay within 0.003 s in all four (n1: 8.154 + 1.927 - 0.370 = 9.711 s against 9.71 s logged; n4h5: 5.510 against 5.51; n5h10: 11.812 against 11.81).
- The client logged exactly three lines per run (`Unknown -> Up` at the start, `Up -> Down`, `Down -> Up`), never `still Down`; the node's own `Inference failed` WARN is throttled (2 lines in n1). `Up -> Down` reads `unreachable: Could not resolve host: ttaw-p15b-fake (Temporary failure in name resolution) (3 failure(s) in a row)`.
- First second of the failure in `n1` (the `inference_status` ERROR messages, one per cycle): +0.05 s `timeout: no reply within 80 ms` (the request in flight when the path went away; the first ERROR comes 0.01 to 0.08 s after the stamp in the four runs), +0.07 and +0.17 s `backoff: draining after a timeout, 181 ms left` (the drain
  guard, not counted as failures), +0.29 s `unreachable: connect timed out (Connection timeout after 20 ms)` (the one and only connect timeout), +0.37 s `unreachable: Could not resolve host` (third failure: Down). From then on every probe fails at once with the same name-resolution error: Docker's DNS no longer knows the disconnected container
  (inside the hold the simulator container saw `ttaw-p15b-fake: Temporary failure in name resolution` and `172.18.0.2: timed out`). The design text expected "connect timeout"; it is the first failure after the timeout, not the steady state (corrected in design 7.3).
- Recovery: the first probe after the reconnect found `/health` ok, the predict of the same call succeeded on probation and `Down -> Up` was logged (`n1`: probe `GET /health` at +10.070 s, `Down -> Up` at +10.081 s, first `inference_status` OK 4 ms later at +10.085 s). From there 558 to 630 messages, none of them not OK. No restart of the node: one
  `process started` line for the planner and no `process has died` in `launch.log` of any run. `inference_status` is therefore ERROR on every failed cycle (101, 100, 59, 120 messages in the four drills) and OK again with the first successful cycle (the file-based claim of design 4.5 holds).
- The node never blocked: the interval between consecutive `inference_status` messages from 0.5 s before the disconnect to 3 s after the reconnect has median 0.100 s and maximum 0.165 to 0.167 s (a timeout cycle of 80 ms plus the rest of the cycle).

### The fake server's side

- No request of the node's client (User-Agent `autoware_tt_client/0.1`) reached the fake between the two stamps in any run: 109, 104, 110 and 110 requests before, 0 inside, 234, 235, 246 and 235 after the reconnect stamp. Its counters stood at 108 `predict_count` in the middle and at the end of the hold (`n1`). The only request inside
  the hold is this script's own loopback `/health` probe, which answered `{"status": "ok", ...}`: the fake kept running and kept answering on its loopback while it was off the network.
- `docker inspect` before, inside the hold, at its end, after and at the end of the run: the same container id and `StartedAt` (`n1`: `c5436429b3e6...`, `2026-11-20T21:11:14.457Z`), `running=true`, `RestartCount 0`; networks `ttaw:172.18.0.2` before, none inside the hold, `ttaw:172.18.0.2` after (the reconnected container kept its address; the `ttaw`
  network held two other containers, `ttaw-aw-viz` 172.18.0.3 and the simulator 172.18.0.4, so the address could in principle have been taken: this answers the IP question of design 4.3 for a fake container; whether it holds for the real server container is for P1-7 run B).
- After the outage the client used a NEW TCP connection (connection id 4 for all its requests before the outage, id 6 after, `GET /health` then `POST /predict`, in all four runs): design 4.3 (handle dropped on `Up -> Down`) as designed.
- STALE REQUEST (new observation): in all four runs one complete `POST /predict` of 1,756,457 body bytes arrived at the fake on the OLD connection (id 4) after the reconnect, at +13.092 s (`n1`, 4.94 s after the reconnect), +13.118 s (`n2`), +6.360 s (`n4h5`, 1.22 s after) and +12.803 s (`n5h10`, 2.58 s after) - while the client was already
  recovered and sending on connection 6 every 100 ms. It can only be the request the client abandoned at the start of the outage (the one that timed out at +0.05 s): the client sent no other POST that did not arrive. The arrival times sit on the kernel's retransmission ladder (about 6.2 s and 12.6 s after the first transmission), so the most likely
  mechanism is TCP retransmission of the unacknowledged data of the socket the client closed on `Up -> Down`; I did not trace it (no `ss`/`tcpdump`). It is harmless here (the fake serves in 1 ms and the reply goes to a closed socket) but the real server would decode 1.75 MB and run the device for it (V5: an abandoned request
  still runs): P1-7 run B will see one extra `/predict` in the server log 1.2 to 5 s after the reconnect, up to one device slot in front of a live request. This is an artefact of `docker network disconnect` (a stopped or restarted server resets the old connection instead).

### What the downstream chain did (the point of rehearsal N)

The trajectory selector of this Autoware version is an empty group (`TODO` in `diffusion_planner.launch.xml`), so the chain is planner -> `trajectory_modifier` -> `planning_validator` -> `/planning/trajectory` -> control, and nothing holds or re-publishes a plan. In the four drills (times after `T0`; `n1` first, the others in brackets):

| Step | `n1` | `n2` | `n4h5` | `n5h10` |
| --- | --- | --- | --- | --- |
| last `/planning/trajectory` before the outage | -0.109 s | -0.164 s | -0.130 s | -0.201 s |
| `topic_state_monitor_scenario_planning_trajectory` ERROR (`/planning/trajectory topic is timeout`) | +0.98 s | +0.84 s | +0.87 s | +0.82 s |
| MRM `MRM_OPERATING` / `EMERGENCY_STOP` (`/system/fail_safe/mrm_state`; `mrm_handler`: `EMERGENCY_STOP is operated.`) | +1.06 s | +0.93 s | +1.02 s | +0.92 s |
| ego speed below 0.1 m/s (was 4.44 to 4.45 m/s at `T0`) | +3.83 s | +3.72 s | +3.78 s | +3.71 s |
| MRM `MRM_SUCCEEDED` | +3.86 s | +3.73 s | +3.82 s | +3.72 s |
| first new `/planning/trajectory` | +10.094 s | +10.035 s | +5.872 s | +12.102 s |
| MRM back to `NORMAL` / `NONE` (`EMERGENCY_STOP is canceled.`) | +11.16 s | +11.04 s | +6.92 s | +13.12 s |
| ego speed 5 s after `Down -> Up` | 3.67 m/s | 3.72 m/s | 3.70 m/s | 3.70 m/s |

- No candidate trajectory, no output trajectory of the planner, no `trajectory_modifier` output and no `/planning/trajectory` message between the stamps (0 of 0 in all four; the gap of every one of these topics is the planner's gap in the table above). The control command topic kept publishing throughout (485 messages
  between the stamps in `n1`): the controller did not stop on a missing trajectory by itself.
- The response is the stack's own safety net, not the planner's: the component state monitor watches `/planning/trajectory` with `timeout: 1.0` (`autoware_launch/config/system/component_state_monitor/topics.yaml`, module `planning`), its ERROR enters the diagnostic graph (`config/system/diagnostics/planning.yaml`, `topic_rate_check/trajectory`),
  and the MRM handler starts an emergency stop (the enums are those of `MrmState.msg` in the image; the chain monitor -> graph -> handler is read from the config and from the log lines, not traced message by message). The ego decelerates (command up to -2.5 m/s^2) to a stop in about 3.8 s and holds still (command -1.5 m/s^2)
  for the rest of the outage. `vehicle_cmd_gate` logs `Emergency!` and `autoware_operation_mode_transition_manager` logs `Subscribed trajectory is timed out.` meanwhile; the `VehicleCmdFilter` jerk-limit ERROR lines are the stock noise of `sim_error_summary`.
- Recovery is automatic and takes about 1 s after the first new trajectory: the monitor returns to OK, the MRM to `NORMAL`, and the ego accelerates again with +1.0 m/s^2 commands (4.17 m/s command, 4.5 m/s ego by +16 s in `n1`). The operation mode stayed `AUTONOMOUS` throughout (no `STOP`), `is_autonomous_mode_available` blinked true for 0.12 s after the MRM cleared (it also goes false about 1.4 s after every engage, in
  the baseline too). In the window from the disconnect to the reconnect plus 8 s the only diagnostics status of the recorded set (planning validator 19 statuses, control validator 9, trajectory follower, topic state monitors, `inference_status`) that changed besides `inference_status` is `topic_state_monitor_scenario_planning_trajectory`
  (`n4h5` also shows its WARN at +5.88 s, the rate check right after the trajectories return, then OK at +6.77 s). The planning validator itself never left OK (it validates on arrival of a trajectory, so it has nothing to flag while none arrives).
- So for an outage longer than about 1 s the stack stops the vehicle with an emergency stop and resumes by itself about 1 s after the planner is back. An outage shorter than the 1 s monitor timeout was not run (the shortest hold was 5.1 s). This is the information design 4.5 asked for before deciding on hold-last-trajectory; the policy is NOT changed here (the owner's call, 8.1 item 3).

### Stack survival and cleanup

0 `process has died` lines, 0 `cudaError` / `Inference will be disabled` / `Model not loaded` lines, one `process started` line for the planner node in each of the four drill runs; `launch_errors.txt` of the runs has the same two stock lines as the baseline run (`aggregator_node: Mode path not found: 1002 /autoware/modes/autonomous/available`, `VehicleCmdFilter` messages). After every
drill the drive ran to its timeout (`drive.json` `drive_s` 80.1, 75.1, 75.1 and 75.1 s; the last timestamped line of `n1`'s `launch.log` is 65 s after the reconnect) and the stack stopped normally through the script's trap. `run_planning_sim.sh` exited 1 in all four (criterion `DISTANCE_ONLY`, not ARRIVED: expected, see the baseline paragraph).
All containers I started (`ttaw-p15b-fake`, `ttaw-p15b-psim`, once each per run) are removed; `docker ps -a` shows only the owner's `ttaw-aw-viz`, untouched. `aw_ws` (the baseline workspace) was not mounted by any of my containers (`ws:` in every `provenance.txt` is `aw_ws_tt`); outside `ros_log` no entry of
`aw_ws` is newer than 05:00 KST and it still has 24,674 entries (the owner's `ttaw-aw-viz` keeps writing its own logs into `aw_ws/ros_log`). The hash of `find aw_ws -maxdepth 2 ...` quoted in earlier sections could not be reproduced with any locale (my shell gave `d4c938627ae3c549` with `en_US.UTF-8` sort and `1bd59b0f94d7ee0c` with `C`), so this check
is by entry count and modification times, not by that hash.

### Not shown (UNVERIFIED) and what run B has to confirm

- Everything about the REAL server: its latency and device, the real holder and chip flock under `docker network disconnect` (only the `flock -n` checks of run B can show them), the loopback publish, the real container's address after the reconnect, and the cost of the stale request on the real device. The downstream reaction was seen with a synthetic constant plan that makes the ego circle; with a real plan the ego
  state at the outage differs, the stop and resume behaviour of the stack should not (it reacts to the missing topic, not to the plan content), but that was not shown.
- Outages shorter than the 1 s topic timeout, an outage that starts at standstill, and a real `ttserve.sh stop`/`start` (excluded by the design).
- The stale-request mechanism (retransmission) is inferred from the arrival times, not traced.
- The measured recovery depends on where the reconnect falls in the backoff cycle (0 to 2.1 s); four samples cover three phases, not the distribution.
- For P1-7 run B: the same `outage_rehearsal.sh` steps apply (replace the fake by the real container name and add the `flock -n` checks); expect the emergency stop of the table above, one stale `/predict` in the server log after the reconnect, and a recovery of about 1.9 s with the 8 s hold.
