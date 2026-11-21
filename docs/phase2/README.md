# Phase 2: TT versus TensorRT, planning cycle, dummy scenes - results page

Written 2026-11-21 for `PLAN.md` Phase 2 on Machine 1 (RTX 5090 + one shared p150a), from the RAW artifacts of the chip window `p2_w2`
(2026-11-21 03:51Z to 05:01Z, one server session). Everything below was observed in that window unless it says "not shown" or UNVERIFIED.

Notation: `S` = the session directory `$TTAW_HOME/logs/phase2/p2_w2` (`/home/deepgadget/ttaw-phase0/logs/phase2/p2_w2`). "Source:" lines name files relative to `S`.
"TT" = `backend: tt` (Tenstorrent server), "TRT" = `backend: tensorrt`. All times are UTC unless marked.

## Status

| Item | State | Where |
| --- | --- | --- |
| Chip window p2_w2: 6 open-loop replays, 3 comparisons, 12 closed-loop runs, 16 scene runs, report | done; every stage exit 0, every run attempt 1, no retry; server stopped by SIGTERM, chip released cleanly | sections 2, 8 |
| Exit condition (destinations completed, planning period kept, GPU hidden) | **met** (case A): 6 of 6 TT closed runs ARRIVED, 10 Hz kept 6 of 6, GPU hidden 14 of 14 TT runs (6 closed, 8 scenes) | section 10 |
| Checkbox 1: same map and routes, TRT and TT, compare trajectories | done and ticked; TT is close to TRT but not equal to it (small systematic difference above the TRT run-to-run noise) | sections 4, 5 |
| Checkbox 2: planning cycle with the server round trip, 10 Hz | done and ticked; node cycle 43.5 to 43.7 ms median (46.0 ms max) of 100 ms | section 6 |
| Checkbox 3: dummy cars and pedestrians, stop and avoid behaviour | done and ticked; behaviour observed on both backends, the stationary car in the lane is NOT avoided by either | section 7 |
| Chip-window report corrections and statements of Phase 0 and 1 changed by these data | 3 corrections of the chip-window report (section 1), small edits in `PLAN.md` and `docs/` (section 11) | sections 1, 11 |

## 1. Sources, and how the numbers were checked

Read for this page: `report.md` and `report.json` (made by `phase2_report.py`), `manifest.json`, `commands.txt`, `orchestrator.log`, `stage_times.txt`, `preflight.txt`, `console/*`,
`host/*` (load, `tt-smi` before and after, `ttserve_stop.txt`), every run directory under `runs/` and `scenes/` (`drive.json`, `drive_odom.csv`, `launch.log`, `provenance.txt`, `obs_*.json`),
`replay/*` (`summary.txt`, `provenance.txt`, `cmp_*/compare.md`, `compare.json`, `csv/*.csv`, the long TT replay bag for its diagnostics), the reference recordings under
`$TTAW_HOME/logs/ref_tensorrt/` and the server's own container log (`$TTAW_HOME/logs/ttserve_tt-model-diffusion-planner-p150-default_20261121T050118Z.container.log`, with timestamps).

**Recomputed independently** (`S/writeup/p2_writeup_recompute.py`, numpy only, does not import the report code; output `S/writeup/recompute_output.txt`): the closed-loop table, rates and timing
statistics (from `drive.json`), the path similarity of every pair (own point-to-polyline implementation: it reproduces the report's Hausdorff, mean nearest-point distance and `t_arrive` for all pairs),
the arrival geometry, the replay statistics from the CSV files, the server access-log statistics and the host load. They agree with `report.md` and `compare.md`; where they add something it is marked
"write-up recomputation" below.

**Corrections to the chip-window agent's report** (data, not instructions; the raw files above decide):

1. Server request count. The agent's "10,114 POST /predict, all 200" includes 126 POSTs of the owner's RViz session (source address 172.18.0.2, last one 03:51:12Z, the moment that session was stopped).
   The server's own container log has **9,988 POST /predict and 56 GET /health inside the window (57 if the health check made by `ttserve.sh stop` at 05:01:18Z is counted), all 200** (replay 2,386, closed loops 3,790, scenes 3,812), and 0 non-200 lines in its whole life since
   2026-11-21T01:49:55Z (80,384 access lines).
2. The second mixed-scene timeout (04:46:24Z) is not "in the scene": the stack shutdown (SIGINT `signal_handler` lines of the other nodes) had started 90 ms before it, after `obstacle_scenario.py` had finished
   with exit 0 (section 8, anomaly 2).
3. Node inference maximum of the TT closed loops: **40.8 to 42.2 ms**, not 41.4 to 42.2 (the short r2 run's maximum is 40.76 ms). Hausdorff TT versus TRT over pairs where both ARRIVED is **0.19 to 0.30 m**; the agent's
   upper end 0.32 comes from pairs with the TRT run that did not arrive (0.312 and 0.318 in the per-pair table of `report.md`).

`report.md` and `phase2_report.py` do not cover the replay stage; the open-loop results (section 4) exist only as `replay/cmp_*/compare.md` and `compare.json`.

## 2. What was run

### 2.1 Timeline

| Time (Z) | What | Result |
| --- | --- | --- |
| 03:51:12 | `docker stop -t 30 ttaw-aw-viz` (the owner's idle RViz session, required by the one-stack rule) | exit 0; the container is left `Exited (143)`, not restarted, not removed |
| 03:51:15 | `phase2_matrix.sh --session p2_w2 preflight`: froze `scripts/` to `$TTAW_HOME/tmp/frozen_p2_p2_w2/scripts` (68 files) | ok |
| 03:52:12 to 04:04:14 | replay stage: 6 replays (route x backend), then 3 comparisons | all rc 0 |
| 04:04:47 to 04:32:12 | `phase2_matrix.sh closed`: 12 runs | exit 0; 11 ARRIVED, 1 `bad_result` |
| 04:32:26 to 05:00:24 | `phase2_matrix.sh scenes`: 16 scene runs | exit 0 |
| 05:00:33 | report (`phase2_report.py`) | `report.md`, `report.json`; exit condition PASS |
| 05:01:18 | `scripts/tt/ttserve.sh stop diffusion-planner` | SIGTERM honoured, "clean shutdown 1.4 s", holder exit code 0; container removed, chip flock free, `fuser` empty, port free, `tt-smi -s` after = same board and firmware, 0 kernel-log lines |

Source: `stage_times.txt`, `replay/stage.log`, `orchestrator.log`, `host/ttserve_stop.txt`. The server container itself had been running since 01:49:55Z (started earlier with `ttserve.sh start diffusion-planner --attach-net ttaw`)
and served the owner's RViz session until 03:51:12Z.

### 2.2 Commands

```
source scripts/env.sh                                   # real rootless Docker
docker stop -t 30 ttaw-aw-viz
scripts/autoware/phase2_matrix.sh --session p2_w2 preflight
# replay stage, by hand from the frozen copy F=$TTAW_HOME/tmp/frozen_p2_p2_w2/scripts/autoware, one container ttaw-p2-replay at a time (removed after each)
#   $F/replay_bag.sh $TTAW_HOME/logs/ref_tensorrt/<run> --backend tensorrt|tt --out $S/replay/<route>_<backend>      (tt: --tt-url default = the real server on the network ttaw)
#   $F/replay_bag.sh --compare ... --out $S/replay/cmp_<route> --replay trt=<tensorrt out dir> --replay tt=<tt out dir>
scripts/autoware/phase2_matrix.sh --session p2_w2 --resume --load-wait 300 closed
scripts/autoware/phase2_matrix.sh --session p2_w2 --resume --load-wait 300 scenes
scripts/autoware/phase2_matrix.sh --session p2_w2 ... report                  # stage `report`; its flags are not in commands.txt
scripts/tt/ttserve.sh stop diffusion-planner
```

The replay command lines are reconstructed: the wrapper that ran the six replays is not recorded (each `replay/<run>/command.txt` holds only the script path). The container command of the compare step
is exact (`replay/cmp_<route>/compare_command.txt`). The reference runs are `ref_tensorrt/20261120T184842Z_short`, `20261120T185159Z_medium`, `20261120T185435Z_long`.
Per run of the closed-loop stage (exact lines in `commands.txt`; `SIM_LOG_ROOT=$S/runs TTAW_SIM_ALLOW_OTHER_STACKS=0`):

```
run_planning_sim.sh --planner diffusion_planner --backend tensorrt --route R --label p2_tensorrt_R_rN --name ttaw-p2-sim --drive-timeout 240 --wait 150
run_planning_sim.sh --planner diffusion_planner --backend tt      --route R --label p2_tt_R_rN       --name ttaw-p2-sim --drive-timeout 240 --wait 150 --no-gpu --ws $TTAW_HOME/aw_ws_tt
```

Order: for each route and repeat TRT first, then TT (interleaved): short r1 to r3, medium r1 and r2, long r1. A fresh container (`ttaw-p2-sim`) and stack for every run, one stack at a time. Scenes, per scene and backend:

```
run_obstacle_scenes.sh --backend tensorrt|tt --scenes SCENE --out-dir $S/scenes/<backend> --name ttaw-p2-scene --label-prefix p2 --timeout 120 --stuck 15 --wait 150 --seed 20261121 \
                       --traffic 10 --traffic-wait 60 [tt: --ws $TTAW_HOME/aw_ws_tt --server-container tt-model-diffusion-planner-p150-default]
```

Scene order none, peds, cars, mixed, blocked, ped_block, lead_slow, traffic, TRT then TT each. Scene geometry and objects: header of `scripts/autoware/obstacle_scenario.py` (route short; `traffic` = `rviz_assist.py` with 10 roaming IDM cars, seed 20261121, no RViz).
New tools of this phase (all in `scripts/autoware/`, untracked at the time of writing): `phase2_matrix.sh`, `phase2_report.py`, `replay_bag.sh`, `replay_inside.sh`, `replay_planner.launch.xml`,
`compare_trajectories.py`, `test_compare_trajectories.py`, `run_obstacle_scenes.sh`; one existing script edited: `drive_planning_sim.py` (+2 -1 lines: `period_ms_p99`, `n_over_110ms` and `p99` in `drive.json`).
The frozen copy equals the repository `scripts/` today (`diff -rq`, `__pycache__` aside).

### 2.3 Environment and provenance

| Item | Value | Source |
| --- | --- | --- |
| Host | Machine 1: 32 CPUs, Ubuntu 22.04.5, kernel 6.8.0-149, 124.9 GB RAM; rootless Docker 28.5.2; `net.core.rmem_max` 2147483647 (the owner's sysctl is in place); CPU governor **powersave**, not changed (needs sudo); DDS unicast (`cyclonedds_ttaw_unicast.xml`) | `preflight.txt`, `host/ttsmi_pre.json` |
| GPU | RTX 5090, driver 580.126.18, no compute process at preflight | `preflight.txt` |
| TT hardware | Blackhole p150a, firmware bundle 19.15.0.0, TT-KMD 2.11.0, tt-smi 6.7.0; `tt-smi -s` read once while the server held the chip (allowed read-only check; no effect seen) | `host/ttsmi_pre.json`, `host/ttsmi_post.json` |
| Image | `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0` sha256 `75e7721965fd8efb07bb70a98a4904436529f2447d11018d7cf884dbe342a9f3`; `ros-humble-demo-nodes-cpp` installed by apt inside each container (the derived image was not used) | `runs/*/provenance.txt` |
| Sources | autoware_universe `9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd`, autoware_launch `f8385426f76769c2c6b7701f20705408bd9e9ff0`; sample map `sample-map-planning`, `sample_vehicle`, `sample_sensor_kit` | same |
| TRT workspace | `$TTAW_HOME/aw_ws` (pinned Phase 0 baseline): `BASELINE: yes`, planner worktree `clean`; GPU container, `CUDA_VISIBLE_DEVICES` unset | `runs/*tensorrt*/provenance.txt` |
| TT workspace | `$TTAW_HOME/aw_ws_tt`: planner patched, `BASELINE: NO (planner patched ... patch sha256 f8ba72a367b0)`; full patch sha256 `f8ba72a367b0c03fd0723e9ab9b0416319f92413d9e7045ed1cc55d114520234`, client tree `83feef4d4703e1ce17dc0c33431e32f9cc942810b945a0a6fef674713dc5ecb4`. `overlay/patches/0001-diffusion-planner-tt-backend.patch` in the repository has the same sha256 today. Neither workspace was written or rebuilt in the window | `runs/*_tt_*/provenance.txt` |
| TT node parameters | `model.backend: tt`, `model.tt.request_timeout_ms: 80`, `model.tt.server_url http://tt-model-diffusion-planner-p150-default:20000`; the closed-loop parameter file is `dp_tt.param.yaml` made by `make_tt_param.py`; in the replays the node's effective parameters equal the reference dump (`param_check.txt`: 60 reference keys, 0 differences, all six replays) | `runs/*/dp_tt.param.yaml`, `replay/*/param_check.txt` |
| TT server | container `tt-model-diffusion-planner-p150-default`, image `tt-model/diffusion-planner-p150:a2386953943b`, model `changh95/diffusion-planner-p150` (profile default), `dispatch=eth`, grid 12x10, 120 cores; weights `AutowareFoundation/diffusion_planner@423efde67f5414734da43a7ad856c17ceb8b51aa`; healthy at preflight, before every TT run and at the end; chip flock held by the server holder (pid 2252329) | `tt_status_preflight.txt`, `runs/*/tt_health.txt`, container log |
| Reference recordings | TRT closed loops of 2026-11-20 on an **empty road** (tracked objects 0, traffic signals 0), recorded **under CPU load** (1-minute load mean 1.70 short, 2.04 medium, 2.97 long): their inputs and trajectories are used, their latency numbers are not. bag `bag_0.db3` sha256 (first 12): short `9a224bb11ec7`, medium `b0941288f457`, long `4a9e77646163`; all three share one parameter dump (`6ca0a8bbf738`) | `$TTAW_HOME/logs/ref_tensorrt/*/README.txt`, `replay/*_tt/provenance.txt` |

**GPU hidden (TT runs).** Per TT run, from `provenance.txt`: `gpu: none (container started with --no-gpu; the host GPU is not used)`, `CUDA_VISIBLE_DEVICES in container: []`, `nvidia device nodes in container: []`, and 0 lines of
`cudaError`, `Inference will be disabled`, `Model not loaded` in `launch.log`: 14 of 14 (6 closed loops, 8 scenes; `report.md` section (f)). The 3 TT replays have the same provenance (`replay/*_tt/env_check.txt`).
The host's `nvidia-smi` compute-application list was empty before and after each of the 6 TT closed-loop runs (`server_logs/gpu_apps_host_closed_tt_*.txt`; two instants per run, not continuous).
This is **case A** (no GPU device and no driver in the container; the CUDA toolkit and TensorRT libraries stay in the image), the owner's definition of "CUDA-free" (2026-11-21, `PLAN.md` Phase 1).

## 3. Criteria (stated before the results)

What was fixed before the data existed, and what was not. The scripts of the window are the frozen copy of 2026-11-21T03:51:15Z (last modification of any of them 03:50Z: `phase2_report.py`); only the 10 Hz criterion is labelled
"pre-registered" in the code (`phase2_report.py` lines 20 and 333). The three owner decisions (2026-11-21) that frame the window are: the node must run without CUDA (case A), `request_timeout_ms` stays 80, the stationary-car
behaviour of the Diffusion Planner is a model property. The last one is stated in the Phase 2 task and was not yet recorded in the repository.

**Fixed in code or in `PLAN.md` before the window**

| # | Criterion | Defined in |
| --- | --- | --- |
| C1 | Destination completed: the driver reports `criterion ARRIVED` (route state ARRIVED within `--drive-timeout 240` s). `DISTANCE_ONLY` (travelled at least 50 m, no ARRIVED) is a failure and exits 1. Routes `short`, `medium`, `long` (three starts, one goal); repeats per backend: short 3, medium 2, long 1 | `drive_planning_sim.py`, `phase2_matrix.sh` defaults |
| C2 | "10 Hz kept", per TT run: mean rate of `/planning/trajectory` 10.0 +/- 0.2 Hz, **and** p99 period at most 120 ms, **and** zero client timeout lines (`no reply within`) in `launch.log`. The share of cycles above 110 ms is reported, not part of the verdict. For TRT runs the timeout condition is vacuous | `phase2_report.py` (`evaluate_10hz`) |
| C3 | "GPU hidden", per TT run: `gpu: none`, `CUDA_VISIBLE_DEVICES` empty in the container, no `/dev/nvidia*` in the container, no CUDA trouble lines in `launch.log` | `phase2_report.py` (`gpu_hidden_verdict`) |
| C4 | Exit condition = every TT run ARRIVED, C2 and C3 hold. Precedence FAIL (a definite failure) over INCOMPLETE (fewer TT runs than expected) over UNDETERMINED over PASS | `phase2_report.py` docstring |
| C5 | Trajectory comparison: closed loop = ego odometry paths TT versus TRT next to the run-to-run noise of one backend (same measures between two runs of the same backend; only runs that ARRIVED); open loop = the TRT references replayed into a standalone TRT node (noise floor "trt vs ref") and a TT node ("tt vs ref", "tt vs trt"). Metrics, pairings and the stop rule (mean planned speed over the first 10 points below 0.5 m/s) are those of the headers of `compare_trajectories.py` and `phase2_report.py`. **No numeric acceptance threshold for "TT equals TensorRT" was fixed** | same headers |
| C6 | Scenes: outcome fields of `obstacle_scenario.py` (arrived; footprint overlap = gap below 0; stopped = speed below 0.05 m/s for 15 s; minimum gap to each object). No numeric threshold; the 2026-11-20 TRT runs (`docs/phase0/autoware.md`) are the reference. The question for the stationary car is only whether TT reproduces the model's behaviour | `obstacle_scenario.py`, `run_obstacle_scenes.sh` |
| C7 | Timing validity: latency numbers come only from this window's own runs (the reference bags' latency is not valid); preflight gate 1-minute load average at most 3.0 (never refused, `--load-wait 300`); `request_timeout_ms` 80 unchanged | `phase2_matrix.sh`, owner decision |

**Reading rules chosen by this write-up after the data were seen** (so they are NOT pre-registered): (i) a TT quantity is called "inside the TensorRT noise" when its p95 and maximum are not larger than the same quantity
of the TRT-versus-itself comparison (replay "trt vs ref"; closed loop same-backend pairs); (ii) in the replay the exact-stamp pairing is primary (both nodes used the same odometry sample), the nearest-stamp pairing
is read only through crosstrack, velocity and stop/go (it contains up to `v * 0.025 m` of ego motion); (iii) "ARRIVED" is read together with the stopping distance, because of the arrival threshold of the mission planner (section 5).

## 4. Results (a): open-loop replay, TT versus the TensorRT reference, with the TRT noise floor

Method (C5): the planner inputs of each TRT reference bag (`candidate_trajectories[0]`, 80 points, 0.1 s apart) are played at real time into a standalone node; TRT node in a GPU container from `aw_ws`, TT node in a
`--no-gpu` container from `aw_ws_tt` against the real server. Three comparisons per route: **trt vs ref** (TensorRT against its own earlier closed-loop run = the noise floor of the method), **tt vs ref**, **tt vs trt** (same
session, same input timing: the cleanest pair). All 6 replays exit 0; frames recorded: short 413 (ref, trt, tt), medium 762, long 1,214 (ref, trt) and 1,211 (tt: the 3 missing frames are the timeout of anomaly 1).
Source: `replay/rc.txt`, `replay/<route>_<backend>/summary.txt`, `replay/cmp_<route>/compare.md` (Headline table), `compare.json`, `csv/*.csv`.

Exact-stamp pairing (primary). Position error = per-frame maximum over the 80 points of the Euclidean distance to point i of the baseline; crosstrack = distance of the TT/TRT points to the baseline path.

| route | comparison | frames matched | position max over horizon p50 / p95 / max [m] | crosstrack max p95 / max [m] | yaw max p95 [deg] | velocity max p95 / max [m/s] | turn command agree | stop/go agree |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | trt vs ref (noise) | 271 | 0.0000 / 0.0994 / 0.8039 | 0.0027 / 0.0112 | 0.025 | 0.058 / 0.429 | 271 of 271 | 271 of 271 |
| short | tt vs ref | 241 | 0.0077 / 0.0939 / 0.5467 | 0.0099 / 0.0576 | 0.068 | 0.084 / 0.308 | 241 of 241 | 241 of 241 |
| short | **tt vs trt** | 383 | **0.0161 / 0.1003 / 0.6924** | 0.0083 / 0.0576 | 0.064 | 0.067 / 0.364 | 383 of 383 | 383 of 383 |
| medium | trt vs ref (noise) | 603 | 0.0000 / 0.0000 / 0.7606 | 0.0000 / 0.7606 | 0.000 | 0.000 / 0.310 | 603 of 603 | 603 of 603 |
| medium | tt vs ref | 593 | 0.0223 / 0.0661 / 0.7249 | 0.0105 / 0.6819 | 0.181 | 0.031 / 0.329 | 592 of 593 | 593 of 593 |
| medium | **tt vs trt** | 750 | **0.0205 / 0.0762 / 0.8792** | 0.0094 / 0.5968 | 0.155 | 0.041 / 0.464 | 749 of 750 | 750 of 750 |
| long | trt vs ref (noise) | 0 (nearest-stamp: 1,210) | nearest: 0.1054 / 0.2098 / 1.4511 | nearest: 0.0100 / 0.4511 | 0.458 | 0.047 / 0.617 | 1210 of 1210 | 1210 of 1210 |
| long | tt vs ref | 0 (nearest-stamp: 1,207) | nearest: 0.1087 / 0.2153 / 1.4778 | nearest: 0.0111 / 0.4778 | 0.456 | 0.052 / 0.611 | 1207 of 1207 | 1206 of 1207 |
| long | **tt vs trt** | 1,211 | **0.0195 / 0.0492 / 0.1835** | 0.0073 / 0.0503 | 0.092 | 0.029 / 0.313 | 1211 of 1211 | 1210 of 1211 |

(The long route has no exact-stamp pair with the reference: the replay's 10 Hz timer landed on another 25 ms phase of the odometry; the nearest-stamp position errors therefore contain about 0.11 m of ego motion
(`4.4 m/s * 0.025 s`), which matches the median 0.105 to 0.109 m seen there. Read the crosstrack, velocity and stop/go columns of those two rows.)

Distribution of the per-frame position error, exact pairing (write-up recomputation from `csv/*_exact.csv`, agrees with the "Frames with max position error below ..." lines of `compare.md`):

| route | comparison | frames exactly 0 | below 1 cm | below 10 cm | 0.5 m or more | frames above 0.3 m: crosstrack max median / max [m] |
| --- | --- | --- | --- | --- | --- | --- |
| short | trt vs ref | 235 of 271 | 236 | 257 (94.8 %) | 3 | 8 frames: 0.0066 / 0.0112 |
| short | tt vs trt | 0 of 383 | 143 | 363 (94.8 %) | 4 | 6 frames: 0.0079 / 0.0111 |
| medium | trt vs ref | 573 of 603 | 574 | 600 (99.5 %) | 3 | 3 frames: 0.6753 / 0.7606 |
| medium | tt vs trt | 0 of 750 | 161 | 717 (95.6 %) | 10 | 19 frames: 0.0084 / 0.5968 |
| long | tt vs trt | 0 of 1,211 | 190 | 1,199 (99.0 %) | 0 | none |

Timing of the replays (quiet host: 1-minute load 0.11 to 0.76, mean 0.39; real time at rate 1.0), `inference_time_ms` and `processing_time_ms` p50 / p95 / p99 / max in ms, candidate period p50 / p99 / max:

| route | backend | inference_time_ms | processing_time_ms | period |
| --- | --- | --- | --- | --- |
| short | trt | 9.02 / 9.42 / 9.87 / 21.36 | 12.21 / 12.85 / 13.53 / 24.64 | 99.98 / 101.15 / 101.54 |
| short | tt | 39.87 / 40.52 / 41.15 / 44.06 | 42.28 / 43.08 / 44.23 / 49.71 | 99.98 / 101.40 / 103.48 |
| medium | trt | 8.77 / 9.15 / 9.76 / 20.14 | 12.02 / 12.57 / 13.62 / 23.58 | 99.99 / 101.30 / 111.30 |
| medium | tt | 40.12 / 40.73 / 41.03 / 42.67 | 42.57 / 43.28 / 43.94 / 48.17 | 100.01 / 101.24 / 109.81 |
| long | trt | 8.87 / 9.27 / 9.84 / 16.72 | 12.17 / 12.70 / 13.61 / 20.13 | 99.99 / 101.25 / 109.67 |
| long | tt | 40.11 / 40.72 / 40.91 / 42.73 | 42.62 / 43.35 / 43.63 / 48.48 | 100.00 / 101.22 / **399.40** |

Source: `replay/<route>_<backend>/summary.txt`, `replay/cmp_<route>/compare.md` (Bags table), `host/loadavg_window.txt`. The 399.4 ms is the replay timeout (anomaly 1).

**Reading.**

- **Decisions agree.** Over the 2,344 exact-paired TT-vs-TRT frames the stop/go call differs in 1 frame (long, 111.4 s after the first compared frame, near the final stop, TT "stop" where TRT "go", position error 0.006 m: the two plans are almost identical, so the mean planned
  speed must sit at the 0.5 m/s threshold) and the turn-indicator command in 1 frame (medium, 18.2 s: TT switches the left indicator on one cycle (0.1 s) before the TRT replay and the reference do, 18.2 s against 18.3 s; both switch it off at 40.1 s; position error 0.019 m).
- **Lateral path.** The TT path lies within a crosstrack p95 of 0.0083 / 0.0094 / 0.0073 m (short / medium / long) of the TRT path; the maximum is 0.058 m (short), 0.050 m (long) and 0.597 m (medium, one frame at the final stop; the TRT replay differs from
  its own reference by 0.76 m at the same place, so a plan at the stopping point is sensitive for both backends).
- **Along the path.** The frames with a position error above 0.3 m (TT vs TRT: 6 of 383, 19 of 750, 0 of 1,211) have crosstrack at most 0.012 m (except that final-stop frame): the difference is when the vehicle covers the path
  (velocity error up to 0.36 m/s on short and 0.46 m/s on medium in those frames), not where. They cluster at the start of motion (4.6 to 4.7 s after the first compared frame) and in short stretches (short 16.6 to 20.4 s;
  medium 49.4 to 51.6 s, 16 frames).
- **Is TT inside the TensorRT noise? Not strictly.** The TRT replay reproduces its own reference bit for bit in 235 of 271 (short) and 573 of 603 (medium) exact-paired frames, so the method resolves centimetres; TT never reproduces TRT exactly
  (median position error 1.6 / 2.1 / 2.0 cm, only 143 / 161 / 190 frames below 1 cm). At the p95 level and in the tails the two are of the same size: p95 0.100 m (TT vs TRT) against 0.099 m (TRT vs TRT) on short, tails of 0.5 to 0.9 m in at most
  1.3 % of the frames, and in both comparisons at the same moments (medium final stop). On the long route (cleanest pair, same input timing) the TT path differs from the TRT path by 0.049 m at p95 and 0.18 m at most, and the TRT-versus-reference
  crosstrack (nearest-stamp, 0.451 m at most) is larger than TT-versus-TRT (0.050 m); that pair does not share the input timing. So: a small systematic centimetre-level difference with tails of the same size as TensorRT's own, no
  difference in the stop/go or turn decisions except two single frames.
- **TRT noise floor, caveat.** This session's TRT replay is noisier than the earlier TRT replay of the same bags (`$TTAW_HOME/logs/ref_tensorrt/*/replay_trt/replay_compare.json`: medium 762 of 762 frames exactly stamp-matched with position error 0.0 m;
  short 85 matched, 0.023 m at most), with a different replay script. The cause was not isolated. The noise floor used here is therefore the one measured in this session, and it already includes the replay method's own input-timing variation.

## 5. Results (b): closed loop, per route and repeat

Source: `report.md` (a) and (b), `runs/*/drive.json`, `runs/*/drive_odom.csv`; write-up recomputation `S/writeup/recompute_output.txt`.

| route | backend | rep | criterion | travelled [m] | drive [s] | ARRIVED after [s] | first motion [s] | distance to goal [m] | v_max [m/s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | tensorrt | r1 | ARRIVED | 90.38 | 34.3 | 31.3 | 2.61 | 1.00 | 4.43 |
| short | tt | r1 | ARRIVED | 90.65 | 34.6 | 31.6 | 2.61 | 0.72 | 4.38 |
| short | tensorrt | r2 | ARRIVED | 90.44 | 34.4 | 31.4 | 2.61 | 0.94 | 4.36 |
| short | tt | r2 | ARRIVED | 90.65 | 34.6 | 31.6 | 2.50 | 0.72 | 4.38 |
| short | tensorrt | r3 | **DISTANCE_ONLY** | 90.35 | 240.0 | - | 2.61 | 1.02 | 4.46 |
| short | tt | r3 | ARRIVED | 90.60 | 34.5 | 31.5 | 2.51 | 0.77 | 4.38 |
| medium | tensorrt | r1 | ARRIVED | 224.19 | 69.6 | 66.5 | 2.50 | 0.98 | 4.44 |
| medium | tt | r1 | ARRIVED | 224.42 | 70.0 | 67.0 | 2.60 | 0.75 | 4.42 |
| medium | tensorrt | r2 | ARRIVED | 224.15 | 69.6 | 66.6 | 2.51 | 1.00 | 4.47 |
| medium | tt | r2 | ARRIVED | 224.40 | 70.0 | 66.9 | 2.51 | 0.78 | 4.41 |
| long | tensorrt | r1 | ARRIVED | 415.32 | 115.2 | 112.2 | 2.20 | 1.01 | 4.40 |
| long | tt | r1 | ARRIVED | 415.61 | 115.7 | 112.7 | 2.20 | 0.75 | 4.41 |

TT ARRIVED in 6 of 6, TRT in 5 of 6. "Drive" includes the 3 s the driver keeps sampling after ARRIVED (a run that does not arrive lasts the full 240 s). The routes start at three points and end at one goal
`(3651.339, 73505.982)` (yaw -1.444 rad). Phase 0 TRT references (`docs/phase0/autoware.md`): 90.4 / 224.2 / 415.4 m in 34.4 / 69.5 / 115.4 s, consistent with the TRT rows above.
TT drives 0.2 to 0.3 m further than TRT on every route and its drive is 0.1 to 0.3 s (short), 0.4 s (medium) and 0.5 s (long) longer (drive column); `t_arrive` below is 0.20 to 0.58 s later.

**The TRT run that did not arrive (short r3).** The ego stopped at `(3651.082, 73506.974)`, 1.02 m from the goal, and stayed there for the remaining 200 s (`console/closed_tensorrt_short_r3.a1.txt`: `to_goal 1.0 m` every 10 s, route state stays SET).
The pinned `mission_planner.param.yaml` has `arrival_check_longitudinal_undershoot_distance: 1.0`, `arrival_check_lateral_distance: 1.0`, `arrival_check_duration: 1.0`. Write-up recomputation (distance of the final odometry sample to the goal along the goal heading):

| runs | longitudinal [m] | lateral [m] | status |
| --- | --- | --- | --- |
| TRT r1, r2 short; r1, r2 medium; r1 long | 0.992, 0.927, 0.970, 0.991, 0.998 | 0.131 | ARRIVED |
| TRT r3 short | **1.017** | 0.130 | DISTANCE_ONLY |
| TT, all six | 0.717 to 0.775 | 0.018 to 0.026 | ARRIVED |

In all 12 runs "ARRIVED" is exactly "longitudinal distance at most 1.0 m". This is a consistent reading, not a tested mechanism (no run varied the threshold). It says TRT's stopping point sits on the arrival threshold (its five arrivals are 0.002 to
0.073 m inside it) while TT stops about 0.2 to 0.3 m further along and with a lateral offset from the goal smaller by about 0.11 m, well inside. The same pattern shows in two TRT scene runs (section 7). Why TT stops further along was not investigated.
The lag between "within 0.1 m of the final position" (`t_arrive`) and the route state ARRIVED is 1.79 to 2.09 s in all 11 arrived runs (`ARRIVED after - first motion - t_arrive`; the arrival check duration is 1.0 s, the rest is not explained).

**Path similarity, TT versus TRT, with the run-to-run noise of one backend.** Ego odometry paths (`drive_odom.csv`, at most 5 Hz samples), pairs where both runs ARRIVED (so TRT short r3 is left out: short has 6 cross pairs and
4 noise pairs, medium 4 and 2, long 1 and 0). Hausdorff = symmetric maximum distance; "before the last 3 m" leaves the last 3 m of each path out; speed RMS is TT minus TRT as a function of travelled distance. Source: `report.md` (b); the
"before last 10 m" column is a write-up recomputation.

| route | Hausdorff cross min / med / max [m] | Hausdorff noise | before last 3 m, cross | before last 3 m, noise | before last 10 m, cross max | mean nearest-point cross / noise [m] | speed RMS cross / noise [m/s] | `t_arrive` TT minus TRT [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | 0.192 / 0.243 / 0.296 | 0.006 / 0.047 / 0.065 | 0.079 / 0.081 / 0.082 | 0.001 / 0.004 / 0.007 | 0.052 | 0.026 to 0.028 / 0.001 to 0.002 | 0.027 to 0.128 / 0.004 to 0.071 | +0.20 / +0.31 / +0.42 |
| medium | 0.224 / 0.244 / 0.264 | 0.021 / 0.022 / 0.023 | 0.082 / 0.083 / 0.084 | 0.007 / 0.012 / 0.018 | 0.058 | 0.022 to 0.023 / 0.001 to 0.002 | 0.071 to 0.109 / 0.027 to 0.028 | +0.27 / +0.39 / +0.52 |
| long | 0.272 | - (one run per backend) | 0.084 | - | 0.071 | 0.024 / - | 0.063 / - | +0.58 |

**Reading.** The TT-versus-TRT difference is larger than the same-backend noise on every route (report column "cross max <= noise max": no on short and medium; long has no noise pair): Hausdorff 0.19 to 0.30 m against 0.006 to 0.065 m, mean
nearest-point distance 0.022 to 0.028 m against 0.001 to 0.002 m. It is small in absolute terms and concentrated at the end: the maximum distance of the whole path is the final resting point (TT 0.25 m further along), the largest distance
before the last 10 m of any cross pair is 0.052 / 0.058 / 0.071 m, before the last 3 m 0.079 to 0.084 m. A second place is the start (write-up recomputation, mean TT-minus-TRT speed over the first 5 m of travel): TT accelerates away more slowly by 0.05 to 0.28 m/s
(short), 0.17 to 0.29 m/s (medium), 0.23 m/s (long), negative in all 11 cross pairs, while the TRT same-backend pairs differ by -0.06 to +0.19 m/s there; in the final 5 m TT is 0.05 to 0.11 m/s faster. Time to first motion is the same (2.2 to 2.6 s on both).
Together with the replay (differences cluster at start and stop) this is one picture: TT and TRT plan the same path and differ in speed profile, most visibly when the vehicle starts and stops.

## 6. Results (c): planning cycle and latency

Criterion C2. Source: `report.md` (c) and (d), `runs/*/drive.json` (`rate_stats`, `timing_stats`), `runs/*/launch.log`, server container log; write-up recomputation.
Periods are arrival times of `/planning/trajectory` seen by the driver (wall clock). `inference_time_ms` is the whole `infer()` (TT: npz encoding, server round trip, decoding; TRT: engine run with host-device copies);
`processing_time_ms` is the whole node cycle.

| route | backend | rep | n | rate [Hz] | period p50 / p95 / p99 / max [ms] | cycles > 110 ms | `inference_time_ms` med / p95 / p99 / max | `processing_time_ms` med / p95 / p99 / max | C2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | tensorrt | r1 | 343 | 10.001 | 99.99 / 100.64 / 100.93 / 106.04 | 0 | 8.85 / 9.25 / 9.49 / 9.65 | 12.62 / 13.13 / 13.46 / 13.77 | pass |
| short | tt | r1 | 346 | 10.001 | 99.97 / 101.21 / 101.57 / 106.07 | 0 | 39.71 / 40.46 / 40.99 / 42.06 | 43.52 / 44.45 / 44.98 / 46.03 | pass |
| short | tensorrt | r2 | 344 | 10.000 | 100.02 / 100.91 / 101.56 / 105.30 | 0 | 8.87 / 9.39 / 9.68 / 9.74 | 12.38 / 13.10 / 13.60 / 13.91 | pass |
| short | tt | r2 | 346 | 10.001 | 100.03 / 101.03 / 101.45 / 104.61 | 0 | 39.78 / 40.40 / 40.65 / 40.76 | 43.56 / 44.28 / 44.58 / 44.88 | pass |
| short | tensorrt | r3 | 2401 | 10.000 | 99.99 / 100.96 / 102.41 / 105.53 | 0 | 8.90 / 9.56 / 11.44 / 12.05 | 12.26 / 13.15 / 14.76 / 15.57 | pass |
| short | tt | r3 | 345 | 10.002 | 99.99 / 101.14 / 101.85 / 105.99 | 0 | 39.88 / 40.73 / 41.13 / 41.65 | 43.50 / 44.52 / 45.12 / 45.49 | pass |
| medium | tensorrt | r1 | 695 | 10.000 | 100.00 / 101.00 / 101.79 / 106.54 | 0 | 9.04 / 9.54 / 9.76 / 10.06 | 12.58 / 13.38 / 13.81 / 14.58 | pass |
| medium | tt | r1 | 700 | 10.001 | 100.04 / 101.22 / 101.93 / 106.95 | 0 | 39.80 / 40.69 / 41.15 / 42.00 | 43.61 / 44.56 / 45.12 / 45.85 | pass |
| medium | tensorrt | r2 | 696 | 10.000 | 99.99 / 100.77 / 101.10 / 106.43 | 0 | 8.88 / 9.30 / 9.56 / 9.91 | 12.23 / 12.89 / 13.33 / 13.67 | pass |
| medium | tt | r2 | 700 | 10.001 | 100.00 / 101.15 / 101.82 / 106.65 | 0 | 39.90 / 40.65 / 41.10 / 42.25 | 43.67 / 44.53 / 45.04 / 46.01 | pass |
| long | tensorrt | r1 | 1152 | 10.000 | 100.01 / 100.78 / 101.67 / 107.49 | 0 | 8.79 / 9.26 / 9.48 / 9.77 | 12.34 / 13.07 / 13.42 / 13.82 | pass |
| long | tt | r1 | 1156 | 10.000 | 100.01 / 101.14 / 101.91 / 106.97 | 0 | 39.73 / 40.59 / 40.90 / 41.42 | 43.50 / 44.52 / 44.96 / 45.35 | pass |

(The TRT short r3 row covers 240 s of driving, 200 s of it standing at the goal; its inference p99 11.44 ms is the highest of any TRT run.) Client timeout lines in `launch.log`: 0 in all 12 runs; `Inference failed`, CUDA trouble and `process has died` lines: 0.

Summary over the six TT runs: rate 10.000 to 10.002 Hz, period p50 99.97 to 100.04 ms, **p99 101.45 to 101.93 ms, max 104.61 to 106.97 ms, 0 of 3,593 cycles above 110 ms**; node `inference_time_ms` median **39.71 to 39.90 ms** (p99 40.65 to 41.15, max 40.76 to 42.25);
`processing_time_ms` median **43.50 to 43.67 ms** (p99 44.58 to 45.12, max 44.88 to 46.03). The six TRT runs: rate 10.000 to 10.001 Hz, p99 100.93 to 102.41 ms, max 105.30 to 107.49 ms; `inference_time_ms` median 8.79 to 9.04 ms
(p99 9.48 to 11.44); `processing_time_ms` median 12.23 to 12.62 ms. The other planning modules cost 0.4 to 0.6 ms each (trajectory modifier 0.59 to 0.63 ms, validator and evaluator below 0.6 ms median, TT runs).

- **The cycle fits.** TT moves the inference from about 8.9 ms to about 39.8 ms (+30.9 ms, the server round trip and the npz handling) and the node cycle from about 12.4 ms to 43.6 ms, which is 44 % of the 100 ms period with at least 54 ms to spare at the
  maximum of any run. The period statistics of TT and TRT are the same (p99 101.5 to 101.9 ms against 100.9 to 102.4 ms, maxima 104.6 to 107.0 ms against 105.3 to 107.5 ms): the period is set by the 10 Hz timer and the host, not by the inference.
- **Earlier numbers.** Phase 0 TRT (`docs/phase0/autoware.md`): `inference_time_ms` median 8.76 to 8.84 ms, `processing_time_ms` 12.26 to 12.54 ms: the same. Phase 1 chip window W1 TT (`docs/phase1/README.md`, one short run): 40.44 ms and 44.30 ms median: this
  window's TT medians are 0.5 to 0.8 ms lower; the cause was not examined. The replay (open loop, quiet host) gives the same TT numbers: `inference_time_ms` p50 39.87 to 40.12 ms, p99 40.91 to 41.15 ms, max 42.67 to 44.06 ms (section 4).
- **Server side.** The server's own access log (container log, timestamps): 9,988 `POST /predict` in the window, all 200, mean cadence in the runs 10.0 Hz, request-to-request interval p50 100.0 ms, p99 101.5 ms, p99.9 105.5 ms, 6 of 9,971 intervals above 110 ms
  (3 of them are the timeout gaps below, 3 between 110 and 150 ms). `report.md` section (d): 0 non-200 and 10.00 Hz per run, 378 to 1,190 requests per closed-loop run (they include the planner cycles before the engage and after the arrival). The server does not log its own
  timing (`timing_ms` of the reply is not logged by the node), so **no new server-side latency distribution exists from this window**; the server figures of Phase 1 (client round trip minus server total about 4.2 ms, server total 37.2 ms with a 1.75 MB request, decode 13.5 ms,
  idle, 300 requests) are not repeated here. The round trip share of this window's `inference_time_ms` was not separated.
- **Timeouts at 80 ms** (`request_timeout_ms` stays 80, owner decision): **0 in the six TT closed loops**; 3 events in the whole window (about 9,990 requests): one in the long TT replay, two in the TT `mixed` scene, one of them during the stack shutdown (section 8, anomaly 2).
  A timeout whose reply never arrives costs three consecutive cycles without a trajectory (the timeout cycle and two drain-guard cycles of the client: seen in the replay bag as `inference_status` ERROR three times and a 400 ms gap in the candidate
  trajectories; the same 400 ms gap is in the server log of the first mixed-scene event). C2 is evaluated on the closed loops only and holds.

## 7. Results (d): dummy scenes and the traffic scene

Source: `report.md` (e), `scenes/<backend>/obs_<backend>_<scene>.json`, `scenes/*/scenes_summary.json`; earlier numbers `$TTAW_HOME/logs/aw_sim/obs_diffusion_planner_<scene>.json` (2026-11-20, TRT, `--stuck 20`) and `docs/phase0/autoware.md`
("Dummy cars and pedestrians"). Gaps are footprint-rectangle approximations (ego 3.79 m ahead and 1.1 m behind `base_link`, half width 0.95 m); gap below 0 = overlap; the simulator has no collision model. One run per scene and backend; all 16 reports have status `ok`
(`obstacle_scenario.py` exit 0 = arrived without overlap, 1 = arrived with overlap or stopped before the goal: a result, not a failure).

| scene | TRT (this window) | TT (this window) | earlier TRT (2026-11-20) |
| --- | --- | --- | --- |
| none (empty road) | arrived, 33.6 s | arrived, 33.8 s | arrived, 33.5 s |
| peds (two crossing pedestrians) | arrived, 43.6 s, min gap to a pedestrian 5.10 m | arrived, 43.0 s, 5.05 m | arrived, 42.8 s, 5.08 m |
| cars (lead car 3 m/s, parked car beside the lane) | arrived, 36.7 s, min gap to a car 1.94 m | arrived, 38.5 s, 1.91 m | arrived, 36.7 s, 1.94 m |
| mixed (all of them plus a standing pedestrian) | arrived, 45.8 s, car 1.91 m, pedestrian 2.06 m, no overlap | arrived, 47.4 s, car 1.85 m, pedestrian 2.13 m, no overlap | arrived, 45.6 s, 1.91 m, 2.06 m |
| ped_block (standing pedestrian in the lane) | stopped at s = 44.5 m, gap to the pedestrian 6.42 m | stopped at s = 44.6 m, gap 6.30 m | stopped at s = 44.5 m, gap 6.36 m |
| lead_slow (car 1.2 m/s in the lane) | min gap to the lead car 4.92 m, stopped at s = 90.1 m of 91 m, **not arrived** (84.5 s) | min gap 4.63 m, **arrived**, 72.6 s | min gap 5.14 m, stopped at s = 90.2 m, not arrived |
| **blocked (stationary car in the lane)** | **overlap -1.76 m** (170 of 332 samples), stopped at s = 53.9 m, not arrived | **overlap -1.77 m** (21 of 340 samples), drove through and **arrived** (34.0 s) | overlap -1.76 m (211 samples), stopped at s = 51.0 m |
| traffic (10 roaming cars, short route) | stopped at s = 90.4 m, not arrived; min gap to a car 32.49 m; 0 COLLISION lines | arrived, 33.6 s; min gap to a car 2.00 m; 0 COLLISION lines | new in Phase 2 (RViz session, arrived, no collision reported) |

TT health in the scene runs: 0 `inference_status` ERROR lines, 0 client timeout lines except `mixed` (2, anomaly 2), 0 non-200 replies, 0 CUDA trouble lines, 0 `process has died`; in the traffic runs all 10 cars were up before the drive.

**The stationary car in the lane, stated plainly.** Neither backend stops for it. The TT planner drives into the car exactly as the TensorRT planner does (overlap -1.77 m against -1.76 m; Phase 0: -1.8 m, 3 of 3 runs overlapped,
the stock planner stopped 4.9 m before it and was not rerun). With the owner's decision that this is a model property, the Phase 2 question is answered: TT reproduces it. The outcome after the overlap differs in this single pair of runs: TRT came to rest inside the
car's footprint (170 overlap samples) and never arrived, TT passed through the dummy car's position (21 overlap samples) and arrived. The simulator has no collision model, Phase 0 recorded run-to-run variation for this scene, and N is 1 per backend, so the difference in outcome is not
attributable to the backend.

**Other reading.**

- Pedestrian in the lane: both stop 6.3 to 6.4 m before it. Crossing and standing pedestrians and parked or slow cars beside the lane (`peds`, `cars`, `mixed`): both arrive without overlap with clearances within 0.07 m of each other and of the earlier TRT run (car gap 1.85 to 1.94 m, standing
  pedestrian 2.06 to 2.13 m, crossing pedestrians 4.51 to 5.10 m (`mixed` and `peds`)). TT's `cars` and `mixed` runs are 1.8 and 1.6 s longer than TRT's.
- `lead_slow`: TRT stopped at s = 90.1 m and `traffic`: TRT stopped at s = 90.4 m without ARRIVED, TT arrived in both. The route is 91.4 m from start to goal (`to_goal 91.4 m` at the start of every `console/closed_*` drive log), so both TRT runs stopped about 1.0 to 1.3 m from the goal, the arrival threshold regime of section 5 (the scene reports do not
  record the distance to the goal). The earlier TRT `lead_slow` run also stopped short without arriving. I read these two as the arrival threshold again, not as a difference in how the backends follow a car (the minimum gap to the lead car is 4.63 m for TT and 4.92 m for TRT).
- `traffic` is not like for like: the roaming cars are repeatable (same seed, same lanes) but not identical in timing; the closest car came within 2.00 m (at 1.5 s) in the TT run and 32.49 m (2.7 s) in the TRT run. Both runs had 0 COLLISION lines.
  The scene shows that TT completes the route with 10 roaming cars and no collision report; it does not compare how the two backends handle the same traffic.
- Scenes ran with `--stuck 15` (the earlier TRT runs used 20), which only changes when a stationary ego is declared "stopped".
- Node latency in the scene runs (objects in the input) was not recorded (the scene reports hold no timing); only timeouts and replies are known (section 6).

## 8. Results (e): anomalies of the window (every one)

1. **Timeout in the long TT replay, 04:02:58.643Z** (after 776 replies, about 77.5 s after the first compared frame): `Inference failed: tt: timeout: no reply within 80 ms`, then two cycles `backoff: draining after a timeout, 181 ms left` and `81 ms left`
   (`/diagnostics` in the replay bag at 04:02:58.643, .662, .762); 3 candidate frames missing (1,211 of 1,214), `inference_status` ERROR x3, candidate period max 399.4 ms (gap 400.0 ms in `csv/tt_vs_trt_exact.csv`). No `Up -> Down` (one failure only).
   Host 1-minute load 0.31 to 0.40 around it.
2. **Two timeouts in the TT `mixed` scene**, `scenes/tt/stacks/20261121T044454Z_..._tt_scene_mixed/launch.log`: (a) 04:46:07.518Z in the drive (the scene still arrived, no overlap; load 0.96 to 1.35); (b) 04:46:24.223Z, **during the stack shutdown**: the
   `signal_handler(SIGINT/SIGTERM)` lines of the other nodes start at 04:46:24.133, `obstacle_mixed.out` had ended with `"exit": 0`. Server side (container log, timestamps): for (a) and for the replay timeout the access log has **no line for the abandoned request** and the next
   `POST` comes 401.3 ms (399.5 ms for the replay) after the previous one **from a new source port** (mixed: 57648 to 52686; replay: 40654 to 44786; in the replay 776 + 435 = 1,211 POSTs = the frames with a reply); for (b) the next line is on the same connection after 169.3 ms (the usual cadence is 100 ms), i.e. the
   late reply was logged on the kept connection. Reading (not traced): in (a) and the replay case the reply did not arrive within 80 ms plus the client's 200 ms drain guard (`design.md` 4.4), so these were stalls of at least about 280 ms,
   not a few milliseconds over a tight deadline; (b) is one request answered about 20 ms after the client gave up, during the shutdown load. The server logs no timing and no packet capture exists, so the stall's origin (host scheduling, the request path, or the server) was **not determined**. Zero such events in the six closed loops.
   Rate: 2 events in normal operation in about 9,990 requests (0.02 %), 3 in all.
3. **TRT short r3 (closed loop) did not ARRIVE** (`DISTANCE_ONLY`, 90.35 m, stopped 1.02 m from the goal, 240 s): the arrival-threshold geometry of section 5. Kept as a result, not rerun. The host load peak of the window (11.03) falls at the end of that run's drive window, when its stack was stopped.
4. **Replay noise floor larger than the earlier replay** and **no exact-stamp pairing for the long route** (0 of 1,214: the replay timer sits on another 25 ms odometry phase): section 4. TT versus TRT of the same session shares the phase (1,211 exact pairs).
5. **Scene outcomes that differ between the backends**, single runs: `blocked` (TRT stopped inside the car, TT passed through), `lead_slow` and `traffic` (TRT stopped short of the goal), and `traffic` exposure (min gap 32.49 m versus 2.00 m): section 7.
6. **Host load.** 1-minute load average, 5 s samples: replay mean 0.39 (max 0.76), closed loops mean 1.62 (max 11.03), scenes mean 1.92 (max 10.59), whole window mean 1.50. Seven short peaks of 5 to 11 (each decays in about 40 s; 11.03 at 04:15:35 is the end of the TRT r3 drive window; the others at 04:05:25, 04:27:11, 04:40:46, 04:43:47, 04:51:27 and 04:52:52) are not attributed one by one; none is
   within 10 s of a timeout. The preflight gate (limit 3.0) was never refused. CPU governor `powersave`, not changed.
7. **Owner's RViz session** `ttaw-aw-viz` was stopped at 03:51:12Z (required by the one-stack rule) and is left `Exited (143)`; it was not restarted and not removed. Its last requests are in the server's log (anomaly of the count, section 1).
8. **Hand-run `tt-smi -s` once** while the server held the chip (read-only, allowed); health stayed ok and all later requests were 200. `dmesg` is unreadable here; `journalctl -k` (read again for this page) shows 7 `tenstorrent` lines, all from the driver load on 2026-11-20 at 18:17 host-local time (KST), none during the window; `tt-smi -s` after the stop shows the same board and firmware as before
   (bundle 19.15.0.0; aiclk 1350 with the server running, 800 after).
9. **Replay, TT versus TRT, single frames**: one turn-indicator disagreement (medium, 18.2 s) and one stop/go disagreement (long, 111.4 s): section 4.
10. **Reporting gap.** `phase2_report.py` and `report.md` do not read `replay/`; the "report" stage was run once at 05:00:33Z after the scenes.
11. **Replay candidate periods above 110 ms.** The medium replays have one interval of 111.30 ms (TRT) and one of 109.81 ms (TT) in the bag receive times (quiet host, load 0.36 to 0.49 at their start); not examined. The closed-loop driver saw 0 of 9,224 cycles above 110 ms (both backends, `drive.json` `n_over_110ms`).

## 9. Results (f): what is NOT shown

- **Statistics.** One machine, one session of 70 minutes, one map (the Autoware sample planning map), one destination (three starts), repeats of 3, 2 and 1 per backend and route, one run per scene and backend. The same-backend noise rests on 4, 2 and 0 pairs per route.
  These are observations, not distributions; no confidence interval is claimed, and "TT differs from TRT by more than the noise" rests on 11 cross pairs.
- **The open-loop replay covers empty-road scenes only** (the references have no tracked objects and no traffic signals): route, lane and ego tensors built by the node's C++ code are compared, neighbours and traffic lights are not. With objects only the closed-loop
  outcomes (section 7) exist; no trajectory-level TT versus TRT comparison with objects, and the live shadow A/B (a TT and a TRT node fed the same live inputs, `docs/phase1/design.md` section 10) was not run.
- **The references were recorded under CPU load.** Their inputs and trajectories are used; their latencies are not. Closed loop and replay timings are from this window's own runs (quiet host in the replay; short load peaks up to 11 in the closed-loop and scene stages, not attributed).
- **Latency under load and server timing.** No new server-side latency distribution (the server logs none); node latency in scenes with objects not recorded; no run with the chip busy with another experiment; CPU governor `powersave` unchanged; the 1.75 MB request and the 80 ms deadline
  are as in Phase 1. The cause of the three stalls (anomaly 2) is unknown.
- **The arrival-threshold reading is not tested** (no run varied `arrival_check_*`), and why TT stops 0.25 m further along and starts slower was not investigated.
- **Scenes**: no repeats (the stationary-car outcome is known to vary), the stock planner was not rerun, the traffic scene is not like for like, no oncoming or cutting-in cars, junctions or several lanes (as in Phase 0).
- **GPU hidden = case A.** No GPU device and no driver in the container; the CUDA toolkit and TensorRT libraries are still in the image (case B, a build without them, is not done). Host-level GPU use was sampled only before and after each TT closed run.
- **Not run in this window**: server outage drills, 503 or 500 replies, `ttserve.sh` start or restart under load, a derived image, QB2 or any second chip, the CenterPoint or perception modules (Phase 3), a TT-versus-TRT comparison on another map or goal.

## 10. Results (g): verdict against the Phase 2 exit condition of `PLAN.md`

Exit condition: "run the chosen destinations with the GPU hidden and keep the planning period" (C1, C2, C3, C4).

| Criterion | Result | Evidence |
| --- | --- | --- |
| C1 destinations completed (TT) | 6 of 6 ARRIVED: short 3, medium 2, long 1 | section 5, `report.md` exit-condition table |
| C2 10 Hz kept (TT) | 6 of 6: 10.000 to 10.002 Hz, p99 101.45 to 101.93 ms (limit 120), 0 timeout lines | section 6 |
| C3 GPU hidden (TT) | 14 of 14 TT runs (6 closed, 8 scenes), plus the 3 TT replays; case A | section 2.3 |
| C4 exit condition | **PASS**, as computed by `phase2_report.py` and as recomputed here | `report.md`, `report.json` |

**The exit condition is met**, in the sense of case A (no GPU device in the container), with the limits of section 9. The one run of the window that did not ARRIVE was a TensorRT run, on the arrival threshold.

The three checkboxes of Phase 2, separately:

1. **"Run the same map and route set with `backend:=tensorrt` and `backend:=tt` and compare the trajectories" - ticked.** Done for all three routes, closed loop (12 runs) and open loop (3 replays, three comparisons each, noise floor beside it). The data do **not** show that TT equals TensorRT: the ego paths differ by a
   Hausdorff 0.19 to 0.30 m (the end point), the speed profile at start and stop differs, the open-loop plans differ by centimetres everywhere and by 0.5 to 0.9 m in at most 1.3 % of the frames (start of motion, final stop and a few short stretches); stop/go and turn decisions agree except for one frame each. The comparison the model card never made
   (against TensorRT, not only an fp32 CPU reference) is now made, on empty-road inputs.
2. **"Measure one planning cycle including the server round trip and check that it fits the 10 Hz period" - ticked.** Node cycle 43.50 to 43.67 ms median, 46.03 ms at most, inference 39.71 to 39.90 ms, against 12.2 to 12.6 ms and 8.8 to 9.0 ms on TensorRT; the period is kept
   (p99 101.45 to 101.93 ms, 0 of 3,593 cycles above 110 ms). The qualifier: three 80 ms timeouts in about 9,990 requests (none in the closed loops), stalls of unknown origin; no new server-side timing.
3. **"Run dummy cars and pedestrians scenarios and check the stop and avoid behaviour" - ticked.** Eight scenes on both backends. Observed on both: stop before a pedestrian in the lane (6.3 to 6.4 m), follow a slow car, pass pedestrians and a parked car beside the lane with 1.85 to 2.13 m clearance, complete the route with 10 roaming cars
   (TT: 0 collision lines). The stationary car in the lane is **not** avoided by either backend (-1.77 m TT, -1.76 m TRT), which is the known model property; "checked" here means observed and recorded, not that every scenario ends well, and N is 1 per scene and backend.

## 11. Edits made to other files for this write-up

- `PLAN.md`: the three Phase 2 checkboxes ticked with one result line each, a Korean "결과" paragraph for Phase 2, and two short additions to Phase 0 statements that this phase answers (the stationary-car sentence of "Phase 0 실행 결과" and the Diffusion Planner row of the risk table).
- `docs/phase0/README.md`: the "not compared yet" cell for the p150a in the stationary-car row of the comparison table now states the Phase 2 result; open item 3 notes the owner's decision and the TT reproduction.
- `docs/phase0/autoware.md`: the last sentence of "Dummy cars and pedestrians" ("to be checked in Phase 2") now carries the result.
- `docs/phase1/README.md`: in "P1-6: latency of the 1.75 MB request" the sentence "evidence that 80 ms works on this machine with margin" gets a Phase 2 note (3 timeouts in about 9,990 requests; "no client timeout outside the drill window" held for Phase 1's 1,042 closed-loop cycles only; 80 ms kept by the owner).
- New: `S/writeup/p2_writeup_recompute.py` and `S/writeup/recompute_output.txt` (outside git). No script of the repository was edited by this write-up; nothing was committed.
