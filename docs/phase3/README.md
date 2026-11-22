# Phase 3: CenterPoint on Tenstorrent versus TensorRT, and the camera / YOLOX reconnaissance - results page (Phase 3b: YOLOX measured on the chip, section 18)

Written 2026-11-22 for `PLAN.md` Phase 3 on Machine 1 (RTX 5090 + one shared p150a), from the RAW artifacts of the chip measurement session `p3_w1`
(2026-11-21 14:37Z to 15:01Z = 23:37 to 00:01 KST, one session directory, two server sessions). Terminology: a "chip measurement session" is the period in which the chip was held for measurement; where this page says "the window" or "this window" it means that session (the identifiers `p3_w1`, `p3b_w1` keep the older letter w). Everything below was observed in that session unless it says
"not shown", "recon" or "UNVERIFIED". The camera and YOLOX parts (section 14) are reconnaissance: nothing of them ran on the chip in this window (YOLOX was measured later, in Phase 3b: section 18).
**YOLOX (Phase 3b, added 2026-11-22): the `tt` backend, the comparison tools and the chip-session harness were built and tested without the chip (section 17) and then measured in the chip measurement session `p3b_w1` (2026-11-22 06:03 to 06:28 KST): the pre-registered exit condition is met for YOLOX, with limits (section 18 is the current state). Where sections 13 to 16 say that YOLOX has no node backend yet or is not done, they describe the state of Phase 3a.**
**Rate criteria of Phase 3a, REVISION 2 (2026-11-22, after the results were known): the owner relaxed a1 and a3. CenterPoint is PASS under the revised rate criteria and FAIL under the original ones; both verdicts are printed side by side (sections 3.1, 6.4, 15; `docs/phase3/centerpoint-criteria-revision.md`). Sections 3 to 8 below record the ORIGINAL criteria and the original numbers and are kept unchanged.**
Revised 2026-11-22 after an independent verification of the numbers (section 1, "Verification review"). The shutdown investigation in sections 8 and 12 was made after the window, chip-free (fake server, the chip was not used) and is marked where it appears.

Notation: `S` = the session directory `$TTAW_HOME/logs/phase3/p3_w1` (`/home/deepgadget/ttaw-phase0/logs/phase3/p3_w1`); "Source:" lines name files relative to `S`.
"TT" = `backend: tt` (Tenstorrent server), "TRT" = `backend: tensorrt` (stock node, RTX 5090). "sample bag" = the Autoware sample rosbag, recorded as the replay input `aw_sample_cloud`;
"PandaSet 019 / 090" = the converter's bags `pandaset_019` / `pandaset_090`. "base" and "tiny" are the two CenterPoint variants. All times are UTC unless marked.

## What Phase 3 is

Phase 3 of `PLAN.md` checks, module by module, that an Autoware AI module can run on the Tenstorrent chip instead of TensorRT on the GPU without the rest of Autoware noticing.
For each module the same recorded input goes through the TensorRT node and through the TT node and the two outputs are compared: do the detected objects match, are the topics and
messages the same, does the node keep its rate, and does the TT run work with the GPU hidden. The order is CenterPoint (LiDAR 3D detection), then camera / fusion 3D detection
(BEVFormer on PandaSet bags), then YOLOX. The phase also has to decide two things: how a pose recorded in a bag becomes the ego pose (no localization is run on PandaSet), and
whether CenterPoint goes to `tiny` or gets host-side optimisation. **In this window CenterPoint was done completely; the camera track and YOLOX were only investigated**
(what exists, what blocks, what a plan looks like). YOLOX was built afterwards, without the chip: section 17.

## Status

| Item | State | Where |
| --- | --- | --- |
| PandaSet to ROS 2 bag converter (lidar track used, camera track built) | done; 8 bags, 53 self-test checks, independent re-derivation by a reviewer; the lidar bags were consumed by the real nodes (TRT and TT) in this window, the camera bags by no node | sections 2, 10, 14 |
| CenterPoint `tt` backend (patch 0002, parameters, 19 new gtests) | done and used in this window; node production code 746 changed lines (616 without blanks and comments), TensorRT code not removed | `docs/phase3/centerpoint-backend.md`, section 2 |
| Chip measurement session `p3_w1`: contract check (base, tiny), 5 server probes, 5 TT replays, 1 TT integrated run, 12 TRT runs (10 replays, 2 integrated), compare, report | done; 23 run records, all `ok` on attempt 1, no retry; servers stopped by SIGTERM, chip released | sections 2, 15 |
| Exit condition, **our criteria**, CenterPoint base (Phase 3a) | **PASS under the owner-revised rate criteria (REVISION 2: a1' period p99 <= 150 ms, a3' missing frames counted after the first 2 outputs; revised AFTER the results were known, by decision of the owner on 2026-11-22). FAIL under the original pre-registered criteria (REVISION 1)**: the original verdict, the original limits and the original numbers stay in the record (a1 failed in the sample-bag cell, 128.2 ms against 120, and in the integrated run, 131.9 ms against 130; a3 failed in the sample-bag cell, one frame lost in the start-up backlog). Under the revised rule every cell passes a1' with 18.1 to 48.4 ms of margin and a3' with nothing counted. The PASS holds with (c) read as the tool computes it (full-list matching): (b) and (d) hold in every cell; under the literal reading "only objects with score >= 0.5 on both sides are matched" c4 fails in the sample-bag base cell (margin -0.0248 against the limit 0.02) and the exit condition would be FAIL whatever the rate criteria say; that reading (owner decision 6) is open and untouched. Not part of any criterion and a real cost: the TT output is about 88 ms later than TensorRT in the full stack (median difference 87.9 ms from output 40 on; per-stamp median 81.3 ms, p95 131.9 ms) | sections 3.1, 6.4, 15; `docs/phase3/centerpoint-criteria-revision.md` |
| Shutdown of the integrated TT run: the `pointcloud_container` that hosts the TT CenterPoint component died with exit -11 after the ctrl-c (both TRT runs: clean) | **investigated afterwards, chip-free, 192 stack runs (132 full-stack, 60 isolated-node): not a defect of `TtDetector` or the shared client.** A latent stock rmw / Cyclone DDS shutdown race that the TT backend exposes more often: 5 of 20 fresh full-stack TT runs died against 0 of 20 TensorRT runs (one-sided Fisher p 0.024); the TT node alone (standalone or in a component container) 0 of 60 (40 with a 400 ms fake server and the bag running, so a request is in flight at the SIGINT by inference; 20 with the bag stopped first and a fast fake). No code changed (patch 0002 `06a8a260e31e`, H still 746 raw / 616 code lines). The harness did not flag it: it counts `process has died` on a snapshot taken before the ctrl-c | sections 8, 12; `docs/phase3/centerpoint-backend.md` section 7 |
| Exit condition, **the PLAN's wording** ("a TT-versus-TensorRT comparison table per module, each module runs without a GPU"), CenterPoint | met (table in sections 4 to 8, GPU hidden in 6 of 6 TT runs; CenterPoint is also met under our own criteria as revised, row above); **for Phase 3 as a whole not met**: camera / fusion and YOLOX are not done (*Phase 3b update: YOLOX is done and met on the same wording, section 18; camera / fusion is still not done, so Phase 3 as a whole is still not met*) | section 15 |
| Checkbox "base or tiny / host optimisation" | decided: base stays the default, tiny stays selectable, no host optimisation now | section 9 |
| Checkbox "bag pose as ego pose" | decided and verified for the lidar track (TF `map -> base_link` from the bag, no localization) | section 10 |
| Camera / fusion 3D (BEVFormer) | recon only: package pulled and verified; **no TensorRT baseline obtainable**; no node backend yet | section 14 |
| YOLOX | recon in section 14 (a TT package exists; the plan assumed none). Phase 3b: `backend: tt` built and tested chip-free (section 17), **then measured on the chip in the measurement session `p3b_w1`: pre-registered exit condition PASS for YOLOX on both gated cells (TT agrees with the fp32 reference to 0.987 to 0.995 and is within -0.0024 to +0.0030 of the floor; the thresholds are floor-relative), JPEG pass 0 client failures at 10 Hz; limits in section 18** | sections 17, 18; `docs/phase3/yolox-backend.md` section 12 |
| Corrections to the chip-session agent's report | 10 (section 1) | section 1 |
| Statements of `PLAN.md` and `docs/` changed by this work | listed (section 16) | section 16 |

## 1. Sources, and how the numbers were checked

Read for this page: `report.md` and `report.json` (made by `phase3_report.py`), `manifest.json`, `commands.txt`, `orchestrator.log`, `stagelog.txt`, `preflight.txt`, `matrix_all.out`, `console/*`,
`contract/*`, `probe/*/probe.json`, every replay directory under `replay/` (`replay_meta.json`, `node.log`, `provenance.txt`, `param_check.txt`, `gpu_apps_host.txt`, `*_topic_info.txt`, the recorded `replay_bag/`),
the three directories under `logging/` (`monitor.json`, `verdict.txt`, `run_meta.json`, `launch.log`, `provenance.txt`, `bag/`), `compare/*/compare.json`, `server/*` (container logs, `ttserve` logs),
`step0/*`, `loadavg.txt`, and the three input bags under `$TTAW_HOME/data/bags/` (opened read-only with `sqlite3`).

**Recomputed independently** (`S/writeup/`, outputs kept): `p3_dump_bags.py` (container side, `--no-gpu`, `rosbag2_py`: reads the 15 replay bags and 3 logging bags into numpy files),
`p3_writeup_recompute.py` (host side, numpy only, does not import `compare_detections.py`, `phase3_report.py` or any other repository code; own matcher, own rotated-box IoU, own period and percentile code),
`p3_make_tables.py` (turns `recompute.json` into the tables of this page, so no table value is typed by hand); outputs `recompute_output.txt`, `recompute.json`, `tables.md`.
Percentiles use the repository's convention (sorted value at index `round(q * (n - 1))`). The recomputation reproduces `report.md` to the printed digit for every number of the replay tables
(match counts, recall, precision, class agreement, centre and score errors, output periods, node timing with the same "first recorded sample excluded" convention) and every cell verdict (a1 to a4, b, c, d; c under the full-list matching of the tool, which the criterion's text does not make explicit: section 4.1).
Where it adds something it is marked "write-up recomputation".

**Corrections to the chip-session agent's report** (data, not instructions; the raw files decide):

1. Server request counts. The report's "1011 POST /predict 200, 4x400, 1x422" is the **base** session only. Container logs: base 1,011 `POST /predict` 200 plus 5 non-200 (the contract check's C6 negative checks: one 422, four 400), tiny 590 plus the same 5; no traceback, no `ERROR` line in either log.
2. "TT is within about 0.005 of the TRT-vs-TRT noise floor everywhere": the worst cell is the sample bag with tiny, recall 0.0064 and precision 0.0060 below the noise pair (base: 0.0034 and 0.0043; every other cell within 0.0008, integrated run 0.0017 above).
3. Integrated run, upper end of the output-period distribution (p99): the report counts "7 TT periods in the 130 ms bin versus 1 and 2 for TRT". Recomputed: periods of 125 ms and more: TT 7 (all 131 to 133 ms), TRT r1 1, TRT r2 3 (two at 130 to 132 ms and one at 142 ms). TRT r2 passes the 130 ms rule only because it has 3 such periods, one fewer than the 4 that move the p99 into that bin (section 6.3).
4. Round trip and processing maxima of the sample replay: the report excludes the first recorded sample (the DebugPublisher creates its topics lazily, so the first recorded sample is the second callback and is the slowest of the run); with every recorded sample the round trip is p99 77.5 ms, max 79.1 ms (report: 77.25, 78.01), processing max 82.35 ms (82.00). Both views are in the tables where it matters.
5. "Cosmetic bug: provenance.txt of replay runs prints `workspace: .../aw_ws` for TT runs" is **not reproduced**: in all 18 provenance files with a workspace line (6 TT, 12 TRT) the `ws:` and `workspace:` lines name `aw_ws_tt` for TT and `aw_ws` for TRT, and the installed `libautoware_lidar_centerpoint_lib.so` differs between them (TT `b666ec16665d`, TRT `fee98fd8871f`).
6. Integrated tracker output, "302 versus 295 messages": those are the monitor's counts. The bags hold 300 (TT) versus 293 (both TRT runs) tracked-object messages over the same 29.6 s span (section 8).
7. Host load: the report says the high values "appeared only AFTER the integrated runs". `loadavg.txt` shows that the TT integrated run's 1-minute load average jumped from 0.77 to 15.6 at 23:55:50 KST, during the stack launch and 21 s before the player started; the TRT r1 spike (8.5 to 9.2) came at its shutdown and TRT r2 started at 3.2. The 1-minute average is not a record of the load during playback in any of the three runs (section 12).
8. The recon said stream mode is "about 72 % of the bytes of the PandaSet test request". Measured: the stream request is **37.5 %** of the pre-densified one (12 B per point for one sweep against 16 B per point for two sweeps; PandaSet 019 request 1.71 MB against 4.57 MB in `tt.md`; sample bag 3.37 MB against 8.99 MB computed).
9. The recon's extrapolation for the sample bag ("80 to 90 ms of 100") is replaced by the measurement: node `processing_time_ms` p50 75.8 ms, p99 81.6 ms, max 82.4 ms (server total p50 67.3 ms, decode 23.4 ms as extrapolated, preprocess 22.4 ms against the extrapolated 16.5 ms).
10. Mean output rates: the report's headline gives TRT as 10.19 to 10.22 Hz; the second TRT integrated run is 10.169 Hz (receive clock), so the TRT range is 10.17 to 10.22 Hz (TT: 10.17 to 10.20 Hz). Nothing changes in a4.

**Verification review (2026-11-22).** A verifier who had not written this page re-derived its numbers from the raw files with its own code (own CDR parser, matcher, rotated-box IoU, period and percentile code; scratch scripts outside git). All headline numbers matched; ten findings were raised and are applied in this page. Every number changed or added below was re-derived once more by the author of the revision (re-run of the verifier's scripts on a cache rebuilt from the bags, the harness' own `compare.json`, the launch logs, the frozen script copies; the numbers that could not be re-derived are marked):

| # | Finding | Applied in |
| --- | --- | --- |
| 1 | The integrated TT run's `pointcloud_container` died with -11 after the ctrl-c; the harness counts on a pre-shutdown snapshot, so `process_died` was 0 and this page said "0 died processes" | status table, sections 8, 12 |
| 2 | Criterion c was described as "objects with score >= 0.5, matched greedily by score", but the numbers only reproduce when the matching runs on the full lists; under the literal reading c4 fails in the sample-bag base cell | sections 3, 4, 4.1, 8, 9, 10, 15 |
| 3 | Anatomy table, PandaSet 019 base: 2 of 18 (not 4 of 18) unmatched objects have a TT object of another label within 0.5 m | section 4 |
| 4 | Integrated period-difference quantiles on the repository percentile convention; receive-delay cut-off stated | section 6.3 |
| 5 | The integrated TT run flags the pillar overflow in 19 frames, both TRT runs in 18; "the same 18 frames" holds in the replay cells only | sections 4, 5, 12 |
| 6 | The node gtests were run once in `aw_ws_tt` (this page said they were not rerun there) | sections 2.1, 13 |
| 7 | 117.85 m is the net displacement of the ego, the path length is 130.36 m | section 8 |
| 8 | The history of the criteria missed the a3 start-skew allowance | section 3 |
| 9 | The `overlay_sync.sh` edit is 133 changed lines, not small | section 2.1 |
| 10 | The recon claims of section 14 were not independently re-verified | section 14 |

## 2. What was built and run

### 2.1 What was built (all new files unless marked; nothing committed at the time of writing)

| Piece | What | Where |
| --- | --- | --- |
| Converter | `pandaset_to_bag.py` (lidar and camera track, `--selftest` 53 checks) and `pandaset_bag_check.py`; bags `pandaset_019`, `pandaset_090` (80 clouds, 7.95 s, 104,849 to 107,328 and 95,865 to 99,104 points per cloud) plus variants `_d01` (two lidars), `_z029` (base_link z offset), `_camera` | `scripts/autoware/`, bags under `$TTAW_HOME/data/bags/` (never in git) |
| Node backend | patch `0002-centerpoint-tt-backend.patch` (sha256 `06a8a260e31e`): `TtDetector` inside `LidarCenterPointNode`, parameters `backend`, `tt.server_url`, `tt.request_timeout_ms` (default 150 ms), IoU-BEV NMS and class remapper stay in the node, `autoware_tt_client` reused unchanged; `colcon test` run once in `aw_ws_tt` by the node author: 0 failures, 28 gtests of which 19 are new (colcon's summary says 111: it adds 75 lint testcases and 8 ctest targets, section 13); H 746 raw / 616 code lines, tests T 2,639, glue G 1,241, TensorRT/CUDA baseline B1 1,985 **not removed** | `overlay/patches/`, `docs/phase3/centerpoint-backend.md`, `docs/phase3/centerpoint-backend-diff.md` |
| Replay, logging, comparison, orchestration | `replay_cp.sh` / `replay_cp_inside.sh` / `replay_cp.launch.xml`, `run_logging_p3.sh`, `record_sample_cloud.sh`, `compare_detections.py` (31 self-test checks), `phase3_matrix.sh`, `phase3_report.py` (pre-registered criteria, `--selftest`), `p3_logging_verdict.py`, `cp_server_probe.py`, `cp_contract_check.sh` / `.py`, `make_tt_cp_param.py` | `scripts/autoware/` |
| Existing files edited | `scripts/autoware/overlay_sync.sh` (133 changed lines against `HEAD`: a generalisation so that the tool handles a second patch, see below), `overlay/README.md`, `overlay/patches/README.md`; `phase3_matrix.sh` got an opt-in `--contract-check` before the first freeze of the window | see section 16 |

**The `overlay_sync.sh` edit** is not small: 86 lines added and 47 removed against `HEAD` (133; 115 without blanks and comments, `count_backend_diff_cp.sh`). It generalises a planner-only tool to a module table (`planner` = patch 0001, `centerpoint` = patch 0002): `apply`, `revert`, `status` and the provenance stamp loop over both modules (planner first), `export [--module planner|centerpoint]` defaults to `planner`, `export` accepts the CenterPoint paths (`lib/` included) and its comparison of `overlay/src` ignores `__pycache__`.
Backward compatibility for the planner patch was checked, partly, twice: (1) by the node author, on the real staging workspace: `status`, `export`, `export --module centerpoint` and `apply` (idempotent); with CenterPoint edits present, `export` printed `patch unchanged` for 0001 (`docs/phase3/centerpoint-backend.md` section 3); (2) by the author of this revision, on 2026-11-22, same workspace, outputs to a scratch directory: `bash -n`, `status`, `export --module planner --out <scratch>` and `export --module centerpoint --out <scratch>` ran through (the script's own checks: two line-count routes agree, the patch applies to the pristine pin and reverses), and the two written patches are byte-identical to the tracked 0001 (sha256 `f8ba72a367b0`) and 0002 (`06a8a260e31e`).
**Not re-run by anyone after the edit:** `init`, `build`, `revert` (edited, never run: it removes the synced client that the owner's RViz session uses), `apply` of the planner patch alone on a fresh staging workspace. The script was not part of the verifier's re-derivation.

### 2.2 Timeline

| Time (Z) | What | Result |
| --- | --- | --- |
| 14:37:37 | `docker stop -t 30 ttaw-aw-viz` (the owner's RViz session) and `ttserve.sh stop diffusion-planner` | RViz `Exited (143)`; DP server "clean shutdown 1.1 s", lock free, `fuser` empty. Neither was restarted by this window (they were still stopped when this page was written) |
| 14:37:48 / 14:38:01 | `phase3_matrix.sh --session p3_w1 --load-wait 180 --contract-check preflight`, then `... all` | preflight ok; `scripts/` frozen to `$TTAW_HOME/tmp/frozen_p3_p3_w1` (96 files, byte-identical to the repository `scripts/` today) |
| 14:38:07 to 14:46:25 | TensorRT replays: base x2 on sample bag, PandaSet 019, PandaSet 090; tiny x2 on sample bag, PandaSet 019 | 10 of 10 `ok`, 0 `ERROR` lines in any node log |
| 14:46:25 to 14:51:22 | TensorRT integrated logging simulator, base x2 | both healthy, 261 and 260 detection lists |
| 14:51:22 | `ttserve.sh start centerpoint base --attach-net ttaw` | ready after 12.9 s (JIT cache warm, 357 MB; the server's own `boot_ms` 7.75 s) |
| 14:51:35 to 14:52:11 | contract check base, **first client of the fresh server** | step 1 (wire contract) 18 of 18 checks, step 2 (the real node on PandaSet 019) 12 of 12 |
| 14:52:16 to 14:52:57 | 3 server probes (sample bag, PandaSet 019, PandaSet 090) | 80 of 80 requests ok each |
| 14:53:02 to 14:55:19 | TT replays base: sample bag, PandaSet 019, PandaSet 090 | 3 of 3 `ok` |
| 14:55:24 to 14:57:27 | TT integrated logging simulator, base | healthy, 261 lists |
| 14:57:28 | `ttserve.sh stop centerpoint base` | rc 0, chip held 354.1 s |
| 14:57:29 to 15:00:32 | tiny: start (ready 12.8 s), contract check (18/18 + 12/12), 2 probes, TT replays sample bag and PandaSet 019, stop | all `ok`, chip held 170.7 s |
| 15:01:09 / 15:01:24 | report written / release verified | no `tt-model` container, flock free, `fuser` empty, `tt-smi -s` after = same board and firmware, 0 kernel-log lines, no `ttaw-p3-*` container left |

Source: `manifest.json` (`runs`, `server_sessions`), `commands.txt`, `stagelog.txt`, `server/ttserve_*.log`, `step0/`. Run order inside the matrix: all TensorRT items first (no chip), then one chip measurement session per profile.
The chip was held 524.8 s in all; the DP server and RViz were down for the TensorRT stage too (about 14 minutes the chip was not needed).

### 2.3 Commands

```
source scripts/env.sh
docker stop -t 30 ttaw-aw-viz ; scripts/tt/ttserve.sh stop diffusion-planner
scripts/autoware/phase3_matrix.sh --session p3_w1 --load-wait 180 --contract-check preflight
scripts/autoware/phase3_matrix.sh --session p3_w1 --load-wait 180 --contract-check all        # runs from the frozen copy
#   TRT replay      $F/replay_cp.sh $TTAW_HOME/data/bags/<input> --backend tensorrt --profile base|tiny --name ttaw-p3-replay --out $S/replay/rp_<input>_tensorrt_<profile>_r<k> --rate 1.0
#   TT replay       $F/replay_cp.sh <bag> --backend tt --profile <p> ... --rate 1.0 --param-ref $S/replay/rp_<input>_tensorrt_<profile>_r1
#   integrated      $F/run_logging_p3.sh --backend tensorrt|tt --profile base --label r1 --name ttaw-p3-sim --wait 180 [--param-ref <TRT run>]
#   chip measurement session     ttserve.sh start centerpoint <profile> --wait 1500 --attach-net ttaw ; cp_contract_check.sh --profile <p> ; cp_server_probe.py ... ; ttserve.sh stop centerpoint <profile>
```

The exact command of every run is in `commands.txt` (`F` = `$TTAW_HOME/tmp/frozen_p3_p3_w1/scripts/autoware`). The integrated runs use the stock `logging_simulator.launch.xml` with
`lidar_detection_model:=centerpoint use_traffic_light_recognition:=false occupancy_grid_map_method:=laserscan_based` and, for TT, `centerpoint_common_param_path:=<generated yaml>` (`launch_command.txt` of each run);
the sample bag is played at 1.0x with the bag's own `/clock`, localization is initialised from GNSS (first attempt in all three runs).

### 2.4 Environment and provenance

| Item | Value | Source |
| --- | --- | --- |
| Host | Machine 1: 32 CPUs, Ubuntu 22.04.5, kernel 6.8.0-149, 124.9 GB RAM, rootless Docker 28.5.2, `net.core.rmem_max` 2147483647, CPU governor **powersave** (not changed, needs sudo), unicast DDS | `preflight.txt`, `manifest.json` |
| GPU | RTX 5090, driver 580.126.18, no compute process at preflight; used by the 12 TRT runs only | `preflight.txt`, `provenance.txt` |
| TT hardware | Blackhole p150a, firmware 19.15.0.0, TT-KMD 2.11.0, tt-smi 6.7.0 (`~/.tenstorrent-venv/bin/tt-smi`; the one on `PATH` is broken), 50.9 C / 22 W before, 45.8 C / 20 W after | `step0/tt-smi-*.json` |
| TT server | container `tt-model-centerpoint-p150-<profile>`, image `tt-model/centerpoint-p150:458d0316a799`, weights `AutowareFoundation/lidar_centerpoint@494c8171def4` (tag v4.1), `dispatch=eth`, grid 12x10, 120 cores; one variant per process | `replay/*/tt_info.json`, `server/ttserve_*` |
| Image and sources | `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0` sha256 `75e7721965fd...`; autoware_universe `9ceaccf026c3`, autoware_launch `f8385426f767` | `replay/*/provenance.txt` |
| TRT node | `$TTAW_HOME/aw_ws` (pristine Phase 0 baseline, `BASELINE: yes`), engines of Phase 0 (TensorRT 10.8, `trt_precision: fp16`) | `replay/*tensorrt*/provenance.txt` |
| TT node | `$TTAW_HOME/aw_ws_tt`, CenterPoint worktree = patch 0002 (`git diff HEAD` sha256 `f68199a75ad5`, installed library `b666ec16665d`); parameters `backend: tt`, `tt.server_url` `http://tt-model-centerpoint-p150-<profile>:20000`, `tt.request_timeout_ms` 150 (node default, not requested); in all 6 TT runs the effective node parameters equal the TRT reference node's (46 reference keys, 0 differences, `param_check.txt`) | `replay/*_tt_*/`, `logging/*tt*/` |
| Input bags | `aw_sample_cloud`: 299 clouds, 956 MB, db3 sha256 `cef1ed9529a7...`; `pandaset_019`: 80 clouds, db3 `71b683d4e7c5...`; `pandaset_090`: db3 `33e6e7b27b0d...`. All uncompressed rosbag2 sqlite3 | `replay/*/provenance.txt`, `preflight.txt` |

### 2.5 Deviations (every one)

1. The integrated runs of **both** backends use `occupancy_grid_map_method:=laserscan_based` and `use_traffic_light_recognition:=false`. The stock pointcloud-based occupancy grid and the traffic-light nodes need CUDA at construction and would fail in the GPU-hidden container. Consequence: Phase 0's logging-simulator TRT numbers (stock grid, traffic light on) are not the reference; this window re-ran the TRT reference with the same two arguments, so only the CenterPoint backend differs between the two. It also means the run is "TT CenterPoint plus everything else GPU-free", not "TT CenterPoint plus the rest on TensorRT": no other TensorRT module is on this stack's path.
2. The replay input `aw_sample_cloud` was recorded earlier from a GPU-less perception-free stack (`record_sample_cloud.sh`), not from a TensorRT run. Its `map -> base_link` starts 3.08 s into the bag, so the first 35 clouds produce no detections in either backend.
3. `--contract-check` was added to `phase3_matrix.sh` (about 35 lines, before the first freeze) so that the contract check ran **first** on the fresh server, before any other client (the lead's requirement); it can stop the window with exit 7 and passed for both profiles. The orchestrator's `manifest.json` `deviations` list is empty although this and the CPU governor are deviations; recorded here and in `stagelog.txt`.
4. TT repeats: one per input and profile; TRT repeats: two (the second one is the noise floor). No integrated tiny run (not planned).
5. The DP server and RViz stayed down during the TensorRT stage (no chip needed there), about 14 minutes longer than necessary.

## 3. Criteria (stated before the results)

**This section is the ORIGINAL (REVISION 1) rule set. The rate criteria a1 and a3 were relaxed afterwards, by decision of the owner, after the results were known: section 3.1.**

What was fixed before the data existed, and what was not. The numbers below are the constants `CRIT` and the header of `scripts/autoware/phase3_report.py`, written by the tooling author before any Phase 3 MODEL data existed
("PRE-REGISTERED"; the rehearsals and plumbing runs used a fake server, and the rehearsals a stand-in node and synthetic bags), but not in one go: three of the constants changed during the rehearsals, see (i) below; the PLAN has no numeric target.
The window ran from a frozen copy of the scripts; none of the criteria was touched after the data.

| # | Criterion | Defined in |
| --- | --- | --- |
| a1 | per TT run, the output period of the detection lists (bag receive times: wall clock in the replays, simulation clock in the integrated run) has p99 <= 120 ms (integrated run: 130 ms, because the simulation clock quantises receive stamps to 10 ms) | `phase3_report.py` |
| a2 | zero client failures: no `no reply within` / `Inference failed` line, no `-> Down` transition (`Up -> Down` and `Unknown -> Down`), no `probation request failed` line, and no ERROR-level `/diagnostics` message of the node | same |
| a3 | zero TRT-r1 frames missing in the TT run from the common start on (the later of the two first published stamps), and the TT run starts at most 5 frames after TRT | same |
| a4 | mean output rate of TT >= 95 % of TRT's on the same input; integrated run additionally >= 9.5 Hz | same |
| b | strict message-format identity (type string, `frame_id`, offered QoS, population of every field, value sets of discrete fields incl. `orientation_availability` per class, equal on every matched pair) and the TT node publishes every debug topic the TRT node publishes | same |
| c | frames paired by exact `header.stamp`; objects with score >= 0.5, matched greedily by score, same class, BEV centre distance <= 0.5 m (the model card's rule): c1 recall of TT against TRT r1 >= 0.95, c2 precision >= 0.95, c3 p95 of the score difference of matched pairs <= 0.05, c4 c1 and c2 not worse than the TRT-r2-versus-r1 noise pair by more than 0.02. **What the tool computes** (`compare_detections.py`, frozen before the data): the greedy matching runs on the FULL lists of both runs (the A objects in descending score order each take the nearest unused B object of the same class within 0.5 m), and the score band only selects what is counted: recall = matched A objects with score >= 0.5 over all A objects with score >= 0.5, precision = the same for B, c3 on the matched pairs whose A score is >= 0.5. A TRT object with score 0.52 may take a TT partner with score 0.48 and counts as matched. The literal reading (only objects with score >= 0.5 on both sides enter the matching) is not what the tool does and gives lower numbers: section 4.1 | same |
| d | GPU hidden, every TT run: `gpu: none`, `CUDA_VISIBLE_DEVICES` empty, no `/dev/nvidia*` in the container, no CUDA error line, no compute process of the container's pids on the host GPU | same |
| exit | base on every planned input (sample bag, PandaSet 019, PandaSet 090) and the integrated run: a, b, c, d all PASS; FAIL > INCOMPLETE > UNDETERMINED > PASS; tiny reported, not gated | same |

**Not fixed / chosen with the data in sight**, so NOT pre-registered: (i) the history of the criteria, read from the frozen copies of `phase3_report.py` of the rehearsals and plumbing runs (file times KST; the rehearsals' `commands.txt` say `--fake-server --standin`, i.e. no model output):
**a3** was first "every TRT-r1 stamp is also published by TT" (the 22:38 version, used by the first rehearsal `p3_rehearsal1`, 13:38Z); the common-start reading and **the start-skew allowance** (`a_start_skew_frames_max` = 5: TT may start at most 5 frames after TRT) are in the 22:45 version, so they were added after the first plumbing rehearsal, before any model data;
**the 130 ms limit** of the integrated run first appears in the 22:49 version and was chosen from a plumbing run against a fake server (consecutive receive stamps equal, because the simulation clock ticks at about 100 Hz); it sits on the 10 ms grid of that clock;
**a2** was widened once after an independent review (the `Unknown -> Down` and `probation request failed` patterns; between the 22:49 and the 23:24 versions, the latter is the one the window ran from; before any real-server data, the real node had only run against the fake server).
In the header of `phase3_report.py` only the a2 widening is marked as a revision (REVISION 1; REVISION 2, 2026-11-22, is the owner's relaxation of a1 and a3 after the results, section 3.1); the 130 ms has its own paragraph there ("chosen after seeing plumbing data, not model data"); the a3 allowance is part of the a3 text with no revision note. Further: c3 uses the 95th percentile where the model card's own gate is the maximum (a relaxation chosen by the tooling author, stated in its header); 0.5 m, 0.95 and 0.95 are the model card's own gates, whereas 0.05 (as a p95), 0.02, 120 ms and 5 frames are the tooling author's choices without data behind them,
**in particular the cadence of the input was never measured before a1 was fixed**; and the matching semantics of c (full lists, section 4.1) was not spelled out in the criterion's prose; (ii) the reading "a1 relative to the input" in section 6, introduced by this write-up; (iii) "inside the TensorRT noise" = a TT quantity not worse than the same quantity of the TRT-r2-versus-r1 pair.
The deadline rule of the node (`tt.request_timeout_ms` 150 ms) is reported, not gated. The recon's freeze rule had a part (b) "p99 <= 120 ms with about 8 busy host cores", which no run of this window exercised (section 13).

### 3.1 REVISION 2 (2026-11-22): the rate criteria relaxed after the results were known

The owner, after seeing the results of this window, decided on 2026-11-22 (verbatim): "CenterPoint에서 우리의 구현은 RTX 5090의 TensorRT 보다 느릴 수 밖에 없다. 기준을 완화해라" (our CenterPoint implementation cannot help being slower than TensorRT on an RTX 5090; relax the criteria). **This is a post-hoc decision, recorded as such**: the original criteria above, the original verdict (FAIL) and the original numbers (sections 4 to 8) stay in the record unchanged, and `phase3_report.py` still evaluates them. The revised rule (the lead's, implemented as written; the numbers 1.5 and 2 were set with the failing values in view and no calibration or independent data stand behind them, see `centerpoint-criteria-revision.md` section 1):

| criterion | REVISION 1 (original) | REVISION 2 (revised, after the results) |
| --- | --- | --- |
| a1 | output period p99 <= 120 ms (integrated run 130 ms) | **a1'** p99 <= 1.5 x the nominal input period = **150 ms** (10 Hz lidar), the same limit in every cell; the TT output latency relative to TensorRT is not part of it |
| a3 | no TRT-r1 frame missing in TT from the common start on | **a3'** missing frames are counted only after the first 2 outputs of the run (start-up backlog excluded); a frame missing later still fails; the 5-frame start-skew limit is unchanged |
| a2, a4 (a5), b, c, d | | unchanged |
| reported, not gated | | the median and p95 output delay of TT behind TensorRT, and the margin of every rate value to its limit (section 6.4) |

The CRIT block hash of the revised tool is `b888e18a29328523`; the original block's hash, computed retroactively (the file had none when the window ran), is `98f6051607053ad9` (`phase3_report.py --crit-hash`). Method, selftest (51 checks), the full table and the limits of the relaxation: `docs/phase3/centerpoint-criteria-revision.md`.

## 4. Results (a): object agreement, TT against TensorRT, with the TensorRT noise floor

Method (criterion c): per input and profile, the TRT run r1 is the baseline A; "TT vs TRT r1" and "TT vs TRT r2" are the cross pairs; "TRT r2 vs r1" is the noise floor (TensorRT itself is not deterministic: its point shuffle is time-seeded).
Replays of 299 (sample bag) and 80 (PandaSet) clouds; TRT lists 264 / 80, TT lists 263 / 80. Source: `compare/replay_*/compare.json`; write-up recomputation `S/writeup/recompute_output.txt` (sections S2 to S2d).
**Matching semantics (section 4.1):** everything on this page that is not marked "strict" is the **full-list** matching: the greedy same-class matching within 0.5 m runs over all objects of both lists, and the columns "ge0.5" count each object by its own score (recall by the score of the TRT object, precision by the score of the TT object).

| input | profile | pair | frames paired (A-only / B-only) | objects ge0.5 A / B | recall ge0.5 | precision ge0.5 | recall all | precision all | class agreement | centre error p50 / p95 / max [m] | score error p95 / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sample bag | base | TRT r2 vs r1 (noise) | 264 (0 / 0) | 2348 / 2347 | 0.9974 | 0.9974 | 0.9888 | 0.9860 | 0.9972 | 0.001 / 0.018 / 0.413 | 0.0201 / 0.1351 |
| sample bag | base | **TT vs TRT r1** | 263 (1 / 0) | 2342 / 2320 | 0.9940 | 0.9931 | 0.9641 | 0.9763 | 0.9926 | 0.006 / 0.123 / 0.414 | 0.0376 / 0.2661 |
| sample bag | base | TT vs TRT r2 | 263 (1 / 0) | 2341 / 2320 | 0.9932 | 0.9922 | 0.9614 | 0.9763 | 0.9923 | 0.006 / 0.130 / 0.406 | 0.0384 / 0.2661 |
| PandaSet 019 | base | TRT r2 vs r1 (noise) | 80 (0 / 0) | 5792 / 5791 | 0.9965 | 0.9962 | 0.9894 | 0.9892 | 0.9983 | 0.001 / 0.020 / 0.372 | 0.0324 / 0.2123 |
| PandaSet 019 | base | **TT vs TRT r1** | 80 (0 / 0) | 5792 / 5769 | 0.9969 | 0.9958 | 0.9851 | 0.9877 | 0.9989 | 0.002 / 0.022 / 0.479 | 0.0330 / 0.2848 |
| PandaSet 019 | base | TT vs TRT r2 | 80 (0 / 0) | 5791 / 5769 | 0.9971 | 0.9971 | 0.9853 | 0.9880 | 0.9985 | 0.002 / 0.019 / 0.485 | 0.0332 / 0.2507 |
| PandaSet 090 | base | TRT r2 vs r1 (noise) | 80 (0 / 0) | 3886 / 3889 | 0.9990 | 0.9987 | 0.9959 | 0.9951 | 0.9982 | 0.001 / 0.010 / 0.290 | 0.0148 / 0.2370 |
| PandaSet 090 | base | **TT vs TRT r1** | 80 (0 / 0) | 3886 / 3863 | 0.9982 | 0.9979 | 0.9864 | 0.9932 | 0.9974 | 0.002 / 0.011 / 0.309 | 0.0173 / 0.1839 |
| PandaSet 090 | base | TT vs TRT r2 | 80 (0 / 0) | 3889 / 3863 | 0.9979 | 0.9979 | 0.9868 | 0.9944 | 0.9980 | 0.002 / 0.011 / 0.392 | 0.0174 / 0.2107 |
| sample bag | tiny | TRT r2 vs r1 (noise) | 264 (0 / 0) | 2520 / 2522 | 0.9952 | 0.9944 | 0.9890 | 0.9890 | 0.9979 | 0.002 / 0.021 / 0.445 | 0.0170 / 0.1803 |
| sample bag | tiny | **TT vs TRT r1** | 263 (1 / 0) | 2514 / 2500 | 0.9889 | 0.9884 | 0.9648 | 0.9674 | 0.9920 | 0.009 / 0.048 / 0.493 | 0.0375 / 0.1803 |
| sample bag | tiny | TT vs TRT r2 | 263 (1 / 0) | 2516 / 2500 | 0.9909 | 0.9908 | 0.9657 | 0.9683 | 0.9936 | 0.010 / 0.048 / 0.493 | 0.0375 / 0.1768 |
| PandaSet 019 | tiny | TRT r2 vs r1 (noise) | 80 (0 / 0) | 5185 / 5185 | 0.9961 | 0.9963 | 0.9906 | 0.9903 | 0.9991 | 0.001 / 0.023 / 0.495 | 0.0239 / 0.3265 |
| PandaSet 019 | tiny | **TT vs TRT r1** | 80 (0 / 0) | 5185 / 5158 | 0.9956 | 0.9955 | 0.9850 | 0.9904 | 0.9984 | 0.003 / 0.026 / 0.489 | 0.0279 / 0.1814 |
| PandaSet 019 | tiny | TT vs TRT r2 | 80 (0 / 0) | 5185 / 5158 | 0.9950 | 0.9950 | 0.9824 | 0.9881 | 0.9980 | 0.003 / 0.027 / 0.497 | 0.0281 / 0.1937 |

Criterion c on the recomputed numbers, and the integrated run next to it:

| input | profile | recall (c1 >= 0.95) | precision (c2 >= 0.95) | score error p95 (c3 <= 0.05) | TT minus TRT-r2-vs-r1: recall / precision (c4 margin 0.02) | c1 to c4 all hold (full-list matching; strict reading: section 4.1) |
| --- | --- | --- | --- | --- | --- | --- |
| sample bag | base | 0.9940 | 0.9931 | 0.0376 | -0.0034 / -0.0043 | yes |
| PandaSet 019 | base | 0.9969 | 0.9958 | 0.0330 | +0.0003 / -0.0004 | yes |
| PandaSet 090 | base | 0.9982 | 0.9979 | 0.0173 | -0.0008 / -0.0008 | yes |
| sample bag | tiny | 0.9889 | 0.9884 | 0.0375 | -0.0064 / -0.0060 | yes |
| PandaSet 019 | tiny | 0.9956 | 0.9955 | 0.0279 | -0.0006 / -0.0008 | yes |
| integrated (sample bag) | base | 0.9957 | 0.9948 | 0.0453 | +0.0017 / +0.0004 | yes |

Orientation and box shape (matched pairs with TRT score >= 0.5; the BEV IoU is my own polygon clipping):

| input | pair | recall / precision at BEV IoU >= 0.5 | matched-pair BEV IoU p50 / min | length error p50 / p95 [m] | width error p50 / p95 [m] | height error p50 / p95 [m] | yaw error modulo pi p50 / p95 / max [rad] | heading flips > 90 deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sample bag | TT vs TRT r1 | 0.9936 / 0.9931 | 0.9828 / 0.2935 | 0.014 / 0.126 | 0.005 / 0.030 | 0.007 / 0.045 | 0.006 / 0.103 / 1.478 | 3 of 2328 |
| sample bag | TRT r2 vs r1 | 0.9974 / 0.9974 | 0.9955 / 0.6205 | 0.004 / 0.069 | 0.002 / 0.018 | 0.002 / 0.027 | 0.001 / 0.025 / 1.486 | 4 of 2342 |
| PandaSet 019 | TT vs TRT r1 | 0.9962 / 0.9950 | 0.9908 / 0.2080 | 0.005 / 0.040 | 0.002 / 0.018 | 0.004 / 0.031 | 0.004 / 0.177 / 1.502 | 26 of 5774 |
| PandaSet 019 | TRT r2 vs r1 | 0.9953 / 0.9950 | 0.9946 / 0.3315 | 0.003 / 0.035 | 0.002 / 0.017 | 0.002 / 0.029 | 0.002 / 0.185 / 1.558 | 20 of 5772 |
| PandaSet 090 | TT vs TRT r1 | 0.9982 / 0.9979 | 0.9945 / 0.7014 | 0.008 / 0.034 | 0.002 / 0.013 | 0.003 / 0.018 | 0.002 / 0.011 / 0.505 | 6 of 3879 |
| PandaSet 090 | TRT r2 vs r1 | 0.9990 / 0.9987 | 0.9978 / 0.7083 | 0.004 / 0.028 | 0.002 / 0.012 | 0.001 / 0.015 | 0.001 / 0.010 / 0.366 | 1 of 3882 |

**Reading.**

- **Criterion c holds in every cell under the full-list matching** (the one the tool implements), on my numbers as on the report's; **under the literal "both sides score >= 0.5" reading it does not: c4 fails in the sample-bag base cell** (section 4.1, margin -0.0248 against the limit 0.02). The TT-minus-noise column says how much worse TT is than TRT is against itself: 0.0017 above (integrated run) to 0.0064 below (sample bag, tiny), i.e. at most 0.64 percentage points on the full-list reading (strict: up to 2.48 points).
  Where PandaSet is the input (clean 100 ms cadence, 100k points per sweep) TT is indistinguishable from the noise pair in recall and precision on the full-list reading (within 0.0008; strict reading: recall 0.0033 below on 019 and 0.0077 below on 090, precision within 0.0011), and in centre error (p50 0.002 against 0.001 m, p95 0.011 to 0.022 against 0.010 to 0.020 m) and orientation (on 019, 26 heading flips of more than 90 degrees among 5,774 matched pairs for TT, 20 among 5,772 for the TRT pair).
- **The sample bag is the one place where TT is visibly further from TRT than TRT is from itself** (the worst cells on both readings, base and tiny; base: recall 0.9940 against 0.9974, centre p95 0.123 m against 0.018 m, length error p95 0.126 m against 0.069 m; tiny: 0.9889 against 0.9952). The disagreement is small in absolute terms: 14 of 2,342 TRT-r1 objects with score >= 0.5 have no same-class TT object within 0.5 m
  (6 for the noise pair), and at 1 m or more the recall is 0.9944 (noise 0.9974).
- **Where it sits.** 13 of those 14 objects have a TT object of **another class** within 0.5 m (noise pair: 6 of 6). The label disagreements among class-agnostic matches are 23 (noise 9): `TRAILER->TRUCK` 8, `TRAILER->BUS` 4, `TRUCK->TRAILER` 4, `TRUCK->BUS` 2, `CAR->TRUCK` 2, 3 others. Per class, CAR (1.000), PEDESTRIAN (1.000) and TRUCK (0.990) agree; TRAILER (0.949) and BUS (0.972) carry the difference:

| class (as published) | TRT r1 objects | TT recall | TT objects | TT precision | noise recall | noise precision |
| --- | --- | --- | --- | --- | --- | --- |
| CAR | 1012 | 1.000 | 1008 | 1.000 | 1.000 | 1.000 |
| TRUCK | 416 | 0.990 | 404 | 0.985 | 0.995 | 0.993 |
| BUS | 71 | 0.972 | 73 | 0.945 | 1.000 | 0.986 |
| TRAILER | 156 | 0.949 | 153 | 0.967 | 0.974 | 0.987 |
| BICYCLE | 3 | 1.000 | 1 | 1.000 | 1.000 | 1.000 |
| PEDESTRIAN | 684 | 1.000 | 681 | 0.999 | 1.000 | 1.000 |

  A candidate mechanism (**not tested**): the node's `DetectionClassRemapper` assigns TRUCK / BUS / TRAILER from the box area, so a few centimetres of box size (TT length error p95 0.126 m against 0.069 m) move an object across an area threshold. The label disagreement is a class-boundary effect of an otherwise matching box.
- **Not the pillar overflow.** Both nodes raise the diagnostics WARN "number of pillars exceeds its maximum" in 18 frames of the sample bag (replay cells: TRT r1 and TT flag identical stamps, TRT r2 also 18 frames; base and tiny). In the integrated run the two TRT runs flag the same 18 stamps and the **TT run flags 19**: the extra one is stamp 1585897273.844 (list index 148 of the TT run, 14.80 s after its first stamp), which is in all three lists with 15 objects of score >= 0.5 each and flagged by TT only; why TT counts above the pillar maximum in that one frame was not investigated, and "the same 18 frames" is true for the replay cells only. If the recon's hypothesis (TensorRT and the server keep different pillars above 40,000) explained the sample-bag difference the disagreement would sit there; it does not (0 of 230 TRT-r1 objects unmatched in those frames; all 14 are in the other 245 frames):

| profile | pair | frames | count | TRT-r1 objects ge0.5 | unmatched | B objects ge0.5 | unmatched |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | TT vs TRT r1 | frames with the pillar-overflow WARN | 18 | 230 | 0 (0.00 %) | 224 | 1 (0.45 %) |
| base | TT vs TRT r1 | all other frames | 245 | 2112 | 14 (0.66 %) | 2096 | 15 (0.72 %) |
| base | TRT r2 vs TRT r1 | frames with the pillar-overflow WARN | 18 | 230 | 0 (0.00 %) | 230 | 0 (0.00 %) |
| base | TRT r2 vs TRT r1 | all other frames | 246 | 2118 | 6 (0.28 %) | 2117 | 6 (0.28 %) |
| tiny | TT vs TRT r1 | frames with the pillar-overflow WARN | 18 | 272 | 1 (0.37 %) | 276 | 5 (1.81 %) |
| tiny | TT vs TRT r1 | all other frames | 245 | 2242 | 27 (1.20 %) | 2224 | 24 (1.08 %) |
| tiny | TRT r2 vs TRT r1 | frames with the pillar-overflow WARN | 18 | 272 | 0 (0.00 %) | 275 | 2 (0.73 %) |
| tiny | TRT r2 vs TRT r1 | all other frames | 246 | 2248 | 12 (0.53 %) | 2247 | 12 (0.53 %) |

  The cause of the extra sample-bag difference was **not isolated**; the recon's other candidates (bf16 on the chip against fp16 in TensorRT, JSON rounding to 1 mm / 0.1 mrad / 4 score digits, the per-pillar point choice of the two preprocessors, and the remapper above) are all compatible with it.
- **Anatomy of the remaining disagreement** (objects with score >= 0.5):

| input | profile | unmatched TRT-r1 / TT objects (TT vs r1) | same for the noise pair (r1 / r2) | unmatched TRT-r1 objects with a TT object of another label (any score) within 0.5 m | unmatched TRT-r1 objects with score below 0.6 | label disagreements among class-agnostic matches: TT / noise |
| --- | --- | --- | --- | --- | --- | --- |
| sample bag | base | 14 / 16 | 6 / 6 | 13 of 14 | 4 of 14 | 23 / 9 |
| PandaSet 019 | base | 18 / 24 | 20 / 22 | 2 of 18 | 8 of 18 | 8 / 12 |
| PandaSet 090 | base | 7 / 8 | 4 / 5 | 7 of 7 | 1 of 7 | 13 / 9 |
| sample bag | tiny | 28 / 29 | 12 / 14 | 14 of 28 | 18 of 28 | 26 / 7 |
| PandaSet 019 | tiny | 23 / 23 | 20 / 19 | 4 of 23 | 7 of 23 | 10 / 6 |

- **Distance sweep** (write-up recomputation): at 0.25 m the sample-bag recall is 0.9769 (TT) against 0.9915 (noise), at 0.5 m 0.9940 against 0.9974, at 1 m and 2 m 0.9944 against 0.9974; on PandaSet 019 the two are within 0.002 at every distance, on PandaSet 090 TT is 0.0008 to 0.002 below.
  Matched boxes overlap well: median BEV IoU 0.983 (sample bag), 0.991 (019), 0.995 (090), recall at BEV IoU >= 0.5 within 0.0007 of the centre-distance recall.
- **Base against tiny** (section 9) and **accuracy against PandaSet labels** are not part of this comparison; the PandaSet bags are inputs for the TT-versus-TRT comparison only.

### 4.1 Criterion c: two readings of the matching, side by side

The criterion's text says "objects with score >= 0.5, matched greedily by score". Two readings are possible and they give different numbers:

- **Full-list matching** (what `compare_detections.py` and `phase3_report.py` compute, frozen before the data; its docstring says "the matching itself is done on the full lists"): the greedy same-class matching within 0.5 m runs over ALL objects of both lists; the 0.5 score band only selects which objects are counted. A TRT object with score 0.52 may take a TT partner with score 0.48 and is a hit; the TT object counts in the precision only if its own score is >= 0.5. This is the reading of every number of this page that is not marked "strict", and of the report. The counts equal the harness' `compare.json` (`match_by_distance_m` 0.5, band `ge0.5`) for all 12 pairs (6 cells, cross pair and noise pair), checked.
- **Strict matching** (the literal reading, not what the tool does): only objects with score >= 0.5 on BOTH sides enter the matching; the same 0.52 / 0.48 pair is a miss. The strict numbers are the verifier's, re-derived here from the bags with the verifier's matcher (greedy by A score, same class, 0.5 m, 0.5 filter before the matching); the noise floor is taken under the same reading as the cell.

| cell | full-list: TT recall / precision | noise pair (TRT r2 vs r1) | margin TT minus noise | c4 (limit -0.02) | strict: TT recall / precision | noise pair | margin TT minus noise | c4 (limit -0.02) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sample bag, base | 0.9940 / 0.9931 | 0.9974 / 0.9974 | -0.0034 / -0.0043 | pass | 0.9650 / 0.9741 | 0.9898 / 0.9902 | **-0.0248** / -0.0161 | **FAIL** |
| PandaSet 019, base | 0.9969 / 0.9958 | 0.9965 / 0.9962 | +0.0003 / -0.0004 | pass | 0.9855 / 0.9894 | 0.9888 / 0.9889 | -0.0033 / +0.0005 | pass |
| PandaSet 090, base | 0.9982 / 0.9979 | 0.9990 / 0.9987 | -0.0008 / -0.0008 | pass | 0.9856 / 0.9915 | 0.9933 / 0.9925 | -0.0077 / -0.0011 | pass |
| integrated, base | 0.9957 / 0.9948 | 0.9940 / 0.9944 | +0.0017 / +0.0004 | pass | 0.9573 / 0.9627 | 0.9689 / 0.9664 | -0.0116 / -0.0037 | pass |
| sample bag, tiny (not gated) | 0.9889 / 0.9884 | 0.9952 / 0.9944 | -0.0064 / -0.0060 | pass | 0.9702 / 0.9756 | 0.9901 / 0.9893 | -0.0199 / -0.0137 | pass (by 0.0001) |
| PandaSet 019, tiny (not gated) | 0.9956 / 0.9955 | 0.9961 / 0.9963 | -0.0006 / -0.0008 | pass | 0.9832 / 0.9884 | 0.9892 / 0.9892 | -0.0060 / -0.0008 | pass |

Strict counts (matched / TRT objects >= 0.5 / TT objects >= 0.5) of the four gated cells, cross pair: sample bag 2,260 / 2,342 / 2,320, PandaSet 019 5,708 / 5,792 / 5,769, PandaSet 090 3,830 / 3,886 / 3,863, integrated 2,221 / 2,320 / 2,307. c1 (>= 0.95) and c2 (>= 0.95) hold in every cell under both readings (the lowest strict value is the integrated run's recall 0.9573); c3 holds under both (strict p95 of the score difference 0.0351, 0.0318, 0.0163, 0.0425 for the four gated cells, 0.0355 and 0.0263 for the tiny cells; limit 0.05).

**Reading.**

- **Only c4 separates the readings, and only in one gated cell:** under the strict reading c4 FAILS in the sample-bag base cell (recall 0.9650 against the noise pair's 0.9898: -0.0248, beyond the 0.02 limit; precision -0.0161 is inside). Sample-bag tiny (not gated) is just inside (-0.0199, 0.0001 from the limit); the PandaSet and integrated cells are inside (-0.0033 to -0.0116).
- **Why the readings differ:** the strict reading throws away every pair that straddles the 0.5 threshold, on both runs alike (the noise floor falls too: 0.9974 to 0.9898 on the sample bag), but TT straddles more: 68 of the 2,328 matched TRT-r1 objects (score >= 0.5) on the sample bag have a TT partner below 0.5 (the noise pair: 18 of 2,342), 68 of 5,774 on PandaSet 019 (noise 45 of 5,772), 49 of 3,879 on 090 (noise 22 of 3,882). The box geometry of the matched pairs does not change between the readings (median BEV IoU 0.983 / 0.991 / 0.995 on sample bag / 019 / 090 under both); why TT puts more scores just below 0.5 where TRT has them above was not investigated.
- **Which reading the pre-registration meant is not written down.** The frozen tool implements the full-list reading, so the report's PASS is the tool's honest output, and the model card's own gate is applied "per request on all objects" (header of `phase3_report.py`); but the sentence of the criterion is compatible with both, so **"criterion c holds in every cell" is true under the full-list reading only.** Under the strict reading c would read FAIL in `aw_sample_cloud/base` and the exit condition would have one more failing criterion in that cell.
- **The overall verdict does not change by this choice:** under the ORIGINAL criteria the exit condition is already FAIL by criterion a (a1 in the sample-bag and integrated cells, a3 in the sample-bag cell, section 15); under the revised rate criteria (REVISION 2, section 3.1) the rate criteria pass, so there the strict reading of c4 (sample-bag base, margin -0.0248) is the only thing that would keep the exit condition FAIL. Which reading to hold is a decision for the owner (section 15, decision 6) and is untouched by REVISION 2.

## 5. Results (b): message-format identity and topics

Method: my own check on the decoded messages of the recorded bags (`recompute_output.txt` S3), next to the report's strict check. Same result.

| Item | TRT | TT | Same |
| --- | --- | --- | --- |
| Topic and type | `/perception/object_recognition/detection/centerpoint/objects`, `autoware_perception_msgs/msg/DetectedObjects` | same | yes (5 replay cells and the integrated run) |
| `header.frame_id` | `base_link`; stamp = input cloud stamp | same; every output stamp is an input stamp, no duplicates | yes |
| Publisher QoS (bag metadata and live `ros2 topic info -v`, GIDs ignored) | reliable, volatile, keep-last 1 | same | yes in all 5 replay cells |
| Input subscription QoS (live) | best-effort, volatile, keep-last 5 | same | yes in all 5 replay cells |
| Fields populated | one classification entry with probability 1.0, `shape.type` BOUNDING_BOX, no footprint, no covariance, no twist (`has_*` false), unit quaternions, no non-finite value | identical in every list of every run | yes |
| `orientation_availability` by published class | CAR, TRUCK, BUS, TRAILER: 1 (SIGN_UNKNOWN); BICYCLE, PEDESTRIAN: 0 | identical sets | yes |
| Debug topics | `debug/{cyclic_time_ms, processing_time_ms, pipeline_latency_ms}` | the same three plus `debug/tt/{roundtrip_ms, server_total_ms, request_bytes, num_points}` | superset |
| Diagnostics | key `centerpoint_trt`, levels OK and WARN only; 0 ERROR in all 15 replay bags and 3 integrated bags | same key and levels | yes; **the WARN text differs**: `CenterPointTRT::detect: ...` against `TtDetector::detect: ...` (same level; the same 18 frames in the replay cells, but 19 frames against 18 and 18 in the integrated run, section 4) |
| Node and namespace | `/perception/object_recognition/detection/centerpoint/lidar_centerpoint` | same (loaded into `pointcloud_container` in the integrated run) | yes |

## 6. Results (c): rate and period

### 6.1 The input bag's own cadence (write-up recomputation, `S4`)

| input | profile | run | messages | period p50 / p95 / p99 / max [ms] | periods > 120 ms | > 150 ms | mean rate [Hz] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample bag | base | input bag (storage times) | 299 | 101.6 / 121.9 / 131.8 / 132.1 | 28 | 0 | 10.048 |
| sample bag | base | TRT r1 | 264 | 101.7 / 122.0 / 132.1 / 190.5 | 26 | 1 | 10.221 |
| sample bag | base | TRT r2 | 264 | 101.4 / 121.9 / 132.1 / 160.5 | 27 | 3 | 10.220 |
| sample bag | base | **TT** | 263 | 99.1 / 121.3 / 128.2 / 135.9 | 17 | 0 | 10.169 |
| PandaSet 019 | base | input bag (storage times) | 80 | 100.0 / 100.1 / 100.1 / 100.1 | 0 | 0 | 9.999 |
| PandaSet 019 | base | TRT r1 | 80 | 100.0 / 100.7 / 100.9 / 101.2 | 0 | 0 | 10.067 |
| PandaSet 019 | base | TRT r2 | 80 | 100.0 / 100.6 / 101.1 / 101.2 | 0 | 0 | 10.069 |
| PandaSet 019 | base | **TT** | 80 | 99.3 / 103.7 / 104.3 / 104.4 | 0 | 0 | 10.067 |
| PandaSet 090 | base | input bag (storage times) | 80 | 100.0 / 100.0 / 100.1 / 100.1 | 0 | 0 | 10.001 |
| PandaSet 090 | base | TRT r1 | 80 | 100.0 / 100.7 / 100.8 / 113.4 | 0 | 0 | 10.069 |
| PandaSet 090 | base | TRT r2 | 80 | 100.0 / 100.7 / 100.9 / 101.0 | 0 | 0 | 10.069 |
| PandaSet 090 | base | **TT** | 80 | 98.4 / 104.2 / 105.6 / 106.3 | 0 | 0 | 10.066 |
| sample bag | tiny | TRT r1 | 264 | 101.6 / 122.0 / 131.2 / 132.4 | 24 | 0 | 10.222 |
| sample bag | tiny | TRT r2 | 264 | 101.6 / 121.7 / 131.4 / 132.0 | 24 | 0 | 10.217 |
| sample bag | tiny | **TT** | 263 | 101.2 / 121.9 / 131.2 / 132.8 | 21 | 0 | 10.186 |
| PandaSet 019 | tiny | TRT r1 | 80 | 100.0 / 100.7 / 100.9 / 100.9 | 0 | 0 | 10.070 |
| PandaSet 019 | tiny | TRT r2 | 80 | 100.0 / 100.8 / 100.9 / 101.5 | 0 | 0 | 10.069 |
| PandaSet 019 | tiny | **TT** | 80 | 100.0 / 101.3 / 101.6 / 102.4 | 0 | 0 | 10.059 |

(Periods are consecutive differences of bag receive times of the detection lists, wall clock in the replays; the "input bag" rows are the storage times of the clouds in the input bags.)

### 6.2 Criterion a on the recomputed numbers

| input | profile | a1: TT output period p99 [ms] | p99 of TRT r1 / TRT r2 / the input bag [ms] | a2 no client failure, no ERROR diagnostic | a3 TRT-r1 frames missing in TT | a4 mean rate >= 95 % of TRT |
| --- | --- | --- | --- | --- | --- | --- |
| sample bag | base | 128.2 (limit 120) -> FAIL | 132.1 / 132.1 / 131.8 | pass | 1 from the common start (TT starts +0.0 frames) -> FAIL | pass |
| PandaSet 019 | base | 104.3 (limit 120) -> pass | 100.9 / 101.1 / 100.1 | pass | 0 from the common start (TT starts +0.0 frames) -> pass | pass |
| PandaSet 090 | base | 105.6 (limit 120) -> pass | 100.8 / 100.9 / 100.1 | pass | 0 from the common start (TT starts +0.0 frames) -> pass | pass |
| sample bag | tiny | 131.2 (limit 120) -> FAIL | 131.2 / 131.4 / 131.8 | pass | 1 from the common start (TT starts +0.0 frames) -> FAIL | pass |
| PandaSet 019 | tiny | 101.6 (limit 120) -> pass | 100.9 / 100.9 / 100.1 | pass | 0 from the common start (TT starts +0.0 frames) -> pass | pass |
| integrated (sample bag) | base | 131.9 (limit 130) -> FAIL | 122.0 / 122.1 / - | pass | 0 missing -> pass | pass (a5 rate >= 9.5 Hz: pass) |

### 6.3 Reading

- **Mean rates are kept** in every cell (a4 passes; TT 10.17 to 10.20 Hz on the sample bag and in the integrated run against TRT 10.17 to 10.22, 10.06 to 10.07 on PandaSet like TRT). No client failure of any kind in any TT run: 0 timeout lines, 0 `Down` transitions, 0 probation failures, 0 ERROR diagnostics (a2).
- **a1 on the sample bag fails because of the input, not the backend.** The sample bag's own storage-time period has p99 131.8 ms (28 of 298 periods above 120 ms, max 132.1 ms), so a node that publishes when a cloud arrives cannot pass "p99 <= 120 ms" on that input, whatever its latency: the TRT replays fail it too (p99 132.1 / 132.1 ms base, 131.2 / 131.4 ms tiny) and TT is not worse (128.2 ms base, 131.2 ms tiny; 17 against 26 and 27 periods above 120 ms).
  The header stamps of the same clouds are regular (period p99 102.0 ms); the storage times are not: they cluster at 90, 100, 110, 120, 130 ms (+1.5 ms), which is the signature of receive times recorded against a 100 Hz simulation clock (inferred from the pattern, not tested), and the replay plays that jitter back at 1.0x. On the PandaSet bags (storage time = stamp + 50 ms exactly) a1 passes: TT p99 104.3 ms (019) and 105.6 ms (090) against TRT 100.9 / 100.8 ms.
  This is a flaw of the pre-registered criterion (a hard threshold set without a baseline cadence), not a TT finding; it was **not repaired in this write-up** (the criteria stay as registered; the verdicts of sections 6.2 and 15 are the original ones). A reading rule chosen after the data, labelled as such: "a1 relative to the input" would pass the sample-bag cells (TT p99 128.2 <= input 131.8 and TRT 132.1; tiny 131.2 <= 131.2 / 131.4). *Afterwards (2026-11-22) the owner relaxed a1 and a3 by a different rule, fixed limits of 150 ms and 2 excused start-up outputs: section 3.1 and 6.4.*
- **a3 on the sample bag: one frame, at the start.** The one TRT-r1 frame that TT does not publish is the second published stamp (3.558 s after the first cloud), in both the base and the tiny replay and in no TRT run. Both nodes start publishing at the same stamp (3.458 s, cloud index 35). Receive times show the mechanism (inference, not traced): during the first 3.4 s there is no `map -> base_link`,
  the node waits up to 0.5 s per cloud for the transform (node logs: 5 "not part of the same tree" and 2 "extrapolation" warnings in both backends), the depth-5 subscription queue fills, and when the transform exists TRT drains the queue in a burst (list gaps 8, 5, 51, 4, 4, 4, 68 ms) while TT needs about 80 ms per frame (gaps 87, 82, 84, 80, 84, 80 ms) and one queued frame is overwritten. In the integrated run, with the same start-up, TT loses no frame (a3 holds). Steady state loses nothing.
- **a1 of the integrated run: a small excess at the upper end of the period distribution (p99) that is real.** TT p99 131.9 ms against 122.0 / 122.1 ms for the two TRT runs (limit 130 ms). The TT period histogram is wider (10 ms bins, 70 to 130 ms) and 7 of 260 periods are 125 ms or longer against 1 (of 260) and 3 (of 259) for TRT. They are spread over the run (period indices 52, 98, 128, 148, 208, 238, 245), not a start-up effect; paired by stamp, TT's period minus TRT r1's has p5 -30 ms, p50 -0.1 ms, p95 +31 ms, max +91 ms (TRT r2 minus r1: -10, 0, +10, +30 ms; percentiles on the repository convention of section 1, no interpolation).
  With about 260 periods the p99 is the 4th largest value, so a run passes or fails by whether it has fewer than 4 periods in the top 10 ms bin: TRT r2 has 3, TT 7. The miss is therefore a handful of periods, on a limit that sits on the 10 ms grid; it is also consistent with the callback-time spread of TT (`processing_time_ms` p50 79.8, p95 86.0, max 91.5 ms) added to the input's own jitter. The start of the integrated TT run additionally shows a backlog: the first 23 periods are 71 to 92 ms (mostly 81 or 91; 1.93 s in all) while the queue drains, and the receive delay after the cloud stamp is p50 348.7 ms over list indices 0 to 39 against 276.5 ms from index 40 on (cut-off: list index 40, used for every "steady state" delay of this section; the first version of this page said 331 ms against 277 ms with an unstated cut-off, and the 331 does not reproduce on the repository percentile convention (sorted value at round(q*(n-1))): cut-offs from 30 to 58 give 425 down to 307 ms; an interpolated median of the first 42 delays gives 331.5 against 276.7 afterwards, which is probably where the old figure came from).
- **Real cost that no criterion gates: latency.** In the stack the CenterPoint output is published 88 to 94 ms later with TT than with TRT (receive delay after the cloud stamp, from list index 40 on, p50 276.5 ms against 188.6 / 188.6 ms for TRT r1 / r2 (from index 0: 279.8 against 187.4 / 186.5 ms); `pipeline_latency_ms` median over all bag samples 279.8 against 186.5 / 186.0 ms; `monitor.json` median 276.6 against 187.4 / 186.0 ms), and the `multi_object_tracker` input latency is 60 ms higher (median 300.6 against 241.0 / 240.0 ms, from `monitor.json`; that topic is not in the bags). The tracker runs with `delay_compensation: none` in this configuration; the effect on tracking quality was not measured.

### 6.4 Criterion a under REVISION 2 (owner-revised, after the results were known), and the delay of TT behind TensorRT

Recomputed 2026-11-22 by the revised `phase3_report.py` from the stored files of this session (`compare/*/compare.json`, the run directories and the recorded bags; no chip, no run), written to `S/report_rev2.md` / `report_rev2.json` (the original `report.md` / `report.json` are untouched). The original verdicts recomputed by the revised tool equal the stored ones in every cell.

| cell | a1 p99 [ms]: value, original limit and verdict, revised limit and verdict, margin to the revised limit | a3: frames missing in TT, original and revised verdict | a4 / a5 | cell verdict, original -> revised |
| --- | --- | --- | --- | --- |
| sample bag, base | 128.2; 120 FAIL; 150 PASS; +21.8 | 1 from the common start on, at output index 1 (excused): FAIL -> PASS | pass (+0.460 Hz) | FAIL -> **PASS** |
| PandaSet 019, base | 104.3; 120 PASS; 150 PASS; +45.7 | 0: PASS -> PASS | pass (+0.503 Hz) | PASS -> PASS |
| PandaSet 090, base | 105.6; 120 PASS; 150 PASS; +44.4 | 0: PASS -> PASS | pass (+0.501 Hz) | PASS -> PASS |
| integrated run, base | 131.9; 130 FAIL; 150 PASS; +18.1 | 0: PASS -> PASS | pass (+0.522 Hz; a5 +0.704 Hz) | FAIL -> **PASS** |
| sample bag, tiny (not gated) | 131.2; 120 FAIL; 150 PASS; +18.8 | 1 at output index 1 (excused): FAIL -> PASS | pass (+0.475 Hz) | FAIL -> **PASS** |
| PandaSet 019, tiny (not gated) | 101.6; 120 PASS; 150 PASS; +48.4 | 0: PASS -> PASS | pass (+0.493 Hz) | PASS -> PASS |

**Exit condition: FAIL under REVISION 1 (as in section 15), PASS under REVISION 2.** a2 (no client failure) and b, c, d are unchanged and PASS in every cell (c under the full-list matching; decision 6 on the reading of c is open). The full table with every criterion, limit and margin: `docs/phase3/centerpoint-criteria-revision.md` section 4.

**Delay of the TT output behind the TensorRT output (reported, not gated).** Per cell, TT minus TensorRT r1 per `header.stamp`, median / p95: sample bag base 70.0 / 140.0 ms (after the first 40 outputs 70.0 / 110.0), PandaSet 019 base 40.0 / 40.1, PandaSet 090 base 40.3 / 40.4, sample bag tiny 59.8 / 89.8, PandaSet 019 tiny 40.0 / 40.2, **integrated run 81.3 / 213.6 ms (after the first 40 outputs 81.3 / 131.9)**. Integrated run, difference of the two median delays after the cloud stamp: 87.9 ms from output 40 on, 92.4 ms over all outputs. Relation to the "88 to 94 ms" / "about 89 ms" of section 6.3: those are differences of medians (276.5 against 188.6 ms from list index 40 on; 279.8 against 187.4 / 186.5 ms from index 0); the median of the per-stamp differences is smaller, 81.3 ms, and its p95 is 131.9 ms (213.6 ms with the start-up backlog). In the integrated run the delay is the recorded receive time minus `header.stamp` on the simulation clock; in the standalone replays, whose receive times are wall clock, it is the node's own `pipeline_latency_ms` paired by stamp (the simulation clock is quantised to about 10 ms, hence 70.0 / 59.8 / 40.0). The 89 ms is a real cost that no criterion gates, before and after the revision.

**What the relaxation is, and is not.** It was decided after the results were known, so the revised PASS is not evidence of a better backend: the same numbers fail the original limits. The sample bag's input itself fails the original a1 (p99 131.8 ms, TRT 132.1 ms), so the original limit could not be passed on that input by any node. What the revised rule would not catch: a period p99 up to 150 ms (a stall of up to 150 ms in every hundredth output), a constant delay behind TensorRT, the integrated run's real p99 excess (131.9 against 122 ms: it passes with 18.1 ms of margin), and a frame lost in the first two outputs. `docs/phase3/centerpoint-criteria-revision.md` section 6.

## 7. Results (d): latency, server breakdown against node round trip

Node timing topics of the TT runs (`processing_time_ms` is the whole callback: TF lookup, packing, base64, HTTP round trip, reply parsing, IoU NMS, remap, publish; TRT's 3.5 ms is the kernel time, so the two are not like for like), all recorded samples:

| input | profile | TRT r1 `processing_time_ms` | TT `processing_time_ms` (whole callback) | TT `tt/roundtrip_ms` | TT `tt/server_total_ms` | request bytes p50 | points sent p50 | node-side cost p50 (processing minus round trip) | round trip minus server total p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sample bag | base | 3.50 / 3.86 / 3.94 / 81.25 | 75.80 / 79.81 / 81.57 / 82.35 | 72.57 / 75.95 / 77.49 / 79.11 | 67.31 / 70.65 / 71.85 / 73.53 | 3356519 | 209713 | 3.51 | 5.29 |
| PandaSet 019 | base | 3.65 / 3.96 / 3.99 / 4.01 | 47.14 / 50.02 / 50.86 / 50.88 | 45.32 / 48.22 / 48.87 / 49.12 | 41.69 / 44.72 / 45.20 / 45.59 | 1708761 | 106728 | 1.99 | 3.58 |
| PandaSet 090 | base | 3.59 / 3.99 / 4.03 / 16.60 | 45.60 / 48.27 / 49.10 / 49.10 | 43.61 / 46.31 / 46.64 / 46.78 | 40.27 / 42.77 / 43.09 / 43.10 | 1565607 | 97781 | 1.90 | 3.38 |
| sample bag | tiny | 2.18 / 2.54 / 2.67 / 2.95 | 59.38 / 62.66 / 64.16 / 64.50 | 55.88 / 58.93 / 60.11 / 60.24 | 50.71 / 53.65 / 54.45 / 54.97 | 3356519 | 209713 | 3.57 | 5.14 |
| PandaSet 019 | tiny | 2.40 / 2.67 / 2.74 / 2.95 | 40.03 / 40.73 / 40.85 / 41.01 | 37.76 / 38.34 / 38.50 / 38.64 | 34.05 / 34.43 / 34.63 / 34.73 | 1708761 | 106728 | 2.29 | 3.73 |

Server stage breakdown from the probe (`cp_server_probe.py`: the real clouds and poses of each input, stream-mode requests at 10 Hz, the reply's `timing_ms`; 80 requests each, first request listed apart; the sample probe skips the 35 clouds without a transform):

| probe | ok | points p50 | request MB | round trip p50 / p99 / max | server total p50 / p99 | decode | preprocess | device | postprocess | pillars p50 / max | probe's first request: round trip (server total) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sample bag, base | 80 of 80 | 210823 | 3.37 | 69.4 / 73.8 / 74.3 | 63.9 / 68.3 | 23.4 / 24.5 | 22.4 / 23.9 | 17.2 / 17.6 | 2.3 / 2.4 | 26284 / 26850 | 56.5 (total 51.2) |
| sample bag, tiny | 80 of 80 | 210823 | 3.37 | 56.0 / 57.2 / 57.9 | 50.8 / 51.7 | 23.6 / 24.3 | 17.4 / 18.1 | 8.7 / 8.8 | 0.8 / 1.1 | 26284 / 26850 | 50.4 (total 45.0) |
| PandaSet 019, base | 80 of 80 | 106728 | 1.71 | 45.1 / 48.5 / 48.6 | 41.4 / 44.7 | 12.2 / 13.2 | 9.5 / 10.3 | 16.5 / 17.4 | 2.7 / 2.9 | 26766 / 30119 | 37.2 (total 33.7) |
| PandaSet 019, tiny | 80 of 80 | 106728 | 1.71 | 37.6 / 38.5 / 38.6 | 33.8 / 34.8 | 12.9 / 13.5 | 10.3 / 11.0 | 8.3 / 9.0 | 1.2 / 1.5 | 26766 / 30119 | 29.5 (total 26.4) |
| PandaSet 090, base | 80 of 80 | 97781 | 1.56 | 43.6 / 47.0 / 47.2 | 40.1 / 43.4 | 11.9 / 12.6 | 9.5 / 10.1 | 16.6 / 18.0 | 2.6 / 2.8 | 29501 / 30981 | 35.5 (total 32.5) |

**Reading.**

- **Where the time goes on the 210k-point sample cloud (base, probe p50 63.9 ms):** request decode 23.4 ms (37 %), preprocessing 22.4 ms (35 %), device 17.2 ms (27 %), post-processing 2.3 ms (4 %). **Three quarters of the server time is host-side work** (decode 23.4 + preprocessing 22.4 + post-processing 2.3 = 48.1 ms), only 17.2 ms is the chip. Decode and preprocessing scale with the points, the device time barely does (16.5 ms on 107k points, 17.2 ms on 211k).
- **Node round trip against server time:** node `processing_time_ms` 75.8 ms is about server total 67.3 ms + round trip minus server total 5.3 ms (HTTP, reply read, JSON parse) + node-side cost 3.5 ms (TF lookup, packing 12 B per point, base64, parsing, NMS, publish); medians of differences do not add exactly. PandaSet 019: 47.1 ms against 41.7 + 3.6 + 2.0. The request is 16.005 bytes per point sent (12 B x 4/3 base64), 3.36 MB per sample-bag frame.
- **Stream mode against a pre-densified request:** the same PandaSet frame count costs 41.4 ms of server time (stream, 1.71 MB) against 56.4 ms in `docs/phase0/tt.md` (pre-densified, 4.57 MB; different day and client, indicative only): -15 ms, and 37.5 % of the bytes (correction 8). The contract check also showed that the stream pair gives exactly the pre-densified detections (93 against 93 on base, 78 against 78 on tiny).
- **The 100 ms budget is kept with margin on the heaviest cloud we have:** node callback p99 81.6 ms, max 82.4 ms on 210k points (the first recorded sample is the slowest), 18 % headroom; PandaSet 47 ms. The recon's extrapolation (80 to 90 ms) was too pessimistic by about 10 ms (correction 9).
- **Deadline rule** (`tt.request_timeout_ms` 150 ms, reported not gated): round trip p99 <= 100 ms and max < 150 ms hold in every source:

| source | n | round trip p50 | p99 | max |
| --- | --- | --- | --- | --- |
| replay, sample bag | 262 | 72.57 | 77.49 | 79.11 |
| replay, PandaSet 019 | 78 | 45.32 | 48.87 | 49.12 |
| replay, PandaSet 090 | 78 | 43.61 | 46.64 | 46.78 |
| integrated run (whole Autoware stack on the host) | 259 | 76.29 | 84.89 | 87.83 |
| probes (80 each) | 79 | 69.4 / 45.1 / 43.6 | 73.8 / 48.5 / 47.0 | 74.3 / 48.6 / 47.2 |

  The largest round trip seen anywhere is 87.8 ms (integrated run), 62 ms under the deadline. **The first request on a cold server is another matter:** the contract check's first request (a reset stream request on a PandaSet frame, 107k points) took **168.1 ms on base and 60.9 ms on tiny**, measured by the client (the server's own `timing_ms` of that request was not recorded; `docs/phase0/tt.md` recorded 135 to 142 ms and 38 to 40 ms as server total for the shipped 48k-point sample, so the two are not contradictory), and the probe's "first request" rows (56.5 ms and others) are not the first request after READY, because the contract check was run first on purpose. A node that makes the first request of a fresh base server with a 150 ms deadline would very likely time out on it
  (inference; **not run**, because the contract check absorbed it): one lost frame and the client's 200 ms drain guard, no `Down` (it needs 3 failures in a row). **A warm-up request (`ttserve.sh smoke centerpoint <profile> -n 1`) before the node starts is therefore part of any launch recipe** (Phase 4).
- **Boot:** ready 12.9 s (base) and 12.8 s (tiny) after the start call with a warm JIT cache; the server's `boot_ms` is 7.75 s (weights 0.21 s, build 3.49 s, warmup 0.47 s). This agrees with Phase 0's 12.3 s warm boot.
- **Against the recon's extrapolation for the sample cloud** (probe p50): decode 23.4 ms (extrapolated 23), device 17.2 (19), post-processing 2.3 (3), preprocessing 22.4 (densify 5.5 + voxelise 11 = 16.5 extrapolated), server total 63.9 (about 62), round trip 69.4 (about 76).

## 8. Results (e): the integrated logging-simulator runs

Stock `logging_simulator.launch.xml` on the sample bag at 1.0x, GPU-hidden container for TT, `pointcloud_container` (`component_container_mt`) hosts the CenterPoint component; the two GPU-avoiding arguments of section 2.5 in all three runs. Source: `logging/*`, the bags, `monitor.json`; write-up recomputation `S8`, `S8b`.

| run | detection lists | period p50 / p95 / p99 / max [ms] | periods > 120 ms | periods >= 125 ms (130-ms bin and up) | mean rate [Hz] | `processing_time_ms` p50 / p95 / max | `pipeline_latency_ms` p50 (bag, all samples) | `pipeline_latency_ms` median (monitor) | multi_object_tracker input `pipeline_latency_ms` median / p95 (monitor) | tracker messages in the bag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TRT r1 | 261 | 101.6 / 121.4 / 122.0 / 131.8 | 16 | 1 | 10.192 | 3.54 / 4.13 / 5.36 | 186.5 | 187.4 | 241.0 / 334.8 | 293 |
| TRT r2 | 260 | 101.6 / 121.2 / 122.1 / 142.0 | 14 | 3 | 10.169 | 3.48 / 4.22 / 28.60 | 186.0 | 186.0 | 240.0 / 321.6 | 293 |
| **TT** | 261 | 101.3 / 121.8 / 131.9 / 132.5 | 22 | 7 | 10.204 | 79.84 / 86.00 / 91.51 | 279.8 | 276.6 | 300.6 / 401.5 | 300 |

- **Healthy in all three while they ran** (`p3_logging_verdict.py`: ego net displacement 117.85 / 117.86 / 117.85 m (first to last position of `/localization/kinematic_state`; recomputed from `first_xy` and `last_xy` of `monitor.json`) and ego path length 130.36 / 130.37 / 130.36 m (the monitor's sum over 1,335 / 1,327 / 1,335 samples; the topic is not in the bags, so this one is not re-derivable from them), GNSS pose initialisation on the first attempt, 0 CUDA lines in the TT run; `run_meta.json` says `process_died` 0 in all three, but see the next bullet: that counter reads `launch_at_end_of_run.log`, a snapshot from before the ctrl-c). The TT node was loaded as a composable node into `pointcloud_container` (`backend tt: inference on http://tt-model-centerpoint-p150-base:20000, deadline 150 ms`, `Unknown -> Up: first request succeeded`), which closes the open item "node with `use_pointcloud_container true`, intra-process" of `docs/phase3/centerpoint-backend.md`.
- **Shutdown: the TT run's `pointcloud_container` died with exit -11 after the ctrl-c.** `logging/20261121T145524Z_logging_p3_tt_base_r1/launch.log` line 984: `process has died [pid 599, exit code -11, cmd '.../component_container_mt ... __node:=pointcloud_container ...']`, during the shutdown of the other processes; the `pointcloud_container` hosts the TT CenterPoint component. In both TRT runs it finished cleanly (`process has finished cleanly`, lines 1129 and 1127). The `motion_planning_container` died with -11 in all three runs (lines 1052, 1052 and 985): the stock Autoware shutdown crash, not ours (the kernel journal holds at least 221 identical `component_conta segfault ... librclcpp.so` records at one offset (`0x2bd51`) since 2026-11-20, counted on 2026-11-22 by the verifier before its own runs, a lower bound because the kernel log is rate-limited; the investigator's own count of 92 did not reproduce here). The first version of this page, like the harness, missed the `pointcloud_container` death ("0 died processes"): `run_logging_p3.sh` counts `process has died` on `launch_at_end_of_run.log`, a snapshot from before the ctrl-c. The harness is not changed by this write-up.
  One TT run against two TRT runs cannot separate chance from a defect, so it was investigated afterwards, **chip-free** (a fake CenterPoint server and a `--no-gpu` container for TT, the GPU for TensorRT; the chip was not used and the real server was not started): `$TTAW_HOME/logs/phase3/p3_shutdown_investigation` (outside git: the investigator's harness scripts, crash reports, per-run `results.tsv`, `summary_all_runs.txt`; the summary reproduces byte for byte from the raw launch logs with the investigator's `analyze.py`). **Verdict: not a defect of `TtDetector` or the shared client; a latent stock rmw / Cyclone DDS shutdown race that the TT backend exposes more often.** Counts, re-derived from the launch logs and `results.tsv`:

  | experiment | `pointcloud_container` died (exit -11) |
  | --- | --- |
  | full stack (logging simulator, bag, then group SIGINT as in the harness), fresh runs, no instrumentation: TT / TensorRT | **5 of 20** (2 of 8, 3 of 12) / **0 of 20** (0 of 8, 0 of 12); one-sided Fisher p 0.024 |
  | earlier launch logs with the CenterPoint component in `pointcloud_container`, SIGINT shutdown: stock / TensorRT | 0 of 51 (re-counted from the launch logs under `$TTAW_HOME/logs`: 51 non-TT logs that mention `lidar_centerpoint` and end on a SIGINT) |
  | earlier integrated TT launch logs (plumbing run, fake-server run `okfake`, this window's real-server run; the `slowfake` run was clean) | 3 of 4 |
  | TT node alone, SIGINT while the bag plays and a 400 ms-per-request fake keeps a request in flight (about 100 % of the time, from the 10 Hz clouds against 400 ms, not checked per run): standalone / in a `component_container_mt` | 0 of 20 / 0 of 20 (all 40 exit 0) |
  | the same node in a component container, fast fake, bag stopped first | 0 of 20 (exit 0) |
  | TT, `librmw_cyclonedds_cpp.so` never unloaded (the only change) | 0 of 14 (`motion_planning_container` still died 14 of 14) |
  | TT, every `dlclose` made a no-op (stopped early) | 0 of 7 (`motion_planning_container` 0 of 7 too) |
  | TT, unload of the rmw library delayed by 0.4 to 0.8 s | 0 of 12 |
  | process held 0.6 s after the rmw unload: TT / stock TensorRT (`aw_ws`) | 3 of 3 / 3 of 3 |
  | with the crash reporter attached (a death or a report file counts): TT / TensorRT | 4 of 10, 3 of 12, 1 of 4 (stopped early), unreachable server 1 of 7 (stopped early) / 0 of 12, TensorRT backend from the TT-patched `aw_ws_tt` 0 of 6 |

  SIGINT to the rmw unload, from the investigator's heartbeat and `dlclose` logs (`analyze.py` output): median 919 ms (683 to 1498) for TT, 1308 ms (1077 to 1900) for TensorRT, so the TT container reaches the unload about 0.4 s earlier, presumably because it has no CUDA / TensorRT teardown; that explanation, and the claim that the earlier unload is what meets the shutdown traffic of the other processes, are **inferences from the timings and the delay experiment, not a traced cause**. The mechanism (a DDS thread executing in the address range that `dlclose` has unmapped; crash reports with the instruction pointer equal to the fault address) is the investigator's reading of its crash reports and was **not re-derived here**.
  **Not established:** which object keeps the container's DDS domain alive at the unload; why an earlier unload is hit more often; anything about the real chip server (the earlier `p3_w1` run is the only real-server evidence). The harness and the preload used by the investigator change timing; the 0.6 s-hold runs stopped at 3 each and the no-`dlclose` run at 7. **Consequence:** the exit code of the `pointcloud_container` at shutdown carries no information about the TT node; do not read it as a TT result (and note that the crash is possible in a TT stack launch at ctrl-c; it happened in 5 of 20 fresh runs).
  **No code was changed** by the investigation: patch 0002 is unchanged (sha256 `06a8a260e31e`), `count_backend_diff_cp.sh` recounted today gives the same H = 746 raw / 616 code lines (and 133 / 115 for `overlay_sync.sh`), `overlay_sync.sh export --module planner|centerpoint --out <scratch>` writes patches byte-identical to the tracked 0001 and 0002 (so both worktrees still equal their patches), `aw_ws_tt` was not rebuilt (the installed library is still `b666ec16665d`, the one the window ran). The integrated chip-session runs of this page are therefore runs of the code as it is today. The investigator's containers wrote ROS log files into `aw_ws/ros_log` and `aw_ws_tt/ros_log` (the default `/ws/ros_log`; logs only, no `src`, `build` or `install` file; not deleted because other agents' logs sit in the same directories), a deviation from the rule that the baseline workspace is not touched.
- **Object agreement** (same rule as criterion c, full-list matching; 261 frames paired, A-only 0, B-only 0): TT vs TRT r1 recall 0.9957, precision 0.9948 (all objects 0.9649 / 0.9640), class agreement 0.9951, centre error p50 / p95 / max 0.008 / 0.148 / 0.435 m, score error p95 0.0453 (the closest of all cells to the 0.05 limit; max 0.163); TT vs TRT r2 0.9935 / 0.9931; **noise pair TRT r2 vs r1 0.9940 / 0.9944**. In this run TT is as close to TRT as TRT is to itself on the full-list reading. Under the strict reading (section 4.1) TT 0.9573 / 0.9627 against the noise pair's 0.9689 / 0.9664 (margin -0.0116 / -0.0037, inside the 0.02 limit), i.e. there TT is further from TRT than TRT is from itself.
- **Rate:** detection lists at 10.20 Hz (TT) against 10.19 / 10.17 Hz (TRT) on the receive clock, 10.000 Hz by stamps; tracker and predicted-object output are produced in all three (TT 300 tracked-object messages, TRT 293 and 293 over a 29.6 s stamp span; 88 % of them non-empty in all three). a1 is the miss of section 6.3.
- **Tracker count (not explained, hypothesis from the source):** `multi_object_tracker` runs with `publish_on_timer: false` and a minimum publish interval of 0.85 of the period, i.e. it publishes when an input arrives and 85 ms have passed, so its output count depends on the arrival pattern of its inputs. The TRT runs start with a burst of lists 0 to 10 ms apart (16 and 18 periods below 75 ms against 6 for TT), which would suppress some tracker publishes. Not verified.
- **Latency:** section 6.3 (TT +88 to +94 ms at the CenterPoint output, +60 ms at the tracker input).
- **Load:** the 1-minute load average during the TT run is dominated by the stack-launch spike (section 12); the node's own round trip in this run (p50 76.3 ms, p99 84.9 ms) is 3.7 ms slower than in the quiet standalone replay of the same bag (72.6 ms), server total 2.9 ms slower: the cost of sharing the host with about 150 Autoware nodes.

## 9. Decision: base or tiny, host-side optimisation

PLAN item: "CenterPoint base needs about 173 ms by Python call because of host pre- and post-processing, so decide in this phase whether to go to tiny or optimise the host side". (`PLAN.md`'s own Phase 0 correction already said the 173 ms was the card's first edition and the decision "is practically not needed"; the measurements agree.)

| input | backend | tiny vs base: recall / precision (ge0.5, 0.5 m) | class agreement | base `processing_time_ms` p50 | tiny p50 | difference |
| --- | --- | --- | --- | --- | --- | --- |
| sample bag | TT | 0.856 / 0.810 | 0.937 | 75.80 | 59.38 | 16.42 |
| sample bag | TensorRT | 0.856 / 0.814 | 0.938 | 3.50 | 2.18 | 1.32 |
| PandaSet 019 | TT | 0.851 / 0.923 | 0.979 | 47.14 | 40.03 | 7.11 |
| PandaSet 019 | TensorRT | 0.854 / 0.923 | 0.980 | 3.65 | 2.40 | 1.25 |

Measured on this machine (TT, stream mode, HTTP, this host):

- **Rate is not the problem for base**: callback p99 81.6 ms on the heaviest input (211k points), 47 ms on PandaSet; the output rate equals TRT's. So neither tiny nor host optimisation is needed to keep 10 Hz.
- **Tiny is 7 to 16 ms faster** (node processing p50 59.4 against 75.8 ms on the sample bag, 40.0 against 47.1 ms on PandaSet 019; server total 50.8 against 63.9 ms and 33.8 against 41.4 ms in the probe), but the saving is only the device part (17.2 -> 8.7 ms) and post-processing (2.3 -> 0.8 ms) and part of the preprocessing (22.4 -> 17.4 ms); the request decode (23.4 ms) is the same.
- **Tiny is a different model, not just a faster one:** tiny against base agree at recall 0.856 / precision 0.810 (sample bag) and 0.851 / 0.923 (PandaSet 019) on TT, and **0.856 / 0.814 and 0.854 / 0.923 on TensorRT**: the disagreement between the variants is the models', identical on both backends. The agreement of TT-tiny with TRT-tiny is close to base's (tiny c1 to c4 pass on the full-list reading, and on the strict reading with the sample-bag margin at -0.0199, section 4.1; recall 0.9889 against 0.9940 on the sample bag, 0.9956 against 0.9969 on PandaSet 019).
- **The lever is bytes per frame and host work, not the model** (decode + preprocessing = 45.8 ms of 63.9 ms). The stream design already pulled it (37.5 % of the pre-densified bytes). A node-side range crop could save at most about 12 % of the bytes (88.3 % of the sample-bag points are inside the model's range box, 90 % on PandaSet; probe `meta.num_points_in_range`), a raw-octet `/predict` route in the server (the owner's package, not done) would remove the base64 and JSON part of the decode. Neither is needed now.

**Decision (this write-up's, for the owner to overrule):** base stays the default (it matches TensorRT's default `lidar_detection_model:=centerpoint` and its output agrees with TRT's within the noise on the full-list reading of criterion c, section 4.1); tiny stays selectable through `lidar_detection_model:=centerpoint/centerpoint_tiny`, which needs a server restart (one variant per process, 12.8 s warm) and gives a different detector;
**no host-side optimisation now.** Revisit it when the host CPU is shared by four model servers (Phase 6): then the host stages (75 % of the server time on this cloud) are what competes for cores, and the raw-octet route and the crop are the first things to try.

## 10. Decision: how the bag-recorded pose becomes the ego pose

CenterPoint (densification of the previous sweep, `densification_params.world_frame_id: map`) and the tracker need the transform `map -> base_link` at every cloud stamp; localization is not run on PandaSet (no lanelet or point-cloud map exists for it).

**Decision:** the converter writes the pose as TF, and nothing else is needed for the lidar track:

- `/tf` `world -> base_link` at every lidar stamp (10 Hz), from `poses.json`: translation = pose position (+ optional z offset, default 0), rotation `q_wb = q_wl (x) Rz(+90 deg)` (the PandaSet pose frame is x right / y forward, base_link x forward); `/tf_static` `map -> world` identity and `base_link -> LIDAR_TOP`. The points are written in `base_link` (`x_b = y_pose, y_b = -x_pose`, intensity raw `uint8`, `PointXYZIRC` step 16).
- Stamps: cloud, TF and odometry share one stamp conversion; **the cloud is stored 50 ms after its stamp** (TF at its stamp), otherwise 9 of 20 lookups lost the race against the TF in a test. No `/clock` in the bag: replay with `ros2 bag play --clock 100`. rosbags writer version 8 (version 9 is unreadable by Humble).
- Odometry and acceleration (`/localization/kinematic_state`, `/localization/acceleration`) are also written (velocity by central differences) but no node consumed them in this window.
- The **Autoware sample bag** is the opposite case: localization stays on (GNSS initialisation, NDT, EKF) in the integrated run, and the standalone replay input is a recording of that stack's `/tf` (+ clouds), so the first 3.08 s of the bag have no `map -> base_link` (35 clouds, no detections in either backend, as live).

Evidence: (i) the converter's host check moves all 80 clouds back into the world frame with the bag's own TF and gets the PandaSet points (max error 1.05e-5 m, 8.5 M points of 019), and an independent re-derivation by a reviewer (own CDR parser, Rodrigues rotation) agrees on all of it; (ii) in this window the real nodes consumed the bags: **80 of 80 detection lists for 80 clouds** on both sequences with TRT and with TT, no TF warning other than the single "Detected jump back in time. Clearing TF buffer" at the start of playback, so every lookup at a cloud stamp succeeded;
(iii) TT and TRT agree on those bags to the noise floor (section 4: recall and precision within 0.0008 of the noise pair on the full-list reading, within 0.0077 on the strict one), i.e. the two backends use the pose identically (the server densifies the previous sweep from the pose the node sends; the contract check showed the stream pair equals the pre-densified cloud, 93 against 93 detections).
**Not decided / not shown:** the z offset (0 against -0.29 m; the `_z029` bags exist and were not run), the second lidar (`_d01` bags exist, not run), the height of `LIDAR_TOP` and the can_bus layout for the camera track (section 14), looping a bag (a loop keeps TF working, 258 of 258 lookups, but the first frame of each loop sees a backwards stamp, so the TT node sends `reset=true` and comparisons stay single-pass), and whether the pose is *accurate* (no annotation was used).

## 11. GPU hidden

Per TT run, from `provenance.txt`, the node log and the host sampler (`S11`): `gpu: none (container started with --no-gpu; the host GPU is not used)`, `CUDA_VISIBLE_DEVICES in container: []`, `nvidia device nodes in container: []`, 0 CUDA error lines in `node.log` / `launch.log`
(`cudaError`, `Failed to load node`), and the host's compute-application list sampled every 3 s while the container ran: **6 of 6 TT runs pass (5 replays, 1 integrated run)**, 19, 19, 11, 11, 11 and 37 samples, never a compute process. The 11 `server/gpu_apps_host_*.txt` files (probes and replays, two instants each: before and after) list no compute application.
The 12 TRT runs used the RTX 5090 (`gpu: NVIDIA GeForce RTX 5090`, `gpu=used` in the manifest). This is **case A** as in Phase 1 and 2 (no GPU device and no driver in the container; the CUDA toolkit and TensorRT libraries stay in the image and the component still links them; a node with the default backend in the same container aborts with `cudaErrorInsufficientDriver`, shown by the node author's negative control).
The only other CUDA users of the stock logging simulator were switched off (section 2.5).

## 12. Anomalies of the window (every one)

1. **Exit condition FAIL by the pre-registered criteria:** a1 and a3 on the sample bag (base and tiny), a1 on the integrated run (sections 6.2, 6.3). Kept as results; nothing was rerun. (*Afterwards, 2026-11-22: PASS under the owner-revised rate criteria, REVISION 2, decided after the results were known; this item stays as recorded: sections 3.1, 6.4.*)
2. **The sample bag's input cadence fails a1 by itself** (p99 131.8 ms), a criterion flaw (section 6.3).
3. **Start-up transition** of every sample-bag run: 35 clouds without TF, 0.5 s TF waits, queue backlog; TT loses one frame (3.558 s) that TRT does not; in the integrated TT run the first 23 periods are 71 to 92 ms while the queue drains (section 6.3).
4. **Integrated a1, upper end of the period distribution (p99):** 7 periods >= 125 ms (TT) against 1 and 3 (TRT); small but real (section 6.3).
5. **Latency cost:** +88 to +94 ms at the CenterPoint output, +60 ms at the tracker input; node `processing_time_ms` median 79.7 ms against 3.5 ms (it contains the round trip).
6. **Cold first request** 168.1 ms (base) and 60.9 ms (tiny), client-measured, against the 150 ms default deadline; absorbed by the contract check, never made by the node (section 7).
7. **Sample-bag disagreement larger than the noise** (section 4): recall 0.9940 against 0.9974, concentrated in TRAILER / BUS / TRUCK labels; cause not isolated; pillar-overflow frames are not the source.
8. **Diagnostics text differs** (`CenterPointTRT::detect` against `TtDetector::detect`), level and key identical; the flagged frames are identical in the replay cells (18) but not in the integrated run (item 17).
9. **Tracker message count** 300 (TT) against 293 (TRT x2) in the integrated runs, hypothesis only (section 8).
10. **Host load.** The 1-minute load average (`loadavg.txt`, 5 s samples) over the window: mean 1.70, p95 7.49, max 15.60. The standalone replays ran at 0.26 to 1.4. The integrated runs show spikes of stack launch (TT: 0.77 -> 15.6 at 23:55:50 KST, the launch started 23:55:32, the player 23:56:11) or shutdown (TRT r1: 8.5 at 23:48:22 at its shutdown, max 9.2; TRT r2 started at 3.2); a 1-minute average cannot show the load during the 30 s of playback, and no CPU or per-process record exists for it.
    The preflight gate (limit 3.0) held before every run. CPU governor `powersave`.
11. **The first recorded debug sample** of every run is the second callback (the topics are created lazily) and the slowest of the sample replay (processing 82.4 ms, round trip 79.1 ms).
12. **Server logs:** only benign warnings (`hwloc_set_area_membind` not permitted, unknown motherboard `ProArt X870E-CREATOR WIFI`, "allocating device buffers is potentially unsafe due to an active trace"); 3 of 4 1G hugepages free at preflight; 0 kernel-log lines.
13. **Provenance gap:** `sim_common.sh` copies only the planner and client rows into `provenance.txt` and labels TT runs `BASELINE: NO (planner patched ...)` through the planner row; the CenterPoint worktree state and installed-library hashes are in the replay provenance (`git diff HEAD` sha, library sha256) but not in the integrated runs' fingerprint rows.
14. **`tt-smi` on `PATH` is broken**; `~/.tenstorrent-venv/bin/tt-smi` was used (read-only, under a non-blocking `flock`).
15. **Owner stacks:** RViz `ttaw-aw-viz` is `Exited (143)` and the Diffusion Planner server is stopped; this window did not restart them (the lead does: `ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw`, `docker start ttaw-aw-viz`).
16. **SIGSEGV of the `pointcloud_container` at the ctrl-c of the integrated TT run** (exit -11, `launch.log` line 984; the `pointcloud_container` hosts the TT CenterPoint component; both TRT runs finished it cleanly; `motion_planning_container` died with -11 in all three runs, the stock shutdown crash). Not in the first version of this page ("0 died processes"), not seen by the harness (`process_died` is counted on a snapshot from before the ctrl-c). **Investigated afterwards, chip-free, 192 stack runs: not a defect of `TtDetector` or the client; a latent stock rmw / Cyclone DDS shutdown race that the TT backend exposes more often (5 of 20 fresh full-stack TT runs died against 0 of 20 TensorRT runs; the TT node alone 0 of 60), no code changed**; the cause of the higher exposure is an inference from timings, not traced (section 8). Not fixed in the harness.
17. **Pillar-overflow WARN frames of the integrated run:** the TT run flags 19 frames, both TRT runs 18 (the 18 are the replay's 18 stamps; the extra TT one is stamp 1585897273.844, section 4). "Same 18 frames" holds for the replay cells only.
18. **Criterion c depends on a matching semantics that the criterion's text does not state:** under the strict "both sides score >= 0.5" reading c4 fails in the sample-bag base cell (margin -0.0248), under the full-list matching of the tool it passes everywhere (section 4.1). The overall verdict under the ORIGINAL criteria (FAIL by a) is the same under either reading; under the owner-revised rate criteria (REVISION 2, section 3.1) the reading of c decides: PASS with the full-list matching, FAIL with the strict one (c4, sample-bag base).

## 13. What is NOT shown

- **Statistics.** One machine, one 24-minute window; TT once per input and profile, TRT twice; the noise floor rests on one pair per cell. 80 frames (7.9 s) per PandaSet sequence, 263 frames on the sample bag, 261 in the integrated run. These are observations, not distributions; no confidence interval is claimed (frames are 10 Hz correlated).
- **Accuracy.** Nothing was compared with PandaSet or any other labels; "TT equals TensorRT" is about output agreement on identical input. TRT itself is not the reference (Phase 0: rel-L2 7e-4 to 1.2e-2 against fp32 ONNX Runtime).
- **Timing validity.** CPU governor `powersave`; no load injection (the recon's "8 busy host cores" part of the deadline rule was not run; the integrated run is the only loaded condition and has no usable load record); no run with another experiment on the chip; the 1-minute load average is not a playback record.
- **Not run:** a cold first request by the node; outage drills (server killed or network cut) and 503 / 500 replies against the real server (only the contract check's 400 / 422 answers); `lidar_detection_model:=centerpoint_tiny` in the integrated stack; the `_d01` (two lidars) and `_z029` bags; looping; the node-versus-direct-server comparison object by object (only through the TRT comparison); the shutdown investigation against the real server or the chip (section 8: fake server only); case B (a build without the CUDA toolkit); QB2 or a second chip.
- **Not decided here:** the occupancy-grid override for the GPU-less runs is a deviation the owner has not confirmed; the numeric acceptance rule for "TT equals TensorRT" is our pre-registered choice (the PLAN has none).
- **The node gtests were run once in `aw_ws_tt`** (the first version of this page listed them as "not rerun in `aw_ws_tt`" and said they were run in a scratch workspace: an understatement, the workspace was `aw_ws_tt`). `build_cp_node.sh --tests` (the node author, `--no-gpu` container) left xunit results in `aw_ws_tt/build/autoware_lidar_centerpoint/test_results` with file times 22:37:47 to 22:37:56 KST, after the last edit of a source file (22:37:40, `node.cpp` and `lib/tt_detector.cpp`; installed library `b666ec16665d`, the one the window ran). They hold **28 gtests, 0 failures** (counted here from the 8 xunit files (12 testsuites): `test_tt_detector` 19, remapper 1, ml_package_version 4, ros_utils 4); with the lint testcases (copyright 37, cppcheck 35 skipped, xmllint 2, lint_cmake 1) that is 103, and the 8 ctest targets (all passed) that colcon counts as well make the 111 of its summary. **Not rerun** after the chip measurement session, by this revision's author or by the investigator (no source changed: the patch sha256 and the newest source file time are as above), and the gtests never ran inside the integrated stack.

## 14. Camera / fusion 3D detection and YOLOX: reconnaissance, Phase 3b plan, blockers

**Status of this section: reported by the recon agent, not independently re-verified.** Everything below (the dead BEVFormer link and the absence of a BEVFormer repository on the AutowareFoundation organisation, the contents and licences of the two Hugging Face packages, the claim that the YOLOX weights are byte-identical to the local ones, the card latencies, the node seams and the converter-side camera-bag observations of 14.2 items 3 and 4) is as that agent, or the converter author, reported it; neither the verifier of this page nor the author of this revision re-checked it against the sources. The only things seen again on 2026-11-22: the two docker images `tt-model/bevformer-p150:1d6a797b9128` and `tt-model/yolox-p150:a4a43cce1dfa` are present locally and the pull logs (`$TTAW_HOME/logs/p3_pull_bevformer.log`, `p3_pull_yolox.log`) end with `exit=0`. The Phase 3b plan and its day counts are inference.

Read-only recon (no chip, no server started, no node run); facts are tagged, effort numbers are inference. Sources: the two Hugging Face packages and their `SERVING.md`, the pinned `autoware_universe` `9ceaccf` and the base image, the converter's camera-track bags.

### 14.1 What exists

| | BEVFormer (camera 3D) | YOLOX (2D) |
| --- | --- | --- |
| TT package | `changh95/bevformer-p150@ebb837a` (Apache-2.0, ungated); pulled and verified (image `tt-model/bevformer-p150:1d6a797b9128`, 5 of 5 installer checks, weights prefetched, sha256 equals the card); profiles `fast` (bf16, bfp8 in backbone stage 3, HiFi2) and `accurate` (fp32 weights, HiFi4) | `changh95/yolox-p150@c8ee921` (Apache-2.0); **a TT YOLOX package exists** (the plan assumed none; contents as reported by the recon agent, not independently re-verified); pulled and verified (image `tt-model/yolox-p150:a4a43cce1dfa`), one profile `clip6` |
| Model | re-implementation of the BEVFormer-small TensorRT export graph on the official nuScenes checkpoint; six cameras in the nuScenes slot order, virtual `LIDAR_TOP`, server owns the temporal BEV history (`stream` with `T_world_from_ego`) | **the exact Autoware default model**: YOLOX-s+ seg16 960x960 (15.5M parameters, 8 box classes + 16-class semantic mask); the local `ml_models` ONNX is byte-identical to the pinned weights; numerics follow the deployed int8 engine "in saturation" (activation clip 6) as bf16 |
| Card latency (8-vCPU host, p50, not measured here) | device 49.3 ms (fast) / 79.6 ms (accurate); served total for six 1920x1080 JPEGs 189 to 192 ms / 218 to 222 ms, about 120 ms of it base64 + image decode; first request about 6 s, a one-off about 6 s resize-kernel compile for a new image size; cold JIT "several minutes" (no number) | device 6.49 ms; served total 48.9 ms for a 1280x827 JPEG; cold JIT 222 s |
| Contract | `images` (six cameras, PNG / JPEG / `.npy`), `calibration` (`frame_id` `base_link` or `LIDAR_TOP`, intrinsics, `T_ref_from_camera`), `stream`, optional `ego` (accel, rotation rate, velocity), JSON detections in `LIDAR_TOP` (`size` [w, l, h], yaw = heading - 90 deg = the node's convention); the node's can_bus layout is NOT the training layout (the client must map the fields) | one image per request, JSON `detections`, `rois` (as the node's `DetectedObjectWithFeature`), PNG `semseg`; no camera model, no pose |
| Not covered | rigs other than the nuScenes layout (a camera seeing more than 6,144 BEV cells is refused; PandaSet 019 tested by the authors, 090 not) | yolox-tiny, the detection-only s+ model, both traffic-light detectors (different graph family: SiLU and SPP) |
| Autoware node | `autoware_tensorrt_bevformer` 0.53.0, standalone launch (`bevformer.launch.xml`), **not reachable from `autoware_launch`** (it includes only the lidar pipelines), prebuilt in the image, not built in `aw_ws` / `aw_ws_tt`; TF lookups at `this->now()`, not the message stamp | `autoware_tensorrt_yolox` 0.53.0, standalone launch, prebuilt in the image; seam for a `tt` backend: `TrtYoloXDetector::detect` |
| Licence | weights trained on nuScenes (CC BY-NC-SA); same legal-review item as `PLAN.md` risk table | trained on TIER IV data per the card; PandaSet camera frames are not anonymised (a licence plate is legible): no camera frames in booth material |

### 14.2 Blockers

1. **No TensorRT baseline for BEVFormer can be obtained** (reported by the recon agent, not independently re-verified). Autoware's `bevformer_small.onnx` is not downloadable: the README link is an archived SharePoint (`sharepointerror.aspx?scenario=UnlicensedPersonalSiteArchived`), the Autoware ansible artifacts list has no BEVFormer entry, there is no BEVFormer repo on the AutowareFoundation Hugging Face organisation, and the weights mirror's own card says the ONNX is "no longer downloadable". A TT-versus-TensorRT comparison for this module is therefore impossible as specified; alternatives, cheapest first: (1) TT against the package's own fp32 CPU reference (as the card does; answers "does TT agree with fp32", not "with TensorRT", and the table row must say so); (2) re-export an ONNX from the official checkpoint (DerryHub toolchain wants CUDA 11.6 / TensorRT 8.5 / torch 1.12, which does not support sm_120; days, real risk, not provably Autoware's graph); (3) **BEVDet or StreamPETR as the real TRT-versus-TT camera 3D pair**: public ONNX for both, TT packages `changh95/bevdet-p150` and `changh95/streampetr-p150`, Autoware nodes in the image (BEVDet is wired in `autoware_perception_launch`), but no TRT engine was built for them in Phase 0, and StreamPETR is a five-camera model trained on TIER IV data. **An owner decision.**
2. **No `tt` backend exists for either node**, and `overlay_sync.sh` / `overlay_check` allow only the planner and CenterPoint paths; a first `colcon` build of `autoware_tensorrt_bevformer` / `autoware_tensorrt_yolox` in `aw_ws_tt` is needed (they are prebuilt only in the image). BEVFormer additionally needs a decision about a deterministic TF reference time (the node uses `this->now()`).
3. **Converter contract gaps** found by the converter author (all measured or read from source): `camera_info` must exist before the first image (the node subscribes to images only after all six `camera_info` and the static `base_link <- LIDAR_TOP` are there, and takes only the first message per camera; the converter now emits camera_info with the key frames at 2 Hz, so the first frames can be lost: publish it earlier);
   the camera-extrinsic recipe of `docs/phase0/data.md` 6.4 is biased by the 50 ms camera-versus-lidar stamp offset (0.55 m at 019's 11 m/s, 0.82 m at 090's 16 m/s; the converter interpolates the lidar pose to each camera stamp: interpolated CAM_FRONT x is 0.855 m in both sequences, the naive pairing gives 0.307 and 0.013 m); the `LIDAR_TOP` height (the TT package's convention is 1.84 m above the road, the pose frame is about 0.3 m above it);
   the node's can_bus order (velocity in `[7:10]`, acceleration in `[13:16]`) differs from BEVFormer's training layout, so the TT client must map it; YOLOX needs different topics (10 Hz `/sensing/camera/camera0/image_rect_color` or `CompressedImage`) than the 2 Hz BEV key frames; a 1920x1080 `bgr8` image is 6.2 MB.
4. **Camera-bag checks that are unexplained:** at the first key frame the immediate `world -> base_link` lookup at the image stamp failed in 4 of 4 runs (15 of 16 key frames ok); a lookup at the node's `now()` (stamp + 50 ms) fails immediately in all 16 and succeeds after the TF catches up, so the node's 0.5 s `canTransform` wait is required. Root causes not established.
5. **Chip measurement session needs for 3b** (recon-time text; the YOLOX window was run on 2026-11-22: cold boot 54.5 s, chip held 14 min 57 s, section 18 and `yolox-backend.md` 12.6; BEVFormer is not run): stop the DP server and RViz; one model server at a time (BEVFormer `fast`, then `accurate` only if per-box parity matters; YOLOX `clip6`), always with `ttserve.sh start ... --wait`; both JIT caches are cold (0.0 B in `ttserve.sh status`), cold boot times on this host are unknown (card: YOLOX 222 s, BEVFormer "several minutes"; CenterPoint here took 30 s against the card's 58 s); BEVFormer needs a warm-up request (about 6 s) and a one-off about 6 s compile for 1920x1080 images.

### 14.3 Proposed Phase 3b plan (inference; effort in days)

1. **Owner decisions first:** the BEVFormer baseline (blocker 1), the order (the recon recommends **YOLOX first**: needs only images, no TF, no pose, no calibration, and a TensorRT baseline exists locally: the int8 clip-6 engine, an fp16 comparison engine and an ORT fp32 reference from Phase 0), and whether to extend the allow-list of the overlay tooling.
2. **Converter (camera side), about 1 day:** camera_info earlier or at 10 Hz, `--camera-rate` / `CompressedImage` option for YOLOX topics, `LIDAR_TOP` height decision, can_bus mapping note; re-verify with a node.
3. **YOLOX `tt` backend, about 3 to 4 days with replay and comparison:** a patch at `TrtYoloXDetector::detect` (parameters `backend`, URL, deadline of about 60 to 80 ms; send a JPEG with quality >= 95 or `.npy`, request `is_roi_overlap_segmentation=false` so the node's own remap stays authoritative, decode the PNG mask with `cv::imdecode`; do not use the npz client path, it reads only `f4`); the replay and comparison tooling of this phase is reusable except the metric: ROI matching at IoU >= 0.5 with the same label, score difference, mask pixel agreement (the node's mask message is run-length encoded, `compare_detections.py` has no decoder); report the TT difference against the int8 engine, the fp16 engine and ORT fp32 (Phase 0 measured cosine 0.94 / 0.78 for the int8 engine against fp32, so large TT-versus-int8 differences are expected).
4. **BEVFormer, about 5 to 7 days:** a patch in `callback()` after the node's own resize, TF lookups and can_bus extraction (JSON detections only, so `autoware_tt_client` needs no change; deadline of order 300 ms for a 2 Hz node, rule 4.7 applies); a deterministic comparison needs the reference time fixed (record the node's `sensor2lidar` and ego pose, or a fixed clock); the metric is the same-class BEV-centre matching of this page, `compare_detections.py` reusable if it accepts frame `LIDAR_TOP` (it does not assume `base_link` in the matching, unchecked).
5. **Chip measurement session 3b**, one session like `p3_w1`: contract check first, probes, TRT (or reference) repeats for the noise floor, TT replays; pre-register the criteria **with a measured input cadence this time** (section 6.3).

## 15. Verdict against the exit condition

| Criterion (CenterPoint, base) | Result | Evidence |
| --- | --- | --- |
| a1 rate: output period p99 | **REVISION 1 (original): FAIL** in the sample bag cell (128.2 ms, limit 120; the input itself is 131.8 ms, TRT 132.1 ms) and the integrated run (131.9 ms, limit 130; TRT 122.0 / 122.1 ms); PASS on PandaSet 019 / 090 (104.3 / 105.6 ms). **REVISION 2 (a1', limit 150 ms, the owner's relaxation after the results): PASS in every cell**, margins +21.8 ms (sample bag), +18.1 ms (integrated run), +44.4 / +45.7 ms (PandaSet) | sections 6.1 to 6.4 |
| a2 no client failure | PASS in every cell (0 timeouts, 0 `Down`, 0 probation failures, 0 ERROR diagnostics) | section 6.3 |
| a3 missing frames | **REVISION 1: FAIL** in the sample bag cell (1 frame, at the start-up); PASS elsewhere. **REVISION 2 (a3', first 2 outputs excused): PASS in every cell** (the one frame is at output index 1) | sections 6.3, 6.4 |
| a4 mean rate | PASS in every cell | section 6.2 |
| b format identity | PASS in every cell | section 5 |
| c object agreement | PASS in every cell **under the full-list matching the tool implements** (recall 0.9940 / 0.9969 / 0.9982 / 0.9957, precision 0.9931 / 0.9958 / 0.9979 / 0.9948 for sample bag / 019 / 090 / integrated; score error p95 0.017 to 0.045). **Under the strict reading (only objects with score >= 0.5 on both sides are matched) c4 FAILS in the sample-bag base cell** (recall 0.9650 against the noise pair's 0.9898, margin -0.0248, limit 0.02); c1 to c3 and c4 of the other cells hold | sections 4, 4.1, 8 |
| d GPU hidden | PASS in every cell (6 of 6 TT runs) | section 11 |
| **Exit condition** | **FAIL under the original pre-registered criteria (REVISION 1)** (a1 in 2 of 4 gated cells, a3 in 1), tiny (not gated) FAILs the same way on the sample bag; **PASS under the owner-revised rate criteria (REVISION 2, revised after the results were known)**, tiny passes too. Under the strict reading of c there would be a failing criterion (c4, sample-bag base) under either rate rule, so the exit condition is FAIL under either reading of c with the original rate criteria, and PASS with the revised ones only under the full-list reading of c | `report.md` (original), `report_rev2.md` (both verdicts), section 6.4 |

Per cell, recomputed (my own evaluation of the same criteria on my own numbers; it equals the report's; the c column is the full-list matching of the tool, `aw_sample_cloud/base` would read FAIL there under the strict reading, section 4.1). **This per-cell table is the ORIGINAL (REVISION 1) evaluation; under REVISION 2 the a1 and a3 columns read PASS in every cell (section 6.4), the other columns do not change:**

| cell | a1 | a2 | a3 | a4 | b | c | d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aw_sample_cloud/base | FAIL | PASS | FAIL | PASS | PASS | PASS | PASS |
| pandaset_019/base | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| pandaset_090/base | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| logging/base | FAIL | PASS | - | PASS | PASS | PASS | PASS |
| aw_sample_cloud/tiny | FAIL | PASS | FAIL | PASS | PASS | PASS | PASS |
| pandaset_019/tiny | PASS | PASS | PASS | PASS | PASS | PASS | PASS |

**How to read it (this write-up's reading, labelled as such):** under the full-list matching of the tool the TT backend reproduces the TensorRT detections within the TensorRT noise floor on every input (strongly on PandaSet, with a small excess on the denser sample bag that is concentrated in large-vehicle labels; under the strict "both sides score >= 0.5" matching the excess on the sample bag is 0.0248 in recall, beyond the 0.02 limit, and TT's recall is below its noise pair's in every cell), keeps the mean rate, keeps the format and runs with the GPU hidden.
The rate failures under the original criteria are (1) a criterion that the input itself fails (sample bag a1), (2) one frame lost in the start-up backlog (a3), and (3) a small real p99 excess in the integrated run (a1: 131.9 against 122 ms, a handful of periods); plus a real cost the criteria do not gate: about 90 ms more latency at the CenterPoint output (median difference 87.9 ms from output 40 on, 92.4 ms over all outputs; per-stamp median 81.3 ms). The owner relaxed a1 and a3 after seeing this (section 3.1): the three failures pass under the revised rule, (1) and (2) because the revised limits are above the input's own cadence and excuse the start-up outputs, (3) only because the limit is now 150 ms (the excess is still there, 18.1 ms of margin), and the latency is still not gated. What the relaxed rule would not catch: `docs/phase3/centerpoint-criteria-revision.md` section 6.
The PLAN's own wording of the exit condition ("a TT-versus-TensorRT comparison table per module, and each module runs without a GPU") is met for CenterPoint (and, under the owner-revised rate criteria, so are our own criteria for the CenterPoint row; under the original ones they are not); **it is not met for Phase 3, because the camera / fusion module and YOLOX are not done** (*Phase 3b update: YOLOX has since been measured and meets it, section 18; the camera / fusion module is not done and has no TensorRT baseline, so the statement for Phase 3 as a whole stays: the CenterPoint row is met, the camera / fusion 3D row is open, so Phase 3 as a whole is still not met*).

**Decisions for the owner:** (1) **TAKEN 2026-11-22 by the owner, after the results were known:** the rate criteria a1 and a3 are relaxed (section 3.1; a1' p99 <= 150 ms, a3' first 2 outputs excused), CenterPoint is PASS under the revised criteria and FAIL under the original ones, both recorded. Not done and not decided: lowering the p99 output period or the delay (the options named in the recon: a node-side crop of at most 12 % of the bytes, a raw-octet server route, tiny); the 89 ms latency stays a reported cost; (2) the BEVFormer baseline (section 14.2); (3) a warm-up step for the server in every launch recipe; (4) the occupancy-grid override (`laserscan_based`) as the accepted way to run the logging simulator without a GPU; (5) restart the Diffusion Planner server and RViz; (6) which matching of criterion c to hold: the tool's full-list matching (c passes everywhere) or the strict both-sides reading (c4 fails in the sample-bag base cell), section 4.1; (7) whether the shutdown race of section 8 needs anything beyond "do not read the container's exit code as a TT result" (it is a stock rmw / Cyclone DDS race exposed more often by the TT stack: 5 of 20 against 0 of 20 launches).

## 16. Edits made to other files for this write-up

- `PLAN.md`: the Phase 0 data checkbox ticked with an update note (the PandaSet conversion exists: both tracks, the lidar bags consumed by real nodes, the camera bags by none); the Phase 3 section with status lines, two checkboxes ticked (base / tiny decision, bag pose as ego pose), a Korean result paragraph and a list of owner decisions; one clause on the "camera / fusion model for chip 1" item of the open decisions (BEVFormer has no TensorRT baseline, BEVDet / StreamPETR are candidates). The three module-level Phase 3 checkboxes stay unticked (camera / fusion and YOLOX are not done).
- `docs/phase0/data.md`: marked **[Phase 3]** inline: the section 6 intro ("no bag has been written yet" is no longer true), the can_bus layout note, the key-frame start (frame 1) and `camera_info` gating note, the camera-extrinsic recipe of 6.4 (biased by the 50 ms stamp offset), the `LIDAR_TOP` height note, open items 3 and 4 of 6.5, the "not run" bullet of section 8.
- `docs/phase0/README.md`: the sentence "Converting PandaSet to a ROS 2 bag is the Phase 3 converter ... not done here" gets a pointer.
- `docs/phase1/README.md`: the workflow section says `overlay_sync.sh` handles two patches since Phase 3 (`apply`, `status`, `revert` loop over both, `export --module`).
- `docs/phase3/centerpoint-backend.md`: section 7 ("Not verified") gets a pointer to the items the chip measurement session verified (real server, latency, the integrated stack and the component container, tiny against a real server), and a note on the shutdown investigation (the investigator's; counts corrected and numbers checked in the verification review); section 3 gets the size of the `overlay_sync.sh` edit and who checked what; section 4.1 the breakdown of the 111 tests.
- Verification review (2026-11-22): this page and the Phase 3 section of `PLAN.md` revised for the ten findings of section 1; no checkbox changed. No script, patch or test was changed (patch 0002 `06a8a260e31e`, `count_backend_diff_cp.sh` recounted: unchanged), nothing was built or run on the chip.
- REVISION 2 (2026-11-22, the owner's relaxation of a1 and a3 after the results): `scripts/autoware/phase3_report.py` (both rule sets, the CRIT hash, the delay report, selftest 29 to 51 checks; `phase3_matrix.sh` hardcodes no limit and is unchanged), `docs/phase3/centerpoint-criteria-revision.md` (new), this page (status, sections 3, 3.1, 6.3, 6.4, 12, 15, 16, the decision list), `docs/phase3/centerpoint-backend.md` (section 7), `PLAN.md` (Phase 3 result and decisions, Korean; the Phase 3 exit checkboxes are not ticked). Nothing was rerun, no chip, no GPU, no TT server; the original `report.md` / `report.json` of the session are untouched, the recomputation is `S/report_rev2.md` / `report_rev2.json`.
- Not edited although mentioned: `docs/phase0/tt.md` (the cold first request of 168 ms is a new data point on a different request, not a contradiction of the 135 to 143 ms recorded there); `docs/phase1/design.md` (a Phase 1 design record).
- New: `S/writeup/` (`p3_dump_bags.py`, `p3_writeup_recompute.py`, `p3_make_tables.py`, `README_template.md`, `assemble_readme.py`, `dump/`, `recompute_output.txt`, `recompute.json`, `tables.md`; outside git). No script of the repository was edited by this write-up; nothing was committed.

## 17. Phase 3b: YOLOX (added 2026-11-22; sections 1 to 16 above are Phase 3a and unchanged)

**Status in one paragraph (at the end of the build, before the chip measurement session; the session and its results are section 18).** The YOLOX `tt` backend, the replay and comparison tools and the chip-session harness were **built and tested without the chip**; **no TT result existed** (no server was started, the chip was not used; the owner's Diffusion Planner server and RViz session were not touched). The exit condition of Phase 3 for this module was therefore not met at that point; it needed the chip measurement session (which ran afterwards, section 18). The module-comparison checkbox of `PLAN.md` was not ticked at that point. A second workflow fixed what two independent reviews found (tests, harness, report, documents; `yolox-backend.md` section 11), still without the chip. What was built, with the counts, the commands and the list of what was not run: `docs/phase3/yolox-backend.md` (design: `docs/phase3/yolox-design.md`, section 0 lists the deviations found while building).

| Item | State | Where |
| --- | --- | --- |
| YOLOX `tt` backend (patch 0003, five parameters, 32 new gtests) | done, chip-free: 97 tests, 0 failures (17 cppcheck skips); node production code 814 changed lines (664 without blanks and comments), TensorRT code not removed; 30 deliberate defects (18 + 12 of the review-fix pass): all caught except one that no GPU-free test can see (the stock path's failure log) | `yolox-backend.md` sections 1 to 4, 11 |
| Class layouts of the shared library | `TrtYoloXDetector` / `TrtYoloXDetectorConfig` unchanged on purpose (the prebuilt traffic-light pipeline holds the first by value); checked with the compiler and `nm` against the pristine headers and the prebuilt libraries. The design's rule missed these two classes; found while building | `yolox-backend.md` sections 1, 4; `yolox-design.md` section 0 |
| TensorRT baseline replay (GPU, no chip) | done on the 80-frame 019 front bag: 80 / 80 / 80, 2,949 ROIs, output period p99 103.6 ms; the PATCHED package with the default backend gives an output identical to the prebuilt one (also the TensorRT repeat) | `yolox-backend.md` section 5 |
| Real server application with a StubModel (no device) as the TT side | node plumbing 15 of 15 checks: 80 / 80 / 80, format IDENTICAL to the TensorRT node, GPU hidden, negative control; the first run lost 7 of 80 frames to the cold first request and led to a server warm-up step | `yolox-backend.md` section 5 |
| Camera bags and converter options | six 80-frame 10 Hz single-camera bags (`--track yolox`), pixel-exact against the dataset JPEGs, camera_info before the first image; converter self-test 73 checks (53 before), old bags still pass their checks; the lidar track is identical to the old converter's, the default camera track differs only in the camera_info storage time (1 ms earlier, on purpose), `--camera-info-lead-ms 0` gives the old bag exactly | `yolox-backend.md` section 6 |
| Comparison tool, fp32 reference, floor | `compare_yolox.py` (41 self-test checks; the matching semantics stated in the docstring and the pre-registration: all ROIs of both lists, same label, IoU >= 0.5, no second score band); floor of fp32 clip6 against TensorRT int8 on 80 frames: recall 0.9586, precision 0.9525, mask 0.9833; relu negative control precision 0.6034 | `yolox-backend.md` section 7 |
| Pre-registered criteria | `phase3b_report.py` (59 self-test checks), REVISION 1 written before any TT output existed and REVISION 2 (run completeness, degenerate output is a failure; logic only, the numbers of the criteria unchanged, `--crit-hash` checks that), **ours**, with the TensorRT-only data that had been seen disclosed in its header. Committed by the lead in `7c912de` 20 seconds before the window's first preflight (the frozen copy is byte-identical, `--crit-hash` unchanged, section 18) | `yolox-backend.md` section 8 |
| Chip-session harness | `phase3b_matrix.sh` rehearsed end to end with a fake server (the real server app with a StubModel): all runs `ok`, report marked REHEARSAL, c1 to c5 FAIL as they must for a stub; the chip-session control flow was also run against a FAKE `ttserve.sh` (start, contract check, smoke, runs, stop, interrupt); the real `ttserve.sh` was never called before the window (it was used in it, section 18) | `yolox-backend.md` sections 8, 9 |
| Chip measurement session | **run 2026-11-22 (session `p3b_w1`, section 18)**: the owner's RViz container had been stopped by hand by the lead a few seconds after the pre-registration commit (not recorded in the session; inferred from the times) and the planner server was found down by the first preflight (the harness stopped neither), cold boot 54.5 s (card 222 s), chip held 14 min 57 s, first client = the contract check (24 of 24 PASS) | section 18; `yolox-backend.md` sections 9, 12 |
| BEVFormer / camera 3D | untouched (no TensorRT baseline; owner decision pending) | section 14 above |


## 18. Phase 3b results: YOLOX on the chip, measurement session `p3b_w1` (added 2026-11-22)

Sections 1 to 16 are Phase 3a (CenterPoint), section 17 is the YOLOX build; this section is the YOLOX measurement. Window: 2026-11-22 06:03 to 06:28 KST (21:03Z to 21:28Z on 2026-11-21), the chip held 14 min 57 s, one session directory, one server session, 29 run records (8 TRT, 7 fp32 reference, 14 TT), all `ok` on attempt 1. The tables, the timeline, the commands and the source of every number are in `docs/phase3/yolox-backend.md` section 12; this section is the verdict, the readings and the decisions.

Notation: `S` = `$TTAW_HOME/logs/phase3b/p3b_w1` (`/home/deepgadget/ttaw-phase0/logs/phase3b/p3b_w1`, outside git), `W` = `S/writeup`. "TT" = `backend: tt`, GPU hidden, the real server `tt-model-yolox-p150-clip6` on the p150a; "TRT" = the stock prebuilt node with the int8 engine on the GPU. "Lossless pass" = `npy` at 0.2x with a 500 ms deadline; "JPEG pass" = q95 JPEG at 10 Hz with a 100 ms deadline. "Floor" = the fp32 clip6 reference run against TRT (TT-blind). A cell is one camera of one PandaSet sequence, 80 frames (7.9 s): gated `p019_front`, `p090_front`; reported `p019_front_left`, `p019_front_right`, `p090_front_left`, `p090_front_right`.
**How the numbers were checked.** Every number of this section and of `yolox-backend.md` section 12 was re-derived from the raw files (the 22 recorded replay bags and the 2 input bags read with the `rosbags` library, the fp32 reference run files, `contract/`, `server/`, the node logs, `loadavg.txt`, `runs.jsonl`, the ttserve logs) with own code that imports no repository code (`W/p3b_*.py`); `W/p3b_crosscheck.py` compares the recomputation with `S/report.json`: **265 of 265 numbers equal**. Where the harness' printed value differs it is said (only `report.md` prints the p090 floor score p95 as 0.0548: double rounding of 0.0547499).

### 18.1 Verdict against the exit condition (YOLOX)

| Criterion (pre-registered, ours; gated cells `p019_front` / `p090_front`) | Result | Evidence |
| --- | --- | --- |
| a1 output period p99, JPEG pass | **PASS** 101.99 / 103.58 ms (limit 120; TRT r1 104.1 ms in both) | `yolox-backend.md` 12.5 |
| a2 no client failure | **PASS**: 0 `no reply`, 0 `detection failed`, 0 `Down`, 0 probation lines in the 14 TT runs (14 x `Unknown -> Up` on the first request) | 12.9 |
| a3 no frame lost against TRT r1 | **PASS** 0 / 0 | 12.2 |
| a4 mean rate | **PASS** 10.4134 / 10.4175 Hz = 0.999 / 1.000 x TRT r1 (the input is 10.0 Hz; see 18.4) | 12.5 |
| b format identity | **PASS** (report: 0 mismatches, 40 object fields checked, in both TT-versus-TRT pairs of every cell; the `DIFFERENT` lines of `compare.md` are the pairs with the fp32 reference run, which has no ROS metadata, not gated; own check on all six cells: same topics, types, `frame_id`, mask geometry, label sets, offered QoS; TT adds the three `debug/tt/*` topics) | 12.2 |
| c1 to c4 TT lossless vs TRT (recall / precision / score p95 / mask) | **PASS** 0.9569 / 0.9534 / 0.0433 / 0.9833 and 0.9483 / 0.9307 / 0.0527 / 0.9878 against the lines 0.9386 / 0.9325 / 0.0648 / 0.9633 and 0.9283 / 0.9076 / 0.0747 / 0.9677 (floor 0.9586 / 0.9525 / 0.0448 / 0.9833 and 0.9483 / 0.9276 / 0.0547 / 0.9877) | 12.3 |
| c5 TT lossless vs the fp32 reference (card's gates 0.95 / 0.95 / 0.05 / 0.99, score as p95) | **PASS** 0.9912 / 0.9939 / 0.0064 / 0.9987 and 0.9871 / 0.9903 / 0.0066 / 0.9988 | 12.3 |
| c6 repeats | **PASS**: TRT r2 and TT lossless r2 are byte-identical to r1 (80 of 80 objects and 80 of 80 mask messages, both gated cells) | 12.2 |
| d GPU hidden | **PASS** 14 of 14 TT replays (and the contract check's node run); 234 host samples of the GPU, none with a compute process of the container (no positive control in this window: the sampler never ran next to a TRT replay here, so the claim rests on the container-side checks: no `/dev/nvidia*`, empty `CUDA_VISIBLE_DEVICES`, no CUDA error) | 12.9 |
| e run completeness | **PASS**: every run `ok`, 80 / 80 / 80, all frames paired | 12.2 |
| **Exit condition (pre-registered)** | **PASS**; the four reported cells pass as well (c6 is undetermined there: no TRT repeat) | `S/report.md`, recomputed |
| **The PLAN's wording** ("a TT-versus-TensorRT comparison table per module, each module GPU-free") | **met for YOLOX**. **Phase 3 as a whole is not met**: the camera / fusion module has no TensorRT baseline (section 14) and the CenterPoint rate criterion failed under the original pre-registered criteria in 3a (it passes under the owner-revised criteria, decided after the results, section 15) | |

Pre-registration, checked (the commit date is local git metadata, there is no external timestamp; what counts is the frozen copy and that the first TT output, 21:14:14Z, came about 11 minutes after the commit): commit `7c912de` (06:03:25 KST) is 20 s older than the first preflight; the frozen scripts are byte-identical to the repository (`diff -rq`), the frozen `phase3b_report.py` has the sha256 of the committed file, `--crit-hash` prints `f1dadc6596bbdd2a` = pre-registered, unchanged. The criteria are still ours (the PLAN has no numeric target). Unlike 3a the matching semantics (all ROIs of both lists, same label, IoU >= 0.5, no second score band) was fixed in the tool before the data, so the strict-versus-full-list question of 3a (section 4.1) does not arise.

### 18.2 What the PASS shows and what it does not

- **TT agrees with the fp32 reference to 0.987 to 0.995, and the criteria are floor-relative.** The lines c1 to c4 are the floor minus 0.02 (absolute minima 0.90 / 0.90 / 0.95): the distance of an ideal fp32 implementation from the int8 engine. TT lies **on** the floor: TT minus floor is -0.0024 to 0.0000 in recall, -0.0000 to +0.0030 in precision, -0.0021 to +0.0006 in score p95 and -0.0001 to +0.0004 in mask agreement over the six cells; against the fp32 reference TT agrees to 0.987 to 0.995 (recall), 0.990 to 0.996 (precision), 0.006 to 0.007 (score p95), 0.996 to 0.999 (mask). **Of the 10,287 TRT ROIs of the six cells the fp32 reference has no partner for 400 and TT for 411; 377 are the same ROIs** (94 % of the reference's misses, 92 % of TT's); 78 % of the ROIs TT misses (77.5 % of those the reference misses) have a TRT score below 0.5 (median 0.402; the node's threshold is 0.35). So the 3 to 5 % disagreement with TensorRT is the int8 engine's own distance from fp32 on borderline detections, not a TT-specific error.
- **It does not show "TT = TRT".** TT agrees with TRT int8 as well as an fp32 implementation does: TT's own agreement with TRT is recall 0.948 to 0.972, precision 0.931 to 0.967, mask 0.954 to 0.988 (the floor, fp32 reference against TRT, is 0.948 to 0.973 / 0.928 to 0.967 / 0.954 to 0.988, and TT lies within -0.0024 to +0.0030 of it): **not bit-identical, not 0.99**. A flat "0.95 against TRT" would have failed `p090_front` for TT (0.9483 / 0.9307) and for the fp32 reference (0.9483 / 0.9276). The TRT anchor is itself the locally built fixed-range int8 engine whose distance from fp32 was already large in Phase 0 (`PLAN.md` risk table); if fp32 is the truth, the engine is the outlier. The test cannot see a TT up to 0.02 worse than the fp32 reference; c5 is the check that can (0.987 to 0.995).
- **The test can fail (negative control).** The fp32 reference with `relu` numerics (the ONNX as shipped, which the chip does not serve) against TRT on `p019_front`: recall 0.9200, precision 0.6034, score p95 0.3179, mask 0.7852 against the lines 0.9386 / 0.9325 / 0.0648 / 0.9633: **c1 to c4 all fail**. A control of the reference's numerics mode, one cell, not an experiment on the chip: it shows that a gross numerics error is caught and bounds nothing between "none" and "wrong activation".
- **c5's score gate is a p95, the card's is a maximum** (relaxed in the pre-registration, design 7.3): the maximum TT-versus-reference score difference is 0.1054 / 0.2173 / 0.0703 / 0.2157 / 0.0212 / 0.1622 per cell, 14 of 10,309 matched pairs differ by more than 0.05 (scores between 0.37 and 0.76); against the card's literal maximum rule five of the six cells would not pass.

### 18.3 The JPEG pass is the deployment candidate, and it loses accuracy

The lossless pass cannot hold 10 Hz (callback p50 112.5 to 113.8 ms, 8.29 MB per request); the JPEG pass (about 0.6 to 0.7 MB per request) is the one that does. Its agreement is **reported, not gated** (the pre-registered verdict gates the JPEG pass by a1 to a4, b and e only).

| cell | JPEG vs TRT (recall / precision / score p95 / mask) | margin to the floor-relative lines c1 / c2 / c3 / c4 (hypothetical, not gated) | JPEG vs lossless (recall / precision / mask) | JPEG vs fp32 ref (recall / precision / mask) |
| --- | --- | --- | --- | --- |
| p019_front | 0.9440 / 0.9421 / 0.0567 / 0.9796 | +0.0054 / +0.0096 / +0.0081 / +0.0163 | 0.9595 / 0.9611 / 0.9891 | 0.9565 / 0.9607 / **0.9891** |
| p090_front | 0.9302 / 0.9210 / 0.0674 / 0.9872 | **+0.0018** / +0.0134 / +0.0073 / +0.0195 | 0.9408 / 0.9493 / 0.9939 | **0.9410** / 0.9525 / 0.9938 |
| p019_front_left | 0.9508 / 0.9594 / 0.0712 / 0.9509 | **-0.0013** / +0.0127 / +0.0048 / +0.0009 | 0.9588 / 0.9718 / 0.9817 | 0.9588 / 0.9729 / **0.9814** |
| p019_front_right | 0.9670 / 0.9581 / 0.0503 / 0.9512 | +0.0144 / +0.0162 / +0.0146 / +0.0012 | 0.9723 / 0.9729 / 0.9852 | 0.9717 / 0.9735 / **0.9851** |
| p090_front_left | 0.9586 / 0.9443 / 0.0784 / 0.9509 | +0.0145 / +0.0002 / **-0.0020** / +0.0009 | 0.9710 / 0.9552 / 0.9844 | 0.9683 / 0.9538 / **0.9841** |
| p090_front_right | 0.9586 / 0.9502 / 0.0598 / 0.9720 | +0.0129 / +0.0141 / +0.0067 / +0.0195 | 0.9689 / 0.9672 / 0.9910 | 0.9678 / 0.9689 / 0.9907 |

- **Is any JPEG-versus-TRT number below the floor-relative thresholds? Yes, in two of the four reported cells:** `p019_front_left` recall 0.9508 against 0.9520 (c1, -0.0013) and `p090_front_left` score p95 0.0784 against 0.0763 (c3, -0.0020); in the gated cells the margins are positive but thin (recall +0.0054, and **+0.0018** in `p090_front`). Every JPEG recall is 0.0055 to 0.0213 below the floor: the JPEG pass spends most of the 0.02 slack. Relative to the lossless pass the JPEG pass loses 0.5 to 2.0 points of recall, 0.4 to 2.1 of precision and 0.06 to 0.79 of mask agreement against TRT; against the lossless output as the baseline its recall is 0.9408 to 0.9723 (2.8 to 5.9 points of the ROIs differ) and its mask agreement 0.9817 to 0.9939.
- **Against the card's own gates** (JPEG vs the fp32 reference, bold in the last column) the JPEG pass would fail in **five of six cells, both gated ones included** (`p090_front` recall 0.9410; mask below 0.99 in four cells; only `p090_front_right` passes).
- **If the JPEG path is the deployment path**, the deployed accuracy is this table, not the lossless rows of 18.2. The cause is re-encoding an already decoded frame (the dataset frames are JPEGs; the node holds the decoded pixels). Remedies, **none run**: pass the camera's original JPEG bytes through (the node would subscribe to the compressed topic; lossless against the decoded image if the server's decoder equals the node's, which the design checked on the converter side; cheap; changes the node's input topology), q100 (3-frame data only: not lossless), or accept the numbers. PNG (node encode 77 to 84 ms) and `npy` (113.8 ms callback) do not fit the 100 ms period.

### 18.4 Rate, latency, timing, host work

- **Rate and period are properties of the input.** The 10.41 to 10.42 Hz mean rate of the headline and the period p99 of 101.6 to 105.1 ms (TT JPEG, six cells) are what the 10 Hz input bag gives: from frame 8 on **both TT and TRT run at 9.994 to 10.005 Hz**; the mean over all 79 periods is 10.41 to 10.43 Hz for both (TRT r1 10.415 to 10.427 Hz, TRT p99 104.1 to 107.1 ms) because the first outputs come out in a burst after a start-up stall that TRT has as well (frame 0 is 333 to 343 ms late for TRT, 362 to 363 ms for TT; cause not traced). TT is not worse than TRT in any cell; no period above 120 ms in any 10 Hz run. a4 passes by construction.
- **TT output is 30 ms later than TRT output.** From the scheduled input publish time to the receive time at the recorder, in steady state: TT 47.3 to 49.6 ms, TRT 16.5 to 18.6 ms (+29.8 to +32.4 ms at p50, +28.1 to +32.8 ms at p95), equal to the callback difference (TT 40.6 to 42.7 ms, TRT 8.1 to 11.2 ms). Node alone: YOLOX is not on the logging-simulator path, so no integrated-stack latency exists (3a: +88 to +94 ms for CenterPoint). No criterion gates latency.
- **Where the TT callback goes** (p50 41 ms, JPEG pass; per-frame composition, `yolox-backend.md` 12.6): node side (JPEG encode, base64, reply parse, PNG mask decode, class remap, overlay, run-length encoding, debug image, publish) 11.5 to 13.7 ms (28 to 32 %), HTTP layer 2.5 to 2.8 ms, server 25.8 to 26.8 ms of which the chip is about 8.2 ms (**inferred** from the sample-image requests, 8.0 to 8.4 ms; not recorded for the 1080p frames): **about 20 % chip, 80 % host work** (CenterPoint in 3a: 75 % host). The server's breakdown for the sample image: decode 7.8, preprocess 3.1, device 8.2, postprocess 0.7 ms. Round trip p50 28.4 to 29.7 ms, max 35.5 ms; request body (base64 JSON) **0.59 to 0.71 MB for JPEG against 8.29 MB for `npy`** (the recon's 0.48 MB and 6.2 MB are the raw payloads of one frame).
- **Deadline rule: keep 100 ms** (idle round-trip p99 30.63 ms <= 80; largest 10 Hz round trip 35.473 ms < 100; 0 timeout lines); the largest 10 Hz round trip and the 0 timeout lines are re-derived from raw data, the idle p50/p95/p99 (27.6 / 29.07 / 30.63 ms, n = 110) are the harness's recorded summary in `contract/contract.json` (no per-sample record exists; the maximum 167.18 ms is corroborated by the 168 ms POST gap in the server log). **But two stalls of 140 to 214 ms outside the server's own timing were seen in about 1,350 requests**: the contract check's idle series has a maximum of 167.18 ms (server maximum 28.23 ms), and one lossless frame took 293.0 ms (server 79.1 ms). Neither was in a JPEG pass (480 frames); a p99 rule does not see them; each would be a timeout at 100 ms and cost two more frames in the client's 200 ms drain guard. One event in about 680 requests, from two events: an estimate, not a measurement.
- **The earlier estimates were pessimistic** (table in `yolox-backend.md` 12.6): client round trip 28 to 30 ms against 35 to 55 ms estimated, callback 41 ms against 50 to 70 ms, cold boot 54.5 s against the card's 222 s, first request 50 ms against the feared 100+ ms, chip hold 15 minutes against 25 to 35.
- **CPU sharing.** The harness is sequential and the owner's RViz stack was down, so the TT replays ran next to nothing but their own containers: 1-minute load average 0.48 to 2.51 (at most 6 runnable tasks on 32 CPUs); **the TRT baseline replays ran under higher load (up to 4.26, the load gate's 3.61 was theirs)**, so the comparison is not biased against TT. The idle host says nothing about the busy host of QB2, where 80 % host work per frame will matter; the recon's busy-host part of the deadline rule was not run. The fp32 reference runs (CPU-heavy) ended before the chip measurement session opened (1-minute load 5.98 at the start call is their decaying average). CPU governor `powersave` as in 3a (not recorded by this session's preflight; read afterwards).

### 18.5 Server: cold boot, first request, log

- **Cold boot 54.5 s** from the `ttserve.sh start` call to READY (JIT cache empty: 0.0 B to 631.5 MB; the server's `boot_ms` 49.7 s of which warm-up 42.9 s), **the card says 222 s**; a warm boot was not measured. First request after the start: **50.4 ms** (server total 46.9 ms: decode 28.9 ms against 7.8 ms later, the lazy first image decode, inference; chip 8.4 ms) against the 100 ms deadline: unlike CenterPoint (168.1 ms in 3a) this would not have timed out the node; the two warm-up requests before each replay were 27.7 to 33.5 ms. Smoke test PASS (recall 1.000, precision 1.000, mask 0.9985, round trip 28.8 ms).
- **Server log:** 1,348 `POST /predict` 200 (82 per replay window: 2 warm-up + 80), 8 non-200 (the contract check's deliberate 422 / 400 probes and the smoke test's), no 5xx, no traceback; the 3a warnings (hugepage NUMA, unknown motherboard); **new: two `critical`-level `TT_THROW` lines in the cold warm-up** (static circular buffers beyond the L1 size, the second followed by the package's `no L1 room ... flag dropped` line): the server then reported ready and served without error; not investigated, they may recur on a warm boot.
- **Shutdown:** all 22 standalone replays (8 TRT, 14 TT) ended with `process has finished cleanly`; no `process has died`, no `-11`. The 3a rmw shutdown race was not seen (0 of 22; 3a: 0 of 60 standalone, 5 of 20 in the full stack): what 3a predicts for a standalone node, nothing about YOLOX in a full stack. The server stopped on SIGTERM in 1.3 s, the chip was released (flock free, `fuser` empty, 0 kernel-log lines).

### 18.6 Decisions for the owner that remain

1. Take the pre-registered PASS as the YOLOX module result as it stands (floor-relative: "as good as an fp32 implementation", the JPEG path not gated on accuracy), or hold YOLOX to the JPEG-path numbers of 18.3.
2. Which upload path is the deployment path: JPEG q95 (holds 10 Hz; 0.5 to 2.0 points below the lossless path against TRT; below the card's gates in 5 of 6 cells), the camera's JPEG passed through (not built, not measured), or `npy` (accurate, cannot hold 10 Hz). Whether to measure q100 and the passthrough.
3. The deadline: keep 100 ms (the rule says so) or 150 ms because of the two stalls (a request over 100 ms delays the next frame; whether 150 ms is usable is not measured).
4. A warm boot and swap time of the YOLOX server: only a cold boot (54.5 s) exists; the Phase 5 model-swap scene needs the warm number (`PLAN.md`: 12.8 to 21 s warm for CenterPoint and the planner).
5. YOLOX inside a stack and more than one camera: the node ran alone with one camera; one camera at 10 Hz is about 27 % of the server's time (inference), six cameras do not fit one server, and 80 % of the frame time is host work (Phase 4 / Phase 6).
6. A server warm-up step in the launch recipes (still advisable and cheap; the first YOLOX request did not need it).
7. The BEVFormer baseline (unchanged from 3a, section 15) and the other 3a decisions.
8. The Diffusion Planner server and the RViz session were down for the window; the lead restores them (the harness did not).

### 18.7 What was not shown

One window, one machine; one 80-frame run per cell and pass; repeats only for TRT and for TT lossless on the gated cells (**no JPEG repeat**); two PandaSet sequences, three cameras each (the same eight seconds from three viewpoints); correlated frames; no interval claimed. No accuracy against labels. One client, an idle host, `powersave` governor, no load injection, no multi-camera run, the node alone and never in a stack; the lossless pass at 0.2x says nothing about rate; the device time of the 1080p frames was not recorded; the three to five first samples of each run are not in the node's timing topics. Not run: a warm boot, the node's own cold first request (the contract check absorbed it), outage drills and 503 / 500 replies against the real server, compressed passthrough, q100, the logging simulator, the traffic-light packages with the patched library, `yolox_tiny`, QB2 or a second chip, the shutdown race in a full stack. Also unexplained: the lost reason of the failed preflight at 21:06:02Z (the load gate had stopped the previous invocation at 3.61), the two `TT_THROW` lines, the two stalls. The harness recorded no deviation (`deviations.txt` empty) for the load-gate stop, the failed preflight and the three invocations.

### 18.8 Edits to other files and artefacts for this write-up

- `docs/phase3/yolox-backend.md`: new section 12 (tables, timeline, commands, readings, limits); the sentences of the title block, the "what this is and is not" paragraph, section 9 and section 10 that said that no chip result exists were marked as the state of the build.
- `docs/phase3/README.md`: this section; the title note, the status-table rows for YOLOX, the chip measurement session and the pre-registered criteria, one sentence in section 15 and the status paragraph and two rows of section 17 were updated (3a content otherwise unchanged).
- `PLAN.md`: a Korean result paragraph for the YOLOX window, the status lines of the Phase 3 items, the module comparison item with a ticked YOLOX row (the item itself and the Phase 3 exit condition are not ticked: camera / fusion is not done), the list of open decisions, one clause on the cold boot time of YOLOX in the number-correction note.
- Nothing else: no script, patch or test was changed, nothing was committed, the chip and the owner's containers were not touched, `aw_ws` and `aw_ws_tt` were not modified. New outside git: `W` (the recomputation: `p3b_dump.py`, `p3b_lib.py`, `p3b_quality.py`, `p3b_timing.py`, `p3b_extra.py`, `p3b_crosscheck.py`, `p3b_tables.py`, `build_section12.py`, their outputs, `dump/`, `tables.md`, `section12.md`).
