# Phase 5 cycling rehearsal - report of session w3

**VERDICT: READY WITH FLAGS**

Scope: Machine 1, one p150a (chip 0), N=3 cycles, one session, single or few runs; nothing about QB2 hardware, concurrency, accuracy or any Phase 3 criterion.

READY is a statement about the rehearsal (procedure and data complete), not about QB2 hardware: moving to Phase 6 stays the lead's and the owner's decision.

Flags raised: R6

The verdict is computed from the session files by ttaw_p5_report.py, never typed. Readiness fingerprint 1b6523c876619625.

## How to read the numbers

- N per cell: every number is the minimum, median and maximum over N cells or runs (N is printed in every row, the raw list is in results.json). A p99 over the N=3 cycle values is never computed.
- This is one machine, one session, not statistics: Machine 1 (one p150a, chip 0), single or few runs. A rehearsal measures; it does not establish a distribution.
- Modules run as bag replay and not integrated into an Autoware launch: yolox, bevdet, bevformer. Integrated (a launch with the module on the TT backend): planner, centerpoint.
- Bag lead-in: the swap estimate has the bag lead-in subtracted (the lead-in and the player delay are an artefact of the replay, printed apart as bag_lead_s and never added to a swap time).
- QB2 and concurrency are unverified: nothing here was run on QB2, on a chip above 0 or with two servers at once.

## What this rehearsal does not say

(the section 'what this rehearsal does not say'; it is part of the pre-registered scope)

- N: every cell is at most N=3 (one per cycle; the side swap is N=1); the numbers are single or few runs, not a distribution.
- One chip, one day, one session: Machine 1 with one p150a, one server at a time, the host as it was that day (the 1-minute load is recorded per cell).
- YOLOX, BEVDet and BEVFormer were bag replay with a standalone node, not an integrated Autoware launch; their numbers are receive periods of a replay, not end-to-end driving latency.
- The bag lead-in and the player delay are subtracted from the swap estimate and printed apart; node-internal warm-up that overlaps the lead-in is not included, so swap_to_first_output_estimate_s may under-count.
- No concurrency: there was never a second server, so nothing is known about four servers on four chips, host CPU headroom or concurrent-versus-solo latency.
- No QB2: the QB2 layout, chip numbering above 0 and board configuration were never run.
- For the integrated modules (planner, CenterPoint) the first output after a restart is not measured: swap_to_node_ready_s ends at the stack-ready marker (the three AD-API services are up), not at a first output.
- BEVDet per-request latency is not measured (the replay script does not record it); only the output period and the delay after the last image of a set are.
- A Machine 1 swap stops the only server and nothing else runs: it is an upper-bound-like baseline, not the QB2 scene time ('replace one chip, three keep running').
- Nothing about accuracy, detection quality or any Phase 3 criterion; numbers are never compared across modules or mixed into Phase 3 columns.

## Session

| item | value |
|---|---|
| session | w3 |
| created (UTC) | 2026-11-24T15:23:10Z |
| finished (UTC) | 2026-11-24T16:52:21Z |
| cycles (N) | 3 |
| CenterPoint node mode | integrated |
| git head | a813456805baab7de232964dab9ace92b84ccd33 |
| plan sha256 | d825358a86c11f2b20bb2d36a3aea77e30fa82807551a364d79b93c253a1514a |
| plan changed after session-begin | no |
| exclusive chip use (minutes) | 18.2 |
| exit code | 0 |
| restore of the standard session | ok |
| 1-minute host load at the first start | 2.86 |

## Per-module latency (ok runs only; min / median / max over the runs; definitions in results.json)

### Diffusion Planner (planner, integrated)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 80 ms (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.trajectory_period_ms.p50 | ms | 100.0 / 100.1 / 100.1 (N=3) | median of the gaps between two /planning/trajectory messages in one drive (wall clock) |
| metrics.trajectory_period_ms.p95 | ms | 104.4 / 104.5 / 109.3 (N=3) | p95 of the same gaps in one drive |
| metrics.trajectory_period_ms.p99 | ms | 107.0 / 107.1 / 114.4 (N=3) | p99 of the same gaps in one drive (one value per run; no p99 over runs) |
| metrics.trajectory_period_ms.max | ms | 112.0 / 114.1 / 117.9 (N=3) | largest gap in one drive |
| metrics.n_over_110ms | count | 1 / 1 / 14 (N=3) | number of trajectory gaps above 110 ms in one drive |
| metrics.wall_hz | Hz | 10.00 / 10.00 / 10.00 (N=3) | mean /planning/trajectory rate over the drive (wall clock) |
| metrics.inference_time_ms.median | ms | 45.0 / 45.0 / 49.1 (N=3) | median of the planner node's own debug/inference_time_ms in one drive (the server round trip is inside it) |
| metrics.inference_time_ms.p95 | ms | 48.7 / 49.0 / 55.3 (N=3) | p95 of the same series in one drive |
| metrics.processing_time_ms.median | ms | 49.9 / 50.1 / 55.0 (N=3) | median of the planner node's debug/processing_time_ms in one drive |
| metrics.time_to_first_motion_s | s | 2.5 / 2.5 / 2.5 (N=3) | seconds from engage to the first ego motion |
| metrics.drive_s | s | 34.6 / 34.6 / 34.7 (N=3) | length of the drive window |
| metrics.stack_start_s | s | 19 / 20 / 28 (N=3) | the script's own stopwatch for the Autoware stack start (provenance.txt) |
| timings.node_ready_s | s | 26.3 / 27.1 / 36.0 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 7.4 / 7.5 / 19.3 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |

- first output after a restart: not measured: an integrated stack has no output stamp the harness sees; the swap ends at the stack-ready marker

### CenterPoint (centerpoint, integrated)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 150 ms (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.processing_time_ms.median | ms | 98.3 / 103.9 / 118.9 (N=3) | median of the CenterPoint node's debug/processing_time_ms over the monitor window |
| metrics.processing_time_ms.p95 | ms | 108.6 / 118.9 / 139.0 (N=3) | p95 of the same series |
| metrics.processing_time_ms.max | ms | 118.1 / 135.8 / 154.1 (N=3) | maximum of the same series |
| metrics.roundtrip_ms.median | ms | 93.9 / 99.3 / 113.9 (N=3) | median of the node's tt/roundtrip_ms (request to reply seen by the node) |
| metrics.roundtrip_ms.p95 | ms | 103.8 / 114.5 / 135.2 (N=3) | p95 of the same series |
| metrics.roundtrip_ms.max | ms | 111.9 / 130.5 / 147.3 (N=3) | maximum of the same series |
| metrics.server_total_ms.median | ms | 85.3 / 90.5 / 102.5 (N=3) | median of the server's own total time reported in the reply |
| metrics.cyclic_time_ms.median | ms | 101.2 / 106.6 / 122.0 (N=3) | median of the node's debug/cyclic_time_ms |
| metrics.period_wall_ms.p50 | ms | 101.3 / 106.6 / 122.8 (N=3) | median wall-clock gap between two CenterPoint object lists in the monitor window |
| metrics.period_wall_ms.p95 | ms | 113 / 127.5 / 143.4 (N=3) | p95 of the same gaps |
| metrics.period_wall_ms.max | ms | 130.2 / 142.7 / 547.8 (N=3) | largest of the same gaps |
| metrics.non_empty_fraction | fraction | 1.00 / 1.00 / 1.00 (N=3) | share of the object lists that were not empty |
| metrics.stack_start_s | s | 25 / 26 / 27 (N=3) | the script's own stopwatch for the Autoware stack start |
| timings.node_ready_s | s | 33.4 / 35.5 / 37.5 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 8.7 / 9.4 / 9.7 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |

- first output after a restart: not measured (integrated mode): the swap ends at the stack-ready marker
- period p99: not measured (integrated mode): monitor.json has no p99; the bag uses sim time

### YOLOX (yolox, replay)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 100 ms (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.receive_period_ms.p50 | ms | 98.4 / 99.1 / 99.5 (N=3) | median gap between two output messages as the recorder received them (bag storage time) |
| metrics.receive_period_ms.p95 | ms | 104.8 / 105.2 / 106.4 (N=3) | p95 of the same gaps in one replay |
| metrics.receive_period_ms.p99 | ms | 107.0 / 108.3 / 109.6 (N=3) | p99 of the same gaps in one replay (80 messages: 79 gaps, so a p99 is the second-largest gap; one value per run) |
| metrics.receive_period_ms.max | ms | 109.2 / 110.1 / 111.5 (N=3) | largest gap in one replay |
| metrics.gaps_over_120ms | count | 0 / 0 / 0 (N=3) | number of gaps above 120 ms in one replay |
| metrics.gaps_over_150ms | count | 0 / 0 / 0 (N=3) | number of gaps above 150 ms in one replay |
| metrics.n_outputs | count | 80 / 80 / 80 (N=3) | output messages recorded |
| metrics.debug.processing_time_ms.median | ms | 50.2 / 50.4 / 51.5 (N=3) | median of the node's debug/processing_time_ms (decoded from the Float64Stamped topic of the bag) |
| metrics.debug.cyclic_time_ms.median | ms | 98.5 / 99.3 / 99.6 (N=3) | median of the node's debug/cyclic_time_ms |
| metrics.debug.roundtrip_ms.median | ms | 34.3 / 34.6 / 35.7 (N=3) | median of the node's tt/roundtrip_ms |
| metrics.debug.server_total_ms.median | ms | 30.4 / 30.8 / 31.5 (N=3) | median of the server's own total time reported in the reply |
| timings.node_ready_s | s | 12.8 / 12.8 / 13.2 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 6.1 / 6.3 / 6.3 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |
| timings.first_output_after_play_start_s | s | 4.2 / 4.4 / 4.7 (N=3) | first output minus the player start (includes the player delay and the bag lead-in; play start has 1 s resolution) |

- first_inference_s: not measured: the replay records the output, not the input

### BEVDet (bevdet, replay)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 300 ms (UNMEASURED DRAFT) (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.output_period_ms.p50 | ms | 492.8 / 497.3 / 498.1 (N=3) | median gap between two /bboxes (or output_boxes) messages as the recorder received them |
| metrics.output_period_ms.p95 | ms | 510.9 / 518.9 / 536.5 (N=3) | p95 of the same gaps in one replay |
| metrics.output_period_ms.p99 | ms | 528.9 / 542.1 / 723.7 (N=3) | p99 of the same gaps in one replay (14 gaps: printed, flagged not reliable below 100; one value per run) |
| metrics.output_period_ms.max | ms | 528.9 / 542.1 / 723.7 (N=3) | largest gap in one replay |
| metrics.delay_after_last_image_ms.p50 | ms | 548.7 / 551.4 / 555.8 (N=3) | median of: output receive time minus the receive time of the LAST image of its own set (includes the ApproximateTime hold-back of about one period) |
| metrics.delay_after_last_image_ms.p95 | ms | 564.1 / 564.2 / 607.7 (N=3) | p95 of the same delay |
| metrics.delay_after_last_image_ms.max | ms | 573.0 / 608.7 / 775.6 (N=3) | largest of the same delay |
| metrics.objects_per_frame_median | count | 206 / 206 / 206 (N=3) | median number of detected objects per output |
| metrics.n_outputs | count | 15 / 15 / 15 (N=3) | output messages recorded |
| timings.node_ready_s | s | 46.7 / 48.0 / 48.5 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 0.6 / 1.0 / 13.7 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |
| timings.first_inference_s | s | 0.6 / 0.6 / 0.7 (N=3) | first output minus first image at the recorder (includes the ApproximateTime hold-back of about one frame period) |
| timings.first_output_after_play_start_s | s | 14.1 / 14.1 / 14.2 (N=3) | first output minus the player start (includes the player delay and the bag lead-in) |

- per-request latency: not measured: the replay script does not record it

### BEVFormer (bevformer, replay)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 450 ms (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.output_period_ms.p50 | ms | 498.0 / 498.1 / 499.3 (N=3) | median gap between two /bboxes (or output_boxes) messages as the recorder received them |
| metrics.output_period_ms.p95 | ms | 505.1 / 506.6 / 508.6 (N=3) | p95 of the same gaps in one replay |
| metrics.output_period_ms.p99 | ms | 508.9 / 510.4 / 524.8 (N=3) | p99 of the same gaps in one replay (14 gaps: printed, flagged not reliable below 100; one value per run) |
| metrics.output_period_ms.max | ms | 508.9 / 510.4 / 524.8 (N=3) | largest gap in one replay |
| metrics.delay_after_last_image_ms.p50 | ms | 651.6 / 652.5 / 671.6 (N=3) | median of: output receive time minus the receive time of the LAST image of its own set (includes the ApproximateTime hold-back of about one period) |
| metrics.delay_after_last_image_ms.p95 | ms | 657.5 / 658.9 / 684.8 (N=3) | p95 of the same delay |
| metrics.delay_after_last_image_ms.max | ms | 658 / 664.7 / 691.2 (N=3) | largest of the same delay |
| metrics.objects_per_frame_median | count | 101 / 101 / 101 (N=3) | median number of detected objects per output |
| metrics.n_outputs | count | 15 / 15 / 15 (N=3) | output messages recorded |
| metrics.debug.roundtrip_ms.median | ms | 213.0 / 215.8 / 229.4 (N=3) | median of the node's per-request round trip (debug.jsonl; the k-th value belongs to the k-th output) |
| metrics.debug.encode_ms.median | ms | 7.8 / 8.0 / 9.8 (N=3) | median of the node's image encode time per request |
| metrics.debug.server_total_ms.median | ms | 203.1 / 205.5 / 218.2 (N=3) | median of the server's own total time reported in the reply |
| metrics.debug.request_bytes.median | bytes | 3.52e+06 / 3.52e+06 / 3.52e+06 (N=3) | median request size |
| timings.node_ready_s | s | 53.7 / 53.9 / 54.1 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 0.5 / 0.5 / 0.5 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |
| timings.first_inference_s | s | 0.7 / 0.7 / 0.8 (N=3) | first output minus first image at the recorder (includes the ApproximateTime hold-back of about one frame period) |
| timings.first_output_after_play_start_s | s | 17.2 / 17.2 / 17.3 (N=3) | first output minus the player start (includes the player delay and the bag lead-in) |


## Swap times (stepwise: down, up --no-request, up; pure cells only)

Headline: swap_to_node_ready_s = swap_total_s + operator gap + node_ready_s ('server restart + node restart'). Cells that waited for the chip lock are listed and excluded: none.

The cycle-1 cell of the first module is an entry (no incumbent server, so no stop): the stop segments, swap_total_s and swap_to_node_ready_s leave it out (N one lower), its start segments are included.

| incoming module | N pure of all | chip_release_s | start_to_health_s | first_request_s | swap_total_s | node_ready_s | swap_to_node_ready_s |
|---|---|---|---|---|---|---|---|
| planner | 3 of 3 | 2.5 / 2.8 / 3.2 (N=2) | 11.5 / 11.5 / 14.5 (N=3) | 0.5 / 0.5 / 0.6 (N=3) | 17.0 / 19.1 / 21.1 (N=2) | 26.3 / 27.1 / 36.0 (N=3) | 44.1 / 50.6 / 57.2 (N=2) |
| centerpoint | 3 of 3 | 2.1 / 2.1 / 2.5 (N=3) | 13.3 / 13.8 / 19.5 (N=3) | 0.7 / 0.7 / 0.8 (N=3) | 19.8 / 20.0 / 24.1 (N=3) | 33.4 / 35.5 / 37.5 (N=3) | 53.5 / 55.4 / 61.7 (N=3) |
| yolox | 3 of 3 | 2.5 / 2.6 / 2.7 (N=3) | 12.5 / 12.5 / 13.0 (N=3) | 2.9 / 3.0 / 3.1 (N=3) | 19.5 / 19.9 / 20.1 (N=3) | 12.8 / 12.8 / 13.2 (N=3) | 32.4 / 32.8 / 33.4 (N=3) |
| bevdet | 3 of 3 | 2.3 / 2.5 / 2.9 (N=3) | 15.0 / 16.0 / 22.1 (N=3) | 1.6 / 1.6 / 1.7 (N=3) | 21.0 / 24.4 / 28.1 (N=3) | 46.7 / 48.0 / 48.5 (N=3) | 67.9 / 72.6 / 76.8 (N=3) |
| bevformer | 3 of 3 | 2.7 / 2.8 / 2.8 (N=2) | 13.5 / 15.0 / 17.1 (N=3) | 2.2 / 2.3 / 2.9 (N=3) | 22.4 / 22.8 / 23.1 (N=2) | 53.7 / 53.9 / 54.1 (N=3) | 76.5 / 77.0 / 77.5 (N=2) |

First-output extension (BEVDet and BEVFormer only; the bag lead-in is printed apart and never added):

| module | first_inference_s | swap_to_first_output_estimate_s | bag_lead_s (apart) |
|---|---|---|---|
| bevdet | 0.64 / 0.64 / 0.68 (N=3) | 68.5 / 73.2 / 77.5 (N=3) | 13 |
| bevformer | 0.73 / 0.75 / 0.77 (N=3) | 77.3 / 77.8 / 78.2 (N=2) | 16 |

Per directed pair (outgoing -> incoming):

| pair | N | chip_release_s | swap_total_s | swap_to_node_ready_s |
|---|---|---|---|---|
| bevdet->bevformer | 2 | 2.7 / 2.8 / 2.8 (N=2) | 22.4 / 22.8 / 23.1 (N=2) | 76.5 / 77.0 / 77.5 (N=2) |
| bevformer->planner | 2 | 2.5 / 2.8 / 3.2 (N=2) | 17.0 / 19.1 / 21.1 (N=2) | 44.1 / 50.6 / 57.2 (N=2) |
| centerpoint->yolox | 3 | 2.5 / 2.6 / 2.7 (N=3) | 19.5 / 19.9 / 20.1 (N=3) | 32.4 / 32.8 / 33.4 (N=3) |
| planner->centerpoint | 3 | 2.1 / 2.1 / 2.5 (N=3) | 19.8 / 20.0 / 24.1 (N=3) | 53.5 / 55.4 / 61.7 (N=3) |
| yolox->bevdet | 3 | 2.3 / 2.5 / 2.9 (N=3) | 21.0 / 24.4 / 28.1 (N=3) | 67.9 / 72.6 / 76.8 (N=3) |

Cross-check health_vs_serve_end_s (poller /health ok against ttserve's own t_serve_end, limit +-4.0 s): 16 of 16 cells within the limit; values 0.13, 0.39, 0.09, 0.02, 0.54, 0.02, 0.35, 0.16, 0.35, 0.55, 0.22, 0.30, -0.03, -0.09, 0.61, 0.57.

## Boots

| module | warm-pass ready_s | cycle start_to_health_s | cycle 1 | later cycles | max/min |
|---|---|---|---|---|---|
| planner | not measured | 11.5 / 11.5 / 14.5 (N=3) | 11.5 | 11.5 / 13.0 / 14.5 (N=2) | 1.26 |
| centerpoint | not measured | 13.3 / 13.8 / 19.5 (N=3) | 19.5 | 13.3 / 13.6 / 13.8 (N=2) | 1.46 |
| yolox | not measured | 12.5 / 12.5 / 13.0 (N=3) | 12.5 | 12.5 / 12.8 / 13.0 (N=2) | 1.04 |
| bevdet | not measured | 15.0 / 16.0 / 22.1 (N=3) | 22.1 | 15.0 / 15.5 / 16.0 (N=2) | 1.47 |
| bevformer | not measured | 13.5 / 15.0 / 17.1 (N=3) | 17.1 | 13.5 / 14.3 / 15.0 (N=2) | 1.26 |

Warm pass skipped: diffusion-planner (cache-check verdict WARM before: no warm boot needed); centerpoint:base (cache-check verdict PARTIAL before, but the profile the plan serves (base) has its warm record: no warm boot needed); yolox (cache-check verdict WARM before: no warm boot needed); bevdet (cache-check verdict WARM before: no warm boot needed); bevformer:accurate (cache-check verdict PARTIAL before, but the profile the plan serves (accurate) has its warm record: no warm boot needed)

## Side swap bevformer accurate -> fast (via switch, N=1)

chip_release_s 2.6, start_to_health_s 12.3, swap_total_s 21.5, health_to_return_s 5.1, swap_to_node_ready_s 74.8 (N=1).

the JIT cache is shared with the accurate profile and the fast profile is not separately warmed, so this boot is not comparable with a cold or with a fully warm boot; N=1

## Events (not results)

- [hung_planner] the owner's planner server was 'healthy' when the session began (last POST /predict 2026-11-24T15:23:08Z)
- [takedown] take-down record: status ok
- [cache_not_warm] side.bevformer-fast.swap: the JIT cache of bevformer-fast was not warm at the start
- [discarded_attempt] takedown attempt 2: ok
- [discarded_attempt] c1.bevformer.swap attempt 1: interrupted (signal during the load gate: nothing was started)
- [discarded_attempt] c1.bevformer.swap attempt 2: not_run (interrupted by signal 15)
- [discarded_attempt] c1.bevformer.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.planner.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.planner.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.centerpoint.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.centerpoint.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.yolox.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.yolox.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.bevdet.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.bevdet.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.bevformer.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c2.bevformer.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.planner.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.planner.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.centerpoint.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.centerpoint.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.yolox.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.yolox.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.bevdet.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.bevdet.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.bevformer.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] c3.bevformer.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] side.bevformer-fast.swap attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] side.bevformer-fast.node attempt 1: not_run (interrupted by signal 15)
- [discarded_attempt] restore attempt 2: ok
- [signal] signal: TERM
- [restore] restore outcome: ok (exit code 0)
- [host_load] 1-minute host load at the first recorded start: 2.86

## Deviations

- [numeric] the host stack is not the validated one: kernel module on disk 2.12.0, the ini pins 2.11.0; SFPI 7.96.0, the validated stack has 7.71.0; the ttserve.sh pin in force is TTSERVE_EXPECT_KMD=2.12.0 (environment), the ini says 2.11.0. The owner accepted this on 2026-11-24 instead of restoring the validated versions (the desktop updater upgraded tenstorrent-dkms and sfpi after the host reboot). Boot times, the JIT cache and kernel results of this session are not comparable with the Phase 2 and Phase 3 numbers without that caveat
- [numeric] load_max = 16.0 differs from the plan (3.0)

Chain pins: 46 files pinned at session-begin, re-checked at the end: yes, drift: none.

## Readiness (pre-registered, computed)

| id | kind | status | title | detail |
|---|---|---|---|---|
| R1 | MECH | PASS | Node runs on the TT backend with the GPU hidden | planner 3 ok (integrated); centerpoint 3 ok (integrated); yolox 3 ok (replay); bevdet 3 ok (replay); bevformer 3 ok (replay) |
| R1b | FLAG | PASS | Node runs with status bad_result are listed | no node run with status bad_result |
| R2 | MECH | PASS | GPU hidden evidence | 16 node run(s) judged, 16 server start(s) with inspect evidence |
| R3 | MECH | PASS | Swap times with N | planner: 3 starts, 2 stops, 3 cells with swap_to_node_ready_s; centerpoint: 3 starts, 3 stops, 3 cells with swap_to_node_ready_s; yolox: 3 starts, 3 stops, 3 cells with swap_to_node_ready_s; bevdet: 3 starts, 3 stops, 3 cells with swap_to_node_ready_s; bevformer: 3 starts, 3 stops, 3 cells with swap_to_node_ready_s; health_vs_serve_end 16/16; warm ran or skipped with a reason |
| R4 | MECH | PASS | Per-module latency | planner 3/3 ok runs with all 5 named fields; centerpoint 3/3 ok runs with all 6 named fields; yolox 3/3 ok runs with all 2 named fields; bevdet 3/3 ok runs with all 2 named fields; bevformer 3/3 ok runs with all 2 named fields |
| R5 | MECH | PASS | Every swap stop was verified | 15 stop(s) checked (state phase=exited with t_exit, no [FAIL] line in console of the down call / recorded post-stop verdict / stop log); docker evidence: docker listed 0 tt-model-* container(s) after the stop / docker listed 0 tt-model-* container(s) after the stop (the incoming server of the switch left out) |
| R5b | FLAG | PASS | Unclean stop or tt-model mesh reset | no 'NOT clean' stop and no tt-model mesh reset during the cycles (the take-down stop of the owner's planner is an event, not scored) |
| R6 | FLAG | FLAG | Timing validity | 7 cell(s) with load_high (1-minute load >= 3.0 at start): c1.centerpoint.swap, c1.yolox.swap, c1.bevdet.swap, c1.planner.node, c1.centerpoint.node, c1.yolox.node, c1.bevdet.node |
| R7 | FLAG | PASS | Reproducibility of the boot time | max/min of start_to_health_s <= 1.5 for every module with 2 or more cells / planner: max/min 1.26, cycle 1 11.5 s; centerpoint: max/min 1.46, cycle 1 19.5 s; yolox: max/min 1.04, cycle 1 12.5 s; bevdet: max/min 1.47, cycle 1 22.1 s; bevformer: max/min 1.26, cycle 1 17.1 s |
| R8 | INFO | INFO | Warm boots against the PLAN assumption | against the PLAN assumption 'design the swap scene on warm 9-13 s' (PLAN.md:267): planner: warm-pass ready_s not measured (not measured), cycle start_to_health_s median 11.5 (confirmed); centerpoint: warm-pass ready_s not measured (not measured), cycle start_to_health_s median 13.8 (above); yolox: warm-pass ready_s not measured (not measured), cycle start_to_health_s median 12.5 (confirmed); bevdet: warm-pass ready_s not measured (not measured), cycle start_to_health_s median 16.0 (above); bevformer: warm-pass ready_s not measured (not measured), cycle start_to_health_s median 15.0 (above). The owner decides the swap-scene design. |
| R9 | MECH | PASS | Side swap bevformer accurate -> fast | N=1 via switch: swap_total_s 21.5 s, chip_release_s 2.6 s, start_to_health_s 12.3 s; node run ok. the JIT cache is shared with the accurate profile and the fast profile is not separately warmed, so this boot is not comparable with a cold or with a fully warm boot; N=1 |
| R10 | MECH | PASS | The Phase 4 verbs ran for real | verbs seen in the ledger: cache-check x2, down x15, down --include-foreign x2, launch logging x3, launch planning x3, switch x1, up x15, up --no-request x15, url x10 / warm skipped with the pre-check (cache-check) recorded |
| R11 | MECH | PASS | Standard session restored | restore ok; planner boot 11.0 s / OWNER ACTION NEEDED (information): set 2D Pose Estimate and 2D Goal Pose, press AUTO; owner-added buses and pedestrians are gone |
| R12 | MECH | PASS | Dashboard draft exists | dashboard rendered in memory from this session's results (dashboard.html not written yet; the `dashboard` verb writes the same page) verified by ttaw_dashboard: 34 checks, 0 failed |
| R13 | MECH | PASS | Record integrity | plan sha d825358a86c1..., readiness fingerprint 1b6523c876619625, 2 deviation line(s), exclusive chip use 18.2 minutes |
| R14 | MECH | PASS | Honest scope | the scope statements and the 'what this rehearsal does not say' section are printed in summary.md |
| D1 | DECISION | DECISION | ttserve.sh pre-flight refuses a second tt-model-* container | needs a named person: owner approves unfreezing; lead implements in Phase 6 with pins and tests updated |
| D2 | DECISION | DECISION | Booting on a chip above 0 has never been verified | needs a named person: owner (QB2 access); lead runs the day-1 check |
| D3 | DECISION | DECISION | Ethernet-dispatch patch on QB2 | needs a named person: lead after the owner supplies the QB2 configuration |
| D4 | DECISION | DECISION | Host CPU headroom and concurrent-versus-solo latency | needs a named person: lead measures in Phase 6; owner sets the acceptable margin and reads the result |
| D5 | DECISION | DECISION | Chip lock identity | needs a named person: owner picks the canonical file; lead aligns env.local.sh and docs |
| D6 | DECISION | DECISION | QB2 layout and chip numbering | needs a named person: owner |
| D7 | DECISION | DECISION | The planner server hung twice on 2026-11-23 | needs a named person: lead investigates; owner accepts the residual risk |
| D8 | DECISION | DECISION | Open Phase 4 owner decisions the session data informs | needs a named person: owner |

## Definitions of the swap segments

- server_stop_s: server_stop_s = down.t1-down.t0 (CLI return, includes ttserve post-checks, CLI start-up ~0.1-0.5 s)
- chip_release_s: chip_release_s = old.t_exit - down.t0 (holder exit = container gone AND lock released; independent clock; the pre-registered stop metric, also defined for via switch)
- tt_model_stop_s: tt_model_stop_s/total_stop_s/clean parsed from the stop log text ('tt-model stop took', 'total stop time' logged BEFORE post-check, 'clean shutdown' vs 'NOT clean')
- total_stop_s: tt_model_stop_s/total_stop_s/clean parsed from the stop log text ('tt-model stop took', 'total stop time' logged BEFORE post-check, 'clean shutdown' vs 'NOT clean')
- gap_stop_to_start_s: gap_stop_to_start_s = up_start.t0 - down.t1 (the harness gap between the stop call returning and the start call beginning)
- start_cli_s: start_cli_s = up_start wall (includes ttserve's 3 s poll)
- start_to_health_s: start_to_health_s = poller t_health_ok - up_start.t0 (HEADLINE start, resolution = poll period)
- pre_spawn_s: pre_spawn_s = t_spawn - up_start.t0
- lock_wait_s: lock_wait_s = t_lock - t_spawn
- preflight_s: preflight_s = t_serve_start - t_lock
- serve_s: serve_s = t_serve_end - t_spawn (ttserve's own READY definition)
- container_to_startup_s: container_to_startup_s = t_startup_complete - t_container_started (null if empty)
- start_excl_lock_s: start_excl_lock_s = start_to_health_s - lock_wait_s
- gap_start_to_smoke_s: gap_start_to_smoke_s = up_smoke.t0 - up_start.t1 (the harness gap between the boot call returning and the smoke call beginning)
- first_request_s: first_request_s = up_smoke wall = ttserve smoke -n <warm_requests of the model in the ini> (1 for every model except YOLOX, 64: a stopgap, see docs/phase5/yolox-stall.md; package smoke_test.py + 1 untimed + N timed POST /predict with the package's OWN smoke input, so one-off compiles for the node's real input shape are NOT covered here); for YOLOX swap_total_s and swap_to_node_ready_s therefore include about 2 s of warm-up burst and are not comparable with the w2 numbers
- swap_total_s: swap_total_s = last call t1 - first call t0 (T1; identity: swap_total_s = sum of call walls + recorded gaps, exact by construction)
- health_to_return_s: health_to_return_s = switch.t1 - poller t_health_ok (side swap via `switch` only: how long the CLI kept running after /health was ok)
- health_vs_serve_end_s: cross-check health_vs_serve_end_s = t_health_ok - t_serve_end must be within +-4 s
- gap_swap_to_node_s: gap_swap_to_node_s = t_node_cmd - swap.t1
- node_ready_s: node_ready_s = seconds from the node command (t_node_cmd) to the node's ready marker of the plan (replay: 'node up after N s', the node's publishers exist; integrated: 'stack ready after N s', the 3 AD-API services are up, not a first output); the resolution is in the node record
- swap_to_node_ready_s: swap_to_node_ready_s = swap_total_s + gap_swap_to_node_s + node_ready_s (HEADLINE 'server restart + node restart'; defined for all five modules; for integrated modules the marker is 'stack ready' = 3 AD-API services up, not a first output)
- first_inference_s: first_inference_s = first_output_wall - first_input_wall (BEVDet, BEVFormer only)
- swap_to_first_output_estimate_s: swap_to_first_output_estimate_s = swap_to_node_ready_s + first_inference_s (BEVDet, BEVFormer only; node-internal warm-up that overlaps the bag lead-in is NOT included, so it may under-count; the bag lead-in and player delay are printed as bag_lead_s and never added)
- node_teardown_prev_s: node_teardown_prev_s (informational, outgoing node: script exit minus its 'data complete' marker; null when the marker is not seen)
- bag_lead_s: bag_lead_s = the lead-in of the replayed bag before its first image plus the player delay (bag.lead_in_s + bag.player_delay_s); an artefact of the replay, printed separately and never added to a swap time

