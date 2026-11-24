# Phase 5 cycling rehearsal - report of session w2

**VERDICT: NOT READY**

Scope: Machine 1, one p150a (chip 0), N=3 cycles, one session, single or few runs; nothing about QB2 hardware, concurrency, accuracy or any Phase 3 criterion.

READY is a statement about the rehearsal (procedure and data complete), not about QB2 hardware: moving to Phase 6 stays the lead's and the owner's decision.

Failed items: R1, R4, R10, R11

Flags raised: R1b, R6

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
| session | w2 |
| created (UTC) | 2026-11-24T01:35:10Z |
| finished (UTC) | 2026-11-24T02:01:38Z |
| cycles (N) | 3 |
| CenterPoint node mode | integrated |
| git head | 10adb8652b7a7fb276be82cd9f6dd99a41c1b8db |
| plan sha256 | 3cfe482d68be772e79da2695e8c2fc2658ceebb5cef5e16301fa68f615cf6db8 |
| plan changed after session-begin | no |
| exclusive chip use (minutes) | 26.5 |
| exit code | 1 |
| restore of the standard session | not_run |
| 1-minute host load at the first start | 0.47 |

## Per-module latency (ok runs only; min / median / max over the runs; definitions in results.json)

### Diffusion Planner (planner, integrated)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 80 ms (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.trajectory_period_ms.p50 | ms | 100.0 / 100.0 / 100.0 (N=3) | median of the gaps between two /planning/trajectory messages in one drive (wall clock) |
| metrics.trajectory_period_ms.p95 | ms | 101.1 / 101.6 / 102.3 (N=3) | p95 of the same gaps in one drive |
| metrics.trajectory_period_ms.p99 | ms | 102.3 / 104.3 / 105.0 (N=3) | p99 of the same gaps in one drive (one value per run; no p99 over runs) |
| metrics.trajectory_period_ms.max | ms | 106.1 / 106.5 / 106.8 (N=3) | largest gap in one drive |
| metrics.n_over_110ms | count | 0 / 0 / 0 (N=3) | number of trajectory gaps above 110 ms in one drive |
| metrics.wall_hz | Hz | 10.00 / 10.00 / 10.00 (N=3) | mean /planning/trajectory rate over the drive (wall clock) |
| metrics.inference_time_ms.median | ms | 39.8 / 40.1 / 40.4 (N=3) | median of the planner node's own debug/inference_time_ms in one drive (the server round trip is inside it) |
| metrics.inference_time_ms.p95 | ms | 40.4 / 41.2 / 42.8 (N=3) | p95 of the same series in one drive |
| metrics.processing_time_ms.median | ms | 43.4 / 43.9 / 44.0 (N=3) | median of the planner node's debug/processing_time_ms in one drive |
| metrics.time_to_first_motion_s | s | 2.5 / 2.6 / 2.6 (N=3) | seconds from engage to the first ego motion |
| metrics.drive_s | s | 34.5 / 34.7 / 34.7 (N=3) | length of the drive window |
| metrics.stack_start_s | s | 17 / 18 / 18 (N=3) | the script's own stopwatch for the Autoware stack start (provenance.txt) |
| timings.node_ready_s | s | 24.0 / 24.1 / 26.2 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 6.8 / 7.3 / 7.4 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |

- first output after a restart: not measured: an integrated stack has no output stamp the harness sees; the swap ends at the stack-ready marker

### CenterPoint (centerpoint, integrated)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 150 ms (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.processing_time_ms.median | ms | 73.2 / 73.7 / 76.3 (N=3) | median of the CenterPoint node's debug/processing_time_ms over the monitor window |
| metrics.processing_time_ms.p95 | ms | 78.6 / 78.8 / 83.0 (N=3) | p95 of the same series |
| metrics.processing_time_ms.max | ms | 85.6 / 87.5 / 88.9 (N=3) | maximum of the same series |
| metrics.roundtrip_ms.median | ms | 69.2 / 69.8 / 72.4 (N=3) | median of the node's tt/roundtrip_ms (request to reply seen by the node) |
| metrics.roundtrip_ms.p95 | ms | 74.4 / 75.4 / 79.5 (N=3) | p95 of the same series |
| metrics.roundtrip_ms.max | ms | 82.0 / 84.8 / 86.1 (N=3) | maximum of the same series |
| metrics.server_total_ms.median | ms | 62.9 / 63.7 / 66.2 (N=3) | median of the server's own total time reported in the reply |
| metrics.cyclic_time_ms.median | ms | 100.0 / 100.1 / 100.2 (N=3) | median of the node's debug/cyclic_time_ms |
| metrics.period_wall_ms.p50 | ms | 98.8 / 99.4 / 99.5 (N=3) | median wall-clock gap between two CenterPoint object lists in the monitor window |
| metrics.period_wall_ms.p95 | ms | 118.6 / 121.7 / 123.2 (N=3) | p95 of the same gaps |
| metrics.period_wall_ms.max | ms | 132.2 / 136.5 / 137.7 (N=3) | largest of the same gaps |
| metrics.non_empty_fraction | fraction | 1.00 / 1.00 / 1.00 (N=3) | share of the object lists that were not empty |
| metrics.stack_start_s | s | 22 / 22 / 23 (N=3) | the script's own stopwatch for the Autoware stack start |
| timings.node_ready_s | s | 30.0 / 30.3 / 31.4 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 8.2 / 8.5 / 8.9 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |

- first output after a restart: not measured (integrated mode): the swap ends at the stack-ready marker
- period p99: not measured (integrated mode): monitor.json has no p99; the bag uses sim time

### YOLOX (yolox, replay)

N: 0 ok, 3 bad_result, 3 runs planned; request deadline 100 ms (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.receive_period_ms.p50 | ms | not measured (N=0) | median gap between two output messages as the recorder received them (bag storage time) |
| metrics.receive_period_ms.p95 | ms | not measured (N=0) | p95 of the same gaps in one replay |
| metrics.receive_period_ms.p99 | ms | not measured (N=0) | p99 of the same gaps in one replay (80 messages: 79 gaps, so a p99 is the second-largest gap; one value per run) |
| metrics.receive_period_ms.max | ms | not measured (N=0) | largest gap in one replay |
| metrics.gaps_over_120ms | count | not measured (N=0) | number of gaps above 120 ms in one replay |
| metrics.gaps_over_150ms | count | not measured (N=0) | number of gaps above 150 ms in one replay |
| metrics.n_outputs | count | not measured (N=0) | output messages recorded |
| metrics.debug.processing_time_ms.median | ms | not measured (N=0) | median of the node's debug/processing_time_ms (decoded from the Float64Stamped topic of the bag) |
| metrics.debug.cyclic_time_ms.median | ms | not measured (N=0) | median of the node's debug/cyclic_time_ms |
| metrics.debug.roundtrip_ms.median | ms | not measured (N=0) | median of the node's tt/roundtrip_ms |
| metrics.debug.server_total_ms.median | ms | not measured (N=0) | median of the server's own total time reported in the reply |
| timings.node_ready_s | s | not measured (N=0) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | not measured (N=0) | seconds from the script's 'data complete' marker to its exit (informational) |
| timings.first_output_after_play_start_s | s | not measured (N=0) | first output minus the player start (includes the player delay and the bag lead-in; play start has 1 s resolution) |

bad_result runs (the script's own verdict failed; numbers kept, no retry, NOT in the table above):

| field | unit | min / median / max (N) |
|---|---|---|
| metrics.receive_period_ms.p50 | ms | 99.7 / 99.8 / 99.9 (N=3) |
| metrics.receive_period_ms.p95 | ms | 101.5 / 101.8 / 101.8 (N=3) |
| metrics.receive_period_ms.p99 | ms | 102.4 / 103.5 / 103.6 (N=3) |
| metrics.receive_period_ms.max | ms | 497.5 / 499.6 / 500.0 (N=3) |
| metrics.gaps_over_120ms | count | 1 / 1 / 1 (N=3) |
| metrics.gaps_over_150ms | count | 1 / 1 / 1 (N=3) |
| metrics.n_outputs | count | 76 / 76 / 76 (N=3) |
| metrics.debug.processing_time_ms.median | ms | 39.9 / 40.2 / 40.9 (N=3) |
| metrics.debug.cyclic_time_ms.median | ms | 99.8 / 99.8 / 99.9 (N=3) |
| metrics.debug.roundtrip_ms.median | ms | 28.2 / 28.5 / 29.5 (N=3) |
| metrics.debug.server_total_ms.median | ms | 25.8 / 25.9 / 26.8 (N=3) |
| timings.node_ready_s | s | 11.1 / 11.3 / 11.9 (N=3) |
| timings.node_teardown_s | s | 6.0 / 6.1 / 6.2 (N=3) |
| timings.first_output_after_play_start_s | s | 3.8 / 4.5 / 4.6 (N=3) |

- first_inference_s: not measured: the replay records the output, not the input
- c1.yolox.node is bad_result (kept, not retried): bag_lead_s: the record says 0.001 s; the plan definition (bag.lead_in_s + bag.player_delay_s) gives 3.001 s, which is the value shown
- c2.yolox.node is bad_result (kept, not retried): bag_lead_s: the record says 0.001 s; the plan definition (bag.lead_in_s + bag.player_delay_s) gives 3.001 s, which is the value shown
- c3.yolox.node is bad_result (kept, not retried): bag_lead_s: the record says 0.001 s; the plan definition (bag.lead_in_s + bag.player_delay_s) gives 3.001 s, which is the value shown

### BEVDet (bevdet, replay)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 300 ms (UNMEASURED DRAFT) (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.output_period_ms.p50 | ms | 498.2 / 499.7 / 501.3 (N=3) | median gap between two /bboxes (or output_boxes) messages as the recorder received them |
| metrics.output_period_ms.p95 | ms | 506.2 / 506.3 / 510.2 (N=3) | p95 of the same gaps in one replay |
| metrics.output_period_ms.p99 | ms | 507.6 / 509.1 / 510.6 (N=3) | p99 of the same gaps in one replay (14 gaps: printed, flagged not reliable below 100; one value per run) |
| metrics.output_period_ms.max | ms | 507.6 / 509.1 / 510.6 (N=3) | largest gap in one replay |
| metrics.delay_after_last_image_ms.p50 | ms | 524.2 / 527.3 / 528.6 (N=3) | median of: output receive time minus the receive time of the LAST image of its own set (includes the ApproximateTime hold-back of about one period) |
| metrics.delay_after_last_image_ms.p95 | ms | 531.1 / 532.5 / 534.5 (N=3) | p95 of the same delay |
| metrics.delay_after_last_image_ms.max | ms | 531.2 / 532.5 / 540.1 (N=3) | largest of the same delay |
| metrics.objects_per_frame_median | count | 206 / 206 / 206 (N=3) | median number of detected objects per output |
| metrics.n_outputs | count | 15 / 15 / 15 (N=3) | output messages recorded |
| timings.node_ready_s | s | 45.0 / 45.3 / 45.6 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 0.4 / 0.4 / 0.7 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |
| timings.first_inference_s | s | 0.6 / 0.6 / 0.6 (N=3) | first output minus first image at the recorder (includes the ApproximateTime hold-back of about one frame period) |
| timings.first_output_after_play_start_s | s | 14.0 / 14.0 / 14.0 (N=3) | first output minus the player start (includes the player delay and the bag lead-in) |

- per-request latency: not measured: the replay script does not record it

### BEVFormer (bevformer, replay)

N: 3 ok, 0 bad_result, 3 runs planned; request deadline 450 ms (source: session.json).

GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): 3 PASS.

| field | unit | min / median / max (N) | definition |
|---|---|---|---|
| metrics.output_period_ms.p50 | ms | 497.2 / 498.3 / 499.5 (N=3) | median gap between two /bboxes (or output_boxes) messages as the recorder received them |
| metrics.output_period_ms.p95 | ms | 504.1 / 504.6 / 511.8 (N=3) | p95 of the same gaps in one replay |
| metrics.output_period_ms.p99 | ms | 504.4 / 504.6 / 514.1 (N=3) | p99 of the same gaps in one replay (14 gaps: printed, flagged not reliable below 100; one value per run) |
| metrics.output_period_ms.max | ms | 504.4 / 504.6 / 514.1 (N=3) | largest gap in one replay |
| metrics.delay_after_last_image_ms.p50 | ms | 622.5 / 623.8 / 625.9 (N=3) | median of: output receive time minus the receive time of the LAST image of its own set (includes the ApproximateTime hold-back of about one period) |
| metrics.delay_after_last_image_ms.p95 | ms | 631.3 / 631.7 / 631.8 (N=3) | p95 of the same delay |
| metrics.delay_after_last_image_ms.max | ms | 633.9 / 635.2 / 638 (N=3) | largest of the same delay |
| metrics.objects_per_frame_median | count | 101 / 101 / 101 (N=3) | median number of detected objects per output |
| metrics.n_outputs | count | 15 / 15 / 15 (N=3) | output messages recorded |
| metrics.debug.roundtrip_ms.median | ms | 189.8 / 191.3 / 191.4 (N=3) | median of the node's per-request round trip (debug.jsonl; the k-th value belongs to the k-th output) |
| metrics.debug.encode_ms.median | ms | 6.5 / 7.3 / 7.5 (N=3) | median of the node's image encode time per request |
| metrics.debug.server_total_ms.median | ms | 183.2 / 184.1 / 185.1 (N=3) | median of the server's own total time reported in the reply |
| metrics.debug.request_bytes.median | bytes | 3.52e+06 / 3.52e+06 / 3.52e+06 (N=3) | median request size |
| timings.node_ready_s | s | 51.3 / 51.3 / 51.9 (N=3) | seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output) |
| timings.node_teardown_s | s | 0.5 / 0.5 / 0.7 (N=3) | seconds from the script's 'data complete' marker to its exit (informational) |
| timings.first_inference_s | s | 0.7 / 0.7 / 0.7 (N=3) | first output minus first image at the recorder (includes the ApproximateTime hold-back of about one frame period) |
| timings.first_output_after_play_start_s | s | 17.1 / 17.1 / 17.1 (N=3) | first output minus the player start (includes the player delay and the bag lead-in) |


## Swap times (stepwise: down, up --no-request, up; pure cells only)

Headline: swap_to_node_ready_s = swap_total_s + operator gap + node_ready_s ('server restart + node restart'). Cells that waited for the chip lock are listed and excluded: none.

The cycle-1 cell of the first module is an entry (no incumbent server, so no stop): the stop segments, swap_total_s and swap_to_node_ready_s leave it out (N one lower), its start segments are included.

| incoming module | N pure of all | chip_release_s | start_to_health_s | first_request_s | swap_total_s | node_ready_s | swap_to_node_ready_s |
|---|---|---|---|---|---|---|---|
| planner | 3 of 3 | 1.9 / 1.9 / 1.9 (N=2) | 9.0 / 9.5 / 9.5 (N=3) | 0.5 / 0.5 / 0.5 (N=3) | 12.9 / 13.0 / 13.0 (N=2) | 24.0 / 24.1 / 26.2 (N=3) | 37.0 / 37.1 / 37.1 (N=2) |
| centerpoint | 3 of 3 | 1.4 / 1.6 / 4.1 (N=3) | 10.2 / 10.7 / 11.6 (N=3) | 0.6 / 0.6 / 0.6 (N=3) | 15.5 / 15.7 / 18.2 (N=3) | 30.0 / 30.3 / 31.4 (N=3) | 45.6 / 46.1 / 49.6 (N=3) |
| yolox | 3 of 3 | 1.5 / 1.6 / 1.7 (N=3) | 9.0 / 9.5 / 10.0 (N=3) | 0.6 / 0.6 / 0.6 (N=3) | 12.6 / 12.7 / 12.9 (N=3) | 11.1 / 11.3 / 11.9 (N=3) | 24.0 / 24.1 / 24.6 (N=3) |
| bevdet | 3 of 3 | 1.5 / 1.6 / 1.7 (N=3) | 11.5 / 11.5 / 11.5 (N=3) | 1.3 / 1.3 / 1.3 (N=3) | 16.4 / 16.4 / 16.6 (N=3) | 45.0 / 45.3 / 45.6 (N=3) | 61.7 / 61.8 / 62.2 (N=3) |
| bevformer | 3 of 3 | 1.6 / 1.8 / 2.1 (N=3) | 9.3 / 9.4 / 9.8 (N=3) | 2.8 / 2.8 / 3.3 (N=3) | 15.0 / 15.2 / 16.2 (N=3) | 51.3 / 51.3 / 51.9 (N=3) | 66.4 / 67.3 / 67.7 (N=3) |

First-output extension (BEVDet and BEVFormer only; the bag lead-in is printed apart and never added):

| module | first_inference_s | swap_to_first_output_estimate_s | bag_lead_s (apart) |
|---|---|---|---|
| bevdet | 0.61 / 0.61 / 0.62 (N=3) | 62.3 / 62.5 / 62.8 (N=3) | 13 |
| bevformer | 0.71 / 0.71 / 0.72 (N=3) | 67.1 / 68.0 / 68.4 (N=3) | 16 |

Per directed pair (outgoing -> incoming):

| pair | N | chip_release_s | swap_total_s | swap_to_node_ready_s |
|---|---|---|---|---|
| bevdet->bevformer | 3 | 1.6 / 1.8 / 2.1 (N=3) | 15.0 / 15.2 / 16.2 (N=3) | 66.4 / 67.3 / 67.7 (N=3) |
| bevformer->planner | 2 | 1.9 / 1.9 / 1.9 (N=2) | 12.9 / 13.0 / 13.0 (N=2) | 37.0 / 37.1 / 37.1 (N=2) |
| centerpoint->yolox | 3 | 1.5 / 1.6 / 1.7 (N=3) | 12.6 / 12.7 / 12.9 (N=3) | 24.0 / 24.1 / 24.6 (N=3) |
| planner->centerpoint | 3 | 1.4 / 1.6 / 4.1 (N=3) | 15.5 / 15.7 / 18.2 (N=3) | 45.6 / 46.1 / 49.6 (N=3) |
| yolox->bevdet | 3 | 1.5 / 1.6 / 1.7 (N=3) | 16.4 / 16.4 / 16.6 (N=3) | 61.7 / 61.8 / 62.2 (N=3) |

Cross-check health_vs_serve_end_s (poller /health ok against ttserve's own t_serve_end, limit +-4.0 s): 16 of 16 cells within the limit; values 0.10, 0.25, 0.04, 0.30, 0.40, 0.17, 0.31, 0.14, 0.35, 0.42, 0.25, 0.29, 0.37, 0.41, 0.38, 0.36.

## Boots

| module | warm-pass ready_s | cycle start_to_health_s | cycle 1 | later cycles | max/min |
|---|---|---|---|---|---|
| planner | 15.9 (N=1, warm pass) | 9.0 / 9.5 / 9.5 (N=3) | 9.0 | 9.5 / 9.5 / 9.5 (N=2) | 1.05 |
| centerpoint | 16 (N=1, warm pass) | 10.2 / 10.7 / 11.6 (N=3) | 10.2 | 10.7 / 11.2 / 11.6 (N=2) | 1.14 |
| yolox | 15.9 (N=1, warm pass) | 9.0 / 9.5 / 10.0 (N=3) | 9.0 | 9.5 / 9.8 / 10.0 (N=2) | 1.11 |
| bevdet | 15.9 (N=1, warm pass) | 11.5 / 11.5 / 11.5 (N=3) | 11.5 | 11.5 / 11.5 / 11.5 (N=2) | 1.00 |
| bevformer | 15.9 (N=1, warm pass) | 9.3 / 9.4 / 9.8 (N=3) | 9.3 | 9.4 / 9.6 / 9.8 (N=2) | 1.05 |

## Side swap bevformer accurate -> fast (via switch, N=1)

chip_release_s 1.5, start_to_health_s 9.2, swap_total_s 16.9, health_to_return_s 5.1, swap_to_node_ready_s 69.1 (N=1).

the JIT cache is shared with the accurate profile and the fast profile is not separately warmed, so this boot is not comparable with a cold or with a fully warm boot; N=1

## Events (not results)

- [hung_planner] the owner's planner server was 'unknown' when the session began
- [takedown] take-down record: status ok
- [cache_not_warm] side.bevformer-fast.swap: the JIT cache of bevformer-fast was not warm at the start
- [restore] restore outcome: not_run (exit code 1)
- [host_load] 1-minute host load at the first recorded start: 0.47

## Deviations

- [numeric] the host stack is not the validated one: kernel module on disk 2.12.0, the ini pins 2.11.0; the loaded module is 2.11.0, not the one on disk; SFPI 7.96.0, the validated stack has 7.71.0; the ttserve.sh pin in force is TTSERVE_EXPECT_KMD=2.12.0 (environment), the ini says 2.11.0. The owner accepted this on 2026-11-24 instead of restoring the validated versions (the desktop updater upgraded tenstorrent-dkms and sfpi after the host reboot). Boot times, the JIT cache and kernel results of this session are not comparable with the Phase 2 and Phase 3 numbers without that caveat

Chain pins: 46 files pinned at session-begin, re-checked at the end: yes, drift: none.

## Readiness (pre-registered, computed)

| id | kind | status | title | detail |
|---|---|---|---|---|
| R1 | MECH | FAIL | Node runs on the TT backend with the GPU hidden | planner 3 ok (integrated); centerpoint 3 ok (integrated); yolox 0 ok (replay); bevdet 3 ok (replay); bevformer 3 ok (replay) / yolox has 0 ok node runs, needs 3 |
| R1b | FLAG | FLAG | Node runs with status bad_result are listed | 3 node run(s) with status bad_result (numbers kept, no retry): c1.yolox.node, c2.yolox.node, c3.yolox.node |
| R2 | MECH | PASS | GPU hidden evidence | 16 node run(s) judged, 16 server start(s) with inspect evidence |
| R3 | MECH | PASS | Swap times with N | planner: 3 starts, 2 stops, 3 cells with swap_to_node_ready_s; centerpoint: 3 starts, 3 stops, 3 cells with swap_to_node_ready_s; yolox: 3 starts, 3 stops, 3 cells with swap_to_node_ready_s; bevdet: 3 starts, 3 stops, 3 cells with swap_to_node_ready_s; bevformer: 3 starts, 4 stops, 3 cells with swap_to_node_ready_s; health_vs_serve_end 16/16; warm ran or skipped with a reason |
| R4 | MECH | FAIL | Per-module latency | planner 3/3 ok runs with all 5 named fields; centerpoint 3/3 ok runs with all 6 named fields; yolox 0/0 ok runs with all 2 named fields; bevdet 3/3 ok runs with all 2 named fields; bevformer 3/3 ok runs with all 2 named fields / yolox: 0 complete runs, needs 3 |
| R5 | MECH | PASS | Every swap stop was verified | 16 stop(s) checked (state phase=exited with t_exit, no [FAIL] line in console of the down call / recorded post-stop verdict / stop log); docker evidence: docker listed 0 tt-model-* container(s) after the stop / docker listed 0 tt-model-* container(s) after the stop (the incoming server of the switch left out) |
| R5b | FLAG | PASS | Unclean stop or tt-model mesh reset | no 'NOT clean' stop and no tt-model mesh reset during the cycles (the take-down stop of the owner's planner is an event, not scored) |
| R6 | FLAG | FLAG | Timing validity | 2 cell(s) with load_high (1-minute load >= 3.0 at start): c2.centerpoint.node, c3.bevformer.node |
| R7 | FLAG | PASS | Reproducibility of the boot time | max/min of start_to_health_s <= 1.5 for every module with 2 or more cells / planner: max/min 1.05, cycle 1 9.0 s; centerpoint: max/min 1.14, cycle 1 10.2 s; yolox: max/min 1.11, cycle 1 9.0 s; bevdet: max/min 1.00, cycle 1 11.5 s; bevformer: max/min 1.05, cycle 1 9.3 s |
| R8 | INFO | INFO | Warm boots against the PLAN assumption | against the PLAN assumption 'design the swap scene on warm 9-13 s' (PLAN.md:267): planner: warm-pass ready_s 15.9 (above), cycle start_to_health_s median 9.5 (confirmed); centerpoint: warm-pass ready_s 16 (above), cycle start_to_health_s median 10.7 (confirmed); yolox: warm-pass ready_s 15.9 (above), cycle start_to_health_s median 9.5 (confirmed); bevdet: warm-pass ready_s 15.9 (above), cycle start_to_health_s median 11.5 (confirmed); bevformer: warm-pass ready_s 15.9 (above), cycle start_to_health_s median 9.4 (confirmed). The owner decides the swap-scene design. |
| R9 | MECH | PASS | Side swap bevformer accurate -> fast | N=1 via switch: swap_total_s 16.9 s, chip_release_s 1.5 s, start_to_health_s 9.2 s; node run ok. the JIT cache is shared with the accurate profile and the fast profile is not separately warmed, so this boot is not comparable with a cold or with a fully warm boot; N=1 |
| R10 | MECH | FAIL | The Phase 4 verbs ran for real | verbs seen in the ledger: cache-check x2, down x15, launch logging x3, launch planning x3, switch x1, up x15, up --no-request x15, url x10, warm x5 / not run for real: down --include-foreign (never ran) |
| R11 | MECH | FAIL | Standard session restored | restore not_run; planner boot not measured s / OWNER ACTION NEEDED (information): set 2D Pose Estimate and 2D Goal Pose, press AUTO; owner-added buses and pedestrians are gone / restore/health.json does not show the planner server /health ok (not recorded); ttaw-aw-viz is not shown as Up (not recorded); no viz process list in restore/health.json; session flag restore_done is not set |
| R12 | MECH | PASS | Dashboard draft exists | dashboard rendered in memory from this session's results (dashboard.html not written yet; the `dashboard` verb writes the same page) verified by ttaw_dashboard: 34 checks, 0 failed |
| R13 | MECH | PASS | Record integrity | plan sha 3cfe482d68be..., readiness fingerprint 1b6523c876619625, 1 deviation line(s), exclusive chip use 26.5 minutes |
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
- first_request_s: first_request_s = up_smoke wall = ttserve smoke -n 1 (package smoke_test.py + 1 untimed + 1 timed POST /predict with the package's OWN smoke input, so one-off compiles for the node's real input shape are NOT covered here)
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

