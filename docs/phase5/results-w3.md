# Phase 5 results: Machine 1 cycling rehearsal, session w3 (2026-11-25)

Written by the lead from session `w3` (`$TTAW_HOME/logs/p5_w3/`: `results.json`, `readiness.json`, `summary.md`, plus `orchestrator.log`, `events.jsonl` and the step records for the interruption; the report is copied to `docs/phase5/w3-report.md` and the generated page to `docs/phase5/dashboard-w3.html`). The comparisons with `w2` use `results.md`. A separate verifier pass checked every number against these files; its corrections are in. `results.md` is the write-up of the first session `w2` (verdict NOT READY) and its addendum; this page is the current state.

## Verdict (computed, not typed)

**READY WITH FLAGS.** Flag raised: R6. Every other item is PASS (R1, R1b, R2, R3, R4, R5, R5b, R7, R9, R10, R11, R12, R13, R14; R1b, R5b and R7 are checks that could have raised a flag and did not); R8 is information; D1 to D8 are decisions for named people and stay open.

Scope sentence printed with the verdict: Machine 1, one p150a (chip 0), N=3 cycles, one session, single or few runs; nothing about QB2 hardware, concurrency, accuracy or any Phase 3 criterion. READY is a statement about the rehearsal (procedure and data complete), not about QB2 hardware; moving to Phase 6 stays the decision of the lead and the owner.

What changed against `w2`:

| `w2` result | `w3` | Why |
| --- | --- | --- |
| R1, R4 FAIL: YOLOX 3 of 3 `bad_result` | PASS: 3 ok runs, 80 of 80 outputs each, no timeout, no gap above 120 ms | the one-time server pause is taken before the node runs by a warm-up burst of 64 sample requests after every start (`warm_requests = 64`, `yolox-stall.md`) |
| R10 FAIL: `down --include-foreign` never ran | PASS: it ran twice against the real running planner server; the first one (healthy: `/health` ok, a request 0 s before) stopped it in 3 s, the second one (state ready) in 3.2 s | the standard RViz session was brought up before the session |
| R11 FAIL: restore `not_run` | PASS: the restore ran twice for real and was verified each time (planner `/health` ok, viz container Up with `rviz2`, the planner node, `snap_initialpose.py`, `rviz_assist.py`); the planner booted in 12.7 s the first time and 11.0 s the second, the restore calls took 64 s and 57 s | same |

## How the session went (deviations)

- Begun 2026-11-25 00:23 KST (15:23:10Z) with the plan's load wait: the next swap starts only when the 1-minute load is below 3.0, waiting up to 300 s per step, then going on flagged. The load stayed above that: readings during the session 5.4 to 13.4 on a 32-thread host (the first reading, 2.86, passed). Three of the five waits in cycle 1 used the whole 300 s (CenterPoint, YOLOX, BEVDet); the first waited 121 s.
- The cause of that load is not in the logs. CPU pressure was low (PSI 0 to 2 % in every node step), so this was not saturation. At about 00:41 KST a `ps` snapshot of the lead showed another user job (a Python pipeline) and a browser using CPU; that is an observation, not a logged attribution.
- Later the owner said the load did not matter and not to flag it (chat, not logged). The running process cannot change its threshold, so the lead interrupted it with SIGTERM at 15:46:39Z (23.5 minutes in, 4 of 16 swaps done), during the load wait of `c1.bevformer.swap` with nothing in flight: the harness recorded that step as interrupted and 24 steps as `not_run`, stopped the last server (`down bevdet`), restored the standard session (verified) and exited with 143 (shown by `status` right after). The lead then ran `takedown` (16:33:06Z) and `drive --resume --load-max 16` on the same session; the completed steps were kept.
- Recorded deviation lines, in order: (1) the host stack is not the validated one (kernel module 2.12.0 loaded, SFPI 7.96.0, the ttserve pin 2.12.0; the owner decided on 2026-11-24 to run on it) (numeric); (2) `load_max = 16.0 differs from the plan (3.0)`. The interruption is not a deviation line: it is the interrupted step, the 24 `not_run` steps and the discarded attempts in the step records.
- **R6 understates the load.** The flag lists 7 cells, all in cycle 1, because the threshold was raised to 16 for the rest. The recorded 1-minute load at the start of the swap cells was 2.86 (first cell), then 5.4 to 12.8; the side swap started at 6.42; node steps reach 13.4.
- **The differences against `w2` are confounded.** Between `w2` and `w3`: the loaded kernel module changed from 2.11.0 to 2.12.0 (`w2` ran 2.11.0 loaded, `w3` 2.12.0), the logger `ttaw_chipwatch.py` (reads of the chip's telemetry every 30 s, not proven harmless) ran during all of `w3`, and the host load differed. Example: the CenterPoint `processing_time` median is 103.9 ms (98.3 to 118.9) against 73.7 ms in `w2`, and its server total median rose from 63.7 to 90.5 ms, so the rise is on the server side too. What caused it was not separated. The two sessions are not compared as measurements of the same thing.
- Exclusive chip use: 23.5 minutes before the interruption plus 18.2 minutes after it, 41.7 minutes in all (orchestrator log). The computed report (`w3-report.md`, R13) says only 18.2 because the second take-down restarts its clock.

## Swap times (stepwise: down, up --no-request, up; N per cell as printed)

| incoming module | chip_release_s | start_to_health_s | first_request_s | swap_total_s | node_ready_s | swap_to_node_ready_s |
| --- | --- | --- | --- | --- | --- | --- |
| planner | 2.5 / 2.8 / 3.2 (N=2) | 11.5 / 11.5 / 14.5 (N=3) | 0.5 / 0.5 / 0.6 (N=3) | 17.0 / 19.1 / 21.1 (N=2) | 26.3 / 27.1 / 36.0 (N=3) | 44.1 / 50.6 / 57.2 (N=2) |
| centerpoint | 2.1 / 2.1 / 2.5 (N=3) | 13.3 / 13.8 / 19.5 (N=3) | 0.7 / 0.7 / 0.8 (N=3) | 19.8 / 20.0 / 24.1 (N=3) | 33.4 / 35.5 / 37.5 (N=3) | 53.5 / 55.4 / 61.7 (N=3) |
| yolox | 2.5 / 2.6 / 2.7 (N=3) | 12.5 / 12.5 / 13.0 (N=3) | 2.9 / 3.0 / 3.1 (N=3) | 19.5 / 19.9 / 20.1 (N=3) | 12.8 / 12.8 / 13.2 (N=3) | 32.4 / 32.8 / 33.4 (N=3) |
| bevdet | 2.3 / 2.5 / 2.9 (N=3) | 15.0 / 16.0 / 22.1 (N=3) | 1.6 / 1.6 / 1.7 (N=3) | 21.0 / 24.4 / 28.1 (N=3) | 46.7 / 48.0 / 48.5 (N=3) | 67.9 / 72.6 / 76.8 (N=3) |
| bevformer | 2.7 / 2.8 / 2.8 (N=2) | 13.5 / 15.0 / 17.1 (N=3) | 2.2 / 2.3 / 2.9 (N=3) | 22.4 / 22.8 / 23.1 (N=2) | 53.7 / 53.9 / 54.1 (N=3) | 76.5 / 77.0 / 77.5 (N=2) |

Values are min / median / max in seconds. N is 2 for the stop and total columns of the planner and BEVFormer because their cycle-1 cell is an entry cell without an incumbent server to stop (the planner is the first module of the cycle; the BEVFormer cycle-1 swap ran after the interruption, the restore and a new take-down). Side swap BEVFormer `accurate` to `fast` (via `switch`, N=1): chip release 2.6, start to health 12.3, swap total 21.5, swap to node ready 74.8. The ttserve state file agrees with the harness clock in 16 of 16 cells (within 0.61 s).

**Boot times.** `start_to_health_s` max/min is 1.04 to 1.47 per module; cycle 1 was the slowest boot for three modules (CenterPoint 19.5 s against 13.3 and 13.8, BEVDet 22.1 against 15.0 and 16.0, BEVFormer 17.1 against 13.5 and 15.0), which was not the case in `w2`.

**Against `w2`** (medians of the server part, stop excluded: stop, boot and first request were 12.7 s YOLOX, 13.0 planner, 15.7 CenterPoint, 16.4 BEVDet, 15.2 BEVFormer there; `swap_total_s` here is 19.9, 19.1, 20.0, 24.4, 22.8): every module is 4 to 8 s longer, `start_to_health_s` is longer in every module (planner 9.5 to 11.5 s, CenterPoint 10.7 to 13.8, YOLOX 9.5 to 12.5, BEVDet 11.5 to 16.0, BEVFormer 9.4 to 15.0) and `chip_release_s` went from about 1.6 to about 2.6 s. Only YOLOX's `first_request_s` is explained by a change of procedure: 2.9 to 3.1 s here against 0.6 s there, because the second `up` call now sends the 64-request warm-up burst (about 2 s). The rest is confounded as described above. These numbers are a Machine 1 baseline with one server and nothing else running on the chip; they are not the QB2 scene time (replace one chip while three keep running).

## Per-module latency (ok runs; min / median / max over N=3 runs)

| module (mode) | request deadline | numbers |
| --- | --- | --- |
| Diffusion Planner (integrated) | 80 ms | `/planning/trajectory` period p50 100.0 / 100.1 / 100.1 ms, p99 107.0 / 107.1 / 114.4, max 112.0 / 114.1 / 117.9, 10.00 Hz in all three, gaps above 110 ms 1 / 1 / 14; node `inference_time` median 45.0 / 45.0 / 49.1 ms; time to first motion 2.5 s |
| CenterPoint `base` (integrated) | 150 ms | node `processing_time` median 98.3 / 103.9 / 118.9 ms (max 118.1 / 135.8 / 154.1), round trip median 93.9 / 99.3 / 113.9, server total median 85.3 / 90.5 / 102.5; wall period max 130.2 / 142.7 / 547.8 ms (one run had a 548 ms gap) |
| YOLOX (replay) | 100 ms | 80 of 80 outputs in each run, output period p50 98.4 / 99.1 / 99.5 ms, max 109.2 / 110.1 / 111.5, no gap above 120 ms; node round trip median 34.3 / 34.6 / 35.7, server total median 30.4 / 30.8 / 31.5; node ready 12.8 / 12.8 / 13.2 s |
| BEVDet (replay) | 300 ms (**unmeasured draft**) | output period p50 492.8 / 497.3 / 498.1 ms, max 528.9 / 542.1 / 723.7 (14 gaps per run: the max is the p99, not reliable); 15 outputs per run |
| BEVFormer `accurate` (replay) | 450 ms | output period p50 498.0 / 498.1 / 499.3 ms, max 508.9 / 510.4 / 524.8; round trip median 213.0 / 215.8 / 229.4, server total median 203.1 / 205.5 / 218.2 |

All 16 node runs have GPU-hidden evidence PASS. A p99 over three runs is never computed.

## What was not verified

- The restore of the owner's objects: RViz objects placed by hand (buses, pedestrians, a parked car) and the 2D Pose Estimate, goal and AUTO are lost at every restore; the harness prints `OWNER ACTION NEEDED` for them. The restored session comes back with the 10 roaming cars only.
- A server that restarts under a running node: by the once-per-process finding the pause should come again about 40 requests after that restart (one lost output, once per restart; an inference, not measured, see `yolox-stall.md`).
- Cold boots, other chips, concurrent servers, QB2, accuracy, the first output of the integrated modules, host CPU headroom.
- The cause of the chip hangs (D7); the logger `ttaw_chipwatch.py` has run since 2026-11-24 23:26 KST and recorded the fourth one (`results.md` section 9): a PCIe link loss with no precursor.

## Decisions and open items (who decides)

| Id | Item | Decider |
| --- | --- | --- |
| D1 | `ttserve.sh` pre-flight refuses a second `tt-model-*` container (blocks four servers on four chips) | owner approves unfreezing; lead implements in Phase 6 |
| D2, D3, D6 | Chip above 0 never booted; ethernet dispatch on QB2; QB2 layout and numbering | owner (QB2 access), lead |
| D4 | Host CPU headroom and concurrent-versus-solo latency | lead measures in Phase 6; owner sets the margin |
| D5 | Chip lock identity (`TTAW_CHIP_LOCK` is not the file gr00t, pi05, rldx-1 lock) | owner said on 2026-11-24 that those models are not part of the current work; nothing changed; the lock names of chips above 0 stay unverified |
| D7 | The chip hung four times in about two days (`results.md` sections 8 and 9: about 01:24 and 15:31 on 11-23, one between 11:03 and 15:19 on 11-24, and one at 02:18 on 11-25, after `w3`): `/health` was dead in the two of 11-23 and stayed ok in the 11-24 one until a request came; every one after the first needed a host reboot. **The fourth is the first with a telemetry timeline: healthy samples up to 02:18:12, the device gone from the PCIe bus at 02:18:42, no precursor (temperature 57 C, power 47 W, heartbeat rising): a PCIe link loss, not a thermal or firmware stall; cause not established** (the same host also lost its NIC's link three times; BIOS 0225 of 2024-07-15; the p150a runs Gen5 x8). A QB2 exhibition of 9 hours a day needs a watchdog on the bus state (it sees the loss within 30 s without a request) and a recovery path | lead (watchdog, Phase 8); owner (BIOS update, slot speed Gen4, QB2 recovery path), who accepts the residual risk |
| D8 | BEVFormer profile, BEVDet 300 ms deadline, YOLOX 100 or 150 ms (the stopgap keeps 100 ms), exhibition with or without GPU, udev 0666 | owner |
| host stack | keep `tenstorrent-dkms` 2.12.0 and `sfpi` 7.96.0 with the pin in `env.local.sh`, or restore 2.11.0 and 7.71.0 (needs sudo) | owner (he kept it on 2026-11-24) |

## State left behind

The harness restored the standard session at 2026-11-25 01:52 KST (verified). The planner server (TT backend) and `ttaw-aw-viz` with RViz on `DISPLAY=:1` are up; the owner asked to keep RViz on (chat). `HOLD_HEAVY` is removed and no other tt-model container runs; `ttaw_chipwatch.py` runs.
