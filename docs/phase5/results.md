# Phase 5 results: Machine 1 cycling rehearsal, session w2 (2026-11-24)

> **Superseded by `results-w3.md` (session `w3`, 2026-11-25, READY WITH FLAGS).** This page is the write-up of the first session `w2` (NOT READY) and its same-day addendum; it is kept as the record.

Written by the lead from the computed files of session `w2` (`$TTAW_HOME/logs/p5_w2/`: `results.json`, `readiness.json`, `summary.md`; the report is copied to `docs/phase5/w2-report.md` and the generated page to `docs/phase5/dashboard-w2.html`). Every number below is copied from those files; none was typed from memory. The pre-registered readiness checklist (`docs/phase5/README.md` section 7, fingerprint `1b6523c876619625`, tag `p5-plan`) was not changed after the session began.

## Verdict (computed, not typed)

**NOT READY.** Failed items: R1, R4, R10, R11. Flags raised: R1b, R6.

Scope sentence printed with the verdict: Machine 1, one p150a (chip 0), N=3 cycles, one session, single or few runs; nothing about QB2 hardware, concurrency, accuracy or any Phase 3 criterion. `READY` would have been a statement about the rehearsal, not about QB2 hardware; this verdict is not READY, and moving to Phase 6 stays the decision of the lead and the owner.

| Item | Status | Why |
| --- | --- | --- |
| R1 Node runs with the GPU hidden, >= 3 ok per module | FAIL | YOLOX has 0 ok runs of 3. All three were `bad_result` (below). Planner, CenterPoint, BEVDet and BEVFormer have 3 ok runs each |
| R4 Per-module latency in >= 3 ok runs | FAIL | the same YOLOX runs; the other four modules have all named fields in 3 of 3 runs |
| R10 The Phase 4 verbs ran for real | FAIL | `down --include-foreign` never ran: the owner's planner server was not running (the host had been rebooted). `warm`, `up` (both forms), `down`, `switch`, `launch planning` and `launch logging` ran for real, rc 0 |
| R11 Standard session restored | FAIL | the restore did not run (`not_run`): nothing of the owner's was up at the start (the host reboot at 07:56 KST had already closed RViz and the planner server), so the harness had nothing to restore. **The restore code path was therefore never exercised on real hardware.** The standard RViz TT session was brought up by hand afterwards (section 7) |
| R1b FLAG | raised | the three YOLOX `bad_result` runs are listed with their numbers; no retry was made (design rule) |
| R6 FLAG | raised | 2 of 16 node cells started with a 1-minute load >= 3.0: `c2.centerpoint.node`, `c3.bevformer.node` |
| R2, R3, R5, R5b, R7, R9, R12, R13, R14 | PASS | GPU hidden evidence for 16 of 16 node runs; swap times with N; every one of 16 stops verified clean, no mesh reset; boot times reproducible (max/min <= 1.14); side swap complete; dashboard verified; record integrity; scope statements |
| R8 INFO, D1 to D8 DECISION | open | section 6 |

## 1. What was run

- Session `w2`, `bin/ttaw-rehearsal --session w2 run --cycles 3`, git head `10adb86` (clean tree), 01:35:10 to 02:01:38 UTC. **Exclusive chip use: 26.5 minutes.** 1-minute host load at the first start: 0.47.
- Order planner, CenterPoint `base`, YOLOX, BEVDet, BEVFormer `accurate`, three cycles, then one side swap BEVFormer `accurate` to `fast` (N=1): 15 swaps and 15 node runs plus the side swap and its node run (16 node runs in all). The cycle-1 planner cell is an entry from an empty chip (no stop).
- Planner and CenterPoint were integrated launches (`launch planning`, `launch logging`, TT backend, GPU hidden). YOLOX, BEVDet and BEVFormer were bag replays with the TT node in a container without the GPU, **not** integrated launches.
- Every swap was measured as three separately timed calls (`down`, `up --no-request`, `up` = smoke request) on the harness clock, cross-checked against ttserve's own state file: 16 of 16 cells within 4 s (0.04 to 0.42 s).

**Host stack was not the validated one (deviation, tagged `[numeric]` in the record).** After the 07:56 host reboot the desktop updater (09:14 to 09:16 KST) upgraded `tenstorrent-dkms` 2.11.0 to 2.12.0 and `sfpi` 7.71.0 to 7.96.0. The loaded kernel module is still 2.11.0; the one on disk is 2.12.0, and the `ttserve.sh` pre-flight compares the one on disk, so the first attempt (session `w1`) was refused before anything started. The owner decided not to downgrade (2026-11-24). The pin in force for this machine is `TTSERVE_EXPECT_KMD=2.12.0` in the untracked `$TTAW_HOME/env.local.sh`; the project ini still says 2.11.0. Firmware stayed 19.15.0.0. Boot times, JIT cache behaviour and kernel results of this session carry that caveat when compared with the Phase 2 and Phase 3 numbers. The JIT cache was already populated (all 21 server containers of the session (5 warm boots, 15 swap starts, 1 side swap) logged a 100 % JIT cache hit), so no recompilation happened.

## 2. Swap times (the headline of PLAN.md Phase 5, second box)

Definitions are in `docs/phase5/w2-report.md` (section "Definitions of the swap segments"). `swap_to_node_ready_s` = server stop + server start + first request + operator gap + node start up to the node's ready marker. Values are min / median / max over N cells; the raw lists are in `results.json`. Machine 1, one session, **not statistics**.

| incoming module | N | chip release | server start to /health ok | first request (smoke) | server swap total | node ready | **server + node restart** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| planner | 3 (2 for stop and totals) | 1.9 s | 9.0 / 9.5 / 9.5 s | 0.5 s | 12.9 / 13.0 / 13.0 s | 24.0 / 24.1 / 26.2 s | 37.0 / 37.1 / 37.1 s |
| CenterPoint `base` | 3 | 1.4 / 1.6 / 4.1 s | 10.2 / 10.7 / 11.6 s | 0.6 s | 15.5 / 15.7 / 18.2 s | 30.0 / 30.3 / 31.4 s | 45.6 / 46.1 / 49.6 s |
| YOLOX | 3 | 1.5 / 1.6 / 1.7 s | 9.0 / 9.5 / 10.0 s | 0.6 s | 12.6 / 12.7 / 12.9 s | 11.1 / 11.3 / 11.9 s | 24.0 / 24.1 / 24.6 s |
| BEVDet | 3 | 1.5 / 1.6 / 1.7 s | 11.5 s | 1.3 s | 16.4 / 16.4 / 16.6 s | 45.0 / 45.3 / 45.6 s | 61.7 / 61.8 / 62.2 s |
| BEVFormer `accurate` | 3 | 1.6 / 1.8 / 2.1 s | 9.3 / 9.4 / 9.8 s | 2.8 / 2.8 / 3.3 s | 15.0 / 15.2 / 16.2 s | 51.3 / 51.3 / 51.9 s | 66.4 / 67.3 / 67.7 s |
| side swap `accurate` to `fast` (via `switch`) | 1 | 1.5 s | 9.2 s | n/a (inside `switch`) | 16.9 s | 52.0 s | 69.1 s |

What the table says (and what it does not):

- **The server part of a swap is 12.6 to 16.4 s for every module** (chip release about 1.5 s, boot to /health about 9 to 11.5 s, first request under 1 s except BEVFormer 2.8 to 3.3 s). The PLAN.md assumption "design the swap scene on warm 9 to 13 s" is **confirmed for the boot itself** (9.0 to 11.5 s medians) and slightly exceeded by the whole server swap (12.6 to 16.4 s). Boot times were reproducible across cycles (max/min 1.00 to 1.14; cycle 1 was not slower, because the caches were warm). First measured warm boots of YOLOX, BEVDet and BEVFormer: 9.0 to 11.5 s (this answers the open question of PLAN.md line 120).
- **The node restart, not the server, dominates the total** for the three replay modules: BEVDet 45 s and BEVFormer 51 s of node start up to the ready marker, against 12.6 to 16.4 s for the server. The replay marker is "the node process is up and waits for camera_info and TF" (plan `ready_marker`); what takes those 45 to 51 s (container start, node initialisation) was not broken down, and an integrated deployment may differ. The planner (24 s) and CenterPoint (30 s) are the integrated stack start (the three AD-API services up, **not** a first output).
- **First output after a restart is not measured** for the integrated modules. For BEVDet and BEVFormer the first output came 0.61 and 0.71 s after the first image at the recorder, giving a swap-to-first-output estimate of 62.3 and 67.1 to 68.4 s; the bag lead-in (13 and 16 s) is printed apart and is not part of it, and node-internal warm-up that overlaps the lead-in is not included, so these may under-count.
- The "first request" column is the package's own smoke input (`smoke -n 1`), so a one-off cost for the node's real input shape is not in it (see the YOLOX finding, section 4).
- The side swap booted `fast` on the JIT cache shared with `accurate` (the `fast` profile was never warmed separately: event `cache_not_warm`). N=1.
- This is a Machine 1 baseline: a swap stops the only server and nothing else runs. It is **not** the QB2 scene time ("replace one chip, three keep running"); that scene was never run.

## 3. Per-module latency (ok runs, min / median / max over N=3 runs)

Each run replays one input (about 35 s drive or one bag) once, so these are single runs, not a distribution. A p99 over three runs is never computed. These numbers are not accuracy results and are never compared across modules.

| module (mode) | request deadline | numbers |
| --- | --- | --- |
| Diffusion Planner (integrated) | 80 ms | `/planning/trajectory` period p50 100.0 ms, p95 101.1 / 101.6 / 102.3, p99 102.3 / 104.3 / 105.0, max 106.1 / 106.5 / 106.8, 10.00 Hz, 0 gaps above 110 ms in all three; the node's `inference_time` median 39.8 / 40.1 / 40.4 ms; time to first motion 2.5 / 2.6 / 2.6 s |
| CenterPoint `base` (integrated) | 150 ms | node `processing_time` median 73.2 / 73.7 / 76.3 ms (p95 78.6 / 78.8 / 83.0, max 85.6 / 87.5 / 88.9), round trip median 69.2 / 69.8 / 72.4 ms, server total median 62.9 / 63.7 / 66.2 ms, wall period p50 98.8 / 99.4 / 99.5 ms, 100 % non-empty object lists. A p99 is not available (the monitor records none) |
| BEVDet (replay) | 300 ms (**unmeasured draft**) | output period p50 498.2 / 499.7 / 501.3 ms, max 507.6 / 509.1 / 510.6 ms (14 gaps per run: p99 is the maximum, not reliable below 100); delay after the last image of a set 524.2 / 527.3 / 528.6 ms (includes the hold-back of about one period); 206 objects per frame; per-request latency is not recorded by the script |
| BEVFormer `accurate` (replay) | 450 ms | output period p50 497.2 / 498.3 / 499.5 ms, max 504.4 / 504.6 / 514.1 ms; round trip median 189.8 / 191.3 / 191.4 ms, server total median 183.2 / 184.1 / 185.1 ms, encode 6.5 / 7.3 / 7.5 ms, request 3.52 MB |
| YOLOX (replay) | 100 ms | **no ok run** (section 4). Kept from the three `bad_result` runs: output period p50 99.7 / 99.8 / 99.9 ms, round trip median 28.2 / 28.5 / 29.5 ms, server total median 25.8 / 25.9 / 26.8 ms |

All 16 node runs have GPU-hidden evidence PASS (script provenance, `docker inspect` of the live node container, no node process among the `nvidia-smi` compute apps), and every server start shows only `/dev/tenstorrent/0` and no device requests.

## 4. Finding: YOLOX loses about 0.4 s of detections once per run, deterministically

All three YOLOX replays (cycles 1, 2, 3) ended `bad_result` by the replay script's own verdict, and they look the same: one `detection failed: timeout: no reply within 100 ms` line in the node log, 76 of 80 expected outputs, exactly one output gap of 497.5 / 499.6 / 500.0 ms (the rest of the gaps stay at about 100 ms, p99 102.4 to 103.6 ms), and the client state machine going back up afterwards.

What the server log of the first run shows (`$TTAW_HOME/logs/p5_w2/serve/tt-model-yolox-p150-clip6.1795484443.972847455/container.log`): 26 requests were answered on one connection (source port 41304), then no `/predict` for 0.5 s, then the requests continue on a **new connection** (source port 41318). The two warm-up requests before the node started took 34.3 and 29.6 ms, the steady request round trip is about 28 ms, so this is not a slow inference.

**Cause (updated on 2026-11-24 evening, details in `yolox-stall.md`).** The first guess written here (a stale keep-alive connection, a client problem) was wrong. A stand-alone client reproduces it on every fresh boot of the server: one thread of the YOLOX **server** burns CPU for about 150 ms, once per server start, after about 40 real requests; the model, the chip, the network and the node are not involved. The most likely reading is Python's first full garbage collection in the server process; that is not proven. Patch `0003` was not changed. A warm-up burst of 64 sample requests after every start (`warm_requests = 64` in `config/autoware_tt.ini`, sent by `autoware-tt up` and `switch`) takes the pause before the node runs. Measured in two parts: after `ttserve.sh smoke -n 64` a stand-alone 130-request stream is clean (max 35.6 ms); with the node replay and 80 warm-up requests of the replay script's own, 3 of 3 runs on fresh servers gave 80 of 80 outputs with the 100 ms deadline, against 76 of 80 for the control with 2. The two parts together, `autoware-tt up` and then the node, are checked in the next session. The real fix (`gc.freeze()` in the server package) is the package owner's. **Consequence for the QB2 scene:** with the stopgap a viewer sees no gap after a YOLOX swap; a server restarted under a running node would still lose about 0.4 s once. Whether the integrated traffic-light pipeline is affected was not measured.

## 5. What was not verified

- **The restore path on real hardware** (`session-end`, `run_rviz_sim.sh` from the harness, R11): it never ran, because nothing of the owner's was up (section 1, R11). It was exercised only against stubs (the two Phase 5 suites, 712 and 588 checks, and the stub dry runs).
- **The take-down of a running planner server** (`down --include-foreign`, R10), and so the 2 minutes 46 seconds expected for a hung server: never exercised. The earlier hung state needed a host reboot.
- Cold boots, other chips, concurrent servers, QB2, accuracy, the first output of the integrated modules.

## 6. Decisions and open items (who decides)

| Id | Item | Decider |
| --- | --- | --- |
| new | Host stack policy: the desktop updater upgraded `tenstorrent-dkms` and `sfpi` after validation. Keep the machine-local pin `TTSERVE_EXPECT_KMD=2.12.0`, or restore 2.11.0 and 7.71.0 (needs sudo) and `apt-mark hold` them. A reboot will load 2.12.0 | owner |
| new | YOLOX once-per-run timeout (section 4): unfreeze `0003` to investigate? | owner |
| new | Close R10 and R11 with a second, short session (`--cycles 1 --side-swap no`) while the standard RViz session is up: it stops RViz and the healthy planner server (about 20 minutes) and then restores them for real | owner picks the time; the lead runs it |
| D1 | `ttserve.sh` pre-flight refuses a second `tt-model-*` container (blocks four servers on four chips) | owner approves unfreezing; lead implements in Phase 6 |
| D2, D3, D6 | Chip above 0 never booted; ethernet dispatch on QB2; QB2 layout and numbering | owner (QB2 access), lead |
| D4 | Host CPU headroom and concurrent-versus-solo latency | lead measures in Phase 6; owner sets the margin |
| D5 | Chip lock identity: `TTAW_CHIP_LOCK` is `experiments/gr00t.p150a.lock`, but gr00t, pi05 and rldx-1 lock `experiments/gr00t/.p150a.lock`, so the ttserve lock excludes none of them | owner picks the file |
| D7 | The planner server hung twice on 2026-11-23 (cause unknown; no hang in this session's 21 server boots) | lead investigates; owner accepts the residual risk |
| D8 | BEVFormer demo profile accurate or fast, BEVDet 300 ms deadline, YOLOX 100 or 150 ms, exhibition with or without GPU, warm-up request after every start, udev 0666. This session's data informs but does not decide them | owner |

## 7. State left behind

The harness left nothing running and nothing stopped (no `tt-model-*` container, `HOLD_HEAVY` removed). At 11:03 KST the standard session was brought up by hand with `scripts/autoware/run_rviz_sim.sh --backend tt --traffic 10 --ped-speed 1.2` (planner server on the TT backend READY in 18.8 s, stack ready after 29 s, RViz on `DISPLAY=:1`; checked afterwards: `rviz2`, `autoware_diffusion_planner_node`, `snap_initialpose.py`, `rviz_assist.py` and the Reset watcher are running, both containers Up); pose, goal, AUTO and the objects added in RViz were lost at the reboot and have to be set again.

## 8. Addendum 2026-11-24 afternoon: the chip hung again, YOLOX investigation started

Written after the owner's decisions of the same day: patch `0003` is **unfrozen** (to investigate the YOLOX finding of section 4), RViz is not in use for now, and the other models in the `gr00t` folder (gr00t, pi05, rldx-1) have nothing to do with the current work.

**What happened.** To start a YOLOX experiment the standard session was taken down by hand at 15:19 KST (`docker stop -t 30 ttaw-aw-viz`, then `bin/autoware-tt down diffusion-planner --include-foreign`, the same two calls the harness's take-down makes). Before that the first access to the chip since 11:03 was one read-only `tt-smi -s` at 15:19:01, and it failed: `Read 0xffffffff over PCIe ID 0: the board should be reset`. The planner server (up since 11:03, **0 `/predict` requests in its whole life**, `/health` still answering ok) then needed 145.0 s to stop: it did not leave on SIGTERM (its last log line is `Closing the model and the device`), tt-model killed it (exit 137) and its mesh reset did not complete ("Reboot the HOST before the next boot, retrying will wedge at device open", issue #107). After the stop `tt-smi -s` says `No such device`, sysfs shows the PCIe link of `0000:03:00.0` as unknown (`current_link_speed` Unknown, width 63), the kernel log has only `Failed to set initial power state: -5` lines at the moments of the `tt-smi` calls (15:19:01, 15:19:28). **The host needs a reboot before any further chip use**; nothing else was tried (no `tt-smi -r` by hand, no second boot).

**What is and is not known.**
- The chip was already unresponsive at my first access; nothing in the kernel log between 10:50 and 15:19 (no PCIe error lines); when it died is unknown, because a hung device keeps `/health` ok and nobody sent a request.
- It is the same signature as the hang of 2026-11-23 (last `/predict` 200 at 15:31 KST, then `/health` dead, `tt-smi` 0xffffffff, `lspci` rev ff, the stop took 151.8 s and killed the server, reboot at 07:56 on 11-24). Differences: that server had served requests for 23 hours, this one served none in 4 h 16 min. So the trigger is not load. Both servers were long-lived (hours); every server of session `w2` (21 boots, none up for more than a few minutes) was fine.
- No common trigger was found in the journal (`fwupd` refreshes ran at 15:18 on 11-23 and at 14:02 on 11-24, not at the hang times; no suspend, thermal or power lines; ASPM is off (`pcie_aspm=off`), runtime power management is forbidden). That is a lack of evidence, not an exclusion.
- **D7 consequence:** three hangs in about 38 hours on this host (about 01:24 and 15:31 on 11-23 per D7, and one between 11:03 and 15:19 on 11-24); the last two needed a host reboot (after the first one a stop and reset worked and session `p3d_w1` ran at 01:54). The two I can date were servers that had been up for hours. For the exhibition a server that is up for days needs a request-level watchdog (a `/health` that answers ok does not prove the device works); this is a Phase 8 item, not done here.
- **R10 (take-down of a running server):** this was the first time `down --include-foreign` ran against a real running planner server, but by hand and on a hung server, so it does not count for the harness's R10 (still FAIL) and it says nothing about stopping a healthy server.

**YOLOX (section 4), result of the investigation.** Server side, one thread, user-space CPU, about 150 to 250 ms, once per server start after about 40 real requests (39, 39, 39, 42, 42 in five fresh boots; 6000 requests later nothing again); it depends on work done, not on time (`yolox-stall.md` has the table of runs). A one-second request deadline in the node replay showed it too: round trip 174 ms with server total 26.6 ms (the pause fell before the handler). Patch `0003` is unchanged. Stopgap measured on the real node: fresh server, default 2 warm-up requests: 76 of 80 outputs and a 496 ms gap; 80 warm-up requests: 3 of 3 runs 80 of 80, longest output period 104 to 109 ms. The stopgap is `warm_requests = 64` per model (see section 6); the node runs above used the replay script's own `--warmup 80`, and the `up` burst itself was measured with the stand-alone probe (`smoke -n 64`, then 130 requests, max 35.6 ms).

**More evidence collected the same evening (read-only, nothing touched; why the chip dies is still unknown).**
- The kernel log of the previous boot (11-20 to 11-24) has no PCIe error, link-down or thermal line for `0000:03:00.0` before the first `Failed to set initial power state: -5` (01:19 on 11-24, the first `tt-smi` after the 15:31 hang). That is weak evidence of absence: the firmware keeps PCIe error handling (`_OSC: not requesting OS control`), so AER lines may never reach the OS log.
- The same host loses another PCIe device: the Intel NIC `igc 0000:0b:00.0` (behind the chipset, a different branch from the chip's root port `00:01.3`) logged `PCIe link lost, device now detached` once in each of the last three boots (11-03 12:21, 11-15 15:59, 11-24 06:02). None of them lines up with a chip hang, so this shows that PCIe links on this board drop now and then, nothing more. BIOS is 0225 of 2024-07-15 (ASUS ProArt X870E-CREATOR WIFI); `pcie_aspm=off`, runtime power management of the chip forbidden.
- The two hangs of 11-23 had `/health` dead and one thread at 100 % CPU (D7 text); today's server answered `/health` ok until it was stopped, so the chip can die without the process noticing.
- The kernel driver exposes the chip's own telemetry in sysfs without opening the device (`/sys/class/tenstorrent/tenstorrent!0/`: `tt_heartbeat`, `tt_therm_trip_count`, `tt_aiclk`, `tt_arcclk`, and `hwmon4` with temperature and power). Nobody logged it, so for none of the three hangs do we know whether the firmware stopped (heartbeat), the chip overheated (thermal trip) or the link dropped. Both dated hangs happened on kmd 2.11.0, so the 2.12.0 package on disk is not involved.
- Done after the reboot: `scripts/tt/ttaw_chipwatch.py` (commit `c9ed641`, page `chipwatch.md`) logs those sysfs values and the PCIe link every 30 s (not 10 s: the telemetry reads are not free for the card) to `$TTAW_HOME/logs/chipwatch/`; started at 23:26 KST on 11-24, it must be restarted after every host reboot. Written and reviewed in separate passes (two review rounds).


| Id | Update |
| --- | --- |
| new (YOLOX) | the owner unfroze patch `0003` on 2026-11-24; the cause is on the server side, so `0003` was NOT changed (it can be frozen again). Stopgap `warm_requests = 64` for YOLOX (see `yolox-stall.md`); the proper fix, `gc.collect(); gc.freeze()` at the end of the warm-up in the server package, is the package owner's and is verified with `scripts/tt/ttaw_streamprobe.py` (fresh boot, no warm-up, 130 requests at 10 Hz, none over 60 ms). For YOLOX the swap totals of the next session include about 2 s of warm-up burst and are not comparable with `w2`. To revert the stopgap follow the recipe in `config/autoware_tt.ini` and also change the "64" wording in `docs/phase4/README.md` item 6 and in this file |
| D5 | owner: the models of the `gr00t` folder are not part of the current work; no lock change made; the lock names of chips above 0 stay unverified (QB2) |
| D7 | third hang, see above; cause still unknown |

## 9. Addendum 2026-11-25: the fourth hang, the first with a telemetry timeline

`ttaw_chipwatch.py` (30 s samples) caught it. **The chip was healthy up to 02:18:12 KST and gone from the PCIe bus at 02:18:42** (two samples, 30 s apart); the logger wrote `chip_lost` with `last_alive_ts_utc` 17:18:12Z (the boot is the one of 11-24 07:56).

Last 14 alive samples (02:11:42 to 02:18:12): heartbeat rising by 300 per 30 s in every sample (no stall), thermal trip count 0, ASIC temperature 56.8 to 58.5 C, board power 46 to 49 W, core current 57 to 60 A, core voltage 0.817 V, AICLK 1350 MHz (the server was loaded and had its clock up), fan 3000 to 3116 rpm, link 32.0 GT/s x8, power state D0. First dead sample: vendor id `0xffff`, link `Unknown`, every telemetry file unreadable.

What it says: not a thermal event, not a firmware heartbeat stall, nothing drifting before it; the device vanished from the bus within one 30 s interval. That is what a PCIe link loss looks like. The same host lost the Intel NIC `igc 0000:0b:00.0` the same way once per boot in the last three boots (section 8), and the BIOS is 0225 of 2024-07-15. No kernel log line for the chip at that time (the platform keeps PCIe error handling; see section 8). **No cause is established**; a platform problem (BIOS, slot signal integrity at Gen5, power) is the leading suspect, not proven.

The server only noticed later: the first request after the loss (the planner node of a video take at about 02:34) made one server worker thread spin at 100 % CPU (about 2 minutes of CPU time by 02:36), `/health` stopped answering (the spinning thread holds the interpreter), and the node logged `Inference failed: tt: backoff: down (last error timeout: health probe ...)`. So the "server hang" of 11-23 is probably the same chain: the chip died silently, the next request made the server hang. A watchdog on the bus state (vendor id and link, readable without the device) sees it within 30 s and does not need a request.

It was not the video take: the chip had been gone for 15 minutes when it started (the take ended `SETUP_FAILED`, autonomous mode not available, which is the planner not answering). Nothing this session touched the chip between the end of `w3` (01:52) and 02:18 except the idle server and the logger's sysfs reads (hundreds of them in the 2.5 hours before without a problem). The host must be rebooted again; nothing was tried.
