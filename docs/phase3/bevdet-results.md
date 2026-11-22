# Phase 3c results: BEVDet on Tenstorrent versus TensorRT, measurement session `p3c_w1`

Written 2026-11-22 on Machine 1 (RTX 5090 + one shared p150a) from the raw artifacts of the measurement session `p3c_w1` (the period of exclusive use of the chip: 2026-11-22 08:10:46Z to 08:24:02Z, which is 17:10:46 to 17:24:02 KST). BEVDet (`autoware_tensorrt_bevdet`, six cameras) is the **extra** camera 3D pair of Phase 3: BEVFormer remains the main camera 3D module (owner decision of 2026-11-22, recorded in the list of decisions of `PLAN.md` Phase 3). The pass criteria are ours (the PLAN has no numeric target for Phase 3). They were pre-registered and frozen before any TT BEVDet output existed: `docs/phase3/bevdet-criteria.md` (criteria), `scripts/autoware/phase3c_report.py` (the report tool that holds them), `docs/phase3/bevdet-backend.md` (backend, pre-registration section), `bevdet-design.md`, `bevdet-reference.md`, `bevdet-baseline.md`, `bevdet-bag.md`, `bevdet-fp16-note.md`. The post-hoc revision of criterion a1 (owner's option (c), 2026-11-22, after the result was known) is recorded in `docs/phase3/bevdet-criteria-revision.md` and summarised in section 1.

**This page is a results record. It changes no pre-registered criterion, no threshold and no pre-registered verdict (which is FAIL).** Section 1 records the owner's decision of 2026-11-22 to revise criterion a1 afterwards (option (c)), made after the result was known; the revised verdict (PASS) is stated beside the pre-registered one and never replaces it. Where the page reads a number differently from the report, it says so (section 5.3).

Notation. `S` = `$TTAW_HOME/logs/phase3c/p3c_w1` (`/home/deepgadget/ttaw-phase0/logs/phase3c/p3c_w1`, outside git); file names without a path are relative to `S`. Every number comes from `S/report.json` or `S/report.md` unless a line names another file.

- **TT** = the node with `backend: tt` (six cameras, GPU hidden) calling the real server `tt-model-bevdet-p150-default` on the p150a. **B32** = the stock prebuilt node with the **fp32** TensorRT engine on the RTX 5090, node score threshold 0.1, run r1: the comparison baseline of every pass criterion. **B16** = the same node with the shipped fp16 engine (reported only: that engine is defective, section 3.6). **Reference** = the package's fp32 CPU implementation of the same network. **bf16 proxy** = a whole-network bfloat16 CPU emulation of the reference, run before any TT output existed to fix the floors.
- **Lossless pass** = images sent as `.npy`, replay at 0.2x, deadline 3000 ms. **JPEG pass** = images sent as JPEG q95 (the deployment transport), replay at 1.0x (2 Hz), deadline 300 ms. The `_1` runs feed the numeric criteria, the `_2` runs are repeats.
- **Card rule** (the primary reading): same class, BEV centre distance <= 0.5 m, both lists at node threshold 0.1; recall = share of B32 boxes with score >= 0.2 that find a partner among the TT boxes, precision = share of TT boxes with score >= 0.2 that find a partner among the B32 boxes. Errors (score, centre, yaw, size) are p95 over matched pairs.
- **Frozen floor** = the agreement of the bf16 proxy with the same baseline on the same frames, measured before any TT output existed and written into the report tool. It is the proxy's agreement with the baseline, not the baseline's own noise floor, which is the 1.0000 agreement of the B32 repeats (3.5). **Threshold** = the floor moved by the margin 0.02 in the lenient direction (recall, precision, class agreement: floor minus 0.02; score error: floor plus 0.02) or the floor plus a fixed allowance (centre 0.05 m, yaw 2 deg, size 0.03). **Margin to the threshold** = how far the TT value is inside the threshold (positive = pass).
- Verification. The frozen report tool regenerates `report.md` and `report.json` from the session files byte for byte (section 6). An independent re-derivation from the raw files (own stdlib code, no repository code; scripts in `$TTAW_HOME/tmp/p3c/post/rederive/`, output of a re-run in `$TTAW_HOME/tmp/p3c/post/fixer/rederive_rerun/`) reproduces every box count of the TT lossless, TT JPEG and fp32 reference comparisons against B32 on both scenes exactly, and 57 of the 60 values that `run2.py` prints for them to four decimals (`out_run2.txt`); the other 3 are centre-error p95 values explained in section 5.3 (items 1 and 2). The statements on the late output (sections 1 and 5.1) were re-checked against the cited log files while writing this page (`$TTAW_HOME/tmp/p3c/post/writer/chk*.py`); one figure of an earlier analysis of this session (scratch scripts `periods.py`, `srvmatch.py`, `trig.py` in `$TTAW_HOME/tmp/p3c/post/`) was corrected (section 5.3, item 5).

## 1. Verdict

**Pre-registered exit condition: FAIL** (`report.md`, "Exit condition (pre-registered): FAIL"; `report.json` `exit_condition.verdict`).

**Under the post-hoc revision a1' (owner's option (c), decided 2026-11-22, after the result was known; see "Owner decision" below and `bevdet-criteria-revision.md`): PASS (all 39 criteria; post-hoc a1', within the pre-registered tolerance of the bf16 floor; what a PASS does not mean is in `bevdet-criteria.md` section 7: the JPEG q95 transport loses 8 to 17 percent of the boxes even in the reference, the floor is a loose bf16 proxy, and the margins are about the size of the numerics spread).** The pre-registered FAIL below stays as it is.

| | |
| --- | --- |
| Failed criterion (pre-registered rule) | **a1**, output period p99 of the JPEG pass, scene **p019** only |
| Limit | <= 600 ms for every JPEG run (1.2 x the 500.07 ms input period; with 14 periods per run the p99 is the maximum, so one period above 600 ms fails) |
| Values | `tt_jpeg_1` **661.967 ms** (61.967 ms over the limit); `tt_jpeg_2` 506.787 ms (passes) |
| Everything else | 38 of 39 criteria PASS (pre-registered rule). Scene p090 passes all 19 of its criteria. Scene p019 passes 18 of 19 (all but a1). The contract check of the real server passes (k: 58 checks, 0 FAIL, 0 WARN). |
| Accuracy criteria | c1 to c6, c9, c10 and j1 to j3 pass on both scenes. The margins to the thresholds of the recall and precision criteria (c1, c2, c9, j1, j2) are +0.027 to +0.082 (section 3.2). |

**What the FAIL says.** One output of 15 in one run came late. In `tt_jpeg_1` of scene p019 the fourth output (index 3, 238 boxes) was received 661.967 ms after the third and the next output 333.701 ms after it; 661.967 + 333.701 = 995.668 ms = two normal periods, so one output was late and the schedule was back on time with the next one. That is 1 late output in 60 JPEG requests (4 runs of 15). The other 54 JPEG periods of the four runs lie between 491.405 and 509.936 ms. The mean output rate passes (a4: 2.0015 and 2.0000 Hz on p019, 2.0025 and 2.0037 Hz on p090), no output is missing (a3: 0), there is no client failure or timeout (a2: 0), and the late output is bit-identical to the same frame on time in the repeat run (15 of 15 frames bit-equal, `compare/p019/guard_tt_jpeg_2__tt_jpeg_1.md`). The FAIL does not depend on the percentile rule: a linear-interpolation p99 of those 14 periods is 641.988 ms, still above 600 ms (re-derivation).

**What it does not say.** It is not a statement about accuracy, and one event cannot show or exclude a rate: if it happened once per 60 requests (the observed 1 in 60), about one run of 15 outputs in five would miss a1 (1 - (59/60)^15 = 0.22, arithmetic). The cause of the late output is **undetermined** (section 5.1): the logs exclude the replay's publishing of the input, the reply and publish stage, the first request, server errors, queueing and the 300 ms deadline, and show that about 157 ms went missing between the arrival of the next image set at the probe and the server's reply. They cannot say whether the time went into the node's image delivery and synchronizer, the node's JPEG encode, the request transfer, the server's decode or model call, or host scheduling. The same kind of event was seen in the YOLOX session (`docs/phase3/yolox-backend.md` section 12.7: two stalls of 140 to 214 ms outside the server in about 1,350 requests, none in a JPEG pass) and was not explained there either. The late output left about 47 ms of margin to the 300 ms deadline (252.7 ms from the next set's first image to the server's reply); a larger excursion would also be a timeout and a missing output.

**Nothing in the pre-registration, the frozen report tool or the session's report was changed after seeing the data.** (The post-hoc revision of a1 (owner's option (c)) is recorded in the next paragraph; it is computed outside the frozen tool and the report.) The criteria, thresholds, frozen floors and report logic are those pre-registered at commit `2a728cf` (tag `p3c-freeze`, annotated, commit time 2026-11-22 17:02:43 +09:00): CRIT block hash `8c170a94b1d7d8b1`, FROZEN LOGIC block `94875ea95dc06ca0`, runtime digest `24d6c240f461ef8b`, all unchanged (`report.md` line 4; `phase3c_report.py --crit-hash` re-run for this page: "unchanged"). `criteria_diff_vs_freeze_tag.txt` is empty and `git diff --stat p3c-freeze` over the files of `phase3c_report.py --print-files` is empty. The first completed attempt of each session run is the run (the 16 session-run records of the TT and CPU-reference runs are `ok`, attempt 1, no discarded attempt, `runs.jsonl`); the late output was not removed, re-run or reinterpreted. The 12 TensorRT baseline records are not session runs: they were adopted from earlier runs and are the accepted attempts of a guard that discards the stock node's empty starts (5 of 15 fp32 starts and 8 of 18 fp16 starts were discarded, `bevdet-baseline.md` 10.3 and 11.2; section 4, item 12). No deviation of the session is numeric (section 2.6), so the headline carries no "not under pre-registered conditions" tag.

**Owner decision (2026-11-22, after the result was known): option (c), a post-hoc revision of a1.** The question that stood here offered three options: (a) take the FAIL as the BEVDet result (BEVDet is the extra pair; BEVFormer stays the main camera 3D module); (b) repeat the JPEG pass of scene p019 in a new measurement session and report it beside this one (a repeat never replaces the first run), recording the per-request debug topics and a server-side request log so that a recurrence can be located (section 5.1, data that would settle it); (c) change a1 afterwards, as the owner did for the CenterPoint rate criteria (`docs/phase3/README.md` section 3.1), recorded as a post-hoc revision beside the original FAIL. The owner answered with the single letter "c" and gave no number. **The owner chose option (c) only; the factor 1.5 and the limit 750.105 ms were set by applying the CenterPoint rule and are not a number the owner stated or confirmed (the owner can change it).** The rule applied is the CenterPoint precedent: **a1' = output period p99 of every JPEG run <= 1.5 x the nominal input period = 1.5 x 500.07 = 750.105 ms**, the same limit in every cell. Nothing else changes: a2, a3, a4, b, c0 to c10, j1 to j3, d, e and k keep their pre-registered limits and their stored verdicts; a3 already passes with 0 missing outputs in every JPEG run, so no a3' is needed.

**Pre-registered: FAIL. Under the post-hoc revision a1' (owner's option (c)): PASS (all 39 criteria; same qualifier as above).** Both verdicts stand side by side and neither replaces the other. The original FAIL (p019 `tt_jpeg_1`, 661.967 ms against the limit 600 ms, margin -61.967 ms) and every original number on this page stay as they were, and the first run is not replaced. Under a1' the same 661.967 ms has a margin of +88.138 ms to the limit 750.105 ms, and the other three JPEG runs pass with margins of 240.169 to 243.358 ms; 38 of 39 criteria PASS under the pre-registered rule and 39 of 39 under a1' (`phase3c_posthoc_a1.py` on `report.json`, section 6; `report_posthoc.md` and `report_posthoc.json` next to `report.json`).

**This is a post-hoc decision.** The factor 1.5 is taken from the CenterPoint precedent, not fitted to the 661.967 ms value, but it was chosen after the data were seen, so the margin of the failing value to the new limit is not evidence of anything; the owner can change the factor. The revision does not explain the late output (cause undetermined, section 5.1), one event in 60 JPEG requests gives no rate, and option (b), a repeat measurement with the per-request debug topics, was not chosen and has not been run. `PLAN.md` lists the decision as made (post hoc). Details, caveats and the reproduction: `docs/phase3/bevdet-criteria-revision.md`.

The PLAN's own wording of the exit condition ("a TT-versus-TensorRT comparison table per module, each module GPU-free") is reported separately from the pre-registered verdict: table present (section 3) and GPU hidden in every TT run: yes (`report.json` `plan_wording`; it says nothing about accuracy).

## 2. What was measured

### 2.1 Session facts

| Item | Value | Source |
| --- | --- | --- |
| Session | `p3c_w1`; command `phase3c_matrix.sh --session p3c_w1 --stop-viz --stop-dp-server --restart-dp-server --load-wait 300 all`, started 2026-11-22 08:06:31Z | `commands.txt` |
| Pre-registration | commit `2a728cf0e960dd2699bc24fdc9e12e347a8f951c`, tag `p3c-freeze`, REVISION 3 of the criteria; 17 s older than the first preflight of this sequence (`p3c_pf1`, 08:03:00Z) and 8 min 57 s older than the start of the contract check (08:11:40Z) | `report.md` line 4, `criteria_commit.txt`, `git log`, `contract/check/contract.json` `t_utc` |
| Hashes | CRIT `8c170a94b1d7d8b1`, FROZEN LOGIC `94875ea95dc06ca0`, runtime digest `24d6c240f461ef8b`: all unchanged; 24 measurement-chain files of the frozen copy equal their pins; frozen copy of `scripts/autoware` tree sha256 `9719b3f4007402c2b0947cf3f096e60d8dd4ac14947ebf7a3771998189d7a65f` | `report.json` `hash_check`, `preflight.txt`, `orchestrator.log` |
| Scenes | PandaSet 019 and 090: 16 key frames at 2 Hz each, 1600 x 900 images; the node publishes 15 outputs per run (the 16th set never reaches the callback, in either backend) | `bevdet-bag.md`, `report.md` completeness table |
| Server | `tt-model/bevdet-p150:ab6668853281` (image id `sha256:f5b361b04045c13fe44ec7fde68a81ec79ea71b02f00ddff7143c08337504a40`), model package `changh95/bevdet-p150`, weights `AutowareFoundation/tensorrt_bevdet@391466349a1b39c93b9865364a8088110ca8d97b`, single p150a, ETH dispatch, 12 x 10 grid | `pins.txt`, `replay/p019__tt_jpeg_1/tt_info.json` |
| Node and baseline | Autoware image id `sha256:75e7721965fd8efb07bb70a98a4904436529f2447d11018d7cf884dbe342a9f3`; patch `0004` sha256 `7e5c966cf186a81818339f7997c31ea9aa3b8422502e8bf95cf4fe04d573c53b`; installed component library sha256 `d111adf95b50f86724d6a496b7922bfb8e4d2193d00e56c047920c6ff2c3cdf0`; ONNX sha256 `47f156cb63ca97fa1d47b5d46eba648d4bbe71c95a08af14d3d0fdf53d800d77`; engine md5 fp32 `2afe7c506a0c62ece29f4f8af8a5345c`, fp16 `fd6c2f5af7521169c077dac3b9542aa5`; TensorRT 10.8.0.43 | `pins.txt`, `replay/p019__tt_jpeg_1/provenance.txt` |
| Host | AMD Ryzen 9 7950X (32 logical CPUs), RTX 5090 not used by the TT runs | `manifest.json` (`cpu_model`), `server/ttserve_smoke.log` ("32 CPUs"), `replay/*/env_check.txt` |

### 2.2 What ran (28 run records, all `ok` on attempt 1, `runs.jsonl`)

| Group | Per scene | Total | What |
| --- | --- | --- | --- |
| TensorRT baselines | 6 | 12 | **Adopted from earlier runs, not repeated in this session** (hash-pinned in `pins.txt`; made on the RTX 5090 earlier on 2026-11-22, `bevdet-baseline.md` sections 10 and 11; logs in `$TTAW_HOME/logs/phase3c/trt_prep` and `trt_prep_b32`): B32 r1 (comparison baseline), B32 r2 to r4 (repeats), B16 and B16 r2 (reported only). |
| CPU references | 4 | 8 | `ref` and `ref_j95` (fp32 reference on lossless / JPEG q95 pixels), `bf16` and `bf16_j95` (the bf16 proxy, 8 threads): in the TT image, no device, 08:07:51Z to about 08:09:52Z (the next log entry). They check that the frozen floors reproduce (the report's drift check: reproduced for all three floors on both scenes). |
| TT runs | 4 | 8 | `tt_lossless_1`, `tt_lossless_2` (0.2x, deadline 3000 ms) and `tt_jpeg_1`, `tt_jpeg_2` (1.0x = 2 Hz, deadline 300 ms, q95), each a fresh node process against the one running server; node score threshold 0.1 in every pass (`params/lossless_3000.yaml`, `params/jpeg_300.yaml`). |

### 2.3 Contract check and deadline rule

The contract check is the first client of the fresh server (`bevdet_contract_check.sh --first --kind chip`, 08:11:40Z to 08:11:57Z): **58 checks, 0 FAIL, 0 WARN, server kind chip** (`contract/check/contract.txt`, `contract.json`). Its idle series (32 JPEG q95 requests over the bag frames, one connection) fixes the deadline:

| idle series, 32 JPEG q95 requests (ms) | p50 | p95 | p99 | max |
| --- | --- | --- | --- | --- |
| round trip (client) | 79.41 | 82.36 | 87.38 | 87.38 |
| server total | 73.22 | 76.16 | 81.01 | 81.01 |
| server JPEG decode | 52.09 | 54.48 | 59.28 | 59.28 |
| server model call | 19.72 | 20.76 | 23.92 | 23.92 |

Mean request body of the idle series: 3,214,779 bytes (`contract.json` `idle_roundtrip.request_bytes_mean`). The pre-registered rule keeps `tt.request_timeout_ms` at 300 when the idle round-trip p99 is <= 200 ms: **87.38 ms, so the JPEG pass runs at 300 ms** (`contract/deadline_decision.txt`: 300; `report.md` "Deadline rule"). The rule's loaded-host legs (loaded p99 <= 250 ms, loaded maximum < 300 ms) were not measured in this session (section 5.4).

### 2.4 Timeline, and what the session did to the owner's stacks (`orchestrator.log`, `owner_stopped.txt`, `server/boot.txt`)

| Time (UTC) | Event |
| --- | --- |
| 08:03:00 and 08:05:03 | Two preflight-only sessions: `p3c_pf1` stopped on `weights_cached` (section 4, item 6), `p3c_pf2` passed. |
| 08:06:31 | Session `p3c_w1` starts (frozen copy of the scripts, preflight: all PASS, one WARN: `ttaw-aw-viz` running). |
| 08:07:51 to 08:09:52 | 8 CPU reference runs. |
| 08:09:52 to 08:10:42 | Load check before the session opens: 1-minute load average 6.64 (limit 3.0), fell to 3.00 after 50 s. |
| 08:10:42 | RViz container `ttaw-aw-viz` stopped (`--stop-viz`). |
| 08:10:43 | Diffusion Planner server stopped (`--stop-dp-server`). |
| **08:10:46** | `ttserve.sh start bevdet` called: **the chip is in exclusive use from here**. |
| 08:11:38 | Server ready, 52.0 s after the start call (cold: JIT cache 0.0 B at the start, 584.1 MB at ready; the server's `boot_ms` 48,425 ms, of which warm-up 42,668 ms). |
| 08:11:40 to 08:11:57 | Contract check; 08:11:57 deadline rule; 08:11:58 package smoke test (PASS). |
| 08:11:59 to 08:23:55 | The 8 TT replays, in the order `p019` (lossless 1, lossless 2, JPEG 1, JPEG 2), then `p090` (same order). |
| **08:24:02** | `ttserve.sh stop bevdet` exits 0: **the chip is released after 13 min 16 s of exclusive use.** |
| 08:24:02 to 08:24:24 | Planner server restarted by the session (`--restart-dp-server`); `/health` ok at 08:24:24. It was down from 08:10:43: 13 min 41 s. |
| 08:24:24 to 08:25:38 | The comparisons (30 pairs per scene), the repeat identity checks, the report. |

The session stopped two things of the owner's and restarted one. The planner server was restarted by the session. The RViz container `ttaw-aw-viz` was **not** restarted by the session (`orchestrator.log`: "OWNER ACTION NEEDED"; `owner_stopped.txt` holds what it was running: `ros2 launch autoware_launch planning_simulator.launch.xml ... planning_setting:=diffusion_planner`, restart with `scripts/autoware/run_rviz_sim.sh --backend tt`). A read-only `docker inspect` taken after the session (2026-11-22 about 09:12Z) shows `ttaw-aw-viz` created at 08:25:50Z, 12 s after the session's last log line (08:25:38Z), running since, with 0 restarts; the planner server container started at 08:24:04Z, also with 0 restarts. The RViz container was therefore down from 08:10:42Z to 08:25:50Z (15 min 8 s). Who created it again is not recorded in the session files.

### 2.5 Deadlines and rates actually used

JPEG pass: deadline 300 ms, replay 1.0x (2 Hz); lossless pass: deadline 3000 ms, replay 0.2x; reference threads 8 (`settings.json`, `manifest.json`).

### 2.6 Deviations (every line of `deviations.txt`; none is numeric)

1. `--load-wait 300` instead of 180.
2. `--stop-viz` given: the owner's RViz stack was stopped at 08:10:42Z, before the chip was taken (08:10:46Z), and not restarted by the session.
3. `--stop-dp-server` given: the planner server was stopped at 08:10:43Z, before the chip was taken, and restarted by the session (`--restart-dp-server`) at 08:24:02Z to 08:24:24Z.
4. RViz container `ttaw-aw-viz` stopped at 2026-11-22T08:10:42Z on request.
5. Diffusion Planner server stopped at 2026-11-22T08:10:43Z on request.

None carries the prefix `[numeric]`. The report lists them in its "Unexplained" section as the pre-registration requires; they are explained here, not hidden.

## 3. Results

### 3.1 TT versus TensorRT (lossless pass against B32, card rule at 0.5 m)

| scene | pair | recall | precision | score err p95 | centre err p95 (m) | yaw err p95 (deg) | size err p95 (rel) | class agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p019 | TT lossless vs B32 | 0.9878 | 0.9884 | 0.00519 | 0.00495 | 2.13 | 0.00443 | 0.9997 |
| p019 | frozen floor L (bf16 proxy vs B32) | 0.9693 | 0.9697 | 0.00936 | 0.01010 | 5.22 | 0.00925 | 0.9992 |
| p019 | fp32 reference vs B32 (instrument) | 0.9987 | 0.9974 | 0.00063 | 0.00063 | 0.39 | 0.00056 | 1.0000 |
| p090 | TT lossless vs B32 | 0.9773 | 0.9783 | 0.00415 | 0.00445 | 1.34 | 0.00319 | 1.0000 |
| p090 | frozen floor L (bf16 proxy vs B32) | 0.9165 | 0.9170 | 0.01228 | 0.01661 | 3.83 | 0.00742 | 1.0000 |
| p090 | fp32 reference vs B32 (instrument) | 0.9964 | 0.9964 | 0.00041 | 0.00044 | 0.13 | 0.00021 | 1.0000 |

Matched counts (the report prints the same; `tt_lossless_1` against B32):

| scene | B32 boxes >= 0.2 (A) | of them matched in TT | TT boxes >= 0.2 (B) | of them matched in B32 | matched pairs of the recall pass |
| --- | --- | --- | --- | --- | --- |
| p019 | 3125 | 3087 | 3106 | 3070 | 3087 |
| p090 | 1102 | 1077 | 1106 | 1082 | 1077 |

Reading. On both scenes the TT lossless output agrees with the fp32 TensorRT engine at or better than the frozen floor on every metric (recall +0.019 and +0.061 above the floor, precision +0.019 and +0.061; on p090 the class agreement is equal at 1.0000). The same holds for TT lossless against the reference (floor N) and for TT JPEG against B32 (floor J): no metric of any floor-relative criterion is worse than its floor (checked on the report's values while writing this page). The frozen floor is the bf16 proxy, which the pre-registration called pessimistic. The TT output is not bit-identical to B32 and is not at the level of the fp32 reference (the reference reads 0.9987 / 0.9974 and 0.9964 / 0.9964 against B32): 1.2 percent (p019) and 2.3 percent (p090) of the B32 boxes with score >= 0.2 find no TT partner within 0.5 m. Other readings of the same pair, reported and not part of any criterion:

| scene | TT lossless vs B32 at 1.0 m (recall / precision) | TT JPEG vs B32 at 1.0 m | TT lossless vs B32, strict reading (both lists cut at 0.2) | outputs 0 to 7 (history filling), lossless | outputs 8 to 14, lossless | fp32-class threshold (recall / precision) | fp32-class tier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p019 | 0.9933 / 0.9942 | 0.9674 / 0.9655 | 0.9766 / 0.9826 | 0.9825 / 0.9847 | 0.9948 / 0.9933 | 0.9787 / 0.9774 | met |
| p090 | 0.9955 / 0.9964 | 0.9564 / 0.9572 | 0.9728 / 0.9693 | 0.9838 / 0.9840 | 0.9691 / 0.9710 | 0.9764 / 0.9764 | met |

The fp32-class tier (TT within 0.02 of the fp32 reference's own distance to B32) is **met on both scenes**, which the criteria page expected not to happen. It is met on p090 by a small margin (recall 0.9773 against 0.9764). On p090 the later outputs (8 to 14) agree less than the first eight (0.9691 against 0.9838 in recall); on p019 it is the other way round. Both scenes hold 15 outputs only, so this is not a trend.

### 3.2 Pass criteria against the frozen floors (lossless, reference and JPEG rows)

Scene **p019**:

| criterion | quantity | TT value | frozen floor | threshold (floor -/+ margin) | margin to threshold | result |
| --- | --- | --- | --- | --- | --- | --- |
| c1 | recall, TT lossless vs B32 | 0.9878 | 0.9693 | >= 0.9493 | +0.0386 | PASS |
| c2 | precision, TT lossless vs B32 | 0.9884 | 0.9697 | >= 0.9497 | +0.0387 | PASS |
| c3 | score error p95 | 0.00519 | 0.00936 | <= 0.02936 | +0.02417 | PASS |
| c4 | BEV centre error p95 (m) | 0.00495 | 0.01010 | <= 0.06010 | +0.05515 | PASS |
| c5 | wrapped yaw error p95 (deg) | 2.13 | 5.22 | <= 7.22 | +5.10 | PASS |
| c5 | relative size error p95 | 0.00443 | 0.00925 | <= 0.03925 | +0.03482 | PASS |
| c6 | class agreement of matched pairs | 0.9997 | 0.9992 | >= 0.9792 | +0.0206 | PASS |
| c9 | recall, TT lossless vs fp32 reference | 0.9863 | 0.9687 | >= 0.9487 | +0.0376 | PASS |
| c9 | precision, TT lossless vs fp32 reference | 0.9874 | 0.9700 | >= 0.9500 | +0.0374 | PASS |
| c9 | score error p95, TT lossless vs fp32 reference | 0.00511 | 0.00935 | <= 0.02935 | +0.02424 | PASS |
| j1 | recall, TT JPEG q95 vs B32 | 0.9203 | 0.9082 | >= 0.8882 | +0.0322 | PASS |
| j2 | precision, TT JPEG q95 vs B32 | 0.9173 | 0.9105 | >= 0.8905 | +0.0268 | PASS |
| j3 | score error p95, TT JPEG q95 vs B32 | 0.02648 | 0.02800 | <= 0.04800 | +0.02152 | PASS |

Scene **p090**:

| criterion | quantity | TT value | frozen floor | threshold (floor -/+ margin) | margin to threshold | result |
| --- | --- | --- | --- | --- | --- | --- |
| c1 | recall, TT lossless vs B32 | 0.9773 | 0.9165 | >= 0.8965 | +0.0808 | PASS |
| c2 | precision, TT lossless vs B32 | 0.9783 | 0.9170 | >= 0.8970 | +0.0813 | PASS |
| c3 | score error p95 | 0.00415 | 0.01228 | <= 0.03228 | +0.02812 | PASS |
| c4 | BEV centre error p95 (m) | 0.00445 | 0.01661 | <= 0.06661 | +0.06216 | PASS |
| c5 | wrapped yaw error p95 (deg) | 1.34 | 3.83 | <= 5.83 | +4.49 | PASS |
| c5 | relative size error p95 | 0.00319 | 0.00742 | <= 0.03742 | +0.03422 | PASS |
| c6 | class agreement of matched pairs | 1.0000 | 1.0000 | >= 0.9800 | +0.0200 | PASS |
| c9 | recall, TT lossless vs fp32 reference | 0.9755 | 0.9147 | >= 0.8947 | +0.0808 | PASS |
| c9 | precision, TT lossless vs fp32 reference | 0.9774 | 0.9152 | >= 0.8952 | +0.0822 | PASS |
| c9 | score error p95, TT lossless vs fp32 reference | 0.00404 | 0.01234 | <= 0.03234 | +0.02830 | PASS |
| j1 | recall, TT JPEG q95 vs B32 | 0.8258 | 0.8167 | >= 0.7967 | +0.0291 | PASS |
| j2 | precision, TT JPEG q95 vs B32 | 0.8244 | 0.8081 | >= 0.7881 | +0.0363 | PASS |
| j3 | score error p95, TT JPEG q95 vs B32 | 0.02640 | 0.03340 | <= 0.05340 | +0.02700 | PASS |

The thresholds are the report's (`report.json` `thresholds`); floors and thresholds are frozen numbers, not recomputed here. Margins are the arithmetic difference computed from the unrounded values of `report.json` (the report prints margins only for c1, c2, c9, j1 and j2; the others are computed here). The smallest margin of the recall and precision criteria is +0.027 (p019 j2), the largest +0.082 (p090 c9 precision). The report's own margin line gives the same numbers (`report.md`, "Margin to the threshold"). The pre-registration calls a recall or precision FAIL smaller than 0.0107 (the spread of the bf16 numerics over thread counts) inconclusive; no such FAIL occurred, and every margin is larger than that spread.

### 3.3 All other criteria

| criterion | quantity | p019 | p090 | limit |
| --- | --- | --- | --- | --- |
| a1 | output period p99 of each JPEG run (ms) | 661.967, 506.787 (FAIL) | 506.747, 509.936 (PASS) | <= 600 (pre-registered). Post-hoc a1' (owner, 2026-11-22): <= 750.105, PASS in all four runs |
| a3 | outputs B32 publishes that TT does not (JPEG runs) | 0, 0 (PASS) | 0, 0 (PASS) | <= 0 |
| a4 | mean output rate of each JPEG run (Hz) | 2.0015, 2.0000 (PASS) | 2.0025, 2.0037 (PASS) | >= max(0.95 x B32 rate, 1.9 Hz): B32 2.0072 Hz p019, 2.0049 Hz p090 |
| a2 | client-failure log lines in the 4 TT runs | 0 (PASS) | 0 (PASS) | 0 |
| b | message format identity, share of matched pairs differing in `twist populated` (JPEG, lossless) | 0.1281, 0.1341 (PASS) | 0.4430, 0.4634 (PASS) | <= B32 share of boxes below 0.5 mm/s + 0.05: 0.1828 p019, 0.5116 p090 |
| c0 | instrument sanity: fp32 reference vs B32 recall, precision; minimum over 6 B32 repeat pairs | 0.9987, 0.9974, 1.0000 (PASS) | 0.9964, 0.9964, 1.0000 (PASS) | >= 0.99 |
| c10 | TT lossless repeat: frames identical, objects only in one run (A, B) | 15, 0, 0 (PASS) | 15, 0, 0 (PASS) | 15 of 15, 0, 0 |
| d | GPU hidden (checks passed) | 5 (PASS) | 5 (PASS) | all |
| e | run completeness (problems) | 0 (PASS) | 0 (PASS) | 0 |
| k | contract check of the real server (checks, FAIL, WARN) | 58, 0, 0 (PASS) | same session | 0 FAIL |

`d` counts four TT runs and the TT server container. `a1` is the only FAIL of the pre-registered rule (under the post-hoc a1' it passes, section 1). The twist differences of `b` come from the reply rounding velocity to 1 mm/s (a property of the wire format, bounded in the pre-registration by B32's own share of slow boxes; the velocity vector error is printed in `report.json` and is not a pass criterion).

### 3.4 JPEG transport (the deployment path)

| scene | pair | recall | precision | score err p95 | centre err p95 (m) | yaw err p95 (deg) | class agreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p019 | TT JPEG q95 vs B32 (j1, j2, j3) | 0.9203 | 0.9173 | 0.02648 | 0.02568 | 15.41 | 0.9982 |
| p019 | frozen floor J (bf16 proxy on JPEG pixels vs B32) | 0.9082 | 0.9105 | 0.02800 | 0.02740 | 17.75 | 0.9982 |
| p019 | TT JPEG vs TT lossless | 0.9234 | 0.9199 | 0.02610 | 0.02550 | 15.74 | 0.9985 |
| p019 | TT JPEG vs fp32 reference on JPEG pixels | 0.9870 | 0.9867 | 0.00470 | 0.00474 | 2.40 | 0.9995 |
| p019 | TT JPEG vs bf16 proxy on JPEG pixels | 0.9695 | 0.9642 | 0.01050 | 0.01068 | 5.49 | 0.9995 |
| p019 | TT JPEG repeat (tt_jpeg_2 vs tt_jpeg_1) | 1.0000 | 1.0000 | 0.00000 | 0.00000 | 0.00 | 1.0000 |
| p090 | TT JPEG q95 vs B32 (j1, j2, j3) | 0.8258 | 0.8244 | 0.02640 | 0.03356 | 9.64 | 1.0000 |
| p090 | frozen floor J (bf16 proxy on JPEG pixels vs B32) | 0.8167 | 0.8081 | 0.03340 | 0.04094 | 10.51 | 1.0000 |
| p090 | TT JPEG vs TT lossless | 0.8300 | 0.8289 | 0.02670 | 0.03311 | 9.33 | 1.0000 |
| p090 | TT JPEG vs fp32 reference on JPEG pixels | 0.9607 | 0.9617 | 0.00403 | 0.00461 | 1.07 | 1.0000 |
| p090 | TT JPEG vs bf16 proxy on JPEG pixels | 0.9187 | 0.9242 | 0.01382 | 0.01788 | 4.01 | 1.0000 |
| p090 | TT JPEG repeat (tt_jpeg_2 vs tt_jpeg_1) | 1.0000 | 1.0000 | 0.00000 | 0.00000 | 0.00 | 1.0000 |

The JPEG pass passes j1 to j3 on both scenes (section 3.2) and sits above frozen floor J: recall +0.012 and +0.009, precision +0.007 and +0.016.

**JPEG q95 costs accuracy for every implementation, TT included.** Moving the same network from lossless to JPEG q95 pixels changes the recall against B32 as follows (card rule, 0.5 m; the TT, reference and proxy values come from the in-session comparisons `compare/<scene>/compare.json`):

| scene | implementation | recall, lossless pixels | recall, JPEG q95 pixels | change | precision, lossless | precision, JPEG q95 | change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p019 | TT | 0.9878 | 0.9203 | -0.0675 | 0.9884 | 0.9173 | -0.0711 |
| p019 | fp32 reference | 0.9987 | 0.9168 | -0.0819 | 0.9974 | 0.9145 | -0.0830 |
| p019 | bf16 proxy | 0.9693 | 0.9082 | -0.0611 | 0.9697 | 0.9105 | -0.0592 |
| p090 | TT | 0.9773 | 0.8258 | -0.1515 | 0.9783 | 0.8244 | -0.1539 |
| p090 | fp32 reference | 0.9964 | 0.8376 | -0.1588 | 0.9964 | 0.8332 | -0.1632 |
| p090 | bf16 proxy | 0.9165 | 0.8167 | -0.0998 | 0.9170 | 0.8081 | -0.1089 |

TT loses 6.8 points (p019) and 15.2 points (p090) of recall, no more than the fp32 reference loses (8.2 and 15.9 points). j1 to j3 say that TT's JPEG result is not worse than the bf16 proxy's JPEG result minus the 0.02 allowance. They do not say that JPEG q95 is acceptable for deployment: the deployed accuracy of this module is the JPEG rows above, not the lossless rows of 3.1.

Both JPEG runs of each scene are bit-identical to each other (15 of 15 frames, 0 objects only in one run), and so are both lossless runs (c10).

### 3.5 The fp32 reference as an instrument, and TT against it

The fp32 reference reproduces the stock fp32 engine to float noise (c0: 0.9987 / 0.9974 on p019, 0.9964 / 0.9964 on p090, against the 0.99 limit). The B32 repeats agree with each other at 1.0000 / 1.0000 on every pair (c0 minimum 1.0). The stock node falls into two float-noise variants per scene; r1 is the baseline of every pass criterion and TT against r2, r3 and r4 gives the same recall and precision (0.98784 / 0.98841 on p019, 0.977314 / 0.9783 on p090; `report.json` `lossless_vs_b32_other_variants`).

| scene | pair | recall | precision | score err p95 | centre err p95 (m) | yaw err p95 (deg) | class agreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p019 | TT lossless vs fp32 reference | 0.9863 | 0.9874 | 0.00511 | 0.00508 | 2.16 | 0.9997 |
| p019 | frozen floor N (bf16 proxy vs fp32 reference) | 0.9687 | 0.9700 | 0.00935 | 0.00991 | 5.10 | 0.9992 |
| p090 | TT lossless vs fp32 reference | 0.9755 | 0.9774 | 0.00404 | 0.00438 | 1.34 | 1.0000 |
| p090 | frozen floor N (bf16 proxy vs fp32 reference) | 0.9147 | 0.9152 | 0.01234 | 0.01656 | 3.85 | 1.0000 |

TT lossless against the reference passes c9 with the margins of 3.2. The model card's own limits against the reference (recall >= 0.95, precision >= 0.95, score error <= 0.05) are also met on both scenes (`report.json` `reported.card_gate_vs_ref`: all True; the score limit is read as p95 there, and the maximum score error is also below 0.05: 0.0452 on p019, 0.0085 on p090, `tt_lossless_vs_ref.score_max`).

### 3.6 B16, the shipped fp16 engine (reported, not part of any criterion)

| scene | pair | recall | precision | score err p95 | yaw err p95 (deg) |
| --- | --- | --- | --- | --- | --- |
| p019 | TT lossless vs B16 | 0.2486 | 0.2147 | 0.230 | 174.9 |
| p019 | TT JPEG vs B16 | 0.2470 | 0.2148 | 0.219 | 173.7 |
| p019 | fp32 reference vs B16 (the floor of this row) | 0.2486 | 0.2151 | 0.231 | 175.1 |
| p019 | B32 vs B16 | 0.2147 | 0.2474 | 0.235 | 174.4 |
| p019 | B16 repeat (b16_r2 vs b16) | 1.0000 | 1.0000 | 0.000 | 0.0 |
| p090 | TT lossless vs B16 | 0.1306 | 0.1564 | 0.275 | 166.2 |
| p090 | TT JPEG vs B16 | 0.1306 | 0.1506 | 0.277 | 173.8 |
| p090 | fp32 reference vs B16 (the floor of this row) | 0.1289 | 0.1534 | 0.278 | 170.7 |
| p090 | B32 vs B16 | 0.1534 | 0.1289 | 0.298 | 170.7 |
| p090 | B16 repeat (b16_r2 vs b16) | 1.0000 | 1.0000 | 0.000 | 0.0 |

Caveat. The shipped fp16 engine is **not a faithful fp16 version of the model**: two defects of the vendor's TensorRT plugins in fp16 mode (BEVPool leaves 21.6 percent of the 128 x 128 BEV grid unwritten, so those cells hold stale activations; AlignBEV declares its transforms as half but reads them as float, which zeroes the 8-frame history). With the plugins run in fp32 the fp16 engine agrees with the fp32 engine at 0.996 / 0.996 (019) and 0.94 / 0.94 (090) (`docs/phase3/bevdet-fp16-note.md` sections 0 and 6). A TT-versus-B16 number therefore measures the distance of a correct model to a defective engine. It is about the fp32 reference's own distance to B16 (0.2486 / 0.2151 on p019, 0.1289 / 0.1534 on p090), which any correct model reaches ("no worse than floor minus margin": True on both scenes, `report.md`). It says nothing about the TT port and nothing about what the stock node ships beyond that.

### 3.7 Timing

Output periods from the receive times at the bag recorder (`report.json` `receive_period`; the JPEG pass runs at 2 Hz, the lossless pass at 0.2x so its period is about 2.5 s and is not subject to a1 or a4):

| scene | run | outputs | span (s) | mean rate (Hz) | period min (ms) | p50 | p95 | p99 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p019 | B32 (TensorRT node) | 15 | 6.975 | 2.0072 | 474.502 | 499.848 | 501.664 | 502.458 | 502.458 |
| p019 | tt_lossless_1 | 15 | 34.986 | 0.4002 | 2481.613 | 2499.188 | 2507.505 | 2507.791 | 2507.791 |
| p019 | tt_lossless_2 | 15 | 34.999 | 0.4000 | 2486.148 | 2495.467 | 2511.624 | 2512.072 | 2512.072 |
| p019 | tt_jpeg_1 | 15 | 6.995 | 2.0015 | 333.701 | 498.060 | 508.284 | 661.967 | 661.967 |
| p019 | tt_jpeg_2 | 15 | 7.000 | 2.0000 | 495.245 | 498.775 | 505.474 | 506.787 | 506.787 |
| p090 | B32 (TensorRT node) | 15 | 6.983 | 2.0049 | 478.272 | 499.909 | 502.065 | 505.244 | 505.244 |
| p090 | tt_lossless_1 | 15 | 34.993 | 0.4001 | 2492.896 | 2500.142 | 2502.574 | 2503.036 | 2503.036 |
| p090 | tt_lossless_2 | 15 | 34.997 | 0.4000 | 2494.184 | 2498.809 | 2503.963 | 2509.094 | 2509.094 |
| p090 | tt_jpeg_1 | 15 | 6.991 | 2.0025 | 492.429 | 499.076 | 502.759 | 506.747 | 506.747 |
| p090 | tt_jpeg_2 | 15 | 6.987 | 2.0037 | 491.405 | 497.104 | 507.307 | 509.936 | 509.936 |

Rate. All four JPEG runs hold the 2 Hz input rate (a4: 2.0000 to 2.0037 Hz against limits of about 1.907 Hz on p019 and 1.905 Hz on p090, which are 0.95 x B32's 2.0072 Hz and 2.0049 Hz). **a1 is the only timing criterion that failed** under the pre-registered limit 600 ms (p019 `tt_jpeg_1`, one period of 661.967 ms and one of 333.701 ms; section 5.1); it passes under the post-hoc a1' (limit 750.105 ms, section 1).

Node latency. Time from the arrival of the first image of the **next** input set to the output of the current set (the node releases output k when set k+1 arrives, so this is the node's processing time plus the synchronizer's hold-back; same definition for TensorRT and TT; `report.json` `lat_next_set_ms`):

| scene | run | p50 (ms) | p95 (ms) | max (ms) |
| --- | --- | --- | --- | --- |
| p019 | B32 (TensorRT node) | 33.18 | 43.90 | 59.14 |
| p019 | tt_jpeg_1 | 117.10 | 121.64 | 270.88 |
| p019 | tt_jpeg_2 | 118.10 | 121.08 | 122.36 |
| p019 | tt_lossless_1 | 414.54 | 420.38 | 435.18 |
| p090 | B32 (TensorRT node) | 21.52 | 27.67 | 47.29 |
| p090 | tt_jpeg_1 | 99.03 | 105.32 | 112.18 |
| p090 | tt_jpeg_2 | 101.03 | 108.00 | 113.20 |
| p090 | tt_lossless_1 | 384.32 | 390.04 | 391.80 |

In the JPEG pass the TT output comes later than the TensorRT output by 83.9 and 84.9 ms at p50 on p019 and by 77.5 and 79.5 ms on p090 (arithmetic on the p50 values). The idle server breakdown (section 2.3) shows where the server's 73 ms go: JPEG decode 52 ms, model call 20 ms. No criterion limits latency. The 270.88 ms maximum of `tt_jpeg_1` is the late output.

Request size and warm-up. The report's JPEG request size is the warm-up request, which sends black frames, so it is **not** the size of a real JPEG request; the closest measured value is the contract check's client (mean 3,214,779 bytes over its 32 idle requests, section 2.3), and the node's own JPEG request size was not recorded. The lossless request has a fixed size set by the image shape (six 1600 x 900 x 3 images as base64 `.npy`, about 34.56 MB):

| scene | run | warm-up round trip (ms) | warm-up server total (ms) | warm-up request (bytes) |
| --- | --- | --- | --- | --- |
| p019 | tt_lossless_1 | 414 | 342 | 34,562,992 |
| p019 | tt_lossless_2 | 345 | 277 | 34,562,992 |
| p019 | tt_jpeg_1 | 43 | 40 | 189,382 |
| p019 | tt_jpeg_2 | 43 | 40 | 189,382 |
| p090 | tt_lossless_1 | 401 | 344 | 34,562,987 |
| p090 | tt_lossless_2 | 335 | 278 | 34,562,987 |
| p090 | tt_jpeg_1 | 40 | 37 | 189,377 |
| p090 | tt_jpeg_2 | 41 | 38 | 189,377 |

### 3.8 GPU hidden (criterion d, pass on both scenes)

Each TT replay container has no NVIDIA device node, `CUDA_VISIBLE_DEVICES` set and empty (`replay/*/env_check.txt`), and no compute process of the container appears in the host samples taken every 3 s (40 samples per lossless run, 16 per JPEG run, `replay/*/gpu_apps_host.txt`). The server container's `docker inspect` shows only `/dev/tenstorrent/0` and no device request (`server/container_devices.json`); 245 host samples of its pids show no compute process (`server/gpu_apps_server.txt`). No TensorRT run took place in this session, so the sampler has no positive control here.

## 4. What the numbers do not say

1. **The baseline is the fp32 engine, not what the stock node ships.** The shipped fp16 engine is defective (3.6), so B32 is the comparison baseline. TT agrees with the fp32 engine; it does not match the fp16 engine, and nothing here says how TT compares with the deployed fp16 node on its own terms.
2. **The floors are a frozen bf16 emulation, and the margin 0.02 is about the size of the numerics spread.** The bf16 proxy is not the chip's numerics (the chip keeps BEVPool, the history ring and the decode on the host in fp32). The 0.02 allowance is about twice the 0.0107 spread of the proxy over thread counts, so a correct chip had a real chance of missing c1, c2, j1 or j2 on p090 by a few thousandths; none was missed. The thresholds are lenient: on p090 c1 accepts a recall as low as 0.8965 (about 10 percent of the B32 boxes with score >= 0.2 without a partner), c2 a precision as low as 0.8970, and j1 a recall as low as 0.7967 (about 20 percent).
3. **Small sample.** 15 outputs of two PandaSet scenes (3,125 and 1,102 B32 boxes with score >= 0.2), one measurement session, one repeat per pass, one chip and one host state. The scenes are correlated frames. No interval is claimed. The late output is 1 event in 60 JPEG requests: it gives no rate.
4. **The JPEG q95 transport changes the detections of any implementation** (3.4). The pass criteria j1 to j3 test the change relative to an ideal bf16 implementation. The module's deployed accuracy is the JPEG rows.
5. **The patched node's TensorRT path is not shown to be equal to the stock node's** (`bevdet-backend-gpu-check.md`: 2 of 12 patched replays in a non-empty anomalous state against 0 of 38 stock attempts; the 38 is a reviewer's count that the fix pass could not reproduce from the per-run table, which lists 12 accepted stock runs; Fisher p = 0.054, and 0.029 when pooled with the earlier fp16 data, 3 of 25 against 0 of 54). No verdict depends on it: the baselines are stock-node runs and the matrix runs the patched node only with `--backend tt`.
6. **The weights-cache check of the first preflight failed although the weights were the pinned ones; the workaround was a regular blob.** The first preflight (`p3c_pf1`, 08:03:00Z, `$TTAW_HOME/logs/phase3c/p3c_pf1/preflight.txt`) printed `FAIL weights_cached`: the cache entry of the pinned revision resolved to a file named `cc3401e7aed617d568e512170f956760cb5d3c52cd6694c775a3b0512bb81890`, not to the pinned ONNX sha256 `47f156cb...0d77`, and the check compares the name of the file the link resolves to with the pinned sha256. The content was the pinned file: that entry (304,801,539 bytes, in the Hugging Face cache's shared store `hub/blobs/cc/`) has sha256 `47f156cb63ca97fa1d47b5d46eba648d4bbe71c95a08af14d3d0fdf53d800d77`, computed while writing this page. The model's `blobs/` directory now holds a regular file (not a link) named by that sha256: same size, modification time 08:04:56Z (between the two preflights), sha256 verified while writing this page. The second preflight (`p3c_pf2`, 08:05:03Z, `$TTAW_HOME/logs/phase3c/p3c_pf2/preflight.txt`) and the session's own preflight passed with it. The check script was not edited (it is on the frozen list). The server's weight fetch step took no measurable time ("Fetching 1 files: 100% ... 817.28it/s", `server/container_bevdet.20261122T082400Z.log` line 4), so nothing was downloaded inside the measurement session, and the ONNX of the TensorRT baselines has the same sha256 (`pins.txt`). Effect on results: none.
7. **No loaded-host measurement.** Every run was on an idle host (1-minute load average 0.07 to 2.21 during the runs, `replay/*/loadavg.txt`; 32 logical CPUs). The deadline rule's loaded legs were not run, and the host is not a benchmark.
8. **No accuracy against labels.** The comparison measures agreement with the stock node. The model is off-distribution on this camera rig, so detection quality is not measured.
9. **The deadline rule's input is nearly a maximum.** The idle p99 over 32 requests is the largest of the series (87.38 ms, equal to the maximum); one outlier would have moved the JPEG pass from 300 to 450 ms.
10. **Output periods use the bag recorder's receive time.** There is a second receiver of `/bboxes` (the probe recorder); the maxima of the two receivers differ by up to 6.5 ms (a lossless run) and by 1.8 to 3.1 ms in the JPEG runs, and single periods by up to 9.8 ms (lossless) and 4.5 ms (JPEG) (section 5.3, item 3). `report.md` does not name the time source.
11. **This session stopped the owner's planner server and RViz** (section 2.4): the planner server was down 13 min 41 s, the RViz container 15 min 8 s.
12. **The baseline is a guard-selected run of a stock node that returns empty output on about one third of fp32 starts; the TT runs were not filtered.** The 12 TensorRT baselines are the accepted attempts of the earlier harness: 5 of 15 fp32 starts were discarded (33 percent; the vendor line `Detected 0 objects` on 14 or 15 of 15 frames, empty outputs) and 8 of 18 fp16 starts (`bevdet-baseline.md` 11.2 and 10.3; `bevdet-criteria.md` section 7: "B32 is a guard-selected run"). `trt_prep/p090_fp32_t0.1_r1/attempts` holds a1 and a2, and `trt_prep_b32` has several multi-attempt cells. The TT runs and the CPU references are attempt 1 of each run with none discarded (`runs.jsonl`). The comparison is TT as it ran against the stock node after its empty starts were removed. For a reader choosing between the stock TensorRT node and TT, the stock node's start-up defect (the uninitialised ego pose, `bevdet-criteria.md` section 7) is a fact about the stock node that no pass criterion weighs.
13. **Velocity error is not a pass criterion, and on the JPEG pass it is large.** Velocity vector error p95 against B32 in m/s (`report.json`, `cells.<scene>.tt_lossless_vs_b32.velocity_p95` and `tt_jpeg_vs_b32.velocity_p95`): lossless 0.0417 (p019) and 0.0744 (p090); JPEG 0.2747 (p019) and 0.4567 (p090). The bf16 proxy on JPEG pixels reads 0.2772 and 0.4818 (`floor_J_in_session.velocity_p95`). The share of matched pairs that differ in `twist populated` (criterion b, 3.3) is 0.1281 (JPEG) and 0.1341 (lossless) on p019 and 0.4430 and 0.4634 on p090.
14. **The fp16 engine defect is observed on this stack only** (RTX 5090, sm_120, TensorRT 10.8.0.43). That the defect does not depend on the GPU follows from the plugin source (a type mismatch in the AlignBEV plugin) and is an inference: it was not tested on another GPU or TensorRT version (`bevdet-fp16-note.md` section 4, "Cannot conclude").
15. **Not run in this session:** BEVDet beside the Diffusion Planner server on the same chip (the planner server was stopped for the session, 2.4), the full Autoware stack (the node ran only under the replay harness on the bag), and a warm server boot (the boot was cold, 52.0 s from the start call; the model card quotes 158 s for a cold boot, `bevdet-criteria.md` section 8).
16. **The chip's number format is not the node's `precision` parameter.** The chip serves bf16 activations (reported in `bevdet-reference.md` line 196, `bevdet-design.md` R6, not measured here); BEVPool, the history ring and the decode run on the host (`bevdet-design.md` section 5). Every TT node log prints "Using precision mode: fp16" and every `env_check.txt` prints "precision: fp16": that is the stock node parameter `precision`, which the TT backend does not use (`bevdet-backend.md` parameter table: "ignored under `tt`"; `tt_backend.cpp` has no reference to it), not the format on the chip.

## 5. Unexplained and explained items

### 5.1 The late output of p019 `tt_jpeg_1` (the cause of the a1 FAIL): cause **undetermined**

What the logs show (times UTC, 2026-11-22):

| Question | What the logs show | Conclusion |
| --- | --- | --- |
| The output | Output index 3 (4th output, front-camera stamp 1557540818750694036 ns, 238 boxes, the fewest of the run), received by the probe at 08:16:41.077 (bag recorder 08:16:41.061). Receive period from output 2: 661.967 ms (bag receive times; the probe clock gives 659.19 ms, `replay/p019__tt_jpeg_1/summary.txt`); the next period is 333.701 ms. (`bboxes.jsonl`, `replay_bag/replay_bag_0.db3`) | One late output; the schedule is back on time at the next. |
| Size of the delay | The output left 270.88 ms after the first image of the next input set, against a run median of 117.10 ms: +153.8 ms (`summary.txt`; 163.9 ms above the run's p50 period of 498.060 ms, table 3.7). | |
| Host capture and replay | No. The replay published the sets on time and the probe received them on time: the input sets 3, 4, 5 arrived 500.17, 500.35, 500.49 ms apart (first image of each set); the spread of set 4 is 82.27 ms, of set 3 82.22 ms (`images.jsonl`, the probe's receive times). The node's own receive time is not recorded. | Not the replay's publishing of the input. |
| Reply and node publish | No. The server wrote the response of request 3 at 08:16:41.0592, 661.86 ms after request 2's response (08:16:40.3973) and 333.03 ms before request 4's (08:16:41.3922) (server access-log lines); the probe received the output 18.14 ms after the server's response line, the shortest offset of the run (range 18.14 to 24.95 ms). The late-then-early pattern is already in the server's response times. | Not the reply or the publish. |
| Where the time went | From the first image of the next set to the server's response: **252.7 ms for request 3** against 84.0 to 99.3 ms for the other 14 requests of the run (median of all 15: 95.4 ms); the other three JPEG runs lie within 82.0 to 103.9 ms. About 157 ms (252.7 - 95.4) was added before the server wrote its response. | In the node's image delivery and synchronizer, the node's JPEG encode, the request transfer, the server's decode and model call, or host scheduling. The logs cannot split these. |
| First request or warm-up | No. Request 0 took 98.2 ms from the next set's first image; the warm-up request (08:16:29.169, 43 ms, `node.log`) came before. | Not the cold path. |
| Server errors or stalls | None. The complete container log has 0 `TT_THROW`, 0 L1 lines, 0 responses of 5xx, 0 tracebacks; the run's time span holds the warm-up POST and 15 request POSTs from the node, all 200, one POST per output, no retry. | None. |
| Queueing | None possible: one connection, sequential requests, the node's single-threaded executor runs the request inline, and the previous response was 0.5 s earlier. | None. |
| Timeout | None. The node did not reach its 300 ms deadline (`node_log_summary.txt`: `no_reply` 0, `detection_failed` 0). The margin to 300 ms was about 47 ms on the first-image-to-response measure (the deadline clock starts after the encode, so this is a conservative figure). | |
| Content | Bit-identical to the on-time output of the repeat (`compare/p019/guard_tt_jpeg_2__tt_jpeg_1.md`: 15 of 15 frames bit-equal); in `tt_jpeg_2` the same frame went through on time (period 497.771 ms, request 88.4 ms from the next set's first image). | Not a content effect. |
| Host noise | 1-minute load average 0.07 to 0.30 during the run, the quietest of the session (`replay/p019__tt_jpeg_1/loadavg.txt`); no other `ttaw-aw-*` container running; the host journal (UTC) has no kernel or system entry between 08:16:16 and 08:17:00 other than the container start at 08:16:15 (the hourly cron job ran at 08:17:01, 20 s after the event). But no CPU record finer than 2 s exists; the sample labelled 08:16:40Z (the timestamps have 1 s resolution) may or may not fall inside the event (08:16:40.81 to 08:16:41.06) and the next sample is labelled 08:16:42Z; and the instantaneous runnable-thread counts (4th field of `loadavg.txt`) are 22, 20, 20 at 08:16:40, 08:16:42, 08:16:44 in this run against at most 10 in `tt_jpeg_2` and at most 7 in every other run. | Host noise is **neither shown nor excluded**. |
| Same signature elsewhere | The YOLOX session had one request with +140 to 214 ms, neighbours normal, responses 701 ms then 298 ms apart (`docs/phase3/yolox-backend.md` 12.7); here 661.86 ms then 333.03 ms. Cause not found there either; there the round trip exceeded the server's own total, which cannot be checked here because the per-request timings were not recorded. | |

**Established:** a single request (index 3 of p019 `tt_jpeg_1`) took about 157 ms longer than normal between the release of its image set and the moment the server wrote its response; the replay's publishing of the input, the reply and publish stage, the first-request path, server errors, queueing and the 300 ms deadline are excluded as causes. p019 `tt_jpeg_2` has no late output: its 506.787 ms is normal jitter, 6.8 ms above the nominal 500 ms.

**Not established:** whether the time went into the node's image delivery and synchronizer, the node's JPEG encode of the six images, the request transfer, the server's decode, preprocess or model call, or host scheduling. The per-request numbers exist but were not recorded: the node publishes `/tensorrt_bevdet/debug/tt/encode_ms`, `roundtrip_ms`, `server_total_ms` and `request_bytes` for every output (`bevdet_node.cpp` lines 144 to 147 and 376 to 379; `replay/*/topic_info.txt`), but the session recorded only `/bboxes` (`replay/p019__tt_jpeg_1/replay_bag_info.txt`), and the server logs only uvicorn access lines (no timing of the reply, no arrival time).

**Data that would settle it:** (1) the four debug topics recorded next to `/bboxes` in the JPEG runs: `encode_ms`, `roundtrip_ms` minus `server_total_ms` (transfer, outside the server) and `server_total_ms` (inside the server) of the late output locate the stage; (2) a server-side per-request log of arrival time and the reply's `timing_ms` fields (decode, preprocess, bevpool, device, model_call, postprocess, total), which separates a slow stage inside the server from a late arrival; (3) host CPU scheduling at 100 ms or finer around the replays (for example `/proc/pressure/cpu` sampled at 10 Hz); (4) repeats of the JPEG pass (this session has one event in 152 comparable requests: 60 JPEG replay, 60 lossless replay, 32 contract idle; one event gives no rate). Without (1) or (2) the stage stays unknown even if the event recurs.

**Confidence.** High for where the delay is not and for the size and position of the event; none in the cause. One assumption: the server's access-log line marks the start of the response (uvicorn behaviour, not verified here); it is consistent with the stable offset between the log line and the output at the recorder within each scene (p019 runs 17.86 to 24.95 ms, p090 runs 8.11 to 13.65 ms).

### 5.2 Transform-lookup WARN lines in 4 of 8 TT node logs: **explained** (the node's start-up retry)

The 9 lines in the report's "Unexplained" list are `[WARN] ... Transform lookup failed: "base_link" passed to lookupTransform argument target_frame does not exist`: 1 line in p019 `tt_lossless_1`, 6 in p090 `tt_lossless_1`, 1 in p090 `tt_lossless_2`, 1 in p090 `tt_jpeg_2` (`replay/*/node.log`; the other four TT logs have none).

- **What they are.** `cameraInfoCallback` (`bevdet_node.cpp`, WARN at line 419) calls `tf_buffer_->lookupTransform("base_link", camera frame, Time(0))` on the first `camera_info` of each camera. When the node's TF buffer has not yet received `/tf_static` (transient-local, published by `ros2 bag play` together with the lead-in), the lookup throws, the callback logs the WARN and returns before it marks the camera, and the next `camera_info` retries (the bag repeats `camera_info` every 0.5 s of bag time during the 10 s lead-in: `docs/phase3/bevdet-bag.md`). The six lines of p090 `tt_lossless_1` are the six cameras' first `camera_info` handled within 108 microseconds (1795335494.519338974 to .519446537).
- **The code is stock.** Patch 0004 does not touch it (no hit for `lookupTransform` or the message in `overlay/patches/0004-bevdet-tt-backend.patch`). The same WARN appears in stock-backend replays outside this session: `g_trtpath/p019_fp32_t0.1_prebuilt_S2` (1 line), `g_trtpath/perturb/p019_fp32_t0.1_patched_MP1` (1), `plumbing/20261122T030809Z_final_stub/trt_stock_alt_short` (5 `base_link` lines, plus one `CAM_BACK_RIGHT` source_frame line), all under `$TTAW_HOME/logs/phase3c`. The 19 distinct run-level node logs of the baseline directories `trt_prep` (11, one of them the no-GPU negative control) and `trt_prep_b32` (8; its two r1 cells are links to `trt_prep` cells, 21 directory entries in all), which contain the 12 adopted baselines, have 0 such lines. Of the 31 attempt-level logs under `attempts/` in the two directories, one has the same WARN: the discarded attempt `trt_prep/p090_fp16_t0.2_r2/attempts/a1`.
- **In every log the WARN falls between "Waiting for Camera Info and TF Transform Initialization..." and "Camera Info and TF Transform Initialization completed!"**; completion follows 2.22 to 2.24 s later in the three lossless runs and 0.22 s later in p090 `tt_jpeg_2` (rate 1.0).
- **Effect on outputs: none.** The model is built and the image subscription started only after all six cameras passed a successful lookup of a static transform, which has the same value whenever it succeeds. Runs with the WARN and runs without give bit-identical outputs: p019 `tt_lossless_1` (1 line) against `tt_lossless_2` (0), p090 `tt_lossless_1` (6) against `tt_lossless_2` (1), p090 `tt_jpeg_2` (1) against `tt_jpeg_1` (0): 15 of 15 frames bit-equal each (`compare/<scene>/guard_*.md`). The line is not among the patterns criterion a2 counts. The 9 lines can be closed as the start-up retry.

### 5.3 Where the report, the re-derivation and an earlier analysis of this session differ

1. **p019 c4 (centre error p95, TT lossless vs B32).** `report.json` holds 0.00495; `report.md` and the criteria table print 0.0050. The re-derivation gives 0.00494998, which prints 0.0049. Cause: the report rounds to 6 decimals first (0.00494998 becomes 0.00495) and then to 4 decimals ('%.4f' of 0.00495 is 0.0050). **This page prints the report's 6-decimal value, 0.00495.** The limit is 0.0601 m: no verdict effect.
2. **Percentile convention.** The tool's p95 is `sorted[round(0.95 (n - 1))]` (Python rounding), not the textbook nearest rank `ceil(0.95 n)` that `bevdet-baseline.md` section 10 and `bevdet-reference.md` line 181 call the tool's convention ("nearest rank"). It moves five printed-relevant values by 5e-6 to 4.3e-5 (p019 JPEG score p95 and centre p95, p090 lossless score p95 and centre p95, p090 reference-vs-B32 centre p95) and changes one 4-decimal print: p090 lossless centre p95 is 0.00445 in the report (prints 0.0044) and 0.004473 under the textbook rule (prints 0.0045). With the tool's rule every score and centre value equals the report to within 5e-7. Counts (matched boxes, n_a, n_b) agree exactly in every pair and do not change with tied-score order (284 and 279 tied-score duplicates among boxes >= 0.2 on the p019 TT runs), a global nearest-pair matcher, a radius of 0.5 +/- 1e-6 or the score edge. **This page uses the report's values.** No verdict effect.
3. **Two receivers of `/bboxes`.** The report's periods come from the bag recorder's receive time (`replay_bag_0.db3`), which the re-derivation reproduces exactly. The probe recorder (`bboxes.jsonl` `t_recv_mono`, and `summary.txt`) gives different values: the run maxima of the two receivers differ by up to 6.5 ms (p019 `tt_lossless_2`: 2518.611 ms at the probe, 2512.072 ms in the bag) and by 1.8 to 3.1 ms in the four JPEG runs (probe maxima: p019 `tt_jpeg_1` 659.186 ms, `tt_jpeg_2` 508.538 ms, p090 `tt_jpeg_1` 503.607 ms, `tt_jpeg_2` 512.327 ms); single periods differ by up to 9.8 ms in the lossless runs (p019 `tt_lossless_1`) and by up to 4.5 ms in the JPEG runs (p019 `tt_jpeg_2`), recomputed from `bboxes.jsonl` and `replay_bag_0.db3`. Verdicts of a1 and a4 are the same on both receivers. **This page uses the report's values.**
4. **`gaps_over_120ms` and `gaps_over_150ms` are 14 in every run**, the lossless runs and B32 included (`report.json`). The thresholds `OVER_MS = (120, 150)` in `compare_detections.py` line 92 are 10 Hz values: at a 500 ms period every period exceeds them, so those two numbers carry no information here.
5. **The offset between the server's response line and the probe.** The probe receives an output 17.86 to 24.95 ms after the server's response line in the two p019 JPEG runs and 8.11 to 13.65 ms after it in the two p090 JPEG runs (recomputed from `images.jsonl`, `bboxes.jsonl` and the server log; p090 outputs carry about 100 boxes against about 250 on p019). An earlier analysis of this session (scratch script `trig.py`) had stated 18 to 25 ms for all four runs; that holds for p019 only. Within a scene the spread is 6 to 7 ms. No conclusion about the late output changes.
6. **The median of 95.4 ms** for the first-image-to-response time is the median over all 15 requests of `tt_jpeg_1` including the late one; over the other 14 it is 93.8 ms. The "about 157 ms" is 252.7 - 95.4.

### 5.4 Facts the report does not state

- **Per-request timings were published by the node but not recorded** (5.1). As a consequence the real JPEG request size is in no replay file: the report's `request_bytes` of 189,382 (p019) and 189,377 (p090) for the JPEG runs are the warm-up request with black frames (3.7).
- **The deadline rule's loaded-host legs** (`report.md` says they are "reported") are not in `report.md`, `report.json` or `contract/`; no loaded-host measurement exists. The round-trip data are the 32 idle requests (2.3). Against the 300 ms deadline the late output left about 47 ms of margin. An excursion of 214 ms (the larger YOLOX stall) on top of this run's median first-image-to-response time of 95.4 ms would be about 309 ms, that is at or past the deadline (arithmetic from two sessions, not a measurement).
- **Host load at the start of the session was at the limit, not clearly below it.** After the eight CPU reference runs the harness's load check read 6.64 (limit 3.0) and passed at 3.00 after 50 s; the server start call saw 3.00 / 2.64 / 1.61 (`server/ttserve_start.20261122T081046Z.log`). The contract check (08:11:40 to 08:11:57) and p019 `tt_lossless_1` (1-minute load 2.21 at its start) ran while the average was still decaying; every later run started at 0.07 to 0.76. The late output happened in the quietest run, 7 minutes after the CPU runs, so the decaying-load explanation given for the first YOLOX stall does not apply.
- **The server start was cold.** The JIT cache was empty at the start call (0.0 B, 584.1 MB at ready), boot 52.0 s from the start call (`boot_ms` 48,425 ms, warm-up 42,668 ms), and the shutdown statistics say 0 of 501 JIT cache hits (`$TTAW_HOME/logs/ttserve_tt-model-bevdet-p150-default_20261122T082400Z.container.log`, the complete log of 305 lines; the session copy of 292 lines lacks the 13 shutdown lines, nothing of the replays). One tt-metal warning, "Allocating device buffers is potentially unsafe due to the existence of an active trace", appears once at 08:11:34 during the warm-up (line 31). There is no `TT_THROW` or L1 line, unlike the YOLOX session. All replays are bit-reproducible and the contract check matches the fp32 reference, so there is no sign that the warning affected results.
- **Two "Unknown -> Up: first request succeeded" lines per TT node log are not a client restart**: the warm-up uses its own client (`warmup_client_` in `tt_backend.cpp`), the replay frames another. Each replay on the server is the warm-up POST plus 15 request POSTs, all 200, no retries (`runs.jsonl`: attempt 1, rc 0 for all 28 runs). The server's stream table was full (`max_streams` 4, four ids in `replay/p019__tt_jpeg_1/tt_info.json`), so each new replay evicts two old streams at its first request, by design; that first request was normal in every run.
- **Checked and not a pattern.** p019 `tt_jpeg_1` is the first JPEG traffic after about 4.5 minutes without any (the contract check's JPEG series ended 08:11:57, this run's warm-up was at 08:16:29), but its requests 0 to 2 were normal and p090 `tt_jpeg_1`, in the same position of its scene, shows no event. The server's own JPEG decode is the largest server stage at idle (52.09 ms of a 73.22 ms total), so the late-stage candidates in 5.1 are not limited to the chip.
- **Server log summary.** 209 `POST /predict` in the log: 189 x 200, 13 x 400, 7 x 422 (the contract check's deliberate negative probes and the smoke test's), 0 x 5xx, 0 tracebacks; warnings are the hugepage NUMA and unknown-motherboard lines known from earlier sessions.

### 5.5 Deviations and attempts

The five deviations (2.6) are explained there. There are no discarded attempts in the session (`report.md`, "Discarded attempts: none"); the earlier TensorRT baseline runs do have discarded starts (section 4, item 12).

## 6. Reproduction

Chip-free and read-only on the session (run from the repository root; `source scripts/env.sh >/dev/null 2>&1` once per shell for the real Docker; `TTAW_HOME=/home/deepgadget/ttaw-phase0`):

```
python3 -I scripts/autoware/phase3c_report.py --crit-hash       # CRIT 8c170a94b1d7d8b1, FROZEN LOGIC 94875ea95dc06ca0, runtime digest 24d6c240f461ef8b; exit 0 = unchanged
python3 -I scripts/autoware/phase3c_report.py --print-files      # the measurement chain and the criteria files
python3 -I scripts/autoware/phase3c_report.py --pairs            # the 30 comparison pairs per scene
git diff --stat p3c-freeze -- $(python3 -I scripts/autoware/phase3c_report.py --print-files)    # empty: nothing changed since the freeze
# regenerate the report from the session files into ANOTHER directory (reads the session, writes only --out):
python3 -I scripts/autoware/phase3c_report.py --session $TTAW_HOME/logs/phase3c/p3c_w1 --out $TTAW_HOME/tmp/p3c/post/report_regen
diff $TTAW_HOME/tmp/p3c/post/report_regen/report.md   $TTAW_HOME/logs/phase3c/p3c_w1/report.md      # no output on 2026-11-22
diff $TTAW_HOME/tmp/p3c/post/report_regen/report.json $TTAW_HOME/logs/phase3c/p3c_w1/report.json    # no output on 2026-11-22
# the post-hoc a1' (owner's option (c)) next to the pre-registered verdict (reads report.json, writes report_posthoc.md and report_posthoc.json next to it; report.md and report.json are never written):
python3 -I scripts/autoware/phase3c_posthoc_a1.py --selftest
python3 -I scripts/autoware/phase3c_posthoc_a1.py --session $TTAW_HOME/logs/phase3c/p3c_w1
```

Do not run `phase3c_matrix.sh --session p3c_w1 report` on this session: it re-runs the comparisons inside the session directory and overwrites `compare/` and the report files. The measurement session itself was one run of the command in `commands.txt` (section 2.1); it needs the chip and the owner's agreement, and a repeat is a new session with a new session name (`bevdet-criteria.md` section 8: the first completed attempt is the run, a repeat never replaces it).

Files (relative to `S` unless a path is given):

- Verdict and numbers: `report.md`, `report.json`; the post-hoc revision of a1 (new files, written 2026-11-22 after the owner's decision, `bevdet-criteria-revision.md`): `report_posthoc.md`, `report_posthoc.json`; run records `runs.jsonl`, `manifest.json`, `settings.json`; `orchestrator.log`, `commands.txt`, `deviations.txt`, `preflight.txt`, `pins.txt`, `owner_stopped.txt`, `criteria_commit.txt`, `criteria_diff_vs_freeze_tag.txt`.
- Per run: `replay/<scene>__<run>/` (`bboxes.jsonl`, `images.jsonl`, `replay_bag/replay_bag_0.db3`, `node.log`, `summary.txt`, `loadavg.txt`, `provenance.txt`, `tt_info.json`, `topic_info.txt`, `replay_bag_info.txt`, `gpu_apps_host.txt`, `env_check.txt`); comparisons `compare/<scene>/compare.json`, `compare.md`, `guard_*.md`; instruments and baselines `ref/<scene>/`, `baselines/<scene>/`; parameter files `params/`.
- Server: `server/` (`ttserve_start.20261122T081046Z.log`, `boot.txt`, `container_bevdet.20261122T082400Z.log`, `ttserve_stop.log`, `container_devices.json`, `gpu_apps_server.txt`, planner stop and restart logs); the complete server container log `$TTAW_HOME/logs/ttserve_tt-model-bevdet-p150-default_20261122T082400Z.container.log`; the contract check `contract/check/` (`contract.json`, `contract.txt`), `contract/deadline_decision.txt`.
- Not in `S`: the TensorRT baselines `$TTAW_HOME/logs/phase3c/trt_prep`, `trt_prep_b32`; the stock-backend WARN comparison logs `$TTAW_HOME/logs/phase3c/g_trtpath`, `plumbing`; the two preflight-only sessions `$TTAW_HOME/logs/phase3c/p3c_pf1`, `p3c_pf2`; the Hugging Face cache `~/.cache/huggingface/hub` (section 4, item 6).
- Analysis of this page (outside git, `$TTAW_HOME/tmp/p3c/post/`): `rederive/` (independent re-derivation: `rd.py`, `run2.py` to `run7.py`, `run_acc.py`, `dbg_score.py`), `fixer/rederive_rerun/` (stored output of those scripts: `out_run2.txt` holds the 60 compared values of section 1), `fixer/periods_cmp.py` (output periods at the probe against the bag recorder, 5.3 item 3), `timeline2.py`, `periods.py`, `srvmatch.py`, `trig.py` (an earlier analysis of the late output: server-log-to-probe offsets and the medians of 5.1 and 5.3), `writer/` (`chk1.py` to `chk5.py` re-checks of section 5, `build_tables.py` the tables of section 3 from `report.json` and `compare.json`), `report_regen/` (the regenerated report).
