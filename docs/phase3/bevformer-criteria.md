# Phase 3d: the pre-registered criteria of the BEVFormer TT-versus-TensorRT comparison, the margin policy and the report tool

Written 2026-11-22 on Machine 1 (RTX 5090 + one shared p150a) by the criteria task of the Phase 3d workflow (wave 3). **Status: pre-registration DRAFT, written BEFORE any TT BEVFormer output exists, amended once after two critic reviews (statistics / logic and report code; section 11.1), NOT FROZEN (the lead reviews, then commits and tags `p3d-freeze`; section 7 and section 12).** Nothing in this task touched the Tenstorrent chip, a TT server, `tt-smi` or the owner's containers (one mistake, a bare directory listing of `/dev/tenstorrent`, is disclosed in section 1.1). The criteria are **OURS**: the PLAN has no numeric target for Phase 3, only "a TT-versus-TensorRT comparison table per module, each module GPU-free". The decisions that rule them are `docs/phase3/bevformer-decisions.md` (L1 to L12) and the lead's decisions O1, O4, O11 and O16 (section 5 and section 9); where the older `bevformer-design.md` 10.5 draft disagrees, this page wins.

Tags: **VERIFIED** = seen in the output of a command run in this task. **REPORTED** = read in a document and not re-checked. **INFERENCE** = derived, not measured.

Words used on purpose: "measurement session (exclusive chip use)", "p99 latency", "noise floor" (the spread between two runs that should agree), "acceptance criterion", "margin" (the allowance added to a floor in a criterion), "half-precision spread" (the distance of the fp16 TensorRT engine from the fp32 one).

Files (this task): `scripts/autoware/phase3d_report.py` (the report tool; the criteria live in its `CRIT` block and its FROZEN LOGIC block), `scripts/autoware/test_phase3d_report.py` (the tests), this page. Used, not edited: `scripts/autoware/compare_bevformer.py`, `compare_detections.py`, `bevformer_compare.sh`, the floors (`bevformer_floors.py`, `docs/phase3/bevformer-floors.md`), `docs/phase3/bevformer-matrix.md` (the session layout) and, as the template, `docs/phase3/bevdet-criteria.md`, `bevdet-criteria-revision.md`, `scripts/autoware/phase3c_report.py` (frozen by tag `p3c-freeze`; read, never edited).

**Fingerprints (REVISION 1, amended before the freeze; section 7 and section 11.1).** CRIT fingerprint: `344f26d69517e02c`. FROZEN LOGIC fingerprint: `9340e7dbbb631a58`. runtime digest: `ccfafc9946d2fc0b`. The tool computes them from its own text, compares them with the constants written at the pre-registration and with these three lines, and **refuses to print a verdict** when any differs.

Reading order for the lead: section 3 (the thresholds, the margin policy, what they mean in plain words, what would be a surprise), section 4 (the criteria table), section 5 (rate, lost sets, the deadline rule and decision O1), section 1 (what had been seen), section 8 (what a PASS means and does not mean), section 12 (open questions and the requests to the harness fixer).

## 1. TT-blind: what had been seen before the numbers were chosen (disclosure)

### 1.1 Proof that no TT BEVFormer output existed (VERIFIED, 2026-11-22, before the thresholds were written)

* `ls $TTAW_HOME/logs/phase3d`: `dbg1 dbg2 floors floors_front laneC neg1 p3d_negctl1 p3d_rehearsal1 plumbing ref ref_d012 ref_front ref_old_model ref_times trt_front trt_prep`. What each is:

| directory | what it is | TT output? |
| --- | --- | --- |
| `trt_front`, `trt_prep`, `dbg1`, `dbg2`, `neg1` | the stock or patched node with the TensorRT backend on the RTX 5090 (`run_meta.json` `backend: tensorrt`); `trt_front` holds the gating baseline of this page | no |
| `ref`, `ref_d012`, `ref_front`, `ref_old_model`, `ref_times` | the PyTorch fp32 CPU reference (`ref_bevformer_cpu.py`; `ref_run_info.json` `device_nodes_visible: []`) | no |
| `floors`, `floors_front` | tables computed from the two groups above; `floors_front/floors.json` says `"tt_output_used": false, "chip_touched": false` | no |
| `laneC`, `plumbing` | contract-check rehearsals and node-plumbing runs against a stand-in: `laneC/contract_*/contract.json` `kind` is `stub` or `reference`, `contract_reference/chip_free_proof.txt` says "tenstorrent nodes visible inside = 0"; `plumbing/*/server_evidence_*.txt` says "(stub)" (the real server application with a stand-in model) or "(stdlib)" (a standard-library fake) | no |
| `p3d_rehearsal1`, `p3d_negctl1` | the harness rehearsals: `manifest.json` `fake_server` is `ttserve-test-hook` / `stub`: the real server application of the TT image with the **stub model** in a container without a device (`server/*/container_devices.json` `{"Devices": []}`) | **no: a stub model is not a TT output** (it is a test of the harness; its boxes are synthetic) |

* `docker ps -a` (names only): `ttaw-aw-viz`, `tt-model-diffusion-planner-p150-default` (the owner's) and two test containers of another lane. **No `tt-model-bevformer-*` container exists or was found.** `ls $TTAW_HOME/logs | grep -i bevformer` shows only `p3_pull_bevformer.log` (the pull of the image); there is no `ttserve_tt-model-bevformer*` log; `$TTAW_HOME/run/ttserve/` holds state files of the BEVDet, CenterPoint, Diffusion Planner and YOLOX servers and none of BEVFormer (`ls | grep -ci bevformer` gives 0). TT outputs of **other models** exist (CenterPoint, YOLOX, BEVDet); none of BEVFormer.
* **A mistake of this task, disclosed:** while checking this, `ls /dev/tenstorrent` was run once (a directory listing: two entries, no device opened, no ioctl, no `tt-smi`, no server). It says that device nodes exist and nothing about any output. It was not repeated.

### 1.2 What had been seen, all TT-blind (sources: `bevformer-floors.md`, `bevformer-baseline.md`, `bevformer-reference.md`, `bevformer-decisions.md`, `bevformer-matrix.md`)

1. **TensorRT baselines** (decision L2), played with `ref_time_source=front_stamp` on bags `pandaset_019_bevformer` and `pandaset_090_bevformer` (16 key frames at 2 Hz, 15 outputs each): **B32** = the stock node's fp32 engine of the **reconstructed** ONNX (decision L1; engine md5 `67575824...`), five repeats per bag, **B16** = the fp16 engine of the same ONNX (md5 `4d1e6a60...`), three repeats, and real-time (rate 1.0) cells of both.
2. **With `front_stamp` the baseline is bit-deterministic** (floors 1.1): every repeat floor is exactly zero, so no margin can be based on a repeat spread; the floors give independent spreads instead (floors 6.3).
3. **R (the TT package's own fp32 CPU reference, PyTorch, "not TensorRT") agrees with B32 to the resolution of the primary measure** (floors 1.2: card rule band >= 0.2, 0.5 m: 1.0000 / 1.0000 on both bags; score difference p95 0.0046 / 0.0034, centre difference p95 0.0137 / 0.0114 m).
4. **The half-precision spread** (B16 against B32, floors 1.3, inventory): card recall / precision 0.9988 / 0.9988 (019), 0.9971 / 0.9929 (090); score p95 0.0319 / 0.0195; centre p95 0.152 / 0.138 m; yaw p95 0.0689 / 0.0230 rad; size 0.0069 / 0.0045; velocity 0.0775 / 0.0462 m/s; label agreement 0.9980 / 0.9960; worst output index 0.9836 / 0.9821 (019), 0.9783 / 0.9630 (090).
5. **JPEG** on R (floors 1.3): q95 against R: recall / precision 0.9942 / 0.9976 and 0.9957 / 0.9943, centre p95 0.244 / 0.208 m.
6. **The reference time alone moves every box by the ego motion** (floors 1.6: stock timing against `front_stamp` agrees 0.03 to 0.05; the shift is 5.5 m on bag 019 and 8.5 m on bag 090). The gated cells use `front_stamp` on both backends (decision L3).
7. **TensorRT callback time** depends on the host load (floors 1.7, 5): fp32 later callbacks median 189.3 ms (idle host, 84 callbacks) and 295.4 ms (loaded host, 110); the first callback 345 to 355 ms idle and 496 to 621 ms loaded; the real-time cell of fp32 on bag 019 lost its second key frame in both runs (first callbacks 561 and 602 ms against the 500 ms period).
8. **Harness facts** (`bevformer-matrix.md`): the replay harness, the deadline rule and its constants, the session layout (section 6 of that page), the stand-in rehearsal (sections 9.2, 9.3).
9. **This task re-derived** (VERIFIED, `test_phase3d_report.py`): the frozen floors of section 3 equal what the report tool computes from the real `compare.json` of the floors (zero drift, both bags, both pairs); the speed code reproduces the TensorRT callback numbers of floors section 5 (median 189.3 / 295.4 / 169.9 / 265.1 ms, p99 202.9 / 356.5 / 185.7 / 337.5 ms; first callbacks 345 to 355 ms); the 100 baseline files of the pins verify.

### 1.3 What was seen that is NOT TT-blind, and was not used

* **Other models' TT results.** `docs/phase3/bevdet-criteria-revision.md` (read while writing, before any threshold) and `docs/phase3/bevdet-results.md` (read at the end of the design, after every threshold and the margin policy were fixed) state the BEVDet TT result (all accuracy criteria pass; one late output of 662 ms in one JPEG run of 60; no lost set). They are TT outputs of **another model**. **No number of them enters a threshold.** They did influence two judgements, stated so they can be discounted: that the warm-up of the client leaves no start-up loss (section 5, the first-output decision) and that a late output with an unknown cause costs a measurement session its explanation (the localisation of section 6 follows the lead's decision L12).
* **The stub rehearsal** (`p3d_rehearsal1`): its numbers were read once (deadline decision "idle p99 185.1 ms", PNG round trip 404 ms, TT stub period p99 505 to 507 ms, the parity worst values 1.5e-5 for can_bus and 9.6e-8 for lidar2img which come from the node's host path and not from the model). **None of them was used**: the limits of the input parity (`1e-6`, `1e-4`) are those of the design draft 10.5 (written before), the rate numbers are the lead's (L10) and the 3c ones.
* **The vendor card's published TT numbers** are NAMED in section 3.6 as published priors and are not used in any threshold (instruction of the lead).

### 1.4 Choices that depended on that data (each is justified where it is made)

(a) the gate is "no worse than a stated multiple of the half-precision spread", not "within a margin of R" (section 3.2: R against B32 is zero and cannot start a margin, floors 6.1); (b) the factor 2, the rate loss floor 0.006, the index loss floor 0.02 and the one-object allowance of frame 0 (section 3.2: choices, not derived); (c) yaw, size and velocity are gated, not only reported (a centre match cannot see them; floors 6.2 shows usable floors); (d) the label-set rule of criterion b (a TT list may lack a rare label, it may not have a foreign one); (e) the twist allowance of criterion b is computed from B32 alone: the share of B32 boxes (all boxes, score >= 0.1) whose three linear velocity components (vx, vy, vz) are all below 0.5 mm/s, 2.1 % on bag 019 (33 of 1548) and 10.1 % on bag 090 (152 of 1512), VERIFIED from `trt_front/p*_fs_fp32_r1/bboxes.jsonl`. The base is all boxes, not the band >= 0.2, because the format check of `compare_detections.py` (`twist populated`, `any(lin)` over x, y, z) runs on every primary-matched pair: 1547 of 1548 and 1509 of 1512 pairs in the floors' R-versus-B32 comparison, against 862 and 700 in the band (VERIFIED from `floors_front/compare/*/compare.json`). Inside the band alone the shares would be 2.1 % (18 of 862) and 9.6 % (67 of 700), the wrong base for this check. vz and the angular velocity are 0 on every B32 box, so reading vx, vy alone gives the same numbers; (f) a lost set is counted without an excuse (section 5); (g) criterion d covers every TT run of every profile and pass. The numbers 1.5 (a1), 1.9 Hz (a4), 700 ms (cap), 450 ms (start), 1.5 (deadline margin), 4 (lossless margin) are the lead's decisions or the 3c ones and were not tuned.

## 2. What is compared, and the ONE primary reading

Cells: **`p019` and `p090`**, both gated (decision L5: the `--track bevformer` bags, 1600 x 900, K scaled, sim time; 16 key frames, the node publishes 15 sets). The gated profile is **accurate** (decision L7); **fast** is reported. Both backends run `post_process_params.score_thre` 0.1; the 0.2 band is applied offline.

| Role (label in the comparison) | What | Used for |
| --- | --- | --- |
| `b32` | the TensorRT fp32 engine of the **reconstructed** ONNX, patched node, `front_stamp`, rate 0.5, run r1 (`trt_front/p<bag>_fs_fp32_r1`) | the **gating baseline** (A of every gated pair) |
| `b16` | the fp16 engine of the same ONNX, run r1 | the half-precision spread (thresholds), reported column |
| `ref` | R: the TT package's PyTorch fp32 CPU reference on lossless pixels (**NOT TensorRT**) | instrument sanity (c0), the input parity reference (p), reported column |
| `ref_j95` | R on JPEG q95 pixels | reported (JPEG effect) |
| `trt_now` | the patched TensorRT node with the stock timing (`now`), run r3 (idle host) | reported (stock-timing cell) |
| `tt_lossless_1`, `_2` | TT accurate, PNG level 1, replay 0.2, `front_stamp`, parity dump on | c1 to c10 use run 1; b, p, a2, d, e use both; run 2 is the repeat |
| `tt_jpeg_1`, `_2` | TT accurate, JPEG q95, replay 1.0 (2 Hz), `front_stamp` | a1, a3, a4 (both runs), b, a2, d, e; agreement REPORTED (decision L8) |
| `tt_now_jpeg_1` | TT accurate, JPEG, `ref_time_source=now` | reported (the capacity refusal of bag 090 is a finding, decision L3) |
| `ttf_lossless_1`, `ttf_jpeg_1` | TT fast, one run per pass and bag (decision O4) | reported |

**Primary reading (one; the others are reported).** The model card's agreement rule as implemented by `compare_bevformer.py` in `card_rule_by_distance_m` at 0.5 m: **same published label**, BEV centre distance <= 0.5 m, recall = every B32 box with score >= 0.2 takes the nearest unused same-label box of **all** TT boxes, precision = every TT box >= 0.2 takes one of all of B32 (two independent greedy matchings, summed over the 15 outputs). Differences (score, centre, yaw, size, velocity) are p95 over the pairs of the tool's single-greedy matching at 0.5 m, band by B32's score >= 0.2. Frame 0 and the worst output index are read from the per-output rows of `compare_bevformer.py` (one matching, band >= 0.2). One object is a resolution step of 0.0012 (1/862) on bag 019 and 0.0014 (1/700) on bag 090; one output index has about 47 to 57 objects of the band (700 / 15 = 46.7 on bag 090, 862 / 15 = 57.5 on bag 019), so one object on one output index is 0.017 to 0.021.

## 3. The thresholds: the floors, the margin policy, the numbers, and what they mean

### 3.1 The TT-blind quantities (frozen as `FROZEN_FLOORS` in the FROZEN LOGIC block)

From `docs/phase3/bevformer-floors.md` (inventory at its end, generated from `floors.json`; section 4 tables), per bag, A = B32, band >= 0.2, 0.5 m. The numbers below are the frozen ones (6 decimals, as the tool prints them):

| quantity (band >= 0.2, 0.5 m) | row of the inventory at the end of `bevformer-floors.md` (and `floors.json` `implications`) | 019: R vs B32 | 019: **B16 vs B32 (H)** | 090: R vs B32 | 090: **B16 vs B32 (H)** |
| --- | --- | --- | --- | --- | --- |
| card recall | `card_recall_ge0.2@0.5` | 1.000000 | **0.998840** | 1.000000 | **0.997143** |
| card precision | `card_precision_ge0.2@0.5` | 1.000000 | **0.998837** | 1.000000 | **0.992877** |
| score difference p95 | `score_diff_p95_ge0.2` | 0.004567 | **0.031850** | 0.003412 | **0.019451** |
| centre difference p95 (m) | `centre_diff_p95_m_ge0.2` | 0.013685 | **0.151604** | 0.011352 | **0.138426** |
| yaw difference p95 (rad) | `yaw_diff_p95_rad_ge0.2` | 0.007537 | **0.068923** | 0.002627 | **0.022964** |
| size relative difference p95 (largest of x, y, z) | `size_rel_diff_p95_max_of_xyz_ge0.2` | 0.001084 | **0.006873** | 0.000607 | **0.004536** |
| velocity difference p95 (m/s) | `velocity_diff_p95_mps_ge0.2` | 0.010316 | **0.077518** | 0.003842 | **0.046202** |
| label agreement | `label_agreement` | 1.000000 | **0.998031** | 0.998675 | **0.995970** |
| frame 0 recall | `frame0_recall_ge0.2@0.5` | 1.000000 | **1.000000** | 1.000000 | **1.000000** |
| frame 0 precision | `frame0_precision_ge0.2@0.5` | 1.000000 | **1.000000** | 1.000000 | **1.000000** |
| worst output index recall | `per_index_min_recall_ge0.2@0.5` | 1.000000 | **0.983607** | 1.000000 | **0.978261** |
| worst output index precision | `per_index_min_precision_ge0.2@0.5` | 1.000000 | **0.982143** | 1.000000 | **0.962963** |

The report tool recomputes "B16 vs B32" and "R vs B32" from the session's own comparison and **checks them against these numbers** (tolerance 0.0001, the drift check): a floor-relative PASS becomes UNDETERMINED when an instrument no longer reproduces them (VERIFIED: zero drift on the real comparisons of the floors).

### 3.2 The margin policy (decision L11), written before any TT result

**Why the half-precision spread.** A margin on the card recall / precision cannot start from R against B32: it is 1.0000, below one object (floors 6.1, 6.3), and every repeat floor is exactly zero. The TT device spread is unknown TT-blind. The nearest TT-blind analogue of "the same network on other arithmetic" is B16 against B32, the distance of a stock half-precision deployment from the fp32 engine (floors 6.3; its orientation, A = B32, is that of every TT comparison). The gate is therefore **"the accurate profile is no further from B32 than a multiple of what a stock fp16 TensorRT engine of the same ONNX is, on every measure"**; the fp32-class statement (TT as close to B32 as R is) is **reported, not gated**.

**The policy (all numbers are in `CRIT`; none was tuned to a TT result, none can be: none existed).** For a bag, with H = the value in "B16 vs B32" of that bag:

| Measure type | Allowed | Numbers |
| --- | --- | --- |
| rate-type (recall, precision, label agreement) | TT may lose `max(F x (1 - H), L_rate)` | factor F = `margin_factor` 2.0, `L_rate` = `rate_loss_floor` 0.006 |
| difference-type (score, centre, yaw, size, velocity; p95 of matched pairs) | TT may be at most `F x H` | F = 2.0 |
| worst output index (recall, precision) | TT may lose `max(F x (1 - H), L_idx)` | F = 2.0, `L_idx` = `index_loss_floor` 0.02 |
| frame 0 alone (no history) | at most `frame0_unmatched_max` objects of B32's band without a partner in TT, and of TT's band without a partner in B32 | 1 |

**Why these numbers (honestly: choices, not derivations).**

* **F = 2.** A margin must at least cover the spread of the reference quantity itself. The two estimates of the half-precision spread on one bag (B16 against B32 and R against B16) differ by 3 to 22 % on the difference statistics (score p95 0.0319 against 0.0261 on bag 019; centre 0.152 against 0.148; yaw 0.069 against 0.064; velocity 0.078 against 0.074); the bags differ by factors up to 3 (yaw 0.069 against 0.023), which is why the policy is **per bag, not pooled**. A factor 2 covers both with room, keeps the stand-ins of section 3.4 where they must be, and is the smallest integer that does. It is not derived from a statistical model: two bags and 15 outputs each cannot support one.
* **`L_rate` = 0.006.** On bag 090 the two orientations of the same half-precision pair disagree by 0.0056 in recall (0.9971 against 0.9915) and 0.0042 in precision. A loss allowance below that would test the noise of the floor's own estimate. 0.0056 is rounded up to 0.006 (about 5 objects of 862, 4 of 700).
* **`L_idx` = 0.02.** One output index holds about 47 to 57 objects of the band, so one object on one output is 0.017 to 0.021; 0.02 is about one object of slack on a single output and the policy never asks for less. It does not bind on the frozen floors: the half-precision term `F x (1 - H)` is 0.033, 0.036, 0.043 and 0.074 on the four worst-index thresholds and is the larger one every time (VERIFIED); `L_idx` would only matter for a worst-index spread below 0.01.
* **Frame 0: one object.** On both bags every pair of the floors (R, B16, JPEG) has frame 0 at 1.0000 / 1.0000 (30 and 33 objects). The spread is 0 objects; the smallest allowance that is not zero tolerance is the resolution step, one object.

### 3.3 The thresholds (computed by `thresholds()` from the frozen floors; these are the actual limits of the session)

| # | criterion | bag 019 | bag 090 | the half-precision value H (019 / 090) | the fp32-class value, R vs B32 (019 / 090) |
| --- | --- | --- | --- | --- | --- |
| c1 | recall (card rule) >= | 0.994000 | 0.994000 | 0.998840 / 0.997143 | 1.000000 / 1.000000 |
| c2 | precision (card rule) >= | 0.994000 | 0.985754 | 0.998837 / 0.992877 | 1.000000 / 1.000000 |
| c3 | score difference p95 <= | 0.063700 | 0.038902 | 0.031850 / 0.019451 | 0.004567 / 0.003412 |
| c4 | centre difference p95 <= (m) | 0.303208 | 0.276852 | 0.151604 / 0.138426 | 0.013685 / 0.011352 |
| c5 | yaw difference p95 <= (rad) | 0.137846 | 0.045928 | 0.068923 / 0.022964 | 0.007537 / 0.002627 |
| c6 | size relative difference p95 <= | 0.013746 | 0.009072 | 0.006873 / 0.004536 | 0.001084 / 0.000607 |
| c7 | velocity difference p95 <= (m/s) | 0.155036 | 0.092404 | 0.077518 / 0.046202 | 0.010316 / 0.003842 |
| c8 | label agreement >= | 0.994000 | 0.991940 | 0.998031 / 0.995970 | 1.000000 / 0.998675 |
| c9 | frame 0: unmatched objects on each side <= | 1 | 1 | 0 / 0 (frame 0 recall and precision 1.000000 on both bags) | 0 / 0 |
| c10a | worst output index recall >= | 0.967214 | 0.956522 | 0.983607 / 0.978261 | 1.000000 / 1.000000 |
| c10b | worst output index precision >= | 0.964286 | 0.925926 | 0.982143 / 0.962963 | 1.000000 / 1.000000 |

**Which term sets each rate-type threshold (VERIFIED, from the frozen floors).** The factor 2 does not bind everywhere. The fixed loss allowance `L_rate` = 0.006 alone sets **c1, c2 and c8 on bag 019** (`F x (1 - H)` is 0.0023, 0.0023 and 0.0039, all below 0.006) and **c1 on bag 090** (0.0057, just below 0.006): there the half-precision spread could change by a factor of two without moving the threshold, and the gate is a fixed loss of 0.6 %. The factor 2 sets **c2 (0.0142) and c8 (0.0081) on bag 090** and all four worst-index thresholds (c10). The difference-type thresholds c3 to c7 are `2 x H` on both bags. A reader who takes "twice the half-precision spread" as the rule for every line is wrong for those four; this is why section 12 question 1 names `rate_loss_floor`, not the factor, as the lever.

In plain words (every line is a statement about **TT accurate, lossless pass, run 1, against B32**):

* **c1, c2.** At most about 0.6 % of B32's boxes (>= 0.2) may have no partner within 0.5 m in TT, and at most 0.6 % of TT's boxes none in B32 (bag 090 precision: 1.4 %, because the fp16 engine itself loses 0.7 % there). 0.6 % is 5 objects of 862 on bag 019.
* **c3.** The p95 of the score differences of matched boxes is at most twice the fp16 engine's (0.064 on bag 019, 0.039 on bag 090).
* **c4.** The p95 of the BEV centre differences is at most 0.30 / 0.28 m (the matching radius is 0.5 m, so this cannot exceed it).
* **c5, c6, c7.** Heading, box size and velocity are the three things a centre match cannot see; a wrong yaw convention, swapped length and width or a velocity axis error would pass c1 and c2 untouched. Their p95 may be at most twice the fp16 engine's.
* **c8.** The label of matched boxes agrees in at least 99.4 % (019) and 99.2 % (090) of the pairs (TRUCK stands for four classes and UNKNOWN for two: a flip inside a group is invisible).
* **c9.** In output 0, where the BEV history is empty, at most one box of B32 is without a partner in TT and at most one box of TT without a partner in B32: the per-frame numerics alone, with no recurrence to blame.
* **c10.** No single output of the 15 may fall below the worst-index limits (96.7 % recall / 96.4 % precision on bag 019; 95.7 % / 92.6 % on bag 090): the recurrent history makes every output depend on the one before, so one bad output would show here.

### 3.4 Stand-in controls on real data (VERIFIED, `test_phase3d_report.py`, TT-blind: the real `compare.json` of the floors, renamed to the roles of a TT session)

| Stand-in for the TT lossless run | Bag 019 | Bag 090 |
| --- | --- | --- |
| R (fp32 CPU reference) | c1 to c10 all PASS | all PASS |
| B16 (the fp16 engine) | all PASS (by construction: it is the reference spread; the margin factor leaves room) | all PASS |
| R on JPEG q95 pixels | c1 to c4, c8 to c10 PASS; **c5, c6, c7 FAIL** | c1, c2, c4, c9, c10 PASS; **c3, c5 to c8 FAIL** |
| R on JPEG q90 pixels | c1, c2, c3, c5, c6, c7, c10 FAIL | c1, c3, c5 to c8 FAIL |
| the patched TensorRT node with the stock timing (the reference time 0.5 s late) | every criterion FAIL | nine of ten FAIL |
| B32 played at real time that lost its second key frame (floors 1.5) | c1, c2, c3, c5, c6, c7, c10 FAIL | all PASS (that cell lost no set) |

So the criteria can pass and can fail on real data, they separate a half-precision implementation from one that is further away (a JPEG-degraded input moves yaw, size and velocity beyond twice the fp16 spread), and a reference-time error or a lost set is seen at once.

### 3.5 What would count as a surprise (written before any TT result)

* **Expected (INFERENCE):** the accurate profile (fp32 weights, HiFi4) lands between "R against B32" (fp32 class: recall 1.000, centre p95 0.014 / 0.011 m) and "B16 against B32" (centre p95 0.152 / 0.138 m): all of c1 to c10 PASS, and the fp32-class tier (printed, not gated) is met or nearly met.
* **A PASS with a margin close to zero on several criteria** would say the accurate profile behaves like a half-precision engine, not like an fp32 one: a finding, not a failure.
* **A surprise:** (i) a TT value outside the thresholds on yaw, size or velocity while recall and precision pass (a convention error rather than numerics); (ii) a frame-0 FAIL (c9) with the later outputs fine; (iii) a TT repeat that is not bit-equal (section 6); (iv) c1 failing on one bag and passing on the other by more than the resolution; (v) a lost set or a first callback above 500 ms; (vi) bag 090 with the stock timing **not** refused (the server's capacity check differs from what the lanes measured); (vii) a contract-check FAIL of the accurate profile; (viii) the fast profile failing the contract check on C3 only (decision O16: expected possible, continues, reported).

### 3.6 Published priors (NAMED, not used)

The vendor card (REPORTED, `bevformer-design.md` 10.3): `accurate`, PandaSet 019, 3 frames: recall 0.983, precision 1.000, max score difference 0.049; `fast`: 0.952, 0.971, 0.156. These are measured against the card's fp32 reference with the card's own rule on 3 frames; they are not comparable to this page's quantities, and **no threshold reads them**. What follows from naming them: **if the chip reproduced the accurate prior on our quantity, c1 would fail on bag 019** (0.983 below 0.994). That would be a result about the chip, not an error of the criterion, and the criterion is not widened for it before the data. The lead may widen the policy (the factor or `L_rate`) before the freeze, with this sentence in view; after the first TT output no number moves (section 7).

## 4. The criteria (frozen: `CRIT` block and FROZEN LOGIC block of `phase3d_report.py`)

Both bags are gated; the exit verdict is the worst of every criterion on both bags and of k, **FAIL > INCOMPLETE > UNDETERMINED > PASS**; a gated cell that is missing from the manifest makes the verdict INCOMPLETE at best and **never hides a FAIL that exists**. A report is a **FAIL** the moment one gated criterion FAILs; PASS needs every gated criterion PASS.

| # | Criterion | Applies to | Pass | Justification |
| --- | --- | --- | --- | --- |
| a1 | output period p99 (receive times of `bboxes.jsonl`; nearest rank, with 14 periods p99 is the maximum) | **both** accurate JPEG runs of the bag (a missing `tt_jpeg_2` is INCOMPLETE) | <= **750.105 ms** = 1.5 x the 500.07 ms input period (decision L10; CenterPoint and BEVDet precedent). The strict 1.2 x reading (600.084 ms) is REPORTED | set before any TT output, on the owner's statement that the TT path cannot be as fast as TensorRT on an RTX 5090 (not post hoc). TT-blind: 7 of 8 TensorRT real-time cells are within 750.1 ms (floors 5), the one above is a run that lost a set |
| a2 | no client failure: 0 lines `detection failed:`, `no reply within`, `-> Down`, `probation request failed`, `bevformer tt: stream restart`, `warm-up failed`, `stream:` (counter jump), `N implausible box(es) left out` | every accurate TT run (4 per bag) | 0 | the node has no diagnostics, the log is the record; a failed request can desynchronise the BEV history. The WARN `the front camera stamp went backwards` is not gated (it is in `unexplained`) |
| a3 | outputs B32 publishes and TT does not (A-only) | both JPEG runs | **0: a lost set always counts, no first-output excuse** (decided now, section 5) | the output set is the 15 front-camera stamps of B32; a lost set also fails a1 (the gap is a period of about 1000 ms): one event, two criteria, as in 3c |
| a4 | mean output rate (receive times) | both JPEG runs | >= 1.9 Hz (95 % of the 2 Hz input) | 3c form; independent of any baseline run because the gating B32 cell is played at rate 0.5 |
| b | format identity with the stock node's messages: message type; `header.frame_id` LIDAR_TOP; stamp = the front stamp (15 of 15 paired with B32's, none missing or extra; non-decreasing); offered QoS reliable / volatile / keep last 1 (equal to B32's); `existence_probability` 0 on every object; `has_twist` false; every published label in {CAR, TRUCK, BICYCLE, MOTORCYCLE, PEDESTRIAN, UNKNOWN}; the node's published topics = the stock node's plus only the four `debug/tt` topics; field population and value sets as the tool's strict check; **one tolerated difference**: `twist populated` of matched pairs <= B32's own share of boxes with all three linear velocity components (vx, vy, vz) below 0.5 mm/s + 0.05 | all four accurate runs against B32 | identical except the tolerated one | `bevformer-design.md` 3.2, 10.5 b. The TT reply rounds velocity to 1 mm/s (REPORTED, design 3.3), so TT publishes a zero twist where the stock node publishes a tiny one: the share is 2.1 % (019) and 10.1 % (090) of all B32 boxes (VERIFIED; all boxes, because the check runs on every matched pair, section 1.4 (e)), + 5 points. Any other difference fails. A TT list that lacks a rare label is not a format difference (c1 to c8 see it) |
| p | input parity: the node's parity dump (its stock host path and the request it sent) for every frame of the lossless runs | `tt_lossless_1`, `_2` | 15 dumps indexed 0 to 14 whose front stamps are B32's output stamps and `ref_time` = the front stamp (2e-6 s); the request carries the node's numbers (intrinsics, sensor2lidar, ego pose: 1e-6 relative; the dynamics in the can_bus slots: 1e-4), one stream id, never `reset`; the node's processed `can_bus` (1e-4), `use_prev_bev` (equal) and the sum of the 96 `lidar2img` entries (1e-6) equal the **independent PyTorch reference's inputs** of the same frame; 2 float image tensors of 67,829,760 bytes | the limits are those of the design draft 10.5 (written before any session). **Limit of the check:** the real TT server does not echo what it derived from the request, so this proves the node's inputs and the request, not the server's own arithmetic on them; `lidar2img` is compared as a checksum, not element by element |
| c0 | instrument sanity: R against B32 | baselines | recall and precision >= 0.99 | an anomalous baseline makes the cell **UNDETERMINED**, not FAIL: when c0 is UNDETERMINED, b and c1 to c10 (everything that reads B32) are UNDETERMINED too, so a FAIL can come only from criteria that do not read B32 (a1 to a4, p, d, e) |
| c1 to c10 | the agreement of the lossless pass with B32: recall; precision; score p95; centre p95; yaw p95; size p95; velocity p95; label agreement; frame 0 alone; worst output index | `tt_lossless_1` | the thresholds of section 3.3 | the margin policy of section 3.2 |
| d | GPU hidden: replay container without `/dev/nvidia*`, `CUDA_VISIBLE_DEVICES` set and empty, no CUDA error line, no compute pid of the container among the host samples (INCOMPLETE when the container's pids were never seen or more than 10 % of the sampler lines are not parseable); and the TT server containers (docker inspect shows no NVIDIA device or request, no compute pid of theirs in the host samples) | **every TT run of both profiles and every pass**, the accurate server container always, the fast one when the fast profile ran | PASS | the module is GPU-free whatever the profile; a session with a fake server has no server container to check |
| e | run completeness and non-degeneracy: every accurate run `ok` (**a node that dies after its ready line is a failed run, recorded `bad_result`, never retried: decision O11, and e FAILs**), no `failed` block, no dead process, **15** outputs, the TT node logged `bevformer tt: ready`, no duplicate stamp; the comparisons TT/B32, R/B32, B16/B32 paired ALL 15 outputs; B32's median objects per frame >= 2 (else UNDETERMINED) | the four accurate runs, the baselines | PASS | 3b REVISION 2 (a failed run read PASS once); a TT list empty on a baseline with boxes scores recall 0 and FAILs c1 |
| k | contract check of the **accurate** profile (the first client of the real server): 0 FAIL of all checks; a non-chip server kind is labelled | session | 0 FAIL | the lead's list. The fast profile's contract check is reported; a C3-only failure of it continues the fast run (decision O16) and is reported |

**What is not a criterion but a CONDITION.** The report checks the pre-registered settings of the session (`settings.json`: rates 0.2 and 1.0, PNG level 1, JPEG quality 95, score threshold 0.1; `contract/deadline_decision.json`: the constants of the deadline rule including the **cap 700 ms**, and that the deadline used equals what the rule gives for the real idle p99 and PNG round trip; every gated run's `matrix_cell.json`: profile accurate, pass, format, `front_stamp`, rate, parity dump, deadline). A departure, or any `[numeric]` deviation line of the matrix other than the pre-registered `--jpeg-cap-ms 700`, changes the headline to `<verdict> (NOT UNDER PRE-REGISTERED CONDITIONS: ...)` and the PLAN wording to "not applicable"; it never changes a status.

**Reported, never gated (section 6):** the fast profile; the TT repeat; TT against R and B16; the JPEG effect on TT; the stock-timing cells; per-request debug topics; localisation of any late output; the common displacement of frames; host load; the strict 1.2 x reading of a1; the fp32-class tier; band >= 0.1, strict >= 0.2 and 1.0 m readings; the TT callback and round trip.

## 5. The rate criteria, lost sets, the deadline rule, decision O1

**a1 and a4 are the rate criteria of the 2 Hz pass.** There is no 10 Hz criterion (design 8.1). The limit 750.105 ms is the lead's decision L10 (1.5 x the nominal input period 500.07 ms), made before any TT output.

**Lost sets: counted as in 3c, with NO first-output excuse (decided now, before any TT data).** The CenterPoint revision excused the first two outputs (a3'): a loss whose mechanism was traced (a queue overflow while the node waited for the first transform) and that was relaxed after the result. Here: (i) the data do not justify an excuse. The only TT-blind start-up loss is the stock TensorRT node's: at the real-time rate it loses the second key frame because its **first callback** (host pre-processing about 300 ms and the first TensorRT call) is longer than the 500 ms period (`bevformer-baseline.md` 7.3: 14 outputs instead of 15 in 12 of 12 fp32 runs and 2 of 8 fp16 runs of the first baseline set; floors 5: the first callback was above 500 ms in 7 of the 8 loaded fp32 cells). That cause belongs to the stock first call; the patched node warms the server up with its own request before the bag starts, so the first TT callback is expected to be an ordinary one (INFERENCE: not measured; the stub rehearsal lost no set, which says nothing about the chip). (ii) An excuse for the first outputs would hide exactly the cold-start behaviour a deployment has to live with: a first TT callback above the period **is** a failure to keep the rate. (iii) The BEVDet TT session with the same client and warm-up had no lost set (REPORTED, section 1.3). **The cost, stated:** if the first TT callback is longer than the period, the second key frame is lost and a1 and a3 both FAIL on that one event. The report prints which index was lost and whether it is the second key frame (the "start-up pattern"), with the node's debug values, so that a post-hoc decision, if the owner wants one, has the facts; such a decision would be a revision **beside** the pre-registered verdict, never a replacement (the BEVDet a1' precedent).

**The deadline rule** (`phase3d_matrix.sh`, `bevformer-matrix.md` 1.2; the constants are `CRIT`, and the matrix should read them with `phase3d_report.py --print-crit`). Decided **once per profile from that profile's contract check, before any replay**:

* **JPEG pass:** `tt.request_timeout_ms` = **450 ms** (start value: the period 500.1 ms minus about 50 ms of host work) while 1.5 x the idle round-trip p99 (30 JPEG q95 requests) is within it, i.e. while the idle p99 is at most 300 ms; above that it is raised in steps of 50 ms to 1.5 x p99 rounded up (p99 310 gives 500, 400 gives 600), **never above the cap 700 ms (decision O1)**; an idle p99 above 466 ms makes the cap bind (`cap_binds`: the 1.5 x margin is not reachable).
* **Lossless pass:** 3000 ms or 4 x the PNG level 1 round trip rounded up to 500 ms, whichever is larger.
* **The O1 consequence for the criteria.** The cap 700 ms exists so that L10's 750 ms output-period budget is reachable: a request that takes 500 to 700 ms completes inside its deadline instead of being refused, and its output period is `500 + (d_k - d_(k-1))`, which stays within 750.105 ms while a request is at most 250 ms slower than the one before it. A request beyond its deadline loses its set (a3 and a1 fail, and the client's drain guard can cost the next set too: REPORTED, `bevdet-criteria.md` 5). **Consequence:** with a raised deadline a slow request becomes a late output instead of a lost set, so a1 (not a3) is where a slow chip shows; and when the cap binds, a PASS of a1 needs that no request is slower than 250 ms above its predecessor. The report prints `jpeg_output_period_budget_reachable` (1.5 x the idle p99 <= 700 ms) next to the decision. The decision file's `cap_binds` is a record, not a deviation.
* A fixed deadline (`--jpeg-timeout-ms`) switches the rule off and is a `[numeric]` deviation. **The matrix now defaults to the pre-registered cap** (`D_JPEG_CAP=700` in `phase3d_matrix.sh`, decision O1; VERIFIED by reading the file in this task), so a default session writes no cap deviation; an explicit `--jpeg-cap-ms 450` (the older rule) writes `--jpeg-cap-ms 450 instead of 700` and is a `[numeric]` deviation that makes the headline `NOT UNDER PRE-REGISTERED CONDITIONS` (VERIFIED by the self-test). The tool's exemption of the line `--jpeg-cap-ms 700 instead of 450` (the pre-registered cap, written by a matrix copy whose default was still 450, as in the rehearsal session) is kept so that such a session is not marked as a departure; with the current matrix it is never triggered. It lives in the FROZEN LOGIC block as `EXPECTED_NUMERIC_DEVIATIONS`.

## 6. Reported, never gated

* **The fast profile** (one run per pass and bag, decision O4): its rows are printed in the comparison table with the same columns as the accurate row. Its own TT-blind floor is "B16 against B32" as a **lower bound** (INFERENCE: bf16 keeps fewer mantissa bits than fp16, so a bf16 spread can be larger); the report prints the accurate thresholds applied to the fast run as a reading, never as a verdict.
* **TT repeatability.** A TT repeat spread is unknown TT-blind (every TensorRT repeat floor is exactly zero); a device run need not be bit-reproducible (INFERENCE). Pre-registered: **a non-zero TT repeat spread is a reported finding.** If the two lossless runs differ: (1) the verdict uses run 1 (fixed now, before data); (2) the report evaluates the same ten criteria on run 2 (a shadow evaluation) and lists every criterion whose status would differ (`REPEAT DISAGREES`) in the headline and in `unexplained`; (3) a pass by run 1 with a fail by run 2 (or the reverse) is to be read as **inconclusive within the TT repeat spread**, never as an unqualified PASS; (4) no threshold, floor or margin is changed by a repeat spread; (5) the values of both runs and their bit equality (frames equal of 15, for the lossless and for the JPEG repeat) are printed.
* **TT against R and against B16**, **the JPEG effect on TT** (TT JPEG against TT lossless, against B32 and against R on JPEG pixels, next to the TT-blind floor "R on JPEG q95 against R"), **the stock-timing cells** (`tt_now_jpeg_1`: bag 090 is **expected** to be refused for 14 of 15 sets by the server's capacity check, HTTP 400: the report counts the `request rejected by the server: client_4xx` and `calibration not supported` lines; a finding about the TT server, not a failure of the module).
* **The per-request debug topics** (`encode_ms`, `roundtrip_ms`, `server_total_ms`, `request_bytes`), the **localisation of any late output or lost set** (decision L12): for every output whose period exceeds the a1 limit, its debug values against the run's typical ones, the stage with the largest excess (node encode, inside the server, transfer and client) or "outside the node's request chain (TF wait, executor, publish) or in the input", and the offset between the server's access-log time and the node's receive time against that run's typical offset (it is not a constant: O15). The server's log marks the response, not the arrival (O9); CPU scheduling finer than 2 s is not recorded (O8).
* **Host load** per run (mean 1-minute load average; a run at or above 5 is "loaded").
* **The comparison table (the PLAN's Phase 3 exit: TT versus TensorRT per module).** One table per bag: rows **TT accurate** and **TT fast** (lossless pass), columns **B32** (the gating baseline), **B16** (the fp16 TensorRT engine) and **R** (the PyTorch fp32 reference, "not TensorRT"), each cell recall / precision and the centre difference p95; below it the full detail row per pair (score, yaw, size, velocity, label agreement, frame 0, worst index, strict and 1.0 m readings, frames paired), and the TT-blind rows "R vs B32" and "B16 vs B32" for context.
* **The speed table.** Per bag: output period (median, p95, p99, max), the release latency (output received minus the last image of its set: the same measure on both sides; it contains the ApproximateTime hold-back of about one period), first and later callbacks, device or server time, with the host regime. **TT:** the node's request chain = encode + round trip from the debug topics, a **lower bound** of the callback (the TT node logs no callback time); server time = `server_total_ms`. **TensorRT:** the callback (TF lookup to the end of the decode) and the `TRT Engine` line from the node logs of the pinned cells, per cell and pooled by engine and host regime (the numbers of floors section 5: fp32 idle 189.3 ms later-callback median, loaded 295.4 ms; fp16 169.9 and 265.1 ms). The two callbacks are **not the same measure**, and the TensorRT cells ran on a shared host: **read the TensorRT row of the same host regime**, and say the load with every number.

## 7. The fingerprint mechanism (what is frozen and how it is checked)

`phase3d_report.py --crit-hash` computes **three** sha256 prefixes (16 hex characters): the **CRIT block** (the text from the line `CRIT = {` to the first `}` at the end of a line: the numbers); the **FROZEN LOGIC block** (every line between the two marker comments: the roles, the pair list, **the frozen floors, the baseline pins**, the readers, the threshold formulas, the criteria, the exit rule, the headline wording); and a **runtime digest** of what is IN FORCE when the tool runs (CRIT, the frozen constants and the source of the frozen functions as bound in the module: a redefinition after the END marker leaves the two text hashes unchanged and changes this one).

* CRIT fingerprint: `344f26d69517e02c`
* FROZEN LOGIC fingerprint: `9340e7dbbb631a58`
* runtime digest: `ccfafc9946d2fc0b`

(The values before the review amendments, kept as the record and written here without the phrase the tool reads: CRIT 31da33139b54f720, FROZEN LOGIC f43d8359ceb7fa88, runtime digest db4d2823e46abcb5. They are history, not in force; section 11.1 lists what changed.)

**The tool refuses to print a verdict (exit 3, no `report.md`, no `report.json`) when its own fingerprints differ from the constants `PREREGISTERED_*_SHA16` written in it, or from the three lines above in this page, or when this page cannot be read.** It refuses with exit 4 when any of the 100 pinned baseline run files (appendix A) is missing or differs from its sha256. **The verdict is computed by the tool from the session's files; it is never typed.** `--crit-hash` exits 3 on any difference. The tests tamper with copies (a number, a formula, a sign, a frozen floor, a baseline pin, the gated cells, the headline wording, a runtime override after the END marker, a document with other fingerprints) and require the refusal; a change outside the two blocks (the renderer, the self-test, the revision count) changes neither text hash.

**What the fingerprint is and is not.** The pre-registered values live in the file they protect, so they stop an accident, not a later edit made on purpose (the 3c critique, m6). Three further witnesses close that gap: this page carries the three values and the tool reads them from here; the lead commits the files of `phase3d_report.py --print-files` (and the matrix's chain with them, section 12) and tags the commit `p3d-freeze`; the preflight prints `git diff --stat p3d-freeze` and the report prints the commit and the dirty state of the criteria files (an `[INTEGRITY: ...]` note in the headline, never a status).

**Revision rule.** Nothing in either block changes after the first TT BEVFormer output exists. A change is a NEW revision line in the header of `phase3d_report.py` with its date and reason; the old values stay in a comment; the fingerprints are re-recorded in the tool and in this page; the freeze is re-tagged; the report prints the revision count. This page is a DRAFT until the lead freezes it: until then the author may change both blocks (and the fingerprints with them).

## 8. What a PASS means, and honest limits (read before any number is quoted)

> **A PASS means** that, on 15 outputs of two PandaSet scenes (019 and 090), the accurate TT BEVFormer profile agrees with the stock node's fp32 TensorRT engine of the **reconstructed** ONNX (card rule, 0.5 m, band >= 0.2, both at score threshold 0.1) no worse than twice the distance of the fp16 TensorRT engine of the same ONNX, on recall, precision, score, centre, yaw, size, velocity, label, frame 0 and the worst output index; that the output period p99 of the 2 Hz JPEG pass is within 1.5 x the input period and no set was lost; that the messages are the stock node's; that the node's inputs are the reference's; that no GPU was used; and that the contract check passed against the real server.
> **A PASS does not mean** that TT reproduces the fp32 engine (the fp32-class tier is printed and is a tighter statement); that the reconstructed ONNX is Autoware's file (it is not proven to be); that the JPEG q95 transport is harmless (its agreement is reported, not gated; even R loses 0.4 to 0.6 % of the boxes at 0.5 m to it and, as a stand-in for TT, fails the yaw, size and velocity criteria); that the fast profile passes; that detection quality is good (no labels were used); or that the result holds on other scenes, another day, a loaded host or another chip temperature.
> **A FAIL means** that at least one pre-registered criterion was missed under the conditions of the manifest. With a numeric deviation or a departure from the conditions neither verdict is under the pre-registered conditions.

**Honest limits.**

* **Two bags, 15 outputs each, about 860 and 700 boxes >= 0.2 in B32.** Per bag, not pooled; the half-precision spread differs by a factor of 3 between the bags on some quantities. One session, one repeat per accurate pass, one run per fast pass.
* **The gate is relative to a proxy (half precision), not to the chip's numerics.** The factor 2 is a choice. The false-FAIL and false-PASS rates of the criteria on a correct chip are **not known**: a chip whose arithmetic moves the recall by 0.007 (a few boxes near the 0.2 score edge) misses c1 and c2 on bag 019 although it is correct; a chip that loses 0.5 % passes. A recall or precision FAIL smaller than 0.006 in size is inconclusive pending a second scene, not a defect.
* **B32 is the reconstructed ONNX** (decision L1), engine files never rebuilt; **R is the TT package's own reference** and is not independent of the TT code: it is an instrument, a column and the input-parity reference, not a judge.
* **Class flips inside TRUCK (four network classes) and UNKNOWN (two) are invisible** in the published messages; **the reply rounds** score to 4 decimals, centre and size to 1 mm and velocity to 1 mm/s, which criterion b tolerates in `twist populated` only.
* **The input parity does not read the server's own arithmetic** (p, above); the node's host path is compared with the reference's inputs, not with the TensorRT node's (the TensorRT cells have no dump).
* **The first callback.** The first TT callback is the one place a cold start can show (section 5); the pre-registration counts it.
* **The timing rows are not a benchmark.** The host (32 logical CPUs) is shared; the TensorRT cells ran at host loads from 1.6 to 18.4 (floors 3); the TT session is gated on a load of at most 3.0 by the matrix. The speed table prints loads next to every row.
* **The deadline.** The JPEG pass runs at the decided deadline; a request beyond it is a lost set. The idle p99 that decides the deadline is nearly a maximum of 30 requests.
* **A stand-in is not a chip.** The rehearsal with the stub model proves the harness and the tool's plumbing (the report was produced for it and is coherent, section 11), not any number.

## 9. The session: what the tool reads, and the lead's decisions

The report tool reads the session layout of `docs/phase3/bevformer-matrix.md` section 6 and **needs nothing the layout lacks**: `manifest.json` (the runs: id, cell, role, profile, status, attempt, dir; the first completed attempt of an id is the run; `fake_server`, `deviations`, `runs_discarded`), `settings.json`, `contract/deadline_decision.json`, `contract/<profile>/contract.json`, `server/<profile>/container_devices.json` and `gpu_apps_server.txt`, and per run `replay/<seq>__<role>/`: `bboxes.jsonl`, `images.jsonl`, `debug.jsonl`, `replay_meta.json`, `matrix_cell.json`, `node_log_at_end_of_play.txt`, `node_info.txt`, `env_check.txt`, `gpu_apps_host.txt`, `loadavg.txt`, `server_access.log`, `parity/`, `replay_bag/`. The matrix writes no `compare/` directory and no verdict; the tool's own stage `phase3d_report.py compare --session S` runs `bevformer_compare.sh` once per bag (an Autoware container **without GPU**, no chip; the pairs are `phase3d_report.py --pairs`) and writes `S/compare/<cell>/compare.json`; the report stage reads it.

* **Baselines** are read from where they are (`--logs-root`, default `$TTAW_HOME/logs/phase3d`): `trt_front/p<bag>_fs_fp32_r1` (B32), `p<bag>_fs_fp16_r1` (B16), `p<bag>_now_fp32_r3` (the stock-timing cell), `trt_front/p<bag>_fs_*` (the speed table), `ref_front/<bag>/lossless` and `jpeg_q95` (R). **Their files are pinned by sha256 (appendix A) and verified before every report.**
* **O4:** the fast set is one run per pass and bag (no repeat); the accurate set has two runs per pass and bag. **O11:** a node that dies after its ready line is a failed run (`bad_result`), never retried; e FAILs. **O16:** a C3-only failure of the contract check on the fast profile continues the fast run (reported); on the accurate profile it stops the session (k is then not PASS and the cells are INCOMPLETE). **O1:** the JPEG deadline cap is 700 ms (section 5).
* **Deviations.** `deviations.txt` lines with the prefix `[numeric] ` make the headline `<verdict> (NOT UNDER PRE-REGISTERED CONDITIONS: ...)`, except the pre-registered `--jpeg-cap-ms 700`. A run that is not the first completed attempt of its id is listed in `unexplained` and never enters a verdict.

## 10. Commands

```
source scripts/env.sh                                                       # once per shell: the real rootless Docker (never the podman shim)
python3 -I scripts/autoware/phase3d_report.py --crit-hash                   # the three fingerprints now / pre-registered / in this page (exit 3 if any differs)
python3 -I scripts/autoware/phase3d_report.py --verify-baselines            # the 100 pinned baseline files (exit 4 if any differs)
python3 -I scripts/autoware/phase3d_report.py --selftest                    # 126 checks on synthetic data (no ROS, no docker, no chip)
python3 scripts/autoware/test_phase3d_report.py                             # 33 tests: tamper copies, 33 mutations (sub-tests of one), NaN handling, real compare.json, the command line, vocabulary (about 2 minutes)
python3 -I scripts/autoware/phase3d_report.py compare --session $TTAW_HOME/logs/phase3d/<session>        # docker without GPU, no chip: S/compare/<cell>/compare.json
python3 -I scripts/autoware/phase3d_report.py --session $TTAW_HOME/logs/phase3d/<session>               # report.md and report.json in the session (the verdict is computed here, never typed)
python3 -I scripts/autoware/phase3d_report.py --pairs | --print-crit | --print-files | --print-baseline-pins
```

Run the report from the checkout (or export `TTAW_P3D_REPO=<checkout>` when running from a frozen copy: this page must be readable for the fingerprint check). The compare and report stages need no chip and no GPU and are run **after** `ttserve.sh stop bevformer <profile>`.

## 11. What was verified chip-free (this task)

All chip-free (no TT server, no `tt-smi`, port 20000 untouched; the owner's containers only read by name with `docker ps -a`). VERIFIED:

* **Self-test:** `phase3d_report.py --selftest`: 127 checks, 0 failed (every criterion pass and fail, a value exactly on every threshold, NaN in every statistic, the input parity with NaN, a GPU device in a stock-timing run, the INCOMPLETE and UNDETERMINED paths, the thresholds against hand-computed numbers, the margin policy numbers, the deadline rule, a missing or failing gated cell, the numeric-deviation headline, the localisation of a late output, the baseline pins, the fingerprint tamper checks).
* **Tests:** `test_phase3d_report.py`: 33 tests pass; one of them runs **33 mutations** as sub-tests (a wrong factor, floor, limit, sign or rule in a copy of the frozen block, each caught by a behavioural check of the self-test with the fingerprint check switched off; the draft said 24, its list held 23, a miscount; ten were added after the reviews: an exclusive `>=` or `<=`, an exclusive worst-index or frame 0 limit, a NaN dropped by `max()`, `pct`, `rel` or the ref_time test, and criterion d skipping the stock-timing runs), the refusals (tampered tool, tampered document, a missing or differing baseline file) and the real `compare.json` controls of section 3.4.
* **The rehearsal session** `p3d_rehearsal1` (the stub model; `phase3d_report.py compare` and the report run on it, output in `$TTAW_HOME/tmp/p3d/criteria/rehearsal/`): both bags parse; 14 of 14 runs are found; the report is coherent: the input parity PASSes (the node's host path against R's inputs: 1.5e-5 can_bus, 9.6e-8 lidar2img), a1, a2, a3, a4, c0, d, e PASS, **b and most of c1 to c10 FAIL as they must** (the stub's boxes are synthetic: no z, no velocity; c4, c7 and c8 pass by accident on bag 090), the stock-timing cell of bag 090 shows 14 `request rejected by the server: client_4xx` lines and 1 output (the capacity refusal the lanes predicted), the headline carries `NOT UNDER PRE-REGISTERED CONDITIONS` (test hooks, a deadline decision with the old cap 450) and `REHEARSAL, NOT A TT RESULT`. **The verdict of that run is meaningless**; the point is that the layout parses and nothing crashes. **Re-run after the review amendments** (output in `$TTAW_HOME/tmp/p3d/criteria-fix/rehearsal/`): `phase3d_report.py compare` (Docker, no GPU) and the report exit 0, the 100 pins verify, the three fingerprints are printed `unchanged`, and every criterion of both bags has the same status and value as in the first run (VERIFIED by comparing the two `report.json` files: 0 differences; the stub has no NaN and no value on a threshold, so the amendments change nothing here).
* **Not done:** a run against a real TT output (none exists); a read by the lead (two critics have read the draft, section 11.1); the real `ttserve.sh`; a check that the real TT reply rounds velocity to 1 mm/s (design 3.3, REPORTED); the freeze, the tag and the pins regeneration (the lead's).

### 11.1 Amendments after the two critic reviews (before the freeze; nothing was frozen, run on the chip or committed)

Two critics read the draft: one for the statistics and the logic of the criteria, one for the report code and its tests. Every finding was re-checked against the files and the data; the outcome of each is below. **No TT output was seen or used for any change** (none exists; the rehearsal session is a stub model and its numbers decided nothing). The only data read beyond the TT-blind baselines were the stub rehearsal's report files (to see that nothing regressed); no change was derived from them. No number of `CRIT`, no floor and no threshold changed: the 20 thresholds of section 3.3 are the same (the self-test still checks them against hand-computed values).

| finding (critic) | severity | outcome | what was checked and what changed |
| --- | --- | --- | --- |
| statistics C1: the matrix default is no longer 450 | minor | fixed (page) | VERIFIED: `D_JPEG_CAP=700` in `phase3d_matrix.sh`. Section 4 and section 12 request 1 now say so; the tool's exemption of the line `--jpeg-cap-ms 700 instead of 450` is kept for older matrix copies and a new self-test check shows that `--jpeg-cap-ms 450 instead of 700` is a `[numeric]` deviation |
| statistics C2: the slow-box share should use the band >= 0.2 | minor | disputed | VERIFIED in `compare_detections.py`: `twist populated` runs on every primary-matched pair (1547 of 1548 and 1509 of 1512 in the floors' comparison), not on the band (862 and 700). The share over all B32 boxes (2.1 % and 10.1 %) is the right base; the band share (2.1 % and 9.6 %) would be the wrong one. The page (1.4 e, section 4) and the `slow_share` docstring now say this |
| statistics C3: on bag 019 c1, c2, c8 are set by `L_rate` alone | minor | fixed (page) | VERIFIED and extended: `L_rate` also sets c1 on bag 090 (0.0057 against 0.006). Section 3.3 now has a paragraph "which term sets each rate-type threshold"; section 12 question 1 names all four |
| statistics C4: `L_idx` is slightly less than one object on bag 090 | nit | fixed (page) | the wording is now "about one object (0.017 to 0.021)"; VERIFIED that `L_idx` binds on none of the four worst-index thresholds. The `CRIT` comment (about one object of the 47 to 57) was left as it is |
| statistics C5: the doc's 10.1 % counts all boxes | nit | fixed (page) | the 10.1 % is correct for the base the check uses (see C2); the page now states the base and the counts (33 of 1548, 152 of 1512) |
| report code C1: `>=` to `>` and `<=` to `<` survive the self-test | minor | fixed | VERIFIED: both survived the draft's self-test (99 checks, 0 failing). New checks put a value exactly on every threshold (c1 to c10, both bags) and 1e-9 beyond it; five mutations (the two signs, the two worst-index limits, the frame 0 limit) are in the test file and are caught |
| report code C2: a NaN size dimension is dropped by `max()` | minor | fixed | VERIFIED: with NaN in `height_rel` c6 was PASS. `metrics()` now returns NaN (c6 FAIL); the self-test puts NaN in each of the three dimensions; mutation added |
| report code C3: `pct()` on a list with NaN returns a wrong rank | minor | fixed | VERIFIED: `sorted()` leaves the NaN in place. `pct()` returns NaN when the input holds one (a1 then FAILs); equal to `compare_detections.pct` on every input without NaN (the existing test still checks it); self-test checks and mutation added |
| report code C4: `slow_share` reads vz as well | nit | fixed (wording; the code was right) | `twist populated` of `compare_detections.py` is `any(lin)` over x, y and z, so reading all three is the faithful rule; vz and the angular velocity are 0 on every B32 box (VERIFIED), so the numbers do not change. The page and one `CRIT` comment said "both" and now say "all three linear components" |
| report code C5: NaN coverage is thin | minor | fixed | the self-test now covers NaN in the precision, score, centre, yaw, size (each dimension), velocity and label agreement statistics, in a receive time and in the input parity |
| report code C6: no GPU test for a stock-timing run | minor | fixed | two self-test checks (a GPU device node, a compute pid) on `tt_now_jpeg_1`; mutation added (criterion d skipping the stock roles) |
| found while re-checking report code C2 and C3 (in neither report) | minor | fixed | the input parity had the same hole: `max(worst, rel(a, b))` and `abs(ref_time - stamp) > tolerance` let a NaN in a parity dump pass. `rel()` now returns infinity for NaN and the ref_time test is written as `not (... <= tolerance)`; three self-test checks and two mutations added |
| the draft's count of mutations | nit | corrected | the page and the test docstring said 24; the list held 23. It holds 33 now |

Changes inside the frozen blocks (so the fingerprints were re-recorded in the tool, in this page and in the header; the values before are in section 7): `pct`, `metrics`, `rel`, `parity_check`, the `slow_share` docstring and one `CRIT` comment. Changes outside the blocks: the self-test (+21 checks), the test file (+10 mutations), the header text of the tool, this page. Everything else in the tool is as drafted.

## 12. Open questions for the lead, and requests to the harness fixer

**Open questions (the lead decides before the freeze; none is answered by data):**

1. **The margin factor 2 and the rate loss floor 0.006** (section 3.2) are choices. With the card's published accurate prior in view (section 3.6) c1 would fail on bag 019 if the chip reproduced 0.983 on our quantity. Widen before the freeze (the lever that matters for c1, c2 and c8 on bag 019 and c1 on bag 090 is `rate_loss_floor`: 0.02 would admit the card's 0.983; the factor alone does not move them, because the floor dominates there, section 3.3) or keep and accept that a FAIL there is a finding.
2. **The gate's basis** is the half-precision spread (B16 against B32). An alternative basis is the JPEG q95 spread of R (0.994 / 0.996 recall): numerically close for recall, tighter for centre, yaw, size and velocity (a JPEG-degraded stand-in fails c5 to c7 now). Keep B16.
3. **No first-output excuse** (section 5): the FAIL of a1 and a3 on one start-up loss is the pre-registered consequence. The owner may prefer the CenterPoint a3' form; that must be decided before the first TT output.
4. **Fast profile in the exit verdict:** not included (decision L7). The fast server evidence is required for d only when the fast profile ran.
5. **Gating the TT repeat** (bit equality) was not done: there is no TT-blind basis (3c's c10 was an expectation without one and became a finding).
6. **The real TT reply may not round velocity to 1 mm/s** the way design 3.3 says; if it does not, criterion b's twist allowance is generous (2.1 % and 10.1 % + 5 points) and harmless.

**Requests to the harness fixer (not done by this task, which owns three files):**

1. **`D_JPEG_CAP` must be 700** (decision O1): **already satisfied** (`D_JPEG_CAP=700`, line 131 of `phase3d_matrix.sh` when this page was amended; VERIFIED by reading it). Nothing to do, except that a harness that wants to stay in step could read the value from `phase3d_report.py --print-crit` (`jpeg_timeout_cap_ms=700`). The tool keeps treating the line `--jpeg-cap-ms 700 instead of 450` as the pre-registered condition (for sessions recorded by an older matrix copy) and flags a decision file whose cap constant is not 700.
2. **`CHAIN_FILES` and the pins:** add the files of `phase3d_report.py --print-files` (the report, its tests, `compare_bevformer.py`, `compare_detections.py`, `bevformer_compare.sh`, `bevformer_floors.py`, `bevformer_jpeg_sensitivity.py`; the document is commit-checked) and regenerate `phase3d_pins.sh`; fill `PIN_BASELINE_DB3` with the `replay_bag_0.db3` entries of appendix A (the report verifies all 100 files itself).
3. **The preflight** should run `phase3d_report.py --crit-hash` (exit 0) and `--selftest` and `--verify-baselines`, as 3c's `doc_hashes` did.
4. **A `report` stage:** `phase3d_report.py compare --session S`, then `phase3d_report.py --session S`, after the servers are stopped; the matrix runs scripts from a frozen copy, so it must export `TTAW_P3D_REPO=<checkout>`.
5. **`ttserve.sh` and the replay scripts need no change for this page.** The layout lacks nothing the tool needs.

**Status of these requests after the freeze-preparation task (wave 4, 2026-11-23; written by that task, outside the two fingerprinted blocks):** request 1 was already satisfied. Request 2 is **done**: `CHAIN_FILES` of `phase3d_matrix.sh` now holds the report side (32 files in all) and `phase3d_pins.sh` is regenerated, `PIN_BASELINE_DB3` holds the six `replay_bag_0.db3` rows of appendix A (a test compares them with this page). Request 3 is **done**: the preflight runs `--crit-hash` (rows `crit_hash`), `--verify-baselines` (row `baselines`), the self-test and the 33 tests, and compares the `D_*` constants of the matrix with `--print-crit` (row `crit_consts`). Request 4 is **not done on purpose**: there is no `report` stage in the matrix; `phase3d_report.py compare --session S` and `phase3d_report.py --session S` are run by hand from the committed checkout after the session (`bevformer-matrix.md` section 14.6), which is also where `TTAW_P3D_REPO` is right by default. One consistency edit in `test_phase3d_report.py` (outside the fingerprints): `REPO` now honours `TTAW_P3D_REPO`, because the matrix's preflight runs the tests from the frozen copy of `scripts/`, which has no `docs/`; the default (no variable) is the old behaviour.

## Appendix A. The pinned baseline files (sha256; `BASELINE_PINS`, verified before every report)

Paths are relative to `$TTAW_HOME/logs/phase3d` (outside git). B32 = `p<bag>_fs_fp32_r1`, B16 = `p<bag>_fs_fp16_r1`, the stock-timing cell = `p<bag>_now_fp32_r3`, the speed cells = `p<bag>_fs_fp32_r2..r5`, `fs_fp16_r2..r3`, `fs_fp32_rt1..rt2`, `fs_fp16_rt1..rt2`, R = `ref_front/<bag>/lossless`, `jpeg_q95`.

| file (relative to `$TTAW_HOME/logs/phase3d`) | sha256 |
| --- | --- |
| `ref_front/019/jpeg_q95/detections_run.json` | `27b8a1d6b1c21745a3c368526ed939ff044ed2f149ac7aaa72dfa5c0b3814de0` |
| `ref_front/019/lossless/detections_run.json` | `f6715f54b73d1c5a7f6121afc1ec96f3e7381c4d87f9690cde8e2adfeeeae2f8` |
| `ref_front/019/lossless/ref_run_info.json` | `46afd90d0038a50549d9072c739f8182446b4a77f39744a947a34822a2a1f2b6` |
| `ref_front/090/jpeg_q95/detections_run.json` | `4221283f53eb864228746b85c2f4ba6f001b1e7d99cdf58e7e50374a76a7ba3e` |
| `ref_front/090/lossless/detections_run.json` | `69f292227095a7006b538752a4175e98a04d7072e52ca7bb9ca32f0f3d35c886` |
| `ref_front/090/lossless/ref_run_info.json` | `1c3ef0beb5a92599b0791848d08acc0524404053d8a983c516384330e07dfee1` |
| `trt_front/p019_fs_fp16_r1/bboxes.jsonl` | `c0e5d59ca0bb2fa854e7c01f5eab38a3ab294e5ff827b94dc723f154f0f4524f` |
| `trt_front/p019_fs_fp16_r1/loadavg.txt` | `ecbee20829539ccd1a6f9e90c8dcc7d8edfaf20fc2a4b15301e6952afa97b0a3` |
| `trt_front/p019_fs_fp16_r1/node.log` | `ece19443f05455d0522a7aaab0d44939a86e734a999faad2a1d3750ee0faa612` |
| `trt_front/p019_fs_fp16_r1/node_info.txt` | `57b29530b58f814a53cf2d30c90190f99ec39b3a7542f6d4be10ccaa865de169` |
| `trt_front/p019_fs_fp16_r1/replay_bag/metadata.yaml` | `e311b6637e2a6ac23104ea16d00fbe910dc39498cdf36c7e947806719fdb39d7` |
| `trt_front/p019_fs_fp16_r1/replay_bag/replay_bag_0.db3` | `8ce03a313a8bf95ca5add5464752c73a447266d540727e690ad6e2cee79408bd` |
| `trt_front/p019_fs_fp16_r1/run_meta.json` | `8bf17fe7f18722a0a71ef25adea5acd1d916a21a27610041592a6f606c159d5b` |
| `trt_front/p019_fs_fp16_r2/bboxes.jsonl` | `f1227b86824f251b02bf5b90f208ae2e4f5c07c6866448846a1d6a26bec83a4b` |
| `trt_front/p019_fs_fp16_r2/loadavg.txt` | `d6fe8fb2b887f137bc9cd231fa6567b84ffbf91110b7237aba3cbdcb6d5c7683` |
| `trt_front/p019_fs_fp16_r2/node.log` | `2ed210cefc8e80456f0467fa09a0ad9dee2661714239fff597ea64346a07a83b` |
| `trt_front/p019_fs_fp16_r3/bboxes.jsonl` | `87a0449d9885a02948652d5d561bb3d36e07d6a00f60ea7e0a773dee380d35bc` |
| `trt_front/p019_fs_fp16_r3/loadavg.txt` | `a898b18570a83c736e5f673a1e3625e5bcdc811affc266e56930f091bedf767f` |
| `trt_front/p019_fs_fp16_r3/node.log` | `80ec3d097ee03802b434c81eea882414d50ad9e7c0044e4527db693958c77509` |
| `trt_front/p019_fs_fp16_rt1/bboxes.jsonl` | `14fbb47a850c96966787b4406c4ec2a0fc60a641349da493915524545b1ed48f` |
| `trt_front/p019_fs_fp16_rt1/loadavg.txt` | `5902939bf2f1d8b68553d9c45283fc26818dfc203c533330d8ca5cda4b65cdc1` |
| `trt_front/p019_fs_fp16_rt1/node.log` | `84115d673285d7daa20824b44029153ef6970a8849b133829677b84ef6ecc1b5` |
| `trt_front/p019_fs_fp16_rt2/bboxes.jsonl` | `9d2979107313cf2dce7d8e686ee056cb616feb8458d8a476229347604b634630` |
| `trt_front/p019_fs_fp16_rt2/loadavg.txt` | `74182012f224467557e43b722e86973347a911cd8eef8e2bc7166593d8ebf481` |
| `trt_front/p019_fs_fp16_rt2/node.log` | `7857983bfe960a25dae2d4baae19e14817f4817fe1f2f356b4febaeca122eefa` |
| `trt_front/p019_fs_fp32_r1/bboxes.jsonl` | `171601d6f0eabc929a95ee2157ff98a4eb2ac0221d13ea6376198745b5dac7fa` |
| `trt_front/p019_fs_fp32_r1/loadavg.txt` | `b4c901508ba09a5ef1bfb0349a86d6304a38834f1b9eb324f8668a6c2a9feb1b` |
| `trt_front/p019_fs_fp32_r1/node.log` | `3a6d6fda82a6f974cda4c00dbea67edd4f9b00107027ca7ee3da85d3ebc38230` |
| `trt_front/p019_fs_fp32_r1/node_info.txt` | `57b29530b58f814a53cf2d30c90190f99ec39b3a7542f6d4be10ccaa865de169` |
| `trt_front/p019_fs_fp32_r1/replay_bag/metadata.yaml` | `ba7d4fc1c0adc6aec2e57f7066c42f414d6dae48231e49b674e0974980c69b14` |
| `trt_front/p019_fs_fp32_r1/replay_bag/replay_bag_0.db3` | `4a117131088c9b266abd1b778fb7af4ed71d980e6f007a171cbe9dbc55340271` |
| `trt_front/p019_fs_fp32_r1/run_meta.json` | `247563cc7969c15a0b08f797959fc9750f1092b82b963866da98bf2442c08729` |
| `trt_front/p019_fs_fp32_r2/bboxes.jsonl` | `3dfcac498c180cf22cc1ddc1ee0ae32bc33eb854d9691d89a94500a1241ca1f0` |
| `trt_front/p019_fs_fp32_r2/loadavg.txt` | `913b5289103b6ec603ab17e82e7af169d84a5b6c39b325e21463d5abb6710f9b` |
| `trt_front/p019_fs_fp32_r2/node.log` | `e3703af1789283be085e9e7ed7538827ad958a0913e0f93f3105b4a9e2933436` |
| `trt_front/p019_fs_fp32_r3/bboxes.jsonl` | `b45170036b3132d912950b5b5f5de9f1686d7fe8493bee684d21e44ae97e1cc1` |
| `trt_front/p019_fs_fp32_r3/loadavg.txt` | `a89e3f73156d035151aa4494cad51e04e7d8da525bf1aa5aeb38ded747f9e872` |
| `trt_front/p019_fs_fp32_r3/node.log` | `a6c6a149f6bcd69ffe93d02d62bd46f3bb9d068f3d3a4affbdf7be22dfd410e2` |
| `trt_front/p019_fs_fp32_r4/bboxes.jsonl` | `1af7763f32b04695494128d87b7c4545e5a311b11bf623254d4948d4349d0ef5` |
| `trt_front/p019_fs_fp32_r4/loadavg.txt` | `1349bcd8d076ab31ec3a5ddd855730235d0df162af827299635e4bb5f8d5e987` |
| `trt_front/p019_fs_fp32_r4/node.log` | `48643a1311a4a6248f3e0c6e8cfc3fc13c751c78a10e050c9f47ecf2efc86e8d` |
| `trt_front/p019_fs_fp32_r5/bboxes.jsonl` | `7941966327b338bc37ad8a85224b06e2696ff8ce96d5beb8c0355ac3d1b4c562` |
| `trt_front/p019_fs_fp32_r5/loadavg.txt` | `1fdc77e4a9bef3d070b11e2fad33529054d1309edda717119b04c004b3a349af` |
| `trt_front/p019_fs_fp32_r5/node.log` | `f2646e8d8556174eae62be5cb82370ea14515b1e0808cd52c26981d882e78aff` |
| `trt_front/p019_fs_fp32_rt1/bboxes.jsonl` | `45252acb4feddb85856bce0d6e8b90a1ec7ea4f8bec7a71e08e1be5a64f4d84c` |
| `trt_front/p019_fs_fp32_rt1/loadavg.txt` | `7351106b86b4a8dec2bfd470855c9682e42223c5a88de6226d884e1cb5cb8cbe` |
| `trt_front/p019_fs_fp32_rt1/node.log` | `68209273044a103b134672ac38f9b5fd92f28f18de67915deb8e6287f0412b06` |
| `trt_front/p019_fs_fp32_rt2/bboxes.jsonl` | `3dc83514c7a806fc217c45e65db864ed81f8a15f0823299c045d6329b3911b57` |
| `trt_front/p019_fs_fp32_rt2/loadavg.txt` | `7ac06ddd4d25ff64b1eda951be59e9a7ea02568275a057bf12c32e5865d2fee2` |
| `trt_front/p019_fs_fp32_rt2/node.log` | `db678a9824263e03bf5469cee03d5a6eaddb280543c95a9b798524c8bcbf2868` |
| `trt_front/p019_now_fp32_r3/bboxes.jsonl` | `cee9ba5ae9697ef0f3edeef04dfd202c55616ac05e9301eee34de910799c2e91` |
| `trt_front/p019_now_fp32_r3/replay_bag/metadata.yaml` | `b83ab95ebda21204742e8b0e131101017c079fae1b0f66392c761be335d88853` |
| `trt_front/p019_now_fp32_r3/replay_bag/replay_bag_0.db3` | `b042b590d42bc0bc8105faee3f8ee58c47069c54c17c2bfd0b80f862be111877` |
| `trt_front/p090_fs_fp16_r1/bboxes.jsonl` | `490572affd2e9926153c4664ce6c3c552fef4f7687810ec7474c7b5b65b85f9d` |
| `trt_front/p090_fs_fp16_r1/loadavg.txt` | `568e19bf95bec3a70476dc9cfe27c1d4b002dfa448b3a5ffec131704d9399488` |
| `trt_front/p090_fs_fp16_r1/node.log` | `f8feb5c9c6f099f5a269230244563733cadf854cc2c797ee1f0a813d2d5c80d0` |
| `trt_front/p090_fs_fp16_r1/node_info.txt` | `57b29530b58f814a53cf2d30c90190f99ec39b3a7542f6d4be10ccaa865de169` |
| `trt_front/p090_fs_fp16_r1/replay_bag/metadata.yaml` | `29c66c6e225f4593333366bca1bb5977b95daabf7a4f3a364f9b9365f9f94bcf` |
| `trt_front/p090_fs_fp16_r1/replay_bag/replay_bag_0.db3` | `6b34d8a426f075f35d3641bd5e32a055c213078f52659fc27d659c602cbf1e1b` |
| `trt_front/p090_fs_fp16_r1/run_meta.json` | `8bf17fe7f18722a0a71ef25adea5acd1d916a21a27610041592a6f606c159d5b` |
| `trt_front/p090_fs_fp16_r2/bboxes.jsonl` | `5f6a1e83ab621538f6778ec33570b687f23272d93c4cf298076eb4cb173f0154` |
| `trt_front/p090_fs_fp16_r2/loadavg.txt` | `b35496f5987e182fd713e9422d870bc64bce5b6729cc2365a5e2b8a8133b1c06` |
| `trt_front/p090_fs_fp16_r2/node.log` | `fc546503f7aec98e9087995c090b31e8dcda726bdffafc3a42bec0e093d63c00` |
| `trt_front/p090_fs_fp16_r3/bboxes.jsonl` | `31e4ed91fddc05c905387f0e1c65e4196abfabe83160688bab4de4bab366e708` |
| `trt_front/p090_fs_fp16_r3/loadavg.txt` | `c1b9901ce68b758b235c99c6cc50762708afbac2535104c09c55d304dd5a3fa2` |
| `trt_front/p090_fs_fp16_r3/node.log` | `3dd2c691881215119f6b37fd880a9f01943a9d31de90c33fe120436fb29e89bd` |
| `trt_front/p090_fs_fp16_rt1/bboxes.jsonl` | `829fa03f283297c18db95befb21b5e6a0d1df74c7e13cac64ff25243f3df4b15` |
| `trt_front/p090_fs_fp16_rt1/loadavg.txt` | `770e86c6be4fe3a20306738f9121a5397e27c267d5c060c15bb7595243cc24de` |
| `trt_front/p090_fs_fp16_rt1/node.log` | `f697065e00d30505188351b0636ca370dcafada5ce7c3a81152a30ee87aee5f7` |
| `trt_front/p090_fs_fp16_rt2/bboxes.jsonl` | `d77efdf5b89d5ae419ff49d5647b1a0634d444341ef61aeeabb7ca4daa441b13` |
| `trt_front/p090_fs_fp16_rt2/loadavg.txt` | `e6447f6604b270688d6c983546bf2a2ddd42882ef64e10cb00b3e5c2763ab899` |
| `trt_front/p090_fs_fp16_rt2/node.log` | `3c0a8451462d06ef4cbffd72d199fe3ac3e265d347d3f0cb66a533c7c41abcbf` |
| `trt_front/p090_fs_fp32_r1/bboxes.jsonl` | `eea78278d39b5725b12f6452796ba957979dd477d4f85a278efb3f6881caa732` |
| `trt_front/p090_fs_fp32_r1/loadavg.txt` | `feb9927c851362314990fe61547a32e735d67734ea61a13abb5df24c184dd37b` |
| `trt_front/p090_fs_fp32_r1/node.log` | `1afd88517f3775908b4364cbef75b18609932d50f0c8185fb17213566ca366e8` |
| `trt_front/p090_fs_fp32_r1/node_info.txt` | `57b29530b58f814a53cf2d30c90190f99ec39b3a7542f6d4be10ccaa865de169` |
| `trt_front/p090_fs_fp32_r1/replay_bag/metadata.yaml` | `0a7ab0091aade4b8e1e1d2f25069f5022fcd49f51b53ecf1241cfec71808aefc` |
| `trt_front/p090_fs_fp32_r1/replay_bag/replay_bag_0.db3` | `cf254c374e9d91ca6e29688125bca84d913667c367aef0003c83564e7f459a66` |
| `trt_front/p090_fs_fp32_r1/run_meta.json` | `247563cc7969c15a0b08f797959fc9750f1092b82b963866da98bf2442c08729` |
| `trt_front/p090_fs_fp32_r2/bboxes.jsonl` | `4521cb161fece3afd46b9d857d5ed16ab3e63e6f996bbedc5d948e1635495f7e` |
| `trt_front/p090_fs_fp32_r2/loadavg.txt` | `225832d18e04d4ed98ac906e73556d39ec7adac5b2c251f66ac65b9c5f0f194b` |
| `trt_front/p090_fs_fp32_r2/node.log` | `d4c4262ae090929807f3467185c0bfce0cdcb0b4c7a177a633ba791ede10fabd` |
| `trt_front/p090_fs_fp32_r3/bboxes.jsonl` | `fd0be37520dbb119549330826785f21ab7f4db287a95092fb2f4ebdf7e799bcd` |
| `trt_front/p090_fs_fp32_r3/loadavg.txt` | `c4dd47e145b37589d843c3b5625df06dc2cdecf12a0ee57527e588750d005202` |
| `trt_front/p090_fs_fp32_r3/node.log` | `e5e9016cd3aaad57f2e06f8c48ff0a996ef771931950bbb1aecffb41f92e5fda` |
| `trt_front/p090_fs_fp32_r4/bboxes.jsonl` | `6434a662fe3d5a8e8e9d4b06bfe1014ba87a40e620dfde83c868d3ecb0940072` |
| `trt_front/p090_fs_fp32_r4/loadavg.txt` | `272514e8da88edf6fec6a67e588871e40c9363fab41b1008f3ecbe042d534577` |
| `trt_front/p090_fs_fp32_r4/node.log` | `eed26aff83bcc3cf1cf33f32be0997f017fe7e3777089267311e88f50b8f22bf` |
| `trt_front/p090_fs_fp32_r5/bboxes.jsonl` | `f3274a88d928d4c31b8a4b4c2062f059cde8221711bd02c59f456456ac43604a` |
| `trt_front/p090_fs_fp32_r5/loadavg.txt` | `488d01c716d56d383a277a897eaf1a48aa4a676c4332237b81f5f0520bad618b` |
| `trt_front/p090_fs_fp32_r5/node.log` | `a9f37b10a81cd59e8f6395e327ff57d81aa73644ab61cedeff46294effae84ae` |
| `trt_front/p090_fs_fp32_rt1/bboxes.jsonl` | `9826d50fb3b1219b5d1ce1b6112b463b9a8820d1fb388058c8829c54940f9f60` |
| `trt_front/p090_fs_fp32_rt1/loadavg.txt` | `eeecfc35fabe8a32f443c138645895dab5f02642c3dee35ee6f01d7ddc088f32` |
| `trt_front/p090_fs_fp32_rt1/node.log` | `9a6ff5c0b31615422f23469c6df3eb4544d1ebab12bbabbf6b82b2aa66da63d5` |
| `trt_front/p090_fs_fp32_rt2/bboxes.jsonl` | `dacd0c1f1f65735481597dab13e81726841da6d6b404e41d0fe950b8ed7a439a` |
| `trt_front/p090_fs_fp32_rt2/loadavg.txt` | `3f5c5fcd04c87ecfe3464266e0b902b2f6331477c7b38528d6532bcf6f913972` |
| `trt_front/p090_fs_fp32_rt2/node.log` | `baf03bbbffe847609c11b88720330f5b7fa4b5cd68861d28dfb9f6d653e32f4c` |
| `trt_front/p090_now_fp32_r3/bboxes.jsonl` | `9fbc2443482268bd422bf56c3bc9cf66b302450f574dbde98f0c41058d85f79b` |
| `trt_front/p090_now_fp32_r3/replay_bag/metadata.yaml` | `67cf7a827a5dd2b8e94b7bf72c6e0e15848c3c8c1b1637e8185e766061588717` |
| `trt_front/p090_now_fp32_r3/replay_bag/replay_bag_0.db3` | `61909cd575feb7443901a9c1f0bc87a6dca890a25ffe5bc96a74062f27cf6b6a` |
