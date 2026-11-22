# Phase 3d: BEVFormer on Tenstorrent versus TensorRT, measurement session `p3d_w1` (results)

Written 2026-11-23 by the lead (the main Claude Code session). Session `p3d_w1`: 2026-11-23 01:54 to 02:19 KST (16:54:06 to 17:19:35 UTC), exclusive use of the
chip for **25.5 minutes**. The pre-registration is `bevformer-criteria.md` (REVISION 1, commit `eaae2f6`, tag `p3d-freeze`; written before any TT BEVFormer output
existed, from numbers measured without one). The report tool is `scripts/autoware/phase3d_report.py`; its output for this session is
`$TTAW_HOME/logs/phase3d/p3d_w1/report.md` and `report.json` (outside git). Tags: **VERIFIED** = seen in command output, **REPORTED** = read in a document,
**INFERENCE** = derived, not measured.

## 1. Result in one paragraph

**The pre-registered verdict is PASS** (all criteria a1 to a4, b, p, c0 to c10, d, e of both gated scenes, and the contract criterion k). The accurate TT profile
(fp32 weights, HiFi4) reproduces the fp32 TensorRT engine of the *reconstructed* ONNX with recall and precision 1.0000 / 1.0000 on PandaSet 019 and
0.9986 / 0.9986 on 090 (card rule, 0.5 m, band >= 0.2), and it runs in real time with an output period p99 of 507 to 517 ms against a limit of 750.105 ms, no
lost or late output, 15 of 15 outputs in every run, and the RTX 5090 hidden in every TT run. **The independent re-derivation** (three agents, own code, no import of the
report tools) reproduces every number: 0 substantive deviations in 692 numbers of `report.json`, 252 table cells of `report.md` and 4,276 numbers of the raw
`compare.json` files; every difference is a 6-decimal rounding artifact (section 7). **What the PASS does not say** is in section 8 and must be read with
it: the TT accurate profile is *not* fp32-class (its differences to the fp32 engine are 4 to 15 times those of the PyTorch fp32 reference), on size and
velocity it is further from the fp32 engine than the fp16 TensorRT engine is, and the PASS needs a margin factor of 1.67 where the pre-registration chose 2.

## 2. What was run

| item | value |
| --- | --- |
| command (the exact one of `bevformer-matrix.md` 14.3) | `phase3d_matrix.sh --session p3d_w1 --stop-viz --stop-dp-server --restart-dp-server --load-wait 300 all` (the only deviations: `--load-wait 300` and the stops of the owner's stacks, recorded) |
| runs | 14, all `ok` at attempt 1, nothing discarded: accurate profile 8 gated (per scene: 2 lossless PNG at 0.2x, 2 JPEG q95 at 1.0x) plus 2 stock-timing cells (`ref_time_source=now`, JPEG); fast profile 4 (per scene: 1 lossless, 1 JPEG) |
| servers | `tt-model-bevformer-p150-accurate` booted in 58.0 s, profile verified (`BEVFORMER_PRECISION=HiFi4+fp32+l1acc:w=fp32`); `-fast` booted in 37.1 s; both stopped with `ttserve.sh stop` (exit 0) |
| contract check | accurate 71 checks, 0 FAIL, 0 WARN (server kind chip); fast 71 checks, 0 FAIL, 0 WARN |
| deadline rule (decision O1) | JPEG request deadline 450 ms (idle p99 187.9 ms accurate, 158.2 ms fast; the cap of 700 ms was not needed), lossless 3000 ms |
| host | AMD Ryzen 9 7950X, mean 1-minute load of the TT runs 0.1 to 1.0 |
| inputs | the `--track bevformer` bags of PandaSet 019 and 090 (15 key frames each, front-stamp reference time on both backends, decisions L3, L5) |
| baselines | B32 = reconstructed ONNX as fp32 TensorRT engine (gating); B16 = the same ONNX as fp16 engine; R = the TT package's PyTorch fp32 CPU reference (**NOT TensorRT**). The ONNX is a **reconstruction**; Autoware's own `bevformer_small.onnx` is unobtainable (dead link, upstream issue #13038, PR #13659) |

## 3. The verdict per criterion (accurate profile, both scenes)

| criterion | what | 019 | 090 | limit |
| --- | --- | --- | --- | --- |
| a1 | output period p99, both JPEG runs (ms) | 511.3, 507.2 | 510.5, 516.6 | <= 750.105 (1.5 x 500.07; the strict 1.2 x reading, 600.1, is also met) |
| a2 | client failure lines | 0 | 0 | 0 |
| a3 | outputs B32 has and TT lacks | 0, 0 | 0, 0 | 0 (no first-output excuse, decision L15) |
| a4 | mean output rate (Hz) | 2.0048, 2.0054 | 2.0031, 2.0034 | >= 1.9 |
| b | message format (type, frame_id, stamps, QoS, labels, only the debug/tt topics added) | PASS | PASS | |
| p | input parity of the request against the node's own numbers and the reference | PASS | PASS | |
| c0 | R against B32 (sanity) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | >= 0.99 |
| c1, c2 | recall, precision of TT against B32 | 1.0000, 1.0000 | 0.9986, 0.9986 | >= 0.9940 / 0.9940 (019); >= 0.9940 / 0.9858 (090) |
| c3 | score difference p95 | 0.0166 | 0.0136 | <= 0.0637 / 0.0389 |
| c4 | centre difference p95 (m) | 0.0797 | 0.0687 | <= 0.3032 / 0.2769 |
| c5 | yaw difference p95 (rad) | 0.0550 | 0.0201 | <= 0.1378 / 0.0459 |
| c6 | size difference p95 | 0.0104 | 0.0076 | <= 0.0137 / 0.0091 |
| c7 | velocity difference p95 (m/s) | 0.0804 | 0.0591 | <= 0.1550 / 0.0924 |
| c8 | label agreement | 1.0000 | 0.9980 | >= 0.9940 / 0.9919 |
| c9 | frame 0 unmatched objects (B32 side, TT side) | 0, 0 | 0, 0 | <= 1 each |
| c10 | worst output index recall / precision | 1.0000 / 1.0000 | 0.9787 / 0.9787 | >= 0.9672 / 0.9643 (019); >= 0.9565 / 0.9259 (090) |
| d | GPU hidden in every TT run and server container | PASS (7 runs) | PASS (7 runs) | |
| e | completeness: 15 outputs, ready line, no dead node, all comparisons paired | PASS | PASS | |
| k | contract check of the accurate profile | PASS (71, 0 FAIL, 0 WARN) | | 0 FAIL |

**Headroom** (value divided by limit; VERIFIED by the accuracy lane with its own code): 019: score 26 %, centre 26 %, yaw 40 %, velocity 52 %, size **76 %**;
090: score 35 %, centre 25 %, yaw 44 %, velocity 64 %, size **84 %**. Size is the tightest criterion on both scenes. The rate-type losses are 0 of the allowed
0.006 on 019 and 0.0014 on 090 (recall), 0.0014 of 0.0142 (precision) and 0.0020 of 0.0081 (label agreement).

## 4. The comparison table asked for by the Phase 3 exit condition (TT against TensorRT; lossless pass; recall / precision, card rule, 0.5 m, band >= 0.2; centre difference p95)

| scene | row | against B32 (TensorRT fp32, gating) | against B16 (TensorRT fp16) | against R (PyTorch, **not TensorRT**) |
| --- | --- | --- | --- | --- |
| 019 | TT accurate | 1.0000 / 1.0000; 0.0797 m | 1.0000 / 1.0000; 0.1738 m | 1.0000 / 1.0000; 0.0766 m |
| 019 | TT fast (bf16 class, reported) | 0.9907 / 0.9916; 0.2441 m | 0.9860 / 0.9856; 0.2718 m | 0.9907 / 0.9928; 0.2496 m |
| 019 | (TT-blind context) R vs B32; B16 vs B32 | 1.0000 / 1.0000; 0.0137 m | 0.9988 / 0.9988; 0.1516 m | R vs B16 0.9988 / 0.9988; 0.1476 m |
| 090 | TT accurate | 0.9986 / 0.9986; 0.0687 m | 0.9929 / 0.9986; 0.1578 m | 1.0000 / 1.0000; 0.0687 m |
| 090 | TT fast (reported) | 0.9957 / 0.9943; 0.1786 m | 0.9929 / 0.9957; 0.2431 m | 0.9957 / 0.9943; 0.1796 m |
| 090 | (TT-blind context) R vs B32; B16 vs B32 | 1.0000 / 1.0000; 0.0114 m | 0.9971 / 0.9929; 0.1384 m | R vs B16 0.9915 / 0.9972; 0.1406 m |

The fast profile read against the accurate profile's thresholds (reported only, decision L7): 019 fails c1, c2, c5, c6, c7, c10; 090 fails c3, c5, c6, c7, c8
(VERIFIED by the accuracy lane). Its contract check passed.

## 5. Speed (TT against TensorRT; **the two callback numbers are not the same measure**)

| scene | TT accurate, JPEG, real time (2 runs) | TT fast, JPEG (1 run) | TensorRT fp32, idle host (callback; engine) | TensorRT fp16, idle host |
| --- | --- | --- | --- | --- |
| 019 | request chain (encode + round trip) later median 203.3 / 198.7 ms, first 209.0 / 205.9; server later median 188.7 / 186.4 ms | chain 173.4 ms, server 159.9 ms | later callbacks median 187.7 ms, p99 201.5; engine 45.8 ms; first callback 352.9 ms | loaded host only (270.7 ms), no idle cell |
| 090 | chain 197.8 / 198.1 ms, first 200.0 / 202.4; server 185.2 / 184.0 ms | chain 167.5 ms, server 153.6 ms | median 190.4 ms, p99 202.9; engine 46.1 ms; first 351.2 ms | median 169.9 ms, p99 185.7; engine 25.0 ms |

* **What each number is.** The TT row is the node's own encode time plus the HTTP round trip from the debug topics; it is a *lower bound* of the node's callback
  (the node's TF lookups, image copies, reply parsing and publishing are not in it, and no TT callback is logged). The TensorRT row is the callback from the node
  log (TF lookup to the end of the decode). The "server time" of TT includes about 51 ms of JPEG decoding inside the server; the TensorRT "engine" is the
  `TRT Engine` line only. The only like-for-like comparison is the real-time idle cells of scene 090, where TT is about +1 to +11 ms (INFERENCE from two TensorRT cells
  per engine). **Fair reading: the TT path is about as fast as the stock TensorRT node on the RTX 5090 in callback terms, not faster; on the engine alone the GPU
  is far faster (46 ms against 185 ms).** The TensorRT callback is dominated by host-side pre-processing (about 121 ms idle), which the TT server also does.
* The TensorRT rows ran on a shared host: "idle" means a mean 1-minute load below 5 (their load was 1.6 to 2.5, the TT runs' 0.1 to 1.0). On the loaded host the
  TensorRT fp32 callback is 294 to 296 ms, and both loaded real-time fp32 cells of scene 019 lost key frame 2 (14 outputs); the TT runs never saw load.
* **The cold first request** after a server boot costs 526 ms (accurate) and 494 ms (fast) (REPORTED, `contract.json`), above the 450 ms deadline; the node's warm-up
  request, sent before the replay starts, keeps it out of the measurement. A server restarted after the warm-up would lose the first sets (the pre-registration has no first-output excuse).
* The four accurate lossless runs (0.2x) have chains of 474 to 537 ms and periods of about 2,500 ms; they are accuracy and parity runs, not rate runs.

## 6. Reported, not gated

* **TT repeat: bit-identical.** Lossless run 2 against run 1 and JPEG run 2 against run 1: 15 of 15 frames equal on both scenes, from every recorded field and from the serialized bag
  messages (VERIFIED, own code). The test is not vacuous (lossless against JPEG and against fast: 0 of 15 equal). The repeat floor is zero, so "two runs" add no variance
  information: the effective sample is one deterministic computation on 2 x 15 outputs.
* **JPEG q95 on TT** (the deployment candidate): TT JPEG against B32 recall / precision 0.9907 / 0.9928 (019), 0.9929 / 0.9914 (090); against the lossless TT run 0.9917 / 0.9928 and
  0.9943 / 0.9943. The pre-registered stand-in control says JPEG-degraded input fails c5 to c7 (R on JPEG q95), so the JPEG agreement is not gated (decision L8).
* **Stock timing (`ref_time_source=now`, the stock node's default).** Scene 019: 15 outputs, agreement with the TensorRT stock-timing cell 0.9895 / 0.9918. **Scene 090: 1 output of 15; 14 requests
  refused by the server with HTTP 400** ("calibration not supported: a camera sees 6150 BEV queries", up to 6,199, above the server's static capacity of 6,144; the
  node logs 14 refused requests and 5 "detection failed" errors). This is the finding of decision L3 about the TT server, reproduced on the chip: with the stock reference time the TT BEVFormer server refuses the
  scene that the TensorRT node handles. It is why the gated cells use `front_stamp` on both backends.
* **Late and lost outputs: none.** Each JPEG run made 16 POST /predict (1 warm-up + 15), 15 outputs, no lost set, no late output; the server access log offsets agree with the node's debug topics within 1 ms.
* **Host pressure:** the 10 Hz CPU pressure record of every run shows a CPU stall of 0.1 to 0.2 % of the time (avg10 0.00).

## 7. Independent verification (3 agents, read-only, no chip, own code)

* **Accuracy lane:** own CDR decoder for the serialized bag messages (equal to `bboxes.jsonl` in every field of 10 runs per scene), own card-rule matching, own thresholds. 692 numbers of
  `report.json` (373 identical, 319 equal to my unrounded value rounded to 6 decimals), 252 cells of `report.md` (0 mismatches), 4,276 numbers of `compare.json` (0 substantive differences). All 100
  pinned baseline files verified by sha256. The criteria's negative controls (R on JPEG q95, stock timing, a lost-set run) reproduce. The TT accurate output is **not** bit-equal to B32, B16, R or the
  stock-timing run anywhere (0 byte-identical messages, 0 bit-equal objects; every TT coordinate is exactly float32(k / 1000) and every score float32(k / 10000), the rounding of the TT reply), so the PASS is not a copy of a baseline.
* **Speed lane:** about 1,300 comparisons; a1, a3 and a4 equal to full precision. Five last-digit differences, all rounding (3 engine medians off by 0.1 ms: the report rounds twice; 2 pooled load figures: the report averages rounded loads). A third
  recorder (the rosbag2 storage times) gives the same periods within 4.8 ms.
* **Integrity audit:** the right container and profile for every run, the frozen measurement chain, no GPU use, fingerprints and thresholds equal to the committed document. Nothing showed the PASS to be vacuous or leaky.

## 8. What the PASS does not say (read before quoting it)

1. **The TT accurate profile is not fp32-class.** Ratio of its difference to B32 over the difference of R to B32: score 3.6 / 4.0, centre 5.8 / 6.0, yaw 7.3 / 7.6, size 9.6 / 12.5, velocity 7.8 / 15.4
   (019 / 090). TT is as far from R as from B32 (centre p95 0.0766 and 0.0687 m). The pre-registration's expectation 3.5 ("fp32-class tier is met or nearly met") did not come true; the PASS is the half-precision margin, not an fp32 match.
2. **On size and velocity TT accurate is further from B32 than the fp16 TensorRT engine is:** TT over B16 spread 1.52 / 1.67 (size) and 1.04 / 1.28 (velocity). **The PASS needs a margin factor of at least 1.67** (size p95 on scene 090, factor 1.52 on 019);
   at factor 1.5 size fails on 090, at factor 1 (no worse than fp16) size and velocity fail on both scenes. The pre-registered factor 2 (decision L13) is a choice, not a derivation.
3. **"Accurate" means fp32 weights and HiFi4 accumulation, not necessarily fp32 activations** (INFERENCE from the package source: the precision string sets no activation dtype; the dataclass default is bf16). This fits TT sitting at fp16-like distances from B32.
4. **The card rule is weak at the 0.2 score edge.** A B32 box counts as recalled if any TT box of the same label lies within 0.5 m, even with a score below 0.2: TT has 847 band boxes against B32's 862 on 019, yet recall and precision are exactly 1.0000
   (19 of the 862 recalled boxes are matched to a TT box scored below 0.2; B32 scores 0.2001 to 0.2152). The strict reading (both sides >= 0.2, reported only) gives TT against B32 0.9780 / 0.9953 (019); for comparison B16 against B32 gives 0.9814 / 0.9837 and R against B32 0.9942 / 1.0000. On 090 TT gives 0.9871 / 0.9857 against B16's 0.9843 / 0.9815. On 090 the recall and precision hinge on one object 8 mm outside the radius.
5. **Scope:** two scenes, 15 outputs each (700 and 862 band boxes, one object is 0.0014 or 0.0012), one chip, one day, one session; the baseline is the patched node with `front_stamp` timing, not the stock node; B32 is a reconstructed ONNX, not Autoware's file;
   the margins are the lead's choices; R is the TT package's own reference, not independent of TT code; the accuracy gate covers the lossless pass at 0.2x. A different scene could fail.
6. **Server warnings the report did not list** (INFERENCE-level, no evidence of harm: outputs are deterministic and agree with B32 and R): "allocating device buffers with an active trace may corrupt buffers" at the warm-up of both servers, and a failed NUMA / hugepage binding
   ("decreased Device->Host perf"), which concerns speed, not accuracy.
7. **Stale text in frozen files** (left as they are because the files are frozen and hashed): the criteria document still says "DRAFT, NOT FROZEN" in its header and in 11.1 although the commit and tag exist; the contract check's line C12 talks about a 400 ms timeout and a 420 ms cap although the session's rule is 450 ms with a cap of 700 ms
   (the decision file is right). `retries.json` of `p090.tt_now_jpeg_1` lists the refused attempt as discarded while the manifest says ok: the expected refusal of the ungated stock-timing cell.

## 9. Events of the day that are not results

* **The owner's Diffusion Planner server had hung before the session** (found at 01:45 KST; INFERENCE: since 01:24 KST). Its log shows `RuntimeError: MMIO per-op timeout: 4B load took 220581 us (budget=2 ms)` on a host-to-device copy at 16:24:36 UTC; after that `/health` did not answer
  (also inside the container) and one thread ran at 100 % CPU. The chip itself answered `tt-smi -s` (heartbeat counting, 46 W). The cause is unknown; the freeze-preparation task's stand-in rehearsal (no chip) ran at that time and raised the host load to 2.4 to 4.4: a coincidence in time, not shown to be the cause.
  `ttserve.sh stop diffusion-planner` was run by the lead before the session: the server did not exit on SIGTERM, `tt-model` killed it and ran its own `tt-smi -r` (the project's rule is that the lead never resets by hand; `tt-model` does it after an unclean stop). The chip then showed free; the planner restarted in 9 s and answered `/health` ok. The session ran on that chip.
* The session stopped the owner's RViz stack and the planner as designed and restored the planner (restart 10 s, health ok). RViz is never restarted by the script; the lead restarted it with `run_rviz_sim.sh --backend tt` at 02:21 KST. The flags the owner used before are not stored anywhere, so the defaults apply (10 roaming cars);
  the owner must set the 2D Pose Estimate and the 2D Goal Pose again.

## 10. Against the Phase 3 exit condition

The PLAN's exit condition is "a TT-versus-TensorRT comparison table per module, each module GPU-free". For the camera 3D module it is **met** (section 4 table; GPU hidden in all 14 TT runs, criterion d) under the pre-registered criteria, with the limits of section 8 and with the label that the TensorRT baseline is a reconstructed ONNX.
With this module all three modules have their table: CenterPoint (met under the owner's relaxed rate criteria, not under the original ones), YOLOX (met), BEVFormer (met). BEVDet is an extra pair (the pre-registered verdict FAIL on one criterion, met under the owner's option (c)).
Not done for the camera modules: an integrated run in the logging simulator (only CenterPoint has one); BEVFormer and YOLOX were measured on bag replay. Whether that completes Phase 3 is the owner's call.

## 11. Open items

* The cause of the planner hang before the session; whether a loaded host can produce the MMIO timeout (a repeat under deliberate load would show it; not done, it would risk the chip).
* A second scene for the BEVFormer accuracy margins, and a decision whether the factor 2 stands for a different scene.
* Autoware's own `bevformer_small.onnx` (only MulticoreWare can supply it); until then every table says "reconstructed ONNX".
* The upstream issue #13038 could get a comment with the reproducible export workaround (not done).

## 12. Reproduce the report

```
cd /home/deepgadget/tt-autoware/tt-autoware && source scripts/env.sh
python3 -I scripts/autoware/phase3d_report.py compare --session $TTAW_HOME/logs/phase3d/p3d_w1   # 21 s, Docker without GPU
python3 -I scripts/autoware/phase3d_report.py --session $TTAW_HOME/logs/phase3d/p3d_w1           # report.md, report.json
```

The independent re-derivation scripts are under `$TTAW_HOME/tmp/p3d/rederive4/{accuracy,speed,audit}/` (outside git).
