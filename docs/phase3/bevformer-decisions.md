# Phase 3d: decisions taken after build wave 1 (BEVFormer)

Written 2026-11-22 by the lead (the main Claude Code session) after the four build lanes of wave 1 reported (commit `0c639a1`). The owner (hchang) gave
standing instructions "do not ask, just do it" and "push straight to main"; these decisions are therefore the lead's, taken before any TT output exists,
and the owner can change any of them. Where a decision answers an open question of `bevformer-design.md` section 13.2, the question number is given.
The design page is older than the build lanes and is **not** rewritten yet; where it disagrees with this page, this page wins.

Owner decisions already in force (2026-11-22, see `PLAN.md`): the camera 3D module is BEVFormer itself; the TensorRT baseline is compared if it can be built,
and a PyTorch fp32 reference is reported next to it, labelled "not TensorRT"; BEVDet is an extra result; rate criteria for a TT path that cannot match an
RTX 5090 are relaxed to `output period p99 <= 1.5 x nominal input period` (CenterPoint, BEVDet).

## 1. The decisions

| # | Question | Decision | Reason |
| --- | --- | --- | --- |
| L1 | Q13: is there a TensorRT baseline? | **Yes, a reconstruction.** Autoware's `bevformer_small.onnx` is unobtainable (dead link, upstream issue #13038, PR #13659 filed). `scripts/autoware/bevformer_export_onnx.sh` rebuilds an ONNX from the official checkpoint on CPU (DerryHub/BEVFormer_tensorrt `303d314`, pure-torch plugin forwards, four aten nodes replaced by Identity). The stock node builds an engine from it on the RTX 5090 (sm_120). It is NOT proven to be Autoware's file; every table that uses it says "reconstructed ONNX". | wave 1 lane A |
| L2 | Which baselines, in which role | **B32** = the reconstructed ONNX as an fp32 TensorRT engine (the gating baseline, like BEVDet B32). **B16** = the same ONNX as the node's default fp16 engine (reported: it is what a stock deployment would run; fp16 against fp32 is plain half precision here, not a plugin defect, lane A). **R** = the TT package's own fp32 CPU reference (`ref_bevformer_cpu.py`), PyTorch, "not TensorRT" (reported, and the sanity row). The engine files' md5 are part of the baseline's identity: do not rebuild them. | owner decision 1 of 2026-11-22; lane A, C |
| L3 | Q9: `ref_time` (the TF reference time) | **The gated cells run BOTH backends with `ref_time_source=front_stamp`** (patch 0005, opt-in, default `now` = stock). The stock `ref_time = now()` is about 0.5 s after the key frame; at that time the LIDAR_TOP frame has moved ahead and one camera sees 6,258 BEV cells of PandaSet 090 against the TT server's static capacity of 6,144, so the server refuses 14 of 15 sets (HTTP 400; bag 019 passes with 2.3 % margin). With `front_stamp` both bags see 5,679 to 5,686 cells (7.5 % margin). It also makes the node deterministic where the stock node's `now()` jitter made two runs of the same engine differ (card rule 0.992 to 0.997, lane A, INFERENCE). The stock-timing result is **reported, not hidden**: stock `now` cells for both backends are measured as reported cells and the capacity refusal is a finding about the TT server. | lanes C, D |
| L4 | The TRT baseline needs the patched node | Because `ref_time_source` lives in patch 0005, the gated TensorRT baseline runs through the patched package (backend `tensorrt`, the default). That is acceptable only if the patched TensorRT path with the default `now` reproduces the stock node: a regression check against the stock-node cells of lane A is part of the baseline task and its result is reported. | follows from L3 |
| L5 | Q1: which bag geometry gates | The new `--track bevformer` bags (`pandaset_019_bevformer`, `pandaset_090_bevformer`; 1600x900, K scaled, sim time) gate. The old `camera` bag (1080p with a raw K) is not used. | lane B |
| L6 | Q4: can_bus layout in the bag | **A, natural fields** (as converted). The node feeds the velocity into the slot where the training data had the acceleration; the TT adapter sends the node's slots under swapped names so both sides see the same 18 numbers. | fidelity to the node |
| L7 | Q6: which TT profile gates | **`accurate`** (fp32 weights, HiFi4) gates; **`fast`** (the default of the package, bf16) is reported with its own floor. Accurate first, then fast; one profile per server start. | design 10.3 |
| L8 | Q2, Q3: JPEG and the lossless format | The rate pass uses **JPEG q95** (the deployment candidate). The accuracy pass uses **PNG level 1** (the package gives identical replies for PNG and `.npy`, contract check C8). Object agreement of the JPEG pass is reported, not gated; its rate, format and stability are gated. | lane C |
| L9 | Replay rate | The stock TensorRT node loses key frame 2 at the real-time rate 1.0 (its first callback is 456 to 660 ms, over the 500 ms period): the gating TensorRT cells are played at rate 0.5 (all 15 sets). The TT accuracy pass is played at 0.2x. The TT rate pass is played at 1.0 and is compared with the TensorRT real-time cells for the speed and rate rows. | lane A |
| L10 | Rate criterion | `output period p99 <= 1.5 x nominal input period` (750.1 ms at 2 Hz) from the start, with the strict 1.2x reading reported. This is not a post-hoc relaxation: it is set before any TT output exists, on the owner's earlier statement that the TT path cannot be as fast as TensorRT on an RTX 5090, and it follows the CenterPoint and BEVDet precedent. | owner decision 2 of 2026-11-22 |
| L11 | Q5: acceptance margins | Set in the pre-registration, from floors that were measured without any TT output (reference against B32, B16 against B32, repeats). Not fixed here. | |
| L12 | Missing evidence of the BEVDet session | The BEVFormer harness records the node's per-request debug topics (`encode_ms`, `roundtrip_ms`, `server_total_ms`, `request_bytes`) next to the output topic, and the server's access log with timestamps, so a late output can be located. | BEVDet p019 late output, cause undetermined |

## 2. What this page does not decide

* The exact numeric margins (L11) and the pass or fail lines: pre-registration, after the floors.
* Whether the owner wants the stock-timing cells (`ref_time_source=now`) to count in any verdict: they are reported only.
* The pointer to MulticoreWare: only they can supply Autoware's original ONNX; the reconstruction stays labelled.

## 3. Decisions taken at the freeze (2026-11-23, before any TT BEVFormer output)

Written by the lead (the main Claude Code session) when answering the six open questions of `bevformer-criteria.md` section 12. All six keep the draft of the
criteria author. The owner (hchang) gave standing instructions "do not ask, just do it"; the owner can change any of these before the freeze tag, and after the
tag only as a post-hoc revision that keeps the original verdict next to the revised one (the CenterPoint and BEVDet precedent).

| # | Question | Decision | Reason |
| --- | --- | --- | --- |
| L13 | Q1: margin factor 2 and rate loss floor 0.006 | **Keep.** | The numbers rest on the TT-blind spread of half precision (B16 against B32). Widening them to admit the vendor card's published 0.983 would base the criterion on a vendor claim about another quantity. A FAIL on c1, c2 or c8 of bag 019 would be reported with its measured values as a finding. The report prints every measured value, so a later owner revision needs no new run. |
| L14 | Q2: basis of the gate | **Keep B16 against B32.** | The only independent spread that does not depend on JPEG sensitivity of the reference. |
| L15 | Q3: first-output excuse (CenterPoint a3' form) | **Not adopted.** | A lost set is a lost set. The server is warmed before the first request, so a start-up loss is a finding, not an expected event. Stricter first; the owner may relax afterwards. |
| L16 | Q4: fast profile in the exit verdict | **Not included** (as L7). | Reported with its own floor. |
| L17 | Q5: gate on bit equality of TT repeats | **Not gated.** | No TT-blind basis exists (the 3c lesson). Reported as a shadow evaluation. |
| L18 | Q6: TT velocity rounding | **Keep the allowance** (B32 slow-box share + 5 points). | Generous and harmless if the reply does not round. |

Also at the freeze: the table of `bevformer-baseline.md` section 13.4 was labelled "card rule" but holds the band counts of one matching (found by the
independent re-derivation of wave 3); the label and the ranges were corrected in place and the card-rule values added. No threshold of the criteria depends on that
table. The translation of the scene under the stock timing is quoted as about 5.5 m (bag 019) and about 8.5 m (bag 090) with its estimator spread.
