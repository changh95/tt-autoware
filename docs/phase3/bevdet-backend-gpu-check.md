# Phase 3c: GPU regression check of the TensorRT path of the patched BEVDet node (task G of the second reading)

Written 2026-11-22 on Machine 1 (RTX 5090 + one shared p150a) by the fix pass (task FIX) **from the result of reader G**, a lane that ran the replays and the comparison on the 5090. Nothing in this page touched the Tenstorrent chip, a TT server, `tt-smi` or `/dev/tenstorrent`; the owner's `ttaw-aw-viz` and `tt-model-diffusion-planner-p150-default` were up before and after (reader G's `docker ps`; REPORTED).

Tags: **VERIFIED** = seen in a file or command output by the fix pass in this task. **REPORTED** = taken from reader G's result and not re-run by the fix pass. **INFERENCE** = derived, not measured. Reader G could not write `$TTAW_HOME/logs/phase3c/g_trtpath/REPORT.md` (the harness refused the Write of a report file and the reader did not work around it); **this page is the report.** The raw outputs are in `$TTAW_HOME/logs/phase3c/g_trtpath/` (listed at the end).

## 1. The question and the answer

**Question.** The patch `overlay/patches/0004-bevdet-tt-backend.patch` (revision 2) edits `bevdet_node.cpp` and the header of the stock node. Does the **TensorRT path of the patched node** (no `backend` key in the parameter file) behave like the stock prebuilt node of the Autoware image? This matters for the chip window only indirectly: **the matrix never runs the patched node on TensorRT** (it runs it only with `--backend tt`, `phase3c_matrix.sh` `stage_tt`; the gating baselines are the pinned pre-chip runs of the stock prebuilt node), so no verdict depends on the answer. It matters for the claim of `bevdet-backend.md` 5.4 ("the TensorRT path is unchanged").

**Answer: not shown.** 10 of 12 accepted patched replays are identical to the stock floor (within its two float-noise variants), **2 of 12 are a non-empty anomalous state that no stock run shows** (019 P4, 090 P3). The frequency difference is borderline significant. There is **no evidence that the patch changes the computation** (below), and the mechanism that explains the anomalous state is the stock defect that the guard cannot see (INFERENCE, section 5). The text of `bevdet-backend.md` 5.4 was therefore corrected in revision 3 (finding G1, `bevdet-criteria.md` section 15); the patched TensorRT path must **not** be used as a floor or a baseline.

## 2. What was run (REPORTED, the artifacts are on disk)

16 replays, all accepted (exit 0, 15 outputs each), through `scripts/autoware/replay_bevdet.sh` from a frozen copy of the scripts (`$TTAW_HOME/tmp/p3c/g_frozen/scripts`), engine fp32 (md5 `2afe7c50...` = `PIN_ENGINE_FP32_MD5`), node threshold 0.1, on each of the two bags (`pandaset_019_bevdet`, `pandaset_090_bevdet`):

* **P1 to P6**: the patched node (`aw_ws_tt`, patch 0004 revision 2), six runs per bag (12 runs);
* **S1, S2**: the stock prebuilt node of the image, two fresh runs per bag (4 runs);
* the reference: the 8 existing stock b32 runs (`trt_prep` / `trt_prep_b32`, r1 to r4 per bag; the bboxes.jsonl of 019 r1 is the pinned `83d02566...`).

Compared with `compare_detections.py --profile bevdet` (`cd_p019/`, `cd_p090/`): P and S runs against r1 and r2 of the same bag. The harness discards an empty start (the stock defect, `bevdet-baseline.md`). Guard statistics over the 24 runs (the 16 new ones plus the 8 existing b32 runs; VERIFIED in `guard_and_shutdown_stats.txt`): **stock 12 runs in 20 attempts, 8 discarded (40 %); patched 12 runs in 23 attempts, 11 discarded (48 %)**; Fisher two-sided p = 0.76 (VERIFIED by recomputation from these counts): no difference, the stock defect also hits the patched TensorRT path, which the patch deliberately does not fix (D1).

## 3. Identity of what ran (all VERIFIED unless tagged)

| Item | Result |
| --- | --- |
| patch | sha256 `7e5c966c...c53b` = `PIN_PATCH_SHA` = the entry of `aw_ws_tt/overlay_patch.sha256` (REPORTED: the patch applies to the pristine pinned tree `9ceaccf0`, and `diff -r` of the result against `aw_ws_tt/src/.../autoware_tensorrt_bevdet` is empty) |
| patched library | `aw_ws_tt` install md5 `7d15b10412ad70e028209e9ee700aa63`, sha256 `d111adf9...cdf0` = `PIN_LIB_SHA`, build id `2befd8ed`; the independent revision-2 scratch build (`$TTAW_HOME/tmp/p3c/f1/ws`) is bit-identical in install (md5 `7d15b104`) and build directory (md5 `4e45ee24`); the patched node binary md5 `cfd91b83a4a2bf1be2bf073ca5625376`; all 12 patched `provenance.txt` show these two md5s (REPORTED) |
| stock library and node | component library md5 `ae7c60fa5ff4b967e72a5d488f19ac77` (the value quoted in `bevdet-baseline.md`), node md5 `9d0d8df4fbde84a26394a945d6a48ceb` in all 12 stock runs (8 b32 + 4 new; REPORTED) |
| pins | the frozen scripts used match `phase3c_pins.sh`: `replay_bevdet.sh` `517ccaaa`, `replay_bevdet_inside.sh` `0ac51b19`, `bevdet_trt_guard.py` `43c72a56`, `compare_detections.py` `e77017d7`, `p3c_common.sh` `f046cdf8` (REPORTED) |
| TT code not reached | 0 of 24 node logs contain `backend tt`, `bevdet tt`, `tt_client`, `server_url`, warm-up, Down, stream restart or deadline lines; `bevdet_param.yaml` of the patched runs holds no `backend` or `tt` key; the effective parameters list only the declared default `backend` (REPORTED) |

**G2 (stock md5s are not in the pins).** `phase3c_pins.sh` pins the Autoware image id (`PIN_AW_IMAGE_ID`), which fixes the stock prebuilt library and node (their md5s are the files inside that image); it does not list the two md5s separately. They are recorded per run in `provenance.txt` and quoted above. Not added as separate pins (a second pin of a thing the image id already pins), see `bevdet-criteria.md` section 15.

## 4. The numbers

**Ten of twelve patched runs equal the stock floor.** P1, P2, P3, P5, P6 on 019 and P1, P2, P4, P5, P6 on 090 against r1 and r2: recall 1.0000, precision 1.0000 (card rule 0.5 m, band >= 0.2, and the all band), class agreement 1.0, centre error 0, A-only / B-only 0, format strict-identical (REPORTED; VERIFIED for 019 in `cd_p019/compare.md`: the rows `p1`, `p2`, `p3`, `p5`, `p6` against `r1` and `r2`). Stock against stock (S1, S2, r2 to r4) is the same; the two float-noise variants of the stock node (019 variant B = r1 and P6; 090 variant B = r4, centre error max 0.265 m) are the known ones.

**Two of twelve are anomalous, non-empty, and pass the guard** (VERIFIED in `cd_p019/compare.md`, `cd_p090/compare.md`, `analysis_host.txt`):

| Run | recall / precision vs r1 and r2 (card rule, 0.5 m, >= 0.2) | all-band | class agreement | objects (reference) | frame 0 |
| --- | --- | --- | --- | --- | --- |
| 019 P4 (accepted on its 4th attempt) | 0.3466 / 0.4129 | 0.3270 / 0.3414 | 0.9617 | 3679 (3841) | identical; frames 1 to 14 differ |
| 090 P3 | 0.2922 / 0.2873 | 0.2575 / 0.2571 | 0.9826 | 1540 (1538) | (REPORTED) |

**Stock fp32 at threshold 0.1 shows 0 such states in 38 non-empty attempts** (REPORTED, reader G's count; the fix pass could not reproduce the 38 from the per-run table, which lists 12 accepted stock runs, so the denominator is reader G's and probably counts earlier stock attempts as well; the p-values below are recomputed from the counts as given). Fisher two-sided: 2 of 12 patched against 0 of 38 stock, **p = 0.054** (VERIFIED by recomputation); pooled with the earlier fp16 plumbing pool of `bevdet-backend.md` 5.4 (one anomalous patched run of the 29 good, counted as 1 of 13 patched against 0 of 16 stock there; pooled 3 of 25 against 0 of 54): **p = 0.029** (VERIFIED by recomputation from those counts). Borderline; not a proof of a difference.

**Message identity** (REPORTED): in all 24 runs (12 patched, 12 stock) the stamp sequence, `frame_id` (`base_link`), idx, kind and the 20 object keys equal the reference, and `n == len(objects)`. The `/bboxes` publisher QoS is reliable, keep-last 1, volatile for stock and patched; the patched node publishes only `/bboxes`, `/parameter_events` and `/rosout`.

**Shutdown** (REPORTED): SIGINT ends the stock node with exit -11 (8 runs) or -6 (4 runs, `free()` / `munmap_chunk()` invalid pointer); the patched node with -6 (9) and -11 (3): the same abort / segfault class, the stock behaviour (`bevdet-baseline.md`).

## 5. What is and is not concluded

* **The source.** The TensorRT branch of `callback()` is the same four statements in the same order (REPORTED here, VERIFIED earlier in `bevdet-backend.md` 5.4 by the `git diff -U0 -w`). The patch adds members of the tt backend to `TRTBEVDetNode` **before** `score_threshold_`, so the object layout changes: an **uninitialised-memory defect of the stock node** (the ego-to-global transform members the stock code never initialises, `bevdet-baseline.md`) reads different heap garbage in a binary with another layout. That is the INFERENCE that explains both the discarded empty starts and the anomalous non-empty ones, and why the patched node would hit them at another frequency. It is **not demonstrated**: the `MALLOC_PERTURB_` experiment (values 1 to 3) was inconclusive (stock and patched differ for N = 1 and N = 2 and agree for N = 3; N = 7 was refused by the harness because another party's GPU job had started), and nobody printed the members under a debugger or ASan.
* **What it means for the study.** No verdict of the study uses the patched node on TensorRT. The gating baseline B32 is the stock prebuilt node (pinned runs, and `c0` is the check that catches a non-empty anomalous baseline). A patched-node TensorRT run must not be used as a floor, a baseline or a second instrument.
* **What it does not mean.** It does not mean the patch is harmless on TensorRT; it means the data show no change of the computation and a frequency of the stock defect's anomalous state that is higher for the patched binary with p = 0.054 (0.029 pooled). The defect is the stock node's and was left unfixed on purpose (D1: the stock node as deployed is the baseline).
* **Optional, chip-free, not done:** print the `ego2global_*` members in a stock and a patched scratch build (debugger or ASan) to settle the mechanism; `bevdet_node_plumbing.sh` without `--no-trt-check` (about 60 runs and a stub server).

## 6. The b32 baselines predate the pinned harness copy (G4)

The b32 stock baselines (`trt_prep_b32`) were made with an **earlier frozen copy** of the replay harness (`$TTAW_HOME/tmp/p3c/frozen/20261122T022026Z`: `replay_bevdet.sh` `6c02dd2d...`, with `replay_bevdet_inside.sh` and `bevdet_trt_guard.py` also different) than the one the pins name (`replay_bevdet.sh` `517ccaaa...`). REPORTED by reader G from a `diff` of the frozen copy against the repository: the differences are an additive `--node-env` option and additional summary fields; the guard difference concerns only `compare_runs`, which `replay_bevdet.sh` does not call on the TensorRT path (not otherwise verified); `compare_detections.py`, `p3c_common.sh` and `run.sh` are byte-equal. The baselines are pinned by their own `bboxes.jsonl` and, since revision 3, `replay_bag_0.db3` hashes, so what the criteria read is fixed regardless of which harness copy produced it.

## 7. State of the GPU at the end of G (G3)

The 5090 was **not free at the end of task G**: another party's container `ttaw-p3d-exp` (an `autoware_tensorrt_bevformer` node, 2570 MiB) started a GPU job at about 06:10 UTC, and the replay harness refused the reader's `MALLOC_PERTURB_=7` runs (`perturb/p019_fp32_t0.1_prebuilt_MP7.console`: `REFUSED: the GPU has compute processes ... bevformer 2570 MiB`; the reader did not touch it). Check `nvidia-smi --query-compute-apps` before any further TensorRT replay. The chip window's TT runs use `--no-gpu` and are unaffected.

## 8. Commands (reader G, REPORTED; the drivers are in the scratchpad of that lane)

```
scripts/autoware/replay_bevdet.sh <bag> --backend tensorrt --stack patched|prebuilt --precision fp32 --score-threshold 0.1 --out $TTAW_HOME/logs/phase3c/g_trtpath/<cell>_fp32_t0.1_<patched_Pn|prebuilt_Sn> --label ...
scripts/autoware/replay_bevdet.sh --compare --out .../cd_p019 --run r1=... --run p1=... --pair p1:r1:cross ...      # compare_detections.py --profile bevdet
```

Artifacts (under `$TTAW_HOME/logs/phase3c/g_trtpath/`): `driver.log`, `driver2.log`, `cd_p019/compare.md`, `cd_p090/compare.md`, `analysis_host.txt` (per-run facts, message identity), `guard_and_shutdown_stats.txt`, `perturb/`, and the 16 run directories `p019_fp32_t0.1_patched_P1..P6`, `p019_fp32_t0.1_prebuilt_S1..S2` and the same for `p090_`; the frozen scripts `$TTAW_HOME/tmp/p3c/g_frozen/scripts`; the source copy `$TTAW_HOME/tmp/p3c/g_src`.
