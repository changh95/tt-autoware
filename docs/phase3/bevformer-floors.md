# Phase 3d: noise floors of the BEVFormer comparison, measured without any TT output (`ref_time_source=front_stamp`)

Written 2026-11-22 (task "floors", after commit `7dac0cb`). **No Tenstorrent output exists and none was read. Nothing on this page ran on the chip, no server was started and the card was not touched.** The page states measured spreads and proposes no acceptance criterion and no margin; choosing the numbers is the pre-registration (decision L11 of `bevformer-decisions.md`). Tags: **VERIFIED** = seen in the output of a command of this task (`bevformer_floors.py`, `bevformer_compare.sh`, `ls`, `uptime`); **REPORTED** = read in another document and not recomputed; **INFERENCE** = derived, not measured. Every number in sections 1, 4 and 5 is VERIFIED unless the sentence says otherwise. The files each number comes from are in section 2.2 and, per pair and per table family, in `floors.json` (`sources`, `pairs.*.source`).

Words used on purpose: "measurement session (exclusive chip use)", "p99", "noise floor" (the spread between two runs that should agree), "acceptance criterion", "margin" (the allowance added to a noise floor in a criterion).

## 1. What was found

1. **With `front_stamp` the TensorRT baseline is bit-deterministic, so its repeat noise floor is exactly zero.** VERIFIED. Per bag, the five fp32 repeats (10 pairs) are equal in every recorded field of every object in 150 of 150 frames and the serialized messages are byte-equal in 150 of 150; the three fp16 repeats (3 pairs) 45 of 45; the two real-time repeats of each engine are equal to each other; the reference run R repeated is equal in 15 of 15 frames. The `front_stamp` cells ran at host loads from 1.6 to 18.4. With the stock timing (`now`) the same engine is not reproducible: per bag 0 of 6 pairs of the patched node and 0 of 1 pair of the stock node are bit-equal (0 of 105 frames). Consequence: every "repeat" row of every table is the perfect value (recall and precision 1, every difference 0). **A repeat noise floor of zero cannot be the base of a margin** (section 6).
2. **R (the TT package's own fp32 CPU reference, PyTorch, "not TensorRT") agrees with B32 to the resolution of the primary measure.** VERIFIED. Card rule, band >= 0.2, 0.5 m, same label: recall / precision 1.0000 / 1.0000 on both bags (862 objects on bag 019 and 700 on bag 090; one object is 0.0012 and 0.0014). Band >= 0.1: 0.9994 / 0.9981 (019) and 0.9980 / 0.9974 (090). Centre difference of matched pairs p95 0.0137 m (019) and 0.0114 m (090), score difference p95 0.0046 and 0.0034, whole-frame common displacement at most 1.5 mm.
3. **The larger independent spreads are half precision (B16 against B32, R against B16) and JPEG.** VERIFIED. Card, band >= 0.2, 0.5 m: B16 vs B32 0.9988 / 0.9988 (019) and 0.9971 / 0.9929 (090); R vs B16 0.9988 / 0.9988 and 0.9915 / 0.9971; R on JPEG q95 vs R 0.9942 / 0.9976 and 0.9957 / 0.9943; q90 0.9697 / 0.9763 and 0.9858 / 0.9887. Centre difference p95 (band >= 0.2): R vs B32 0.014 / 0.011 m, B16 vs B32 0.152 / 0.138 m, JPEG q95 0.244 / 0.208 m, JPEG q90 0.292 / 0.274 m.
4. **The recurrent history does not make later outputs worse in these 15 outputs.** VERIFIED for the values, INFERENCE for the reading. R vs B32 is 1.000 / 1.000 at every output index 0 to 14 on both bags (band >= 0.2); the B16 pairs dip to 0.96 to 0.98 at single indices with no trend along the index (section 4, per-output-index tables).
5. **The replay rate does not change the detections when no set is lost.** VERIFIED. The real-time (rate 1.0) cells of fp16 on both bags and of fp32 on bag 090 are byte-equal to the rate 0.5 cell of the same engine (30 of 30 frames, 30 of 30 messages for each of those three groups). fp32 on bag 019 lost the second key frame in both real-time cells (14 outputs, host load 17, first callback 561 and 602 ms against the 500 ms period) and its later outputs differ from the rate 0.5 cell: card band >= 0.2 recall / precision 0.9582 / 0.9698, worst single output index 0.639 (`floors.json`, pair `f1_b32_rt1_vs_r`, `per_index`).
6. **The reference time alone moves every box by the ego motion; no noise floor of the gated comparison contains it.** VERIFIED. Stock timing (`now`) against `front_stamp`, same engine: recall and precision 0.031 to 0.053 at 0.5 m (card rule, both bands, both bags, four pairs each); the translation that moves one list onto the other is a median 5.50 to 5.56 m (019) and 8.45 to 8.53 m (090) along +y with dx about 0, and after removing it only 42 to 45 % of the boxes match. The common displacement among the faithful pairs is at most 1.5 mm (R vs B32), 16.4 mm (B16 vs B32) and 24.9 mm (JPEG q90 on R): two to three orders of magnitude below the ref_time effect.
7. **TensorRT callback time depends on the host load far more than on anything else** (table in section 5). `front_stamp` fp32, later callbacks pooled over both bags and both rates: median 189.3 ms, p99 202.9 ms at an idle host (load < 5; 84 callbacks) and median 295.4 ms, p99 356.5 ms at a loaded host (load 10.9 to 18.4; 110 callbacks); first callback 345 to 355 ms idle and 496 to 621 ms loaded. Engine-only time (the `TRT Engine` line): fp32 median 46 to 49 ms, fp16 25 to 27 ms.

## 2. Inputs and method

### 2.1 Inputs

| what | where (under `$TTAW_HOME` = `/home/deepgadget/ttaw-phase0`) |
| --- | --- |
| TensorRT cells, patched node, backend `tensorrt` (B32 = fp32 engine, B16 = fp16 engine, repeats, rate 0.5 and real time, stock-timing contrast cells) | `logs/phase3d/trt_front/p<bag>_<cell>/` (`bboxes.jsonl`, `replay_bag/`, `node.log`, `loadavg.txt`, `provenance.txt`, `run_meta.json`) |
| reference runs (R lossless, a second lossless run, JPEG q95 and q90; fp32 CPU, `ref_time` = front stamp, decode threshold 0.1) | `logs/phase3d/ref_front/<bag>/{lossless,lossless_r2,jpeg_q95,jpeg_q90}/` (`detections_run.json`, `ref_run_info.json`) |
| comparison tool output (all pairs, one container per bag) | `logs/phase3d/floors_front/compare/<bag>/compare.{json,md}`, `csv/`, `compare_command.txt` |
| tables of this page, machine readable | `logs/phase3d/floors_front/floors.json`, `floors.md` |

The engines are the ones of the baseline (decision L2): fp32 md5 `67575824b4c054fc93860f3d0f6907e7`, fp16 md5 `4d1e6a60e06d323a023fd82e47d1a336`, identical in every cell of the engine on both bags (VERIFIED from `provenance.txt` of each cell). Every `front_stamp` cell has `ref_time_source: front_stamp` in its `run_meta.json`; the reference runs have `ref_time_source: front_stamp` in `ref_run_info.json`, and the 15 `ref_time_ns` values of the lossless run equal the 15 output stamps of the B32 cell on both bags (VERIFIED). The cells were not re-run: they are the cells and reference runs that exist under `trt_front` and `ref_front`. The JPEG cells of the TensorRT side do not exist (VERIFIED: no JPEG cell in `trt_front` or `trt_prep`): the effect of JPEG on B32 is therefore not measured; the rows "R-jpeg vs B32" are given in its place and equal the rows "R-jpeg vs R" to within 0.005 on the card rate measures (largest difference 0.0044, VERIFIED). INFERENCE: B32 on JPEG pixels would show the effect that R shows, because R and B32 agree on lossless pixels.

### 2.2 Where each number comes from

| table family | source |
| --- | --- |
| recall / precision by radius (card rule, band >= 0.2), band counts, strict, differences of matched pairs, labels, frame 0, per output index, common displacement | `compare.json` of the bag (`compare_bevformer.py` through `bevformer_compare.sh`; bag files of the cells, run files of R) |
| recall / precision by radius (card rule, band >= 0.1) | `bevformer_floors.py` (`card_rule_pair`: the code of the tool's card rule at threshold 0, i.e. every object), on `bboxes.jsonl` of the cells and `detections_run.json` of R. The same function at 0.2 equals the tool's `card_rule_by_distance_m` for 25 of 25 pairs on each bag (VERIFIED, `card_check` in `floors.json`), which is consistent with `bboxes.jsonl` and the bag holding the same objects |
| bit equality of repeats | `bboxes.jsonl` (every recorded field, published order) and the serialized messages of `replay_bag/*.db3` (sqlite3, by position) |
| callback time, engine-only time, pre-processing | `node.log` of each cell; the callback time is reconstructed from the log time stamps (the time of the `Detections` line minus the time of the `Pre-processing` line plus its milliseconds; `bevformer-baseline.md` section 6) |
| output period, output count | `bboxes.jsonl` (`t_recv_wall` of each output) |
| host load | `loadavg.txt` (mean of the 1-minute column over the run; "loaded" = 5 or more, "idle" = less than 5) |
| translation of the stock timing | `bboxes.jsonl` of the compared cells (`bevformer_floors.py`, `align_translation`) |

### 2.3 Definitions

* **A and B.** A is the baseline of a pair, B is compared against it; the pairs are written "B vs A". A TT run will be B and B32 (or B16) will be A, so "R vs B32" has the orientation of the later comparison. Recall = the share of A's objects that have a partner in B; precision = the share of B's objects that have a partner in A. Matching is greedy by A score, same published label, BEV centre distance of at most 0.5 m (primary), also 0.25, 1.0 and 2.0 m.
* **Bands.** Every run was made at the node score threshold 0.1, so "band >= 0.1" is every object. "Band >= 0.2" is the objects whose own run's score is at least 0.2. **Card rule** (the model card's two-sided agreement rule, which `compare_bevformer.py` reports as its primary one: `bevformer-reference.md` section 5, `bevformer-design.md` criterion c1): every A object of the band takes the nearest unused same-label B object (recall) and every B object of the band takes one of A (precision), two independent matchings. **Band counts**: one matching over all objects, the objects of the band counted. **Strict >= 0.2**: both lists cut at 0.2 before matching (what a node with threshold 0.2 would publish). The rate tables show the card rule; band counts and strict are in their own table.
* **Differences of matched pairs** are those of the pairs of the primary matching (0.5 m, all objects, band by A's score): score, BEV centre, yaw (absolute, wrapped), size relative to A (dimensions x, y, z of the message), velocity (the twist read as (vx, vy)). p95 and p99 are the nearest-rank rule of `compare_detections.pct`. The centre difference of a matched pair cannot exceed the matching radius, so its maximum is censored at 0.5 m (section 6).
* **Label agreement** = of the pairs matched ignoring the label (0.5 m), the share with the same published label. The node publishes CAR, TRUCK, BICYCLE, MOTORCYCLE, PEDESTRIAN and UNKNOWN; the TRUCK label stands for truck, construction vehicle, bus and trailer and UNKNOWN for barrier and traffic cone, so a flip inside a group is invisible here. The per-label columns "TRUCK" and "UNKNOWN" are the recall / precision of that label with the object counts (A / B) next to them.
* **Resolution.** One object is 1/862 = 0.0012 of a recall at band >= 0.2 on bag 019 and 1/700 = 0.0014 on bag 090, and 1/1548 = 0.0006 and 1/1512 = 0.0007 at band >= 0.1. Frame 0 has 30 (019) and 33 (090) objects >= 0.2 (one object = 0.033 and 0.030); one output index has 47 to 57 on average (0.02).
* **Output index** = output number 0 to 14 (key frame 0, 5, ..., 70 of the 10 Hz sequence). Output 0 has no history (random previous BEV), later outputs depend on the one before.
* **Unrelated lists.** When the card recall of band >= 0.1 at 0.5 m is below one half (stock timing against `front_stamp`), the matched-pair differences, label agreement and displacement come from a few chance matches; the tables show a note instead of numbers and the translation analysis (section 4, "Stock timing against front_stamp") is the measure.

### 2.4 Reproduction

```
source scripts/env.sh                                   # real Docker (the comparison reads rosbag2 in an Autoware container, no GPU)
python3 -I scripts/autoware/bevformer_floors.py commands > floors_commands.sh      # one bevformer_compare.sh command per bag
bash floors_commands.sh                                  # writes $TTAW_HOME/logs/phase3d/floors_front/compare/<bag>/compare.{json,md}
python3 -I scripts/autoware/bevformer_floors.py report   # writes floors_front/floors.json and floors.md (8 s, no ROS, no Docker)
python3 -I scripts/autoware/test_bevformer_floors.py     # 13 tests on synthetic data
```

VERIFIED: the report was run twice and gave identical `floors.json` and tables (apart from the generation time), and the 13 tests pass. The pair list and the run list are in `bevformer_floors.py` (`RUNS_TRT`, `RUNS_REF`, `PAIRS`), so the TT cells can be added to the same tables later by adding runs and pairs (a TT run as B against B32 as A).

## 3. Conditions of the runs

The host (32 logical CPUs) was shared with other jobs of the lead. VERIFIED from `loadavg.txt`: on bag 019 the cells F1 to F3, H1 to H3, the four real-time cells and the stock-timing cells N1, N2 ran at a mean load of 16.3 to 17.9 (call it "loaded"), F4, F5, N3, N4, S1, S2 at 1.4 to 1.8 ("idle"); on bag 090 F1 to F3 at 17.4, 18.4 and 10.9, H1 at 7.0 and N1, N2 at 16.8 and 16.2 (loaded), everything else at 1.6 to 3.2. The table "Runs used" of each bag lists the load per cell. The load changes the timing (section 5) and does not change any detection: the bit-equal groups contain loaded and idle cells.

## 4. Tables per bag

Generated by `bevformer_floors.py report` from the files of section 2; the generator text is `floors.md` in `$TTAW_HOME/logs/phase3d/floors_front/`. Rows with identical numbers are merged (the label then lists the pairs). The letters (a) to (g) are the items of the task: (a) repeats, (b) R vs B32, (c) B16 vs B32, (d) R vs B16, (e) JPEG q95 and q90, (f) real-time cells against rate 0.5 cells, (g) stock timing against `front_stamp` (and, as context, the repeats of the stock timing).

### Bag 019

Engine md5 per engine (identical in every cell of an engine: True): {"fp32": ["67575824b4c054fc93860f3d0f6907e7"], "fp16": ["4d1e6a60e06d323a023fd82e47d1a336"]}. In-process card rule equals compare.json at 0.2 for 25 of 25 pairs.

#### Runs used

| label | cell or run | engine | rate | ref_time source | outputs (frames) | objects | host load (regime) | first callback (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | fs_fp32_r1 | fp32 | 0.5 | front_stamp | 15 | 1548 | 17.9 (loaded) | 621 |
| F2 | fs_fp32_r2 | fp32 | 0.5 | front_stamp | 15 | 1548 | 16.8 (loaded) | 562 |
| F3 | fs_fp32_r3 | fp32 | 0.5 | front_stamp | 15 | 1548 | 16.3 (loaded) | 496 |
| F4 | fs_fp32_r4 | fp32 | 0.5 | front_stamp | 15 | 1548 | 1.6 (idle) | 351 |
| F5 | fs_fp32_r5 | fp32 | 0.5 | front_stamp | 15 | 1548 | 1.7 (idle) | 355 |
| H1 | fs_fp16_r1 | fp16 | 0.5 | front_stamp | 15 | 1552 | 16.3 (loaded) | 457 |
| H2 | fs_fp16_r2 | fp16 | 0.5 | front_stamp | 15 | 1552 | 16.4 (loaded) | 484 |
| H3 | fs_fp16_r3 | fp16 | 0.5 | front_stamp | 15 | 1552 | 17.5 (loaded) | 481 |
| FR1 | fs_fp32_rt1 | fp32 | 1.0 | front_stamp | 14 | 1466 | 17.1 (loaded) | 561 |
| FR2 | fs_fp32_rt2 | fp32 | 1.0 | front_stamp | 14 | 1466 | 17.2 (loaded) | 602 |
| HR1 | fs_fp16_rt1 | fp16 | 1.0 | front_stamp | 15 | 1552 | 17.7 (loaded) | 494 |
| HR2 | fs_fp16_rt2 | fp16 | 1.0 | front_stamp | 15 | 1552 | 16.7 (loaded) | 493 |
| N1 | now_fp32_r1 | fp32 | 0.5 | default (now) | 15 | 1536 | 16.7 (loaded) | 663 |
| N2 | now_fp32_r2 | fp32 | 0.5 | default (now) | 15 | 1537 | 17.7 (loaded) | 659 |
| N3 | now_fp32_r3 | fp32 | 0.5 | default (now) | 15 | 1539 | 1.8 (idle) | 445 |
| N4 | now_fp32_r4 | fp32 | 0.5 | default (now) | 15 | 1538 | 1.4 (idle) | 448 |
| S1 | stock_fp32_r1 | fp32 | 0.5 | default (now) | 15 | 1537 | 1.8 (idle) | 452 |
| S2 | stock_fp32_r2 | fp32 | 0.5 | default (now) | 15 | 1540 | 1.4 (idle) | 456 |
| R | ref_front/lossless | fp32 CPU reference | - | front_stamp | 15 | - | - | - |
| R2 | ref_front/lossless_r2 | fp32 CPU reference | - | front_stamp | 15 | - | - | - |
| RJ95 | ref_front/jpeg_q95 | fp32 CPU reference | - | front_stamp | 15 | - | - | - |
| RJ90 | ref_front/jpeg_q90 | fp32 CPU reference | - | front_stamp | 15 | - | - | - |

#### Determinism of repeats

| group | cells | pairs with every frame bit-equal | frames bit-equal | serialized messages byte-equal |
| --- | --- | --- | --- | --- |
| fs_fp16_rate0.5 | H1, H2, H3 | 3 of 3 | 45 of 45 | 45 of 45 |
| fs_fp16_rate1.0 | HR1, HR2 | 1 of 1 | 15 of 15 | 15 of 15 |
| fs_fp16_rate1.0_vs_rate0.5 | H1, HR1, HR2 | 2 of 2 | 30 of 30 | 30 of 30 |
| fs_fp32_rate0.5 | F1, F2, F3, F4, F5 | 10 of 10 | 150 of 150 | 150 of 150 |
| fs_fp32_rate1.0 | FR1, FR2 | 1 of 1 | 14 of 14 | 14 of 14 |
| fs_fp32_rate1.0_vs_rate0.5 | F1, FR1, FR2 | 0 of 2 | 2 of 28 | 2 of 30 |
| now_fp32_rate0.5 | N1, N2, N3, N4 | 0 of 6 | 0 of 90 | 0 of 90 |
| ref_lossless_rate_n/a | R, R2 | 1 of 1 | 15 of 15 | n/a (run file) |
| stock_fp32_rate0.5 | S1, S2 | 0 of 1 | 0 of 15 | 0 of 15 |

#### Recall / precision, card rule, band >= 0.1 (every object)

| pair (B vs A) | objects A / B | frames paired | 0.25 m recall / precision | 0.5 m (primary) | 1.0 m | 2.0 m |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 1548 / 1548 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 1552 / 1552 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) R repeat 2 vs 1 | 1550 / 1550 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (b) R vs B32 | 1548 / 1550 | 15 | 0.9987 / 0.9974 | 0.9994 / 0.9981 | 0.9994 / 0.9981 | 0.9994 / 0.9981 |
| (c) B16 vs B32 | 1548 / 1552 | 15 | 0.9651 / 0.9639 | 0.9845 / 0.9820 | 0.9851 / 0.9826 | 0.9851 / 0.9826 |
| (d) R vs B16 | 1552 / 1550 | 15 | 0.9659 / 0.9665 | 0.9826 / 0.9839 | 0.9832 / 0.9845 | 0.9832 / 0.9845 |
| (e) R-jpeg q95 vs R | 1550 / 1522 | 15 | 0.8761 / 0.8922 | 0.9400 / 0.9560 | 0.9490 / 0.9678 | 0.9542 / 0.9717 |
| (e) R-jpeg q90 vs R | 1550 / 1485 | 15 | 0.7871 / 0.8215 | 0.8845 / 0.9253 | 0.9142 / 0.9569 | 0.9232 / 0.9623 |
| (e) R-jpeg q95 vs B32 | 1548 / 1522 | 15 | 0.8805 / 0.8949 | 0.9399 / 0.9547 | 0.9490 / 0.9665 | 0.9541 / 0.9704 |
| (e) R-jpeg q90 vs B32 | 1548 / 1485 | 15 | 0.7913 / 0.8256 | 0.8857 / 0.9253 | 0.9160 / 0.9576 | 0.9251 / 0.9630 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1 | 1449 / 1466 | 14 | 0.8751 / 0.8663 | 0.9248 / 0.9127 | 0.9482 / 0.9359 | 0.9593 / 0.9468 |
| (f) B32 real time run 2 vs run 1 | 1466 / 1466 | 14 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 1552 / 1552 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | 1536 / 1548 | 15 | 0.0104 / 0.0103 | 0.0352 / 0.0355 | 0.0781 / 0.0769 | 0.1836 / 0.1822 |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | 1539 / 1548 | 15 | 0.0078 / 0.0078 | 0.0331 / 0.0336 | 0.0786 / 0.0775 | 0.1865 / 0.1860 |
| (g) front_stamp B32 vs stock prebuilt node run 1 | 1537 / 1548 | 15 | 0.0085 / 0.0084 | 0.0332 / 0.0336 | 0.0794 / 0.0782 | 0.1861 / 0.1848 |
| (g) front_stamp B32 vs stock prebuilt node run 2 | 1540 / 1548 | 15 | 0.0091 / 0.0090 | 0.0331 / 0.0336 | 0.0799 / 0.0788 | 0.1864 / 0.1860 |
| (g) stock timing repeat 2 vs 1 (both loaded) | 1536 / 1537 | 15 | 0.9642 / 0.9642 | 0.9805 / 0.9798 | 0.9844 / 0.9837 | 0.9870 / 0.9863 |
| (g) stock timing repeat 4 vs 3 (both idle) | 1539 / 1538 | 15 | 0.9987 / 0.9993 | 0.9993 / 1.0000 | 0.9993 / 1.0000 | 0.9993 / 1.0000 |
| (g) stock prebuilt node repeat 2 vs 1 | 1537 / 1540 | 15 | 0.9909 / 0.9890 | 0.9941 / 0.9922 | 0.9954 / 0.9935 | 0.9954 / 0.9935 |

#### Recall / precision, card rule, band >= 0.2

| pair (B vs A) | objects A / B | frames paired | 0.25 m recall / precision | 0.5 m (primary) | 1.0 m | 2.0 m |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 862 / 862 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 860 / 860 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) R repeat 2 vs 1 | 857 / 857 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (b) R vs B32 | 862 / 857 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (c) B16 vs B32 | 862 / 860 | 15 | 0.9849 / 0.9872 | 0.9988 / 0.9988 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (d) R vs B16 | 860 / 857 | 15 | 0.9872 / 0.9848 | 0.9988 / 0.9988 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (e) R-jpeg q95 vs R | 857 / 846 | 15 | 0.9487 / 0.9586 | 0.9942 / 0.9976 | 0.9977 / 0.9988 | 1.0000 / 1.0000 |
| (e) R-jpeg q90 vs R | 857 / 845 | 15 | 0.8961 / 0.9065 | 0.9697 / 0.9763 | 0.9918 / 0.9941 | 0.9988 / 0.9976 |
| (e) R-jpeg q95 vs B32 | 862 / 846 | 15 | 0.9513 / 0.9598 | 0.9942 / 0.9976 | 0.9977 / 0.9988 | 1.0000 / 1.0000 |
| (e) R-jpeg q90 vs B32 | 862 / 845 | 15 | 0.8979 / 0.9089 | 0.9710 / 0.9763 | 0.9919 / 0.9941 | 0.9988 / 0.9976 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1 | 814 / 796 | 14 | 0.9042 / 0.9234 | 0.9582 / 0.9698 | 0.9803 / 0.9874 | 0.9902 / 0.9925 |
| (f) B32 real time run 2 vs run 1 | 796 / 796 | 14 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 860 / 860 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | 857 / 862 | 15 | 0.0105 / 0.0081 | 0.0338 / 0.0325 | 0.0723 / 0.0673 | 0.1739 / 0.1752 |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | 859 / 862 | 15 | 0.0070 / 0.0070 | 0.0326 / 0.0313 | 0.0710 / 0.0708 | 0.1711 / 0.1775 |
| (g) front_stamp B32 vs stock prebuilt node run 1 | 860 / 862 | 15 | 0.0070 / 0.0093 | 0.0326 / 0.0325 | 0.0733 / 0.0708 | 0.1744 / 0.1775 |
| (g) front_stamp B32 vs stock prebuilt node run 2 | 860 / 862 | 15 | 0.0081 / 0.0093 | 0.0326 / 0.0313 | 0.0721 / 0.0719 | 0.1721 / 0.1775 |
| (g) stock timing repeat 2 vs 1 (both loaded) | 857 / 862 | 15 | 0.9860 / 0.9872 | 0.9965 / 0.9965 | 1.0000 / 0.9988 | 1.0000 / 0.9988 |
| (g) stock timing repeat 4 vs 3 (both idle) | 859 / 860 | 15 | 0.9988 / 0.9988 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (g) stock prebuilt node repeat 2 vs 1 | 860 / 860 | 15 | 0.9953 / 0.9953 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |

#### Band counts (one matching) and the strict variant

| pair (B vs A) | band >= 0.1, 0.5 m | band >= 0.2, 0.5 m | band >= 0.2, 1.0 m | strict >= 0.2, 0.5 m | strict >= 0.2, 1.0 m |
| --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) R repeat 2 vs 1 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (b) R vs B32 | 0.9994 / 0.9981 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9942 / 1.0000 | 0.9942 / 1.0000 |
| (c) B16 vs B32 | 0.9845 / 0.9820 | 0.9988 / 0.9977 | 1.0000 / 0.9988 | 0.9814 / 0.9837 | 0.9826 / 0.9849 |
| (d) R vs B16 | 0.9826 / 0.9839 | 0.9988 / 0.9988 | 1.0000 / 1.0000 | 0.9802 / 0.9837 | 0.9814 / 0.9848 |
| (e) R-jpeg q95 vs R | 0.9400 / 0.9573 | 0.9942 / 0.9953 | 0.9977 / 0.9965 | 0.9557 / 0.9681 | 0.9580 / 0.9704 |
| (e) R-jpeg q90 vs R | 0.8845 / 0.9232 | 0.9697 / 0.9680 | 0.9918 / 0.9882 | 0.9230 / 0.9361 | 0.9417 / 0.9550 |
| (e) R-jpeg q95 vs B32 | 0.9399 / 0.9560 | 0.9942 / 0.9953 | 0.9977 / 0.9965 | 0.9524 / 0.9704 | 0.9548 / 0.9728 |
| (e) R-jpeg q90 vs B32 | 0.8857 / 0.9232 | 0.9710 / 0.9692 | 0.9919 / 0.9882 | 0.9211 / 0.9396 | 0.9385 / 0.9574 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1 | 0.9248 / 0.9141 | 0.9582 / 0.9698 | 0.9803 / 0.9849 | 0.9275 / 0.9485 | 0.9423 / 0.9636 |
| (f) B32 real time run 2 vs run 1 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | 0.0352 / 0.0349 | 0.0338 / 0.0313 | 0.0723 / 0.0638 | 0.0187 / 0.0186 | 0.0385 / 0.0383 |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | 0.0331 / 0.0329 | 0.0326 / 0.0313 | 0.0710 / 0.0673 | 0.0175 / 0.0174 | 0.0407 / 0.0406 |
| (g) front_stamp B32 vs stock prebuilt node run 1 | 0.0332 / 0.0329 | 0.0326 / 0.0313 | 0.0733 / 0.0673 | 0.0186 / 0.0186 | 0.0407 / 0.0406 |
| (g) front_stamp B32 vs stock prebuilt node run 2 | 0.0331 / 0.0329 | 0.0326 / 0.0313 | 0.0721 / 0.0684 | 0.0174 / 0.0174 | 0.0407 / 0.0406 |
| (g) stock timing repeat 2 vs 1 (both loaded) | 0.9805 / 0.9798 | 0.9965 / 0.9965 | 1.0000 / 0.9988 | 0.9883 / 0.9826 | 0.9907 / 0.9849 |
| (g) stock timing repeat 4 vs 3 (both idle) | 0.9993 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9988 / 0.9977 | 0.9988 / 0.9977 |
| (g) stock prebuilt node repeat 2 vs 1 | 0.9941 / 0.9922 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9942 / 0.9942 | 0.9942 / 0.9942 |

#### Differences of matched pairs at 0.5 m, band >= 0.1

| pair (B vs A) | matched pairs | score diff p95 / max | centre diff p95 / max (m) | yaw diff p95 (rad) | size relative diff p95 (dim x / y / z) | velocity diff p95 (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 1548 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 1552 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (a) R repeat 2 vs 1 | 1550 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (b) R vs B32 | 1547 | 0.0037 / 0.1238 | 0.0197 / 0.2772 | 0.0092 | 0.0009 / 0.0014 / 0.0008 | 0.0119 |
| (c) B16 vs B32 | 1524 | 0.0214 / 0.4026 | 0.1699 / 0.4478 | 0.0786 | 0.0071 / 0.0094 / 0.0062 | 0.0814 |
| (d) R vs B16 | 1525 | 0.0217 / 0.7370 | 0.1677 / 0.4690 | 0.0772 | 0.0064 / 0.0098 / 0.0061 | 0.0818 |
| (e) R-jpeg q95 vs R | 1457 | 0.0436 / 0.7516 | 0.2800 / 0.4963 | 0.2078 | 0.0166 / 0.0273 / 0.0167 | 0.1989 |
| (e) R-jpeg q90 vs R | 1371 | 0.0653 / 0.6408 | 0.3383 / 0.4927 | 0.3982 | 0.0191 / 0.0323 / 0.0230 | 0.3619 |
| (e) R-jpeg q95 vs B32 | 1455 | 0.0453 / 0.7499 | 0.2761 / 0.4874 | 0.2102 | 0.0166 / 0.0282 / 0.0164 | 0.2092 |
| (e) R-jpeg q90 vs B32 | 1371 | 0.0657 / 0.6435 | 0.3382 / 0.4978 | 0.3976 | 0.0189 / 0.0326 / 0.0238 | 0.3608 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1 | 1340 | 0.0587 / 0.7093 | 0.2696 / 0.4910 | 0.2075 | 0.0266 / 0.0361 / 0.0203 | 0.2327 |
| (f) B32 real time run 2 vs run 1 | 1466 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 1552 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | unrelated lists (card recall 0.035 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host); front_stamp B32 vs stock prebuilt node run 1; front_stamp B32 vs stock prebuilt node run 2 (identical rows) | unrelated lists (card recall 0.033 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) stock timing repeat 2 vs 1 (both loaded) | 1506 | 0.0236 / 0.5673 | 0.1688 / 0.4642 | 0.0583 | 0.0056 / 0.0105 / 0.0053 | 0.0876 |
| (g) stock timing repeat 4 vs 3 (both idle) | 1538 | 0.0020 / 0.0243 | 0.0134 / 0.4003 | 0.0062 | 0.0006 / 0.0011 / 0.0006 | 0.0069 |
| (g) stock prebuilt node repeat 2 vs 1 | 1528 | 0.0098 / 0.3747 | 0.0521 / 0.4022 | 0.0222 | 0.0023 / 0.0035 / 0.0022 | 0.0305 |

#### Differences of matched pairs at 0.5 m, band >= 0.2

| pair (B vs A) | matched pairs | score diff p95 / max | centre diff p95 / max (m) | yaw diff p95 (rad) | size relative diff p95 (dim x / y / z) | velocity diff p95 (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 862 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 860 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (a) R repeat 2 vs 1 | 857 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (b) R vs B32 | 862 | 0.0046 / 0.1238 | 0.0137 / 0.1042 | 0.0075 | 0.0008 / 0.0011 / 0.0005 | 0.0103 |
| (c) B16 vs B32 | 861 | 0.0319 / 0.4026 | 0.1516 / 0.4478 | 0.0689 | 0.0064 / 0.0069 / 0.0048 | 0.0775 |
| (d) R vs B16 | 859 | 0.0261 / 0.6262 | 0.1476 / 0.4475 | 0.0642 | 0.0056 / 0.0070 / 0.0047 | 0.0736 |
| (e) R-jpeg q95 vs R | 852 | 0.0511 / 0.6313 | 0.2437 / 0.4763 | 0.1701 | 0.0161 / 0.0217 / 0.0150 | 0.1736 |
| (e) R-jpeg q90 vs R | 831 | 0.0885 / 0.6408 | 0.2917 / 0.4660 | 0.3039 | 0.0173 / 0.0253 / 0.0164 | 0.3212 |
| (e) R-jpeg q95 vs B32 | 857 | 0.0555 / 0.6301 | 0.2390 / 0.4746 | 0.1745 | 0.0157 / 0.0212 / 0.0149 | 0.1750 |
| (e) R-jpeg q90 vs B32 | 837 | 0.0874 / 0.6435 | 0.2949 / 0.4977 | 0.3042 | 0.0177 / 0.0258 / 0.0163 | 0.3230 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1 | 780 | 0.0848 / 0.7093 | 0.2709 / 0.4910 | 0.1875 | 0.0357 / 0.0383 / 0.0216 | 0.2823 |
| (f) B32 real time run 2 vs run 1 | 796 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 860 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | unrelated lists (card recall 0.035 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host); front_stamp B32 vs stock prebuilt node run 1; front_stamp B32 vs stock prebuilt node run 2 (identical rows) | unrelated lists (card recall 0.033 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) stock timing repeat 2 vs 1 (both loaded) | 854 | 0.0261 / 0.5673 | 0.1567 / 0.3899 | 0.0474 | 0.0044 / 0.0066 / 0.0039 | 0.0748 |
| (g) stock timing repeat 4 vs 3 (both idle) | 859 | 0.0023 / 0.0164 | 0.0091 / 0.4003 | 0.0053 | 0.0005 / 0.0008 / 0.0004 | 0.0068 |
| (g) stock prebuilt node repeat 2 vs 1 | 860 | 0.0132 / 0.3747 | 0.0482 / 0.4022 | 0.0186 | 0.0018 / 0.0030 / 0.0016 | 0.0286 |

#### Labels

| pair (B vs A) | label agreement (class-agnostic matching, 0.5 m) | TRUCK >= 0.1 recall / precision | TRUCK >= 0.2 | UNKNOWN >= 0.1 | UNKNOWN >= 0.2 | label confusions (A -> B) |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 1548 of 1548 = 1.0000 | 1.0000 / 1.0000 (n 105 / 105) | 1.0000 / 1.0000 (n 49 / 49) | 1.0000 / 1.0000 (n 9 / 9) | 1.0000 / 1.0000 (n 7 / 7) | none |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 1552 of 1552 = 1.0000 | 1.0000 / 1.0000 (n 105 / 105) | 1.0000 / 1.0000 (n 48 / 48) | 1.0000 / 1.0000 (n 10 / 10) | 1.0000 / 1.0000 (n 6 / 6) | none |
| (a) R repeat 2 vs 1 | 1550 of 1550 = 1.0000 | 1.0000 / 1.0000 (n 106 / 106) | 1.0000 / 1.0000 (n 49 / 49) | 1.0000 / 1.0000 (n 9 / 9) | 1.0000 / 1.0000 (n 7 / 7) | none |
| (b) R vs B32 | 1547 of 1547 = 1.0000 | 1.0000 / 0.9906 (n 105 / 106) | 1.0000 / 1.0000 (n 49 / 49) | 1.0000 / 1.0000 (n 9 / 9) | 1.0000 / 1.0000 (n 7 / 7) | none |
| (c) B16 vs B32 | 1521 of 1524 = 0.9980 | 0.9905 / 0.9905 (n 105 / 105) | 1.0000 / 1.0000 (n 49 / 48) | 1.0000 / 0.9000 (n 9 / 10) | 1.0000 / 1.0000 (n 7 / 6) | TRUCK -> CAR x1; CAR -> TRUCK x1; BICYCLE -> PEDESTRIAN x1 |
| (d) R vs B16 | 1525 of 1525 = 1.0000 | 1.0000 / 0.9906 (n 105 / 106) | 1.0000 / 1.0000 (n 48 / 49) | 0.9000 / 1.0000 (n 10 / 9) | 1.0000 / 1.0000 (n 6 / 7) | none |
| (e) R-jpeg q95 vs R | 1455 of 1457 = 0.9986 | 0.9151 / 0.9604 (n 106 / 101) | 1.0000 / 1.0000 (n 49 / 50) | 1.0000 / 0.9000 (n 9 / 10) | 1.0000 / 1.0000 (n 7 / 7) | CAR -> TRUCK x1; TRUCK -> CAR x1 |
| (e) R-jpeg q90 vs R | 1367 of 1371 = 0.9971 | 0.7547 / 0.7767 (n 106 / 103) | 0.7959 / 0.8400 (n 49 / 50) | 1.0000 / 1.0000 (n 9 / 9) | 1.0000 / 1.0000 (n 7 / 7) | CAR -> TRUCK x1; TRUCK -> CAR x1; BICYCLE -> PEDESTRIAN x1; PEDESTRIAN -> BICYCLE x1 |
| (e) R-jpeg q95 vs B32 | 1453 of 1455 = 0.9986 | 0.9143 / 0.9505 (n 105 / 101) | 1.0000 / 1.0000 (n 49 / 50) | 1.0000 / 0.9000 (n 9 / 10) | 1.0000 / 1.0000 (n 7 / 7) | CAR -> TRUCK x1; TRUCK -> CAR x1 |
| (e) R-jpeg q90 vs B32 | 1367 of 1371 = 0.9971 | 0.7619 / 0.7767 (n 105 / 103) | 0.7959 / 0.8400 (n 49 / 50) | 1.0000 / 1.0000 (n 9 / 9) | 1.0000 / 1.0000 (n 7 / 7) | CAR -> TRUCK x1; TRUCK -> CAR x1; BICYCLE -> PEDESTRIAN x1; PEDESTRIAN -> BICYCLE x1 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1 | 1339 of 1341 = 0.9985 | 0.8000 / 0.6275 (n 80 / 102) | 0.8205 / 0.8108 (n 39 / 37) | 0.6667 / 0.6667 (n 9 / 9) | 0.7143 / 0.8000 (n 7 / 5) | PEDESTRIAN -> BICYCLE x1; BICYCLE -> PEDESTRIAN x1 |
| (f) B32 real time run 2 vs run 1 | 1466 of 1466 = 1.0000 | 1.0000 / 1.0000 (n 102 / 102) | 1.0000 / 1.0000 (n 37 / 37) | 1.0000 / 1.0000 (n 9 / 9) | 1.0000 / 1.0000 (n 5 / 5) | none |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 1552 of 1552 = 1.0000 | 1.0000 / 1.0000 (n 105 / 105) | 1.0000 / 1.0000 (n 48 / 48) | 1.0000 / 1.0000 (n 10 / 10) | 1.0000 / 1.0000 (n 6 / 6) | none |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | unrelated lists (card recall 0.035 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host); front_stamp B32 vs stock prebuilt node run 1; front_stamp B32 vs stock prebuilt node run 2 (identical rows) | unrelated lists (card recall 0.033 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) stock timing repeat 2 vs 1 (both loaded) | 1504 of 1506 = 0.9987 | 0.9762 / 0.9880 (n 84 / 83) | 1.0000 / 1.0000 (n 45 / 44) | 0.9091 / 0.9091 (n 11 / 11) | 1.0000 / 1.0000 (n 7 / 7) | BICYCLE -> PEDESTRIAN x1; PEDESTRIAN -> BICYCLE x1 |
| (g) stock timing repeat 4 vs 3 (both idle) | 1536 of 1538 = 0.9987 | 1.0000 / 1.0000 (n 85 / 85) | 1.0000 / 1.0000 (n 44 / 44) | 1.0000 / 1.0000 (n 11 / 11) | 1.0000 / 1.0000 (n 7 / 7) | PEDESTRIAN -> BICYCLE x1; BICYCLE -> PEDESTRIAN x1 |
| (g) stock prebuilt node repeat 2 vs 1 | 1528 of 1528 = 1.0000 | 1.0000 / 0.9882 (n 84 / 85) | 1.0000 / 1.0000 (n 44 / 44) | 1.0000 / 1.0000 (n 11 / 11) | 1.0000 / 1.0000 (n 6 / 7) | none |

#### Frame 0 alone, outputs 1 and later, common displacement (B minus A)

| pair (B vs A) | frame 0 objects A / B | frame 0, band >= 0.1 (0.5 m) | frame 0, band >= 0.2 (0.5 m) | frame 0, band >= 0.2 (1.0 m) | frame 0 centre diff max (m) | outputs 1 and later, band >= 0.2 (0.5 m) | common displacement: largest per-frame abs dx / abs dy (m) | median over frames of the per-frame dx / dy (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 79 / 79 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (a) R repeat 2 vs 1 | 79 / 79 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (b) R vs B32 | 79 / 79 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0396 | 1.0000 / 1.0000 | 0.0010 / 0.0015 | 0.00017 / -0.00012 |
| (c) B16 vs B32 | 79 / 77 | 0.9747 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.3574 | 0.9988 / 0.9976 | 0.0125 / 0.0094 | 0.00156 / 0.00038 |
| (d) R vs B16 | 77 / 79 | 1.0000 / 0.9747 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.3424 | 0.9988 / 0.9988 | 0.0119 / 0.0089 | -0.00091 / -0.00207 |
| (e) R-jpeg q95 vs R | 79 / 72 | 0.8861 / 0.9722 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.4765 | 0.9940 / 0.9951 | 0.0180 / 0.0225 | -0.00109 / -0.00386 |
| (e) R-jpeg q90 vs R | 79 / 66 | 0.7975 / 0.9545 | 1.0000 / 0.9706 | 1.0000 / 1.0000 | 0.4927 | 0.9686 / 0.9679 | 0.0138 / 0.0161 | 0.00270 / -0.00684 |
| (e) R-jpeg q95 vs B32 | 79 / 72 | 0.8861 / 0.9722 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.4618 | 0.9940 / 0.9951 | 0.0159 / 0.0225 | -0.00117 / -0.00570 |
| (e) R-jpeg q90 vs B32 | 79 / 66 | 0.7975 / 0.9545 | 1.0000 / 0.9706 | 1.0000 / 1.0000 | 0.4978 | 0.9700 / 0.9692 | 0.0136 / 0.0203 | 0.00389 / -0.00674 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1 | 79 / 79 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 0.9566 / 0.9687 | 0.0181 / 0.0687 | 0.00000 / -0.00007 |
| (f) B32 real time run 2 vs run 1 | 79 / 79 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | unrelated lists (card recall 0.035 at 0.5 m): see the shift table | - | - | - | - | - | - | - |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host); front_stamp B32 vs stock prebuilt node run 1; front_stamp B32 vs stock prebuilt node run 2 (identical rows) | unrelated lists (card recall 0.033 at 0.5 m): see the shift table | - | - | - | - | - | - | - |
| (g) stock timing repeat 2 vs 1 (both loaded) | 67 / 67 | 0.9701 / 0.9701 | 0.9600 / 0.9615 | 1.0000 / 1.0000 | 0.3266 | 0.9976 / 0.9976 | 0.0099 / 0.1269 | 0.00008 / 0.01666 |
| (g) stock timing repeat 4 vs 3 (both idle) | 69 / 69 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.4003 | 1.0000 / 1.0000 | 0.0005 / 0.0040 | -0.00016 / 0.00328 |
| (g) stock prebuilt node repeat 2 vs 1 | 69 / 69 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.1698 | 1.0000 / 1.0000 | 0.0015 / 0.0243 | 0.00048 / -0.01360 |

#### Per-output-index agreement (band >= 0.2, 0.5 m, one matching, recall / precision)

| output index | R vs B32 | B16 vs B32 | R vs B16 | R-jpeg q95 vs R |
| --- | --- | --- | --- | --- |
| 0 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 1 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 2 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.983 / 0.983 |
| 3 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 4 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.985 / 1.000 |
| 6 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.968 / 0.984 |
| 7 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 8 | 1.000 / 1.000 | 1.000 / 1.000 | 0.982 / 0.982 | 1.000 / 1.000 |
| 9 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 10 | 1.000 / 1.000 | 1.000 / 0.982 | 1.000 / 1.000 | 0.982 / 0.965 |
| 11 | 1.000 / 1.000 | 0.984 / 0.984 | 1.000 / 1.000 | 1.000 / 1.000 |
| 12 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 13 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 14 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

#### Per-output-index agreement (band >= 0.1, 0.5 m, recall / precision)

| output index | R vs B32 | B16 vs B32 | R vs B16 | R-jpeg q95 vs R |
| --- | --- | --- | --- | --- |
| 0 | 1.000 / 1.000 | 0.975 / 1.000 | 1.000 / 0.975 | 0.886 / 0.972 |
| 1 | 0.990 / 1.000 | 0.980 / 0.980 | 0.970 / 0.980 | 0.949 / 0.979 |
| 2 | 1.000 / 0.991 | 1.000 / 0.982 | 0.991 / 1.000 | 0.973 / 0.948 |
| 3 | 1.000 / 1.000 | 0.992 / 0.975 | 0.975 / 0.992 | 0.950 / 0.958 |
| 4 | 1.000 / 1.000 | 1.000 / 0.991 | 0.991 / 1.000 | 0.945 / 0.981 |
| 5 | 1.000 / 1.000 | 0.982 / 0.973 | 0.973 / 0.982 | 0.927 / 0.919 |
| 6 | 1.000 / 0.991 | 0.955 / 0.982 | 0.991 / 0.956 | 0.912 / 0.928 |
| 7 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.922 / 0.969 |
| 8 | 1.000 / 1.000 | 0.990 / 0.969 | 0.959 / 0.979 | 0.958 / 0.968 |
| 9 | 1.000 / 1.000 | 0.964 / 0.982 | 0.982 / 0.964 | 0.964 / 0.947 |
| 10 | 1.000 / 1.000 | 0.966 / 0.957 | 0.957 / 0.966 | 0.922 / 0.939 |
| 11 | 1.000 / 0.990 | 0.990 / 0.990 | 1.000 / 0.990 | 0.981 / 0.981 |
| 12 | 1.000 / 1.000 | 0.978 / 0.989 | 0.989 / 0.978 | 0.935 / 0.978 |
| 13 | 1.000 / 1.000 | 1.000 / 0.979 | 0.979 / 1.000 | 0.936 / 0.957 |
| 14 | 1.000 / 1.000 | 1.000 / 0.989 | 0.989 / 1.000 | 0.924 / 0.955 |

#### Common displacement per output index (median dx / dy of the matched pairs, B minus A, band >= 0.1, 0.5 m)

| output index | R vs B32 (dx / dy, mm) | B16 vs B32 (dx / dy, mm) | R vs B16 (dx / dy, mm) | R-jpeg q95 vs R (dx / dy, mm) |
| --- | --- | --- | --- | --- |
| 0 | -0.3 / -0.6 | 3.9 / 1.5 | -4.3 / -5.2 | 12.5 / -3.9 |
| 1 | 1.0 / -1.5 | -0.9 / -8.2 | 4.7 / 6.2 | 0.4 / 2.8 |
| 2 | 0.5 / -0.1 | -3.6 / 1.4 | 4.6 / -2.1 | 0.4 / -5.0 |
| 3 | 0.6 / -0.4 | 2.8 / -3.1 | -2.1 / -3.6 | -6.1 / -6.8 |
| 4 | 0.4 / -0.8 | 4.1 / -1.6 | -4.7 / 1.3 | -2.4 / -3.0 |
| 5 | 0.4 / -0.4 | 12.1 / 0.4 | -11.8 / 0.8 | 2.8 / 2.4 |
| 6 | 0.2 / 0.1 | -0.6 / -3.0 | 3.5 / 2.9 | -18.0 / -0.9 |
| 7 | 0.2 / -0.3 | 3.4 / 2.3 | -4.7 / -2.7 | -3.8 / -8.9 |
| 8 | 0.5 / -0.0 | -10.6 / 5.1 | 8.2 / -4.8 | -7.5 / -7.0 |
| 9 | 0.1 / 0.1 | 0.2 / -4.8 | 5.8 / 1.3 | 2.7 / -18.1 |
| 10 | -0.0 / 0.1 | 10.3 / 5.5 | -11.3 / -6.4 | -6.5 / -5.0 |
| 11 | -0.5 / -0.4 | -5.4 / -5.1 | 5.8 / 1.3 | 2.5 / 4.2 |
| 12 | -0.1 / -0.0 | 12.5 / 7.7 | -11.9 / -8.9 | -13.0 / 2.2 |
| 13 | 0.2 / 0.2 | -0.9 / 4.2 | 1.7 / -5.0 | -1.1 / -22.5 |
| 14 | -0.4 / 0.1 | 1.6 / -9.4 | -0.9 / 6.3 | 2.6 / 6.0 |

#### Real-time cells against the rate 0.5 cells (front_stamp)

| engine | rate | host | cells | outputs per cell | host load | period n | output period median / p95 / p99 / max (ms) | first callback per cell (ms) | later callbacks (n; median / p95 / p99 / max, ms) | callbacks over 500 ms | nominal wall period of an output (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp16 | 0.5 | loaded | H1, H2, H3 | 15, 15, 15 | 16.3, 16.4, 17.5 | 42 | 996.7 / 1058.3 / 1064.9 / 1064.9 | 457, 484, 481 | 42; 265.1 / 315.0 / 341.5 / 341.5 | 0 | 1000.1 |
| fp16 | 1.0 | loaded | HR1, HR2 | 15, 15 | 17.7, 16.7 | 28 | 499.6 / 558.2 / 596.1 / 596.1 | 494, 493 | 28; 273.9 / 321.9 / 329.5 / 329.5 | 0 | 500.1 |
| fp32 | 0.5 | idle | F4, F5 | 15, 15 | 1.6, 1.7 | 28 | 999.7 / 1015.1 / 1016.9 / 1016.9 | 351, 355 | 28; 187.8 / 199.4 / 201.5 / 201.5 | 0 | 1000.1 |
| fp32 | 0.5 | loaded | F1, F2, F3 | 15, 15, 15 | 17.9, 16.8, 16.3 | 42 | 989.0 / 1056.7 / 1126.3 / 1126.3 | 621, 562, 496 | 42; 294.0 / 338.6 / 341.8 / 341.8 | 2 | 1000.1 |
| fp32 | 1.0 | loaded | FR1, FR2 | 14, 14 | 17.1, 17.2 | 26 | 503.3 / 719.4 / 770.2 / 770.2 | 561, 602 | 26; 293.2 / 325.9 / 326.1 / 326.1 | 2 | 500.1 |

#### Callback time and engine-only time of the TensorRT node

| timing source | engine | rate | host | cells | first callback per cell (ms) | later callbacks n | later callbacks median / p95 / p99 / max (ms) | pre-processing median (ms) | engine call 'TRT Engine' first per cell (ms) | later engine calls median / p95 / p99 / max (ms) | host load per cell |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| front_stamp | fp16 | 0.5 | loaded | H1, H2, H3 | 457, 484, 481 | 42 | 265.1 / 315.0 / 341.5 / 341.5 | 201.0 | 91.0, 93.3, 107.5 | 27.0 / 30.6 / 37.0 / 37.0 | 16.3, 16.4, 17.5 |
| front_stamp | fp16 | 1.0 | loaded | HR1, HR2 | 494, 493 | 28 | 273.9 / 321.9 / 329.5 / 329.5 | 210.5 | 100.0, 129.6 | 26.9 / 29.7 / 30.4 / 30.4 | 17.7, 16.7 |
| front_stamp | fp32 | 0.5 | idle | F4, F5 | 351, 355 | 28 | 187.8 / 199.4 / 201.5 / 201.5 | 117.0 | 119.5, 120.6 | 45.8 / 47.1 / 47.2 / 47.2 | 1.6, 1.7 |
| front_stamp | fp32 | 0.5 | loaded | F1, F2, F3 | 621, 562, 496 | 42 | 294.0 / 338.6 / 341.8 / 341.8 | 202.5 | 179.3, 175.7, 166.1 | 47.9 / 52.2 / 54.8 / 54.8 | 17.9, 16.8, 16.3 |
| front_stamp | fp32 | 1.0 | loaded | FR1, FR2 | 561, 602 | 26 | 293.2 / 325.9 / 326.1 / 326.1 | 209.0 | 191.9, 187.7 | 48.4 / 52.1 / 55.1 / 55.1 | 17.1, 17.2 |
| stock timing (now), patched node | fp32 | 0.5 | idle | N3, N4 | 445, 448 | 28 | 284.1 / 298.8 / 302.5 / 302.5 | 217.0 | 122.3, 121.8 | 44.7 / 47.0 / 47.2 / 47.2 | 1.8, 1.4 |
| stock timing (now), patched node | fp32 | 0.5 | loaded | N1, N2 | 663, 659 | 28 | 390.9 / 425.5 / 431.9 / 431.9 | 305.0 | 216.6, 174.0 | 49.4 / 52.8 / 53.5 / 53.5 | 16.7, 17.7 |
| stock prebuilt node | fp32 | 0.5 | idle | S1, S2 | 452, 456 | 28 | 285.7 / 294.9 / 296.4 / 296.4 | 217.5 | 119.5, 122.7 | 45.8 / 47.2 / 47.4 / 47.4 | 1.8, 1.4 |

#### Stock timing against front_stamp: one translation per frame removed

| id | pair (B vs A, A moved onto B) | frames | shift per frame min / median / p95 / max (m) | median dx / dy (m) | recall / precision before the shift (band >= 0.1, 0.5 m, one matching) | after the shift (>= 0.1) | after the shift (>= 0.2) | centre diff after the shift median / p95 / max (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g1_fs_vs_now1 | F1 vs N1 | 15 | 5.20 / 5.56 / 5.77 / 5.84 | -0.000 / 5.564 | 0.0352 / 0.0349 | 0.4225 / 0.4193 | 0.5939 / 0.5789 | 0.217 / 0.471 / 0.498 |
| g1_fs_vs_now3 | F1 vs N3 | 15 | 5.15 / 5.54 / 5.74 / 8.76 | 0.007 / 5.526 | 0.0331 / 0.0329 | 0.4191 / 0.4167 | 0.5856 / 0.5754 | 0.211 / 0.463 / 0.498 |
| g1_fs_vs_stock1 | F1 vs S1 | 15 | 5.09 / 5.54 / 5.71 / 5.72 | 0.003 / 5.503 | 0.0332 / 0.0329 | 0.4209 / 0.4180 | 0.5930 / 0.5777 | 0.219 / 0.470 / 0.500 |
| g1_fs_vs_stock2 | F1 vs S2 | 15 | 5.14 / 5.54 / 5.74 / 8.75 | -0.002 / 5.520 | 0.0331 / 0.0329 | 0.4175 / 0.4154 | 0.5826 / 0.5719 | 0.210 / 0.463 / 0.499 |
| control_now_r2 | N2 vs N1 | 15 | 0.02 / 0.03 / 0.14 / 0.15 | 0.001 / 0.021 | 0.9805 / 0.9798 | 0.9805 / 0.9798 | 0.9965 / 0.9965 | 0.024 / 0.149 / 0.444 |
| control_now_r4 | N4 vs N3 | 15 | 0.00 / 0.00 / 0.01 / 0.01 | -0.000 / 0.004 | 0.9993 / 1.0000 | 0.9994 / 1.0000 | 1.0000 / 1.0000 | 0.002 / 0.013 / 0.400 |
| control_b16_vs_b32 | H1 vs F1 | 15 | 0.00 / 0.01 / 0.02 / 0.02 | -0.002 / -0.003 | 0.9845 / 0.9820 | 0.9851 / 0.9826 | 1.0000 / 0.9988 | 0.052 / 0.172 / 0.484 |

### Bag 090

Engine md5 per engine (identical in every cell of an engine: True): {"fp32": ["67575824b4c054fc93860f3d0f6907e7"], "fp16": ["4d1e6a60e06d323a023fd82e47d1a336"]}. In-process card rule equals compare.json at 0.2 for 25 of 25 pairs.

#### Runs used

| label | cell or run | engine | rate | ref_time source | outputs (frames) | objects | host load (regime) | first callback (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | fs_fp32_r1 | fp32 | 0.5 | front_stamp | 15 | 1512 | 17.4 (loaded) | 544 |
| F2 | fs_fp32_r2 | fp32 | 0.5 | front_stamp | 15 | 1512 | 18.4 (loaded) | 534 |
| F3 | fs_fp32_r3 | fp32 | 0.5 | front_stamp | 15 | 1512 | 10.9 (loaded) | 569 |
| F4 | fs_fp32_r4 | fp32 | 0.5 | front_stamp | 15 | 1512 | 1.7 (idle) | 353 |
| F5 | fs_fp32_r5 | fp32 | 0.5 | front_stamp | 15 | 1512 | 2.5 (idle) | 345 |
| H1 | fs_fp16_r1 | fp16 | 0.5 | front_stamp | 15 | 1518 | 7.0 (loaded) | 316 |
| H2 | fs_fp16_r2 | fp16 | 0.5 | front_stamp | 15 | 1518 | 3.2 (idle) | 297 |
| H3 | fs_fp16_r3 | fp16 | 0.5 | front_stamp | 15 | 1518 | 2.3 (idle) | 315 |
| FR1 | fs_fp32_rt1 | fp32 | 1.0 | front_stamp | 15 | 1512 | 2.1 (idle) | 350 |
| FR2 | fs_fp32_rt2 | fp32 | 1.0 | front_stamp | 15 | 1512 | 2.1 (idle) | 353 |
| HR1 | fs_fp16_rt1 | fp16 | 1.0 | front_stamp | 15 | 1518 | 2.0 (idle) | 309 |
| HR2 | fs_fp16_rt2 | fp16 | 1.0 | front_stamp | 15 | 1518 | 1.7 (idle) | 301 |
| N1 | now_fp32_r1 | fp32 | 0.5 | default (now) | 15 | 1453 | 16.8 (loaded) | 513 |
| N2 | now_fp32_r2 | fp32 | 0.5 | default (now) | 15 | 1454 | 16.2 (loaded) | 627 |
| N3 | now_fp32_r3 | fp32 | 0.5 | default (now) | 15 | 1455 | 1.6 (idle) | 448 |
| N4 | now_fp32_r4 | fp32 | 0.5 | default (now) | 15 | 1454 | 2.3 (idle) | 449 |
| S1 | stock_fp32_r1 | fp32 | 0.5 | default (now) | 15 | 1451 | 1.7 (idle) | 454 |
| S2 | stock_fp32_r2 | fp32 | 0.5 | default (now) | 15 | 1452 | 1.9 (idle) | 456 |
| R | ref_front/lossless | fp32 CPU reference | - | front_stamp | 15 | - | - | - |
| R2 | ref_front/lossless_r2 | fp32 CPU reference | - | front_stamp | 15 | - | - | - |
| RJ95 | ref_front/jpeg_q95 | fp32 CPU reference | - | front_stamp | 15 | - | - | - |
| RJ90 | ref_front/jpeg_q90 | fp32 CPU reference | - | front_stamp | 15 | - | - | - |

#### Determinism of repeats

| group | cells | pairs with every frame bit-equal | frames bit-equal | serialized messages byte-equal |
| --- | --- | --- | --- | --- |
| fs_fp16_rate0.5 | H1, H2, H3 | 3 of 3 | 45 of 45 | 45 of 45 |
| fs_fp16_rate1.0 | HR1, HR2 | 1 of 1 | 15 of 15 | 15 of 15 |
| fs_fp16_rate1.0_vs_rate0.5 | H1, HR1, HR2 | 2 of 2 | 30 of 30 | 30 of 30 |
| fs_fp32_rate0.5 | F1, F2, F3, F4, F5 | 10 of 10 | 150 of 150 | 150 of 150 |
| fs_fp32_rate1.0 | FR1, FR2 | 1 of 1 | 15 of 15 | 15 of 15 |
| fs_fp32_rate1.0_vs_rate0.5 | F1, FR1, FR2 | 2 of 2 | 30 of 30 | 30 of 30 |
| now_fp32_rate0.5 | N1, N2, N3, N4 | 0 of 6 | 0 of 90 | 0 of 90 |
| ref_lossless_rate_n/a | R, R2 | 1 of 1 | 15 of 15 | n/a (run file) |
| stock_fp32_rate0.5 | S1, S2 | 0 of 1 | 0 of 15 | 0 of 15 |

#### Recall / precision, card rule, band >= 0.1 (every object)

| pair (B vs A) | objects A / B | frames paired | 0.25 m recall / precision | 0.5 m (primary) | 1.0 m | 2.0 m |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 1512 / 1512 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 1518 / 1518 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) R repeat 2 vs 1 | 1513 / 1513 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (b) R vs B32 | 1512 / 1513 | 15 | 0.9980 / 0.9974 | 0.9980 / 0.9974 | 0.9980 / 0.9974 | 0.9980 / 0.9974 |
| (c) B16 vs B32 | 1512 / 1518 | 15 | 0.9755 / 0.9704 | 0.9848 / 0.9809 | 0.9874 / 0.9835 | 0.9874 / 0.9835 |
| (d) R vs B16 | 1518 / 1513 | 15 | 0.9697 / 0.9736 | 0.9802 / 0.9841 | 0.9835 / 0.9868 | 0.9835 / 0.9868 |
| (e) R-jpeg q95 vs R | 1513 / 1493 | 15 | 0.8843 / 0.8942 | 0.9385 / 0.9484 | 0.9484 / 0.9598 | 0.9498 / 0.9632 |
| (e) R-jpeg q90 vs R | 1513 / 1503 | 15 | 0.7984 / 0.8031 | 0.9187 / 0.9248 | 0.9405 / 0.9454 | 0.9451 / 0.9514 |
| (e) R-jpeg q95 vs B32 | 1512 / 1493 | 15 | 0.8856 / 0.8962 | 0.9398 / 0.9498 | 0.9504 / 0.9612 | 0.9517 / 0.9645 |
| (e) R-jpeg q90 vs B32 | 1512 / 1503 | 15 | 0.7996 / 0.8037 | 0.9213 / 0.9261 | 0.9411 / 0.9454 | 0.9458 / 0.9514 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1; B32 real time run 2 vs run 1 (identical rows) | 1512 / 1512 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 1518 / 1518 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | 1453 / 1512 | 15 | 0.0076 / 0.0073 | 0.0372 / 0.0357 | 0.0991 / 0.0959 | 0.2147 / 0.2070 |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | 1455 / 1512 | 15 | 0.0089 / 0.0086 | 0.0357 / 0.0344 | 0.0969 / 0.0933 | 0.2137 / 0.2044 |
| (g) front_stamp B32 vs stock prebuilt node run 1 | 1451 / 1512 | 15 | 0.0090 / 0.0086 | 0.0324 / 0.0311 | 0.1027 / 0.0992 | 0.2143 / 0.2044 |
| (g) front_stamp B32 vs stock prebuilt node run 2 | 1452 / 1512 | 15 | 0.0076 / 0.0073 | 0.0351 / 0.0337 | 0.1026 / 0.0992 | 0.2135 / 0.2044 |
| (g) stock timing repeat 2 vs 1 (both loaded) | 1453 / 1454 | 15 | 0.9429 / 0.9422 | 0.9725 / 0.9718 | 0.9787 / 0.9787 | 0.9807 / 0.9801 |
| (g) stock timing repeat 4 vs 3 (both idle) | 1455 / 1454 | 15 | 0.9966 / 0.9972 | 0.9979 / 0.9986 | 0.9979 / 0.9986 | 0.9979 / 0.9986 |
| (g) stock prebuilt node repeat 2 vs 1 | 1451 / 1452 | 15 | 0.9897 / 0.9890 | 0.9938 / 0.9931 | 0.9938 / 0.9931 | 0.9945 / 0.9931 |

#### Recall / precision, card rule, band >= 0.2

| pair (B vs A) | objects A / B | frames paired | 0.25 m recall / precision | 0.5 m (primary) | 1.0 m | 2.0 m |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 700 / 700 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 702 / 702 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) R repeat 2 vs 1 | 702 / 702 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (b) R vs B32 | 700 / 702 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (c) B16 vs B32 | 700 / 702 | 15 | 0.9957 / 0.9900 | 0.9971 / 0.9929 | 1.0000 / 0.9972 | 1.0000 / 0.9972 |
| (d) R vs B16 | 702 / 702 | 15 | 0.9900 / 0.9957 | 0.9915 / 0.9972 | 0.9972 / 1.0000 | 0.9972 / 1.0000 |
| (e) R-jpeg q95 vs R | 702 / 699 | 15 | 0.9630 / 0.9657 | 0.9957 / 0.9943 | 0.9986 / 0.9986 | 1.0000 / 0.9986 |
| (e) R-jpeg q90 vs R | 702 / 706 | 15 | 0.9160 / 0.9150 | 0.9858 / 0.9887 | 0.9972 / 0.9958 | 1.0000 / 1.0000 |
| (e) R-jpeg q95 vs B32 | 700 / 699 | 15 | 0.9629 / 0.9671 | 0.9943 / 0.9928 | 0.9986 / 0.9986 | 1.0000 / 0.9986 |
| (e) R-jpeg q90 vs B32 | 700 / 706 | 15 | 0.9157 / 0.9178 | 0.9857 / 0.9887 | 0.9971 / 0.9958 | 1.0000 / 1.0000 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1; B32 real time run 2 vs run 1 (identical rows) | 700 / 700 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 702 / 702 | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | 677 / 700 | 15 | 0.0148 / 0.0114 | 0.0532 / 0.0486 | 0.1507 / 0.1414 | 0.3028 / 0.3014 |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | 676 / 700 | 15 | 0.0163 / 0.0114 | 0.0533 / 0.0457 | 0.1509 / 0.1400 | 0.3018 / 0.2986 |
| (g) front_stamp B32 vs stock prebuilt node run 1 | 673 / 700 | 15 | 0.0163 / 0.0114 | 0.0475 / 0.0414 | 0.1560 / 0.1471 | 0.3046 / 0.2971 |
| (g) front_stamp B32 vs stock prebuilt node run 2 | 675 / 700 | 15 | 0.0133 / 0.0114 | 0.0504 / 0.0429 | 0.1570 / 0.1471 | 0.3022 / 0.2971 |
| (g) stock timing repeat 2 vs 1 (both loaded) | 677 / 673 | 15 | 0.9631 / 0.9658 | 0.9897 / 0.9911 | 0.9941 / 0.9985 | 0.9956 / 0.9985 |
| (g) stock timing repeat 4 vs 3 (both idle) | 676 / 677 | 15 | 0.9985 / 0.9985 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (g) stock prebuilt node repeat 2 vs 1 | 673 / 675 | 15 | 0.9941 / 0.9956 | 0.9970 / 0.9970 | 0.9970 / 0.9985 | 0.9985 / 0.9985 |

#### Band counts (one matching) and the strict variant

| pair (B vs A) | band >= 0.1, 0.5 m | band >= 0.2, 0.5 m | band >= 0.2, 1.0 m | strict >= 0.2, 0.5 m | strict >= 0.2, 1.0 m |
| --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (a) R repeat 2 vs 1 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (b) R vs B32 | 0.9980 / 0.9974 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9986 / 0.9957 | 0.9986 / 0.9957 |
| (c) B16 vs B32 | 0.9848 / 0.9809 | 0.9971 / 0.9915 | 1.0000 / 0.9957 | 0.9843 / 0.9815 | 0.9871 / 0.9843 |
| (d) R vs B16 | 0.9802 / 0.9835 | 0.9915 / 0.9972 | 0.9972 / 1.0000 | 0.9843 / 0.9843 | 0.9872 / 0.9872 |
| (e) R-jpeg q95 vs R | 0.9385 / 0.9511 | 0.9957 / 0.9914 | 0.9986 / 0.9943 | 0.9644 / 0.9685 | 0.9672 / 0.9714 |
| (e) R-jpeg q90 vs R | 0.9187 / 0.9248 | 0.9858 / 0.9858 | 0.9972 / 0.9958 | 0.9573 / 0.9518 | 0.9658 / 0.9603 |
| (e) R-jpeg q95 vs B32 | 0.9398 / 0.9518 | 0.9943 / 0.9900 | 0.9986 / 0.9943 | 0.9643 / 0.9657 | 0.9686 / 0.9700 |
| (e) R-jpeg q90 vs B32 | 0.9213 / 0.9268 | 0.9857 / 0.9873 | 0.9971 / 0.9958 | 0.9586 / 0.9504 | 0.9671 / 0.9589 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1; B32 real time run 2 vs run 1 (identical rows) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | 0.0372 / 0.0357 | 0.0532 / 0.0486 | 0.1507 / 0.1343 | 0.0369 / 0.0357 | 0.1108 / 0.1071 |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | 0.0357 / 0.0344 | 0.0533 / 0.0457 | 0.1509 / 0.1343 | 0.0370 / 0.0357 | 0.1139 / 0.1100 |
| (g) front_stamp B32 vs stock prebuilt node run 1 | 0.0324 / 0.0311 | 0.0475 / 0.0414 | 0.1560 / 0.1414 | 0.0342 / 0.0329 | 0.1159 / 0.1114 |
| (g) front_stamp B32 vs stock prebuilt node run 2 | 0.0351 / 0.0337 | 0.0504 / 0.0429 | 0.1570 / 0.1414 | 0.0341 / 0.0329 | 0.1170 / 0.1129 |
| (g) stock timing repeat 2 vs 1 (both loaded) | 0.9725 / 0.9718 | 0.9897 / 0.9911 | 0.9941 / 0.9970 | 0.9645 / 0.9703 | 0.9690 / 0.9747 |
| (g) stock timing repeat 4 vs 3 (both idle) | 0.9979 / 0.9986 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9970 / 0.9956 | 0.9970 / 0.9956 |
| (g) stock prebuilt node repeat 2 vs 1 | 0.9938 / 0.9931 | 0.9970 / 0.9956 | 0.9970 / 0.9956 | 0.9911 / 0.9881 | 0.9911 / 0.9881 |

#### Differences of matched pairs at 0.5 m, band >= 0.1

| pair (B vs A) | matched pairs | score diff p95 / max | centre diff p95 / max (m) | yaw diff p95 (rad) | size relative diff p95 (dim x / y / z) | velocity diff p95 (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 1512 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 1518 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (a) R repeat 2 vs 1 | 1513 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (b) R vs B32 | 1509 | 0.0027 / 0.1463 | 0.0171 / 0.1267 | 0.0059 | 0.0005 / 0.0010 / 0.0007 | 0.0053 |
| (c) B16 vs B32 | 1489 | 0.0166 / 0.4709 | 0.1653 / 0.3997 | 0.0451 | 0.0038 / 0.0067 / 0.0057 | 0.0506 |
| (d) R vs B16 | 1488 | 0.0172 / 0.4698 | 0.1669 / 0.4039 | 0.0433 | 0.0039 / 0.0069 / 0.0056 | 0.0521 |
| (e) R-jpeg q95 vs R | 1420 | 0.0334 / 0.2648 | 0.2684 / 0.4980 | 0.1578 | 0.0105 / 0.0207 / 0.0151 | 0.1511 |
| (e) R-jpeg q90 vs R | 1390 | 0.0447 / 0.5113 | 0.3415 / 0.4885 | 0.2142 | 0.0147 / 0.0275 / 0.0206 | 0.2033 |
| (e) R-jpeg q95 vs B32 | 1421 | 0.0337 / 0.2505 | 0.2713 / 0.4911 | 0.1607 | 0.0105 / 0.0204 / 0.0151 | 0.1528 |
| (e) R-jpeg q90 vs B32 | 1393 | 0.0437 / 0.5125 | 0.3394 / 0.4955 | 0.2034 | 0.0148 / 0.0269 / 0.0204 | 0.1922 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1; B32 real time run 2 vs run 1 (identical rows) | 1512 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 1518 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | unrelated lists (card recall 0.037 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | unrelated lists (card recall 0.036 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock prebuilt node run 1 | unrelated lists (card recall 0.032 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock prebuilt node run 2 | unrelated lists (card recall 0.035 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) stock timing repeat 2 vs 1 (both loaded) | 1413 | 0.0345 / 0.5386 | 0.2273 / 0.4824 | 0.0581 | 0.0056 / 0.0086 / 0.0081 | 0.0655 |
| (g) stock timing repeat 4 vs 3 (both idle) | 1452 | 0.0045 / 0.0914 | 0.0510 / 0.2656 | 0.0088 | 0.0010 / 0.0014 / 0.0014 | 0.0059 |
| (g) stock prebuilt node repeat 2 vs 1 | 1442 | 0.0123 / 0.4398 | 0.1049 / 0.4238 | 0.0261 | 0.0025 / 0.0038 / 0.0032 | 0.0067 |

#### Differences of matched pairs at 0.5 m, band >= 0.2

| pair (B vs A) | matched pairs | score diff p95 / max | centre diff p95 / max (m) | yaw diff p95 (rad) | size relative diff p95 (dim x / y / z) | velocity diff p95 (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 700 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 702 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (a) R repeat 2 vs 1 | 702 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (b) R vs B32 | 700 | 0.0034 / 0.1463 | 0.0114 / 0.1267 | 0.0026 | 0.0003 / 0.0006 / 0.0005 | 0.0038 |
| (c) B16 vs B32 | 698 | 0.0195 / 0.4709 | 0.1384 / 0.2635 | 0.0230 | 0.0029 / 0.0045 / 0.0036 | 0.0462 |
| (d) R vs B16 | 696 | 0.0202 / 0.4698 | 0.1406 / 0.3387 | 0.0232 | 0.0028 / 0.0041 / 0.0034 | 0.0481 |
| (e) R-jpeg q95 vs R | 699 | 0.0391 / 0.2648 | 0.2079 / 0.4980 | 0.0807 | 0.0066 / 0.0105 / 0.0103 | 0.1251 |
| (e) R-jpeg q90 vs R | 692 | 0.0626 / 0.5113 | 0.2740 / 0.4800 | 0.1104 | 0.0078 / 0.0135 / 0.0132 | 0.1439 |
| (e) R-jpeg q95 vs B32 | 696 | 0.0395 / 0.2505 | 0.2056 / 0.4911 | 0.0814 | 0.0067 / 0.0109 / 0.0098 | 0.1112 |
| (e) R-jpeg q90 vs B32 | 690 | 0.0629 / 0.5125 | 0.2749 / 0.4824 | 0.1101 | 0.0079 / 0.0137 / 0.0133 | 0.1397 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1; B32 real time run 2 vs run 1 (identical rows) | 700 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 702 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | unrelated lists (card recall 0.037 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | unrelated lists (card recall 0.036 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock prebuilt node run 1 | unrelated lists (card recall 0.032 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock prebuilt node run 2 | unrelated lists (card recall 0.035 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) stock timing repeat 2 vs 1 (both loaded) | 670 | 0.0507 / 0.5386 | 0.2308 / 0.3738 | 0.0397 | 0.0049 / 0.0080 / 0.0075 | 0.0700 |
| (g) stock timing repeat 4 vs 3 (both idle) | 676 | 0.0069 / 0.0914 | 0.0602 / 0.2656 | 0.0060 | 0.0008 / 0.0009 / 0.0012 | 0.0062 |
| (g) stock prebuilt node repeat 2 vs 1 | 671 | 0.0172 / 0.4398 | 0.1002 / 0.4238 | 0.0209 | 0.0021 / 0.0028 / 0.0031 | 0.0121 |

#### Labels

| pair (B vs A) | label agreement (class-agnostic matching, 0.5 m) | TRUCK >= 0.1 recall / precision | TRUCK >= 0.2 | UNKNOWN >= 0.1 | UNKNOWN >= 0.2 | label confusions (A -> B) |
| --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 1512 of 1512 = 1.0000 | 1.0000 / 1.0000 (n 248 / 248) | 1.0000 / 1.0000 (n 41 / 41) | 1.0000 / 1.0000 (n 4 / 4) | - / - (n 0 / 0) | none |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 1518 of 1518 = 1.0000 | 1.0000 / 1.0000 (n 246 / 246) | 1.0000 / 1.0000 (n 40 / 40) | 1.0000 / 1.0000 (n 4 / 4) | - / - (n 0 / 0) | none |
| (a) R repeat 2 vs 1 | 1513 of 1513 = 1.0000 | 1.0000 / 1.0000 (n 245 / 245) | 1.0000 / 1.0000 (n 41 / 41) | 1.0000 / 1.0000 (n 5 / 5) | - / - (n 0 / 0) | none |
| (b) R vs B32 | 1507 of 1509 = 0.9987 | 0.9879 / 1.0000 (n 248 / 245) | 1.0000 / 1.0000 (n 41 / 41) | 1.0000 / 0.8000 (n 4 / 5) | - / - (n 0 / 0) | TRUCK -> CAR x1; CAR -> TRUCK x1 |
| (c) B16 vs B32 | 1483 of 1489 = 0.9960 | 0.9718 / 0.9797 (n 248 / 246) | 1.0000 / 0.9750 (n 41 / 40) | 1.0000 / 1.0000 (n 4 / 4) | - / - (n 0 / 0) | CAR -> TRUCK x3; TRUCK -> CAR x3 |
| (d) R vs B16 | 1483 of 1488 = 0.9966 | 0.9756 / 0.9796 (n 246 / 245) | 1.0000 / 1.0000 (n 40 / 41) | 1.0000 / 0.8000 (n 4 / 5) | - / - (n 0 / 0) | TRUCK -> CAR x3; CAR -> TRUCK x2 |
| (e) R-jpeg q95 vs R | 1394 of 1420 = 0.9817 | 0.8857 / 0.9080 (n 245 / 239) | 1.0000 / 0.9756 (n 41 / 41) | 0.8000 / 1.0000 (n 5 / 4) | - / - (n 0 / 0) | TRUCK -> CAR x13; CAR -> TRUCK x13 |
| (e) R-jpeg q90 vs R | 1367 of 1390 = 0.9835 | 0.8776 / 0.8333 (n 245 / 258) | 0.9756 / 0.9773 (n 41 / 44) | 0.6000 / 1.0000 (n 5 / 3) | - / - (n 0 / 0) | CAR -> TRUCK x12; TRUCK -> CAR x11 |
| (e) R-jpeg q95 vs B32 | 1395 of 1421 = 0.9817 | 0.8871 / 0.9205 (n 248 / 239) | 1.0000 / 0.9756 (n 41 / 41) | 1.0000 / 1.0000 (n 4 / 4) | - / - (n 0 / 0) | TRUCK -> CAR x13; CAR -> TRUCK x13 |
| (e) R-jpeg q90 vs B32 | 1372 of 1393 = 0.9849 | 0.8750 / 0.8411 (n 248 / 258) | 0.9756 / 0.9773 (n 41 / 44) | 0.7500 / 1.0000 (n 4 / 3) | - / - (n 0 / 0) | CAR -> TRUCK x11; TRUCK -> CAR x10 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1; B32 real time run 2 vs run 1 (identical rows) | 1512 of 1512 = 1.0000 | 1.0000 / 1.0000 (n 248 / 248) | 1.0000 / 1.0000 (n 41 / 41) | 1.0000 / 1.0000 (n 4 / 4) | - / - (n 0 / 0) | none |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 1518 of 1518 = 1.0000 | 1.0000 / 1.0000 (n 246 / 246) | 1.0000 / 1.0000 (n 40 / 40) | 1.0000 / 1.0000 (n 4 / 4) | - / - (n 0 / 0) | none |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | unrelated lists (card recall 0.037 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | unrelated lists (card recall 0.036 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock prebuilt node run 1 | unrelated lists (card recall 0.032 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) front_stamp B32 vs stock prebuilt node run 2 | unrelated lists (card recall 0.035 at 0.5 m): see the shift table | - | - | - | - | - |
| (g) stock timing repeat 2 vs 1 (both loaded) | 1408 of 1413 = 0.9965 | 0.9672 / 0.9833 (n 244 / 240) | 1.0000 / 1.0000 (n 36 / 38) | 1.0000 / 1.0000 (n 7 / 7) | - / - (n 0 / 0) | CAR -> TRUCK x3; TRUCK -> CAR x2 |
| (g) stock timing repeat 4 vs 3 (both idle) | 1452 of 1452 = 1.0000 | 1.0000 / 0.9959 (n 242 / 243) | 1.0000 / 1.0000 (n 37 / 37) | 1.0000 / 1.0000 (n 6 / 6) | - / - (n 0 / 0) | none |
| (g) stock prebuilt node repeat 2 vs 1 | 1442 of 1442 = 1.0000 | 0.9959 / 1.0000 (n 245 / 244) | 1.0000 / 1.0000 (n 36 / 37) | 1.0000 / 1.0000 (n 5 / 5) | - / - (n 0 / 0) | none |

#### Frame 0 alone, outputs 1 and later, common displacement (B minus A)

| pair (B vs A) | frame 0 objects A / B | frame 0, band >= 0.1 (0.5 m) | frame 0, band >= 0.2 (0.5 m) | frame 0, band >= 0.2 (1.0 m) | frame 0 centre diff max (m) | outputs 1 and later, band >= 0.2 (0.5 m) | common displacement: largest per-frame abs dx / abs dy (m) | median over frames of the per-frame dx / dy (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (a) B32 repeat 2 vs 1; B32 repeat 3 vs 1; B32 repeat 4 vs 1; B32 repeat 5 vs 1 (identical rows) | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (a) B16 repeat 2 vs 1; B16 repeat 3 vs 1 (identical rows) | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (a) R repeat 2 vs 1 | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (b) R vs B32 | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0549 | 1.0000 / 1.0000 | 0.0007 / 0.0009 | 0.00011 / 0.00003 |
| (c) B16 vs B32 | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.2549 | 0.9970 / 0.9910 | 0.0164 / 0.0109 | -0.00495 / -0.00119 |
| (d) R vs B16 | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.2703 | 0.9910 / 0.9970 | 0.0135 / 0.0108 | 0.00437 / -0.00056 |
| (e) R-jpeg q95 vs R | 77 / 76 | 0.9351 / 0.9474 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.3577 | 0.9955 / 0.9910 | 0.0137 / 0.0181 | -0.00176 / 0.00102 |
| (e) R-jpeg q90 vs R | 77 / 78 | 0.8961 / 0.8846 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.4885 | 0.9850 / 0.9851 | 0.0235 / 0.0249 | 0.00118 / 0.00139 |
| (e) R-jpeg q95 vs B32 | 77 / 76 | 0.9351 / 0.9474 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.3556 | 0.9940 / 0.9895 | 0.0155 / 0.0181 | -0.00095 / 0.00173 |
| (e) R-jpeg q90 vs B32 | 77 / 78 | 0.8961 / 0.8846 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.4879 | 0.9850 / 0.9866 | 0.0263 / 0.0238 | 0.00144 / 0.00288 |
| (f) B32 real time run 1 vs B32 rate 0.5 run 1; B32 real time run 2 vs run 1 (identical rows) | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (f) B16 real time run 1 vs B16 rate 0.5 run 1; B16 real time run 2 vs run 1 (identical rows) | 77 / 77 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.00000 / 0.00000 |
| (g) front_stamp B32 vs stock timing (now) run 1 (loaded host) | unrelated lists (card recall 0.037 at 0.5 m): see the shift table | - | - | - | - | - | - | - |
| (g) front_stamp B32 vs stock timing (now) run 3 (idle host) | unrelated lists (card recall 0.036 at 0.5 m): see the shift table | - | - | - | - | - | - | - |
| (g) front_stamp B32 vs stock prebuilt node run 1 | unrelated lists (card recall 0.032 at 0.5 m): see the shift table | - | - | - | - | - | - | - |
| (g) front_stamp B32 vs stock prebuilt node run 2 | unrelated lists (card recall 0.035 at 0.5 m): see the shift table | - | - | - | - | - | - | - |
| (g) stock timing repeat 2 vs 1 (both loaded) | 72 / 75 | 0.9861 / 0.9467 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.2873 | 0.9891 / 0.9907 | 0.0119 / 0.1651 | -0.00159 / 0.05438 |
| (g) stock timing repeat 4 vs 3 (both idle) | 74 / 74 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0152 | 1.0000 / 1.0000 | 0.0021 / 0.0455 | 0.00018 / -0.00179 |
| (g) stock prebuilt node repeat 2 vs 1 | 71 / 71 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0106 | 0.9969 / 0.9954 | 0.0099 / 0.0684 | 0.00002 / -0.00046 |

#### Per-output-index agreement (band >= 0.2, 0.5 m, one matching, recall / precision)

| output index | R vs B32 | B16 vs B32 | R vs B16 | R-jpeg q95 vs R |
| --- | --- | --- | --- | --- |
| 0 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 1 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.977 / 0.976 |
| 2 | 1.000 / 1.000 | 1.000 / 0.977 | 0.977 / 1.000 | 1.000 / 0.978 |
| 3 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 4 | 1.000 / 1.000 | 1.000 / 0.981 | 0.981 / 1.000 | 1.000 / 1.000 |
| 5 | 1.000 / 1.000 | 1.000 / 0.981 | 1.000 / 1.000 | 1.000 / 0.962 |
| 6 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 7 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 8 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 9 | 1.000 / 1.000 | 0.979 / 0.979 | 0.979 / 0.979 | 0.979 / 0.980 |
| 10 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 11 | 1.000 / 1.000 | 0.978 / 0.978 | 0.978 / 0.978 | 1.000 / 1.000 |
| 12 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 13 | 1.000 / 1.000 | 1.000 / 1.000 | 0.973 / 1.000 | 0.972 / 0.973 |
| 14 | 1.000 / 1.000 | 1.000 / 0.963 | 0.963 / 1.000 | 1.000 / 1.000 |

#### Per-output-index agreement (band >= 0.1, 0.5 m, recall / precision)

| output index | R vs B32 | B16 vs B32 | R vs B16 | R-jpeg q95 vs R |
| --- | --- | --- | --- | --- |
| 0 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.935 / 0.947 |
| 1 | 1.000 / 0.989 | 0.989 / 0.978 | 0.978 / 0.978 | 0.925 / 0.905 |
| 2 | 1.000 / 0.989 | 1.000 / 0.947 | 0.947 / 0.989 | 0.901 / 0.943 |
| 3 | 1.000 / 1.000 | 0.957 / 0.978 | 0.978 / 0.957 | 0.946 / 0.956 |
| 4 | 1.000 / 1.000 | 0.991 / 0.991 | 0.991 / 0.991 | 0.939 / 0.973 |
| 5 | 1.000 / 1.000 | 0.985 / 0.977 | 0.977 / 0.985 | 0.886 / 0.921 |
| 6 | 1.000 / 1.000 | 0.993 / 1.000 | 1.000 / 0.993 | 0.957 / 0.985 |
| 7 | 0.994 / 1.000 | 0.988 / 0.994 | 0.988 / 0.988 | 0.964 / 0.970 |
| 8 | 1.000 / 1.000 | 0.991 / 1.000 | 1.000 / 0.991 | 0.923 / 0.956 |
| 9 | 0.990 / 1.000 | 0.980 / 0.980 | 0.980 / 0.990 | 0.949 / 0.931 |
| 10 | 0.989 / 1.000 | 0.956 / 0.978 | 0.978 / 0.967 | 0.956 / 0.925 |
| 11 | 1.000 / 1.000 | 0.976 / 0.952 | 0.952 / 0.976 | 0.976 / 0.952 |
| 12 | 1.000 / 0.988 | 0.976 / 0.976 | 0.988 / 0.976 | 0.965 / 0.965 |
| 13 | 1.000 / 1.000 | 1.000 / 0.986 | 0.973 / 0.986 | 0.931 / 0.957 |
| 14 | 1.000 / 0.984 | 0.984 / 0.939 | 0.939 / 0.969 | 0.922 / 0.967 |

#### Common displacement per output index (median dx / dy of the matched pairs, B minus A, band >= 0.1, 0.5 m)

| output index | R vs B32 (dx / dy, mm) | B16 vs B32 (dx / dy, mm) | R vs B16 (dx / dy, mm) | R-jpeg q95 vs R (dx / dy, mm) |
| --- | --- | --- | --- | --- |
| 0 | 0.6 / 0.0 | -4.2 / -1.5 | 3.8 / 1.1 | 13.7 / -7.2 |
| 1 | -0.1 / -0.2 | -2.0 / -8.8 | -0.2 / 7.3 | 9.3 / 0.5 |
| 2 | 0.1 / 0.3 | -8.8 / -1.9 | 7.9 / 5.1 | -1.9 / -1.8 |
| 3 | 0.7 / -0.4 | -16.4 / -1.9 | 12.9 / -1.2 | 1.3 / 17.9 |
| 4 | 0.0 / 0.3 | 0.4 / 10.9 | -1.9 / -6.5 | 6.1 / 5.3 |
| 5 | -0.0 / 0.1 | 2.7 / 2.5 | -2.1 / -0.6 | 7.4 / 5.7 |
| 6 | 0.1 / 0.2 | -4.9 / -4.2 | 4.4 / 2.9 | -3.5 / 1.0 |
| 7 | -0.2 / 0.1 | -14.8 / -1.4 | 13.5 / 1.4 | -1.8 / -15.1 |
| 8 | 0.4 / 0.3 | -6.6 / -1.2 | 5.7 / 1.2 | -1.8 / -7.6 |
| 9 | 0.4 / -0.0 | -13.3 / 1.4 | 10.1 / -2.5 | 0.8 / 16.6 |
| 10 | 0.1 / -0.4 | 5.5 / 9.0 | -6.0 / -10.8 | -5.5 / -18.1 |
| 11 | 0.7 / -0.2 | -11.2 / -1.7 | 11.3 / 1.8 | -2.7 / 11.3 |
| 12 | -0.2 / 0.9 | 0.0 / 3.6 | 0.1 / -2.1 | -3.3 / 0.5 |
| 13 | -0.1 / -0.5 | 0.5 / 6.3 | 0.6 / -4.3 | -1.8 / 9.9 |
| 14 | -0.0 / -0.2 | -10.7 / 7.9 | 10.9 / -9.4 | 0.9 / 14.4 |

#### Real-time cells against the rate 0.5 cells (front_stamp)

| engine | rate | host | cells | outputs per cell | host load | period n | output period median / p95 / p99 / max (ms) | first callback per cell (ms) | later callbacks (n; median / p95 / p99 / max, ms) | callbacks over 500 ms | nominal wall period of an output (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp16 | 0.5 | idle | H2, H3 | 15, 15 | 3.2, 2.3 | 28 | 999.8 / 1015.8 / 1016.8 / 1016.8 | 297, 315 | 28; 172.1 / 181.9 / 185.8 / 185.8 | 0 | 1000.1 |
| fp16 | 0.5 | loaded | H1 | 15 | 7.0 | 14 | 999.3 / 1011.0 / 1012.3 / 1012.3 | 316 | 14; 167.4 / 176.8 / 179.9 / 179.9 | 0 | 1000.1 |
| fp16 | 1.0 | idle | HR1, HR2 | 15, 15 | 2.0, 1.7 | 28 | 500.0 / 510.1 / 515.4 / 515.4 | 309, 301 | 28; 166.7 / 182.9 / 185.7 / 185.7 | 0 | 500.1 |
| fp32 | 0.5 | idle | F4, F5 | 15, 15 | 1.7, 2.5 | 28 | 1000.0 / 1009.4 / 1009.9 / 1009.9 | 353, 345 | 28; 189.6 / 197.9 / 198.4 / 198.4 | 0 | 1000.1 |
| fp32 | 0.5 | loaded | F1, F2, F3 | 15, 15, 15 | 17.4, 18.4, 10.9 | 42 | 996.8 / 1050.2 / 1099.4 / 1099.4 | 544, 534, 569 | 42; 296.1 / 353.9 / 364.5 / 364.5 | 3 | 1000.1 |
| fp32 | 1.0 | idle | FR1, FR2 | 15, 15 | 2.1, 2.1 | 28 | 499.3 / 516.3 / 517.5 / 517.5 | 350, 353 | 28; 191.9 / 202.9 / 203.9 / 203.9 | 0 | 500.1 |

#### Callback time and engine-only time of the TensorRT node

| timing source | engine | rate | host | cells | first callback per cell (ms) | later callbacks n | later callbacks median / p95 / p99 / max (ms) | pre-processing median (ms) | engine call 'TRT Engine' first per cell (ms) | later engine calls median / p95 / p99 / max (ms) | host load per cell |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| front_stamp | fp16 | 0.5 | idle | H2, H3 | 297, 315 | 28 | 172.1 / 181.9 / 185.8 / 185.8 | 124.0 | 71.1, 71.6 | 24.9 / 25.8 / 25.9 / 25.9 | 3.2, 2.3 |
| front_stamp | fp16 | 0.5 | loaded | H1 | 316 | 14 | 167.4 / 176.8 / 179.9 / 179.9 | 118.5 | 72.3 | 24.4 / 24.8 / 24.9 / 24.9 | 7.0 |
| front_stamp | fp16 | 1.0 | idle | HR1, HR2 | 309, 301 | 28 | 166.7 / 182.9 / 185.7 / 185.7 | 119.5 | 71.8, 71.5 | 25.1 / 25.8 / 28.1 / 28.1 | 2.0, 1.7 |
| front_stamp | fp32 | 0.5 | idle | F4, F5 | 353, 345 | 28 | 189.6 / 197.9 / 198.4 / 198.4 | 119.0 | 121.4, 119.4 | 46.8 / 47.9 / 47.9 / 47.9 | 1.7, 2.5 |
| front_stamp | fp32 | 0.5 | loaded | F1, F2, F3 | 544, 534, 569 | 42 | 296.1 / 353.9 / 364.5 / 364.5 | 207.0 | 180.4, 199.8, 209.1 | 49.3 / 53.7 / 57.7 / 57.7 | 17.4, 18.4, 10.9 |
| front_stamp | fp32 | 1.0 | idle | FR1, FR2 | 350, 353 | 28 | 191.9 / 202.9 / 203.9 / 203.9 | 124.0 | 119.8, 120.9 | 45.3 / 47.2 / 47.3 / 47.3 | 2.1, 2.1 |
| stock timing (now), patched node | fp32 | 0.5 | idle | N3, N4 | 448, 449 | 28 | 285.9 / 297.7 / 300.4 / 300.4 | 217.0 | 120.5, 122.3 | 46.7 / 49.5 / 49.6 / 49.6 | 1.6, 2.3 |
| stock timing (now), patched node | fp32 | 0.5 | loaded | N1, N2 | 513, 627 | 28 | 390.3 / 457.4 / 465.6 / 465.6 | 302.0 | 140.1, 180.3 | 48.5 / 51.1 / 51.4 / 51.4 | 16.8, 16.2 |
| stock prebuilt node | fp32 | 0.5 | idle | S1, S2 | 454, 456 | 28 | 287.4 / 303.4 / 304.5 / 304.5 | 219.5 | 121.6, 118.9 | 46.6 / 47.4 / 47.5 / 47.5 | 1.7, 1.9 |

#### Stock timing against front_stamp: one translation per frame removed

| id | pair (B vs A, A moved onto B) | frames | shift per frame min / median / p95 / max (m) | median dx / dy (m) | recall / precision before the shift (band >= 0.1, 0.5 m, one matching) | after the shift (>= 0.1) | after the shift (>= 0.2) | centre diff after the shift median / p95 / max (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g1_fs_vs_now1 | F1 vs N1 | 15 | 7.22 / 8.52 / 8.80 / 8.81 | -0.071 / 8.518 | 0.0372 / 0.0357 | 0.4474 / 0.4299 | 0.6662 / 0.6314 | 0.201 / 0.458 / 0.498 |
| g1_fs_vs_now3 | F1 vs N3 | 15 | 7.15 / 8.53 / 8.69 / 8.74 | -0.074 / 8.534 | 0.0357 / 0.0344 | 0.4543 / 0.4372 | 0.6746 / 0.6471 | 0.194 / 0.457 / 0.497 |
| g1_fs_vs_stock1 | F1 vs S1 | 15 | 7.17 / 8.45 / 8.63 / 8.68 | -0.074 / 8.446 | 0.0324 / 0.0311 | 0.4521 / 0.4339 | 0.6701 / 0.6343 | 0.192 / 0.462 / 0.500 |
| g1_fs_vs_stock2 | F1 vs S2 | 15 | 7.17 / 8.45 / 8.70 / 8.76 | -0.069 / 8.448 | 0.0351 / 0.0337 | 0.4490 / 0.4312 | 0.6607 / 0.6314 | 0.192 / 0.450 / 0.499 |
| control_now_r2 | N2 vs N1 | 15 | 0.01 / 0.07 / 0.20 / 0.22 | 0.001 / 0.065 | 0.9725 / 0.9718 | 0.9738 / 0.9732 | 0.9926 / 0.9955 | 0.048 / 0.214 / 0.479 |
| control_now_r4 | N4 vs N3 | 15 | 0.00 / 0.00 / 0.01 / 0.07 | -0.000 / -0.003 | 0.9979 / 0.9986 | 0.9979 / 0.9986 | 1.0000 / 1.0000 | 0.003 / 0.038 / 0.275 |
| control_b16_vs_b32 | H1 vs F1 | 15 | 0.00 / 0.01 / 0.02 / 0.03 | -0.001 / -0.000 | 0.9848 / 0.9809 | 0.9848 / 0.9809 | 0.9971 / 0.9915 | 0.052 / 0.165 / 0.402 |


## 5. TensorRT callback time and engine-only time (what the TT node's callback time will be compared with)

The callback time is the time from the start of the node's callback to the end of the decode: TF lookups, the six image clones and the host pre-processing (log line `Pre-processing`), the engine call (`TRT Engine`, enqueue and synchronisation only), the copy of the previous BEV (`Inference`), the construction of the post-processor (`Post-processing`) and the decode (REPORTED, `bevformer-baseline.md` section 6). The engine-only time is the `TRT Engine` line; there is no other engine timing (no `trtexec` in the images, `bevformer-baseline-recon.md`). "Later" callbacks are outputs 2 to 15 of a run; "first" is output 1 of a run (no history, first engine call, 345 to 621 ms for fp32). The pooled table has all `front_stamp` cells of both bags and both rates; the per-bag, per-rate groups, with the per-cell first callbacks and host loads, are in section 4 ("Callback time and engine-only time of the TensorRT node", "Real-time cells against the rate 0.5 cells").

| engine | host | cells | later callbacks n | later callbacks median / p95 / p99 / max (ms) | first callbacks (n; min / median / max, ms) | pre-processing median (ms) | later engine calls median / p95 / p99 / max (ms) | first engine call min / median / max (ms) | callbacks over 500 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp16 | idle | 4 | 56 | 169.9 / 181.9 / 185.7 / 185.8 | 4; 297 / 305 / 315 | 122.0 | 25.0 / 25.8 / 25.9 / 28.1 | 71.1 / 71.5 / 71.8 | 0 |
| fp16 | loaded | 6 | 84 | 265.1 / 321.9 / 337.5 / 341.5 | 6; 316 / 483 / 494 | 201.0 | 26.1 / 30.4 / 31.7 / 37.0 | 72.3 / 96.6 / 129.6 | 0 |
| fp32 | idle | 6 | 84 | 189.3 / 199.4 / 202.9 / 203.9 | 6; 345 / 352 / 355 | 121.0 | 46.1 / 47.6 / 47.9 / 47.9 | 119.4 / 120.2 / 121.4 | 0 |
| fp32 | loaded | 8 | 110 | 295.4 / 338.6 / 356.5 / 364.5 | 8; 496 / 562 / 621 | 206.5 | 48.5 / 53.4 / 55.1 / 57.7 | 166.1 / 184.0 / 209.1 | 7 |


Reading it:

* **Host regime.** The same code at a loaded host takes about 55 % longer (fp32 later median 295.4 against 189.3 ms; first callback 496 to 621 against 345 to 355 ms). The pre-processing is the difference (206.5 against 121.0 ms median); the engine call changes by 2 to 3 ms. A callback time of another node must be compared with the row of its own host regime and must be reported with its host load.
* **Rate.** At the same host regime the rate does not change the callback time: idle fp32 later callbacks median 187.8 ms (rate 0.5, bag 019), 189.6 ms (rate 0.5, bag 090) and 191.9 ms (rate 1.0, bag 090); loaded fp32 294.0 ms (rate 0.5) against 293.2 ms (rate 1.0), bag 019 (per-bag tables).
* **Sample size.** One run has 14 later callbacks, so its p95 and p99 are the top two values; the pooled idle fp32 row has 84 values, so its p99 is the second largest. Read p95, p99 and max as a range, not as tail estimates. The first callback exists once per run: 6 values (idle fp32), 8 (loaded fp32).
* **The 500 ms period.** Only the first callback exceeds 500 ms, and only at a loaded host: 7 of the 8 loaded fp32 cells have a first callback above 500 ms (496 ms is the exception) and no later callback exceeds 500 ms in any cell. At rate 1.0 that is consistent with the loss of the second key frame of fp32 on bag 019 (first callbacks 561 and 602 ms; the cause is stated in `bevformer-baseline.md` section 7.3, REPORTED).
* **Output period of the real-time cells** (period between the receive times of consecutive outputs; nominal 500.07 ms): p99 per cell is the maximum of the 13 or 14 periods: bag 019 fp16 596.1 and 558.2 ms, fp32 770.2 and 719.4 ms (the two cells with a lost set, loaded host); bag 090 fp16 510.1 and 515.4 ms, fp32 517.5 and 516.3 ms (idle host). Decision L10's line is 750.1 ms (strict reading 600.1 ms): 7 of the 8 cells are within 750.1 ms and 6 of 8 within 600.1 ms. The median period of the eight cells is 496 to 507 ms.
* **Stock timing.** The stock timing adds about 100 ms to the callback at the same host regime (idle fp32 later median, bag 019: 284.1 ms for the patched node with `now` and 285.7 ms for the stock prebuilt node against 187.8 ms with `front_stamp`; bag 090: 285.9 and 287.4 ms against 189.6 ms; section 4, bag tables). The gated cells use `front_stamp` (decision L3), so the `front_stamp` rows are the comparison rows.

## 6. What these floors imply for acceptance criteria

This section lists which quantities have a usable noise floor and which do not, and which independent spread to use instead. **It chooses no number.** "Usable" means: the spread among faithful implementations is larger than the resolution of the measure (section 2.3) in the pairs listed, so a margin can be based on it. The full values per quantity, bag and pair are the inventory at the end of this page (generated from `floors.json`, key `implications`).

### 6.1 No usable floor

1. **Every repeat floor.** B32 repeats, B16 repeats, R repeats and the real-time repeats are bit-identical under `front_stamp`: the repeat value of every quantity is the perfect value on both bags. A margin cannot be based on a spread that is zero. (The stock timing has a non-zero repeat spread that depends on the host load, for example band >= 0.2 card recall 0.9965 at a loaded and 1.0000 at an idle pair on bag 019; it belongs to the configuration that is not gated, decision L3, and says nothing about the gated one.)
2. **The TT backend's own repeat floor.** Not measurable without a TT output. INFERENCE: it is the one repeat floor that can be non-zero (a device run need not be bit-reproducible). It needs TT repeats in the measurement session (exclusive chip use) and is absent here by construction.
3. **Card rule, band >= 0.2, radius 0.5 m, recall and precision, in the pair R vs B32.** 1.0000 / 1.0000 on both bags: the spread is below one object (0.0012). Only the pairs with a different numeric precision (B16 vs B32, R vs B16) and the JPEG pairs show a spread on this quantity.
4. **Card rule, band >= 0.2, radius 1.0 m and 2.0 m.** The perfect value in R vs B32 on both bags and in B16 vs B32 and R vs B16 on bag 019; on bag 090 at most one object away (0.9972 in B16 vs B32 and R vs B16). At these radii only JPEG leaves the perfect value by more than one object (q90: 0.9918 to 1.0000; q95: 0.9977 to 1.0000).
5. **Frame 0 alone** at band >= 0.2 (about 30 objects): 1.0000 / 1.0000 in R vs B32, B16 vs B32, R vs B16 and JPEG q95 on both bags, with a resolution of 0.033. Frame 0 at band >= 0.1 (77 to 79 objects) shows a spread only in the B16 pairs on bag 019 (0.9747) and in JPEG (0.80 to 0.97).
6. **Maxima.** Score difference max and centre difference max are single-object extremes. The centre difference is censored at the 0.5 m matching radius (B16 vs B32 0.448 m on bag 019, JPEG q95 0.476 and 0.498 m); the score maximum varies by a factor of 1.5 between the two B16 pairs of one bag (0.403 and 0.626 on bag 019). They can be reported but are not a floor.
7. **Label agreement per group.** TRUCK has 105 (019) and 248 (090) objects at band >= 0.1 and 49 and 41 at >= 0.2; UNKNOWN has 9 and 4 to 5 at >= 0.1, 7 and 0 at >= 0.2. A single object moves UNKNOWN by 0.1 to 0.25. Group flips (truck to bus) are invisible in the messages. Only the overall label agreement has a floor (6.2).
8. **The detections of a run that loses a set.** Not a noise floor but a defect of the run; the one example (fp32, bag 019, real time) gives card band >= 0.2 0.9582 / 0.9698 against the rate 0.5 cell and a worst output index of 0.639. A TT real-time run must be checked for a lost set (15 outputs) before its agreement is read.
9. **Timing.** The callback times have a spread between repeats at one host regime (per-run medians of the later callbacks: 1 to 2 % at an idle host, 6 to 9 % at a loaded one) that is small against the effect of the host regime (55 %) and not negligible at a loaded host; a floor exists only per host regime (section 5), and its p95, p99 and max rest on 14 to 84 values.

### 6.2 Usable floors (a spread among faithful implementations exists)

| quantity | where the spread is non-zero (both bags) |
| --- | --- |
| card recall / precision, band >= 0.1, 0.5 m | all three pairs: R vs B32 0.9994 / 0.9981 and 0.9980 / 0.9974; B16 vs B32 0.9845 / 0.9820 and 0.9848 / 0.9809; R vs B16 0.9826 / 0.9839 and 0.9802 / 0.9841 |
| card recall / precision, band >= 0.2, 0.25 m | B16 and JPEG pairs (B16 vs B32 0.9849 / 0.9872 and 0.9957 / 0.9900); not R vs B32 (1.0000) |
| card recall / precision, band >= 0.2, 0.5 m | B16 vs B32 0.9988 / 0.9988 and 0.9971 / 0.9929; R vs B16 0.9988 / 0.9988 and 0.9915 / 0.9971; JPEG pairs; not R vs B32 (1.0000) |
| strict >= 0.2 recall / precision, 0.5 m | all three pairs: R vs B32 0.9942 / 1.0000 and 0.9986 / 0.9957; B16 vs B32 0.9814 / 0.9837 and 0.9843 / 0.9815. The spread comes from objects whose score is on the two sides of 0.2 in the two runs |
| score difference p95 | R vs B32 0.0046 and 0.0034 (band >= 0.2); B16 vs B32 0.0319 and 0.0195; R vs B16 0.0261 and 0.0202 |
| centre difference p95 | R vs B32 0.0137 and 0.0114 m; B16 vs B32 0.1516 and 0.1384 m; R vs B16 0.1476 and 0.1406 m |
| yaw difference p95 | R vs B32 0.0075 and 0.0026 rad; B16 vs B32 0.0689 and 0.0230; R vs B16 0.0642 and 0.0232 |
| size relative difference p95 (largest of x, y, z) | R vs B32 0.0011 and 0.0006; B16 vs B32 0.0069 and 0.0045; R vs B16 0.0070 and 0.0041 |
| velocity difference p95 | R vs B32 0.0103 and 0.0038 m/s; B16 vs B32 0.0775 and 0.0462; R vs B16 0.0736 and 0.0481 |
| label agreement (all labels, class-agnostic matching) | R vs B32 1.0000 and 0.9987; B16 vs B32 0.9980 and 0.9960; R vs B16 1.0000 and 0.9966; JPEG q95 0.9986 and 0.9817 (resolution: one matched pair is 0.0007) |
| worst output index (recall / precision, band >= 0.2, 0.5 m) | B16 vs B32 0.9836 / 0.9821 and 0.9783 / 0.9630; R vs B16 0.9821 / 0.9818 and 0.9630 / 0.9783; JPEG q95 0.9677 / 0.9649 and 0.9722 / 0.9623; not R vs B32 (1.000). Resolution 1/47 to 1/57 |
| common displacement of a frame (largest per-frame abs dx / abs dy) | R vs B32 0.0010 / 0.0015 m and 0.0007 / 0.0009 m; B16 vs B32 0.0125 / 0.0094 and 0.0164 / 0.0109; JPEG q95 0.0180 / 0.0225 and 0.0137 / 0.0181 |

### 6.3 The independent spread to use instead of a repeat floor

* **Per bag, not pooled**: two bags with 15 outputs each (about 860 objects at band >= 0.2) are the whole evidence; the bags differ (label mix, speed), and a larger spread on one bag is not averaged away.
* **R vs B32** is the spread between two implementations of the same fp32 graph (the TT package's re-implementation on PyTorch and TensorRT's engine of the reconstructed ONNX). It is the nearest TT-blind analogue of an fp32 TT profile (`accurate`: fp32 weights, decision L7). It is small and, on the primary quantity, below the resolution.
* **B16 vs B32** (and R vs B16) is the spread caused by half precision with the same graph and the same weights. It is the nearest TT-blind analogue of a reduced-precision TT profile (`fast`). INFERENCE: bf16 keeps fewer mantissa bits than fp16, so a bf16 spread can be larger than this one; B16 vs B32 would then be a lower bound for `fast`, not a ceiling.
* **R on JPEG q95 and q90 vs R** is the spread caused by the transport of the images (the JPEG pass, decision L8, reported and not gated). It is larger than the precision spread on the difference statistics (score, centre, yaw, size and velocity p95; centre difference p95 0.24 / 0.21 m at q95 against 0.15 / 0.14 m) and on the card rates at band >= 0.1; on the card rates at band >= 0.2 and 0.5 m the two are of the same size (JPEG q95 0.9942 / 0.9976 and 0.9957 / 0.9943 against B16 vs B32 0.9988 / 0.9988 and 0.9971 / 0.9929).
* **The TT device spread itself** (HiFi4 or bf16 arithmetic on the card against fp32 on the CPU) cannot be known TT-blind; whatever the TT run shows beyond these spreads is the part that has no baseline here.
* A margin on the card recall / precision at band >= 0.2 and 0.5 m cannot start from R vs B32 (zero) and has to start from the precision pairs or from band >= 0.1, strict >= 0.2 or the difference statistics, where R vs B32 is non-zero. This page does not say which.
* For the common displacement, the faithful pairs stay at 1.5 mm (R vs B32) to 25 mm (JPEG q90), against 5.5 to 8.5 m for a reference-time difference, so a displacement check separates the two cases by two to three orders of magnitude (INFERENCE for a TT backend with another reference time: it would show a shift of the size of the ego speed times the time difference).

### 6.4 What is still unknown without the chip

TT repeat floor; TT against B32 on every quantity above; TT callback time, first callback and output period; whether a TT real-time run loses a set; the effect of the JPEG pass on TT. These are measurement-session quantities and no value for them is given or implied here.

## 7. Limits of this page

* Two bags, 15 outputs each, one engine file per precision; the floors of other scenes are not measured. The 15 outputs are the node's output of a 16-key-frame bag (the newest set is held back by the ApproximateTime queue).
* The engines are built from the **reconstructed** ONNX (decision L1), not proven to be Autoware's file; R is the TT package's own reference and not independent of the TT code.
* The host load was not controlled: the loaded and idle cells are what the shared host gave; the regime split is by the mean 1-minute load average of a run, not by an instrument inside the node. The cause of the 100 ms saving of `front_stamp` is INFERENCE in the baseline page and is not tested here.
* The translation analysis of the stock timing picks one translation per frame by a vote of same-label objects with a score of at least 0.3. In two of the four stock-timing pairs on bag 019 (F1 vs N3, F1 vs S2) one frame votes for another mode (8.8 m against a median of 5.5 m); the medians are not affected. On bag 090 the per-frame shift runs from 7.2 to 8.8 m because the ego speed changes within the bag (the ego speed itself was not looked up).
* The p95 of a comparison uses the nearest-rank rule of the tool; with 862 matched pairs it is a stable statistic, with the 47 to 54 chance matches of the stock timing (band >= 0.1) it is not (those rows are marked).
* The script reads `bboxes.jsonl` for the objects it computes itself; the equality with the bag files was verified through the card rule at 0.2 (50 of 50 pairs) and not byte for byte.

## 8. Files

* Agreement with the earlier lanes: the numbers of this page reproduce the following REPORTED values. The R vs B32 rows equal `bevformer-reference.md` section 12.5 (1.0000 / 1.0000, strict 0.9942 / 1.0000 and 0.9986 / 0.9957, centre p95 0.0137 and 0.0114 m), the R-jpeg rows equal section 12.6, the B16 vs B32 rows equal `bevformer-baseline.md` section 13.5.5 (0.9988 / 0.9977 band count and 0.9971 / 0.9915 on the two bags), and the shift per frame equals section 13.5.4 (5.564 m and 8.518 m for the first pair of each bag).
* `scripts/autoware/bevformer_floors.py` (new; `commands`, `report`, `--selftest`), `scripts/autoware/test_bevformer_floors.py` (new; 13 tests, synthetic data). No existing file was edited.
* `$TTAW_HOME/logs/phase3d/floors_front/floors.json` (all numbers, per-frame rows, per-cell timing lists, determinism, inventory), `floors.md` (all generated tables), `compare/<bag>/` (output of `bevformer_compare.sh`; `compare_command.txt` is the exact command). SHA-256 of the two `compare.json` files are in `floors.json` (`inputs.compare_json_sha256`).
* The older stock-timing floors of wave 1 (`$TTAW_HOME/logs/phase3d/floors/`, `bevformer-reference.md` section 7) used the model `ref_time` and the stock `now()` timing; they are not comparable with this page and are superseded for the gated cells by it.

## Inventory of the floor quantities (generated)

Values per quantity, bag and pair. The column "repeat value is the perfect value" says whether the four B32 repeat pairs give exactly the perfect value (1 for rates and agreements, 0 for differences). Detail rows (band >= 0.1 versions, per-pair keys) are in `floors.json`, key `implications`.

| quantity | bag | B32 repeats (4 pairs) | repeat value is the perfect value | R vs B32 | B16 vs B32 | R vs B16 | R-jpeg q95 vs R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| card_recall_ge0.2@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.99884 | 0.99884 | 0.99417 |
| card_recall_ge0.2@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.99714 | 0.99145 | 0.99573 |
| card_precision_ge0.2@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.99884 | 0.99883 | 0.99764 |
| card_precision_ge0.2@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.99288 | 0.99715 | 0.99428 |
| card_recall_ge0.2@0.25 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.98492 | 0.98721 | 0.94866 |
| card_recall_ge0.2@0.25 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.99571 | 0.99003 | 0.96296 |
| card_precision_ge0.2@0.25 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.98721 | 0.98483 | 0.95863 |
| card_precision_ge0.2@0.25 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.99003 | 0.99573 | 0.96566 |
| card_recall_ge0.2@1.0 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 1.00000 | 1.00000 | 0.99767 |
| card_recall_ge0.2@1.0 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 1.00000 | 0.99715 | 0.99857 |
| card_precision_ge0.2@1.0 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 1.00000 | 1.00000 | 0.99882 |
| card_precision_ge0.2@1.0 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.99715 | 1.00000 | 0.99857 |
| card_recall_ge0.1@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 0.99935 | 0.98450 | 0.98260 | 0.94000 |
| card_recall_ge0.1@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 0.99802 | 0.98479 | 0.98024 | 0.93853 |
| card_precision_ge0.1@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 0.99806 | 0.98196 | 0.98387 | 0.95598 |
| card_precision_ge0.1@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 0.99736 | 0.98090 | 0.98414 | 0.94843 |
| strict_recall_ge0.2@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 0.99420 | 0.98144 | 0.98023 | 0.95566 |
| strict_recall_ge0.2@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 0.99857 | 0.98429 | 0.98433 | 0.96439 |
| strict_precision_ge0.2@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.98372 | 0.98366 | 0.96808 |
| strict_precision_ge0.2@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 0.99573 | 0.98148 | 0.98433 | 0.96853 |
| score_diff_p95_ge0.2 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00457 | 0.03185 | 0.02615 | 0.05106 |
| score_diff_p95_ge0.2 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00341 | 0.01945 | 0.02019 | 0.03907 |
| score_diff_max_ge0.2 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.12384 | 0.40263 | 0.62623 | 0.63129 |
| score_diff_max_ge0.2 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.14634 | 0.47086 | 0.46976 | 0.26483 |
| centre_diff_p95_m_ge0.2 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.01368 | 0.15160 | 0.14760 | 0.24373 |
| centre_diff_p95_m_ge0.2 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.01135 | 0.13843 | 0.14063 | 0.20789 |
| centre_diff_max_m_ge0.2 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.10424 | 0.44781 | 0.44753 | 0.47629 |
| centre_diff_max_m_ge0.2 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.12668 | 0.26352 | 0.33874 | 0.49798 |
| yaw_diff_p95_rad_ge0.2 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00754 | 0.06892 | 0.06419 | 0.17013 |
| yaw_diff_p95_rad_ge0.2 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00263 | 0.02296 | 0.02317 | 0.08067 |
| size_rel_diff_p95_max_of_xyz_ge0.2 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00108 | 0.00687 | 0.00705 | 0.02169 |
| size_rel_diff_p95_max_of_xyz_ge0.2 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00061 | 0.00454 | 0.00409 | 0.01048 |
| velocity_diff_p95_mps_ge0.2 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.01032 | 0.07752 | 0.07363 | 0.17362 |
| velocity_diff_p95_mps_ge0.2 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00384 | 0.04620 | 0.04815 | 0.12510 |
| score_diff_p95_ge0.1 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00368 | 0.02143 | 0.02166 | 0.04358 |
| score_diff_p95_ge0.1 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00273 | 0.01662 | 0.01721 | 0.03340 |
| centre_diff_p95_m_ge0.1 | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.01973 | 0.16994 | 0.16774 | 0.28004 |
| centre_diff_p95_m_ge0.1 | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.01714 | 0.16533 | 0.16686 | 0.26835 |
| label_agreement | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.99803 | 1.00000 | 0.99863 |
| label_agreement | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 0.99867 | 0.99597 | 0.99664 | 0.98169 |
| frame0_recall_ge0.2@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| frame0_recall_ge0.2@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| frame0_precision_ge0.2@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| frame0_precision_ge0.2@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| per_index_min_recall_ge0.2@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.98361 | 0.98214 | 0.96774 |
| per_index_min_recall_ge0.2@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.97826 | 0.96296 | 0.97222 |
| per_index_min_precision_ge0.2@0.5 | 019 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.98214 | 0.98182 | 0.96491 |
| per_index_min_precision_ge0.2@0.5 | 090 | 1.00000, 1.00000, 1.00000, 1.00000 | yes | 1.00000 | 0.96296 | 0.97826 | 0.96226 |
| common_displacement_abs_max_dx_m | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00101 | 0.01251 | 0.01188 | 0.01798 |
| common_displacement_abs_max_dx_m | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00075 | 0.01644 | 0.01349 | 0.01372 |
| common_displacement_abs_max_dy_m | 019 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00147 | 0.00943 | 0.00888 | 0.02249 |
| common_displacement_abs_max_dy_m | 090 | 0.00000, 0.00000, 0.00000, 0.00000 | yes | 0.00091 | 0.01087 | 0.01084 | 0.01806 |

