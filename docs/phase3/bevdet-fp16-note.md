# Phase 3c note: why the as-deployed fp16 TensorRT engine of BEVDet disagrees with fp32 (RTX 5090, TensorRT 10.8.0.43)

Written 2026-11-22 on Machine 1 (RTX 5090, driver 580.126.18, CUDA 12.8, TensorRT 10.8.0.43 of the Autoware image). Chip-free: the 5090 only; no TT server, no `tt-smi`, no `/dev/tenstorrent`; nothing in `aw_ws` or `aw_ws_tt` was written; the stock engines were only read.
Tags: **VERIFIED** = seen in command output in this task. **REPORTED** = read in another document, not re-checked. **INFERENCE** = deduced, not tested.
Raw outputs and scripts (outside git): `$TTAW_HOME/tmp/p3c/fp16probe/` (`data/` = per-stage metric texts, `variant_table.txt`, `cmp/` = compare_detections JSON per variant, `t*.py` = the scripts, `engines/` = the scratch engines, 2.2 GB, delete at will).

## 0. Answer in one paragraph

**The fp16 engine's gap to fp32 is not fp16 precision. It is two defects of the vendor's TensorRT plugins in their fp16 mode (`bevdet_vendor` 0.2.1, the library the stock node loads), both present in the engine itself, independent of the node's pre- and post-processing.** (1) `BEVPool` never writes the BEV cells that no frustum point reaches (21.6 % of the 128x128 grid on both bags); with fp16 plugins TensorRT keeps that tensor in its own scratch memory (half, then cast to the fp32 output), so those cells hold stale activations (mean magnitude 2.3 to 2.7 against 0.2 for real cells) instead of zeros. (2) `AlignBEV` declares its `transforms` input as half in fp16 mode but its kernel reads it as `float*`: all eight aligned history maps come out spatially constant and about 0, so **the temporal history is lost in the fp16 engine**. The convolutional network itself is fine in fp16 (head maps within 0.1 to 0.6 % rel-L2 of ONNX Runtime fp32; largest activation 2,426 against the fp16 limit 65,504; no inf or NaN). Removing the defects (fp16 convolutions with the plugins run in fp32) puts the fp16 engine at card-rule recall/precision 0.996/0.996 (019) and 0.940/0.940 (090) against the fp32 engine, the >= 0.5 band at 1.000/1.000. This is not a Blackwell or TensorRT-10.8 artefact by its mechanism (INFERENCE: both defects are in plugin source code that does not depend on the GPU; what the stale cells hold depends on TensorRT's memory plan, so it can differ on another GPU or TensorRT version, and I could not test one).

## 1. Method (VERIFIED)

- **Harness outside the node.** A Python TensorRT harness in the Autoware image (`tensorrt-cu12-bindings` 10.8.0.43 from pip, linked to the image's own `libnvinfer` 10.8.0.43 and `libbevdet_vendor.so`, so the plugins are the stock ones; the plugin precision global `bevdet_precision::current_precision` is set from the harness exactly as `BEVDet::BEVDet` does). Inputs of one real frame: the TT package's host preprocess in the TT image (CPU only, via `ref_bevdet_cpu.py`'s own reader): BGR CHW uint8 planes viewed as the engine's int32 `images`, `mean`/`std`, `cam_params`, the five BEVPool tables, the 8-slot history and the transforms of the node's no-ego-pose state machine, `flag`. Key frames 0 (empty history) and 4 (full history) of bags 019 and 090 (`capture_ref.py`).
- **Harness check against the real node.** The two STOCK engine files (`bevdet_one_lt_d.engine_fp16.engine`, `..._fp32.engine`, md5 of the fp16 one = the baseline's `fd6c2f5a...`) were run in this harness and compared with the stock node's published boxes of `trt_prep` (same frames, `compare_detections.py --profile bevdet`, card rule 0.5 m): **fp16: recall/precision 0.995/0.997 (019) and 1.000/1.000 (090); fp32: 0.998/1.000 (019) and 0.992/0.992 (090); max score difference 0.0004 to 0.002.** So the harness reproduces the node, fp16 and fp32 (the small rest is the package's host preprocess against the node's OpenCV path). Everything below is therefore a statement about the engine, not about the node.
- **References.** (a) ONNX Runtime 1.23.2 CPU fp32 on the two plugin-free sub-graphs cut out of the deployed ONNX (the image encoder with the depth net, and the BEV encoder with the head; ORT cannot load the four `bevdet::` plugin ops, as `reference/ort.py` of the package states); (b) the package's fp32 torch reference for the plugin parts (BEVPool, AlignBEV, GatherBEV) and the whole chain; (c) a scratch TensorRT engine of the whole ONNX with TF32 off ("fp32 strict"). (c) equals (b) to 1e-6 (section 2), so the reference is right.
- **Scratch engines** (all built from the stock ONNX with the node's builder settings: 12 GiB workspace, the node's profile; extra marked outputs `input`, depth `bevdet::BEVPool_471`, feat `bevdet::BEVPool_407`, `input.331`): fp16 as deployed (`fp16_m`), fp32 with TF32 (`fp32tf32_m`) and without (`fp32strict_m`), and diagnostic variants of section 3. Diagnosis only: the baseline stays the stock node's engines. Engines are not bit-reproducible between builds (as the baseline note says); the scratch `fp16_m` and the stock fp16 engine give the same boxes to three decimals (section 4 table), and the stale cell values of the two builds have PCC 1.0000.

## 2. Q1 and Q2: the gap is in the engine; where it starts (VERIFIED)

Per tensor, rel-L2 against the fp32 torch reference (cosine and PCC are in `data/t2_*`; max abs in the same files). One frame per column.

| tensor | fp16 019 f0 | fp16 019 f4 | fp16 090 f0 | fp16 090 f4 | fp32 strict 019 f0 | fp32 TF32 019 f0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `input` (Preprocess plugin output) | 5.8e-4 | 5.5e-4 | 6.8e-4 | 6.1e-4 | 0 | 0 |
| depth (softmax over 118 bins) | 1.5e-2 | 2.2e-2 | 1.8e-2 | 1.5e-2 | 1.3e-6 | 1.3e-3 |
| feat (context features, 80 ch) | 4.5e-3 | 4.3e-3 | 3.9e-3 | 3.9e-3 | 1.0e-6 | 1.4e-3 |
| **`curr_bevfeat` (BEVPool output)** | **1.86** | 2.47 | 2.67 | 2.06 | 8e-7 | 1.2e-3 |
| **`input.331` (GatherBEV output, BEV encoder input)** | **1.86** | 1.20 | 2.67 | 1.23 | 8e-7 | 1.2e-3 |
| heatmap_0 | 0.533 | 0.593 | 0.561 | 0.596 | 3.5e-7 | 3.9e-4 |
| reg / height / dim / rot / vel (019 f0) | 0.26 / 0.72 / 0.66 / 1.38 / 1.84 | | | | 4e-4 to 3e-3 | 4e-4 to 3e-3 |

(All cells from `data/t2_*_<frame>.txt`; the reg/height/dim/rot/vel row is for one frame only. The fp16 values of `curr_bevfeat` above 1 mean the engine's BEV map is larger in error than the signal itself, although its absolute maximum, 158.5 against 158.8, is the same.)

**The first stage that deviates beyond fp16 rounding is the BEVPool output.** Everything before it is within fp16 rounding (depth 1.5 %, features 0.45 %). On the hit cells the fp16 BEVPool is accurate: recomputing the pooling in float64 from the engine's own fp16 depth and features gives a **median per-cell relative error of 4.5e-4** over the hit cells (rel-L2 by interval length: 2e-4 for length-1 intervals, 2.4e-3 for the longest, 60 or more points), i.e. the half-precision accumulation of `bev_pool_v2_kernel<half,half>` is harmless. The error sits entirely in the cells **no frustum point lands in** (019: 3,536 of 16,384 cells = 21.6 %; 090: 3,547 = 21.6 %; the table `ranks_bev` is the one the node builds): there the stock fp16 engine's output is **non-zero in 64.9 to 65.9 % of the elements, mean magnitude 2.3 to 2.7 against 0.20 to 0.23 for the hit cells** (max 21 to 28), whereas the true value is 0 (the package's reference and the fp32 engines have exactly 0 there: 0.0 % non-zero). The stale values are the same for two engine builds (PCC 1.0000) and 0.93 to 0.95 correlated between frames 0 and 4 (`data/unhit_stats.txt`, `data/t3_pool.npz`).

Source reading (VERIFIED, `bevdet_vendor` 0.2.1 `src/bevpool_plugin.cu`): the kernel loops over the non-empty intervals only (`CUDA_1D_KERNEL_LOOP(idx, n_intervals * channel)`) and writes `out[curr_c * map_size + ranks_bev[interval_start]]`; no cell outside the intervals is written, and the plugin does not clear its output. In the fp32 engine the BEVPool output is also a network output (`curr_bevfeat`), TensorRT binds it to the caller's buffer (zero from `cudaMalloc`/`cudaMemset`, as in the node), so the untouched cells stay 0. In the fp16 engine the plugin writes half into an internal tensor, which TensorRT places in its activation scratch memory and converts to the fp32 output buffer afterwards, so the untouched cells carry whatever an earlier layer left there.

**Second defect, history (VERIFIED by measurement and by source).** `src/alignbev_plugin.cu`: in fp16 mode `supportsFormatCombination` requires `transforms` (position 1) to be `kHALF`, but `enqueue` passes it to `align_bev_kernel<..>` as `const float *trans`. Predicted effect: the identity transform `[1,0,0,0,1,0]` as halves reads as float32 values of about 2e-41 (see `data/t5b_align_prediction.txt`), so for slots 0 to 3 `ix`, `iy` are about 0 and the kernel returns the history pixel (0, 0) in every cell; slots 4 to 7 read past the 96-byte transform buffer. Measured with the stock plugin library (`data/t5_align.txt`, `t5b`): the aligned maps `adj_bevfeats` of the fp16 engine are **spatially constant** (std 0, max abs 4e-4 to 0.25 against a history of 107 to 159), slots 0 to 3 equal the history pixel (0, 0) to 2e-7 / 1e-5, **rel-L2 of the aligned history against the correct copy: 1.000 (019) and 0.999 (090)**; the fp32 engine reproduces the history copy exactly (0). Effect on the BEV encoder input of frame 4: the 576 history channels have rel-L2 1.0, the 80 current channels are right once defect (1) is out of the way (0.0076 to 0.011).

**The plugin-free network is fine in fp16 (VERIFIED, `data/t4_*`).** TensorRT fp16 against ORT fp32 on the same sub-graph and input (frames 019 f0 and 090 f4): image encoder output depth 3.9e-3 / 3.1e-3 and feat 3.6e-3 / 3.1e-3 rel-L2; per-layer (all 66 Relu outputs) median 3.1e-3 / 2.8e-3, max 5.8e-3 / 5.2e-3, no layer stands out; BEV encoder with head: heatmap 9e-4 / 8e-4, reg 1.6e-3 / 1.3e-3, height 1.7e-3 / 1.4e-3, dim 2.1e-3 / 1.8e-3, rot 6.2e-3 / 5.5e-3, vel 5.4e-3 / 3.0e-3 (per-layer median 2.8e-3 both frames). TF32 for comparison 1e-4 to 1e-3, strict fp32 1e-6.

## 3. Forcing / removing the suspect parts (VERIFIED; the requested layer-precision experiment, in a cleaner form)

The depth softmax and the last layers are not the suspects (the fp16 depth and head layers are accurate); the plugins are. Scratch engines (all with the marked extra outputs, so they are not the stock engines):

| engine | what | heatmap rel-L2 (019 f0 / f4, 090 f0 / f4) | `input.331` rel-L2 (same frames) |
| --- | --- | --- | --- |
| `fp16_m` | as deployed: kFP16, fp16 plugins | 0.53 / 0.59 / 0.56 / 0.60 | 1.86 / 1.20 / 2.67 / 1.23 |
| `fp16_outhalf_m` | as deployed, but `curr_bevfeat` declared a half network output so TensorRT binds the plugin output to the caller's zeroed buffer (removes defect 1 only) | **0.0024** / 0.23 / **0.0023** / 0.19 | 0.0068 / 0.96 / 0.010 / 0.92 |
| `hybrid_m` | kFP16 for the TensorRT layers, the four plugins in fp32 (`current_precision = "fp32"` at build and run; removes defects 1 and 2) | **0.0020 / 0.0017 / 0.0022 / 0.0015** | 0.0062 / 0.0032 / 0.0097 / 0.0031 |
| `fp32tf32_m` (stock-like fp32) | | 4e-4 / 3e-4 / 3e-4 / 2e-4 | 1.2e-3 / 4e-4 / 1.1e-3 / 4e-4 |
| `fp32strict_m` | TF32 off | 3e-7 | 8e-7 / 3e-7 |

Reading: on the key frames with an **empty history** (f0) removing defect (1) alone closes the gap (0.53 to 0.0024); on the frames with a **full history** (f4) defect (2) remains and keeps 0.19 to 0.23 (the engine then sees 576 near-zero history channels where it was trained on real ones); both removed = the fp16 network's own noise (0.15 to 0.22 %). A further engine (network forced to fp32 with `OBEY_PRECISION_CONSTRAINTS` and the plugins left in fp16) is not informative: the garbage in the unhit cells then holds fp32 bit patterns read as half, 3.7 to 3.9 thousand non-finite and 640 to 690 saturated (|v| >= 6e4) elements in `curr_bevfeat`, and the engine produces nothing (`net32_plug16_m`: 0 boxes). That is a further sign that those cells are uninitialised memory.

Box level (same frames, decode threshold 0.1, class-aware matching at 0.5 m, B against A = the stock fp32 engine, key frames 0 and 4 pooled; `compare_detections.py --profile bevdet --card-rule` on the package's own decode, `data/variant_table.txt`):

```
variant           bag   card rec/prec >=0.2   >=0.5 band rec/prec   all-box rec/prec   card score err max/p95
stock fp16        019   0.246 / 0.271         0.789 / 0.679         0.226 / 0.241      0.356 / 0.229
stock fp16        090   0.233 / 0.258         0.667 / 0.652         0.177 / 0.136      0.170 / 0.100
fp16, BEVPool out bound (defect 1 out)
                  019   0.550 / 0.697         0.789 / 0.875         0.602 / 0.643      0.373 / 0.157
                  090   0.654 / 0.639         0.857 / 0.864         0.586 / 0.580      0.167 / 0.090
fp16 net, fp32 plugins (both out)
                  019   0.996 / 0.996         1.000 / 1.000         0.994 / 0.988      0.009 / 0.004
                  090   0.940 / 0.940         1.000 / 1.000         0.961 / 0.956      0.013 / 0.008
fp32 TF32 (scratch)  019 0.998 / 0.998        1.000 / 1.000         0.998 / 0.996      0.000 / 0.000
                  090   1.000 / 1.000         1.000 / 1.000         1.000 / 1.000      0.000 / 0.000
fp32 strict       019   0.998 / 0.998 ; 090 0.992 / 0.992  (>=0.5 band 1.000 / 1.000 on both)
```

The two stock-fp16 rows reproduce the lead's 15-frame figures (0.25/0.22 on 019, 0.13/0.15 on 090; the 2-frame sample is a little higher on 090). The numbers of this table are from 2 key frames per bag (385 to 450 boxes >= 0.2 on 019, 130 to 135 on 090): enough to separate 0.25 from 0.99, not to resolve the third decimal.

## 4. Q3: overflow, and is it a Blackwell / TensorRT 10.8 artefact (VERIFIED and INFERENCE)

- **No overflow evidence (VERIFIED, `data/t10_range.txt`).** ORT fp32, every Conv/Relu/Add/Gemm/Mul/Sigmoid/Softmax/MaxPool/BatchNorm/Resize output of both sub-graphs on frames 019 f0 and 090 f4: largest absolute value **68.8 / 85.6 in the image encoder** (a 512-channel conv of the depth net; softmax logits at most 28.4, so the softmax cannot overflow in a numerically stable implementation) and **964 / 2,426 in the BEV encoder** (the `Add` before the first Relu of the BEV backbone), against 65,504 for fp16; no tensor above 1e4. The BEV feature itself peaks at 159 to 179. In the TensorRT fp16 runs of this task **no inf or NaN in any marked output** (all `nonfinite 0`), including the stock-like engine. So a range problem (activation above 65,504, softmax over large logits) is excluded for these frames.
- **Not arch-specific by mechanism (INFERENCE from VERIFIED source and measurements).** Defect (2) is a type mismatch in the plugin source: independent of the GPU, of the JIT (the vendor library carries only `sm_52` SASS/PTX and runs on sm_120 by driver JIT, baseline section 4) and of TensorRT's tactic choice. Defect (1) is an unwritten output plus TensorRT's placement of the plugin's half output in scratch memory; the hit cells prove the sm_52-PTX kernels are numerically right (4.5e-4). What the stale cells contain depends on TensorRT's memory planner, which depends on the TensorRT version and the tactics chosen; on another GPU or TensorRT version the cells could hold other values (or, if the planner happened to bind the tensor to a zeroed buffer, zeros), but the defect is there in the code. Defect (2) cannot be hidden by any planner: it acts on the transform values.
- **Cannot conclude:** whether the same stock node on another GPU (e.g. Orin) or another TensorRT version gives the same wrong detections (no second GPU here); whether upstream sees it in its own tests (not checked); anything about int8; the effect of `use_adj` off or of an ego pose (the node never sets one). The harness reproduces the node on this machine only.

## 5. Q4: threshold-edge sensitivity of a flat-score model, or a broken engine? (VERIFIED)

Counts of the published boxes by score bin in the stock-node runs (node threshold 0.1, 15 outputs per bag; `data/score_deciles.txt`):

```
bag eng   0.1-0.2 0.2-0.3 0.3-0.4 0.4-0.5 0.5-0.6 0.6-0.7 0.7-0.8 0.8-0.9   total  >=0.5  >=0.2
019 fp32     716    2125     615     204      93      52      35       1     3841    181   3125
019 fp16    1006    1334     673     270     116      81      37       3     3520    237   2514
090 fp32     436     666     229      91      69      36      10       1     1538    116   1102
090 fp16     834     562     291     147      90      51      17       6     1998    164   1164
```

- The model is flat: **55 % of the fp32 boxes (both bags) lie within 0.15 to 0.25**, the median score is 0.24, only 4.7 % (019) and 7.5 % (090) reach 0.5. A pure threshold-edge effect is real and affects the >= 0.2 band most. It is **small compared with the gap**: with the defects removed (`hybrid_m`, fp16 numerics only) the card-rule recall loses 0.4 % (019) and 6 % (090) of the >= 0.2 boxes, and the boxes it loses are the ones at the edge (unmatched reference scores: 3 boxes with p50 0.200, max 0.218 on 019; 8 boxes, max 0.43 on 090). The stock fp16 engine loses 75 to 77 % of them, with unmatched reference scores up to 0.66 (`unmatched_a_scores` in `data/cmp/`).
- The fp16 gap shrinks for the confident boxes, as the lead saw (>= 0.5: recall 0.63 / 0.46 over 15 frames, 0.79 / 0.67 on the two frames here), but **does not vanish and is not an edge effect**: fp32 against fp16 at >= 0.5 still misses 21 to 33 % of the boxes, while the defect-free fp16 gets 1.000 / 1.000 in that band. The class mix is the visible symptom of the corrupted BEV map (019: 1,520 UNKNOWN boxes against 4; 090: 952 against 3, `data/score_deciles.txt`): the unhit cells and the dead history change the head's per-class evidence, not the threshold.
- Matched pairs of the stock fp16 engine also differ in height (z p50 0.42 to 0.46 m) and yaw (median 72.5 deg on 019), which the lead measured; a flat-score effect would move scores near the cut, not box geometry. (REPORTED from `bevdet-baseline.md` 10.5.)

## 6. What this means for the results (the paragraph for the lead)

The as-deployed fp16 TensorRT engine of `bevdet_one_lt_d` is **not a numerically faithful fp16 version of the model**: on this stack its BEVPool plugin leaves the 21.6 % of BEV cells that no camera ray reaches as stale scratch memory (about ten times the magnitude of real features), and its AlignBEV plugin reads the half-precision transforms as floats, which zeroes the whole 8-frame history. The network in fp16 is otherwise accurate (0.1 to 0.6 % rel-L2; max activation 2.4e3 of 65.5e3; no inf or NaN), and with the plugins run in fp32 the fp16 engine agrees with the fp32 engine at card recall/precision 0.996/0.996 and 0.94/0.94 (>= 0.5 band 1.000), against 0.25/0.22 and 0.13/0.15 for the engine as deployed. The fp32 engine reproduces the package's fp32 reference to float noise (1e-6 strict, 1e-3 with TF32) because there the plugin output is bound to the zero-initialised user buffer and the history is aligned correctly. **A TT-versus-fp16 number therefore measures the distance of a correct model to a defective engine, not the accuracy of the TT port**: expect TT versus B16 to be about as low as B32 versus B16 (card rule >= 0.2: about 0.25/0.22 on 019 and 0.13/0.15 on 090; >= 0.5 band about 0.63/0.65 and 0.46/0.57), and no better, whatever the TT quality; it should be reported next to that floor and must not gate. The gating baseline stays the fp32 engine (D1', decided after seeing TRT-only data and before any TT data), and the chip-free positive control for the TT criteria is the defect-free fp16 engine: 0.94 to 0.996 card recall/precision against fp32 with only fp16 numerics (INFERENCE: a bf16-activation TT model has coarser rounding than fp16, so that is an upper bound for what TT can reach against B32 on the flat-score >= 0.2 band; the >= 0.5 band should stay near 1).

## 7. What was not done

- Only 2 key frames per bag (0 and 4) went through the scratch engines; the 15-frame fp16-versus-fp32 numbers are the lead's, from the stock node. The history of frame 4 is the fp32 reference's (identical to the fp32 node's; in the fp16 node it is irrelevant because AlignBEV zeroes it).
- No other GPU, TensorRT version, tactic set or timing cache; the fp16 engine was not rebuilt with a different workspace. Engines are not bit-reproducible, and marking extra outputs changes the fusion (the stock-like `fp16_m` was checked against the stock engine file: same boxes to three decimals).
- No plugin was rebuilt or patched; a fixed vendor library (zero the output in BEVPool, read `transforms` as `__half` or force float I/O for it) was not made, and the node has no parameter that selects fp16 convolutions with fp32 plugins (`precision` sets both), so the `hybrid` engine is a diagnostic only. No upstream report was filed.
- The 15-frame sequence was not rerun through the scratch engines, and no TT run exists.

## 8. Files

New: this page. Outside git, all under `$TTAW_HOME/tmp/p3c/fp16probe/`: `trtlib.py` (build/run helpers, plugin-precision switch), `capture_ref.py` (frame capture in the TT image), `t2_stages.py`, `t3_pool.py`, `t4_subnets.py`, `t5_align.py`, `t5b.py`, `t6_dump.py`, `t7_decode.py`, `t8_compare.sh`, `t9_vs_node.sh`, `t10_range.py`, `build*.py`, `subgraphs.py`, `metrics.py`; results in `data/`. The scratch container `ttaw-p3c-fp16probe` (Autoware image, GPU, `/probe` mounted) can be removed.
