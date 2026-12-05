# AutoE2E (Reactive v1.0, KITScenes checkpoint) on the p150

Status (2026-12-05): **the port runs on one p150, traced and stateful, and agrees with upstream fp32 more closely
than upstream's own bf16 run** on 12 KITScenes scenes (626 steps; section 6). Python API, HTTP server and the
tt-model package are built and pass their smoke tests; the package is public on Hugging Face
(`changh95/auto_e2e-p150@31ffdfe`, owner decision 2026-12-05). Speed: 1.76 s of device time per step, ~3.3 s per served step (the model's cadence is 2 Hz). Bundle: `~/tt-autoware/auto_e2e-p150` (local
git). Package name: `changh95/auto_e2e-p150` (owner decision 2026-12-04). Data: KITScenes Multimodal
(owner decision 2026-12-04), through AutoE2E's own preprocessed val shards.

## 1. The model

Upstream `autowarefoundation/auto_e2e` @ `4dfe81e9` (Apache-2.0 code); weights `AutowareFoundation/auto_e2e` @
`881e6a83`, `models/kitscenes-epoch-5/checkpoint.pt` (sha256 `120a2163...`, CC BY-NC-SA 4.0), 79.9 M parameters,
loads `strict=True` with `weights_only=True`.

Per step: 6 cameras at 512 px, the front camera again at 1024 px, 7 history frames on a 500 ms grid, 3 x 4 pinhole
matrices (current and history frames, all mapping the CURRENT ego frame into each image), a 14 + 2 channel
450 x 300 navigation raster (Lanelet2 map + route), 64 x 4 ego history. Output: 64 x (acceleration, curvature) at
10 Hz, rolled out to a 6.4 s trajectory.

Network: ResNet-50 + FPN (4 levels of 256 channels) per view; a 6-layer BEVFormer-style encoder per frame (300 x 200
BEV, 0.6 m cells; t1 self-attention, 4-level spatial cross-attention, 8 heads x 8 points); the 1024 px front view
through a gated cross-attention residual; T8 temporal fusion (8 BEVs concatenated, 2048 channels, 3 ResNet blocks
at 300 x 200); navigation raster encoders and a deformable map-BEV fusion; a GRU planner unrolled for 64 steps.

Full recon (shapes, ops, FLOPs, ONNX export, file:line references): `~/ttaw-phase0/logs/autoe2e_port/recon.md`.
Key numbers: 16.7 TFLOP per stateless step, of which the BEV encoder is 10.2; 4.62 G bilinear sample points per step
before visibility rebatching. The streaming state is the FPN pyramids of the last 7 frames (~117 MB bf16 per stream):
the history BEVs cannot be cached, because each step rebuilds them in the current ego frame.

## 2. References

- CPU fp32 golden (recon): one KITScenes val sample (`93b7a937...f000045`), inputs, outputs and module
  intermediates in `~/data/tt-autoware/auto_e2e/ref/`. Upstream's stateless path and its stateful cache path agree
  bit for bit; ADE 1 / 3 / 5 s 0.08 / 0.56 / 1.65 m against the logged trajectory.
- Evaluation set: the 12 KITScenes scenes of the VisionPilot check (val in both v1 and v2, so not in AutoE2E's
  training split), through AutoE2E's preprocessed `kitscenes-val/v3.5` partitions: 12 partitions, 3,110 samples,
  3.4 GB (shard -> scene map from the tar headers: `hf_kitscenes_val/partition_scenes.json`).
- Per-sample references on the RTX 5090 of this host (`tools/gpu_reference.py`): fp32 (TF32 off) and upstream's own
  bf16 autocast (the precision of the published metrics); the bf16-vs-fp32 spread is the noise floor the p150 port is
  compared against.

## 3. Port form (bundle `reference/port_form.py`)

The BEV encoder rewritten in the device's schedule, same math: layer 0's self-attention is a constant (its inputs are
learned embeddings only); the reference points, visibility masks and per-camera visible-cell lists come from the 3 x 4
matrices on the host; the cross-attention offsets / weights are computed once per cell (upstream: once per camera)
and sampled only on the visible (cell, camera) rows; the t1 self-attention is one 8-point attention per head (two
queue entries of 4 points, weights 0.5 x softmax per entry, one value map).

Check against upstream on the golden sample (CPU fp32, `tests/host_port_form.py`):

| | relative L2 | max abs diff |
| --- | --- | --- |
| reference points / masks | 0 / equal | 0 |
| one BEV frame (current frame, before the front fusion) | 2.1e-6 | 5.0e-4 |
| front fusion | 2.4e-9 | 4.8e-7 |

Visible rows of the golden frame per camera: 29,542 / 14,915 / 15,633 / 9,691 / 9,447 / 9,671 (88,899 = 24.7 % of
6 x 60,000).

## 4. Feasibility on one p150 (bench `tests/dev_msda_bench.py`, 2026-12-05)

The BEVFormer-small p150 port's fused deformable-attention kernel (`msda_k`: Q16.16 positions, fp32 corner weights,
fp32 accumulation) at AutoE2E sizes, and `ttnn.linear` on 60,000 rows:

| | time |
| --- | --- |
| SCA, one level, 48 value maps (8 heads x 6 cameras), 92,160 rows x 8 heads x 8 points | 6.7-6.9 ms (1.14-1.16 ns per point; the map size 64^2 .. 8^2 does not matter) |
| TSA, 8 maps of 300 x 200, 60,000 rows x 8 heads x 8 points | 4.4 ms |
| linears per layer (offsets + weights, value / output projections, FFN; 15-24 TFLOPS) | ~5 ms |

Per encoder layer and frame ~37 ms (SCA 4 levels ~27 ms), 48 layer-frames per step: **~1.8 s per step for the
encoder alone, ~2 s per step in total (0.5 Hz) as is**. Upstream's design cadence is 2 Hz (500 ms history grid). The
SCA sampling is 70 % of it and compute-bound in the kernel (per 32-query x head item: 32 corner-weight broadcasts
and 32 products at HiFi4). Ways forward, in order: a 4-level kernel (one program per SCA, fp32 accumulation over the
levels), the fidelity of the weight broadcast, skipping sample points outside the image, then the frame split over
several chips (the 8 BEV frames are independent until T8). QB2 chip layout (owner direction 2026-12-05): one chip
per VisionPilot network and one chip for AutoE2E, so the frame split over chips is not planned.

## 5. Device port (bundle `tt/`, `host/`)

Split: the device runs the image branch (ResNet-50 + FPN, BatchNorm folded, cameras as batch), the 8 BEV frames,
the front fusion, T8 and the map fusion; the host runs the geometry (reference points, visibility, the rebatched
rows of every frame), the navigation encoder (it depends only on the rasters, so it overlaps the device), the GRU
planner (its 64-step lookup samples 8 points per step: the value projection after the sample is exact) and the
rollout. The host parts are exact against upstream (navigation BEV and planner controls rel 1e-7 or 0).

The deformable attention uses the BEVFormer-small port's `msda_k` kernel, vendored and extended: value maps shared
by head blocks (the t1 self-attention's two queue entries over one 300 x 200 map), the level's 8 point columns
inside a head's 32-column softmax (4-level cross-attention, one call per level), the merged sampling-projection
layout, and per-camera row segments read at run time from a device table (the visible-cell counts per camera vary
from frame to frame: front 29.5k-39.6k, rear 2.3k-9.4k, total ~88k; one 98,304-row capacity covers them).
Device unit test against a numpy emulation: rel L2 1.7e-3 (bf16) in every form.

Golden sample, everything on the device from the images (`tests/dev_step.py`):

| stage | rel L2 vs upstream fp32 | PCC |
| --- | --- | --- |
| FPN levels (6 x 512 px / 1024 px front) | 2.4-3.1 % | >= 0.9995 |
| one BEV frame from the golden FPN | 0.46 % | 0.99999 |
| 7 history BEVs / current BEV (from device FPN) | 1.2-1.7 % / 1.5 % | >= 0.99985 |
| T8 image BEV / fused BEV | 2.5 % / 2.9 % | 0.9997 / 0.9996 |
| **controls (acceleration, curvature)** | **1.9 %** (max abs 0.003) | **0.99992** |

Trajectory (upstream rollout) vs the fp32 golden's: 1 mm at 1 s, 7.8 mm at 3 s, 2.1 cm at 5 s. ADE against the
logged trajectory 0.080 / 0.561 / 1.642 m (golden 0.080 / 0.563 / 1.646 m).

Times, untraced, every frame from its images: images (8 x 6 views + front) 1.19 s, 8 BEV frames 2.65 s, front +
T8 + map fusion 0.21 s, host planner 17 ms. One BEV frame profiled: 335 ms, of which the cross-attention kernel
169 ms and its glue (projections, position build, softmax, value maps, camera scatter) ~94 ms; the stateful form
runs the image branch on the current frame only (~0.15 s).

### 5.1 Stateful traced runner (`tt/runner.py`)

The FPN pyramids of the last 7 frames stay on the device as trace state (a ring, slot 0 the oldest); one `step`
replay runs the image branch on the current 6 views and the 1024 px front, the 8 BEV frames, the front fusion, T8
and the map fusion, and shifts the ring; `push` (image branch only) primes a stream from its 7 history frames. The
host uploads the backbone inputs (bf16), the geometry of the 8 frames and the front, and the navigation BEV. On the
golden sample the primed stateful step gives the same controls as the stateless run (rel L2 1.88 % to upstream fp32),
as upstream's own cache path does.

### 5.2 Speed work so far (one BEV frame, profiled, golden sample)

| change | frame | note |
| --- | --- | --- |
| first device frame | 321 ms | cross-attention kernel 169 ms, glue ~94 ms |
| pixel-pair value maps (BEVFormer port's `pairmap2` kernels) | 231 ms | the kernel was bound by its 32-byte value reads (probe: 7.1 ms with reads, 2.1 ms without); a 128-byte read now brings two corners: 6.8 -> 3.4 ms per level call, same values bit for bit |
| t1 self-attention with the kernel's own softmax (compact logits) | 221 ms | removes an 8x padded logit projection, a head split and a softmax |
| tried: anchors added in the kernel (fp32 offsets + table, `LOCF`) | 249 ms | correct, but the per-point float -> int work on the reader RISC-Vs costs more than the device add it saves; kept as an option, unused |
| tried: the 32-column softmax inside each of the 4 level calls | slower | repeats the softmax 4x per item; unused |
| tried: 4 corner steps per DEST acquire in the compute kernel | same | the compute side is not the bound |

The cross-attention kernel is now bound by the per-point scalar work of its reader RISC-Vs (positions decoded per
point and row), the rest of a frame by memory-bound glue (projections over 98,304 rebatched rows, the camera
scatter, the value maps). Full step (stateful, traced): ~2.2 s device + host geometry / navigation (0.7 s, to be
overlapped with the device).

### 5.3 More speed work

| change | frame | note |
| --- | --- | --- |
| value projections straight to L1, fp32 adds of the bf16 partials (no typecast passes) | 202 ms | same results (frame rel 4.606e-3 vs 4.602e-3) |
| host geometry of the 9 frames and the navigation encoder in parallel threads | - | host part 0.68 -> 0.37 s |

Step (traced replay) 1.76 s; with uploads and readback 2.2 s; the uploads (~0.4 s) are mostly host-tilized
geometry tables (the anchor table of 9 frames, [Q, 1] scale / visibility tensors padded to tiles): the next item.

## 6. KITScenes evaluation (12 scenes, 626 steps)

The 12 scenes of the VisionPilot check (val in KITScenes v1 and v2, so not in AutoE2E's training split), through
AutoE2E's own preprocessed `kitscenes-val/v3.5` partitions; one evaluator lane per scene (every 500 ms: the
stateful stream of upstream's evaluator; the first step primes the FPN ring from the sample's 7 history frames).
Device inputs dumped through upstream's loader (`tools/dump_inputs.py`), the device run is `tests/dev_eval.py`
(bundle 37c2b38), the references upstream `predict_control` on the RTX 5090 (`tools/gpu_reference.py`, torch 2.11
cu128; fp32 with TF32 off agrees with the recon's CPU golden to 3.5e-7), compared by `tools/compare_eval.py`:

| against the fp32 reference | p150 port | upstream's own bf16 autocast |
| --- | --- | --- |
| controls rel L2, median / p95 / max | 0.93 % / 4.3 % / 12.0 % | 1.40 % / 5.1 % / 14.6 % |
| trajectory distance at 1 s, median / p95 | 1.3 / 5.8 mm | 4.0 / 12.9 mm |
| at 3 s | 1.1 / 3.4 cm | 3.6 / 9.7 cm |
| at 5 s | 3.4 / 10.8 cm (max 53 cm) | 10.3 / 27.2 cm (max 49 cm) |

| ADE / FDE against the logged trajectory | 1 s | 3 s | 5 s |
| --- | --- | --- | --- |
| p150 port | 0.136 / 0.268 | 0.708 / 1.902 | 1.814 / 5.137 |
| upstream fp32 | 0.137 / 0.268 | 0.708 / 1.902 | 1.815 / 5.139 |
| upstream bf16 | 0.137 / 0.269 | 0.714 / 1.918 | 1.827 / 5.170 |

Device time per step in the evaluation 2.13 s (upload + replay + readback), host 0.6 s.

## 7. API, server, package

- `api.AutoE2E` (ttaw `ModelBase`): the 6 cameras (any size; resized as upstream's KITScenes loader does), their
  K and `T_ref_from_camera` into the model's ego frame, `stream` (id, reset, `T_world_from_ego`) and the ego
  history / optional navigation rasters per 500 ms step -> 64 x (x, y, yaw, speed, accel, curvature). The host
  keeps the last 7 steps' projections and poses: history projections `P_k inv(T_k) T_now`; a reset copies the
  current step into the history (upstream's no-history behaviour). `tests/dev_api.py`: the API reproduces the
  runner's controls exactly (difference 0) on the golden frame.
- Server: `server/app.py` (ttaw `create_app`); `SERVING.md`; smoke test on a synthetic sample (a straight road seen
  by a synthetic 6-camera rig, rasters, ego history; no third-party data) against its upstream fp32 reference:
  trajectory ADE 1.8-2.0 cm, FDE 5.5-6.1 cm.
- Package `auto_e2e-p150` (tt-model container v5.1): weights pointer `AutowareFoundation/auto_e2e@881e6a83`
  (CC BY-NC-SA 4.0, not redistributed); the packaged image passes the smoke test served as `tt-model serve`
  starts it (first start on an empty kernel cache 96 s).
- Public on Hugging Face since 2026-12-05 (owner decision): `changh95/auto_e2e-p150@31ffdfe` (image
  `tt-model/auto_e2e-p150:b6f032f80564`), in the `autoware` collection. It was first pushed private;
  `tt-model push --public` then flipped the visibility without a new commit. `install_tt_tooling.sh` passes all six
  checks anonymously (tag suffix, image present, recorded image id, `build_info`, config is the digest, OCI config).
  While the repo was private the anonymous `build_info` / `oci_config` fetches failed (HTTP 401) and were checked by
  hand with the token.

## 8. Plan

1. (done) Device BEV encoder frame, image branch, T8, front and map fusion; host navigation and planner.
2. (done) One full step against the golden.
3. (done) Stateful traced runner, KITScenes evaluation, API, server, package.
4. (done) Hugging Face (public, 2026-12-05), install verify.
5. Speed on one chip: device-side tiling of the per-step tables, the cross-attention kernel's reader work, the camera
   scatter.
6. QB2 (owner direction 2026-12-05): AutoE2E on one chip, ~2.7 s per served stream step (estimate: 0.46 s host
   pre-processing + ~2.2 s device with uploads; ~0.4 Hz, about 5x below the 2 Hz cadence); VisionPilot one chip
   per network. Proposal for the side-by-side demo: replay the log in lockstep with AutoE2E (0.5 s of log per
   step, both models on the same frames) and show the recording sped up, labelled. Four servers at once need
   `ttserve.sh` to allow more than one server (Phase 5 D1).

## 9. Open

- Licence: the checkpoint is CC BY-NC-SA 4.0 (non-commercial); the package will point at the upstream repository at
  the pinned commit, not redistribute it. Booth use needs a legal check (PLAN.md).
- The navigation raster for a live Autoware run (Lanelet2 map + route through upstream's rasterizer) is host work and
  not part of the KITScenes evaluation (the shards carry the rasters).
