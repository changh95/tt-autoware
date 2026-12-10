# VisionPilot (AutoSteer, AutoSpeed, AutoDrive) on the p150

Status (2026-12-09): all three VisionPilot networks now run together inside **one single captured trace on one
Blackhole p150** as [`changh95/vision_pilot-p150`](https://huggingface.co/changh95/vision_pilot-p150) (`@2c4e3c3`,
image `tt-model/vision_pilot-p150:99a4c4665281`; section 4.7): **5.89 ms** traced replay / **8.96 ms** full streaming
call (**111.6 FPS** for AutoSteer + AutoSpeed + AutoDrive simultaneously, bit-exact `0.0` parity vs running each
network separately). The three earlier single-network packages remain public on Hugging Face
(`changh95/auto_steer-p150`, `changh95/auto_speed-p150`, `changh95/auto_drive-p150`, section 4.4–4.6). The port lives
in its own bundle repository (`~/tt-autoware/visionpilot-p150`, local git); this repository holds the KITScenes side
(`scripts/autoware/kitscenes_lib.py`) and this report. PLAN.md "새 모델" has the decisions.

## 1. What is ported

VisionPilot (`autowarefoundation/vision_pilot`, commit `87a82ec8`) runs three ONNX networks per camera frame
(`VisionPilot/modules/models`); the port runs exactly those files:

| network | file (sha256 prefix) | parameters | input | outputs (as VisionPilot reads them) |
| --- | --- | --- | --- | --- |
| AutoSteer 2.0 | `autosteer_fp32.onnx` (`770d26f4`) | 8.2 M | front frame, top-cropped to 2:1, 1024x512, /255 | `xp`, `h_vector` [64]: path column per network row |
| AutoSpeed 2.0 | `autospeed_fp32.onnx` (`adff7dd9`, = HF `AutowareFoundation/auto_speed` `models/autospeed_2_fp32.onnx`) | 9.3 M | as AutoSteer | [8, 10752]: box + 4 class probabilities per anchor; VisionPilot decodes, thresholds, NMS |
| AutoDrive | `autodrive_fp32.onnx` (`196a8228`) | 10.6 M | (t-1, t) frames warped by the camera homography `C`, 1024x512, ImageNet norm | distance (normalised, 150 m), curvature (x 0.21 1/m), CIPO presence logit |

The `.onnx` files in the vision_pilot repository equal the Google Drive files the model READMEs link (sha256
checked). AutoSteer and AutoDrive have no Hugging Face copy; AutoSpeed's is the same file.

Package names (owner, 2026-12-04): `changh95/auto_steer-p150`, `changh95/auto_speed-p150`,
`changh95/auto_drive-p150`.

## 2. How (bundle `visionpilot-p150`)

- **Graph from the published file.** `tools/fold.py` / the server fold the file for batch 1 (onnxruntime basic
  level: constants, Conv+BN). `plan.py` maps node patterns of the folded graph to device steps on feature maps
  `[H*W, C]`: Conv (+SiLU fused), Conv1d over one position (CTX block) as a linear layer, SiLU, add / mul, channel
  split / concat, max pool, nearest x2, the CTX mean and vector-to-map reshape, and the C2PSA attention block as one
  step. Anything else raises. The few ops after the last feature map (AutoSteer's soft-argmax over 256 columns,
  AutoSpeed's DFL box decode, AutoDrive's MLP) run on the host with a numpy interpreter of the same ONNX nodes.
- **Host check without the chip.** The plan run in numpy on the device layout equals onnxruntime on the published
  files (relL2 <= 3e-5), which checks every layout rule (attention head channel order, CTX reshape, concat order).
- **Input stem as 4x4 space-to-depth.** Uploading the 1024x512 image as one 3-byte row per pixel costs 13 ms on this
  host; as 4x4 cells of 48 bytes 0.85 ms. The first two convolutions (3x3 / 2 twice) are rewritten exactly for cells
  (`stem.py`): conv 1 becomes a 2x2 / 1 convolution producing its output in 2x2 space-to-depth form, with the input
  scaling folded into its weights; AutoDrive's ImageNet offset goes into the bias plus one constant border map, with
  the weights and bias of that conv in two bf16 terms (one bf16 rounding of the large folded bias was a per-channel
  error at every pixel: distance relL2 1e-2 instead of 1e-3).
- **Traces.** One ttaw `TraceRunner` holds every network loaded on the device (one variant each, all warmed before
  any capture). Per frame: uint8 cells upload, typecast, the plan, the cut maps packed into one float32 readback
  (maps of <= 32 channels transposed first).
- **AutoDrive stream form.** The two backbone branches (on t-1 and t) are the same computation (checked step by step
  in `Plan.branches`), so frame t's backbone output is frame t+1's previous-frame input: a stream keeps it on the
  device (a trace state), one backbone and one upload per frame. The first frame of a stream returns
  `ready: false`, as VisionPilot returns nothing on its first frame.
- **Precision.** bf16 activations, fp32 accumulation (HiFi4 + packer L1 accumulation for every conv and matmul), the
  CTX mean as a matmul with a float32 output. Two-term weights everywhere (bf16 hi + lo) cost 30 % more time and did
  not reduce the AutoDrive differences consistently, so only the AutoDrive stem uses them.

## 3. Data: KITScenes Multimodal (owner decision 2026-12-04)

VisionPilot and AutoE2E use KITScenes Multimodal v2.0.0 (KIT-MRT, CC BY-NC 4.0 + terms, gated on Hugging Face;
owner accepted the terms). Scenes are val scenes in both v1.0.1 and v2.0.0 (AutoE2E's KITScenes checkpoint was trained
on v1.0.1 train; 113 such scenes), daytime, moving; 12 picked (Frankfurt 8, Karlsruhe 4; arterial and local roads,
20-60 s). Only `camera_ring_front` is downloaded for VisionPilot (6.8 GB for the 12 scenes; this host fetches about
1-3 MB/s from Hugging Face).

**Virtual front camera.** VisionPilot wants one front camera of 52-55 deg horizontal FOV and 1-2 MP;
`camera_ring_front` is a distortion-free pinhole of 87.2 deg (3504x2272, f = 1841 px). A crop of a rectified pinhole
around its principal point, resized, is a pinhole with the same orientation, so `kitscenes_lib.py extract` renders a
54 deg, 1920x1080 camera (f = 1884 px, principal point at the centre; bilinear, the crop is scaled by 1.02) and stores
JPEG q95 frames with the ego speed and pose. AutoSteer / AutoSpeed then get VisionPilot's own pre-processing
(top-crop to 2:1, resize to 1024x512); AutoDrive gets the homography of its training crop (the 50 deg centre of the
54 deg camera, `center_crop_homography`).

## 4. Results

### 4.1 Agreement with the fp32 network on KITScenes

The three networks on the p150 against onnxruntime (fp32, CPU) on the published files, frame by frame, same network
images (OpenCV 4.11 on both sides); AutoDrive on consecutive pairs (t-1, t). All 12 scenes, 4,210 frames (session
`w15_kits12`, 2026-12-04):

| | AutoSteer `xp` diff (px of 1024) | AutoSpeed recall / precision (same class, IoU >= 0.5) | AutoDrive distance diff | curvature diff p99 | CIPO presence equal |
| --- | --- | --- | --- | --- | --- |
| all 12 scenes | median 0.24, p99 4.0, max 22.4 | 99.68 % (40,235 of 40,364) / 99.63 % (of 40,386) | median 0.11 m, p99 0.73 m | 1.8e-3 1/m | 99.90 % of 4,198 pairs |

| scene (city, road) | frames | `xp` median / p99 / max | recall / precision | distance median / p99 | curvature p99 (1/m) | presence equal | stream vs pair, max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `04a39028` (Frankfurt, arterial) | 280 | 0.12 / 3.1 / 9.5 | 99.90 % / 99.80 % | 0.12 / 0.61 m | 5.1e-05 | 100.00 % | 0.00228 |
| `3a616875` (Karlsruhe, local) | 500 | 0.43 / 5.0 / 16.3 | 99.56 % / 99.33 % | 0.16 / 0.78 m | 1.8e-03 | 100.00 % | 0.0227 |
| `6f47eb66` (Karlsruhe, local) | 600 | 0.24 / 3.9 / 15.0 | 99.70 % / 99.68 % | 0.08 / 0.66 m | 2.6e-03 | 100.00 % | 0 |
| `9ffae20c` (Karlsruhe, arterial) | 400 | 0.25 / 4.5 / 13.5 | 99.67 % / 99.67 % | 0.09 / 0.70 m | 2.4e-03 | 99.75 % | 0.0173 |
| `ba2f9a7d` (Frankfurt, local) | 270 | 0.22 / 3.6 / 22.4 | 99.60 % / 99.38 % | 0.13 / 0.97 m | 1.4e-03 | 100.00 % | 0 |
| `ba826f49` (Frankfurt, arterial) | 370 | 0.14 / 2.9 / 8.3 | 99.73 % / 99.80 % | 0.06 / 0.93 m | 8.2e-05 | 100.00 % | 0 |
| `c78f7cc6` (Karlsruhe, arterial) | 220 | 0.13 / 2.3 / 10.8 | 99.79 % / 99.59 % | 0.17 / 0.69 m | 5.5e-05 | 100.00 % | 0 |
| `ced33ece` (Frankfurt, local) | 300 | 0.21 / 3.5 / 14.5 | 99.39 % / 99.63 % | 0.15 / 0.56 m | 2.1e-04 | 100.00 % | 0.000526 |
| `d7b1c9c6` (Frankfurt, arterial) | 360 | 0.33 / 5.0 / 18.0 | 99.77 % / 99.73 % | 0.04 / 0.54 m | 1.5e-04 | 99.72 % | 0 |
| `d96782f8` (Frankfurt, local) | 430 | 0.34 / 4.1 / 11.6 | 99.61 % / 99.19 % | 0.13 / 0.76 m | 2.4e-03 | 99.77 % | 0.00931 |
| `eca7bf3a` (Frankfurt, arterial) | 280 | 0.21 / 3.7 / 9.1 | 99.77 % / 99.68 % | 0.13 / 0.64 m | 1.1e-03 | 100.00 % | 0 |
| `fd274f08` (Frankfurt, local) | 200 | 0.22 / 3.8 / 9.0 | 99.55 % / 99.25 % | 0.25 / 0.62 m | 1.1e-04 | 99.50 % | 0 |

- AutoSpeed: 80 % of the unmatched detections (of the 280 listed, at most 40 per scene) have a raw class
  probability within 0.02 of VisionPilot's effective threshold 0.405: bf16 noise moves them across it.
- AutoDrive curvature: the Karlsruhe scenes have tight turns (|curvature| up to 0.11 1/m, radius 9-50 m); there the
  largest differences are 5-10 % of the curvature (0.47 deg of front-wheel angle at most in `9ffae20c`), while the
  fp32 network itself jumps from -0.046 to +0.062 between frames.
- Stream form vs two-frame form on the device: equal in most pairs; 5 of 12 scenes have a few pairs that differ
  (largest 0.023 in a logit). `9ffae20c` gave 0 in an earlier session (`w10_kits`) and 0.017 here, so this is
  run-to-run variation on the device, not a property of the stream form (cause not investigated).

### 4.2 Speed (one p150a, batch 1, warm)

| | AutoSteer | AutoSpeed | AutoDrive pair | AutoDrive stream |
| --- | --- | --- | --- | --- |
| traced graph (replay) | 2.5 ms | 3.5 ms | 4.2 ms | not timed alone |
| network call on a KITScenes frame (upload, device, readback, host tail), median over 12 scenes | 4.9 ms | 6.6 ms | 7.6 ms | 4.3 ms |

The three networks on one chip take about 16 ms per frame (with the stream form; 20 ms before section 4.5), far inside VisionPilot's 10 Hz.

### 4.3 Serving

`VP_NETWORK=<net> uvicorn tt_visionpilot.server.app:app` (one network per server, as the packages pin it): all three
pass `server/smoke_test.py` (health, ETH dispatch and the 12x10 grid in `/info`, the shipped synthetic sample against
its stored fp32 reference, AutoDrive also in the stream form, 400 on a bad request). The sample is a procedurally drawn
road scene (no third-party data) with two cars that AutoSpeed detects.

### 4.4 Published packages (2026-12-05)

Owner decisions (2026-12-05): AutoSteer's and AutoDrive's unmodified ONNX files go to `weights/` of their own package
repositories (with `weights/SOURCE.md`: source commit, sha256, the Apache-2.0 wording of the VisionPilot README),
and the packages are public.

| package (HF revision) | weights (pinned commit) | image |
| --- | --- | --- |
| `changh95/auto_steer-p150@7d7fddc` | `changh95/auto_steer-p150@c6f1e13` `weights/autosteer_fp32.onnx` | `tt-model/auto_steer-p150:fa75306679b0` |
| `changh95/auto_speed-p150@7fedee6` | `AutowareFoundation/auto_speed@cee87c3` `models/autospeed_2_fp32.onnx` | `tt-model/auto_speed-p150:070274e20fb0` |
| `changh95/auto_drive-p150@c147de1` | `changh95/auto_drive-p150@541c0fd` `weights/autodrive_fp32.onnx` | `tt-model/auto_drive-p150:c57de22eb1ae` |

The three images share the code (`code_sha256` `42b4eae881fe`) and differ in the serve environment (`VP_NETWORK`).
Before the push each image was served as `tt-model serve` starts it, with no local weights (`bin/built_smoke.sh`): the
server downloaded its pinned weights from Hugging Face and all three passed the smoke test (chip window
`w16_built_pinned`, first start 42-63 s of kernel compilation). Release steps (bundle): `packaging/gen.py`,
`tt-model package --container packaging/<pkg>.yaml`, `packaging/finish_stage.py <stage>` (writes `build_info.json`;
drops the self-referencing `base_model` that tt-model writes when the weights repo is the package repo),
`tt-model push <stage> --public`. After the push, `scripts/tt/install_tt_tooling.sh --skip-cli --models "changh95/auto_steer-p150 changh95/auto_drive-p150 changh95/auto_speed-p150"` (pinned to the three revisions above) pulled
the three packages and verified them: tag, recorded image id, `build_info.json` and OCI config all match (2026-12-05).

### 4.5 Optimization round (2026-12-06, owner: "나머지 Auto 시리즈의 model optimization 도 해주고, 호스트쪽 안 줄인거
있으면 그거도 줄여줘")

Where a call's time went (`tests/dev_breakdown.py`, golden sample 0, median of 30): the device replay is 2.5 / 3.5 /
4.3 ms; AutoSpeed spent 5.6 ms more on the host (packed readback of 10,752 anchors x 68 channels in float32 0.8 ms,
the NCHW unpack 0.9 ms, the numpy tail 3.8 ms, decode + NMS 0.4 ms).

| change (bundle `visionpilot-p150`) | before | after |
| --- | --- | --- |
| AutoSpeed's host tail for the anchors over the class threshold only (`outputs.AutoSpeedRows`, straight from the cut rows, no unpack): the class rows of all anchors through the sigmoid and the threshold, the DFL softmax / expectation and the box only for the anchors that pass, in a fixed summation order | API call 10.6 ms (postprocess 3.1 ms) | 6.4 ms (0.5-1.4 ms) |
| the s2d4 input pack as one strided copy of 12-byte items | 0.63 ms | 0.38 ms |
| `host.fastio` (strict base64, OpenCV JPEG decode; earlier today) | request decode 19.6 ms | 7.0 ms |

The fast tail gives the same detections as the full numpy tail on all 4,210 KITScenes frames (boxes within
1.2e-4 px: the full tail's BLAS matmul rounds by row position, the fast one sums the 16 bins in order). Device side:
the graphs are bound by op count, not by the math: HiFi2 convs gain 0.04-0.08 ms per network (2 %), a two-stage
`mean` (the 128 x 256 map's mean runs on one core) was slower (375 -> 478 us); both dropped.

Republished 2026-12-06 evening with the cards' KITScenes demo videos (`media/<pkg>_kitscenes_demo.mp4`, two val scenes
`9ffae20c` and `d7b1c9c6`, 25 s each, drawn from the device outputs of `tests/dev_kitscenes.py --save`; sources and
licences in each repo's `media/ATTRIBUTION.md`):

| package (HF revision) | image | network call on a KITScenes frame, median (before) |
| --- | --- | --- |
| `changh95/auto_steer-p150@5b21240` | `tt-model/auto_steer-p150:5f0d4fe5e6fb` | 4.9 ms (5.2) |
| `changh95/auto_speed-p150@9319ce6` | `tt-model/auto_speed-p150:84f65f24ef5b` | 6.6 ms (10.6) |
| `changh95/auto_drive-p150@08b189c` | `tt-model/auto_drive-p150:ab70cfc8e062` | 7.6 ms pair, 4.3 ms stream (7.9, 4.5) |

Each packaged image passed `bin/built_smoke.sh` (served as `tt-model serve` starts it, weights from Hugging Face).

### 4.6 The demo videos: what was wrong, what the outputs mean (2026-12-06, owner: "AutoDrive 데모 보면 엄청 이상해", "AutoSteer 데모도 보면 불안정한 부분이 많아")

**Not the port.** On the two scenes of the first videos the p150 matches onnxruntime fp32 frame by frame (`xp`
median 0.25 / 0.33 px of 1024, curvature 2e-5 1/m, distance 0.04-0.09 m; session `x5_final`) and the frame-to-frame
jumps are the same size on both (AutoSteer path at 20 m: median 5.0 vs 5.0 px, p95 57 vs 57 px).

**What the videos did wrong.** They drew the raw per-frame outputs: AutoSteer's 64 waypoints joined as a line, and
AutoDrive's curvature as an arc 60 m ahead. Upstream VisionPilot shows neither (`modules/safety_guardian/fusion`,
`modules/visualization`): AutoSteer's waypoints go to the road through the camera homography, a RANSAC quadratic
(0.20 m inliers, 80 tries, at least 12 inliers, |CTE| <= 3 m) is drawn as a 2 m corridor, and particle filters smooth
CTE / yaw (300 particles) and curvature (fusing the path's with AutoDrive's `0.21 raw`); AutoDrive's curvature is
shown only as a number / steering-wheel angle (its training label is the driver's steering through a bicycle model,
wheelbase 2.984 m, ratio 16.8, ZOD), and the CIPO distance goes through a 500-particle filter gated at presence
probability 0.40. The first scene, `9ffae20c`, also starts with a left turn across tram tracks, the networks' worst
case.

**What the networks do on this data** (device outputs, 12 scenes, the curvature the car drove from the logged poses
over +-0.5 s as the yardstick):

| | intersection turns (driven radius < 50 m, 637 frames): direction right | straight roads (2,540 frames): above 0.01 1/m |
| --- | --- | --- |
| AutoSteer path curvature (VisionPilot fit + filter) | 59 % | 3.4 % |
| AutoDrive curvature, raw | 66 % | 2.2 % |
| AutoDrive curvature, VisionPilot filter | 65 % | 1.9 % |

Straight roads are fine; intersection turns are not (`9ffae20c`, driven radius 12 m: AutoDrive gives 0 or the wrong
sign for the first 3 s of the turn, then the right curvature). AutoSteer was trained on TuSimple (US highways),
OpenLane (Waymo, US) and CurveLanes (China) with the lane centre line as ground truth; none has German streets or
tram tracks. VisionPilot's camera recommendation (windscreen dash cam, 1-3 deg down) differs from KITScenes' roof
camera (1.85 m above the road, level).

**AutoDrive's input, checked.** VisionPilot's C++ warps the camera image with `C` = the camera's ground homography
onto its fixed ZOD model view `V` (`scripts/find_homography_C_matrix.py`); the port uses the 50 deg centre crop of
AutoDrive's training loader. With the exact `C` of the virtual camera (bundle `tools/ad_ground_homography.py`, CPU, 12
scenes): the curvature is no better (turn direction 63 % vs 67 % with the crop, correlation with the driven curvature
0.18 vs 0.34), the CIPO distance is less biased against AutoSpeed's closest level-1 box on the road (median +0.1 vs
+2.8 m, |error| 4.3 vs 5.6 m). The rows of the road agree between the two views (centre line at 10 / 20 / 50 m:
rows 465 / 361 / 299 crop, 467 / 362 / 299 `V`); `V` is about 1.2x wider across. The package input stays the crop.

**New videos** (bundle `3133128`): `tools/vp_fusion.py` is a numpy port of `lateral_fusion.cpp` /
`longitudinal_fusion.cpp` (default `Config`, seeded), used only to draw. AutoSteer: the raw waypoints as dots and
upstream's corridor of the RANSAC fit, an inset tracing the filtered path curvature against the driven one.
AutoDrive: steering-wheel dial (raw / filtered / driven), the same as a 15 s trace, the filtered CIPO distance as a
bar. AutoSpeed: the closest in-path box labelled with its road distance (`select_cipo`). Scenes `ba826f49` (arterial)
and `d96782f8` (local road, two intersection turns), 25 s each; the cards state the limits above. Uploaded as card +
media commits (no repackaging; built images unchanged): `changh95/auto_steer-p150@64c1894`, `auto_speed-p150@5b6db6d`,
`auto_drive-p150@3cdbc3e`. `install_tt_tooling.sh` (anonymous, `--force-pull`) verifies all six checks at these revisions (2026-12-07).

### 4.7 Unified 3-in-1 VisionPilot on one p150 (`changh95/vision_pilot-p150`, 2026-12-09)

All three VisionPilot networks (AutoSteer 2.0, AutoSpeed 2.0, AutoDrive; 28.1 M parameters total) are fused into one
captured trace (`VP_NETWORK=all`, `all/stream` mode) on a single Blackhole p150:

- Shared uint8 wide-row stem kernel (`vp_stem`) unpacks and normalizes the front frame once on-device for AutoSteer and
  AutoSpeed, while AutoDrive runs on the same trace with stateful frame-pair buffering; all three outputs return in one
  zero-copy transfer.
- Speed (batch 1, warm, 1 p150a): **5.89 ms** traced device replay, **8.96 ms** full streaming call (**111.6 FPS**
  for all 3 models simultaneously, vs 10.82 ms summed across 3 separate calls).
- Parity on 12 KITScenes val scenes (4,210 frames at 10 Hz vs fp32 onnxruntime):
  - Unified 3-in-1 vs single-model device outputs: **`0.0` (bit-exact)** across all three networks.
  - AutoSteer `xp` diff (1024 px width): median `0.201 px` / p99 `4.55 px` / max `19.1 px`.
  - AutoSpeed recall / precision (same class, IoU ≥ 0.5): `99.72%` / `99.73%`.
  - AutoDrive distance median / p99: `0.134 m` / `0.952 m`; CIPO presence agreement `99.88%`.
- Published as [`changh95/vision_pilot-p150@2c4e3c3`](https://huggingface.co/changh95/vision_pilot-p150) (image
  `tt-model/vision_pilot-p150:99a4c4665281`, added to the HF `autoware` collection), with a combined KITScenes demo
  video linking `kitscenes.com` on the model card and on the `demo-videos` GitHub release, verified anonymously.

## 5. Upstream notes (for the later PRs)

- VisionPilot's AutoSpeed decode applies a sigmoid to the class outputs (`auto_speed.cpp post_process`, also the
  Python visualisers), but the ONNX file already ends in a sigmoid: the effective rule keeps raw probabilities
  >= 0.405 and reports scores in [0.5, 0.731]. The port reproduces it as is.
- `homography_C_matrix.yaml` (AutoDrive's warp) is not in the repository; AutoDrive's training crop
  (`load_data_auto_drive.py`) is a 50 deg centre crop, which the port's `center_crop_homography` reproduces.

## 6. Reproduce

```bash
# KITScenes frames (kitscenes venv) and the CPU reference (vp-ref venv: onnxruntime 1.23.2, OpenCV 4.11)
python3 scripts/autoware/kitscenes_lib.py extract --root ~/data/tt-autoware/kitscenes --scene <id> \
    --out ~/data/tt-autoware/visionpilot/kitscenes_frames
cd ~/tt-autoware/visionpilot-p150/code && python -m tt_visionpilot.tools.kitscenes_ref \
    --frames ~/data/tt-autoware/visionpilot/kitscenes_frames --weights <vision_pilot>/VisionPilot/modules/models/weights \
    --out ~/data/tt-autoware/visionpilot/kitscenes_ref
# on the chip (stops and restores the Diffusion Planner server)
cd ~/tt-autoware/visionpilot-p150 && bin/chip_session.sh <name> 'python -m tt_visionpilot.tests.dev_kitscenes'
bin/chip_session.sh <name> '!bin/devserve_smoke.sh autosteer autospeed autodrive'
```

## 7. Open

- Autoware RViz demo with AutoE2E side by side (QB2): not started. On QB2 the four chips fit VisionPilot (3) and
  AutoE2E (1), which needs `ttserve.sh` to allow more than one server (Phase 5 D1).
