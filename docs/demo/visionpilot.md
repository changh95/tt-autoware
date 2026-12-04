# VisionPilot (AutoSteer, AutoSpeed, AutoDrive) on the p150

Status (2026-12-04): the three networks run on one Blackhole p150 from the published ONNX files, through a Python API
and the HTTP server of the Autoware collection; all three pass their smoke tests and agree with the fp32 CPU run on
KITScenes frames. Not yet packaged on Hugging Face (open decisions in section 7). The port lives in its own bundle
repository (`~/tt-autoware/visionpilot-p150`, local git); this repository holds the KITScenes side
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
images (OpenCV 4.11 on both sides); AutoDrive on consecutive pairs (t-1, t). Scenes so far:

| scene (city, road) | frames | AutoSteer `xp` diff median / p99 / max (px of 1024) | AutoSpeed recall / precision (same class, IoU >= 0.5) | AutoDrive distance diff median / p99 | curvature diff p99 (1/m) | CIPO presence equal |
| --- | --- | --- | --- | --- | --- | --- |
| `ba826f49` (Frankfurt, arterial) | 370 | 0.14 / 2.9 / 8.3 | 99.73 % / 99.80 % | 0.06 / 0.93 m | 8.2e-5 | 100 % |
| `9ffae20c` (Karlsruhe, arterial) | 400 | 0.25 / 4.5 / 13.5 | 99.67 % / 99.67 % | 0.10 / 0.70 m | 2.4e-3 | 99.75 % |
| `d7b1c9c6` (Frankfurt, arterial) | 360 | 0.33 / 5.0 / 18.0 | 99.77 % / 99.73 % | 0.04 / 0.54 m | 1.5e-4 | 99.72 % |

- AutoSpeed: of the 26 unmatched detections of `ba826f49`, 22 have a raw class probability within 0.02 of the
  effective threshold 0.405 (bf16 noise moves them across it).
- AutoDrive curvature: `9ffae20c` has tight turns (|curvature| up to 0.11 1/m, radius 9-50 m); the largest
  differences are 5-10 % of the curvature in those frames (0.47 deg of front-wheel angle at most), while the fp32
  network itself jumps from -0.046 to +0.062 between frames there.
- Stream form vs two-frame form on the device: equal bit for bit on 1,126 of 1,127 pairs; one pair of `d7b1c9c6`
  differs by 0.006 (cause not found).

### 4.2 Speed (one p150a, batch 1, warm)

| | AutoSteer | AutoSpeed | AutoDrive pair | AutoDrive stream |
| --- | --- | --- | --- | --- |
| traced graph (replay) | 2.5 ms | 3.5 ms | 4.2 ms | not timed alone |
| call on a 1920x1080 frame (pre-processing, upload, device, readback, host tail), median | 5.2 ms | 10.8 ms | 8.0 ms | 4.5 ms |

The three networks on one chip take about 20 ms per frame (with the stream form), far inside VisionPilot's 10 Hz.

### 4.3 Serving

`VP_NETWORK=<net> uvicorn tt_visionpilot.server.app:app` (one network per server, as the packages pin it): all three
pass `server/smoke_test.py` (health, ETH dispatch and the 12x10 grid in `/info`, the shipped synthetic sample against
its stored fp32 reference, AutoDrive also in the stream form, 400 on a bad request). The sample is a procedurally drawn
road scene (no third-party data) with two cars that AutoSpeed detects.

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

- Packaging: the three tt-model manifests are generated (`packaging/gen.py`) and validate; `auto_speed-p150` is being
  built. AutoSteer's and AutoDrive's weights need a Hugging Face home (tt-model only points at HF repositories):
  proposed, the unmodified files in `weights/` of their own package repositories, pinned by commit.
- The remaining 9 KITScenes scenes (downloading), then the cards' numbers.
- Autoware RViz demo with AutoE2E side by side (QB2): not started. On QB2 the four chips fit VisionPilot (3) and
  AutoE2E (1), which needs `ttserve.sh` to allow more than one server (Phase 5 D1).
