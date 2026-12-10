# METEOR 2: CPU reference, p150 port and Autoware demo

Status, 2026-12-09, Machine 1 (megakernel steps 14–18b published as `changh95/METEOR-2-p150@e697da5`, image
`tt-model/meteor-2-p150:d3bffdd5efcc`, `default_profile: megakernel`, section 5.9). Both forms of METEOR 2 run on the
p150 and in the Autoware demo (`run_meteor_demo.sh --model meteor2 --form megakernel|gather|npu`); **the default
profile and demo form is `megakernel`** (**23.02 ms** device profiler / **26.7 ms** device call / **33.8 ms** `model()`
= **29.6 FPS**). The package is public on Hugging Face as
[`changh95/METEOR-2-p150`](https://huggingface.co/changh95/METEOR-2-p150), with the updated megakernel demo video on
its card and in the GitHub `demo-videos` release, and is served with `ttserve.sh` like the other packages (section 5).
Plan and decisions: PLAN.md, section "새 모델".

METEOR 2 (`AutowareFoundation/meteor2` v1.0, revision `0f10c8ee`, Apache-2.0, trained by TIER IV) is the successor of
METEOR 1 (v157, the model of the first demo, published as `changh95/meteor-p150`; [meteor.md](meteor.md)). Same
eight-camera rig (TIER IV's Co-MLOps DRS), same kind of outputs plus a 6 s ego path, metric depth and 3D occupancy. Like
METEOR 1 it has no Autoware node.

## 1. Two forms of one network

| | Gather | NPU |
| --- | --- | --- |
| Camera-to-BEV lift | exact geometric lift; K and T_cam_ego are run-time inputs, evaluated with GridSample | learned block low-rank maps, constant MatMul / Slice / Add only |
| Parameters | 19.4 M | 370.3 M (351.5 M of them the lift maps) |
| ONNX | 82 MB | 1.48 GB |
| Other camera rigs | runs (accuracy on another rig not measured by TIER IV) | no: the rig geometry is inside the weights |
| Card accuracy, in-house validation (vehicle AP / ped AP / BEV mIoU / OCC mIoU / 3 s ADE / 6 s ADE route / no route) | 0.495 / 0.213 / 0.186 / 0.197 / 0.554 / 1.424 / 1.529 m | 0.488 / 0.212 / 0.185 / 0.190 / 0.559 / 1.431 / 1.532 m |

The card's own numbers put the two forms within 0.01 of each other on every metric. The choice for the demo will
therefore most likely come from the p150 (device time, real-time rate) and from the data: if the demo data becomes
KITScenes (6 cameras of another rig), only the Gather form can run, and the KITScenes fine-tune of METEOR 2 is not
released.

Not available: METEOR 2 Nano (weights "coming soon"; one 720x1280 camera, so a separate package when they come) and the
KITScenes fine-tune (research only, not released).

## 2. Inputs, as built here

`scripts/autoware/meteor2_lib.py` builds every input the way tier4/METEOR's validation pipeline does
(`bevlane/dataset.py` at commit `d1a541ff`; the module docstring has the details):

- images: 8 cameras, RGB uint8 1152x648. The public demo scenes are 768x432, so each image is upscaled x1.5 with
  `cv2.INTER_CUBIC` on the 0..1 float image and rounded to uint8; K rows 0 and 1 are multiplied by 1.5. (The p150
  server does the upscale itself, by default with the same interpolation on the uint8 image: section 4.)
- `v0` from the scene's `ego_motion.npz`; `acc` = backward difference of v0 over 2 frames (the npz `acc` looks ahead,
  so the pipeline uses it only as a target).
- `ego_hist`: 8 rows of 0.5 s (speed, acceleration, yaw rate, curvature) from the poses up to now. At 5 Hz, every
  other 0.5 s window ends between two frames and is interpolated, as upstream does.
- `route`: either 13 zeros (no route) or 6 points 5..50 m ahead along the path that was actually driven plus a flag.
  The driven path knows where the car went (a navigation oracle); TIER IV's 6 s numbers with route use the same.

Checks: `python3 -B scripts/autoware/test_meteor2_lib.py` (58 checks with cv2 and the demo scenes on disk, 55 without
cv2). Among them: the future path rebuilt from the scene's poses matches the scene's own 3 s targets `wp` within 0.3 m.

## 3. CPU reference run

```
~/ttaw-phase0/venv/meteor2-ref/bin/python -B scripts/autoware/meteor2_ref.py [--forms gather npu] [--route none recorded]
~/ttaw-phase0/venv/meteor2-ref/bin/python -B scripts/autoware/meteor2_ref.py --compare <dir A> <dir B>
```

The venv holds onnxruntime 1.23.2 (the version the model card checked the ONNX files with), numpy and
opencv-python-headless. The weights live outside git in `~/data/tt-autoware/meteor2/<revision>/` (sha256 checked
against the release's `SHA256SUMS` at every run). Runs write to `$TTAW_HOME/logs/meteor2_ref/<run>/`.

Run of 2026-12-03 (`$TTAW_HOME/logs/meteor2_ref/20261203_{gather,npu}`, comparisons in
`compare_gather_vs_npu_{none,recorded}.json` next to them): both TIER IV demo scenes on disk, `valday` (147 frames)
and `arterial_day` (148 frames), 5 Hz, both route modes, onnxruntime 1.23.2 on the host CPU with 8 threads.
Which demo scenes METEOR 2 was trained on is not published (the card says the four scenes of its demo video are not in
its training set, without naming them), so this is not a held-out score.

Ego path against the recorded drive, frames with the full 4 s ego history (4.5 s into each scene and later):

| | 3 s ADE | 3 s FDE | 3 s minADE (best of 3) | 6 s ADE, no route | 6 s ADE, route | CPU ms (median) |
| --- | --- | --- | --- | --- | --- | --- |
| Gather | 0.403 m | 0.820 m | 0.283 m | 1.251 m | 1.177 m | 2,269 |
| NPU | 0.426 m | 0.885 m | 0.310 m | 1.359 m | 1.231 m | 2,201 |

3 s: 224 frames with a 3 s future (the last 3 s of each scene have none); 6 s: 193 frames with a 6 s future.
Per scene (3 s ADE): Gather 0.331 / 0.477 m, NPU 0.350 / 0.504 m (`arterial_day` / `valday`).

- Gather is a little better on these scenes, by 0.023 m on average (median 0.017 m), better on 127 of 224 frames.
  That matches the card (0.554 against 0.559 m on TIER IV's in-house validation): the two forms are about equal.
- The first 4.5 s of a scene run with a partly empty ego history. There the NPU form holds up better on `valday`
  (3 s ADE 0.52 against 1.02 m over 21 frames; `arterial_day` 0.79 against 0.73 m). The card says behaviour with a
  zero history is not characterised; a demo should start the clock 4.5 s into a scene or say so.
- The route input changes only the 6 s head: with the route of the driven path, the 6 s ADE drops by 0.07 m (Gather)
  and 0.13 m (NPU) over both scenes; the 3 s path (bit for bit), boxes, traffic light, lanes and occupancy are the
  same with and without it (the chosen 6 s paths move by 0.15 / 0.19 m on average).
- CPU time says nothing about the p150; it only shows both graphs run on onnxruntime as released.

How far the two forms agree on the same frame (`--compare`, no route, 295 frames):

| | value |
| --- | --- |
| traffic light class the same | 98.0 % of frames |
| BEV lane map argmax the same | 95.0 % of cells |
| occupancy argmax the same | 79.9 % of voxels |
| boxes of Gather found by NPU / of NPU found by Gather (3 m vehicle, 1.5 m VRU) | 83.3 % / 78.9 % |
| boxes per frame, Gather / NPU | 20.0 / 21.1 |
| same best ego candidate | 88.1 % of frames |
| distance between the two chosen 6 s paths | 0.55 m on average |

The two forms are two trained networks, not two compilations of one: they differ as much as that table shows, and the
p150 port of each form is to be checked against its own form here, not against the other form.

## 4. The p150 port (`changh95/METEOR-2-p150`)

Made in the porting bundle `~/tt-autoware/METEOR-2-p150` (its own git repository, like `meteor-p150`); package
`name` `meteor-2-p150`, profiles `gather` (default) and `npu`, server container `tt-model-meteor-2-p150-<profile>`.
The HTTP shape is the one this page proposed before the port: `POST /predict` with the eight images, calibration,
`ego_speed` and the optional `acc`, `ego_hist`, `route`; the response keeps `meteor-p150`'s field names and adds
`trajectory_6s`, `plan.paths_6s` and the occupancy (the bundle's `SERVING.md`).

How the network runs on the chip (one traced program per frame, bf16 activations with fp32 accumulation):

- The image branch (ResNet-18, FPN, the 2D heads) runs on all eight cameras as one batch. The stem's 7x7 stride-2
  convolution is computed as an exactly equal 4x4 stride-1 convolution over a space-to-depth copy of the image that
  the host builds while it upscales; the input normalisation is folded into that convolution, so the device takes
  the raw uint8 pixels.
- Polar features (context x depth distribution per camera column) are 2,304 small batched matmuls with an explicit
  program config (ttnn's default config was 36x slower here).
- Gather lift: the bilinear camera-to-BEV sampling becomes a table of up to 12 taps per BEV cell (row index into the
  polar features and an fp32 weight, the mean over cameras folded in), computed on the host once per calibration and
  applied on the device as an embedding plus a weighted sum. NPU lift: the 684 block low-rank terms as batched
  matmuls on the device.
- The BEV trunk and heads, the lane-map argmax and the occupancy decision (most likely non-free class and
  1 - p(free) per voxel) run on the device; only compact outputs come back (about 5 MB per frame).
- The host finds the box peaks exactly in fp32 (5 x 5 local maxima of the heatmap), a second short trace gathers the
  box rows at those cells, and the host runs the ego MLPs (candidates, 3 s and 6 s paths, light, steering) in fp32.

Checks against the fp32 CPU reference of section 3 (same inputs; `meteor2_ref.py --compare`, 295 frames, no route):

| | Gather | NPU |
| --- | --- | --- |
| same chosen ego candidate / same traffic-light state | 99.0 % / 99.7 % | 99.0 % / 99.0 % |
| distance between the chosen 6 s paths (mean) | 0.049 m | 0.054 m |
| lane map argmax / occupancy argmax cells equal | 99.73 % / 98.25 % | 99.70 % / 98.38 % |
| boxes of the CPU found on the p150 / p150 boxes found on the CPU | 98.6 % / 96.7 % | 98.5 % / 96.4 % |
| 3 s ADE against the recorded drive, p150 (CPU) | 0.410 m (0.403 m) | 0.434 m (0.426 m) |
| 6 s ADE with the route of the driven path, p150 (CPU) | 1.187 m (1.177 m) | 1.243 m (1.231 m) |

Most of the box differences are boxes near the 0.30 threshold, which bf16 moves across it: of the 5,905 boxes of
the Gather reference, 76 are missing on the p150 and 201 are added, 51 and 151 of them scoring below 0.35 (NPU: 94
of 6,213 and 227; 62 and 185). The box percentages in the table are shares per frame, averaged over the frames.

Speed (batch 1, warm, the same 295 frames through the Python API, 768x432 JPEGs decoded on the host):

| | Gather | NPU |
| --- | --- | --- |
| device time per frame (upload, traced graph, readback, box-row gather), median | 84.5 ms | 112.8 ms |
| upscale + space-to-depth, median | 22.8 ms | 21.2 ms |
| whole API call, median / p90 | 115 / 135 ms | 142 / 156 ms |

Published on 2026-12-04 as [`changh95/METEOR-2-p150`](https://huggingface.co/changh95/METEOR-2-p150) (public, image
`tt-model/meteor-2-p150:8509dbffe363`, 3.2 GB, Hub revision `a540985`). The card shows the Gather demo video of
section 5 (`media/`; `media/ATTRIBUTION.md` gives the sources: the scenes are CC BY 4.0, for research and
demonstration use). Like the other packages, the repo also carries `build_info.json` (image, base images and tt-metal
of the build). `install_tt_tooling.sh` pulls and verifies it. Its `oci_config` check now also accepts a package built
on a classic-store Docker such as this machine's: the image digest is then the image config itself, and the manifest
is found through `image/index.json`. Served from the pulled package with `ttserve.sh` (07:44-07:59):

| | Gather | NPU |
| --- | --- | --- |
| first start, `ttserve.sh start` to ready | 682 s: 590 s weight download from `AutowareFoundation/meteor2` (once per machine), 90 s kernel compile | 88 s (kernel compile) |
| package smoke test (synthetic sample against its CPU reference) | PASS: 5 of 5 boxes, path ADE 0.039 m, lane cells 99.4 % | PASS: 5 of 5, 0.037 m, 98.5 % |
| 10 warm requests of the sample, median: client round trip / device / server total | 181 / 92 / 162 ms | 194 / 114 / 180 ms |
| `run_meteor_demo.sh --model meteor2 --form gather`, offscreen without recording | `valday` 147 of 147, `arterial_day` 148 of 148, 0 failed, round trip median 153 / 155 ms | |

Without the recording (software GL and ffmpeg on the same host) the demo keeps up with every camera set.

## 5. The Autoware demo (`run_meteor_demo.sh --model meteor2`)

The METEOR demo of [meteor.md](meteor.md) with `--model meteor2 --form gather|npu`: same bags (TIER IV scenes, the
768x432 JPEGs as they are), same container, RViz layout and recording; the server is
`tt-model-meteor-2-p150-<form>`. What changes for METEOR 2 (`meteor_node.py`, `meteor_lib.py`):

- Inputs: the node keeps the odometry it has seen (`/localization/kinematic_state`, pose and speed) and builds v0,
  acc and the 0.5 s ego history from it (`meteor_lib.EgoHistory`, checked equal to the CPU reference's inputs in
  `test_meteor_lib.py`). No route (the demo has no navigation goal) and no `stream` (METEOR 2's server keeps no
  state between frames).
- The trajectory and the plan band are the 6 s path (12 points), the other two modes' 6 s paths as thin lines.
- `/meteor/occupancy` (`PointCloud2` x y z rgb, base_link): occupied voxels (the server's display gate) of the
  classes that stand in the way: obstacle, vehicle, two-wheeler, pedestrian, pole / sign (`OCC_SHOWN`). Road and
  sidewalk are the lane map's job; vegetation and buildings fill the roadside and hid the boxes in the first test
  video. Drawn as 0.36 m boxes, alpha 0.55.
- Box labels: METEOR 2's `vehicle` / `pedestrian` become METEOR 1's `VEHICLE` / `VRU`, so the Autoware messages and
  colours are the same. The VRU threshold default of METEOR 1 (`vru_threshold` 0.4) is not sent: METEOR 2 uses its
  card's 0.30 for both classes.
- Title: "METEOR 2 (TIER IV) on Tenstorrent p150 | Autoware | gather form" (or npu).

```bash
scripts/tt/install_tt_tooling.sh --skip-cli --models changh95/METEOR-2-p150      # pull, once (3.2 GB)
scripts/tt/ttserve.sh stop diffusion-planner
scripts/tt/ttserve.sh start changh95/METEOR-2-p150 gather --wait 2400 --attach-net ttaw
scripts/autoware/run_meteor_demo.sh --model meteor2 --form gather --record
scripts/tt/ttserve.sh stop changh95/METEOR-2-p150 gather
scripts/tt/ttserve.sh start diffusion-planner --wait 900 --attach-net ttaw
```

To try changes to the port itself, the porting bundle's `bin/demo_session.sh <form> [run_meteor_demo args]` does the
same with the bundle's code (it stops and restores the planner server).

Recorded runs of 2026-12-04 with the packaged image (`tt-model/meteor-2-p150:0f13125974a6`, served as
`tt-model serve --profile <form>` would serve it; it passed the package smoke test first: 5 of 5 boxes, path ADE
0.039 m Gather / 0.037 m NPU, lane cells 99.4 % / 98.5 % equal to the sample's CPU reference). Both TIER IV scenes,
replay rate 1.0 (5 Hz), 1920 x 1080 at 30 fps, recorded while the Autoware RViz container renders in software GL on
the same host:

| | Gather (`demo_20261203T190314Z`) | NPU (`demo_20261203T191041Z`) |
| --- | --- | --- |
| frames processed, `valday` / `arterial_day` | 146 of 147 / 147 of 148 | 130 of 147 / 132 of 148 |
| failed requests | 0 | 0 |
| client round trip, median (p90) | 165.8 (192.9) / 162.8 (188.7) ms | 193.4 (221.6) / 191.7 (216.6) ms |
| server, median: decode / upscale + space-to-depth / device / postprocess / total | 18 / 11 / 88 / 18-21 / 156 ms | 17-19 / 11 / 115 / 19-22 / 183-187 ms |
| boxes per frame (vehicle + pedestrian), `valday` / `arterial_day` | 10.1 + 6.0 / 17.8 + 6.9 | 10.6 + 6.6 / 18.0 + 7.5 |
| video | 58.1 s, 64.6 MB | 58.3 s, 64.2 MB |

The two forms see the same scenes alike (counts above; light red on `arterial_day` in 112 / 104 frames, green 30 /
27). The NPU form needs 27 ms more on the device and so misses about one camera set in nine at 5 Hz. Before the host
work of 2026-12-04 (camera upscale on the uint8 image, `METEOR2_RESIZE`), the Gather server spent 42 ms upscaling
and the run processed 130 of 147 / 129 of 148 sets (round trip 193-196 ms).

### 5.1 Host optimization round (2026-12-06, owner: "METEOR2 도 계속 해")

The device graph is unchanged (its 78 ms replay is spread over many 1-2 ms ops); the host path around it was the
slack. All outputs are unchanged: the 295 frames of both scenes, both forms and both route settings give the same
arrays as the previous build (1,180 output files compared), and the two demo scenes' 2,360 JPEGs decode to the same
pixels.

| change (bundle `METEOR-2-p150`) | before | after |
| --- | --- | --- |
| request decode in the server (8 JPEGs, base64): `host/fastio.py` in front of the vendored `ttaw.io` (one strict `binascii` pass instead of a whitespace regex; OpenCV's decode of complete RGB JPEGs, the GIL released; anything else goes the vendored way) | 19 ms | 2.4 ms |
| upscale + space-to-depth: each camera resized straight into a reused padded canvas, the 2 x 2 blocks by `cv2.merge` of the even / odd canvas rows | 9.5 ms | 2.6 ms |
| response JSON (`to_dict`): lane PNG and occupancy npz at zlib level 1 (the same decoded arrays), the occupancy gate without `np.isin` | 17.8 ms | 5.6 ms |
| frame upload: `ttnn.from_torch` of the uint8 rows instead of the generic host-tensor conversion | 10.7 ms | 4.9 ms |

Through the Python API on the 295 frames (`scripts/eval_scenes.py`, session `m16_eval`), median / p90:
Gather 115 / 135 -> 101 / 118 ms, NPU 142 / 156 -> 128 / 147 ms (device 84 / 113 ms, unchanged).

Republished as `changh95/METEOR-2-p150@072db80` (image `tt-model/meteor-2-p150:26a9d690c94a`; card speed rows
updated, the demo video kept). The packaged image passed the smoke test for both profiles (Gather 5 of 5 boxes, path
ADE 0.039 m; NPU 5 of 5, 0.037 m) and ran the Autoware demo offscreen (`demo_session.sh` with the built image):

| | Gather | NPU |
| --- | --- | --- |
| frames processed, `valday` / `arterial_day` | 146 of 147 / 148 of 148 | 147 of 147 / 147 of 148 |
| client round trip, median (p90) | 120.6 (150.8) / 123.0 (152.0) ms | 155.9 (182.1) / 161.2 (192.4) ms |
| before this round (offscreen, Gather) | 153 / 155 ms | |

`install_tt_tooling.sh` passes all six checks anonymously.

### 5.2 Device round (2026-12-06, owner: "METEOR 2 모델의 최적화")

Device profile first (`scripts/dev_prof.py`: one eager frame under the device profiler, every conv / ttnn call
followed by a profiler dump, so each program is attributed to its call): 72.8 ms of kernel time per Gather frame, of
which convs 41 ms, residual adds 6.5 ms, layout conversions 6.3 ms, the lift / paint gathers 6.0 ms, the polar
permutes 2.9 ms.

| change | device kernel time per frame | agreement with the fp32 CPU network (295 frames, no route) |
| --- | --- | --- |
| start | 72.8 ms | path 0.049 m, same best 99.0 %, light 99.7 %, lane 99.73 %, occupancy 98.25 %, boxes 98.6 / 96.7 % |
| feature convs at HiFi3 (`METEOR2_CONV`; heads stay HiFi4) | -2.3 ms | the same (path 0.048 m, light 100 %, boxes 98.6 / 97.0 %) |
| tried: HiFi2 | -4.5 ms | boxes of the CPU found 98.6 -> 96.0 %, light 99.7 -> 98.3 %: dropped (the convs are not bound by the math) |
| the lift and the paint as one gather + weighted-sum kernel each (`tt/gws.py`, `kernels/gws_*.cpp`: per block of 32 cells the reader gathers each tap's table rows, the compute tilizes them and sums `diag(w_t) @ rows_t` in fp32 DEST): no table pad, no gathered copy, no channel-repeated weight table, no tap sum | lift 6.0 -> 1.6 ms, paint 2.0 -> 0.7 ms | the same; vs fp64 the kernel is more precise than the op chain (1.7e-3 vs 2.3e-3 relative) |
| the gather tables in L1 (random 64 / 128-byte row reads) | lift 0.5 ms, paint 0.3 ms | the same outputs |
| the polar stage's per-column layout by a TILE permute (no untilize, RM permute, tilize) | polar 6.0 -> 3.6 ms | the same products bit for bit |
| **all** | **62.9 ms** | path 0.048 m, same best 99.0 %, light 100 %, lane 99.74 %, occupancy 98.27 %, boxes 98.6 / 97.0 % |

The NPU form takes the HiFi3 convs only (its lift is the low-rank matmuls): device 112.6 -> 110.4 ms through the API,
agreement unchanged (path 0.051 m, same best 99.3 %, boxes 98.5 / 96.2 %).

Through the Python API on the 295 frames (`eval_scenes.py`, session `m24`), median / p90: Gather device 84.3 -> 74.7
ms, `model()` call 101 / 118 -> 92 / 111 ms; NPU device 112.6 -> 110.7 ms, call 128 / 147 -> 127 / 150 ms.

Republished as `changh95/METEOR-2-p150@97999e3` (image `tt-model/meteor-2-p150:651f36f95935`; card speed and agreement
rows updated, the demo video kept). The packaged image passed the smoke test for both profiles (Gather 5 of 5 boxes,
path ADE 0.047 m; NPU 5 of 5, 0.035 m) and ran the Autoware demo offscreen:

| | Gather | NPU |
| --- | --- | --- |
| frames processed, `valday` / `arterial_day` | 147 of 147 / 148 of 148 | 147 of 147 / 148 of 148 |
| client round trip, median (p90) | 113.5 (139.5) / 119.4 (143.1) ms | 156.0 (182.5) / 154.9 (183.8) ms |
| before this round (5.1) | 120.6 (150.8) / 123.0 (152.0) ms | 155.9 (182.1) / 161.2 (192.4) ms |

### 5.3 Demo video re-recorded (2026-12-06, owner: "METEOR 2 데모 새로 찍은거 맞아?")

The card still showed the recording of 2026-12-04 (image `0f13125974a6`). Re-recorded with the published image
`tt-model/meteor-2-p150:651f36f95935` (`demo_session.sh gather --record` with `TTAW_M2_BUILT`; smoke test PASS first,
5 of 5 boxes, path ADE 0.047 m), RViz in software GL on the same host:

| | 2026-12-04 video | 2026-12-06 video |
| --- | --- | --- |
| camera sets processed, `valday` / `arterial_day` | 146 of 147 / 147 of 148 | 147 of 147 / 148 of 148 |
| client round trip, median | 165.8 / 162.8 ms | 128.3 / 121.7 ms |
| server total / device, median | 156 / 88 ms | 120.8 / 75.6 ms, 113.8 / 75.7 ms |

Run `~/ttaw-phase0/logs/meteor/demo_20261206T140228Z` (58.2 s, 64.2 MB). Uploaded with the caption and
`media/ATTRIBUTION.md` updated: `changh95/METEOR-2-p150@62cf971` (bundle `1ded8ee`). `install_tt_tooling.sh` (anonymous, `--force-pull`) verifies all six checks at these revisions (2026-12-07).

### 5.4 Post-training quantization probe (2026-12-07, owner: "PTQ를 해서라도 속도를 더 올려볼 수 없을까?")

On the p150 the PTQ formats are block floats: `bfloat8_b` / `bfloat4_b` (16 values share an exponent) for weights and
activations, with a lower math fidelity (LoFi), no calibration set needed. Device profile of one Gather frame
(`scripts/dev_prof.py`, now taking `METEOR2_CONV`) and the 295 demo frames against the fp32 CPU reference
(`meteor2_ref.py --compare`), session `m25_ptq`:

| feature convs (heads stay HiFi4, fp32 weights) | device ms | path vs fp32 (m) | lane | occupancy | box recall / precision | box centre (m) |
| --- | --- | --- | --- | --- | --- | --- |
| HiFi3, bf16 weights (published) | 62.86 | 0.048 | 99.7 % | 98.3 % | 98.6 / 97.0 % | 0.030 |
| HiFi3, bfp8 weights | 62.46 | 0.245 | 98.5 % | 90.3 % | 91.2 / 89.8 % | 0.217 |
| HiFi2, bfp8 weights | 60.21 | 0.262 | 98.5 % | 90.1 % | 89.2 / 90.9 % | 0.215 |
| LoFi, bfp8 weights | 57.91 | 0.335 | 97.8 % | 86.2 % | 80.2 / 92.8 % | 0.193 |
| LoFi, bfp4 weights | 57.46 | 7.13 | 75.5 % | 55.7 % | 23.9 / 81.2 % | 0.763 |

Per group (LoFi + bfp8 weights on that group only; `METEOR2_CONV_RULES`, experiment knob, empty by default), and
bfp8 activations out of the ResNet stages (`METEOR2_ACT_RULES`):

| variant | device ms | path (m) | occupancy | box recall / precision |
| --- | --- | --- | --- | --- |
| ResNet stages | 61.00 | 0.148 | 95.5 % | 96.1 / 93.3 % |
| stem conv only (bfp8, HiFi3) | 62.68 | 0.180 | 94.1 % | 93.4 / 92.0 % |
| FPN + `f_x` | 62.08 | 0.075 | 96.0 % | 95.5 / 96.4 % |
| 2D heads' convs (`ctx`, `depth`, `pp_mix`, `segproj`) | 61.77 | 0.161 | 95.6 % | 94.4 / 97.1 % |
| BEV stage | 61.76 | 0.104 | 92.2 % | 89.7 / 97.4 % |
| ResNet stages: bfp8 activations | 62.69 | 0.079 | 97.6 % | 97.7 / 96.2 % |
| ResNet stages: bfp8 activations + LoFi bfp8 weights | 60.78 | 0.124 | 95.9 % | 95.8 / 93.6 % |

Not adopted. The most a block-float PTQ buys is 5.4 ms (8.6 %) and it costs every agreement row (bfp4 breaks the
model); each group alone gives 0.2-1.9 ms for 2-9 points of box recall or occupancy; bfp8 activations, which halve
the bytes the convs move, give 0.17 ms. So the device time is neither math- nor byte-bound: it goes to the number of
ops and their data-movement steps (halo, reshard, tilize; 264 profiled ops, convs 38.9 ms of 62.9 ms, the rest adds,
layout changes, permutes and upsampling), as the earlier rounds found.

### 5.5 The `megakernel` profile (2026-12-07, owner: "METEOR 2는 profile 만들어서 'megakernel' profile 만들어줘. 이 데모를 위해서 완벽한 megakernel을 만들어줘")

A third serve profile, `megakernel` = the Gather form with `METEOR2_FUSED=1`: the model's op chains as single
kernels (`tt/fused.py`, `ttnn.generic_op` like the gather kernel) and the BEV trunk kept in L1. Device time per Gather
frame (`scripts/dev_prof.py`, sum of the profiled ops):

| step (bundle commit) | what | device ms | outputs vs `gather` |
| --- | --- | --- | --- |
| published `gather` | | 62.86 | |
| 1 (`5f1977c`) | `occ_post`: the occupancy classes (82 ops: slab slices, max / exp / divide / eq chain) in one fp32 pass (2.96 -> 0.38 ms); `lane_argmax`: the lane logits' add + channel argmax (2.13 -> 1.11 ms); `gather_add`: nearest up-sampling + residual add as row gather + tilize + add, at the four up-samplings (image FPN 2.15 -> 1.19 ms) | 56.61 | identical (295 / 295 frames) |
| 2 (`b0fee5e`) | `polar`: the polar stage (two permutes, transpose, batched matmul, permute) as one kernel: per half column block the tile halves in L1, columns copied out, tilize, transpose, P^T C in fp32 DEST, rows scattered (3.59 -> 1.35 ms) | 54.31 | identical |
| 3 (`1903a35`) | `METEOR2_KEEP_L1`: the BEV trunk (`b0`, `b1`) and the occupancy branch keep their conv outputs in L1 | 52.77 | 279 / 295 identical (a few occupancy cells, one box by 1 mm: the L1 path blocks the convs differently); agreement with fp32 unchanged |

Tried and dropped: weight / activation double buffering (at most -0.35 ms), split reader, `enable_activation_reuse`
(fails on the image convs; on the BEV L1 convs it hung the chip, and the planner server then needed a reset), merging
sibling convs (+0.5 ms), stem variants (16-channel padding, act blocks 128-1024, the window columns folded into 48
channels for a 4x1 conv: slower), block-float PTQ (5.4). Keeping the other BEV groups in L1 does not fit (400 x 250 maps).

Built and published as `changh95/METEOR-2-p150@3cfd716` (image `tt-model/meteor-2-p150:e0e5be10d9b4`; bundle
`e9e37d1`; anonymous `install_tt_tooling.sh` verify OK); all three profiles
passed the package smoke test with the built image (megakernel 5 of 5 boxes, path ADE 0.047 m, as gather) and ran the
Autoware demo, 295 of 295 frames each:

| profile | round trip, median (`valday` / `arterial_day`) | server device, median |
| --- | --- | --- |
| `megakernel` (recorded: the card's new video) | 107.4 / 105.9 ms | 65.7 / 65.6 ms |
| `gather` | 113.8 / 114.6 ms | 75.1 / 75.4 ms |
| `npu` | 153.6 / 151.9 ms | |

The remaining device time is the convolutions (about 38 ms) and the residual adds on the large maps (about 4 ms), all
bound by DRAM traffic on 8 x 162 x 288 x 64-128 maps; going further needs hand-written conv kernels that keep the
maps in L1 across layers (a fused stem conv + max pool, a persistent BEV-stage kernel).

### 5.6 Hand-written conv kernels in the `megakernel` profile (2026-12-07, owner: "응 진행해")

The next level of 5.5: the convolutions themselves as kernels (`tt/fused.py`, `ttnn.generic_op`), still behind
`METEOR2_FUSED=1` (`METEOR2_FUSED_STEM=0` / `METEOR2_FUSED_C3=0` turn either back to ttnn):

- `stem`: the space-to-depth stem (conv 4x4 on 12 channels, bias, ReLU) and the 3x3 / s2 max pool as one kernel. Per
  pool row, two conv rows of 32 pool columns at the pool window's three positions (2j-1, 2j, 2j+1) are one matmul: K
  = the 6 input pixels of each input row (72 values), a constant 1 whose weight row is the bias and a column-0 mask
  whose weight is -2^20 (the conv at x = -1 does not exist); the max over positions and rows runs in fp32 DEST, the
  ReLU after it, one bf16 rounding. The 191 MB conv map never leaves L1. It reads the uploaded space-to-depth image
  rows `[N*H, W*12]` directly, so the serving path also drops the reshape to pixel rows.
- `conv3x3`: `act(conv3x3(x) + b (+ residual))`, stride 1, pad 1, on TILE NHWC maps whose width is a multiple of 32
  (the 8 x 162 x 288 image maps). Per input row the reader reads the centre tiles and builds the 1-pixel-shifted
  copies in L1 by face-row copies (the missing pixel from the neighbour tile, 0 at the border); the bias comes in
  through a ones tile, the residual through identity rows of the weight matrix, so the whole block (3 column tiles x
  2 channel tiles per `matmul_block`) accumulates in fp32 DEST and is rounded once. Used for the `stem.4` blocks,
  the `f_x`, `pp_mix` and `depth_x` residual blocks (the add inside the second conv) and `ctx.0` + `depth.0` (both
  128 -> 96 on `fx`: one 128 -> 192 pass, two outputs).

| step (bundle commit) | device ms (`dev_prof.py`) | API device / `model()` median | agreement with fp32 (box recall both ways, occupancy, path) |
| --- | --- | --- | --- |
| 5.5, published | 52.77 | 64.7 / 81.5 ms | 98.6 / 97.0 %, 98.27 %, 4.8 cm |
| 4 (`373f3c3`): `stem` (8.73 -> 0.94 ms eager, conv + pool) | 46.68 | 56.6 / 73.7 ms | 98.6 / 96.8 %, 98.26 %, 4.8 cm |
| 5 (`84e0604`): `conv3x3` (1.5-2.3x per conv, lower error than ttnn's conv + add) | 41.86 | 52.5 / 68.7 ms | 98.6 / 97.2 %, 98.30 %, 4.7 cm |
| 6 (`d1ab19c`): 3 column tiles per matmul block, `ctx.0` + `depth.0` in one pass | 40.68 | 50.7 / 66.9 ms | same as step 5 |
| 7 (`860ae84`): the `l3.0` / `l4.0` 1x1 stride-2 projections as a row gather (`gather_add` on the even rows and columns) + one `ttnn.linear` (the conv spent 0.92 of its 1.07 ms preparing its DRAM-sliced input) | 39.43 | 49.5 / 66.2 ms | 98.5 / 97.0 %, 98.30 %, 4.7 cm |
| 8 (`cb6e806`): the four `l3` 3x3 convs as two half-channel convs each on ttnn's L1 path + a concat (with half the weights per core L1 fits; 1.05 -> 0.40 ms per conv) | 36.74 | 46.8 / 63.0 ms | same as step 7 |
| 9 (`13a4d27`): `pointwise_softmax`: `depth.1` + softmax(64) + bf16, and `seg2d` + softmax(32) -> `segproj` + `ctx.1` + add, one kernel each (row max by FPU reduce, exp / reciprocal / products on the SFPU in fp32, row sums by a matmul with an all-ones tile); 12x / 3.6x lower error than ttnn's softmax | 34.26 | 44.0 / 60.1 ms | 98.5 / 98.2 %, 98.43 %, 4.2 cm (same candidate 99.3 %) |
| 10 (`1815fec`): `l2.0.conv1` on the L1 path (0.87 -> 0.37 ms); `box_rows`: the K-split 1x1 box head with fp32 weights in one pass, the writer cutting out the two heat rows (1.91 -> 0.37 ms) | 32.78 | 42.7 / 59.3 ms | same as step 9 |
| 11 (`40ede0b`): lane argmax split over two RISCs (1.11 -> 0.68 ms, still exact); `gipm_proj.1` computed inside the `a13` gather + add | 31.96 | 41.9 / 58.1 ms | same (lane 99.75 %) |
| 12 (`bf3bcc2`): `lat1` computed inside the image FPN's gather + add | 31.13 | 40.9 / 58.2 ms | 98.8 / 98.4 %, 98.43 %, 4.2 cm |

The kernels round less often than ttnn's chains (one bf16 rounding per kernel instead of one per op), so the outputs
are no longer bit for bit those of `gather`; against float64 the stem's mean error is the same as ttnn's conv + pool
(0.00056) and `conv3x3`'s is the same or lower (with a residual 0.00085 vs 0.00111).

What limits the convs now: with the reader's L1 copies switched off nothing changes, with the matmuls switched off
the 128-channel conv still takes 63 % of its time. The 162 x 288 convs are DRAM-bound (one 128-channel map read and
written: 192 MB at about 300 GB/s), so the next step is keeping the intermediate maps in L1 (both convs of a residual
block in one kernel). ttnn has nothing better for `l3` (256 channels at 41 x 72, 1.05 ms per conv, two thirds of it
DRAM slicing): every L1 configuration fails to allocate, height / width slicing and larger activation blocks are
slower (`bench_conv3.jsonl`).

Built and published as `changh95/METEOR-2-p150@5f6806d` (image `tt-model/meteor-2-p150:2c632a5e61c3`, bundle
`67e4b47`); the card's `megakernel` column, its demo video and the bit-for-bit row were redone. Every profile passed
the package smoke test with the built image (shipped sample: 5 of 5 boxes; path ADE / lane cells equal:
`megakernel` 0.043 m / 99.45 %, `gather` 0.047 m / 99.43 %, `npu` 0.035 m / 98.56 %) and ran the Autoware demo,
295 of 295 frames each:

| profile | round trip, median (`valday` / `arterial_day`) | server device, median |
| --- | --- | --- |
| `megakernel` (recorded: the card's new video) | 102.5 / 98.4 ms | 51.6 / 51.8 ms |
| `gather` | 116.0 / 114.8 ms | 75.3 / 75.2 ms |
| `npu` | 154.7 / 156.3 ms | 112.2 / 112.3 ms |

Republished after step 7 at the owner's request ("일단 지금 상태에서 데모 영상도 최신거로 업데이트해줘"):
`changh95/METEOR-2-p150@bb9b0a7` (image `tt-model/meteor-2-p150:5a87f61440b4`, bundle `b3039c2`); all three profiles
passed the smoke test again and the megakernel recording (the card's video, 295 of 295 frames) gave round trip
91.7 / 98.8 ms, server 85.3 / 92.9 ms, device 50.2 / 50.5 ms (`gather`: 114.9 / 112.2 ms, device 75.5 ms). The same
video replaces the 2026-12-03 Gather video in the GitHub release `demo-videos`
(`meteor2_megakernel_tt_p150_tier4_demo_scenes.mp4`). Step 8 came after that build and is not published yet.

Republished after step 11: `changh95/METEOR-2-p150@373717f` (image `tt-model/meteor-2-p150:98b08c616e91`, bundle
`738942e`; anonymous verify OK). Smoke test with the built image: all three profiles pass (`megakernel`: 5 of 5
boxes, lane cells 99.45 %, sample path ADE 0.071 m against 0.047 m for `gather`, while on the 295 demo frames its
path is closer to the fp32 reference than `gather`'s, 4.2 vs 4.8 cm). The megakernel recording (the card's and the
release's video) gave round trip 87.1 / 88.8 ms, server 81.2 / 80.8 ms, device 43.4 / 43.2 ms (`gather`:
111.9 / 116.5 ms, device 75.4 ms; `npu`: 153.0 / 161.9 ms). Step 12 came after that build.

With the device at 52 ms, the host side is now a large share of the round trip (decode, preprocess, the box decode
and ego MLPs, the response JSON, the Autoware client; RViz recording on the same host slows the host parts).

Chip incident: the first `conv3x3` deadlocked (its input rows sat in CB slots by image row % 4, which collides at
the boundary of two segments on one core); after `docker stop` of the dev container the chip stayed unusable (even
device open hung) and needed a reset, which the owner allowed. Since then every new kernel's CB protocol is simulated
in Python first (the simulator reproduces that deadlock), then run on small shapes with the watcher, then at full size.

### 5.7 Step 13 published, BEV convs (2026-12-08, owner: "megakernel 로 해서 영상 찍어서 model card에 올려줘", "계속 최적화 해줘")

| step | change | profiler device time |
| --- | --- | --- |
| 13 (`a3cf238`) | `polar_rm`: the depth softmax and the `pp_mix` conv write their outputs row-major (pack untilize); the polar kernel reads 4 columns per 512 B, tilizes them side by side and accumulates P^T C with `matmul_block` (1.29 -> 0.43 ms, outputs bit for bit as step 12) | 30.28 ms |
| 14 (`a527754`, not published) | `conv3x3` on even widths that are not a multiple of 32 (the 400 x 250 BEV maps): whole stored tiles staged with aligned reads and shifted in L1 (row-run DRAM reads were 2x slower); bit for bit the aligned kernel on the zero-padded map; used for `fuse`, `det.0`, `det.1`, `traj.0` | 29.95 ms |

Published: `changh95/METEOR-2-p150@cc1ce3f` (image `8d4c71691f63`), then `@b0ec7e6` (image `b67417f476ee`, section
5.8's fix); the card is rendered from a worktree of the published commit (`published-step13`) while main moves on.
The megakernel recording (card and release video) gave round trip 84.4 / 88.8 ms, server 78.8 / 80.4 ms, device
40.7 / 40.9 ms; all three profiles passed the smoke test and the demo.

Work in progress on main (validated on small shapes only): 48-channel convs (weights zero-padded to 64), dilation 2
(`det.2`, `seg_x1`), and `up2_tile`, an up-sampling kernel on TILE maps (0/1 selection matrix x staged input tiles).
Chip incidents: a profiler test stopped by its deadline (`docker stop`) left the chip unusable; a dilation-2 conv with
a residual deadlocked (the residual ring needs dilation + 1 blocks: the reader reserves output row y's block before it
pushes input row y, and output row y waits for input row y + 2; the small tests had one output row per core and never
reached it). The owner allowed a reset each time. The simulator now models the residual ring with the real
reserve / push order (it reproduces the deadlock), and the small tests run several rows per core.

### 5.8 Benchmark on `meteor-demo-scenes` v1.0, six scenes (2026-12-08, owner: "METEOR 2의 벤치마크는 meteor-demo-scenes 데이터셋으로 바꿔줘")

The dataset's main revision moved to 10 Hz, 1280x720 on 2026-12-08; its tag `v1.0` (`bd5f94d`) keeps the 5 Hz,
768x432 frames the released models run at, and its README points there for them. The benchmark uses `v1.0`, all six
scenes: the validation day (`valday`, `arterial_day`, `valcurve` night expressway, `fast` dusk expressway; 590
frames) and two training recordings (`highway_day`, `mountain_day`; 294 frames, reported apart). The fp32 CPU
reference (`meteor2_ref.py`, now defaulting to the six scenes) of both forms was run on the four new scenes; the p150
side is `eval_scenes.py` (same default) with the published code.

| four validation-day scenes, 590 frames | `gather` | `megakernel` | `npu` |
| --- | --- | --- | --- |
| same chosen candidate / traffic light as the reference | 99.2 / 100 % | 99.3 / 100 % | 98.5 / 99.3 % |
| distance between the chosen 6 s paths | 0.055 m | 0.044 m | 0.065 m |
| lane / occupancy cells equal | 99.79 / 97.84 % | 99.81 / 98.02 % | 99.77 / 98.01 % |
| reference boxes found on the p150 / p150 boxes in the reference | 99.0 / 96.3 % | 98.8 / 97.7 % | 98.7 / 96.7 % |
| 3 s ego path ADE, p150 / fp32 (447 frames) | 0.658 / 0.652 m | 0.659 / 0.652 m | 0.694 / 0.688 m |
| 6 s ADE with the route, p150 / fp32 (384 frames) | 1.546 / 1.539 m | 1.550 / 1.539 m | 1.604 / 1.590 m |
| the two training scenes: candidate, path distance, boxes both ways | 98.6 %, 0.112 m, 99.0 / 96.1 % | 99.0 %, 0.078 m, 99.3 / 98.1 % | 97.3 %, 0.116 m, 99.5 / 93.3 % |

Speed over the six scenes: device 74.8 / 40.1 / 110.4 ms, `model()` 91 / 111, 56 / 74, 128 / 151 ms (median / p90;
`gather` / `megakernel` / `npu`). The new scenes found a package bug: on `highway_day` some frames have no box
candidate and `decode_rows` raised (`reshape(0, -1)`), so such a request failed in every profile; fixed (`e11675d`,
host side only) and republished as `changh95/METEOR-2-p150@b0ec7e6` with the six-scene card.

### 5.9 Megakernel steps 14–18b & `default_profile: megakernel` (2026-12-09)

Completed and verified the remaining megakernel optimizations on main and promoted `megakernel` to `default_profile`:

- Fused kernels added and verified (Python CB simulator + `TT_METAL_WATCHER=3` small/multi-row + full-size 6-scene
  eval): 48-channel `conv3x3` (`lane.0`, `seg_up`, `gipm_proj.0`), dilation-2 `c3w` with `(dilation + 1)`-block
  residual ring (`det.2`, `seg_x1`), `up2_tile` nearest 2x upsampling on TILE maps, fused two-conv `resblock3x3`
  keeping conv1 in L1, `p1x1` direct L1-RM paint projection, TILE-direct `crop` for occupancy, fused `occ_head+post`
  (L1-sharded), and fused `lane_head` (packed uint8).
- Speed on 1 Blackhole p150a: **23.02 ms** device profiler, **26.7 ms** (p90 27.7 ms) device call, **33.8 ms** (p90
  36.2 ms = **29.6 FPS**) Python `model()` call (`gather`: 74.8 / 91 ms; `npu`: 110.4 / 128 ms).
- Six-scene `meteor-demo-scenes` v1.0 validation-day parity (590 frames): candidate `99.3%`, TL `100%`, 6 s path
  distance `0.044 m`, lane/occ cells `99.81% / 98.05%`, 3D boxes `99.0% / 97.7%`, 3 s ADE `0.659 / 0.652 m`, 6 s route
  ADE `1.550 / 1.539 m` (p150 / fp32). All three profiles pass `smoke_test.py` (`megakernel` synthetic sample: 5/5
  boxes, ADE `0.069 m`, lane `99.44%`).
- Published as [`changh95/METEOR-2-p150@e697da5`](https://huggingface.co/changh95/METEOR-2-p150) (image
  `tt-model/meteor-2-p150:d3bffdd5efcc`, `default_profile: megakernel`) with a freshly recorded demo video updated on
  both the HF card and the `demo-videos` GitHub release (`meteor2_megakernel_tt_p150_tier4_demo_scenes.mp4`).

## 6. METEOR 1, Gather and NPU side by side; the demo form

| | METEOR 1 (v157, `meteor-p150` `fast`) | METEOR 2 Gather | METEOR 2 NPU |
| --- | --- | --- | --- |
| device time per frame in the demo, median | 122 ms | 88 ms | 115 ms |
| client round trip, median | 164.5 / 168.1 ms | 165.8 / 162.8 ms | 193.4 / 191.7 ms |
| frames processed at 5 Hz (`valday`, `arterial_day`) | 147 / 147 of 147 / 148 | 146 / 147 of 147 / 148 | 130 / 132 of 147 / 148 |
| agreement with its own fp32 network | smoke sample: 8 of 8 boxes, path ADE 0.03 m | 295 frames: section 4 | 295 frames: section 4 |
| 3 s ADE against the recorded drive (224 frames) | not measured | 0.410 m | 0.434 m |
| outputs shown | boxes with futures, 2D boxes, light, lane map, 3 s plan | boxes with futures, light, lane map, 6 s plan, 3D occupancy | same as Gather |
| other camera rigs | yes (PandaSet run, out of domain) | yes (K and poses are inputs) | no (TIER IV DRS rig only) |

**Demo form: Gather.** It is the faster form on the p150 (its lift is a 12-tap gather; the NPU form's lift is 350 M
parameters of matmuls, which suit NPUs without a gather but cost the p150 27 ms more), it runs the demo in real time
like METEOR 1, its path error is a little lower on these scenes (as in TIER IV's own numbers), and it is the only form
that can take another rig, such as KITScenes, if that becomes the demo data. The NPU form stays in the package as the
`npu` profile.

## 7. Next steps

Done on 2026-12-04: the package is published (section 4) and the Gather video is in the GitHub release `demo-videos`
next to METEOR 1's and on the model card; since 2026-12-07 both show the `megakernel` recording (5.6;
`meteor2_megakernel_tt_p150_tier4_demo_scenes.mp4` replaced `meteor2_gather_tt_p150_tier4_demo_scenes.mp4`).

1. Optional, with the owner at the machine (a hang would take the shared chip down): custom device kernels for the
   lift and the polar product (about 4 ms). The server's JPEG decode is done (section 5.1: 19 -> 2.4 ms).
2. New data (TIER IV 10 FPS or KITScenes): Gather only for KITScenes; the 10 Hz rate leaves 100 ms per frame, which
   neither form meets today (Gather's round trip is about 121 ms in the demo after section 5.1).
