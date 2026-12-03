# METEOR 2: CPU reference and the way to the p150 demo

Status, 2026-12-03, Machine 1. **CPU reference only.** The p150 port (Hugging Face `changh95/METEOR-2-p150`, profiles
`gather` and `npu`) and the Autoware demo node do not exist yet. Plan and decisions: PLAN.md, section "새 모델".

METEOR 2 (`AutowareFoundation/meteor2` v1.0, revision `0f10c8ee`, Apache-2.0, trained by TIER IV) is the successor of
METEOR 1 (v157, the model of the current demo, published as `changh95/meteor-p150`; [meteor.md](meteor.md)). Same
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
  `cv2.INTER_CUBIC` on the 0..1 float image and rounded to uint8; K rows 0 and 1 are multiplied by 1.5.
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

## 4. What the demo node will ask of `METEOR-2-p150` (proposal)

The p150 package is made in the porting repository, like `meteor-p150`, and published as `changh95/METEOR-2-p150`.
The Hugging Face repository and the package `name` are set apart: the publish step takes the repository id as an
argument, and tt-model-manager accepts only a lowercase slug as `name` (for example `meteor-2-p150`). The server
container is named `tt-model-<name>-<profile>` after that `name` (`tt-model-meteor-2-p150-gather` in the example), so
the demo script takes it from the package once it exists.

For the Autoware side, these points keep the p150 output comparable with this CPU reference:

1. Same HTTP shape as `meteor-p150` (`POST /predict` with the eight images, calibration, `ego_speed`, `stream`), one
   package with two profiles, `gather` and `npu`.
2. The node sends the extra inputs explicitly: `acc`, `ego_hist` [32] and `route` [13], computed by
   `meteor2_lib.py`. Then the CPU reference and the p150 get the same numbers, and the server keeps no history for
   them.
3. The node sends the cameras as they are in the bag (768x432 JPEG for the demo scenes) with their K at that size; the
   server upscales to 1152x648 the way section 2 says (`INTER_CUBIC` on the float image, then uint8) and scales K. A
   1152x648 image is passed through unchanged.
4. Response: what the `meteor-p150` response has (boxes, lane map, ego paths with scores, traffic light), plus the 6 s
   paths `ego_path_6s` and the occupancy as a compact argmax, and the device time. A debug switch that returns the
   compact arrays of section 3 (`ego`, `ego_path_6s`, `tl`, box heads or decoded boxes, lane and occupancy argmax)
   lets `meteor2_ref.py --compare` measure p150 against CPU frame by frame.

## 5. Next steps

1. Port both forms to the p150 (`changh95/METEOR-2-p150`).
2. Split the current METEOR demo into shared parts (bag conversion, RViz config, ego mesh, recording) and model parts,
   then add METEOR 2 to the node (`--model meteor2 --form gather|npu`): inputs of section 2, 6 s path and occupancy
   display.
3. Comparison table on the same scenes for METEOR 1, gather and npu: device time, round trip, real-time rate, agreement
   with this CPU reference, 3 s ADE against the recorded drive. Pick the demo form from it.
