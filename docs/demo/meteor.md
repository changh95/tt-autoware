# Demo: METEOR on the Tenstorrent p150, inside Autoware

METEOR (`AutowareFoundation/meteor` v157, trained by TIER IV) is a camera-only network: eight surround cameras in, 3D boxes with futures, 2D boxes, the traffic light, a bird's-eye lane map and an ego plan out. Autoware has no node for it. This demo is the integration: a ROS 2 node in the Autoware container sends every camera set of a replay to the `changh95/meteor-p150` server on the p150 and publishes the answer as Autoware messages, shown in RViz and recorded to mp4.

Status (2026-12-03): run end to end on Machine 1 (p150a, `fast` profile) on two datasets. The video in the GitHub release [`demo-videos`](https://github.com/changh95/tt-autoware/releases/tag/demo-videos) is `meteor_tt_p150_tier4_demo_scenes.mp4` (TIER IV scenes, METEOR's own domain).

| Data | `--data` | What it is | Verdict |
| --- | --- | --- | --- |
| [`AutowareFoundation/meteor-demo-scenes`](https://huggingface.co/datasets/AutowareFoundation/meteor-demo-scenes) | `demo` (default) | TIER IV's own eight-camera rig in Japan, 5 Hz; `valday` (urban, junctions, curves) and `arterial_day` (urban arterial) are from the held-out validation day, not training data | the demo: METEOR's domain, real time |
| PandaSet 019 / 090 | `pandaset` | US, a different six-camera rig, plus a virtual front-narrow crop | outside METEOR's training data: few, misplaced boxes (the package card's own fp32 reference finds vehicles with recall 0.46 within 20 m on PandaSet 019); kept for comparison |

| File | What it is |
| --- | --- |
| `scripts/autoware/run_meteor_demo.sh` | host: container, Xvfb, RViz, one node run per scene, bag replay, ffmpeg recording, checks |
| `scripts/autoware/meteor_node.py` | in the container (rclpy): camera sets -> `POST /predict` -> Autoware messages and the drawing |
| `scripts/autoware/meteor_lib.py` | the pure logic: the two rigs, resize and K, narrow crop, request, response, lane cloud, drawing, the RViz config |
| `scripts/autoware/meteor_scene_to_bag.py` | one TIER IV demo scene -> a rosbag2 (images as they are, calibration, TF, ego speed, LiDAR raster, logged path) |
| `scripts/autoware/test_meteor_lib.py` | checks of meteor_lib.py and the converter's pure parts (`python3 -B scripts/autoware/test_meteor_lib.py`; the drawing checks run only where cv2 is, e.g. in the Autoware container) |

## Run it

```bash
source scripts/env.sh
# once: the package
TTAW_MODEL_REVISIONS="changh95/meteor-p150@b84d3aaa32083fcb90a80b77e9017f5f8e3c2ed6" \
  scripts/tt/install_tt_tooling.sh --skip-cli --models changh95/meteor-p150
# once: the TIER IV scenes (about 250 MB, outside the repo) and their bags
mkdir -p ~/data/tt-autoware/meteor-demo-scenes && cd ~/data/tt-autoware/meteor-demo-scenes && "$HF_BIN" download \
    AutowareFoundation/meteor-demo-scenes --repo-type dataset --revision 258f9b2f842ab970d8f1faadb20fd699bbd7c259 \
    --include "valday/*" --include "arterial_day/*" --include SHA256SUMS --local-dir . && cd -
for s in valday arterial_day; do
  scripts/autoware/meteor_scene_to_bag.py --scene-root ~/data/tt-autoware/meteor-demo-scenes/$s --out "$TTAW_HOME/data/bags/meteor_$s"
done
# the server takes the shared chip: stop the planner server first
scripts/tt/ttserve.sh stop diffusion-planner
scripts/tt/ttserve.sh start meteor fast --wait 2400 --attach-net ttaw   # cold boot 5.7 min here, warm 26 s
scripts/autoware/run_meteor_demo.sh --record                            # or --x11 to watch it on this display
scripts/autoware/run_meteor_demo.sh --record --data pandaset            # the PandaSet comparison (bags: see --help)
# afterwards: scripts/tt/ttserve.sh stop meteor, and restore the planner session (scripts/autoware/run_rviz_sim.sh --backend tt)
```

Output (outside the repo): `$TTAW_HOME/logs/meteor/demo_<UTC>/` with `meteor_demo.mp4`, `ffprobe.json`, `frames_<scene>.jsonl` (one line per processed frame: counts, scores, light, plan mode, server timing, round trip, client time), `summary_<scene>.json`, the node, RViz, bag and ffmpeg logs, `meteor.rviz`, `server_health.json`, `server_info.json`, `run.txt`.

## The bag of a TIER IV scene (`meteor_scene_to_bag.py`)

- `/sensing/camera/<CAM>/image_raw/compressed`: the dataset's own 768 x 432 JPEGs of the eight cameras, unchanged; `/sensing/camera/<CAM>/camera_info`: K from `manifest.json`.
- `/tf_static` base_link -> each camera (optical frame) = the manifest's `T_ego_cam`; `/tf` map -> base_link from `ego_motion.npz` (x, y, yaw) at 5 Hz; `/localization/kinematic_state` with the recorded speed. base_link is METEOR's ego frame (Autoware's: rear axle, on the road).
- `/sensing/lidar/bev_raster`: the scene's LiDAR raster (0.4 m cells, max height) where something stands higher than 0.3 m, for context only (the served model does not take it).
- `/meteor_demo/logged_path` (`nav_msgs/Path`): where the recorded car really drove in the next 3 s (`ego_motion.npz` `wp`), the reference for METEOR's plan.

## What the node does

A camera set is complete when every camera has a newer image than the last set. One request is in flight; a set that completes meanwhile waits, and a newer one replaces it (counted as skipped).

Request, per set (the package's rules, `SERVING.md` section 3):
- TIER IV rig: the eight JPEGs as they are (already the network's 768 x 432), K and `T_ref_from_camera` from the bag; about 1 MB of JSON.
- PandaSet rig: front -> `CAM_FRONT_WIDE`, front left / right -> `CAM_FRONT_LEFT` / `CAM_FRONT_RIGHT`, back -> `CAM_BACK_WIDE`, the side cameras -> `CAM_BACK_LEFT` / `CAM_BACK_RIGHT` (the package card's mapping); `CAM_FRONT_NARROW` a 30.4 deg crop of the front camera (1070 x 602 pixels); `CAM_BACK_NARROW` absent (an all-zero image: the server gives it `CAM_BACK_WIDE`'s K and pose); every camera resized to 768 x 432 with `cv2.INTER_AREA`, K scaled per row.
- The ego speed and a `stream` with the ego pose, so the server's temporal post-processing (lane-map fusion, yaw smoothing, plan-mode hysteresis) runs; each scene is its own stream.
- TIER IV scenes: `params.vru_threshold = 0.4`. METEOR's renderer default is 0.15; on `valday` that gives 13.6 VRU per frame, 81 % of them scored below 0.3. Vehicles keep METEOR's default (0.35). The overlay states the threshold.

Outputs (stamp = the front camera's stamp):

| Topic | Type | Content |
| --- | --- | --- |
| `/perception/object_recognition/detection/meteor/objects` | `autoware_perception_msgs/DetectedObjects` (base_link) | 3D boxes: VEHICLE -> CAR, VRU -> PEDESTRIAN |
| `/perception/object_recognition/meteor/objects` | `autoware_perception_msgs/PredictedObjects` (base_link) | the same boxes with METEOR's agent futures (0.5-3 s, moving vehicles) |
| `/planning/meteor/trajectory` | `autoware_planning_msgs/Trajectory` (map) | METEOR's selected ego path, 6 points at 0.5 s from the ego; speed from the spacing |
| `/meteor/plan_modes` | `MarkerArray` | the selected plan as a green band with its 0.5 s steps, the other two modes as thin lines |
| `/meteor/lane/road`, `/meteor/lane/markings` | `PointCloud2` x y z rgb | the 800 x 500 lane map (0.2 m cells; road at 0.4 m, 8 cm below base_link) |
| `/meteor/ego_marker` | `MarkerArray` | the ego as Autoware's vehicle model (`autoware_sample_vehicle_description` Lexus, placed as its URDF does) |
| `/meteor/debug/front_image`, `/meteor/debug/cameras` | `Image` | front camera with the path, projected boxes, 2D boxes and the light; all inputs with their 2D boxes |
| `/meteor/overlay_title`, `/meteor/overlay` | `rviz_2d_overlay_msgs/OverlayText` | title; scene, counts, light, plan, p150 timing, legend |

The video: left the 3D view following the ego (Autoware's vehicle model; METEOR's lane map; METEOR's objects in Autoware's `PredictedObjects` display with Autoware's colours, vehicles blue, VRU pink, with futures; METEOR's plan green; the logged path yellow; the LiDAR raster in faint grey); right the annotated front camera above all eight cameras. RViz runs offscreen (Xvfb, software GL) in its own container; the menu and status bars are outside the recorded 1920 x 1080 frame.

## Results of the recorded run (2026-12-03 02:21 KST, `demo_20261202T172105Z`, TIER IV scenes)

- Real time (replay rate 1.0, 5 Hz): `valday` 147 of 147 frames, `arterial_day` 147 of 148 (1 set skipped: it arrived while the one before was still in flight), **0 failed**. Video 72.6 s, 1920 x 1080, 15 fps, H.264, 49.1 MB. (The run before it, 02:06, processed 148 of 148 on `arterial_day`.)
- Per frame (median / max): server `device` 120 / 129 ms, server `total` 156-157 / 173 ms, client round trip 161-162 / 178 ms; on the client 8 ms to prepare the request (the JPEGs go as they are) and 27-30 / 63 ms to draw and publish. About 200 ms per frame in all, right at the 200 ms between frames: real time holds, with no margin.
- What METEOR output: `valday` 5.7 vehicles and 1.8 VRU per frame, light green in 72 frames, none in 74, red in 1; `arterial_day` 11.0 vehicles and 1.3 VRU per frame, light red in 87 frames, green 37, yellow 6, none 17. The recorded car never stopped on `arterial_day` (4.9-10.2 m/s), so many of those "red" frames are a misread or a light that is not the ego's; there is no traffic-light ground truth to tell. Plan mode 0 in every frame. METEOR's plan (green) and the logged path (yellow) run together on the straight parts; at the `valday` junction (frame 40) METEOR plans to stop at the stop line (brake p 0.32) where the recorded car drove on.
- Before this run the package passed its own smoke test against its CPU reference (8 of 8 boxes, path ADE 0.03 m).

The first PandaSet run (2026-12-03 01:27, `demo_20261202T162700Z`, 158 of 158 frames at rate 0.4, round trip median 162 ms) is no longer published: its ego marker was drawn in a camera's optical frame (lying on its side; a shared message header, fixed), and its boxes are the out-of-domain output described above. The comparison with the package card's own render of PandaSet 019 frame 40 matched (4 vehicles and 4-5 VRU, plan 30.5 vs 30.6 m, light green), so the integration was not what made PandaSet look poor.

## Honest limits

- **TIER IV scenes, not a benchmark.** Two scenes of 30 s from METEOR's validation day; no ground truth ships with them, so nothing here measures accuracy. The LiDAR raster and the logged path are shown as context, not scored.
- **Licence of the scenes.** The dataset card says CC BY 4.0 and, until the METEOR repository licence is final, research and demonstration use only, frames not to be redistributed out of that context (faces and plates are blurred). The bags and data stay outside the repo; the video demonstrates the model.
- **VRU threshold 0.4** for the TIER IV scenes, not METEOR's 0.15 (see above): fewer low-score VRU are drawn.
- **Replay, not closed loop.** The ego drives the recorded path; METEOR's plan is published and drawn but controls nothing (the package card: never use it to drive).
- **Assumed geometry.** METEOR predicts no height, z or velocity: boxes are drawn 1.6 m (vehicle) and 1.7 m (VRU) tall standing on the road, velocity 0. VRU (pedestrians and cyclists) is published as PEDESTRIAN.
- **`fast` profile** (reduced precision, the package default); `accurate` is 2.7 times slower on the device and would not keep up with 5 Hz here.
- **PandaSet** is outside METEOR's training data (rig, country); its replay needs rate 0.4 (six full-HD JPEGs to decode and resize per frame).
