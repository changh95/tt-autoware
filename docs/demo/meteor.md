# Demo: METEOR on the Tenstorrent p150, inside Autoware (PandaSet replay)

METEOR (`AutowareFoundation/meteor` v157, trained by TIER IV) is a camera-only network: eight surround cameras in, 3D boxes with futures, 2D boxes, the traffic light, a bird's-eye lane map and an ego plan out. Autoware has no node for it. This demo is the integration: a ROS 2 node in the Autoware container sends every camera set of a PandaSet replay to the `changh95/meteor-p150` server on the p150 and publishes the answer as Autoware messages, shown in RViz and recorded to mp4.

Status (2026-12-03): run end to end on Machine 1 (p150a, `fast` profile). The recorded video is in the GitHub release [`demo-videos`](https://github.com/changh95/tt-autoware/releases/tag/demo-videos) (`meteor_tt_p150_pandaset.mp4`).

| File | What it is |
| --- | --- |
| `scripts/autoware/run_meteor_demo.sh` | host: container, Xvfb, RViz, one node run per sequence, bag replay, ffmpeg recording, checks |
| `scripts/autoware/meteor_node.py` | in the container (rclpy): camera sets -> `POST /predict` -> Autoware messages |
| `scripts/autoware/meteor_lib.py` | the pure logic: rig mapping, resize and K, narrow crop, request, response, lane cloud, drawing, the RViz config |
| `scripts/autoware/test_meteor_lib.py` | checks of meteor_lib.py (host: 85; in the Autoware container, with cv2: 90) |

## Run it

```bash
source scripts/env.sh
# once: the package and the two bags (the full 10 Hz camera track, the original JPEGs, base_link on the road)
TTAW_MODEL_REVISIONS="changh95/meteor-p150@b84d3aaa32083fcb90a80b77e9017f5f8e3c2ed6" \
  scripts/tt/install_tt_tooling.sh --skip-cli --models changh95/meteor-p150
for s in 019 090; do
  scripts/autoware/pandaset_to_bag.py --seq $s --out "$TTAW_HOME/data/bags/pandaset_${s}_meteor" --track both \
      --camera-rate 10 --image-format compressed --base-z-offset -0.29
done
# the server takes the shared chip: stop the planner server first
scripts/tt/ttserve.sh stop diffusion-planner
scripts/tt/ttserve.sh start meteor fast --wait 2400 --attach-net ttaw   # cold boot 5.7 min here, warm under 1 min
scripts/tt/ttserve.sh smoke meteor fast -n 10                           # the package's own check against its CPU reference
scripts/autoware/run_meteor_demo.sh --record                            # or --x11 to watch it on this display
# afterwards: scripts/tt/ttserve.sh stop meteor, and restore the planner session (scripts/autoware/run_rviz_sim.sh --backend tt)
```

Output (outside the repo): `$TTAW_HOME/logs/meteor/demo_<UTC>/` with `meteor_demo.mp4`, `ffprobe.json`, `frames_<seq>.jsonl` (one line per processed frame: counts, light, plan mode, server timing, round trip, client time), `summary_<seq>.json`, the node, RViz, bag and ffmpeg logs, `meteor.rviz`, `server_health.json`, `server_info.json`, `run.txt`.

## What the node does

Inputs (from the bag): `/nuscenes/CAM_*/image/compressed` (six cameras, the dataset's own JPEGs), `/nuscenes/CAM_*/camera_info`, `/localization/kinematic_state` (ego speed), `/tf` (world -> base_link) and `/tf_static` (base_link -> camera optical frames).

A camera set is complete when all six cameras have a newer image than the last set (PandaSet's six cameras of one frame span 81 ms). One request is in flight; a set that completes meanwhile waits, and a newer one replaces it (counted as skipped).

Request, per set (the package's rules, `SERVING.md` section 3):
- PandaSet -> METEOR slots: front -> `CAM_FRONT_WIDE`, front left / front right -> `CAM_FRONT_LEFT` / `CAM_FRONT_RIGHT`, back -> `CAM_BACK_WIDE`, left / right side cameras -> `CAM_BACK_LEFT` / `CAM_BACK_RIGHT`; the mapping the package card uses for its public PandaSet frames.
- `CAM_FRONT_NARROW`: a crop of the front camera with METEOR's narrow field of view (30.4 deg: 1070 x 602 pixels of the 1920 x 1080 frame, centred on the principal point, same pose).
- `CAM_BACK_NARROW`: absent, sent as an all-zero image (the server gives it `CAM_BACK_WIDE`'s K and pose, METEOR's trained 7-camera configuration).
- Every camera resized to 768 x 432 with `cv2.INTER_AREA`, K scaled per row (what the server does for a larger image), JPEG quality 95; about 1.2 MB of JSON per request.
- Calibration inline (K, `T_ref_from_camera` from `/tf_static`), ego speed, and a `stream` with the ego pose so the server's temporal post-processing (lane-map fusion, yaw smoothing, plan-mode hysteresis) runs; each sequence is its own stream.

Outputs (stamp = the front camera's stamp):

| Topic | Type | Content |
| --- | --- | --- |
| `/perception/object_recognition/detection/meteor/objects` | `autoware_perception_msgs/DetectedObjects` (base_link) | 3D boxes: VEHICLE -> CAR, VRU -> PEDESTRIAN |
| `/perception/object_recognition/meteor/objects` | `autoware_perception_msgs/PredictedObjects` (base_link) | the same boxes with METEOR's agent futures (0.5-3 s, moving vehicles) |
| `/planning/meteor/trajectory` | `autoware_planning_msgs/Trajectory` (map) | METEOR's selected ego path, 6 points at 0.5 s from the ego; speed from the spacing |
| `/meteor/plan_modes` | `MarkerArray` | the three plan modes, the selected one highlighted, with its probability |
| `/meteor/lane/road`, `/meteor/lane/markings` | `PointCloud2` x y z rgb | the 800 x 500 lane map (0.2 m cells; road at 0.4 m, drawn 8 cm below base_link, markings 2 cm above) |
| `/meteor/box_fill`, `/meteor/ego_marker` | `MarkerArray` | translucent boxes, the ego car |
| `/meteor/debug/front_image`, `/meteor/debug/cameras` | `Image` | front camera with the path, projected boxes, 2D boxes and the light; the six inputs with their 2D boxes |
| `/meteor/overlay` | `rviz_2d_overlay_msgs/OverlayText` | counts, light, plan, server timing, skipped sets |

The video: left the 3D view following the ego (PandaSet lidar for context, lane map, boxes with futures, the plan); right the annotated front camera above the six inputs. RViz runs offscreen (Xvfb, software GL) in its own container; the menu and status bars are outside the recorded 1920 x 1080 frame.

## Results of the recorded run (2026-12-03 01:27 KST, `demo_20261202T162700Z`)

- Both sequences, 79 camera sets each, rate 0.4: **158 of 158 frames processed, 0 skipped, 0 failed**. Video 51.9 s, 1920 x 1080, 15 fps, H.264, 35.0 MB.
- Per frame (median / max of 79, sequence 019; 090 within a few ms): server `device` 116 / 124 ms, server `total` 157 / 174 ms, client round trip 162 / 181 ms; on the client 33 / 43 ms to decode, resize and encode the cameras and 16 / 30 ms to publish (090: max 56 ms). About 210 ms per frame in all, so the replay runs at 0.4 x real time (the cameras are 10 Hz).
- The server passed the package's smoke test first (`ttserve.sh smoke meteor fast -n 10`: 8 of 8 boxes against the CPU reference, path ADE 0.03 m; round trip p50 177 ms for the package's sample).
- What METEOR output: PandaSet 019 (San Francisco, junction) about 4 vehicles and 5 VRU per frame, light green in 71 of 79 frames; PandaSet 090 (suburban arterial, parking lot) about 5 vehicles per frame, no light in 74; plan mode 0 in every frame, 31 m (019) and 47 m (090) in 3 s (median).
- Rendering note: the selected path is drawn by Autoware's `rviz_plugins/Trajectory` display; it is bright green in 019 and a darker green in 090. Cause not confirmed (probably the plugin's shading of its band, which depends on the driving direction); raising the near clip and separating the layers by 18 cm did not change it. The path data are the same kind in both.

## Honest limits

- **Out of domain.** METEOR was trained on TIER IV's eight-camera recordings in Japan. PandaSet is a different rig and country. The package card measures, with the fp32 CPU reference itself, vehicle recall 0.46 / precision 0.91 within 20 m on PandaSet 019, and front depth 1.65 times the lidar range. The video shows what the network outputs, not its accuracy; boxes are visibly missing or misplaced. The overlay says so on every frame.
- **Not an accuracy measurement.** No ground truth is drawn or compared (PandaSet's cuboids are pickles, which this project does not unpickle).
- **Replay, not closed loop.** The ego drives the recorded PandaSet path; METEOR's plan is published and drawn but controls nothing (the package card: never use it to drive).
- **Assumed geometry.** METEOR predicts no height, z or velocity: boxes are drawn 1.6 m (vehicle) and 1.7 m (VRU) tall standing on the road, velocity 0. VRU (pedestrians and cyclists) is published as PEDESTRIAN.
- **The virtual narrow camera** is our choice of crop (METEOR's narrow field of view); PandaSet's front camera is 52 deg wide, narrower than METEOR's 98 deg front-wide slot.
- **`fast` profile** (reduced precision, the package default); `accurate` is 2.7 times slower on the device.
- **Slower than real time** at 10 Hz input on this setup (about 210 ms per frame end to end).
