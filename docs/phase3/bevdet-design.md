# Phase 3c: BEVDet (camera 3D detection) on Tenstorrent versus TensorRT - design of the `tt` backend of `autoware_tensorrt_bevdet`

Written 2026-11-22 on Machine 1 (RTX 5090 + one shared p150a) as TASK C of the Phase 3c workflow. **Status: design only. No patch, no test, no tool was written; nothing was built into `aw_ws_tt`; no TT server was started; no `tt-smi`; the chip, port 20000 and the owner's containers were not touched; the GPU was not used (every container below ran with `--no-gpu` or as a plain `python3` entry point).** The node source was read only. What was run to check claims is listed in section 12 and lives in `$TTAW_HOME/tmp/p3c` (outside git).

Why this module: BEVFormer was dropped (its TensorRT baseline cannot be obtained, `docs/phase3/README.md` 14.2). BEVDet is Autoware's own deployed camera 3D detector (`perception/autoware_tensorrt_bevdet`, model `bevdet_one_lt_d.onnx`), so it gives a real TensorRT-versus-TT pair for the camera module. The TT side is `changh95/bevdet-p150` (weights `AutowareFoundation/tensorrt_bevdet` @ `391466349a1b...`, Apache-2.0 per its card, trained on nuScenes).

Tags: **VERIFIED** = seen in command output or source in this task. **REPORTED** = read in a document (the TT card, `SERVING.md`, earlier phase docs), not re-checked. **INFERENCE** = derived, not measured. Where this page contradicts an earlier document it says so (section 1.2).

Sources (all read in full unless noted):

| Source | Pin / path |
| --- | --- |
| node | `autoware_universe` `9ceaccf026c3`, `$TTAW_HOME/aw_ws/src/universe/autoware_universe/perception/autoware_tensorrt_bevdet` (clean worktree; the same files are in `aw_ws_tt/src`) |
| vendor library `bevdet_vendor` 0.2.1 | headers and `libbevdet_vendor.so` prebuilt in the Autoware image (`/opt/autoware/bevdet_vendor`), source of tag `0.2.1` fetched from GitHub into `$TTAW_HOME/tmp/p3c/vendor_src` (read only; `bevdet.cpp`, `postprocess.cu`, `data.cpp`) |
| TT package | HF repo `changh95/bevdet-p150` at head `f9463c446e1544a81887156e2df784561d34e84e` (lastModified 2026-11-15): `README.md`, `SERVING.md`, `code/tt_bevdet/{server,host,ttaw,reference}`, `code/scripts/{make_goldens,run_public_tt,stage_pandaset_sample,bench}.py`, `tt-model.yaml`; copies in `$TTAW_HOME/tmp/p3c/hf` and `$TTAW_HOME/tmp/recon_bevdet`. The Docker image `tt-model/bevdet-p150:ab6668853281` (built 2026-10-17, `code/` digest `434224b18fba83a3`) is **not pulled locally** (VERIFIED: `docker images`), so code read at head is assumed equal to the image's `code/` as the card states (REPORTED; section 10 R13) |
| overlay | `overlay/src/autoware_tt_client`, `overlay/patches/0002` and `0003`, `docs/phase1/design.md` (4.3 to 4.7), `docs/phase3/{README,yolox-design,yolox-backend,centerpoint-backend}.md`, `scripts/autoware/{overlay_sync.sh,overlay_check.py,build_yolox_node.sh,compare_detections.py,yolox_stub_server.py,count_backend_diff_yolox.sh,pandaset_to_bag.py}` |
| data | `$TTAW_HOME/data/bags/pandaset_019_camera`, `pandaset_090_camera` (6 cameras, 16 key frames at 2 Hz, `/nuscenes/CAM_*/{image,camera_info}`, static TF) |

---

## 1. Decisions at a glance

"(ours)" = a decision made by this design; none of it was given by the PLAN or the owner. Open choices are in section 11.

| # | Decision | Section |
| --- | --- | --- |
| D1 | The seam is the middle of `TRTBEVDetNode::callback()`: after the six `cloneAndResize` calls, instead of `imageTransport` + `bevdet_->DoInfer`; and `initModel()` (no `BEVDet`, no `cudaMalloc`). Everything else (camera_info and TF capture, synchronisation, `box3DToDetectedObjects`, header, publisher, markers) stays the node's own code (ours) | 3 |
| D2 | The reply is mapped to the vendor `Box` struct and handed to the node's own `box3DToDetectedObjects`, so label mapping, twist formula, orientation (`setRPY(0,0,r)`) and the unset fields are the stock code (ours) | 3.3 |
| D3 | Request images are the node's own 1600x900 BGR frames (after the node's `cv::resize`), K is the raw `CameraInfo.k` the node uses, `calibration.scale_intrinsics:false` is sent explicitly. This reproduces the node's geometry exactly, quirk included (ours) | 4.2 |
| D4 | Calibration is captured once (as the stock node does) and sent bit-identically in every request, so the server's per-calibration cache hits; a warm-up request with black images on a separate stream id builds the tables at node start with its own long deadline (ours) | 4.2, 5.4 |
| D5 | Stream mode = the deployed node's: no `T_world_from_ego`, no `reset` in normal operation, one stream id per node process, **unique per start** (a restarted node must not inherit the ring of its predecessor) (ours) | 4.3 |
| D6 | Wire format: `jpeg` q95 (rate pass, lossy) and a lossless format for the accuracy pass; **the 318 top rows of a 1600x900 frame are never read by the network and are zeroed before encoding** (bytes minus 40 %, network input proven identical) (ours) | 4.1 |
| D7 | Request `params` come from the node's own parameters and from the same `model_config` YAML the TensorRT path reads (thresholds, NMS, per-class factors) (ours) | 4.4 |
| D8 | Failure policy as CenterPoint/YOLOX: nothing published for a failed frame, Down gate and drain guard from `autoware_tt_client` (unchanged), `FailureLogGate` (third copy), no TensorRT fallback (ours, inherited) | 6 |
| D9 | Patch `overlay/patches/0004-bevdet-tt-backend.patch` limited to `perception/autoware_tensorrt_bevdet`; `autoware_tt_client` unchanged; the node's class layout may change (nothing else includes it: VERIFIED) (ours) | 7 |
| D10 | Comparison: `compare_detections.py` is reusable with three small additions (a score band 0.2, a BEVDet velocity decoder, no CenterPoint-specific topic); matching = same class, BEV centre, 0.5 m primary (the card's own rule); the two nodes run with `score_threshold 0.1` in the accuracy pass and the 0.2 band is applied offline (ours) | 8 |
| D11 | Floor = package fp32 CPU reference against TensorRT fp16 (TT-blind), bracketed by a TensorRT fp32 engine and a TensorRT repeat; criteria are floor-relative as in 3b; a 2 Hz bag is the gated cell (ours, DRAFT) | 8 |

---

## 1.2 Corrections and additions to earlier documents (all VERIFIED here)

1. `docs/phase3/README.md` 14.1 says the Autoware nodes are prebuilt in the image and BEVDet is wired in `autoware_perception_launch`. **Confirmed**: `/opt/autoware/{autoware_tensorrt_bevdet,bevdet_vendor}` exist (node 2.0 MB component library, vendor `libbevdet_vendor.so`, headers `bevdet.h`, `common.h`, `data.h`, `postprocess.h`, `iou3d_nms.h`, `preprocess.h`, ...); `camera_bev_detector.launch.xml` includes the node under namespace `bevdet` and `object_recognition_camera.launch.xml` has `use_camera_bev_detector` default `true`. The wrapper does **not** forward the node's `param_file` argument (so an integrated run cannot deliver a generated parameter file the way the YOLOX/CenterPoint patches do; section 11 Q11).
2. `bevdet_vendor` is **not** in `aw_ws` or `aw_ws_tt` (`phase0.repos` lists it, but no directory named `bevdet_vendor*` exists under `aw_ws/src`; the node's own source is in the workspace `src` but is not built there: `aw_ws/{build,install}` hold no tensorrt/bevdet package). A colcon build of the node resolves it from the image underlay (`/opt/autoware/bevdet_vendor`, found by CMake as "bevdet_vendor 0.2.1"). No vendor source needs to be imported for the `tt` backend.
3. `overlay_check.py` has **no** per-module allow-list (grep: it checks pinned revisions and worktree dirtiness of the packages in `overlay_plan.json`); the allow-list is `module_allowed()` / `ALLOWED_RE` in `overlay_sync.sh` only. The YOLOX package is not in `aw_ws_tt`'s overlay plan either (`overlay_plan.json` pinned = planner, CenterPoint, `autoware_tt_client` and launch packages), so a BEVDet module needs no plan change (section 7.3).
4. The node has no tests, no `schema/` directory and no debug timing topics (VERIFIED: file list). The YOLOX patch's schema edit and "stock tests unchanged" gate therefore do not apply; the test targets are new and the `debug/tt/*` topics are new publishers for this node (section 7.1).
5. The existing camera bags already use the stock launch's topics (`/nuscenes/CAM_*/image` and `.../camera_info`, the defaults of `tensorrt_bevdet.launch.xml`), so no topic remapping is needed for a standalone replay.

---

## 2. What the node does, end to end (VERIFIED from source)

```
startup
  ctor: declare params (precision, debug_mode, data_params.camera_count, post_process_params.score_threshold,
        model_config, onnx_path, engine_path, data_params.cams, post_process_params.class_names);
        YAML::LoadFile(model_config) only for data_config.src_size (900, 1600); TF buffer + listener;
        6 CameraInfo subscriptions (SensorDataQoS, keep_last 1); publisher ~/output/boxes (QoS 1);
        markers publisher only when debug_mode; 100 ms timer checkInitialization
  cameraInfoCallback(i): FIRST message per camera only: K = CameraInfo.k (row major, raw, float);
        lookupTransform("base_link", msg->header.frame_id, Time(0)) -> cams2ego_rot / trans (float); tf failure -> warn, retry on the next message
  checkInitialization: when all six are in -> initModel() -> startImageSubscription()
  initModel: camParams(K, R, t) (3-argument constructor), BEVDet(model_config, 6, K, R, t, onnx, engine, precision)
        [vendor: builds the BEVPool tables ONCE from this calibration, deserialises / builds the engine, cudaMalloc],
        cudaMalloc(imgs_dev_ = 6 * 3 * 1600 * 900)
  startImageSubscription: 6 image subscriptions (SensorDataQoS keep_last 1) + message_filters ApproximateTime(queue 10), no max interval
every synchronised set of six images
  callback(): 6 x cloneAndResize   (cv_bridge toCvShare "bgr8" + clone; cv::resize to 1600x900, default INTER_LINEAR, only if the size differs)
              imageTransport       (cudaMalloc/cudaFree per call, cvtColor BGR2RGB on the host, cudaMemcpy H2D, GPU kernel convert_RGBHWC_to_BGRCHW)
              bevdet_->DoInfer     (SEAM: GPU preprocess plugin, engine, BEV history ring, decode, rotated-IoU Scale-NMS -> vector<Box>)
              header: frame_id "base_link", stamp = FRONT camera image stamp
              box3DToDetectedObjects(boxes, class_names, score_threshold 0.2, has_twist true)   (node code, ros_utils.cpp)
              publish; markers when debug_mode
```

Facts that matter for the design:

* **Calibration is frozen at start.** The vendor builds the BEVPool tables in the `BEVDet` constructor from the first `CameraInfo.k` and the first TF lookup; later messages are ignored (`if (caminfo_received_[idx]) return;`). A request-per-frame backend that sends the calibration each time must send the same numbers each time (D4).
* **No ego-motion alignment. VERIFIED.** `grep ego2global|scene_token|timestamp` over the node sources hits nothing; `inference_input_.param = camParams(K, R, t)` uses the three-argument constructor, which leaves `ego2global_rot/trans` default-constructed (INFERENCE: Eigen's `Quaternion()` and `Translation3f()` leave their coefficients uninitialised; the stock code never assigns them) and `scene_token` empty. In `DoInfer` the vendor therefore sees an empty scene token on every frame (so `flag = 1` always, the ring is never reset) and the same (constant) pose for the current and every saved frame, so the AlignBEV transform is `adj^-1 * curr` of equal poses = identity. The history is **fused unaligned** (the previous 8 BEV maps are used as they are). The first frame fuses 8 zero maps (`cudaMemset 0`); the first `saveFrameBuffer` after the start fills all 8 slots with that frame.
* **Intrinsics are not scaled.** `cloneAndResize` resizes any image that is not 1600x900 to 1600x900; `getCameraIntrinsics` copies `CameraInfo.k` unchanged; `CameraInfo.width/height`, `d`, `r`, `p` are ignored (the quirk of `SERVING.md`; section 4.2).
* **The camera frame convention is the model's**: `p_ego = R * K^-1 * (u*z, v*z, z) + t` with `(R, t)` = the TF transform `base_link <- camera frame` (the frame is `CameraInfo.header.frame_id`). The camera frame must be the optical frame (x right, y down, z forward); the TT contract states the same (`T_ref_from_camera` = camera optical frame to `base_link`).
* **Timing of the TensorRT path** (REPORTED, node README): 35 FPS fp16, 17 FPS fp32 at 10 Hz bag playback.

---

## 3. The seam, the outputs, the field-by-field mapping

### 3.1 Where TensorRT is replaced

`TRTBEVDetNode::callback()` (`src/bevdet_node.cpp`, 265 lines in total) between

* **before the seam, unchanged:** the six `cloneAndResize(msg)` calls (host, OpenCV 4.5.4: `cv_bridge::toCvShare(msg,"bgr8")->image.clone()`, then `cv::resize` to 1600x900 INTER_LINEAR when the size differs; measured 1.6 ms per 1920x1080 image, 9.7 ms for six, section 5), and the camera_info/TF capture and `ApproximateTime` synchronisation upstream of the callback;
* **replaced under `backend: tt`:** `imageTransport(imgs, imgs_dev_, ...)` and `bevdet_->DoInfer(...)`, i.e. the GPU preprocess, the engine, the history ring, the decode and the NMS. The inputs of the TT call are exactly the inputs of `DoInfer`: six 1600x900 BGR frames, `K` / `R` / `t` as `BEVDet` received them, the (non-)temporal state;
* **after the seam, unchanged:** the header (`frame_id "base_link"`, `stamp = msg_f_img->header.stamp`, the FRONT camera's stamp), `box3DToDetectedObjects(boxes, ..., score_threshold_, has_twist_)`, `pub_boxes_->publish`, `publishDebugMarkers`.

`initModel()` under `tt`: no `BEVDet`, no `cudaMalloc(imgs_dev_)`; it builds the `TtBackend`, freezes the calibration JSON and sends the warm-up request, then `startImageSubscription()` as today. The destructor's `delete imgs_dev_` (stock code deletes a `cudaMalloc` pointer with `delete`: VERIFIED in source, a pre-existing defect on the TensorRT path) is a `delete nullptr` under `tt`; it is not touched.

The class `TRTBEVDetNode` is not used outside its package (VERIFIED: no other file under `aw_ws/src` includes `autoware/tensorrt_bevdet/` headers or names `TRTBEVDetNode`; only `autoware_perception_launch/package.xml` has an `exec_depend`). So, unlike YOLOX (shared `TrtYoloXDetector` layout), members may be added to the node class. The vendor's `Box` struct (`iou3d_nms.h`: `x y z l w h r vx vy score label is_drop`) is the hand-over type.

### 3.2 What the node publishes (VERIFIED, `ros_utils.cpp`)

`autoware_perception_msgs/DetectedObjects`, `header.frame_id = "base_link"`, `header.stamp` = front camera stamp; per object (only boxes with `score >= post_process_params.score_threshold`, 0.2 by default; the vendor's own decode threshold is 0.1):

| Field | Value in the TensorRT node |
| --- | --- |
| `existence_probability` | `box.score` |
| `classification` | one entry, `probability 1.0`, `label = getSemanticType(class_names[box.label])`: car CAR, truck TRUCK, bus BUS, trailer TRAILER, bicycle BICYCLE, motorcycle MOTORCYCLE, pedestrian PEDESTRIAN, **everything else (construction_vehicle, barrier, traffic_cone) UNKNOWN**; a label outside `class_names` is UNKNOWN |
| `kinematics.pose_with_covariance.pose.position` | `(box.x, box.y, box.z + box.h/2)`; the vendor's `box.z` is the bottom (`z -= h*0.5` in `postprocess.cu`), so `position.z` is the gravity centre (= the network's height output) |
| `...orientation` | `setRPY(0, 0, box.r)` with `box.r = atan2f(rot0, rot1)` straight from the head: **ROS yaw, counter-clockwise from +x in `base_link`, no conversion** (CenterPoint's server needs `-yaw - pi/2`; BEVDet does not) |
| `shape` | `BOUNDING_BOX`, `dimensions = (l, w, h)` (the Scale-NMS rescale is divided out), `footprint` empty |
| `kinematics.twist_with_covariance.twist` | `has_twist = true`; `linear.x = sqrt(vx^2 + vy^2)`, `angular.z = 2 * (atan2(vy, vx) - r)` (an odd formula, not a yaw rate, and not wrapped), other components 0; `(vx, vy)` are the head's absolute velocity in `base_link` axes |
| everything else | defaults: covariances all 0, `has_position_covariance` / `has_twist_covariance` false, `orientation_availability` 0 (`UNAVAILABLE`; the CenterPoint server path sets `SIGN_UNKNOWN`, this node does not), acceleration 0 |

Order of objects: the vendor loops tasks (one task here), keeps in descending score order (rotated-IoU NMS over the score-sorted list), so the list is by descending score.

### 3.3 What the TT JSON provides, field by field (VERIFIED from `SERVING.md`, `ttaw/outputs.py`, `host/outputs.py`, `host/postprocess.py`)

Reply of `POST /predict` (200): `model` (`bevdet-p150`), `frame_id` (`base_link`), `num_detections`, `detections[]` (sorted by score), `meta` (`class_names`, `autoware_labels`, `score_threshold`, `stream {id, frame, flag}`), `timing_ms` (`encode bevpool bev_decode preprocess device postprocess` and the server's `decode model_call total`). With `output_format "npz"` the arrays are lossless but are **not usable with `autoware_tt_client`** (its npz reader accepts stored `<f4` members only and the reply's `label_ids` is int32; the YOLOX design hit the same limit): JSON it is.

| Node field | TT field | Mapping / loss |
| --- | --- | --- |
| `existence_probability` | `score` (4 decimals) | exact within 5e-5 |
| `classification[0].label` | `label_id` (+ `label`, `autoware_label`) | the node maps `class_names_[label_id]` with its own `getSemanticType` (the stock function); the reply's `label` and `autoware_label` are only cross-checked. The node's `post_process_params.class_names` must equal `meta.class_names` (10 names, same order): contract-checked at the first reply and in the gtests. **UNKNOWN merges three network classes** (construction_vehicle, barrier, traffic_cone) in the published message in both backends; a label flip among them is invisible to a comparison of the published messages |
| `position.x, .y` | `center[0], center[1]` (3 decimals) | exact within 0.5 mm |
| `position.z` | `center[2]` = gravity centre | identity; the adapter sets `box.z = center[2] - h/2` so that the node's `z + h/2` returns it (1 float ulp) |
| `orientation` | `yaw` (4 decimals, rad) | `setRPY(0,0,yaw)`, 1e-4 rad = 0.006 deg |
| `shape.dimensions` | `size = [length, width, height]` (3 decimals) | `(l, w, h)`, 1 mm |
| `twist.linear.x`, `angular.z` | `velocity = [vx, vy]` (3 decimals) and `twist {linear_x (3), angular_z (4)}` | the adapter computes the twist **itself** from `velocity` and `yaw` with the node's formula (it is inside `box3DToDetectedObjects`, which D2 reuses); the reply's `twist` is a consistency check (within rounding). Rounding of `vx, vy` to 1 mm/s moves `angular.z` of a slow object (0.5 m/s) by up to about 2e-3 rad: negligible against the fp16/bf16 differences |
| header | not in the reply | node: `frame_id "base_link"`, front camera stamp (stock code); the reply's `frame_id` must equal `base_link` (contract check) |
| covariances, footprint, acceleration, `orientation_availability` | not in the reply, not published by the stock node either | **nothing is lost relative to the TensorRT node** |

What is lost compared with the server's internals, and what is not provided: (a) boxes below the node's `score_threshold` (the vendor decodes at 0.1, the node drops below 0.2, so the 0.1 to 0.2 band is invisible in the published messages unless the node parameter is lowered, which section 8.2 uses on purpose); (b) float precision beyond the rounding in the table; (c) the order of equal-score objects; (d) the network's class when it maps to UNKNOWN. Nothing the TensorRT node publishes is missing from the TT reply.

---

## 4. The request

### 4.1 Six images: encoding, bytes, time (MEASURED in this task, section 12.1)

Setup: six PandaSet 019 frames (frame 7 of the camera bag, all six cameras), 1920x1080 `bgr8`. Node side: OpenCV 4.5.4 of the Autoware image (the library the node links), one thread, median of 7. Server side: the package's own `ttaw.io.b64decode` + `decode_image` (PIL **9.0.1** of the Autoware image, Python 3.10: **not** the TT image's PIL, which was not available; the card's own total for six PNGs, 393.5 ms, agrees with the PNG row, so the numbers are of the right size). Totals are for the **six** images. "Network-input error" = mean absolute difference of the 256x704 uint8 samples the network actually reads (section 4.1.1), JPEG decoded by OpenCV.

| Format (1600x900 BGR frame after the node's resize) | Body (base64) | Node encode, six | Server b64 decode + image decode, six | Network-input error (mean / p99 / max, share of samples changed) |
| --- | --- | --- | --- | --- |
| jpeg q90 | 2.56 MB | 18.2 ms | 21.6 + 24.2 = 45.8 ms | 1.17 / 5.8 / 39, 65 % |
| **jpeg q95** | **3.64 MB** | **19.6 ms** | **30.5 + 29.7 = 60.2 ms** | **0.86 / 4.2 / 19, 56 %** |
| jpeg q100 | 7.06 MB | 26.0 ms | 59.5 + 42.7 = 102.2 ms | 0.39 / 2.5 / 22, 31 % |
| png level 1 | 15.84 MB | 350.6 ms | 134.9 + 140.6 = 275.5 ms | 0 |
| png level 3 (OpenCV default) | 15.21 MB | 509.9 ms | 130.4 + 136.7 = 267.1 ms | 0 |
| npy (RGB uint8, C order) | 34.56 MB | 24.4 ms (includes the RGB copy) | 311.8 + 1.8 = 313.6 ms | 0 |
| **with the unread top rows zeroed (4.1.1):** jpeg q95 | 2.12 MB | 18.3 ms | 17.9 + 22.3 = 40.2 ms | as q95 (same samples) |
| png level 1, top rows zeroed | 9.22 MB | 258.5 ms (about 45 ms with a 6-way parallel encode: INFERENCE) | 78.1 + 94.0 = 172.1 ms | 0 |
| npy (zeroing does not shrink it) | 34.56 MB | 24.6 ms | 301.4 + 1.8 = 303.2 ms | 0 |
| (sending the original 1920x1080 instead) jpeg q95 | 4.03 MB | 24.9 ms | 34.5 + 36.0 = 70.5 ms + the server's own resize | not measured (the server resizes, 4.2) |
| (1920x1080) png level 1 / npy | 20.74 MB / 49.77 MB | 477 ms / 37 ms | 368 ms / 428 ms | 0 |

Reading:

* The server's "decode" cost scales with the body for npy (base64 in Python: 12 ms/MB) and with image complexity for PNG (PIL) and is small for JPEG. For lossy transport JPEG q95 at 1600x900 costs the node about 20 ms and the server about 60 ms (40 ms zeroed).
* PNG is lossless and, with the unread rows zeroed, about the size of the card's own 9.6 MB sample, but the sequential encode is 258 ms in the node; a `cv::parallel_for_` over the six images (OpenCV's pthreads backend, no new dependency) is INFERENCE-level cheap (about 45 ms) but unmeasured here. npy is cheap in the node, costs the server 300 ms of base64 and moves 34.6 MB through uvicorn (INFERENCE from the card: client round trip 474.8 ms against server total 393.5 ms for a 9.6 MB body, i.e. about 8 ms per MB outside the server's `total`, so about 290 ms more for npy: unmeasured for this body).
* **JPEG is not lossless even at q100** and the network reads single pixels with no anti-aliasing (nearest sampling), so the error is not averaged away: at q95 56 % of the samples the network reads change, mean 0.86/255, max 19. The effect on the detections is not measured here (the same instrument as the YOLOX design's T5 exists chip-free: the package's CPU reference on JPEG-decoded versus lossless pixels; section 8.6).

**Decision D6.** Two transports, as in 3b: `jpeg` q95 (default; the deployment candidate; rate pass) and a lossless one for the accuracy pass. Lossless candidates: PNG level 1 with parallel encode (9.2 MB, about 45 + 172 ms) or npy (34.6 MB, 25 + 303 ms plus upload): estimated equal within the noise of the estimates, PNG moves a quarter of the bytes. **Recommendation: PNG level 1 + unread rows zeroed + parallel encode for the accuracy pass; npy as the fallback**; pre-register after the contract check has measured both on the real server (section 11 Q3). PNG level 3 and q100 are not offered.

#### 4.1.1 The unread rows (VERIFIED with the package's own `gather_index`)

The network input is `256 x 704` samples of the 900 x 1600 image: rows `roundf(i/0.44 + 140/0.44)` = 318, 320, 323, ..., 898 and columns 0, 2, 5, ..., 1598 (`host/preprocess.py`, vendor `Preprocess` plugin). So **rows 0 to 317 (35 % of the image, sky and horizon) are never read**, and 12.5 % of the pixels are read at all. Zeroing rows 0 to 317 before encoding leaves the network's uint8 crop **bit-identical** (VERIFIED: `np.array_equal` of `crop_from_rgb` before/after, six cameras not needed, CAM_FRONT checked) and shrinks the bodies by 40 % (JPEG q95 430 KB to 257 KB per CAM_FRONT image, PNG 1.90 MB to 1.11 MB). The first read row is `roundf(crop_h / resize_radio)` from `data_config.crop[0]` and `resize_radio` of the model config (the node reads that YAML anyway); the adapter zeroes `[0, that - 2)`. This couples the node to the server's preprocessing (a server that read more rows, for example another `sampling:` mode, would silently see black); it is therefore a parameter (`tt.blank_unread_rows`, default true) with a test that sends zeroed and original frames to the real server application with the package's `StubModel` (whose output depends on the crop) and requires identical replies (section 7.4, test S3).

### 4.2 Calibration: reproducing the node's geometry exactly

What the server does (VERIFIED, `host/calib.py`, `host/inputs.py`, `api.py`): `calibration.cameras.<name> = {"intrinsics", "T_ref_from_camera"}`; `intrinsics` is K **of the image as sent**; if the image is not 1600x900 the server resizes it (`cv2.INTER_LINEAR`, bit-exact "gather" path self-checked against cv2) and, unless `calibration.scale_intrinsics` is false, scales K with `fx' = sx*fx`, `cx' = sx*(cx+0.5)-0.5` (pixel-centre convention, even different from a plain `fx*sx`). The per-calibration products (BEVPool tables 60-150 ms, camera gates, host BEVPool operator) are cached under `sha256(float32 K, R, t)` in an LRU of 4 entries (3 products per calibration), so one calibration stays resident. The first request with a new calibration costs 0.18 to 1.6 s (REPORTED, card), the very first request after the server start 0.5 s (`preprocess 481.7 ms` in the card's example).

What the node does (section 2): resizes to 1600x900 and keeps the raw K. For PandaSet (VERIFIED from the bags): `CameraInfo` is 1920x1080, `k == p[0:3,0:3]`, `d = 0`, fx = 1970.0 (CAM_FRONT, long lens) and 929.8 to 933.5 (the five wide cameras), cx = 970.0 / 972.2 / 965.1 / 991.7 / 945.1 / 896.5. Fed to the node, a 1600x900 image with a K meant for 1920x1080: the rays are mis-scaled by 1.2 in angle (about 20 percent, not a rounding issue).

**To reproduce the node's geometry exactly the request must give the server the node's own pixels and the node's own K:**

1. **Send the 1600x900 frames after the node's own `cv::resize`** (the very Mat that `imageTransport` would receive), not the 1920x1080 originals. Then the server does no resize, `scale_intrinsics` has nothing to scale, and the pixels the network reads are identical to the TensorRT path's (same OpenCV build, same function) instead of "bit-exact with cv2 of the server's version" (REPORTED). Bytes also drop (section 4.1).
2. **Send `calibration.cameras.<name>.intrinsics` = the node's `cams_intrin_[i]` (the raw `CameraInfo.k`), and send `calibration.scale_intrinsics: false` explicitly**, so that the intent survives a server whose default changes. (The package authors' PandaSet manifests also use `scale_intrinsics: false` with K already for 1600x900: `code/scripts/run_public_tt.py`.)
3. **`T_ref_from_camera` = the node's TF result**, sent as `{"translation": [x, y, z], "rotation_wxyz": [w, x, y, z]}` from the same `Eigen::Quaternion`/`Translation3f` the node holds (`cams2ego_rot_[i]`, `cams2ego_trans_[i]`; the server converts in float64 and casts to float32; the TensorRT node applies the float quaternion directly, so the two rotation matrices can differ by about 1e-7: INFERENCE, negligible, but it means the cache key is not bit-equal to a re-derivation, only stable across frames). `calibration.frame_id: "base_link"` may be added; the server ignores it (VERIFIED: no reference in `api.py` or `host/`).
4. Camera names are the node's `data_params.cams` in the callback's order (FL, F, FR, BL, B, BR); the server accepts any order and requires each of the six exactly once.
5. **A "corrected" variant must not be mistaken for the TensorRT node.** Sending a scaled K (what the server does by default for a 1920x1080 upload) is the physically right geometry and is NOT what the TensorRT node computes. If the owner wants a correct-geometry comparison (more objects, section 8.1, 10 R1) the fix belongs to the **data** (a camera bag whose `camera_info.k` is already scaled by 1600/1920 and 900/1080 and whose `width/height` say 1600x900), which both backends then consume identically. The node itself is not changed.

The unit test for this point (T6 in 7.4) feeds a 1920x1080 CameraInfo and a 1920x1080 image to the adapter and requires: a 1600x900 image in the request, K bit-equal to `CameraInfo.k`, `scale_intrinsics` false.

### 4.3 Stream: id, reset, ego pose, gaps, restarts

What the server does (VERIFIED, `host/temporal.py`, `api.py`, SERVING 3.3): per stream id an 8-slot ring on the device; a new id starts like a fresh node (zero history, flag 1, the first frame fills all 8 slots after inference); `reset:true` replaces all history by the current frame and sets flag 0 on that frame (**not** the same as a fresh node: the first frame sees its own map instead of zeros); `T_world_from_ego` absent = identity poses = the deployed node's unaligned fusion; present = AlignBEV motion compensation (REPORTED: mAP 0.367 / NDS 0.436 versus 0.253 / 0.274 unaligned on nuScenes mini_val, 81 frames); `stream.timestamp_s` is **not used** (VERIFIED: no reference outside docs); up to `BEVDET_MAX_STREAMS` = 4 ids at once (LRU, a fifth evicts the least recently used); the ring advances once per request; a frame that fails after the device ring changed makes the server forget that stream (its next frame starts fresh).

**Mode TT must use to be comparable: the deployed node's** (no `T_world_from_ego`, `reset` never sent), because the TensorRT node has no ego-motion alignment and no reset (section 2). The ego-pose mode is a better detector (REPORTED) and a candidate for a later informational pass (`tt.ego_pose_frame`, off by default, TF lookup of that frame to `base_link` at the front stamp, 0.5 s wait as in CenterPoint; about 60 lines; not in the first patch, section 11 Q7), but it is **not** comparable to the TensorRT node and must not enter a criterion.

Rules (ours):

* **Stream id = `<node fully qualified name>-<start time in ms>` by default (`tt.stream_id` overrides).** A fixed id would let a restarted node inherit the ring of its predecessor from the still-running server (frame counter continuing, flag 1, history of an old run), and the TensorRT node after a restart starts from zeros. A unique id per process reproduces "fresh node" exactly. (Found while designing; YOLOX and CenterPoint with `num_past_frames 0` have no such state.)
* **First request of the stream: `reset:false`** (zero history, as the deployed node). Never `reset:true` in normal operation.
* **Frame gaps** (the node's `ApproximateTime` sync dropped a set, or a request failed before the server saw it): the ring simply does not see that frame; the TensorRT node behaves the same when the sync drops a set. **A request the client gave up on may still have been processed** (a client timeout does not cancel the server's work: `/predict` is a sync handler under the device lock): then the ring contains a frame the node considers dropped (one slot of eight). Policy: continue on the same stream; log the failure; **a run that has any client failure is not a comparison run** (a2 = 0, section 8.4). `tt.new_stream_after_failure` (default false) is available if a deployment prefers a deterministic restart.
* **Out of order / stamp regression / a looped bag:** the stock node has no check and keeps its ring; the adapter sends the frames in arrival order on the same stream and also keeps the ring (a warning when the stamp goes backwards). `tt.reset_on_stamp_regression` (default false) exists for a deployment that replays a bag in a loop and wants a scene change; it is **not** TensorRT semantics (the first frame of the next loop is then fused with its own map, not with the end of the previous loop).
* **Server restart or eviction:** the ring is gone, the next request starts fresh (the same as restarting the node): logged as a stream restart (the reply's `meta.stream.frame == 0` on a frame the node did not expect to be the first is detected and logged).
* **Warm-up** uses its own stream id (`<id>-warmup`), so it never touches the real ring (4.2, 5.4).

### 4.4 Parameters that must equal the node's

All from the node's own parameters or the same `model_config` YAML (`bevdet_r50_4dlongterm_depth.yaml`, which the node already loads for `src_size`):

| Request `params` key | Source in the node | Value for the stock files |
| --- | --- | --- |
| `score_threshold` | `post_process_params.score_threshold` | 0.2 |
| `decode_score_threshold` | `test_cfg.score_threshold` (the one the vendor reads; `model.coder.score_threshold` is not used) | 0.1 |
| `nms_iou_threshold` | `test_cfg.nms_thr[0]` | 0.2 |
| `max_pre_nms` | `test_cfg.max_per_img` (`pre_max_size: 1000` is not read by the vendor) | 500 |
| `max_detections` | `test_cfg.post_max_size` | 500 |
| `nms_rescale_factor` | `test_cfg.nms_rescale_factor[0]` (10 numbers, class order of the config) | `[1.0, 0.7, 0.7, 0.4, 0.55, 1.1, 1.0, 1.0, 1.5, 3.5]` = the server's default |

A gtest compares the keys sent with the YAML values (T9); the contract check compares `/info` `runtime_params` defaults with them (a server whose defaults moved is reported). Constants that are fixed in the server and must match the YAML are checked at start: six cameras, `src_size` 900x1600, 10 classes with the names of `/info` `output.labels`, BEV range 51.2 m, `adj_num` 8, `use_adj` true (a model config that differs is refused under `tt`).

---

## 5. Deadline, rate and where the work happens

### 5.1 Cadence of the planned bag

* **2 Hz bag** (the existing `pandaset_019_camera`, `pandaset_090_camera`): VERIFIED for 019: 16 frames per camera, CAM_FRONT stamp period 500.07 ms (min 499.73, max 500.37), the six cameras' stamps of one frame are spread over **81.4 ms** (constant), all six images are stored at the same storage time (published together by `ros2 bag play`); camera_info shares the image's storage time (the old default; the 3b converter's `--camera-info-lead-ms` stores it 1 ms before). The node therefore outputs one `DetectedObjects` per 500 ms: **16 outputs, 8 s**; `header.stamp` = the front camera's stamp. A 6 x 1080p frame is 37.3 MB, 75 MB/s through DDS.
* **10 Hz:** `pandaset_to_bag.py --track camera --camera-rate 10` writes 80 frames per camera (INFERENCE from its help text; not generated here): 373 MB/s through DDS in one container, never tried (with 1 YOLOX camera 62 MB/s worked). The stock node keeps up (REPORTED 35 FPS fp16). The TT node cannot (5.3).

### 5.2 Served times of the card (REPORTED) and this task's host stages

| Quantity | Value |
| --- | --- |
| device time per frame | 9.99 ms median (14.71 ms with ego alignment), back-to-back trace replays |
| Python `model()` call (resize, device, host lift-splat, NMS) | 30.8 to 32.5 ms (six 1600x900), 34.0 to 34.5 ms (six 1920x1080 JPEGs); two thirds is host work: pre-processing with the resize 3.5 ms (1600x900) / 7.3 to 7.5 ms (1080p), lift-splat 7 to 8 ms, decode + NMS 1.5 to 4.5 ms |
| served `timing_ms.model_call` / `total` / client round trip (loopback) | 27.7 ms / 393.5 ms / 474.8 ms for the 9.6 MB six-PNG sample; "decoding the six base64 PNGs takes most of the served time" |
| first request after the server start | `preprocess` 481.7 ms, `model_call` 511.6 ms, `total` 936.0 ms |
| new calibration | 0.18 to 1.6 s (tables) |
| cold boot (authors' host, cold JIT cache) | 158 s; later loads 14.8 to 17.2 s (including warm-up and the synthetic frame) |

Estimate of one `tt` request, JPEG q95 with the unread rows zeroed (INFERENCE, assembled from section 4.1 and the card; **no server was run**): node `toCvShare` clone + resize about 20 ms (resize measured 9.7 ms, clone unmeasured), encode 18 ms, body assembly (`base64_encode_append`, unmeasured, about 1 to 5 ms), upload and read about 18 ms (8 ms/MB from the card's difference), server decode 40 ms, `model_call` 31 to 34 ms, reply (about 100 KB JSON) parse a few ms. **Client round trip about 130 ms, node callback about 150 ms** (without the zeroing about 150 / 170 ms). The lossless pass (PNG parallel) would be about 330 ms, npy about 640 ms.

### 5.3 What rule 4.7 gives (`docs/phase1/design.md` 4.7)

The rule sizes the deadline so that (a) the idle p99 of the round trip is within a chosen bound, (b) the loaded p99 within a larger one, (c) no loaded request reaches the deadline, and the deadline plus the node's non-inference share fits the period (a timeout also costs the 200 ms drain guard and counts toward the three failures that send the client Down).

* **2 Hz (period 500 ms).** Non-inference share about 45 ms (resize, clone, encode, parse; INFERENCE). Cap: 500 - 45 = **455 ms**. DRAFT rule: the default stays **300 ms** only if (a) idle round-trip p99 of the JPEG pass (n >= 30 PandaSet frames after the warm-up, real server) is at most 200 ms, (b) loaded (about 8 busy host cores) p99 at most 250 ms, (c) loaded max below 300 ms; otherwise it is raised toward the cap and the report says so. The three bounds are chosen limits (1.5 to 2 times the estimate above), not derived. The lossless pass runs at a reduced replay rate with a long deadline (3000 ms at 0.2x, period 2.5 s), as the lossless YOLOX pass did.
* **10 Hz (period 100 ms).** Cap = 100 - 45 = 55 ms, below any round trip this path can reach (the server's own `model_call` is 31 to 34 ms and its decode 40 ms): **rule 4.7 cannot be satisfied at 10 Hz**. The node callback is inline in a single-threaded executor and the image subscriptions are `SensorDataQoS` keep_last 1, so with a callback of about 150 ms the node would process about every second or third set (about 5 to 7 Hz output) and the ring would see a different frame subsequence than the TensorRT node's. A 10 Hz pass is therefore a **rate/stress observation, not an object comparison**, and no criterion promises 10 Hz (INFERENCE; the YOLOX single camera fit 10 Hz, six cameras do not). Raising the capacity needs a change on the server side (raw octet route, decode off the request path), which is the package owner's.

### 5.4 First requests, warm-up, readiness

The client's first call is a probation request (health probe, then predict). The first request with a calibration the server has not seen costs 0.2 to 1.6 s: **a 300 ms deadline would time out on it, arm the 200 ms drain guard and lose the following frames** (the 3a lesson at 168 ms against 150 ms, the 3b stub run at 189 ms against 100 ms). So the node does the work itself: under `tt`, `initModel()` sends **one warm-up request, black 1600x900 frames (a few KB as JPEG), the frozen calibration, stream id `<id>-warmup`, deadline `tt.warmup_timeout_ms` (default 10000)** through a second `Client` object with that timeout (two `autoware_tt_client::Client`s, no change to the client). The warm-up builds tables, gates and the host BEVPool operator for this calibration (the server's cache key does not depend on image content or stream), and exercises the ring bank swap. Failure of the warm-up is logged (the Down gate takes over at the first real frame; the constructor never throws, as in the other backends). The node logs `bevdet tt: ready` after the warm-up, which the harness waits for (8.5).

### 5.5 Where the node's own work happens, GPU-free

| Stage | TensorRT node | `tt` node |
| --- | --- | --- |
| `toCvShare` + clone + `cv::resize` to 1600x900 | host (CPU) | host, unchanged |
| BGR to RGB | host (`cvtColor`) | host: not needed for JPEG/PNG (`imencode` takes BGR); an RGB copy for npy |
| H2D copy, `convert_RGBHWC_to_BGRCHW`, preprocess gather (nearest, 0.44, crop 140), normalisation | **GPU** | **server host** (numba) / chip (the K-IN kernel normalises uint8 on the device) |
| encoder, BEVPool, ring, decoder, head | GPU (TensorRT fp16) | chip (ResNet-50 x6 + CustomFPN + DepthNet and the BEV decoder; **BEVPool host-side** between the two trace segments) |
| decode, Scale-NMS | GPU | server host |
| JSON, base64, encode, parse | none | node host |

GPU-free requirement ("each module GPU-free"): VERIFIED that the unmodified component library **loads in a `--no-gpu` container** (`dlopen` OK, `ldd` has no unresolved library, 0 `/dev/nvidia*`, `CUDA_VISIBLE_DEVICES=''`; section 12.2), as Phase 1 found for the planner. It links `libcudart` (`cudaMalloc/Memcpy/Free/GetErrorString` are undefined symbols of the component) and the vendor library (`BEVDet::BEVDet/DoInfer/~BEVDet`, `convert_RGBHWC_to_BGRCHW`); under `tt` none of them is called (no `BEVDet`, no `imageTransport`, no `imgs_dev_`). Evidence to produce with the patch, as in 3b: `nm -C --undefined-only` of `tt_backend.cpp.o` contains no `cuda`, `nvinfer`, `BEVDet` symbol; a `tt` node runs the bag in a `--no-gpu` container; the default backend in the same container fails on CUDA (negative control).

---

## 6. Failure handling

Same policy as the other backends (`docs/phase1/design.md` 4.4/4.5, CenterPoint "Failure policy", `yolox-backend.md`), with the state BEVDet adds:

| Situation | `infer()` | Node |
| --- | --- | --- |
| server down, `/health` not ok, 503, wrong model, Down with backoff pending, inside the 200 ms drain guard | client error text (`Unreachable`, `Starting`, `WrongModel`, `Backoff`) | **nothing published** for that set; ERROR line through the `FailureLogGate`; never longer than the deadline; the Down gate (3 consecutive failures, probation, backoff 0.2 to 2 s) is the client's, unchanged |
| timeout, 5xx, reply that breaks the contract | one failure | as above; the drain guard follows a timeout |
| 400 / 422 (request bug: unknown field, wrong camera set, bad base64, calibration beyond the BEVPool capacities M 370,000 / N 14,000) | `Client4xx` with the server's `detail` (the 422 `detail` is a list: the client dumps it) | as above, logged by the client at most every 5 s |
| server restarted (rings lost) | reply `meta.stream.frame == 0` | logged once as a stream restart; frames continue |
| anything throws in the adapter | `unexpected exception` | as above, node keeps running |

`FailureLogGate` (first failure written, then at most one line per second with the count of the unwritten) is copied a third time (YOLOX has its own, CenterPoint its own); moving it into `autoware_tt_client` would force a rebuild of the planner package the owner's RViz session runs, so it is copied again (section 11 Q12). **The stock node never publishes "nothing"** (it crashes on a CUDA error, `CHECK_CUDA` calls `exit`), so "nothing for a failed frame" is the same contract as for the two other TT backends, not a TensorRT behaviour. No TensorRT fallback, no hold-last-objects (hiding a failure and breaking the GPU-free rule).

---

## 7. Patch layout, tooling, build

### 7.1 Files of `overlay/patches/0004-bevdet-tt-backend.patch` (package `perception/autoware_tensorrt_bevdet`, estimated lines are INFERENCE from the YOLOX patch: H about 600 to 750 production lines)

| File | New / edited | Content |
| --- | --- | --- |
| `include/autoware/tensorrt_bevdet/tt_backend.hpp`, `src/tt_backend.cpp` | new | **no vendor include, no CUDA/TensorRT header** (so it can be unit-tested and `nm`-checked): `TtBackendConfig`, `TtBox` (x, y, z_centre, l, w, h, yaw, vx, vy, score, label_id), `build_tt_request` (six images, calibration, stream, params), `build_tt_warmup_request`, `parse_tt_reply` (strict contract), `FailureLogGate`, `TtBackend` (two `Client`s, frozen calibration JSON, warm-up, `infer`) |
| `include/.../bevdet_node.hpp`, `src/bevdet_node.cpp` | edited | parameters; constructor `backend` selection and the refusals; `initModel()` branch; `callback()` branch: `infer`, `TtBox -> Box`, the unchanged `box3DToDetectedObjects`; `debug/tt/{roundtrip_ms, server_total_ms, request_bytes, encode_ms}` publishers (`Float64Stamped` as in YOLOX: new dependency `autoware_internal_debug_msgs`, in the image) |
| `CMakeLists.txt`, `package.xml` | edited | the new source file; `autoware_tt_client`, `nlohmann-json`; gtest targets (`BUILD_TESTING`); the existing early `return()` when `bevdet_vendor` is not found stays |
| `README.md` | edited | a `tt` section |
| `test/tt_backend_test.cpp`, `test/fake_bevdet_server.py`, `test/data/{bevdet_reply_sample,bevdet_reply_empty,bevdet_request_fixture}.json`, `test/data/gen_bevdet_fixtures.py` | new | tests (7.4) |

No `schema/` edit (the package has none). Delivery of the parameters: declared in code with defaults, so the stock YAML is not edited; `backend` and the `tt.*` keys reach the node with `scripts/autoware/make_tt_bevdet_param.py --src <stock bevdet.param.yaml> --dst <out>` (a copy of `make_tt_yolox_param.py`) through the node's launch argument `param_file:=` (the standalone `tensorrt_bevdet.launch.xml` has it; the wrapper `camera_bev_detector.launch.xml` of `autoware_perception_launch` does not forward it, section 1.2 item 1).

Parameters (all declared with defaults):

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `tensorrt` | `tensorrt` or `tt` (anything else refused) |
| `tt.server_url` | `""` = `http://tt-model-bevdet-p150-default:20000` | the container name of the package's one serve profile (INFERENCE: `default`, as the planner; not seen, the image is not pulled) |
| `tt.request_timeout_ms` | 300 | deadline of one call (lookup, probe, request); rule in 5.3 |
| `tt.warmup_timeout_ms` | 10000 | deadline of the warm-up request |
| `tt.image_format` | `jpeg` | `jpeg`, `png` or `npy` |
| `tt.jpeg_quality` | 95 | 1 to 100 |
| `tt.png_compression` | 1 | 0 to 9 |
| `tt.blank_unread_rows` | true | zero rows `[0, round(crop_h/resize_radio) - 2)` before encoding (4.1.1) |
| `tt.stream_id` | `""` = `<fqn>-<start ms>` | 4.3 |
| `tt.new_stream_after_failure`, `tt.reset_on_stamp_regression` | false, false | 4.3 |

Refusals under `tt` (constructor, before anything is contacted): a `backend` value, `request_timeout_ms <= 0`, a URL that is not http(s), an image format, a quality or compression out of range, `camera_count != 6`, `data_params.cams` not the six server names, `class_names` not the server's ten, `src_size != (900, 1600)`, `use_adj` false or `adj_num != 8`.

### 7.2 Build recipe and the CUDA/TensorRT question

**Does the package need CUDA/TensorRT headers to compile even with `backend: tt`? Yes, because of the stock includes, and the image has them.** `bevdet_node.hpp` includes `<cpu_jpegdecoder.h>` and `ros_utils.hpp` includes `<bevdet.h>`, which includes `NvInfer.h` and `common.h` (`<cuda_runtime.h>`); `ros_utils.cpp` includes `<preprocess.h>`; the imported target `bevdet_vendor::bevdet_vendor` links `libcudart_static.a`, `libnvinfer`, `libnvinfer_plugin`, `libnvonnxparser`. **VERIFIED by a build in this task** (a private empty workspace `$TTAW_HOME/tmp/p3c/ws_bevdet`, not `aw_ws` or `aw_ws_tt`): the **unmodified** node builds in **22.6 s** in a `--no-gpu` container (0 `/dev/nvidia*`, `CUDA_VISIBLE_DEVICES=''`, `MAKEFLAGS=-j4`, the cmake arguments of `build_yolox_node.sh`): CMake reports "Found bevdet_vendor: 0.2.1 (/opt/autoware/bevdet_vendor/...)", "Found TensorRT headers at /usr/include/x86_64-linux-gnu", Eigen 3.4.0; no `nvcc` is needed (the package is C++ only; the `CMAKE_CUDA_ARCHITECTURES=120` argument is passed and unused); the component library has four `cuda*` undefined symbols plus the vendor symbols, as above. **This is the same "case A" the other two backends solved:** `build_yolox_node.sh` / `build_cp_node.sh` build only the one package in a `--no-gpu` container (so no GPU device and no driver are needed, while the CUDA toolkit and TensorRT user space of the image provide headers and libraries), with the `build_overlay.sh` cmake arguments, and they install only `install/<package>` so that the owner's RViz session (which runs the planner and the client from `aw_ws_tt/install`) is not rebuilt.

Recipe (to write with the patch, a copy of `build_yolox_node.sh` with the package name changed: `scripts/autoware/build_bevdet_node.sh [--tests] [--jobs N] [--name N] [--ws DIR]`, refusing `aw_ws`, requiring `aw_ws_tt/install/autoware_tt_client`): `colcon build --base-paths src --packages-select autoware_tensorrt_bevdet --parallel-workers 1 --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON|OFF -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON` in `run.sh --no-gpu --ws $TTAW_HOME/aw_ws_tt`, then `colcon test` and `colcon test-result` for this package only. `bevdet_vendor` need not be in the workspace (found in the underlay; it would be shadowed if it were). The patched node library installed in `aw_ws_tt/install/autoware_tensorrt_bevdet` shadows `/opt/autoware`'s; nothing else links it. Estimated build 25 to 60 s, test 5 to 30 s (INFERENCE from YOLOX: 60 s / 2 s).

### 7.3 Overlay tooling changes

* `scripts/autoware/overlay_sync.sh`: `MODULES="planner centerpoint yolox bevdet"`; `module_pkg` (`perception/autoware_tensorrt_bevdet`), `module_patch` (`0004-bevdet-tt-backend.patch`), `module_allowed` (`^$pkg/(src/|include/|test/|CMakeLists[.]txt$|package[.]xml$|README[.]md$)`; add `config/[^/]+[.]ya?ml$` only if a parameter file is shipped), the `unknown module` message and the usage text. Few lines, like module 3 (26 raw / 9 code). `build` pins are not touched (the YOLOX/CenterPoint node builds are separate scripts; the planner/client pins stay).
* `scripts/autoware/overlay_check.py`, `overlay_plan.py`, `build_overlay.sh`: **no change** (3 above): the package is outside the overlay plan, like YOLOX.
* `overlay/README.md`, `overlay/patches/README.md`: a row / section for 0004.
* `scripts/autoware/count_backend_diff_bevdet.sh` (new, a copy of `count_backend_diff_yolox.sh`): package, H1 (`tt_backend.{hpp,cpp}`), H2 (`bevdet_node.{hpp,cpp}`, `CMakeLists.txt`, `package.xml`), T (`test/`, `README.md`), G lists, and **B1 = the TensorRT/CUDA code of the pinned package: the package itself has none** (`wc -l` of `src/*.cpp` + headers = 856 lines of ROS glue; the TensorRT code is in the external vendor library, 4,668 lines in `src/` + `include/` of tag 0.2.1, 1,766 of them in `bevdet.cpp`, `postprocess.cu`, `preprocess.cu`, `iou3d_nms.cu`, `data.cpp`): the row is the vendor's, labelled as such (the booth sentence needs the qualifier).
* `scripts/tt/install_tt_tooling.sh`: add `changh95/bevdet-p150@<sha>` to the model list and pins (open: which sha, section 11 Q10).

### 7.4 Tests (the gtests and fakes to write; names are working titles)

Fixtures are produced **inside the TT image with the real `BEVDetDetections.to_dict()`**; the fake server is a stdlib Python server in the style of `fake_yolox_server.py`; and, as for YOLOX, a **stub server script** `scripts/autoware/bevdet_stub_server.py` runs the **real** `tt_bevdet.server.app` with the package's own `tt_bevdet.tests.stubs.StubModel` (no device, no weights; the stub decodes the six cameras and the calibration with the real host code and returns up to three boxes derived from the crop and the calibration, so the real request validation (pydantic `extra=forbid`, 400/422), `validate_params`, size limits and error contract are exercised) in the TT image with `--entrypoint python3` and no `--device`, with `--delay-ms` / `--first-delay-ms` for the timing tests. (That `tests/stubs.py` exists in the repo is VERIFIED; whether the image's `code/` contains it is the same R13 question as for YOLOX, where it did.)

Request writer (`tt_backend_test.cpp`, CUDA-free):

1. T1 body keys exactly `images` (6), `calibration` (`cameras`, `scale_intrinsics:false`, `frame_id`), `stream` (`id`, `reset:false`, no `T_world_from_ego`, no `timestamp_s` needed), `params`; no unknown key.
2. T2 camera names and order = `data_params.cams`; each image has `camera`, `data`, `format`.
3. T3 JPEG: SOI/EOI markers, SOF size 1600x900, quality parameter changes the size, decodes within the expected error; PNG round trip exact; npy header (`\x93NUMPY`, version 1.0, `<u1`... `|u1`, `fortran_order False`, shape `(900, 1600, 3)`) and **RGB** order (pixel check: a BGR/RGB swap fails).
4. T4 `blank_unread_rows`: rows below the computed row are zero, the rows read by the gather are byte-identical, the first read row computed from the YAML (318 for the stock files).
5. T5 calibration: K row-major bit-equal to `CameraInfo.k` as float; `T_ref_from_camera` translation and `rotation_wxyz` order against a known quaternion; both identical in every request of a run (cache key stability).
6. T6 the quirk: a 1920x1080 CameraInfo and image give a 1600x900 request image, K unchanged, `scale_intrinsics:false`.
7. T7 params equal the YAML values and the node's `score_threshold`; numbers use shortest round-trip text; non-finite values refused.
8. T8 stream: id stable across frames, different between two `TtBackend` instances created at different times, warm-up id differs from the production id; `reset` never true; a stamp regression logs and does not reset.
9. T9 request refusals: not BGR8 / empty Mat / wrong size, six frames of different sizes.

Reply parser:

10. T10 the sample reply -> `TtBox` field by field (including `center_z - h/2`, `label_id`, `yaw`, velocities) and -> `Box` -> **`box3DToDetectedObjects` output equals the stock function on the same boxes** (field-by-field comparison of the published message; this test lives in a TU that includes `ros_utils.hpp`, so it needs the CUDA/TensorRT headers: fine in the image); the node's twist equals the reply's `twist` within rounding.
11. T11 the empty reply (no detections) -> an empty `DetectedObjects` with the right header.
12. T12 about a dozen contract breaks refused: wrong `model`, `frame_id != base_link`, `num_detections` != array length, `label` not equal to `class_names_[label_id]`, `label_id` out of range, non-finite numbers, `size <= 0`, score outside [0, 1], missing field, `detections` not a list, more than 500 detections, `meta.class_names` differs, `autoware_label` inconsistent with the node's mapping.

Client and node:

13. T13 against the fake: success; timeout inside the deadline; the drain guard; outage and recovery; 400 / 422 / 503 / 500 texts; probation; a slow first request is absorbed by the warm-up (a first-request delay of 1.2 s with a 300 ms production deadline loses no frame).
14. T14 `FailureLogGate` (two tests, as in 3b); the "failed cycle publishes nothing and the stream resumes" node test with the real log output.
15. T15 constructor refusals (7.1 list).
16. T16 node tests (rclcpp): six images + CameraInfo + TF in, one `DetectedObjects` out with `frame_id base_link` and the **front** stamp; QoS 1; `debug/tt/*` published; later `CameraInfo` messages ignored and the request bytes identical across frames; GPU hidden (the node constructs with no CUDA symbol call).
17. S1 to S3 (stub server, real app): wire format identity (the real pydantic accepts the request: 12/12 style), a calibration beyond the BEVPool capacity gives 400 with its text, **zeroed versus original rows give identical replies** (the proof of 4.1.1 on the server side), `validate_params` rejects an out-of-range threshold, `meta.stream.frame` counts per stream id and restarts after a different id.
18. Mutation check as in 3a/3b (deliberate defects, all must be caught): K scaled by 0.8333, RGB/BGR swap in npy, camera order rotated, `z` not converted, `reset` true on the first request, a fixed stream id, a different id per frame, thresholds not forwarded, calibration re-derived per frame (cache miss), warm-up on the production stream, the `UNKNOWN` mapping of a class, yaw sign.

Expected sizes (INFERENCE): about 25 to 30 gtests; the stock package has none, so "stock tests unchanged" is vacuous and the lint tests of `autoware_cmake` are the only baseline.

---

## 8. The comparison design (DRAFT; criteria are OURS, not final)

### 8.1 Cells, passes, what the data are

Cells: the two existing 6-camera bags at 2 Hz (**`p019_cam`, `p090_cam`**, 16 frames each) are the gated cells; each can also be played from a 10 Hz 80-frame bag for the rate/stress observation and for statistics (more frames, same code). Statistically thin: 16 frames x the objects each frame has. Two geometries:

* **`quirk` (as the converter writes it today, K for 1920x1080 given to a 1600x900 image): the deployed node's actual behaviour on this rig.** The card says it gives "far fewer and misplaced boxes on a 1920x1080 rig" (REPORTED).
* **`k1600` (a converter variant that writes `camera_info` already scaled to 1600x900):** the physically right geometry, many more objects, both backends see it identically.

Which one gates is an owner decision (Q1); the object counts of TensorRT on both must be looked at BEFORE the criteria are frozen, and what was seen disclosed (the 3b practice, `yolox-design.md` 7.5). Both cells need a degenerate-output guard (criterion e): a TensorRT list that is empty on most frames makes a cell UNDETERMINED, not PASS.

Passes (as in 3b): the **lossless pass** (PNG-zeroed or npy, replay rate 0.2x, deadline 3000 ms, `score_threshold 0.1` in BOTH backends, 8.2) is the accuracy pass; the **JPEG pass** (q95, 2 Hz, deadline per 5.3, default `score_threshold 0.2`) is the rate / format / GPU-hidden pass and its object agreement is reported, not gated (3b's JPEG limitation stays).

### 8.2 Matching, and why the nodes run at `score_threshold 0.1` in the accuracy pass

`compare_detections.py` can be reused on BEVDet's `DetectedObjects` (VERIFIED: its `--selftest --no-ros` passes on this host; it reads any `autoware_perception_msgs/DetectedObjects` topic via `--topic`; frames are paired by **equal `header.stamp`**, which the BEVDet node copies from the front image in both backends; the BEV-centre matching is class aware, greedy by score, thresholds 0.25/0.5/1/2 m, plus rotated-IoU matching; per-pair centre / size / yaw / score / velocity errors; message-format identity; period and rate; the missing debug topics of the node are simply absent). What must be added (each a few lines, the tool is a copy-and-edit or a flag, the old runs unaffected):

1. **A score band `ge0.2`** (and a `CRIT_BAND` switch): the tool's criterion band is 0.5 (the CenterPoint card's rule). The BEVDet card's rule is: a reference box with score >= 0.2 counts as recalled when a same-class box of the other run lies within 0.5 m **whatever its score above the 0.1 decode threshold**; precision likewise (`host/agreement.py`; `vendor_boxes`, `greedy_match`). The published messages contain only boxes >= the node threshold, so the "any score above 0.1" half can only be reproduced if **both nodes run with `post_process_params.score_threshold: 0.1`** (a node parameter, no code change, applied to TRT and TT alike); the 0.2 band is then applied to the counting (the tool already matches on the full lists and counts bands "by the object's own score"). The 0.2 list of a default run equals the `>= 0.2` subset of the 0.1 run (the node's filter is `score < thr: skip`): checked on TRT r1 (default) against TRT r_low (0.1) filtered, as a test of that claim.
2. **Velocity decoding:** `twist.linear` is `(|v|, 0, 0)`, so the tool's "velocity error" is a speed difference; the BEVDet velocity vector is recoverable: `theta = angular.z / 2 + yaw`, `(vx, vy) = |v| (cos theta, sin theta)` (exact up to the float rounding of the node's formula; `yaw` from the quaternion is in `(-pi, pi]` like `box.r`). Add a `--bevdet-velocity` mode: report the vector error in m/s.
3. **No CenterPoint-specific topic**: `--topic` and `--debug-prefix` exist; the BEVDet node has no debug timing topics (the `debug/tt/*` of the TT node are new), `/diagnostics` filtering for "centerpoint" finds nothing.

Matching radius for camera 3D: the comparison is **the same network against itself** (not against labels), so positions agree to centimetres; the radius is not an uncertainty of camera depth (which would be metres) but a guard against the one real discrepancy: **an NMS winner that moves to the neighbouring BEV cell**, 0.8 m (the grid step; the package says about 0.7 m, `host/agreement.py`). **Primary 0.5 m (the card's own value, the one the pre-registered numbers use), report 0.25 / 1.0 / 2.0 m**; the 1.0 m column counts neighbour-cell swaps as matched, the difference 0.5 to 1.0 m is the swap rate. Same class (the published label, with the UNKNOWN caveat of 3.3); a class-agnostic second matching reports the label agreement. Strict variant (both lists cut at 0.2 first) reported next to it.

### 8.3 Floor and baselines (the noise-floor pair)

| Baseline | What it is | Role |
| --- | --- | --- |
| **TRT fp16 r1, r2** | the stock node, default `precision: fp16`, GPU (5090) | the **baseline of the exit table**; r2 shows determinism (BEVPool, GatherBEV and AlignBEV plugins may be non-deterministic: unknown, R24) |
| **CPU fp32 reference** | the package's `tt_bevdet.reference.BEVDetReference` (torch, CPU, in the TT image with no device, stateful per stream id, same call signature as the API; fed the node's own 1600x900 frames, raw K, `scale_intrinsics:false`, no ego pose), 8.6 | the **floor** F = reference against TRT fp16 (what an ideal-precision implementation of the node's semantics scores against fp16 TensorRT, TT-blind) and the sanity baseline for TT (the card's own comparison) |
| TRT fp32 engine | the same node with `precision: fp32` (builds `..._fp32.engine` from the ONNX on the GPU) | brackets the floor: **fp32 TRT against fp16 TRT** = the precision effect alone; **reference against fp32 TRT** = the implementation difference alone (preprocess gather, Scale-NMS, BEVPool order); optional, a few minutes of GPU |
| TT lossless / TT JPEG | the new backend on the chip | the object of the comparison |

Expectations before any data (not criteria; INFERENCE): TT against the reference as on the card (recall/precision 0.98 to 0.99 on PandaSet 019 frames 38 to 40 at 0.5 m, max score difference about 0.008, REPORTED); the reference against TRT fp16 lower (fp16 versus fp32 and the plugins' own differences), which is exactly why the floor is measured rather than assumed. Scores differ from the reference "by up to about 0.009, so an object within a few thousandths of 0.2 can appear or disappear" (REPORTED): the 0.1-node-threshold design of 8.2 removes this edge from the counting.

### 8.4 Pre-registered criteria, DRAFT (floor-relative, in the style of `yolox-backend.md` 8; numbers are proposals with the reasons stated, the margins have no data behind them yet)

| # | Criterion | Pass | Threshold | Source / reason |
| --- | --- | --- | --- | --- |
| a1 | output period p99 (recorder receive times, wall clock) | JPEG, 2 Hz | <= 600 ms | 1.2 x the 500.07 ms input period (3b: 120 ms for 100 ms) |
| a2 | no client failure: zero lines `no reply within`, `Inference failed`, `detection failed:`, `-> Down`, `probation request failed`; no stream restart line | JPEG and lossless | 0 | the BEVDet node has no diagnostics, so the log is the record; a failed request can also desynchronise the ring (4.3) |
| a3 | zero sets that TRT r1 publishes and TT does not | JPEG | 0 missing | no TF wait: the harness starts the player after the node is ready (8.5) |
| a4 | mean output rate >= 95 % of TRT's and >= 1.9 Hz | JPEG | 0.95, 1.9 | ours |
| b | strict format identity: type, `frame_id base_link`, stamps (front image's), offered QoS of the objects publisher, population of every `DetectedObject` field (`has_twist` always, twist = the node's formula, one classification entry with probability 1.0, `BOUNDING_BOX`, covariance 0, `orientation_availability` 0), label value set; TT may add only `debug/tt/*` | JPEG | equal | 3b b |
| c1 | recall of TT (lossless) against TRT r1, band `ge0.2`, 0.5 m, same class, matching on the full lists | lossless | >= max(0.90, F_recall - 0.02) | 0.02 is the 3a/3b margin (no data behind it); 0.90 keeps a poor floor from licensing a poor TT; F measured by the same tool, TT-blind |
| c2 | precision | lossless | >= max(0.90, F_precision - 0.02) | same |
| c3 | score difference p95 (matched pairs) | lossless | <= min(0.10, F_p95 + 0.02) | the card's own gate is max <= 0.05 against the reference (c9) |
| c4 | BEV centre error p95 (matched pairs) | lossless | <= F_p95 + 0.05 m | new for 3D: geometry, not only presence |
| c5 | yaw error p95 (wrapped, deg) and size relative error p95 (length, width, height) | lossless | <= F + 2 deg, <= F + 0.03 | new; proposals |
| c6 | class agreement of class-agnostic matched pairs (published label) | lossless | >= max(0.95, F - 0.02) | 3.3 caveat (UNKNOWN merges three classes) |
| c7 | velocity vector error p95 (m/s, 8.2 item 2) | lossless | **reported, not gated** | velocities of an unaligned history on a moving rig are unreliable; both backends share them |
| c8 | TRT repeat identical (r2 against r1: recall = precision = 1, pairs identical) | - | else the difference widens F and is reported | determinism unknown (R24) |
| c9 | sanity: TT (lossless) against the CPU reference on the same frames | lossless | recall >= 0.95, precision >= 0.95 (band 0.2, "any score above 0.1" counting), max score error p95 <= 0.05 | the card's own smoke gates, relaxed to p95 as in 3b; says the chip does what its card says on OUR frames |
| d | GPU hidden, every TT run: container without GPU device, `CUDA_VISIBLE_DEVICES` empty, no `/dev/nvidia*`, no CUDA error line, no compute pid of the container on the host GPU | both | as 3a/3b | 3a |
| e | run completeness and non-degeneracy: every feeding run `ok`, no `failed` block, no dead process, `frames_in = frames_out`, no duplicate stamp, every comparison paired ALL frames of TRT r1; TRT r1 median objects per frame >= 2 (else the cell is UNDETERMINED); a TT list empty where TRT has objects scores recall 0 | all | as 3b e | 3b REVISION 2 (the failure the first revision of the report had) |
| exit | gated cells: a, b, c1 to c6, c8, c9, d, e all PASS; FAIL > INCOMPLETE > UNDETERMINED > PASS | | | |

Reported, not gated: the JPEG effect (TT-jpeg against TT-lossless and against TRT, and the chip-free instrument of 8.6), TT repeatability (lossless twice), the 1.0 m column and the swap rate, the strict variant, the per-class table, the 10 Hz stress pass (period, drops, frame subsequence), per-frame agreement by frame index (the first 8 frames while the ring fills versus later: a desynchronised start shows here), client round trip and the server's `timing_ms` breakdown, the first request, the deadline rule, the host load.

**Rate criterion** (the question the task asks): a1 and a4 above are the rate criteria of the **2 Hz** pass. **There is no 10 Hz criterion**: at 10 Hz the expected TT output is about 5 to 7 Hz (5.3), so a 10 Hz rate criterion would be a pre-registered FAIL; it is observed, not promised (the CenterPoint lesson: a rate criterion the input or the path cannot meet turns the module result into a statement about the criterion). If the owner wants a TT rate claim at 10 Hz, that needs the server-side change of 5.3 first.

### 8.5 Harness requirements specific to this module

1. **Both backends must start from the same first frame.** The node subscribes to images only after all six `CameraInfo` messages and the TFs are in, and then builds the model (TensorRT: seconds; TT: the warm-up). With camera_info stored at the image's time (the 2 Hz bags), the first one or more frames are lost and **a different number for the two backends**, so their rings start at different frames and the first 8 outputs differ for reasons that are not the backend. The harness needs a camera_info/TF **pre-roll** (a converter option, or a small primer publisher that publishes the six camera_infos until the node logs "Camera Info and TF Transform Initialization completed", then the player starts after the node's ready line: `Successfully created bevdet!` / `bevdet tt: ready`), the way `replay_yolox.sh --warmup` started frame 0 only after the node was up.
2. The recorder also records the input image topics' receive times (the node has no latency topics), so the output delay can be reported against the input.
3. Wall-clock replay without `--clock`/`use_sim_time` as in 3b; the lossless pass at 0.2x; `ros2 bag play --delay`.
4. The TT warm-up request goes to the node's own warm-up stream; the harness's own warm-up (contract check, `ttserve.sh smoke`) uses other stream ids and a different calibration, so it cannot touch the ring or the cache entry of the real run.
5. `compare_detections.py` runs with `--topic <the node's output topic in the replay launch>` and the additions of 8.2.

### 8.6 What can be done before the chip window (all chip-free)

* TRT r1, r2, r_low (score_threshold 0.1), optionally fp32, on both bags and both geometries (GPU).
* The package's CPU reference on the node's resized frames (needs the TT image pulled, or the package's `code/` and a torch CPU environment; a `ref_bevdet_cpu.py` in the style of `ref_yolox_cpu.py` writing the same run-file format as the tool reads). Frames come from the bag through the same OpenCV 4.5.4 resize as the node.
* **The JPEG sensitivity of the detections** with the same reference: reference(JPEG-decoded pixels) against reference(lossless pixels) per quality, which gives the JPEG loss of the detector without the chip (the YOLOX design's T5; the input-level numbers are in 4.1: mean 0.86/255 on the read samples at q95).
* The floor F and the thresholds the rule derives from it, TT-blind, written into the pre-registration before the first TT output; the stub-server plumbing run (real server application with `StubModel`) and the fake-server rehearsal of the harness.

---

## 9. What this design needs from the chip window (not run here)

`ttserve.sh start bevdet --wait 1500 --attach-net ttaw` (cold JIT: card 158 s on the authors' host, unmeasured here; the image and weights must be pulled first, 4.5 GB, network only, no chip), a contract check as the FIRST client (health, `/info` against the manifest and the node's parameters, the shipped synthetic sample against its stored reference with the card's gates, JPEG q95 against the lossless transport of the same frame (the on-chip JPEG effect), the zeroed-rows equality, the error paths 400 / 422, first-request time, n >= 30 round trips for the 5.3 rule, a restart of a stream id), `ttserve.sh smoke bevdet -n 1`, the passes per cell (gated cells first), `ttserve.sh stop bevdet`. The lead stops the owner's RViz and the Diffusion Planner server first and restarts them after (as in `p3_w1` / `p3b_w1`); nothing in this workflow does. Estimated chip hold 25 to 40 minutes (INFERENCE: two 8 s bags x two passes x a few runs, plus boot).

---

## 10. Risks for the TT-versus-TRT comparison (every one I see)

| # | Risk | Tag | Consequence / handling |
| --- | --- | --- | --- |
| R1 | **The raw-K quirk degrades the TensorRT baseline on PandaSet** (K meant for 1920x1080 used on a 1600x900 image: a 20 % angular scale error) | VERIFIED geometry, REPORTED effect ("far fewer and misplaced boxes") | few objects, noisy agreement statistics; the comparison is agreement with the node as it behaves, which is the criterion; a `k1600` data variant gives a meaningful object count (8.1, Q1); degenerate-output guard (e) |
| R2 | The PandaSet rig is not nuScenes: the weights' depth prior is biased (front objects about 15 % too close, side objects 10-20 % too far, REPORTED, "on CPU and p150 alike") | REPORTED | both backends share the network, so agreement is meaningful; absolute detection quality is not claimed; no labels used |
| R3 | **Temporal history at the start of the bag**: different first frames of the two backends; a restarted node inheriting the server's ring; frames dropped by the sync; the first frame fuses zero maps | VERIFIED semantics | harness pre-roll (8.5), unique stream id (4.3), a2/a3, per-frame-index report |
| R4 | The stock node's ego pose is an uninitialised Eigen value (never assigned) | INFERENCE (source: default-constructed Eigen members) | the transform is `adj^-1 * curr` of equal values, so identity up to rounding as long as the matrix is invertible; the first-frame slots hold zero quaternions (identity matrix in Eigen). A non-finite result would poison the TensorRT output, visible in TRT r1 (e); the TT side assumes identity (SPEC D8, REPORTED) |
| R5 | **First request with a new calibration builds tables: 0.2-1.6 s** (and 0.5 s after boot) | REPORTED | node-side warm-up on its own stream with a 10 s deadline (5.4); contract check and smoke use other calibrations and streams; an LRU of 4 entries holds one calibration |
| R6 | Numerics floor: fp16 TRT, fp32 reference, bf16-activation TT; **an NMS winner moves to the neighbouring cell (0.7-0.8 m)** and scores near 0.2 flip | REPORTED | matching radius 0.5 / 1.0 m columns, 0.1 node threshold + band 0.2 (8.2), floor-relative criteria |
| R7 | Hallucinated low-score boxes on weak inputs are fragile ("boxes hallucinated on featureless input are that fragile under bf16", `samples/README.md`); PandaSet frames may be full of them | REPORTED | the floor measures it; per-score-band report; criterion e |
| R8 | **JPEG is lossy and the network reads single pixels** (56 % of read samples changed at q95, mean 0.86/255, max 19); the effect on detections is unmeasured | VERIFIED input level, detections unmeasured | the accuracy pass is lossless; JPEG accuracy reported with the chip-free instrument (8.6) and by TT-jpeg against TT-lossless; **the deployment transport loses accuracy by an unknown amount** (as in 3b) |
| R9 | Server decode/upload cost dominates (60 ms JPEG, 275 ms PNG, 314 ms npy per frame; 34.6 MB npy through uvicorn); a 10 Hz claim is impossible with this API | VERIFIED host stages, INFERENCE totals | 5.3; the zeroed rows (-40 %); a raw-octet or crop-only route would be the package owner's change (the network reads 12.5 % of the pixels) |
| R10 | Six 1080p cameras at 10 Hz = 373 MB/s through DDS in one container: untested, frames may be lost in transport before the node | INFERENCE | a transport check (frames in = frames out for the stock node) before a 10 Hz pass is designed; 2 Hz is 75 MB/s |
| R11 | Stamp spread of 81.4 ms across the six cameras; `ApproximateTime` with no max interval | VERIFIED | identical for both backends; the output stamp is the front camera's |
| R12 | The converter's static TF frames must be camera **optical** frames; assumed from `docs/phase0/data.md` 6.4 and the converter's `optical_axis` report | INFERENCE | a cheap cross-check: BEVDet TRT objects of 019 against the TRT CenterPoint objects of the lidar bag of the same sequence, in `base_link`, coarse (depth prior bias R2); a mirrored or rotated frame would show as boxes on the wrong side |
| R13 | **The TT image is not pulled; the code read is the repo head** (`f9463c44`, 2026-11-15) while the image was built 2026-10-17 from `code/` digest `434224b18fba83a3` (the card says byte-identical) | REPORTED | pull `tt-model/bevdet-p150:ab6668853281`, compare the digest of `code/` and `/info`; pin the revision (Q10) |
| R14 | The chip is held by the DP server; JIT cache cold; the window needs RViz and the DP server stopped by the lead | REPORTED | section 9 |
| R15 | Stock destructor `delete imgs_dev_` on a `cudaMalloc` pointer (TensorRT path only) | VERIFIED source | not ours to fix; `nullptr` under `tt` |
| R16 | Server restart loses the rings; at most 4 stream ids; a fifth evicts the least recently used | REPORTED | unique id per node process, logged stream restarts |
| R17 | A client timeout does not cancel the server's work: the ring may contain a frame the node thinks it dropped | VERIFIED handler structure | drain guard, a2 = 0 for comparison runs |
| R18 | JSON rounding (1 mm, 1e-4 rad, 4-decimal scores); UNKNOWN merges three classes in the published message | VERIFIED | negligible against the floor; label flips among the three are invisible |
| R19 | The BEV grid is +-51.2 m in both; objects beyond are invisible to both | VERIFIED config | none |
| R20 | The node reads only the first `CameraInfo` and the TF at time 0 (latest); a bag with a dynamic camera TF or a changing camera_info is not what the model was built for | VERIFIED | the camera bags have static TF |
| R21 | Licence/privacy: the weights are trained on nuScenes (CC BY-NC-SA, PLAN legal-review item); PandaSet camera frames are not anonymised | REPORTED | no camera frames or overlays in git, docs or booth material; data stays under `$TTAW_HOME` |
| R22 | The TRT engine builds on the 5090 (sm_120, TensorRT 10.8) take minutes; the local ONNX was placed by another task and its hash is not checked here | not checked | verify the ONNX sha256 against the pinned weights before the baseline |
| R23 | The CPU reference needs torch and the ONNX; the image is not pulled; run time per frame on CPU unknown | not checked | 32 frames x 2 geometries is small |
| R24 | Determinism of the TensorRT engine (plugins) unknown | not checked | r2 against r1 measures it; c8 |
| R25 | The 2 Hz bags have only 16 frames (8 s); the 8-slot history spans 4 s at 2 Hz, so the unaligned fusion mixes maps 11 to 16 m/s x 0.5 s = 5 to 8 m apart: a very different regime from nuScenes' 2 Hz with ego alignment | INFERENCE | the same for both backends; the agreement is on what the node produces, not on what the model could produce; the ego-pose mode (Q7) is a separate informational run |
| R26 | A deployment `tt` node that sends the ego pose would no longer be comparable (and is a better detector) | REPORTED | off by default; never in a criterion |
| R27 | Shared host: the 2/3 host work of the server competes with the node, RViz and the other servers for CPU (Phase 6) | REPORTED | loaded-host leg of the deadline rule |

---

## 11. Open questions for the owner / the lead

* **Q1 Geometry that gates:** the converter's `quirk` data (what the deployed node actually computes on this rig) or a `k1600` data variant (right geometry, more objects)? Recommendation: look at TRT object counts on both first, gate the one with a meaningful count, report the other.
* **Q2 JPEG accuracy:** gate it (the accuracy of the deployment path) or report it (3b)? Recommendation: report, with the chip-free reference instrument, and let the owner decide.
* **Q3 Lossless transport:** PNG-zeroed with a parallel encode (9.2 MB) or npy (34.6 MB)? Measure both in the contract check, then pre-register one.
* **Q4 Zeroed rows by default?** It is exact for this server's preprocessing; it couples the node to it.
* **Q5 Margins and radius:** 0.02 / 0.90 / 0.95, the new c4 to c6 margins (0.05 m, 2 deg, 0.03), the 0.5 m primary radius, the 0.2 band with a 0.1 node threshold: no data behind them yet; fix after the floor is measured, before any TT output.
* **Q6 TensorRT fp32 engine** as a bracket (a few GPU minutes) or only fp16 + reference?
* **Q7 Ego-pose mode** (informational pass, about 60 lines, a TF lookup of a world frame) or never?
* **Q8 10 Hz:** a stress observation only, or dropped?
* **Q9 Pre-roll:** a converter option (`--camera-info-preroll-s`, touches `pandaset_to_bag.py`) or a harness-side primer?
* **Q10 Which revision of `changh95/bevdet-p150` to pin** (head `f9463c44`, or the revision the image was built from), pull the image, and add it to `install_tt_tooling.sh`.
* **Q11 Integrated run:** the wrapper launch does not forward `param_file`; an integrated `backend: tt` run needs a launch edit in `autoware_perception_launch` (a pinned overlay package) or defaults in the node's code; not needed for the module comparison.
* **Q12 `FailureLogGate`** is copied for the third time; moving it into `autoware_tt_client` would rebuild the planner package that the owner's RViz session runs.
* **Q13 `debug/tt/*` topics** need `autoware_internal_debug_msgs`; the alternative is logging the round trip only.
* **Q14 TT stream id per process:** unique (recommended) or the node name (inherits the server's ring after a node restart)?

---

## 12. What was run for this page (all outside git, `$TTAW_HOME/tmp/p3c`)

No server, no chip, no GPU, no `tt-smi`; the owner's RViz container and the DP server were not touched; `aw_ws` was only read (a copy of the node's source was built in a private workspace), `aw_ws_tt` was only read. The Docker used is the real rootless Docker (`source scripts/env.sh`, 28.5.2).

1. **12.1 Wire formats**: `scripts/wire_bench.py`, `scripts/wire_bench_zeroed.py`, `scripts/crop_err.py` run as `docker run --entrypoint python3` in the Autoware image (OpenCV 4.5.4, numpy 1.21.5, PIL 9.0.1, Python 3.10), frames extracted with `scripts/extract_frames.py` (rosbags in the host user site) from `pandaset_019_camera` frame 7; results in `out/wire_bench.json`, `out/wire_bench_zeroed.json`. One host, one frame set, median of 7, the owner's RViz container up, load average 0.8 to 1.2: not statistics. PIL is the Autoware image's, not the TT image's.
2. **12.2 Build and load**: `scripts/build_inner.sh` (`out/build_bevdet.log`: 22.6 s, rc 0, `nm` shows 4 `cuda*` undefined symbols) and `scripts/dlopen_inner.sh` (dlopen OK, no unresolved library) in `run.sh --no-gpu --ws $TTAW_HOME/tmp/p3c/ws_bevdet`, a private workspace holding a copy of the node source.
3. **12.3 Bag facts**: `read_ci.py` (K, frame ids, sizes of `pandaset_019_camera`; the first camera_info of `pandaset_090_camera` is identical for CAM_FRONT and CAM_FRONT_LEFT) and `scripts/stamps.py` (`pandaset_019_camera` only: stamp period, stamp spread, storage times; `pandaset_090_camera` was not measured for these).
4. **12.4 Source reading**: the node, the vendor `bevdet.cpp`/`postprocess.cu`/`data.cpp`/headers (tag 0.2.1 and the image's headers), the TT package files listed in the sources table, the overlay client and the earlier phase documents.
5. **12.5 Tool checks**: `compare_detections.py --selftest --no-ros` passes on this host.

**Not run, not claimed:** any request to a BEVDet server (so no round trip, no server decode of the real image, no cold boot, no first-request cost, no real `/info`); the TensorRT node on this model (the ONNX is being fetched by another task, an engine build is not mine); any TT or reference detection result; the patch, its tests and its build into `aw_ws_tt`; the 10 Hz bag; the card's numbers were taken as reported.
