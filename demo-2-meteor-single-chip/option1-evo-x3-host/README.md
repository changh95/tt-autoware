# Demo 2 (Option 1): METEOR-2 Single-Chip Demo on GMKtec EVO-X3 + BOS Eagle-N A0

End-to-end multi-camera driving perception and 6-second trajectory planning running **METEOR-2** (`AutowareFoundation/meteor2@v1.0`) on a single **BOS Eagle-N A0** NPU (BlackholePlus, 5×4 = 20 Tensix worker cores) attached to a **GMKtec EVO-X3** host over Peladn S-2 OCuLink, streaming **KITScenes Multimodal** (`KIT-MRT/KITScenes-Multimodal`, Frankfurt Messe / Festhalle) live into **native Autoware RViz2** (`ghcr.io/autowarefoundation/autoware:universe-humble-2.0.0`, no CUDA required).

---

## Live-Verified Performance (GMKtec EVO-X3 + BOS Eagle-N A0, KITScenes Frankfurt)

All measurements below were collected live on this platform (`variant=gather`, `METEOR2_FUSED=1` Wave 1–4I `rb3 v5` megakernels, `METEOR2_DISPATCH=worker`, `METEOR2_NUM_CQS=1`, AVX-512 native host post-processing):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| Primary demo dataset (`./scripts/run_demo.sh`) | **KITScenes Frankfurt** (`kitscenes_frankfurt`, 150 frames @ 5 Hz) | `KIT-MRT/KITScenes-Multimodal/data/val/04dff51f-3e89-d2af-c13b-521d5074ea74` (7→8 calibrated camera rig) |
| BOS Eagle-N A0 NPU device latency (`POST /predict`, steady state) | **98.6 ms p50** (98.8 ms p90, **10.14 FPS**) | 5 Hz scene playback runs at 2× real-time headroom |
| End-to-end HTTP round-trip (Autoware container → BOS server) | **121.2 ms p50** (123.9 ms p90) | Full 150-frame live pass on `kitscenes_frankfurt` |
| Dropped / failed frames during 5 Hz live playback | **0 skipped / 0 failed** | Native RViz2 renders at **30 fps** (`llvmpipe` 12 AVX-512 threads) |
| Numerical parity check vs. FP32 CPU reference (`serve_meteor2.sh smoke`) | **PASS** — Recall `1.000`, Precision `1.000`, `dscore 0.0368`, ADE `0.075 m`, FDE `0.164 m`, Lane agree `0.9943` | Uses the committed Apache-2.0 reference fixture for fast NPU parity verification |
| Cold boot (empty JIT cache) → `/health == ok` | **28 s** | Compiles Tensix kernels into `~/.cache/tt-autoware/bos-a0-tt-metal-cache` |
| Warm boot (populated JIT cache) → `/health == ok` | **4 s** | Graceful stop (`SIGTERM`) takes **1 s** |

---

## How to Run

Run all commands from this directory:

```bash
cd demo-2-meteor-single-chip/option1-evo-x3-host
```

### 1. Preflight Check

Verify `/dev/bos/0`, `bos` KMD (`2.3.0`), 1 GiB hugepages, Docker image, `tt-metal-e2`, and that no other process holds `/dev/bos/0`:

```bash
./scripts/serve_meteor2.sh preflight
```

### 2. Start the METEOR-2 Inference Server on BOS Eagle-N A0

Launches the dedicated server container `ttaw-bos-meteor2-server` (`meteor2/` mounted read-only, persistent JIT cache in `~/.cache/tt-autoware/bos-a0-tt-metal-cache`) and waits until `GET http://127.0.0.1:20000/health` returns `"status":"ok"` (~28 s cold, ~4 s warm):

```bash
./scripts/serve_meteor2.sh start
```

### 3. Verify Server Health & NPU Numerical Parity (Optional)

Checks `/health`, `/info` (`dispatch=worker`, `grid=5x4`, `cqs=1`), malformed-request rejection (`400`), and `POST /predict` numerical parity against the committed CPU reference fixture:

```bash
./scripts/serve_meteor2.sh smoke
```

Expected output:

```text
PASS meteor-2-p150: profile=- variant=gather dispatch=worker grid=5x4 cqs=1 n=7 reference=synthetic_8cam.gather.reference.json (detections 5/5 recall=1.000 precision=1.000 dscore=0.0368; trajectory ade=0.0750 fde=0.1635; lane agree=0.9943) ...
```

### 4. Download & Adapt KITScenes Frankfurt (`KIT-MRT/KITScenes-Multimodal`)

Downloads and adapts the default KITScenes Multimodal Frankfurt Messe / Festhalle scene (`data/val/04dff51f-3e89-d2af-c13b-521d5074ea74`, 150 frames @ 5 Hz, 7 unique cameras mapped to METEOR-2's calibrated 8-camera 768×432 rig) into `~/data/tt-autoware/meteor2-scenes/kitscenes_frankfurt/` (~91 MB on disk; uses HTTP Range requests to fetch only stride-selected frames in ~53 s, and is instant/idempotent when already cached).

> **Prerequisite (first time only):** `KIT-MRT/KITScenes-Multimodal` is a gated Hugging Face dataset. Authenticate once with `hf auth login` (or `export HF_TOKEN=...`) using an account that has accepted the dataset terms on Hugging Face.

```bash
./scripts/download_kitscenes.py
```

### 5. Launch Live Native Autoware RViz2 Demo on KITScenes (All-Day Infinite Loop)

Opens the native Autoware RViz2 window on `$DISPLAY` streaming **KITScenes Frankfurt** (`kitscenes_frankfurt`) in an **infinite loop by default** for unattended all-day CES booth operation:

- **Infinite seamless looping** (`--loop` is ON by default in `--x11` mode; pass `--once` for a single 30 s pass).
- **Display sleep/blanking automatically inhibited** via `systemd-inhibit --what=idle:sleep` while the demo runs (released cleanly on exit).
- **Constant O(1) memory & bounded disk usage** over 10+ hour runs (`deque(maxlen=4096)` rolling stats, automatic 10 MiB JSONL log rotation capped at ~20 MiB total, live `summary.json` updated every loop, and automatic HTTP reconnect if the server restarts).

```bash
./scripts/run_demo.sh
```

Close the RViz2 window or press `Ctrl-C` to exit cleanly.

#### Useful Demo Modes & Extra Scenes

```bash
# Play one complete 150-frame (30 s) pass of KITScenes Frankfurt and exit with summary.json:
./scripts/run_demo.sh --once

# Download and loop multiple scenes from KIT-MRT/KITScenes-Multimodal continuously:
./scripts/download_kitscenes.py --scene-path data/val/<scene-uuid> --scene-name kitscenes_<name>
./scripts/run_demo.sh --scenes "kitscenes_frankfurt kitscenes_<name>"

# Offscreen 1920x1080 @ 30 fps MP4 recording via Xvfb + ffmpeg (saves meteor2_bos_a0.mp4; 1 pass by default):
./scripts/run_demo.sh --record

# Feed driven route waypoints into METEOR-2's 6s planning head:
./scripts/run_demo.sh --use-route

# Optional: also download and loop TIER IV validation-day scenes (AutowareFoundation/meteor-demo-scenes@v1.0):
./scripts/download_demo_scenes.py --scenes valday arterial_day
./scripts/run_demo.sh --scenes "kitscenes_frankfurt valday arterial_day"
```

### 6. Stop the Inference Server Gracefully

Always stop the BOS Eagle-N A0 server gracefully via `SIGTERM` (`docker stop -t 30`):

```bash
./scripts/serve_meteor2.sh stop
```

#### Standalone Accuracy + Determinism + Latency Benchmark

Requires `/dev/bos/0` to be free (stop the server first):

```bash
./scripts/serve_meteor2.sh stop
./scripts/serve_meteor2.sh bench --iters 10
```

---

## Architecture

```text
+-----------------------------------------------------------------------------+
| GMKtec EVO-X3 Host (AMD Ryzen AI Max+ 395 / Strix Halo, Linux 7.0, XWayland)|
|                                                                             |
|  +-----------------------------------+   HTTP/1.1 keep-alive (:20000)       |
|  | ttaw-bos-meteor2-server           | <=================================+  |
|  | Image: bos-a0-dev:ubuntu22.04     |   POST /predict (KITScenes 8-cam  |  |
|  | FastAPI/uvicorn + tt_meteor2      |   calib + ego_speed/acc/ego_hist) |  |
|  | Wave 1-4I fused megakernels (rb3) |                                   |  |
|  | --network host, meteor2/ (:ro)    |                                   |  |
|  +-----------------+-----------------+                                   |  |
|                    | /dev/bos/0 + /dev/hugepages-1G                      |  |
|                    v                                                     |  |
|  +-----------------------------------+   +-------------------------------+  |
|  | BOS Eagle-N A0 (BlackholePlus)    |   | ttaw-bos-meteor2-rviz         |  |
|  | PCIe [16c3:abcd] via Peladn S-2   |   | Image: autoware:universe-     |  |
|  | OCuLink, 5x4 worker grid (20 CUs) |   |        humble-2.0.0 (no CUDA) |  |
|  | bos-kmd 2.3.0, dispatch=worker    |   | meteor2_autoware_node.py      |  |
|  +-----------------------------------+   |   -> Isolated loopback DDS    |  |
|                                          |   -> Native Autoware RViz2    |  |
|                                          |      (llvmpipe 12T on $DISPLAY|  |
|                                          +-------------------------------+  |
+-----------------------------------------------------------------------------+
```

### KITScenes → METEOR-2 8-Camera Calibration Mapping

`scripts/download_kitscenes.py` adapts KITScenes Multimodal's 7 unique surround cameras into METEOR-2's 8 calibrated 768×432 pinhole views with exact cropped/resized intrinsics `K` and road-level `base_link` extrinsics `T_ego_cam`:

| METEOR-2 Camera | KITScenes Source Camera | Zoom / Crop |
| --- | --- | --- |
| `CAM_FRONT_WIDE` | `camera_ring_front` | 16:9 crop, 1.00× (`fx ≈ 404 px`) |
| `CAM_FRONT_LEFT` | `camera_ring_front_left` | 16:9 crop, 1.00× (`fx ≈ 404 px`) |
| `CAM_FRONT_RIGHT` | `camera_ring_front_right` | 16:9 crop, 1.00× (`fx ≈ 404 px`) |
| `CAM_BACK_WIDE` | `camera_ring_rear` | 16:9 crop, 1.00× (`fx ≈ 404 px`) |
| `CAM_BACK_LEFT` | `camera_ring_rear_left` | 16:9 crop, 1.00× (`fx ≈ 404 px`) |
| `CAM_BACK_RIGHT` | `camera_ring_rear_right` | 16:9 crop, 1.00× (`fx ≈ 404 px`) |
| `CAM_FRONT_NARROW` | `camera_base_front_center` | 16:9 crop, 3.35× (`fx ≈ 1409 px`) |
| `CAM_BACK_NARROW` | `camera_ring_rear` | 16:9 crop, 3.50× (`fx ≈ 1416 px`) |

### Published ROS 2 / Autoware Topics (Loopback CycloneDDS)

| Topic | Message Type | Purpose |
| --- | --- | --- |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | 30 Hz Catmull-Rom interpolated ego pose (`map -> base_link`) & 8-camera extrinsics |
| `/perception/object_recognition/detection/meteor/objects` | `autoware_perception_msgs/DetectedObjects` | Raw 3D vehicle & VRU detections (`base_link`) |
| `/perception/object_recognition/meteor/objects` | `autoware_perception_msgs/PredictedObjects` | 3D boxes + 3-mode futures rendered by `autoware_perception_rviz_plugin/PredictedObjects` |
| `/planning/meteor/trajectory` | `autoware_planning_msgs/Trajectory` | Selected 6-second METEOR-2 ego trajectory (`map`) |
| `/meteor/plan_modes` | `visualization_msgs/MarkerArray` | Green 6-second ego corridor ribbon + candidate multi-modal plans |
| `/meteor/lane/road`, `/meteor/lane/markings` | `sensor_msgs/PointCloud2` | BEV semantic road/crosswalk/parking & lane/stopline markings |
| `/meteor/occupancy` | `sensor_msgs/PointCloud2` | 3D foreground semantic occupancy voxels (vehicles, VRUs, obstacles, poles/signs) |
| `/meteor/ego_marker` | `visualization_msgs/MarkerArray` | Decimated Autoware Lexus RX 450h COLLADA mesh (143k → ~18k triangles) |
| `/meteor_demo/logged_path` | `nav_msgs/Path` | Yellow ground-truth 6-second driven trajectory |
| `/meteor/debug/front_image` | `sensor_msgs/Image` | 960×540 annotated front camera (3D boxes, green plan corridor, traffic light badge) |
| `/meteor/debug/cameras` | `sensor_msgs/Image` | 2×4 surround-view mosaic of all 8 cameras |
| `/meteor/overlay_title`, `/meteor/overlay` | `rviz_2d_overlay_msgs/OverlayText` | BOS Eagle-N A0 live telemetry HUD |

---

## First-Time Host & Image Bringup (Fresh GMKtec EVO-X3)

Skip this section if your EVO-X3 already passes `./scripts/serve_meteor2.sh preflight`.

### 1. Clone BOS Repositories & Configure EVO-X3 Host

```bash
mkdir -p ~/experiments/BOS
git clone https://github.com/bos-semi-release/bos-kmd ~/experiments/BOS/bos-kmd
git clone --recursive https://github.com/bos-semi-release/tt-metal-e2 ~/experiments/BOS/tt-metal-e2

# Configure packages, docker group, GRUB flags (NO pci=noats), /dev/hugepages-1G,
# apply patches/bos-kmd-blackholeplus-makefile.patch, build & install bos-kmd DKMS, and add udev rule:
sudo bash host/setup_evo_x3_host.sh --bos-kmd-dir ~/experiments/BOS/bos-kmd
```

Power cycle cleanly (**BOS Eagle-N A0 power ON first, then EVO-X3 power ON**) so 1 GiB hugepages (`nr_hugepages=2`) and `docker` group membership take effect.

Verify host bringup:

```bash
lspci -nn -d 16c3:abcd -k                     # Expect: Kernel driver in use: bos
ls -l /dev/bos/0                              # Expect: crw-rw-rw-
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages  # Expect: 2
```

### 2. Build BOS Runtime Docker Image & `tt-metal-e2`

```bash
# Build Ubuntu 22.04 BOS Eagle-N A0 runtime image:
docker build -f docker/Dockerfile.bos-a0 -t bos-a0-dev:ubuntu22.04 docker/

# Inside the image, build tt-metal-e2 (creates ~/experiments/BOS/tt-metal-e2/python_env)
# and install METEOR-2 server dependencies:
docker run --rm -it \
  -v ~/experiments/BOS/tt-metal-e2:/workspace/tt-metal-e2 \
  -v "$(pwd)/meteor2:/workspace/meteor2:ro" \
  -w /workspace/tt-metal-e2 \
  bos-a0-dev:ubuntu22.04 bash -lc '
    ./build_metal.sh --build-all &&
    ./create_venv.sh &&
    ./python_env/bin/pip install -r /workspace/meteor2/requirements-server.txt
  '
```

### 3. Pull Stock Autoware Image (No CUDA Required)

```bash
docker pull ghcr.io/autowarefoundation/autoware:universe-humble-2.0.0
```

*(Note: `run_demo.sh` also auto-pulls this image if missing.)*

---

## Directory Layout

| Path | Description |
| --- | --- |
| `scripts/serve_meteor2.sh` | Server lifecycle manager (`preflight`, `start`, `stop`, `status`, `health`, `smoke`, `bench`, `logs`) |
| `scripts/download_kitscenes.py` | KITScenes Multimodal (`KIT-MRT/KITScenes-Multimodal`) HTTP-Range downloader & 7→8 camera rig adapter (default scene: `kitscenes_frankfurt`) |
| `scripts/run_demo.sh` | One-command native Autoware RViz2 launcher (defaults to `kitscenes_frankfurt` in infinite loop with display-sleep inhibit; supports `--once`, `--x11`, `--record`, `--use-route`, `--scenes`) |
| `scripts/meteor2_autoware_node.py` | ROS 2 Humble node publishing native Autoware topics & calling `POST /predict` |
| `scripts/meteor2_rviz_lib.py` | Scene loader, METEOR-2 kinematics, 30 Hz Catmull-Rom TF, decoders, annotators, `.dae` decimator & `.rviz` generator |
| `scripts/download_demo_scenes.py` | Optional downloader for TIER IV scenes (`AutowareFoundation/meteor-demo-scenes@v1.0`) |
| `config/cyclonedds_loopback.xml` | Isolated loopback CycloneDDS config for the Autoware container |
| `config/rviz_dark.qss` | Dark Autoware Qt stylesheet for native RViz2 |
| `meteor2/tt_meteor2/` | Wave 1–4I optimized METEOR-2 BOS Eagle-N A0 inference package, 40+ Tensix kernels (`rb3 v5`, `mega_*`, `ekp_*`, `gf_*`, `u8_to_bf16_dm`), AVX-512 native post-processing, `smoke_test.py`, calibration presets, and CPU reference parity fixture |
| `meteor2/models/` | METEOR-2 `LightweightModule` helper |
| `meteor2/scripts/bos_bench.py` | Standalone BOS A0 accuracy, determinism, and latency benchmark |
| `meteor2/requirements-server.txt` | Python dependencies for `tt-metal-e2/python_env` |
| `docker/Dockerfile.bos-a0` & `docker/deps/` | Ubuntu 22.04 BOS Eagle-N A0 container image definition and `tt-metal-e2` dependency installer |
| `host/setup_evo_x3_host.sh` | One-time GMKtec EVO-X3 host setup script (GRUB, hugepages, DKMS, udev) |
| `patches/bos-kmd-blackholeplus-makefile.patch` | Linux 7.0 KMD build fix (`EXTRA_CFLAGS` → `ccflags-y += -DBLACKHOLEPLUS`) |

---

## Hard Safety Rules (BOS Eagle-N A0 over OCuLink)

1. **NEVER run `assert_npu_reset`.** It triggers an unrecoverable PCIe link drop on EVO-X3 OCuLink requiring a full cold power cycle.
2. **NEVER run two NPU processes concurrently.** `serve_meteor2.sh` inspects `/dev/bos/0` and running Docker containers and refuses to start (`exit 3`) if another process holds the chip.
3. **NEVER use `kill -9` or `docker kill`** on the inference server. Always stop cleanly with `./scripts/serve_meteor2.sh stop` (`docker stop -t 30` / `SIGTERM`) so UMD releases TLBs and command queues cleanly.
4. **NEVER add `pci=noats` to GRUB.** It causes OCuLink DMA deadlocks on EVO-X3 (`preflight` explicitly rejects it).
5. **NEVER change `1 - noc_index`** in BOS BlackholePlus NoC dispatch paths.

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `download_kitscenes.py` exits 2: `No Hugging Face token found` | `KIT-MRT/KITScenes-Multimodal` is a gated HF dataset | Run `hf auth login` (or `export HF_TOKEN=...`) with an account accepted on Hugging Face |
| `serve_meteor2.sh start` exits 3: `another process owns /dev/bos/0` | Another container (e.g. `bos_a0_dev`) or host process has `/dev/bos/0` open | Stop the incumbent process gracefully with `SIGTERM` (e.g. `docker exec bos_a0_dev pkill -TERM -f '[u]vicorn.*tt_meteor2'`), verify with `./scripts/serve_meteor2.sh preflight`, then retry |
| RViz2 fails to open window on Wayland / XWayland | XWayland auth cookie missing or unreadable | Run `xhost +local:root` once in the desktop session, or verify `DISPLAY=:0` and `/run/user/$(id -u)/.mutter-Xwaylandauth.*` |
| Slow / garbled OpenGL if `--gl dri` is used on EVO-X3 | Ubuntu 22.04 Mesa inside `autoware:universe-humble-2.0.0` lacks AMD Strix Halo (Radeon 8060S) `radeonsi` support | Keep the default `--gl auto` (`LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=12`), which renders RViz2 at ~30 fps on Ryzen AI Max+ 395 AVX-512 |
| RTT > 200 ms or frames skipped during live RViz2 | Another HTTP client (e.g., a separate web viewer) is simultaneously sending `POST /predict` to `:20000` | Pause/stop the other client so RViz2 has uncontended access to `:20000` (uncontended `device_ms` p50 is ~98.6 ms, RTT p50 is ~121 ms) |
| Custom `tt-metal-e2` or HF cache path | Installed outside `~/experiments/BOS/` | Pass `--tt-metal-dir DIR` / `--hf-cache-dir DIR` or set `BOS_TT_METAL_DIR` / `BOS_HF_CACHE_DIR` |
