# Phase 0: Autoware on the RTX 5090

Part of the Phase 0 record, see `README.md` for the overall status.

| Part | Content |
| --- | --- |
| 1 | Base image, the `run.sh` launcher, the DDS workaround, GPU checks (A1) |
| 2 | TensorRT 10.8 engines on sm_120: do they build and run? (A2) |
| 3 | Pinned overlay build of autoware_universe `9ceaccf` / autoware_launch `f8385426` (A3) |
| 4 | The three simulator configurations and the baseline numbers (A4) |
| 5 | Independent verification and the fixes that followed (A5) |

## Part 1. Base image and launcher (A1)

Status: done. Everything below was observed on Machine 1 (RTX 5090, driver 580.126.18, rootless Docker 28.5.2) on 2026-11-20. Logs are under `~/ttaw-phase0/logs/a1_*.log`.

### 1. Result in one paragraph

The stock Autoware image `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0` is pulled and verified, `scripts/autoware/run.sh` is the single launcher for every later stage, and the GPU is usable from inside the container for CUDA, TensorRT and OpenGL. One real blocker was found and handled: the image's stock CycloneDDS config makes every ROS 2 node fail on this host because `net.core.rmem_max` is 212992 and cannot be raised from a rootless container. `run.sh` detects this and switches to a relaxed config shipped in the repo. An optional `sudo sysctl` removes the workaround (section 6).

### 2. Image facts

| Item | Value |
| --- | --- |
| Tag | `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0` |
| Index digest | `sha256:0a807380408cae0f336f10016043417caffc3eb3dbb2528a657cee5f26f3612c` (linux/amd64 + linux/arm64) |
| amd64 manifest | `sha256:5443f9c56c361e45e480042a3ac38174ef40b499e549c4f2f7b654106f8bed7b`, 30 tar+gzip layers, 12.07 GB compressed |
| Image id | `sha256:75e7721965fd8efb07bb70a98a4904436529f2447d11018d7cf884dbe342a9f3` |
| Loaded size | 23,862,919,824 B (23.9 GB) |
| Pull | 8 min 31 s (`~/ttaw-phase0/logs/a1_pull.log`), disk 407G -> 376G free |
| OS / ROS | Ubuntu 22.04.5, ROS humble, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` |
| Toolchain | Python 3.10.12, gcc 11.4.0, cmake 3.22.1, colcon, ccache, nvcc 12.8.93 |
| TensorRT | libnvinfer10 / plugin10 / onnxparsers10 10.8.0.43 (+dev headers) |
| Not present | cuDNN, `trtexec`, python `tensorrt`, `onnxruntime` |
| Entrypoint | `/docker-entrypoint.sh`, `USER root`, WORKDIR `/home/aw` |
| GPU inside | RTX 5090, compute 12.0, driver 580.126.18 (CUDA 13.0 driver API, 12.8 runtime) |

#### Autoware content

- `/opt/autoware` is flat: one prefix per package, 502 directories, 1.7 GB. `ros2 pkg list` shows 796 packages, 370 of them `autoware_*`.
- Versions from `package.xml`: universe packages are **0.53.0** (not 0.53.1): `autoware_diffusion_planner`, `autoware_lidar_centerpoint`, `autoware_tensorrt_yolox`, `autoware_tensorrt_plugins`, `autoware_tensorrt_common`, `autoware_tensorrt_classifier`, `autoware_traffic_light_*`, `autoware_launch`, `autoware_tensorrt_bevformer`, `autoware_tensorrt_bevdet`, `autoware_bevfusion`, `autoware_ptv3`, `autoware_lidar_frnet`, `sample_vehicle_launch`, `sample_sensor_kit_launch`. `autoware_core` is 1.10.0, `autoware_simple_planning_simulator` 1.1.0.
- The universe **source is not in the image**: no `.cpp`/`.cu` for the diffusion planner, no `.git`, no `*.repos`. Only install trees with headers.
- The prebuilt `autoware_diffusion_planner` already has `model.backend` (`tensorrt|ort_cpu|ort_cuda|ort_tensorrt`), `model.type: multi_step`, `base_model_directory: $(var data_path)/diffusion_planner/v5.0`, a `build_only` launch arg and `plugins_path` pointing at `autoware_tensorrt_plugins/plugins/libautoware_tensorrt_plugins.so`. Equality with commit 9ceaccf is settled in part 3 (12 packages differ, none of them the planner or CenterPoint).
- Launch files default `data_path` to `$(env HOME)/autoware_data/ml_models`.

#### CUDA architectures

- The prebuilt CUDA libraries (centerpoint, yolox preprocess, `libcuda_ops.so`, frnet, ptv3, bevfusion, ...) contain ELF `sm_75, sm_86, sm_87, sm_89, sm_101, sm_120` and PTX `sm_120`. Native Blackwell SASS is already there. `libbevdet_vendor.so` is `sm_52` only (driver JIT).
- The image sets `CMAKE_CUDA_ARCHITECTURES=86;87;89;90;110`. CMake does not read that env var, and nvcc 12.8 rejects `sm_110`. A plain CMake CUDA project in the image gets `[52]`. With `CUDAARCHS=120` or `-DCMAKE_CUDA_ARCHITECTURES=120` it becomes `[120]` and nvcc gets `--generate-code=arch=compute_120,code=[compute_120,sm_120]`. `run.sh` exports `CUDAARCHS=120`.

#### Engine caching

TensorRT engines are written next to the ONNX files, e.g. CenterPoint `pts_voxel_encoder.engine` and `pts_backbone_neck_head.engine` (fp16) in `data_path/lidar_centerpoint/base/`. Because `run.sh` mounts `$AUTOWARE_DATA` at `/root/autoware_data`, engines persist on the host. They are bound to GPU architecture and TensorRT 10.8, so do not move them between machines. The nodes have `build_only:=true` to build and exit. `*.engine` is already in `.gitignore`.

### 3. Launcher: `scripts/autoware/run.sh`

```
scripts/autoware/run.sh [--name ttaw-<x>] [--gpu|--no-gpu] [--x11] [--net NET] [--ws DIR]
                        [--rm|--detach|--exec] [--image IMG] [-e K=V]... [-v SRC:DST[:opts]]...
                        [--dry-run] [-- cmd args...]
```

| Option | Meaning |
| --- | --- |
| `--name` | Must match `^ttaw-...`. Default `ttaw-aw-<pid>`. |
| `--gpu` (default) / `--no-gpu` | GPU through CDI `nvidia.com/gpu=all` + `NVIDIA_DRIVER_CAPABILITIES=all`, or no GPU device at all (stronger than `CUDA_VISIBLE_DEVICES=""`). |
| `--x11` | Mount `/tmp/.X11-unix`, pass `DISPLAY`, `QT_X11_NO_MITSHM=1`, and `XAUTHORITY` (read-only) if set. |
| `--net` | Default `ttaw`, a user-defined bridge, created on demand (race-safe). Other `ttaw*` names are auto-created; `host`, `none`, `bridge` are allowed. |
| `--ws` | Default `$TTAW_HOME/aw_ws`, mounted at `/ws`, also the working dir. `/ws/install/setup.bash` is sourced after `/opt/ros/humble` and `/opt/autoware` when present. |
| `--rm` (default) | Foreground, container removed on exit, exit code of the command is propagated. |
| `--detach` | Background, container kept after exit (`docker logs` works), a stale stopped container with the same name is replaced, a running one is an error. With no command it idles (`sleep infinity`). |
| `--exec` | Run the command inside the running container given by `--name`, with the same environment wrapper. |
| `-e`, `-v` | Extra env / bind mounts, applied last so they win over defaults. |

Typical use:

```
scripts/autoware/run.sh -- nvidia-smi
scripts/autoware/run.sh --x11 -- rviz2
scripts/autoware/run.sh --detach --name ttaw-aw-sim -- ros2 launch autoware_launch planning_simulator.launch.xml ...
scripts/autoware/run.sh --name ttaw-aw-sim --exec -- ros2 topic list
docker logs ttaw-aw-sim ; docker stop ttaw-aw-sim
```

#### What the container looks like

- Real rootless Docker only; the podman shim on the default PATH is refused.
- Runs as root inside, which is the host uid 1000 in rootless Docker. Verified: files created under the `/ws` and `/root/autoware_data` mounts show `1000 1000` on the host.
- Entry is `--entrypoint /bin/bash -c <wrapper>`: enable multicast on `lo`, source ROS, Autoware and the overlay, then `exec` the command. The stock `docker-entrypoint.sh` is bypassed on purpose: it drops to user `aw` (uid 1000 in the container, a subuid on the host), which gets `Permission denied` on host-owned bind mounts, and its sysctls fail.
- Mounts: `$AUTOWARE_DATA` -> `/root/autoware_data`, `--ws` -> `/ws`, `$TTAW_HOME/ccache` -> `/ccache` (`CCACHE_DIR`), `$TTAW_DATA` -> `/ttaw_data`.
- Env defaults: `HOME=/root`, `ROS_LOG_DIR=/ws/ros_log` (logs persist on the host), `CUDAARCHS=120` (`TTAW_AW_CUDA_ARCH` to change).
- Limits: `--init`, `--shm-size 8g` (`TTAW_AW_SHM`), `--ulimit nofile=1048576:1048576`, `--stop-timeout 30`. No `--privileged`. One extra capability, `NET_ADMIN`, scoped to the container's own netns.

#### Tuning inside the container netns (all without sudo)

| Item | Result |
| --- | --- |
| `--cap-add NET_ADMIN` + `ip link set lo multicast on` | works; `lo` shows `MULTICAST` |
| `--sysctl net.ipv4.ipfrag_time=3 --sysctl net.ipv4.ipfrag_high_thresh=134217728` | accepted, read back 3 / 134217728 in the container, host unchanged |
| `net.core.rmem_max` | not possible: `/proc/sys/net/core/rmem_max` does not exist in the container netns and Docker rejects `--sysctl net.core.rmem_max` |
| `--ulimit memlock=-1`, `--ulimit rtprio=99` | refused by the daemon's hard limits; default memlock is already ~16 GB |

### 4. The DDS blocker and the workaround

The image pins CycloneDDS to `lo` (`/home/aw/cyclonedds.xml`) and asks for `SocketReceiveBufferSize min=10MB`. On this host `net.core.rmem_max` is 212992, so every ROS 2 process dies:

```
ros2: failed to increase socket receive buffer size to at least 10485760 bytes, current is 425984 bytes
[rmw_cyclonedds_cpp]: rmw_create_node: failed to create domain, error Error
```

Without NET_ADMIN, CycloneDDS also reports `selected interface "lo" is not multicast-capable: disabling multicast`.

`scripts/autoware/cyclonedds_ttaw.xml` is the stock config with `SocketReceiveBufferSize min="128kB" max="10MB"`. `run.sh` mounts it at `/etc/ttaw/cyclonedds.xml` and sets `CYCLONEDDS_URI` when the host `rmem_max` is below 5242880, printing one note on stderr. After `sudo sysctl -w net.core.rmem_max=2147483647` it uses the stock config again by itself. Override with `TTAW_AW_DDS=stock|relaxed|auto`, silence with `TTAW_AW_QUIET=1`.

Measured with the relaxed config (rclpy pub/sub inside one container):

- RELIABLE, 1.5 MB at 10 Hz: 110 of 119 sent received (subscriber starts 1 s late).
- BEST_EFFORT, 2.5 MB at 10 Hz: 84 received with the ipfrag sysctls, 87 without, out of ~110 possible. The ipfrag tuning made no measurable difference; it is kept as the documented setting.

Consequences: DDS stays inside one container (`lo` only), so several processes should use `--detach` + `--exec`, not several containers. `--net host` is accepted but then neither NET_ADMIN nor `--sysctl` is applied and the host `lo` has no multicast, so the stock DDS config does not work there (untested).

### 5. GPU verification (from inside the container)

Run: `scripts/autoware/probe_image.sh --x11 | tee ~/ttaw-phase0/logs/a1_probe_image.log`.

- CUDA (`probe/cuda_probe.cu`): device RTX 5090, cc 12.0, driver API 13000, runtime 12080. Native `sm_120` build: `binaryVersion=120`, saxpy over 1,048,576 elements 0 mismatches. PTX-only build (`compute_90`): `ptxVersion=90`, `binaryVersion=120` (driver JIT), also PASS.
- TensorRT (`probe/trt_probe.cpp`): `getInferLibVersion=100800`. A 1x1-conv + ReLU network builds (0.64-0.67 s fp32, 1.43 s fp16), serializes, deserializes and runs with `max_abs_err=0`.
- Autoware plugin library: `IPluginRegistry::loadLibrary(.../libautoware_tensorrt_plugins.so)` succeeds and registers 11 IPluginV3 creators: Argsort, QuickCumsumCuda, GetIndicePairsImplicitGemm, GetIndicePairs, ImplicitGemm, IndiceConv, MultiScaleDeformableAttentionPlugin, RotatePlugin, SegmentCSR, SelectAndPadPlugin, CustomUnique. Resolved in part 2: the Diffusion Planner engines use no Autoware plugin at all, and the two plugins that were exercised (Argsort, MSDA) run correctly on sm_120.
- Graphics (`run.sh --x11`, DISPLAY `:1`): GLX client and server vendor NVIDIA, direct rendering Yes, `GL_RENDERER NVIDIA GeForce RTX 5090/PCIe/SSE2`, `GL_VERSION 4.6.0 NVIDIA 580.126.18`; `rviz2` logs `OpenGl version: 4.6 (GLSL 4.6)`. `/etc/vulkan/icd.d/nvidia_icd.json` present. With `--no-gpu --x11` the client falls back to Mesa llvmpipe (GL 4.5, software). The image has no `glxinfo`; `probe/glx_probe.c` replaces it.

### 6. Open items

- Host change, required for a reliable logging simulator (known problem 1): `sudo sysctl -w net.core.rmem_max=2147483647`, persisted with `echo 'net.core.rmem_max=2147483647' | sudo tee /etc/sysctl.d/99-ttaw-dds.conf`. The planning simulators and the TT servers do not need it.
- Universe 0.53.x in the image vs commit 9ceaccf: resolved in part 3 (`autoware_diffusion_planner` and `autoware_lidar_centerpoint` are unchanged, 12 packages differ).
- The stock planning simulator was started headless as a smoke test (`planning_simulator.launch.xml map_path:=/root/autoware_data/maps/sample-map-planning vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit rviz:=false`): 108 nodes, 563 topics after 75 s, no dead processes and no DDS errors (`~/ttaw-phase0/logs/a1_smoke_planning_sim.log`). No pose or route was driven.
- `docker network connect ttaw <tt-server>` for a running TT container works (verified, see `tt.md` part 4); `--net host` is untested.

### 7. Files

```
scripts/autoware/run.sh                  launcher (do not edit from later stages)
scripts/autoware/cyclonedds_ttaw.xml     relaxed CycloneDDS config used when host rmem_max is small
scripts/autoware/probe_image.sh          host-side wrapper: facts + GPU compute + optional GL probe
scripts/autoware/probe/collect_facts.sh  runs inside the container
scripts/autoware/probe/cuda_probe.cu     CUDA kernel check (native and PTX JIT)
scripts/autoware/probe/trt_probe.cpp     TensorRT build/run check + plugin library load
scripts/autoware/probe/glx_probe.c       GLX renderer query
```

## Part 2. TensorRT on sm_120 (A2)

**Verdict: yes.** TensorRT 10.8.0.43 (CUDA 12.8 runtime, driver 580.126.18) builds and runs every engine that Autoware needs on the RTX 5090 (compute capability 12.0). I used only the prebuilt 0.53 packages in `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0` and the ML bundles under `$AUTOWARE_DATA/ml_models`. The packages' launch and param files are identical to universe `9ceaccf`. The risk flagged in the plan (IPluginV3 plugins on Blackwell with TensorRT 10.8) did not materialise:

- The four required models use no `autoware_tensorrt_plugins` operator. The Diffusion Planner v5.0 ONNX files contain only standard opset-20 ops. The planner node loads the plugin library anyway (`plugins_path`), and it loads fine.
- Two of the library's IPluginV3 plugins that I ran through TensorRT on sm_120 gave correct results: `Argsort` (exact match with `numpy.argsort`) and `MultiScaleDeformableAttentionPlugin` (relative L2 7e-8 against a numpy reference).
- The TensorRT 10.9 / nvcr.io fallback was not needed.

### How it was done

- Engines are built by the packages' own nodes with `build_only:=true`, as `ros2 launch ... build_only:=true` inside the container started by `scripts/autoware/run.sh` (GPU through CDI, `CUDA_VISIBLE_DEVICES` unset). Engines are cached next to the ONNX files (`<stem>_batch1_fp32.engine` for the planner, `pts_*.engine` for CenterPoint, `<stem>.engine` for YOLOX and the traffic-light models) plus a `.json` layer profile. They depend on the GPU and the TensorRT version: never copy or commit them.
- The image has no `trtexec`, so I wrote two small replacements, compiled in the container: `probe/trt_bench.cpp` (`--loadEngine` timing with CUDA events, CUDA-graph mode, input/output dump) and `probe/trt_build.cpp` (ONNX to engine with TF32, fp16 and plugin options, for diagnosis only).
- Latency is the mean GPU time of 300 `enqueueV3` runs after a 1.5 s warm-up (the GPU idles at ~300 MHz), with random inputs. These networks have static shapes, so this is data-independent. Correctness was checked against onnxruntime on the CPU in fp32 with identical inputs (`probe/compare_ort.py`).
- Each node was also run live: the planner inside the planning simulator, CenterPoint on a real KITTI Velodyne scan, YOLOX on a real PandaSet front-camera frame (`probe/rt_feed.py`). The nodes' own timing topics give in-node latency.

### Results (RTX 5090, sm_120, TensorRT 10.8.0.43)

| Engine | Precision | Build time (engine generation / wall) | Size | GPU latency mean (CUDA graph) | Status |
|---|---|---|---|---|---|
| DP v5.0 encoder | fp32 (TF32 default) | 16.5 s / 33.7 s for all three DP engines | 36.9 MB | 2.040 ms (1.787) | built, runs, rel-L2 9e-4 vs ORT (TF32) |
| DP v5.0 decoder | fp32 (TF32) | 3.7 s | 31.4 MB | 0.350 ms (0.282) | built, runs, rel-L2 8e-4 vs ORT (TF32) |
| DP v5.0 turn indicator | fp32 | 0.11 s | 43.8 kB | 0.012 ms (0.006) | built, runs, rel-L2 1e-7 |
| CenterPoint base: voxel encoder | fp16 | 0.95 s / 28.7 s for both | 18.2 MB | 0.518 ms (fixed 40000 pillars) | built, runs, rel-L2 7e-4 |
| CenterPoint base: backbone+head | fp16 | 17.9 s | 12.0 MB | 1.602 ms (1.568) | built, runs, rel-L2 <= 1.2e-2 |
| CenterPoint tiny: voxel encoder | fp16 | 0.97 s / 28.6 s for both | 18.4 MB | 0.521 ms | built, runs, rel-L2 6e-4 |
| CenterPoint tiny: backbone+head | fp16 | 15.6 s | 11.9 MB | 0.506 ms (0.449) | built, runs, rel-L2 <= 1.2e-2 |
| YOLOX s-plus seg16cls (960x960) | int8, fixed range [0,6], no calibration images | 292 s / 299 s | 21.6 MB | 1.544 ms (1.280) | built, runs, 27 ROIs on a real frame; numerics differ from fp32 by design (see below) |
| YOLOX s-plus seg16cls | fp16 (comparison, separate ONNX copy) | 168 s / 174 s | 36.7 MB | 1.909 ms | built, runs, rel-L2 1.4e-2 on a real frame |
| YOLOX-tiny (608x960) + EfficientNMS_TRT | fp16 | 198 s / 204 s | 14.9 MB | 0.630 ms | built, runs, 33 ROIs; no ORT reference possible |
| Traffic-light fine detector (yolox-s, batch 6, 416) | fp16 | 228 s / 235 s | 23.7 MB | 0.817 ms | built, runs, rel-L2 3.7e-3 |
| Traffic-light car classifier (mobilenetv2, b6) | fp16 | 35.9 s / 45.0 s | 6.7 MB | 0.248 ms | built, runs, rel-L2 3.5e-4 |
| Traffic-light pedestrian classifier (b6) | fp16 | 32.5 s / 39.3 s | 6.3 MB | 0.247 ms | built, runs |

Full cold cache: about 15 minutes wall time. The conv nets (YOLOX family) dominate; the transformer planner builds in 34 s. Warm starts with cached engines take 3.8-4.0 s per node. Builds are not bit-reproducible (the CenterPoint base head came out as 12.46 MB and 11.99 MB in two builds; latency varies by about 3%).

### Live node runs

| Node | Setup | Result |
|---|---|---|
| Diffusion Planner | planning simulator headless, `planning_setting:=diffusion_planner`, initial pose + goal on sample-map-planning | `candidate_trajectories` at 10.000 Hz; node `inference_time_ms` median 8.67 ms (mean 8.73, max 10.64, n=311); `processing_time_ms` median 12.01 ms. With `use_cuda_graph: true`: 7.65 ms and 10.97 ms |
| CenterPoint base | KITTI-04 Velodyne scan, 122,909 points | ~14 objects per frame; `processing_time_ms` median 3.23 ms |
| CenterPoint tiny | same scan | ~12 objects per frame; median 2.03 ms |
| YOLOX s-plus int8 | real front-camera frame | 27 ROIs per frame; median 10.18 ms |
| YOLOX tiny fp16 | same frame | 33 ROIs per frame; median 2.40 ms |

One diffusion-planner cycle is the encoder once, then 11 decoder calls (10 DPM-solver steps, order 2: 1 + 1 + 8 + 1; derived from the source, not counted at runtime), then the turn-indicator net. The engine-only sum is 2.04 + 11 x 0.350 + 0.012 = **5.9 ms** (CUDA graph: 4.9 ms). The node's `inference_time_ms` (8.67 ms) adds the host-side work: eleven 416 kB copies each way, the CPU solver math and guidance. This is the number to compare with a TT server round trip. Strict fp32 without TF32 costs encoder 2.43 ms and decoder 0.438 ms.

### Findings that matter for later stages

1. **fp32 means TF32 here.** TensorRT enables TF32 tensor-core math for fp32 networks by default on this GPU class. The planner engines therefore differ from fp32 ONNX Runtime by relative L2 of about 9e-4. I confirmed it by rebuilding the encoder and decoder with TF32 disabled: 5e-7 and 1e-6. The engines are not miscompiled.
2. **YOLOX int8 is a fixed-range engine.** `yolox_s_plus_opt.param.yaml` sets `precision: int8` with `clip_value: 6.0`, so the node assigns the same dynamic range to every tensor and skips calibration (the log says "User provided dynamic ranges for all network tensors. Calibration skipped."). The shipped `*.EntropyV2-calibration.table` has 298 of 299 tensors at 6.0/127 and the input at 255. So int8 accuracy is what that table gives. Against fp32 ONNX Runtime on a real frame the int8 outputs differ by cosine 0.94 (detections) and 0.78 (segmentation), while fp16 is at rel-L2 1.4e-2. I did not run an experiment to separate this from a possible int8 kernel problem on sm_120. The fp16 comparison engine needed a copy of the ONNX, because YOLOX engines are named after the ONNX stem only and an int8 and an fp16 engine of the same model would overwrite each other.
3. **Plugins.** `libcuda_ops.so` has native sm_120 SASS. The planner, CenterPoint, YOLOX and traffic-light ONNX files need no autoware plugin (YOLOX tiny uses the built-in `EfficientNMS_TRT`, which works). Only 2 of 11 plugin creators were exercised, both in fp32; the sparse-conv and BEV plugins used by bevfusion, bevdet and ptv3 were not, since no such ONNX models are in the data set.
4. **`planning_setting:=diffusion_planner` needs `ros-humble-demo-nodes-cpp`.** `autoware_planning_launch` 0.53 starts a `demo_nodes_cpp/parameter_blackboard` node that the image does not contain, and the launch aborts. Installing it with `apt-get` as container-root works without sudo (the smoke script does it in its ephemeral container). A long-lived container or a derived image needs it too.
5. **Overlay precedence.** `run.sh` sources `/ws/install/setup.bash` after `/opt/autoware`, so once the pinned overlay exists in `aw_ws` its packages (centerpoint, diffusion_planner, autoware_launch, ...) win. The A2 scripts use a private empty workspace (`$TTAW_ENGINE_WS`) so they exercise the prebuilt packages only.
6. **CenterPoint input format.** The node requires `PointXYZIRC` clouds (x y z float32, intensity u8, return_type u8, channel u16, point_step 16).

### Caveats

- The perception runs used a KITTI HDL-64 scan (shifted +1.7 m in z) and a PandaSet frame rather than the Autoware sample rosbag (raw VelodyneScan packets); detections were not scored. The planner's trajectory was not judged for driving quality (ego stationary, not engaged).
- Latency was measured on a GPU that also drives the desktop (about 0.5 GiB used at idle); the benchmark warms the GPU first and was run with nothing else on it.
- No test with several engines or nodes sharing the GPU concurrently.

### Reproduce

```
scripts/autoware/build_trt_engines.sh [--models dp,centerpoint,centerpoint_tiny,yolox,yolox_tiny,tlr] [--force] [--bench]
scripts/autoware/smoke_dp_planning_sim.sh [--cuda-graph]     # planner inside the planning simulator, ~3 min
scripts/autoware/plugin_selftest.sh                          # Argsort + MSDA plugins vs numpy, ~20 s
```

`build_trt_engines.sh` is idempotent (it skips models whose engines exist and are newer than the ONNX), logs to `$TTAW_HOME/logs/`, and with `--bench` prints the latency of every selected engine. The probes live in `scripts/autoware/probe/` (`trt_bench.cpp`, `trt_build.cpp`, `compare_ort.py`, `rt_feed.py`, `rt_topic_stats.py`, `plugin_tests.py`, `psim_dp_inner.sh`).

## Part 3. Pinned overlay build (A3)

### What is pinned, and why

The TT-ported packages were written against `autoware_universe` commit `9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd` (main, 2026-10-07; not a release, no `autoware.repos` pins it). The container has a prebuilt Autoware (`ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0`, image id `sha256:75e7721965fd`) in `/opt/autoware`. The pin therefore lives in an overlay colcon workspace on top of that image.

| Component | Pin | Where it comes from |
| --- | --- | --- |
| autoware_universe | `9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd` | overlay, source build (55 packages with the launch repo, see below) |
| autoware_launch repo | `f8385426f76769c2c6b7701f20705408bd9e9ff0` | overlay; the last launch commit before the `pose_initialization_requester` rename, which would break universe at 9ceaccf |
| autoware_core | 1.10.0 | image, prebuilt, not imported (a source build of core 1.10.0 on humble breaks `autoware_qp_interface` through proxsuite 0.8.3 / libcereal; fixed only in core 1.10.1) |
| everything else (msgs, utils, externals, nebula, ...) | as in `autoware.repos@2.0.0` | image |

`scripts/autoware/phase0.repos` is `autoware.repos@2.0.0` (commit `6f91fff`) with exactly those two overrides. Every entry is a tag or a full commit hash; all tags were checked to resolve with `git ls-remote`. `scripts/autoware/underlay-2.0.0.repos` is the unmodified base manifest, i.e. what the image was built from. `diff` of the two shows the two overrides.

### The surprise: the image already is (almost) 9ceaccf

The image's universe packages carry version `0.53.0` and the manifest says `0.53.1`, so I checked what the image really contains. I hashed all 28,036 installed `share/` and `include/` files in `/opt/autoware` and compared them with the git blobs of both revisions:

- universe: 2,094 installed files equal the blobs of tag `0.53.1`, 0 mismatches; 8 files differ from 9ceaccf;
- launch: 462 files equal tag `0.53.0`, 0 mismatches; 33 differ from `f838542`;
- the image contains `autoware_pose_initialization_requester` and `autoware_bluetooth_monitor`, which exist in 0.53.1 but not in 9ceaccf.

So the underlay is exactly 0.53.1 / 0.53.0. And 9ceaccf is not newer than 0.53.1: tag `0.53.1` (2026-10-19) is a release-branch commit with backports, 9ceaccf is main from 2026-10-07. The diff between them is only 81 files, and `autoware_diffusion_planner`, `autoware_lidar_centerpoint`, `autoware_tensorrt_*` are not in it. **The prebuilt TensorRT planner and CenterPoint already contain the 9ceaccf code**; the overlay is needed to carry Phase 1 edits and to prove the pin compiles, not to change the baselines.

Packages whose content differs from the underlay (12; CHANGELOG, `*.md`, `docs/` and version-only `package.xml` changes are ignored):

| Package | Change 0.53.1 -> 9ceaccf |
| --- | --- |
| `autoware_automatic_pose_initializer` | new package; replaces `autoware_pose_initialization_requester` (renamed in the 0.53.1 backport, not yet on main) |
| `autoware_localization_launch` (launch repo) | `util.launch.xml` starts the automatic pose initializer instead of the requester |
| `autoware_autonomous_emergency_braking` | fix #13437 (closest approach while both vehicles brake) |
| `autoware_minimum_rule_based_planner`, `autoware_trajectory_modifier` | `surround_obstacle_stop` code, param, schema |
| `autoware_motion_velocity_obstacle_velocity_limiter_module` | forward projection / trajectory preprocessing |
| `autoware_pointcloud_preprocessor` | blockage_diag (header, node, launch) |
| `autoware_traffic_light_visualization` | ROI visualizer refactor |
| `autoware_evaluation_adapter`, `autoware_redundancy_adapi_switcher`, `autoware_carla_interface`, `autoware_radar_objects_adapter` | launch / message handling; the radar change is test-only |
| (absent at 9ceaccf, stays in the underlay) | `autoware_bluetooth_monitor`, `autoware_pose_initialization_requester` |

### Strategy: delta build with a closure proof

`scripts/autoware/build_overlay.sh` builds only what differs and what depends on it:

1. **changed**: the two repos are imported shallow at their pins; the underlay revision of each is fetched (`git fetch --depth 1`, tags `0.53.1` / `0.53.0`) and `git diff --no-renames --name-status` is mapped to packages by `package.xml` location.
2. **closure**: every package that depends (build, build_export, exec) on a changed package, transitively, over the overlay sources and the 502 underlay packages. Result: 12 changed + 23 reverse dependencies = 35. Cross-checks: `colcon list --packages-above <12 changed>` gives the same 35 with an empty difference both ways; 19 underlay packages mention a changed package in their `package.xml`, and all 19 have a source in the overlay. The plan aborts if a closure member exists only in the underlay (source not imported).
3. **pinned**: `autoware_diffusion_planner`, `autoware_lidar_centerpoint` and the whole launch repo (32 small packages), so that `ros2 pkg prefix` resolves them to `/ws/install` even though they are unchanged. 55 packages in total (20 beyond the closure).

A full build of the 284 source packages was not needed and was not run (`--mode full` exists as an escape hatch).

Build settings: `colcon build --packages-select <55> --parallel-workers 8 --continue-on-error --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`, `MAKEFLAGS=-j6`, `nice -n 10`, no GPU in the container, `CUDAARCHS=120` from `run.sh`. The build runs with the overlay's own `/ws/install` stripped from the environment.

Other steps in the script: `rosdep check` with the underlay package names as skip keys (everything was satisfied, no apt), a fingerprint (`overlay_fingerprint.txt`: each overlay package with version, repo commit, clean/dirty, why it is in the overlay, prefix) and a verification (repo HEADs equal the pins; fingerprint equals plan; all 55 resolve to `/ws/install`; no stale installed package shadows the underlay; 448 other packages still resolve to `/opt/autoware`; `ros2 pkg prefix` of `autoware_diffusion_planner`, `autoware_lidar_centerpoint`, `autoware_launch` is `/ws/install/...`).

### Result

- Cold build: **7 min 9 s** of colcon time (8 workers x `-j6`, ccache cold), 466 s for the whole script. Slowest: `autoware_trajectory_modifier` 3m35s, `autoware_pointcloud_preprocessor` 2m27s, `autoware_cuda_pointcloud_preprocessor` 2m22s, `autoware_minimum_rule_based_planner` 2m13s, `autoware_probabilistic_occupancy_grid_map` 2m04s, `autoware_diffusion_planner` 1m18s, `autoware_lidar_centerpoint` 1m28s. 0 failures.
- Re-run with nothing to do: 8 s colcon, 23-25 s total.
- Disk, `~/ttaw-phase0/aw_ws` (`du -sh`): src 609 MB (universe 564, launch 46), build 496 MB, install 176 MB, log 103 MB (about 18 MB per run).
- 9ceaccf compiles against the prebuilt core 1.10.0 with no API drift in any of the 55 packages.
- CUDA: the overlay libraries carry cubins for sm_75/86/87/89/101/120 plus PTX 120, identical to the underlay copies. The CUDA packages set their own architecture list, so `-DCMAKE_CUDA_ARCHITECTURES=120` did not change it.
- Planner: overlay and underlay `libautoware_diffusion_planner_component.so` have the same size and 5977 exported symbols; they differ only in `cuda_check_error<char const (&)[N], int>` instantiations whose N is the length of the `__FILE__` path. Not byte-identical, source identical.
- Stock planning simulator started against the overlay (staging copy): 108 nodes, 563 topics, no dead process, same as the underlay run.

### Pitfalls hit

- `vcs import --skip-existing` crashes (vcs2l 1.1.7, `git.py:536`) on an existing checkout pinned to a commit hash. Only missing repos go through vcs now; existing ones are verified and, if the pin changed, moved only when the worktree is clean (a dirty one is refused, local Phase 1 edits are never overwritten).
- `rosdep install -r` exits 0 when keys cannot be resolved, so a launch-only manifest produced a "successful" overlay with a missing exec dependency. The check is now repeated and fatal.
- Tag pins were re-fetched on each run (no local tag); fixed.
- Plain `rosdep` on this tree cannot resolve core package names; the skip keys are the names in `/opt/autoware`.
- `colcon build` without `--packages-select` in this workspace would build all 284 checked-out packages; the long "packages are in the workspace but haven't been built" warnings are expected (those packages come from the underlay).
- The two removed packages stay visible from the underlay (`ros2 pkg prefix autoware_pose_initialization_requester` still works); nothing in the overlay launches them. Overlay launch packages report version 0.52.0 vs 0.53.0 in the underlay; ament resolves by prefix order, so this is harmless.
- ONNX Runtime is not in the image: `autoware_diffusion_planner` is compiled without the `ort_*` backends in the underlay and in the overlay (CMake warning). Only `model.backend:=tensorrt` works.
- The workspace was built in a staging directory and promoted with `mv` (`--promote-to`), because `run.sh` sources `/ws/install/setup.bash` on every container start and another stage was running with the same workspace mounted.
- Covered elsewhere: the TensorRT engine build and plugin check on sm_120 (part 2) and a GUI run with RViz (part 4).

### Reproduce

```
scripts/autoware/build_overlay.sh            # import, plan, rosdep, build, fingerprint, verify; ~/ttaw-phase0/aw_ws
scripts/autoware/build_overlay.sh --verify   # check only
scripts/autoware/run.sh -- ros2 pkg prefix autoware_diffusion_planner   # -> /ws/install/autoware_diffusion_planner
```

## Part 4. Simulators on the 5090 (A4)

Both standard Autoware simulators run on the RTX 5090 with TensorRT on the pinned overlay baseline (the logging simulator reliably only with the host `net.core.rmem_max` raised, see Known problems 1). Everything here ran inside the container `ttaw-aw-sim` (`scripts/autoware/run.sh`, real rootless Docker, GPU through CDI, `CUDA_VISIBLE_DEVICES` unset) on the overlay workspace built by `build_overlay.sh`: autoware_universe `9ceaccf`, autoware_launch `f8385426`. Every run writes a `provenance.txt`: `BASELINE: yes` only when all five checked packages (launch, planning launch, diffusion planner, CenterPoint, trajectory modifier) resolve to the overlay `/ws/install`; `NO` when any resolves to the image's `/opt/autoware`; `UNKNOWN` when a package was not found or the container did not start. Runs made before the R3 fix (most of the logs) were labelled with a weaker check (only the changed packages had to shadow the image); the two re-runs after the fix (stock planning short, logging at 1.0x) confirm that all five resolve to the overlay.

**Status.**
- Planning simulators: stock and Diffusion Planner both complete the routes (reproduced on the short route by the independent verifier; medium and long were run once each).
- Logging simulator: CenterPoint runs on the GPU, but this host is **flaky**: only 7 of 20 monitored starts were healthy for the author, and the independent verifier saw 0 of 7 at the original default `-r 0.2` and 3 of 4 at `-r 1.0` (details under "Known problems" and in part 5). The script default is now `-r 1.0`, and it reports an unhealthy run as such (exit 1) instead of printing numbers from it.

### Commands

```bash
# planning simulator, stock planner / Diffusion Planner; routes short, medium, long (nominal 91 / 237 / 430 m; the ego drove about 91 / 225 / 417 m)
scripts/autoware/run_planning_sim.sh --planner stock --route short
scripts/autoware/run_planning_sim.sh --planner diffusion_planner --route long
scripts/autoware/run_planning_sim.sh --planner diffusion_planner --route short --dummy-vehicle 60   # stationary car ahead
scripts/autoware/run_planning_sim.sh --planner diffusion_planner --cuda-graph                       # model.use_cuda_graph: true
scripts/autoware/run_planning_sim.sh --rviz --no-drive                                              # RViz on $DISPLAY, stack left running
# logging simulator with the sample rosbag
scripts/autoware/run_logging_sim.sh                                          # CenterPoint base, real time (-r 1.0, the default)
scripts/autoware/run_logging_sim.sh --rate 0.2                               # the rate the Autoware docs use; often fails on this host
scripts/autoware/run_logging_sim.sh --lidar-model centerpoint/centerpoint_tiny
scripts/autoware/run_logging_sim.sh --no-traffic-light
```

Under the hood (all headless by default):

```bash
ros2 launch autoware_launch planning_simulator.launch.xml map_path:=/root/autoware_data/maps/sample-map-planning \
    vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit rviz:=false [planning_setting:=diffusion_planner]
ros2 launch autoware_launch logging_simulator.launch.xml map_path:=/root/autoware_data/maps/sample-map-rosbag \
    vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit rviz:=false lidar_detection_model:=centerpoint
ros2 bag play /root/autoware_data/recordings/bags/sample-rosbag -r 1.0 -s sqlite3 --disable-keyboard-controls
```

The bag already contains `/clock`, so `--clock` is not needed. The logging simulator's `lidar_detection_model:=centerpoint/centerpoint_tiny` switch works from the top-level launch line.

Prerequisites: `build_overlay.sh`, `scripts/data/fetch_autoware_samples.sh`, `scripts/data/fetch_ml_models.sh`, and `build_trt_engines.sh` (a cold engine build takes minutes; engines are cached next to the ONNX files).

Logs go to `$TTAW_HOME/logs/aw_sim/<UTC>_<label>/`. Each run directory holds `launch.log`, `drive.json` or `monitor.json`, `gpu.csv`, `gpu_summary.txt`, `gpu_apps.txt`, `provenance.txt` and `launch_errors.txt`. Exit code 0 means healthy.

Files in `scripts/autoware/`:

| File | Role |
|---|---|
| `run_planning_sim.sh` | planning simulator launcher |
| `run_logging_sim.sh` | logging simulator launcher |
| `sim_common.sh` | shared helpers (container lifecycle, leftover cleanup, GPU sampler) |
| `drive_planning_sim.py` | headless initialise / route / engage helper |
| `monitor_sim_topics.py` | rates, object counts, timings, GNSS pose initialisation |
| `logging_verdict.py` | healthy / unhealthy judgement of a logging run |
| `cyclonedds_ttaw_unicast.xml` | DDS config, see below |

### How the planning simulators are driven without RViz

`drive_planning_sim.py` runs inside the container and replaces the RViz clicks with the AD API:

1. `/api/localization/initialize` with the start pose.
2. `/api/routing/set_route_points` with the goal. It clears a stale route first and retries on "route is already set".
3. `/api/operation_mode/change_to_autonomous`, retried until autonomous mode is available.
4. Watch `/localization/kinematic_state` until the route state is ARRIVED. Rates and timings are recorded meanwhile.

Route presets on sample-map-planning, map frame, in `x y z yaw`:

| Preset | Start | Goal |
|---|---|---|
| short | `3639.794 73596.619 19.58 -1.44394` | `3651.339 73505.982 18.97 -1.44418` |
| medium | `3730.700 73674.600 19.56 -2.66066` | same goal |
| long | `3900.000 73763.400 19.48 -2.65990` | same goal |

Short is lanelet 103. Medium is lanelets 8 -> 137 -> 91 -> 103. Long runs from lanelet 133 to 103.

The final planner output of this Autoware version is **`/planning/trajectory`**. `/planning/scenario_planning/trajectory` no longer exists. `planning_setting:=diffusion_planner` needs `ros-humble-demo-nodes-cpp`, which the image lacks. The script installs it with apt inside the container (root in the container, no sudo, needs packages.ros.org) and the install is lost with the container.

### (i) Stock planning simulator

| Route | Result | /planning/trajectory (period p50 / p95 / max) | v_max |
|---|---|---|---|
| short | ARRIVED, 91.4 m in 33.0 s | 10.006 Hz (100.0 / 102.0 / 107.9 ms, n=330) | 4.3 m/s |
| medium | ARRIVED, 225.5 m in 67.3 s | 10.005 Hz (100.0 / 103.0 / 109.6 ms, n=672) | 4.3 m/s |
| long | ARRIVED, 416.6 m in 113.4 s | 10.004 Hz (100.0 / 102.7 / 111.1 ms, n=1134) | 4.3 m/s |

- Other rates: `control_cmd` 33.3 Hz, `kinematic_state` 40.0 Hz.
- Ride quality on the short route: cross-track 0.001 m, acceleration -1.14 / +1.0 m/s², jerk p95 0.9 m/s³.
- Planning module `processing_time_ms` medians: behavior_velocity_planner 1.10, path_optimizer 1.24 (p95 6.85), motion_velocity_planner 2.12, velocity_smoother 1.17, elastic_band 0.54, planning_validator 0.51.
- Stack ready after 16-17 s. The stock planner does not use the GPU (util 0 %, 488-560 MiB = desktop).

### (ii) Planning simulator with the Diffusion Planner (TensorRT)

The engines come from A2's cache, so the log shows `Loading engine` and the stack is ready in 16 s. A cold build takes 34 s (A2).

| Route | Result | /planning/trajectory | `inference_time_ms` median / p95 / max | `processing_time_ms` median / p95 / max |
|---|---|---|---|---|
| short | ARRIVED, 90.4 m in 34.4 s | 10.001 Hz | 8.81 / 9.34 / 10.0 | 12.26 / 13.11 / 13.98 |
| medium | ARRIVED, 224.2 m in 69.5 s | 10.001 Hz | 8.84 / 9.36 / 9.90 | 12.46 / 13.23 / 14.22 |
| long | ARRIVED, 415.4 m in 115.4 s | 10.000 Hz | 8.76 / 9.42 / 9.97 | 12.54 / 13.57 / 14.42 |
| short, `--cuda-graph` | ARRIVED | 10.001 Hz | **7.84** / 8.72 / 9.71 | **11.51** / 12.64 / 13.65 |

- `candidate_trajectories` also run at 10.00 Hz.
- `trajectory_modifier` adds about 0.6 ms.
- `v_max` is 4.33-4.46 m/s, acceleration -0.62 / +1.5-1.7 m/s², jerk p95 0.55-0.78 m/s³, cross-track 0.09-0.13 m (short route).
- GPU: `autoware_diffusion_planner_node` holds 1150 MiB (GPU memory 488 -> 1646 MiB). Util sampled at 1 Hz has mean 3.9-5.1 % (median 6 %), SM clock up to 3000 MHz, power 70-90 W (idle 24-27 W).
- `inference_time_ms` covers copies, the CPU DPM solver, guidance and the 3 engines. A2's engine-only sum is 5.9 ms.

**Stationary dummy car in the lane** (spawned with `--dummy-vehicle 60` / `40`, short route). Gaps assume a front extent of 3.79 m and a 4.0 m car. The simulator has no collision model, so the ego simply drives through.

| Planner | Result |
|---|---|
| Stock | stops 4.89 m bumper to bumper (centre distance 10.66 and 10.68 m in two runs) |
| Diffusion Planner, 60 m | brakes (decel up to 3.3 m/s²) but stops **inside** the footprint: centre distance 3.5 m (about -2.3 m gap) in one run, 0.17 m (about -5.6 m) in the other |
| Diffusion Planner, 40 m | does not brake, passes at 4.2 m/s with 1.25 m lateral offset, a partial overlap |

Perception placed the dummy exactly (0.0 m offset), so this is planner behaviour. It varies between runs (diffusion sampling) and I did not investigate why.

### (iii) Logging simulator, CenterPoint on TensorRT

The localization needs a pose, so `monitor_sim_topics.py` calls `/api/localization/initialize` with an empty pose list (initialise from GNSS) and retries every 6 s until NDT aligns. The first attempt often fails with "align server failed" because no lidar cloud has arrived yet. CenterPoint densifies in the map frame and publishes nothing before map->base_link exists ("Fail to preprocess and skip to detect").

Healthy runs (rates in bag time, i.e. the clock of the bag, because the wall rate at -r 0.2 is 1/5 of it):

| Run | Detection lists (n) | Non-empty | Mean / max objects | CenterPoint `processing_time_ms` median / p95 | GPU process |
|---|---|---|---|---|---|
| base, 0.2x (former default, 179 s window) | 268-274, 9.7-9.8 Hz | 92-98 % | 10.3-11.1 / 23 | 3.47-3.72 / 3.9-4.3 | 1840 MiB |
| base, 0.2x, `--no-traffic-light` | 270 | 97 % | 10.9 / - | 3.43 / 3.88 | 1840 MiB, the only GPU process |
| base, **1.0x** (real time, 59 s window) | 247, 9.71 Hz wall | 98 % | 11.8 / 23 | 3.55 / 4.07 | 1840 MiB |
| tiny, 0.2x | 270, 9.76 Hz | 96 % | 11.4 / 22 | 2.62 / 3.32 | 1660 MiB |

- At 1.0x the node's `cyclic_time_ms` median is 102 ms and its `pipeline_latency_ms` median 194 ms (p95 245). At 0.2x the latency is 173-179 ms (p95 about 330).
- The tracked objects (`/perception/object_recognition/tracking/objects`) run at 10.0 Hz bag time. NDT pose runs at 8.1 Hz bag time.
- The ego moved 117.8 m (v_max 13.1 m/s) with the pose from GNSS plus NDT.
- Other median timings: scan_ground_filter 12.6 ms (p95 14.4), voxel_based_compare_map_filter 7.7-8.1, euclidean cluster 2.6-2.8, map_based_prediction 1.0.
- GPU evidence: `nvidia-smi` lists `component_container_mt` processes of the container. The default stock stack shows three: CenterPoint 1840 MiB plus two traffic-light containers at 1158 MiB each; GPU memory 488 -> 4668 MiB. With `--no-traffic-light` only CenterPoint remains (2.34 GB total). Util sampled at 1 Hz has mean 1-2 %, max 68-91 %. The stack is ready after 19-23 s with cached engines.

**RViz** (`--rviz`, needs an X session): rviz2 reports `OpenGl version: 4.6 (GLSL 4.6)` and shows up as a graphics process on the 5090 (67 MiB). The Autoware panel showed Routing Set, Localization Initialized, Motion Moving, AUTONOMOUS. The route was driven to ARRIVED with RViz open.

### Known problems

1. **Logging simulator flake (cause found 2026-11-21: host `net.core.rmem_max` too small).** The 128-channel top lidar of the sample bag sends messages of about 760 KB (left and right: 92 KB). With the Ubuntu default `rmem_max=212992` the kernel grants a CycloneDDS receive socket 2 x 212992 = 425984 bytes, fragments of the big messages are dropped, and the top cloud never (or only sporadically) reaches the concatenation node.
   - Symptoms: `transformed_raw_points[.../top/pointcloud_before_sync] is nullptr, skipping pointcloud publish` on almost every cycle, NDT often logs `No InputSource`, CenterPoint publishes nearly empty lists (11-42 % non-empty, mean 0.1-0.7 objects) at its normal 9.8 Hz. Never quote object counts from such a run (the CenterPoint latency numbers stay valid).
   - Evidence (same day, same host, `-r 0.2 --dds relaxed --attempts 1 --top-wait 0`, host `rmem_max` raised to 2147483647, five runs each):

     | CycloneDDS receive buffer | healthy | `nullptr, skipping` lines per run | top lidar |
     | --- | --- | --- | --- |
     | image stock config, `min=10MB` granted | 5 of 5 | 0 | 10.0 Hz; CenterPoint 283 lists, 100 % non-empty, mean 11.7 objects |
     | same config with `SocketReceiveBufferSize max="208kB"` (a 212992-byte request, doubled by the kernel to the old 425984 bytes) | 0 of 5 | 296 to 297 | no steady stream |

     The control ran from a scratch copy of `scripts/` that differs from the repo only in that one XML attribute. The default invocation (`-r 1.0`, `--dds unicast`, whose XML asks `max=10MB`) was healthy at the first attempt in 3 of 3 runs with the raised `rmem_max`. Single host, 5 + 5 + 3 runs, but the A/B changes exactly one thing.
   - Before the sysctl: 13 of 20 monitored starts unhealthy overall; 0.2x healthy in 0 of 7 (and 1 of 2 in a re-check), 1.0x in 3 of 4 (and 2 of 2 later). The rate dependence seen then is **not** explained by this finding (small samples, mechanism unknown); with the buffer fixed every run so far was healthy at both rates. Things that changed nothing while the cause was unknown: `--dds unicast`, Fast DDS (0/1), resetting `/clock`, `--bag-first`. An earlier reading of the container-netns `RcvbufErrors` counter (+30 in 80 s) was taken as weak evidence against a buffer overflow; the A/B above outweighs it.
   - Fix (root, host-global, not settable from a container): `sudo sysctl -w net.core.rmem_max=2147483647`, persisted with `echo 'net.core.rmem_max=2147483647' | sudo tee /etc/sysctl.d/99-ttaw-dds.conf`. `run_logging_sim.sh` prints a WARNING when `rmem_max` is below 5 MB.
   - Mitigation kept: every attempt is judged twice. Early, whether a steady top-lidar stream appears within `--top-wait` s of the bag start; late, with `logging_verdict.py`: pose initialised, at least 200 lists, at least 80 % non-empty, CenterPoint p95 below 50 ms. An unhealthy attempt restarts the stack, up to `--attempts` (default 5), which cannot help while the buffer is small.
2. **DDS.** The host `net.core.rmem_max` is 212992 by default and the image's stock CycloneDDS config needs at least 5 MB (A1), so below 5 MB `run.sh` uses its relaxed config and the simulator scripts default to `--dds unicast` (`cyclonedds_ttaw_unicast.xml`: per-process unicast ports, multicast only for discovery). Planning numbers are identical with it and with run.sh's relaxed config. With `rmem_max` raised, `--dds relaxed` gives the image's stock config; the default `--dds unicast` also works (3 of 3 healthy).
3. **Shutdown crash.** `motion_planning_container` exits with -11 (SIGSEGV) at every logging-simulator shutdown. The planning simulators shut down cleanly.
4. **One stack per container.** Leftover stacks doubled the load (load average 75 observed). `sim_common.sh` now kills all leftover ROS processes before every run and after every stack stop.
5. **Monitor caveat.** The Python monitor subscribes best-effort to multi-MB clouds, so its sensing-cloud rates (for example top lidar n=51-84 of 300, concatenated 7.6-8.4 Hz) are lower bounds. Use the node timing topics and the detection-list rates.
6. **Not done.** No cold-engine run inside the simulators (a cold traffic-light engine build takes about 5 min, so use `--wait 600` or pre-build the engines). No finer GPU profile than 1 Hz. Planning numbers: the short route has 4 to 5 runs per planner, medium and long one run each.

### Baseline numbers for Phase 2/3 (RTX 5090, TensorRT 10.8, overlay 9ceaccf)

| Quantity | Value |
|---|---|
| Diffusion Planner `inference_time_ms` (compare with a TT `/predict` call) | median 8.8 ms (p95 9.3, max 10.0); 7.84 ms with CUDA graph |
| Diffusion Planner `processing_time_ms` (whole node) | median 12.3-12.5 ms (p95 13.1-13.6); 11.5 ms with CUDA graph |
| Diffusion Planner engine-only sum (A2) | 5.9 ms (4.9 ms with graph) |
| Planner output rate | 10.0 Hz |
| Routes completed (Diffusion Planner) | driven 90.4 / 224.2 / 415.4 m in 34 / 70 / 115 s |
| Diffusion Planner GPU memory | 1150 MiB |
| CenterPoint base `processing_time_ms` | median 3.4-3.7 ms (p95 3.9-4.3) |
| CenterPoint tiny `processing_time_ms` | median 2.6 ms (p95 3.3) |
| CenterPoint output rate in the real-time run | 9.7 Hz wall; `cyclic_time_ms` 102 ms; `pipeline_latency_ms` 194 ms |
| CenterPoint detection quality (healthy runs) | 92-98 % non-empty lists, mean 10-12 objects (max 23) |
| Stock planner path | 10.0 Hz, 0.1-2.1 ms per module, no GPU |

## Part 5. Independent verification (A5) and the fixes that followed

An independent verifier re-ran the Autoware track from the repo scripts (overlay verify and re-run, all 12 engines benchmarked, the
plugin self-test, both planning simulators, the logging simulator at 0.2x and 1.0x, about 30 negative tests). Result: **partial**.

Reproduced:

- The pins are the sources actually built (git HEAD of both checkouts, the CMake cache source dirs, 550 of 555 installed share files byte-identical to the pinned blobs, 5 generated); the overlay really shadows the image (55 packages resolve to `/ws/install`, 448 still to `/opt/autoware`).
- CUDA 12.8, TensorRT 10.8.0.43, driver 580.126.18, compute capability 12.0 inside the container; container root maps to host uid 1000.
- All 12 engines exist, embed sm_120 kernels and deserialize and run on the 5090 (latencies within 1.5 percent of the A2 figures); the two IPluginV3 plugins (Argsort exact, MSDA relative L2 7e-8) work.
- Stock planning simulator: ARRIVED, 91.38 m in 32.9 s, `/planning/trajectory` 10.006 Hz. Diffusion Planner: ARRIVED, 90.41 m in 34.4 s, 10.001 Hz, `inference_time_ms` median 9.0 ms (A4: 8.75 to 8.86; the 1.7 percent difference is desktop-GPU noise), node on the 5090 with 1150 MiB.
- Nothing of the user's other containers, images or volumes was touched; no `ttaw-*` container left behind; no sudo, no `--privileged`.

Not reproduced, or wrong:

- **Logging simulator.** At the original default `-r 0.2`: 0 of 7 stack starts healthy (five scripted attempts, each ending in an honest `CENTERPOINT_DETECTIONS MISSING`, plus two diagnostic runs). At `-r 1.0`: 3 of 4 healthy at the first attempt; a later re-check of the fixed script saw 1 of 2 healthy at 0.2x and 2 of 2 at 1.0x. The rate dependence is an observation from small samples (Fisher p about 0.02 on the first two sets) that the later finding does not explain. In an unhealthy start the independent `ros2 topic hz` shows the top lidar packets arriving (1.83 Hz of a nominal 2 Hz, 760 KB per message against 92 KB for left and right) while ZERO decoded top clouds appear and every Velodyne decoder logs "Missed pointcloud output deadline". **Root cause found afterwards** (known problem 1): the 425984-byte receive buffer that the default `rmem_max` allows; with 10 MB all 5 runs at 0.2x and 3 of 3 default runs were healthy. The healthy-run numbers (CenterPoint 9.1 to 9.3 Hz wall, 99 to 100 percent non-empty, mean 12 objects, `processing_time_ms` median 3.5 ms) reproduce; the pipeline latency median was 196 ms (A4: 173 to 194).
- **Stale or corrupt engine detection** (`build_trt_engines.sh`) was refuted: a 4096-byte garbage engine was skipped as "present", an engine older than its ONNX was kept while the script printed success, `ros2 launch` returns 0 even when the node died, and `--force` could leave no engines after a failed rebuild.

Script defects found by the verifier and fixed afterwards (each fix re-verified by a second independent agent):

| Id | Defect | Fix |
| --- | --- | --- |
| R1 | `run.sh` podman-shim guard never fired (`cmd \| grep -q` under `pipefail`, SIGPIPE) | output captured first, matched with `case`; same for the CDI check |
| R2 | `run_logging_sim.sh` defaulted to the failing 0.2x and printed stale verdicts of an earlier attempt | default `--rate 1.0`; header says 0.2x often fails here; the summary prints the last attempt's own result |
| R3 | provenance said `BASELINE: yes` even when a package was not found; checked a package that does not exist | `yes` only when all five packages resolve to `/ws/install`; `NO`/`UNKNOWN` otherwise (the fix request had the sense inverted; the verifier agreed with the implementation) |
| R4 | `--dds foo` / `--route nope` left an empty run directory, or started a whole stack before failing | arguments validated before the run directory and the container |
| R5 | `drive_planning_sim.py` reported success after 50 m of a 91 m route | `criterion` field: ARRIVED / DISTANCE_ONLY / DUMMY_STOP / SETUP_ONLY; exit 0 only for the first, third and fourth unless `--accept-distance-only` |
| R6/R7 | two runs with the same container name kill each other; two probe scripts deliberately run without `-e` | warning message and header sentences |
| E1-E5 | `build_trt_engines.sh`: corrupt engine skipped, stale engine kept, dead node counted as success, `--dry-run` not informative, `--force` could leave no engine | engines deserialized before they are skipped (a small compiled probe, about 0.3 s each); per-engine skip / build / rebuild(stale) / rebuild(corrupt) / rebuild(forced); `process has died` is a failure; a failed rebuild restores `<engine>.bak`. A follow-up fix after the second verification: `--force` on a partial cache (missing engines) works, duplicate model names are built once, a post-build check that cannot run is no longer counted as a pass |
| M1-M6 | data scripts: corruption not repaired by a re-run, `--verify-only` changed modes, an unsound zip-listing guard (same pipefail bug), no cap on member size in the PandaSet extractor, a stray `__pycache__`, a mislabelled variant | repair pass with `--force-download` for the failing files only; `--verify-only` read-only; guard rewritten; 256 MB per-member cap; `sys.dont_write_bytecode`; label fixed |
| env | a caller's `AUTOWARE_DATA`, `TTAW_DATA`, `TTAW_CHIP_LOCK`, `HF_BIN` were overwritten by `env.local.sh` | `scripts/env.sh` keeps caller-supplied values |

Known limits that remain: TensorRT engines carry no checksum, so a bit flip inside the weights still loads (use `--force`); `kill -9` of `build_trt_engines.sh` mid-rebuild leaves `*.bak` files to rename back by hand; a plain `kill PID` of that script is handled only after the running build step ends (use Ctrl-C or signal the process group); an ONNX with a future mtime is reported as stale on every run; re-running `drive_planning_sim.py` against a stack that already drove can report an instant false ARRIVED (a fresh stack, which `run_planning_sim.sh` always uses, is fine); `apt-get install ros-humble-demo-nodes-cpp` runs unpinned inside every new container in Diffusion Planner mode (needs network; `TTAW_SIM_APT=0` refuses); `apt`/`uv`/`uvx` installs in a few helper scripts are unpinned; the colcon `ros_log` directory grows without rotation.

## Watching and steering a simulator in RViz

- Start: `scripts/autoware/run_rviz_sim.sh [--planner diffusion_planner|stock]` (needs an X11 session; stop with `docker stop ttaw-aw-viz`). It runs `run_planning_sim.sh --no-drive --rviz` in a container with a patched mission-planner parameter (below) and starts the mouse watcher. `--keep` alone is not enough for an interactive session: it keeps the container, but the stack and RViz are stopped when the scripted drive ends.
- Start and goal: toolbar `2D Pose Estimate` for the start, `2D Goal Pose` for the goal, `2D Checkpoint` for waypoints, then `AUTO` in the Autoware State panel. Two things must hold or no route appears: (1) the start heading must fit the lane (more than about 60 degrees off gives "The planned route is empty" / "Failed to find a proper route!" for EVERY goal; measured on lane 9235 with a lane heading of 2.03 rad: ego yaw 1.0 and 3.14 route, 0.0 and -1.1 do not), and a click without a drag has heading 0; (2) the goal must have a heading within `goal_angle_threshold_deg` (45) of its lane and a footprint inside the lane, or the planner logs `Goal's footprint exceeds lane! Goal is not valid!` while RViz still logs `Setting goal pose`. `run_rviz_sim.sh` therefore (a) runs `snap_initialpose.py`, which moves a `2D Pose Estimate` onto the lane centre line with the lane heading and map elevation (checked: a heading-0 click at (3714.7, 73730.2) became lanelet 9235, yaw +2.02, and a goal on lane 132 then gave routing SET), and (b) starts the mission planner with `enable_correct_goal_pose: true` through a read-only bind mount of a patched copy of `mission_planner.param.yaml` (the parameter is read at start-up, `ros2 param set` has no effect), so a goal is snapped to the lane centre and heading. `--no-snap` and `--strict-goal` turn them off. The sample map has 190 lanelets; 152 are reachable from lanelet 9235 following the lane directions. `scripts/autoware/map_reachable.py` (run in the container, see its header) tells which lanelets and goals are reachable from a start and draws a top-down picture; use it when a goal is still refused.
- Backend: `run_rviz_sim.sh --backend tt` runs the Diffusion Planner on the Tenstorrent p150a instead of TensorRT (Phase 1): staging workspace `$TTAW_HOME/aw_ws_tt`, `scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw` when no server is healthy (shared chip lock; the server keeps running after the session, stop it with `ttserve.sh stop diffusion-planner`), and the container gets `CUDA_VISIBLE_DEVICES=` (the GPU device stays only for RViz's OpenGL). Checked on 2026-11-21: node parameters `model.backend: tt` and the server URL, no CUDA process on the 5090 (only Xorg/gnome-shell), the short route ARRIVED with 389 `POST /predict` handled by the server. The plain `run_rviz_sim.sh` is the TensorRT baseline.
- `rviz_assist.py` (started by `run_rviz_sim.sh` in the container, log `logs/aw_sim/rviz_assist.log`, `--no-assist` skips it and the RViz patch) repairs what RViz and the simulator do not do:
  - **2D Goal Pose while a route exists.** The routing adaptor turns the click into a reroute request; the planner can refuse it (`Cannot reroute as the planner is not in lane following.`, seen while the ego stood in AUTONOMOUS mode behind a standing pedestrian) and nobody shows the answer, so the click looked ignored. 2.5 s after a click, if the route's goal is not the clicked one, the node does change_to_stop, clear_route and set_route_points (what the Clear route button plus a new goal do); press AUTO afterwards. If the planner refuses the new route too, its message (for example `The planned route is empty.`, code 3) is in the log. Not reproduced on demand: the refused-reroute state itself (clicks during AUTO or STOP with a route usually rerouted fine); the stop/clear/set calls were run by hand, and the node's stop, wait for STOP, clear (retried for up to 4 s because the routing node refuses clear_route until it has seen the STOP mode), set sequence was run with a strict test instance while AUTO was engaged (stop, clear and set each succeeded at the first try).
  - **Add Car drives straight on.** The dummy perception publisher extrapolates a straight line from the clicked pose and heading. A car, truck or bus added with a speed above 0.1 m/s is put on the lane under the click (nearest lane within 100 degrees of the drag direction, at most 5 m away) and driven along the lane centre line (junctions: the lane that keeps going straightest; end of the road: the car is removed) by re-sending its pose as MODIFY at 10 Hz. Measured with a car started 0.25 rad off the lane heading at 5 m/s over a 180 degree turn: lateral distance to the lane centre line at most 0.12 m for 20 s; without the node 13 to 53 m off the road after 10 to 25 s. The dummy publisher's PREDICTED_PATH movement model is not usable here (objects added with it disappear after 2 s). Objects added before the node started, and cars added with speed 0, are left alone.
  - **Add Pedestrian stands still.** The tool's default velocity is 0 (`autoware.rviz`), and the planner then stops for it for good (the ego sat in AUTONOMOUS mode 10 m before one). A pedestrian added with speed 0 gets 1.2 m/s in its drag direction (`--ped-speed`, 0 keeps the stock behaviour); measured 1.2 m/s over 25 s. The pedestrian walks straight and does not stop.
  - **Traffic (default 10 cars, `run_rviz_sim.sh --traffic N`).** Dummy cars start on random lanes (not within 25 m of the ego), take a random lane at every junction, drive at 4 to 8 m/s and are replaced when their route ends (the longest of 6 random walks is chosen, so dead ends are rare) or after 10 s of standstill (`--stuck-timeout`). Every lane-following car, traffic or added in RViz, keeps its distance with an IDM car-following model (brakes for cars, the ego, pedestrians and other objects on its path and for objects about to cross it), so the dummy cars no longer drive through each other, the ego or pedestrians. Measured over 90 s with 10 cars: 9 to 10 cars, no overlapping pair in 901 samples, smallest gap 0.69 m, at most 0.44 m from a lane centre, median 4.7 m/s; a 91 m `short` drive with the 10 cars in the scene ARRIVED with no collision reported. Not covered: right of way at junctions (two cars can block each other until the 10 s stuck rule fires), lane changes, overtaking. The traffic cars within 15 m of the ego are replaced when the localization is initialized (first or repeated 2D Pose Estimate) or the ego jumps more than 15 m. `Delete All Objects` removes the traffic and it stays away: `ros2 topic pub --once /ttaw/traffic/count std_msgs/msg/Int32 '{data: 10}'` brings it back (0 removes it). The node removes its cars when it stops (the dummy publisher would keep moving them straight on).
  - **Pedestrians walk around vehicles (2026-11-23).** The dummy publisher moves a pedestrian on a straight line, so a pedestrian added in RViz walked through a parked car and through the stopped ego (`COLLISION #1 ... ego speed 0.0 m/s` in the log). The node now drives every walking pedestrian itself at 10 Hz (`Walker`, rule in `scripts/autoware/ped_walk.py`): it keeps its drag direction, stops closing in on a vehicle at about 0.35 m from the body, slides along the side and walks on; a pedestrian that makes no headway for 6 s turns around, after 3 turns it is removed; one is also removed after 300 m. Only the vehicle poses of that moment count (a car that drives into a pedestrian is not predicted). `--no-ped-avoid` restores the straight line. Pedestrians added before the node started keep the old behaviour. Tests: `scripts/autoware/test_ped_walk.py` (21, pure Python). Independent review and a 5,400-scene fuzz run found two real defects that are fixed (swaying in a 1.1 to 1.3 m gap between two cars, walking into a car it started next to); after the fix 5 of 5,400 static scenes still overlap, all of them pedestrians that start inside a vehicle (worst 3 mm). Live check on the running simulator: a test pedestrian walked straight at the stopped ego, kept a 0.35 m gap along its side and passed; no COLLISION line.
  - **Scene: buses and walking pedestrians by default (2026-11-25; host tests only, NOT yet run in the simulator).** The map no longer starts with cars only: `rviz_assist.py` also keeps 2 dummy buses (`--buses`; 10.5 x 2.5 m like `2D Dummy Bus`, 3 to 6 m/s, the lane walk, IDM distance keeping and 10 s stuck rule of the traffic cars; because a bus swings out of its lane in a turn, a traffic car or bus of the scene next to a vehicle longer than 6 m also stops when its footprint a moment ahead would touch the other body and that body's centre is ahead of its own, or it stands, or it comes the other way; of two moving the same way one goes on, two that hold each other are replaced by the stuck rule; vehicles added in RViz are not held by this rule) and 6 walking dummy pedestrians (`--pedestrians`) on the map; `--scene off|light|demo` sets all three counts (light 5/1/3, demo 10/2/6 = the defaults; an explicit count wins). `run_rviz_sim.sh` is unchanged: its `--traffic 10 --ped-speed 1.2` get the new defaults. Without `--scene`, `--map-relay 0 --pcd-relay 0` (only `run_obstacle_scenes.sh`, the headless Phase 2 `traffic` scene, passes both) makes buses and pedestrians default to 0, so that scene stays cars only as it was measured; the start-up line says so.
    The sample map has 4 crosswalks, all at the junction near (3765, 73744), and 183 drivable lanelets. About a third of the new pedestrians cross there (crosswalk plus 2 m at both ends, about 13 m; at most a third of them at a time, a crosswalk is used again after 20 s, no crossing starts with a vehicle within 15 m of it), the others walk 25 to 80 m along a road edge, 1.2 m outside the curb (2.4 km of road edge on this map; junction areas are left out). At the end of its route a pedestrian walks on (along the road edge after a crossing; round the corner or across a crosswalk that starts there after a road edge), so few of them vanish and reappear. A map without crosswalks gets crossings straight across a lane instead.
    No pedestrian starts within 20 m of the ego or its start pose, 8 m of a vehicle or 3 m of another pedestrian (buses: 30 m from the ego, 18 m from other objects). Pedestrians are steered around vehicles like those added in RViz (`ped_walk.py`) and replaced when there is nothing to walk on to at the end of their route (within 30 m of the ego a pedestrian at such a dead end walks back instead of vanishing), after 6 s without headway (they do not turn around), 6 m off their route, off the map or after twice their walking time (the 300 m limit is for pedestrians added in RViz only, so a scene pedestrian does not vanish next to the ego for having walked far); the cars and buses now also brake for the pedestrians this node drives where the perception does not report them (far from the ego).
    Runtime: `/ttaw/buses/count` and `/ttaw/pedestrians/count` (`std_msgs/Int32`) work like `/ttaw/traffic/count`: 0 removes them, `Delete All Objects` keeps all three away until their topic is sent again, RViz Reset removes them and the next 2D Pose Estimate brings back the numbers from before the reset (or a count sent while the car was parked); while the reset deletes, nothing new is added and nothing is moved until the reset has seen its own DELETE_ALL come back (an object added in between would have driven on, unseen by the node, for good). Counts never exceed the target (a lower count removes the farthest objects at once; at most 100 cars, 20 buses, 50 pedestrians); a spot that is not free is retried with back-off up to 30 s.
    For long runs `rviz_assist.log` gets a `scene after X h:` line every 5 minutes (`--stats-every`): live/target counts, objects added and removed since the start (by reason) and the size of the node's tables. A failure in the scene code never stops the node: it is logged once with its traceback and turns that kind (buses or pedestrians) off for good (also 20 failing pedestrians within 10 minutes); cars, goal, reset and collision report go on. Any other failure in the 10 Hz loop is logged once per place in the code and the loop goes on; a vehicle whose step fails is removed (one object, not the whole scene); the summary line and, while failures keep coming, a WARN every 5 minutes count them. Rules and host tests: `scripts/autoware/scene_seed.py`, `test_scene_seed.py`, and `test_rviz_scene.py`, which runs this node under stubbed ROS on the sample map (`rviz_assist_stub.py`; without `$AUTOWARE_DATA/maps/sample-map-planning` it is skipped). With `--buses 0 --pedestrians 0` and without pedestrians or long vehicles added in RViz, the traffic cars' object stream is byte-identical to the previous version (checked with the node code under stubbed ROS on the real map).
  - **Collision report.** The simulator has no collision model. The node compares the ego footprint with every object of `/perception/object_recognition/objects` at 10 Hz; on an overlap it logs `COLLISION #n` once per object and shows a red box and a text above the ego for 3 s (RViz display `TT collision` on `/ttaw/collision/markers`, added by `patch_rviz_config.py`). It does not stop the ego. Tested with a parked car placed on the ego (log line and marker). The Diffusion Planner still drives into a stationary car in its lane (see below); now that shows up.
  - **Initialize with GNSS.** The planning simulator has no GNSS (`GNSS is not supported.`), but the failed request leaves the localization UNINITIALIZED and Autoware back in Initializing. When the localization falls from INITIALIZED/INITIALIZING to UNINITIALIZED the node initializes it again at the last pose of the ego and, when a route existed a moment before and is gone, sets the same goal again (at most 2 times per minute; press AUTO again). Checked by a click on the button in RViz: the panel went back to `Localization | Initialized` within seconds (log line `initialized again at the last pose`).
  - **RViz Reset makes the map vanish.** The map topics are published once (latched); Reset clears the displays and nothing sends the map again. The node republishes `/map/vector_map_marker` (every 3 s) and `/map/pointcloud_map` (28 MB, every 6 s) on `/ttaw/map/...`, and `run_rviz_sim.sh` starts RViz with a bind-mounted copy of `autoware.rviz` whose two map displays read those topics (`patch_rviz_config.py`; it fails when the RViz config no longer has the expected lines). Checked by clicking Reset: the lanelet map was back after 1 s, the point cloud after the next relay (bright-pixel share of the 3D view 7.4 % before, 3.5 % after Reset, 7.5 % again later).
  - **RViz Reset starts the scene over (2026-11-24).** RViz's own Reset only clears its displays: the car, the planner's route lanes and the dummy cars stayed (the owner's report). RViz gives no signal when Reset is pressed, so `scripts/autoware/rviz_reset_watch.py` (host side, started by `run_rviz_sim.sh`; `start|stop|status|watch --verbose|trigger`, log `$TTAW_HOME/tmp/rviz_reset_watch.log`) listens to the mouse with `xinput test-xi2 --root`: a left click pressed and released on the Reset button (a 72 x 30 px box at the bottom left of the ACTIVE RViz main window; the real button is 65 x 24) touches `logs/aw_sim/rviz_reset.trigger`. `rviz_assist.py` sees the file (or a message on `/ttaw/reset`, `std_msgs/Empty`) and: `change_to_stop` when AUTONOMOUS; **parks the ego far off the map** (`--park`, default `0 0 0 0`, through `/api/localization/initialize`; the simulator cannot un-initialize a car, and the planner's lane markers and the dummy cars are only published around the ego, so they vanish with it; `--reset-ego start` puts the car back at the start pose instead: the last 2D Pose Estimate, else the first initialized pose, or `--home "x y z yaw"`); `clear_route` and waits for UNSET; publishes an **empty route** on `/planning/mission_planning/route` because the Diffusion Planner node keeps its last route after `clear_route` (it replaces it only when a new one arrives) and goes on drawing its route lanes (`debug/route_marker`, 10 Hz, enabled in RViz as `DiffusionPlannerRouteMarker`) and planning along it; removes every dummy car and pedestrian (what `Delete All Objects` does). A goal click that was still being worked on is dropped. The mode stays STOP. The next 2D Pose Estimate puts the car back, brings back the scene (the cars, buses and pedestrians, in the numbers before the reset) and becomes the start pose; then set a goal and press AUTO. Checked 2026-11-24 in the running simulator (planner server down, planner node up): the trigger file moved the ego to (0, 0), route SET to UNSET, dummy objects 10 to 0, the planner's route-marker points 480 to 0; a 2D Pose Estimate put the car back with 10 new cars and the markers stayed at 0; a second reset parked it again; all 98 nodes stayed up. The owner's real clicks on the Reset button were detected and ran the reset (the first version only returned the car to its start pose, so nothing visible changed). NOT checked: the AUTONOMOUS -> STOP branch (the planner was down), the effect on a planner with a working server (it plans from an empty route after the reset until the next route arrives). Limits: X11 only; X lets one client select button events on the root window, so a running `xinput test-xi2 --root` makes the watcher exit (its log says so); the box assumes this repo's `autoware.rviz` layout at 100 % scaling. Tests: `scripts/autoware/test_rviz_reset.py`. `--no-reset` / `--no-assist` turn it off.
- Other road users: toolbar `Add Car` (initial velocity 3 m/s in `autoware.rviz`), `Add Pedestrian` (0, becomes 1.2 with the node), `Add Bus` (0, so it stays where it is; with a speed above 0 it follows the lane like a car); the velocity is editable in the Tool Properties panel; `Delete All Objects` removes them. They are dummy objects (`/simulation/dummy_perception_publisher/object_info`) without a collision model (a walking pedestrian is steered around vehicles by `rviz_assist.py`, see the bullet above). Only a stationary car was tried with the Diffusion Planner (it overlapped it in 3 of 3 runs, see the README).
- Camera: the default view is `TopDownOrtho`: left drag rotates, middle drag pans, right drag or wheel zooms. `scripts/autoware/rviz_mouse.sh start` (confirmed by the owner with real clicks on 2026-11-21) swaps the middle and right buttons on the X input devices while an RViz window has the focus (middle = zoom, right = pan), `stop` restores them. Qt5 ignores xmodmap's pointer map, so `xinput set-button-map` is used; X11 only.

## Dummy cars and pedestrians (obstacle scenarios)

`scripts/autoware/obstacle_scenario.py` (run in the container of a running planning simulator, header has the command) puts the ego on the straight `short` route, spawns dummy objects, engages and measures against the objects the planner sees (`/perception/object_recognition/objects`): smallest gap between the ego footprint (rectangle, 3.79 m ahead and 1.1 m behind `base_link`, half width 0.95 m) and each object, overlap, speed profile, arrival. The simulator has no collision model and the dummy objects do not react; gaps are an approximation. Moving objects start moving when they are spawned. An earlier AUTO leaves the operation mode AUTONOMOUS and the ego would drive off before the scene exists, so the script switches to STOP first.

Single runs on Machine 1 (Diffusion Planner on TensorRT vs the stock planner, same containers and scene, host CPU busy with builds, so no latency conclusions); the same scenes in the RViz session gave the same numbers for the Diffusion Planner:

| Scene | Diffusion Planner | Stock planner |
| --- | --- | --- |
| empty road | arrived, 33.5 s | arrived, 32.1 s |
| two pedestrians crossing the lane (1.3 m/s) | arrived; stopped or slowed to below 1 m/s, smallest gap 5.1 m | arrived; same, 5.2 m |
| car 3 m/s ahead (pulls away), parked car and standing pedestrian beside the lane, two crossing pedestrians (`mixed`) | arrived; 1.9 m clearance to the parked car (lane-centre geometry), 4.7 m to a crossing pedestrian, no overlap | arrived; 2.0 m, 5.3 m, no overlap |
| standing pedestrian in the lane | stopped 6.4 m before it | stopped 4.9 m before it |
| slow car in the lane (1.2 m/s) | followed at 5.1 m, stopped 0.3 m short of the goal and the route did not switch to ARRIVED | followed at 5.3 m, ARRIVED |
| **stationary car in the lane** | **drove into it: overlap (-1.8 m, 211 samples), stopped with its front at the car's centre** | stopped 4.9 m before it |

So the Diffusion Planner yields to pedestrians and follows a slower car, but does not stop for a stationary car in its lane (as in the Phase 0 runs); this is behaviour of the model, not of a backend, so the TT backend is expected to inherit it. Checked in Phase 2 (2026-11-21, same scenes, one run per backend): it does. The TT planner overlapped the stationary car too (-1.77 m, TensorRT the same day -1.76 m); see `docs/phase2/README.md`. Not covered: oncoming or cutting-in cars, several lanes, junctions.
