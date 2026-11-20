# Phase 0 recon findings (2026-11-20)

> **Historical record (2026-11-20, before any installation).** Later work superseded some statements below: C3 (`tt update` was
> later run by the user, see `tt-stack-update.md`); C4 (the stock logging simulator does load the two traffic-light TensorRT
> containers even without cameras, see `autoware.md` part 4); the host DDS item in section 5 (a small `net.core.rmem_max` breaks the
> image's stock CycloneDDS config, so it is needed); and the risk list (the sm_120 / `IPluginV3` risk was resolved, see
> `README.md`). The current status is in `README.md`.

Read-only reconnaissance done before any Phase 0 installation, on Machine 1
(Ubuntu 22.04, RTX 5090, one Blackhole p150a). Five investigators each produced a report and
an independent skeptic re-derived the highest-stakes claims from primary sources
(55 of 58 checked claims confirmed, 1 refuted, 2 left uncertain). Where the plan and the
evidence disagree, the evidence wins; this file records the differences and the decisions
taken because of them.

## 1. What the plan got right

| Plan statement | Result |
| --- | --- |
| tt-metal pin `44d6650` | Exists upstream as `44d66500520fda9f2c7060c0f6b41ec48f7ab37e` (2026-10-06, ancestor of `main`). The `build_info.json` of all three HF packages (diffusion-planner, centerpoint, bevformer) names this commit. |
| "patches" | Two patches (ethernet-dispatch, reshape-rm). They are **byte-identical in all three packages**, touch disjoint files and apply cleanly to `44d6650`; they fail on current `main`, so the pin is hard. One tt-metal build serves all three models. |
| autoware_universe `9ceaccf` | Exists: `9ceaccf026c31ffc5319bc9eeb4bd7bede0af3fd`, 2026-10-07, package version 0.53.0. Its centerpoint `ml_package.param.yaml` is v4.1. |
| Three public HF repos | `changh95/{diffusion-planner,centerpoint,bevformer}-p150` are public and ungated (diffusion-planner is Apache-2.0; re-check the other two before redistribution). |
| Firmware / KMD | p150a at recon time: firmware bundle 19.12.0.0 (updated to 19.15.0.0 later the same day, see `tt-stack-update.md`), KMD 2.11.0. tt-metal at the pin documents KMD >= 2.8.0 and firmware 19.8.1 as minimums; satisfied. Firmware 19.12 is newer than anything documented for this commit, so compatibility is *not* CI-proven. |
| Disk | Phase 0 needs roughly 90 to 140 GB against about 407 GB free. |

## 2. Corrections to the plan

| # | Plan says | Finding | Consequence |
| --- | --- | --- | --- |
| C1 | "Pin Autoware to autoware_universe `9ceaccf`" | `9ceaccf` is a commit on `main`, **not a release**. No `autoware.repos` pins it. Autoware 2.0.0 contains universe 0.53.1 (without it); 2.1.0 / `main` has 0.53.2 (with it plus 163 later commits, including 11 changed files in `autoware_diffusion_planner`). | A custom manifest is required: `autoware.repos@2.0.0` with `universe -> 9ceaccf` and `autoware_launch -> f838542` (do not float launch forward: a later `pose_initialization_requester` rename breaks this universe). Committed as `scripts/autoware/phase0.repos`. |
| C2 | "Build Autoware with CUDA" | Official Dockerfiles use BuildKit-only syntax and cannot be rebuilt with the host's podman 3.4.4 (the Docker 28 buildx might manage it, but rebuilding is unnecessary). | Pull the prebuilt `universe-devel-cuda-humble-2.0.0` image (ROS 2 humble, CUDA 12.8.2, TensorRT 10.8.0.43) and build only an overlay. Do **not** source-build `autoware_core` 1.10.0 on humble (proxsuite 0.8.3 breaks `autoware_qp_interface`; fixed in core 1.10.1); the image already ships core 1.10.0. Jazzy / CUDA 13 is not a viable fallback for this era (spconv is not installed on Ubuntu 24.04, so `autoware_tensorrt_plugins`, a dependency of the diffusion planner, will not build). |
| C3 | "Stack runs on rootless podman; `tt` / `tt-model` CLIs" | Host `docker` is a podman 3.4.4 shim: no CDI, and `tt-model` refuses it (hard requirement: Docker >= 25 with rootless detection). `tt-model` is **not on PyPI** (git only); `tt` is PyPI package `tenstorrent`. `tt update` runs an installer with sudo (KMD, firmware) and must not be run. | A real rootless Docker 28.5.2 already runs on this host (static binaries, systemd user service). It satisfies the preflight conditions (Docker >= 25, rootless detected by `docker info`; the actual `tt-model` preflight run is part of Phase 0), exposes the 5090 through CDI and passes `/dev/tenstorrent/0` plus the 1 GB hugepage mount. Phase 0 uses it for both the TT servers and the Autoware containers. `tt-model` is installed from git commit `0ca9e40` into an isolated venv. |
| C4 | "Exit: both simulators run with the default TensorRT config" | The stock **planning** simulator uses no TensorRT (dummy perception + rule-based planner). TensorRT appears only with `planning_setting:=diffusion_planner`. The stock **logging** simulator's GPU workload is CenterPoint base (traffic-light nets only if cameras exist), not YOLOX or BEVFormer. | Phase 0 runs three configurations: stock planning, planning with the TensorRT diffusion planner (the Phase 2 baseline), and logging with TensorRT CenterPoint. |
| C5 | "CenterPoint base about 173 ms; cold compile about 74 s; warm load about 7 s" | Those are the first-release numbers of the model card (2026-10-09), superseded on 2026-10-11: **29.8 ms** on the sample, **44.5 ms** on a 2-sweep PandaSet frame (about 44 to 52 ms served), cold **58.4 s**, warm **12.8 s**. Diffusion Planner: cold **352 to 358 s**, warm **13 to 21 s**. BEVFormer: warm about 10 s. | The "tiny vs host optimisation" open decision is mostly moot (host work is already optimised; tiny saves about 10 ms). Design the Phase 5 model-swap scene for 13 to 21 s per model and keep one warm JIT cache per model. Numbers were measured on the authors' 8-vCPU EPYC host: re-baseline on this machine. |
| C6 | Phase 1: "add a `backend` parameter" | `autoware_diffusion_planner` already has `model.backend` (`tensorrt`, `ort_cpu`, `ort_cuda`, `ort_tensorrt`) and an `Inference` interface; the default `model.type` is `multi_step` (encoder + 10 solver steps + guidance + turn-indicator net on the host). | Phase 1 adds a `tt` value and implementation at `diffusion_planner_core.cpp:146-176`, not a new parameter. |
| C7 | Phase 1: "use the node's `create_input_data()` as is" | The node normalizes right after `create_input_data()`; the TT server wants **raw** tensors and normalizes itself. Sending the node's normalized tensors normalizes twice. The server also returns `base_link` output after velocity smoothing, force stop and a turn-indicator decision made by a fresh manager per request (no 1 s hold), and does not expose raw network output. | Bypass node normalization for `tt`. To run post-processing once, send `params.stopping_threshold=0` with `output_format=npz` and feed the recovered columns and turn logits to the node's own post-processing; keep turn-indicator hold, map transform, temperature noise and delay-step handling in the node. Package was validated on Python-ported tensors only: validate with real C++ node tensors. |
| C8 | "HTTP about 37 ms vs Python about 27 ms" | Numbers match the card, but the gap is mostly server-side base64/npz decoding (8.4 to 8.6 ms), not transport. There is no C++-friendly client and no raw/octet-stream route; a node client must write NPZ (zip of `.npy`) and parse base64 NPZ output itself. | The HTTP-vs-in-process decision is cheaper to settle than it looked: a raw-tensor route in the server (the package is ours) would close most of the gap. |
| C9 | "Switch to `dispatch="worker"` if ethernet dispatch conflicts on QB2" | The mode exists only as an env var / API kwarg. It cannot be passed through `tt-model serve` (no `--env`), the card's numbers and smoke gates assume ETH dispatch with a 12x10 grid, and `smoke_test.py` fails on worker. The packages state "one p150 only" and `serve-default.sh` hard-exports `TT_METAL_VISIBLE_DEVICES=0` while the app reads `TT_DEVICE_ID`. `tt-model` docs describe QB2 as p300 boards. | Not a Phase 0 problem, but day-1 QB2 checks must cover: chip selection when only `/dev/tenstorrent/<n>` (n > 0) is visible, a manual `docker run` for worker dispatch, and confirming the board type (p300 vs four p150). |
| C10 | `lidar_detection_model` switches base/tiny | Correct, with the right syntax: `centerpoint` (base) or `centerpoint/centerpoint_tiny`. The TT server serves **one variant per process** (a server restart per switch). A claim in the recon that this needs a launch-file edit was refuted: `ros2 launch` leaks CLI arguments into nested includes (reproduced on humble and jazzy; upstream relies on the same for `planning_setting`). | No overlay launch edit is needed for these arguments. |
| C11 | Phase 3: camera 3D detection as a drop-in (BEVFormer etc.) | The TT BEVFormer is a re-implementation of the TensorRT export graph on the official nuScenes checkpoint (Autoware's ONNX is not publicly obtainable), host-bound (about 190 ms per frame for 6 x 1080p JPEG), nuScenes-rig only, needs a virtual `LIDAR_TOP`, a `T_world_from_ego` stream and about 2 Hz input. Upstream `autoware_tensorrt_bevformer` is standalone (nuScenes topic names, own launch). `autoware_launch` only includes the lidar pipelines, so BEVDet / StreamPETR (wired in `autoware_perception_launch`) are unreachable from `autoware_launch` arguments too. | A camera module needs a custom launch and a PandaSet-to-BEVFormer contract converter (no off-the-shelf tool). PandaSet's 52-degree front camera and +-90-degree side cameras differ from the nuScenes rig (the card itself matched only 22 of 63 boxes on PandaSet seq 019 frame 40): judge TT vs TensorRT agreement on identical input, not absolute accuracy. |
| C12 | "Use the bag-recorded pose as the ego pose" (optional) | Structurally required: CenterPoint densification and the tracker need TF `map->base_link`. The Autoware sample bag has no TF, no `/localization`, **no images**, and raw `VelodyneScan` packets for 3 lidars (converted to PointCloud2 by the `sample_sensor_kit` launch); localization must stay on and needs an initial pose. The BEVFormer node wants `world->base_link` plus `/nuscenes/can_bus` as `autoware_localization_msgs/KinematicState` (not `nav_msgs/Odometry`). | The sample bag serves CenterPoint only. PandaSet bags need pose, `/clock` and TF baked in by our converter, with `localization:=false`. |
| C13 | "PandaSet is CC BY 4.0" | True only together with the PandaSet Dataset Terms (privacy, no Scale/Hesai logos or implied affiliation, termination, indemnity), which win on conflict. The official site is dead (DNS broken, Scale pages 404). The only verified source is the unaffiliated Hugging Face mirror `georghess/pandaset` (a single 44.5 GB zip with HTTP Range support, so a subset can be extracted). Sequences are Python pickles. | Only a Range-extracted subset is fetched, pickles are opcode-scanned and never unpickled in Phase 0, and mirror redistribution goes on the legal-review list. |
| C14 | Risk table: Diffusion Planner training data "N/A" for licensing | Weights are Apache-2.0, but upstream does not publish the dataset composition, so "no licensing issue" is an assumption, not a fact. Also: the CenterPoint headline demo (`demo_tt.gif/mp4`) uses the Autoware sample rosbag, whose licence is not stated by its publisher; it is the same bag planned for the logging simulator. | Add both to the legal review. |

## 3. Decisions taken

1. **One container runtime: the user's rootless Docker 28.5.2** (`scripts/env.sh` + a
   machine-local `env.local.sh` outside the repo put it first on `PATH`). Podman 3.4.4 stays
   for the user's other work.
2. **TT servers come from the prebuilt HF OCI images**, served with `tt-model` (pinned commit,
   isolated venv). The image carries the patched tt-metal 44d6650, so no host tt-metal build is on the
   Phase 0 critical path. The existing tt-metal checkouts on this host are not reused (they
   belong to other experiments, and the five checked directly do not contain the pinned commit).
3. **The p150a is shared**: every chip-touching session is wrapped in
   `flock` on the shared chip lock (`$TTAW_CHIP_LOCK`, whatever lock file the other experiments use) for the whole container lifetime
   (`tt-model` ignores that lock). Servers are stopped only with SIGTERM and the 120 s grace;
   an unclean stop makes `tt-model` reset the device. Diffusion Planner and CenterPoint run
   one at a time.
4. **Autoware**: prebuilt humble CUDA image + overlay workspace at the pinned commits, data and
   engines outside the repo.
5. **Repo hygiene**: the repo is private and gets pushed. It contains scripts and docs only;
   data, weights, engines, logs and machine-specific paths stay outside it.

## 4. Open risks after recon

| Risk | Why it matters | When resolved |
| --- | --- | --- |
| TensorRT 10.8.0.43 on sm_120 (RTX 5090) for the diffusion planner | The planner depends on `IPluginV3` plugins (`autoware_tensorrt_plugins`); TRT 10.8 release notes list Blackwell PluginV3 issues. The one empirical unknown that can break the Phase 0 exit criterion on the 5090. | Phase 0, engine smoke test |
| p150a vs p150b | The packages assert ETH dispatch and a 12x10 grid and were measured on a p150b; this chip reports 12 enabled Tensix columns, 12 of 14 ETH cores and no ETH links. The smoke test fails hard if the grid differs. | Phase 0, first serve |
| Firmware 19.12 against tt-metal 44d6650 | Only lower bounds are documented. | Phase 0, first serve |
| Rootless Docker plus 1 GB hugepage pinning inside the user namespace | HF authors validated rootful Docker 29. The user's other `tt-model/*` images indicate it works here. | Phase 0, first serve |
| HF packages are "dirty" builds | `build_info.json` says `dirty: true`; whether the tree differs beyond the two shipped patches is unknown, so a host rebuild may not reproduce the image. The image is the authoritative artifact. | Phase 4 |
| Kernel update breaking the TT module | `tenstorrent` is DKMS-built; a stale 2.5.0 DKMS entry exists next to 2.11.0 and unattended upgrades can pull a new kernel. | User decision (below) |
| Licensing: nuScenes / Argoverse-trained weights, sample-bag licence, PandaSet mirror, undisclosed DP training data | Company booth use | Legal review |

## 5. Decisions needed from the user (all need sudo or accounts, none done)

- Pin the kernel (hold `linux-image-generic-hwe-22.04` and headers) or re-verify the
  `tenstorrent` DKMS module after each kernel update; optionally `dkms remove tenstorrent/2.5.0 --all`.
- CPU governor `performance` for latency measurements (`sudo cpupower frequency-set -g performance`).
- Host-level DDS tuning only if Autoware must talk to the host network:
  `ip link set lo multicast on` and `sysctl net.core.rmem_max=2147483647 net.ipv4.ipfrag_time=3 net.ipv4.ipfrag_high_thresh=134217728`.
  (Not needed for the ROS 2 loopback inside one container, but a small `net.core.rmem_max` breaks the image's stock CycloneDDS config: see `autoware.md` part 1.)
- Re-authorize the `gh` token for the `tenstorrent` GitHub org (SAML); scripts use anonymous
  `curl` / `git` meanwhile.
- Install `ccache` (only if a host tt-metal build is wanted later).

## 6. Provenance

Reports and raw evidence were produced by read-only agents; no device was opened and nothing
was installed during recon. The claims above that were *not* independently re-confirmed
are marked as inferred in the track documents.
