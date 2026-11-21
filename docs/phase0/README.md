# Phase 0: environment pinning (record of what was done and found)

Written 2026-11-21 for `PLAN.md` Phase 0 on Machine 1 (RTX 5090 + one shared p150a). Everything here was observed on that
machine; the three track documents give the evidence, this page gives the status, the numbers to compare against, and what is open.
Every track was re-checked by an independent verifier and the defects they found were fixed and re-verified (fix lists in each
track document: `tt.md` at the end, `autoware.md` part 5, which also covers the data-script fixes).

## Exit criterion

> "On the 5090 both standard Autoware simulators run with the default TensorRT config, and on the p150a the Diffusion Planner and
> CenterPoint servers each answer a sample request."

| Item | Result | Where |
| --- | --- | --- |
| 5090, stock Planning simulator | **pass.** Drives the 91 / 225 / 417 m routes to ARRIVED, `/planning/trajectory` 10.0 Hz. (It uses no TensorRT: dummy perception and the rule-based planner.) | `autoware.md` part 4 |
| 5090, Planning simulator with the Diffusion Planner (`planning_setting:=diffusion_planner`, TensorRT) | **pass.** Same three routes to ARRIVED, 10.0 Hz, `inference_time_ms` median 8.8 ms | part 4 |
| 5090, Logging simulator with CenterPoint (TensorRT) | **pass with the host `net.core.rmem_max` raised** (fails without it, see the flake below). Healthy runs publish 9.1 to 10.2 detection lists per second, 92 to 100 percent non-empty, 10 to 12 objects on average, `processing_time_ms` 3.5 to 3.9 ms. The long-standing flake (the sample bag's 128-channel top lidar often delivered no clouds) was caused by the CycloneDDS receive buffer: the top lidar's messages are about 760 KB and the default `rmem_max` limits a socket to 425984 bytes. Same day, same host, one config attribute changed, `-r 0.2`, five runs each: 10 MB buffer 5 of 5 healthy (top lidar 10 Hz, 0 "nullptr, skipping" lines), old effective buffer 0 of 5 (296 to 297 lines per run); the default invocation (`-r 1.0`) was healthy 3 of 3. The script now warns at start when `rmem_max` is below 5 MB. The sysctl is not persistent yet (see open item 1) | part 5 and `autoware.md` known problem 1 |
| p150a, Diffusion Planner server answers a sample request | **pass** (`dispatch=eth`, grid 12x10, ADE/FDE 0.0079 / 0.0192 m against the package's fp32 CPU reference, not against TensorRT) | `tt.md` part 2 |
| p150a, CenterPoint server answers a sample request | **pass** for base and tiny: base 10/10, tiny 3/3 detections vs the reference (recall and precision 1.0) | `tt.md` part 3 |

The planned biggest risk did not materialise: TensorRT 10.8 on Blackwell (sm_120) builds and runs every engine the Phase 0 configurations
use, with the packages already in the image. Against fp32 onnxruntime the engines agree within TF32/fp16 tolerance (relative L2 1e-7 to
1.2e-2). Exceptions: the YOLOX int8 engine differs by design (cosine 0.94 for detections, 0.78 for segmentation; the cause was not separated
from a possible int8 kernel problem on sm_120), and YOLOX-tiny and the pedestrian traffic-light classifier have no onnxruntime reference. The Diffusion Planner engines use no Autoware TensorRT
plugin at all (so the `IPluginV3` question in the plan only matters for later models; the two plugins that were exercised, Argsort
and MultiScaleDeformableAttention, also work on sm_120).

Phase 0 data item: the Autoware sample maps, the sample rosbag, the five ML bundles and two PandaSet sequences (019, 090) are in
place and verified. Converting PandaSet to a ROS 2 bag is the Phase 3 converter (contract in `data.md` part 6), not done here. (Done in Phase 3: `docs/phase3/README.md`, `scripts/autoware/pandaset_to_bag.py`.)

## Numbers to compare against (Machine 1, single runs, host load low)

| Quantity | RTX 5090, TensorRT 10.8 | p150a, firmware 19.15.0.0 (same scripts re-run after the stack update) |
| --- | --- | --- |
| Diffusion Planner, one planning cycle | node `inference_time_ms` median 8.8 ms (7.8 with CUDA graph); whole node `processing_time_ms` 12.3 to 12.5 ms; engines only 5.9 ms | server `total` 26.5 ms (device 21.0 ms) |
| CenterPoint base, one frame | node `processing_time_ms` median 3.4 to 3.7 ms | shipped sample: server total 24.0 ms (device 12.0 ms); a 2-sweep PandaSet cloud of 214,301 points: 56.4 ms p50, of which about 32 ms is request decoding |
| CenterPoint tiny, one frame | 2.6 ms | sample 14.3 ms; 2-sweep cloud 47.0 ms |
| Boot | engines: DP 34 s, CenterPoint 29 s cold; about 15 min for the whole cold cache | warm 9.3 s (DP) and 12.3 s (CP); cold with an empty JIT cache 120 s (DP), 30 s / 24 s (CP base / tiny) |
| Diffusion Planner behaviour with a stationary car in the lane | the stock planner stopped 4.9 m short in both runs; the Diffusion Planner overlapped the car in all 3 runs (60 m spawn: stopped 3.5 m and 0.17 m from its centre, i.e. inside its footprint; 40 m spawn: drove past at a closest centre distance of 1.26 m with partial overlap). The simulator has no collision model; run-to-run variable | Phase 2 (2026-11-21): the TT backend overlapped the car too (-1.77 m; TensorRT the same day -1.76 m). After the overlap TT passed through the dummy car and arrived, TensorRT came to rest inside it; one run each, so the outcome is not attributable to the backend (`docs/phase2/README.md`) |

The two sides are not like-for-like: the 5090 numbers are node-internal timings, the p150a numbers are HTTP server timings. The Diffusion Planner and shipped-sample CenterPoint figures are well inside the 100 ms budget of a 10 Hz loop; the realistic 2-sweep CenterPoint
request needs 56 ms server time and about 75 ms client round trip (decode-bound), which fits with less margin.

## Corrections and decisions made on the way

Plan corrections from the earlier read-only recon are in `recon-findings.md` and in the PLAN.md addendum. New in this phase:

- Autoware is the prebuilt `universe-devel-cuda-humble-2.0.0` image plus a 55-package overlay of universe `9ceaccf` and launch
  `f8385426` (7 minutes cold). The image's Diffusion Planner and CenterPoint already equal `9ceaccf`; 12 packages differ.
- The host `net.core.rmem_max` (212992) breaks the image's stock CycloneDDS config (every ROS 2 process dies), so `run.sh` and the
  simulator scripts use a relaxed config from the repo. That small buffer is also the cause of the logging-simulator flake (above), so the
  `sudo sysctl` below is needed for perception work, not just a convenience.
- `planning_setting:=diffusion_planner` needs `ros-humble-demo-nodes-cpp`, which the image lacks; the scripts `apt-get install` it
  inside each new container (30 s, needs network).
- At this Autoware pin the final planner output is `/planning/trajectory` (not `/planning/scenario_planning/trajectory`), and the
  dummy object message is `autoware_simulation_msgs/SimulatedObject`.
- `tt update` was run by the user (firmware 19.12.0.0 to 19.15.0.0); the pinned images re-validated without regression
  (`tt-stack-update.md`).
- Autoware containers cannot reach the TT server through its loopback publish; `ttserve.sh start <model> --attach-net ttaw` attaches the server
  container to the Autoware network (`tt.md` part 4).

## Open items and decisions for the user

1. **Host setting made permanent (done).** The user created `/etc/sysctl.d/99-ttaw-dds.conf` (`net.core.rmem_max=2147483647`) on 2026-11-21 11:48, so the raised
   `net.core.rmem_max` survives a reboot (without it the logging simulator is unhealthy). The text below is the history.
   The flake experiment itself is finished (`autoware.md` known problem 1); the Planning simulators and the TT servers do not need the setting.
2. **A derived Autoware image** with `ros-humble-demo-nodes-cpp` (a `FROM` line plus one `apt-get`, selected through `TTAW_AW_IMAGE`)
   would remove the network dependency of Diffusion Planner mode. Recommended for Phase 1; not done because it changes the image strategy.
3. **Diffusion Planner baseline.** Decide whether the stationary-car behaviour above is acceptable as the baseline the TT side must
   reproduce, or whether Phase 2 and 3 use only the empty-road routes. (Decided by the owner on 2026-11-21: it is a model property. Phase 2 ran the scene on both backends and TT reproduces it, see the comparison table above.)
4. **Legal review list** (see `data.md`): the third-party Hugging Face PandaSet mirror, CC BY 4.0 plus the Dataset Terms, the sample
   rosbag, and the PandaSet camera frames, which are not anonymised (a licence plate is legible).
5. **Host side effects of `tt update`**: `~/.tenstorrent-venv` was rebuilt for Python 3.12 so the old `hf` entry point there is broken;
   `~/.local/bin/tt-smi` is still broken (use `~/.tenstorrent-venv/bin/tt-smi`); `tenstorrent-hugepages.service` is failed (before and
   after); DKMS still lists a stale 2.5.0 entry; re-check the `tenstorrent` DKMS module after the next kernel upgrade.
6. **Not tested on firmware 19.15.0.0**: the user's other experiments on the shared chip (other tt-metal checkouts and `tt-model` images) use other tt-metal commits.
7. Optional host changes from the recon: CPU governor `performance` for latency measurements; re-authorise the `gh` token for the
   tenstorrent organisation.

## Reproducing on a fresh machine

All scripts source `scripts/env.sh`; machine specifics (real Docker, data dirs, chip lock) go in `$TTAW_HOME/env.local.sh`, which is not
in git. Never use a podman shim as `docker` (`run.sh` and `ttserve.sh` refuse it).

```
# prerequisites: git, curl, uv, rootless Docker >= 25 with the NVIDIA CDI device; $TTAW_HOME/env.local.sh must put the real docker on PATH and set
# DOCKER_HOST (and may set TTAW_DATA, AUTOWARE_DATA, TTAW_CHIP_LOCK, HF_BIN): see the header of scripts/env.sh
source scripts/env.sh                                 # real Docker first on PATH (a bare docker here is a podman shim); sets TTAW_DATA
scripts/tt/install_tt_tooling.sh                      # tt, tt-model (pinned), the two TT images
scripts/data/fetch_autoware_samples.sh                # sample maps and rosbag (sha256 verified)
scripts/data/fetch_ml_models.sh                       # five ML bundles at pinned tags (verified against the Hub)
python3 -I scripts/data/pandaset_extract.py --seq 019 090      # optional here; needed for Phase 3
docker pull ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0   # 12 GB
scripts/autoware/build_overlay.sh                     # pinned overlay (about 7 min)
scripts/autoware/build_trt_engines.sh                 # TensorRT engines for this GPU (about 15 min cold)
scripts/autoware/run_planning_sim.sh --planner stock --route short
scripts/autoware/run_planning_sim.sh --planner diffusion_planner --route short
scripts/autoware/run_logging_sim.sh                   # real time; exit 0 = healthy; needs the host net.core.rmem_max raised (open item 1)
scripts/tt/ttserve.sh preflight diffusion-planner     # then: start --wait, smoke, stop (takes the chip lock itself)
```

Data, weights, engines and logs live outside the repo (`$AUTOWARE_DATA`, `$TTAW_DATA`, `$TTAW_HOME`) and must not be committed or
copied between machines (engines are tied to the GPU and TensorRT version).

## Documents

| File | Content |
| --- | --- |
| `recon-findings.md` | read-only recon before the work: corrections to the plan, with sources |
| `tt-stack-update.md` | the `tt update` (firmware 19.15.0.0), before/after validation, rollback notes |
| `tt.md` | TT tooling and images, the Diffusion Planner and CenterPoint servers, `ttserve.sh`, reaching the server from Autoware, verification |
| `autoware.md` | base image and `run.sh`, TensorRT on sm_120, the pinned overlay, the simulators, verification |
| `data.md` | Autoware sample data, ML bundles, the PandaSet subset, pickle safety, licensing, the Phase 3 converter contract |
