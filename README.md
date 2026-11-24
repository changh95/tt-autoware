# tt-autoware

Autoware (ROS 2 Humble) with AI models served by a Tenstorrent Blackhole chip next to the stock TensorRT models on an NVIDIA GPU.
The repository adds a `backend: tt` switch and a shared client library to five Autoware nodes (Diffusion Planner, CenterPoint, YOLOX, BEVDet, BEVFormer), the scripts that serve those models on a shared chip, and one command, `bin/autoware-tt`, that checks an install, prefetches the weights, warms the JIT kernel cache, starts and stops the servers and launches the simulator.
Switching a module from TensorRT to the Tenstorrent server changes 4 parameter lines per module (the demo screen shows them: section 8), while the one-time port of a node cost 439 to 1709 raw lines of production code per node; both numbers belong together.

Terms used below:

- **Machine 1**: the development host this README was written on, an RTX 5090 GPU plus one Tenstorrent p150a card ([docs/phase0/tt.md](docs/phase0/tt.md)). Every figure marked "Machine 1" is a single measurement or reading there, not a requirement.
- **p150a, p150**: the Tenstorrent Blackhole card model. `p150a` is the card in Machine 1; `p150` is the part of the package and container names (`diffusion-planner-p150`).
- **QB2**: the planned second machine with four Blackhole chips (PLAN.md calls it Machine 2). No run has used it: everything about it here is configuration only.
- **gr00t, pi05**: other experiments that use the same chip on Machine 1. All of them take the same lock file, which is why `TTAW_CHIP_LOCK` matters (section 4).
- **Machine 1 readings.** `doctor` (the `host.*` items and `chip.busy`), `status` and `cache-check` read the machine they run on: kernel module, firmware reading, hugepages, device nodes, disk, the local Docker daemon, `~/.cache` and the `ttserve` state files. The `doctor` and `cache-check` results quoted in this README and in [docs/phase4/README.md](docs/phase4/README.md) are what Machine 1 printed, not what a new machine will print. `plan`, `url`, `demo-diff` and `backend` read only the repository and, for the last two, the stock parameter files of a built workspace.

> **Status, written 2026-11-23 on Machine 1.**
> **No run on a clean machine was done.** Machine 1 already holds every image, cache and workspace, so no step of this README was exercised from an empty state. Treat sections 2 and 3 as the intended path, not as a tested one.
>
> Verified (chip-free, on Machine 1): the three test files `scripts/tt/test_autoware_tt.py`, `scripts/tt/test_autoware_tt_cli.py` and `scripts/tt/test_autoware_tt_docs.py` (stub `docker`, stub `ttserve.sh`, temporary HOME); `--dry-run` of `prefetch`, `warm`, `up`, `switch`, `down` and `launch`; `plan` for both layouts; `doctor` with an empty HOME (it simulates an empty user environment only: the kernel module, hugepages and disk it reads are still Machine 1's); the demo screen and its committed snapshot; `doctor` item `host.tools` with a PATH that lacks the tools; the demo screen and `demo-diff --check` against a directory that holds no stock parameter file (the fallback and the NOT CHECKED exit of section 8).
>
> NOT verified: a README run on a clean machine; any `warm` run (so no warm record was ever written by the tool); any chip above 0 and the QB2 layout; two servers at the same time; the ROS wrapper package `autoware_tt` (never launched); the integrated launches of YOLOX, BEVDet and BEVFormer (there are none: replay scripts only); `bin/autoware-tt prefetch` without `--dry-run` (it downloads about 16 GB of images; the progress output of its `docker pull` was tested only against a stub `docker`); `tt update` on a machine that has no Tenstorrent software yet.

Details and the verification record: [docs/phase4/README.md](docs/phase4/README.md).

## 1. Quick start

Intended for a machine that already satisfies section 2. Every command is tagged with what it needs. The sequence was not run on a clean machine.

**Step 0, the repository.** Every command below runs from the repository root, the directory that holds `bin/`, `config/` and `scripts/`:

```
git clone https://github.com/changh95/tt-autoware.git && cd tt-autoware
```

If a checkout already exists (Machine 1 has one), do not clone a second copy: `cd` into it and look at `git status` first, because a checkout can hold work in progress; update it with `git pull` only when its owner agrees. A clone has `bin/autoware-tt` only if the commit that adds the Phase 4 files has been pushed: when `ls bin/autoware-tt` fails after the clone, that commit is not there yet and this README cannot be followed from a clone. No clone was tested.

Then the five commands:

```
mkdir -p "${TTAW_HOME:-$HOME/ttaw-phase0}" && cp -n scripts/env.local.sh.example "${TTAW_HOME:-$HOME/ttaw-phase0}/env.local.sh"
bin/autoware-tt doctor
bin/autoware-tt prefetch --images --weights --autoware
bin/autoware-tt warm
bin/autoware-tt up diffusion-planner && bin/autoware-tt launch planning --backend tt
```

| # | Command | Needs | Time and disk |
| --- | --- | --- | --- |
| 1 | create `env.local.sh` (`cp -n` never overwrites an existing one), then edit it: the real Docker first on PATH | nothing | a minute. `TTAW_CHIP_LOCK` needs no edit on a machine only you use: the template already defaults it to a lasting file under `$TTAW_HOME`. Point it at another file only when other users share the chip (section 3, step 1) |
| 2 | `bin/autoware-tt doctor` | nothing: chip-free, never opens a device, never calls `tt-smi` | seconds; prints `NEXT:` commands for everything that is not PASS |
| 3 | `bin/autoware-tt prefetch --images --weights --autoware` | **network**, `uv` (the installer stops without it) and a real Docker daemon >= 25 (no sudo, no chip, no GPU) | the Tenstorrent images and weights, then the Autoware image and the derived image. Images: about 1 GB download and about 30 s `docker load` per model (header of `scripts/tt/install_tt_tooling.sh`), 5 models; on Machine 1 the five images add up to 16 GB as `docker images` reports them, and its whole Hugging Face cache (`~/.cache/huggingface`) is 973 MB. Autoware image: 12 GB download, about 24 GB in Docker. Total time on a fresh machine NOT MEASURED |
| 4 | `bin/autoware-tt warm` | **chip** (boots every warm profile once, 7 boots) | about 6 minutes of boots as an ESTIMATE: 361 s, the sum of the seven cold boots of section 5 measured on Machine 1 (`warm --dry-run` prints the same sum); the warm-up request and the stop of each boot come on top and were not measured. The five JIT caches add up to about 4.3 GB on Machine 1 (`cache-check` prints the sizes); **never run by the author of this README** |
| 5 | `bin/autoware-tt up diffusion-planner`, then `bin/autoware-tt launch planning --backend tt` | **chip** and Docker; **GPU** only because `launch` starts the simulator container with the NVIDIA device unless you append `-- --no-gpu` | the server boots in about 10 seconds once warm (9.3 s and 12.3 s measured for the Diffusion Planner and CenterPoint); the simulator needs the images and workspaces of section 3. On Machine 1 `launch` is refused while the owner's `ttaw-aw-viz` container runs (section 7) |

**`prefetch` and its groups.** With no group option `prefetch` fetches the Tenstorrent side: the images and the weights. Naming any group (`--images`, `--weights`, `--autoware`) switches the others off, so `prefetch --autoware` alone runs only the two Autoware steps (the `docker pull` and `scripts/autoware/build_derived_image.sh`) and fetches no Tenstorrent image and no weights. Step 3 above names all three groups in one call; two calls, `prefetch` and then `prefetch --autoware`, do the same.

Steps 3 to 5 also need the install of section 3 beyond the images (workspaces, sample data), which `prefetch` does not do: the Autoware workspaces are built by the scripts in section 3, steps 5 to 7.

## 2. Requirements and host steps (sudo and a human)

Tags: **SCRIPTED** = an existing script does it; **PROSE** = described in a document or a script header, no script; **NOT DOCUMENTED ANYWHERE** = the repository does not say how, only that Machine 1 has it. "Machine 1" is the development host (RTX 5090 plus one shared p150a).

| Requirement | Needs | Tag | Where / note |
| --- | --- | --- | --- |
| Kernel command line `hugepagesz=1G hugepages=4 iommu=pt pcie_aspm=off`, then a reboot | sudo, a reboot, a human | `hugepagesz=1G hugepages=4`: PROSE ([docs/phase0/tt-stack-update.md](docs/phase0/tt-stack-update.md)). `iommu=pt pcie_aspm=off`: **NOT DOCUMENTED ANYWHERE** (they are on Machine 1's `/proc/cmdline`; whether each is required was not tested). How to edit the boot loader: **NOT DOCUMENTED ANYWHERE** | `doctor` item `host.hugepages` checks the result |
| `tenstorrent-dkms` (kernel module) 2.11.0 | sudo | SCRIPTED for a machine that already has a Tenstorrent stack: `scripts/tt/update_tt_stack.sh` wraps `tt update`. First install on a machine with no Tenstorrent software: UNVERIFIED (`tt update` was only run on Machine 1) | `scripts/tt/ttserve.sh` refuses another version; `doctor` item `host.kmd` |
| Firmware bundle 19.15.0.0 | sudo; the owner at a terminal | SCRIPTED: `scripts/tt/update_tt_stack.sh` (`tt update` flashes it). `tt update` and `tt-flash` are run by the owner at a terminal, never unattended, never by a script in the background | [docs/phase0/tt-stack-update.md](docs/phase0/tt-stack-update.md). `ttserve.sh` pins it; an empty `TTSERVE_EXPECT_KMD` / `TTSERVE_EXPECT_FW` skips a pin (in this tool: `--set host.expect_fw=`) |
| `/dev/hugepages-1G` (hugetlbfs) with at least 1 free 1 GiB page | sudo | PROSE: the pre-flight of `scripts/tt/ttserve.sh` checks it. On Machine 1 the mount comes from an enabled systemd unit and `tenstorrent-tools` 1.4.1 is installed; how a new machine gets the mount was not tested | after the first chip open one page stays used (3 of 4 free is the steady state, [docs/phase0/tt.md](docs/phase0/tt.md)) |
| udev rule giving `/dev/tenstorrent*` mode 0666 so rootless Docker can open the device | sudo | **NOT DOCUMENTED ANYWHERE.** Machine 1 has a one-line file `/etc/udev/rules.d/50-tenstorrent.rules` with `KERNEL=="tenstorrent*", MODE="0666"`. It makes the device world-writable; whether a narrower rule (a group) works was not tested | `doctor` item `host.chip.<N>` only checks that the node exists |
| Real rootless Docker >= 25 (a podman shim named `docker` is refused) | a user-level install | PROSE: [docs/phase0/README.md](docs/phase0/README.md), `scripts/env.local.sh.example`. Installing Docker itself: **NOT DOCUMENTED ANYWHERE** | `doctor` item `host.docker`; `env.local.sh` puts the real binary first on PATH |
| `net.core.rmem_max=2147483647` in `/etc/sysctl.d/99-ttaw-dds.conf` | sudo | PROSE: [docs/phase0/README.md](docs/phase0/README.md) (open item 1), `scripts/autoware/run.sh` (NOTES). Only the logging simulator needs it; the planning simulator runs with the default unicast DDS setup | `doctor` item `host.rmem_max` (WARN below 5242880) |
| `uv`, `git`, `curl`, `unzip`, `rsync`, `flock` (util-linux), `sha256sum` (coreutils), `python3` >= 3.8 | package manager (sudo); `uv` has a one-line installer | PROSE: header of `scripts/tt/install_tt_tooling.sh` (Docker, uv, git, curl), `unzip` and `sha256sum` by `scripts/data/fetch_autoware_samples.sh`, `rsync` by `scripts/autoware/overlay_sync.sh`, `flock` by `scripts/tt/ttserve.sh`; `bin/autoware-tt` needs python3 >= 3.8 (it uses the standard library only). No script installs them: `doctor` item `host.tools` warns for each one that is not on PATH and prints the `apt-get install` line (Debian/Ubuntu package names, run by an administrator) and the one-line `uv` installer of the header of `scripts/tt/install_tt_tooling.sh` (afterwards put `~/.local/bin` on PATH in `env.local.sh`) | Machine 1 has python3 3.10.12 and all of them |
| NVIDIA GPU, driver and the CDI device `nvidia.com/gpu` | admin | needed only for the TensorRT baseline, the TensorRT engines and the default simulator start. PROSE: the error text of `scripts/autoware/run.sh` names `nvidia-ctk cdi generate`; no document describes the setup | not needed to serve a model on the chip; see `launch ... -- --no-gpu` |

## 3. The install path, in order

Run everything from the repository root (step 0 of section 1). Every script sources `scripts/env.sh` itself, which reads `$TTAW_HOME/env.local.sh` (default `$HOME/ttaw-phase0`). Data, weights, engines, bags and logs live outside the repository and are never committed.

1. **Machine-local settings.** `mkdir -p "${TTAW_HOME:-$HOME/ttaw-phase0}" && cp -n scripts/env.local.sh.example "${TTAW_HOME:-$HOME/ttaw-phase0}/env.local.sh"`, then edit the copy (`cp -n` keeps a file that is already there: on Machine 1 it holds the real settings). It sets `TTAW_HOME`, `TTAW_DATA`, `AUTOWARE_DATA`, `TTAW_CHIP_LOCK` (and `XDG_RUNTIME_DIR`, `DOCKER_HOST` when the rootless socket exists). One edit is needed: the directory of the real Docker first on `PATH`. `TTAW_CHIP_LOCK` needs no edit on a machine that only you use: the template defaults it to `$TTAW_HOME/ttaw-chip.lock`, a lasting file (the default of `scripts/env.sh`, `/tmp/ttaw-chip.lock`, is cleared on reboot and is not shared). Edit it only when other users share the chip: it must then be the file they already lock; on Machine 1 it is the file the gr00t and pi05 experiments lock. Check: `bin/autoware-tt doctor --only host`.
2. **Tenstorrent side: images and weights.** `bin/autoware-tt prefetch` (options `--images`, `--weights`, `--force-pull`, model names; `--dry-run` prints the steps). The images step runs `scripts/tt/install_tt_tooling.sh --models "<all five packages>"` with `TTAW_MODEL_REVISIONS` built from `config/autoware_tt.ini`, because the installer's own defaults pull only two packages and pin only three (see the requests in [docs/phase4/README.md](docs/phase4/README.md)). It installs `tt-model` at a pinned commit and the `tt` CLI into venvs under `$TTAW_HOME/venv`, then pulls and `docker load`s the images. The weights step calls the pinned `tt-model`'s own weight fetch (a private function of that commit, with a `huggingface_hub` fallback) for each model and verifies the files against the local cache. It never opens the chip. The weights download itself was NOT run by the author of this README.
3. **Autoware sample data and ML models.** `scripts/data/fetch_autoware_samples.sh` (maps and the sample rosbag, about 222 MB; `SKIP_BAG=1` for the maps only, about 19 MB; sha256 verified) and `scripts/data/fetch_ml_models.sh` (five ML bundles at pinned tags, about 0.6 GB; uses the `hf` CLI: `HF_BIN` from `env.local.sh`, else `hf` on PATH, else `uvx`; `--verify-only` re-checks).
4. **Autoware image and the derived image.** `bin/autoware-tt prefetch --autoware` runs only these two steps (no Tenstorrent image, no weights: that is step 2), `docker pull` of the Autoware image (12 GB download, about 24 GB in Docker; the pull's own progress lines are printed while it runs) and `scripts/autoware/build_derived_image.sh` (adds `ros-humble-demo-nodes-cpp`; needs the network once). The derived image is what makes an offline exhibition possible: without it `scripts/autoware/run_planning_sim.sh` runs an `apt` step for `demo_nodes_cpp` in every container. `bin/autoware-tt launch planning` selects the derived image automatically when it exists locally.
5. **Baseline workspace `aw_ws`.** `scripts/autoware/build_overlay.sh` (about 7 minutes cold on Machine 1, needs github; builds the pinned overlay into `$TTAW_HOME/aw_ws`; its `--dry-run` prints the command and stops, but only after it created the empty directory `$TTAW_HOME/aw_ws`: the script is frozen, so that stays, and `doctor` item `aw.ws` still says WARN until `install/` exists). This step also provides the five stock parameter files (`aw_ws/src`) that `backend render|diff|verify` and the demo screen of section 8 read. The default CUDA architecture is 120 (RTX 5090 / Blackwell): on another GPU pass `--cuda-arch`. Optional, TensorRT baseline only: `scripts/autoware/build_trt_engines.sh` (about 15 minutes cold, needs the GPU; engines are tied to the GPU and TensorRT version, never copy them between machines).
6. **Overlay workspace `aw_ws_tt`.** `scripts/autoware/overlay_sync.sh init`, then `apply`, then `build`. `init` copies `aw_ws/src` (no network), `apply` adds the five patches and the packages of `overlay/src` (`autoware_tt_client`, and `autoware_tt`, which was never applied: UNVERIFIED), `build` runs `build_overlay.sh` in `aw_ws_tt`. **`build` does NOT build `autoware_tt`**: it selects only `autoware_diffusion_planner`, `autoware_lidar_centerpoint` and `autoware_tt_client`, so after steps 6 and 7 `ros2 launch autoware_tt ...` still says package not found (and `doctor` item `aw.pkg.autoware_tt` says WARN). That package is optional (`bin/autoware-tt` and the simulator scripts do not use it); to build it add a pin: `scripts/autoware/overlay_sync.sh build --pin autoware_tt`. **UNVERIFIED: never run.** What was checked: `build` forwards its extra arguments to `build_overlay.sh`, which takes `--pin` more than once (read in both scripts; `build_overlay.sh --dry-run` with the four pins printed all four `--pin` flags); the colcon build itself and whether the package then launches were not run. **`aw_ws_tt` must never be promoted into `aw_ws`** (`init` writes the marker `.ttaw-no-promote`; the baseline is what the TensorRT side is compared against). **`apply` and `build` are not safe while another session has `aw_ws_tt` mounted** (an RViz or simulator container that sources `aw_ws_tt/install`): wait until it is stopped.
7. **Per-module builds.** `overlay_sync.sh build` pins only the Diffusion Planner, CenterPoint and `autoware_tt_client`. The other three nodes have their own scripts, each building only its package into the staging workspace: `scripts/autoware/build_yolox_node.sh`, `scripts/autoware/build_bevdet_node.sh`, and `scripts/autoware/build_bevformer_node.sh --ws "$TTAW_HOME/aw_ws_tt"` (its default workspace is a private one, `$TTAW_HOME/tmp/p3d/ws_bevformer`, so `--ws` is what points it at `aw_ws_tt`; add `--with-client` only when `install/autoware_tt_client` is missing). `scripts/autoware/build_cp_node.sh` rebuilds only CenterPoint, for when another session uses the planner from `aw_ws_tt/install`. Options of all four: `--tests`, `--jobs N`, `--name NAME`, `--ws DIR`.
8. **Check, then warm.** Run `bin/autoware-tt doctor` again and follow the `NEXT:` lines until no line says FAIL. Then `bin/autoware-tt cache-check` and, on the chip, `bin/autoware-tt warm` (section 5).
9. **Optional: PandaSet bags.** Only the replay and measurement scripts of Phase 3 need them, not the simulators. `python3 -I scripts/data/pandaset_extract.py --seq 019 090` (about 0.9 GB from an unaffiliated Hugging Face mirror; see the legal notes in [docs/phase0/data.md](docs/phase0/data.md)), then `scripts/autoware/pandaset_to_bag.py`. The converter runs on the plain host `python3` (not `python3 -I`: it needs the user site) with `numpy`, `rosbags`, `PyYAML` and `Pillow`, which a clean machine does not have (the script stops with `ModuleNotFoundError: No module named 'numpy'`). Install them first: `python3 -m pip install --user numpy rosbags PyYAML Pillow` (Debian/Ubuntu need the package `python3-pip` for that; a virtual environment that you activate before running the converter works too). The versions are not pinned or recorded anywhere in the repository, and this line was not run on a clean machine.

## 4. Layouts, chips and ports

`config/autoware_tt.ini` is the single source for every pin, chip number, port, profile and deadline. A layout says which chip and port each model uses. `bin/autoware-tt plan` prints the table and checks it (exit 2 when it is inconsistent). The output below is the real output, with the repository path removed and the home directory shown as `~`; the lock column is what a machine gets that copied `scripts/env.local.sh.example` unchanged.

Layout `machine1` (the default): one chip, every model on chip 0 and port 20000, one server at a time.

```
autoware-tt: layout machine1  (config config/autoware_tt.ini)
  One Tenstorrent chip shared by every model; one server at a time.
  concurrent: no   enabled: (none: name a model)   chips: 0
MODEL              PROFILE   CHIP  PORT   CONTAINER                                URL                                                   LOCK
diffusion-planner  default   0     20000  tt-model-diffusion-planner-p150-default  http://tt-model-diffusion-planner-p150-default:20000  ~/ttaw-phase0/ttaw-chip.lock
centerpoint        base      0     20000  tt-model-centerpoint-p150-base           http://tt-model-centerpoint-p150-base:20000           ~/ttaw-phase0/ttaw-chip.lock
yolox              clip6     0     20000  tt-model-yolox-p150-clip6                http://tt-model-yolox-p150-clip6:20000                ~/ttaw-phase0/ttaw-chip.lock
bevdet             default   0     20000  tt-model-bevdet-p150-default             http://tt-model-bevdet-p150-default:20000             ~/ttaw-phase0/ttaw-chip.lock
bevformer          accurate  0     20000  tt-model-bevformer-p150-accurate         http://tt-model-bevformer-p150-accurate:20000         ~/ttaw-phase0/ttaw-chip.lock
  note: chip 0 lock: ~/ttaw-phase0/ttaw-chip.lock (TTAW_CHIP_LOCK unchanged: the file other chip users also lock)
  note: one server at a time: `bin/autoware-tt switch MODEL` replaces the running one
  note: no integrated simulator launch (replay scripts only): yolox bevdet bevformer
autoware-tt: layout checks OK (5 models, ports and chips consistent)
```

Layout `qb2` (`--layout qb2`): the PLAN.md default for a four-chip machine, one model per chip: CenterPoint on chip 0, BEVFormer on 1, YOLOX on 2, Diffusion Planner on 3, ports 20000 plus the chip number. BEVDet is the alternative to BEVFormer on chip 1. **Every chip above 0 is UNTESTED**: no run has used one.

```
autoware-tt: layout qb2  (config config/autoware_tt.ini)
  PLAN.md default layout, four chips, one model each. Chips above 0 are UNVERIFIED.
  concurrent: yes   enabled: centerpoint bevformer yolox diffusion-planner   chips: 0 1 2 3
MODEL              PROFILE   CHIP  PORT   CONTAINER                                URL                                                   LOCK
diffusion-planner  default   3     20003  tt-model-diffusion-planner-p150-default  http://tt-model-diffusion-planner-p150-default:20003  ~/ttaw-phase0/ttaw-chip.chip3.lock
centerpoint        base      0     20000  tt-model-centerpoint-p150-base           http://tt-model-centerpoint-p150-base:20000           ~/ttaw-phase0/ttaw-chip.lock
yolox              clip6     2     20002  tt-model-yolox-p150-clip6                http://tt-model-yolox-p150-clip6:20002                ~/ttaw-phase0/ttaw-chip.chip2.lock
bevdet             default   1     20001  tt-model-bevdet-p150-default             http://tt-model-bevdet-p150-default:20001             ~/ttaw-phase0/ttaw-chip.chip1.lock
bevformer          accurate  1     20001  tt-model-bevformer-p150-accurate         http://tt-model-bevformer-p150-accurate:20001         ~/ttaw-phase0/ttaw-chip.chip1.lock
  note: chip 0 lock: ~/ttaw-phase0/ttaw-chip.lock (TTAW_CHIP_LOCK unchanged: the file other chip users also lock)
  note: chip 1 lock: ~/ttaw-phase0/ttaw-chip.chip1.lock (derived; AUTOWARE_TT_LOCK_1 overrides)
  note: chip 2 lock: ~/ttaw-phase0/ttaw-chip.chip2.lock (derived; AUTOWARE_TT_LOCK_2 overrides)
  note: chip 3 lock: ~/ttaw-phase0/ttaw-chip.chip3.lock (derived; AUTOWARE_TT_LOCK_3 overrides)
  note: chips above 0 are UNVERIFIED: no run has used one; `up` needs --allow-untested-chip for them
  note: KNOWN BLOCKER for concurrent servers: scripts/tt/ttserve.sh refuses to start while ANY other tt-model-* container runs, so a second concurrent server (one model per chip, QB2) cannot start until that pre-flight check is made per chip; this tool does not change ttserve.sh
  note: no integrated simulator launch (replay scripts only): yolox bevdet bevformer
autoware-tt: layout checks OK (5 models, ports and chips consistent)
```

**Changing a cell.** Edit the ini, or override one value for a call with `--set` (repeatable; `chip.<model>=N`, `port.<model>=P`, `profile.<model>=NAME`, `host.<key>=V`), for example:

```
bin/autoware-tt --set chip.centerpoint=1 --set port.centerpoint=20001 plan
bin/autoware-tt --set profile.bevformer=fast url bevformer
```

A layout that breaks an invariant (two models on different chips with one port, an unknown model, a port outside 1024..65535) exits 2.

**The chip lock.** Every command that opens a chip holds a flock file for as long as it uses the chip, so two users never open the same chip. `scripts/tt/ttserve.sh` takes that lock itself and keeps it for the life of the container: **never wrap `ttserve.sh` in `flock`**. Chip 0 keeps `$TTAW_CHIP_LOCK` unchanged (the file other chip users of the machine, gr00t and pi05 on Machine 1, already know); chips above 0 use `<name>.chip<N>.lock` next to it (`AUTOWARE_TT_LOCK_<N>` overrides).

**The multi-server limitation, stated plainly.** `bin/autoware-tt` wraps the unmodified `scripts/tt/ttserve.sh` and sets `TTSERVE_DEVICE_ID`, `TTSERVE_PORT` and `TTAW_CHIP_LOCK` per call. That script's pre-flight refuses to start while any other `tt-model-*` container runs, reads the firmware of every device, and its bare `status` probes only the caller's port. So the QB2 layout (several servers at once) cannot work until `ttserve.sh` is made chip-aware; the requests are in [docs/phase4/README.md](docs/phase4/README.md). On Machine 1 (one server at a time) the limitation does not apply.

## 5. The warm JIT cache

A cold first load compiles kernels on the host. CenterPoint's cold boot is **not** the 74 s of the early model card (that figure is the superseded model-card value, PLAN.md line 225): it is 30.0 s for `base` on Machine 1. The Diffusion Planner needs 120 s, so the exhibition needs a warm cache.

**Where the caches live.** `~/.cache/tt-model/<package>/{cache,weights,tensors}` (the JIT kernels are in `cache`) plus `~/.cache/tt-model/installed.json` and `~/.cache/tt-model/pulled/`, and the weights in `~/.cache/huggingface`. `tt-model` has no option to move them: relocate with a symlink. `XDG_CACHE_HOME` moves `installed.json` but not the model directories (`tt_kernel/compat.py` of the pinned commit says the two then land on different roots), so do not set it.

**`cache-check` and `warm`.**

- `bin/autoware-tt cache-check [MODEL...]` is chip-free and read-only: it checks the image, the pulled manifest, the weights files (sha256 and git blob hashes against the local Hugging Face cache) and the JIT cache, and prints one verdict per model. It exits 0 only when every selected model is WARM with no problem. `--adopt` records the current cache as warm on your word (written as `source: adopted`; refused while a server that uses that cache runs).
- `bin/autoware-tt warm [MODEL...]` uses the chip: it refuses while any `tt-model-*` container runs, then boots every warm profile of every selected model once (`ttserve start`, one warm-up request, `ttserve stop`) and writes a record to `$TTAW_HOME/run/autoware_tt/warm/<package>.json`. It never kills anything; on a failure it sends one graceful stop and exits 4. **It was not run in this session.**

**Verdicts, first match wins.**

| Verdict | Meaning |
| --- | --- |
| COLD | the model's cache directory holds less than 65536 bytes (the threshold `ttserve.sh` uses): the next boot compiles everything |
| UNRECORDED | there is a cache but no warm record: this tool never saw a boot (use `warm`, or `cache-check --adopt` on your word) |
| STALE | the image id or a pinned revision differs from the record, or the cache is smaller than recorded (files were lost) |
| PARTIAL | a warm profile is missing from the record (for example `tiny` was never booted after `base`) |
| WARM | none of the above |

**Measured cold and warm boots.** Machine 1 single measurements (one run each, no repeats), start call to `/health` ok:

| Model and profile | Cold | Warm | Source |
| --- | --- | --- | --- |
| Diffusion Planner `default` | 120.3 s | 9.3 s | [docs/phase0/tt.md](docs/phase0/tt.md) line 131 |
| CenterPoint `base` | 30.0 s | 12.3 s | docs/phase0/tt.md lines 195 to 205 |
| CenterPoint `tiny` | 24.4 s alone; **18.3 s on the cache `base` filled** (only 66 of 153 kernels were cached) | 12.3 s | same |
| YOLOX `clip6` | 54.5 s | never measured | PLAN.md line 225, `docs/phase3/yolox-backend.md` section 12.6 |
| BEVDet `default` | 52.0 s (warm-up 42.7 s of it) | never measured | `docs/phase3/bevdet-results.md` line 89 |
| BEVFormer `accurate` then `fast` | about 54 s, then 32 s on the partly warm cache | never measured | ttserve state files of the Phase 3d session on Machine 1 (`$TTAW_HOME/run/ttserve/tt-model-bevformer-p150-*.state`, `t_serve_start` to `t_startup_complete`: 54.3 s and 32.6 s; not in the repository) |

**Why both profiles of CenterPoint and BEVFormer are booted.** The profiles of one package share one cache directory, and booting the second profile after the first is only partly warm (CenterPoint `tiny` after `base`: 66 of 153 kernels cached). `config/autoware_tt.ini` therefore lists `base tiny` and `accurate fast` as warm profiles, and `warm` boots each once.

**Limits, said plainly.**

- Re-warm after any image or tt-metal change: `cache-check` reports STALE when the image id differs from the record.
- Carrying a warm cache to another machine or to another chip is UNTESTED (every package manifest bakes in `TT_METAL_VISIBLE_DEVICES=0` while `tt-model` is called with `--device-id N`, so whether a server really opens chip N is open until it is measured on a four-chip machine, PLAN.md line 232).
- READY does not cover a one-off compile for an input the server has not seen: BEVDet 0.2 to 1.6 s for a new calibration (`docs/phase3/bevdet-design.md`), BEVFormer the model card's first-request figure of about 6 s (`docs/phase3/bevformer-design.md`, 2.7 s of numba compile measured on Machine 1). `up` and `switch` send `warm_requests` smoke requests (1 unless the ini sets more; see `docs/phase4/README.md` section 9 item 6) and `warm` sends one, all with the package sample, not every shape.

## 6. Exhibition-day card

Chip-free steps first. Verbs marked (chip) open the chip through `scripts/tt/ttserve.sh`.

```
bin/autoware-tt doctor                                  # any FAIL? follow the NEXT lines
bin/autoware-tt cache-check                             # exit 0 only when every model is WARM
bin/autoware-tt up diffusion-planner                    # (chip) start the server, send one request
bin/autoware-tt status                                  # phase and /health of every server that has a ttserve state file
bin/autoware-tt launch planning --backend tt            # (chip) planning simulator on the tt backend
bin/autoware-tt launch planning --backend tensorrt -- --planner diffusion_planner   # same planner on TensorRT (needs the GPU)
bin/autoware-tt demo-diff                               # the backend-switch screen (section 8)
bin/autoware-tt switch centerpoint --yes                # (chip) stops the server THIS tool started on the chip, then starts CenterPoint (a server it did not start: exit 3)
bin/autoware-tt launch logging --backend tt             # (chip) logging simulator with CenterPoint on the tt backend
bin/autoware-tt down --all                              # (chip) graceful stop of every server this tool started; a server it did not start is left running and listed
```

**What `down` and `switch` stop.** Only a server that this tool started: `up` (and `switch`) record every start that really spawned a server in `$TTAW_HOME/run/autoware_tt/started/<container>.json`, with the `t_spawn` time that `ttserve.sh` wrote into the state file of that start. `down` and `switch` need both a live `ttserve` state file and a record whose `t_spawn` matches it. A server somebody else started, for example the owner's Diffusion Planner on Machine 1 (it has a state file and no record), is refused by `switch` and `down <model>` (exit 3, nothing stopped) and left running and listed by `down --all` (exit 0). A restart of the same container by hand after our start makes it foreign again (new `t_spawn`). `--include-foreign` on `switch` or `down` stops such a server anyway: use it only with the owner's agreement. As before, a container without a live state file or with a name the ini does not know (for example `ttaw-aw-viz`) is refused with exit 3. `status` flags a running server that this tool did not start. This was tested only with a stub `ttserve.sh` that writes state files like the real one (the `t_spawn` key itself was checked in the state files of earlier real runs on Machine 1); no real `up` followed by `down` has been run.

`launch` delegates to `scripts/autoware/run_planning_sim.sh` and `scripts/autoware/run_logging_p3.sh`. For `--backend tt` it first requires that `GET /health` of the server answers (else exit 3 and the hint `bin/autoware-tt up <model>`). Only the Diffusion Planner and CenterPoint have an integrated launch; YOLOX, BEVDet and BEVFormer run through `scripts/autoware/replay_*.sh`. Mixing backends per module inside one simulator run is out of scope. Note that `run_planning_sim.sh` starts the stock rule-based planner unless the Diffusion Planner is asked for (`--backend tt` implies it; for TensorRT append `-- --planner diffusion_planner`). `switch` stops the incumbent server: a simulator that talks to it sees a server outage.

**If something goes wrong on the day.**

- **ORPHAN** in `status`: the server container still holds the chip but its lock-holder process is gone, so the lock no longer protects the chip. Recover with `bin/autoware-tt down <model>` (a graceful `ttserve.sh stop`; `status` also prints the exact command). Never `kill -9`, never `docker kill`, never `tt-smi -r`. Not exercised on a real ORPHAN: the tests use a stub.
- **A queued lock** (`up` waits, `status` shows `waiting_lock`): another experiment holds the chip lock; nothing was started. `up --wait S` gives up after S seconds and cancels the queued start. Wait for the other user or ask them; do not touch their process. `warm` waits only `warm_lock_wait_s` (20 s) and fails fast.
- **`launch` refused** (non-zero, `refusing to start: other ttaw-aw-* containers are running`): the delegates do not start next to another Autoware stack (`launch planning --backend tt` and `launch logging`; the planning script checks this only for `--backend tt`; the messages are `refusing to start: other ttaw-aw-* containers are running: ...` from the planning script and `REFUSED: other ttaw-aw-* containers are running: ...` from the logging script). On Machine 1 the owner's RViz container `ttaw-aw-viz` is one, so `launch` is refused there while it runs; `launch --dry-run` does not check this. Stop the container only if it is yours; otherwise ask the owner, who may allow `TTAW_SIM_ALLOW_OTHER_STACKS=1` (the delegate then starts next to it and logs a warning; the host CPU is shared).
- **A refused pre-flight** (exit 3, a `[FAIL] <item>` line from `ttserve.sh`): read the item (`docker`, `kmd`, `device`, `hugepages`, `containers`, `fuser`, `port`, `net`, `tt-smi` for the firmware pin) and use the troubleshooting table below. Nothing was started.

Exit codes of `bin/autoware-tt`: 0 ok; 1 a check or command failed; 2 usage or config error; 3 REFUSED by a guard before anything started (no-chip mode, chip occupied, not our server, untested chip, pre-flight refusal, launcher refusal; also `demo-diff --check` when there is no stock parameter file to compare with: it prints NOT CHECKED, never a pass); 4 a server start failed or timed out. `switch` is the one verb where a pre-flight refusal of the new server can come after the old one was stopped; the message says so. `AUTOWARE_TT_NO_CHIP=1` makes `warm`, `up`, `switch`, `down` and `launch` exit 3 before anything is spawned (`--dry-run` still prints).

## 7. Troubleshooting

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| `doctor`: FAIL `host.docker`, "podman shim" | the `docker` on PATH is a podman shim, which `run.sh`, `ttserve.sh` and `tt-model` refuse | put the real rootless Docker (>= 25) first on PATH in `$TTAW_HOME/env.local.sh` |
| docker network `ttaw` missing | the simulation and the server attach through this network | `bin/autoware-tt up` creates a network whose name starts with `ttaw`; `scripts/autoware/run.sh` creates it too; `ttserve.sh --attach-net` alone refuses when it is missing |
| pre-flight: `containers` | some `tt-model-*` container (or any container mapping `/dev/tenstorrent*`) is running | `bin/autoware-tt status`; on Machine 1 use `bin/autoware-tt switch <model>` |
| pre-flight: `fuser` | a process has `/dev/tenstorrent/<N>` open | `fuser -v /dev/tenstorrent/<N>` (read-only); stop the owner's own job, do not kill it |
| pre-flight: `port` | the serve port is in use | free it or change the port with `--set port.<model>=P` |
| pre-flight: `kmd` or `tt-smi` (firmware) | installed version differs from `expect_kmd` / `expect_fw` | ask the owner to run `scripts/tt/update_tt_stack.sh`, or knowingly skip a pin with `--set host.expect_fw=` |
| `up` exit 3 "use switch" | another model holds the chip (Machine 1: one server at a time) | `bin/autoware-tt switch <model> --yes` (it refuses, exit 3, when the server on the chip was not started by this tool: ask the owner, then add `--include-foreign`) |
| `up` or `warm` exit 3 "untested" | chip above 0 | UNVERIFIED territory: `--allow-untested-chip`, with the owner's agreement |
| lock queueing | another user holds `TTAW_CHIP_LOCK` | see section 6; `TTAW_CHIP_LOCK` must be the file the other users lock |
| logging simulator unhealthy, `doctor` WARN `host.rmem_max` | `net.core.rmem_max` below 5242880 | needs sudo (`/etc/sysctl.d/99-ttaw-dds.conf`, section 2); the planning simulator runs without it (default unicast DDS) |
| `cache-check`: STALE | image or revision changed since the warm record | `bin/autoware-tt warm <model>` again (chip) |
| `cache-check`: COLD after an image change | the new image uses a new cache directory content | `bin/autoware-tt warm <model>` (chip); expect the cold times of section 5 |
| `launch --backend tt` exit 3 | no server answers `GET /health` | `bin/autoware-tt up <model>` |
| `launch` fails with "refusing to start / REFUSED: other ttaw-aw-* containers are running" | the delegate scripts refuse (planning: only with `--backend tt`) while any other `ttaw-aw-*` container runs; on Machine 1 the owner's `ttaw-aw-viz` is one | stop it if it is yours; else ask the owner, who may agree to `TTAW_SIM_ALLOW_OTHER_STACKS=1` (section 6) |
| `doctor`: FAIL `tt.weights.<model>` | weights missing, incomplete or corrupt | `bin/autoware-tt prefetch --weights <model>` |

## 8. The backend switch

Per module, the stock parameter file gets four lines (the Diffusion Planner replaces `backend: "tensorrt"` and adds three more). The rendered files come from `bin/autoware-tt backend render` (default output directory `$TTAW_HOME/logs/aw_sim/autoware_tt_params/<layout>`, which the simulator scripts mount at `/ttaw_logs/autoware_tt_params/<layout>`; `--out DIR` writes elsewhere, outside the repository and the workspaces) and are verified against the stock files by `bin/autoware-tt backend verify`.

**Prerequisite: the stock parameter files.** `backend render|diff|verify`, `demo-diff --write-doc` and `demo-diff --check` read the five stock parameter files of the built baseline workspace (`$TTAW_HOME/aw_ws/src`, or `aw_ws_tt/src`; `--ws DIR` points elsewhere). On a new machine they exist only after section 3, step 5 (the 7 minute build); before that `backend render|diff|verify` and `demo-diff --write-doc` fail with exit 1 and `demo-diff --check` exits 3 and prints `NOT CHECKED` (never a pass: a script that reads exit 0 as "current" must not get one from a machine that compared nothing). The live screen needs them too and falls back as described below.

| Module | Launch argument that hands over the file | Launch |
| --- | --- | --- |
| `diffusion-planner` | `diffusion_planner_param_path` | integrated (`launch planning`) |
| `centerpoint` | `centerpoint_common_param_path` | integrated (`launch logging`) |
| `yolox` | `yolox_param_path` | replay only (`scripts/autoware/replay_yolox.sh`) |
| `bevdet` | `param_file` | replay only (`scripts/autoware/replay_bevdet.sh`) |
| `bevformer` | `param_file` | replay only (`scripts/autoware/replay_bevformer.sh`) |

The launch-only ROS package [overlay/src/autoware_tt/](overlay/src/autoware_tt/README.md) offers the same choice inside `ros2 launch` (`backend:=tt`); it was never launched (UNVERIFIED) and `bin/autoware-tt` does not depend on it.

**The demo screen.** `bin/autoware-tt demo-diff` prints, in three parts, what you change (the diff lines of each module, with the layout's URLs), what it cost to add the backend (the generated counts of [docs/phase1/backend-diff.md](docs/phase1/backend-diff.md) and the Phase 3 count pages) and the sentence for the booth (without its Markdown markers: a terminal shows them literally). The whole screen is about 80 lines at 100 columns, more than a small terminal holds: `demo-diff --part a` prints only part A, the 4-line diffs of every module (about 45 lines for all five, about 15 with one `MODEL`; `--part b` and `--part c` pick the others, and `--part` can be repeated). The BEVDet request deadline of 300 ms is marked as an unmeasured draft, on the screen and in the snapshot, because no measurement session settled it. `bin/autoware-tt demo-diff --write-doc` writes the deterministic snapshot [docs/phase4/backend-switch-diff.md](docs/phase4/backend-switch-diff.md) (no date, sha256 prefixes of its inputs); `bin/autoware-tt demo-diff --check docs/phase4/backend-switch-diff.md` says whether it is stale. When no stock file is present the live screen falls back to the committed snapshot, **as it is**: it is the screen of layout `machine1`, all five models, wrapped at 100 columns, and the first line says so. `MODEL` names, `--width` and `--part` cannot change it (the first line then ends in `IGNORED: ...`), and `--layout qb2` (or any layout other than the snapshot's) is refused with exit 2 instead of showing the `machine1` URLs on a screen that was asked for `qb2`; on a machine that has the workspace, `bin/autoware-tt --layout qb2 demo-diff` renders the real screen, and `demo-diff --layout qb2 --write-doc --out FILE` writes a snapshot of that layout. The snapshot is generated: do not edit it by hand, and regenerate it after a change to `config/autoware_tt.ini` (the check compares digests).

**The honest cost paragraph.** The switch is 4 added lines per module (the Diffusion Planner also replaces 1). The port was 439 (Diffusion Planner) to 1709 (BEVFormer) raw lines of node production code, plus the shared client `autoware_tt_client`, counted once. The TensorRT code is not removed. The server's Python is not counted. The fair comparison for the planner is the ONNX Runtime backend (439 against 600 raw lines), not TensorRT. The CenterPoint and BEVDet results passed only under acceptance criteria the owner revised after the results were known (PLAN.md line 107); under the original criteria both were FAIL.

## 9. Safety rules

- The chip is shared. Open it only through `bin/autoware-tt` or `scripts/tt/ttserve.sh`, which hold the chip lock for the life of the server.
- **Never `kill -9`** a server or its lock-holder, **never `docker kill`**, **never `tt-smi -r`** (a reset), and never `tt-flash` or `tt update` unattended.
- Stop a server only with `bin/autoware-tt down` or `scripts/tt/ttserve.sh stop` (SIGTERM with a grace period). A server that is still booting is waited for, not killed.
- Never wrap `ttserve.sh` in `flock`. Never edit `scripts/tt/ttserve.sh` while a server it started is running (the holder process executes it in place).
- Containers you did not start (`ttaw-aw-viz`, the owner's model servers) are not yours: do not stop, restart or remove them. For model servers the tool enforces this by default: `down` and `switch` stop only a server whose start this tool recorded (see the card in section 6) and refuse or skip the owner's, which has a state file but no record. `--include-foreign` overrides that; do not use it without asking the owner. Containers without a state file such as `ttaw-aw-viz` are always refused.
- Courtesy on a shared chip: check `bin/autoware-tt status` and `docker ps` before `up`, and stop what you started.
- Data, weights, engines, bags and logs never go into the repository.

## 10. Repository map

| Path | Content |
| --- | --- |
| `bin/autoware-tt` | the one command (wrapper; core in `scripts/tt/autoware_tt.py`) |
| `config/autoware_tt.ini` | pins, chips, ports, profiles, deadlines: the single source |
| `scripts/tt/` | `ttserve.sh` (serve, smoke and stop on the shared chip), `install_tt_tooling.sh`, `update_tt_stack.sh`, the libraries `ttaw_config.py`, `ttaw_cache.py`, `ttaw_backend.py`, the tests `test_autoware_tt*.py` |
| `scripts/autoware/` | launchers, builds, replays and the measurement tooling of Phases 0 to 3 |
| `scripts/data/` | data and ML model fetch scripts |
| `scripts/env.sh`, `scripts/env.local.sh.example` | common environment; template of the machine-local file |
| `overlay/` | the `backend: tt` patches (`overlay/patches/`) and new ROS packages (`overlay/src/`); see [overlay/README.md](overlay/README.md) |
| `docs/phase0` to `docs/phase4` | one directory per phase: [phase 0](docs/phase0/README.md) (environment), [phase 1](docs/phase1/README.md) (the pattern), [phase 2](docs/phase2/README.md) (planning comparison), [phase 3](docs/phase3/README.md) (the other modules), [phase 4](docs/phase4/README.md) (this packaging) |
| `PLAN.md` | the plan (Korean) |

The chip-free tests (stub `docker` and `ttserve.sh`, temporary HOME; nothing is written into the repository):

```
python3 -B -I scripts/tt/test_autoware_tt.py
python3 -B -I scripts/tt/test_autoware_tt_cli.py
python3 -B -I scripts/tt/test_autoware_tt_docs.py      # this README, docs/phase4 and the demo snapshot
```
