# Phase 0: Tenstorrent side (p150a)

Part of the Phase 0 record, see `README.md` for the overall status.

**Firmware note.** The measurements in parts 2 and 3 were taken on firmware 19.12.0.0. The stack was then updated to 19.15.0.0
(`tt-stack-update.md`) and the warm-boot, smoke and warm-request numbers were re-measured with the same scripts (cold boots were not): no regression
(within about 4 percent, same trajectories). `ttserve.sh` now pins 19.15.0.0 by default (`TTSERVE_EXPECT_FW=` with an empty value skips the pin).

**Compatibility with the shared chip.** The p150a is shared with the user's other experiments through `flock $TTAW_CHIP_LOCK`.
`scripts/tt/ttserve.sh` takes that lock itself and keeps it for the whole life of the container. Do not wrap it in `flock`
(it refuses when it inherits the lock fd).

## Part 1. Tooling and images (T1)

Scope: install the Tenstorrent serving tooling in isolated environments and pull the two prebuilt model images. This stage never opens the chip. Status: **success**, with every item observed on Machine 1 (RTX 5090 + p150a, rootless Docker 28.5.2).

### Summary

| Item | Result |
| --- | --- |
| tt-model-manager | commit `0ca9e4001e81e14504a12a4f398ad1858b92d137` (2026-10-26, also the current `main`), version 0.1.0 |
| tt-model venv | `$TTAW_HOME/venv/tt-model`, Python 3.12.13, editable install from the repo's `uv.lock` |
| tt CLI | `tenstorrent==1.2.2` in `$TTAW_HOME/venv/tt-cli`; only `--version` and `--help` were run |
| Diffusion Planner image | `tt-model/diffusion-planner-p150:a2386953943b`, 3.02 GB loaded, pulled in 66.7 s |
| CenterPoint image | `tt-model/centerpoint-p150:458d0316a799`, 3.21 GB loaded, pulled in 68.6 s |
| Installer | `scripts/tt/install_tt_tooling.sh` (idempotent, about 5 s when everything is in place) |

### 1. Tooling

**Pin.** Cloned `https://github.com/tenstorrent/tt-model-manager` anonymously and checked out `0ca9e4001e81e14504a12a4f398ad1858b92d137`, the commit tt-cli's `supplement.toml` records as `golden_version`. It is also the current head of `main`, so no newer commit was needed. Schema compatibility holds: this commit accepts manifest schemas {5, 5.1, 6}, and both packages are schema 5.1, kind `tt-dit-server`, built with tt-model 0.1.0.

**tt-model venv.** `pyproject.toml` requires Python >= 3.10. The venv is created with
`UV_PROJECT_ENVIRONMENT=$TTAW_HOME/venv/tt-model uv sync --frozen --python 3.12 --project $TTAW_HOME/src/tt-model-manager`,
which installs tt-model editable together with the dependency versions from the repo's `uv.lock` (huggingface-hub 2.2.0, typer 0.27.1, pydantic 2.13.4). A plain `uv pip install -e .` resolved huggingface-hub 2.4.0 instead, so the lock-based path is the reproducible one. `tt-model --version` prints `0.1.0`.

**tt CLI.** `uv pip install 'tenstorrent==1.2.2'` into its own venv (`tt-cli`). `tt --version` prints `tt 1.2.2` and `tt --help` lists update, self, serve, agent, launch, device, model, config and report. The run used `TT_TELEMETRY_DISABLED=1 DO_NOT_TRACK=1 TT_NO_UPDATE_CHECK=1`. `tt update` was not run. The existing `~/.config/tenstorrent` files were not modified.

### 2. How tt-model is driven (from its docs and source)

- `tt-model serve [--device-id N] [--port P] [--profile NAME] [--print] [--detach] [--no-weights] [--local-only] [--refresh] <repo>`. Everything after the repo is passed through to the server. `--port` has to come before the repo because it moves both the docker publish mapping and the server's own port. Default port 20000, walking up when busy.
- There is no flag or environment variable for cache directories or container env. Caches are fixed at `~/.cache/tt-model/<model>/{cache,weights,tensors}` and the HF cache at `$HF_HOME` (default `~/.cache/huggingface`). Per-profile env comes from the package manifest.
- CenterPoint base versus tiny is a **serve profile**: `--profile base` (default) or `--profile tiny`. One image serves both; the profile only changes `CENTERPOINT_VARIANT` and the container name. `tt-model profiles changh95/centerpoint-p150` lists them. The two variants cannot run in one process.
- Readiness for `tt-dit-server` is the log line `Application startup complete`; the watch times out after 4 h unless `TT_MODEL_READY_TIMEOUT` is set. `tt-model stop` sends SIGTERM with a 120 s grace period, and an unclean stop triggers `tt-smi -r all` in a throwaway container of the same image.
- Container names are fixed as `tt-model-<name>-<profile>`. At this pin the `ttaw-` naming rule cannot be applied to these containers.

### 3. Pulling the images

`tt-model -v pull changh95/diffusion-planner-p150` and the same for `centerpoint-p150`, run in the background with logs in `$TTAW_HOME/logs/t1_pull_*.log`. The pull preflight (Docker >= 25, rootless detection) raised no complaint. Weights are not fetched by `pull`; they are prefetched by `serve`.

| | Diffusion Planner | CenterPoint |
| --- | --- | --- |
| HF revision | `356a2f08dba8ad0dce820ddcb7057e0fda1c6d7b` | `5995f578411912bc0da0acef95875101d3f0b7f6` |
| HF download (whole snapshot) | 910,909,319 B (image layers 903,555,764 B) | 986,144,922 B (image layers 968,610,325 B) |
| `docker load` | 31.9 s | 33.0 s |
| Wall time | 66.7 s | 68.6 s |
| Image tag | `tt-model/diffusion-planner-p150:a2386953943b` | `tt-model/centerpoint-p150:458d0316a799` |
| Docker image ID | `698636dabb16...` | `18529ee3f80e...` |
| Loaded size / layers | 3,017,853,353 B / 23 | 3,212,391,691 B / 23 |
| Weights repo @ revision (fetched at serve) | `AutowareFoundation/diffusion_planner` @423efde | `AutowareFoundation/lidar_centerpoint` @494c817 |

**Tag versus `build_info.json`.** The tag suffix is the first 12 hex characters of the OCI index digest recorded as `image.digest` in both `tt_kernel_manifest.json` and `build_info.json` (DP `sha256:a2386953943b...`, CP `sha256:458d0316a799...`), and `build_info.json`'s `image.tag` equals the docker tag. The Docker image **ID** is a different value, by design. This Docker (classic image store) identifies the loaded image by its config digest, whereas the manifests record the index digest. The installer verifies the link by walking the OCI index published in the HF repo (index, then the linux/amd64 manifest, then its config digest) and checking that the config digest equals the docker image ID. It also checks that tt-model's own record (`image_loaded_id`) agrees.

The images that were already on the host (other `tt-model` images, the tt-metalium dev image, ubuntu:22.04) are unchanged and no container was created.

### 4. docker run argv from `tt-model serve --print --device-id 0`

Shape (DP; the CenterPoint argv is identical apart from names, caches and env):

```
docker run --name tt-model-diffusion-planner-p150-default --user 0:0
  --label org.tenstorrent.tt-model=... --label org.tenstorrent.tt-model.devices=0
  --device /dev/tenstorrent/0:/dev/tenstorrent/0 --ipc host
  --mount type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G
  --volume ~/.cache/huggingface:/hf --env HF_HOME=/hf
  --volume ~/.cache/tt-model/diffusion-planner-p150/cache:/cache --env TT_METAL_CACHE=/cache
  --volume ~/.cache/tt-model/diffusion-planner-p150/weights:/weight-cache --env TT_DIT_CACHE_DIR=/weight-cache
  --volume ~/.cache/tt-model/diffusion-planner-p150/tensors:/tensor-cache --env TT_CACHE_PATH=/tensor-cache
  --publish 20000:20000
  --env DIFFUSION_PLANNER_DISPATCH=eth --env DIFFUSION_PLANNER_NUM_CQS=1 --env DIFFUSION_PLANNER_VARIANT=default ...
  --env HF_MODEL=AutowareFoundation/diffusion_planner --env MESH_DEVICE=P150
  --env TT_MESH_GRAPH_DESC_PATH=/opt/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
  --env TT_MESH_SHAPE=1x1 --env TT_METAL_VISIBLE_DEVICES=0 --env TT_WEIGHTS_REVISION=423efde67f5414734da43a7ad856c17ceb8b51aa
  tt-model/diffusion-planner-p150:a2386953943b
  python -m uvicorn --host 0.0.0.0 --port 20000 --lifespan on tt_diffusion_planner.server.app:app
```

`--user 0:0` is the rootless choice (root in the container maps to the host uid). The real `serve` adds `--detach`; the printed form omits it. The full argv for DP/default and CP/base/tiny is saved in `$TTAW_HOME/run/t1_serve_print_*.txt`. A read-only run of tt-model's own `preflight(need_devices=True)` passed: docker 28.5.2 (rootless), `/dev/tenstorrent`, `/dev/hugepages-1G`.

Note: `serve --print` on a package that is not pulled yet auto-pulls it and prefetches the weights, so it is only side-effect free after `pull`. That is why the pull came first in this stage.

### 5. Installer: `scripts/tt/install_tt_tooling.sh`

Reproduces sections 1 to 3 on a clean machine given network access, git, curl, uv and a Docker >= 25. Options: `--models`, `--skip-cli`, `--skip-pull`, `--force-pull`, `--print-argv`. Environment overrides: `TTM_COMMIT`, `TTM_REPO_URL`, `TT_CLI_VERSION`, `TTAW_PY`, `TTAW_MODEL_REVISIONS` (pin HF revisions as `repo@sha`). It sources `scripts/env.sh`, hard-codes no absolute home path, and writes nothing inside the repo. It ends with a five-check verification per image (tag suffix, docker presence, tt-model record, `build_info.json`, OCI config digest) and writes `$TTAW_HOME/run/t1_tt_tooling.json`.

Validated by running it: a no-op pass on the pulled state (5.3 s), `--force-pull` of one model (22 s), a real re-pull after removing the project's own centerpoint image (54 s, all checks true), and a pass with a separate fresh `TTAW_HOME` (new clone and venvs). `tt-model pull` always downloads the whole snapshot (about 1 GB) before deciding anything, so the script skips the pull when the image is already verified.

### 6. Notes and open points for the serve stages

- The chip is not locked by tt-model: hold `$TTAW_CHIP_LOCK` from before `serve` until after `stop`.
- Only one model fits on the p150a at a time; stop with `tt-model stop <repo>` and never `docker kill`.
- tt-model state lives in `~/.cache/tt-model` (no override) and weights in `~/.cache/huggingface`; neither existed with content before this stage.
- Boot and JIT time, `/health`, `/predict` and a clean `stop` were not part of this stage (it never opened the chip); they were verified in parts 2 and 3.

## Part 2. Diffusion Planner server (T2)

**Status: PASS.** `changh95/diffusion-planner-p150` (image `tt-model/diffusion-planner-p150:a2386953943b`, weights `AutowareFoundation/diffusion_planner@423efde67f54`, tag v5.0) was served and smoke-tested on the shared p150a with the package's own `server/smoke_test.py`, unmodified. It ran one cold boot (empty JIT cache), one warm boot, and two graceful stops.

### What was built

`scripts/tt/ttserve.sh` wraps `tt-model serve|stop` so the chip lock is held for the whole lifetime of the container. It is model-agnostic (the Diffusion Planner and CenterPoint have been run end to end).

| command | what it does |
|---|---|
| `preflight [model]` | read-only checks, see below |
| `start <model> [profile] [--wait [s]]` | pre-flight, then a detached lock-holder (`setsid nohup bash ttserve.sh __holder`): `flock -w 3600` on `$TTAW_CHIP_LOCK` with the fd kept open, pre-flight again inside the lock, `tt-model serve --device-id 0 --port 20000`, then `docker wait <container>`. The lock is released when the holder exits, i.e. when the container is gone. Children run with the lock fd closed. |
| `wait <model> [profile] [s]` | polls until READY and prints the boot-time breakdown. It never stops anything. |
| `status [model]` | container state, published port, `GET /health`, lock state (from `/proc/locks`), holder phase |
| `smoke <model> [profile] [-n N]` | extracts the package code from the image once, runs the package's `smoke_test.py` with plain stdlib `python3 -I`, then does 1 untimed plus N timed `POST /predict` of the package sample and prints mean/p50/p95 of `timing_ms` and of the client round trip, with host loadavg |
| `stop <model> [profile]` | `tt-model stop` (SIGTERM, 120 s grace), waits for the holder to exit, then verifies: container gone, flock free (`flock -n`), `fuser`, free hugepages, `tt-smi -s` firmware, `journalctl -k` lines since start. Never `kill -9`, `docker kill` or `tt-smi -r`. |

Pre-flight (refuses to start otherwise): real Docker >= 25 (not the podman shim); `modinfo tenstorrent` == 2.11.0; `tt-smi -s` firmware bundle == 19.15.0.0 (`TTSERVE_EXPECT_FW`, it was 19.12.0.0 when measured); `fuser /dev/tenstorrent/0` empty; at least 1 free 1G hugepage; no running container that can hold the chip; port 20000 free. The version pins are environment variables (`TTSERVE_EXPECT_KMD`, `TTSERVE_EXPECT_FW`), so the script ports to other hosts. The container rule is relaxed, see caveat 2.

Verified before use with a fake `tt-model`: lock held while the container runs, double start refused, stop in phase ready, stop while the holder waits for a lock held by someone else, stop during the prefetch phase (no container yet), and the refusal paths.

### Boot and smoke results (p150a, FW 19.12.0.0, KMD 2.11.0)

`/info` on this p150a: `dispatch=eth`, `grid=12x10`, `cores=120`, `num_command_queues=1`, `fallback=None`, `arch=blackhole`, `eth_patch=True`, mesh 1x1, variant `default`. This is what the package asserts, so no check was weakened and the `dispatch=worker` override was not needed. `tt-smi` shows `ENABLED_TENSIX_COL=0xfff` (12 columns) and `ENABLED_ETH=0x3edf`.

| boot | start call to `/health` ok | `tt-model serve` | container start to "startup complete" | server `boot_ms` | warm-up | host loadavg 1/5/15 |
|---|---|---|---|---|---|---|
| cold (JIT cache absent) | 120.3 s | 117.2 s | 113.7 s | 112,900 ms | 107,269 ms | 0.38 / 0.51 / 0.45 |
| warm (JIT cache 1.4 GiB) | 9.3 s | 7.7 s | 7.2 s | 6,450 ms | 2,248 ms | 2.26 / 1.54 / 0.87 |

The cold boot is about 3x faster than the package's 352-358 s (author's 8-vCPU host; ours has 32 cores for the host-side kernel compile), and the warm boot beats the quoted 13-21 s. Both are single measurements. Cold weight prefetch (58,868,653 B from the HF cache, three ONNX files plus `param.json`) took 3.1 s.

Smoke test (cold boot): `PASS diffusion-planner-p150: profile=default variant=default dispatch=eth grid=12x10 cqs=1 n=80 turn=DISABLE reference=kashiwanoha_dense.reference.json (trajectory ade=0.0079 fde=0.0192; predicted_agents max_abs=3.673) device_ms=22.859 total_ms=31.142 rtt_ms=34.0`. The warm boot gave the same verdict. Gates: ADE <= 0.3 m and FDE <= 1.0 m against the fp32 CPU reference, ETH and 12x10 asserted, a malformed request answers 400.

Input and output: sample `kashiwanoha_dense.npz` shipped in the package (113,893 B, sha256 `d8c2aaefae61e155f5281c8b31920820d442416c653b9354be33d1fe089399f7`, 15 raw float32 tensors: ego at 6 m/s, 17-lanelet route, 88 neighbours, 123 lanes, 60 line strings). The response has `num_poses=80` and a `trajectory` of 80 rows by 7 columns `[x, y, yaw, cos, sin, velocity, acceleration]`. Row 0 is `[0.3644, 0.01, -0.0169, 0.9964, -0.0169, 3.8033, -0.0392]`, the last row `[26.4066, -19.8366, -0.6892, 0.7337, -0.6223, 5.6299, 0.0]`, `turn_indicator=DISABLE`. The response also has `predicted_agents`, `meta` and `timing_ms`.

20 warm requests (1 untimed warm-up first, percentiles by linear interpolation), measured with 1-minute loadavg about 2-3 on 32 CPUs (an Autoware build was running next to it):

| ms | mean | p50 | p95 | min | max |
|---|---|---|---|---|---|
| device | 21.00 | 20.99 | 21.08 | 20.91 | 21.25 |
| total (server) | 26.61 | 26.61 | 26.90 | 26.30 | 26.90 |
| model_call | 22.51 | 22.52 | 22.65 | 22.31 | 22.84 |
| decode | 3.45 | 3.43 | 3.57 | 3.36 | 3.75 |
| preprocess | 0.92 | 0.91 | 0.94 | 0.89 | 0.95 |
| postprocess | 0.50 | 0.53 | 0.62 | 0.39 | 0.65 |
| client round trip (loopback, 150 KB JSON) | 28.74 | 28.54 | 29.58 | 28.18 | 31.36 |

The same test on the warm-boot server (loadavg 2.14) gave device 21.01 / 21.01 / 21.11 and total 26.90 / 26.95 / 27.28. Host load barely moves the device time.

### Stop and chip health

Both stops were clean: `tt-model stop` reported `clean shutdown`, took 1.2 s, and the container log ends with `Closing the model and the device`, `Application shutdown complete`. After the last stop: no `tt-model-*` container left, `fuser -v /dev/tenstorrent/0` empty, the flock free, and `tt-smi -s` identical to the pre-run snapshot (FW bundle 19.12.0.0, cm 0.34.0.0, eth 1.12.0, dm_app 0.28.0.0, gddr 2.16; GDDR corrected and uncorrected errors 0x0; tensix and ETH masks unchanged). `journalctl -k | grep -iE 'tenstorrent|tt-kmd|blackhole'` is the same 7 lines before and after (all from the 18:17 boot). `dmesg` needs root, so that journal is the kernel evidence. No `tt-smi -r` ran.

Disk: JIT cache `~/.cache/tt-model/diffusion-planner-p150` is 1,503,373,466 B (1.4 GiB; `cache/` only, `weights/` and `tensors/` stay empty) and is kept across stops.

### Caveats

1. **tt-model publishes on all interfaces, not loopback.** The composed argv is `--publish 20000:20000`, there is no option for it, and the server has no authentication. `ttserve.sh` puts a generated `docker` wrapper first on PATH for the `tt-model serve` process only. It rewrites `docker run --publish N:N` to `127.0.0.1:N:N`. After READY the holder checks `docker port` and stops the container gracefully if the bind is not loopback. Verified: `20000/tcp -> 127.0.0.1:20000`. Plain `tt-model serve` binds every interface.
2. **Container pre-flight is relaxed on purpose.** The original plan was to refuse on any running `ttaw-` or `tt-model` container. Other `ttaw-aw-*` Autoware containers (from parallel work) came and went during the run, and Phase 1+ needs the Autoware container to run next to the TT server. The default is therefore to refuse on every running `tt-model-*` container (other experiments included) and on any container that maps `/dev/tenstorrent*`; other `ttaw-*` containers are only noted. `TTSERVE_STRICT_CONTAINERS=1` gives the literal rule (tested). The cold start had no `ttaw-*` container running; at the warm start two ran, with no chip device.
3. **Never stop a booting server.** uvicorn runs the whole lifespan (JIT compile, trace capture, 113 s cold) before it acts on SIGTERM, and the port does not answer until startup completes. A `docker stop --timeout 120` mid-boot would end in SIGKILL, and tt-model would then run `tt-smi -r`. `ttserve.sh stop` therefore waits (up to `TTSERVE_BOOT_STOP_WAIT`, default 2400 s) for the boot to settle unless the holder already saw READY. If tt-model's ready watch times out (`TTSERVE_BOOT_TIMEOUT`, default 1500 s) the holder keeps the lock and the container and kills nothing. Not triggered on the real chip.
4. **One 1G hugepage stays used after the first run.** The file `/dev/hugepages-1G/tenstorrent` (1 GiB) is created by tt-metal and reused on the next boot (free pages went 4 to 3 and stayed at 3 on the warm boot). It is not a leak and was not deleted, because other experiments share it. The pre-flight needs at least 1 free page and still passes.
5. **Container names** are fixed by tt-model as `tt-model-<name>-<profile>`; the `ttaw-` prefix cannot be applied to them. Helper containers that ttserve.sh starts itself (`ttaw-pkgfind-*`, `ttaw-pkgextract-*`, `--rm`, no device) read the smoke test out of the image.
6. **Numbers are single runs** under the load stated above. Cold boot was measured once; repeating it needs the JIT cache moved away, which was not done.
7. The package smoke test and the timing loop run on the host with Python 3.10 stdlib only (code extracted from the image into `$TTAW_HOME/run/pkgcode/<image>/`, nothing installed).

Run it: `source scripts/env.sh; scripts/tt/ttserve.sh start diffusion-planner --wait 1500 && scripts/tt/ttserve.sh smoke diffusion-planner -n 20; scripts/tt/ttserve.sh stop diffusion-planner`.

## Part 3. CenterPoint server (T3)

Result: PASS on the shared p150a for both serve profiles (`base`, `tiny`). The package's own `server/smoke_test.py` passes unmodified. `/info` reports `dispatch=eth`, `grid=12x10`, `cores=120`, `eth_patch=true`, `fallback=null`, `num_command_queues=1`, `arch=blackhole`. So the "ETH dispatch and 12x10" assertion that the packages make for a p150b also holds on this p150a, and no override (dispatch=worker) was needed.

### What was run

Everything goes through `scripts/tt/ttserve.sh` (after `source scripts/env.sh`):

| command | what it does |
|---|---|
| `ttserve.sh start centerpoint [base\|tiny] [--wait S]` | Runs the pre-flight, then spawns a detached lock-holder (`setsid nohup bash`). The holder takes `flock -w 3600` on `$TTAW_CHIP_LOCK` and keeps the fd open. It re-runs the pre-flight inside the lock, runs `tt-model serve --device-id 0 --port 20000 --profile <p>` with a `docker` shim that publishes the port on 127.0.0.1 only, then blocks on `docker wait`. The lock is released when the container exits. |
| `ttserve.sh stop centerpoint [profile]` | `tt-model stop` (SIGTERM, 120 s grace), then waits for the holder to exit, then verifies: no container, flock free, pre-flight again (fuser, hugepages, tt-smi firmware), kernel-log lines since start. It never uses `kill -9`, `docker kill` or `tt-smi -r`. If the server is still booting it waits for the boot to settle first, because uvicorn handles SIGTERM only after startup. |
| `ttserve.sh status [centerpoint [profile]]` | Container state, published address, `/health`, lock state (looked up in `/proc/locks`, non-intrusive), holder pid and phase, JIT cache size. |
| `ttserve.sh smoke centerpoint [profile] [-n N] [--bin FILE [--fields ...] [--bin-n N]]` | Runs the package `smoke_test.py` (extracted from the image with `docker run --rm --entrypoint tar`, no device; the smoke test is stdlib-only and runs on host python3). Then it POSTs the package sample (1 untimed warm-up plus N timed requests) and prints mean/p50/p95 of `timing_ms` and of the client round trip. With `--bin` it also times a raw float32 cloud sent as `points.format=bin`. |

Pre-flight (the chip is not opened until all of these pass; they run again inside the lock): real Docker >= 25 and rootless; `modinfo tenstorrent` version == 2.11.0; `tt-smi -s` firmware bundle == 19.15.0.0 (`TTSERVE_EXPECT_FW`, it was 19.12.0.0 when measured); `fuser /dev/tenstorrent/0` empty; at least 1 free 1G hugepage; no running `tt-model-*` container and no container that maps `/dev/tenstorrent*`; port 20000 free. Deviation from the literal "no ttaw- container" rule: other `ttaw-*` containers that do not map the chip (for example the Autoware build containers running alongside) are only noted. `TTSERVE_STRICT_CONTAINERS=1` applies the literal rule.

Measured session (2026-11-20): host AMD Ryzen 9 7950X (16 cores, 32 threads), 124 GB, Ubuntu 22.04, kernel 6.8.0-149; Docker 28.5.2 rootless; tt-model 0.1.0 (0ca9e40); image `tt-model/centerpoint-p150:458d0316a799` (tt-metal 44d6650 plus 2 patches); weights AutowareFoundation/lidar_centerpoint v4.1 (494c8171); p150a with FW bundle 19.12.0.0 and KMD 2.11.0. Container names are fixed by tt-model as `tt-model-centerpoint-p150-base` and `-tiny` (no `ttaw-` prefix possible at this pin).

Sequence: base cold (empty JIT cache) -> smoke and bench -> stop -> base warm -> smoke and bench -> stop -> tiny (cache shared with base) -> smoke and bench -> stop -> tiny warm -> smoke and bench -> stop -> tiny with the cache dir moved aside (isolated cold) -> smoke -> stop. Then lock behaviour tests (status while running, lock held, refusals, simulated other tenant).

### Boot times (start call to `/health` ok; includes 0.1 s lock wait, 0.4 s in-lock pre-flight, 3 s polling granularity)

| boot | start to health ok | tt-model serve | container started to "startup complete" | `/info` boot_ms (warmup phase) | JIT cache hits |
|---|---|---|---|---|---|
| base, cold (empty cache, weights downloaded) | 30.0 s | 26.2 s | 22.9 s | 22,154 ms (13,651 ms) | 0/170 |
| base, warm | 12.3 s | 9.1 s | 8.6 s | 7,854 ms (350 ms) | 170/170 |
| tiny, first boot on the cache shared with base | 18.3 s | 15.8 s | 15.2 s | 14,455 ms (6,684 ms) | 66/153 (43 %) |
| tiny, isolated cold (empty cache) | 24.4 s | 22.0 s | 21.5 s | 20,770 ms (12,248 ms) | 0/153 |
| tiny, warm | 12.3 s | 9.0 s | 8.5 s | 7,713 ms (251 ms) | 153/153 |

The package card quotes cold about 58 s and warm about 12.8 s on an 8-vCPU EPYC host. Cold boot is faster here and warm boot is the same. The fixed cost of about 3.6 s ("build") plus 0.2 s (weights) is in every boot. A cold boot compiles kernels at about 170 requests (base) and 153 (tiny).

JIT cache (`du -sb` of `~/.cache/tt-model/centerpoint-p150/cache`): base only 278.8 MB, tiny only 261.5 MB, base plus tiny 374.3 MB (357 MB in `du -h` units). The two profiles share about 166 MB of kernels, so the cache is shared in one directory and booting tiny after base is only partly warm (the first tiny boot compiled the missing 87 kernels). `weights/` and `tensors/` stay empty (4 KB): CenterPoint does not use them. The whole model dir is 363 MB; the HF weights are 41 MB (base plus tiny files).

### Smoke test results

`python3 -I tt_centerpoint/server/smoke_test.py --url http://127.0.0.1:20000 --wait 60 --manifest <pulled manifest> --profile <p>` printed:

- base: `PASS centerpoint-p150: profile=base variant=base dispatch=eth grid=12x10 cqs=1 n=10 reference=test_pcd.base.reference.json (detections 10/10 recall=1.000 precision=1.000 dscore=0.0128)`
- tiny: `PASS ... profile=tiny variant=tiny ... n=3 ... (detections 3/3 recall=1.000 precision=1.000 dscore=0.0018)`

These match the max score differences on the package card (0.0128 and 0.0018). The test also asserts the profile's pins from the manifest (dispatch, CQs, variant, weights revision), the minimum detections per label, and that a malformed request answers 400.

`/info` device block (exact): `{"dispatch": "eth", "num_command_queues": 1, "dispatch_requested": "eth", "fallback": null, "device_id": 0, "l1_small_size": 65536, "trace_region_size": 134217728, "worker_l1_size": null, "grid": "12x10", "grid_x": 12, "grid_y": 10, "cores": 120, "arch": "blackhole", "eth_patch": true}`.

### Warm request timing

All numbers are server-reported `timing_ms` (ms) plus the client round trip on loopback (`rtt`), 20 requests after 1 untimed warm-up, `mean / p50 / p95`. Measured under host loadavg (1 min) 2.1 to 3.0 on 32 CPUs, because two Autoware build containers were running at the same time. Treat them as light-load numbers.

Shipped sample `test_pcd.npz` (48,048 points, 9,416 pillars, 709 KB request), warm-booted server:

| stage | base | tiny |
|---|---|---|
| total | 23.23 / 23.19 / 24.89 | 14.65 / 14.65 / 14.91 |
| rtt (client) | 27.51 / 27.49 / 29.19 | 18.78 / 18.80 / 19.07 |
| device (H2D + trace + D2H) | 11.82 / 11.79 / 13.33 | 4.76 / 4.76 / 4.91 |
| decode (base64 + npz) | 7.29 / 7.30 / 7.50 | 7.26 / 7.21 / 7.54 |
| preprocess | 1.87 / 1.85 / 1.94 | 1.74 / 1.74 / 1.79 |
| postprocess | 2.11 / 2.13 / 2.31 | 0.80 / 0.79 / 0.97 |
| model_call | 15.81 / 15.80 / 17.45 | 7.32 / 7.35 / 7.49 |

The cold-booted servers gave the same within noise (base total p50 24.22 ms, tiny first-boot 14.66 ms, tiny isolated-cold 15.29 ms). The first request after READY is slower (one-off host read-back setup): base total 135 to 142 ms, tiny 38 to 40 ms. Detections on the sample: 10 (base) and 3 (tiny).

Compared with the card (8-vCPU EPYC-Rome host): served sample total 43.5 / 33.8 ms (base/tiny) and client round trip 51.5 / 41.3 ms. Here, 23.2 / 14.7 ms and 27.5 / 18.8 ms, which is about 0.53x and 0.43x, with the card's 19 ms request decode at 7.3 ms. The card's numbers are on a much slower host, so this mostly shows the host-bound share.

### Realistic 2-sweep cloud sent as `format=bin`

The package cannot rebuild its card's PandaSet sample (`code/scripts/make_samples.py` needs the authors' private research data). The new `scripts/tt/make_cp_cloud.py` builds the same kind of input from the PandaSet subset under `$TTAW_DATA/pandaset`: sequence 019, frames 40 and 39, Pandar64 returns only, moved into the frame-40 lidar-pose frame (stands in for base_link; ground plane about -0.2 to -0.3 m), rows `x, y, z, time_lag` as little-endian float32 (time_lag 0 and 0.09997 s). The PandaSet files are read without unpickling (opcode scan only). Result: 214,301 points (107,146 + 107,155), 3.43 MB raw, 4.57 MB as a JSON request, 26,836 pillars (the card's frame: 213,007 points, 26,730 pillars), `num_points_in_range` 193,972, 93 detections (base) and 78 (tiny). Sent with `points = {"format": "bin", "data": <base64>, "fields": ["x","y","z","time_lag"]}` (a `time_lag` column marks an already densified cloud).

`ttserve.sh smoke centerpoint <profile> -n 20 --bin $TTAW_HOME/run/cp_cloud/pandaset_019_f40_2sweep.bin --bin-n 20`, 20 requests, `mean / p50 / p95` (warm-booted servers):

| stage | base | tiny |
|---|---|---|
| total | 56.43 / 56.48 / 58.22 | 47.55 / 47.53 / 47.99 |
| rtt (client) | 75.07 / 75.04 / 77.15 | 66.07 / 65.95 / 67.30 |
| decode (base64 + JSON + bin) | 32.29 / 32.18 / 33.58 | 31.85 / 31.82 / 32.15 |
| preprocess | 5.66 / 5.66 / 5.74 | 5.74 / 5.75 / 5.81 |
| device | 15.09 / 15.06 / 16.61 | 8.14 / 8.15 / 8.26 |
| postprocess | 2.65 / 2.66 / 2.85 | 1.19 / 1.21 / 1.28 |
| model_call | 23.42 / 23.45 / 25.17 | 15.09 / 15.08 / 15.30 |

The card gives no served number for this frame. Its Python `model()` call on its PandaSet frame is 44.5 ms (base) and 34.8 ms (tiny) on the EPYC host; the server's `model_call` here is p50 23.5 ms and 15.1 ms, so p50 is about 0.53x and 0.43x of the card, the same ratio as for the sample cloud. The card's 6.09 / 2.12 ms is the device-only back-to-back trace replay and is not comparable with the served `device` (which includes H2D and D2H). For a large cloud, request decode (about 32 ms) is more than half of the served total, so the transport format matters more than the model. (The first tiny set had a wider tail, total p95 58.21 ms against p50 47.66 ms, likely build load from other agents.)

### Lock behaviour and clean stops

- While running, `status` shows `container: state=running`, `published: 20000/tcp -> 127.0.0.1:20000`, `/health: ok`, `lock: held (WRITE ...)`, `holder pid=... alive=yes phase=ready`. `flock -n $TTAW_CHIP_LOCK` from another shell fails.
- A second `start` (same or other profile) is refused in pre-flight with the lock untouched. With another process holding the lock, `start` waits (`phase=waiting_lock`, no container); `stop` aborts it cleanly (`phase aborted`).
- Each of the 6 CenterPoint stops (base x3, tiny x3) printed `clean shutdown` in 1.2 to 1.4 s (total 1.3 to 1.6 s including the holder exit), far below the 120 s grace. tt-model never had to kill the server or reset the mesh.
- After the last stop: no container, `fuser /dev/tenstorrent/0` empty, flock free, `tt-smi -s` shows `p150a`, FW bundle 19.12.0.0, TT-KMD 2.11.0, and `journalctl -k` has no new tenstorrent line (only the module-load lines from 18:17 boot). `dmesg` needs root, so the journal was used. No device reset was run by us.

### Caveats

- Hugepages: the first chip open creates `/dev/hugepages-1G/tenstorrent` (1 GiB, owner = your user) and later opens reuse it, so free 1G pages show 3 of 4 from then on and stay at 3. The UMD logs `hwloc_set_area_membind ... Operation not permitted` inside the container; harmless on a single-socket host.
- One model at a time on the single chip: base, tiny and the diffusion planner each need their own start after the previous stop.
- Numbers are single-session, under light load from parallel builds, on a Ryzen 9 7950X; they are not comparable one to one with the card's 8-vCPU EPYC numbers.
- The 2-sweep cloud is derived from PandaSet (CC BY 4.0 plus the Dataset Terms) and stays outside the repo under `$TTAW_HOME/run/cp_cloud/`. `make_cp_cloud.py` needs numpy.
- Cold-vs-warm in `ttserve.sh start` is decided from cache size only; a profile that never booted from the shared cache is only partly warm (tiny after base: 66 of 153 kernels cached).
- Container names `tt-model-centerpoint-p150-{base,tiny}` are fixed by tt-model 0ca9e40 and do not carry the `ttaw-` prefix.

## Part 4. Reaching the server from the Autoware container (Phase 1 plumbing)

The server is published on `127.0.0.1` only (rootless Docker is started with host loopback disabled, so a container cannot use
`172.18.0.1` or `localhost` to reach it), and the `tt-model` container sits on Docker's default bridge, not on the `ttaw`
network where `run.sh` puts the Autoware containers. Verified by an independent check: from a `ttaw` container
`http://172.18.0.1:20000/health` is refused and the container name does not resolve.

`ttserve.sh` can attach the server container to the Autoware network:

```
source scripts/env.sh
scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw   # or TTSERVE_ATTACH_NET=ttaw
# prints: in-network URL (docker network ttaw): http://tt-model-diffusion-planner-p150-default:20000
```

Checked on the real chip: `GET /health` answers from a throwaway container on `ttaw` by container name; the loopback publish is
unchanged (the server stays unreachable from the LAN). `start --wait` exits 4 when the server is READY but the attach failed (the
server is left running; the message gives the `docker network connect` command). `status` prints the in-network URL and whether the
container is connected. The `ttaw` network must exist (`run.sh` creates it); this script never creates networks.

## Independent verification (T4) and the fixes that followed

An independent verifier re-ran the TT track from the repo scripts only (preflight, start, smoke, stop for the Diffusion Planner and
CenterPoint base, four real chip boots in all, all stops graceful, no reset). Result: **partial**, the functional claims hold.

Confirmed:

- Image tags equal the digests in the Hugging Face `build_info.json` files; the installed `tt-model` is commit `0ca9e40`.
- Smoke tests PASS; numbers reproduce within +1 to +10 percent while the host load was 5 to 8 times higher; ADE/FDE identical; warm boot 9.8 s (DP) and 12.3 s (CP).
- The flock spans the whole container lifetime and is not leaked; stops are graceful (SIGTERM, no SIGKILL); the server is published on loopback only; a port clash is handled; the installer is idempotent.

Not confirmed, or wrong in the first version of this document:

- "4 free hugepages after a stop" is the wrong expectation: 3 of 4 free is the steady state, because the 1 GiB file `/dev/hugepages-1G/tenstorrent` persists and is reused (the documents above already say so).
- Cold boots (DP 120 s, CP 30 s / 24 s) and the tiny profile were not re-measured by the verifier (the JIT caches were left alone).
- Reproduced defects, now fixed in `scripts/tt/ttserve.sh` and re-verified by a second independent agent (all confirmed, no regressions):
  1. An orphaned container after `kill -9` of the lock holder was not reported. `status` and the pre-flight now print **ORPHAN** with the recovery command (`ttserve.sh stop <model>`), whether the lock is free or has already been taken by someone else. It cannot be prevented (no watchdog covers its own SIGKILL): never `kill -9` the holder.
  2. An abandoned `start --wait N` (timed out while queued for the lock) silently took the chip later. The queued start is now cancelled when the wait times out in `waiting_lock` or `preflight`.
  3. `flock $TTAW_CHIP_LOCK ttserve.sh start` made the holder wait on its own inherited lock fd. `start` now refuses when one of its fds points at the lock file.
  4. A SIGTERMed holder of a server whose `/health` is unreachable waited up to 2400 s before stopping the container; it now stops promptly when the phase was `ready`.
  5. The pin failure messages now say that an empty `TTSERVE_EXPECT_KMD=` / `TTSERVE_EXPECT_FW=` skips the pin.
  6. `install_tt_tooling.sh` now defaults `TTAW_MODEL_REVISIONS` to the two verified Hugging Face revisions (DP `356a2f08`, CenterPoint `5995f578`) instead of `main`.
  7. The post-stop check no longer hard-codes other experiments' container names: only the container this script started is judged, others are noted and ignored.
  8. `tt-smi -s` (a read-only telemetry read) is now done only while the chip lock is held.
  9. New: `--attach-net` / `TTSERVE_ATTACH_NET` (Part 4).
- Remaining limitations: a SIGKILLed holder still releases the lock while the container keeps the chip (detected, not preventable); `tt-model` mounts `~/.cache/huggingface` read-write into a third-party image and `ttserve.sh smoke` runs the package's `smoke_test.py` on the host (integrity is checked against the digest from the same Hugging Face repo, authenticity is not; there is no token on this host); state-file updates are not locked (diagnostic only); `stop` on a queued holder while another experiment holds the lock reports `[FAIL] flock still held` although the cancel worked.
