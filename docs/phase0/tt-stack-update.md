# Tenstorrent host stack update (2026-11-20)

The host stack was moved to the golden versions of tt-cli 1.2.2 (`tt update`, golden manifest v4.0.0,
tt-installer 3.6.3) with `scripts/tt/update_tt_stack.sh`, then the pinned model images were re-validated.
Result: **no regression** on firmware 19.15.0.0 with the unchanged tt-metal pin (`44d6650`).

## What changed

| Component | Before | After |
| --- | --- | --- |
| Device firmware bundle (p150a) | 19.12.0.0 | **19.15.0.0** (cm 0.37.0, eth 1.12.2, dm_app 0.31.0) |
| KMD (`tenstorrent-dkms`) | 2.11.0 | 2.11.0 (same; loaded module `srcversion` equals the one on disk) |
| `tenstorrent-tools` (hugepages) | 1.4.1 | 1.4.1 (same) |
| SFPI (`/opt/tenstorrent/sfpi`) | 7.69.0 | 7.71.0 |
| Managed venv `~/.tenstorrent-venv` | Python 3.10, tt-smi 6.1.0, tt-flash 3.6.4, tt-umd 0.9.8, pyluwen 0.8.5 | Python 3.12, tt-smi 6.7.0, tt-flash 4.1.0, tt-umd 0.9.12, pyluwen 0.10.0 |
| `tt-metalium` wrapper script | existing | rewritten by the installer (container image **not** pulled: `--no-pull-container-images`) |

Not changed: no reboot (`--reboot-option=never`; the installer prints "Please reboot your system to complete the setup", but the KMD did not change, so none was needed), no downgrade (`--update-firmware=on` only moves forward),
no container runtime installed, `tt-inference-server` / `tt-studio` left alone. The golden `tt-smi` 6.7.0 and
`tt-umd` 0.9.12 are exactly the versions in the model packages' `requirements.lock`, so the host now matches
the toolchain the images were built with.

Side effects to know about:

- The venv was recreated for Python 3.12. Everything that had been installed into the old 3.10 environment is gone;
  in particular `~/.tenstorrent-venv/bin/hf` still exists but fails (`huggingface_hub` is missing). This project
  therefore uses its own isolated venv for the Hugging Face CLI (`HF_BIN`, set in the machine-local `env.local.sh`).
- The p150a was reset by the firmware flash; the device node and the 1 GiB hugetlbfs file stayed in place.
- `tenstorrent-hugepages.service` is in the `failed` state both before and after the update (hugepages work
  through the kernel command line `hugepagesz=1G hugepages=4`); this is unrelated to the update.
- DKMS lists a stale `tenstorrent/2.5.0` entry (kernel 5.15) next to 2.11.0 and shows 2.11.0 for the running kernel
  as `built`; the loaded module is the 2.11.0 one from `updates/dkms`. This predates the update. Re-check after the
  next kernel upgrade.

## Re-validation of the pinned images (same scripts, same inputs as before the update)

`scripts/tt/ttserve.sh` pre-flight, start, package smoke test, 20 warm requests, graceful stop. UMD logs
`Established firmware bundle version: 19.15.0` and no version warning. Every smoke test passed with
`dispatch=eth`, grid 12x10, 120 cores, fallback none.

| Model (profile) | Metric | Before (FW 19.12.0.0) | After (FW 19.15.0.0) |
| --- | --- | --- | --- |
| Diffusion Planner | warm boot to READY | 9.3 s | 9.3 s |
| | device time, mean | 21.00 ms | 20.97 ms |
| | server total, mean | 26.61 ms | 26.48 ms |
| | trajectory ADE / FDE vs reference | 0.0079 / 0.0192 m | 0.0079 / 0.0192 m |
| CenterPoint (base) | warm boot to READY | 12.3 s | 12.3 s |
| | sample, server total, mean | 23.23 ms | 24.01 ms |
| | sample, device, mean | 11.82 ms | 12.00 ms |
| | 2-sweep PandaSet cloud (214,301 points), total, p50 | 56.48 ms | 56.35 ms |
| | detections vs reference | 10/10, recall 1.0, precision 1.0 | 10/10, recall 1.0, precision 1.0 |
| CenterPoint (tiny) | warm boot to READY | 12.3 s | 12.3 s |
| | sample, server total, mean | 14.65 ms | 14.33 ms |
| | 2-sweep cloud, total, p50 | 47.53 ms | 47.00 ms |

Differences are within about 4 percent (the largest is CenterPoint base on the shipped sample: 23.23 to 24.01 ms mean). Host load was low in all re-validation runs (loadavg about 1 on 32 CPUs).
After each stop: no container left, `fuser` empty, chip lock free, 3 of 4 1G hugepages free (the same state as before:
one page is held by the persistent `/dev/hugepages-1G/tenstorrent` file), firmware unchanged, no tenstorrent kernel log lines.

Not re-measured: cold boots (the JIT cache stayed warm; compilation is host-side and does not depend on the
firmware). Not tested: the user's other tt-metal checkouts and `tt-model/*` images (other experiments on the shared chip) on the new
firmware; they use other tt-metal commits.

## Rolling back the firmware

Only if a regression appears. The 19.12.0 bundle is kept next to the other firmware bundles on this host. Flashing
is a hardware change on a shared chip: take the chip lock, make sure nothing has the device open, and use
`tt-flash` from the managed venv with the older bundle and `--force` (a downgrade). Ask first; this project's
scripts never flash or reset the device.

## Reproducing on another machine

```
scripts/tt/install_tt_tooling.sh                 # tt, tt-model (pinned), images
scripts/tt/update_tt_stack.sh --dry-run          # shows the plan, changes nothing
scripts/tt/update_tt_stack.sh --yes              # needs sudo; holds the chip lock, writes before/after snapshots
TTSERVE_EXPECT_FW= scripts/tt/ttserve.sh preflight diffusion-planner-p150   # first look at an unknown firmware
```
