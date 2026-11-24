# chipwatch: a passive log of the chip's own telemetry

The p150a on Machine 1 stopped answering three times in two days (PCIe reads return `0xffffffff`; only a host reboot brings it back). We had no telemetry from before any of the three. `scripts/tt/ttaw_chipwatch.py` writes one line every 30 s, so the next hang leaves a timeline. The default is 30 s, not the 10 s first planned, on purpose: the telemetry reads poke the card (see "It is not free"), and we are diagnosing a card that dies for unknown reasons, so we poke it less.

## What it records

One JSON line per sample: UTC and local time, boot id, host uptime, kernel driver version, `alive` (PCI vendor id is `0x1e52` AND the heartbeat was readable), vendor id, link speed and width, power state, `heartbeat` and `heartbeat_delta`, `hb_stalled` (heartbeat unchanged over two intervals in a row), thermal trip count, the three clocks, temperature (C), power (W), current (A), voltage (V), fan (rpm), and `errors` (every attribute that could not be read, with a short reason, `{}` when all is fine). Event lines (all with `boot_id`): `started` (also firmware bundle and card type), `stopped`, `chip_lost` (alive to dead), `chip_back`, `write_error`, `sampler_error`, `lock_recreated`, `lock_lost`.

Units were checked once on the real card (47.2 C, 20 W, 28 A, 0.716 V, 2086 rpm: 0.716 V x 28 A matches 20 W). The heartbeat advanced by about 10 per second in two reads minutes apart (measured, not documented). Values outside sane bounds (temperature -40..150 C, power 0..600 W, current 0..300 A, voltage 0..2 V, fan 0..20000 rpm, clocks 0..5000 MHz) become `null` with `errors` saying `implausible:<raw>`: a dead card's all-ones read is converted by the 2.12.0 driver into numbers like 65535.999 C.

## Use

    python3 -B -I scripts/tt/ttaw_chipwatch.py start     # detached, every 30 s (--interval S: 5 to 3600)
    python3 -B -I scripts/tt/ttaw_chipwatch.py status    # exit 0 running, 1 not; newest log and its last line time
    python3 -B -I scripts/tt/ttaw_chipwatch.py stop
    python3 -B -I scripts/tt/ttaw_chipwatch.py once      # one sample on stdout, nothing written

Log directory: `${TTAW_HOME:-$HOME/ttaw-phase0}/logs/chipwatch/`: `chipwatch_YYYYMMDD.jsonl` (one file per local day, about 1.6 MB per day, never pruned), `chipwatch.out`, `chipwatch.pid`, `chipwatch.lock`. The running logger holds an exclusive lock on `chipwatch.lock`; `start` and `status` ask the kernel whether it is held, so two `start` calls at once give one logger (the second exits 3), a crash or a reboot cannot leave a false "running", and `stop` signals only a process that is this script and holds the lock. Once per sample the logger checks that the lock file is still the one it holds: if the directory was deleted or moved it re-creates it (`lock_recreated`), and if another logger already took a new lock it writes `lock_lost` and exits 3.

**It must be started again after every host reboot.** No systemd unit and no cron entry was installed.

## It is not free

The `tt_*` and hwmon reads are NOT free. Each one makes the kernel driver reprogram a window register on the card and read from the card's management processor: 10 of the 15 reads of a sample (and two more at start, for the firmware bundle and card type). The PCI config, link speed, link width and power state reads do not. That is why the default is 30 s and the minimum 5 s. The logger was not proven harmless. We are diagnosing a card that dies for unknown reasons, so if the next hang happens while it runs, stopping it for a test period is a fair experiment.

## What it deliberately does not do, and its limits

It never opens `/dev/tenstorrent*`, never runs `tt-smi` or any program that opens the device, never writes to sysfs, never uses sudo, and does not take the chip lock. It does not alert and does not restart anything. Each read has a 2 s limit. A read that blocks is abandoned in a daemon thread and logged as `timeout`, then as `blocked` while it stays stuck; every other attribute is still read. An uninterruptible kernel read is abandoned in a daemon thread and could keep that thread alive until reboot; it cannot stall the loop, and the thread count is capped. A log write that fails (disk full, permissions) never ends the loop: it is counted, printed once to `chipwatch.out`, and a `write_error` line with the count follows when writing works again. The lines are not fsynced, so after a hard host crash the last seconds may be missing.

## Reading a log after a hang

    python3 -B -I scripts/tt/ttaw_chipwatch.py report                # the most recent boot that has a hang
    python3 -B -I scripts/tt/ttaw_chipwatch.py report --boot 73d8    # another boot: the start of its boot_id (the first lines list them)

After a hang you reboot the host and start the logger again, so the log holds the hung boot and the healthy new one. `report` groups the lines by `boot_id` and analyses the most recent boot that has a `chip_lost` event or a dead sample; with none it says "no hang recorded" and shows the newest boot's last sample. It shows that boot's last alive sample, the first dead one with its `errors`, and the rows around them. Synthetic example (from a fake sysfs tree, not the real card; rows shortened):

    boots in the log, oldest first:
      73d84470 2026-11-24T10:00:00Z .. 2026-11-24T10:05:00Z  samples 11  dead 3  chip_lost 1
      a1b2c3d4 2026-11-24T10:20:00Z .. 2026-11-24T10:21:30Z  samples 4  dead 0  chip_lost 0
    analysing boot 73d84470 (the most recent boot with a chip_lost event or a dead sample), 11 samples
    last alive sample: #8 at 2026-11-24T10:03:30Z; first dead sample: #9 at 2026-11-24T10:04:00Z
    ts_utc alive vendor_id heartbeat_delta hb_stalled temp_c power_w aiclk link_speed link_width power_state
    2026-11-24T10:03:30Z True 0x1e52 300 False 58.3 48.5 1350 32.0 GT/s PCIe 8 D0
    2026-11-24T10:04:00Z False 0xffff None False 58.3 48.5 None 32.0 GT/s PCIe 8 D0
    errors of the first dead sample: {"tt_heartbeat": "ENOENT", "tt_aiclk": "ENOENT", ...}

The last alive row is the last good moment; look at temperature, power and the thermal trip count just before it. `hb_stalled` true while `vendor_id` is still `0x1e52` means the firmware stopped before the PCIe link did. `vendor_id` `0xffff` means the card fell off the bus; link speed, width and power state in the last rows show whether the link degraded first. A gap in the timestamps with a new `boot_id` is a reboot; a gap with the same `boot_id` and no `stopped` line means the logger itself was killed.

Tested chip-free against a fake sysfs tree (`scripts/tt/test_ttaw_chipwatch.py`, which also runs `report` on two-boot logs). Sampled once on the live chip. What the real driver returns from a dead card (an error, garbage, or a read that blocks) has not been observed; the code handles all three, from the brief.
