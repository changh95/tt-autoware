#!/usr/bin/env python3
"""test_ttaw_chipwatch.py - chip-free tests of scripts/tt/ttaw_chipwatch.py (the passive chip telemetry logger).

  python3 -B -I scripts/tt/test_ttaw_chipwatch.py

Hand-run, no pytest. One line per check (`PASS what` / `FAIL what`), then a last line `test_ttaw_chipwatch: N checks passed` (or `M FAILED`).
Exit 0 only when nothing FAILed. Everything runs against a FAKE sysfs tree under a temporary directory (--sysfs-root); the real /sys, the device,
the network and the real $TTAW_HOME are never used (the subprocesses get HOME and TTAW_HOME inside the temporary directory). Takes about 15 s: the
slow scenarios (a blocked read, a full disk) are launched first and judged later, while the other sections run.

LIMIT of the blocked-read tests: a read that blocks is simulated with a FIFO that nobody writes to. A thread blocked in open() on a FIFO is
interruptible by signals; the real driver's blocking paths are not (an uninterruptible kernel read cannot be killed at all). The tests prove the
logic that matters (timeout, no second thread per attribute, the other attributes still read, exit with an abandoned thread), not the kernel side.
"""
import contextlib
import builtins
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SCRIPT = os.path.join(HERE, "ttaw_chipwatch.py")
DOC = os.path.join(REPO, "docs", "phase5", "chipwatch.md")
sys.path.insert(0, HERE)
import ttaw_chipwatch as cw  # noqa: E402

PASSED, FAILED = [0], []
TMP = tempfile.mkdtemp(prefix="test_chipwatch_")
FIFOS = {}
PRE = {}
ADDR = "0000:03:00.0"
KEYS = ["ts_utc", "ts_local", "boot_id", "uptime_s", "kmd_loaded", "alive", "vendor_id", "link_speed", "link_width", "power_state", "heartbeat",
        "heartbeat_delta", "hb_stalled", "therm_trip_count", "aiclk", "arcclk", "axiclk", "temp_c", "power_w", "current_a", "volt_v", "fan_rpm", "errors"]
ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.path.join(TMP, "home"), "TTAW_HOME": os.path.join(TMP, "ttaw_home")}


def check(cond, what, detail=""):
    if cond:
        PASSED[0] += 1
        print("PASS %s" % what)
    else:
        FAILED.append(what)
        print("FAIL %s" % what)
        for line in str(detail).splitlines()[:12]:
            print("     %s" % line)
    sys.stdout.flush()
    return bool(cond)


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


def make_tree(name, hb="793\n"):
    """A fake sysfs tree: returns its root. hwmon is hwmon11 (the number varies on the real machine)."""
    root = os.path.join(TMP, name)
    cls = os.path.join(root, "sys/class/tenstorrent/tenstorrent!0")
    pci = os.path.join(root, "sys/bus/pci/devices", ADDR)
    for fn, val in (("tt_heartbeat", hb), ("tt_therm_trip_count", "0\n"), ("tt_aiclk", "800\n"), ("tt_arcclk", "800\n"), ("tt_axiclk", "960\n"),
                    ("tt_fw_bundle_ver", "19.15.0.0\n"), ("tt_card_type", "p150a\n")):
        put(os.path.join(cls, fn), val)
    for fn, val in (("temp1_input", "47201\n"), ("power1_input", "20000000\n"), ("curr1_input", "28000\n"), ("in0_input", "716\n"), ("fan1_input", "2086\n")):
        put(os.path.join(pci, "hwmon/hwmon11", fn), val)
    for fn, val in (("current_link_speed", "32.0 GT/s PCIe\n"), ("current_link_width", "8\n"), ("power_state", "D0\n")):
        put(os.path.join(pci, fn), val)
    put(os.path.join(pci, "config"), bytes([0x52, 0x1E]) + bytes(62))
    put(os.path.join(root, "sys/module/tenstorrent/version"), "9.9.9-fake\n")
    return root


def cls_attr(root, name):
    return os.path.join(root, "sys/class/tenstorrent/tenstorrent!0", name)


def pci_path(root, *rest):
    return os.path.join(root, "sys/bus/pci/devices", ADDR, *rest)


def hwmon_attr(root, name):
    return pci_path(root, "hwmon/hwmon11", name)


def kill_chip(root):
    shutil.rmtree(os.path.join(root, "sys/class/tenstorrent"), ignore_errors=True)
    put(pci_path(root, "config"), bytes([0xFF, 0xFF]) + bytes([0xFF] * 62))


def make_fifo(path, group="local"):
    os.remove(path)
    os.mkfifo(path)
    FIFOS.setdefault(group, []).append(path)


def release_path(path):
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)              # frees the readers that block in open(); no-op without a reader
        os.close(fd)
    except OSError:
        pass


def release_fifos(group=None):
    for g, paths in list(FIFOS.items()):
        if group is None or g == group:
            for path in paths:
                release_path(path)


def sample(root, **kw):
    return cw.take_sample(root=root, pci_addr=ADDR, chip_class="tenstorrent!0", **kw)


def script(*args, timeout=30, stdin=None):
    p = subprocess.run([sys.executable, "-B", "-I", SCRIPT] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                       timeout=timeout, env=ENV, cwd=TMP, input=stdin)
    return p.returncode, p.stdout, p.stderr


def popen(*args, **kw):
    return subprocess.Popen([sys.executable, "-B", "-I", SCRIPT] + list(args), env=ENV, cwd=TMP, **kw)


def wait_for(cond, limit):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


def read_lines(path):
    try:
        with open(path) as f:
            out = []
            for x in f:
                try:
                    out.append(json.loads(x))
                except ValueError:
                    pass
            return out
    except OSError:
        return []


def samples_of(lines):
    return [x for x in lines if "event" not in x]


def kinds_of(lines):
    return [x.get("event", "sample") for x in lines]


def today():
    return datetime.now().strftime("%Y%m%d")


def loggers_of(out_dir):
    """The pids of live `run` processes of this script that work on out_dir (a scan of /proc)."""
    found = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open("/proc/%s/cmdline" % name, "rb") as f:
                    cmd = f.read()
            except OSError:
                continue
            if out_dir.encode() in cmd and cw.is_chipwatch(int(name)):
                found.append(int(name))
    return found


@contextlib.contextmanager
def quiet(stderr_to=None):
    """Point fd 1 (and fd 2, at stderr_to or the null device) away: the logger writes its messages with os.write to the fds."""
    sys.stdout.flush()
    saved = (os.dup(1), os.dup(2))
    sink = os.open(os.devnull, os.O_WRONLY)
    err = sink if stderr_to is None else os.open(stderr_to, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(sink, 1)
    os.dup2(err, 2)
    try:
        yield
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in set(saved + (sink, err)):
            os.close(fd)


class Job:
    """A subprocess that runs by itself and is judged later (stdout and stderr collected by a waiter thread)."""

    def __init__(self, *args):
        self.t0 = time.monotonic()
        self.p = popen(*args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.out = self.err = self.t1 = None
        self.th = threading.Thread(target=self._wait, daemon=True)
        self.th.start()

    def _wait(self):
        self.out, self.err = self.p.communicate()
        self.t1 = time.monotonic()


def prelaunch():
    """The slow scenarios start now and are judged by their sections later."""
    PRE["t0"] = time.monotonic()
    root = make_tree("once_fifo")
    make_fifo(cls_attr(root, "tt_heartbeat"), "once")
    PRE["once"] = Job("--sysfs-root", root, "once")
    root = make_tree("sigint")
    make_fifo(cls_attr(root, "tt_aiclk"), "sigint")
    out_dir = os.path.join(TMP, "sigint_out")
    PRE["sigint"] = (popen("--sysfs-root", root, "run", "--interval", "5", "--out-dir", out_dir, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), out_dir)
    root = make_tree("full")
    out_dir = os.path.join(TMP, "full_out")
    os.makedirs(out_dir)
    os.symlink("/dev/full", os.path.join(out_dir, "chipwatch_%s.jsonl" % today()))      # every write to this log fails with ENOSPC
    full = open("/dev/full", "w")                                                         # and so do stdout and stderr of the process
    PRE["full"] = (popen("--sysfs-root", root, "run", "--interval", "5", "--out-dir", out_dir, stdout=full, stderr=full), full)


# =====================================================================================================================
def sec_sample():
    print("--- normal sample")
    root = make_tree("normal")
    s = sample(root)
    check(list(s) == KEYS, "the sample has exactly the stable keys, in order", list(s))
    check(s["alive"] is True and s["vendor_id"] == "0x1e52" and s["heartbeat"] == 793, "alive, vendor 0x1e52, heartbeat read", s)
    check((s["temp_c"], s["power_w"], s["current_a"], s["volt_v"], s["fan_rpm"]) == (47.201, 20.0, 28.0, 0.716, 2086),
          "units: milli-degC to C, micro-watt to W, milli-amp to A, milli-volt to V, rpm as is", s)
    check((s["aiclk"], s["arcclk"], s["axiclk"], s["therm_trip_count"], s["link_width"]) == (800, 800, 960, 0, 8), "clocks, trip count and link width are integers", s)
    check((s["link_speed"], s["power_state"]) == ("32.0 GT/s PCIe", "D0"), "link speed and power state are the stripped text", s)
    check(s["kmd_loaded"] == "9.9.9-fake", "kmd_loaded comes from the module version file below the sysfs root (the fake tree, not the real /sys)", s["kmd_loaded"])
    check(s["errors"] == {} and s["heartbeat_delta"] is None and s["hb_stalled"] is False, "errors is empty, the first sample has no delta", s)
    check(re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", s["ts_utc"]) and re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$", s["ts_local"]),
          "ts_utc is ISO seconds with Z, ts_local is ISO seconds with an offset", (s["ts_utc"], s["ts_local"]))
    with open("/proc/sys/kernel/random/boot_id") as f:
        boot = f.read().strip()
    check(s["boot_id"] == boot and isinstance(s["uptime_s"], float) and s["uptime_s"] > 0, "boot_id and uptime_s come from /proc", (s["boot_id"], s["uptime_s"]))
    check(json.loads(json.dumps(s)) == s, "the sample survives a JSON round trip")


def sec_watch():
    print("--- heartbeat delta and stall")
    root = make_tree("watch")
    w = cw.Watch()
    rows = []
    for hb in ("100", "105", "105", "105", "105", "110", None, "120"):
        if hb is None:
            os.remove(cls_attr(root, "tt_heartbeat"))
        else:
            put(cls_attr(root, "tt_heartbeat"), hb + "\n")
        s = w.step(sample(root))[0]
        rows.append((s["heartbeat"], s["heartbeat_delta"], s["hb_stalled"]))
    want = [(100, None, False), (105, 5, False), (105, 0, False), (105, 0, True), (105, 0, True), (110, 5, False), (None, None, False), (120, None, False)]
    check(rows == want, "delta is None first, then the difference; stalled from the 2nd zero delta on; a missing heartbeat resets both", rows)


def sec_dead():
    print("--- dead chip and garbage")
    root = make_tree("dead")
    kill_chip(root)
    s = sample(root)
    check(s["alive"] is False and s["vendor_id"] == "0xffff" and s["heartbeat"] is None, "class dir missing and vendor ffff: alive false, vendor 0xffff, no heartbeat", s)
    check(all(s["errors"].get(k) == "ENOENT" for k in ("tt_heartbeat", "tt_aiclk", "tt_arcclk", "tt_axiclk", "tt_therm_trip_count")), "every missing tt_* attribute is listed with ENOENT", s["errors"])
    check(s["aiclk"] is None and s["temp_c"] == 47.201, "unreadable fields are null, the readable ones stay", s)
    shutil.rmtree(os.path.join(root, "sys/bus"))
    s = sample(root)
    check(s["alive"] is False and s["vendor_id"] is None and s["errors"].get("config") == "ENOENT" and s["errors"].get("temp1_input") == "no_hwmon"
          and s["errors"].get("current_link_speed") == "ENOENT", "the whole device gone: config ENOENT, hwmon attributes no_hwmon, still a complete sample", s["errors"])
    check(list(s) == KEYS, "a dead sample has the same keys as a live one")
    root = make_tree("garbage")
    put(cls_attr(root, "tt_heartbeat"), "not-a-number\n")
    s = sample(root)
    check(s["alive"] is False and s["heartbeat"] is None and s["errors"]["tt_heartbeat"].startswith("bad_value"), "garbage heartbeat: bad_value, alive false although the vendor id is right", s["errors"])
    put(cls_attr(root, "tt_heartbeat"), "4294967295\n")
    s = sample(root)
    check(s["alive"] is False and s["errors"]["tt_heartbeat"] == "implausible:4294967295", "a heartbeat of 0xffffffff is implausible: null, alive false", s["errors"])
    put(cls_attr(root, "tt_heartbeat"), "50\n")
    put(pci_path(root, "config"), bytes([0xFF, 0xFF]))
    check(sample(root)["alive"] is False, "heartbeat fine but vendor id ffff: not alive")
    put(pci_path(root, "config"), b"\x52")
    s = sample(root)
    check(s["alive"] is False and s["errors"]["config"] == "short_read", "a 1-byte config read is reported as short_read", s["errors"])
    put(pci_path(root, "config"), b"")
    put(pci_path(root, "power_state"), "\n")
    s = sample(root)
    check(s["errors"].get("power_state") == "empty" and s["errors"].get("config") == "short_read", "empty files are reported, not crashed on", s["errors"])


def sec_implausible():
    print("--- implausible values of a dead card")
    root = make_tree("implausible")
    # the values the 2.12.0 driver makes out of an all-ones read of a dead card
    for fn, raw in (("temp1_input", "65535999"), ("power1_input", "4293970000"), ("curr1_input", "4294966296"), ("in0_input", "4294967"), ("fan1_input", "4294967295")):
        put(hwmon_attr(root, fn), raw + "\n")
    s = sample(root)
    check((s["temp_c"], s["power_w"], s["current_a"], s["volt_v"], s["fan_rpm"]) == (None,) * 5, "65535.999 C, 4293.97 W, 4294966.296 A and friends become null", s)
    check(s["errors"] == {"temp1_input": "implausible:65535999", "power1_input": "implausible:4293970000", "curr1_input": "implausible:4294966296",
                          "in0_input": "implausible:4294967", "fan1_input": "implausible:4294967295"}, "each one is reported as implausible:<raw>", s["errors"])
    check(s["alive"] is True, "implausible hwmon values do not change alive (vendor id and heartbeat are fine)")
    root = make_tree("implausible2")
    for fn, raw in (("tt_therm_trip_count", "65535"), ("tt_aiclk", "4294967295"), ("tt_arcclk", "65535"), ("tt_axiclk", "99999")):
        put(cls_attr(root, fn), raw + "\n")
    put(pci_path(root, "current_link_width"), "65535\n")
    put(hwmon_attr(root, "temp1_input"), "-41000\n")
    s = sample(root)
    check((s["therm_trip_count"], s["aiclk"], s["arcclk"], s["axiclk"], s["link_width"], s["temp_c"]) == (None,) * 6
          and s["errors"]["tt_therm_trip_count"] == "implausible:65535" and s["errors"]["tt_aiclk"] == "implausible:4294967295"
          and s["errors"]["current_link_width"] == "implausible:65535" and s["errors"]["temp1_input"] == "implausible:-41000",
          "0xffff and 0xffffffff in the 16-bit style fields, clocks above 5000 and -41 C are implausible too", s)
    root = make_tree("edges")
    for fn, raw in (("temp1_input", "-40000"), ("power1_input", "600000000"), ("curr1_input", "300000"), ("in0_input", "2000"), ("fan1_input", "20000")):
        put(hwmon_attr(root, fn), raw + "\n")
    put(cls_attr(root, "tt_heartbeat"), "65535\n")
    put(cls_attr(root, "tt_aiclk"), "5000\n")
    s = sample(root)
    check(s["errors"] == {} and (s["temp_c"], s["power_w"], s["current_a"], s["volt_v"], s["fan_rpm"]) == (-40.0, 600.0, 300.0, 2.0, 20000)
          and s["heartbeat"] == 65535 and s["aiclk"] == 5000 and s["alive"] is True, "the bounds are inclusive, and a heartbeat of 65535 is a normal value", s)
    root = make_tree("dead_all_ones")
    for fn in ("tt_heartbeat", "tt_therm_trip_count", "tt_aiclk", "tt_arcclk", "tt_axiclk"):
        put(cls_attr(root, fn), "4294967295\n")
    put(pci_path(root, "config"), bytes([0xFF, 0xFF]))
    s = sample(root)
    check(s["alive"] is False and s["heartbeat"] is None and all(s["errors"][k].startswith("implausible") for k in ("tt_heartbeat", "tt_aiclk")),
          "a card that answers all-ones everywhere is a dead sample with null fields", s)


def sec_events():
    print("--- chip_lost / chip_back")
    root = make_tree("events")
    w = cw.Watch()
    r1 = w.step(dict(sample(root), ts_utc="T1"))
    r2 = w.step(dict(sample(root), ts_utc="T2"))
    kill_chip(root)
    r3 = w.step(dict(sample(root), ts_utc="T3"))
    r4 = w.step(dict(sample(root), ts_utc="T4"))
    make_tree("events")
    r5 = w.step(dict(sample(root), ts_utc="T5"))
    r6 = w.step(dict(sample(root), ts_utc="T6"))
    check(kinds_of(r1 + r2) == ["sample", "sample"], "no event while the chip stays alive")
    check(kinds_of(r3) == ["sample", "chip_lost"] and r3[1]["ts_utc"] == "T3" and r3[1]["last_alive_ts_utc"] == "T2",
          "alive to dead: one chip_lost with the time of the last alive sample", r3)
    check(r3[1]["boot_id"] == r3[0]["boot_id"] and r5[1]["boot_id"] == r5[0]["boot_id"], "chip_lost and chip_back carry the boot_id of their sample", (r3[1], r5[1]))
    check(kinds_of(r4) == ["sample"], "no second chip_lost while it stays dead")
    check(kinds_of(r5) == ["sample", "chip_back"] and r5[1]["dead_since_ts_utc"] == "T3" and r5[1]["last_alive_ts_utc"] == "T2",
          "dead to alive: one chip_back with dead_since and the last alive time", r5)
    check(kinds_of(r6) == ["sample"], "no second chip_back")
    w2 = cw.Watch()
    kill_chip(root)
    check(kinds_of(w2.step(sample(root))) == ["sample"], "a logger that starts on a dead chip writes no chip_lost")


def sec_timeout():
    print("--- one blocking read")
    cw._blocked.clear()
    root = make_tree("fifo")
    make_fifo(cls_attr(root, "tt_aiclk"), "t1")
    before = threading.active_count()
    t0 = time.monotonic()
    s = sample(root)
    took = time.monotonic() - t0
    check(took < 4.0 and s["errors"].get("tt_aiclk") == "timeout", "a read that blocks forever returns as timeout well under 5 s (%.1f s)" % took, s["errors"])
    check(s["aiclk"] is None and s["heartbeat"] == 793 and s["alive"] is True and list(s["errors"]) == ["tt_aiclk"], "the other attributes of that sample are fine and alive stays true", s)
    t0 = time.monotonic()
    s = sample(root)
    check(time.monotonic() - t0 < 1.0 and s["errors"] == {"tt_aiclk": "blocked"} and threading.active_count() <= before + 1,
          "while it stays stuck: errors say blocked, no wait, no second thread for that attribute", (s["errors"], threading.active_count(), before))
    release_fifos("t1")
    returned = wait_for(lambda: not any(t.is_alive() for t in cw._blocked.values()), 3)
    os.remove(cls_attr(root, "tt_aiclk"))
    put(cls_attr(root, "tt_aiclk"), "800\n")
    s = sample(root)
    check(returned and s["aiclk"] == 800 and s["errors"] == {}, "when the stuck read finally returns the attribute is read again", s["errors"])

    print("--- six blocked reads: only those are skipped")
    cw._blocked.clear()
    cw._ever_blocked.clear()
    root = make_tree("fifo6")
    stuck = [cls_attr(root, n) for n in ("tt_aiclk", "tt_arcclk", "tt_axiclk", "tt_therm_trip_count")] + [pci_path(root, n) for n in ("current_link_speed", "power_state")]
    for path in stuck:
        make_fifo(path, "t6")
    s = sample(root, timeout=0.5)
    check(sorted(k for k, v in s["errors"].items() if v == "timeout") == ["current_link_speed", "power_state", "tt_aiclk", "tt_arcclk", "tt_axiclk", "tt_therm_trip_count"],
          "six blocked attributes are all reported as timeout in one sample", s["errors"])
    threads = threading.active_count()
    t0 = time.monotonic()
    s = sample(root, timeout=0.5)
    check(sorted(s["errors"]) == ["current_link_speed", "power_state", "tt_aiclk", "tt_arcclk", "tt_axiclk", "tt_therm_trip_count"] and set(s["errors"].values()) == {"blocked"}
          and time.monotonic() - t0 < 0.3 and threading.active_count() <= threads, "next sample: the six are 'blocked' without waiting and without new threads", (s["errors"], time.monotonic() - t0))
    check(s["alive"] is True and s["vendor_id"] == "0x1e52" and s["heartbeat"] == 793 and s["link_width"] == 8 and s["temp_c"] == 47.201 and s["fan_rpm"] == 2086,
          "all the other attributes (vendor id, heartbeat, link width, hwmon) are still read although six are stuck", s)
    release_fifos("t6")
    wait_for(lambda: not any(t.is_alive() for t in cw._blocked.values()), 3)
    cw._blocked.clear()
    cw._ever_blocked.clear()


def sec_cap():
    print("--- the cap on abandoned threads")
    root = make_tree("fifocap")
    paths = [cls_attr(root, n) for n in ("tt_aiclk", "tt_arcclk", "tt_axiclk")]
    for path in paths:
        make_fifo(path, "cap")
    sample(root, timeout=0.3)                                        # all three block
    release_path(paths[0])                                           # ... and the first one comes back
    returned = wait_for(lambda: not cw._blocked["tt_aiclk"].is_alive(), 3)
    os.remove(paths[0])
    put(paths[0], "800\n")
    saved_cap = cw.MAX_BLOCKED_THREADS
    cw.MAX_BLOCKED_THREADS = 2                                       # two threads are still stuck: the cap is reached
    try:
        s = sample(root, timeout=0.3)
    finally:
        cw.MAX_BLOCKED_THREADS = saved_cap
    check(returned and s["errors"] == {"tt_aiclk": "blocked", "tt_arcclk": "blocked", "tt_axiclk": "blocked"} and s["aiclk"] is None
          and s["heartbeat"] == 793 and s["alive"] is True and s["temp_c"] == 47.201,
          "cap reached: the attribute that blocked before is skipped, everything that never blocked is still read", s)
    s = sample(root, timeout=0.3)
    check(s["aiclk"] == 800 and s["errors"] == {"tt_arcclk": "blocked", "tt_axiclk": "blocked"}, "below the cap it is read again", s)
    release_fifos("cap")
    wait_for(lambda: not any(t.is_alive() for t in cw._blocked.values()), 3)
    cw._blocked.clear()
    cw._ever_blocked.clear()


def sec_opens():
    print("--- read-only and confined")
    cw._blocked.clear()
    root = make_tree("opens")
    opened = []
    real_open = builtins.open
    real_os_open = os.open

    def rec_open(path, mode="r", *a, **kw):
        opened.append((str(path), mode))
        return real_open(path, mode, *a, **kw)

    def rec_os_open(path, *a, **kw):
        opened.append((str(path), "os.open"))
        return real_os_open(path, *a, **kw)

    def recorded():
        builtins.open, os.open = rec_open, rec_os_open
        try:
            sample(root)
        finally:
            builtins.open, os.open = real_open, real_os_open
    recorded()
    kill_chip(root)                                                # (the test's own file operations are not recorded)
    recorded()
    outside = [p for p, _m in opened if not (p.startswith(root + "/") or p in ("/proc/uptime", "/proc/sys/kernel/random/boot_id"))]
    check(len(opened) > 10 and not outside, "a live and a dead sample open only files below the fake root and two /proc files", (len(opened), outside))
    check(all(m in ("rb", "r") for _p, m in opened), "every open is read-only", sorted(set(m for _p, m in opened)))
    with open(SCRIPT) as f:
        src = f.read()
    code = "\n".join(x for x in src.split('"""', 2)[2].splitlines() if not x.strip().startswith("#"))
    check(not re.search(r"""["']/dev/|tt-smi|sudo|tt_smi|pyluwen|ttnn""", code), "the code never names /dev/*, tt-smi, sudo or a device library")


def sec_once():
    print("--- once")
    root = make_tree("once")
    rc, out, err = script("--sysfs-root", root, "once")
    lines = out.splitlines()
    check(rc == 0 and len(lines) == 1 and out.endswith("\n") and err == "", "once prints exactly one line and exits 0", (rc, out, err))
    s = json.loads(lines[0]) if lines else {}
    check(list(s) == KEYS and s.get("alive") is True and s.get("heartbeat") == 793 and s.get("kmd_loaded") == "9.9.9-fake", "that line is the sample of the fake tree", s)
    rc, out, err = script("once", "--sysfs-root", root, "--pci-addr", ADDR)
    check(rc == 0 and json.loads(out)["alive"] is True, "the global options are accepted after the verb as well", (rc, out))
    rc, out, err = script("--sysfs-root", os.path.join(TMP, "no_such_root"), "once")
    s = json.loads(out)
    check(rc == 0 and out.count("\n") == 1 and s["alive"] is False and len(s["errors"]) > 8, "once on a dead chip still exits 0 with one line saying alive false", (rc, out))
    job = PRE["once"]
    job.th.join(8)
    s = json.loads(job.out) if job.out else {}
    check(job.t1 is not None and job.p.returncode == 0 and job.t1 - job.t0 < 5 and s.get("errors", {}).get("tt_heartbeat") == "timeout" and s.get("alive") is False,
          "once with a blocking heartbeat read exits 0 in under 5 s (the abandoned thread does not hold the process)", (job.p.returncode, job.out, job.t1 and job.t1 - job.t0))
    release_fifos("once")


def sec_interval():
    print("--- interval limits")
    rows = []
    for bad in ("4", "4.9", "0", "-5", "nan", "inf", "-inf", "3601", "1e308", "abc"):
        rc, _out, err = script("run", "--interval=" + bad, "--out-dir", os.path.join(TMP, "iv_out"), timeout=10)
        rows.append((bad, rc))
    check(all(rc == 2 for _b, rc in rows) and not os.path.exists(os.path.join(TMP, "iv_out")),
          "intervals below 5 s, nan, inf, non-positive, above 3600 s or not a number are usage errors (exit 2) and start nothing", rows)
    rc, _out, err = script("start", "--interval=nan", "--out-dir", os.path.join(TMP, "iv_out"))
    check(rc == 2 and "between 5 and 3600" in err, "start rejects nan with the same message (no busy loop)", (rc, err))
    ns = cw.build_parser().parse_args(["run"])
    check(ns.interval == 30.0 and (cw.MIN_INTERVAL, cw.MAX_INTERVAL) == (5.0, 3600.0), "defaults: 30 s, limits 5 s and 3600 s")


def sec_write_errors():
    print("--- a log that cannot be written")
    out_dir = os.path.join(TMP, "werr_out")
    os.makedirs(out_dir)
    path = os.path.join(out_dir, "chipwatch_%s.jsonl" % today())
    os.symlink("/dev/full", path)                                   # open works, the write fails with ENOSPC
    log = cw.Log(out_dir)
    err_file = os.path.join(TMP, "werr_stderr.txt")
    with quiet(stderr_to=err_file):
        results = [log.write({"n": i}) for i in range(3)]
    with open(err_file) as f:
        said = f.read()
    check(results == [False] * 3 and log.fails == 3 and said.count("ENOSPC") == 1 and "cannot write the log" in said,
          "three failed writes do not raise, are counted, and the text is said once on stderr", (results, log.fails, said))
    os.remove(path)
    ok = log.write({"n": 3})
    ok2 = log.write({"n": 4})
    with open(path) as f:
        raw = f.read()
    lines = read_lines(path)
    check(ok and ok2 and kinds_of(lines) == ["sample", "write_error", "sample"] and lines[1]["count"] == 3 and "ENOSPC" in lines[1]["last_error"] and lines[1]["first_ts_utc"]
          and log.fails == 0, "when writing works again: the line, then one write_error with count, first time and last error, once", lines)
    check("boot_id" not in lines[0] and lines[1]["boot_id"] == cw.boot_id(), "every event line (also write_error) has the boot_id, a sample line is written as it is", lines[:2])
    check(raw.startswith("\n{"), "a line after a failed write starts on a fresh line (a half-written one stays alone)", raw[:20])
    os.remove(path)
    os.symlink("/dev/full", path)
    err_full = open("/dev/full", "w")
    sink = os.dup(2)
    sys.stderr.flush()
    os.dup2(err_full.fileno(), 2)                                   # even stderr is full
    try:
        r = cw.Log(out_dir).write({"n": 1})
    except Exception as exc:                                        # noqa: BLE001
        r = exc
    finally:
        os.dup2(sink, 2)
        os.close(sink)
        err_full.close()
    check(r is False, "a failing stderr is ignored too", r)
    p, full = PRE["full"]
    time.sleep(max(0.0, 1.5 - (time.monotonic() - PRE["t0"])))      # it was launched at the start: let it fail a few writes first
    still = p.poll() is None
    p.send_signal(signal.SIGTERM)
    try:
        rc = p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = "hung"
    full.close()
    check(still and rc == 0, "run with the log, stdout and stderr all on a full disk keeps running and exits 0 on SIGTERM (it used to die with exit 120)", (still, rc))


def sec_cadence():
    print("--- cadence and clean stop in-process")
    root = make_tree("cadence")
    out_dir = os.path.join(TMP, "cadence_out")
    orig, calls = cw.take_sample, []

    def slow(**kw):
        calls.append(time.monotonic())
        time.sleep(0.6)
        return orig(**kw)

    saved = dict((s, signal.getsignal(s)) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP))
    ns = cw.build_parser().parse_args(["--sysfs-root", root, "run", "--interval", "5", "--out-dir", out_dir])
    ns.interval = 1.0                                               # below the command line minimum, set directly for this in-process test
    timer = threading.Timer(2.5, os.kill, (os.getpid(), signal.SIGTERM))
    cw.take_sample = slow
    try:
        timer.start()
        with quiet():
            rc = cw.cmd_run(ns)
    finally:
        timer.cancel()
        cw.take_sample = orig
        for sig, h in saved.items():
            signal.signal(sig, h)
    gaps = [b - a for a, b in zip(calls, calls[1:])]
    check(rc == 0 and len(calls) == 3 and all(0.85 <= g <= 1.3 for g in gaps), "a 0.6 s sample in a 1 s interval keeps a 1 s cadence (sleeps the remainder)", (rc, gaps))
    day = today()
    files = sorted(os.listdir(out_dir))
    lines = read_lines(os.path.join(out_dir, "chipwatch_%s.jsonl" % day))
    check(files == ["chipwatch.lock", "chipwatch.pid", "chipwatch_%s.jsonl" % day] or today() != day, "the out-dir holds the lock, the pidfile and the daily file named with the LOCAL date", files)
    check(kinds_of(lines) == ["started"] + ["sample"] * 3 + ["stopped"], "log: started, 3 samples, stopped", kinds_of(lines))
    check(lines[0]["pid"] == os.getpid() and lines[0]["interval_s"] == 1.0 and lines[0]["python"] == sys.version.split()[0]
          and lines[0]["tt_fw_bundle_ver"] == "19.15.0.0" and lines[0]["tt_card_type"] == "p150a" and lines[0]["boot_id"] == lines[1]["boot_id"],
          "the started line has pid, interval, python, firmware bundle, card type and the boot_id of the samples", lines[0])
    check(lines[-1]["reason"] == "SIGTERM" and lines[2]["heartbeat_delta"] == 0 and lines[3]["hb_stalled"] is True, "stopped names SIGTERM; delta and stall are carried across samples", (lines[-1], lines[2]))
    check(cw.read_pid(out_dir) == os.getpid() and cw.lock_held(out_dir) is False, "the run wrote its pid, and released the lock when it ended")


def sec_detached():
    print("--- start / status / stop")
    root = make_tree("detached")
    out_dir = os.path.join(TMP, "detached_out")
    pidfile = os.path.join(out_dir, "chipwatch.pid")
    base = ["--sysfs-root", root]
    log = os.path.join(out_dir, "chipwatch_%s.jsonl" % today())
    rc, out, _ = script(*base, "status", "--out-dir", out_dir)
    check(rc == 1 and "not running" in out and not os.path.exists(out_dir), "status before any start: not running, exit 1, creates nothing", (rc, out))
    rc, out, _ = script(*base, "stop", "--out-dir", out_dir)
    check(rc == 0 and "nothing" in out, "stop before any start: exit 0 and says so", (rc, out))
    os.makedirs(out_dir)
    put(pidfile, "%d\n" % os.getpid())
    rc1, out1, _ = script(*base, "status", "--out-dir", out_dir)
    rc2, out2, _ = script(*base, "stop", "--out-dir", out_dir)
    check(rc1 == 1 and "stale" in out1 and rc2 == 0 and "stale pidfile" in out2 and not os.path.exists(pidfile),
          "a pidfile of a live process that is not the logger, with no lock held, is stale: status 1, stop 0 and removes it, nothing is killed", (rc1, out1, rc2, out2))

    print("--- a lock held by somebody else")
    lockfd = os.open(os.path.join(out_dir, "chipwatch.lock"), os.O_RDWR | os.O_CREAT)
    fcntl.flock(lockfd, fcntl.LOCK_EX)                               # this test process plays an (unrecognisable) lock holder
    put(pidfile, "%d\n" % os.getpid())
    rc1, out1, _ = script(*base, "status", "--out-dir", out_dir)
    rc2, out2, _ = script(*base, "stop", "--out-dir", out_dir)
    rc3, out3, _ = script(*base, "start", "--out-dir", out_dir)
    rc4, out4, err4 = script(*base, "run", "--out-dir", out_dir)
    check(rc1 == 0 and "running" in out1, "status asks the lock: running", (rc1, out1))
    check(rc2 == 1 and "does not name" in out2 and os.path.exists(pidfile), "stop does not signal a pid that is not this script's run, even with the lock held (pid reuse cannot make it kill)", (rc2, out2))
    check(rc3 == 3 and "REFUSED" in out3, "start is refused (3) while the lock is held", (rc3, out3))
    check(rc4 == 3 and "another logger holds the lock" in err4, "a second run exits 3 with a message", (rc4, err4))
    os.close(lockfd)
    os.remove(pidfile)

    print("--- start, status, stop")
    rc, out, err = script(*base, "start", "--interval", "5", "--out-dir", out_dir)
    pid = cw.read_pid(out_dir) or 0
    check(rc == 0 and pid > 0 and cw.is_chipwatch(pid) and cw.lock_held(out_dir), "start: exit 0, pidfile of the lock holder, it is a live ttaw_chipwatch.py run", (rc, out, err))
    try:
        got = wait_for(lambda: len(samples_of(read_lines(log))) >= 1, 8)
        check(got, "the detached logger writes its first sample at once", read_lines(log))
        with open("/proc/%d/stat" % pid) as f:
            sid = int(f.read().rsplit(")", 1)[1].split()[3])
        check(sid == pid, "it runs in its own session", sid)
        rc, out, _ = script(*base, "status", "--out-dir", out_dir)
        check(rc == 0 and ("pid %d" % pid) in out and ("chipwatch_%s.jsonl" % today()) in out and "last line: 20" in out, "status while running: exit 0, pid, newest log, last line time", (rc, out))
        rc, out, _ = script(*base, "start", "--interval", "5", "--out-dir", out_dir)
        check(rc == 3 and "REFUSED" in out and cw.read_pid(out_dir) == pid, "a second start is refused with exit 3 and changes nothing", (rc, out))
        with open(os.path.join(out_dir, "chipwatch.out")) as f:
            dot_out = f.read()
        check(("chipwatch: pid %d, every 5 s, into %s" % (pid, out_dir)) in dot_out, "chipwatch.out holds the started message of the detached run", dot_out)
    finally:
        rc, out, _ = script(*base, "stop", "--out-dir", out_dir)
    check(rc == 0 and "stopped" in out and not cw.lock_held(out_dir) and not cw.is_chipwatch(pid) and not os.path.exists(pidfile), "stop: exit 0, the process and the lock are gone, the pidfile is removed", (rc, out))
    rc, out, _ = script(*base, "stop", "--out-dir", out_dir)
    check(rc == 0 and "nothing" in out, "a second stop exits 0 and says nothing was running", (rc, out))
    rc, out, _ = script(*base, "status", "--out-dir", out_dir)
    lines = read_lines(log)
    check(rc == 1 and "not running" in out and lines and lines[-1]["ts_utc"] in out, "status after stop: exit 1, still shows the newest log and its last line time", (rc, out))
    kinds = kinds_of(lines)
    check(kinds[0] == "started" and kinds[-1] == "stopped" and lines[0]["pid"] == pid and lines[-1]["reason"] == "SIGTERM" and "sample" in kinds,
          "log: started (pid of the pidfile), samples, stopped (SIGTERM)", kinds)

    print("--- kill -9 leaves no false 'running'")
    rc, out, _ = script(*base, "start", "--interval", "5", "--out-dir", out_dir)
    pid = cw.read_pid(out_dir)
    os.kill(pid, signal.SIGKILL)
    gone = wait_for(lambda: not cw.lock_held(out_dir), 3)
    rc1, out1, _ = script(*base, "status", "--out-dir", out_dir)
    rc2, out2, _ = script(*base, "stop", "--out-dir", out_dir)
    check(rc == 0 and gone and rc1 == 1 and "stale" in out1 and rc2 == 0 and "stale pidfile" in out2 and not os.path.exists(pidfile),
          "after kill -9 the kernel dropped the lock: status says not running, stop reports and removes the stale pidfile", (rc, gone, out1, out2))
    rc, out, _ = script(*base, "start", "--interval", "5", "--out-dir", out_dir)
    check(rc == 0 and cw.lock_held(out_dir) and cw.is_chipwatch(cw.read_pid(out_dir) or 0), "start works again after the crash", (rc, out))
    script(*base, "stop", "--out-dir", out_dir)

    print("--- simultaneous starts")
    for rnd, n in enumerate((2, 3)):
        d = os.path.join(TMP, "race%d_out" % rnd)
        procs = [popen(*base, "start", "--interval", "5", "--out-dir", d, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True) for _ in range(n)]
        outs = [p.communicate(timeout=20) for p in procs]
        rcs = sorted(p.returncode for p in procs)
        check(rcs == [0] + [3] * (n - 1), "%d starts at once: one succeeds, the others are refused with exit 3" % n, (rcs, outs))
        found = loggers_of(d)
        check(len(found) == 1 and found[0] == cw.read_pid(d), "... and exactly one logger runs, the one the pidfile names", (found, cw.read_pid(d)))
        rc, out, _ = script(*base, "stop", "--out-dir", d)
        check(rc == 0 and loggers_of(d) == [], "stop ends it; no orphan is left", (rc, out, loggers_of(d)))


def sec_sigint():
    print("--- SIGINT and a blocked read")
    p, out_dir = PRE["sigint"]
    log = os.path.join(out_dir, "chipwatch_%s.jsonl" % today())
    got = wait_for(lambda: len(samples_of(read_lines(log))) >= 1, 12)
    t0 = time.monotonic()
    p.send_signal(signal.SIGINT)
    try:
        rc = p.wait(timeout=6)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = "hung"
    release_fifos("sigint")
    lines = read_lines(log)
    check(got and rc == 0 and time.monotonic() - t0 < 5, "run: SIGINT ends a loop that has an abandoned blocked read thread, exit 0, within 5 s", (got, rc, p.stderr.read()))
    check(lines and lines[-1].get("event") == "stopped" and lines[-1]["reason"] == "SIGINT" and samples_of(lines)[0]["errors"].get("tt_aiclk") == "timeout",
          "its log ends with stopped/SIGINT and the first sample carries errors.tt_aiclk = timeout", lines[-2:])


BOOT_A = "73d84470-01da-44dc-b091-f3de2e4baa21"
BOOT_B = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
BOOT_C = "c0ffee00-0000-4000-8000-000000000003"


def make_log(d, boot, states, minute=0):
    """Appends the samples of one boot to the log directory d, written by the real Watch and Log: states is a list of 'alive' / 'dead'.
    boot_id and ts_utc (2026-11-24T10:<minute>:<n>Z) are set by hand. Returns the path of the daily file."""
    name = "tree_%s_%d" % (boot[:4], minute)
    root = make_tree(name)
    log, w = cw.Log(d), cw.Watch()
    for n, st in enumerate(states):
        if st == "alive":
            make_tree(name)
        else:
            kill_chip(root)
        s = sample(root)
        s["boot_id"], s["ts_utc"] = boot, "2026-11-24T10:%02d:%02dZ" % (minute, n)
        for line in w.step(s):
            log.write(line)
    return os.path.join(d, "chipwatch_%s.jsonl" % today())


def report(d, *extra):
    return script("report", "--out-dir", d, *extra)


def sec_report():
    print("--- report: a log after a hang, per boot")
    d = os.path.join(TMP, "rep_a")
    path = make_log(d, BOOT_A, ["alive"] * 6 + ["dead"] * 3)
    rc, out, err = report(d)
    check(rc == 0 and err == "" and "analysing boot 73d84470" in out and "last alive sample: #6 at 2026-11-24T10:00:05Z; first dead sample: #7 at 2026-11-24T10:00:06Z" in out
          and out.count(" False 0xffff ") == 3 and '"event":"chip_lost"' in out and "ENOENT" in out,
          "one boot with a hang: last alive sample, first dead sample, its errors, the dead rows and the chip_lost event", (rc, out, err))
    with open(path, "ab") as f:
        f.write(b'\xff\xfe\x00garbage\n{"ts_utc":"2026-11-24T13:43:20Z","alive":tr')       # a binary line and a truncated last line
    rc2, out2, err2 = report(d)
    check(rc2 == 0 and err2 == "" and out2 == out, "a damaged line and a truncated last line are skipped: same output, no traceback", (rc2, out2, err2))

    d = os.path.join(TMP, "rep_two")                                  # the case of the doc: hang in boot A, host rebooted, logger restarted in boot B
    make_log(d, BOOT_A, ["alive"] * 6 + ["dead"] * 3, minute=0)
    make_log(d, BOOT_B, ["alive"] * 5, minute=30)
    rc, out, err = report(d)
    check(rc == 0 and out.count("  73d84470 ") == 1 and out.count("  a1b2c3d4 ") == 1, "two boots in one log are both listed with their counts", out)
    check("analysing boot 73d84470" in out and "last alive sample: #6 at 2026-11-24T10:00:05Z; first dead sample: #7 at 2026-11-24T10:00:06Z" in out and "T10:30:0" not in out.split("ts_utc alive")[1],
          "the default is the hung boot A (its last alive and first dead sample), not the healthy newer boot B", out)
    rc, out, err = report(d, "--boot", "a1b2")
    check(rc == 0 and "analysing boot a1b2c3d4 (selected with --boot)" in out and "no dead sample in this boot" in out and "2026-11-24T10:30:04Z True" in out
          and "T10:00:0" not in out.split("ts_utc alive")[1], "--boot selects boot B by the start of its id", out)
    rc, out, err = report(d, "--boot", "zz")
    check(rc == 1 and "no boot id starts with 'zz'" in out, "an unknown --boot is reported (exit 1)", (rc, out))

    d = os.path.join(TMP, "rep_none")
    make_log(d, BOOT_A, ["alive"] * 4, minute=0)
    make_log(d, BOOT_B, ["alive"] * 3, minute=30)
    rc, out, err = report(d)
    check(rc == 0 and "no hang recorded" in out and out.rstrip().endswith("2026-11-24T10:30:02Z True 0x1e52 0 True 47.201 20.0 800 32.0 GT/s PCIe 8 D0") and "analysing" not in out,
          "no hang in any boot: says 'no hang recorded' and shows the newest boot's last sample", out)

    d = os.path.join(TMP, "rep_both")
    make_log(d, BOOT_A, ["alive"] * 5 + ["dead"] * 2, minute=0)
    make_log(d, BOOT_B, ["alive"] * 3 + ["dead"] * 4, minute=30)
    rc, out, _ = report(d)
    rc2, out2, _ = report(d, "--boot", "7")
    check("analysing boot a1b2c3d4" in out and "last alive sample: #3 at 2026-11-24T10:30:02Z" in out and "analysing boot 73d84470" in out2 and "last alive sample: #5 at 2026-11-24T10:00:04Z" in out2,
          "hangs in two boots: the most recent one by default, the older one with --boot", (out, out2))

    d = os.path.join(TMP, "rep_recover")
    make_log(d, BOOT_C, ["alive"] * 3 + ["dead"] * 2 + ["alive"] * 2)
    rc, out, _ = report(d)
    check(rc == 0 and "last alive sample: #3 at 2026-11-24T10:00:02Z; first dead sample: #4 at 2026-11-24T10:00:03Z" in out and '"event":"chip_back"' in out and '"event":"chip_lost"' in out,
          "a hang that recovered inside the boot: the report shows the death, with the chip_lost and chip_back events", out)

    d = os.path.join(TMP, "rep_dead")
    make_log(d, BOOT_C, ["dead"] * 4)
    rc, out, err = report(d)
    check(rc == 0 and err == "" and "no alive sample before the first dead one" in out and out.count(" False 0xffff ") == 3, "a boot whose samples are all dead: says so and shows the first dead rows", (rc, out, err))

    d = os.path.join(TMP, "rep_empty")
    os.makedirs(d)
    rc, out, err = report(d)
    check(rc == 1 and "no log lines" in out and err == "", "an empty log directory: exit 1 and a message, no traceback", (rc, out, err))
    put(os.path.join(d, "chipwatch_20260101.jsonl"), '{"event":"started","ts_utc":"x","boot_id":"%s"}\n{"ts_utc":"y","alive":tr' % BOOT_A)
    rc, out, err = report(d)
    check(rc == 0 and err == "" and "no hang recorded" in out and "(no sample in that boot)" in out, "a log with only a started line and a truncated line: no crash", (rc, out, err))

    print("--- report: the commands of the doc")
    with open(DOC) as f:
        doc = f.read()
    cmds = [x.strip() for x in doc.splitlines() if x.startswith("    python3 -B -I scripts/tt/ttaw_chipwatch.py report")]
    home = os.path.join(TMP, "docrun_home")
    d = os.path.join(home, "logs", "chipwatch")
    make_log(d, BOOT_A, ["alive"] * 6 + ["dead"] * 3, minute=0)
    make_log(d, BOOT_B, ["alive"] * 5, minute=30)
    outs = []
    for cmd in cmds:
        argv = [SCRIPT if w.endswith("ttaw_chipwatch.py") else w for w in cmd.split("#")[0].split()[3:]]
        p = subprocess.run([sys.executable, "-B", "-I"] + argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=20,
                           env=dict(ENV, TTAW_HOME=home), cwd=TMP)
        outs.append((p.returncode, p.stdout, p.stderr))
    check(len(cmds) == 2 and "--boot 73d8" in cmds[1] and all(r[0] == 0 and r[2] == "" for r in outs) and "analysing boot 73d84470 (the most recent boot" in outs[0][1]
          and "analysing boot 73d84470 (selected with --boot)" in outs[1][1],
          "the two report commands printed in the doc run as written (default out-dir below $TTAW_HOME) and pick the boots the doc says", (cmds, outs))
    check("no hang recorded" in doc and "boot_id" in doc and "lock_recreated" in doc and "not the 10 s first planned" in doc and "poke it less" in doc,
          "the doc says what the report does without a hang, mentions boot_id and the lock events, and explains the 30 s default")


def sec_lock_watch():
    print("--- the lock file is deleted while the logger runs")
    root = make_tree("lockwatch")
    saved = dict((s, signal.getsignal(s)) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP))

    def run_in_process(out_dir, timers, stderr_to=None):
        ns = cw.build_parser().parse_args(["--sysfs-root", root, "run", "--interval", "5", "--out-dir", out_dir])
        ns.interval = 1.0                                           # below the command line minimum, set directly for this in-process test
        threads = [threading.Timer(t, fn, args) for t, fn, args in timers]
        try:
            for t in threads:
                t.start()
            with quiet(stderr_to=stderr_to):
                return cw.cmd_run(ns)
        finally:
            for t in threads:
                t.cancel()
            for sig, h in saved.items():
                signal.signal(sig, h)

    # branch 1: nobody else is there: the logger re-creates the directory and the lock and goes on
    d1 = os.path.join(TMP, "lw1_out")
    seen = {}
    rc = run_in_process(d1, [(0.4, shutil.rmtree, (d1,)), (1.7, lambda: seen.update(held=cw.lock_held(d1), pid=cw.read_pid(d1)), ()), (2.4, os.kill, (os.getpid(), signal.SIGTERM))])
    lines = read_lines(os.path.join(d1, "chipwatch_%s.jsonl" % today()))
    check(rc == 0 and kinds_of(lines) == ["lock_recreated", "sample", "sample", "stopped"] and lines[0]["boot_id"],
          "directory deleted: one lock_recreated line, the loop goes on and stops cleanly (exit 0)", (rc, kinds_of(lines)))
    check(seen.get("held") is True and seen.get("pid") == os.getpid() and cw.lock_held(d1) is False,
          "while it ran the NEW lock file was held (a second start would be refused) and the pidfile named it; the lock is released at the end", seen)

    # branch 2: another logger got there first and holds the new lock file: this one must leave
    print("--- ... and another logger already holds the new lock")
    d2 = os.path.join(TMP, "lw2_out")
    other = {}

    def grab():
        os.makedirs(d2, exist_ok=True)
        other["fd"] = cw.take_lock(d2)

    err_file = os.path.join(TMP, "lw2_stderr.txt")
    t0 = time.monotonic()
    rc = run_in_process(d2, [(0.3, shutil.rmtree, (d2,)), (0.5, grab, ())], stderr_to=err_file)
    took = time.monotonic() - t0
    lines = read_lines(os.path.join(d2, "chipwatch_%s.jsonl" % today()))
    with open(err_file) as f:
        said = f.read()
    check(other.get("fd") is not None and rc == 3 and kinds_of(lines) == ["lock_lost"] and "another logger holds the new one" in said and took < 4,
          "directory deleted and another logger took the new lock: lock_lost line, exit 3, a message on stderr, no second logger", (rc, kinds_of(lines), said, took))
    check(cw.lock_held(d2) is True and cw.read_pid(d2) is None, "the other logger keeps its lock, this one did not touch the pidfile", (cw.lock_held(d2), cw.read_pid(d2)))
    if other.get("fd") is not None:
        os.close(other["fd"])


def sec_identity():
    print("--- pid check and local date")
    procs = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "x/" + cw.SELF] + extra) for extra in (["once"], ["run"])]
    try:
        time.sleep(0.3)
        check([cw.is_chipwatch(p.pid) for p in procs] == [False, True] and not cw.is_chipwatch(os.getpid()) and not cw.is_chipwatch(2 ** 22 + 12345),
              "is_chipwatch wants the script name AND the run verb in the command line (an editor or a reused pid is not a logger)")
    finally:
        for p in procs:
            p.kill()
            p.wait()
    # a zone where the local date differs from the UTC date right now, so a UTC-named file cannot pass by accident
    tz = "XXX-14" if datetime.now(timezone.utc).hour >= 10 else "XXX+12"
    saved = os.environ.get("TZ")
    out_dir = os.path.join(TMP, "tz_out")
    os.environ["TZ"] = tz
    time.tzset()
    try:
        cw.Log(out_dir).write({"event": "x"})
        local, utc = datetime.now().strftime("%Y%m%d"), datetime.now(timezone.utc).strftime("%Y%m%d")
    finally:
        if saved is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = saved
        time.tzset()
    check(local != utc and os.listdir(out_dir) == ["chipwatch_%s.jsonl" % local], "the daily file name uses the local date, not the UTC date (TZ=%s: %s vs UTC %s)" % (tz, local, utc), os.listdir(out_dir))


def sec_defaults():
    print("--- defaults")
    saved = dict((k, os.environ.get(k)) for k in ("TTAW_HOME", "HOME"))
    try:
        os.environ["TTAW_HOME"], os.environ["HOME"] = "/x/ttaw", "/x/home"
        a = cw.default_out_dir()
        os.environ["TTAW_HOME"] = ""
        b = cw.default_out_dir()
        del os.environ["TTAW_HOME"]
        c = cw.default_out_dir()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    check((a, b, c) == ("/x/ttaw/logs/chipwatch", "/x/home/ttaw-phase0/logs/chipwatch", "/x/home/ttaw-phase0/logs/chipwatch"),
          "default out-dir is ${TTAW_HOME:-$HOME/ttaw-phase0}/logs/chipwatch (an empty TTAW_HOME counts as unset)", (a, b, c))
    ns = cw.build_parser().parse_args(["run"])
    check(ns.sysfs_root == "/" and ns.pci_addr == "0000:03:00.0" and ns.chip_class_dir == "tenstorrent!0", "defaults: root /, 0000:03:00.0, tenstorrent!0")


def main():
    repo_before = sorted(os.listdir(HERE))
    real_dir = os.path.join(os.path.expanduser("~"), "ttaw-phase0", "logs", "chipwatch")
    real_before = sorted(os.listdir(real_dir)) if os.path.isdir(real_dir) else None
    t0 = time.time()
    try:
        prelaunch()
        for fn in (sec_sample, sec_watch, sec_dead, sec_implausible, sec_events, sec_timeout, sec_cap, sec_opens, sec_once, sec_interval, sec_write_errors, sec_cadence,
                   sec_detached, sec_lock_watch, sec_sigint, sec_report, sec_identity, sec_defaults):
            try:
                fn()
            except Exception:                                 # noqa: BLE001
                import traceback
                FAILED.append(fn.__name__ + " raised")
                print("FAIL %s raised an exception" % fn.__name__)
                print("     " + traceback.format_exc().replace("\n", "\n     "))
        real_after = sorted(os.listdir(real_dir)) if os.path.isdir(real_dir) else None
        check(sorted(os.listdir(HERE)) == repo_before and real_before == real_after, "nothing was written next to the scripts or into the real default log directory")
        leftovers = [x for x in os.listdir(TMP) if x.startswith("home") or x.startswith("ttaw_home")]
        check(not leftovers, "the subprocess HOME / TTAW_HOME inside the temporary directory stayed empty (every run used the explicit --out-dir)", leftovers)
    finally:
        for key in ("sigint", "full", "once"):
            try:
                (PRE[key].p if key == "once" else PRE[key][0]).kill()
            except Exception:                                 # noqa: BLE001
                pass
        release_fifos()
        shutil.rmtree(TMP, ignore_errors=True)
    print("    (whole suite took %.0f s)" % (time.time() - t0))
    if FAILED:
        print("test_ttaw_chipwatch: %d checks, %d FAILED: %s" % (PASSED[0] + len(FAILED), len(FAILED), "; ".join(FAILED[:12])))
        return 1
    print("test_ttaw_chipwatch: %d checks passed" % PASSED[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
