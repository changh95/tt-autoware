#!/usr/bin/env python3
"""ttaw_chipwatch.py - passive telemetry logger for the Tenstorrent p150a: one JSON line every 30 s, so the next chip hang leaves a timeline.

Usage:
  python3 -B -I scripts/tt/ttaw_chipwatch.py [GLOBAL OPTIONS] VERB [OPTIONS]
  VERB once                         take one sample, print it as one JSON line, exit 0 (also when the chip is dead; the sample says so)
  VERB run   [--interval S] [--out-dir D]   foreground loop; appends one line per sample to D/chipwatch_<YYYYMMDD>.jsonl (local date)
  VERB start [--interval S] [--out-dir D]   run detached (new session, output in D/chipwatch.out)
  VERB stop   [--out-dir D]         SIGTERM the logger named in the pidfile (only when it is this script AND holds the lock)
  VERB status [--out-dir D]         running or not, pid, newest log file and the time of its last line
  VERB report [--out-dir D] [--boot PREFIX]   read the log after a hang: samples grouped per boot_id; by default the most recent boot with a
                                    chip_lost event or a dead sample (none: "no hang recorded" and the newest boot's last sample); --boot picks one
  GLOBAL OPTIONS (before or after the verb): --sysfs-root R (default /), --pci-addr A (default 0000:03:00.0),
  --chip-class-dir N (default tenstorrent!0). The sysfs locations are resolved under R: R/sys/class/tenstorrent/N, R/sys/bus/pci/devices/A,
  R/sys/module/tenstorrent/version (a fake tree for the tests). /proc is always the real one.
  --interval S: seconds between samples, default 30, minimum 5, maximum 3600 (nan, inf and non-positive values are usage errors).
  --out-dir D: default ${TTAW_HOME:-$HOME/ttaw-phase0}/logs/chipwatch.

Exit codes: once 0 | run 0 after SIGTERM/SIGINT/SIGHUP, 3 another logger holds the lock, 1 cannot create the lock | start 0 started, 3 REFUSED (a
logger already runs), 1 did not come up | stop 0 (also when nothing ran), 1 the logger did not exit within 5 s or the pidfile does not name the
lock holder | status 0 running, 1 not running | report 0, 1 no log or no such boot | 2 usage.

Who runs: `run` takes an exclusive non-blocking flock on D/chipwatch.lock for its whole life and writes its pid to D/chipwatch.pid after that.
`start` and `status` decide "running" by whether the lock is held (the kernel drops it when the process dies or the host reboots), so two
simultaneous `start` calls give one logger (the second `run` exits 3) and a reused pid cannot fool them. `stop` signals the pid of the pidfile only
when /proc/<pid>/cmdline is this script's `run` AND the lock is held; a stale pidfile is removed and reported. Once per sample `run` compares
the lock it holds (fstat) with D/chipwatch.lock (stat): when the directory or the file was deleted or moved it re-creates and re-takes the lock
(event lock_recreated); when another process already holds a new one it writes lock_lost and exits 3.

What it reads (only sysfs files, read-only; the files of the kernel driver, the device node is never opened):
  /sys/class/tenstorrent/tenstorrent!0/tt_{heartbeat,therm_trip_count,aiclk,arcclk,axiclk}
  /sys/bus/pci/devices/<addr>/hwmon/hwmon*/{temp1_input,power1_input,curr1_input,in0_input,fan1_input}
  /sys/bus/pci/devices/<addr>/{current_link_speed,current_link_width,power_state}, the first 2 bytes of <addr>/config (vendor id,
  0x1e52 alive, 0xffff off the bus), /sys/module/tenstorrent/version.
Units (checked against the real files, 2026-11-24, idle p150a: 47201 / 20000000 / 28000 / 716 / 2086): temp1_input is milli-degC, power1_input
micro-watts, curr1_input milli-amps, in0_input milli-volts (0.716 V x 28 A = 20 W, consistent), fan1_input rpm. Values outside BOUNDS (a dead
card's all-ones read, which the 2.12.0 driver converts into 65535.999 C and the like) become null with errors[name] = "implausible:<raw>".

Perturbation (why 30 s, minimum 5 s): the tt_* and hwmon attributes are NOT free. Each read makes the kernel driver reprogram a window register
on the card and read from its management processor; that is 10 of the 15 reads of a sample. Only the PCI config, link and power_state reads stay
in config space or in driver state. We diagnose a card that dies for unknown reasons, so it is polled gently. The logger was not proven harmless;
if a hang happens while it runs, stopping it for a test period is a fair experiment.

Robustness: no /dev/tenstorrent* open, no tt-smi, no writes to sysfs, no sudo. Every read runs in a daemon thread with a 2 s hard timeout
(errors[name] = "timeout"). A thread that never returns is abandoned (an uninterruptible kernel read could keep it alive until reboot; it cannot
stall the loop): that ONE attribute is not read again while its thread lives (errors[name] = "blocked"), all other attributes are still read, and
if 32 threads ever live at once the attributes that blocked before are skipped. All reads of a sample run in parallel, so a sample takes 2 s at
most. A log write that fails (disk full, permissions) never ends the loop: it is counted, said once per distinct text on stderr, and one write_error
line reports the count when writing works again. Lines: samples, and the events started, stopped, chip_lost (alive -> dead), chip_back
(dead -> alive), write_error, sampler_error, lock_recreated, lock_lost. Every line of an event carries boot_id, so `report` can tell the boots
of a log apart (a host reboot after a hang starts a new boot in the same log).
Default interval 30 s, not 10 s, on purpose: see Perturbation above, fewer pokes at a card that dies for unknown reasons.
"""
import argparse
import errno
import fcntl
import functools
import glob
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

SELF = "ttaw_chipwatch.py"
VENDOR_ALIVE = 0x1E52
READ_TIMEOUT = 2.0                  # hard limit of every attribute read, seconds
MAX_BLOCKED_THREADS = 32            # safety cap on abandoned threads; one per attribute is the normal maximum, so this is defence in depth
DEFAULT_INTERVAL, MIN_INTERVAL, MAX_INTERVAL = 30.0, 5.0, 3600.0
TT_ATTRS = ("tt_heartbeat", "tt_therm_trip_count", "tt_aiclk", "tt_arcclk", "tt_axiclk")
HWMON_ATTRS = ("temp1_input", "power1_input", "curr1_input", "in0_input", "fan1_input")
PCI_ATTRS = ("current_link_speed", "current_link_width", "power_state")
# attribute -> (divisor, lowest, highest) of the CONVERTED value; outside is implausible. The heartbeat counter may legitimately pass 0xffff
# (about 1.8 h at its 10 ticks per second), so only its all-ones value is excluded; the trip count excludes 0xffff as well.
BOUNDS = {
    "tt_heartbeat": (1, 0, 0xFFFFFFFE), "tt_therm_trip_count": (1, 0, 0xFFFE),
    "tt_aiclk": (1, 0, 5000), "tt_arcclk": (1, 0, 5000), "tt_axiclk": (1, 0, 5000),
    "temp1_input": (1000, -40, 150), "power1_input": (1000000, 0, 600), "curr1_input": (1000, 0, 300), "in0_input": (1000, 0, 2),
    "fan1_input": (1, 0, 20000), "current_link_width": (1, 0, 16),
}

_blocked = {}                       # attribute name -> daemon thread that has not returned yet
_ever_blocked = set()               # attribute names that have blocked at least once


# --- guarded reads ---
class _ReadError(Exception):
    pass


def _read_file(path, limit):
    with open(path, "rb", buffering=0) as f:           # unbuffered: read exactly `limit` bytes, no 8 KiB read-ahead
        return f.read(limit)


def _read_hwmon(pci_dir, attr):
    dirs = sorted(glob.glob(os.path.join(pci_dir, "hwmon", "hwmon*")))
    if not dirs:
        raise _ReadError("no_hwmon")
    return _read_file(os.path.join(dirs[0], attr), 64)


def _run(fn, box):
    try:
        box["data"] = fn()
    except _ReadError as exc:
        box["err"] = str(exc)
    except OSError as exc:
        box["err"] = errno.errorcode.get(exc.errno, "OSError") if exc.errno else type(exc).__name__
    except Exception as exc:                            # noqa: BLE001  (never let a worker die loudly)
        box["err"] = type(exc).__name__


def guarded_reads(jobs, timeout=READ_TIMEOUT):
    """Run the callables of jobs {name: fn() -> bytes} in parallel daemon threads under ONE shared deadline.
    Returns ({name: bytes}, {name: error text}). Never blocks longer than `timeout` (plus thread start-up)."""
    for name in [n for n, t in _blocked.items() if not t.is_alive()]:
        del _blocked[name]
    capped = len(_blocked) >= MAX_BLOCKED_THREADS
    ok, err, running = {}, {}, {}
    for name, fn in jobs.items():
        if name in _blocked or (capped and name in _ever_blocked):    # its last read never returned: no second thread for it
            err[name] = "blocked"
            continue
        box = {}
        thread = threading.Thread(target=_run, args=(fn, box), daemon=True)
        thread.start()
        running[name] = (thread, box)
    deadline = time.monotonic() + timeout
    for name, (thread, box) in running.items():
        thread.join(max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            _blocked[name] = thread
            _ever_blocked.add(name)
            err[name] = "timeout"
        elif "err" in box:
            err[name] = box["err"]
        else:
            ok[name] = box["data"]
    return ok, err


# --- one sample ---
def _text(raw):
    return raw.decode("utf-8", "replace").strip()


def _num(ok, err, name):
    """The number of attribute `name`, converted by BOUNDS (None and an error entry when it is missing, garbage or implausible)."""
    if name not in ok:
        return None
    text = _text(ok[name])
    try:
        raw = int(text)
    except ValueError:
        err[name] = "bad_value: %r" % text[:20]
        return None
    div, low, high = BOUNDS[name]
    value = raw / div
    if not low <= value <= high:
        err[name] = "implausible:%d" % raw
        return None
    return round(value, 4) if div != 1 else raw


def _str(ok, err, name):
    if name not in ok:
        return None
    text = _text(ok[name])[:64]
    if not text:
        err[name] = "empty"
        return None
    return text


def _proc(path, convert):
    try:
        with open(path) as f:
            return convert(f.read().strip())
    except (OSError, ValueError, IndexError):
        return None


def boot_id():
    return _proc("/proc/sys/kernel/random/boot_id", str)


def take_sample(root="/", pci_addr="0000:03:00.0", chip_class="tenstorrent!0", timeout=READ_TIMEOUT):
    """One sample dict (stable key order). heartbeat_delta / hb_stalled are filled in by Watch.step."""
    now = datetime.now(timezone.utc)
    cls = os.path.join(root, "sys/class/tenstorrent", chip_class)
    pci = os.path.join(root, "sys/bus/pci/devices", pci_addr)
    jobs = {}
    for name in TT_ATTRS:
        jobs[name] = functools.partial(_read_file, os.path.join(cls, name), 64)
    for name in HWMON_ATTRS:
        jobs[name] = functools.partial(_read_hwmon, pci, name)
    for name in PCI_ATTRS:
        jobs[name] = functools.partial(_read_file, os.path.join(pci, name), 64)
    jobs["config"] = functools.partial(_read_file, os.path.join(pci, "config"), 2)
    jobs["kmd_version"] = functools.partial(_read_file, os.path.join(root, "sys/module/tenstorrent/version"), 64)
    ok, err = guarded_reads(jobs, timeout)

    vendor = None
    if "config" in ok:
        if len(ok["config"]) == 2:
            vendor = int.from_bytes(ok["config"], "little")
        else:
            err["config"] = "short_read"
    heartbeat = _num(ok, err, "tt_heartbeat")
    sample = {
        "ts_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_local": now.astimezone().isoformat(timespec="seconds"),
        "boot_id": boot_id(),
        "uptime_s": _proc("/proc/uptime", lambda s: float(s.split()[0])),
        "kmd_loaded": _str(ok, err, "kmd_version"),
        "alive": vendor == VENDOR_ALIVE and heartbeat is not None,
        "vendor_id": "0x%04x" % vendor if vendor is not None else None,
        "link_speed": _str(ok, err, "current_link_speed"),
        "link_width": _num(ok, err, "current_link_width"),
        "power_state": _str(ok, err, "power_state"),
        "heartbeat": heartbeat,
        "heartbeat_delta": None,
        "hb_stalled": False,
        "therm_trip_count": _num(ok, err, "tt_therm_trip_count"),
        "aiclk": _num(ok, err, "tt_aiclk"),
        "arcclk": _num(ok, err, "tt_arcclk"),
        "axiclk": _num(ok, err, "tt_axiclk"),
        "temp_c": _num(ok, err, "temp1_input"),
        "power_w": _num(ok, err, "power1_input"),
        "current_a": _num(ok, err, "curr1_input"),
        "volt_v": _num(ok, err, "in0_input"),
        "fan_rpm": _num(ok, err, "fan1_input"),
        "errors": err,
    }
    return sample


class Watch:
    """The state carried from sample to sample of one run: heartbeat delta, stall counter, alive/dead transitions."""

    def __init__(self):
        self.prev_hb = None
        self.zero_run = 0
        self.prev_alive = None
        self.last_alive_ts = None
        self.dead_since = None

    def step(self, s):
        """Fill heartbeat_delta / hb_stalled into sample `s`; returns the lines to write: [s] plus a chip_lost / chip_back event."""
        hb = s["heartbeat"]
        delta = hb - self.prev_hb if hb is not None and self.prev_hb is not None else None
        self.zero_run = self.zero_run + 1 if delta == 0 else 0
        s["heartbeat_delta"] = delta
        s["hb_stalled"] = self.zero_run >= 2
        self.prev_hb = hb
        ts = s["ts_utc"]
        out = [s]
        if s["alive"]:
            if self.prev_alive is False:
                out.append({"event": "chip_back", "ts_utc": ts, "boot_id": s["boot_id"], "dead_since_ts_utc": self.dead_since, "last_alive_ts_utc": self.last_alive_ts})
            self.last_alive_ts = ts
            self.dead_since = None
        else:
            if self.prev_alive is not False:
                self.dead_since = ts
            if self.prev_alive:
                out.append({"event": "chip_lost", "ts_utc": ts, "boot_id": s["boot_id"], "last_alive_ts_utc": self.last_alive_ts})
        self.prev_alive = s["alive"]
        return out


# --- log file ---
def default_out_dir():
    home = os.environ.get("TTAW_HOME") or os.path.join(os.path.expanduser("~"), "ttaw-phase0")
    return os.path.join(home, "logs", "chipwatch")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def say(fd, text):
    """Unbuffered write to fd 1 or 2 (the chipwatch.out file of a detached run); a failure is ignored, there is nowhere left to report it."""
    try:
        os.write(fd, text.encode("utf-8", "replace"))
    except OSError:
        pass


class Log:
    """Appends JSON lines to out_dir/chipwatch_<local date>.jsonl (open, one write, close: flushed, and a day change or a deleted file needs no
    special case). write() never raises an OSError: a failed write is counted, said once per distinct text on stderr, and one write_error line
    with the count follows the first write that works again. After a failure the next line starts with a newline, so a half-written line stays
    alone."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.fails, self.first_ts, self.last_err, self.said, self.torn = 0, None, None, set(), False

    def _append(self, obj):
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "chipwatch_%s.jsonl" % datetime.now().strftime("%Y%m%d"))
        try:
            with open(path, "a") as f:
                f.write(("\n" if self.torn else "") + line)
        except OSError:
            self.torn = True
            raise
        self.torn = False

    def write(self, obj):
        if "event" in obj and "boot_id" not in obj:
            obj = dict(obj, boot_id=boot_id())
        try:
            self._append(obj)
        except OSError as exc:
            self.fails += 1
            self.first_ts = self.first_ts or utc_now()
            self.last_err = "%s: %s" % (errno.errorcode.get(exc.errno, "OSError"), exc.strerror or exc)
            if self.last_err not in self.said:
                self.said.add(self.last_err)
                say(2, "chipwatch: cannot write the log in %s: %s\n" % (self.out_dir, self.last_err))
            return False
        if self.fails:
            try:
                self._append({"event": "write_error", "ts_utc": utc_now(), "boot_id": boot_id(), "count": self.fails, "first_ts_utc": self.first_ts, "last_error": self.last_err})
                self.fails, self.first_ts, self.last_err = 0, None, None
            except OSError:
                pass                                    # still failing: the counters stay, the next good write reports them
        return True


# --- the lock and the pidfile ---
def pidfile_of(out_dir):
    return os.path.join(out_dir, "chipwatch.pid")


def lock_path(out_dir):
    return os.path.join(out_dir, "chipwatch.lock")


def lock_held(out_dir):
    """True when a `run` process holds D/chipwatch.lock (a shared try-lock fails against its exclusive one; the kernel drops the lock when the
    holder dies or the host reboots)."""
    try:
        fd = os.open(lock_path(out_dir), os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError as exc:
        return exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN)
    finally:
        os.close(fd)


def take_lock(out_dir):
    """The fd of an exclusive non-blocking flock on D/chipwatch.lock (kept open for the life of the process), or None when another logger holds
    it. Retries for 0.5 s: a probe of `status` or `start` holds a shared lock for microseconds."""
    fd = os.open(lock_path(out_dir), os.O_RDWR | os.O_CREAT, 0o644)
    for _ in range(10):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError as exc:
            if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                os.close(fd)
                raise
            time.sleep(0.05)
    os.close(fd)
    return None


def write_pidfile(out_dir):
    try:
        with open(pidfile_of(out_dir), "w") as f:
            f.write("%d\n" % os.getpid())
    except OSError as exc:
        say(2, "chipwatch: cannot write the pidfile: %s\n" % exc)


def relock(out_dir, lock_fd):
    """Once per sample: is D/chipwatch.lock still the file we hold the lock on (fstat against stat)? A deleted or moved directory is not: then
    re-create it and re-take the lock. Returns (fd, None) when nothing changed, (new fd, "lock_recreated"), or (fd, "lock_lost") when another
    process already holds a new lock (the caller exits 3). A failure to re-create (no space, permissions) keeps the old fd; the next sample tries again."""
    try:
        a, b = os.fstat(lock_fd), os.stat(lock_path(out_dir))
        if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
            return lock_fd, None
    except OSError:
        pass                                              # the file or its directory is gone
    try:
        os.makedirs(out_dir, exist_ok=True)
        new_fd = take_lock(out_dir)
    except OSError:
        return lock_fd, None
    if new_fd is None:
        return lock_fd, "lock_lost"
    os.close(lock_fd)
    write_pidfile(out_dir)
    return new_fd, "lock_recreated"


def read_pid(out_dir):
    try:
        with open(pidfile_of(out_dir)) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def is_chipwatch(pid):
    """True when /proc/<pid>/cmdline is `... ttaw_chipwatch.py ... run ...` (an editor on the script, or a reused pid, is not a logger)."""
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            args = f.read().split(b"\0")
    except OSError:
        return False
    for i, arg in enumerate(args):
        if os.path.basename(arg.decode("utf-8", "replace")) == SELF:
            return b"run" in args[i + 1:]
    return False


# --- verbs ---
def sample_args(a):
    return {"root": a.sysfs_root, "pci_addr": a.pci_addr, "chip_class": a.chip_class_dir}


def cmd_once(a):
    print(json.dumps(take_sample(**sample_args(a)), separators=(",", ":")), flush=True)
    return 0


def cmd_run(a):
    stop = threading.Event()
    why = []

    def on_signal(signum, _frame):
        why.append(signal.Signals(signum).name)
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, on_signal)
    try:
        os.makedirs(a.out_dir, exist_ok=True)
        lock_fd = take_lock(a.out_dir)
    except OSError as exc:
        say(2, "chipwatch: cannot create the lock in %s: %s\n" % (a.out_dir, exc))
        return 1
    if lock_fd is None:
        say(2, "chipwatch: another logger holds the lock in %s, this one exits\n" % a.out_dir)
        return 3
    try:
        write_pidfile(a.out_dir)
        log = Log(a.out_dir)
        cls = os.path.join(a.sysfs_root, "sys/class/tenstorrent", a.chip_class_dir)
        ident = ("tt_fw_bundle_ver", "tt_card_type")
        ok, _err = guarded_reads(dict((n, functools.partial(_read_file, os.path.join(cls, n), 64)) for n in ident))
        event = {"event": "started", "ts_utc": utc_now(), "pid": os.getpid(), "interval_s": a.interval, "python": sys.version.split()[0]}
        event.update((n, _text(ok[n]) if n in ok else None) for n in ident)
        log.write(event)
        say(1, "chipwatch: pid %d, every %g s, into %s\n" % (os.getpid(), a.interval, a.out_dir))
        watch = Watch()
        nxt = time.monotonic()
        while not stop.is_set():
            lock_fd, lock_event = relock(a.out_dir, lock_fd)
            if lock_event:
                log.write({"event": lock_event, "ts_utc": utc_now()})
                if lock_event == "lock_lost":
                    say(2, "chipwatch: the lock file in %s was replaced and another logger holds the new one, this one exits\n" % a.out_dir)
                    return 3
            try:
                for line in watch.step(take_sample(**sample_args(a))):
                    log.write(line)
            except Exception as exc:                    # noqa: BLE001  (the loop must outlive any sampler bug)
                log.write({"event": "sampler_error", "ts_utc": utc_now(), "error": "%s: %s" % (type(exc).__name__, exc)})
            nxt += a.interval
            now = time.monotonic()
            if nxt < now:                               # a slow sample: skip the missed ticks, no burst to catch up
                nxt = now
            stop.wait(nxt - now)
        log.write({"event": "stopped", "ts_utc": utc_now(), "reason": why[0] if why else "unknown"})
        return 0
    finally:
        os.close(lock_fd)


def cmd_start(a):
    if lock_held(a.out_dir):
        print("chipwatch: REFUSED, a logger already runs (pid %s, lock in %s)" % (read_pid(a.out_dir), a.out_dir))
        return 3
    out_path = os.path.join(a.out_dir, "chipwatch.out")
    argv = [sys.executable, "-I", "-B", os.path.abspath(__file__), "--sysfs-root", a.sysfs_root, "--pci-addr", a.pci_addr,
            "--chip-class-dir", a.chip_class_dir, "run", "--interval", repr(a.interval), "--out-dir", a.out_dir]
    try:
        os.makedirs(a.out_dir, exist_ok=True)           # (a stale pidfile stays: the new run overwrites it, and a concurrent start must not delete a fresh one)
        with open(out_path, "a") as out:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    except OSError as exc:
        print("chipwatch: cannot start: %s" % exc)
        return 1
    deadline = time.monotonic() + 5.0                   # the run process writes the pidfile only after it holds the lock
    while read_pid(a.out_dir) != proc.pid:
        if proc.poll() is not None:
            if proc.returncode == 3:
                print("chipwatch: REFUSED, another start won the lock (see %s)" % out_path)
                return 3
            print("chipwatch: the logger exited at once (code %d), see %s" % (proc.returncode, out_path))
            return 1
        if time.monotonic() > deadline:
            print("chipwatch: no sign of life from pid %d within 5 s, see %s" % (proc.pid, out_path))
            return 1
        time.sleep(0.05)
    print("chipwatch: started, pid %d, every %g s, log %s" % (proc.pid, a.interval, a.out_dir))
    return 0


def cmd_stop(a):
    pid = read_pid(a.out_dir)
    if not lock_held(a.out_dir):
        stale = os.path.exists(pidfile_of(a.out_dir))
        try:
            os.unlink(pidfile_of(a.out_dir))
        except OSError:
            pass
        print("chipwatch: nothing was running" + (" (stale pidfile of pid %s removed)" % pid if stale else ""))
        return 0
    if pid is None or not is_chipwatch(pid):
        print("chipwatch: a logger holds the lock but the pidfile does not name it (pid %s); nothing was signalled, find it with: fuser %s"
              % (pid, lock_path(a.out_dir)))
        return 1
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 5.0
    while lock_held(a.out_dir) and time.monotonic() < deadline:
        time.sleep(0.1)
    if lock_held(a.out_dir):
        print("chipwatch: pid %d did not exit within 5 s after SIGTERM (pidfile kept)" % pid)
        return 1
    try:
        os.unlink(pidfile_of(a.out_dir))
    except OSError:
        pass
    print("chipwatch: stopped pid %d" % pid)
    return 0


def last_ts(path):
    """ts_utc of the last line of a log file, or None."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 4096))
            lines = [x for x in f.read().splitlines() if x.strip()]
        return json.loads(lines[-1])["ts_utc"]
    except (OSError, IndexError, ValueError, KeyError, TypeError):
        return None


def cmd_status(a):
    held, pid = lock_held(a.out_dir), read_pid(a.out_dir)
    if held:
        print("chipwatch: running, pid %d" % pid if pid and is_chipwatch(pid) else "chipwatch: running (the lock is held; the pidfile does not name the holder)")
    else:
        print("chipwatch: not running" + (" (stale pidfile of pid %s)" % pid if os.path.exists(pidfile_of(a.out_dir)) else ""))
    logs = sorted(glob.glob(os.path.join(a.out_dir, "chipwatch_*.jsonl")))
    if logs:
        ts = last_ts(logs[-1])
        age = ""
        if ts:
            try:
                age = " (%d s ago)" % (datetime.now(timezone.utc) - datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds()
            except ValueError:
                pass
        print("newest log: %s, last line: %s%s" % (logs[-1], ts or "unreadable", age))
    else:
        print("newest log: none in %s" % a.out_dir)
    return 0 if held else 1


REPORT_COLS = ("ts_utc", "alive", "vendor_id", "heartbeat_delta", "hb_stalled", "temp_c", "power_w", "aiclk", "link_speed", "link_width", "power_state")


def load_rows(out_dir):
    """Every line of the daily files, oldest first; damaged, truncated and non-object lines are skipped."""
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "chipwatch_*.jsonl"))):
        try:
            with open(path, errors="replace") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        rows.append(row)
        except OSError:
            continue
    return rows


def split_boots(rows):
    """[(boot_id, rows)] in order of first appearance (a line without boot_id belongs to the boot before it)."""
    boots, cur = {}, None
    for r in rows:
        cur = r.get("boot_id") or cur
        boots.setdefault(cur, []).append(r)
    return list(boots.items())


def _dead(r):
    return "event" not in r and r.get("alive") is False


def _row(r):
    return " ".join(str(r.get(k)) for k in REPORT_COLS)


def cmd_report(a):
    boots = split_boots(load_rows(a.out_dir))
    if not boots:
        print("chipwatch report: no log lines in %s" % a.out_dir)
        return 1
    print("boots in the log, oldest first:")
    for bid, rows in boots:
        print("  %-8s %s .. %s  samples %d  dead %d  chip_lost %d" % (str(bid)[:8], rows[0].get("ts_utc"), rows[-1].get("ts_utc"),
              sum("event" not in r for r in rows), sum(_dead(r) for r in rows), sum(r.get("event") == "chip_lost" for r in rows)))
    if a.boot:
        picked = [b for b in boots if str(b[0]).startswith(a.boot)]
        if not picked:
            print("chipwatch report: no boot id starts with %r" % a.boot)
            return 1
        why = "selected with --boot"
    else:
        picked = [b for b in boots if any(r.get("event") == "chip_lost" or _dead(r) for r in b[1])]
        why = "the most recent boot with a chip_lost event or a dead sample"
        if not picked:
            smp = [r for r in boots[-1][1] if "event" not in r]
            print("no hang recorded in this log; the newest boot's last sample:")
            print(" ".join(REPORT_COLS))
            print(_row(smp[-1]) if smp else "(no sample in that boot)")
            return 0
    bid, rows = picked[-1]
    smp = [r for r in rows if "event" not in r]
    dead = [n for n, r in enumerate(smp) if r.get("alive") is False]
    j = len(smp)                                          # j: the first sample of the final dead run, i: the last alive sample before it
    if dead:
        j = dead[-1]
        while j > 0 and smp[j - 1].get("alive") is False:
            j -= 1
    i = j - 1
    print("analysing boot %s (%s), %d samples" % (str(bid)[:8], why, len(smp)))
    if not smp:
        print("no samples in this boot")
    elif not dead:
        print("no dead sample in this boot: its last samples follow")
    elif i < 0:
        print("no alive sample before the first dead one (first dead: #%d at %s)" % (j + 1, smp[j].get("ts_utc")))
    else:
        print("last alive sample: #%d at %s; first dead sample: #%d at %s" % (i + 1, smp[i].get("ts_utc"), j + 1, smp[j].get("ts_utc")))
    print(" ".join(REPORT_COLS))
    for r in smp[max(0, i - 6): j + 3]:
        print(_row(r))
    if dead:
        print("errors of the first dead sample: %s" % json.dumps(smp[j].get("errors")))
    for r in [r for r in rows if r.get("event") in ("chip_lost", "chip_back")][-3:]:
        print(json.dumps(r, separators=(",", ":")))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog=SELF, description="Passive Tenstorrent chip telemetry logger (sysfs only; never opens the device).")
    sub = ap.add_subparsers(dest="verb", required=True, metavar="VERB")
    once = sub.add_parser("once", help="one sample as one JSON line")
    run = sub.add_parser("run", help="foreground loop")
    start = sub.add_parser("start", help="run detached")
    stop = sub.add_parser("stop", help="stop the detached logger")
    status = sub.add_parser("status", help="running? newest log, last line")
    report = sub.add_parser("report", help="read the log after a hang, per boot")
    report.add_argument("--boot", default="", help="analyse the boot whose boot_id starts with this (default: the most recent boot with a hang)")
    for p in (run, start):
        p.add_argument("--interval", type=float, default=DEFAULT_INTERVAL, help="seconds between samples (default 30, minimum 5, maximum 3600)")
    for p in (run, start, stop, status, report):
        p.add_argument("--out-dir", default=default_out_dir(), help="log directory (default ${TTAW_HOME:-$HOME/ttaw-phase0}/logs/chipwatch)")
    for p in (ap, once, run, start, stop, status, report):      # global options before or after the verb; the verb parsers must not overwrite the first
        top = p is ap
        p.add_argument("--sysfs-root", default="/" if top else argparse.SUPPRESS, help="root of the sysfs tree (default /)")
        p.add_argument("--pci-addr", default="0000:03:00.0" if top else argparse.SUPPRESS, help="PCI address of the card")
        p.add_argument("--chip-class-dir", default="tenstorrent!0" if top else argparse.SUPPRESS, help="directory below /sys/class/tenstorrent")
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    interval = getattr(a, "interval", None)
    if interval is not None and not (math.isfinite(interval) and MIN_INTERVAL <= interval <= MAX_INTERVAL):
        ap.error("--interval must be a number between %g and %g seconds" % (MIN_INTERVAL, MAX_INTERVAL))
    return {"once": cmd_once, "run": cmd_run, "start": cmd_start, "stop": cmd_stop, "status": cmd_status, "report": cmd_report}[a.verb](a)


if __name__ == "__main__":
    sys.exit(main())
