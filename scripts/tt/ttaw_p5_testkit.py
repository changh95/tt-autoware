#!/usr/bin/env python3
"""ttaw_p5_testkit.py - shared fakes of the Phase 5 test suites (NOT a test; chip-free).

Used by scripts/tt/test_ttaw_p5.py and scripts/tt/test_ttaw_p5_report.py. Python 3 stdlib only, nothing happens at import time.

WHAT IT BUILDS (one `Kit` per scenario, everything under one temporary directory)
  a temporary HOME, TTAW_HOME, TTAW_CHIP_LOCK, TTAW_STAMP_DIR, TTAW_TTM_CACHE_ROOT, HF cache and data directory, a stub directory
  first on PATH holding
    docker          a stub over a JSON state directory: a simulated RViz container and a simulated "owner" planner server (which can
                    be set hung), every server and node container the fakes create; it answers ps, inspect, top, logs, version, info,
                    images, image inspect, network ls|inspect|create, stop, rm and `exec <ctr> ps`; anything else exits 99 (FORBIDDEN)
    nvidia-smi      a stub that lists no compute app (or one pid, to inject a GPU hit)
    ttserve.sh      the fake ttserve (AUTOWARE_TT_TTSERVE): start | smoke | stop | status only, refuses every model that is not in its
                    allow-list, refuses a TTAW_HOME outside the temp root and port 20000, writes state files with every t_* key, a stop
                    log with the real wording, bench.json, and starts a DETACHED loopback /health + /info + /predict stub server that
                    ends when a stop-flag file appears (no signals, no kill)
    node scripts    replay_{yolox,bevdet,bevformer,cp}.sh, run_planning_sim.sh, run_logging_p3.sh, make_tt_bevdet_param.py,
                    make_tt_bevformer_param.py (TTAW_P5_NODE_SCRIPTS) that write realistic run directories (drive.json, monitor.json,
                    provenance.txt, a small sqlite3 replay_bag with CDR debug topics, bboxes/images/debug jsonl, ...)
    run_rviz_sim.sh  the fake restore (TTAW_P5_RUN_RVIZ_SIM)
  Every file a fake writes says fake=true where the format allows. No env.local.sh exists, so the wrapper cannot shadow the stub docker;
  the suites call `python3 -B -I scripts/tt/ttaw_p5.py` directly.

KNOBS (environment of the harness call, passed on to the fakes; the fake-only TTAW_P5_FAKE_* knobs of the harness are separate)
  FAKE_TIME_SCALE         multiplies every sleep of the fakes
  FAKE_START_SLEEP        seconds of one server boot (default 0.6)      FAKE_STOP_SLEEP seconds of one server stop (default 0.4)
  FAKE_LOCK_WAIT_S        seconds the holder waits for the chip lock    FAKE_SMOKE_SLEEP seconds of one smoke call (default 0.3)
  FAKE_START_SEQ          comma list, one entry per `ttserve start` call, in order: ok | attach4 (READY, network attach failed, rc 4) |
                          fail (rc 1) | pin (rc 1, "could only pin" in the log) | lockwait (the start call waits for the lock and is
                          READY after it) | boot_timeout (the start returns rc 2, phase boot_timeout) |
                          queue (the lock stays busy: the start gives up after FAKE_START_RETURN_AFTER_S, CANCELS the queued holder
                          like the real `ttserve.sh start --wait N` does (phase aborted, rc 2, no container, the chip never opened)) |
                          slow (the boot outlives the wait: the holder has the lock and is in phase serving for FAKE_SLOW_BOOT_S when the
                          start gives up with rc 2 and "the boot continues under the lock"; READY comes later = the late_ready path) |
                          slow_fail (like slow, then the holder ends in phase failed) | slow_timeout (like slow, then phase boot_timeout
                          with the container Up)
                          A queued holder is NEVER left alive after a give-up: the real script cancels it (scripts/tt/ttserve.sh lines
                          35-37 and 612-614); only a holder that is already past the lock (phase serving) continues.
  FAKE_START_RETURN_AFTER_S   how long a `queue`, `slow`, `slow_fail` or `slow_timeout` start waits before it gives up with rc 2 (default 1.0)
  FAKE_SLOW_BOOT_S        seconds the holder of a slow mode stays in phase serving before it ends (default 7.0)
  FAKE_UNCLEAN_CONTAINERS space list of containers whose stop is NOT clean (mesh reset text, exit code 137)
  FAKE_STOP_POSTCHECK_FAIL=1   the stop prints a [FAIL] flock line and exits 1 (container gone)
  FAKE_SMOKE_RC           exit code of `ttserve smoke`
  FAKE_NODE_SLEEP         seconds a node run lasts (default 1.5; it must outlive the 0.5 s container poll)
  FAKE_NODE_<MODULE>_SEQ  comma list of overrides per call of that node script (MODULE = YOLOX BEVDET BEVFORMER CP PLANNER LOGGING):
                          a number = exit with that code at once (3 = refused, nothing written) | ok | short (too few outputs)
  FAKE_NODE_DISTANCE_ONLY=1    the planner run ends DISTANCE_ONLY (exit 1, numbers kept)
  FAKE_NODE_GPU=1         the node container carries a device request and an nvidia device (GPU evidence FAIL)
  FAKE_NODE_LEAVE_CONTAINER=1  the node container is left behind (leftover cleanup)
  FAKE_NVIDIA_HIT=1       nvidia-smi lists the pid of the node container
  FAKE_DOCKER_STOP_STUCK  container name whose `docker stop` does nothing
  FAKE_RVIZ_RC / FAKE_RVIZ_NO_PROCS=1 / FAKE_RVIZ_NO_PLANNER=1   the fake restore fails / leaves rviz2 out / leaves the planner down
"""
import atexit
import hashlib
import http.server
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PY = sys.executable or "python3"

MODULES = ("planner", "centerpoint", "yolox", "bevdet", "bevformer")
MODELS = ("diffusion-planner", "centerpoint", "yolox", "bevdet", "bevformer")
PLANNER_C = "tt-model-diffusion-planner-p150-default"
VIZ_C = "ttaw-aw-viz"
DERIVED = "ttaw-autoware:humble-2.0.0-dp"
NODE_C = {"planner": "ttaw-p5-sim", "centerpoint": "ttaw-p3-sim", "yolox": "ttaw-p3b-replay", "bevdet": "ttaw-p3c-replay",
          "bevformer": "ttaw-p3d-replay", "cp-replay": "ttaw-p3-replay"}
NODE_SCRIPT_NAMES = ("replay_yolox.sh", "replay_bevdet.sh", "replay_bevformer.sh", "replay_cp.sh", "run_planning_sim.sh",
                     "run_logging_p3.sh", "make_tt_bevdet_param.py", "make_tt_bevformer_param.py")

# =====================================================================================================================
# the fake library: ONE module written next to the stubs (ttaw_fakelib.py); every stub script is a three line wrapper
# =====================================================================================================================
FAKELIB_SRC = r'''
# ttaw_fakelib.py - generated by scripts/tt/ttaw_p5_testkit.py. FAKE stand-ins of docker, ttserve.sh, nvidia-smi and the node
# scripts for the chip-free Phase 5 tests. Nothing here opens a device, a real container or a real server.
import hashlib
import http.server
import json
import os
import random
import re
import signal
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time

FAKE = True
NODE_C = {"planner": "ttaw-p5-sim", "centerpoint": "ttaw-p3-sim", "yolox": "ttaw-p3b-replay", "bevdet": "ttaw-p3c-replay",
          "bevformer": "ttaw-p3d-replay", "cp-replay": "ttaw-p3-replay"}


def now():
    return time.time()


def iso(t=None, frac=True):
    t = now() if t is None else t
    s = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t))
    return s + (".%06dZ" % int((t - int(t)) * 1e6) if frac else "Z")


def tod(t=None):
    return time.strftime("%H:%M:%S", time.gmtime(now() if t is None else t))


def scale():
    try:
        return float(os.environ.get("FAKE_TIME_SCALE") or 1.0)
    except ValueError:
        return 1.0


def fenv(name, default):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def nap(seconds):
    time.sleep(max(0.0, seconds * scale()))


def die(code, text):
    sys.stderr.write("[fake] ERROR: %s\n" % text)
    sys.stderr.flush()
    sys.exit(code)


def under_tmp(path):
    p = os.path.realpath(path)
    r = os.path.realpath(tempfile.gettempdir())
    return p == r or p.startswith(r.rstrip(os.sep) + os.sep)


def guard_home():
    home = os.environ.get("TTAW_HOME", "")
    if not home or not under_tmp(home):
        die(97, "the fake refuses a TTAW_HOME outside the temp root: %r" % home)
    return home


def root():
    r = os.environ.get("FAKE_ROOT", "")
    if not r or not under_tmp(r):
        die(97, "FAKE_ROOT is not under the temp root")
    return r


def write_atomic(path, text):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def append_line(path, line):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (line.rstrip("\n") + "\n").encode("utf-8", "replace"))
    finally:
        os.close(fd)


def ledger(kind, argv, extra=None):
    rec = {"t": now(), "kind": kind, "argv": list(argv), "cwd": os.getcwd(), "pid": os.getpid(), "fake": True}
    if extra:
        rec.update(extra)
    try:
        append_line(os.path.join(root(), "ledger", kind + ".jsonl"), json.dumps(rec))
    except OSError:
        pass


def seq_next(name):
    # entry n of FAKE_<name>_SEQ for the n-th call of that kind (None when the variable is unset or the list is used up)
    spec = os.environ.get("FAKE_%s_SEQ" % name)
    if not spec:
        return None
    d = os.path.join(root(), "counters")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, b"x")
        n = os.fstat(fd).st_size - 1
    finally:
        os.close(fd)
    items = [x.strip() for x in spec.split(",")]
    return items[n] if n < len(items) else None


# ---------------------------------------------------------------------------------------------------- docker state
def dstate():
    d = os.environ.get("FAKE_DSTATE", "")
    if not d or not under_tmp(d):
        die(97, "FAKE_DSTATE is not under the temp root")
    return d


def cpath(name):
    return os.path.join(dstate(), "containers", name + ".json")


def cload(name):
    return read_json(cpath(name))


def csave(rec):
    write_atomic(cpath(rec["name"]), json.dumps(rec, indent=1, sort_keys=True))


def cremove(name):
    try:
        os.unlink(cpath(name))
    except OSError:
        pass


def clist():
    d = os.path.join(dstate(), "containers")
    out = []
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return out
    for n in names:
        if n.endswith(".json"):
            rec = read_json(os.path.join(d, n))
            if isinstance(rec, dict) and rec.get("name"):
                out.append(rec)
    out.sort(key=lambda r: (r.get("created_t") or 0, r["name"]))
    return out


def new_container(name, image, kind, running=True, env=None, devices=None, device_requests=None, networks=None, labels=None, procs=None,
                  log=None, created_t=None):
    t = now() if created_t is None else created_t
    return {"name": name, "id": hashlib.md5(("%s%f" % (name, t)).encode()).hexdigest()[:12], "image": image, "kind": kind, "running": running,
            "created": iso(t), "created_t": t, "started": iso(t), "env": list(env or []), "devices": list(devices or []),
            "device_requests": list(device_requests or []), "networks": list(networks or []), "labels": dict(labels or {}),
            "procs": [list(p) for p in (procs or [])], "log": log, "exit_code": 0, "finished_t": None, "fake": True}


def status_text(rec):
    t0 = rec.get("created_t") or now()
    if rec.get("running"):
        return "Up %d seconds" % max(1, int(now() - t0))
    return "Exited (%s) %d seconds ago" % (rec.get("exit_code", 0), max(1, int(now() - (rec.get("finished_t") or t0))))


def render(fmt, rec):
    out = fmt.replace("\\t", "\t")
    out = out.replace("{{.Names}}", rec["name"]).replace("{{.Status}}", status_text(rec)).replace("{{.Image}}", rec.get("image") or "")
    out = out.replace("{{.ID}}", rec.get("id") or "")
    out = re.sub(r'\{\{\.Label "([^"]*)"\}\}', lambda m: (rec.get("labels") or {}).get(m.group(1), ""), out)
    return out


def read_lines(path):
    try:
        with open(path) as fh:
            return [x.rstrip("\n") for x in fh if x.strip()]
    except OSError:
        return []


def docker_main(argv):
    forbidden = False
    verb = argv[0] if argv else ""
    sub = argv[1] if len(argv) > 1 else ""
    known = ("version", "info", "ps", "inspect", "top", "logs", "images", "image", "network", "stop", "rm", "exec", "pull")
    if verb not in known or (verb == "image" and sub != "inspect") or (verb == "network" and sub not in ("ls", "inspect", "create")) \
            or verb == "pull":
        forbidden = True
    if verb == "logs" and any(a in ("-f", "--follow") for a in argv):
        forbidden = True
    if verb == "rm" and any(a in ("-f", "--force") for a in argv):
        forbidden = True
    try:
        append_line(os.path.join(dstate(), "docker.log"), json.dumps({"t": now(), "argv": argv, "forbidden": forbidden, "pid": os.getpid()}))
    except OSError:
        pass
    if forbidden:
        sys.stderr.write("FORBIDDEN docker %s\n" % " ".join(argv))
        return 99
    ds = dstate()
    if verb == "version":
        if os.environ.get("FAKE_DOCKER_SHIM"):
            sys.stderr.write("template parsing error: can't evaluate field Server in type *define.Version (podman)\n")
            return 125
        print("28.5.2|Docker Engine - Community")
        return 0
    if verb == "info":
        print("[name=seccomp,profile=builtin name=rootless name=cgroupns]")
        return 0
    if verb == "ps":
        fmt = "{{.Names}}"
        if "--format" in argv:
            fmt = argv[argv.index("--format") + 1]
        every = "-a" in argv or "--all" in argv
        for rec in clist():
            if rec.get("running") or every:
                print(render(fmt, rec))
        return 0
    if verb == "images":
        for line in read_lines(os.path.join(ds, "images.txt")):
            parts = line.split()
            if parts:
                print(parts[0])
        return 0
    if verb == "image":
        ids = {}
        for line in read_lines(os.path.join(ds, "images.txt")):
            parts = line.split()
            if len(parts) == 2:
                ids[parts[0]] = parts[1]
        if argv[-1] in ids:
            print(ids[argv[-1]])
            return 0
        sys.stderr.write("Error: No such image: %s\n" % argv[-1])
        return 1
    if verb == "network":
        nets = [x.split()[0] for x in read_lines(os.path.join(ds, "networks.txt"))]
        if sub == "ls":
            for n in nets:
                print(n)
            return 0
        if sub == "inspect":
            if argv[-1] in nets and not os.environ.get("FAKE_DOCKER_NO_NETWORK"):
                print("[]")
                return 0
            sys.stderr.write("Error: No such network: %s\n" % argv[-1])
            return 1
        append_line(os.path.join(ds, "networks.txt"), argv[-1])
        print(argv[-1])
        return 0
    name = argv[-1] if len(argv) > 1 else ""
    if verb == "inspect":
        rec = cload(name)
        if rec is None:
            sys.stderr.write("Error: No such object: %s\n" % name)
            return 1
        env = list(rec.get("env") or [])
        obj = {"Id": rec["id"] + "0" * 52, "Name": "/" + rec["name"], "Created": rec["created"],
               "State": {"Running": bool(rec.get("running")), "Status": "running" if rec.get("running") else "exited",
                         "StartedAt": rec.get("started"), "ExitCode": rec.get("exit_code", 0)},
               "Config": {"Image": rec.get("image"), "Env": env, "Labels": rec.get("labels") or {}},
               "HostConfig": {"Devices": [{"PathOnHost": d, "PathInContainer": d, "CgroupPermissions": "rwm"} for d in rec.get("devices") or []],
                              "DeviceRequests": rec.get("device_requests") or None},
               "NetworkSettings": {"Networks": dict((n, {"NetworkID": "fake"}) for n in rec.get("networks") or [])},
               "fake": True}
        print(json.dumps([obj], indent=1))
        return 0
    if verb == "top":
        name = argv[1]
        rec = cload(name)
        if rec is None or not rec.get("running"):
            sys.stderr.write("Error response from daemon: container %s is not running\n" % name)
            return 1
        withargs = "-eo" in argv
        print("PID ARGS" if withargs else "PID COMMAND")
        for pid, args in rec.get("procs") or []:
            print("%s %s" % (pid, args))
        return 0
    if verb == "logs":
        rec = cload(name)
        if rec is None:
            sys.stderr.write("Error: No such container: %s\n" % name)
            return 1
        since = None
        if "--since" in argv:
            try:
                since = float(argv[argv.index("--since") + 1])
            except ValueError:
                since = None
        tail = None
        if "--tail" in argv:
            try:
                tail = int(argv[argv.index("--tail") + 1])
            except ValueError:
                tail = None
        lines = read_lines(rec.get("log") or "")
        keep = []
        for line in lines:
            m = re.match(r"^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(\.\d+)?Z", line)
            if since is not None and m:
                import calendar
                t = calendar.timegm(tuple(int(m.group(i)) for i in range(1, 7)) + (0, 0, 0)) + (float(m.group(7)) if m.group(7) else 0.0)
                if t < since:
                    continue
            keep.append(line)
        if tail is not None:
            keep = keep[-tail:]
        for line in keep:
            print(line)
        return 0
    if verb == "stop":
        rec = cload(name)
        if rec is None:
            sys.stderr.write("Error response from daemon: No such container: %s\n" % name)
            return 1
        nap(fenv("FAKE_DOCKER_STOP_SLEEP", 0.3))
        stuck = (os.environ.get("FAKE_DOCKER_STOP_STUCK") or "").split()
        if name not in stuck and rec.get("kind") != "server":
            rec["running"] = False
            rec["procs"] = []
            rec["finished_t"] = now()
            csave(rec)
        print(name)
        return 0
    if verb == "rm":
        rec = cload(name)
        if rec is None:
            sys.stderr.write("Error response from daemon: No such container: %s\n" % name)
            return 1
        if rec.get("running"):
            sys.stderr.write("Error response from daemon: cannot remove a running container %s\n" % name)
            return 1
        cremove(name)
        print(name)
        return 0
    if verb == "exec":
        rec = cload(argv[1])
        if rec is None or not rec.get("running"):
            sys.stderr.write("Error response from daemon: container %s is not running\n" % argv[1])
            return 1
        cmd = argv[2:]
        if cmd[:1] == ["ps"]:
            print("COMMAND")
            for _pid, args in rec.get("procs") or []:
                print(args)
            return 0
        if cmd[:4] == ["ros2", "topic", "echo", "--once"]:
            print("header: {frame_id: map}\nobjects: []  # fake objects snapshot")
            return 0
        return 99
    return 99


def nvidia_main(argv):
    ledger("nvidia-smi", argv)
    if os.environ.get("FAKE_NVIDIA_HIT"):
        print("40001, python3, 512")
    if os.environ.get("FAKE_NVIDIA_OTHER"):
        print("1234, Xorg-fake-other-user, 100")
    return 0


# ---------------------------------------------------------------------------------------------------- ttserve
def http_ok(port, path="/health", timeout=0.5):
    import urllib.request
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:%d%s" % (port, path), timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def http_post(port, path, body=b"{}", timeout=3.0):
    import urllib.request
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=body, method="POST")
        t0 = time.perf_counter()
        with opener.open(req, timeout=timeout) as resp:
            resp.read()
        return (time.perf_counter() - t0) * 1e3
    except Exception:
        return None


def st_read(path):
    state = {}
    try:
        with open(path) as fh:
            for line in fh.read().splitlines():
                k, eq, v = line.partition("=")
                if eq and k:
                    state[k] = v
    except OSError:
        return {}
    return state


def st_write(path, state):
    write_atomic(path, "".join("%s=%s\n" % (k, v) for k, v in state.items()))


def st_set(path, **kv):
    s = st_read(path)
    for k, v in kv.items():
        s[k] = "" if v is None else (("%.9f" % v) if isinstance(v, float) else str(v))
    st_write(path, s)
    return s


def pid_alive(pid):
    try:
        return int(pid) > 0 and os.path.isdir("/proc/%d" % int(pid))
    except (TypeError, ValueError):
        return False


def jit_dir(pkg):
    return os.path.join(os.environ.get("TTAW_TTM_CACHE_ROOT", ""), pkg, "cache")


def jit_bytes(pkg):
    total = 0
    for dp, _dn, fns in os.walk(jit_dir(pkg)):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


def server_log(container):
    return os.path.join(dstate(), "logs", container + ".log")


def make_handler(container, pkg, port, boot_ms):
    log = server_log(container)

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):                   # noqa: N802
            path = self.path.split("?")[0].rstrip("/")
            if path == "/health":
                self._send(200, {"status": "ok", "model": pkg, "fake": True})
            elif path == "/info":
                self._send(200, {"model": pkg, "boot_ms": boot_ms, "warmup_ms": 111.0, "fake": True,
                                 "device": {"dispatch": "fake", "grid": "1x1", "num_command_queues": 1, "fallback": False}})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):                  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            path = self.path.split("?")[0]
            if path == "/predict":
                self._send(200, {"timing_ms": {"total": 12.5}, "fake": True})
                append_line(log, '%s INFO:     127.0.0.1:%d - "POST /predict HTTP/1.1" 200 OK' % (iso(now()), self.client_address[1]))
            else:
                self._send(404, {"error": "not found"})

        def log_message(self, *a):
            pass
    return H


def fake_models():
    return read_json(os.path.join(root(), "packages.json"), {}) or {}


def ttserve_paths(container):
    home = guard_home()
    run = os.path.join(home, "run", "ttserve")
    return run, os.path.join(run, container + ".state"), os.path.join(run, container + ".stop"), os.path.join(home, "logs")


def ttserve_main(argv):
    ledger("ttserve", argv, {"env": dict((k, os.environ.get(k)) for k in ("TTSERVE_DEVICE_ID", "TTSERVE_PORT", "TTAW_CHIP_LOCK", "TTAW_HOME"))})
    guard_home()
    if not argv:
        die(2, "usage: ttserve.sh start|smoke|stop|status MODEL PROFILE")
    verb = argv[0]
    if verb == "__holder":
        return holder_main(argv[1:])
    if verb not in ("start", "smoke", "stop", "status"):
        die(99, "the fake ttserve answers start, smoke, stop and status only (got %r)" % verb)
    if len(argv) < 3:
        die(2, "usage: ttserve.sh %s MODEL PROFILE" % verb)
    pkg, prof = argv[1], argv[2]
    if pkg not in fake_models():
        die(98, "the fake ttserve refuses the model %r: not in its allow-list %s" % (pkg, sorted(fake_models())))
    try:
        port = int(os.environ.get("TTSERVE_PORT", ""))
    except ValueError:
        die(2, "TTSERVE_PORT is not set")
    if port == 20000:
        die(97, "the fake ttserve refuses port 20000: a real server may answer there")
    container = "tt-model-%s-%s" % (pkg, prof)
    rest = argv[3:]
    if verb == "start":
        return cmd_start(container, pkg, prof, port, rest)
    if verb == "smoke":
        return cmd_smoke(container, pkg, prof, port, rest)
    if verb == "stop":
        return cmd_stop(container, pkg, prof, port, rest)
    return cmd_status(container, pkg, prof, port, rest)


def say(text):
    sys.stdout.write("[ttserve] %s\n" % text)
    sys.stdout.flush()


def cmd_start(container, pkg, prof, port, rest):
    wait_s, net = 0.0, ""
    i = 0
    while i < len(rest):
        if rest[i] == "--wait":
            wait_s = 1500.0
            if i + 1 < len(rest) and rest[i + 1].isdigit():
                wait_s = float(rest[i + 1])
                i += 1
        elif rest[i] == "--attach-net":
            net = rest[i + 1] if i + 1 < len(rest) else ""
            i += 1
        else:
            die(1, "unknown option %s" % rest[i])
        i += 1
    run, state_path, flag, logs = ttserve_paths(container)
    mode = seq_next("START") or "ok"
    os.makedirs(run, exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    st = st_read(state_path)
    if pid_alive(st.get("holder_pid")) and st.get("phase") in ("waiting_lock", "preflight", "spawned", "serving", "ready", "stopping"):
        say("ERROR: a lock-holder for %s is already running (pid %s, phase %s)" % (container, st.get("holder_pid"), st.get("phase")))
        return 1
    others = [r["name"] for r in clist() if r["name"].startswith("tt-model-") and r.get("running") and r["name"] != container]
    if others:
        say("ERROR: pre-flight failed: another tt-model container runs (%s): nothing was started and the lock was not taken" % " ".join(others))
        return 1
    log_path = os.path.join(logs, "ttserve_%s_%s.log" % (container, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
    jb = jit_bytes(pkg)
    say("pre-flight for %s (profile %s, container %s)" % (pkg, prof, container))
    say("JIT cache %s: %d bytes -> this will be a %s boot" % (jit_dir(pkg), jb, "WARM" if jb >= 65536 else "COLD"))
    try:
        os.unlink(flag)
    except OSError:
        pass
    t_spawn = now()
    state = {"model": pkg, "name": pkg, "profile": prof, "container": container, "image": "tt-model/%s:fake" % pkg, "port": str(port),
             "device": os.environ.get("TTSERVE_DEVICE_ID", "0"), "log": log_path, "cache_dir": jit_dir(pkg), "jit_bytes_at_start_call": str(jb),
             "t_spawn": "%.9f" % t_spawn, "attach_net": net, "t_spawn_iso": iso(t_spawn, False), "phase": "spawned",
             "loadavg_at_start": "0.50 0.50 0.50", "fake": "1", "fake_mode": mode}
    unclean = (os.environ.get("FAKE_UNCLEAN_CONTAINERS") or "").split()
    if container in unclean or os.environ.get("FAKE_START_HUNG"):
        state["fake_stop_mode"] = "unclean"
    if os.environ.get("FAKE_START_HUNG"):
        state["fake_hung"] = "1"
    st_write(state_path, state)
    if mode in ("fail", "pin"):
        with open(log_path, "a") as fh:
            fh.write("[holder] FAILED: %s\n" % ("tt-model: could only pin 7 of 14 pages of host memory" if mode == "pin" else "fake boot failure"))
        st_set(state_path, phase="failed", message="fake boot failure", t_exit=now())
        say("phase=failed: fake boot failure")
        say("ERROR: the server start failed")
        return 1
    holder_log = open(log_path, "ab")
    me = os.path.abspath(sys.argv[0])
    proc = subprocess.Popen([sys.executable, me, "__holder", container, pkg, prof, str(port), mode, net], stdin=subprocess.DEVNULL,
                            stdout=holder_log, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True, env=dict(os.environ))
    holder_log.close()
    del proc
    for _ in range(100):
        if st_read(state_path).get("holder_pid"):
            break
        time.sleep(0.05)
    say("lock-holder pid %s detached (setsid); log: %s" % (st_read(state_path).get("holder_pid"), log_path))
    if wait_s <= 0:
        return 0
    limit = wait_s
    if mode in ("queue", "slow", "slow_fail", "slow_timeout"):
        limit = min(wait_s, fenv("FAKE_START_RETURN_AFTER_S", 1.0))
    elif mode == "boot_timeout":
        limit = min(wait_s, 1.0 + fenv("FAKE_START_SLEEP", 0.6))
    t0 = now()
    hung = bool(state.get("fake_hung"))
    while True:
        st = st_read(state_path)
        ph = st.get("phase")
        hs = hung or http_ok(port)
        if ph == "ready" and hs:
            el = now() - t_spawn
            say("READY: phase=%s /health=ok, %.1f s after the start call" % (ph, el))
            for line in boot_summary(st):
                print(line)
            if net:
                say("in-network URL (docker network %s): http://%s:%d" % (net, container, port))
            if mode == "attach4":
                sys.stderr.write("[ttserve] ERROR: the server is READY but docker network attach to '%s' FAILED: fake attach failure (server left "
                                 "running; fix: docker network connect %s %s)\n" % (net, net, container))
                return 4
            return 0
        if ph in ("failed", "exited", "aborted"):
            say("phase=%s: %s" % (ph, st.get("message", "")))
            return 1
        if ph == "boot_timeout":
            say("gave up WAITING after %d s (phase=%s /health=down); nothing was stopped: the boot continues under the lock" % (int(now() - t0), ph))
            return 2
        if now() - t0 >= limit:
            if ph in ("waiting_lock", "preflight") and cload(container) is None:
                # queued: nothing was started. The real script CANCELS the queued start (SIGTERM to the holder) so that it cannot take the
                # chip later; the holder's trap ends it in phase aborted.
                say("gave up WAITING after %d s (phase=%s, lock: held by another process): CANCELLING the queued start so it cannot take the chip "
                    "later (SIGTERM to holder pid %s)" % (int(now() - t0), ph, st.get("holder_pid") or "?"))
                write_atomic(flag, json.dumps({"stop": True, "sleep": 0.0, "cancel_queued": True}))
                end = now() + 10
                while now() < end and (pid_alive(st.get("holder_pid")) and st_read(state_path).get("phase") not in ("aborted", "exited", "failed")):
                    time.sleep(0.05)
                say("holder gone (phase %s); nothing was started, the chip was never opened: re-run 'start' when the chip is free"
                    % st_read(state_path).get("phase"))
                return 2
            say("gave up WAITING after %d s (phase=%s /health=down); nothing was stopped: the boot continues under the lock" % (int(now() - t0), ph))
            return 2
        time.sleep(0.15)


def d(b, a):
    try:
        return "%.1f" % (float(b) - float(a))
    except (TypeError, ValueError):
        return "?"


def boot_summary(st):
    s, l, p, e = st.get("t_spawn"), st.get("t_lock"), st.get("t_serve_start"), st.get("t_serve_end")
    c, r = st.get("t_container_started"), st.get("t_startup_complete")
    out = []
    if s and l:
        out.append("  lock wait (spawn -> lock held)         : %s s" % d(l, s))
    if l and p:
        out.append("  in-lock pre-flight                     : %s s" % d(p, l))
    if p and e:
        out.append("  tt-model serve (prefetch+run+ready)    : %s s" % d(e, p))
    if p and c:
        out.append("  serve start -> container started       : %s s  (HF weight prefetch, docker run)" % d(c, p))
    if c and r:
        out.append("  container started -> 'startup complete': %s s  (JIT + weights + traces)" % d(r, c))
    if s and e:
        out.append("  start call -> serve returned (READY)   : %s s" % d(e, s))
    out.append("  /info boot_ms / warmup_ms              : 800.0 / 111.0")
    out.append("  JIT cache %s: %d bytes at serve start -> %d bytes at ready" % (st.get("cache_dir"), int(st.get("jit_bytes_start") or 0),
                                                                              int(st.get("jit_bytes_ready") or 0)))
    out.append("  host loadavg at start call: 0.50 0.50 0.50")
    return out


def wait_or_stop(flag, seconds):
    # a sleep that ends early when the stop flag appears; True = stop requested
    end = now() + seconds * scale()
    while now() < end:
        if os.path.exists(flag):
            return True
        time.sleep(0.05)
    return os.path.exists(flag)


def holder_main(args):
    container, pkg, prof, port_s, mode, net = args[:6]
    port = int(port_s)
    run, state_path, flag, logs = ttserve_paths(container)
    st_set(state_path, holder_pid=os.getpid(), phase="waiting_lock", t_holder=now())
    max_s = fenv("FAKE_HOLDER_MAX_S", 900.0)
    t_begin = now()
    lock_wait = fenv("FAKE_LOCK_WAIT_S", 0.0) if mode in ("lockwait", "queue") else 0.0
    if wait_or_stop(flag, lock_wait):                      # the start call cancelled this queued holder (or `stop` was run): phase aborted
        st_set(state_path, phase="aborted", t_exit=now())
        return 0
    st_set(state_path, t_lock=now(), phase="preflight")
    nap(0.05)
    st = st_set(state_path, t_serve_start=now(), phase="serving", started_container=container, jit_bytes_start=jit_bytes(pkg))
    t_cont = now()
    slow = mode in ("slow", "slow_fail", "slow_timeout")
    if wait_or_stop(flag, fenv("FAKE_SLOW_BOOT_S", 7.0) if slow else fenv("FAKE_START_SLEEP", 0.6)):
        st_set(state_path, phase="aborted", t_exit=now())
        return 0
    if mode == "slow_fail":
        st_set(state_path, phase="failed", message="fake: the boot that outlived the wait failed under the lock", t_exit=now())
        return 0
    if jit_bytes(pkg) < 65536:                      # a COLD boot fills the JIT cache
        for i in range(4):
            p = os.path.join(jit_dir(pkg), "tt-metal-cache", "kernels", "k%d" % i, "h", "k.elf")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(b"E" * 20000)
    attach_ok = bool(net) and mode != "attach4"
    dev = st.get("device", "0")
    rec = new_container(container, "tt-model/%s:fake" % pkg, "server", env=["TT_METAL_VISIBLE_DEVICES=0", "TTSERVE_FAKE=1"],
                        devices=["/dev/tenstorrent/%s" % dev], networks=[net] if attach_ok else [],
                        labels={"org.tenstorrent.tt-model.devices": dev}, procs=[[os.getpid(), "tt-model serve --fake %s" % pkg]],
                        log=server_log(container))
    csave(rec)
    append_line(server_log(container), "%s INFO:     Started server process [%d]" % (iso(now()), os.getpid()))
    hung = bool(st.get("fake_hung"))
    server = None
    if mode in ("boot_timeout", "slow_timeout"):
        st_set(state_path, phase="boot_timeout", message="fake: ready watch ended; container still running", port_bind="127.0.0.1")
    else:
        if not hung:
            try:
                server = http.server.ThreadingHTTPServer(("127.0.0.1", port), make_handler(container, pkg, port, 800.0))
            except OSError as exc:
                cremove(container)
                st_set(state_path, phase="failed", message="fake: cannot bind port %d: %s" % (port, exc), t_exit=now())
                return 0
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
        t_ready = now()
        append_line(server_log(container), "%s INFO:     Application startup complete." % iso(t_ready))
        if hung:
            for k in range(3):
                append_line(server_log(container), '%s INFO:     127.0.0.1:5000%d - "POST /predict HTTP/1.1" 200 OK' % (iso(now() - 3600 + k), k))
        st_set(state_path, phase="ready", port_bind="127.0.0.1", t_container_started=t_cont, t_startup_complete=t_ready,
               jit_bytes_ready=jit_bytes(pkg), t_serve_end=now(), message="")
    while not os.path.exists(flag) and now() - t_begin < max_s:
        time.sleep(0.05)
    st = st_read(state_path)
    st_set(state_path, phase="stopping", phase_before_stop="ready")
    unclean = st.get("fake_stop_mode") == "unclean"
    req = read_json(flag, {}) or {}
    nap(float(req.get("sleep", fenv("FAKE_STOP_SLEEP", 0.4))) + (fenv("FAKE_UNCLEAN_EXTRA_S", 0.6) if unclean else 0.0))
    if server is not None:
        server.shutdown()
        server.server_close()
    if os.environ.get("FAKE_KEEP_ON_STOP"):
        st_set(state_path, phase="exited", exit_code="0", t_exit=now())          # the holder ends, the container record stays Up
        return 0
    cremove(container)
    st_set(state_path, phase="exited", exit_code="137" if unclean else "0", t_exit=now())
    return 0


def cmd_smoke(container, pkg, prof, port, rest):
    n = 1
    if "-n" in rest:
        n = int(rest[rest.index("-n") + 1])
    run, state_path, flag, logs = ttserve_paths(container)
    rec = cload(container)
    if not rec or not rec.get("running"):
        say("ERROR: %s is not running (ttserve.sh start %s --wait)" % (container, pkg))
        return 1
    if not http_ok(port):
        say("ERROR: /health is not ok")
        return 1
    nap(fenv("FAKE_SMOKE_SLEEP", 0.3))
    http_post(port, "/predict")
    rtts = [http_post(port, "/predict") for _ in range(n)]
    rtts = [r for r in rtts if r is not None] or [0.0]
    mean = sum(rtts) / len(rtts)
    bench = {"n": n, "loadavg_before": [0.5, 0.5, 0.5], "loadavg_after": [0.5, 0.5, 0.5], "cpu_count": 32,
             "rtt_ms": {"mean": mean, "p50": sorted(rtts)[len(rtts) // 2], "p95": max(rtts), "min": min(rtts), "max": max(rtts)},
             "timing_ms": {}, "url": "http://127.0.0.1:%d" % port, "fake": True}
    write_atomic(os.path.join(run, container + ".bench.json"), json.dumps(bench, indent=1))
    write_atomic(os.path.join(run, container + ".smoke.json"), json.dumps({"fake": True, "ok": True}))
    text = "smoke test (fake): %s answered %d request(s), rtt mean %.2f ms\n" % (container, n, mean)
    write_atomic(os.path.join(run, container + ".smoke.txt"), text)
    sys.stdout.write(text)
    say("package smoke test: fake")
    say("records: %s" % os.path.join(run, container + ".bench.json"))
    return int(fenv("FAKE_SMOKE_RC", 0))


def cmd_status(container, pkg, prof, port, rest):
    run, state_path, flag, logs = ttserve_paths(container)
    st = st_read(state_path)
    rec = cload(container)
    pid = st.get("holder_pid")
    alive = pid_alive(pid)
    print("container:  %s" % ("running" if rec and rec.get("running") else "gone"))
    print("lock:       holder pid=%s alive=%s phase=%s" % (pid or "none", "yes" if alive else "no", st.get("phase", "none")))
    orphan = bool(rec and rec.get("running") and not alive)
    if orphan:
        print("!!!         ORPHAN: the lock-holder is gone but the server runs")
        print("!!!         Recover: ttserve.sh stop %s" % pkg)
        return 3
    return 0


def cmd_stop(container, pkg, prof, port, rest):
    run, state_path, flag, logs = ttserve_paths(container)
    st = st_read(state_path)
    rec = cload(container)
    pid = st.get("holder_pid")
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    slog = os.path.join(logs, "ttserve_%s_stop_%s.log" % (container, ts))
    os.makedirs(logs, exist_ok=True)
    t0 = now()
    say("stop %s: container=%s holder pid=%s alive=%s phase=%s" % (container, "running" if rec and rec.get("running") else "gone",
                                                                    pid or "none", "yes" if pid_alive(pid) else "no", st.get("phase", "none")))
    unclean = st.get("fake_stop_mode") == "unclean"
    lines = []
    entry = seq_next("STOP_SLEEP")
    try:
        sleep_s = float(entry) if entry else fenv("FAKE_STOP_SLEEP", 0.4)
    except ValueError:
        sleep_s = fenv("FAKE_STOP_SLEEP", 0.4)
    pc = seq_next("STOP_POSTCHECK_FAIL")
    post_fail = bool(os.environ.get("FAKE_STOP_POSTCHECK_FAIL")) or (pc not in (None, "", "0", "ok"))
    if pid_alive(pid) or (rec and rec.get("running")):
        write_atomic(flag, json.dumps({"stop": True, "sleep": sleep_s}))
        say("tt-model stop %s --profile %s  (SIGTERM, 120 s grace; log %s)" % (pkg, prof, slog))
        ts0 = now()
        end = now() + 60
        while now() < end and cload(container) is not None and (pid_alive(pid) or st_read(state_path).get("phase") not in ("exited", "aborted", "failed")):
            time.sleep(0.05)
        if unclean:
            lines += ["tt-model: the server did not exit within 120 s: killed", "tt-model: mesh reset requested after the kill"]
        else:
            lines += ["tt-model: clean shutdown"]
        write_atomic(slog, "\n".join(lines) + "\n")
        for line in lines:
            print(line)
        say("tt-model stop took %.1f s" % (now() - ts0))
        if unclean:
            say("WARNING: the stop was NOT clean (tt-model killed the server and/or reset the mesh): see %s" % slog)
        else:
            say("clean shutdown: SIGTERM honoured, no kill, no chip reset by tt-model")
        end = now() + 30
        while now() < end and pid_alive(pid) and st_read(state_path).get("phase") not in ("exited", "aborted", "failed"):
            time.sleep(0.05)
    else:
        say("no container named %s" % container)
        write_atomic(slog, "no container\n")
    after = st_read(state_path)
    say("total stop time %.1f s; holder phase %s, exit code '%s'" % (now() - t0, after.get("phase"), after.get("exit_code", "")))
    st_set(state_path, stop_log=slog)
    fails = 0
    say("post-stop verification")
    if cload(container) is None:
        print("  [ ok ] container    %s removed" % container)
    else:
        print("  [FAIL] container    %s is still there" % container)
        fails += 1
    print("  [ ok ] containers   no ttaw-* container left (tt-model-* containers other than %s are not this script's and are ignored)" % container)
    if post_fail:
        print("  [FAIL] flock        %s is still held" % os.environ.get("TTAW_CHIP_LOCK"))
        fails += 1
    else:
        print("  [ ok ] flock        %s acquired and released: free" % os.environ.get("TTAW_CHIP_LOCK"))
    return fails


# ---------------------------------------------------------------------------------------------------- node scripts
def parse_flags(argv):
    pos, flags, i = [], {}, 0
    valued = ("--backend", "--tt-url", "--param-file", "--label", "--out", "--rate", "--stack", "--profile", "--name", "--route", "--wait",
              "--drive-timeout", "--tt-timeout-ms", "--src", "--dst", "--server-url", "--timeout-ms", "--image-format", "--jpeg-quality",
              "--score-thre", "--ref-time-source", "--traffic", "--ped-speed")
    while i < len(argv):
        a = argv[i]
        if a in valued and i + 1 < len(argv):
            flags[a] = argv[i + 1]
            i += 1
        elif a.startswith("--"):
            flags[a] = True
        else:
            pos.append(a)
        i += 1
    return pos, flags


def loopback(url):
    m = re.match(r"^https?://[^:/]+:(\d+)", url or "")
    return int(m.group(1)) if m else None


def hits(port, n):
    if port is None:
        return
    for _ in range(n):
        http_post(port, "/predict")
        nap(0.03)


def node_container(kind, flags, gpu):
    name = flags.get("--name") if kind == "planner" else NODE_C.get(kind, "ttaw-p3-replay")
    env = ["CUDA_VISIBLE_DEVICES="] if not gpu else ["CUDA_VISIBLE_DEVICES=0", "NVIDIA_VISIBLE_DEVICES=all"]
    rec = new_container(name, "ttaw-autoware:humble-2.0.0-dp", "node", env=env, devices=["/dev/nvidia0"] if gpu else [],
                        device_requests=[{"Driver": "nvidia", "Count": -1}] if gpu else [], networks=["ttaw"],
                        procs=[[40001, "python3 fake-node %s" % kind], [40002, "ros2 launch fake"]])
    return rec


def p_line(kind, text, inside=False):
    sys.stdout.write("[%s%s %s] %s\n" % (kind, "_inside" if inside else "", tod(), text))
    sys.stdout.flush()


def provenance_text(gpu, extra=""):
    return ("run provenance (fake)\n" + ("gpu: nvidia\nnvidia device nodes in container: ['/dev/nvidia0']\nCUDA_VISIBLE_DEVICES in container: [0]\n"
                                         if gpu else "gpu: none\nnvidia device nodes in container: []\nCUDA_VISIBLE_DEVICES in container: []\n") + extra)


def cdr_stamped(sec, nsec, value=None):
    body = b"\x00\x01\x00\x00" + struct.pack("<iI", sec, nsec)
    return body + (struct.pack("<d", value) if value is not None else b"\x00" * 8)


def write_db3(path, topics, rows):
    if os.path.exists(path):
        os.unlink(path)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL, serialization_format TEXT NOT NULL, "
                 "offered_qos_profiles TEXT NOT NULL)")
    conn.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, timestamp INTEGER NOT NULL, data BLOB NOT NULL)")
    for i, (name, typ) in enumerate(topics, 1):
        conn.execute("INSERT INTO topics VALUES (?,?,?,?,?)", (i, name, typ, "cdr", ""))
    for topic_idx, ts_ns, data in rows:
        conn.execute("INSERT INTO messages(topic_id, timestamp, data) VALUES (?,?,?)", (topic_idx, ts_ns, data))
    conn.commit()
    conn.close()


def replay_bag_data(kind, out, short):
    rng = random.Random(7)
    if kind == "cp":
        objects = "/perception/object_recognition/detection/centerpoint/objects"
        prefix = "/perception/object_recognition/detection/centerpoint/lidar_centerpoint/debug/"
        otype = "autoware_perception_msgs/msg/DetectedObjects"
    else:
        objects = "/perception/object_recognition/detection/rois0"
        prefix = "/tensorrt_yolox/debug/"
        otype = "tier4_perception_msgs/msg/DetectedObjectsWithFeature"
    names = ["processing_time_ms", "cyclic_time_ms", "pipeline_latency_ms", "tt/roundtrip_ms", "tt/server_total_ms"]
    topics = [(objects, otype)] + [(prefix + n, "tier4_debug_msgs/msg/Float64Stamped") for n in names]
    n = 70 if short else 80
    base = now() - 9.0
    rows, t = [], base
    for i in range(n):
        t += 0.1 + rng.uniform(-0.004, 0.006)
        ns = int(t * 1e9)
        rows.append((1, ns, cdr_stamped(1700000000 + i, 100 * i)))
        for k, name in enumerate(names):
            val = {"processing_time_ms": 22.0, "cyclic_time_ms": 100.0, "pipeline_latency_ms": 30.0, "tt/roundtrip_ms": 31.0,
                   "tt/server_total_ms": 27.0}[name] + rng.uniform(-1.0, 1.0)
            rows.append((2 + k, ns + 1000, cdr_stamped(1700000000 + i, 100 * i, val)))
    bag = os.path.join(out, "replay_bag")
    os.makedirs(bag, exist_ok=True)
    write_db3(os.path.join(bag, "replay_bag_0.db3"), topics, rows)
    return n, base


def write_bev(out, with_debug, short):
    rng = random.Random(11)
    n_out = 12 if short else 15
    base = now() - 12.0
    base_ns = 1700000000 * 10 ** 9
    bb, im, dbg = [], [], []
    for i in range(16):
        stamp = base_ns + i * 500000000
        t_img = base + i * 0.5
        for cam in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"):
            im.append({"cam": cam, "stamp_ns": stamp, "t_recv_wall": t_img + rng.uniform(0.0, 0.02)})
    for i in range(n_out):
        stamp = base_ns + i * 500000000
        t_out = base + i * 0.5 + 0.32 + rng.uniform(-0.01, 0.01)
        bb.append({"kind": "objects", "stamp_ns": stamp, "t_recv_wall": t_out, "n": 8 + (i % 3)})
        if with_debug:
            for name, val in (("encode_ms", 9.0), ("roundtrip_ms", 210.0), ("server_total_ms", 190.0), ("request_bytes", 3500000.0)):
                dbg.append({"name": name, "idx": i, "data": val + rng.uniform(-2.0, 2.0), "stamp_ns": stamp, "recv_wall": t_out})
    with open(os.path.join(out, "bboxes.jsonl"), "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in bb))
    with open(os.path.join(out, "images.jsonl"), "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in im))
    if with_debug:
        with open(os.path.join(out, "debug.jsonl"), "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in dbg))
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump({"expected": 15, "fake": True}, fh)
    with open(os.path.join(out, "verdict.json"), "w") as fh:
        json.dump({"accepted": not short, "reason": "fake", "fake": True}, fh)
    with open(os.path.join(out, "play_start_wall.txt"), "w") as fh:
        fh.write("%.6f\n" % (base - 1.0))
    return n_out


def node_main(kind, argv):
    # kind: yolox bevdet bevformer cp (replays) | planner logging (the simulators behind autoware_tt.py launch)
    ledger("node", argv, {"node": kind, "env": dict((k, os.environ.get(k)) for k in ("SIM_LOG_ROOT", "TTAW_AW_IMAGE", "DISPLAY", "CUDA_VISIBLE_DEVICES"))})
    guard_home()
    pos, flags = parse_flags(argv)
    sim = kind in ("planner", "logging")
    if flags.get("--backend") != "tt":
        die(2, "the fake node script wants --backend tt")
    url = flags.get("--tt-url") or flags.get("--server-url")
    if flags.get("--dry-run"):
        print("[dry-run] %s would run against %s (fake)" % (kind, url))
        return 0
    if not url:
        die(2, "no --tt-url")
    override = seq_next("NODE_%s" % kind.upper())
    if override and override.isdigit():
        sys.stderr.write("refused: fake %s node script exits %s as told by FAKE_NODE_%s_SEQ\n" % (kind, override, kind.upper()))
        return int(override)
    short = override == "short"
    port = loopback(url)
    if port == 20000:
        die(97, "the fake node refuses port 20000")
    if not http_ok(port, "/health", 2.0):
        sys.stderr.write("refused: no server answers %s/health\n" % url)
        return 3
    gpu = bool(os.environ.get("FAKE_NODE_GPU"))
    ckind = "cp-replay" if kind == "cp" else kind
    rec = node_container(ckind if not sim else ("planner" if kind == "planner" else "centerpoint"), flags, gpu)
    if kind == "planner" and not flags.get("--name"):
        rec["name"] = NODE_C["planner"]
    if cload(rec["name"]) is not None and cload(rec["name"]).get("running"):
        sys.stderr.write("refused: container %s exists\n" % rec["name"])
        return 3
    csave(rec)
    label = flags.get("--label") or "fake"
    sleep_total = fenv("FAKE_NODE_%s_SLEEP" % kind.upper(), fenv("FAKE_NODE_SLEEP", 1.5))
    tag = "sim" if sim else "replay_%s" % kind
    if os.environ.get("FAKE_NODE_TRAP_TERM"):
        def on_term(_signum, _frame):
            write_atomic(os.path.join(root(), "sigterm_%s.txt" % kind), "got SIGTERM at %.3f\n" % now())
            sys.exit(0)
        signal.signal(signal.SIGTERM, on_term)
    try:
        if sim:
            root_dir = os.environ.get("SIM_LOG_ROOT")
            if not root_dir:
                die(2, "no SIM_LOG_ROOT")
            out = os.path.join(root_dir, "%s_%s" % (label, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
        else:
            out = flags.get("--out")
            if not out:
                die(2, "no --out")
        os.makedirs(out, exist_ok=True)
        p_line(tag, "fake node %s starts (label %s, server %s)" % (kind, label, url))
        nap(0.1)
        if sim:
            p_line("sim", "stack ready after 16 s")
        else:
            p_line(tag, "node up after 1 s (publishers exist)", inside=True)
        with open(os.path.join(out, "provenance.txt"), "w") as fh:
            fh.write(provenance_text(gpu, "stack_start_s: 16\n" if sim else ""))
        steps = max(1, int(sleep_total / 0.3))
        for i in range(steps):
            nap(sleep_total / steps)
            hits(port, 2)
        rc = 0
        if kind == "planner":
            only = bool(os.environ.get("FAKE_NODE_DISTANCE_ONLY"))
            drive = {"success": not only, "criterion": "DISTANCE_ONLY" if only else "ARRIVED", "drive_s": 31.5, "time_to_first_motion_s": 4.2,
                     "reason": "fake", "fake": True,
                     "rate_stats": {"/planning/trajectory": {"n": 310, "period_ms_p50": 100.1, "period_ms_p95": 103.9, "period_ms_p99": 108.2,
                                                             "period_ms_max": 131.0, "n_over_110ms": 3, "wall_hz": 9.97}},
                     "timing_stats": {"/planning/generator/diffusion_planner/diffusion_planner_node/debug/inference_time_ms":
                                      {"n": 310, "min": 55.0, "median": 61.0, "mean": 61.5, "p95": 66.0, "max": 80.0},
                                      "/planning/generator/diffusion_planner/diffusion_planner_node/debug/processing_time_ms":
                                      {"n": 310, "min": 60.0, "median": 66.0, "mean": 66.5, "p95": 71.0, "max": 90.0}}}
            with open(os.path.join(out, "drive.json"), "w") as fh:
                json.dump(drive, fh)
            rc = 1 if only else 0
        elif kind == "logging":
            mon = {"fake": True, "rate_stats": {"/perception/object_recognition/detection/centerpoint/objects":
                                                {"n": 590, "period_wall_ms_p50": 100.2, "period_wall_ms_p95": 120.0, "period_wall_ms_max": 340.0,
                                                 "wall_hz": 9.9}},
                   "object_stats": {"/perception/object_recognition/detection/centerpoint/objects": {"non_empty_frac": 0.97, "median": 12}},
                   "timing_stats": dict(("/perception/object_recognition/detection/centerpoint/lidar_centerpoint/debug/" + k,
                                         {"n": 590, "min": v * 0.9, "median": v, "mean": v, "p95": v * 1.2, "max": v * 1.6})
                                        for k, v in (("processing_time_ms", 40.0), ("cyclic_time_ms", 100.0), ("tt/roundtrip_ms", 45.0),
                                                     ("tt/server_total_ms", 38.0))),
                   "init_gnss": True}
            with open(os.path.join(out, "monitor.json"), "w") as fh:
                json.dump(mon, fh)
            with open(os.path.join(out, "verdict.txt"), "w") as fh:
                fh.write("CENTERPOINT_DETECTIONS OK (fake)\n")
            with open(os.path.join(out, "run_meta.json"), "w") as fh:
                json.dump({"healthy": True, "attempts": 1, "fake": True}, fh)
        elif kind in ("yolox", "cp"):
            n, base = replay_bag_data(kind, out, short)
            with open(os.path.join(out, "play_start_utc.txt"), "w") as fh:
                fh.write(iso(base - 1.0, False) + "\n")
            with open(os.path.join(out, "replay_meta.json"), "w") as fh:
                json.dump({"frames_in": 80, "objects_out": n, "clouds_in": 80, "detection_lists_out": n, "play_exit_code": 0,
                           "node_log_counts": {}, "fake": True}, fh)
            with open(os.path.join(out, "replay_%s_inside.log" % kind), "w") as fh:
                fh.write("[replay_%s_inside %s] node up after 1 s (publishers exist)\n[replay_%s_inside %s] play exit code 0\n"
                         % (kind, tod(), kind, tod()))
        else:
            write_bev(out, kind == "bevformer", short)
            with open(os.path.join(out, "replay_meta.json"), "w") as fh:
                json.dump({"play_exit_code": 0, "node_log_counts": {}, "fake": True}, fh)
            with open(os.path.join(out, "replay_%s_inside.log" % kind), "w") as fh:
                fh.write("[replay_%s_inside %s] node up after 1 s\n[replay_%s_inside %s] play exit code 0\n" % (kind, tod(), kind, tod()))
        if sim:
            p_line("sim", "stopping the Autoware stack (SIGINT, up to 40 s)")
        else:
            p_line(tag, "play exit code 0", inside=True)
        nap(0.1)
        return rc
    finally:
        if not os.environ.get("FAKE_NODE_LEAVE_CONTAINER"):
            cremove(rec["name"])


def param_main(kind, argv):
    ledger("param_maker", argv, {"maker": kind})
    guard_home()
    pos, flags = parse_flags(argv)
    if flags.get("--backend") != "tt":
        die(2, "--backend tt")
    dst = flags.get("--dst")
    if not dst:
        die(2, "--dst")
    if kind == "bevformer" and not flags.get("--timeout-ms"):
        die(2, "--timeout-ms is required with --backend tt")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    lines = ["# fake parameter file (ttaw_p5_testkit)", "/**:", "  ros__parameters:", "    backend: tt", "    tt:"]
    if flags.get("--server-url"):
        lines.append("      server_url: %s" % flags["--server-url"])
    if flags.get("--timeout-ms"):
        lines.append("      request_timeout_ms: %s" % flags["--timeout-ms"])
    if flags.get("--image-format"):
        lines.append("      image_format: %s" % flags["--image-format"])
    if flags.get("--jpeg-quality"):
        lines.append("      jpeg_quality: %s" % flags["--jpeg-quality"])
    if flags.get("--score-thre"):
        lines += ["    post_process_params:", "      score_thre: %s" % flags["--score-thre"]]
    if flags.get("--ref-time-source"):
        lines.append("    ref_time_source: %s" % flags["--ref-time-source"])
    with open(dst, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("make_tt_%s_param (fake): wrote %s" % (kind, dst))
    return 0


def rviz_main(argv):
    ledger("rviz", argv, {"env": dict((k, os.environ.get(k)) for k in ("DISPLAY", "XAUTHORITY", "TTAW_CHIP_LOCK", "TTAW_HOME"))})
    guard_home()
    pos, flags = parse_flags(argv)
    if flags.get("--backend") != "tt":
        die(2, "--backend tt")
    traffic = flags.get("--traffic", "10")
    ped = flags.get("--ped-speed", "1.2")
    for var in ("DISPLAY", "XAUTHORITY", "TTAW_CHIP_LOCK"):
        if not os.environ.get(var):
            die(2, "%s is not set" % var)
    print("[rviz_sim fake] recreating %s (traffic %s, ped speed %s)" % ("ttaw-aw-viz", traffic, ped))
    rc = os.environ.get("FAKE_RVIZ_RC")
    nap(0.3)
    port = int(os.environ.get("FAKE_PORT", "0"))
    if not os.environ.get("FAKE_RVIZ_NO_PLANNER") and not http_ok(port):
        ttserve = os.environ.get("AUTOWARE_TT_TTSERVE")
        env = dict(os.environ, TTSERVE_DEVICE_ID="0", TTSERVE_PORT=str(port))
        print("[rviz_sim fake] planner /health is not ok: starting the planner server through ttserve")
        sys.stdout.flush()
        p = subprocess.run([ttserve, "start", "diffusion-planner-p150", "default", "--wait", "120", "--attach-net", "ttaw"], env=env,
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        print(p.stdout)
        if p.returncode not in (0, 4):
            print("[rviz_sim fake] the planner start failed (rc %s)" % p.returncode)
    procs = [[7001, "/opt/ros/humble/lib/rviz2/rviz2 -d fake.rviz"], [7002, "python3 /scripts/autoware/snap_initialpose.py"],
             [7003, "python3 /scripts/autoware/rviz_assist.py --traffic %s --ped-speed %s" % (traffic, ped)],
             [7004, "/opt/autoware/lib/autoware_diffusion_planner/autoware_diffusion_planner_node --ros-args"]]
    if os.environ.get("FAKE_RVIZ_NO_PROCS"):
        procs = [procs[3]]
    rec = new_container("ttaw-aw-viz", "ttaw-autoware:humble-2.0.0-dp", "viz", env=["DISPLAY=" + os.environ["DISPLAY"], "XAUTHORITY=" + os.environ["XAUTHORITY"]],
                        networks=["ttaw"], procs=procs)
    csave(rec)
    print("[rviz_sim fake] viz container is up")
    return int(rc) if rc else 0


# ---------------------------------------------------------------------------------------------------- entry points of the wrappers
def main(which, argv):
    if which == "docker":
        return docker_main(argv)
    if which == "ttserve":
        return ttserve_main(argv)
    if which == "nvidia":
        return nvidia_main(argv)
    if which == "rviz":
        return rviz_main(argv)
    if which.startswith("node:"):
        return node_main(which.split(":", 1)[1], argv)
    if which.startswith("param:"):
        return param_main(which.split(":", 1)[1], argv)
    die(2, "unknown fake %s" % which)
'''

WRAPPER = '#!%s\nimport os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport ttaw_fakelib\nsys.exit(ttaw_fakelib.main(%r, sys.argv[1:]))\n'


# =====================================================================================================================
# the temporary world of one scenario
# =====================================================================================================================
_STATE = {"tmp": None, "kits": []}
STUB_HEADER = "#!%s\n" % PY


def tmp_root():
    """The one temporary directory of this process (created on first use, removed at exit unless TTAW_P5_KEEP_TMP is set)."""
    if _STATE["tmp"] is None:
        _STATE["tmp"] = tempfile.mkdtemp(prefix="ttaw-p5-test-")
        atexit.register(cleanup_all)
    return _STATE["tmp"]


def cleanup_all():
    for kit in list(_STATE["kits"]):
        try:
            kit.close()
        except Exception:                     # noqa: BLE001
            pass
    if _STATE["tmp"] and not os.environ.get("TTAW_P5_KEEP_TMP"):
        shutil.rmtree(_STATE["tmp"], ignore_errors=True)


def read(path, mode="r"):
    with open(path, mode) as fh:
        return fh.read()


def write(path, data, mode=0o644):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "wb" if isinstance(data, bytes) else "w") as fh:
        fh.write(data)
    os.chmod(path, mode)
    return path


def jlines(path):
    out = []
    try:
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return out


def jload(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_PORTS = set()
_PORT_LOCK = threading.Lock()


def free_port():
    """A loopback port nothing listens on (bound and released right away); never 20000, never one this process handed out before."""
    with _PORT_LOCK:
        for _ in range(200):
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()
            if port != 20000 and port not in _PORTS:
                _PORTS.add(port)
                return port
    raise RuntimeError("no free port")


class Res(object):
    def __init__(self, rc, out, err):
        self.rc, self.out, self.err = rc, out, err
        self.text = out + err

    def __repr__(self):
        return "rc=%s\n--- stdout\n%s--- stderr\n%s" % (self.rc, self.out[-6000:], self.err[-3000:])


class Counter(object):
    """The PASS / FAIL / SKIP counter of one suite (each suite owns one)."""

    def __init__(self, name):
        self.name = name
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.failures = []

    def check(self, cond, what, detail=""):
        if cond:
            self.passed += 1
            print("PASS %s" % what)
        else:
            self.failed += 1
            self.failures.append(what)
            print("FAIL %s" % what)
            for line in str(detail).splitlines()[:18]:
                print("     %s" % line)
        sys.stdout.flush()
        return bool(cond)

    def skip(self, what, reason):
        self.skipped += 1
        print("SKIP %s: %s" % (what, reason))
        sys.stdout.flush()

    def section(self, fn):
        import traceback
        print("--- %s" % fn.__name__.replace("sec_", "").replace("_", " "))
        sys.stdout.flush()
        t0 = time.time()
        try:
            fn()
        except Exception:                     # noqa: BLE001
            self.failed += 1
            self.failures.append(fn.__name__ + " raised")
            print("FAIL %s raised an exception" % fn.__name__)
            for line in traceback.format_exc().splitlines()[-16:]:
                print("     %s" % line)
        print("    (%s took %.0f s)" % (fn.__name__, time.time() - t0))

    def summary(self):
        total = self.passed + self.failed
        if self.failed:
            print("%s: %d checks, %d FAILED (%d skipped): %s" % (self.name, total, self.failed, self.skipped, "; ".join(self.failures[:12])))
            return 1
        print("%s: %d checks passed (%d skipped)" % (self.name, self.passed, self.skipped))
        return 0


def run_parallel(jobs, workers=4):
    """Run the callables of `jobs` (a dict name -> callable) in worker threads; returns {name: result or the exception}."""
    results = {}
    lock = threading.Lock()
    queue = list(jobs.items())

    def work():
        while True:
            with lock:
                if not queue:
                    return
                name, fn = queue.pop(0)
            try:
                res = fn()
            except Exception as exc:          # noqa: BLE001
                res = exc
            with lock:
                results[name] = res
    threads = [threading.Thread(target=work) for _ in range(max(1, min(workers, len(jobs))))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


# ---------------------------------------------------------------------------------------------------- caches (like Phase 4)
def build_cache(kit, name, jit=False):
    """installed.json entry, pulled manifest, HF snapshot (and, with jit, a warm JIT cache) of one model under the kit's temp dirs."""
    m = kit.cfg.find(name)
    image_id = "sha256:" + hashlib.sha256(m.package.encode()).hexdigest()
    inst_path = os.path.join(kit.ttm, "installed.json")
    inst = jload(inst_path, {}) or {}
    manifest = os.path.join(kit.ttm, "pulled", m.repo.replace("/", "__"), "tt_kernel_manifest.json")
    inst[m.repo] = {"repo_id": m.repo, "container": True, "image": m.image, "revision": m.revision, "manifest": manifest,
                    "image_loaded_id": image_id, "profile": m.serve_profile, "profiles": list(m.profiles)}
    write(inst_path, json.dumps(inst))
    write(manifest, json.dumps({"schema_version": 1, "name": m.package, "weights": {
        "repo_id": m.weights_repo, "revision": m.weights_revision, "allow_patterns": ["data/*"], "ignore_patterns": None,
        "repo_type": "model"}, "auxiliary_weights": []}))
    data = ("weights of %s" % name).encode() * 20
    blob_name = hashlib.sha256(data).hexdigest()
    repo_dir = os.path.join(kit.hf, "models--" + m.weights_repo.replace("/", "--"))
    write(os.path.join(repo_dir, "blobs", blob_name), data)
    link = os.path.join(repo_dir, "snapshots", m.weights_revision, "data", "w.bin")
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not os.path.lexists(link):
        os.symlink(os.path.relpath(os.path.join(repo_dir, "blobs", blob_name), os.path.dirname(link)), link)
    if jit:
        for i in range(4):
            write(os.path.join(kit.ttm, m.package, "cache", "tt-metal-cache", "kernels", "k%d" % i, "h", "k.elf"), b"E" * 20000)
    return image_id


class Kit(object):
    """One temporary world: directories, stubs, an optional simulated owner stack, and the call helpers.

    repo=None runs the real repository (read-only: nothing is written there); repo=PATH runs a COPY of the code (copy_repo), which the
    mutation and drift scenarios edit."""

    def __init__(self, tag, repo=None, owner=True, hung=False, viz=True, cache=True, data=False, traffic="7", ped="1.5", port=None,
                 derived=False, owner_env=None):
        self.tag = tag
        self.derived = derived
        self.repo = repo or REPO
        self.root = os.path.join(tmp_root(), tag)
        self.home = os.path.join(self.root, "home")
        self.ttaw = os.path.join(self.root, "ttaw")
        self.ttm = os.path.join(self.root, "ttm")
        self.stamps = os.path.join(self.root, "stamps")
        self.hf = os.path.join(self.root, "hf")
        self.awdata = os.path.join(self.root, "awdata")
        self.stubs = os.path.join(self.root, "stubs")
        self.nodes = os.path.join(self.root, "nodes")
        self.dstate = os.path.join(self.root, "dstate")
        self.fake_root = os.path.join(self.root, "fake")
        self.outs = os.path.join(self.root, "out")
        self.lock = os.path.join(self.root, "locks", "chip.lock")
        self.port = port or free_port()
        self.traffic, self.ped = traffic, ped
        self.procs = []
        for d in (self.home, self.ttaw, self.ttm, self.stamps, self.hf, self.awdata, self.stubs, self.nodes, self.fake_root, self.outs,
                  os.path.join(self.dstate, "containers"), os.path.join(self.dstate, "logs"), os.path.dirname(self.lock)):
            os.makedirs(d, exist_ok=True)
        write(self.lock, "")
        _STATE["kits"].append(self)
        sys.path.insert(0, HERE)
        import ttaw_config
        self.cfg = ttaw_config.load(None, "machine1", [], environ={"HOME": self.home, "TTAW_HOME": self.ttaw, "TTAW_TTM_CACHE_ROOT": self.ttm,
                                                                    "TTAW_CHIP_LOCK": self.lock})
        self.install_stubs()
        self.install_images()
        if cache:
            for name in MODELS:
                build_cache(self, name)
        if data:
            self.install_data()
        if owner:
            self.owner_start(hung=hung, viz=viz, env=owner_env)

    # ------------------------------------------------------------------ stubs and images
    def install_stubs(self):
        write(os.path.join(self.stubs, "ttaw_fakelib.py"), FAKELIB_SRC)
        for name, which in (("docker", "docker"), ("nvidia-smi", "nvidia"), ("ttserve.sh", "ttserve"), ("run_rviz_sim.sh", "rviz")):
            write(os.path.join(self.stubs, name), WRAPPER % (PY, which), 0o755)
        # the programs no test run may ever call: tt-smi and tt-model log the call and exit 97 / 98
        for name, code in (("tt-smi", 97), ("tt-model", 98)):
            write(os.path.join(self.stubs, name), STUB_HEADER + "import json, os, sys, time\n"
                  "open(os.path.join(os.environ.get('FAKE_ROOT', '/nonexistent'), 'ledger_forbidden.jsonl'), 'a').write("
                  "json.dumps({'prog': %r, 'argv': sys.argv[1:], 't': time.time()}) + '\\n')\nsys.stderr.write('forbidden in a test: %s\\n')\n"
                  "sys.exit(%d)\n" % (name, name, code), 0o755)
        for fname, which in (("replay_yolox.sh", "node:yolox"), ("replay_bevdet.sh", "node:bevdet"), ("replay_bevformer.sh", "node:bevformer"),
                             ("replay_cp.sh", "node:cp"), ("run_planning_sim.sh", "node:planner"), ("run_logging_p3.sh", "node:logging"),
                             ("make_tt_bevdet_param.py", "param:bevdet"), ("make_tt_bevformer_param.py", "param:bevformer")):
            write(os.path.join(self.nodes, fname), WRAPPER % (PY, which), 0o755)
        write(os.path.join(self.nodes, "ttaw_fakelib.py"), FAKELIB_SRC)
        pk = {}
        for name in MODELS:
            m = self.cfg.models[name]
            pk[m.package] = {"profiles": list(m.profiles), "model": name}
        write(os.path.join(self.fake_root, "packages.json"), json.dumps(pk))

    def install_images(self):
        lines = []
        for name in MODELS:
            m = self.cfg.models[name]
            lines.append("%s sha256:%s" % (m.image, hashlib.sha256(m.package.encode()).hexdigest()))
        if self.derived:
            # With the derived image loaded (as on Machine 1) `launch ... --dry-run` prints `delegating with TTAW_AW_IMAGE=<image>: ...`,
            # a line the check row nodes.dry_run does not parse today (see the defect section of the suite). The flow scenarios therefore
            # leave it out; the dedicated check-row scenario turns it on.
            lines.append("%s sha256:%s" % (self.cfg.host["derived_image"], hashlib.sha256(b"derived").hexdigest()))
        write(os.path.join(self.dstate, "images.txt"), "\n".join(lines) + "\n")
        write(os.path.join(self.dstate, "networks.txt"), "bridge\nttaw\n")

    def install_data(self, skip=()):
        """The data the real-mode check rows look for (bags, sample bag, maps, ONNX files, stock parameter files)."""
        for bag in ("pandaset_019_yolox_front", "pandaset_019_bevdet", "pandaset_019_bevformer", "pandaset_019"):
            if bag not in skip:
                write(os.path.join(self.ttaw, "data", "bags", bag, "metadata.yaml"), "fake: true\n")
        if "sample-rosbag" not in skip:
            write(os.path.join(self.awdata, "recordings", "bags", "sample-rosbag", "metadata.yaml"), "fake: true\n")
        for m in ("sample-map-planning", "sample-map-rosbag"):
            os.makedirs(os.path.join(self.awdata, "maps", m), exist_ok=True)
        for d in ("diffusion_planner", "lidar_centerpoint", "tensorrt_yolox", "tensorrt_bevdet", "tensorrt_bevformer"):
            write(os.path.join(self.awdata, "ml_models", d, "m.onnx"), b"onnx")
        base = os.path.join(self.ttaw, "aw_ws_tt", "src", "universe", "autoware_universe", "perception")
        for pkg, fn in (("autoware_tensorrt_bevdet", "bevdet.param.yaml"), ("autoware_tensorrt_bevformer", "bevformer.param.yaml")):
            write(os.path.join(base, pkg, "config", fn), "/**:\n  ros__parameters:\n    precision: fp16\n")

    # ------------------------------------------------------------------ environment and calls
    def env(self, extra=None, fake=True):
        e = {"PATH": self.stubs + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.home, "LANG": "C.UTF-8",
             "TTAW_HOME": self.ttaw, "TTAW_CHIP_LOCK": self.lock, "TTAW_STAMP_DIR": self.stamps, "TTAW_TTM_CACHE_ROOT": self.ttm,
             "HF_HUB_CACHE": self.hf, "AUTOWARE_DATA": self.awdata, "TTAW_DATA": os.path.join(self.root, "ttawdata"),
             "FAKE_ROOT": self.fake_root, "FAKE_DSTATE": self.dstate, "FAKE_PORT": str(self.port)}
        if fake:
            e.update({"AUTOWARE_TT_TTSERVE": os.path.join(self.stubs, "ttserve.sh"), "TTAW_P5_NODE_SCRIPTS": self.nodes,
                      "TTAW_P5_RUN_RVIZ_SIM": os.path.join(self.stubs, "run_rviz_sim.sh"), "TTAW_P5_FAKE_LOAD1": "0.5"})
        e.update(extra or {})
        return dict((k, v) for k, v in e.items() if v is not None)

    def assert_guard_vars(self, env):
        """Every guard variable of a call that drops AUTOWARE_TT_NO_CHIP must be under the temp root (checked before any child starts)."""
        tmp = os.path.realpath(tmp_root())
        for name in ("TTAW_HOME", "HOME", "TTAW_CHIP_LOCK", "TTAW_STAMP_DIR", "TTAW_TTM_CACHE_ROOT", "FAKE_ROOT", "FAKE_DSTATE"):
            v = env.get(name)
            if not v or not os.path.realpath(v).startswith(tmp + os.sep):
                raise AssertionError("%s=%r is not under the temp root %s: refusing to start a child" % (name, v, tmp))
        for name in ("AUTOWARE_TT_TTSERVE", "TTAW_P5_NODE_SCRIPTS", "TTAW_P5_RUN_RVIZ_SIM"):
            v = env.get(name)
            if v and not os.path.realpath(v).startswith(tmp + os.sep):
                raise AssertionError("%s=%r is not under the temp root" % (name, v))

    def sets(self):
        out = []
        for m in MODELS:
            out += ["--set", "port.%s=%d" % (m, self.port)]
        return out

    def p5_argv(self, *args, **kw):
        fake = kw.get("fake", True)
        session = kw.get("session")
        argv = [PY, "-B", "-I", os.path.join(self.repo, "scripts", "tt", "ttaw_p5.py")]
        if session:
            argv += ["--session", session]
        if fake:
            argv += ["--fake"] + self.sets()
        return argv + list(args)

    def run(self, *args, **kw):
        """Run the harness once (blocking). kw: session, fake (default True), env (extras), timeout."""
        env = self.env(kw.get("env"), kw.get("fake", True))
        self.assert_guard_vars(env)
        argv = self.p5_argv(*args, **kw)
        p = subprocess.run(argv, env=env, cwd=self.repo, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=kw.get("timeout", 900), universal_newlines=True)
        return Res(p.returncode, p.stdout, p.stderr)

    def start(self, *args, **kw):
        """Start the harness in the background (own session); returns the Popen. Output goes to <root>/out/<name>.out|err."""
        env = self.env(kw.get("env"), kw.get("fake", True))
        self.assert_guard_vars(env)
        argv = self.p5_argv(*args, **kw)
        name = kw.get("name") or ("p%d" % len(self.procs))
        out = open(os.path.join(self.outs, name + ".out"), "w")
        err = open(os.path.join(self.outs, name + ".err"), "w")
        proc = subprocess.Popen(argv, env=env, cwd=self.repo, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True,
                                universal_newlines=True)
        out.close()
        err.close()
        proc.fake_name = name
        self.procs.append(proc)
        return proc

    def finish(self, proc, timeout=900):
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return Res(None, self.read_out(proc), self.read_err(proc))
        return Res(proc.returncode, self.read_out(proc), self.read_err(proc))

    def read_out(self, proc):
        try:
            return read(os.path.join(self.outs, proc.fake_name + ".out"))
        except OSError:
            return ""

    def read_err(self, proc):
        try:
            return read(os.path.join(self.outs, proc.fake_name + ".err"))
        except OSError:
            return ""

    def cli(self, *args, **kw):
        """One call of the Phase 4 CLI under this kit (fake ttserve, stub docker)."""
        env = self.env(kw.get("env"), True)
        self.assert_guard_vars(env)
        argv = [PY, "-B", "-I", os.path.join(self.repo, "scripts", "tt", "autoware_tt.py"), "--layout", "machine1"] + self.sets() + list(args)
        p = subprocess.run(argv, env=env, cwd=self.repo, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=kw.get("timeout", 300), universal_newlines=True)
        return Res(p.returncode, p.stdout, p.stderr)

    def ttserve_direct(self, *args, **kw):
        env = self.env(dict(kw.get("env") or {}, TTSERVE_DEVICE_ID="0", TTSERVE_PORT=str(self.port), TTAW_CHIP_LOCK=self.lock), True)
        self.assert_guard_vars(env)
        p = subprocess.run([os.path.join(self.stubs, "ttserve.sh")] + list(args), env=env, cwd=self.root, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=kw.get("timeout", 120), universal_newlines=True)
        return Res(p.returncode, p.stdout, p.stderr)

    # ------------------------------------------------------------------ the simulated owner stack
    def container(self, name, **kw):
        t = kw.pop("created_t", time.time() - 3600)
        rec = {"name": name, "id": hashlib.md5(name.encode()).hexdigest()[:12], "image": kw.pop("image", "fake/image:1"), "kind": kw.pop("kind", "other"),
               "running": kw.pop("running", True), "created_t": t, "created": time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime(t)),
               "started": time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime(t)), "env": kw.pop("env", []), "devices": kw.pop("devices", []),
               "device_requests": [], "networks": kw.pop("networks", []), "labels": kw.pop("labels", {}), "procs": kw.pop("procs", []),
               "log": kw.pop("log", None), "exit_code": 0, "finished_t": None, "fake": True}
        rec.update(kw)
        write(os.path.join(self.dstate, "containers", name + ".json"), json.dumps(rec, indent=1, sort_keys=True))
        return rec

    def owner_start(self, hung=False, viz=True, env=None):
        """The owner's standard session as a simulation: ttaw-aw-viz Up with the four processes, and the planner server started by hand
        (no record that this tool started it) through the fake ttserve. hung = the container runs but /health does not answer."""
        if viz:
            procs = [[6001, "/opt/ros/humble/lib/rviz2/rviz2 -d fake.rviz"], [6002, "python3 /scripts/autoware/snap_initialpose.py"],
                     [6003, "python3 /scripts/autoware/rviz_assist.py --traffic %s --ped-speed %s" % (self.traffic, self.ped)],
                     [6004, "/opt/autoware/lib/autoware_diffusion_planner/autoware_diffusion_planner_node --ros-args"]]
            self.container("ttaw-aw-viz", kind="viz", image="ttaw-autoware:humble-2.0.0-dp", networks=["ttaw"], procs=procs,
                           env=["DISPLAY=:1", "XAUTHORITY=/run/user/1000/gdm/Xauthority"])
        env = dict(env or {}, FAKE_START_HUNG="1" if hung else None)
        res = self.ttserve_direct("start", "diffusion-planner-p150", "default", "--wait", "60", "--attach-net", "ttaw", env=env)
        if res.rc != 0:
            raise RuntimeError("the simulated owner planner did not start: %r" % res)
        return res

    # ------------------------------------------------------------------ reading what happened
    def sdir(self, sid):
        return os.path.join(self.ttaw, "logs", "p5_%s" % sid)

    def session(self, sid):
        return jload(os.path.join(self.sdir(sid), "session.json"), {})

    def steps(self, sid):
        out = []
        d = os.path.join(self.sdir(sid), "steps")
        try:
            names = sorted(os.listdir(d))
        except OSError:
            return out
        for n in names:
            rec = jload(os.path.join(d, n))
            if isinstance(rec, dict):
                out.append(rec)
        return out

    def step(self, sid, step_id, attempt=None):
        recs = [r for r in self.steps(sid) if r.get("step_id") == step_id and (attempt is None or r.get("attempt") == attempt)]
        return recs[0] if recs else None

    def events(self, sid):
        return jlines(os.path.join(self.sdir(sid), "events.jsonl"))

    def orch(self, sid):
        try:
            return read(os.path.join(self.sdir(sid), "orchestrator.log"))
        except OSError:
            return ""

    def docker_calls(self):
        return jlines(os.path.join(self.dstate, "docker.log"))

    def ledger(self, kind):
        return jlines(os.path.join(self.fake_root, "ledger", kind + ".jsonl"))

    def forbidden_calls(self):
        return jlines(os.path.join(self.fake_root, "ledger_forbidden.jsonl"))

    def containers(self):
        out = {}
        d = os.path.join(self.dstate, "containers")
        try:
            names = os.listdir(d)
        except OSError:
            return out
        for n in names:
            rec = jload(os.path.join(d, n))
            if isinstance(rec, dict) and rec.get("name"):
                out[rec["name"]] = rec
        return out

    def running(self):
        return sorted(n for n, r in self.containers().items() if r.get("running"))

    def pending_file(self):
        return os.path.join(self.ttaw, "logs", "p5_RESTORE_PENDING.txt")

    def hold_file(self):
        return os.path.join(self.ttaw, "tmp", "HOLD_HEAVY")

    def wait_for(self, fn, timeout=120.0, poll=0.1):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                v = fn()
            except Exception:                 # noqa: BLE001
                v = None
            if v:
                return v
            time.sleep(poll)
        return None

    # ------------------------------------------------------------------ cleanup
    def close(self):
        """Stop every fake server holder that is still alive (stop-flag files, no signals), and finish background harness runs."""
        run = os.path.join(self.ttaw, "run", "ttserve")
        try:
            names = os.listdir(run)
        except OSError:
            names = []
        for n in names:
            if not n.endswith(".state"):
                continue
            pid = None
            try:
                for line in read(os.path.join(run, n)).splitlines():
                    if line.startswith("holder_pid="):
                        pid = line.split("=", 1)[1]
            except OSError:
                continue
            if pid and pid.isdigit() and os.path.isdir("/proc/%s" % pid):
                write(os.path.join(run, n[:-len(".state")] + ".stop"), "stop\n")
        end = time.time() + 15
        while time.time() < end:
            alive = False
            for n in names:
                if n.endswith(".state"):
                    try:
                        for line in read(os.path.join(run, n)).splitlines():
                            if line.startswith("holder_pid=") and line.split("=", 1)[1].isdigit() and os.path.isdir("/proc/%s" % line.split("=", 1)[1]):
                                alive = True
                    except OSError:
                        pass
            if not alive:
                break
            time.sleep(0.1)
        for proc in self.procs:
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        if self in _STATE["kits"]:
            _STATE["kits"].remove(self)


# ---------------------------------------------------------------------------------------------------- a copy of the code
COPY_DIRS = ("scripts/tt", "config", "bin", "scripts/env.sh")


def copy_repo(dest):
    """A COPY of the code that a scenario may edit (mutation and drift scenarios): scripts/tt (py, ttserve.sh), config, bin, env.sh.
    scripts/autoware is not copied: fake sessions use the fake node scripts, and a missing chain glob is only a WARN."""
    for rel in COPY_DIRS:
        src = os.path.join(REPO, rel)
        dst = os.path.join(dest, rel)
        if os.path.isdir(src):
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif os.path.isfile(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    return dest


def unfake_session(src_dir, dst_dir, edit=None):
    """A copy of a fake session directory with the fake flags cleared, for the report's readiness branches. The copy is a SYNTHETIC
    fixture made of a stub run: it is evaluated like a real session by build(), which is what the branch tests need. edit(dir) may change
    records afterwards. Returns dst_dir."""
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    path = os.path.join(dst_dir, "session.json")
    data = jload(path)
    data["fake"] = False
    data["dir"] = dst_dir
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)
    sdir = os.path.join(dst_dir, "steps")
    for n in sorted(os.listdir(sdir)):
        p = os.path.join(sdir, n)
        rec = jload(p)
        rec["fake"] = False
        with open(p, "w") as fh:
            json.dump(rec, fh, indent=1)
    if edit:
        edit(dst_dir)
    return dst_dir
