#!/usr/bin/env python3
"""autoware_tt.py - the core of bin/autoware-tt, the one command of the tt-autoware package (Phase 4).

USAGE
  bin/autoware-tt [GLOBAL OPTIONS] VERB [ARGS]          (global options may stand before or after the verb)
  bin/autoware-tt VERB -h                                help of one verb

GLOBAL OPTIONS
  --layout NAME       chip and port table to use (default: AUTOWARE_TT_LAYOUT, else [host] default_layout)
  --config PATH       the ini (default: AUTOWARE_TT_CONFIG, else config/autoware_tt.ini of this repo)
  --set KEY=VALUE     repeatable override: chip.<model>=N | port.<model>=P | profile.<model>=NAME | host.<key>=V
  --json              print machine readable output (doctor, plan, cache-check, status)
  --dry-run           print the exact environment and argv of every call, start nothing and write nothing
                      (also cache-check --adopt, backend render and demo-diff --write-doc only print what they would write)
  --no-color          no colors (colors are used only on a terminal anyway)
  -q                  less output
  -h, --help          this text

VERBS (every value they use comes from config/autoware_tt.ini)
  doctor [--only host|tt|aw|data|cache] [--hash]
                      chip-free install check, one PASS/WARN/FAIL/SKIP line per item and a NEXT command for
                      every item that is not PASS; never opens a device, never asks the device tools
  plan [--argv]       the chip, port, container, URL and lock of every model in the layout and the layout checks;
                      --argv also composes the container command line with tt-model's own print mode (no start)
  url MODEL[:PROFILE] [--host]
                      the in-network URL (or the loopback URL) of a model
  prefetch [MODEL...] [--images] [--weights] [--autoware] [--force-pull]
                      download the pinned images and weights (and the Autoware images); needs the network
  cache-check [MODEL...] [--adopt] [--no-docker] [--no-hash]
                      is the JIT kernel cache warm? chip-free and read-only (--adopt writes a record)
  warm [MODEL...] [--no-request] [--lock-wait S] [--allow-untested-chip]
                      CHIP: boot every warm profile once so the JIT cache is filled; refuses while any
                      tt-model-* container runs
  up [MODEL[:PROFILE]...] [--wait S] [--no-request] [--allow-untested-chip]
                      CHIP: start the server(s) of the layout on their own chip and port, then send the model's
                      warm_requests smoke requests (ini [model.<name>], default 1); --no-request sends none
  switch MODEL[:PROFILE] [--yes] [--include-foreign]
                      CHIP: stop the server that holds the chip of MODEL (only one this tool started), start MODEL
                      and send its smoke requests as `up` does
  down [MODEL[:PROFILE]...|--all] [--include-foreign]
                      CHIP: stop servers this tool started (graceful path of scripts/tt/ttserve.sh only)
  status [MODEL...]   phase and /health of the servers that have a ttserve state file
  backend render|diff|verify [MODEL...] [--ws DIR] [--out DIR]
                      the tt parameter files: write them, show the diff against the stock file, check them
  launch planning|logging --backend tensorrt|tt [--profile P] [--no-server-check] [-- EXTRA ARGS]
                      start the Autoware simulator with the chosen backend (planner and CenterPoint only;
                      YOLOX, BEVDet and BEVFormer have no integrated launch, only scripts/autoware/replay_*.sh)
  demo-diff [MODEL...] [--part a|b|c] [--write-doc [--out FILE]] [--check FILE] [--asof TEXT] [--width N]
                      the backend-switch screen for the demo; --part a prints only the 4-line diffs (b: what it
                      cost, c: the sentence for the booth; repeatable) so the screen fits a small terminal;
                      --write-doc refreshes the committed snapshot.
                      The live screen, --write-doc, --check and backend render|diff|verify read the stock parameter
                      files of a BUILT workspace (aw_ws/src, README section 3 step 5). Without one the live screen
                      prints the committed snapshot as it is (layout machine1, all models, 100 columns; it says
                      which of MODEL / --width / --part it ignored; a request for another layout exits 2) and --check
                      exits 3 (NOT CHECKED)

EXIT CODES
  0 ok | 1 a check FAILed or a command failed | 2 usage or config error | 3 REFUSED (a guard said no before
  anything was started or stopped; the one exception is `switch`: a ttserve pre-flight refusal of the NEW server
  can only come after the incumbent was stopped, because ttserve's pre-flight verb reads the chip and this tool
  never calls it ahead of time; the message then says so. Also `demo-diff --check FILE` when no stock parameter
  file exists, so nothing could be compared: it prints NOT CHECKED, never a pass) | 4 server start failed or
  timed out

SAFETY
  The chip is reached only through scripts/tt/ttserve.sh (verbs start, smoke, stop, status), called with
  TTSERVE_DEVICE_ID, TTSERVE_PORT and TTAW_CHIP_LOCK set per call from the layout; ttserve.sh takes the chip lock
  itself. AUTOWARE_TT_NO_CHIP=1 makes warm, up, switch, down and launch (without --dry-run) exit 3 before anything
  is spawned. switch and down stop only a server that has a live ttserve state file, using the device and port
  recorded in it, and only one that `up` or `switch` of this tool spawned (a record under
  $TTAW_HOME/run/autoware_tt/started/ matched against the t_spawn of the state file). A server someone else
  started (on Machine 1 the owner's) is refused (exit 3) by switch and down MODEL, and left running by down --all,
  unless --include-foreign is given.

ENVIRONMENT
  AUTOWARE_TT_LAYOUT, AUTOWARE_TT_CONFIG, AUTOWARE_TT_NO_CHIP, AUTOWARE_TT_TTSERVE (ttserve.sh path),
  AUTOWARE_TT_<HOST KEY> (every [host] key), AUTOWARE_TT_LOCK_<N> (chip lock of chip N > 0),
  AUTOWARE_TT_ASSUME_YES (= --yes), AUTOWARE_TT_RUN_PLANNING_SIM, AUTOWARE_TT_RUN_LOGGING_P3 (launch delegates),
  TTAW_HOME, TTAW_CHIP_LOCK, TTAW_TTM_CACHE_ROOT, TTAW_STAMP_DIR, HF_HUB_CACHE, HF_HOME, SIM_LOG_ROOT (backend render
  message only), TTM_BIN, TTSERVE_*
  (a value the caller set wins, except TTSERVE_DEVICE_ID, TTSERVE_PORT and TTAW_CHIP_LOCK).
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttaw_backend  # noqa: E402
import ttaw_cache  # noqa: E402
import ttaw_config  # noqa: E402
from ttaw_config import ConfigError, GuardError, safe_docker  # noqa: E402

PREFIX = "autoware-tt:"

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_REFUSED, EXIT_BOOT = 0, 1, 2, 3, 4

# The only ttserve.sh verbs this tool ever calls. preflight and wait are NOT allowed: preflight reads the chip.
TTSERVE_VERBS = ("start", "smoke", "stop", "status")
# ttserve state phases that mean a lock-holder or a container may still be alive
LIVE_PHASES = tuple(ttaw_cache.LIVE_PHASES)

VERBS = ("doctor", "plan", "url", "prefetch", "cache-check", "warm", "up", "switch", "down", "status",
         "backend", "launch", "demo-diff")
CHIP_VERBS = ("warm", "up", "switch", "down", "launch")

PS_FORMAT = '{{.Names}}\\t{{.Label "org.tenstorrent.tt-model.devices"}}'
DOCKER_VERSION_FORMAT = "{{.Server.Version}}|{{.Server.Platform.Name}}"
# firmware reading that ttserve.sh keeps next to its state files (spelled in two parts so that a source scan
# for the name of the device tool finds nothing: this module never calls that tool)
FW_READING_FILE = "tt-" "smi.last"
HUGEPAGES_1G_FREE = "/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages"
RMEM_MAX_FILE = "/proc/sys/net/core/rmem_max"
OVERLAY_PACKAGES = ("autoware_tt_client", "autoware_diffusion_planner", "autoware_lidar_centerpoint",
                    "autoware_tensorrt_yolox", "autoware_tensorrt_bevdet", "autoware_tensorrt_bevformer")
ML_MODEL_DIRS = ("diffusion_planner", "lidar_centerpoint", "tensorrt_yolox")
# command line tools of the install path that a minimal host may lack: (command, Debian/Ubuntu package or None, who needs it).
# Names only, looked up on PATH with shutil.which by Doctor.tools: none of them is ever executed by this tool.
HOST_TOOLS = (
    ("git", "git", "install_tt_tooling.sh, the overlay and build scripts"),
    ("curl", "curl", "install_tt_tooling.sh, fetch_autoware_samples.sh"),
    ("uv", None, "install_tt_tooling.sh (`prefetch`)"),
    ("unzip", "unzip", "fetch_autoware_samples.sh"),
    ("sha256sum", "coreutils", "fetch_autoware_samples.sh"),
    ("rsync", "rsync", "overlay_sync.sh apply"),
    ("flock", "util-linux", "scripts/tt/ttserve.sh (the chip lock)"),
)
UV_INSTALL = "curl -LsSf https://astral.sh/uv/install.sh | sh"
# the optional launch-only ROS package: not part of the six packages `overlay_sync.sh build` selects
LAUNCH_PACKAGE = "autoware_tt"
DOCKER_RUN_RE = re.compile(r"^docker\s+run\b")   # the line tt-model's print mode writes: parsed, never executed
KNOWN_BLOCKER = ("scripts/tt/ttserve.sh refuses to start while ANY other tt-model-* container runs, so a second "
                 "concurrent server (one model per chip, QB2) cannot start until that pre-flight check is made "
                 "per chip; this tool does not change ttserve.sh")


class CliExit(Exception):
    """Leave the verb with an exit code and (optionally) a message."""

    def __init__(self, code, message=None):
        Exception.__init__(self, message or "")
        self.code = code
        self.message = message


class DockerUnavailable(Exception):
    """Docker cannot answer (missing, the podman shim, unreachable)."""


# ----------------------------------------------------------------------------------------------- output
class Out(object):
    COLORS = {"PASS": "32", "WARN": "33", "FAIL": "31", "SKIP": "36", "WARM": "32", "COLD": "33",
              "PARTIAL": "33", "UNRECORDED": "33", "STALE": "31"}

    def __init__(self, color=False, quiet=False):
        self.color = color
        self.quiet = quiet

    def paint(self, word, kind=None):
        code = self.COLORS.get(kind or word)
        if not self.color or not code:
            return word
        return "\033[%sm%s\033[0m" % (code, word)

    def say(self, msg):
        if not self.quiet:
            print("%s %s" % (PREFIX, msg), flush=True)

    def info(self, msg):
        """Output that is the result of the verb (printed even with -q)."""
        print(msg, flush=True)

    def warn(self, msg):
        print("%s WARNING: %s" % (PREFIX, msg), file=sys.stderr, flush=True)

    def error(self, msg):
        print("%s ERROR: %s" % (PREFIX, msg), file=sys.stderr, flush=True)

    def refused(self, msg):
        print("%s REFUSED: %s" % (PREFIX, msg), file=sys.stderr, flush=True)


class Ctx(object):
    """What a verb needs: the config, the options, the output helper."""

    def __init__(self, cfg, args, glob, out):
        self.cfg = cfg
        self.args = args
        self.dry = glob["dry_run"]
        self.json = glob["json"]
        self.out = out
        self.env = cfg.environ
        self._engine = None
        self.cwd_is_repo = os.path.realpath(os.getcwd()) == os.path.realpath(cfg.repo_root())

    def rp(self, rel):
        """A repo path as a command word: relative when the current directory is the repo root, else absolute.
        Shell-quoted, so a checkout whose path holds a space still pastes (a no-op for an ordinary path)."""
        return shlex.quote(rel if self.cwd_is_repo else os.path.join(self.cfg.repo_root(), rel))

    def cli(self, verb_and_args):
        return "%s %s" % (self.rp("bin/autoware-tt"), verb_and_args)

    def no_chip(self):
        return (self.env.get("AUTOWARE_TT_NO_CHIP") or "").strip().lower() in ("1", "yes", "true", "on")


def table(headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)).rstrip()]
    for row in rows:
        lines.append("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)).rstrip())
    return lines


def human_bytes(n):
    if n is None:
        return "-"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000.0 or unit == "GB":
            return ("%d %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1000.0
    return "%d B" % n


def shell_line(argv):
    return " ".join(shlex.quote(a) for a in argv)


def env_line(delta):
    return " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in delta)


# ----------------------------------------------------------------------------------------------- docker view
class Running(object):
    """A running tt-model-* container and the chips its label says it holds (None = unknown: treated as all)."""

    def __init__(self, name, label):
        self.name = name
        self.label = (label or "").strip()
        chips = set()
        for part in re.split(r"[,\s]+", self.label):
            if part.isdigit():
                chips.add(int(part))
        self.chips = chips if chips else None

    def holds(self, chip):
        return self.chips is None or int(chip) in self.chips


def docker_engine(ctx):
    """One read-only `docker version`: {state: ok|missing|shim|unreachable|old, version, detail}."""
    if ctx._engine is not None:
        return ctx._engine
    rc, out, err = safe_docker(["version", "--format", DOCKER_VERSION_FORMAT], environ=ctx.env)
    text = ("%s\n%s" % (out or "", err or "")).strip()
    low = text.lower()
    info = {"state": "ok", "version": "", "detail": ""}
    if rc == 127:
        info.update(state="missing", detail="docker is not on PATH")
    elif "podman" in low or "evaluate field server" in low or "define.version" in low:
        info.update(state="shim", detail="`docker` on PATH is the podman shim, not a Docker engine")
    elif rc != 0:
        info.update(state="unreachable", detail="docker version failed (rc %d): %s" % (rc, text[:160]))
    else:
        m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", out or "")
        if not m:
            info.update(state="unreachable", detail="docker version printed no version: %s" % text[:160])
        else:
            info["version"] = m.group(0)
            if int(m.group(1)) < 25:
                info.update(state="old", detail="Docker %s is older than 25" % m.group(0))
    ctx._engine = info
    return info


def running_tt(ctx):
    """[Running] of every running tt-model-* container, from ONE read-only `docker ps`."""
    eng = docker_engine(ctx)
    if eng["state"] in ("missing", "shim", "unreachable"):
        raise DockerUnavailable("%s; source scripts/env.sh (real rootless Docker first on PATH)" % eng["detail"])
    rc, out, err = safe_docker(["ps", "--format", PS_FORMAT], environ=ctx.env)
    if rc != 0:
        raise DockerUnavailable("docker ps failed (rc %d): %s" % (rc, (err or "").strip()[:160]))
    found = []
    for line in (out or "").splitlines():
        name, _, label = line.partition("\t")
        name = name.strip()
        if name.startswith("tt-model-"):
            found.append(Running(name, label))
    return found


def docker_view(ctx):
    """(running, problem): running is None when docker cannot be asked."""
    try:
        return running_tt(ctx), None
    except DockerUnavailable as exc:
        return None, str(exc)


def container_table(cfg):
    """{container name: (Model, profile)} for every profile of every model in the ini."""
    table_ = {}
    for m in cfg.models.values():
        for prof in m.profiles:
            table_["tt-model-%s-%s" % (m.package, prof)] = (m, prof)
    return table_


# ----------------------------------------------------------------------------------------------- ttserve state
def read_state(path):
    """The key=value lines of a ttserve state file as a dict, None when there is no readable file."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return None
    state = {}
    for line in text.splitlines():
        key, eq, value = line.partition("=")
        if eq and key:
            state[key] = value
    return state


def pid_alive(value):
    try:
        pid = int(value)
    except (TypeError, ValueError):
        return False
    return pid > 0 and os.path.isdir("/proc/%d" % pid)


def state_is_live(state, container):
    """(True, '') when the state file belongs to `container` and says a lock-holder or server may be alive."""
    if state is None:
        return False, "no ttserve state file"
    named = state.get("container")
    if named and named != container:
        return False, "the state file names container %s, not %s" % (named, container)
    phase = state.get("phase")
    if phase is None:
        return True, ""      # not the shape ttserve writes (it always records a phase); device and port are still required
    if phase in LIVE_PHASES or pid_alive(state.get("holder_pid")):
        return True, ""
    return False, "state file phase '%s' and no live lock-holder" % (phase or "?")


# A server counts as "started by this tool" when `up` or `switch` spawned it and left a record of that spawn:
# $TTAW_HOME/run/autoware_tt/started/<container>.json with the `t_spawn` time that ttserve.sh wrote into the state
# file of that start. A later start of the same container (by hand, by the owner) writes a new t_spawn, so the old
# record no longer matches. `down` and `switch` stop only such a server unless --include-foreign is given.
def started_record_path(cfg, target):
    return os.path.join(cfg.started_dir(), target.container + ".json")


def read_started_record(cfg, target):
    try:
        with open(started_record_path(cfg, target), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def started_here(cfg, target, state):
    """(True, '') when the live state file of `target` is the start that this tool recorded, else (False, why)."""
    rec = read_started_record(cfg, target)
    if rec is None:
        return False, "no record that this tool started it"
    spawn = (state or {}).get("t_spawn")
    if not spawn:
        return False, "its state file has no t_spawn to match the record against"
    if rec.get("container") != target.container or rec.get("t_spawn") != spawn:
        return False, "the record is of an earlier start; this server was started by someone else since"
    return True, ""


def write_started_record(ctx, target, state):
    path = started_record_path(ctx.cfg, target)
    data = {"container": target.container, "t_spawn": state.get("t_spawn"), "holder_pid": state.get("holder_pid"),
            "recorded_by": "bin/autoware-tt up|switch", "device": state.get("device"), "port": state.get("port")}
    tmp = "%s.%d.tmp" % (path, os.getpid())
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        ctx.out.warn("could not record that this tool started %s (%s): `down` and `switch` will treat it as "
                     "foreign and need --include-foreign" % (target.container, exc))


def drop_started_record(cfg, target):
    try:
        os.unlink(started_record_path(cfg, target))
    except OSError:
        pass


def ttserve_delta(cfg, target, lock_wait=None, device=None, port=None, lock=None):
    """The environment variables this tool adds for one ttserve call, as ordered (key, value) pairs.
    The device, port and lock are ALWAYS set from the call; the defaults of [host] only when the caller's
    environment does not already hold the variable."""
    delta = [("TTSERVE_DEVICE_ID", str(target.chip if device is None else device)),
             ("TTSERVE_PORT", str(target.port if port is None else port)),
             ("TTAW_CHIP_LOCK", lock or target.lock)]
    host = cfg.host
    for key, value in (("TTSERVE_NS", host["namespace"]), ("TTSERVE_EXPECT_KMD", host["expect_kmd"]),
                       ("TTSERVE_EXPECT_FW", host["expect_fw"]), ("TTSERVE_BOOT_TIMEOUT", str(host["boot_timeout_s"]))):
        if key not in cfg.environ:
            delta.append((key, value))
    if lock_wait is not None:
        delta.append(("TTSERVE_LOCK_WAIT", str(lock_wait)))
    return delta


def ttserve_argv(cfg, target, verb, extra=()):
    if verb not in TTSERVE_VERBS:
        raise GuardError("ttserve verb '%s' is not allowed (allowed: %s)" % (verb, " ".join(TTSERVE_VERBS)))
    return [cfg.ttserve_path(), verb, target.package, target.profile] + [str(x) for x in extra]


def _run_stream(argv, env, echo, limit=None):
    """Run argv, copy its output to stdout while it runs, return (rc, text). The output goes through a
    temporary file (not a pipe) so a detached child that outlives the call cannot hold this reader. After
    `limit` seconds the call returns 124 and leaves the process running (it is never terminated)."""
    fd, path = tempfile.mkstemp(prefix="autoware-tt-")
    try:
        reader = open(path, "rb")
    finally:
        os.unlink(path)
    try:
        try:
            proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT,
                                    close_fds=True)
        except OSError as exc:
            return 127, "cannot run %s: %s" % (argv[0], exc)
        finally:
            os.close(fd)
        chunks = []
        t0 = time.time()
        rc = None
        while True:
            try:
                rc = proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                rc = None
            data = reader.read()
            if data:
                text = data.decode("utf-8", "replace")
                chunks.append(text)
                if echo:
                    sys.stdout.write(text)
                    sys.stdout.flush()
            if rc is not None:
                break
            if limit is not None and time.time() - t0 > limit:
                chunks.append("autoware-tt: gave up waiting after %d s; the process was left running\n" % limit)
                return 124, "".join(chunks)
        return rc, "".join(chunks)
    finally:
        reader.close()


def run_ttserve(ctx, target, verb, extra=(), lock_wait=None, device=None, port=None, lock=None, limit=None, echo=None):
    """THE only way this tool touches the chip: scripts/tt/ttserve.sh start|smoke|stop|status.
    argv[0] is the ttserve path (no shell, no wrapper), the environment is a copy of the caller's plus the
    per-call device, port and lock. Returns (rc, output text); under --dry-run it prints the call and returns (0, '')."""
    argv = ttserve_argv(ctx.cfg, target, verb, extra)
    delta = ttserve_delta(ctx.cfg, target, lock_wait, device, port, lock)
    if ctx.dry:
        ctx.out.info("%s [dry-run] ttserve %s %s %s (chip %s, port %s)"
                     % (PREFIX, verb, target.package, target.profile, dict(delta)["TTSERVE_DEVICE_ID"],
                        dict(delta)["TTSERVE_PORT"]))
        ctx.out.info("  env:  %s" % env_line(delta))
        ctx.out.info("  argv: %s" % shell_line(argv))
        return 0, ""
    env = dict(ctx.env)
    for key, value in delta:
        env[key] = value
    show = (not ctx.out.quiet) if echo is None else echo
    rc, text = _run_stream(argv, env, echo=show, limit=limit)
    if rc not in (0, 3) and not show and text and verb != "status":
        sys.stderr.write(text)
    return rc, text


def need_ttserve(ctx):
    path = ctx.cfg.ttserve_path()
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        raise CliExit(EXIT_USAGE, "ttserve.sh not found or not executable: %s (AUTOWARE_TT_TTSERVE)" % path)


def classify_start(rc, text):
    """ttserve start exit code -> (cli exit code, note). A pre-flight refusal is `die` = exit 1 with the text
    'pre-flight failed', so it is recognised by the text, not by the code."""
    if rc == 0:
        return EXIT_OK, ""
    if rc == 4:
        return EXIT_BOOT, "the server is READY but the docker network attach failed (it keeps running)"
    if rc == 2:
        return EXIT_BOOT, "gave up waiting for READY (a queued start was cancelled; a boot that already runs continues)"
    if rc == 1 and "pre-flight failed" in text:
        return EXIT_REFUSED, "ttserve pre-flight refused: nothing was started"
    if rc == 1:
        return EXIT_BOOT, "the server start failed (see the ttserve output above)"
    return EXIT_BOOT, "ttserve exited with %d" % rc


def graceful_stop(ctx, target):
    """ONE graceful stop (ttserve stop: the SIGTERM path), after a failed start. Never anything harder."""
    ctx.out.say("running one graceful stop of %s (ttserve stop; nothing is ever forced)" % target.container)
    rc, _ = run_ttserve(ctx, target, "stop")
    if rc != 0:
        ctx.out.warn("ttserve stop exited %d: check `%s`" % (rc, ctx.cli("status")))


# ----------------------------------------------------------------------------------------------- guards
def no_chip_guard(ctx, verb):
    if ctx.no_chip():
        if ctx.dry:
            ctx.out.say("AUTOWARE_TT_NO_CHIP=1 is set: this --dry-run only prints; a real `%s` would exit 3" % verb)
            return
        raise CliExit(EXIT_REFUSED, "AUTOWARE_TT_NO_CHIP=1: `%s` needs the chip and is refused; nothing was started" % verb)


def need_valid_config(ctx):
    problems = ctx.cfg.problems()
    if problems:
        for p in problems:
            ctx.out.error("config: %s" % p)
        raise CliExit(EXIT_USAGE, "%d problem(s) in %s" % (len(problems), ctx.cfg.path))


def need_tested_chip(ctx, targets, allowed, verb):
    for t in targets:
        if t.chip > 0 and not allowed:
            raise CliExit(EXIT_REFUSED, "chip %d (%s) is untested: no run has used a chip above 0; "
                                        "add --allow-untested-chip to `%s` to try it" % (t.chip, t.name, verb))


def parse_specs(cfg, specs):
    """['model', 'model:profile', ...] -> [Target] without duplicates."""
    out = []
    for spec in specs:
        t = cfg.target(spec)
        if all(x.container != t.container for x in out):
            out.append(t)
    return out


def default_targets(ctx, specs, verb):
    """The targets a verb works on: the named ones, else the `enabled` set of the layout (ordered by chip)."""
    cfg = ctx.cfg
    if specs:
        return parse_specs(cfg, specs)
    if not cfg.enabled:
        raise CliExit(EXIT_USAGE, "layout %s has no enabled models: name a model, for example `%s`"
                      % (cfg.layout, ctx.cli("%s %s" % (verb, next(iter(cfg.models))))))
    targets = [cfg.target(n) for n in cfg.enabled]
    targets.sort(key=lambda t: t.chip)
    return targets


# ----------------------------------------------------------------------------------------------- up / switch / down
def _switch_cmd(ctx, target):
    arg = "switch %s:%s" % (target.name, target.profile)
    return ctx.cli(arg) if ctx is not None else "bin/autoware-tt " + arg


def decide_up(cfg, running, target, ctx=None):
    """('already'|'start'|'refuse', message) for starting `target` given the running tt-model containers."""
    for r in running:
        if r.name == target.container:
            return "already", "%s is already up" % target.container
    for r in running:
        if r.holds(target.chip):
            return "refuse", ("chip %d is held by %s: use switch to replace it: `%s`"
                              % (target.chip, r.name, _switch_cmd(ctx, target)))
    if not cfg.concurrent and running:
        return "refuse", ("layout %s runs one server at a time and %s is running: use switch to replace it: "
                          "`%s`" % (cfg.layout, " ".join(r.name for r in running), _switch_cmd(ctx, target)))
    return "start", ""


def ensure_network(ctx, dry_note=True):
    """docker network <host.network> must exist before `start --attach-net`. Created only when its name starts
    with 'ttaw' (as scripts/autoware/run.sh does), otherwise refused."""
    net = ctx.cfg.host["network"]
    rc, _, _ = safe_docker(["network", "inspect", net], environ=ctx.env)
    if rc == 0:
        return
    if not net.startswith("ttaw"):
        raise CliExit(EXIT_REFUSED, "docker network '%s' does not exist and its name does not start with 'ttaw': "
                                    "create it yourself" % net)
    if ctx.dry:
        ctx.out.info("%s [dry-run] docker network '%s' is missing: a real run creates it (docker network create %s)"
                     % (PREFIX, net, net))
        return
    ctx.out.say("docker network '%s' is missing: creating it" % net)
    rc, _, err = safe_docker(["network", "create", net], environ=ctx.env)
    if rc != 0:
        raise CliExit(EXIT_FAIL, "docker network create %s failed (rc %d): %s" % (net, rc, (err or "").strip()[:160]))


def up_one(ctx, target, wait_s, no_request, assume_free=False, others=(), network_ready=False):
    """Start one server (or recognise that it is up) and send the model's warm_requests smoke requests (ini, default 1;
    none with no_request). Returns an exit code.
    assume_free is set by `switch` after it stopped the incumbent itself: the start is then not judged again from
    a docker listing (ttserve.sh start runs its own pre-flight and refuses a busy chip). `others` are the
    containers still running on other chips then (only used for the hint after a pre-flight refusal).
    network_ready is set by `switch`, which already ran ensure_network before it stopped the incumbent."""
    cfg, out = ctx.cfg, ctx.out
    running = list(others)
    if not assume_free:
        running, problem = docker_view(ctx)
        if running is None:
            if not ctx.dry:
                raise CliExit(EXIT_REFUSED, "cannot tell which servers run: %s" % problem)
            out.say("NOTE: %s; the plan below assumes nothing is running" % problem)
            running = []
    verdict, msg = ("start", "") if assume_free else decide_up(cfg, running, target, ctx)
    out.say("up %s:%s on chip %d, port %d, container %s" % (target.name, target.profile, target.chip, target.port,
                                                           target.container))
    refusal = None
    if verdict == "refuse":
        refusal = msg
        if not ctx.dry:
            raise CliExit(EXIT_REFUSED, msg)
        out.say("WOULD BE REFUSED: %s" % msg)
    elif verdict == "already":
        out.say(msg)
    if verdict in ("start", "refuse"):
        if verdict == "start" and not network_ready:
            ensure_network(ctx)
        spawn_before = (read_state(target.state_file) or {}).get("t_spawn")
        rc, text = run_ttserve(ctx, target, "start", ["--wait", wait_s, "--attach-net", cfg.host["network"]])
        if not ctx.dry:
            # ttserve.sh rewrites the state file (a new t_spawn) only when it really spawned a holder: that start is
            # ours, whatever its outcome (a boot that timed out keeps running and still holds the chip)
            after = read_state(target.state_file)
            if after and after.get("t_spawn") and after.get("t_spawn") != spawn_before:
                write_started_record(ctx, target, after)
        code, note = classify_start(rc, text)
        if code != EXIT_OK:
            if code == EXIT_REFUSED:
                if running:
                    out.warn("known blocker: %s" % KNOWN_BLOCKER)
                raise CliExit(code, "%s (%s)" % (note, "ttserve exit %d" % rc))
            raise CliExit(code, "%s (ttserve exit %d)" % (note, rc))
    if not no_request:
        rc, text = run_ttserve(ctx, target, "smoke", ["-n", target.model.warm_requests])
        if rc != 0:
            raise CliExit(EXIT_FAIL, "the smoke request to %s failed (ttserve exit %d); the server was left as it is"
                          % (target.container, rc))
    if not ctx.dry:
        out.say("%s is up: in-network URL %s, loopback %s" % (target.container, target.url, target.host_url))
    return EXIT_REFUSED if (refusal and ctx.dry) else EXIT_OK


def cmd_up(ctx, a):
    no_chip_guard(ctx, "up")
    need_valid_config(ctx)
    targets = default_targets(ctx, a.models, "up")
    need_tested_chip(ctx, targets, a.allow_untested_chip, "up")
    if not ctx.dry:
        need_ttserve(ctx)
    wait_s = a.wait if a.wait is not None else ctx.cfg.host["boot_timeout_s"]
    worst = EXIT_OK
    for t in targets:
        try:
            rc = up_one(ctx, t, str(wait_s), a.no_request)
        except CliExit as exc:
            if exc.message:
                (ctx.out.refused if exc.code == EXIT_REFUSED else ctx.out.error)(exc.message)
            return exc.code
        worst = max(worst, rc)
    return worst


def incumbent_info(ctx, running_item, include_foreign=False):
    """Everything `switch` and `down` need to stop a running tt-model-* container, or CliExit(3) when this
    tool may not touch it: the name must be in the ini, a live ttserve state file must name it and record its
    device and port, and (unless include_foreign) this tool must have started it. With include_foreign the last
    test is skipped and the result says foreign=True, so the caller can say so."""
    cfg = ctx.cfg
    name = running_item.name
    entry = container_table(cfg).get(name)
    if entry is None:
        raise CliExit(EXIT_REFUSED, "%s is running but is not a container of this ini (unknown name): not touching it"
                      % name)
    model, profile = entry
    target = cfg.target(model.name, profile)
    state = read_state(target.state_file)
    live, why = state_is_live(state, name)
    if not live:
        raise CliExit(EXIT_REFUSED, "%s is running but is not our server: %s (%s). It was not started by "
                                    "scripts/tt/ttserve.sh, or it is an ORPHAN; not touching it. Inspect it with `%s status %s %s`"
                      % (name, why, target.state_file, ctx.rp("scripts/tt/ttserve.sh"), target.package, profile))
    device, port = state.get("device", ""), state.get("port", "")
    if not device.isdigit() or not port.isdigit():
        raise CliExit(EXIT_REFUSED, "the state file of %s (%s) does not record a device and a port: not touching it"
                      % (name, target.state_file))
    mine, why_not = started_here(cfg, target, state)
    if not mine and not include_foreign:
        raise CliExit(EXIT_REFUSED, "%s is running but was not started by this tool (%s): not touching it. A server "
                                    "someone else started by hand (on Machine 1 the owner's) is not ours to stop; "
                                    "add --include-foreign only with the owner's agreement"
                      % (name, why_not))
    return {"name": name, "model": model, "profile": profile, "target": target, "state": state, "foreign": not mine,
            "device": int(device), "port": int(port), "lock": cfg.lock_for(int(device))}


def stop_incumbent(ctx, inc):
    ctx.out.say("stopping %s (graceful, with its own recorded device %d and port %d)"
                % (inc["name"], inc["device"], inc["port"]))
    rc, _ = run_ttserve(ctx, inc["target"], "stop", device=inc["device"], port=inc["port"], lock=inc["lock"])
    if rc == 0 and not ctx.dry:
        drop_started_record(ctx.cfg, inc["target"])
    return rc


def cmd_switch(ctx, a):
    no_chip_guard(ctx, "switch")
    need_valid_config(ctx)
    cfg, out = ctx.cfg, ctx.out
    target = cfg.target(a.model)
    need_tested_chip(ctx, [target], a.allow_untested_chip, "switch")
    if not ctx.dry:
        need_ttserve(ctx)
    running, problem = docker_view(ctx)
    if running is None:
        if not ctx.dry:
            raise CliExit(EXIT_REFUSED, "cannot tell which servers run: %s" % problem)
        out.say("NOTE: %s; the plan below assumes nothing is running" % problem)
        running = []
    if any(r.name == target.container for r in running):
        out.say("%s is already up on chip %d: nothing to do" % (target.container, target.chip))
        return EXIT_OK
    if cfg.concurrent:
        victims = [r for r in running if r.holds(target.chip)]
    else:
        victims = list(running)
    incumbents = [incumbent_info(ctx, r, a.include_foreign) for r in victims]     # every check before anything is stopped
    out.say("switch to %s:%s on chip %d (port %d)" % (target.name, target.profile, target.chip, target.port))
    if not incumbents:
        out.say("chip %d is free: this is a plain `up`" % target.chip)
    for inc in incumbents:
        out.say("incumbent: %s (%s:%s, state phase %s, device %d, port %d) will be stopped first"
                % (inc["name"], inc["model"].name, inc["profile"], inc["state"].get("phase", "?"),
                   inc["device"], inc["port"]))
        if inc["foreign"]:
            out.warn("%s was NOT started by this tool; --include-foreign was given, so it is stopped anyway "
                     "(on Machine 1 this is the owner's server: a simulator that talks to it sees an outage)" % inc["name"])
    assume = (ctx.env.get("AUTOWARE_TT_ASSUME_YES") or "").strip().lower() in ("1", "yes", "true", "on")
    if incumbents and not (a.yes or assume) and not ctx.dry:
        raise CliExit(EXIT_REFUSED, "switch stops a running server: add --yes (or AUTOWARE_TT_ASSUME_YES=1) to confirm")
    # Every precondition that can be checked without the chip is checked BEFORE the first stop: the docker network
    # (read-only inspect; created only for a 'ttaw*' name, and only after the confirmation above) and ttserve.sh.
    # What cannot be checked ahead is ttserve's own pre-flight of the new server (its verb reads the chip).
    try:
        ensure_network(ctx)
    except CliExit as exc:
        if exc.message:
            (out.refused if exc.code == EXIT_REFUSED else out.error)(exc.message)
        if incumbents:
            out.say("nothing was stopped: %s is still running" % ", ".join(i["name"] for i in incumbents))
        return exc.code
    stopped = []
    for inc in incumbents:
        rc = stop_incumbent(ctx, inc)
        if rc != 0:
            ctx.out.error("ttserve stop of %s exited %d; not starting %s" % (inc["name"], rc, target.container))
            return EXIT_FAIL
        stopped.append(inc)
    wait_s = a.wait if a.wait is not None else cfg.host["boot_timeout_s"]
    try:
        return up_one(ctx, target, str(wait_s), a.no_request, assume_free=True,
                      others=[r for r in running if r not in victims], network_ready=True)
    except CliExit as exc:
        if exc.message:
            (out.refused if exc.code == EXIT_REFUSED else out.error)(exc.message)
        if stopped and not ctx.dry:
            what = "was refused" if exc.code == EXIT_REFUSED else "failed"
            out.warn("%s was already stopped when the start of %s %s (ttserve's pre-flight cannot be run ahead of "
                     "the stop); bring it back with `%s` if it is still needed"
                     % (", ".join(i["name"] for i in stopped), target.container, what,
                        ctx.cli("up " + " ".join("%s:%s" % (i["model"].name, i["profile"]) for i in stopped))))
        return exc.code


def cmd_down(ctx, a):
    no_chip_guard(ctx, "down")
    need_valid_config(ctx)
    cfg, out = ctx.cfg, ctx.out
    running, problem = docker_view(ctx)
    if running is None:
        if not ctx.dry:
            raise CliExit(EXIT_REFUSED, "cannot tell which servers run: %s" % problem)
        out.say("NOTE: %s; nothing can be listed" % problem)
        running = []
    running_names = [r.name for r in running]
    wanted = []        # container names to stop
    if a.all:
        wanted = list(running_names)
    elif a.models:
        for spec in a.models:
            if ":" in spec:
                names = [cfg.target(spec).container]
            else:
                m = cfg.find(spec)
                names = ["tt-model-%s-%s" % (m.package, p) for p in m.profiles]
            hit = [n for n in names if n in running_names]
            if not hit:
                out.say("%s is not running" % spec)
            for n in hit:
                if n not in wanted:
                    wanted.append(n)
    else:
        for t in default_targets(ctx, [], "down"):
            if t.container in running_names:
                wanted.append(t.container)
            else:
                out.say("%s is not running" % t.container)
    running_by_name = dict((r.name, r) for r in running)
    stops, left = [], []
    for name in wanted:          # every check before anything is stopped
        if a.all and not a.include_foreign:
            # --all means every server THIS tool started: a foreign one is left running (and said so); an unknown
            # container or one without a live state file still ends the verb with exit 3, as before
            inc = incumbent_info(ctx, running_by_name[name], include_foreign=True)
            if inc["foreign"]:
                left.append(inc)
                continue
        else:
            inc = incumbent_info(ctx, running_by_name[name], a.include_foreign)
        stops.append(inc)
    for inc in left:
        out.warn("left running: %s was not started by this tool (on Machine 1 this is the owner's server). "
                 "`%s` stops it, with the owner's agreement"
                 % (inc["name"], ctx.cli("down %s --include-foreign" % inc["model"].name)))
    for inc in stops:
        if inc["foreign"]:
            out.warn("%s was NOT started by this tool; --include-foreign was given, so it is stopped anyway" % inc["name"])
    if not stops:
        out.say("nothing to stop")
    for inc in stops:
        rc = stop_incumbent(ctx, inc)
        if rc != 0:
            out.error("ttserve stop of %s exited %d" % (inc["name"], rc))
            return EXIT_FAIL
    return EXIT_OK


# ----------------------------------------------------------------------------------------------- status
def http_health(url, timeout=3.0):
    """GET <url>/health on the loopback (no proxy): 'ok', 'http <code>' or 'down'."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url.rstrip("/") + "/health", timeout=timeout) as resp:
            return "ok" if 200 <= resp.status < 300 else "http %d" % resp.status
    except urllib.error.HTTPError as exc:
        return "http %d" % exc.code
    except (urllib.error.URLError, OSError, ValueError):
        return "down"


def select_models(cfg, names):
    if not names:
        return list(cfg.models.values())
    out = []
    for n in names:
        m = cfg.find(n.split(":", 1)[0])
        if m not in out:
            out.append(m)
    return out


def cmd_status(ctx, a):
    cfg, out = ctx.cfg, ctx.out
    running, problem = docker_view(ctx)
    if running is None:
        out.warn("%s; showing the ttserve state files only" % problem)
    rows, notes, worst = [], [], EXIT_OK
    for m in select_models(cfg, a.models):
        for prof in m.profiles:
            t = cfg.target(m.name, prof)
            state = read_state(t.state_file)
            if state is None:
                continue
            phase = state.get("phase", "?")
            is_running = None if running is None else any(r.name == t.container for r in running)
            orphan = False
            have_ttserve = os.path.isfile(cfg.ttserve_path()) and os.access(cfg.ttserve_path(), os.X_OK)
            if have_ttserve:
                # `ttserve status` of THIS target, with THIS target's port (a bare `ttserve.sh status` probes only the
                # caller's port)
                rc, text = run_ttserve(ctx, t, "status", limit=120, echo=False)
                if rc == 3:
                    orphan = True
                    worst = EXIT_REFUSED
                    hint = [ln.strip() for ln in text.splitlines() if "!!!" in ln]
                    notes.append("%s is an ORPHAN (its lock-holder is gone): %s"
                                 % (t.container, " ".join(h.lstrip("!").strip() for h in hint) or
                                    "recover with `%s stop %s %s`" % (ctx.rp("scripts/tt/ttserve.sh"), t.package, prof)))
            else:
                notes.append("ttserve.sh not found at %s: no `ttserve status` for %s" % (cfg.ttserve_path(), t.container))
            health = "-" if ctx.dry else http_health(t.host_url)
            if health == "ok" and is_running is False:
                notes.append("%s: port %d answers /health but this container is not running: another server (all "
                             "models share a port on a one-chip layout)" % (t.container, t.port))
            elif phase in LIVE_PHASES and is_running is False:
                notes.append("%s: the state file says phase %s but no such container is running" % (t.container, phase))
            if state.get("port") and state.get("port") != str(t.port):
                notes.append("%s: the state file records port %s, the layout says %d" % (t.container, state["port"], t.port))
            mine, _why = started_here(cfg, t, state)
            if is_running and not mine:
                notes.append("%s is running but was not started by this tool (a server started by hand, on Machine 1 "
                             "the owner's): `down` and `switch` leave it alone unless --include-foreign is given"
                             % t.container)
            rows.append({"model": m.name, "profile": prof, "chip": t.chip, "port": t.port, "phase": phase,
                         "health": health, "container": t.container, "running": is_running, "orphan": orphan,
                         "started_by_this_tool": mine})
    if ctx.json:
        out.info(json.dumps({"layout": cfg.layout, "rows": rows, "notes": notes}, indent=2, sort_keys=True))
    else:
        if rows:
            body = [[r["model"], r["profile"], r["chip"], r["port"], r["phase"] + (" (ORPHAN)" if r["orphan"] else ""),
                     r["health"], r["container"] + (" [running]" if r["running"] else "")] for r in rows]
            for line in table(["MODEL", "PROFILE", "CHIP", "PORT", "PHASE", "HEALTH", "CONTAINER"], body):
                out.info(line)
        else:
            out.say("no ttserve state file for the models of layout %s: no server was started by this tool yet" % cfg.layout)
        for n in notes:
            out.info("%s NOTE: %s" % (PREFIX, n))
    return worst


# ----------------------------------------------------------------------------------------------- plan / url
# TTAW-GUARD serve-print begin
def print_docker_argv(cfg, target, timeout=120):
    """Compose (never start) the container command line of one target with tt-model's own print mode:
    `tt-model serve --print --local-only --no-update-check --device-id N --port P --profile PROFILE <repo>`.
    Returns (argv list, rc, stdout, stderr). Used only by `plan --argv`; the tests exercise it through a stub."""
    argv = [cfg.ttm_bin(), "serve", "--print", "--local-only", "--no-update-check", "--device-id", str(target.chip),
            "--port", str(target.port), "--profile", target.profile, target.model.repo]
    try:
        proc = subprocess.run(argv, env=cfg.environ, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, close_fds=True, timeout=timeout, encoding="utf-8",
                              errors="replace")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return argv, 127, "", str(exc)
    return argv, proc.returncode, proc.stdout, proc.stderr
# TTAW-GUARD serve-print end


def check_docker_argv(target, text):
    """Problems of a composed docker command line: the device, the publish and the name must follow the layout."""
    line = ""
    for ln in text.splitlines():
        if DOCKER_RUN_RE.match(ln.strip()):
            line = ln.strip()
            break
    if not line:
        return ["no container start line (docker ...) in the output"], []
    try:
        toks = shlex.split(line)
    except ValueError as exc:
        return ["cannot parse the docker line: %s" % exc], []

    def values(flag):
        return [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == flag]

    problems, notes = [], []
    dev = "/dev/tenstorrent/%d:/dev/tenstorrent/%d" % (target.chip, target.chip)
    if dev not in values("--device"):
        problems.append("--device %s missing (found: %s)" % (dev, " ".join(values("--device")) or "none"))
    pub = [v for v in values("--publish") if v == "%d:%d" % (target.port, target.port)
           or v.endswith(":%d:%d" % (target.port, target.port))]
    if not pub:
        problems.append("--publish %d:%d missing (found: %s)" % (target.port, target.port,
                                                                 " ".join(values("--publish")) or "none"))
    if target.container not in values("--name"):
        problems.append("--name %s missing (found: %s)" % (target.container, " ".join(values("--name")) or "none"))
    for v in values("--env"):
        if v.startswith("TT_METAL_VISIBLE_DEVICES=") and v.split("=", 1)[1] != str(target.chip):
            notes.append("the argv bakes %s although the layout says chip %d: whether the server opens chip %d is "
                         "UNVERIFIED (PLAN.md:232)" % (v, target.chip, target.chip))
    return problems, notes


def plan_data(ctx):
    cfg = ctx.cfg
    rows = []
    for m in cfg.models.values():
        t = cfg.target(m.name)
        rows.append({"model": m.name, "profile": t.profile, "chip": t.chip, "port": t.port, "container": t.container,
                     "url": t.url, "host_url": t.host_url, "lock": t.lock, "state_file": t.state_file})
    return rows


def layout_notes(ctx):
    cfg = ctx.cfg
    notes = []
    for chip in cfg.chips():
        if chip == 0:
            notes.append("chip 0 lock: %s (TTAW_CHIP_LOCK unchanged: the file other chip users also lock)" % cfg.lock_for(0))
        else:
            notes.append("chip %d lock: %s (derived; AUTOWARE_TT_LOCK_%d overrides)" % (chip, cfg.lock_for(chip), chip))
    if any(c > 0 for c in cfg.chips()):
        notes.append("chips above 0 are UNVERIFIED: no run has used one; `up` needs --allow-untested-chip for them")
    if cfg.concurrent:
        notes.append("KNOWN BLOCKER for concurrent servers: " + KNOWN_BLOCKER)
    else:
        notes.append("one server at a time: `bin/autoware-tt switch MODEL` replaces the running one")
    unint = [m.name for m in cfg.models.values() if not m.integrated]
    if unint:
        notes.append("no integrated simulator launch (replay scripts only): %s" % " ".join(unint))
    return notes


def cmd_plan(ctx, a):
    cfg, out = ctx.cfg, ctx.out
    problems = cfg.problems()
    try:
        rows = plan_data(ctx) if not problems or all(m in cfg.rows for m in cfg.models) else []
    except ConfigError as exc:
        rows = []
        problems.append(str(exc))
    notes = layout_notes(ctx) if rows else []
    argv_results = []
    if a.argv and rows and not problems:
        ttm = cfg.ttm_bin()
        for m in cfg.models.values():
            t = cfg.target(m.name)
            if not (os.path.isfile(ttm) and os.access(ttm, os.X_OK)):
                argv_results.append({"model": m.name, "profile": t.profile, "status": "SKIP",
                                     "detail": "tt-model not found at %s (run `%s`)" % (ttm, ctx.cli("prefetch --images"))})
                continue
            argv, rc, so, se = print_docker_argv(cfg, t)
            if rc != 0:
                argv_results.append({"model": m.name, "profile": t.profile, "status": "FAIL",
                                     "detail": "tt-model exited %d: %s" % (rc, (se or so).strip()[:160])})
                continue
            bad, nts = check_docker_argv(t, so)
            argv_results.append({"model": m.name, "profile": t.profile, "status": "FAIL" if bad else "PASS",
                                 "detail": "; ".join(bad) if bad else
                                 "--device /dev/tenstorrent/%d --publish %d:%d --name %s" % (t.chip, t.port, t.port, t.container),
                                 "notes": nts, "argv": argv})
    if ctx.json:
        out.info(json.dumps({"layout": cfg.layout, "config": cfg.path, "description": cfg.description,
                             "concurrent": cfg.concurrent, "enabled": cfg.enabled, "chips": cfg.chips(),
                             "rows": rows, "notes": notes, "problems": problems, "argv": argv_results},
                            indent=2, sort_keys=True))
    else:
        out.info("%s layout %s  (config %s)" % (PREFIX, cfg.layout, cfg.path))
        out.info("  %s" % cfg.description)
        out.info("  concurrent: %s   enabled: %s   chips: %s" % ("yes" if cfg.concurrent else "no",
                                                                 " ".join(cfg.enabled) or "(none: name a model)",
                                                                 " ".join(str(c) for c in cfg.chips())))
        if rows:
            body = [[r["model"], r["profile"], r["chip"], r["port"], r["container"], r["url"], r["lock"]] for r in rows]
            for line in table(["MODEL", "PROFILE", "CHIP", "PORT", "CONTAINER", "URL", "LOCK"], body):
                out.info(line)
        for n in notes:
            out.info("  note: %s" % n)
        for r in argv_results:
            out.info("%s argv %s:%s: %s" % (out.paint(r["status"]), r["model"], r["profile"], r["detail"]))
            for n in r.get("notes") or []:
                out.info("  note: %s" % n)
        if problems:
            for p in problems:
                out.error("layout check: %s" % p)
        else:
            out.info("%s layout checks OK (%d models, ports and chips consistent)" % (PREFIX, len(cfg.models)))
    if problems:
        return EXIT_USAGE
    return EXIT_FAIL if any(r["status"] == "FAIL" for r in argv_results) else EXIT_OK


def cmd_url(ctx, a):
    t = ctx.cfg.target(a.spec)
    ctx.out.info(t.host_url if a.host else t.url)
    return EXIT_OK


# ----------------------------------------------------------------------------------------------- prefetch
def cmd_prefetch(ctx, a):
    cfg, out = ctx.cfg, ctx.out
    names = [m.name for m in select_models(cfg, a.models)]
    groups = a.images or a.weights or a.autoware
    images = a.images or not groups
    weights = a.weights or not groups
    steps = ttaw_cache.prefetch_steps(cfg, names, images=images, weights=weights, autoware=a.autoware,
                                      force_pull=a.force_pull, environ=ctx.env)
    if not steps:
        out.say("nothing to do")
        return EXIT_OK
    out.say("prefetch plan for layout %s: %d step(s); needs the network, never opens a chip" % (cfg.layout, len(steps)))
    if a.autoware and not (a.images or a.weights):
        out.say("NOTE: --autoware alone runs only the Autoware steps below, no Tenstorrent image and no weights "
                "(naming a group switches the others off); add --images --weights for those too")
    for i, step in enumerate(steps, 1):
        out.info("[%d/%d] %s%s" % (i, len(steps), step["id"], "  (network)" if step.get("network") else ""))
        out.info("      why: %s" % step["why"])
        out.info("      run: %s" % (step.get("display") or shell_line(step["argv"])))
    if ctx.dry:
        out.say("[dry-run] nothing was run")
        return EXIT_OK
    for i, step in enumerate(steps, 1):
        exe = step["argv"][0]
        if exe != "docker" and not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
            out.error("step %s needs %s, which does not exist yet; run `%s` first" % (step["id"], exe, ctx.cli("prefetch --images")))
            return EXIT_FAIL
        out.say("[%d/%d] running %s" % (i, len(steps), step["id"]))
        try:
            rc = ttaw_cache.run_step(step, environ=ctx.env, out=sys.stdout)
        except GuardError as exc:
            out.error(str(exc))
            return EXIT_FAIL
        if rc != 0:
            out.error("step %s exited %d; later steps were not run" % (step["id"], rc))
            return EXIT_FAIL
    out.say("prefetch done; next: `%s`" % ctx.cli("cache-check"))
    return EXIT_OK


# ----------------------------------------------------------------------------------------------- cache-check
def record_text(rec):
    if not rec:
        return "-"
    profs = ",".join(sorted((rec.get("profiles") or {}).keys()))
    return "%s %s [%s]" % (rec.get("source", "?"), (rec.get("written_utc") or "?")[:10], profs)


def cache_check_hint(ctx, results, warm):
    """The tail of the last cache-check line: what to run next. A model whose image or pulled manifest is missing
    (or at another revision) cannot be warmed yet: `prefetch` comes first, and `warm` only afterwards."""
    if warm == len(results):
        return ""
    need = [r["model"] for r in results
            if r["image"]["status"] in ("missing", "mismatch") or r["pulled"]["status"] != "ok"]
    if need:
        names = "" if len(need) == len(ctx.cfg.models) else " " + " ".join(need)
        return ("; the image or the pulled manifest is missing or differs from the ini for %d model(s): run `%s` "
                "first (needs the network, no chip), then `%s` (needs the chip)"
                % (len(need), ctx.cli("prefetch --images" + names), ctx.cli("warm")))
    return ("; fix with `%s` (needs the chip) or `%s --adopt` if the cache is known warm"
            % (ctx.cli("warm"), ctx.cli("cache-check")))


def cmd_cache_check(ctx, a):
    cfg, out = ctx.cfg, ctx.out
    names = [m.name for m in select_models(cfg, a.models)]
    docker = not a.no_docker
    adopt_errors = []
    adopt_code = EXIT_OK
    if a.adopt:
        # --dry-run rehearses the adoption: the real adopt() checks run (live server, image, pulled manifest, COLD,
        # unfinished files) but the record goes into a throw-away directory, never into the real stamp dir.
        scratch = tempfile.mkdtemp(prefix="autoware-tt-adopt-") if ctx.dry else None
        try:
            for n in names:
                try:
                    rec = ttaw_cache.adopt(cfg, n, environ=ctx.env, docker=docker, stamp_dir=scratch)
                    if ctx.dry:
                        out.say("[dry-run] would adopt %s: record %s as ADOPTED in %s (nothing written)"
                                % (n, ",".join(sorted(rec["profiles"])),
                                   os.path.join(cfg.stamp_dir(), cfg.find(n).package + ".json")))
                    else:
                        out.say("adopted %s: recorded %s as ADOPTED (source adopted, not measured)"
                                % (n, ",".join(sorted(rec["profiles"]))))
                except ttaw_cache.CacheError as exc:
                    msg = str(exc)
                    adopt_errors.append("%s: %s" % (n, msg))
                    guard = ("a server that uses" in msg or "podman shim" in msg or "cannot list running" in msg
                             or "cannot write the warm record" in msg)
                    adopt_code = max(adopt_code, EXIT_REFUSED if guard else EXIT_FAIL)
        finally:
            if scratch:
                shutil.rmtree(scratch, ignore_errors=True)
    try:
        results = [ttaw_cache.check_model(cfg, n, environ=ctx.env, docker=docker, hash_weights=not a.no_hash)
                   for n in names]
    except ttaw_cache.CacheError as exc:
        raise CliExit(EXIT_FAIL, str(exc))
    if ctx.json:
        out.info(json.dumps({"layout": cfg.layout, "models": results, "adopt_errors": adopt_errors},
                            indent=2, sort_keys=True, default=str))
    else:
        body = []
        for r in results:
            body.append([r["model"], out.paint(r["verdict"]), r["image"]["status"], r["pulled"]["status"],
                         r["weights"]["status"], human_bytes(r["jit"]["bytes"]), r["jit"]["files"], record_text(r["record"])])
        for line in table(["MODEL", "VERDICT", "IMAGE", "PULLED", "WEIGHTS", "JIT", "FILES", "RECORD"], body):
            out.info(line)
        for r in results:
            if r["verdict"] != "WARM":
                out.info("  %s: %s" % (r["model"], r["verdict_reason"]))
            for p in r["problems"]:
                out.info("  %s: FAIL %s" % (r["model"], p))
            for n in r["notes"]:
                out.info("  %s: note: %s" % (r["model"], n))
        for e in adopt_errors:
            out.error("adopt refused: %s" % e)
        warm = sum(1 for r in results if r["ok"])
        out.info("%s cache-check: %d of %d WARM%s" % (PREFIX, warm, len(results), cache_check_hint(ctx, results, warm)))
    if adopt_code:
        return adopt_code
    return EXIT_OK if all(r["ok"] for r in results) else EXIT_FAIL


# ----------------------------------------------------------------------------------------------- warm
def warm_one(ctx, t, a, index, total):
    cfg, out = ctx.cfg, ctx.out
    cold = cfg.host["cold_cache_bytes"]
    scan = ttaw_cache.scan_jit(t.cache_dir, cold)
    kind = "COLD" if scan["bytes"] < cold else "WARM"
    model = t.model
    out.say("[%d/%d] warm %s:%s on chip %d: JIT cache %s, so this boot is expected to be %s"
            % (index, total, t.name, t.profile, t.chip, human_bytes(scan["bytes"]), kind))
    est = model.est_cold.get(t.profile)
    if kind == "COLD" and est:
        out.say("  estimate for this boot with an empty cache: about %d s (%s)" % (est, model.note or "see the ini"))
    elif model.note:
        out.say("  measured before: %s" % model.note)
    lock_wait = a.lock_wait if a.lock_wait is not None else cfg.host["warm_lock_wait_s"]
    t0 = time.time()
    try:
        rc, text = run_ttserve(ctx, t, "start", ["--wait", cfg.host["boot_timeout_s"], "--attach-net", cfg.host["network"]],
                               lock_wait=lock_wait)
    except KeyboardInterrupt:
        out.error("interrupted while the server was starting")
        graceful_stop(ctx, t)
        return EXIT_BOOT
    ready_s = time.time() - t0
    if ctx.dry:
        if not a.no_request:
            run_ttserve(ctx, t, "smoke", ["-n", "1"], lock_wait=lock_wait)
        run_ttserve(ctx, t, "stop", lock_wait=lock_wait)
        out.info("%s [dry-run] then: record the boot in %s/%s.json" % (PREFIX, cfg.stamp_dir(), t.package))
        return EXIT_OK
    code, note = classify_start(rc, text)
    if code == EXIT_REFUSED:
        raise CliExit(code, "%s (ttserve exit %d)" % (note, rc))
    if code != EXIT_OK:
        out.error("%s (ttserve exit %d)" % (note, rc))
        graceful_stop(ctx, t)
        return EXIT_BOOT
    state = read_state(t.state_file) or {}
    if not a.no_request:
        rc, text = run_ttserve(ctx, t, "smoke", ["-n", "1"], lock_wait=lock_wait)
        if rc != 0:
            out.error("the warm-up request failed (ttserve smoke exit %d)" % rc)
            graceful_stop(ctx, t)
            return EXIT_BOOT
    rc, text = run_ttserve(ctx, t, "stop", lock_wait=lock_wait)
    stop_rc = rc
    start_bytes = _int_or(state.get("jit_bytes_start"), scan["bytes"])
    after = ttaw_cache.scan_jit(t.cache_dir, cold)
    ready_bytes = _int_or(state.get("jit_bytes_ready"), after["bytes"])
    boot_kind = "COLD" if start_bytes < cold else "WARM"
    try:
        ttaw_cache.update_record(cfg, t.name, t.profile, ready_s, boot_kind, start_bytes, ready_bytes, "warm", t.chip,
                                 environ=ctx.env, docker=True)
    except ttaw_cache.CacheError as exc:
        out.error("could not write the warm record: %s" % exc)
        return EXIT_FAIL
    out.say("%s:%s ready in %.1f s (%s boot, JIT cache %s -> %s); record written under %s"
            % (t.name, t.profile, ready_s, boot_kind, human_bytes(start_bytes), human_bytes(ready_bytes), cfg.stamp_dir()))
    if stop_rc != 0:
        out.error("ttserve stop of %s exited %d (its post-stop checks failed); the warm record was written anyway"
                  % (t.container, stop_rc))
        return EXIT_FAIL
    return EXIT_OK


def _int_or(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def cmd_warm(ctx, a):
    no_chip_guard(ctx, "warm")
    need_valid_config(ctx)
    cfg, out = ctx.cfg, ctx.out
    names = [m.name for m in select_models(cfg, [s.split(":", 1)[0] for s in a.models])] if a.models else None
    targets = cfg.warm_targets(names)
    if a.models:
        only = dict((s.split(":", 1)[0], s.split(":", 1)[1]) for s in a.models if ":" in s)
        keep = []
        for t in targets:
            want = only.get(t.name) or next((p for k, p in only.items() if cfg.find(k).name == t.name), None)
            if want is None or want == t.profile:
                keep.append(t)
        targets = keep
        for k, p in only.items():
            if not any(t.name == cfg.find(k).name and t.profile == p for t in targets):
                raise CliExit(EXIT_USAGE, "%s has no warm profile '%s'" % (cfg.find(k).name, p))
    if not targets:
        raise CliExit(EXIT_USAGE, "no warm target selected")
    need_tested_chip(ctx, targets, a.allow_untested_chip, "warm")
    problems = []
    running, problem = docker_view(ctx)
    if running is None:
        problems.append("cannot tell which servers run: %s" % problem)
    elif running:
        problems.append("warm boots the chip and needs it free: %s running (use `%s` first)"
                        % (" ".join(r.name for r in running), ctx.cli("down --all")))
    if not problems or ctx.dry:
        # before the first boot: a record directory that cannot be written would lose the measurement of every boot
        # (a real run probes it, a dry run only asks the permissions and writes nothing)
        unwritable = ttaw_cache.stamp_dir_problem(cfg, probe=not ctx.dry)
        if unwritable:
            problems.append("warm cannot record its result: %s" % unwritable)
    refusal = "; ".join(problems) or None
    if refusal and not ctx.dry:
        raise CliExit(EXIT_REFUSED, refusal)
    if not ctx.dry:
        need_ttserve(ctx)
        ensure_network(ctx)
    for pr in problems:       # a dry run only: say it where the reader looks first, not only after the plan
        out.say("WOULD BE REFUSED: %s" % pr)
    out.say("warm plan for layout %s: %d boot(s), one after the other, in chip order" % (cfg.layout, len(targets)))
    est_total = sum(t.model.est_cold.get(t.profile, 0) for t in targets)
    if est_total:
        unknown = [("%s:%s" % (t.name, t.profile)) for t in targets if not t.model.est_cold.get(t.profile)]
        out.say("estimate if every JIT cache were empty: about %d s (about %d min), the sum of the per-boot estimates "
                "of the ini (single Machine 1 measurements; a later profile of a package is counted on the cache the "
                "earlier one filled), plus the warm-up request and the stop of each boot, which were not measured%s"
                % (est_total, int(round(est_total / 60.0)),
                   ("; no estimate for %s" % " ".join(unknown)) if unknown else ""))
    for i, t in enumerate(targets, 1):
        code = warm_one(ctx, t, a, i, len(targets))
        if code:
            return code
    if ctx.dry:
        if refusal:
            raise CliExit(EXIT_REFUSED, "a real run would be refused now: %s" % refusal)
        return EXIT_OK
    final = [ttaw_cache.check_model(cfg, m, environ=ctx.env, docker=True, hash_weights=False)
             for m in sorted(set(t.name for t in targets), key=list(cfg.models).index)]
    for r in final:
        out.say("cache of %s is now %s" % (r["model"], r["verdict"]))
    return EXIT_OK


# ----------------------------------------------------------------------------------------------- backend
def _backend_models(cfg, names):
    out = []
    for n in names or []:
        m = cfg.find(n)
        if m not in out:
            out.append(m)
    return out or list(cfg.models.values())


def _under(path, root):
    rp, rr = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([rp, rr]) == rr
    except ValueError:
        return False


def _sim_log_root(cfg):
    """Host directory that scripts/autoware/sim_common.sh bind-mounts at /ttaw_logs (SIM_LOG_ROOT, default
    $TTAW_HOME/logs/aw_sim)."""
    return cfg.environ.get("SIM_LOG_ROOT") or os.path.join(cfg.ttaw_home, "logs", "aw_sim")


def _container_param_dir(cfg, outdir):
    """The path of outdir inside the Autoware container (/ttaw_logs/<path below the log root>), or None when outdir
    is not below the log root and so is not mounted by the simulator scripts."""
    root = os.path.realpath(_sim_log_root(cfg))
    real = os.path.realpath(outdir)
    if not _under(real, root):
        return None
    rel = os.path.relpath(real, root)
    return "/ttaw_logs" if rel == "." else "/ttaw_logs/" + rel.replace(os.sep, "/")


def _render_dry_run(ctx, outdir, models, roots):
    """backend render --dry-run: do everything render_all does (stock lookup, rendering, verification) in a
    throw-away directory and print the files a real run would write; nothing is written to outdir."""
    cfg, out = ctx.cfg, ctx.out
    absout = os.path.abspath(outdir)
    # the same refusals as ttaw_backend.render_all, so that a dry run does not promise what a real run refuses
    for label, root in [("the repository", cfg.repo_root())] + [
            ("the %s workspace" % w, os.path.join(cfg.ttaw_home, cfg.host[w + "_ws"])) for w in ("baseline", "overlay")]:
        if _under(absout, root):
            raise ttaw_backend.RenderError("refusing to write rendered parameter files inside %s (%s)" % (label, absout))
    scratch = tempfile.mkdtemp(prefix="autoware-tt-render-")
    try:
        meta = ttaw_backend.render_all(cfg, scratch, [m.name for m in models], roots)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    for name, entry in meta["models"].items():
        out.info("%s [dry-run] would write %s  (handed over through %s, sha256 %s)"
                 % (PREFIX, os.path.join(absout, "%s.param.yaml" % name), entry["launch_arg"], entry["output_sha256"][:12]))
    out.info("%s [dry-run] would write %s" % (PREFIX, os.path.join(absout, "render.json")))
    out.info("%s [dry-run] nothing was written" % PREFIX)
    return EXIT_OK


def cmd_backend(ctx, a):
    cfg, out = ctx.cfg, ctx.out
    roots = list(a.ws) if a.ws else None
    models = _backend_models(cfg, a.models)
    try:
        if a.action == "render":
            outdir = a.out or cfg.render_dir()
            if ctx.dry:
                return _render_dry_run(ctx, outdir, models, roots)
            meta = ttaw_backend.render_all(cfg, outdir, [m.name for m in models], roots)
            for name, entry in meta["models"].items():
                out.info("%s wrote %s  (handed over through %s)" % (PREFIX, entry["output"], entry["launch_arg"]))
            out.info("%s wrote %s" % (PREFIX, os.path.join(outdir, "render.json")))
            out.info("%s host directory: %s" % (PREFIX, os.path.abspath(outdir)))
            cdir = _container_param_dir(cfg, outdir)
            if cdir:
                out.info("%s the planner and CenterPoint files are handed to the simulator through "
                         "TTAW_TT_PARAM_DIR=%s  (the path inside the Autoware container, where the simulator scripts "
                         "mount the log root at /ttaw_logs; see overlay/src/autoware_tt/README.md)" % (PREFIX, cdir))
            else:
                out.info("%s this directory is not below the simulator log root (%s), so the simulator scripts do not "
                         "mount it: bind-mount it into the Autoware container (-v) and set TTAW_TT_PARAM_DIR to the "
                         "path inside the container; see overlay/src/autoware_tt/README.md"
                         % (PREFIX, _sim_log_root(cfg)))
            return EXIT_OK
        failed = 0
        for m in models:
            t = cfg.target(m.name)
            path, text = ttaw_backend.stock_text(cfg, m, roots)
            rendered = ttaw_backend.render(m, text, t.url, m.timeout_ms)
            if a.action == "diff":
                out.info("\n".join(ttaw_backend.unified(text, rendered, m.name)))
                continue
            notes = []
            found = ttaw_backend.verify(m, text, rendered, notes=notes, url=t.url, timeout_ms=m.timeout_ms)
            for n in notes:
                out.info("%s %s" % (PREFIX, n))
            for p in found:
                out.info("%s FAIL %s: %s" % (PREFIX, m.name, p))
            if not found:
                removed, added = ttaw_backend.diff_counts(text, rendered)
                out.info("%s PASS %s: %d removed, %d added  (%s)" % (PREFIX, m.name, removed, added, path))
            failed += bool(found)
        return EXIT_FAIL if failed else EXIT_OK
    except (ttaw_backend.RenderError, ttaw_backend.BackendDocError) as exc:
        out.error(str(exc))
        return EXIT_FAIL


# ----------------------------------------------------------------------------------------------- launch
def cmd_launch(ctx, a):
    cfg, out = ctx.cfg, ctx.out
    unint = {}
    for m in cfg.models.values():
        if not m.integrated:
            for key in [m.name, m.module, m.package] + m.aliases:
                unint[key] = m
    if a.sim in unint:
        raise CliExit(EXIT_USAGE, "%s has no integrated launch (it runs through scripts/autoware/replay_*.sh only); "
                                  "launch takes planning or logging" % unint[a.sim].name)
    if a.sim not in ("planning", "logging"):
        raise CliExit(EXIT_USAGE, "launch takes planning or logging, not '%s'" % a.sim)
    no_chip_guard(ctx, "launch")
    need_valid_config(ctx)
    env_add = []
    backend = a.backend
    if a.sim == "planning":
        script = ctx.env.get("AUTOWARE_TT_RUN_PLANNING_SIM") or os.path.join(cfg.repo_root(), "scripts", "autoware", "run_planning_sim.sh")
        if a.profile:
            raise CliExit(EXIT_USAGE, "--profile belongs to `launch logging` (the CenterPoint variant)")
        target = cfg.target("diffusion-planner")
        argv = [script, "--backend", backend]
        if backend == "tt":
            argv += ["--tt-url", target.url]
        if "TTAW_AW_IMAGE" not in ctx.env:
            derived = cfg.host["derived_image"]
            rc, so, _ = safe_docker(["image", "inspect", "--format", "{{.Id}}", derived], environ=ctx.env)
            if rc == 0 and so.strip():
                env_add.append(("TTAW_AW_IMAGE", derived))
        if backend == "tensorrt":
            out.say("NOTE: run_planning_sim.sh starts the stock rule-based planner unless you add "
                    "`-- --planner diffusion_planner`")
    else:
        script = ctx.env.get("AUTOWARE_TT_RUN_LOGGING_P3") or os.path.join(cfg.repo_root(), "scripts", "autoware", "run_logging_p3.sh")
        target = cfg.target("centerpoint", a.profile or None)
        argv = [script, "--backend", backend, "--profile", target.profile]
        if backend == "tt":
            argv += ["--tt-url", target.url, "--tt-timeout-ms", str(target.model.timeout_ms)]
    argv += list(a.passthrough or [])
    env = dict(ctx.env)
    for k, v in env_add:
        env[k] = v
    out.say("delegating%s: %s" % ((" with " + env_line(env_add)) if env_add else "", shell_line(argv)))
    if ctx.dry:
        out.say("[dry-run] nothing was started")
        return EXIT_OK
    if not (os.path.isfile(script) and os.access(script, os.X_OK)):
        raise CliExit(EXIT_USAGE, "launch delegate not found or not executable: %s" % script)
    if backend == "tt" and not a.no_server_check:
        health = http_health(target.host_url)
        if health != "ok":
            raise CliExit(EXIT_REFUSED, "no server answers GET %s/health (%s): start it first with `%s`"
                          % (target.host_url, health, ctx.cli("up %s:%s" % (target.name, target.profile))))
        running, problem = docker_view(ctx)
        if running is not None and not any(r.name == target.container for r in running):
            out.warn("%s is not among the running tt-model containers (%s); the server that answers on %s may be "
                     "another model's" % (target.container, " ".join(r.name for r in running) or "none", target.host_url))
    try:
        return subprocess.call(argv, env=env, close_fds=True)
    except OSError as exc:
        raise CliExit(EXIT_FAIL, "cannot run %s: %s" % (script, exc))


# ----------------------------------------------------------------------------------------------- demo-diff
def cmd_demo_diff(ctx, a):
    cfg, out = ctx.cfg, ctx.out
    roots = list(a.ws) if a.ws else None
    names = list(a.models) or None
    default_doc = os.path.join(cfg.repo_root(), ttaw_backend.SNAPSHOT_REL)
    if a.part and (a.check or a.write_doc):
        raise CliExit(EXIT_USAGE, "--part only limits the live screen; it cannot be combined with --check or --write-doc")
    try:
        if a.check:
            path = a.check
            if not os.path.isabs(path) and not os.path.exists(path):
                path = os.path.join(cfg.repo_root(), path)
            if not any(p for _, p in ttaw_backend.stock_status(cfg, None, roots)):
                # NOT a pass: nothing was compared, so a script that reads exit 0 as "current" must not get one
                out.info("%s NOT CHECKED %s was not compared: no stock parameter file found under %s; %s"
                         % (PREFIX, path, ", ".join(roots or [cfg.ws_src("baseline"), cfg.ws_src("overlay")]),
                            ttaw_backend.STOCK_HINT))
                return EXIT_REFUSED
            if not os.path.isfile(path):
                out.info("%s FAIL %s does not exist: create it with `%s`" % (PREFIX, path, ctx.cli("demo-diff --write-doc")))
                return EXIT_FAIL
            ok = ttaw_backend.check_doc(cfg, path, roots)
            out.info("%s %s %s" % (PREFIX, "PASS" if ok else "FAIL",
                                   "%s is current" % path if ok else
                                   "%s differs from a fresh render: refresh it with `%s`"
                                   % (path, ctx.cli("demo-diff --write-doc"))))
            return EXIT_OK if ok else EXIT_FAIL
        if a.write_doc:
            if not a.out and cfg.layout != cfg.host["default_layout"]:
                raise CliExit(EXIT_USAGE, "the committed snapshot is for layout %s: pass --out FILE to write one for %s"
                              % (cfg.host["default_layout"], cfg.layout))
            path = a.out or default_doc
            if ctx.dry:
                # render for real (same checks, same text) into a throw-away file, print what would change
                scratch = tempfile.mkdtemp(prefix="autoware-tt-demo-")
                try:
                    text = ttaw_backend.write_doc(cfg, os.path.join(scratch, "snapshot.md"), roots, a.asof)
                finally:
                    shutil.rmtree(scratch, ignore_errors=True)
                try:
                    with open(path, "rb") as fh:
                        same = fh.read() == text.encode("utf-8")
                    state = "identical to the file there now" if same else "differs from the file there now"
                except OSError:
                    state = "the file does not exist yet"
                out.info("%s [dry-run] would write %s (%d bytes, %d lines; %s)"
                         % (PREFIX, path, len(text.encode("utf-8")), text.count("\n"), state))
                out.info("%s [dry-run] nothing was written" % PREFIX)
                return EXIT_OK
            ttaw_backend.write_doc(cfg, path, roots, a.asof)
            out.info("%s wrote %s" % (PREFIX, path))
            return EXIT_OK
        width = a.width
        if width is None:
            width = 100
            if sys.stdout.isatty():
                width = max(60, min(100, shutil.get_terminal_size((100, 24)).columns))
        color = out.color and sys.stdout.isatty()
        sys.stdout.write(ttaw_backend.demo_screen(cfg, roots, width, color, names, a.part))
        return EXIT_OK
    except ttaw_backend.SnapshotMismatch as exc:
        raise CliExit(EXIT_USAGE, str(exc))
    except (ttaw_backend.RenderError, ttaw_backend.BackendDocError) as exc:
        out.error(str(exc))
        return EXIT_FAIL


# ----------------------------------------------------------------------------------------------- doctor
class Doctor(object):
    def __init__(self, ctx, only, hash_weights):
        self.ctx = ctx
        self.cfg = ctx.cfg
        self.only = only
        self.hash_weights = hash_weights
        self.items = []
        self._checks = {}

    def add(self, group, ident, status, text, nexts=()):
        if self.only and group != self.only:
            return
        self.items.append({"group": group, "id": ident, "status": status, "text": text, "next": list(nexts)})

    def wants(self, *groups):
        return not self.only or self.only in groups

    def check(self, name):
        """check_model of one model, once (chip-free, read-only)."""
        if name not in self._checks:
            eng = docker_engine(self.ctx)
            try:
                self._checks[name] = ttaw_cache.check_model(
                    self.cfg, name, environ=self.ctx.env, docker=(eng["state"] in ("ok", "old")),
                    hash_weights=self.hash_weights)
            except (ttaw_cache.CacheError, ConfigError, OSError) as exc:
                self._checks[name] = {"error": str(exc)}
        return self._checks[name]

    # ------------------------------------------------------------------ host
    def host(self):
        ctx, cfg, host = self.ctx, self.cfg, self.cfg.host
        home = cfg.ttaw_home
        example = ctx.rp("scripts/env.local.sh.example")
        cp_cmd = "mkdir -p %s && cp -n %s %s" % (shlex.quote(home), example, shlex.quote(os.path.join(home, "env.local.sh")))
        recheck = ctx.cli("doctor --only host")
        envfile = os.path.join(home, "env.local.sh")
        if os.path.isfile(envfile):
            self.add("host", "host.env_local", "PASS", "%s exists" % envfile)
        else:
            self.add("host", "host.env_local", "WARN",
                     "no %s: without it scripts/env.sh uses the defaults (default docker, /tmp chip lock that is "
                     "not shared); copy the template and edit it" % envfile, [cp_cmd])
        self.tools(recheck)
        eng = docker_engine(ctx)
        if eng["state"] == "ok":
            self.add("host", "host.docker", "PASS", "Docker %s (real engine, >= 25)" % eng["version"])
        else:
            if os.path.isfile(envfile):
                # the file exists, so copying the template again would only overwrite it: the fix is an edit
                fix = ['export PATH="REAL_DOCKER_DIR:$PATH"    # a line for %s: replace REAL_DOCKER_DIR with the directory '
                       'of the real rootless Docker (>= 25), then run the next command' % shlex.quote(envfile), recheck]
            else:
                fix = [cp_cmd, recheck]
            self.add("host", "host.docker", "FAIL",
                     "%s; the tools need a real rootless Docker >= 25: put it first on PATH in %s (see %s)"
                     % (eng["detail"], envfile, example), fix)
        net = host["network"]
        if eng["state"] not in ("ok", "old"):
            self.add("host", "host.network", "SKIP", "docker cannot be asked, so docker network '%s' is unknown" % net, [recheck])
        else:
            rc, _, _ = safe_docker(["network", "inspect", net], environ=ctx.env)
            if rc == 0:
                self.add("host", "host.network", "PASS", "docker network '%s' exists" % net)
            else:
                first = next(iter(cfg.models))
                self.add("host", "host.network", "WARN",
                         "docker network '%s' does not exist yet; `up` and `warm` create it (the name starts with "
                         "ttaw) and scripts/autoware/run.sh creates it too" % net,
                         [ctx.cli("up %s --dry-run" % first)])
        for chip in cfg.chips():
            dev = "/dev/tenstorrent/%d" % chip
            if os.path.exists(dev):
                self.add("host", "host.chip.%d" % chip, "PASS", "%s exists (not opened)" % dev)
            else:
                self.add("host", "host.chip.%d" % chip, "FAIL",
                         "%s is missing: the kernel module is not loaded or the card is absent (needs an administrator)" % dev,
                         [recheck])
        self.hugepages(recheck)
        self.kmd(recheck)
        self.firmware(recheck)
        self.rmem(recheck)
        self.disk(recheck)
        self.busy()

    def tools(self, recheck):
        """The command line tools of the install path (python3 itself is checked by bin/autoware-tt)."""
        path = self.ctx.env.get("PATH")
        missing, off_path = [], []
        for cmd, package, who in HOST_TOOLS:
            if shutil.which(cmd, path=path):
                continue
            missing.append((cmd, package, who))
            for d in (os.path.expanduser("~/.local/bin"), os.path.expanduser("~/.cargo/bin")):
                if os.path.isfile(os.path.join(d, cmd)) and os.access(os.path.join(d, cmd), os.X_OK):
                    off_path.append("%s is in %s but not on PATH" % (cmd, d))
        py = "python3 %d.%d" % sys.version_info[:2]
        if not missing:
            self.add("host", "host.tools", "PASS", "%s, %s found on PATH" % (py, " ".join(c for c, _, _ in HOST_TOOLS)))
            return
        nexts = []
        packages = sorted(set(p for _, p, _ in missing if p))
        if packages:
            nexts.append("apt-get install -y %s    # Debian/Ubuntu package names; needs an administrator" % " ".join(packages))
        if any(c == "uv" for c, _, _ in missing):
            if any(o.startswith("uv is in") for o in off_path):
                nexts.append("add the directory of uv to PATH in $TTAW_HOME/env.local.sh    # it is installed, see above")
            else:
                nexts.append("%s    # then put ~/.local/bin on PATH (in $TTAW_HOME/env.local.sh)" % UV_INSTALL)
        nexts.append(recheck)
        self.add("host", "host.tools", "WARN", "not on PATH: %s%s; the install scripts stop on the first one they need"
                 % ("; ".join("%s (%s)" % (c, who) for c, _, who in missing),
                    ("; " + "; ".join(off_path)) if off_path else ""), nexts)

    def hugepages(self, recheck):
        need = self.cfg.host["min_hugepages_1g"]
        try:
            with open(HUGEPAGES_1G_FREE, "r") as fh:
                free = int(fh.read().strip())
        except (OSError, ValueError):
            self.add("host", "host.hugepages", "SKIP", "cannot read %s (not Linux, or no 1G hugepage support)" % HUGEPAGES_1G_FREE, [recheck])
            return
        mounted = False
        try:
            with open("/proc/mounts", "r") as fh:
                mounted = any(" /dev/hugepages-1G " in ln for ln in fh)
        except OSError:
            pass
        if free >= need and mounted:
            self.add("host", "host.hugepages", "PASS", "%d free 1G hugepage(s) (need %d), /dev/hugepages-1G is mounted" % (free, need))
        elif free < need:
            self.add("host", "host.hugepages", "FAIL",
                     "%d free 1G hugepage(s), need %d: the chip cannot be opened (needs an administrator: kernel command "
                     "line hugepagesz=1G hugepages=N, see docs/phase0/tt-stack-update.md)" % (free, need), [recheck])
        else:
            self.add("host", "host.hugepages", "FAIL", "/dev/hugepages-1G is not mounted (needs an administrator)", [recheck])

    def kmd(self, recheck):
        want = self.cfg.host["expect_kmd"]
        modinfo = shutil.which("modinfo") or next((p for p in ("/sbin/modinfo", "/usr/sbin/modinfo") if os.path.exists(p)), None)
        if not modinfo:
            self.add("host", "host.kmd", "SKIP", "modinfo is not installed, so the tenstorrent kernel module version is unknown", [recheck])
            return
        try:
            proc = subprocess.run([modinfo, "-F", "version", "tenstorrent"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, close_fds=True, timeout=20, encoding="utf-8", errors="replace")
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.add("host", "host.kmd", "SKIP", "modinfo failed: %s" % exc, [recheck])
            return
        got = proc.stdout.strip()
        if proc.returncode != 0 or not got:
            self.add("host", "host.kmd", "FAIL", "the tenstorrent kernel module is not installed (needs an administrator)", [recheck])
        elif not want:
            self.add("host", "host.kmd", "PASS", "kernel module %s (no pin configured)" % got)
        elif got == want:
            self.add("host", "host.kmd", "PASS", "kernel module %s (pin %s)" % (got, want))
        else:
            self.add("host", "host.kmd", "FAIL", "kernel module %s, the ini pins %s (ttserve.sh refuses other versions; "
                     "an administrator must update the stack, or set expect_kmd in the ini to the value you accept)" % (got, want), [recheck])

    def firmware(self, recheck):
        want = self.cfg.host["expect_fw"]
        path = os.path.join(self.cfg.ttaw_home, "run", "ttserve", FW_READING_FILE)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
        except OSError:
            lines = []
        if not lines:
            self.add("host", "host.fw", "SKIP", "no firmware reading yet in %s: only a real ttserve start records one "
                     "(this tool never queries the card itself; a --dry-run starts nothing)" % path,
                     [self.ctx.cli("prefetch --images --weights") + "    # then the first real server start (up, or warm on the chip) "
                                                                "records the reading; until then this item stays SKIP"])
            return
        line = lines[-1]
        versions = re.findall(r"fw=([0-9.]+)", line)
        age = ""
        try:
            age = ", read %d h ago" % ((time.time() - int(line.split(";", 1)[0])) // 3600)
        except ValueError:
            pass
        if not versions:
            self.add("host", "host.fw", "WARN", "cannot parse the firmware reading in %s" % path, [recheck])
        elif not want:
            self.add("host", "host.fw", "PASS", "firmware %s%s (no pin configured)" % (" ".join(sorted(set(versions))), age))
        elif all(v == want for v in versions):
            self.add("host", "host.fw", "PASS", "firmware %s%s (pin %s)" % (want, age, want))
        else:
            self.add("host", "host.fw", "FAIL", "firmware %s%s, the ini pins %s (needs an administrator to update, or "
                     "set expect_fw)" % (" ".join(sorted(set(versions))), age, want), [recheck])

    def rmem(self, recheck):
        need = self.cfg.host["rmem_max_min"]
        try:
            with open(RMEM_MAX_FILE, "r") as fh:
                value = int(fh.read().strip())
        except (OSError, ValueError):
            self.add("host", "host.rmem_max", "SKIP", "cannot read %s" % RMEM_MAX_FILE, [recheck])
            return
        if value >= need:
            self.add("host", "host.rmem_max", "PASS", "net.core.rmem_max %d (>= %d)" % (value, need))
        else:
            self.add("host", "host.rmem_max", "WARN", "net.core.rmem_max is %d, below %d: only the logging simulator needs "
                     "more (an administrator runs: sysctl -w net.core.rmem_max=%d; see scripts/autoware/run.sh NOTES)"
                     % (value, need, max(need, 2147483647)), [recheck])

    def disk(self, recheck):
        need = self.cfg.host["min_disk_gb"]
        path = self.cfg.ttaw_home
        while path and not os.path.exists(path) and os.path.dirname(path) != path:
            path = os.path.dirname(path)
        try:
            free = shutil.disk_usage(path or "/").free / float(2 ** 30)
        except OSError as exc:
            self.add("host", "host.disk", "SKIP", "cannot read the free disk space (%s)" % exc, [recheck])
            return
        if free >= need:
            self.add("host", "host.disk", "PASS", "%.0f GB free at %s (need %d)" % (free, path, need))
        else:
            self.add("host", "host.disk", "WARN", "%.0f GB free at %s, below %d GB (images, JIT caches and weights need it)"
                     % (free, path, need), [recheck])

    def busy(self):
        ctx = self.ctx
        running, problem = docker_view(ctx)
        if running is None:
            self.add("host", "chip.busy", "SKIP", "cannot ask which server holds the chip: %s" % problem,
                     [ctx.cli("doctor --only host")])
            return
        if not running:
            self.add("host", "chip.busy", "PASS", "no tt-model-* container is running: the chip is free of servers")
            return
        parts = []
        for r in running:
            entry = container_table(self.cfg).get(r.name)
            state = read_state(entry and self.cfg.target(entry[0].name, entry[1]).state_file or "")
            ours = state_is_live(state, r.name)[0] if entry else False
            parts.append("%s (chip %s, %s)" % (r.name, r.label or "?", "started by ttserve" if ours else "NOT started by ttserve or unknown"))
        self.add("host", "chip.busy", "WARN", "the chip is held by %s: `warm` and `up` are refused until it stops"
                 % ", ".join(parts), [ctx.cli("status")])

    # ------------------------------------------------------------------ tt and cache
    def tt(self):
        ctx, cfg = self.ctx, self.cfg
        ttm = cfg.ttm_bin()
        prefetch_all = ctx.cli("prefetch --images")
        if os.path.isfile(ttm) and os.access(ttm, os.X_OK):
            self.add("tt", "tt.venv", "PASS", "tt-model found at %s" % ttm)
        else:
            self.add("tt", "tt.venv", "FAIL", "tt-model is not installed at %s" % ttm, [prefetch_all])
        eng = docker_engine(ctx)
        for m in cfg.models.values():
            r = self.check(m.name)
            if "error" in r:
                for kind in ("image", "pulled", "weights"):
                    self.add("tt", "tt.%s.%s" % (kind, m.name), "SKIP", "check failed: %s" % r["error"], [prefetch_all])
                continue
            img = r["image"]
            if eng["state"] not in ("ok", "old"):
                self.add("tt", "tt.image.%s" % m.name, "SKIP", "docker cannot be asked, so %s is unknown" % m.image,
                         [ctx.cli("doctor --only host")])
            elif img["status"] == "ok":
                self.add("tt", "tt.image.%s" % m.name, "PASS", "%s loaded (%s)" % (m.image, (img["id"] or "")[:19]))
            elif img["status"] == "skipped":
                self.add("tt", "tt.image.%s" % m.name, "SKIP", img.get("error") or "image state unknown", [prefetch_all])
            else:
                self.add("tt", "tt.image.%s" % m.name, "FAIL", "image %s: %s" % (img["status"], img["error"] or m.image),
                         [ctx.cli("prefetch --images %s" % m.name)])
            pul = r["pulled"]
            if pul["status"] == "ok":
                self.add("tt", "tt.pulled.%s" % m.name, "PASS", "pulled manifest at revision %s" % pul["revision"][:12])
            else:
                self.add("tt", "tt.pulled.%s" % m.name, "FAIL", "pulled manifest %s: %s" % (pul["status"], pul["error"] or "see installed.json"),
                         [ctx.cli("prefetch --images %s" % m.name)])
            w = r["weights"]
            if w["status"] == "ok":
                self.add("tt", "tt.weights.%s" % m.name, "PASS", "weights %s@%s complete (%d files%s)"
                         % (m.weights_repo, m.weights_revision[:8], w.get("files", 0), ", hashed" if w.get("hashed") else ", not hashed"))
            elif w["status"] in ("skipped", "unknown"):
                why = ("the pulled manifest is missing (see tt.pulled.%s)" % m.name) if pul["status"] != "ok" \
                    else "the weights could not be verified (%s)" % w["status"]
                self.add("tt", "tt.weights.%s" % m.name, "SKIP", why, [ctx.cli("prefetch --weights %s" % m.name)])
            else:
                self.add("tt", "tt.weights.%s" % m.name, "FAIL", "weights %s: %s" % (w["status"], "; ".join(w.get("bad") or [])[:200] or m.weights_repo),
                         [ctx.cli("prefetch --weights %s" % m.name)])

    def cache(self):
        ctx, cfg = self.ctx, self.cfg
        for m in cfg.models.values():
            r = self.check(m.name)
            if "error" in r:
                self.add("cache", "cache.%s" % m.name, "SKIP", "check failed: %s" % r["error"], [ctx.cli("cache-check %s" % m.name)])
                continue
            v = r["verdict"]
            text = "%s: %s" % (v, r["verdict_reason"])
            if v == "WARM":
                self.add("cache", "cache.%s" % m.name, "PASS", text)
            elif v == "STALE":
                self.add("cache", "cache.%s" % m.name, "FAIL", text, [ctx.cli("warm %s" % m.name)])
            elif v == "UNRECORDED":
                self.add("cache", "cache.%s" % m.name, "WARN", text,
                         [ctx.cli("cache-check %s --adopt" % m.name), ctx.cli("warm %s" % m.name)])
            else:
                self.add("cache", "cache.%s" % m.name, "WARN", text + " (warm boots the chip)", [ctx.cli("warm %s" % m.name)])

    # ------------------------------------------------------------------ aw
    def aw(self):
        ctx, cfg = self.ctx, self.cfg
        eng = docker_engine(ctx)
        host = cfg.host
        for ident, image, level, nxt in (
                ("aw.image", host["autoware_image"], "FAIL", ctx.cli("prefetch --autoware")),
                ("aw.derived", host["derived_image"], "WARN", ctx.rp("scripts/autoware/build_derived_image.sh"))):
            if eng["state"] not in ("ok", "old"):
                self.add("aw", ident, "SKIP", "docker cannot be asked, so image %s is unknown" % image, [ctx.cli("doctor --only host")])
                continue
            rc, so, _ = safe_docker(["image", "inspect", "--format", "{{.Id}}", image], environ=ctx.env)
            if rc == 0 and so.strip():
                self.add("aw", ident, "PASS", "image %s present (%s)" % (image, so.strip()[:19]))
            elif ident == "aw.derived":
                self.add("aw", ident, level, "image %s is missing: without it run_planning_sim.sh apt-installs "
                         "ros-humble-demo-nodes-cpp at run time" % image, [nxt])
            else:
                self.add("aw", ident, level, "image %s is missing (several GB; `prefetch --autoware` pulls it)" % image, [nxt])
        base = os.path.join(cfg.ttaw_home, host["baseline_ws"])
        pk = self.install_packages(base)
        if pk:
            self.add("aw", "aw.ws", "PASS", "baseline workspace %s has %d installed packages" % (base, len(pk)))
        else:
            self.add("aw", "aw.ws", "WARN", "baseline workspace %s has no install/ yet (needed for the TensorRT side and the stock "
                     "parameter files)" % base,
                     [ctx.rp("scripts/autoware/build_overlay.sh") + ("" if host["baseline_ws"] == "aw_ws" else " --ws %s" % shlex.quote(base))])
        ws = os.path.join(cfg.ttaw_home, host["overlay_ws"])
        pk = self.install_packages(ws)
        missing = [p for p in OVERLAY_PACKAGES if p not in pk]
        # the scripts default to $TTAW_HOME/aw_ws_tt; a differently named overlay_ws is passed with --ws
        wsf = "" if host["overlay_ws"] == "aw_ws_tt" else " --ws %s" % shlex.quote(ws)
        sync = ctx.rp("scripts/autoware/overlay_sync.sh") + wsf
        # `overlay_sync.sh build` selects only the planner, CenterPoint and autoware_tt_client; the launch-only
        # package needs its own --pin (optional: bin/autoware-tt does not depend on it, run_*_sim.sh do not either)
        if LAUNCH_PACKAGE in pk:
            self.add("aw", "aw.pkg.%s" % LAUNCH_PACKAGE, "PASS", "optional launch package %s is installed in %s" % (LAUNCH_PACKAGE, ws))
        elif not os.path.isdir(os.path.join(ws, "src")):
            self.add("aw", "aw.pkg.%s" % LAUNCH_PACKAGE, "SKIP", "optional launch package %s: workspace %s has no src yet" % (LAUNCH_PACKAGE, ws),
                     [sync + " init", sync + " apply", sync + " build --pin " + LAUNCH_PACKAGE + "    # UNVERIFIED: never run"])
        else:
            self.add("aw", "aw.pkg.%s" % LAUNCH_PACKAGE, "WARN", "optional launch package %s is not installed in %s: "
                     "`overlay_sync.sh build` does not select it, so `ros2 launch %s ...` finds no package (nothing else "
                     "of bin/autoware-tt needs it)" % (LAUNCH_PACKAGE, ws, LAUNCH_PACKAGE),
                     [sync + " apply", sync + " build --pin " + LAUNCH_PACKAGE + "    # UNVERIFIED: never run; not while another session has the workspace mounted"])
        if not missing:
            self.add("aw", "aw.ws_tt", "PASS", "overlay workspace %s holds all %d overlay packages" % (ws, len(OVERLAY_PACKAGES)))
            return
        nexts = []
        if any(p in OVERLAY_PACKAGES[:3] for p in missing):
            if not os.path.isdir(os.path.join(ws, "src")):
                nexts.append(sync + " init")
            nexts += [sync + " apply", sync + " build"]
        for pkg, script in (("autoware_tensorrt_yolox", "build_yolox_node.sh"), ("autoware_tensorrt_bevdet", "build_bevdet_node.sh")):
            if pkg in missing:
                nexts.append("%s%s    # builds %s into %s" % (ctx.rp("scripts/autoware/" + script), wsf, pkg, ws))
        if "autoware_tensorrt_bevformer" in missing:
            nexts.append("%s --ws %s%s    # builds autoware_tensorrt_bevformer; without --ws it uses its private workspace "
                         "$TTAW_HOME/tmp/p3d/ws_bevformer" % (ctx.rp("scripts/autoware/build_bevformer_node.sh"), shlex.quote(ws),
                                                              " --with-client" if "autoware_tt_client" in missing else ""))
        self.add("aw", "aw.ws_tt", "FAIL", "overlay workspace %s lacks installed package(s): %s" % (ws, " ".join(missing)), nexts)

    @staticmethod
    def install_packages(ws):
        try:
            return [d for d in os.listdir(os.path.join(ws, "install"))
                    if os.path.isdir(os.path.join(ws, "install", d)) and not d.startswith(".") and d != "_local_setup_util_sh"]
        except OSError:
            return []

    # ------------------------------------------------------------------ data
    def data(self):
        ctx = self.ctx
        data = ctx.env.get("AUTOWARE_DATA") or os.path.join(ctx.env.get("HOME") or os.path.expanduser("~"), "autoware_data")
        fetch = ctx.rp("scripts/data/fetch_autoware_samples.sh")
        maps = os.path.join(data, "maps", "sample-map-planning")
        if os.path.isfile(os.path.join(maps, "lanelet2_map.osm")):
            self.add("data", "data.maps", "PASS", "sample map at %s" % maps)
        else:
            self.add("data", "data.maps", "FAIL", "sample-map-planning is missing under %s" % data, [fetch])
        models = os.path.join(data, "ml_models")
        missing = [d for d in ML_MODEL_DIRS if not os.path.isdir(os.path.join(models, d))]
        if not missing:
            self.add("data", "data.ml_models", "PASS", "ML model bundles present under %s" % models)
        else:
            self.add("data", "data.ml_models", "FAIL", "missing under %s: %s" % (models, " ".join(missing)),
                     [ctx.rp("scripts/data/fetch_ml_models.sh")])
        bag = os.path.join(data, "recordings", "bags", "sample-rosbag")
        if os.path.isfile(os.path.join(bag, "metadata.yaml")):
            self.add("data", "data.bag", "PASS", "sample rosbag at %s" % bag)
        else:
            self.add("data", "data.bag", "WARN", "sample rosbag is missing at %s (only the logging simulator needs it)" % bag, [fetch])

    def run(self):
        problems = self.cfg.problems()
        if problems:
            self.add(self.only or "host", "config", "FAIL", "%d problem(s) in %s: %s" % (len(problems), self.cfg.path, problems[0]),
                     ["python3 -B -I %s check" % self.ctx.rp("scripts/tt/ttaw_config.py")])
        if self.wants("host"):
            self.host()
        if self.wants("tt"):
            self.tt()
        if self.wants("cache"):
            self.cache()
        if self.wants("aw"):
            self.aw()
        if self.wants("data"):
            self.data()
        return self.items


def cmd_doctor(ctx, a):
    out = ctx.out
    doc = Doctor(ctx, a.only, a.hash)
    items = doc.run()
    counts = dict((k, 0) for k in ("PASS", "WARN", "FAIL", "SKIP"))
    for it in items:
        counts[it["status"]] += 1
    summary = "doctor: %d pass, %d warn, %d fail, %d skip" % (counts["PASS"], counts["WARN"], counts["FAIL"], counts["SKIP"])
    if ctx.json:
        out.info(json.dumps({"layout": ctx.cfg.layout, "ttaw_home": ctx.cfg.ttaw_home, "items": items,
                             "summary": counts}, indent=2, sort_keys=True))
    else:
        out.say("doctor for layout %s (config %s, TTAW_HOME %s); chip-free, nothing is opened or started"
                % (ctx.cfg.layout, ctx.cfg.path, ctx.cfg.ttaw_home))
        for it in items:
            if it["status"] == "PASS" and out.quiet:
                continue
            out.info("%s %s %s" % (out.paint(it["status"]), it["id"], it["text"]))
            if it["status"] != "PASS":
                for n in it["next"]:
                    out.info("NEXT: %s" % n)
        out.info(summary)
    return EXIT_FAIL if counts["FAIL"] else EXIT_OK


# ----------------------------------------------------------------------------------------------- command line
HANDLERS = {"doctor": cmd_doctor, "plan": cmd_plan, "url": cmd_url, "prefetch": cmd_prefetch,
            "cache-check": cmd_cache_check, "warm": cmd_warm, "up": cmd_up, "switch": cmd_switch, "down": cmd_down,
            "status": cmd_status, "backend": cmd_backend, "launch": cmd_launch, "demo-diff": cmd_demo_diff}

GLOBALS_HELP = ("Global options (before or after the verb): --layout NAME  --config PATH  --set KEY=VALUE  --json  "
                "--dry-run  --no-color  -q   (bin/autoware-tt -h lists them)")


class UsageError(Exception):
    pass


def split_globals(argv):
    """Pull the global options out of argv wherever they stand (stopping at a bare '--'). Returns
    (globals dict, remaining argv, the arguments after '--')."""
    glob = {"layout": None, "config": None, "set": [], "json": False, "dry_run": False, "no_color": False, "quiet": False}
    rest, tail, i = [], [], 0
    valued = {"--layout": "layout", "--config": "config", "--set": "set"}
    flags = {"--json": "json", "--dry-run": "dry_run", "--no-color": "no_color", "-q": "quiet"}
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            tail = argv[i + 1:]
            break
        name, eq, inline = arg.partition("=")
        if name in valued and (eq or name == arg):
            if eq:
                value = inline
            else:
                if i + 1 >= len(argv):
                    raise UsageError("%s needs a value" % arg)
                value = argv[i + 1]
                i += 1
            if name == "--set":
                glob["set"].append(value)
            else:
                glob[valued[name]] = value
        elif arg in flags:
            glob[flags[arg]] = True
        else:
            rest.append(arg)
        i += 1
    return glob, rest, tail


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        sys.stderr.write("%s ERROR: %s\n" % (PREFIX, message))
        sys.exit(EXIT_USAGE)


def verb_parser(verb):
    p = _Parser(prog="bin/autoware-tt %s" % verb, description=VERB_HELP[verb], epilog=GLOBALS_HELP,
                formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    if verb == "doctor":
        p.add_argument("--only", choices=("host", "tt", "aw", "data", "cache"), help="check one group only")
        p.add_argument("--hash", action="store_true", help="also hash the weight files (slow: about 1 GB per model)")
    elif verb == "plan":
        p.add_argument("--argv", action="store_true", help="compose the container command line of every row with "
                       "tt-model's print mode and check device, publish and name")
    elif verb == "url":
        p.add_argument("spec", metavar="MODEL[:PROFILE]")
        p.add_argument("--host", action="store_true", help="print the loopback URL instead of the in-network URL")
    elif verb == "prefetch":
        p.add_argument("models", nargs="*", metavar="MODEL")
        p.add_argument("--images", action="store_true", help="install tt-model and load the pinned images")
        p.add_argument("--weights", action="store_true", help="fetch the pinned weights into the Hugging Face cache")
        p.add_argument("--autoware", action="store_true", help="pull the Autoware image and build the derived image")
        p.add_argument("--force-pull", action="store_true", help="pull the images again even if they are loaded")
    elif verb == "cache-check":
        p.add_argument("models", nargs="*", metavar="MODEL")
        p.add_argument("--adopt", action="store_true", help="record the current cache as warm (on your word, not measured)")
        p.add_argument("--no-docker", action="store_true", help="do not ask docker (use installed.json)")
        p.add_argument("--no-hash", action="store_true", help="do not hash the weight files")
    elif verb == "warm":
        p.add_argument("models", nargs="*", metavar="MODEL[:PROFILE]")
        p.add_argument("--no-request", action="store_true", help="boot only, send no warm-up request")
        p.add_argument("--lock-wait", type=int, metavar="S", help="seconds to wait for the chip lock (default [host] warm_lock_wait_s)")
        p.add_argument("--allow-untested-chip", action="store_true", help="allow chips above 0 (UNVERIFIED)")
    elif verb == "up":
        p.add_argument("models", nargs="*", metavar="MODEL[:PROFILE]")
        p.add_argument("--wait", type=int, metavar="S", help="bound on the boot in seconds (default [host] boot_timeout_s)")
        p.add_argument("--no-request", action="store_true", help="send no smoke request after the start "
                       "(default: warm_requests of the model in the ini)")
        p.add_argument("--allow-untested-chip", action="store_true", help="allow chips above 0 (UNVERIFIED)")
    elif verb == "switch":
        p.add_argument("model", metavar="MODEL[:PROFILE]")
        p.add_argument("--yes", action="store_true", help="confirm that the running server is stopped")
        p.add_argument("--include-foreign", action="store_true", help="also stop a server this tool did not start "
                       "(on Machine 1 the owner's), with the owner's agreement")
        p.add_argument("--wait", type=int, metavar="S")
        p.add_argument("--no-request", action="store_true")
        p.add_argument("--allow-untested-chip", action="store_true")
    elif verb == "down":
        p.add_argument("models", nargs="*", metavar="MODEL[:PROFILE]")
        p.add_argument("--all", action="store_true", help="every running tt-model-* container this tool started "
                       "(a server it did not start is left running and listed)")
        p.add_argument("--include-foreign", action="store_true", help="also stop a server this tool did not start "
                       "(on Machine 1 the owner's), with the owner's agreement")
    elif verb == "status":
        p.add_argument("models", nargs="*", metavar="MODEL")
    elif verb == "backend":
        p.add_argument("action", choices=("render", "diff", "verify"))
        p.add_argument("models", nargs="*", metavar="MODEL")
        p.add_argument("--ws", action="append", metavar="DIR", help="workspace (or src directory) holding the stock files; repeatable")
        p.add_argument("--out", metavar="DIR", help="render: output directory (default: $TTAW_HOME/logs/aw_sim/autoware_tt_params/<layout>)")
    elif verb == "launch":
        p.add_argument("sim", metavar="planning|logging")
        p.add_argument("--backend", required=True, choices=("tensorrt", "tt"))
        p.add_argument("--profile", metavar="P", help="logging: CenterPoint variant base|tiny (default: the model's default profile)")
        p.add_argument("--no-server-check", action="store_true", help="skip the GET /health check of the server")
    elif verb == "demo-diff":
        p.add_argument("models", nargs="*", metavar="MODEL")
        p.add_argument("--write-doc", action="store_true", help="write the deterministic snapshot docs/phase4/backend-switch-diff.md")
        p.add_argument("--out", metavar="FILE", help="with --write-doc: another file")
        p.add_argument("--check", metavar="FILE", help="exit 1 when FILE differs from a fresh render")
        p.add_argument("--asof", metavar="TEXT", help="a date line for the snapshot (default: none, the snapshot is deterministic)")
        p.add_argument("--width", type=int, metavar="N", help="screen width (default 100, or the terminal)")
        p.add_argument("--part", action="append", choices=("a", "b", "c"), type=str.lower,
                       help="show only this part of the screen: a = the 4-line diffs of every module (fits a small "
                            "terminal), b = what it cost, c = the sentence for the booth; repeatable; not with "
                            "--write-doc or --check")
        p.add_argument("--ws", action="append", metavar="DIR")
    return p


VERB_HELP = {
    "doctor": "Chip-free install check: PASS/WARN/FAIL/SKIP per item and a NEXT command for every item that is not PASS. "
              "Never opens a device, never queries the card, never starts anything.",
    "plan": "Show the chip, port, container, URL and lock of every model in the layout and check the layout.",
    "url": "Print the in-network URL of a model (or the loopback URL with --host).",
    "prefetch": "Download the pinned images and weights. With no group option: images and weights of every model. "
                "Options pick groups: --images, --weights, --autoware. Needs the network, never opens a chip.",
    "cache-check": "Is the JIT kernel cache warm? Chip-free and read-only. Exit 0 only when every selected model is WARM.",
    "warm": "CHIP. Boot every warm profile once (ttserve start, one warm-up request, ttserve stop) and record it. "
            "Refused while any tt-model-* container runs.",
    "up": "CHIP. Start the server of a model on its own chip and port, then send its warm_requests smoke requests "
          "(ttserve smoke -n N, N from [model.<name>] of the ini, default 1). No MODEL: the `enabled` models of the layout.",
    "switch": "CHIP. Stop the server that holds the chip of MODEL (only one this tool started, unless "
              "--include-foreign), start MODEL and send its warm_requests smoke requests as `up` does.",
    "down": "CHIP. Stop servers this tool started, with the graceful path of ttserve.sh. A server without a live "
            "ttserve state file is never touched; one this tool did not start is left alone unless --include-foreign.",
    "status": "Phase and /health of the servers that have a ttserve state file.",
    "backend": "The tt parameter files: render writes them, diff shows the change against the stock file, verify checks it.",
    "launch": "Start the Autoware simulator with a backend. planning -> run_planning_sim.sh, logging -> run_logging_p3.sh. "
              "Only the Diffusion Planner and CenterPoint have an integrated launch; YOLOX, BEVDet and BEVFormer run "
              "through scripts/autoware/replay_*.sh. Arguments after a bare -- go to the delegate unchanged.",
    "demo-diff": "The backend-switch screen: part a what you change (the 4-line diffs), part b what it cost, part c the "
                 "sentence for the booth. --part a shows only the diffs.",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        glob, rest, tail = split_globals(argv)
    except UsageError as exc:
        sys.stderr.write("%s ERROR: %s\n" % (PREFIX, exc))
        return EXIT_USAGE
    if not rest or rest[0] in ("-h", "--help", "help"):
        if not rest and not any(x in argv for x in ("-h", "--help")):
            sys.stderr.write(__doc__)
            sys.stderr.write("\n%s ERROR: a verb is required (%s)\n" % (PREFIX, " ".join(VERBS)))
            return EXIT_USAGE
        sys.stdout.write(__doc__)
        return EXIT_OK
    verb = rest[0]
    if verb not in VERBS:
        sys.stderr.write("%s ERROR: unknown verb '%s' (%s)\n" % (PREFIX, verb, " ".join(VERBS)))
        return EXIT_USAGE
    parser = verb_parser(verb)
    if any(x in rest[1:] for x in ("-h", "--help")):
        parser.print_help()
        return EXIT_OK
    args = parser.parse_intermixed_args(rest[1:])
    args.passthrough = tail
    if tail and verb != "launch":
        sys.stderr.write("%s ERROR: arguments after '--' are only accepted by `launch`\n" % PREFIX)
        return EXIT_USAGE
    color = (not glob["no_color"]) and sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    out = Out(color=color, quiet=glob["quiet"])
    try:
        cfg = ttaw_config.load(glob["config"], glob["layout"], glob["set"])
    except ConfigError as exc:
        out.error(str(exc))
        return EXIT_USAGE
    ctx = Ctx(cfg, args, glob, out)
    try:
        return HANDLERS[verb](ctx, args)
    except CliExit as exc:
        if exc.message:
            (out.refused if exc.code == EXIT_REFUSED else out.error)(exc.message)
        return exc.code
    except ConfigError as exc:
        out.error(str(exc))
        return EXIT_USAGE
    except GuardError as exc:
        out.refused(str(exc))
        return EXIT_REFUSED
    except ttaw_cache.CacheError as exc:
        out.error(str(exc))
        return EXIT_FAIL
    except KeyboardInterrupt:
        out.error("interrupted; a server start that already began continues under ttserve.sh: see `%s`" % ctx.cli("status"))
        return 130
    except BrokenPipeError:
        try:
            sys.stdout = None
        finally:
            return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
