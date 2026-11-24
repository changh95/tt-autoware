#!/usr/bin/env python3
"""ttaw_p5_lib.py - the shared contract of the Phase 5 rehearsal (bin/ttaw-rehearsal).

Every other Phase 5 lane imports this module: the operator CLI (ttaw_p5.py), the extractors and the report
(ttaw_p5_extract.py, ttaw_p5_report.py), the dashboard and the tests. It holds no policy of its own about WHAT is
measured (that is config/ttaw_p5_plan.json) and starts nothing at import time. python3 stdlib only, Python 3.8
syntax, run as `python3 -B -I`.

CONTENTS (names are frozen; the other lanes code against them)

  constants      EXIT_*, SCHEMA_STEP / SCHEMA_SESSION / SCHEMA_RESULTS / SCHEMA_PLAN, MODULES, BANNED, DOCKER_ALLOWED,
                 TTSERVE_ALLOWED, STEP_STATUSES, FLAG_NAMES, PLACEHOLDERS, name tables (container names, specs)
  paths / time   repo_root(), ttaw_home(env), session_dir(env, sid), check_dir(env, sid), restore_pending_file(env),
                 hold_heavy_file(env), valid_session_id(), default_session_id(), now(), iso(t), shell_line(argv)
  plan           load_plan(path) -> (plan, sha256), readiness_fingerprint(plan), plan_problems(plan),
                 effective_module(plan, key, cp_node), expand_argv / expand_env, planned_steps(plan, cycles, side_swap)
  fake guard     fake_guard(env, fake_flag, argv_sets) -> (fake, problems)
  allow-list     classify_call(argv, env, fake) -> (kind, problem); check_call(...) raises CallRefused
  session store  Session(dir): read() update(**flags) event() deviation() next_seq() write_step() read_steps()
                 attempts() first_completed() console(); Session.create(); new_manifest()
  child runs     run_logged(argv, env, session, step_id, attempt, cwd, timeout) -> (rc, t0, t1, text)
  swap numbers   swap_segments(calls, poller, state_old, state_new, stop) -> (segments, cross_checks, reasons)
  parsers        read_state, parse_stop_text, parse_ready_line, parse_boot_summary, parse_ready_in,
                 parse_stamped / strip_stamps
  docker         docker_real, docker_run, docker_ps, docker_inspect, inspect_summary, docker_top, parse_top_pids,
                 docker_logs, docker_rootless, nvidia_compute_apps (allow-listed verbs only, the podman shim is refused)
  http           http_get, http_get_json, class HealthPoller
  host           load1, psi_cpu_avg10, disk_free_gb, host_boot_epoch, mesh_prior_state (stop-log scan: mesh still dirty)
  numbers        percentile (the Phase 3 method), summarize
  chain pins     chain_hash(plan, repo), chain_drift(before, after)

CONVENTIONS

  * All times are epoch seconds from time.time() (the clock ttserve.sh stamps with `date +%s.%N`) plus UTC ISO
    strings. Durations are differences of stamps. A value that cannot be obtained is None with the reason in the
    record's `reasons` map, never 0 and never a guess.
  * A console file (S/console/<step_id>.a<n>.txt) holds one block per external call. Every line is prefixed
    `+<seconds since the call started> ` (three decimals). The block starts with `+0.000 # call NAME t0=EPOCH` and
    `+0.000 # argv: ...` and ends with `+D # exit rc=N t1=EPOCH` (a `# timeout ...` line before it when the call was
    asked to stop). Lines that start with `#` after the stamp are the harness's own; every other line is the child's.
    run_logged() returns exactly the text it wrote, so the parsers below and the extractors see the same stamps.
  * The harness never forces a child to stop: a timeout sends SIGTERM (Popen.terminate) and waits; a child that does not
    end is recorded as abandoned and left alone. No shell, no file locking of its own, no signal other than SIGTERM, no
    privilege escalation and no device tool (the source-scan tests look for those names, so they are not spelled here).
  * The set of external calls is closed (classify_call): the Phase 4 CLI with a fixed verb set, the allow-listed docker
    verbs, the node scripts of scripts/autoware, the two parameter makers, nvidia-smi --query-compute-apps (read-only,
    the GPU not the chip) and, once, `ttserve.sh stop diffusion-planner`. run_logged() refuses anything else (exit 3).
"""
import glob
import hashlib
import json
import os
import re
import shutil
import socket
import statistics
import string
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------------------------------- constants
EXIT_OK = 0
EXIT_BAD_RESULT = 1            # done, but at least one node run was bad_result (numbers kept)
EXIT_USAGE = 2
EXIT_REFUSED = 3               # nothing changed (NO_CHIP, check FAIL, fake guard, drift in a single verb)
EXIT_STEP_FAILED = 4           # a step failed (infrastructure/boot), restore attempted
EXIT_DEFERRED = 5              # hold limit, load policy or chain drift stopped NEW work, rest not_run, restored
EXIT_TWO_INFRA = 6             # two infrastructure failures in a row, stage stopped, restored
EXIT_CHIP_UNUSABLE = 7         # first boot after an unclean stop failed: a host reboot by the owner may be needed
EXIT_SERVER_MAY_HOLD = 8       # a server may still hold the chip: the planner is NOT restarted
EXIT_PLANNER_RESTORE_FAILED = 9
EXIT_VIZ_RESTORE_FAILED = 10   # RViz restore failed while the planner server is healthy
EXIT_INTERRUPTED_INT = 130
EXIT_INTERRUPTED_TERM = 143    # TERM and HUP
RESTORE_BAD_EXITS = (EXIT_SERVER_MAY_HOLD, EXIT_PLANNER_RESTORE_FAILED, EXIT_VIZ_RESTORE_FAILED)
EXIT_TEXT = {
    0: "done", 1: "done, at least one node run was bad_result", 2: "usage", 3: "REFUSED, nothing changed",
    4: "a step failed, restore attempted", 5: "deferred (hold limit, load policy or chain drift), restored",
    6: "two infrastructure failures in a row, restored", 7: "chip unusable after take-down",
    8: "a server may still hold the chip, planner NOT restarted", 9: "planner restart failed in restore",
    10: "RViz restore failed, planner server healthy", 130: "interrupted (INT), restored", 143: "interrupted (TERM or HUP), restored",
}

SCHEMA_STEP = "ttaw-p5-step/1"
SCHEMA_SESSION = "ttaw-p5-session/1"
SCHEMA_RESULTS = "ttaw-p5-results/1"
SCHEMA_PLAN = "ttaw-p5-plan/1"

# module keys (fixed, in this order) and the side step
MODULES = ("planner", "centerpoint", "yolox", "bevdet", "bevformer")
SIDE_MODULE = "bevformer-fast"
MODULE_MODEL = {"planner": "diffusion-planner", "centerpoint": "centerpoint", "yolox": "yolox", "bevdet": "bevdet",
                "bevformer": "bevformer"}
INI_MODELS = tuple(MODULE_MODEL[m] for m in MODULES)          # the [model.*] names of config/autoware_tt.ini
DEFAULT_SPECS = {"planner": "diffusion-planner", "centerpoint": "centerpoint:base", "yolox": "yolox",
                 "bevdet": "bevdet", "bevformer": "bevformer:accurate"}
SIDE_SPEC = "bevformer:fast"
# consistency table only: the live names come from ttaw_config at run time
DEFAULT_CONTAINERS = {
    "planner": "tt-model-diffusion-planner-p150-default", "centerpoint": "tt-model-centerpoint-p150-base",
    "yolox": "tt-model-yolox-p150-clip6", "bevdet": "tt-model-bevdet-p150-default",
    "bevformer": "tt-model-bevformer-p150-accurate", SIDE_MODULE: "tt-model-bevformer-p150-fast"}
# node containers (never ttaw-aw-*, never ttaw-aw-viz)
DEFAULT_NODE_CONTAINERS = {"planner": "ttaw-p5-sim", "centerpoint": "ttaw-p3-sim", "yolox": "ttaw-p3b-replay",
                           "bevdet": "ttaw-p3c-replay", "bevformer": "ttaw-p3d-replay"}
CP_REPLAY_CONTAINER = "ttaw-p3-replay"
NODE_CONTAINER_NAMES = ("ttaw-p5-sim", "ttaw-p3-sim", "ttaw-p3-replay", "ttaw-p3b-replay", "ttaw-p3c-replay",
                        "ttaw-p3d-replay")
VIZ_CONTAINER = "ttaw-aw-viz"
OWNER_PLANNER_CONTAINER = "tt-model-diffusion-planner-p150-default"
DEFAULT_RVIZ_ASSIST = {"traffic": 10, "ped_speed": 1.2}       # rviz_assist.py defaults, used when the command line has none
REAL_PORT = 20000                                              # the real servers answer here; fake sessions never use it

# the coined words that must not appear in any file of this phase; spelled from fragments and escapes so that this
# file does not contain them either (same list as scripts/tt/test_autoware_tt_docs.py)
BANNED = ("chip" + " window", "chip" + "-window", "tail" + " shortening",
          "\uce69 \ucc3d", "\uaf2c\ub9ac \uc904\uc774\uae30", "\uce69 \ub2e8\ub3c5 \uce21\uc815 \uc2dc\uac04",
          "\ubc14\ub2e5\uac12", "\uac8c\uc774\ud2b8")

STEP_STATUSES = ("ok", "bad_result", "infra_failed", "refused", "interrupted", "not_run", "pending_lock")
COMPLETED_STATUSES = ("ok", "bad_result")      # the first completed attempt of a step IS the run
STEP_KINDS = ("swap", "entry", "warm", "node", "stop", "takedown", "restore")
FLAG_NAMES = ("viz_stopped", "planner_stopped", "planner_stop_unclean", "hold_created", "restore_pending", "restore_done")
TOP_MUTABLE = ("t_exclusive_start", "t_exclusive_end", "exit_code", "finished_utc", "chain_pins", "owner_start", "git",
               "settings", "plan", "deviations", "crash_exit_code", "crash_verb", "crash_error", "crash_utc")      # `fake` is fixed at creation
SESSION_SUBDIRS = ("steps", "console", "serve", "nodes", "owner", "restore")

# placeholders a recipe template may use (filled by the verbs): {label} {out} {url} {param} {bag} {home} {layout}
# {deadline_ms} (= Model.timeout_ms of config/autoware_tt.ini via ttaw_config.load; `autoware_tt.py --json plan` has no deadline)
PLACEHOLDERS = ("label", "out", "url", "param", "bag", "home", "layout", "deadline_ms")

DOCKER_ALLOWED = ("version", "info", "ps", "inspect", "top", "logs", "images", "network", "stop", "rm", "exec")
DOCKER_READ_ONLY = ("version", "info", "ps", "inspect", "top", "logs", "images", "network")
TTSERVE_ALLOWED = ("start", "smoke", "stop", "status")        # what the FAKE ttserve answers to (the real one is only called via the CLI)
CLI_VERBS = ("plan", "url", "status", "cache-check", "warm", "up", "down", "switch", "launch")
NODE_SCRIPTS = ("replay_yolox.sh", "replay_bevdet.sh", "replay_bevformer.sh", "replay_cp.sh")
RESTORE_SCRIPT = "run_rviz_sim.sh"
PARAM_MAKERS = ("make_tt_bevdet_param.py", "make_tt_bevformer_param.py")
# the explicit specs the harness passes to the Phase 4 CLI (a bare multi-profile model name would act on every profile)
ALLOWED_SPECS = ("diffusion-planner", "diffusion-planner:default", "centerpoint:base", "yolox", "yolox:clip6", "bevdet",
                 "bevdet:default", "bevformer:accurate", "bevformer:fast")
READ_ONLY_MODELS = ALLOWED_SPECS + ("centerpoint", "bevformer")

SESSION_ID_RE = re.compile(r"^([a-z0-9][a-z0-9_.-]{0,30}|[0-9]{8}T[0-9]{6}Z)$")   # a bare id, or the default UTC stamp
STEP_ID_RE = re.compile(r"^(takedown|restore|final\.stop|warm\.[a-z-]+|c[0-9]+\.[a-z-]+\.(swap|node)|side\.[a-z-]+\.(swap|node))$")
STAMP_RE = re.compile(r"^\+(\d+(?:\.\d+)?) (.*)$")
DOCKER_PS_FORMAT = "{{.Names}}|{{.Status}}|{{.Image}}|{{.ID}}"
DOCKER_VERSION_FORMAT = "{{.Server.Version}}|{{.Server.Platform.Name}}"
RC_TIMEOUT = 124               # run_logged: the child was sent SIGTERM after the timeout and ended
RC_ABANDONED = 125             # run_logged: the child did not end after SIGTERM and 120 s; it is left running
RC_NOT_RUN = 127               # the program could not be started
TERM_GRACE_S = 120.0


class P5Error(Exception):
    """Base class of the errors of this module."""


class PlanError(P5Error):
    """The plan file cannot be used."""


class SessionError(P5Error):
    """The session directory or one of its records cannot be used."""


class CallRefused(P5Error):
    """An external call is not on the allow-list; nothing was started."""


class DockerError(P5Error):
    """docker cannot answer, or is the podman shim."""


# ----------------------------------------------------------------------------------------------- time, paths, small helpers
def now():
    return time.time()


def iso(t=None, ms=False):
    """UTC ISO string of an epoch time (default now)."""
    t = now() if t is None else float(t)
    base = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t))
    return "%s.%03dZ" % (base, int(round((t - int(t)) * 1000)) % 1000) if ms else base + "Z"


def utc_stamp(t=None):
    """YYYYMMDDTHHMMSSZ of an epoch time (default now)."""
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now() if t is None else float(t)))


def shell_line(argv):
    """The argv as one copy-pasteable line (display only, never executed through a shell)."""
    import shlex
    return " ".join(shlex.quote(str(a)) for a in argv)


def repo_root():
    """scripts/tt/ttaw_p5_lib.py -> three levels up."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def default_plan_path(repo=None):
    return os.path.join(repo or repo_root(), "config", "ttaw_p5_plan.json")


def ttaw_home(env=None):
    env = os.environ if env is None else env
    return env.get("TTAW_HOME") or os.path.join(env.get("HOME") or os.path.expanduser("~"), "ttaw-phase0")


def valid_session_id(sid):
    return isinstance(sid, str) and bool(SESSION_ID_RE.match(sid))


def default_session_id(t=None):
    return utc_stamp(t)


def session_dir(env, sid):
    """$TTAW_HOME/logs/p5_<sid>; raises P5Error for an id that is not a bare id."""
    if not valid_session_id(sid):
        raise P5Error("session id '%s' must match %s (or be the default UTC stamp)" % (sid, SESSION_ID_RE.pattern))
    return os.path.join(ttaw_home(env), "logs", "p5_%s" % sid)


def restore_pending_file(env):
    """$TTAW_HOME/logs/p5_RESTORE_PENDING.txt: exists from take-down until a VERIFIED restore."""
    return os.path.join(ttaw_home(env), "logs", "p5_RESTORE_PENDING.txt")


def hold_heavy_file(env):
    """$TTAW_HOME/tmp/HOLD_HEAVY: created by take-down only if absent, removed by session-end only if this session made it."""
    return os.path.join(ttaw_home(env), "tmp", "HOLD_HEAVY")


def check_dir(env, sid, t=None):
    """$TTAW_HOME/logs/p5_<sid>_chk<UTC>: where `check` writes; never inside a session directory."""
    if not valid_session_id(sid):
        raise P5Error("session id '%s' must match %s (or be the default UTC stamp)" % (sid, SESSION_ID_RE.pattern))
    return os.path.join(ttaw_home(env), "logs", "p5_%s_chk%s" % (sid, utc_stamp(t)))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_json_atomic(path, obj, indent=2):
    """JSON (ASCII, insertion order) to path through a temp file in the same directory, fsync, rename."""
    data = json.dumps(obj, indent=indent, ensure_ascii=True) + "\n"
    tmp = "%s.%d.tmp" % (path, os.getpid())
    try:
        with open(tmp, "w", encoding="ascii") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(os.path.dirname(os.path.abspath(path)))


def read_json(path, default=None):
    """The parsed JSON file, or `default` when it is missing or not valid JSON."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _append_line(path, line):
    """One O_APPEND write of `line` + newline, fsync. Safe for lines of this size from several processes."""
    data = (line.rstrip("\n") + "\n").encode("utf-8", "replace")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def banned_hits(text):
    """The coined terms (BANNED) that occur in text."""
    return [w for w in BANNED if w in text]


# ----------------------------------------------------------------------------------------------- numbers
def percentile(sorted_values, q):
    """The repository convention of the Phase 3 tools (compare_detections.py, compare_yolox.py, bevdet_trt_guard.py,
    phase3_report.py): sorted(v)[min(n - 1, int(round(q * (n - 1))))]; Python round() (half to even). None for no values."""
    v = sorted(sorted_values)
    if not v:
        return None
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def summarize(values):
    """{n, min, median, max, values}: None and non-numbers are dropped, the raw list keeps the input order."""
    vals = [float(v) for v in values if _is_number(v)]
    if not vals:
        return {"n": 0, "min": None, "median": None, "max": None, "values": []}
    return {"n": len(vals), "min": min(vals), "median": statistics.median(vals), "max": max(vals), "values": vals}


# ----------------------------------------------------------------------------------------------- host readings
def load1():
    """1-minute load average, None when it cannot be read."""
    try:
        return float(os.getloadavg()[0])
    except (OSError, AttributeError):
        pass
    try:
        with open("/proc/loadavg", "r") as fh:
            return float(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def psi_cpu_avg10():
    """avg10 of the `some` line of /proc/pressure/cpu, None when the kernel has no PSI."""
    try:
        with open("/proc/pressure/cpu", "r") as fh:
            for line in fh:
                if line.startswith("some"):
                    m = re.search(r"avg10=([0-9.]+)", line)
                    return float(m.group(1)) if m else None
    except (OSError, ValueError):
        return None
    return None


def disk_free_gb(path):
    """Free space at path in GiB (2**30, the unit of `autoware_tt.py doctor`), None when it cannot be read."""
    try:
        return shutil.disk_usage(path).free / float(2 ** 30)
    except OSError:
        return None


def host_boot_epoch():
    """Epoch seconds of the last host boot (now minus /proc/uptime), None when it cannot be read."""
    try:
        with open("/proc/uptime", "r") as fh:
            return time.time() - float(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


# the ttserve stop log of a server that did not exit on SIGTERM AND whose mesh reset did not complete (tt-model issue #107):
# the device is unusable until the HOST is rebooted, and "retrying will wedge at device open"
MESH_DIRTY_RE = re.compile(r"mesh\s+is\s+still\s+dirty|reboot\s+the\s+host\s+before\s+the\s+next\s+boot", re.I)


def mesh_prior_state(home, boot_epoch=None):
    """Chip-free scan of the ttserve stop logs ($TTAW_HOME/logs/ttserve_<container>_stop_<utc>.log): is the chip left in the state
    'mesh still dirty, reboot the host before the next boot' by a stop that happened BEFORE this tool looked? One chip serves every
    model, so the NEWEST stop log of any container decides. The reading is superseded (dirty False, `superseded` says why) by a host
    boot after that stop log, or by a server that reached /info after it (a ttserve_*.info.json newer than the stop log). The chip is
    never read. Returns {found, dirty, log, mtime, line, superseded, n_logs}."""
    logs = []
    for path in glob.glob(os.path.join(home, "logs", "ttserve_*_stop_*.log")):
        try:
            logs.append((os.path.getmtime(path), path))
        except OSError:
            continue
    out = {"found": bool(logs), "dirty": False, "log": None, "mtime": None, "line": None, "superseded": None, "n_logs": len(logs)}
    if not logs:
        return out
    mtime, path = max(logs)
    out["log"], out["mtime"] = path, mtime
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(16384)
    except OSError:
        return out
    flat = " ".join(text.split())                   # ttserve wraps its lines: judge the text with the line breaks folded
    at = MESH_DIRTY_RE.search(flat)
    if not at:
        return out
    out["line"] = flat[max(0, at.start() - 60): at.end() + 80].strip()
    boot = host_boot_epoch() if boot_epoch is None else boot_epoch
    if boot is not None and boot > mtime:
        out["superseded"] = "the host booted at %s, after that stop" % iso(boot)
        return out
    for info in glob.glob(os.path.join(home, "logs", "ttserve_*.info.json")):
        if "_smoke_" in os.path.basename(info):
            continue
        try:
            if os.path.getmtime(info) > mtime:
                out["superseded"] = "a server reached /info after that stop (%s)" % os.path.basename(info)
                return out
        except OSError:
            continue
    out["dirty"] = True
    return out


# ----------------------------------------------------------------------------------------------- plan
def load_plan(path=None):
    """(plan dict, sha256 of the file BYTES). PlanError when the file is missing or not a JSON object."""
    path = path or default_plan_path()
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        raise PlanError("cannot read the plan %s: %s" % (path, exc))
    try:
        plan = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise PlanError("the plan %s is not valid JSON: %s" % (path, exc))
    if not isinstance(plan, dict):
        raise PlanError("the plan %s is not a JSON object" % path)
    return plan, sha256_bytes(raw)


def readiness_fingerprint(plan):
    """First 16 hex of sha256 of the canonical JSON of plan['readiness'] (sorted keys, compact, ASCII)."""
    if not isinstance(plan, dict) or "readiness" not in plan:
        raise PlanError("the plan has no readiness block")
    canon = json.dumps(plan["readiness"], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("ascii")).hexdigest()[:16]


READINESS_IDS = ("R1", "R1b", "R2", "R3", "R4", "R5", "R5b", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13", "R14",
                 "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8")
READINESS_KINDS = ("MECH", "FLAG", "INFO", "DECISION")
EXTRACTORS = ("planner_drive", "cp_monitor", "db3_period", "bev_summary", "bevformer_summary")
SEGMENT_NAMES = (
    "server_stop_s", "chip_release_s", "tt_model_stop_s", "total_stop_s", "gap_stop_to_start_s", "start_cli_s",
    "start_to_health_s", "pre_spawn_s", "lock_wait_s", "preflight_s", "serve_s", "container_to_startup_s",
    "start_excl_lock_s", "gap_start_to_smoke_s", "first_request_s", "swap_total_s", "health_to_return_s",
    "health_vs_serve_end_s", "gap_swap_to_node_s", "node_ready_s", "swap_to_node_ready_s", "first_inference_s",
    "swap_to_first_output_estimate_s", "node_teardown_prev_s", "bag_lead_s")
TIMEOUT_KEYS = ("planner_node", "centerpoint_node", "replay_node", "swap_call", "lock_pending_cap_s", "restore_run_rviz")
RECIPE_ENV_KEYS = ("SIM_LOG_ROOT",)
_PLAN_MODULE_KEYS = ("label", "rate_hz", "spec", "container", "node_mode", "node_container", "deadline_ms_source", "recipe",
                     "param_maker", "ready_marker", "teardown_marker", "bag", "extractor", "gpu_expect")


def placeholders_in(text):
    """The {names} of a template string."""
    out = []
    for _lit, name, _spec, _conv in string.Formatter().parse(text):
        if name is not None:
            out.append(name)
    return out


def _walk_strings(obj, path=""):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            for item in _walk_strings(v, "%s.%s" % (path, k)):
                yield item
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            for item in _walk_strings(v, "%s[%d]" % (path, i)):
                yield item


def _regex_problem(label, spec):
    """Problem text for a marker dict {regex, ...}; regex None is allowed only with a note."""
    if not isinstance(spec, dict):
        return "%s must be an object" % label
    rx = spec.get("regex")
    if rx is None:
        return None if spec.get("note") else "%s: a null regex needs a note" % label
    if not isinstance(rx, str):
        return "%s.regex must be a string or null" % label
    try:
        re.compile(rx)
    except re.error as exc:
        return "%s.regex does not compile: %s" % (label, exc)
    return None


def _recipe_problems(label, rec):
    out = []
    if not isinstance(rec, dict):
        return ["%s must be an object" % label]
    argv = rec.get("argv")
    if not (isinstance(argv, list) and argv and all(isinstance(a, str) for a in argv)):
        out.append("%s.argv must be a non-empty list of strings" % label)
    else:
        for a in argv:
            for name in placeholders_in(a):
                if name not in PLACEHOLDERS:
                    out.append("%s.argv uses the unknown placeholder {%s}" % (label, name))
    env = rec.get("env")
    if not isinstance(env, dict):
        out.append("%s.env must be an object" % label)
    else:
        for k, v in env.items():
            if not isinstance(v, str):
                out.append("%s.env[%s] must be a string" % (label, k))
                continue
            for name in placeholders_in(v):
                if name not in PLACEHOLDERS:
                    out.append("%s.env[%s] uses the unknown placeholder {%s}" % (label, k, name))
    if rec.get("run_dir_discovery") not in ("SIM_LOG_ROOT-one-subdir", "out-dir"):
        out.append("%s.run_dir_discovery must be SIM_LOG_ROOT-one-subdir or out-dir" % label)
    ee = rec.get("expected_exit")
    if not (isinstance(ee, dict) and ee and all(isinstance(k, str) and k.isdigit() and v in ("ok", "bad_result")
                                                for k, v in ee.items())):
        out.append("%s.expected_exit must map exit codes (as strings) to ok or bad_result" % label)
    return out


def plan_problems(plan):
    """Every defect of a plan as a list of strings (empty = usable). Checks structure, names, placeholders, regexes,
    the readiness block and that every string is ASCII; it does not judge any measured value (there are none)."""
    out = []
    if not isinstance(plan, dict):
        return ["the plan is not an object"]
    if plan.get("schema") != SCHEMA_PLAN:
        out.append("schema must be %s" % SCHEMA_PLAN)
    if not isinstance(plan.get("version"), int):
        out.append("version must be an integer")
    if plan.get("order") != list(MODULES):
        out.append("order must be %s" % list(MODULES))
    if not (isinstance(plan.get("cycles_default"), int) and plan["cycles_default"] >= 1):
        out.append("cycles_default must be an integer >= 1")
    if not isinstance(plan.get("layout"), str) or not plan.get("layout"):
        out.append("layout must be a non-empty string")
    ss = plan.get("side_swap")
    if not (isinstance(ss, dict) and isinstance(ss.get("from"), str) and isinstance(ss.get("to"), str)):
        out.append("side_swap must have from and to")
    load = plan.get("load")
    if not (isinstance(load, dict) and all(_is_number(load.get(k)) and load.get(k) > 0 for k in ("max1", "wait_s", "poll_s"))):
        out.append("load must have positive numbers max1, wait_s, poll_s")
    hold = plan.get("hold")
    if not (isinstance(hold, dict) and _is_number(hold.get("max_min")) and hold["max_min"] > 0):
        out.append("hold.max_min must be a positive number")
    to = plan.get("timeouts_s")
    if not isinstance(to, dict):
        out.append("timeouts_s must be an object")
    else:
        for k in TIMEOUT_KEYS:
            if not (_is_number(to.get(k)) and to[k] > 0):
                out.append("timeouts_s.%s must be a positive number" % k)
    mods = plan.get("modules")
    if not isinstance(mods, dict) or list(mods) != list(MODULES):
        out.append("modules must have exactly the keys %s in that order" % list(MODULES))
        mods = {}
    for key in MODULES:
        m = mods.get(key)
        if not isinstance(m, dict):
            continue
        lab = "modules.%s" % key
        for k in _PLAN_MODULE_KEYS:
            if k not in m:
                out.append("%s has no key %s" % (lab, k))
        if m.get("spec") != DEFAULT_SPECS[key]:
            out.append("%s.spec must be %s" % (lab, DEFAULT_SPECS[key]))
        if m.get("container") != DEFAULT_CONTAINERS[key]:
            out.append("%s.container must be %s" % (lab, DEFAULT_CONTAINERS[key]))
        if m.get("node_mode") not in ("integrated", "replay"):
            out.append("%s.node_mode must be integrated or replay" % lab)
        nc = m.get("node_container")
        if nc not in NODE_CONTAINER_NAMES:
            out.append("%s.node_container %s is not one of %s" % (lab, nc, list(NODE_CONTAINER_NAMES)))
        if m.get("deadline_ms_source") != "ini":
            out.append("%s.deadline_ms_source must be ini (config/autoware_tt.ini is the single source)" % lab)
        if m.get("extractor") not in EXTRACTORS:
            out.append("%s.extractor must be one of %s" % (lab, list(EXTRACTORS)))
        if m.get("gpu_expect") != "no-gpu":
            out.append("%s.gpu_expect must be no-gpu" % lab)
        if not _is_number(m.get("rate_hz")):
            out.append("%s.rate_hz must be a number" % lab)
        out.extend(_recipe_problems(lab + ".recipe", m.get("recipe")))
        pm = m.get("param_maker")
        if pm is not None:
            if not (isinstance(pm, dict) and isinstance(pm.get("argv"), list)):
                out.append("%s.param_maker must be null or have argv" % lab)
            else:
                for a in pm["argv"]:
                    for name in placeholders_in(str(a)):
                        if name not in PLACEHOLDERS:
                            out.append("%s.param_maker.argv uses the unknown placeholder {%s}" % (lab, name))
        for mk in ("ready_marker", "teardown_marker"):
            p = _regex_problem("%s.%s" % (lab, mk), m.get(mk))
            if p:
                out.append(p)
        if isinstance(m.get("ready_marker"), dict) and m["ready_marker"].get("source") not in ("inside_log", "console", "provenance"):
            out.append("%s.ready_marker.source must be inside_log, console or provenance" % lab)
        alt = m.get("alt_recipes")
        if alt is not None:
            if not isinstance(alt, dict):
                out.append("%s.alt_recipes must be an object" % lab)
            else:
                for name, a in alt.items():
                    if isinstance(a, dict) and isinstance(a.get("recipe"), dict):
                        out.extend(_recipe_problems("%s.alt_recipes.%s.recipe" % (lab, name), a["recipe"]))
                    else:
                        out.append("%s.alt_recipes.%s must have a recipe" % (lab, name))
    segs = plan.get("segments")
    if not isinstance(segs, list) or not segs:
        out.append("segments must be a non-empty list")
    else:
        names = [s.get("name") if isinstance(s, dict) else None for s in segs]
        if len(set(names)) != len(names):
            out.append("segments: duplicate names")
        for n in SEGMENT_NAMES:
            if n not in names:
                out.append("segments: no entry for %s" % n)
        for s in segs:
            if not (isinstance(s, dict) and s.get("name") and s.get("unit") and s.get("definition")):
                out.append("segments: every entry needs name, unit and definition")
                break
    rd = plan.get("readiness")
    if not isinstance(rd, dict) or not isinstance(rd.get("items"), list):
        out.append("readiness must be an object with an items list")
    else:
        ids = [i.get("id") if isinstance(i, dict) else None for i in rd["items"]]
        if len(set(ids)) != len(ids):
            out.append("readiness: duplicate ids")
        for rid in READINESS_IDS:
            if rid not in ids:
                out.append("readiness: no item %s" % rid)
        for i in rd["items"]:
            if not isinstance(i, dict):
                out.append("readiness: an item is not an object")
                continue
            rid = i.get("id")
            if i.get("kind") not in READINESS_KINDS:
                out.append("readiness %s: kind must be one of %s" % (rid, list(READINESS_KINDS)))
            if not i.get("title") or not i.get("rule"):
                out.append("readiness %s: title and rule are required" % rid)
            if not isinstance(i.get("thresholds"), dict):
                out.append("readiness %s: thresholds must be an object" % rid)
            if i.get("kind") == "DECISION" and not i.get("decider"):
                out.append("readiness %s: a DECISION item needs a decider" % rid)
        if not rd.get("scope_sentence"):
            out.append("readiness: scope_sentence is required")
    cg = plan.get("chain_globs")
    if not (isinstance(cg, list) and cg and all(isinstance(g, str) for g in cg)):
        out.append("chain_globs must be a non-empty list of strings")
    else:
        for g in cg:
            if g.startswith("/") or ".." in g.split("/"):
                out.append("chain_globs: '%s' must be relative to the repository and without '..'" % g)
    for path, s in _walk_strings(plan):
        if any(ord(c) > 127 for c in s):
            out.append("non-ASCII text at %s" % path)
            break
    return out


def effective_module(plan, key, cp_node=None):
    """A deep copy of plan['modules'][key] with the alternative named by cp_node ('replay' for CenterPoint) laid over it."""
    base = json.loads(json.dumps(plan["modules"][key]))
    alt = (base.pop("alt_recipes", None) or {}).get(cp_node) if cp_node and cp_node != base.get("node_mode") else None
    if alt:
        for k, v in alt.items():
            if k != "note":
                base[k] = v
    base["key"] = key
    return base


def expand_template(text, values):
    """str.format with the known placeholders; KeyError (naming the placeholder) when one has no value."""
    return text.format(**values)


def expand_argv(template, values):
    return [expand_template(a, values) for a in template]


def expand_env(template, values):
    return dict((k, expand_template(v, values)) for k, v in (template or {}).items())


def swap_step_id(cycle, module):
    return "c%d.%s.swap" % (cycle, module)


def node_step_id(cycle, module):
    return "c%d.%s.node" % (cycle, module)


def warm_step_id(module):
    return "warm.%s" % module


SIDE_SWAP_STEP = "side.%s.swap" % SIDE_MODULE
SIDE_NODE_STEP = "side.%s.node" % SIDE_MODULE
FINAL_STOP_STEP = "final.stop"


def parse_step_id(step_id):
    """{'part': 'swap'|'node'|'warm'|'takedown'|'restore'|'stop', 'cycle': int|None, 'module': key|None, 'side': bool}."""
    if step_id in ("takedown", "restore"):
        return {"part": step_id, "cycle": None, "module": None, "side": False}
    if step_id == FINAL_STOP_STEP:
        return {"part": "stop", "cycle": None, "module": None, "side": False}
    p = step_id.split(".")
    if p[0] == "warm" and len(p) == 2:
        return {"part": "warm", "cycle": None, "module": p[1], "side": False}
    if p[0] == "side" and len(p) == 3:
        return {"part": p[2], "cycle": None, "module": p[1], "side": True}
    m = re.match(r"^c([0-9]+)$", p[0])
    if m and len(p) == 3:
        return {"part": p[2], "cycle": int(m.group(1)), "module": p[1], "side": False}
    raise P5Error("not a step id: %s" % step_id)


def planned_steps(plan, cycles=None, side_swap=True):
    """The steps of a full session in execution order: takedown, warm.<module> x5, then per cycle swap+node of every
    module (cycle 1 of the first module is an `entry`), the side swap and its node run, final.stop, restore."""
    cycles = plan.get("cycles_default", 3) if cycles is None else int(cycles)
    order = list(plan.get("order") or MODULES)
    steps = [{"step_id": "takedown", "kind": "takedown", "module": None, "cycle": None}]
    for m in order:
        steps.append({"step_id": warm_step_id(m), "kind": "warm", "module": m, "cycle": None})
    for c in range(1, cycles + 1):
        for i, m in enumerate(order):
            steps.append({"step_id": swap_step_id(c, m), "kind": "entry" if (c == 1 and i == 0) else "swap", "module": m, "cycle": c})
            steps.append({"step_id": node_step_id(c, m), "kind": "node", "module": m, "cycle": c})
    if side_swap:
        steps.append({"step_id": SIDE_SWAP_STEP, "kind": "swap", "module": SIDE_MODULE, "cycle": None})
        steps.append({"step_id": SIDE_NODE_STEP, "kind": "node", "module": SIDE_MODULE, "cycle": None})
    steps.append({"step_id": FINAL_STOP_STEP, "kind": "stop", "module": None, "cycle": None})
    steps.append({"step_id": "restore", "kind": "restore", "module": None, "cycle": None})
    return steps


# ------------------------------------------------------------------------------------------ host stack versions
SFPI_VALIDATED = "7.71.0"      # the host SFPI of the validated stack (docs/phase0/tt-stack-update.md); information only, ttserve.sh has no pin for it


def read_host_stack(run=None):
    """The kernel-module version on disk (what ttserve.sh pre-flight compares: `modinfo -F version tenstorrent`), the version of the module
    that is LOADED (/sys/module/tenstorrent/version) and the installed SFPI package. Files and package metadata only: the chip is never opened.
    Each value is None when it cannot be read."""
    run = run or subprocess.run

    def cmd(argv):
        try:
            p = run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=15)
            lines = (p.stdout or "").strip().splitlines()
            return lines[0].strip() or None if lines else None
        except (OSError, subprocess.SubprocessError):
            return None
    loaded = None
    try:
        with open("/sys/module/tenstorrent/version", "r") as fh:
            loaded = fh.read(64).strip() or None
    except OSError:
        pass
    return {"kmd_disk": cmd(["modinfo", "-F", "version", "tenstorrent"]), "kmd_loaded": loaded, "sfpi": cmd(["dpkg-query", "-W", "-f=${Version}", "sfpi"])}


def host_stack_deviation(stack, expect_kmd, ini_kmd):
    """The deviation line (None when the host stack is the validated one): the versions in use, the pin in force and where it differs from the ini."""
    disk, loaded, sfpi = stack.get("kmd_disk"), stack.get("kmd_loaded"), stack.get("sfpi")
    diffs = []
    if disk and ini_kmd and disk != ini_kmd:
        diffs.append("kernel module on disk %s, the ini pins %s" % (disk, ini_kmd))
    if disk and loaded and disk != loaded:
        diffs.append("the loaded module is %s, not the one on disk" % loaded)
    if sfpi and sfpi != SFPI_VALIDATED:
        diffs.append("SFPI %s, the validated stack has %s" % (sfpi, SFPI_VALIDATED))
    if (expect_kmd or "") != (ini_kmd or ""):
        diffs.append("the ttserve.sh pin in force is TTSERVE_EXPECT_KMD=%s (environment), the ini says %s" % (expect_kmd or "(empty: no pin)", ini_kmd or "(empty)"))
    if not diffs:
        return None
    return ("the host stack is not the validated one: " + "; ".join(diffs) + ". The owner accepted this on 2026-11-24 instead of restoring the "
            "validated versions (the desktop updater upgraded tenstorrent-dkms and sfpi after the host reboot). Boot times, the JIT cache and kernel "
            "results of this session are not comparable with the Phase 2 and Phase 3 numbers without that caveat")


def host_stack_verdict(stack, expect_kmd):
    """(status, text) of the host-stack row. FAIL when ttserve.sh pre-flight would refuse (the module on disk is not the pinned version; an empty
    pin skips it, like TTSERVE_EXPECT_KMD=); WARN when the loaded module differs from the one on disk or the SFPI is not the validated one."""
    disk, loaded, sfpi = stack.get("kmd_disk"), stack.get("kmd_loaded"), stack.get("sfpi")
    compared = disk or loaded        # ttserve.sh: `modinfo -F version tenstorrent || cat /sys/module/tenstorrent/version`
    parts = ["kernel module on disk %s, loaded %s (pinned %s)" % (disk or "?", loaded or "?", expect_kmd or "none"), "SFPI %s (validated stack: %s)" % (sfpi or "?", SFPI_VALIDATED)]
    if expect_kmd and compared and compared != expect_kmd:
        return "FAIL", ("the ttserve.sh pre-flight would REFUSE every server start: " + "; ".join(parts) +
                        ". Something changed the host stack after it was validated (an apt upgrade of tenstorrent-dkms or sfpi?). Restoring the pinned versions needs sudo "
                        "(the owner); skipping the pin with TTSERVE_EXPECT_KMD= is a decision about an unvalidated stack, not made by this tool")
    notes = []
    if disk and loaded and disk != loaded:
        notes.append("the module on disk is not the loaded one (a reboot would load %s)" % disk)
    if sfpi and sfpi != SFPI_VALIDATED:
        notes.append("the SFPI differs from the validated one: kernel JIT results may differ (record it with the numbers)")
    return ("WARN" if notes else "PASS"), "; ".join(parts) + ("; " + "; ".join(notes) if notes else "")


# ----------------------------------------------------------------------------------------------- fake guard
FAKE_ONLY_ENV = ("TTAW_P5_NODE_SCRIPTS", "TTAW_P5_RUN_RVIZ_SIM", "TTAW_P5_CLOCK_FILE")
FAKE_ENV_PREFIX = "TTAW_P5_FAKE_"
FAKE_PATH_ENV = ("TTAW_HOME", "HOME", "TTAW_CHIP_LOCK", "TTAW_STAMP_DIR", "TTAW_TTM_CACHE_ROOT")


def fake_only_env_names(env):
    """The fake-only variables that are set (non-empty) in env."""
    names = [k for k in FAKE_ONLY_ENV if env.get(k)]
    names.extend(sorted(k for k in env if k.startswith(FAKE_ENV_PREFIX) and env.get(k)))
    return names


def _real(path):
    return os.path.realpath(path)


def _under(path, root):
    p, r = _real(path), _real(root)
    return p == r or p.startswith(r.rstrip(os.sep) + os.sep)


def _port_overrides(argv_sets):
    """{model: port string} from `--set port.<model>=P` entries (the last one wins)."""
    ports = {}
    for item in argv_sets or ():
        key, eq, value = str(item).partition("=")
        if eq and key.startswith("port."):
            ports[key[len("port."):]] = value.strip()
    return ports


def fake_guard(env, fake_flag, argv_sets=(), models=INI_MODELS):
    """(fake, problems). Fake mode iff fake_flag. It REQUIRES AUTOWARE_TT_TTSERVE (a fake server script that is not the
    real ttserve.sh), TTAW_HOME / HOME / TTAW_CHIP_LOCK / TTAW_STAMP_DIR / TTAW_TTM_CACHE_ROOT all under the temp
    directory, `docker` resolving to a stub under the temp directory (never docker-static), and every model's port
    overridden by `--set port.<model>=P` (argv_sets) with P in 1024..65535 and P != 20000. Without fake_flag it
    refuses AUTOWARE_TT_TTSERVE and every fake-only variable. problems != [] means exit 3, nothing started."""
    problems = []
    fake = bool(fake_flag)
    ttserve = env.get("AUTOWARE_TT_TTSERVE")
    if not fake:
        if ttserve:
            problems.append("AUTOWARE_TT_TTSERVE is set but --fake is not: a fake server may only be used with --fake")
        for name in fake_only_env_names(env):
            problems.append("%s is a fake-only variable and --fake is not set" % name)
        return False, problems
    if not ttserve:
        problems.append("--fake needs AUTOWARE_TT_TTSERVE (a fake ttserve script)")
    elif not os.path.isfile(ttserve):
        problems.append("AUTOWARE_TT_TTSERVE=%s is not a file" % ttserve)
    elif _real(ttserve) == _real(os.path.join(repo_root(), "scripts", "tt", "ttserve.sh")):
        problems.append("AUTOWARE_TT_TTSERVE is the REAL scripts/tt/ttserve.sh: a fake session must never use it")
    tmp = tempfile.gettempdir()
    if ttserve and os.path.isfile(ttserve) and not _under(os.path.dirname(os.path.abspath(ttserve)), tmp):
        problems.append("--fake needs AUTOWARE_TT_TTSERVE under %s (got %s)" % (tmp, ttserve))
    for name in FAKE_PATH_ENV:
        value = env.get(name)
        if not value:
            problems.append("--fake needs %s set to a path under %s" % (name, tmp))
            continue
        probe = value if os.path.isdir(value) else os.path.dirname(os.path.abspath(value))
        if not _under(probe, tmp):
            problems.append("--fake needs %s under %s (got %s)" % (name, tmp, value))
    docker = shutil.which("docker", path=env.get("PATH"))
    if not docker:
        problems.append("--fake needs a `docker` stub on PATH under %s (none found)" % tmp)
    elif "docker-static" in docker or "docker-static" in _real(docker):
        problems.append("`docker` resolves to %s (docker-static, the real engine): a fake session needs a stub" % docker)
    elif not _under(docker, tmp):
        problems.append("`docker` resolves to %s, not to a stub under %s" % (docker, tmp))
    ports = _port_overrides(argv_sets)
    for model in models:
        value = ports.get(model)
        if value is None:
            problems.append("--fake needs --set port.%s=P with a port that is not %d" % (model, REAL_PORT))
            continue
        if not value.isdigit() or not (1024 <= int(value) <= 65535):
            problems.append("--set port.%s=%s is not a port in 1024..65535" % (model, value))
        elif int(value) == REAL_PORT:
            problems.append("--set port.%s=%d: port %d is where a real server may answer; a fake session never uses it"
                            % (model, REAL_PORT, REAL_PORT))
    return True, problems


# ----------------------------------------------------------------------------------------------- allow-list of external calls
def _base(path):
    return os.path.basename(str(path))


def _is_python(path):
    b = _base(path)
    return b == "python" or re.match(r"^python3(\.[0-9]+)?$", b) is not None or str(path) == sys.executable


def _split_cli(args):
    """Split the tokens after autoware_tt.py into (globals problems, verb, verb tokens, tail after '--')."""
    tail = []
    if "--" in args:
        i = args.index("--")
        args, tail = args[:i], args[i + 1:]
    rest, i, problem = [], 0, None
    while i < len(args):
        a = args[i]
        name, eq, _inline = a.partition("=")
        if name in ("--layout", "--set"):
            if not eq:
                if i + 1 >= len(args):
                    problem = "%s needs a value" % a
                    break
                i += 1
        elif a in ("--json", "--dry-run", "--no-color", "-q"):
            pass
        elif name == "--config":
            problem = "--config is not allowed (the harness uses the committed ini)"
            break
        else:
            rest.append(a)
        i += 1
    return problem, (rest[0] if rest else None), rest[1:], tail


_CLI_RULES = {
    # verb: (flags without value, flags with a value, min positionals, max positionals)
    "plan": ((), (), 0, 0),
    "url": (("--host",), (), 1, 1),
    "status": ((), (), 0, 5),
    "cache-check": (("--no-hash", "--no-docker"), (), 0, 5),
    "warm": (("--no-request",), ("--lock-wait",), 1, 1),
    "up": (("--no-request",), ("--wait",), 1, 1),
    "down": (("--include-foreign",), (), 1, 1),
    "switch": (("--yes", "--include-foreign", "--no-request"), ("--wait",), 1, 1),
}
_LAUNCH_TAIL_REFUSED = ("--keep", "--rviz", "--reuse", "--no-drive", "--cuda-graph", "--planner", "--backend", "--tt-url",
                        "--ws", "--map")


def _cli_problem(args):
    problem, verb, toks, tail = _split_cli(list(args))
    if problem:
        return problem
    if verb not in CLI_VERBS:
        return "autoware_tt.py verb '%s' is not allowed (allowed: %s)" % (verb, " ".join(CLI_VERBS))
    if tail and verb != "launch":
        return "arguments after '--' are only allowed for launch"
    if verb == "launch":
        valued, pos, i = {}, [], 0
        while i < len(toks):
            t = toks[i]
            if t in ("--backend", "--profile"):
                if i + 1 >= len(toks):
                    return "%s needs a value" % t
                valued[t] = toks[i + 1]
                i += 2
                continue
            if t.startswith("-"):
                return "launch flag %s is not allowed" % t
            pos.append(t)
            i += 1
        if len(pos) != 1 or pos[0] not in ("planning", "logging"):
            return "launch takes planning or logging"
        if valued.get("--backend") != "tt":
            return "launch must be --backend tt (a tensorrt launch would use the GPU stack)"
        for t in tail:
            if t in _LAUNCH_TAIL_REFUSED:
                return "launch passthrough flag %s is not allowed" % t
        if pos[0] == "planning" and "--no-gpu" not in tail:
            return "launch planning must pass --no-gpu (the GPU stays hidden)"
        return None
    flag_ok, valued_ok, lo, hi = _CLI_RULES[verb]
    pos, i = [], 0
    while i < len(toks):
        t = toks[i]
        name = t.partition("=")[0]
        if name in valued_ok:
            if "=" not in t:
                if i + 1 >= len(toks):
                    return "%s needs a value" % t
                i += 1
        elif t in flag_ok:
            pass
        elif t.startswith("-"):
            return "%s flag %s is not allowed" % (verb, t)
        else:
            pos.append(t)
        i += 1
    if not (lo <= len(pos) <= hi):
        return "%s takes %d..%d model arguments, got %d" % (verb, lo, hi, len(pos))
    allowed = READ_ONLY_MODELS if verb in ("url", "status", "cache-check") else ALLOWED_SPECS
    for spec in pos:
        if spec not in allowed:
            return "%s: spec '%s' is not allowed (the harness passes the explicit profile: %s)" % (verb, spec, " ".join(ALLOWED_SPECS))
    return None


def docker_args_problem(args):
    """Problem text for `docker <args>` that is not on the allow-list, None when it is allowed."""
    args = list(args)
    if not args or not all(isinstance(a, str) for a in args):
        return "docker: empty or non-string arguments"
    verb = args[0]
    if verb not in DOCKER_ALLOWED:
        return "docker %s is not allowed (allowed: %s)" % (verb, " ".join(DOCKER_ALLOWED))
    rest = args[1:]
    if verb == "network":
        return None if rest[:1] == ["ls"] else "docker network: only `ls` is allowed"
    if verb == "logs":
        if any(a in ("-f", "--follow") or a.startswith("--follow=") for a in rest):
            return "docker logs -f would never return"
        return None
    if verb == "stop":
        if len(rest) != 3 or rest[0] != "-t" or not rest[1].isdigit():
            return "docker stop needs exactly `-t SECONDS NAME`"
        if rest[2] != VIZ_CONTAINER and rest[2] not in NODE_CONTAINER_NAMES:
            return "docker stop %s is not allowed (only %s and the node containers %s)" % (rest[2], VIZ_CONTAINER, " ".join(NODE_CONTAINER_NAMES))
        return None
    if verb == "rm":
        if len(rest) != 1 or rest[0] not in NODE_CONTAINER_NAMES:
            return "docker rm takes exactly one own node container (%s), never -f" % " ".join(NODE_CONTAINER_NAMES)
        return None
    if verb == "exec":
        if len(rest) < 2 or rest[0] != VIZ_CONTAINER:
            return "docker exec is only allowed in %s" % VIZ_CONTAINER
        cmd = rest[1:]
        if cmd[0] == "ps":
            return None
        if cmd[:4] == ["ros2", "topic", "echo", "--once"]:
            return None
        return "docker exec %s: only `ps ...` and `ros2 topic echo --once ...` are allowed" % VIZ_CONTAINER
    return None


def _resolve(path, repo):
    """An argv path as the child will see it: relative paths are relative to the repository (children run with cwd=repo)."""
    return path if os.path.isabs(path) else os.path.join(repo, path)


def _same(a, b):
    return _real(a) == _real(b)


def _flag_value(args, flag):
    """The token after `flag` in args, None when the flag is absent or last."""
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args):
            return args[i + 1]
    return None


def classify_call(argv, env=None, fake=False, repo=None):
    """(kind, problem). kind is cli | docker | node | param_maker | restore | nvidia-smi | ttserve | None; problem is None
    when the call is on the allow-list, else the reason. Pure: nothing is executed; paths are compared by realpath. In
    fake mode the scripts named by TTAW_P5_NODE_SCRIPTS (a directory), TTAW_P5_RUN_RVIZ_SIM and AUTOWARE_TT_TTSERVE
    stand in for the real ones."""
    env = os.environ if env is None else env
    repo = repo or repo_root()
    if not argv or not all(isinstance(a, str) for a in argv):
        return None, "empty or non-string argv"
    prog, args = argv[0], list(argv[1:])
    b = _base(prog)
    scripts_tt = os.path.join(repo, "scripts", "tt")
    scripts_aw = os.path.join(repo, "scripts", "autoware")
    fake_scripts = env.get("TTAW_P5_NODE_SCRIPTS") if fake else None
    fake_ttserve = env.get("AUTOWARE_TT_TTSERVE") if fake else None
    fake_restore = env.get("TTAW_P5_RUN_RVIZ_SIM") if fake else None

    def in_script_dir(path):
        d = os.path.dirname(os.path.abspath(_resolve(path, repo)))
        return _same(d, scripts_aw) or bool(fake_scripts and _same(d, fake_scripts))

    if _is_python(prog):
        if args[:2] != ["-B", "-I"] or len(args) < 3:
            return None, "python must be run as `python3 -B -I SCRIPT`"
        script, rest = args[2], args[3:]
        if _same(_resolve(script, repo), os.path.join(scripts_tt, "autoware_tt.py")):
            return "cli", _cli_problem(rest)
        if _base(script) in PARAM_MAKERS and in_script_dir(script):
            if _flag_value(rest, "--backend") != "tt":
                return "param_maker", "%s must be called with --backend tt" % _base(script)
            return "param_maker", None
        return None, "python script %s is not allowed" % script
    if b == "docker":
        return "docker", docker_args_problem(args)
    if b == "nvidia-smi":
        if args and all(a.startswith(("--query-compute-apps=", "--format=")) for a in args) \
                and any(a.startswith("--query-compute-apps=") for a in args):
            return "nvidia-smi", None
        return "nvidia-smi", "only `nvidia-smi --query-compute-apps=... --format=...` is allowed"
    target = _resolve(prog, repo)
    if fake_ttserve and _same(target, fake_ttserve):
        if args[:1] and args[0] in TTSERVE_ALLOWED:
            return "ttserve", None
        return "ttserve", "fake ttserve verb %s is not in %s" % (args[:1], " ".join(TTSERVE_ALLOWED))
    if b == "ttserve.sh":
        if not _same(target, os.path.join(scripts_tt, "ttserve.sh")):
            return "ttserve", "ttserve.sh path %s is not the repository's" % prog
        if args[:2] == ["stop", "diffusion-planner"] and len(args) <= 3:
            return "ttserve", None
        return "ttserve", "the real ttserve.sh is only called as `stop diffusion-planner` (the single take-down fallback)"
    if b in NODE_SCRIPTS:
        if not in_script_dir(prog):
            return "node", "%s must be the script of the repository (scripts/autoware), not a copy" % prog
        if _flag_value(args, "--backend") != "tt":
            return "node", "%s must be called with --backend tt (never tensorrt: that is the GPU path)" % b
        if "--no-gpu" in args:
            return "node", "%s --no-gpu is the TensorRT negative control, not a rehearsal call" % b
        return "node", None
    if b == RESTORE_SCRIPT or (fake_restore and _same(target, fake_restore)):
        if not (_same(target, os.path.join(scripts_aw, RESTORE_SCRIPT)) or (fake_restore and _same(target, fake_restore))):
            return "restore", "run_rviz_sim.sh must be run FROM THE REPOSITORY PATH (the container bind-mounts scripts/autoware), never from a copy"
        if _flag_value(args, "--backend") != "tt":
            return "restore", "run_rviz_sim.sh must be called with --backend tt"
        return "restore", None
    return None, "%s is not an allowed program" % prog


def check_call(argv, env=None, fake=False, repo=None):
    """kind of an allowed call; raises CallRefused (exit 3) with the reason otherwise."""
    kind, problem = classify_call(argv, env, fake, repo)
    if problem:
        raise CallRefused("%s: %s" % (shell_line(argv), problem))
    return kind


# ----------------------------------------------------------------------------------------------- console stamps
def parse_stamped(text):
    """[(offset seconds or None, line)] of a console text; a line without a `+N ` stamp has offset None."""
    out = []
    for line in text.splitlines():
        m = STAMP_RE.match(line)
        out.append((float(m.group(1)), m.group(2)) if m else (None, line))
    return out


def strip_stamps(text):
    """The text without the `+N ` prefixes and without the harness's own `# ...` lines."""
    return "\n".join(line for _off, line in parse_stamped(text) if not line.startswith("# "))


# ----------------------------------------------------------------------------------------------- session store
def new_manifest(session, directory, fake=False, plan_path=None, plan_sha=None, fingerprint=None, settings=None, git=None,
                 chain_before=None):
    """The initial session.json (schema ttaw-p5-session/1); the verbs fill what they learn through Session.update()."""
    return {
        "schema": SCHEMA_SESSION, "session": session, "dir": directory, "fake": bool(fake), "created_utc": iso(now()),
        "plan": {"path": plan_path, "sha256": plan_sha, "readiness_fingerprint": fingerprint},
        "settings": dict(settings or {}),
        "git": git or {"head": None, "dirty": []},
        "chain_pins": {"before": dict(chain_before or {}), "after": None, "drift": []},
        "owner_start": {"containers": [], "planner_health": None, "planner_last_predict_utc": None,
                        "rviz_assist_args": dict(DEFAULT_RVIZ_ASSIST)},
        "flags": dict((k, False) for k in FLAG_NAMES),
        "t_exclusive_start": None, "t_exclusive_end": None, "deviations": [], "exit_code": None, "finished_utc": None,
    }


_STEP_FILE_RE = re.compile(r"^([0-9]{4})__(.+)\.a([0-9]+)\.json$")


class Session(object):
    """One session directory S = $TTAW_HOME/logs/p5_<id>/. Construction has no side effects; create() makes the directory.
    Every write is atomic (tmp + rename + fsync) or a single O_APPEND write, so a reader (status, report, a crashed
    run's recovery) never sees a half-written record."""

    def __init__(self, directory, echo=None):
        self.dir = os.path.abspath(directory)
        self.echo = echo                     # a text stream that log() also writes to (None = file only)
        self._lock = threading.RLock()
        self.read_problems = []              # step files that could not be read

    # ----------------------------------------------------------------------------- paths
    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    @property
    def session_file(self):
        return self.path("session.json")

    @property
    def events_file(self):
        return self.path("events.jsonl")

    @property
    def deviations_file(self):
        return self.path("deviations.txt")

    @property
    def steps_dir(self):
        return self.path("steps")

    def console(self, step_id, attempt):
        """S/console/<step_id>.a<attempt>.txt"""
        return self.path("console", "%s.a%d.txt" % (step_id, int(attempt)))

    def node_dir(self, step_id, attempt):
        """S/nodes/<step_id>.a<attempt>/ (SIM_LOG_ROOT or --out of a node run)"""
        return self.path("nodes", "%s.a%d" % (step_id, int(attempt)))

    def serve_dir(self, container, t_spawn):
        """S/serve/<container>.<t_spawn>/ (state copies, stop log, bench.json); t_spawn as the state file spells it."""
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(t_spawn))
        return self.path("serve", "%s.%s" % (container, safe))

    # ----------------------------------------------------------------------------- create / read / update
    @classmethod
    def create(cls, directory, manifest, echo=None):
        """Make the session directory and write session.json. Refuses (SessionError) an existing non-empty directory:
        a repeat is a new id."""
        if os.path.isdir(directory) and os.listdir(directory):
            raise SessionError("session directory %s exists and is not empty: use a new --session id" % directory)
        if os.path.exists(directory) and not os.path.isdir(directory):
            raise SessionError("%s exists and is not a directory" % directory)
        for sub in ("",) + SESSION_SUBDIRS:
            os.makedirs(os.path.join(directory, sub) if sub else directory, exist_ok=True)
        s = cls(directory, echo=echo)
        write_json_atomic(s.session_file, manifest)
        s.event("note", text="session created", session=manifest.get("session"))
        return s

    def exists(self):
        return os.path.isfile(self.session_file)

    def read(self):
        """session.json as a dict; SessionError when it is missing or not a JSON object."""
        data = read_json(self.session_file)
        if not isinstance(data, dict):
            raise SessionError("no readable session.json in %s" % self.dir)
        return data

    def read_or_none(self):
        data = read_json(self.session_file)
        return data if isinstance(data, dict) else None

    @property
    def fake(self):
        data = self.read_or_none()
        return bool(data and data.get("fake"))

    def update(self, **changes):
        """Set mutable fields of session.json atomically. A name in FLAG_NAMES (or already in `flags`) goes into
        manifest['flags']; a name in TOP_MUTABLE is a top-level key; anything else is a KeyError. A flag change is
        also written to the ledger (ev 'flag'). Returns the new manifest."""
        with self._lock:
            data = self.read()
            flags = data.setdefault("flags", {})
            changed = {}
            for k, v in changes.items():
                if k in FLAG_NAMES or k in flags:
                    flags[k] = v
                    changed[k] = v
                elif k in TOP_MUTABLE:
                    data[k] = v
                else:
                    raise KeyError("session.json has no mutable field '%s'" % k)
            write_json_atomic(self.session_file, data)
        for k, v in changed.items():
            self.event("flag", name=k, value=v)
        return data

    # ----------------------------------------------------------------------------- ledger, log, deviations
    def event(self, ev, **fields):
        """Append {t, utc, ev, ...fields} to events.jsonl (the ledger). ev: call | flag | note | deviation | signal."""
        t = now()
        rec = {"t": t, "utc": iso(t, ms=True), "ev": ev}
        rec.update(fields)
        line = json.dumps(rec, ensure_ascii=True, sort_keys=False)
        with self._lock:
            _append_line(self.events_file, line)
        return rec

    def read_events(self):
        """[event dict] of events.jsonl (unreadable lines are skipped)."""
        out = []
        try:
            with open(self.events_file, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(rec, dict):
                        out.append(rec)
        except OSError:
            pass
        return out

    def log(self, text, tag="p5"):
        """One UTC-stamped line in orchestrator.log (and on self.echo when set); returns the line."""
        line = "[%s %s] %s" % (tag, time.strftime("%H:%M:%S", time.gmtime(now())), text)
        with self._lock:
            try:
                _append_line(self.path("orchestrator.log"), line)
            except OSError:
                pass
        if self.echo is not None:
            try:
                self.echo.write(line + "\n")
                self.echo.flush()
            except (OSError, ValueError):
                pass
        return line

    def add_command(self, text):
        """One line in commands.txt (what the operator ran)."""
        _append_line(self.path("commands.txt"), "%s %s" % (iso(now()), text))

    def deviation(self, text, numeric=False):
        """One line in deviations.txt, prefixed '[numeric] ' when the departure changes a number, deadline, rate,
        instrument, selection or order. A line that is already there is not added again. Returns True when added."""
        line = ("[numeric] " + text) if numeric else text
        line = line.replace("\n", " ").strip()
        with self._lock:
            have = []
            try:
                with open(self.deviations_file, "r", encoding="utf-8", errors="replace") as fh:
                    have = [x.rstrip("\n") for x in fh]
            except OSError:
                pass
            if line in have:
                return False
            _append_line(self.deviations_file, line)
            if self.exists():
                data = self.read()
                devs = data.setdefault("deviations", [])
                if line not in devs:
                    devs.append(line)
                    write_json_atomic(self.session_file, data)
        self.event("deviation", text=line, numeric=bool(numeric))
        return True

    def read_deviations(self):
        try:
            with open(self.deviations_file, "r", encoding="utf-8", errors="replace") as fh:
                return [x.rstrip("\n") for x in fh if x.strip()]
        except OSError:
            return []

    # ----------------------------------------------------------------------------- step records
    def _step_files(self):
        """[(seq, step_id, attempt, path)] sorted by seq."""
        out = []
        try:
            names = os.listdir(self.steps_dir)
        except OSError:
            return out
        for name in names:
            m = _STEP_FILE_RE.match(name)
            if m:
                out.append((int(m.group(1)), m.group(2), int(m.group(3)), os.path.join(self.steps_dir, name)))
        out.sort()
        return out

    def next_seq(self):
        """The next free step sequence number (max existing + 1; 1 for an empty session)."""
        files = self._step_files()
        return (files[-1][0] + 1) if files else 1

    def write_step(self, rec):
        """Write one attempt record steps/<seq:04d>__<step_id>.a<attempt>.json (atomic, never overwritten). Fills schema,
        fake, seq and t_written when absent. Returns the path."""
        with self._lock:
            if not isinstance(rec, dict) or not rec.get("step_id"):
                raise SessionError("a step record needs a step_id")
            attempt = rec.get("attempt")
            if not (isinstance(attempt, int) and attempt >= 1):
                raise SessionError("a step record needs an integer attempt >= 1")
            if rec.get("status") not in STEP_STATUSES:
                raise SessionError("step status '%s' is not one of %s" % (rec.get("status"), " ".join(STEP_STATUSES)))
            if rec.get("kind") not in STEP_KINDS:
                raise SessionError("step kind '%s' is not one of %s" % (rec.get("kind"), " ".join(STEP_KINDS)))
            rec = dict(rec)
            rec.setdefault("schema", SCHEMA_STEP)
            if "fake" not in rec:
                rec["fake"] = self.fake
            if not isinstance(rec.get("seq"), int):
                rec["seq"] = self.next_seq()
            rec.setdefault("t_written", now())
            os.makedirs(self.steps_dir, exist_ok=True)
            path = os.path.join(self.steps_dir, "%04d__%s.a%d.json" % (rec["seq"], rec["step_id"], attempt))
            for _seq, other_id, other_attempt, other_path in self._step_files():
                if (other_id, other_attempt) == (rec["step_id"], attempt) or other_path == path:
                    raise SessionError("step record %s attempt %d already exists (records are written once)" % (rec["step_id"], attempt))
            write_json_atomic(path, rec)
        return path

    def read_steps(self):
        """Every step record in sequence order. A file that cannot be read is skipped and named in self.read_problems."""
        self.read_problems = []
        out = []
        for seq, step_id, attempt, path in self._step_files():
            rec = read_json(path)
            if isinstance(rec, dict):
                out.append(rec)
            else:
                self.read_problems.append(path)
        return out

    def attempts(self, step_id):
        """The records of a step in attempt order, except not_run (a not_run record is no attempt)."""
        recs = [r for r in self.read_steps() if r.get("step_id") == step_id and r.get("status") != "not_run"]
        recs.sort(key=lambda r: (r.get("attempt") or 0, r.get("seq") or 0))
        return recs

    def next_attempt(self, step_id):
        """The next free attempt number of a step: max(attempt) + 1 over EVERY record file of that step, a not_run
        record included (write_step refuses a second record with the same step_id and attempt, so a number taken by a
        not_run record is taken). attempts() still leaves not_run out of the report's view."""
        taken = [att for _seq, sid, att, _path in self._step_files() if sid == step_id]
        return (max(taken) + 1) if taken else 1

    def first_completed(self, step_id):
        """The first attempt with status ok or bad_result (that attempt IS the run), else None. infra_failed, refused,
        interrupted, pending_lock and not_run are not completed."""
        for rec in self.attempts(step_id):
            if rec.get("status") in COMPLETED_STATUSES:
                return rec
        return None

    def not_run(self, step_id, kind, reason, **extra):
        """Write an explicit not_run record with its reason (attempt = next free number). Idempotent: when the newest
        record of the step is already a not_run with the same reason, nothing is written and that record's path is
        returned (a repeated deferral, e.g. a second `drive` that stops at the same limit). A different reason, or a
        not_run after a real attempt, is a new record. A later `drive --resume` runs the step as the next attempt."""
        with self._lock:
            mine = [f for f in self._step_files() if f[1] == step_id]
            if mine:
                last = max(mine, key=lambda f: f[2])
                rec_last = read_json(last[3])
                if (isinstance(rec_last, dict) and rec_last.get("status") == "not_run"
                        and (rec_last.get("reasons") or {}).get("not_run") == reason):
                    return last[3]
            rec = {"step_id": step_id, "kind": kind, "status": "not_run", "attempt": self.next_attempt(step_id),
                   "reasons": {"not_run": reason}}
            rec.update(extra)
            return self.write_step(rec)


# ----------------------------------------------------------------------------------------------- running a child
_ABANDONED = []      # Popen objects of abandoned children, kept so that nothing reaps or warns about them


def _drain(reader, buf, text_out, t0, sink, flush_partial=False):
    """Read what the child wrote since the last call, cut it into lines, stamp each with the time it was SEEN."""
    data = reader.read()
    if data:
        buf.append(data)
    joined = b"".join(buf)
    buf[:] = []
    lines = joined.split(b"\n")
    last = lines.pop()
    if flush_partial and last:
        lines.append(last)
        last = b""
    if last:
        buf.append(last)
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r")
        stamped = "+%.3f %s" % (now() - t0, line)
        text_out.append(stamped)
        if sink is not None:
            sink.write(stamped + "\n")
            sink.flush()


def run_logged(argv, env, session, step_id, attempt, cwd, timeout=None, name=None, info=None, enforce=True, fake=None,
               on_spawn=None):
    """Run one external call and keep its output. Returns (rc, t0, t1, text); text is exactly what was appended to
    S/console/<step_id>.a<attempt>.txt (every line `+<seconds since t0> `, plus the harness's own `# ...` lines).

    * argv is checked against the allow-list first (enforce=True): CallRefused, nothing started. `fake` tells the check
      whether fake-only scripts may be used (default: the session's own fake flag).
    * The child runs in its OWN SESSION (start_new_session=True), stdin /dev/null, stdout and stderr merged into an
      unlinked temp file (not a pipe: a detached grandchild such as a ttserve holder cannot hold this reader), polled
      every 50 ms. The child is never forced to stop. After `timeout` seconds it gets SIGTERM (Popen.terminate); if it has not
      ended after TERM_GRACE_S more seconds it is abandoned (rc RC_ABANDONED, the process is left running).
    * rc: the exit code; RC_TIMEOUT (124) when a timeout SIGTERM ended it; RC_ABANDONED (125); RC_NOT_RUN (127) when
      the program could not be started.
    * name labels the call inside the step (down, up_start, up_smoke, node, ...): the ledger id is step_id.name.
      `info` (a dict) is filled with pid, timed_out, terminated, abandoned, console path. on_spawn(proc) is called
      right after the start."""
    argv = [str(a) for a in argv]
    env = dict(os.environ if env is None else env)
    if fake is None:
        fake = bool(session.fake) if session is not None else False
    if enforce:
        check_call(argv, env, fake)
    info = info if info is not None else {}
    info.update({"timed_out": False, "terminated": False, "abandoned": False, "pid": None})
    call_id = "%s.%s" % (step_id, name) if name else step_id
    if session is not None and not os.path.isdir(session.dir):
        raise SessionError("session directory %s does not exist (Session.create first)" % session.dir)
    console_path = session.console(step_id, attempt) if session is not None else None
    info["console"] = console_path
    sink = None
    if console_path:
        os.makedirs(os.path.dirname(console_path), exist_ok=True)
        sink = open(console_path, "a", encoding="utf-8", errors="replace")
    text_out = []
    t0 = now()

    def put(line):
        stamped = "+%.3f %s" % (now() - t0, line)
        text_out.append(stamped)
        if sink is not None:
            sink.write(stamped + "\n")
            sink.flush()

    put("# call %s t0=%.6f" % (name or "-", t0))
    put("# argv: %s" % shell_line(argv))
    fd, tmp_path = tempfile.mkstemp(prefix="ttaw-p5-")
    reader = open(tmp_path, "rb")
    try:
        os.unlink(tmp_path)
    except OSError:
        pass
    proc = None
    rc = RC_NOT_RUN
    try:
        try:
            proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT,
                                    close_fds=True, start_new_session=True)
        except OSError as exc:
            put("# cannot run %s: %s" % (argv[0], exc))
        finally:
            os.close(fd)
        if proc is not None:
            info["pid"] = proc.pid
            if on_spawn is not None:
                on_spawn(proc)
            buf = []
            t_term = None
            while True:
                try:
                    code = proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    code = None
                _drain(reader, buf, text_out, t0, sink)
                if code is not None:
                    rc = RC_TIMEOUT if info["terminated"] else code
                    break
                elapsed = now() - t0
                if timeout is not None and t_term is None and elapsed > timeout:
                    info["timed_out"] = True
                    info["terminated"] = True
                    t_term = now()
                    put("# timeout after %d s: SIGTERM sent to pid %d (the child is never forced to stop)" % (int(timeout), proc.pid))
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                elif t_term is not None and now() - t_term > TERM_GRACE_S:
                    info["abandoned"] = True
                    put("# the child did not end %d s after SIGTERM: ABANDONED (left running, pid %d)" % (int(TERM_GRACE_S), proc.pid))
                    _ABANDONED.append(proc)
                    rc = RC_ABANDONED
                    break
            _drain(reader, buf, text_out, t0, sink, flush_partial=True)
        t1 = now()
        put("# exit rc=%s t1=%.6f" % (rc, t1))
    finally:
        reader.close()
        if sink is not None:
            try:
                os.fsync(sink.fileno())
            except OSError:
                pass
            sink.close()
    t1 = now()
    if session is not None:
        try:
            session.event("call", id=call_id, argv=argv, t0=t0, t1=t1, rc=rc, step_id=step_id, attempt=int(attempt),
                          timed_out=info["timed_out"], abandoned=info["abandoned"])
        except OSError:
            pass
    return rc, t0, t1, "\n".join(text_out) + "\n"


# ----------------------------------------------------------------------------------------------- ttserve state and output parsers
def read_state(path):
    """The key=value lines of a ttserve state file as a dict of strings; None when the file cannot be read. Missing or
    empty fields are simply absent or ''."""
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


def state_float(state, key):
    """A state field as a float, None when absent, empty or not a number."""
    try:
        return float((state or {}).get(key))
    except (TypeError, ValueError):
        return None


def _plain(text):
    """Text without console stamps (the parsers below accept stamped and unstamped text)."""
    return strip_stamps(text) if text and re.search(r"(?m)^\+\d", text) else (text or "")


_STOP_TOOK_RE = re.compile(r"tt-model stop took ([0-9.]+) s")
_STOP_TOTAL_RE = re.compile(r"total stop time ([0-9.]+) s(?:; holder phase (\S+), exit code '([^']*)')?")
_STOP_FAIL_RE = re.compile(r"^\s*\[FAIL\]\s+(\S+)\s*(.*)$")
_STOP_OK_RE = re.compile(r"^\s*\[ ok \]\s+(\S+)\s*(.*)$")


def parse_stop_text(text):
    """Facts of a `ttserve.sh stop` / `autoware_tt.py down` console: tt_model_stop_s ('tt-model stop took X s'),
    total_stop_s ('total stop time X s', logged BEFORE the post-check), holder_phase, exit_code, clean (True for
    'clean shutdown', False for 'NOT clean', None when neither line is there), fail_lines ([FAIL] lines of the
    post-check as [check, text]), ok_lines, still_alive (lines saying the holder is still alive), mesh_reset_lines,
    orphan (the server's holder was already dead), post_check (True all [ ok ] and no [FAIL], False when a [FAIL],
    None when the post-check did not run). Values that are not in the text are None, never 0."""
    t = _plain(text)
    out = {"tt_model_stop_s": None, "total_stop_s": None, "holder_phase": None, "exit_code": None, "clean": None,
           "fail_lines": [], "ok_lines": [], "still_alive": [], "mesh_reset_lines": [], "orphan": False, "post_check": None}
    m = _STOP_TOOK_RE.search(t)
    if m:
        out["tt_model_stop_s"] = float(m.group(1))
    m = _STOP_TOTAL_RE.search(t)
    if m:
        out["total_stop_s"] = float(m.group(1))
        out["holder_phase"] = m.group(2)
        out["exit_code"] = m.group(3)
    if "NOT clean" in t:
        out["clean"] = False
    elif "clean shutdown" in t:
        out["clean"] = True
    for line in t.splitlines():
        m = _STOP_FAIL_RE.match(line)
        if m:
            out["fail_lines"].append([m.group(1), m.group(2).strip()])
        m = _STOP_OK_RE.match(line)
        if m:
            out["ok_lines"].append([m.group(1), m.group(2).strip()])
        if "still alive after" in line:
            out["still_alive"].append(line.strip())
        if not line.startswith("[ttserve") and re.search(r"mesh reset|killed|did not exit", line):
            out["mesh_reset_lines"].append(line.strip())
        if "ORPHAN recovery" in line:
            out["orphan"] = True
    if out["fail_lines"] or out["still_alive"]:
        out["post_check"] = False
    elif out["ok_lines"]:
        out["post_check"] = True
    return out


_READY_RE = re.compile(r"READY: phase=(\S+) /health=(\S+), ([0-9.]+) s after the start call")


def parse_ready_line(text):
    """{'phase', 'health', 'seconds_after_start_call'} of ttserve's 'READY: phase=ready /health=ok, X s after the start
    call' line (X counts from t_spawn, 0.1 s resolution), None when the line is not there."""
    m = _READY_RE.search(_plain(text))
    if not m:
        return None
    return {"phase": m.group(1), "health": m.group(2), "seconds_after_start_call": float(m.group(3))}


def _number_or_none(text):
    try:
        return float(str(text).strip())
    except ValueError:
        return None


_BOOT_LINES = (
    ("lock_wait_s", re.compile(r"lock wait \(spawn -> lock held\)\s*:\s*([0-9.]+) s")),
    ("preflight_s", re.compile(r"in-lock pre-flight\s*:\s*([0-9.]+) s")),
    ("serve_inner_s", re.compile(r"tt-model serve \(prefetch\+run\+ready\)\s*:\s*([0-9.]+) s")),
    ("serve_to_container_s", re.compile(r"serve start -> container started\s*:\s*([0-9.]+) s")),
    ("container_to_startup_s", re.compile(r"container started -> 'startup complete'\s*:\s*([0-9.]+) s")),
    ("start_call_to_ready_s", re.compile(r"start call -> serve returned \(READY\)\s*:\s*([0-9.]+) s")),
)


def parse_boot_summary(text):
    """The boot summary ttserve prints after READY: lock_wait_s, preflight_s, serve_inner_s, serve_to_container_s,
    container_to_startup_s, start_call_to_ready_s (floats, 0.1 s resolution: a cross-check of the state-file stamps),
    boot_ms / warmup_ms (from '/info boot_ms / warmup_ms : A / B': a float, None for 'None' or when B is a dict of
    phases, which stays in warmup_text), info_device (text),
    jit_cache ({'dir','at_serve_start','at_ready'} human-readable sizes), loadavg ([1, 5, 15 min floats]).
    Every field that is not printed is None."""
    t = _plain(text)
    out = dict((k, None) for k, _ in _BOOT_LINES)
    out.update({"boot_ms": None, "warmup_ms": None, "warmup_text": None, "info_device": None, "jit_cache": None, "loadavg": None})
    for key, rx in _BOOT_LINES:
        m = rx.search(t)
        if m:
            out[key] = float(m.group(1))
    m = re.search(r"/info boot_ms / warmup_ms\s*:\s*(.+?) / (.*)$", t, re.M)
    if m:
        out["boot_ms"] = _number_or_none(m.group(1))
        out["warmup_text"] = m.group(2).strip()
        out["warmup_ms"] = _number_or_none(m.group(2))      # a dict (the planner reports its warm-up phases) stays text only
    m = re.search(r"/info device\s*:\s*(.+)$", t, re.M)
    if m:
        out["info_device"] = m.group(1).strip()
    m = re.search(r"JIT cache (\S+): (.+?) at serve start -> (.+?) at ready", t)
    if m:
        out["jit_cache"] = {"dir": m.group(1), "at_serve_start": m.group(2), "at_ready": m.group(3)}
    m = re.search(r"host loadavg at start call: ([0-9.]+) ([0-9.]+) ([0-9.]+)", t)
    if m:
        out["loadavg"] = [float(m.group(i)) for i in (1, 2, 3)]
    return out


_READY_IN_RE = re.compile(r"(\S+) ready in ([0-9.]+) s \((COLD|WARM) boot, JIT cache (.+?) -> (.+?)\); record written under (.+)$", re.M)


def parse_ready_in(text):
    """The line `autoware_tt.py warm` prints per profile: '<spec> ready in X s (COLD|WARM boot, JIT cache A -> B); record
    written under DIR'. Returns {'spec','ready_s','boot_kind','jit_before','jit_after','record_dir'} or None."""
    m = _READY_IN_RE.search(_plain(text))
    if not m:
        return None
    return {"spec": m.group(1), "ready_s": float(m.group(2)), "boot_kind": m.group(3), "jit_before": m.group(4),
            "jit_after": m.group(5), "record_dir": m.group(6).strip()}


# ----------------------------------------------------------------------------------------------- swap arithmetic
HEALTH_VS_SERVE_END_LIMIT_S = 4.0


def _diff(b, a):
    """b - a, None when either is missing."""
    return None if (a is None or b is None) else float(b) - float(a)


def swap_segments(calls, poller=None, state_old=None, state_new=None, stop=None, limit_s=HEALTH_VS_SERVE_END_LIMIT_S):
    """The `segments` and `cross_checks` objects of a swap record, from its parts (pure; the definitions are the ones
    of plan['segments']). Returns (segments, cross_checks, reasons); a value that cannot be computed is None and
    `reasons[name]` says why (never 0, never a guess).

      calls      {'down': {t0, t1}|None, 'up_start': {t0, t1}|None, 'up_smoke': {t0, t1}|None, 'switch': {t0, t1}|None}
                 (epoch seconds). The stepwise path has down + up_start + up_smoke ('down' is None for an entry: there
                 was no incumbent); the side swap has only 'switch'.
      poller     HealthPoller.result() of the NEW server
      state_old  read_state() of the OLD server's state file after its stop (t_exit), None for an entry
      state_new  read_state() of the NEW server's state file after its start (t_spawn, t_lock, t_serve_start,
                 t_serve_end, t_container_started, t_startup_complete)
      stop       parse_stop_text() of the stop console (tt_model_stop_s, total_stop_s)

    Via switch the start call's own t0 is not observable from outside (the incumbent is stopped inside the call), so
    start_to_health_s is t_health_ok - t_spawn (ttserve's own stamp), pre_spawn_s, start_cli_s, gap_* and first_request_s
    are None with a reason."""
    c = dict((k, v) for k, v in (calls or {}).items() if v)
    seg = dict((n, None) for n in SEGMENT_NAMES if n not in ("gap_swap_to_node_s", "node_ready_s", "swap_to_node_ready_s",
                                                              "first_inference_s", "swap_to_first_output_estimate_s",
                                                              "node_teardown_prev_s", "bag_lead_s", "health_vs_serve_end_s"))
    why = {}
    down, up_start, up_smoke, sw = c.get("down"), c.get("up_start"), c.get("up_smoke"), c.get("switch")
    t_health = (poller or {}).get("t_health_ok")
    sold, snew = state_old or {}, state_new or {}
    t_spawn, t_lock, t_sstart = state_float(snew, "t_spawn"), state_float(snew, "t_lock"), state_float(snew, "t_serve_start")
    t_send, t_cstart, t_ready = state_float(snew, "t_serve_end"), state_float(snew, "t_container_started"), state_float(snew, "t_startup_complete")
    stop_t0 = (down or sw or {}).get("t0")
    if down:
        seg["server_stop_s"] = _diff(down["t1"], down["t0"])
    else:
        why["server_stop_s"] = "no incumbent" if not sw else "not separable inside switch"
    seg["chip_release_s"] = _diff(state_float(sold, "t_exit"), stop_t0)
    if seg["chip_release_s"] is None:
        why["chip_release_s"] = "no incumbent" if stop_t0 is None else "the old state file has no t_exit"
    for key in ("tt_model_stop_s", "total_stop_s"):
        seg[key] = (stop or {}).get(key)
        if seg[key] is None:
            why[key] = "no incumbent" if stop_t0 is None else "not in the stop log"
    start_t0 = up_start["t0"] if up_start else None
    if down and up_start:
        seg["gap_stop_to_start_s"] = _diff(up_start["t0"], down["t1"])
    else:
        why["gap_stop_to_start_s"] = "no incumbent" if not down and not sw else "not separable inside switch"
    if up_start:
        seg["start_cli_s"] = _diff(up_start["t1"], up_start["t0"])
    else:
        why["start_cli_s"] = "not separable inside switch"
    if t_health is not None:
        seg["start_to_health_s"] = _diff(t_health, start_t0 if up_start else t_spawn)
        if not up_start and seg["start_to_health_s"] is not None:
            why["start_to_health_s"] = "via switch: counted from t_spawn (the start call's own t0 is not observable)"
    else:
        why["start_to_health_s"] = "the poller did not see /health ok"
    seg["pre_spawn_s"] = _diff(t_spawn, start_t0)
    if seg["pre_spawn_s"] is None:
        why["pre_spawn_s"] = "not separable inside switch" if not up_start else "no t_spawn in the state file"
    seg["lock_wait_s"] = _diff(t_lock, t_spawn)
    seg["preflight_s"] = _diff(t_sstart, t_lock)
    seg["serve_s"] = _diff(t_send, t_spawn)
    seg["container_to_startup_s"] = _diff(t_ready, t_cstart)
    for key in ("lock_wait_s", "preflight_s", "serve_s", "container_to_startup_s"):
        if seg[key] is None:
            why[key] = "the state file has no such stamp"
    seg["start_excl_lock_s"] = _diff(seg["start_to_health_s"], seg["lock_wait_s"]) if seg["start_to_health_s"] is not None and seg["lock_wait_s"] is not None else None
    if seg["start_excl_lock_s"] is None:
        why["start_excl_lock_s"] = "start_to_health_s or lock_wait_s is missing"
    if up_start and up_smoke:
        seg["gap_start_to_smoke_s"] = _diff(up_smoke["t0"], up_start["t1"])
    else:
        why["gap_start_to_smoke_s"] = "not separable inside switch"
    if up_smoke:
        seg["first_request_s"] = _diff(up_smoke["t1"], up_smoke["t0"])
    else:
        why["first_request_s"] = "not separable inside switch"
    ordered = [x for x in (down, up_start, up_smoke, sw) if x]
    if ordered:
        seg["swap_total_s"] = _diff(max(x["t1"] for x in ordered), min(x["t0"] for x in ordered))
    else:
        why["swap_total_s"] = "no call recorded"
    if sw and t_health is not None:
        seg["health_to_return_s"] = _diff(sw["t1"], t_health)
    else:
        why["health_to_return_s"] = "only defined via switch with a /health ok stamp"
    cross = {"health_vs_serve_end_s": _diff(t_health, t_send), "ok": None, "limit_s": float(limit_s)}
    if cross["health_vs_serve_end_s"] is None:
        why["health_vs_serve_end_s"] = "t_health_ok or t_serve_end is missing"
    else:
        cross["ok"] = abs(cross["health_vs_serve_end_s"]) <= float(limit_s)
    return seg, cross, why


# ----------------------------------------------------------------------------------------------- http
def http_get(url, timeout=3.0, max_bytes=1 << 20):
    """GET on the loopback or the network without any proxy. Returns (status, body text, error): (200, '...', None) for an
    answer (also for an HTTP error status), (None, None, 'refused: ...'|'timeout: ...'|'error: ...') otherwise."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as resp:
            return resp.status, resp.read(max_bytes).decode("utf-8", "replace"), None
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(max_bytes).decode("utf-8", "replace")
        except OSError:
            body = ""
        return exc.code, body, None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ConnectionRefusedError) or isinstance(exc, ConnectionRefusedError):
            kind = "refused"
        elif isinstance(reason, socket.timeout) or isinstance(exc, socket.timeout) or "timed out" in str(reason):
            kind = "timeout"
        else:
            kind = "error"
        return None, None, "%s: %s" % (kind, reason)


def http_get_json(url, timeout=3.0):
    """(status, parsed JSON or None, error)."""
    status, body, err = http_get(url, timeout)
    if body is None:
        return status, None, err
    try:
        return status, json.loads(body), None
    except ValueError:
        return status, None, "error: not JSON"


class HealthPoller(object):
    """Poll GET <url>/health every period_s (0.5 s timeout per probe) in a daemon thread and record when the server first
    answers ok. url is the server's base URL or its /health URL. With require_fail_first the poller is ARMED only after
    the first failed or refused answer (the old server on the same port must not count as the new one's health);
    otherwise it is armed at once. expect_model: an answer whose JSON names another model is not ok. After the first ok
    answer (while armed) it GETs /info once and the thread ends.

    result() is the `poller` object of a swap record: {period_s, url, armed_at, port_closed_at_arm, t_health_ok, info
    {model, boot_ms, warmup_ms}, n_polls, n_fail, stopped_before_ok}. t_health_ok is the time the ok answer was received
    (resolution = period_s plus one round trip)."""

    def __init__(self, url, period_s=0.5, require_fail_first=False, timeout_s=0.5, expect_model=None, info_timeout_s=3.0):
        base = url.rstrip("/")
        self.health_url = base if base.endswith("/health") else base + "/health"
        self.info_url = self.health_url[:-len("/health")] + "/info"
        self.period_s = float(period_s)
        self.require_fail_first = bool(require_fail_first)
        self.timeout_s = float(timeout_s)
        self.expect_model = expect_model
        self.info_timeout_s = float(info_timeout_s)
        self.t_start = None
        self.armed_at = None
        self.port_closed_at_arm = None
        self.t_health_ok = None
        self.info = None
        self.info_error = None
        self.n_polls = 0
        self.n_fail = 0
        self.last_error = None
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread = None

    def probe(self):
        """One probe: (ok, error text or None)."""
        status, body, err = http_get(self.health_url, self.timeout_s)
        if err is not None:
            return False, err
        if status is None or not (200 <= status < 300):
            return False, "http %s" % status
        try:
            data = json.loads(body) if body else {}
        except ValueError:
            data = None
        if isinstance(data, dict):
            if data.get("status") not in (None, "ok"):
                return False, "status %s" % data.get("status")
            if self.expect_model and data.get("model") not in (None, self.expect_model):
                return False, "answered by model %s" % data.get("model")
        return True, None

    def start(self):
        self.t_start = now()
        if not self.require_fail_first:
            self.armed_at = self.t_start
        self._thread = threading.Thread(target=self._run, name="ttaw-p5-health-poller")
        self._thread.daemon = True
        self._thread.start()
        return self

    def _run(self):
        try:
            while not self._stop.is_set():
                t_probe = now()
                ok, err = self.probe()
                t_answer = now()
                self.n_polls += 1
                if not ok:
                    self.n_fail += 1
                    self.last_error = err
                    if self.armed_at is None:
                        self.armed_at = t_answer
                    if self.port_closed_at_arm is None:
                        self.port_closed_at_arm = bool(err and err.startswith("refused"))
                elif self.armed_at is not None:
                    if self.port_closed_at_arm is None:
                        self.port_closed_at_arm = False
                    self.t_health_ok = t_answer
                    self._fetch_info()
                    break
                # an ok answer while still unarmed is the old server: keep waiting for the first failure
                delay = self.period_s - (now() - t_probe)
                if delay > 0:
                    self._stop.wait(delay)
        finally:
            self._done.set()

    def _fetch_info(self):
        status, data, err = http_get_json(self.info_url, self.info_timeout_s)
        if isinstance(data, dict):
            self.info = {"model": data.get("model"), "boot_ms": data.get("boot_ms"), "warmup_ms": data.get("warmup_ms")}
        else:
            self.info = {"model": None, "boot_ms": None, "warmup_ms": None}
            self.info_error = err or "http %s" % status

    def wait(self, timeout=None):
        """True when the poller saw the server ok (and finished), False after `timeout` seconds or after stop()."""
        self._done.wait(timeout)
        return self.t_health_ok is not None

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.timeout_s + self.info_timeout_s + 1.0)

    def result(self):
        return {"period_s": self.period_s, "url": self.health_url, "armed_at": self.armed_at,
                "port_closed_at_arm": self.port_closed_at_arm, "t_health_ok": self.t_health_ok,
                "info": self.info if self.info is not None else {"model": None, "boot_ms": None, "warmup_ms": None},
                "n_polls": self.n_polls, "n_fail": self.n_fail, "stopped_before_ok": self.t_health_ok is None}


# ----------------------------------------------------------------------------------------------- docker (allow-listed)
_DOCKER_VERDICT = {}


def find_docker(env=None):
    env = os.environ if env is None else env
    return shutil.which("docker", path=env.get("PATH"))


def _exec(path, args, env, timeout):
    """(rc, stdout, stderr) of a short read-only query. On a timeout the program gets SIGTERM (nothing stronger), rc is
    RC_TIMEOUT, and a program that ignores SIGTERM for 10 s is left running."""
    try:
        proc = subprocess.Popen([path] + list(args), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, close_fds=True, start_new_session=True)
    except FileNotFoundError:
        return RC_NOT_RUN, "", "%s not found" % path
    except PermissionError as exc:
        return 126, "", "%s not executable: %s" % (path, exc)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            _ABANDONED.append(proc)
            return RC_TIMEOUT, "", "%s timed out after %s s and did not end after SIGTERM" % (args[:1], timeout)
        return RC_TIMEOUT, out.decode("utf-8", "replace"), "%s timed out after %s s" % (args[:1], timeout)
    return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


def docker_real(env=None, fake=False):
    """Is `docker` on PATH a real Docker engine that answers? {ok, path, server_version, major, platform, problem}. The
    podman shim (the default `docker` of Machine 1: no server, 'podman' in its answers) is refused unless fake (the
    stub of a fake session answers `docker version --format ...` too). The answer is cached per path and PATH."""
    env = dict(os.environ if env is None else env)
    path = find_docker(env)
    key = (path, env.get("PATH"), bool(fake))
    if key in _DOCKER_VERDICT:
        return dict(_DOCKER_VERDICT[key])
    res = {"ok": False, "path": path, "server_version": None, "major": None, "platform": None, "problem": None}
    if not path:
        res["problem"] = "docker is not on PATH"
    else:
        rc, out, err = _exec(path, ["version", "--format", DOCKER_VERSION_FORMAT], env, 30)
        low = (out + " " + err).lower()
        if "podman" in low or "evaluate field server" in low or "define.version" in low:
            res["problem"] = "`docker` on PATH (%s) is the podman shim, not a Docker engine" % path
        elif rc != 0:
            res["problem"] = "docker version failed (rc %s): %s" % (rc, (err or out).strip()[:160])
        else:
            version, _bar, platform = out.strip().partition("|")
            res["server_version"], res["platform"] = version or None, platform or None
            m = re.match(r"^([0-9]+)\.", version)
            res["major"] = int(m.group(1)) if m else None
            if not fake and res["major"] is None:
                res["problem"] = "docker answered with no engine version: %r" % out.strip()[:80]
            else:
                res["ok"] = True
    _DOCKER_VERDICT[key] = dict(res)
    return res


def docker_rootless(env=None):
    """True when `docker info` lists rootless security options, False when it does not, None when it cannot be asked."""
    env = dict(os.environ if env is None else env)
    path = find_docker(env)
    if not path:
        return None
    rc, out, err = _exec(path, ["info", "--format", "{{.SecurityOptions}}"], env, 30)
    if rc != 0:
        return None
    return "rootless" in out.lower()


def docker_run(args, env=None, timeout=30, fake=False, session=None, call_id=None):
    """Run an allow-listed docker verb. Returns (rc, stdout, stderr). Raises CallRefused for a verb that is not allowed
    and DockerError when docker is missing or the podman shim (unless fake). With `session` the call is written to the
    ledger (do it for stop and rm; the 0.5 s read-only polls are not worth a ledger line)."""
    problem = docker_args_problem(args)
    if problem:
        raise CallRefused(problem)
    env = dict(os.environ if env is None else env)
    real = docker_real(env, fake)
    if not real["ok"]:
        raise DockerError(real["problem"])
    t0 = now()
    rc, out, err = _exec(real["path"], list(args), env, timeout)
    if session is not None:
        session.event("call", id=call_id or ("docker." + str(args[0])), argv=["docker"] + list(args), t0=t0, t1=now(), rc=rc)
    return rc, out, err


def docker_ps(env=None, all_containers=False, fake=False):
    """[{name, status, image, id, running}] of `docker ps` (-a with all_containers), None when docker cannot be asked."""
    args = ["ps"] + (["-a"] if all_containers else []) + ["--format", DOCKER_PS_FORMAT]
    try:
        rc, out, err = docker_run(args, env, fake=fake)
    except (DockerError, CallRefused):
        return None
    if rc != 0:
        return None
    rows = []
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) >= 4 and parts[0]:
            rows.append({"name": parts[0], "status": parts[1], "image": parts[2], "id": parts[3],
                         "running": parts[1].startswith("Up")})
    return rows


def docker_inspect(name, env=None, fake=False):
    """The first object of `docker inspect NAME` as a dict, None when the container does not exist or docker cannot be asked."""
    try:
        rc, out, err = docker_run(["inspect", name], env, fake=fake)
    except (DockerError, CallRefused):
        return None
    if rc != 0:
        return None
    try:
        data = json.loads(out)
    except ValueError:
        return None
    return data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else None


def inspect_summary(info):
    """The GPU-relevant facts of a docker inspect object: {name, running, started_at, created, device_requests,
    devices, cuda_visible_devices (None when unset, '' when set empty), networks, nvidia_devices, tt_devices, image}.
    Pure; a missing field is empty, never an error."""
    info = info or {}
    host = info.get("HostConfig") or {}
    cfg = info.get("Config") or {}
    state = info.get("State") or {}
    devices = [d.get("PathOnHost") for d in (host.get("Devices") or []) if isinstance(d, dict)]
    cuda = None
    for item in cfg.get("Env") or []:
        if isinstance(item, str) and item.startswith("CUDA_VISIBLE_DEVICES="):
            cuda = item.split("=", 1)[1]
    return {
        "name": (info.get("Name") or "").lstrip("/"), "running": bool(state.get("Running")),
        "started_at": state.get("StartedAt"), "created": info.get("Created"),
        "device_requests": list(host.get("DeviceRequests") or []), "devices": devices,
        "cuda_visible_devices": cuda,
        "networks": sorted(((info.get("NetworkSettings") or {}).get("Networks") or {}).keys()),
        "nvidia_devices": [d for d in devices if d and "/dev/nvidia" in d],
        "tt_devices": [d for d in devices if d and "/dev/tenstorrent" in d],
        "image": cfg.get("Image"),
    }


def docker_top(name, env=None, fake=False):
    """(rc, text) of `docker top NAME` (host pids of the container's processes)."""
    try:
        rc, out, err = docker_run(["top", name], env, fake=fake)
    except (DockerError, CallRefused) as exc:
        return RC_NOT_RUN, str(exc)
    return rc, out if rc == 0 else (err or out)


def parse_top_pids(text):
    """Host pids of a `docker top` table: the column headed PID (the rootless engine prints `PID COMMAND`, the default
    ps format `UID PID PPID ...`); the first column when no header says PID."""
    lines = (text or "").splitlines()
    if not lines:
        return []
    header = lines[0].split()
    idx = header.index("PID") if "PID" in header else 0
    pids = []
    for line in lines[1:]:
        cols = line.split()
        if len(cols) > idx and cols[idx].isdigit():
            pids.append(int(cols[idx]))
    return pids


def docker_logs(name, env=None, tail=None, timestamps=True, since=None, timeout=60, fake=False):
    """(rc, text) of `docker logs [-t] [--tail N] [--since S] NAME`, stdout and stderr of the container merged. Never -f."""
    args = ["logs"]
    if timestamps:
        args.append("-t")
    if tail is not None:
        args += ["--tail", str(tail)]
    if since is not None:
        args += ["--since", str(since)]
    args.append(name)
    try:
        rc, out, err = docker_run(args, env, timeout=timeout, fake=fake)
    except (DockerError, CallRefused) as exc:
        return RC_NOT_RUN, str(exc)
    return rc, out + err


def nvidia_compute_apps(env=None, timeout=15):
    """(rc, rows, text) of `nvidia-smi --query-compute-apps=pid,process_name,used_memory` (read-only, the GPU and not the
    chip). rows = [{pid, name, used_mb}]; rc 127 when nvidia-smi is missing."""
    env = dict(os.environ if env is None else env)
    path = shutil.which("nvidia-smi", path=env.get("PATH"))
    if not path:
        return RC_NOT_RUN, [], "nvidia-smi not found"
    rc, out, err = _exec(path, ["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"], env, timeout)
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            try:
                used = float(parts[2])
            except ValueError:
                used = None
            rows.append({"pid": int(parts[0]), "name": parts[1], "used_mb": used})
    return rc, rows, out if rc == 0 else (err or out)


# ----------------------------------------------------------------------------------------------- chain pins
def _brace_expand(pattern):
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    out = []
    for alt in m.group(1).split(","):
        out.extend(_brace_expand(pattern[:m.start()] + alt + pattern[m.end():]))
    return out


def chain_hash(plan, repo=None):
    """{repo-relative path: sha256} of every file matched by plan['chain_globs'] (globbed relative to the repository, one
    level of {a,b} braces accepted). A glob that matches nothing is recorded as {'<unmatched>:<glob>': None}, not an error.
    Only regular files are hashed; __pycache__ and *.pyc are skipped."""
    repo = repo or repo_root()
    pins = {}
    for pattern in plan.get("chain_globs") or []:
        hits = 0
        for pat in _brace_expand(pattern):
            for path in sorted(glob.glob(os.path.join(repo, pat))):
                rel = os.path.relpath(path, repo).replace(os.sep, "/")
                if not os.path.isfile(path) or "__pycache__" in rel or rel.endswith(".pyc"):
                    continue
                try:
                    pins[rel] = sha256_file(path)
                    hits += 1
                except OSError:
                    pins[rel] = None
        if hits == 0:
            pins["<unmatched>:" + pattern] = None
    return pins


def chain_drift(before, after):
    """Sorted paths whose hash differs between two chain_hash results (a file that appeared or vanished is drift)."""
    before, after = before or {}, after or {}
    return sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))


# ----------------------------------------------------------------------------------------------- tiny CLI
def main(argv=None):
    """python3 -B -I scripts/tt/ttaw_p5_lib.py fingerprint|sha|problems|steps [--plan FILE] [--cycles N]: read-only
    facts about the plan file (for the docs and the tests); nothing is written."""
    argv = list(sys.argv[1:] if argv is None else argv)
    plan_path, cycles, rest, i = None, None, [], 0
    while i < len(argv):
        if argv[i] == "--plan" and i + 1 < len(argv):
            plan_path = argv[i + 1]
            i += 2
        elif argv[i] == "--cycles" and i + 1 < len(argv):
            cycles = int(argv[i + 1])
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    cmd = rest[0] if rest else "help"
    if cmd not in ("fingerprint", "sha", "problems", "steps"):
        sys.stdout.write("usage: ttaw_p5_lib.py fingerprint|sha|problems|steps [--plan FILE] [--cycles N]\n")
        return EXIT_USAGE if cmd != "help" else EXIT_OK
    try:
        plan, sha = load_plan(plan_path)
    except PlanError as exc:
        sys.stderr.write("ttaw_p5_lib: %s\n" % exc)
        return EXIT_USAGE
    if cmd == "fingerprint":
        sys.stdout.write(readiness_fingerprint(plan) + "\n")
    elif cmd == "sha":
        sys.stdout.write(sha + "\n")
    elif cmd == "problems":
        problems = plan_problems(plan)
        sys.stdout.write("\n".join(problems) + "\n" if problems else "plan ok\n")
        return EXIT_OK if not problems else EXIT_BAD_RESULT
    else:
        for st in planned_steps(plan, cycles):
            sys.stdout.write("%s\t%s\n" % (st["step_id"], st["kind"]))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
