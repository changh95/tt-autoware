#!/usr/bin/env python3
"""ttaw_p5.py - the operator CLI of the Phase 5 rehearsal (bin/ttaw-rehearsal): a cycling rehearsal that swaps every
module to its Tenstorrent backend in turn, measures the model-swap time and leaves the owner's standard session as it was.

USAGE
  bin/ttaw-rehearsal [--session ID] [--plan FILE] [--fake] [--dry-run] [--set KEY=VALUE] [--json] VERB [FLAGS]
    (the global options may stand before or after the verb; `--set` is for --fake sessions only)

VERBS (stepwise and resumable; every verb prints `next:`, refuses before it changes anything and accepts --dry-run)
  plan [--cycles N] [--json]     the order, every step id, every argv, the planning figures and the readiness list. No writes.
  check [--offline] [--ack-dirty-mesh] [--json]
                                 read-only rows PASS|WARN|FAIL|SKIP, written to $TTAW_HOME/logs/p5_<id>_chk<UTC>/. A FAIL = exit 3.
                                 Row chip.mesh_state FAILs while the newest ttserve stop log says "mesh is still dirty, reboot the
                                 HOST" (an unclean stop before the session); a host reboot clears it, --ack-dirty-mesh accepts it.
  session-begin [--cycles 3] [--cp-node integrated|replay] [--side-swap yes|no] [--chip-lock PATH] [--allow-uncommitted]
                [--snapshot-objects] [--ack-dirty-mesh]
                                 runs the check rows, creates the session directory, records what the owner has running and the
                                 exact restore commands. Stops nothing.
  takedown [--only viz|planner]  consumer first: docker stop -t 30 ttaw-aw-viz, then `down diffusion-planner --include-foreign`.
  warm [--skip]                  cache-check, `warm <spec>` for every spec whose served profile is not warm, cache-check again.
  swap MODULE [--cycle K] [--via steps|switch]
                                 steps: down <from>; up <to> --no-request; up <to>   (three timed calls)   switch: switch <to> --yes
  run-node MODULE [--cycle K]    one node run on the running server, GPU hidden, extraction, server access capture.
  drive [--cycles N] [--resume] [--max-hold-min M] [--load-max L] [--load-wait S] [--no-restore] [--side-swap yes|no]
        [--allow-drift]          warm + cycles + side swap + session-end, in try/finally.
  run                            session-begin + takedown + drive in ONE unattended process (all their flags).
  session-end [--restore-only] [--no-restore] [--chip-lock PATH]
                                 final stop, release the hold, restore the owner's stack, verify, print OWNER ACTION NEEDED.
  status                         the first line says OWNER STACK DOWN while a restore is pending; then the next step.
  report [--out DIR]             delegates to ttaw_p5_report (no chip).      dashboard [--out FILE] [--lang en|ko]  (no chip)
                                 (an unexpected error in any verb ends with exit 4 and, while the owner's stack is down, the
                                 OWNER STACK DOWN line with the `session-end --restore-only` command; never a bare traceback with exit 1)

EXIT CODES
  0 done | 1 done but at least one node run was bad_result (numbers kept) | 2 usage | 3 REFUSED, nothing changed (also
  AUTOWARE_TT_NO_CHIP=1, a failed check row, the fake guard, drift in a single verb) | 4 a step failed (infrastructure or boot),
  restore attempted | 5 deferred: hold limit, load policy or chain drift stopped NEW work, the rest is not_run, restored |
  6 two infrastructure failures in a row | 7 the chip is unusable after the take-down (the first boot after an unclean stop
  failed, or after a mesh that was already dirty before the session and was acknowledged: no automatic retry, a host reboot by
  the owner may be needed) | 8 a server may still hold the chip: the planner is NOT restarted |
  9 the planner restart failed in the restore | 10 the RViz restore failed while the planner server is healthy | 130 / 143
  interrupted (INT / TERM, HUP), restored.

ENVIRONMENT
  TTAW_HOME, TTAW_CHIP_LOCK (recorded with its inode in session.json and passed identically to every child, cycles AND restore),
  AUTOWARE_TT_NO_CHIP=1 (the chip verbs exit 3), AUTOWARE_TT_TTSERVE and the TTAW_P5_* variables (fake sessions only).

SAFETY
  The chip is reached only through scripts/tt/autoware_tt.py (and once, as the single take-down fallback, scripts/tt/ttserve.sh
  stop diffusion-planner). Every external call goes through one helper that checks the allow-list of ttaw_p5_lib.classify_call and
  writes the argv to the ledger S/events.jsonl. A child runs in its own session and is never forced to stop: a timeout sends
  SIGTERM and waits. Nothing here opens a device, resets a device or runs a device tool.
"""
import argparse
import calendar
import importlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttaw_p5_lib as lib  # noqa: E402

PROG = "ttaw-rehearsal"
BIN_REL = "bin/ttaw-rehearsal"
VERBS = ("plan", "check", "session-begin", "takedown", "warm", "swap", "run-node", "drive", "run", "session-end", "status",
         "report", "dashboard")
CHIP_VERBS = ("takedown", "warm", "swap", "run-node", "drive", "run", "session-end")
SWAP_MODULES = lib.MODULES + (lib.SIDE_MODULE,)
FW_READING_FILE = "tt-" "smi.last"          # the ttserve cache of the last firmware reading: this tool reads the FILE only
RECOVER_HINT = "OWNER ACTION NEEDED"
ALLOWED_ORIGINAL_CONTAINERS = (lib.VIZ_CONTAINER, lib.OWNER_PLANNER_CONTAINER)
HW_NOTE_REBOOT = ("a host reboot may be required (tt-model issue #107): the chip did not come back after the unclean stop; "
                  "the owner decides")
DECISION_D5 = ("TTAW_CHIP_LOCK is not the file that gr00t, pi05 and rldx-1 lock: the chip lock of the ttserve start excludes "
               "none of them (docs/phase4/README.md and the memory note are wrong on this). Decision D5: the owner picks the "
               "canonical lock file, the lead aligns env.local.sh and the docs. The same value is used for the cycles and the restore.")
OTHER_USER_PATTERNS = ("with-device", "_device_guard", "chip_session", "serve_tt_locked")
LOCK_REL_GR00T = os.path.join("experiments", "gr00t", ".p150a.lock")
DEVICE_GUARD_LOG_REL = os.path.join("experiments", "gr00t", ".device_guard.log")
TRUTHY = ("1", "yes", "true", "on")
CLI_EXIT_BOOT = 4            # exit code of `autoware_tt.py up|warm|switch` when the server start failed or timed out


# ----------------------------------------------------------------------------------------------- exits
class Exit(Exception):
    """Leave the verb with an exit code and (optionally) a message."""

    def __init__(self, code, message=None, restore=True):
        Exception.__init__(self, message or "")
        self.code = code
        self.message = message
        self.restore = restore          # False for exit 8: a server may hold the chip, nothing is restarted


class Refused(Exit):
    def __init__(self, message):
        Exit.__init__(self, lib.EXIT_REFUSED, message)


class Usage(Exit):
    def __init__(self, message):
        Exit.__init__(self, lib.EXIT_USAGE, message)


class Interrupted(Exception):
    """INT, TERM or HUP arrived; the current child was allowed to finish."""

    def __init__(self, signum):
        Exception.__init__(self, "signal %d" % signum)
        self.signum = signum


# ----------------------------------------------------------------------------------------------- small helpers
def truthy(value):
    return str(value or "").strip().lower() in TRUTHY


def rel(S, path):
    """A path relative to the session directory (for the records)."""
    try:
        return os.path.relpath(path, S.dir)
    except ValueError:
        return path


def parse_utc(text):
    """Epoch seconds of '2026-01-02T03:04:05Z' / '2026-01-02T03:04:05.123456789Z', None when it cannot be read."""
    try:
        return float(calendar.timegm(time.strptime(str(text)[:19], "%Y-%m-%dT%H:%M:%S")))
    except (ValueError, TypeError):
        return None


def state_int(state, key):
    """A ttserve state field as an int (the byte counts), None when absent or not a number."""
    try:
        return int(float((state or {}).get(key)))
    except (TypeError, ValueError):
        return None


def fnum(value, digits=3):
    return None if value is None else round(float(value), digits)


def read_text(path, limit=4 << 20):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return None


def write_text(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def copy_file(src, dst):
    """Copy a file (never fails the verb); returns True when copied."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        shutil.copyfile(src, dst)
        return True
    except OSError:
        return False


def inode_of(path):
    try:
        return os.stat(path).st_ino
    except OSError:
        return None


def failure_summary(text, n=3):
    """The most telling lines of a failed call's console: ERROR / REFUSED / failed lines first, else the last lines."""
    lines = [ln.strip() for ln in lib.strip_stamps(text).splitlines() if ln.strip()]
    key = [ln for ln in lines if re.search(r"ERROR|REFUSED|failed|FAIL|gave up|refused", ln)]
    return " | ".join((key or lines)[-n:])


def seconds_text(value):
    return "n/a" if value is None else ("%.1f s" % value)


def ensure_ascii(text):
    return text.encode("ascii", "replace").decode("ascii")


# ----------------------------------------------------------------------------------------------- context
class Ctx(object):
    """What a verb needs: the arguments, the environment, the plan, the session, the output streams."""

    def __init__(self, args, env=None):
        self.args = args
        self.env = os.environ if env is None else env
        self.repo = lib.repo_root()
        self.plan_path = args.plan or lib.default_plan_path(self.repo)
        self.plan = None
        self.plan_sha = None
        self.fingerprint = None
        self.fake = False
        self.sets = list(args.set or [])
        self.dry = bool(args.dry_run)
        self.json = bool(args.json)
        self.S = None                     # lib.Session of the verb
        self.out = sys.stdout
        self.err = sys.stderr
        self.interrupted = None           # the first signal number
        self.signals_seen = 0
        self._cfg = None
        self._cfg_problems = None
        self.extract = None
        self.argv = []
        self.verb = None
        self.ack_dirty_mesh = False       # --ack-dirty-mesh: the operator accepts the chip state the stop logs describe (see row chip.mesh_state)

    # ------------------------------------------------------------------ output
    def say(self, text):
        """A line on stdout (and, with a session, in orchestrator.log)."""
        if self.S is not None and self.S.exists():
            self.S.log(text, tag=PROG)
            return
        self.emit(text)

    def emit(self, text):
        try:
            self.out.write(text + "\n")
            self.out.flush()
        except (OSError, ValueError):
            pass

    def warn(self, text):
        line = "%s: WARNING: %s" % (PROG, text)
        if self.S is not None and self.S.exists():
            self.S.log("WARNING: " + text, tag=PROG)
            return
        self.err_line(line)

    def err_line(self, line):
        try:
            self.err.write(line + "\n")
            self.err.flush()
        except (OSError, ValueError):
            pass

    def nxt(self, text):
        """The `next:` line every verb ends with."""
        self.emit("next: %s" % text)

    def cmd(self, verb_and_args):
        sid = ""
        if self.args.session and "--session" not in verb_and_args:
            sid = " --session %s" % self.args.session
        fake = " --fake" if self.fake else ""
        return "%s%s%s %s" % (BIN_REL, sid, fake, verb_and_args)

    # ------------------------------------------------------------------ plan and modes
    def load_plan(self):
        if self.plan is not None:
            return self.plan
        try:
            self.plan, self.plan_sha = lib.load_plan(self.plan_path)
        except lib.PlanError as exc:
            raise Usage(str(exc))
        problems = lib.plan_problems(self.plan)
        if problems:
            raise Usage("the plan %s has %d problem(s): %s" % (self.plan_path, len(problems), "; ".join(problems[:4])))
        self.fingerprint = lib.readiness_fingerprint(self.plan)
        return self.plan

    def no_chip(self):
        return truthy(self.env.get("AUTOWARE_TT_NO_CHIP"))

    def setup_mode(self, strict=True):
        """The fake guard. Exit 3 (nothing started) when it has a problem."""
        fake, problems = lib.fake_guard(self.env, self.args.fake, self.sets)
        if not fake and self.sets:
            problems.append("--set is only accepted together with --fake (a real session uses the committed ini unchanged)")
        if problems and strict:
            raise Refused("fake guard: " + "; ".join(problems))
        self.fake = fake and not problems
        return self.fake

    def need_chip(self, verb):
        if self.no_chip() and not self.dry:
            raise Refused("AUTOWARE_TT_NO_CHIP=1: `%s` needs the chip and is refused; nothing was started or changed" % verb)

    def cfg(self):
        """The Phase 4 config (config/autoware_tt.ini through ttaw_config), layout of the plan, --set overrides (fake only)."""
        if self._cfg is None:
            plan = self.load_plan()
            try:
                import ttaw_config
                self._cfg = ttaw_config.load(None, plan["layout"], self.sets, environ=dict(self.env))
            except Exception as exc:        # ConfigError and friends: a usage problem, nothing was started
                raise Usage("cannot load config/autoware_tt.ini (layout %s): %s" % (self.load_plan()["layout"], exc))
            self._cfg_problems = self._cfg.problems()
        return self._cfg

    def cfg_problems(self):
        self.cfg()
        return list(self._cfg_problems or [])

    def load1(self):
        """The 1-minute load; a fake session may fix it with TTAW_P5_FAKE_LOAD1 (a failure-injection knob, honoured only in fake mode)."""
        if self.fake and self.env.get("TTAW_P5_FAKE_LOAD1"):
            try:
                return float(self.env["TTAW_P5_FAKE_LOAD1"])
            except ValueError:
                pass
        return lib.load1()

    def module_spec(self, module):
        return lib.SIDE_SPEC if module == lib.SIDE_MODULE else self.load_plan()["modules"][module]["spec"]

    def target(self, module_or_spec):
        spec = self.module_spec(module_or_spec) if module_or_spec in SWAP_MODULES else module_or_spec
        try:
            return self.cfg().target(spec)
        except Exception as exc:
            raise Usage("config has no target %s: %s" % (spec, exc))

    def container_table(self):
        """{container name: (module key, spec)} of the five modules and the side step, from the live ini."""
        table = {}
        for key in SWAP_MODULES:
            t = self.target(key)
            table[t.container] = (key, self.module_spec(key))
        return table

    def child_env(self, extra=None):
        env = dict(self.env)
        if extra:
            for k, v in extra.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return env

    def cli_base(self):
        """argv prefix of every Phase 4 CLI call: python3 -B -I scripts/tt/autoware_tt.py --layout L [--set ...]."""
        argv = ["python3", "-B", "-I", "scripts/tt/autoware_tt.py", "--layout", self.load_plan()["layout"]]
        for item in self.sets:
            argv += ["--set", item]
        return argv

    def cli_argv(self, *args):
        return self.cli_base() + list(args)

    # ------------------------------------------------------------------ signals
    def raise_if_interrupted(self):
        if self.interrupted is not None:
            raise Interrupted(self.interrupted)

    def on_signal(self, signum, _frame):
        self.signals_seen += 1
        name = {signal.SIGINT: "INT", signal.SIGTERM: "TERM", signal.SIGHUP: "HUP"}.get(signum, str(signum))
        if self.interrupted is None:
            self.interrupted = signum
            self.log_signal("signal %s: the current child finishes, then the session is restored (unless --no-restore)" % name)
        else:
            self.log_signal("signal %s again: only logged; the release and the restore run to the end" % name)
        if self.S is not None:
            try:
                self.S.event("signal", name=name, signum=int(signum), count=self.signals_seen)
            except OSError:
                pass

    def log_signal(self, text):
        try:
            if self.S is not None and self.S.exists():
                self.S.log(text, tag=PROG)
            else:
                self.err_line("%s: %s" % (PROG, text))
        except Exception:
            pass

    def install_signals(self):
        try:
            signal.signal(signal.SIGPIPE, signal.SIG_IGN)
        except (ValueError, OSError):
            pass
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            try:
                signal.signal(sig, self.on_signal)
            except (ValueError, OSError):
                pass
        # a copy of stderr that stays valid inside a handler even when the original pipe is gone
        try:
            self.err = os.fdopen(os.dup(2), "w", buffering=1, errors="replace")
        except OSError:
            self.err = sys.stderr

    # ------------------------------------------------------------------ extract module (written by another lane)
    def extractor(self):
        if self.extract is None:
            try:
                self.extract = importlib.import_module("ttaw_p5_extract")
            except Exception as exc:
                raise Refused("scripts/tt/ttaw_p5_extract.py cannot be imported (%s): no node run can be judged; nothing was started" % exc)
        return self.extract


# ----------------------------------------------------------------------------------------------- the one call helper
def call_record(S, name, argv, t0, t1, rc, info=None):
    rec = {"name": name, "argv": list(argv), "t0": t0, "t1": t1, "rc": rc}
    if info:
        rec["console"] = rel(S, info.get("console")) if info.get("console") else None
        if info.get("timed_out"):
            rec["timed_out"] = True
        if info.get("abandoned"):
            rec["abandoned"] = True
    return rec


def run_call(ctx, S, argv, step_id, attempt, name, timeout=None, env_extra=None, on_spawn=None, cwd=None):
    """THE way this tool starts an external program: allow-list check (ttaw_p5_lib.classify_call), ledger line in
    events.jsonl, own session, line-stamped console. Returns (call record, console text, info dict)."""
    info = {}
    try:
        rc, t0, t1, text = lib.run_logged(argv, ctx.child_env(env_extra), S, step_id, attempt, cwd or ctx.repo, timeout=timeout,
                                          name=name, info=info, fake=ctx.fake, on_spawn=on_spawn)
    except lib.CallRefused as exc:
        raise Refused("call refused by the allow-list: %s" % exc)
    return call_record(S, name, argv, t0, t1, rc, info), text, info


def watched(ctx, S, label, limit_s):
    """A context manager that logs one warning when a call runs longer than limit_s (the call is never forced to stop)."""
    class _Watch(object):
        def __enter__(self_inner):
            self_inner.timer = threading.Timer(float(limit_s), lambda: S.log(
                "WARNING: %s has run for more than %d s; it is NOT stopped (look at its console)" % (label, int(limit_s)), tag=PROG))
            self_inner.timer.daemon = True
            self_inner.timer.start()
            return self_inner

        def __exit__(self_inner, *exc_info):
            self_inner.timer.cancel()
            return False
    return _Watch()


# ----------------------------------------------------------------------------------------------- docker views
def docker_ps_all(ctx):
    return lib.docker_ps(ctx.env, all_containers=True, fake=ctx.fake)


def running_tt_model(ctx):
    """Names of the running tt-model-* containers; None when docker cannot be asked."""
    rows = lib.docker_ps(ctx.env, all_containers=False, fake=ctx.fake)
    if rows is None:
        return None
    return sorted(r["name"] for r in rows if r["name"].startswith("tt-model-") and r["running"])


def container_exists(ctx, name):
    """(exists, running) of one container; (None, None) when docker cannot be asked."""
    info = lib.docker_inspect(name, ctx.env, ctx.fake)
    if info is not None:
        return True, bool((info.get("State") or {}).get("Running"))
    rows = docker_ps_all(ctx)
    if rows is None:
        return None, None
    for r in rows:
        if r["name"] == name:
            return True, r["running"]
    return False, False


def health_of(url, timeout=3.0):
    """(ok, error text) of GET <url>/health."""
    status, body, err = lib.http_get(url.rstrip("/") + "/health", timeout)
    if err is not None:
        return False, err
    if status is None or not (200 <= status < 300):
        return False, "http %s" % status
    try:
        data = json.loads(body) if body else {}
    except ValueError:
        data = {}
    if isinstance(data, dict) and data.get("status") not in (None, "ok"):
        return False, "status %s" % data.get("status")
    return True, None


# ----------------------------------------------------------------------------------------------- /proc scans (no external program)
def proc_cmdlines():
    """[(pid, cmdline text)] of the processes this user can read."""
    out = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    me = os.getpid()
    for n in names:
        if not n.isdigit() or int(n) == me:
            continue
        data = read_text("/proc/%s/cmdline" % n, 65536)
        if data:
            out.append((int(n), data.replace("\0", " ").strip()))
    return out


def proc_fd_holders(path):
    """Pids that have `path` open (their /proc/<pid>/fd readable by this user); (pids, number of unreadable processes)."""
    target = os.path.realpath(path)
    pids, unreadable = [], 0
    try:
        names = os.listdir("/proc")
    except OSError:
        return pids, unreadable
    me = os.getpid()
    for n in names:
        if not n.isdigit() or int(n) == me:
            continue
        fd_dir = "/proc/%s/fd" % n
        try:
            fds = os.listdir(fd_dir)
        except OSError:
            unreadable += 1
            continue
        for fd in fds:
            try:
                if os.path.realpath(os.readlink(os.path.join(fd_dir, fd))) == target:
                    pids.append(int(n))
                    break
            except OSError:
                continue
    return sorted(pids), unreadable


def proc_lock_holders(inode):
    """Pids that hold an advisory lock on the inode according to /proc/locks."""
    text = read_text("/proc/locks", 1 << 20)
    pids = []
    if not text or inode is None:
        return pids
    for line in text.splitlines():
        m = re.search(r"\s(\d+)\s+[0-9a-fA-F]+:[0-9a-fA-F]+:(\d+)\s", line)
        if m and int(m.group(2)) == int(inode):
            pids.append(int(m.group(1)))
    return sorted(set(pids))


# ----------------------------------------------------------------------------------------------- git (read-only, no ledger)
def git_info(repo):
    """{'head': sha|None, 'dirty': [porcelain lines]|None}. Two read-only git queries (rev-parse, status); when git is
    missing HEAD is read from the .git directory and `dirty` is None (unknown)."""
    head, dirty = None, None
    try:
        p = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=30, check=False)
        if p.returncode == 0:
            head = p.stdout.decode("utf-8", "replace").strip() or None
        p = subprocess.run(["git", "-C", repo, "status", "--porcelain"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=60, check=False)
        if p.returncode == 0:
            dirty = [ln for ln in p.stdout.decode("utf-8", "replace").splitlines() if ln.strip()]
    except (OSError, subprocess.SubprocessError):
        pass
    if head is None:
        text = read_text(os.path.join(repo, ".git", "HEAD"), 4096)
        if text and text.startswith("ref:"):
            ref = text.split(":", 1)[1].strip()
            sha = read_text(os.path.join(repo, ".git", ref), 4096)
            head = sha.strip() if sha else None
        elif text:
            head = text.strip()
    return {"head": head, "dirty": dirty}


# ----------------------------------------------------------------------------------------------- session store helpers
def open_session(ctx, must_exist=True, allow_pending=False):
    """The Session of --session ID (or, for a recovery, the session the RESTORE_PENDING file names)."""
    sid = ctx.args.session
    if not sid and ctx.dry and not must_exist:
        S = lib.Session(os.path.join(lib.ttaw_home(ctx.env), "logs", "p5_<id>"), echo=ctx.out)
        ctx.S = S
        return S
    if not sid and allow_pending:
        text = read_text(lib.restore_pending_file(ctx.env))
        m = re.search(r"^session:\s*(\S+)", text or "", re.M)
        if m:
            sid = m.group(1)
            ctx.args.session = sid
    if not sid:
        raise Usage("--session ID is required (a bare id such as w1)")
    try:
        directory = lib.session_dir(ctx.env, sid)
    except lib.P5Error as exc:
        raise Usage(str(exc))
    S = lib.Session(directory, echo=ctx.out)
    if must_exist and not S.exists():
        raise Refused("no session %s (%s has no session.json): run `%s` first" % (sid, directory, ctx.cmd("session-begin")))
    ctx.S = S
    if S.exists() and not ctx.dry and ctx.argv and ctx.verb not in ("status", "report", "dashboard", "plan", "check"):
        try:
            S.add_command(lib.shell_line([BIN_REL] + list(ctx.argv)))
        except OSError:
            pass
    return S


def bind_session_mode(ctx, S):
    """A session and the invocation must agree about --fake; the recorded chip lock must be the one in the environment."""
    data = S.read()
    if bool(data.get("fake")) != bool(ctx.fake):
        if data.get("fake"):
            raise Refused("session %s is a FAKE session: pass --fake (and the fake environment)" % data.get("session"))
        raise Refused("session %s is a REAL session: --fake is refused for it" % data.get("session"))
    want = (data.get("settings") or {}).get("chip_lock")
    have = ctx.env.get("TTAW_CHIP_LOCK")
    if want and have and os.path.abspath(want) != os.path.abspath(have):
        raise Refused("TTAW_CHIP_LOCK is %s but this session was begun with %s: the same lock must be used for the cycles and the "
                      "restore; run `export TTAW_CHIP_LOCK=%s`" % (have, want, shlex.quote(want)))
    return data


def settings_of(S):
    return dict((S.read_or_none() or {}).get("settings") or {})


def flags_of(S):
    return dict((S.read_or_none() or {}).get("flags") or {})


def session_set(S, **kv):
    """Set top-level keys of session.json that Session.update does not own (atomic; this process is the only writer)."""
    data = S.read()
    data.update(kv)
    lib.write_json_atomic(S.session_file, data)


def exclusive_minutes(S, now_t=None):
    data = S.read()
    prior = float((data.get("settings") or {}).get("exclusive_prior_s") or 0.0)
    t0 = data.get("t_exclusive_start")
    if t0 is None:
        return (prior / 60.0) if prior else None
    t1 = data.get("t_exclusive_end")
    return (prior + (t1 if t1 is not None else (lib.now() if now_t is None else now_t)) - t0) / 60.0


def hold_elapsed_min(ctx, S):
    """Minutes of exclusive chip use so far. A fake session may read the clock from TTAW_P5_CLOCK_FILE (minutes)."""
    if ctx.fake:
        path = ctx.env.get("TTAW_P5_CLOCK_FILE")
        if path:
            text = read_text(path, 64)
            try:
                return float((text or "").strip())
            except ValueError:
                pass
    m = exclusive_minutes(S)
    return 0.0 if m is None else m


def write_pending_file(ctx, S, text_lines):
    path = lib.restore_pending_file(ctx.env)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_text(path, "\n".join(text_lines) + "\n")
    return path


def step_done(S, step_id):
    return S.first_completed(step_id) is not None


def last_swap_record(S, module):
    """The newest completed swap/entry record whose target is `module` (None when there is none)."""
    best = None
    for rec in S.read_steps():
        if rec.get("kind") in ("swap", "entry") and rec.get("status") in lib.COMPLETED_STATUSES and rec.get("module") == module:
            best = rec
    return best


# ----------------------------------------------------------------------------------------------- recipes (shared by check, plan, run-node)
def recipe_values(ctx, plan_module, label, out, url, param):
    """The placeholder values of one module's recipe (every name of lib.PLACEHOLDERS has a value, '' when it has none)."""
    cfg = ctx.cfg()
    plan = ctx.load_plan()
    values = dict((name, "") for name in lib.PLACEHOLDERS)
    home = lib.ttaw_home(ctx.env)
    bag = plan_module.get("bag") or {}
    deadline = ""
    try:
        deadline = str(cfg.target(plan_module["spec"]).model.timeout_ms)
    except Exception:
        pass
    values.update({"label": label, "out": out, "url": url, "param": param, "home": home, "layout": plan["layout"],
                   "deadline_ms": deadline, "bag": os.path.join(home, "data", "bags", bag["name"]) if bag.get("name") else ""})
    return values


def fake_script_dir(ctx):
    return ctx.env.get("TTAW_P5_NODE_SCRIPTS") if ctx.fake and ctx.env.get("TTAW_P5_NODE_SCRIPTS") else None


def apply_recipe_fixups(ctx, argv):
    """--set overrides of a fake session go behind `--layout L` of a CLI recipe; a fake session's node scripts and parameter
    makers come from TTAW_P5_NODE_SCRIPTS when that directory has a script of the same name."""
    argv = list(argv)
    if len(argv) > 5 and argv[3] == "scripts/tt/autoware_tt.py" and ctx.sets and "--layout" in argv \
            and "--set" not in argv[:argv.index("--layout") + 4]:
        i = argv.index("--layout") + 2
        for item in reversed(ctx.sets):
            argv[i:i] = ["--set", item]
    fdir = fake_script_dir(ctx)
    if fdir:
        for i, a in enumerate(argv):
            if os.path.basename(a) in lib.NODE_SCRIPTS + lib.PARAM_MAKERS and os.path.isfile(os.path.join(fdir, os.path.basename(a))):
                argv[i] = os.path.join(fdir, os.path.basename(a))
    return argv


def recipe_env(ctx, plan_module, values):
    env = lib.expand_env(plan_module["recipe"].get("env") or {}, values)
    if fake_script_dir(ctx):
        fdir = fake_script_dir(ctx)
        for var, name in (("AUTOWARE_TT_RUN_PLANNING_SIM", "run_planning_sim.sh"), ("AUTOWARE_TT_RUN_LOGGING_P3", "run_logging_p3.sh")):
            if os.path.isfile(os.path.join(fdir, name)):
                env[var] = os.path.join(fdir, name)
    return env


def recipe_argv(ctx, plan_module, values):
    return apply_recipe_fixups(ctx, lib.expand_argv(plan_module["recipe"]["argv"], values))


def param_maker_argv(ctx, plan_module, values):
    pm = plan_module.get("param_maker")
    if not pm:
        return None
    return apply_recipe_fixups(ctx, lib.expand_argv(pm["argv"], values))


def server_url(ctx, S, step_id, attempt, spec):
    """The node-side URL of a server from `autoware_tt.py url <spec>` (a ledger call); (url or None, call record, text)."""
    call, text, _info = run_call(ctx, S, ctx.cli_argv("url", spec), step_id, attempt, "url")
    url = None
    for line in lib.strip_stamps(text).splitlines():
        line = line.strip()
        if line.startswith("http://") or line.startswith("https://"):
            url = line
    return (url if call["rc"] == 0 else None), call, text


def extract_json(text):
    """The first JSON object or array of a console text (stamps and the harness's own lines removed); None when there is none."""
    plain = lib.strip_stamps(text)
    dec = json.JSONDecoder()
    for m in re.finditer(r"(?m)^[\[{]", plain):
        try:
            obj, _end = dec.raw_decode(plain[m.start():])
            return obj
        except ValueError:
            continue
    return None


# ----------------------------------------------------------------------------------------------- the check rows
ROW_DOC = (
    ("python", "Python >= 3.8"),
    ("plan.file", "config/ttaw_p5_plan.json parses, has no defect; its sha256 and the readiness fingerprint are recorded"),
    ("plan.consistency", "the plan's container names equal the live ini; the request deadlines (and the unmeasured draft flag) are recorded"),
    ("extract.module", "scripts/tt/ttaw_p5_extract.py imports"),
    ("docker.engine", "`docker` is the real rootless 28.x engine, not the podman shim"),
    ("docker.images", "the five tt-model images and ttaw-autoware:humble-2.0.0-dp are loaded"),
    ("docker.network", "the docker network ttaw exists"),
    ("cli.plan", "`autoware_tt.py --json plan --layout machine1` parses: one chip, concurrent no, container names equal the plan"),
    ("cli.status", "`autoware_tt.py --json status` parses (the phase and health of every state file are recorded)"),
    ("cli.cache_check", "`autoware_tt.py --json cache-check --no-hash` verdicts are recorded"),
    ("containers.running", "the running containers are a subset of {ttaw-aw-viz, the planner server}; no replay, no other tt-model-*, no leftover ttaw-p5*/ttaw-p3*"),
    ("hold.heavy", "$TTAW_HOME/tmp/HOLD_HEAVY is absent"),
    ("host.load", "1-minute load <= 3.0 (WARN when higher: the drive waits for it)"),
    ("host.disk", "free disk >= 20 GB in $TTAW_HOME"),
    ("host.rmem", "net.core.rmem_max >= 5 MB"),
    ("chip.users", "no other chip user: process scan, holders of /dev/tenstorrent/0 other than the planner server"),
    ("chip.lock_file", "TTAW_CHIP_LOCK: path, inode, holders"),
    ("chip.gr00t_lock", "experiments/gr00t/.p150a.lock: inode, holders, age of .device_guard.log"),
    ("chip.lock_identity", "TTAW_CHIP_LOCK is the file the other chip users lock (decision D5; WARN with the text when it is not)"),
    ("chip.pins", "firmware and kernel-module pins from the cached reading (file read only; the chip is never read)"),
    ("chip.host_stack", "the kernel module on disk (modinfo, what the ttserve.sh pre-flight compares) against its pin, the loaded module and the installed SFPI (package metadata only); FAIL = ttserve would refuse every start"),
    ("chip.mesh_state", "the newest ttserve stop log does not say 'mesh is still dirty ... reboot the HOST' (an unclean stop BEFORE this session; "
                        "log files only, the chip is never read); FAIL unless a host boot or a later server boot superseded it, or --ack-dirty-mesh"),
    ("owner.planner", "the owner's planner server: /health, last POST /predict, verdict hung|healthy|unknown (information)"),
    ("data.bags", "the four bags of the node runs"),
    ("data.sample_rosbag", "the sample rosbag of the integrated CenterPoint run"),
    ("data.maps", "the sample maps"),
    ("data.ml_models", "ml_models with their ONNX files (needed even for tt)"),
    ("data.stock_params", "the stock parameter files under aw_ws_tt"),
    ("data.hf_weights", "the Hugging Face weights are cached (a download inside the session would hold the chip lock)"),
    ("param.makers", "the parameter makers render into scratch: BEVFormer front_stamp + -accurate URL, BEVDet timeout and jpeg q95"),
    ("nodes.dry_run", "every node script --dry-run accepts the recipe argv; launch planning|logging --dry-run delegates to the recipe"),
    ("restore.prereq", "DISPLAY, XAUTHORITY, /tmp/.X11-unix, packages.ros.org reachable, run_rviz_sim.sh executable"),
    ("chain.pins", "the chain globs resolve to files (the pins are recorded at session-begin)"),
    ("git.state", "git head and the dirty list"),
)


class Rows(object):
    def __init__(self):
        self.rows = []

    def add(self, rid, status, title, detail="", data=None):
        self.rows.append({"id": rid, "status": status, "title": title, "detail": detail, "data": data or {}})

    def counts(self):
        c = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIP": 0}
        for r in self.rows:
            c[r["status"]] = c.get(r["status"], 0) + 1
        return c

    def fails(self):
        return [r for r in self.rows if r["status"] == "FAIL"]


def doc_of(rid):
    for k, v in ROW_DOC:
        if k == rid:
            return v
    return rid


def row_python(ctx, R, st):
    ok = sys.version_info >= (3, 8)
    R.add("python", "PASS" if ok else "FAIL", doc_of("python"), "python %d.%d.%d" % sys.version_info[:3])


def row_plan_file(ctx, R, st):
    plan = ctx.load_plan()
    R.add("plan.file", "PASS", doc_of("plan.file"), "%s sha256 %s readiness fingerprint %s" % (ctx.plan_path, ctx.plan_sha[:16], ctx.fingerprint),
          {"path": ctx.plan_path, "sha256": ctx.plan_sha, "readiness_fingerprint": ctx.fingerprint, "layout": plan["layout"]})


def row_plan_consistency(ctx, R, st):
    plan = ctx.load_plan()
    bad, deadlines = [], {}
    cprob = ctx.cfg_problems()
    for key in lib.MODULES:
        t = ctx.target(key)
        if t.container != plan["modules"][key]["container"]:
            bad.append("%s: plan says %s, ini says %s" % (key, plan["modules"][key]["container"], t.container))
        deadlines[key] = {"timeout_ms": t.model.timeout_ms, "draft": bool(t.model.timeout_draft)}
    side = ctx.target(lib.SIDE_MODULE)
    if side.container != plan["side_swap"]["container"]:
        bad.append("side: plan says %s, ini says %s" % (plan["side_swap"]["container"], side.container))
    if cprob:
        bad.extend("ini: " + p for p in cprob[:3])
    text = "deadlines (ini): " + " ".join("%s=%s ms%s" % (k, v["timeout_ms"], " (UNMEASURED DRAFT)" if v["draft"] else "")
                                         for k, v in deadlines.items())
    R.add("plan.consistency", "FAIL" if bad else "PASS", doc_of("plan.consistency"), ("; ".join(bad) if bad else text),
          {"deadlines": deadlines, "problems": bad})


def row_extract(ctx, R, st):
    try:
        mod = ctx.extractor()
        missing = [n for n in ("find_run_dir", "extract_node", "node_ready", "node_teardown", "gpu_hidden", "server_access")
                   if not hasattr(mod, n)]
        R.add("extract.module", "FAIL" if missing else "PASS", doc_of("extract.module"),
              ("missing functions: " + " ".join(missing)) if missing else "scripts/tt/ttaw_p5_extract.py imports")
    except Refused as exc:
        R.add("extract.module", "FAIL", doc_of("extract.module"), exc.message)


def row_docker_engine(ctx, R, st):
    real = lib.docker_real(ctx.env, ctx.fake)
    if not real["ok"]:
        R.add("docker.engine", "FAIL", doc_of("docker.engine"), "%s; run `source scripts/env.sh` (real rootless Docker first on PATH)"
              % real["problem"], real)
        return
    if ctx.fake:
        R.add("docker.engine", "PASS", doc_of("docker.engine"), "stub docker (fake session): %s" % real["path"], real)
        return
    rootless = None if st["offline"] else lib.docker_rootless(ctx.env)
    status, notes = "PASS", []
    if real["major"] != 28:
        status = "WARN"
        notes.append("engine %s, the rehearsal was designed on 28.x" % real["server_version"])
    if rootless is False:
        status = "WARN"
        notes.append("the engine does not list rootless security options")
    elif rootless is None and not st["offline"]:
        notes.append("rootless not confirmed (docker info did not answer)")
    R.add("docker.engine", status, doc_of("docker.engine"), "docker %s on %s (%s)%s" % (
        real["server_version"], real["platform"], real["path"], ("; " + "; ".join(notes)) if notes else ""),
        dict(real, rootless=rootless))


def row_docker_images(ctx, R, st):
    if st["offline"]:
        R.add("docker.images", "SKIP", doc_of("docker.images"), "offline: no docker query")
        return
    try:
        rc, out, err = lib.docker_run(["images", "--format", "{{.Repository}}:{{.Tag}}"], ctx.env, fake=ctx.fake)
    except (lib.DockerError, lib.CallRefused) as exc:
        R.add("docker.images", "FAIL", doc_of("docker.images"), str(exc))
        return
    have = set(out.split())
    cfg = ctx.cfg()
    want = [(m, cfg.models[m].image) for m in lib.INI_MODELS] + [("derived image", cfg.host["derived_image"])]
    missing = [("%s %s" % (n, tag)) for n, tag in want if tag not in have]
    R.add("docker.images", "FAIL" if (missing or rc != 0) else "PASS", doc_of("docker.images"),
          ("missing: " + "; ".join(missing) + "; run `bin/autoware-tt prefetch --images` (no chip)") if missing else
          "%d images present" % len(want), {"missing": missing})


def row_docker_network(ctx, R, st):
    if st["offline"]:
        R.add("docker.network", "SKIP", doc_of("docker.network"), "offline: no docker query")
        return
    net = ctx.cfg().host["network"]
    try:
        rc, out, err = lib.docker_run(["network", "ls", "--format", "{{.Name}}"], ctx.env, fake=ctx.fake)
    except (lib.DockerError, lib.CallRefused) as exc:
        R.add("docker.network", "FAIL", doc_of("docker.network"), str(exc))
        return
    ok = net in out.split()
    R.add("docker.network", "PASS" if ok else "FAIL", doc_of("docker.network"),
          "network %s %s" % (net, "exists" if ok else "is missing (scripts/autoware/run.sh creates it)"))


def row_cli_plan(ctx, R, st):
    plan = ctx.load_plan()
    call, text, _ = run_call(ctx, st["S"], ctx.cli_argv("--json", "plan"), "check.cli_plan", 1, "plan")
    data = extract_json(text)
    if call["rc"] != 0 or not isinstance(data, dict):
        R.add("cli.plan", "FAIL", doc_of("cli.plan"), "autoware_tt.py plan exited %s and printed no JSON object" % call["rc"])
        return
    bad = []
    if data.get("concurrent") is not False:
        bad.append("concurrent is %s, the Machine 1 layout runs one server at a time" % data.get("concurrent"))
    if data.get("chips") != [0]:
        bad.append("chips %s, expected [0]" % data.get("chips"))
    if data.get("problems"):
        bad.append("layout problems: %s" % "; ".join(data["problems"][:3]))
    by_model = dict((r["model"], r) for r in data.get("rows") or [])
    for key in lib.MODULES:
        model = lib.MODULE_MODEL[key]
        row = by_model.get(model)
        if row is None:
            bad.append("no row for %s" % model)
        elif row.get("container") != plan["modules"][key]["container"]:
            bad.append("%s: container %s, plan %s" % (key, row.get("container"), plan["modules"][key]["container"]))
        elif ctx.fake is False and int(row.get("port", 0)) != lib.REAL_PORT:
            bad.append("%s: port %s, expected %d" % (key, row.get("port"), lib.REAL_PORT))
    st["plan_json"] = data
    R.add("cli.plan", "FAIL" if bad else "PASS", doc_of("cli.plan"),
          "; ".join(bad) if bad else "layout %s: one chip (0), concurrent no, %d rows, containers equal the plan"
          % (data.get("layout"), len(by_model)), {"layout": data.get("layout"), "config": data.get("config")})


def row_cli_status(ctx, R, st):
    if st["offline"]:
        R.add("cli.status", "SKIP", doc_of("cli.status"), "offline: status asks docker and the servers")
        return
    call, text, _ = run_call(ctx, st["S"], ctx.cli_argv("--json", "status"), "check.cli_status", 1, "status")
    data = extract_json(text)
    if not isinstance(data, dict) or "rows" not in data:
        R.add("cli.status", "FAIL", doc_of("cli.status"), "autoware_tt.py status exited %s and printed no JSON" % call["rc"])
        return
    st["status_json"] = data
    rows = [{"container": r.get("container"), "phase": r.get("phase"), "health": r.get("health"), "running": r.get("running"),
             "orphan": r.get("orphan")} for r in data["rows"]]
    orphans = [r["container"] for r in rows if r.get("orphan")]
    R.add("cli.status", "WARN" if orphans else "PASS", doc_of("cli.status"),
          ("ORPHAN (the lock-holder is gone): %s; `down --include-foreign` recovers it gracefully" % " ".join(orphans)) if orphans else
          "; ".join("%s %s/%s%s" % (r["container"].replace("tt-model-", ""), r["phase"], r["health"], " running" if r["running"] else "")
                    for r in rows if r.get("running") or r.get("phase") not in ("exited", None)) or "no live state file",
          {"rows": rows, "notes": data.get("notes")})


def row_cli_cache(ctx, R, st):
    args = ["--json", "cache-check", "--no-hash"] + (["--no-docker"] if st["offline"] else [])
    call, text, _ = run_call(ctx, st["S"], ctx.cli_argv(*args), "check.cli_cache", 1, "cache-check")
    data = extract_json(text)
    if not isinstance(data, dict) or not data.get("models"):
        R.add("cli.cache_check", "FAIL", doc_of("cli.cache_check"), "cache-check exited %s and printed no JSON" % call["rc"])
        return
    verdicts = dict((m["model"], m["verdict"]) for m in data["models"])
    st["cache"] = dict((m["model"], m) for m in data["models"])
    # a model needs a warm boot when the profile the plan serves is not warm; PARTIAL with that profile recorded (tiny, fast never served) is fine
    need = [lib.MODULE_MODEL[m] for m in ctx.load_plan()["order"]
            if not warm_for_profile(st["cache"].get(lib.MODULE_MODEL[m]), served_profile(ctx, m))]
    other = [k for k, v in verdicts.items() if v != "WARM" and k not in need]
    R.add("cli.cache_check", "WARN" if need else "PASS", doc_of("cli.cache_check"),
          "verdicts: " + " ".join("%s=%s" % (k, v) for k, v in verdicts.items()) +
          ("; the warm step boots %s (chip time)" % " ".join(need) if need else "") +
          ("; %s: PARTIAL with the served profile recorded, no warm boot needed" % " ".join(other) if other else ""),
          {"verdicts": verdicts, "needs_warm_boot": need})


def row_containers(ctx, R, st):
    if st["offline"]:
        R.add("containers.running", "SKIP", doc_of("containers.running"), "offline: no docker query")
        return
    rows = docker_ps_all(ctx)
    if rows is None:
        R.add("containers.running", "FAIL", doc_of("containers.running"), "docker ps failed")
        return
    st["ps"] = rows
    bad, notes = [], []
    for r in rows:
        n = r["name"]
        if r["running"]:
            if n in ALLOWED_ORIGINAL_CONTAINERS:
                continue
            if n.startswith("tt-model-") or "replay" in n or n.startswith("ttaw-"):
                bad.append("%s is running (%s)" % (n, r["status"]))
            else:
                notes.append("%s (not ours) is running" % n)
        elif n.startswith(("ttaw-p5", "ttaw-p3")):
            bad.append("leftover %s (%s)" % (n, r["status"]))
        elif n.startswith("tt-model-"):
            notes.append("stopped %s present" % n)
    running = sorted(r["name"] for r in rows if r["running"] and r["name"] in ALLOWED_ORIGINAL_CONTAINERS)
    st["owner_running"] = running
    status = "FAIL" if bad else ("WARN" if notes else "PASS")
    R.add("containers.running", status, doc_of("containers.running"),
          "; ".join(bad + notes) if (bad or notes) else "running: %s" % (", ".join(running) or "nothing"),
          {"owner_running": running, "bad": bad, "notes": notes})


def row_hold(ctx, R, st):
    path = lib.hold_heavy_file(ctx.env)
    if os.path.exists(path):
        R.add("hold.heavy", "FAIL", doc_of("hold.heavy"), "%s exists: another session holds the heavy-job hold (%s)" % (path, (read_text(path, 200) or "").strip()))
    else:
        R.add("hold.heavy", "PASS", doc_of("hold.heavy"), "absent")


def row_load(ctx, R, st):
    plan = ctx.load_plan()
    load = ctx.load1()
    limit = plan["check"]["load1_max"]
    if load is None:
        R.add("host.load", "WARN", doc_of("host.load"), "the 1-minute load cannot be read")
    elif load > limit:
        R.add("host.load", "WARN", doc_of("host.load"), "1-minute load %.2f > %.1f: the drive waits up to %d s per step, then proceeds flagged load_high"
              % (load, limit, plan["load"]["wait_s"]), {"load1": load})
    else:
        R.add("host.load", "PASS", doc_of("host.load"), "1-minute load %.2f <= %.1f" % (load, limit), {"load1": load})


def row_disk(ctx, R, st):
    plan = ctx.load_plan()
    home = lib.ttaw_home(ctx.env)
    free = lib.disk_free_gb(home if os.path.isdir(home) else os.path.dirname(home) or "/")
    need = plan["check"]["disk_free_gb_min"]
    if free is None:
        R.add("host.disk", "WARN", doc_of("host.disk"), "free space of %s cannot be read" % home)
    else:
        R.add("host.disk", "PASS" if free >= need else "FAIL", doc_of("host.disk"),
              "%.1f GB free (need >= %d GB)" % (free, need), {"free_gb": free})


def row_rmem(ctx, R, st):
    plan = ctx.load_plan()
    text = read_text("/proc/sys/net/core/rmem_max", 64)
    try:
        value = int((text or "").strip())
    except ValueError:
        R.add("host.rmem", "WARN", doc_of("host.rmem"), "net.core.rmem_max cannot be read")
        return
    need = plan["check"]["rmem_max_min_bytes"]
    R.add("host.rmem", "PASS" if value >= need else "FAIL", doc_of("host.rmem"),
          "%d bytes (need >= %d)%s" % (value, need, "" if value >= need else "; the replay DDS needs it: sysctl -w net.core.rmem_max=%d" % need),
          {"rmem_max": value})


def planner_holder_pids(ctx):
    st = lib.read_state(ctx.target("planner").state_file) or {}
    pid = st.get("holder_pid")
    return {int(pid)} if (pid or "").isdigit() else set()


def planner_container_pids(ctx):
    rc, text = lib.docker_top(lib.OWNER_PLANNER_CONTAINER, ctx.env, ctx.fake)
    return set(lib.parse_top_pids(text)) if rc == 0 else None


def planner_pid_set(ctx, st):
    """(pids, known): the planner server's lock-holder pid plus, when docker can be asked, the pids of its container.
    `known` is False offline or when `docker top` failed (then a pid outside the set proves nothing)."""
    allowed = planner_holder_pids(ctx)
    known = True
    if not st["offline"]:
        _exists, running = container_exists(ctx, lib.OWNER_PLANNER_CONTAINER)
        if running:
            cpids = planner_container_pids(ctx)
            if cpids is None:
                known = False
            else:
                allowed |= cpids
    else:
        known = False
    return allowed, known


def row_chip_users(ctx, R, st):
    if ctx.fake:
        R.add("chip.users", "SKIP", doc_of("chip.users"), "fake session: the real chip is not used")
        return
    problems, notes = [], []
    mine = {os.getpid(), os.getppid()}
    hits = [(pid, cmd) for pid, cmd in proc_cmdlines() if pid not in mine and any(p in cmd for p in OTHER_USER_PATTERNS)
            and "ttaw_p5" not in cmd]
    for pid, cmd in hits:
        problems.append("process %d: %s" % (pid, cmd[:120]))
    dev = "/dev/tenstorrent/0"
    allowed, pids_known = planner_pid_set(ctx, st)
    if os.path.exists(dev):
        holders, unreadable = proc_fd_holders(dev)
        other = [p for p in holders if p not in allowed]
        if other and pids_known:
            problems.append("%s is open in pid(s) %s (not the planner server)" % (dev, " ".join(map(str, other))))
        elif other:
            notes.append("%s is open in pid(s) %s; the planner server's pids are not known here (offline or docker top failed)"
                         % (dev, " ".join(map(str, other))))
        if unreadable:
            notes.append("%d processes of other users cannot be inspected" % unreadable)
    else:
        notes.append("%s does not exist here" % dev)
    R.add("chip.users", "FAIL" if problems else ("WARN" if notes else "PASS"), doc_of("chip.users"),
          "; ".join(problems + notes) if (problems or notes) else "no other chip user found", {"found": problems})


def pid_alive(pid):
    return os.path.isdir("/proc/%d" % int(pid))


def lock_row(ctx, R, rid, path, label, st):
    """Who holds the advisory lock on `path`. /proc/locks names the pid that TOOK the lock, and ttserve.sh takes it with a
    short-lived `flock` child on the holder shell's open file (the lock outlives the child), so that pid is usually gone. The
    holder is therefore judged by the LIVE processes that have the file open (plus a live /proc/locks pid), never by the
    recorded pid alone."""
    if ctx.fake and rid == "chip.gr00t_lock":
        R.add(rid, "SKIP", doc_of(rid), "fake session")
        return
    ino = inode_of(path)
    if ino is None:
        R.add(rid, "WARN", doc_of(rid), "%s does not exist%s" % (path, "" if rid == "chip.gr00t_lock" else " (the first start creates it)"))
        return
    lock_pids = proc_lock_holders(ino)
    fd_pids, unreadable = proc_fd_holders(path)
    allowed = planner_pid_set(ctx, st)[0] if lock_pids else set()
    dead = [p for p in lock_pids if not pid_alive(p)]
    live = set(fd_pids) | set(p for p in lock_pids if pid_alive(p))
    other = sorted(live - allowed)
    extra = {"path": path, "inode": ino, "holders": lock_pids, "fd_holders": fd_pids, "recorded_pids_gone": dead}
    head = "%s inode %d" % (path, ino)
    if not lock_pids:
        note = ("; free (open without a lock in pid(s) %s)" % " ".join(map(str, sorted(live)))) if live else "; free"
        R.add(rid, "PASS", doc_of(rid), head + note, extra)
    elif other:
        R.add(rid, "FAIL", doc_of(rid), "%s; held, open in pid(s) %s (not the planner server's holder)" % (head, " ".join(map(str, other))), extra)
    elif live & allowed:
        R.add(rid, "PASS", doc_of(rid), "%s; held by the planner server's holder (pid %s)%s" % (
            head, " ".join(map(str, sorted(live & allowed))),
            ("; the pid /proc/locks records (%s) is a finished flock child" % " ".join(map(str, dead))) if dead else ""), extra)
    else:
        R.add(rid, "WARN", doc_of(rid), "%s; held, but no live process that can be inspected has it open (kernel pid(s) %s gone%s): "
              "the holder is unknown" % (head, " ".join(map(str, lock_pids)), ("; %d processes of other users cannot be inspected" % unreadable)
                                         if unreadable else ""), extra)
    st.setdefault("lock_inodes", {})[path] = ino


def row_chip_lock_file(ctx, R, st):
    lock_row(ctx, R, "chip.lock_file", ctx.env.get("TTAW_CHIP_LOCK") or "", "TTAW_CHIP_LOCK", st)


def row_gr00t_lock(ctx, R, st):
    home = ctx.env.get("HOME") or os.path.expanduser("~")
    path = os.path.join(home, LOCK_REL_GR00T)
    st["gr00t_lock"] = path
    lock_row(ctx, R, "chip.gr00t_lock", path, "gr00t lock", st)
    log = os.path.join(home, DEVICE_GUARD_LOG_REL)
    if os.path.exists(log) and not ctx.fake:
        age = lib.now() - os.stat(log).st_mtime
        R.add("chip.device_guard_log", "WARN" if age < 300 else "PASS", "age of experiments/gr00t/.device_guard.log",
              "last written %.0f s ago%s" % (age, " (recent activity of another chip user?)" if age < 300 else ""), {"age_s": age})


def row_lock_identity(ctx, R, st):
    if ctx.fake:
        R.add("chip.lock_identity", "SKIP", doc_of("chip.lock_identity"), "fake session")
        return
    mine = ctx.env.get("TTAW_CHIP_LOCK") or ""
    theirs = st.get("gr00t_lock") or os.path.join(ctx.env.get("HOME") or os.path.expanduser("~"), LOCK_REL_GR00T)
    a, b = inode_of(mine), inode_of(theirs)
    if a is None or b is None:
        R.add("chip.lock_identity", "WARN", doc_of("chip.lock_identity"), "cannot compare %s with %s (one does not exist)" % (mine, theirs))
    elif a == b:
        R.add("chip.lock_identity", "PASS", doc_of("chip.lock_identity"), "TTAW_CHIP_LOCK is the lock the other chip users take (inode %d)" % a)
    else:
        R.add("chip.lock_identity", "WARN", doc_of("chip.lock_identity"),
              "TTAW_CHIP_LOCK=%s (inode %d) is not %s (inode %d). %s" % (mine, a, theirs, b, DECISION_D5),
              {"ttaw_chip_lock": mine, "gr00t_lock": theirs, "decision": "D5"})


def row_pins(ctx, R, st):
    cfg = ctx.cfg()
    path = os.path.join(lib.ttaw_home(ctx.env), "run", "ttserve", FW_READING_FILE)
    text = read_text(path, 4096)
    if not text:
        R.add("chip.pins", "WARN", doc_of("chip.pins"), "%s is missing: the ttserve pre-flight reads the firmware under the chip lock instead" % path)
        return
    fw = re.findall(r"fw=([0-9.]+)", text) + re.findall(r";([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)", text)
    kmd = re.findall(r"TT-KMD ([0-9.]+)", text)
    exp_fw, exp_kmd = cfg.host["expect_fw"], cfg.host["expect_kmd"]
    ok_fw = (not exp_fw) or (exp_fw in fw)
    ok_kmd = (not exp_kmd) or (exp_kmd in kmd)
    age = None
    m = re.match(r"^\s*([0-9]+)", text)
    if m:
        age = lib.now() - float(m.group(1))
    R.add("chip.pins", "PASS" if (ok_fw and ok_kmd) else "WARN", doc_of("chip.pins"),
          "cached reading: firmware %s (expected %s), kernel module %s (expected %s)%s" % (
              " ".join(sorted(set(fw))) or "?", exp_fw, " ".join(kmd) or "?", exp_kmd,
              ", %.0f h old" % (age / 3600.0) if age is not None else ""), {"firmware": fw, "kmd": kmd})


def row_host_stack(ctx, R, st):
    """The live host stack against the pins: the cached firmware reading in chip.pins is hours old and says nothing about a package upgrade that
    happened since (2026-11-24: tenstorrent-dkms 2.11.0 -> 2.12.0 and sfpi 7.71.0 -> 7.96.0 by the desktop updater made the ttserve.sh pre-flight
    refuse every start, after the take-down had begun). Reads `modinfo` and package metadata only."""
    if ctx.fake:
        R.add("chip.host_stack", "SKIP", doc_of("chip.host_stack"), "fake session")
        return
    cfg = ctx.cfg()
    expect = ctx.env["TTSERVE_EXPECT_KMD"] if "TTSERVE_EXPECT_KMD" in ctx.env else cfg.host["expect_kmd"]
    stack = lib.read_host_stack()
    status, text = lib.host_stack_verdict(stack, expect)
    R.add("chip.host_stack", status, doc_of("chip.host_stack"), text, stack)


def row_mesh_state(ctx, R, st):
    """The chip may already be in the state 'mesh still dirty, reboot the host before the next boot' from an unclean stop that happened
    BEFORE this tool looked (the owner's planner server, a stop of an earlier session). Nothing else flags it: the take-down skips a stop of
    a server that is not running, and the cached firmware reading is hours old. Only log files are read."""
    info = lib.mesh_prior_state(lib.ttaw_home(ctx.env))
    st["mesh_prior"] = info
    name = os.path.basename(info["log"]) if info.get("log") else None
    if not info["found"]:
        R.add("chip.mesh_state", "PASS", doc_of("chip.mesh_state"), "no ttserve stop log under %s" % os.path.join(lib.ttaw_home(ctx.env), "logs"), info)
        return
    if not info["dirty"]:
        extra = ("; superseded: " + info["superseded"]) if info.get("superseded") else ""
        R.add("chip.mesh_state", "PASS", doc_of("chip.mesh_state"),
              "newest of %d stop log(s): %s (%s) says nothing about a dirty mesh%s" % (info["n_logs"], name, lib.iso(info["mtime"]), extra), info)
        return
    text = ("the newest ttserve stop log %s (%s) says the mesh is STILL DIRTY and the HOST must be rebooted before the next boot (tt-model issue #107): "
            "'%s'. Nothing newer cleared it: no host boot and no server boot since" % (name, lib.iso(info["mtime"]), info["line"]))
    if ctx.ack_dirty_mesh:
        R.add("chip.mesh_state", "WARN", doc_of("chip.mesh_state"),
              text + ". ACKNOWLEDGED with --ack-dirty-mesh: the first boot is NOT retried and a failed first boot ends the session with exit 7", info)
        return
    R.add("chip.mesh_state", "FAIL", doc_of("chip.mesh_state"),
          text + ". The owner decides about the host reboot. After it this row passes by itself. To go on without a reboot, first look at the chip by "
          "hand with the read-only `tt-smi -s` and only when it answers pass --ack-dirty-mesh", info)


def parse_last_predict(text):
    """Epoch seconds of the last `POST /predict` line of a `docker logs -t` text, None when there is none."""
    last = None
    for line in (text or "").splitlines():
        if "POST /predict" not in line:
            continue
        m = re.match(r"^\s*(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?Z", line)
        if m:
            t = parse_utc(m.group(1) + "Z")
            if t is not None:
                last = t + (float(m.group(2)) if m.group(2) else 0.0)
    return last


def planner_verdict(ctx, plan):
    """{'verdict': hung|healthy|unknown, 'health': ..., 'last_predict_utc', 'detail'} of the owner's planner server (information)."""
    t = ctx.target("planner")
    exists, running = container_exists(ctx, t.container)
    if not running:
        return {"verdict": "unknown", "health": None, "last_predict_utc": None, "detail": "the planner container is not running"}
    ok, err = health_of(t.host_url, plan["check"]["planner_health_timeout_s"])
    rc, logs = lib.docker_logs(t.container, ctx.env, tail=500, timestamps=True, fake=ctx.fake, timeout=30)
    last = parse_last_predict(logs) if rc == 0 else None
    age = (lib.now() - last) if last is not None else None
    if ok:
        verdict, detail = "healthy", "/health ok" + (", last POST /predict %.0f s ago" % age if age is not None else ", no POST /predict in the last 500 log lines")
    else:
        verdict, detail = "hung", "container running but /health does not answer (%s)%s" % (err, ", last POST /predict %.0f s ago" % age if age is not None else "")
    return {"verdict": verdict, "health": "ok" if ok else err, "last_predict_utc": lib.iso(last) if last is not None else None,
            "last_predict_age_s": age, "detail": detail}


def row_owner_planner(ctx, R, st):
    if st["offline"]:
        R.add("owner.planner", "SKIP", doc_of("owner.planner"), "offline: no HTTP, no docker logs")
        return
    info = planner_verdict(ctx, ctx.load_plan())
    st["planner"] = info
    R.add("owner.planner", "PASS", doc_of("owner.planner"), "INFORMATION, not a refusal: %s (%s)" % (info["verdict"], info["detail"]), info)


def data_home(ctx):
    return lib.ttaw_home(ctx.env), ctx.env.get("AUTOWARE_DATA") or os.path.join(ctx.env.get("HOME") or os.path.expanduser("~"), "autoware_data")


def row_data_bags(ctx, R, st):
    home, _aw = data_home(ctx)
    plan = ctx.load_plan()
    names = []
    for key in ("yolox", "bevdet", "bevformer"):
        names.append(plan["modules"][key]["bag"]["name"])
    names.append(((plan["modules"]["centerpoint"].get("alt_recipes") or {}).get("replay") or {}).get("bag", {}).get("name") or "pandaset_019")
    missing = [n for n in names if not os.path.isfile(os.path.join(home, "data", "bags", n, "metadata.yaml"))]
    R.add("data.bags", "FAIL" if missing else "PASS", doc_of("data.bags"),
          ("missing (no metadata.yaml): " + " ".join(missing)) if missing else "present: " + " ".join(names), {"missing": missing})


def row_data_sample(ctx, R, st):
    _home, aw = data_home(ctx)
    path = os.path.join(aw, "recordings", "bags", "sample-rosbag")
    ok = os.path.isfile(os.path.join(path, "metadata.yaml"))
    R.add("data.sample_rosbag", "PASS" if ok else "FAIL", doc_of("data.sample_rosbag"), path + ("" if ok else " has no metadata.yaml"))


def row_data_maps(ctx, R, st):
    _home, aw = data_home(ctx)
    missing = [m for m in ("sample-map-planning", "sample-map-rosbag") if not os.path.isdir(os.path.join(aw, "maps", m))]
    R.add("data.maps", "FAIL" if missing else "PASS", doc_of("data.maps"), ("missing: " + " ".join(missing)) if missing else "sample-map-planning, sample-map-rosbag")


def row_data_models(ctx, R, st):
    _home, aw = data_home(ctx)
    missing = []
    for d in ("diffusion_planner", "lidar_centerpoint", "tensorrt_yolox", "tensorrt_bevdet", "tensorrt_bevformer"):
        base = os.path.join(aw, "ml_models", d)
        found = False
        for root, _dirs, files in os.walk(base):
            if any(f.endswith(".onnx") for f in files):
                found = True
                break
        if not found:
            missing.append(d)
    R.add("data.ml_models", "FAIL" if missing else "PASS", doc_of("data.ml_models"),
          ("no .onnx file under: " + " ".join(missing)) if missing else "every ml_models directory holds its ONNX file(s)", {"missing": missing})


def row_data_stock(ctx, R, st):
    home, _aw = data_home(ctx)
    plan = ctx.load_plan()
    paths = []
    for key in ("bevdet", "bevformer"):
        pm = plan["modules"][key].get("param_maker") or {}
        argv = pm.get("argv") or []
        if "--src" in argv:
            paths.append(lib.expand_template(argv[argv.index("--src") + 1], {"home": home}))
    missing = [p for p in paths if not os.path.isfile(p)]
    R.add("data.stock_params", "FAIL" if missing else "PASS", doc_of("data.stock_params"),
          ("missing: " + " ".join(missing)) if missing else "present: " + " ".join(os.path.basename(p) for p in paths), {"missing": missing})


def row_data_hf(ctx, R, st):
    cache = st.get("cache")
    if not cache:
        R.add("data.hf_weights", "SKIP", doc_of("data.hf_weights"), "the cache-check row did not run or failed")
        return
    bad = ["%s (%s)" % (m, c["weights"]["status"]) for m, c in cache.items() if c["weights"]["status"] != "ok"]
    R.add("data.hf_weights", "FAIL" if bad else "PASS", doc_of("data.hf_weights"),
          ("weights not cached: " + " ".join(bad) + "; `bin/autoware-tt prefetch --weights` first (no chip)") if bad else "weights cached for every model")


def row_param_makers(ctx, R, st):
    S, chk = st["S"], st["dir"]
    plan = ctx.load_plan()
    problems, made = [], {}
    for key in ("bevdet", "bevformer"):
        pm = plan["modules"][key]
        spec = pm["spec"]
        url, _c, _t = server_url(ctx, S, "check.url_%s" % key, 1, spec)
        if not url:
            problems.append("%s: `url %s` failed" % (key, spec))
            continue
        dst = os.path.join(chk, "params", "%s.param.yaml" % key)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        values = recipe_values(ctx, pm, "check-%s" % key, os.path.join(chk, "dry", key), url, dst)
        argv = param_maker_argv(ctx, pm, values)
        call, text, _i = run_call(ctx, S, argv, "check.param_%s" % key, 1, "param")
        body = read_text(dst) or ""
        made[key] = dst
        if call["rc"] != 0 or not body:
            problems.append("%s: the parameter maker exited %s" % (key, call["rc"]))
        elif key == "bevformer" and not ("front_stamp" in body and "-accurate" in body):
            problems.append("bevformer file lacks front_stamp or the -accurate URL")
        elif key == "bevdet" and not (re.search(r"request_timeout_ms:\s*%s\b" % values["deadline_ms"], body) and re.search(r"jpeg_quality:\s*95\b", body)):
            problems.append("bevdet file lacks request_timeout_ms %s or jpeg_quality 95" % values["deadline_ms"])
    st["params"] = made
    R.add("param.makers", "FAIL" if problems else "PASS", doc_of("param.makers"),
          "; ".join(problems) if problems else "rendered into scratch: bevformer front_stamp + -accurate URL; bevdet timeout %s ms (UNMEASURED DRAFT) + jpeg q95"
          % ctx.target("bevdet").model.timeout_ms, {"files": made})


def parse_delegation(text):
    """The argv of the `autoware-tt: delegating ...: ARGV` line of a launch --dry-run."""
    for line in lib.strip_stamps(text).splitlines():
        # The env part holds a colon (the derived image tag, `ttaw-autoware:humble-2.0.0-dp`); the separator is a colon + space.
        m = re.match(r"^autoware-tt: delegating(?: with .+?)?: (.+)$", line.strip())
        if m:
            try:
                return shlex.split(m.group(1))
            except ValueError:
                return None
    return None


def row_nodes_dry(ctx, R, st):
    S, chk = st["S"], st["dir"]
    plan = ctx.load_plan()
    problems, notes, ok_n = [], [], 0
    cp_node = st.get("cp_node") or "integrated"
    for key in lib.MODULES:
        pm = lib.effective_module(plan, key, cp_node)
        spec = pm["spec"]
        integrated = pm["recipe"]["run_dir_discovery"] == "SIM_LOG_ROOT-one-subdir"
        if integrated and st["offline"]:
            notes.append("%s: launch --dry-run asks docker (skipped offline)" % key)
            continue
        url, _c, _t = server_url(ctx, S, "check.url_%s" % key, 2, spec) if not integrated else (ctx.target(spec).url, None, None)
        values = recipe_values(ctx, pm, "check-%s" % key, os.path.join(chk, "dry", key), url or "", (st.get("params") or {}).get(key, ""))
        argv = recipe_argv(ctx, pm, values)
        step = "check.dry_%s" % key
        if integrated:
            base = ctx.cli_base()
            dry = base + ["--dry-run"] + argv[len(base):]
            call, text, _i = run_call(ctx, S, dry, step, 1, "dry_run", env_extra=recipe_env(ctx, pm, values))
            got = parse_delegation(text)
            tail = argv[argv.index("--") + 1:] if "--" in argv else []
            if call["rc"] != 0 or got is None:
                problems.append("%s: launch --dry-run exited %s" % (key, call["rc"]))
            elif tail and got[-len(tail):] != tail:
                problems.append("%s: the delegated argv does not end with the recipe's passthrough %s: %s" % (key, tail, got))
            elif "--tt-url" in got and got[got.index("--tt-url") + 1] != url:
                problems.append("%s: delegated --tt-url %s, expected %s" % (key, got[got.index("--tt-url") + 1], url))
            else:
                ok_n += 1
            continue
        argv = argv + ["--dry-run"]
        env_x = recipe_env(ctx, pm, values)
        call, text, _i = run_call(ctx, S, argv, step, 1, "dry_run", env_extra=env_x)
        if call["rc"] == 3 and "other ttaw-aw-" in text:
            env_x["TTAW_SIM_ALLOW_OTHER_STACKS"] = "1"
            call, text, _i = run_call(ctx, S, argv, step, 2, "dry_run", env_extra=env_x)
            notes.append("%s: the dry-run refused while the owner's RViz container runs; accepted with TTAW_SIM_ALLOW_OTHER_STACKS=1 (dry-run only)" % key)
        if call["rc"] != 0:
            problems.append("%s: %s --dry-run exited %s" % (key, os.path.basename(argv[0]), call["rc"]))
        else:
            ok_n += 1
    R.add("nodes.dry_run", "FAIL" if problems else ("WARN" if notes else "PASS"), doc_of("nodes.dry_run"),
          "; ".join(problems + notes) if (problems or notes) else "%d of 5 recipes accepted by their scripts" % ok_n, {"accepted": ok_n})


def viz_env_defaults(ctx, viz_info):
    env_list = ((viz_info or {}).get("Config") or {}).get("Env") or []
    found = {}
    for item in env_list:
        k, _eq, v = str(item).partition("=")
        if k in ("DISPLAY", "XAUTHORITY"):
            found[k] = v
    uid = os.getuid() if hasattr(os, "getuid") else 1000
    out = {"DISPLAY": found.get("DISPLAY") or ":1", "XAUTHORITY": found.get("XAUTHORITY") or "/run/user/%d/gdm/Xauthority" % uid,
           "source": "the viz container's recorded Env" if len(found) == 2 else
           ("partly the viz container's Env, else the defaults" if found else "the defaults (no viz container to read)")}
    return out


def row_restore_prereq(ctx, R, st):
    problems, notes = [], []
    viz = None if st["offline"] else lib.docker_inspect(lib.VIZ_CONTAINER, ctx.env, ctx.fake)
    renv = viz_env_defaults(ctx, viz)
    st["restore_env"] = renv
    if not os.path.isdir("/tmp/.X11-unix"):
        problems.append("/tmp/.X11-unix is missing")
    if not os.path.isfile(renv["XAUTHORITY"]):
        notes.append("XAUTHORITY %s is not a file here" % renv["XAUTHORITY"])
    script = (ctx.env.get("TTAW_P5_RUN_RVIZ_SIM") if ctx.fake and ctx.env.get("TTAW_P5_RUN_RVIZ_SIM") else
              os.path.join(ctx.repo, "scripts", "autoware", lib.RESTORE_SCRIPT))
    if not os.access(script, os.X_OK):
        problems.append("%s is not executable" % script)
    if not st["offline"] and not ctx.fake:
        try:
            socket.create_connection(("packages.ros.org", 80), 5).close()
        except OSError as exc:
            notes.append("packages.ros.org is not reachable (%s): the stock viz image apt-installs ros-humble-demo-nodes-cpp" % exc)
    elif st["offline"]:
        notes.append("packages.ros.org not tested offline")
    R.add("restore.prereq", "FAIL" if problems else ("WARN" if notes else "PASS"), doc_of("restore.prereq"),
          "; ".join(problems + notes) if (problems or notes) else "DISPLAY=%s XAUTHORITY=%s (%s)" % (renv["DISPLAY"], renv["XAUTHORITY"], renv["source"]), renv)


def row_chain(ctx, R, st):
    pins = lib.chain_hash(ctx.load_plan(), ctx.repo)
    unmatched = [k for k in pins if k.startswith("<unmatched>")]
    st["chain"] = pins
    R.add("chain.pins", "WARN" if unmatched else "PASS", doc_of("chain.pins"),
          "%d files hashed" % len([k for k in pins if not k.startswith("<unmatched>")]) +
          (("; globs without a file: " + " ".join(u.split(":", 1)[1] for u in unmatched)) if unmatched else ""), {"n": len(pins)})


def row_git(ctx, R, st):
    info = git_info(ctx.repo)
    st["git"] = info
    dirty = info["dirty"]
    if info["head"] is None:
        R.add("git.state", "WARN", doc_of("git.state"), "git head cannot be read")
    elif dirty:
        R.add("git.state", "WARN", doc_of("git.state"), "head %s, %d uncommitted path(s): %s" % (info["head"][:12], len(dirty), "; ".join(dirty[:6])), info)
    else:
        R.add("git.state", "PASS", doc_of("git.state"), "head %s%s" % (info["head"][:12], "" if dirty is not None else " (dirty list unknown)"), info)


CHECK_ROW_FUNCS = (
    ("python", row_python), ("plan.file", row_plan_file), ("plan.consistency", row_plan_consistency), ("extract.module", row_extract),
    ("docker.engine", row_docker_engine), ("docker.images", row_docker_images), ("docker.network", row_docker_network),
    ("cli.plan", row_cli_plan), ("cli.status", row_cli_status), ("cli.cache_check", row_cli_cache),
    ("containers.running", row_containers), ("hold.heavy", row_hold), ("host.load", row_load), ("host.disk", row_disk),
    ("host.rmem", row_rmem), ("chip.users", row_chip_users), ("chip.lock_file", row_chip_lock_file),
    ("chip.gr00t_lock", row_gr00t_lock), ("chip.lock_identity", row_lock_identity), ("chip.pins", row_pins), ("chip.host_stack", row_host_stack),
    ("chip.mesh_state", row_mesh_state), ("owner.planner", row_owner_planner), ("data.bags", row_data_bags), ("data.sample_rosbag", row_data_sample),
    ("data.maps", row_data_maps), ("data.ml_models", row_data_models), ("data.stock_params", row_data_stock),
    ("data.hf_weights", row_data_hf), ("param.makers", row_param_makers), ("nodes.dry_run", row_nodes_dry),
    ("restore.prereq", row_restore_prereq), ("chain.pins", row_chain), ("git.state", row_git))


# rows about the REAL machine's images, data and weights: in a fake session they are information, not a refusal
FAKE_SOFT_ROWS = ("docker.images", "docker.network", "data.bags", "data.sample_rosbag", "data.maps", "data.ml_models", "data.stock_params",
                  "data.hf_weights", "chip.lock_file", "chip.pins", "restore.prereq")


def run_check_rows(ctx, chk_dir, offline, cp_node="integrated"):
    """Evaluate every row (read-only). The calls go to a scratch ledger in chk_dir. Returns (Rows, state dict)."""
    os.makedirs(os.path.join(chk_dir, "console"), exist_ok=True)
    S = lib.Session(chk_dir)
    R = Rows()
    st = {"S": S, "dir": chk_dir, "offline": offline, "cp_node": cp_node}
    for rid, fn in CHECK_ROW_FUNCS:
        before = len(R.rows)
        try:
            fn(ctx, R, st)
        except Refused as exc:
            R.add(rid, "FAIL", rid, "refused: %s" % exc.message)
        except Exit as exc:
            R.add(rid, "FAIL", rid, "exit %s: %s" % (exc.code, exc.message))
        except Exception as exc:        # a defect of the check must never look like a pass
            R.add(rid, "FAIL", rid, "internal error: %s: %s" % (type(exc).__name__, exc))
        if len(R.rows) == before:
            R.add(rid, "FAIL", rid, "the row produced no result")
        if ctx.fake and rid in FAKE_SOFT_ROWS:
            for row in R.rows[before:]:
                if row["status"] == "FAIL":
                    row["status"] = "WARN"
                    row["detail"] = "(fake session: not a prerequisite of the stub run) " + row["detail"]
    return R, st


def check_payload(ctx, R, st, sid, chk_dir, offline):
    c = R.counts()
    return {"schema": "ttaw-p5-check/1", "session": sid, "utc": lib.iso(), "t": lib.now(), "offline": bool(offline), "fake": bool(ctx.fake),
            "dir": chk_dir, "plan": {"path": ctx.plan_path, "sha256": ctx.plan_sha, "readiness_fingerprint": ctx.fingerprint},
            "counts": c, "verdict": "FAIL" if c["FAIL"] else ("WARN" if c["WARN"] else "PASS"),
            "owner": {"planner": st.get("planner"), "running": st.get("owner_running"), "restore_env": st.get("restore_env")},
            "git": st.get("git"), "rows": R.rows}


def check_text(payload):
    lines = ["ttaw-rehearsal check %s (%s)" % (payload["session"], payload["utc"]), ""]
    for r in payload["rows"]:
        lines.append("[%s] %-22s %s" % (r["status"], r["id"], ensure_ascii(r["detail"])))
    c = payload["counts"]
    lines += ["", "PASS %d  WARN %d  FAIL %d  SKIP %d  => %s" % (c["PASS"], c["WARN"], c["FAIL"], c["SKIP"], payload["verdict"])]
    return "\n".join(lines) + "\n"


def verb_check(ctx, a):
    ctx.setup_mode()
    ctx.load_plan()
    ctx.ack_dirty_mesh = bool(getattr(a, "ack_dirty_mesh", False))
    sid = ctx.args.session or lib.default_session_id()
    if not lib.valid_session_id(sid):
        raise Usage("session id '%s' must match %s" % (sid, lib.SESSION_ID_RE.pattern))
    if ctx.dry:
        ctx.emit("%s check --dry-run: would evaluate %d rows (read-only), writing nothing:" % (PROG, len(ROW_DOC)))
        for rid, text in ROW_DOC:
            ctx.emit("  %-20s %s" % (rid, text))
        ctx.nxt(ctx.cmd("check"))
        return lib.EXIT_OK
    chk_dir = lib.check_dir(ctx.env, sid)
    os.makedirs(chk_dir, exist_ok=True)
    R, st = run_check_rows(ctx, chk_dir, a.offline)
    payload = check_payload(ctx, R, st, sid, chk_dir, a.offline)
    lib.write_json_atomic(os.path.join(chk_dir, "check.json"), payload)
    write_text(os.path.join(chk_dir, "check.txt"), check_text(payload))
    if ctx.json:
        ctx.emit(json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=True))
    else:
        ctx.emit(check_text(payload).rstrip("\n"))
        ctx.emit("written: %s" % chk_dir)
    if R.fails():
        ctx.err_line("%s: REFUSED: %d check row(s) FAILED (%s); nothing was touched" % (PROG, len(R.fails()), " ".join(r["id"] for r in R.fails())))
        ctx.nxt("fix the FAIL rows above, then %s" % ctx.cmd("check"))
        return lib.EXIT_REFUSED
    ctx.nxt(ctx.cmd("session-begin --session <id> --cycles 3") if not ctx.args.session else ctx.cmd("session-begin --cycles 3"))
    return lib.EXIT_OK


# ----------------------------------------------------------------------------------------------- the plan view
def swap_calls_view(ctx, to_module, from_module, via):
    """The argv of the timed calls of one swap, as the verb will run them (display only)."""
    to_spec = ctx.module_spec(to_module)
    calls = []
    if via == "switch":
        calls.append(("switch", ctx.cli_argv("switch", to_spec, "--yes")))
        return calls
    if from_module:
        calls.append(("down", ctx.cli_argv("down", ctx.module_spec(from_module))))
    calls.append(("up_start", ctx.cli_argv("up", to_spec, "--no-request")))
    calls.append(("up_smoke", ctx.cli_argv("up", to_spec)))
    return calls


def node_view(ctx, module, cycle, cp_node):
    plan = ctx.load_plan()
    key = "bevformer" if module == lib.SIDE_MODULE else module
    pm = lib.effective_module(plan, key, cp_node if key == "centerpoint" else None)
    step_id = lib.SIDE_NODE_STEP if module == lib.SIDE_MODULE else lib.node_step_id(cycle, module)
    spec = ctx.module_spec(module)
    base = "<S>/nodes/%s.a1" % step_id
    integrated = pm["recipe"]["run_dir_discovery"] == "SIM_LOG_ROOT-one-subdir"
    out = base if integrated else base + "/run"
    label = "side-bevformer-fast" if module == lib.SIDE_MODULE else "c%d-%s" % (cycle, module)
    url = ctx.target(spec).url
    values = recipe_values(ctx, pm, label, out, url, base + "/params/%s.param.yaml" % key)
    calls = []
    maker = param_maker_argv(ctx, pm, values)
    if maker:
        calls.append(("param", maker))
    calls.append(("node", recipe_argv(ctx, pm, values)))
    return pm, calls, lib.expand_env(pm["recipe"].get("env") or {}, values)


def build_plan_view(ctx, cycles, side, cp_node):
    plan = ctx.load_plan()
    steps = lib.planned_steps(plan, cycles, side)
    est = plan.get("estimates") or {}
    prior = est.get("node_run_s_prior") or {}
    items, incumbent = [], None
    for st in steps:
        kind, module, cycle = st["kind"], st["module"], st["cycle"]
        item = {"step_id": st["step_id"], "kind": kind, "module": module, "cycle": cycle, "calls": [], "expected_s": None}
        if kind == "takedown":
            item["calls"] = [{"name": "docker_stop_viz", "argv": ["docker", "stop", "-t", "30", lib.VIZ_CONTAINER]},
                             {"name": "down_planner", "argv": ctx.cli_argv("down", "diffusion-planner", "--include-foreign")}]
            item["note"] = "consumer first; no timeout on the planner stop (a hung server needs about 2 min 46 s); creates HOLD_HEAVY"
        elif kind == "warm":
            item["calls"] = [{"name": "warm", "argv": ctx.cli_argv("warm", ctx.module_spec(module))}]
            item["note"] = "only for a spec whose served profile is not warm by cache-check (verdict WARM, or PARTIAL with that profile recorded)"
        elif kind in ("swap", "entry"):
            side_step = module == lib.SIDE_MODULE
            via = "switch" if side_step else "steps"
            frm = "bevformer" if side_step else incumbent
            item["via"] = via
            item["calls"] = [{"name": n, "argv": a} for n, a in swap_calls_view(ctx, module, frm, via)]
            incumbent = module
        elif kind == "node":
            pm, calls, env = node_view(ctx, module, cycle, cp_node)
            item["calls"] = [{"name": n, "argv": a} for n, a in calls]
            item["env"] = env
            item["mode"] = pm["node_mode"]
            item["container"] = pm["node_container"]
            key = "bevformer" if module == lib.SIDE_MODULE else module
            item["expected_s"] = prior.get(key)
        elif kind == "stop":
            item["calls"] = [{"name": "down", "argv": ctx.cli_argv("down", ctx.module_spec(incumbent or "bevformer"))}]
        elif kind == "restore":
            item["calls"] = [{"name": "run_rviz_sim", "argv": ["scripts/autoware/run_rviz_sim.sh", "--backend", "tt", "--traffic", "<recorded, default 10>",
                                                               "--ped-speed", "<recorded, default 1.2>"]}]
            item["note"] = "from the repository path, own session, SIGTERM only after %d s" % plan["timeouts_s"]["restore_run_rviz"]
        items.append(item)
    return items


def verb_plan(ctx, a):
    ctx.setup_mode(strict=False)
    plan = ctx.load_plan()
    cycles = a.cycles or plan["cycles_default"]
    side = a.side_swap != "no"
    items = build_plan_view(ctx, cycles, side, "integrated")
    est = plan.get("estimates") or {}
    readiness = [{"id": i["id"], "kind": i["kind"], "title": i["title"], "decider": i.get("decider")} for i in plan["readiness"]["items"]]
    if ctx.json:
        ctx.emit(json.dumps({"schema": "ttaw-p5-plan-view/1", "plan_sha256": ctx.plan_sha, "readiness_fingerprint": ctx.fingerprint,
                             "layout": plan["layout"], "cycles": cycles, "side_swap": side, "order": plan["order"], "steps": items,
                             "estimates": est, "readiness": readiness, "scope": plan["readiness"]["scope_sentence"]}, indent=2, ensure_ascii=True))
        return lib.EXIT_OK
    ctx.emit("%s plan: layout %s, %d cycles of %s, side swap %s" % (PROG, plan["layout"], cycles, " -> ".join(plan["order"]), "yes" if side else "no"))
    ctx.emit("plan %s sha256 %s, readiness fingerprint %s" % (ctx.plan_path, ctx.plan_sha[:16], ctx.fingerprint))
    sm = est.get("session_minutes")
    if sm:
        ctx.emit("planning figure (NOT a criterion): exclusive chip use about %s-%s min, hold limit %s min" % (sm[0], sm[1], est.get("hold_limit_min")))
    ctx.emit("")
    for i, it in enumerate(items, 1):
        ctx.emit("%3d. %-28s %-8s%s" % (i, it["step_id"], it["kind"], ("  about %s s (one earlier run of the script)" % it["expected_s"]) if it.get("expected_s") else ""))
        for c in it["calls"]:
            ctx.emit("       %-14s %s" % (c["name"], lib.shell_line(c["argv"])))
        if it.get("env"):
            ctx.emit("       env            %s" % " ".join("%s=%s" % kv for kv in it["env"].items()))
        if it.get("note"):
            ctx.emit("       note           %s" % it["note"])
    ctx.emit("")
    ctx.emit("readiness checklist (pre-registered, fingerprint %s):" % ctx.fingerprint)
    for r in readiness:
        ctx.emit("  %-4s [%-8s] %s%s" % (r["id"], r["kind"], r["title"], ("  (decider: %s)" % r["decider"]) if r.get("decider") else ""))
    ctx.emit("")
    ctx.emit(plan["readiness"]["scope_sentence"])
    ctx.nxt(ctx.cmd("check"))
    return lib.EXIT_OK


# ----------------------------------------------------------------------------------------------- session-begin
def owner_commands_text(ctx, S, sid, renv, args_rviz, lock):
    repo = ctx.repo
    ttserve = os.path.join(repo, "scripts", "tt", "ttserve.sh")
    lines = [
        "%s ttaw-rehearsal session %s began. This file is written BEFORE anything is stopped." % (lib.iso(), sid),
        "",
        "What was running when the session began is in owner/ (docker ps, inspect, top, the rviz_assist command line, the two logs).",
        "",
        "RESTORE THE OWNER'S STANDARD SESSION (what `session-end` does; use this by hand when the harness died):",
        "  1. source %s" % os.path.join(repo, "scripts", "env.sh"),
        "  2. export TTAW_CHIP_LOCK=%s        (the SAME value as in this session)" % shlex.quote(lock or ""),
        "  3. make sure no tt-model-* container runs:  docker ps --format '{{.Names}}'   (stop a leftover one with bin/autoware-tt down <spec>)",
        "  4. export DISPLAY=%s XAUTHORITY=%s" % (renv["DISPLAY"], shlex.quote(renv["XAUTHORITY"])),
        "  5. cd %s && scripts/autoware/run_rviz_sim.sh --backend tt --traffic %s --ped-speed %s"
        % (shlex.quote(repo), args_rviz["traffic"], args_rviz["ped_speed"]),
        "     (recreates ttaw-aw-viz, starts the planner server through scripts/tt/ttserve.sh when /health is not ok, starts the stack",
        "      with --reuse --no-drive --rviz, snap_initialpose and rviz_assist)",
        "  the planner server alone:  %s start diffusion-planner --wait 1500 --attach-net ttaw" % shlex.quote(ttserve),
        "  if the start says exit 4 (READY, network attach failed):  docker network connect ttaw %s" % lib.OWNER_PLANNER_CONTAINER,
        "  remove %s by hand only when it is stale (a session that created it removes it itself)." % lib.hold_heavy_file(ctx.env),
        "",
        "WHAT CANNOT BE RESTORED: the objects the owner added in RViz (3 stationary buses at (3736.1,73728.0), (3746.4,73775.4),",
        "(3724.1,73721.5), maybe a parked car at (3749.8,73784.7), and pedestrians) are gone; the roaming cars, buses and pedestrians of the scene are regenerated with a",
        "new seed; the RViz view state is not stored anywhere. After the restore: set 2D Pose Estimate and 2D Goal Pose, press AUTO.",
        "",
    ]
    return "\n".join(lines)


def parse_rviz_assist_args(top_text):
    traffic, ped = None, None
    for line in (top_text or "").splitlines():
        if "rviz_assist.py" in line:
            m = re.search(r"--traffic[ =](\d+)", line)
            if m:
                traffic = int(m.group(1))
            m = re.search(r"--ped-speed[ =]([0-9.]+)", line)
            if m:
                ped = m.group(1)
    return traffic, ped


def record_owner_state(ctx, S, a, st):
    """owner/: docker ps, inspect, top of both owner containers, the rviz_assist command line, the two logs, the planner state."""
    od = S.path("owner")
    os.makedirs(od, exist_ok=True)
    notes = []
    rows = docker_ps_all(ctx)
    if rows is not None:
        write_text(os.path.join(od, "docker_ps.txt"), "\n".join("%s|%s|%s|%s" % (r["name"], r["status"], r["image"], r["id"]) for r in rows) + "\n")
    top_viz = ""
    for name, base in ((lib.VIZ_CONTAINER, "viz"), (lib.OWNER_PLANNER_CONTAINER, "planner")):
        try:
            rc, out, err = lib.docker_run(["inspect", name], ctx.env, fake=ctx.fake)
        except (lib.DockerError, lib.CallRefused) as exc:
            notes.append("%s: docker inspect failed: %s" % (name, exc))
            continue
        if rc == 0 and out.strip():
            write_text(os.path.join(od, "%s_inspect.json" % base), out)
        else:
            notes.append("%s: not present (docker inspect rc %s)" % (name, rc))
            continue
        try:
            rc, out, err = lib.docker_run(["top", name, "-eo", "pid,args"], ctx.env, fake=ctx.fake)
        except (lib.DockerError, lib.CallRefused) as exc:
            notes.append("%s: docker top failed: %s" % (name, exc))
            continue
        write_text(os.path.join(od, "%s_top.txt" % base), out if rc == 0 else "docker top rc %s: %s" % (rc, err))
        if base == "viz" and rc == 0:
            top_viz = out
    traffic, ped = parse_rviz_assist_args(top_viz)
    args_rviz = {"traffic": traffic if traffic is not None else lib.DEFAULT_RVIZ_ASSIST["traffic"],
                 "ped_speed": ped if ped is not None else lib.DEFAULT_RVIZ_ASSIST["ped_speed"]}
    if traffic is None or ped is None:
        notes.append("the rviz_assist command line was not found (viz container not running or not started by run_rviz_sim.sh): "
                     "defaults --traffic %s --ped-speed %s" % (args_rviz["traffic"], args_rviz["ped_speed"]))
    log_root = ctx.env.get("SIM_LOG_ROOT") or os.path.join(lib.ttaw_home(ctx.env), "logs", "aw_sim")
    for name in ("rviz_assist.log", "snap_initialpose.log"):
        src = os.path.join(log_root, name)
        if os.path.isfile(src):
            copy_file(src, os.path.join(od, name))
        else:
            notes.append("%s not found (the restore truncates it anyway)" % src)
    pt = ctx.target("planner")
    if os.path.isfile(pt.state_file):
        copy_file(pt.state_file, os.path.join(od, "planner.state"))
    if a.snapshot_objects:
        call, text, _i = run_call(ctx, S, ["docker", "exec", lib.VIZ_CONTAINER, "ros2", "topic", "echo", "--once",
                                           "/perception/object_recognition/objects"], "session-begin", 1, "objects_snapshot", timeout=20)
        body = lib.strip_stamps(text)
        write_text(os.path.join(od, "objects_snapshot.txt"), body)
        if call["rc"] != 0:
            notes.append("the objects snapshot failed (rc %s): see owner/objects_snapshot.txt" % call["rc"])
    return args_rviz, notes


def do_session_begin(ctx, a):
    """Everything of session-begin up to the point where nothing of the owner's has been touched. Returns the Session."""
    ctx.setup_mode()
    plan = ctx.load_plan()
    ctx.need_chip("session-begin")
    if getattr(a, "chip_lock", None):
        ctx.env["TTAW_CHIP_LOCK"] = os.path.abspath(a.chip_lock)
    lock = ctx.env.get("TTAW_CHIP_LOCK")
    if not lock:
        raise Usage("TTAW_CHIP_LOCK is not set: run through bin/ttaw-rehearsal (it sources scripts/env.sh) or pass --chip-lock PATH")
    sid = ctx.args.session or lib.default_session_id()
    ctx.args.session = sid
    try:
        directory = lib.session_dir(ctx.env, sid)
    except lib.P5Error as exc:
        raise Usage(str(exc))
    if os.path.isdir(directory) and os.listdir(directory):
        raise Refused("session directory %s exists and is not empty: use a new --session id" % directory)
    cycles = a.cycles or plan["cycles_default"]
    if cycles < 1:
        raise Usage("--cycles must be >= 1")
    cp_node = a.cp_node or "integrated"
    if cp_node == "replay" and "replay" not in (plan["modules"]["centerpoint"].get("alt_recipes") or {}):
        raise Usage("the plan has no CenterPoint replay recipe")
    chk_dir = lib.check_dir(ctx.env, sid)
    os.makedirs(chk_dir, exist_ok=True)
    ctx.ack_dirty_mesh = bool(getattr(a, "ack_dirty_mesh", False))
    ctx.emit("%s session-begin %s: running the check rows (read-only), written to %s" % (PROG, sid, chk_dir))
    R, cst = run_check_rows(ctx, chk_dir, False, cp_node)
    payload = check_payload(ctx, R, cst, sid, chk_dir, False)
    lib.write_json_atomic(os.path.join(chk_dir, "check.json"), payload)
    write_text(os.path.join(chk_dir, "check.txt"), check_text(payload))
    ctx.emit(check_text(payload).rstrip("\n"))
    if R.fails():
        raise Refused("%d check row(s) FAILED (%s); nothing was touched, no session was created" % (len(R.fails()), " ".join(r["id"] for r in R.fails())))
    git = cst.get("git") or git_info(ctx.repo)
    dirty = git.get("dirty")
    if dirty and not ctx.fake and not a.allow_uncommitted:
        raise Refused("the working tree has %d uncommitted path(s) (%s); commit first, or pass --allow-uncommitted (a deviation is recorded)"
                      % (len(dirty), "; ".join(dirty[:4])))
    chain = cst.get("chain") or lib.chain_hash(plan, ctx.repo)
    renv = cst.get("restore_env") or viz_env_defaults(ctx, None)
    settings = {
        "layout": plan["layout"], "cycles": cycles, "order": list(plan["order"]), "cp_node": cp_node, "side_swap": a.side_swap != "no",
        "load_max": a.load_max if getattr(a, "load_max", None) is not None else plan["load"]["max1"],
        "load_wait_s": a.load_wait if getattr(a, "load_wait", None) is not None else plan["load"]["wait_s"],
        "max_hold_min": a.max_hold_min if getattr(a, "max_hold_min", None) is not None else plan["hold"]["max_min"],
        "no_restore": bool(getattr(a, "no_restore", False)), "chip_lock": lock, "chip_lock_inode": inode_of(lock),
        "restore_env": renv, "check_dir": chk_dir, "allow_drift": bool(getattr(a, "allow_drift", False)),
        "sets": list(ctx.sets),
    }
    manifest = lib.new_manifest(sid, directory, ctx.fake, ctx.plan_path, ctx.plan_sha, ctx.fingerprint, settings,
                                {"head": git.get("head"), "dirty": dirty or []}, chain)
    deadlines = {}
    for key in lib.MODULES:
        t = ctx.target(key)
        deadlines[key] = {"deadline_ms": t.model.timeout_ms, "draft": bool(t.model.timeout_draft), "source": "config/autoware_tt.ini"}
    manifest["deadlines_ms"] = deadlines
    manifest["settings"]["deadlines_ms"] = deadlines
    prior = cst.get("mesh_prior") or {}
    manifest["mesh_prior"] = {"dirty": bool(prior.get("dirty")), "acknowledged": bool(prior.get("dirty")) and bool(ctx.ack_dirty_mesh),
                              "log": prior.get("log"), "log_utc": lib.iso(prior["mtime"]) if prior.get("mtime") else None, "line": prior.get("line")}
    manifest["load1_session_start"] = ctx.load1()
    host_stack = None
    if not ctx.fake:
        host_stack = lib.read_host_stack()
        host_stack["expect_kmd"] = ctx.env["TTSERVE_EXPECT_KMD"] if "TTSERVE_EXPECT_KMD" in ctx.env else ctx.cfg().host["expect_kmd"]
        manifest["host_stack"] = host_stack
    try:
        S = lib.Session.create(directory, manifest, echo=ctx.out)
    except lib.SessionError as exc:
        raise Refused(str(exc))
    ctx.S = S
    S.add_command(lib.shell_line([BIN_REL] + sys.argv[1:]))
    S.log("session %s created: %s (fake=%s)" % (sid, directory, ctx.fake), tag=PROG)
    copy_file(os.path.join(chk_dir, "check.json"), S.path("check.json"))
    copy_file(os.path.join(chk_dir, "check.txt"), S.path("check.txt"))
    lib.write_json_atomic(S.path("chain_pins.json"), chain)
    if dirty and not ctx.fake and a.allow_uncommitted:
        S.deviation("session begun with %d uncommitted path(s) (--allow-uncommitted): %s" % (len(dirty), "; ".join(dirty[:6])))
    if dirty and ctx.fake:
        S.event("note", text="fake session: %d uncommitted path(s) not judged" % len(dirty))
    if host_stack:
        text = lib.host_stack_deviation(host_stack, host_stack["expect_kmd"], ctx.cfg().host["expect_kmd"])
        if text:
            S.deviation(text, numeric=True)
    if prior.get("dirty"):
        S.deviation("the chip's mesh was marked dirty by an unclean stop BEFORE this session (%s: '%s') and the operator acknowledged it with "
                    "--ack-dirty-mesh: no automatic retry of the first boot; a failed first boot ends the session with exit 7"
                    % (os.path.basename(prior.get("log") or "?"), prior.get("line")))
    if cp_node == "replay":
        S.deviation("CenterPoint runs as a bag replay (replay_cp.sh) instead of the integrated launch, chosen with --cp-node replay")
    if a.side_swap == "no":
        S.deviation("--side-swap no: the bevformer accurate -> fast side swap is not run")
    args_rviz, notes = record_owner_state(ctx, S, a, cst)
    planner = cst.get("planner") or {"verdict": "unknown", "last_predict_utc": None}
    S.update(owner_start={"containers": list(cst.get("owner_running") or []), "planner_health": planner.get("verdict"),
                          "planner_last_predict_utc": planner.get("last_predict_utc"), "rviz_assist_args": args_rviz})
    write_text(S.path("owner_stopped.txt"), owner_commands_text(ctx, S, sid, renv, args_rviz, lock))
    for n in notes:
        S.log("note: " + n, tag=PROG)
    for r in R.rows:
        if r["status"] == "WARN":
            S.log("check WARN %s: %s" % (r["id"], r["detail"][:300]), tag=PROG)
    return S


def verb_session_begin(ctx, a):
    if ctx.dry:
        ctx.setup_mode(strict=False)
        plan = ctx.load_plan()
        ctx.emit("%s session-begin --dry-run: would run %d check rows, create %s, record the owner's containers, the rviz_assist command line, "
                 "the two logs, the chain pins and owner_stopped.txt; it stops nothing." % (PROG, len(ROW_DOC), "$TTAW_HOME/logs/p5_<id>/"))
        ctx.emit("settings: cycles %s, cp-node %s, side swap %s, hold limit %s min" % (a.cycles or plan["cycles_default"], a.cp_node or "integrated",
                                                                                       a.side_swap or "yes", plan["hold"]["max_min"]))
        ctx.nxt(ctx.cmd("session-begin --cycles %s" % (a.cycles or plan["cycles_default"])))
        return lib.EXIT_OK
    S = do_session_begin(ctx, a)
    ctx.emit("")
    ctx.emit("session %s is begun. NOTHING of the owner's was stopped. Recorded: %s" % (ctx.args.session, S.dir))
    ctx.emit("The owner's restore commands are in %s" % S.path("owner_stopped.txt"))
    ctx.nxt(ctx.cmd("takedown") + "     (stops ttaw-aw-viz and the owner's planner server; the restore is `session-end`)")
    return lib.EXIT_OK


# ----------------------------------------------------------------------------------------------- takedown
def hold_create(ctx, S):
    """HOLD_HEAVY: created only when absent; the flag says whether THIS session made it."""
    path = lib.hold_heavy_file(ctx.env)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        S.update(hold_created=False)
        S.log("HOLD_HEAVY already existed: left in place, not removed by this session", tag=PROG)
        return False
    try:
        os.write(fd, ("ttaw-rehearsal session %s %s\n" % (S.read().get("session"), lib.iso())).encode("ascii", "replace"))
    finally:
        os.close(fd)
    S.update(hold_created=True)
    S.log("HOLD_HEAVY created: %s" % path, tag=PROG)
    return True


def hold_release(ctx, S):
    flags = flags_of(S)
    path = lib.hold_heavy_file(ctx.env)
    if flags.get("hold_created") and os.path.exists(path):
        try:
            os.unlink(path)
            S.log("HOLD_HEAVY removed (this session created it)", tag=PROG)
        except OSError as exc:
            S.log("WARNING: cannot remove %s: %s" % (path, exc), tag=PROG)
            return False
    if flags.get("hold_created"):
        S.update(hold_created=False)
    return True


def pending_lines(ctx, S, reason):
    data = S.read()
    return ["session: %s" % data.get("session"), "written: %s" % lib.iso(), "reason: %s" % reason,
            "directory: %s" % S.dir, "",
            "The owner's stack (RViz container and planner server) is DOWN because of this session.",
            "Restore it with:  %s session-end --session %s --restore-only%s" % (os.path.join(ctx.repo, BIN_REL), data.get("session"),
                                                                              " --fake" if ctx.fake else ""),
            "or by hand with the commands in: %s" % S.path("owner_stopped.txt"), ""]


def stop_text_of(ctx, state, console_text):
    """The console text plus the stop log the state file names (the log has the post-check lines)."""
    extra = ""
    path = (state or {}).get("stop_log")
    if path and os.path.isfile(path):
        extra = read_text(path) or ""
    return (console_text or "") + "\n" + extra


def judge_stop(ctx, container, state, text):
    """The facts of a stop: container state (docker), the state file, the stop text. verdict 'stopped' | 'may_hold'."""
    exists, running = container_exists(ctx, container)
    parsed = lib.parse_stop_text(text)
    hard = [("%s %s" % tuple(x)).strip() for x in parsed["fail_lines"] if re.match(r"^(fuser|f" "lock)", x[0])]
    hard += parsed["still_alive"]
    phase = (state or {}).get("phase")
    t_exit = lib.state_float(state, "t_exit")
    after = running_tt_model(ctx)
    may_hold = bool(running) or exists is None or bool(hard)
    return {"container_exists": exists, "container_running": running, "tt_model_containers_after": after, "phase": phase, "t_exit": t_exit,
            "exit_code": (state or {}).get("exit_code"), "clean": parsed["clean"], "hard_failures": hard,
            "fail_lines": parsed["fail_lines"], "mesh_reset": bool(parsed["mesh_reset_lines"]), "orphan": parsed["orphan"],
            "tt_model_stop_s": parsed["tt_model_stop_s"], "total_stop_s": parsed["total_stop_s"],
            "stop_log": (state or {}).get("stop_log"), "verdict": "may_hold" if may_hold else "stopped"}


def save_serve_files(ctx, S, target, state, label, stop=False):
    """Copy the state file (after_start / after_stop), the stop log and the smoke records into S/serve/<container>.<t_spawn>/."""
    st = lib.read_state(target.state_file) if state is None else state
    if st is None:
        return None
    d = S.serve_dir(target.container, st.get("t_spawn") or "unknown")
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(target.state_file):
        copy_file(target.state_file, os.path.join(d, label + ".state"))
    if stop:
        sl = st.get("stop_log")
        if sl and os.path.isfile(sl):
            copy_file(sl, os.path.join(d, "stop.log"))
            clog = sl.replace("_stop_", "_", 1)
            if clog.endswith(".log"):
                clog = clog[:-len(".log")] + ".container.log"
            if os.path.isfile(clog):
                copy_file(clog, os.path.join(d, "container.log"))
        hl = st.get("log")
        if hl and os.path.isfile(hl):
            copy_file(hl, os.path.join(d, "holder.log"))
    return d


def takedown_step(ctx, S, a):
    plan = ctx.load_plan()
    cfg_t = ctx.target("planner")
    data = S.read()
    flags = flags_of(S)
    only = a.only
    step_id = "takedown"
    if takedown_active(S) and not only:
        S.log("the take-down is already done for this session: nothing to do", tag=PROG)
        return {"status": "ok", "already": True}
    if flags.get("restore_done"):
        # the owner's stack was restored in between (an earlier drive ended): a new take-down starts a new stretch of exclusive use
        st0 = settings_of(S)
        d0 = S.read()
        if d0.get("t_exclusive_start") is not None and d0.get("t_exclusive_end") is not None:
            st0["exclusive_prior_s"] = float(st0.get("exclusive_prior_s") or 0.0) + (d0["t_exclusive_end"] - d0["t_exclusive_start"])
        S.update(settings=st0, restore_done=False, t_exclusive_start=None, t_exclusive_end=None)
        flags = flags_of(S)
        S.log("take-down again after a restore (the earlier stretch of exclusive use is kept in the total)", tag=PROG)
    attempt = S.next_attempt(step_id)
    rec = {"kind": "takedown", "step_id": step_id, "attempt": attempt, "status": "infra_failed", "fake": ctx.fake, "calls": [],
           "viz": {}, "planner": {}, "reasons": {}}
    real = lib.docker_real(ctx.env, ctx.fake)
    if not real["ok"]:
        raise Refused("docker is not usable: %s (nothing was changed)" % real["problem"])
    if not os.path.isfile(S.path("owner_stopped.txt")):
        raise Refused("owner_stopped.txt is missing: session-begin did not finish; nothing was changed")
    drift = lib.chain_drift((data.get("chain_pins") or {}).get("before"), lib.chain_hash(plan, ctx.repo))
    if drift and not settings_of(S).get("allow_drift"):
        raise Refused("chain drift before the take-down (%s): the scripts differ from the pins of session-begin; nothing was changed"
                      % ", ".join(drift[:5]))
    if drift:
        S.deviation("[chain drift allowed at take-down] %s" % ", ".join(drift[:8]), numeric=True)
    # ---- (a) the consumer first
    if only in (None, "viz"):
        exists, running = container_exists(ctx, lib.VIZ_CONTAINER)
        if flags.get("viz_stopped") and not running:
            S.log("ttaw-aw-viz is already stopped by this session", tag=PROG)
            rec["viz"] = {"was_running": True, "already_stopped": True}
        elif not running:
            S.log("ttaw-aw-viz is not running: nothing to stop (and nothing to restore of it)", tag=PROG)
            rec["viz"] = {"was_running": False}
        else:
            S.update(viz_stopped=True, restore_pending=True)           # BEFORE the stop: an interrupt in the middle still gets its restore
            path = write_pending_file(ctx, S, pending_lines(ctx, S, "ttaw-aw-viz is being stopped"))
            S.log("docker stop -t 30 %s (the owner's RViz container; consumer first)" % lib.VIZ_CONTAINER, tag=PROG)
            call, text, _i = run_call(ctx, S, ["docker", "stop", "-t", str(plan["timeouts_s"].get("docker_stop_grace_s", 30)), lib.VIZ_CONTAINER],
                                      step_id, attempt, "docker_stop_viz")
            rec["calls"].append(call)
            exists, running = container_exists(ctx, lib.VIZ_CONTAINER)
            if running is not False:
                S.update(viz_stopped=False)
                if not flags_of(S).get("planner_stopped"):
                    S.update(restore_pending=False)
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
                rec["reasons"]["viz"] = "still running after docker stop"
                S.write_step(rec)
                raise Exit(lib.EXIT_STEP_FAILED, "%s is still running after docker stop: nothing else was touched (the planner server was not stopped)"
                           % lib.VIZ_CONTAINER)
            rec["viz"] = {"was_running": True, "stopped": True, "rc": call["rc"]}
            S.event("note", text="viz stopped", container=lib.VIZ_CONTAINER)
    if only == "viz":
        # a partial take-down writes no step record: `takedown` is complete only when the planner server is down and the chip is free
        S.event("note", text="takedown --only viz done", viz=rec.get("viz"))
        return rec
    # ---- (b) the owner's planner server
    flags = flags_of(S)
    exists, running = container_exists(ctx, lib.OWNER_PLANNER_CONTAINER)
    if running is None:
        raise Exit(lib.EXIT_SERVER_MAY_HOLD, "docker cannot tell whether the planner server runs: planner NOT touched", restore=False)
    live_state = lib.read_state(cfg_t.state_file) or {}
    holder_alive = (live_state.get("holder_pid") or "").isdigit() and os.path.isdir("/proc/%s" % live_state.get("holder_pid"))
    if only == "planner" and not (flags.get("viz_stopped") or owner_viz_absent(S)):
        raise Refused("consumer first: stop ttaw-aw-viz before the planner server (`takedown` without --only does both in order)")
    if running or holder_alive:
        if not flags.get("restore_pending"):
            S.update(restore_pending=True)
            write_pending_file(ctx, S, pending_lines(ctx, S, "the owner's planner server is being stopped"))
        S.update(planner_stopped=True)                                  # BEFORE the stop
        S.log("stopping the owner's planner server: autoware_tt.py down diffusion-planner --include-foreign (no timeout, nothing is forced; "
              "a hung server needs about 2 min 46 s)", tag=PROG)
        argv = ctx.cli_argv("down", plan["modules"]["planner"]["spec"], "--include-foreign")
        with watched(ctx, S, "the planner stop", plan["timeouts_s"]["swap_call"]):
            call, text, _i = run_call(ctx, S, argv, step_id, attempt, "down_planner")
        rec["calls"].append(call)
        fell_back = False
        if call["rc"] == lib.EXIT_REFUSED and (running_tt_model(ctx) or []):
            S.deviation("the Phase 4 CLI refused `down diffusion-planner --include-foreign` (rc 3) with nothing stopped; the single fallback "
                        "scripts/tt/ttserve.sh stop diffusion-planner was run. Phase 4 defect candidate: %s" % lib.strip_stamps(text).strip()[-240:].replace("\n", " "))
            ttserve = ctx.env.get("AUTOWARE_TT_TTSERVE") if ctx.fake else os.path.join(ctx.repo, "scripts", "tt", "ttserve.sh")
            S.log("fallback (once): %s stop diffusion-planner" % ttserve, tag=PROG)
            call2, text2, _i2 = run_call(ctx, S, [ttserve, "stop", "diffusion-planner"], step_id, attempt, "ttserve_stop_planner")
            rec["calls"].append(call2)
            text = text + "\n" + text2
            fell_back = True
        state_after = lib.read_state(cfg_t.state_file) or {}
        judged = judge_stop(ctx, lib.OWNER_PLANNER_CONTAINER, state_after, stop_text_of(ctx, state_after, text))
        judged["fallback"] = fell_back
        rec["planner"] = judged
        d_td = save_serve_files(ctx, S, cfg_t, state_after, "after_stop", stop=True)
        rec["stop"] = stop_summary(S, judged, call, d_td)
        if judged["clean"] is False or judged["mesh_reset"]:
            S.update(planner_stop_unclean=True)
            S.deviation("the take-down stop of the owner's planner server was NOT clean (tt-model forced the stop and reset the mesh): an event, not scored; "
                        "stop log: serve/%s/stop.log" % os.path.basename(S.serve_dir(cfg_t.container, state_after.get("t_spawn") or "unknown")))
            S.event("note", text="planner stop unclean", container=lib.OWNER_PLANNER_CONTAINER)
        if judged["verdict"] == "may_hold":
            rec["reasons"]["planner"] = "a server may still hold the chip: %s" % ("container still running" if judged["container_running"] else
                                                                                   "; ".join(judged["hard_failures"]) or "state unknown")
            S.write_step(rec)
            raise Exit(lib.EXIT_SERVER_MAY_HOLD, "the planner server may still hold the chip (%s): the planner is NOT restarted. By hand, after "
                       "`source scripts/env.sh`: %s stop diffusion-planner" % (rec["reasons"]["planner"], os.path.join(ctx.repo, "scripts", "tt", "ttserve.sh")),
                       restore=False)
        if judged["phase"] != "exited" or judged["t_exit"] is None:
            S.deviation("planner stop: the state file has phase '%s' and t_exit %s after the stop (expected exited with a t_exit)" % (judged["phase"], judged["t_exit"]))
        if call["rc"] != 0 and not fell_back:
            S.deviation("`down diffusion-planner --include-foreign` exited %s although the container is gone and no check says the chip is in use" % call["rc"])
    else:
        S.log("the owner's planner server is not running: nothing to stop there", tag=PROG)
        rec["planner"] = {"was_running": False}
    # ---- (c) verify the chip is free
    srv = running_tt_model(ctx)
    ok_h, err_h = health_of(cfg_t.host_url, 3.0)
    if srv or ok_h:
        rec["reasons"]["verify"] = "a tt-model container (%s) or a /health answer remains" % (" ".join(srv or []) or "none")
        S.write_step(rec)
        raise Exit(lib.EXIT_SERVER_MAY_HOLD, "after the take-down a server still answers or a tt-model container exists (%s): the planner is NOT restarted"
                   % (" ".join(srv or []) or "/health answers"), restore=False)
    hold_create(ctx, S)
    t0 = lib.now()
    S.update(t_exclusive_start=t0)
    rec["status"] = "ok"
    rec["t_exclusive_start"] = t0
    S.write_step(rec)
    S.log("take-down done: no tt-model container, port closed (%s), exclusive chip use begins now" % err_h, tag=PROG)
    return rec


def owner_viz_absent(S):
    """True when the viz container was not running at session-begin (so there is no consumer to stop first)."""
    return lib.VIZ_CONTAINER not in ((S.read().get("owner_start") or {}).get("containers") or [])


def verb_takedown(ctx, a):
    ctx.setup_mode()
    ctx.need_chip("takedown")
    S = open_session(ctx, must_exist=not ctx.dry)
    if S.exists():
        bind_session_mode(ctx, S)
    if ctx.dry:
        ctx.emit("%s takedown --dry-run: would run, in order:" % PROG)
        ctx.emit("  docker stop -t 30 %s     (only if it is running)" % lib.VIZ_CONTAINER)
        ctx.emit("  %s     (no timeout, nothing forced; a hung server needs about 2 min 46 s)" % lib.shell_line(ctx.cli_argv("down", "diffusion-planner", "--include-foreign")))
        ctx.emit("  then verify no tt-model-* container and a closed port, create HOLD_HEAVY when absent")
        ctx.nxt(ctx.cmd("takedown"))
        return lib.EXIT_OK
    ctx.install_signals()
    try:
        takedown_step(ctx, S, a)
    except Exit as exc:
        if exc.code == lib.EXIT_SERVER_MAY_HOLD:
            ctx.err_line("%s: %s" % (PROG, exc.message))
            ctx.emit("OWNER STACK DOWN: the planner server may still hold the chip. %s" % exc.message)
            return exc.code
        raise
    ctx.emit("")
    ctx.emit("OWNER STACK DOWN: run `%s` when done (it restores RViz and the planner server)" % ctx.cmd("session-end"))
    ctx.nxt(ctx.cmd("warm"))
    return lib.EXIT_OK


# ----------------------------------------------------------------------------------------------- gates
def load_gate(ctx, S, where):
    """Wait up to load_wait_s for the 1-minute load to fall below load_max, then go on flagged: after the owner's stack is
    down nothing is aborted for load. Returns {load1_at_start, waited_s, load_high}."""
    plan = ctx.load_plan()
    cfg = settings_of(S)
    mx = float(cfg.get("load_max", plan["load"]["max1"]))
    wait = float(cfg.get("load_wait_s", plan["load"]["wait_s"]))
    poll = float(plan["load"]["poll_s"])
    t0 = lib.now()
    load = ctx.load1()
    if load is not None and load >= mx:
        S.log("load gate (%s): 1-minute load %.2f >= %.1f: waiting up to %d s" % (where, load, mx, int(wait)), tag=PROG)
    next_poll = lib.now() + poll
    while load is not None and load >= mx and (lib.now() - t0) < wait:
        ctx.raise_if_interrupted()
        time.sleep(1.0)
        if lib.now() >= next_poll:
            load = ctx.load1()
            next_poll = lib.now() + poll
    load = ctx.load1()
    high = load is not None and load >= mx
    if high:
        S.log("load gate (%s): the load is still %.2f after %d s: going on, the cell is flagged load_high" % (where, load, int(lib.now() - t0)), tag=PROG)
    return {"load1_at_start": load, "waited_s": round(lib.now() - t0, 1), "load_high": high, "psi_cpu_avg10": lib.psi_cpu_avg10()}


def load_for_step(ctx, S, rec, step_id, gate=True):
    """The load gate of one step; a signal during the wait leaves an `interrupted` record (nothing was started)."""
    try:
        return load_gate(ctx, S, step_id) if gate else {"load1_at_start": ctx.load1(), "load_high": False}
    except Interrupted:
        rec["status"] = "interrupted"
        rec["reasons"]["failure"] = "signal during the load gate: nothing was started"
        S.write_step(rec)
        raise


def chain_gate(ctx, S, where, allow_drift=False):
    """Drift of the pinned files since session-begin. Returns the list of drifted paths ([] = clean)."""
    data = S.read()
    before = (data.get("chain_pins") or {}).get("before") or {}
    after = lib.chain_hash(ctx.load_plan(), ctx.repo)
    drift = lib.chain_drift(before, after)
    if drift:
        S.event("note", text="chain drift at %s" % where, paths=drift[:20])
    return drift


def hold_gate(ctx, S):
    """(ok, text): the exclusive-use hold limit (--max-hold-min) stops NEW steps."""
    limit = float(settings_of(S).get("max_hold_min") or ctx.load_plan()["hold"]["max_min"])
    el = hold_elapsed_min(ctx, S)
    return el < limit, "exclusive chip use %.1f min, limit %.0f min" % (el, limit)


# ----------------------------------------------------------------------------------------------- server helpers
def incumbent_of(ctx):
    """(module, spec, target) of the single running tt-model-* container, None when none runs; raises Exit on a surprise."""
    running = running_tt_model(ctx)
    if running is None:
        raise Exit(lib.EXIT_STEP_FAILED, "docker cannot tell which servers run")
    if not running:
        return None
    if len(running) > 1:
        raise Exit(lib.EXIT_STEP_FAILED, "more than one tt-model-* container runs (%s): one chip, one server" % " ".join(running))
    table = ctx.container_table()
    if running[0] not in table:
        raise Exit(lib.EXIT_STEP_FAILED, "%s is running but is not a container of this rehearsal: not touching it" % running[0])
    module, spec = table[running[0]]
    return module, spec, ctx.target(spec)


def boot_failure_text(ctx, target, console_text):
    """Console text plus the holder log of the state file and the container log: where 'could only pin N of M pages' appears."""
    st = lib.read_state(target.state_file) or {}
    text = console_text or ""
    for key in ("log",):
        p = st.get(key)
        if p and os.path.isfile(p):
            text += "\n" + (read_text(p, 2 << 20) or "")
    return text


def first_boot_after_takedown(S):
    for rec in S.read_steps():
        if rec.get("kind") in ("swap", "entry", "warm") and rec.get("status") in lib.COMPLETED_STATUSES and not rec.get("skipped"):
            return False
    return True


def maybe_chip_unusable(ctx, S, rc, text, target):
    """BOOT-FAILURE EXIT: the first start after an unclean take-down stop failed (rc 3 or 4, or 'could only pin N of M pages'):
    exit 7, no retry loop on a possibly wedged chip."""
    if not first_boot_after_takedown(S):
        return
    body = boot_failure_text(ctx, target, text)
    pin = re.search(r"could only pin \d+ of \d+", body)
    unclean = flags_of(S).get("planner_stop_unclean")
    prior = bool(((S.read_or_none() or {}).get("mesh_prior") or {}).get("dirty"))
    # prior: the stop logs said 'mesh still dirty' BEFORE this session (acknowledged at session-begin): ANY failed first boot is exit 7,
    # never a second try on a chip that "will wedge at device open"
    if (pin or (unclean and rc in (3, 4)) or prior) and rc != 0:
        raise Exit(lib.EXIT_CHIP_UNUSABLE, "the first server start after the take-down failed (exit %s%s%s): the chip may be unusable; %s"
                   % (rc, ", '%s'" % pin.group(0) if pin else "", ", the mesh was already dirty before this session" if prior else "", HW_NOTE_REBOOT))


def server_snapshot(ctx, S, target, state):
    """After a start: GET /info once, docker inspect of the server (devices), the state file copy. Returns facts for the record."""
    d = save_serve_files(ctx, S, target, state, "after_start")
    facts = {"dir": rel(S, d) if d else None, "inspect": None, "info": None}
    info = lib.docker_inspect(target.container, ctx.env, ctx.fake)
    if info is not None and d:
        summary = lib.inspect_summary(info)
        facts["inspect"] = summary
        lib.write_json_atomic(os.path.join(d, "inspect.json"), summary)
    status, data, err = lib.http_get_json(target.host_url + "/info", 3.0)
    if isinstance(data, dict) and d:
        lib.write_json_atomic(os.path.join(d, "info.json"), data)
        facts["info"] = {"model": data.get("model"), "boot_ms": data.get("boot_ms"), "warmup_ms": data.get("warmup_ms")}
    return facts, d


def smoke_facts(ctx, S, target, d, t0_smoke):
    """bench.json and smoke.txt of the ttserve smoke call: copied into the serve dir; the p50 round trip of its N timed requests
    (N = warm_requests of the model in config/autoware_tt.ini, default 1)."""
    run_dir = os.path.join(lib.ttaw_home(ctx.env), "run", "ttserve")
    out = {"n": None, "rtt_ms_p50": None, "bench": None}
    why = None
    bench = os.path.join(run_dir, target.container + ".bench.json")
    if os.path.isfile(bench):
        if os.stat(bench).st_mtime < t0_smoke - 2:
            why = "bench.json is older than this smoke call"
        data = lib.read_json(bench) or {}
        out["n"] = data.get("n")
        rtt = data.get("rtt_ms") or {}
        out["rtt_ms_p50"] = rtt.get("p50") if isinstance(rtt, dict) else None
        if d:
            copy_file(bench, os.path.join(d, "bench.json"))
            out["bench"] = rel(S, os.path.join(d, "bench.json"))
    else:
        why = "no bench.json at %s" % bench
    if d:
        copy_file(os.path.join(run_dir, target.container + ".smoke.txt"), os.path.join(d, "smoke.txt"))
    return out, why


def swap_record_base(ctx, step_id, attempt, kind, to_module, cycle, via, inc):
    to_spec = ctx.module_spec(to_module)
    to_t = ctx.target(to_spec)
    rec = {"kind": kind, "step_id": step_id, "attempt": attempt, "status": "infra_failed", "fake": ctx.fake, "cycle": cycle, "module": to_module,
           "via": via, "from": None, "to": {"module": to_module, "spec": to_spec, "container": to_t.container}, "calls": [],
           "poller": None, "state_old": None, "state_new": None, "stop": None, "smoke": None, "segments": {}, "cross_checks": {},
           "load": {}, "quality": {"lock_waited": False, "unclean_stop": False, "cache_not_warm": False, "loaded": False, "late_ready": False, "notes": []},
           "reasons": {}}
    if inc:
        rec["from"] = {"module": inc[0], "spec": inc[1], "container": inc[2].container}
    return rec


def stop_summary(S, judged, call, d):
    """The `stop` object of a swap / stop record: what the report's R5 and R5b read."""
    log = os.path.join(d, "stop.log") if d else None
    after = judged.get("tt_model_containers_after")
    return {"clean": judged["clean"], "tt_model_stop_s": judged["tt_model_stop_s"], "total_stop_s": judged["total_stop_s"],
            "log": rel(S, log) if log and os.path.isfile(log) else None, "rc": call["rc"] if call else None,
            "tt_model_containers_after": after, "docker_no_tt_model": (after == []) if after is not None else None,
            "mesh_reset": bool(judged.get("mesh_reset")),
            "verified": {"container_gone": judged["container_exists"] is False or judged["container_running"] is False,
                         "phase": judged["phase"], "t_exit": judged["t_exit"], "fail_lines": judged["fail_lines"]}}


def record_stop(ctx, S, rec, old_t, text, call, old_state_fallback=None):
    """Read the old server's state after its stop, copy the state and the stop log, judge the stop, fill rec['stop'], rec['state_old'] and
    the unclean flag. Returns (judged, state_old, serve dir)."""
    state_old = lib.read_state(old_t.state_file) or {}
    d = save_serve_files(ctx, S, old_t, state_old if state_old else old_state_fallback, "after_stop", stop=True)
    judged = judge_stop(ctx, old_t.container, state_old, stop_text_of(ctx, state_old, text))
    rec["stop"] = stop_summary(S, judged, call, d)
    rec["state_old"] = {"file": rel(S, os.path.join(d, "after_stop.state")) if d else None, "phase": judged["phase"],
                        "t_exit": judged["t_exit"], "exit_code": judged["exit_code"]}
    rec["quality"]["unclean_stop"] = judged["clean"] is False or bool(judged["mesh_reset"])
    return judged, state_old, d


def record_profiles(entry):
    """The profiles the warm record of a cache-check entry lists, sorted (empty when there is no record)."""
    profs = ((entry or {}).get("record") or {}).get("profiles")
    return sorted(profs) if isinstance(profs, dict) else []


def warm_for_profile(entry, profile):
    """True when `profile` of a model can start on a warm JIT cache by the cache-check entry: the verdict is WARM, or it is PARTIAL (the only
    thing missing is a warm profile without a boot record) and the record lists `profile` itself. The plan serves ONE profile per module
    (centerpoint base, bevformer accurate; tiny and fast are never served by the cycles), so a PARTIAL that misses only never-served profiles
    is warm for the plan. COLD, UNRECORDED, STALE and an entry without a verdict are not warm."""
    verdict = (entry or {}).get("verdict")
    return verdict == "WARM" or (verdict == "PARTIAL" and profile in record_profiles(entry))


def served_profile(ctx, module):
    """The profile the plan serves for a module key or the side step ('base' for centerpoint:base, 'fast' for the side swap), or None."""
    try:
        return ctx.target(ctx.module_spec(module)).profile
    except Exit:
        return None


def cache_not_warm(S, module):
    """True when the profile this module's cells serve had no warm JIT cache after the warm step. The warm step judges it once, per served
    profile, into warm_summary.json ('served'); without that judgement (the warm step did not run) nothing is flagged."""
    data = lib.read_json(S.path("warm_summary.json")) or {}
    entry = (data.get("served") or {}).get(module)
    return isinstance(entry, dict) and entry.get("warm") is False


def run_swap(ctx, S, step_id, attempt, to_module, cycle, via, gate_load=True):
    """One swap or entry. Writes exactly one step record (attempt `attempt`) and returns it. The stepwise path is three timed
    calls (down <from>; up <to> --no-request; up <to>); via switch is one call (`switch <to> --yes`)."""
    plan = ctx.load_plan()
    to_spec = ctx.module_spec(to_module)
    to_t = ctx.target(to_spec)
    try:
        inc = incumbent_of(ctx)
    except Exit as exc:
        rec = swap_record_base(ctx, step_id, attempt, "swap", to_module, cycle, via, None)
        rec["reasons"]["failure"] = exc.message
        S.write_step(rec)
        return rec
    if inc and inc[2].container == to_t.container and not S.attempts(step_id):
        raise Refused("%s is already up: nothing to swap (run `run-node` for it)" % to_t.container)
    # (a retry after a failed attempt may find the target itself running, for example a start that was READY but not attached: it is
    # stopped and started again like any incumbent)
    if via == "switch" and not inc:
        via = "steps"
    kind = "swap" if inc else "entry"
    rec = swap_record_base(ctx, step_id, attempt, kind, to_module, cycle, via, inc)
    if not inc:
        rec["reasons"].update({"server_stop_s": "no incumbent", "chip_release_s": "no incumbent", "tt_model_stop_s": "no incumbent",
                               "total_stop_s": "no incumbent"})
    notes = rec["quality"]["notes"]
    rec["load"] = load_for_step(ctx, S, rec, step_id, gate_load)
    rec["quality"]["loaded"] = bool(rec["load"].get("load_high"))
    rec["quality"]["cache_not_warm"] = cache_not_warm(S, to_module)
    if first_boot_after_takedown(S):
        session_set(S, load1_session_start=rec["load"].get("load1_at_start"))
    ctx.raise_if_interrupted()
    calls = {"down": None, "up_start": None, "up_smoke": None, "switch": None}
    stop_parsed, state_old, old_dir = None, None, None
    swap_limit = plan["timeouts_s"]["swap_call"]

    def fail(reason, status="infra_failed"):
        rec["status"] = status
        rec["reasons"]["failure"] = reason
        rec["load"]["load1_at_end"] = ctx.load1()
        S.log("%s %s: %s" % (step_id, status, reason), tag=PROG)
        S.write_step(rec)
        return rec

    def interrupted_check():
        if ctx.interrupted is not None:
            rec["status"] = "interrupted"
            rec["reasons"]["failure"] = "signal %d after the current call" % ctx.interrupted
            S.write_step(rec)
            raise Interrupted(ctx.interrupted)

    # ---- the stop of the incumbent (stepwise)
    old_t = inc[2] if inc else None
    old_state0 = lib.read_state(old_t.state_file) if old_t else None
    if inc and via == "steps":
        S.log("%s: stopping %s (down %s)" % (step_id, inc[2].container, inc[1]), tag=PROG)
        with watched(ctx, S, "%s down" % step_id, swap_limit):
            call, text, _i = run_call(ctx, S, ctx.cli_argv("down", inc[1]), step_id, attempt, "down")
        rec["calls"].append(call)
        calls["down"] = call
        interrupted_check()
        judged, state_old, old_dir = record_stop(ctx, S, rec, old_t, text, call, old_state0)
        stop_parsed = judged
        if judged["verdict"] == "may_hold":
            return fail("the stop of %s was not verified (%s): a server may still hold the chip"
                        % (old_t.container, "container still running" if judged["container_running"] else "; ".join(judged["hard_failures"]) or "state unknown"))
        if call["rc"] != 0:
            notes.append("`down` exited %s although the container is gone and no check says the chip is in use" % call["rc"])
        if judged["phase"] != "exited" or judged["t_exit"] is None:
            notes.append("the state file has phase '%s', t_exit %s after the stop" % (judged["phase"], judged["t_exit"]))
        if judged["fail_lines"]:
            notes.append("stop log [FAIL] lines: %s" % "; ".join("%s %s" % tuple(x) for x in judged["fail_lines"]))
    if not inc:
        old_dir = None
    # ---- the start
    answers, _err = health_of(to_t.host_url, 2.0)
    poller = lib.HealthPoller(to_t.host_url, 0.5, require_fail_first=bool(answers or (inc and via == "switch")))
    poller.start()
    up_text = ""
    try:
        if via == "switch":
            S.log("%s: switch %s --yes (stops %s, starts %s, ttserve smoke -n <warm_requests of the ini> inside)" % (step_id, to_spec, inc[2].container, to_t.container), tag=PROG)
            with watched(ctx, S, "%s switch" % step_id, swap_limit):
                call, up_text, _i = run_call(ctx, S, ctx.cli_argv("switch", to_spec, "--yes"), step_id, attempt, "switch")
            rec["calls"].append(call)
            calls["switch"] = call
            start_call = call
        else:
            S.log("%s: starting %s (up %s --no-request)" % (step_id, to_t.container, to_spec), tag=PROG)
            with watched(ctx, S, "%s up --no-request" % step_id, swap_limit):
                call, up_text, _i = run_call(ctx, S, ctx.cli_argv("up", to_spec, "--no-request"), step_id, attempt, "up_start")
            rec["calls"].append(call)
            calls["up_start"] = call
            start_call = call
        if start_call["rc"] != 0:
            state = lib.read_state(to_t.state_file) or {}
            # What the real `ttserve.sh start --wait N` leaves behind when its wait ends (scripts/tt/ttserve.sh lines 35-37 and 592-620):
            #   phase serving (or ready, /health not ok yet)  the boot outlives the wait and continues under the lock: this branch polls it
            #                                                 (late_ready). Normal for a boot longer than boot_timeout_s.
            #   phase waiting_lock or preflight               the holder was still QUEUED: ttserve CANCELS it (SIGTERM), the state ends in
            #                                                 phase aborted, nothing was started and the chip was never opened. That is not
            #                                                 this branch: it is an infrastructure failure of the attempt (below).
            # A waiting_lock or preflight phase can still be read here only in a race (the cancel did not finish within its 60 s and the holder
            # went past the lock); polling then is right as well: no second start, nothing stopped.
            if start_call["rc"] == CLI_EXIT_BOOT and state.get("phase") in ("waiting_lock", "preflight", "serving") and via != "switch":
                S.log("%s: the start call gave up waiting while the holder is in phase %s (a boot that outlives the wait continues under the lock): "
                      "NO second start, nothing is stopped; polling every 5 s for up to %d s"
                      % (step_id, state.get("phase"), plan["timeouts_s"]["lock_pending_cap_s"]), tag=PROG)
                cap = float(plan["timeouts_s"]["lock_pending_cap_s"])
                t_poll = lib.now()
                outcome = None
                while lib.now() - t_poll < cap:
                    if ctx.interrupted is not None:
                        rec["status"] = "interrupted"
                        rec["reasons"]["failure"] = "signal %d while the queued start was polled (no second start, nothing stopped)" % ctx.interrupted
                        S.write_step(rec)
                        raise Interrupted(ctx.interrupted)
                    state = lib.read_state(to_t.state_file) or {}
                    ph = state.get("phase")
                    ok_h, _e = health_of(to_t.host_url, 2.0)
                    if ph == "ready" and ok_h:
                        outcome = "ready"
                        break
                    if ph in ("failed", "boot_timeout", "aborted", "exited"):
                        outcome = "failed"
                        break
                    time.sleep(5.0)
                if outcome == "ready":
                    rec["quality"]["late_ready"] = True
                    poller.wait(15.0)
                    notes.append("the start call gave up waiting while the boot was still running; READY came later (late_ready)")
                elif outcome == "failed":
                    return fail("the start that outlived its wait ended in phase %s: %s" % (state.get("phase"), state.get("message") or "no message"))
                else:
                    rec["status"] = "pending_lock"
                    rec["reasons"]["failure"] = "still %s after %d s" % (state.get("phase"), int(cap))
                    S.write_step(rec)
                    raise Exit(lib.EXIT_TWO_INFRA, "the start of %s is still queued after %d s (phase %s). NO second start was made and nothing was stopped. "
                               "By hand: `%s down %s` (cancels or stops it gracefully)" % (to_t.container, int(cap), state.get("phase"),
                                                                                       os.path.join(ctx.repo, "bin", "autoware-tt"), to_spec))
            else:
                try:
                    maybe_chip_unusable(ctx, S, start_call["rc"], up_text, to_t)
                except Exit as exc:
                    rec["reasons"]["failure"] = exc.message
                    rec["load"]["load1_at_end"] = ctx.load1()
                    S.write_step(rec)
                    raise
                if start_call["rc"] == CLI_EXIT_BOOT and "network attach failed" in up_text:
                    rec["reasons"]["attach"] = "READY but the docker network attach failed: `docker network connect %s %s` by hand" % (ctx.cfg().host["network"], to_t.container)
                if start_call["rc"] == CLI_EXIT_BOOT and state.get("phase") == "aborted" and "CANCELLING the queued start" in up_text:
                    # the chip lock stayed busy for the whole wait (boot_timeout_s): ttserve cancelled the queued holder, nothing was started
                    rec["reasons"]["lock_busy"] = ("the chip lock was held by another process for the whole wait of the start call; ttserve cancelled the queued start "
                                                   "(phase aborted): nothing was started and the chip was never opened")
                    rec["reasons"]["ttserve"] = failure_summary(up_text)
                    return fail(rec["reasons"]["lock_busy"])
                return fail("%s exited %s: %s" % ("switch" if via == "switch" else "up --no-request", start_call["rc"], failure_summary(up_text)))
        interrupted_check()
        poller.wait(12.0)
    finally:
        poller.stop()
    pres = poller.result()
    rec["poller"] = pres
    if via == "switch" and inc:
        judged_sw, state_old, old_dir = record_stop(ctx, S, rec, old_t, up_text, calls["switch"], old_state0)
        stop_parsed = judged_sw
        if judged_sw["verdict"] == "may_hold":
            notes.append("after the switch the old server %s is still listed by docker" % old_t.container)
    state_new = lib.read_state(to_t.state_file) or {}
    facts, new_dir = server_snapshot(ctx, S, to_t, state_new)
    if facts.get("info"):
        pres["info"] = facts["info"] if not (pres.get("info") or {}).get("model") else pres["info"]
    rec["state_new"] = {"file": rel(S, os.path.join(new_dir, "after_start.state")) if new_dir else None,
                        "phase": state_new.get("phase"),
                        "t_spawn": lib.state_float(state_new, "t_spawn"), "t_lock": lib.state_float(state_new, "t_lock"),
                        "t_serve_start": lib.state_float(state_new, "t_serve_start"), "t_serve_end": lib.state_float(state_new, "t_serve_end"),
                        "t_container_started": lib.state_float(state_new, "t_container_started"),
                        "t_startup_complete": lib.state_float(state_new, "t_startup_complete"),
                        "jit_bytes_at_start_call": state_int(state_new, "jit_bytes_at_start_call"), "jit_bytes_ready": state_int(state_new, "jit_bytes_ready"),
                        "loadavg_at_start": state_new.get("loadavg_at_start")}
    first_call_t0 = (calls["down"] or calls["switch"] or calls["up_start"])["t0"]
    t_spawn = rec["state_new"]["t_spawn"]
    if t_spawn is None or t_spawn < first_call_t0 - 2:
        notes.append("the state file's t_spawn is not from this start (stale file?)")
    if facts.get("inspect"):
        ins = facts["inspect"]
        rec["server_inspect"] = {"devices": ins.get("devices"), "device_requests": ins.get("device_requests"), "tt_devices": ins.get("tt_devices"),
                                 "nvidia_devices": ins.get("nvidia_devices")}
    if pres.get("t_health_ok") is None:
        notes.append("the health poller never saw /health ok")
    model = ((pres.get("info") or {}).get("model") or "")
    if model and to_t.package not in model and not ctx.fake:
        notes.append("/info says model %s, expected %s" % (model, to_t.package))
    # ---- the first request (stepwise only)
    if via == "steps":
        t_smoke0 = lib.now()
        S.log("%s: first request (up %s on the running server = ttserve smoke -n <warm_requests of the ini>)" % (step_id, to_spec), tag=PROG)
        with watched(ctx, S, "%s smoke" % step_id, swap_limit):
            call, smoke_text, _i = run_call(ctx, S, ctx.cli_argv("up", to_spec), step_id, attempt, "up_smoke")
        rec["calls"].append(call)
        calls["up_smoke"] = call
        interrupted_check()
        sm, why = smoke_facts(ctx, S, to_t, new_dir, t_smoke0)
        rec["smoke"] = sm
        if why:
            rec["reasons"]["smoke"] = why
        if call["rc"] != 0:
            return fail("the smoke request failed (`up %s` exited %s); the server %s was left running" % (to_spec, call["rc"], to_t.container))
    else:
        rec["smoke"] = {"n": 1, "rtt_ms_p50": None, "bench": None, "inside_switch": True}
        rec["reasons"]["first_request_s"] = "not separable inside switch"
        sm, why = smoke_facts(ctx, S, to_t, new_dir, calls["switch"]["t0"])
        rec["smoke"] = dict(sm, inside_switch=True)
    # ---- the numbers
    seg, cross, why = lib.swap_segments({k: ({"t0": v["t0"], "t1": v["t1"]} if v else None) for k, v in calls.items()}, pres, state_old, state_new,
                                        stop_parsed and {"tt_model_stop_s": stop_parsed.get("tt_model_stop_s"), "total_stop_s": stop_parsed.get("total_stop_s")})
    rec["segments"] = seg
    rec["cross_checks"] = cross
    for k, v in why.items():
        rec["reasons"].setdefault(k, v)
    if seg.get("lock_wait_s") is not None and seg["lock_wait_s"] > 5.0:
        rec["quality"]["lock_waited"] = True
        notes.append("lock_wait_s %.1f s: the cell leaves the pure-swap statistics (listed, not hidden)" % seg["lock_wait_s"])
    if cross.get("ok") is False:
        notes.append("health_vs_serve_end_s %.1f s is outside +-%.1f s" % (cross["health_vs_serve_end_s"], cross["limit_s"]))
    prev = previous_node_teardown(ctx, S, inc[0] if inc else None)
    seg["node_teardown_prev_s"] = prev[0]
    if prev[0] is None:
        rec["reasons"]["node_teardown_prev_s"] = prev[1]
    rec["load"]["load1_at_end"] = ctx.load1()
    rec["load"]["load_high"] = bool(rec["load"].get("load_high"))
    rec["status"] = "ok"
    S.write_step(rec)
    S.log("%s ok: swap_total_s %s, start_to_health_s %s, first_request_s %s, chip_release_s %s" % (
        step_id, seconds_text(seg.get("swap_total_s")), seconds_text(seg.get("start_to_health_s")), seconds_text(seg.get("first_request_s")),
        seconds_text(seg.get("chip_release_s"))), tag=PROG)
    return rec


def previous_node_teardown(ctx, S, outgoing_module):
    """node_teardown_prev_s: how long the OUTGOING node took from its 'data complete' marker to the script's exit (informational)."""
    if not outgoing_module:
        return None, "no outgoing node (entry)"
    prev = None
    for rec in S.read_steps():
        if rec.get("kind") == "node" and rec.get("module") == outgoing_module and rec.get("status") in lib.COMPLETED_STATUSES:
            prev = rec
    if prev is None:
        return None, "no node run of %s before this swap" % outgoing_module
    if "node_teardown_s" in (prev.get("timings") or {}):
        return prev["timings"]["node_teardown_s"], None if prev["timings"]["node_teardown_s"] is not None else (prev.get("reasons") or {}).get("node_teardown_s", "marker not seen")
    return None, "the node record has no teardown figure"


# ----------------------------------------------------------------------------------------------- warm
def cache_check_json(ctx, S, step_id, attempt, name):
    call, text, _i = run_call(ctx, S, ctx.cli_argv("--json", "cache-check", "--no-hash"), step_id, attempt, name)
    data = extract_json(text)
    if not isinstance(data, dict) or not data.get("models"):
        raise Exit(lib.EXIT_STEP_FAILED, "cache-check exited %s and printed no JSON" % call["rc"])
    return dict((m["model"], m) for m in data["models"]), call


def run_warm_one(ctx, S, module, attempt, before):
    plan = ctx.load_plan()
    spec = ctx.module_spec(module)
    t = ctx.target(spec)
    step_id = lib.warm_step_id(module)
    rec = {"kind": "warm", "step_id": step_id, "attempt": attempt, "status": "infra_failed", "fake": ctx.fake, "module": module, "spec": spec,
           "calls": [], "segments": {}, "boot": {}, "skipped": False, "boot_class": "warm_pass", "reasons": {},
           "quality": {"cache_not_warm": False, "loaded": False, "notes": []}, "cache_before": (before or {}).get("verdict")}
    running = running_tt_model(ctx)
    if running:
        rec["reasons"]["failure"] = "warm needs the chip free but %s is running" % " ".join(running)
        S.write_step(rec)
        return rec
    rec["load"] = load_for_step(ctx, S, rec, step_id)
    rec["quality"]["loaded"] = bool(rec["load"].get("load_high"))
    if first_boot_after_takedown(S):
        session_set(S, load1_session_start=rec["load"].get("load1_at_start"))
    t_begin = lib.now()
    retry_cap = 900.0
    n_try = 0
    while True:
        n_try += 1
        name = "warm" if n_try == 1 else "warm_retry%d" % (n_try - 1)
        S.log("%s: warm %s (cache %s)" % (step_id, spec, rec["cache_before"]), tag=PROG)
        with watched(ctx, S, "%s warm" % step_id, plan["timeouts_s"]["swap_call"]):
            call, text, _i = run_call(ctx, S, ctx.cli_argv("warm", spec), step_id, attempt, name)
        rec["calls"].append(call)
        if ctx.interrupted is not None:
            rec["status"] = "interrupted"
            S.write_step(rec)
            raise Interrupted(ctx.interrupted)
        busy = call["rc"] != 0 and "could not take the chip lock" in boot_failure_text(ctx, t, text)
        if busy and lib.now() - t_begin < retry_cap:
            S.log("%s: the chip lock is busy (another user): waiting 60 s, then trying again (up to %d s in all); the lock is never bypassed"
                  % (step_id, int(retry_cap)), tag=PROG)
            rec["quality"]["notes"].append("lock busy: waited and retried (%d)" % n_try)
            for _ in range(60):
                ctx.raise_if_interrupted()
                time.sleep(1.0)
            continue
        break
    state = lib.read_state(t.state_file) or {}
    d = save_serve_files(ctx, S, t, state, "after_stop", stop=True)
    rec["state_file"] = rel(S, os.path.join(d, "after_stop.state")) if d else None
    if call["rc"] != 0:
        try:
            maybe_chip_unusable(ctx, S, call["rc"], text, t)
        except Exit as exc:
            rec["reasons"]["failure"] = exc.message
            S.write_step(rec)
            raise
        rec["reasons"]["failure"] = "warm %s exited %s: %s" % (spec, call["rc"], failure_summary(text))
        S.write_step(rec)
        return rec
    ready = lib.parse_ready_in(text)
    seg = {"ready_s": ready["ready_s"] if ready else None, "pre_spawn_s": None, "lock_wait_s": None, "preflight_s": None, "serve_s": None,
           "container_to_startup_s": None}
    ts, tl, tss = lib.state_float(state, "t_spawn"), lib.state_float(state, "t_lock"), lib.state_float(state, "t_serve_start")
    te, tc, tr = lib.state_float(state, "t_serve_end"), lib.state_float(state, "t_container_started"), lib.state_float(state, "t_startup_complete")
    first_t0 = rec["calls"][-1]["t0"]
    seg["pre_spawn_s"] = fnum(ts - first_t0) if ts is not None else None
    seg["lock_wait_s"] = fnum(tl - ts) if (tl is not None and ts is not None) else None
    seg["preflight_s"] = fnum(tss - tl) if (tss is not None and tl is not None) else None
    seg["serve_s"] = fnum(te - ts) if (te is not None and ts is not None) else None
    seg["container_to_startup_s"] = fnum(tr - tc) if (tr is not None and tc is not None) else None
    rec["segments"] = seg
    if ready is None:
        rec["reasons"]["ready_s"] = "no 'ready in X s' line in the warm output"
    rec["boot"] = {"boot_kind": ready["boot_kind"] if ready else None, "jit_before": ready["jit_before"] if ready else None,
                   "jit_after": ready["jit_after"] if ready else None,
                   "jit_bytes_at_start_call": state_int(state, "jit_bytes_at_start_call"), "jit_bytes_start": state_int(state, "jit_bytes_start"),
                   "jit_bytes_ready": state_int(state, "jit_bytes_ready"), "n_calls": n_try}
    rec["boot_kind"] = rec["boot"]["boot_kind"]
    rec["jit_bytes_at_start_call"] = state_int(state, "jit_bytes_at_start_call")
    rec["status"] = "ok"
    S.write_step(rec)
    S.log("%s ok: ready in %s (%s boot)" % (step_id, seconds_text(seg["ready_s"]), rec["boot"]["boot_kind"]), tag=PROG)
    return rec


def warm_phase(ctx, S, skip=False, retry_infra=True):
    """cache-check, `warm <spec>` for every spec whose served profile is not warm, cache-check again. One record per module (kind warm)."""
    plan = ctx.load_plan()
    todo = [m for m in plan["order"] if not step_done(S, lib.warm_step_id(m))]
    if not todo:
        S.log("warm: every warm step is already recorded", tag=PROG)
        return 0
    first = todo[0]
    pre, _c = cache_check_json(ctx, S, lib.warm_step_id(first), S.next_attempt(lib.warm_step_id(first)), "cache_check_before")
    summary = lib.read_json(S.path("warm_summary.json")) or {"before": {}, "after": {}, "not_warm_after": [], "skipped": bool(skip)}
    summary["before"].update(dict((k, v["verdict"]) for k, v in pre.items()))
    for module in todo:
        step_id = lib.warm_step_id(module)
        model = lib.MODULE_MODEL[module]
        verdict = (pre.get(model) or {}).get("verdict")
        profile = served_profile(ctx, module)
        is_warm = warm_for_profile(pre.get(model), profile)      # for the profile the plan serves, not for every warm_profile of the ini
        attempt = S.next_attempt(step_id)
        if skip or is_warm:
            reason = ("--skip: the warm step was skipped on request" if skip else
                      "cache-check verdict WARM before: no warm boot needed" if verdict == "WARM" else
                      "cache-check verdict %s before, but the profile the plan serves (%s) has its warm record: no warm boot needed" % (verdict, profile))
            if skip and not is_warm:
                S.deviation("--skip: %s is not WARM (%s) and was not warmed: its first measured boot is a cold boot" % (model, verdict), numeric=True)
            S.write_step({"kind": "warm", "step_id": step_id, "attempt": attempt, "status": "ok", "fake": ctx.fake, "module": module,
                          "spec": ctx.module_spec(module), "skipped": True, "skip_reason": reason, "calls": [], "segments": {}, "boot": {},
                          "cache_before": verdict, "quality": {"cache_not_warm": not is_warm, "notes": []}, "reasons": {}})
            S.log("%s skipped: %s" % (step_id, reason), tag=PROG)
            continue
        rec = run_warm_one(ctx, S, module, attempt, pre.get(model))
        if rec["status"] != "ok" and retry_infra:
            S.log("%s failed: %s; trying once more after the state is verified" % (step_id, (rec.get("reasons") or {}).get("failure")), tag=PROG)
            if running_tt_model(ctx):
                raise Exit(lib.EXIT_STEP_FAILED, "a tt-model container is running after a failed warm: not trying again (the restore stops it first)")
            rec = run_warm_one(ctx, S, module, S.next_attempt(step_id), pre.get(model))
        if rec["status"] != "ok":
            raise Exit(lib.EXIT_TWO_INFRA, "%s failed twice: %s" % (step_id, (rec.get("reasons") or {}).get("failure")))
    post, _c2 = cache_check_json(ctx, S, lib.warm_step_id(todo[-1]), max(1, S.next_attempt(lib.warm_step_id(todo[-1])) - 1), "cache_check_after")
    summary["after"].update(dict((k, v["verdict"]) for k, v in post.items()))
    # Judged per profile the plan SERVES: `warm <spec>` boots one profile (centerpoint:base, bevformer:accurate), so the verdict of the whole
    # package stays PARTIAL for ever by design (tiny and fast are never warmed here). The side swap serves bevformer:fast, which is not warmed.
    served = {}
    for module in list(plan["order"]) + [lib.SIDE_MODULE]:
        model = lib.MODULE_MODEL["bevformer" if module == lib.SIDE_MODULE else module]
        profile = served_profile(ctx, module)
        entry = post.get(model) or {}
        served[module] = {"model": model, "profile": profile, "verdict": entry.get("verdict"), "recorded_profiles": record_profiles(entry),
                          "warm": warm_for_profile(entry, profile)}
        if entry.get("verdict") == "PARTIAL":
            served[module]["verdict_reason"] = entry.get("verdict_reason")
    summary["served"] = served
    summary["not_warm_after"] = sorted(set(served[m]["model"] for m in plan["order"] if not served[m]["warm"]))
    lib.write_json_atomic(S.path("warm_summary.json"), summary)
    for module in todo:
        e = served[module]
        if not e["warm"]:
            S.deviation("the JIT cache of %s profile %s is still not warm after the warm step (verdict %s, recorded profiles: %s): its cells carry cache_not_warm"
                        % (e["model"], e["profile"], e["verdict"], " ".join(e["recorded_profiles"]) or "none"), numeric=True)
        elif e["verdict"] != "WARM":
            S.log("warm: %s is %s as a package (%s), but the profile the plan serves (%s) is recorded: no deviation; the other warm profiles are "
                  "never served by the cycles" % (e["model"], e["verdict"], e.get("verdict_reason"), e["profile"]), tag=PROG)
    return 0


def verb_warm(ctx, a):
    ctx.setup_mode()
    ctx.need_chip("warm")
    S = open_session(ctx, must_exist=not ctx.dry)
    if S.exists():
        bind_session_mode(ctx, S)
    plan = ctx.load_plan()
    if ctx.dry:
        ctx.emit("%s warm --dry-run: would run cache-check, then one `warm <spec>` per spec whose served profile is not warm, then cache-check again:" % PROG)
        for m in plan["order"]:
            ctx.emit("  %s" % lib.shell_line(ctx.cli_argv("warm", ctx.module_spec(m))))
        ctx.nxt(ctx.cmd("warm"))
        return lib.EXIT_OK
    refuse_if_unready(ctx, S, need_takedown=True)
    ctx.install_signals()
    warm_phase(ctx, S, skip=a.skip)
    ctx.emit("")
    ctx.nxt(ctx.cmd("drive --resume") + "     (or walk it: `swap planner`, `run-node planner`, ...)")
    return lib.EXIT_OK


def refuse_if_unready(ctx, S, need_takedown=True):
    """The common refusals before a chip verb changes anything: chain drift, no active take-down, docker not usable."""
    drift = chain_gate(ctx, S, "verb start")
    if drift and not settings_of(S).get("allow_drift"):
        raise Refused("chain drift since session-begin (%s): the pinned scripts changed; nothing was changed. Revert them, or begin a new session"
                      % ", ".join(drift[:5]))
    if need_takedown and not takedown_active(S):
        raise Refused("the owner's stack is not taken down (no take-down yet, or it was restored): run `%s` first (nothing was changed)" % ctx.cmd("takedown"))
    docker = lib.docker_real(ctx.env, ctx.fake)
    if not docker["ok"]:
        raise Refused("docker is not usable: %s" % docker["problem"])


# ----------------------------------------------------------------------------------------------- node containers
def cleanup_node_containers(ctx, S, step_id, attempt, names, reason):
    """Remove leftover node containers of an interrupted run: only the plan's own names, only when created during this session,
    docker stop -t 30 then docker rm, never -f. Returns [(name, action text)]."""
    actions = []
    created0 = parse_utc(S.read().get("created_utc"))
    for name in names:
        if name not in lib.NODE_CONTAINER_NAMES:
            continue
        info = lib.docker_inspect(name, ctx.env, ctx.fake)
        if info is None:
            continue
        created = parse_utc(info.get("Created"))
        if created is None or created0 is None or created < created0 - 1:
            actions.append((name, "exists from before this session: left alone"))
            S.log("node container %s exists from before this session: not touched (%s)" % (name, reason), tag=PROG)
            continue
        if (info.get("State") or {}).get("Running"):
            S.log("removing the leftover node container %s (%s): docker stop -t 30" % (name, reason), tag=PROG)
            call, _t, _i = run_call(ctx, S, ["docker", "stop", "-t", "30", name], step_id, attempt, "docker_stop_node")
        call, _t, _i = run_call(ctx, S, ["docker", "rm", name], step_id, attempt, "docker_rm_node")
        actions.append((name, "stopped and removed (rm rc %s)" % call["rc"]))
    return actions


class NodeWatcher(threading.Thread):
    """While a node run is going: docker inspect of the node container every 0.5 s (devices, DeviceRequests, CUDA_VISIBLE_DEVICES of
    the LIVE container) and nvidia-smi compute apps plus the container's host pids at the start, every 20 s and at the end."""

    def __init__(self, ctx, container):
        threading.Thread.__init__(self, name="ttaw-p5-node-watcher")
        self.daemon = True
        self.ctx = ctx
        self.container = container
        self.stop_evt = threading.Event()
        self.n_polls = 0
        self.n_running = 0
        self.first_seen = None
        self.device_requests = []
        self.devices = set()
        self.nvidia_devices = set()
        self.cuda_values = []
        self.image = None
        self.smi = []
        self.pids = set()
        self.next_smi = None
        self.lock = threading.Lock()

    def sample(self, label):
        rc, rows, text = lib.nvidia_compute_apps(self.ctx.env)
        rc_top, top = lib.docker_top(self.container, self.ctx.env, self.ctx.fake)
        pids = lib.parse_top_pids(top) if rc_top == 0 else []
        with self.lock:
            self.pids.update(pids)
            self.smi.append({"t": lib.now(), "label": label, "rc": rc, "rows": rows, "container_pids": pids,
                             "note": None if rc == 0 else (text or "")[:120]})

    def run(self):
        while not self.stop_evt.is_set():
            info = lib.docker_inspect(self.container, self.ctx.env, self.ctx.fake)
            self.n_polls += 1
            if info is not None:
                s = lib.inspect_summary(info)
                if s["running"]:
                    with self.lock:
                        self.n_running += 1
                        if self.first_seen is None:
                            self.first_seen = lib.now()
                            self.image = s.get("image")
                        for dr in s["device_requests"]:
                            if dr not in self.device_requests:
                                self.device_requests.append(dr)
                        self.devices.update(d for d in s["devices"] if d)
                        self.nvidia_devices.update(s["nvidia_devices"])
                        if s["cuda_visible_devices"] not in self.cuda_values:
                            self.cuda_values.append(s["cuda_visible_devices"])
                    if self.next_smi is None:
                        self.sample("start")
                        self.next_smi = lib.now() + 20.0
                    elif lib.now() >= self.next_smi:
                        self.sample("mid")
                        self.next_smi = lib.now() + 20.0
            self.stop_evt.wait(0.5)

    def finish(self):
        self.stop_evt.set()
        self.join(30.0)
        if self.n_running:
            self.sample("end")
        else:
            lib_rc, rows, text = lib.nvidia_compute_apps(self.ctx.env)
            with self.lock:
                self.smi.append({"t": lib.now(), "label": "end", "rc": lib_rc, "rows": rows, "container_pids": [],
                                 "note": "the node container was never seen running"})

    def capture(self):
        with self.lock:
            cuda = self.cuda_values[0] if self.cuda_values else None
            return {"captured": self.n_running > 0, "name": self.container, "n_polls": self.n_polls, "n_samples": self.n_running,
                    "first_seen": self.first_seen, "device_requests": list(self.device_requests), "devices": sorted(self.devices),
                    "nvidia_devices": sorted(self.nvidia_devices), "cuda_visible_devices": cuda, "cuda_values": list(self.cuda_values),
                    "image": self.image}

    def smi_samples(self):
        with self.lock:
            return [dict(s) for s in self.smi]

    def container_pids(self):
        with self.lock:
            return sorted(self.pids)


# ----------------------------------------------------------------------------------------------- the node run
def node_label(module, cycle):
    return "side-bevformer-fast" if module == lib.SIDE_MODULE else "c%d-%s" % (cycle, module)


def run_node(ctx, S, step_id, attempt, module, cycle, gate_load=False):
    """One node run on the running server (GPU hidden). Writes exactly one step record and returns it. There is no load gate in front of
    it (the node starts right after its swap; the 1-minute load is only recorded: load_high is flagged, never waited for)."""
    plan = ctx.load_plan()
    ex = ctx.extractor()
    side = module == lib.SIDE_MODULE
    key = "bevformer" if side else module
    cp_node = settings_of(S).get("cp_node", "integrated")
    pm = lib.effective_module(plan, key, cp_node if key == "centerpoint" else None)
    mode = pm["node_mode"]
    spec = ctx.module_spec(module)
    st = ctx.target(spec)
    integrated = pm["recipe"]["run_dir_discovery"] == "SIM_LOG_ROOT-one-subdir"
    label = node_label(module, cycle)
    rec = {"kind": "node", "step_id": step_id, "attempt": attempt, "status": "infra_failed", "fake": ctx.fake, "cycle": cycle, "module": module,
           "mode": mode, "argv": None, "env_delta": {}, "container": pm["node_container"], "t_node_cmd": None, "t_node_end": None, "rc": None,
           "run_dir": None, "calls": [], "load": {}, "gpu_hidden": None, "timings": {}, "metrics": {}, "server_access": None,
           "quality": {"loaded": False, "cache_not_warm": cache_not_warm(S, module), "notes": []}, "reasons": {}, "swap_ref": None}
    notes = rec["quality"]["notes"]

    def fail(reason):
        rec["status"] = "infra_failed"
        rec["reasons"]["failure"] = reason
        S.log("%s infra_failed: %s" % (step_id, reason), tag=PROG)
        S.write_step(rec)
        return rec

    swap_id = lib.SIDE_SWAP_STEP if side else lib.swap_step_id(cycle, module)
    swap_rec = S.first_completed(swap_id)
    rec["swap_ref"] = {"step_id": swap_id, "attempt": swap_rec.get("attempt") if swap_rec else None}
    swap_t1 = max((c["t1"] for c in (swap_rec or {}).get("calls") or [] if c.get("t1")), default=None)
    # ---- the server must be the right one and healthy
    running = running_tt_model(ctx)
    if running is None:
        return fail("docker cannot tell which servers run")
    if running != [st.container]:
        return fail("the server %s is not the one running (%s)" % (st.container, " ".join(running) or "none"))
    ok_h, err_h = health_of(st.host_url, 3.0)
    if not ok_h:
        return fail("server /health is not ok before the run (%s)" % err_h)
    ctx.raise_if_interrupted()
    base = S.node_dir(step_id, attempt)
    evidence = base + ".evidence"
    if os.path.exists(base):
        return fail("%s already exists (an earlier attempt's output); a node run never reuses a directory" % base)
    os.makedirs(base)
    os.makedirs(evidence, exist_ok=True)
    cleanup_node_containers(ctx, S, step_id, attempt, [pm["node_container"]], "before the run")
    out = base if integrated else os.path.join(base, "run")
    param = os.path.join(base, "params", "%s.param.yaml" % key)
    url = st.url
    if not integrated:
        got, _c, _t = server_url(ctx, S, step_id, attempt, spec)
        if not got:
            return fail("`autoware_tt.py url %s` failed" % spec)
        url = got
    values = recipe_values(ctx, pm, label, out, url, param)
    # ---- the parameter file (replays of BEVDet and BEVFormer)
    maker = param_maker_argv(ctx, pm, values)
    if maker:
        os.makedirs(os.path.dirname(param), exist_ok=True)
        call, text, _i = run_call(ctx, S, maker, step_id, attempt, "param")
        rec["calls"].append(call)
        if call["rc"] != 0 or not os.path.isfile(param):
            return fail("the parameter maker %s exited %s" % (os.path.basename(maker[3]) if len(maker) > 3 else maker[0], call["rc"]))
    argv = recipe_argv(ctx, pm, values)
    env_delta = recipe_env(ctx, pm, values)
    rec["argv"] = argv
    rec["env_delta"] = env_delta
    timeout = float(plan["timeouts_s"][pm["recipe"]["timeout_key"]])
    rec["load"] = load_for_step(ctx, S, rec, step_id, gate_load)
    mx = float(settings_of(S).get("load_max", plan["load"]["max1"]))
    l0 = rec["load"].get("load1_at_start")
    rec["load"]["load_high"] = bool(rec["load"].get("load_high")) or (l0 is not None and l0 >= mx)
    rec["quality"]["loaded"] = bool(rec["load"].get("load_high"))
    ctx.raise_if_interrupted()
    # ---- the run
    watcher = NodeWatcher(ctx, pm["node_container"])
    watcher.start()
    S.log("%s: node run (%s, %s mode): %s" % (step_id, module, mode, lib.shell_line(argv)), tag=PROG)
    try:
        call, text, info = run_call(ctx, S, argv, step_id, attempt, "node", timeout=timeout, env_extra=env_delta)
    finally:
        watcher.finish()
    rec["calls"].append(call)
    rec["t_node_cmd"], rec["t_node_end"], rec["rc"] = call["t0"], call["t1"], call["rc"]
    rec["load"]["load1_at_end"] = ctx.load1()
    rec["load"]["psi_cpu_avg10"] = lib.psi_cpu_avg10()
    t_cmd, t_end = call["t0"], call["t1"]
    # ---- the server's own access log of this run, captured BEFORE anything stops it
    rc_l, logs = lib.docker_logs(st.container, ctx.env, since="%.3f" % (t_cmd - 3.0), timestamps=True, fake=ctx.fake, timeout=60)
    write_text(os.path.join(evidence, "server_docker_logs.txt"), logs if rc_l == 0 else "docker logs rc %s: %s" % (rc_l, logs))
    # ---- the verdict of the script
    code_map = pm["recipe"]["expected_exit"]
    status, why = None, None
    if info.get("abandoned"):
        status, why = "infra_failed", "the node script did not end %d s after SIGTERM (left running)" % int(lib.TERM_GRACE_S)
    elif info.get("timed_out"):
        status, why = "infra_failed", "the node run exceeded %d s: SIGTERM sent, nothing stronger" % int(timeout)
    elif str(call["rc"]) in code_map:
        status = code_map[str(call["rc"])]
    else:
        status, why = "infra_failed", "the script exited %s (expected %s)" % (call["rc"], "/".join(sorted(code_map)))
    step_dir = base
    try:
        run_dir = ex.find_run_dir(module if not side else "bevformer", step_dir, label, mode)
    except Exception as exc:
        run_dir = None
        notes.append("find_run_dir failed: %s" % exc)
    if run_dir is None and not integrated and os.path.isdir(os.path.join(base, "run")):
        run_dir = os.path.join(base, "run")
    if run_dir is not None:
        rec["run_dir"] = rel(S, run_dir)
    elif status != "infra_failed":
        status, why = "infra_failed", "no run directory was found under %s" % rel(S, base)
    if status == "infra_failed":
        rec["reasons"]["failure"] = why
    # ---- extraction
    ext_module = "bevformer" if side else module
    timings, metrics, reasons = {}, {}, {}
    if run_dir is not None:
        try:
            ext = ex.extract_node(ext_module, mode, run_dir, pm, t_cmd, t_end, text)
            timings = dict(ext.get("timings") or {})
            metrics = dict(ext.get("metrics") or {})
            reasons.update(ext.get("reasons") or {})
            notes.extend(ext.get("notes") or [])
            if status == "ok" and ext.get("script_verdict") == "bad_result":
                status = "bad_result"
                notes.append("the script's own verdict is bad_result although it exited %s" % call["rc"])
        except Exception as exc:
            reasons["extract"] = "the extractor failed: %s: %s" % (type(exc).__name__, exc)
            notes.append(reasons["extract"])
        try:
            sec, src, res, why_r = ex.node_ready(ext_module, mode, run_dir, text, t_cmd, pm)
            timings["node_ready_s"], timings["node_ready_source"], timings["resolution_s"] = sec, src, res
            if why_r:
                reasons["node_ready_s"] = why_r
        except Exception as exc:
            timings.setdefault("node_ready_s", None)
            reasons["node_ready_s"] = "node_ready failed: %s" % exc
        try:
            sec, why_t = ex.node_teardown(ext_module, mode, run_dir, text, t_end, pm)
            timings["node_teardown_s"] = sec
            if why_t:
                reasons["node_teardown_s"] = why_t
        except Exception as exc:
            timings["node_teardown_s"] = None
            reasons["node_teardown_s"] = "node_teardown failed: %s" % exc
    timings["gap_swap_to_node_s"] = fnum(t_cmd - swap_t1) if swap_t1 is not None else None
    if swap_t1 is None:
        reasons["gap_swap_to_node_s"] = "no completed swap record for %s" % swap_id
    bag = pm.get("bag") or {}
    timings["bag_lead_s"] = bag.get("lead_in_s")
    timings["player_delay_s"] = bag.get("player_delay_s")
    for k in ("first_input_wall", "first_output_wall", "first_inference_s", "first_output_after_play_start_s"):
        timings.setdefault(k, None)
    rec["timings"], rec["metrics"] = timings, metrics
    if swap_rec:
        sg = swap_rec.get("segments") or {}
        if sg.get("swap_total_s") is not None and timings.get("node_ready_s") is not None and timings.get("gap_swap_to_node_s") is not None:
            timings["swap_to_node_ready_s"] = fnum(sg["swap_total_s"] + timings["gap_swap_to_node_s"] + timings["node_ready_s"])
    # ---- the server's access log and the GPU evidence
    try:
        rec["server_access"] = ex.server_access(logs if rc_l == 0 else "", t_cmd, t_end)
    except Exception as exc:
        reasons["server_access"] = "server_access failed: %s" % exc
    cur = lib.docker_inspect(st.container, ctx.env, ctx.fake)
    server_inspects = [lib.inspect_summary(cur)] if cur else []
    lib.write_json_atomic(os.path.join(evidence, "gpu_evidence.json"), {"inspect": watcher.capture(), "nvidia_smi": watcher.smi_samples(),
                                                                       "container_pids": watcher.container_pids(), "server_inspects": server_inspects})
    try:
        rec["gpu_hidden"] = ex.gpu_hidden(run_dir, watcher.capture(), watcher.smi_samples(), watcher.container_pids(), server_inspects)
    except Exception as exc:
        rec["gpu_hidden"] = {"verdict": "INCOMPLETE", "error": "%s: %s" % (type(exc).__name__, exc)}
        reasons["gpu_hidden"] = "gpu_hidden failed: %s" % exc
    rec["reasons"].update(reasons)
    # ---- leftovers of the node
    exists, running_n = container_exists(ctx, pm["node_container"])
    if exists:
        cleanup_node_containers(ctx, S, step_id, attempt, [pm["node_container"]], "after the run")
    rec["status"] = status
    S.log("%s %s: rc %s, node_ready_s %s, gpu_hidden %s" % (step_id, status, call["rc"], seconds_text(timings.get("node_ready_s")),
                                                           (rec["gpu_hidden"] or {}).get("verdict")), tag=PROG)
    S.write_step(rec)
    return rec


# ----------------------------------------------------------------------------------------------- manual verbs: swap, run-node
def default_cycle(S, module, part):
    """The first cycle whose step of `module` is not completed yet."""
    plan_cycles = int(settings_of(S).get("cycles") or 1)
    maker = lib.swap_step_id if part == "swap" else lib.node_step_id
    for c in range(1, plan_cycles + 1):
        if not step_done(S, maker(c, module)):
            return c
    return plan_cycles


def step_ids_for(module, cycle, part):
    if module == lib.SIDE_MODULE:
        return lib.SIDE_SWAP_STEP if part == "swap" else lib.SIDE_NODE_STEP
    return lib.swap_step_id(cycle, module) if part == "swap" else lib.node_step_id(cycle, module)


def verb_swap(ctx, a):
    ctx.setup_mode()
    ctx.need_chip("swap")
    S = open_session(ctx, must_exist=not ctx.dry)
    if S.exists():
        bind_session_mode(ctx, S)
    module = a.module
    if module not in SWAP_MODULES:
        raise Usage("MODULE must be one of %s" % " ".join(SWAP_MODULES))
    via = a.via or ("switch" if module == lib.SIDE_MODULE else "steps")
    cycle = None if module == lib.SIDE_MODULE else (a.cycle or default_cycle(S, module, "swap"))
    step_id = step_ids_for(module, cycle, "swap")
    if ctx.dry:
        ctx.emit("%s swap %s --dry-run (%s): would run" % (PROG, module, via))
        for n, argv in swap_calls_view(ctx, module, None, via):
            ctx.emit("  %-9s %s" % (n, lib.shell_line(argv)))
        ctx.emit("  (the down call is added when a server is running: its spec comes from docker)")
        ctx.nxt(ctx.cmd("run-node %s%s" % (module, "" if cycle is None else " --cycle %d" % cycle)))
        return lib.EXIT_OK
    refuse_if_unready(ctx, S)
    if step_done(S, step_id):
        raise Refused("%s is already completed (the first completed attempt is the run); nothing was changed" % step_id)
    ctx.install_signals()
    attempt = S.next_attempt(step_id)
    try:
        rec = run_swap(ctx, S, step_id, attempt, module, cycle, via)
    except Interrupted as exc:
        ctx.err_line("%s: interrupted by signal %d: the record says interrupted; the owner's stack is still down: `%s`" % (PROG, exc.signum, ctx.cmd("session-end")))
        return lib.EXIT_INTERRUPTED_INT if exc.signum == signal.SIGINT else lib.EXIT_INTERRUPTED_TERM
    seg = rec.get("segments") or {}
    ctx.emit("")
    ctx.emit("%s %s: swap_total_s %s, start_to_health_s %s, first_request_s %s, chip_release_s %s" % (
        step_id, rec["status"], seconds_text(seg.get("swap_total_s")), seconds_text(seg.get("start_to_health_s")),
        seconds_text(seg.get("first_request_s")), seconds_text(seg.get("chip_release_s"))))
    if rec["status"] != "ok":
        ctx.err_line("%s: the swap did not complete: %s" % (PROG, (rec.get("reasons") or {}).get("failure")))
        ctx.nxt(ctx.cmd("swap %s%s" % (module, "" if cycle is None else " --cycle %d" % cycle)) + "     (a retry is the next attempt; the first completed attempt is the run)")
        return lib.EXIT_STEP_FAILED
    ctx.nxt(ctx.cmd("run-node %s%s" % (module, "" if cycle is None else " --cycle %d" % cycle)))
    return lib.EXIT_OK


def verb_run_node(ctx, a):
    ctx.setup_mode()
    ctx.need_chip("run-node")
    S = open_session(ctx, must_exist=not ctx.dry)
    if S.exists():
        bind_session_mode(ctx, S)
    module = a.module
    if module not in SWAP_MODULES:
        raise Usage("MODULE must be one of %s" % " ".join(SWAP_MODULES))
    cycle = None if module == lib.SIDE_MODULE else (a.cycle or default_cycle(S, module, "node"))
    step_id = step_ids_for(module, cycle, "node")
    if ctx.dry:
        _pm, calls, env = node_view(ctx, module, cycle or 1, settings_of(S).get("cp_node", "integrated"))
        ctx.emit("%s run-node %s --dry-run: would run" % (PROG, module))
        for n, argv in calls:
            ctx.emit("  %-6s %s" % (n, lib.shell_line(argv)))
        if env:
            ctx.emit("  env    %s" % " ".join("%s=%s" % kv for kv in env.items()))
        ctx.nxt(ctx.cmd("swap <next module>"))
        return lib.EXIT_OK
    refuse_if_unready(ctx, S)
    if step_done(S, step_id):
        raise Refused("%s is already completed (the first completed attempt is the run); nothing was changed" % step_id)
    ctx.install_signals()
    attempt = S.next_attempt(step_id)
    try:
        rec = run_node(ctx, S, step_id, attempt, module, cycle)
    except Interrupted as exc:
        ctx.err_line("%s: interrupted by signal %d: the owner's stack is still down: `%s`" % (PROG, exc.signum, ctx.cmd("session-end")))
        return lib.EXIT_INTERRUPTED_INT if exc.signum == signal.SIGINT else lib.EXIT_INTERRUPTED_TERM
    ctx.emit("")
    ctx.emit("%s %s (rc %s, node_ready_s %s, gpu_hidden %s)" % (step_id, rec["status"], rec.get("rc"), seconds_text((rec.get("timings") or {}).get("node_ready_s")),
                                                              (rec.get("gpu_hidden") or {}).get("verdict")))
    ctx.nxt(ctx.cmd("drive --resume") + "     (or the next `swap`)")
    if rec["status"] == "infra_failed":
        ctx.err_line("%s: %s" % (PROG, (rec.get("reasons") or {}).get("failure")))
        return lib.EXIT_STEP_FAILED
    return lib.EXIT_BAD_RESULT if rec["status"] == "bad_result" else lib.EXIT_OK


# ----------------------------------------------------------------------------------------------- final stop, release, restore
def takedown_active(S):
    return step_done(S, "takedown") and not flags_of(S).get("restore_done")


def holds_chip(S):
    """True when a tt-model-* container that runs now can only be one this session started, or the owner's planner server that
    it is taking down (planner_stopped is set BEFORE that stop; the take-down step record marks it complete). Before the planner
    stop, after `takedown --only viz` and after a verified restore, tt-model-diffusion-planner-p150-default is the OWNER's server
    and a final stop or a restore must leave it (and any other server) alone."""
    return bool(flags_of(S).get("planner_stopped")) or takedown_active(S)


def final_stop(ctx, S):
    """final.stop: stop whatever tt-model-* server runs, verify the chip is free. Returns True when the chip is free."""
    step_id = "final.stop"
    if step_done(S, step_id):
        return True
    if not holds_chip(S):
        # The planner server (or any other server) that runs is the owner's: this session never took the owner's planner down,
        # so no server of the session exists and nothing is stopped here (a `down` without --include-foreign would be refused
        # anyway, and reading that refusal as "a server may still hold the chip" would be wrong).
        left = running_tt_model(ctx)
        S.not_run(step_id, "stop", "the session did not take the owner's planner server down: nothing of this session runs; tt-model-* running now "
                  "(not touched): %s" % (" ".join(left) if left else ("none" if left is not None else "unknown")))
        S.log("final.stop: the session did not take the owner's planner server down: no server of this session to stop (not touched: %s)"
              % (" ".join(left) if left else "none"), tag=PROG)
        return True
    attempt = S.next_attempt(step_id)
    rec = {"kind": "stop", "step_id": step_id, "attempt": attempt, "status": "ok", "fake": ctx.fake, "calls": [], "stop": None, "reasons": {}}
    try:
        inc = incumbent_of(ctx)
    except Exit as exc:
        rec["status"] = "infra_failed"
        rec["reasons"]["failure"] = exc.message
        S.write_step(rec)
        S.log("final.stop: %s" % exc.message, tag=PROG)
        return False
    if inc is None:
        rec["reasons"]["stop"] = "no tt-model server is running: nothing to stop"
        S.write_step(rec)
        S.log("final.stop: no server running", tag=PROG)
        return True
    module, spec, t = inc
    S.log("final.stop: down %s" % spec, tag=PROG)
    with watched(ctx, S, "final.stop down", ctx.load_plan()["timeouts_s"]["swap_call"]):
        call, text, _i = run_call(ctx, S, ctx.cli_argv("down", spec), step_id, attempt, "down")
    rec["calls"].append(call)
    state = lib.read_state(t.state_file) or {}
    d = save_serve_files(ctx, S, t, state, "after_stop", stop=True)
    judged = judge_stop(ctx, t.container, state, stop_text_of(ctx, state, text))
    rec["stop"] = dict(stop_summary(S, judged, call, d), module=module, container=t.container, phase=judged["phase"], t_exit=judged["t_exit"],
                       chip_release_s=fnum(judged["t_exit"] - call["t0"]) if judged["t_exit"] is not None else None,
                       fail_lines=judged["fail_lines"])
    rec["state"] = {"file": rel(S, os.path.join(d, "after_stop.state")) if d else None, "phase": judged["phase"], "t_exit": judged["t_exit"]}
    if judged["verdict"] == "may_hold":
        rec["status"] = "infra_failed"
        rec["reasons"]["failure"] = "the stop of %s was not verified: a server may still hold the chip" % t.container
        S.write_step(rec)
        return False
    S.write_step(rec)
    return True


def release_chip_state(ctx, S):
    """After the last server is gone: the end of the exclusive chip use and the HOLD_HEAVY release."""
    data = S.read()
    if data.get("t_exclusive_start") is not None and data.get("t_exclusive_end") is None:
        S.update(t_exclusive_end=lib.now())
        m = exclusive_minutes(S)
        S.log("exclusive chip use lasted %.1f minutes" % m, tag=PROG)
    hold_release(ctx, S)


def planner_network_ok(ctx, t):
    info = lib.docker_inspect(t.container, ctx.env, ctx.fake)
    if info is None:
        return None, []
    nets = lib.inspect_summary(info)["networks"]
    return ctx.cfg().host["network"] in nets, nets


def restore_owner(ctx, S, no_restore=False, reason=None):
    """The idempotent restore (R0-R3). Returns (exit code, health dict). Never called when a server may still hold the chip."""
    plan = ctx.load_plan()
    flags = flags_of(S)
    step_id = "restore"
    attempt = S.next_attempt(step_id)
    rec = {"kind": "restore", "step_id": step_id, "attempt": attempt, "status": "infra_failed", "fake": ctx.fake, "calls": [], "reasons": {},
           "health": None, "actions": []}
    health = {"verified": False}
    pt = ctx.target("planner")
    # ---- R0: the chip is free and no leftover server of this session
    holds = holds_chip(S)
    left = running_tt_model(ctx)
    if left is None and holds:
        rec["reasons"]["failure"] = "docker cannot tell which servers run: the planner is NOT restarted"
        S.write_step(rec)
        return lib.EXIT_SERVER_MAY_HOLD, health
    if not holds:
        # The owner's planner server was never taken down by this session (session-end before the take-down, `takedown --only viz`,
        # a failure before the planner stop, or a restore that is already verified): whatever runs is the owner's and stays up.
        if left:
            S.log("restore R0: the session did not take the owner's planner server down: %s keep running, not touched" % " ".join(left), tag=PROG)
            rec["actions"].append("left running (not ours): %s" % " ".join(left))
        left = []
    table = ctx.container_table()
    for name in left:
        if name not in table:
            rec["reasons"]["failure"] = "%s runs and is not ours: the planner is NOT restarted" % name
            S.write_step(rec)
            return lib.EXIT_SERVER_MAY_HOLD, health
        module, spec = table[name]
        S.log("restore R0: leftover server %s: down %s" % (name, spec), tag=PROG)
        extra = ["--include-foreign"] if name == lib.OWNER_PLANNER_CONTAINER else []
        call, text, _i = run_call(ctx, S, ctx.cli_argv("down", spec, *extra), step_id, attempt, "down_leftover")
        rec["calls"].append(call)
        rec["actions"].append("down %s (rc %s)" % (spec, call["rc"]))
    if left:
        left = running_tt_model(ctx)
        if left or left is None:
            rec["reasons"]["failure"] = "a server may still hold the chip (%s): the planner is NOT restarted" % " ".join(left or ["unknown"])
            S.write_step(rec)
            return lib.EXIT_SERVER_MAY_HOLD, health
    ok_h, err_h = health_of(pt.host_url, 2.0)
    planner_up_before = ok_h
    # ---- R1: own leftover node containers
    for name, action in cleanup_node_containers(ctx, S, step_id, attempt, list(lib.NODE_CONTAINER_NAMES), "restore R1"):
        rec["actions"].append("%s: %s" % (name, action))
    release_chip_state(ctx, S)
    if not flags.get("restore_pending") and not flags.get("viz_stopped") and not flags.get("planner_stopped"):
        rec["status"] = "ok"
        rec["reasons"]["restore"] = "nothing of the owner's was stopped by this session: nothing to restore"
        S.write_step(rec)
        S.log("restore: nothing of the owner's was stopped by this session", tag=PROG)
        return 0, {"verified": True, "nothing_to_restore": True}
    if no_restore:
        rec["status"] = "ok"
        rec["reasons"]["restore"] = "--no-restore%s" % (": " + reason if reason else "")
        S.write_step(rec)
        S.deviation("--no-restore: the owner's standard session was NOT restored%s" % ((" (" + reason + ")") if reason else ""))
        return 0, {"verified": False, "skipped": True}
    # ---- R2: the standard session comes back
    settings = settings_of(S)
    owner = S.read().get("owner_start") or {}
    args_rviz = owner.get("rviz_assist_args") or lib.DEFAULT_RVIZ_ASSIST
    renv = settings.get("restore_env") or viz_env_defaults(ctx, None)
    viz_back = bool(flags.get("viz_stopped"))
    if viz_back:
        script = (ctx.env.get("TTAW_P5_RUN_RVIZ_SIM") if ctx.fake and ctx.env.get("TTAW_P5_RUN_RVIZ_SIM") else
                  os.path.join(ctx.repo, "scripts", "autoware", lib.RESTORE_SCRIPT))
        argv = [script, "--backend", "tt", "--traffic", str(args_rviz.get("traffic", 10)), "--ped-speed", str(args_rviz.get("ped_speed", 1.2))]
        env_x = {"DISPLAY": renv.get("DISPLAY"), "XAUTHORITY": renv.get("XAUTHORITY"), "TTAW_CHIP_LOCK": settings.get("chip_lock") or ctx.env.get("TTAW_CHIP_LOCK")}
        S.log("restore R2: %s (from the repository path, own session, SIGTERM after %d s)" % (lib.shell_line(argv), plan["timeouts_s"]["restore_run_rviz"]), tag=PROG)
        write_text(S.path("restore", "COMMAND.txt"), "DISPLAY=%s XAUTHORITY=%s TTAW_CHIP_LOCK=%s %s\n" % (renv.get("DISPLAY"), renv.get("XAUTHORITY"),
                                                                                                    env_x["TTAW_CHIP_LOCK"], lib.shell_line(argv)))
        call, text, info = run_call(ctx, S, argv, step_id, attempt, "run_rviz_sim", timeout=float(plan["timeouts_s"]["restore_run_rviz"]), env_extra=env_x)
        rec["calls"].append(call)
        write_text(S.path("restore", "run_rviz_sim.console.txt"), text)
        if call["rc"] != 0:
            rec["actions"].append("run_rviz_sim.sh exited %s" % call["rc"])
            S.log("restore: run_rviz_sim.sh exited %s (verifying anyway)" % call["rc"], tag=PROG)
    else:
        S.log("restore R2: the viz container was not stopped by this session; only the planner server is brought back", tag=PROG)
        if not planner_up_before:
            call, text, _i = run_call(ctx, S, ctx.cli_argv("up", plan["modules"]["planner"]["spec"], "--no-request"), step_id, attempt, "up_planner")
            rec["calls"].append(call)
            rec["actions"].append("up diffusion-planner --no-request (rc %s)" % call["rc"])
    # ---- R3: verify
    wait_s = float(plan["timeouts_s"].get("restore_health_wait_s", 60))
    t_end = lib.now() + wait_s
    ok_h, err_h = False, None
    while True:
        ok_h, err_h = health_of(pt.host_url, 3.0)
        if ok_h or lib.now() >= t_end:
            break
        time.sleep(2.0)
    state = lib.read_state(pt.state_file) or {}
    status_i, info_i, err_i = lib.http_get_json(pt.host_url + "/info", 3.0) if ok_h else (None, None, "no /health")
    net_ok, nets = planner_network_ok(ctx, pt)
    health = {"verified": False, "planner_health": "ok" if ok_h else err_h, "planner_state_phase": state.get("phase"),
              "planner_info": ({"model": info_i.get("model"), "boot_ms": info_i.get("boot_ms"), "warmup_ms": info_i.get("warmup_ms")}
                               if isinstance(info_i, dict) else None),
              "planner_networks": nets, "planner_on_network": net_ok, "planner_was_up_before_restore": planner_up_before,
              "planner_boot": {"t_spawn": lib.state_float(state, "t_spawn"), "t_serve_end": lib.state_float(state, "t_serve_end"),
                               "serve_s": fnum(lib.state_float(state, "t_serve_end") - lib.state_float(state, "t_spawn"))
                               if (lib.state_float(state, "t_serve_end") is not None and lib.state_float(state, "t_spawn") is not None) else None,
                               "n": 1},
              "viz": None}
    planner_ok = bool(ok_h) and state.get("phase") == "ready"
    if ok_h and state.get("phase") != "ready":
        health["note"] = "/health is ok but the state file says phase %s" % state.get("phase")
        planner_ok = bool(ok_h) and state.get("phase") in ("ready", None)
    viz_ok = True
    if viz_back:
        procs = {"rviz2": False, "autoware_diffusion_planner_node": False, "snap_initialpose.py": False, "rviz_assist.py": False}
        exists, running = container_exists(ctx, lib.VIZ_CONTAINER)
        text_ps = ""
        t_end2 = lib.now() + wait_s
        while running:
            try:
                rc, out, err = lib.docker_run(["exec", lib.VIZ_CONTAINER, "ps", "-eo", "args"], ctx.env, timeout=30, fake=ctx.fake, session=S, call_id="restore.exec_ps")
            except (lib.DockerError, lib.CallRefused) as exc:
                rc, out = 1, str(exc)
            text_ps = out if rc == 0 else ""
            for k in procs:
                procs[k] = k in text_ps
            if all(procs.values()) or lib.now() >= t_end2:
                break
            time.sleep(3.0)
        viz_ok = bool(running) and all(procs.values())
        health["viz"] = {"running": bool(running), "processes": procs}
        if text_ps:
            write_text(S.path("restore", "viz_ps.txt"), text_ps)
    health["verified"] = bool(planner_ok and viz_ok)
    health["planner_health_ok"] = bool(ok_h)
    health["planner_boot_s"] = health["planner_boot"].get("serve_s")
    health["viz_up"] = bool((health.get("viz") or {}).get("running")) if viz_back else None
    health["viz_processes"] = (health.get("viz") or {}).get("processes") if viz_back else None
    rows_left = docker_ps_all(ctx)
    health["node_containers_left"] = sorted(r["name"] for r in (rows_left or []) if r["name"] in lib.NODE_CONTAINER_NAMES)
    health["restore_done_utc"] = lib.iso()
    lib.write_json_atomic(S.path("restore", "health.json"), health)
    rec["health"] = health
    if not planner_ok:
        rec["reasons"]["failure"] = "the planner server is not healthy after the restore (/health: %s, phase %s)" % (health["planner_health"], state.get("phase"))
        S.write_step(rec)
        return lib.EXIT_PLANNER_RESTORE_FAILED, health
    if not viz_ok:
        rec["reasons"]["failure"] = "the planner server is healthy but the RViz restore could not be verified (%s)" % json.dumps(health.get("viz"))
        S.write_step(rec)
        return lib.EXIT_VIZ_RESTORE_FAILED, health
    if net_ok is False:
        S.deviation("the restored planner server is not on the docker network %s (networks: %s)" % (ctx.cfg().host["network"], " ".join(nets)))
    rec["status"] = "ok"
    S.write_step(rec)
    # the pending file goes only after a VERIFIED restore
    try:
        os.unlink(lib.restore_pending_file(ctx.env))
    except OSError:
        pass
    S.update(restore_pending=False, restore_done=True, viz_stopped=False, planner_stopped=False)
    S.log("restore verified: planner /health ok, %s" % ("viz container Up with rviz2, the planner node, snap_initialpose.py, rviz_assist.py" if viz_back else "viz not ours"), tag=PROG)
    return 0, health


def restore_state_text(S):
    f = flags_of(S)
    if f.get("restore_done"):
        return "the owner's standard session is restored and verified"
    if f.get("restore_pending"):
        return "the owner's stack is still DOWN"
    return "nothing of the owner's was left stopped"


def owner_action_lines(ctx, S, code, restore_health):
    """The LAST console lines of a session that stopped something of the owner's."""
    lines = []
    repo = ctx.repo
    ttserve = os.path.join(repo, "scripts", "tt", "ttserve.sh")
    if code == lib.EXIT_SERVER_MAY_HOLD and holds_chip(S):
        lines.append("%s: a server may still hold the chip; the planner server was NOT restarted. After `source %s/scripts/env.sh`: %s stop <model> "
                     "(or %s down <spec>), then %s session-end --session %s --restore-only"
                     % (RECOVER_HINT, repo, ttserve, os.path.join(repo, "bin", "autoware-tt"), os.path.join(repo, BIN_REL), ctx.args.session))
    elif code == lib.EXIT_SERVER_MAY_HOLD:
        # no server was taken down by this session: no stop advice (the planner server that runs is the owner's and was not touched)
        lines.append("%s: exit %d, but this session has not taken the owner's planner server down and started no server: it stopped no server "
                     "and no stop command is advised (look at `docker ps` and the lines above).%s" % (
                         RECOVER_HINT, code, (" The viz container is still DOWN: run %s session-end --session %s --restore-only" % (
                             os.path.join(repo, BIN_REL), ctx.args.session)) if (flags_of(S).get("restore_pending") or flags_of(S).get("viz_stopped")) else ""))
    elif code == lib.EXIT_PLANNER_RESTORE_FAILED:
        lines.append("%s: the planner server was NOT restored (/health: %s). After `source %s/scripts/env.sh`: %s start diffusion-planner --wait 1500 --attach-net ttaw, "
                     "then %s session-end --session %s --restore-only" % (RECOVER_HINT, (restore_health or {}).get("planner_health"), repo, ttserve,
                                                                           os.path.join(repo, BIN_REL), ctx.args.session))
    elif code == lib.EXIT_VIZ_RESTORE_FAILED:
        lines.append("%s: the planner server is healthy but RViz is not back: run %s (see %s for DISPLAY and XAUTHORITY)"
                     % (RECOVER_HINT, "%s/scripts/autoware/run_rviz_sim.sh --backend tt" % repo, S.path("owner_stopped.txt")))
    elif code == lib.EXIT_CHIP_UNUSABLE:
        lines.append("%s: %s" % (RECOVER_HINT, HW_NOTE_REBOOT))
    flags = flags_of(S)
    if flags.get("restore_done"):
        lines.append("%s: set 2D Pose Estimate and 2D Goal Pose in RViz, then press AUTO" % RECOVER_HINT)
        lines.append("%s: the buses you added (3 stationary buses at (3736.1,73728.0), (3746.4,73775.4), (3724.1,73721.5), maybe a parked car at "
                     "(3749.8,73784.7)) and the pedestrians are gone; the 10 roaming cars, 2 buses and 6 pedestrians of the scene are regenerated with a new seed; the RViz view state is "
                     "not stored anywhere; the old rviz_assist and snap logs are in %s" % (RECOVER_HINT, S.path("owner")))
    elif flags.get("restore_pending") and code not in (lib.EXIT_SERVER_MAY_HOLD, lib.EXIT_PLANNER_RESTORE_FAILED, lib.EXIT_VIZ_RESTORE_FAILED):
        lines.append("%s: the owner's stack is still DOWN (restore not done): run %s session-end --session %s --restore-only%s"
                     % (RECOVER_HINT, os.path.join(repo, BIN_REL), ctx.args.session, " --fake" if ctx.fake else ""))
    return lines


def record_end_state(ctx, S):
    """The chain pins and the git dirty list at the end of the session (the report's R13 and R11)."""
    data = S.read()
    before = (data.get("chain_pins") or {}).get("before") or {}
    after = lib.chain_hash(ctx.load_plan(), ctx.repo)
    drift = lib.chain_drift(before, after)
    S.update(chain_pins={"before": before, "after": after, "drift": drift})
    if drift:
        S.deviation("chain pin(s) changed during the session: %s" % ", ".join(drift[:10]), numeric=True)
    git = dict(data.get("git") or {})
    gi = git_info(ctx.repo)
    git["dirty_after"] = gi["dirty"]
    git["head_after"] = gi["head"]
    S.update(git=git)


def finish_session(ctx, S, cause, may_restore=True, no_restore=False, do_final_stop=True, reason=None):
    """The end of a session on every path: final stop, release, restore, verify; prints the OWNER ACTION lines last. Returns the exit code."""
    code = cause
    health = None
    chip_free = True
    try:
        record_end_state(ctx, S)
    except Exception as exc:
        S.log("could not record the end state (chain pins, git): %s" % exc, tag=PROG)
    try:
        if may_restore:
            if do_final_stop:
                chip_free = final_stop(ctx, S)
            # (--restore-only: the restore's own R0 stops a leftover server of ours and verifies the chip is free)
            if not chip_free:
                code = lib.EXIT_SERVER_MAY_HOLD
                S.log("a server may still hold the chip: the planner is NOT restarted", tag=PROG)
                release_chip_state_safe(ctx, S)
            else:
                rcode, health = restore_owner(ctx, S, no_restore=no_restore, reason=reason)
                if rcode in lib.RESTORE_BAD_EXITS and cause != lib.EXIT_CHIP_UNUSABLE:
                    code = rcode
        else:
            S.log("no restore (exit %s): %s" % (cause, "a server may still hold the chip" if holds_chip(S) else
                                                "a server answers or docker could not be asked; the session has not taken the owner's planner server "
                                                "down and stopped none; restore what was stopped with session-end --restore-only"), tag=PROG)
    except Interrupted:
        S.log("another signal during the restore: only logged, the restore continues next time (session-end --restore-only)", tag=PROG)
    except Exit as exc:
        S.log("restore stopped: %s" % exc.message, tag=PROG)
        code = exc.code if exc.code in lib.RESTORE_BAD_EXITS else code
    except Exception as exc:
        S.log("the restore failed with %s: %s" % (type(exc).__name__, exc), tag=PROG)
        code = lib.EXIT_PLANNER_RESTORE_FAILED
    try:
        S.update(exit_code=code, finished_utc=lib.iso())
    except Exception:
        pass
    return code, health


def release_chip_state_safe(ctx, S):
    try:
        data = S.read()
        if data.get("t_exclusive_start") is not None and data.get("t_exclusive_end") is None:
            S.update(t_exclusive_end=lib.now())
    except Exception:
        pass


# ----------------------------------------------------------------------------------------------- drive
def apply_overrides(ctx, S, a):
    """Flags of drive/run that replace the settings of session-begin (a threshold that differs from the plan is a numeric deviation)."""
    plan = ctx.load_plan()
    st = settings_of(S)
    changes = {}
    if getattr(a, "cycles", None):
        changes["cycles"] = a.cycles
    if getattr(a, "side_swap", None):
        changes["side_swap"] = a.side_swap != "no"
    for flag, key, pl in (("load_max", "load_max", plan["load"]["max1"]), ("load_wait", "load_wait_s", plan["load"]["wait_s"]),
                          ("max_hold_min", "max_hold_min", plan["hold"]["max_min"])):
        v = getattr(a, flag, None)
        if v is not None:
            changes[key] = v
    if getattr(a, "no_restore", False):
        changes["no_restore"] = True
    if getattr(a, "allow_drift", False):
        changes["allow_drift"] = True
    changed = dict((k, v) for k, v in changes.items() if st.get(k) != v)
    if changed:
        st.update(changed)
        S.update(settings=st)
        for k, v in changed.items():
            S.event("note", text="setting %s = %s" % (k, v))
        if "load_max" in changed or "load_wait_s" in changed or "max_hold_min" in changed:
            for k in ("load_max", "load_wait_s", "max_hold_min"):
                if k in changed:
                    S.deviation("%s = %s differs from the plan (%s)" % (k, changed[k], {"load_max": plan["load"]["max1"], "load_wait_s": plan["load"]["wait_s"],
                                                                                         "max_hold_min": plan["hold"]["max_min"]}[k]), numeric=True)
        if "allow_drift" in changed:
            S.deviation("--allow-drift: chain drift does not stop the session")
        if "cycles" in changed or "side_swap" in changed:
            S.deviation("cycles/side swap changed after session-begin: %s" % json.dumps(dict((k, changed[k]) for k in ("cycles", "side_swap") if k in changed)),
                        numeric=("cycles" in changed))
    return st


def run_step_with_retry(ctx, S, st, state):
    """One planned swap or node step: attempt 1, and after an infrastructure failure one more attempt after the state is verified.
    Two infrastructure failures in a row end the stage (exit 6). bad_result is data and is never retried."""
    sid, kind, module, cycle = st["step_id"], st["kind"], st["module"], st["cycle"]
    rec = None
    for n in (1, 2):
        ctx.raise_if_interrupted()
        attempt = S.next_attempt(sid)
        if kind == "node":
            rec = run_node(ctx, S, sid, attempt, module, cycle)
        else:
            via = "switch" if module == lib.SIDE_MODULE else "steps"
            rec = run_swap(ctx, S, sid, attempt, module, cycle, via)
        if rec["status"] in lib.COMPLETED_STATUSES:
            state["infra_streak"] = 0
            return rec
        state["infra_streak"] += 1
        if state["infra_streak"] >= 2:
            raise Exit(lib.EXIT_TWO_INFRA, "%s: two infrastructure failures in a row (%s)" % (sid, (rec.get("reasons") or {}).get("failure")))
        S.log("%s: infrastructure failure (%s): one more attempt after the state is verified" % (sid, (rec.get("reasons") or {}).get("failure")), tag=PROG)
        running = running_tt_model(ctx)
        S.log("state check before the retry: tt-model containers running: %s" % (" ".join(running or []) or "none"), tag=PROG)
    return rec


def mark_not_run(ctx, S, steps, reason):
    """An explicit not_run record (with the reason) for every planned warm, swap and node step that has no completed attempt."""
    n = 0
    for st in steps:
        if st["kind"] in ("warm", "swap", "entry", "node") and not step_done(S, st["step_id"]):
            S.not_run(st["step_id"], st["kind"], reason, module=st["module"], cycle=st["cycle"])
            n += 1
    return n


def mark_remaining_not_run(ctx, S, reason):
    plan = ctx.load_plan()
    cfgs = settings_of(S)
    steps = lib.planned_steps(plan, int(cfgs.get("cycles") or plan["cycles_default"]), bool(cfgs.get("side_swap", True)))
    try:
        n = mark_not_run(ctx, S, steps, reason)
        if n:
            S.log("%d planned step(s) are not_run (%s)" % (n, reason), tag=PROG)
    except Exception as exc:
        S.log("could not write the not_run records: %s" % exc, tag=PROG)


def execute_stage(ctx, S):
    """warm + cycles + side swap. Returns the stage exit code (0, 1, 5) or raises Exit / Interrupted."""
    plan = ctx.load_plan()
    cfgs = settings_of(S)
    cycles = int(cfgs.get("cycles") or plan["cycles_default"])
    side = bool(cfgs.get("side_swap", True))
    allow_drift = bool(cfgs.get("allow_drift"))
    steps = [s for s in lib.planned_steps(plan, cycles, side) if s["kind"] in ("swap", "entry", "node")]
    state = {"infra_streak": 0}
    started = [r for r in S.read_steps() if r.get("kind") in ("swap", "entry") and r.get("status") != "not_run"]
    if started:
        # a server was already started by hand (swap before warm): the warm boots need the chip free, so they are not run
        n = mark_not_run(ctx, S, [x for x in lib.planned_steps(plan, cycles, side) if x["kind"] == "warm"],
                         "warm was not run: a server had been started before the drive")
        if n:
            S.deviation("the warm step was not run (%d module(s)): a server was started by hand before it; the first measured boots are not warm-pass boots" % n,
                        numeric=True)
    else:
        warm_phase(ctx, S, skip=False)
    deferred = None
    drift_noted = set()
    for st in steps:
        sid = st["step_id"]
        if deferred:
            continue
        if step_done(S, sid):
            continue
        ctx.raise_if_interrupted()
        if st["kind"] in ("swap", "entry"):
            ok, text = hold_gate(ctx, S)
            if not ok:
                deferred = ("hold", text)
                S.log("hold limit: %s: no NEW step is started" % text, tag=PROG)
                break
        drift = chain_gate(ctx, S, sid)
        if drift and not allow_drift:
            deferred = ("drift", "chain drift (%s)" % ", ".join(drift[:5]))
            S.log("chain drift: %s: no NEW step is started" % deferred[1], tag=PROG)
            break
        if drift and tuple(drift) not in drift_noted:
            drift_noted.add(tuple(drift))
            S.deviation("chain drift allowed from %s on: %s" % (sid, ", ".join(drift[:6])), numeric=True)
        # a swap that already completed (a manual run) is skipped; its node run is still due
        run_step_with_retry(ctx, S, st, state)
    if deferred:
        n = mark_not_run(ctx, S, steps, "deferred: %s" % deferred[1])
        S.log("%d steps are not_run (%s)" % (n, deferred[1]), tag=PROG)
        return lib.EXIT_DEFERRED
    any_bad = any(r.get("kind") == "node" and r.get("status") == "bad_result" for r in S.read_steps())
    return lib.EXIT_BAD_RESULT if any_bad else lib.EXIT_OK


def run_drive(ctx, S, a, do_takedown=False):
    """The unattended body of `drive` and `run`: (takedown) + stage in try/finally, then the end of the session. Returns the exit code."""
    ctx.install_signals()
    cause, may_restore = lib.EXIT_OK, True
    no_restore = bool(settings_of(S).get("no_restore"))
    try:
        if do_takedown:
            takedown_step(ctx, S, argparse.Namespace(only=None))
        cause = execute_stage(ctx, S)
    except Interrupted as exc:
        cause = lib.EXIT_INTERRUPTED_INT if exc.signum == signal.SIGINT else lib.EXIT_INTERRUPTED_TERM
        S.log("interrupted by signal %d: restoring" % exc.signum, tag=PROG)
        mark_remaining_not_run(ctx, S, "interrupted by signal %d" % exc.signum)
    except Exit as exc:
        cause = exc.code
        may_restore = exc.restore
        S.log("stopped (exit %s): %s" % (exc.code, exc.message), tag=PROG)
        ctx.err_line("%s: %s" % (PROG, exc.message))
        mark_remaining_not_run(ctx, S, "the stage stopped (exit %s): %s" % (exc.code, exc.message[:160]))
    except BaseException as exc:      # the restore must run whatever happened
        import traceback
        S.log("unexpected %s: %s" % (type(exc).__name__, exc), tag=PROG)
        S.event("note", text="traceback", tb=traceback.format_exc()[-1500:])
        cause = lib.EXIT_STEP_FAILED
        mark_remaining_not_run(ctx, S, "unexpected error: %s" % type(exc).__name__)
    code, health = finish_session(ctx, S, cause, may_restore=may_restore, no_restore=no_restore, reason=getattr(a, "reason", None))
    ctx.emit("")
    ctx.emit("%s: finished with exit %s (%s); %s" % (PROG, code, lib.EXIT_TEXT.get(code, "").replace(", restored", ""), restore_state_text(S)))
    m = exclusive_minutes(S)
    if m is not None:
        ctx.emit("exclusive chip use lasted %.1f minutes" % m)
    ctx.nxt("%s ; %s   (no chip)" % (ctx.cmd("report"), ctx.cmd("dashboard")))
    for line in owner_action_lines(ctx, S, code, health):
        ctx.emit(line)
    return code


def verb_drive(ctx, a):
    ctx.setup_mode()
    ctx.need_chip("drive")
    S = open_session(ctx, must_exist=not ctx.dry)
    if S.exists():
        bind_session_mode(ctx, S)
    plan = ctx.load_plan()
    if ctx.dry:
        st = settings_of(S)
        items = build_plan_view(ctx, a.cycles or st.get("cycles") or plan["cycles_default"], (a.side_swap or ("yes" if st.get("side_swap", True) else "no")) != "no",
                                st.get("cp_node", "integrated"))
        ctx.emit("%s drive --dry-run: would run these steps (completed ones are skipped with --resume):" % PROG)
        for it in items:
            if it["kind"] in ("takedown", "restore"):
                continue
            mark = "done" if step_done(S, it["step_id"]) else "todo"
            ctx.emit("  [%s] %-28s %s" % (mark, it["step_id"], it["kind"]))
        ctx.nxt(ctx.cmd("drive --resume"))
        return lib.EXIT_OK
    refuse_if_unready(ctx, S)
    started = [r for r in S.read_steps() if r.get("kind") in ("swap", "entry", "node", "stop") and r.get("status") != "not_run"]
    if started and not a.resume:
        raise Refused("session %s already has step records: pass --resume to continue it (completed steps are skipped); nothing was changed" % ctx.args.session)
    apply_overrides(ctx, S, a)
    return run_drive(ctx, S, a, do_takedown=False)


def verb_run(ctx, a):
    ctx.setup_mode()
    ctx.need_chip("run")
    plan = ctx.load_plan()
    if ctx.dry:
        cycles = a.cycles or plan["cycles_default"]
        ctx.emit("%s run --dry-run: session-begin + takedown + drive in ONE process; the steps are:" % PROG)
        for it in build_plan_view(ctx, cycles, a.side_swap != "no", a.cp_node or "integrated"):
            ctx.emit("  %-28s %s" % (it["step_id"], it["kind"]))
        ctx.nxt(ctx.cmd("check"))
        return lib.EXIT_OK
    S = do_session_begin(ctx, a)
    ctx.emit("")
    ctx.emit("session %s begun; taking the owner's stack down and running the cycles unattended (watch %s)" % (ctx.args.session, S.path("orchestrator.log")))
    return run_drive(ctx, S, a, do_takedown=True)


def verb_session_end(ctx, a):
    ctx.setup_mode()
    ctx.need_chip("session-end")
    if a.chip_lock:
        ctx.env["TTAW_CHIP_LOCK"] = os.path.abspath(a.chip_lock)
    S = open_session(ctx, must_exist=not ctx.dry, allow_pending=True)
    data = S.read_or_none() or {}
    if a.chip_lock and S.exists() and not ctx.dry:
        st = settings_of(S)
        if st.get("chip_lock") != ctx.env["TTAW_CHIP_LOCK"]:
            S.deviation("session-end used --chip-lock %s (the session began with %s)" % (ctx.env["TTAW_CHIP_LOCK"], st.get("chip_lock")), numeric=True)
            st["chip_lock"] = ctx.env["TTAW_CHIP_LOCK"]
            S.update(settings=st)
    if S.exists():
        bind_session_mode(ctx, S)
    if ctx.dry:
        ctx.emit("%s session-end --dry-run: would %srelease the hold and restore (R0 verify the chip is free, R1 own node containers, "
                 "R2 run_rviz_sim.sh --backend tt, R3 verify), then print OWNER ACTION NEEDED" % (PROG, "" if a.restore_only else "stop the last server, "))
        ctx.nxt(ctx.cmd("session-end"))
        return lib.EXIT_OK
    flags = flags_of(S)
    if flags.get("restore_done") and not flags.get("restore_pending"):
        ctx.emit("%s: session %s is already restored (restore/health.json)" % (PROG, data.get("session")))
        ctx.nxt(ctx.cmd("report"))
        return lib.EXIT_OK
    ctx.install_signals()
    # an explicit session-end restores unless it is itself given --no-restore (a --no-restore of the drive does not bind the recovery)
    st_now = settings_of(S)
    if bool(st_now.get("no_restore")) != bool(a.no_restore):
        S.update(settings=dict(st_now, no_restore=bool(a.no_restore)))
        S.event("note", text="settings.no_restore = %s (session-end)" % bool(a.no_restore))
    code, health = finish_session(ctx, S, lib.EXIT_OK, may_restore=True, no_restore=bool(a.no_restore),
                                  do_final_stop=not a.restore_only, reason=a.reason)
    m = exclusive_minutes(S)
    if m is not None:
        ctx.emit("exclusive chip use lasted %.1f minutes" % m)
    ctx.nxt("%s ; %s   (no chip)" % (ctx.cmd("report"), ctx.cmd("dashboard")))
    for line in owner_action_lines(ctx, S, code, health):
        ctx.emit(line)
    return code


# ----------------------------------------------------------------------------------------------- status
def session_dirs(ctx):
    root = os.path.join(lib.ttaw_home(ctx.env), "logs")
    out = []
    try:
        names = os.listdir(root)
    except OSError:
        return out
    for n in names:
        if n.startswith("p5_") and "_chk" not in n and n != "p5_RESTORE_PENDING.txt" and os.path.isfile(os.path.join(root, n, "session.json")):
            out.append((os.path.getmtime(os.path.join(root, n, "session.json")), n[3:], os.path.join(root, n)))
    out.sort(reverse=True)
    return out


def next_step_text(ctx, S):
    plan = ctx.load_plan()
    st = settings_of(S)
    flags = flags_of(S)
    if not os.path.isfile(S.path("owner_stopped.txt")):
        return "session-begin did not finish", ctx.cmd("session-begin")
    if not step_done(S, "takedown"):
        return "the owner's stack is still up", ctx.cmd("takedown")
    cycles, side = int(st.get("cycles") or plan["cycles_default"]), bool(st.get("side_swap", True))
    for it in lib.planned_steps(plan, cycles, side):
        if it["kind"] not in ("warm", "swap", "entry", "node") or step_done(S, it["step_id"]):
            continue
        if flags.get("restore_done"):
            # the owner's stack was restored before the planned steps finished: continuing means taking it down again
            return "the owner's stack was restored before %s was done" % it["step_id"], ctx.cmd("takedown")
        if it["kind"] == "warm":
            return "warm is not done", ctx.cmd("warm")
        verb = "swap" if it["kind"] in ("swap", "entry") else "run-node"
        return "%s is not done" % it["step_id"], ctx.cmd("%s %s%s" % (verb, it["module"], "" if it["cycle"] is None else " --cycle %d" % it["cycle"]))
    if not step_done(S, "final.stop") or flags.get("restore_pending"):
        return "the cycles are done", ctx.cmd("session-end")
    return "the session is complete", ctx.cmd("report")


def verb_status(ctx, a):
    ctx.setup_mode(strict=False)
    pending = read_text(lib.restore_pending_file(ctx.env))
    S = None
    if ctx.args.session:
        S = open_session(ctx, must_exist=False)
        if not S.exists():
            raise Refused("no session %s" % ctx.args.session)
    elif pending:
        m = re.search(r"^session:\s*(\S+)", pending, re.M)
        if m:
            ctx.args.session = m.group(1)
            S = open_session(ctx, must_exist=False)
            if not S.exists():
                S = None
    if S is None:
        sessions = session_dirs(ctx)
        if pending:
            ctx.emit("OWNER STACK DOWN: run session-end (the pending file %s names a session that cannot be read)" % lib.restore_pending_file(ctx.env))
        if ctx.json:
            ctx.emit(json.dumps({"sessions": [s[1] for s in sessions], "restore_pending": bool(pending)}))
            return lib.EXIT_OK
        ctx.emit("%s status: %d session(s) under %s" % (PROG, len(sessions), os.path.join(lib.ttaw_home(ctx.env), "logs")))
        for _t, sid, d in sessions[:8]:
            ctx.emit("  %-24s %s" % (sid, d))
        ctx.nxt(ctx.cmd("status --session <id>") if sessions else ctx.cmd("check"))
        return lib.EXIT_OK
    data = S.read()
    flags = flags_of(S)
    steps = S.read_steps()
    by_status = {}
    for r in steps:
        by_status[r.get("status")] = by_status.get(r.get("status"), 0) + 1
    why, nxt = next_step_text(ctx, S)
    ps = docker_ps_all(ctx) if lib.docker_real(ctx.env, ctx.fake)["ok"] else None
    running = sorted(r["name"] for r in (ps or []) if r["running"] and (r["name"].startswith("tt-model-") or r["name"].startswith("ttaw-")))
    if ctx.json:
        ctx.emit(json.dumps({"session": data.get("session"), "fake": data.get("fake"), "flags": flags, "settings": data.get("settings"),
                             "steps": len(steps), "by_status": by_status, "next": nxt, "why": why, "running": running,
                             "exclusive_minutes": exclusive_minutes(S), "restore_pending": bool(flags.get("restore_pending")),
                             "exit_code": data.get("exit_code")}, indent=2, default=str))
        return lib.EXIT_OK
    if flags.get("restore_pending"):
        ctx.emit("OWNER STACK DOWN: run session-end")
    ctx.emit("session %s%s  %s" % (data.get("session"), "  (FAKE SESSION)" if data.get("fake") else "", S.dir))
    if (data.get("mesh_prior") or {}).get("dirty"):
        ctx.emit("NOTE: the chip's mesh was already dirty before this session (%s, acknowledged): the first boot is not retried" % os.path.basename(data["mesh_prior"].get("log") or "?"))
    ctx.emit("flags: %s" % " ".join("%s=%s" % (k, "yes" if v else "no") for k, v in flags.items()))
    st = data.get("settings") or {}
    ctx.emit("settings: cycles %s, cp-node %s, side swap %s, hold limit %s min, chip lock %s" % (st.get("cycles"), st.get("cp_node"), st.get("side_swap"),
                                                                                                  st.get("max_hold_min"), st.get("chip_lock")))
    m = exclusive_minutes(S)
    ctx.emit("steps recorded: %d (%s); exclusive chip use %s" % (len(steps), ", ".join("%s %d" % kv for kv in sorted(by_status.items())) or "none",
                                                                 ("%.1f min" % m) if m is not None else "not started"))
    for r in steps[-5:]:
        ctx.emit("  %04d %-26s a%d %s" % (r.get("seq", 0), r.get("step_id"), r.get("attempt", 0), r.get("status")))
    ctx.emit("running containers (tt-model-*, ttaw-*): %s" % (", ".join(running) if ps is not None else "unknown (docker cannot be asked)") if running or ps is not None else "unknown")
    if data.get("exit_code") is not None:
        ctx.emit("exit code of the last end: %s (%s)" % (data["exit_code"], lib.EXIT_TEXT.get(data["exit_code"], "")))
    ctx.emit("next: %s     (%s)" % (nxt, why))
    return lib.EXIT_OK


# ----------------------------------------------------------------------------------------------- report and dashboard
def delegate(ctx, modname, argv, label):
    """Import a no-chip module of another lane and run its main(argv). Exit 3 (nothing changed) when it is not there."""
    try:
        mod = importlib.import_module(modname)
    except Exception as exc:
        raise Refused("%s cannot be imported (%s): `%s` is not available yet" % (modname, exc, label))
    fn = getattr(mod, "main", None)
    if fn is None:
        raise Refused("%s has no main(argv)" % modname)
    try:
        rc = fn(argv)
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else lib.EXIT_USAGE
    return lib.EXIT_OK if rc is None else int(rc)


def verb_report(ctx, a):
    ctx.setup_mode(strict=False)
    S = open_session(ctx, allow_pending=False)
    out_dir = os.path.abspath(a.out) if a.out else os.path.abspath(S.dir)
    if out_dir == os.path.abspath(S.dir) and os.path.exists(os.path.join(out_dir, "results.json")):
        # checked here (also for --dry-run) so the refusal names the only way this wrapper offers: --out DIR
        raise Refused("%s exists: a session directory that stays as evidence is not written twice. Use --out DIR for a second pass" % os.path.join(out_dir, "results.json"))
    if ctx.dry:
        ctx.emit("%s report --dry-run: would read %s and write, in %s:" % (PROG, S.dir, out_dir))
        for name in ("results.json", "readiness.json", "summary.md"):
            ctx.emit("  %s" % os.path.join(out_dir, name))
        ctx.emit("nothing was written (the evidence directory stays unchanged, a real `report` still works)")
        ctx.nxt(ctx.cmd("report"))
        return lib.EXIT_OK
    argv = ["--dir", S.dir, "--plan", ctx.plan_path, "--home", lib.ttaw_home(ctx.env)]
    if a.out:
        argv += ["--out", a.out]
    rc = delegate(ctx, "ttaw_p5_report", argv, "report")
    if rc == lib.EXIT_OK:
        ctx.nxt(ctx.cmd("dashboard"))
    return rc


def verb_dashboard(ctx, a):
    ctx.setup_mode(strict=False)
    S = open_session(ctx, allow_pending=False)
    results = S.path("results.json")
    out = a.out or S.path("dashboard.html")
    if ctx.dry:
        ctx.emit("%s dashboard --dry-run: would read %s and write %s (then verify the page)" % (PROG, results, out))
        if not os.path.isfile(results):
            ctx.emit("NOTE: %s does not exist yet: run `%s` first (a real `dashboard` is refused without it)" % (results, ctx.cmd("report")))
        ctx.emit("nothing was written")
        ctx.nxt(ctx.cmd("dashboard"))
        return lib.EXIT_OK
    if not os.path.isfile(results):
        raise Refused("%s does not exist: run `%s` first (the dashboard reads results.json)" % (results, ctx.cmd("report")))
    argv = ["--results", results, "--plan", ctx.plan_path, "--lang", a.lang or "en", "--out", out]
    rc = delegate(ctx, "ttaw_dashboard", argv, "dashboard")
    if rc == lib.EXIT_OK:
        rc = delegate(ctx, "ttaw_dashboard", ["--verify", out], "dashboard --verify")
    if rc == lib.EXIT_OK:
        ctx.nxt("%s --out <other dir>   (R12 looks for dashboard.html in the session directory) ; then write docs/phase5/results.md (the lead)"
                % ctx.cmd("report"))
    return rc


# ----------------------------------------------------------------------------------------------- command line
HANDLERS = {"plan": verb_plan, "check": verb_check, "session-begin": verb_session_begin, "takedown": verb_takedown, "warm": verb_warm,
            "swap": verb_swap, "run-node": verb_run_node, "drive": verb_drive, "run": verb_run, "session-end": verb_session_end,
            "status": verb_status, "report": verb_report, "dashboard": verb_dashboard}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        sys.stderr.write("%s: ERROR: %s\n" % (PROG, message))
        sys.exit(lib.EXIT_USAGE)


def split_globals(argv):
    """Pull the global options out of argv wherever they stand. Returns (globals, remaining)."""
    glob = {"session": None, "plan": None, "fake": False, "dry_run": False, "set": [], "json": False}
    rest, i = [], 0
    valued = {"--session": "session", "--plan": "plan", "--set": "set"}
    flags = {"--fake": "fake", "--dry-run": "dry_run", "--json": "json"}
    while i < len(argv):
        arg = argv[i]
        name, eq, inline = arg.partition("=")
        if name in valued:
            if eq:
                value = inline
            else:
                if i + 1 >= len(argv):
                    raise Usage("%s needs a value" % arg)
                i += 1
                value = argv[i]
            if name == "--set":
                glob["set"].append(value)
            else:
                glob[valued[name]] = value
        elif arg in flags:
            glob[flags[arg]] = True
        else:
            rest.append(arg)
        i += 1
    return glob, rest


def verb_parser(verb):
    p = _Parser(prog="%s %s" % (BIN_REL, verb), allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
                description="See `%s -h` for the verbs, the exit codes and the safety rules." % BIN_REL)
    yn = ("yes", "no")
    if verb == "plan":
        p.add_argument("--cycles", type=int)
        p.add_argument("--side-swap", choices=yn)
    elif verb == "check":
        p.add_argument("--offline", action="store_true", help="no HTTP and no docker call that needs a daemon answer beyond `docker version`")
        p.add_argument("--ack-dirty-mesh", action="store_true", help="accept the chip state of row chip.mesh_state (no host reboot): the row WARNs instead of FAILing")
    elif verb in ("session-begin", "run"):
        p.add_argument("--cycles", type=int)
        p.add_argument("--cp-node", choices=("integrated", "replay"))
        p.add_argument("--side-swap", choices=yn)
        p.add_argument("--chip-lock", metavar="PATH")
        p.add_argument("--allow-uncommitted", action="store_true")
        p.add_argument("--snapshot-objects", action="store_true")
        p.add_argument("--ack-dirty-mesh", action="store_true", help="accept the chip state of row chip.mesh_state (no host reboot): the first boot is not retried")
        if verb == "run":
            p.add_argument("--max-hold-min", type=float)
            p.add_argument("--load-max", type=float)
            p.add_argument("--load-wait", type=float)
            p.add_argument("--no-restore", action="store_true")
            p.add_argument("--reason", metavar="TEXT", help="with --no-restore: why (written to deviations.txt)")
            p.add_argument("--allow-drift", action="store_true")
    elif verb == "takedown":
        p.add_argument("--only", choices=("viz", "planner"))
    elif verb == "warm":
        p.add_argument("--skip", action="store_true", help="skip the warm boots (a numeric deviation is recorded)")
    elif verb == "swap":
        p.add_argument("module", metavar="MODULE")
        p.add_argument("--cycle", type=int)
        p.add_argument("--via", choices=("steps", "switch"))
    elif verb == "run-node":
        p.add_argument("module", metavar="MODULE")
        p.add_argument("--cycle", type=int)
    elif verb == "drive":
        p.add_argument("--cycles", type=int)
        p.add_argument("--resume", action="store_true")
        p.add_argument("--max-hold-min", type=float)
        p.add_argument("--load-max", type=float)
        p.add_argument("--load-wait", type=float)
        p.add_argument("--no-restore", action="store_true")
        p.add_argument("--reason", metavar="TEXT", help="with --no-restore: why (written to deviations.txt)")
        p.add_argument("--side-swap", choices=yn)
        p.add_argument("--allow-drift", action="store_true")
    elif verb == "session-end":
        p.add_argument("--restore-only", action="store_true")
        p.add_argument("--no-restore", action="store_true")
        p.add_argument("--reason", metavar="TEXT", help="with --no-restore: why (written to deviations.txt)")
        p.add_argument("--chip-lock", metavar="PATH")
    elif verb == "report":
        p.add_argument("--out", metavar="DIR")
    elif verb == "dashboard":
        p.add_argument("--out", metavar="FILE")
        p.add_argument("--lang", choices=("en", "ko"))
    return p


def unexpected_error(ctx, exc):
    """An exception no verb handled (a bug, a full disk, a MemoryError). Exit 4, never 1 (that code means "done, a node run was bad_result").
    The traceback goes to orchestrator.log (when the session can be read) and stderr; while the owner's stack is down the LAST lines say so."""
    import traceback
    tb = traceback.format_exc()
    S = ctx.S
    flags = {}
    try:
        if S is not None and S.exists():
            flags = flags_of(S)
            echo, S.echo = S.echo, None          # the traceback goes to the log file and stderr once, not twice on stdout
            try:
                S.log("unexpected %s in `%s`: %s" % (type(exc).__name__, ctx.verb, exc), tag=PROG)
                for line in tb.rstrip().splitlines():
                    S.log("  " + line, tag=PROG)
            finally:
                S.echo = echo
            try:
                S.event("note", text="traceback", tb=tb[-1500:])
            except Exception:
                pass
            try:
                # session-end --restore-only writes exit_code 0 afterwards; the crash stays visible in its own fields
                S.update(exit_code=lib.EXIT_STEP_FAILED, crash_exit_code=lib.EXIT_STEP_FAILED, crash_verb=ctx.verb,
                         crash_error="%s: %s" % (type(exc).__name__, exc), crash_utc=lib.iso())
            except Exception:
                pass
    except Exception:
        pass
    ctx.err_line("%s: ERROR: unexpected %s in `%s`: %s (exit %d: a step failed; the traceback follows%s)"
                 % (PROG, type(exc).__name__, ctx.verb, exc, lib.EXIT_STEP_FAILED,
                    ", and is in " + S.path("orchestrator.log") if (S is not None and flags) else ""))
    ctx.err_line(tb.rstrip())
    pending = False
    try:
        pending = bool(flags.get("restore_pending") or flags.get("viz_stopped") or flags.get("planner_stopped") or read_text(lib.restore_pending_file(ctx.env)))
    except Exception:
        pass
    if pending:
        sid = ctx.args.session or ""
        ctx.emit("OWNER STACK DOWN: the owner's stack may still be stopped after this error. Run `%s` (it restores RViz and the planner server), "
                 "or look at `%s` first" % (ctx.cmd("session-end --restore-only"), ctx.cmd("status")))
        ctx.emit("%s: restore with %s session-end --session %s --restore-only%s" % (RECOVER_HINT, os.path.join(ctx.repo, BIN_REL), sid or "<id>",
                                                                                 " --fake" if ctx.fake else ""))
    return lib.EXIT_STEP_FAILED


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        glob, rest = split_globals(argv)
    except Exit as exc:
        sys.stderr.write("%s: ERROR: %s\n" % (PROG, exc.message))
        return exc.code
    if not rest or rest[0] in ("-h", "--help", "help"):
        if not rest and not any(x in argv for x in ("-h", "--help")):
            sys.stderr.write(__doc__)
            sys.stderr.write("\n%s: ERROR: a verb is required (%s)\n" % (PROG, " ".join(VERBS)))
            return lib.EXIT_USAGE
        sys.stdout.write(__doc__)
        return lib.EXIT_OK
    verb = rest[0]
    if verb not in VERBS:
        sys.stderr.write("%s: ERROR: unknown verb '%s' (%s)\n" % (PROG, verb, " ".join(VERBS)))
        return lib.EXIT_USAGE
    parser = verb_parser(verb)
    if any(x in rest[1:] for x in ("-h", "--help")):
        parser.print_help()
        return lib.EXIT_OK
    a = parser.parse_intermixed_args(rest[1:])
    g = argparse.Namespace(**glob)
    ctx = Ctx(g)
    ctx.argv = list(argv)
    ctx.verb = verb
    try:
        return HANDLERS[verb](ctx, a)
    except Exit as exc:
        if exc.message:
            tag = "REFUSED" if exc.code == lib.EXIT_REFUSED else "ERROR"
            ctx.err_line("%s: %s: %s" % (PROG, tag, exc.message))
        return exc.code
    except Interrupted as exc:
        return lib.EXIT_INTERRUPTED_INT if exc.signum == signal.SIGINT else lib.EXIT_INTERRUPTED_TERM
    except lib.P5Error as exc:
        ctx.err_line("%s: ERROR: %s" % (PROG, exc))
        return lib.EXIT_USAGE if not isinstance(exc, lib.CallRefused) else lib.EXIT_REFUSED
    except KeyboardInterrupt:
        ctx.err_line("%s: interrupted" % PROG)
        return lib.EXIT_INTERRUPTED_INT
    except BrokenPipeError:
        return lib.EXIT_OK
    except Exception as exc:          # the hand-walked verbs have no try/finally of their own: never a bare traceback, never exit 1
        return unexpected_error(ctx, exc)


def _run():
    code = main()
    try:
        sys.stdout.flush()
    except (BrokenPipeError, OSError):
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except OSError:
            pass
    return code


if __name__ == "__main__":
    sys.exit(_run())
