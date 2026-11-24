#!/usr/bin/env python3
"""test_ttaw_p5.py - black-box tests of the Phase 5 operator tool (bin/ttaw-rehearsal, scripts/tt/ttaw_p5.py), chip-free.

  AUTOWARE_TT_NO_CHIP=1 python3 -B -I scripts/tt/test_ttaw_p5.py [--only NAME[,NAME...]] [--list] [--workers N]

Hand-run, no pytest. One line per check: `PASS what` / `FAIL what` / `SKIP what: reason`, then a last line
`test_ttaw_p5: N checks passed` (or `M FAILED`). Exit 0 only when nothing FAILed.

Everything runs against the fakes of scripts/tt/ttaw_p5_testkit.py (a stub docker over a JSON state directory with a simulated owner stack, a
fake ttserve that starts a detached loopback /health server, fake node scripts that write realistic run directories, a fake restore) under a
temporary HOME, TTAW_HOME, TTAW_CHIP_LOCK, TTAW_STAMP_DIR and TTAW_TTM_CACHE_ROOT, on a free high port (never 20000). The suite is started with
AUTOWARE_TT_NO_CHIP=1 in the ambient shell; only the Kit's CHILD processes drop it, after the Kit asserted that every guard variable is under the
temporary root. No real chip, container, server, workspace or cache is touched, and nothing is written into the repository. tt-smi and
tt-model are stubs that fail a test when called.

Scenarios run in parallel worker threads (one temporary world each) and are then judged by the sections below. A check names the behaviour it pins;
a failing check is a defect of the code under test (or of the check), reported with the evidence it saw.
"""
import hashlib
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ttaw_p5_testkit as tk  # noqa: E402

T = tk.Counter("test_ttaw_p5")
check, skip = T.check, T.skip
RESULTS = {}
JOBS = {}
PLAN_PATH = os.path.join(REPO, "config", "ttaw_p5_plan.json")
PLAN = json.load(open(PLAN_PATH))
MODS = tk.MODULES
CONTAINERS = dict((m, PLAN["modules"][m]["container"]) for m in MODS)
SIDE_C = PLAN["side_swap"]["container"]
OK5 = ",".join(["ok"] * 5)               # the five warm boots use the first five `ttserve start` calls
OK6 = ",".join(["ok"] * 6)               # ... and the planner entry of cycle 1 the sixth

# the allow-list of the harness, restated independently of ttaw_p5_lib (tests the code, does not reuse it)
CLI_VERBS = ("plan", "url", "status", "cache-check", "warm", "up", "down", "switch", "launch")
DOCKER_VERBS_HARNESS = ("version", "info", "ps", "inspect", "top", "logs", "images", "network", "stop", "rm", "exec")
DOCKER_VERBS_CLI = DOCKER_VERBS_HARNESS + ("image",)
TTSERVE_VERBS = ("start", "smoke", "stop", "status")
NODE_SCRIPTS = ("replay_yolox.sh", "replay_bevdet.sh", "replay_bevformer.sh", "replay_cp.sh", "run_rviz_sim.sh", "make_tt_bevdet_param.py",
                "make_tt_bevformer_param.py")


# =====================================================================================================================
# helpers
# =====================================================================================================================
def cli_tail(argv):
    """The verb and its arguments of a Phase 4 CLI call (python3 -B -I script --layout L --set ... VERB ...)."""
    i = 4
    while i < len(argv) and argv[i] in ("--layout", "--set", "--json", "--dry-run"):
        i += 2 if argv[i] in ("--layout", "--set") else 1
    return list(argv[i:])


def plan_with(**timeouts):
    """A copy of the committed plan with other timeouts_s values (a temporary file); used for scenarios that need a short cap."""
    plan = json.loads(json.dumps(PLAN))
    plan["timeouts_s"].update(timeouts)
    path = os.path.join(tk.tmp_root(), "plan_%s.json" % hashlib.md5(json.dumps(timeouts, sort_keys=True).encode()).hexdigest()[:8])
    with open(path, "w") as fh:
        json.dump(plan, fh)
    return path


def watch(kit, sid, text, timeout=240.0, proc=None):
    """Wait until orchestrator.log of session sid contains text (or the process ended); True when seen."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if text in kit.orch(sid):
            return True
        if proc is not None and proc.poll() is not None:
            return text in kit.orch(sid)
        time.sleep(0.05)
    return False


def ids(recs):
    return [r["step_id"] for r in recs]


def by_id(recs):
    out = {}
    for r in recs:
        out.setdefault(r["step_id"], []).append(r)
    return out


def first(recs, step_id):
    lst = [r for r in recs if r["step_id"] == step_id]
    return lst[0] if lst else None


def call_named(rec, name):
    for c in rec.get("calls") or []:
        if c.get("name") == name:
            return c
    return None


def stamps_ok(text):
    bad = [ln for ln in text.splitlines() if ln.strip() and not re.match(r"^\+\d+\.\d{3} ", ln)]
    return not bad, bad[:3]


def tree(path):
    out = []
    for dp, dn, fs in os.walk(path):
        for n in dn + fs:
            out.append(os.path.relpath(os.path.join(dp, n), path))
    return sorted(out)


# =====================================================================================================================
# scenarios: each job builds a Kit, runs the harness, returns a dict
# =====================================================================================================================
def job_run(name, cycles=1, hung=False, args=(), env=None, kit_kw=None, plan=None, verb="run"):
    def fn():
        k = tk.Kit(name, hung=hung, **(kit_kw or {}))
        a = [verb, "--cycles", str(cycles)] + list(args)
        if plan:
            a = ["--plan", plan] + a
        r = k.run(*a, session=name, env=env)
        states = {}
        sd = os.path.join(k.ttaw, "run", "ttserve")
        for n in (os.listdir(sd) if os.path.isdir(sd) else []):
            if n.endswith(".state"):
                states[n[:-len(".state")]] = tk.read(os.path.join(sd, n))
        return {"kit": k, "res": r, "sid": name, "states_at_exit": states}
    return fn


def job_signal(name, sig_list, marker, env, hung=False, gap=0.0, args=("--side-swap", "no")):
    """Start `run`, wait for the marker line in orchestrator.log, send the signal(s), wait for the exit."""
    def fn():
        k = tk.Kit(name, hung=hung)
        p = k.start("run", "--cycles", "1", *args, session=name, env=env, name="run")
        seen = watch(k, name, marker, 300, p)
        sent = []
        if seen:
            for i, sg in enumerate(sig_list):
                if i and gap:
                    time.sleep(gap)
                p.send_signal(sg)
                sent.append(sg)
        r = k.finish(p, 300)
        return {"kit": k, "res": r, "sid": name, "seen": seen, "sent": sent}
    return fn


def job_crash(name):
    """Start `run`, crash the harness (SIGABRT: the harness has no handler for it, so nothing is cleaned up, like a lost process; SIGQUIT is not used because a shell
    that starts a background job leaves it ignored) while a node runs, then recover with session-end."""
    def fn():
        env = {"FAKE_NODE_YOLOX_SLEEP": "8"}
        k = tk.Kit(name, hung=False)
        p = k.start("run", "--cycles", "1", "--side-swap", "no", session=name, env=env, name="run")
        seen = watch(k, name, "c1.yolox.node: node run", 300, p)
        if seen:
            time.sleep(1.0)
            p.send_signal(signal.SIGABRT)
        r = k.finish(p, 120)
        state = {"pending": os.path.exists(k.pending_file()), "hold": os.path.exists(k.hold_file()), "running": k.running(),
                 "flags": dict(k.session(name).get("flags") or {}), "viz_up": "ttaw-aw-viz" in k.running()}
        time.sleep(9.0)                                   # the orphaned fake node script ends by itself
        rviz_before = len(k.ledger("rviz"))
        r1 = k.run("session-end", "--restore-only", session=name, env=env)
        state1 = {"pending": os.path.exists(k.pending_file()), "hold": os.path.exists(k.hold_file()), "running": k.running(),
                  "flags": dict(k.session(name).get("flags") or {}), "rviz": len(k.ledger("rviz")) - rviz_before}
        r2 = k.run("session-end", "--restore-only", session=name, env=env)
        return {"kit": k, "res": r, "sid": name, "seen": seen, "after_crash": state, "r1": r1, "after_restore": state1, "r2": r2,
                "rviz_total": len(k.ledger("rviz"))}
    return fn


def job_hold(name):
    """The fake hold clock: 0 minutes while the planner steps run, then 200 minutes (--max-hold-min 150): NEW steps stop, the rest is not_run."""
    def fn():
        k = tk.Kit(name, hung=False)
        clock = os.path.join(k.root, "clock.txt")
        tk.write(clock, "0\n")
        p = k.start("run", "--cycles", "1", "--side-swap", "no", "--max-hold-min", "150", session=name, env={"TTAW_P5_CLOCK_FILE": clock}, name="run")
        got = k.wait_for(lambda: k.step(name, "c1.planner.swap"), 300)          # the gate of the next swap comes after the 1.5 s node run
        tk.write(clock, "200\n")
        r = k.finish(p, 300)
        return {"kit": k, "res": r, "sid": name, "got": bool(got)}
    return fn


def job_drift(name, mode):
    """A copy of the code; mode 'single': a pinned file changes after session-begin and the verbs refuse; mode 'run': it changes during `run`."""
    def fn():
        repo = tk.copy_repo(os.path.join(tk.tmp_root(), name + "-repo"))
        k = tk.Kit(name, repo=repo, hung=False)
        pinned = os.path.join(repo, "scripts", "tt", "ttserve.sh")
        if mode == "single":
            r0 = k.run("session-begin", "--cycles", "1", session=name)
            with open(pinned, "a") as fh:
                fh.write("\n# drift after session-begin\n")
            before = k.running()
            r1 = k.run("takedown", session=name)
            r2 = k.run("drive", session=name)
            r3 = k.run("warm", session=name)
            return {"kit": k, "sid": name, "r0": r0, "takedown": r1, "drive": r2, "warm": r3, "before": before, "after": k.running(),
                    "pending": os.path.exists(k.pending_file()), "docker": k.docker_calls()}
        p = k.start("run", "--cycles", "1", "--side-swap", "no", session=name, name="run")
        got = k.wait_for(lambda: k.step(name, "c1.planner.node"), 300)
        with open(pinned, "a") as fh:
            fh.write("\n# drift during the run\n")
        r = k.finish(p, 300)
        return {"kit": k, "sid": name, "res": r, "got": bool(got)}
    return fn


def job_resume(name):
    """Walk the verbs by hand, let one node run fail (the server stays up), then `drive --resume`."""
    def fn():
        k = tk.Kit(name, hung=False)
        out = {"kit": k, "sid": name, "runs": {}}
        env = {"FAKE_NODE_YOLOX_SEQ": "3"}

        def go(label, *args, **kw):
            out["runs"][label] = k.run(*args, session=name, env=env, **kw)
            return out["runs"][label]
        go("swap_early", "swap", "planner")                                  # refused: the owner's stack is not taken down yet
        go("begin", "session-begin", "--cycles", "1", "--side-swap", "no")
        go("takedown", "takedown")
        go("warm", "warm")
        for m in ("planner", "centerpoint", "yolox"):
            go("swap_" + m, "swap", m)
            if m == "yolox":
                out["hashes_before_node"] = dict((n, tk.sha256_file(os.path.join(k.sdir(name), "steps", n))) for n in os.listdir(os.path.join(k.sdir(name), "steps")))
            go("node_" + m, "run-node", m)
        out["after_manual"] = {"running": k.running(), "steps": ids(k.steps(name))}
        go("drive_no_resume", "drive")
        out["hashes_before_resume"] = dict((n, tk.sha256_file(os.path.join(k.sdir(name), "steps", n))) for n in os.listdir(os.path.join(k.sdir(name), "steps")))
        go("drive_resume", "drive", "--resume")
        out["end_steps"] = k.steps(name)
        out["status"] = k.run("status", session=name)
        return out
    return fn


def job_end_early(name):
    def fn():
        k = tk.Kit(name, hung=False)
        r0 = k.run("session-begin", "--cycles", "1", session=name)
        before = k.running()
        r1 = k.run("session-end", session=name)
        return {"kit": k, "sid": name, "begin": r0, "end": r1, "before": before, "after": k.running(), "docker": k.docker_calls(),
                "rviz": k.ledger("rviz")}
    return fn


def job_viz_stuck(name):
    def fn():
        k = tk.Kit(name, hung=False)
        r0 = k.run("session-begin", "--cycles", "1", session=name)
        r1 = k.run("takedown", session=name, env={"FAKE_DOCKER_STOP_STUCK": "ttaw-aw-viz"})
        return {"kit": k, "sid": name, "begin": r0, "takedown": r1, "running": k.running(), "pending": os.path.exists(k.pending_file()),
                "flags": dict(k.session(name).get("flags") or {}), "hold": os.path.exists(k.hold_file())}
    return fn


def job_dry(name):
    """Every verb with --dry-run: exit 0, nothing written, nothing started."""
    def fn():
        k = tk.Kit(name, hung=False)
        r0 = k.run("session-begin", "--cycles", "1", session=name)
        snap = {"ttaw": tree(k.ttaw), "dstate": tree(k.dstate), "ledger": tree(k.fake_root)}
        runs = {}
        for verb in ("plan", "check", "session-begin", "takedown", "warm", "swap planner", "run-node planner", "drive", "run", "session-end",
                     "status", "report", "dashboard"):
            args = verb.split()
            runs[verb] = k.run(*(args + ["--dry-run"]), session=name)
        after = {"ttaw": tree(k.ttaw), "dstate": tree(k.dstate), "ledger": tree(k.fake_root)}
        return {"kit": k, "sid": name, "begin": r0, "runs": runs, "snap": snap, "after": after, "running": k.running(), "docker": k.docker_calls()}
    return fn


def job_mutation(name, edits, flow, verbs=None):
    """A copy of the code with the text edits applied; then the flow (`run --cycles 1 --side-swap no`) or the verbs."""
    def fn():
        repo = tk.copy_repo(os.path.join(tk.tmp_root(), name + "-repo"))
        for rel_path, old, new in edits:
            path = os.path.join(repo, rel_path)
            text = open(path).read()
            if old not in text:
                return {"error": "mutation target not found in %s: %r" % (rel_path, old[:70])}
            with open(path, "w") as fh:
                fh.write(text.replace(old, new))
        k = tk.Kit(name, repo=repo, hung=False)
        out = {"kit": k, "sid": name, "repo": repo}
        if flow == "run":
            out["res"] = k.run("run", "--cycles", "1", "--side-swap", "no", session=name, env=out.get("env"))
        elif flow == "run_postcheck":
            out["res"] = k.run("run", "--cycles", "1", "--side-swap", "no", session=name, env={"FAKE_STOP_POSTCHECK_FAIL_SEQ": OK6 + ",1"})
        elif flow == "begin_takedown":
            out["begin"] = k.run("session-begin", "--cycles", "1", session=name)
            out["takedown"] = k.run("takedown", session=name)
        return out
    return fn


# ---------------------------------------------------------------------------------------------------------------------
# integration-fix scenarios: a chip left dirty BEFORE the session, a bug in a hand-walked verb, report/dashboard --dry-run
# ---------------------------------------------------------------------------------------------------------------------
DIRTY_STOP_TEXT = ("stopping tt-model-diffusion-planner-p150-default…\n"
                   "✓ stopping tt-model-diffusion-planner-p150-default  killed — mesh reset did NOT \ncomplete  2m 31s\n"
                   "  ⚠ the server did not exit on SIGTERM AND the tt-smi -r reset did not\n"
                   "  complete, so the mesh is still dirty (see issue #107). Reboot the HOST\n"
                   "  before the next boot — retrying will wedge at device open\n"
                   "  ✓ stopped 1 container(s)\n")
DIRTY_STOP_NAME = "ttserve_tt-model-diffusion-planner-p150-default_stop_20261123T171450Z.log"


def rows_of(res):
    """{row id: row} of a `--json check` result ({} when the output has no JSON)."""
    try:
        payload = json.loads(res.out[res.out.index("{"):res.out.rindex("}") + 1])
        return dict((x["id"], x) for x in payload["rows"])
    except ValueError:
        return {}


def job_mesh_prior(name):
    """Row chip.mesh_state: the newest ttserve stop log says 'mesh is still dirty': check and session-begin refuse (exit 3, nothing created),
    --ack-dirty-mesh turns the row into a WARN, a host boot after the stop log or a server that reached /info after it supersedes it."""
    def fn():
        k = tk.Kit(name, hung=False)
        logs = os.path.join(k.ttaw, "logs")
        os.makedirs(logs, exist_ok=True)
        stop_log = os.path.join(logs, DIRTY_STOP_NAME)
        tk.write(stop_log, DIRTY_STOP_TEXT)
        out = {"kit": k, "sid": name}
        out["clean_world"] = None
        out["check"] = k.run("--json", "check", session=name + "_a")
        out["begin"] = k.run("session-begin", "--cycles", "1", session=name + "_b")
        out["begin_made"] = os.path.exists(k.sdir(name + "_b")) or os.path.exists(k.pending_file()) or os.path.exists(k.hold_file())
        out["ack"] = k.run("--json", "check", "--ack-dirty-mesh", session=name + "_c")
        os.utime(stop_log, (1000000.0, 1000000.0))                  # the stop log is older than the host boot
        out["boot"] = k.run("--json", "check", session=name + "_d")
        now = time.time()
        os.utime(stop_log, (now - 600, now - 600))                  # newer than the boot again
        info = os.path.join(logs, "ttserve_tt-model-diffusion-planner-p150-default_20261123T180000Z.info.json")
        tk.write(info, "{}\n")
        os.utime(info, (now - 300, now - 300))                      # a server reached /info after the stop
        out["info"] = k.run("--json", "check", session=name + "_e")
        os.unlink(info)
        clean = os.path.join(logs, "ttserve_tt-model-bevformer-p150-fast_stop_20261123T180100Z.log")
        tk.write(clean, "stopping tt-model-bevformer-p150-fast…\n✓ stopping tt-model-bevformer-p150-fast  clean shutdown  1.3s\n")
        os.utime(clean, (now - 200, now - 200))                     # a newer CLEAN stop of any container
        out["clean"] = k.run("--json", "check", session=name + "_f")
        return out
    return fn


def job_mesh_run(name, dirty, seq, args=("--side-swap", "no")):
    """`run --ack-dirty-mesh` (dirty) or plain `run` (control) whose first warm boot fails (rc 1, not a pin and not rc 3 or 4)."""
    def fn():
        k = tk.Kit(name, hung=False)
        if dirty:
            os.makedirs(os.path.join(k.ttaw, "logs"), exist_ok=True)
            tk.write(os.path.join(k.ttaw, "logs", DIRTY_STOP_NAME), DIRTY_STOP_TEXT)
        a = ["run", "--cycles", "1"] + list(args) + (["--ack-dirty-mesh"] if dirty else [])
        r = k.run(*a, session=name, env={"FAKE_START_SEQ": seq})
        st = k.run("status", session=name)
        return {"kit": k, "res": r, "sid": name, "status": st}
    return fn


def job_hand_crash(name):
    """A bug (MemoryError) in a hand-walked verb after the planner stop: no bare traceback with exit 1, the OWNER STACK DOWN line, restore possible."""
    def fn():
        repo = tk.copy_repo(os.path.join(tk.tmp_root(), name + "-repo"))
        path = os.path.join(repo, "scripts", "tt", "ttaw_p5.py")
        text = open(path).read()
        old = "    hold_create(ctx, S)\n    t0 = lib.now()\n    S.update(t_exclusive_start=t0)\n"
        if old not in text:
            return {"error": "injection target not found in ttaw_p5.py"}
        with open(path, "w") as fh:
            fh.write(text.replace(old, "    raise MemoryError('injected by the test')\n" + old.split("\n", 1)[1], 1))
        k = tk.Kit(name, repo=repo, hung=False)
        out = {"kit": k, "sid": name, "repo": repo}
        out["begin"] = k.run("session-begin", "--cycles", "1", session=name)
        out["takedown"] = k.run("takedown", session=name)
        out["after"] = {"pending": os.path.exists(k.pending_file()), "running": k.running(), "flags": dict(k.session(name).get("flags") or {})}
        out["status"] = k.run("status", session=name)
        out["end"] = k.run("session-end", "--restore-only", session=name)
        out["restored"] = {"pending": os.path.exists(k.pending_file()), "running": k.running(), "flags": dict(k.session(name).get("flags") or {})}
        return out
    return fn


def job_report_twice(name):
    """report / dashboard --dry-run write nothing; a real report once; the second one is refused (exit 3) and names --out DIR only."""
    def fn():
        k = tk.Kit(name, hung=False)
        r0 = k.run("run", "--cycles", "1", "--side-swap", "no", session=name)
        sd = k.sdir(name)
        names = ("results.json", "readiness.json", "summary.md", "dashboard.html")
        out = {"kit": k, "sid": name, "run": r0}
        out["dry_report"] = k.run("report", "--dry-run", session=name)
        out["dry_dash_early"] = k.run("dashboard", "--dry-run", session=name)
        out["after_dry"] = [n for n in names if os.path.exists(os.path.join(sd, n))]
        out["report"] = k.run("report", session=name)
        out["dry_report_after"] = k.run("report", "--dry-run", session=name)
        out["report2"] = k.run("report", session=name)
        out["other"] = os.path.join(k.root, "report2")
        out["report_out"] = k.run("report", "--out", out["other"], session=name)
        out["dry_dash"] = k.run("dashboard", "--dry-run", session=name)
        out["dash_before"] = os.path.exists(os.path.join(sd, "dashboard.html"))
        out["dash"] = k.run("dashboard", session=name)
        out["dash_after"] = os.path.exists(os.path.join(sd, "dashboard.html"))
        return out
    return fn


def build_jobs():
    j = JOBS
    j["flow3"] = job_run("flow3", cycles=3, hung=True)
    j["flow1"] = job_run("flow1", cycles=1, hung=False, args=["--side-swap", "no"])
    j["rc4"] = job_run("rc4", env={"FAKE_START_SEQ": OK5 + ",attach4"}, args=["--side-swap", "no"])
    j["start2"] = job_run("start2", env={"FAKE_START_SEQ": OK5 + ",fail,fail"}, args=["--side-swap", "no"])
    j["noderefuse"] = job_run("noderefuse", env={"FAKE_NODE_YOLOX_SEQ": "3"}, args=["--side-swap", "no"])
    j["distance"] = job_run("distance", env={"FAKE_NODE_DISTANCE_ONLY": "1"}, args=["--side-swap", "no"])
    j["unclean"] = job_run("unclean", env={"FAKE_UNCLEAN_CONTAINERS": CONTAINERS["yolox"]}, args=["--side-swap", "no"])
    j["pin"] = job_run("pin", hung=True, env={"FAKE_START_SEQ": "pin"}, args=["--side-swap", "no"])
    j["lockwait"] = job_run("lockwait", env={"FAKE_START_SEQ": OK5 + ",lockwait", "FAKE_LOCK_WAIT_S": "6"}, args=["--side-swap", "no"])
    # a boot that OUTLIVES the wait of the start call continues under the lock (phase serving): the late_ready path
    j["pending"] = job_run("pending", env={"FAKE_START_SEQ": OK6 + ",slow", "FAKE_SLOW_BOOT_S": "7", "FAKE_START_RETURN_AFTER_S": "1"},
                           args=["--side-swap", "no"])
    j["pendingcap"] = job_run("pendingcap", env={"FAKE_START_SEQ": OK6 + ",slow", "FAKE_SLOW_BOOT_S": "40", "FAKE_START_RETURN_AFTER_S": "1"},
                              args=["--side-swap", "no"], plan=plan_with(lock_pending_cap_s=7))
    j["slowfail"] = job_run("slowfail", env={"FAKE_START_SEQ": OK6 + ",slow_fail", "FAKE_START_RETURN_AFTER_S": "1", "FAKE_SLOW_BOOT_S": "3"},
                            args=["--side-swap", "no"])
    j["slowtimeout"] = job_run("slowtimeout", env={"FAKE_START_SEQ": OK6 + ",slow_timeout", "FAKE_START_RETURN_AFTER_S": "1", "FAKE_SLOW_BOOT_S": "3"},
                               args=["--side-swap", "no"])
    # a QUEUED start (the chip lock stays busy): the real `start --wait N` CANCELS the queued holder when the wait ends (phase aborted)
    j["queue"] = job_run("queue", env={"FAKE_START_SEQ": OK6 + ",queue", "FAKE_LOCK_WAIT_S": "60", "FAKE_START_RETURN_AFTER_S": "1"},
                         args=["--side-swap", "no"])
    j["queue2"] = job_run("queue2", env={"FAKE_START_SEQ": OK6 + ",queue,queue", "FAKE_LOCK_WAIT_S": "60", "FAKE_START_RETURN_AFTER_S": "1"},
                          args=["--side-swap", "no"])
    j["boottimeout"] = job_run("boottimeout", env={"FAKE_START_SEQ": OK6 + ",boot_timeout"}, args=["--side-swap", "no"])
    j["postcheck"] = job_run("postcheck", env={"FAKE_STOP_POSTCHECK_FAIL_SEQ": OK6 + ",1"}, args=["--side-swap", "no"])
    j["timeout"] = job_run("timeout", env={"FAKE_NODE_YOLOX_SLEEP": "40", "FAKE_NODE_TRAP_TERM": "1"}, args=["--side-swap", "no"],
                           plan=plan_with(replay_node=3))
    j["gpu"] = job_run("gpu", env={"FAKE_NODE_GPU": "1", "FAKE_NVIDIA_HIT": "1"}, args=["--side-swap", "no"])
    j["rviz9"] = job_run("rviz9", env={"FAKE_RVIZ_NO_PLANNER": "1"}, args=["--side-swap", "no"], plan=plan_with(restore_health_wait_s=3))
    j["rviz10"] = job_run("rviz10", env={"FAKE_RVIZ_NO_PROCS": "1"}, args=["--side-swap", "no"], plan=plan_with(restore_health_wait_s=3))
    j["exit8"] = job_run("exit8", kit_kw={"owner_env": {"FAKE_KEEP_ON_STOP": "1"}}, args=["--side-swap", "no"])
    j["sig_int_down"] = job_signal("sig_int_down", [signal.SIGINT], "c1.centerpoint.swap: stopping",
                                   {"FAKE_STOP_SLEEP_SEQ": "0.4,0.4,0.4,0.4,0.4,0.4,5"})
    j["sig_hup_down"] = job_signal("sig_hup_down", [signal.SIGHUP], "c1.centerpoint.swap: stopping",
                                   {"FAKE_STOP_SLEEP_SEQ": "0.4,0.4,0.4,0.4,0.4,0.4,5"})
    j["sig_term_node"] = job_signal("sig_term_node", [signal.SIGTERM], "c1.yolox.node: node run", {"FAKE_NODE_YOLOX_SLEEP": "7"})
    j["sig_int2"] = job_signal("sig_int2", [signal.SIGINT, signal.SIGINT], "c1.centerpoint.swap: stopping",
                               {"FAKE_STOP_SLEEP_SEQ": "0.4,0.4,0.4,0.4,0.4,0.4,6"}, gap=0.4)
    j["crash"] = job_crash("crash")
    j["hold"] = job_hold("hold")
    j["drift_single"] = job_drift("drift_single", "single")
    j["drift_run"] = job_drift("drift_run", "run")
    j["resume"] = job_resume("resume")
    j["end_early"] = job_end_early("end_early")
    j["viz_stuck"] = job_viz_stuck("viz_stuck")
    j["dry"] = job_dry("dry")
    j["mesh_prior"] = job_mesh_prior("mesh_prior")
    j["mesh_run"] = job_mesh_run("mesh_run", True, "fail")
    j["mesh_ctl"] = job_mesh_run("mesh_ctl", False, "fail,fail")
    j["hand_crash"] = job_hand_crash("hand_crash")
    j["report_twice"] = job_report_twice("report_twice")
    j["warmskip"] = job_warm_skip("warmskip")


def ensure(*names, **kw):
    """Run the scenarios that have not run yet, in parallel."""
    todo = dict((n, JOBS[n]) for n in names if n not in RESULTS)
    if todo:
        t0 = time.time()
        got = tk.run_parallel(todo, kw.get("workers", WORKERS[0]))
        RESULTS.update(got)
        print("    (scenarios %s took %.0f s)" % (",".join(sorted(todo)), time.time() - t0))
        sys.stdout.flush()
    return [RESULTS[n] for n in names]


def R(name):
    """The result of scenario `name`, or a failed check and None when the job itself broke."""
    ensure(name)
    res = RESULTS.get(name)
    if isinstance(res, Exception) or res is None:
        check(False, "scenario %s ran" % name, repr(res))
        return None
    if isinstance(res, dict) and res.get("error"):
        check(False, "scenario %s ran" % name, res["error"])
        return None
    return res


WORKERS = [6]


# =====================================================================================================================
# 1. static scan of the harness sources
# =====================================================================================================================
HARNESS_FILES = ("scripts/tt/ttaw_p5.py", "scripts/tt/ttaw_p5_lib.py", "scripts/tt/ttaw_p5_extract.py", "scripts/tt/ttaw_p5_report.py",
                 "scripts/tt/ttaw_dashboard.py", "bin/ttaw-rehearsal")
BANNED = ["chip" + " window", "chip" + "-window", "tail" + " shortening",
          "\uce69 \ucc3d", "\uaf2c\ub9ac \uc904\uc774\uae30", "\uce69 \ub2e8\ub3c5 \uce21\uc815 \uc2dc\uac04",
          "\ubc14\ub2e5\uac12", "\uac8c\uc774\ud2b8"]
HOME_RE = re.compile("/ho" + "me/[A-Za-z_]")
CHECK_NAMES = ("no flock", "no kill / pkill / SIGKILL / os.kill / .kill(", "no sudo", "no tt-smi / tt-flash", "no os.system / popen", "no shell=True",
               "no `| grep -q`", "no banned coined term", "no home-directory literal", "port 20000 only in the refusal constant of the lib")


def scan_py(path, name):
    """[(check name, line, text)] problems of one python source. Code is judged by its tokens (names, whole-string argv elements, operators), so
    a sentence in a docstring or comment that explains why something is NOT done is not a use."""
    import io
    import tokenize
    probs = []
    src = open(path, encoding="utf-8").read()
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    for i, (typ, s, start, _end, _line) in enumerate(toks):
        line = start[0]
        prev = toks[i - 1][1] if i else ""
        nxt = toks[i + 1][1] if i + 1 < len(toks) else ""
        if typ == tokenize.NAME:
            if s in ("flock", "fcntl"):
                probs.append((CHECK_NAMES[0], line, s))
            if s in ("kill", "killpg", "pkill", "SIGKILL", "killall"):
                probs.append((CHECK_NAMES[1], line, "%s%s" % (prev, s)))
            if s == "sudo":
                probs.append((CHECK_NAMES[2], line, s))
            if s in ("tt_smi", "tt_flash"):
                probs.append((CHECK_NAMES[3], line, s))
            if s in ("system", "popen") and prev == ".":
                probs.append((CHECK_NAMES[4], line, s))
            if s == "shell" and nxt == "=" and i + 2 < len(toks) and toks[i + 2][1] == "True":
                probs.append((CHECK_NAMES[5], line, "shell=True"))
        elif typ == tokenize.STRING:
            body = s.strip("'\"").strip()
            if len(s) < 200:
                head = body.split(" ")[0] if body else ""
                if head == "flock":
                    probs.append((CHECK_NAMES[0], line, body))
                if head in ("kill", "pkill", "killall"):
                    probs.append((CHECK_NAMES[1], line, body))
                if head == "sudo":
                    probs.append((CHECK_NAMES[2], line, body))
                if head in ("tt-smi", "tt-flash", "tt_smi", "tt_flash"):
                    probs.append((CHECK_NAMES[3], line, body))
            if re.search(r"\|\s*grep\s+-q", s):
                probs.append((CHECK_NAMES[6], line, s[:60]))
        elif typ == tokenize.NUMBER and s == "20000":
            if not (name.endswith("ttaw_p5_lib.py") and toks[i - 2][1] == "REAL_PORT"):
                probs.append((CHECK_NAMES[9], line, "20000"))
    if "20000" in src and not name.endswith("ttaw_p5_lib.py"):
        for n, ln in enumerate(src.splitlines(), 1):
            if "20000" in ln:
                probs.append((CHECK_NAMES[9], n, ln.strip()[:80]))
    probs += scan_text(src)
    return probs


def scan_text(src):
    probs = []
    for w in BANNED:
        if w in src:
            probs.append((CHECK_NAMES[7], 0, w))
    m = HOME_RE.search(src)
    if m:
        probs.append((CHECK_NAMES[8], src.count("\n", 0, m.start()) + 1, m.group(0)))
    return probs


def scan_sh(path):
    probs = []
    src = open(path, encoding="utf-8").read()
    for n, ln in enumerate(src.splitlines(), 1):
        code = ln.split("#", 1)[0] if not ln.lstrip().startswith("#!") else ""
        if re.search(r"\bflock\b", code):
            probs.append((CHECK_NAMES[0], n, ln.strip()))
        if re.search(r"\b(?:kill|pkill|killall)\b|SIGKILL", code):
            probs.append((CHECK_NAMES[1], n, ln.strip()))
        if re.search(r"\bsudo\b", code):
            probs.append((CHECK_NAMES[2], n, ln.strip()))
        if re.search(r"tt-smi|tt-flash", code):
            probs.append((CHECK_NAMES[3], n, ln.strip()))
        if re.search(r"\|\s*grep\s+-q", code):
            probs.append((CHECK_NAMES[6], n, ln.strip()))
        if "20000" in ln:
            probs.append((CHECK_NAMES[9], n, ln.strip()))
    probs += scan_text(src)
    return probs


def scan_root(root):
    probs = []
    for rel_path in HARNESS_FILES:
        path = os.path.join(root, rel_path)
        if not os.path.isfile(path):
            probs.append(("source present", 0, rel_path))
            continue
        for p in (scan_sh(path) if rel_path.startswith("bin/") else scan_py(path, rel_path)):
            probs.append((p[0], "%s:%s" % (rel_path, p[1]), p[2]))
    return probs


def sec_static_scan():
    probs = scan_root(REPO)
    for name in CHECK_NAMES:
        mine = [p for p in probs if p[0] == name]
        check(not mine, "static scan of the harness sources: %s" % name, "\n".join("%s  %s" % (p[1], p[2]) for p in mine[:6]))
    check(not [p for p in probs if p[0] == "source present"], "static scan: all six harness sources exist",
          "; ".join(p[2] for p in probs if p[0] == "source present"))
    # the testkit and the three test files obey the same text rules (no coined term, no home-directory literal)
    own = []
    for rel_path in ("scripts/tt/ttaw_p5_testkit.py", "scripts/tt/test_ttaw_p5.py", "scripts/tt/test_ttaw_p5_report.py",
                     "scripts/tt/test_autoware_tt_docs.py"):
        path = os.path.join(REPO, rel_path)
        if os.path.isfile(path):
            own += [(rel_path, p[0], p[2]) for p in scan_text(open(path, encoding="utf-8").read())]
    check(not own, "static scan: the testkit and the test files contain no banned coined term and no home-directory literal",
          "; ".join("%s: %s %s" % o for o in own[:6]))
    # the wrapper
    sh = os.path.join(REPO, "bin", "ttaw-rehearsal")
    check(os.access(sh, os.X_OK), "bin/ttaw-rehearsal is executable")
    r = subprocess.run(["bash", "-n", sh], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(r.returncode == 0, "bash -n bin/ttaw-rehearsal", r.stderr)
    text = open(sh).read()
    for frag in ("set -euo pipefail", "scripts/env.sh", "python3 -B -I", "scripts/tt/ttaw_p5.py"):
        check(frag in text, "wrapper contains `%s`" % frag)
    check('exec python3 -B -I "$REPO/scripts/tt/ttaw_p5.py" "$@"' in text, "wrapper ends with exec python3 -B -I scripts/tt/ttaw_p5.py \"$@\"")
    check(re.search(r"sys\.version_info >= \(3, 8\)", text) is not None, "wrapper checks Python >= 3.8")
    # every harness source starts with the sys.path line of Phase 4 (-I does not put the script directory on sys.path)
    for rel_path in HARNESS_FILES[:5]:
        src = open(os.path.join(REPO, rel_path)).read()
        check("sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))" in src, "%s inserts its own directory into sys.path (needed under -I)" % rel_path)
    # python 3.8 syntax: compile every harness source and every test file
    for rel_path in HARNESS_FILES[:5] + ("scripts/tt/ttaw_p5_testkit.py", "scripts/tt/test_ttaw_p5.py"):
        try:
            compile(open(os.path.join(REPO, rel_path)).read(), rel_path, "exec", dont_inherit=True)
            ok, why = True, ""
        except SyntaxError as exc:
            ok, why = False, str(exc)
        check(ok, "py_compile %s" % rel_path, why)
        src = open(os.path.join(REPO, rel_path)).read()
        try:
            import ast
            ast.parse(src, feature_version=(3, 8))
            ok, why = True, ""
        except SyntaxError as exc:
            ok, why = False, str(exc)
        newer = re.findall(r"\.removeprefix\(|\.removesuffix\(|\bmath\.lcm\b|\bzoneinfo\b|\bint\.bit_count\b|functools\.cache\b", src)
        check(ok and not newer, "%s: Python 3.8 grammar and no 3.9+ library call" % rel_path, why or str(newer))


# =====================================================================================================================
# 2. guards through the real process (the wrapper)
# =====================================================================================================================
def wrapper_env(kit, extra=None, fake=False):
    env = kit.env(extra, fake)
    kit.assert_guard_vars(env)
    return env


def run_wrapper(kit, *args, **kw):
    env = wrapper_env(kit, kw.get("env"), kw.get("fake", False))
    p = subprocess.run(["bash", os.path.join(REPO, "bin", "ttaw-rehearsal")] + list(args), env=env, cwd=REPO, stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=kw.get("timeout", 300))
    return tk.Res(p.returncode, p.stdout, p.stderr)


def sec_guards_no_chip():
    k = tk.Kit("g_nochip", owner=True, hung=False)
    before = {"ttaw": tree(k.ttaw), "dstate": tree(k.dstate), "docker": len(k.docker_calls())}
    nochip = {"AUTOWARE_TT_NO_CHIP": "1"}
    for verb in (["takedown"], ["warm"], ["swap", "planner"], ["run-node", "planner"], ["drive"], ["run"], ["session-end"]):
        r = run_wrapper(k, "--session", "x", *verb, env=nochip)
        check(r.rc == 3 and "AUTOWARE_TT_NO_CHIP" in r.text, "NO_CHIP=1 (through bin/ttaw-rehearsal): `%s` exits 3 and says why" % " ".join(verb), repr(r))
    after = {"ttaw": tree(k.ttaw), "dstate": tree(k.dstate), "docker": len(k.docker_calls())}
    check(before == after, "NO_CHIP=1: the refused chip verbs changed nothing (no file, no docker call, no state)", "%s\n%s" % (before, after))
    check(k.running() == ["tt-model-diffusion-planner-p150-default", "ttaw-aw-viz"], "NO_CHIP=1: the owner's containers still run", str(k.running()))
    r = run_wrapper(k, "plan", "--cycles", "1", env=nochip)
    check(r.rc == 0 and "next:" in r.out, "NO_CHIP=1: plan exits 0 and prints next:", repr(r))
    check(tree(k.ttaw) == before["ttaw"], "NO_CHIP=1: plan wrote nothing")
    r = run_wrapper(k, "--session", "none", "status", env=nochip)
    check(r.rc in (0, 3), "NO_CHIP=1: status runs (exit %s)" % r.rc, repr(r))
    r = k.run("check", "--offline", session="chk1", env=nochip)
    check(r.rc == 0 and "next:" in r.out, "NO_CHIP=1: check --offline (fake) exits 0 and prints next:", repr(r))
    names = set(os.listdir(os.path.join(k.ttaw, "logs"))) if os.path.isdir(os.path.join(k.ttaw, "logs")) else set()
    check(all(n.startswith(("p5_chk1_chk", "ttserve_")) for n in names), "NO_CHIP=1: check --offline wrote only its own check directory", str(sorted(names)))
    check(any(n.startswith("p5_chk1_chk") for n in names), "NO_CHIP=1: check --offline wrote its check directory")
    check(not os.path.exists(k.pending_file()) and not os.path.exists(k.hold_file()), "NO_CHIP=1: no pending file, no HOLD_HEAVY")
    for verb in (["takedown"], ["warm"], ["swap", "planner"], ["run-node", "planner"], ["drive"], ["run"], ["session-end"], ["session-begin"]):
        snap = tree(k.ttaw)
        r = run_wrapper(k, "--session", "x", "--dry-run", *verb, env=nochip)
        check(r.rc == 0 and tree(k.ttaw) == snap, "NO_CHIP=1: `%s --dry-run` exits 0 and writes nothing" % " ".join(verb), repr(r))
    check(k.forbidden_calls() == [] and [c for c in k.docker_calls() if c["forbidden"]] == [], "NO_CHIP=1: no forbidden docker call, no tt-smi, no tt-model")


def sec_guards_fake():
    k = tk.Kit("g_fake", owner=False)
    argv_base = [tk.PY, "-B", "-I", os.path.join(REPO, "scripts", "tt", "ttaw_p5.py")]

    def raw(extra_args, env, cwd=None, verified=False):
        # a call that deliberately breaks the guard keeps AUTOWARE_TT_NO_CHIP=1: it must be refused, and if it were not, no chip verb could run;
        # only a call whose guard variables were asserted to be under the temp root drops it
        env = dict(env)
        if not verified:
            env["AUTOWARE_TT_NO_CHIP"] = "1"
        p = subprocess.run(argv_base + extra_args, env=env, cwd=cwd or REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=120)
        return tk.Res(p.returncode, p.stdout, p.stderr)
    sets = k.sets()
    # --fake without the full temporary guard
    nontmp = "/var/tmp/ttaw-p5-nontmp-%d" % os.getpid()
    for label, over in (("TTAW_HOME outside the temp root", {"TTAW_HOME": nontmp}), ("HOME outside the temp root", {"HOME": "/var/tmp"}),
                        ("TTAW_CHIP_LOCK outside the temp root", {"TTAW_CHIP_LOCK": "/var/tmp/x.lock"}),
                        ("TTAW_STAMP_DIR outside the temp root", {"TTAW_STAMP_DIR": "/var/tmp/stamps"}),
                        ("TTAW_TTM_CACHE_ROOT outside the temp root", {"TTAW_TTM_CACHE_ROOT": "/var/tmp/ttm"}),
                        ("AUTOWARE_TT_TTSERVE missing", {"AUTOWARE_TT_TTSERVE": None})):
        env = k.env(over, True)
        r = raw(["--fake"] + sets + ["check", "--offline"], env)
        check(r.rc == 3, "--fake refused (exit 3) when %s" % label, repr(r))
    check(not os.path.exists(nontmp), "the refused --fake run created nothing at the non-temp TTAW_HOME")
    # AUTOWARE_TT_TTSERVE without --fake
    for verb in (["check", "--offline"], ["session-begin"], ["takedown"], ["--session", "x", "warm"]):
        r = raw(verb, k.env(None, True))
        check(r.rc == 3 and "AUTOWARE_TT_TTSERVE" in r.text, "AUTOWARE_TT_TTSERVE without --fake: `%s` exits 3" % " ".join(verb), repr(r))
    r = raw(["check", "--offline"], k.env({"TTAW_P5_NODE_SCRIPTS": k.nodes, "AUTOWARE_TT_TTSERVE": None}, False))
    check(r.rc == 3 and "TTAW_P5_NODE_SCRIPTS" in r.text, "a fake-only variable (TTAW_P5_NODE_SCRIPTS) without --fake: exit 3", repr(r))
    for var in ("TTAW_P5_RUN_RVIZ_SIM", "TTAW_P5_CLOCK_FILE", "TTAW_P5_FAKE_LOAD1"):
        r = raw(["check", "--offline"], k.env({var: "x", "AUTOWARE_TT_TTSERVE": None}, False))
        check(r.rc == 3 and var in r.text, "fake-only variable %s without --fake: exit 3" % var, repr(r))
    # port 20000 refused
    for m in tk.MODELS:
        s2 = []
        for mm in tk.MODELS:
            s2 += ["--set", "port.%s=%d" % (mm, 20000 if mm == m else k.port)]
        r = raw(["--fake"] + s2 + ["check", "--offline"], k.env(None, True))
        check(r.rc == 3 and "20000" in r.text, "port 20000 for %s refused with exit 3 and the reason" % m, repr(r))
    r = raw(["--fake"] + sets[:-2] + ["check", "--offline"], k.env(None, True))
    check(r.rc == 3, "a model without --set port.<model> refused in a fake session", repr(r))
    r = raw(["--fake", "--set", "port.yolox=80"] + sets[2:] + ["check", "--offline"], k.env(None, True))
    check(r.rc == 3, "a port below 1024 refused in a fake session", repr(r))
    # --set without --fake
    r = raw(["--set", "port.yolox=%d" % k.port, "check", "--offline"], k.env(None, False))
    check(r.rc == 3 and "--fake" in r.text, "--set without --fake refused (a real session uses the committed ini unchanged)", repr(r))
    # docker-static
    dstat = os.path.join(k.root, "docker-static")
    os.makedirs(dstat, exist_ok=True)
    tk.write(os.path.join(dstat, "docker"), open(os.path.join(k.stubs, "docker")).read(), 0o755)
    tk.write(os.path.join(dstat, "ttaw_fakelib.py"), tk.FAKELIB_SRC)
    r = raw(["--fake"] + sets + ["check", "--offline"], k.env({"PATH": dstat + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin")}, True))
    check(r.rc == 3 and "docker-static" in r.text, "a docker that resolves to docker-static is refused in a fake session", repr(r))
    # the real ttserve.sh as the fake server
    r = raw(["--fake"] + sets + ["check", "--offline"], k.env({"AUTOWARE_TT_TTSERVE": os.path.join(REPO, "scripts", "tt", "ttserve.sh")}, True))
    check(r.rc == 3 and "REAL" in r.text, "the real scripts/tt/ttserve.sh as AUTOWARE_TT_TTSERVE is refused", repr(r))
    # the real docker (the shim answers a podman error)
    r = raw(["--fake"] + sets + ["check", "--offline"], k.env({"FAKE_DOCKER_SHIM": "1"}, True))
    check(r.rc == 3 and "docker" in r.text.lower(), "a podman shim docker: the check refuses (exit 3)", repr(r))
    # a good fake session is accepted
    good_env = k.env(None, True)
    k.assert_guard_vars(good_env)
    r = raw(["--fake"] + sets + ["check", "--offline"], good_env, verified=True)
    check(r.rc == 0, "the complete temporary guard is accepted: check --offline exits 0", repr(r))
    check(k.forbidden_calls() == [] and not [c for c in k.docker_calls() if c["forbidden"]], "guard scenarios: no forbidden docker call, no tt-smi, no tt-model")


# =====================================================================================================================
# 3. the full flows
# =====================================================================================================================
SEG_STEPWISE = ("server_stop_s", "chip_release_s", "tt_model_stop_s", "total_stop_s", "gap_stop_to_start_s", "start_cli_s", "start_to_health_s",
                "pre_spawn_s", "lock_wait_s", "preflight_s", "serve_s", "container_to_startup_s", "start_excl_lock_s", "gap_start_to_smoke_s",
                "first_request_s", "swap_total_s")
SEG_ENTRY_NULL = ("server_stop_s", "chip_release_s", "tt_model_stop_s", "total_stop_s", "gap_stop_to_start_s")
ARTIFACTS = ("session.json", "events.jsonl", "orchestrator.log", "commands.txt", "deviations.txt", "check.json", "check.txt", "owner_stopped.txt",
             "chain_pins.json", "warm_summary.json", "owner/viz_inspect.json", "owner/planner_inspect.json", "owner/viz_top.txt",
             "restore/health.json", "restore/run_rviz_sim.console.txt")


def planned(cycles, side):
    out = ["takedown"] + ["warm.%s" % m for m in MODS]
    for c in range(1, cycles + 1):
        for m in MODS:
            out += ["c%d.%s.swap" % (c, m), "c%d.%s.node" % (c, m)]
    if side:
        out += ["side.bevformer-fast.swap", "side.bevformer-fast.node"]
    return out + ["final.stop", "restore"]


def flow_checks(label, res, cycles, side, hung):
    k, sid, r = res["kit"], res["sid"], res["res"]
    S = k.sdir(sid)
    recs = k.steps(sid)
    check(r.rc == 0, "%s: exit 0" % label, repr(r))
    for a in ARTIFACTS:
        check(os.path.isfile(os.path.join(S, a)), "%s: artifact %s exists" % (label, a))
    for d in ("steps", "console", "serve", "nodes", "owner", "restore"):
        check(os.path.isdir(os.path.join(S, d)), "%s: directory %s/ exists" % (label, d))
    want = planned(cycles, side)
    got = ids(recs)
    check(sorted(got) == sorted(want), "%s: exactly one step record per planned step (%d records)" % (label, len(want)),
          "missing %s\nextra %s" % (sorted(set(want) - set(got)), sorted(set(got) - set(want))))
    check(all(r_["attempt"] == 1 for r_ in recs) and all(r_["status"] == "ok" for r_ in recs), "%s: every step is attempt 1 and ok" % label,
          str([(r_["step_id"], r_["attempt"], r_["status"]) for r_ in recs if r_["attempt"] != 1 or r_["status"] != "ok"]))
    check(recs and recs[-1]["step_id"] == "restore" and ids(recs)[-2] == "final.stop", "%s: final.stop then restore are the last two records" % label, str(got[-3:]))
    seqs = [r_["seq"] for r_ in recs]
    check(seqs == sorted(seqs) and len(set(seqs)) == len(seqs), "%s: step sequence numbers are unique and ascending" % label)
    check(all(r_.get("fake") is True for r_ in recs) and k.session(sid).get("fake") is True, "%s: session.json and every step record say fake=true" % label)
    # swaps
    swaps = [r_ for r_ in recs if r_["kind"] in ("swap", "entry") and r_["step_id"].endswith(".swap")]
    entries = [r_ for r_ in swaps if r_["kind"] == "entry"]
    check([r_["step_id"] for r_ in entries] == ["c1.planner.swap"], "%s: only cycle 1 planner is an entry (no incumbent)" % label, str(ids(entries)))
    e = first(recs, "c1.planner.swap")
    check(e["from"] is None and all(e["segments"].get(n) is None for n in SEG_ENTRY_NULL), "%s: the entry has from null and the stop segments null" % label, str(e["segments"]))
    check(all("no incumbent" in (e["reasons"].get(n) or "") for n in SEG_ENTRY_NULL), "%s: every null stop segment of the entry says `no incumbent`" % label, str(e["reasons"]))
    check(e["state_old"] is None and e["stop"] is None, "%s: the entry has no old state and no stop" % label)
    exp_n = cycles * 5 - 1 + (1 if side else 0)
    check(len([r_ for r_ in swaps if r_["kind"] == "swap"]) == exp_n, "%s: %d swaps (every cycle swaps five times, cycle 1 starts with an entry)" % (label, exp_n))
    order_ok = True
    for c in range(1, cycles + 1):
        for i, m in enumerate(MODS):
            rec = first(recs, "c%d.%s.swap" % (c, m))
            frm = (rec["from"] or {}).get("module")
            want_from = MODS[i - 1] if i else (MODS[-1] if c > 1 else None)
            if frm != want_from or rec["to"]["module"] != m or rec["to"]["container"] != CONTAINERS[m]:
                order_ok = False
    check(order_ok, "%s: the order is planner, centerpoint, yolox, bevdet, bevformer every cycle (from/to modules and containers)" % label)
    bad_seg, bad_id, bad_x, bad_calls, bad_stamp = [], [], [], [], []
    for rec in swaps:
        sid_ = rec["step_id"]
        seg = rec["segments"]
        if sid_.startswith("side."):
            continue
        need = SEG_STEPWISE if rec["kind"] == "swap" else tuple(n for n in SEG_STEPWISE if n not in SEG_ENTRY_NULL)
        miss = [n for n in need if seg.get(n) is None]
        if miss:
            bad_seg.append((sid_, miss))
        calls = rec["calls"]
        names = [c_["name"] for c_ in calls]
        exp_names = (["down"] if rec["kind"] == "swap" else []) + ["up_start", "up_smoke"]
        if names != exp_names:
            bad_calls.append((sid_, names))
            continue
        tails = [cli_tail(c_["argv"]) for c_ in calls]
        spec = rec["to"]["spec"]
        exp = ([["down", rec["from"]["spec"]]] if rec["kind"] == "swap" else []) + [["up", spec, "--no-request"], ["up", spec]]
        if tails != exp:
            bad_calls.append((sid_, tails))
        walls = [c_["t1"] - c_["t0"] for c_ in calls]
        gaps = [calls[i + 1]["t0"] - calls[i]["t1"] for i in range(len(calls) - 1)]
        if abs(seg["swap_total_s"] - (calls[-1]["t1"] - calls[0]["t0"])) > 0.002 or abs(seg["swap_total_s"] - (sum(walls) + sum(gaps))) > 0.004:
            bad_id.append((sid_, seg["swap_total_s"], sum(walls) + sum(gaps)))
        cc = rec["cross_checks"]
        if cc.get("ok") is not True or abs(cc.get("health_vs_serve_end_s", 99)) > 4.0:
            bad_x.append((sid_, cc))
        if not all(os.path.isfile(os.path.join(S, c_["console"])) for c_ in calls):
            bad_stamp.append(sid_)
    check(not bad_seg, "%s: every segment of every swap is non-null (entry: the stop segments excepted)" % label, str(bad_seg[:4]))
    check(not bad_calls, "%s: each swap runs down <from>, then up <to> --no-request, then up <to> (argv of the three CLI calls)" % label, str(bad_calls[:3]))
    check(not bad_id, "%s: swap_total_s = last t1 - first t0 = call walls + gaps (identity)" % label, str(bad_id[:3]))
    check(not bad_x, "%s: health_vs_serve_end_s cross-check agrees within 4 s in every cell" % label, str(bad_x[:2]))
    check(not bad_stamp, "%s: every swap call has its console file" % label, str(bad_stamp[:3]))
    # ttserve ledger: one start and one smoke per swap, the stops
    tl = k.ledger("ttserve")
    verbs = [c["argv"][0] for c in tl if c["argv"] and c["argv"][0] != "__holder"]
    n_swaps = len(swaps)
    # starts = the Kit's simulated owner start (1) + five warm boots + one per swap + the planner start of the restore (1)
    check(verbs.count("start") == 1 + 5 + n_swaps + 1 and verbs.count("smoke") == 5 + n_swaps,
          "%s: exactly one start and one smoke per swap and per warm boot: %d starts (owner stub, warm, swaps, restore), %d smokes" % (label, 7 + n_swaps, 5 + n_swaps),
          "starts %d smokes %d stops %d (swaps %d)" % (verbs.count("start"), verbs.count("smoke"), verbs.count("stop"), n_swaps))
    exp_stops = 1 + 5 + (n_swaps - 1 + (0 if side else 0)) + 1
    check(verbs.count("stop") == exp_stops, "%s: %d stops (owner planner, five warm boots, every swap but the entry, the final stop)" % (label, exp_stops),
          "stops %d" % verbs.count("stop"))
    check(all(v in TTSERVE_VERBS for v in verbs), "%s: the fake ttserve was called with start|smoke|stop|status only" % label, str(sorted(set(verbs))))
    # state copies after start and after stop
    sd = os.path.join(S, "serve")
    dirs = sorted(os.listdir(sd)) if os.path.isdir(sd) else []
    check(all(os.path.isfile(os.path.join(sd, d, "after_start.state")) or os.path.isfile(os.path.join(sd, d, "after_stop.state")) for d in dirs),
          "%s: every serve directory holds a state copy" % label)
    swap_new = [r_["state_new"]["file"] for r_ in swaps]
    check(all(f and os.path.isfile(os.path.join(S, f)) for f in swap_new), "%s: the state file is copied after every start (state_new.file)" % label, str(swap_new[:3]))
    swap_old = [r_["state_old"]["file"] for r_ in swaps if r_["kind"] == "swap"]
    check(all(f and os.path.isfile(os.path.join(S, f)) and os.path.isfile(os.path.join(os.path.dirname(os.path.join(S, f)), "stop.log")) for f in swap_old),
          "%s: the state file and the stop log are copied after every stop" % label, str(swap_old[:3]))
    check(all(os.path.isfile(os.path.join(sd, d, "bench.json")) for d in dirs if os.path.isfile(os.path.join(sd, d, "after_start.state")) and
              os.path.isfile(os.path.join(sd, d, "after_stop.state")) and d.split(".")[0] in [CONTAINERS[m] for m in MODS]),
          "%s: bench.json is copied into the serve directory of every measured server" % label)
    ph = [tk.read(os.path.join(sd, d, "after_stop.state")) for d in dirs if os.path.isfile(os.path.join(sd, d, "after_stop.state"))]
    check(all("phase=exited" in t and "t_exit=" in t for t in ph), "%s: every after_stop.state says phase=exited with a t_exit" % label)
    # consoles
    cons = os.path.join(S, "console")
    bad = []
    for n in sorted(os.listdir(cons)):
        ok, lines = stamps_ok(tk.read(os.path.join(cons, n)))
        if not ok:
            bad.append((n, lines))
    check(not bad, "%s: every console file is line-stamped (+seconds on every line)" % label, str(bad[:2]))
    check(len(os.listdir(cons)) >= len(want) - 2, "%s: a console file per call (%d files)" % (label, len(os.listdir(cons))))
    # side swap
    if side:
        sw = first(recs, "side.bevformer-fast.swap")
        check(sw["via"] == "switch" and [c_["name"] for c_ in sw["calls"]] == ["switch"], "%s: the side swap is one `switch` call" % label, str(sw["calls"]))
        check(cli_tail(sw["calls"][0]["argv"]) == ["switch", "bevformer:fast", "--yes"], "%s: the side swap argv is `switch bevformer:fast --yes`" % label)
        sg = sw["segments"]
        check(sg["chip_release_s"] is not None and sg["start_to_health_s"] is not None and sg["swap_total_s"] is not None and sg["first_request_s"] is None,
              "%s: side swap: chip_release_s, start_to_health_s, swap_total_s set; first_request_s null" % label, str(sg))
        check("not separable inside switch" in (sw["reasons"].get("first_request_s") or ""), "%s: side swap: first_request_s says why it is null" % label)
        check(sw["from"]["spec"] == "bevformer:accurate" and sw["to"]["spec"] == "bevformer:fast", "%s: side swap goes accurate -> fast" % label)
        nd = first(recs, "side.bevformer-fast.node")
        check("--server-url http://tt-model-bevformer-p150-fast:%d" % k.port in " ".join(nd["calls"][0]["argv"]) and "-accurate" not in " ".join(nd["calls"][1]["argv"]),
              "%s: the side node run uses the -fast URL" % label, str(nd["calls"]))
    # HOLD_HEAVY, restore, owner
    flags = [(e_["name"], e_["value"]) for e_ in k.events(sid) if e_.get("ev") == "flag"]
    check(("hold_created", True) in flags and ("hold_created", False) in flags and flags.index(("hold_created", True)) < flags.index(("hold_created", False)),
          "%s: HOLD_HEAVY was created, then released (flag events)" % label, str(flags))
    check(not os.path.exists(k.hold_file()), "%s: HOLD_HEAVY is gone at the end" % label)
    check(not os.path.exists(k.pending_file()), "%s: p5_RESTORE_PENDING.txt is cleared after the verified restore" % label)
    check(len([r_ for r_ in recs if r_["step_id"] == "restore"]) == 1 and len(k.ledger("rviz")) == 1, "%s: the restore ran exactly once (one restore record, one run_rviz_sim call)" % label,
          str(len(k.ledger("rviz"))))
    t_restore = first(recs, "restore")["calls"][0]["t0"]
    last_other = max(c_["t1"] for r_ in recs if r_["step_id"] != "restore" for c_ in (r_.get("calls") or []))
    check(t_restore >= last_other, "%s: the restore started after every other call ended (restore last)" % label, "%s < %s" % (t_restore, last_other))
    rv = k.ledger("rviz")[0]
    check(rv["argv"] == ["--backend", "tt", "--traffic", k.traffic, "--ped-speed", k.ped], "%s: the restore re-uses the recorded --traffic and --ped-speed" % label, str(rv["argv"]))
    check(rv["env"]["DISPLAY"] == ":1" and rv["env"]["TTAW_CHIP_LOCK"] == k.lock, "%s: the restore carries DISPLAY and the same TTAW_CHIP_LOCK" % label, str(rv["env"]))
    health = tk.jload(os.path.join(S, "restore", "health.json"), {})
    check(health.get("verified") is True and health.get("planner_health") == "ok" and health.get("viz_up") is True, "%s: restore/health.json is verified" % label, str(health)[:300])
    procs = health.get("viz_processes") or {}
    check(all(procs.get(p_) for p_ in ("rviz2", "autoware_diffusion_planner_node", "snap_initialpose.py", "rviz_assist.py")), "%s: the four processes are back in ttaw-aw-viz" % label, str(procs))
    check(k.running() == [CONTAINERS["planner"], "ttaw-aw-viz"], "%s: the owner's stack runs again and nothing else (no tt-model, no node container)" % label, str(k.running()))
    sj = k.session(sid)
    check(sj["flags"].get("restore_done") is True and sj["flags"].get("restore_pending") is False and sj["exit_code"] == 0 and sj["t_exclusive_start"] and sj["t_exclusive_end"],
          "%s: session.json: restore_done, exit_code 0, exclusive start and end recorded" % label, str(sj.get("flags")))
    check(r.out.rstrip().splitlines()[-1].startswith("OWNER ACTION NEEDED") and "exclusive chip use lasted" in r.out, "%s: the last lines say OWNER ACTION NEEDED; exclusive use is printed" % label, r.out[-600:])
    check("next:" in r.out, "%s: the run prints a next: line" % label)
    # the drive step records of the owner and the docker calls
    dstops = [c["argv"] for c in k.docker_calls() if c["argv"][:1] == ["stop"]]
    check(dstops == [["stop", "-t", "30", "ttaw-aw-viz"]], "%s: the only `docker stop` is -t 30 ttaw-aw-viz" % label, str(dstops))
    check(not [c for c in k.docker_calls() if c["forbidden"]] and k.forbidden_calls() == [], "%s: no forbidden docker verb, no tt-smi, no tt-model call" % label)
    td = first(recs, "takedown")
    check(td["viz"].get("stopped") is True and td["planner"]["verdict"] == "stopped" and td["planner"]["fallback"] is False, "%s: the take-down stopped RViz first, then the planner (no fallback)" % label, str(td["viz"]) + str(td["planner"])[:200])
    check(td["calls"][0]["name"] == "docker_stop_viz" and td["calls"][1]["name"] == "down_planner" and "--include-foreign" in td["calls"][1]["argv"], "%s: take-down order: viz first, then down diffusion-planner --include-foreign" % label)
    dev = tk.read(os.path.join(S, "deviations.txt")) if os.path.isfile(os.path.join(S, "deviations.txt")) else ""
    if hung:
        check("planner server was NOT clean" in dev and sj["flags"] is not None, "%s: the hung planner's unclean stop is a deviation (an event, not scored)" % label, dev)
        check(td["planner"]["clean"] is False and td["planner"]["mesh_reset"] is True, "%s: the take-down record says the stop was not clean with a mesh reset" % label)
    else:
        check("NOT clean" not in dev and td["planner"]["clean"] is True, "%s: a healthy owner planner stops clean (no unclean deviation)" % label, dev)
    # the ledger of every harness call: allow-list and port 20000
    evs = [e_ for e_ in k.events(sid) if e_.get("ev") == "call"]
    bad_led = []
    for e_ in evs:
        a = e_["argv"]
        base = os.path.basename(a[0])
        if base in ("python3", "python"):
            if a[1:3] != ["-B", "-I"]:
                bad_led.append(a)
            elif os.path.basename(a[3]) == "autoware_tt.py":
                v = cli_tail(a)
                if not v or v[0] not in CLI_VERBS:
                    bad_led.append(a)
            elif os.path.basename(a[3]) not in ("make_tt_bevdet_param.py", "make_tt_bevformer_param.py"):
                bad_led.append(a)
        elif base == "docker":
            if a[1] not in ("stop", "rm", "exec"):
                bad_led.append(a)
            elif a[1] == "exec" and a[2:] != ["ttaw-aw-viz", "ps", "-eo", "args"]:
                bad_led.append(a)
        elif base not in NODE_SCRIPTS + ("run_planning_sim.sh", "run_logging_p3.sh"):
            bad_led.append(a)
    check(evs and not bad_led, "%s: the ledger (events.jsonl) holds only allow-listed calls: python3 -B -I of the CLI and the param makers, docker stop/rm/exec ps, node scripts, the restore" % label, str(bad_led[:3]))
    check("20000" not in json.dumps([e_["argv"] for e_ in evs]) and "20000" not in json.dumps(k.ledger("ttserve")) and "20000" not in json.dumps(k.docker_calls()),
          "%s: port 20000 never appears in a call of the session" % label)
    check(all(c["argv"][0] in DOCKER_VERBS_CLI for c in k.docker_calls()), "%s: every docker verb that reached the stub is on the read-only or stop/rm list" % label,
          str(sorted(set(c["argv"][0] for c in k.docker_calls()))))
    # warm is judged per profile the plan SERVES: centerpoint and bevformer stay PARTIAL as packages (tiny and fast are never warmed), which
    # is not a deviation and not a cache_not_warm cell; only the side swap serves a profile (fast) that has no warm record
    flagged = sorted(r_["step_id"] for r_ in recs if (r_.get("quality") or {}).get("cache_not_warm"))
    want_flag = ["side.bevformer-fast.node", "side.bevformer-fast.swap"] if side else []
    check(flagged == want_flag, "%s: cache_not_warm is set on %s only (a PARTIAL package whose served profile is recorded is warm)" % (label, want_flag or "no cell"), str(flagged))
    check("not warm" not in dev.lower() and "not_warm" not in dev.lower() and "[numeric]" not in dev, "%s: no 'not warm' deviation and no [numeric] deviation after a correct warm step" % label, dev)
    ws = tk.jload(os.path.join(S, "warm_summary.json"), {})
    sv = ws.get("served") or {}
    check(sv.get("centerpoint", {}).get("verdict") == "PARTIAL" and sv["centerpoint"]["profile"] == "base" and sv["centerpoint"]["warm"] is True and sv["centerpoint"]["recorded_profiles"] == ["base"],
          "%s: warm_summary.json: centerpoint is PARTIAL as a package, its served profile base is recorded, so it is warm for the plan" % label, json.dumps(sv.get("centerpoint")))
    check(sv.get("bevformer", {}).get("verdict") == "PARTIAL" and sv["bevformer"]["profile"] == "accurate" and sv["bevformer"]["warm"] is True,
          "%s: warm_summary.json: bevformer is PARTIAL as a package, its served profile accurate is recorded, so it is warm for the plan" % label, json.dumps(sv.get("bevformer")))
    check(sv.get("bevformer-fast", {}).get("profile") == "fast" and sv["bevformer-fast"]["warm"] is False, "%s: warm_summary.json: the side profile fast has no record, not warm" % label, json.dumps(sv.get("bevformer-fast")))
    check(ws.get("not_warm_after") == [], "%s: warm_summary.json: not_warm_after is empty for the five planned modules" % label, str(ws.get("not_warm_after")))
    check("is PARTIAL as a package" in k.orch(sid) and "no deviation" in k.orch(sid), "%s: orchestrator.log says a PARTIAL package with the served profile recorded is no deviation" % label)


def job_warm_skip(name):
    """`warm --skip` on caches that are not warm: the judgement per served profile is not blind (numeric deviations and cache_not_warm stay)."""
    def fn():
        k = tk.Kit(name, hung=False)
        out = {"kit": k, "sid": name, "runs": {}}

        def go(label, *args):
            out["runs"][label] = k.run(*args, session=name)
        go("begin", "session-begin", "--cycles", "1", "--side-swap", "no")
        go("takedown", "takedown")
        go("warm", "warm", "--skip")
        go("swap_planner", "swap", "planner")
        go("swap_centerpoint", "swap", "centerpoint")
        go("end", "session-end")
        return out
    return fn


def sec_warm_judgement():
    import ttaw_p5 as p5
    wf = p5.warm_for_profile
    check(wf({"verdict": "WARM"}, "base") is True, "warm_for_profile: WARM is warm")
    check(wf({"verdict": "PARTIAL", "record": {"profiles": {"base": {}}}}, "base") is True, "warm_for_profile: PARTIAL with the served profile recorded is warm for it")
    check(wf({"verdict": "PARTIAL", "record": {"profiles": {"base": {}}}}, "tiny") is False, "warm_for_profile: PARTIAL without the profile is not warm for that profile")
    check(wf({"verdict": "PARTIAL", "record": None}, "base") is False and wf({"verdict": "PARTIAL"}, "base") is False, "warm_for_profile: PARTIAL without a record is not warm")
    check(all(wf({"verdict": v, "record": {"profiles": {"base": {}}}}, "base") is False for v in ("COLD", "UNRECORDED", "STALE", None)),
          "warm_for_profile: COLD, UNRECORDED, STALE and no verdict are never warm, even with a profile listed")
    check(wf(None, "base") is False and wf({"verdict": "PARTIAL", "record": {"profiles": {"base": {}}}}, None) is False, "warm_for_profile: no entry or no profile is not warm")
    res = R("warmskip")
    if res:
        k, sid, runs = res["kit"], res["sid"], res["runs"]
        check(all(runs[x].rc == 0 for x in ("begin", "takedown", "warm", "swap_planner", "swap_centerpoint", "end")), "warm --skip walk: every verb exits 0", str(dict((x, runs[x].rc) for x in runs)))
        dev = tk.read(os.path.join(k.sdir(sid), "deviations.txt"))
        check(dev.count("[numeric] --skip:") == 5, "warm --skip on caches that are not warm: one [numeric] deviation per module", dev)
        ws = tk.jload(os.path.join(k.sdir(sid), "warm_summary.json"), {})
        check(ws.get("not_warm_after") == sorted(["diffusion-planner", "centerpoint", "yolox", "bevdet", "bevformer"]) and all(not v["warm"] for v in (ws.get("served") or {}).values()),
              "warm --skip: warm_summary.json judges every served profile not warm", json.dumps(ws.get("served"))[:300])
        warm = [x for x in k.steps(sid) if x["kind"] == "warm"]
        check(len(warm) == 5 and all(x["skipped"] and x["quality"]["cache_not_warm"] is True for x in warm), "warm --skip: the five warm records are skipped and flagged cache_not_warm")
        sw = [x for x in k.steps(sid) if x["step_id"] in ("c1.planner.swap", "c1.centerpoint.swap")]
        check(len(sw) == 2 and all(x["quality"]["cache_not_warm"] is True for x in sw), "warm --skip: the swap cells that followed carry cache_not_warm", str([(x["step_id"], x["quality"]) for x in sw]))


def sec_flow_cycles3():
    res = R("flow3")
    if res:
        flow_checks("run --cycles 3 (hung owner)", res, 3, True, True)
        k, sid = res["kit"], res["sid"]
        recs = k.steps(sid)
        nodes = [r_ for r_ in recs if r_["kind"] == "node"]
        check(len(nodes) == 16 and all(r_["status"] == "ok" for r_ in nodes), "cycles 3: 15 cycle node runs plus the side node run, all ok", str(len(nodes)))
        check(all((r_["gpu_hidden"] or {}).get("verdict") == "PASS" for r_ in nodes), "cycles 3: every node run has gpu_hidden PASS (provenance + live inspect + nvidia-smi)")
        check(all(r_["timings"].get("node_ready_s") is not None and r_["timings"].get("swap_to_node_ready_s") is not None for r_ in nodes), "cycles 3: node_ready_s and swap_to_node_ready_s are set for every node run")
        modes = dict((r_["module"], r_["mode"]) for r_ in nodes)
        check(modes == {"planner": "integrated", "centerpoint": "integrated", "yolox": "replay", "bevdet": "replay", "bevformer": "replay", "bevformer-fast": "replay"},
              "cycles 3: planner and centerpoint integrated, yolox bevdet bevformer bag replay", str(modes))
        by = by_id(recs)
        check(all(len(by.get("warm.%s" % m, [])) == 1 for m in MODS), "cycles 3: one warm record per module")
        ws = tk.jload(os.path.join(k.sdir(sid), "warm_summary.json"), {})
        check(set(ws.get("before", {})) >= {"diffusion-planner", "yolox"}, "cycles 3: warm_summary.json holds the cache verdicts before and after", str(ws)[:200])
        tk_ = [r_ for r_ in recs if r_["step_id"].startswith("c3.")]
        check(len(tk_) == 10, "cycles 3: cycle 3 has ten step records")


def sec_flow_cycles1():
    res = R("flow1")
    if res:
        flow_checks("run --cycles 1 --side-swap no (healthy owner)", res, 1, False, False)
        k, sid = res["kit"], res["sid"]
        dev = tk.read(os.path.join(k.sdir(sid), "deviations.txt"))
        check("--side-swap no" in dev, "cycles 1: --side-swap no is a deviation line", dev)


# =====================================================================================================================
# 4. failure injection
# =====================================================================================================================
def end_state_ok(res, label, restored=True):
    k, sid = res["kit"], res["sid"]
    sj = k.session(sid)
    if restored:
        check(sj["flags"].get("restore_done") is True and not os.path.exists(k.pending_file()) and k.running() == [CONTAINERS["planner"], "ttaw-aw-viz"],
              "%s: the owner's stack is restored (flag, no pending file, planner server and RViz running again)" % label, "%s %s" % (sj.get("flags"), k.running()))
        check(not os.path.exists(k.hold_file()), "%s: HOLD_HEAVY released" % label)


def sec_fail_up_rc4():
    res = R("rc4")
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    recs = k.steps(sid)
    a1, a2 = k.step(sid, "c1.planner.swap", 1), k.step(sid, "c1.planner.swap", 2)
    check(r.rc == 0, "up rc 4 then ok: the run still exits 0", repr(r))
    check(a1 and a1["status"] == "infra_failed" and a2 and a2["status"] == "ok", "up rc 4 (READY, network attach failed): attempt 1 infra_failed, attempt 2 ok",
          str([(x["step_id"], x["attempt"], x["status"]) for x in recs if x["step_id"] == "c1.planner.swap"]))
    check(a1 and "network attach" in json.dumps(a1["reasons"]).lower(), "up rc 4: the failure text names the network attach and the manual command", json.dumps(a1["reasons"] if a1 else {}))
    check(a1 and call_named(a1, "up_start")["rc"] == 4, "up rc 4: the CLI exit code 4 is recorded in the call")
    check(a2 and a2["kind"] == "swap" and a2["from"]["module"] == "planner", "up rc 4: the retry stops the server that was READY but not attached (a swap from the target itself)", str(a2 and a2["from"]))
    first_run = [x for x in recs if x["step_id"] == "c1.planner.swap" and x["status"] in ("ok", "bad_result")]
    check(len(first_run) == 1 and first_run[0]["attempt"] == 2, "up rc 4: the first COMPLETED attempt is the run (attempt 2); the failed one is kept", str(len(first_run)))
    end_state_ok(res, "up rc 4")


def sec_fail_start_twice():
    res = R("start2")
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    recs = k.steps(sid)
    att = [(x["attempt"], x["status"]) for x in recs if x["step_id"] == "c1.planner.swap" and x["status"] != "not_run"]
    check(r.rc == 6, "start rc 1 twice in a row: exit 6", repr(r))
    check(att == [(1, "infra_failed"), (2, "infra_failed")], "start rc 1 twice: two infra_failed attempts of the same step", str(att))
    check("two infrastructure failures in a row" in r.err, "start rc 1 twice: the message says two infrastructure failures in a row", r.err[-300:])
    nr = [x for x in recs if x["status"] == "not_run"]
    check(len(nr) >= 9 and all((x["reasons"].get("not_run") or "").startswith("the stage stopped (exit 6)") for x in nr), "start rc 1 twice: every later planned step is an explicit not_run with the reason", str(len(nr)))
    check(first(recs, "restore") and first(recs, "restore")["status"] == "ok", "start rc 1 twice: the restore ran (exit 6 is restored)")
    end_state_ok(res, "start rc 1 twice")
    check(r.out.rstrip().splitlines()[-1].startswith("OWNER ACTION NEEDED"), "start rc 1 twice: the last console lines are OWNER ACTION NEEDED")


def sec_fail_node_refusal():
    res = R("noderefuse")
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    recs = k.steps(sid)
    a1, a2 = k.step(sid, "c1.yolox.node", 1), k.step(sid, "c1.yolox.node", 2)
    check(r.rc == 0, "node refusal rc 3 then ok: exit 0", repr(r))
    check(a1 and a1["status"] == "infra_failed" and a2 and a2["status"] == "ok", "node refusal rc 3: retried once (attempt 1 infra_failed, attempt 2 ok)",
          str([(x["attempt"], x["status"]) for x in recs if x["step_id"] == "c1.yolox.node"]))
    check(a1 and a1["rc"] == 3, "node refusal: the script's rc 3 is recorded")
    check(not k.step(sid, "c1.yolox.node", 3), "node refusal: exactly one retry (no attempt 3)")
    check(a2 and a2["timings"]["gap_swap_to_node_s"] > a1["timings"]["gap_swap_to_node_s"] if a1 and a2 and a1["timings"].get("gap_swap_to_node_s") is not None else True,
          "node refusal: the retry records the larger gap since the swap")
    end_state_ok(res, "node refusal")


def sec_fail_distance_only():
    res = R("distance")
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    recs = k.steps(sid)
    pn = [x for x in recs if x["step_id"] == "c1.planner.node"]
    check(r.rc == 1, "planner DISTANCE_ONLY (script exit 1): the run exits 1 (done, a bad_result kept)", repr(r))
    check(len(pn) == 1 and pn[0]["status"] == "bad_result", "DISTANCE_ONLY: status bad_result and never retried (one attempt)", str([(x["attempt"], x["status"]) for x in pn]))
    m = pn[0]["metrics"] if pn else {}
    check(m.get("criterion") == "DISTANCE_ONLY" and m.get("trajectory_period_ms", {}).get("p99") is not None and m.get("inference_time_ms", {}).get("median") is not None,
          "DISTANCE_ONLY: the numbers are kept (criterion, trajectory period p99, inference median)", str(m)[:300])
    check(all(x["status"] == "ok" for x in recs if x["step_id"] != "c1.planner.node"), "DISTANCE_ONLY: every other step is ok (the cycle went on)")
    end_state_ok(res, "DISTANCE_ONLY")
    check("Phase 4" not in tk.read(os.path.join(k.sdir(sid), "deviations.txt")), "DISTANCE_ONLY: not a Phase 4 defect")


def sec_fail_unclean_stop():
    res = R("unclean")
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    recs = k.steps(sid)
    sw = k.step(sid, "c1.bevdet.swap", 1)      # the swap away from yolox stops tt-model-yolox
    check(r.rc == 0, "'NOT clean' stop in a cycle: the run exits 0 (a flag, not a failure)", repr(r))
    check(sw["status"] == "ok" and sw["stop"]["clean"] is False and sw["quality"]["unclean_stop"] is True, "'NOT clean' stop: the swap is ok, stop.clean false, quality.unclean_stop true",
          str(sw["stop"]))
    check(sw["stop"]["mesh_reset"] is True, "'NOT clean' stop: the mesh reset is recorded")
    check(not k.step(sid, "c1.bevdet.swap", 2), "'NOT clean' stop: not retried")
    sdir = os.path.join(k.sdir(sid), os.path.dirname(sw["state_old"]["file"]))
    check("NOT clean" in tk.read(os.path.join(sdir, "stop.log")) or "mesh reset" in tk.read(os.path.join(sdir, "stop.log")), "'NOT clean' stop: the stop log is attached in the serve directory")
    others = [x for x in recs if x["kind"] == "swap" and x["step_id"] != "c1.bevdet.swap"]
    check(all(x["stop"]["clean"] is True for x in others), "'NOT clean' stop: the other stops are clean")
    end_state_ok(res, "'NOT clean' stop")


def sec_fail_boot_after_unclean():
    res = R("pin")
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    recs = k.steps(sid)
    check(r.rc == 7, "first boot after an unclean stop fails ('could only pin N of M pages'): exit 7", repr(r))
    check("OWNER ACTION NEEDED" in r.out and "host reboot" in r.out, "exit 7: the final lines say OWNER ACTION NEEDED and that a host reboot may be required", r.out[-700:])
    check(sum(1 for x in recs if x["step_id"].startswith("warm.") and x["status"] in ("infra_failed",)) <= 1 and not any(x["step_id"].startswith("c1.") and x["status"] in ("ok", "infra_failed") for x in recs),
          "exit 7: no retry loop on a possibly wedged chip (one failed warm boot, nothing started after it)", str([(x["step_id"], x["status"]) for x in recs]))
    starts = [c for c in k.ledger("ttserve") if c["argv"][:1] == ["start"]]
    check(len(starts) == 3, "exit 7: exactly one start attempt after the take-down (plus the owner stub's own start and the restore's planner start)", str(len(starts)))
    rr = k.steps(sid)
    check([x for x in rr if x["step_id"] == "restore"] and len([x for x in rr if x["step_id"] == "restore"]) == 1, "exit 7: one restore attempt")
    sj = k.session(sid)
    check(sj["flags"].get("planner_stop_unclean") is True, "exit 7: planner_stop_unclean was set by the take-down", str(sj["flags"]))
    check("host reboot" in r.out.rstrip().splitlines()[-1] or any("host reboot" in ln for ln in r.out.splitlines()[-4:]), "exit 7: the reboot hint is among the last console lines")


def sec_lock_queue():
    res = R("lockwait")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        sw = k.step(sid, "c1.planner.swap", 1)
        seg = sw["segments"]
        check(r.rc == 0 and sw["status"] == "ok", "lock wait inside the start call: the swap is ok, exit 0", repr(r))
        check(seg["lock_wait_s"] is not None and 5.5 < seg["lock_wait_s"] < 9.0, "lock wait: lock_wait_s is recorded (about 6 s)", str(seg["lock_wait_s"]))
        check(abs(seg["start_excl_lock_s"] - (seg["start_to_health_s"] - seg["lock_wait_s"])) < 0.01, "lock wait: start_excl_lock_s = start_to_health_s - lock_wait_s", str(seg))
        check(sw["quality"]["lock_waited"] is True and any("pure-swap statistics" in n for n in sw["quality"]["notes"]), "lock wait: the cell is flagged lock_waited and says it leaves the pure-swap statistics")
        check(sw["quality"]["late_ready"] is False, "lock wait: not a late_ready (the start call itself waited)")
    # ---- a boot that outlives the wait of the start call: the real script lets it continue under the lock (phase serving)
    res = R("pending")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        sw = k.step(sid, "c1.centerpoint.swap", 1)
        starts = [c for c in k.ledger("ttserve") if c["argv"][:1] == ["start"] and c["argv"][1:2] == ["centerpoint-p150"]]
        check(r.rc == 0 and sw["status"] == "ok", "boot that outlives the wait (rc 4, phase serving): the swap becomes ok when READY comes later, exit 0", repr(r))
        check(len(starts) == 2, "outliving boot: exactly ONE start call for the swap (plus the warm boot's)", str([c["argv"] for c in starts]))
        check(call_named(sw, "up_start")["rc"] == 4, "outliving boot: the start call returned the CLI exit code 4 while the holder was booting")
        check(sw["quality"]["late_ready"] is True, "outliving boot: quality.late_ready is set")
        check(sw["segments"]["start_to_health_s"] is not None and sw["segments"]["start_to_health_s"] > 6.0, "outliving boot: start_to_health_s covers the whole boot, not only the wait of the call", str(sw["segments"]))
        check(sw["quality"]["lock_waited"] is False, "outliving boot: no lock wait (the lock was free; the boot itself was long)", str(sw["segments"]))
        check("NO second start" in k.orch(sid) and "outlives the wait" in k.orch(sid) and "phase serving" in k.orch(sid), "outliving boot: orchestrator.log says phase serving, no second start, nothing stopped, polled")
        check(not [x for x in k.steps(sid) if x["step_id"] == "c1.centerpoint.swap" and x["attempt"] == 2], "outliving boot: no second attempt was needed")
    res = R("pendingcap")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        sw = k.step(sid, "c1.centerpoint.swap", 1)
        starts = [c for c in k.ledger("ttserve") if c["argv"][:1] == ["start"] and c["argv"][1:2] == ["centerpoint-p150"]]
        check(r.rc == 6, "boot that outlives the wait past the cap: exit 6", repr(r))
        check(sw and sw["status"] == "pending_lock", "boot that outlives the wait past the cap: the record is pending_lock", str(sw and sw["status"]))
        check("NO second start" in r.err and "By hand" in r.err and "down centerpoint:base" in r.err, "outliving boot past the cap: the manual `down` command is printed", r.err[-500:])
        check(len(starts) == 2, "outliving boot past the cap: still exactly one start call for the swap (no second start, no kill)", str(len(starts)))
        st = res["states_at_exit"].get(CONTAINERS["centerpoint"], "")
        check("phase=serving" in st, "outliving boot past the cap: when the harness exited the holder was still in phase serving (it was not stopped or killed)", st[-300:])
        end_state_ok(res, "outliving boot past the cap")
    res = R("slowtimeout")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        a1, a2 = k.step(sid, "c1.centerpoint.swap", 1), k.step(sid, "c1.centerpoint.swap", 2)
        check(a1 and a1["status"] == "infra_failed" and "boot_timeout" in json.dumps(a1["reasons"]), "boot that outlives the wait and ends in phase boot_timeout: infra_failed with the phase named (a hard failure, no second start while it booted)", json.dumps(a1 and a1["reasons"]))
        check(a2 and a2["status"] == "ok" and a2["from"] and a2["from"]["module"] == "centerpoint" and r.rc == 0, "boot that outlives the wait and ends in phase boot_timeout: the retry stops the server that is still Up and starts again, then ok, exit 0", str(a2 and a2["from"]))
    res = R("boottimeout")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        a1, a2 = k.step(sid, "c1.centerpoint.swap", 1), k.step(sid, "c1.centerpoint.swap", 2)
        check(a1 and a1["status"] == "infra_failed" and call_named(a1, "up_start")["rc"] == 4 and "exited 4" in json.dumps(a1["reasons"]), "boot_timeout (start returns the CLI exit code 4, phase boot_timeout): attempt 1 is infra_failed", json.dumps(a1 and a1["reasons"]))
        check(a2 and a2["status"] == "ok" and r.rc == 0, "boot_timeout: one retry after the state is verified, then ok, exit 0")
        starts = [c for c in k.ledger("ttserve") if c["argv"][:1] == ["start"] and c["argv"][1:2] == ["centerpoint-p150"]]
        check(len(starts) == 3, "boot_timeout: the retry is a new start after a stop (warm, the failed start, the retried start)", str(len(starts)))
    res = R("slowfail")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        a1 = k.step(sid, "c1.centerpoint.swap", 1)
        a2 = k.step(sid, "c1.centerpoint.swap", 2)
        check(a1 and a1["status"] == "infra_failed" and "outlived its wait ended in phase failed" in json.dumps(a1["reasons"]), "boot that outlives the wait and ends in phase failed: infra_failed with the phase named", json.dumps(a1 and a1["reasons"]))
        check(a2 and a2["status"] == "ok" and r.rc == 0, "boot that outlives the wait and ends in phase failed: one retry, then ok, exit 0", repr(r))
    # ---- a QUEUED start (the chip lock stays busy): the real script CANCELS the queued holder when the wait ends
    res = R("queue")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        a1, a2 = k.step(sid, "c1.centerpoint.swap", 1), k.step(sid, "c1.centerpoint.swap", 2)
        starts = [c for c in k.ledger("ttserve") if c["argv"][:1] == ["start"] and c["argv"][1:2] == ["centerpoint-p150"]]
        txt = json.dumps(a1 and a1["reasons"])
        check(a1 and a1["status"] == "infra_failed" and call_named(a1, "up_start")["rc"] == 4, "queued start (lock busy for the whole wait): the start call returned the CLI exit code 4 and attempt 1 is infra_failed", txt)
        check("cancelled the queued start" in txt and "never opened" in txt and (a1["reasons"].get("lock_busy") or "") != "",
              "queued start: the reason says the lock was busy, ttserve cancelled the queued start and the chip was never opened (not late_ready, not 'still queued')", txt)
        check(a1 and a1["quality"]["late_ready"] is False and "late_ready" not in k.orch(sid), "queued start: never late_ready (a cancelled queue cannot become READY later)")
        check("NO second start" not in k.orch(sid) and "polling every 5 s" not in k.orch(sid), "queued start: the harness did not poll a holder that ttserve had cancelled")
        check("CANCELLING the queued start" in (a1["reasons"].get("ttserve") or "") and "phase=waiting_lock" in (a1["reasons"].get("ttserve") or ""), "queued start: the ttserve lines are kept beside the reason (the holder was in phase waiting_lock when it was cancelled)", txt)
        check(a2 and a2["status"] == "ok" and r.rc == 0, "queued start: ONE retry (a new start, after the state is verified), then ok, exit 0", repr(r))
        check(len(starts) == 3, "queued start: warm, the cancelled start, the retried start", str(len(starts)))
        check(a2 and a2["from"] is None, "queued start: the retry starts on a free chip (the incumbent was stopped by attempt 1, the cancelled holder holds nothing)", str(a2 and a2["from"]))
        end_state_ok(res, "queued start cancelled")
    res = R("queue2")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        a1, a2 = k.step(sid, "c1.centerpoint.swap", 1), k.step(sid, "c1.centerpoint.swap", 2)
        starts = [c for c in k.ledger("ttserve") if c["argv"][:1] == ["start"] and c["argv"][1:2] == ["centerpoint-p150"]]
        check(r.rc == 6, "lock busy for two attempts in a row: exit 6 (two infrastructure failures), the stage ends and the owner's stack is restored", repr(r))
        check(a1 and a2 and a1["status"] == "infra_failed" and a2["status"] == "infra_failed" and "cancelled the queued start" in json.dumps(a2["reasons"]), "lock busy twice: both attempts are infra_failed and name the cancelled queue", json.dumps([a1 and a1["reasons"], a2 and a2["reasons"]]))
        check(len(starts) == 3, "lock busy twice: exactly the warm start and two cancelled starts, never a third", str(len(starts)))
        st = res["states_at_exit"].get(CONTAINERS["centerpoint"], "")
        check("phase=aborted" in st, "lock busy twice: no queued holder is left behind (the state says aborted)", st[-300:])
        end_state_ok(res, "lock busy twice")


def sec_postcheck_and_gpu():
    res = R("postcheck")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        a1, a2 = k.step(sid, "c1.centerpoint.swap", 1), k.step(sid, "c1.centerpoint.swap", 2)
        check(a1 and a1["status"] == "infra_failed" and "not verified" in json.dumps(a1["reasons"]), "a [FAIL] line in the stop log (chip lock still held): the stop is not verified, the swap is infra_failed", json.dumps(a1 and a1["reasons"]))
        check(a1 and a1["stop"]["verified"]["fail_lines"], "[FAIL] stop line: recorded in stop.verified.fail_lines", str(a1 and a1["stop"]))
        check(a2 and a2["status"] == "ok" and r.rc == 0, "[FAIL] stop line: one retry after the state is verified, then ok, exit 0")
    res = R("gpu")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        nodes = [x for x in k.steps(sid) if x["kind"] == "node"]
        check(nodes and all((x["gpu_hidden"] or {}).get("verdict") == "FAIL" for x in nodes), "a node container with a GPU device request and a node pid among the nvidia-smi apps: gpu_hidden FAIL on every node run",
              str([(x["step_id"], (x["gpu_hidden"] or {}).get("verdict")) for x in nodes]))
        check(all(x["status"] == "ok" for x in nodes), "GPU evidence FAIL does not change the node status (the verdict is the report's)")
        check(nodes and any("nvidia-smi" in " ".join((x["gpu_hidden"] or {}).get("reasons") or []) for x in nodes), "GPU FAIL: the reason names the nvidia-smi hit")


def sec_timeout_sigterm():
    res = R("timeout")
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    a1 = k.step(sid, "c1.yolox.node", 1)
    nc = call_named(a1, "node") if a1 else None
    marker = os.path.join(k.fake_root, "sigterm_yolox.txt")
    check(os.path.isfile(marker), "node timeout: the child got SIGTERM and ended by itself (its handler ran)", "no marker at %s" % marker)
    check(nc and nc.get("timed_out") is True and nc["rc"] == 124, "node timeout: the call is recorded timed_out with rc 124 (SIGTERM, wait)", str(nc))
    check(a1 and a1["status"] == "infra_failed" and "SIGTERM sent, nothing stronger" in json.dumps(a1["reasons"]), "node timeout: infra_failed, the reason says SIGTERM, nothing stronger", json.dumps(a1 and a1["reasons"]))
    check(r.rc == 6, "node timeout twice in a row: exit 6, restored", repr(r))
    end_state_ok(res, "node timeout")


def sec_restore_failures():
    res = R("rviz9")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        check(r.rc == 9, "the planner server does not come back in the restore: exit 9", repr(r))
        check(any(ln.startswith("OWNER ACTION NEEDED") and "planner server was NOT restored" in ln for ln in r.out.splitlines()), "exit 9: OWNER ACTION NEEDED names the manual planner start", r.out[-600:])
        check(os.path.exists(k.pending_file()), "exit 9: p5_RESTORE_PENDING.txt is NOT cleared (the restore is not verified)")
        check(k.session(sid)["flags"].get("restore_pending") is True and k.session(sid)["flags"].get("restore_done") is not True, "exit 9: restore_pending stays set, restore_done is not set")
    res = R("rviz10")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        check(r.rc == 10, "the planner is healthy but RViz is not back (rviz2 missing): exit 10", repr(r))
        check(any("RViz is not back" in ln for ln in r.out.splitlines()), "exit 10: OWNER ACTION NEEDED names run_rviz_sim.sh", r.out[-600:])
        check(os.path.exists(k.pending_file()), "exit 10: p5_RESTORE_PENDING.txt is NOT cleared")
        h = tk.jload(os.path.join(k.sdir(sid), "restore", "health.json"), {})
        check(h.get("verified") is False and h.get("planner_health") == "ok", "exit 10: restore/health.json says planner ok, viz not verified", str(h)[:200])
    res = R("exit8")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        check(r.rc == 8, "the owner's planner server stays after `down` (container still Up): exit 8", repr(r))
        check(len(k.ledger("rviz")) == 0, "exit 8: the planner is NOT restarted (no restore script call)")
        check("may still hold the chip" in r.err and "stop diffusion-planner" in r.err, "exit 8: the manual stop command is printed", r.err[-500:])
        check(CONTAINERS["planner"] in k.running(), "exit 8: the owner's container is left as it is (nothing was killed)")
        check(not [x for x in k.steps(sid) if x["step_id"].startswith(("warm.", "c1.")) and x["status"] != "not_run"], "exit 8: no warm boot and no swap was started (not_run records only)")
        check(not os.path.exists(k.hold_file()), "exit 8: HOLD_HEAVY was never created (the chip is not free)")
        check(os.path.exists(k.pending_file()), "exit 8: the restore-pending file stays")


# =====================================================================================================================
# 5. signals, crash, resume, hold, drift, early end, stuck viz, dry runs
# =====================================================================================================================
def signal_checks(name, label, exp_rc, node=False, double=False):
    res = R(name)
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    recs = k.steps(sid)
    check(res["seen"], "%s: the signal was sent during the slow %s" % (label, "node run" if node else "down"))
    check(r.rc == exp_rc, "%s: exit %d" % (label, exp_rc), repr(r))
    sigs = [e for e in k.events(sid) if e.get("ev") == "signal"]
    check(len(sigs) == len(res["sent"]), "%s: every signal is a ledger event (%d)" % (label, len(sigs)), str(sigs))
    if node:
        nd = k.step(sid, "c1.yolox.node", 1)
        check(nd is not None and nd["rc"] == 0 and nd["t_node_end"] is not None and nd["status"] in ("ok", "interrupted"),
              "%s: the node child was not killed: it ran to its own end (rc 0, t_node_end set)" % label, str(nd and (nd["status"], nd["rc"])))
        nr = [x for x in recs if x["status"] == "not_run"]
        check(nr and all("interrupted by signal" in (x["reasons"].get("not_run") or "") for x in nr), "%s: the remaining steps are explicit not_run records naming the signal" % label, str(nr[:1]))
    else:
        sw = k.step(sid, "c1.centerpoint.swap", 1)
        check(sw is not None and sw["status"] == "interrupted", "%s: the slow step's record says interrupted" % label, str(sw and sw["status"]))
        dc = call_named(sw, "down") if sw else None
        check(dc is not None and dc["rc"] == 0 and dc["t1"] - dc["t0"] > 4.0, "%s: the `down` child survived the signal and finished (rc 0, ran to its end)" % label, str(dc))
        con = tk.read(os.path.join(k.sdir(sid), dc["console"])) if dc and dc.get("console") else ""
        check("tt-model stop took" in con and "total stop time" in con and "post-stop verification" in con, "%s: the interrupted stop ran to its end (its console has the stop time, the total and the post-stop checks)" % label, con[-300:])
        check(not [x for x in recs if x["step_id"] == "c1.centerpoint.swap" and x["attempt"] > 1 and x["status"] != "not_run"], "%s: no retry after a signal" % label)
        nr = [x for x in recs if x["status"] == "not_run"]
        check(nr and all("interrupted by signal" in (x["reasons"].get("not_run") or "") for x in nr), "%s: the remaining steps are not_run with the reason" % label)
    rs = [x for x in recs if x["step_id"] == "restore"]
    check(len(rs) == 1 and rs[0]["status"] == "ok" and len(k.ledger("rviz")) == 1, "%s: the restore ran exactly once and succeeded" % label)
    end_state_ok(res, label)
    if double:
        check(len(sigs) == 2 and len([x for x in recs if x["step_id"] == "restore"]) == 1, "%s: the second signal was only logged (two events, one restore, exit %d)" % (label, exp_rc))
        check("again: only logged" in k.orch(sid), "%s: orchestrator.log says the second signal is only logged" % label)
    check(r.out.rstrip().splitlines()[-1].startswith("OWNER ACTION NEEDED"), "%s: the last console lines are OWNER ACTION NEEDED" % label)


def sec_signals():
    signal_checks("sig_int_down", "INT during a slow down", 130)
    signal_checks("sig_hup_down", "HUP during a slow down", 143)
    signal_checks("sig_term_node", "TERM during a slow node run", 143, node=True)
    signal_checks("sig_int2", "INT twice during a slow down", 130, double=True)


def sec_crash_and_restore_only():
    res = R("crash")
    if not res:
        return
    k, sid = res["kit"], res["sid"]
    c = res["after_crash"]
    check(res["seen"], "crash: the harness was lost while a node ran (SIGABRT, no handler, no cleanup)")
    check(res["res"].rc is not None and res["res"].rc != 0, "crash: the harness did not exit normally (rc %s)" % res["res"].rc)
    check(c["pending"] and c["hold"] and c["flags"].get("restore_pending") is True and c["flags"].get("hold_created") is True, "crash: the pending file, HOLD_HEAVY and the flags were left behind (the owner stack is down)", str(c))
    check(not c["viz_up"] and CONTAINERS["yolox"] in c["running"], "crash: RViz is still down and the yolox server still runs", str(c["running"]))
    r1, a = res["r1"], res["after_restore"]
    check(r1.rc == 0, "session-end --restore-only after the crash: exit 0", repr(r1))
    check(not a["pending"] and not a["hold"] and a["flags"].get("restore_done") is True, "restore-only: the pending file and HOLD_HEAVY are gone, restore_done set", str(a))
    check(k.running() == [CONTAINERS["planner"], "ttaw-aw-viz"], "restore-only: the owner's stack runs again, no leftover server and no node container", str(k.running()))
    check(a["rviz"] == 1, "restore-only: run_rviz_sim ran once", str(a["rviz"]))
    r2 = res["r2"]
    check(r2.rc == 0 and "already restored" in r2.out and res["rviz_total"] == 1, "restore-only is idempotent: a second call says already restored and starts nothing (still one run_rviz_sim call)", repr(r2))
    check("OWNER ACTION NEEDED" in r1.out, "restore-only: prints OWNER ACTION NEEDED")
    nodes_left = [n for n in k.containers() if n.startswith("ttaw-p")]
    check(not nodes_left, "restore-only: no node container is left", str(nodes_left))
    check(not [c_ for c_ in k.docker_calls() if c_["forbidden"]], "crash scenario: no forbidden docker verb")


def sec_resume_by_hand():
    res = R("resume")
    if not res:
        return
    k, sid, runs = res["kit"], res["sid"], res["runs"]
    check(runs["swap_early"].rc == 3, "swap before the take-down: refused (exit 3, nothing changed)", repr(runs["swap_early"]))
    check(runs["begin"].rc == 0 and "next:" in runs["begin"].out, "session-begin by hand: exit 0, prints next:")
    check(runs["takedown"].rc == 0 and "next:" in runs["takedown"].out and "OWNER STACK DOWN" in runs["takedown"].out, "takedown by hand: exit 0, says OWNER STACK DOWN, prints next:", runs["takedown"].out[-300:])
    check(runs["warm"].rc == 0 and "next:" in runs["warm"].out, "warm by hand: exit 0, prints next:")
    for m in ("planner", "centerpoint", "yolox"):
        check(runs["swap_" + m].rc == 0 and "next:" in runs["swap_" + m].out, "swap %s by hand: exit 0, prints next:" % m, repr(runs["swap_" + m]))
    for m in ("planner", "centerpoint"):
        check(runs["node_" + m].rc == 0 and "next:" in runs["node_" + m].out, "run-node %s by hand: exit 0, prints next:" % m, repr(runs["node_" + m]))
    check(runs["node_yolox"].rc == 4, "run-node yolox with a refusing script: exit 4 (infrastructure)", repr(runs["node_yolox"]))
    check(res["after_manual"]["running"] == [CONTAINERS["yolox"], "ttaw-aw-viz"][:1] + [] or CONTAINERS["yolox"] in res["after_manual"]["running"], "the yolox server is still running after the failed node run", str(res["after_manual"]["running"]))
    check(runs["drive_no_resume"].rc == 3 and "--resume" in runs["drive_no_resume"].err, "drive without --resume on a session that has steps: refused (exit 3) and says --resume", runs["drive_no_resume"].err[-300:])
    r = runs["drive_resume"]
    check(r.rc == 0, "drive --resume: exit 0", repr(r))
    recs = res["end_steps"]
    done_before = res["hashes_before_resume"]
    same = all(tk.sha256_file(os.path.join(k.sdir(sid), "steps", n)) == h for n, h in done_before.items())
    check(same, "drive --resume: no step record that existed before was changed (completed steps are skipped)")
    check(len([x for x in recs if x["step_id"] == "c1.planner.swap"]) == 1 and len([x for x in recs if x["step_id"] == "c1.centerpoint.swap"]) == 1 and len([x for x in recs if x["step_id"] == "c1.yolox.swap"]) == 1,
          "drive --resume: the completed swaps ran once, they were not repeated")
    ya = [(x["attempt"], x["status"]) for x in recs if x["step_id"] == "c1.yolox.node"]
    check(ya == [(1, "infra_failed"), (2, "ok")], "drive --resume: only the failed node run was redone (attempt 2)", str(ya))
    a1, a2 = k.step(sid, "c1.yolox.node", 1), k.step(sid, "c1.yolox.node", 2)
    check(a1["timings"].get("gap_swap_to_node_s") is not None and a2["timings"]["gap_swap_to_node_s"] > a1["timings"]["gap_swap_to_node_s"], "drive --resume: the retry records the larger gap since the swap (operator gap)",
          "%s vs %s" % (a1["timings"].get("gap_swap_to_node_s"), a2["timings"]["gap_swap_to_node_s"]))
    want = planned(1, False)
    got = set(ids(recs))
    check(set(want) <= got, "drive --resume: every planned step has a record at the end", str(sorted(set(want) - got)))
    check(k.running() == [CONTAINERS["planner"], "ttaw-aw-viz"] and not os.path.exists(k.pending_file()), "drive --resume: ends restored")
    check("next:" in res["status"].out and res["status"].rc == 0, "status prints next:")
    nxt = [ln for ln in res["status"].out.splitlines() if ln.startswith("next:")]
    check(bool(nxt) and " report" in nxt[-1] and "takedown" not in nxt[-1], "status on a finished and restored session suggests report, not takedown", str(nxt))
    check(res["status"].out.splitlines()[0].startswith("session") or "OWNER STACK DOWN" not in res["status"].out, "status after the restore does not say OWNER STACK DOWN", res["status"].out[:200])


def sec_hold_limit():
    res = R("hold")
    if not res:
        return
    k, sid, r = res["kit"], res["sid"], res["res"]
    recs = k.steps(sid)
    check(res["got"], "hold limit: the planner swap finished before the clock was moved")
    check(r.rc == 5, "hold limit (fake clock past --max-hold-min): exit 5", repr(r))
    nr = [x for x in recs if x["status"] == "not_run"]
    check(nr and all("hold" in (x["reasons"].get("not_run") or "") or "exclusive chip use" in (x["reasons"].get("not_run") or "") for x in nr), "hold limit: every step that did not start is not_run with the hold reason", str(nr[:1]))
    check(first(recs, "c1.planner.node") and first(recs, "c1.planner.node")["status"] == "ok", "hold limit: the steps before the limit completed")
    check(not any(x["step_id"] == "c1.centerpoint.swap" and x["status"] != "not_run" for x in recs), "hold limit: no NEW swap was started")
    check("no NEW step is started" in k.orch(sid), "hold limit: orchestrator.log says no NEW step is started")
    end_state_ok(res, "hold limit")


def sec_drift():
    res = R("drift_single")
    if res:
        check(res["r0"].rc == 0, "drift: session-begin on a code copy: exit 0", repr(res["r0"]))
        for verb in ("takedown", "drive", "warm"):
            rr = res[verb]
            check(rr.rc == 3 and "drift" in rr.err.lower(), "drift in a single verb: `%s` is refused (exit 3) and names the drift" % verb, repr(rr))
        check(res["before"] == res["after"], "drift in a single verb: nothing was stopped (the owner's containers are unchanged)", "%s -> %s" % (res["before"], res["after"]))
        check(not res["pending"] and not [c for c in res["docker"] if c["argv"][:1] == ["stop"]], "drift in a single verb: no pending file, no docker stop")
    res = R("drift_run")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        recs = k.steps(sid)
        check(res["got"] and r.rc == 5, "drift during `run`: exit 5 (no NEW work after the drift)", repr(r))
        nr = [x for x in recs if x["status"] == "not_run"]
        check(nr and all("chain drift" in (x["reasons"].get("not_run") or "") for x in nr), "drift during `run`: the rest is not_run with `chain drift`", str(nr[:1]))
        dev = tk.read(os.path.join(k.sdir(sid), "deviations.txt"))
        check("chain pin(s) changed" in dev and "[numeric]" in dev, "drift during `run`: a [numeric] deviation lists the changed pin", dev)
        sj = k.session(sid)
        check("scripts/tt/ttserve.sh" in sj["chain_pins"]["drift"], "drift during `run`: session.json chain_pins.drift names the file", str(sj["chain_pins"]["drift"]))
        end_state_ok(res, "drift during run")


def sec_early_end_and_stuck_viz():
    res = R("end_early")
    if res:
        check(res["begin"].rc == 0 and res["end"].rc == 0, "session-end before any take-down: exit 0", repr(res["end"]))
        check(res["before"] == res["after"], "session-end before the take-down: the owner's stack is left as it is", "%s -> %s" % (res["before"], res["after"]))
        check(not res["rviz"] and not [c for c in res["docker"] if c["argv"][:1] in (["stop"], ["rm"])], "session-end before the take-down: no stop, no rm, no restore script")
        check("nothing of the owner's was stopped" in tk.read(os.path.join(res["kit"].sdir(res["sid"]), "orchestrator.log")), "session-end before the take-down: says nothing was stopped by this session")
    res = R("viz_stuck")
    if res:
        r = res["takedown"]
        check(r.rc == 4 and "still running after docker stop" in r.err, "docker stop of ttaw-aw-viz that does not stop it: exit 4 and the reason", repr(r))
        check(CONTAINERS["planner"] in res["running"], "stuck viz: the planner server was NOT stopped (consumer first)", str(res["running"]))
        check(not res["pending"] and res["flags"].get("viz_stopped") is False and not res["hold"], "stuck viz: no pending file, viz_stopped reset, no HOLD_HEAVY")


def sec_dry_runs():
    res = R("dry")
    if not res:
        return
    check(res["begin"].rc == 0, "dry scenario: session-begin ok")
    for verb, r in res["runs"].items():
        check(r.rc == 0, "`%s --dry-run` exits 0" % verb, repr(r))
        check("next:" in r.out or verb in ("report", "dashboard"), "`%s --dry-run` prints next:" % verb)
    new = sorted(set(res["after"]["ttaw"]) ^ set(res["snap"]["ttaw"]))
    check(res["snap"]["dstate"] == res["after"]["dstate"] and res["snap"]["ledger"] == res["after"]["ledger"], "every --dry-run together: no docker state change and no fake call (nothing was started or stopped)")
    check(not new, "every --dry-run together: nothing written under TTAW_HOME by any verb (chip verbs, check, plan, status, report, dashboard)", "\n".join(new[:8]))
    check(not new, "`report --dry-run` and `dashboard --dry-run` write nothing (no results.json, readiness.json, summary.md or dashboard.html)", "\n".join(new[:8]))
    check(res["running"] == [CONTAINERS["planner"], "ttaw-aw-viz"], "every --dry-run together: nothing was started or stopped")
    check(not [c for c in res["docker"] if c["argv"][:1] in (["stop"], ["rm"])], "every --dry-run together: no docker stop and no docker rm")


# =====================================================================================================================
# 6. real-mode refusal rows (stub docker, no fake guard: the rows that must stop a session BEFORE anything is taken down)
# =====================================================================================================================
def real_variant(name, setup, data=True, skip=()):
    def fn():
        k = tk.Kit(name, owner=False, data=False, derived=True)
        if data:
            k.install_data(skip=skip)
        if setup:
            setup(k)
        r = k.run("--json", "check", fake=False, env={"AUTOWARE_TT_NO_CHIP": "1"}, session=name)
        rows = {}
        try:
            start = r.out.index("{")
            payload = json.loads(r.out[start:r.out.rindex("}") + 1])
            rows = dict((x["id"], x) for x in payload["rows"])
        except ValueError:
            pass
        out = {"kit": k, "sid": name, "res": r, "rows": rows}
        if name == "real_tt_model":
            out["begin"] = k.run("session-begin", "--cycles", "1", fake=False, session=name + "_s")
            out["verbs"] = dict((v, k.run(v, fake=False, session="nosuch")) for v in ("takedown", "warm", "drive", "session-end"))
            out["verbs"]["swap"] = k.run("swap", "planner", fake=False, session="nosuch")
            out["verbs"]["run-node"] = k.run("run-node", "planner", fake=False, session="nosuch")
        return out
    return fn


REAL_ROWS = {
    "real_base": (None, True, ()),
    "real_tt_model": (lambda k: k.container(CONTAINERS["yolox"], running=True, kind="server", labels={"org.tenstorrent.tt-model.devices": "0"}), True, ()),
    "real_replay": (lambda k: k.container("ttaw-p3b-replay", running=True), True, ()),
    "real_other_aw": (lambda k: k.container("ttaw-aw-sim", running=True), True, ()),
    "real_leftover": (lambda k: k.container("ttaw-p3-sim", running=False), True, ()),
    "real_hold": (lambda k: tk.write(k.hold_file(), "another session holds it\n"), True, ()),
    "real_bag": (None, True, ("pandaset_019_bevdet",)),
    "real_viz_ok": (lambda k: k.container("ttaw-aw-viz", running=True, kind="viz"), True, ()),
}


def derived_job():
    def fn():
        k = tk.Kit("derived", owner=True, derived=True)
        r = k.run("--json", "check", session="derived")
        payload = json.loads(r.out[r.out.index("{"):r.out.rindex("}") + 1])
        return {"kit": k, "sid": "derived", "res": r, "rows": dict((x["id"], x) for x in payload["rows"])}
    return fn


def sec_real_mode_refusals():
    base = R("real_base")
    if base:
        rows = base["rows"]
        check(rows, "real mode: check --json printed its rows", repr(base["res"])[:400])
        for rid in ("containers.running", "hold.heavy", "data.bags", "data.sample_rosbag", "data.maps", "data.ml_models", "data.stock_params", "docker.engine", "docker.images", "docker.network", "cli.plan", "plan.file", "plan.consistency", "extract.module"):
            check(rows.get(rid, {}).get("status") in ("PASS", "WARN"), "real mode, nothing in the way: row %s is not FAIL" % rid, str(rows.get(rid)))
    cases = (("real_tt_model", "containers.running", CONTAINERS["yolox"], "another tt-model-* container is running"),
             ("real_replay", "containers.running", "ttaw-p3b-replay", "a replay container is running"),
             ("real_other_aw", "containers.running", "ttaw-aw-sim", "another ttaw-aw-* container is running"),
             ("real_leftover", "containers.running", "ttaw-p3-sim", "a leftover ttaw-p3* container exists"),
             ("real_hold", "hold.heavy", "HOLD_HEAVY", "HOLD_HEAVY is present"),
             ("real_bag", "data.bags", "pandaset_019_bevdet", "a bag is missing"))
    for name, rid, needle, label in cases:
        res = R(name)
        if not res:
            continue
        row = res["rows"].get(rid, {})
        check(row.get("status") == "FAIL" and needle in row.get("detail", ""), "real mode: %s -> row %s FAILs and names it" % (label, rid), str(row))
        check(res["res"].rc == 3 and "nothing was touched" in res["res"].err, "real mode: %s -> check exits 3 (nothing touched)" % label, repr(res["res"])[-500:])
        k = res["kit"]
        check(not [c for c in k.docker_calls() if c["argv"][:1] in (["stop"], ["rm"])] and k.forbidden_calls() == [], "real mode: %s -> no docker stop or rm, no tt-smi, no tt-model" % label)
    viz = R("real_viz_ok")
    if viz:
        check(viz["rows"].get("containers.running", {}).get("status") == "PASS", "real mode: ttaw-aw-viz alone running is allowed (row containers.running PASS)", str(viz["rows"].get("containers.running")))
    tt = R("real_tt_model")
    if tt:
        r = tt["begin"]
        k = tt["kit"]
        check(r.rc == 3 and "check row(s) FAILED" in r.err and "containers.running" in r.err, "real mode: session-begin with a foreign tt-model container: exit 3, nothing touched", repr(r)[-500:])
        check(not os.path.exists(k.sdir(tt["sid"] + "_s")) and not os.path.exists(k.pending_file()) and not os.path.exists(k.hold_file()), "real mode: session-begin refused: no session directory, no pending file, no HOLD_HEAVY")
        for v, rr in tt["verbs"].items():
            check(rr.rc == 3 and "no session" in rr.err, "real mode: `%s` without a session: refused (exit 3, no session)" % v, repr(rr)[-300:])
        check(not [c for c in k.docker_calls() if c["argv"][:1] in (["stop"], ["rm"])], "real mode: the refused verbs made no docker stop or rm")
    d = R("derived")
    if d:
        row = d["rows"].get("nodes.dry_run", {})
        check(row.get("status") == "PASS", "check row nodes.dry_run passes when the derived image is loaded (`launch ... --dry-run` prints `delegating with TTAW_AW_IMAGE=...: ARGV`, the image tag holds a colon)",
              str(row.get("detail")))


# =====================================================================================================================
# 6b. integration fixes: delegation line, mesh state before the session, bugs in hand-walked verbs, report/dashboard --dry-run
# =====================================================================================================================
def sec_units():
    import ttaw_p5 as p5
    import ttaw_p5_lib as lib
    img = "ttaw-autoware:humble-2.0.0-dp"
    line = "autoware-tt: delegating with TTAW_AW_IMAGE=%s: /r/scripts/autoware/run_planning_sim.sh --backend tt --tt-url http://127.0.0.1:20005 -- --no-gpu --route short" % img
    got = p5.parse_delegation("+0.000 # call dry_run t0=1.0\n+0.120 " + line + "\n+0.121 [dry-run] nothing was started\n")
    check(got and got[0].endswith("run_planning_sim.sh") and got[-3:] == ["--no-gpu", "--route", "short"] and "--tt-url" in got,
          "parse_delegation reads the real `delegating with TTAW_AW_IMAGE=<image tag with a colon>: ARGV` line", str(got))
    plain = p5.parse_delegation("autoware-tt: delegating: /r/scripts/autoware/run_logging_p3.sh --backend tt --profile base\n[dry-run] nothing was started\n")
    check(plain and plain[0].endswith("run_logging_p3.sh") and plain[-2:] == ["--profile", "base"], "parse_delegation reads the line without an env part", str(plain))
    two = p5.parse_delegation("autoware-tt: delegating with A=b TTAW_AW_IMAGE=%s: /r/x.sh --backend tt" % img)
    check(two == ["/r/x.sh", "--backend", "tt"], "parse_delegation reads a line with two env words", str(two))
    check(p5.parse_delegation("autoware-tt: something else: /r/x.sh") is None and p5.parse_delegation("") is None, "parse_delegation: no delegating line -> None")
    # lib.mesh_prior_state, with the boot time given (the pure function)
    root = tempfile.mkdtemp(prefix="p5mesh_", dir=tk.tmp_root())
    try:
        logs = os.path.join(root, "logs")
        os.makedirs(logs)
        check(lib.mesh_prior_state(root, 0.0)["found"] is False, "mesh_prior_state: no logs directory -> found False, not dirty")

        def put(name, text, mtime):
            p = os.path.join(logs, name)
            with open(p, "w") as fh:
                fh.write(text)
            os.utime(p, (mtime, mtime))
            return p
        t = 1800000000.0
        dirty = put("ttserve_tt-model-a_stop_1.log", DIRTY_STOP_TEXT, t)
        s = lib.mesh_prior_state(root, 0.0)
        check(s["found"] and s["dirty"] and s["log"] == dirty and "mesh is still dirty" in s["line"], "mesh_prior_state: 'mesh is still dirty' in the newest stop log -> dirty", str(s))
        check(lib.mesh_prior_state(root, t + 5)["dirty"] is False and "booted" in (lib.mesh_prior_state(root, t + 5)["superseded"] or ""),
              "mesh_prior_state: a host boot after the stop log supersedes it (and says so)", str(lib.mesh_prior_state(root, t + 5)))
        check(lib.mesh_prior_state(root, t - 5)["dirty"] is True, "mesh_prior_state: a host boot BEFORE the stop log does not")
        wrapped = put("ttserve_tt-model-a_stop_1.log", "x\n  so the mesh\n  is still dirty. Reboot the HOST\nbefore   the next boot\n", t)
        check(lib.mesh_prior_state(root, 0.0)["dirty"] is True, "mesh_prior_state: the phrase is found when ttserve wraps it across lines")
        put("ttserve_tt-model-b_stop_2.log", "stopping\n✓ stopping  killed — mesh reset ran  2m 46s\n  ⚠ the server did not exit on SIGTERM, so the mesh was left dirty; tt-smi -r\n"
            "  ran to reset it. A force-killed teardown can still leave the device unusable\n  until the HOST is rebooted (see issue #107) — if the next boot hangs early, reboot\n", t + 10)
        s = lib.mesh_prior_state(root, 0.0)
        check(s["dirty"] is False and s["log"].endswith("_stop_2.log"),
              "mesh_prior_state: the milder 'mesh reset ran ... can still leave the device unusable' text (a normal unclean stop) is NOT dirty, and the newest log decides", str(s))
        put("ttserve_tt-model-b_stop_2.log", "clean shutdown\n", t - 10)
        check(lib.mesh_prior_state(root, 0.0)["dirty"] is True, "mesh_prior_state: an OLDER clean log does not hide a newer dirty one")
        put("ttserve_tt-model-c_stop_3.log", "stopping\n✓ clean shutdown  1.2s\n", t + 20)
        check(lib.mesh_prior_state(root, 0.0)["dirty"] is False, "mesh_prior_state: a NEWER clean stop log (any container) clears it: one chip serves every model")
        os.unlink(os.path.join(logs, "ttserve_tt-model-c_stop_3.log"))
        put("ttserve_tt-model-a_smoke_9.info.json", "{}", t + 30)
        check(lib.mesh_prior_state(root, 0.0)["dirty"] is True, "mesh_prior_state: a smoke record is not a server boot")
        put("ttserve_tt-model-a_9.info.json", "{}", t - 30)
        check(lib.mesh_prior_state(root, 0.0)["dirty"] is True, "mesh_prior_state: a server boot BEFORE the stop does not clear it")
        put("ttserve_tt-model-a_10.info.json", "{}", t + 30)
        s = lib.mesh_prior_state(root, 0.0)
        check(s["dirty"] is False and "/info" in (s["superseded"] or ""), "mesh_prior_state: a server that reached /info after the stop clears it (and says so)", str(s))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    st_ok = {"kmd_disk": "2.11.0", "kmd_loaded": "2.11.0", "sfpi": "7.71.0"}
    check(lib.host_stack_verdict(st_ok, "2.11.0")[0] == "PASS", "host_stack_verdict: the validated stack passes")
    st_up = {"kmd_disk": "2.12.0", "kmd_loaded": "2.11.0", "sfpi": "7.96.0"}
    v_fail = lib.host_stack_verdict(st_up, "2.11.0")
    check(v_fail[0] == "FAIL" and "REFUSE" in v_fail[1] and "2.12.0" in v_fail[1] and "7.96.0" in v_fail[1] and "sudo" in v_fail[1],
          "host_stack_verdict: the module on disk differs from the pin -> FAIL (ttserve would refuse), the text names both versions, the SFPI and sudo", str(v_fail))
    check(lib.host_stack_verdict(st_up, "")[0] == "WARN", "host_stack_verdict: an empty pin skips the refusal, the differing loaded module and SFPI are still a WARN")
    check(lib.host_stack_verdict({"kmd_disk": "2.11.0", "kmd_loaded": "2.11.0", "sfpi": "7.96.0"}, "2.11.0")[0] == "WARN", "host_stack_verdict: only the SFPI differs -> WARN")
    check(lib.host_stack_verdict({"kmd_disk": None, "kmd_loaded": "2.12.0", "sfpi": None}, "2.11.0")[0] == "FAIL",
          "host_stack_verdict: modinfo unreadable -> the loaded module is compared, like the ttserve.sh `modinfo || cat /sys/module` chain")
    check(lib.host_stack_verdict({"kmd_disk": None, "kmd_loaded": None, "sfpi": None}, "2.11.0")[0] == "PASS", "host_stack_verdict: nothing readable is not a refusal (ttserve decides under the lock)")

    check(lib.host_stack_deviation(st_ok, "2.11.0", "2.11.0") is None, "host_stack_deviation: the validated stack gives no deviation line")
    dv = lib.host_stack_deviation(st_up, "2.12.0", "2.11.0")
    check(dv and "2.12.0" in dv and "7.96.0" in dv and "loaded module is 2.11.0" in dv and "TTSERVE_EXPECT_KMD=2.12.0" in dv and "owner accepted" in dv,
          "host_stack_deviation: names the module on disk, the loaded module, the SFPI, the pin in force and the owner's acceptance", str(dv))

    class _P(object):
        def __init__(self, out):
            self.stdout = out

    seen = []

    def _run(argv, **kw):
        seen.append(argv)
        if argv[0] == "modinfo":
            return _P("2.12.0\n")
        if argv[0] == "dpkg-query":
            return _P("7.96.0")
        raise OSError("no such tool")
    got = lib.read_host_stack(run=_run)
    check(got["kmd_disk"] == "2.12.0" and got["sfpi"] == "7.96.0" and [a[0] for a in seen] == ["modinfo", "dpkg-query"],
          "read_host_stack: asks only modinfo and dpkg-query (no chip tool), values trimmed", str(got) + str(seen))
    multi = lib.read_host_stack(run=lambda argv, **k: _P("2.12.0\n2.13.0\n"))
    check(multi["kmd_disk"] == "2.12.0", "read_host_stack: only the first line of a multi-line answer is used", str(multi))
    check(lib.read_host_stack(run=lambda *a, **k: (_ for _ in ()).throw(OSError("x")))["kmd_disk"] is None, "read_host_stack: a missing tool gives None, not an exception")
    probs = guard_probe(REPO, {"AUTOWARE_TT_TTSERVE": "/usr/bin/env"})
    check(any("AUTOWARE_TT_TTSERVE" in x and "under" in x for x in probs), "fake_guard: AUTOWARE_TT_TTSERVE outside the temp directory is refused", str(probs[:2]))
    plan_ = json.load(open(PLAN_PATH))
    reps = [(m, v["recipe"]["argv"]) for m, d in plan_["modules"].items() for v in ([d["alt_recipes"]["replay"]] if d.get("alt_recipes", {}).get("replay") else [])]
    reps += [(m, d["recipe"]["argv"]) for m, d in plan_["modules"].items() if d.get("node_mode") == "replay" and d.get("recipe")]
    check(len(reps) >= 4 and all("--tt-url" in a and "{url}" in a for _m, a in reps), "every replay recipe (centerpoint replay included) passes --tt-url {url}", str([m for m, a in reps if "--tt-url" not in a]))


def sec_mesh_prior():
    res = R("mesh_prior")
    if not res:
        return
    k = res["kit"]
    row = rows_of(res["check"]).get("chip.mesh_state", {})
    check(row.get("status") == "FAIL" and DIRTY_STOP_NAME in row.get("detail", "") and "mesh is still dirty" in row.get("detail", "") and "host" in row.get("detail", "").lower(),
          "chip.mesh_state FAILs when the newest stop log says 'mesh is still dirty' and names the log and the host reboot", str(row))
    check(res["check"].rc == 3 and "chip.mesh_state" in res["check"].err and "nothing was touched" in res["check"].err, "check: that FAIL is exit 3, nothing touched", repr(res["check"])[-500:])
    b = res["begin"]
    check(b.rc == 3 and "chip.mesh_state" in b.err and not res["begin_made"], "session-begin is refused (exit 3): no session directory, no pending file, no HOLD_HEAVY", repr(b)[-500:])
    ack = rows_of(res["ack"]).get("chip.mesh_state", {})
    check(ack.get("status") == "WARN" and "ACKNOWLEDGED" in ack.get("detail", "") and res["ack"].rc == 0, "check --ack-dirty-mesh: the row is a WARN that says ACKNOWLEDGED and no retry (exit 0)", str(ack) + repr(res["ack"])[-300:])
    boot = rows_of(res["boot"]).get("chip.mesh_state", {})
    check(boot.get("status") == "PASS" and "booted" in boot.get("detail", ""), "a host boot after the stop log: the row passes and says why", str(boot))
    info = rows_of(res["info"]).get("chip.mesh_state", {})
    check(info.get("status") == "PASS" and "/info" in info.get("detail", ""), "a server that reached /info after the stop log: the row passes and says why", str(info))
    clean = rows_of(res["clean"]).get("chip.mesh_state", {})
    check(clean.get("status") == "PASS", "a newer CLEAN stop log of another container: the row passes", str(clean))
    check(not [c for c in k.docker_calls() if c["argv"][:1] in (["stop"], ["rm"])] and k.forbidden_calls() == [], "chip.mesh_state: no docker stop or rm, no tt-smi, no tt-model (log files only)")


def sec_mesh_run():
    res, ctl = R("mesh_run"), R("mesh_ctl")
    if res:
        k, sid, r = res["kit"], res["sid"], res["res"]
        recs = k.steps(sid)
        sj = k.session(sid)
        check(r.rc == 7, "an acknowledged dirty mesh and a failed first boot (rc 1): exit 7", repr(r)[-700:])
        check(sj.get("mesh_prior", {}).get("dirty") is True and sj["mesh_prior"].get("acknowledged") is True and DIRTY_STOP_NAME in (sj["mesh_prior"].get("log") or ""),
              "session.json records mesh_prior {dirty, acknowledged, log}", str(sj.get("mesh_prior")))
        check("BEFORE this session" in tk.read(os.path.join(k.sdir(sid), "deviations.txt")), "deviations.txt says the mesh was dirty BEFORE the session and was acknowledged")
        warm_failed = [x for x in recs if x["step_id"].startswith("warm.") and x["status"] == "infra_failed"]
        check(len(warm_failed) == 1 and not any(x["step_id"].startswith("c1.") and x["status"] in ("ok", "infra_failed") for x in recs),
              "exit 7: ONE failed warm boot, no automatic retry, nothing started after it", str([(x["step_id"], x["status"], x.get("attempt")) for x in recs]))
        starts = [c for c in k.ledger("ttserve") if c["argv"][:1] == ["start"]]
        check(len(starts) == 3, "exit 7: exactly one start attempt after the take-down (plus the owner stub's own start and the restore's planner start)", str(len(starts)))
        check("OWNER ACTION NEEDED" in r.out and "host reboot" in r.out and "already dirty before this session" in (r.err + r.out), "exit 7: the console says the mesh was already dirty and that a host reboot may be needed", (r.out + r.err)[-700:])
        check(sj["flags"].get("planner_stop_unclean") is not True, "exit 7 (prior dirty mesh): this session's own take-down stop was clean, the flag comes from the stop logs", str(sj["flags"]))
        check("already dirty before this session" in res["status"].out, "status prints a NOTE about the dirty mesh of the stop logs", res["status"].out[:500])
        check(len([x for x in recs if x["step_id"] == "restore"]) == 1, "exit 7: one restore attempt")
    if ctl:
        k, sid, r = ctl["kit"], ctl["sid"], ctl["res"]
        starts = [c for c in k.ledger("ttserve") if c["argv"][:1] == ["start"]]
        check(r.rc == 6 and len(starts) == 4, "control (no dirty log): the same failing first boot IS retried once and ends with exit 6 (two failed warm boots)", "rc %s, %d start calls\n%s" % (r.rc, len(starts), repr(r)[-400:]))


def sec_hand_crash():
    res = R("hand_crash")
    if not res:
        return
    k, sid = res["kit"], res["sid"]
    t = res["takedown"]
    check(res["begin"].rc == 0, "hand-walked verb bug: session-begin ok")
    check(t.rc == 4, "a MemoryError inside `takedown` is exit 4 (a step failed), not 1 (a bad node run)", repr(t)[-600:])
    check("OWNER STACK DOWN" in t.out and "session-end --restore-only" in t.out, "the error ends with the OWNER STACK DOWN line and the `session-end --restore-only` command", t.out[-600:])
    check("MemoryError" in t.err and "injected by the test" in t.err, "the exception is named on stderr (with the traceback)", t.err[-600:])
    orch = k.orch(sid)
    check("MemoryError" in orch and "Traceback" in orch, "the traceback is in orchestrator.log", orch[-500:])
    a = res["after"]
    check(a["pending"] and a["flags"].get("restore_pending") is True and CONTAINERS["planner"] not in a["running"] and "ttaw-aw-viz" not in a["running"],
          "after the error the owner's stack is down and the pending file is there (what the OWNER line is about)", str(a))
    check("OWNER STACK DOWN" in res["status"].out, "status says OWNER STACK DOWN", res["status"].out[:300])
    e = res["end"]
    b = res["restored"]
    sj = tk.jload(os.path.join(k.sdir(sid), "session.json"), {})
    check(sj.get("crash_exit_code") == 4 and sj.get("crash_verb") == "takedown" and "MemoryError" in str(sj.get("crash_error")),
          "after the error session.json records the crash (crash_exit_code 4, the verb, the error) and the later restore-only does not erase it", str(sj)[:300])
    check(e.rc == 0 and not b["pending"] and b["flags"].get("restore_done") is True and b["running"] == [CONTAINERS["planner"], "ttaw-aw-viz"],
          "`session-end --restore-only` brings the owner's stack back", "%s %s" % (repr(e)[-400:], b))


def sec_report_twice():
    res = R("report_twice")
    if not res:
        return
    check(res["run"].rc == 0, "report scenario: the one-cycle run finished", repr(res["run"])[-300:])
    check(res["dry_report"].rc == 0 and res["dry_dash_early"].rc == 0, "`report --dry-run` and `dashboard --dry-run` exit 0", repr(res["dry_report"])[-300:] + repr(res["dry_dash_early"])[-300:])
    check(res["after_dry"] == [], "`report --dry-run` and `dashboard --dry-run` write nothing into the session directory", str(res["after_dry"]))
    check("would" in res["dry_report"].out and "results.json" in res["dry_report"].out, "`report --dry-run` says what it would write", res["dry_report"].out[-300:])
    check("run `" in res["dry_dash_early"].out and "report" in res["dry_dash_early"].out, "`dashboard --dry-run` before a report notes that results.json is missing", res["dry_dash_early"].out[-300:])
    check(res["report"].rc in (0, 3) and os.path.exists(os.path.join(res["kit"].sdir(res["sid"]), "results.json")), "a real `report` after the dry runs still works (results.json written)", repr(res["report"])[-500:])
    r2 = res["report2"]
    check(r2.rc == 3 and "--out DIR" in r2.err and "--overwrite" not in r2.err and "--overwrite" not in r2.out, "the second `report` is refused (exit 3) and names `--out DIR`, not --overwrite", repr(r2)[-500:])
    check(res["dry_report_after"].rc == 3 and "--out DIR" in res["dry_report_after"].err, "`report --dry-run` on a session that already has results.json says it would be refused (exit 3)", repr(res["dry_report_after"])[-400:])
    check(res["report_out"].rc in (0, 3) and os.path.exists(os.path.join(res["other"], "results.json")), "`report --out DIR` writes a second pass", repr(res["report_out"])[-300:])
    check(res["dry_dash"].rc == 0 and not res["dash_before"], "`dashboard --dry-run` after the report: exit 0, dashboard.html not written", repr(res["dry_dash"])[-300:])
    check(res["dash"].rc == 0 and res["dash_after"], "a real `dashboard` after the dry runs writes dashboard.html", repr(res["dash"])[-400:])


# =====================================================================================================================
# 7. mutations: each change to a temporary COPY of the code must make a named check fail
# =====================================================================================================================
def p_restore_once(r):
    k, sid = r["kit"], r["sid"]
    n = len([x for x in k.steps(sid) if x["step_id"] == "restore"])
    return n == 1 and len(k.ledger("rviz")) == 1, "%d restore records, %d run_rviz_sim calls" % (n, len(k.ledger("rviz")))


def p_pending_cleared(r):
    k, sid = r["kit"], r["sid"]
    return not os.path.exists(k.pending_file()) and k.session(sid)["flags"].get("restore_done") is True, "pending file %s, flags %s" % (os.path.exists(k.pending_file()), k.session(sid)["flags"])


def p_owner_back(r):
    return r["kit"].running() == [CONTAINERS["planner"], "ttaw-aw-viz"], str(r["kit"].running())


def p_stop_before_restore(r):
    recs = r["kit"].steps(r["sid"])
    fs, rs = first(recs, "final.stop"), first(recs, "restore")
    return bool(fs and rs and fs["seq"] < rs["seq"] and (not fs.get("calls") or fs["calls"][-1]["t1"] <= rs["calls"][0]["t0"])), "final.stop %s restore %s" % (fs and fs["seq"], rs and rs["seq"])


def p_start_smoke_counts(r):
    verbs = [c["argv"][0] for c in r["kit"].ledger("ttserve") if c["argv"] and c["argv"][0] != "__holder"]
    return verbs.count("start") == 12 and verbs.count("smoke") == 10, "starts %d smokes %d" % (verbs.count("start"), verbs.count("smoke"))


def p_postcheck_infra(r):
    a1 = r["kit"].step(r["sid"], "c1.centerpoint.swap", 1)
    return bool(a1 and a1["status"] == "infra_failed"), str(a1 and a1["status"])


def p_owner_stopped(r):
    k = r["kit"]
    return os.path.isfile(os.path.join(k.sdir(r["sid"]), "owner_stopped.txt")) and r["takedown"].rc == 0, "takedown rc %s" % r["takedown"].rc


def p_no_warm_flags(r):
    recs = r["kit"].steps(r["sid"])
    flagged = [x["step_id"] for x in recs if (x.get("quality") or {}).get("cache_not_warm")]
    dev = tk.read(os.path.join(r["kit"].sdir(r["sid"]), "deviations.txt")) if os.path.isfile(os.path.join(r["kit"].sdir(r["sid"]), "deviations.txt")) else ""
    return not flagged and "not warm" not in dev, "flagged %s, deviations %r" % (flagged[:4], dev[:120])


def p_sigterm(r):
    return os.path.isfile(os.path.join(r["kit"].fake_root, "sigterm_yolox.txt")), "no SIGTERM marker"


def guard_probe(repo, env_over, port_over=None):
    """lib.fake_guard of the code in `repo`, called in a subprocess with the environment of a good kit plus the overrides; returns the problem list."""
    k = tk.Kit("probe_%d" % abs(hash((repo, json.dumps(env_over, sort_keys=True), json.dumps(port_over)))), owner=False)
    env = k.env(None, True)
    env.update(env_over)
    sets = []
    for m in tk.MODELS:
        sets += ["--set", "port.%s=%d" % (m, (port_over or {}).get(m, k.port))]
    code = ("import sys, json\nsys.path.insert(0, sys.argv[1])\nimport ttaw_p5_lib as lib\nenv = json.loads(sys.argv[2])\nsets = json.loads(sys.argv[3])\n"
            "fake, problems = lib.fake_guard(env, True, sets)\nprint(json.dumps(problems))\n")
    p = subprocess.run([tk.PY, "-B", "-I", "-c", code, os.path.join(repo, "scripts", "tt"), json.dumps(env), json.dumps(sets)], cwd=repo, env={"PATH": env["PATH"]},
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return ["probe failed: %s" % p.stderr[-200:]]


def p_guard_port(repo):
    probs = guard_probe(repo, {}, {"yolox": 20000})
    return any("20000" in x for x in probs), "problems %s" % probs[:2]


def p_guard_home(repo):
    probs = guard_probe(repo, {"TTAW_HOME": "/var/tmp/ttaw-p5-probe-nonexistent"})
    return any("TTAW_HOME" in x for x in probs), "problems %s" % probs[:2]


MUTATIONS = (
    # name, edits, flow, [(check name, predicate on the run result)], static check names that must also catch it (None = not static)
    ("drop the restore in finally (may_restore=False)",
     [("scripts/tt/ttaw_p5.py", 'finish_session(ctx, S, cause, may_restore=may_restore, no_restore=no_restore, reason=getattr(a, "reason", None))',
       'finish_session(ctx, S, cause, may_restore=False, no_restore=no_restore, reason=getattr(a, "reason", None))')], "run",
     [("restore ran exactly once", p_restore_once), ("restore verified and pending file cleared", p_pending_cleared), ("owner stack back up", p_owner_back)]),
    ("restore before the final stop",
     [("scripts/tt/ttaw_p5.py", "                chip_free = final_stop(ctx, S)", "                restore_owner(ctx, S, no_restore=no_restore, reason=reason)\n                chip_free = final_stop(ctx, S)")], "run",
     [("restore ran exactly once", p_restore_once), ("final.stop precedes restore", p_stop_before_restore)]),
    ("Popen.terminate replaced by a hard kill",
     [("scripts/tt/ttaw_p5_lib.py", "proc.terminate()", "proc.kill()")], "run_timeout",
     [("a timed-out child gets SIGTERM and ends by itself", p_sigterm)]),
    ("stop failure lines ignored (the stop is judged by rc and the container only)",
     [("scripts/tt/ttaw_p5.py", 'hard = [("%s %s" % tuple(x)).strip() for x in parsed["fail_lines"] if re.match(r"^(fuser|f" "lock)", x[0])]', "hard = []")], "run_postcheck",
     [("a [FAIL] stop line makes the swap infra_failed", p_postcheck_infra)]),
    ("owner_stopped.txt not written",
     [("scripts/tt/ttaw_p5.py", 'write_text(S.path("owner_stopped.txt"), owner_commands_text(ctx, S, sid, renv, args_rviz, lock))', "pass")], "begin_takedown",
     [("owner_stopped.txt exists and the take-down is accepted", p_owner_stopped)]),
    ("start step without --no-request",
     [("scripts/tt/ttaw_p5.py", 'run_call(ctx, S, ctx.cli_argv("up", to_spec, "--no-request"), step_id, attempt, "up_start")',
       'run_call(ctx, S, ctx.cli_argv("up", to_spec), step_id, attempt, "up_start")')], "run",
     [("exactly one start and one smoke per swap", p_start_smoke_counts)]),
    ("warm judged per package verdict again (a PARTIAL package with its served profile recorded counts as not warm)",
     [("scripts/tt/ttaw_p5.py", '    return verdict == "WARM" or (verdict == "PARTIAL" and profile in record_profiles(entry))', '    return verdict == "WARM"')], "run",
     [("a correct warm step leaves no cache_not_warm cell and no warm deviation", p_no_warm_flags)]),
    ("fake guard accepts port 20000",
     [("scripts/tt/ttaw_p5_lib.py", "elif int(value) == REAL_PORT:", "elif False:")], "function",
     [("port 20000 is refused by the fake guard", None)]),
    ("fake guard allows a non-temp TTAW_HOME",
     [("scripts/tt/ttaw_p5_lib.py", "if not _under(probe, tmp):", "if False:")], "function",
     [("a TTAW_HOME outside the temp root is refused by the fake guard", None)]),
)


def mutation_job(i):
    name, edits, flow, _preds = MUTATIONS[i]
    if flow == "function":
        def fn():
            repo = tk.copy_repo(os.path.join(tk.tmp_root(), "mut%d-repo" % i))
            for rel_path, old, new in edits:
                path = os.path.join(repo, rel_path)
                text = open(path).read()
                if old not in text:
                    return {"error": "mutation target not found in %s: %r" % (rel_path, old[:70])}
                with open(path, "w") as fh:
                    fh.write(text.replace(old, new))
            return {"repo": repo, "function": True}
        return fn
    if flow == "run_timeout":
        def fn():
            repo = tk.copy_repo(os.path.join(tk.tmp_root(), "mut%d-repo" % i))
            for rel_path, old, new in edits:
                path = os.path.join(repo, rel_path)
                text = open(path).read()
                if old not in text:
                    return {"error": "mutation target not found in %s: %r" % (rel_path, old[:70])}
                with open(path, "w") as fh:
                    fh.write(text.replace(old, new))
            k = tk.Kit("mut%d" % i, repo=repo, hung=False)
            r = k.run("--plan", plan_with(replay_node=3), "run", "--cycles", "1", "--side-swap", "no", session="mut%d" % i,
                      env={"FAKE_NODE_YOLOX_SLEEP": "40", "FAKE_NODE_TRAP_TERM": "1"})
            return {"kit": k, "sid": "mut%d" % i, "res": r, "repo": repo}
        return fn
    return job_mutation("mut%d" % i, edits, flow)


def sec_mutations():
    base = {"run": R("flow1"), "run_postcheck": R("postcheck"), "run_timeout": R("timeout"), "begin_takedown": None}
    rs = R("resume")
    if rs:
        base["begin_takedown"] = {"kit": rs["kit"], "sid": rs["sid"], "takedown": rs["runs"]["takedown"]}
    repo_probe = REPO
    check(p_guard_port(repo_probe)[0], "mutation baseline: the unchanged fake guard refuses port 20000", str(p_guard_port(repo_probe)))
    check(p_guard_home(repo_probe)[0], "mutation baseline: the unchanged fake guard refuses a non-temp TTAW_HOME", str(p_guard_home(repo_probe)))
    check(not scan_root(REPO), "mutation baseline: the unchanged sources pass the static scan")
    n_detected = 0
    for i, (name, edits, flow, preds) in enumerate(MUTATIONS):
        res = R("mut%d" % i)
        if not res:
            continue
        failed = []
        if flow == "function":
            fn = p_guard_port if "20000" in name else p_guard_home
            ok, why = fn(res["repo"])
            if not ok:
                failed.append("%s (%s)" % (preds[0][0], why))
        else:
            b = base.get(flow)
            for cname, pred in preds:
                if b is not None:
                    bok, bwhy = pred(b)
                    check(bok, "mutation baseline: `%s` holds on the unmutated run" % cname, bwhy)
                ok, why = pred(res)
                if not ok:
                    failed.append("%s (%s)" % (cname, why))
        stat = scan_root(res["repo"])
        if stat:
            failed.append("static scan: %s" % ", ".join(sorted(set(p[0] for p in stat))))
        check(bool(failed), "mutation `%s` is caught by at least one named check" % name, "no check failed on the mutated copy")
        if failed:
            n_detected += 1
            print("     caught by: %s" % "; ".join(failed)[:300])
    check(n_detected >= 6, "at least six of the mutations are caught (%d of %d)" % (n_detected, len(MUTATIONS)))


# =====================================================================================================================
# 7b. the fakes themselves (what they refuse)
# =====================================================================================================================
def sec_testkit_fakes_refuse():
    k = tk.Kit("selftest", owner=False)
    ts = os.path.join(k.stubs, "ttserve.sh")
    pkg = k.cfg.models["yolox"].package
    base = {"TTSERVE_DEVICE_ID": "0", "TTSERVE_PORT": str(k.port)}

    def tt(args, over=None, env_over=None):
        env = k.env(dict(base, **(over or {})), True)
        k.assert_guard_vars(env)                  # the guard variables are temporary ...
        env.update(env_over or {})                # ... except where a refusal test breaks one on purpose (the fake must refuse it)
        p = subprocess.run([ts] + args, env=env, cwd=k.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
        return tk.Res(p.returncode, p.stdout, p.stderr)
    r = tt(["start", "gr00t-p150", "default"])
    check(r.rc == 98 and "allow-list" in r.err, "fake ttserve refuses a model that is not in its allow-list (exit 98)", repr(r))
    r = tt(["start", pkg, "clip6"], {"TTSERVE_PORT": "20000"})
    check(r.rc == 97 and "20000" in r.err, "fake ttserve refuses port 20000 (exit 97)", repr(r))
    r = tt(["start", pkg, "clip6"], None, {"TTAW_HOME": "/var/tmp/ttaw-p5-selftest-nonexistent"})
    check(r.rc == 97 and "outside the temp root" in r.err and not os.path.exists("/var/tmp/ttaw-p5-selftest-nonexistent"), "fake ttserve refuses a TTAW_HOME outside the temp root (exit 97) and creates nothing there", repr(r))
    for verb in ("flash", "reset", "wait", "preflight"):
        r = tt([verb, pkg, "clip6"])
        check(r.rc == 99, "fake ttserve answers start|smoke|stop|status only: `%s` exits 99" % verb, repr(r))
    r = tt(["status", pkg, "clip6"])
    check(r.rc == 0 and "container:  gone" in r.out, "fake ttserve status of a server that is not there: exit 0, container gone", repr(r))
    r = tt(["smoke", pkg, "clip6"])
    check(r.rc == 1 and "is not running" in r.out, "fake ttserve smoke without a running server: exit 1", repr(r))
    # the stub docker
    def dk(*args):
        env = k.env(None, True)
        p = subprocess.run(["docker"] + list(args), env=dict(env), cwd=k.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        return tk.Res(p.returncode, p.stdout, p.stderr)
    for args in (["run", "x"], ["rm", "-f", "x"], ["logs", "-f", "x"], ["pull", "x"], ["exec", "ttaw-aw-viz", "bash"], ["network", "create", "n"], ["system", "prune"]):
        r = dk(*args)
        check(r.rc == 99 and "FORBIDDEN" in r.err or (args[0] == "exec" and r.rc != 0) or (args[0] == "network" and r.rc == 0), "stub docker: `docker %s` is refused or unknown" % " ".join(args), repr(r))
    check(any(c["forbidden"] for c in k.docker_calls()), "stub docker: a forbidden call is logged as forbidden")
    r = dk("version", "--format", "{{.Server.Version}}|{{.Server.Platform.Name}}")
    check(r.rc == 0 and r.out.startswith("28."), "stub docker: version answers a 28.x engine", repr(r))
    for prog, code in (("tt-smi", 97), ("tt-model", 98)):
        p = subprocess.run([os.path.join(k.stubs, prog), "-s"], env=k.env(None, True), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        check(p.returncode == code, "stub %s exits %d (and is logged as a forbidden call)" % (prog, code))
    check(len(k.forbidden_calls()) == 2, "the forbidden-call ledger holds the two stub calls", str(k.forbidden_calls()))
    # a fake node script refuses without a server and with port 20000
    p = subprocess.run([os.path.join(k.nodes, "replay_yolox.sh"), "/b", "--backend", "tt", "--tt-url", "http://tt-model-x:%d" % k.port, "--out", os.path.join(k.root, "o")],
                       env=k.env(None, True), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p.returncode == 3 and "no server answers" in p.stderr, "fake node script without a server: refused (exit 3)", p.stderr)
    p = subprocess.run([os.path.join(k.nodes, "replay_yolox.sh"), "/b", "--backend", "tt", "--tt-url", "http://tt-model-x:20000", "--out", os.path.join(k.root, "o")],
                       env=k.env(None, True), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p.returncode == 97 and "20000" in p.stderr, "fake node script refuses port 20000 (exit 97)", p.stderr)
    p = subprocess.run([os.path.join(k.nodes, "replay_yolox.sh"), "/b", "--backend", "tensorrt"], env=k.env(None, True), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p.returncode == 2, "fake node script wants --backend tt (exit 2 otherwise)")
    check(all(os.access(os.path.join(k.stubs, n), os.X_OK) for n in ("docker", "nvidia-smi", "ttserve.sh", "run_rviz_sim.sh", "tt-smi", "tt-model")) and
          all(os.access(os.path.join(k.nodes, n), os.X_OK) for n in tk.NODE_SCRIPT_NAMES), "every stub and fake script is executable")
    check(all('"fake": True' in tk.read(os.path.join(k.dstate, "containers", n)) or '"fake": true' in tk.read(os.path.join(k.dstate, "containers", n)) for n in os.listdir(os.path.join(k.dstate, "containers"))),
          "every container record of the stub docker says fake")


# =====================================================================================================================
# 8. recipes against the REAL scripts, read-only (--dry-run, parameter files into a temporary directory)
# =====================================================================================================================
def real_home():
    return os.environ.get("TTAW_HOME") or os.path.expanduser("~/ttaw-phase0")


def expand(argv, values):
    out = []
    for a in argv:
        for key, v in values.items():
            a = a.replace("{%s}" % key, v)
        out.append(a)
    return out


def sec_recipes_real_scripts():
    home = real_home()
    need = [os.path.join(home, "data", "bags", b, "metadata.yaml") for b in ("pandaset_019_yolox_front", "pandaset_019_bevdet", "pandaset_019_bevformer", "pandaset_019")]
    need += [os.path.join(home, "aw_ws_tt", "src", "universe", "autoware_universe", "perception", p, "config", f)
             for p, f in (("autoware_tensorrt_bevdet", "bevdet.param.yaml"), ("autoware_tensorrt_bevformer", "bevformer.param.yaml"))]
    missing = [p for p in need if not os.path.isfile(p)]
    if missing:
        skip("recipe dry-runs against the real scripts", "data absent under %s (%s ...)" % (home, missing[0]))
        return
    for script in ("replay_yolox.sh", "replay_bevdet.sh", "replay_bevformer.sh", "replay_cp.sh", "make_tt_bevdet_param.py", "make_tt_bevformer_param.py", "run_planning_sim.sh", "run_logging_p3.sh"):
        if not os.path.isfile(os.path.join(REPO, "scripts", "autoware", script)):
            skip("recipe dry-runs against the real scripts", "scripts/autoware/%s is absent" % script)
            return
    k = tk.Kit("recipes", owner=False, derived=True)
    tmp = os.path.join(k.root, "scratch")
    os.makedirs(tmp)
    env = {"PATH": k.stubs + os.pathsep + os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.path.expanduser("~"), "TTAW_HOME": home, "LANG": "C.UTF-8",
           "FAKE_ROOT": k.fake_root, "FAKE_DSTATE": k.dstate, "TTAW_CHIP_LOCK": k.lock}
    # the real tree must not change: remember what a dry run might touch
    watch_paths = [os.path.join(home, "logs"), os.path.join(home, "run")]
    before = [(p, sorted(os.listdir(p))) for p in watch_paths if os.path.isdir(p)]

    def sh(argv, extra=None, timeout=120):
        e = dict(env)
        e.update(extra or {})
        p = subprocess.run(argv, env=e, cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=timeout)
        return tk.Res(p.returncode, p.stdout, "")
    ini = k.cfg
    urls = {}
    for key, spec in (("yolox", "yolox"), ("bevdet", "bevdet"), ("bevformer", "bevformer:accurate"), ("planner", "diffusion-planner"), ("centerpoint", "centerpoint:base")):
        r = sh([tk.PY, "-B", "-I", "scripts/tt/autoware_tt.py", "--layout", "machine1", "url", spec])
        urls[key] = r.out.strip().splitlines()[-1] if r.rc == 0 and r.out.strip() else ""
        check(urls[key].startswith("http://tt-model-") and urls[key].endswith(":20000"), "real CLI: `url %s` answers the in-network URL on 20000" % spec, repr(r))
    deadlines = {"bevdet": str(ini.models["bevdet"].timeout_ms), "bevformer": str(ini.models["bevformer"].timeout_ms)}
    # --- parameter makers: BEVFormer front_stamp + -accurate URL, BEVDet timeout 300 + jpeg q95
    params = {}
    for key in ("bevdet", "bevformer"):
        pm = PLAN["modules"][key]["param_maker"]["argv"]
        dst = os.path.join(tmp, "%s.param.yaml" % key)
        argv = expand(pm, {"home": home, "param": dst, "url": urls[key], "deadline_ms": deadlines[key]})
        r = sh(argv)
        body = tk.read(dst) if os.path.isfile(dst) else ""
        check(r.rc == 0 and body, "real %s: the parameter maker of the plan runs (read-only src, dst in a temp dir)" % key, repr(r))
        params[key] = dst
        if key == "bevformer":
            check("front_stamp" in body and urls["bevformer"] in body and "-accurate" in body, "real BEVFormer param file: ref_time_source front_stamp and the -accurate URL", body[-500:])
            check(re.search(r"request_timeout_ms:\s*450\b", body) and re.search(r"jpeg_quality:\s*95\b", body), "real BEVFormer param file: deadline 450 ms from the ini and jpeg q95")
        else:
            check(re.search(r"request_timeout_ms:\s*300\b", body) and re.search(r"jpeg_quality:\s*95\b", body) and "jpeg" in body, "real BEVDet param file: timeout 300 and jpeg q95 (the unmeasured draft deadline)", body[-500:])
        check(not os.path.exists(os.path.join(REPO, "%s.param.yaml" % key)), "the parameter maker wrote nothing into the repository")
    # --- replay scripts --dry-run
    bag_of = lambda key: os.path.join(home, "data", "bags", PLAN["modules"][key]["bag"]["name"])        # noqa: E731
    for key in ("yolox", "bevdet", "bevformer"):
        rec = PLAN["modules"][key]["recipe"]["argv"]
        out = os.path.join(tmp, "out_" + key)
        argv = expand(rec, {"bag": bag_of(key), "url": urls[key], "param": params.get(key, ""), "label": "c1-" + key, "out": out})
        r = sh(argv + ["--dry-run"])
        check(r.rc == 0 and "--backend tt" in r.out and "ttaw_in" in r.out, "real %s: `%s --dry-run` accepts the recipe argv (exit 0, prints the container commands)" % (key, os.path.basename(argv[0])), repr(r)[-600:])
        check(not os.path.exists(out), "real %s: the dry run created no output directory" % key)
        if key == "bevformer":
            check("--ready-regex" not in " ".join(argv) and "bevformer tt: ready" not in r.out, "real bevformer: the recipe never waits for the 'bevformer tt: ready' line (deadlock)")
    alt = PLAN["modules"]["centerpoint"]["alt_recipes"]["replay"]
    argv = expand(alt["recipe"]["argv"], {"bag": os.path.join(home, "data", "bags", alt["bag"]["name"]), "label": "c1-cp", "out": os.path.join(tmp, "out_cp"), "url": urls["centerpoint"]})
    r = sh(argv + ["--dry-run"])
    check(r.rc == 0 and "--backend tt" in r.out and urls["centerpoint"] in r.out, "real centerpoint replay option: replay_cp.sh --dry-run accepts the recipe argv and uses the plan's server URL", repr(r)[-400:])
    # --- the integrated launches: the CLI's delegation equals the recipe
    for key, verb_args in (("planner", ["launch", "planning", "--backend", "tt"]), ("centerpoint", ["launch", "logging", "--backend", "tt", "--profile", "base"])):
        rec = PLAN["modules"][key]["recipe"]["argv"]
        tail = expand(rec[rec.index("--") + 1:], {"label": "c1-" + key})
        r = sh([tk.PY, "-B", "-I", "scripts/tt/autoware_tt.py", "--layout", "machine1", "--dry-run"] + verb_args + ["--"] + tail, {"SIM_LOG_ROOT": tmp})
        m = re.search(r"autoware-tt: delegating(?: with [^\n]*?)?: (\S*run_\w+\.sh .+)$", r.out, re.M)
        import shlex
        got = shlex.split(m.group(1)) if m else []
        check(r.rc == 0 and got and got[-len(tail):] == tail, "real `launch %s --backend tt --dry-run`: the delegated argv ends with the recipe's passthrough" % verb_args[1], repr(r)[-500:])
        check("--tt-url" in got and got[got.index("--tt-url") + 1] == urls[key] and "--backend" in got, "real `launch %s`: it delegates with --backend tt and the server URL of the spec" % verb_args[1], str(got))
        if key == "planner":
            check("--no-gpu" in got, "real `launch planning`: --no-gpu reaches the script (the GPU stays hidden)")
    after = [(p, sorted(os.listdir(p))) for p in watch_paths if os.path.isdir(p)]
    check(before == after, "the real-script dry runs created nothing under the real $TTAW_HOME/logs or /run")
    check(k.forbidden_calls() == [] and not [c for c in k.docker_calls() if c["forbidden"]] and not [c for c in k.docker_calls() if c["argv"][:1] in (["stop"], ["rm"])],
          "real-script dry runs: no forbidden docker verb, no docker stop or rm, no tt-smi, no tt-model")


# =====================================================================================================================
# main
# =====================================================================================================================
SECTIONS = (
    (sec_static_scan, ()), (sec_guards_no_chip, ()), (sec_guards_fake, ()),
    (sec_flow_cycles3, ("flow3",)), (sec_flow_cycles1, ("flow1",)),
    (sec_fail_up_rc4, ("rc4",)), (sec_fail_start_twice, ("start2",)), (sec_fail_node_refusal, ("noderefuse",)), (sec_fail_distance_only, ("distance",)),
    (sec_fail_unclean_stop, ("unclean",)), (sec_fail_boot_after_unclean, ("pin",)), (sec_lock_queue, ("lockwait", "pending", "pendingcap", "slowfail", "slowtimeout", "boottimeout", "queue", "queue2")),
    (sec_postcheck_and_gpu, ("postcheck", "gpu")), (sec_timeout_sigterm, ("timeout",)), (sec_restore_failures, ("rviz9", "rviz10", "exit8")),
    (sec_signals, ("sig_int_down", "sig_hup_down", "sig_term_node", "sig_int2")), (sec_crash_and_restore_only, ("crash",)), (sec_resume_by_hand, ("resume",)),
    (sec_hold_limit, ("hold",)), (sec_drift, ("drift_single", "drift_run")), (sec_early_end_and_stuck_viz, ("end_early", "viz_stuck")), (sec_dry_runs, ("dry",)),
    (sec_real_mode_refusals, tuple(sorted(REAL_ROWS)) + ("derived",)),
    (sec_units, ()), (sec_mesh_prior, ("mesh_prior",)), (sec_mesh_run, ("mesh_run", "mesh_ctl")), (sec_hand_crash, ("hand_crash",)),
    (sec_report_twice, ("report_twice",)),
    (sec_warm_judgement, ("warmskip",)),
    (sec_mutations, ("flow1", "postcheck", "timeout", "resume") + tuple("mut%d" % i for i in range(len(MUTATIONS)))),
    (sec_testkit_fakes_refuse, ()), (sec_recipes_real_scripts, ()),
)


def register_all():
    build_jobs()
    for name, (setup, data, skip_bags) in REAL_ROWS.items():
        JOBS[name] = real_variant(name, setup, data, skip_bags)
    JOBS["derived"] = derived_job()
    for i in range(len(MUTATIONS)):
        JOBS["mut%d" % i] = mutation_job(i)


def real_paths_snapshot():
    home = real_home()
    snap = {"p5": sorted(n for n in os.listdir(os.path.join(home, "logs")) if n.startswith("p5_")) if os.path.isdir(os.path.join(home, "logs")) else None,
            "hold": os.path.exists(os.path.join(home, "tmp", "HOLD_HEAVY")), "pending": os.path.exists(os.path.join(home, "logs", "p5_RESTORE_PENDING.txt")),
            "warm_stamps": sorted(os.listdir(os.path.join(home, "run", "autoware_tt", "warm"))) if os.path.isdir(os.path.join(home, "run", "autoware_tt", "warm")) else None,
            "started": sorted(os.listdir(os.path.join(home, "run", "autoware_tt", "started"))) if os.path.isdir(os.path.join(home, "run", "autoware_tt", "started")) else None,
            "cache_root": os.stat(os.path.expanduser("~/.cache/tt-model")).st_mtime if os.path.isdir(os.path.expanduser("~/.cache/tt-model")) else None}
    return snap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    only, workers = None, 6
    i = 0
    while i < len(argv):
        if argv[i] == "--only" and i + 1 < len(argv):
            only = set(argv[i + 1].split(","))
            i += 1
        elif argv[i] == "--workers" and i + 1 < len(argv):
            workers = int(argv[i + 1])
            i += 1
        elif argv[i] == "--list":
            for fn, jobs in SECTIONS:
                print("%-34s %s" % (fn.__name__.replace("sec_", ""), " ".join(jobs)))
            return 0
        else:
            print("usage: test_ttaw_p5.py [--only SECTION[,SECTION]] [--list] [--workers N]")
            return 2
        i += 1
    WORKERS[0] = workers
    register_all()
    chosen = [(fn, jobs) for fn, jobs in SECTIONS if only is None or fn.__name__.replace("sec_", "") in only]
    t0 = time.time()
    real_before = real_paths_snapshot()
    want = []
    for _fn, jobs in chosen:
        for j in jobs:
            if j not in want:
                want.append(j)
    ensure(*want)
    for fn, _jobs in chosen:
        T.section(fn)
    real_after = real_paths_snapshot()
    check(real_before == real_after, "the real $TTAW_HOME and ~/.cache are untouched by the whole suite (no p5 session, no HOLD_HEAVY, no pending file, no warm stamp, no started record)",
          "%s\n%s" % (real_before, real_after))
    print("    (whole suite took %.0f s)" % (time.time() - t0))
    return T.summary()


if __name__ == "__main__":
    sys.exit(main())
