#!/usr/bin/env python3
"""test_ttaw_p5_report.py - tests of the Phase 5 library, the extractors, the report, the dashboard and the documents, chip-free.

  AUTOWARE_TT_NO_CHIP=1 python3 -B -I scripts/tt/test_ttaw_p5_report.py [--only SECTION[,SECTION...]] [--list]

Hand-run, no pytest. One line per check: `PASS what` / `FAIL what` / `SKIP what: reason`, then a last line
`test_ttaw_p5_report: N checks passed` (or `M FAILED`). Exit 0 only when nothing FAILed.

What it covers
  * scripts/tt/ttaw_p5_lib.py     unit checks: the percentile method of the Phase 3 tools, summarize, the plan fingerprint, the first-completed-attempt rule,
                                  chain drift, the allow-list of external calls, the fake guard, the parsers of ttserve's text, the swap arithmetic
  * scripts/tt/ttaw_p5_extract.py a generated sqlite3 bag with known stamps against a pure-python reference (and a hash before and after: read-only),
                                  CDR decoding, canned run directories, markers that do not match, and read-only comparisons with REAL past runs
  * scripts/tt/ttaw_p5_report.py  one REAL fake run of three cycles (the testkit) copied into synthetic FIXTURE sessions, one change per branch: every readiness
                                  item is evaluated and the verdict is computed from the records
  * scripts/tt/ttaw_dashboard.py  the page is parsed (html.parser, xml.etree) and judged; two renders are byte-identical; the committed draft equals a fresh render
  * docs/phase5/                  reference_numbers.json (every number carries its source line), README.md lint, the git scope of the whole phase
Nothing is written into the repository; no chip, container, server or real $TTAW_HOME is touched (real past data is only READ).
"""
import copy
import hashlib
import html.parser
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ttaw_p5_lib as lib  # noqa: E402
import ttaw_p5_extract as ex  # noqa: E402
import ttaw_p5_report as rp  # noqa: E402
import ttaw_dashboard as db  # noqa: E402
import ttaw_p5_testkit as tk  # noqa: E402

T = tk.Counter("test_ttaw_p5_report")
check, skip = T.check, T.skip
PLAN_PATH = os.path.join(REPO, "config", "ttaw_p5_plan.json")
PLAN, PLAN_SHA = lib.load_plan(PLAN_PATH)
MODS = lib.MODULES
BANNED = ["chip" + " window", "chip" + "-window", "tail" + " shortening",
          "\uce69 \ucc3d", "\uaf2c\ub9ac \uc904\uc774\uae30", "\uce69 \ub2e8\ub3c5 \uce21\uc815 \uc2dc\uac04",
          "\ubc14\ub2e5\uac12", "\uac8c\uc774\ud2b8"]
SCRATCH = tempfile.mkdtemp(prefix="ttaw-p5-report-test-")


def real_home():
    return os.environ.get("TTAW_HOME") or os.path.expanduser("~/ttaw-phase0")


def w_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)
    return path


def w_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    return path


def r_json(path):
    with open(path) as fh:
        return json.load(fh)


def pct_ref(values, q):
    """The convention of the Phase 3 tools, written out here independently of lib.percentile."""
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


# =====================================================================================================================
# 1. the library
# =====================================================================================================================
def sec_lib_units():
    v = [10.0, 20.0, 30.0, 40.0, 50.0]
    got = dict((q, lib.percentile(v, q)) for q in (0.0, 0.1, 0.125, 0.25, 0.375, 0.5, 0.95, 0.99, 1.0))
    check(got == {0.0: 10.0, 0.1: 10.0, 0.125: 10.0, 0.25: 20.0, 0.375: 30.0, 0.5: 30.0, 0.95: 50.0, 0.99: 50.0, 1.0: 50.0},
          "percentile: sorted(v)[min(n-1, int(round(q*(n-1))))] with round half to even on a known vector (the Phase 3 method)", str(got))
    check(lib.percentile([50.0, 10.0, 30.0], 0.5) == 30.0 and lib.percentile([], 0.5) is None and lib.percentile([7.0], 0.99) == 7.0,
          "percentile: unsorted input, empty input (None) and one value")
    hundred = [float(i) for i in range(1, 101)]
    check(lib.percentile(hundred, 0.99) == pct_ref(hundred, 0.99) == 99.0 and lib.percentile(hundred, 0.5) == pct_ref(hundred, 0.5) == 51.0,
          "percentile: p99 and p50 of 1..100 equal the independent reference (99 and 51)")
    s = lib.summarize([3, None, 1.5, "x", 2, True, float("nan")])
    check(s == {"n": 3, "min": 1.5, "median": 2.0, "max": 3.0, "values": [3.0, 1.5, 2.0]}, "summarize: None, strings, booleans and NaN dropped; the raw list keeps the input order", str(s))
    check(lib.summarize([]) == {"n": 0, "min": None, "median": None, "max": None, "values": []}, "summarize: nothing gives n 0 and Nones (never 0)")
    canon = json.dumps(PLAN["readiness"], sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    check(lib.readiness_fingerprint(PLAN) == hashlib.sha256(canon.encode("ascii")).hexdigest()[:16] and len(lib.readiness_fingerprint(PLAN)) == 16,
          "readiness_fingerprint: first 16 hex of sha256 of the canonical JSON of the readiness block", lib.readiness_fingerprint(PLAN))
    p2 = copy.deepcopy(PLAN)
    p2["readiness"]["items"][0]["title"] += " "
    check(lib.readiness_fingerprint(p2) != lib.readiness_fingerprint(PLAN), "readiness_fingerprint: any change of the readiness block changes it")
    p3 = copy.deepcopy(PLAN)
    p3["order"] = list(reversed(p3["order"]))
    check(lib.readiness_fingerprint(p3) == lib.readiness_fingerprint(PLAN), "readiness_fingerprint: only the readiness block counts (the order of modules does not)")
    check(PLAN_SHA == hashlib.sha256(open(PLAN_PATH, "rb").read()).hexdigest(), "load_plan: the sha256 is the hash of the file BYTES")
    check(lib.plan_problems(PLAN) == [], "plan_problems: the committed plan has no defect", str(lib.plan_problems(PLAN))[:300])
    bad = copy.deepcopy(PLAN)
    bad["modules"]["yolox"]["container"] = ""
    bad["readiness"]["items"][0]["kind"] = "WRONG"
    check(len(lib.plan_problems(bad)) >= 2, "plan_problems: a missing container and a wrong item kind are both reported", str(lib.plan_problems(bad))[:300])
    check([i["id"] for i in PLAN["readiness"]["items"]] == list(lib.READINESS_IDS), "the plan lists the readiness items in the pre-registered order R1..R14, D1..D8")
    check(tuple(lib.MODULES) == ("planner", "centerpoint", "yolox", "bevdet", "bevformer") and lib.SIDE_MODULE == "bevformer-fast", "module keys are fixed, in this order")
    # first completed attempt
    d = os.path.join(SCRATCH, "sess_first")
    S = lib.Session.create(d, lib.new_manifest("t", d, fake=True))
    for att, st in ((1, "infra_failed"), (2, "ok"), (3, "bad_result")):
        S.write_step({"step_id": "c1.yolox.node", "kind": "node", "attempt": att, "status": st})
    S.write_step({"step_id": "c1.bevdet.node", "kind": "node", "attempt": 1, "status": "infra_failed"})
    S.write_step({"step_id": "c1.bevdet.node", "kind": "node", "attempt": 2, "status": "refused"})
    S.not_run("c1.bevformer.node", "node", "deferred: hold")
    check(S.first_completed("c1.yolox.node")["attempt"] == 2, "first_completed: the first attempt that is ok or bad_result IS the run (attempt 2, not 3)")
    check(S.first_completed("c1.bevdet.node") is None, "first_completed: infra_failed and refused attempts are not completed")
    check(S.first_completed("c1.bevformer.node") is None and S.attempts("c1.bevformer.node") == [], "first_completed: a not_run record is no attempt")
    check(S.next_attempt("c1.bevformer.node") == 2, "next_attempt: the number taken by a not_run record is taken")
    try:
        S.write_step({"step_id": "c1.yolox.node", "kind": "node", "attempt": 2, "status": "ok"})
        again = False
    except lib.SessionError:
        again = True
    check(again, "a step record is written once (the same step_id and attempt is refused)")
    before = {"a": "1", "b": "2", "gone": "3"}
    after = {"a": "1", "b": "X", "new": "4"}
    check(lib.chain_drift(before, after) == ["b", "gone", "new"] and lib.chain_drift(before, dict(before)) == [] and lib.chain_drift(None, None) == [],
          "chain_drift: a changed, a vanished and a new file are drift; equal pins are none")
    pins = lib.chain_hash(PLAN, REPO)
    check(pins and all(re.match(r"^[0-9a-f]{64}$", h) for k, h in pins.items() if not k.startswith("<unmatched>")), "chain_hash: every pinned file has a sha256", str(len(pins)))
    check("scripts/tt/ttserve.sh" in pins and "scripts/env.sh" in pins and "config/ttaw_p5_plan.json" in pins and "bin/ttaw-rehearsal" in pins, "chain_hash: ttserve.sh, env.sh, the plan and the wrapper are pinned")
    check(not [k for k in pins if "__pycache__" in k or k.endswith(".pyc")], "chain_hash: no cache file is pinned")
    check(lib.valid_session_id("w1") and lib.valid_session_id("20261123T101500Z") and not lib.valid_session_id("../x") and not lib.valid_session_id("W1") and not lib.valid_session_id(""),
          "session ids: a bare id or the UTC stamp; a path or an upper-case id is refused")
    check(lib.session_dir({"TTAW_HOME": "/x"}, "w1") == "/x/logs/p5_w1" and lib.restore_pending_file({"TTAW_HOME": "/x"}) == "/x/logs/p5_RESTORE_PENDING.txt"
          and lib.hold_heavy_file({"TTAW_HOME": "/x"}) == "/x/tmp/HOLD_HEAVY", "paths: S = $TTAW_HOME/logs/p5_<id>, the pending file, HOLD_HEAVY")
    ps = lib.planned_steps(PLAN, 3, True)
    check([x["step_id"] for x in ps][:7] == ["takedown", "warm.planner", "warm.centerpoint", "warm.yolox", "warm.bevdet", "warm.bevformer", "c1.planner.swap"] and len(ps) == 40
          and ps[-1]["step_id"] == "restore" and ps[-2]["step_id"] == "final.stop", "planned_steps(3 cycles, side swap): 40 steps from takedown to restore", str(len(ps)))
    check(len(lib.planned_steps(PLAN, 1, False)) == 18, "planned_steps(1 cycle, no side swap): 18 steps")


def sec_lib_call_allow_list():
    repo = REPO
    cli = ["python3", "-B", "-I", "scripts/tt/autoware_tt.py", "--layout", "machine1"]

    def kind(argv, env=None, fake=False):
        return lib.classify_call(argv, env or {}, fake, repo)
    ok = [(cli + ["down", "yolox"], "cli"), (cli + ["up", "bevformer:accurate", "--no-request"], "cli"), (cli + ["--json", "cache-check", "--no-hash"], "cli"),
          (cli + ["warm", "centerpoint:base"], "cli"), (cli + ["switch", "bevformer:fast", "--yes"], "cli"), (cli + ["down", "diffusion-planner", "--include-foreign"], "cli"),
          (cli + ["launch", "planning", "--backend", "tt", "--", "--no-gpu", "--route", "short"], "cli"),
          (cli + ["launch", "logging", "--backend", "tt", "--profile", "base", "--", "--label", "x"], "cli"),
          (["docker", "stop", "-t", "30", "ttaw-aw-viz"], "docker"), (["docker", "stop", "-t", "30", "ttaw-p3b-replay"], "docker"), (["docker", "rm", "ttaw-p5-sim"], "docker"),
          (["docker", "ps", "-a", "--format", "{{.Names}}"], "docker"), (["docker", "exec", "ttaw-aw-viz", "ps", "-eo", "args"], "docker"),
          (["docker", "logs", "-t", "--tail", "5", "tt-model-yolox-p150-clip6"], "docker"),
          (["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"], "nvidia-smi"),
          (["scripts/autoware/replay_yolox.sh", "/b", "--backend", "tt", "--tt-url", "http://x:20000"], "node"),
          (["python3", "-B", "-I", "scripts/autoware/make_tt_bevdet_param.py", "--backend", "tt", "--dst", "/x"], "param_maker"),
          (["scripts/autoware/run_rviz_sim.sh", "--backend", "tt", "--traffic", "7"], "restore"),
          (["scripts/tt/ttserve.sh", "stop", "diffusion-planner"], "ttserve")]
    for argv, want in ok:
        k, p = kind(argv)
        check(k == want and p is None, "allow-list: `%s` is allowed (%s)" % (" ".join(argv[:8]), want), str((k, p)))
    refused = [(cli + ["up", "centerpoint"], "bare MODEL without the explicit profile"), (cli + ["up", "yolox", "--allow-untested-chip"], "a flag that is not on the list"),
               (cli + ["down", "--all"], "down --all"), (cli + ["doctor"], "an unlisted verb"), (cli + ["prefetch", "--weights"], "prefetch"),
               (cli + ["launch", "planning", "--backend", "tensorrt"], "a tensorrt launch (the GPU path)"), (cli + ["launch", "planning", "--backend", "tt", "--", "--route", "short"], "launch planning without --no-gpu"),
               (cli + ["launch", "planning", "--backend", "tt", "--", "--no-gpu", "--rviz"], "launch with --rviz"), (cli + ["--config", "x.ini", "plan"], "--config"),
               (["python3", "scripts/tt/autoware_tt.py", "plan"], "python without -B -I"), (["python3", "-B", "-I", "scripts/tt/other.py"], "another python script"),
               (["docker", "run", "-it", "x"], "docker run"), (["docker", "stop", "-t", "30", "tt-model-yolox-p150-clip6"], "docker stop of a server"),
               (["docker", "stop", "-t", "30", "ttaw-aw-sim"], "docker stop of another ttaw container"), (["docker", "stop", "ttaw-aw-viz"], "docker stop without -t"),
               (["docker", "rm", "-f", "ttaw-p5-sim"], "docker rm -f"), (["docker", "rm", "ttaw-aw-viz"], "docker rm of the viz container"),
               (["docker", "exec", "ttaw-aw-viz", "bash", "-c", "x"], "docker exec bash"), (["docker", "exec", "ttaw-p3-sim", "ps"], "docker exec elsewhere"),
               (["docker", "logs", "-f", "x"], "docker logs -f"), (["docker", "network", "create", "x"], "docker network create"), (["docker", "pull", "x"], "docker pull"),
               (["nvidia-smi"], "nvidia-smi without the query"), (["nvidia-smi", "-r"], "nvidia-smi reset"),
               (["scripts/autoware/replay_yolox.sh", "/b", "--backend", "tensorrt"], "replay with the tensorrt backend"),
               (["scripts/autoware/replay_yolox.sh", "/b", "--backend", "tt", "--no-gpu"], "replay --no-gpu (the negative control)"),
               (["/tmp/replay_yolox.sh", "/b", "--backend", "tt"], "a copy of a node script"), (["/tmp/run_rviz_sim.sh", "--backend", "tt"], "the restore from a copy"),
               (["scripts/autoware/run_rviz_sim.sh", "--backend", "tensorrt"], "the restore with --backend tensorrt"),
               (["scripts/tt/ttserve.sh", "start", "yolox-p150", "clip6"], "the real ttserve start"), (["scripts/tt/ttserve.sh", "stop", "yolox-p150"], "the real ttserve stop of another model"),
               (["sudo", "ls"], "sudo"), (["tt-smi", "-s"], "tt-smi"), (["tt-flash", "x"], "tt-flash"), (["bash", "-c", "ls"], "bash -c"), (["kill", "-9", "1"], "kill"), (["pkill", "x"], "pkill")]
    for argv, why in refused:
        k, p = kind(argv)
        check(p is not None, "allow-list: refused: %s" % why, str((k, p)))
    k, p = kind(["/tmp/fake/ttserve.sh", "start", "a", "b"], {"AUTOWARE_TT_TTSERVE": "/tmp/fake/ttserve.sh"}, True)
    check((k, p) == ("ttserve", None), "allow-list: the fake ttserve verbs start|smoke|stop|status in a fake session", str((k, p)))
    k, p = kind(["/tmp/fake/ttserve.sh", "flash", "a", "b"], {"AUTOWARE_TT_TTSERVE": "/tmp/fake/ttserve.sh"}, True)
    check(p is not None, "allow-list: any other verb of the fake ttserve is refused")
    k, p = kind(["/tmp/fake/ttserve.sh", "start", "a", "b"], {"AUTOWARE_TT_TTSERVE": "/tmp/fake/ttserve.sh"}, False)
    check(p is not None, "allow-list: the fake ttserve is refused outside a fake session")
    try:
        lib.check_call(["sudo", "ls"], {}, False, repo)
        raised = False
    except lib.CallRefused:
        raised = True
    check(raised, "check_call raises CallRefused (exit 3) for a call that is not allowed")
    ok_args = [("docker", ["ps"]), ("docker", ["stop", "-t", "30", "ttaw-aw-viz"])]
    check(all(lib.docker_args_problem(a) is None for _n, a in ok_args) and lib.docker_args_problem(["kill", "x"]) is not None, "docker_args_problem: ps and stop -t 30 ttaw-aw-viz pass, kill does not")


def sec_lib_fake_guard_unit():
    tmp = tempfile.gettempdir()
    k = tk.Kit("unit_guard", owner=False)
    env = k.env(None, True)
    sets = k.sets()
    fake, probs = lib.fake_guard(env, True, [sets[i + 1] for i in range(0, len(sets), 2)])
    check(fake is True and probs == [], "fake_guard: a complete temporary world is accepted", str(probs))
    fake, probs = lib.fake_guard(env, False, [])
    check(fake is False and any("AUTOWARE_TT_TTSERVE" in x for x in probs), "fake_guard: AUTOWARE_TT_TTSERVE without the flag is a problem", str(probs))
    fake, probs = lib.fake_guard(dict((a, b) for a, b in env.items() if a not in lib.FAKE_ONLY_ENV and not a.startswith("TTAW_P5_FAKE_") and a != "AUTOWARE_TT_TTSERVE"), False, [])
    check(probs == [], "fake_guard: no flag and no fake variable is fine")
    pairs = [sets[i + 1] for i in range(0, len(sets), 2)]
    for var, val in (("TTAW_HOME", "/var/tmp/x"), ("HOME", "/var/tmp"), ("TTAW_CHIP_LOCK", "/var/tmp/l"), ("TTAW_STAMP_DIR", "/var/tmp/s"), ("TTAW_TTM_CACHE_ROOT", "/var/tmp/c")):
        e2 = dict(env)
        e2[var] = val
        fake, probs = lib.fake_guard(e2, True, pairs)
        check(any(var in x for x in probs), "fake_guard: %s outside %s is a problem" % (var, tmp), str(probs))
    e2 = dict(env)
    e2["AUTOWARE_TT_TTSERVE"] = os.path.join(REPO, "scripts", "tt", "ttserve.sh")
    check(any("REAL" in x for x in lib.fake_guard(e2, True, pairs)[1]), "fake_guard: the real ttserve.sh is a problem")
    p20000 = list(pairs)
    p20000[2] = "port.yolox=20000"
    check(any("20000" in x for x in lib.fake_guard(env, True, p20000)[1]), "fake_guard: port 20000 for a model is a problem")
    check(any("port.yolox" in x for x in lib.fake_guard(env, True, pairs[:2] + pairs[3:])[1]), "fake_guard: a model without a port override is a problem")
    check(any("1024" in x for x in lib.fake_guard(env, True, ["port.%s=22" % m for m in lib.INI_MODELS])[1]), "fake_guard: a port below 1024 is a problem")
    e2 = dict(env)
    e2["PATH"] = "/usr/bin:/bin"
    check(any("docker" in x for x in lib.fake_guard(e2, True, pairs)[1]), "fake_guard: no stub docker on PATH is a problem")


def sec_lib_parsers():
    clean = ("[ttserve] stop c: container=running holder pid=1 alive=yes phase=ready\n[ttserve] tt-model stop took 1.4 s\n[ttserve] clean shutdown: SIGTERM honoured\n"
             "[ttserve] total stop time 2.5 s; holder phase exited, exit code '0'\n  [ ok ] container    c removed\n  [ ok ] flock        l acquired and released: free\n")
    p = lib.parse_stop_text(clean)
    check(p["tt_model_stop_s"] == 1.4 and p["total_stop_s"] == 2.5 and p["clean"] is True and p["holder_phase"] == "exited" and p["exit_code"] == "0" and p["post_check"] is True and p["fail_lines"] == [],
          "parse_stop_text: a clean stop (times, phase, exit code, [ ok ] lines)", str(p))
    dirty = ("[ttserve] WARNING: the stop was NOT clean (tt-model killed the server and/or reset the mesh): see x\nmesh reset requested\n  [FAIL] flock        l is still held\n")
    p = lib.parse_stop_text(dirty)
    check(p["clean"] is False and p["mesh_reset_lines"] and p["fail_lines"] == [["flock", "l is still held"]] and p["post_check"] is False, "parse_stop_text: 'NOT clean', a mesh reset and a [FAIL] line", str(p))
    p = lib.parse_stop_text("nothing useful")
    check(p["tt_model_stop_s"] is None and p["total_stop_s"] is None and p["clean"] is None and p["post_check"] is None, "parse_stop_text: values not in the text are None, never 0")
    stamped = "+0.100 [ttserve] tt-model stop took 3.5 s\n+0.200 [ttserve] clean shutdown: x\n"
    check(lib.parse_stop_text(stamped)["tt_model_stop_s"] == 3.5, "parse_stop_text: understands line-stamped console text")
    r = lib.parse_ready_line("[ttserve] READY: phase=ready /health=ok, 12.3 s after the start call")
    check(r == {"phase": "ready", "health": "ok", "seconds_after_start_call": 12.3} and lib.parse_ready_line("x") is None, "parse_ready_line")
    w = lib.parse_ready_in("autoware-tt: yolox ready in 54.5 s (COLD boot, JIT cache 0 B -> 1.2 GB); record written under /s")
    check(w and w["ready_s"] == 54.5 and w["boot_kind"] == "COLD" and w["spec"] == "yolox", "parse_ready_in: the `ready in X s (COLD boot ...)` line of warm", str(w))
    b = lib.parse_boot_summary("  lock wait (spawn -> lock held)         : 0.1 s\n  in-lock pre-flight                     : 0.4 s\n  tt-model serve (prefetch+run+ready)    : 55.0 s\n"
                               "  container started -> 'startup complete': 53.0 s  (JIT)\n  start call -> serve returned (READY)   : 56.1 s\n  /info boot_ms / warmup_ms              : 800.0 / 111.0\n")
    check(b["lock_wait_s"] == 0.1 and b["preflight_s"] == 0.4 and b["container_to_startup_s"] == 53.0 and b["boot_ms"] == 800.0 and b["warmup_ms"] == 111.0, "parse_boot_summary: the boot summary lines", str(b))
    # swap arithmetic
    calls = {"down": {"t0": 100.0, "t1": 102.0}, "up_start": {"t0": 102.5, "t1": 160.0}, "up_smoke": {"t0": 160.5, "t1": 162.0}, "switch": None}
    poller = {"t_health_ok": 158.5}
    old = {"t_exit": "101.5"}
    new = {"t_spawn": "103.0", "t_lock": "103.1", "t_serve_start": "103.5", "t_serve_end": "158.0", "t_container_started": "104.0", "t_startup_complete": "157.0"}
    seg, cross, why = lib.swap_segments(calls, poller, old, new, {"tt_model_stop_s": 1.0, "total_stop_s": 1.2})
    exp = {"server_stop_s": 2.0, "chip_release_s": 1.5, "gap_stop_to_start_s": 0.5, "start_cli_s": 57.5, "start_to_health_s": 56.0, "pre_spawn_s": 0.5, "lock_wait_s": 0.1, "preflight_s": 0.4,
           "serve_s": 55.0, "container_to_startup_s": 53.0, "start_excl_lock_s": 55.9, "gap_start_to_smoke_s": 0.5, "first_request_s": 1.5, "swap_total_s": 62.0}
    check(all(abs(seg[k_] - v_) < 1e-6 for k_, v_ in exp.items()), "swap_segments: every segment from known stamps (the format-only example of the design)", str(dict((k_, seg[k_]) for k_ in exp if abs(seg[k_] - exp[k_]) > 1e-6)))
    check(abs(cross["health_vs_serve_end_s"] - 0.5) < 1e-9 and cross["ok"] is True and cross["limit_s"] == 4.0, "swap_segments: the cross-check health_vs_serve_end_s within +-4 s", str(cross))
    seg2, cross2, _w = lib.swap_segments(calls, {"t_health_ok": 170.0}, old, new, None)
    check(cross2["ok"] is False, "swap_segments: a health stamp 12 s after t_serve_end fails the cross-check")
    seg3, _c3, why3 = lib.swap_segments({"down": None, "up_start": calls["up_start"], "up_smoke": calls["up_smoke"], "switch": None}, poller, None, new, None)
    check(seg3["server_stop_s"] is None and seg3["chip_release_s"] is None and "no incumbent" in why3["server_stop_s"] and abs(seg3["swap_total_s"] - 59.5) < 1e-6,
          "swap_segments: an entry has the stop segments None with `no incumbent`; swap_total_s = up_smoke.t1 - up_start.t0")
    seg4, _c4, why4 = lib.swap_segments({"down": None, "up_start": None, "up_smoke": None, "switch": {"t0": 100.0, "t1": 170.0}}, poller, old, new, None)
    check(seg4["first_request_s"] is None and "not separable inside switch" in why4["first_request_s"] and abs(seg4["swap_total_s"] - 70.0) < 1e-6 and abs(seg4["health_to_return_s"] - 11.5) < 1e-6 and abs(seg4["start_to_health_s"] - 55.5) < 1e-6,
          "swap_segments: via switch the first request is not separable; start_to_health_s counts from t_spawn", str(seg4))
    seg5, _c5, why5 = lib.swap_segments(calls, {"t_health_ok": None}, old, new, None)
    check(seg5["start_to_health_s"] is None and "poller" in why5["start_to_health_s"], "swap_segments: no /health stamp gives None with the reason, never 0")
    check(lib.banned_hits("fine text") == [] and lib.banned_hits("the " + BANNED[0] + " here") == [BANNED[0]], "banned_hits finds a coined term")
    check(set(lib.BANNED) == set(BANNED), "the lib's BANNED list equals the docs test list")


# =====================================================================================================================
# 2. the extractors
# =====================================================================================================================
def mk_bag(path, gaps_ms, topic="/perception/object_recognition/detection/rois0", dup_every=0, extra_topics=()):
    """A rosbag2 sqlite3 file with one topic whose message times are known (ns); returns the list of times in seconds."""
    if os.path.exists(path):
        os.chmod(path, 0o644)
        os.unlink(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL, serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL)")
    conn.execute("CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL, timestamp INTEGER NOT NULL, data BLOB NOT NULL)")
    conn.execute("INSERT INTO topics VALUES (1, ?, 'tier4_perception_msgs/msg/DetectedObjectsWithFeature', 'cdr', '')", (topic,))
    for i, (name, typ) in enumerate(extra_topics, 2):
        conn.execute("INSERT INTO topics VALUES (?, ?, ?, 'cdr', '')", (i, name, typ))
    t_ns = 1_700_000_000_000_000_000
    times = []
    n = len(gaps_ms) + 1
    for i in range(n):
        if i:
            t_ns += int(round(gaps_ms[i - 1] * 1e6))
        times.append(t_ns / 1e9)
        key = i if not dup_every or i % dup_every else i - 1
        conn.execute("INSERT INTO messages(topic_id, timestamp, data) VALUES (1, ?, ?)", (t_ns, b"\x00\x01\x00\x00" + struct.pack("<iI", 1000 + key, 7)))
    conn.commit()
    conn.close()
    return times, t_ns


def f64(sec, nsec, value, aligned_to_buffer=True):
    head = b"\x00\x01\x00\x00" + struct.pack("<iI", sec, nsec)
    return head + (b"\x00" * 4 if aligned_to_buffer else b"") + struct.pack("<d", value)


def sec_extract_db3():
    d = os.path.join(SCRATCH, "db3")
    gaps = [100.0, 100.0, 120.0, 100.0, 160.0, 100.0, 99.5, 100.0, 100.0, 151.0, 100.0, 100.25]
    path = os.path.join(d, "bag", "replay_bag_0.db3")
    times, _ = mk_bag(path, gaps)
    os.chmod(path, 0o444)
    os.chmod(os.path.dirname(path), 0o555)
    h0, m0, names0 = tk.sha256_file(path), os.stat(path).st_mtime, sorted(os.listdir(os.path.dirname(path)))
    got = ex.db3_receive_periods(path, "/perception/object_recognition/detection/rois0")
    h1, m1, names1 = tk.sha256_file(path), os.stat(path).st_mtime, sorted(os.listdir(os.path.dirname(path)))
    ref_gaps = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    ref = {"n": len(times), "n_gaps": len(ref_gaps), "p50": round(pct_ref(ref_gaps, 0.5), 3), "p95": round(pct_ref(ref_gaps, 0.95), 3), "p99": round(pct_ref(ref_gaps, 0.99), 3),
           "max": round(max(ref_gaps), 3), "min": round(min(ref_gaps), 3), "gaps_over_120ms": sum(1 for g in ref_gaps if g > 120.0), "gaps_over_150ms": sum(1 for g in ref_gaps if g > 150.0)}
    check(all(abs(got[k_] - v_) < 0.0015 for k_, v_ in ref.items() if k_ not in ("n", "n_gaps", "gaps_over_120ms", "gaps_over_150ms")), "db3_receive_periods: p50, p95, p99, max, min equal a pure-python reference on a generated bag (3 decimals)",
          "%s\n%s" % ({k_: got[k_] for k_ in ref}, ref))
    check(got["n"] == ref["n"] and got["n_gaps"] == ref["n_gaps"] and got["gaps_over_120ms"] == ref["gaps_over_120ms"] and got["gaps_over_150ms"] == ref["gaps_over_150ms"],
          "db3_receive_periods: n, n_gaps and the two gap counters equal the reference", str((got["n"], got["gaps_over_120ms"], got["gaps_over_150ms"])))
    check(abs(got["first_wall"] - times[0]) < 1e-6 and abs(got["last_wall"] - times[-1]) < 1e-6, "db3_receive_periods: first_wall and last_wall are the first and last receive times (epoch seconds)")
    check((h0, m0, names0) == (h1, m1, names1), "db3_receive_periods is read-only: the file hash and mtime are unchanged and no -wal/-shm/-journal file appeared (file 0444 in a 0555 directory)", str(names1))
    w = ex.db3_receive_periods(path, "/perception/object_recognition/detection/rois0", window=(times[2], times[6]))
    check(w["n"] == 5, "db3_receive_periods: the window keeps only the messages inside it", str(w["n"]))
    check(ex.db3_receive_periods(path, "/nope")["reason"] and ex.db3_receive_periods(path, "/nope")["p99"] is None, "db3_receive_periods: a missing topic gives None statistics and a reason, never 0")
    few = os.path.join(d, "few", "b.db3")
    mk_bag(few, [100.0])
    fw = ex.db3_receive_periods(few, "/perception/object_recognition/detection/rois0")
    check(fw["p99"] is None and fw["n"] == 2 and "fewer than 3" in fw["reason"], "db3_receive_periods: two messages are not enough for statistics (None with the reason)")
    check(ex.db3_receive_periods(os.path.join(d, "absent.db3"), "/x")["reason"], "db3_receive_periods: a missing file gives a reason instead of an exception")
    dup = os.path.join(d, "dup", "b.db3")
    mk_bag(dup, [100.0] * 9, dup_every=2)
    dd = ex.db3_receive_periods(dup, "/perception/object_recognition/detection/rois0", dedupe_header_stamp=True)
    check(dd["duplicates_dropped"] >= 3 and dd["n"] == 10 - dd["duplicates_dropped"], "db3_receive_periods: dedupe_header_stamp drops a message whose header stamp was already seen", str((dd["n"], dd["duplicates_dropped"])))
    os.chmod(os.path.dirname(path), 0o755)
    # CDR decoding
    cdr = os.path.join(d, "cdr", "b.db3")
    pre = "/tensorrt_yolox/debug/"
    mk_bag(cdr, [100.0, 100.0], extra_topics=[(pre + "a", "tier4_debug_msgs/msg/Float64Stamped"), (pre + "b", "std_msgs/msg/Float64"), (pre + "bad", "tier4_debug_msgs/msg/Float64Stamped"),
                                              (pre + "bigendian", "tier4_debug_msgs/msg/Float64Stamped"), (pre + "other", "std_msgs/msg/String")])
    conn = sqlite3.connect(cdr)
    for tid, msgs in ((2, [f64(1, 2, 1.5), f64(1, 3, 2.5, False), f64(1, 4, 3.5)]), (3, [b"\x00\x01\x00\x00" + struct.pack("<d", 9.25), b"\x00\x01\x00\x00\x00\x00\x00\x00" + struct.pack("<d", 8.5)]),
                      (4, [f64(1, 2, 1.0), b"\x00\x01\x00\x00" + b"\x01" * 17]), (5, [b"\x00\x00\x00\x00" + struct.pack("<iI", 1, 2) + struct.pack("<d", 1.0) + b"\x00" * 4]),
                      (6, [b"\x00\x01\x00\x00abcd"])):
        for i, m in enumerate(msgs):
            conn.execute("INSERT INTO messages(topic_id, timestamp, data) VALUES (?, ?, ?)", (tid, 1_700_000_000_000_000_000 + i, m))
    conn.commit()
    conn.close()
    why = {}
    check(ex.db3_decode_float64_series(cdr, pre + "a", why) == [1.5, 2.5, 3.5], "CDR: Float64Stamped (length 24 aligned from the buffer, length 20 from the body) decodes to the floats in bag order", str(why))
    check(ex.db3_decode_float64_series(cdr, pre + "b", why) == [9.25, 8.5], "CDR: a plain Float64 (length 12 and 16) decodes", str(why))
    why = {}
    check(ex.db3_decode_float64_series(cdr, pre + "bad", why) is None and "unexpected message length" in why.get(pre + "bad", ""), "CDR: a message with an unexpected length gives None and the reason", str(why))
    why = {}
    check(ex.db3_decode_float64_series(cdr, pre + "bigendian", why) is None and "not CDR little-endian" in why.get(pre + "bigendian", ""), "CDR: a malformed header (not little-endian) gives None and the reason", str(why))
    why = {}
    check(ex.db3_decode_float64_series(cdr, pre + "other", why) is None and "not Float64Stamped or Float64" in why.get(pre + "other", ""), "CDR: a topic of another type gives None and the reason", str(why))
    why = {}
    check(ex.db3_decode_float64_series(cdr, "/missing", why) is None and "not in the bag" in why.get("/missing", ""), "CDR: a missing topic gives None and the reason")
    st = ex._stats_series([1.0, 2.0, 3.0, 4.0, 100.0], 3)
    check(st == {"first": 1.0, "median": 3.0, "median_after_first": 3.5, "p95": 100.0, "max": 100.0, "n": 5}, "series statistics: first, median, median after the first, p95, max, n", str(st))


def sec_extract_files():
    d = os.path.join(SCRATCH, "files")
    # debug.jsonl (BEVFormer): the k-th value belongs to the k-th output, ordered by idx
    dbg = os.path.join(d, "debug.jsonl")
    rows = []
    for name, base in (("encode_ms", 8.0), ("roundtrip_ms", 200.0)):
        for idx in (2, 0, 1, 3):
            rows.append({"name": name, "idx": idx, "data": base + idx, "stamp_ns": 1, "recv_wall": 2.0})
    rows.append({"name": "junk", "idx": 0, "data": "x"})
    w_text(dbg, "".join(json.dumps(r) + "\n" for r in rows) + "not json\n\n")
    sj = ex.summarize_debug_jsonl(dbg)
    check(sj["encode_ms"] == {"first": 8.0, "median": 9.5, "median_after_first": 10.0, "p95": 11.0, "max": 11.0, "n": 4} and sj["roundtrip_ms"]["first"] == 200.0 and "junk" not in sj,
          "summarize_debug_jsonl: series ordered by idx, first is idx 0, bad lines and non-numbers skipped", str(sj))
    check(ex.summarize_debug_jsonl(os.path.join(d, "absent.jsonl")) == {}, "summarize_debug_jsonl: a missing file gives {}")
    # planner drive.json
    pm = PLAN["modules"]["planner"]
    run = os.path.join(d, "planner_run")
    drive = {"success": True, "criterion": "ARRIVED", "drive_s": 30.5, "time_to_first_motion_s": 3.25, "reason": "x",
             "rate_stats": {"/planning/trajectory": {"n": 300, "period_ms_p50": 100.5, "period_ms_p95": 104.5, "period_ms_p99": 109.25, "period_ms_max": 140.0, "n_over_110ms": 4, "wall_hz": 9.95}},
             "timing_stats": {"/x/diffusion_planner_node/debug/inference_time_ms": {"n": 300, "min": 50.0, "median": 61.5, "mean": 62.0, "p95": 70.0, "max": 90.0},
                              "/x/diffusion_planner_node/debug/processing_time_ms": {"n": 300, "min": 55.0, "median": 66.5, "mean": 67.0, "p95": 75.0, "max": 95.0}}}
    w_json(os.path.join(run, "drive.json"), drive)
    w_text(os.path.join(run, "provenance.txt"), "gpu: none\nnvidia device nodes in container: []\nCUDA_VISIBLE_DEVICES in container: []\nstack_start_s: 16\n")
    console = ("+0.000 # call node t0=1000.000000\n+0.000 # argv: x\n+2.350 [sim 10:00:02] stack ready after 16 s\n+9.900 [sim 10:00:09] stopping the Autoware stack (SIGINT, up to 40 s)\n"
               "+12.100 # exit rc=0 t1=1012.100000\n")
    res = ex.extract_node("planner", "integrated", run, pm, 1000.0, 1012.1, console)
    m = res["metrics"]
    check(m["success"] is True and m["criterion"] == "ARRIVED" and m["drive_s"] == 30.5 and m["stack_start_s"] == 16.0 and m["time_to_first_motion_s"] == 3.25, "planner extractor: success, criterion, drive_s, stack_start_s, first motion from drive.json and provenance.txt", str(m)[:300])
    check(m["trajectory_period_ms"] == {"n": 300, "p50": 100.5, "p95": 104.5, "p99": 109.25, "max": 140.0} and m["n_over_110ms"] == 4 and m["wall_hz"] == 9.95, "planner extractor: the trajectory period p50/p95/p99/max, n_over_110ms and wall_hz", str(m["trajectory_period_ms"]))
    check(m["inference_time_ms"]["median"] == 61.5 and m["inference_time_ms"]["p95"] == 70.0 and m["processing_time_ms"]["median"] == 66.5, "planner extractor: inference_time_ms and processing_time_ms blocks")
    check(res["script_verdict"] == "ok" and res["timings"]["node_ready_s"] == 2.35 and res["timings"]["resolution_s"] == 0.1 and abs(res["timings"]["node_teardown_s"] - 2.2) < 1e-6,
          "planner extractor: script verdict ok; node_ready_s 2.35 s from the console stamp; teardown 2.2 s (exit minus the 'stopping' line)", str(res["timings"]))
    check(res["timings"]["bag_lead_s"] is None and "bag_lead_s" in res["reasons"], "planner extractor: no bag of its own: bag_lead_s None with a reason")
    drive2 = dict(drive, success=False, criterion="DISTANCE_ONLY")
    w_json(os.path.join(run, "drive.json"), drive2)
    res = ex.extract_node("planner", "integrated", run, pm, 1000.0, 1012.1, console)
    check(res["script_verdict"] == "bad_result" and res["metrics"]["criterion"] == "DISTANCE_ONLY" and res["metrics"]["trajectory_period_ms"]["p99"] == 109.25, "planner extractor: DISTANCE_ONLY is bad_result and keeps the numbers")
    os.unlink(os.path.join(run, "drive.json"))
    res = ex.extract_node("planner", "integrated", run, pm, 1000.0, 1012.1, console)
    check("drive.json" in res["reasons"] and res["metrics"] == {} and res["script_verdict"] == "unknown", "planner extractor: no drive.json gives no metrics and a reason (never 0)")
    drive3 = json.loads(json.dumps(drive))
    del drive3["rate_stats"]["/planning/trajectory"]["period_ms_p99"]
    w_json(os.path.join(run, "drive.json"), drive3)
    res = ex.extract_node("planner", "integrated", run, pm, 1000.0, 1012.1, console)
    check(res["metrics"]["trajectory_period_ms"]["p99"] is None and "trajectory_period_ms.p99" in res["reasons"], "planner extractor: a drive.json without period_ms_p99 gives None and the reason")
    # markers that do not match
    sec, src, resn, why = ex.node_ready("planner", "integrated", run, "+0.000 # call node t0=1000.0\n+1.000 [sim 10:00:00] nothing here\n", 1000.0, pm)
    check(sec is None and why and "not seen" in why, "node_ready: a console without the marker gives None and the reason, never a number", str((sec, why)))
    sec, why = ex.node_teardown("planner", "integrated", run, "+0.000 # call node t0=1000.0\n+1.0 hello\n", 1012.0, pm)
    check(sec is None and why, "node_teardown: no marker gives None and the reason")
    bad_pm = copy.deepcopy(pm)
    bad_pm["ready_marker"]["regex"] = "(unclosed"
    check(ex.node_ready("planner", "integrated", run, console, 1000.0, bad_pm)[0] is None, "node_ready: a regex that does not compile gives None, not an exception")
    check(ex.node_ready("planner", "integrated", run, console, 1000.0, {})[0] is None, "node_ready: a plan module without a marker gives None")
    # replay: inside log fallback (1 s resolution)
    ypm = PLAN["modules"]["yolox"]
    yrun = os.path.join(d, "yolox_run")
    t_cmd = 1795000000.0
    hh = time_of_day(t_cmd + 3.0)
    w_text(os.path.join(yrun, "replay_yolox_inside.log"), "[replay_yolox_inside %s] node up after 3 s (publishers exist)\n" % hh)
    sec, src, resn, why = ex.node_ready("yolox", "replay", yrun, "+0.000 # call node t0=%f\n+1.0 nothing\n" % t_cmd, t_cmd, ypm)
    check(sec is not None and abs(sec - 3.0) <= 1.0 and resn == 1.0 and "inside log" in src, "node_ready: no console marker: the inside log (UTC HH:MM:SS, 1 s) is the fallback", str((sec, src, resn)))
    sec, src, resn, why = ex.node_ready("yolox", "replay", yrun, "+0.000 # call node t0=%f\n+3.200 [replay_yolox_inside %s] node up after 3 s\n" % (t_cmd, hh), t_cmd, ypm)
    check(sec == 3.2 and resn == 0.1, "node_ready: the console stamp wins over the inside log (resolution 0.1 s)", str((sec, resn)))
    # find_run_dir
    fr = os.path.join(d, "find")
    os.makedirs(os.path.join(fr, "a"))
    check(ex.find_run_dir("planner", fr, "x", "integrated") == os.path.join(fr, "a"), "find_run_dir: an integrated step directory with exactly one sub-directory")
    os.makedirs(os.path.join(fr, "params"))
    check(ex.find_run_dir("planner", fr, "x", "integrated") == os.path.join(fr, "a"), "find_run_dir: the params directory of the harness is not a run")
    os.makedirs(os.path.join(fr, "b"))
    check(ex.find_run_dir("planner", fr, "x", "integrated") is None, "find_run_dir: two sub-directories: None (never guesses)")
    check(ex.find_run_dir("centerpoint", os.path.join(d, "empty"), "x", "integrated") is None, "find_run_dir: a missing directory is None")
    os.makedirs(os.path.join(fr, "run"))
    check(ex.find_run_dir("yolox", fr, "x", "replay") == os.path.join(fr, "run"), "find_run_dir: a replay uses the --out directory `run`")
    check(ex.find_run_dir("centerpoint", fr, "x", "integrated") is None and ex.find_run_dir("centerpoint", fr, "x", "replay") == os.path.join(fr, "run"), "find_run_dir: centerpoint follows its node mode")


def time_of_day(t):
    return time.strftime("%H:%M:%S", time.gmtime(t))


def sec_extract_bev_cp_gpu_access():
    d = os.path.join(SCRATCH, "bev")
    run = os.path.join(d, "bevformer_run")
    base_ns = 1_700_000_000 * 10 ** 9
    t0 = 1_795_000_000.0
    bb, im = [], []
    for i in range(16):
        stamp = base_ns + i * 500_000_000
        for cam in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"):
            im.append({"cam": cam, "stamp_ns": stamp, "t_recv_wall": t0 + i * 0.5 + (0.01 if cam == "CAM_FRONT_LEFT" else 0.0)})
    for i in range(15):
        bb.append({"kind": "objects", "stamp_ns": base_ns + i * 500_000_000, "t_recv_wall": t0 + i * 0.5 + 0.4 + (0.02 if i == 7 else 0.0), "n": 5 + i % 3})
    w_text(os.path.join(run, "bboxes.jsonl"), "".join(json.dumps(r) + "\n" for r in bb))
    w_text(os.path.join(run, "images.jsonl"), "".join(json.dumps(r) + "\n" for r in im))
    w_json(os.path.join(run, "summary.json"), {"expected": 15})
    w_json(os.path.join(run, "verdict.json"), {"accepted": True})
    w_json(os.path.join(run, "replay_meta.json"), {"play_exit_code": 0})
    w_text(os.path.join(run, "play_start_wall.txt"), "%.6f\n" % (t0 - 1.0))
    w_text(os.path.join(run, "debug.jsonl"), "".join(json.dumps({"name": n_, "idx": i, "data": v + i, "stamp_ns": 1, "recv_wall": 1.0}) + "\n"
                                                    for n_, v in (("encode_ms", 8.0), ("roundtrip_ms", 200.0), ("server_total_ms", 190.0), ("request_bytes", 3.5e6)) for i in range(15)))
    pm = PLAN["modules"]["bevformer"]
    res = ex.extract_node("bevformer", "replay", run, pm, t0 - 5, t0 + 20, "")
    m, tm = res["metrics"], res["timings"]
    gaps = [(bb[i + 1]["t_recv_wall"] - bb[i]["t_recv_wall"]) * 1000.0 for i in range(14)]
    check(m["n_outputs"] == 15 and m["n_expected_sets"] == 15 and res["script_verdict"] == "ok", "bevformer extractor: 15 outputs against 15 expected, script verdict ok", str(res["notes"]))
    check(abs(m["output_period_ms"]["p99"] - round(pct_ref(gaps, 0.99), 2)) < 0.006 and m["output_period_ms"]["n"] == 14 and m["output_period_ms"]["p99_reliable"] is False,
          "bevformer extractor: output period p99 equals the reference; p99_reliable is false below 100 intervals", str(m["output_period_ms"]))
    check(abs(m["delay_after_last_image_ms"]["p50"] - 390.0) < 11.0 and m["delay_after_last_image_ms"]["n"] == 15, "bevformer extractor: the delay after the last image of the set (the camera that arrived last)", str(m["delay_after_last_image_ms"]))
    check(m["debug"]["roundtrip_ms"]["median"] == 207.0 and m["debug"]["encode_ms"]["first"] == 8.0 and set(m["debug"]) == {"encode_ms", "roundtrip_ms", "server_total_ms", "request_bytes"}, "bevformer extractor: the four per-request debug series", str(m["debug"])[:200])
    check(abs(tm["first_inference_s"] - 0.4) < 0.03 and tm["bag_lead_s"] == 16.0 and abs(tm["first_output_after_play_start_s"] - 1.4) < 0.01, "bevformer extractor: first_inference_s (first output minus first image), bag_lead_s = lead-in + player delay, first output after play start", str(tm))
    short = os.path.join(d, "bev_short")
    shutil.copytree(run, short)
    lines = open(os.path.join(short, "bboxes.jsonl")).read().splitlines()
    w_text(os.path.join(short, "bboxes.jsonl"), "\n".join(lines[:12]) + "\n")
    res2 = ex.extract_node("bevformer", "replay", short, pm, t0 - 5, t0 + 20, "")
    check(res2["script_verdict"] == "bad_result" and res2["metrics"]["n_outputs"] == 12 and any("12 outputs recorded, 15 expected" in n for n in res2["notes"]), "bevformer extractor: 12 outputs against 15 expected is bad_result, the numbers are kept")
    nov = os.path.join(d, "bev_rej")
    shutil.copytree(run, nov)
    w_json(os.path.join(nov, "verdict.json"), {"accepted": False, "reason": "range"})
    check(ex.extract_node("bevformer", "replay", nov, pm, t0 - 5, t0 + 20, "")["script_verdict"] == "bad_result", "bevformer extractor: the script's own verdict (accepted false) makes it bad_result")
    emp = os.path.join(d, "bev_empty")
    os.makedirs(emp)
    w_json(os.path.join(emp, "replay_meta.json"), {"play_exit_code": 0})
    res3 = ex.extract_node("bevformer", "replay", emp, pm, 1.0, 2.0, "")
    check(res3["metrics"]["output_period_ms"]["p99"] is None and "bboxes.jsonl" in res3["reasons"] and res3["timings"]["first_inference_s"] is None, "bevformer extractor: no recorded outputs: None everywhere with the reasons")
    # BEVDet: no per-request debug
    bd = os.path.join(d, "bevdet_run")
    shutil.copytree(run, bd)
    os.unlink(os.path.join(bd, "debug.jsonl"))
    r4 = ex.extract_node("bevdet", "replay", bd, PLAN["modules"]["bevdet"], t0 - 5, t0 + 20, "")
    check("debug" in r4["metrics"] or "debug" in r4["reasons"], "bevdet extractor: per-request latency is declared not recorded (reasons.debug)", str(r4["reasons"]))
    check(r4["reasons"].get("debug") and "debug" not in r4["metrics"], "bevdet extractor: no debug block in the metrics")
    # CenterPoint integrated
    cp = os.path.join(d, "cp_run")
    mon = {"rate_stats": {"/perception/object_recognition/detection/centerpoint/objects": {"n": 590, "period_wall_ms_p50": 100.2, "period_wall_ms_p95": 120.0, "period_wall_ms_max": 340.0, "wall_hz": 9.9}},
           "object_stats": {"/perception/object_recognition/detection/centerpoint/objects": {"non_empty_frac": 0.97, "median": 12}},
           "timing_stats": dict(("/perception/object_recognition/detection/centerpoint/lidar_centerpoint/debug/" + k_, {"n": 590, "min": 1.0, "median": v_, "mean": v_, "p95": v_ * 1.2, "max": v_ * 2})
                                for k_, v_ in (("processing_time_ms", 40.0), ("cyclic_time_ms", 100.0), ("tt/roundtrip_ms", 45.0), ("tt/server_total_ms", 38.0))), "init_gnss": True}
    w_json(os.path.join(cp, "monitor.json"), mon)
    w_text(os.path.join(cp, "verdict.txt"), "CENTERPOINT_DETECTIONS OK (healthy)\n")
    w_json(os.path.join(cp, "run_meta.json"), {"healthy": True, "attempts": 1})
    w_text(os.path.join(cp, "provenance.txt"), "gpu: none\nstack_start_s: 21\n")
    rc = ex.extract_node("centerpoint", "integrated", cp, PLAN["modules"]["centerpoint"], 1.0, 2.0, "")
    mc = rc["metrics"]
    check(mc["period_wall_ms"] == {"n": 590, "p50": 100.2, "p95": 120.0, "max": 340.0, "p99": None} and "period_wall_ms.p99" in rc["reasons"], "centerpoint extractor (integrated): the period p50/p95/max and p99 declared NOT available (monitor.json has none)", str(mc["period_wall_ms"]))
    check(mc["processing_time_ms"]["median"] == 40.0 and mc["roundtrip_ms"]["median"] == 45.0 and mc["roundtrip_ms"]["p95"] == 54.0 and mc["server_total_ms"]["median"] == 38.0 and rc["script_verdict"] == "ok" and mc["stack_start_s"] == 21.0,
          "centerpoint extractor (integrated): processing, round trip, server total, stack start, verdict ok", str(mc)[:300])
    check("first_output" in rc["reasons"] and rc["timings"]["first_inference_s"] is None, "centerpoint extractor (integrated): the first output is declared not measured")
    w_text(os.path.join(cp, "verdict.txt"), "CENTERPOINT_DETECTIONS UNHEALTHY (no detections)\n")
    check(ex.extract_node("centerpoint", "integrated", cp, PLAN["modules"]["centerpoint"], 1.0, 2.0, "")["script_verdict"] == "bad_result", "centerpoint extractor (integrated): an unhealthy verdict is bad_result")
    # replay (YOLOX) from a generated db3 + CDR debug topics
    yr = os.path.join(d, "yolox_replay")
    prefix = "/tensorrt_yolox/debug/"
    bag = os.path.join(yr, "replay_bag", "replay_bag_0.db3")
    times, last = mk_bag(bag, [100.0] * 79, extra_topics=[(prefix + n_, "tier4_debug_msgs/msg/Float64Stamped") for n_ in
                                                           ("processing_time_ms", "cyclic_time_ms", "pipeline_latency_ms", "tt/roundtrip_ms", "tt/server_total_ms")])
    conn = sqlite3.connect(bag)
    for k_, tid in enumerate(range(2, 7)):
        for i in range(80):
            conn.execute("INSERT INTO messages(topic_id, timestamp, data) VALUES (?, ?, ?)", (tid, 1_700_000_000_000_000_000 + i * 100_000_000, f64(1, i, 10.0 * (k_ + 1) + i * 0.01)))
    conn.commit()
    conn.close()
    w_json(os.path.join(yr, "replay_meta.json"), {"frames_in": 80, "objects_out": 80, "play_exit_code": 0, "node_log_counts": {"error": 0}})
    w_text(os.path.join(yr, "play_start_utc.txt"), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(times[0] - 4)) + "\n")
    ry = ex.extract_node("yolox", "replay", yr, PLAN["modules"]["yolox"], times[0] - 8, times[-1] + 2, "")
    my = ry["metrics"]
    check(my["receive_period_ms"]["n"] == 80 and my["receive_period_ms"]["p99"] == 100.0 and my["receive_period_ms"]["p99_reliable"] is False and my["n_outputs"] == 80 and my["n_expected"] == 80 and ry["script_verdict"] == "ok",
          "yolox extractor: receive period over 79 gaps of a generated bag, 80 outputs of 80 expected, verdict ok", str(my["receive_period_ms"]))
    check(my["debug"]["processing_time_ms"]["first"] == 10.0 and my["debug"]["roundtrip_ms"]["n"] == 80 and my["gaps_over_120ms"] == 0, "yolox extractor: the CDR debug topics decode into first/median/n", str(my["debug"]["processing_time_ms"]))
    check(abs(ry["timings"]["first_output_after_play_start_s"] - 4.0) <= 1.01 and ry["timings"]["first_input_wall"] is None, "yolox extractor: first output after play start (1 s resolution); no input stamp recorded: first_input_wall None")
    check("pipeline_latency_ms" not in ry["reasons"], "yolox extractor: the replay does not claim a pipeline latency it cannot judge")
    w_json(os.path.join(yr, "replay_meta.json"), {"play_exit_code": 7})
    check(ex.extract_node("yolox", "replay", yr, PLAN["modules"]["yolox"], 0, 1, "")["script_verdict"] == "bad_result", "yolox extractor: a bag player that did not exit 0 is bad_result")
    # server access
    logs = "\n".join(['2026-11-24T01:00:%02d.%03dZ INFO:     172.18.0.5:5000 - "POST /predict HTTP/1.1" 200 OK' % (s, ms) for s, ms in ((1, 100), (1, 600), (2, 100))] +
                      ['2026-11-24T01:00:02.500000000Z INFO:     172.18.0.5:5000 - "GET /health HTTP/1.1" 200 OK', '2026-11-24T01:00:03.100Z INFO:     x - "POST /predict HTTP/1.1" 500 Internal', "garbage line"])
    import calendar
    t_a = calendar.timegm((2026, 11, 24, 1, 0, 0, 0, 0, 0))
    sa = ex.server_access(logs, t_a, t_a + 10)
    check(sa["n"] == 4 and sa["n_non_200"] == 1 and sa["status_counts"] == {"200": 3, "500": 1} and abs(sa["first_wall"] - (t_a + 1.1)) < 1e-6 and sa["inter_arrival_ms"]["max"] == 1000.0, "server_access: POST /predict lines in the window, status counts, first wall, inter-arrival", str(sa))
    sb = ex.server_access(logs, t_a + 1.5, t_a + 2.2)
    check(sb["n"] == 2 and abs(sb["first_wall"] - (t_a + 1.6)) < 1e-6, "server_access: only the POST /predict lines inside [t_node_cmd, t_node_end] count (+1.6 s and +2.1 s of the four)", str(sb))
    sc = ex.server_access(logs, t_a + 100, t_a + 110)
    check(sc["n"] == 0 and sc["first_wall"] is None and sc["reason"], "server_access: no line in the window gives n 0, Nones and a reason")
    check(ex.server_access("", 0, 1)["reason"] == "no server log text", "server_access: no text gives a reason")
    # gpu_hidden
    prov = os.path.join(d, "prov")
    w_text(os.path.join(prov, "provenance.txt"), "gpu: none\nnvidia device nodes in container: []\nCUDA_VISIBLE_DEVICES in container: []\n")
    good = {"device_requests": [], "devices": [], "cuda_visible_devices": "", "name": "n", "running": True}
    smi = [{"rc": 0, "rows": []}, {"rc": 0, "rows": [{"pid": 999, "name": "other"}]}]
    g = ex.gpu_hidden(prov, good, smi, [40001, 40002], [{"name": "srv", "device_requests": [], "devices": ["/dev/tenstorrent/0"]}])
    check(g["verdict"] == "PASS" and g["nvidia_smi"]["container_pid_hits"] == 0 and g["inspect"]["captured"] and g["provenance"]["gpu"] == "none", "gpu_hidden: provenance + live inspect + nvidia-smi pids + the server devices: PASS", str(g))
    check(ex.gpu_hidden(prov, good, [{"rc": 0, "rows": [{"pid": 40001, "name": "p"}]}], [40001], None)["verdict"] == "FAIL", "gpu_hidden: a node-container pid among the nvidia-smi compute apps: FAIL")
    check(ex.gpu_hidden(prov, dict(good, device_requests=[{"Driver": "nvidia"}]), smi, [40001], None)["verdict"] == "FAIL", "gpu_hidden: DeviceRequests on the node container: FAIL")
    check(ex.gpu_hidden(prov, dict(good, devices=["/dev/nvidia0"]), smi, [40001], None)["verdict"] == "FAIL", "gpu_hidden: an /dev/nvidia device: FAIL")
    check(ex.gpu_hidden(prov, dict(good, cuda_visible_devices="0"), smi, [40001], None)["verdict"] == "FAIL", "gpu_hidden: CUDA_VISIBLE_DEVICES=0 in the node container: FAIL")
    check(ex.gpu_hidden(prov, None, smi, [40001], None)["verdict"] == "INCOMPLETE", "gpu_hidden: no inspect of the live container captured: INCOMPLETE, never PASS")
    check(ex.gpu_hidden(prov, dict(good, cuda_visible_devices=None), smi, [40001], None)["verdict"] == "INCOMPLETE", "gpu_hidden: CUDA_VISIBLE_DEVICES not set at all: INCOMPLETE")
    check(ex.gpu_hidden(os.path.join(d, "noprov"), good, smi, [40001], None)["verdict"] == "INCOMPLETE", "gpu_hidden: no provenance.txt: INCOMPLETE")
    check(ex.gpu_hidden(prov, good, [], [40001], None)["verdict"] == "INCOMPLETE", "gpu_hidden: no nvidia-smi snapshot: INCOMPLETE")
    check(ex.gpu_hidden(prov, good, smi, [], None)["verdict"] == "INCOMPLETE", "gpu_hidden: the node container's pids unknown (docker top gave none): INCOMPLETE")
    w_text(os.path.join(prov, "provenance.txt"), "gpu: nvidia\nnvidia device nodes in container: ['/dev/nvidia0']\n")
    check(ex.gpu_hidden(prov, good, smi, [40001], None)["verdict"] == "FAIL", "gpu_hidden: provenance says gpu: nvidia: FAIL")
    w_text(os.path.join(prov, "provenance.txt"), "gpu: none\nnvidia device nodes in container: []\nCUDA_VISIBLE_DEVICES in container: []\n")
    check(ex.gpu_hidden(prov, good, smi, [40001], [{"name": "srv", "device_requests": [], "devices": ["/dev/tenstorrent/0", "/dev/tenstorrent/1"]}])["verdict"] == "FAIL", "gpu_hidden: a server with a second device: FAIL")
    check(ex.gpu_hidden(prov, good, smi, [40001], [{"name": "srv", "device_requests": [{"x": 1}], "devices": ["/dev/tenstorrent/0"]}])["verdict"] == "FAIL", "gpu_hidden: a server with DeviceRequests: FAIL")


# =====================================================================================================================
# 3. read-only comparison with REAL past runs (skipped with a printed reason when the data are absent)
# =====================================================================================================================
def near(a, b, tol=0.0015):
    return a is not None and b is not None and abs(a - b) <= tol


def sec_extract_real_past_runs():
    H = os.path.join(real_home(), "logs")
    if not os.path.isdir(H):
        skip("extractors against real past runs", "no %s" % H)
        return
    # phase 3b YOLOX replay: db3 receive period against the stored compare.json
    run = os.path.join(H, "phase3b", "p3b_w1", "replay", "p019_front__tt_jpeg_1")
    cj = os.path.join(H, "phase3b", "p3b_w1", "compare", "p019_front", "compare.json")
    if os.path.isfile(os.path.join(run, "replay_bag", "replay_bag_0.db3")) and os.path.isfile(cj):
        db3 = os.path.join(run, "replay_bag", "replay_bag_0.db3")
        h0, m0 = tk.sha256_file(db3), os.stat(db3).st_mtime
        stored = r_json(cj)["runs"]["tt_jpeg_1"]["receive_period"]
        r = ex.extract_node("yolox", "replay", run, PLAN["modules"]["yolox"], None, None, "")
        mp = r["metrics"]["receive_period_ms"]
        check(mp["n"] == stored["n"] and all(near(mp[a], stored[b]) for a, b in (("p50", "period_ms_p50"), ("p95", "period_ms_p95"), ("p99", "period_ms_p99"), ("max", "period_ms_max"), ("min", "period_ms_min")))
              and r["metrics"]["gaps_over_120ms"] == stored["gaps_over_120ms"] and r["metrics"]["gaps_over_150ms"] == stored["gaps_over_150ms"],
              "real p3b_w1 YOLOX tt_jpeg_1: the extractor's receive period equals the stored compare.json (n, p50, p95, p99, max, min, gap counts)", "%s\n%s" % (mp, stored))
        check(r["script_verdict"] == "ok" and r["metrics"]["n_outputs"] == 80, "real p3b_w1 YOLOX: 80 outputs of 80 expected, verdict ok")
        dbgp = r["metrics"]["debug"]["processing_time_ms"]
        check(dbgp and dbgp["n"] >= 70 and dbgp["median"] is not None and 20.0 < dbgp["median"] < 80.0 and r["metrics"]["debug"]["roundtrip_ms"]["n"] == dbgp["n"],
              "real p3b_w1 YOLOX: the debug series decode from the real CDR (Float64Stamped, %s values; the node publishes them for the frames after the first)" % (dbgp or {}).get("n"), str(r["metrics"]["debug"]))
        check((tk.sha256_file(db3), os.stat(db3).st_mtime) == (h0, m0), "real p3b_w1: the bag file is unchanged after the extraction (read-only)")
    else:
        skip("real p3b_w1 YOLOX period", "p3b_w1 replay or compare.json absent")
    # phase 3 CenterPoint replay
    run = os.path.join(H, "phase3", "p3_w1", "replay", "rp_pandaset_019_tt_base_r1")
    cj = os.path.join(H, "phase3", "p3_w1", "compare", "replay_pandaset_019_base", "compare.json")
    if os.path.isfile(os.path.join(run, "replay_bag", "replay_bag_0.db3")) and os.path.isfile(cj):
        stored = r_json(cj)["runs"]["tt1"]["receive_period"]
        pm = lib.effective_module(PLAN, "centerpoint", "replay")
        r = ex.extract_node("centerpoint", "replay", run, pm, None, None, "")
        mp = r["metrics"]["receive_period_ms"]
        check(mp["n"] == stored["n"] and all(near(mp[a], stored[b]) for a, b in (("p50", "period_ms_p50"), ("p95", "period_ms_p95"), ("p99", "period_ms_p99"), ("max", "period_ms_max"), ("min", "period_ms_min"))),
              "real p3_w1 CenterPoint replay tt_base_r1: the extractor's receive period equals the stored compare.json", "%s\n%s" % (mp, stored))
    else:
        skip("real p3_w1 CenterPoint replay period", "p3_w1 replay or compare.json absent")
    # phase 3c / 3d: summary.json period_recv_ms p99
    for mod, ph, runname in (("bevdet", "phase3c", "p3c_w1"), ("bevformer", "phase3d", "p3d_w1")):
        run = os.path.join(H, ph, runname, "replay", "p019__tt_jpeg_1")
        if os.path.isfile(os.path.join(run, "summary.json")) and os.path.isfile(os.path.join(run, "bboxes.jsonl")):
            s = r_json(os.path.join(run, "summary.json"))
            r = ex.extract_node(mod, "replay", run, PLAN["modules"][mod], None, None, "")
            op = r["metrics"]["output_period_ms"]
            check(op["n"] == s["period_recv_ms"]["n"] and all(near(op[a], s["period_recv_ms"][a], 0.011) for a in ("p50", "p95", "p99", "max", "min")) and op["p99_reliable"] is False,
                  "real %s %s tt_jpeg_1: the output period p99 (and p50, p95, max, min) equals summary.json period_recv_ms; flagged not reliable (14 intervals)" % (ph, runname), "%s\n%s" % (op, s["period_recv_ms"]))
            check(r["script_verdict"] == "ok" and r["metrics"]["n_outputs"] == 15, "real %s: 15 outputs of 15 expected, verdict ok" % ph)
            sd = (s.get("output_delay_after_last_image_of_own_set_ms") or {})
            if sd and r["metrics"].get("delay_after_last_image_ms"):
                check(near(r["metrics"]["delay_after_last_image_ms"]["p50"], sd["p50"], 0.011), "real %s: the delay after the last image of the set (p50) equals summary.json" % ph, "%s vs %s" % (r["metrics"]["delay_after_last_image_ms"], sd))
        else:
            skip("real %s %s period" % (ph, runname), "run directory absent")
    # a Phase 2 planner drive.json (aw_sim)
    cands = sorted(os.path.join(H, "aw_sim", n) for n in os.listdir(os.path.join(H, "aw_sim"))) if os.path.isdir(os.path.join(H, "aw_sim")) else []
    cands = [c for c in cands if "planning" in c and "tt" in c and os.path.isfile(os.path.join(c, "drive.json"))]
    drive_dir = None
    for c in cands:
        d = r_json(os.path.join(c, "drive.json"))
        if (d.get("rate_stats") or {}).get("/planning/trajectory") and d.get("timing_stats"):
            drive_dir = c
            break
    if drive_dir:
        d = r_json(os.path.join(drive_dir, "drive.json"))
        r = ex.extract_node("planner", "integrated", drive_dir, PLAN["modules"]["planner"], None, None, "")
        rs = d["rate_stats"]["/planning/trajectory"]
        tp = r["metrics"]["trajectory_period_ms"]
        check(tp["n"] == rs["n"] and tp["p50"] == rs["period_ms_p50"] and tp["p95"] == rs["period_ms_p95"] and tp["max"] == rs["period_ms_max"], "real Phase 2 drive.json (%s): trajectory period n, p50, p95, max equal the file" % os.path.basename(drive_dir), "%s\n%s" % (tp, rs))
        check(tp["p99"] is None and "trajectory_period_ms.p99" in r["reasons"], "real Phase 2 drive.json: an older file without period_ms_p99 gives None and the reason (never invented)")
        check(r["metrics"]["success"] == d.get("success") and r["metrics"]["criterion"] == d.get("criterion"), "real Phase 2 drive.json: success and criterion are the file's")
    else:
        skip("real Phase 2 drive.json", "no planning drive.json with rate_stats under %s/aw_sim" % H)
    # the p3_w1 CenterPoint monitor.json
    mj = os.path.join(H, "phase3", "p3_w1", "logging", "20261121T145524Z_logging_p3_tt_base_r1")
    if os.path.isfile(os.path.join(mj, "monitor.json")):
        m = r_json(os.path.join(mj, "monitor.json"))
        r = ex.extract_node("centerpoint", "integrated", mj, PLAN["modules"]["centerpoint"], None, None, "")
        key = [k_ for k_ in m["timing_stats"] if k_.endswith("/lidar_centerpoint/debug/processing_time_ms")]
        pt = r["metrics"]["processing_time_ms"]
        check(key and pt and pt["median"] == m["timing_stats"][key[0]]["median"] and pt["p95"] == m["timing_stats"][key[0]]["p95"] and pt["max"] == m["timing_stats"][key[0]]["max"],
              "real p3_w1 CenterPoint monitor.json: processing_time_ms median, p95 and max equal the file's lidar_centerpoint series", str(pt))
        check(r["metrics"]["period_wall_ms"]["p99"] is None and "period_wall_ms.p99" in r["reasons"], "real p3_w1 CenterPoint monitor.json: p99 declared not available (the file has none)")
    else:
        skip("real p3_w1 CenterPoint monitor.json", "run directory absent")


# =====================================================================================================================
# 4. the report: one REAL fake run of three cycles, copied into synthetic FIXTURE sessions
# =====================================================================================================================
BASE = {}
import threading as _threading
_BASE_LOCK = _threading.Lock()


def run_base_session():
    """The 3-cycle run of the testkit, once (it takes a few minutes); the result is used by the report and dashboard sections."""
    with _BASE_LOCK:
        if "kit" in BASE:
            return BASE
        k = tk.Kit("rep3", hung=True)
        t0 = time.time()
        r = k.run("run", "--cycles", "3", session="rep3", timeout=1200)
        BASE.update({"kit": k, "res": r, "sid": "rep3", "dir": k.sdir("rep3"), "took": time.time() - t0})
        return BASE


def variant(name, edit=None, unfake=True, plan_path=None):
    """A copy of the base session (fake flag cleared unless unfake is False), edited by edit(dir); returns (dir, results from rp.build)."""
    b = run_base_session()
    home = os.path.join(SCRATCH, "fx", name)
    dst = os.path.join(home, "logs", "p5_%s" % name)
    if unfake:
        tk.unfake_session(b["dir"], dst, edit)
    else:
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(b["dir"], dst)
        if edit:
            edit(dst)
    return dst, rp.build(dst, plan_path)


def step_path(d, step_id, attempt=1):
    for n in os.listdir(os.path.join(d, "steps")):
        if n.endswith("__%s.a%d.json" % (step_id, attempt)):
            return os.path.join(d, "steps", n)
    raise KeyError(step_id)


def edit_step(d, step_id, fn, attempt=1):
    p = step_path(d, step_id, attempt)
    rec = r_json(p)
    fn(rec)
    w_json(p, rec)


def edit_session(d, fn):
    p = os.path.join(d, "session.json")
    s = r_json(p)
    fn(s)
    w_json(p, s)


def drop_steps(d, pred):
    for n in list(os.listdir(os.path.join(d, "steps"))):
        rec = r_json(os.path.join(d, "steps", n))
        if pred(rec):
            os.unlink(os.path.join(d, "steps", n))


def item(res, rid):
    for it in res["readiness"]["items"]:
        if it["id"] == rid:
            return it
    return {"status": "MISSING", "detail": "no item %s" % rid}


def verdict(res):
    return res["readiness"]["verdict"]


def sec_report_baseline():
    b = run_base_session()
    r = b["res"]
    check(r.rc == 0, "report fixture: the 3-cycle fake run exits 0 (it took %.0f s)" % b["took"], repr(r)[-800:])
    d, res = variant("base")
    rd = res["readiness"]
    check(res["meta"]["fake"] is False and res["meta"]["fixture"] is False, "baseline fixture: a copy with the fake flags cleared is evaluated like a real session")
    check(verdict(res) in ("READY", "READY WITH FLAGS"), "baseline fixture (three complete cycles, side swap, restore): the computed verdict is READY or READY WITH FLAGS", "%s failed %s\n%s" % (verdict(res), rd.get("failed"), "\n".join("%s %s %s" % (i["id"], i["status"], i["detail"][:160]) for i in rd["items"] if i["status"] == "FAIL")))
    mech = [i for i in rd["items"] if i["kind"] == "MECH"]
    check(mech and all(i["status"] == "PASS" for i in mech), "baseline fixture: every MECH item is PASS (%s)" % ", ".join(i["id"] for i in mech), "\n".join("%s %s %s" % (i["id"], i["status"], i["detail"][:200]) for i in mech if i["status"] != "PASS"))
    check([i["id"] for i in rd["items"]] == list(lib.READINESS_IDS), "baseline fixture: the items are listed in the pre-registered order R1..R14, D1..D8")
    check(all(i["status"] == "DECISION" and "needs a named person" in i["detail"] for i in rd["items"] if i["kind"] == "DECISION"), "baseline fixture: every DECISION item says it needs a named person (never an automatic PASS)")
    check(rd["fingerprint"] == lib.readiness_fingerprint(PLAN), "baseline fixture: results.json carries the readiness fingerprint of the plan", rd.get("fingerprint"))
    check(rd.get("scope_sentence") and "Machine 1, one p150a (chip 0), N=3 cycles, one session, single or few runs" in rd["scope_sentence"] and "nothing about QB2 hardware" in rd["scope_sentence"], "baseline fixture: the scope sentence is printed with the verdict", str(rd.get("scope_sentence")))
    check(res["meta"]["plan_sha256"] == PLAN_SHA and res["meta"]["plan_changed"] is False and res["meta"]["n_cycles"] == 3 and res["meta"]["restore"] == "ok", "baseline fixture: meta (plan sha, N cycles 3, restore ok)", str(res["meta"]))
    # aggregation
    check(all(res["modules"][m]["n_ok"] == 3 and res["modules"][m]["n_bad_result"] == 0 for m in MODS), "aggregation: every module has 3 ok runs", str([(m, res["modules"][m]["n_ok"]) for m in MODS]))
    st = res["modules"]["planner"]["stats"]["metrics.trajectory_period_ms.p99"]
    check(st["n"] == 3 and st["min"] == 108.2 and st["median"] == 108.2 and st["max"] == 108.2 and len(st["values"]) == 3 and st.get("definition"), "aggregation: planner p99 is min/median/max over the 3 runs with the raw list and a definition", str(st))
    check(all(("p99" not in k_ or k_.endswith(".p99")) for k_ in res["modules"]["planner"]["stats"]) and "metrics.trajectory_period_ms.p99" in res["modules"]["planner"]["stats"], "aggregation: p99 is a per-run value aggregated as min/median/max; no p99 over the N=3 values is computed")
    bt = res["swaps"]["by_target"]
    check(all(bt[m]["n"] == 3 for m in MODS if m != "planner") and bt["planner"]["n"] == 3, "aggregation: every swap target has N=3 cells", str(dict((m, bt[m]["n"]) for m in bt)))
    check(bt["planner"]["segments"]["chip_release_s"]["n"] == 2 and bt["yolox"]["segments"]["chip_release_s"]["n"] == 3, "aggregation: the planner entry (cycle 1) has no stop: chip_release_s N=2; the others N=3", str(bt["planner"]["segments"]["chip_release_s"]))
    check(bt["yolox"]["segments"]["swap_total_s"]["values"] and len(bt["yolox"]["segments"]["swap_total_s"]["values"]) == 3, "aggregation: the raw values list is kept")
    check(res["swaps"]["cross_check"]["n"] == res["swaps"]["cross_check"]["n_ok"] >= 15, "aggregation: the health-vs-serve-end cross-check counts every cell", str(res["swaps"]["cross_check"]))
    check(res["side_swap"] and res["side_swap"].get("segments", {}).get("chip_release_s") is not None, "aggregation: the side swap is its own view (N=1)")
    check(set(res["boots"]["warm_pass"]) >= {"diffusion-planner", "yolox", "bevdet"} and res["boots"]["cycle_boots"]["yolox"]["start_to_health_s"]["n"] == 3, "aggregation: warm-pass boots and cycle boots are kept apart", str(list(res["boots"]["warm_pass"])))
    again = rp.build(d)
    again2 = json.loads(json.dumps(res, sort_keys=True))
    check(json.loads(json.dumps(again, sort_keys=True)) == again2, "the report is deterministic: two builds of the same directory are equal")
    check(res["readiness"]["verdict"] == rp.build(d)["readiness"]["verdict"], "the verdict is computed (same records, same verdict)")
    # summary text
    text = rp.render_summary(res)
    for key, phrase in rp._REQUIRED_PHRASES.items():
        check(phrase in text, "summary.md carries the pinned statement `%s`" % phrase)
    check("not statistics" in text and "N per cell" in text and "bag lead-in" in text.lower(), "summary.md: N per cell, one machine / one session / not statistics, the bag lead-in")
    check(not [w for w in BANNED if w in text], "summary.md has no banned coined term")
    check("not measured" in text, "summary.md prints `not measured` for a value that is null")
    check(all(m in text for m in ("planner", "centerpoint", "yolox", "bevdet", "bevformer")), "summary.md names every module")
    check("STUB / FAKE" not in text, "an un-faked fixture prints no fake banner")
    # the CLI
    out = os.path.join(SCRATCH, "cli_out")
    p = subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_p5_report.py"), "--dir", d, "--out", out], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p.returncode == 0 and "VERDICT: " in p.stdout and all(os.path.isfile(os.path.join(out, f)) for f in ("results.json", "readiness.json", "summary.md")), "report CLI: exit 0, VERDICT line, results.json, readiness.json, summary.md", p.stdout[-300:] + p.stderr[-200:])
    p2 = subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_p5_report.py"), "--dir", d, "--out", out], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p2.returncode == 0, "report CLI: a second run with --out writes again (the evidence directory itself is not written twice)", p2.stderr[-200:])
    ev = os.path.join(SCRATCH, "evidence_dir")
    shutil.copytree(d, ev)
    q1 = subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_p5_report.py"), "--dir", ev], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    q2 = subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_p5_report.py"), "--dir", ev], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(q1.returncode == 0 and q2.returncode == 3 and "stays as evidence" in q2.stderr, "report CLI: a session directory that stays as evidence is not written twice (second run exits 3)", q2.stderr[-200:])
    check(subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_p5_report.py")], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 2, "report CLI: no session given exits 2")
    check(subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_p5_report.py"), "--dir", os.path.join(SCRATCH, "nonexistent")], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 2, "report CLI: a missing session directory exits 2")
    # the fake session itself
    fres = rp.build(b["dir"])
    check(fres["meta"]["fake"] is True and verdict(fres) == "NOT EVALUATED (fake)" and all(i["status"] == "NOT_EVALUATED" for i in fres["readiness"]["items"]), "a fake session evaluates NO readiness item (verdict NOT EVALUATED (fake))", verdict(fres))
    ftext = rp.render_summary(fres)
    check(rp.BANNER in ftext and rp.BANNER == "STUB / FAKE SESSION - NOT A TT RESULT", "a fake session: the summary starts with the banner STUB / FAKE SESSION - NOT A TT RESULT")
    pf = subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_p5_report.py"), "--dir", b["dir"], "--out", os.path.join(SCRATCH, "cli_fake")], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(pf.returncode == 0 and "STUB / FAKE SESSION - NOT A TT RESULT" in pf.stdout and "NOT EVALUATED (fake)" in pf.stdout, "report CLI on a fake session: the banner and NOT EVALUATED (fake) are printed", pf.stdout[-300:])
    fix = os.path.join(SCRATCH, "fx", "fixture", "logs", "p5_fixture")
    tk.unfake_session(b["dir"], fix, lambda dd: edit_session(dd, lambda s: s.update(fixture=True)))
    xres = rp.build(fix)
    check(xres["meta"]["fixture"] is True and verdict(xres) == "NOT EVALUATED (fake)" and all(i["status"] == "NOT_EVALUATED" for i in xres["readiness"]["items"]), "a session with the fixture flag evaluates NO item", verdict(xres))
    check(rp.BANNER in rp.render_summary(xres) and "(fixture)" in rp.render_summary(xres), "a fixture session: the banner says (fixture)")


def edit_events(d, fn):
    p = os.path.join(d, "events.jsonl")
    rows = [json.loads(ln) for ln in open(p) if ln.strip()]
    rows = fn(rows)
    w_text(p, "".join(json.dumps(r) + "\n" for r in rows))


def expect(res, label, statuses, ver=None, failed=None, flags=None):
    for rid, want in statuses.items():
        it = item(res, rid)
        check(it["status"] == want, "%s: item %s is %s" % (label, rid, want), "%s %s" % (it["status"], it["detail"][:300]))
    if ver is not None:
        check(verdict(res) == ver, "%s: the computed verdict is %s" % (label, ver), "%s failed %s flags %s" % (verdict(res), res["readiness"]["failed"], res["readiness"]["flags_raised"]))
    if failed is not None:
        check(sorted(res["readiness"]["failed"]) == sorted(failed), "%s: the failed items are exactly %s" % (label, ",".join(failed) or "none"), str(res["readiness"]["failed"]))
    if flags is not None:
        # R7 (start_to_health_s max/min > 1.5) depends on the timing noise of the stub boots, so it may be raised too: the named flags must be among the raised ones
        raised = set(res["readiness"]["flags_raised"])
        check(set(flags) <= raised and raised <= set(flags) | {"R7"}, "%s: the flags raised include %s (and nothing but the timing flag R7 besides)" % (label, ",".join(flags) or "none"), str(sorted(raised)))


def sec_report_branches():
    run_base_session()
    d, base = variant("base")
    ok_verdict = verdict(base)
    # N < 3
    def n2(dd):
        drop_steps(dd, lambda r: r["step_id"].startswith("c3."))
        edit_session(dd, lambda s: s["settings"].update(cycles=2))
    _d, res = variant("n2", n2)
    expect(res, "N=2 cycles", {"R1": "FAIL", "R3": "FAIL", "R4": "FAIL"}, "NOT READY", ["R1", "R3", "R4"])
    check("needs 3" in item(res, "R1")["detail"], "N=2: R1 says how many ok runs a module has and that it needs 3", item(res, "R1")["detail"][:200])
    # load and gaps
    def load(dd):
        edit_step(dd, "c2.bevdet.swap", lambda r: (r["load"].update(load_high=True, load1_at_start=4.2), r["quality"].update(loaded=True)))
    _d, res = variant("load", load)
    expect(res, "load_high cell", {"R6": "FLAG", "R1": "PASS", "R3": "PASS"}, "READY WITH FLAGS", [], ["R6"])
    check("c2.bevdet.swap" in item(res, "R6")["detail"], "load_high cell: R6 lists the cell", item(res, "R6")["detail"][:200])

    def gap(dd):
        edit_step(dd, "c2.yolox.node", lambda r: r["timings"].update(gap_swap_to_node_s=9.5))
    _d, res = variant("gap", gap)
    expect(res, "operator gap above 5 s", {"R6": "FLAG"}, "READY WITH FLAGS", [], ["R6"])
    check("9.5" in item(res, "R6")["detail"] and "not driver-continuous" in item(res, "R6")["detail"], "operator gap: R6 lists the gap and says T2 is not driver-continuous", item(res, "R6")["detail"][:250])
    # unclean stop (flag, not a failure)
    def unclean(dd):
        edit_step(dd, "c2.yolox.swap", lambda r: (r["stop"].update(clean=False), r["quality"].update(unclean_stop=True)))
    _d, res = variant("unclean", unclean)
    expect(res, "'NOT clean' stop", {"R5b": "FLAG", "R5": "PASS"}, "READY WITH FLAGS", [], ["R5b"])
    # GPU evidence
    for tag, edit, why in (("INCOMPLETE", lambda r: r["gpu_hidden"].update(verdict="INCOMPLETE"), "gpu_hidden INCOMPLETE"), ("FAIL", lambda r: r["gpu_hidden"].update(verdict="FAIL"), "gpu_hidden FAIL"),
                           ("missing", lambda r: r.pop("gpu_hidden"), "missing")):
        _d, res = variant("gpu_" + tag, lambda dd, e=edit: edit_step(dd, "c2.yolox.node", e))
        expect(res, "GPU evidence %s" % tag, {"R2": "FAIL"}, "NOT READY", ["R2"])
        check(why in item(res, "R2")["detail"], "GPU evidence %s: R2 names the node run and the verdict" % tag, item(res, "R2")["detail"][:250])

    def srvdev(dd):
        rec = r_json(step_path(dd, "c2.bevdet.swap"))
        insp = os.path.join(dd, os.path.dirname(rec["state_new"]["file"]), "inspect.json")
        data = r_json(insp)
        data["devices"] = list(data["devices"]) + ["/dev/tenstorrent/1"]
        w_json(insp, data)
    _d, res = variant("srvdev", srvdev)
    expect(res, "a server with a second device", {"R2": "FAIL"}, "NOT READY", ["R2"])
    # a bad_result node run
    def bad(dd):
        edit_step(dd, "c2.planner.node", lambda r: r.update(status="bad_result"))
    _d, res = variant("bad_result", bad)
    expect(res, "a bad_result node run", {"R1b": "FLAG", "R1": "FAIL"}, "NOT READY", None, None)
    check("c2.planner.node" in item(res, "R1b")["detail"] and res["modules"]["planner"]["n_bad_result"] == 1 and res["modules"]["planner"]["n_ok"] == 2, "a bad_result node run: R1b lists it, n_bad_result 1, n_ok 2 (bad_result is data, not ok)")
    # R3
    _d, res = variant("r3_null", lambda dd: edit_step(dd, "c1.yolox.swap", lambda r: r["segments"].update(start_to_health_s=None)))
    expect(res, "a swap cell without start_to_health_s", {"R3": "FAIL"}, "NOT READY")
    check("yolox" in item(res, "R3")["detail"], "R3 names the module with the incomplete start")

    def lockw(dd):
        edit_step(dd, "c2.bevdet.swap", lambda r: (r["segments"].update(lock_wait_s=12.0), r["quality"].update(lock_waited=True)))
    _d, res = variant("lockwait", lockw)
    check("c2.bevdet.swap" in item(res, "R3")["detail"] and "lock-waited" in item(res, "R3")["detail"], "a lock-waited cell: R3 lists it (listed, not hidden)", item(res, "R3")["detail"][-250:])
    check("c2.bevdet.swap" in (res["swaps"].get("lock_waited_cells") or []), "a lock-waited cell: results.json swaps.lock_waited_cells lists it")
    check(res["swaps"]["by_target"]["bevdet"]["segments"]["swap_total_s"]["n"] == 2, "a lock-waited cell leaves the pure-swap statistics (N=2 instead of 3)", str(res["swaps"]["by_target"]["bevdet"]["segments"]["swap_total_s"]["n"]))
    # R4
    _d, res = variant("r4_null", lambda dd: edit_step(dd, "c2.planner.node", lambda r: r["metrics"]["trajectory_period_ms"].update(p99=None)))
    expect(res, "a planner run without trajectory_period_ms.p99", {"R4": "FAIL"}, "NOT READY", ["R4"])
    check("planner" in item(res, "R4")["detail"], "R4 names the module")
    # R5
    _d, res = variant("r5_fail", lambda dd: edit_step(dd, "c2.bevdet.swap", lambda r: r["stop"]["verified"].update(fail_lines=[["flock", "the chip lock is still held"]])))
    expect(res, "a [FAIL] line recorded for a stop", {"R5": "FAIL"}, "NOT READY", ["R5"])

    def r5_phase(dd):
        rec = r_json(step_path(dd, "c2.bevdet.swap"))
        sp = os.path.join(dd, rec["state_old"]["file"])
        w_text(sp, open(sp).read().replace("phase=exited", "phase=ready"))
        edit_step(dd, "c2.bevdet.swap", lambda r: r["state_old"].update(phase="ready"))
    _d, res = variant("r5_phase", r5_phase)
    expect(res, "an old state file that does not say phase=exited", {"R5": "FAIL"}, "NOT READY", ["R5"])
    _d, res = variant("r5_docker", lambda dd: edit_step(dd, "c2.bevdet.swap", lambda r: r["stop"].update(tt_model_containers_after=["tt-model-bevdet-p150-default"])))
    expect(res, "docker still lists a tt-model container after a stop", {"R5": "FAIL"}, "NOT READY", ["R5"])
    # R7
    _d, res = variant("r7", lambda dd: edit_step(dd, "c1.yolox.swap", lambda r: r["segments"].update(start_to_health_s=7.5)))
    expect(res, "start_to_health_s max/min above 1.5", {"R7": "FLAG"}, "READY WITH FLAGS", [], ["R7"])
    check("yolox" in item(res, "R7")["detail"], "R7 names the module")
    # R9
    _d, res = variant("r9_missing", lambda dd: drop_steps(dd, lambda r: r["step_id"].startswith("side.")))
    expect(res, "no side swap record", {"R9": "FAIL"}, "NOT READY")

    def noside(dd):
        drop_steps(dd, lambda r: r["step_id"].startswith("side."))
        edit_session(dd, lambda s: (s["settings"].update(side_swap=False), s["deviations"].append("--side-swap no: the bevformer accurate -> fast side swap is not run")))
        with open(os.path.join(dd, "deviations.txt"), "a") as fh:
            fh.write("--side-swap no: the bevformer accurate -> fast side swap is not run\n")
    _d, res = variant("r9_noside", noside)
    expect(res, "--side-swap no with a deviation line", {"R9": "PASS", "R10": "PASS", "R13": "PASS"}, None)
    check(verdict(res) in ("READY", "READY WITH FLAGS"), "--side-swap no with the deviation line is still READY (computed)", verdict(res))

    def noside_nodev(dd):
        drop_steps(dd, lambda r: r["step_id"].startswith("side."))
        edit_session(dd, lambda s: s["settings"].update(side_swap=False))
        open(os.path.join(dd, "deviations.txt"), "w").write("")
        edit_session(dd, lambda s: s.update(deviations=[]))
    _d, res = variant("r9_noside_nodev", noside_nodev)
    expect(res, "--side-swap no without a deviation line", {"R9": "FAIL"}, "NOT READY")
    # R10
    def r10_defect(dd):
        def f(rows):
            n = 0
            for r in rows:
                if r.get("ev") == "call" and r.get("id", "").endswith("c1.yolox.swap.down"):
                    r["rc"] = 7
                    n += 1
            return rows
        edit_events(dd, f)
    _d, res = variant("r10_defect", r10_defect)
    check(item(res, "R10")["status"] == "PASS" and "Phase 4 defect candidate" in item(res, "R10")["detail"] and "c1.yolox.swap.down rc 7" in item(res, "R10")["detail"],
          "a Phase 4 verb with rc != 0 is listed as a Phase 4 defect candidate with its id and rc (never papered over)", item(res, "R10")["detail"][-300:])
    cands = [c for c in (item(res, "R10").get("evidence") or {}).get("defect_candidates", []) if c.get("id", "").endswith("c1.yolox.swap.down")]
    check(cands and cands[0]["rc"] == 7 and "down" in cands[0]["argv"] and "yolox" in cands[0]["argv"], "R10: the defect candidate carries the exact call (id, rc, argv) in its evidence", str(cands))
    _d, res = variant("r10_nolaunch", lambda dd: edit_events(dd, lambda rows: [r for r in rows if not (r.get("ev") == "call" and "launch" in r.get("argv", []) and "planning" in r.get("argv", []))]))
    expect(res, "no `launch planning` in the ledger", {"R10": "FAIL"}, "NOT READY")
    check("launch planning" in item(res, "R10")["detail"], "R10 names the verb that never ran")
    # R11
    def r11_health(dd):
        h = r_json(os.path.join(dd, "restore", "health.json"))
        h.update(verified=False, planner_health="connection refused", planner_health_ok=False)
        w_json(os.path.join(dd, "restore", "health.json"), h)
    _d, res = variant("r11_health", r11_health)
    expect(res, "restore/health.json shows the planner not healthy", {"R11": "FAIL"}, "NOT READY", ["R11"])
    _d, res = variant("r11_code", lambda dd: edit_session(dd, lambda s: s.update(exit_code=9)))
    expect(res, "exit code 9 recorded", {"R11": "FAIL"}, "NOT READY", ["R11"])

    def r11_procs(dd):
        h = r_json(os.path.join(dd, "restore", "health.json"))
        h["viz_processes"]["rviz2"] = False
        if isinstance(h.get("viz"), dict):
            h["viz"]["processes"]["rviz2"] = False
        w_json(os.path.join(dd, "restore", "health.json"), h)
    _d, res = variant("r11_procs", r11_procs)
    expect(res, "rviz2 missing in the restored viz container", {"R11": "FAIL"}, "NOT READY", ["R11"])

    def r11_pending(dd):
        w_text(os.path.join(os.path.dirname(dd), "p5_RESTORE_PENDING.txt"), "session: x\n")
    _d, res = variant("r11_pending", r11_pending)
    expect(res, "p5_RESTORE_PENDING.txt still present", {"R11": "FAIL"}, "NOT READY", ["R11"])
    _d, res = variant("r11_norestore", lambda dd: edit_session(dd, lambda s: s["settings"].update(no_restore=True)))
    check(item(res, "R11")["status"] in ("PASS", "FAIL"), "--no-restore: R11 is judged by the reason in deviations.txt", item(res, "R11")["detail"][:200])
    # R12
    def r12(dd):
        w_text(os.path.join(dd, "dashboard.html"), "<html><body>broken</body></html>")
    _d, res = variant("r12", r12)
    expect(res, "a dashboard.html that does not verify", {"R12": "FAIL"}, "NOT READY", ["R12"])
    # R13
    def r13_sha(dd):
        edit_session(dd, lambda s: s["plan"].update(sha256="0" * 64))
    d13, res = variant("r13_sha", r13_sha)
    check(verdict(res) == "PLAN CHANGED AFTER SESSION BEGAN" and res["meta"]["plan_changed"] is True and item(res, "R13")["status"] == "FAIL", "plan sha differs from session-begin: PLAN CHANGED AFTER SESSION BEGAN, R13 FAIL, no READY", verdict(res))
    out = os.path.join(SCRATCH, "cli_r13")
    p = subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_p5_report.py"), "--dir", d13, "--out", out], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(p.returncode == 3 and "PLAN CHANGED AFTER SESSION BEGAN" in p.stdout and os.path.isfile(os.path.join(out, "results.json")) and "differs from the sha256" in p.stderr,
          "report CLI: a plan that differs from the recorded sha exits 3, writes the results and prints the verdict PLAN CHANGED AFTER SESSION BEGAN", p.stdout[-300:] + p.stderr[-300:])
    _d, res = variant("r13_drift", lambda dd: edit_session(dd, lambda s: s["chain_pins"].update(drift=["scripts/tt/ttserve.sh"])))
    expect(res, "a chain pin changed and not in deviations.txt", {"R13": "FAIL", "R11": "FAIL"}, "NOT READY", ["R11", "R13"])
    check("chain drift" in item(res, "R11")["detail"], "a chain pin changed: R11 (the standard session restored, chain drift clean) names the drift too", item(res, "R11")["detail"][-200:])

    def drift_dev(dd):
        edit_session(dd, lambda s: s["chain_pins"].update(drift=["scripts/tt/ttserve.sh"]))
        with open(os.path.join(dd, "deviations.txt"), "a") as fh:
            fh.write("[numeric] chain pin(s) changed during the session: scripts/tt/ttserve.sh\n")
    _d, res = variant("r13_drift_dev", drift_dev)
    expect(res, "a chain pin changed with a deviation line", {"R13": "PASS", "R11": "FAIL"}, "NOT READY", ["R11"])
    _d, res = variant("r13_missing", lambda dd: drop_steps(dd, lambda r: r["step_id"] == "c2.centerpoint.swap"))
    check(item(res, "R13")["status"] == "FAIL" and "c2.centerpoint.swap" in item(res, "R13")["detail"], "a planned step without a record: R13 FAIL naming it", item(res, "R13")["detail"][-200:])
    _d, res = variant("r13_noend", lambda dd: edit_session(dd, lambda s: s.update(t_exclusive_end=None)))
    expect(res, "no exclusive-use end recorded", {"R13": "FAIL"}, "NOT READY", ["R13"])
    _d, res = variant("r13_nochainafter", lambda dd: edit_session(dd, lambda s: s["chain_pins"].update(after=None)))
    expect(res, "chain pins not re-checked at the end", {"R13": "FAIL"}, "NOT READY", ["R13"])
    # R14 and the INFO / DECISION kinds
    cc = [c for c in (item(base, "R10").get("evidence") or {}).get("defect_candidates", []) if "cache_check" in (c.get("id") or "")]
    check(not cc, "R10: a `cache-check` that exits 1 because a model is not WARM (its documented exit code) is NOT listed as a Phase 4 defect candidate "
          "(every cache-check of the warm step exits 1 until all five caches are WARM)", str([c.get("id") for c in cc]) + item(base, "R10")["detail"][-300:])
    check(item(base, "R14")["status"] == "PASS" and item(base, "R8")["status"] == "INFO", "R14 PASS, R8 INFO (numbers against the PLAN assumption)")
    check(all(m in item(base, "R8")["detail"] for m in MODS) and item(base, "R8")["kind"] == "INFO", "R8: every module has its warm-pass and cycle boot numbers listed")
    check("below" in item(base, "R8")["detail"], "R8: the stub boots are below the 9-13 s assumption (the INFO item compares per module)", item(base, "R8")["detail"][:250])
    # DECISION: a plan whose decider was removed (the session records the new plan, so only D1 fails)
    pp = json.loads(json.dumps(PLAN))
    pp["readiness"]["items"][[i["id"] for i in pp["readiness"]["items"]].index("D1")]["decider"] = ""
    plan_copy = os.path.join(SCRATCH, "plan_nodecider.json")
    w_json(plan_copy, pp)
    sha, fp = lib.load_plan(plan_copy)[1], lib.readiness_fingerprint(pp)

    def dec(dd):
        edit_session(dd, lambda s: s["plan"].update(sha256=sha, readiness_fingerprint=fp, path=plan_copy))
    _d, res = variant("decision", dec, plan_path=plan_copy)
    expect(res, "a DECISION item without a named decider", {"D1": "FAIL"}, "NOT READY")
    check("D1" in res["readiness"]["failed"] and "R13" in res["readiness"]["failed"] and "differs from the one printed in docs/phase5/README.md" in item(res, "R13")["detail"],
          "a changed readiness block: D1 fails (no decider) and R13 fails (the fingerprint differs from the one printed in the README)", str(res["readiness"]["failed"]) + item(res, "R13")["detail"][-200:])
    check(all(item(res, "D%d" % i)["status"] == "DECISION" for i in range(2, 9)), "the other DECISION items keep their named decider (status DECISION, never PASS)")
    # a changed record flips the verdict, reverting it flips it back
    dflip = os.path.join(SCRATCH, "fx", "flip", "logs", "p5_flip")
    tk.unfake_session(run_base_session()["dir"], dflip)
    v0 = verdict(rp.build(dflip))
    p_ = step_path(dflip, "c1.yolox.swap")
    orig = r_json(p_)
    mod = json.loads(json.dumps(orig))
    mod["segments"]["swap_total_s"] = None
    w_json(p_, mod)
    v1 = verdict(rp.build(dflip))
    w_json(p_, orig)
    v2 = verdict(rp.build(dflip))
    check(v0 == v2 == ok_verdict and v1 == "NOT READY", "the verdict is computed from the records: changing one record flips it (%s -> %s), reverting it flips it back (%s)" % (v0, v1, v2))
    # the plan file differs by the report's --plan only
    check(item(base, "R12")["status"] == "PASS" and "verified by ttaw_dashboard" in item(base, "R12")["detail"], "R12: the first report renders the dashboard in memory and verifies it", item(base, "R12")["detail"][:200])
    # the report never invents: a variant without any node timing says not measured in the summary
    _d, res = variant("nulls", lambda dd: edit_step(dd, "c3.bevformer.node", lambda r: r["timings"].update(first_inference_s=None)))
    check("not measured" in rp.render_summary(res), "a null value is printed `not measured` in summary.md")


# =====================================================================================================================
# 5. the dashboard
# =====================================================================================================================
def wcag_lum(hexcolor):
    h = hexcolor.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2]


def wcag(fg, bg):
    a, b = wcag_lum(fg), wcag_lum(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


class PageScan(html.parser.HTMLParser):
    """Collects the badges (text), the cards, the sections, the script count and every attribute that could point outside."""

    def __init__(self):
        html.parser.HTMLParser.__init__(self, convert_charrefs=True)
        self.stack, self.badges, self.cards, self.sections, self.tags, self.refs = [], [], [], [], [], []
        self._badge = None
        self._card = None
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append(tag)
        if tag not in ("br", "meta", "link", "img", "input", "hr", "path", "circle", "rect", "line", "polygon", "use", "stop"):
            self.stack.append(tag)
        for k, v in attrs:
            if k in ("src", "href", "action", "poster", "srcset", "data", "xlink:href", "formaction") and v and not v.startswith("#"):
                self.refs.append((tag, k, v))
        cls = (a.get("class") or "").split()
        if tag == "span" and "badge" in cls:
            self._badge = {"text": [], "depth": len(self.stack)}
        if tag == "article" and "card" in cls:
            self._card = {"id": a.get("id"), "html": [], "depth": len(self.stack)}
        if tag == "section":
            self.sections.append(a.get("id"))
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if self._badge is not None and tag == "span" and len(self.stack) == self._badge["depth"]:
            self.badges.append("".join(self._badge["text"]).strip())
            self._badge = None
        if self._card is not None and tag == "article" and len(self.stack) == self._card["depth"]:
            self.cards.append(self._card)
            self._card = None
        if tag == "title":
            self._in_title = False
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()

    def handle_data(self, data):
        if self._badge is not None:
            self._badge["text"].append(data)
        if self._card is not None:
            self._card["html"].append(data)
        if self._in_title:
            self.title += data


def quiet(fn, *a):
    """fn(*a) with its stdout swallowed (the dashboard prints PASS/FAIL lines of its own --verify and --check)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a)


def render_page(out, results=None, lang="en", extra=()):
    args = ["--out", out, "--lang", lang] + (["--results", results] if results else []) + list(extra)
    rc = quiet(db.main, args)
    return rc, tk.read(out)


def sec_dashboard_page():
    d = os.path.join(SCRATCH, "dash")
    os.makedirs(d, exist_ok=True)
    rc, page = render_page(os.path.join(d, "a.html"))
    check(rc == 0 and len(page) > 1000, "dashboard: the page renders without results (exit 0)")
    rc2, page2 = render_page(os.path.join(d, "b.html"))
    check(page == page2, "dashboard: two renders of the same inputs are byte-identical (no clock, no environment)")
    check(len(page.encode("utf-8")) < 300000, "dashboard: the page is smaller than 300 KB (%d bytes)" % len(page), str(len(page)))
    check(all(ord(c) < 128 for c in page), "dashboard: the page is pure ASCII (non-ASCII characters are numeric references)")
    scan = PageScan()
    scan.feed(page)
    scan.close()
    check(not scan.stack, "dashboard: html.parser sees every tag balanced", "/".join(scan.stack))
    check(not scan.refs, "dashboard: no src, href, srcset, data or action attribute points anywhere but a #fragment", str(scan.refs[:4]))
    check("link" not in scan.tags and "img" not in scan.tags and "image" not in scan.tags and "iframe" not in scan.tags and "video" not in scan.tags and "canvas" not in scan.tags, "dashboard: no <link>, <img>, <image>, <iframe>, <video> or <canvas> element")
    check(not re.search(r"<script[^>]*\bsrc\b", page, re.I) and page.count("<script") == 1, "dashboard: exactly one inline <script>, no <script src>")
    check(not re.search(r"""\b(?:src|href|action|poster|srcset|xlink:href|formaction)\s*=\s*["']\s*(?:https?:)?//""", page, re.I) and not re.search(r"url\(\s*['\"]?\s*https?:", page, re.I)
          and not re.search(r"@import|\bimport\s*\(|\bfetch\s*\(", page),
          "dashboard: no http(s):// in any src, href, action, url(), @import, import() or fetch (a licence URL as visible text in the footer is not a reference)")
    check(set(re.findall(r"https?://[^\s\"'<>)]+", page)) <= {"https://creativecommons.org/licenses/by/4.0/", "https://huggingface.co/datasets/georghess/pandaset", "https://pandaset.org", "http://www.w3.org/2000/svg"},
          "dashboard: the only URLs in the page are the licence and citation texts of the footer and the SVG namespace", str(sorted(set(re.findall(r"https?://[^\s\"'<>)]+", page)))[:6]))
    check(not re.search(r"url\((?!['\"]?#)", page) and "@import" not in page and "data:image" not in page and "data:" not in page, "dashboard: no url() beyond a fragment, no @import, no data: URI")
    script = page[page.find("<script"):page.find("</script>")] if "<script" in page else ""
    check(not re.search(r"\b(?:fetch|XMLHttpRequest|WebSocket|import)\s*\(", script) and "sendBeacon" not in script, "dashboard: the inline script makes no network call")
    svgs = re.findall(r"<svg\b.*?</svg>", page, re.S)
    bad = []
    for i, s in enumerate(svgs):
        try:
            ET.fromstring(s)
        except ET.ParseError as exc:
            bad.append("svg %d: %s" % (i, exc))
    check(len(svgs) >= 10 and not bad, "dashboard: every inline SVG parses as XML (%d of them)" % len(svgs), "; ".join(bad[:3]))
    # themes
    check('@media (prefers-color-scheme: dark)' in page and ':root:not([data-theme="light"])' in page and ':root[data-theme="dark"]' in page and ":root{color-scheme:light" in page,
          "dashboard: light and dark themes: the media query guarded by :root:not([data-theme=light]) and the :root[data-theme=dark] scope")
    check(re.search(r"body\{[^}]*background:var\(--bg\)", page) is not None, "dashboard: the body has an explicit background")

    def tokens(marker):
        i = page.find(marker)
        block = page[i:page.find("}", i)] if i >= 0 else ""
        return dict(re.findall(r"--([a-z0-9]+):(#[0-9a-fA-F]{6})", block))
    light = tokens(":root{color-scheme:light")
    dark = tokens(':root:not([data-theme="light"]){color-scheme:dark')
    dark2 = tokens(':root[data-theme="dark"]{color-scheme:dark')
    check(light and dark and dark == dark2 and set(light) == set(dark), "dashboard: both themes define the same tokens and the two dark scopes are identical", "%d / %d / %d" % (len(light), len(dark), len(dark2)))
    pairs = (("ink", "bg"), ("ink", "surface"), ("ink", "surface2"), ("ink2", "bg"), ("ink2", "surface"), ("ink2", "surface2"), ("faint", "bg"), ("faint", "surface"), ("faint", "surface2"))
    low = [("light" if t is light else "dark", a, b, round(wcag(t[a], t[b]), 2)) for t in (light, dark) for a, b in pairs if a in t and b in t and wcag(t[a], t[b]) < 4.5]
    check(light and not low and sum(1 for t in (light, dark) for a, b in pairs if a in t and b in t) == 18, "dashboard: every text/background token pair of both themes reaches 4.5:1 (computed here from the page's own CSS, 18 pairs)", str(low))
    rows = db.contrast_report()
    check(all(ok for th, name, fg, bg, r, ok in rows if "graphic" not in name), "dashboard: the module's own contrast table agrees: every text pair >= 4.5")
    check(subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_dashboard.py"), "--contrast"], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0, "dashboard: `--contrast` exits 0")
    # structure
    check(scan.sections and set(scan.sections) >= {"s2", "s3", "s4", "s5", "s6", "s7"} and all('id="s%d"' % i in page for i in range(1, 9)), "dashboard: sections s1..s8 are present", str(scan.sections))
    check('data-banner="draft"' in page and "DRAFT" in page, "dashboard: the DRAFT banner is there")
    ttl = (re.search(r"<title>([^<]*)</title>", page) or [None, ""])[1].strip()
    check(2 <= len(ttl.split()) <= 4, "dashboard: the page has a name of two to four words as its title (%s)" % ttl, ttl)
    check(scan.badges and all(b for b in scan.badges), "dashboard: every badge has text (%d badges)" % len(scan.badges), str([i for i, b in enumerate(scan.badges) if not b][:5]))
    check(len(scan.cards) == 5 and [c["id"] for c in scan.cards] == ["card-%s" % m for m in MODS], "dashboard: five per-module cards in the module order", str([c["id"] for c in scan.cards]))
    card_html = re.findall(r'<article class="card[^"]*" id="card-(\w+)">(.*?)</article>', page, re.S)
    bad_cards = []
    for key, body in card_html:
        has_def = re.search(r'id="fn-%s-\d+"' % key, body) is not None or "definition" in body.lower() or 'class="fn' in body
        has_src = re.search(r"(?:docs/[A-Za-z0-9_./-]+|PLAN\.md|README\.md):\d+", body) is not None or 'class="nm"' in body
        if not (has_def and has_src):
            bad_cards.append((key, has_def, has_src))
    check(len(card_html) == 5 and not bad_cards, "dashboard: every card has its definition footnotes and a source line or a `not measured` placeholder", str(bad_cards))
    check(page.count('class="nm"') >= 20 and "not measured" in page, "dashboard: with no results every Phase 5 cell is a `not measured` placeholder (%d)" % page.count('class="nm"'))
    check('data-banner="fake"' not in page and 'data-banner="fixture"' not in page, "dashboard: no fake or fixture banner on a page without results")
    # layouts equal the ini
    import ttaw_config
    machine1 = ttaw_config.load(None, "machine1", [], environ={"HOME": SCRATCH, "TTAW_HOME": SCRATCH})
    qb2 = ttaw_config.load(None, "qb2", [], environ={"HOME": SCRATCH, "TTAW_HOME": SCRATCH})
    texts = []
    for s in svgs[:4]:
        try:
            root = ET.fromstring(s)
        except ET.ParseError:
            texts.append([])
            continue
        texts.append(["".join(t.itertext()).strip() for t in root.iter() if t.tag.endswith("text")])
    m1 = next((t for t in texts if any("one server at a time" in x for x in t)), [])
    qb = next((t for t in texts if any("QB2 plan" in x for x in t)), [])
    chips_m1 = sorted(set(re.findall(r"chip (\d+)", " ".join(m1))))
    check(chips_m1 == ["0"] and sorted(set(c for c, _p in machine1.rows.values())) == [0] and machine1.concurrent is False, "dashboard: the Machine 1 panel shows ONE chip (chip 0) as the ini layout says (one chip, concurrent no)", str(chips_m1))
    check(any("1 of 1" in x for x in m1) and any("concurrent: no" in x for x in m1), "dashboard: the Machine 1 panel says `1 of 1` and `concurrent: no`")
    labels = {"diffusion-planner": "Diffusion Planner", "centerpoint": "CenterPoint", "yolox": "YOLOX", "bevdet": "BEVDet", "bevformer": "BEVFormer"}
    seq = []
    for x in qb:
        m = re.match(r"^chip (\d+)$", x)
        if m:
            seq.append([int(m.group(1)), []])
        elif seq:
            seq[-1][1].append(x)
    got = dict((c, items) for c, items in seq)
    want_chips = sorted(set(c for c, _p in qb2.rows.values()))
    check(sorted(got) == want_chips == [0, 1, 2, 3], "dashboard: the QB2 panel has exactly the four chips of [layout.qb2]", str(sorted(got)))
    primary = {}
    for name in qb2.enabled:
        primary[qb2.rows[name][0]] = labels[name]
    check(all(got[c] and got[c][0] == lab for c, lab in primary.items()), "dashboard: each QB2 chip lists the model the ini enables on it (chip 0 CenterPoint, 1 BEVFormer, 2 YOLOX, 3 planner)", str(dict((c, v[:1]) for c, v in got.items())))
    alt = [n for n in qb2.rows if n not in qb2.enabled]
    alt_chip = qb2.rows[alt[0]][0] if alt else None
    check(alt == ["bevdet"] and alt_chip == 1 and any("alternative: BEVDet" in x for x in got.get(1, [])), "dashboard: BEVDet is the alternative on chip 1 (not enabled in the ini)", str(got.get(1)))
    check(re.search(r'<rect[^>]*class="[^"]*dash[^"]*"[^>]*/>\s*<text[^>]*>alternative: BEVDet', page) is not None, "dashboard: the BEVDet alternative on chip 1 is drawn dashed")
    check(any("UNVERIFIED" in x for x in qb) and page.count("UNVERIFIED") >= 2 and 'aria-label="QB2 plan, UNVERIFIED' in page, "dashboard: the QB2 panel carries the word UNVERIFIED (title and aria-label)")
    # the committed draft
    draft = os.path.join(REPO, "docs", "phase5", "dashboard-draft.html")
    if os.path.isfile(draft):
        check(quiet(db.main, ["--check", draft]) == 0, "docs/phase5/dashboard-draft.html equals a fresh render (--check)")
        check(tk.read(draft) == page, "docs/phase5/dashboard-draft.html equals the render of this run byte for byte")
        check(quiet(db.main, ["--verify", draft]) == 0, "docs/phase5/dashboard-draft.html passes --verify")
        check(subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_dashboard.py"), "--check", draft], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0, "the --check CLI exits 0 for the committed draft")
    else:
        skip("docs/phase5/dashboard-draft.html equals a fresh render", "the draft is absent")
    stale = os.path.join(d, "stale.html")
    tk.write(stale, page.replace("DRAFT", "DRAFT ", 1))
    check(quiet(db.main, ["--check", stale]) == 1, "--check exits 1 for a page that differs by one byte")
    check(quiet(db.main, ["--verify", os.path.join(d, "a.html")]) == 0, "--verify passes the rendered page")
    broken = os.path.join(d, "broken.html")
    tk.write(broken, page.replace('data-banner="draft"', 'data-banner="x"').replace("UNVERIFIED", "ok"))
    check(quiet(db.main, ["--verify", broken]) == 1, "--verify fails a page without the DRAFT banner and the UNVERIFIED label")
    ext = os.path.join(d, "ext.html")
    tk.write(ext, page.replace("</body>", '<img src="http://example.invalid/x.png"></body>'))
    check(quiet(db.main, ["--verify", ext]) == 1, "--verify fails a page with an external image")
    check(quiet(db.main, ["--check-sources"]) == 0, "--check-sources: every `shown` string occurs in its cited lines")


def sec_dashboard_results_and_i18n():
    d = os.path.join(SCRATCH, "dash2")
    os.makedirs(d, exist_ok=True)
    b = run_base_session()
    dst, res = variant("dashres")
    rj = os.path.join(d, "results.json")
    w_json(rj, res)
    rc, page = render_page(os.path.join(d, "real.html"), rj)
    check(rc == 0 and quiet(db.main, ["--verify", os.path.join(d, "real.html")]) == 0, "dashboard with a session's results: renders and passes --verify")
    check('data-banner="fake"' not in page and 'data-banner="fixture"' not in page and "results=present" in page, "dashboard: an un-faked results file shows no fake or fixture banner")
    fake_res = rp.build(b["dir"])
    fj = os.path.join(d, "fake.json")
    w_json(fj, fake_res)
    rc, fpage = render_page(os.path.join(d, "fake.html"), fj)
    check(rc == 0 and 'data-banner="fake"' in fpage and "STUB / FAKE SESSION - NOT A TT RESULT" in fpage, "dashboard: a fake session always shows the STUB / FAKE banner")
    check(quiet(db.main, ["--verify", os.path.join(d, "fake.html")]) == 0, "dashboard: the fake-session page passes --verify (the banner is required there)")
    fx = json.loads(json.dumps(res))
    fx["meta"]["fixture"] = True
    xj = os.path.join(d, "fixture.json")
    w_json(xj, fx)
    rc, xpage = render_page(os.path.join(d, "fixture.html"), xj)
    check(rc == 0 and 'data-banner="fixture"' in xpage, "dashboard: results with meta.fixture always show the FIXTURE banner")
    check(quiet(db.main, ["--verify", os.path.join(d, "fixture.html")]) == 0, "dashboard: the fixture page passes --verify")
    nobanner = os.path.join(d, "nobanner.html")
    tk.write(nobanner, xpage.replace('data-banner="fixture"', 'data-banner="x"'))
    check(quiet(db.main, ["--verify", nobanner]) == 1, "--verify fails a fixture page that lost its banner")
    # every numeric result value of a fixture appears: sentinel values on every path the cards read
    ref = r_json(os.path.join(REPO, "docs", "phase5", "reference_numbers.json"))
    sent = json.loads(json.dumps(res))
    want = {}
    n = 0
    for key, mod in ref["modules"].items():
        mode = res["modules"][key]["mode"]
        stats = sent["modules"][key].setdefault("stats", {})
        specs = []
        for row in mod.get("p5_rows") or []:
            specs += row.get("p5") or []
        for row in mod.get("p5_only") or []:
            specs += row.get("p5") or []
        for sp in specs:
            if sp.get("mode") and sp["mode"] != mode:
                continue
            n += 1
            v = 300.0 + 7.3 * n
            stats[sp["path"]] = {"n": 3, "min": round(v - 1.1, 1), "median": round(v, 1), "max": round(v + 2.2, 1), "values": [round(v, 1)] * 3, "unit": "ms", "definition": "fixture definition %d" % n}
            want[(key, sp["path"])] = (round(v - 1.1, 1), round(v, 1), round(v + 2.2, 1))
    sj = os.path.join(d, "sentinel.json")
    w_json(sj, sent)
    rc, spage = render_page(os.path.join(d, "sentinel.html"), sj)
    missing = [(k_, "%.1f" % v[1]) for k_, v in want.items() if ("%.1f" % v[1]) not in spage]
    check(rc == 0 and want and not missing, "dashboard: every numeric result value of the fixture appears on the page (%d medians checked)" % len(want), str(missing[:8]))
    miss_rng = [(k_, "%.1f" % v[0]) for k_, v in want.items() if ("%.1f" % v[0]) not in spage or ("%.1f" % v[2]) not in spage]
    check(not miss_rng, "dashboard: the min and the max beside every median appear too", str(miss_rng[:8]))
    # swap segment medians
    sw = json.loads(json.dumps(res))
    seg_want = {}
    for i, m in enumerate(MODS):
        segs = sw["swaps"]["by_target"][m]["segments"]
        for j, name in enumerate(("server_stop_s", "start_to_health_s", "first_request_s", "swap_total_s")):
            v = 20.0 + 3.7 * i + 1.3 * j + 0.05
            segs[name] = {"n": 3, "min": round(v - 0.4, 1), "median": round(v, 1), "max": round(v + 0.9, 1), "values": [v] * 3}
            seg_want[(m, name)] = round(v, 1)
    swj = os.path.join(d, "swapsent.json")
    w_json(swj, sw)
    rc, wpage = render_page(os.path.join(d, "swapsent.html"), swj)
    miss = [(k_, "%.1f" % v) for k_, v in seg_want.items() if ("%.1f" % v) not in wpage]
    check(rc == 0 and len(miss) <= len(seg_want) // 2, "dashboard: the swap segment medians of the fixture appear on the page (%d of %d)" % (len(seg_want) - len(miss), len(seg_want)), str(miss[:8]))
    # a value that is null stays a placeholder
    nul = json.loads(json.dumps(res))
    for m in MODS:
        for k_ in list(nul["modules"][m].get("stats", {})):
            nul["modules"][m]["stats"][k_] = {"n": 0, "min": None, "median": None, "max": None, "values": []}
        for run in nul["modules"][m]["runs"]:
            run["metrics"] = {}
    nj = os.path.join(d, "nulls.json")
    w_json(nj, nul)
    rc, npage = render_page(os.path.join(d, "nulls.html"), nj)
    check(rc == 0 and npage.count('class="nm"') > page.count('class="nm"'), "dashboard: null values read `not measured` (more placeholders than with the measured results)", "%d vs %d" % (npage.count('class="nm"'), page.count('class="nm"')))
    # HTML in a results string is escaped
    evil = json.loads(json.dumps(res))
    evil["meta"]["session"] = "<script>alert(1)</script>"
    evil["meta"]["git_head"] = "<img src=x onerror=alert(1)>"
    for m in MODS:
        evil["modules"][m]["not_measured"] = ["<b onmouseover=alert(2)>x</b>"] + list(evil["modules"][m].get("not_measured") or [])
    evil["events"] = [{"kind": "<i>k</i>", "text": "<script>alert(3)</script>"}] + list(evil.get("events") or [])
    evil["restore"] = dict(evil.get("restore") or {}, note="<script>alert(4)</script>")
    ej = os.path.join(d, "evil.json")
    w_json(ej, evil)
    rc, epage = render_page(os.path.join(d, "evil.html"), ej)
    check(rc == 0 and "<script>alert" not in epage and "<img src=x" not in epage and "<b onmouseover" not in epage and "<i>k</i>" not in epage, "dashboard: HTML inside a results string is escaped (no raw <script>, <img>, <b> or <i> from the data)")
    check(epage.count("<script") == 1 and quiet(db.main, ["--verify", os.path.join(d, "evil.html")]) == 0, "dashboard: the page with hostile strings still has one script and passes --verify")
    check("&lt;" in epage, "dashboard: the hostile text is shown escaped (&lt;)")
    # languages
    check(set(db.TEXT_EN) == set(db.TEXT_KO), "dashboard: en and ko label keys are identical", str(sorted(set(db.TEXT_EN) ^ set(db.TEXT_KO))[:6]))
    check(db.text_problems() == [], "dashboard: text_problems() is empty (placeholders match, no banned word)", str(db.text_problems()[:4]))
    check(all(sorted(re.findall(r"\{(\w+)\}", db.TEXT_EN[k_])) == sorted(re.findall(r"\{(\w+)\}", db.TEXT_KO[k_])) for k_ in db.TEXT_EN), "dashboard: every label has the same placeholders in en and ko")
    check(not [w for w in BANNED if any(w in v for v in db.TEXT_KO.values()) or any(w in v for v in db.TEXT_EN.values())], "dashboard: no banned coined term in any en or ko label")
    rc, kpage = render_page(os.path.join(d, "ko.html"), rj, "ko")
    check(rc == 0 and quiet(db.main, ["--verify", os.path.join(d, "ko.html")]) == 0 and "lang=ko" in kpage, "dashboard: the ko page renders and passes --verify")
    check(not [w for w in BANNED if w in kpage], "dashboard: the ko page has no banned coined term")
    check(re.search(r"[가-힣]", kpage) is None and any(ord(c) > 127 for c in "".join(db.TEXT_KO.values())), "dashboard: ko labels reach the page as numeric references (the page itself stays ASCII)")
    rc, kfake = render_page(os.path.join(d, "kofake.html"), fj, "ko")
    check(rc == 0 and 'data-banner="fake"' in kfake and "STUB / FAKE SESSION - NOT A TT RESULT" in kfake, "dashboard: the ko page of a fake session shows the banner too")
    # inputs
    check(db.main(["--out", os.path.join(d, "x.html"), "--results", os.path.join(d, "absent.json")]) == 3, "dashboard: an unreadable results file exits 3")
    bad = os.path.join(d, "badschema.json")
    w_json(bad, {"schema": "other/1"})
    check(db.main(["--out", os.path.join(d, "x.html"), "--results", bad]) == 3, "dashboard: a results file with another schema exits 3")


# =====================================================================================================================
# 6. reference_numbers.json
# =====================================================================================================================
SRC_RE = re.compile(r"^((?:docs/[A-Za-z0-9_./-]+)|PLAN\.md|README\.md):(\d+)(?:-(\d+))?$")


def walk(obj, path=""):
    if isinstance(obj, dict):
        yield path, obj
        for k, v in obj.items():
            for x in walk(v, "%s/%s" % (path, k)):
                yield x
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            for x in walk(v, "%s[%d]" % (path, i)):
                yield x


def sec_reference_numbers():
    p = os.path.join(REPO, "docs", "phase5", "reference_numbers.json")
    if not os.path.isfile(p):
        skip("reference_numbers.json", "absent")
        return
    raw = open(p, "rb").read()
    ref = json.loads(raw.decode("utf-8"))
    check(all(b < 128 for b in raw), "reference_numbers.json is ASCII")
    check(ref.get("schema") == "ttaw-p5-reference/1", "reference_numbers.json: schema ttaw-p5-reference/1")
    n_shown, bad_src, bad_missing, bad_range, bad_shown = 0, [], [], [], []
    for path, obj in walk(ref):
        if "shown" in obj:
            n_shown += 1
            src = obj.get("source")
            m = SRC_RE.match(src or "")
            if not m:
                bad_src.append("%s: %r" % (path, src))
                continue
            fp = os.path.join(REPO, m.group(1))
            if not os.path.isfile(fp):
                bad_missing.append("%s: %s" % (path, m.group(1)))
                continue
            lines = open(fp, encoding="utf-8", errors="replace").read().splitlines()
            lo, hi = int(m.group(2)), int(m.group(3) or m.group(2))
            if not (1 <= lo <= hi <= len(lines)):
                bad_range.append("%s: %s lines %d" % (path, src, len(lines)))
                continue
            text = "\n".join(lines[lo - 1:hi])
            shown = str(obj["shown"])
            alts = [shown] + [s.strip() for s in re.split(r"\s*(?:/|to)\s*", shown) if s.strip()]
            if shown not in text and not all(a in text for a in alts[1:]):
                bad_shown.append("%s: %r not in %s" % (path, shown, src))
    check(n_shown >= 50, "reference_numbers.json: %d `shown` values to check" % n_shown)
    check(not bad_src, "reference_numbers.json: every number carries a source of the form path:START-END", "\n".join(bad_src[:5]))
    check(not bad_missing, "reference_numbers.json: every cited file exists", "\n".join(bad_missing[:5]))
    check(not bad_range, "reference_numbers.json: every cited line range lies inside its file", "\n".join(bad_range[:5]))
    check(not bad_shown, "reference_numbers.json: the `shown` text occurs in the cited lines", "\n".join(bad_shown[:6]))
    no_src = [path for path, obj in walk(ref) if isinstance(obj, dict) and "value" in obj and not obj.get("source")]
    check(not no_src, "reference_numbers.json: no value without a source", "\n".join(no_src[:5]))
    low = json.dumps(ref["modules"]["centerpoint"]).lower()
    check("post hoc" in low or "post-hoc" in low, "reference_numbers.json: CenterPoint carries the post hoc flag (the relaxed criteria were set after the results were known)")
    lowb = json.dumps(ref["modules"]["bevdet"]).lower()
    check("post-hoc" in lowb or "post hoc" in lowb, "reference_numbers.json: BEVDet carries the post hoc flag (limit 750.105 ms chosen after the data)")
    note = ref.get("note", "").lower()
    check("stale" in note and "yolox mean rate" in note and "bevdet gap-count" in note, "reference_numbers.json: the note names what was left out on purpose (stale numbers)")
    ymetrics = json.dumps(ref["modules"]["yolox"]["metrics"]).lower()
    bmetrics = json.dumps(ref["modules"]["bevdet"]["metrics"]).lower()
    check("mean rate" not in ymetrics and "mean_rate" not in ymetrics, "reference_numbers.json: the YOLOX mean rate over all periods (a start-up burst) is absent")
    check("gaps_over" not in bmetrics and "gap count" not in bmetrics and "gaps over" not in bmetrics, "reference_numbers.json: the BEVDet gap-count columns at 2 Hz are absent")
    check("phase 5" not in json.dumps(ref).lower().replace("phase 5 number", "").replace("phase 5 rehearsal", "").replace("phase 5 only", "") or "NO Phase 5 number" in ref.get("note", ""), "reference_numbers.json: no Phase 5 number is written into it")
    check(ref["legal"].get("no_camera_imagery") is True or ref["legal"].get("no_camera_imagery"), "reference_numbers.json: the legal block says no camera imagery")
    check(all(m in ref["modules"] for m in MODS) and len(ref["boots"]) >= 5, "reference_numbers.json: five modules and the boot references")
    check(subprocess.run([sys.executable, "-B", "-I", os.path.join(HERE, "ttaw_dashboard.py"), "--check-sources"], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0, "ttaw_dashboard.py --check-sources agrees (exit 0)")


# =====================================================================================================================
# 7. docs/phase5/README.md lint
# =====================================================================================================================
README = os.path.join(REPO, "docs", "phase5", "README.md")
PHASE5_PATHS = ["bin/ttaw-rehearsal", "config/ttaw_p5_plan.json", "scripts/tt/ttaw_p5.py", "scripts/tt/ttaw_p5_lib.py", "scripts/tt/ttaw_p5_extract.py",
                "scripts/tt/ttaw_p5_report.py", "scripts/tt/ttaw_dashboard.py", "scripts/tt/ttaw_p5_testkit.py", "scripts/tt/test_ttaw_p5.py",
                "scripts/tt/test_ttaw_p5_report.py", "docs/phase5/README.md", "docs/phase5/reference_numbers.json", "docs/phase5/dashboard-draft.html"]


def readme_commands(text):
    """[(line number, argv list)] of every `bin/ttaw-rehearsal ...` command shown on the page (code spans and fenced lines)."""
    import shlex
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        for m in re.finditer(r"bin/ttaw-rehearsal((?: [^`\n|#;]*)?)", line):
            rest = m.group(1)
            rest = re.sub(r"\[[^\]]*\]", "", rest)
            rest = re.sub(r"<[^>]*>", "x", rest)
            rest = re.sub(r"\([^)]*\)", "", rest) if rest.count("(") == rest.count(")") else rest.split("(")[0]
            rest = re.sub(r"\b(\w[\w-]*)\|(\w[\w-]*)\b", r"\1", rest).replace("\\", " ")
            rest = rest.strip().rstrip(".,:")
            try:
                toks = shlex.split(rest)
            except ValueError:
                continue
            toks = ["planner" if t == "MODULE" else ("w1" if t in ("ID", "NAME") else t) for t in toks]
            out.append((n, toks))
    return out


def sec_readme_lint():
    if not os.path.isfile(README):
        skip("docs/phase5/README.md lint", "docs/phase5/README.md is absent (lane L6 has not delivered it)")
        return
    raw = open(README, "rb").read()
    text = raw.decode("utf-8", "replace")
    check(all(b < 128 for b in raw), "README.md is ASCII", str([i for i, b in enumerate(raw) if b >= 128][:3]))
    check(not [w for w in BANNED if w in text], "README.md has no banned coined term", str([w for w in BANNED if w in text]))
    check(re.search("/ho" + "me/[A-Za-z_]", text) is None, "README.md has no home-directory literal")
    check(any(all(tag in ln for tag in ("VERIFIED", "REPORTED", "INFERENCE", "NOT RUN")) for ln in text.splitlines()), "README.md has the evidence tag line (VERIFIED / REPORTED / INFERENCE / NOT RUN)")
    fp = lib.readiness_fingerprint(PLAN)
    m = re.findall(r"^READINESS_FINGERPRINT: ([0-9a-f]{16})\s*$", text, re.M)
    check(m == [fp], "README.md prints `READINESS_FINGERPRINT: <16 hex>` once and it equals the value computed from config/ttaw_p5_plan.json (%s)" % fp, str(m))
    for seg in PLAN["segments"]:
        check(re.search(r"\b%s\b" % re.escape(seg["name"]), text) is not None, "README.md names the segment %s" % seg["name"])
    for rid in lib.READINESS_IDS:
        check(re.search(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(rid), text) is not None, "README.md names the readiness item %s" % rid)
    # the readiness table equals the plan
    rows = dict((re.match(r"\|\s*([A-Z]\d+b?)\s*\|\s*(MECH|FLAG|INFO|DECISION)\s*\|", ln).groups()) for ln in text.splitlines() if re.match(r"\|\s*([A-Z]\d+b?)\s*\|\s*(MECH|FLAG|INFO|DECISION)\s*\|", ln))
    want = dict((i["id"], i["kind"]) for i in PLAN["readiness"]["items"])
    check(rows == want, "README.md: the readiness table lists every item with the kind of the plan (%d items)" % len(want), str(set(rows.items()) ^ set(want.items())))
    for it in PLAN["readiness"]["items"]:
        if it["kind"] == "DECISION":
            check(it["decider"] and it["decider"].split(";")[0].split(".")[0][:25] in text, "README.md names the decider of %s" % it["id"])
    # commands
    sys.path.insert(0, HERE)
    import ttaw_p5 as p5
    cmds = readme_commands(text)
    check(len(cmds) >= 15, "README.md shows bin/ttaw-rehearsal commands (%d)" % len(cmds))
    bad_verb, bad_flags = [], []
    for n, toks in cmds:
        try:
            glob, rest = p5.split_globals(toks)
        except p5.Exit as exc:
            bad_flags.append("line %d: %s" % (n, exc.message))
            continue
        if not rest or rest[0].startswith("-"):
            continue
        if rest[0] not in p5.VERBS:
            if re.match(r"^[A-Za-z]+$", rest[0]) and rest[0].lower() == rest[0]:
                bad_verb.append("line %d: %s" % (n, " ".join(toks)))
            continue
        parser = p5.verb_parser(rest[0])
        try:
            parser.parse_intermixed_args(rest[1:])
        except SystemExit:
            bad_flags.append("line %d: `%s` does not parse" % (n, " ".join(toks)))
    check(not bad_verb, "README.md: every `bin/ttaw-rehearsal VERB` shown is a verb of the tool", "\n".join(bad_verb[:6]))
    check(not bad_flags, "README.md: the flags of every command shown parse with the verb's own parser", "\n".join(bad_flags[:6]))
    shown = set()
    for _n, toks in cmds:
        try:
            _g, rest = p5.split_globals(toks)
        except p5.Exit:
            continue
        if rest and rest[0] in p5.VERBS:
            shown.add(rest[0])
    check(shown >= {"check", "session-begin", "takedown", "warm", "drive", "run", "session-end", "report", "dashboard", "status"}, "README.md shows the main verbs (check, session-begin, takedown, warm, drive, run, session-end, status, report, dashboard)", str(sorted(set(p5.VERBS) - shown)))
    # exit codes
    for code in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 130, 143):
        check(re.search(r"\|\s*%d\s*\|" % code, text) is not None or re.search(r"(?<![0-9])%d(?![0-9])" % code, text) is not None, "README.md lists exit code %d" % code)
    # results scaffold
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("#") and "TO BE FILLED AFTER THE SESSION" in ln), None)
    check(start is not None, "README.md has a section whose heading contains `TO BE FILLED AFTER THE SESSION`")
    if start is not None:
        level = len(re.match(r"^(#+)", lines[start]).group(1))
        end = len(lines)
        for j in range(start + 1, len(lines)):
            mm = re.match(r"^(#+)\s", lines[j])
            if mm and len(mm.group(1)) <= level:
                end = j
                break
        body = [ln for ln in lines[start + 1:end] if not re.match(r"^#+\s", ln)]
        digits = [ln for ln in body if re.search(r"[0-9]", ln)]
        check(not digits, "README.md: the results section holds no digit outside its headings (nothing is pre-filled)", "\n".join(digits[:4]))
        check(len([ln for ln in lines[start:end] if ln.strip() == "TO BE FILLED AFTER THE SESSION"]) >= 5, "README.md: every results sub-section is marked TO BE FILLED AFTER THE SESSION")
        check(re.search(r"No result exists yet", "\n".join(lines[start:end])) is not None, "README.md: the results section says that no result exists yet")
    # the README must not claim a chip run
    check(re.search(r"\bNOT RUN\b", text) is not None, "README.md says what was NOT RUN")
    check("QB2" in text and "UNVERIFIED" in text.upper(), "README.md labels QB2 as unverified")


# =====================================================================================================================
# 8. git scope and what must not be in the repository
# =====================================================================================================================
def git(*args):
    return subprocess.run(["git", "-C", REPO] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)


def sec_git_scope():
    if shutil_which("git") is None or git("rev-parse", "--is-inside-work-tree").returncode != 0:
        skip("git scope", "not inside a git checkout")
        return
    st = git("status", "--porcelain", "--untracked-files=all", "--ignored")
    entries = [(ln[:2], ln[3:].strip().strip('"')) for ln in st.stdout.splitlines()]
    changed = [p for c, p in entries if c != "!!"]
    ignored = [p for c, p in entries if c == "!!"]
    # the session write-up of the lead (session w2) lives next to the build files
    allowed = set(PHASE5_PATHS) | {"scripts/tt/test_autoware_tt_docs.py", "PLAN.md", "docs/phase5/results.md", "docs/phase5/w2-report.md", "docs/phase5/dashboard-w2.html", "docs/phase5/results-w3.md", "docs/phase5/w3-report.md", "docs/phase5/dashboard-w3.html"}
    if not changed:
        skip("git scope: only the Phase 5 paths changed", "nothing is uncommitted (the lead committed)")
    else:
        extra = [p for p in changed if p not in allowed and not any(a.startswith(p) for a in allowed)]
        check(not extra, "git status lists only the 13 Phase 5 paths, the one allowed edit (scripts/tt/test_autoware_tt_docs.py) and PLAN.md", "\n".join(extra[:12]))
        big = [p for p in changed if os.path.isfile(os.path.join(REPO, p)) and os.path.getsize(os.path.join(REPO, p)) > 1024 * 1024]
        check(not big, "no changed file is larger than 1 MB", str(big))
    tracked_cache = [p for p in git("ls-files").stdout.splitlines() if "__pycache__" in p or p.endswith(".pyc")]
    check(not tracked_cache and not [p for p in changed if "__pycache__" in p or p.endswith(".pyc")], "no __pycache__ or .pyc is tracked or added", str(tracked_cache[:3]))
    stray = [p for p in ignored if "ttaw_p5" in p or "ttaw_dashboard" in p or "test_ttaw" in p]
    check(not stray, "no Phase 5 compiled file was left behind (every run used python3 -B)", str(stray[:4]))
    bad_ext = re.compile(r"\.(onnx|safetensors|engine|plan|pt|pth|bin|db3|bag|mcap|ckpt|npy|npz|log|jpg|jpeg|png|mp4|zip|tar|gz)$", re.I)
    data = [p for p in changed if bad_ext.search(p) and not p.endswith(".png")]
    check(not data, "no data, weights, engine, bag or log file among the changed paths", str(data[:5]))
    hidden = [p for p in ignored if not re.search(r"(^|/)(__pycache__/|\.omc/)|\.pyc$", p)]
    check(not hidden, "no new file is hidden by .gitignore", str(hidden[:5]))
    for p in PHASE5_PATHS:
        check(os.path.isfile(os.path.join(REPO, p)), "Phase 5 file exists: %s" % p)
    for p in ("scripts/tt/ttserve.sh", "scripts/env.sh", "README.md", "PLAN.md"):
        r = git("diff", "--stat", "--", p)
        if p == "PLAN.md":
            continue
        check(r.stdout.strip() == "", "git diff --stat is empty for %s (frozen or untouched)" % p, r.stdout[:200])
    for d_ in ("docs/phase0", "docs/phase1", "docs/phase2", "docs/phase3", "docs/phase4"):
        r = git("diff", "--stat", "--", d_)
        check(r.stdout.strip() == "", "git diff --stat is empty for %s" % d_, r.stdout[:200])
    r = git("diff", "--stat", "--", "scripts/autoware")
    check(r.stdout.strip() == "", "git diff --stat is empty for the frozen scripts/autoware", r.stdout[:300])
    r = git("diff", "--stat", "--", "scripts/tt/autoware_tt.py", "scripts/tt/ttaw_config.py", "scripts/tt/ttaw_cache.py", "scripts/tt/ttaw_backend.py", "config/autoware_tt.ini", "bin/autoware-tt")
    check(r.stdout.strip() == "", "git diff --stat is empty for the Phase 4 tool files (Phase 5 adds no verb to them)", r.stdout[:300])


def shutil_which(name):
    return shutil.which(name)


def sec_python38_and_syntax():
    """Every new Python file compiles with the Python 3.8 grammar (no match statement, no parenthesised context managers) and has no new library call."""
    import ast
    for rel_path in PHASE5_PATHS + ["scripts/tt/test_autoware_tt_docs.py"]:
        if not rel_path.endswith(".py"):
            continue
        path = os.path.join(REPO, rel_path)
        if not os.path.isfile(path):
            continue
        src = open(path, encoding="utf-8").read()
        try:
            ast.parse(src, feature_version=(3, 8))
            ok, why = True, ""
        except SyntaxError as exc:
            ok, why = False, str(exc)
        newer = re.findall(r"\.removeprefix\(|\.removesuffix\(|\bmath\.lcm\b|\bzoneinfo\b|\bint\.bit_count\b|functools\.cache\b", src)
        check(ok and not newer, "%s: Python 3.8 grammar, no 3.9+ library call" % rel_path, why or str(newer))
    sh = subprocess.run(["bash", "-n", os.path.join(REPO, "bin", "ttaw-rehearsal")], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check(sh.returncode == 0, "bash -n bin/ttaw-rehearsal", sh.stderr)
    for rel_path in PHASE5_PATHS:
        if rel_path.endswith((".py", "ttaw-rehearsal")) and os.path.isfile(os.path.join(REPO, rel_path)):
            check(os.access(os.path.join(REPO, rel_path), os.X_OK), "%s is executable" % rel_path)


# =====================================================================================================================
# main
# =====================================================================================================================
SECTIONS = (sec_lib_units, sec_lib_call_allow_list, sec_lib_fake_guard_unit, sec_lib_parsers, sec_extract_db3, sec_extract_files, sec_extract_bev_cp_gpu_access,
            sec_extract_real_past_runs, sec_report_baseline, sec_report_branches, sec_dashboard_page, sec_dashboard_results_and_i18n, sec_reference_numbers,
            sec_readme_lint, sec_python38_and_syntax, sec_git_scope)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    only = None
    if argv and argv[0] == "--list":
        for fn in SECTIONS:
            print(fn.__name__.replace("sec_", ""))
        return 0
    if argv and argv[0] == "--only" and len(argv) > 1:
        only = set(argv[1].split(","))
    elif argv:
        print("usage: test_ttaw_p5_report.py [--only SECTION[,SECTION]] [--list]")
        return 2
    chosen = [fn for fn in SECTIONS if only is None or fn.__name__.replace("sec_", "") in only]
    # the 3-cycle fake run is the slow part: start it in the background while the cheap sections run
    import threading
    needs = [fn for fn in chosen if fn.__name__ in ("sec_report_baseline", "sec_report_branches", "sec_dashboard_results_and_i18n")]
    th = None
    if needs:
        th = threading.Thread(target=run_base_session)
        th.daemon = True
        th.start()
    t0 = time.time()
    for fn in chosen:
        T.section(fn)
    if th is not None:
        th.join()
    print("    (whole suite took %.0f s)" % (time.time() - t0))
    try:
        return T.summary()
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
