#!/usr/bin/env python3
"""test_phase3c_report.py - tests of phase3c_report.py (the pre-registered criteria of the Phase 3c BEVDet window) and of the plumbing that ties it to phase3c_matrix.sh.

  python3 scripts/autoware/test_phase3c_report.py          (plain unittest, no ROS, no docker, no chip, no GPU; about 10 s)

What it checks (the selftest of the report itself has about 70 synthetic checks; these are the ones that need the file system or the real compare.json schema):
  * the report's own selftest passes; --crit-hash exits 0 and prints both hashes;
  * TAMPER: a copy of the report with one number of the CRIT block changed, and a copy with one formula of the FROZEN LOGIC block changed, exits 3 on --crit-hash and fails its own selftest,
    while a change outside the two blocks (the revision count) changes neither;
  * the pair list: no duplicate, every role of it is one the matrix script produces, the gating pairs are in it;
  * phase3c_matrix.sh: bash -n, --dry-run prints the plan, writes nothing, and never mentions a chip command in --fake-server mode;
  * revision 2 (the corrections after the independent review): --print-crit / --print-files, every file of the measurement chain exists, the committed pins match the working tree file by file (B1), --force is refused,
    the first completed attempt of a run wins in the manifest (M6, run through the real `report` subcommand on a crafted session), the frozen floors equal the real floor comparisons (M1);
  * the REAL compare.json schema (skipped when $TTAW_HOME/logs/phase3c/m/floor_bf16 is absent): the metric reader on the real numbers of the floor comparison, a STAND-IN that sits exactly on the
    floor passes c1..c6, c9, j1..j3, and the as-deployed fp16 engine standing in for the TT lossless pass FAILS c1, c2, c3, c4, c5, c6 (the criteria can fail on real data).
"""
import copy
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "phase3c_report.py")
MATRIX = os.path.join(HERE, "phase3c_matrix.sh")
TTAW_HOME = os.environ.get("TTAW_HOME", os.path.expanduser("~/ttaw-phase0"))
FLOOR_DIR = os.path.join(TTAW_HOME, "logs", "phase3c", "m", "floor_bf16")


def load_report():
    spec = importlib.util.spec_from_file_location("phase3c_report_under_test", REPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, timeout=kw.pop("timeout", 300), **kw)


class TestFrozen(unittest.TestCase):
    def test_selftest_passes(self):
        r = run([sys.executable, "-I", REPORT, "--selftest"])
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-800:])
        self.assertIn("selftest:", r.stdout.strip().splitlines()[-1])

    def test_crit_hash_unchanged(self):
        r = run([sys.executable, "-I", REPORT, "--crit-hash"])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("unchanged", r.stdout)
        self.assertEqual(len(re.findall(r"[0-9a-f]{16}", r.stdout)), 6)      # revision 3: CRIT, FROZEN LOGIC, runtime digest, each with its pre-registered value

    def _tampered(self, old, new):
        with open(REPORT, encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(src.count(old), 1, "the text to tamper with must occur exactly once: %r" % old)
        tmp = tempfile.mkdtemp(prefix="p3c_tamper_")
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "phase3c_report.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src.replace(old, new))
        return path

    def test_tamper_crit_number(self):
        path = self._tampered('"floor_margin": 0.02,', '"floor_margin": 0.03,')
        self.assertEqual(run([sys.executable, "-I", path, "--crit-hash"]).returncode, 3)
        self.assertNotEqual(run([sys.executable, "-I", path, "--selftest"]).returncode, 0)

    def test_tamper_formula(self):
        path = self._tampered('t = {"recall": max(mins[0], F["recall"] - m), "precision": max(mins[1], F["precision"] - m)}', 't = {"recall": max(mins[0], F["recall"] - 2 * m), "precision": max(mins[1], F["precision"] - m)}')
        r = run([sys.executable, "-I", path, "--crit-hash"])
        self.assertEqual(r.returncode, 3, r.stdout)
        self.assertNotEqual(run([sys.executable, "-I", path, "--selftest"]).returncode, 0)

    def test_tamper_gated_cell(self):
        path = self._tampered('GATED_CELLS = ("p019", "p090")', 'GATED_CELLS = ("p019",)')
        self.assertEqual(run([sys.executable, "-I", path, "--crit-hash"]).returncode, 3)

    def test_runtime_override_after_the_frozen_block_is_seen(self):
        """S2-F1 (revision 3): the two block hashes read TEXT, so `CRIT[...] = x` after the END marker leaves them unchanged; the runtime digest of the criteria in force does not."""
        path = self._tampered("# ==== FROZEN LOGIC END\n", '# ==== FROZEN LOGIC END\nCRIT["c4_centre_margin_m"] = 0.5\n')
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        mod = load_report()
        self.assertEqual(mod.crit_block_hash(src), mod.PREREGISTERED_CRIT_SHA16, "the override sits outside the CRIT text")
        self.assertEqual(mod.logic_block_hash(src), mod.PREREGISTERED_LOGIC_SHA16, "the override sits outside the FROZEN LOGIC text")
        r = run([sys.executable, "-I", path, "--crit-hash"])
        self.assertEqual(r.returncode, 3, r.stdout)
        self.assertIn("CHANGED", r.stdout)

    def test_crit_keys_equal_the_comparison_profile(self):
        """S2-F13: CRIT['band_lo'] and CRIT['radius_m'] are printed by the report and select the card-rule key; the real band and radius live in compare_detections.py: they must be the same numbers."""
        spec = importlib.util.spec_from_file_location("cmpdet_under_test", os.path.join(HERE, "compare_detections.py"))
        cd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cd)
        rep_ = load_report()
        self.assertEqual(rep_.CRIT["band_lo"], cd.PROFILES["bevdet"]["crit_lo"])
        self.assertEqual(rep_.CRIT["radius_m"], cd.PROFILES["bevdet"]["primary_dist"])

    def test_outside_the_blocks_is_free(self):
        path = self._tampered("\nREVISIONS = 3\n", "\nREVISIONS = 4\n")
        self.assertEqual(run([sys.executable, "-I", path, "--crit-hash"]).returncode, 0)


class TestPairsAndMatrix(unittest.TestCase):
    def test_pairs(self):
        r = run([sys.executable, "-I", REPORT, "--pairs"])
        self.assertEqual(r.returncode, 0)
        pairs = r.stdout.split()
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertGreaterEqual(len(pairs), 25)
        for need in ("tt_lossless_1:b32:cross", "tt_jpeg_1:b32:cross", "bf16:b32:other", "bf16_j95:b32:other", "ref:b32:other", "bf16:ref:other", "tt_lossless_2:tt_lossless_1:noise"):
            self.assertIn(need, pairs)
        roles = {x for p in pairs for x in p.split(":")[:2]}
        with open(MATRIX, encoding="utf-8") as fh:
            text = fh.read()
        for role in roles:      # every role the report compares is a role the matrix produces (spelled in the script)
            self.assertIn(role, text, "role %s of the pair list does not occur in phase3c_matrix.sh" % role)

    def test_matrix_syntax(self):
        self.assertEqual(run(["bash", "-n", MATRIX]).returncode, 0)

    def _phase3c_listing(self):
        d = os.path.join(TTAW_HOME, "logs", "phase3c")
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def test_dry_run_writes_nothing_and_touches_no_chip_in_rehearsal(self):
        before, frozen_before = self._phase3c_listing(), sorted(os.listdir(os.path.join(TTAW_HOME, "tmp"))) if os.path.isdir(os.path.join(TTAW_HOME, "tmp")) else []
        r = run(["bash", MATRIX, "--dry-run", "--session", "p3c_unit_dry", "all"])
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        self.assertIn("ttserve.sh start bevdet", r.stdout)
        self.assertIn("make_tt_bevdet_param.py", r.stdout)
        self.assertIn("--image-format npy", r.stdout)
        self.assertIn("--image-format jpeg --jpeg-quality 95", r.stdout)
        self.assertIn("deadline rule", r.stdout)
        r2 = run(["bash", MATRIX, "--dry-run", "--fake-server", "reference", "all"])
        self.assertEqual(r2.returncode, 0, r2.stderr[-600:])
        self.assertNotIn("ttserve.sh start", r2.stdout)
        self.assertNotIn("ttserve.sh stop", r2.stdout)
        self.assertIn("REHEARSAL", r2.stdout)
        self.assertEqual(before, self._phase3c_listing(), "--dry-run created something under logs/phase3c")
        after_tmp = sorted(os.listdir(os.path.join(TTAW_HOME, "tmp"))) if os.path.isdir(os.path.join(TTAW_HOME, "tmp")) else []
        self.assertEqual(frozen_before, after_tmp, "--dry-run created a frozen copy")

    def test_print_pins_is_a_valid_pins_file(self):
        r = run(["bash", MATRIX, "--print-pins"])
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        for key in ("PIN_AW_IMAGE_ID=", "PIN_TT_IMAGE_ID=", "PIN_PATCH_SHA=", "PIN_LIB_SHA=", "PIN_ONNX_SHA=", "PIN_ENGINE_FP16_MD5=", "PIN_ENGINE_FP32_MD5=", "declare -A PIN_BAG_DB3", "declare -A PIN_BASELINE=", "declare -A PIN_BASELINE_DB3=", "[019:b32]=", "[090:b16_r2]="):
            self.assertIn(key, r.stdout)
        tmp = tempfile.mkdtemp(prefix="p3c_pins_")
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "pins.sh")
        with open(path, "w") as fh:
            fh.write(r.stdout)
        self.assertEqual(run(["bash", "-n", path]).returncode, 0)
        self.assertTrue(os.path.isfile(os.path.join(HERE, "phase3c_pins.sh")), "the pins file the matrix sources is missing")

    def test_matrix_refuses_unknown_options(self):
        self.assertEqual(run(["bash", MATRIX, "--dry-run", "--cells", "p019_front", "all"]).returncode, 1)
        self.assertEqual(run(["bash", MATRIX, "--no-such-option", "all"]).returncode, 1)

    def test_force_is_gone(self):
        r = run(["bash", MATRIX, "--dry-run", "--force", "all"])
        self.assertEqual(r.returncode, 1)
        self.assertIn("--accept-load", r.stderr)
        self.assertIn("--rerun", r.stderr)

    def test_print_crit_and_files(self):
        r = run([sys.executable, "-I", REPORT, "--print-crit"])
        self.assertEqual(r.returncode, 0)
        kv = dict(line.split("=", 1) for line in r.stdout.splitlines())
        for k, v in (("deadline_idle_p99_ms", "200.0"), ("deadline_cap_ms", "450"), ("deadline_default_ms", "300"), ("lossless_timeout_ms", "3000"), ("lossless_rate", "0.2"), ("jpeg_rate", "1.0"), ("ref_threads", "8")):
            self.assertEqual(kv.get(k), v, k)
        r = run([sys.executable, "-I", REPORT, "--print-files"])
        files = r.stdout.split()
        self.assertEqual(r.returncode, 0)
        root = os.environ.get("TTAW_P3C_REPO") or os.path.abspath(os.path.join(HERE, "..", ".."))      # the matrix runs the tests from its frozen copy and exports the checkout
        for need in ("scripts/autoware/compare_detections.py", "scripts/autoware/make_tt_bevdet_param.py", "scripts/autoware/replay_bevdet.sh", "scripts/autoware/bevdet_trt_guard.py", "scripts/autoware/bevdet_contract_check.py",
                     "scripts/autoware/ref_bevdet_cpu.py", "scripts/autoware/p3_common.sh", "overlay/patches/0004-bevdet-tt-backend.patch", "docs/phase3/bevdet-criteria.md"):
            self.assertIn(need, files)
        for f in files:
            self.assertTrue(os.path.isfile(os.path.join(root, f)), "file of the measurement chain does not exist: " + f)

    def test_contract_check_literal_equals_crit(self):
        """m6: the contract check prints its own copy of the deadline rule's 200 ms (a WARN row, not a gate); it must equal the CRIT number the matrix applies."""
        with open(os.path.join(HERE, "bevdet_contract_check.py"), encoding="utf-8") as fh:
            m = re.search(r"^DEADLINE_IDLE_P99_MS = ([0-9.]+)", fh.read(), re.M)
        self.assertIsNotNone(m)
        self.assertEqual(float(m.group(1)), float(load_report().CRIT["deadline_idle_p99_ms"]))

    def test_file_pins_match_the_working_tree(self):
        """B1: phase3c_pins.sh pins every file of the measurement chain (docs and the pins file itself excepted) by sha256; a file changed after the pins were generated is caught here and by the preflight."""
        root = os.environ.get("TTAW_P3C_REPO") or os.path.abspath(os.path.join(HERE, "..", ".."))      # the matrix runs the tests from its frozen copy and exports the checkout
        r = run(["bash", "-c", 'source "$1"; for k in "${!PIN_FILE_SHA[@]}"; do echo "$k ${PIN_FILE_SHA[$k]}"; done', "x", os.path.join(HERE, "phase3c_pins.sh")])
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        pins = dict(line.split() for line in r.stdout.splitlines())
        files = [f for f in run([sys.executable, "-I", REPORT, "--print-files"]).stdout.split() if not f.startswith("docs/") and f != "scripts/autoware/phase3c_pins.sh"]
        self.assertEqual(sorted(pins), sorted(files), "PIN_FILE_SHA and phase3c_report.py --print-files disagree (regenerate: phase3c_matrix.sh --print-pins > scripts/autoware/phase3c_pins.sh)")
        import hashlib
        for f in files:
            with open(os.path.join(root, f), "rb") as fh:
                self.assertEqual(hashlib.sha256(fh.read()).hexdigest(), pins[f], "%s changed since the pins were generated" % f)

    def test_baseline_db3_pins_are_complete(self):
        """S2-F10 (revision 3): the gated numbers are read from the baselines' replay_bag db3, so the pins file holds a sha256 for each of the 12 (and the preflight compares it)."""
        r = run(["bash", "-c", 'source "$1"; for k in "${!PIN_BASELINE_DB3[@]}"; do echo "$k ${PIN_BASELINE_DB3[$k]}"; done', "x", os.path.join(HERE, "phase3c_pins.sh")])
        pins = dict(line.split() for line in r.stdout.splitlines())
        self.assertEqual(len(pins), 12, pins)
        for k, v in pins.items():
            self.assertRegex(v, r"^[0-9a-f]{64}$", k)

    def test_manifest_first_completed_attempt_wins(self):
        """M6, through the real `report` subcommand: runs.jsonl with an infrastructure failure followed by a success, a later extra attempt, a bad_result and an interrupted run."""
        sess = "p3c_unit_manifest"
        sdir = os.path.join(TTAW_HOME, "logs", "phase3c", sess)
        frozen = os.path.join(TTAW_HOME, "tmp", "frozen_p3c_" + sess)
        for d in (sdir, frozen):
            self.addCleanup(shutil.rmtree, d, True)
            shutil.rmtree(d, True)
        os.makedirs(sdir)
        recs = [("p019.tt_lossless_1", "infra_failed", 1, 1), ("p019.tt_lossless_1", "ok", 2, 0), ("p019.tt_lossless_1", "bad_result", 3, 6), ("p019.tt_jpeg_1", "bad_result", 1, 6), ("p019.tt_jpeg_2", "interrupted", 1, 143)]
        with open(os.path.join(sdir, "runs.jsonl"), "w") as fh:
            for i, st, att, rc in recs:
                cell, role = i.split(".")
                fh.write(json.dumps({"id": i, "cell": cell, "role": role, "kind": "tt", "status": st, "attempt": att, "rc": rc, "dir": "replay/%s__%s" % (cell, role) + (".rerun%d" % att if att == 3 else ""), "reason": "exit code %d" % rc, "t_utc": "2026-11-22T00:00:0%dZ" % att}) + "\n")
        # a UNIQUE --name-prefix: the cleanup of every matrix run removes the containers of its prefix, and a test must never remove those of a window or a rehearsal that is running
        r = run(["bash", MATRIX, "--session", sess, "--resume", "--cells", "p019", "--rerun", "p019.tt_lossless_1", "--name-prefix", "ttaw-p3cunit", "report"], timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        with open(os.path.join(sdir, "manifest.json")) as fh:
            man = json.load(fh)
        by = {x["id"]: x for x in man["runs"]}
        self.assertEqual(by["p019.tt_lossless_1"]["attempt"], 2, "the first COMPLETED attempt is the run (not the last record)")
        self.assertEqual(by["p019.tt_lossless_1"]["status"], "ok")
        self.assertEqual(by["p019.tt_jpeg_1"]["status"], "bad_result")
        self.assertEqual(by["p019.tt_jpeg_2"]["status"], "interrupted")
        disc = {(x["id"], x["attempt"], x["status"]) for x in man["runs_discarded"]}
        self.assertEqual(disc, {("p019.tt_lossless_1", 1, "infra_failed"), ("p019.tt_lossless_1", 3, "bad_result")})
        self.assertTrue(any(d.startswith("[numeric] --rerun p019.tt_lossless_1") for d in man["deviations"]), man["deviations"])
        with open(os.path.join(sdir, "report.md")) as fh:
            md = fh.read()
        self.assertIn("Discarded attempts", md)
        self.assertIn("NOT UNDER PRE-REGISTERED CONDITIONS", md)
        self.assertIn("p019.tt_lossless_1 attempt 3", md)


FAKE_TTSERVE = r'''#!/usr/bin/env bash
# a FAKE ttserve.sh for testing the control flow of the chip window (TTAW_P3C_TTSERVE): it logs every call to $FAKE_LOG and touches NOTHING (no chip, no container, no docker call at all).
# It refuses every model but bevdet and diffusion-planner. Behaviour by environment: FAKE_START_BEVDET_SLEEP / _RC, FAKE_STOP_BEVDET_RC, FAKE_PLANNER_START_SLEEP / _RC.
# Optional (third reading): FAKE_START_CREATE=<name> starts a DUMMY container of that name at `start bevdet` (the server container that the real start creates), FAKE_PLANNER_STOP_DOCKER=<name> stops the DUMMY planner,
# FAKE_PLANNER_STOP_RC / FAKE_PLANNER_STOP_OUT / FAKE_STOP_BEVDET_OUT (a line printed into the stop log, e.g. "  [FAIL] fuser ..."), FAKE_IGNORE_TERM=1 (the start ignores TERM). Only dummy containers named by the test.
echo "$(date +%s.%N) CALL $*" >>"$FAKE_LOG"
sub="${1:-}"; model="${2:-}"
case "$model" in bevdet|diffusion-planner) ;; *) echo "fake ttserve: refuses model '$model'" >&2; exit 9 ;; esac
case "$sub:$model" in
  start:bevdet)
    [ "${FAKE_IGNORE_TERM:-0}" != 1 ] || trap '' TERM
    [ -z "${FAKE_START_CREATE:-}" ] || { source "$FAKE_ENV_SH" >/dev/null 2>&1; docker run -d --name "$FAKE_START_CREATE" ubuntu:22.04 sleep 600 >/dev/null 2>&1; }
    sleep "${FAKE_START_BEVDET_SLEEP:-0}"; exit "${FAKE_START_BEVDET_RC:-0}" ;;
  stop:bevdet) [ -z "${FAKE_STOP_BEVDET_OUT:-}" ] || echo "$FAKE_STOP_BEVDET_OUT"; exit "${FAKE_STOP_BEVDET_RC:-0}" ;;
  stop:diffusion-planner)
    [ -z "${FAKE_PLANNER_STOP_DOCKER:-}" ] || { source "$FAKE_ENV_SH" >/dev/null 2>&1; docker stop -t 1 "$FAKE_PLANNER_STOP_DOCKER" >/dev/null 2>&1; }
    [ -z "${FAKE_PLANNER_STOP_OUT:-}" ] || echo "$FAKE_PLANNER_STOP_OUT"; exit "${FAKE_PLANNER_STOP_RC:-0}" ;;
  start:diffusion-planner) echo "$(date +%s.%N) BEGIN start diffusion-planner" >>"$FAKE_LOG"; sleep "${FAKE_PLANNER_START_SLEEP:-0}"; echo "$(date +%s.%N) END start diffusion-planner" >>"$FAKE_LOG"; exit "${FAKE_PLANNER_START_RC:-0}" ;;
  *) exit 0 ;;
esac
'''


def have_docker():
    try:
        r = subprocess.run(["bash", "-c", 'source "$1" >/dev/null 2>&1; docker --version', "x", os.path.join(HERE, "..", "env.sh")], capture_output=True, text=True, timeout=60)
        return r.returncode == 0 and "odman" not in r.stdout
    except (OSError, subprocess.SubprocessError):
        return False


@unittest.skipUnless(have_docker(), "real Docker is not available")
class TestWindowControlFlow(unittest.TestCase):
    """The chip window's control flow (S1-B1, B2, B3, F4, F7) with a FAKE ttserve.sh and DUMMY containers standing in for the planner server and the bevdet server container (ubuntu:22.04 `sleep`, names without
    the ttaw- prefix): no chip, no TT server, never the owner's containers (the hooks are honoured only together with the fake ttserve.sh). A unique --name-prefix: the cleanup of a matrix run removes the
    containers of its prefix."""
    PFX = "ttaw-p3cfix"
    PLANNER = "p3cfix-dummy-planner"
    SERVER = "p3cfix-dummy-server"
    OTHER = "p3cfix-dummy-other"

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="p3c_flow_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fake = os.path.join(self.tmp, "fake_ttserve.sh")
        with open(self.fake, "w") as fh:
            fh.write(FAKE_TTSERVE)
        os.chmod(self.fake, 0o755)
        self.log = os.path.join(self.tmp, "calls.log")
        open(self.log, "w").close()
        self.sessions = []
        self.addCleanup(self._cleanup)
        self._rm_dummies()

    def _docker(self, *args):
        return subprocess.run(["bash", "-c", 'source "$1" >/dev/null 2>&1; shift; docker "$@"', "x", os.path.join(HERE, "..", "env.sh")] + list(args), capture_output=True, text=True, timeout=120)

    def _rm_dummies(self):
        for n in (self.PLANNER, self.SERVER, self.OTHER, self.PFX + "-replay"):
            self._docker("rm", "-f", n)

    def _dummy(self, name):
        r = self._docker("run", "-d", "--name", name, "ubuntu:22.04", "sleep", "600")
        self.assertEqual(r.returncode, 0, r.stderr[-300:])

    def _cleanup(self):
        self._rm_dummies()
        for sess in self.sessions:
            shutil.rmtree(os.path.join(TTAW_HOME, "logs", "phase3c", sess), True)
            shutil.rmtree(os.path.join(TTAW_HOME, "tmp", "frozen_p3c_" + sess), True)

    def calls(self):
        with open(self.log) as fh:
            return fh.read()

    def env(self, **kw):
        e = dict(os.environ, TTAW_P3C_TTSERVE=self.fake, TTAW_P3C_PLANNER_CTR=self.PLANNER, TTAW_P3C_SERVER_CTR=self.SERVER, FAKE_LOG=self.log, FAKE_ENV_SH=os.path.join(HERE, "..", "env.sh"))
        e.pop("TTAW_P3C_VIZ_CTR", None)      # hermetic: a variable of the caller's shell must not change a test (a matrix `preflight` inside a test would run these tests again)
        e.pop("TTAW_P3C_HOLDER_RE", None)
        e.update({k: str(v) for k, v in kw.items()})
        return e

    def matrix_args(self, sess, *extra):
        self.sessions.append(sess)
        return ["bash", MATRIX, "--session", sess, "--name-prefix", self.PFX, "--no-preflight", "--no-ref", "--load-wait", "0", "--accept-load", "--allow-other-stacks", "--cells", "p019", "--stop-dp-server", "--restart-dp-server", *extra, "replay"]

    def session_log(self, sess):
        try:
            with open(os.path.join(TTAW_HOME, "logs", "phase3c", sess, "orchestrator.log")) as fh:
                return fh.read()
        except OSError:
            return ""

    def wait_for(self, text, timeout=120):
        import time
        t0 = time.time()
        while time.time() - t0 < timeout:
            if text in self.calls():
                return True
            time.sleep(0.2)
        return False

    def test_restart_without_stop_is_refused(self):
        """S1-B2: --restart-dp-server alone would restart nothing and say nothing (the Phase 3b defect): refused at parse time."""
        r = run(["bash", MATRIX, "--dry-run", "--restart-dp-server", "all"])
        self.assertEqual(r.returncode, 1)
        self.assertIn("--stop-dp-server", r.stderr)

    def test_failed_stop_keeps_the_planner_down_and_says_so(self):
        """S1-B3: `ttserve.sh stop bevdet` fails and the server container still exists: the chip may be held, so the planner is NOT restarted, the exit code is 8 and the log says what to do."""
        self._dummy(self.PLANNER)
        sess = "p3c_unit_stopfail"
        r = run(self.matrix_args(sess), env=self.env(FAKE_START_BEVDET_RC=4, FAKE_STOP_BEVDET_RC=1, FAKE_START_CREATE=self.SERVER), timeout=300)
        self.assertEqual(r.returncode, 8, r.stderr[-1500:])
        c = self.calls()
        self.assertIn("CALL stop diffusion-planner", c)
        self.assertGreaterEqual(c.count("CALL stop bevdet"), 2, "a failed stop is tried once more")
        self.assertNotIn("CALL start diffusion-planner", c, "the planner must not be restarted while the bevdet server may hold the chip")
        log = self.session_log(sess)
        self.assertIn("THE CHIP MAY STILL BE HELD", log)
        self.assertIn("NOT restarted", log)

    def test_stop_that_fails_cosmetically_with_the_server_gone_still_restarts_the_planner(self):
        """S1-B3, the other side: ttserve.sh stop exits 1 on a post-stop check but the container is gone: the chip is released, the planner comes back."""
        self._dummy(self.PLANNER)
        sess = "p3c_unit_stopcosmetic"
        run(self.matrix_args(sess), env=self.env(FAKE_START_BEVDET_RC=4, FAKE_STOP_BEVDET_RC=1), timeout=300)
        c = self.calls()
        self.assertIn("CALL start diffusion-planner", c)
        self.assertIn("END start diffusion-planner", c)

    def test_second_interrupt_does_not_abandon_the_planner_restart(self):
        """S1-B1: INT while the bevdet server boots, then a SECOND INT while the planner restarts: the restart runs to its end (it used to be killed with the process group, leaving the planner down)."""
        import signal
        self._dummy(self.PLANNER)
        sess = "p3c_unit_twoints"
        proc = subprocess.Popen(self.matrix_args(sess), env=self.env(FAKE_START_BEVDET_SLEEP=120, FAKE_PLANNER_START_SLEEP=8), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            self.assertTrue(self.wait_for("CALL start bevdet"), "the bevdet start was never called\n" + self.session_log(sess)[-800:])
            os.killpg(proc.pid, signal.SIGINT)
            self.assertTrue(self.wait_for("BEGIN start diffusion-planner"), "the planner restart never began\n" + self.session_log(sess)[-800:])
            os.killpg(proc.pid, signal.SIGINT)
            rc = proc.wait(timeout=120)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        c = self.calls()
        self.assertIn("CALL stop bevdet", c)
        self.assertIn("END start diffusion-planner", c, "the second interrupt abandoned the planner restart")
        self.assertEqual(rc, 130)
        self.assertIn("signal ignored", self.session_log(sess))

    def test_planner_that_was_down_is_reported_not_started(self):
        """S1-B2: --stop-dp-server with a planner container that is not running: a loud WARNING, no stop, and no restart of something this session never stopped."""
        sess = "p3c_unit_plannerdown"
        run(self.matrix_args(sess), env=self.env(FAKE_START_BEVDET_RC=4), timeout=300)
        c = self.calls()
        self.assertNotIn("diffusion-planner", c)
        self.assertIn("WARNING: --stop-dp-server: the planner server container is NOT running", self.session_log(sess))

    def test_a_replay_container_in_the_way_stops_before_anything_is_touched(self):
        """S1-F4: replay_bevdet.sh refuses while a replay container exists (a stale one of this prefix here): the window must not open, the planner must not be stopped."""
        self._dummy(self.PLANNER)
        r = self._docker("run", "-d", "--name", self.PFX + "-replay", "ubuntu:22.04", "sleep", "600")
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        sess = "p3c_unit_replayblock"
        r = run(self.matrix_args(sess), env=self.env(), timeout=300)
        self.assertEqual(r.returncode, 4, r.stderr[-1500:])
        self.assertEqual(self.calls().strip(), "", "nothing may be called on ttserve.sh")
        self.assertIn("would refuse every run", self.session_log(sess))

    def test_a_server_that_exists_already_is_refused_and_never_stopped(self):
        """R3-2: a bevdet server container that exists before the window is not this session's: the window is refused BEFORE the planner is stopped and `ttserve.sh stop bevdet` is never called for it."""
        self._dummy(self.PLANNER)
        self._dummy(self.SERVER)
        sess = "p3c_unit_serverexists"
        r = run(self.matrix_args(sess), env=self.env(FAKE_START_BEVDET_RC=4), timeout=300)
        self.assertEqual(r.returncode, 4, r.stderr[-1500:])
        self.assertEqual(self.calls().strip(), "", "nothing may be called on ttserve.sh (no stop of the planner, no stop of the existing server)")
        self.assertIn("GATE: a bevdet server container", self.session_log(sess))

    def test_another_chip_holder_is_not_explained_away_as_the_planner(self):
        """R3-4: a running TT holder other than the planner (another lane's server, a leftover) refuses the window before the planner is stopped."""
        self._dummy(self.PLANNER)
        self._dummy(self.OTHER)
        sess = "p3c_unit_otherholder"
        r = run(self.matrix_args(sess), env=self.env(TTAW_P3C_HOLDER_RE="^" + self.OTHER + "$"), timeout=300)
        self.assertEqual(r.returncode, 4, r.stderr[-1500:])
        self.assertEqual(self.calls().strip(), "")
        self.assertIn("another container holds or may hold the chip: " + self.OTHER, self.session_log(sess))

    def test_a_failed_planner_restart_is_reported_last(self):
        """R3-3: the planner restart fails: the LAST lines of the log say what the owner has to do (here the window failed first, so its exit code 4 is kept; the exit code 9 for a window that otherwise went well
        needs the whole window with stubs and was checked in the fix pass's scratch run)."""
        self._dummy(self.PLANNER)
        sess = "p3c_unit_pstartfail"
        r = run(self.matrix_args(sess), env=self.env(FAKE_START_BEVDET_RC=4, FAKE_PLANNER_START_RC=1), timeout=300)
        self.assertEqual(r.returncode, 4, r.stderr[-1500:])
        lines = [l for l in self.session_log(sess).splitlines() if l.strip()]
        self.assertIn("OWNER ACTION NEEDED: the Diffusion Planner server was NOT restored", "\n".join(lines[-3:]))

    def test_a_cosmetic_planner_stop_failure_does_not_lose_the_window(self):
        """R3-5: `ttserve.sh stop diffusion-planner` exits 1 but the planner container is stopped and no fuser / flock check failed: the window goes on (the bevdet start is called)."""
        self._dummy(self.PLANNER)
        sess = "p3c_unit_pstopcosmetic"
        run(self.matrix_args(sess), env=self.env(FAKE_PLANNER_STOP_RC=1, FAKE_PLANNER_STOP_DOCKER=self.PLANNER, FAKE_START_BEVDET_RC=4), timeout=300)
        c = self.calls()
        self.assertIn("CALL start bevdet", c)
        self.assertIn("END start diffusion-planner", c)
        self.assertIn("the window goes on", self.session_log(sess))

    def test_a_planner_stop_that_leaves_the_chip_in_use_refuses_the_window(self):
        """R3-5, the other side: the stop log says fuser / flock FAILED: the window is not opened and the planner is restarted."""
        self._dummy(self.PLANNER)
        sess = "p3c_unit_pstopfuser"
        r = run(self.matrix_args(sess), env=self.env(FAKE_PLANNER_STOP_RC=1, FAKE_PLANNER_STOP_DOCKER=self.PLANNER, FAKE_PLANNER_STOP_OUT="  [FAIL] fuser        in use: x"), timeout=300)
        self.assertEqual(r.returncode, 4, r.stderr[-1500:])
        c = self.calls()
        self.assertNotIn("CALL start bevdet", c)
        self.assertIn("END start diffusion-planner", c)

    def test_closing_the_console_does_not_abandon_the_chip_release(self):
        """R3-1 (the blocker of the third reading): the console reader goes away (`... 2>&1 | tee` and the tee dies): the first write to stderr in the cleanup used to kill the script with SIGPIPE, so the
        bevdet server was never stopped and the planner never restarted. Now the stop and the planner start run (exit 130)."""
        import signal
        self._dummy(self.PLANNER)
        sess = "p3c_unit_pipeclosed"
        proc = subprocess.Popen(self.matrix_args(sess), env=self.env(FAKE_START_BEVDET_SLEEP=120, FAKE_START_CREATE=self.SERVER), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            self.assertTrue(self.wait_for("CALL start bevdet"), "the bevdet start was never called\n" + self.session_log(sess)[-800:])
            proc.stdout.close()          # the reader is gone
            import time
            time.sleep(1)
            os.killpg(proc.pid, signal.SIGINT)
            rc = proc.wait(timeout=120)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        c = self.calls()
        self.assertEqual(rc, 130, "the script must end by its own exit, not by SIGPIPE (-13)")
        self.assertIn("CALL stop bevdet", c)
        self.assertIn("END start diffusion-planner", c, "the planner server was not restarted after the console went away")

    def test_a_child_that_ignores_term_does_not_hold_the_chip_release_back(self):
        """R3-8: the running child (here the waiting `ttserve.sh start`) ignores TERM: after 10 s it is killed (it is a client, never a TT holder) and the release goes on."""
        import signal
        import time
        self._dummy(self.PLANNER)
        sess = "p3c_unit_stubborn"
        proc = subprocess.Popen(self.matrix_args(sess), env=self.env(FAKE_START_BEVDET_SLEEP=90, FAKE_IGNORE_TERM=1, FAKE_START_CREATE=self.SERVER), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            self.assertTrue(self.wait_for("CALL start bevdet"), "the bevdet start was never called\n" + self.session_log(sess)[-800:])
            time.sleep(1)
            t0 = time.time()
            os.killpg(proc.pid, signal.SIGINT)
            rc = proc.wait(timeout=120)
            took = time.time() - t0
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        self.assertEqual(rc, 130)
        self.assertLess(took, 60, "the cleanup waited for the stubborn child (the fake sleeps 90 s)")
        self.assertIn("ignored TERM for 10 s: KILL", self.session_log(sess))
        self.assertIn("END start diffusion-planner", self.calls())

    def test_stop_viz_in_a_rehearsal_needs_a_dummy_viz_container(self):
        """R3-14: with a fake ttserve.sh, --stop-viz without TTAW_P3C_VIZ_CTR would `docker stop` the owner's REAL RViz container: refused at parse time (nothing is created)."""
        sess = "p3c_unit_vizrefuse"
        self.sessions.append(sess)      # (removed with the others at the end; a stale one of an earlier run is removed first)
        shutil.rmtree(os.path.join(TTAW_HOME, "logs", "phase3c", sess), True)
        r = run(["bash", MATRIX, "--session", sess, "--stop-viz", "--stop-dp-server", "--restart-dp-server", "--dry-run", "all"], env=self.env())      # (--dry-run: even a failed refusal would start nothing)
        self.assertEqual(r.returncode, 1)
        self.assertIn("TTAW_P3C_VIZ_CTR", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(TTAW_HOME, "logs", "phase3c", sess)), "refused at parse time: no session directory is made")

    def test_another_ttaw_aw_stack_stops_the_window_like_replay_bevdet_does(self):
        """R3-9: replay_bevdet.sh refuses every run while another ttaw-aw-* stack runs; the window must not open (planner stopped, server booted) to find out. Needs a running ttaw-aw-* container (the owner's RViz on
        this machine); it creates none."""
        names = self._docker("ps", "--format", "{{.Names}}").stdout.split()
        if not any(n.startswith("ttaw-aw-") for n in names):
            self.skipTest("no ttaw-aw-* container is running")
        self._dummy(self.PLANNER)
        sess = "p3c_unit_otherstack"
        self.sessions.append(sess)
        args = [a for a in self.matrix_args(sess) if a != "--allow-other-stacks"]
        r = run(args, env=self.env(), timeout=300)
        self.assertEqual(r.returncode, 4, r.stderr[-1500:])
        self.assertEqual(self.calls().strip(), "")
        self.assertIn("would refuse every run", self.session_log(sess))

    def test_failed_reference_stops_before_the_window(self):
        """S1-F7: a CPU reference that cannot be produced (two attempts) stops the stage with exit 6; the window is not opened and ttserve.sh is not called."""
        self._dummy(self.PLANNER)
        sess = "p3c_unit_reffail"
        bags = os.path.join(self.tmp, "no_bags")
        args = ["bash", MATRIX, "--session", sess, "--name-prefix", self.PFX, "--no-preflight", "--load-wait", "0", "--accept-load", "--allow-other-stacks", "--cells", "p019", "--stop-dp-server", "--restart-dp-server", "--bags-dir", bags, "replay"]
        self.sessions.append(sess)
        r = run(args, env=self.env(), timeout=600)
        self.assertEqual(r.returncode, 6, r.stderr[-1500:])
        self.assertEqual(self.calls().strip(), "")
        log = self.session_log(sess)
        self.assertIn("NOT opened without its floors", log)
        self.assertEqual(log.count("(attempt "), 2, "one retry of the failed reference")


@unittest.skipUnless(os.path.isfile(os.path.join(FLOOR_DIR, "p019", "compare.json")) and os.path.isfile(os.path.join(FLOOR_DIR, "p090", "compare.json")), "the real floor comparison is not on this machine")
class TestRealSchema(unittest.TestCase):
    """compare.json of compare_detections.py --profile bevdet on the real runs (b32, ref, ref_j95, bf16, bf16_j95, b16 of both bags): the schema the report reads."""

    @classmethod
    def setUpClass(cls):
        cls.R = load_report()
        cls.cmp = {}
        for s in ("019", "090"):
            with open(os.path.join(FLOOR_DIR, "p%s" % s, "compare.json")) as fh:
                cls.cmp[s] = json.load(fh)

    def standin(self, seq, lossless_from, jpeg_from):
        """A compare.json in which the TT roles are copies of real comparisons: tt_lossless_1 vs b32 := lossless_from vs b32, tt_lossless_1 vs ref := lossless_from vs ref, tt_jpeg_1 vs b32 := jpeg_from vs b32."""
        c = copy.deepcopy(self.cmp[seq])
        add = []
        for (new_b, old_b, a) in (("tt_lossless_1", lossless_from, "b32"), ("tt_lossless_1", lossless_from, "ref"), ("tt_jpeg_1", jpeg_from, "b32")):
            src = self.R.get_pair(c, old_b, a)
            if src is None:      # e.g. b16 vs ref does not exist as b16 as the B side: the stand-in for the reference pair is the fp16 engine's own comparison
                src = self.R.get_pair(c, "b16", "b32")
            d = copy.deepcopy(src)
            d["b"], d["name"] = new_b, "%s vs %s" % (new_b, a)
            d["a"] = a
            add.append(d)
        c["comparisons"] += add
        return c

    def cell(self, seq, comp):
        return self.R.evaluate_cell("p" + seq, {}, comp, tempfile.gettempdir())

    def test_frozen_floors_are_the_real_floors(self):
        """M1: FROZEN_FLOORS are the numbers of the real TT-blind floor comparisons (the metric reader applied to compare.json of $TTAW_HOME/logs/phase3c/m/floor_bf16), to the 6 decimals they carry."""
        keys = ("recall", "precision", "score_p95", "centre_p95", "yaw_deg_p95", "size_rel_p95", "class_agreement")
        for seq in ("019", "090"):
            for kind, (b, a) in (("L", ("bf16", "b32")), ("J", ("bf16_j95", "b32")), ("N", ("bf16", "ref"))):
                m = self.R.metrics(self.R.get_pair(self.cmp[seq], b, a))
                for k in keys:
                    self.assertAlmostEqual(self.R.FROZEN_FLOORS["p" + seq][kind][k], m[k], places=5, msg="p%s %s %s" % (seq, kind, k))
                self.assertEqual(self.R.floor_drift(self.R.FROZEN_FLOORS["p" + seq][kind], m), [], "the frozen floor drifts from its own source")

    def test_metric_reader_on_real_numbers(self):
        m = self.R.metrics(self.R.get_pair(self.cmp["019"], "bf16", "b32"))
        self.assertAlmostEqual(m["recall"], 0.9693, places=3)
        self.assertAlmostEqual(m["precision"], 0.9697, places=3)
        self.assertEqual(m["n_a"], 3125)
        self.assertTrue(m["format_identical"])
        self.assertEqual(m["frames_paired"], 15)
        self.assertTrue(m["complete"])
        self.assertIsNotNone(m["yaw_deg_p95"])
        self.assertIsNotNone(m["size_rel_p95"])
        f = self.R.metrics(self.R.get_pair(self.cmp["090"], "b16", "b32"))
        self.assertAlmostEqual(f["recall"], 0.1534, places=3)       # the as-deployed fp16 engine against the fp32 engine: the defect the criteria are built to stay away from

    def test_standin_on_the_floor_passes(self):
        for seq in ("019", "090"):
            res = self.cell(seq, self.standin(seq, "bf16", "bf16_j95"))
            for k in ("c1", "c2", "c3", "c4", "c5", "c6", "c9", "j1", "j2", "j3"):
                self.assertEqual(res["criteria"][k]["status"], "PASS", "%s %s: %s" % (seq, k, res["criteria"][k]))
            self.assertEqual(res["criteria"]["c0"]["status"], "PASS", res["criteria"]["c0"])

    def test_the_fp16_engine_as_tt_fails(self):
        for seq in ("019", "090"):
            res = self.cell(seq, self.standin(seq, "b16", "b16"))
            for k in ("c1", "c2", "c3", "c4", "c5", "c6", "j1", "j2"):
                self.assertEqual(res["criteria"][k]["status"], "FAIL", "%s %s: %s" % (seq, k, res["criteria"][k]))
            self.assertEqual(self.R.cell_verdict(res), "FAIL")

    def test_jpeg_without_the_chip_is_not_free(self):
        """The fp32 reference on JPEG q95 pixels stands in for a TT JPEG pass: it is WORSE than the bf16 proxy floor on 090 minus the margin only if the transport effect exceeds it (it does not: j1 passes)."""
        for seq in ("019", "090"):
            res = self.cell(seq, self.standin(seq, "bf16", "ref_j95"))
            self.assertEqual(res["criteria"]["j1"]["status"], "PASS", res["criteria"]["j1"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
