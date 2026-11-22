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
        self.assertEqual(len(re.findall(r"[0-9a-f]{16}", r.stdout)), 4)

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

    def test_outside_the_blocks_is_free(self):
        path = self._tampered("\nREVISIONS = 2\n", "\nREVISIONS = 3\n")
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
        for key in ("PIN_AW_IMAGE_ID=", "PIN_TT_IMAGE_ID=", "PIN_PATCH_SHA=", "PIN_LIB_SHA=", "PIN_ONNX_SHA=", "PIN_ENGINE_FP16_MD5=", "PIN_ENGINE_FP32_MD5=", "declare -A PIN_BAG_DB3", "declare -A PIN_BASELINE", "[019:b32]=", "[090:b16_r2]="):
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
