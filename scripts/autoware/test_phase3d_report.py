#!/usr/bin/env python3
"""test_phase3d_report.py - tests of phase3d_report.py (the pre-registered criteria of the Phase 3d BEVFormer measurement session) and of the plumbing that ties it to the baselines.

  python3 scripts/autoware/test_phase3d_report.py          (plain unittest, no ROS, no docker, no chip, no GPU; about 2 minutes)

What it checks (the report's own selftest holds about 125 synthetic checks, among them a value exactly on every threshold, NaN in every statistic and in the input parity, and a GPU device in a stock-timing run; these are the ones that need the file system, the real compare.json schema or a changed copy of the tool):
  * the report's own selftest passes; --crit-hash exits 0 and prints the three fingerprints with their pre-registered values and the ones of the criteria document;
  * TAMPER: a copy of the report with one number of the CRIT block changed, one threshold formula, one frozen floor, one baseline pin, the gated cells or the headline wording changed exits 3 on --crit-hash, fails its
    own selftest and REFUSES to print a verdict (exit 3, no report written), while a change outside the two blocks changes neither fingerprint; a criteria document that states other fingerprints refuses too;
  * a pinned baseline file that is missing or differs refuses (exit 4);
  * MUTATION: a deliberately wrong threshold, sign, limit or rule in a copy of the frozen block (33 of them: also an exclusive >= or <=, a NaN dropped by max() or sorted(), criterion d skipping the stock-timing
    runs) makes the behavioural checks of the selftest fail (the fingerprint check is switched off for these runs, so that it is the criteria's own tests that catch the mutation);
  * the REAL compare.json schema (skipped when $TTAW_HOME/logs/phase3d/floors_front is absent): the frozen floors equal what the reader computes from the real comparisons (no drift), R and the fp16 engine standing in for
    a TT lossless pass PASS every criterion, R on JPEG q95 / q90 pixels, the stock timing and a run that lost a set FAIL some (the criteria can fail on real data), the speed code reproduces the TensorRT callback
    numbers of docs/phase3/bevformer-floors.md section 5;
  * the baseline pins match the real files; the compare plan; the command-line flow on a synthetic session; the vocabulary of the files.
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
REPO = os.environ.get("TTAW_P3D_REPO") or os.path.abspath(os.path.join(HERE, "..", ".."))      # the matrix runs the preflight from a frozen copy of scripts/ and exports TTAW_P3D_REPO (the checkout, where docs/ is)
REPORT = os.path.join(HERE, "phase3d_report.py")
DOC = os.path.join(REPO, "docs", "phase3", "bevformer-criteria.md")
TTAW_HOME = os.environ.get("TTAW_HOME", os.path.expanduser("~/ttaw-phase0"))
LOGS = os.path.join(TTAW_HOME, "logs", "phase3d")
FLOORS_COMPARE = os.path.join(LOGS, "floors_front", "compare")


def load_report(path=REPORT, name="phase3d_report_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run(args, **kw):
    env = dict(os.environ)
    env.update(kw.pop("env", {}) or {})
    return subprocess.run(args, capture_output=True, text=True, timeout=kw.pop("timeout", 600), env=env, **kw)


def source():
    with open(REPORT, encoding="utf-8") as fh:
        return fh.read()


def write_copy(src, directory, name="phase3d_report.py"):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    return path


class TestFrozen(unittest.TestCase):
    def test_selftest_passes(self):
        r = run([sys.executable, "-I", REPORT, "--selftest"])
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-800:])
        self.assertIn("0 failed", r.stdout.strip().splitlines()[-1])

    def test_crit_hash_unchanged(self):
        r = run([sys.executable, "-I", REPORT, "--crit-hash"])
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("unchanged", r.stdout)
        self.assertEqual(len(re.findall(r"\b[0-9a-f]{16}\b", r.stdout)), 9)      # CRIT, FROZEN LOGIC, runtime digest, each now / pre-registered / in the document

    def test_the_document_states_the_fingerprints_of_the_tool(self):
        mod = load_report()
        with open(DOC, encoding="utf-8") as fh:
            doc = mod.documented_fingerprints(fh.read())
        ch, lh = mod.own_hashes()
        self.assertEqual(doc, {"crit": ch, "logic": lh, "runtime": mod.runtime_digest()})
        self.assertEqual(doc, {"crit": mod.PREREGISTERED_CRIT_SHA16, "logic": mod.PREREGISTERED_LOGIC_SHA16, "runtime": mod.PREREGISTERED_RUNTIME_SHA16})

    def _tampered(self, old, new):
        src = source()
        self.assertEqual(src.count(old), 1, "the text to tamper with must occur exactly once: %r" % old)
        tmp = tempfile.mkdtemp(prefix="p3d_tamper_")
        self.addCleanup(shutil.rmtree, tmp, True)
        return write_copy(src.replace(old, new), tmp)

    def _expect_refusal(self, path):
        env = {"TTAW_P3D_REPO": REPO}
        self.assertEqual(run([sys.executable, "-I", path, "--crit-hash"], env=env).returncode, 3)
        self.assertNotEqual(run([sys.executable, "-I", path, "--selftest"], env=env).returncode, 0)
        out = tempfile.mkdtemp(prefix="p3d_refused_")
        self.addCleanup(shutil.rmtree, out, True)
        sess = os.path.join(out, "session")
        os.makedirs(sess)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump({"runs": []}, fh)
        r = run([sys.executable, "-I", path, "--session", sess, "--out", os.path.join(out, "o"), "--logs-root", LOGS], env=env)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("REFUSED", r.stderr)
        self.assertNotIn("Exit condition", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(out, "o", "report.md")), "a refused run must write no report")

    def test_tamper_crit_number(self):
        self._expect_refusal(self._tampered('"margin_factor": 2.0,', '"margin_factor": 3.0,'))

    def test_tamper_formula(self):
        self._expect_refusal(self._tampered('"recall": 1.0 - max(M * (1.0 - F["recall"]), Lr)', '"recall": 1.0 - max(M * (1.0 - F["recall"]), 0.0)'))

    def test_tamper_sign(self):
        self._expect_refusal(self._tampered('put(name, "PASS" if v is not None and v >= t else "FAIL", v, ">= %s" % fnum(t)', 'put(name, "PASS" if v is not None and v <= t else "FAIL", v, ">= %s" % fnum(t)'))

    def test_tamper_gated_cell(self):
        self._expect_refusal(self._tampered('GATED_CELLS = ("p019", "p090")', 'GATED_CELLS = ("p019",)'))

    def test_tamper_frozen_floor(self):
        self._expect_refusal(self._tampered('"recall": 0.99884,', '"recall": 0.95884,'))

    def test_tamper_baseline_pin(self):
        mod = load_report()
        key = sorted(mod.BASELINE_PINS)[0]
        self._expect_refusal(self._tampered('"%s": "%s",' % (key, mod.BASELINE_PINS[key]), '"%s": "%s",' % (key, "0" * 64)))

    def test_tamper_headline(self):
        self._expect_refusal(self._tampered("see section 8 of docs/phase3/bevformer-criteria.md for what that does not mean", "see the document"))

    def test_runtime_override_after_the_frozen_block_is_seen(self):
        """The two block hashes read TEXT, so `CRIT[...] = x` after the END marker leaves them unchanged; the runtime digest of the criteria in force does not."""
        path = self._tampered("# ==== FROZEN LOGIC END\n", '# ==== FROZEN LOGIC END\nCRIT["margin_factor"] = 9.0\n')
        mod = load_report()
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        self.assertEqual(mod.crit_block_hash(src), mod.PREREGISTERED_CRIT_SHA16, "the override sits outside the CRIT text")
        self.assertEqual(mod.logic_block_hash(src), mod.PREREGISTERED_LOGIC_SHA16, "the override sits outside the FROZEN LOGIC text")
        r = run([sys.executable, "-I", path, "--crit-hash"], env={"TTAW_P3D_REPO": REPO})
        self.assertEqual(r.returncode, 3, r.stdout)
        self.assertIn("CHANGED", r.stdout)

    def test_outside_the_blocks_is_free(self):
        path = self._tampered("\nREVISIONS = 1\n", "\nREVISIONS = 2\n")
        self.assertEqual(run([sys.executable, "-I", path, "--crit-hash"], env={"TTAW_P3D_REPO": REPO}).returncode, 0)

    def test_a_document_that_states_other_fingerprints_refuses(self):
        tmp = tempfile.mkdtemp(prefix="p3d_doc_")
        self.addCleanup(shutil.rmtree, tmp, True)
        os.makedirs(os.path.join(tmp, "docs", "phase3"))
        with open(DOC, encoding="utf-8") as fh:
            doc = fh.read()
        mod = load_report()
        ch, _lh = mod.own_hashes()
        self.assertIn("CRIT fingerprint: `%s`" % ch, doc)
        with open(os.path.join(tmp, "docs", "phase3", "bevformer-criteria.md"), "w", encoding="utf-8") as fh:
            fh.write(doc.replace("CRIT fingerprint: `%s`" % ch, "CRIT fingerprint: `%s`" % ("f" * 16)))
        r = run([sys.executable, "-I", REPORT, "--crit-hash"], env={"TTAW_P3D_REPO": tmp})
        self.assertEqual(r.returncode, 3, r.stdout)
        self.assertIn("criteria document", r.stdout)
        r2 = run([sys.executable, "-I", REPORT, "--crit-hash"], env={"TTAW_P3D_REPO": tempfile.gettempdir() + "/p3d_no_such_repo"})
        self.assertEqual(r2.returncode, 3, "a missing criteria document refuses too")

    def test_crit_keys_equal_the_comparison_profile(self):
        """CRIT['band_lo'] and CRIT['radius_m'] select the card-rule key and are printed by the report; the real band and radius live in compare_bevformer.py: they must be the same numbers."""
        sys.path.insert(0, HERE)
        import compare_bevformer as cb
        import compare_detections as cd
        mod = load_report()
        self.assertEqual(mod.CRIT["band_lo"], cb.PROFILE["crit_lo"])
        self.assertEqual(mod.CRIT["radius_m"], cb.PROFILE["primary_dist"])
        for q in (0.5, 0.95, 0.99):
            for v in ([1, 2, 3], list(range(14)), [5.0], [3.0, 1.0, 2.0, 9.0, 4.0]):
                self.assertEqual(mod.pct(v, q), cd.pct(v, q))

    def test_nan_is_never_dropped_silently(self):
        """Review findings: max() and sorted() drop or misplace a NaN. pct, the size statistic of metrics() and rel() of the input parity must keep it visible (a NaN is a FAIL downstream, never a value)."""
        import math
        mod = load_report()
        nan = float("nan")
        self.assertTrue(math.isnan(mod.pct([1.0, nan, 3.0, 2.0, 5.0], 0.5)))
        self.assertTrue(math.isnan(mod.pct([500.07] * 12 + [nan, 500.07], 0.99)))
        self.assertEqual(mod.pct([1.0, 3.0, 2.0], 0.5), 2.0)
        self.assertEqual(mod.rel(nan, 1.0), float("inf"))
        self.assertEqual(mod.rel(2.0, 2.0), 0.0)
        for dim in ("length_rel", "width_rel", "height_rel"):      # max() skips a NaN that is not the first element: each position must be seen
            c = mod._comp("tt_lossless_1", "b32", dict(mod.GOOD_TT))
            c["errors_matched_pairs_ge0.2"][dim]["p95"] = nan
            m = mod.metrics(c)
            self.assertTrue(math.isnan(m["size_p95"]), dim)
            self.assertEqual(mod.numeric_criteria(m, mod.thresholds("p019"))["c6"]["status"], "FAIL", dim)

    def test_print_files_exist(self):
        r = run([sys.executable, "-I", REPORT, "--print-files"])
        self.assertEqual(r.returncode, 0)
        for f in r.stdout.split():
            self.assertTrue(os.path.isfile(os.path.join(REPO, f)), "file of the report chain does not exist: " + f)

    def test_print_crit_and_pairs(self):
        r = run([sys.executable, "-I", REPORT, "--print-crit"])
        kv = dict(line.split("=", 1) for line in r.stdout.splitlines())
        for k, v in (("jpeg_timeout_start_ms", "450"), ("jpeg_timeout_cap_ms", "700"), ("jpeg_timeout_margin", "1.5"), ("lossless_timeout_start_ms", "3000"), ("lossless_rate", "0.2"), ("jpeg_rate", "1.0"), ("margin_factor", "2.0")):
            self.assertEqual(kv.get(k), v, k)
        pairs = run([sys.executable, "-I", REPORT, "--pairs"]).stdout.split()
        self.assertEqual(len(pairs), len(set(pairs)))
        for need in ("tt_lossless_1:b32:cross", "ref:b32:cross", "b16:b32:cross", "tt_lossless_2:tt_lossless_1:noise", "ttf_lossless_1:b32:other", "tt_now_jpeg_1:trt_now:other"):
            self.assertIn(need, pairs)


class TestMutations(unittest.TestCase):
    """A deliberately wrong threshold, sign, limit or rule in a copy of the tool must make the behavioural checks of its own selftest fail. The fingerprint check is OFF for these runs (include_hash=False): a
    mutation is caught by the criteria's tests, not only by the hash."""

    @classmethod
    def setUpClass(cls):
        cls.src = source()
        cls.tmp = tempfile.mkdtemp(prefix="p3d_mut_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def battery(self, src, n):
        path = write_copy(src, self.tmp, "mut_%d.py" % n)
        mod = load_report(path, "phase3d_mut_%d" % n)
        return mod._run_battery(include_hash=False)

    def test_the_unmutated_tool_has_no_failing_check(self):
        n, failures = self.battery(self.src, 0)
        self.assertGreater(n, 110)
        self.assertEqual(failures, [])

    MUTATIONS = (
        ('"margin_factor": 2.0,', '"margin_factor": 3.0,', "a wrong margin factor"),
        ('"rate_loss_floor": 0.006,', '"rate_loss_floor": 0.012,', "a wrong rate loss floor"),
        ('"index_loss_floor": 0.02,', '"index_loss_floor": 0.2,', "a wrong index loss floor"),
        ('"frame0_unmatched_max": 1,', '"frame0_unmatched_max": 5,', "a wrong frame 0 allowance"),
        ('put(name, "PASS" if v is not None and v >= t else "FAIL", v, ">= %s" % fnum(t)', 'put(name, "PASS" if v is not None and v <= t else "FAIL", v, ">= %s" % fnum(t)', "the sign of a >= criterion flipped"),
        ('put(name, "PASS" if v is not None and v <= t else "FAIL", v, "<= %s" % fnum(t)', 'put(name, "PASS" if v is not None and v >= t else "FAIL", v, "<= %s" % fnum(t)', "the sign of a <= criterion flipped"),
        ('"a1_factor_of_nominal": 1.5,', '"a1_factor_of_nominal": 2.0,', "a wrong a1 factor"),
        ('s1.append("PASS" if p99 <= limit else "FAIL")', 's1.append("PASS" if p99 <= limit * 2 else "FAIL")', "a1 compared against twice the limit"),
        ('"PASS" if ao <= CRIT["a3_missing_outputs"] else "FAIL"', '"PASS" if ao <= 1 else "FAIL"', "a3 that excuses one lost set"),
        ('"a4_rate_hz": 1.9,', '"a4_rate_hz": 1.0,', "a wrong a4 rate"),
        ('"score_p95": M * F["score_p95"],', '"score_p95": F["score_p95"],', "a threshold without its margin"),
        ('FLOOR_PAIR = "B16 vs B32"', 'FLOOR_PAIR = "R vs B32"', "thresholds from the fp32-class pair instead of the half-precision pair"),
        ('return "FAIL" if w == "FAIL" else "INCOMPLETE"', 'return "INCOMPLETE"', "a missing gated cell that hides a FAIL"),
        ('ORDER = {"PASS": 0, "UNDETERMINED": 1, "INCOMPLETE": 2, "FAIL": 3}', 'ORDER = {"PASS": 0, "INCOMPLETE": 1, "UNDETERMINED": 2, "FAIL": 3}', "the precedence INCOMPLETE and UNDETERMINED swapped"),
        ('"p_can_bus_rel": 1e-4,', '"p_can_bus_rel": 1e-1,', "a wrong parity limit"),
        ('"floor_drift_tol": 0.0001,', '"floor_drift_tol": 0.5,', "a drift check that never fires"),
        ('"c0_instrument_min": 0.99,', '"c0_instrument_min": 0.5,', "an instrument check that never fires"),
        ('"b_twist_round_margin": 0.05,', '"b_twist_round_margin": 0.9,', "a twist allowance that never fires"),
        ('"expected_outputs": 15,             # 16 key frames', '"expected_outputs": 14,             # 16 key frames', "a wrong expected output count"),
        ('"jpeg_timeout_cap_ms": 700,', '"jpeg_timeout_cap_ms": 450,', "the deadline cap of decision O1 not applied"),
        ('"label_agreement": 1.0 - max(M * (1.0 - F["label_agreement"]), Lr),', '"label_agreement": 1.0 - max(M * (1.0 - F["label_agreement"]), 0.0),', "a rate-type threshold without its floor"),
        ('if any(re.search(p, body) for p in EXPECTED_NUMERIC_DEVIATIONS):', 'if False:', "the pre-registered cap listed as a deviation"),
        ('if worst[key] > lim:', 'if worst[key] > 1e9:', "a parity check that never fires"),
        # the exact-threshold cases (review finding: ">=" -> ">" and "<=" -> "<" survived), the NaN guards and the stock-timing GPU rule
        ('put(name, "PASS" if v is not None and v >= t else "FAIL", v, ">= %s" % fnum(t)', 'put(name, "PASS" if v is not None and v > t else "FAIL", v, ">= %s" % fnum(t)', "a >= limit made exclusive (a value exactly on the threshold fails)"),
        ('put(name, "PASS" if v is not None and v <= t else "FAIL", v, "<= %s" % fnum(t)', 'put(name, "PASS" if v is not None and v < t else "FAIL", v, "<= %s" % fnum(t)', "a <= limit made exclusive (a value exactly on the threshold fails)"),
        ('tt["index_min_recall"] >= thr["index_min_recall"]', 'tt["index_min_recall"] > thr["index_min_recall"]', "the worst-index recall limit made exclusive"),
        ('tt["index_min_precision"] >= thr["index_min_precision"]', 'tt["index_min_precision"] > thr["index_min_precision"]', "the worst-index precision limit made exclusive"),
        ('f0["unmatched_a"] <= thr["frame0_unmatched_max"]', 'f0["unmatched_a"] < thr["frame0_unmatched_max"]', "the frame 0 allowance made exclusive"),
        ('(float("nan") if any(s != s for s in size) else max(size))', 'max(size)', "a NaN size dimension dropped by max()"),
        ('    if any(x != x for x in v):\n        return float("nan")\n', '', "pct without its NaN guard (sorted() leaves a NaN in place)"),
        ('    return float("inf") if r != r else r', '    return r', "a NaN relative difference of the input parity that max() drops"),
        ('if not (abs(dump["ref_time_s"] - dump["front_stamp_ns"] / 1e9) <= CRIT["p_ref_time_s"]):', 'if abs(dump["ref_time_s"] - dump["front_stamp_ns"] / 1e9) > CRIT["p_ref_time_s"]:', "a NaN ref_time that passes the parity check"),
        ('        stat, notes = [], []\n        for role in TT_ROLES:', '        stat, notes = [], []\n        for role in ACC_ROLES + FAST_ROLES:', "criterion d that skips the stock-timing runs"),
    )

    def test_every_mutation_is_caught_by_a_behavioural_check(self):
        for i, (old, new, what) in enumerate(self.MUTATIONS, start=1):
            with self.subTest(what):
                self.assertEqual(self.src.count(old), 1, "the text to mutate must occur exactly once: %r" % old)
                n, failures = self.battery(self.src.replace(old, new), i)
                self.assertGreater(len(failures), 0, "mutation not caught: %s" % what)


@unittest.skipUnless(os.path.isdir(FLOORS_COMPARE), "the TT-blind floor comparisons are not on this machine")
class TestRealCompare(unittest.TestCase):
    """The REAL compare.json schema of compare_bevformer.py, from the floor comparisons made without any TT output (logs/phase3d/floors_front)."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_report()

    def doc(self, bag):
        with open(os.path.join(FLOORS_COMPARE, bag, "compare.json")) as fh:
            return json.load(fh)

    def pair(self, doc, name):
        return [c for c in doc["comparisons"] if c["name"] == name][0]

    def test_frozen_floors_equal_what_the_reader_computes(self):
        m = self.mod
        for bag in ("019", "090"):
            cell = "p" + bag
            d = self.doc(bag)
            for src, name in (("H1 vs F1", m.FLOOR_PAIR), ("R vs F1", "R vs B32")):
                q = m.floor_quantities(m.metrics(self.pair(d, src)))
                self.assertEqual(m.floor_drift(m.FROZEN_FLOORS[cell][name], q), [], "%s %s" % (cell, name))

    def test_stand_ins_pass_and_fail_where_they_must(self):
        m = self.mod
        expect = {"R vs F1": "all pass", "H1 vs F1": "all pass", "RJ95 vs F1": "some fail", "RJ90 vs F1": "some fail", "F1 vs N1": "all fail"}
        for bag in ("019", "090"):
            cell, d, thr = "p" + bag, self.doc(bag), self.mod.thresholds("p" + bag)
            for name, what in expect.items():
                nc = m.numeric_criteria(m.metrics(self.pair(d, name)), thr)
                st = [nc[k]["status"] for k in m.C_NAMES]
                if what == "all pass":
                    self.assertEqual(set(st), {"PASS"}, "%s %s: %s" % (cell, name, st))
                elif what == "some fail":
                    self.assertIn("FAIL", st, "%s %s: %s" % (cell, name, st))
                else:
                    self.assertGreaterEqual(st.count("FAIL"), 8, "%s %s: %s" % (cell, name, st))
        # the real-time cell of fp32 on bag 019 that lost its second key frame (floors doc 1.5): the criteria see it
        nc = m.numeric_criteria(m.metrics(self.pair(self.doc("019"), "FR1 vs F1")), m.thresholds("p019"))
        self.assertIn("FAIL", [nc[k]["status"] for k in m.C_NAMES])

    def test_a_whole_cell_with_the_real_comparisons(self):
        """The real comparisons of the floors renamed to the roles of a TT session: R standing in for the TT lossless run passes c0..c10, the half-precision engine too."""
        m = self.mod
        for stand_in in ("R vs F1", "H1 vs F1"):
            for bag in ("019", "090"):
                d = self.doc(bag)
                comps = []
                for src, b, a in ((stand_in, "tt_lossless_1", "b32"), ("R vs F1", "ref", "b32"), ("H1 vs F1", "b16", "b32")):
                    c = copy.deepcopy(self.pair(d, src))
                    c["b"], c["a"], c["name"] = b, a, "%s vs %s" % (b, a)
                    comps.append(c)
                res = m.evaluate_cell("p" + bag, {"tt_lossless_1": {"status": "ok", "dir": "x"}}, {"runs": {"b32": {}}, "comparisons": comps}, tempfile.gettempdir(), {})
                for k in ("c0",) + m.C_NAMES:
                    self.assertEqual(res["criteria"][k]["status"], "PASS", "%s %s %s: %s" % (stand_in, bag, k, res["criteria"][k]["note"][:150]))
                self.assertEqual(res["floor_drift"][m.FLOOR_PAIR], [])

    def test_the_speed_code_reproduces_the_tensorrt_numbers_of_the_floors_page(self):
        """docs/phase3/bevformer-floors.md section 5: the pooled later-callback numbers of the fp32 and fp16 engines at an idle and a loaded host, from the node logs of the pinned cells."""
        import collections
        m = self.mod
        pool = collections.defaultdict(list)
        first = collections.defaultdict(list)
        for bag in ("019", "090"):
            for c in m.SPEED_CELLS:
                d = os.path.join(LOGS, "trt_front", "p%s_%s" % (bag, c))
                if not os.path.isdir(d):
                    self.skipTest("TensorRT cells missing")
                row = m.speed_row("TensorRT", c, d, 1.0 if "_rt" in c else 0.5)
                key = ("fp32" if "fp32" in c else "fp16", row["regime"])
                pool[key] += row["_raw"]["later"]
                first[key].append(row["_raw"]["first"])
        want = {("fp32", "idle"): (84, 189.3, 202.9), ("fp32", "loaded"): (110, 295.4, 356.5), ("fp16", "idle"): (56, 169.9, 185.7), ("fp16", "loaded"): (84, 265.1, 337.5)}
        for key, (n, med, p99) in want.items():
            s = m.tstats(pool[key])
            self.assertEqual((s["n"], s["median"], s["p99"]), (n, med, p99), key)
        self.assertEqual((min(first[("fp32", "idle")]) // 1, max(first[("fp32", "idle")]) // 1), (345.0, 354.0))

    def test_baseline_pins_match_the_real_files(self):
        r = run([sys.executable, "-I", REPORT, "--verify-baselines", "--logs-root", LOGS])
        self.assertEqual(r.returncode, 0, r.stdout[-600:])
        self.assertIn("100 of 100", r.stdout)


class TestSessionFlow(unittest.TestCase):
    """The command line on a synthetic session (the selftest's own generator), against the REAL baselines under logs/phase3d."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_report()
        cls.tmp = tempfile.mkdtemp(prefix="p3d_flow_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def make_session(self, name):
        m = self.mod
        sess = os.path.join(self.tmp, name)
        runs_all = []
        for cell in ("p019", "p090"):
            runs, cmp, _ctx = m._synthetic_cell(sess, cell)
            runs_all += list(runs.values())
            with open(os.path.join(sess, "compare", cell, "compare.json"), "w") as fh:
                json.dump(cmp, fh)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump({"runs": runs_all, "deviations": [], "started_utc": "2026-11-22T00:00:00Z"}, fh)
        return sess

    @unittest.skipUnless(os.path.isdir(os.path.join(LOGS, "trt_front")), "the TensorRT baselines are not on this machine")
    def test_a_session_gets_a_report_and_an_exit_code_of_zero(self):
        sess = self.make_session("ok")
        out = os.path.join(self.tmp, "ok_out")
        r = run([sys.executable, "-I", REPORT, "--session", sess, "--out", out, "--logs-root", LOGS], env={"TTAW_P3D_REPO": REPO})
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        with open(os.path.join(out, "report.json")) as fh:
            rep = json.load(fh)
        self.assertTrue(rep["fingerprint"]["ok"])
        self.assertEqual(rep["baseline_pins"]["problems"], [])
        self.assertIn(rep["exit_condition"]["verdict"], ("FAIL", "INCOMPLETE", "UNDETERMINED", "PASS"))
        with open(os.path.join(out, "report.md")) as fh:
            md = fh.read()
        for need in ("Comparison table, bag 019", "Comparison table, bag 090", "Speed table, bag 019", "NOT TensorRT", "## Unexplained", "**unchanged**"):
            self.assertIn(need, md)

    def test_a_missing_baseline_refuses_with_exit_4(self):
        sess = self.make_session("nobase")
        r = run([sys.executable, "-I", REPORT, "--session", sess, "--out", os.path.join(self.tmp, "nb_out"), "--logs-root", os.path.join(self.tmp, "no_logs")], env={"TTAW_P3D_REPO": REPO})
        self.assertEqual(r.returncode, 4, r.stderr[-800:])
        self.assertIn("REFUSED", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "nb_out", "report.md")))

    @unittest.skipUnless(os.path.isdir(os.path.join(LOGS, "trt_front")), "the TensorRT baselines are not on this machine")
    def test_a_baseline_file_that_differs_refuses_with_exit_4(self):
        mod = self.mod
        fake = os.path.join(self.tmp, "fake_logs")
        for rel in mod.BASELINE_PINS:
            dst = os.path.join(fake, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.join(LOGS, rel), dst)
        victim = os.path.join(fake, "trt_front", "p019_fs_fp32_r1", "bboxes.jsonl")
        os.remove(victim)
        shutil.copyfile(os.path.join(LOGS, "trt_front", "p019_fs_fp32_r1", "bboxes.jsonl"), victim)
        with open(victim, "a") as fh:
            fh.write("\n")
        sess = self.make_session("differs")
        r = run([sys.executable, "-I", REPORT, "--session", sess, "--out", os.path.join(self.tmp, "df_out"), "--logs-root", fake], env={"TTAW_P3D_REPO": REPO})
        self.assertEqual(r.returncode, 4, r.stderr[-800:])
        self.assertIn("sha256 differs", r.stderr)

    def test_a_session_without_any_compare_json_asks_for_the_compare_stage(self):
        sess = self.make_session("nocmp_all")
        shutil.rmtree(os.path.join(sess, "compare"))
        r = run([sys.executable, "-I", REPORT, "--session", sess, "--out", os.path.join(self.tmp, "nc_out"), "--logs-root", LOGS], env={"TTAW_P3D_REPO": REPO})
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("phase3d_report.py compare --session", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "nc_out", "report.md")))

    def test_a_manifest_without_runs_is_refused(self):
        sess = os.path.join(self.tmp, "empty_runs")
        os.makedirs(sess)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump({"runs": []}, fh)
        r = run([sys.executable, "-I", REPORT, "--session", sess, "--logs-root", LOGS], env={"TTAW_P3D_REPO": REPO})
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("lists no runs", r.stderr)

    def test_the_session_without_manifest_is_a_usage_error(self):
        r = run([sys.executable, "-I", REPORT, "--session", os.path.join(self.tmp, "nothing"), "--logs-root", LOGS], env={"TTAW_P3D_REPO": REPO})
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_the_compare_plan_dry_run_prints_the_commands_and_writes_nothing(self):
        sess = self.make_session("plan")
        cdir = os.path.join(self.tmp, "plan_compare")
        r = run([sys.executable, "-I", REPORT, "compare", "--session", sess, "--compare-dir", cdir, "--dry-run", "--logs-root", LOGS], env={"TTAW_P3D_REPO": REPO})
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        self.assertIn("bevformer_compare.sh --out %s" % os.path.join(cdir, "p019"), r.stdout)
        self.assertIn("--pair tt_lossless_1:b32:cross", r.stdout)
        self.assertIn("--name ttaw-p3d-crit-p090", r.stdout)
        self.assertFalse(os.path.exists(cdir))

    def test_a_cell_without_compare_json_is_incomplete_and_says_why(self):
        m = self.mod
        sess = self.make_session("nocmp")
        os.remove(os.path.join(sess, "compare", "p019", "compare.json"))
        rep = m.evaluate_session(sess, logs_root=None, verify=False)
        self.assertEqual(rep["cells"]["p019"]["verdict"], "INCOMPLETE")
        self.assertTrue(any(u.startswith("cell p019 has no compare.json") for u in rep["unexplained"]))
        self.assertNotEqual(rep["exit_condition"]["verdict"], "PASS")

    def test_the_vocabulary_of_the_files(self):
        """The words the lead asked not to use (coined prose) do not occur in the tool, the tests or the document."""
        banned = ["chip window", "tail shortening", "칩 창", "꼬리 줄이기"]
        for path in (REPORT, os.path.abspath(__file__), DOC):
            with open(path, encoding="utf-8") as fh:
                text = fh.read().lower()
            for w in banned:
                if path == os.path.abspath(__file__) and w in ("chip window", "tail shortening", "칩 창", "꼬리 줄이기"):
                    continue      # this very list
                self.assertNotIn(w, text, "%s contains the coined term %r" % (path, w))


if __name__ == "__main__":
    unittest.main(verbosity=1)
