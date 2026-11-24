#!/usr/bin/env python3
"""ttaw_p5_report.py - turn ONE Phase 5 session directory into results.json, readiness.json and summary.md (chip-free).

    python3 -B -I scripts/tt/ttaw_p5_report.py --session ID [--out DIR] [--home DIR] [--plan FILE] [--overwrite]
    python3 -B -I scripts/tt/ttaw_p5_report.py --dir SESSION_DIR [...]        (the same, with the directory given)

and, importable (no import-time side effects):

    build(session_dir, plan_path=None, home=None) -> results dict (schema ttaw-p5-results/1; nothing is written)
    render_summary(results) -> markdown text;   write_outputs(results, out_dir) -> [paths]
    evaluate_readiness(...) is internal; the verdict is COMPUTED from the session files, never typed.

It reads ONLY the session directory $TTAW_HOME/logs/p5_<id>/ (steps/*.json, session.json, events.jsonl, deviations.txt, serve/,
restore/, console/ for the text of a failing Phase 4 call) and the plan file (through lib.load_plan). It starts nothing and
touches no device, container or port. The first COMPLETED attempt (ok or bad_result) of a step id is the run; other attempts are
listed as discarded, never averaged in.

Aggregation across cycles is min / median / max plus the raw list (lib.summarize). A p99 of N=3 values is NEVER computed: the per-run
p99 that the node produced is shown as a value per run, with its own n, flagged when the run had fewer than 100 intervals.
A value that cannot be obtained is None with a reason, printed as 'not measured'; nothing is invented.

Exit codes of the CLI: 0 verdict computed (also NOT READY), 2 usage / no session, 3 the plan file differs from the sha256 recorded at
session-begin (results written, verdict PLAN CHANGED AFTER SESSION BEGAN) or an existing results.json would be overwritten.

Order of use after a session: `report` (writes results.json, readiness.json, summary.md) -> `dashboard` (reads results.json, writes
dashboard.html). Item R12 verifies S/dashboard.html when it exists; when it does not exist yet the report renders the page in memory
from its own results (ttaw_dashboard.render_page) and runs ttaw_dashboard.verify on that, so the FIRST report already carries the final
verdict and no second report pass is needed (a second `report --out DIR2` after `dashboard` stays possible and verifies the file). A
session directory that stays as evidence is not written twice (without --overwrite the report refuses to replace an existing
results.json there).

Files this module reads whose layout the operator CLI (L2) owns and that the plan does not spell out are read tolerantly and the
keys it looks for are listed where they are used: restore/health.json (_restore_view), serve/*/inspect.json (R2), the optional
'stop' keys verified{container_gone, fail_lines} / docker_no_tt_model / tt_model_containers_after of a swap record and the console of
its down (or switch) call (R5, R5b), session.json git.dirty_after and
load1_session_start. A missing key makes the dependent check say so in its detail; it is never guessed.
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ttaw_p5_lib as lib  # noqa: E402
import ttaw_p5_extract as ex  # noqa: E402

BANNER = "STUB / FAKE SESSION - NOT A TT RESULT"
NOT_MEASURED = "not measured"
ENTRY_EXCLUDED = ("server_stop_s", "chip_release_s", "tt_model_stop_s", "total_stop_s", "gap_stop_to_start_s", "swap_total_s",
                  "swap_to_node_ready_s", "swap_to_first_output_estimate_s")
NODE_SEGMENTS = ("gap_swap_to_node_s", "node_ready_s", "swap_to_node_ready_s", "first_inference_s",
                 "swap_to_first_output_estimate_s", "node_teardown_prev_s")
HEADLINE_SEGMENTS = ("swap_total_s", "swap_to_node_ready_s", "chip_release_s", "start_to_health_s", "first_request_s",
                     "server_stop_s", "swap_to_first_output_estimate_s")
CORE_SEGMENTS = ("server_stop_s", "chip_release_s", "start_cli_s", "start_to_health_s", "first_request_s", "swap_total_s",
                 "lock_wait_s", "serve_s", "gap_swap_to_node_s", "node_ready_s", "swap_to_node_ready_s", "first_inference_s",
                 "swap_to_first_output_estimate_s", "node_teardown_prev_s")

# the statements the report (and the dashboard) must carry; the phrases in quotes of R14 are contained literally
STATEMENTS = {
    "n_per_cell": "N per cell: every number is the minimum, median and maximum over N cells or runs (N is printed in every row, "
                  "the raw list is in results.json). A p99 over the N=3 cycle values is never computed.",
    "one_machine_one_session_not_statistics": "This is one machine, one session, not statistics: Machine 1 (one p150a, chip 0), "
                                              "single or few runs. A rehearsal measures; it does not establish a distribution.",
    "replay_modules_not_integrated": "Modules run as bag replay and not integrated into an Autoware launch: %s. Integrated "
                                     "(a launch with the module on the TT backend): %s.",
    "bag_lead_in_subtracted_from_swap_estimate": "Bag lead-in: the swap estimate has the bag lead-in subtracted (the lead-in and the "
                                                 "player delay are an artefact of the replay, printed apart as bag_lead_s and never "
                                                 "added to a swap time).",
    "qb2_and_concurrency_unverified": "QB2 and concurrency are unverified: nothing here was run on QB2, on a chip above 0 or with "
                                      "two servers at once.",
    "what_this_rehearsal_does_not_say": "What this rehearsal does not say",
}
DOES_NOT_SAY = (
    "N: every cell is at most N=%(n)s (one per cycle; the side swap is N=1); the numbers are single or few runs, not a distribution.",
    "One chip, one day, one session: Machine 1 with one p150a, one server at a time, the host as it was that day (the 1-minute load "
    "is recorded per cell).",
    "YOLOX, BEVDet and BEVFormer were bag replay with a standalone node, not an integrated Autoware launch; their numbers are "
    "receive periods of a replay, not end-to-end driving latency.",
    "The bag lead-in and the player delay are subtracted from the swap estimate and printed apart; node-internal warm-up that "
    "overlaps the lead-in is not included, so swap_to_first_output_estimate_s may under-count.",
    "No concurrency: there was never a second server, so nothing is known about four servers on four chips, host CPU headroom or "
    "concurrent-versus-solo latency.",
    "No QB2: the QB2 layout, chip numbering above 0 and board configuration were never run.",
    "For the integrated modules (planner, CenterPoint) the first output after a restart is not measured: swap_to_node_ready_s ends "
    "at the stack-ready marker (the three AD-API services are up), not at a first output.",
    "BEVDet per-request latency is not measured (the replay script does not record it); only the output period and the delay after "
    "the last image of a set are.",
    "A Machine 1 swap stops the only server and nothing else runs: it is an upper-bound-like baseline, not the QB2 scene time "
    "('replace one chip, three keep running').",
    "Nothing about accuracy, detection quality or any Phase 3 criterion; numbers are never compared across modules or mixed into "
    "Phase 3 columns.",
)

# per-module metric table: path inside a run entry -> (unit, definition). Aggregated min / median / max over the ok runs.
_PLANNER = (
    ("metrics.trajectory_period_ms.p50", "ms", "median of the gaps between two /planning/trajectory messages in one drive (wall clock)"),
    ("metrics.trajectory_period_ms.p95", "ms", "p95 of the same gaps in one drive"),
    ("metrics.trajectory_period_ms.p99", "ms", "p99 of the same gaps in one drive (one value per run; no p99 over runs)"),
    ("metrics.trajectory_period_ms.max", "ms", "largest gap in one drive"),
    ("metrics.n_over_110ms", "count", "number of trajectory gaps above 110 ms in one drive"),
    ("metrics.wall_hz", "Hz", "mean /planning/trajectory rate over the drive (wall clock)"),
    ("metrics.inference_time_ms.median", "ms", "median of the planner node's own debug/inference_time_ms in one drive (the server round trip is inside it)"),
    ("metrics.inference_time_ms.p95", "ms", "p95 of the same series in one drive"),
    ("metrics.processing_time_ms.median", "ms", "median of the planner node's debug/processing_time_ms in one drive"),
    ("metrics.time_to_first_motion_s", "s", "seconds from engage to the first ego motion"),
    ("metrics.drive_s", "s", "length of the drive window"),
    ("metrics.stack_start_s", "s", "the script's own stopwatch for the Autoware stack start (provenance.txt)"),
)
_CP_INTEGRATED = (
    ("metrics.processing_time_ms.median", "ms", "median of the CenterPoint node's debug/processing_time_ms over the monitor window"),
    ("metrics.processing_time_ms.p95", "ms", "p95 of the same series"),
    ("metrics.processing_time_ms.max", "ms", "maximum of the same series"),
    ("metrics.roundtrip_ms.median", "ms", "median of the node's tt/roundtrip_ms (request to reply seen by the node)"),
    ("metrics.roundtrip_ms.p95", "ms", "p95 of the same series"),
    ("metrics.roundtrip_ms.max", "ms", "maximum of the same series"),
    ("metrics.server_total_ms.median", "ms", "median of the server's own total time reported in the reply"),
    ("metrics.cyclic_time_ms.median", "ms", "median of the node's debug/cyclic_time_ms"),
    ("metrics.period_wall_ms.p50", "ms", "median wall-clock gap between two CenterPoint object lists in the monitor window"),
    ("metrics.period_wall_ms.p95", "ms", "p95 of the same gaps"),
    ("metrics.period_wall_ms.max", "ms", "largest of the same gaps"),
    ("metrics.non_empty_fraction", "fraction", "share of the object lists that were not empty"),
    ("metrics.stack_start_s", "s", "the script's own stopwatch for the Autoware stack start"),
)
_DB3 = (
    ("metrics.receive_period_ms.p50", "ms", "median gap between two output messages as the recorder received them (bag storage time)"),
    ("metrics.receive_period_ms.p95", "ms", "p95 of the same gaps in one replay"),
    ("metrics.receive_period_ms.p99", "ms", "p99 of the same gaps in one replay (80 messages: 79 gaps, so a p99 is the second-largest gap; one value per run)"),
    ("metrics.receive_period_ms.max", "ms", "largest gap in one replay"),
    ("metrics.gaps_over_120ms", "count", "number of gaps above 120 ms in one replay"),
    ("metrics.gaps_over_150ms", "count", "number of gaps above 150 ms in one replay"),
    ("metrics.n_outputs", "count", "output messages recorded"),
    ("metrics.debug.processing_time_ms.median", "ms", "median of the node's debug/processing_time_ms (decoded from the Float64Stamped topic of the bag)"),
    ("metrics.debug.cyclic_time_ms.median", "ms", "median of the node's debug/cyclic_time_ms"),
    ("metrics.debug.roundtrip_ms.median", "ms", "median of the node's tt/roundtrip_ms"),
    ("metrics.debug.server_total_ms.median", "ms", "median of the server's own total time reported in the reply"),
)
_BEV = (
    ("metrics.output_period_ms.p50", "ms", "median gap between two /bboxes (or output_boxes) messages as the recorder received them"),
    ("metrics.output_period_ms.p95", "ms", "p95 of the same gaps in one replay"),
    ("metrics.output_period_ms.p99", "ms", "p99 of the same gaps in one replay (14 gaps: printed, flagged not reliable below 100; one value per run)"),
    ("metrics.output_period_ms.max", "ms", "largest gap in one replay"),
    ("metrics.delay_after_last_image_ms.p50", "ms", "median of: output receive time minus the receive time of the LAST image of its own set (includes the ApproximateTime hold-back of about one period)"),
    ("metrics.delay_after_last_image_ms.p95", "ms", "p95 of the same delay"),
    ("metrics.delay_after_last_image_ms.max", "ms", "largest of the same delay"),
    ("metrics.objects_per_frame_median", "count", "median number of detected objects per output"),
    ("metrics.n_outputs", "count", "output messages recorded"),
)
_BEVFORMER_EXTRA = (
    ("metrics.debug.roundtrip_ms.median", "ms", "median of the node's per-request round trip (debug.jsonl; the k-th value belongs to the k-th output)"),
    ("metrics.debug.encode_ms.median", "ms", "median of the node's image encode time per request"),
    ("metrics.debug.server_total_ms.median", "ms", "median of the server's own total time reported in the reply"),
    ("metrics.debug.request_bytes.median", "bytes", "median request size"),
)
_NODE_TIMINGS = (
    ("timings.node_ready_s", "s", "seconds from the node command to the node's ready marker (replay: the node's publishers exist; integrated: the three AD-API services are up, not a first output)"),
    ("timings.node_teardown_s", "s", "seconds from the script's 'data complete' marker to its exit (informational)"),
)
_BEV_TIMINGS = (
    ("timings.first_inference_s", "s", "first output minus first image at the recorder (includes the ApproximateTime hold-back of about one frame period)"),
    ("timings.first_output_after_play_start_s", "s", "first output minus the player start (includes the player delay and the bag lead-in)"),
)
_DB3_TIMINGS = (
    ("timings.first_output_after_play_start_s", "s", "first output minus the player start (includes the player delay and the bag lead-in; play start has 1 s resolution)"),
)
NOT_MEASURED_STANDING = {
    "planner": ("first output after a restart: not measured: an integrated stack has no output stamp the harness sees; the swap ends at the stack-ready marker",),
    "centerpoint": ("first output after a restart: not measured (integrated mode): the swap ends at the stack-ready marker",
                    "period p99: not measured (integrated mode): monitor.json has no p99; the bag uses sim time"),
    "yolox": ("first_inference_s: not measured: the replay records the output, not the input",),
    "bevdet": ("per-request latency: not measured: the replay script does not record it",),
    "bevformer": (),
}


def metric_table(module, cp_mode):
    """[(path, unit, definition)] of the per-module numbers that are aggregated over the ok runs."""
    if module == "planner":
        return list(_PLANNER + _NODE_TIMINGS)
    if module == "centerpoint" and cp_mode != "replay":
        return list(_CP_INTEGRATED + _NODE_TIMINGS)
    if module in ("centerpoint", "yolox"):
        return list(_DB3 + _NODE_TIMINGS + _DB3_TIMINGS)
    if module == "bevdet":
        return list(_BEV + _NODE_TIMINGS + _BEV_TIMINGS)
    return list(_BEV + _BEVFORMER_EXTRA + _NODE_TIMINGS + _BEV_TIMINGS)


# ----------------------------------------------------------------------------------------------- tiny helpers
def _dig(obj, path):
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def _summ(values, nd=4):
    """lib.summarize with rounded numbers (the raw list keeps input order)."""
    s = lib.summarize(values)
    for k in ("min", "median", "max"):
        if s[k] is not None:
            s[k] = round(s[k], nd)
    s["values"] = [round(v, nd) for v in s["values"]]
    return s


def _fmt(x, nd=1):
    if x is None:
        return NOT_MEASURED
    if isinstance(x, bool):
        return "yes" if x else "no"
    if _num(x):
        if abs(x) >= 1e6:
            return "%.3g" % x
        if float(x).is_integer() and nd <= 1:
            return "%d" % int(x)
        return ("%." + str(nd) + "f") % x
    return str(x)


def _stat_cell(s, nd=1):
    """'min / median / max (N=n)' of a lib.summarize dict."""
    if not s or not s.get("n"):
        return "%s (N=0)" % NOT_MEASURED
    return "%s / %s / %s (N=%d)" % (_fmt(s["min"], nd), _fmt(s["median"], nd), _fmt(s["max"], nd), s["n"])


def _read_text(path, limit=2 * 1024 * 1024):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return None


def _utc(t):
    return lib.iso(t) if _num(t) else None


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else ([] if x is None else [x])


# ----------------------------------------------------------------------------------------------- reading the session
class Inputs(object):
    """Everything build() reads, in one place."""

    def __init__(self, session_dir, plan_path=None, home=None):
        self.dir = os.path.abspath(session_dir)
        self.sess = lib.Session(self.dir)
        self.session = self.sess.read_or_none() or {}
        self.home = home or os.path.dirname(os.path.dirname(self.dir))     # $TTAW_HOME/logs/p5_<id>/ -> $TTAW_HOME
        pp = plan_path
        if not pp:
            rec = (self.session.get("plan") or {}).get("path")
            if rec:
                pp = rec if os.path.isabs(rec) else os.path.join(lib.repo_root(), rec)
        self.plan_path = pp or lib.default_plan_path()
        self.plan, self.plan_sha = lib.load_plan(self.plan_path)
        self.plan_problems = lib.plan_problems(self.plan)
        self.steps = self.sess.read_steps()
        self.read_problems = list(self.sess.read_problems)
        self.events = self.sess.read_events()
        self.deviations = self.sess.read_deviations()
        self.by_step = {}
        for rec in self.steps:
            self.by_step.setdefault(rec.get("step_id"), []).append(rec)
        for recs in self.by_step.values():
            recs.sort(key=lambda r: (r.get("attempt") or 0, r.get("seq") or 0))
        self.settings = self.session.get("settings") or {}
        self.fake = bool(self.session.get("fake")) or any(r.get("fake") for r in self.steps)
        self.fixture = bool(self.session.get("fixture") or self.settings.get("fixture")) or any(r.get("fixture") for r in self.steps)
        self.cp_node = self.settings.get("cp_node") or "integrated"
        self.max1 = float((self.plan.get("load") or {}).get("max1", 3.0))
        self.order = list(self.plan.get("order") or lib.MODULES)

    def first(self, step_id):
        """The first completed attempt (ok or bad_result) of a step, else None."""
        for rec in self.by_step.get(step_id, []):
            if rec.get("status") in lib.COMPLETED_STATUSES:
                return rec
        return None

    def last_attempt(self, step_id):
        recs = self.by_step.get(step_id, [])
        return recs[-1] if recs else None

    def discarded(self):
        """Attempt records that are not the run of their step: [{step_id, attempt, status, reason}]."""
        out = []
        for sid, recs in sorted(self.by_step.items(), key=lambda kv: min((r.get("seq") or 0) for r in kv[1])):
            first = self.first(sid)
            for rec in recs:
                if first is not None and rec is first:
                    continue
                if first is None and rec.get("status") == "not_run":
                    reason = (rec.get("reasons") or {}).get("not_run")
                    out.append({"step_id": sid, "attempt": rec.get("attempt"), "status": "not_run", "reason": reason})
                    continue
                reason = (rec.get("reasons") or {}).get("not_run") or (rec.get("reasons") or {}).get("failure") or \
                    "; ".join(_as_list((rec.get("quality") or {}).get("notes")))[:200] or None
                out.append({"step_id": sid, "attempt": rec.get("attempt"), "status": rec.get("status"), "reason": reason})
        return out

    def cycles(self):
        cyc = set()
        n = self.settings.get("cycles")
        if isinstance(n, int) and n > 0:
            cyc.update(range(1, n + 1))
        for sid in self.by_step:
            try:
                p = lib.parse_step_id(sid)
            except lib.P5Error:
                continue
            if p["cycle"]:
                cyc.add(p["cycle"])
        return sorted(cyc)

    def side_swap_planned(self):
        v = self.settings.get("side_swap")
        return True if v is None else bool(v)


def _load_high(rec, max1):
    load = rec.get("load") or {}
    if "load_high" in load and load["load_high"] is not None:
        return bool(load["load_high"])
    l1 = load.get("load1_at_start")
    return bool(_num(l1) and l1 >= max1)


# ----------------------------------------------------------------------------------------------- node runs per module
def _bag_lead_view(inp, rec, key=None):
    """(bag_lead_s, note) of one node record, per the PLAN definition: bag.lead_in_s + bag.player_delay_s of the module's effective
    plan block (an artefact of the replay, printed apart, never in a sum). The record's own timings.bag_lead_s is only used when the
    plan block has no numbers; when it disagrees with the definition the note says so (the printed value is never the contradicting one)."""
    tim = rec.get("timings") or {}
    recorded = tim.get("bag_lead_s") if _num(tim.get("bag_lead_s")) else None
    key = key or rec.get("module")
    if key not in lib.MODULES:
        key = str(key or "").split("-", 1)[0]
    expected = None
    if key in lib.MODULES:
        mode = rec.get("mode") or (inp.cp_node if key == "centerpoint" else None)
        try:
            pm = lib.effective_module(inp.plan, key, mode if key == "centerpoint" else None)
        except Exception:                                        # noqa: BLE001  a malformed plan block: fall back to the record
            pm = {}
        bag = pm.get("bag") or {}
        lead, delay = bag.get("lead_in_s"), bag.get("player_delay_s")
        if _num(lead) and _num(delay):
            expected = round(float(lead) + float(delay), 3)
    if expected is None:
        return recorded, None
    note = None
    if recorded is None or abs(recorded - expected) > 0.0005:
        note = ("bag_lead_s: the record says %s; the plan definition (bag.lead_in_s + bag.player_delay_s) gives %s s, which is the value shown"
                % (("%s s" % recorded) if recorded is not None else "nothing", expected))
    return expected, note


def _module_runs(inp, key):
    """[run entry] of the cycle node steps of a module (first completed attempt, else the last attempt's status)."""
    runs = []
    for c in inp.cycles():
        sid = lib.node_step_id(c, key)
        rec = inp.first(sid)
        if rec is None:
            last = inp.last_attempt(sid)
            runs.append({"step_id": sid, "cycle": c, "status": (last.get("status") if last else "missing"), "attempt": None,
                         "metrics": {}, "timings": {}, "gpu_hidden_verdict": None, "quality": {}, "reasons": (last or {}).get("reasons") or {},
                         "mode": None, "load_high": None})
            continue
        timings = dict(rec.get("timings") or {})
        notes = _as_list(rec.get("notes"))
        lead_v, lead_note = _bag_lead_view(inp, rec, key)
        if lead_v is not None or "bag_lead_s" in timings:
            timings["bag_lead_s"] = lead_v
        if lead_note:
            notes.append(lead_note)
        runs.append({"step_id": sid, "cycle": c, "status": rec.get("status"), "attempt": rec.get("attempt"),
                     "metrics": rec.get("metrics") or {}, "timings": timings,
                     "gpu_hidden_verdict": (rec.get("gpu_hidden") or {}).get("verdict"), "quality": rec.get("quality") or {},
                     "reasons": rec.get("reasons") or {}, "mode": rec.get("mode"), "load_high": _load_high(rec, inp.max1),
                     "t_node_cmd": rec.get("t_node_cmd"), "rc": rec.get("rc"), "notes": notes})
    return runs


def _deadlines(inp):
    """{module key: {deadline_ms, draft, source}}: from session.json when recorded, else the ini of THIS repository at report time."""
    rec = inp.settings.get("deadlines_ms") or inp.session.get("deadlines_ms") or {}
    out = {}
    cfg = None
    for key in lib.MODULES:
        v = rec.get(key) if isinstance(rec, dict) else None
        if isinstance(v, dict):
            out[key] = {"deadline_ms": v.get("deadline_ms", v.get("ms")), "draft": v.get("draft"), "source": "session.json"}
        elif _num(v):
            out[key] = {"deadline_ms": v, "draft": None, "source": "session.json"}
    if len(out) < len(lib.MODULES):
        try:
            import ttaw_config
            cfg = ttaw_config.load(layout=inp.plan.get("layout") or "machine1", environ={"HOME": os.environ.get("HOME", "")})
        except Exception:                                      # the ini is optional for the report
            cfg = None
        for key in lib.MODULES:
            if key in out:
                continue
            m = None
            if cfg is not None:
                try:
                    m = cfg.models.get(lib.MODULE_MODEL[key])
                except Exception:
                    m = None
            if m is not None:
                out[key] = {"deadline_ms": m.timeout_ms, "draft": bool(m.timeout_draft), "source": "config/autoware_tt.ini at report time (not recorded in the session)"}
            else:
                out[key] = {"deadline_ms": None, "draft": None, "source": "not available"}
    return out


def _module_view(inp, key, deadlines):
    pm = lib.effective_module(inp.plan, key, inp.cp_node if key == "centerpoint" else None)
    mode = pm.get("node_mode")
    runs = _module_runs(inp, key)
    ok = [r for r in runs if r["status"] == "ok"]
    bad = [r for r in runs if r["status"] == "bad_result"]
    table = metric_table(key, mode)
    stats = {}
    not_measured = []
    for path, unit, definition in table:
        vals = [_dig(r, path) for r in ok]
        s = _summ(vals)
        s["unit"] = unit
        s["definition"] = definition
        stats[path] = s
        if ok and s["n"] == 0:
            why = ""
            for r in ok:
                rs = r.get("reasons") or {}
                tail = path.split(".", 1)[1] if path.startswith(("metrics.", "timings.")) else path
                cand = [rs[k] for k in (tail, tail.rsplit(".", 1)[0], tail.split(".")[0]) if k in rs]
                if cand:
                    why = cand[0]
                    break
            not_measured.append("%s: %s: %s" % (path, NOT_MEASURED, why or "no run recorded a value"))
    not_measured.extend(NOT_MEASURED_STANDING.get(key, ()))
    if key == "centerpoint" and mode == "replay":
        not_measured = [x for x in not_measured if "integrated mode" not in x]
        not_measured.append("first_inference_s: not measured: the replay records the output, not the input")
    stats_bad = {}
    for path, unit, definition in table:
        s = _summ([_dig(r, path) for r in bad])
        s["unit"] = unit
        stats_bad[path] = s
    dl = deadlines.get(key) or {}
    return {"label": pm.get("label"), "mode": mode, "rate_hz": pm.get("rate_hz"), "deadline_ms": dl.get("deadline_ms"),
            "deadline_draft": dl.get("draft"), "deadline_source": dl.get("source"), "spec": pm.get("spec"),
            "node_container": pm.get("node_container"), "n_ok": len(ok), "n_bad_result": len(bad), "n_runs": len(runs),
            "runs": runs, "stats": stats, "stats_bad_result": stats_bad, "not_measured": not_measured,
            "p99_note": "per-run p99 values are shown as min/median/max over the runs; no p99 is computed over the N cycle values"}


# ----------------------------------------------------------------------------------------------- swaps
def _module_of(side):
    return (side or {}).get("module") if isinstance(side, dict) else None


def _prev_node(inp, swap_rec):
    """The completed node record of the module this swap stops (the last one before the swap in sequence order)."""
    frm = _module_of(swap_rec.get("from"))
    if not frm:
        return None
    best = None
    for rec in inp.steps:
        if rec.get("kind") == "node" and rec.get("module") == frm and rec.get("status") in lib.COMPLETED_STATUSES \
                and (rec.get("seq") or 0) < (swap_rec.get("seq") or 0):
            if best is None or (rec.get("seq") or 0) > (best.get("seq") or 0):
                best = rec
    return best


def _swap_cell(inp, rec, node_rec):
    segs = dict(rec.get("segments") or {})
    cross = rec.get("cross_checks") or {}
    calls = rec.get("calls") or []
    t_last = max([c.get("t1") for c in calls if _num(c.get("t1"))] or [None]) if calls else None
    t_first = min([c.get("t0") for c in calls if _num(c.get("t0"))] or [None]) if calls else None
    q = rec.get("quality") or {}
    lock_wait = segs.get("lock_wait_s")
    lw_limit = float(_item_thresholds(inp.plan, "R3").get("lock_wait_pure_limit_s", 5.0))
    cell = {
        "step_id": rec.get("step_id"), "cycle": rec.get("cycle"), "kind": rec.get("kind"), "via": rec.get("via"),
        "status": rec.get("status"), "attempt": rec.get("attempt"), "from": _module_of(rec.get("from")), "to": _module_of(rec.get("to")),
        "to_spec": (rec.get("to") or {}).get("spec") if isinstance(rec.get("to"), dict) else None,
        "segments": segs, "cross_check": {"health_vs_serve_end_s": cross.get("health_vs_serve_end_s"), "ok": cross.get("ok"),
                                          "limit_s": cross.get("limit_s")},
        "load1_at_start": (rec.get("load") or {}).get("load1_at_start"), "load_high": _load_high(rec, inp.max1),
        "lock_waited": bool(q.get("lock_waited")) or (_num(lock_wait) and lock_wait > lw_limit),
        "unclean_stop": bool(q.get("unclean_stop")) or (rec.get("stop") or {}).get("clean") is False,
        "cache_not_warm": bool(q.get("cache_not_warm")), "late_ready": bool(q.get("late_ready")),
        "t_first_call": t_first, "t_last_call": t_last, "notes": _as_list(q.get("notes")),
        "n_attempt_records": len(inp.by_step.get(rec.get("step_id"), [])),
    }
    node = {"gap_swap_to_node_s": None, "node_ready_s": None, "swap_to_node_ready_s": None, "first_inference_s": None,
            "swap_to_first_output_estimate_s": None, "node_teardown_prev_s": None, "bag_lead_s": None, "node_status": None,
            "node_step_id": None, "reasons": {}}
    if node_rec is not None:
        tim = node_rec.get("timings") or {}
        node["node_step_id"] = node_rec.get("step_id")
        node["node_status"] = node_rec.get("status")
        gap = tim.get("gap_swap_to_node_s")
        if not _num(gap) and _num(node_rec.get("t_node_cmd")) and t_last is not None:
            gap = node_rec["t_node_cmd"] - t_last
        node["gap_swap_to_node_s"] = gap if _num(gap) else None
        node["node_ready_s"] = tim.get("node_ready_s") if _num(tim.get("node_ready_s")) else None
        total = segs.get("swap_total_s")
        if all(_num(x) for x in (total, node["gap_swap_to_node_s"], node["node_ready_s"])):
            node["swap_to_node_ready_s"] = total + node["gap_swap_to_node_s"] + node["node_ready_s"]
        else:
            node["reasons"]["swap_to_node_ready_s"] = "swap_total_s, the operator gap or node_ready_s is missing"
        fi = tim.get("first_inference_s")
        if _num(fi):
            node["first_inference_s"] = fi
            if node["swap_to_node_ready_s"] is not None:
                node["swap_to_first_output_estimate_s"] = node["swap_to_node_ready_s"] + fi
        else:
            node["reasons"]["first_inference_s"] = (node_rec.get("reasons") or {}).get("first_inference_s") or "not measured for this module"
        node["bag_lead_s"], lead_note = _bag_lead_view(inp, node_rec)
        if lead_note:
            node["reasons"]["bag_lead_s"] = lead_note
    else:
        node["reasons"]["node"] = "no completed node record after this swap"
    prev = _prev_node(inp, rec)
    if prev is not None and _num((prev.get("timings") or {}).get("node_teardown_s")):
        node["node_teardown_prev_s"] = prev["timings"]["node_teardown_s"]
    cell["node"] = node
    flat = dict(segs)
    for k in NODE_SEGMENTS:
        flat[k] = node.get(k)
    cell["flat"] = flat
    return cell


def _seg_stats(cells, names, drop_entry_for=ENTRY_EXCLUDED):
    out = {}
    for name in names:
        vals = []
        for c in cells:
            if c["kind"] == "entry" and name in drop_entry_for:
                continue
            vals.append(c["flat"].get(name))
        out[name] = _summ(vals)
    return out


def _swaps_view(inp):
    cells = []
    for sid in list(inp.by_step):
        try:
            p = lib.parse_step_id(sid)
        except lib.P5Error:
            continue
        if p["part"] != "swap":
            continue
        rec = inp.first(sid)
        if rec is None:
            continue
        node_rec = inp.first(sid[:-len("swap")] + "node")
        cell = _swap_cell(inp, rec, node_rec)
        cell["_side"] = bool(p["side"])
        cells.append(cell)
    cells.sort(key=lambda c: (inp.first(c["step_id"]) or {}).get("seq") or 0)
    cycle_cells = [c for c in cells if not c["_side"]]
    side = [c for c in cells if c["_side"]]
    pure = [c for c in cycle_cells if c["status"] == "ok" and not c["lock_waited"]]
    lock_waited = [c["step_id"] for c in cycle_cells if c["lock_waited"]]
    names = list(lib.SEGMENT_NAMES)
    by_target = {}
    for key in inp.order:
        mine = [c for c in pure if c["to"] == key]
        allm = [c for c in cycle_cells if c["to"] == key]
        idle = [c for c in mine if not c["load_high"]]
        loaded = [c for c in mine if c["load_high"]]
        c1 = [c for c in mine if c["cycle"] == 1]
        later = [c for c in mine if c["cycle"] and c["cycle"] > 1]
        by_target[key] = {
            "n": len(mine), "n_all": len(allm), "n_lock_waited": len([c for c in allm if c["lock_waited"]]),
            "lock_waited_cells": [c["step_id"] for c in allm if c["lock_waited"]],
            "steps": [c["step_id"] for c in mine], "segments": _seg_stats(mine, names),
            "segments_swap_only": _seg_stats([c for c in mine if c["kind"] == "swap"], names),
            "segments_idle": _seg_stats(idle, names), "n_idle": len(idle), "segments_loaded": _seg_stats(loaded, names), "n_loaded": len(loaded),
            "cycle1": _seg_stats(c1, names), "later_cycles": _seg_stats(later, names),
        }
    pairs = {}
    for c in pure:
        if c["kind"] == "entry" or not c["from"]:
            continue
        pairs.setdefault("%s->%s" % (c["from"], c["to"]), []).append(c)
    by_pair = {}
    for name, cs in sorted(pairs.items()):
        by_pair[name] = {"n": len(cs), "steps": [c["step_id"] for c in cs], "segments": _seg_stats(cs, names)}
    cc_vals = [c["cross_check"]["health_vs_serve_end_s"] for c in cells if _num(c["cross_check"]["health_vs_serve_end_s"])]
    n_ok = len([c for c in cells if c["cross_check"]["ok"] is True])
    cross = {"n": len(cc_vals), "n_ok": n_ok, "n_cells": len(cells), "limit_s": lib.HEALTH_VS_SERVE_END_LIMIT_S, "values": cc_vals,
             "fraction_ok": (n_ok / float(len(cells))) if cells else None}
    return cells, cycle_cells, side, {"cells": [_public_cell(c) for c in cycle_cells], "by_target": by_target, "by_pair": by_pair,
                                      "cross_check": cross, "lock_waited_cells": lock_waited,
                                      "n_pure": len(pure), "n_cells": len(cycle_cells),
                                      "load_split_limit": inp.max1}


def _public_cell(c):
    d = dict((k, v) for k, v in c.items() if k not in ("flat", "_side"))
    return d


# ----------------------------------------------------------------------------------------------- warm, boots
def _warm_view(inp):
    out = {}
    skipped = {}
    for key in inp.order:
        sid = lib.warm_step_id(key)
        spec = (inp.plan.get("modules") or {}).get(key, {}).get("spec") or key
        rec = inp.first(sid)
        recs = inp.by_step.get(sid, [])
        if rec is not None:
            segs = rec.get("segments") or {}
            jit = None
            for src in (segs, rec.get("state_new") or {}, rec):
                for k in ("jit_bytes_at_start_call", "jit_bytes_at_start"):
                    if jit is None and _num(src.get(k)):
                        jit = src.get(k)
            ready = segs.get("ready_s")
            if ready is None and _num(rec.get("ready_s")):
                ready = rec.get("ready_s")
            if rec.get("skipped") or (rec.get("reasons") or {}).get("skipped"):
                skipped[spec] = (rec.get("reasons") or {}).get("skipped") or rec.get("skip_reason") or "recorded as skipped"
            out[spec] = {"ready_s": ready if _num(ready) else None, "jit_bytes_at_start_call": jit, "boot_class": "warm_pass",
                         "status": rec.get("status"), "boot_kind": (rec.get("boot_kind") or (rec.get("segments") or {}).get("boot_kind")),
                         "N": 1, "skipped": spec in skipped, "step_id": sid}
        elif recs:
            reason = None
            for r in recs:
                reason = (r.get("reasons") or {}).get("not_run") or (r.get("reasons") or {}).get("skipped") or reason
            out[spec] = {"ready_s": None, "jit_bytes_at_start_call": None, "boot_class": "warm_pass", "status": recs[-1].get("status"),
                         "N": 0, "skipped": recs[-1].get("status") == "not_run", "skip_reason": reason, "step_id": sid}
            if reason and recs[-1].get("status") == "not_run":
                skipped[spec] = reason
    return out, skipped


def _boots_view(inp, cycle_cells):
    out = {}
    for key in inp.order:
        mine = [c for c in cycle_cells if c["to"] == key and c["status"] == "ok" and not c["lock_waited"]]
        entry = {}
        for name in ("start_to_health_s", "serve_s"):
            vals = [c["segments"].get(name) for c in mine]
            c1 = [c["segments"].get(name) for c in mine if c["cycle"] == 1]
            later = [c["segments"].get(name) for c in mine if c["cycle"] and c["cycle"] > 1]
            s = _summ(vals)
            ratio = None
            if s["n"] >= 2 and s["min"] and s["min"] > 0:
                ratio = round(s["max"] / s["min"], 3)
            s["cycle1"] = next((v for v in c1 if _num(v)), None)
            s["later"] = _summ(later)
            s["max_over_min"] = ratio
            entry[name] = s
        out[key] = entry
    return out


# ----------------------------------------------------------------------------------------------- restore, events
def _restore_view(inp):
    """The restore outcome from restore/health.json, the restore step record and the session flags.
    Keys of restore/health.json that are looked for (the operator CLI writes it; every spelling below is accepted):
      planner server ok   planner_health_ok | planner.health_ok | planner.health == 'ok' | planner_health == 'ok' | health.status == 'ok'
      viz container up    viz_up | viz.up | viz.running | viz_status startswith 'Up'
      viz processes       viz_processes | viz.processes | processes : list of names, dict name -> bool, or text (ps output)
      planner boot (s)    planner_boot_s | planner.boot_s"""
    health = lib.read_json(os.path.join(inp.dir, "restore", "health.json"), None)
    rec = inp.first("restore") or inp.last_attempt("restore")
    flags = inp.session.get("flags") or {}
    view = {"health_json": isinstance(health, dict), "step_status": rec.get("status") if rec else None,
            "restore_done": bool(flags.get("restore_done")), "restore_pending": bool(flags.get("restore_pending")),
            "planner_ok": None, "viz_up": None, "processes": {}, "planner_boot_s": None, "exit_code": inp.session.get("exit_code"),
            "no_restore": bool(inp.settings.get("no_restore"))}
    thr = _item_thresholds(inp.plan, "R11")
    procs_needed = thr.get("viz_processes") or ["rviz2", "autoware_diffusion_planner_node", "snap_initialpose.py", "rviz_assist.py"]
    if isinstance(health, dict):
        d = health
        for cand in (_dig(d, "planner_health_ok"), _dig(d, "planner.health_ok"), _dig(d, "planner_ok")):
            if isinstance(cand, bool):
                view["planner_ok"] = cand
                break
        if view["planner_ok"] is None:
            for cand in (_dig(d, "planner.health"), _dig(d, "planner_health"), _dig(d, "health.status"), _dig(d, "health")):
                if isinstance(cand, str):
                    view["planner_ok"] = cand.strip().lower() == "ok"
                    break
                if isinstance(cand, dict) and "status" in cand:
                    view["planner_ok"] = str(cand.get("status")).strip().lower() == "ok"
                    break
        for cand in (_dig(d, "viz_up"), _dig(d, "viz.up"), _dig(d, "viz.running")):
            if isinstance(cand, bool):
                view["viz_up"] = cand
                break
        if view["viz_up"] is None:
            st = _dig(d, "viz_status")
            if isinstance(st, str):
                view["viz_up"] = st.startswith("Up")
        raw = None
        for k in ("viz_processes", "viz.processes", "processes"):
            raw = _dig(d, k)
            if raw is not None:
                break
        if raw is None and isinstance(_dig(d, "viz.ps"), str):
            raw = _dig(d, "viz.ps")
        for name in procs_needed:
            if isinstance(raw, dict):
                val = raw.get(name)
                view["processes"][name] = bool(val) if val is not None else False
            elif isinstance(raw, (list, tuple)):
                view["processes"][name] = any(name in str(x) for x in raw)
            elif isinstance(raw, str):
                view["processes"][name] = name in raw
            else:
                view["processes"][name] = None
        for k in ("planner_boot_s", "planner.boot_s"):
            if _num(_dig(d, k)):
                view["planner_boot_s"] = _dig(d, k)
                break
    pend = os.path.join(inp.home, "logs", "p5_RESTORE_PENDING.txt")
    view["pending_file_present"] = os.path.exists(pend)
    view["hold_heavy_present"] = os.path.exists(os.path.join(inp.home, "tmp", "HOLD_HEAVY"))
    view["hold_created"] = bool(flags.get("hold_created"))
    if view["no_restore"]:
        state = "skipped"
    elif inp.session.get("exit_code") in lib.RESTORE_BAD_EXITS:
        state = "failed"
    elif view["planner_ok"] is True and view["viz_up"] is True and all(v is True for v in view["processes"].values()) and view["processes"]:
        state = "ok"
    elif view["health_json"]:
        state = "failed"                  # health.json exists but does not show a complete, healthy restore
    elif view["step_status"]:
        state = "failed" if view["step_status"] in ("infra_failed", "refused", "interrupted") else "not_run"
    else:
        state = "not_run"
    view["state"] = state
    return view


def _item_thresholds(plan, rid):
    for it in (plan.get("readiness") or {}).get("items") or []:
        if it.get("id") == rid:
            return it.get("thresholds") or {}
    return {}


def _events(inp, cycle_cells, side_cells, restore, boots_cache):
    ev = []
    ov = inp.session.get("owner_start") or {}
    if ov.get("planner_health"):
        ev.append({"kind": "hung_planner", "text": "the owner's planner server was '%s' when the session began%s" % (
            ov.get("planner_health"), (" (last POST /predict %s)" % ov.get("planner_last_predict_utc")) if ov.get("planner_last_predict_utc") else "")})
    tk = inp.first("takedown") or inp.last_attempt("takedown")
    flags = inp.session.get("flags") or {}
    if flags.get("planner_stop_unclean") or (tk and (tk.get("stop") or {}).get("clean") is False):
        ev.append({"kind": "unclean_stop", "text": "the take-down stop of the owner's planner server was NOT clean (event, not scored): "
                                                   "expect a tt-model mesh reset in the stop log"})
    elif tk is not None:
        ev.append({"kind": "takedown", "text": "take-down record: status %s" % tk.get("status")})
    mp = inp.session.get("mesh_prior") or {}
    if mp.get("dirty"):
        ev.append({"kind": "mesh_prior_dirty", "text": "the chip's mesh was already marked dirty by an unclean stop BEFORE the session (%s, %s) and was acknowledged "
                                                       "with --ack-dirty-mesh (event, not scored; the first boot was not retried)" % (
                                                           os.path.basename(mp.get("log") or "?"), mp.get("log_utc") or "?")})
    for c in cycle_cells + side_cells:
        if c["unclean_stop"]:
            ev.append({"kind": "unclean_stop", "text": "%s: the stop of the outgoing server was NOT clean" % c["step_id"]})
        if c["cache_not_warm"]:
            ev.append({"kind": "cache_not_warm", "text": "%s: the JIT cache of %s was not warm at the start" % (c["step_id"], c["to"])})
        if c["lock_waited"]:
            ev.append({"kind": "lock_waited", "text": "%s: waited for the chip lock (lock_wait_s %s): excluded from the pure-swap statistics" % (
                c["step_id"], _fmt(c["segments"].get("lock_wait_s"), 1))})
        if c["late_ready"]:
            ev.append({"kind": "late_ready", "text": "%s: the start call gave up waiting while the boot was still running (phase serving); READY came later" % c["step_id"]})
    for d in inp.discarded():
        ev.append({"kind": "discarded_attempt", "text": "%s attempt %s: %s%s" % (d["step_id"], d["attempt"], d["status"],
                                                                                 (" (%s)" % d["reason"]) if d.get("reason") else "")})
    for e in inp.events:
        if e.get("ev") == "signal":
            ev.append({"kind": "signal", "text": "signal: %s" % (e.get("name") or e.get("text") or json.dumps(e, sort_keys=True)[:160])})
    ev.append({"kind": "restore", "text": "restore outcome: %s (exit code %s)" % (restore["state"], inp.session.get("exit_code"))})
    l1 = inp.session.get("load1_session_start")
    if not _num(l1):
        for c in cycle_cells:
            if _num(c.get("load1_at_start")):
                l1 = c["load1_at_start"]
                break
    if _num(l1):
        ev.append({"kind": "host_load", "text": "1-minute host load at the first recorded start: %.2f" % l1})
    return ev, (l1 if _num(l1) else None)


# ----------------------------------------------------------------------------------------------- readiness
def _R(rid, kind, title, status, detail, evidence=None):
    out = {"id": rid, "kind": kind, "title": title, "status": status, "detail": detail}
    if evidence is not None:
        out["evidence"] = evidence
    return out


def _scope_block(results):
    """The test-pinned statements and the 'what this rehearsal does not say' section, as lines of markdown (shared by
    render_summary and by R14, so that R14 checks what is really printed)."""
    mods = results.get("modules") or {}
    replay = [k for k in lib.MODULES if (mods.get(k) or {}).get("mode") == "replay"]
    integ = [k for k in lib.MODULES if (mods.get(k) or {}).get("mode") == "integrated"]
    lines = []
    lines.append("## How to read the numbers")
    lines.append("")
    lines.append("- " + STATEMENTS["n_per_cell"])
    lines.append("- " + STATEMENTS["one_machine_one_session_not_statistics"])
    lines.append("- " + STATEMENTS["replay_modules_not_integrated"] % (", ".join(replay) or "none", ", ".join(integ) or "none"))
    lines.append("- " + STATEMENTS["bag_lead_in_subtracted_from_swap_estimate"])
    lines.append("- " + STATEMENTS["qb2_and_concurrency_unverified"])
    lines.append("")
    lines.append("## " + STATEMENTS["what_this_rehearsal_does_not_say"])
    lines.append("")
    lines.append("(the section 'what this rehearsal does not say'; it is part of the pre-registered scope)")
    lines.append("")
    for text in DOES_NOT_SAY:
        lines.append("- " + text % {"n": (results.get("meta") or {}).get("n_cycles") or "the cycle count"})
    return lines


_REQUIRED_PHRASES = {
    "n_per_cell": "N per cell",
    "one_machine_one_session_not_statistics": "one machine, one session, not statistics",
    "replay_modules_not_integrated": "replay and not integrated",
    "bag_lead_in_subtracted_from_swap_estimate": "bag lead-in",
    "qb2_and_concurrency_unverified": "QB2 and concurrency are unverified",
    "what_this_rehearsal_does_not_say": "What this rehearsal does not say",
}


def _eval_R1(ctx):
    thr = _item_thresholds(ctx["plan"], "R1")
    need = int(thr.get("min_ok_runs", 3))
    parts, fail = [], []
    for key in ctx["order"]:
        v = ctx["modules"][key]
        parts.append("%s %d ok (%s)" % (key, v["n_ok"], v["mode"]))
        if v["n_ok"] < need:
            fail.append("%s has %d ok node runs, needs %d" % (key, v["n_ok"], need))
    return ("PASS" if not fail else "FAIL"), "; ".join(parts) + ("" if not fail else " | " + "; ".join(fail))


def _eval_R1b(ctx):
    listed = []
    for key in ctx["order"]:
        for r in ctx["modules"][key]["runs"]:
            if r["status"] == "bad_result":
                listed.append({"step_id": r["step_id"], "module": key, "notes": r.get("notes"), "metrics": r.get("metrics")})
    if listed:
        return "FLAG", "%d node run(s) with status bad_result (numbers kept, no retry): %s" % (len(listed), ", ".join(x["step_id"] for x in listed)), listed
    return "PASS", "no node run with status bad_result"


def _eval_R2(ctx):
    thr = _item_thresholds(ctx["plan"], "R2")
    allowed = thr.get("server_devices_allowed") or ["/dev/tenstorrent/0"]
    probs = []
    n_node = 0
    for key in ctx["order"] + ["bevformer-fast"]:
        runs = ctx["modules"][key]["runs"] if key in ctx["modules"] else []
        if key == "bevformer-fast":
            rec = ctx["inp"].first(lib.SIDE_NODE_STEP)
            runs = [{"step_id": lib.SIDE_NODE_STEP, "status": rec.get("status") if rec else None,
                     "gpu_hidden_verdict": (rec.get("gpu_hidden") or {}).get("verdict") if rec else None}] if rec else []
        for r in runs:
            if r["status"] not in lib.COMPLETED_STATUSES:
                continue
            n_node += 1
            if r.get("gpu_hidden_verdict") != "PASS":
                probs.append("%s gpu_hidden %s" % (r["step_id"], r.get("gpu_hidden_verdict") or "missing"))
    if n_node == 0:
        probs.append("no completed node run to judge")
    # servers: inspect.json beside the state copies
    srv_n, srv_missing = 0, []
    inp = ctx["inp"]
    for c in ctx["all_swap_cells"]:
        rec = inp.first(c["step_id"])
        f = ((rec or {}).get("state_new") or {}).get("file")
        d = os.path.dirname(os.path.join(inp.dir, f)) if f else None
        path = os.path.join(d, "inspect.json") if d else None
        data = lib.read_json(path, None) if path else None
        if isinstance(data, list) and data:
            data = data[0]
        summ = ex._inspect_to_summary(data) if isinstance(data, dict) else None
        if rec is not None and isinstance((rec.get("server") or rec.get("server_inspect")), dict) and summ is None:
            summ = ex._inspect_to_summary(rec.get("server") or rec.get("server_inspect"))
        if summ is None:
            srv_missing.append(c["step_id"])
            continue
        srv_n += 1
        devs = [x for x in (summ.get("devices") or []) if x]
        if summ.get("device_requests"):
            probs.append("%s: the server has DeviceRequests" % c["step_id"])
        if sorted(devs) != sorted(allowed):
            probs.append("%s: the server devices are %s, allowed only %s" % (c["step_id"], devs, allowed))
    if srv_missing:
        probs.append("no server inspect evidence (serve/<container>.<t_spawn>/inspect.json) for: %s" % ", ".join(srv_missing))
    if srv_n == 0 and not srv_missing:
        probs.append("no server start to judge")
    detail = "%d node run(s) judged, %d server start(s) with inspect evidence" % (n_node, srv_n)
    return ("PASS" if not probs else "FAIL"), detail + ("" if not probs else " | " + "; ".join(probs[:8]) + ("; ..." if len(probs) > 8 else ""))


def _cell_ok_for_start(c, fields):
    return c["status"] == "ok" and all(_num(c["segments"].get(f)) for f in fields)


def _eval_R3(ctx):
    thr = _item_thresholds(ctx["plan"], "R3")
    min_starts = int(thr.get("min_starts", 3))
    min_stops = thr.get("min_stops") or {}
    sfields = thr.get("start_fields") or ["start_to_health_s", "start_cli_s", "first_request_s", "swap_total_s"]
    stopf = thr.get("stop_fields") or ["chip_release_s"]
    stepf = thr.get("stepwise_stop_fields") or ["server_stop_s"]
    limit = float(thr.get("health_vs_serve_end_limit_s", 4.0))
    min_frac = float(thr.get("health_vs_serve_end_min_fraction", 0.9))
    min_t2 = int(thr.get("min_cells_swap_to_node_ready", 3))
    cycle_cells, side = ctx["cycle_cells"], ctx["side_cells"]
    fail, parts = [], []
    for key in ctx["order"]:
        mine = [c for c in cycle_cells if c["to"] == key]
        starts = [c for c in mine if _cell_ok_for_start(c, sfields)]
        stops_cells = [c for c in mine if c["kind"] == "swap" and c["status"] == "ok"]
        if key == "bevformer":
            stops_cells = stops_cells + [c for c in side if c["status"] == "ok"]
        stops_ok = [c for c in stops_cells if all(_num(c["segments"].get(f)) for f in stopf)]
        need_stops = int(min_stops.get(key, min_starts))
        t2 = [c for c in mine if c["status"] == "ok" and _num(c["node"].get("swap_to_node_ready_s"))]
        parts.append("%s: %d starts, %d stops, %d cells with swap_to_node_ready_s" % (key, len(starts), len(stops_ok), len(t2)))
        if len(starts) < min_starts:
            fail.append("%s has %d complete starts (%s), needs %d" % (key, len(starts), "+".join(sfields), min_starts))
        if len(stops_ok) < need_stops:
            fail.append("%s has %d stops with %s, needs %d" % (key, len(stops_ok), "+".join(stopf), need_stops))
        if len(stops_ok) < len(stops_cells):
            fail.append("%s: %d recorded stop(s) without %s" % (key, len(stops_cells) - len(stops_ok), "+".join(stopf)))
        for c in mine:
            if c["status"] == "ok" and c["via"] == "steps" and c["kind"] == "swap" and not all(_num(c["segments"].get(f)) for f in stepf):
                fail.append("%s: stepwise stop without %s" % (c["step_id"], "+".join(stepf)))
        if len(t2) < min_t2:
            fail.append("%s has %d cells with swap_to_node_ready_s, needs %d" % (key, len(t2), min_t2))
    allc = cycle_cells + side
    cc_ok = len([c for c in allc if _num(c["cross_check"]["health_vs_serve_end_s"]) and abs(c["cross_check"]["health_vs_serve_end_s"]) <= limit])
    frac = (cc_ok / float(len(allc))) if allc else 0.0
    if frac < min_frac:
        fail.append("health_vs_serve_end_s within %.1f s in %d of %d cells (%.0f %%), needs %.0f %%" % (limit, cc_ok, len(allc), 100 * frac, 100 * min_frac))
    defs = ctx["definitions"]
    missing_defs = [n for n in HEADLINE_SEGMENTS if not defs.get(n)]
    if missing_defs:
        fail.append("definition text missing for %s" % ", ".join(missing_defs))
    warm = ctx["warm"]
    warm_ok = True
    inp = ctx["inp"]
    dev_warm = any("warm" in d.lower() for d in inp.deviations)
    for key in ctx["order"]:
        spec = (inp.plan.get("modules") or {}).get(key, {}).get("spec") or key
        w = warm.get(spec)
        if w is None:
            if not dev_warm:
                warm_ok = False
                fail.append("no warm record for %s and no deviation line about warm" % key)
        elif w.get("status") == "ok":
            continue
        elif w.get("skipped") and (w.get("skip_reason") or ctx["warm_skipped"].get(spec) or dev_warm):
            continue
        elif dev_warm:
            continue
        else:
            warm_ok = False
            fail.append("warm of %s is %s with no recorded skip reason" % (key, w.get("status")))
    lw = ctx["swaps"].get("lock_waited_cells") or []
    detail = "; ".join(parts) + "; health_vs_serve_end %d/%d; warm %s" % (cc_ok, len(allc), "ran or skipped with a reason" if warm_ok else "INCOMPLETE")
    if lw:
        detail += "; lock-waited cells (listed, excluded from the pure statistics): %s" % ", ".join(lw)
    if fail:
        detail += " | " + "; ".join(fail[:8]) + ("; ..." if len(fail) > 8 else "")
    return ("PASS" if not fail else "FAIL"), detail


def _required_fields_key(module, mode):
    if module == "centerpoint":
        return "centerpoint_replay" if mode == "replay" else "centerpoint_integrated"
    return module


def _eval_R4(ctx):
    thr = _item_thresholds(ctx["plan"], "R4")
    need = int(thr.get("min_ok_runs", 3))
    req_all = thr.get("required_fields") or {}
    fail, parts = [], []
    for key in ctx["order"]:
        v = ctx["modules"][key]
        req = req_all.get(_required_fields_key(key, v["mode"])) or []
        complete = [r for r in v["runs"] if r["status"] == "ok" and all(_dig(r, p) is not None for p in req)]
        parts.append("%s %d/%d ok runs with all %d named fields" % (key, len(complete), v["n_ok"], len(req)))
        if len(complete) < need:
            miss = sorted(set(p for r in v["runs"] if r["status"] == "ok" for p in req if _dig(r, p) is None))
            fail.append("%s: %d complete runs, needs %d%s" % (key, len(complete), need, (" (null: %s)" % ", ".join(miss)) if miss else ""))
    return ("PASS" if not fail else "FAIL"), "; ".join(parts) + ("" if not fail else " | " + "; ".join(fail))


def _call_console_text(inp, rec, call):
    """The console text of ONE call of a step record (console/<step>.a<n>.txt holds one '+0.000 # call NAME' block per call), else None."""
    path = call.get("console") or "console/%s.a%s.txt" % (rec.get("step_id"), rec.get("attempt"))
    text = _read_text(os.path.join(inp.dir, path))
    if not text:
        return None
    if not re.search(r"(?m)^\+0\.000 # call ", text):
        return text                                               # no call markers: the file is the one call
    pick = None
    for b in re.split(r"(?m)^(?=\+0\.000 # call )", text):
        if re.match(r"\+0\.000 # call %s " % re.escape(call.get("name") or "-"), b):
            pick = b
    return pick


def _stop_checks(ctx):
    """[(step_id, problems list, docker evidence text, sources text)] of every recorded stop (swap cells, side swap, final.stop).

    The post-stop [ ok ] / [FAIL] lines and 'NOT clean' of ttserve go to the CONSOLE of the down call and are not in the copied stop log
    (that log is only the output of `tt-model stop`), so the verdict reads three sources: the stop log, the harness's own post-stop
    verdict (stop.verified: container_gone, fail_lines) and the console of the down (or switch) call. At least one of them must have
    been read; the detail says which ones were."""
    inp = ctx["inp"]
    out = []
    recs = []
    for c in ctx["all_swap_cells"]:
        rec = inp.first(c["step_id"])
        if rec is not None and rec.get("kind") == "swap" and isinstance(rec.get("from"), dict) and rec.get("from"):
            recs.append(rec)
    fin = inp.first(lib.FINAL_STOP_STEP)
    if fin is not None:
        recs.append(fin)
    for rec in recs:
        probs = []
        st_old = rec.get("state_old") or {}
        phase = st_old.get("phase")
        t_exit = st_old.get("t_exit")
        f = st_old.get("file")
        if f and (phase is None or t_exit is None):
            s = lib.read_state(os.path.join(inp.dir, f))
            if s:
                phase = phase or s.get("phase")
                t_exit = t_exit if t_exit is not None else lib.state_float(s, "t_exit")
        if rec.get("kind") == "stop" and phase is None:
            st_new = rec.get("state") or rec.get("state_after") or {}
            phase, t_exit = st_new.get("phase"), st_new.get("t_exit")
            f2 = st_new.get("file")
            if f2 and (phase is None or t_exit is None):
                s2 = lib.read_state(os.path.join(inp.dir, f2))
                if s2:
                    phase = phase or s2.get("phase")
                    t_exit = t_exit if t_exit is not None else lib.state_float(s2, "t_exit")
        if phase != "exited":
            probs.append("state phase is %r, not exited" % phase)
        if not _num(t_exit) and not (isinstance(t_exit, str) and t_exit.strip()):
            probs.append("the state file has no t_exit")
        stop = rec.get("stop") or {}
        read = []
        logf = stop.get("log") or rec.get("log")
        text = _read_text(os.path.join(inp.dir, logf)) if logf else None
        if text is not None:
            read.append("stop log")
            facts = lib.parse_stop_text(text)
            if facts["fail_lines"] or facts["still_alive"]:
                probs.append("the stop log has [FAIL] line(s): %s" % "; ".join(
                    ["%s %s" % (a, b) for a, b in facts["fail_lines"][:3]] + list(facts["still_alive"][:2])))
        ver = stop.get("verified") if isinstance(stop.get("verified"), dict) else None
        fl = stop.get("fail_lines")
        if ver is not None or isinstance(fl, list):
            read.append("recorded post-stop verdict")
            lines = (ver or {}).get("fail_lines") if ver is not None and ver.get("fail_lines") is not None else fl
            if lines:
                probs.append("the post-stop check recorded [FAIL] line(s): %s" % "; ".join(
                    " ".join(str(x) for x in (ln if isinstance(ln, (list, tuple)) else [ln])).strip() for ln in lines[:3]))
            if ver is not None and ver.get("container_gone") is False:
                probs.append("the post-stop check says the container is not gone")
        con_seen = False
        for call in rec.get("calls") or []:
            if not isinstance(call, dict) or call.get("name") not in ("down", "switch"):
                continue
            ctext = _call_console_text(inp, rec, call)
            if ctext is None:
                continue
            con_seen = True
            cfacts = lib.parse_stop_text(ctext)
            if cfacts["fail_lines"] or cfacts["still_alive"]:
                probs.append("the console of the %s call has [FAIL] line(s): %s" % (call.get("name"), "; ".join(
                    ["%s %s" % (a, b) for a, b in cfacts["fail_lines"][:3]] + list(cfacts["still_alive"][:2]))))
            if cfacts["clean"] is False:
                probs.append("the console of the %s call says the stop was NOT clean" % call.get("name"))
        if con_seen:
            read.append("console of the down call")
        if not read:
            probs.append("no stop evidence could be read (no stop log, no recorded post-stop verdict, no console of the down call)")
        docker = "inferred from the next successful start (the ttserve pre-flight refuses a second tt-model-* container)"
        after = stop.get("tt_model_containers_after")
        if isinstance(after, (list, tuple)) and rec.get("via") == "switch":
            # `switch` stops the old server AND starts the new one in one call: the list is taken after both, so the incoming
            # container is expected there; only another tt-model-* container would be a leftover
            incoming = (rec.get("to") or {}).get("container")
            after = [x for x in after if x != incoming]
        if isinstance(after, (list, tuple)):
            docker = "docker listed %d tt-model-* container(s) after the stop%s" % (
                len(after), " (the incoming server of the switch left out)" if rec.get("via") == "switch" else "")
            if after:
                probs.append("docker still shows tt-model-* container(s): %s" % ", ".join(str(x) for x in after))
        elif stop.get("docker_no_tt_model") is True:
            docker = "docker showed no tt-model-* container after the stop (recorded)"
        elif stop.get("docker_no_tt_model") is False:
            docker = "docker showed a tt-model-* container after the stop"
            probs.append(docker)
        out.append((rec.get("step_id"), probs, docker, ", ".join(read) if read else "none"))
    return out


def _eval_R5(ctx):
    checks = _stop_checks(ctx)
    if not checks:
        return "FAIL", "no recorded stop to verify"
    bad = [(sid, p) for sid, p, _d, _r in checks if p]
    kinds = sorted(set(d for _s, _p, d, _r in checks))
    srcs = sorted(set(x.strip() for _s, _p, _d, r in checks for x in r.split(",") if x.strip() and x.strip() != "none"))
    detail = ("%d stop(s) checked (state phase=exited with t_exit, no [FAIL] line in %s); docker evidence: %s"
              % (len(checks), " / ".join(srcs) if srcs else "no readable source", " | ".join(kinds)))
    if bad:
        detail += " | problems: " + "; ".join("%s: %s" % (sid, ", ".join(p)) for sid, p in bad[:6])
    return ("PASS" if not bad else "FAIL"), detail


def _eval_R5b(ctx):
    listed = []
    inp = ctx["inp"]
    for c in ctx["all_swap_cells"]:
        rec = inp.first(c["step_id"]) or {}
        logf = (rec.get("stop") or {}).get("log")
        text = _read_text(os.path.join(inp.dir, logf)) if logf else None
        facts = lib.parse_stop_text(text) if text else {}
        con_unclean = False                  # 'NOT clean' is printed by ttserve to the console of the down call, not into the stop log
        for call in rec.get("calls") or []:
            if isinstance(call, dict) and call.get("name") in ("down", "switch"):
                ctext = _call_console_text(inp, rec, call)
                if ctext and lib.parse_stop_text(ctext).get("clean") is False:
                    con_unclean = True
        if c["unclean_stop"] or con_unclean or facts.get("clean") is False or facts.get("mesh_reset_lines"):
            listed.append({"step_id": c["step_id"], "log": logf, "clean": False if con_unclean else facts.get("clean"),
                           "mesh_reset_lines": (facts.get("mesh_reset_lines") or [])[:3]})
    if listed:
        return "FLAG", "%d stop(s) NOT clean or with a tt-model mesh reset during the cycles: %s (stop log attached)" % (len(listed), ", ".join(x["step_id"] for x in listed)), listed
    return "PASS", "no 'NOT clean' stop and no tt-model mesh reset during the cycles (the take-down stop of the owner's planner is an event, not scored)"


def _eval_R6(ctx):
    thr = _item_thresholds(ctx["plan"], "R6")
    gap_max = float(thr.get("gap_swap_to_node_max_s", 5.0))
    loaded = [c["step_id"] for c in ctx["cycle_cells"] + ctx["side_cells"] if c["load_high"]]
    for key in ctx["order"]:
        for r in ctx["modules"][key]["runs"]:
            if r.get("load_high") and r["step_id"] not in loaded:
                loaded.append(r["step_id"])
    gaps = [(c["step_id"], c["node"]["gap_swap_to_node_s"]) for c in ctx["cycle_cells"] + ctx["side_cells"]
            if _num(c["node"].get("gap_swap_to_node_s")) and c["node"]["gap_swap_to_node_s"] > gap_max]
    if loaded or gaps:
        bits = []
        if loaded:
            bits.append("%d cell(s) with load_high (1-minute load >= %.1f at start): %s" % (len(loaded), ctx["max1"], ", ".join(loaded)))
        if gaps:
            bits.append("%d operator gap(s) above %.0f s (T2 is not driver-continuous): %s" % (
                len(gaps), gap_max, ", ".join("%s %.1f s" % g for g in gaps)))
        return "FLAG", "; ".join(bits), {"load_high": loaded, "gaps": gaps}
    return "PASS", "no cell with load_high and no operator gap above %.0f s" % gap_max


def _eval_R7(ctx):
    thr = _item_thresholds(ctx["plan"], "R7")
    lim = float(thr.get("max_over_min", 1.5))
    over, parts = [], []
    for key in ctx["order"]:
        b = (ctx["boots"].get(key) or {}).get("start_to_health_s") or {}
        r = b.get("max_over_min")
        c1 = b.get("cycle1")
        parts.append("%s: max/min %s, cycle 1 %s s" % (key, _fmt(r, 2), _fmt(c1, 1)))
        if r is not None and r > lim:
            over.append("%s %.2f" % (key, r))
    if over:
        return "FLAG", "start_to_health_s max/min above %.1f: %s | %s" % (lim, ", ".join(over), "; ".join(parts)), over
    return "PASS", "max/min of start_to_health_s <= %.1f for every module with 2 or more cells | %s" % (lim, "; ".join(parts))


def _eval_R8(ctx):
    thr = _item_thresholds(ctx["plan"], "R8")
    lo, hi = (thr.get("warm_assumption_s") or [9, 13])[:2]
    parts = []

    def klass(x):
        if x is None:
            return NOT_MEASURED
        return "confirmed" if lo <= x <= hi else ("above" if x > hi else "below")
    for key in ctx["order"]:
        spec = (ctx["inp"].plan.get("modules") or {}).get(key, {}).get("spec") or key
        w = (ctx["warm"].get(spec) or {}).get("ready_s")
        s = (ctx["boots"].get(key) or {}).get("start_to_health_s") or {}
        med = s.get("median")
        parts.append("%s: warm-pass ready_s %s (%s), cycle start_to_health_s median %s (%s)" % (key, _fmt(w, 1), klass(w), _fmt(med, 1), klass(med)))
    return "INFO", "against the PLAN assumption 'design the swap scene on warm %s-%s s' (%s): %s. The owner decides the swap-scene design." % (
        lo, hi, thr.get("assumption_source", "PLAN.md"), "; ".join(parts))


def _eval_R9(ctx):
    thr = _item_thresholds(ctx["plan"], "R9")
    fields = thr.get("required_fields") or ["chip_release_s", "start_to_health_s", "swap_total_s"]
    inp = ctx["inp"]
    cache_note = (inp.plan.get("side_swap") or {}).get("cache_note") or ""
    if not inp.side_swap_planned():
        dev = [d for d in inp.deviations if "side" in d.lower()]
        if dev:
            return "PASS", "--side-swap no with a deviation line: %s" % dev[0]
        return "FAIL", "--side-swap no without a deviation line about it"
    side = ctx["side_cells"]
    if not side:
        return "FAIL", "no completed side swap record (%s)" % lib.SIDE_SWAP_STEP
    c = side[0]
    probs = []
    if c["via"] != "switch":
        probs.append("the side swap was made via %r, not switch" % c["via"])
    miss = [f for f in fields if not _num(c["segments"].get(f))]
    if miss:
        probs.append("null: %s" % ", ".join(miss))
    node = inp.first(lib.SIDE_NODE_STEP)
    if node is None:
        probs.append("no completed node run after the side swap")
    detail = "N=1 via switch: swap_total_s %s s, chip_release_s %s s, start_to_health_s %s s; node run %s. %s" % (
        _fmt(c["segments"].get("swap_total_s"), 1), _fmt(c["segments"].get("chip_release_s"), 1), _fmt(c["segments"].get("start_to_health_s"), 1),
        node.get("status") if node else "missing", cache_note)
    return ("PASS" if not probs else "FAIL"), detail + ("" if not probs else " | " + "; ".join(probs))


def _verb_of(argv):
    """('warm'|'up'|'down'|'switch'|'launch'|..., flags set, positional list) of an autoware_tt.py call, else (None, ..)."""
    if not isinstance(argv, list) or not any(str(a).endswith("autoware_tt.py") for a in argv):
        return None, set(), []
    i = [k for k, a in enumerate(argv) if str(a).endswith("autoware_tt.py")][0] + 1
    rest = [str(a) for a in argv[i:]]
    if "--" in rest:
        rest = rest[:rest.index("--")]
    toks, k = [], 0
    while k < len(rest):
        a = rest[k]
        if a in ("--layout", "--set", "--config"):
            k += 2
            continue
        if a in ("--json", "--dry-run", "--no-color", "-q"):
            k += 1
            continue
        toks.append(a)
        k += 1
    if not toks:
        return None, set(), []
    verb = toks[0]
    flags = set(t for t in toks[1:] if t.startswith("-"))
    pos = [t for t in toks[1:] if not t.startswith("-")]
    return verb, flags, pos


def _console_block(inp, step_id, attempt, call_name, tail=6):
    text = _read_text(os.path.join(inp.dir, "console", "%s.a%s.txt" % (step_id, attempt)))
    if not text:
        return None
    blocks = re.split(r"(?m)^(?=\+0\.000 # call )", text)
    pick = None
    for b in blocks:
        if re.match(r"\+0\.000 # call %s " % re.escape(call_name or "-"), b):
            pick = b
    if pick is None:
        pick = text
    lines = [ln for ln in pick.splitlines() if ln.strip() and not ln.split(" ", 1)[-1].startswith("# ")]
    return "\n".join(lines[-tail:])


def _eval_R10(ctx):
    inp = ctx["inp"]
    seen = {}
    defects = []
    ledger_calls = []
    for e in inp.events:
        if e.get("ev") != "call":
            continue
        argv = e.get("argv")
        verb, flags, pos = _verb_of(argv)
        if verb is None:
            ledger_calls.append(e)
            continue
        if verb == "down":
            label = "down --include-foreign" if "--include-foreign" in flags else "down"
        elif verb == "up":
            label = "up --no-request" if "--no-request" in flags else "up"
        elif verb == "launch":
            label = "launch %s" % (pos[0] if pos else "?")
        else:
            label = verb
        rc = e.get("rc")
        seen.setdefault(label, []).append(rc)
        # exit 1 is a documented, normal answer of two verbs: `launch` (the sim ran and the scenario was bad) and `cache-check`
        # (at least one model is not WARM: the pre-check of every warm step answers 1 until all five caches are WARM).
        normal = rc == 0 or (verb in ("launch", "cache-check") and rc == 1)
        if not normal and verb in lib.CLI_VERBS:
            name = (e.get("id") or "").split(".")[-1]
            defects.append({"id": e.get("id"), "rc": rc, "argv": lib.shell_line(argv),
                            "text": _console_block(inp, e.get("step_id"), e.get("attempt"), name)})
        ledger_calls.append(e)
    thr = _item_thresholds(ctx["plan"], "R10")
    verbs = thr.get("verbs") or ["warm", "down --include-foreign", "up --no-request", "up", "down", "switch", "launch planning", "launch logging"]
    miss = []
    notes = []
    all_warm_skipped = all((ctx["warm"].get((inp.plan.get("modules") or {}).get(k, {}).get("spec") or k) or {}).get("skipped") for k in ctx["order"])
    cache_check_seen = any(_verb_of(e.get("argv"))[0] == "cache-check" for e in ledger_calls)
    for v in verbs:
        rcs = seen.get(v) or []
        if any(rc == 0 or (v.startswith("launch") and rc == 1) for rc in rcs):
            continue
        if v == "warm" and (all_warm_skipped and cache_check_seen or any("warm" in d.lower() for d in inp.deviations)):
            notes.append("warm skipped with the pre-check (cache-check) recorded")
            continue
        if v == "down --include-foreign" and any(("ttserve.sh stop" in d or "single fallback" in d or "defect candidate" in d.lower()) for d in inp.deviations):
            notes.append("down --include-foreign replaced by the recorded single ttserve fallback")
            continue
        if v == "switch" and not inp.side_swap_planned():
            notes.append("switch not run: --side-swap no")
            continue
        if v == "launch logging" and inp.cp_node == "replay":
            notes.append("launch logging replaced by the CenterPoint replay (recorded)")
            continue
        miss.append("%s (%s)" % (v, ("rc %s" % ",".join(str(r) for r in rcs)) if rcs else "never ran"))
    detail = "verbs seen in the ledger: %s" % ", ".join("%s x%d" % (k, len(v)) for k, v in sorted(seen.items()))
    if notes:
        detail += " | " + "; ".join(notes)
    if defects:
        detail += " | Phase 4 defect candidate(s): " + "; ".join("%s rc %s" % (d["id"], d["rc"]) for d in defects)
    if miss:
        detail += " | not run for real: " + ", ".join(miss)
    return ("PASS" if not miss else "FAIL"), detail, {"defect_candidates": defects, "seen": dict((k, v) for k, v in seen.items())}


def _eval_R11(ctx):
    r = ctx["restore"]
    inp = ctx["inp"]
    thr = _item_thresholds(ctx["plan"], "R11")
    bad_codes = set(thr.get("bad_exit_codes") or lib.RESTORE_BAD_EXITS)
    probs = []
    code = inp.session.get("exit_code")
    if r["no_restore"]:
        dev = [d for d in inp.deviations if "no-restore" in d.lower() or "no restore" in d.lower() or "restore" in d.lower()]
        if dev:
            return "PASS", "--no-restore with the reason in deviations.txt: %s" % dev[0]
        return "FAIL", "--no-restore without a reason in deviations.txt"
    if code in bad_codes:
        probs.append("exit code %s" % code)
    if r["planner_ok"] is not True:
        probs.append("restore/health.json does not show the planner server /health ok (%s)" % ("not recorded" if r["planner_ok"] is None else "not ok"))
    if r["viz_up"] is not True:
        probs.append("ttaw-aw-viz is not shown as Up (%s)" % ("not recorded" if r["viz_up"] is None else "not up"))
    for name, v in sorted(r["processes"].items()):
        if v is not True:
            probs.append("process %s %s" % (name, "not recorded" if v is None else "missing"))
    if not r["processes"]:
        probs.append("no viz process list in restore/health.json")
    if r["pending_file_present"]:
        probs.append("p5_RESTORE_PENDING.txt is still present")
    if r["hold_created"] and r["hold_heavy_present"]:
        probs.append("HOLD_HEAVY (created by this session) is still present")
    if not r["restore_done"]:
        probs.append("session flag restore_done is not set")
    left = [c for c in _as_list(_dig(lib.read_json(os.path.join(inp.dir, "restore", "health.json"), {}) or {}, "node_containers_left")) if c]
    if left:
        probs.append("node/replay container(s) left: %s" % ", ".join(str(x) for x in left))
    drift = (inp.session.get("chain_pins") or {}).get("drift") or []
    if drift:
        probs.append("chain drift: %s" % ", ".join(drift[:4]))
    git = inp.session.get("git") or {}
    after = git.get("dirty_after")
    note = ""
    if isinstance(after, list):
        new = sorted(set(after) - set(git.get("dirty") or []))
        if new:
            probs.append("new file(s) inside the repo from the session: %s" % ", ".join(new[:4]))
    else:
        note = "; 'nothing new inside the repo' is not recorded in session.json (git.dirty_after): covered by the chain pins only"
    detail = "restore %s; planner boot %s s%s" % (r["state"], _fmt(r["planner_boot_s"], 1), note)
    detail += " | OWNER ACTION NEEDED (information): set 2D Pose Estimate and 2D Goal Pose, press AUTO; owner-added buses and pedestrians are gone"
    return ("PASS" if not probs else "FAIL"), detail + ("" if not probs else " | " + "; ".join(probs[:8]))


def _verify_rows(res):
    """(ok, failing list of text, n_checks) from what ttaw_dashboard.verify returned.

    The real function returns [(ok, what, detail)], one row per check, PASSING rows included: only the rows with ok False are problems.
    Older shapes are still understood: (ok, [problems]), a plain list of problems (empty = ok) and a bool."""
    rows = isinstance(res, (list, tuple)) and len(res) > 0 and all(
        isinstance(r, (list, tuple)) and len(r) == 3 and isinstance(r[0], bool) for r in res)
    if rows:
        failing = ["%s%s" % (r[1], (" (%s)" % r[2]) if r[2] else "") for r in res if not r[0]]
        return not failing, failing, len(res)
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool) and isinstance(res[1], (list, tuple)):
        return bool(res[0]), [str(p) for p in res[1]], None
    if isinstance(res, list):
        return not res, [str(p) for p in res], None
    return bool(res), [], None


def _render_dashboard_in_memory(ctx, dash):
    """The page ttaw_dashboard would write for THIS session, rendered from the in-memory results (no file is written)."""
    import argparse
    args = argparse.Namespace(reference=None, plan=ctx["inp"].plan_path, config=None, results=None, commit=None)
    base = dash.load_inputs(args, "en")
    stub = json.loads(json.dumps(ctx["results_stub"]))        # a copy: the renderer must not touch the real results
    page_ctx = dash.Ctx(base.ref, stub, base.plan, base.cfg1, base.cfg2, "en", base.tx, None, base.hashes)
    return dash.render_page(page_ctx)


def _eval_R12(ctx):
    """R12: the dashboard draft exists and ttaw_dashboard --verify passes.

    S/dashboard.html (or ctx['dashboard_path']) is verified when it exists. When it does not exist yet, the page is rendered in memory
    from this report's own results and verified the same way: so the FIRST report can already reach its final verdict and
    results.json / readiness.json / summary.md of the evidence directory need no second pass (the `dashboard` verb writes the same page
    from that results.json)."""
    inp = ctx["inp"]
    path = ctx.get("dashboard_path") or os.path.join(inp.dir, "dashboard.html")
    try:
        import importlib
        dash = importlib.import_module("ttaw_dashboard")
    except Exception as exc:                                 # the dashboard lane may not be importable here
        return "FAIL", "ttaw_dashboard could not be imported to verify the dashboard: %s" % exc
    verify = getattr(dash, "verify", None)
    if not callable(verify):
        return "FAIL", "ttaw_dashboard has no verify function"
    if os.path.isfile(path):
        text = _read_text(path, 64 * 1024 * 1024)
        if text is None:
            return "FAIL", "dashboard.html exists but cannot be read"
        what = "dashboard.html in the session directory"
    else:
        try:
            text = _render_dashboard_in_memory(ctx, dash)
        except Exception as exc:                             # noqa: BLE001  fail closed
            return "FAIL", "dashboard.html is not in the session directory and ttaw_dashboard could not render it from the results: %s: %s" % (
                type(exc).__name__, exc)
        what = "dashboard rendered in memory from this session's results (dashboard.html not written yet; the `dashboard` verb writes the same page)"
    try:
        res = verify(text)
    except Exception as exc:                                 # noqa: BLE001
        return "FAIL", "ttaw_dashboard verify raised: %s: %s" % (type(exc).__name__, exc)
    if res is None or (isinstance(res, (list, tuple)) and len(res) == 0):
        return "FAIL", "ttaw_dashboard verify returned no checks"
    ok, failing, n = _verify_rows(res)
    if ok:
        return "PASS", "%s verified by ttaw_dashboard%s" % (what, (": %d checks, 0 failed" % n) if n else "")
    return "FAIL", "%s: ttaw_dashboard verify failed %s: %s" % (
        what, ("%d of %d check(s)" % (len(failing), n)) if n else "check(s)", "; ".join(failing[:5]))


def _readme_fingerprint():
    text = _read_text(os.path.join(lib.repo_root(), "docs", "phase5", "README.md"))
    if not text:
        return None
    m = re.search(r"READINESS_FINGERPRINT[^0-9a-fA-F]{0,40}([0-9a-f]{16})", text)
    return m.group(1) if m else None


def _eval_R13(ctx):
    inp = ctx["inp"]
    probs = []
    rec_sha = (inp.session.get("plan") or {}).get("sha256")
    if not rec_sha:
        probs.append("session.json records no plan sha256")
    elif rec_sha != inp.plan_sha:
        probs.append("the plan sha256 differs from the one recorded at session-begin")
    fp = lib.readiness_fingerprint(inp.plan)
    rec_fp = (inp.session.get("plan") or {}).get("readiness_fingerprint")
    if rec_fp and rec_fp != fp:
        probs.append("readiness fingerprint %s differs from the recorded %s" % (fp, rec_fp))
    rd_fp = _readme_fingerprint()
    if rd_fp and rd_fp != fp:
        probs.append("readiness fingerprint %s differs from the one printed in docs/phase5/README.md (%s)" % (fp, rd_fp))
    drift = (inp.session.get("chain_pins") or {}).get("drift") or []
    if drift:
        unexplained = [p for p in drift if not any(p in d for d in inp.deviations)]
        if unexplained:
            probs.append("chain pin(s) changed during the session and not in deviations.txt: %s" % ", ".join(unexplained[:4]))
    if (inp.session.get("chain_pins") or {}).get("after") is None:
        probs.append("chain pins were not re-checked at the end (chain_pins.after is empty)")
    if inp.fake or inp.fixture:
        probs.append("a fake or fixture flag is set")
    planned = lib.planned_steps(inp.plan, inp.settings.get("cycles"), inp.side_swap_planned())
    dev_warm = any("warm" in d.lower() for d in inp.deviations)
    missing = []
    for st in planned:
        sid = st["step_id"]
        recs = inp.by_step.get(sid) or []
        if recs:
            if inp.first(sid) is None and not any(r.get("status") == "not_run" and (r.get("reasons") or {}).get("not_run") for r in recs):
                missing.append("%s (no completed attempt, last %s)" % (sid, recs[-1].get("status")))
            continue
        if st["kind"] == "warm" and dev_warm:
            continue
        missing.append("%s (no record)" % sid)
    if missing:
        probs.append("planned step(s) without a record or an explicit not_run with a reason: %s" % "; ".join(missing[:6]) + ("; ..." if len(missing) > 6 else ""))
    if inp.session.get("t_exclusive_start") is None or inp.session.get("t_exclusive_end") is None:
        probs.append("exclusive-use time is not recorded")
    if inp.read_problems:
        probs.append("%d step file(s) could not be read" % len(inp.read_problems))
    mins = ctx["meta"].get("exclusive_minutes")
    detail = "plan sha %s..., readiness fingerprint %s, %d deviation line(s), exclusive chip use %s minutes" % (
        inp.plan_sha[:12], fp, len(inp.deviations), _fmt(mins, 1))
    return ("PASS" if not probs else "FAIL"), detail + ("" if not probs else " | " + "; ".join(probs))


def _eval_R14(ctx):
    thr = _item_thresholds(ctx["plan"], "R14")
    block = "\n".join(_scope_block(ctx["results_stub"]))
    probs = []
    for key in thr.get("required_statements") or list(_REQUIRED_PHRASES):
        phrase = _REQUIRED_PHRASES.get(key)
        if phrase is None:
            probs.append("unknown required statement %s" % key)
        elif phrase.lower() not in block.lower():
            probs.append("statement %s ('%s') is not printed" % (key, phrase))
    if not DOES_NOT_SAY:
        probs.append("the 'what this rehearsal does not say' section is empty")
    return ("PASS" if not probs else "FAIL"), ("the scope statements and the 'what this rehearsal does not say' section are printed in summary.md" if not probs else "; ".join(probs))


_EVAL = {"R1": _eval_R1, "R1b": _eval_R1b, "R2": _eval_R2, "R3": _eval_R3, "R4": _eval_R4, "R5": _eval_R5, "R5b": _eval_R5b,
         "R6": _eval_R6, "R7": _eval_R7, "R8": _eval_R8, "R9": _eval_R9, "R10": _eval_R10, "R11": _eval_R11, "R12": _eval_R12,
         "R13": _eval_R13, "R14": _eval_R14}


def evaluate_readiness(ctx):
    """The readiness block: items with status, the verdict, the failed ids. fake or fixture: nothing is evaluated."""
    inp = ctx["inp"]
    rd = inp.plan.get("readiness") or {}
    items_plan = rd.get("items") or []
    fp = lib.readiness_fingerprint(inp.plan)
    out_items = []
    fake = inp.fake or inp.fixture
    for it in items_plan:
        rid, kind = it.get("id"), it.get("kind")
        title = it.get("title")
        if fake:
            out_items.append(_R(rid, kind, title, "NOT_EVALUATED", "a fake or fixture session evaluates no item"))
            continue
        if kind == "DECISION":
            dec = it.get("decider")
            out_items.append(_R(rid, kind, title, "DECISION", ("needs a named person: " + dec) if dec else "no decider named in the plan"))
            if not dec:
                out_items[-1]["status"] = "FAIL"
            continue
        fn = _EVAL.get(rid)
        if fn is None:
            out_items.append(_R(rid, kind, title, "FAIL", "no evaluator for this item"))
            continue
        try:
            res = fn(ctx)
        except Exception as exc:                              # fail closed: an evaluator error is a failed item
            out_items.append(_R(rid, kind, title, "FAIL", "evaluation error: %s: %s" % (type(exc).__name__, exc)))
            continue
        status, detail = res[0], res[1]
        evidence = res[2] if len(res) > 2 else None
        if kind == "MECH" and status not in ("PASS", "FAIL"):
            status = "FAIL"
        out_items.append(_R(rid, kind, title, status, detail, evidence))
    failed = [i["id"] for i in out_items if i["kind"] == "MECH" and i["status"] == "FAIL"]
    failed += [i["id"] for i in out_items if i["kind"] == "DECISION" and i["status"] == "FAIL"]
    flags = [i["id"] for i in out_items if i["kind"] == "FLAG" and i["status"] == "FLAG"]
    if fake:
        verdict = "NOT EVALUATED (fake)"
    elif ctx["meta"].get("plan_changed"):
        verdict = "PLAN CHANGED AFTER SESSION BEGAN"
    elif failed:
        verdict = "NOT READY"
    elif flags:
        verdict = "READY WITH FLAGS"
    else:
        verdict = "READY"
    return {"fingerprint": fp, "items": out_items, "verdict": verdict, "failed": failed, "flags_raised": flags,
            "scope_sentence": rd.get("scope_sentence"), "readiness_meaning": rd.get("readiness_meaning")}


# ----------------------------------------------------------------------------------------------- build
def build(session_dir, plan_path=None, home=None):
    """The results dict (ttaw-p5-results/1) of one session directory. Nothing is written."""
    inp = Inputs(session_dir, plan_path, home)
    if not inp.session:
        raise lib.SessionError("no readable session.json in %s" % inp.dir)
    deadlines = _deadlines(inp)
    modules = dict((k, _module_view(inp, k, deadlines)) for k in lib.MODULES)
    all_cells, cycle_cells, side_cells, swaps = _swaps_view(inp)
    warm, warm_skipped = _warm_view(inp)
    boots = _boots_view(inp, cycle_cells)
    restore = _restore_view(inp)
    events, load1 = _events(inp, cycle_cells, side_cells, restore, None)
    t0, t1 = inp.session.get("t_exclusive_start"), inp.session.get("t_exclusive_end")
    excl = round((t1 - t0) / 60.0, 2) if _num(t0) and _num(t1) else None
    rec_sha = (inp.session.get("plan") or {}).get("sha256")
    plan_changed = bool(rec_sha) and rec_sha != inp.plan_sha
    meta = {"session": inp.session.get("session") or os.path.basename(inp.dir), "fake": inp.fake, "fixture": inp.fixture,
            "plan_sha256": inp.plan_sha, "plan_sha256_recorded": rec_sha, "plan_changed": plan_changed,
            "git_head": (inp.session.get("git") or {}).get("head"), "layout": inp.plan.get("layout"),
            "n_cycles": len(inp.cycles()), "cp_node": inp.cp_node, "exclusive_minutes": excl, "restore": restore["state"],
            "exit_code": inp.session.get("exit_code"), "load1_session_start": load1, "created_utc": inp.session.get("created_utc"),
            "finished_utc": inp.session.get("finished_utc"), "side_swap_planned": inp.side_swap_planned(),
            "generated_utc": lib.iso(lib.now()), "schema_note": "ttaw-p5-results/1"}
    definitions = {}
    for s in inp.plan.get("segments") or []:
        if isinstance(s, dict) and s.get("name"):
            definitions[s["name"]] = s.get("definition")
    for key in lib.MODULES:
        for path, view in modules[key]["stats"].items():
            definitions["%s:%s" % (key, path)] = view.get("definition")
    side_view = None
    if side_cells:
        c = side_cells[0]
        side_view = _public_cell(c)
        side_view.update({"N": 1, "cache_note": (inp.plan.get("side_swap") or {}).get("cache_note"),
                          "comparable_with_cycle_boots": False})
    pins = inp.session.get("chain_pins") or {}
    results = {
        "schema": lib.SCHEMA_RESULTS, "meta": meta, "modules": modules, "swaps": swaps,
        "boots": {"warm_pass": warm, "warm_skipped": warm_skipped, "cycle_boots": boots},
        "side_swap": side_view, "restore": restore, "events": events,
        "deviations": list(inp.deviations),
        "chain_pins": {"n_before": len(pins.get("before") or {}), "after_recorded": pins.get("after") is not None, "drift": pins.get("drift") or []},
        "discarded_attempts": inp.discarded(), "definitions": definitions, "deadlines": deadlines,
        "plan_problems": inp.plan_problems, "step_files_unreadable": inp.read_problems,
    }
    ctx = {"inp": inp, "plan": inp.plan, "order": inp.order, "modules": modules, "swaps": swaps, "cycle_cells": cycle_cells,
           "side_cells": side_cells, "all_swap_cells": cycle_cells + side_cells, "boots": boots, "warm": warm,
           "warm_skipped": warm_skipped, "restore": restore, "definitions": definitions, "meta": meta, "max1": inp.max1,
           "results_stub": results, "dashboard_path": None}
    readiness = evaluate_readiness(ctx)
    results["readiness"] = readiness
    results["flags"] = [{"id": i["id"], "title": i["title"], "detail": i["detail"]} for i in readiness["items"] if i["status"] == "FLAG"]
    results["decisions"] = [{"id": i["id"], "title": i["title"], "decider": (it.get("decider")), "rule": it.get("rule")}
                            for i in readiness["items"] if i["kind"] == "DECISION"
                            for it in [next((x for x in (inp.plan.get("readiness") or {}).get("items", []) if x.get("id") == i["id"]), {})]]
    return results


# ----------------------------------------------------------------------------------------------- rendering
def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
    return out


def render_summary(results):
    """summary.md as text (ASCII)."""
    m = results["meta"]
    rd = results["readiness"]
    L = []
    banner = None
    if m.get("fake") or m.get("fixture"):
        banner = BANNER + (" (fixture)" if m.get("fixture") and not m.get("fake") else "")
    L.append("# Phase 5 cycling rehearsal - report of session %s" % m.get("session"))
    L.append("")
    if banner:
        L.append("**%s**" % banner)
        L.append("")
    L.append("**VERDICT: %s**" % rd["verdict"])
    L.append("")
    L.append("Scope: %s" % (rd.get("scope_sentence") or ""))
    L.append("")
    if rd.get("readiness_meaning"):
        L.append(rd["readiness_meaning"])
        L.append("")
    if rd["failed"]:
        L.append("Failed items: %s" % ", ".join(rd["failed"]))
        L.append("")
    if rd["flags_raised"]:
        L.append("Flags raised: %s" % ", ".join(rd["flags_raised"]))
        L.append("")
    L.append("The verdict is computed from the session files by ttaw_p5_report.py, never typed. Readiness fingerprint %s." % rd["fingerprint"])
    L.append("")
    L.extend(_scope_block(results))
    L.append("")
    L.append("## Session")
    L.append("")
    L.extend(_table(["item", "value"], [
        ["session", m.get("session")], ["created (UTC)", m.get("created_utc")], ["finished (UTC)", m.get("finished_utc")],
        ["cycles (N)", m.get("n_cycles")], ["CenterPoint node mode", m.get("cp_node")], ["git head", m.get("git_head")],
        ["plan sha256", m.get("plan_sha256")], ["plan changed after session-begin", "yes" if m.get("plan_changed") else "no"],
        ["exclusive chip use (minutes)", _fmt(m.get("exclusive_minutes"), 1)], ["exit code", m.get("exit_code")],
        ["restore of the standard session", m.get("restore")], ["1-minute host load at the first start", _fmt(m.get("load1_session_start"), 2)]]))
    L.append("")
    L.append("## Per-module latency (ok runs only; min / median / max over the runs; definitions in results.json)")
    L.append("")
    for key in lib.MODULES:
        v = results["modules"][key]
        dl = ("%s ms%s" % (_fmt(v.get("deadline_ms"), 0), " (UNMEASURED DRAFT)" if v.get("deadline_draft") else "")) if v.get("deadline_ms") is not None else NOT_MEASURED
        L.append("### %s (%s, %s)" % (v.get("label") or key, key, v.get("mode")))
        L.append("")
        L.append("N: %d ok, %d bad_result, %d runs planned; request deadline %s (source: %s)." % (
            v["n_ok"], v["n_bad_result"], v["n_runs"], dl, v.get("deadline_source")))
        L.append("")
        gh = {}
        for r in v["runs"]:
            if r["status"] in lib.COMPLETED_STATUSES:
                gh[r.get("gpu_hidden_verdict") or "missing"] = gh.get(r.get("gpu_hidden_verdict") or "missing", 0) + 1
        L.append("GPU hidden evidence per completed run (provenance + docker inspect + nvidia-smi): %s." % (
            ", ".join("%d %s" % (n, k) for k, n in sorted(gh.items())) or NOT_MEASURED))
        L.append("")
        rows = []
        for path, s in v["stats"].items():
            rows.append([path, s.get("unit"), _stat_cell(s, 2 if s.get("unit") in ("fraction", "Hz") else 1), s.get("definition")])
        L.extend(_table(["field", "unit", "min / median / max (N)", "definition"], rows))
        L.append("")
        if v["n_bad_result"]:
            rows = []
            for path, sb in v["stats_bad_result"].items():
                if sb.get("n"):
                    rows.append([path, sb.get("unit"), _stat_cell(sb, 2 if sb.get("unit") in ("fraction", "Hz") else 1)])
            if rows:
                L.append("bad_result runs (the script's own verdict failed; numbers kept, no retry, NOT in the table above):")
                L.append("")
                L.extend(_table(["field", "unit", "min / median / max (N)"], rows))
                L.append("")
        for line in v["not_measured"]:
            L.append("- %s" % line)
        for r in v["runs"]:
            if r["status"] == "bad_result":
                L.append("- %s is bad_result (kept, not retried): %s" % (r["step_id"], "; ".join(r.get("notes") or []) or "see the step record"))
            elif r["status"] != "ok":
                L.append("- %s: %s" % (r["step_id"], r["status"]))
        L.append("")
    L.append("## Swap times (stepwise: down, up --no-request, up; pure cells only)")
    L.append("")
    L.append("Headline: swap_to_node_ready_s = swap_total_s + operator gap + node_ready_s ('server restart + node restart'). "
             "Cells that waited for the chip lock are listed and excluded: %s." % (", ".join(results["swaps"]["lock_waited_cells"]) or "none"))
    L.append("")
    rows = []
    for key in lib.MODULES:
        t = results["swaps"]["by_target"].get(key) or {}
        seg = t.get("segments") or {}
        rows.append([key, "%s of %s" % (t.get("n"), t.get("n_all"))] + [_stat_cell(seg.get(n)) for n in ("chip_release_s", "start_to_health_s", "first_request_s", "swap_total_s", "node_ready_s", "swap_to_node_ready_s")])
    L.append("The cycle-1 cell of the first module is an entry (no incumbent server, so no stop): the stop segments, swap_total_s and "
             "swap_to_node_ready_s leave it out (N one lower), its start segments are included.")
    L.append("")
    L.extend(_table(["incoming module", "N pure of all", "chip_release_s", "start_to_health_s", "first_request_s", "swap_total_s", "node_ready_s",
                     "swap_to_node_ready_s"], rows))
    L.append("")
    rows = []
    for key in ("bevdet", "bevformer"):
        t = results["swaps"]["by_target"].get(key) or {}
        seg = t.get("segments") or {}
        lead = None
        for r in results["modules"][key]["runs"]:
            lead = (r.get("timings") or {}).get("bag_lead_s")
            if lead is not None:
                break
        rows.append([key, _stat_cell(seg.get("first_inference_s"), 2), _stat_cell(seg.get("swap_to_first_output_estimate_s")), _fmt(lead, 1)])
    L.append("First-output extension (BEVDet and BEVFormer only; the bag lead-in is printed apart and never added):")
    L.append("")
    L.extend(_table(["module", "first_inference_s", "swap_to_first_output_estimate_s", "bag_lead_s (apart)"], rows))
    L.append("")
    if results["swaps"]["by_pair"]:
        rows = []
        for name, p in results["swaps"]["by_pair"].items():
            seg = p["segments"]
            rows.append([name, p["n"], _stat_cell(seg.get("chip_release_s")), _stat_cell(seg.get("swap_total_s")), _stat_cell(seg.get("swap_to_node_ready_s"))])
        L.append("Per directed pair (outgoing -> incoming):")
        L.append("")
        L.extend(_table(["pair", "N", "chip_release_s", "swap_total_s", "swap_to_node_ready_s"], rows))
        L.append("")
    cc = results["swaps"]["cross_check"]
    L.append("Cross-check health_vs_serve_end_s (poller /health ok against ttserve's own t_serve_end, limit +-%.1f s): %d of %d cells within the limit; values %s." % (
        cc["limit_s"], cc["n_ok"], cc["n_cells"], ", ".join(_fmt(v, 2) for v in cc["values"]) or NOT_MEASURED))
    L.append("")
    L.append("## Boots")
    L.append("")
    rows = []
    for key in lib.MODULES:
        spec = (results["modules"][key].get("spec") or key)
        w = results["boots"]["warm_pass"].get(spec) or {}
        b = results["boots"]["cycle_boots"].get(key) or {}
        s = (b.get("start_to_health_s") or {})
        rows.append([key, _fmt(w.get("ready_s"), 1) + (" (N=1, warm pass)" if w.get("ready_s") is not None else ""),
                     _stat_cell(s), _fmt(s.get("cycle1"), 1), _stat_cell(s.get("later")), _fmt(s.get("max_over_min"), 2)])
    L.extend(_table(["module", "warm-pass ready_s", "cycle start_to_health_s", "cycle 1", "later cycles", "max/min"], rows))
    L.append("")
    if results["boots"]["warm_skipped"]:
        L.append("Warm pass skipped: %s" % "; ".join("%s (%s)" % (k, v) for k, v in results["boots"]["warm_skipped"].items()))
        L.append("")
    L.append("## Side swap bevformer accurate -> fast (via switch, N=1)")
    L.append("")
    sv = results.get("side_swap")
    if sv:
        s = sv["segments"]
        L.append("chip_release_s %s, start_to_health_s %s, swap_total_s %s, health_to_return_s %s, swap_to_node_ready_s %s (N=1)." % (
            _fmt(s.get("chip_release_s")), _fmt(s.get("start_to_health_s")), _fmt(s.get("swap_total_s")), _fmt(s.get("health_to_return_s")),
            _fmt((sv.get("node") or {}).get("swap_to_node_ready_s"))))
        L.append("")
        L.append(sv.get("cache_note") or "")
    else:
        L.append("No side swap record (%s)." % ("not planned" if not results["meta"].get("side_swap_planned") else "not completed"))
    L.append("")
    L.append("## Events (not results)")
    L.append("")
    for e in results["events"]:
        L.append("- [%s] %s" % (e["kind"], e["text"]))
    L.append("")
    L.append("## Deviations")
    L.append("")
    if results["deviations"]:
        for d in results["deviations"]:
            L.append("- %s" % d)
    else:
        L.append("none recorded")
    L.append("")
    cp = results["chain_pins"]
    L.append("Chain pins: %d files pinned at session-begin, re-checked at the end: %s, drift: %s." % (
        cp["n_before"], "yes" if cp["after_recorded"] else "no", ", ".join(cp["drift"]) or "none"))
    L.append("")
    L.append("## Readiness (pre-registered, computed)")
    L.append("")
    L.extend(_table(["id", "kind", "status", "title", "detail"], [[i["id"], i["kind"], i["status"], i["title"], i["detail"]] for i in rd["items"]]))
    L.append("")
    L.append("## Definitions of the swap segments")
    L.append("")
    for name in lib.SEGMENT_NAMES:
        d = results["definitions"].get(name)
        if d:
            L.append("- %s: %s" % (name, d))
    L.append("")
    return "\n".join(L) + "\n"


def write_outputs(results, out_dir):
    """results.json, readiness.json, summary.md into out_dir (atomic); returns the three paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    p = os.path.join(out_dir, "results.json")
    lib.write_json_atomic(p, results)
    paths.append(p)
    p = os.path.join(out_dir, "readiness.json")
    lib.write_json_atomic(p, results["readiness"])
    paths.append(p)
    p = os.path.join(out_dir, "summary.md")
    tmp = "%s.%d.tmp" % (p, os.getpid())
    with open(tmp, "w", encoding="ascii", errors="replace") as fh:
        fh.write(render_summary(results))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    paths.append(p)
    return paths


# ----------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    sid = out = home = plan_path = sdir = None
    overwrite = False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--session", "--out", "--home", "--plan", "--dir") and i + 1 < len(argv):
            v = argv[i + 1]
            if a == "--session":
                sid = v
            elif a == "--out":
                out = v
            elif a == "--home":
                home = v
            elif a == "--plan":
                plan_path = v
            else:
                sdir = v
            i += 2
        elif a == "--overwrite":
            overwrite = True
            i += 1
        elif a in ("-h", "--help"):
            sys.stdout.write(__doc__.split("\n\n")[0] + "\n")
            return lib.EXIT_OK
        else:
            sys.stderr.write("ttaw_p5_report: unknown argument %s (see --help)\n" % a)
            return lib.EXIT_USAGE
    if not sdir:
        if not sid:
            sys.stderr.write("ttaw_p5_report: --session ID (or --dir SESSION_DIR) is required\n")
            return lib.EXIT_USAGE
        env = dict(os.environ)
        if home:
            env["TTAW_HOME"] = home
        try:
            sdir = lib.session_dir(env, sid)
        except lib.P5Error as exc:
            sys.stderr.write("ttaw_p5_report: %s\n" % exc)
            return lib.EXIT_USAGE
    if not os.path.isdir(sdir):
        sys.stderr.write("ttaw_p5_report: no session directory %s\n" % sdir)
        return lib.EXIT_USAGE
    out_dir = os.path.abspath(out) if out else os.path.abspath(sdir)
    if out_dir == os.path.abspath(sdir) and os.path.exists(os.path.join(out_dir, "results.json")) and not overwrite:
        sys.stderr.write("ttaw_p5_report: %s/results.json exists: a session directory that stays as evidence is not written twice. "
                         "Use --out DIR or --overwrite.\n" % out_dir)
        return lib.EXIT_REFUSED
    try:
        results = build(sdir, plan_path, home)
    except lib.P5Error as exc:
        sys.stderr.write("ttaw_p5_report: %s\n" % exc)
        return lib.EXIT_USAGE
    paths = write_outputs(results, out_dir)
    for p in paths:
        sys.stdout.write("wrote %s\n" % p)
    rd = results["readiness"]
    banner = (BANNER + "\n") if (results["meta"]["fake"] or results["meta"]["fixture"]) else ""
    sys.stdout.write("%sVERDICT: %s\n" % (banner, rd["verdict"]))
    if rd["failed"]:
        sys.stdout.write("failed items: %s\n" % ", ".join(rd["failed"]))
    if rd["flags_raised"]:
        sys.stdout.write("flags raised: %s\n" % ", ".join(rd["flags_raised"]))
    sys.stdout.write("scope: %s\n" % (rd.get("scope_sentence") or ""))
    if results["meta"]["plan_changed"]:
        sys.stderr.write("ttaw_p5_report: the plan file differs from the sha256 recorded at session-begin: no verdict is computed\n")
        return lib.EXIT_REFUSED
    return lib.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
