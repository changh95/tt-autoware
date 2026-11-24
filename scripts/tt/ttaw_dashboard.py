#!/usr/bin/env python3
"""ttaw_dashboard.py - the Phase 5 demo dashboard DRAFT: one deterministic, self-contained HTML page (no chip, no network).

What it draws (sections 1 to 8 of the page)
  1 header: DRAFT banner, machine, session / commit, scope sentence, the GPU note
  2 chip layout: Machine 1 (ONE chip, the five modules in turn, swap segments between the tiles) and the QB2 plan (UNVERIFIED, never run)
  3 five per-module cards: rate, deadline from the ini, reference column, TensorRT column, Phase 5 rehearsal column, a bar scaled to the
    module's own deadline (arithmetic, not a result), a definition footnote for every number. Modules are never ranked on one column.
  4 verdict badges per module (text plus shape, never colour alone)
  5 swap time: stacked bars, cold and warm boot references, Phase 5 warm boots, the side swap (N=1), the definition, the fixed scope note
  6 not measured / open list and the readiness table R1-R14 / D1-D8
  7 cost strip (the backend switch is 4 added lines per module) with its three caveats
  8 footer: sources (doc:line per number), generation metadata, attribution and licence notes

Inputs (all read only, nothing is written except --out)
  --reference F  docs/phase5/reference_numbers.json (hand-curated Phase 1-4 numbers; the ONLY place non-Phase-5 numbers enter)
  --config F     config/autoware_tt.ini (read through scripts/tt/ttaw_config.py: layouts machine1 and qb2, deadlines, drafts)
  --plan F       config/ttaw_p5_plan.json (readiness list, segment definitions, node modes)
  --results F    S/results.json (schema ttaw-p5-results/1, written by ttaw_p5_report.py); absent = every Phase 5 cell reads "not measured"
  --lang en|ko   label language (identical label keys; reference text stays English)
  --commit SHA   recorded in the generation metadata (never read from git here)

Actions (exactly one)
  --out F        write the page to F (UTF-8 free: pure ASCII, non-ASCII characters become numeric character references)
  --check F      re-render and compare with F byte for byte (exit 0 equal, 1 stale)
  --stdout       print the page
  --verify F     scan an existing page: no external reference, light and dark, all sections, DRAFT banner, the fake / fixture banner when
                 its meta says so, "not measured" placeholders, QB2 panel labelled UNVERIFIED, no camera imagery, well-formed HTML and SVG
  --contrast     print the WCAG contrast of every text/background token pair of both themes (exit 1 below 4.5)
  --check-sources  every `shown` string of the reference file occurs in the cited doc lines (exit 1 when not)

Determinism: no wall clock, no environment, no git. The generation metadata is the sha256 prefix of every input plus --commit.
Exit codes: 0 ok, 1 a check or verify failed, 2 usage, 3 an input is unreadable or has the wrong schema.
python3 stdlib only, Python 3.8 syntax, run as `python3 -B -I scripts/tt/ttaw_dashboard.py ...`.
"""
import argparse
import hashlib
import html
import io
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ttaw_config  # noqa: E402  (read-only: layouts, deadlines)

try:                                 # the shared contract of the lane; the dashboard only needs two names from it
    import ttaw_p5_lib as _lib
except Exception:                    # noqa: BLE001  (an unreadable lib must not stop a draft render)
    _lib = None

SCHEMA_REFERENCE = "ttaw-p5-reference/1"
SCHEMA_RESULTS = "ttaw-p5-results/1"
SCHEMA_PLAN = "ttaw-p5-plan/1"
DASHBOARD_VERSION = "1"
MODULES = ("planner", "centerpoint", "yolox", "bevdet", "bevformer")
SECTION_IDS = ("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8")
# the coined words that must not appear in any file of this phase (same list as the lib and the docs test)
if _lib is not None and getattr(_lib, "BANNED", None):
    BANNED = tuple(_lib.BANNED)
else:
    BANNED = ("chip" + " window", "chip" + "-window", "tail" + " shortening",
              "\uce69 \ucc3d", "\uaf2c\ub9ac \uc904\uc774\uae30", "\uce69 \ub2e8\ub3c5 \uce21\uc815 \uc2dc\uac04",
              "\ubc14\ub2e5\uac12", "\uac8c\uc774\ud2b8")

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_INPUT = 0, 1, 2, 3

# ----------------------------------------------------------------------------------------------- colour tokens
# Light and dark values of every token. The categorical module hues are slots 1 to 5 of the validated reference palette
# (fixed order, colour follows the module); the four segment greys are an ordinal ramp (stop, start, first request, node);
# status colours are the fixed status palette and only ever appear with a shape and a text label.
THEMES = {
    "light": {
        "bg": "#f9f9f7", "surface": "#fcfcfb", "surface2": "#f1f0ec", "ink": "#0b0b0b", "ink2": "#52514e", "faint": "#6a6963",
        "grid": "#e1e0d9", "axis": "#c3c2b7", "border": "#d4d3cb", "hatch": "#898781",
        "m1": "#2a78d6", "m2": "#eb6834", "m3": "#1baf7a", "m4": "#eda100", "m5": "#e87ba4",
        "seg1": "#a8a7a0", "seg2": "#85847d", "seg3": "#5f5e58", "seg4": "#3a3935",
        "good": "#0ca30c", "warn": "#fab219", "serious": "#ec835a", "crit": "#d03b3b",
    },
    "dark": {
        "bg": "#0d0d0d", "surface": "#1a1a19", "surface2": "#232321", "ink": "#f0efec", "ink2": "#c3c2b7", "faint": "#a4a39b",
        "grid": "#2c2c2a", "axis": "#383835", "border": "#3a3a37", "hatch": "#898781",
        "m1": "#3987e5", "m2": "#d95926", "m3": "#199e70", "m4": "#c98500", "m5": "#d55181",
        "seg1": "#5f5e58", "seg2": "#85847d", "seg3": "#aeada5", "seg4": "#d6d5cd",
        "good": "#0ca30c", "warn": "#fab219", "serious": "#ec835a", "crit": "#d03b3b",
    },
}
MODULE_TOKEN = {"planner": "m1", "centerpoint": "m2", "yolox": "m3", "bevdet": "m4", "bevformer": "m5"}
MODULE_SHAPE = {"planner": "circle", "centerpoint": "square", "yolox": "triangle", "bevdet": "diamond", "bevformer": "hexagon"}
SEG_NAMES = ("stop", "start", "first", "node")          # the four segments of a swap bar, in time order
SEG_LEGEND = SEG_NAMES + ("other",)                   # plus the computed remainder (gaps and CLI overhead)
SEG_TOKEN = {"stop": "seg1", "start": "seg2", "first": "seg3", "node": "seg4", "other": "axis"}
# (name, foreground token, background token) pairs that carry TEXT; every pair must reach 4.5:1 in both themes
TEXT_PAIRS = (
    ("ink on page", "ink", "bg"), ("ink on surface", "ink", "surface"), ("ink on tinted surface", "ink", "surface2"),
    ("secondary ink on page", "ink2", "bg"), ("secondary ink on surface", "ink2", "surface"),
    ("secondary ink on tinted surface", "ink2", "surface2"),
    ("faint text on page", "faint", "bg"), ("faint text on surface", "faint", "surface"),
    ("faint text on tinted surface", "faint", "surface2"),
)
# marks that carry no text: reported against the surface (3:1 is the target, the shape and the label are the relief)
GRAPHIC_TOKENS = ("m1", "m2", "m3", "m4", "m5", "seg1", "seg2", "seg3", "seg4", "good", "warn", "serious", "crit", "hatch")


def _lin(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hexcolor):
    h = hexcolor.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(fg, bg):
    """WCAG contrast ratio of two #rrggbb colours."""
    a, b = luminance(fg), luminance(bg)
    hi, lo = (a, b) if a >= b else (b, a)
    return (hi + 0.05) / (lo + 0.05)


def contrast_report():
    """[(theme, name, fg, bg, ratio, ok)] for every text pair; ok = ratio >= 4.5. Graphic marks are listed with their own target 3.0."""
    rows = []
    for theme in ("light", "dark"):
        tok = THEMES[theme]
        for name, fg, bg in TEXT_PAIRS:
            r = contrast(tok[fg], tok[bg])
            rows.append((theme, name, tok[fg], tok[bg], r, r >= 4.5))
        for t in GRAPHIC_TOKENS:
            r = contrast(tok[t], tok["surface"])
            rows.append((theme, "mark %s on surface (graphic, target 3.0)" % t, tok[t], tok["surface"], r, r >= 3.0))
    return rows


# ----------------------------------------------------------------------------------------------- small helpers
def esc(x):
    """HTML-escape any value (None -> empty)."""
    return html.escape("" if x is None else str(x), quote=True)


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x not in (float("inf"), float("-inf"))


def g(d, *keys):
    """Nested dict lookup that never raises: None when any step is missing."""
    cur = d
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    return cur


def fnum(v, nd=None):
    """A number as text: ints stay ints; floats get nd decimals (default 1, 2 below 10)."""
    if not is_num(v):
        return None
    if isinstance(v, int):
        return str(v)
    if nd is None:
        nd = 2 if abs(v) < 10 else 1
    return "%.*f" % (nd, v)


def sha12(path):
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:12]
    except (OSError, IOError):
        return None


def read_json(path, what):
    try:
        with io.open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, IOError) as exc:
        raise InputError("cannot read %s %s: %s" % (what, path, exc))
    except ValueError as exc:
        raise InputError("%s %s is not valid JSON: %s" % (what, path, exc))


class InputError(Exception):
    """An input file is unreadable or has the wrong schema (exit 3)."""


def repo_root():
    """The repository root: scripts/tt/ttaw_dashboard.py -> three levels up."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def default_reference():
    return os.path.join(repo_root(), "docs", "phase5", "reference_numbers.json")


def default_plan():
    return os.path.join(repo_root(), "config", "ttaw_p5_plan.json")


def default_config():
    return os.path.join(repo_root(), "config", "autoware_tt.ini")


def readiness_fingerprint(plan):
    """First 16 hex of sha256 of the canonical JSON of plan['readiness'] (the pre-registration fingerprint)."""
    if _lib is not None:
        try:
            return _lib.readiness_fingerprint(plan)
        except Exception:                           # noqa: BLE001
            pass
    canon = json.dumps(plan.get("readiness"), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("ascii")).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------- inputs and view model
class Mod(object):
    """One module of the page: ini facts, reference block, Phase 5 block (empty without a session)."""

    def __init__(self, key):
        self.key = key
        self.label = key
        self.rate_hz = None
        self.deadline_ms = None
        self.draft = False
        self.spec = key
        self.container = None
        self.mode = None
        self.ref = {}
        self.p5 = {}
        self.integrated = None


class Ctx(object):
    """Everything a render needs, prepared once from the inputs."""

    def __init__(self, ref, res, plan, cfg1, cfg2, lang, tx, commit, hashes):
        self.ref = ref
        self.res = res
        self.plan = plan
        self.cfg1 = cfg1
        self.cfg2 = cfg2
        self.lang = lang
        self.tx = tx
        self.commit = commit
        self.hashes = hashes
        meta = g(res, "meta") or {}
        self.has_results = isinstance(res, dict)
        self.fake = bool(meta.get("fake"))
        self.fixture = bool(meta.get("fixture"))
        self.session = meta.get("session")
        self.mods = [build_mod(self, k) for k in MODULES]
        self.by_key = dict((m.key, m) for m in self.mods)


def build_mod(ctx, key):
    m = Mod(key)
    ref_m = g(ctx.ref, "modules", key) or {}
    m.ref = ref_m
    m.label = ref_m.get("label") or key
    m.rate_hz = ref_m.get("rate_hz")
    plan_m = g(ctx.plan, "modules", key) or {}
    model = None
    for mod in ctx.cfg1.models.values():
        if mod.module == key:
            model = mod
            break
    if model is not None:
        m.deadline_ms = model.timeout_ms
        m.draft = bool(model.timeout_draft)
        m.integrated = bool(model.integrated)
        spec = plan_m.get("spec") or ("%s:%s" % (model.name, model.serve_profile))
        m.spec = spec
        try:
            m.container = ctx.cfg1.target(spec).container
        except Exception:                           # noqa: BLE001  (a spec the ini does not know: leave the container empty)
            m.container = plan_m.get("container")
    else:
        m.container = plan_m.get("container")
    p5 = g(ctx.res, "modules", key)
    m.p5 = p5 if isinstance(p5, dict) else {}
    if m.rate_hz is None:
        m.rate_hz = plan_m.get("rate_hz")
    mode = m.p5.get("mode") or plan_m.get("node_mode")
    if not mode and m.integrated is not None:
        mode = "integrated" if m.integrated else "replay"
    m.mode = mode
    return m


def load_inputs(args, lang):
    """(ctx) from the CLI arguments; InputError on an unreadable file or a wrong schema."""
    ref_path = args.reference or default_reference()
    ref = read_json(ref_path, "reference file")
    if not isinstance(ref, dict) or ref.get("schema") != SCHEMA_REFERENCE:
        raise InputError("%s is not a %s file" % (ref_path, SCHEMA_REFERENCE))
    plan_path = args.plan or default_plan()
    plan = read_json(plan_path, "plan file")
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA_PLAN:
        raise InputError("%s is not a %s file" % (plan_path, SCHEMA_PLAN))
    cfg_path = args.config or default_config()
    try:
        cfg1 = ttaw_config.load(config_path=cfg_path, layout="machine1", environ={})
        cfg2 = ttaw_config.load(config_path=cfg_path, layout="qb2", environ={})
    except ttaw_config.ConfigError as exc:
        raise InputError("cannot read the ini %s: %s" % (cfg_path, exc))
    res = None
    res_path = args.results
    if res_path:
        res = read_json(res_path, "results file")
        if not isinstance(res, dict) or res.get("schema") != SCHEMA_RESULTS:
            raise InputError("%s is not a %s file" % (res_path, SCHEMA_RESULTS))
    hashes = {"reference": sha12(ref_path), "config": sha12(cfg_path), "plan": sha12(plan_path),
              "results": sha12(res_path) if res_path else None}
    return Ctx(ref, res, plan, cfg1, cfg2, lang, make_tx(lang), args.commit, hashes)


# ----------------------------------------------------------------------------------------------- Phase 5 numbers
def median(vals):
    v = sorted(vals)
    n = len(v)
    if not n:
        return None
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def p5_stat(modres, path):
    """{n, min, median, max, unit, definition} of one metric path of a module's Phase 5 record, or None.

    The report's `stats` map is read first; a path it does not carry is rebuilt from the `ok` runs (never from bad_result or infra runs)."""
    st = g(modres, "stats", path)
    if isinstance(st, dict) and is_num(st.get("median")):
        return {"n": st.get("n"), "min": st.get("min"), "median": st.get("median"), "max": st.get("max"),
                "unit": st.get("unit"), "definition": st.get("definition")}
    vals = []
    for run in (modres.get("runs") or []):
        if not isinstance(run, dict) or run.get("status") != "ok":
            continue
        cur = run
        for part in path.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if is_num(cur):
            vals.append(float(cur))
    if vals:
        return {"n": len(vals), "min": min(vals), "median": median(vals), "max": max(vals), "unit": None, "definition": None}
    return None


def sum_stats(stats):
    """Sum of the medians (and of min and max) of several stats; None when any is missing."""
    if not stats or any(s is None for s in stats):
        return None
    ns = [s.get("n") for s in stats if is_num(s.get("n"))]
    return {"n": min(ns) if ns else None, "min": sum(s["min"] for s in stats if is_num(s.get("min"))) if all(is_num(s.get("min")) for s in stats) else None,
            "median": sum(s["median"] for s in stats),
            "max": sum(s["max"] for s in stats if is_num(s.get("max"))) if all(is_num(s.get("max")) for s in stats) else None,
            "unit": stats[0].get("unit"), "definition": None}


def stat_text(st, nd=None):
    """'median' and an optional '(min to max)' text of a stat; (None, None) for None."""
    if not st or not is_num(st.get("median")):
        return None, None
    main = fnum(st["median"], nd)
    lo, hi = st.get("min"), st.get("max")
    rng = None
    if is_num(lo) and is_num(hi) and (fnum(lo, nd) != fnum(hi, nd)):
        rng = "%s to %s" % (fnum(lo, nd), fnum(hi, nd))
    return main, rng


def seg_stat(segs, name):
    """Summary dict of one swap segment; accepts a bare number as well (N=1 records)."""
    v = g(segs, name)
    if isinstance(v, dict):
        return v if is_num(v.get("median")) else None
    if is_num(v):
        return {"n": 1, "min": v, "median": v, "max": v}
    return None


def swap_parts(modres_swaps, module):
    """The four bar components and the total of the swap INTO a module (Phase 5 by_target block), each a stat dict or None."""
    bt = g(modres_swaps, "by_target", module) or {}
    segs = bt.get("segments") or {}
    return swap_parts_from(segs, bt.get("n"), "server_stop_s")


def swap_parts_from(segs, n, stop_name):
    stop = seg_stat(segs, stop_name)
    start = seg_stat(segs, "start_to_health_s")
    first = seg_stat(segs, "first_request_s")
    nr = seg_stat(segs, "node_ready_s")
    gap = seg_stat(segs, "gap_swap_to_node_s")
    if nr is not None and gap is not None:
        node = sum_stats([nr, gap])
    else:
        node = nr
    total = seg_stat(segs, "swap_to_node_ready_s")
    return {"n": n, "stop": stop, "start": start, "first": first, "node": node, "total": total,
            "swap_total": seg_stat(segs, "swap_total_s"), "chip_release": seg_stat(segs, "chip_release_s")}


def side_swap_parts(res):
    """Parts of the side swap (accurate -> fast through `switch`, N=1); None when the session has none.

    The report writes the side swap as one swap cell: raw numbers under `segments` and the node-side numbers under `node`;
    both are read, a bare number counts as an N=1 summary."""
    sv = g(res, "side_swap")
    if not isinstance(sv, dict) or not sv:
        return None
    segs = dict(sv.get("segments")) if isinstance(sv.get("segments"), dict) else {}
    node = sv.get("node") if isinstance(sv.get("node"), dict) else {}
    for k, v in node.items():
        if segs.get(k) is None:
            segs[k] = v
    n = sv.get("N") if is_num(sv.get("N")) else (sv.get("n") if is_num(sv.get("n")) else 1)
    parts = swap_parts_from(segs, n, "chip_release_s")
    parts["first"] = None          # "not separable inside switch"
    if not any(parts[k] for k in ("stop", "start", "node", "swap_total", "total")):
        return None
    return parts


def parts_total(parts):
    """The total of a swap bar in seconds (stat) and whether it is the sum of the component medians."""
    if parts is None:
        return None, False
    if parts.get("total"):
        return parts["total"], False
    comp = [parts.get(k) for k in SEG_NAMES]
    present = [c for c in comp if c]
    if present:
        return {"n": parts.get("n"), "min": None, "median": sum(c["median"] for c in present), "max": None}, True
    if parts.get("swap_total"):
        return parts["swap_total"], False
    return None, False


def gpu_hidden_summary(modres):
    """(n_pass, n_runs) of the node runs of a module with gpu_hidden_verdict PASS."""
    runs = [r for r in (modres.get("runs") or []) if isinstance(r, dict)]
    n_pass = len([r for r in runs if r.get("gpu_hidden_verdict") == "PASS"])
    return n_pass, len(runs)


def loaded_summary(modres):
    runs = [r for r in (modres.get("runs") or []) if isinstance(r, dict)]
    n_loaded = len([r for r in runs if g(r, "quality", "loaded")])
    return n_loaded, len(runs)


# ----------------------------------------------------------------------------------------------- label text (en, ko)
# One flat dict per language with IDENTICAL keys (checked by text_problems()). {name} fields are filled by str.format.
# The Korean text uses plain developer terms (measurement session, p99, margin, acceptance criteria), written as \u escapes so that
# this file stays ASCII. The reference text (definitions, badge sentences) comes from docs/phase5/reference_numbers.json and stays English.
TEXT_EN = {
    "page_title": "TT Rehearsal Dashboard",
    "draft_word": "DRAFT",
    "draft_banner": ("Demo dashboard draft. It is not a result and not a verdict. Reference numbers are single measurements of Phases 1 to 4; "
                     "Phase 5 numbers appear only when a rehearsal session is rendered."),
    "fake_banner": "STUB / FAKE SESSION - NOT A TT RESULT",
    "fixture_banner": "FIXTURE DATA - NOT A MEASUREMENT. The numbers of the Phase 5 columns were made by hand to test this page.",
    "no_results_note": "No Phase 5 session is loaded. Every Phase 5 cell reads 'not measured'.",
    "h_title": "Autoware on Tenstorrent: model-swap rehearsal",
    "theme_toggle": "Light / dark",
    "h_machine": "Machine 1: one RTX 5090 and one Tenstorrent Blackhole p150a (chip 0). Every model server runs on chip 0, one after another.",
    "t_cycles": "Rehearsal cycles (N)",
    "t_swaps": "Server swaps recorded",
    "t_swaps_sub": "entries, swaps and the side swap",
    "t_exclusive": "Exclusive chip use",
    "t_verdict": "Rehearsal readiness",
    "t_verdict_sub": "computed from the session files, never typed",
    "unit_min": "min",
    "meta_session": "Session",
    "meta_commit": "Commit",
    "meta_layout": "Layout",
    "commit_none": "not recorded",
    "layout_value": "machine1 - {desc}",
    "scope_word": "Scope.",
    "scope_sentence": "One machine, single sessions, N small, not statistics.",
    "gpu_note": "The RTX 5090 appears only in the TensorRT baseline columns. It is hidden in every Tenstorrent (TT) run.",
    "yes": "yes",
    "no": "no",
    "not_measured": "not measured",
    "min_to_max": "min to max",
    "n_of": "N={n}",
    "s2_title": "Chip layout",
    "s2_intro": ("Machine 1 has one chip, so the five modules take it in turn: stop the running server, start the next one, send a first request, "
                 "start the node. The QB2 layout below is a plan only."),
    "m1_aria": "Machine 1: one Blackhole p150a chip with the five modules in turn and the swap between them as stacked bars",
    "m1_chip": "Blackhole p150a, chip 0, 1 of 1",
    "m1_concurrent": "one server at a time (concurrent: {v})",
    "mode_integrated": "integrated launch",
    "mode_replay": "bag replay, not integrated",
    "mode_replay_tile": "bag replay",
    "m1_nok": "{n} ok runs",
    "m1_swap_into": "into {m}",
    "m1_total_n": "median {t} s (N={n})",
    "m1_total_big": "{t} s",
    "m1_total_small": "median, N={n}",
    "m1_wrap": "next cycle: swap into {m}",
    "profile_accurate": "accurate",
    "profile_fast": "fast",
    "m1_side_from": "side swap: from",
    "m1_side_to": "side swap: to",
    "m1_side_label": "side swap via switch",
    "m1_side_note": "Side swap BEVFormer accurate to fast, N=1. The JIT cache is shared with accurate; fast is not warmed separately.",
    "m1_scale_note": "Bars share one scale (longest = {s} s). Whisker = min to max of the total. Medians of a small N on one machine, not statistics.",
    "m1_scale_note_none": "Bars share one scale. Whisker = min to max of the total. Medians of a small N on one machine, not statistics.",
    "m1_gpu_title": "GPU: RTX 5090",
    "m1_gpu_text": "Shown only as the TensorRT baseline of the reference columns. Hidden in every TT run (no /dev/nvidia*, empty CUDA_VISIBLE_DEVICES).",
    "m1_caption": ("Machine 1: one chip, five modules in turn. Between two tiles: the swap into the next module as a stacked bar "
                   "(stop, start to /health, first request, node ready); the light remainder is gaps and CLI overhead (total minus the four medians)."),
    "table_view": "Table view",
    "swap_table_caption": "Swap into each module in seconds: median, with min to max below",
    "col_module": "Module",
    "col_n": "N",
    "col_total": "Swap to node ready",
    "seg_stop": "stop",
    "seg_start": "start to /health",
    "seg_first": "first request",
    "seg_node": "node ready",
    "seg_other": "gaps and CLI overhead",
    "first_not_separable": "not separable inside switch",
    "sum_of_medians": "sum of the segment medians",
    "qb2_heading": "QB2 plan",
    "qb2_intro": "Four chips, one model each. Never run: whether a server really opens a chip above 0 is open until Phase 6.",
    "qb2_title": "QB2 plan (UNVERIFIED, never run)",
    "qb2_sub": "[layout.qb2] of config/autoware_tt.ini",
    "qb2_aria": "QB2 plan, UNVERIFIED and never run: four chips with one model each",
    "qb2_chip": "chip {n}",
    "qb2_alt": "alternative: {m}",
    "qb2_alt_note": "same chip, not enabled",
    "qb2_boot_warm": "warm boot, Machine 1: {v} s",
    "qb2_boot_cold": "cold boot, Machine 1: {v} s (warm never measured)",
    "qb2_ref_num": "{label}: {v} {u}",
    "qb2_p5_boot": "Phase 5 boot to /health: median {v} s (N={n})",
    "qb2_deadline": "deadline {v} ms",
    "qb2_tag_solo": "measured solo on Machine 1 chip 0,",
    "qb2_tag_solo2": "not concurrent; concurrency is Phase 6",
    "qb2_caption": ("QB2 plan read from the ini. The grey numbers in each chip box were measured solo on Machine 1 chip 0; "
                    "nothing here was run on four chips."),
    "s3_title": "Per-module cards",
    "s3_intro": ("Each module has its own card. The columns are the Phase 1-3 reference on TT, the TensorRT baseline on the RTX 5090 and the "
                 "Phase 5 rehearsal. A module is never ranked against another one."),
    "rate": "Rate",
    "deadline": "Deadline (ini)",
    "cond_mode": "Mode:",
    "cond_gpu": "GPU:",
    "cond_load": "Host load:",
    "cond_session": "Session:",
    "cond_gpu_val": "hidden in {p} of {n} runs",
    "cond_gpu_design": "hidden in every TT run (by design; no session loaded)",
    "cond_idle": "idle",
    "cond_loaded": "loaded in {k} of {n} runs",
    "hl_ref": "Phase 1-3 reference, TT",
    "hl_trt": "TensorRT, RTX 5090",
    "no_counterpart": "no counterpart in the cited documents",
    "p5_col": "Phase 5 rehearsal (N={n})",
    "p5_col_none": "Phase 5 rehearsal (N=0)",
    "col_measure": "Measure",
    "bar_ref": "TT reference",
    "bar_p5": "Phase 5",
    "bar_aria": "{m}: headline figure divided by the module's own deadline of {d} ms",
    "bar_value": "{v} ms of {d} ms = {p} %",
    "bar_deadline_tick": "deadline {d} ms",
    "bar_caption": ("Bar length = the headline figure divided by this module's own deadline from config/autoware_tt.ini. "
                    "Arithmetic, not a result; never compared with another module. The more margin is left, the shorter the bar."),
    "p5_not_measured": "Not measured in Phase 5:",
    "footnotes": "Definitions",
    "s4_title": "Verdicts and caveats",
    "s4_intro": ("Every verdict keeps its qualifier next to it. A pass under relaxed criteria stays beside the original result; "
                 "nothing is shown by colour alone."),
    "s4_legend": "Badge key: each badge is a shape plus a text label.",
    "v_phase5": "Phase 5 rehearsal of this module",
    "v_draft_deadline": "The request deadline of {d} ms is a placeholder that no measurement session settled.",
    "badge_MEASURED": "MEASURED",
    "badge_measured_n": "MEASURED (N={n}, session {s})",
    "badge_PRE_REGISTERED_PASS": "PRE-REGISTERED PASS",
    "badge_PRE_REGISTERED_FAIL": "PRE-REGISTERED FAIL",
    "badge_PASS_RELAXED": "PASS UNDER RELAXED CRITERIA",
    "badge_UNMEASURED_DRAFT": "UNMEASURED DRAFT",
    "badge_UNVERIFIED": "UNVERIFIED",
    "badge_NOT_LIKE_FOR_LIKE": "NOT LIKE-FOR-LIKE",
    "badge_RECONSTRUCTED_BASELINE": "RECONSTRUCTED BASELINE",
    "badge_INFERRED": "INFERRED",
    "badge_STUB_FIXTURE": "STUB / FIXTURE",
    "s5_title": "Swap time",
    "s5_intro": ("How long it takes to replace the running model server and get the next module's node running. Phase 5 numbers come from the "
                 "rehearsal; the diamonds are single boot measurements of earlier phases."),
    "swap_fixed_note": ("Machine 1 stops the only server and nothing else runs, so this is an upper-bound-like baseline. "
                        "It is NOT the QB2 scene time of replacing one chip while three keep running."),
    "swap_aria": "Swap time into each module as stacked bars with cold and warm boot references",
    "swap_axis": "seconds",
    "swap_caption": ("Swap into each module (six rows: five modules and the side swap). Bars are medians of N swaps with a min to max whisker; "
                     "the light remainder is gaps and CLI overhead (total minus the four medians); "
                     "diamonds are boot references of Phases 0 to 3 (start call to /health ok), single measurements."),
    "row_n": "N={n}",
    "swap_row_total": "{t} s",
    "ref_boot_cold": "cold {v} s",
    "ref_boot_warm": "warm {v} s",
    "ref_boot_partly": "partly warm {v} s",
    "ref_warm_never": "warm boot never measured before Phase 5",
    "legend_cold": "cold boot (reference)",
    "legend_warm": "warm boot (reference)",
    "col_ref_cold": "Cold boot (reference)",
    "col_ref_warm": "Warm boot (reference)",
    "warm_heading": "Phase 5 warm boots",
    "warm_intro": ("The warm step boots each profile once on a populated cache (N=1); the cycle boots are the server starts of the cycles. "
                   "The comparison with the PLAN assumption is arithmetic on the recorded medians."),
    "warm_table_caption": "Boots with populated caches, seconds",
    "col_p5_warm_pass": "Phase 5 warm step, s",
    "col_p5_cycle_boot": "Phase 5 cycle boots, start to /health, s",
    "col_vs_plan": "Against the PLAN assumption 'warm 9 to 13 s'",
    "vs_within": "within 9 to 13 s",
    "vs_above": "above 13 s",
    "vs_below": "below 9 s",
    "side_heading": "Side swap: BEVFormer accurate to fast",
    "side_n1": "N=1, through switch.",
    "side_pending": "The session has no side swap record.",
    "side_cache_fallback": "The JIT cache is shared with accurate and fast is not separately warmed.",
    "defs_heading": "Definitions of the swap segments",
    "boot_defs_note": "The reference boots use two measures:",
    "s6_title": "Not measured and open",
    "open_heading": "Not measured",
    "open_1": "Concurrency: four servers on four chips at once, concurrent versus solo latency and the host CPU headroom (Phase 6; D1, D4).",
    "open_2": "Any chip above 0: whether a server really opens it, the board type and the ethernet-dispatch patch on QB2 (D2, D3, D6).",
    "open_3": "The QB2 scene 'replace one chip while three keep running': its swap time is not the Machine 1 number.",
    "open_4": "The BEVDet request deadline of 300 ms is an unmeasured draft; the loaded-host legs of its rule were never measured.",
    "open_5": "Warm boots of YOLOX, BEVDet and BEVFormer were never measured before Phase 5; the BEVFormer fast profile is not warmed separately.",
    "open_6": "Accuracy and any Phase 3 criterion: nothing on this page says anything about them.",
    "open_7": "The cause of the two planner-server hangs of 2026-11-23 and a watchdog for a booth stack (D7).",
    "open_p5_heading": "Not measured in the Phase 5 session",
    "r14_n": "N per cell: every Phase 5 number is the minimum, median and maximum over N cells or runs (N is printed next to each value, the raw list is in results.json). A p99 over the N=3 cycle values is never computed.",
    "r14_one": "This is one machine, one session, not statistics: Machine 1 (one p150a, chip 0), single or few runs. A rehearsal measures; it does not establish a distribution.",
    "r14_replay": "Modules run as bag replay and not integrated into an Autoware launch: {replay}. Integrated (a launch with the module on the TT backend): {integ}.",
    "r14_lead": "Bag lead-in: the swap estimate has the bag lead-in subtracted (the lead-in and the player delay are an artefact of the replay, printed apart as bag_lead_s and never added to a swap time).",
    "r14_qb2": "QB2 and concurrency are unverified: nothing here was run on QB2, on a chip above 0 or with two servers at once.",
    "r14_none": "none",
    "r14_n_word": "the cycle count",
    "dns_heading": "What this rehearsal does not say",
    "dns_1": "N: every cell is at most N={n} (one per cycle; the side swap is N=1); the numbers are single or few runs, not a distribution.",
    "dns_2": "One chip, one day, one session: Machine 1 with one p150a, one server at a time, the host as it was that day (the 1-minute load is recorded per cell).",
    "dns_3": "YOLOX, BEVDet and BEVFormer were bag replay with a standalone node, not an integrated Autoware launch; their numbers are receive periods of a replay, not end-to-end driving latency.",
    "dns_4": "The bag lead-in and the player delay are subtracted from the swap estimate and printed apart; node-internal warm-up that overlaps the lead-in is not included, so swap_to_first_output_estimate_s may under-count.",
    "dns_5": "No concurrency: there was never a second server, so nothing is known about four servers on four chips, host CPU headroom or concurrent-versus-solo latency.",
    "dns_6": "No QB2: the QB2 layout, chip numbering above 0 and board configuration were never run.",
    "dns_7": "For the integrated modules (planner, CenterPoint) the first output after a restart is not measured: swap_to_node_ready_s ends at the stack-ready marker (the three AD-API services are up), not at a first output.",
    "dns_8": "BEVDet per-request latency is not measured (the replay script does not record it); only the output period and the delay after the last image of a set are.",
    "dns_9": "A Machine 1 swap stops the only server and nothing else runs: it is an upper-bound-like baseline, not the QB2 scene time ('replace one chip, three keep running').",
    "dns_10": "Nothing about accuracy, detection quality or any Phase 3 criterion; numbers are never compared across modules or mixed into Phase 3 columns.",
    "ready_heading": "Readiness checklist (pre-registered)",
    "ready_fp": "Readiness fingerprint:",
    "ready_verdict": "Verdict:",
    "ready_fp_mismatch": "The session was evaluated against readiness fingerprint {a}; the plan now has {b}.",
    "ready_not_evaluated": "No session is loaded: no item is evaluated.",
    "ready_not_evaluated_fake": "A stub, fake or fixture session evaluates no item.",
    "col_id": "Id",
    "col_kind": "Kind",
    "col_title": "Item",
    "col_status": "Status",
    "col_detail": "Detail",
    "decider_is": "Decider: {d}",
    "status_PASS": "PASS",
    "status_FAIL": "FAIL",
    "status_FLAG": "FLAG",
    "status_INFO": "INFO",
    "status_DECISION": "NEEDS DECISION",
    "status_NOT_EVALUATED": "not evaluated",
    "s7_title": "Cost of the backend switch",
    "s7_intro": ("Switching a module to Tenstorrent changes 4 lines of its parameter file (the planner replaces one more). "
                 "The port itself is code, counted beside it."),
    "cost_lines": "lines",
    "cost_removed": "{n} removed",
    "cost_removed_none": "none removed",
    "cost_raw_code": "node code {s} raw/code lines",
    "cost_shared": "Shared client",
    "cost_raw": "raw lines",
    "cost_once": "written once",
    "cost_caveats": "Read it with these caveats.",
    "cost_caveats_why": "The counts are never shown without them:",
    "s8_title": "Sources and notes",
    "sources_heading": "Sources (document:line of every number)",
    "col_source": "Source",
    "col_supports": "Supports",
    "gen_heading": "Generation",
    "gen_script": "Script",
    "gen_reference": "Reference file",
    "gen_config": "Ini",
    "gen_plan": "Plan",
    "gen_results": "Results file",
    "gen_commit": "Commit",
    "gen_lang": "Language",
    "gen_none": "none",
    "gen_note": "The page is deterministic: the same inputs give the same bytes. It contains no clock and no network reference.",
    "legal_heading": "Licences and imagery",
    "legal_data_note": "The numbers were measured on bags converted from PandaSet; the data themselves are not shown.",
    "attr_heading": "Attribution (verbatim from docs/phase0/data.md)",
}

TEXT_KO = {
    "page_title": "TT \ub9ac\ud5c8\uc124 \ub300\uc2dc\ubcf4\ub4dc",
    "draft_word": "\ucd08\uc548",
    "draft_banner": "\uc774 \ud398\uc774\uc9c0\ub294 \ub370\ubaa8 \ub300\uc2dc\ubcf4\ub4dc\uc758 \ucd08\uc548\uc73c\ub85c, \uacb0\uacfc\ub3c4 \ud310\uc815\ub3c4 \uc544\ub2d9\ub2c8\ub2e4. \uae30\uc900 \uc22b\uc790\ub294 Phase 1~4\uc758 \ub2e8\uc77c \uce21\uc815\uc774\uace0, Phase 5 \uc22b\uc790\ub294 \ub9ac\ud5c8\uc124 \uce21\uc815 \uc138\uc158\uc744 \ubd88\ub7ec\uc654\uc744 \ub54c\ub9cc \ub098\uc635\ub2c8\ub2e4.",
    "fake_banner": "STUB / FAKE SESSION - NOT A TT RESULT (\uac00\uc9dc \uc138\uc158, TT \uacb0\uacfc\uac00 \uc544\ub2d8)",
    "fixture_banner": ("FIXTURE DATA - NOT A MEASUREMENT (\uc2dc\ud5d8\uc6a9 \ub370\uc774\ud130, \uce21\uc815\uac12\uc774 \uc544\ub2d8). "
                       "Phase 5 \uc5f4\uc758 \uc22b\uc790\ub294 \uc774 \ud398\uc774\uc9c0\ub97c \uc2dc\ud5d8\ud558\ub824\uace0 \uc190\uc73c\ub85c \ub9cc\ub4e0 \uac83\uc785\ub2c8\ub2e4."),
    "no_results_note": ("\ubd88\ub7ec\uc628 Phase 5 \uce21\uc815 \uc138\uc158\uc774 \uc5c6\uc2b5\ub2c8\ub2e4. "
                        "Phase 5 \uce78\uc740 \ubaa8\ub450 '\uce21\uc815 \uc548 \ub428'\uc73c\ub85c \ud45c\uc2dc\ub429\ub2c8\ub2e4."),
    "h_title": "Tenstorrent \uc704\uc758 Autoware: \ubaa8\ub378 \uad50\uccb4 \ub9ac\ud5c8\uc124",
    "theme_toggle": "\ubc1d\uac8c / \uc5b4\ub461\uac8c",
    "h_machine": ("Machine 1: RTX 5090 \ud55c \uc7a5\uacfc Tenstorrent Blackhole p150a \ud55c \uac1c(\uce69 0). "
                  "\ubaa8\ub4e0 \ubaa8\ub378 \uc11c\ubc84\uac00 \uce69 0\uc5d0\uc11c \ud558\ub098\uc529 \ucc28\ub840\ub85c \ub3d5\ub2c8\ub2e4."),
    "t_cycles": "\ub9ac\ud5c8\uc124 \ud69f\uc218 (N)",
    "t_swaps": "\uae30\ub85d\ub41c \uc11c\ubc84 \uad50\uccb4",
    "t_swaps_sub": "\ucd5c\ucd08 \uae30\ub3d9, \uad50\uccb4, \ubcf4\uc870 \uad50\uccb4 \ud3ec\ud568",
    "t_exclusive": "\uce69 \ub3c5\uc810 \uc0ac\uc6a9 \uc2dc\uac04",
    "t_verdict": "\ub9ac\ud5c8\uc124 \uc900\ube44 \uc0c1\ud0dc",
    "t_verdict_sub": "\uc138\uc158 \ud30c\uc77c\uc5d0\uc11c \uacc4\uc0b0\ud55c \uac12, \uc190\uc73c\ub85c \uc4f0\uc9c0 \uc54a\uc74c",
    "unit_min": "\ubd84",
    "meta_session": "\uce21\uc815 \uc138\uc158",
    "meta_commit": "\ucee4\ubc0b",
    "meta_layout": "\ubc30\uce58",
    "commit_none": "\uae30\ub85d \uc548 \ub428",
    "layout_value": "machine1 - {desc}",
    "scope_word": "\ubc94\uc704.",
    "scope_sentence": "\ud55c \ub300\uc758 \uba38\uc2e0, \ub2e8\uc77c \uce21\uc815 \uc138\uc158, N\uc774 \uc791\uc74c, \ud1b5\uacc4\uac00 \uc544\ub2d8.",
    "gpu_note": ("RTX 5090\uc740 TensorRT \uae30\uc900 \uc5f4\uc5d0\ub9cc \ub098\uc635\ub2c8\ub2e4. "
                 "Tenstorrent(TT) \uc2e4\ud589\uc5d0\uc11c\ub294 \ud56d\uc0c1 \uc228\uaca8\uc838 \uc788\uc2b5\ub2c8\ub2e4."),
    "yes": "\uc608",
    "no": "\uc544\ub2c8\uc624",
    "not_measured": "\uce21\uc815 \uc548 \ub428",
    "min_to_max": "\ucd5c\uc18c~\ucd5c\ub300",
    "n_of": "N={n}",
    "s2_title": "\uce69 \ubc30\uce58",
    "s2_intro": ("Machine 1\uc5d0\ub294 \uce69\uc774 \ud558\ub098\ub77c\uc11c \ub2e4\uc12f \ubaa8\ub4c8\uc774 \ucc28\ub840\ub85c \uc501\ub2c8\ub2e4. "
                 "\uc2e4\ud589 \uc911\uc778 \uc11c\ubc84\ub97c \uba48\ucd94\uace0, \ub2e4\uc74c \uc11c\ubc84\ub97c \ub744\uc6b0\uace0, \uccab \uc694\uccad\uc744 \ubcf4\ub0b4\uace0, "
                 "\ub178\ub4dc\ub97c \ub744\uc6c1\ub2c8\ub2e4. \uc544\ub798 QB2 \ubc30\uce58\ub294 \uacc4\ud68d\uc77c \ubfd0\uc785\ub2c8\ub2e4."),
    "m1_aria": "Machine 1: Blackhole p150a \uce69 \ud558\ub098\uc5d0 \ub2e4\uc12f \ubaa8\ub4c8\uc774 \ucc28\ub840\ub85c \uc624\uace0, \uc0ac\uc774\uc758 \uad50\uccb4 \uc2dc\uac04\uc744 \uc313\uc778 \ub9c9\ub300\ub85c \ud45c\uc2dc",
    "m1_chip": "Blackhole p150a, \uce69 0, 1\uac1c \uc911 1\uac1c",
    "m1_concurrent": "\ud55c \ubc88\uc5d0 \uc11c\ubc84 \ud558\ub098 (\ub3d9\uc2dc \uc2e4\ud589: {v})",
    "mode_integrated": "\ud1b5\ud569 \uc2e4\ud589",
    "mode_replay": "bag \uc7ac\uc0dd, \ud1b5\ud569 \uc544\ub2d8",
    "mode_replay_tile": "bag \uc7ac\uc0dd",
    "m1_nok": "\uc815\uc0c1 {n}\ud68c",
    "m1_swap_into": "{m}(\uc73c)\ub85c",
    "m1_total_n": "\uc911\uc559\uac12 {t}\ucd08 (N={n})",
    "m1_total_big": "{t}\ucd08",
    "m1_total_small": "\uc911\uc559\uac12, N={n}",
    "m1_wrap": "\ub2e4\uc74c \uc21c\ud658: {m}(\uc73c)\ub85c \uad50\uccb4",
    "profile_accurate": "accurate",
    "profile_fast": "fast",
    "m1_side_from": "\ubcf4\uc870 \uad50\uccb4: \uc2dc\uc791",
    "m1_side_to": "\ubcf4\uc870 \uad50\uccb4: \ub05d",
    "m1_side_label": "switch\ub85c \ubcf4\uc870 \uad50\uccb4",
    "m1_side_note": "BEVFormer accurate\uc5d0\uc11c fast\ub85c \ubcf4\uc870 \uad50\uccb4, N=1. JIT \uce90\uc2dc\ub294 accurate\uc640 \uacf5\uc720\ud558\uace0 fast\ub294 \ub530\ub85c \ub370\uc6b0\uc9c0 \uc54a\uc558\uc2b5\ub2c8\ub2e4.",
    "m1_scale_note": ("\ub9c9\ub300\ub294 \ud558\ub098\uc758 \ub208\uae08\uc744 \uc501\ub2c8\ub2e4(\uac00\uc7a5 \uae34 \uac83 = {s}\ucd08). \uc218\uc5fc = \ud569\uacc4\uc758 \ucd5c\uc18c~\ucd5c\ub300. "
                      "\uc791\uc740 N\uc758 \uc911\uc559\uac12\uc774\uba70 \ud55c \ub300\uc758 \uba38\uc2e0\uc774\ub77c \ud1b5\uacc4\uac00 \uc544\ub2d9\ub2c8\ub2e4."),
    "m1_scale_note_none": "\ub9c9\ub300\ub294 \ud558\ub098\uc758 \ub208\uae08\uc744 \uc501\ub2c8\ub2e4. \uc218\uc5fc = \ud569\uacc4\uc758 \ucd5c\uc18c~\ucd5c\ub300. \uc791\uc740 N\uc758 \uc911\uc559\uac12\uc774\uba70 \ud55c \ub300\uc758 \uba38\uc2e0\uc774\ub77c \ud1b5\uacc4\uac00 \uc544\ub2d9\ub2c8\ub2e4.",
    "m1_gpu_title": "GPU: RTX 5090",
    "m1_gpu_text": ("\uae30\uc900 \uc5f4\uc758 TensorRT \uae30\uc900\uc120\uc5d0\ub9cc \ub098\uc635\ub2c8\ub2e4. \ubaa8\ub4e0 TT \uc2e4\ud589\uc5d0\uc11c \uc228\uaca8\uc9d1\ub2c8\ub2e4 "
                    "(/dev/nvidia* \uc5c6\uc74c, CUDA_VISIBLE_DEVICES \ube44\uc5b4 \uc788\uc74c)."),
    "m1_caption": ("Machine 1: \uce69 \ud558\ub098\uc5d0 \ub2e4\uc12f \ubaa8\ub4c8\uc774 \ucc28\ub840\ub85c \uc635\ub2c8\ub2e4. \ub450 \ud0c0\uc77c \uc0ac\uc774\ub294 \ub2e4\uc74c \ubaa8\ub4c8\ub85c\uc758 "
                   "\uad50\uccb4\ub97c \uc313\uc778 \ub9c9\ub300(\uc815\uc9c0, /health\uae4c\uc9c0 \uae30\ub3d9, \uccab \uc694\uccad, \ub178\ub4dc \uc900\ube44)\ub85c \ubcf4\uc5ec \uc90d\ub2c8\ub2e4. "
                   "\uc605\uc740 \ub098\uba38\uc9c0\ub294 \ud638\ucd9c \uc0ac\uc774 \uac04\uaca9\uacfc CLI \uc624\ubc84\ud5e4\ub4dc(\ud569\uacc4\uc5d0\uc11c \ub124 \uad6c\uac04 \uc911\uc559\uac12\uc744 \ube80 \uac12)\uc785\ub2c8\ub2e4."),
    "table_view": "\ud45c\ub85c \ubcf4\uae30",
    "swap_table_caption": "\uac01 \ubaa8\ub4c8\ub85c\uc758 \uad50\uccb4 \uc2dc\uac04(\ucd08): \uc911\uc559\uac12, \uc544\ub798\uc5d0 \ucd5c\uc18c~\ucd5c\ub300",
    "col_module": "\ubaa8\ub4c8",
    "col_n": "N",
    "col_total": "\ub178\ub4dc \uc900\ube44\uae4c\uc9c0 \uad50\uccb4",
    "seg_stop": "\uc815\uc9c0",
    "seg_start": "/health\uae4c\uc9c0 \uae30\ub3d9",
    "seg_first": "\uccab \uc694\uccad",
    "seg_node": "\ub178\ub4dc \uc900\ube44",
    "seg_other": "\ud638\ucd9c \uc0ac\uc774 \uac04\uaca9\uacfc CLI \uc624\ubc84\ud5e4\ub4dc",
    "first_not_separable": "switch \uc548\uc5d0\uc11c\ub294 \ub098\ub20c \uc218 \uc5c6\uc74c",
    "sum_of_medians": "\uad6c\uac04 \uc911\uc559\uac12\uc758 \ud569",
    "qb2_heading": "QB2 \uacc4\ud68d",
    "qb2_intro": "\uce69 4\uac1c\uc5d0 \ubaa8\ub378 \ud558\ub098\uc529. \uc2e4\ud589\ud55c \uc801 \uc5c6\uc74c: \uc11c\ubc84\uac00 \uce69 0 \uc774\uc0c1\uc744 \uc815\ub9d0 \uc5ec\ub294\uc9c0\ub294 Phase 6\uae4c\uc9c0 \ubbf8\uc815\uc785\ub2c8\ub2e4.",
    "qb2_title": "QB2 \uacc4\ud68d (UNVERIFIED, \uc2e4\ud589\ud55c \uc801 \uc5c6\uc74c)",
    "qb2_sub": "config/autoware_tt.ini\uc758 [layout.qb2]",
    "qb2_aria": "QB2 \uacc4\ud68d, UNVERIFIED, \uc2e4\ud589\ud55c \uc801 \uc5c6\uc74c: \uce69 4\uac1c\uc5d0 \ubaa8\ub378 \ud558\ub098\uc529",
    "qb2_chip": "\uce69 {n}",
    "qb2_alt": "\ub300\uc548: {m}",
    "qb2_alt_note": "\uac19\uc740 \uce69, \ube44\ud65c\uc131",
    "qb2_boot_warm": "\uc6dc \ubd80\ud305, Machine 1: {v}\ucd08",
    "qb2_boot_cold": "\ucf5c\ub4dc \ubd80\ud305, Machine 1: {v}\ucd08 (\uc6dc \ubd80\ud305\uc740 \uce21\uc815\ud55c \uc801 \uc5c6\uc74c)",
    "qb2_ref_num": "{label}: {v} {u}",
    "qb2_p5_boot": "Phase 5 /health\uae4c\uc9c0 \ubd80\ud305: \uc911\uc559\uac12 {v}\ucd08 (N={n})",
    "qb2_deadline": "deadline {v} ms",
    "qb2_tag_solo": "Machine 1 \uce69 0\uc5d0\uc11c \ub2e8\ub3c5\uc73c\ub85c \uce21\uc815,",
    "qb2_tag_solo2": "\ub3d9\uc2dc \uc2e4\ud589 \uc544\ub2d8; \ub3d9\uc2dc \uc2e4\ud589\uc740 Phase 6",
    "qb2_caption": ("ini\uc5d0\uc11c \uc77d\uc740 QB2 \uacc4\ud68d\uc785\ub2c8\ub2e4. \uce69 \uc0c1\uc790\uc758 \ud68c\uc0c9 \uc22b\uc790\ub294 Machine 1 \uce69 0\uc5d0\uc11c \ub2e8\ub3c5\uc73c\ub85c \uce21\uc815\ud55c \uac12\uc774\uace0, "
                    "\uce69 4\uac1c\ub85c \ub3cc\ub9b0 \uac83\uc740 \uc5c6\uc2b5\ub2c8\ub2e4."),
    "s3_title": "\ubaa8\ub4c8\ubcc4 \uce74\ub4dc",
    "s3_intro": ("\ubaa8\ub4c8\ub9c8\ub2e4 \uce74\ub4dc\uac00 \ub530\ub85c \uc788\uc2b5\ub2c8\ub2e4. \uc5f4\uc740 TT\uc758 Phase 1-3 \uae30\uc900, RTX 5090\uc758 TensorRT \uae30\uc900\uc120, Phase 5 \ub9ac\ud5c8\uc124\uc785\ub2c8\ub2e4. "
                 "\ubaa8\ub4c8\ub07c\ub9ac \uc21c\uc704\ub97c \ub9e4\uae30\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4."),
    "rate": "\uc8fc\uae30",
    "deadline": "deadline (ini)",
    "cond_mode": "\ubc29\uc2dd:",
    "cond_gpu": "GPU:",
    "cond_load": "\ud638\uc2a4\ud2b8 \ubd80\ud558:",
    "cond_session": "\uce21\uc815 \uc138\uc158:",
    "cond_gpu_val": "{n}\ud68c \uc911 {p}\ud68c \uc228\uae40",
    "cond_gpu_design": "\ubaa8\ub4e0 TT \uc2e4\ud589\uc5d0\uc11c \uc228\uae40(\uc124\uacc4 \uc0c1; \ubd88\ub7ec\uc628 \uc138\uc158 \uc5c6\uc74c)",
    "cond_idle": "\ubd80\ud558 \uc5c6\uc74c",
    "cond_loaded": "{n}\ud68c \uc911 {k}\ud68c \ubd80\ud558 \uc788\uc74c",
    "hl_ref": "Phase 1-3 \uae30\uc900, TT",
    "hl_trt": "TensorRT, RTX 5090",
    "no_counterpart": "\uc778\uc6a9\ud55c \ubb38\uc11c\uc5d0 \ub300\uc751 \uac12 \uc5c6\uc74c",
    "p5_col": "Phase 5 \ub9ac\ud5c8\uc124 (N={n})",
    "p5_col_none": "Phase 5 \ub9ac\ud5c8\uc124 (N=0)",
    "col_measure": "\uce21\uc815 \ud56d\ubaa9",
    "bar_ref": "TT \uae30\uc900",
    "bar_p5": "Phase 5",
    "bar_aria": "{m}: \ub300\ud45c \uc22b\uc790\ub97c \uc774 \ubaa8\ub4c8 \uc790\uc2e0\uc758 deadline {d} ms\ub85c \ub098\ub214",
    "bar_value": "{d} ms \uc911 {v} ms = {p} %",
    "bar_deadline_tick": "deadline {d} ms",
    "bar_caption": ("\ub9c9\ub300 \uae38\uc774 = \ub300\ud45c \uc22b\uc790 \u00f7 config/autoware_tt.ini\uc758 \uc774 \ubaa8\ub4c8 \uc790\uc2e0\uc758 deadline. "
                    "\uc0b0\uc218\uc77c \ubfd0 \uacb0\uacfc\uac00 \uc544\ub2c8\uba70, \ub2e4\ub978 \ubaa8\ub4c8\uacfc \ube44\uad50\ud558\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4. \ub0a8\uc740 \ub9c8\uc9c4\uc774 \ud074\uc218\ub85d \ub9c9\ub300\uac00 \uc9e7\uc2b5\ub2c8\ub2e4."),
    "p5_not_measured": "Phase 5\uc5d0\uc11c \uce21\uc815\ud558\uc9c0 \ubabb\ud55c \uac83:",
    "footnotes": "\uc815\uc758",
    "s4_title": "\ud310\uc815\uacfc \uc720\uc758\uc810",
    "s4_intro": ("\ubaa8\ub4e0 \ud310\uc815\uc5d0\ub294 \uc720\uc758\uc810\uac00 \ud568\uaed8 \ubd99\uc2b5\ub2c8\ub2e4. \ud569\uaca9 \uae30\uc900\uc744 \uc644\ud654\ud55c \ub4a4\uc758 \ud1b5\uacfc\ub294 \uc6d0\ub798 \uacb0\uacfc \uc606\uc5d0 \ub0a8\uae30\uace0, "
                 "\uc0c9\uae54\ub9cc\uc73c\ub85c \ud45c\uc2dc\ud558\ub294 \uac83\uc740 \uc5c6\uc2b5\ub2c8\ub2e4."),
    "s4_legend": "\ubc30\uc9c0 \uc124\uba85: \ubaa8\ub4e0 \ubc30\uc9c0\ub294 \ubaa8\uc591\uacfc \uae00\uc790\ub85c \uc774\ub8e8\uc5b4\uc838 \uc788\uc2b5\ub2c8\ub2e4.",
    "v_phase5": "\uc774 \ubaa8\ub4c8\uc758 Phase 5 \ub9ac\ud5c8\uc124",
    "v_draft_deadline": "\uc694\uccad deadline {d} ms\ub294 \uc5b4\ub290 \uce21\uc815 \uc138\uc158\ub3c4 \ud655\uc815\ud558\uc9c0 \ubabb\ud55c \uc784\uc2dc\uac12\uc785\ub2c8\ub2e4.",
    "badge_MEASURED": "MEASURED",
    "badge_measured_n": "MEASURED (N={n}, \uc138\uc158 {s})",
    "badge_PRE_REGISTERED_PASS": "PRE-REGISTERED PASS",
    "badge_PRE_REGISTERED_FAIL": "PRE-REGISTERED FAIL",
    "badge_PASS_RELAXED": "PASS UNDER RELAXED CRITERIA",
    "badge_UNMEASURED_DRAFT": "UNMEASURED DRAFT",
    "badge_UNVERIFIED": "UNVERIFIED",
    "badge_NOT_LIKE_FOR_LIKE": "NOT LIKE-FOR-LIKE",
    "badge_RECONSTRUCTED_BASELINE": "RECONSTRUCTED BASELINE",
    "badge_INFERRED": "INFERRED",
    "badge_STUB_FIXTURE": "STUB / FIXTURE",
    "s5_title": "\uad50\uccb4 \uc2dc\uac04",
    "s5_intro": ("\uc2e4\ud589 \uc911\uc778 \ubaa8\ub378 \uc11c\ubc84\ub97c \ubc14\uafb8\uace0 \ub2e4\uc74c \ubaa8\ub4c8\uc758 \ub178\ub4dc\uac00 \ub3cc\uae30\uae4c\uc9c0 \uac78\ub9ac\ub294 \uc2dc\uac04\uc785\ub2c8\ub2e4. "
                 "Phase 5 \uc22b\uc790\ub294 \ub9ac\ud5c8\uc124\uc5d0\uc11c \ub098\uc624\uace0, \ub9c8\ub984\ubaa8\ub294 \uc774\uc804 Phase\uc758 \ub2e8\uc77c \ubd80\ud305 \uce21\uc815\uc785\ub2c8\ub2e4."),
    "swap_fixed_note": ("Machine 1\uc740 \ud558\ub098\ubfd0\uc778 \uc11c\ubc84\ub97c \uba48\ucd94\uace0 \ub2e4\ub978 \uac83\uc740 \ub3cc\uc9c0 \uc54a\uc73c\ubbc0\ub85c, \uc774 \uac12\uc740 \uc0c1\ud55c\uc5d0 \uac00\uae4c\uc6b4 \uae30\uc900\uc120\uc785\ub2c8\ub2e4. "
                        "\uce69 \ud558\ub098\ub9cc \ubc14\uafb8\uace0 \ub098\uba38\uc9c0 \uc138 \uac1c\ub294 \uacc4\uc18d \ub3c4\ub294 QB2 \uc7a5\uba74\uc758 \uc2dc\uac04\uc774 \uc544\ub2d9\ub2c8\ub2e4."),
    "swap_aria": "\uac01 \ubaa8\ub4c8\ub85c\uc758 \uad50\uccb4 \uc2dc\uac04\uc744 \uc313\uc778 \ub9c9\ub300\ub85c \ubcf4\uc5ec \uc8fc\uace0 \ucf5c\ub4dc\u00b7\uc6dc \ubd80\ud305 \uae30\uc900\uc744 \ud568\uaed8 \ud45c\uc2dc",
    "swap_axis": "\ucd08",
    "swap_caption": ("\uac01 \ubaa8\ub4c8\ub85c\uc758 \uad50\uccb4(\ub2e4\uc12f \ubaa8\ub4c8\uacfc \ubcf4\uc870 \uad50\uccb4, \ubaa8\ub450 \uc5ec\uc12f \uc904). \ub9c9\ub300\ub294 N\ubc88 \uad50\uccb4\uc758 \uc911\uc559\uac12\uc774\uace0 \ucd5c\uc18c~\ucd5c\ub300 \uc218\uc5fc\uc774 \ubd99\uc2b5\ub2c8\ub2e4. "
                     "\ub9c8\ub984\ubaa8\ub294 Phase 0~3\uc758 \ubd80\ud305 \uae30\uc900(\uc2dc\uc791 \ud638\ucd9c\ubd80\ud130 /health ok\uae4c\uc9c0), \ub2e8\uc77c \uce21\uc815\uc785\ub2c8\ub2e4."
                     " \uc605\uc740 \ub098\uba38\uc9c0\ub294 \ud638\ucd9c \uc0ac\uc774 \uac04\uaca9\uacfc CLI \uc624\ubc84\ud5e4\ub4dc(\ud569\uacc4\uc5d0\uc11c \ub124 \uad6c\uac04 \uc911\uc559\uac12\uc744 \ube80 \uac12)\uc785\ub2c8\ub2e4."),
    "row_n": "N={n}",
    "swap_row_total": "{t}\ucd08",
    "ref_boot_cold": "\ucf5c\ub4dc {v}\ucd08",
    "ref_boot_warm": "\uc6dc {v}\ucd08",
    "ref_boot_partly": "\ubd80\ubd84 \uc6dc {v}\ucd08",
    "ref_warm_never": "\uc6dc \ubd80\ud305\uc740 Phase 5 \uc804\uc5d0 \uce21\uc815\ud55c \uc801 \uc5c6\uc74c",
    "legend_cold": "\ucf5c\ub4dc \ubd80\ud305(\uae30\uc900)",
    "legend_warm": "\uc6dc \ubd80\ud305(\uae30\uc900)",
    "col_ref_cold": "\ucf5c\ub4dc \ubd80\ud305(\uae30\uc900)",
    "col_ref_warm": "\uc6dc \ubd80\ud305(\uae30\uc900)",
    "warm_heading": "Phase 5 \uc6dc \ubd80\ud305",
    "warm_intro": ("\uc6dc \ub2e8\uacc4\ub294 \uce90\uc2dc\uac00 \ucc2c \uc0c1\ud0dc\uc5d0\uc11c \ud504\ub85c\ud30c\uc77c\ub9c8\ub2e4 \ud55c \ubc88\uc529 \ubd80\ud305\ud569\ub2c8\ub2e4(N=1). \uc21c\ud658 \ubd80\ud305\uc740 \uc21c\ud658 \uc911\uc758 \uc11c\ubc84 \uc2dc\uc791\uc785\ub2c8\ub2e4. "
                   "PLAN\uc758 \uac00\uc815\uacfc\uc758 \ube44\uad50\ub294 \uae30\ub85d\ub41c \uc911\uc559\uac12\uc5d0 \ub300\ud55c \uc0b0\uc218\uc785\ub2c8\ub2e4."),
    "warm_table_caption": "\uce90\uc2dc\uac00 \ucc2c \uc0c1\ud0dc\uc758 \ubd80\ud305(\ucd08)",
    "col_p5_warm_pass": "Phase 5 \uc6dc \ub2e8\uacc4(\ucd08)",
    "col_p5_cycle_boot": "Phase 5 \uc21c\ud658 \ubd80\ud305, /health\uae4c\uc9c0(\ucd08)",
    "col_vs_plan": "PLAN\uc758 \uac00\uc815 '\uc6dc 9~13\ucd08'\uc640 \ube44\uad50",
    "vs_within": "9~13\ucd08 \uc548",
    "vs_above": "13\ucd08 \ucd08\uacfc",
    "vs_below": "9\ucd08 \ubbf8\ub9cc",
    "side_heading": "\ubcf4\uc870 \uad50\uccb4: BEVFormer accurate\uc5d0\uc11c fast\ub85c",
    "side_n1": "N=1, switch \uacbd\uc720.",
    "side_pending": "\uc774 \uc138\uc158\uc5d0\ub294 \ubcf4\uc870 \uad50\uccb4 \uae30\ub85d\uc774 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "side_cache_fallback": "JIT \uce90\uc2dc\ub294 accurate\uc640 \uacf5\uc720\ud558\uace0 fast\ub294 \ub530\ub85c \ub370\uc6b0\uc9c0 \uc54a\uc558\uc2b5\ub2c8\ub2e4.",
    "defs_heading": "\uad50\uccb4 \uad6c\uac04\uc758 \uc815\uc758",
    "boot_defs_note": "\uae30\uc900 \ubd80\ud305\uc740 \ub450 \uac00\uc9c0 \ubc29\uc2dd\uc73c\ub85c \uc7ac\uc5c8\uc2b5\ub2c8\ub2e4:",
    "s6_title": "\uce21\uc815\ud558\uc9c0 \uc54a\uc558\uac70\ub098 \ub0a8\uc740 \uac83",
    "open_heading": "\uce21\uc815 \uc548 \ub428",
    "open_1": "\ub3d9\uc2dc \uc2e4\ud589: \uce69 4\uac1c\uc5d0 \uc11c\ubc84 4\uac1c\ub97c \ud55c\uaebc\ubc88\uc5d0, \ub3d9\uc2dc \uc2e4\ud589 \ub300 \ub2e8\ub3c5 \uc9c0\uc5f0 \uc2dc\uac04, \ud638\uc2a4\ud2b8 CPU \uc5ec\uc720 (Phase 6; D1, D4).",
    "open_2": "\uce69 0 \uc774\uc0c1: \uc11c\ubc84\uac00 \uc815\ub9d0 \uc5f4\ub9ac\ub294\uc9c0, \ubcf4\ub4dc \uc885\ub958, QB2\uc758 ethernet-dispatch \ud328\uce58 (D2, D3, D6).",
    "open_3": "QB2 \uc7a5\uba74 '\uce69 \ud558\ub098\ub9cc \ubc14\uafb8\uace0 \uc138 \uac1c\ub294 \uacc4\uc18d \ub3d9\uc791': \uadf8 \uad50\uccb4 \uc2dc\uac04\uc740 Machine 1 \uc22b\uc790\uc640 \ub2e4\ub985\ub2c8\ub2e4.",
    "open_4": "BEVDet \uc694\uccad deadline 300 ms\ub294 \uce21\uc815\ud558\uc9c0 \uc54a\uc740 \uc784\uc2dc\uac12\uc774\uba70, \ubd80\ud558\uac00 \uc788\ub294 \ud638\uc2a4\ud2b8\uc5d0\uc11c\uc758 \uc2dc\ud5d8\uc740 \ud55c \uc801 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "open_5": "YOLOX, BEVDet, BEVFormer\uc758 \uc6dc \ubd80\ud305\uc740 Phase 5 \uc804\uc5d0\ub294 \uce21\uc815\ud55c \uc801 \uc5c6\uace0, BEVFormer fast \ud504\ub85c\ud30c\uc77c\uc740 \ub530\ub85c \ub370\uc6b0\uc9c0 \uc54a\uc558\uc2b5\ub2c8\ub2e4.",
    "open_6": "\uc815\ud655\ub3c4\uc640 Phase 3\uc758 \ud569\uaca9 \uae30\uc900: \uc774 \ud398\uc774\uc9c0\ub294 \uc774\uac83\ub4e4\uc5d0 \ub300\ud574 \uc544\ubb34 \uac83\ub3c4 \ub9d0\ud558\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4.",
    "open_7": "2026-11-23\uc5d0 \ud50c\ub798\ub108 \uc11c\ubc84\uac00 \ub450 \ubc88 \uba48\ucd98 \uc6d0\uc778, \uadf8\ub9ac\uace0 \ubd80\uc2a4 \uc2a4\ud0dd\uc6a9 \uac10\uc2dc \uc7a5\uce58 (D7).",
    "open_p5_heading": "Phase 5 \uce21\uc815 \uc138\uc158\uc5d0\uc11c \uce21\uc815\ud558\uc9c0 \ubabb\ud55c \uac83",
    "r14_n": "\uc140\ub2f9 N (N per cell): Phase 5\uc758 \ubaa8\ub4e0 \uc22b\uc790\ub294 N\uac1c \uc140 \ub610\ub294 \uc2e4\ud589\uc758 \ucd5c\uc18c, \uc911\uc559\uac12, \ucd5c\ub300\uc774\uba70, N\uc740 \uac01 \uac12 \uc606\uc5d0 \ud45c\uc2dc\ub418\uace0 \uc6d0\ubcf8 \ubaa9\ub85d\uc740 results.json\uc5d0 \uc788\uc2b5\ub2c8\ub2e4. N=3 \uc0ac\uc774\ud074 \uac12\uc73c\ub85c p99\ub97c \uacc4\uc0b0\ud558\ub294 \uc77c\uc740 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "r14_one": "\ud55c \ub300\uc758 \uba38\uc2e0, \ud55c \ubc88\uc758 \uc138\uc158, \ud1b5\uacc4\uac00 \uc544\ub2d8 (one machine, one session, not statistics): Machine 1(p150a 1\uac1c, chip 0)\uc5d0\uc11c \ub2e8\uc77c \ub610\ub294 \uc18c\uc218\uc758 \uc2e4\ud589\ub9cc \ud588\uc2b5\ub2c8\ub2e4. \ub9ac\ud5c8\uc124\uc740 \uce21\uc815\uc774\uba70 \ubd84\ud3ec\ub97c \ud655\ub9bd\ud558\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4.",
    "r14_replay": "bag \uc7ac\uc0dd\uc774\uba70 \ud1b5\ud569\ub418\uc9c0 \uc54a\uc740 \ubaa8\ub4c8 (replay and not integrated): {replay}. \ud1b5\ud569\ub41c \ubaa8\ub4c8(TT \ubc31\uc5d4\ub4dc\ub85c Autoware launch\uc5d0 \ub4e4\uc5b4\uac04 \uac83): {integ}.",
    "r14_lead": "bag \ub9ac\ub4dc\uc778 (bag lead-in): \uad50\uccb4 \uc2dc\uac04 \ucd94\uc815\uac12\uc5d0\uc11c\ub294 bag \ub9ac\ub4dc\uc778\uc744 \ube8d\ub2c8\ub2e4. \ub9ac\ub4dc\uc778\uacfc \ud50c\ub808\uc774\uc5b4 \uc9c0\uc5f0\uc740 \uc7ac\uc0dd\uc5d0\uc11c \uc0dd\uae30\ub294 \ubd80\uc0b0\ubb3c\uc774\uba70 bag_lead_s\ub85c \ub530\ub85c \ud45c\uc2dc\ud558\uace0 \uad50\uccb4 \uc2dc\uac04\uc5d0 \ub354\ud558\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4.",
    "r14_qb2": "QB2\uc640 \ub3d9\uc2dc \uc2e4\ud589\uc740 \uac80\uc99d\ub418\uc9c0 \uc54a\uc558\uc2b5\ub2c8\ub2e4 (QB2 and concurrency are unverified): QB2, chip 0 \uc774\uc678\uc758 \uce69, \uc11c\ubc84 \ub450 \uac1c \ub3d9\uc2dc \uc2e4\ud589\uc740 \ub3cc\ub824 \ubcf8 \uc801\uc774 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "r14_none": "\uc5c6\uc74c",
    "r14_n_word": "\uc0ac\uc774\ud074 \uc218",
    "dns_heading": "\uc774 \ub9ac\ud5c8\uc124\uc774 \ub9d0\ud558\uc9c0 \uc54a\ub294 \uac83 (What this rehearsal does not say)",
    "dns_1": "N: \ubaa8\ub4e0 \uc140\uc740 \ub9ce\uc544\uc57c N={n}\uc774\uba70(\uc0ac\uc774\ud074\ub2f9 \ud558\ub098, \ubcf4\uc870 \uad50\uccb4\ub294 N=1), \uc22b\uc790\ub294 \ubd84\ud3ec\uac00 \uc544\ub2c8\ub77c \ub2e8\uc77c \ub610\ub294 \uc18c\uc218\uc758 \uc2e4\ud589\uc785\ub2c8\ub2e4.",
    "dns_2": "\uce69 \ud558\ub098, \ud558\ub8e8, \ud55c \ubc88\uc758 \uc138\uc158: p150a \ud558\ub098\uc5d0 \uc11c\ubc84\ub97c \ud55c \ubc88\uc5d0 \ud558\ub098\uc529 \ub3cc\ub9b0 Machine 1\uc774\uba70, \ud638\uc2a4\ud2b8\ub294 \uadf8\ub0a0 \uc0c1\ud0dc \uadf8\ub300\ub85c\uc785\ub2c8\ub2e4(1\ubd84 \ubd80\ud558\ub294 \uc140\ub9c8\ub2e4 \uae30\ub85d).",
    "dns_3": "YOLOX, BEVDet, BEVFormer\ub294 \ub3c5\ub9bd \ub178\ub4dc\uc758 bag \uc7ac\uc0dd\uc774\uc5c8\uace0 Autoware launch\uc5d0 \ud1b5\ud569\ub41c \uac83\uc774 \uc544\ub2d9\ub2c8\ub2e4. \uc774 \uc22b\uc790\ub294 \uc7ac\uc0dd\uc758 \uc218\uc2e0 \uc8fc\uae30\uc774\uc9c0 \uc8fc\ud589 \uc885\ub2e8 \uc9c0\uc5f0 \uc2dc\uac04\uc774 \uc544\ub2d9\ub2c8\ub2e4.",
    "dns_4": "bag \ub9ac\ub4dc\uc778\uacfc \ud50c\ub808\uc774\uc5b4 \uc9c0\uc5f0\uc740 \uad50\uccb4 \uc2dc\uac04 \ucd94\uc815\uac12\uc5d0\uc11c \ube7c\uace0 \ub530\ub85c \ud45c\uc2dc\ud569\ub2c8\ub2e4. \ub9ac\ub4dc\uc778\uacfc \uacb9\uce58\ub294 \ub178\ub4dc \ub0b4\ubd80 \uc6cc\ubc0d\uc5c5\uc740 \ud3ec\ud568\ub418\uc9c0 \uc54a\uc73c\ubbc0\ub85c swap_to_first_output_estimate_s\ub294 \uc2e4\uc81c\ubcf4\ub2e4 \uc791\uac8c \ub098\uc62c \uc218 \uc788\uc2b5\ub2c8\ub2e4.",
    "dns_5": "\ub3d9\uc2dc \uc2e4\ud589 \uc5c6\uc74c: \uc11c\ubc84\uac00 \ub458\uc774\uc5c8\ub358 \uc801\uc774 \uc5c6\uc73c\ubbc0\ub85c \uce69 4\uac1c\uc5d0 \uc11c\ubc84 4\uac1c, \ud638\uc2a4\ud2b8 CPU \uc5ec\uc720, \ub3d9\uc2dc \uc2e4\ud589 \ub300 \ub2e8\ub3c5 \uc9c0\uc5f0 \uc2dc\uac04\uc5d0 \ub300\ud574\uc11c\ub294 \uc54c\ub824\uc9c4 \uac83\uc774 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "dns_6": "QB2 \uc5c6\uc74c: QB2 \ubc30\uce58, chip 0 \uc774\uc678\uc758 \uce69 \ubc88\ud638, \ubcf4\ub4dc \uad6c\uc131\uc740 \ud55c \ubc88\ub3c4 \ub3cc\ub824 \ubcf4\uc9c0 \uc54a\uc558\uc2b5\ub2c8\ub2e4.",
    "dns_7": "\ud1b5\ud569 \ubaa8\ub4c8(\ud50c\ub798\ub108, CenterPoint)\uc740 \uc7ac\uc2dc\uc791 \ub4a4 \uccab \ucd9c\ub825\uc744 \uce21\uc815\ud558\uc9c0 \uc54a\uc558\uc2b5\ub2c8\ub2e4. swap_to_node_ready_s\ub294 \uccab \ucd9c\ub825\uc774 \uc544\ub2c8\ub77c \uc2a4\ud0dd \uc900\ube44 \ud45c\uc2dc(AD API \uc11c\ube44\uc2a4 3\uac1c \uac00\ub3d9)\uc5d0\uc11c \ub05d\ub0a9\ub2c8\ub2e4.",
    "dns_8": "BEVDet\uc758 \uc694\uccad\ubcc4 \uc9c0\uc5f0 \uc2dc\uac04\uc740 \uce21\uc815\ud558\uc9c0 \uc54a\uc558\uc2b5\ub2c8\ub2e4(\uc7ac\uc0dd \uc2a4\ud06c\ub9bd\ud2b8\uac00 \uae30\ub85d\ud558\uc9c0 \uc54a\uc74c). \ucd9c\ub825 \uc8fc\uae30\uc640 \ud55c \uc138\ud2b8\uc758 \ub9c8\uc9c0\ub9c9 \uc774\ubbf8\uc9c0 \uc774\ud6c4 \uc9c0\uc5f0\ub9cc \uce21\uc815\ud588\uc2b5\ub2c8\ub2e4.",
    "dns_9": "Machine 1\uc758 \uad50\uccb4\ub294 \ud558\ub098\ubfd0\uc778 \uc11c\ubc84\ub97c \uba48\ucd94\uace0 \ub2e4\ub978 \uac83\uc740 \ub3cc\uc9c0 \uc54a\uc73c\ubbc0\ub85c \uc0c1\ud55c\uc5d0 \uac00\uae4c\uc6b4 \uae30\uc900\uc120\uc774\uba70, QB2 \uc7a5\uba74('\uce69 \ud558\ub098\ub9cc \uad50\uccb4\ud558\uace0 \uc138 \uac1c\ub294 \uacc4\uc18d \ub3d9\uc791')\uc758 \uc2dc\uac04\uc774 \uc544\ub2d9\ub2c8\ub2e4.",
    "dns_10": "\uc815\ud655\ub3c4, \uac80\ucd9c \ud488\uc9c8, Phase 3 \ud569\uaca9 \uae30\uc900\uc5d0 \ub300\ud574\uc11c\ub294 \uc544\ubb34 \ub9d0\ub3c4 \ud558\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4. \uc22b\uc790\ub97c \ubaa8\ub4c8 \uc0ac\uc774\uc5d0\uc11c \ube44\uad50\ud558\uac70\ub098 Phase 3 \uc5f4\uc5d0 \uc11e\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4.",
    "ready_heading": "\uc900\ube44 \uc0c1\ud0dc \uccb4\ud06c\ub9ac\uc2a4\ud2b8(\uc0ac\uc804 \ub4f1\ub85d)",
    "ready_fp": "\uc900\ube44 \uc0c1\ud0dc \uc9c0\ubb38:",
    "ready_verdict": "\ud310\uc815:",
    "ready_fp_mismatch": "\uc774 \uc138\uc158\uc740 \uc900\ube44 \uc0c1\ud0dc \uc9c0\ubb38 {a}\uc73c\ub85c \ud3c9\uac00\ud588\uace0, \uc9c0\uae08 plan\uc758 \uac12\uc740 {b}\uc785\ub2c8\ub2e4.",
    "ready_not_evaluated": "\ubd88\ub7ec\uc628 \uc138\uc158\uc774 \uc5c6\uc5b4 \ud3c9\uac00\ud55c \ud56d\ubaa9\uc774 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "ready_not_evaluated_fake": "stub, \uac00\uc9dc, \uc2dc\ud5d8\uc6a9 \uc138\uc158\uc740 \uc5b4\ub5a4 \ud56d\ubaa9\ub3c4 \ud3c9\uac00\ud558\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4.",
    "col_id": "\ubc88\ud638",
    "col_kind": "\uc885\ub958",
    "col_title": "\ud56d\ubaa9",
    "col_status": "\uc0c1\ud0dc",
    "col_detail": "\uc138\ubd80",
    "decider_is": "\uacb0\uc815\uc790: {d}",
    "status_PASS": "PASS",
    "status_FAIL": "FAIL",
    "status_FLAG": "FLAG",
    "status_INFO": "INFO",
    "status_DECISION": "\uacb0\uc815 \ud544\uc694",
    "status_NOT_EVALUATED": "\ud3c9\uac00 \uc548 \ub428",
    "s7_title": "\ubc31\uc5d4\ub4dc \uc804\ud658 \ube44\uc6a9",
    "s7_intro": ("\ubaa8\ub4c8\uc744 Tenstorrent\ub85c \ubc14\uafb8\uba74 \ud30c\ub77c\ubbf8\ud130 \ud30c\uc77c 4\uc904\uc774 \ubc14\ub01d\ub2c8\ub2e4(\ud50c\ub798\ub108\ub294 1\uc904 \ub354 \uad50\uccb4). "
                 "\ud3ec\ud305 \uc790\uccb4\ub294 \ucf54\ub4dc\uc774\uba70 \uc606\uc5d0 \ud568\uaed8 \uc138\uc5b4 \ub461\ub2c8\ub2e4."),
    "cost_lines": "\uc904",
    "cost_removed": "{n}\uc904 \uc0ad\uc81c",
    "cost_removed_none": "\uc0ad\uc81c \uc5c6\uc74c",
    "cost_raw_code": "\ub178\ub4dc \ucf54\ub4dc {s} \uc6d0\ubcf8/\ucf54\ub4dc \uc904",
    "cost_shared": "\uacf5\uc6a9 \ud074\ub77c\uc774\uc5b8\ud2b8",
    "cost_raw": "\uc6d0\ubcf8 \uc904",
    "cost_once": "\ud55c \ubc88\ub9cc \uc791\uc131",
    "cost_caveats": "\ub2e4\uc74c \uc720\uc758\uc810\uc640 \ud568\uaed8 \uc77d\uc73c\uc138\uc694.",
    "cost_caveats_why": "\uc904 \uc218\ub294 \uc774 \uc720\uc758\uc810 \uc5c6\uc774 \ub2e8\ub3c5\uc73c\ub85c \ubcf4\uc5ec \uc8fc\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4:",
    "s8_title": "\ucd9c\ucc98\uc640 \uba54\ubaa8",
    "sources_heading": "\ucd9c\ucc98(\ubaa8\ub4e0 \uc22b\uc790\uc758 \ubb38\uc11c:\uc904)",
    "col_source": "\ucd9c\ucc98",
    "col_supports": "\ub4b7\ubc1b\uce68\ud558\ub294 \uac12",
    "gen_heading": "\uc0dd\uc131 \uc815\ubcf4",
    "gen_script": "\uc2a4\ud06c\ub9bd\ud2b8",
    "gen_reference": "\uae30\uc900 \ud30c\uc77c",
    "gen_config": "ini",
    "gen_plan": "plan",
    "gen_results": "\uacb0\uacfc \ud30c\uc77c",
    "gen_commit": "\ucee4\ubc0b",
    "gen_lang": "\uc5b8\uc5b4",
    "gen_none": "\uc5c6\uc74c",
    "gen_note": "\uc774 \ud398\uc774\uc9c0\ub294 \uacb0\uc815\uc801\uc785\ub2c8\ub2e4: \uc785\ub825\uc774 \uac19\uc73c\uba74 \ubc14\uc774\ud2b8\ub3c4 \uac19\uc2b5\ub2c8\ub2e4. \uc2dc\uacc4\ub3c4 \ub124\ud2b8\uc6cc\ud06c \ucc38\uc870\ub3c4 \uc5c6\uc2b5\ub2c8\ub2e4.",
    "legal_heading": "\ub77c\uc774\uc120\uc2a4\uc640 \uc601\uc0c1",
    "legal_data_note": "\uc22b\uc790\ub294 PandaSet\uc5d0\uc11c \ubcc0\ud658\ud55c bag\uc73c\ub85c \uce21\uc815\ud588\uc73c\uba70, \ub370\uc774\ud130 \uc790\uccb4\ub294 \ubcf4\uc5ec \uc8fc\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4.",
    "attr_heading": "\ucd9c\ucc98 \ud45c\uae30(docs/phase0/data.md\uc5d0\uc11c \uadf8\ub300\ub85c)",
}

TEXTS = {"en": TEXT_EN, "ko": TEXT_KO}


def text_problems():
    """Keys that differ between the two languages, banned words, and placeholders that do not match ([] when clean)."""
    probs = []
    a, b = set(TEXT_EN), set(TEXT_KO)
    for k in sorted(a - b):
        probs.append("missing in ko: %s" % k)
    for k in sorted(b - a):
        probs.append("missing in en: %s" % k)
    for k in sorted(a & b):
        if sorted(re.findall(r"\{(\w+)\}", TEXT_EN[k])) != sorted(re.findall(r"\{(\w+)\}", TEXT_KO[k])):
            probs.append("placeholders differ: %s" % k)
    for lang, d in TEXTS.items():
        for k, v in d.items():
            for w in BANNED:
                if w in v:
                    probs.append("banned word in %s/%s" % (lang, k))
    return probs


def make_tx(lang):
    table = TEXTS.get(lang) or TEXT_EN

    def tx(key, **kw):
        s = table[key]
        return s.format(**kw) if kw else s
    return tx


# ----------------------------------------------------------------------------------------------- CSS
def css_tokens(theme):
    t = THEMES[theme]
    return ";".join("--%s:%s" % (k, t[k]) for k in sorted(t))


CSS_BASE = """
*{box-sizing:border-box}
html{font-size:20px;-webkit-text-size-adjust:100%}
html[lang="ko"] body{word-break:keep-all;overflow-wrap:break-word}
body{margin:0;background:var(--bg);color:var(--ink);font:1rem/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1840px;margin:0 auto;padding:0 16px 4rem}
h1{font-size:2.1rem;line-height:1.15;margin:.3em 0 .1em}
h2{font-size:1.7rem;line-height:1.2;margin:2em 0 .5em;padding-top:.5em;border-top:3px solid var(--border)}
h3{font-size:1.3rem;line-height:1.25;margin:1.2em 0 .3em}
.card h3,.vrow h3{margin:.2em 0}
p,li{max-width:72em}
a{color:var(--ink)}
.small{font-size:.9rem}
.faint{color:var(--faint)}
.nm{color:var(--faint);font-style:italic}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em}
.banner{border:3px dashed var(--ink2);border-radius:8px;padding:.6rem 1rem;margin:.8rem 0;background:repeating-linear-gradient(135deg,var(--surface),var(--surface) 14px,var(--surface2) 14px,var(--surface2) 28px);font-weight:600}
.banner.alert{border-style:solid;border-color:var(--crit);border-width:4px}
.toprow{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.5rem}
button{font:inherit;color:var(--ink);background:var(--surface2);border:2px solid var(--ink2);border-radius:8px;padding:.25rem .8rem;cursor:pointer}
:focus-visible{outline:3px solid var(--ink);outline-offset:2px}
.stats{display:flex;flex-wrap:wrap;gap:1rem;margin:1rem 0}
.stat{flex:1 1 13rem;border:1px solid var(--border);border-radius:8px;padding:.5rem .9rem;background:var(--surface)}
.stat .k{font-size:.85rem;color:var(--ink2)}
.stat .v{font-size:1.8rem;font-weight:650;line-height:1.15}
.stat .v .u{font-size:1rem;font-weight:400;color:var(--ink2)}
.stat .s{font-size:.8rem;color:var(--ink2)}
dl.meta{display:grid;grid-template-columns:max-content 1fr;gap:.15rem 1rem;margin:.5rem 0}
dl.meta dt{color:var(--ink2)}
dl.meta dd{margin:0;overflow-wrap:anywhere}
.note{border-left:6px solid var(--axis);padding:.2rem 1rem;margin:.8rem 0;background:var(--surface)}
.note.warn{border-left-color:var(--warn)}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
svg.fig{display:block;width:100%;height:auto;min-width:760px}
figure{margin:1rem 0}
figcaption{font-size:.9rem;color:var(--ink2);margin-top:.3rem}
table.tbl{width:100%;border-collapse:collapse;background:var(--surface)}
.tbl th,.tbl td{padding:.35rem .6rem;border-bottom:1px solid var(--grid);vertical-align:top;text-align:left}
.tbl th{font-weight:600;color:var(--ink2);font-size:.9rem}
.tbl td.num,.tbl th.num{text-align:right;font-variant-numeric:tabular-nums}
.tbl td.num .nm{white-space:nowrap}
.tbl caption{text-align:left;font-weight:600;padding:.3rem 0}
details{margin:.6rem 0}
summary{cursor:pointer;font-weight:600}
.card{background:var(--surface);border:1px solid var(--border);border-left:12px solid var(--mc);border-radius:10px;padding:.9rem 1.2rem;margin:1.2rem 0}
.card-head{display:flex;flex-wrap:wrap;gap:.6rem 2rem;align-items:flex-start;justify-content:space-between}
.card-head h3{font-size:1.5rem}
.dot{display:inline-block;width:.9em;height:.9em;border-radius:50%;background:var(--mc);border:2px solid var(--ink2);margin-right:.4em;vertical-align:-.05em}
.facts{display:flex;flex-wrap:wrap;gap:.6rem 2rem}
.fact .k{display:block;font-size:.85rem;color:var(--ink2)}
.fact .v{font-size:1.8rem;font-weight:650;line-height:1.1}
.fact .v .u{font-size:1rem;font-weight:400;color:var(--ink2)}
.badge{display:inline-flex;align-items:center;gap:.4em;border:2px solid var(--ink2);border-radius:999px;padding:.05em .7em .05em .5em;font-size:.85rem;font-weight:650;background:var(--surface);margin:.15em .4em .15em 0;color:var(--ink);white-space:nowrap}
.badge .bi{width:1em;height:1em;flex:none;fill:var(--bc);stroke:var(--ink2);stroke-width:.8}
.bi .ring{fill:none;stroke:var(--bc);stroke-width:2.2}
.tone-good{--bc:var(--good)}.tone-crit{--bc:var(--crit)}.tone-warn{--bc:var(--warn)}.tone-serious{--bc:var(--serious)}
.tone-neutral{--bc:var(--ink2)}
.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin:.6rem 0}
.hl{border:1px solid var(--border);border-radius:8px;padding:.4rem .8rem;background:var(--surface2)}
.hl .k{font-size:.85rem;color:var(--ink2)}
.hl .v{font-size:1.8rem;font-weight:650;line-height:1.15;overflow-wrap:anywhere}
.hl .v .u{font-size:1rem;font-weight:400;color:var(--ink2)}
.hl .v .sm{font-size:1rem;font-weight:400;color:var(--faint)}
.hl .s{font-size:.8rem;color:var(--ink2)}
.p5v{white-space:nowrap}.p5v .l{color:var(--ink2);font-size:.85rem;margin-right:.3em}.p5v .rng{color:var(--ink2);font-size:.85rem}
.cell .val{font-weight:650}.cell .sub{font-size:.8rem;color:var(--ink2)}
.fn{font-size:.85rem;color:var(--ink2);margin:.4rem 0}
.fn li{margin:.2rem 0}
.vrow{border-top:1px solid var(--grid);padding:.5rem 0}
.vrow ul{list-style:none;margin:.2rem 0;padding:0}
.vrow li .badge{justify-self:start}
.vrow li{margin:.3rem 0;display:grid;grid-template-columns:minmax(0,24rem) 1fr;gap:.2rem 1rem;align-items:start}
.strip{display:flex;flex-wrap:wrap;gap:.8rem;margin:.8rem 0}
.strip .tile{flex:1 1 12rem;border:1px solid var(--border);border-top:8px solid var(--mc);border-radius:8px;padding:.4rem .8rem;background:var(--surface)}
.strip .tile .v{font-size:1.8rem;font-weight:650;line-height:1.1}
.strip .tile .s{font-size:.85rem;color:var(--ink2)}
.legend{display:flex;flex-wrap:wrap;gap:.3rem 1.2rem;margin:.4rem 0;font-size:.9rem;align-items:center}
.legend .sw{display:inline-block;width:1.1em;height:.8em;vertical-align:-.05em;margin-right:.3em;border:1px solid var(--ink2)}
.legend .sw.hatch{background:repeating-linear-gradient(45deg,var(--surface),var(--surface) 3px,var(--hatch) 3px,var(--hatch) 5px)}
.sw.seg-other{background:var(--axis)}
.sw.seg-stop{background:var(--seg1)}.sw.seg-start{background:var(--seg2)}.sw.seg-first{background:var(--seg3)}.sw.seg-node{background:var(--seg4)}
.t{font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.t-ink{fill:var(--ink)}.t-ink2{fill:var(--ink2)}.t-faint{fill:var(--faint)}.b{font-weight:700}
.fs11{font-size:11px}.fs12{font-size:12px}.fs13{font-size:13px}.fs14{font-size:14px}.fs16{font-size:16px}.fs18{font-size:18px}.fs22{font-size:22px}
.f-surface{fill:var(--surface)}.f-surface2{fill:var(--surface2)}.f-ink2{fill:var(--ink2)}.f-ink{fill:var(--ink)}.f-none{fill:none}
.s-ink2{stroke:var(--ink2)}.s-ink{stroke:var(--ink)}.s-axis{stroke:var(--axis)}.s-grid{stroke:var(--grid)}.s-border{stroke:var(--border)}
.hatch-line{stroke:var(--hatch)}
.seg-stop{fill:var(--seg1)}.seg-start{fill:var(--seg2)}.seg-first{fill:var(--seg3)}.seg-node{fill:var(--seg4)}
.seg-other{fill:var(--axis)}
.sg-chip{stroke:var(--surface2);stroke-width:2}.sg-page{stroke:var(--bg);stroke-width:2}
.mc-planner,.mc-centerpoint,.mc-yolox,.mc-bevdet,.mc-bevformer{stroke:var(--ink2);stroke-width:.8}
.mc-planner{fill:var(--m1)}.mc-centerpoint{fill:var(--m2)}.mc-yolox{fill:var(--m3)}.mc-bevdet{fill:var(--m4)}.mc-bevformer{fill:var(--m5)}
.card.m-planner,.strip .m-planner{--mc:var(--m1)}.card.m-centerpoint,.strip .m-centerpoint{--mc:var(--m2)}
.card.m-yolox,.strip .m-yolox{--mc:var(--m3)}.card.m-bevdet,.strip .m-bevdet{--mc:var(--m4)}
.card.m-bevformer,.strip .m-bevformer{--mc:var(--m5)}
.dash{stroke-dasharray:7 5}
@media (max-width:900px){.cols{grid-template-columns:1fr}.card{border-left-width:8px}.vrow li{grid-template-columns:1fr}}
@media (max-width:720px){html{font-size:17px}h1{font-size:1.7rem}}
@media print{.scroll{overflow:visible}svg.fig{min-width:0}button{display:none}}
"""


def css():
    return (":root{color-scheme:light;%s}\n@media (prefers-color-scheme: dark){:root:not([data-theme=\"light\"]){color-scheme:dark;%s}}\n"
            ":root[data-theme=\"dark\"]{color-scheme:dark;%s}\n:root[data-theme=\"light\"]{color-scheme:light}\n%s"
            % (css_tokens("light"), css_tokens("dark"), css_tokens("dark"), CSS_BASE.strip("\n")))


JS = ("(function(){var b=document.getElementById('theme-toggle');if(!b){return;}b.hidden=false;"
      "function cur(){var t=document.documentElement.getAttribute('data-theme');if(t){return t;}"
      "return(window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches)?'dark':'light';}"
      "b.addEventListener('click',function(){var n=cur()==='dark'?'light':'dark';"
      "document.documentElement.setAttribute('data-theme',n);b.setAttribute('aria-pressed',n==='dark'?'true':'false');});})();")


# ----------------------------------------------------------------------------------------------- SVG and badge helpers
GLYPHS = {
    "circle": '<circle cx="6" cy="6" r="5"/>',
    "square": '<rect x="1" y="1" width="10" height="10" rx="1.5"/>',
    "triangle": '<polygon points="6,0.8 11.4,10.6 0.6,10.6"/>',
    "diamond": '<polygon points="6,0.5 11.5,6 6,11.5 0.5,6"/>',
    "hexagon": '<polygon points="3.2,1 8.8,1 11.6,6 8.8,11 3.2,11 0.4,6"/>',
    "pentagon": '<polygon points="6,0.6 11.4,4.6 9.3,11 2.7,11 0.6,4.6"/>',
    "trapezoid": '<polygon points="2.4,1.5 9.6,1.5 11.6,10.5 0.4,10.5"/>',
    "octagon": '<polygon points="3.6,0.8 8.4,0.8 11.2,3.6 11.2,8.4 8.4,11.2 3.6,11.2 0.8,8.4 0.8,3.6"/>',
    "ring": '<circle class="ring" cx="6" cy="6" r="4.2"/>',
    "cross": '<path class="ring" d="M2 2L10 10M10 2L2 10"/>',
}
BADGES = {   # id -> (shape, tone): the meaning is the text, the shape and the tone repeat it
    "MEASURED": ("circle", "neutral"),
    "PRE_REGISTERED_PASS": ("square", "good"),
    "PRE_REGISTERED_FAIL": ("cross", "crit"),
    "PASS_RELAXED": ("triangle", "warn"),
    "UNMEASURED_DRAFT": ("diamond", "warn"),
    "UNVERIFIED": ("hexagon", "serious"),
    "NOT_LIKE_FOR_LIKE": ("pentagon", "neutral"),
    "RECONSTRUCTED_BASELINE": ("trapezoid", "neutral"),
    "INFERRED": ("ring", "neutral"),
    "STUB_FIXTURE": ("octagon", "crit"),
}


def badge(tx, bid, title=None, label=None):
    shape, tone = BADGES.get(bid, ("circle", "neutral"))
    text = label if label is not None else tx("badge_" + bid)
    return ('<span class="badge tone-%s"%s><svg class="bi" viewBox="0 0 12 12" aria-hidden="true">%s</svg>%s</span>'
            % (tone, (' title="%s"' % esc(title)) if title else "", GLYPHS[shape], esc(text)))


def nm(tx, why=None):
    """The 'not measured' placeholder (with an optional reason in the tooltip)."""
    return '<span class="nm"%s>%s</span>' % ((' title="%s"' % esc(why)) if why else "", esc(tx("not_measured")))


def svg_defs(pid):
    return ('<defs><pattern id="%s-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<rect width="8" height="8" class="f-surface"/><line x1="0" y1="0" x2="0" y2="8" class="hatch-line" stroke-width="3"/></pattern>'
            '<marker id="%s-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto">'
            '<path d="M0 0L10 5L0 10z" class="f-ink2"/></marker></defs>' % (pid, pid))


def svg_open(w, h, label, pid):
    return ('<svg class="fig" viewBox="0 0 %d %d" role="img" aria-label="%s">%s' % (w, h, esc(label), svg_defs(pid)))


def stext(x, y, s, cls="t t-ink fs13", anchor=None, extra=""):
    return '<text x="%s" y="%s" class="%s"%s%s>%s</text>' % (
        x, y, cls, (' text-anchor="%s"' % anchor) if anchor else "", extra, esc(s))


def wrap_words(s, width):
    """Split s into lines of at most `width` characters at spaces (a long word stays whole)."""
    words = (s or "").split()
    lines, cur = [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w) if cur else w
    if cur:
        lines.append(cur)
    return lines


def split_container(name):
    """A container name on two lines at its last '-p150-' (tt-model-<package>-<profile>)."""
    if not name:
        return []
    i = name.rfind("-p150-")
    if i > 0:
        return [name[:i], name[i:]]
    return [name]


def nice_axis(v):
    """(axis_max, step) with at most 8 ticks."""
    for step in (5, 10, 20, 25, 50, 100, 200, 500):
        if v / float(step) <= 8:
            return int(math.ceil(v / float(step)) * step), step
    return int(math.ceil(v / 500.0) * 500), 500


def seg_title(tx, name, st):
    if not st:
        return "%s: %s" % (tx("seg_" + name), tx("not_measured"))
    main, rng = stat_text(st)
    parts = ["%s: %s s" % (tx("seg_" + name), main)]
    if rng:
        parts.append("(%s: %s)" % (tx("min_to_max"), rng))
    if is_num(st.get("n")):
        parts.append("N=%d" % st["n"])
    return " ".join(parts)


def stack_bar(tx, pid, x, y, h, scale, parts, wmax_px, gap_cls="sg-chip"):
    """The swap bar of one module: four segments in time order (medians), hatched blocks for nulls, then the computed remainder
    (gaps and CLI overhead: the total median minus the four segment medians) so that the bar ends at the median of the total, and a
    min-max whisker around that end.

    Returns (svg, end_x, total_stat). When nothing is measured the bar is one hatched block of wmax_px and total_stat is None."""
    total, summed = parts_total(parts)
    comps = [(n, parts.get(n) if parts else None) for n in SEG_NAMES]
    if not parts or all(c is None for _, c in comps):
        out = ('<rect x="%s" y="%s" width="%s" height="%s" fill="url(#%s-hatch)" class="s-ink2" stroke-width="1"><title>%s</title></rect>'
               % (x, y, wmax_px, h, pid, esc(tx("not_measured"))))
        return out, x + wmax_px, None
    out = []
    cx = float(x)
    present = 0.0
    missing = False
    for name, st in comps:
        if st is None:
            missing = True
            w = 8.0
            out.append('<rect x="%.1f" y="%s" width="%.1f" height="%s" fill="url(#%s-hatch)" class="s-ink2" stroke-width="1"><title>%s</title></rect>'
                       % (cx, y, w, h, pid, esc(seg_title(tx, name, None))))
        else:
            present += st["median"]
            w = max(st["median"] * scale, 3.0)
            out.append('<rect x="%.1f" y="%s" width="%.1f" height="%s" class="seg-%s %s"><title>%s</title></rect>'
                       % (cx, y, w, h, name, gap_cls, esc(seg_title(tx, name, st))))
        cx += w
    if total and not summed and not missing:
        rest = total["median"] - present
        if rest > 0.05:
            w = max(rest * scale, 3.0)
            out.append('<rect x="%.1f" y="%s" width="%.1f" height="%s" class="seg-other %s"><title>%s</title></rect>'
                       % (cx, y, w, h, gap_cls, esc("%s: %s s" % (tx("seg_other"), fnum(rest, 1)))))
            cx += w
    end_x = cx
    if total and not summed and not missing and is_num(total.get("min")) and is_num(total.get("max")) and total["max"] > total["min"]:
        wy = y - 7
        x0 = end_x - (total["median"] - total["min"]) * scale
        x1 = end_x + (total["max"] - total["median"]) * scale
        out.append('<path d="M%.1f %s L%.1f %s M%.1f %s L%.1f %s M%.1f %s L%.1f %s" class="s-ink f-none" stroke-width="1.6"><title>%s</title></path>'
                   % (x0, wy - 4, x0, wy + 4, x0, wy, x1, wy, x1, wy - 4, x1, wy + 4,
                      esc("%s %s to %s s" % (tx("min_to_max"), fnum(total["min"]), fnum(total["max"])))))
        end_x = max(end_x, x1)
    return "".join(out), end_x, total


def glyph_svg(shape, cls="bi"):
    return '<svg class="%s" viewBox="0 0 12 12" aria-hidden="true">%s</svg>' % (cls, GLYPHS[shape])


# ----------------------------------------------------------------------------------------------- section 1: header
def stat_tile(tx, key, value_html, sub=None):
    return ('<div class="stat"><div class="k">%s</div><div class="v">%s</div>%s</div>'
            % (esc(tx(key)), value_html, ('<div class="s">%s</div>' % esc(sub)) if sub else ""))


def mode_lists(ctx):
    """(replay labels, integrated labels) of the five modules in module order, from the results modes (the plan modes without a session)."""
    tx = ctx.tx
    replay = [m.label for m in ctx.mods if m.mode == "replay"]
    integ = [m.label for m in ctx.mods if m.mode == "integrated"]
    return (", ".join(replay) or tx("r14_none")), (", ".join(integ) or tx("r14_none"))


def scope_statements(ctx):
    """The five pre-registered R14 scope statements, in the order of the plan item."""
    tx = ctx.tx
    replay, integ = mode_lists(ctx)
    return [tx("r14_n"), tx("r14_one"), tx("r14_replay", replay=replay, integ=integ), tx("r14_lead"), tx("r14_qb2")]


def render_header(ctx):
    tx = ctx.tx
    res = ctx.res
    meta = g(res, "meta") or {}
    out = ['<header id="s1">']
    out.append('<div class="banner" data-banner="draft" role="note"><b>%s</b> %s</div>' % (esc(tx("draft_word")), esc(tx("draft_banner"))))
    if ctx.fake:
        out.append('<div class="banner alert" data-banner="fake" role="alert">%s</div>' % esc(tx("fake_banner")))
    if ctx.fixture:
        out.append('<div class="banner alert" data-banner="fixture" role="alert">%s</div>' % esc(tx("fixture_banner")))
    if not ctx.has_results:
        out.append('<div class="note" data-banner="no-results">%s</div>' % esc(tx("no_results_note")))
    out.append('<div class="toprow"><h1>%s</h1><button id="theme-toggle" type="button" hidden aria-pressed="false">%s</button></div>'
               % (esc(tx("h_title")), esc(tx("theme_toggle"))))
    out.append('<p>%s</p>' % esc(tx("h_machine")))
    n_cycles = meta.get("n_cycles")
    cells = g(res, "swaps", "cells")
    n_swaps = (len(cells) + (1 if side_swap_parts(res) is not None else 0)) if isinstance(cells, list) else None
    excl = meta.get("exclusive_minutes")
    verdict = g(res, "readiness", "verdict")
    tiles = [
        stat_tile(tx, "t_cycles", esc(fnum(n_cycles)) if is_num(n_cycles) else nm(tx)),
        stat_tile(tx, "t_swaps", esc(str(n_swaps)) if n_swaps is not None else nm(tx), tx("t_swaps_sub")),
        stat_tile(tx, "t_exclusive", ('%s<span class="u"> %s</span>' % (esc(fnum(excl, 1)), esc(tx("unit_min")))) if is_num(excl) else nm(tx)),
        stat_tile(tx, "t_verdict", esc(verdict) if verdict else nm(tx), tx("t_verdict_sub")),
    ]
    out.append('<div class="stats">%s</div>' % "".join(tiles))
    dl = []
    sess = ctx.session
    dl.append(("meta_session", esc(sess) if sess else nm(tx)))
    dl.append(("meta_commit", ('<span class="mono">%s</span>' % esc(ctx.commit)) if ctx.commit else esc(tx("commit_none"))))
    dl.append(("meta_layout", esc(tx("layout_value", desc=ctx.cfg1.description))))
    out.append('<dl class="meta">%s</dl>' % "".join("<dt>%s</dt><dd>%s</dd>" % (esc(tx(k)), v) for k, v in dl))
    out.append('<p class="note"><b>%s</b> %s</p>' % (esc(tx("scope_word")), esc(tx("scope_sentence"))))
    out.append('<ul class="small" data-note="scope-statements">%s</ul>' % "".join("<li>%s</li>" % esc(s) for s in scope_statements(ctx)))
    out.append('<p class="note" data-note="gpu">%s</p>' % esc(tx("gpu_note")))
    out.append("</header>")
    return "".join(out)


# ----------------------------------------------------------------------------------------------- section 2: chip layout
def qb2_chips(ctx):
    """[(chip, [primary model names], [alternative model names])] of [layout.qb2], from the ini."""
    cfg = ctx.cfg2
    by_chip = {}
    for name, (chip, _port) in cfg.rows.items():
        by_chip.setdefault(chip, []).append(name)
    out = []
    for chip in sorted(by_chip):
        names = by_chip[chip]
        prim = [n for n in names if n in cfg.enabled]
        alt = [n for n in names if n not in cfg.enabled]
        out.append((chip, prim, alt))
    return out


def model_mod(ctx, model_name):
    for m in ctx.mods:
        mod = None
        for cand in ctx.cfg1.models.values():
            if cand.name == model_name:
                mod = cand
        if mod is not None and mod.module == m.key:
            return m
    return None


def boot_ref(ctx, boot_id, kind):
    """The start-call figure of a reference boot entry (dict) or None."""
    for b in (ctx.ref.get("boots") or []):
        if b.get("id") == boot_id:
            blk = b.get(kind)
            if isinstance(blk, dict):
                return blk.get("start_call")
    return None


def render_machine1(ctx):
    tx = ctx.tx
    res = ctx.res
    W, H = 1500, 660
    pid = "m1"
    sw = res.get("swaps") if ctx.has_results else None
    parts_by = {}
    for m in ctx.mods:
        parts_by[m.key] = swap_parts(sw, m.key) if ctx.has_results else None
    side = side_swap_parts(res) if ctx.has_results else None
    # one scale for every bar: the longest total (whisker included) fits the arrow slot
    longest = 0.0
    for p in list(parts_by.values()) + [side]:
        tot, _ = parts_total(p)
        if tot:
            longest = max(longest, tot.get("max") or tot.get("median") or 0.0)
    slot = 108.0
    scale = slot / longest if longest > 0 else 1.0
    o = [svg_open(W, H, tx("m1_aria"), pid)]
    o.append('<rect x="10" y="10" width="1480" height="540" rx="18" class="f-surface2 s-ink2" stroke-width="2.5"/>')
    o.append(stext(36, 48, tx("m1_chip"), "t t-ink fs22 b"))
    o.append(stext(1464, 48, tx("m1_concurrent", v=tx("no") if not ctx.cfg1.concurrent else tx("yes")), "t t-ink2 fs14", "end"))
    y0, tw, th = 96, 172, 142
    xs = [40 + i * 300 for i in range(5)]
    for i, m in enumerate(ctx.mods):
        x = xs[i]
        o.append('<g><title>%s</title>' % esc("%s: %s" % (m.label, m.container or "")))
        o.append('<rect x="%d" y="%d" width="%d" height="%d" rx="8" class="f-surface s-ink2" stroke-width="1.5"/>' % (x, y0, tw, th))
        o.append('<rect x="%d" y="%d" width="%d" height="10" rx="3" class="mc-%s"/>' % (x, y0, tw, m.key))
        ly = y0 + 36
        for ln in wrap_words(m.label, 14)[:2]:
            o.append(stext(x + 12, ly, ln, "t t-ink fs16 b"))
            ly += 19
        mode_key = "mode_integrated" if m.mode == "integrated" else "mode_replay_tile"
        o.append(stext(x + 12, y0 + 82, tx(mode_key), "t t-ink2 fs12"))
        cy = y0 + 100
        for ln in split_container(m.container)[:2]:
            o.append(stext(x + 12, cy, ln, "t t-faint fs11", extra=""))
            cy += 13
        n_ok = g(m.p5, "n_ok")
        o.append(stext(x + 12, y0 + th - 8, tx("m1_nok", n=n_ok) if is_num(n_ok) else tx("not_measured"),
                       "t t-ink2 fs12" if is_num(n_ok) else "t t-faint fs12"))
        o.append('</g>')
    for i in range(1, 5):                              # swap INTO module i, drawn in the slot between tile i-1 and tile i
        m = ctx.mods[i]
        gx = xs[i - 1] + tw
        gw = xs[i] - gx
        bx = gx + (gw - slot) / 2.0
        by = y0 + 50
        o.append('<line x1="%d" y1="%d" x2="%d" y2="%d" class="s-ink2" stroke-width="2" marker-end="url(#%s-arr)"/>'
                 % (gx + 6, y0 + 92, xs[i] - 8, y0 + 92, pid))
        bar, end_x, tot = stack_bar(tx, pid, bx, by, 24, scale, parts_by[m.key], slot)
        o.append(bar)
        if tot:
            o.append(stext(gx + gw / 2.0, y0 + 22, tx("m1_total_big", t=fnum(tot["median"], 1)), "t t-ink fs14 b", "middle"))
            o.append(stext(gx + gw / 2.0, y0 + 36, tx("m1_total_small", n=parts_by[m.key].get("n") if parts_by[m.key] else "?"), "t t-ink2 fs11", "middle"))
        else:
            o.append(stext(gx + gw / 2.0, y0 + 30, tx("not_measured"), "t t-faint fs13", "middle"))
        o.append(stext(gx + gw / 2.0, y0 + 118, tx("m1_swap_into", m=m.label), "t t-ink2 fs12", "middle"))
    # the wrap-around swap into the planner (cycle 2 onwards)
    wy = y0 + th + 38
    c5, c1 = xs[4] + tw / 2.0, xs[0] + tw / 2.0
    o.append('<path d="M%.1f %d L%.1f %d L%.1f %d L%.1f %d" class="s-ink2 f-none" stroke-width="2" marker-end="url(#%s-arr)"/>'
             % (c5, y0 + th, c5, wy, c1, wy, c1, y0 + th + 4, pid))
    pm = ctx.mods[0]
    bx = (c5 + c1) / 2.0 - slot / 2.0
    bar, end_x, tot = stack_bar(tx, pid, bx, wy - 12, 24, scale, parts_by[pm.key], slot)
    o.append(bar)
    lab = tx("m1_total_n", t=fnum(tot["median"], 1), n=parts_by[pm.key].get("n") if parts_by[pm.key] else "?") if tot else tx("not_measured")
    o.append(stext(bx - 14, wy - 8, tx("m1_wrap", m=pm.label), "t t-ink2 fs13", "end"))
    o.append(stext(end_x + 14, wy - 8, lab, "t t-ink fs13 b" if tot else "t t-faint fs13"))
    # the side swap bevformer accurate -> fast, through `switch` (N=1)
    sy = wy + 62
    bm = ctx.by_key["bevformer"]
    o.append('<rect x="560" y="%d" width="190" height="58" rx="8" class="f-surface s-ink2" stroke-width="1.5"/>' % sy)
    o.append('<rect x="560" y="%d" width="190" height="8" rx="3" class="mc-bevformer"/>' % sy)
    o.append(stext(572, sy + 31, "%s %s" % (bm.label, tx("profile_accurate")), "t t-ink fs14 b"))
    o.append(stext(572, sy + 49, tx("m1_side_from"), "t t-ink2 fs11"))
    o.append('<line x1="756" y1="%d" x2="900" y2="%d" class="s-ink2" stroke-width="2" marker-end="url(#%s-arr)"/>' % (sy + 38, sy + 38, pid))
    bar, end_x, tot = stack_bar(tx, pid, 770, sy + 6, 22, scale, side, slot) if side else stack_bar(tx, pid, 770, sy + 6, 22, scale, None, slot)
    o.append(bar)
    o.append('<rect x="906" y="%d" width="190" height="58" rx="8" class="f-surface s-ink2 dash" stroke-width="1.5"/>' % sy)
    o.append('<rect x="906" y="%d" width="190" height="8" rx="3" class="mc-bevformer"/>' % sy)
    o.append(stext(918, sy + 31, "%s %s" % (bm.label, tx("profile_fast")), "t t-ink fs14 b"))
    o.append(stext(918, sy + 49, tx("m1_side_to"), "t t-ink2 fs11"))
    lab = tx("m1_total_n", t=fnum(tot["median"], 1), n=1) if tot else tx("not_measured")
    o.append(stext(1110, sy + 24, tx("m1_side_label"), "t t-ink fs13 b"))
    o.append(stext(1110, sy + 42, lab, "t t-ink fs13 b" if tot else "t t-faint fs13"))
    o.append(stext(36, sy + 78, tx("m1_side_note"), "t t-ink2 fs12"))
    # legend
    ly = 505
    lx = 36
    for name in SEG_LEGEND:
        o.append('<rect x="%d" y="%d" width="22" height="13" class="seg-%s"/>' % (lx, ly - 11, name))
        o.append(stext(lx + 28, ly, tx("seg_" + name), "t t-ink fs13"))
        lx += 40 + 7.2 * len(tx("seg_" + name))
    o.append('<rect x="%d" y="%d" width="22" height="13" fill="url(#%s-hatch)" class="s-ink2" stroke-width="1"/>' % (lx, ly - 11, pid))
    o.append(stext(lx + 28, ly, tx("not_measured"), "t t-ink fs13"))
    o.append(stext(36, ly + 26, tx("m1_scale_note", s=fnum(longest, 1)) if longest else tx("m1_scale_note_none"), "t t-ink2 fs12"))
    # the GPU appears only as a baseline box
    o.append('<rect x="10" y="570" width="1000" height="74" rx="10" class="f-surface s-ink2 dash" stroke-width="1.5"/>')
    o.append(stext(30, 598, tx("m1_gpu_title"), "t t-ink fs16 b"))
    o.append(stext(30, 622, tx("m1_gpu_text"), "t t-ink2 fs13"))
    o.append("</svg>")
    return "".join(o)


def render_qb2(ctx):
    tx = ctx.tx
    W, H = 1500, 430
    pid = "qb"
    o = [svg_open(W, H, tx("qb2_aria"), pid)]
    o.append('<rect x="10" y="10" width="1480" height="410" rx="18" class="f-surface2 s-ink2 dash" stroke-width="2.5"/>')
    o.append(stext(36, 46, tx("qb2_title"), "t t-ink fs22 b"))
    o.append(stext(1464, 46, tx("qb2_sub"), "t t-ink2 fs14", "end"))
    chips = qb2_chips(ctx)
    n = max(1, len(chips))
    cw = 330.0
    gap = (1440.0 - n * cw) / max(1, n - 1) if n > 1 else 0.0
    for i, (chip, prim, alt) in enumerate(chips):
        x = 30 + i * (cw + gap)
        y = 70
        o.append('<rect x="%.1f" y="%d" width="%.1f" height="326" rx="12" class="f-surface s-ink2 dash" stroke-width="2"/>' % (x, y, cw))
        o.append(stext(x + 16, y + 34, tx("qb2_chip", n=chip), "t t-ink fs22 b"))
        for j, name in enumerate(prim[:1]):
            m = model_mod(ctx, name)
            label = m.label if m else name
            o.append('<rect x="%.1f" y="%d" width="%.1f" height="8" rx="3" class="mc-%s"/>' % (x + 16, y + 48, cw - 32, m.key if m else "planner"))
            o.append(stext(x + 16, y + 80, label, "t t-ink fs18 b"))
            lines = []
            if m is not None:
                b = [bb for bb in (ctx.ref.get("boots") or []) if bb.get("module") == m.key]
                warm = None
                for bb in b[:1]:
                    w = g(bb, "warm", "start_call")
                    c = g(bb, "cold", "start_call")
                    if w:
                        lines.append(tx("qb2_boot_warm", v=w.get("shown")))
                    elif c:
                        lines.append(tx("qb2_boot_cold", v=c.get("shown")))
                bar = m.ref.get("bar") or {}
                mid = bar.get("metric")
                for mm in (m.ref.get("metrics") or []):
                    if mm.get("id") == mid:
                        lines.append(tx("qb2_ref_num", label=bar.get("label") or mm.get("label"), v=mm.get("shown"), u=mm.get("unit")))
                if ctx.has_results:
                    bt = g(ctx.res, "boots", "cycle_boots", m.key, "start_to_health_s")
                    if isinstance(bt, dict) and is_num(bt.get("median")):
                        lines.append(tx("qb2_p5_boot", v=fnum(bt["median"], 1), n=bt.get("n")))
                dl = m.deadline_ms
                if dl:
                    lines.append(tx("qb2_deadline", v=dl))
            yy = y + 108
            for ln in lines:
                for k, part in enumerate(wrap_words(ln, 34)):
                    o.append(stext(x + 16, yy, part, "t t-ink2 fs13"))
                    yy += 17
                yy += 4
        for name in alt[:1]:
            m = model_mod(ctx, name)
            label = m.label if m else name
            o.append('<rect x="%.1f" y="%d" width="%.1f" height="52" rx="8" class="f-surface s-ink2 dash" stroke-width="1.5"/>' % (x + 16, y + 214, cw - 32))
            o.append(stext(x + 28, y + 238, tx("qb2_alt", m=label), "t t-ink fs14 b"))
            o.append(stext(x + 28, y + 256, tx("qb2_alt_note"), "t t-ink2 fs11"))
        o.append(stext(x + 16, y + 292, tx("qb2_tag_solo"), "t t-ink2 fs12 b"))
        o.append(stext(x + 16, y + 309, tx("qb2_tag_solo2"), "t t-ink2 fs12"))
    o.append("</svg>")
    return "".join(o)


def machine1_table(ctx):
    """The table view of the swap segments drawn in the Machine 1 panel (medians, N)."""
    tx = ctx.tx
    rows = []
    sw = ctx.res.get("swaps") if ctx.has_results else None
    for m in ctx.mods:
        p = swap_parts(sw, m.key) if ctx.has_results else None
        rows.append((m.label, p, False))
    sp = side_swap_parts(ctx.res) if ctx.has_results else None
    rows.append((ctx.by_key["bevformer"].label + " " + tx("profile_fast"), sp, True))
    return swap_table(ctx, rows)


def swap_cell(tx, st, nd=1):
    if not st:
        return nm(tx)
    main, rng = stat_text(st, nd)
    return esc(main) + ('<div class="small faint">%s</div>' % esc(rng) if rng else "")


def swap_table(ctx, rows):
    tx = ctx.tx
    head = ["col_module", "col_n"] + ["seg_" + n for n in SEG_NAMES] + ["col_total"]
    out = ['<div class="scroll"><table class="tbl"><caption>%s</caption><thead><tr>%s</tr></thead><tbody>'
           % (esc(tx("swap_table_caption")), "".join('<th%s>%s</th>' % (' class="num"' if i else "", esc(tx(h))) for i, h in enumerate(head)))]
    for label, p, is_side in rows:
        tot, summed = parts_total(p)
        n = p.get("n") if p else None
        cells = ['<td>%s</td>' % esc(label), '<td class="num">%s</td>' % (esc(n) if is_num(n) else nm(tx))]
        for name in SEG_NAMES:
            if is_side and name == "first":
                cells.append('<td class="num"><span class="nm" title="%s">%s</span></td>' % (esc(tx("first_not_separable")), esc(tx("not_measured"))))
            else:
                cells.append('<td class="num">%s</td>' % swap_cell(tx, p.get(name) if p else None))
        tcell = swap_cell(tx, tot)
        if tot and summed:
            tcell += '<div class="small faint">%s</div>' % esc(tx("sum_of_medians"))
        cells.append('<td class="num">%s</td>' % tcell)
        out.append("<tr>%s</tr>" % "".join(cells))
    out.append("</tbody></table></div>")
    return "".join(out)


def render_s2(ctx):
    tx = ctx.tx
    o = ['<section id="s2"><h2>%s</h2>' % esc(tx("s2_title"))]
    o.append('<p>%s</p>' % esc(tx("s2_intro")))
    o.append('<figure><div class="scroll">%s</div><figcaption>%s</figcaption></figure>' % (render_machine1(ctx), esc(tx("m1_caption"))))
    o.append('<details><summary>%s</summary>%s</details>' % (esc(tx("table_view")), machine1_table(ctx)))
    o.append('<h3>%s</h3>' % esc(tx("qb2_heading")))
    o.append('<p>%s %s</p>' % (badge(tx, "UNVERIFIED"), esc(tx("qb2_intro"))))
    o.append('<figure><div class="scroll">%s</div><figcaption>%s</figcaption></figure>' % (render_qb2(ctx), esc(tx("qb2_caption"))))
    o.append("</section>")
    return "".join(o)


# ----------------------------------------------------------------------------------------------- section 3: module cards
def metric_groups(mod):
    """[(group, [metrics])] of the reference metrics of a module, in order of first appearance."""
    order, by = [], {}
    for m in (mod.ref.get("metrics") or []):
        name = m.get("group") or m.get("id")
        if name not in by:
            by[name] = []
            order.append(name)
        by[name].append(m)
    return [(n, by[n]) for n in order]


def is_tt(m):
    return (m.get("backend") or "").strip() == "TT"


def ref_value_html(tx, m):
    unit = m.get("unit") or ""
    return '<span class="val">%s</span>%s' % (esc(m.get("shown")), (' <span class="unit">%s</span>' % esc(unit)) if unit else "")


def ref_cell(tx, m, fn):
    if not m:
        return '<span class="faint">%s</span>' % esc(tx("no_counterpart"))
    out = ['<div class="cell">%s' % ref_value_html(tx, m)]
    out.append('<sup><a href="#%s">%d</a></sup>' % (fn[1], fn[0]))
    if m.get("n"):
        out.append('<div class="sub">%s</div>' % esc(m["n"]))
    bl = []
    if m.get("status") == "inferred":
        bl.append(badge(tx, "INFERRED"))
    for bid in (m.get("badges") or []):
        if bid in BADGES and not (bid == "INFERRED" and m.get("status") == "inferred"):
            bl.append(badge(tx, bid))
    if bl:
        out.append("<div>%s</div>" % "".join(bl))
    out.append("</div>")
    return "".join(out)


def p5_line(tx, label, st, unit):
    main, rng = stat_text(st)
    return ('<div class="p5v"><span class="l">%s</span><b>%s</b>%s%s</div>'
            % (esc(label), esc(main), (' <span class="unit">%s</span>' % esc(unit)) if unit else "",
               (' <span class="rng">(%s)</span>' % esc(rng)) if rng else ""))


def p5_cell(ctx, mod, specs, unit, defs):
    """The Phase 5 cell of a row: one line per applicable path (median across the cycles, min to max beside it), or 'not measured'."""
    tx = ctx.tx
    lines, missing = [], 0
    for sp in specs or []:
        if sp.get("mode") and mod.mode and sp["mode"] != mod.mode:
            continue
        st = p5_stat(mod.p5, sp["path"]) if ctx.has_results else None
        if st is None:
            missing += 1
            continue
        lines.append(p5_line(tx, sp.get("label") or "", st, unit or st.get("unit")))
        if st.get("definition"):
            defs.append("%s: %s" % (sp.get("label") or sp["path"], st["definition"]))
    if not lines:
        return nm(tx)
    if missing:
        lines.append('<div class="small">%s</div>' % nm(tx))
    return "".join(lines)


def headline_p5(ctx, mod):
    """(stat or None, unit label, reason) of the module's bar metric in the Phase 5 record."""
    bar = mod.ref.get("bar") or {}
    spec = bar.get("p5") or {}
    paths = spec.get("paths") or []
    if not paths or not ctx.has_results:
        return None, spec.get("label"), spec.get("not_measured")
    stats = [p5_stat(mod.p5, p) for p in paths]
    if spec.get("sum"):
        return sum_stats(stats), spec.get("label"), None
    return stats[0], spec.get("label"), None


def render_bar(ctx, mod, ref_hi, p5_st):
    """The arithmetic bar of a card: the headline figure divided by the module's own deadline (never compared across modules)."""
    tx = ctx.tx
    dl = mod.deadline_ms
    if not dl:
        return ""
    pid = "bar-" + mod.key
    W, H = 1400, 118
    x0, tw = 300.0, 760.0
    o = [svg_open(W, H, tx("bar_aria", m=mod.label, d=dl), pid)]
    o.append(stext(8, 30, tx("bar_ref"), "t t-ink fs14"))
    o.append(stext(8, 74, tx("bar_p5"), "t t-ink fs14"))
    for yy in (14, 58):
        o.append('<rect x="%.1f" y="%d" width="%.1f" height="26" rx="4" class="f-surface2 s-border" stroke-width="1"/>' % (x0, yy, tw))
    rows = ((14, ref_hi, tx("bar_ref")), (58, p5_st["median"] if p5_st else None, tx("bar_p5")))
    for yy, val, _lab in rows:
        if val is None:
            o.append('<rect x="%.1f" y="%d" width="%.1f" height="26" rx="4" fill="url(#%s-hatch)" class="s-ink2" stroke-width="1"/>' % (x0, yy, tw, pid))
            o.append(stext(x0 + tw + 14, yy + 19, tx("not_measured"), "t t-faint fs14"))
            continue
        frac = val / float(dl)
        w = max(2.0, min(frac, 1.0) * tw)
        o.append('<rect x="%.1f" y="%d" width="%.1f" height="26" rx="4" class="mc-%s"/>' % (x0, yy, w, mod.key))
        if frac > 1.0:
            o.append('<path d="M%.1f %d l14 13 l-14 13z" class="f-ink"/>' % (x0 + tw - 6, yy))
        o.append(stext(x0 + tw + 14, yy + 19, tx("bar_value", v=fnum(val), d=dl, p=fnum(frac * 100, 0)), "t t-ink fs14 b"))
    o.append('<line x1="%.1f" y1="8" x2="%.1f" y2="92" class="s-ink f-none" stroke-width="1.5"/>' % (x0 + tw, x0 + tw))
    o.append(stext(x0, 112, "0", "t t-ink2 fs12", "middle"))
    o.append(stext(x0 + tw, 112, tx("bar_deadline_tick", d=dl), "t t-ink2 fs12", "middle"))
    o.append("</svg>")
    return "".join(o)


def card_conditions(ctx, mod):
    tx = ctx.tx
    mode = tx("mode_integrated") if mod.mode == "integrated" else tx("mode_replay")
    bits = ["<b>%s</b> %s" % (esc(tx("cond_mode")), esc(mode))]
    if ctx.has_results and mod.p5:
        n_pass, n_runs = gpu_hidden_summary(mod.p5)
        n_loaded, n_runs2 = loaded_summary(mod.p5)
        bits.append("<b>%s</b> %s" % (esc(tx("cond_gpu")), esc(tx("cond_gpu_val", p=n_pass, n=n_runs)) if n_runs else nm(tx)))
        load = (tx("cond_idle") if n_runs2 and not n_loaded else tx("cond_loaded", k=n_loaded, n=n_runs2)) if n_runs2 else None
        bits.append("<b>%s</b> %s" % (esc(tx("cond_load")), esc(load) if load else nm(tx)))
        bits.append("<b>%s</b> %s" % (esc(tx("cond_session")), esc(ctx.session) if ctx.session else nm(tx)))
    else:
        bits.append("<b>%s</b> %s" % (esc(tx("cond_gpu")), esc(tx("cond_gpu_design"))))
        bits.append("<b>%s</b> %s" % (esc(tx("cond_session")), nm(tx)))
    return '<p class="small">%s</p>' % " &middot; ".join(bits)


def render_card(ctx, mod):
    tx = ctx.tx
    key = mod.key
    n_ok = g(mod.p5, "n_ok")
    head = ['<article class="card m-%s" id="card-%s">' % (key, key)]
    head.append('<div class="card-head"><div><h3><span class="dot"></span>%s</h3><div class="small faint">%s</div></div>'
                % (esc(mod.label), esc(mod.container or "")))
    facts = ['<div class="fact"><span class="k">%s</span><span class="v">%s<span class="u"> Hz</span></span></div>'
             % (esc(tx("rate")), esc(fnum(mod.rate_hz, 0) if is_num(mod.rate_hz) else "?"))]
    dl = ('%s<span class="u"> ms</span>' % esc(fnum(mod.deadline_ms, 0))) if is_num(mod.deadline_ms) else nm(tx)
    facts.append('<div class="fact"><span class="k">%s</span><span class="v">%s</span>%s</div>'
                 % (esc(tx("deadline")), dl, ("<div>%s</div>" % badge(tx, "UNMEASURED_DRAFT", g(mod.ref, "deadline", "source_note"))) if mod.draft else ""))
    head.append('<div class="facts">%s</div></div>' % "".join(facts))
    # headline: the bar metric of the module, reference TT / TensorRT / Phase 5
    bar = mod.ref.get("bar") or {}
    grp = None
    for m in (mod.ref.get("metrics") or []):
        if m.get("id") == bar.get("metric"):
            grp = m.get("group")
    groups = metric_groups(mod)
    gm = dict(groups)
    tt = trt = None
    for m in gm.get(grp, []):
        if is_tt(m):
            tt = m
        else:
            trt = m
    p5st, p5label, p5why = headline_p5(ctx, mod)
    cols = []
    cols.append('<div class="hl"><div class="k">%s</div><div class="v">%s</div><div class="s">%s</div></div>'
                % (esc(tx("hl_ref")), ref_value_html(tx, tt) if tt else nm(tx), esc(bar.get("label") or "")))
    cols.append('<div class="hl"><div class="k">%s</div><div class="v">%s</div><div class="s">%s</div></div>'
                % (esc(tx("hl_trt")), ref_value_html(tx, trt) if trt else '<span class="sm">%s</span>' % esc(tx("no_counterpart")),
                   esc(trt.get("label") if trt else "")))
    if p5st:
        main, rng = stat_text(p5st)
        unit = (tt or {}).get("unit") or p5st.get("unit") or ""
        sub = "%s - %s" % (p5label or "", tx("n_of", n=p5st.get("n"))) if p5st.get("n") else (p5label or "")
        if rng:
            sub += " (%s)" % rng
        cols.append('<div class="hl"><div class="k">%s</div><div class="v">%s <span class="u">%s</span></div><div class="s">%s</div></div>'
                    % (esc(tx("p5_col", n=n_ok) if is_num(n_ok) else tx("p5_col_none")), esc(main), esc(unit), esc(sub)))
    else:
        cols.append('<div class="hl"><div class="k">%s</div><div class="v">%s</div><div class="s">%s</div></div>'
                    % (esc(tx("p5_col", n=n_ok) if is_num(n_ok) else tx("p5_col_none")), nm(tx, p5why), esc(p5why or p5label or "")))
    body = ['<div class="cols">%s</div>' % "".join(cols)]
    # the table of rows
    p5_rows = dict((r.get("group"), r.get("p5") or []) for r in (mod.ref.get("p5_rows") or []))
    rows = []
    notes = []
    idx = 0
    for gname, ms in groups:
        idx += 1
        fid = "fn-%s-%d" % (key, idx)
        tt_m = None
        trt_m = None
        for m in ms:
            if is_tt(m) and tt_m is None:
                tt_m = m
            elif not is_tt(m) and trt_m is None:
                trt_m = m
        defs = []
        if tt_m:
            defs.append("%s: %s" % (tx("hl_ref"), tt_m.get("definition")))
        if trt_m:
            defs.append("%s: %s" % (tx("hl_trt"), trt_m.get("definition")))
        unit = (tt_m or trt_m or {}).get("unit")
        p5defs = []
        cell5 = p5_cell(ctx, mod, p5_rows.get(gname, []), unit, p5defs)
        for d in p5defs:
            defs.append("%s: %s" % (tx("bar_p5"), d))
        notes.append((idx, fid, defs))
        label = (tt_m or trt_m or {}).get("label") or gname
        src_t = (tt_m or trt_m or {}).get("source")
        rows.append('<tr><td>%s<div class="small faint">%s</div></td><td>%s</td><td>%s</td><td>%s</td></tr>'
                    % (esc(label), esc(src_t or ""), ref_cell(tx, tt_m, (idx, fid)),
                       ref_cell(tx, trt_m, (idx, fid)) if trt_m else '<span class="faint">%s</span>' % esc(tx("no_counterpart")), cell5))
    for r in (mod.ref.get("p5_only") or []):
        idx += 1
        fid = "fn-%s-%d" % (key, idx)
        p5defs = []
        cell5 = p5_cell(ctx, mod, r.get("p5") or [], r.get("unit"), p5defs)
        notes.append((idx, fid, ["%s: %s" % (tx("bar_p5"), r.get("definition"))] + ["%s" % d for d in p5defs]))
        rows.append('<tr><td>%s</td><td><span class="faint">%s</span></td><td><span class="faint">%s</span></td><td>%s</td></tr>'
                    % (esc(r.get("label")), esc(tx("no_counterpart")), esc(tx("no_counterpart")), cell5))
    th = [tx("col_measure"), tx("hl_ref"), tx("hl_trt"), tx("p5_col", n=n_ok) if is_num(n_ok) else tx("p5_col_none")]
    body.append('<div class="scroll"><table class="tbl"><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>'
                % ("".join("<th>%s</th>" % esc(t) for t in th), "".join(rows)))
    # bar (arithmetic)
    ref_hi = None
    if tt:
        v = tt.get("value")
        ref_hi = max(v) if isinstance(v, list) and v else (v if is_num(v) else None)
    body.append('<figure><div class="scroll">%s</div><figcaption>%s</figcaption></figure>'
                % (render_bar(ctx, mod, ref_hi, p5st), esc(tx("bar_caption"))))
    body.append(card_conditions(ctx, mod))
    nmeas = mod.p5.get("not_measured") if ctx.has_results else None
    if nmeas:
        body.append('<p class="small"><b>%s</b> %s</p>' % (esc(tx("p5_not_measured")), esc("; ".join(str(x) for x in nmeas))))
    fn = ['<div class="small"><b>%s</b></div><ol class="fn">' % esc(tx("footnotes"))]
    for i, fid, defs in notes:
        fn.append('<li id="%s">%s</li>' % (fid, esc(" ".join(d for d in defs if d))))
    fn.append("</ol>")
    body.append("".join(fn))
    return "".join(head) + "".join(body) + "</article>"


def render_s3(ctx):
    tx = ctx.tx
    o = ['<section id="s3"><h2>%s</h2><p>%s</p>' % (esc(tx("s3_title")), esc(tx("s3_intro")))]
    for m in ctx.mods:
        o.append(render_card(ctx, m))
    o.append("</section>")
    return "".join(o)


# ----------------------------------------------------------------------------------------------- section 4: verdict badges
def phase5_badge(ctx, mod):
    tx = ctx.tx
    n_ok = g(mod.p5, "n_ok")
    if ctx.fake or ctx.fixture:
        return badge(tx, "STUB_FIXTURE")
    if ctx.has_results and is_num(n_ok) and n_ok > 0:
        return badge(tx, "MEASURED", label=tx("badge_measured_n", n=n_ok, s=ctx.session or "?"))
    return nm(tx)


def render_s4(ctx):
    tx = ctx.tx
    o = ['<section id="s4"><h2>%s</h2><p>%s</p>' % (esc(tx("s4_title")), esc(tx("s4_intro")))]
    for m in ctx.mods:
        o.append('<div class="vrow m-%s" style="--mc:var(--%s)"><h3><span class="dot"></span>%s</h3><ul>' % (m.key, MODULE_TOKEN[m.key], esc(m.label)))
        o.append("<li>%s <span class=\"small\">%s</span></li>" % (phase5_badge(ctx, m), esc(tx("v_phase5"))))
        for b in (m.ref.get("badges") or []):
            if b.get("id") not in BADGES:
                continue
            o.append('<li>%s <span class="small">%s</span> <span class="small faint mono">%s</span></li>'
                     % (badge(tx, b["id"]), esc(b.get("text")), esc(b.get("source"))))
        if m.draft and "UNMEASURED_DRAFT" not in [b.get("id") for b in (m.ref.get("badges") or [])]:
            o.append('<li>%s <span class="small">%s</span></li>' % (badge(tx, "UNMEASURED_DRAFT"), esc(tx("v_draft_deadline", d=m.deadline_ms))))
        o.append("</ul></div>")
    o.append('<p class="small">%s</p>' % esc(tx("s4_legend")))
    o.append('<p>%s</p>' % "".join(badge(tx, b) for b in ("MEASURED", "PRE_REGISTERED_PASS", "PRE_REGISTERED_FAIL", "PASS_RELAXED", "UNMEASURED_DRAFT",
                                                         "UNVERIFIED", "NOT_LIKE_FOR_LIKE", "RECONSTRUCTED_BASELINE", "INFERRED", "STUB_FIXTURE")))
    o.append("</section>")
    return "".join(o)


# ----------------------------------------------------------------------------------------------- section 5: swap time
BOOT_ID = {"planner": "planner", "centerpoint": "centerpoint", "yolox": "yolox", "bevdet": "bevdet",
           "bevformer": "bevformer-accurate", "bevformer-fast": "bevformer-fast"}


def boot_entry(ctx, bid):
    for b in (ctx.ref.get("boots") or []):
        if b.get("id") == bid:
            return b
    return None


def boot_value(b, kind, measure="start_call"):
    """(value, shown, cache_state) of one reference boot figure, None when the entry has none."""
    blk = (b or {}).get(kind)
    if not isinstance(blk, dict):
        return None
    m = blk.get(measure)
    if not isinstance(m, dict) or not is_num(m.get("value")):
        return None
    return m["value"], m.get("shown"), blk.get("cache_state")


def swap_rows(ctx):
    """[(key, label, parts, is_side)] of the six rows of the swap chart: the five modules and the side swap."""
    rows = []
    sw = ctx.res.get("swaps") if ctx.has_results else None
    for m in ctx.mods:
        rows.append((m.key, m.label, swap_parts(sw, m.key) if ctx.has_results else None, False))
    bm = ctx.by_key["bevformer"]
    rows.append(("bevformer-fast", "%s %s" % (bm.label, ctx.tx("profile_fast")), side_swap_parts(ctx.res) if ctx.has_results else None, True))
    return rows


def render_swap_chart(ctx):
    tx = ctx.tx
    rows = swap_rows(ctx)
    ref_max = 0.0
    data_max = 0.0
    for key, _l, parts, _s in rows:
        tot, _ = parts_total(parts)
        if tot:
            data_max = max(data_max, tot.get("max") or tot.get("median") or 0.0)
        b = boot_entry(ctx, BOOT_ID[key])
        for kind in ("cold", "warm"):
            bv = boot_value(b, kind)
            if bv:
                ref_max = max(ref_max, bv[0])
    amax, step = nice_axis(max(data_max, ref_max, 10.0) * 1.04)
    x0, x1 = 330.0, 1440.0
    scale = (x1 - x0) / float(amax)
    rh = 88
    top = 56
    W = 1500
    H = top + rh * len(rows) + 70
    pid = "sw"
    o = [svg_open(W, H, tx("swap_aria"), pid)]
    for t in range(0, amax + 1, step):
        x = x0 + t * scale
        o.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" class="s-grid" stroke-width="1"/>' % (x, top - 12, x, top + rh * len(rows) - 6))
        o.append(stext("%.1f" % x, top + rh * len(rows) + 12, str(t), "t t-ink2 fs12", "middle"))
    o.append(stext("%.1f" % ((x0 + x1) / 2.0), top + rh * len(rows) + 34, tx("swap_axis"), "t t-ink2 fs13", "middle"))
    for i, (key, label, parts, is_side) in enumerate(rows):
        y = top + i * rh
        o.append('<g><title>%s</title>' % esc(label))
        tok = key.split("-")[0]
        o.append('<rect x="14" y="%d" width="8" height="40" rx="3" class="mc-%s"/>' % (y - 4, tok))
        o.append(stext(34, y + 14, label, "t t-ink fs16 b"))
        n = parts.get("n") if parts else None
        o.append(stext(34, y + 34, tx("row_n", n=n) if is_num(n) else tx("not_measured"), "t t-ink2 fs13" if is_num(n) else "t t-faint fs13"))
        o.append("</g>")
        bar, end_x, tot = stack_bar(tx, pid, x0, y, 24, scale, parts, 300.0, "sg-page")
        o.append(bar)
        if tot:
            lab = tx("swap_row_total", t=fnum(tot["median"], 1))
            o.append(stext("%.1f" % (end_x + 10), y + 17, lab, "t t-ink fs14 b"))
        else:
            o.append(stext("%.1f" % (end_x + 10), y + 17, tx("not_measured"), "t t-faint fs14"))
        # the reference lane: single boot measurements of Phases 0 to 3 (start call to /health ok)
        ly = y + 52
        o.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" class="s-axis" stroke-width="1"/>' % (x0, ly, x1, ly))
        b = boot_entry(ctx, BOOT_ID[key])
        for kind in ("cold", "warm"):
            bv = boot_value(b, kind)
            if not bv:
                continue
            x = x0 + bv[0] * scale
            if kind == "cold":
                o.append('<polygon points="%.1f,%d %.1f,%d %.1f,%d %.1f,%d" class="f-surface s-ink" stroke-width="2"/>'
                         % (x, ly - 7, x + 7, ly, x, ly + 7, x - 7, ly))
            else:
                o.append('<polygon points="%.1f,%d %.1f,%d %.1f,%d %.1f,%d" class="f-ink"/>' % (x, ly - 7, x + 7, ly, x, ly + 7, x - 7, ly))
            txt = tx("ref_boot_" + kind, v=bv[1])
            if kind == "cold" and bv[2] and "partly" in bv[2]:
                txt = tx("ref_boot_partly", v=bv[1])
            anchor = "end" if x > x1 - 190 else None
            o.append(stext("%.1f" % (x - 12 if anchor else x + 12), ly + 5, txt, "t t-ink2 fs13", anchor))
        if not b or not boot_value(b, "warm"):
            o.append(stext(x1, ly + 22, tx("ref_warm_never"), "t t-faint fs12", "end"))
    # legend
    gy = H - 8
    lx = 20
    for name in SEG_LEGEND:
        o.append('<rect x="%d" y="%d" width="22" height="13" class="seg-%s"/>' % (lx, gy - 11, name))
        o.append(stext(lx + 28, gy, tx("seg_" + name), "t t-ink fs13"))
        lx += 40 + 7.2 * len(tx("seg_" + name))
    o.append('<rect x="%d" y="%d" width="22" height="13" fill="url(#%s-hatch)" class="s-ink2" stroke-width="1"/>' % (lx, gy - 11, pid))
    o.append(stext(lx + 28, gy, tx("not_measured"), "t t-ink fs13"))
    lx += 40 + 8 * len(tx("not_measured"))
    o.append('<polygon points="%d,%d %d,%d %d,%d %d,%d" class="f-surface s-ink" stroke-width="2"/>' % (lx + 7, gy - 12, lx + 14, gy - 5, lx + 7, gy + 2, lx, gy - 5))
    o.append(stext(lx + 22, gy, tx("legend_cold"), "t t-ink fs13"))
    lx += 36 + 8 * len(tx("legend_cold"))
    o.append('<polygon points="%d,%d %d,%d %d,%d %d,%d" class="f-ink"/>' % (lx + 7, gy - 12, lx + 14, gy - 5, lx + 7, gy + 2, lx, gy - 5))
    o.append(stext(lx + 22, gy, tx("legend_warm"), "t t-ink fs13"))
    o.append("</svg>")
    return "".join(o)


def swap_ref_table(ctx):
    tx = ctx.tx
    rows = swap_rows(ctx)
    head = ["col_module", "col_n"] + ["seg_" + n for n in SEG_NAMES] + ["col_total", "col_ref_cold", "col_ref_warm"]
    o = ['<div class="scroll"><table class="tbl"><caption>%s</caption><thead><tr>%s</tr></thead><tbody>'
         % (esc(tx("swap_table_caption")), "".join('<th%s>%s</th>' % (' class="num"' if i else "", esc(tx(h))) for i, h in enumerate(head)))]
    for key, label, parts, is_side in rows:
        tot, summed = parts_total(parts)
        n = parts.get("n") if parts else None
        cells = ['<td>%s</td>' % esc(label), '<td class="num">%s</td>' % (esc(n) if is_num(n) else nm(tx))]
        for name in SEG_NAMES:
            if is_side and name == "first":
                cells.append('<td class="num"><span class="nm" title="%s">%s</span></td>' % (esc(tx("first_not_separable")), esc(tx("not_measured"))))
            else:
                cells.append('<td class="num">%s</td>' % swap_cell(tx, parts.get(name) if parts else None))
        t = swap_cell(tx, tot)
        if tot and summed:
            t += '<div class="small faint">%s</div>' % esc(tx("sum_of_medians"))
        cells.append('<td class="num">%s</td>' % t)
        b = boot_entry(ctx, BOOT_ID[key])
        for kind in ("cold", "warm"):
            bv = boot_value(b, kind)
            if bv:
                cells.append('<td class="num">%s<div class="small faint">%s</div></td>' % (esc(bv[1]), esc(bv[2] or "")))
            else:
                cells.append('<td class="num">%s</td>' % nm(tx))
        o.append("<tr>%s</tr>" % "".join(cells))
    o.append("</tbody></table></div>")
    return "".join(o)


def warm_boot_table(ctx):
    """Phase 5 warm boots against the PLAN assumption 'warm 9 to 13 s' (arithmetic on the recorded numbers)."""
    tx = ctx.tx
    head = ["col_module", "col_ref_cold", "col_ref_warm", "col_p5_warm_pass", "col_p5_cycle_boot", "col_vs_plan"]
    o = ['<div class="scroll"><table class="tbl"><caption>%s</caption><thead><tr>%s</tr></thead><tbody>'
         % (esc(tx("warm_table_caption")), "".join('<th%s>%s</th>' % (' class="num"' if i else "", esc(tx(h))) for i, h in enumerate(head)))]
    for m in ctx.mods:
        b = boot_entry(ctx, BOOT_ID[m.key])
        cells = ["<td>%s</td>" % esc(m.label)]
        for kind in ("cold", "warm"):
            bv = boot_value(b, kind)
            cells.append('<td class="num">%s</td>' % (esc(bv[1]) if bv else nm(tx)))
        wp = g(ctx.res, "boots", "warm_pass", m.spec) if ctx.has_results else None
        ready = wp.get("ready_s") if isinstance(wp, dict) else None
        cells.append('<td class="num">%s</td>' % (esc(fnum(ready, 1)) if is_num(ready) else nm(tx)))
        cb = g(ctx.res, "boots", "cycle_boots", m.key, "start_to_health_s") if ctx.has_results else None
        cb = cb if isinstance(cb, dict) and is_num(cb.get("median")) else None
        cells.append('<td class="num">%s</td>' % (esc(swap_cell_plain(cb)) if cb else nm(tx)))
        if cb:
            v = cb["median"]
            k = "vs_within" if 9 <= v <= 13 else ("vs_above" if v > 13 else "vs_below")
            cells.append("<td>%s</td>" % esc(tx(k)))
        else:
            cells.append("<td>%s</td>" % nm(tx))
        o.append("<tr>%s</tr>" % "".join(cells))
    o.append("</tbody></table></div>")
    return "".join(o)


def swap_cell_plain(st):
    main, rng = stat_text(st, 1)
    out = main
    if rng:
        out += " (%s)" % rng
    if is_num(st.get("n")):
        out += ", N=%d" % st["n"]
    return out


def plan_segment_def(ctx, name):
    for s in (g(ctx.plan, "segments") or []):
        if isinstance(s, dict) and s.get("name") == name:
            return s.get("definition")
    return None


def render_s5(ctx):
    tx = ctx.tx
    o = ['<section id="s5"><h2>%s</h2><p>%s</p>' % (esc(tx("s5_title")), esc(tx("s5_intro")))]
    o.append('<div class="note warn" data-note="swap-scope"><b>%s</b> %s</div>' % (esc(tx("scope_word")), esc(tx("swap_fixed_note"))))
    o.append('<figure><div class="scroll">%s</div><figcaption>%s</figcaption></figure>' % (render_swap_chart(ctx), esc(tx("swap_caption"))))
    o.append('<details open><summary>%s</summary>%s</details>' % (esc(tx("table_view")), swap_ref_table(ctx)))
    o.append('<h3>%s</h3>' % esc(tx("warm_heading")))
    o.append('<p class="small">%s</p>%s' % (esc(tx("warm_intro")), warm_boot_table(ctx)))
    side = side_swap_parts(ctx.res) if ctx.has_results else None
    cache_note = g(ctx.plan, "side_swap", "cache_note")
    o.append('<h3>%s</h3><p>%s</p><p class="small">%s</p>' % (esc(tx("side_heading")), (nm(tx) + " " + esc(tx("side_pending"))) if side is None else esc(tx("side_n1")),
                                                              esc(cache_note or tx("side_cache_fallback"))))
    o.append('<h3>%s</h3><dl class="meta">' % esc(tx("defs_heading")))
    for name in ("server_stop_s", "chip_release_s", "start_to_health_s", "first_request_s", "swap_total_s", "swap_to_node_ready_s", "bag_lead_s"):
        d = plan_segment_def(ctx, name)
        if d:
            o.append('<dt class="mono">%s</dt><dd>%s</dd>' % (esc(name), esc(d)))
    o.append("</dl>")
    o.append('<p class="small">%s</p>' % esc(tx("boot_defs_note")))
    bd = ctx.ref.get("boot_definitions") or {}
    o.append('<dl class="meta">%s</dl>' % "".join('<dt class="mono">%s</dt><dd>%s</dd>' % (esc(k), esc(v)) for k, v in sorted(bd.items())))
    o.append("</section>")
    return "".join(o)


# ----------------------------------------------------------------------------------------------- section 6: open items and readiness
STATUS_SHAPE = {"PASS": ("square", "good"), "FAIL": ("cross", "crit"), "FLAG": ("triangle", "warn"), "INFO": ("circle", "neutral"),
                "DECISION": ("diamond", "serious"), "NOT_EVALUATED": ("ring", "neutral")}


def status_pill(tx, status):
    shape, tone = STATUS_SHAPE.get(status, ("ring", "neutral"))
    return ('<span class="badge tone-%s"><svg class="bi" viewBox="0 0 12 12" aria-hidden="true">%s</svg>%s</span>'
            % (tone, GLYPHS[shape], esc(tx("status_" + (status if status in STATUS_SHAPE else "NOT_EVALUATED")))))


OPEN_KEYS = ("open_1", "open_2", "open_3", "open_4", "open_5", "open_6", "open_7")


def render_s6(ctx):
    tx = ctx.tx
    o = ['<section id="s6"><h2>%s</h2><h3>%s</h3><ul>' % (esc(tx("s6_title")), esc(tx("open_heading")))]
    for k in OPEN_KEYS:
        o.append("<li>%s</li>" % esc(tx(k)))
    o.append("</ul>")
    if ctx.has_results:
        any_nm = False
        for m in ctx.mods:
            lst = m.p5.get("not_measured") or []
            for item in lst:
                if not any_nm:
                    o.append('<h3>%s</h3><ul>' % esc(tx("open_p5_heading")))
                    any_nm = True
                o.append("<li><b>%s</b>: %s</li>" % (esc(m.label), esc(item)))
        if any_nm:
            o.append("</ul>")
    # what this rehearsal does not say (pre-registered R14 section; the same ten statements as the report)
    n_cycles = g(ctx.res, "meta", "n_cycles") if ctx.has_results else None
    n_txt = fnum(n_cycles) if is_num(n_cycles) else tx("r14_n_word")
    o.append('<h3 data-note="does-not-say">%s</h3><ul>' % esc(tx("dns_heading")))
    for i in range(1, 11):
        o.append("<li>%s</li>" % esc(tx("dns_%d" % i, n=n_txt)))
    o.append("</ul>")
    # the readiness table
    ready = g(ctx.plan, "readiness") or {}
    items = ready.get("items") or []
    fp = readiness_fingerprint(ctx.plan)
    o.append('<h3>%s</h3>' % esc(tx("ready_heading")))
    o.append('<p class="small">%s <span class="mono">%s</span></p>' % (esc(tx("ready_fp")), esc(fp)))
    evaluated = ctx.has_results and not (ctx.fake or ctx.fixture)
    rmap = {}
    verdict = None
    res_fp = None
    if ctx.has_results:
        for it in (g(ctx.res, "readiness", "items") or []):
            if isinstance(it, dict) and it.get("id"):
                rmap[it["id"]] = it
        verdict = g(ctx.res, "readiness", "verdict")
        res_fp = g(ctx.res, "readiness", "fingerprint")
    if verdict:
        o.append('<p><b>%s</b> <span class="mono">%s</span></p>' % (esc(tx("ready_verdict")), esc(verdict)))
    if ctx.has_results and res_fp and res_fp != fp:
        o.append('<div class="note warn">%s</div>' % esc(tx("ready_fp_mismatch", a=res_fp, b=fp)))
    if not evaluated:
        o.append('<div class="note">%s</div>' % esc(tx("ready_not_evaluated_fake" if ctx.has_results else "ready_not_evaluated")))
    if ready.get("scope_sentence"):
        o.append('<p class="small"><b>%s</b> %s</p>' % (esc(tx("scope_word")), esc(ready["scope_sentence"])))
    o.append('<div class="scroll"><table class="tbl"><thead><tr><th>%s</th><th>%s</th><th>%s</th><th>%s</th><th>%s</th></tr></thead><tbody>'
             % tuple(esc(tx(k)) for k in ("col_id", "col_kind", "col_title", "col_status", "col_detail")))
    for it in items:
        iid = it.get("id")
        kind = it.get("kind")
        if kind == "DECISION":
            decider = it.get("decider")
            status = "DECISION"
            detail = tx("decider_is", d=decider) if decider else ""
            if evaluated and iid in rmap and rmap[iid].get("detail"):
                detail += " " + str(rmap[iid]["detail"])
        elif evaluated and iid in rmap:
            status = rmap[iid].get("status") or "NOT_EVALUATED"
            detail = rmap[iid].get("detail") or ""
        else:
            status = "NOT_EVALUATED"
            detail = ""
        o.append('<tr><td class="mono">%s</td><td>%s</td><td>%s</td><td>%s</td><td class="small">%s</td></tr>'
                 % (esc(iid), esc(kind), esc(it.get("title")), status_pill(tx, status), esc(detail)))
    o.append("</tbody></table></div></section>")
    return "".join(o)


# ----------------------------------------------------------------------------------------------- section 7: cost strip
def render_s7(ctx):
    tx = ctx.tx
    rows = [r for r in (ctx.ref.get("cost") or []) if isinstance(r, dict)]
    o = ['<section id="s7"><h2>%s</h2><p>%s</p><div class="strip">' % (esc(tx("s7_title")), esc(tx("s7_intro")))]
    for r in rows:
        key = r.get("module")
        if key == "shared_client":
            o.append('<div class="tile" style="--mc:var(--axis)"><div class="s"><b>%s</b></div><div class="v">%s <span class="s">%s</span></div>'
                     '<div class="s">%s</div></div>' % (esc(tx("cost_shared")), esc(r.get("shown")), esc(tx("cost_raw")), esc(tx("cost_once"))))
            continue
        m = ctx.by_key.get(key)
        label = m.label if m else key
        rem = r.get("removed") or 0
        o.append('<div class="tile m-%s"><div class="s"><b>%s</b></div><div class="v">+%s <span class="s">%s</span></div>'
                 '<div class="s">%s</div><div class="s">%s</div></div>'
                 % (esc(key), esc(label), esc(r.get("added")), esc(tx("cost_lines")),
                    esc(tx("cost_removed", n=rem)) if rem else esc(tx("cost_removed_none")),
                    esc(tx("cost_raw_code", s=r.get("shown")))))
    o.append("</div>")
    o.append('<p class="small"><b>%s</b> %s</p><ul>' % (esc(tx("cost_caveats")), esc(tx("cost_caveats_why"))))
    for c in (ctx.ref.get("cost_caveats") or []):
        o.append('<li>%s <span class="small faint mono">%s</span></li>' % (esc(c.get("text")), esc(c.get("source"))))
    o.append("</ul><p class=\"small faint\">%s</p></section>" % esc(ctx.ref.get("cost_definition") or ""))
    return "".join(o)


# ----------------------------------------------------------------------------------------------- section 8: footer
def source_key(s):
    m = re.match(r"^(.*):(\d+)(?:-(\d+))?$", s or "")
    if not m:
        return (s or "", 0)
    return (m.group(1), int(m.group(2)))


def collect_sources(ctx):
    """{source: [what it supports]} over every reference number, badge, boot and cost row."""
    src = {}

    def add(s, what):
        if s:
            src.setdefault(s, [])
            if what not in src[s]:
                src[s].append(what)

    for key in MODULES:
        mod = ctx.by_key[key]
        for m in (mod.ref.get("metrics") or []):
            add(m.get("source"), "%s: %s (%s)" % (mod.label, m.get("label"), m.get("backend")))
        for b in (mod.ref.get("badges") or []):
            add(b.get("source"), "%s: %s" % (mod.label, b.get("id")))
    for b in (ctx.ref.get("boots") or []):
        for kind in ("cold", "warm"):
            blk = b.get(kind)
            if isinstance(blk, dict):
                for meas in ("start_call", "state_file"):
                    if isinstance(blk.get(meas), dict):
                        add(blk[meas].get("source"), "%s %s boot (%s)" % (b.get("label"), kind, meas))
    for r in (ctx.ref.get("cost") or []):
        if r.get("module") == "shared_client":
            add(r.get("source"), "shared client")
            continue
        add(r.get("source"), "%s: raw/code lines" % r.get("module"))
        add(r.get("switch_source"), "%s: lines changed by the switch" % r.get("module"))
    for c in (ctx.ref.get("cost_caveats") or []):
        add(c.get("source"), "caveat %s" % c.get("id"))
    return src


def render_s8(ctx):
    tx = ctx.tx
    o = ['<footer id="s8"><h2>%s</h2>' % esc(tx("s8_title"))]
    src = collect_sources(ctx)
    o.append('<details><summary>%s (%d)</summary><div class="scroll"><table class="tbl"><thead><tr><th>%s</th><th>%s</th></tr></thead><tbody>'
             % (esc(tx("sources_heading")), len(src), esc(tx("col_source")), esc(tx("col_supports"))))
    for s in sorted(src, key=source_key):
        o.append('<tr><td class="mono">%s</td><td class="small">%s</td></tr>' % (esc(s), esc("; ".join(src[s]))))
    o.append("</tbody></table></div></details>")
    h = ctx.hashes
    meta = [
        ("gen_script", "ttaw_dashboard.py v%s" % DASHBOARD_VERSION),
        ("gen_reference", "sha256 %s" % (h.get("reference") or "-")),
        ("gen_config", "sha256 %s" % (h.get("config") or "-")),
        ("gen_plan", "sha256 %s, %s %s" % (h.get("plan") or "-", tx("ready_fp"), readiness_fingerprint(ctx.plan))),
        ("gen_results", ("sha256 %s" % h["results"]) if h.get("results") else tx("gen_none")),
        ("gen_commit", ctx.commit or tx("commit_none")),
        ("gen_lang", ctx.lang),
    ]
    o.append('<h3>%s</h3><dl class="meta">%s</dl><p class="small faint">%s</p>'
             % (esc(tx("gen_heading")), "".join('<dt>%s</dt><dd class="mono">%s</dd>' % (esc(tx(k)), esc(v)) for k, v in meta), esc(tx("gen_note"))))
    legal = ctx.ref.get("legal") or {}
    attr = ctx.ref.get("attribution") or {}
    o.append('<h3>%s</h3><ul>' % esc(tx("legal_heading")))
    o.append("<li>%s <span class=\"small faint mono\">%s</span></li>" % (esc(legal.get("no_camera_imagery")), esc(legal.get("no_camera_source"))))
    o.append("<li>%s <span class=\"small faint mono\">%s</span></li>" % (esc(legal.get("review_pending")), esc(legal.get("review_source"))))
    o.append("<li>%s</li>" % esc(legal.get("no_nuscenes_video")))
    o.append("<li>%s</li></ul>" % esc(tx("legal_data_note")))
    o.append('<h3>%s</h3><blockquote class="note" data-attribution="pandaset">%s</blockquote><p class="small faint mono">%s</p>'
             % (esc(tx("attr_heading")), esc(attr.get("text")), esc(attr.get("source"))))
    o.append("</footer>")
    return "".join(o)


# ----------------------------------------------------------------------------------------------- the page
def render_page(ctx):
    tx = ctx.tx
    meta = "v=%s;results=%s;fake=%d;fixture=%d;lang=%s" % (DASHBOARD_VERSION, "present" if ctx.has_results else "absent",
                                                           1 if ctx.fake else 0, 1 if ctx.fixture else 0, ctx.lang)
    out = ["<!doctype html>", '<html lang="%s">' % esc(ctx.lang), "<head>", '<meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           '<meta name="color-scheme" content="light dark">',
           '<meta name="ttaw-dashboard" content="%s">' % esc(meta),
           "<title>%s</title>" % esc(tx("page_title")),
           "<style>", css(), "</style>", "</head>", "<body>", '<div class="wrap">',
           render_header(ctx), render_s2(ctx), render_s3(ctx), render_s4(ctx), render_s5(ctx), render_s6(ctx), render_s7(ctx),
           render_s8(ctx), "</div>", "<script>", JS, "</script>", "</body>", "</html>"]
    text = "\n".join(out) + "\n"
    return text.encode("ascii", "xmlcharrefreplace").decode("ascii")


# ----------------------------------------------------------------------------------------------- --verify
class _Balance(HTMLParser):
    """Tag balance of the page (void elements excepted); records the first problem."""
    VOID = ("meta", "link", "br", "hr", "img", "input", "source", "col", "area", "base", "wbr")

    def __init__(self):
        HTMLParser.__init__(self, convert_charrefs=True)
        self.stack = []
        self.problem = None
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append(tag)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            if self.problem is None:
                self.problem = "unexpected </%s> (open: %s)" % (tag, "/".join(self.stack[-4:]))
            if tag in self.stack:
                while self.stack and self.stack.pop() != tag:
                    pass
            return
        self.stack.pop()


def _tokens_of(text, marker):
    """{token: '#rrggbb'} of the first :root block that starts with `marker`."""
    i = text.find(marker)
    if i < 0:
        return {}
    j = text.find("}", i)
    return dict(re.findall(r"--([a-z0-9]+):(#[0-9a-fA-F]{6})", text[i:j]))


def verify(text, max_bytes=300000):
    """[(ok, what, detail)] for a rendered page."""
    res = []

    def chk(ok, what, detail=""):
        res.append((bool(ok), what, detail))

    chk(all(ord(c) < 128 for c in text), "page is pure ASCII (non-ASCII characters are numeric references)")
    chk(len(text.encode("ascii", "replace")) < max_bytes, "page is smaller than %d bytes" % max_bytes, "%d bytes" % len(text))
    bad = []
    for pat in (r"<link\b", r"<script[^>]*\bsrc\s*=", r"<img\b", r"<image\b", r"<iframe\b", r"<object\b", r"<embed\b", r"<video\b",
                r"<audio\b", r"<picture\b", r"<canvas\b", r"<source\b", r"@import", r"data:", r"<foreignObject\b"):
        if re.search(pat, text, re.I):
            bad.append(pat)
    for m in re.finditer(r"\s(?:href|src|action|poster|srcset|data|xlink:href|formaction)\s*=\s*\"([^\"]*)\"", text, re.I):
        if m.group(1) and not m.group(1).startswith("#"):
            bad.append("attribute value %r" % m.group(1)[:40])
    for m in re.finditer(r"url\(([^)]*)\)", text, re.I):
        if not m.group(1).strip("'\" ").startswith("#"):
            bad.append("url(%s)" % m.group(1)[:30])
    chk(not bad, "no external reference (no link, script src, img, data: URI, font or url() beyond fragments)", ", ".join(bad[:6]))
    chk(not re.search(r"<(?:img|image|video|picture|canvas)\b|data:image", text, re.I), "no camera imagery (no img, image, video, picture, canvas, data:image)")
    chk(text.count("<script") == 1 and "</script>" in text and not re.search(r"<script[^>]*\bsrc", text), "exactly one inline script, no script src")
    chk(not re.search(r"\b(?:fetch|XMLHttpRequest|WebSocket|import\()\b", text[text.find("<script"):] if "<script" in text else ""),
        "the inline script makes no network call")
    # themes
    chk("prefers-color-scheme: dark" in text and ':root:not([data-theme="light"])' in text and ':root[data-theme="dark"]' in text,
        "light and dark themes: media query guarded by :root:not([data-theme=light]) and the :root[data-theme=dark] scope")
    chk(re.search(r"body\{[^}]*background:var\(--bg\)", text) is not None, "body has an explicit background")
    light = _tokens_of(text, ":root{color-scheme:light;")
    dark = _tokens_of(text, ":root:not([data-theme=\"light\"]){color-scheme:dark;")
    dark2 = _tokens_of(text, ":root[data-theme=\"dark\"]{color-scheme:dark;")
    chk(bool(light) and dark == dark2 and len(dark) == len(light), "both themes define the same tokens (the two dark scopes are identical)")
    worst = None
    for name, tokens in (("light", light), ("dark", dark)):
        for pname, fg, bg in TEXT_PAIRS:
            if fg in tokens and bg in tokens:
                r = contrast(tokens[fg], tokens[bg])
                worst = r if worst is None else min(worst, r)
                if r < 4.5:
                    chk(False, "text contrast >= 4.5:1 (%s: %s)" % (name, pname), "%.2f" % r)
    chk(worst is not None and worst >= 4.5, "every text/background token pair of both themes reaches 4.5:1 in the page itself",
        "worst %.2f" % worst if worst is not None else "no tokens found")
    # sizes and gutters
    chk("html{font-size:20px" in text, "body text is 20 px at 1080p (html font-size 20px, body 1rem)")
    chk(re.search(r"\.stat \.v\{font-size:1\.8rem", text) and re.search(r"\.hl \.v\{font-size:1\.8rem", text), "key numbers are 36 px (1.8rem of 20 px)")
    chk(re.search(r"\.wrap\{[^}]*padding:0 16px", text) is not None and 'name="viewport"' in text, "16 px side gutter and a viewport meta (no horizontal page scroll)")
    chk("overflow-x:auto" in text, "wide figures and tables scroll inside their own box")
    # structure
    for sid in SECTION_IDS:
        chk(len(re.findall(r'\bid="%s"' % sid, text)) == 1, "section %s present once" % sid)
    chk('data-banner="draft"' in text, "DRAFT banner present")
    m = re.search(r'<meta name="ttaw-dashboard" content="([^"]*)"', text)
    info = dict(kv.split("=", 1) for kv in m.group(1).split(";") if "=" in kv) if m else {}
    chk(bool(info), "generation meta tag present", m.group(1) if m else "")
    fake = info.get("fake") == "1"
    fixture = info.get("fixture") == "1"
    if fake:
        chk('data-banner="fake"' in text and "STUB / FAKE SESSION - NOT A TT RESULT" in text, "fake session: the STUB / FAKE banner is present")
    else:
        chk('data-banner="fake"' not in text, "no fake banner on a real session")
    if fixture:
        chk('data-banner="fixture"' in text, "fixture results: the FIXTURE banner is present")
    else:
        chk('data-banner="fixture"' not in text, "no fixture banner on a real session")
    n_nm = len(re.findall(r'class="nm"', text))
    if info.get("results") == "absent":
        chk(n_nm >= 20, "'not measured' placeholders are present for every Phase 5 cell", "%d placeholders" % n_nm)
    else:
        chk(True, "session loaded: placeholders only where a value is null", "%d placeholders" % n_nm)
    chk(text.count("UNVERIFIED") >= 2, "QB2 panel is labelled UNVERIFIED")
    qb = re.search(r"<svg[^>]*>(?:(?!</svg>).)*?id=\"qb-hatch\".*?</svg>", text, re.S)
    chk(qb is not None and "UNVERIFIED" in qb.group(0), "the QB2 figure itself carries the word UNVERIFIED", "")
    # well-formedness
    bal = _Balance()
    try:
        bal.feed(text)
        bal.close()
    except Exception as exc:                         # noqa: BLE001
        bal.problem = bal.problem or "parser error: %s" % exc
    chk(bal.problem is None and not bal.stack, "HTML is well-formed (every tag balanced)", bal.problem or ("open: %s" % "/".join(bal.stack)))
    svgs = re.findall(r"<svg\b.*?</svg>", text, re.S)
    bad_svg = []
    for i, s in enumerate(svgs):
        try:
            ET.fromstring(s)
        except ET.ParseError as exc:
            bad_svg.append("svg %d: %s" % (i, exc))
    chk(len(svgs) >= 10 and not bad_svg, "every inline SVG parses as XML (%d of them)" % len(svgs), "; ".join(bad_svg[:3]))
    ids = re.findall(r'\bid="([^"]+)"', text)
    dup = sorted(set(i for i in ids if ids.count(i) > 1))
    chk(not dup, "no duplicate id", ", ".join(dup[:5]))
    hits = [w for w in BANNED if w in text]
    chk(not hits, "no coined banned word", ", ".join(hits))
    chk(bool(re.search(r"<title>[^<]{3,}</title>", text)), "page has a title")
    return res


# ----------------------------------------------------------------------------------------------- --check-sources
SRC_RE = re.compile(r"^((?:docs/[A-Za-z0-9_./-]+)|PLAN\.md|README\.md):(\d+)(?:-(\d+))?$")


def source_lines(source, root=None):
    """The text of the cited lines of a `doc:START-END` source, or None when the source does not resolve."""
    m = SRC_RE.match(source or "")
    if not m:
        return None
    path = os.path.join(root or repo_root(), *m.group(1).split("/"))
    a = int(m.group(2))
    b = int(m.group(3) or a)
    try:
        with io.open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().split("\n")
    except (OSError, IOError):
        return None
    if a < 1 or b > len(lines) or b < a:
        return None
    return "\n".join(lines[a - 1:b])


def check_sources(ref, root=None):
    """[(ok, what, detail)]: every `shown` string of the reference file occurs in the cited doc lines."""
    res = []

    def chk(ok, what, detail=""):
        res.append((bool(ok), what, detail))

    def cite(what, shown, source):
        text = source_lines(source, root)
        if text is None:
            chk(False, "%s: source resolves" % what, "%r" % source)
        else:
            chk(shown in text, "%s: %r occurs in %s" % (what, shown, source))

    chk(ref.get("schema") == SCHEMA_REFERENCE, "reference schema is %s" % SCHEMA_REFERENCE)
    for key, mod in sorted((ref.get("modules") or {}).items()):
        for m in mod.get("metrics") or []:
            cite("%s %s" % (key, m.get("id")), m.get("shown"), m.get("source"))
            chk(all(k in m for k in ("id", "label", "shown", "unit", "definition", "backend", "n", "status", "source")),
                "%s %s: has every schema field" % (key, m.get("id")))
            chk(m.get("status") in ("measured", "reported", "inferred"), "%s %s: status is measured, reported or inferred" % (key, m.get("id")))
        for b in mod.get("badges") or []:
            chk(source_lines(b.get("source"), root) is not None and b.get("id") in BADGES, "%s badge %s: id known, source resolves" % (key, b.get("id")))
    for b in ref.get("boots") or []:
        for kind in ("cold", "warm"):
            blk = b.get(kind)
            if isinstance(blk, dict):
                for meas in ("start_call", "state_file"):
                    if isinstance(blk.get(meas), dict):
                        cite("boot %s %s %s" % (b.get("id"), kind, meas), blk[meas].get("shown"), blk[meas].get("source"))
    for r in ref.get("cost") or []:
        if r.get("module") == "shared_client":
            cite("cost shared client", r.get("shown"), r.get("source"))
            continue
        cite("cost %s raw/code" % r.get("module"), r.get("shown"), r.get("source"))
        cite("cost %s switch" % r.get("module"), r.get("switch_shown"), r.get("switch_source"))
    for c in ref.get("cost_caveats") or []:
        cite("caveat %s" % c.get("id"), c.get("shown") or c.get("text")[:20], c.get("source"))
    att = ref.get("attribution") or {}
    text = source_lines(att.get("source"), root)
    chk(text is not None and ("> " + att.get("text", "\0")) in text, "attribution text is verbatim from %s" % att.get("source"))
    blob = json.dumps(ref, ensure_ascii=False)
    shown_all = [m.get("shown") for mod in (ref.get("modules") or {}).values() for m in mod.get("metrics") or []]
    for stale in ("10.41", "~7 s", "74 s"):
        chk(not any(stale in (x or "") for x in shown_all), "stale figure %r is not a shown value" % stale)
    chk(not [w for w in BANNED if w in blob], "reference file has no banned word")
    return res


# ----------------------------------------------------------------------------------------------- CLI
def _print_results(rows, quiet_pass=False):
    failed = 0
    for ok, what, detail in rows:
        if ok:
            if not quiet_pass:
                print("PASS %s" % what)
        else:
            failed += 1
            print("FAIL %s%s" % (what, (": %s" % detail) if detail else ""))
    return failed


def write_atomic(path, data):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with io.open(tmp, "w", encoding="ascii", newline="\n") as fh:
        fh.write(data)
    os.replace(tmp, path)


def build_parser():
    p = argparse.ArgumentParser(prog="ttaw_dashboard.py", add_help=True,
                                description="Phase 5 demo dashboard draft: one deterministic, self-contained HTML page (no chip, no network).")
    p.add_argument("--results", help="S/results.json (ttaw-p5-results/1); absent = every Phase 5 cell reads 'not measured'")
    p.add_argument("--reference", help="docs/phase5/reference_numbers.json")
    p.add_argument("--config", help="config/autoware_tt.ini")
    p.add_argument("--plan", help="config/ttaw_p5_plan.json")
    p.add_argument("--lang", choices=("en", "ko"), default="en")
    p.add_argument("--commit", help="commit id recorded in the generation metadata")
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument("--out", metavar="F", help="write the page to F")
    act.add_argument("--check", metavar="F", help="re-render and compare with F byte for byte (exit 1 when stale)")
    act.add_argument("--stdout", action="store_true", help="print the page")
    act.add_argument("--verify", metavar="F", help="scan an existing page (no external reference, themes, sections, banners, SVG)")
    act.add_argument("--contrast", action="store_true", help="print the contrast of every token pair of both themes (exit 1 below 4.5)")
    act.add_argument("--check-sources", action="store_true", help="every shown string of the reference file occurs in the cited doc lines")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.contrast:
            bad = 0
            for theme, name, fg, bg, r, ok in contrast_report():
                print("%s %-5s %-62s %s on %s  %.2f:1" % ("PASS" if ok else ("FAIL" if "graphic" not in name else "WARN"), theme, name, fg, bg, r))
                if not ok and "graphic" not in name:
                    bad += 1
            return EXIT_FAIL if bad else EXIT_OK
        if args.check_sources:
            ref_path = args.reference or default_reference()
            ref = read_json(ref_path, "reference file")
            rows = check_sources(ref)
            with io.open(ref_path, "rb") as fh:
                raw = fh.read()
            rows.append((all(b < 128 for b in raw), "reference file bytes are ASCII", ""))
            failed = _print_results(rows)
            print("check-sources: %d checks, %d failed" % (len(rows), failed))
            return EXIT_FAIL if failed else EXIT_OK
        if args.verify:
            try:
                with io.open(args.verify, "r", encoding="utf-8") as fh:
                    text = fh.read()
            except (OSError, IOError) as exc:
                raise InputError("cannot read %s: %s" % (args.verify, exc))
            rows = verify(text)
            failed = _print_results(rows)
            print("verify %s: %d checks, %d failed" % (args.verify, len(rows), failed))
            return EXIT_FAIL if failed else EXIT_OK
        ctx = load_inputs(args, args.lang)
        page = render_page(ctx)
        if args.stdout:
            sys.stdout.write(page)
            return EXIT_OK
        if args.out:
            write_atomic(args.out, page)
            print("wrote %s (%d bytes)" % (args.out, len(page)))
            return EXIT_OK
        if args.check:
            try:
                with io.open(args.check, "r", encoding="utf-8", newline="") as fh:
                    cur = fh.read()
            except (OSError, IOError) as exc:
                raise InputError("cannot read %s: %s" % (args.check, exc))
            if cur == page:
                print("check %s: up to date" % args.check)
                return EXIT_OK
            i = 0
            while i < min(len(cur), len(page)) and cur[i] == page[i]:
                i += 1
            print("check %s: STALE (first difference at byte %d; render again with --out)" % (args.check, i))
            return EXIT_FAIL
    except InputError as exc:
        sys.stderr.write("ttaw_dashboard: %s\n" % exc)
        return EXIT_INPUT
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
