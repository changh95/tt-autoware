#!/usr/bin/env python3
"""ttaw_p5_extract.py - what one Phase 5 node run left behind, turned into numbers (chip-free, read-only).

Used by the operator CLI (ttaw_p5.py: one call per node run) and by the report (ttaw_p5_report.py). python3 stdlib only,
Python 3.8 syntax, run as `python3 -B -I`; nothing happens at import time; nothing here writes anywhere or opens a device.

THE EXTRACT API (frozen; L2 imports it)

  find_run_dir(module, step_dir, label, mode)              -> path | None
  extract_node(module, mode, run_dir, plan_module, t_node_cmd, t_node_end, console_text)
                                                           -> {"timings", "metrics", "script_verdict", "notes", "reasons"}
  node_ready(module, mode, run_dir, console_text, t_node_cmd, plan_module)
                                                           -> (seconds | None, source_text, resolution_s, reason | None)
  node_teardown(module, mode, run_dir, console_text, t_node_end, plan_module)
                                                           -> (seconds | None, reason | None)
  gpu_hidden(run_dir, inspect_capture, smi_samples, container_pids, server_inspects)
                                                           -> {"provenance", "inspect", "nvidia_smi", "verdict", ...}
  server_access(docker_logs_text, t_node_cmd, t_node_end)  -> {"n", "first_wall", "last_wall", "inter_arrival_ms", ...}
  db3_receive_periods(db3_path, topic, window=None)        -> {"n", "first_wall", "last_wall", "p50", "p95", "p99", "max", ...}
  db3_decode_float64_series(db3_path, topic)               -> [float] | None
  summarize_debug_jsonl(path)                              -> {"encode_ms": {first, median, p95, max, n}, ...}

RULES

  * A value that cannot be obtained is None and the reason is in the `reasons` map of the result (never 0, never a guess).
    A marker regex that does not match yields None, NEVER a number.
  * Percentiles use lib.percentile = the repository convention of the Phase 3 tools (compare_detections.py,
    compare_yolox.py, bevdet_trt_guard.py): sorted(v)[min(n - 1, int(round(q * (n - 1))))].
  * The bag files are opened as sqlite3 `file:...?mode=ro&immutable=1`: nothing is ever written, and the file may be in use.
  * Times are epoch seconds. The recorded bags (replay_bag, bboxes.jsonl, debug.jsonl) carry WALL-CLOCK receive times of the
    host clock of the replay container (the same clock as time.time() of the host).
  * Output periods are RECEIVE periods (the gap between two outputs as the recorder saw them); they are not model latency.

PER-MODULE FACTS THE EXTRACTORS RELY ON (read from the Phase 2 and Phase 3 run directories, not guessed)

  planner  drive.json (rate_stats of /planning/trajectory, timing_stats of diffusion_planner_node), provenance.txt
  centerpoint integrated: monitor.json, verdict.txt, run_meta.json, provenance.txt (SIM_LOG_ROOT run directory)
  centerpoint replay / yolox: replay_bag/replay_bag_0.db3 (objects topic + Float64Stamped debug topics), replay_meta.json,
           play_start_utc.txt (1 s resolution), replay_*_inside.log
  bevdet   bboxes.jsonl, images.jsonl, summary.json, verdict.json, play_start_wall.txt
  bevformer same as bevdet plus debug.jsonl (four per-request debug series, the k-th value belongs to the k-th output)
"""
import calendar
import json
import os
import re
import sqlite3
import statistics
import struct
import sys
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ttaw_p5_lib as lib  # noqa: E402

SCHEMA_NOTE = "ttaw-p5-extract/1"
P99_RELIABLE_MIN_N = 100            # a p99 over fewer intervals is printed but flagged (plan R4 threshold p99_reliable_min_n)
ASSOC_WINDOW_NS = 250000000         # bevdet_trt_guard.py associate_sets: images within 0.25 s of the output's stamp belong to its set
READY_AGREE_S = 1.5                 # console stamp against the 1 s inside-log clock: agree within this

# topics and series per replay module (the plan stores only the INPUT topic of the bag)
DB3_TOPICS = {
    "centerpoint": {
        "objects": "/perception/object_recognition/detection/centerpoint/objects",
        "debug_prefix": "/perception/object_recognition/detection/centerpoint/lidar_centerpoint/debug/",
        "debug": {"processing_time_ms": "processing_time_ms", "cyclic_time_ms": "cyclic_time_ms",
                  "pipeline_latency_ms": "pipeline_latency_ms", "roundtrip_ms": "tt/roundtrip_ms",
                  "server_total_ms": "tt/server_total_ms"},
        "meta_in": "clouds_in", "meta_out": "detection_lists_out", "inside_log": "replay_cp_inside.log"},
    "yolox": {
        "objects": "/perception/object_recognition/detection/rois0",
        "debug_prefix": "/tensorrt_yolox/debug/",
        "debug": {"processing_time_ms": "processing_time_ms", "cyclic_time_ms": "cyclic_time_ms",
                  "pipeline_latency_ms": "pipeline_latency_ms", "roundtrip_ms": "tt/roundtrip_ms",
                  "server_total_ms": "tt/server_total_ms"},
        "meta_in": "frames_in", "meta_out": "objects_out", "inside_log": "replay_yolox_inside.log"},
}
BEV_DEBUG_NAMES = ("encode_ms", "roundtrip_ms", "server_total_ms", "request_bytes")
CP_TIMING_KEYS = {"processing_time_ms": "processing_time_ms", "cyclic_time_ms": "cyclic_time_ms",
                  "roundtrip_ms": "tt/roundtrip_ms", "server_total_ms": "tt/server_total_ms"}
HARNESS_SUBDIRS = ("params",)       # directories the harness may put beside a run (never the run itself)


# ----------------------------------------------------------------------------------------------- small helpers
def _read_text(path, limit=8 * 1024 * 1024):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return None


def _read_json(path):
    return lib.read_json(path, None)


def _read_jsonl(path):
    """[dict] of a JSON-lines file; unreadable lines are skipped; [] when the file is missing."""
    out = []
    text = _read_text(path, 256 * 1024 * 1024)
    if not text:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def _rnd(x, nd):
    return None if x is None else round(float(x), nd)


def _isdir(path):
    return bool(path) and os.path.isdir(path)


def _have_any(path, names):
    return any(os.path.exists(os.path.join(path, n)) for n in names)


def _as_float_file(path):
    text = _read_text(path, 4096)
    if text is None:
        return None
    try:
        return float(text.strip().split()[0])
    except (ValueError, IndexError):
        return None


def _utc_file_to_epoch(path):
    """Epoch seconds of a file that holds 'YYYY-MM-DDTHH:MM:SSZ' (1 s resolution), None otherwise."""
    text = _read_text(path, 256)
    if not text:
        return None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})Z", text)
    if not m:
        return None
    return float(calendar.timegm(tuple(int(g) for g in m.groups()) + (0, 0, 0)))


def _stats_series(values, nd=3):
    """{first, median, median_after_first, p95, max, n} of a series (input order kept; None for no values)."""
    vals = [float(v) for v in values if _num(v)]
    if not vals:
        return {"first": None, "median": None, "median_after_first": None, "p95": None, "max": None, "n": 0}
    after = vals[1:]
    return {"first": _rnd(vals[0], nd), "median": _rnd(statistics.median(vals), nd),
            "median_after_first": _rnd(statistics.median(after), nd) if after else None,
            "p95": _rnd(lib.percentile(vals, 0.95), nd), "max": _rnd(max(vals), nd), "n": len(vals)}


def _period_stats(gaps_ms, nd):
    """{n (intervals), min, p50, p95, p99, max, p99_reliable} of a list of gaps in ms; Nones when there is none."""
    g = [float(x) for x in gaps_ms if _num(x)]
    if not g:
        return {"n": 0, "min": None, "p50": None, "p95": None, "p99": None, "max": None, "p99_reliable": False}
    return {"n": len(g), "min": _rnd(min(g), nd), "p50": _rnd(lib.percentile(g, 0.5), nd), "p95": _rnd(lib.percentile(g, 0.95), nd),
            "p99": _rnd(lib.percentile(g, 0.99), nd), "max": _rnd(max(g), nd), "p99_reliable": len(g) >= P99_RELIABLE_MIN_N}


def _console_parts(console_text):
    """(t0 epoch or None, [(offset, line)] of the child's own lines, t1 epoch or None, last offset) of a stamped console text.
    The harness's own lines start with '# ' after the stamp; they carry t0 and t1."""
    t0 = t1 = None
    last_off = None
    lines = []
    for off, line in lib.parse_stamped(console_text or ""):
        if off is not None:
            last_off = off
        if line.startswith("# "):
            m = re.match(r"^# call \S* t0=([0-9.]+)", line)
            if m and t0 is None:
                t0 = float(m.group(1))
            m = re.match(r"^# exit rc=\S+ t1=([0-9.]+)", line)
            if m:
                t1 = float(m.group(1))
            continue
        lines.append((off, line))
    return t0, lines, t1, last_off


# ----------------------------------------------------------------------------------------------- run directory
def find_run_dir(module, step_dir, label, mode):
    """The directory that holds one node run's files.
    Integrated modules (planner, CenterPoint integrated): SIM_LOG_ROOT is the step directory itself and holds exactly ONE
    sub-directory, the one the sim script made; zero or more than one is None (the harness never guesses).
    Replays: the --out directory, by convention <step_dir>/run; if the harness used the step directory itself or a single
    sub-directory that holds replay output, that one. None when nothing matches."""
    if not _isdir(step_dir):
        return None
    integrated = (module == "planner") or (module == "centerpoint" and mode != "replay")
    subs = sorted(n for n in os.listdir(step_dir) if os.path.isdir(os.path.join(step_dir, n)) and n not in HARNESS_SUBDIRS)
    if integrated:
        return os.path.join(step_dir, subs[0]) if len(subs) == 1 else None
    out = os.path.join(step_dir, "run")
    if _isdir(out):
        return out
    markers = ("replay_meta.json", "replay_bag", "summary.json", "bboxes.jsonl", "verdict.json")
    if _have_any(step_dir, markers):
        return step_dir
    cands = [os.path.join(step_dir, n) for n in subs if _have_any(os.path.join(step_dir, n), markers)]
    return cands[0] if len(cands) == 1 else None


# ----------------------------------------------------------------------------------------------- node ready / teardown
def _hhmmss_to_epoch(hh, mm, ss, ref_epoch):
    """Epoch of the UTC time-of-day hh:mm:ss on the UTC day of ref_epoch (or the neighbouring day that is closest)."""
    day0 = int(ref_epoch // 86400) * 86400
    best = None
    for d in (-86400, 0, 86400):
        t = day0 + d + int(hh) * 3600 + int(mm) * 60 + int(ss)
        if best is None or abs(t - ref_epoch) < abs(best - ref_epoch):
            best = t
    return float(best)


def _inside_log_hits(run_dir, marker, t_ref):
    """[(epoch seconds floor, line)] of the marker lines of the inside log named by marker['file'] (1 s resolution)."""
    name = (marker or {}).get("file")
    if not run_dir or not name or t_ref is None:
        return []
    text = _read_text(os.path.join(run_dir, name))
    if not text:
        return []
    try:
        rx = re.compile(marker["regex"])
    except (re.error, KeyError, TypeError):
        return []
    out = []
    for line in text.splitlines():
        if not rx.search(line):
            continue
        m = re.search(r"\[\S+ (\d{2}):(\d{2}):(\d{2})\]", line)
        if m:
            out.append((_hhmmss_to_epoch(m.group(1), m.group(2), m.group(3), t_ref), line.strip()))
    return out


def node_ready(module, mode, run_dir, console_text, t_node_cmd, plan_module):
    """Seconds from the node command to the plan's ready marker. Primary: the line-stamped console (the harness stamps every
    line with the time it SAW it, resolution about 0.1 s); fallback: the script's own inside log (UTC HH:MM:SS, 1 s).
    Returns (seconds | None, source_text, resolution_s, reason | None). No marker match = None, never a number."""
    marker = (plan_module or {}).get("ready_marker") or {}
    rx_text = marker.get("regex")
    if not rx_text:
        return None, "no regex in the plan", None, "the plan has no ready marker for %s" % module
    try:
        rx = re.compile(rx_text)
    except re.error as exc:
        return None, "bad regex", None, "ready marker regex does not compile: %s" % exc
    source = marker.get("source")
    group = marker.get("seconds_group")
    t0, lines, _t1, _last = _console_parts(console_text)
    base = t_node_cmd if t_node_cmd is not None else t0
    own_n = None
    hit = None
    for off, line in lines:
        m = rx.search(line)
        if m:
            hit = (off, line)
            if group:
                try:
                    own_n = float(m.group(int(group)))
                except (IndexError, ValueError, TypeError):
                    own_n = None
            break
    inside = _inside_log_hits(run_dir, marker, base)
    if source == "provenance" and run_dir:
        ptxt = _read_text(os.path.join(run_dir, "provenance.txt")) or ""
        m = rx.search(ptxt)
        if m and group:
            try:
                return float(m.group(int(group))), "provenance.txt line '%s' (the script's own stopwatch, not stamped)" % m.group(0).strip()[:80], 1.0, None
            except (IndexError, ValueError):
                pass
        return None, "provenance.txt", None, "no ready marker line in provenance.txt"
    if hit is not None and hit[0] is not None and base is not None:
        secs = hit[0] + ((t0 - base) if (t0 is not None and t_node_cmd is not None) else 0.0)
        text = "console stamp of the line matching /%s/ (%s)" % (rx_text, source or "console")
        if own_n is not None:
            text += "; the script's own count is %d s" % int(own_n)
        if inside:
            ins = inside[0][0] - base
            if abs(ins - secs) > READY_AGREE_S + 1.0:
                text += "; inside log (1 s clock) says %.0f s: the two disagree by more than %.1f s" % (ins, READY_AGREE_S + 1.0)
            else:
                text += "; inside log agrees within its 1 s resolution"
        return _rnd(secs, 3), text, 0.1, None
    if inside and base is not None:
        secs = inside[0][0] - base
        if secs < -READY_AGREE_S:
            return None, "inside log", None, "the inside log marker is before the node command: clocks do not agree"
        return _rnd(max(secs, 0.0), 1), "inside log line '%s' (UTC HH:MM:SS, floor of the second)" % inside[0][1][:80], 1.0, None
    return None, "no match", None, "ready marker /%s/ not seen in the console or the inside log of the run" % rx_text


def node_teardown(module, mode, run_dir, console_text, t_node_end, plan_module):
    """Seconds from the plan's 'data complete' marker (the LAST match) to the script exit (the call's t1). Informational.
    Returns (seconds | None, reason | None)."""
    marker = (plan_module or {}).get("teardown_marker") or {}
    rx_text = marker.get("regex")
    if not rx_text:
        return None, "the plan has no teardown marker for %s" % module
    try:
        rx = re.compile(rx_text)
    except re.error as exc:
        return None, "teardown marker regex does not compile: %s" % exc
    t0, lines, t1, last_off = _console_parts(console_text)
    hit = None
    for off, line in lines:
        if off is not None and rx.search(line):
            hit = off
    if hit is None:
        return None, "teardown marker /%s/ not seen in the console" % rx_text
    end = t_node_end if t_node_end is not None else t1
    if end is not None and t0 is not None:
        return _rnd(end - (t0 + hit), 3), None
    if last_off is not None:
        return _rnd(last_off - hit, 3), None
    return None, "the console has no exit stamp"


# ----------------------------------------------------------------------------------------------- db3 (rosbag2 sqlite, read-only)
def _db3_connect(db3_path):
    uri = "file:%s?mode=ro&immutable=1" % urllib.parse.quote(os.path.abspath(db3_path), safe="/")
    return sqlite3.connect(uri, uri=True)


def _db3_files(run_dir):
    bag = os.path.join(run_dir, "replay_bag")
    if not _isdir(bag):
        return []
    return [os.path.join(bag, n) for n in sorted(os.listdir(bag)) if n.endswith(".db3")]


def _db3_topic(conn, topic):
    row = conn.execute("SELECT id, type FROM topics WHERE name = ?", (topic,)).fetchone()
    return (row[0], row[1]) if row else (None, None)


def db3_receive_periods(db3_path, topic, window=None, dedupe_header_stamp=False):
    """Receive-time periods of one topic of a rosbag2 sqlite bag (the storage timestamp of a replay_bag IS the wall-clock
    receive time of the recorder). Same arithmetic as compare_detections.py / compare_yolox.py gap_stats: n = messages,
    gaps = successive timestamp differences in ms, percentiles by lib.percentile, 3 decimals.

    window = (t_lo, t_hi) in epoch seconds keeps only messages inside it (None = all). dedupe_header_stamp drops a message
    whose std_msgs/Header stamp (the first fields of the CDR body) was already seen, as the compare tools do (only for
    topics whose message starts with a header). Returns {"n", "n_gaps", "first_wall", "last_wall", "span_s", "mean_rate_hz",
    "min", "p50", "p95", "p99", "max", "gaps_over_120ms", "gaps_over_150ms", "duplicates_dropped", "reason"}; every statistic is
    None (with `reason`) when the topic is missing or has fewer than 3 messages. Never writes."""
    empty = {"n": 0, "n_gaps": 0, "first_wall": None, "last_wall": None, "span_s": None, "mean_rate_hz": None, "min": None,
             "p50": None, "p95": None, "p99": None, "max": None, "gaps_over_120ms": None, "gaps_over_150ms": None,
             "duplicates_dropped": 0, "reason": None}
    try:
        conn = _db3_connect(db3_path)
    except (sqlite3.Error, OSError) as exc:
        empty["reason"] = "cannot open %s: %s" % (db3_path, exc)
        return empty
    try:
        tid, _typ = _db3_topic(conn, topic)
        if tid is None:
            empty["reason"] = "topic %s is not in the bag" % topic
            return empty
        cols = "timestamp, data" if dedupe_header_stamp else "timestamp"
        ts, seen, dups = [], set(), 0
        for row in conn.execute("SELECT %s FROM messages WHERE topic_id = ? ORDER BY timestamp, id" % cols, (tid,)):
            t_ns = row[0]
            if window is not None:
                if t_ns / 1e9 < window[0] or t_ns / 1e9 > window[1]:
                    continue
            if dedupe_header_stamp:
                data = row[1]
                if data is not None and len(data) >= 12:
                    key = struct.unpack_from("<iI", data, 4)
                    if key in seen:
                        dups += 1
                        continue
                    seen.add(key)
            ts.append(t_ns)
    except sqlite3.Error as exc:
        empty["reason"] = "sqlite error: %s" % exc
        return empty
    finally:
        conn.close()
    out = dict(empty)
    out["n"] = len(ts)
    out["duplicates_dropped"] = dups
    if ts:
        out["first_wall"] = ts[0] / 1e9
        out["last_wall"] = ts[-1] / 1e9
    if len(ts) < 3:
        out["reason"] = "fewer than 3 messages (%d): no period statistics" % len(ts)
        return out
    gaps = [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
    span = (ts[-1] - ts[0]) / 1e9
    out.update({"n_gaps": len(gaps), "span_s": _rnd(span, 3), "mean_rate_hz": _rnd((len(ts) - 1) / span, 4) if span > 0 else None,
                "min": _rnd(min(gaps), 3), "p50": _rnd(lib.percentile(gaps, 0.5), 3), "p95": _rnd(lib.percentile(gaps, 0.95), 3),
                "p99": _rnd(lib.percentile(gaps, 0.99), 3), "max": _rnd(max(gaps), 3),
                "gaps_over_120ms": sum(1 for g in gaps if g > 120.0), "gaps_over_150ms": sum(1 for g in gaps if g > 150.0)})
    return out


def _decode_float64(data, stamped):
    """The float64 of one CDR little-endian message (ROS 2 encapsulation 00 01 00 00), or (None, reason).
    Float64Stamped = int32 sec + uint32 nanosec + float64: the double sits at byte 12 of the message when CDR alignment counts
    from the start of the body (message length 20), at byte 16 when it counts from the start of the buffer (length 24). A plain
    Float64 sits at byte 4 (length 12) or byte 8 (length 16). Any other length or encapsulation is refused, not guessed."""
    if data is None or len(data) < 12:
        return None, "message shorter than a Float64 (%s bytes)" % (len(data) if data is not None else None)
    if bytes(data[0:2]) != b"\x00\x01":
        return None, "encapsulation %s is not CDR little-endian" % bytes(data[0:4]).hex()
    n = len(data)
    if stamped:
        off = {20: 12, 24: 16}.get(n)
    else:
        off = {12: 4, 16: 8}.get(n)
    if off is None:
        return None, "unexpected message length %d for %s" % (n, "Float64Stamped" if stamped else "Float64")
    return struct.unpack_from("<d", data, off)[0], None


def db3_decode_float64_series(db3_path, topic, reasons=None):
    """[float] of a Float64Stamped (or Float64) topic in bag order; None (and reasons[topic] = text when a dict is given)
    when the topic is missing, is another type, or a message has an unexpected layout."""
    def fail(text):
        if reasons is not None:
            reasons[topic] = text
        return None
    try:
        conn = _db3_connect(db3_path)
    except (sqlite3.Error, OSError) as exc:
        return fail("cannot open %s: %s" % (db3_path, exc))
    try:
        tid, typ = _db3_topic(conn, topic)
        if tid is None:
            return fail("topic %s is not in the bag" % topic)
        typ = typ or ""
        if typ.endswith("/Float64Stamped"):
            stamped = True
        elif typ.endswith("/Float64"):
            stamped = False
        else:
            return fail("topic %s has type %s, not Float64Stamped or Float64" % (topic, typ))
        out = []
        for (data,) in conn.execute("SELECT data FROM messages WHERE topic_id = ? ORDER BY timestamp, id", (tid,)):
            val, why = _decode_float64(data, stamped)
            if why:
                return fail("topic %s: %s" % (topic, why))
            out.append(val)
        return out
    except sqlite3.Error as exc:
        return fail("sqlite error on %s: %s" % (topic, exc))
    finally:
        conn.close()


# ----------------------------------------------------------------------------------------------- debug.jsonl (BEVFormer)
def summarize_debug_jsonl(path):
    """{name: {first, median, median_after_first, p95, max, n}} of debug.jsonl (bevformer_debug_recorder.py: one line per
    debug message {name, idx, data, stamp_ns, recv_wall}; the k-th value of a name belongs to the k-th output). Names in file
    order of first appearance; each series is ordered by idx. An empty or missing file gives {}."""
    series = {}
    order = []
    for rec in _read_jsonl(path):
        name = rec.get("name")
        if not name or not _num(rec.get("data")):
            continue
        if name not in series:
            series[name] = []
            order.append(name)
        series[name].append((rec.get("idx") if isinstance(rec.get("idx"), int) else len(series[name]), float(rec["data"])))
    out = {}
    for name in order:
        vals = [v for _i, v in sorted(series[name], key=lambda p: p[0])]
        out[name] = _stats_series(vals, 3)
    return out


# ----------------------------------------------------------------------------------------------- server access (docker logs -t)
_ACCESS_RE = re.compile(r'^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?Z\s.*?"(GET|POST) (/[^ ]*) HTTP/[0-9.]+"\s+(\d{3})')


def server_access(docker_logs_text, t_node_cmd, t_node_end):
    """The POST /predict lines of `docker logs -t` of the server inside [t_node_cmd, t_node_end] (the time is the daemon's
    UTC stamp at the start of the line): {"n", "first_wall", "last_wall", "inter_arrival_ms": {"p50", "max"}, "status_counts",
    "n_non_200", "source"}. n counts every POST /predict in the window, the script's own warm-up requests included.
    No line in the window: n 0 and Nones (with `reason`), never a guess."""
    out = {"n": 0, "first_wall": None, "last_wall": None, "inter_arrival_ms": {"p50": None, "max": None},
           "status_counts": {}, "n_non_200": None, "source": "docker logs -t", "reason": None}
    if not docker_logs_text:
        out["reason"] = "no server log text"
        return out
    times, codes = [], {}
    for line in docker_logs_text.splitlines():
        m = _ACCESS_RE.match(line.strip())
        if not m or m.group(8) != "POST" or m.group(9) != "/predict":
            continue
        frac = (m.group(7) or "0")[:6].ljust(6, "0")
        t = calendar.timegm((int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)), 0, 0, 0)) + int(frac) / 1e6
        if t_node_cmd is not None and t < t_node_cmd - 0.001:
            continue
        if t_node_end is not None and t > t_node_end + 0.001:
            continue
        times.append(t)
        codes[m.group(10)] = codes.get(m.group(10), 0) + 1
    if not times:
        out["reason"] = "no POST /predict line of the server inside the node run window"
        return out
    times.sort()
    out["n"] = len(times)
    out["first_wall"], out["last_wall"] = times[0], times[-1]
    out["status_counts"] = codes
    out["n_non_200"] = sum(v for k, v in codes.items() if k != "200")
    gaps = [(b - a) * 1e3 for a, b in zip(times, times[1:])]
    if gaps:
        out["inter_arrival_ms"] = {"p50": _rnd(lib.percentile(gaps, 0.5), 1), "max": _rnd(max(gaps), 1)}
    return out


# ----------------------------------------------------------------------------------------------- GPU hidden evidence
def _provenance_gpu(run_dir):
    """What the script's own provenance.txt says about the GPU: {"gpu", "nvidia_nodes", "cuda_visible_devices", "captured"}."""
    res = {"gpu": None, "nvidia_nodes": None, "cuda_visible_devices": None, "captured": False}
    text = _read_text(os.path.join(run_dir, "provenance.txt")) if run_dir else None
    if not text:
        return res
    res["captured"] = True
    m = re.search(r"^gpu:\s*(\S+)", text, re.M)
    if m:
        res["gpu"] = m.group(1)
    m = re.search(r"nvidia device nodes in container:\s*(\[[^\]]*\])", text)
    if m:
        body = m.group(1).strip("[]").strip()
        res["nvidia_nodes"] = [x.strip(" '\"") for x in body.split(",") if x.strip(" '\"")] if body else []
    m = re.search(r"CUDA_VISIBLE_DEVICES in container:\s*(\[[^\]]*\])", text)
    if m:
        res["cuda_visible_devices"] = m.group(1).strip("[]").strip()
    return res


def _inspect_to_summary(item):
    """A docker-inspect object or an lib.inspect_summary dict -> the summary dict; None for anything else."""
    if not isinstance(item, dict) or not item:
        return None
    if "HostConfig" in item or "Config" in item:
        return lib.inspect_summary(item)
    if any(k in item for k in ("device_requests", "devices", "cuda_visible_devices", "nvidia_devices")):
        return item
    return None


def _smi_sample_pids(sample):
    """(usable, [pids]) of one nvidia-smi sample: a list of rows, {'rc', 'rows'|'apps'|'pids'}, or the (rc, rows, text)
    triple of lib.nvidia_compute_apps."""
    if isinstance(sample, (list, tuple)) and len(sample) == 3 and isinstance(sample[0], int) and not isinstance(sample[0], bool) \
            and isinstance(sample[1], (list, tuple)):
        if sample[0] != 0:
            return False, []
        sample = sample[1]
    if isinstance(sample, dict):
        if sample.get("rc") not in (None, 0):
            return False, []
        rows = sample.get("rows", sample.get("apps", sample.get("pids")))
        if rows is None:
            return False, []
    else:
        rows = sample
    if not isinstance(rows, (list, tuple)):
        return False, []
    pids = []
    for r in rows:
        if isinstance(r, dict) and isinstance(r.get("pid"), int):
            pids.append(r["pid"])
        elif isinstance(r, int) and not isinstance(r, bool):
            pids.append(r)
        elif isinstance(r, str) and r.strip().isdigit():
            pids.append(int(r.strip()))
    return True, pids


def gpu_hidden(run_dir, inspect_capture, smi_samples, container_pids, server_inspects=None,
               allowed_server_devices=("/dev/tenstorrent/0",)):
    """The three-source GPU-hidden verdict of ONE node run (PASS | FAIL | INCOMPLETE; missing evidence is never PASS).

      1 provenance      the script's own provenance.txt: 'gpu: none' and 'nvidia device nodes in container: []'
      2 inspect         docker inspect of the LIVE node container captured by a poller: no DeviceRequests, no /dev/nvidia*
                        device, CUDA_VISIBLE_DEVICES set to the empty string. inspect_capture is one inspect object, one
                        lib.inspect_summary dict, or a list of them (a poller keeps several); None = nothing captured
      3 nvidia_smi      compute-apps snapshots of the host GPU (list of samples: rows or {'rc', 'rows'}); no host pid of the
                        node container (container_pids, from docker top) may be among them
    server_inspects (optional): docker inspect objects / summaries of the model servers of this run; each must show only the
    devices of allowed_server_devices and no DeviceRequests (shown under 'servers', FAIL when violated).

    Returns {"provenance": {"gpu", "nvidia_nodes", ...}, "inspect": {"captured", "n", "device_requests", "devices",
    "cuda_visible_devices"}, "nvidia_smi": {"samples", "container_pid_hits"}, "servers": {...}, "verdict", "reasons": [..]}."""
    reasons = []
    fail = []
    prov = _provenance_gpu(run_dir)
    if not prov["captured"]:
        reasons.append("provenance.txt of the run is missing")
    else:
        if prov["gpu"] != "none":
            fail.append("provenance says gpu: %s" % prov["gpu"])
        if prov["nvidia_nodes"] is None:
            reasons.append("provenance.txt has no 'nvidia device nodes in container' line")
        elif prov["nvidia_nodes"]:
            fail.append("provenance lists nvidia device nodes %s" % prov["nvidia_nodes"])
    # inspect
    items = inspect_capture if isinstance(inspect_capture, (list, tuple)) else ([inspect_capture] if inspect_capture else [])
    sums = [s for s in (_inspect_to_summary(i) for i in items) if s]
    dev_req, devices, cuda_vals = [], [], []
    for s in sums:
        dev_req.extend(s.get("device_requests") or [])
        devices.extend(d for d in (s.get("devices") or []) if d not in devices)
        cuda_vals.append(s.get("cuda_visible_devices"))
    insp = {"captured": bool(sums), "n": len(sums), "device_requests": dev_req, "devices": devices,
            "cuda_visible_devices": (cuda_vals[0] if cuda_vals and all(c == cuda_vals[0] for c in cuda_vals) else (cuda_vals or None))}
    if not sums:
        reasons.append("no docker inspect of the live node container was captured")
    else:
        if dev_req:
            fail.append("the node container has DeviceRequests %s" % dev_req)
        nv = [d for d in devices if d and "/dev/nvidia" in d]
        if nv:
            fail.append("the node container has nvidia devices %s" % nv)
        for c in cuda_vals:
            if c is None:
                reasons.append("CUDA_VISIBLE_DEVICES is not set in the node container (the script's --no-gpu sets it empty)")
                break
            if c != "":
                fail.append("CUDA_VISIBLE_DEVICES=%s in the node container" % c)
                break
    # nvidia-smi
    flat_pids = []
    for item in container_pids or []:
        flat_pids.extend(item if isinstance(item, (list, tuple, set)) else [item])
    pids_c = set(p for p in flat_pids if isinstance(p, int) and not isinstance(p, bool))
    usable, hits = 0, 0
    for sample in smi_samples or []:
        ok, pids = _smi_sample_pids(sample)
        if ok:
            usable += 1
            hits += sum(1 for p in pids if p in pids_c)
    smi = {"samples": usable, "container_pid_hits": hits, "container_pids_known": len(pids_c)}
    if usable == 0:
        reasons.append("no usable nvidia-smi compute-apps snapshot")
    elif not pids_c:
        reasons.append("the node container's host pids are unknown (docker top gave none), so the snapshots prove nothing")
    if hits:
        fail.append("%d node-container pid(s) appear among the nvidia-smi compute apps" % hits)
    # servers
    servers = None
    if server_inspects:
        bad, n = [], 0
        for item in server_inspects:
            s = _inspect_to_summary(item)
            if not s:
                continue
            n += 1
            devs = [d for d in (s.get("devices") or []) if d]
            extra = [d for d in devs if d not in allowed_server_devices]
            if s.get("device_requests"):
                bad.append("%s has DeviceRequests" % (s.get("name") or "a server"))
            if extra:
                bad.append("%s has devices %s" % (s.get("name") or "a server", extra))
        servers = {"checked": n, "problems": bad, "allowed_devices": list(allowed_server_devices)}
        if bad:
            fail.extend(bad)
    if fail:
        verdict = "FAIL"
    elif reasons:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS"
    out = {"provenance": {"gpu": prov["gpu"], "nvidia_nodes": prov["nvidia_nodes"], "cuda_visible_devices": prov["cuda_visible_devices"]},
           "inspect": insp, "nvidia_smi": smi, "verdict": verdict, "reasons": fail + reasons}
    if servers is not None:
        out["servers"] = servers
    return out


# ----------------------------------------------------------------------------------------------- per-module extractors
def _result(extra_timings=None):
    return {"timings": dict(extra_timings or {}), "metrics": {}, "script_verdict": "unknown", "notes": [], "reasons": {}}


def _bag_lead(plan_module, res):
    """bag_lead_s = bag.lead_in_s + bag.player_delay_s of the plan (an artefact of the replay, printed apart, never in a sum)."""
    bag = (plan_module or {}).get("bag") or {}
    lead, delay = bag.get("lead_in_s"), bag.get("player_delay_s")
    if _num(lead) and _num(delay):
        res["timings"]["bag_lead_s"] = _rnd(lead + delay, 3)
    else:
        res["timings"]["bag_lead_s"] = None
        res["reasons"]["bag_lead_s"] = ("the module has no bag of its own (the planner drives a route)" if not bag
                                        else "the bag is played inside the simulator by the script: the plan records no lead-in for it")


def _timing_block(stats, keys=("median", "mean", "p95", "max")):
    """{n, min, median, mean, p95, [p99], max} from a drive.json / monitor.json timing_stats entry; None when absent."""
    if not isinstance(stats, dict):
        return None
    out = {"n": stats.get("n")}
    for k in ("min",) + tuple(keys):
        out[k] = stats.get(k)
    if "p99" in stats:
        out["p99"] = stats.get("p99")
    return out


def _stack_start_s(run_dir):
    text = _read_text(os.path.join(run_dir, "provenance.txt")) or ""
    vals = re.findall(r"stack_start_s:\s*(\d+)", text)
    return float(vals[-1]) if vals else None


def _extract_planner(run_dir, plan_module, res):
    drive = _read_json(os.path.join(run_dir, "drive.json"))
    if not isinstance(drive, dict):
        res["reasons"]["drive.json"] = "drive.json is missing or unreadable in the run directory"
        res["notes"].append("no drive.json: the planner run left no result")
        return res
    m = res["metrics"]
    m["success"] = drive.get("success")
    m["criterion"] = drive.get("criterion")
    m["drive_s"] = drive.get("drive_s")
    m["time_to_first_motion_s"] = drive.get("time_to_first_motion_s")
    m["stack_start_s"] = _stack_start_s(run_dir)
    if m["stack_start_s"] is None:
        res["reasons"]["stack_start_s"] = "no 'stack_start_s' line in provenance.txt"
    rs = drive.get("rate_stats") or {}
    traj = rs.get("/planning/trajectory")
    if isinstance(traj, dict) and traj.get("n") is not None:
        m["trajectory_period_ms"] = {"n": traj.get("n"), "p50": traj.get("period_ms_p50"), "p95": traj.get("period_ms_p95"),
                                     "p99": traj.get("period_ms_p99"), "max": traj.get("period_ms_max")}
        m["n_over_110ms"] = traj.get("n_over_110ms")
        m["wall_hz"] = traj.get("wall_hz")
        if traj.get("period_ms_p99") is None:
            res["reasons"]["trajectory_period_ms.p99"] = "this drive.json has no period_ms_p99 (older drive_planning_sim.py)"
        if traj.get("n_over_110ms") is None:
            res["reasons"]["n_over_110ms"] = "this drive.json has no n_over_110ms (older drive_planning_sim.py)"
    else:
        m["trajectory_period_ms"] = {"n": None, "p50": None, "p95": None, "p99": None, "max": None}
        m["n_over_110ms"] = None
        m["wall_hz"] = None
        res["reasons"]["trajectory_period_ms"] = "drive.json has no rate_stats for /planning/trajectory"
    cand = rs.get("/planning/generator/diffusion_planner/candidate_trajectories")
    if isinstance(cand, dict):
        m["candidate_period_ms"] = {"n": cand.get("n"), "p50": cand.get("period_ms_p50"), "p95": cand.get("period_ms_p95"),
                                    "p99": cand.get("period_ms_p99"), "max": cand.get("period_ms_max")}
    ts = drive.get("timing_stats") or {}
    for out_key, suffix in (("inference_time_ms", "/diffusion_planner_node/debug/inference_time_ms"),
                            ("processing_time_ms", "/diffusion_planner_node/debug/processing_time_ms")):
        hit = [v for k, v in ts.items() if k.endswith(suffix)]
        m[out_key] = _timing_block(hit[0]) if hit else None
        if m[out_key] is None:
            res["reasons"][out_key] = "drive.json timing_stats has no %s" % suffix
    if drive.get("success") is True and drive.get("criterion") == "ARRIVED":
        res["script_verdict"] = "ok"
    else:
        res["script_verdict"] = "bad_result"
        res["notes"].append("the drive did not arrive: criterion %s (%s)" % (drive.get("criterion"), (drive.get("reason") or "")[:160]))
    _bag_lead(plan_module, res)
    return res


def _extract_cp_integrated(run_dir, plan_module, res):
    mon = _read_json(os.path.join(run_dir, "monitor.json"))
    verdict_text = _read_text(os.path.join(run_dir, "verdict.txt")) or ""
    meta = _read_json(os.path.join(run_dir, "run_meta.json")) or {}
    m = res["metrics"]
    m["stack_start_s"] = _stack_start_s(run_dir)
    if m["stack_start_s"] is None:
        res["reasons"]["stack_start_s"] = "no 'stack_start_s' line in provenance.txt"
    if not isinstance(mon, dict):
        res["reasons"]["monitor.json"] = "monitor.json is missing or unreadable in the run directory"
        res["notes"].append("no monitor.json: the CenterPoint run left no result")
    else:
        rs = (mon.get("rate_stats") or {}).get("/perception/object_recognition/detection/centerpoint/objects")
        if isinstance(rs, dict):
            m["period_wall_ms"] = {"n": rs.get("n"), "p50": rs.get("period_wall_ms_p50"), "p95": rs.get("period_wall_ms_p95"),
                                   "max": rs.get("period_wall_ms_max"), "p99": None}
            m["wall_hz"] = rs.get("wall_hz")
        else:
            m["period_wall_ms"] = {"n": None, "p50": None, "p95": None, "max": None, "p99": None}
            res["reasons"]["period_wall_ms"] = "monitor.json has no rate_stats for the centerpoint objects topic"
        res["reasons"]["period_wall_ms.p99"] = "monitor.json has no p99; the bag uses sim time"
        os_ = (mon.get("object_stats") or {}).get("/perception/object_recognition/detection/centerpoint/objects") or {}
        m["non_empty_fraction"] = os_.get("non_empty_frac")
        m["objects_per_frame_median"] = os_.get("median")
        ts = mon.get("timing_stats") or {}
        for out_key, tail in CP_TIMING_KEYS.items():
            hit = [v for k, v in ts.items() if k.endswith("/lidar_centerpoint/debug/" + tail)]
            m[out_key] = _timing_block(hit[0]) if hit else None
            if m[out_key] is None:
                res["reasons"][out_key] = "monitor.json timing_stats has no lidar_centerpoint/debug/%s" % tail
        m["init_gnss"] = mon.get("init_gnss")
    m["verdict"] = verdict_text.strip().splitlines()[-1] if verdict_text.strip() else None
    if "CENTERPOINT_DETECTIONS OK" in verdict_text:
        res["script_verdict"] = "ok"
    elif "CENTERPOINT_DETECTIONS" in verdict_text or meta.get("healthy") is False:
        res["script_verdict"] = "bad_result"
        res["notes"].append("the script's own verdict: %s" % (m["verdict"] or "unhealthy"))
    elif not verdict_text:
        res["reasons"]["verdict"] = "verdict.txt is missing"
    if isinstance(meta.get("attempts"), int) and meta["attempts"] > 1:
        res["notes"].append("the logging script made %d attempts (retry reasons: %s); the first stack-ready marker is the one timed"
                            % (meta["attempts"], meta.get("retry_reasons")))
    res["reasons"]["first_output"] = "an integrated run has no output stamp the harness can see: the first output is not measured"
    res["timings"]["first_output_wall"] = None
    res["timings"]["first_inference_s"] = None
    _bag_lead(plan_module, res)
    return res


def _node_log_notes(meta, res):
    """Non-zero counters of replay_meta.json node_log_counts become notes (never a verdict by themselves)."""
    counts = (meta or {}).get("node_log_counts") or {}
    bad = dict((k, v) for k, v in counts.items() if k in ("error", "fatal", "process_died", "cuda_error", "traceback", "no_reply",
                                                         "detection_failed", "inference_failed", "timeout_lines", "to_down",
                                                         "up_to_down", "probation_failed") and _num(v) and v > 0)
    if bad:
        res["notes"].append("node log counters above zero: %s" % json.dumps(bad, sort_keys=True))


def _extract_db3(module, run_dir, plan_module, res):
    cfg = DB3_TOPICS.get(module)
    m = res["metrics"]
    if cfg is None:
        res["reasons"]["db3"] = "module %s has no db3 extractor" % module
        return res
    files = _db3_files(run_dir)
    meta = _read_json(os.path.join(run_dir, "replay_meta.json")) or {}
    _node_log_notes(meta, res)
    if not files:
        res["reasons"]["replay_bag"] = "no replay_bag/*.db3 in the run directory"
        res["notes"].append("no recorded bag: the replay left no output")
        res["script_verdict"] = "bad_result" if os.path.isfile(os.path.join(run_dir, "replay_meta.json")) else "unknown"
        return res
    db3 = files[0]
    rp = db3_receive_periods(db3, cfg["objects"], dedupe_header_stamp=True)
    m["receive_period_ms"] = {"n": rp["n"], "p50": rp["p50"], "p95": rp["p95"], "p99": rp["p99"], "max": rp["max"], "min": rp["min"],
                              "n_gaps": rp["n_gaps"], "p99_reliable": bool(rp["n_gaps"] >= P99_RELIABLE_MIN_N)}
    m["gaps_over_120ms"] = rp["gaps_over_120ms"]
    m["gaps_over_150ms"] = rp["gaps_over_150ms"]
    m["n_outputs"] = rp["n"]
    bag = (plan_module or {}).get("bag") or {}
    expected = bag.get("n_expected_outputs")
    if not _num(expected) and _num(meta.get(cfg["meta_in"])):
        expected = meta.get(cfg["meta_in"])
    m["n_expected"] = expected
    m["first_output_wall"] = rp["first_wall"]
    if rp["reason"]:
        res["reasons"]["receive_period_ms"] = rp["reason"]
    dbg = {}
    why = {}
    for key, tail in cfg["debug"].items():
        vals = db3_decode_float64_series(db3, cfg["debug_prefix"] + tail, why)
        dbg[key] = None if vals is None else _stats_series(vals, 3)
        if vals is None:
            res["reasons"]["debug.%s" % key] = why.get(cfg["debug_prefix"] + tail, "not decodable")
    m["debug"] = dbg
    pl = dbg.get("pipeline_latency_ms")
    if isinstance(pl, dict) and _num(pl.get("median")) and pl["median"] > 1e7:
        res["notes"].append("debug.pipeline_latency_ms is not meaningful in this replay (the node subtracts a bag-time header stamp "
                            "from wall time); it is recorded as the node published it and is not used")
    # timings
    t = res["timings"]
    t["first_output_wall"] = rp["first_wall"]
    t["first_input_wall"] = None
    t["first_inference_s"] = None
    res["reasons"]["first_input_wall"] = "input not recorded"
    res["reasons"]["first_inference_s"] = "input not recorded"
    ps = _utc_file_to_epoch(os.path.join(run_dir, "play_start_utc.txt"))
    if ps is not None and rp["first_wall"] is not None:
        t["first_output_after_play_start_s"] = _rnd(rp["first_wall"] - ps, 1)
        t["first_output_after_play_start_resolution_s"] = 1.0
        res["notes"].append("first_output_after_play_start_s includes the player delay and the bag lead-in; play start has 1 s resolution")
    else:
        t["first_output_after_play_start_s"] = None
        res["reasons"]["first_output_after_play_start_s"] = "no play_start_utc.txt or no output in the bag"
    _bag_lead(plan_module, res)
    # verdict: outputs counted against the bag, the player ended cleanly
    ok = True
    if _num(expected):
        if rp["n"] != int(expected):
            ok = False
            res["notes"].append("%d outputs recorded, %d expected from the bag" % (rp["n"], int(expected)))
    if _num(meta.get("play_exit_code")) and meta.get("play_exit_code") != 0:
        ok = False
        res["notes"].append("the bag player exit code was %s" % meta.get("play_exit_code"))
    if rp["n"] == 0:
        ok = False
    res["script_verdict"] = "ok" if ok else "bad_result"
    return res


def _bev_load(run_dir):
    msgs = [r for r in _read_jsonl(os.path.join(run_dir, "bboxes.jsonl")) if r.get("kind", "objects") == "objects"]
    imgs = [r for r in _read_jsonl(os.path.join(run_dir, "images.jsonl")) if r.get("cam")]
    return msgs, imgs


def _delays_after_last_image(msgs, imgs):
    """Per output: receive time minus the receive time of the LAST image of its own set (bevdet_trt_guard.py associate_sets:
    per camera the image whose stamp is nearest to the output's stamp within 0.25 s) in ms."""
    by_cam = {}
    for i in imgs:
        if i.get("stamp_ns") is not None and _num(i.get("t_recv_wall")):
            by_cam.setdefault(i["cam"], []).append(i)
    out = []
    for m in msgs:
        if m.get("stamp_ns") is None or not _num(m.get("t_recv_wall")):
            continue
        arr = []
        for lst in by_cam.values():
            c = [i for i in lst if abs(i["stamp_ns"] - m["stamp_ns"]) <= ASSOC_WINDOW_NS]
            if c:
                arr.append(min(c, key=lambda i: abs(i["stamp_ns"] - m["stamp_ns"]))["t_recv_wall"])
        if arr:
            out.append((m["t_recv_wall"] - max(arr)) * 1e3)
    return out


def _extract_bev(module, run_dir, plan_module, res, with_debug):
    m = res["metrics"]
    msgs, imgs = _bev_load(run_dir)
    summary = _read_json(os.path.join(run_dir, "summary.json")) or {}
    verdict = _read_json(os.path.join(run_dir, "verdict.json"))
    meta = _read_json(os.path.join(run_dir, "replay_meta.json")) or {}
    _node_log_notes(meta, res)
    bag = (plan_module or {}).get("bag") or {}
    expected = bag.get("n_expected_outputs")
    if not _num(expected):
        expected = summary.get("expected") if _num(summary.get("expected")) else None
    m["n_outputs"] = len(msgs)
    m["n_expected_sets"] = expected
    t = res["timings"]
    if not msgs:
        res["reasons"]["bboxes.jsonl"] = "bboxes.jsonl is missing, empty or has no object messages"
        res["notes"].append("no recorded outputs")
        m["output_period_ms"] = _period_stats([], 2)
        m["delay_after_last_image_ms"] = None
        m["objects_per_frame_median"] = None
        res["script_verdict"] = "bad_result" if (isinstance(verdict, dict) or meta) else "unknown"
        for k in ("first_input_wall", "first_output_wall", "first_inference_s", "first_output_after_play_start_s"):
            t[k] = None
            res["reasons"][k] = "no outputs recorded"
        _bag_lead(plan_module, res)
        return res
    tr = [r["t_recv_wall"] for r in msgs if _num(r.get("t_recv_wall"))]
    period = _period_stats([(b - a) * 1e3 for a, b in zip(tr, tr[1:])], 2)
    m["output_period_ms"] = period
    if not period["p99_reliable"]:
        res["notes"].append("output period p99 is over only %d intervals (< %d): printed, not reliable" % (period["n"], P99_RELIABLE_MIN_N))
    sp = summary.get("period_recv_ms") if isinstance(summary, dict) else None
    if isinstance(sp, dict) and _num(sp.get("p99")) and _num(period["p99"]) and abs(sp["p99"] - period["p99"]) > 0.011:
        res["notes"].append("output period p99 %.2f ms differs from summary.json %.2f ms" % (period["p99"], sp["p99"]))
    delays = _delays_after_last_image(msgs, imgs)
    if delays:
        d = _period_stats(delays, 2)
        m["delay_after_last_image_ms"] = {"n": d["n"], "p50": d["p50"], "p95": d["p95"], "max": d["max"]}
    else:
        sd = summary.get("output_delay_after_last_image_of_own_set_ms") if isinstance(summary, dict) else None
        if isinstance(sd, dict) and _num(sd.get("p50")):
            m["delay_after_last_image_ms"] = {"n": sd.get("n"), "p50": sd.get("p50"), "p95": sd.get("p95"), "max": sd.get("max")}
            res["notes"].append("delay after the last image taken from summary.json (no usable images.jsonl)")
        else:
            m["delay_after_last_image_ms"] = None
            res["reasons"]["delay_after_last_image_ms"] = "no images.jsonl and no summary.json delay: not measured"
    counts = [r.get("n") for r in msgs if _num(r.get("n"))]
    m["objects_per_frame_median"] = statistics.median(counts) if counts else None
    if with_debug:
        dbg = summarize_debug_jsonl(os.path.join(run_dir, "debug.jsonl"))
        m["debug"] = dict((name, dbg.get(name)) for name in BEV_DEBUG_NAMES)
        for name in BEV_DEBUG_NAMES:
            if dbg.get(name) is None:
                res["reasons"]["debug.%s" % name] = "debug.jsonl has no '%s' series" % name
    else:
        res["reasons"]["debug"] = "no per-request debug topics recorded by replay_bevdet.sh"
    # timings
    first_in = min((i["t_recv_wall"] for i in imgs if _num(i.get("t_recv_wall"))), default=None)
    first_out = min(tr) if tr else None
    t["first_input_wall"] = first_in
    t["first_output_wall"] = first_out
    if first_in is not None and first_out is not None:
        t["first_inference_s"] = _rnd(first_out - first_in, 3)
        res["notes"].append("first_inference_s = first output minus first image at the recorder; it includes the ApproximateTime sync "
                            "hold-back of about one frame period and the node's own first-frame work")
    else:
        t["first_inference_s"] = None
        res["reasons"]["first_inference_s"] = "no images.jsonl (input stamps) or no output" if first_in is None else "no output"
    ps = _as_float_file(os.path.join(run_dir, "play_start_wall.txt"))
    if ps is not None and first_out is not None:
        t["first_output_after_play_start_s"] = _rnd(first_out - ps, 3)
        res["notes"].append("first_output_after_play_start_s includes the player delay and the bag lead-in")
    else:
        t["first_output_after_play_start_s"] = None
        res["reasons"]["first_output_after_play_start_s"] = "no play_start_wall.txt"
    _bag_lead(plan_module, res)
    # verdict: the script's own verdict.json decides, the output count is checked against the bag
    ok = True
    if isinstance(verdict, dict):
        if verdict.get("accepted") is not True:
            ok = False
            res["notes"].append("the script's own verdict: not accepted (%s)" % verdict.get("reason"))
    if _num(expected) and len(msgs) != int(expected):
        ok = False
        res["notes"].append("%d outputs recorded, %d expected from the bag" % (len(msgs), int(expected)))
    if _num(meta.get("play_exit_code")) and meta.get("play_exit_code") != 0:
        ok = False
        res["notes"].append("the bag player exit code was %s" % meta.get("play_exit_code"))
    res["script_verdict"] = "ok" if ok else "bad_result"
    return res


def extract_node(module, mode, run_dir, plan_module, t_node_cmd, t_node_end, console_text):
    """Everything one node run leaves behind, as {"timings", "metrics", "script_verdict", "notes", "reasons"}.
    script_verdict is the script's own judgement (ok | bad_result | unknown); the harness maps a script exit code that is not
    in the plan's expected_exit to infra_failed itself. timings carries node_ready_s (+ source and resolution),
    node_teardown_s and the bag/first-output stamps; the swap-side numbers (gap_swap_to_node_s) are the caller's."""
    res = _result()
    if not run_dir or not _isdir(run_dir):
        res["reasons"]["run_dir"] = "no run directory"
        res["notes"].append("no run directory: nothing to extract")
        run_dir_ok = False
    else:
        run_dir_ok = True
    extractor = (plan_module or {}).get("extractor")
    if run_dir_ok:
        if extractor == "cp_monitor" and mode == "replay":
            extractor = "db3_period"      # CenterPoint chosen as a bag replay: the plan's alternative recipe
        if extractor == "planner_drive":
            _extract_planner(run_dir, plan_module, res)
        elif extractor == "cp_monitor":
            _extract_cp_integrated(run_dir, plan_module, res)
        elif extractor == "db3_period":
            _extract_db3(module, run_dir, plan_module, res)
        elif extractor == "bev_summary":
            _extract_bev(module, run_dir, plan_module, res, with_debug=False)
        elif extractor == "bevformer_summary":
            _extract_bev(module, run_dir, plan_module, res, with_debug=True)
        else:
            res["reasons"]["extractor"] = "unknown extractor %r for module %s" % (extractor, module)
    secs, src, resolution, why = node_ready(module, mode, run_dir, console_text, t_node_cmd, plan_module)
    res["timings"]["node_ready_s"] = secs
    res["timings"]["node_ready_source"] = src
    res["timings"]["resolution_s"] = resolution
    if why:
        res["reasons"]["node_ready_s"] = why
    tsecs, twhy = node_teardown(module, mode, run_dir, console_text, t_node_end, plan_module)
    res["timings"]["node_teardown_s"] = tsecs
    if twhy:
        res["reasons"]["node_teardown_s"] = twhy
    return res


# ----------------------------------------------------------------------------------------------- tiny CLI (read-only)
def main(argv=None):
    """python3 -B -I scripts/tt/ttaw_p5_extract.py node MODULE MODE RUN_DIR [--plan FILE] [--console FILE]
       python3 -B -I scripts/tt/ttaw_p5_extract.py db3 DB3_FILE TOPIC
    Prints JSON; reads only. For checking the extractors against old run directories."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("node", "db3"):
        sys.stdout.write("usage: ttaw_p5_extract.py node MODULE MODE RUN_DIR [--plan FILE] [--console FILE] | db3 DB3_FILE TOPIC\n")
        return lib.EXIT_USAGE if argv else lib.EXIT_OK
    if argv[0] == "db3":
        if len(argv) != 3:
            sys.stdout.write("usage: ttaw_p5_extract.py db3 DB3_FILE TOPIC\n")
            return lib.EXIT_USAGE
        sys.stdout.write(json.dumps(db3_receive_periods(argv[1], argv[2]), indent=1, sort_keys=True) + "\n")
        return lib.EXIT_OK
    args, plan_path, console_path, i = [], None, None, 1
    while i < len(argv):
        if argv[i] == "--plan" and i + 1 < len(argv):
            plan_path = argv[i + 1]
            i += 2
        elif argv[i] == "--console" and i + 1 < len(argv):
            console_path = argv[i + 1]
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 3 or args[0] not in lib.MODULES:
        sys.stdout.write("usage: ttaw_p5_extract.py node MODULE MODE RUN_DIR [--plan FILE] [--console FILE]\n")
        return lib.EXIT_USAGE
    plan, _sha = lib.load_plan(plan_path)
    pm = lib.effective_module(plan, args[0], args[1])
    text = _read_text(console_path) if console_path else ""
    out = extract_node(args[0], args[1], args[2], pm, None, None, text or "")
    sys.stdout.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return lib.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
