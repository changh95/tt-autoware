#!/usr/bin/env python3
"""phase3_report.py - report of a Phase 3 session (CenterPoint: TensorRT versus the TT backend), written by phase3_matrix.sh.

Host python (numpy is not needed; stdlib only). Reads a session directory (manifest.json and the run directories it names, the compare/<group>/compare.json files
made by compare_detections.py) and writes report.md and report.json next to the manifest:

    phase3_report.py SESSION_DIR [--compare] [--compare-name NAME] [--force-compare] [--out-md F] [--out-json F]
    phase3_report.py --selftest
      --compare   first run compare_detections.py for every group of runs that has no (or an out-of-date) compare/<group>/compare.json, through
                  `replay_cp.sh --compare` (one --no-gpu container, removed afterwards; no chip, no GPU), then report
      groups      replay_<input>_<profile>   trt1 trt2 tt1 tt2 of one input and profile: tt1 vs trt1 (CROSS), tt1 vs trt2 (CROSS, second view),
                                             trt2 vs trt1 (NOISE floor), tt2 vs tt1 (NOISE of the TT backend)
                  tinybase_<input>           tiny against base: tt_tiny vs tt_base and trt_tiny vs trt_base (reported, not gated)
                  logging_<profile>          the integrated logging-simulator runs: tt1 vs trt1, tt1 vs trt2, trt2 vs trt1

=======================================================================================================================================================
PRE-REGISTERED CRITERIA
These criteria were CHOSEN BY US (the author of the Phase 3 tooling, 2026-11-21). The PLAN (Phase 3) has no numeric target: it asks for "object matching rate,
identical topic and message format, rate kept, GPU hidden". The numbers below were written into this file BEFORE any Phase 3 data existed (no TT or TensorRT replay of
a Phase 3 input had been run when this was written) and are the code constants CRIT below. They are not tuned afterwards: if the data show they were badly chosen, the
report still states the verdict by THESE numbers and the write-up discusses the criterion separately.

(a) OUTPUT RATE, per TT run, at 10 Hz input played at 1.0x:
      a1  the period of the detection-list output (bag RECEIVE times: wall clock in the standalone replay, simulation clock in the integrated run) has p99 <= 120 ms
      a2  no client failure of any kind: zero client timeout lines ('no reply within', 'Inference failed'), zero client transitions to Down (the pattern '-> Down':
          'Up -> Down' AND 'Unknown -> Down', which is a start-up outage: the first request failed) and zero 'probation request failed' lines in the node log (integrated
          run: counted on the CenterPoint client's logger only), AND zero ERROR-level /diagnostics messages of the node (a single failed request, or two in a row, logs
          nothing: the client goes Down only after 3 failures in a row, but the node sets an ERROR diagnostic for every failed request). No recorded diagnostics = UNDETERMINED.
      a3  zero missing frames: every header.stamp that the TensorRT run r1 published FROM THE COMMON START on is also published by the TT run (A-only count 0), where the
          common start is the later of the two runs' first published stamps (a node publishes only from the first cloud that has a TF, and while it waits for the TF in its
          callback its subscription queue overflows, so which of the first frames each run publishes depends on timing); and the TT run's first published frame is at most
          5 frames (0.5 s) later than the TensorRT run's. The start-up counts are reported
      a4  the mean output rate is at least 95 % of the TensorRT run's mean output rate on the same input (the sample bag is 10.05 Hz, PandaSet 10.0 Hz)
    integrated logging runs: a1 uses p99 <= 130 ms instead of 120 ms, because their receive clock is the simulation clock (the sample bag's /clock ticks at about
    100 Hz, so receive stamps are quantized to about 10 ms: observed in a PLUMBING run of 2026-11-21 against a fake server, where consecutive messages carried equal receive
    times; this one number was therefore chosen after seeing plumbing data, not model data), and additionally the detection-list mean rate >= 9.5 Hz (TensorRT healthy
    runs: 9.7 to 10.2 Hz, docs/phase0/autoware.md).
    REVISION 1 (after the independent review of the tooling, still before any Phase 3 data with the real node or the real server existed): a2 was widened from the literal
    'Up -> Down' to the pattern above, because the client logs '<state> -> Down' with state Unknown for a first-request outage and 'probation request failed' while it stays Down.
    A TT run whose node died, never came up, timed out, published nothing or whose player failed (a bad RESULT, never retried by phase3_matrix.sh) is a FAIL cell whatever the
    other criteria say; so is an unhealthy integrated run.
(b) MESSAGE-FORMAT IDENTITY, TT versus TensorRT: strict field-set equality by compare_detections.py (same message type string, frame_id, offered QoS; no field
      populated in one backend and empty in the other; equal value sets of every discrete field, orientation_availability per class; equal on every matched pair),
      and every debug topic the TensorRT node publishes is also published by the TT node (the TT node may publish MORE: tt/*).
(c) OBJECT AGREEMENT, TT versus TensorRT run r1 of the same input, per input and per profile: over the frames paired by header.stamp, objects with score >= 0.5,
      matched greedily by score, same class, BEV centre distance <= 0.5 m (compare_detections.py, the model card's own rule):
      c1  recall of TT against TensorRT >= 0.95        c2  precision of TT against TensorRT >= 0.95
      c3  the 95th percentile of the score difference of the matched pairs <= 0.05
      c4  NOISE FLOOR: c1 and c2 are not worse than the TensorRT-versus-TensorRT repeat (r2 against r1, same band, same distance) by more than 0.02. Without a
          repeat pair c4 is UNDETERMINED and so is the verdict.
    Where the numbers come from. 0.5 m, 0.95 and 0.95 are the gates of the model card's own comparison of the TT server with the fp32 CPU reference (package smoke test,
    ttaw/server/smoke.py DEFAULT_GATES: same-label BEV centre distance <= 0.5 m, recall and precision >= 0.95, applied per request on all objects; here c1 and c2 aggregate
    over a whole run in the score >= 0.5 band). The card's score gate is the MAXIMUM score difference of a matched pair <= 0.05; c3 uses the 95th percentile of it, a
    RELAXATION chosen by us (the maximum is reported next to it); the card measured on the shipped sample: recall 1.0 and precision 1.0, max score difference 0.0128 for
    base and 0.0018 for tiny. 0.5 m is also about 1.5 voxels (0.32 m) and a quarter of a car width. Score >= 0.5 and not the node's 0.35 threshold: reduced-precision arithmetic on the chip against fp16 in TensorRT moves scores by
    about 0.01 (the card's served-versus-reference score difference: 0.0128 base, 0.0018 tiny), and objects within that distance of the 0.35 threshold flip in and out;
    0.5 keeps 0.15 of margin. Phase 0 measured TensorRT against fp32 onnxruntime at relative L2 7e-4 (voxel encoder) and up to 1.2e-2 (backbone and head), i.e.
    TensorRT is itself not the reference. And TensorRT is not deterministic: according to the Phase 3 recon (read from the source, not re-measured by the author of this
    file) its point shuffle (std::rand, time-seeded) makes pillars with more than 32 points differ from run to run (983 of 26,836 pillars of the PandaSet test frame,
    3.7 %), and the pillar-overflow policy above 40,000 pillars differs from the server's (TensorRT logged 40,621 and 41,517 pillars on the sample bag). Hence c4, the
    margin of 0.02 (a stated choice, no data behind it).
    Reported, not gated: all scores, other distances and IoU, class agreement, size, yaw and centre errors, tiny against base.
(d) GPU HIDDEN, every TT run (replay and integrated): container without a GPU device (provenance 'gpu: none'), CUDA_VISIBLE_DEVICES empty, no /dev/nvidia* in the
    container, zero CUDA error lines in the node / launch log (cudaError, 'Failed to load node'), and, when the host sampler data exist, no compute process of
    the container's pid tree on the host GPU at any sample.
EXIT CONDITION for the CenterPoint module (PLAN: "a TT-versus-TensorRT comparison table per module and the module runs without a GPU"): profile base, every planned
input (and the integrated run, when planned): a, b, c, d all PASS. Precedence: FAIL (a definite failure) over INCOMPLETE (a planned run or pair is missing) over
UNDETERMINED (a criterion could not be decided) over PASS. Tiny is reported with the same criteria but is not part of the exit condition.
Also reported (no gate): the deadline rule of the node (tt.request_timeout_ms 150 ms, provisional): the client round trip p99 <= 100 ms and max < the deadline,
server timing breakdown (decode, preprocess, device, postprocess), first request after READY, base against tiny latency.
=======================================================================================================================================================
"""
import argparse
import collections
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

CRIT = {   # pre-registered (see the header)
    "a_period_p99_ms": 120.0, "a_period_p99_ms_logging": 130.0, "a_rate_fraction_of_trt": 0.95, "a_logging_rate_hz_min": 9.5, "a_start_skew_frames_max": 5,
    "c_score_band": "ge0.5", "c_dist_m": "0.5", "c_recall_min": 0.95, "c_precision_min": 0.95, "c_score_err_p95_max": 0.05, "c_noise_margin": 0.02,
    "deadline_rtt_p99_ms": 100.0, "deadline_default_ms": 150.0,
}
ALLOWED = ("PASS", "FAIL", "UNDETERMINED")


def verdict_of(parts):
    """parts: list of True / False / None -> FAIL if any False, PASS if all True, else UNDETERMINED"""
    if any(p is False for p in parts):
        return "FAIL"
    if parts and all(p is True for p in parts):
        return "PASS"
    return "UNDETERMINED"


def fnum(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return None


# ================================================================================================================ session data
def final_runs(manifest):
    """{id: final record}: the latest attempt that holds a result (ok / bad_result), else the latest attempt"""
    out = {}
    for r in manifest.get("runs", []):
        cur = out.get(r["id"])
        has = r.get("status") in ("ok", "bad_result")
        if cur is None or (has and cur.get("status") not in ("ok", "bad_result")) or (has == (cur.get("status") in ("ok", "bad_result")) and r["attempt"] > cur["attempt"]):
            out[r["id"]] = r
    return out


def run_key(r):
    return (r.get("kind"), r.get("input") if r.get("input") != "-" else None, r.get("backend"), r.get("profile"), r.get("repeat"))


def index_runs(manifest):
    return {run_key(r): r for r in final_runs(manifest).values()}


def plan_groups(manifest):
    """The comparison groups of the session: [{id, kind, input, profile, runs: [(label, run record)], pairs: ['B:A:kind']}]"""
    idx = index_runs(manifest)
    s = manifest.get("settings", {})
    groups = []

    def pick(kind, inp, backend, profile, rep):
        r = idx.get((kind, inp, backend, profile, rep))
        return r if r and r.get("status") in ("ok", "bad_result") and r.get("run_dir") else None
    inputs = sorted({k[1] for k in idx if k[0] == "rp" and k[1]})
    for inp in inputs:
        for prof in sorted({k[3] for k in idx if k[0] == "rp" and k[1] == inp}):
            runs, pairs = [], []
            for lab, backend, rep in (("trt1", "tensorrt", 1), ("trt2", "tensorrt", 2), ("tt1", "tt", 1), ("tt2", "tt", 2)):
                r = pick("rp", inp, backend, prof, rep)
                if r:
                    runs.append((lab, r))
            have = {l for l, _ in runs}
            if {"tt1", "trt1"} <= have:
                pairs.append("tt1:trt1:cross")
            if {"tt1", "trt2"} <= have:
                pairs.append("tt1:trt2:cross")
            if {"trt2", "trt1"} <= have:
                pairs.append("trt2:trt1:noise")
            if {"tt2", "tt1"} <= have:
                pairs.append("tt2:tt1:noise")
            if len(runs) >= 2 and pairs:
                groups.append({"id": "replay_%s_%s" % (inp, prof), "kind": "replay", "input": inp, "profile": prof, "runs": runs, "pairs": pairs})
    for inp in inputs:
        runs, pairs = [], []
        for lab, backend, prof in (("trt_base", "tensorrt", "base"), ("trt_tiny", "tensorrt", "tiny"), ("tt_base", "tt", "base"), ("tt_tiny", "tt", "tiny")):
            r = pick("rp", inp, backend, prof, 1)
            if r:
                runs.append((lab, r))
        have = {l for l, _ in runs}
        if {"tt_tiny", "tt_base"} <= have:
            pairs.append("tt_tiny:tt_base:other")
        if {"trt_tiny", "trt_base"} <= have:
            pairs.append("trt_tiny:trt_base:other")
        if pairs:
            groups.append({"id": "tinybase_%s" % inp, "kind": "tinybase", "input": inp, "profile": "tiny-vs-base", "runs": runs, "pairs": pairs})
    for prof in sorted({k[3] for k in idx if k[0] == "lg"}):
        runs, pairs = [], []
        for lab, backend, rep in (("trt1", "tensorrt", 1), ("trt2", "tensorrt", 2), ("tt1", "tt", 1)):
            r = pick("lg", None, backend, prof, rep)
            if r:
                runs.append((lab, r))
        have = {l for l, _ in runs}
        if {"tt1", "trt1"} <= have:
            pairs.append("tt1:trt1:cross")
        if {"tt1", "trt2"} <= have:
            pairs.append("tt1:trt2:cross")
        if {"trt2", "trt1"} <= have:
            pairs.append("trt2:trt1:noise")
        if pairs:
            groups.append({"id": "logging_%s" % prof, "kind": "logging", "input": "sample-rosbag (logging simulator)", "profile": prof, "runs": runs, "pairs": pairs})
    return groups


def run_bag_path(group, rec):
    return os.path.join(rec["run_dir"], "bag" if group["kind"] == "logging" else "replay_bag")


def run_compares(sdir, groups, replay_cp, name, force, dry=False):
    """compare_detections.py for every group via replay_cp.sh --compare (a --no-gpu container). Returns the list of (group id, status)."""
    done = []
    for g in groups:
        out = os.path.join(sdir, "compare", g["id"])
        js = os.path.join(out, "compare.json")
        paths = [run_bag_path(g, r) for _, r in g["runs"]]
        newest = max([os.path.getmtime(p) for p in paths if os.path.exists(p)] or [0])
        if not force and os.path.isfile(js) and os.path.getmtime(js) >= newest:
            done.append((g["id"], "up to date"))
            continue
        if os.path.isdir(out) and os.listdir(out):
            os.rename(out, out + ".prev.%d" % int(time.time()))
        cmd = [replay_cp, "--compare", "--name", name, "--out", out]
        for lab, r in g["runs"]:
            cmd += ["--run", "%s=%s" % (lab, run_bag_path(g, r))]
        for p in g["pairs"]:
            cmd += ["--pair", p]
        if dry:
            print(" ".join(cmd))
            done.append((g["id"], "dry run"))
            continue
        env = dict(os.environ, TTAW_AW_QUIET="1")
        rc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "compare_run.log"), "w") as fh:
            fh.write(rc.stdout)
        done.append((g["id"], "ok" if rc.returncode == 0 else "FAILED rc %d" % rc.returncode))
    return done


def load_compare(sdir, gid):
    return read_json(os.path.join(sdir, "compare", gid, "compare.json"))


def find_pair(cmp, b, a):
    if not cmp:
        return None
    for c in cmp["comparisons"]:
        if c["a"] == a and c["b"] == b:
            return c
    return None


# ================================================================================================================ evidence parsing
def parse_provenance(path):
    text = read_text(path)
    if text is None:
        return None
    out = {"gpu_line": None, "cuda_visible_devices": None, "nvidia_nodes": None, "baseline": None, "cp_changed_files": None, "cp_diff_sha": None, "cp_binary_sha": [], "scripts_tree_sha": None,
           "input_sha": [], "ws": None}
    in_bin = False
    for line in text.splitlines():
        if line.startswith("gpu:"):
            out["gpu_line"] = line[4:].strip()
        m = re.match(r"CUDA_VISIBLE_DEVICES in container: \[(.*)\]", line)
        if m:
            out["cuda_visible_devices"] = m.group(1)
        m = re.match(r"nvidia device nodes in container: \[(.*)\]", line)
        if m:
            out["nvidia_nodes"] = m.group(1)
        if line.startswith("BASELINE:"):
            out["baseline"] = line
        if line.startswith("ws:"):
            out["ws"] = line[3:].strip()
        m = re.search(r"files changed or new below perception/autoware_lidar_centerpoint: (\d+)", line)
        if m:
            out["cp_changed_files"] = int(m.group(1))
        m = re.search(r"sha256 of 'git diff HEAD' for the package: ([0-9a-f]{64})", line)
        if m:
            out["cp_diff_sha"] = m.group(1)
        m = re.search(r"scripts tree sha256 .*: ([0-9a-f]{64})", line)
        if m:
            out["scripts_tree_sha"] = m.group(1)
        if line.strip().startswith("installed node and library sha256"):
            in_bin = True
            continue
        if in_bin:
            m = re.match(r"^\s+([0-9a-f]{64})\s+(\S+)", line)
            if m:
                out["cp_binary_sha"].append((m.group(2), m.group(1)))
            else:
                in_bin = False
    return out


def gpu_hidden(run_dir, kind):
    """(d) for one TT run directory -> dict with a verdict"""
    prov = parse_provenance(os.path.join(run_dir, "provenance.txt"))
    notes = []
    parts = []
    if prov is None:
        return {"verdict": "UNDETERMINED", "notes": ["no provenance.txt"], "provenance": None}
    for name, ok in (("no GPU device in the container (provenance 'gpu: none')", bool(prov["gpu_line"]) and prov["gpu_line"].startswith("none")),
                     ("CUDA_VISIBLE_DEVICES empty in the container", prov["cuda_visible_devices"] == ""),
                     ("no /dev/nvidia* in the container", prov["nvidia_nodes"] == "")):
        notes.append(("yes: " if ok else "NO: ") + name)
        parts.append(ok)
    meta = read_json(os.path.join(run_dir, "replay_meta.json" if kind == "rp" else "run_meta.json")) or {}
    counts = meta.get("node_log_counts") if kind == "rp" else meta.get("launch_log_counts")
    if counts is None:
        notes.append("no node/launch log counts")
        parts.append(None)
    else:
        n = counts.get("cuda_error", 0) + counts.get("failed_to_load_node", 0)
        notes.append(("yes: " if n == 0 else "NO: ") + "no CUDA error / 'Failed to load node' lines in the log (%d)" % n)
        parts.append(n == 0)
    host = read_text(os.path.join(run_dir, "gpu_apps_host.txt"))
    host_info = None
    if host is None:
        notes.append("no host compute-app sampler data (gpu_apps_host.txt): the host-side check was not made")
    else:
        samples, hit, max_apps = 0, 0, 0
        for line in host.splitlines():
            m = re.match(r"^\d+ apps: (.*) \| container_pids: (.*)$", line)
            if not m:
                continue
            samples += 1
            apps = set()
            for ent in m.group(1).split(";"):
                pid = ent.split(",")[0].strip()
                if pid.isdigit():
                    apps.add(pid)
            max_apps = max(max_apps, len(apps))
            if apps & set(m.group(2).split()):
                hit += 1
        host_info = {"samples": samples, "samples_with_container_pid_among_compute_apps": hit, "max_compute_apps_on_host": max_apps}
        if samples == 0:
            notes.append("host sampler file has no sample lines")
        else:
            notes.append(("yes: " if hit == 0 else "NO: ") + "no compute process of the container's pid tree on the host GPU (%d samples, max %d compute apps on the host)" % (samples, max_apps))
            parts.append(hit == 0)
    return {"verdict": verdict_of(parts), "notes": notes, "provenance": {k: prov[k] for k in ("gpu_line", "cuda_visible_devices", "nvidia_nodes", "ws")}, "host_sampler": host_info}


def parse_param_check(run_dir):
    t = read_text(os.path.join(run_dir, "param_check.txt"))
    if not t:
        return None
    out = {"text": t.strip().splitlines()[:3]}
    m = re.search(r"tt.request_timeout_ms: (\S+) ->", t)
    out["timeout_ms"] = int(m.group(1)) if m and m.group(1).isdigit() else None
    m = re.search(r"(\d+) differences", t)
    out["differences"] = int(m.group(1)) if m else None
    out["as_requested"] = "as requested" in t
    return out


def server_counts(run_dir):
    t = read_text(os.path.join(run_dir, "server_log_delta.txt"))
    if t is None:
        return None
    post = collections.Counter(re.findall(r'"POST /predict HTTP/[0-9.]+"\s+(\d{3})', t))
    return {"post_predict": sum(post.values()), "status_codes": dict(post), "non_200": sum(v for k, v in post.items() if k != "200")}


# ================================================================================================================ criteria
def series_stat(run, key, which="after_first"):
    s = ((run or {}).get("debug_series") or {}).get(key)
    return None if not s else s.get(which)


def diag_errors(run):
    """number of ERROR-level /diagnostics messages of the node in a compare.json run summary; None when no diagnostics were recorded (no evidence)"""
    d = (run or {}).get("diagnostics")
    if not d:
        return None
    return int((d.get("levels") or {}).get("ERROR", 0))


def eval_a(tt_run, trt_run, cross, counts, logging=False):
    """(a) output rate for one TT run. tt_run / trt_run: run summaries of compare.json; cross: the 'tt vs trt' comparison; counts: node/launch log counts"""
    rp = (tt_run or {}).get("receive_period") or {}
    tr = (trt_run or {}).get("receive_period") or {}
    p99 = rp.get("period_ms_p99")
    lim = CRIT["a_period_p99_ms_logging"] if logging else CRIT["a_period_p99_ms"]
    a1 = None if p99 is None else p99 <= lim
    de, de_trt = diag_errors(tt_run), diag_errors(trt_run)
    if counts is None:
        a2, c_detail = (False if (de or 0) > 0 else None), {}
    else:
        c_detail = {k: counts.get(k, 0) for k in ("no_reply", "inference_failed", "up_to_down", "to_down", "probation_failed", "timeout_lines")}
        c_detail["to_down"] = max(c_detail["to_down"], c_detail["up_to_down"])      # '-> Down' includes 'Up -> Down' (older runs only counted that)
        log_n = c_detail["no_reply"] + c_detail["inference_failed"] + c_detail["to_down"] + c_detail["probation_failed"]
        a2 = False if (log_n > 0 or (de or 0) > 0) else (None if de is None else True)
    c_detail["diag_errors"] = de
    if cross is None:
        a3 = None
    else:
        fr = cross["frames"]
        skew = fr.get("start_skew_frames_b_minus_a")
        a3 = (fr.get("a_only_from_common_start", fr["a_only"]) == 0) and (skew is None or skew <= CRIT["a_start_skew_frames_max"])
    rate, rate_trt = rp.get("mean_rate_hz"), tr.get("mean_rate_hz")
    a4 = None if rate is None or rate_trt is None else rate >= CRIT["a_rate_fraction_of_trt"] * rate_trt
    parts = [a1, a2, a3, a4]
    a5 = None
    if logging:
        a5 = None if rate is None else rate >= CRIT["a_logging_rate_hz_min"]
        parts.append(a5)
    return {"verdict": verdict_of(parts), "a1_period_p99_ok": a1, "a1_limit_ms": lim, "period_ms_p50_p95_p99_max": [rp.get(k) for k in ("period_ms_p50", "period_ms_p95", "period_ms_p99", "period_ms_max")],
            "gaps_over_120ms": rp.get("gaps_over_120ms"), "gaps_over_150ms": rp.get("gaps_over_150ms"), "a2_no_timeouts": a2, "log_counts": c_detail, "diag_errors_tt": de, "diag_errors_trt": de_trt,
            "a3_no_missing_frames": a3, "frames_a_only": None if cross is None else cross["frames"]["a_only"], "frames_b_only": None if cross is None else cross["frames"]["b_only"],
            "frames_a_only_from_common_start": None if cross is None else cross["frames"].get("a_only_from_common_start"), "start_skew_frames": None if cross is None else cross["frames"].get("start_skew_frames_b_minus_a"),
            "a4_rate_ok": a4, "rate_hz_tt": rate, "rate_hz_trt": rate_trt, "a5_logging_rate_ok": a5}


def eval_b(cross, tt_run, trt_run):
    if cross is None:
        return {"verdict": "UNDETERMINED", "notes": ["no cross comparison"]}
    f = cross["format"]
    strict = f["strict_identical"]
    sup = None
    if tt_run is not None and trt_run is not None:
        sup = set((trt_run.get("debug_series") or {})) <= set((tt_run.get("debug_series") or {}))
    parts = [strict, sup]
    return {"verdict": verdict_of(parts), "strict_identical": strict, "differences": f["differences"][:10], "debug_topics_superset": sup,
            "trt_debug_topics": sorted((trt_run or {}).get("debug_series") or {}), "tt_debug_topics": sorted((tt_run or {}).get("debug_series") or {})}


def band_rates(pair, dist=None):
    d = (pair or {}).get("match_by_distance_m", {}).get(dist or CRIT["c_dist_m"], {}).get(CRIT["c_score_band"])
    return (None, None, 0, 0) if not d else (d["recall"], d["precision"], d["n_a"], d["n_b"])


def eval_c(cross, noise):
    if cross is None:
        return {"verdict": "UNDETERMINED", "notes": ["no cross comparison"]}
    rec, prec, na, nb = band_rates(cross)
    c1 = None if rec is None else rec >= CRIT["c_recall_min"]
    c2 = None if prec is None else prec >= CRIT["c_precision_min"]
    sp95 = (cross.get("errors_matched_pairs_ge0.5", {}).get("score") or {}).get("p95")
    c3 = None if sp95 is None else sp95 <= CRIT["c_score_err_p95_max"]
    n_rec, n_prec, _, _ = band_rates(noise)
    if noise is None or n_rec is None or n_prec is None or rec is None or prec is None:
        c4 = None
    else:
        c4 = (rec >= n_rec - CRIT["c_noise_margin"]) and (prec >= n_prec - CRIT["c_noise_margin"])
    notes = []
    if c1 is False or c2 is False:
        if n_rec is not None and n_prec is not None and rec is not None and prec is not None and rec >= n_rec - CRIT["c_noise_margin"] and prec >= n_prec - CRIT["c_noise_margin"]:
            notes.append("below the 0.95 gate but NOT worse than the TensorRT-versus-TensorRT noise floor (%s / %s): the gate may be too tight for this input, the verdict stays FAIL by the pre-registered rule" % (fnum(n_rec, 4), fnum(n_prec, 4)))
    return {"verdict": verdict_of([c1, c2, c3, c4]), "recall": rec, "precision": prec, "n_trt_objects_ge0.5": na, "n_tt_objects_ge0.5": nb, "c1_recall_ok": c1, "c2_precision_ok": c2,
            "score_err_p95": sp95, "c3_score_ok": c3, "noise_recall": n_rec, "noise_precision": n_prec, "c4_not_worse_than_noise": c4, "notes": notes}


def deadline_rule(tt_runs, probes, timeout_ms):
    """not gated: round trip p99 <= 100 ms and max < the deadline, from the node's tt/roundtrip_ms (all TT replay runs) and the probes"""
    rows = []
    for name, st in tt_runs:
        if st:
            rows.append({"source": name, "n": st.get("n"), "p50": st.get("p50"), "p99": st.get("p99"), "max": st.get("max")})
    for name, pr in probes:
        st = (pr or {}).get("after_first", {}).get("rtt_ms")
        if st and st.get("n"):
            rows.append({"source": name, "n": st["n"], "p50": st.get("p50"), "p99": st.get("p99"), "max": st.get("max")})
    ok99 = [r["p99"] <= CRIT["deadline_rtt_p99_ms"] for r in rows if r["p99"] is not None]
    okmax = [r["max"] < timeout_ms for r in rows if r["max"] is not None]
    if not rows:
        return {"verdict": "UNDETERMINED", "rows": rows, "timeout_ms": timeout_ms}
    return {"verdict": "HOLDS" if all(ok99) and all(okmax) else "REOPEN", "rows": rows, "timeout_ms": timeout_ms,
            "rule": "round trip p99 <= %g ms and max < the deadline (%s ms) in every source" % (CRIT["deadline_rtt_p99_ms"], timeout_ms)}


# ================================================================================================================ report
def build_report(sdir):
    manifest = read_json(os.path.join(sdir, "manifest.json"))
    if manifest is None:
        raise SystemExit("phase3_report.py: %s/manifest.json missing or unreadable" % sdir)
    idx = index_runs(manifest)
    st = manifest.get("settings", {})
    inputs, tiny_inputs = st.get("inputs", "").split(), st.get("tiny_inputs", "").split()
    profiles, logging_profiles = st.get("profiles", "").split(), st.get("logging_profiles", "").split()
    backends = st.get("backends", "tensorrt tt").split()
    groups = plan_groups(manifest)
    cmps = {g["id"]: load_compare(sdir, g["id"]) for g in groups}
    rep = {"session": manifest.get("session"), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "criteria": CRIT, "settings": st,
           "deviations": manifest.get("deviations", []), "actions": manifest.get("actions", []), "server_sessions": manifest.get("server_sessions", []), "host": manifest.get("host"),
           "runs": [], "replay": {}, "logging": {}, "tinybase": {}, "probes": {}, "problems": [], "not_run": []}
    for r in sorted(final_runs(manifest).values(), key=lambda r: r["id"]):
        rep["runs"].append({k: r.get(k) for k in ("id", "kind", "input", "backend", "profile", "repeat", "label", "status", "exit_code", "attempt", "reason", "run_dir", "start_utc", "end_utc", "load1_before", "load1_after")})
    attempts = collections.Counter(r["id"] for r in manifest.get("runs", []))
    rep["retried_ids"] = sorted(i for i, n in attempts.items() if n > 1)
    rep["logging_restarts"] = []      # run_logging_p3.sh restarts its own stack only for an infrastructure failure; every restart is listed
    for r in sorted(final_runs(manifest).values(), key=lambda r: r["id"]):
        if r.get("kind") == "lg" and r.get("run_dir"):
            lmeta = read_json(os.path.join(r["run_dir"], "run_meta.json")) or {}
            if (lmeta.get("attempts") or 1) > 1:
                rep["logging_restarts"].append({"id": r["id"], "attempts": lmeta["attempts"], "retry_reasons": lmeta.get("retry_reasons") or ["(not recorded)"]})
    cells = []     # exit-condition cells: (name, verdict, required)
    # ---- standalone replays
    for g in groups:
        if g["kind"] != "replay":
            continue
        cmp = cmps[g["id"]]
        inp, prof = g["input"], g["profile"]
        cell = {"group": g["id"], "compare_json_present": cmp is not None, "pairs": {}}
        labels = dict(g["runs"])
        if cmp is None:
            cell["missing"] = "compare/%s/compare.json missing (run: phase3_report.py --compare)" % g["id"]
            rep["replay"][g["id"]] = cell
            if prof == "base" and inp in inputs:
                cells.append(("replay %s %s" % (inp, prof), "UNDETERMINED", True))
            continue
        for p in g["pairs"]:
            b, a, kind = p.split(":")
            c = find_pair(cmp, b, a)
            if c:
                cell["pairs"][p] = {"kind": kind, "frames": c["frames"], "match_ge0.5_0.5m": band_rates(c)[:2], "all_0.5m": [c["match_by_distance_m"]["0.5"]["all"]["recall"], c["match_by_distance_m"]["0.5"]["all"]["precision"]],
                                    "class_agreement": c["class_agreement_at_primary_dist"]["agreement"], "format_strict_identical": c["format"]["strict_identical"], "summary": c}
        tt_run, trt_run = cmp["runs"].get("tt1"), cmp["runs"].get("trt1")
        cross = find_pair(cmp, "tt1", "trt1")
        noise = find_pair(cmp, "trt2", "trt1")
        tt_rec = labels.get("tt1")
        meta = read_json(os.path.join(tt_rec["run_dir"], "replay_meta.json")) if tt_rec else None
        counts = (meta or {}).get("node_log_counts")
        cell["a"] = eval_a(tt_run, trt_run, cross, counts) if tt_run else {"verdict": "UNDETERMINED", "notes": ["no TT run in the group"]}
        cell["b"] = eval_b(cross, tt_run, trt_run)
        cell["c"] = eval_c(cross, noise)
        cell["d"] = gpu_hidden(tt_rec["run_dir"], "rp") if tt_rec else {"verdict": "UNDETERMINED", "notes": ["no TT run"]}
        cell["c_second_view_vs_trt2"] = eval_c(find_pair(cmp, "tt1", "trt2"), noise) if find_pair(cmp, "tt1", "trt2") else None
        cell["tt_noise"] = band_rates(find_pair(cmp, "tt2", "tt1")) if find_pair(cmp, "tt2", "tt1") else None
        cell["param_check_tt"] = parse_param_check(tt_rec["run_dir"]) if tt_rec else None
        cell["server_counts_tt"] = server_counts(tt_rec["run_dir"]) if tt_rec else None
        cell["timing"] = {lab: {k: series_stat(cmp["runs"].get(lab), k) for k in ("processing_time_ms", "cyclic_time_ms", "pipeline_latency_ms", "tt/roundtrip_ms", "tt/server_total_ms", "tt/request_bytes", "tt/num_points")}
                          for lab in ("trt1", "trt2", "tt1", "tt2") if cmp["runs"].get(lab)}
        cell["first"] = {lab: {k: (((cmp["runs"].get(lab) or {}).get("debug_series") or {}).get(k) or {}).get("first") for k in ("processing_time_ms", "tt/roundtrip_ms", "tt/server_total_ms")}
                         for lab in ("tt1", "tt2") if cmp["runs"].get(lab)}
        cell["verdict"] = {k: cell[k]["verdict"] for k in ("a", "b", "c", "d")}
        rep["replay"][g["id"]] = cell
        cv = verdict_of_cell(cell) if ("tt1" in labels and "trt1" in labels) else "INCOMPLETE"      # no TT run or no TensorRT run r1: nothing to compare
        if prof == "base" and inp in inputs:
            cells.append(("replay %s base" % inp, cv, True))
        elif prof == "tiny":
            cells.append(("replay %s tiny" % inp, cv, False))
    # ---- logging
    for g in groups:
        if g["kind"] != "logging":
            continue
        cmp = cmps[g["id"]]
        labels = dict(g["runs"])
        cell = {"group": g["id"], "compare_json_present": cmp is not None, "runs": {}}
        for lab, r in g["runs"]:
            cell["runs"][lab] = {"run_dir": r["run_dir"], "status": r["status"], "meta": read_json(os.path.join(r["run_dir"], "run_meta.json")), "monitor": summarize_monitor(read_json(os.path.join(r["run_dir"], "monitor.json"))),
                                 "param_check": parse_param_check(r["run_dir"])}
        if cmp is not None and "tt1" in labels and "trt1" in labels:
            tt_run, trt_run = cmp["runs"].get("tt1"), cmp["runs"].get("trt1")
            cross, noise = find_pair(cmp, "tt1", "trt1"), find_pair(cmp, "trt2", "trt1")
            meta = cell["runs"]["tt1"]["meta"] or {}
            cell["a"] = eval_a(tt_run, trt_run, cross, meta.get("launch_log_counts"), logging=True)
            cell["b"] = eval_b(cross, tt_run, trt_run)
            cell["c"] = eval_c(cross, noise)
            cell["d"] = gpu_hidden(labels["tt1"]["run_dir"], "lg")
            cell["pairs"] = {p: {"summary": find_pair(cmp, p.split(":")[0], p.split(":")[1])} for p in g["pairs"] if find_pair(cmp, p.split(":")[0], p.split(":")[1])}
            cell["verdict"] = {k: cell[k]["verdict"] for k in ("a", "b", "c", "d")}
            if g["profile"] == "base":
                cells.append(("integrated logging simulator base", verdict_of_cell(cell), True))
        elif g["profile"] == "base":
            cells.append(("integrated logging simulator base", "INCOMPLETE" if ("tt1" not in labels or "trt1" not in labels) else "UNDETERMINED", True))
        rep["logging"][g["id"]] = cell
    # ---- tiny against base
    for g in groups:
        if g["kind"] != "tinybase":
            continue
        cmp = cmps[g["id"]]
        row = {"input": g["input"]}
        if cmp:
            for p in g["pairs"]:
                b, a, _ = p.split(":")
                c = find_pair(cmp, b, a)
                if c:
                    row[p] = {"match_ge0.5_0.5m": band_rates(c)[:2], "all_0.5m": [c["match_by_distance_m"]["0.5"]["all"]["recall"], c["match_by_distance_m"]["0.5"]["all"]["precision"]], "n_a": c["objects"]["a_total"], "n_b": c["objects"]["b_total"],
                              "class_agreement": c["class_agreement_at_primary_dist"]["agreement"]}
            row["timing"] = {lab: {k: series_stat(cmp["runs"].get(lab), k) for k in ("processing_time_ms", "tt/roundtrip_ms", "tt/server_total_ms")} for lab in ("tt_base", "tt_tiny") if cmp["runs"].get(lab)}
        rep["tinybase"][g["id"]] = row
    # ---- probes
    for r in final_runs(manifest).values():
        if r.get("kind") == "pr" and r.get("run_dir"):
            pr = read_json(os.path.join(r["run_dir"], "probe.json"))
            rep["probes"][r["id"]] = None if pr is None else {k: pr.get(k) for k in ("profile", "url", "ok", "requests", "frames_skipped_no_tf", "first_request", "after_first", "n_rtt_over_100ms", "n_rtt_over_150ms", "densify_modes", "errors")}
    # ---- deadline rule (not gated)
    tt_rtt, timeout_ms = [], CRIT["deadline_default_ms"]
    for gid, cell in rep["replay"].items():
        if cell.get("param_check_tt") and cell["param_check_tt"].get("timeout_ms"):
            timeout_ms = cell["param_check_tt"]["timeout_ms"]
        for lab in ("tt1", "tt2"):
            s = ((cell.get("timing") or {}).get(lab) or {}).get("tt/roundtrip_ms")
            if s and s.get("n") and gid.endswith("_base"):
                tt_rtt.append(("%s %s" % (gid, lab), s))
    rep["deadline"] = deadline_rule(tt_rtt, [(k, v) for k, v in rep["probes"].items() if v and v.get("profile") == "base"], timeout_ms)
    # ---- completeness: what was planned and has no result
    planned = []
    for prof in profiles:
        for inp in (inputs if prof == "base" else tiny_inputs):
            for b in backends:
                for r in range(1, (st.get("trt_repeats", 2) if b == "tensorrt" else st.get("tt_repeats", 1)) + 1):
                    planned.append(("rp", inp, b, prof, r))
    for prof in logging_profiles:
        for b in backends:
            for r in range(1, (st.get("trt_repeats", 2) if b == "tensorrt" else st.get("tt_repeats", 1)) + 1):
                planned.append(("lg", None, b, prof, r))
    for k in planned:
        rec = idx.get(k)
        if rec is None or rec.get("status") not in ("ok", "bad_result"):
            rep["not_run"].append({"id": "%s:%s:%s:%s:r%s" % (k[0], k[1] or "-", k[2], k[3], k[4]), "state": "no result" if rec is None else "%s (%s)" % (rec.get("status"), (rec.get("reason") or "")[:100])})
    bad = [r for r in final_runs(manifest).values() if r.get("status") == "bad_result"]
    rep["bad_results"] = [{"id": r["id"], "reason": r.get("reason")} for r in bad]
    # ---- TT runs that ended in a bad RESULT (the node died / never came up / runs the wrong backend, the run timed out, nothing was published, the player failed, the
    # integrated run was unhealthy): phase3_matrix.sh records them as results and never retries them; the cell is a FAIL whatever the other criteria say (and criterion (d)
    # is still evaluated from the files the failed run left, so a TT node that died with a CUDA error is visible)
    rep["tt_run_failures"] = []
    for r in sorted(final_runs(manifest).values(), key=lambda r: r["id"]):
        if r.get("backend") != "tt" or r.get("status") != "bad_result" or r.get("kind") not in ("rp", "lg"):
            continue
        name = ("replay %s %s" % (r.get("input"), r.get("profile"))) if r["kind"] == "rp" else ("integrated logging simulator %s" % r.get("profile"))
        d = gpu_hidden(r["run_dir"], r["kind"]) if r.get("run_dir") and os.path.isdir(r["run_dir"]) else {"verdict": "UNDETERMINED", "notes": ["no run directory"]}
        rep["tt_run_failures"].append({"id": r["id"], "cell": name, "reason": r.get("reason"), "exit_code": r.get("exit_code"), "d_verdict": d["verdict"], "d_notes": d.get("notes", [])})
        cells = [c for c in cells if c[0] != name] + [(name, "FAIL", r.get("profile") == "base")]
    # ---- exit condition
    required_missing = [c for c in cells if c[2] and c[1] == "INCOMPLETE"]
    need_cells = []
    for inp in inputs:
        if "base" in profiles and "tt" in backends and "tensorrt" in backends:
            need_cells.append("replay %s base" % inp)
    if logging_profiles and "base" in logging_profiles and "tt" in backends and "tensorrt" in backends:
        need_cells.append("integrated logging simulator base")
    have = {c[0]: c[1] for c in cells}
    final_cells = []
    for name in need_cells:
        v = have.get(name)
        final_cells.append((name, v if v else "INCOMPLETE"))
    vs = [v for _, v in final_cells]
    ec = "FAIL" if "FAIL" in vs else "INCOMPLETE" if ("INCOMPLETE" in vs or not vs) else "UNDETERMINED" if "UNDETERMINED" in vs else "PASS"
    rep["exit_condition"] = {"verdict": ec, "cells": [{"cell": n, "verdict": v} for n, v in final_cells],
                             "tiny_cells": [{"cell": c[0], "verdict": c[1]} for c in cells if not c[2]], "rule": "profile base, every planned input and the integrated run: a, b, c, d PASS; FAIL > INCOMPLETE > UNDETERMINED > PASS"}
    return rep


def verdict_of_cell(cell):
    vs = [cell["verdict"][k] for k in ("a", "b", "c", "d")]
    return "FAIL" if "FAIL" in vs else "UNDETERMINED" if "UNDETERMINED" in vs else "PASS"


def summarize_monitor(m):
    if not m:
        return None
    out = {"wall_s": m.get("wall_s"), "node_clock_s": m.get("node_clock_s"), "init_gnss": m.get("init_gnss"), "ego": m.get("ego")}
    rs = m.get("rate_stats", {})
    out["rates"] = {t: {"n": s.get("n"), "wall_hz": s.get("wall_hz"), "node_clock_hz": s.get("node_clock_hz"), "period_node_ms_max": s.get("period_node_ms_max")} for t, s in rs.items()
                    if "centerpoint" in t or "tracking" in t or t.endswith("/concatenated/pointcloud") or t.endswith("/objects")}
    os_ = m.get("object_stats", {})
    out["objects"] = {t: {k: s.get(k) for k in ("n", "non_empty_frac", "mean", "median", "max")} for t, s in os_.items() if "centerpoint" in t or "tracking" in t}
    out["timing"] = {t: {k: s.get(k) for k in ("n", "median", "p95", "max")} for t, s in m.get("timing_stats", {}).items() if "lidar_centerpoint" in t}
    return out


# ================================================================================================================ markdown
def crit_block(cell):
    L = []
    a, b, c = cell["a"], cell["b"], cell["c"]
    L.append("- **(a) output rate: %s**" % a["verdict"])
    if "a1_period_p99_ok" in a:
        L += ["  - a1 period p50/p95/p99/max ms %s, p99 <= %g: %s; gaps over 120 / 150 ms: %s / %s" % ("/".join(fnum(x, 1) for x in a["period_ms_p50_p95_p99_max"]), a["a1_limit_ms"], fnum(a["a1_period_p99_ok"]), a["gaps_over_120ms"], a["gaps_over_150ms"]),
              "  - a2 client timeouts / failures / transitions to Down / probation failures in the log, and ERROR /diagnostics messages (TT %s, TensorRT %s): %s -> %s" % (
                    fnum(a.get("diag_errors_tt")), fnum(a.get("diag_errors_trt")), a["log_counts"], fnum(a["a2_no_timeouts"])),
              "  - a3 TensorRT frames missing in TT: %s in all, %s from the common start on (TT-only frames %s); TT starts %s frames after TensorRT (<= %d) -> %s" % (
                a["frames_a_only"], a["frames_a_only_from_common_start"], a["frames_b_only"], fnum(a["start_skew_frames"], 1), CRIT["a_start_skew_frames_max"], fnum(a["a3_no_missing_frames"])),
              "  - a4 mean rate TT %s Hz, TensorRT %s Hz -> %s" % (fnum(a["rate_hz_tt"], 3), fnum(a["rate_hz_trt"], 3), fnum(a["a4_rate_ok"]))]
    if a.get("a5_logging_rate_ok") is not None:
        L.append("  - a5 integrated run: detection-list mean rate %s Hz >= %g -> %s" % (fnum(a["rate_hz_tt"], 3), CRIT["a_logging_rate_hz_min"], fnum(a["a5_logging_rate_ok"])))
    L.append("- **(b) format identity: %s**" % b["verdict"])
    if b.get("differences"):
        L += ["  - format differences: " + "; ".join(b["differences"][:5])]
    if "debug_topics_superset" in b:
        L += ["  - debug topics TensorRT %s, TT %s, superset: %s" % (b["trt_debug_topics"], b["tt_debug_topics"], fnum(b["debug_topics_superset"]))]
    L.append("- **(c) object agreement: %s**" % c["verdict"])
    if "c1_recall_ok" in c:
        L += ["  - c1 recall %s (>= %g): %s; c2 precision %s (>= %g): %s; c3 score error p95 %s (<= %g): %s; c4 TensorRT noise floor recall %s precision %s, margin %g: %s" % (
            fnum(c["recall"], 4), CRIT["c_recall_min"], fnum(c["c1_recall_ok"]), fnum(c["precision"], 4), CRIT["c_precision_min"], fnum(c["c2_precision_ok"]), fnum(c["score_err_p95"], 4),
            CRIT["c_score_err_p95_max"], fnum(c["c3_score_ok"]), fnum(c["noise_recall"], 4), fnum(c["noise_precision"], 4), CRIT["c_noise_margin"], fnum(c["c4_not_worse_than_noise"])),
              "  - ge0.5 objects: %s in TensorRT, %s in TT" % (c.get("n_trt_objects_ge0.5"), c.get("n_tt_objects_ge0.5"))]
        for n in c.get("notes", []):
            L.append("  - NOTE: " + n)
    if cell.get("c_second_view_vs_trt2"):
        c2 = cell["c_second_view_vs_trt2"]
        L.append("  - second view (TT against TensorRT run r2): recall %s precision %s -> %s" % (fnum(c2["recall"], 4), fnum(c2["precision"], 4), c2["verdict"]))
    L.append("- **(d) GPU hidden: %s**" % cell["d"]["verdict"])
    for n in cell["d"].get("notes", []):
        L.append("  - " + n)
    return L


def md_report(rep):
    L = ["# Phase 3: CenterPoint, TT versus TensorRT (session %s)" % rep["session"], "",
         "Generated %s from the raw artifacts of the session directory (`manifest.json`, the run directories, `compare/<group>/compare.json`). The criteria below are PRE-REGISTERED "
         "(chosen by us before any data existed, see the header of `phase3_report.py`); the verdicts apply them literally." % rep["generated_utc"], ""]
    ec = rep["exit_condition"]
    L += ["## Exit condition for the CenterPoint module: **%s**" % ec["verdict"], "", ec["rule"] + ("" if ec["cells"] else ". NO cell could be formed: the session has no base profile, or lacks one of the two backends (tensorrt and tt) in its settings"), "",
          table(["cell", "verdict"], [[c["cell"], c["verdict"]] for c in ec["cells"]] + [["(tiny, not gated) " + c["cell"], c["verdict"]] for c in ec["tiny_cells"]]), ""]
    # verdict matrix
    rows = []
    for gid, cell in sorted(rep["replay"].items()):
        v = cell.get("verdict")
        if v:
            rows.append([gid, v["a"], v["b"], v["c"], v["d"]])
        else:
            rows.append([gid, "-", "-", "-", "-"])
    for gid, cell in sorted(rep["logging"].items()):
        v = cell.get("verdict")
        rows.append([gid + " (integrated)", *(v[k] for k in ("a", "b", "c", "d"))] if v else [gid + " (integrated)", "-", "-", "-", "-"])
    L += ["## Criteria per input and profile", "", table(["group", "(a) rate", "(b) format", "(c) objects", "(d) GPU hidden"], rows), ""]
    if rep["not_run"]:
        L += ["### Planned runs without a result", "", table(["run", "state"], [[n["id"], n["state"]] for n in rep["not_run"]]), ""]
    if rep["bad_results"]:
        L += ["### Runs whose result is bad (recorded, not retried)", "", table(["run", "reason"], [[b["id"], b["reason"]] for b in rep["bad_results"]]), ""]
    if rep.get("tt_run_failures"):
        L += ["### TT runs that failed (a FAIL cell whatever the other criteria say)", "",
              table(["run", "cell", "exit", "reason", "(d) GPU hidden from the files it left"], [[f["id"], f["cell"], f["exit_code"], (f["reason"] or "")[:120], "%s: %s" % (f["d_verdict"], "; ".join(f["d_notes"])[:160])]
                                                                                                    for f in rep["tt_run_failures"]]), ""]
    # runs
    L += ["## Runs", "", table(["id", "attempt", "status", "exit", "reason", "load before/after"],
                               [[r["id"], r["attempt"], r["status"], r["exit_code"], (r["reason"] or "")[:70], "%s / %s" % (fnum(r.get("load1_before"), 2), fnum(r.get("load1_after"), 2))] for r in rep["runs"]]), ""]
    if rep["retried_ids"]:
        L += ["Runs with more than one attempt (infrastructure retry, recorded): %s." % ", ".join(rep["retried_ids"]), ""]
    if rep.get("logging_restarts"):
        L += ["Integrated runs in which run_logging_p3.sh restarted its stack (infrastructure only): " + "; ".join("%s: %d attempts (%s)" % (x["id"], x["attempts"], " | ".join(x["retry_reasons"])) for x in rep["logging_restarts"]) + ".", ""]
    if rep["server_sessions"]:
        L += ["### Chip windows (server sessions)", "", table(["profile", "mode", "start", "boot s", "held s", "stop rc", "stop reason"], [[s["profile"], s.get("mode"), fnum(s.get("start_utc")), fnum(s.get("boot_s"), 1), fnum(s.get("held_s"), 1),
                                                                                                                                      fnum(s.get("stop_rc")), fnum(s.get("stop_reason"))] for s in rep["server_sessions"]]), ""]
    if rep["actions"]:
        L += ["### Actions taken by the orchestrator on request", ""] + ["- " + a for a in rep["actions"]] + [""]
    if rep["deviations"]:
        L += ["### Deviations (recorded)", ""] + ["- " + d for d in rep["deviations"]] + [""]
    # replay detail
    L += ["## Standalone replays: TT against TensorRT", ""]
    for gid, cell in sorted(rep["replay"].items()):
        L += ["### %s" % gid, ""]
        if not cell.get("pairs"):
            L += [cell.get("missing", "no pairs"), ""]
            continue
        rows = []
        for p, v in cell["pairs"].items():
            c = v["summary"]
            r5, p5 = v["match_ge0.5_0.5m"]
            ra, pa = v["all_0.5m"]
            sc = (c.get("errors_matched_pairs_ge0.5", {}).get("score") or {})
            cb = (c.get("errors_matched_pairs_ge0.5", {}).get("center_bev_m") or {})
            rows.append([v["kind"].upper(), c["name"], c["frames"]["paired"], "%d / %d" % (c["frames"]["a_only"], c["frames"]["b_only"]), fnum(r5, 4), fnum(p5, 4), fnum(ra, 4), fnum(pa, 4),
                         fnum(v["class_agreement"], 4), "%s / %s / %s" % (fnum(cb.get("p50"), 3), fnum(cb.get("p95"), 3), fnum(cb.get("max"), 3)), "%s / %s" % (fnum(sc.get("p95"), 4), fnum(sc.get("max"), 4)),
                         "identical" if v["format_strict_identical"] else "NOT identical" if v["format_strict_identical"] is False else "no data"])
        L += [table(["kind", "pair", "frames paired", "A-only / B-only", "recall ge0.5 @0.5m", "precision ge0.5 @0.5m", "recall all @0.5m", "precision all @0.5m", "class agreement",
                     "centre err ge0.5 p50/p95/max m", "score err p95/max", "format"], rows), ""]
        L += crit_block(cell)
        if cell.get("server_counts_tt"):
            L.append("  - server access log of the TT run: %s" % cell["server_counts_tt"])
        L.append("")
        trows = []
        for lab, t in (cell.get("timing") or {}).items():
            def cellv(k, nd=2):
                s = t.get(k)
                return "-" if not s else "%s / %s / %s / %s" % (fnum(s.get("p50"), nd), fnum(s.get("p95"), nd), fnum(s.get("p99"), nd), fnum(s.get("max"), nd))
            trows.append([lab, cellv("processing_time_ms"), cellv("tt/roundtrip_ms"), cellv("tt/server_total_ms"), cellv("tt/request_bytes", 0), cellv("tt/num_points", 0)])
        if trows:
            L += [table(["run", "node processing_time_ms p50/p95/p99/max", "tt/roundtrip_ms", "tt/server_total_ms", "tt/request_bytes", "tt/num_points"], trows), ""]
    # server-side breakdown
    L += ["## Server-side timing breakdown (cp_server_probe.py: real clouds and poses of each input, stream-mode request, 10 Hz pacing, reply timing_ms)", ""]
    prow = []
    for pid, pr in sorted(rep["probes"].items()):
        if not pr:
            prow.append([pid, "no probe.json", "", "", "", "", "", ""])
            continue
        af = pr.get("after_first") or {}
        stg = af.get("server_timing_ms") or {}

        def sv(k):
            s = stg.get(k)
            return "-" if not s or not s.get("n") else "%s / %s" % (fnum(s.get("p50"), 1), fnum(s.get("p99"), 1))
        fr = pr.get("first_request") or {}
        prow.append([pid, "%s of %s" % (pr.get("ok"), pr.get("requests")), "%s (total %s)" % (fnum(fr.get("rtt_ms"), 1), fnum((fr.get("timing_ms") or {}).get("total"), 1)),
                     "%s / %s / %s" % tuple(fnum((af.get("rtt_ms") or {}).get(k), 1) for k in ("p50", "p99", "max")), sv("total"), "%s; %s; %s; %s" % (sv("decode"), sv("preprocess"), sv("device"), sv("postprocess")),
                     "%s" % fnum((af.get("request_bytes") or {}).get("p50"), 0), "%s" % fnum((af.get("points_sent") or {}).get("p50"), 0)])
    if prow:
        L += [table(["probe", "ok", "first request rtt ms (server total)", "rtt p50/p99/max ms", "server total p50/p99", "decode; preprocess; device; postprocess (p50/p99 ms)", "request bytes p50", "points p50"], prow), ""]
    else:
        L += ["No probe data in this session (the node publishes only tt/server_total_ms; the stage breakdown needs the probe).", ""]
    dl = rep["deadline"]
    L += ["### Deadline rule (reported, not gated): %s" % dl["verdict"], "", "tt.request_timeout_ms %s ms. %s" % (dl["timeout_ms"], dl.get("rule", "")), ""]
    if dl["rows"]:
        L += [table(["source", "n", "rtt p50", "rtt p99", "rtt max"], [[r["source"], r["n"], fnum(r["p50"], 1), fnum(r["p99"], 1), fnum(r["max"], 1)] for r in dl["rows"]]), ""]
    # tiny
    if rep["tinybase"]:
        L += ["## Base versus tiny (reported, not gated)", ""]
        rows = []
        for gid, row in sorted(rep["tinybase"].items()):
            for p, v in row.items():
                if p in ("input", "timing"):
                    continue
                rows.append([row["input"], p, fnum(v["match_ge0.5_0.5m"][0], 4), fnum(v["match_ge0.5_0.5m"][1], 4), fnum(v["all_0.5m"][0], 4), fnum(v["all_0.5m"][1], 4), "%s / %s" % (v["n_a"], v["n_b"]), fnum(v["class_agreement"], 4)])
            for lab, t in (row.get("timing") or {}).items():
                def cv(k):
                    s = t.get(k)
                    return "-" if not s else "%s / %s" % (fnum(s.get("p50"), 1), fnum(s.get("p99"), 1))
                rows.append([row["input"], "latency " + lab, "processing " + cv("processing_time_ms"), "rtt " + cv("tt/roundtrip_ms"), "server total " + cv("tt/server_total_ms"), "", "", ""])
        L += [table(["input", "pair / run", "recall ge0.5 @0.5m", "precision ge0.5", "recall all", "precision all", "objects A / B", "class agreement"], rows), ""]
    # logging
    if rep["logging"]:
        L += ["## Integrated logging-simulator runs (sample bag, hybrid: only the CenterPoint backend differs)", ""]
        for gid, cell in sorted(rep["logging"].items()):
            L += ["### %s" % gid, ""]
            rows = []
            for lab, r in cell["runs"].items():
                m, meta = r.get("monitor") or {}, r.get("meta") or {}
                cp = [v for t, v in (m.get("rates") or {}).items() if "detection/centerpoint/objects" in t]
                tr = [v for t, v in (m.get("rates") or {}).items() if "tracking/objects" in t]
                tm = [v for t, v in (m.get("timing") or {}).items() if t.endswith("processing_time_ms")]
                ob = [v for t, v in (m.get("objects") or {}).items() if "detection/centerpoint/objects" in t]
                rows.append([lab, r["status"], meta.get("attempts"), "yes" if meta.get("healthy") else "NO", fnum(cp[0]["node_clock_hz"], 3) if cp else "-", fnum(tr[0]["node_clock_hz"], 3) if tr else "-",
                             "%s / %s" % (fnum(ob[0]["mean"], 1), fnum(ob[0]["non_empty_frac"], 2)) if ob else "-", "%s / %s" % (fnum(tm[0]["median"], 1), fnum(tm[0]["p95"], 1)) if tm else "-",
                             json.dumps({k: v for k, v in (meta.get("launch_log_counts") or {}).items() if v}) if meta else "-"])
            L += [table(["run", "status", "attempts", "healthy", "detection Hz (bag clock)", "tracking Hz", "objects/list mean / non-empty", "node processing_time_ms median / p95", "launch log counts (non-zero)"], rows), ""]
            if cell.get("verdict"):
                L += crit_block(cell)
                L.append("")
    L += ["## Not shown by these data", "",
          "- One machine, one window; repeats are 2 (TensorRT) and 1 (TT) per input: observations, not distributions. No confidence interval is claimed.",
          "- The TensorRT noise floor rests on ONE repeat pair per input and profile; the TT repeat (if present) is the TT backend's own determinism check.",
          "- Accuracy against PandaSet labels is not measured (the PandaSet bags are inputs for the TT-versus-TensorRT comparison only).", ""]
    return "\n".join(L) + "\n"


# ================================================================================================================ self-test
def selftest():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import copy
    import random
    import shutil
    import compare_detections as cd
    fails = []

    def check(name, cond, detail=""):
        if not cond:
            fails.append("%s %s" % (name, detail))
        print("%s %s %s" % ("ok  " if cond else "FAIL", name, detail))
    check("verdict_of", verdict_of([True, True]) == "PASS" and verdict_of([True, False]) == "FAIL" and verdict_of([True, None]) == "UNDETERMINED" and verdict_of([]) == "UNDETERMINED")

    def make_frames(seed, n=40, t0=1_600_000_000_000_000_000):
        rng = random.Random(seed)
        out = []
        for k in range(n):
            objs = [cd.Obj(score=0.36 + 0.6 * (j / 11.0), label=(1, 1, 2, 3, 6, 7)[j % 6], x=rng.uniform(-70, 70), y=rng.uniform(-70, 70), z=-1 + rng.random() * .5, yaw=rng.uniform(-4, 4),
                           length=4.5, width=1.9, height=1.6, orient_av=1 if (1, 1, 2, 3, 6, 7)[j % 6] in (1, 2, 3, 4) else 0) for j in range(12)]
            out.append((t0 + k * 100_000_000, objs))
        return out
    base_frames = make_frames(3)

    def mkrun(label, jitter, sigma, seed, drop_below=None, period_ms=100.0, drop_frames=(), twist=False, extra_series=None, diag_errors=0, no_diag=False):
        r = random.Random(seed)
        frames = []
        for i, (stamp, objs) in enumerate(base_frames):
            if i in drop_frames:
                continue
            o2 = []
            for o in objs:
                if drop_below is not None and o.score < drop_below and r.random() < .5:
                    continue
                p = copy.copy(o)
                p.x += r.gauss(0, sigma)
                p.y += r.gauss(0, sigma)
                p.score = min(1.0, max(.01, o.score + r.gauss(0, .004)))
                if twist:
                    p.has_twist, p.lin = True, (1.0, 0, 0)
                o2.append(p)
            frames.append(cd.Frame(stamp, int(1_800_000_000_000_000_000 + i * period_ms * 1e6 + r.uniform(-jitter, jitter) * 1e6), "base_link", o2))
        run = cd._run(label, frames)
        if not no_diag:      # the node's /diagnostics status per cycle: OK, and diag_errors ERROR messages (a failed request sets ERROR)
            run.diag = [(0, "lidar_centerpoint: centerpoint_trt", "OK")] * len(frames) + [(2, "lidar_centerpoint: centerpoint_trt", "tt: no reply within 150 ms")] * diag_errors
        for k in ("processing_time_ms", "cyclic_time_ms", "pipeline_latency_ms"):
            run.series[k] = [30.0 + r.random() for _ in frames]
        for k, v in (extra_series or {}).items():
            run.series[k] = [v + r.random() for _ in frames]
        return run

    def build_session(root, variant="pass"):
        sd = os.path.join(root, "session_" + variant)
        os.makedirs(sd)
        runs, ctr = [], 0

        def add(kind, inp, backend, prof, rep, status="ok"):
            nonlocal ctr
            ctr += 1
            rid = {"rp": "rp:%s:%s:%s:r%d" % (inp, backend, prof, rep), "lg": "lg:%s:%s:r%d" % (backend, prof, rep)}[kind]
            rd = os.path.join(sd, "replay" if kind == "rp" else "logging", rid.replace(":", "_"))
            os.makedirs(rd)
            gpu = "gpu: none (container started with --no-gpu; the host GPU is not used)\n" if backend == "tt" else "gpu: NVIDIA GeForce RTX 5090, 580, 12.0, 32607 MiB\n"
            open(os.path.join(rd, "provenance.txt"), "w").write(gpu + "CUDA_VISIBLE_DEVICES in container: [%s]\nnvidia device nodes in container: [%s]\n" % (("" if backend == "tt" else "unset"), ("" if backend == "tt" else "/dev/nvidia0")) +
                                                                "  files changed or new below perception/autoware_lidar_centerpoint: 6\n  sha256 of 'git diff HEAD' for the package: " + "a" * 64 + "\n  installed node and library sha256 (what actually runs):\n    " + "b" * 64 + "  lib/x/node\nscripts tree sha256 (x): " + "c" * 64 + "\n")
            if kind == "rp":
                json.dump({"backend": backend, "profile": prof, "clouds_in": 40, "detection_lists_out": 40, "play_exit_code": 0, "node_log_counts": {"cuda_error": 0, "no_reply": 0, "inference_failed": 0, "up_to_down": 0, "to_down": 0, "probation_failed": 0, "timeout_lines": 0, "error": 0}},
                          open(os.path.join(rd, "replay_meta.json"), "w"))
                open(os.path.join(rd, "param_check.txt"), "w").write("effective node backend: %r, tt.server_url: 'x', tt.request_timeout_ms: 150 -> as requested (%s)\nno reference given: ...\n" % (backend, backend))
                res = "replay_meta.json"
            else:
                json.dump({"kind": "logging_p3", "backend": backend, "profile": prof, "attempts": 1, "healthy": True, "launch_log_counts": {"cuda_error": 0, "failed_to_load_node": 0, "no_reply": 0, "inference_failed": 0, "up_to_down": 0, "to_down": 0, "probation_failed": 0}, "retry_reasons": []},
                          open(os.path.join(rd, "run_meta.json"), "w"))
                json.dump({"wall_s": 59, "node_clock_s": 59, "init_gnss": {"success": True}, "rate_stats": {"/perception/object_recognition/detection/centerpoint/objects": {"n": 290, "wall_hz": 9.8, "node_clock_hz": 9.9, "period_node_ms_max": 130}},
                           "object_stats": {"/perception/object_recognition/detection/centerpoint/objects": {"n": 290, "non_empty": 290, "non_empty_frac": 1.0, "mean": 11.5, "median": 11, "max": 20}},
                           "timing_stats": {"/perception/object_recognition/detection/centerpoint/lidar_centerpoint/debug/processing_time_ms": {"n": 290, "median": 80.0, "p95": 90.0, "max": 100.0}}}, open(os.path.join(rd, "monitor.json"), "w"))
                res = "run_meta.json"
            if backend == "tt":
                open(os.path.join(rd, "gpu_apps_host.txt"), "w").write("1795267436 apps: 4242,python,100 MiB; | container_pids: 111 222\n1795267439 apps: none | container_pids: 111 222 333\n")
                open(os.path.join(rd, "server_log_delta.txt"), "w").write('2026-11-21T13:00:00.1Z INFO: 1.2.3.4 - "POST /predict HTTP/1.1" 200\n' * 5)
            runs.append({"id": rid, "attempt": 1, "kind": kind, "input": inp if inp else "-", "backend": backend, "profile": prof, "repeat": rep, "status": status, "exit_code": 0, "run_dir": rd, "result_file": os.path.join(rd, res),
                         "reason": "", "label": "x", "load1_before": 1.0, "load1_after": 1.2})
            return rd
        for inp in ("in_a", "in_b"):
            for b, reps in (("tensorrt", 2), ("tt", 1)):
                for r in range(1, reps + 1):
                    add("rp", inp, b, "base", r)
        for b, reps in (("tensorrt", 2), ("tt", 1)):
            for r in range(1, reps + 1):
                add("lg", None, b, "base", r)
        json.dump({"schema": 1, "session": "selftest_" + variant, "runs": runs, "deviations": ["a deviation"], "actions": [], "server_sessions": [{"profile": "base", "mode": "fake", "boot_s": 12.0, "held_s": 100.0, "stop_rc": 0}],
                   "settings": {"backends": "tensorrt tt", "profiles": "base", "inputs": "in_a in_b", "tiny_inputs": "in_a", "logging_profiles": "base", "trt_repeats": 2, "tt_repeats": 1}}, open(os.path.join(sd, "manifest.json"), "w"))
        return sd, runs

    def write_compares(sd, tt_kw=None, trt2_kw=None, no_noise=False):
        cfg = {"dists": cd.DEFAULT_DISTS, "ious": cd.DEFAULT_IOUS, "primary_dist": 0.5, "primary_iou": 0.5, "topic": cd.DEF_TOPIC}
        for gid in ("replay_in_a_base", "replay_in_b_base", "logging_base"):
            tt_kw_ = dict(jitter=3, sigma=0.03, seed=12, drop_below=0.38, extra_series={"tt/roundtrip_ms": 60.0, "tt/server_total_ms": 45.0, "tt/request_bytes": 3e6, "tt/num_points": 1.5e5})
            tt_kw_.update(tt_kw or {})
            trt2_kw_ = dict(jitter=3, sigma=0.02, seed=11, drop_below=0.40)
            trt2_kw_.update(trt2_kw or {})
            runs = {"trt1": mkrun("trt1", 3, 0.0, 10), "trt2": mkrun("trt2", **trt2_kw_), "tt1": mkrun("tt1", **tt_kw_)}
            kinds = {("tt1", "trt1"): "cross", ("tt1", "trt2"): "cross", ("trt2", "trt1"): "noise"}
            pairs = [("tt1", "trt1"), ("tt1", "trt2")] + ([] if no_noise else [("trt2", "trt1")])
            cfg2 = dict(cfg, kinds=kinds)
            res, _ = cd.compare_runs(runs, pairs, cfg2)
            os.makedirs(os.path.join(sd, "compare", gid))
            json.dump(res, open(os.path.join(sd, "compare", gid, "compare.json"), "w"))
    with tempfile.TemporaryDirectory() as root:
        # ---- all good
        sd, _ = build_session(root, "pass")
        write_compares(sd)
        rep = build_report(sd)
        ec = rep["exit_condition"]
        check("PASS session: every cell PASS", ec["verdict"] == "PASS", json.dumps(ec["cells"]))
        a = rep["replay"]["replay_in_a_base"]
        check("a: p99 from the receive times and the rate", a["a"]["verdict"] == "PASS" and a["a"]["rate_hz_tt"] > 9.5, json.dumps({k: a["a"][k] for k in ("a1_period_p99_ok", "a2_no_timeouts", "a3_no_missing_frames", "a4_rate_ok", "rate_hz_tt")}))
        check("c: recall and precision of the ge0.5 band are 1.0 and noise floor is read", a["c"]["verdict"] == "PASS" and a["c"]["recall"] == 1.0 and a["c"]["noise_recall"] == 1.0, json.dumps(a["c"], default=str)[:300])
        check("d: GPU hidden PASS with the host sampler (pid 4242 is not the container's)", a["d"]["verdict"] == "PASS", str(a["d"]["notes"]))
        check("logging cell is judged too (rate >= 9.5 Hz)", rep["logging"]["logging_base"]["verdict"]["a"] == "PASS", str(rep["logging"]["logging_base"].get("a")))
        md = md_report(rep)
        check("markdown renders", "Exit condition" in md and "replay_in_a_base" in md and "Chip windows" in md)
        json.dump(rep, open(os.path.join(sd, "report.json"), "w"), default=str)
        if os.environ.get("P3_SELFTEST_KEEP"):      # keep the synthetic session and its report.md to look at (the numbers are synthetic)
            open(os.path.join(sd, "report.md"), "w").write(md)
            shutil.copytree(sd, os.path.join(os.environ["P3_SELFTEST_KEEP"], "synthetic_session"))
        # ---- (a) a slow TT run
        sd2, _ = build_session(root, "slow")
        write_compares(sd2, tt_kw=dict(period_ms=140.0, jitter=40))
        r2 = build_report(sd2)
        check("a FAIL: a TT output at 140 ms period misses the p99 and the rate criteria", r2["replay"]["replay_in_a_base"]["a"]["verdict"] == "FAIL" and r2["exit_condition"]["verdict"] == "FAIL")
        # ---- (a3) a missing frame
        sd3, _ = build_session(root, "missing")
        write_compares(sd3, tt_kw=dict(drop_frames=(7,)))
        r3 = build_report(sd3)
        check("a3 FAIL: one TensorRT frame missing in TT", r3["replay"]["replay_in_a_base"]["a"]["a3_no_missing_frames"] is False)
        # ---- (a3) start-up: a TT run that starts 8 frames late fails, one that starts 3 frames late does not
        sd3b, _ = build_session(root, "late")
        write_compares(sd3b, tt_kw=dict(drop_frames=(0, 1, 2, 3, 4, 5, 6, 7)))
        r3b = build_report(sd3b)
        check("a3 FAIL: TT starts 8 frames after TensorRT (limit 5)", r3b["replay"]["replay_in_a_base"]["a"]["a3_no_missing_frames"] is False and r3b["replay"]["replay_in_a_base"]["a"]["start_skew_frames"] == 8.0)
        sd3c, _ = build_session(root, "late3")
        write_compares(sd3c, tt_kw=dict(drop_frames=(0, 1, 2)))
        r3c = build_report(sd3c)
        check("a3 PASS: TT starts 3 frames after TensorRT, nothing missing from the common start on", r3c["replay"]["replay_in_a_base"]["a"]["a3_no_missing_frames"] is True)
        # ---- (a2) timeout lines
        sd4, runs4 = build_session(root, "timeouts")
        write_compares(sd4)
        for r in runs4:
            if r["backend"] == "tt" and r["kind"] == "rp":
                m = json.load(open(os.path.join(r["run_dir"], "replay_meta.json")))
                m["node_log_counts"]["no_reply"] = 2
                json.dump(m, open(os.path.join(r["run_dir"], "replay_meta.json"), "w"))
        r4 = build_report(sd4)
        check("a2 FAIL: timeout lines in the node log", r4["replay"]["replay_in_a_base"]["a"]["a2_no_timeouts"] is False)
        # ---- (a2) a start-up outage: 'Unknown -> Down' (the pattern the first review found missing) and 'probation request failed' are failures too
        for cname, ckey in (("Unknown -> Down", "to_down"), ("probation request failed", "probation_failed")):
            sdx, runsx = build_session(root, "a2_" + ckey)
            write_compares(sdx)
            for r in runsx:
                if r["backend"] == "tt" and r["kind"] == "rp":
                    m = json.load(open(os.path.join(r["run_dir"], "replay_meta.json")))
                    m["node_log_counts"][ckey] = 1               # NOT up_to_down: the old literal 'Up -> Down' count stays 0
                    json.dump(m, open(os.path.join(r["run_dir"], "replay_meta.json"), "w"))
            rx = build_report(sdx)
            check("a2 FAIL: %s in the node log (up_to_down stays 0)" % cname, rx["replay"]["replay_in_a_base"]["a"]["a2_no_timeouts"] is False and rx["exit_condition"]["verdict"] == "FAIL")
        # old session data (no to_down / probation_failed keys, only up_to_down) still count
        sdo, runso = build_session(root, "a2_old")
        write_compares(sdo)
        for r in runso:
            if r["backend"] == "tt" and r["kind"] == "rp":
                m = json.load(open(os.path.join(r["run_dir"], "replay_meta.json")))
                for k in ("to_down", "probation_failed"):
                    m["node_log_counts"].pop(k)
                m["node_log_counts"]["up_to_down"] = 1
                json.dump(m, open(os.path.join(r["run_dir"], "replay_meta.json"), "w"))
        check("a2 FAIL: an old meta file with only up_to_down = 1", build_report(sdo)["replay"]["replay_in_a_base"]["a"]["a2_no_timeouts"] is False)
        # ERROR-level /diagnostics of the TT run: isolated failures log nothing but set an ERROR diagnostic
        sdd, _ = build_session(root, "a2_diag")
        write_compares(sdd, tt_kw=dict(diag_errors=2))
        rd_ = build_report(sdd)["replay"]["replay_in_a_base"]["a"]
        check("a2 FAIL: two ERROR /diagnostics messages in the TT run, no log line", rd_["a2_no_timeouts"] is False and rd_["diag_errors_tt"] == 2 and rd_["diag_errors_trt"] == 0, json.dumps(rd_["log_counts"]))
        # no recorded diagnostics at all = no evidence: UNDETERMINED, not PASS
        sdn, _ = build_session(root, "a2_nodiag")
        write_compares(sdn, tt_kw=dict(no_diag=True))
        rn_ = build_report(sdn)
        check("a2 UNDETERMINED: the TT run has no /diagnostics recorded", rn_["replay"]["replay_in_a_base"]["a"]["a2_no_timeouts"] is None and rn_["replay"]["replay_in_a_base"]["a"]["verdict"] == "UNDETERMINED"
              and rn_["exit_condition"]["verdict"] in ("UNDETERMINED", "FAIL"), rn_["replay"]["replay_in_a_base"]["a"]["verdict"] + " " + rn_["exit_condition"]["verdict"])
        # ---- a TT run that ended in a bad RESULT (the node died with a CUDA error in its constructor, nothing recorded): the cell FAILs, criterion (d) is read from what it left
        sdf, runsf = build_session(root, "ttfail")
        write_compares(sdf)
        m = json.load(open(os.path.join(sdf, "manifest.json")))
        for r in m["runs"]:
            if r["id"] == "rp:in_b:tt:base:r1":
                r["status"] = "bad_result"
                r["exit_code"] = 4
                r["reason"] = "the TT node failed (replay_cp_inside.sh rc 4): the node process died"
                json.dump({"backend": "tt", "profile": "base", "clouds_in": 40, "detection_lists_out": 0, "play_exit_code": None, "failed": {"rc": 4, "reason": "the node process died", "sut": True},
                           "node_log_counts": {"cuda_error": 3, "process_died": 1}}, open(os.path.join(r["run_dir"], "replay_meta.json"), "w"))
        json.dump(m, open(os.path.join(sdf, "manifest.json"), "w"))
        rf = build_report(sdf)
        cellv = {c["cell"]: c["verdict"] for c in rf["exit_condition"]["cells"]}
        check("a TT node that died is a FAIL cell, not INCOMPLETE; the other input still PASSes", cellv.get("replay in_b base") == "FAIL" and cellv.get("replay in_a base") == "PASS" and rf["exit_condition"]["verdict"] == "FAIL", json.dumps(cellv))
        tf_ = (rf.get("tt_run_failures") or [{}])[0]
        check("the failed run's (d) is read from the files it left: CUDA error lines -> FAIL", tf_.get("d_verdict") == "FAIL" and "cuda" in " ".join(tf_.get("d_notes", [])).lower(), json.dumps(tf_)[:300])
        check("markdown lists the failed TT run", "TT runs that failed" in md_report(rf))
        # the same for an integrated run that is unhealthy (a result): FAIL whatever the comparison says
        sdg, runsg = build_session(root, "lgbad")
        write_compares(sdg)
        m = json.load(open(os.path.join(sdg, "manifest.json")))
        for r in m["runs"]:
            if r["id"] == "lg:tt:base:r1":
                r["status"], r["exit_code"], r["reason"] = "bad_result", 1, "unhealthy or detections missing (see verdict.txt)"
        json.dump(m, open(os.path.join(sdg, "manifest.json"), "w"))
        rg = build_report(sdg)
        check("an unhealthy TT integrated run is a FAIL cell", {c["cell"]: c["verdict"] for c in rg["exit_condition"]["cells"]}.get("integrated logging simulator base") == "FAIL" and rg["exit_condition"]["verdict"] == "FAIL")
        # run_logging_p3.sh restarts (infrastructure) are listed in the report
        sdr, runsr = build_session(root, "lgrestart")
        write_compares(sdr)
        for r in runsr:
            if r["id"] == "lg:tt:base:r1":
                mm = json.load(open(os.path.join(r["run_dir"], "run_meta.json")))
                mm["attempts"], mm["retry_reasons"] = 2, ["attempt 1: the top lidar chain was not steady (infrastructure)"]
                json.dump(mm, open(os.path.join(r["run_dir"], "run_meta.json"), "w"))
        rr = build_report(sdr)
        check("a restarted integrated run is flagged with its reason", len(rr["logging_restarts"]) == 1 and "not steady" in rr["logging_restarts"][0]["retry_reasons"][0] and "restarted its stack" in md_report(rr))
        # ---- (b) a populated twist in TT only
        sd5, _ = build_session(root, "format")
        write_compares(sd5, tt_kw=dict(twist=True))
        r5 = build_report(sd5)
        check("b FAIL: twist populated only in the TT run", r5["replay"]["replay_in_a_base"]["b"]["verdict"] == "FAIL" and r5["replay"]["replay_in_a_base"]["b"]["strict_identical"] is False)
        # ---- (c) objects that do not agree: a big position error; with a worse noise floor the same recall is still below the gate
        sd6, _ = build_session(root, "objects")
        write_compares(sd6, tt_kw=dict(sigma=0.5))
        r6 = build_report(sd6)
        c6 = r6["replay"]["replay_in_a_base"]["c"]
        check("c FAIL: 0.5 m sigma of position noise lowers the recall below 0.95", c6["verdict"] == "FAIL" and c6["recall"] < 0.95, "recall %s" % fnum(c6["recall"], 3))
        # ---- (c4) UNDETERMINED without a noise pair
        sd7, _ = build_session(root, "nonoise")
        write_compares(sd7, no_noise=True)
        r7 = build_report(sd7)
        check("c UNDETERMINED without the TensorRT repeat pair", r7["replay"]["replay_in_a_base"]["c"]["verdict"] == "UNDETERMINED" and r7["exit_condition"]["verdict"] in ("UNDETERMINED", "FAIL"),
              r7["replay"]["replay_in_a_base"]["c"]["verdict"] + " " + r7["exit_condition"]["verdict"])
        # ---- (d) a compute app of the container's pid tree
        sd8, runs8 = build_session(root, "gpu")
        write_compares(sd8)
        for r in runs8:
            if r["backend"] == "tt" and r["kind"] == "rp":
                open(os.path.join(r["run_dir"], "gpu_apps_host.txt"), "a").write("1795267442 apps: 222,component_container,900 MiB; | container_pids: 111 222\n")
        r8 = build_report(sd8)
        check("d FAIL: a compute app on the host GPU belongs to the container's pid tree", r8["replay"]["replay_in_a_base"]["d"]["verdict"] == "FAIL")
        # ---- INCOMPLETE: a planned TT run has no result
        sd9, runs9 = build_session(root, "incomplete")
        write_compares(sd9)
        m = json.load(open(os.path.join(sd9, "manifest.json")))
        m["runs"] = [r for r in m["runs"] if not (r["id"].startswith("rp:in_b:tt:"))]
        json.dump(m, open(os.path.join(sd9, "manifest.json"), "w"))
        r9 = build_report(sd9)
        check("INCOMPLETE: no TT replay of in_b", r9["exit_condition"]["verdict"] == "INCOMPLETE" and any("in_b" in n["id"] for n in r9["not_run"]), r9["exit_condition"]["verdict"])
        # ---- final record logic: a later attempt wins over an infrastructure failure
        fr = final_runs({"runs": [{"id": "x", "attempt": 1, "status": "infra_failed"}, {"id": "x", "attempt": 2, "status": "ok"}, {"id": "y", "attempt": 1, "status": "ok"}, {"id": "y", "attempt": 2, "status": "infra_failed"}]})
        check("final_runs keeps the attempt that has a result", fr["x"]["attempt"] == 2 and fr["y"]["attempt"] == 1)
        check("deadline rule", deadline_rule([("a", {"n": 10, "p50": 60, "p99": 90, "max": 95})], [], 150)["verdict"] == "HOLDS" and deadline_rule([("a", {"n": 10, "p50": 60, "p99": 130, "max": 140})], [], 150)["verdict"] == "REOPEN")
    print("selftest: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
    for f in fails:
        print("  FAILED: " + f)
    return 0 if not fails else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir", nargs="?")
    ap.add_argument("--compare", action="store_true", help="run the comparisons first (replay_cp.sh --compare, a --no-gpu container)")
    ap.add_argument("--force-compare", action="store_true")
    ap.add_argument("--compare-name", default="ttaw-p3-compare")
    ap.add_argument("--dry-run", action="store_true", help="with --compare: print the commands only")
    ap.add_argument("--out-md")
    ap.add_argument("--out-json")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.session_dir:
        ap.error("SESSION_DIR is required (or --selftest)")
    sdir = os.path.abspath(a.session_dir)
    if a.compare:
        manifest = read_json(os.path.join(sdir, "manifest.json"))
        if manifest is None:
            print("phase3_report.py: no manifest.json in %s" % sdir, file=sys.stderr)
            return 2
        res = run_compares(sdir, plan_groups(manifest), os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_cp.sh"), a.compare_name, a.force_compare, a.dry_run)
        for g, s in res:
            print("compare %s: %s" % (g, s), file=sys.stderr)
        if a.dry_run:
            return 0
    rep = build_report(sdir)
    out_json = a.out_json or os.path.join(sdir, "report.json")
    out_md = a.out_md or os.path.join(sdir, "report.md")
    with open(out_json, "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
        fh.write("\n")
    md = md_report(rep)
    with open(out_md, "w") as fh:
        fh.write(md)
    print("wrote %s and %s; exit condition: %s" % (out_md, out_json, rep["exit_condition"]["verdict"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
