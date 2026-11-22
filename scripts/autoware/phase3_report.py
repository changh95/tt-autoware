#!/usr/bin/env python3
"""phase3_report.py - report of a Phase 3 session (CenterPoint: TensorRT versus the TT backend), written by phase3_matrix.sh.

Host python (numpy is not needed; stdlib only). Reads a session directory (manifest.json and the run directories it names, the compare/<group>/compare.json files
made by compare_detections.py) and writes report.md and report.json next to the manifest:

    phase3_report.py SESSION_DIR [--compare] [--compare-name NAME] [--force-compare] [--out-md F] [--out-json F]
    phase3_report.py --selftest
    phase3_report.py --crit-hash        sha256 prefix of the CRIT blocks of THIS file against the recorded ones (REVISION 1 and REVISION 2)
      --compare   first run compare_detections.py for every group of runs that has no (or an out-of-date) compare/<group>/compare.json, through
                  `replay_cp.sh --compare` (one --no-gpu container, removed afterwards; no chip, no GPU), then report
      groups      replay_<input>_<profile>   trt1 trt2 tt1 tt2 of one input and profile: tt1 vs trt1 (CROSS), tt1 vs trt2 (CROSS, second view),
                                             trt2 vs trt1 (NOISE floor), tt2 vs tt1 (NOISE of the TT backend)
                  tinybase_<input>           tiny against base: tt_tiny vs tt_base and trt_tiny vs trt_base (reported, not gated)
                  logging_<profile>          the integrated logging-simulator runs: tt1 vs trt1, tt1 vs trt2, trt2 vs trt1

=======================================================================================================================================================
REVISION 2 (2026-11-22): THE RATE CRITERIA a1 AND a3 WERE RELAXED AFTER THE RESULTS WERE KNOWN, BY DECISION OF THE OWNER. READ THIS FIRST.
  What had happened: the criteria of REVISION 1 (the text from "PRE-REGISTERED CRITERIA" below, the code constants CRIT_R1) were measured on the chip measurement session p3_w1
  (2026-11-21, session $TTAW_HOME/logs/phase3/p3_w1). a1 failed in two cells (sample bag: output period p99 128.2 ms against 120, while the INPUT itself has 131.8 ms and TensorRT 132.1;
  integrated run: 131.9 ms against 130, TensorRT 122), a3 failed in one (one frame lost in the start-up backlog of the sample bag); PandaSet 019 / 090 passed. REVISION 1 verdict: FAIL.
  The owner's decision, after seeing these results, on 2026-11-22, verbatim: 'CenterPoint에서 우리의 구현은 RTX 5090의 TensorRT 보다 느릴 수 밖에 없다. 기준을 완화해라'
  (the TT path on a p150a cannot be as fast as TensorRT on an RTX 5090; relax the criteria). THIS IS A DECISION MADE AFTER THE DATA WERE KNOWN. It is not a pre-registered
  criterion, the revised verdict is not evidence that the backend became better, and the original verdict (FAIL) and the original numbers stay in the record: this tool evaluates BOTH
  rule sets on every session and prints both verdicts side by side (report.md: "Rate criteria: original and revised", the exit condition lines; report.json: exit_condition,
  exit_condition_original, rate_table).
  The revised rule (the lead's concrete rule, implemented as written; given by the lead after the results were known; the numbers 1.5 and 2 were set with the failing values in view and no calibration or independent data stand behind them; the implementer did not adjust them):
    a1'  the output period p99 <= 1.5 x the NOMINAL input period (CRIT["a_period_p99_factor_of_nominal"] x CRIT["a_nominal_input_period_ms"] = 150 ms for the 10 Hz lidar), the same limit in
         every cell (it replaces the absolute limits 120 ms and, for the integrated run, 130 ms). The latency of the TT output relative to TensorRT is NOT part of it.
    a3'  missing frames are counted only AFTER the first 2 outputs of the run (CRIT["a_startup_outputs_excused"]): of the TensorRT run r1's published stamps from the common start on,
         the first 2 are excused when TT lacks them (start-up backlog), any later one that TT lacks fails. The start-skew rule of a3 (TT starts at most 5 frames after TensorRT) is unchanged.
    a2 (no client failure), a4 (mean rate >= 95 % of TensorRT; integrated run also >= 9.5 Hz) and every non-rate criterion (b, c, d) are UNCHANGED.
  Also REPORTED, never gated: the delay of the TT output relative to the TensorRT output (median and p95, per cell; computed from the recorded bags, see output_delay()), and the margin of every
  rate value to its original and its revised limit.
  The CRIT block is hashed (crit_block_hash(), --crit-hash). The REVISION 1 block was NOT hashed when it was written (this file had no hash then); its hash was computed on 2026-11-22 from
  the committed file (commit 84450b3, byte-identical to the copy the window ran from, sha256 f3590639377a8f4e...) and is recorded below as CRIT_SHA16_RECORDED[1]. The hash method is
  "sha256 of the BODY of the dict: the lines after the line that opens it, up to and including the closing } line"; the body of CRIT_R1 is byte-identical to the body of the old CRIT, hash 98f6051607053ad9
  (phase3b_report.py's method, which also hashes the opening line, would give 151da5196b3f3d9e for the old block). The hash of the current CRIT (REVISION 2) is b888e18a29328523.
  Old values kept (REVISION 1): a_period_p99_ms 120.0, a_period_p99_ms_logging 130.0, a3 = zero frames missing from the common start on (no excused outputs), everything else as below.
=======================================================================================================================================================
PRE-REGISTERED CRITERIA (REVISION 1, the original criteria; superseded for the exit verdict by REVISION 2 above, still evaluated and printed as the "original" verdict)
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
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sqlite3
import struct
import sys
import tempfile
import time

# ---- REVISION 1: the ORIGINAL criteria (pre-registered 2026-11-21 before any Phase 3 data; the window p3_w1 ran from exactly these numbers). Kept, unchanged, so that the original verdict can
# still be computed and printed next to the revised one. The body of this dict is byte-identical to the body of the old `CRIT` (body hash 98f6051607053ad9 = CRIT_SHA16_RECORDED[1]; the phase3b-style hash of the WHOLE old block including its opening line `CRIT = {   # pre-registered (see the header)` was 151da5196b3f3d9e).
CRIT_R1 = {   # REVISION 1, original, do not change
    "a_period_p99_ms": 120.0, "a_period_p99_ms_logging": 130.0, "a_rate_fraction_of_trt": 0.95, "a_logging_rate_hz_min": 9.5, "a_start_skew_frames_max": 5,
    "c_score_band": "ge0.5", "c_dist_m": "0.5", "c_recall_min": 0.95, "c_precision_min": 0.95, "c_score_err_p95_max": 0.05, "c_noise_margin": 0.02,
    "deadline_rtt_p99_ms": 100.0, "deadline_default_ms": 150.0,
}
# ---- REVISION 2: the CURRENT criteria (2026-11-22, AFTER the results were known, by decision of the owner; see the header). a1' and a3' replace a1 and a3; nothing else changed.
CRIT = {   # REVISION 2, relaxed rate criteria a1', a3'
    "a_period_p99_factor_of_nominal": 1.5, "a_nominal_input_period_ms": 100.0, "a_startup_outputs_excused": 2, "a_rate_fraction_of_trt": 0.95, "a_logging_rate_hz_min": 9.5, "a_start_skew_frames_max": 5,
    "c_score_band": "ge0.5", "c_dist_m": "0.5", "c_recall_min": 0.95, "c_precision_min": 0.95, "c_score_err_p95_max": 0.05, "c_noise_margin": 0.02,
    "deadline_rtt_p99_ms": 100.0, "deadline_default_ms": 150.0,
}
REVISIONS = 2
# sha256 prefix (16 hex characters) of the BODY of each CRIT dict (see crit_block_hash). [1] was computed retroactively on 2026-11-22 (REVISION 1 had no hash); [2] was recorded when REVISION 2 was written.
# only [1] was written down BEFORE the data (and even that one retroactively: see the header); [2] belongs to the post-hoc REVISION 2
CRIT_SHA16_RECORDED = {1: "98f6051607053ad9", 2: "b888e18a29328523"}
OWNER_DECISION_KO = "CenterPoint에서 우리의 구현은 RTX 5090의 TensorRT 보다 느릴 수 밖에 없다. 기준을 완화해라"
REVISION_2_NOTE = ("REVISION 2 (2026-11-22): the rate criteria a1 and a3 were RELAXED AFTER THE RESULTS WERE KNOWN, by decision of the owner (verbatim: '%s'). "
                   "The original criteria (REVISION 1) and their verdict are printed next to the revised ones." % OWNER_DECISION_KO)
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


# ================================================================================================================ CRIT hash (REVISION 2)
def crit_block_hash(source_text, name="CRIT"):
    """sha256 (hex, first 16 characters) of the BODY of the dict `name`: the lines after the line `NAME = {` up to and including the first line that is just `}`.
    Hashing the body (not the opening line) keeps the hash of the unchanged REVISION 1 numbers when the dict is renamed CRIT -> CRIT_R1."""
    a = source_text.index("\n%s = {" % name) + 1
    a = source_text.index("\n", a) + 1
    b = source_text.index("\n}\n", a) + 3
    return hashlib.sha256(source_text[a:b].encode("utf-8")).hexdigest()[:16]


def own_crit_hashes():
    """{1: hash of CRIT_R1, 2: hash of CRIT} of this file, None for a block that cannot be read"""
    try:
        with open(os.path.abspath(__file__), encoding="utf-8") as fh:
            src = fh.read()
        return {1: crit_block_hash(src, "CRIT_R1"), 2: crit_block_hash(src, "CRIT")}
    except (OSError, ValueError):
        return {1: None, 2: None}


def crit_check():
    now = own_crit_hashes()
    return {"revisions": REVISIONS, "sha256_16_now": now, "sha256_16_recorded": CRIT_SHA16_RECORDED, "unchanged": all(now[k] == CRIT_SHA16_RECORDED[k] for k in (1, 2))}


# ================================================================================================================ recorded bags (host side, stdlib only)
OBJ_TOPIC_DEFAULT = "/perception/object_recognition/detection/centerpoint/objects"
LATENCY_TOPIC_SUFFIX = "/lidar_centerpoint/debug/pipeline_latency_ms"


def find_db3(bag_dir):
    fs = sorted(glob.glob(os.path.join(bag_dir, "*.db3")))
    return fs[0] if fs else None


def read_bag_topics(bag_dir, wanted):
    """{topic name: [(recv_ns, data bytes)] in recorded order} for the topics in `wanted` (a predicate on the topic name) from the sqlite3 storage of a rosbag2 directory, read-only; None if unreadable"""
    path = find_db3(bag_dir) if bag_dir else None
    if path is None:
        return None
    try:
        con = sqlite3.connect("file:%s?mode=ro&immutable=1" % path, uri=True)
        try:
            tp = {i: n for i, n in con.execute("select id, name from topics") if wanted(n)}
            out = {n: [] for n in tp.values()}
            for tid, ts, data in con.execute("select topic_id, timestamp, data from messages order by id"):
                if tid in tp:
                    out[tp[tid]].append((ts, bytes(data)))
            return out
        finally:
            con.close()
    except sqlite3.Error:
        return None


def cdr_stamp_ns(data):
    """header.stamp (ns) of a little-endian CDR message that starts with a std_msgs/Header (autoware_perception_msgs/DetectedObjects): after the 4-byte encapsulation header: int32 sec, uint32 nanosec"""
    sec, nsec = struct.unpack_from("<iI", data, 4)
    return sec * 10**9 + nsec


def cdr_float64_stamped(data):
    """autoware_internal_debug_msgs/Float64Stamped: builtin_interfaces/Time stamp (int32 sec, uint32 nanosec), float64 data -> (stamp ns, data)"""
    sec, nsec, val = struct.unpack_from("<iId", data, 4)
    return sec * 10**9 + nsec, val


def read_outputs(bag_dir, topic=OBJ_TOPIC_DEFAULT):
    """The detection lists of a recorded run: {"outputs": [(recv_ns, stamp_ns)] in recorded order, "latency": [(recv_ns, pipeline_latency_ms)]}; None if the bag cannot be read"""
    got = read_bag_topics(bag_dir, lambda n: n == topic or n.endswith(LATENCY_TOPIC_SUFFIX))
    if got is None or not got.get(topic):
        return None
    try:
        outs = [(t, cdr_stamp_ns(d)) for t, d in got[topic]]
        lat = []
        for n, msgs in got.items():
            if n.endswith(LATENCY_TOPIC_SUFFIX):
                lat = [(t, cdr_float64_stamped(d)[1]) for t, d in msgs]
    except struct.error:
        return None
    return {"outputs": outs, "latency": lat}


def pct(v, q):
    """the repository convention (compare_detections.py): the sorted value at index round(q * (n - 1))"""
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


def stat3(v, nd=1):
    if not v:
        return None
    return {"n": len(v), "p50": round(pct(v, .5), nd), "p95": round(pct(v, .95), nd), "max": round(max(v), nd)}


def stamp_set_missing(trt_stamps, tt_stamps, excused):
    """a3' (REVISION 2) from the published stamps of the TensorRT run r1 and of the TT run. The common start is the later of the two first stamps (as in compare_detections.py); of the TensorRT
    stamps from there on, the first `excused` are the start-up outputs: TT lacking one of them is reported but not counted; every later one that TT lacks is counted.
    Returns {"from_common_start": n of TensorRT stamps from the common start, "missing_total": all missing from the common start, "missing_excused": [indices], "missing_counted": [indices], ...}"""
    if not trt_stamps or not tt_stamps:
        return None
    a, b = sorted(set(trt_stamps)), set(tt_stamps)
    start = max(a[0], min(b))
    a_cs = [x for x in a if x >= start]
    miss = [i for i, x in enumerate(a_cs) if x not in b]
    return {"from_common_start": len(a_cs), "missing_total": len(miss), "missing_excused": [i for i in miss if i < excused], "missing_counted": [i for i in miss if i >= excused]}


def output_delays(rec, kind):
    """{header stamp ns: delay ms of the output after the cloud stamp} of one run, from its recorded bag.
    integrated run (kind 'logging'): receive time minus header.stamp; both are on the SIMULATION clock (the bag's /clock), so the difference is the delay of the output after the cloud.
    standalone replay (kind 'replay'): the recorded receive time is WALL clock, with an unknown offset to the 2020 stamps of the input bag, so recv - stamp cannot be formed; the node's own
    debug/pipeline_latency_ms (its sim-clock time at publish minus the cloud stamp, published in the same callback right after the list) is paired with the list by receive time (the nearest
    latency message after the list, within 50 ms; the first list has none: the node creates the debug topics lazily)."""
    if not rec:
        return None
    outs = rec["outputs"]
    if kind == "logging":
        return {st: (t - st) / 1e6 for t, st in outs}
    lat, res, j = rec["latency"], {}, 0
    for t, st in outs:
        while j < len(lat) and lat[j][0] < t:
            j += 1
        if j < len(lat) and lat[j][0] - t <= 50_000_000:
            res[st] = lat[j][1]
            j += 1
    return res


def delay_report(tt, trt, skip=40):
    """The delay of the TT output relative to the TensorRT output (NOT gated). tt, trt: {stamp: delay ms after the cloud stamp}. Reported: the paired per-stamp difference TT minus TensorRT (median,
    p95, max; all common stamps, and from the `skip`-th common stamp on, i.e. without the start-up backlog), and the difference of the two runs' own median delays (what the write-up of the
    chip measurement session quotes as 'about 89 ms': medians of the delay after the cloud stamp, from list index 40 on)."""
    if not tt or not trt:
        return None
    common = sorted(set(tt) & set(trt))
    if not common:
        return None
    d_all = [tt[s] - trt[s] for s in common]
    late = common[skip:]
    d_late = [tt[s] - trt[s] for s in late]
    return {"n_common": len(common), "skip": skip, "tt_delay_ms": stat3([tt[s] for s in common]), "trt_delay_ms": stat3([trt[s] for s in common]),
            "paired_diff_all_ms": stat3(d_all), "paired_diff_after_start_ms": stat3(d_late),
            "tt_delay_after_start_ms": stat3([tt[s] for s in late]), "trt_delay_after_start_ms": stat3([trt[s] for s in late]),
            "median_diff_all_ms": None if not d_all else round(pct([tt[s] for s in common], .5) - pct([trt[s] for s in common], .5), 1),
            "median_diff_after_start_ms": None if not d_late else round(pct([tt[s] for s in late], .5) - pct([trt[s] for s in late], .5), 1)}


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


def eval_a(tt_run, trt_run, cross, counts, logging=False, stamps=None):
    """(a) output rate for one TT run, under BOTH rule sets. The returned dict is the REVISION 2 evaluation (a1', a3'; the verdict that feeds the exit condition); its "original" entry is the
    REVISION 1 evaluation (a1, a3) of the same data. tt_run / trt_run: run summaries of compare.json; cross: the 'tt vs trt' comparison; counts: node/launch log counts;
    stamps: {"trt": [published stamps of TensorRT r1], "tt": [published stamps of the TT run]} read from the recorded bags (None: not readable; a3' is then decided only when no frame is missing)."""
    rp = (tt_run or {}).get("receive_period") or {}
    tr = (trt_run or {}).get("receive_period") or {}
    p99 = rp.get("period_ms_p99")
    lim_o = CRIT_R1["a_period_p99_ms_logging"] if logging else CRIT_R1["a_period_p99_ms"]
    lim_r = CRIT["a_period_p99_factor_of_nominal"] * CRIT["a_nominal_input_period_ms"]
    a1_o = None if p99 is None else p99 <= lim_o
    a1_r = None if p99 is None else p99 <= lim_r
    de, de_trt = diag_errors(tt_run), diag_errors(trt_run)
    if counts is None:
        a2, c_detail = (False if (de or 0) > 0 else None), {}
    else:
        c_detail = {k: counts.get(k, 0) for k in ("no_reply", "inference_failed", "up_to_down", "to_down", "probation_failed", "timeout_lines")}
        c_detail["to_down"] = max(c_detail["to_down"], c_detail["up_to_down"])      # '-> Down' includes 'Up -> Down' (older runs only counted that)
        log_n = c_detail["no_reply"] + c_detail["inference_failed"] + c_detail["to_down"] + c_detail["probation_failed"]
        a2 = False if (log_n > 0 or (de or 0) > 0) else (None if de is None else True)
    c_detail["diag_errors"] = de
    a3_o = a3_r = None
    a3_info, a3_note = None, None
    n_missing_cs = None
    if cross is not None:
        fr = cross["frames"]
        skew = fr.get("start_skew_frames_b_minus_a")
        n_missing_cs = fr.get("a_only_from_common_start", fr["a_only"])
        skew_ok = skew is None or skew <= CRIT["a_start_skew_frames_max"]
        a3_o = (n_missing_cs == 0) and (skew is None or skew <= CRIT_R1["a_start_skew_frames_max"])
        if not skew_ok:
            a3_r = False
        elif stamps and stamps.get("trt") and stamps.get("tt"):
            a3_info = stamp_set_missing(stamps["trt"], stamps["tt"], CRIT["a_startup_outputs_excused"])
            if a3_info is None or a3_info["missing_total"] != n_missing_cs:
                a3_note = "the stamps read from the bags (%s missing from the common start) disagree with compare.json (%s): a3' not decided" % (None if a3_info is None else a3_info["missing_total"], n_missing_cs)
                a3_info = None
            else:
                a3_r = len(a3_info["missing_counted"]) == 0
        elif n_missing_cs == 0:
            a3_r = True                  # nothing is missing from the common start on, so nothing is missing after the start-up outputs either
        else:
            a3_note = "frames are missing from the common start on and the bags that say at which output index could not be read: a3' not decided"
    rate, rate_trt = rp.get("mean_rate_hz"), tr.get("mean_rate_hz")
    a4_limit = None if rate_trt is None else CRIT["a_rate_fraction_of_trt"] * rate_trt
    a4 = None if rate is None or rate_trt is None else rate >= a4_limit
    a5 = None
    if logging:
        a5 = None if rate is None else rate >= CRIT["a_logging_rate_hz_min"]
    parts_r, parts_o = [a1_r, a2, a3_r, a4], [a1_o, a2, a3_o, a4]
    if logging:
        parts_r.append(a5)
        parts_o.append(a5)
    margin = lambda lim, v: None if lim is None or v is None else lim - v        # >= 0: inside the limit (headroom), < 0: beyond it
    orig = {"verdict": verdict_of(parts_o), "a1_period_p99_ok": a1_o, "a1_limit_ms": lim_o, "a1_margin_ms": margin(lim_o, p99), "a3_no_missing_frames": a3_o, "frames_a_only_from_common_start": n_missing_cs}
    return {"verdict": verdict_of(parts_r), "revision": 2, "a1_period_p99_ok": a1_r, "a1_limit_ms": lim_r, "a1_margin_ms": margin(lim_r, p99), "period_ms_p99": p99,
            "period_ms_p50_p95_p99_max": [rp.get(k) for k in ("period_ms_p50", "period_ms_p95", "period_ms_p99", "period_ms_max")],
            "gaps_over_120ms": rp.get("gaps_over_120ms"), "gaps_over_150ms": rp.get("gaps_over_150ms"), "a2_no_timeouts": a2, "log_counts": c_detail, "diag_errors_tt": de, "diag_errors_trt": de_trt,
            "a3_no_missing_frames": a3_r, "a3_info": a3_info, "a3_note": a3_note, "a3_excused_outputs": CRIT["a_startup_outputs_excused"],
            "frames_a_only": None if cross is None else cross["frames"]["a_only"], "frames_b_only": None if cross is None else cross["frames"]["b_only"],
            "frames_a_only_from_common_start": n_missing_cs, "start_skew_frames": None if cross is None else cross["frames"].get("start_skew_frames_b_minus_a"),
            "a4_rate_ok": a4, "rate_hz_tt": rate, "rate_hz_trt": rate_trt, "a4_limit_hz": a4_limit, "a4_margin_hz": margin(rate, a4_limit),
            "a5_logging_rate_ok": a5, "a5_limit_hz": CRIT["a_logging_rate_hz_min"] if logging else None, "a5_margin_hz": margin(rate, CRIT["a_logging_rate_hz_min"]) if logging else None,
            "original": orig}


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
    rep = {"session": manifest.get("session"), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "revision": REVISIONS, "revision_note": REVISION_2_NOTE, "owner_decision": OWNER_DECISION_KO,
           "criteria": CRIT, "criteria_original": CRIT_R1, "crit_check": crit_check(), "output_delay": {}, "rate_table": [], "settings": st,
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
    cells = []     # exit-condition cells: (name, verdict under REVISION 2, required)
    cells_o = []   # the same cells under REVISION 1 (the original criteria): (name, verdict, required)

    def add_cell(name, v2, required, v1=None):
        cells.append((name, v2, required))
        cells_o.append((name, v2 if v1 is None else v1, required))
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
                add_cell("replay %s %s" % (inp, prof), "UNDETERMINED", True)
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
        trt_rec = labels.get("trt1")
        topic = cmp.get("topic") or OBJ_TOPIC_DEFAULT
        tt_bag = read_outputs(run_bag_path(g, tt_rec), topic) if tt_rec else None
        trt_bag = read_outputs(run_bag_path(g, trt_rec), topic) if trt_rec else None
        stamps = {"trt": [st_ for _, st_ in trt_bag["outputs"]], "tt": [st_ for _, st_ in tt_bag["outputs"]]} if tt_bag and trt_bag else None
        cell["a"] = eval_a(tt_run, trt_run, cross, counts, stamps=stamps) if tt_run else {"verdict": "UNDETERMINED", "notes": ["no TT run in the group"]}
        cell["output_delay"] = delay_report(output_delays(tt_bag, "replay"), output_delays(trt_bag, "replay")) if tt_bag and trt_bag else None
        cell["output_delay_method"] = "replay: the node's own debug/pipeline_latency_ms paired with each list (the replay's receive times are wall clock, see output_delays())"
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
        cell["verdict_original"] = dict(cell["verdict"], a=cell["a"].get("original", {}).get("verdict", cell["a"]["verdict"]))
        rep["replay"][g["id"]] = cell
        have_pair = "tt1" in labels and "trt1" in labels
        cv = verdict_of_cell(cell) if have_pair else "INCOMPLETE"      # no TT run or no TensorRT run r1: nothing to compare
        cv_o = verdict_of_cell(cell, "verdict_original") if have_pair else "INCOMPLETE"
        if prof == "base" and inp in inputs:
            add_cell("replay %s base" % inp, cv, True, cv_o)
        elif prof == "tiny":
            add_cell("replay %s tiny" % inp, cv, False, cv_o)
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
            topic = cmp.get("topic") or OBJ_TOPIC_DEFAULT
            tt_bag = read_outputs(run_bag_path(g, labels["tt1"]), topic)
            trt_bag = read_outputs(run_bag_path(g, labels["trt1"]), topic)
            stamps = {"trt": [st_ for _, st_ in trt_bag["outputs"]], "tt": [st_ for _, st_ in tt_bag["outputs"]]} if tt_bag and trt_bag else None
            cell["a"] = eval_a(tt_run, trt_run, cross, meta.get("launch_log_counts"), logging=True, stamps=stamps)
            cell["output_delay"] = delay_report(output_delays(tt_bag, "logging"), output_delays(trt_bag, "logging")) if tt_bag and trt_bag else None
            cell["output_delay_method"] = "integrated run: recorded receive time minus header.stamp, both on the simulation clock"
            cell["b"] = eval_b(cross, tt_run, trt_run)
            cell["c"] = eval_c(cross, noise)
            cell["d"] = gpu_hidden(labels["tt1"]["run_dir"], "lg")
            cell["pairs"] = {p: {"summary": find_pair(cmp, p.split(":")[0], p.split(":")[1])} for p in g["pairs"] if find_pair(cmp, p.split(":")[0], p.split(":")[1])}
            cell["verdict"] = {k: cell[k]["verdict"] for k in ("a", "b", "c", "d")}
            cell["verdict_original"] = dict(cell["verdict"], a=cell["a"]["original"]["verdict"])
            if g["profile"] == "base":
                add_cell("integrated logging simulator base", verdict_of_cell(cell), True, verdict_of_cell(cell, "verdict_original"))
        elif g["profile"] == "base":
            add_cell("integrated logging simulator base", "INCOMPLETE" if ("tt1" not in labels or "trt1" not in labels) else "UNDETERMINED", True)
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
        cells_o = [c for c in cells_o if c[0] != name] + [(name, "FAIL", r.get("profile") == "base")]
    # ---- exit condition, under REVISION 2 (the current criteria) and under REVISION 1 (the original ones)
    need_cells = []
    for inp in inputs:
        if "base" in profiles and "tt" in backends and "tensorrt" in backends:
            need_cells.append("replay %s base" % inp)
    if logging_profiles and "base" in logging_profiles and "tt" in backends and "tensorrt" in backends:
        need_cells.append("integrated logging simulator base")

    def exit_of(cell_list):
        have = {c[0]: c[1] for c in cell_list}
        final_cells = []
        for name in need_cells:
            v = have.get(name)
            final_cells.append((name, v if v else "INCOMPLETE"))
        vs = [v for _, v in final_cells]
        ec = "FAIL" if "FAIL" in vs else "INCOMPLETE" if ("INCOMPLETE" in vs or not vs) else "UNDETERMINED" if "UNDETERMINED" in vs else "PASS"
        return {"verdict": ec, "cells": [{"cell": n, "verdict": v} for n, v in final_cells],
                "tiny_cells": [{"cell": c[0], "verdict": c[1]} for c in cell_list if not c[2]],
                "rule": "profile base, every planned input and the integrated run: a, b, c, d PASS; FAIL > INCOMPLETE > UNDETERMINED > PASS"}
    rep["exit_condition"] = dict(exit_of(cells), revision=2, criteria="REVISION 2: the relaxed rate criteria a1', a3' (decided by the owner after the results were known)")
    rep["exit_condition_original"] = dict(exit_of(cells_o), revision=1, criteria="REVISION 1: the original pre-registered criteria")
    rep["rate_table"] = rate_table(rep)
    for gid, cell in list(rep["replay"].items()) + list(rep["logging"].items()):
        if cell.get("output_delay"):
            rep["output_delay"][gid] = {"method": cell.get("output_delay_method"), **cell["output_delay"]}
    return rep


def vtxt(ok):
    return "-" if ok is None else ("PASS" if ok else "FAIL")


def rate_table(rep):
    """Per cell and rate criterion: value, original limit / margin / verdict (REVISION 1), revised limit / margin / verdict (REVISION 2); and, ungated, the delay of TT behind TensorRT. margin = headroom to the
    limit in the unit of the value (>= 0 inside the limit, < 0 beyond it)."""
    rows = []
    cells = [(gid, c, "replay") for gid, c in sorted(rep["replay"].items(), key=lambda kv: (kv[0].rsplit("_", 1)[-1] != "base", kv[0]))] + [(gid, c, "logging") for gid, c in sorted(rep["logging"].items())]
    for gid, cell, kind in cells:
        a = cell.get("a")
        if not a or "original" not in a:
            continue
        o = a["original"]
        gated = gid.endswith("_base")
        name = gid + (" (integrated)" if kind == "logging" else "") + ("" if gated else " (tiny, not gated)")

        def row(crit, value, lim_o, mar_o, v_o, lim_r, mar_r, v_r):
            rows.append({"cell": name, "criterion": crit, "value": value, "original_limit": lim_o, "original_margin": mar_o, "original_verdict": v_o, "revised_limit": lim_r, "revised_margin": mar_r, "revised_verdict": v_r})
        p99 = a.get("period_ms_p99")
        row("a1 output period p99 [ms]", p99, "<= %g" % o["a1_limit_ms"], o["a1_margin_ms"], vtxt(o["a1_period_p99_ok"]), "<= %g" % a["a1_limit_ms"], a["a1_margin_ms"], vtxt(a["a1_period_p99_ok"]))
        lc = a.get("log_counts") or {}
        nfail = sum(lc.get(k, 0) for k in ("no_reply", "inference_failed", "to_down", "probation_failed"))
        row("a2 client failures (log lines + ERROR diagnostics)", "%s + %s" % (nfail, a.get("diag_errors_tt")), "0", None, vtxt(a["a2_no_timeouts"]), "0 (unchanged)", None, vtxt(a["a2_no_timeouts"]))
        info = a.get("a3_info")
        v3 = "%s missing from the common start on" % o["frames_a_only_from_common_start"]
        if info is not None and (info["missing_excused"] or info["missing_counted"]):
            v3 += " (at output index %s)" % ",".join(str(i) for i in info["missing_excused"] + info["missing_counted"])
        v3_r = "%s counted after the first %d outputs" % (len(info["missing_counted"]) if info is not None else ("0" if a.get("frames_a_only_from_common_start") == 0 else "?"), a.get("a3_excused_outputs", 0))
        row("a3 TensorRT frames missing in TT", v3 + "; " + v3_r, "0 from the common start on", None, vtxt(o["a3_no_missing_frames"]), "0 after the first %d outputs" % a.get("a3_excused_outputs", 0), None, vtxt(a["a3_no_missing_frames"]))
        row("a4 mean output rate TT [Hz] (TensorRT %s)" % fnum(a.get("rate_hz_trt"), 3), a.get("rate_hz_tt"), ">= 0.95 x TensorRT = %s" % fnum(a.get("a4_limit_hz"), 3), a.get("a4_margin_hz"), vtxt(a["a4_rate_ok"]),
            ">= 0.95 x TensorRT (unchanged)", a.get("a4_margin_hz"), vtxt(a["a4_rate_ok"]))
        if a.get("a5_logging_rate_ok") is not None:
            row("a5 detection-list mean rate [Hz]", a.get("rate_hz_tt"), ">= %g" % a["a5_limit_hz"], a.get("a5_margin_hz"), vtxt(a["a5_logging_rate_ok"]), ">= %g (unchanged)" % a["a5_limit_hz"], a.get("a5_margin_hz"), vtxt(a["a5_logging_rate_ok"]))
        d = cell.get("output_delay")
        if d:
            def pd(k):
                x = d.get(k)
                return "-" if not x else "%s / %s" % (fnum(x["p50"], 1), fnum(x["p95"], 1))
            row("TT output delay behind TensorRT r1 [ms], p50 / p95, paired by stamp (NOT a criterion)", "all %d outputs %s; after the first %d %s; difference of the medians %s / %s" % (
                d["n_common"], pd("paired_diff_all_ms"), d["skip"], pd("paired_diff_after_start_ms"), fnum(d.get("median_diff_all_ms"), 1), fnum(d.get("median_diff_after_start_ms"), 1)), "-", None, "not gated", "-", None, "not gated")
    return rows


def verdict_of_cell(cell, key="verdict"):
    vs = [cell[key][k] for k in ("a", "b", "c", "d")]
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
    o = a.get("original") or {}
    L.append("- **(a) output rate: %s under the revised criteria (REVISION 2, decided after the results were known); %s under the original criteria (REVISION 1)**" % (a["verdict"], o.get("verdict", "-")))
    if "a1_period_p99_ok" in a:
        L += ["  - a1' period p50/p95/p99/max ms %s; p99 <= %g (1.5 x the nominal %g ms): %s, margin %s ms; ORIGINAL a1 p99 <= %g: %s, margin %s ms; gaps over 120 / 150 ms: %s / %s" % (
                "/".join(fnum(x, 1) for x in a["period_ms_p50_p95_p99_max"]), a["a1_limit_ms"], CRIT["a_nominal_input_period_ms"], fnum(a["a1_period_p99_ok"]), fnum(a["a1_margin_ms"], 1),
                o.get("a1_limit_ms", 0), fnum(o.get("a1_period_p99_ok")), fnum(o.get("a1_margin_ms"), 1), a["gaps_over_120ms"], a["gaps_over_150ms"]),
              "  - a2 client timeouts / failures / transitions to Down / probation failures in the log, and ERROR /diagnostics messages (TT %s, TensorRT %s): %s -> %s" % (
                    fnum(a.get("diag_errors_tt")), fnum(a.get("diag_errors_trt")), a["log_counts"], fnum(a["a2_no_timeouts"])),
              "  - a3' TensorRT frames missing in TT: %s in all, %s from the common start on%s (TT-only frames %s); TT starts %s frames after TensorRT (<= %d) -> %s; ORIGINAL a3 (no frame may be missing from the common start on) -> %s%s" % (
                a["frames_a_only"], a["frames_a_only_from_common_start"],
                "" if not (a.get("a3_info") and a["a3_info"]["missing_total"]) else " (at output index %s; the first %d outputs are excused, %d counted)" % (",".join(str(i) for i in a["a3_info"]["missing_excused"] + a["a3_info"]["missing_counted"]), a["a3_excused_outputs"], len(a["a3_info"]["missing_counted"])),
                a["frames_b_only"], fnum(a["start_skew_frames"], 1), CRIT["a_start_skew_frames_max"], fnum(a["a3_no_missing_frames"]), fnum(o.get("a3_no_missing_frames")), ("; NOTE: " + a["a3_note"]) if a.get("a3_note") else ""),
              "  - a4 mean rate TT %s Hz, TensorRT %s Hz (limit %s, margin %s Hz) -> %s" % (fnum(a["rate_hz_tt"], 3), fnum(a["rate_hz_trt"], 3), fnum(a.get("a4_limit_hz"), 3), fnum(a.get("a4_margin_hz"), 3), fnum(a["a4_rate_ok"]))]
    if a.get("a5_logging_rate_ok") is not None:
        L.append("  - a5 integrated run: detection-list mean rate %s Hz >= %g (margin %s Hz) -> %s" % (fnum(a["rate_hz_tt"], 3), CRIT["a_logging_rate_hz_min"], fnum(a.get("a5_margin_hz"), 3), fnum(a["a5_logging_rate_ok"])))
    d = cell.get("output_delay")
    if d:
        L.append("  - NOT A CRITERION: TT output delay behind TensorRT r1, paired by stamp over %d outputs: p50 %s ms, p95 %s ms, max %s ms; from output %d on: p50 %s, p95 %s; difference of the medians of the two delays %s ms (all), %s ms (from output %d on) [%s]" % (
            d["n_common"], d["paired_diff_all_ms"]["p50"], d["paired_diff_all_ms"]["p95"], d["paired_diff_all_ms"]["max"], d["skip"],
            fnum((d.get("paired_diff_after_start_ms") or {}).get("p50"), 1), fnum((d.get("paired_diff_after_start_ms") or {}).get("p95"), 1), fnum(d.get("median_diff_all_ms"), 1), fnum(d.get("median_diff_after_start_ms"), 1), d["skip"], cell.get("output_delay_method")))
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
         "Generated %s from the raw artifacts of the session directory (`manifest.json`, the run directories, `compare/<group>/compare.json`). The criteria of REVISION 1 are PRE-REGISTERED "
         "(chosen by us before any data existed, see the header of `phase3_report.py`); the rate criteria a1 and a3 were RELAXED in REVISION 2, AFTER THE RESULTS WERE KNOWN, by decision of the owner. "
         "Both verdicts are printed; neither replaces the other." % rep["generated_utc"], "",
         "> %s" % rep.get("revision_note", ""), ""]
    ec, eco = rep["exit_condition"], rep.get("exit_condition_original") or rep["exit_condition"]
    cc = rep.get("crit_check") or {}
    L += ["## Exit condition for the CenterPoint module", "", "- **%s under the revised criteria (REVISION 2: a1' and a3', relaxed after the results were known)**" % ec["verdict"],
          "- **%s under the original criteria (REVISION 1, pre-registered)**" % eco["verdict"], "",
          ec["rule"] + ("" if ec["cells"] else ". NO cell could be formed: the session has no base profile, or lacks one of the two backends (tensorrt and tt) in its settings"), "",
          table(["cell", "verdict, revised (REVISION 2)", "verdict, original (REVISION 1)"],
                [[c["cell"], c["verdict"], o_["verdict"]] for c, o_ in zip(ec["cells"], eco["cells"])] + [["(tiny, not gated) " + c["cell"], c["verdict"], o_["verdict"]] for c, o_ in zip(ec["tiny_cells"], eco["tiny_cells"])]), "",
          "CRIT block hashes (sha256 prefix of the dict body; REVISION 1 has no hash from before the data, it was computed retroactively): now %s, recorded %s: **%s**." % (
              cc.get("sha256_16_now"), cc.get("sha256_16_recorded"), "unchanged" if cc.get("unchanged") else "CHANGED"), ""]
    if rep.get("rate_table"):
        L += ["## Rate criteria: original (REVISION 1) and revised (REVISION 2), per cell", "",
              "margin = headroom to the limit in the unit of the value (>= 0 inside the limit, < 0 beyond it). a2, a4, a5 and b, c, d are the same in both. The delay rows are reported, not gated.", "",
              table(["cell", "criterion", "value", "original limit", "original margin", "original verdict", "revised limit", "revised margin", "revised verdict"],
                    [[r["cell"], r["criterion"], fnum(r["value"], 3) if isinstance(r["value"], float) else r["value"], r["original_limit"], fnum(r["original_margin"], 3), r["original_verdict"], r["revised_limit"], fnum(r["revised_margin"], 3), r["revised_verdict"]]
                     for r in rep["rate_table"]]), ""]
    # verdict matrix
    rows = []
    for gid, cell in sorted(rep["replay"].items()):
        v = cell.get("verdict")
        if v:
            rows.append([gid, v["a"], cell["verdict_original"]["a"], v["b"], v["c"], v["d"]])
        else:
            rows.append([gid, "-", "-", "-", "-", "-"])
    for gid, cell in sorted(rep["logging"].items()):
        v = cell.get("verdict")
        rows.append([gid + " (integrated)", v["a"], cell["verdict_original"]["a"], v["b"], v["c"], v["d"]] if v else [gid + " (integrated)", "-", "-", "-", "-", "-"])
    L += ["## Criteria per input and profile", "", table(["group", "(a) rate, revised (REVISION 2)", "(a) rate, original (REVISION 1)", "(b) format", "(c) objects", "(d) GPU hidden"], rows), ""]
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
        L += ["### Chip measurement sessions (server sessions)", "", table(["profile", "mode", "start", "boot s", "held s", "stop rc", "stop reason"], [[s["profile"], s.get("mode"), fnum(s.get("start_utc")), fnum(s.get("boot_s"), 1), fnum(s.get("held_s"), 1),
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
          "- Accuracy against PandaSet labels is not measured (the PandaSet bags are inputs for the TT-versus-TensorRT comparison only).",
          "- The revised rate criteria (REVISION 2) were set after the results were known. a1' (period p99 <= 150 ms) would not catch a stall of up to 150 ms in every hundredth output, a mean rate that is kept while the output is "
          "tens of milliseconds late (the delay rows above are reported, not gated), or a frame lost in the first two outputs; a3' excuses at most the first 2 outputs.", ""]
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

    def mkrun(label, jitter, sigma, seed, drop_below=None, period_ms=100.0, drop_frames=(), twist=False, extra_series=None, diag_errors=0, no_diag=False, recv_shift_ms=0.0, late_from=None, compact_drops=False):
        r = random.Random(seed)
        frames, lats = [], []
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
            extra = late_from[1] if (late_from and i >= late_from[0]) else 0.0      # every output from index late_from[0] on is late by late_from[1] ms: ONE long period before it
            if compact_drops:       # a frame lost in a backlog leaves no gap: the later outputs come one period earlier for every dropped frame before them
                extra -= period_ms * len([k for k in drop_frames if k < i])
            frames.append(cd.Frame(stamp, int(1_800_000_000_000_000_000 + i * period_ms * 1e6 + r.uniform(-jitter, jitter) * 1e6 + (recv_shift_ms + extra) * 1e6), "base_link", o2))
            lats.append(100.0 + recv_shift_ms + extra)
        run = cd._run(label, frames)
        run.lat = lats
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

    def write_bag(bag_dir, run, fname):
        """a synthetic rosbag2 sqlite3 storage with the detection lists (header stamp, receive time) and the debug/pipeline_latency_ms messages, enough for read_outputs()"""
        os.makedirs(bag_dir, exist_ok=True)
        con = sqlite3.connect(os.path.join(bag_dir, fname))
        con.execute("create table topics(id integer primary key, name text, type text, serialization_format text, offered_qos_profiles text)")
        con.execute("create table messages(id integer primary key, topic_id integer, timestamp integer, data blob)")
        con.execute("insert into topics values (1, ?, 'autoware_perception_msgs/msg/DetectedObjects', 'cdr', '')", (cd.DEF_TOPIC,))
        con.execute("insert into topics values (2, ?, 'autoware_internal_debug_msgs/msg/Float64Stamped', 'cdr', '')", (cd.DEF_TOPIC.rsplit("/", 1)[0] + "/lidar_centerpoint/debug/pipeline_latency_ms",))
        for f, lat in zip(run.frames, run.lat):
            con.execute("insert into messages(topic_id, timestamp, data) values (1, ?, ?)", (f.t_bag, b"\x00\x01\x00\x00" + struct.pack("<iI", f.stamp // 10**9, f.stamp % 10**9) + b"\x00" * 8))
            con.execute("insert into messages(topic_id, timestamp, data) values (2, ?, ?)", (f.t_bag + 100_000, b"\x00\x01\x00\x00" + struct.pack("<iId", f.stamp // 10**9, f.stamp % 10**9, lat)))
        con.commit()
        con.close()

    def write_compares(sd, tt_kw=None, trt2_kw=None, no_noise=False, bags=True):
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
            if bags:
                grp = {g_["id"]: g_ for g_ in plan_groups(json.load(open(os.path.join(sd, "manifest.json"))))}[gid]
                for lab_, rec_ in grp["runs"]:
                    if lab_ in runs:
                        write_bag(run_bag_path(grp, rec_), runs[lab_], "bag_0.db3" if grp["kind"] == "logging" else "replay_bag_0.db3")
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
        check("markdown renders", "Exit condition" in md and "replay_in_a_base" in md and "Chip measurement sessions" in md)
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
        # ---- REVISION 2 (relaxed after the results were known): a1' limit 150 ms (1.5 x the nominal 100 ms), the same in every cell; the original a1 (120 / 130 ms) is still evaluated
        check("REVISION 2 constants: a1' limit 1.5 x 100 = 150 ms, 2 start-up outputs excused; REVISION 1 kept: 120 / 130 ms",
              CRIT["a_period_p99_factor_of_nominal"] * CRIT["a_nominal_input_period_ms"] == 150.0 and CRIT["a_startup_outputs_excused"] == 2 and CRIT_R1["a_period_p99_ms"] == 120.0 and CRIT_R1["a_period_p99_ms_logging"] == 130.0
              and CRIT["a_rate_fraction_of_trt"] == CRIT_R1["a_rate_fraction_of_trt"] and CRIT["a_logging_rate_hz_min"] == CRIT_R1["a_logging_rate_hz_min"] and CRIT["c_recall_min"] == CRIT_R1["c_recall_min"]
              and CRIT["c_noise_margin"] == CRIT_R1["c_noise_margin"] and CRIT["deadline_rtt_p99_ms"] == CRIT_R1["deadline_rtt_p99_ms"] and CRIT["a_start_skew_frames_max"] == CRIT_R1["a_start_skew_frames_max"])
        for extra, want_ok in ((51, False), (49, True)):
            sdp, _ = build_session(root, "p99_%d" % extra)
            write_compares(sdp, tt_kw=dict(jitter=0, late_from=(20, extra)))
            rp_ = build_report(sdp)
            ap_ = rp_["replay"]["replay_in_a_base"]["a"]
            check("a1' %s: an output period p99 of %.0f ms (limit 150)" % ("PASS" if want_ok else "FAIL", 100 + extra), abs(ap_["period_ms_p99"] - (100 + extra)) < 0.1 and ap_["a1_period_p99_ok"] is want_ok and ap_["a1_limit_ms"] == 150.0
                  and ap_["original"]["a1_period_p99_ok"] is False and ap_["original"]["a1_limit_ms"] == 120.0 and (ap_["a1_margin_ms"] < 0) == (not want_ok),
                  "p99 %s margin %s" % (ap_["period_ms_p99"], ap_["a1_margin_ms"]))
            check("a1' %s: the cell verdict follows (revised %s, original FAIL), both are printed" % (extra, "PASS" if want_ok else "FAIL"), ap_["verdict"] == ("PASS" if want_ok else "FAIL") and ap_["original"]["verdict"] == "FAIL"
                  and rp_["exit_condition"]["verdict"] == ("PASS" if want_ok else "FAIL") and rp_["exit_condition_original"]["verdict"] == "FAIL")
        sdp, _ = build_session(root, "p99_int")
        write_compares(sdp, tt_kw=dict(jitter=0, late_from=(20, 40)))
        al_ = build_report(sdp)["logging"]["logging_base"]["a"]
        check("a1' in the integrated run: the same 150 ms limit (a period of 140 ms passes; the original integrated limit 130 ms fails it)", al_["a1_limit_ms"] == 150.0 and al_["a1_period_p99_ok"] is True and al_["original"]["a1_limit_ms"] == 130.0 and al_["original"]["a1_period_p99_ok"] is False)
        # a4 is unchanged by REVISION 2 and must decide on its own: a TT output period of 110 ms (9.09 Hz, below 95 % of TensorRT's 10 Hz) has a p99 of 110 ms, inside both the original 120 ms and the revised 150 ms limit
        sd4, _ = build_session(root, "a4_only")
        write_compares(sd4, tt_kw=dict(period_ms=110.0, jitter=0))
        r4 = build_report(sd4)
        a4_ = r4["replay"]["replay_in_a_base"]["a"]
        check("a4 alone fails the rate criteria (revised and original): period p99 110 ms is inside a1' and a1, the mean rate is below 95 % of TensorRT",
              a4_["a1_period_p99_ok"] is True and a4_["original"]["a1_period_p99_ok"] is True and a4_["a4_rate_ok"] is False and a4_["verdict"] == "FAIL" and a4_["original"]["verdict"] == "FAIL"
              and r4["exit_condition"]["verdict"] == "FAIL" and r4["exit_condition_original"]["verdict"] == "FAIL", json.dumps({k: a4_.get(k) for k in ("a1_period_p99_ok", "a4_rate_ok", "rate_hz_tt", "verdict")}))
        # a3': counted only after the first 2 outputs
        for idx, want_ok in ((1, True), (5, False), (2, False)):
            sdm, _ = build_session(root, "a3p_%d" % idx)
            write_compares(sdm, tt_kw=dict(drop_frames=(idx,), compact_drops=True))        # no gap in the output period: only a3' can decide
            rm_ = build_report(sdm)
            am_ = rm_["replay"]["replay_in_a_base"]["a"]
            check("a3' %s: a TensorRT frame missing at output index %d" % ("PASS" if want_ok else "FAIL", idx), am_["a3_no_missing_frames"] is want_ok and am_["original"]["a3_no_missing_frames"] is False
                  and am_["a3_info"] is not None and am_["a3_info"]["missing_total"] == 1 and am_["frames_a_only_from_common_start"] == 1 and (am_["a3_info"]["missing_excused"] if idx < 2 else am_["a3_info"]["missing_counted"]) == [idx],
                  json.dumps(am_["a3_info"]))
            check("a3' %d: verdict revised %s, original FAIL; exit condition revised %s, original FAIL" % (idx, "PASS" if want_ok else "FAIL", "PASS" if want_ok else "FAIL"),
                  am_["verdict"] == ("PASS" if want_ok else "FAIL") and am_["original"]["verdict"] == "FAIL" and rm_["exit_condition"]["verdict"] == ("PASS" if want_ok else "FAIL") and rm_["exit_condition_original"]["verdict"] == "FAIL")
        sdm, _ = build_session(root, "a3p_nobag_missing")
        write_compares(sdm, tt_kw=dict(drop_frames=(1,), compact_drops=True), bags=False)
        am_ = build_report(sdm)["replay"]["replay_in_a_base"]["a"]
        check("a3' UNDETERMINED (not PASS): a frame is missing and the bags that say at which index cannot be read", am_["a3_no_missing_frames"] is None and am_["verdict"] == "UNDETERMINED" and am_["original"]["a3_no_missing_frames"] is False and bool(am_["a3_note"]))
        sdm, _ = build_session(root, "a3p_nobag_none")
        write_compares(sdm, bags=False)
        am_ = build_report(sdm)["replay"]["replay_in_a_base"]["a"]
        check("a3' PASS without bags when no frame is missing from the common start on", am_["a3_no_missing_frames"] is True and am_["verdict"] == "PASS")
        check("stamp_set_missing: a frame missing at the very end counts, the first two outputs are excused, a TT run that starts late counts from its start",
              stamp_set_missing(list(range(10)), [0, 2, 3, 4, 5, 6, 7, 8], 2) == {"from_common_start": 10, "missing_total": 2, "missing_excused": [1], "missing_counted": [9]}
              and stamp_set_missing(list(range(10)), [3, 4, 5, 6, 7, 8, 9], 2)["missing_total"] == 0 and stamp_set_missing([], [1], 2) is None)
        # the delay of TT behind TensorRT is REPORTED, never gated: a constant 80 ms later output keeps every verdict
        sdl, _ = build_session(root, "delay80")
        write_compares(sdl, tt_kw=dict(recv_shift_ms=80.0))
        rl_ = build_report(sdl)
        dr_, dl_ = rl_["output_delay"]["replay_in_a_base"], rl_["output_delay"]["logging_base"]
        check("delay: TT 80 ms behind TensorRT is reported (replay: node pipeline latency, paired p50 80.0; integrated: receive time minus stamp, paired p50 within 80 +- 8) and is not a criterion: every verdict PASS",
              dr_["paired_diff_all_ms"]["p50"] == 80.0 and dr_["paired_diff_all_ms"]["p95"] == 80.0 and abs(dl_["paired_diff_all_ms"]["p50"] - 80.0) < 8 and abs(dl_["median_diff_all_ms"] - 80.0) < 8
              and rl_["exit_condition"]["verdict"] == "PASS" and rl_["exit_condition_original"]["verdict"] == "PASS", json.dumps(dr_)[:200])
        check("rate table: one row per cell and criterion with value, original and revised limit / margin / verdict, and the ungated delay row", any(r["criterion"].startswith("a1") and r["original_limit"] == "<= 120" and r["revised_limit"] == "<= 150" for r in rl_["rate_table"])
              and any("NOT a criterion" in r["criterion"] and r["revised_verdict"] == "not gated" for r in rl_["rate_table"]) and any(r["criterion"].startswith("a5") for r in rl_["rate_table"]))
        mdl = md_report(rl_)
        check("markdown prints both verdicts, the revision note and the post-hoc statement", "AFTER THE RESULTS WERE KNOWN" in mdl and "under the revised criteria" in mdl and "under the original criteria" in mdl and "Rate criteria: original (REVISION 1) and revised (REVISION 2)" in mdl
              and OWNER_DECISION_KO in mdl and "NOT A CRITERION" in mdl)
        check("read_outputs of a missing bag is None, not an exception", read_outputs(os.path.join(root, "nonexistent")) is None and delay_report(None, {1: 1.0}) is None)
        # ---- the CRIT hashes (tamper check): the recorded values match the blocks of this file; changing one number changes the hash of exactly that block
        src = open(os.path.abspath(__file__), encoding="utf-8").read()
        cc = crit_check()
        check("CRIT hashes: REVISION 1 %s and REVISION 2 %s are the recorded ones" % (CRIT_SHA16_RECORDED[1], CRIT_SHA16_RECORDED[2]), cc["unchanged"], json.dumps(cc["sha256_16_now"]))
        h1, h2 = crit_block_hash(src, "CRIT_R1"), crit_block_hash(src, "CRIT")
        t2 = src.replace('"a_period_p99_factor_of_nominal": 1.5,', '"a_period_p99_factor_of_nominal": 1.6,')
        t1 = src.replace('"a_period_p99_ms": 120.0, "a_period_p99_ms_logging": 130.0,', '"a_period_p99_ms": 125.0, "a_period_p99_ms_logging": 130.0,')
        t3 = src.replace("REVISIONS = 2\n", "REVISIONS = 3\n")
        check("tamper check: one changed number of CRIT changes its hash and not REVISION 1's; one changed number of CRIT_R1 changes only REVISION 1's; a change outside the blocks changes neither",
              crit_block_hash(t2, "CRIT") != h2 and crit_block_hash(t2, "CRIT_R1") == h1 and crit_block_hash(t1, "CRIT_R1") != h1 and crit_block_hash(t1, "CRIT") == h2 and crit_block_hash(t3, "CRIT") == h2 and crit_block_hash(t3, "CRIT_R1") == h1 and t1 != src and t2 != src and t3 != src)
        check("--crit-hash exits 0 when the hashes are the recorded ones", main(["--crit-hash"]) == 0)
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
    ap.add_argument("--crit-hash", action="store_true", help="print the sha256 prefixes of the CRIT blocks of this file (REVISION 1 and 2) and the recorded values")
    a = ap.parse_args(argv)
    if a.crit_hash:
        cc = crit_check()
        for k in (1, 2):
            print("REVISION %d CRIT body sha256 prefix: %s   recorded: %s   %s" % (k, cc["sha256_16_now"][k], cc["sha256_16_recorded"][k], "unchanged" if cc["sha256_16_now"][k] == cc["sha256_16_recorded"][k] else "CHANGED"))
        return 0 if cc["unchanged"] else 3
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
    print("wrote %s and %s; exit condition: %s under the revised criteria (REVISION 2), %s under the original criteria (REVISION 1)" % (out_md, out_json, rep["exit_condition"]["verdict"], rep["exit_condition_original"]["verdict"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
