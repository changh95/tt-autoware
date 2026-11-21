#!/usr/bin/env python3
"""phase2_report.py - report of a Phase 2 session (TensorRT vs TT closed loops, planning cycle, TT health, dummy scenes, GPU-hidden evidence).

Host python (numpy, no ROS). Reads a session directory written by phase2_matrix.sh (manifest.json + the run directories it names) and writes
report.md and report.json next to the manifest:

    phase2_report.py SESSION_DIR [--earlier-dir DIR] [--ds 0.25] [--out-md F] [--out-json F]
    phase2_report.py --selftest

Sections
  (a) closed-loop table per route / backend / repeat: ARRIVED, distance travelled, time, v_max, distance to the goal
  (b) trajectory similarity of the ego paths, TT versus TensorRT, per route and for every pair of runs, next to the same measure between two
      runs of the SAME backend (the run-to-run noise floor). Measures (ego position paths of drive_odom.csv, <= 5 Hz samples):
        hausdorff_m   symmetric Hausdorff distance of the two polylines
        mean_nn_m     mean nearest-point distance, both directions, each path resampled every --ds metres of arc length
        speed         speed (odometry) as a function of travelled distance on a 0.5 m grid: RMS and max |difference| (TT minus TensorRT), mean signed
        time to arrive  from the first motion (v > 0.2 m/s) to the first sample within 0.1 m of the final position, difference TT minus TensorRT
  (c) planning cycle: /planning/trajectory period p50/p95/p99/max and the fraction of cycles above 110 ms; the node's inference_time_ms and
      processing_time_ms median/p95/p99/max (drive.json; a rosbag next to the run, when there is one, fills what drive.json lacks).
      PRE-REGISTERED CRITERION "10 Hz kept": mean rate 10.0 +/- 0.2 Hz AND p99 period <= 120 ms AND zero client timeout lines in launch.log.
      When a drive.json has no p99 (runs made before 2026-11-21) the p99 is bounded by the period maximum: max <= 120 ms proves p99 <= 120 ms,
      otherwise the verdict is UNDETERMINED (never a guess).
  (d) TT health: launch.log counts (inference_status ERROR lines, "Inference failed" lines, client timeout lines, Up/Down transitions) and the
      server's own access log of the run (POST /predict count, non-200 count) from server_log_delta.txt
  (e) dummy scenes, TT versus TensorRT, next to the earlier numbers (docs/phase0/autoware.md and the 2026-11-20 obs_*.json reports)
  (f) GPU-hidden evidence of the tt runs (provenance.txt: no GPU device, no /dev/nvidia*, CUDA_VISIBLE_DEVICES empty; no CUDA errors in launch.log)
and the exit condition of Phase 2 (tt runs only): every chosen destination ARRIVED, 10 Hz kept, GPU hidden.
Exit-condition verdict precedence: FAIL if any tt run did not ARRIVE or any 10 Hz / GPU-hidden verdict is FAIL (a definite failure wins, also when
runs are missing or a run has no rate data); else INCOMPLETE if a route has fewer tt runs than expected; else UNDETERMINED if a criterion could
not be decided; else PASS.
"""
import argparse
import glob
import json
import math
import os
import re
import sqlite3
import statistics
import struct
import sys
import time

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("phase2_report.py needs numpy (python3 -c 'import numpy' fails here)")

PERIOD_HZ_TOL = 0.2
P99_LIMIT_MS = 120.0
OVER_MS = 110.0
TRAJ_TOPIC = "/planning/trajectory"
INF_SUFFIX = "diffusion_planner_node/debug/inference_time_ms"
PROC_SUFFIX = "diffusion_planner_node/debug/processing_time_ms"

# docs/phase0/autoware.md, "Dummy cars and pedestrians (obstacle scenarios)": Diffusion Planner on TensorRT (single runs, 2026-11-20)
DOCS_SCENES = {
    "none": "arrived, 33.5 s (stock planner 32.1 s)",
    "peds": "arrived; stopped or slowed to below 1 m/s, smallest gap 5.1 m (stock 5.2 m)",
    "cars": "no separate row in the doc (lead car and parked car are part of 'mixed')",
    "mixed": "arrived; 1.9 m clearance to the parked car, 4.7 m to a crossing pedestrian, no overlap (stock 2.0 m, 5.3 m)",
    "ped_block": "stopped 6.4 m before the pedestrian (stock 4.9 m)",
    "lead_slow": "followed at 5.1 m, stopped 0.3 m short of the goal and the route did not switch to ARRIVED (stock: ARRIVED)",
    "blocked": "drove into the car: overlap (-1.8 m, 211 samples), stopped with its front at the car's centre (stock stopped 4.9 m before it)",
    "traffic": "new in Phase 2 (RViz session, 10 roaming cars, short route: ARRIVED, no collision reported)",
}


# ================================================================================================================ metrics (unit tested)
def resample_path(x, y, ds):
    """polyline through (x, y) resampled every ds metres of arc length -> (xs, ys, length). Zero-length steps (a standing ego) collapse."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(d)])
    keep = np.concatenate([[True], d > 1e-9])
    xs, ys, ss = x[keep], y[keep], s[keep]
    length = float(ss[-1])
    if length <= 0.0 or len(ss) < 2:
        return xs[:1], ys[:1], 0.0
    n = max(2, int(math.ceil(length / ds)) + 1)
    sg = np.linspace(0.0, length, n)
    return np.interp(sg, ss, xs), np.interp(sg, ss, ys), length


def point_to_polyline(P, Q, chunk=256):
    """distance of every point of P (n, 2) to the polyline through Q (m, 2); a single point Q is a polyline of length 0"""
    if len(Q) == 1:
        return np.hypot(P[:, 0] - Q[0, 0], P[:, 1] - Q[0, 1])
    A, B = Q[:-1], Q[1:]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-18)
    out = np.empty(len(P))
    for i in range(0, len(P), chunk):
        p = P[i:i + chunk, None, :]
        t = np.clip(((p - A) * AB).sum(2) / L2, 0.0, 1.0)
        proj = A + t[..., None] * AB
        out[i:i + chunk] = np.sqrt(((p - proj) ** 2).sum(2)).min(1)
    return out


def polyline_vertices(x, y):
    """the vertices of the polyline through (x, y) without repeated points (a standing ego)"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    keep = np.concatenate([[True], np.hypot(np.diff(x), np.diff(y)) > 1e-9])
    return np.stack([x[keep], y[keep]], 1)


def path_similarity(xa, ya, xb, yb, ds=0.25, tail=3.0):
    """symmetric Hausdorff distance and mean nearest-point distance of two position paths. Distances are point to polyline (the original
    samples, not chords of a resampled copy). Hausdorff: over the vertices and the arc-length resampled points of both paths (so a sharp peak
    between two samples is not missed); mean and p95: over the points resampled every ds metres only, so a slow stretch does not weigh more.
    hausdorff_body_m: the same maximum over the resampled points that are more than `tail` metres before the end of their own path, so a
    difference in WHERE the vehicle comes to rest (a few decimetres along the route) does not hide how well the two paths agree before it."""
    PA, PB = polyline_vertices(xa, ya), polyline_vertices(xb, yb)
    rax, ray, la = resample_path(xa, ya, ds)
    rbx, rby, lb = resample_path(xb, yb, ds)
    RA, RB = np.stack([rax, ray], 1), np.stack([rbx, rby], 1)
    d_ra, d_rb = point_to_polyline(RA, PB), point_to_polyline(RB, PA)
    d_va, d_vb = point_to_polyline(PA, PB), point_to_polyline(PB, PA)
    haus = max(d_ra.max(), d_rb.max(), d_va.max(), d_vb.max())
    sa, sb = np.linspace(0.0, la, len(RA)), np.linspace(0.0, lb, len(RB))
    body = [d[s <= l - tail].max() for d, s, l in ((d_ra, sa, la), (d_rb, sb, lb)) if (s <= l - tail).any()]
    return {"hausdorff_m": float(haus), "hausdorff_body_m": float(max(body)) if body else None, "mean_nn_m": float((d_ra.mean() + d_rb.mean()) / 2.0),
            "p95_nn_m": float(np.percentile(np.concatenate([d_ra, d_rb]), 95)), "length_a_m": la, "length_b_m": lb, "length_diff_m": la - lb}


def speed_vs_distance(x, y, v):
    """(s, v) of the odometry samples as a strictly increasing function of the travelled distance (the first sample at every distinct s)"""
    x, y, v = (np.asarray(a, float) for a in (x, y, v))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    return s[keep], v[keep]


def speed_difference(a, b, step=0.5):
    """a, b = (x, y, v) arrays. Speed of a minus speed of b on a common grid of travelled distance up to the shorter path."""
    sa, va = speed_vs_distance(*a)
    sb, vb = speed_vs_distance(*b)
    top = min(sa[-1], sb[-1])
    if top <= 0:
        return {"rms_mps": None, "max_abs_mps": None, "mean_signed_mps": None, "compared_m": 0.0}
    g = np.arange(0.0, top + 1e-9, step)
    d = np.interp(g, sa, va) - np.interp(g, sb, vb)
    return {"rms_mps": float(np.sqrt((d ** 2).mean())), "max_abs_mps": float(np.abs(d).max()), "mean_signed_mps": float(d.mean()),
            "compared_m": float(top)}


def arrival_time(t, x, y, v, v_move=0.2, near=0.1):
    """seconds from the first motion (v > v_move) to the first sample within `near` metres of the final travelled distance"""
    t, x, y, v = (np.asarray(a, float) for a in (t, x, y, v))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    moving = np.nonzero(v > v_move)[0]
    if len(moving) == 0:
        return {"t_first_motion_s": None, "t_arrive_s": None, "path_length_m": float(s[-1])}
    i0 = int(moving[0])
    i1 = int(np.nonzero(s >= s[-1] - near)[0][0])
    return {"t_first_motion_s": float(t[i0]), "t_arrive_s": float(t[i1] - t[i0]), "path_length_m": float(s[-1])}


def pctl(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))] if vals else None


def is_arrived(drive):
    """criterion ARRIVED; drive.json files from before the criterion field existed (2026-11-20 runs): route state ARRIVED (3) at the end"""
    if not drive:
        return False
    if drive.get("criterion") is not None:
        return drive["criterion"] == "ARRIVED"
    return drive.get("route_state_final") == 3 and bool(drive.get("success"))


# ================================================================================================================ parsing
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


def load_odom(path):
    try:
        a = np.genfromtxt(path, delimiter=",", names=True)
    except (OSError, ValueError):
        return None
    if a.shape == () or len(a) < 3:
        return None
    return {"t": a["t_s"], "x": a["x"], "y": a["y"], "v": a["v_mps"]}


LAUNCH_PATTERNS = {
    "inference_status_error_lines": re.compile(r"inference_status.*\bERROR\b"),
    "inference_failed_lines": re.compile(r"Inference failed"),
    "client_timeout_lines": re.compile(r"Inference failed: tt: timeout|no reply within \d+ ms|tt_client\]: .*(timeout|timed out)"),
    "client_up_to_down": re.compile(r"Up -> Down"),
    "client_down_to_up": re.compile(r"Down -> Up"),
    "client_unknown_to_up": re.compile(r"Unknown -> Up"),
    "process_died_lines": re.compile(r"process has died"),
    "cuda_trouble_lines": re.compile(r"cudaError|CUDA error|Inference will be disabled|Model not loaded"),
}


def parse_launch_log(path):
    text = read_text(path)
    if text is None:
        return None
    out = {k: 0 for k in LAUNCH_PATTERNS}
    for line in text.splitlines():
        for k, rx in LAUNCH_PATTERNS.items():
            if rx.search(line):
                out[k] += 1
    out["lines"] = text.count("\n")
    return out


PREDICT_RX = re.compile(r'"POST /predict HTTP/[0-9.]+"\s+(\d{3})')
HEALTH_RX = re.compile(r'"GET /health HTTP/[0-9.]+"\s+(\d{3})')
TS_RX = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z")


def parse_server_delta(path):
    text = read_text(path)
    if text is None:
        return None
    codes, health, stamps = {}, 0, []
    for line in text.splitlines():
        m = PREDICT_RX.search(line)
        if m:
            codes[m.group(1)] = codes.get(m.group(1), 0) + 1
            ts = TS_RX.match(line)
            if ts:
                stamps.append(time.mktime(time.strptime(ts.group(1)[:19], "%Y-%m-%dT%H:%M:%S")) + float("0" + ts.group(1)[19:] if len(ts.group(1)) > 19 else 0))
        elif HEALTH_RX.search(line):
            health += 1
    n = sum(codes.values())
    out = {"post_predict": n, "post_predict_200": codes.get("200", 0), "post_predict_non200": n - codes.get("200", 0),
           "status_codes": codes, "get_health": health}
    if len(stamps) >= 2 and stamps[-1] > stamps[0]:
        out["predict_span_s"] = round(stamps[-1] - stamps[0], 2)
        out["predict_mean_hz"] = round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 3)
    return out


def parse_provenance(path):
    text = read_text(path)
    if text is None:
        return None
    out = {"gpu_line": None, "cuda_visible_devices": None, "nvidia_nodes": None, "baseline": None, "planner_line": None, "dds": None}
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
        if line.startswith("planner:"):
            out["planner_line"] = line
        if line.startswith("dds:"):
            out["dds"] = line
    return out


def read_bag_series(bag_dir, topic):
    """(timestamps s, values or None) of one topic of a rosbag2 sqlite3 bag; Float64 / Float64Stamped are decoded (CDR: 4-byte header)"""
    files = sorted(glob.glob(os.path.join(bag_dir, "*.db3")))
    if not files:
        return None
    ts, vals, ok_decode = [], [], True
    for fpath in files:
        try:
            con = sqlite3.connect("file:%s?mode=ro" % fpath, uri=True)
            row = con.execute("select id, type from topics where name = ?", (topic,)).fetchone()
            if row is None:
                con.close()
                continue
            tid, typ = row
            for stamp, blob in con.execute("select timestamp, data from messages where topic_id = ? order by timestamp", (tid,)):
                ts.append(stamp * 1e-9)
                if typ.endswith("/Float64") and len(blob) >= 12:
                    vals.append(struct.unpack_from("<d", blob, 4)[0])
                elif typ.endswith("/Float64Stamped") and len(blob) >= 20:
                    vals.append(struct.unpack_from("<d", blob, 12)[0])
                else:
                    ok_decode = False
            con.close()
        except sqlite3.Error:
            return None
    if not ts:
        return None
    return np.array(ts), (np.array(vals) if ok_decode and vals else None)


def period_stats_from_times(ts):
    ts = np.asarray(ts, float)
    if len(ts) < 3:
        return None
    dt = np.diff(ts) * 1e3
    span = ts[-1] - ts[0]
    span = float(span)
    return {"n": int(len(ts)), "wall_hz": round((len(ts) - 1) / span, 3), "period_ms_p50": round(float(np.percentile(dt, 50)), 2),
            "period_ms_p95": round(float(np.percentile(dt, 95)), 2), "period_ms_p99": round(float(np.percentile(dt, 99)), 2),
            "period_ms_max": round(float(dt.max()), 2), "n_over_110ms": int((dt > OVER_MS).sum()), "span_s": round(span, 2)}


def value_stats(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    if len(v) > 6:
        v = v[2:]       # the driver drops the first two samples as well
    return {"n": int(len(v)), "median": round(float(np.median(v)), 3), "p95": round(float(np.percentile(v, 95)), 3),
            "p99": round(float(np.percentile(v, 99)), 3), "max": round(float(v.max()), 3)}


# ================================================================================================================ criterion
def evaluate_10hz(rate, n_timeout_lines, is_tt=True):
    """pre-registered criterion: mean rate 10.0 +/- 0.2 Hz, p99 period <= 120 ms, zero client timeout lines. -> dict with a verdict"""
    out = {"mean_rate_hz": None, "mean_rate_ok": None, "p99_ms": None, "p99_source": None, "p99_ok": None, "over_110_fraction": None,
           "timeout_lines": n_timeout_lines, "timeouts_ok": None, "verdict": "UNDETERMINED", "notes": []}
    if not rate:
        out["notes"].append("no /planning/trajectory rate in drive.json")
        return out
    hz = rate.get("wall_hz")
    out["mean_rate_hz"] = hz
    out["mean_rate_ok"] = None if hz is None else bool(abs(hz - 10.0) <= PERIOD_HZ_TOL + 1e-9)
    n = rate.get("n")
    p99, pmax = rate.get("period_ms_p99"), rate.get("period_ms_max")
    if p99 is not None:
        out["p99_ms"], out["p99_source"], out["p99_ok"] = p99, "recorded", bool(p99 <= P99_LIMIT_MS)
    elif pmax is not None and pmax <= P99_LIMIT_MS:
        out["p99_ms"], out["p99_source"], out["p99_ok"] = pmax, "upper bound (p99 <= max)", True
        out["notes"].append("p99 not recorded; max %.1f ms <= %.0f ms proves it" % (pmax, P99_LIMIT_MS))
    else:
        out["notes"].append("p99 not recorded and max %s ms > %.0f ms: cannot decide" % (pmax, P99_LIMIT_MS))
    over = rate.get("n_over_110ms")
    if over is not None and n and n > 1:
        out["over_110_fraction"] = over / (n - 1)
    elif pmax is not None and pmax <= OVER_MS:
        out["over_110_fraction"] = 0.0
    if not is_tt:
        out["timeouts_ok"] = True
        out["notes"].append("TensorRT backend: no TT client, the timeout condition is vacuous")
    elif n_timeout_lines is None:
        out["notes"].append("no launch.log: timeout lines unknown")
    else:
        out["timeouts_ok"] = n_timeout_lines == 0
    parts = [out["mean_rate_ok"], out["p99_ok"], out["timeouts_ok"]]
    if any(p is False for p in parts):
        out["verdict"] = "FAIL"
    elif all(p is True for p in parts):
        out["verdict"] = "PASS"
    return out


def gpu_hidden_verdict(prov, launch):
    if prov is None:
        return {"verdict": "UNDETERMINED", "notes": ["no provenance.txt"]}
    notes, bad = [], False
    gpu_none = bool(prov.get("gpu_line")) and prov["gpu_line"].startswith("none")
    cvd_empty = prov.get("cuda_visible_devices") == ""
    nodes_none = prov.get("nvidia_nodes") == ""
    for name, ok in (("no GPU device (run.sh --no-gpu)", gpu_none), ("CUDA_VISIBLE_DEVICES empty in the container", cvd_empty),
                     ("no /dev/nvidia* in the container", nodes_none)):
        notes.append(("yes: " if ok else "NO: ") + name)
        bad = bad or not ok
    if launch is not None:
        n = launch.get("cuda_trouble_lines", 0)
        notes.append(("yes: " if n == 0 else "NO: ") + "no CUDA error / 'Inference will be disabled' / 'Model not loaded' lines in launch.log (%d)" % n)
    return {"verdict": "FAIL" if bad else "PASS", "gpu_line": prov.get("gpu_line"), "cuda_visible_devices": prov.get("cuda_visible_devices"),
            "nvidia_nodes": prov.get("nvidia_nodes"), "baseline": prov.get("baseline"), "notes": notes}


# ================================================================================================================ scenes
def scene_metrics(rep):
    if not rep:
        return None
    gaps = rep.get("min_gap_m") or {}
    car = (gaps.get("car") or {}).get("gap")
    ped = (gaps.get("pedestrian") or {}).get("gap")
    prof = rep.get("speed_profile_t_s_progress_m_v") or []
    still_s = first_stop = None
    if len(prof) >= 3:
        dts = [b[0] - a[0] for a, b in zip(prof, prof[1:]) if b[0] > a[0]]
        dt = statistics.median(dts) if dts else None
        slow = [p for p in prof if p[0] > 3.0 and p[2] < 0.1]
        if dt is not None:
            still_s = round(len(slow) * dt, 1)
        first_stop = round(slow[0][0], 1) if slow else None
    reason = rep.get("reason") or ""
    ego = rep.get("ego") or {}
    out = {"arrived": rep.get("arrived"), "reason": reason, "duration_s": rep.get("duration_s"), "max_progress_m": rep.get("max_progress_m"),
           "any_overlap": rep.get("any_overlap"), "min_gap_car_m": car, "min_gap_ped_m": ped,
           "stopped_before_goal": reason.startswith("stopped"), "max_speed_mps": ego.get("max_speed_mps"), "mean_speed_mps": ego.get("mean_speed_mps"),
           "min_speed_after_3s_mps": ego.get("min_speed_after_3s_mps"), "standing_s": still_s, "first_standing_t_s": first_stop,
           "exit": rep.get("exit"), "spawns": [e.get("spawn") for e in rep.get("events", []) if e.get("spawn")]}
    scene = rep.get("scene")
    if scene == "blocked":
        out["gap_to_blocker_m"] = car
    elif scene == "ped_block":
        out["gap_to_blocker_m"] = ped
    if rep.get("traffic"):
        out["traffic"] = {k: rep["traffic"].get(k) for k in ("cars_requested", "seed", "all_cars_up_before_drive", "collision_lines", "first_collision_lines")}
    return out


# ================================================================================================================ session loading
def find_dir(sdir, p):
    if p and os.path.isdir(p):
        return p
    if p:
        base = os.path.basename(p.rstrip("/"))
        for cand in [os.path.join(sdir, "runs", base)] + glob.glob(os.path.join(sdir, "scenes", "*", "stacks", base)):
            if os.path.isdir(cand):
                return cand
    return None


def final_records(manifest, stage):
    by = {}
    for r in manifest.get("runs", []):
        if r.get("stage") != stage:
            continue
        old = by.get(r["id"])
        good = r.get("status", "ok") in ("ok", "bad_result")
        if old is None or good or (r.get("attempt", 1) >= old.get("attempt", 1) and old.get("status") not in ("ok", "bad_result")):
            by[r["id"]] = r
    return list(by.values())


def loadavg_slice(sdir, t0, t1):
    text = read_text(os.path.join(sdir, "loadavg.txt"))
    if not text or t0 is None or t1 is None:
        return None
    v = []
    for line in text.splitlines():
        p = line.split()
        try:
            if t0 <= float(p[0]) <= t1:
                v.append(float(p[1]))
        except (ValueError, IndexError):
            pass
    return {"n": len(v), "mean_1min": round(statistics.mean(v), 2), "max_1min": max(v)} if v else None


def load_closed(sdir, rec):
    rd = find_dir(sdir, rec.get("run_dir"))
    d = {"id": rec.get("id"), "backend": rec.get("backend"), "route": rec.get("route"), "repeat": rec.get("repeat", 1), "status": rec.get("status", "ok"),
         "exit_code": rec.get("exit_code"), "label": rec.get("label"), "run_dir": rd or rec.get("run_dir"), "start_epoch": rec.get("start_epoch"),
         "end_epoch": rec.get("end_epoch"), "attempt": rec.get("attempt", 1), "reason": rec.get("reason")}
    if rd is None:
        d["missing"] = "run directory not found"
        d["rate"] = d["inference_ms"] = d["processing_ms"] = None
        d["criterion_10hz"] = evaluate_10hz(None, None, is_tt=(d["backend"] == "tt"))
        return d, None
    drive = read_json(os.path.join(rd, "drive.json"))
    d["drive"] = drive
    odom = load_odom(os.path.join(rd, "drive_odom.csv"))
    if odom is not None:
        d["arrival"] = arrival_time(odom["t"], odom["x"], odom["y"], odom["v"])
    dlog = read_text(os.path.join(rd, "drive.log")) or ""
    m = re.search(r"route ARRIVED after ([0-9.]+) s, ([0-9.]+) m", dlog)
    if m:
        d["route_arrived_after_s"], d["route_arrived_distance_m"] = float(m.group(1)), float(m.group(2))
    d["launch"] = parse_launch_log(os.path.join(rd, "launch.log"))
    d["provenance"] = parse_provenance(os.path.join(rd, "provenance.txt"))
    d["server"] = parse_server_delta(os.path.join(rd, "server_log_delta.txt"))
    d["server_counts"] = (read_text(os.path.join(rd, "server_log_counts.txt")) or "").strip() or None
    d["load"] = loadavg_slice(sdir, rec.get("start_epoch"), rec.get("end_epoch"))
    # planning cycle: drive.json first, the bag fills what is missing
    rs = ((drive or {}).get("rate_stats") or {}).get(TRAJ_TOPIC)
    ts = ((drive or {}).get("timing_stats") or {})
    inf = next((v for k, v in ts.items() if k.endswith(INF_SUFFIX)), None)
    proc = next((v for k, v in ts.items() if k.endswith(PROC_SUFFIX)), None)
    d["cycle_source"] = "drive.json"
    bag = os.path.join(rd, "bag")
    if os.path.isdir(bag):
        if rs is None or "period_ms_p99" not in rs:
            tr = read_bag_series(bag, TRAJ_TOPIC)
            st = period_stats_from_times(tr[0]) if tr is not None else None
            if st:
                rs = st      # a consistent set from one source: the bag's receive times, route set to recorder stop
                d["cycle_source"] = "bag (periods of the /planning/trajectory messages, route set to recorder stop)"
        for suffix, slot in ((INF_SUFFIX, "inf"), (PROC_SUFFIX, "proc")):
            cur = inf if slot == "inf" else proc
            if cur is None or "p99" not in cur:
                series = read_bag_series(bag, "/planning/trajectory_generator/neural_network_based_planner/" + suffix)
                if series is not None and series[1] is not None:
                    if slot == "inf":
                        inf = value_stats(series[1])
                    else:
                        proc = value_stats(series[1])
    d["rate"], d["inference_ms"], d["processing_ms"] = rs, inf, proc
    d["criterion_10hz"] = evaluate_10hz(rs, None if d["launch"] is None else d["launch"]["client_timeout_lines"], is_tt=(d["backend"] == "tt"))
    if d["backend"] == "tt":
        d["gpu_hidden"] = gpu_hidden_verdict(d["provenance"], d["launch"])
    return d, odom


def route_pairs(runs, odoms, ds):
    """all pairs of runs of one route: cross-backend (tt vs tensorrt) and same-backend (noise floor)"""
    pairs = []
    ids = [r for r in runs if odoms.get(r["id"]) is not None]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if a["backend"] == b["backend"]:
                kind = "same_" + a["backend"]
                x, y = a, b
            else:
                kind = "cross"
                x, y = (a, b) if a["backend"] == "tt" else (b, a)       # x = tt, y = tensorrt: differences are tt minus tensorrt
            oa, ob = odoms[x["id"]], odoms[y["id"]]
            sim = path_similarity(oa["x"], oa["y"], ob["x"], ob["y"], ds)
            sp = speed_difference((oa["x"], oa["y"], oa["v"]), (ob["x"], ob["y"], ob["v"]))
            ta, tb = x.get("arrival") or {}, y.get("arrival") or {}
            dt = None if ta.get("t_arrive_s") is None or tb.get("t_arrive_s") is None else ta["t_arrive_s"] - tb["t_arrive_s"]
            both = all(is_arrived(r.get("drive")) for r in (x, y))
            pairs.append({"route": x["route"], "kind": kind, "a": x["id"], "b": y["id"], "repeat_a": x["repeat"], "repeat_b": y["repeat"],
                          "matched_repeat": x["repeat"] == y["repeat"], "both_arrived": both, **sim,
                          "speed_rms_mps": sp["rms_mps"], "speed_max_abs_mps": sp["max_abs_mps"], "speed_mean_signed_mps": sp["mean_signed_mps"],
                          "t_arrive_diff_s": dt})
    return pairs


def summarize_pairs(pairs):
    """per route: cross-backend versus the run-to-run noise floor (only pairs with both runs ARRIVED)"""
    out = {}
    for route in sorted({p["route"] for p in pairs}):
        ps = [p for p in pairs if p["route"] == route and p["both_arrived"]]
        cross = [p for p in ps if p["kind"] == "cross"]
        noise = [p for p in ps if p["kind"].startswith("same_")]

        def agg(group, key):
            vals = [p[key] for p in group if p.get(key) is not None]
            return None if not vals else {"n": len(vals), "min": min(vals), "median": statistics.median(vals), "max": max(vals)}
        row = {"cross_pairs": len(cross), "noise_pairs": len(noise)}
        for key in ("hausdorff_m", "hausdorff_body_m", "mean_nn_m", "speed_rms_mps", "speed_max_abs_mps", "t_arrive_diff_s"):
            row["cross_" + key], row["noise_" + key] = agg(cross, key), agg([dict(p, **{key: abs(p[key])}) if (key == "t_arrive_diff_s" and p.get(key) is not None) else p for p in noise], key)
        cm, nm = row.get("cross_hausdorff_m"), row.get("noise_hausdorff_m")
        row["cross_max_within_noise_max_hausdorff"] = None if not cm or not nm else cm["max"] <= nm["max"]
        out[route] = row
    return out


# ================================================================================================================ formatting
def fnum(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    return ("%." + str(nd) + "f") % x


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    return "\n".join(out)


def utc(epoch):
    return "-" if epoch is None else time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(epoch))


# ================================================================================================================ report
def arrival_state(r):
    """True: ARRIVED. False: did not arrive. None: unknown (run directory missing and the manifest does not say it did not arrive:
    the orchestrator records status ok only for an ARRIVED run and bad_result for a run that drove and did not arrive)."""
    if r.get("drive") is None and r.get("missing"):
        return False if r.get("status") == "bad_result" else None
    return is_arrived(r.get("drive"))


def exit_condition(tt, routes, expected):
    """Exit-condition verdict over the tt closed runs that have a result (runs without a result are not in `tt`).
    Precedence: a definite failure wins over everything else. FAIL if any tt run did not ARRIVE, any 10 Hz verdict is FAIL or any GPU-hidden
    verdict is FAIL (a run that never produced a trajectory has no rate data, that is a failure and not an undetermined case);
    else INCOMPLETE if a route has fewer tt runs than expected (or no tt run at all); else UNDETERMINED if any 10 Hz or GPU-hidden verdict
    is UNDETERMINED; else PASS."""
    ec = {"routes": {}, "tt_runs": len(tt), "failures": []}
    undetermined, incomplete = [], []
    for route in routes:
        rr = [r for r in tt if r["route"] == route]
        exp = expected.get(route, len(rr))
        verdicts = lambda key: [((r.get(key) or {}).get("verdict")) for r in rr]
        states = [arrival_state(r) for r in rr]
        arrived, arrival_unknown = states.count(True), states.count(None)
        hz_v, gpu_v = verdicts("criterion_10hz"), verdicts("gpu_hidden")
        hz, hz_und, hz_fail = hz_v.count("PASS"), hz_v.count("UNDETERMINED"), hz_v.count("FAIL")
        gpu, gpu_und, gpu_fail = gpu_v.count("PASS"), gpu_v.count("UNDETERMINED") + sum(1 for v in gpu_v if v is None), gpu_v.count("FAIL")
        ok = len(rr) >= exp and arrived == len(rr) and hz == len(rr) and gpu == len(rr) and len(rr) > 0
        ec["routes"][route] = {"expected_runs": exp, "tt_runs": len(rr), "arrived": arrived, "arrival_unknown": arrival_unknown, "ten_hz_pass": hz, "ten_hz_undetermined": hz_und,
                               "ten_hz_fail": hz_fail, "gpu_hidden_pass": gpu, "gpu_hidden_undetermined": gpu_und, "gpu_hidden_fail": gpu_fail, "ok": ok}
        if states.count(False):
            ec["failures"].append("route %s: %d of %d tt runs did not ARRIVE" % (route, states.count(False), len(rr)))
        if arrival_unknown:
            undetermined.append("route %s: arrival unknown in %d tt runs (run directory not found)" % (route, arrival_unknown))
        if hz_fail:
            ec["failures"].append("route %s: 10 Hz criterion FAIL in %d of %d tt runs" % (route, hz_fail, len(rr)))
        if gpu_fail:
            ec["failures"].append("route %s: GPU-hidden check FAIL in %d of %d tt runs" % (route, gpu_fail, len(rr)))
        if len(rr) < exp or not rr:
            incomplete.append("route %s: %d of %d expected tt runs have a result" % (route, len(rr), exp))
        if hz_und:
            undetermined.append("route %s: 10 Hz criterion undetermined in %d tt runs" % (route, hz_und))
        if gpu_und:
            undetermined.append("route %s: GPU-hidden check undetermined in %d tt runs" % (route, gpu_und))
    if not tt and not incomplete:
        incomplete.append("no tt run has a result")
    if ec["failures"]:
        ec["verdict"] = "FAIL"
    elif incomplete:
        ec["verdict"] = "INCOMPLETE"
    elif undetermined:
        ec["verdict"] = "UNDETERMINED"
    else:
        ec["verdict"] = "PASS"
    ec["incomplete"], ec["undetermined"] = incomplete, undetermined
    return ec


def build_report(sdir, earlier_dir, ds):
    manifest = read_json(os.path.join(sdir, "manifest.json"))
    if manifest is None:
        sys.exit("no manifest.json in %s" % sdir)
    rep = {"session": manifest.get("session"), "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session_dir": sdir,
           "created_utc": manifest.get("created_utc"), "frozen_scripts": manifest.get("frozen_scripts"), "settings": manifest.get("settings"),
           "host": manifest.get("host"), "deviations": manifest.get("deviations", []), "tt_url": manifest.get("tt_url"),
           "fake_server": manifest.get("fake_server")}
    rep["preflight"] = read_json(os.path.join(sdir, "preflight.json"))

    closed_recs = final_records(manifest, "closed")
    closed, odoms = [], {}
    for rec in closed_recs:
        d, odom = load_closed(sdir, rec)
        closed.append(d)
        odoms[d["id"]] = odom
    order = {"short": 0, "medium": 1, "long": 2}
    closed.sort(key=lambda r: (order.get(r["route"], 9), r["repeat"], r["backend"] != "tensorrt"))
    rep["closed"] = closed

    pairs = []
    for route in sorted({r["route"] for r in closed}, key=lambda x: order.get(x, 9)):
        pairs += route_pairs([r for r in closed if r["route"] == route], odoms, ds)
    rep["pairs"], rep["pair_summary"] = pairs, summarize_pairs(pairs)

    scenes = []
    for rec in final_records(manifest, "scenes"):
        rd = find_dir(sdir, rec.get("run_dir"))
        report_path = rec.get("result_file") or ""
        if report_path and not os.path.exists(report_path):
            report_path = os.path.join(sdir, "scenes", rec.get("backend", ""), "obs_%s_%s.json" % (rec.get("backend"), rec.get("scene")))
        r = read_json(report_path) if report_path else None
        scenes.append({"id": rec["id"], "backend": rec.get("backend"), "scene": rec.get("scene"), "status": rec.get("status"), "exit_code": rec.get("exit_code"),
                       "run_dir": rd or rec.get("run_dir"), "report": report_path or None, "metrics": scene_metrics(r),
                       "launch": parse_launch_log(os.path.join(rd, "launch.log")) if rd else None,
                       "server": parse_server_delta(os.path.join(rd, "server_log_delta.txt")) if rd else None,
                       "provenance": parse_provenance(os.path.join(rd, "provenance.txt")) if rd else None})
    rep["scenes"] = scenes
    earlier = {}
    for sc in DOCS_SCENES:
        r = read_json(os.path.join(earlier_dir, "obs_diffusion_planner_%s.json" % sc)) if earlier_dir else None
        if r:
            earlier[sc] = scene_metrics(r)
    rep["scenes_earlier_tensorrt"] = earlier
    rep["scenes_earlier_docs"] = DOCS_SCENES

    # exit condition: tt closed runs
    tt = [r for r in closed if r["backend"] == "tt" and r["status"] in ("ok", "bad_result")]       # runs without a result (infra_failed, interrupted) do not count
    expected = {}
    st = manifest.get("settings") or {}
    for kv in (st.get("repeats") or "").split(","):
        if "=" in kv:
            expected[kv.split("=")[0]] = int(kv.split("=")[1])
    routes = (st.get("routes") or "").split() or sorted({r["route"] for r in tt}, key=lambda x: order.get(x, 9))
    ec = exit_condition(tt, routes, expected)
    rep["exit_condition"] = ec
    rep["inventory"] = [{k: r.get(k) for k in ("id", "attempt", "stage", "status", "exit_code", "reason", "run_dir", "start_epoch", "end_epoch", "label",
                                              "load1_before", "load1_after", "scene_rc")} for r in manifest.get("runs", [])]
    return rep


def md_report(rep):
    L = []
    w = L.append
    w("# Phase 2 report: session %s" % rep["session"])
    w("")
    w("Generated %s by `phase2_report.py` from `%s`. Scripts of the session (frozen copy): `%s`." % (rep["generated_utc"], rep["session_dir"], rep.get("frozen_scripts")))
    if rep.get("fake_server"):
        w("")
        w("**REHEARSAL: the TT server of this session was the FAKE server (a fixed replayed response), not the chip. No number below is a Phase 2 result.**")
    if rep.get("deviations"):
        w("")
        w("Recorded deviations:")
        for d in rep["deviations"]:
            w("- " + d)
    pf = rep.get("preflight")
    if pf:
        w("")
        w("Preflight (%s): %s" % (pf.get("time_utc"), "ok" if pf.get("ok") else "FAILED"))
        for c in pf.get("checks", []):
            w("- %s `%s`: %s" % (c["status"], c["name"], c["detail"]))
    ec = rep["exit_condition"]
    w("")
    w("## Exit condition (tt runs: destinations completed, 10 Hz kept, GPU hidden): **%s**" % ec["verdict"])
    w("")
    w("Precedence: FAIL (a definite failure: a tt run did not ARRIVE, 10 Hz FAIL, GPU-hidden FAIL) over INCOMPLETE (fewer tt runs than expected) over UNDETERMINED (a criterion could not be decided) over PASS.")
    reasons = [("FAIL", ec.get("failures")), ("INCOMPLETE", ec.get("incomplete")), ("UNDETERMINED", ec.get("undetermined"))]
    for label, items in reasons:
        for it in items or []:
            w("- %s: %s" % (label, it))
    w("")
    w(table(["route", "tt runs (expected)", "ARRIVED", "10 Hz kept", "10 Hz FAIL", "10 Hz undetermined", "GPU hidden", "GPU-hidden FAIL", "ok"],
            [[k, "%d (%d)" % (v["tt_runs"], v["expected_runs"]), v["arrived"], v["ten_hz_pass"], v["ten_hz_fail"], v["ten_hz_undetermined"], v["gpu_hidden_pass"], v["gpu_hidden_fail"], fnum(v["ok"])]
             for k, v in ec["routes"].items()]))
    # (a)
    w("")
    w("## (a) Closed loops")
    w("")
    rows = []
    for r in rep["closed"]:
        d = r.get("drive") or {}
        ar = r.get("arrival") or {}
        rows.append([r["route"], r["backend"], "r%s" % r["repeat"], d.get("criterion") or ("ARRIVED (legacy drive.json)" if is_arrived(d) else r.get("status")), fnum(d.get("travelled_m")), fnum(d.get("drive_s"), 1),
                     fnum(r.get("route_arrived_after_s"), 1), fnum(ar.get("t_arrive_s"), 1), fnum(d.get("v_max_mps")), fnum(d.get("distance_to_goal_m")),
                     r.get("status"), r.get("exit_code")])
    w(table(["route", "backend", "rep", "criterion", "travelled m", "drive s", "ARRIVED after s (driver)", "t_arrive s (odometry)", "v_max m/s", "goal dist m", "run status", "rc"], rows))
    w("")
    w("`drive s` includes the 3 s the driver keeps sampling after ARRIVED; `t_arrive` is the odometry-based time from the first motion to the final position; missing runs: see the inventory.")
    # (b)
    w("")
    w("## (b) Trajectory similarity, TT versus TensorRT")
    w("")
    w("Ego position paths from drive_odom.csv (point-to-polyline distances, resampled every %.2f m). Speed difference is TT minus TensorRT as a function of travelled distance. "
      "The same measures between two runs of the SAME backend are the run-to-run noise floor. Summary rows use only pairs where both runs ARRIVED." % rep.get("ds", 0.25))
    w("")
    if rep["pair_summary"]:
        rows = []
        for route, s in rep["pair_summary"].items():
            def mm(x, nd=3):
                return "-" if not x else "%s / %s / %s" % (fnum(x["min"], nd), fnum(x["median"], nd), fnum(x["max"], nd))
            rows.append([route, s["cross_pairs"], s["noise_pairs"], mm(s.get("cross_hausdorff_m")), mm(s.get("noise_hausdorff_m")), mm(s.get("cross_mean_nn_m")),
                         mm(s.get("noise_mean_nn_m")), mm(s.get("cross_hausdorff_body_m")), mm(s.get("noise_hausdorff_body_m")), mm(s.get("cross_speed_rms_mps")), mm(s.get("noise_speed_rms_mps")), mm(s.get("cross_t_arrive_diff_s"), 2),
                         fnum(s.get("cross_max_within_noise_max_hausdorff"))])
        w(table(["route", "cross pairs", "noise pairs", "Hausdorff m cross (min/med/max)", "Hausdorff m noise", "mean NN m cross", "mean NN m noise",
                 "Hausdorff m before the last 3 m, cross", "same, noise", "speed RMS m/s cross", "speed RMS m/s noise", "t_arrive diff s cross (tt-trt)", "cross max <= noise max (Hausdorff)"], rows))
    else:
        w("No pair with both runs ARRIVED and a drive_odom.csv.")
    w("")
    rows = [[p["route"], p["kind"], "%s r%s" % (p["a"].split(":")[1], p["repeat_a"]), "%s r%s" % (p["b"].split(":")[1] if ":" in p["b"] else p["b"], p["repeat_b"]),
             fnum(p["matched_repeat"]), fnum(p["both_arrived"]), fnum(p["hausdorff_m"], 3), fnum(p["hausdorff_body_m"], 3), fnum(p["mean_nn_m"], 3), fnum(p["p95_nn_m"], 3), fnum(p["length_diff_m"], 2),
             fnum(p["speed_rms_mps"], 3), fnum(p["speed_max_abs_mps"], 3), fnum(p["speed_mean_signed_mps"], 3), fnum(p["t_arrive_diff_s"], 2)] for p in rep["pairs"]]
    if rows:
        w(table(["route", "kind", "run a", "run b", "same repeat #", "both ARRIVED", "Hausdorff m", "Hausdorff m before the last 3 m", "mean NN m", "p95 NN m", "length diff m", "speed RMS m/s",
                 "speed max m/s", "speed mean signed m/s", "t_arrive diff s"], rows))
    # (c)
    w("")
    w("## (c) Planning cycle")
    w("")
    w("Criterion \"10 Hz kept\" (pre-registered): mean rate 10.0 +/- 0.2 Hz, p99 period <= 120 ms, zero client timeout lines in launch.log. Periods are arrival "
      "times of /planning/trajectory seen by the driver (wall clock); `inference_time_ms` is the whole infer() (tt: npz encoding, server round trip, decoding), "
      "`processing_time_ms` the whole node cycle.")
    w("")
    rows = []
    for r in rep["closed"]:
        rt, c = r.get("rate") or {}, r["criterion_10hz"]
        inf, pr = r.get("inference_ms") or {}, r.get("processing_ms") or {}
        rows.append([r["route"], r["backend"], "r%s" % r["repeat"], "bag" if r.get("cycle_source", "").startswith("bag") else "drive", fnum(rt.get("wall_hz"), 3), fnum(rt.get("period_ms_p50"), 1), fnum(rt.get("period_ms_p95"), 1),
                     fnum(c["p99_ms"], 1) + ("" if c["p99_source"] in (None, "recorded") else "*"), fnum(rt.get("period_ms_max"), 1),
                     "-" if c["over_110_fraction"] is None else "%.2f %%" % (100 * c["over_110_fraction"]),
                     "%s / %s / %s / %s" % tuple(fnum(inf.get(k), 1) for k in ("median", "p95", "p99", "max")),
                     "%s / %s / %s / %s" % tuple(fnum(pr.get(k), 1) for k in ("median", "p95", "p99", "max")),
                     fnum(c["timeout_lines"]) if c["timeout_lines"] is not None else "-", c["verdict"]])
    w(table(["route", "backend", "rep", "src", "rate Hz", "period p50 ms", "p95", "p99", "max", "> 110 ms", "inference ms med/p95/p99/max", "processing ms med/p95/p99/max",
             "timeout lines", "10 Hz kept"], rows))
    w("")
    w("`src` = where the period statistics come from: the driver (drive.json) or, for older runs that have a rosbag, the bag's receive times. `*` p99 not recorded by that run: shown value is the period maximum, an upper bound of the p99. `-` = not available.")
    notes = sorted({n for r in rep["closed"] for n in r["criterion_10hz"]["notes"]})
    for n in notes:
        w("- " + n)
    # (d)
    w("")
    w("## (d) TT health during the runs")
    w("")
    rows = []
    for r in rep["closed"]:
        if r["backend"] != "tt":
            continue
        lg, sv = r.get("launch") or {}, r.get("server") or {}
        rows.append([r["route"], "r%s" % r["repeat"], fnum(lg.get("inference_status_error_lines")) if lg else "-", fnum(lg.get("inference_failed_lines")) if lg else "-",
                     fnum(lg.get("client_timeout_lines")) if lg else "-", "%s / %s / %s" % (lg.get("client_unknown_to_up", "-"), lg.get("client_up_to_down", "-"), lg.get("client_down_to_up", "-")),
                     fnum(sv.get("post_predict")) if sv else "-", fnum(sv.get("post_predict_non200")) if sv else "-", fnum(sv.get("predict_mean_hz"), 2) if sv else "-",
                     "%s / %s" % tuple(re.search(r"before=(\d+) after=(\d+)", r["server_counts"]).groups()) if r.get("server_counts") and re.search(r"before=(\d+) after=(\d+)", r["server_counts"]) else "-"])
    w(table(["route", "rep", "inference_status ERROR lines", "'Inference failed' lines", "client timeout lines", "Unknown->Up / Up->Down / Down->Up", "server POST /predict",
             "non-200", "server mean Hz", "server log lines (before/after)"], rows) if rows else "No tt run.")
    w("")
    w("launch.log lines are the node's throttled WARN/INFO lines (a repeated failure is logged once per throttle window): they prove the presence of a problem, not its count. "
      "The server columns come from `docker logs` between the start and the end of the run (the orchestrator keeps the lines in `server_log_delta.txt`); they include the planner cycles before the "
      "engage and after the arrival, so they exceed the number of cycles of the drive window.")
    # (e)
    w("")
    w("## (e) Dummy scenes, TT versus TensorRT")
    w("")
    w("Gaps are footprint-rectangle approximations (ego 3.79 m ahead / 1.1 m behind base_link, half width 0.95 m); gap < 0 = overlap; the simulator has no collision model. "
      "`earlier` = the 2026-11-20 TensorRT run (obs_diffusion_planner_<scene>.json) and the sentence of docs/phase0/autoware.md.")
    w("")
    by = {}
    for s in rep["scenes"]:
        by.setdefault(s["scene"], {})[s["backend"]] = s
    rows = []
    sc_order = list(DOCS_SCENES)
    for sc in sorted(by, key=lambda x: sc_order.index(x) if x in sc_order else 99):
        for b in ("tensorrt", "tt", "stock"):
            s = by[sc].get(b)
            if s is None:
                continue
            m = s.get("metrics") or {}
            tr = m.get("traffic") or {}
            rows.append([sc, b, fnum(m.get("arrived")) if m else s["status"], fnum(m.get("any_overlap")) if m else "-", fnum(m.get("min_gap_car_m")), fnum(m.get("min_gap_ped_m")),
                         ("stopped at s=%s m" % fnum(m.get("max_progress_m"), 1)) if m.get("stopped_before_goal") else ("no" if m else "-"),
                         fnum(m.get("gap_to_blocker_m")), "%s / %s / %s" % (fnum(m.get("max_speed_mps"), 1), fnum(m.get("mean_speed_mps"), 1), fnum(m.get("min_speed_after_3s_mps"), 1)),
                         fnum(m.get("standing_s"), 1), fnum(m.get("duration_s"), 1), ("%s collision line(s), cars up: %s" % (tr.get("collision_lines"), fnum(tr.get("all_cars_up_before_drive")))) if tr else "-"])
    w(table(["scene", "backend", "arrived", "overlap", "min gap car m", "min gap ped m", "stopped before goal", "stopping gap to blocker m", "speed max / mean / min after 3 s m/s",
             "standing s (v<0.1, t>3 s)", "duration s", "traffic"], rows) if rows else "No scene run in this session.")
    w("")
    rows = []
    for sc in sc_order:
        e = rep["scenes_earlier_tensorrt"].get(sc)
        if e is None and sc not in rep["scenes_earlier_docs"]:
            continue
        e = e or {}
        rows.append([sc, "-" if not e else "%s; overlap %s; gap car %s ped %s; stopped %s; %s s" % (fnum(e.get("arrived")), fnum(e.get("any_overlap")), fnum(e.get("min_gap_car_m")),
                     fnum(e.get("min_gap_ped_m")), fnum(e.get("stopped_before_goal")), fnum(e.get("duration_s"), 1)), rep["scenes_earlier_docs"].get(sc, "-")])
    w(table(["scene", "earlier TensorRT run (obs_diffusion_planner_<scene>.json)", "docs/phase0/autoware.md"], rows))
    rows = []
    for sc in rep["scenes"]:
        if sc["backend"] != "tt":
            continue
        lg, sv = sc.get("launch") or {}, sc.get("server") or {}
        rows.append([sc["scene"], fnum(lg.get("inference_failed_lines")) if lg else "-", fnum(lg.get("client_timeout_lines")) if lg else "-",
                     fnum(lg.get("inference_status_error_lines")) if lg else "-", fnum(sv.get("post_predict")) if sv else "-", fnum(sv.get("post_predict_non200")) if sv else "-"])
    if rows:
        w("")
        w("TT health during the tt scene runs (same sources as section (d); an 'Inference failed' line here means the planner got no trajectory for a cycle, for example because the server's answer did not match the scene):")
        w("")
        w(table(["scene", "'Inference failed' lines", "client timeout lines", "inference_status ERROR lines", "server POST /predict", "non-200"], rows))
    # (f)
    w("")
    w("## (f) GPU hidden (tt runs)")
    w("")
    rows = []
    for r in rep["closed"]:
        if r["backend"] == "tt":
            g = r.get("gpu_hidden") or {}
            rows.append(["closed " + r["route"] + " r%s" % r["repeat"], g.get("verdict", "-"), g.get("gpu_line") or "-", "[%s]" % g.get("cuda_visible_devices") if g.get("cuda_visible_devices") is not None else "-",
                         "[%s]" % g.get("nvidia_nodes") if g.get("nvidia_nodes") is not None else "-", (g.get("baseline") or "-")[:70]])
    for s in rep["scenes"]:
        if s["backend"] == "tt":
            g = gpu_hidden_verdict(s.get("provenance"), s.get("launch"))
            rows.append(["scene " + str(s["scene"]), g["verdict"], g.get("gpu_line") or "-", "[%s]" % g.get("cuda_visible_devices") if g.get("cuda_visible_devices") is not None else "-",
                         "[%s]" % g.get("nvidia_nodes") if g.get("nvidia_nodes") is not None else "-", (g.get("baseline") or "-")[:70]])
    w(table(["run", "verdict", "gpu (provenance)", "CUDA_VISIBLE_DEVICES in container", "/dev/nvidia* in container", "baseline line"], rows) if rows else "No tt run.")
    # inventory
    w("")
    w("## Run inventory (manifest)")
    w("")
    rows = [[i["id"], i.get("attempt"), i.get("status"), i.get("exit_code"), utc(i.get("start_epoch")), ("%.0f" % (i["end_epoch"] - i["start_epoch"])) if i.get("end_epoch") and i.get("start_epoch") else "-",
             "%s -> %s" % (fnum(i.get("load1_before")), fnum(i.get("load1_after"))), (i.get("reason") or "")[:110]] for i in rep["inventory"]]
    w(table(["id", "attempt", "status", "rc", "start", "s", "load1 before -> after", "reason"], rows))
    loads = [r["load"] for r in rep["closed"] if r.get("load")]
    if loads:
        w("")
        w("Host 1-min load during the closed-loop runs (loadavg.txt samples): mean of means %.2f, maximum %.2f." % (statistics.mean(x["mean_1min"] for x in loads), max(x["max_1min"] for x in loads)))
    w("")
    w("## Method notes")
    w("")
    w("- A run counts as a RESULT when it drove (drive.json has driving data); a run that did not arrive is a result, not a failure of the orchestrator. Runs without a result are in the inventory.")
    w("- Pairs and the noise floor use only ARRIVED runs; with one run per backend (the long route) there is no noise floor.")
    w("- Hausdorff is a maximum, so it is sensitive to where the vehicle comes to rest: two runs that stop a few decimetres apart show that difference as their Hausdorff distance. "
      "The column 'before the last 3 m' leaves the last 3 m of each path out (distances are still taken to the whole other path); the mean nearest-point distance is the robust companion.")
    w("- Odometry is sampled at <= 5 Hz; path distances use point-to-segment distances so the sampling does not add error beyond the chord-to-curve difference.")
    return "\n".join(L) + "\n"


# ================================================================================================================ self test
def selftest():
    import unittest

    class T(unittest.TestCase):
        def test_parallel_lines(self):
            x = np.concatenate([[0.0], np.sort(np.random.RandomState(1).uniform(0, 100, 40)), [100.0]])
            s = path_similarity(x, 0 * x, x, 0 * x + 0.5, 0.25)
            self.assertAlmostEqual(s["hausdorff_m"], 0.5, places=9)
            self.assertAlmostEqual(s["mean_nn_m"], 0.5, places=9)

        def test_tail_dominates_hausdorff(self):
            xa = np.linspace(0, 100, 201)
            xb = np.linspace(0, 110, 221)
            s = path_similarity(xa, 0 * xa, xb, 0 * xb, 0.25)
            self.assertAlmostEqual(s["hausdorff_m"], 10.0, places=6)
            self.assertAlmostEqual(s["mean_nn_m"], (0.0 + 10 * 10 / 2 / 110) / 2, delta=0.01)
            self.assertAlmostEqual(s["length_diff_m"], -10.0, places=6)

        def test_bump(self):
            xa = np.linspace(0, 100, 401)
            ya = 0 * xa
            yb = np.clip(1.0 - np.abs(xa - 50) / 10.0, 0, None)       # triangular bump of height 1 m at x = 50
            s = path_similarity(xa, ya, xa, yb, 0.25)
            self.assertAlmostEqual(s["hausdorff_m"], 1.0, places=9)
            self.assertLess(s["mean_nn_m"], 0.1)

        def test_body_hausdorff_ignores_the_stop_position(self):
            xa = np.linspace(0, 100.0, 401)
            xb = np.linspace(0, 100.2, 402)
            s = path_similarity(xa, 0 * xa, xb, 0 * xb, 0.25)
            self.assertAlmostEqual(s["hausdorff_m"], 0.2, places=6)
            self.assertAlmostEqual(s["hausdorff_body_m"], 0.0, places=9)
            yb = 0 * xb + 0.5
            self.assertAlmostEqual(path_similarity(xa, 0 * xa, xb, yb, 0.25)["hausdorff_body_m"], 0.5, places=9)

        def test_standing_samples_collapse(self):
            x = np.array([0, 0, 0, 1, 2, 3, 3, 3], float)
            s = path_similarity(x, 0 * x, np.array([0.0, 3.0]), np.array([0.0, 0.0]), 0.25)
            self.assertAlmostEqual(s["hausdorff_m"], 0.0, places=9)

        def test_speed_constant_and_ramp(self):
            x = np.linspace(0, 100, 201)
            a = (x, 0 * x, 0 * x + 4.0)
            b = (x, 0 * x + 7.0, 0 * x + 3.5)
            d = speed_difference(a, b)
            self.assertAlmostEqual(d["rms_mps"], 0.5, places=9)
            self.assertAlmostEqual(d["max_abs_mps"], 0.5, places=9)
            self.assertAlmostEqual(d["mean_signed_mps"], 0.5, places=9)
            r = speed_difference((x, 0 * x, x / 10.0), (x, 0 * x, 0 * x))
            self.assertAlmostEqual(r["rms_mps"], math.sqrt(100.0 / 3.0), delta=0.01)
            self.assertAlmostEqual(r["max_abs_mps"], 10.0, places=9)
            self.assertAlmostEqual(speed_difference(b, a)["mean_signed_mps"], -0.5, places=9)

        def test_arrival_time(self):
            t = np.arange(0, 80, 0.2)
            x = np.clip((t - 5.0) * 2.0, 0, 100)           # stands 5 s, 2 m/s for 50 s, stands
            v = np.where((t > 5.0) & (x < 100), 2.0, 0.0)
            a = arrival_time(t, x, 0 * x, v)
            self.assertAlmostEqual(a["t_arrive_s"], 50.0, delta=0.4)
            self.assertAlmostEqual(a["path_length_m"], 100.0, places=6)

        def test_criterion(self):
            ok = {"wall_hz": 10.001, "n": 346, "period_ms_p99": 101.2, "period_ms_max": 106.7, "n_over_110ms": 0}
            self.assertEqual(evaluate_10hz(ok, 0)["verdict"], "PASS")
            self.assertEqual(evaluate_10hz(ok, 1)["verdict"], "FAIL")
            self.assertEqual(evaluate_10hz(dict(ok, wall_hz=9.7), 0)["verdict"], "FAIL")
            self.assertEqual(evaluate_10hz(dict(ok, period_ms_p99=130.0), 0)["verdict"], "FAIL")
            old = {"wall_hz": 10.0, "n": 346, "period_ms_p50": 100.0, "period_ms_p95": 101.1, "period_ms_max": 105.7}
            c = evaluate_10hz(old, 0)
            self.assertEqual(c["verdict"], "PASS")
            self.assertEqual(c["p99_source"], "upper bound (p99 <= max)")
            self.assertEqual(c["over_110_fraction"], 0.0)
            self.assertEqual(evaluate_10hz(dict(old, period_ms_max=140.0), 0)["verdict"], "UNDETERMINED")
            self.assertEqual(evaluate_10hz(ok, None)["verdict"], "UNDETERMINED")
            self.assertEqual(evaluate_10hz(ok, None, is_tt=False)["verdict"], "PASS")
            self.assertAlmostEqual(evaluate_10hz(dict(ok, n=101, n_over_110ms=5), 0)["over_110_fraction"], 0.05)

        def test_period_stats(self):
            ts = np.cumsum(np.concatenate([[0.0], np.full(199, 0.1), [0.15]]))
            st = period_stats_from_times(ts)
            self.assertEqual(evaluate_10hz(dict(st, wall_hz=st["wall_hz"]), 0)["verdict"], "PASS")     # numpy scalars must not break the verdict
            self.assertEqual(st["n_over_110ms"], 1)
            self.assertAlmostEqual(st["period_ms_max"], 150.0, places=1)
            self.assertAlmostEqual(st["period_ms_p50"], 100.0, places=1)

        def test_logs(self):
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "server_log_delta.txt")
                open(p, "w").write('2026-11-20T21:52:25.005283211Z INFO:     172.18.0.5:37056 - "POST /predict HTTP/1.1" 200 OK\n'
                                   '2026-11-20T21:52:25.105283211Z INFO:     172.18.0.5:37056 - "POST /predict HTTP/1.1" 200 OK\n'
                                   '2026-11-20T21:52:25.205283211Z INFO:     172.18.0.5:37056 - "POST /predict HTTP/1.1" 503 Service Unavailable\n'
                                   '2026-11-20T21:52:25.110703719Z 172.17.0.1 "GET /health HTTP/1.1" 200 -\n'
                                   '2026-11-20T21:52:26.0Z 172.18.0.5 "POST /predict HTTP/1.1" 200 -\n')
                s = parse_server_delta(p)
                self.assertEqual((s["post_predict"], s["post_predict_200"], s["post_predict_non200"], s["get_health"]), (4, 3, 1, 1))
                self.assertEqual(s["status_codes"], {"200": 3, "503": 1})
                q = os.path.join(d, "launch.log")
                open(q, "w").write("[node] [WARN] [1.0] [planning.diffusion_planner_node]: Inference failed: tt: timeout: no reply within 80 ms\n"
                                   "[node] [WARN] [1.1] [diffusion_planner.tt_client]: Up -> Down: unreachable: x (3 failure(s) in a row)\n"
                                   "[node] [INFO] [1.2] [diffusion_planner.tt_client]: Down -> Up: server answers again\n"
                                   "[component_container-7] [WARN] [1.3] [system.topic_state_monitor_control_command_control_cmd]: /control/command/control_cmd topic is timeout. Set ERROR in diagnostics.\n"
                                   "diffusion_planner_node: inference_status ERROR tt timeout\n")
                lg = parse_launch_log(q)
                self.assertEqual((lg["client_timeout_lines"], lg["inference_failed_lines"], lg["client_up_to_down"], lg["client_down_to_up"], lg["inference_status_error_lines"]), (1, 1, 1, 1, 1))

        def test_gpu_hidden(self):
            prov = {"gpu_line": "none (container started with --no-gpu; the host GPU is not used)", "cuda_visible_devices": "", "nvidia_nodes": "", "baseline": "BASELINE: NO"}
            self.assertEqual(gpu_hidden_verdict(prov, {"cuda_trouble_lines": 0})["verdict"], "PASS")
            self.assertEqual(gpu_hidden_verdict(dict(prov, nvidia_nodes="/dev/nvidia0"), None)["verdict"], "FAIL")
            self.assertEqual(gpu_hidden_verdict(dict(prov, cuda_visible_devices="0"), None)["verdict"], "FAIL")
            self.assertEqual(gpu_hidden_verdict(None, None)["verdict"], "UNDETERMINED")

        def test_exit_condition_precedence(self):
            def run(route="short", arrived=True, hz="PASS", gpu="PASS", status=None, missing=False):
                r = {"route": route, "status": status or ("ok" if arrived else "bad_result"), "criterion_10hz": {"verdict": hz}}
                if gpu is not None:
                    r["gpu_hidden"] = {"verdict": gpu}
                if missing:
                    r["missing"] = "run directory not found"
                else:
                    r["drive"] = {"criterion": "ARRIVED" if arrived else "DISTANCE_ONLY"}
                return r
            ec = lambda tt, routes=("short",), expected=None: exit_condition(tt, list(routes), expected if expected is not None else {"short": 3, "medium": 1})["verdict"]
            good = [run(), run(), run()]
            self.assertEqual(ec(good), "PASS")
            # the reviewer's case: 3 of 3 runs, none ARRIVED, no rate data (a never-publishing server): FAIL and not UNDETERMINED
            no_traj = evaluate_10hz(None, None, is_tt=True)
            self.assertEqual(no_traj["verdict"], "UNDETERMINED")
            dead = [dict(run(arrived=False), criterion_10hz=no_traj) for _ in range(3)]
            self.assertEqual(ec(dead), "FAIL")
            # 2 of 3 runs present, one not ARRIVED: FAIL and not INCOMPLETE
            self.assertEqual(ec([run(), run(arrived=False, hz="UNDETERMINED")]), "FAIL")
            # 2 of 3 present, all fine: INCOMPLETE
            self.assertEqual(ec([run(), run()]), "INCOMPLETE")
            self.assertEqual(ec([]), "INCOMPLETE")
            # a 10 Hz FAIL or a GPU-hidden FAIL is definite, also when runs are missing
            self.assertEqual(ec([run(hz="FAIL"), run()]), "FAIL")
            self.assertEqual(ec([run(), run(gpu="FAIL")]), "FAIL")
            # undetermined only when nothing definite and nothing missing
            self.assertEqual(ec([run(), run(), run(hz="UNDETERMINED")]), "UNDETERMINED")
            self.assertEqual(ec([run(), run(), run(gpu="UNDETERMINED")]), "UNDETERMINED")
            self.assertEqual(ec([run(), run(hz="UNDETERMINED")]), "INCOMPLETE")
            # a second route that has no run at all: INCOMPLETE, unless the first route already failed
            self.assertEqual(ec(good, ("short", "medium")), "INCOMPLETE")
            self.assertEqual(ec([run(), run(), run(arrived=False)], ("short", "medium")), "FAIL")
            # run directory missing: manifest status ok -> arrival unknown (UNDETERMINED), bad_result -> did not arrive (FAIL)
            self.assertEqual(ec([run(), run(), run(missing=True, status="ok", hz="UNDETERMINED", gpu=None)]), "UNDETERMINED")
            self.assertEqual(ec([run(), run(), run(missing=True, status="bad_result", hz="UNDETERMINED", gpu=None)]), "FAIL")
            # the reasons are listed
            e = exit_condition(dead, ["short"], {"short": 3})
            self.assertEqual(e["failures"], ["route short: 3 of 3 tt runs did not ARRIVE"])
            self.assertEqual((e["routes"]["short"]["arrived"], e["routes"]["short"]["tt_runs"]), (0, 3))

        def test_scene_metrics(self):
            r = {"scene": "blocked", "arrived": False, "reason": "stopped (v < 0.05 m/s for 20 s) at s=51.0 m of 91 m", "duration_s": 37.2, "max_progress_m": 51.0,
                 "any_overlap": True, "min_gap_m": {"car": {"gap": -1.76, "t_s": 17.0}, "pedestrian": None}, "ego": {"max_speed_mps": 4.37, "mean_speed_mps": 1.48,
                 "min_speed_after_3s_mps": 0.0}, "speed_profile_t_s_progress_m_v": [[0.5 * i, 0.0, 0.0 if i > 8 else 1.0] for i in range(40)]}
            m = scene_metrics(r)
            self.assertTrue(m["stopped_before_goal"])
            self.assertEqual(m["gap_to_blocker_m"], -1.76)
            self.assertAlmostEqual(m["standing_s"], 0.5 * len([i for i in range(40) if i > 8 and 0.5 * i > 3.0]), places=6)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(T)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir", nargs="?")
    ap.add_argument("--earlier-dir", default=None, help="directory of the earlier obs_diffusion_planner_<scene>.json reports (default $TTAW_HOME/logs/aw_sim)")
    ap.add_argument("--ds", type=float, default=0.25, help="arc-length resampling step of the path comparison, metres (default 0.25)")
    ap.add_argument("--out-md")
    ap.add_argument("--out-json")
    ap.add_argument("--selftest", action="store_true", help="run the unit tests of the metrics and parsers")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.session_dir:
        ap.error("SESSION_DIR is required")
    sdir = os.path.abspath(a.session_dir)
    earlier = a.earlier_dir or os.path.join(os.environ.get("TTAW_HOME", os.path.expanduser("~/ttaw-phase0")), "logs", "aw_sim")
    rep = build_report(sdir, earlier if os.path.isdir(earlier) else None, a.ds)
    rep["ds"] = a.ds
    out_md = a.out_md or os.path.join(sdir, "report.md")
    out_json = a.out_json or os.path.join(sdir, "report.json")
    with open(out_json, "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(out_md, "w") as f:
        f.write(md_report(rep))
    print("wrote %s and %s (exit condition: %s)" % (out_md, out_json, rep["exit_condition"]["verdict"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
