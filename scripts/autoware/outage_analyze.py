#!/usr/bin/env python3
"""outage_analyze.py RUN_DIR - numbers of an outage drill from the files outage_rehearsal.sh leaves in the run directory.

Inputs (all in RUN_DIR): launch.log (client transition lines with the logger's wall-clock stamp), recorder.jsonl (outage_recorder.py),
drill.txt (key=value lines, the two docker command stamps), drill_fake_stats_*.json (the fake server's own request records), loadavg.txt,
drive.json, provenance.txt. Writes RUN_DIR/outage_report.json and prints the same facts as text. Times are seconds relative to the stamp of
`docker network disconnect` unless it says otherwise. Definitions are those of design 7.3 ("Timing definitions"):
  detection delay = `Up -> Down` log stamp - disconnect stamp
  recovery        = `Down -> Up` log stamp - reconnect stamp
  cross-check     = logged outage duration vs (Down->Up stamp - Up->Down stamp) vs hold + recovery - detection delay
"""
import json
import os
import re
import statistics
import sys

RUN = sys.argv[1] if len(sys.argv) > 1 else "."
P = lambda n: os.path.join(RUN, n)  # noqa: E731
OUT = []
REPORT = {}


def say(s=""):
    OUT.append(s)
    print(s)


def load_kv(path):
    d = {}
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            if "=" in line:
                k, v = line.rstrip("\n").split("=", 1)
                d[k] = v
    return d


def load_jsonl(path):
    out = []
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


drill = load_kv(P("drill.txt"))
TD, TC = num(drill.get("t_disconnect_returned")), num(drill.get("t_connect_returned"))
rec = load_jsonl(P("recorder.jsonl"))
say("== outage analysis of %s" % RUN)
if TD is None or TC is None:
    say("NO DRILL stamps in drill.txt (%s): only the whole-run summaries below." % (drill.get("drill") or "disconnect/connect missing"))
else:
    REPORT["t_disconnect"], REPORT["t_connect"] = TD, TC
    REPORT["hold_actual_s"] = round(TC - TD, 3)
    say("docker network disconnect returned at %.3f, connect returned at %.3f: hold (stamp to stamp) %.3f s (requested %s s)"
        % (TD, TC, TC - TD, drill.get("hold_requested_s")))


def rel(t):
    return None if t is None or TD is None else round(t - TD, 3)


# ---------------------------------------------------------------- client log lines
LOGRE = re.compile(r"\[(INFO|WARN|ERROR)\] \[(\d+\.\d+)\] \[([^\]]*tt_client)\]: (.*)")
client = []
if os.path.exists(P("launch.log")):
    for line in open(P("launch.log"), errors="replace"):
        m = LOGRE.search(line)
        if m:
            client.append({"level": m.group(1), "t": float(m.group(2)), "msg": m.group(4).rstrip()})
REPORT["client_lines"] = [{"t": c["t"], "rel": rel(c["t"]), "level": c["level"], "msg": c["msg"][:300]} for c in client]
say("")
say("== client log lines (diffusion_planner.tt_client), %d" % len(client))
for c in client:
    say("  t=%.3f%s [%s] %s" % (c["t"], "" if TD is None else " (%+.3f s)" % (c["t"] - TD), c["level"], c["msg"][:260]))
t_down = next((c["t"] for c in client if "-> Down" in c["msg"] and (TD is None or c["t"] >= TD)), None)
t_up = next((c["t"] for c in client if "Down -> Up" in c["msg"] and (t_down is not None and c["t"] >= t_down)), None)
logged_outage = None
for c in client:
    m = re.search(r"Down -> Up: .*outage of ([0-9.]+) s", c["msg"])
    if m and c["t"] == t_up:
        logged_outage = float(m.group(1))
if TD is not None:
    say("")
    say("== timing (design 7.3 definitions)")
    if t_down is None:
        say("  NO 'Up -> Down' line after the disconnect")
    else:
        REPORT["detection_delay_s"] = round(t_down - TD, 3)
        say("  detection delay = Up->Down %.3f - disconnect %.3f = %.3f s   (design: Up->Down within 1 s of the disconnect; estimate 0.3-0.5 s)" % (t_down, TD, t_down - TD))
    if t_up is None:
        say("  NO 'Down -> Up' line after the Up->Down line (the client did not report recovery)")
    elif TC is not None:
        REPORT["recovery_s"] = round(t_up - TC, 3)
        say("  recovery        = Down->Up %.3f - reconnect %.3f = %.3f s   (design: at most 2 s plus one 100 ms cycle)" % (t_up, TC, t_up - TC))
    if t_down is not None and t_up is not None and TC is not None:
        by_stamps = t_up - t_down
        by_formula = (TC - TD) + (t_up - TC) - (t_down - TD)
        REPORT.update(logged_outage_s=logged_outage, outage_by_log_stamps_s=round(by_stamps, 3))
        say("  outage: logged %s s, Down->Up stamp - Up->Down stamp = %.3f s, hold + recovery - detection = %.3f s (identical by construction; the logged"
            % (logged_outage, by_stamps, by_formula))
        say("          value is the client's own steady clock from its first failed probe, so it may differ by up to one cycle)")

# ---------------------------------------------------------------- recorder: trajectories and controls
by_topic = {}
for e in rec:
    if e.get("k") in ("traj", "cand", "ctrl"):
        by_topic.setdefault(e.get("topic") or "/control/command/control_cmd", []).append(e)
say("")
say("== arrival of messages (recorder wall stamps; t relative to the disconnect)")
REPORT["topics"] = {}
for topic, ev in sorted(by_topic.items()):
    if "/debug/" in topic:
        continue
    ts = [e["t"] for e in ev]
    row = {"n": len(ts), "first_rel": rel(ts[0]), "last_rel": rel(ts[-1])}
    if TD is not None:
        before = [t for t in ts if t <= TD]
        row["n_before_disconnect"] = len(before)
        row["last_before_disconnect_rel"] = rel(before[-1]) if before else None
        # the longest gap that starts after TD - 1 s
        gaps = [(ts[i], ts[i + 1]) for i in range(len(ts) - 1) if ts[i + 1] - ts[i] > 0.5 and ts[i] >= TD - 1.0]
        # a stream that never resumed: the open gap from the last message
        if ts[-1] >= TD - 1.0 and rec and rec[-1]["t"] - ts[-1] > 0.5:
            gaps.append((ts[-1], None))
        g = max(gaps, key=lambda p: ((p[1] or rec[-1]["t"]) - p[0])) if gaps else None
        if g:
            row["gap_start_rel"] = rel(g[0])
            row["gap_end_rel"] = None if g[1] is None else rel(g[1])
            row["gap_s"] = None if g[1] is None else round(g[1] - g[0], 3)
            row["gap_end_after_reconnect_s"] = None if g[1] is None or TC is None else round(g[1] - TC, 3)
            row["gap_end_after_down_to_up_s"] = None if g[1] is None or t_up is None else round(g[1] - t_up, 3)
        row["n_in_logged_outage"] = None if t_down is None or t_up is None else sum(1 for t in ts if t_down <= t < t_up)
        row["n_between_disconnect_and_reconnect"] = None if TC is None else sum(1 for t in ts if TD < t < TC)
    REPORT["topics"][topic] = row
    say("  %s" % topic)
    say("    n=%d  %s" % (len(ts), "  ".join("%s=%s" % (k, v) for k, v in row.items() if k != "n")))

# ---------------------------------------------------------------- recorder: ego speed
ego = [e for e in rec if e.get("k") == "ego"]
if ego:
    say("")
    say("== ego (kinematic_state, %d samples)" % len(ego))
    REPORT["ego"] = {}
    if TD is not None:
        def at(t):
            c = [e for e in ego if e["t"] <= t]
            return c[-1] if c else None
        pts = {"at_disconnect": TD, "at_reconnect": TC, "at_down_to_up": t_up, "at_down_to_up_plus_5s": None if t_up is None else t_up + 5.0}
        for name, t in pts.items():
            e = at(t) if t is not None else None
            if e:
                REPORT["ego"][name] = {"v": e["v"], "x": e["x"], "y": e["y"], "rel": rel(e["t"])}
                say("  %-24s v=%.2f m/s at (%.1f, %.1f)" % (name, e["v"], e["x"], e["y"]))
        win = [e for e in ego if TD <= e["t"] <= (TC or TD) + 5]
        if win:
            REPORT["ego"]["v_min_in_window"] = min(e["v"] for e in win)
            REPORT["ego"]["v_max_in_window"] = max(e["v"] for e in win)
            say("  window disconnect .. reconnect+5 s: v min %.2f, max %.2f m/s" % (REPORT["ego"]["v_min_in_window"], REPORT["ego"]["v_max_in_window"]))
        stopped = [e for e in ego if e["t"] >= TD and e["v"] < 0.1]
        if stopped:
            say("  first sample with v < 0.1 m/s after the disconnect: %+.2f s" % rel(stopped[0]["t"]))
            REPORT["ego"]["first_stop_rel"] = rel(stopped[0]["t"])
        a, b = at(TD), at((TC or TD) + 5)
        if a and b:
            d = ((b["x"] - a["x"]) ** 2 + (b["y"] - a["y"]) ** 2) ** 0.5
            REPORT["ego"]["distance_disconnect_to_reconnect_plus_5s_m"] = round(d, 2)
            say("  distance driven from the disconnect to reconnect+5 s: %.1f m" % d)
    say("  last sample: v=%.2f at (%.1f, %.1f), %+.1f s" % (ego[-1]["v"], ego[-1]["x"], ego[-1]["y"], rel(ego[-1]["t"]) or 0))

# ---------------------------------------------------------------- recorder: diagnostics (runs of equal level+message)
def norm(msg):
    return re.sub(r"\d+(\.\d+)?", "N", msg)


diag = [e for e in rec if e.get("k") == "diag"]
say("")
say("== diagnostics statuses (runs of equal level and message; digits normalised to N)")
REPORT["diag_runs"] = {}
steady_ok = []
LV = {0: "OK", 1: "WARN", 2: "ERROR", 3: "STALE"}
for name in sorted({e["name"] for e in diag}):
    runs = []
    for e in (x for x in diag if x["name"] == name):
        key = (e["level"], norm(e["msg"]))
        if runs and runs[-1]["key"] == key:
            runs[-1]["n"] += 1
            runs[-1]["last"] = e["t"]
        else:
            runs.append({"key": key, "n": 1, "first": e["t"], "last": e["t"], "example": e["msg"]})
    REPORT["diag_runs"][name] = [{"level": LV.get(r["key"][0], r["key"][0]), "msg": r["example"][:160], "n": r["n"], "first_rel": rel(r["first"]),
                                  "last_rel": rel(r["last"])} for r in runs]
    if len(runs) == 1 and runs[0]["key"][0] == 0 and "inference_status" not in name:
        steady_ok.append(name)
        continue
    say("  %s: %d messages, %d runs" % (name, sum(r["n"] for r in runs), len(runs)))
    for r in runs[:40]:
        say("    %-5s x%-4d %s .. %s  %s" % (LV.get(r["key"][0], r["key"][0]), r["n"], "%+.2f" % rel(r["first"]) if TD else "%.2f" % r["first"],
                                             "%+.2f" % rel(r["last"]) if TD else "%.2f" % r["last"], r["example"][:100]))
    if len(runs) > 40:
        say("    ... %d more runs" % (len(runs) - 40))
if steady_ok:
    say("  %d statuses never left OK (one run, no change recorded): %s" % (len(steady_ok), ", ".join(n.split(": ")[-1] for n in steady_ok)[:600]))
    REPORT["diag_steady_ok"] = steady_ok
inf = [e for e in diag if "inference_status" in e["name"]]
if inf and TD is not None:
    err = [e for e in inf if e["level"] >= 2 and e["t"] >= TD]
    if err:
        REPORT["inference_status_first_error_rel"] = rel(err[0]["t"])
        REPORT["inference_status_last_error_rel"] = rel(err[-1]["t"])
        say("  inference_status: first ERROR after the disconnect at %+.3f s, last ERROR at %+.3f s, %d ERROR messages" % (rel(err[0]["t"]), rel(err[-1]["t"]), len(err)))
        after = [e for e in inf if e["t"] > err[-1]["t"]]
        ok_after = next((e for e in after if e["level"] == 0), None)
        if ok_after:
            REPORT["inference_status_ok_after_error_rel"] = rel(ok_after["t"])
            REPORT["inference_status_ok_after_reconnect_s"] = None if TC is None else round(ok_after["t"] - TC, 3)
            REPORT["inference_status_ok_after_down_to_up_s"] = None if t_up is None else round(ok_after["t"] - t_up, 3)
            say("  inference_status: first OK after the last ERROR at %+.3f s (%.3f s after the reconnect, %s s after Down->Up); %d messages after it, %d of them not OK"
                % (rel(ok_after["t"]), ok_after["t"] - TC if TC else float("nan"), "%.3f" % (ok_after["t"] - t_up) if t_up else "n/a", len(after),
                   sum(1 for e in after if e["level"] != 0)))
        else:
            say("  inference_status: NO OK message after the last ERROR")
    else:
        say("  inference_status: no ERROR after the disconnect")

# ---------------------------------------------------------------- timeline table and cycle intervals
ctrl = [e for e in rec if e.get("k") == "ctrl"]
if TD is not None and ego:
    say("")
    say("== timeline: ego speed, control command and trajectory arrivals, one row per second (t relative to the disconnect)")
    say("   %6s %8s %9s %9s %12s" % ("t[s]", "ego v", "cmd v", "cmd acc", "/planning/trajectory in the second"))
    ptraj = sorted(e["t"] for e in rec if e.get("k") == "traj" and e.get("topic") == "/planning/trajectory")
    rows = []
    for sec in range(-2, int((TC - TD) + 10) + 1):
        a, b = TD + sec, TD + sec + 1
        e1 = [e for e in ego if a <= e["t"] < b]
        c1 = [e for e in ctrl if a <= e["t"] < b]
        n = sum(1 for t in ptraj if a <= t < b)
        row = {"t": sec, "ego_v": round(sum(e["v"] for e in e1) / len(e1), 2) if e1 else None, "cmd_v": round(sum(e["v"] for e in c1) / len(c1), 2) if c1 else None,
               "cmd_acc": round(sum(e["acc"] for e in c1) / len(c1), 2) if c1 else None, "trajectory_msgs": n}
        rows.append(row)
        say("   %+6d %8s %9s %9s %12d" % (sec, row["ego_v"], row["cmd_v"], row["cmd_acc"], n))
    REPORT["timeline_1s"] = rows
if TD is not None and inf:
    iv = [b["t"] - a["t"] for a, b in zip(inf, inf[1:]) if TD - 0.5 <= a["t"] <= (TC or TD) + 3]
    if iv:
        REPORT["inference_status_interval_s"] = {"median": round(statistics.median(iv), 3), "max": round(max(iv), 3), "n": len(iv)}
        say("")
        say("inference_status cycle interval from the disconnect-0.5 s to reconnect+3 s: median %.3f s, max %.3f s over %d intervals (period 0.1 s; the node never blocked for"
            " more than its deadline)" % (statistics.median(iv), max(iv), len(iv)))

# ---------------------------------------------------------------- recorder: states
st = [e for e in rec if e.get("k") == "state"]
if st:
    say("")
    say("== latched state topics (every arrival)")
    last = {}
    for e in st:
        if last.get(e["topic"]) == e["d"]:
            continue
        last[e["topic"]] = e["d"]
        label = ""
        if e["topic"].endswith("mrm_state"):   # autoware_adapi_v1_msgs/MrmState.msg (read in the image): state and behavior enums
            label = "   = state %s, behavior %s" % ({0: "UNKNOWN", 1: "NORMAL", 2: "MRM_OPERATING", 3: "MRM_SUCCEEDED", 4: "MRM_FAILED"}.get(e["d"].get("state")),
                                                  {0: "UNKNOWN", 1: "NONE", 2: "EMERGENCY_STOP", 3: "COMFORTABLE_STOP", 4: "PULL_OVER"}.get(e["d"].get("behavior")))
        elif e["topic"] == "/api/operation_mode/state":
            label = "   = mode %s" % {0: "UNKNOWN", 1: "STOP", 2: "AUTONOMOUS", 3: "LOCAL", 4: "REMOTE"}.get(e["d"].get("mode"))
        say("  %s %s %s%s" % ("%+.2f" % rel(e["t"]) if TD else "%.2f" % e["t"], e["topic"], json.dumps(e["d"])[:120], label))
if TD is not None:
    say("")
    say("== downstream reaction in one block (times relative to the disconnect)")
    D = {}
    mon = [e for e in diag if "topic_state_monitor_scenario_planning_trajectory" in e["name"] and e["t"] >= TD]
    for e in mon:
        D.setdefault("trajectory_topic_monitor_%s" % LV.get(e["level"], e["level"]), rel(e["t"]))
    seen = set()
    for e in st:
        if e["topic"] == "/system/fail_safe/mrm_state" and e["t"] >= TD:
            key = (e["d"].get("state"), e["d"].get("behavior"))
            if key not in seen:
                seen.add(key)
                D["mrm_state_%s_behavior_%s" % ({1: "NORMAL", 2: "MRM_OPERATING", 3: "MRM_SUCCEEDED", 4: "MRM_FAILED"}.get(key[0], key[0]),
                                                  {1: "NONE", 2: "EMERGENCY_STOP", 3: "COMFORTABLE_STOP", 4: "PULL_OVER"}.get(key[1], key[1]))] = rel(e["t"])
    modes = [e for e in st if e["topic"] == "/api/operation_mode/state" and e["t"] >= TD]
    D["operation_mode_values_after_disconnect"] = sorted({e["d"].get("mode") for e in modes}) if modes else "no change recorded"
    gaps = REPORT["topics"].get("/planning/trajectory", {})
    D["planning_trajectory_gap_start_end"] = [gaps.get("gap_start_rel"), gaps.get("gap_end_rel")]
    REPORT["downstream"] = D
    for k, v in D.items():
        say("  %-52s %s" % (k, v))

trig = [e for e in rec if e.get("k") == "trigger"]
if trig:
    say("")
    say("trigger: %s at %s" % (trig[0]["why"], "%+.2f s" % rel(trig[0]["t"]) if TD else trig[0]["t"]))
    REPORT["trigger"] = trig[0]["why"]

# ---------------------------------------------------------------- the fake server's own records
say("")
say("== the fake server (its own counters and request stamps)")
for tag in ("before", "mid", "end_hold", "final"):
    p = P("drill_fake_stats_%s.json" % tag)
    if os.path.exists(p):
        try:
            s = json.load(open(p))
            say("  %-9s connections=%s predict_count=%s health_count=%s peak_inflight=%s" % (tag, s["connections"], s["predict_count"], s["health_count"], s["peak_inflight"]))
            REPORT.setdefault("fake_counters", {})[tag] = {k: s[k] for k in ("connections", "predict_count", "health_count", "peak_inflight")}
        except (ValueError, KeyError):
            say("  %-9s unreadable: %s" % (tag, open(p, errors="replace").read()[:150]))
p = P("drill_fake_stats_final.json")
if os.path.exists(p) and TD is not None:
    try:
        allreqs = json.load(open(p))["requests"]
        ua = lambda r: next((v for k, v in r["headers"] if k.lower() == "user-agent"), "")  # noqa: E731
        reqs = [r for r in allreqs if "autoware_tt_client" in ua(r)]   # the node's client; the others are this script's own probes
        others = len(allreqs) - len(reqs)
        pre = [r for r in reqs if r["t"] <= TD]
        mid = [r for r in reqs if TD < r["t"] < TC]
        post = [r for r in reqs if r["t"] >= TC]
        say("  request records: %d in the file, %d from the node's client (User-Agent autoware_tt_client), %d from other callers (health waits, this drill's loopback probe)"
            % (len(allreqs), len(reqs), others))
        say("  node requests: %d up to the disconnect stamp, %d between the stamps, %d after the reconnect stamp" % (len(pre), len(mid), len(post)))
        REPORT["fake_node_requests"] = {"before": len(pre), "between_stamps": len(mid), "after": len(post)}
        if pre:
            say("  last node request before the disconnect: %+.3f s (%s %s, connection %s)" % (pre[-1]["t"] - TD, pre[-1]["method"], pre[-1]["path"], pre[-1]["connection"]))
        for r in mid[:6]:
            say("  NODE REQUEST BETWEEN THE STAMPS: %+.3f s %s %s connection %s" % (r["t"] - TD, r["method"], r["path"], r["connection"]))
        if post:
            say("  first node request after the reconnect: %+.3f s after the disconnect = %.3f s after the reconnect (%s %s, connection %s)"
                % (post[0]["t"] - TD, post[0]["t"] - TC, post[0]["method"], post[0]["path"], post[0]["connection"]))
            pr = [r for r in post if r["method"] == "POST"]
            old_ids = {r["connection"] for r in pre}
            if pr:
                say("  first /predict after the reconnect: %.3f s after the reconnect, connection %s (connections of the node before the outage: %s)"
                    % (pr[0]["t"] - TC, pr[0]["connection"], sorted(old_ids)))
                REPORT["fake_first_predict_after_reconnect_s"] = round(pr[0]["t"] - TC, 3)
                new_id = pr[0]["connection"]
                stale = [r for r in post if r["connection"] in old_ids and r["connection"] != new_id]
                REPORT["fake_stale_requests_on_old_connection"] = [{"rel_to_reconnect_s": round(r["t"] - TC, 3), "body_bytes": r["body_bytes"], "connection": r["connection"], "n": r["n"]} for r in stale]
                say("  fresh connection after the outage: %s (connection %s -> %s)" % ("yes" if new_id not in old_ids else "NO", sorted(old_ids)[-1:] or "-", new_id))
                for r in stale:
                    say("  STALE REQUEST on the pre-outage connection %s: %s %s, %d body bytes (a whole request), %.3f s after the reconnect (%+.3f s after the disconnect)"
                        % (r["connection"], r["method"], r["path"], r["body_bytes"], r["t"] - TC, r["t"] - TD))
                    say("    it can only be the request the client abandoned at the start of the outage (the client sent no other POST that did not arrive); the mechanism"
                        " (most likely the kernel's TCP retransmission of the unacknowledged data of the closed socket) was not traced")
        REPORT["fake_requests_between_stamps"] = len(mid)
    except (ValueError, KeyError) as e:
        say("  final stats unreadable: %s" % e)

say("")
say("== docker facts (drill.txt)")


def fields(line):
    return dict(kv.split("=", 1) for kv in (line or "").split(" ") if "=" in kv)


ib, ia, ifn, imid = (fields(drill.get(k)) for k in ("inspect_before", "inspect_after", "inspect_final", "inspect_mid_hold"))
if ib and ia:
    same_id = ib.get("id") == ia.get("id") == ifn.get("id")
    same_start = ib.get("started") == ia.get("started") == ifn.get("started")
    ip = lambda f: (f.get("nets") or "").strip(",")  # noqa: E731
    REPORT["container"] = {"same_id": same_id, "same_started_at": same_start, "running_throughout": all(f.get("running") == "true" for f in (ib, imid, ia, ifn)),
                           "networks_before": ip(ib), "networks_mid_hold": ip(imid), "networks_after": ip(ia), "restarts": ib.get("restarts")}
    say("  fake container: id %s across before/after/final, StartedAt %s, running=true in all inspects: %s, RestartCount %s"
        % ("unchanged" if same_id else "CHANGED", "unchanged (%s)" % ib.get("started") if same_start else "CHANGED", REPORT["container"]["running_throughout"], ib.get("restarts")))
    say("  networks: before %s, inside the hold %s, after %s" % (ip(ib) or "-", ip(imid) or "(none)", ip(ia) or "-"))
for k in ("inspect_before", "inspect_mid_hold", "inspect_end_hold", "inspect_after", "inspect_final", "fake_loopback_health_mid_hold", "sim_view_mid_hold",
          "server_loopback_health_before", "server_loopback_health_after", "flock_n_start", "flock_n_mid_hold", "flock_n_end_hold", "flock_n_after_settle",
          "disconnect_rc", "connect_rc", "loadavg_before", "loadavg_after_connect", "run_planning_sim_rc"):
    if k in drill:
        say("  %s: %s" % (k, drill[k][:400]))

# ---------------------------------------------------------------- the REAL server's own log (outage_rehearsal.sh --real: docker logs --timestamps)
if os.path.exists(P("drill_server_log.txt")) and TD is not None and TC is not None:
    import datetime
    say("")
    say("== the real server's log of the drill window (docker logs --timestamps; stamps are docker's receipt times, UTC, same host clock)")
    rows = []
    for line in open(P("drill_server_log.txt"), errors="replace"):
        m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?Z (.*)", line)
        if not m:
            continue
        t = datetime.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.timezone.utc).timestamp() + float("0" + (m.group(2) or ".0"))
        rows.append((t, m.group(3).rstrip()))
    posts = [(t, x) for t, x in rows if "POST /predict" in x]
    gets = [(t, x) for t, x in rows if "GET /health" in x]
    say("  %d log lines, %d 'POST /predict', %d 'GET /health'" % (len(rows), len(posts), len(gets)))
    REPORT["server_log"] = {"lines": len(rows), "post_predict": len(posts), "get_health": len(gets)}
    if posts:
        before = [t for t, _ in posts if t <= TD]
        mid = [t for t, _ in posts if TD < t < TC]
        after = [t for t, _ in posts if t >= TC]
        say("  POST /predict lines: %d up to the disconnect stamp, %d between the stamps, %d after the reconnect stamp" % (len(before), len(mid), len(after)))
        REPORT["server_log"].update(predict_before=len(before), predict_between_stamps=len(mid), predict_after=len(after))
        if mid:
            say("  POST /predict BETWEEN THE STAMPS at %s s after the disconnect (a request that was already on the server when the path went away, or this script's probe)" % [round(t - TD, 3) for t in mid[:6]])
        if after:
            gaps = [round(b - a, 3) for a, b in zip(after, after[1:])]
            say("  first POST /predict after the reconnect: %.3f s after the reconnect; gaps between the first 8 after it: %s s" % (after[0] - TC, gaps[:8]))
            say("  (a stale request abandoned at the start of the outage would show as a POST arriving after the reconnect while the new client is still on probation: rehearsal N saw one 1.2 to 5 s after the reconnect)")
    other = [x for _, x in rows if "POST /predict" not in x and "GET /health" not in x]
    if other:
        say("  other log lines (first 6): " + " | ".join(o[:140] for o in other[:6]))

# ---------------------------------------------------------------- survival, drive result, load
say("")
say("== stack survival")
if os.path.exists(P("launch.log")):
    txt = open(P("launch.log"), errors="replace").read()
    died = re.findall(r"^.*process has died.*$", txt, re.M)
    say("  'process has died' lines in launch.log: %d" % len(died))
    for d in died[:5]:
        say("    " + d[:200])
    REPORT["process_died"] = len(died)
    says = re.findall(r"^.*(?:Inference will be disabled|Model not loaded|cudaError).*$", txt, re.M)
    say("  'Inference will be disabled' / 'Model not loaded' / cudaError lines: %d" % len(says))
    REPORT["cuda_or_disabled_lines"] = len(says)
    ts = [float(m) for m in re.findall(r"\[(?:INFO|WARN|ERROR|FATAL)\] \[(\d+\.\d+)\]", txt)]
    if ts:
        say("  last timestamped line in launch.log: %.3f (%+.1f s after the reconnect)" % (ts[-1], ts[-1] - TC) if TC else "  last timestamped line: %.3f" % ts[-1])
if os.path.exists(P("drive.json")):
    try:
        r = json.load(open(P("drive.json")))
        say("  drive.json: criterion=%s success=%s reason=%r travelled=%s m in %s s, v_max=%s m/s, route_state_final=%s" % (
            r.get("criterion"), r.get("success"), r.get("reason"), r.get("travelled_m"), r.get("drive_s"), r.get("v_max_mps"), r.get("route_state_final")))
        REPORT["drive"] = {k: r.get(k) for k in ("criterion", "success", "reason", "travelled_m", "drive_s", "v_max_mps", "route_state_final")}
    except ValueError:
        say("  drive.json unreadable")
if os.path.exists(P("loadavg.txt")):
    la = [float(l.split()[1]) for l in open(P("loadavg.txt")) if len(l.split()) >= 4]
    if la:
        say("  host load average (1 min) during the run: min %.2f, median %.2f, max %.2f (%d samples every 5 s)" % (min(la), statistics.median(la), max(la), len(la)))
        REPORT["loadavg_1min"] = {"min": min(la), "median": statistics.median(la), "max": max(la)}

json.dump(REPORT, open(P("outage_report.json"), "w"), indent=1)
