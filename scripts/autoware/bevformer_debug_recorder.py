#!/usr/bin/env python3
"""bevformer_debug_recorder.py - recorder of the per-request debug topics of the PATCHED BEVFormer node under the tt backend (Phase 3d, decision L12 of docs/phase3/bevformer-decisions.md).

Runs INSIDE the Autoware container (rclpy), next to `ros2 bag record <output topic>` and bevdet_recorder.py (replay_bevformer_inside.sh --record-debug starts it). The node publishes, for every
set it answers, four autoware_internal_debug_msgs/Float64Stamped messages immediately BEFORE the output message of that set (patch 0005, `TRTBEVFormerNode::runTt`):

    /tensorrt_bevformer/debug/tt/encode_ms        the node's own image encode of the six frames (JPEG / PNG / npy), ms
    /tensorrt_bevformer/debug/tt/roundtrip_ms     the client's POST /predict round trip (request written to reply parsed), ms
    /tensorrt_bevformer/debug/tt/server_total_ms  `timing_ms.total` of the reply (inside the server), ms; roundtrip - server_total = transfer + client JSON + queueing outside the server
    /tensorrt_bevformer/debug/tt/request_bytes    the request body size, bytes

(names VERIFIED in patch 0005 and in the plumbing recordings $TTAW_HOME/logs/phase3d/plumbing/*/tt/debug.jsonl; the node name is `tensorrt_bevformer` because the launch file renames it.)

Output: one JSON line per received message, flushed per line, in arrival order:
    {"name": "roundtrip_ms", "idx": 3, "data": 98.2, "stamp_ns": <header.stamp of the message: the node's clock at the publish, SIM time>, "recv_wall": time.time(), "recv_mono": time.monotonic()}
`idx` counts per name from 0. JOIN RULE: the k-th value of every name belongs to the k-th message of bboxes.jsonl / the bag's output topic of the same run (the node publishes the four values
before the output of the set; a set whose request failed publishes neither; QoS reliable, depth 100: nothing is dropped in a run of 15 sets). `recv_wall` is the HOST wall clock (the same clock as
`t_recv_wall` of bevdet_recorder.py, of the server container's `docker logs --timestamps` and of the replay's `play_start_wall.txt`), so a late output can be placed against the server's access log.

  python3 bevformer_debug_recorder.py --out FILE [--node /tensorrt_bevformer] [--max-seconds S]
  python3 bevformer_debug_recorder.py --pressure-out FILE [--pressure-hz 10] [--max-seconds S]      host scheduling pressure sampler (below); needs no ROS and no container
  python3 bevformer_debug_recorder.py --selftest        pure functions only; needs no ROS

It never publishes. It stops on SIGINT / SIGTERM and prints `bevformer_debug_recorder: up (...)` when its subscriptions exist (replay_bevformer_inside.sh waits for that line).

HOST PRESSURE SAMPLER (decision O8 of docs/phase3/bevformer-matrix.md; replay_bevformer.sh --record-debug starts it on the HOST, next to the container, as its own process): `--pressure-out FILE` does not use ROS at all.
It samples /proc/pressure/cpu (PSI) and /proc/loadavg at `--pressure-hz` (default 10 Hz) and writes one JSON line per sample, flushed per line:
    {"idx": 0, "t_wall": time.time(), "t_mono": time.monotonic(), "psi_some_total_us": <cumulative microseconds in which some task waited for a CPU>, "psi_some_avg10": .., "psi_some_avg60": .., "psi_some_avg300": ..,
     "psi_full_total_us": <as some, for all tasks; 0 or null for the CPU on some kernels>, "load1": .., "load5": .., "load15": .., "runnable": <tasks runnable right now, the r of r/t>, "tasks": <the t of r/t>}
`idx` is the tick number on the fixed 1/hz grid: a gap in it is a missed tick (the sampler itself was starved of a CPU: that is also a sign of pressure). `t_wall` is the same host wall clock as `recv_wall` of debug.jsonl and `t_recv_wall` of bboxes.jsonl. The totals are CUMULATIVE: the difference of two samples is the stall time in that interval, which is what ties a late output
to host scheduling (the avg fields move only every 2 s). A kernel without PSI gives null fields (the load average is still recorded). The process lowers its own priority to nice 19 and reads two small files per sample: it is
off the measurement path. It writes nothing but FILE and prints one `bevformer_debug_recorder: pressure sampler up` line and one `... stopped` line.
"""
import argparse
import json
import os
import signal
import sys
import time

NAMES = ("encode_ms", "roundtrip_ms", "server_total_ms", "request_bytes")
DEFAULT_NODE = "/tensorrt_bevformer"


def topic_of(node, name):
    return "%s/debug/tt/%s" % (node.rstrip("/"), name)


def stamp_ns(sec, nanosec):
    return int(sec) * 10 ** 9 + int(nanosec)


def format_line(name, idx, data, st_ns, recv_wall, recv_mono):
    return json.dumps({"name": name, "idx": idx, "data": data, "stamp_ns": st_ns, "recv_wall": recv_wall, "recv_mono": recv_mono}) + "\n"


def parse_psi(text):
    """/proc/pressure/cpu text -> {"some": {"avg10": f, "avg60": f, "avg300": f, "total": int}, "full": {...}}; a kind that is absent is absent; None when the text has no PSI line."""
    out = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] not in ("some", "full"):
            continue
        row = {}
        for kv in parts[1:]:
            k, _, v = kv.partition("=")
            try:
                row[k] = int(v) if k == "total" else float(v)
            except ValueError:
                pass
        out[parts[0]] = row
    return out or None


def parse_loadavg(text):
    """/proc/loadavg text -> {"load1", "load5", "load15", "runnable", "tasks"} (floats and ints) or None."""
    parts = (text or "").split()
    if len(parts) < 4 or "/" not in parts[3]:
        return None
    try:
        r, t = parts[3].split("/", 1)
        return {"load1": float(parts[0]), "load5": float(parts[1]), "load15": float(parts[2]), "runnable": int(r), "tasks": int(t)}
    except ValueError:
        return None


def pressure_line(idx, t_wall, t_mono, psi, load):
    """one JSON line of the host pressure sampler (see the module docstring); a missing source gives null fields"""
    some = (psi or {}).get("some") or {}
    full = (psi or {}).get("full") or {}
    load = load or {}
    return json.dumps({"idx": idx, "t_wall": t_wall, "t_mono": t_mono,
                       "psi_some_total_us": some.get("total"), "psi_some_avg10": some.get("avg10"), "psi_some_avg60": some.get("avg60"), "psi_some_avg300": some.get("avg300"),
                       "psi_full_total_us": full.get("total"), "load1": load.get("load1"), "load5": load.get("load5"), "load15": load.get("load15"),
                       "runnable": load.get("runnable"), "tasks": load.get("tasks")}) + "\n"


def read_text(path):
    try:
        with open(path) as fh:
            return fh.read()
    except OSError:
        return ""


def run_pressure(out, hz, max_seconds):
    """the host pressure sampler: no ROS; returns the number of samples written"""
    try:
        cur = os.nice(0)
        if cur < 19:
            os.nice(19 - cur)      # off the measurement path: the lowest priority
    except OSError:
        pass
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    period = 1.0 / hz
    n = 0
    t0 = time.monotonic()
    print("bevformer_debug_recorder: pressure sampler up (%g Hz, nice %d, /proc/pressure/cpu %s) -> %s" % (hz, os.nice(0), "present" if parse_psi(read_text("/proc/pressure/cpu")) else "MISSING", out), flush=True)
    with open(out, "w", buffering=1) as fh:
        while not stop["flag"] and (max_seconds <= 0 or time.monotonic() - t0 < max_seconds):
            tm, tw = time.monotonic(), time.time()
            fh.write(pressure_line(n, tw, tm, parse_psi(read_text("/proc/pressure/cpu")), parse_loadavg(read_text("/proc/loadavg"))))
            n += 1
            nxt = t0 + n * period      # a fixed grid: a late sample does not shift the later ones; missed ticks are skipped, not repeated
            now = time.monotonic()
            if nxt <= now:
                n += int((now - nxt) / period) + 1
                nxt = t0 + n * period
            time.sleep(max(0.0, nxt - time.monotonic()))
    print("bevformer_debug_recorder: pressure sampler stopped, %d samples" % n, flush=True)
    return n


def selftest():
    bad = []

    def check(cond, what):
        if not cond:
            bad.append(what)

    check(topic_of("/tensorrt_bevformer", "roundtrip_ms") == "/tensorrt_bevformer/debug/tt/roundtrip_ms", "topic name")
    check(topic_of("/tensorrt_bevformer/", "encode_ms") == "/tensorrt_bevformer/debug/tt/encode_ms", "topic name with a trailing slash")
    check(stamp_ns(1795346079, 415791000) == 1795346079415791000, "stamp in ns")
    line = format_line("server_total_ms", 2, 46.378, 1557540818750694036, 1795346079.4172, 12345.5)
    row = json.loads(line)
    check(line.endswith("\n") and "\n" not in line[:-1], "one line per message")
    check(row == {"name": "server_total_ms", "idx": 2, "data": 46.378, "stamp_ns": 1557540818750694036, "recv_wall": 1795346079.4172, "recv_mono": 12345.5}, "line fields")
    check(set(NAMES) == {"encode_ms", "roundtrip_ms", "server_total_ms", "request_bytes"}, "the four names of the patch")
    psi = parse_psi("some avg10=1.50 avg60=0.25 avg300=0.10 total=2184513165\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
    check(psi == {"some": {"avg10": 1.5, "avg60": 0.25, "avg300": 0.1, "total": 2184513165}, "full": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": 0}}, "PSI parse (some and full)")
    check(parse_psi("some avg10=0.00 avg60=0.00 avg300=0.00 total=7\n") == {"some": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": 7}}, "PSI parse (only some: older kernels)")
    check(parse_psi("") is None and parse_psi("garbage\n") is None, "PSI parse (no PSI: None)")
    check(parse_loadavg("2.09 2.00 1.90 3/2697 380619\n") == {"load1": 2.09, "load5": 2.0, "load15": 1.9, "runnable": 3, "tasks": 2697}, "loadavg parse")
    check(parse_loadavg("") is None and parse_loadavg("1 2 3 x 4") is None, "loadavg parse (garbage: None)")
    pl = json.loads(pressure_line(4, 1795346079.5, 12345.25, psi, parse_loadavg("2.09 2.00 1.90 3/2697 380619\n")))
    check(pl == {"idx": 4, "t_wall": 1795346079.5, "t_mono": 12345.25, "psi_some_total_us": 2184513165, "psi_some_avg10": 1.5, "psi_some_avg60": 0.25, "psi_some_avg300": 0.1, "psi_full_total_us": 0,
                 "load1": 2.09, "load5": 2.0, "load15": 1.9, "runnable": 3, "tasks": 2697}, "pressure line fields")
    pn = json.loads(pressure_line(0, 1.0, 2.0, None, None))
    check(pn["psi_some_total_us"] is None and pn["load1"] is None and pn["idx"] == 0, "pressure line without PSI and loadavg: null fields")
    for b in bad:
        print("SELFTEST FAIL:", b)
    print("bevformer_debug_recorder selftest: %s (%d problems)" % ("FAIL" if bad else "ok", len(bad)))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="the jsonl file (created, flushed per line)")
    ap.add_argument("--pressure-out", help="HOST PRESSURE SAMPLER instead of the ROS recorder: the jsonl file of /proc/pressure/cpu and /proc/loadavg samples (no ROS needed)")
    ap.add_argument("--pressure-hz", type=float, default=10.0, help="samples per second of --pressure-out (default 10)")
    ap.add_argument("--node", default=DEFAULT_NODE, help="fully qualified node name of the BEVFormer node (default %s)" % DEFAULT_NODE)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.pressure_out:
        if a.out:
            ap.error("--pressure-out and --out are two different recorders: start one process each")
        if not 0.1 <= a.pressure_hz <= 100:
            ap.error("--pressure-hz must lie in [0.1, 100]")
        run_pressure(a.pressure_out, a.pressure_hz, a.max_seconds)
        return 0
    if not a.out:
        ap.error("--out is required (or --pressure-out, or --selftest)")
    import rclpy
    from autoware_internal_debug_msgs.msg import Float64Stamped
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    class Rec(Node):
        def __init__(self):
            super().__init__("bevformer_debug_recorder")
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            self.f = open(a.out, "w", buffering=1)
            self.count = {n: 0 for n in NAMES}
            qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=100)
            for n in NAMES:
                self.create_subscription(Float64Stamped, topic_of(a.node, n), (lambda m, n=n: self.on_msg(n, m)), qos)

        def on_msg(self, name, m):
            tw, tm = time.time(), time.monotonic()
            self.f.write(format_line(name, self.count[name], float(m.data), stamp_ns(m.stamp.sec, m.stamp.nanosec), tw, tm))
            self.count[name] += 1

    rclpy.init()
    node = Rec()
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    t0 = time.monotonic()
    print("bevformer_debug_recorder: up (%s)" % ", ".join(topic_of(a.node, n) for n in NAMES), flush=True)
    while not stop["flag"] and (a.max_seconds <= 0 or time.monotonic() - t0 < a.max_seconds):
        rclpy.spin_once(node, timeout_sec=0.05)
    print("bevformer_debug_recorder: stopping, messages per name %s" % json.dumps(node.count), flush=True)
    node.f.close()
    node.destroy_node()
    try:
        rclpy.shutdown()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
