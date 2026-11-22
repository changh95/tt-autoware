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
  python3 bevformer_debug_recorder.py --selftest        pure functions only; needs no ROS

It never publishes. It stops on SIGINT / SIGTERM and prints `bevformer_debug_recorder: up (...)` when its subscriptions exist (replay_bevformer_inside.sh waits for that line).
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
    for b in bad:
        print("SELFTEST FAIL:", b)
    print("bevformer_debug_recorder selftest: %s (%d problems)" % ("FAIL" if bad else "ok", len(bad)))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="the jsonl file (created, flushed per line)")
    ap.add_argument("--node", default=DEFAULT_NODE, help="fully qualified node name of the BEVFormer node (default %s)" % DEFAULT_NODE)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.out:
        ap.error("--out is required (or --selftest)")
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
