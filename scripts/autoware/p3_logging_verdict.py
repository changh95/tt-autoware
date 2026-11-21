#!/usr/bin/env python3
"""p3_logging_verdict.py - print the report of one run_logging_p3.sh measurement (monitor.json) and judge whether the INPUT of the comparison was healthy.

USAGE: p3_logging_verdict.py MONITOR.json     (host side, stdlib only)   exit 0 = healthy, 1 = unhealthy / missing

Like logging_verdict.py (unchanged, used by run_logging_sim.sh) but WITHOUT the CenterPoint processing_time_ms gate (p95 < 50 ms): a TT node's processing time includes the
HTTP round trip to the server and can never pass that gate. The timing is reported, and judged in phase3_report.py against the pre-registered Phase 3 criteria.
Healthy means all of
  * the pose was initialised from GNSS (CenterPoint densifies in the map frame and publishes nothing without map->base_link),
  * >= 200 CenterPoint detection lists were received during the window,
  * >= 80 % of them are non-empty (a run without the 128-channel top lidar still publishes lists, but nearly empty ones).
"""
import json
import sys

try:
    r = json.load(open(sys.argv[1]))
except Exception as e:      # noqa: BLE001
    print("no monitor.json:", e)
    sys.exit(1)
print("WINDOW wall %s s, node clock %s s; init_gnss=%s" % (r.get("wall_s"), r.get("node_clock_s"), r.get("init_gnss")))
for t, s in sorted(r.get("rate_stats", {}).items()):
    print("RATE  %s: n=%s wall %s Hz, node-clock %s Hz (period p50 %s / max %s ms node-clock)" % (t, s.get("n"), s.get("wall_hz"), s.get("node_clock_hz"), s.get("period_node_ms_p50"),
                                                                                           s.get("period_node_ms_max")))
for t, s in sorted(r.get("object_stats", {}).items()):
    print("OBJ   %s: n=%s non-empty %s (%.0f%%) mean %s median %s max %s" % (t, s["n"], s["non_empty"], 100 * s["non_empty_frac"], s["mean"], s["median"], s["max"]))
for t, s in sorted(r.get("timing_stats", {}).items()):
    print("TIME  %s: median %s mean %s p95 %s max %s (n=%s)" % (t, s["median"], s["mean"], s["p95"], s["max"], s["n"]))
if "ego" in r:
    print("EGO  ", r["ego"])
cp = [t for t in r.get("object_stats", {}) if "centerpoint" in t]
st = r["object_stats"][cp[0]] if cp else None
ok = bool(st) and st["n"] >= 200 and st["non_empty_frac"] >= 0.8 and bool((r.get("init_gnss") or {}).get("success", True))
print("CENTERPOINT_DETECTIONS", "OK" if ok else "UNHEALTHY or MISSING (top lidar missing? localization not initialised? too few lists?)")
sys.exit(0 if ok else 1)
