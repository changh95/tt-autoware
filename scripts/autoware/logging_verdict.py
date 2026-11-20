#!/usr/bin/env python3
"""logging_verdict.py - print the report of one run_logging_sim.sh measurement (monitor.json) and judge whether CenterPoint was healthy.

USAGE: logging_verdict.py MONITOR.json     (host side, stdlib only)   exit 0 = healthy, 1 = unhealthy / missing

Healthy means all of
  * the pose was initialised from GNSS (CenterPoint densifies in the map frame and publishes nothing without map->base_link),
  * >= 200 CenterPoint detection lists were received during the window,
  * >= 80 % of them are non-empty (a run without the 128-channel top lidar still publishes lists, but nearly empty ones:
    observed 42 % non-empty, mean 0.4 objects, against 92-98 % and ~10-11 objects in a healthy run),
  * CenterPoint processing_time_ms p95 < 50 ms (a starved host shows hundreds of ms; healthy runs show 3-4 ms).
"""
import json
import sys

try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print("no monitor.json:", e)
    sys.exit(1)
print(f"WINDOW wall {r['wall_s']} s, node clock {r['node_clock_s']} s; init_gnss={r.get('init_gnss')}")
for t, s in sorted(r["rate_stats"].items()):
    print(f"RATE  {t}: n={s['n']} wall {s.get('wall_hz')} Hz, node-clock {s.get('node_clock_hz')} Hz "
          f"(period p50 {s.get('period_node_ms_p50')} / max {s.get('period_node_ms_max')} ms node-clock)")
for t, s in sorted(r["object_stats"].items()):
    print(f"OBJ   {t}: n={s['n']} non-empty {s['non_empty']} ({100 * s['non_empty_frac']:.0f}%) mean {s['mean']} median {s['median']} max {s['max']}")
for t, s in sorted(r["timing_stats"].items()):
    print(f"TIME  {t}: median {s['median']} mean {s['mean']} p95 {s['p95']} max {s['max']} (n={s['n']})")
if "ego" in r:
    print("EGO  ", r["ego"])
cp = [t for t in r["object_stats"] if "centerpoint" in t]
st = r["object_stats"][cp[0]] if cp else None
tm = [v for k, v in r["timing_stats"].items() if k.endswith("lidar_centerpoint/debug/processing_time_ms")]
ok = (bool(st) and st["n"] >= 200 and st["non_empty_frac"] >= 0.8 and bool((r.get("init_gnss") or {}).get("success", True))
      and bool(tm) and tm[0]["p95"] < 50)
print("CENTERPOINT_DETECTIONS", "OK" if ok else "UNHEALTHY or MISSING (top lidar missing? localization not initialised? host starved?)")
sys.exit(0 if ok else 1)
