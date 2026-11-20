#!/usr/bin/env python3
"""dp_probe_latency_stats.py FILE [--skip N] [--label L]: percentiles (linear interpolation, p50/p95/p99/max) of the per-call lines of tt_client_probe
(client round trip, server timing_ms total and decode, their difference, counts above 40/60/80 ms). P1-6 of docs/phase1/design.md (4.7).
  tt_client_probe --url URL --npz FILE --params tt --output-format npz --n 301 --period-ms 100 --timeout-ms 500 > run.txt
  dp_probe_latency_stats.py run.txt --skip 1   (the first call carries the health probe and the connect)"""
import json, re, sys
f = sys.argv[1]
skip = int(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 0
label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else f
ok_re = re.compile(r"^(\d+\.\d+) #(\d+) ok http=(\d+) rtt=([\d.]+)ms server_total=([\d.-]+) decode=([\d.-]+) newconn=(\d) connect=([\d.]+)ms state=(\w+) bytes=(\d+)")
err_re = re.compile(r"^(\d+\.\d+) #(\d+) ERR kind=(\w+) http=(-?\d+) rtt=([\d.]+)ms")
rows, errs = [], []
for line in open(f, errors="replace"):
    m = ok_re.match(line)
    if m:
        rows.append(dict(t=float(m[1]), n=int(m[2]), rtt=float(m[4]), total=float(m[5]), decode=float(m[6]), newconn=int(m[7]), connect=float(m[8]), bytes=int(m[10])))
        continue
    m = err_re.match(line)
    if m:
        errs.append(dict(t=float(m[1]), n=int(m[2]), kind=m[3], http=int(m[4]), rtt=float(m[5])))
first = rows[:skip]
rows = rows[skip:]
def pct(v, p):
    v = sorted(v)
    if not v: return float("nan")
    pos = p * (len(v) - 1); lo = int(pos); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)
def st(v):
    return dict(n=len(v), p50=round(pct(v, .5), 2), p95=round(pct(v, .95), 2), p99=round(pct(v, .99), 2), max=round(max(v), 2) if v else None, mean=round(sum(v) / len(v), 2) if v else None)
rtt = [r["rtt"] for r in rows]
res = {"label": label, "calls_ok": len(rows), "calls_err": len(errs), "errors": errs[:10], "skipped_first": [r["rtt"] for r in first],
       "rtt_ms": st(rtt), "server_total_ms": st([r["total"] for r in rows]), "server_decode_ms": st([r["decode"] for r in rows]),
       "rtt_minus_server_total_ms": st([r["rtt"] - r["total"] for r in rows]),
       "rtt_over_40": sum(1 for x in rtt if x > 40), "rtt_over_60": sum(1 for x in rtt if x > 60), "rtt_over_80": sum(1 for x in rtt if x >= 80),
       "top5_rtt": sorted(rtt)[-5:][::-1], "new_connections": sum(r["newconn"] for r in rows), "reply_bytes": sorted({r["bytes"] for r in rows})[:3] if rows else None}
if rows:
    res["span_s"] = round(rows[-1]["t"] - rows[0]["t"], 2)
print(json.dumps(res, indent=1))
