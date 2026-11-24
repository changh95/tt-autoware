#!/usr/bin/env python3
"""ttaw_streamprobe.py - a paced request stream against an inference server, to catch one-off pauses that short tests never see.

Background: a YOLOX server on the p150a stalled for 150-250 ms in ONE request, about 40 requests after its start. A 10-request test misses it; a
camera-rate client loses 0.4 s of detections to it. This tool sends `POST <URL>/predict` like a camera: ONE persistent HTTP/1.1 connection
(http.client sets TCP_NODELAY itself), an absolute schedule (request i is due at start + i*interval; a late server makes the next request go out
at once, the schedule never shifts, so after a long stall the stream catches up with a BURST of back-to-back requests; the real node keeps at most
5 frames queued and would drop the rest) and, per request, the round trip and the server's own `timing_ms` from the reply.

USAGE
  python3 -B -I scripts/tt/ttaw_streamprobe.py URL [OPTIONS]            (stdlib only; URL like http://127.0.0.1:20000; --help lists the options)
  Frames (--frames): a directory of .jpg/.jpeg/.png (natural name order: frame2 before frame10), a rosbag2 sqlite3 .db3 file (sensor_msgs/CompressedImage
  rows in timestamp order, opened read-only) or ONE image file. Only the first --n + --prewarm frames are loaded, then cycled. `--kind yolox` (default)
  sends what the Autoware YOLOX node sends (compact JSON, camera0, the frame's own bytes, params 0.35 / 0.7 / false / false; the node re-encodes JPEG
  q95 from its raw image, this tool sends the bag's recorded JPEG); `--kind raw --body-file F` sends F's bytes unchanged every time.

OUTPUT  A summary (p50/p95/p99/max of the round trip and of the server's own timing_ms.total, status counts, connection reopens) and one block per
outlier (a request slower than --slow-ms): round trip, the server's timing_ms, `round trip - server total` (the part OUTSIDE the server's handler:
queueing, the network, a pause the server does not count) and the two neighbouring requests. The round trip runs from writing the request to the
last byte of the reply (a connect and the JSON parsing are not in it; a connect shows as `late`). Percentiles are nearest-rank over the requests
that got HTTP 200 only. A failed request (transport error, timeout, non-200) is listed apart and the stream goes on; only a transport error
reopens the connection. BEFORE a request is sent on a kept-alive connection the probe checks whether the server closed it while it was idle
(the socket is readable: EOF or reset); if so it reconnects first and sends the request ONCE. An error while WRITING the request to a reused
connection (nothing was delivered completely) is retried once on a fresh connection. Both are counted in connection_reopened_stale with the
request numbers in stale_request_indexes, and are not failures. A connection lost AFTER the request was written (no reply, reset, timeout)
is a failure, never retried (the server may have processed it); the time waited is in its round trip. `#i` is the index inside the block,
`absolute #n` counts every request since the start (prewarm included).

EXIT CODES  0 ok | 1 a request failed or a round trip exceeded --fail-over (prewarm requests count) | 2 usage error (bad option, empty or unreadable
frame source) | 3 server unreachable: the connection of the very first request could not be opened (a slow or failed first REPLY is an ordinary failure)
| 4 unexpected error, or Ctrl-C (an error or Ctrl-C inside the stream still prints the partial report)
Errors go to stderr; stdout carries only the report. Nothing is written to disk (a bag is opened read-only).
"""
import argparse
import base64
import http.client
import json
import math
import os
import re
import select
import sqlite3
import struct
import sys
import time
import traceback
import urllib.parse

SELF = "ttaw_streamprobe.py"
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
STALE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)      # what writing to a connection the server has closed raises


class UsageError(Exception):
    pass


class Unreachable(Exception):
    pass


# --- frame sources ---
def image_format(data, hint):
    """'jpeg' or 'png': the magic bytes decide, else the file name / bag format string."""
    if data[:8] == PNG_MAGIC:
        return "png"
    if data[:2] == b"\xff\xd8":
        return "jpeg"
    return "png" if "png" in hint.lower() else "jpeg"


def natural_key(name):
    return [int(t) if i % 2 else t.lower() for i, t in enumerate(re.split(r"(\d+)", name))], name


def parse_compressed_image(blob):
    """(format string, data) of one CDR row of sensor_msgs/CompressedImage: 4-byte encapsulation header, header{stamp int32+uint32,
    frame_id string}, format string, data sequence<uint8>; a string / sequence is a uint32 length (a string counts its NUL) at a 4-byte aligned offset."""
    endian = "<" if blob[1] & 1 else ">"
    b = blob[4:]
    off = 8
    texts = []
    for _ in range(2):                                              # frame_id, format
        (n,) = struct.unpack_from(endian + "I", b, off)
        texts.append(b[off + 4:off + 4 + n])
        off = (off + 4 + n + 3) // 4 * 4
    (n,) = struct.unpack_from(endian + "I", b, off)
    off += 4
    if off + n > len(b):
        raise ValueError("the data sequence runs past the end of the row")
    return texts[1].rstrip(b"\0").decode("ascii", "replace"), bytes(b[off:off + n])


def load_bag(path, suffix, limit):
    uri = "file:%s?mode=ro" % urllib.parse.quote(os.path.abspath(path))
    try:
        con = sqlite3.connect(uri, uri=True)
        try:
            topics = [t for t in con.execute("select id, name, type from topics order by id") if t[1].endswith(suffix)]
            if not topics:
                raise UsageError("%s: no topic whose name ends with %r" % (path, suffix))
            tid, name, ttype = topics[0]
            if not ttype.endswith("CompressedImage"):
                raise UsageError("%s: topic %s is %s, not sensor_msgs/CompressedImage" % (path, name, ttype))
            rows = [r[0] for r in con.execute("select data from messages where topic_id=? order by timestamp, id limit ?", (tid, limit))]
            available = con.execute("select count(*) from messages where topic_id=?", (tid,)).fetchone()[0]
        finally:
            con.close()
    except sqlite3.Error as e:
        raise UsageError("%s: cannot read the bag: %s" % (path, e))
    try:
        frames = []
        for blob in rows:
            fmt, data = parse_compressed_image(blob)
            if data:
                frames.append((data, image_format(data, fmt)))
    except (struct.error, ValueError, IndexError) as e:
        raise UsageError("%s: topic %s holds a row that is not a CDR CompressedImage: %s" % (path, name, e))
    return frames, {"kind": "bag", "topic": name, "available": available}


def load_frames(path, topic_suffix, limit):
    """-> ([(bytes, 'jpeg'|'png')] of the first `limit` frames, info). Raises UsageError for an unreadable source (the caller rejects an empty one)."""
    try:
        if os.path.isdir(path):
            names = sorted((n for n in os.listdir(path) if n.lower().endswith(IMAGE_EXTS) and os.path.isfile(os.path.join(path, n))), key=natural_key)
            files, info = [os.path.join(path, n) for n in names[:limit]], {"kind": "dir", "available": len(names)}
        elif os.path.isfile(path) and path.lower().endswith(".db3"):
            return load_bag(path, topic_suffix, limit)
        elif os.path.isfile(path) and path.lower().endswith(IMAGE_EXTS):
            files, info = [path], {"kind": "file", "available": 1}
        elif os.path.isfile(path):
            raise UsageError("%s: neither an image (.jpg/.jpeg/.png) nor a rosbag2 sqlite3 .db3 file" % path)
        else:
            raise UsageError("%s: no such file or directory" % path)
        frames = []
        for f in files:
            with open(f, "rb") as fh:
                data = fh.read()
            if data:
                frames.append((data, image_format(data, f)))
    except OSError as e:
        raise UsageError("%s: %s" % (path, e))
    return frames, info


# --- body kinds (add one here: a function args -> (bodies, source info)) ---
def bodies_yolox(a):
    if not a.frames or a.body_file:
        raise UsageError("--kind yolox needs --frames and does not use --body-file")
    frames, info = load_frames(a.frames, a.bag_topic_suffix, a.n + a.prewarm)
    if not frames:
        raise UsageError("%s: no usable frames (.jpg/.jpeg/.png files, or a bag topic with image data)" % a.frames)
    params = {"score_threshold": a.score_threshold, "nms_threshold": a.nms_threshold, "is_roi_overlap_segmentation": False, "is_publish_color_mask": False}
    bodies = [json.dumps({"images": [{"camera": "camera0", "data": base64.b64encode(d).decode("ascii"), "format": fmt}], "params": params},
                         separators=(",", ":")).encode() for d, fmt in frames]
    info.update(source=a.frames, count=len(frames))
    return bodies, info


def bodies_raw(a):
    if not a.body_file or a.frames:
        raise UsageError("--kind raw needs --body-file and does not use --frames")
    try:
        with open(a.body_file, "rb") as f:
            data = f.read()
    except OSError as e:
        raise UsageError("%s: %s" % (a.body_file, e))
    if not data:
        raise UsageError("%s: the body file is empty" % a.body_file)
    return [data], {"kind": "body-file", "source": a.body_file, "count": 1, "available": 1}


BODY_KINDS = {"yolox": bodies_yolox, "raw": bodies_raw}


# --- the stream ---
def server_closed(sock):
    """True when an idle kept-alive connection is readable: the server closed it (EOF, reset) or spoke out of turn."""
    try:
        return bool(select.select([sock], [], [], 0)[0])
    except (OSError, ValueError):
        return True


class Probe:
    """One persistent connection. send() never raises (Ctrl-C aside): a transport failure becomes row['error'] and the connection is closed."""

    def __init__(self, host, port, path, timeout):
        self.path = path
        self.conn = http.client.HTTPConnection(host, port, timeout=timeout)
        self.sent = 0                   # requests handed to send()
        self.reopens = 0                # successful reconnects after the first connection
        self.opened = False

    def send(self, body):
        self.sent += 1
        row = {"status": None, "error": None, "connect_failed": False, "stale": False, "total_ms": None, "timing": None, "bytes": len(body)}
        for _ in (1, 2):                                      # at most one retry: it runs on a fresh connection, which is never `reused`
            if self.conn.sock is not None and server_closed(self.conn.sock):       # closed by the server while idle: reconnect BEFORE sending
                self.conn.close()
                row["stale"] = True
            reused, written, connecting = self.conn.sock is not None, False, False
            t0 = time.perf_counter()
            try:
                if not reused:                                # the first connect, or after an error / a server `Connection: close`
                    connecting = True
                    self.conn.connect()
                    connecting = False
                    if self.opened:
                        self.reopens += 1
                    self.opened = True
                    t0 = time.perf_counter()                  # the connect is not part of the round trip
                self.conn.request("POST", self.path, body=body, headers={"Content-Type": "application/json", "Accept": "application/json"})
                written = True
                resp = self.conn.getresponse()
                data = resp.read()
                t_end = time.perf_counter()                   # the clock stops with the last byte, before any parsing
                row["status"] = resp.status
                break
            except (OSError, http.client.HTTPException) as e:
                t_end = time.perf_counter()
                self.conn.close()
                if reused and not written and isinstance(e, STALE):
                    row["stale"] = True                       # the write to a reused connection failed: not delivered completely, once more on a fresh one
                    continue
                row["error"], row["connect_failed"] = "%s: %s" % (type(e).__name__, e), connecting
                break
        row["t0"], row["rt_ms"] = t0, round((t_end - t0) * 1e3, 3)
        if row["status"] == 200:
            try:
                obj = json.loads(data)
            except ValueError:
                obj = None
            tm = obj.get("timing_ms") if isinstance(obj, dict) else None
            if isinstance(tm, dict):
                row["timing"] = tm
                if isinstance(tm.get("total"), (int, float)) and not isinstance(tm.get("total"), bool):
                    row["total_ms"] = float(tm["total"])
        return row


def run_phase(probe, bodies, n, interval=None):
    """n requests: back-to-back (interval None) or on the absolute schedule start + i*interval. -> (rows, stop): stop is None, "interrupted" or
    "unexpected error: ..." (the rows so far are kept). Raises Unreachable when the very first connection cannot be opened."""
    rows, start = [], time.perf_counter()
    try:
        for i in range(n):
            due = None if interval is None else start + i * interval
            if due is not None:
                wait = due - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            row = probe.send(bodies[i % len(bodies)])
            row.update(i=i, abs=probe.sent - 1, sched_s=None if due is None else round(i * interval, 6),
                       late_ms=None if due is None else round(max(0.0, row["t0"] - due) * 1e3, 3))
            rows.append(row)
            if probe.sent == 1 and row["connect_failed"]:
                raise Unreachable(row["error"])
    except Unreachable:
        raise
    except KeyboardInterrupt:
        return rows, "interrupted"
    except Exception as e:                                        # noqa: BLE001  (the report of the requests so far is still worth printing)
        traceback.print_exc()
        return rows, "unexpected error: %s: %s" % (type(e).__name__, e)
    return rows, None


# --- report ---
def stats(vals):
    """Nearest-rank percentiles; None for no values."""
    if not vals:
        return None
    s = sorted(vals)
    pick = lambda p: s[max(0, math.ceil(p / 100.0 * len(s)) - 1)]
    return {"n": len(s), "p50": pick(50), "p95": pick(95), "p99": pick(99), "max": s[-1]}


def brief(r):
    return {"index": r["i"], "absolute_index": r["abs"], "round_trip_ms": r["rt_ms"], "server_total_ms": r["total_ms"], "timing_ms": r["timing"], "status": r["status"]}


def summarize(rows, slow_ms):
    ok = [r for r in rows if r["status"] == 200]
    counts = {}
    for r in rows:
        key = "error" if r["status"] is None else str(r["status"])
        counts[key] = counts.get(key, 0) + 1
    outliers = []
    for k, r in enumerate(rows):
        if r["status"] is not None and r["rt_ms"] > slow_ms:
            outliers.append(dict(brief(r), scheduled_s=r["sched_s"], late_ms=r["late_ms"], request_bytes=r["bytes"],
                                 outside_server_ms=None if r["total_ms"] is None else round(r["rt_ms"] - r["total_ms"], 3),
                                 neighbours={"previous": brief(rows[k - 1]) if k else None, "next": brief(rows[k + 1]) if k + 1 < len(rows) else None}))
    return {"requests": len(rows), "ok": len(ok), "failed": len(rows) - len(ok), "status_counts": counts,
            "round_trip_ms": stats([r["rt_ms"] for r in ok]), "server_total_ms": stats([r["total_ms"] for r in ok if r["total_ms"] is not None]),
            "late_ms": stats([r["late_ms"] for r in rows if r["late_ms"] is not None]), "outliers": outliers,
            "failures": [{"index": r["i"], "absolute_index": r["abs"], "status": r["status"], "error": r["error"], "round_trip_ms": r["rt_ms"]}
                         for r in rows if r["status"] != 200]}


def build_report(a, info, interval, pre, rows, duration, probe, stop):
    pre_sum, sum_ = (summarize(pre, a.slow_ms) if a.prewarm else None), summarize(rows, a.slow_ms)
    stale = [r["abs"] for r in pre + rows if r["stale"]]
    rep = {"tool": SELF, "tag": a.tag, "url": a.url,
           "config": {"endpoint": "http://%s:%s%s" % (probe.conn.host, probe.conn.port, probe.path), "kind": a.kind, "n": a.n, "interval_s": interval,
                      "rate_hz": round(1.0 / interval, 3), "timeout_s": a.timeout, "slow_ms": a.slow_ms, "fail_over_ms": a.fail_over, "prewarm": a.prewarm},
           "frames": info, "prewarm": pre_sum, "stream": sum_, "connection_reopens": probe.reopens, "connection_reopened_stale": len(stale),
           "stale_request_indexes": stale, "duration_s": round(duration, 3), "stopped_early": stop}
    failed = sum(s["failed"] for s in (pre_sum, sum_) if s)
    over = 0 if a.fail_over is None else sum(1 for r in pre + rows if r["status"] is not None and r["rt_ms"] > a.fail_over)
    reasons = (["%d request(s) failed" % failed] if failed else []) + (["%d round trip(s) over %g ms" % (over, a.fail_over)] if over else [])
    rep["exit_code"] = 4 if stop else (1 if reasons else 0)
    rep["result"] = "stopped early: " + stop if stop else ("FAIL: " + ", ".join(reasons) if reasons else "ok")
    return rep


def ms(x):
    return "   -  " if x is None else "%6.1f" % x


def num(d):
    return "#%d" % d["index"] + ("" if d["absolute_index"] == d["index"] else " (absolute #%d)" % d["absolute_index"])


def render_text(rep):
    c, fr = rep["config"], rep["frames"]
    out = ["%s%s  %s" % (SELF, " [%s]" % rep["tag"] if rep["tag"] else "", c["endpoint"]),
           "frames: %d of %d available from %s (%s%s), kind %s" % (fr["count"], fr["available"], fr["source"], fr["kind"],
                                                                  ", topic " + fr["topic"] if "topic" in fr else "", c["kind"])]
    for name in ("prewarm", "stream"):
        s = rep[name]
        if s is None:
            continue
        pace = "back-to-back" if name == "prewarm" else "at %g Hz (interval %g ms)" % (c["rate_hz"], c["interval_s"] * 1e3)
        out += ["", "%s: %d requests %s, %d ok, %d failed; status %s" % (name, s["requests"], pace, s["ok"], s["failed"],
                                                                         ", ".join("%s x%d" % kv for kv in sorted(s["status_counts"].items())))]
        if name == "stream":
            st = rep["stale_request_indexes"]
            out.append("took %.2f s, %d connection reopen(s)%s%s" % (
                rep["duration_s"], rep["connection_reopens"], ", %d of them before requests whose idle connection the server had closed (absolute #%s%s)" % (
                    len(st), ",".join(map(str, st[:10])), ",..." if len(st) > 10 else "") if st else "", ", STOPPED EARLY" if rep["stopped_early"] else ""))
        out.append("%-18s %6s %6s %6s %6s" % ("", "p50", "p95", "p99", "max"))
        for label, key in (("round trip ms", "round_trip_ms"), ("server total ms", "server_total_ms"), ("late ms", "late_ms")):
            st = s[key]
            if st:
                out.append("%-18s %s %s %s %s" % (label, ms(st["p50"]), ms(st["p95"]), ms(st["p99"]), ms(st["max"])))
        out.append("outliers (round trip > %g ms): %d" % (c["slow_ms"], len(s["outliers"])))
        for o in s["outliers"]:
            late = "" if o["scheduled_s"] is None else ", due +%.3f s, sent %.1f ms late" % (o["scheduled_s"], o["late_ms"])
            split = ("= server total %.1f ms + outside the server %.1f ms" % (o["server_total_ms"], o["outside_server_ms"])
                     if o["server_total_ms"] is not None else "(the reply has no timing_ms.total)")
            out += ["  %s: round trip %.1f ms %s%s, HTTP %s, %d request bytes" % (num(o), o["round_trip_ms"], split, late, o["status"], o["request_bytes"]),
                    "      timing_ms %s" % json.dumps(o["timing_ms"])]
            for lbl in ("previous", "next"):
                nb = o["neighbours"][lbl]
                if nb:
                    out.append("      %-8s %s: round trip %.1f ms, timing_ms %s" % (lbl, num(nb), nb["round_trip_ms"], json.dumps(nb["timing_ms"])))
        for f in s["failures"]:
            out.append("  FAILED %s after %.1f ms: %s" % (num(f), f["round_trip_ms"], f["error"] or "HTTP %s" % f["status"]))
    return "\n".join(out + ["", "result: %s" % rep["result"]])


# --- main ---
def build_parser():
    ap = argparse.ArgumentParser(prog=SELF, allow_abbrev=False, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="server, http://HOST[:PORT][/prefix] (the scheme may be left out)")
    ap.add_argument("--frames", metavar="PATH", help="image directory, rosbag2 .db3 file or one image file (for --kind yolox)")
    ap.add_argument("--bag-topic-suffix", default="/compressed", metavar="S", help="bag topic: the first whose name ends with S (default /compressed)")
    ap.add_argument("--kind", choices=sorted(BODY_KINDS), default="yolox", help="request body: yolox (the node's body from --frames) or raw (--body-file)")
    ap.add_argument("--body-file", metavar="F", help="for --kind raw: the file whose bytes are sent every time")
    ap.add_argument("--path", default="/predict", help="request path appended to the URL (default /predict)")
    ap.add_argument("--score-threshold", type=float, default=0.35, metavar="X", help="yolox params.score_threshold (default 0.35, the node's)")
    ap.add_argument("--nms-threshold", type=float, default=0.7, metavar="X", help="yolox params.nms_threshold (default 0.7, the node's)")
    ap.add_argument("--n", type=int, default=130, help="requests in the paced stream (default 130)")
    pace = ap.add_mutually_exclusive_group()
    pace.add_argument("--rate-hz", type=float, metavar="HZ", help="requests per second (default 10)")
    pace.add_argument("--interval", type=float, metavar="S", help="seconds between requests (default 0.1)")
    ap.add_argument("--timeout", type=float, default=5.0, metavar="S", help="socket timeout of one request (default 5)")
    ap.add_argument("--slow-ms", type=float, default=60.0, metavar="MS", help="a request slower than this is an outlier (default 60)")
    ap.add_argument("--fail-over", type=float, metavar="MS", help="exit 1 when any round trip, prewarm included, exceeds MS (default: never)")
    ap.add_argument("--prewarm", type=int, default=0, metavar="N", help="N back-to-back requests before the paced stream, reported apart (default 0)")
    ap.add_argument("--json", action="store_true", help="print ONE JSON object instead of the text report")
    ap.add_argument("--tag", default="", help="free label, echoed in the report")
    return ap


def run(ap, a):
    numbers = (a.rate_hz, a.interval, a.timeout, a.slow_ms, a.fail_over, a.score_threshold, a.nms_threshold)
    if not all(x is None or math.isfinite(x) for x in numbers):
        ap.error("every numeric option must be a finite number")
    for ok, msg in ((a.n >= 1, "--n must be >= 1"), (a.prewarm >= 0, "--prewarm must be >= 0"), (a.timeout > 0, "--timeout must be > 0"),
                    (a.slow_ms >= 0, "--slow-ms must be >= 0"), (a.fail_over is None or a.fail_over > 0, "--fail-over must be > 0"),
                    ((a.rate_hz is None or a.rate_hz > 0) and (a.interval is None or a.interval > 0), "--rate-hz and --interval must be > 0"),
                    (0 <= a.score_threshold <= 1 and 0 <= a.nms_threshold <= 1, "--score-threshold and --nms-threshold must lie in [0, 1]"),
                    (a.path.startswith("/"), "--path must start with /")):
        if not ok:
            ap.error(msg)
    u = urllib.parse.urlparse(a.url if "://" in a.url else "http://" + a.url)
    try:
        port = u.port or 80
    except ValueError:
        port = None
    if u.scheme != "http" or not u.hostname or port is None:
        raise UsageError("URL must be http://HOST[:PORT], got %r" % a.url)
    bodies, info = BODY_KINDS[a.kind](a)
    interval = a.interval if a.interval is not None else 1.0 / (a.rate_hz or 10.0)
    probe = Probe(u.hostname, port, u.path.rstrip("/") + a.path, a.timeout)
    pre, rows, duration, stop = [], [], 0.0, None
    try:
        if a.prewarm:
            pre, stop = run_phase(probe, bodies, a.prewarm)
        if not stop:
            t0 = time.perf_counter()
            rows, stop = run_phase(probe, bodies, a.n, interval)
            duration = time.perf_counter() - t0
    finally:
        probe.conn.close()
    rep = build_report(a, info, interval, pre, rows, duration, probe, stop)
    print(json.dumps(rep) if a.json else render_text(rep))
    return rep["exit_code"]


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    try:
        return run(ap, a)
    except UsageError as e:
        print("%s: %s" % (SELF, e), file=sys.stderr)
        return 2
    except Unreachable as e:
        print("%s: server unreachable, the first connection failed: %s" % (SELF, e), file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("%s: interrupted" % SELF, file=sys.stderr)
        return 4
    except Exception:                                           # noqa: BLE001
        print("%s: unexpected error\n%s" % (SELF, traceback.format_exc()), file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
