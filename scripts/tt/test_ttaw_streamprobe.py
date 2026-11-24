#!/usr/bin/env python3
"""test_ttaw_streamprobe.py - chip-free tests of scripts/tt/ttaw_streamprobe.py (the paced request stream probe).

  python3 -B -I scripts/tt/test_ttaw_streamprobe.py

Hand-run, no pytest. One line per check (`PASS what` / `FAIL what`), then a last line `test_ttaw_streamprobe: N checks passed` (or `M FAILED`).
Exit 0 only when nothing FAILed. Every request goes to a FAKE server started inside this process (http.server.ThreadingHTTPServer, HTTP/1.1
keep-alive, a random free port on 127.0.0.1) that can answer with a timing_ms dict, sleep at a chosen request number, answer 500 or close the
connection there. The real model servers (port 20000 and the others), the chip and docker are never contacted; the probe runs as a subprocess
with a temporary cwd and HOME. Timing assertions use wide margins (the checks pin behaviour, not milliseconds). Takes about 14 s.
"""
import base64
import contextlib
import http.server
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "ttaw_streamprobe.py")
sys.path.insert(0, HERE)
import ttaw_streamprobe as sp  # noqa: E402

PASSED, FAILED = [0], []
TMP = tempfile.mkdtemp(prefix="test_streamprobe_")
CWD = os.path.join(TMP, "cwd")
HOME = os.path.join(TMP, "home")
ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": HOME}
PNG = b"\x89PNG\r\n\x1a\n"
SERVERS = []
FRAMES = os.path.join(TMP, "frames_dir")
FRAME_FILES = {"a.jpg": b"\xff\xd8\xff\xe0a-jpeg", "b.jpeg": b"\xff\xd8\xff\xe0b-jpeg", "c.png": PNG + b"cc", "d.png": b"not really a png"}


def check(cond, what, detail=""):
    if cond:
        PASSED[0] += 1
        print("PASS %s" % what)
    else:
        FAILED.append(what)
        print("FAIL %s" % what)
        for line in str(detail).splitlines()[:12]:
            print("     %s" % line)
    sys.stdout.flush()
    return bool(cond)


# --- the fake server ---
class FakeServer(object):
    """Request numbers are 0-based and count every POST the server receives. pause: {n: (ms, counted_in_total)}; status: {n: code}; close_at: {n}
    (no reply, the connection is closed); idle_close_s: close an idle keep-alive connection after that many seconds; reset_mid_reply_at: {n}
    (send the headers and 10 of 100 promised body bytes, then reset the connection); hold_close: {n: ms} (read the request, wait, then close without
    a reply: the request was fully sent and may have been processed); half_close_after: {n} (after the reply to request n the server shuts down its
    sending side but keeps reading: a request written afterwards is accepted by the server and can never be answered)."""

    def __init__(self, base_ms=5.0, pause=None, status=None, close_at=(), timing=True, idle_close_s=None, reset_mid_reply_at=(), hold_close=None, half_close_after=()):
        self.base_ms, self.pause, self.status, self.close_at, self.timing = base_ms, pause or {}, status or {}, set(close_at), timing
        self.reset_at, self.hold_close, self.half_close_after = set(reset_mid_reply_at), hold_close or {}, set(half_close_after)
        self.lock = threading.Lock()
        self.requests = []
        fake, idle = self, idle_close_s

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = idle                                              # the server closes a keep-alive connection that stays idle this long
            wbufsize = 65536                                            # headers + body leave in one write (two small writes cost a 40 ms Nagle / delayed-ACK stall)

            def log_message(self, *args):
                pass

            def do_POST(self):
                fake.handle(self)

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):          # a client that gave up (timeout test) is not an error here
                pass

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        assert self.port != 20000, "refusing to use the production YOLOX port"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()     # shutdown() waits one poll interval
        SERVERS.append(self)

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self.port

    def handle(self, h):
        body = h.rfile.read(int(h.headers.get("Content-Length") or 0))
        with self.lock:
            n = len(self.requests)
            self.requests.append({"path": h.path, "body": body, "ctype": h.headers.get("Content-Type"), "client": h.client_address})
        if n in self.close_at or n in self.hold_close:
            time.sleep(self.hold_close.get(n, 0) / 1000.0)
            h.close_connection = True                                  # no reply at all
            return
        if n in self.reset_at:
            h.send_response(200)
            h.send_header("Content-Length", "100")
            h.end_headers()
            h.wfile.write(b"0123456789")
            h.wfile.flush()
            time.sleep(0.1)                                            # the client has the headers and waits for the rest of the body
            h.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            h.rfile.close()
            h.wfile.close()
            h.connection.close()                                       # RST, not FIN
            h.close_connection = True
            return
        spent = self.base_ms
        time.sleep(self.base_ms / 1000.0)
        if n in self.pause:
            ms, counted = self.pause[n]
            time.sleep(ms / 1000.0)
            spent += ms if counted else 0
        code = self.status.get(n, 200)
        payload = {"detections": []}
        if code == 200 and self.timing:
            payload["timing_ms"] = {"total": spent, "preprocess": 1.0, "device": max(0.0, spent - 2.0)}
        data = json.dumps(payload).encode()
        h.send_response(code)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)
        if n in self.half_close_after:
            h.wfile.flush()
            h.connection.shutdown(socket.SHUT_WR)                      # FIN to the client; the server still reads whatever the client writes next

    def clients(self):
        return len(set(r["client"] for r in self.requests))

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def run_cli(*args):
    p = subprocess.run([sys.executable, "-B", "-I", SCRIPT] + [str(a) for a in args], cwd=CWD, env=ENV, capture_output=True, text=True, timeout=90)
    return p.returncode, p.stdout, p.stderr


def run_json(url, *args):
    rc, out, err = run_cli(url, "--json", *args)
    try:
        return rc, json.loads(out), err
    except ValueError:
        return rc, None, "stdout was not JSON: %r stderr: %r" % (out[:300], err[:300])


# --- fixtures ---
def jpeg(tag):
    return b"\xff\xd8\xff\xe0" + bytes(range(40)) + tag.encode() + b"\xff\xd9"


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def cdr_row(frame_id, fmt, data, big=False):
    """One CDR sensor_msgs/CompressedImage row, built independently of the parser: alignment is relative to the byte after the 4-byte header."""
    e = ">" if big else "<"
    b = bytearray(struct.pack(e + "iI", 1700000000, 5))
    for s in (frame_id, fmt):
        b += b"\0" * (-len(b) % 4)
        raw = s.encode() + b"\0"
        b += struct.pack(e + "I", len(raw)) + raw
    b += b"\0" * (-len(b) % 4)
    b += struct.pack(e + "I", len(data)) + data
    return (b"\x00\x00\x00\x00" if big else b"\x00\x01\x00\x00") + bytes(b)


def make_bag(path, rows, topic="/camera/front/compressed", ttype="sensor_msgs/msg/CompressedImage"):
    """rows: [(timestamp, blob)] inserted in the order given. A decoy topic with garbage comes first by id."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("create table topics (id integer primary key, name text, type text, serialization_format text, offered_qos_profiles text)")
    con.execute("create table messages (id integer primary key, topic_id integer, timestamp integer, data blob)")
    con.execute("insert into topics values (1, '/lidar/points', 'sensor_msgs/msg/PointCloud2', 'cdr', '')")
    con.execute("insert into topics values (2, ?, ?, 'cdr', '')", (topic, ttype))
    con.execute("insert into messages (topic_id, timestamp, data) values (1, 5, ?)", (b"garbage",))
    for ts, blob in rows:
        con.execute("insert into messages (topic_id, timestamp, data) values (2, ?, ?)", (ts, blob))
    con.commit()
    con.close()
    return path


def sent_images(server):
    """(decoded image bytes, format) of every body the fake server received."""
    out = []
    for r in server.requests:
        img = json.loads(r["body"])["images"][0]
        out.append((base64.b64decode(img["data"]), img["format"]))
    return out


class StubProbe(object):
    """The part of Probe that run_phase uses, with rows that need no server."""

    def __init__(self):
        self.sent = 0

    def send(self, body):
        self.sent += 1
        return {"status": 200, "error": None, "connect_failed": False, "stale": False, "total_ms": None, "timing": None, "bytes": len(body), "t0": 0.0, "rt_ms": 1.0}


class Clock(object):
    """Stands in for the time module inside sp: the first perf_counter() values are scripted, later ones are the real clock; sleep() records its
    argument and refuses a negative one like time.sleep does."""

    def __init__(self, values):
        self.values, self.slept = list(values), []

    def perf_counter(self):
        return self.values.pop(0) if self.values else time.perf_counter()

    def sleep(self, seconds):
        if seconds < 0:
            raise ValueError("sleep length must be non-negative")
        self.slept.append(seconds)


# --- sections ---
def sec_units():
    check(sp.stats(list(range(1, 101))) == {"n": 100, "p50": 50, "p95": 95, "p99": 99, "max": 100}, "stats: nearest-rank p50/p95/p99/max of 1..100")
    check(sp.stats([]) is None and sp.stats([7.0])["p99"] == 7.0, "stats: no values -> None, one value -> that value")
    for big in (False, True):
        bad = []
        for fid in ("", "c", "ab", "abc", "camera_front"):          # frame_id with its NUL: 1, 2, 3, 4, 13 bytes -> 3, 2, 1, 0, 3 bytes of padding
            for fmt in ("jpeg", "png", "jp", "j"):                  # format with its NUL: 5, 4, 3, 2 bytes -> 3, 0, 1, 2 bytes of padding
                got = sp.parse_compressed_image(cdr_row(fid, fmt, b"\x01\x02\x03", big))
                if got != (fmt, b"\x01\x02\x03"):
                    bad.append((fid, fmt, got))
        check(not bad, "CDR parse, %s endian: padding of 0, 1, 2 and 3 bytes after the frame_id and after the format string, every combination" % ("big" if big else "little"), bad[:3])
    check(sp.image_format(PNG + b"x", "a.jpg") == "png" and sp.image_format(b"\xff\xd8x", "a.png") == "jpeg", "image_format: magic bytes beat the name")
    check(sp.image_format(b"zz", "a.PNG") == "png" and sp.image_format(b"zz", "rgb8; png compressed") == "png" and sp.image_format(b"zz", "a.jpg") == "jpeg",
          "image_format: no magic -> the name or format string decides")

    def row(i, status, rt, total=None):
        return {"i": i, "abs": i, "status": status, "rt_ms": rt, "total_ms": total, "timing": None, "sched_s": None, "late_ms": None, "bytes": 1,
                "error": None if status else "boom"}
    rows = [row(0, 200, 10.0, 8.0), row(1, 200, 20.0, 18.0), row(2, 200, 30.0, 28.0), row(3, 500, 900.0, 899.0), row(4, None, 5000.0)]
    sm = sp.summarize(rows, 60)
    check(sm["round_trip_ms"] == {"n": 3, "p50": 20.0, "p95": 30.0, "p99": 30.0, "max": 30.0} and sm["server_total_ms"]["n"] == 3 and sm["server_total_ms"]["max"] == 28.0,
          "percentiles are computed over the HTTP 200 requests only (a slow 500 and a timeout are not in them)", sm["round_trip_ms"])
    quiet_a, quiet_b = socket.socketpair()
    junk_a, junk_b = socket.socketpair()
    eof_a, eof_b = socket.socketpair()
    junk_b.send(b"x")
    eof_b.close()
    states = (sp.server_closed(quiet_a), sp.server_closed(junk_a), sp.server_closed(eof_a))
    for sk in (quiet_a, quiet_b, junk_a, junk_b, eof_a):
        sk.close()
    check(states == (False, True, True), "server_closed: a quiet idle connection -> False; EOF or unsolicited bytes -> True", states)
    check(sm["failed"] == 2 and sm["status_counts"] == {"200": 3, "500": 1, "error": 1} and [o["index"] for o in sm["outliers"]] == [3] and [f["index"] for f in sm["failures"]] == [3, 4],
          "summarize: a slow 500 is an outlier AND a failure, a transport error is a failure only", sm["outliers"])


def sec_frames_dir():
    d, files = FRAMES, FRAME_FILES
    srv = FakeServer()
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 9, "--rate-hz", 100)
    check(rc == 0 and rep is not None and rep["stream"]["ok"] == 9, "directory source: exit 0, 9 requests answered", (rc, err))
    want = [files[n] for n in ("a.jpg", "b.jpeg", "c.png", "d.png")]
    got = sent_images(srv)
    check([g[0] for g in got] == [want[i % 4] for i in range(9)], "directory source: files sorted by name, .txt and sub-directory skipped, cycled; base64 round trip equals the file bytes")
    check([g[1] for g in got[:4]] == ["jpeg", "jpeg", "png", "png"], "directory source: format from magic bytes, else from the extension", [g[1] for g in got[:4]])
    check(rep["frames"]["count"] == 4 and rep["frames"]["available"] == 4 and rep["frames"]["kind"] == "dir", "directory source: the report says 4 frames, kind dir", rep["frames"])
    # the body shape of the Autoware YOLOX node
    body = json.loads(srv.requests[0]["body"])
    check(sorted(body) == ["images", "params"] and len(body["images"]) == 1, "yolox body: top-level keys images + params, one image", sorted(body))
    check(sorted(body["images"][0]) == ["camera", "data", "format"] and body["images"][0]["camera"] == "camera0", "yolox body: image keys camera/data/format, camera0")
    check(body["params"] == {"score_threshold": 0.35, "nms_threshold": 0.7, "is_roi_overlap_segmentation": False, "is_publish_color_mask": False},
          "yolox body: params as the node sends them (0.35 / 0.7 / false / false)", body["params"])
    node_body = ('{"images":[{"camera":"camera0","data":"%s","format":"jpeg"}],"params":{"score_threshold":0.35,"nms_threshold":0.7,'
                 '"is_roi_overlap_segmentation":false,"is_publish_color_mask":false}}' % base64.b64encode(files["a.jpg"]).decode()).encode()
    check(srv.requests[0]["body"] == node_body, "yolox body: byte for byte the node's compact JSON (patch 0003 build_tt_request)")
    check(all(r["path"] == "/predict" and r["ctype"] == "application/json" for r in srv.requests), "POST /predict with Content-Type application/json")
    check(srv.clients() == 1 and rep["connection_reopens"] == 0, "all requests ride ONE persistent connection", (srv.clients(), rep["connection_reopens"]))
    check(rep["stream"]["requests"] == 9 and rep["stream"]["status_counts"] == {"200": 9}, "stream counts: 9 requests, status {200: 9}", rep["stream"]["status_counts"])
    srv.close()
    srv = FakeServer()
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 1, "--score-threshold", 0.5, "--nms-threshold", 0.45)
    prm = json.loads(srv.requests[0]["body"])["params"] if srv.requests else {}
    check(rc == 0 and prm.get("score_threshold") == 0.5 and prm.get("nms_threshold") == 0.45, "--score-threshold / --nms-threshold reach the request", (rc, err, prm))
    srv.close()
    srv = FakeServer()
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 2, "--prewarm", 1, "--rate-hz", 100)
    check(rc == 0 and rep["frames"]["count"] == 3 and rep["frames"]["available"] == 4 and len(srv.requests) == 3, "only the first --n + --prewarm frames are loaded (3 of 4)", rep and rep["frames"])
    srv.close()
    nd = os.path.join(TMP, "natural")
    names = ("frame10.jpg", "frame2.jpg", "frame1.jpg", "Frame3.JPG")
    for n in names:
        put(os.path.join(nd, n), jpeg(n))
    frames, info = sp.load_frames(nd, "/compressed", 99)
    check([f[0] for f in frames] == [jpeg(n) for n in ("frame1.jpg", "frame2.jpg", "Frame3.JPG", "frame10.jpg")] and info["available"] == 4,
          "directory source: natural name order (frame2 before frame10), the extension match ignores case", info)
    frames, info = sp.load_frames(nd, "/compressed", 2)
    check([f[0] for f in frames] == [jpeg("frame1.jpg"), jpeg("frame2.jpg")] and info["available"] == 4, "directory source: only the first `limit` files are read", info)


def sec_bag():
    d = os.path.join(TMP, "bagdir")
    fa, fb, fc, fd = jpeg("A"), PNG + b"B", jpeg("C"), b"D-bytes-without-magic"
    rows = [(30, cdr_row("c", "jpeg", fc)), (10, cdr_row("camera_front", "jpeg", fa)), (20, cdr_row("cam", "png", fb)),
            (40, cdr_row("camera_rear_x", "rgb8; png compressed", fd, big=True))]
    bag = make_bag(os.path.join(d, "t.db3"), rows)
    before = (open(bag, "rb").read(), sorted(os.listdir(d)))
    srv = FakeServer()
    rc, rep, err = run_json(srv.url, "--frames", bag, "--n", 6, "--rate-hz", 100)
    check(rc == 0 and rep is not None and rep["stream"]["ok"] == 6, "bag source: exit 0", (rc, err))
    got = sent_images(srv)
    check([g[0] for g in got] == [fa, fb, fc, fd, fa, fb], "bag source: rows in timestamp order, decoy topic ignored, CDR alignment and both endians parsed, cycled", [g[0][:8] for g in got])
    check([g[1] for g in got[:4]] == ["jpeg", "png", "jpeg", "png"], "bag source: format from the magic bytes / the CDR format string", [g[1] for g in got[:4]])
    check(rep["frames"]["kind"] == "bag" and rep["frames"]["topic"] == "/camera/front/compressed" and rep["frames"]["count"] == 4, "bag source: report names the topic and 4 frames", rep["frames"])
    check((open(bag, "rb").read(), sorted(os.listdir(d))) == before, "bag source: the bag file is unchanged and no -journal / -wal appeared beside it")
    srv.close()
    srv = FakeServer()
    rc, rep, err = run_json(srv.url, "--frames", bag, "--n", 3, "--rate-hz", 100)
    check(rc == 0 and rep["frames"]["count"] == 3 and rep["frames"]["available"] == 4 and [g[0] for g in sent_images(srv)] == [fa, fb, fc],
          "bag source: LIMIT n + prewarm in the query: 3 of 4 rows read, in timestamp order", rep and rep["frames"])
    srv.close()
    ghost = os.path.join(d, "ghost.db3")
    try:
        sp.load_bag(ghost, "/compressed", 5)
        raised = None
    except sp.UsageError as e:
        raised = e
    check(raised is not None and not os.path.exists(ghost), "load_bag on a missing file: usage error and the file is NOT created (sqlite creates it unless mode=ro)", raised)
    real_connect, calls = sqlite3.connect, []

    def spy(*a, **k):
        calls.append((a, k))
        return real_connect(*a, **k)
    sqlite3.connect = spy
    try:
        sp.load_bag(bag, "/compressed", 5)
    finally:
        sqlite3.connect = real_connect
    check(len(calls) == 1 and "mode=ro" in calls[0][0][0] and calls[0][1].get("uri") is True, "load_bag opens the bag through a mode=ro URI", calls)
    bad = closed_port()
    for what, args, want in (
            ("a topic suffix that matches nothing", [bag, "--bag-topic-suffix", "/nothing"], "no topic"),
            ("a matching topic of the wrong type", [make_bag(os.path.join(d, "s.db3"), rows, "/x/compressed", "std_msgs/msg/String")], "not sensor_msgs/CompressedImage"),
            ("a matching topic without messages", [make_bag(os.path.join(d, "e.db3"), [])], "no usable frames"),
            ("a row that is not CDR", [make_bag(os.path.join(d, "r.db3"), [(1, b"\x00\x01\x00\x00abc")])], "not a CDR"),
            ("a .db3 file that is not sqlite", [put(os.path.join(d, "g.db3"), b"this is not a database at all" * 10)], "cannot read the bag"),
            ("a bag that does not exist", [os.path.join(d, "missing.db3")], "no such file")):
        rc, out, err = run_cli("http://127.0.0.1:%d" % bad, "--frames", *args)
        check(rc == 2 and out == "" and want in err, "bag usage error -> exit 2: %s" % what, (rc, out, err))
    check(not os.path.exists(os.path.join(d, "missing.db3")), "a missing bag named on the command line is not created either")


def sec_single_and_raw():
    f = put(os.path.join(TMP, "one", "frame.png"), PNG + b"single")
    srv = FakeServer()
    rc, rep, err = run_json("127.0.0.1:%d" % srv.port, "--frames", f, "--n", 3, "--rate-hz", 100)        # URL without a scheme
    check(rc == 0 and [g for g in sent_images(srv)] == [(PNG + b"single", "png")] * 3, "single file source: cycled, URL without http:// accepted", (rc, err))
    srv.close()
    payload = json.dumps({"anything": [1, 2, 3]}).encode()
    bf = put(os.path.join(TMP, "one", "body.json"), payload)
    srv = FakeServer()
    rc, rep, err = run_json(srv.url + "/v1/", "--kind", "raw", "--body-file", bf, "--n", 3, "--rate-hz", 100, "--path", "/infer")
    check(rc == 0 and [r["body"] for r in srv.requests] == [payload] * 3, "raw kind: the body file's bytes are sent unchanged every time", (rc, err))
    check(all(r["path"] == "/v1/infer" and r["ctype"] == "application/json" for r in srv.requests), "raw kind: URL path prefix + --path, Content-Type application/json")
    srv.close()
    bad = "http://127.0.0.1:%d" % closed_port()
    for what, args in (("raw without --body-file", ["--kind", "raw"]), ("raw with --frames", ["--kind", "raw", "--body-file", bf, "--frames", f]),
                       ("yolox without --frames", []), ("yolox with --body-file", ["--frames", f, "--body-file", bf])):
        rc, out, err = run_cli(bad, *args)
        check(rc == 2 and out == "", "usage error -> exit 2: %s" % what, (rc, out, err))
    mcap = put(os.path.join(TMP, "one", "bag.mcap"), b"\x89MCAP0\r\n" + b"x" * 64)
    rc, out, err = run_cli(bad, "--frames", mcap)
    check(rc == 2 and out == "" and ".mcap" in err, "a single file that is not an image or a .db3 (a .mcap bag) -> exit 2, not sent as jpeg", (rc, out, err))


def sec_pacing():
    clock = Clock([100.0, 99.0])                   # start, then ONE reading before the due time; a second reading would be the real clock, far later
    sp.time = clock
    try:
        rows, stop = sp.run_phase(StubProbe(), [b"x"], 1, 0.1)
    finally:
        sp.time = time
    check(stop is None and len(rows) == 1 and clock.slept == [1.0], "run_phase takes ONE clock reading per wait: the due time passing between two readings cannot give a negative sleep", (stop, clock.slept))
    body = b'{"x": 1}'
    srv = FakeServer(pause={3: (800, False)})                      # request 3 stalls for 0.8 s
    probe = sp.Probe("127.0.0.1", srv.port, "/predict", 5.0)
    t0 = time.perf_counter()
    rows, stop = sp.run_phase(probe, [body], 24, 0.05)
    elapsed = time.perf_counter() - t0
    probe.conn.close()
    slow = [r["i"] for r in rows if r["rt_ms"] > 700]
    check(stop is None and len(rows) == 24 and slow == [3] and all(r["status"] == 200 for r in rows), "pacing scenario: 24 requests answered, only request 3 stalled", slow)
    check(23 * 0.05 < elapsed < 23 * 0.05 + 0.45, "schedule is absolute: 24 requests at 20 Hz with a 0.8 s stall took %.2f s (a shifted schedule would take 2.1 s)" % elapsed, elapsed)
    check([r["sched_s"] for r in rows] == [round(i * 0.05, 6) for i in range(24)], "the scheduled offsets are i * interval, not shifted by the stall")
    check(rows[4]["late_ms"] > 600, "the request after the stall is late (%.0f ms) ..." % rows[4]["late_ms"], rows[4]["late_ms"])
    gap = rows[4]["t0"] - (rows[3]["t0"] + rows[3]["rt_ms"] / 1e3)
    check(gap < 0.2, "... and goes out at once (%.0f ms after the stalled reply), not after another full interval" % (gap * 1e3), gap)
    check(rows[3]["late_ms"] < 200 and probe.reopens == 0, "the stalled request itself was sent on time; a slow reply does not reconnect", rows[3]["late_ms"])
    srv.close()
    srv = FakeServer(base_ms=40)                                   # a server that takes most of the interval: a relative schedule drifts, an absolute one does not
    probe = sp.Probe("127.0.0.1", srv.port, "/predict", 5.0)
    rows, stop = sp.run_phase(probe, [body], 12, 0.05)
    drift = max(abs((r["t0"] - rows[0]["t0"]) - r["i"] * 0.05) for r in rows)
    check(len(rows) == 12 and drift < 0.2, "12 requests at 20 Hz against a 40 ms server stay on the schedule (largest drift %.0f ms; sleeping one interval after each reply would drift 500 ms)" % (drift * 1e3), drift)
    srv.close()
    srv = FakeServer()
    probe = sp.Probe("127.0.0.1", srv.port, "/predict", 5.0)
    real_connect = probe.conn.connect

    def slow_connect():
        time.sleep(0.3)
        real_connect()
    probe.conn.connect = slow_connect
    rows, stop = sp.run_phase(probe, [body], 2, 0.05)
    check(rows[0]["rt_ms"] < 150 and rows[0]["late_ms"] >= 250, "a slow connect (0.3 s) is not in the first round trip (%.0f ms) but shows as late (%.0f ms)" % (rows[0]["rt_ms"], rows[0]["late_ms"]), rows[0])

    class SlowJson(object):
        @staticmethod
        def loads(data):
            time.sleep(0.2)
            return json.loads(data)
    sp.json = SlowJson
    try:
        row = probe.send(body)
    finally:
        sp.json = json
    check(row["status"] == 200 and row["total_ms"] == 5.0 and row["rt_ms"] < 120, "the round trip stops at the last reply byte: 0.2 s of client-side JSON parsing is not in it (%.0f ms)" % row["rt_ms"], row)
    probe.conn.close()
    srv.close()


def sec_outliers():
    for counted in (True, False):
        srv = FakeServer(pause={7: (300, counted)})
        rc, rep, err = run_json(srv.url, "--frames", FRAMES, "--n", 12, "--rate-hz", 50, "--slow-ms", 150)
        s = rep["stream"] if rep else {}
        outs = s.get("outliers", [])
        name = "pause inside the server's total" if counted else "pause NOT counted in the server's total"
        check(rc == 0 and [o["index"] for o in outs] == [7], "%s: exit 0 (no --fail-over), exactly request 7 is an outlier" % name, (rc, err, [o["index"] for o in outs]))
        if len(outs) != 1:
            srv.close()
            continue
        o = outs[0]
        check(o["round_trip_ms"] >= 300 and o["status"] == 200 and o["request_bytes"] > 0, "%s: round trip >= 300 ms, status and request bytes recorded" % name, o)
        check(abs(o["outside_server_ms"] - (o["round_trip_ms"] - o["server_total_ms"])) < 0.01, "%s: outside_server_ms = round trip - server total" % name, o)
        if counted:
            check(o["server_total_ms"] >= 300 and abs(o["outside_server_ms"]) < 150, "pause inside total: the time is the server's (outside part small)", o)
        else:
            check(o["server_total_ms"] < 100 and o["outside_server_ms"] >= 250, "pause not in total: the time is OUTSIDE the server's handler", o)
        nb = o["neighbours"]
        check(nb["previous"]["index"] == 6 and nb["next"]["index"] == 8 and nb["previous"]["timing_ms"]["total"] > 0, "%s: neighbours #6 and #8 with their timing_ms" % name, nb)
        check(o["timing_ms"] is not None and set(o["timing_ms"]) >= {"total", "preprocess", "device"} and o["scheduled_s"] == 0.14, "%s: the server's timing breakdown and the scheduled offset are kept" % name, o)
        check(s["round_trip_ms"]["max"] >= 300 and s["round_trip_ms"]["p50"] < 150 and s["server_total_ms"]["n"] == 12, "%s: percentile blocks present (p50 small, max >= 300)" % name, s["round_trip_ms"])
        if not counted:
            srv.close()
            srv = FakeServer(pause={7: (300, False)})
            rc, out, err = run_cli(srv.url, "--frames", FRAMES, "--n", 12, "--rate-hz", 50, "--slow-ms", 150, "--tag", "t1")
            m = re.search(r"#7: round trip [0-9.]+ ms = server total [0-9.]+ ms \+ outside the server ([0-9.]+) ms", out)
            check(rc == 0 and m and float(m.group(1)) >= 250 and "result: ok" in out and "[t1]" in out, "text report: outlier block with the round-trip split, tag, result line", out)
            check("p99" in out and "round trip ms" in out and "server total ms" in out and "outliers (round trip > 150 ms): 1" in out, "text report: summary table and outlier count", out)
            check("previous #6" in out and "next     #8" in out, "text report: both neighbours", out)
        srv.close()
    srv = FakeServer(pause={4: (300, True)}, timing=False)
    rc, rep, err = run_json(srv.url, "--frames", FRAMES, "--n", 8, "--rate-hz", 50, "--slow-ms", 150)
    o = rep["stream"]["outliers"][0] if rep and rep["stream"]["outliers"] else {}
    check(rc == 0 and o.get("index") == 4 and o["timing_ms"] is None and o["outside_server_ms"] is None and rep["stream"]["server_total_ms"] is None,
          "a server without timing_ms: the outlier is still found, the split is null", (rc, err, o))
    srv.close()


def sec_fail_over():
    d = FRAMES
    srv = FakeServer(pause={4: (300, True)})
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 10, "--rate-hz", 50, "--fail-over", 150)
    check(rc == 1 and rep["exit_code"] == 1 and rep["result"].startswith("FAIL") and "over 150" in rep["result"], "--fail-over 150 with a 300 ms stall -> exit 1", (rc, rep and rep["result"], err))
    srv.close()
    srv = FakeServer(pause={4: (300, True)})
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 10, "--rate-hz", 50, "--fail-over", 5000)
    check(rc == 0 and rep["result"] == "ok", "--fail-over 5000 with the same stall -> exit 0", (rc, rep and rep["result"], err))
    srv.close()
    srv = FakeServer(status={3: 500})
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 8, "--rate-hz", 50, "--slow-ms", 400)
    s = rep["stream"]
    check(rc == 1 and s["status_counts"] == {"200": 7, "500": 1} and s["failed"] == 1 and [f["index"] for f in s["failures"]] == [3] and s["failures"][0]["status"] == 500,
          "an HTTP 500 at request 3 -> exit 1, counted and listed as a failure, the other 7 answered", (rc, s["status_counts"], s["failures"]))
    check(len(srv.requests) == 8 and rep["connection_reopens"] == 0 and s["outliers"] == [], "the stream continues after a 500 on the same connection; a fast 500 is a failure, not an outlier", (len(srv.requests), rep["connection_reopens"]))
    srv.close()


def sec_prewarm():
    d = FRAMES
    srv = FakeServer(pause={2: (300, True), 7: (300, True)})
    rc, rep, err = run_json(srv.url, "--frames", d, "--prewarm", 5, "--n", 6, "--rate-hz", 50, "--slow-ms", 150)
    pre, s = rep["prewarm"], rep["stream"]
    check(rc == 0 and pre["requests"] == 5 and [o["index"] for o in pre["outliers"]] == [2] and s["requests"] == 6 and [o["index"] for o in s["outliers"]] == [2],
          "prewarm: 5 back-to-back requests reported apart, its outlier (#2) listed there, the paced stream's own outlier is #2 of the stream", (rc, err, pre and pre["outliers"], s["outliers"]))
    check(pre["outliers"][0]["absolute_index"] == 2 and s["outliers"][0]["absolute_index"] == 7 and "#2 (absolute #7)" in sp.render_text(rep),
          "absolute index counts the prewarm too: stream #2 is request 7 overall (json and text)", s["outliers"][0])
    check(len(srv.requests) == 11 and srv.clients() == 1 and pre["late_ms"] is None, "prewarm: same connection as the stream, 11 requests in all, no schedule in the prewarm block", (len(srv.requests), srv.clients()))
    srv.close()
    srv = FakeServer(pause={2: (300, True)})
    rc, rep, err = run_json(srv.url, "--frames", d, "--prewarm", 5, "--n", 6, "--rate-hz", 50, "--fail-over", 150)
    check(rc == 1 and rep["stream"]["outliers"] == [], "--fail-over also counts a stall that happened in the prewarm -> exit 1", (rc, rep["result"]))
    srv.close()


def sec_json_and_text():
    d = FRAMES
    srv = FakeServer()
    rc, out, err = run_cli(srv.url, "--frames", d, "--n", 4, "--rate-hz", 100, "--json", "--tag", "j")
    try:
        rep = json.loads(out)
    except ValueError:
        rep = None
    check(rc == 0 and rep is not None and len(out.strip().splitlines()) == 1 and err == "", "--json: stdout is ONE parseable JSON object, stderr empty", (rc, out[:200], err))
    s = rep["stream"]
    check(set(s["round_trip_ms"]) >= {"p50", "p95", "p99", "max"} and set(s["server_total_ms"]) >= {"p50", "p95", "p99", "max"}, "--json: p50/p95/p99/max of the round trip and of the server total")
    check(set(rep) >= {"config", "frames", "stream", "prewarm", "connection_reopens", "connection_reopened_stale", "duration_s", "stopped_early", "exit_code", "result", "tag"} and rep["tag"] == "j" and rep["exit_code"] == 0
          and set(s) >= {"requests", "ok", "failed", "status_counts", "outliers", "failures"} and rep["config"]["rate_hz"] == 100.0 and rep["prewarm"] is None, "--json: config, counts, status counts, outliers, reopen counts, tag; no --prewarm -> the prewarm block is null", sorted(rep))
    rc, out, err = run_cli(srv.url, "--frames", d, "--n", 4, "--interval", 0.01, "--slow-ms", 400)
    check(rc == 0 and "result: ok" in out and "outliers (round trip > 400 ms): 0" in out and not out.lstrip().startswith("{") and "at 100 Hz" in out,
          "text report: --interval accepted, 0 outliers, result: ok", out)
    srv.close()


def sec_errors():
    d = FRAMES
    srv = FakeServer(close_at={4})                                 # the server drops the connection after reading request 4, no reply
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 10, "--rate-hz", 50)
    s = rep["stream"]
    check(rc == 1 and s["status_counts"] == {"200": 9, "error": 1} and [f["index"] for f in s["failures"]] == [4] and s["failures"][0]["error"] and rep["connection_reopened_stale"] == 0,
          "a connection lost AFTER the request was written is a failure (exit 1), never retried or counted as stale; the stream goes on (9 ok)", (rc, s["status_counts"], s["failures"], rep["connection_reopened_stale"]))
    check(len(srv.requests) == 10 and srv.clients() == 2 and rep["connection_reopens"] == 1, "... the server saw exactly the 10 requests that were sent, on 2 connections", (len(srv.requests), srv.clients(), rep["connection_reopens"]))
    srv.close()
    srv = FakeServer(hold_close={4: 200})                          # request 4 is held 200 ms, then the connection is dropped without a reply
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 10, "--rate-hz", 50, "--fail-over", 60)
    s = rep["stream"]
    check(rc == 1 and rep["result"].startswith("FAIL") and [f["index"] for f in s["failures"]] == [4] and s["failures"][0]["round_trip_ms"] >= 190 and rep["connection_reopened_stale"] == 0,
          "a request held 200 ms and then dropped is reported: failure #4 with the waited time (>= 190 ms) in its round trip, exit 1 with --fail-over 60", (rc, rep["result"], s["failures"]))
    check(len(srv.requests) == 10 and rep["stale_request_indexes"] == [], "... and the server saw exactly 10 requests for the 10 sent (no silent second send)", (len(srv.requests), rep["stale_request_indexes"]))
    srv.close()
    srv = FakeServer()
    probe = sp.Probe("127.0.0.1", srv.port, "/predict", 5.0)
    first = probe.send(b'{"x": 1}')
    real_request, calls = probe.conn.request, []

    def flaky(*a, **k):                                            # the write to the reused connection fails once, as if the server had just closed it
        calls.append(1)
        if len(calls) == 1:
            raise BrokenPipeError(32, "Broken pipe")
        return real_request(*a, **k)
    probe.conn.request = flaky
    second = probe.send(b'{"x": 1}')
    check(first["status"] == 200 and not first["stale"] and second["status"] == 200 and second["stale"] and probe.reopens == 1 and len(srv.requests) == 2,
          "an error while WRITING to a reused connection is retried once on a fresh one: the request reached the server once, flagged stale", (second, len(srv.requests)))

    def always(*a, **k):
        raise BrokenPipeError(32, "Broken pipe")
    probe.conn.request = always
    third = probe.send(b'{"x": 1}')
    check(third["status"] is None and "BrokenPipeError" in (third["error"] or "") and len(srv.requests) == 2, "... a write that fails on the fresh connection too is a failure, no further retry", third)
    probe.conn.close()
    srv.close()
    srv = FakeServer(half_close_after={2})                         # after request 2 the server's end sends FIN but still swallows what the client writes
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 6, "--rate-hz", 50)
    s = rep["stream"]
    check(rc == 0 and s["status_counts"] == {"200": 6} and rep["stale_request_indexes"] == [3] and len(srv.requests) == 6,
          "a connection the server has half-closed is detected BEFORE the next request is written (readable socket): reconnect, send once, 6 server-side requests, no failure", (rc, s["failures"], rep["stale_request_indexes"], len(srv.requests)))
    srv.close()
    srv = FakeServer(idle_close_s=0.3)                             # the server closes the connection while the probe sleeps between requests
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 4, "--interval", 0.5)
    s = rep["stream"]
    check(rc == 0 and s["status_counts"] == {"200": 4} and s["failures"] == [] and rep["connection_reopened_stale"] >= 1 and len(srv.requests) == 4
          and rep["connection_reopened_stale"] == len(rep["stale_request_indexes"]) and set(rep["stale_request_indexes"]) <= {1, 2, 3},
          "a server that closes idle keep-alive connections (0.3 s) loses no request at 0.5 s intervals: reconnect BEFORE sending, exactly 4 server-side requests, zero failures (stale: %s)" % rep["stale_request_indexes"],
          (rc, s["failures"], rep["stale_request_indexes"], len(srv.requests), err))
    srv.close()
    srv = FakeServer(reset_mid_reply_at={4})                       # the failure comes AFTER the reply began: no retry
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 8, "--rate-hz", 50)
    s = rep["stream"]
    check(rc == 1 and [f["index"] for f in s["failures"]] == [4] and "ConnectionResetError" in s["failures"][0]["error"] and rep["connection_reopened_stale"] == 0 and len(srv.requests) == 8,
          "a connection reset in the middle of a reply is a failure, never retried (the server saw 8 requests, not 9)", (rc, s["failures"], rep["connection_reopened_stale"], len(srv.requests)))
    srv.close()
    srv = FakeServer(pause={3: (1500, False)})
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 8, "--rate-hz", 50, "--timeout", 0.3)
    s = rep["stream"]
    check(rc == 1 and s["status_counts"] == {"200": 7, "error": 1} and [f["index"] for f in s["failures"]] == [3] and "timed out" in s["failures"][0]["error"] and rep["connection_reopens"] == 1,
          "a reply slower than --timeout: error recorded, connection reopened, stream continues, exit 1", (rc, s["status_counts"], s["failures"]))
    check(rep["connection_reopened_stale"] == 0 and len(srv.requests) == 8, "... a timeout is never retried (the server saw 8 requests, not 9)", (rep["connection_reopened_stale"], len(srv.requests)))
    srv.close()
    srv = FakeServer(pause={0: (1500, False)})
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 6, "--rate-hz", 50, "--timeout", 0.3)
    s = rep["stream"]
    check(rc == 1 and [f["index"] for f in s["failures"]] == [0] and "timed out" in s["failures"][0]["error"] and s["ok"] == 5,
          "a FIRST reply slower than --timeout is an ordinary failure (exit 1, the stream goes on), not 'server unreachable'", (rc, s["failures"], err))
    srv.close()
    srv = FakeServer(close_at={0})
    rc, rep, err = run_json(srv.url, "--frames", d, "--n", 5, "--rate-hz", 50)
    s = rep["stream"]
    check(rc == 1 and [f["index"] for f in s["failures"]] == [0] and s["ok"] == 4 and rep["connection_reopened_stale"] == 0,
          "the very first request closed without a reply: an ordinary failure on a fresh connection (exit 1), no retry", (rc, s["failures"], err))
    srv.close()
    bad = "http://127.0.0.1:%d" % closed_port()
    t0 = time.time()
    rc, out, err = run_cli(bad, "--frames", d, "--n", 20, "--rate-hz", 10)
    check(rc == 3 and out == "" and "unreachable" in err and time.time() - t0 < 5, "nothing listens (the first connect fails) -> exit 3 at once (no 20-request wait), message on stderr, stdout empty", (rc, out, err))
    rc, out, err = run_cli(bad, "--frames", d, "--prewarm", 3, "--n", 5, "--json")
    check(rc == 3 and out == "", "unreachable with --prewarm -> exit 3", (rc, out, err))


def sec_usage():
    d = FRAMES
    empty = os.path.join(TMP, "empty_dir")
    os.makedirs(empty)
    txt = os.path.join(TMP, "txt_dir")
    put(os.path.join(txt, "a.txt"), b"x")
    zero = put(os.path.join(TMP, "zero.jpg"), b"")
    url = "http://127.0.0.1:%d" % closed_port()
    for what, args in (("no arguments", []), ("an empty frame directory", [url, "--frames", empty]), ("a directory without images", [url, "--frames", txt]),
                       ("a zero-byte frame file", [url, "--frames", zero]), ("a frame path that does not exist", [url, "--frames", os.path.join(TMP, "nope")]),
                       ("--n 0", [url, "--frames", d, "--n", 0]), ("--rate-hz 0", [url, "--frames", d, "--rate-hz", 0]),
                       ("--rate-hz with --interval", [url, "--frames", d, "--rate-hz", 10, "--interval", 0.1]), ("an unknown option", [url, "--frames", d, "--bogus"]),
                       ("--kind nope", [url, "--frames", d, "--kind", "nope"]), ("--fail-over 0", [url, "--frames", d, "--fail-over", 0]),
                       ("--prewarm -1", [url, "--frames", d, "--prewarm", -1]), ("an https URL", ["https://127.0.0.1:1", "--frames", d]),
                       ("a URL without a host", ["http://", "--frames", d]), ("--path without a slash", [url, "--frames", d, "--path", "predict"]),
                       ("--rate-hz inf", [url, "--frames", d, "--rate-hz", "inf"]), ("--interval nan", [url, "--frames", d, "--interval", "nan"]),
                       ("--timeout inf", [url, "--frames", d, "--timeout", "inf"]), ("--slow-ms nan", [url, "--frames", d, "--slow-ms", "nan"]),
                       ("--score-threshold 1.5", [url, "--frames", d, "--score-threshold", 1.5]), ("--nms-threshold -0.1", [url, "--frames", d, "--nms-threshold", -0.1])):
        rc, out, err = run_cli(*args)
        check(rc == 2 and out == "" and err.strip() != "", "usage error -> exit 2, nothing on stdout, a message on stderr: %s" % what, (rc, out, err))


def main_with(argv, **patches):
    """sp.main in this process with attributes of sp replaced for the call -> (exit code, stdout, stderr)."""
    saved = dict((k, getattr(sp, k)) for k in patches)
    out, err = io.StringIO(), io.StringIO()
    for k, v in patches.items():
        setattr(sp, k, v)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = sp.main(argv)
    finally:
        for k, v in saved.items():
            setattr(sp, k, v)
    return rc, out.getvalue(), err.getvalue()


def failing_send(exc, at=3):
    calls = [0]

    def send(self, body):
        calls[0] += 1
        if calls[0] == at:
            raise exc
        return StubProbe.send(self, body)
    return send


def sec_exit4():
    d = FRAMES
    url = "http://127.0.0.1:%d" % closed_port()

    def boom(a):
        raise RuntimeError("boom")
    rc, out, err = main_with([url, "--frames", d], BODY_KINDS=dict(sp.BODY_KINDS, yolox=boom))
    check(rc == 4 and out == "" and "unexpected error" in err and "boom" in err, "an unexpected exception before the stream -> exit 4 with the traceback on stderr", (rc, err[-200:]))

    def ctrl_c(a):
        raise KeyboardInterrupt
    rc, out, err = main_with([url, "--frames", d], BODY_KINDS=dict(sp.BODY_KINDS, yolox=ctrl_c))
    check(rc == 4 and out == "" and "interrupted" in err and "Traceback" not in err, "Ctrl-C while the frames load -> a clean message and exit 4 (documented)", (rc, err))
    args = [url, "--frames", d, "--n", "10", "--rate-hz", "100", "--json"]
    for what, exc, want in (("Ctrl-C", KeyboardInterrupt(), "interrupted"), ("an unexpected exception", RuntimeError("kaput"), "unexpected error: RuntimeError: kaput")):
        stub = type("P", (sp.Probe,), {"send": failing_send(exc)})
        rc, out, err = main_with(args, Probe=stub)
        rep = json.loads(out) if out.strip() else {}
        check(rc == 4 and rep.get("stopped_early") == want and rep["stream"]["requests"] == 2 and rep["result"] == "stopped early: " + want and rep["exit_code"] == 4,
              "%s inside the stream: the partial report (2 requests) is printed, exit 4" % what, (rc, out[:200], err[-120:]))
        if exc.__class__ is RuntimeError:
            check("Traceback" in err and "kaput" in err, "... the traceback goes to stderr")
    rc, out, err = main_with(args[:-1], Probe=type("P", (sp.Probe,), {"send": failing_send(RuntimeError("kaput"))}))
    check(rc == 4 and "STOPPED EARLY" in out and "result: stopped early: unexpected error" in out and "stream: 2 requests" in out, "... and the text report too", (rc, out[-300:]))


def main():
    t0 = time.time()
    repo_before = sorted(x for x in os.listdir(HERE) if x != "__pycache__")
    os.makedirs(CWD)
    for n, data in FRAME_FILES.items():
        put(os.path.join(FRAMES, n), data)
    put(os.path.join(FRAMES, "notes.txt"), b"ignored")
    os.makedirs(os.path.join(FRAMES, "sub.jpg"))                     # a directory with an image name is skipped
    try:
        for fn in (sec_units, sec_frames_dir, sec_bag, sec_single_and_raw, sec_pacing, sec_outliers, sec_fail_over, sec_prewarm, sec_json_and_text, sec_errors, sec_usage, sec_exit4):
            try:
                fn()
            except Exception:                                 # noqa: BLE001
                import traceback
                FAILED.append(fn.__name__ + " raised")
                print("FAIL %s raised an exception" % fn.__name__)
                print("     " + traceback.format_exc().replace("\n", "\n     "))
        check(sorted(x for x in os.listdir(HERE) if x != "__pycache__") == repo_before, "nothing was written next to the scripts")
        check(os.listdir(CWD) == [] and not os.path.exists(HOME), "nothing was written to the probe's working directory or HOME (all inputs and the cwd are inside the temporary directory)", os.listdir(CWD))
    finally:
        for s in SERVERS:
            with contextlib.suppress(Exception):
                s.close()
        shutil.rmtree(TMP, ignore_errors=True)
    print("    (whole suite took %.0f s)" % (time.time() - t0))
    if FAILED:
        print("test_ttaw_streamprobe: %d checks, %d FAILED: %s" % (PASSED[0] + len(FAILED), len(FAILED), "; ".join(FAILED[:12])))
        return 1
    print("test_ttaw_streamprobe: %d checks passed" % PASSED[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
