#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fake ttaw model server for the autoware_tt_client tests. Standard library only (Python 3.8+).

Speaks the wire contract of the diffusion-planner-p150 server (GET /health, POST /predict) and replays a
committed synthetic response (test/data/*.json, made by gen_fixtures.py). It validates the request like the real
server does: JSON envelope, base64, zip (member CRC32 checked by zipfile), .npy headers, the 15 tensor names and
shapes, the runtime params. Like the real device it serialises /predict behind one lock, so an abandoned request
still occupies it; /health does not take the lock.

Two listeners: the API port (what the client under test talks to; every accepted TCP connection is counted)
and a control port on 127.0.0.1 (tests configure faults and read the records there).

    fake_ttaw_server.py [--host 0.0.0.0|::1] [--port 20000] [--ctl-port 0] [--portfile F] [--response FILE]
                        [--model NAME] [--service-ms 1.0] [--schema planner|none] [-v]

Control (POST /ctl with a JSON object, reply {"ok": true}); an ACTION is a JSON object with any of
    delay_ms   sleep this long (inside the device lock for /predict) before replying
    status     HTTP status to answer instead of the normal reply (/predict) ...
    detail     ... with this {"detail": ...} text; 503 and 4xx answer before the device lock, 5xx after the delay
    drop       "close" (FIN, no reply) or "reset" (RST) after the request was read
    hang       true: never reply (until "release" or "reset")
    bad_crc    true: corrupt the CRC32 of the npz blobs of the replayed reply
    raw_body   answer 200 with this text instead of JSON
    health     (health actions only) "ok" | "starting" | "error"
    model      model name to report (in /health, or in the /predict reply)
keys of the control object
    predict / health              sticky action (replaces the previous one; {} clears)
    predict_queue / health_queue  list of actions, consumed one per request before the sticky action applies
    starting                      true: /health says "starting" and /predict answers 503; false: undo
    service_ms                    base time the device lock is held per request
    response                      path of another response JSON to replay
    release                       wake requests held by "hang" / long delays
    reset                         clear actions and counters
GET /stats on the control port returns the counters and records:
    connections (accepted on the API port), predict_count, health_count, peak_inflight, last_request
    (names, shapes, crc32 of the data of every tensor, params, output_format), requests (method, path, headers
    as [name, value] pairs, body_bytes, connection id, time).
"""
import argparse
import ast
import base64
import io
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import zipfile
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))

PLANNER_SHAPES = {
    "sampled_trajectories": (1, 321, 81, 4), "ego_agent_past": (1, 31, 4), "ego_current_state": (1, 10),
    "neighbor_agents_past": (1, 320, 31, 11), "static_objects": (1, 5, 10), "lanes": (1, 140, 20, 33),
    "lanes_speed_limit": (1, 140, 1), "route_lanes": (1, 25, 20, 33), "route_lanes_speed_limit": (1, 25, 1),
    "polygons": (1, 10, 40, 3), "line_strings": (1, 60, 20, 4), "goal_pose": (1, 4), "ego_shape": (1, 3),
    "turn_indicators": (1, 31), "delay": (1, 1),
}
RUNTIME_PARAMS = {  # name -> (type, min, max)
    "velocity_smoothing_window": (int, 1, 79), "stopping_threshold": (float, 0.0, None),
    "turn_indicator_keep_offset": (float, None, None), "return_denoising_steps": (bool, None, None),
}


class InputError(Exception):
    """A 400 reply (the real server's tio.InputError)."""


# ---------------------------------------------------------------------------------------------- request checks

def parse_npy(buf):
    """-> (shape, descr, data bytes) of one .npy member; InputError when malformed."""
    if buf[:6] != b"\x93NUMPY":
        raise InputError("inputs npz: member is not an npy array")
    major = buf[6]
    if major == 1:
        hlen, start = struct.unpack("<H", buf[8:10])[0], 10
    elif major in (2, 3):
        hlen, start = struct.unpack("<I", buf[8:12])[0], 12
    else:
        raise InputError("inputs npz: unsupported npy version")
    try:
        header = ast.literal_eval(buf[start:start + hlen].decode("latin1"))
        shape, descr, fortran = tuple(header["shape"]), header["descr"], header["fortran_order"]
    except Exception as e:  # noqa: BLE001
        raise InputError("inputs npz: bad npy header: %s" % e)
    data = buf[start + hlen:]
    n = 1
    for d in shape:
        n *= d
    itemsize = {"<f4": 4, "<f8": 8, "<i4": 4, "<i8": 8}.get(descr)
    if itemsize is None or len(data) != n * itemsize:
        raise InputError("inputs npz: unsupported dtype %r or wrong data length" % (descr,))
    if fortran and len(shape) > 1:
        raise InputError("inputs npz: fortran order is not supported by this fake")
    return shape, descr, data


def decode_inputs(spec, schema):
    """The 'inputs' object -> {name: (shape, crc32 of the data bytes)}; InputError like the real server."""
    if not isinstance(spec, dict):
        raise InputError("inputs must be an object {format, data | arrays}")
    fmt = str(spec.get("format") or "npz").lower()
    if fmt != "npz":
        raise InputError("this fake only accepts inputs.format 'npz', got %r" % fmt)
    try:
        raw = base64.b64decode(spec.get("data") or "", validate=True)
    except Exception:  # noqa: BLE001
        raise InputError("inputs.data is not valid base64")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
        arrays = {}
        for info in zf.infolist():
            name = info.filename[:-4] if info.filename.endswith(".npy") else info.filename
            arrays[name] = parse_npy(zf.read(info))  # zf.read verifies the member CRC32 and the sizes
    except InputError:
        raise
    except (zipfile.BadZipFile, ValueError, OSError, zlib.error) as e:
        raise InputError("inputs npz: %s" % e)
    if schema:
        unknown, missing = sorted(set(arrays) - set(schema)), sorted(set(schema) - set(arrays))
        if unknown or missing:
            raise InputError("inputs: missing %s, unexpected %s" % (missing, unknown))
        for name, shape in schema.items():
            if arrays[name][0] != shape:
                raise InputError("inputs[%r] has shape %s, expected %s" % (name, arrays[name][0], shape))
    return {k: (list(v[0]), zlib.crc32(v[2]) & 0xffffffff, len(v[2])) for k, v in arrays.items()}


def validate_params(params):
    out = {}
    for k, v in (params or {}).items():
        if k not in RUNTIME_PARAMS:
            raise InputError("unknown parameter %r; allowed: %s" % (k, sorted(RUNTIME_PARAMS)))
        typ, lo, hi = RUNTIME_PARAMS[k]
        if typ is bool:
            if not isinstance(v, bool):
                raise InputError("parameter %r must be a boolean" % k)
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InputError("parameter %r must be %s" % (k, typ.__name__))
            if typ is int and float(v) != int(v):
                raise InputError("parameter %r must be int" % k)
            v = typ(v)
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                raise InputError("parameter %r=%s is outside [%s, %s]" % (k, v, lo, hi))
        out[k] = v
    return out


def corrupt_crc(b64):
    """Flip the CRC32 fields (local and central headers) of a base64 zip blob."""
    raw = bytearray(base64.b64decode(b64))
    zf = zipfile.ZipFile(io.BytesIO(bytes(raw)))
    for info in zf.infolist():
        o = info.header_offset + 14
        raw[o:o + 4] = bytes(b ^ 0xA5 for b in raw[o:o + 4])
    pos = raw.find(b"PK\x01\x02")
    while pos >= 0:
        raw[pos + 16:pos + 20] = bytes(b ^ 0xA5 for b in raw[pos + 16:pos + 20])
        pos = raw.find(b"PK\x01\x02", pos + 4)
    return base64.b64encode(bytes(raw)).decode("ascii")


# ----------------------------------------------------------------------------------------------------- state

class State:
    def __init__(self, response_path, model, service_ms, schema):
        self.device = threading.Lock()
        self.mu = threading.Lock()
        self.cond = threading.Condition(self.mu)
        self.release_gen = 0
        self.stopping = False
        self.model = model
        self.schema = PLANNER_SHAPES if schema == "planner" else None
        self.response = None
        self.load_response(response_path)
        self.service_ms = service_ms
        self.reset()

    def load_response(self, path):
        with open(path) as f:
            self.response = json.load(f)

    def reset(self):
        with self.mu:
            self.connections = 0
            self.conn_ids = {}
            self.requests = []
            self.predict_count = 0
            self.health_count = 0
            self.inflight = 0
            self.peak_inflight = 0
            self.last_request = None
            self.actions = {"predict": {}, "health": {}}
            self.queues = {"predict": [], "health": []}
            self.release_gen += 1
            self.cond.notify_all()

    def pop_action(self, kind):
        with self.mu:
            act = dict(self.actions[kind])
            if self.queues[kind]:
                act.update(self.queues[kind].pop(0))
            return act

    def wait(self, seconds, forever=False):
        """Sleep for `seconds` (or until release/reset/shutdown); returns early when released."""
        with self.mu:
            gen = self.release_gen
            end = time.monotonic() + seconds
            while not self.stopping and self.release_gen == gen:
                left = end - time.monotonic()
                if left <= 0 and not forever:
                    break
                self.cond.wait(timeout=None if forever else left)

    def stats(self):
        with self.mu:
            return {"connections": self.connections, "predict_count": self.predict_count,
                    "health_count": self.health_count, "peak_inflight": self.peak_inflight,
                    "last_request": self.last_request, "requests": list(self.requests)}


class ApiServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, addr, handler, state):
        self.state = state
        if ":" in addr[0]:  # --host ::1 / :: listens on IPv6
            self.address_family = socket.AF_INET6
        super().__init__(addr, handler)

    def get_request(self):
        conn, addr = super().get_request()
        with self.state.mu:
            self.state.connections += 1
            self.state.conn_ids[addr] = self.state.connections  # sockets have __slots__: keep the id here
        return conn, addr

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # the client went away (timeout, reset): expected in the tests, no traceback
        super().handle_error(request, client_address)


class ApiHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fake-ttaw/0.1"
    wbufsize = 1 << 16  # headers and body leave in one write (else Nagle + delayed ACK add ~40 ms per reply)

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def handle_expect_100(self):
        ok = super().handle_expect_100()
        self.wfile.flush()  # "100 Continue" must leave now, not with the final reply
        return ok

    def log_message(self, fmt, *args):
        if VERBOSE:
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # ---- plumbing
    def _send(self, status, obj=None, raw=None):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _drop(self, how):
        self.close_connection = True
        try:
            if how == "reset":
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            else:
                self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.connection.close()

    def _record(self, body_bytes):
        st = self.server.state
        with st.mu:
            st.requests.append({"n": len(st.requests) + 1, "t": time.time(), "method": self.command, "path": self.path,
                                "headers": [[k, v] for k, v in self.headers.items()], "body_bytes": body_bytes,
                                "connection": st.conn_ids.get(self.client_address, 0)})
            del st.requests[:-5000]

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # ---- routes
    def do_GET(self):
        st = self.server.state
        if self.path == "/health" or self.path == "/v1/health":
            self._record(0)
            with st.mu:
                st.health_count += 1
            self._health(st.pop_action("health"))
        elif self.path == "/":
            self._send(200, {"model": st.model, "routes": ["/health", "/predict"]})
        else:
            self._send(404, {"detail": "Not Found"})

    def do_POST(self):
        st = self.server.state
        if self.path != "/predict":
            self._body()
            self._send(404, {"detail": "Not Found"})
            return
        body = self._body()
        self._record(len(body))
        with st.mu:
            st.predict_count += 1
        self._predict(body, st.pop_action("predict"))

    def _health(self, act):
        st = self.server.state
        if act.get("delay_ms"):
            st.wait(act["delay_ms"] / 1000.0)
        if act.get("drop"):
            return self._drop(act["drop"])
        if act.get("raw_body") is not None:
            return self._send(200, raw=act["raw_body"].encode())
        status = act.get("health", "ok")
        self._send(200, {"status": status, "model": act.get("model", st.model), "device": {"arch": "fake"},
                         "error": "fake boot failure" if status == "error" else None})

    def _predict(self, body, act):
        st = self.server.state
        t0 = time.perf_counter()
        try:
            try:
                req = json.loads(body)
                if not isinstance(req, dict):
                    raise ValueError("not an object")
            except ValueError:
                return self._send(422, {"detail": [{"type": "json_invalid", "msg": "JSON decode error"}]})
            if act.get("drop"):
                return self._drop(act["drop"])
            status = act.get("status")
            if status == 503 or (status and status < 500):
                return self._send(status, {"detail": act.get("detail", "forced status %d" % status)})
            if req.get("inputs") is None:
                raise InputError("this model needs `inputs`: the 15 planner tensors of INPUT_SCHEMA")
            summary = decode_inputs(req["inputs"], st.schema)
            params = validate_params(req.get("params"))
            fmt = req.get("output_format", "json")
            with st.mu:
                st.last_request = {"inputs": summary, "params": params, "output_format": fmt, "body_bytes": len(body)}
        except InputError as e:
            return self._send(400, {"detail": str(e)})
        t1 = time.perf_counter()
        with st.device:  # one request on the "device" at a time; an abandoned request keeps holding it
            with st.mu:
                st.inflight += 1
                st.peak_inflight = max(st.peak_inflight, st.inflight)
            try:
                st.wait(float(act.get("delay_ms", 0)) / 1000.0 + st.service_ms / 1000.0, forever=bool(act.get("hang")))
            finally:
                with st.mu:
                    st.inflight -= 1
        status = act.get("status")
        if status:  # >= 500
            return self._send(status, {"detail": act.get("detail", "inference failed: forced status %d" % status)})
        if act.get("raw_body") is not None:
            return self._send(200, raw=act["raw_body"].encode())
        out = json.loads(json.dumps(st.response))
        out["model"] = act.get("model", st.model)
        out["timing_ms"] = {"decode": round((t1 - t0) * 1e3, 3), "device": round(st.service_ms, 3),
                            "total": round((time.perf_counter() - t0) * 1e3, 3)}
        if fmt != "npz":
            out.pop("arrays", None)
        if act.get("bad_crc"):
            for blob in ([out["predicted_agents"]] if "predicted_agents" in out else []) + list(out.get("arrays", {}).values()):
                blob["data"] = corrupt_crc(blob["data"])
        self._send(200, out)


class CtlHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(self.server.state.stats())

    def do_POST(self):
        st = self.server.state
        cmd = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if cmd.get("reset"):
            st.reset()
        with st.mu:
            for kind in ("predict", "health"):
                if kind in cmd:
                    st.actions[kind] = dict(cmd[kind])
                if kind + "_queue" in cmd:
                    st.queues[kind] = [dict(a) for a in cmd[kind + "_queue"]]
            if "starting" in cmd:
                if cmd["starting"]:
                    st.actions["health"] = {"health": "starting"}
                    st.actions["predict"] = {"status": 503, "detail": "model is still starting"}
                else:
                    st.actions["health"], st.actions["predict"] = {}, {}
            if "service_ms" in cmd:
                st.service_ms = float(cmd["service_ms"])
            if cmd.get("release"):
                st.release_gen += 1
                st.cond.notify_all()
        if "response" in cmd:
            st.load_response(cmd["response"])
        self._send({"ok": True})


class CtlServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, state):
        self.state = state
        super().__init__(addr, handler)


VERBOSE = False


def main():
    global VERBOSE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--ctl-port", type=int, default=0, help="control port on 127.0.0.1 (-1: none)")
    ap.add_argument("--portfile", help="write {\"port\": N, \"ctl_port\": M} here once listening")
    ap.add_argument("--response", default=os.path.join(HERE, "data", "response_empty_scene.json"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--service-ms", type=float, default=1.0)
    ap.add_argument("--schema", choices=("planner", "none"), default="planner")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    VERBOSE = args.verbose

    model = args.model
    if model is None:
        with open(args.response) as f:
            model = json.load(f).get("model", "diffusion-planner-p150")
    state = State(args.response, model, args.service_ms, args.schema)
    api = ApiServer((args.host, args.port), ApiHandler, state)
    ctl = CtlServer(("127.0.0.1", args.ctl_port), CtlHandler, state) if args.ctl_port >= 0 else None
    threads = [threading.Thread(target=api.serve_forever, daemon=True)]
    if ctl:
        threads.append(threading.Thread(target=ctl.serve_forever, daemon=True))
    for t in threads:
        t.start()
    if args.portfile:
        tmp = args.portfile + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"port": api.server_address[1], "ctl_port": ctl.server_address[1] if ctl else -1}, f)
        os.replace(tmp, args.portfile)
    print("fake ttaw server %s on %s:%d (ctl %s)" % (model, args.host, api.server_address[1],
                                                    ctl.server_address[1] if ctl else "off"), flush=True)

    done = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: done.set())
    done.wait()
    with state.mu:
        state.stopping = True
        state.cond.notify_all()
    os._exit(0)  # daemon request threads may still sleep; do not wait for them


if __name__ == "__main__":
    main()
