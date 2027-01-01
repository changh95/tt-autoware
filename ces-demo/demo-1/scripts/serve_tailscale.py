#!/usr/bin/env python3
"""serve_tailscale.py - Range-capable + Live MJPEG HTTP server for QuietBox2 CES Demo.

Binds strictly to QuietBox2's Tailscale IPv4 address (auto-detected via `tailscale ip -4`,
falling back to `127.0.0.1` if Tailscale is absent) or an explicit bind address.

Endpoints:
  /live        Full-viewport live MJPEG viewer page
  /live.mjpg   Multipart MJPEG stream fed from `<root>/live_latest.jpg`
  /live.jpg    Latest atomic JPEG snapshot
  /            Static directory / recorded MP4 archive (with HTTP Byte-Range support)

Usage:
  python3 -B ces-demo/demo-1/scripts/serve_tailscale.py [BIND_IP] [PORT] [ROOT_DIR]
"""
from __future__ import annotations

import http.server
import os
import re
import socketserver
import subprocess
import sys
import time


def _default_bind_ip() -> str:
    try:
        out = subprocess.check_output(["tailscale", "ip", "-4"], stderr=subprocess.DEVNULL, text=True, timeout=3)
        ip = out.strip().splitlines()[0].strip()
        if ip:
            return ip
    except Exception:
        pass
    return "127.0.0.1"


BIND_IP = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else _default_bind_ip()
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
ROOT = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/ttaw-phase0/ces-demo/videos")
LIVE_JPG = os.path.join(ROOT, "live_latest.jpg")

LIVE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>QuietBox2 LIVE — 4-Chip Blackhole CARLA 1.0 Closed-Loop</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #070a10; color: #e2e8f0; font-family: system-ui, -apple-system, sans-serif; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 8px 16px; background: #101622; border-bottom: 1px solid #243044; font-size: 13px; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: #22c55e; margin-right: 7px; box-shadow: 0 0 8px #22c55e; }
  a { color: #38bdf8; text-decoration: none; font-weight: 600; margin-left: 14px; }
  main { flex: 1; display: flex; align-items: center; justify-content: center; overflow: hidden; padding: 6px; }
  img { max-width: 100%; max-height: 100%; object-fit: contain; border: 1px solid #1e293b; border-radius: 4px; background: #000; }
</style>
</head>
<body>
  <header>
    <div><span class="dot"></span><b>LIVE STREAM</b> &mdash; QuietBox2 4-Chip Blackhole CES Demo (Chip 0 VisionPilot || Chip 1 AutoE2E || Chip 2&amp;3 CARLA 1.0)</div>
    <div><a href="/live.jpg" target="_blank">Snapshot JPG</a><a href="/">Recorded Archive</a></div>
  </header>
  <main>
    <img src="/live.mjpg" alt="QuietBox2 Live Stream">
  </main>
</body>
</html>
""".encode("utf-8")


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def do_HEAD(self):
        clean_path = self.path.split("?", 1)[0]
        if clean_path in ("/live", "/live/"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(LIVE_HTML)))
            self.end_headers()
            return
        if clean_path == "/live.jpg" and os.path.isfile(LIVE_JPG):
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(os.path.getsize(LIVE_JPG)))
            self.end_headers()
            return
        if clean_path == "/live.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            return
        return super().do_HEAD()

    def do_GET(self):
        clean_path = self.path.split("?", 1)[0]
        if clean_path in ("/live", "/live/"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(LIVE_HTML)))
            self.end_headers()
            self.wfile.write(LIVE_HTML)
            return
        if clean_path == "/live.jpg":
            if not os.path.isfile(LIVE_JPG):
                self.send_error(503, "Live stream frame not ready yet")
                return
            with open(LIVE_JPG, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if clean_path == "/live.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            last_mtime = 0.0
            try:
                while True:
                    if os.path.isfile(LIVE_JPG):
                        st = os.stat(LIVE_JPG)
                        if st.st_mtime != last_mtime:
                            last_mtime = st.st_mtime
                            with open(LIVE_JPG, "rb") as f:
                                data = f.read()
                            if len(data) > 1000:
                                hdr = (
                                    f"--frame\r\nContent-Type: image/jpeg\r\n"
                                    f"Content-Length: {len(data)}\r\n\r\n"
                                ).encode("ascii")
                                self.wfile.write(hdr)
                                self.wfile.write(data)
                                self.wfile.write(b"\r\n")
                                self.wfile.flush()
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
        return super().do_GET()

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            for idx in ("index.html", "index.htm"):
                cand = os.path.join(path, idx)
                if os.path.isfile(cand):
                    path = cand
                    break
            else:
                return super().send_head()
        if not os.path.isfile(path):
            self.send_error(404, "File not found")
            return None
        ctype = self.guess_type(path)
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d+)-(\d*)", rng)
            if m:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
                end = min(end, size - 1)
                if start <= end < size:
                    f = open(path, "rb")
                    f.seek(start)
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(end - start + 1))
                    self.end_headers()
                    self._range_remaining = end - start + 1
                    return f
        f = open(path, "rb")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        self._range_remaining = None
        return f

    def copyfile(self, source, outputfile):
        rem = getattr(self, "_range_remaining", None)
        if rem is None:
            return super().copyfile(source, outputfile)
        bufsize = 64 * 1024
        while rem > 0:
            chunk = source.read(min(bufsize, rem))
            if not chunk:
                break
            outputfile.write(chunk)
            rem -= len(chunk)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    httpd = ThreadingHTTPServer((BIND_IP, PORT), RangeHTTPRequestHandler)
    print(f"Serving {ROOT} + /live MJPEG on http://{BIND_IP}:{PORT}/live", flush=True)
    httpd.serve_forever()
