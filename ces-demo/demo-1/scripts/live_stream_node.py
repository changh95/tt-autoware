#!/usr/bin/env python3
"""live_stream_node.py - Lightweight ROS 2 -> atomic JPEG live compositor for remote browser streaming.

Subscribes to the live Unified RViz2 UI topics (`/ces/ui/vp_top`, `/ces/ui/ae_right`,
`/ces/ui/compare`, `/ces/ui/vp_stats`) inside the `ttaw-ces-viz` container and composites a
native 2544x1302 HD JPEG (Q90, exact 1:1 pixel passthrough with zero downscale blur) atomically
to `/ces_out/live_stream.jpg` without restarting RViz2.

Usage (inside `ttaw-ces-viz` container):
  source /opt/ros/humble/setup.bash
  python3 -B /ces_scripts/live_stream_node.py /ces_out/live_stream.jpg
"""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

OUT_PATH = Path(sys.argv[1] if len(sys.argv) > 1 else "/ces_out/live_stream.jpg")
LEFT_W, RIGHT_W, DIV_W = 1270, 1272, 2
TOP_H, RADAR_H, BOT_H = 624, 546, 132
PANEL_H = TOP_H + RADAR_H  # 1170 (exact 1:1 match for /ces/ui/ae_right!)
OUT_W = LEFT_W + DIV_W + RIGHT_W  # 2544 (exact 1:1 native 1440p-class width, zero downscale blur!)
OUT_H = PANEL_H + BOT_H           # 1302
JPEG_QUALITY = 90


def _fit_panel(im, target_w: int, target_h: int, fill: int = 20):
    """Exact 1:1 passthrough when dimensions match; crisp INTER_AREA (downscale) / INTER_CUBIC (upscale) otherwise."""
    if im is None:
        return np.full((target_h, target_w, 3), fill, dtype=np.uint8)
    h, w = int(im.shape[0]), int(im.shape[1])
    if w == target_w and h == target_h:
        return im
    interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_CUBIC
    return cv2.resize(im, (target_w, target_h), interpolation=interp)


def _decode_img(msg: Image):
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    enc = msg.encoding.lower()
    if enc in ("bgr8", "rgb8"):
        im = arr.reshape((msg.height, msg.width, 3))
        return im[:, :, ::-1].copy() if enc == "rgb8" else im.copy()
    if enc in ("bgra8", "rgba8"):
        im = arr.reshape((msg.height, msg.width, 4))[:, :, :3]
        return im[:, :, ::-1].copy() if enc == "rgba8" else im.copy()
    return None


def _render_vp_radar(vp_stats: dict, w: int = 1270, h: int = 546):
    """Crisp top-down VisionPilot 3D-style radar pane matching the lower-left RViz2 viewport."""
    can = np.full((h, w, 3), (18, 22, 30), dtype=np.uint8)
    cx = w // 2
    y_bot = h - 36
    px_per_m_x = (h - 90) / 65.0
    px_per_m_y = (w * 0.44) / 22.0

    def to_px(xm: float, ym: float):
        return int(round(cx - ym * px_per_m_y)), int(round(y_bot - xm * px_per_m_x))

    for xm in range(0, 66, 10):
        _, py = to_px(xm, 0.0)
        cv2.line(can, (20, py), (w - 20, py), (32, 38, 50), 1)
        cv2.putText(can, f"{xm}m", (26, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 124, 145), 1, cv2.LINE_AA)
    for ym in (-20, -10, 0, 10, 20):
        px, _ = to_px(0.0, ym)
        cv2.line(can, (px, 56), (px, y_bot), (32, 38, 50), 1)

    if vp_stats:
        logged = vp_stats.get("logged_xy") or []
        if len(logged) >= 2:
            pts = np.array([to_px(float(p[0]), float(p[1])) for p in logged if 0.0 <= float(p[0]) <= 65.0], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(can, [pts], False, (30, 210, 255), 2, cv2.LINE_AA)
        cline = vp_stats.get("centerline_xy") or []
        if len(cline) >= 2:
            pts = [(float(p[0]), float(p[1])) for p in cline if 0.0 <= float(p[0]) <= 65.0]
            if len(pts) >= 2:
                left = [to_px(x, y + 1.0) for x, y in pts]
                right = [to_px(x, y - 1.0) for x, y in reversed(pts)]
                ov = can.copy()
                cv2.fillPoly(ov, [np.array(left + right, dtype=np.int32)], (55, 205, 65))
                can = cv2.addWeighted(ov, 0.55, can, 0.45, 0.0)
                cpx = np.array([to_px(x, y) for x, y in pts], dtype=np.int32)
                cv2.polylines(can, [cpx], False, (95, 255, 115), 2, cv2.LINE_AA)
        cipo_d = vp_stats.get("cipo_dist_m")
        if cipo_d is not None and 0.5 <= float(cipo_d) <= 65.0:
            px, py = to_px(float(cipo_d), 0.0)
            cv2.rectangle(can, (px - 18, py - 10), (px + 18, py + 10), (50, 65, 245), -1)
            cv2.putText(can, f"CIPO {float(cipo_d):.1f}m", (px + 24, py + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 145, 255), 1, cv2.LINE_AA)

    ex, ey = to_px(0.0, 0.0)
    cv2.rectangle(can, (ex - 14, ey - 24), (ex + 14, ey + 10), (210, 220, 232), -1)
    cv2.rectangle(can, (ex - 14, ey - 24), (ex + 14, ey + 10), (65, 245, 95), 2)

    inl = int((vp_stats or {}).get("inliers") or 0)
    st = float((vp_stats or {}).get("vp_steer_deg") or 0.0)
    spd = float((vp_stats or {}).get("speed_mps") or 0.0) * 3.6
    cv2.rectangle(can, (0, 0), (w, 50), (14, 18, 26), -1)
    cv2.putText(can, f"VisionPilot 3D Radar  |  RANSAC {inl} inliers  |  steer {st:+.1f} deg  |  Ego#1 {spd:4.1f} km/h",
                (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (225, 238, 230), 1, cv2.LINE_AA)
    cv2.putText(can, "green: 2m RANSAC corridor   red: L1 CIPO   yellow: OpenDRIVE lane centerline",
                (14, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 175, 165), 1, cv2.LINE_AA)
    return can


class LiveStreamNode(Node):
    def __init__(self) -> None:
        super().__init__("ces_tailscale_live_streamer")
        qos_rel = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)
        qos_ui = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT,
                            durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)
        self.lock = threading.Lock()
        self.vp_top = None
        self.ae_right = None
        self.comp = None
        self.vp_stats: dict = {}
        self.dirty = False
        self.create_subscription(Image, "/ces/ui/vp_top", self._on_vp_top, qos_rel)
        self.create_subscription(Image, "/ces/ui/ae_right", self._on_ae_right, qos_rel)
        self.create_subscription(Image, "/ces/ui/compare", self._on_comp, qos_rel)
        self.create_subscription(String, "/ces/ui/vp_stats", self._on_vp_stats, qos_ui)
        self.create_timer(0.05, self._emit)

    def _on_vp_top(self, msg: Image) -> None:
        im = _decode_img(msg)
        if im is not None:
            with self.lock:
                self.vp_top = im
                self.dirty = True

    def _on_ae_right(self, msg: Image) -> None:
        im = _decode_img(msg)
        if im is not None:
            with self.lock:
                self.ae_right = im
                self.dirty = True

    def _on_comp(self, msg: Image) -> None:
        im = _decode_img(msg)
        if im is not None:
            with self.lock:
                self.comp = im
                self.dirty = True

    def _on_vp_stats(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            with self.lock:
                self.vp_stats = d
        except Exception:
            pass

    def _emit(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            self.dirty = False
            vt, ar, cp, vs = self.vp_top, self.ae_right, self.comp, dict(self.vp_stats)
        if vt is None and ar is None:
            return
        left_top = _fit_panel(vt, LEFT_W, TOP_H, fill=20)
        left_bot = _render_vp_radar(vs, LEFT_W, RADAR_H)
        left = np.vstack([left_top, left_bot])
        right = _fit_panel(ar, RIGHT_W, PANEL_H, fill=20)
        top = np.hstack([left, np.full((PANEL_H, DIV_W, 3), (38, 46, 60), np.uint8), right])
        bot = _fit_panel(cp, OUT_W, BOT_H, fill=16)
        out = np.vstack([top, bot])
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            tmp = OUT_PATH.with_suffix(".tmp.jpg")
            tmp.write_bytes(enc.tobytes())
            os.replace(tmp, OUT_PATH)


def main() -> None:
    rclpy.init()
    node = LiveStreamNode()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        while not stop.is_set() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
