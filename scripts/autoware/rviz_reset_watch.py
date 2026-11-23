#!/usr/bin/env python3
"""rviz_reset_watch.py - RViz's "Reset" button also puts the car, the goal and the route back (host side, X11 only).

RViz's Reset button (bottom left of the window) only clears the displays. In the planning simulator the owner expects it to start the scene over:
the ego goes back to its start pose, the goal and the route are gone. RViz gives no signal when Reset is pressed, so this watcher looks at the
mouse: when the left button is pressed AND released on the Reset button of the active RViz window, it touches the trigger file
$LOG_ROOT/rviz_reset.trigger (LOG_ROOT = $SIM_LOG_ROOT, default $TTAW_HOME/logs/aw_sim; the container sees it as /ttaw_logs/rviz_reset.trigger).
rviz_assist.py (in the container) polls that file and does the reset (what it resets: its header, item 8). The topic /ttaw/reset (std_msgs/Empty)
does the same without the mouse.

How the click is recognised: `xinput test-xi2 --root` prints every button event with its screen position. The active window (xprop -root
_NET_ACTIVE_WINDOW) must be RViz's main window (WM_CLASS rviz2, title ending in "RViz"); its geometry (xwininfo -id) places the Reset button: a
fixed corner of the window, BUTTON_W x BUTTON_H pixels from the bottom left (measured on the autoware.rviz layout of this repo, button 65 x 24
at 0..65 / 3..27 above the bottom edge, so the default box is 72 x 30). A click outside the box, with another window active, or with another
mouse button is ignored. Nothing is grabbed or changed on the X server: the watcher only listens.

USAGE  scripts/autoware/rviz_reset_watch.py <command> [--button WxH] [--verbose]
  watch     foreground (Ctrl-C ends it); --verbose prints every button event and what was decided
  start     run 'watch' in the background (pid file $TTAW_RVIZ_RESET_PID, log next to it); run_rviz_sim.sh does this
  stop      stop the background watcher
  status    is it running
  trigger   touch the trigger file once (the same as a click on Reset, for tests)
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import time

BUTTON_W, BUTTON_H = 72, 30          # px: the hit box of the Reset button, from the bottom left corner of the RViz window
RESET_FILE = "rviz_reset.trigger"
DEBOUNCE_S = 1.0                     # clicks closer together than this make one reset (the node also ignores a reset while one runs)


def home():
    return os.environ.get("TTAW_HOME") or os.path.expanduser("~/ttaw-phase0")


def log_root():
    return os.environ.get("SIM_LOG_ROOT") or os.path.join(home(), "logs", "aw_sim")


def trigger_path():
    return os.environ.get("TTAW_RVIZ_RESET_FILE") or os.path.join(log_root(), RESET_FILE)


def pid_path():
    return os.environ.get("TTAW_RVIZ_RESET_PID") or os.path.join(home(), "tmp", "rviz_reset_watch.pid")


# ---- pure parts (tested in test_rviz_reset.py) -----------------------------------------------------------------------------------------------
_EV = re.compile(r"^\s*EVENT type\s+(\d+)\s+\((\w+)\)")
_DETAIL = re.compile(r"^\s*detail:\s*(\d+)")
_ROOT = re.compile(r"^\s*root:\s*(-?[\d.]+)/(-?[\d.]+)")


def parse_events(lines):
    """`xinput test-xi2 --root` text -> (kind, button, x, y) with kind 'press' | 'release', x/y in screen pixels. Every other event (motion, raw events,
    enter / leave, device changes) is skipped. A ButtonPress block of this xinput has `detail: <button>` and `root: <x>/<y>` and no time line
    (checked against the real output of this machine, see test_rviz_reset.py). One physical click may be reported twice (master and slave device):
    the Decider treats the second report as a debounced duplicate."""
    cur = None
    for line in lines:
        m = _EV.match(line)
        if m:
            cur = {"kind": {"ButtonPress": "press", "ButtonRelease": "release"}.get(m.group(2)), "button": None, "xy": None}
            continue
        if cur is None or cur["kind"] is None:
            continue
        mm = _DETAIL.match(line)
        if mm:
            cur["button"] = int(mm.group(1))
        mm = _ROOT.match(line)
        if mm:
            cur["xy"] = (float(mm.group(1)), float(mm.group(2)))
        if cur["button"] is not None and cur["xy"] is not None:
            ev, cur = cur, None
            yield ev["kind"], ev["button"], ev["xy"][0], ev["xy"][1]


def parse_geometry(text):
    """`xwininfo -id ID` text -> (x, y, w, h) of the window's client area in screen pixels, or None."""
    vals = {}
    for key, rx in (("x", r"Absolute upper-left X:\s*(-?\d+)"), ("y", r"Absolute upper-left Y:\s*(-?\d+)"), ("w", r"Width:\s*(\d+)"), ("h", r"Height:\s*(\d+)")):
        m = re.search(rx, text)
        if not m:
            return None
        vals[key] = int(m.group(1))
    return vals["x"], vals["y"], vals["w"], vals["h"]


def parse_active_window(text):
    """`xprop -root _NET_ACTIVE_WINDOW` text -> window id string like '0x2e00013', or None (nothing active)."""
    m = re.search(r"window id # (0x[0-9a-fA-F]+)", text)
    return m.group(1) if m and int(m.group(1), 16) != 0 else None


def is_rviz_main(prop_text):
    """`xprop -id ID WM_CLASS WM_NAME _NET_WM_NAME` text -> is this RViz's main window (class rviz2, title ends in 'RViz')"""
    cls = re.search(r"WM_CLASS\(STRING\)\s*=\s*(.*)", prop_text)
    names = re.findall(r'(?:_NET_WM_NAME\(UTF8_STRING\)|WM_NAME\(\w+\))\s*=\s*"(.*)"', prop_text)
    return bool(cls and "rviz2" in cls.group(1) and any(n.rstrip().endswith("RViz") for n in names))


def in_button(x, y, geom, w=BUTTON_W, h=BUTTON_H):
    """is the screen point inside the Reset hit box (w x h from the bottom left corner of the window geometry (gx, gy, gw, gh))"""
    gx, gy, gw, gh = geom
    return gx <= x < gx + w and gy + gh - h <= y < gy + gh


class Decider:
    """press and release both on the Reset button of the active RViz main window -> fire once per DEBOUNCE_S. The environment is injected
    (geometry_of(window id) -> geom | None, active() -> (window id, is_rviz) | None) so the logic is tested without an X server."""

    def __init__(self, active, geometry_of, button=(BUTTON_W, BUTTON_H), now=time.monotonic):
        self.active, self.geometry_of, self.button, self.now = active, geometry_of, button, now
        self.press_xy = None
        self.last_fire = -1e9

    def feed(self, kind, button, x, y):
        """-> (fire: bool, why: str). The window is looked at on the release, not on the press: the click that gives RViz the focus is still a click."""
        if button != 1:
            return False, f"button {button}: not the left button"
        if kind == "press":
            self.press_xy = (x, y)
            return False, "press"
        a = self.active()
        if a is None or not a[1]:
            return False, "the active window is not RViz's main window"
        geom = self.geometry_of(a[0])
        if geom is None:
            return False, "no window geometry"
        if self.press_xy is None or not in_button(*self.press_xy, geom, *self.button):
            return False, "the press was not on the Reset button"
        if not in_button(x, y, geom, *self.button):
            return False, "released outside the Reset button"
        self.press_xy = None
        t = self.now()
        if t - self.last_fire < DEBOUNCE_S:
            return False, "debounced"
        self.last_fire = t
        return True, "click on Reset"


# ---- X11 access (host) ---------------------------------------------------------------------------------------------------------------------
def run(cmd, timeout=3):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def active_window():
    wid = parse_active_window(run(["xprop", "-root", "_NET_ACTIVE_WINDOW"]))
    if wid is None:
        return None
    return wid, is_rviz_main(run(["xprop", "-id", wid, "WM_CLASS", "WM_NAME", "_NET_WM_NAME"]))


def geometry_of(wid):
    return parse_geometry(run(["xwininfo", "-id", wid]))


def fire(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{time.time():.3f}\n")
    os.replace(tmp, path)                                 # a new inode and mtime: rviz_assist.py compares the mtime


def watch(a):
    for tool in ("xinput", "xprop", "xwininfo", "stdbuf"):
        if subprocess.run(["which", tool], capture_output=True).returncode != 0:
            sys.exit(f"rviz_reset_watch: {tool} not found (apt install x11-utils xinput)")
    if not os.environ.get("DISPLAY"):
        sys.exit("rviz_reset_watch: DISPLAY is not set (an X11 session is needed)")
    path = trigger_path()
    dec = Decider(active_window, geometry_of, (a.button_w, a.button_h))
    # stdbuf: xinput block-buffers its stdout when it is a pipe, and a click would arrive minutes late
    proc = subprocess.Popen(["stdbuf", "-oL", "xinput", "test-xi2", "--root"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    print(f"[rviz_reset_watch] watching clicks; the Reset button of RViz fires {path}", flush=True)
    try:
        for kind, button, x, y in parse_events(proc.stdout):
            go, why = dec.feed(kind, button, x, y)
            if a.verbose and kind == "release":
                print(f"[rviz_reset_watch] {kind} button {button} at ({x:.0f}, {y:.0f}): {why}", flush=True)
            if go:
                fire(path)
                print(f"[rviz_reset_watch] {time.strftime('%H:%M:%S')} Reset pressed: {path} touched", flush=True)
        # the event stream ended: xinput died (the X server went away, or another program already listens for button events on the root window:
        # X lets only one client select them, an `xinput test-xi2 --root` left running is the usual one)
        err = proc.stderr.read().strip()
        print(f"[rviz_reset_watch] xinput ended: {err[:300] or 'no message'}", flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()


def running_pid():
    try:
        pid = int(open(pid_path()).read().split()[0])
        os.kill(pid, 0)
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return pid if b"rviz_reset_watch" in f.read() else None
    except (OSError, ValueError, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["watch", "start", "stop", "status", "trigger"])
    ap.add_argument("--button", default=f"{BUTTON_W}x{BUTTON_H}", help="hit box of the Reset button, WxH pixels from the bottom left of the window")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    m = re.fullmatch(r"(\d+)x(\d+)", a.button)
    if not m:
        sys.exit("--button must be WxH, e.g. 72x30")
    a.button_w, a.button_h = int(m.group(1)), int(m.group(2))
    if a.command == "watch":
        watch(a)
    elif a.command == "trigger":
        fire(trigger_path())
        print(f"touched {trigger_path()}")
    elif a.command == "status":
        pid = running_pid()
        print(f"running (pid {pid})" if pid else "not running")
        sys.exit(0 if pid else 1)
    elif a.command == "stop":
        pid = running_pid()
        if pid:
            os.kill(pid, signal.SIGTERM)
            print(f"stopped pid {pid}")
        else:
            print("not running")
    else:                                                 # start
        pid = running_pid()
        if pid:
            print(f"already running (pid {pid})")
            return
        os.makedirs(os.path.dirname(pid_path()), exist_ok=True)
        logf = open(os.path.join(os.path.dirname(pid_path()), "rviz_reset_watch.log"), "ab")
        cmd = [sys.executable, os.path.abspath(__file__), "watch", "--button", a.button] + (["--verbose"] if a.verbose else [])
        p = subprocess.Popen(cmd, stdout=logf, stderr=logf, stdin=subprocess.DEVNULL, start_new_session=True)
        with open(pid_path(), "w") as f:
            f.write(f"{p.pid}\n")
        time.sleep(1.5)                                       # xinput needs about a second to fail when the root window is taken
        if p.poll() is not None:
            sys.exit(f"rviz_reset_watch: the watcher exited at once (see {logf.name})")
        print(f"started pid {p.pid} (log {logf.name})")


if __name__ == "__main__":
    main()
