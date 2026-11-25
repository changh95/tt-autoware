#!/usr/bin/env python3
"""test_rviz_reset.py - checks for RViz's Reset button doing a scene reset (no X server, no ROS needed).

  python3 scripts/autoware/test_rviz_reset.py

Covers rviz_reset_watch.py (the host side: xinput / xprop / xwininfo text parsing, the hit box, the click decision, the trigger file) and, as
source checks, the parts of rviz_assist.py and run_rviz_sim.sh that cannot run here (rclpy lives in the Autoware container; the reset itself is
checked live, see docs/phase0/autoware.md).
"""
import ast
import importlib.util
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rviz_reset_watch", os.path.join(HERE, "rviz_reset_watch.py"))
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def ev(name, etype, device, detail, x, y):
    """one event block exactly as `xinput test-xi2 --root` prints it on this machine (no time line)"""
    return (f"EVENT type {etype} ({name})\n    device: {device} (4)\n    detail: {detail}\n    flags: \n    root: {x:.2f}/{y:.2f}\n    event: {x:.2f}/{y:.2f}\n"
            f"    buttons:\n    modifiers: locked 0 latched 0 base 0 effective: 0\n    group: locked 0 latched 0 base 0 effective: 0\n    valuators:\n"
            f"    windows: root 0x200 event 0x200 child 0x280000a\n")


# the other blocks of a real click, copied from a capture of this machine (they must not confuse the parser)
NOISE = """EVENT type 15 (RawButtonPress)
    device: 2 (4)
    detail: 1
    flags: 
    valuators:

EVENT type 7 (Enter)
    device: 4 (4)
    windows: root 0x200 event 0x200 child 0x0
    mode: NotifyGrab (detail NotifyInferior)
    flags:  [same screen]
    buttons: 1
    modifiers: locked 0 latched 0 base 0 effective: 0
    group: locked 0 latched 0 base 0 effective: 0
    root x/y:  102.00 / 1615.00
    event x/y: 102.00 / 1615.00
EVENT type 17 (RawMotion)
    device: 2 (4)
    detail: 0
    flags: 
    valuators:
          0: 1377.00 (1377.00)
          1: 2252.00 (2252.00)

"""


XWININFO = """
xwininfo: Window id: 0x2e00013 "/ws/install/autoware_launch/share/autoware_launch/rviz/autoware.rviz* - RViz"

  Absolute upper-left X:  70
  Absolute upper-left Y:  64
  Relative upper-left X:  10
  Relative upper-left Y:  45
  Width: 2490
  Height: 1565
  Depth: 24
"""
XPROP_RVIZ = ('WM_CLASS(STRING) = "rviz2", "rviz2"\nWM_NAME(STRING) = "/ws/install/autoware_launch/share/autoware_launch/rviz/autoware.rviz* - RViz"\n'
              '_NET_WM_NAME(UTF8_STRING) = "/ws/install/autoware_launch/share/autoware_launch/rviz/autoware.rviz* - RViz"\n')
XPROP_TERM = 'WM_CLASS(STRING) = "gnome-terminal-server", "Gnome-terminal"\nWM_NAME(STRING) = "deepgadget@host: ~"\n_NET_WM_NAME(UTF8_STRING) = "deepgadget@host: ~"\n'
XPROP_RVIZ_DIALOG = 'WM_CLASS(STRING) = "rviz2", "rviz2"\nWM_NAME(STRING) = "Select a file"\n_NET_WM_NAME(UTF8_STRING) = "Select a file"\n'

# ---- parsing ------------------------------------------------------------------------------------------------------------------------------
GEOM = W.parse_geometry(XWININFO)
check(GEOM == (70, 64, 2490, 1565), f"xwininfo geometry parsed: {GEOM}")
check(W.parse_geometry("nothing useful") is None, "xwininfo text without a geometry -> None")
check(W.parse_active_window("_NET_ACTIVE_WINDOW(WINDOW): window id # 0x2e00013\n") == "0x2e00013", "active window id parsed")
check(W.parse_active_window("_NET_ACTIVE_WINDOW(WINDOW): window id # 0x0\n") is None, "active window 0x0 -> None")
check(W.parse_active_window("_NET_ACTIVE_WINDOW:  not found.\n") is None, "no _NET_ACTIVE_WINDOW -> None")
check(W.is_rviz_main(XPROP_RVIZ), "RViz main window recognised (class rviz2, title ends in RViz)")
check(not W.is_rviz_main(XPROP_TERM), "a terminal is not RViz")
check(not W.is_rviz_main(XPROP_RVIZ_DIALOG), "an RViz dialog (class rviz2, other title) is not the main window")
check(not W.is_rviz_main(""), "empty xprop output is not RViz")

text = (ev("Motion", 6, 4, 0, 10, 10) + NOISE
        + ev("ButtonPress", 4, 4, 1, 100.0, 1610.0) + NOISE + ev("ButtonRelease", 5, 4, 1, 101.5, 1611.25)
        + ev("ButtonPress", 4, 4, 3, 5.0, 6.0))
evs = list(W.parse_events(text.splitlines(True)))
check(evs == [("press", 1, 100.0, 1610.0), ("release", 1, 101.5, 1611.25), ("press", 3, 5.0, 6.0)],
      f"xinput events (real format): motion, raw, enter/leave blocks skipped; positions and buttons kept: {evs}")
check(list(W.parse_events(["garbage\n", "root: 1/2\n", "detail: 1\n"])) == [], "lines outside an EVENT block are ignored")
check(list(W.parse_events(ev("ButtonPress", 4, 4, 1, 7, 8).splitlines(True))) == [("press", 1, 7.0, 8.0)], "a ButtonPress block without a time line parses")
check(list(W.parse_events(ev("ButtonPress", 4, 4, 1, 7, 8).splitlines(True)[:3])) == [], "a ButtonPress block cut before its position yields nothing")

# ---- hit box ------------------------------------------------------------------------------------------------------------------------------
gx, gy, gw, gh = GEOM
check(W.in_button(gx + 30, gy + gh - 14, GEOM), "the middle of the measured button (65 x 24 at the bottom left) is inside the box")
check(W.in_button(gx, gy + gh - 1, GEOM), "the bottom left pixel is inside")
check(not W.in_button(gx - 1, gy + gh - 14, GEOM), "one pixel left of the window is outside")
check(not W.in_button(gx + W.BUTTON_W, gy + gh - 14, GEOM), "right of the box is outside")
check(not W.in_button(gx + 30, gy + gh - W.BUTTON_H - 1, GEOM), "above the box is outside")
check(not W.in_button(gx + 30, gy + gh, GEOM), "below the window is outside")
check(not W.in_button(gx + gw - 30, gy + gh - 14, GEOM), "the bottom right corner is outside (the fps label is there)")
check(W.BUTTON_W >= 65 and W.BUTTON_H >= 24, "the box covers the measured button (65 x 24)")

# ---- decision -----------------------------------------------------------------------------------------------------------------------------
now = [0.0]


def decider(active=("0x2e00013", True), geom=GEOM):
    return W.Decider(lambda: active, lambda wid: geom, now=lambda: now[0])


inside, outside = (gx + 30, gy + gh - 14), (gx + 800, gy + 400)
d = decider()
check(d.feed("press", 1, *inside)[0] is False and d.feed("release", 1, *inside) == (True, "click on Reset"), "press + release on the button fires")
now[0] = 0.5
d.feed("press", 1, *inside)
check(d.feed("release", 1, *inside) == (False, "debounced"), "a second click within 1 s is debounced")
now[0] = 5.0
d.feed("press", 1, *inside)
check(d.feed("release", 1, *inside)[0] is True, "a click after the debounce time fires again")
d = decider()
now[0] = 100.0
fired = 0
for k in ("press", "press", "release", "release"):         # master and slave report of one click
    fired += d.feed(k, 1, *inside)[0]
check(fired == 1, "one click reported twice (master + slave device) fires once")
now[0] = 0.0
d = decider()
d.feed("press", 1, *outside)
check(d.feed("release", 1, *outside)[0] is False, "a click elsewhere in RViz does not fire")
d = decider()
d.feed("press", 1, *inside)
check(d.feed("release", 1, *outside)[0] is False, "pressed on the button, released outside (a drag away) does not fire")
d = decider()
d.feed("press", 1, *outside)
check(d.feed("release", 1, *inside)[0] is False, "pressed outside, released on the button does not fire")
d = decider()
d.feed("press", 3, *inside)
check(d.feed("release", 3, *inside)[0] is False, "the right button does not fire")
d = decider(active=("0x280000a", False))
d.feed("press", 1, *inside)
check(d.feed("release", 1, *inside)[0] is False, "another window active (the same screen position) does not fire")
d = decider(active=None)
d.feed("press", 1, *inside)
check(d.feed("release", 1, *inside)[0] is False, "no active window does not fire")
d = decider(geom=None)
d.feed("press", 1, *inside)
check(d.feed("release", 1, *inside)[0] is False, "unknown window geometry does not fire")
d = decider()
check(d.feed("release", 1, *inside)[0] is False, "a release without a press does not fire")
d = decider()
moved = (70 + 500, 64 + 100)                                   # the window moved: the box moves with it
g2 = (moved[0], moved[1], 1600, 900)
d2 = W.Decider(lambda: ("0x1", True), lambda wid: g2, now=lambda: 0.0)
pt = (g2[0] + 20, g2[1] + g2[3] - 10)
d2.feed("press", 1, *pt)
check(d2.feed("release", 1, *pt)[0] is True, "a moved and resized window: the box follows its bottom left corner")

# ---- trigger file -------------------------------------------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    env = dict(os.environ, SIM_LOG_ROOT=os.path.join(tmp, "logs"), TTAW_HOME=tmp)
    env.pop("TTAW_RVIZ_RESET_FILE", None)
    path = os.path.join(tmp, "logs", W.RESET_FILE)
    r = subprocess.run([sys.executable, os.path.join(HERE, "rviz_reset_watch.py"), "trigger"], env=env, capture_output=True, text=True)
    check(r.returncode == 0 and os.path.isfile(path), f"`trigger` creates $SIM_LOG_ROOT/{W.RESET_FILE} (rc {r.returncode})")
    m1 = os.stat(path).st_mtime_ns
    time.sleep(0.02)
    subprocess.run([sys.executable, os.path.join(HERE, "rviz_reset_watch.py"), "trigger"], env=env, capture_output=True, text=True)
    check(os.stat(path).st_mtime_ns != m1, "a second trigger changes the file's mtime (what rviz_assist.py compares)")
    check(not os.path.exists(path + ".tmp"), "no temporary file is left behind")
    r = subprocess.run([sys.executable, os.path.join(HERE, "rviz_reset_watch.py"), "status"], env=dict(env, TTAW_RVIZ_RESET_PID=os.path.join(tmp, "x.pid")), capture_output=True, text=True)
    check(r.returncode == 1 and "not running" in r.stdout, "`status` without a watcher: not running, exit 1")
    r = subprocess.run([sys.executable, os.path.join(HERE, "rviz_reset_watch.py"), "watch", "--button", "big"], env=env, capture_output=True, text=True)
    check(r.returncode != 0, "a malformed --button is refused")

# ---- source checks of the container side --------------------------------------------------------------------------------------------------
src = open(os.path.join(HERE, "rviz_assist.py")).read()
tree = ast.parse(src)
funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
check({"start_reset", "reset_worker", "reset_pose", "reset_route", "reset_objects", "poll_reset_file", "on_initialpose", "init_request", "parse_home"} <= funcs,
      "rviz_assist.py has the reset methods")
for flag in ('"--no-reset"', '"--home"', '"--park"', '"--reset-ego"', '"--reset-file"'):
    check(flag in src, f"rviz_assist.py has the option {flag}")
check('"/ttaw/reset"' in src and "Empty" in src, "rviz_assist.py listens on /ttaw/reset (std_msgs/Empty)")
check("self.goal_seq += 1" in src.split("def start_reset")[1].split("def reset_worker")[0], "start_reset drops a goal click that is still being worked on")
check("self.reset_lock.release()" in src.split("def reset_worker")[1].split("def reset_pose")[0] and "finally:" in src.split("def reset_worker")[1].split("def reset_pose")[0],
      "reset_worker releases the lock in a finally block (a failed reset cannot block the next one)")
check("self.reset_lock.locked()" in src.split("def on_loc")[1].split("def init_request")[0], "the localization recovery stands aside while a reset runs")
check("Reset" in src.split('"""')[1] and "8. RViz" in src, "the docstring describes the reset (item 8)")
rw = src.split("def reset_worker")[1].split("def reset_pose")[0]
check(rw.index("self.reset_pose()") < rw.index("self.reset_route()") < rw.index("self.reset_objects()"), "reset order: the ego first (a stopped vehicle lets clear_route through), then the route, then the objects")
rp = src.split("def reset_pose")[1].split("def reset_route")[0]
check(rp.count("self.home") == 1 and "self.park" in rp, "reset_pose reads the start pose once (a 2D Pose Estimate arriving during the reset cannot split the pose and the check)")
check("LaneletRoute" in src.split("def reset_route")[1].split("def reset_objects")[0] and "pub_route.publish" in src, "reset_route makes the planner forget its route with an empty LaneletRoute")
check("SimulatedObject.DELETE_ALL" in src.split("def reset_objects")[1].split("# ---- goal fallback")[0], "reset_objects publishes DELETE_ALL")
check("not self.parked" in src.split("def on_ego")[1].split("def on_perception")[0], "the fallback start pose does not take the parking spot")
check("self.targets.pose_estimate()" in src.split("def on_initialpose")[1].split("def reset_mtime")[0], "a 2D Pose Estimate brings the traffic back after a reset")
check("self.targets.reset_begin()" in src.split("def reset_objects")[1].split("# ---- goal fallback")[0]
      and "self.targets.reset_end(" in src.split("def reset_objects")[1].split("# ---- goal fallback")[0],
      "reset_objects remembers the cars, buses and pedestrians and brings them back (start) or waits for the pose (park)")
check(src.count("self.a.reset_ego") >= 3 and 'choices=["park", "start"]' in src, "--reset-ego has the two modes park and start")
sh = open(os.path.join(HERE, "run_rviz_sim.sh")).read()
check('rviz_reset_watch.py" start' in sh, "run_rviz_sim.sh starts the watcher")

print()
print(f"{len(FAILS)} FAILED" if FAILS else "all passed")
sys.exit(1 if FAILS else 0)
