#!/usr/bin/env python3
"""test_meteor_lib.py - checks of meteor_lib.py (the METEOR demo's pure logic). No ROS, no chip, no network.

  python3 -B scripts/autoware/test_meteor_lib.py      host (numpy + PyYAML; the cv2 checks are skipped without cv2)
  inside the Autoware container the cv2 checks run too:  python3 -B /ttaw_scripts/test_meteor_lib.py
Prints "test_meteor_lib: N checks passed" or the first failure (exit 1).
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meteor_lib as ML  # noqa: E402

N = 0


def check(cond, what):
    global N
    if not cond:
        print(f"FAIL: {what}")
        sys.exit(1)
    N += 1


def close(a, b, tol=1e-9):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol)


# PandaSet front camera (sequence 019 intrinsics.json)
K_FRONT = np.array([[1970.0131, 0, 970.0002], [0, 1970.0091, 483.2988], [0, 0, 1]])


def test_geometry():
    for yaw in (-3.0, -1.0, 0.0, 0.7, 2.5):
        q = ML.yaw_quat(yaw)
        R = ML.quat_to_mat(*q)
        check(abs(ML.yaw_of(np.vstack([np.hstack([R, [[0], [0], [0]]]), [0, 0, 0, 1]])) - yaw) < 1e-9, f"yaw round trip {yaw}")
        check(close(ML.quat_to_mat(*ML.mat_to_quat(R)), R), "mat_to_quat round trip")
    # a rotation with every branch of mat_to_quat
    for axis in (np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1]), np.array([1, 1, 1]) / math.sqrt(3)):
        for ang in (0.3, 2.9, math.pi - 1e-3):
            s = math.sin(ang / 2)
            q = (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(ang / 2))
            R = ML.quat_to_mat(*q)
            check(close(ML.quat_to_mat(*ML.mat_to_quat(R)), R, 1e-7), f"mat_to_quat branch axis {axis} angle {ang}")
    T = ML.transform_matrix((1, 2, 3), ML.yaw_quat(0.5))
    check(close(T[:3, 3], [1, 2, 3]) and abs(ML.yaw_of(T) - 0.5) < 1e-12, "transform_matrix")


def test_intrinsics():
    k = ML.scale_K(K_FRONT, (1920, 1080))
    check(close(k[0], K_FRONT[0] * 0.4) and close(k[1], K_FRONT[1] * 0.4) and close(k[2], [0, 0, 1]),
          "scale_K 1920x1080 -> 768x432 is x0.4 per row (the package's rule)")
    k2 = ML.scale_K(K_FRONT, (1000, 500), (500, 400))
    check(abs(k2[0, 0] - K_FRONT[0, 0] * 0.5) < 1e-9 and abs(k2[1, 1] - K_FRONT[1, 1] * 0.8) < 1e-9, "scale_K anisotropic")
    (x0, y0, cw, ch), Kc = ML.narrow_crop(K_FRONT, (1920, 1080))
    check(cw == 1070 and ch == 602, f"narrow crop size 1070x602 for fx 1970 and 30.4 deg (got {cw}x{ch})")
    check(abs(ML.hfov_deg(Kc, cw) - ML.NARROW_HFOV_DEG) < 0.05, "narrow crop has METEOR's 30.4 deg field of view")
    check(0 <= x0 and x0 + cw <= 1920 and 0 <= y0 and y0 + ch <= 1080, "narrow crop inside the image")
    check(abs(Kc[0, 2] - cw / 2) <= 1.0 and abs(Kc[1, 2] - ch / 2) <= 1.0, "narrow crop centred on the principal point")
    kn = ML.scale_K(Kc, (cw, ch))
    check(abs(ML.hfov_deg(kn, ML.NET_W) - ML.NARROW_HFOV_DEG) < 0.05, "narrow crop keeps its fov at 768x432")
    # a principal point near the border: the crop is clipped into the image and K follows
    Kb = K_FRONT.copy()
    Kb[0, 2] = 100.0
    (x0, _y0, cw, _ch), Kc = ML.narrow_crop(Kb, (1920, 1080))
    check(x0 == 0 and abs(Kc[0, 2] - 100.0) < 1e-9, "crop clipped at the left border, cx unchanged")


def test_projection():
    # a forward-looking optical camera 1.5 m above the road at x = 2
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)  # columns: optical x,y,z in base_link
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [2.0, 0.0, 1.5]
    K = ML.scale_K(K_FRONT, (1920, 1080))
    uv, ok = ML.project(K, T, np.array([[12.0, 0.0, 1.5], [12.0, 1.0, 1.5], [-5.0, 0.0, 0.0]]))
    check(ok.tolist() == [True, True, False], "points behind the camera are masked")
    check(close(uv[0], [K[0, 2], K[1, 2]], 1e-6), "a point on the optical axis projects to the principal point")
    check(uv[1, 0] < uv[0, 0], "a point to the left (y > 0) projects left of centre")
    c = ML.box_corners((10, 0), (4, 2), 0.0, 0.0, 1.6)
    check(c.shape == (8, 3) and close(c[:, 0].min(), 8) and close(c[:, 0].max(), 12) and close(c[:, 1].max(), 1),
          "box corners")
    c90 = ML.box_corners((0, 0), (4, 2), math.pi / 2)
    check(close(c90[:, 1].max(), 2) and close(c90[:, 0].max(), 1), "box corners rotated by yaw")


def test_lane():
    lane = np.zeros((ML.LANE_ROWS, ML.LANE_COLS), np.uint8)
    lane[0, 0] = 4                      # 80 m ahead, 50 m left (cell centre 79.9, 49.9)
    lane[799, 499] = 5                  # behind right
    lane[400, 250] = 3                  # just behind/right of the ego: x = -0.1, y = -0.1
    lane[100:110, 100:110] = 1          # a road patch of 100 cells
    xyz, cls = ML.lane_cells(lane, (3, 4, 5))
    got = {int(k): tuple(round(float(v), 3) for v in p[:2]) for p, k in zip(xyz, cls)}
    want = {4: (79.9, 49.9), 5: (-79.9, -49.9), 3: (-0.1, -0.1)}
    check(set(got) == set(want) and all(close(got[k], want[k], 1e-4) for k in want), f"lane cell centres {got}")
    check(np.allclose(xyz[:, 2], 0.02), "lane cells at z = 0.02")
    xyz2, cls2 = ML.lane_cells(lane, (1,), stride=2)
    check(len(xyz2) == 25 and set(cls2.tolist()) == {1}, "stride 2 keeps every other row and column")
    rgb = ML.pack_rgb(np.array([4, 5], np.uint8))
    u = rgb.view(np.uint32)
    want = [(ML.LANE_RGB[k][0] << 16) | (ML.LANE_RGB[k][1] << 8) | ML.LANE_RGB[k][2] for k in (4, 5)]
    check(u.tolist() == want, "rgb packing 0x00RRGGBB")
    b = ML.cloud_bytes(xyz, ML.pack_rgb(cls))
    check(len(b) == 16 * len(xyz), "cloud record size 16")
    rec = np.frombuffer(b, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
    check(close(rec["x"], xyz[:, 0], 1e-5), "cloud bytes keep x")
    try:
        ML.lane_cells(np.zeros((10, 10), np.uint8), (1,))
        check(False, "a wrong lane shape is refused")
    except ValueError:
        check(True, "a wrong lane shape is refused")


def fake_response(**over):
    d = {"model": "meteor-p150", "frame_id": "base_link", "num_detections": 2,
         "detections": [{"label": "VEHICLE", "label_id": 0, "score": 0.99, "center": [-12.86, 0.096], "size": [4.39, 1.74],
                         "yaw": -0.07, "stationary": False, "future_mode": 0,
                         "future": [[-11.9, -0.09], [-10.7, -0.16], [-9.6, -0.2], [-8.4, -0.2], [-7.3, -0.2], [-6.1, -0.2]]},
                        {"label": "VRU", "label_id": 1, "score": 0.4, "center": [8.0, 4.0], "size": [0.8, 0.8], "yaw": 0.0,
                         "stationary": True, "future": []}],
         "trajectory": [[1.0, 0.0], [2.0, 0.0], [3.0, 0.1], [4.0, 0.2], [5.0, 0.3], [6.0, 0.4]], "columns": ["x", "y"],
         "plan": {"mode": 2, "mode_probs": [0.2, 0.3, 0.5], "paths": [[[1, 0]] * 6, [[1, 1]] * 6, [[2, 0]] * 6],
                  "steer": 0.0025, "accel": 0.02, "brake_prob": 0.13, "dt": 0.5},
         "detections_2d": {"CAM_FRONT_WIDE": [{"label": "car", "label_id": 1, "score": 0.52, "box_xyxy": [412, 211, 438, 230]}]},
         "unknown_obstacles": [], "traffic_light": {"state": "red", "state_id": 3, "probs": [0.36, 0.14, 0.03, 0.47]},
         "lane": None, "lane_classes": list(ML.LANE_CLASSES), "meta": {"present": [True] * 8, "v0": 8.0},
         "timing_ms": {"decode": 81.4, "device": 118.2, "total": 216.2}}
    d.update(over)
    return d


def test_request_response():
    imgs = {c: b"\xff\xd8jpeg" + c.encode() for c in ML.METEOR_CAMERAS if c != "CAM_BACK_NARROW"}
    Ks = {c: ML.scale_K(K_FRONT, (1920, 1080)) for c in imgs}
    Ts = {c: np.eye(4) for c in imgs}
    st = ML.stream_entry("pandaset_019_1", True, 1557540817.25, np.eye(4))
    req = ML.build_request(imgs, Ks, Ts, 8.5, st)
    check([e["camera"] for e in req["images"]] == list(ML.METEOR_CAMERAS[:7]), "images in METEOR's order, BACK_NARROW absent")
    check(base64.b64decode(req["images"][0]["data"]) == imgs["CAM_FRONT_WIDE"], "base64 of the image bytes")
    cam = req["calibration"]["cameras"]["CAM_FRONT_NARROW"]
    check(len(cam["intrinsics"]) == 3 and len(cam["T_ref_from_camera"]) == 4 and cam["image_size"] == [768, 432],
          "calibration per camera: 3x3 K, 4x4 T, image size")
    check(req["ego_speed"] == 8.5 and req["stream"]["reset"] is True and req["stream"]["id"] == "pandaset_019_1",
          "ego speed and stream")
    check(set(req) == {"images", "calibration", "ego_speed", "stream"}, "only fields of the /predict contract")
    json.dumps(req)
    check(True, "request is JSON serialisable")
    # what the node sends: all eight slots, CAM_BACK_NARROW an all-zero image with its donor's K and pose
    imgs8 = dict(imgs, CAM_BACK_NARROW=b"zero-png")
    Ks8 = dict(Ks, CAM_BACK_NARROW=Ks["CAM_BACK_WIDE"])
    Ts8 = dict(Ts, CAM_BACK_NARROW=Ts["CAM_BACK_WIDE"])
    req8 = ML.build_request(imgs8, Ks8, Ts8, 8.5, st)
    check([e["camera"] for e in req8["images"]] == list(ML.METEOR_CAMERAS), "all eight slots in METEOR's order (the HTTP route)")
    check(req8["calibration"]["cameras"]["CAM_BACK_NARROW"]["T_ref_from_camera"]
          == req8["calibration"]["cameras"]["CAM_BACK_WIDE"]["T_ref_from_camera"], "absent narrow camera carries its donor's pose")
    for bad, what in (({k: v for k, v in imgs.items() if k != "CAM_BACK_WIDE"}, "a missing wide camera"),
                      (dict(imgs, CAM_TOP=b"x"), "an unknown camera")):
        try:
            ML.build_request(bad, dict(Ks, CAM_TOP=Ks["CAM_FRONT_WIDE"]), dict(Ts, CAM_TOP=np.eye(4)), 1.0)
            check(False, f"{what} is refused")
        except ValueError:
            check(True, f"{what} is refused")
    try:
        ML.build_request(imgs, Ks, Ts, float("nan"))
        check(False, "a NaN ego speed is refused")
    except ValueError:
        check(True, "a NaN ego speed is refused")
    r = ML.parse_response(fake_response())
    check(len(r["detections"]) == 2 and r["detections"][1]["label"] == "VRU" and r["detections"][1]["stationary"],
          "detections parsed")
    check(r["plan"]["mode"] == 2 and len(r["plan"]["paths"]) == 3 and r["traffic_light"]["state"] == "red", "plan, light")
    check(r["detections_2d"]["CAM_FRONT_WIDE"][0]["box_xyxy"] == [412.0, 211.0, 438.0, 230.0], "2D boxes")
    try:
        ML.parse_response({"status": "ok"})
        check(False, "a body that is not METEOR's is refused")
    except ValueError:
        check(True, "a body that is not METEOR's is refused")
    tp = ML.trajectory_with_origin(r["trajectory"], 0.5)
    check(tp[0][:3] == (0.0, 0.0, 0.0) and len(tp) == 7 and abs(tp[0][3] - 2.0) < 1e-9 and abs(tp[-1][0] - 3.0) < 1e-9,
          "trajectory starts at the ego, speed from spacing / dt, 3 s long")
    check(abs(tp[-1][3] - tp[-2][3]) < 1e-12, "last point keeps the previous speed")
    d = ML.densify([(0, 0), (2, 0), (2, 1)], 0.5)
    check(len(d) == 7 and d[0] == (0, 0) and d[-1] == (2, 1) and close(d[4], (2, 0)), f"densify {d}")
    hs = ML.heading_along([(0, 0), (1, 0), (1, 1), (1, 1)])
    check(close(hs, [0, math.pi / 2, math.pi / 2, math.pi / 2]), f"heading along a path {hs}")
    txt = ML.summary_text(r, scene="TIER IV valday", frame=3, round_trip_ms=181.0, dropped=0, data_note="note", logged_path=True)
    check("1 vehicles, 1 VRU" in txt and "red (0.47)" in txt and "mode 2 (p 0.50)" in txt and "device 118 ms" in txt
          and "in 3.0 s" in txt and "yellow: actual path" in txt and txt.startswith("TIER IV valday"), "overlay text")
    txt2 = ML.summary_text(r, scene="PandaSet 019", frame=3, round_trip_ms=1.0, dropped=0, data_note="n", logged_path=False)
    check("actual path" not in txt2, "no logged-path legend without a logged path")
    txt3 = ML.summary_text(r, scene="s", frame=1, round_trip_ms=1.0, dropped=0, data_note="", logged_path=True, vru_threshold=0.4)
    check("VRU (score >= 0.4)" in txt3 and max(len(l) for l in txt3.splitlines()) <= 110, "legend names the VRU threshold, lines that fit the overlay")
    r4 = ML.parse_response(fake_response(trajectory=[[1.0, 0.0]] * 4))
    check("in 2.0 s" in ML.summary_text(r4, scene="s", frame=1, round_trip_ms=1.0, dropped=0, data_note="", logged_path=False),
          "overlay horizon follows the number of points and dt")
    check("p150" in ML.title_text("fast") and "fast" in ML.title_text("fast"), "title")
    tri = ML.ribbon([(0.0, 0.0), (2.0, 0.0)], 1.8, 0.1)
    ys = sorted({round(p[1], 6) for p in tri})
    check(len(tri) % 6 == 0 and len(tri) == 6 * 4 and ys == [-0.9, 0.9] and all(p[2] == 0.1 for p in tri),
          "ribbon: two triangles per 0.5 m segment, 1.8 m wide")
    # base_link -> map: ego at (100, 50, 3) heading 90 deg; a straight path ahead goes north in the map
    T = ML.transform_matrix((100.0, 50.0, 3.0), ML.yaw_quat(math.pi / 2))
    tm = ML.trajectory_to_map(T, [[2.0, 0.0], [4.0, 0.0], [6.0, 1.0]], 0.5, z_lift=0.1)
    check(len(tm) == 4 and close(tm[0][1:4], (100.0, 50.0, 3.1)) and close(tm[1][1:3], (100.0, 52.0))
          and close(tm[3][1:3], (99.0, 56.0)), f"trajectory points in the map {tm}")
    check(abs(tm[0][4] - math.pi / 2) < 1e-9 and abs(tm[0][5] - 4.0) < 1e-9 and abs(tm[2][4] - (math.pi / 2 + math.atan2(1, 2))) < 1e-9,
          "map yaw = ego yaw + path heading; speed from spacing")
    T2 = ML.transform_matrix((0.0, 0.0, 0.0), ML.yaw_quat(3.0))
    tm2 = ML.trajectory_to_map(T2, [[1.0, 1.0]], 0.5)
    check(all(-math.pi <= p[4] <= math.pi for p in tm2), "map yaw wrapped to [-pi, pi]")
    line = json.loads(ML.frame_report(r, stamp=1.5, seq="019", frame=3, round_trip_ms=181.0, request_bytes=10, dropped=0))
    check(line["n_det"] == 2 and line["n_vehicle"] == 1 and line["plan_mode"] == 2, "frame report")


def test_window_state_and_config():
    s = ML.qt_window_state(1, [("FrontCamera", 478), ("Cameras", 328)], (800, 1000), (1116, 1000))
    p = ML.parse_qt_window_state(s)
    a = p["areas"][0]
    check(p["version"] == 0 and len(p["areas"]) == 1 and a["area"] == 1 and a["size"] == (800, 1000), "dock area")
    check([i["name"] for i in a["info"]["items"]] == ["FrontCamera", "Cameras"] and a["info"]["orientation"] == 2,
          "two stacked dock widgets")
    check(a["info"]["items"][1]["pos"] == 482 and p["central"] == (1116, 1000) and p["rest_bytes"] == 0,
          "positions, central size, nothing left over")
    try:
        import yaml  # noqa: PLC0415
    except ImportError:
        print("  (PyYAML missing: config parse skipped)")
        return
    cfg = yaml.safe_load(ML.rviz_config())
    names = [d["Name"] for d in cfg["Visualization Manager"]["Displays"]]
    check(names == ["Lane map road", "Lane map markings", "LiDAR raster (context)", "Ego vehicle", "METEOR plan", "METEOR objects",
                    "Logged path (where the car drove)", "METEOR title", "METEOR text", "Front camera", "All cameras"],
          f"display list {names}")
    topics = {d["Name"]: d["Topic"]["Value"] for d in cfg["Visualization Manager"]["Displays"]}
    check(topics["METEOR objects"] == "/perception/object_recognition/meteor/objects"
          and topics["LiDAR raster (context)"] == "/sensing/lidar/bev_raster"
          and topics["Logged path (where the car drove)"] == "/meteor_demo/logged_path", "display topics match the node and the bag")
    cfgp = yaml.safe_load(ML.rviz_config(rig="pandaset"))
    tp = {d["Name"]: d["Topic"]["Value"] for d in cfgp["Visualization Manager"]["Displays"]}
    check(tp.get("LiDAR (context)") == "/sensing/lidar/concatenated/pointcloud" and "Logged path (where the car drove)" not in tp,
          "PandaSet config: the point cloud, no logged path")
    wg = cfg["Window Geometry"]
    p2 = ML.parse_qt_window_state(wg["QMainWindow State"])
    check(wg["Width"] == 1920 and wg["Height"] == 1080 and [i["name"] for i in p2["areas"][0]["info"]["items"]]
          == ["Front camera", "All cameras"], "window geometry names the image docks after the displays")
    check(cfg["Visualization Manager"]["Views"]["Current"]["Near Clip Distance"] == 2.0, "near clip 2 m")
    check(cfg["Visualization Manager"]["Global Options"]["Fixed Frame"] == "map"
          and cfg["Visualization Manager"]["Views"]["Current"]["Target Frame"] == "base_link", "fixed frame map, view follows base_link")
    node_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "meteor_node.py")).read()
    bag_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "meteor_scene_to_bag.py")).read()
    for t in topics.values():
        src, who = (bag_src, "the bag") if t.startswith(("/meteor_demo/", "/sensing/")) else (node_src, "the node")
        check(f'"{t}"' in src, f"{who} publishes {t}")


def test_rigs():
    m, p = ML.RIGS["meteor"], ML.RIGS["pandaset"]
    check(set(m.slot_map.values()) == set(ML.METEOR_CAMERAS) and m.narrow_source is None, "TIER IV rig: all eight real cameras")
    check(set(p.slot_map.values()) == set(ML.METEOR_CAMERAS) - {"CAM_FRONT_NARROW", "CAM_BACK_NARROW"}
          and p.narrow_source == "CAM_FRONT", "PandaSet rig: six cameras + the virtual narrow crop")
    check(m.image_topic.format(slot="CAM_FRONT_WIDE") == "/sensing/camera/CAM_FRONT_WIDE/image_raw/compressed"
          and p.image_topic.format(slot="CAM_FRONT") == "/nuscenes/CAM_FRONT/image/compressed", "topics")
    for r in (m, p):
        check(r.front_slot in r.slots and all(c in ML.METEOR_CAMERAS for row in r.mosaic for c in row), f"{r.name}: front, mosaic")
    import importlib.util  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location("m2b", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                      "meteor_scene_to_bag.py"))
    m2b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m2b)
    lb = np.zeros((4, 400, 250), np.float32)
    lb[3, 0, 0], lb[1, 0, 0], lb[0, 0, 0] = 1, 1.5, 2.0       # x 79.8, y 49.8: an obstacle
    lb[3, 200, 125], lb[1, 200, 125] = 1, 0.1                  # ground only: dropped
    pts = m2b.raster_points(lb, 0.3)
    check(pts.shape == (1, 4) and close(pts[0], (79.8, 49.8, 1.5, 2.0), 1e-5), f"LiDAR raster cell centres {pts}")
    check(abs(m2b.scene_start_epoch("Pct6CqsV_2026-01-23T15-26-01+0900_142") - 1769149561.0) < 1e-6, "scene start from the name")
    q = m2b.mat_to_quat(ML.quat_to_mat(0.1, -0.2, 0.3, 0.9))
    check(close(ML.quat_to_mat(q[1], q[2], q[3], q[0]), ML.quat_to_mat(0.1, -0.2, 0.3, 0.9), 1e-9), "bag quaternion (w, x, y, z)")
    line = np.array([[2.0 * k, 0.5 * k, 0.1] for k in range(5)])                 # constant velocity: the spline is the line
    sm = m2b.interp_poses(line, 6)
    check(sm.shape == (25, 3) and (sm[::6] == line).all(), "interpolated poses: 6 per step, the frames exactly")
    check(close(sm[:, :2], np.stack([np.arange(25) / 3, np.arange(25) / 12], 1), 1e-9) and close(sm[:, 2], 0.1, 1e-12),
          "constant velocity stays on the line at even spacing")
    yw = np.array([[0, 0, 3.0], [1, 0, 3.1], [2, 0, -3.1], [3, 0, -3.0]])   # heading through +-pi
    sy = m2b.interp_poses(yw, 6)
    step = np.diff(np.unwrap(sy[:, 2]))
    check((sy[::6] == yw).all() and np.all(np.abs(step) < 0.04) and np.all(step > 0) and np.all(np.abs(sy[:, 2]) <= math.pi),
          "yaw interpolated the short way through +-pi")
    check(m2b.interp_poses(line, 1).shape == (5, 3) and m2b.interp_poses(line[:1], 6).shape == (1, 3), "sub 1, one pose")
    check(set(ML.LANE_AREAS) | set(ML.LANE_LINES) == set(range(1, 9)) and not set(ML.LANE_AREAS) & set(ML.LANE_LINES),
          "lane clouds: every class once")
    cfg30 = ML.rviz_config(frame_rate=30)
    check("Frame Rate: 30" in cfg30 and "Frame Rate: 15" in ML.rviz_config(frame_rate=15), "RViz frame rate")
    # the overlay box is cut by the 3D view's edge at about 100 characters of this font (a 103-character note lost its last
    # letter in the 2026-12-03 recording)
    for nt in ("TIER IV validation-day scene (not in training), 8 cameras at 5 Hz; ego pose interpolated to 30 Hz",
               "TIER IV training scene (model has seen it), 8 cameras at 5 Hz; ego pose interpolated to 30 Hz",
               "TIER IV scene (training or validation: unknown), 8 cameras at 5 Hz; ego pose interpolated to 30 Hz"):
        check(len(nt) <= 98 and nt.split(";")[0] in open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                        "run_meteor_demo.sh")).read(), f"scene note fits: {nt[:40]}")


def tiny_dae(n: int) -> str:
    """A MeshLab-style COLLADA grid of n x n quads (2 n^2 triangles) on z = 0, 1 m square, with texture coordinates."""
    xs = np.linspace(0.0, 1.0, n + 1)
    P = np.array([[x, y, 0.0] for y in xs for x in xs])
    U = P[:, :2].copy()
    tri = []
    for j in range(n):
        for i in range(n):
            a, b, c, d = j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1
            tri += [(a, b, d), (a, d, c)]
    p = " ".join(f"{v} {v}" for t in tri for v in t)
    f = lambda a: " ".join(f"{v:g}" for v in a.reshape(-1))  # noqa: E731
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><up_axis>Y_UP</up_axis></asset>
<library_images><image id="texture0" name="texture0"><init_from>lexus.jpg</init_from></image></library_images>
<library_geometries><geometry id="shape0-lib" name="shape0"><mesh>
<source id="shape0-lib-positions" name="position"><float_array id="shape0-lib-positions-array" count="{P.size}">{f(P)}</float_array>
<technique_common><accessor count="{len(P)}" source="#shape0-lib-positions-array" stride="3"><param name="X" type="float"/></accessor></technique_common></source>
<source id="shape0-lib-map" name="map"><float_array id="shape0-lib-map-array" count="{U.size}">{f(U)}</float_array>
<technique_common><accessor count="{len(U)}" source="#shape0-lib-map-array" stride="2"><param name="U" type="float"/></accessor></technique_common></source>
<vertices id="shape0-lib-vertices"><input semantic="POSITION" source="#shape0-lib-positions"/></vertices>
<triangles count="{len(tri)}" material="material0">
<input offset="0" semantic="VERTEX" source="#shape0-lib-vertices"/>
<input offset="1" semantic="TEXCOORD" source="#shape0-lib-map"/>
<p>{p}</p></triangles></mesh></geometry></library_geometries>
</COLLADA>
"""


def test_decimate():
    import re  # noqa: PLC0415
    src = tiny_dae(40)                                                # 3,200 triangles
    out, st = ML.decimate_dae(src, 1000)
    check(st["triangles_in"] == 3200 and 0 < st["triangles_out"] <= 1000, f"decimated to at most 1000 triangles: {st}")
    P = np.array(re.search(r'positions-array" count="(\d+)">([^<]*)<', out).group(2).split(), float).reshape(-1, 3)
    U = np.array(re.search(r'map-array" count="(\d+)">([^<]*)<', out).group(2).split(), float).reshape(-1, 2)
    idx = np.array(re.search(r"<p>([^<]*)</p>", out).group(1).split(), int).reshape(-1, 3, 2)
    check(int(re.search(r'positions-array" count="(\d+)"', out).group(1)) == P.size
          and int(re.search(r'<triangles count="(\d+)"', out).group(1)) == len(idx) == st["triangles_out"]
          and re.findall(r'accessor count="(\d+)"', out) == [str(len(P)), str(len(U))], "counts in the file match the arrays")
    check(idx[:, :, 0].max() < len(P) and idx[:, :, 1].max() < len(U) and P.min() >= -1e-9 and P.max() <= 1 + 1e-9
          and np.allclose(P[:, 2], 0), "indices in range, vertices inside the original")
    check(st["max_shift_m"] <= st["cell_m"] * math.sqrt(2) + 1e-9, "no vertex moves further than its cell")
    check(out.count("<init_from>lexus.jpg</init_from>") == 1 and "<up_axis>Y_UP</up_axis>" in out, "rest of the file unchanged")
    same, st2 = ML.decimate_dae(src, 10 ** 9)
    check(st2["triangles_out"] == 3200, "a generous limit keeps every triangle")
    try:
        ML.decimate_dae(src.replace("<p>", "<q>").replace("</p>", "</q>"), 1000)
        check(False, "triangles without <p> are refused")
    except ValueError:
        check(True, "triangles without <p> are refused")
    try:
        ML.decimate_dae(src.replace('semantic="TEXCOORD"', 'semantic="NORMAL"'), 1000)
        check(False, "a file of another layout is refused")
    except ValueError:
        check(True, "a file of another layout is refused")


def test_cv2():
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        print("  (cv2 missing: drawing checks skipped; run inside the Autoware container)")
        return
    r = ML.parse_response(fake_response())
    lane = np.zeros((800, 500), np.uint8)
    lane[300:400, 200:300] = 1
    ok, png = cv2.imencode(".png", lane)
    got = ML.decode_lane({"format": "png", "data": base64.b64encode(png.tobytes()).decode()})
    check(got.shape == (800, 500) and int(got[350, 250]) == 1 and int(got[0, 0]) == 0, "lane PNG decodes to 800x500 classes")
    check(ML.decode_lane(None) is None, "no lane -> None")
    img = np.full((540, 960, 3), 90, np.uint8)
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [1.6, 0.0, 1.7]
    K = ML.scale_K(K_FRONT, (1920, 1080), (960, 540))
    r2 = ML.parse_response(fake_response(detections=[{"label": "VEHICLE", "score": 0.9, "center": [15.0, 0.0],
                                                       "size": [4.4, 1.8], "yaw": 0.0, "stationary": False, "future": []}]))
    out = ML.annotate_front(img, K, T, r2, (960 / 768, 540 / 432))
    check(out.shape == img.shape and (out != img).any(), "front annotation draws")
    check(int(np.abs(out.astype(int) - img).sum()) > 1000 and (img == 90).all(), "drawing on a copy")
    m = ML.mosaic({c: np.full((432, 768, 3), 60, np.uint8) for c in ML.METEOR_CAMERAS[:6]}, r)
    check(m.shape == (432, 1152, 3), "mosaic 3 x 2 of 384x216")
    m8 = ML.mosaic({c: np.full((432, 768, 3), 60, np.uint8) for c in ML.METEOR_CAMERAS}, r, tile=(288, 162),
                   layout=ML.RIGS["meteor"].mosaic, titles=ML.MOSAIC_TITLE["meteor"])
    check(m8.shape == (324, 1152, 3), "mosaic 4 x 2 of 288x162 for the eight-camera rig")


def test_meteor2():
    """METEOR 2 (changh95/METEOR-2-p150): request extras, response normalisation, occupancy, ego inputs."""
    import io
    import meteor2_lib as M2
    req = ML.build_request({c: b"x" for c in ML.METEOR_CAMERAS}, {c: K_FRONT for c in ML.METEOR_CAMERAS},
                           {c: np.eye(4) for c in ML.METEOR_CAMERAS}, 5.0,
                           ego={"acc": 0.25, "ego_hist": np.arange(32) / 10.0, "route": np.zeros(13)})
    check(req["acc"] == 0.25 and len(req["ego_hist"]) == 32 and req["ego_hist"][31] == 3.1 and len(req["route"]) == 13,
          "METEOR 2 ego inputs in the request")
    check("acc" not in ML.build_request({c: b"x" for c in ML.METEOR_CAMERAS}, {c: K_FRONT for c in ML.METEOR_CAMERAS},
                                        {c: np.eye(4) for c in ML.METEOR_CAMERAS}, 5.0), "no ego inputs for METEOR 1")
    occ = np.zeros((16, 200, 200), np.uint8)
    occ[2, 100, 100] = 2          # a vehicle voxel at x = 40 - 100.5 * 0.4 = -0.2, y = -0.2, z = -1 + 2.5 * 0.4 = 0
    occ[0, 0, 0] = 5              # road: not shown
    buf = io.BytesIO()
    np.savez_compressed(buf, occupancy=occ)
    body = fake_response(detections=[{"label": "vehicle", "score": 0.9, "center": [10.0, 1.0], "size": [4.4, 1.8],
                                      "yaw": 0.1, "stationary": False, "future": [[11.0, 1.0]]},
                                     {"label": "pedestrian", "score": 0.5, "center": [5.0, -3.0], "size": [0.6, 0.6],
                                      "yaw": 0.0, "stationary": True, "future": []}])
    body.update(model="meteor-2-p150", form="gather", trajectory_6s=[[float(i), 0.0] for i in range(1, 13)],
                occupancy={"classes": {"format": "npz_compressed", "key": "occupancy",
                                       "data": base64.b64encode(buf.getvalue()).decode()}})
    body["plan"]["paths_6s"] = [[[float(i), 0.0] for i in range(1, 13)]] * 3
    r = ML.parse_response(body)
    check([o["label"] for o in r["detections"]] == ["VEHICLE", "VRU"], "METEOR 2 labels -> VEHICLE / VRU")
    check(len(r["trajectory_6s"]) == 12 and len(r["plan"]["paths_6s"]) == 3 and r["form"] == "gather", "6 s paths, form")
    o = ML.decode_occupancy(r["occupancy"])
    check(o.shape == (16, 200, 200) and int(o[2, 100, 100]) == 2, "occupancy decodes")
    xyz, cls = ML.occupancy_cells(o)
    check(len(cls) == 1 and np.allclose(xyz[0], [-0.2, -0.2, 0.0], atol=1e-5), "occupied voxel centre, road hidden")
    check(ML.parse_response(fake_response())["trajectory_6s"] == [] and ML.decode_occupancy(None) is None,
          "METEOR 1 bodies have no METEOR 2 extras")
    # ego inputs from the odometry stream == meteor2_lib on the per-frame poses (the CPU reference's inputs)
    dt = 0.2
    tt = np.arange(40) * dt
    pose = np.stack([np.cumsum(np.full(40, 2.0)) , 0.3 * np.sin(tt), 0.05 * tt], 1)
    v = 10.0 + np.sin(tt)
    eh = ML.EgoHistory(dt)
    for fi in range(40):                  # as the node: odometry arrives, then the camera set of the same stamp
        eh.add(100.0 + tt[fi], pose[fi, 0], pose[fi, 1], pose[fi, 2], v[fi])
        if fi in (3, 25, 39):
            got = eh.inputs(100.0 + tt[fi])
            want = M2.ego_hist(pose[: fi + 1], fi, dt)
            check(np.allclose(got["ego_hist"], want, atol=1e-5) and abs(got["ego_speed"] - v[fi]) < 1e-9
                  and abs(got["acc"] - M2.causal_acc(v, fi, dt)) < 1e-6, f"ego inputs from odometry, frame {fi}")


def main():
    for t in (test_geometry, test_intrinsics, test_projection, test_lane, test_request_response,
              test_window_state_and_config, test_rigs, test_decimate, test_cv2, test_meteor2):
        t()
    print(f"test_meteor_lib: {N} checks passed")


if __name__ == "__main__":
    main()
