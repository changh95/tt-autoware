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
    check(u[0] == (250 << 16 | 210 << 8 | 40) and u[1] == (235 << 16 | 50 << 8 | 50), "rgb packing 0x00RRGGBB")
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
    txt = ML.summary_text(r, seq="019", frame=3, round_trip_ms=181.0, profile="fast", dropped=0)
    check("1 vehicle  1 VRU" in txt and "red (0.47)" in txt and "mode 2 (p 0.50)" in txt and "device 118 ms" in txt
          and "in 3.0 s" in txt, "overlay text")
    r4 = ML.parse_response(fake_response(trajectory=[[1.0, 0.0]] * 4))
    check("in 2.0 s" in ML.summary_text(r4, seq="019", frame=1, round_trip_ms=1.0, profile="fast", dropped=0),
          "overlay horizon follows the number of points and dt")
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
    check(names == ["PandaSetLidar", "MeteorLaneRoad", "MeteorLaneMarkings", "MeteorEgo", "MeteorPlanModes", "MeteorBoxFill", "MeteorObjects",
                    "MeteorEgoTrajectory", "MeteorText", "FrontCamera", "Cameras"], f"display list {names}")
    topics = {d["Name"]: d["Topic"]["Value"] for d in cfg["Visualization Manager"]["Displays"]}
    check(topics["MeteorObjects"] == "/perception/object_recognition/meteor/objects"
          and topics["MeteorEgoTrajectory"] == "/planning/meteor/trajectory"
          and topics["PandaSetLidar"] == "/sensing/lidar/concatenated/pointcloud", "display topics match the node")
    wg = cfg["Window Geometry"]
    p2 = ML.parse_qt_window_state(wg["QMainWindow State"])
    check(wg["Width"] == 1920 and wg["Height"] == 1080 and [i["name"] for i in p2["areas"][0]["info"]["items"]]
          == ["FrontCamera", "Cameras"], "window geometry names the image docks after the displays")
    check(cfg["Visualization Manager"]["Global Options"]["Fixed Frame"] == "map"
          and cfg["Visualization Manager"]["Views"]["Current"]["Target Frame"] == "base_link", "fixed frame map, view follows base_link")
    node_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "meteor_node.py")).read()
    for t in topics.values():
        if t.startswith("/meteor") or "meteor" in t:
            check(f'"{t}"' in node_src, f"node publishes {t}")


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


def main():
    for t in (test_geometry, test_intrinsics, test_projection, test_lane, test_request_response,
              test_window_state_and_config, test_cv2):
        t()
    print(f"test_meteor_lib: {N} checks passed")


if __name__ == "__main__":
    main()
