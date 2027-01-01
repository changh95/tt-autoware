#!/usr/bin/env python3
"""test_ces_demo.py - Chip-free, Docker-free, stdlib-compatible unit tests for the QuietBox2 CES Demo.

Runs cleanly on the bare QuietBox2 host (Python 3.12 stdlib + PyYAML, no numpy/cv2/ROS/Docker/chip needed)
and exercises optional numpy/cv2 paths automatically when run inside the Autoware container.

Usage:
  python3 -B ces-demo/demo-1/tests/test_ces_demo.py
  python3 -m unittest discover -s ces-demo/demo-1/tests -v
"""
from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

CES_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = CES_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ces_config as CC  # noqa: E402
import ces_replay_node as RN  # noqa: E402
import ces_rviz_lib as RL  # noqa: E402


class TestCesConfig(unittest.TestCase):
    def test_default_config_valid(self) -> None:
        cfg = CC.load_config()
        self.assertEqual(cfg.validate(), [])
        self.assertEqual(cfg.platform["name"], "tt-quietbox")
        self.assertEqual(cfg.platform["board"], "p300c")
        self.assertEqual(cfg.platform["chip_count"], 4)
        self.assertEqual(cfg.platform["expect_kmd"], "2.9.0")
        self.assertEqual(cfg.platform["expect_fw"], "19.14.0.0")
        self.assertEqual(cfg.host["network"], "ttaw")
        self.assertEqual(cfg.display["default_size"], "2560x1440")
        self.assertEqual(cfg.dataset["default_scenes"], ["ba826f49", "d96782f8"])
        self.assertEqual(len(cfg.dataset["validated_scenes"]), 12)

        vp = cfg.resolve_model("vision-pilot")
        ae = cfg.resolve_model("auto-e2e")
        self.assertEqual(vp.revision_short, "2c4e3c3")
        self.assertEqual(ae.revision_short, "b272532")
        self.assertEqual(vp.chip, 0)
        self.assertEqual(vp.failover_chip, 2)
        self.assertEqual(vp.port, 20000)
        self.assertEqual(ae.chip, 1)
        self.assertEqual(ae.failover_chip, 3)
        self.assertEqual(ae.port, 20001)
        self.assertEqual(cfg.lock_for(vp.chip), "/tmp/ttaw-ces-chip0.lock")
        self.assertEqual(cfg.lock_for(ae.chip), "/tmp/ttaw-ces-chip1.lock")
        # Alias resolution
        self.assertEqual(cfg.resolve_model("vp").key, "vision-pilot")
        self.assertEqual(cfg.resolve_model("ae").key, "auto-e2e")

    def test_env_overrides_and_collision_detection(self) -> None:
        cfg_ok = CC.load_config(environ={"CES_AUTO_E2E_CHIP": "3", "CES_AUTO_E2E_DISPATCH": "worker", "CES_EXPECT_KMD": ""})
        self.assertEqual(cfg_ok.validate(), [])
        self.assertEqual(cfg_ok.models["auto-e2e"].chip, 3)
        self.assertEqual(cfg_ok.models["auto-e2e"].failover_chip, 1)
        self.assertEqual(cfg_ok.models["auto-e2e"].dispatch, "worker")
        self.assertEqual(cfg_ok.platform["expect_kmd"], "")

        cfg_bad = CC.load_config(environ={"CES_AUTO_E2E_CHIP": "0", "CES_AUTO_E2E_PORT": "20000"})
        probs = cfg_bad.validate()
        self.assertTrue(any("chip collision" in p for p in probs), probs)
        self.assertTrue(any("port collision" in p for p in probs), probs)

    def test_config_cli(self) -> None:
        r_chk = subprocess.run([sys.executable, "-B", str(SCRIPTS_DIR / "ces_config.py"), "check"],
                               capture_output=True, text=True, check=False)
        self.assertEqual(r_chk.returncode, 0, r_chk.stderr)
        self.assertIn("OK:", r_chk.stdout)

        r_json = subprocess.run([sys.executable, "-B", str(SCRIPTS_DIR / "ces_config.py"), "show", "--json"],
                                capture_output=True, text=True, check=False)
        self.assertEqual(r_json.returncode, 0, r_json.stderr)
        parsed = json.loads(r_json.stdout)
        self.assertIn("vision-pilot", parsed["models"])
        self.assertIn("auto-e2e", parsed["models"])


class TestSplitScreenRvizLayout(unittest.TestCase):
    def test_split_geometry_2560x1440_and_1920x1080(self) -> None:
        for w, h in ((2560, 1440), (1920, 1080), (1921, 1080)):
            geo = RL.split_screen_geometry(w, h)
            left, right = geo["left"], geo["right"]
            self.assertEqual(left["x"], 0)
            self.assertEqual(left["y"], 0)
            self.assertEqual(right["x"], left["width"])
            self.assertEqual(right["y"], 0)
            self.assertEqual(left["width"] + right["width"], w)
            self.assertEqual(left["height"], h)
            self.assertEqual(right["height"], h)
            self.assertGreater(left["dock_h"], 100)
            self.assertGreater(left["central_h"], 200)

    def test_rviz_yaml_and_qt_state_roundtrip(self) -> None:
        for w, h in ((2560, 1440), (1920, 1080)):
            vp_txt = RL.generate_vision_pilot_rviz(w, h, frame_rate=30)
            ae_txt = RL.generate_auto_e2e_rviz(w, h, frame_rate=30)
            vp_doc = yaml.safe_load(vp_txt)
            ae_doc = yaml.safe_load(ae_txt)

            # Window tiling
            self.assertEqual(vp_doc["Window Geometry"]["X"], 0)
            self.assertEqual(vp_doc["Window Geometry"]["Width"], w // 2)
            self.assertEqual(ae_doc["Window Geometry"]["X"], w // 2)
            self.assertEqual(ae_doc["Window Geometry"]["Width"], w - w // 2)
            self.assertEqual(vp_doc["Window Geometry"]["Height"], h)
            self.assertEqual(ae_doc["Window Geometry"]["Height"], h)

            # Global & view sync
            for doc in (vp_doc, ae_doc):
                vm = doc["Visualization Manager"]
                self.assertEqual(vm["Global Options"]["Fixed Frame"], "map")
                self.assertEqual(vm["Global Options"]["Frame Rate"], 30)
                cur = vm["Views"]["Current"]
                self.assertEqual(cur["Target Frame"], "base_link")
                self.assertAlmostEqual(cur["Near Clip Distance"], 2.0)

            # Qt QMainWindow State binary hex round-trip
            vp_qt = RL.parse_qt_window_state(vp_doc["Window Geometry"]["QMainWindow State"])
            ae_qt = RL.parse_qt_window_state(ae_doc["Window Geometry"]["QMainWindow State"])
            self.assertEqual(vp_qt["rest_bytes"], 0)
            self.assertEqual(ae_qt["rest_bytes"], 0)

            # Unified single-window RViz2 (3 docks: Right AE, Top VP, Full-Width Bottom Comparison)
            uni_doc = yaml.safe_load(RL.generate_unified_rviz(w, h, frame_rate=30))
            uni_qt = RL.parse_qt_window_state(uni_doc["Window Geometry"]["QMainWindow State"])
            self.assertEqual(uni_qt["rest_bytes"], 0)
            self.assertEqual([a["area"] for a in uni_qt["areas"]], [1, 2, 3])
            self.assertEqual(uni_qt["corners"], [4, 2, 8, 8])
            cmp_res = RL.compare_paths_lateral(
                [(0.0, 0.0), (35.0, 0.0)],
                [(0.0, 0.5), (35.0, 0.5)],
                [(0.0, 0.1), (35.0, 0.1)],
            )
            self.assertAlmostEqual(cmp_res["vp_vs_gt_m"], 0.1, places=5)
            self.assertAlmostEqual(cmp_res["ae_vs_gt_m"], 0.4, places=5)
            self.assertAlmostEqual(cmp_res["vp_vs_ae_m"], 0.5, places=5)
            self.assertEqual(vp_qt["areas"][0]["area"], 3)  # bottom dock
            self.assertEqual(ae_qt["areas"][0]["area"], 3)
            self.assertEqual([it["name"] for it in vp_qt["areas"][0]["info"]["items"]],
                             ["VisionPilot Front Camera"])
            self.assertEqual([it["name"] for it in ae_qt["areas"][0]["info"]["items"]],
                             ["AutoE2E Front View", "AutoE2E 6-Camera Mosaic"])

            # Required ROS 2 topics present
            vp_topics = {d["Topic"]["Value"] for d in vp_doc["Visualization Manager"]["Displays"] if "Topic" in d}
            ae_topics = {d["Topic"]["Value"] for d in ae_doc["Visualization Manager"]["Displays"] if "Topic" in d}
            self.assertTrue({"/ces/ego_marker", "/ces/logged_path", "/ces/vp/path_markers",
                             "/ces/vp/cipo_markers", "/ces/vp/debug/front_image",
                             "/ces/vp/overlay_title", "/ces/vp/overlay"}.issubset(vp_topics))
            self.assertTrue({"/ces/ego_marker", "/ces/logged_path", "/ces/ae/plan_markers",
                             "/ces/ae/map_cloud", "/ces/ae/route_cloud",
                             "/ces/ae/debug/front_image", "/ces/ae/debug/cameras",
                             "/ces/ae/overlay_title", "/ces/ae/overlay"}.issubset(ae_topics))

    def test_write_split_rviz_configs_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run([sys.executable, "-B", str(SCRIPTS_DIR / "ces_rviz_lib.py"),
                                "--make-rviz-configs", td, "--size", "2560x1440", "--frame-rate", "30"],
                               capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(td) / "vision_pilot.rviz").is_file())
            self.assertTrue((Path(td) / "auto_e2e.rviz").is_file())


class TestVisionPilotAdaptersAndFusion(unittest.TestCase):
    def test_center_crop_homography(self) -> None:
        H = RL.center_crop_homography(1920, 1080, 54.0, 50.0)
        self.assertEqual(len(H), 9)
        self.assertAlmostEqual(H[8], 1.0)
        self.assertGreater(H[0], 0.5)
        self.assertLess(H[2], 0.0)  # shifted left to center crop

    def test_request_and_response_contracts(self) -> None:
        req_s = RL.build_visionpilot_request(b"\xff\xd8FAKE", stream_id="ba826f49_L1", reset=True,
                                             homography=RL.center_crop_homography(1920, 1080))
        self.assertEqual(len(req_s["images"]), 1)
        self.assertEqual(req_s["images"][0]["camera"], "front")
        self.assertEqual(base64.b64decode(req_s["images"][0]["data"]), b"\xff\xd8FAKE")
        self.assertEqual(req_s["stream"], {"id": "ba826f49_L1", "reset": True})
        self.assertEqual(len(req_s["homography"]), 9)
        self.assertAlmostEqual(req_s["params"]["conf_threshold"], 0.6)

        req_p = RL.build_visionpilot_request(b"CURR", prev_image_bytes=b"PREV")
        self.assertEqual([im["camera"] for im in req_p["images"]], ["prev", "curr"])
        self.assertNotIn("stream", req_p)

        with self.assertRaises(ValueError):
            RL.build_visionpilot_request(b"X", homography=[1.0, 2.0])

        # Frame 0 stream response (autodrive.ready == False)
        resp0_raw = {
            "model": "vision_pilot-p150",
            "frame_id": "front",
            "meta": {"mode": "stream", "geometry": {"input_hw": [1080, 1920], "crop_top": 120, "scale_x": 1.875, "scale_y": 1.875}},
            "timing_ms": {"device": 5.89, "total": 8.96},
            "autosteer": {"xp": [0.5] * 64, "h_vector": [-0.3] * 30 + [4.0] * 34},
            "autospeed": {"num_detections": 1, "detections": [
                {"class_id": 1, "score": 0.69, "box_xyxy": [460, 270, 560, 380],
                 "box_xyxy_input": [862.5, 626.25, 1050.0, 832.5], "class_prob": [0.0, 0.82, 0.05, 0.01]}
            ]},
            "autodrive": {"ready": False, "dist_normalized": None, "distance_m": None,
                          "curvature_raw": None, "curvature_per_m": None, "flag_logit": None, "flag_prob": None},
        }
        p0 = RL.parse_visionpilot_response(resp0_raw)
        self.assertFalse(p0["autodrive"]["ready"])
        self.assertIsNone(p0["autodrive"]["distance_m"])
        self.assertEqual(p0["autospeed"]["num_detections"], 1)

        # Steady-state frame response
        resp1_raw = dict(resp0_raw)
        resp1_raw["autodrive"] = {
            "ready": True, "dist_normalized": 0.85, "distance_m": 22.5,
            "curvature_raw": -0.01, "curvature_per_m": -0.0021, "flag_logit": 3.5, "flag_prob": 0.97,
        }
        p1 = RL.parse_visionpilot_response(resp1_raw)
        self.assertTrue(p1["autodrive"]["ready"])
        self.assertAlmostEqual(p1["autodrive"]["distance_m"], 22.5)

    def test_ground_projection_ransac_and_cipo_selection(self) -> None:
        K = RN.SYNTHETIC_VP_K
        T = RN.SYNTHETIC_VP_T_BASE_CAM
        # Project known road curve y = 0.005*x^2 - 0.02*x + 0.15 into pixels and invert back
        true_a, true_b, true_c = 0.005, -0.02, 0.15
        pts_3d = [(float(x), true_a * x * x + true_b * x + true_c, 0.0) for x in range(8, 56, 2)]
        uvs, mask = RL.project_points_pinhole(K, T, pts_3d)
        self.assertTrue(all(mask))
        recovered = [RL.pixel_to_ground(u, v, K, T, ground_z=0.0) for u, v in uvs]
        self.assertTrue(all(p is not None for p in recovered))
        for (tx, ty, _), (rx, ry) in zip(pts_3d, recovered):
            self.assertAlmostEqual(tx, rx, places=5)
            self.assertAlmostEqual(ty, ry, places=5)

        # Inject 3 gross outliers (> 3 m off curve) and verify RANSAC recovers the true quadratic cleanly
        noisy = list(recovered) + [(20.0, 6.5), (30.0, -4.8), (40.0, -3.5)]
        fit = RL.fit_ransac_quadratic(noisy, inlier_thresh_m=0.20, iterations=80, min_inliers=12, seed=42)
        self.assertTrue(fit["valid"])
        self.assertEqual(fit["inliers"], len(recovered))
        self.assertAlmostEqual(fit["a"], true_a, places=4)
        self.assertAlmostEqual(fit["b"], true_b, places=4)
        self.assertAlmostEqual(fit["c"], true_c, places=4)

        # CIPO selection: L2 at 15 m vs L1 at 30 m -> must flag cut_in=True and pick L2 as primary!
        uv_l1, _ = RL.project_points_pinhole(K, T, [(30.0, 0.0, 0.0)])
        uv_l2, _ = RL.project_points_pinhole(K, T, [(15.0, 1.8, 0.0)])
        dets = [
            {"class_id": 1, "score": 0.70, "box_xyxy": [0, 0, 10, 10],
             "box_xyxy_input": [uv_l1[0][0] - 40, uv_l1[0][1] - 80, uv_l1[0][0] + 40, uv_l1[0][1]]},
            {"class_id": 2, "score": 0.68, "box_xyxy": [0, 0, 10, 10],
             "box_xyxy_input": [uv_l2[0][0] - 50, uv_l2[0][1] - 90, uv_l2[0][0] + 50, uv_l2[0][1]]},
            {"class_id": 3, "score": 0.62, "box_xyxy": [0, 0, 10, 10],
             "box_xyxy_input": [100, 500, 200, 620]},
        ]
        cipo = RL.select_cipo(dets, K, T)
        self.assertTrue(cipo["cut_in"])
        self.assertEqual(cipo["primary"]["class_id"], 2)
        self.assertAlmostEqual(cipo["best_l1"]["distance_m"], 30.0, places=2)
        self.assertAlmostEqual(cipo["best_l2"]["distance_m"], math.hypot(15.0, 1.8), places=2)
        self.assertEqual(cipo["counts"], {"l1": 1, "l2": 1, "l3": 1})

        # Smoother & HUD text
        sm = RL.VisionPilotSmoother()
        ad = {"ready": True, "distance_m": 15.5, "curvature_per_m": 0.01, "flag_prob": 0.92}
        fused = sm.update(fit, cipo, ad)
        self.assertTrue(fused["cipo_confirmed"])
        self.assertTrue(fused["cut_in"])
        self.assertGreater(abs(RL.curvature_to_steering_wheel_deg(0.01)), 10.0)
        hud = RL.vp_summary_text({"timing_ms": {"device": 5.89, "total": 8.96}, "autodrive": ad},
                                 fused, cipo, fit, scene="ba826f49", frame=12, rtt_ms=10.2)
        self.assertIn("111.6 FPS", hud)
        self.assertIn("[CUT-IN]", hud)


class TestAutoE2EAdaptersAndVisualization(unittest.TestCase):
    def test_stdlib_npy_npz_roundtrip(self) -> None:
        arr = [float(i) * 0.25 - 3.0 for i in range(256)]
        raw_npy = RL.encode_npy_f32(arr, (256,))
        shape, vals = RL.decode_npy_f32(raw_npy)
        self.assertEqual(shape, (256,))
        self.assertEqual(len(vals), 256)
        self.assertAlmostEqual(vals[0], -3.0, places=5)
        self.assertAlmostEqual(vals[-1], 255 * 0.25 - 3.0, places=5)

        npz_raw = RL.encode_npz_f32({"egomotion_history": (arr, (256,)), "small": ([1.0, 2.0, 3.0, 4.0], (2, 2))})
        decoded = RL.decode_npz_f32(npz_raw)
        self.assertEqual(decoded["egomotion_history"][0], (256,))
        self.assertEqual(decoded["small"][0], (2, 2))
        self.assertEqual(decoded["small"][1], [1.0, 2.0, 3.0, 4.0])

    def test_autoe2e_request_and_response(self) -> None:
        imgs = {c: b"\xff\xd8CAM_" + c.encode() for c in RL.AE_CAMERAS}
        ego = [1.0] * 256  # last accel is 1.0 -> builder must zero index 63*4 + 1 = 253
        mc = [[[0.0] * 4 for _ in range(3)] for _ in range(14)]
        rm = [[[0.0] * 4 for _ in range(3)] for _ in range(2)]
        pose = RN.pose_to_T(10.0, 2.0, 0.3, z=2.05)
        req = RL.build_autoe2e_request(
            imgs, {"preset": "synthetic_rig"}, stream_id="d96782f8_L1", reset=True,
            T_world_from_ego=pose, egomotion_history=ego, map_context=mc, route_mask=rm,
        )
        self.assertEqual([im["camera"] for im in req["images"]], list(RL.AE_CAMERAS))
        self.assertEqual(req["stream"]["id"], "d96782f8_L1")
        self.assertTrue(req["stream"]["reset"])
        self.assertEqual(req["inputs"]["format"], "npz")
        dec = RL.decode_npz_f32(base64.b64decode(req["inputs"]["data"]))
        self.assertEqual(dec["egomotion_history"][0], (256,))
        self.assertEqual(dec["egomotion_history"][1][253], 0.0)  # KITScenes policy zeroed last accel!
        self.assertEqual(dec["map_context"][0], (14, 3, 4))
        self.assertEqual(dec["route_mask"][0], (2, 3, 4))

        # Missing camera rejected
        bad_imgs = {k: v for k, v in imgs.items() if k != "rear"}
        with self.assertRaises(ValueError):
            RL.build_autoe2e_request(bad_imgs, {"preset": "synthetic_rig"}, stream_id="x", reset=True,
                                     T_world_from_ego=pose, egomotion_history=ego)

        # Response parsing + 0-5s solid / 5-6.4s faint split + ADE/FDE
        traj = [[0.8 * (i + 1), 0.01 * (i + 1), 0.01, 8.0, 0.0, 0.002] for i in range(64)]
        body = {
            "model": "auto_e2e-p150", "frame_id": "ego", "num_poses": 64,
            "columns": list(RL.AE_COLUMNS), "trajectory": traj,
            "meta": {"history_steps": 7, "stream_id": "d96782f8_L1", "reset": False,
                     "map_valid": True, "route_valid": True, "dt_s": 0.1},
            "timing_ms": {"device": 470.2, "total": 489.8},
        }
        parsed = RL.parse_autoe2e_response(body)
        self.assertEqual(len(parsed["trajectory"]), 64)
        self.assertEqual(parsed["meta"]["history_steps"], 7)

        solid, faint = RL.split_autoe2e_trajectory(parsed["trajectory"], solid_horizon_s=5.0, dt_s=0.1)
        self.assertEqual(len(solid), 51)   # origin + 50 steps (0..5.0s)
        self.assertEqual(len(faint), 15)   # join point + 14 steps (5.0..6.4s)
        self.assertEqual(solid[-1], faint[0])

        # ADE/FDE with uniform +1.0 m lateral offset
        gt_xy = [(r[0], r[1] + 1.0) for r in traj[:50]]
        metrics = RL.trajectory_ade_fde([(r[0], r[1]) for r in traj], gt_xy)
        for h in ("1s", "3s", "5s"):
            self.assertAlmostEqual(metrics[h]["ade_m"], 1.0, places=5)
            self.assertAlmostEqual(metrics[h]["fde_m"], 1.0, places=5)

        hud = RL.ae_summary_text(parsed, scene="d96782f8", step=20, rtt_ms=495.0, metrics=metrics)
        self.assertIn("2.04 Hz", hud)
        self.assertIn("history 7/7", hud)
        self.assertIn("ADE 1.00 m", hud)

    def test_lanelet2_map_and_route_clouds(self) -> None:
        # Small test raster (full 450x300 takes <5ms in numpy; use compact 10x10 for pure-Python speed)
        mc = [[[0.0] * 10 for _ in range(10)] for _ in range(14)]
        rm = [[[0.0] * 10 for _ in range(10)] for _ in range(2)]
        mc[3][2][4] = 0.9  # solid lane boundary
        rm[0][2][4] = 0.8  # route corridor
        map_pts = RL.raster_to_map_cloud(mc, stride=1, z=-0.06)
        route_pts = RL.route_mask_to_cloud(rm, stride=1, z=-0.02)
        self.assertEqual(len(map_pts), 1)
        self.assertEqual(len(route_pts), 1)
        self.assertAlmostEqual(map_pts[0][0], (RL.AE_EGO_ROW - 2) * RL.AE_RASTER_RES_M, places=4)
        self.assertAlmostEqual(map_pts[0][1], (RL.AE_EGO_COL - 4) * RL.AE_RASTER_RES_M, places=4)
        raw_cloud = RL.pack_pcl_xyzrgb(map_pts)
        self.assertEqual(len(raw_cloud), 16)


class TestGeometryMeshAndReplayHelpers(unittest.TestCase):
    def test_rotations_and_spline(self) -> None:
        for yaw in (-2.9, -0.5, 0.0, 1.2, 3.05):
            q = RL.yaw_quat(yaw)
            R = RL.quat_to_mat(*q)
            q2 = RL.mat_to_quat(R)
            R2 = RL.quat_to_mat(*q2)
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(R[i][j], R2[i][j], places=6)
        # Yaw wrap across +/- pi in cubic interpolation
        poses = [(0.0, 0.0, 3.0), (1.0, 0.0, -3.0), (2.0, 0.0, -2.8)]
        sm = RL.interp_poses_cubic(poses, sub=3)
        self.assertEqual(len(sm), 7)
        self.assertEqual(sm[0], poses[0])
        self.assertEqual(sm[3], poses[1])
        self.assertEqual(sm[6], poses[2])
        self.assertGreater(abs(sm[1][2]), 2.9)  # stays near +/-pi, never swings through 0!

        tris = RL.ribbon_triangles([(0.0, 0.0), (5.0, 0.0), (10.0, 1.0)], 2.0, 0.1)
        self.assertGreater(len(tris), 0)
        self.assertEqual(len(tris) % 6, 0)

    def test_decimate_dae(self) -> None:
        # Minimal valid single-mesh COLLADA cube (12 triangles -> decimated cleanly)
        dae = """<?xml version="1.0" encoding="utf-8"?>
<COLLADA><library_geometries><geometry id="m"><mesh>
  <source id="pos"><float_array id="pos-array" count="24">0 0 0 1 0 0 1 1 0 0 1 0 0 0 1 1 0 1 1 1 1 0 1 1</float_array>
  <technique_common><accessor source="#pos-array" count="8" stride="3"/></technique_common></source>
  <source id="uv"><float_array id="uv-array" count="8">0 0 1 0 1 1 0 1</float_array>
  <technique_common><accessor source="#uv-array" count="4" stride="2"/></technique_common></source>
  <vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
  <triangles count="12">
    <input offset="0" semantic="VERTEX" source="#verts"/>
    <input offset="1" semantic="TEXCOORD" source="#uv"/>
    <p>0 0 1 1 2 2 0 0 2 2 3 3 4 0 5 1 6 2 4 0 6 2 7 3 0 0 1 1 5 2 0 0 5 2 4 3 2 0 3 1 7 2 2 0 7 2 6 3 1 0 2 1 6 2 1 0 6 2 5 3 3 0 0 1 4 2 3 0 4 2 7 3</p>
  </triangles>
</mesh></geometry></library_geometries></COLLADA>"""
        out, st = RL.decimate_dae(dae, max_triangles=12)
        self.assertEqual(st["triangles_in"], 12)
        self.assertGreater(st["triangles_out"], 0)
        self.assertLessEqual(st["triangles_out"], 12)
        self.assertIn(f'count="{st["triangles_out"]}"', out)

    def test_synthetic_scene_and_kitscenes_loader(self) -> None:
        sc = RN.generate_synthetic_scene("ba826f49", num_frames=80)
        self.assertEqual(len(sc["frames"]), 80)
        eh = RN.build_egomotion_history(sc["poses_xyy"], sc["speeds"], 70)
        self.assertEqual(len(eh), 256)
        self.assertEqual(eh[253], 0.0)  # last accel zeroed
        fut = RN.compute_logged_future_base(sc["poses_xyy"], 10, horizon_steps=50)
        self.assertEqual(len(fut), 50)
        self.assertGreater(fut[-1][0], 20.0)

        # Disk loader on minimal frames.json
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "ba826f49"
            sd.mkdir()
            (sd / "front_0000.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (sd / "frames.json").write_text(json.dumps({
                "scene": "ba826f49",
                "virtual": {"hfov_deg": 54.0, "K": RN.SYNTHETIC_VP_K, "T_base_camera": RN.SYNTHETIC_VP_T_BASE_CAM},
                "frames": [{"index": 0, "t_ns": 1700000000000000000, "file": "front_0000.jpg",
                            "speed_mps": 10.5, "T_world_base": RN.pose_to_T(1.0, 2.0, 0.1)}],
            }), encoding="utf-8")
            loaded = RN.load_kitscenes_scene(Path(td), "ba826f49")
            self.assertFalse(loaded["synthetic"])
            self.assertEqual(len(loaded["frames"]), 1)
            self.assertAlmostEqual(loaded["frames"][0]["speed_mps"], 10.5)
            self.assertTrue(loaded["frames"][0]["front_path"].endswith("front_0000.jpg"))


class TestCliDryRunAndBashSyntax(unittest.TestCase):
    def test_bash_syntax(self) -> None:
        for sh in (SCRIPTS_DIR / "ces_serve.sh", SCRIPTS_DIR / "run_ces_demo.sh"):
            r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, f"{sh}: {r.stderr}")

    def test_ces_serve_dry_run(self) -> None:
        serve = str(SCRIPTS_DIR / "ces_serve.sh")
        for args in (
            ["preflight", "all", "--dry-run"],
            ["start", "all", "--dry-run"],
            ["status", "all", "--dry-run"],
            ["health", "all", "--dry-run"],
            ["smoke", "all", "--dry-run"],
            ["stop", "all", "--dry-run"],
        ):
            r = subprocess.run(["bash", serve, *args], capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, f"{args}: {r.stderr}")

        r_all = subprocess.run(["bash", serve, "start", "all", "--dry-run"],
                               capture_output=True, text=True, check=False)
        self.assertEqual(r_all.returncode, 0, r_all.stderr)
        vp_part, _, ae_part = r_all.stdout.partition("=== DRY-RUN start auto-e2e ===")
        self.assertIn("VP_NETWORK=all", vp_part)
        self.assertNotIn("VP_NETWORK=", ae_part)
        self.assertIn("AUTOE2E_NUM_CQS=2", ae_part)

        # Verify multi-chip overrides in --dry-run output
        r_ov = subprocess.run(
            ["bash", serve, "start", "auto-e2e", "--chip", "3", "--port", "20011",
             "--dispatch", "worker", "--num-cqs", "1", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_ov.returncode, 0, r_ov.stderr)
        self.assertIn("/dev/tenstorrent/3", r_ov.stdout)
        self.assertIn("127.0.0.1:20011", r_ov.stdout)
        self.assertIn("AUTOE2E_DISPATCH=worker", r_ov.stdout)
        self.assertIn("AUTOE2E_NUM_CQS=1", r_ov.stdout)
        self.assertIn("/tmp/ttaw-ces-chip3.lock", r_ov.stdout)

    def test_run_ces_demo_dry_run(self) -> None:
        launcher = str(SCRIPTS_DIR / "run_ces_demo.sh")
        r1 = subprocess.run(["bash", launcher, "--x11", "--loop", "--size", "2560x1440", "--dry-run"],
                            capture_output=True, text=True, check=False)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertIn("LEFT=1280x1440 @ 0,0", r1.stdout)
        self.assertIn("RIGHT=1280x1440 @ 1280,0", r1.stdout)
        self.assertIn("http://tt-ces-vision-pilot:20000", r1.stdout)
        self.assertIn("http://tt-ces-auto-e2e:20001", r1.stdout)

        r2 = subprocess.run(["bash", launcher, "--record", "--size", "1920x1080",
                             "--scenes", "ba826f49 d96782f8", "--dry-run"],
                            capture_output=True, text=True, check=False)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("LEFT=960x1080 @ 0,0", r2.stdout)
        self.assertIn("RIGHT=960x1080 @ 960,0", r2.stdout)

        # Mutually exclusive flags must fail cleanly
        r_bad1 = subprocess.run(["bash", launcher, "--x11", "--record", "--dry-run"],
                                capture_output=True, text=True, check=False)
        self.assertNotEqual(r_bad1.returncode, 0)
        r_bad2 = subprocess.run(["bash", launcher, "--record", "--loop", "--dry-run"],
                                capture_output=True, text=True, check=False)
        self.assertNotEqual(r_bad2.returncode, 0)

    def test_replay_node_dry_run(self) -> None:
        r = subprocess.run([sys.executable, "-B", str(SCRIPTS_DIR / "ces_replay_node.py"),
                            "--dry-run", "--synthetic", "--scenes", "ba826f49", "d96782f8", "--loop"],
                           capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        info = json.loads(r.stdout)
        self.assertEqual(info["scenes"], ["ba826f49", "d96782f8"])
        self.assertTrue(info["synthetic"])
        self.assertTrue(info["loop"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
