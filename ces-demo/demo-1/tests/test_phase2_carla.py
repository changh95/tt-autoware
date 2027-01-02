#!/usr/bin/env python3
"""test_phase2_carla.py - Chip-free, CARLA-server-free unit tests for Phase 2 (CARLA 1.0 Closed-Loop + OpenDRIVE).

Covers:
  1. CARLA LH <-> Autoware/KITScenes FLU pose, point, intrinsics, and 6-camera extrinsics conversions
  2. OpenDRIVE 1.4 geometry primitives (<line>, <arc>, <spiral>, <poly3>, <paramPoly3>, <laneOffset>, <roadMark>)
     and `OpenDriveRasterizer.from_carla_map()` (both `to_opendrive()` and `get_topology()` fallback)
  3. Real `Town04_Opt.xodr` parsing & rasterization (`[14, 450, 300]`, `[2, 450, 300]`, latency < 20 ms,
     non-zero road/lane/divider/route channels, `ch 10 == 1.0`, and optional `carla.Map` cross-validation)
  4. `ClosedLoopController` for `visionpilot` (lane centering, curvature sign, CIPO ACC braking/stop),
     `autoe2e` (SE(2) Pure-Pursuit, speed tracking, corridor clamp), `autopilot`, and auto-recovery
  5. `bash -n run_ces_phase2.sh`, `run_ces_phase2.sh --dry-run`, and `carla_closed_loop_player.py --dry-run`

Usage:
  ~/ttaw-phase0/venv/carla10/bin/python -B ces-demo/demo-1/tests/test_phase2_carla.py
  python3 -B ces-demo/demo-1/tests/test_phase2_carla.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

CES_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = CES_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import carla_closed_loop_player as CLP  # noqa: E402
import carla_xodr_rasterizer as XODR  # noqa: E402
import ces_replay_node as RN  # noqa: E402
import ces_rviz_lib as RL  # noqa: E402

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

try:
    import carla  # type: ignore
except ImportError:  # pragma: no cover
    carla = None

TOWN04_XODR = (
    Path.home() / "experiments/carla-1.0/server/CarlaUnreal/Packs/AdditionalMaps/Content/Maps/OpenDrive/Town04_Opt.xodr"
)


class TestCarlaCoordinateAndCameraConventions(unittest.TestCase):
    def test_pose_and_point_conversions_roundtrip(self) -> None:
        # CARLA +Y is RIGHT -> FLU -Y is RIGHT; CARLA +yaw turns RIGHT -> FLU -yaw turns RIGHT
        xf, yf, zf, yaw_f, pitch_f, roll_f = XODR.carla_pose_to_flu(10.0, 20.0, 1.5, 90.0, 5.0, -3.0)
        self.assertAlmostEqual(xf, 10.0, places=6)
        self.assertAlmostEqual(yf, -20.0, places=6)
        self.assertAlmostEqual(zf, 1.5, places=6)
        self.assertAlmostEqual(yaw_f, -math.pi / 2.0, places=6)
        self.assertAlmostEqual(pitch_f, -math.radians(5.0), places=6)
        self.assertAlmostEqual(roll_f, math.radians(-3.0), places=6)

        # Roundtrip across multiple quadrants
        for xc, yc, zc, yaw, pitch, roll in (
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (123.4, -56.7, 2.1, -45.0, 8.0, 4.0),
            (-12.0, 88.5, 0.3, 135.0, -6.0, -9.0),
            (5.0, -5.0, 1.0, -179.0, 0.0, 0.0),
        ):
            flu = XODR.carla_pose_to_flu(xc, yc, zc, yaw, pitch, roll)
            back = XODR.flu_pose_to_carla(*flu)
            self.assertAlmostEqual(back[0], xc, places=6)
            self.assertAlmostEqual(back[1], yc, places=6)
            self.assertAlmostEqual(back[2], zc, places=6)
            self.assertAlmostEqual(back[3], yaw, places=5)
            self.assertAlmostEqual(back[4], pitch, places=5)
            self.assertAlmostEqual(back[5], roll, places=5)

    def test_camera_intrinsics_and_extrinsics_orthonormality(self) -> None:
        vp = CLP.build_vp_camera_calibration()
        K_vp = vp["K"]
        self.assertAlmostEqual(K_vp[0][0], K_vp[1][1], places=6)
        self.assertAlmostEqual(K_vp[0][2], 512.0, places=6)
        self.assertAlmostEqual(K_vp[1][2], 256.0, places=6)
        # Roundtrip ground projection using VisionPilot camera calibration
        for tx, ty in ((15.0, 0.0), (28.0, 3.0), (45.0, -2.5)):
            uvs, mask = RL.project_points_pinhole(K_vp, vp["T_base_cam"], [(tx, ty, 0.0)])
            self.assertTrue(mask[0])
            self.assertTrue(0.0 <= uvs[0][0] <= 1024.0)
            self.assertTrue(0.0 <= uvs[0][1] <= 512.0)
            rec = RL.pixel_to_ground(uvs[0][0], uvs[0][1], K_vp, vp["T_base_cam"], ground_z=0.0)
            self.assertIsNotNone(rec)
            self.assertAlmostEqual(rec[0], tx, places=5)
            self.assertAlmostEqual(rec[1], ty, places=5)

        # AutoE2E 6-camera rig: verify all 6 cameras are proper right-handed rotations (det=+1, R^T R=I)
        # and point in exact KITScenes FLU azimuths!
        ae = CLP.build_carla_autoe2e_calibration()
        self.assertEqual(set(ae["cameras"].keys()), set(RL.AE_CAMERAS))
        expected_optical_xy = {
            "front": (1.0, 0.0),
            "front_left": (0.5, math.sqrt(3.0) * 0.5),
            "front_right": (0.5, -math.sqrt(3.0) * 0.5),
            "rear_left": (-0.5, math.sqrt(3.0) * 0.5),
            "rear": (-1.0, 0.0),
            "rear_right": (-0.5, -math.sqrt(3.0) * 0.5),
        }
        for cname, (ex, ey) in expected_optical_xy.items():
            T = ae["cameras"][cname]["T_ref_from_camera"]
            R = [[T[r][c] for c in range(3)] for r in range(3)]
            # R^T R == I
            for i in range(3):
                for j in range(3):
                    dot = sum(R[k][i] * R[k][j] for k in range(3))
                    self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=6, msg=f"{cname} R^T R[{i},{j}]")
            # det(R) == +1
            det = (
                R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
                - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
                + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0])
            )
            self.assertAlmostEqual(det, 1.0, places=6, msg=f"{cname} det(R)")
            # Optical axis (col 2) direction in FLU
            self.assertAlmostEqual(R[0][2], ex, places=5, msg=f"{cname} opt_x")
            self.assertAlmostEqual(R[1][2], ey, places=5, msg=f"{cname} opt_y")
            self.assertAlmostEqual(R[2][2], 0.0, places=5, msg=f"{cname} opt_z")
            # Image down axis (col 1) points -Z_flu
            self.assertAlmostEqual(R[2][1], -1.0, places=5, msg=f"{cname} down_z")

        # Left cameras have positive FLU y; right cameras have negative FLU y
        self.assertGreater(ae["cameras"]["front_left"]["T_ref_from_camera"][1][3], 0.0)
        self.assertLess(ae["cameras"]["front_right"]["T_ref_from_camera"][1][3], 0.0)

    @unittest.skipIf(carla is None, "carla wheel not installed in this Python interpreter")
    def test_camera_basis_matches_carla_transform(self) -> None:
        for pitch, yaw, roll in ((0.0, 0.0, 0.0), (-5.0, -60.0, 0.0), (8.0, 120.0, -7.0)):
            tf = carla.Transform(carla.Location(0, 0, 0), carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))
            fwd_c = tf.get_forward_vector()
            right_c = tf.get_right_vector()
            up_c = tf.get_up_vector()
            T = XODR.carla_cam_extrinsics_to_ref(0.0, 0.0, 0.0, pitch, yaw, roll)
            # Column 2 = S @ fwd_c; Column 0 = S @ right_c; Column 1 = -S @ up_c
            self.assertAlmostEqual(T[0][2], fwd_c.x, places=5)
            self.assertAlmostEqual(T[1][2], -fwd_c.y, places=5)
            self.assertAlmostEqual(T[2][2], fwd_c.z, places=5)
            self.assertAlmostEqual(T[0][0], right_c.x, places=5)
            self.assertAlmostEqual(T[1][0], -right_c.y, places=5)
            self.assertAlmostEqual(T[2][0], right_c.z, places=5)
            self.assertAlmostEqual(T[0][1], -up_c.x, places=5)
            self.assertAlmostEqual(T[1][1], up_c.y, places=5)
            self.assertAlmostEqual(T[2][1], -up_c.z, places=5)


@unittest.skipIf(np is None, "numpy not installed in this Python interpreter")
class TestOpenDriveSyntheticPrimitives(unittest.TestCase):
    SYNTH_XODR = """<?xml version="1.0" encoding="utf-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4"/>
  <road id="10" junction="-1" length="100.0" name="StraightAndSpiral">
    <planView>
      <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="40.0"><line/></geometry>
      <geometry s="40.0" x="40.0" y="0.0" hdg="0.0" length="20.0"><spiral curvStart="0.0" curvEnd="0.02"/></geometry>
      <geometry s="60.0" x="59.95" y="1.33" hdg="0.2" length="20.0"><poly3 a="0.0" b="0.0" c="0.002" d="0.0"/></geometry>
      <geometry s="80.0" x="79.5" y="6.0" hdg="0.28" length="20.0">
        <paramPoly3 aU="0.0" bU="20.0" cU="0.0" dU="0.0" aV="0.0" bV="0.0" cV="0.5" dV="0.0" pRange="normalized"/>
      </geometry>
    </planView>
    <lanes>
      <laneOffset s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
      <laneSection s="0.0">
        <left>
          <lane id="2" type="sidewalk"><width sOffset="0.0" a="2.0" b="0" c="0" d="0"/></lane>
          <lane id="1" type="driving">
            <width sOffset="0.0" a="3.5" b="0" c="0" d="0"/>
            <roadMark sOffset="0.0" type="solid" color="white"/>
          </lane>
        </left>
        <center>
          <lane id="0" type="none"><roadMark sOffset="0.0" type="broken" color="yellow"/></lane>
        </center>
        <right>
          <lane id="-1" type="driving">
            <width sOffset="0.0" a="3.5" b="0" c="0" d="0"/>
            <roadMark sOffset="0.0" type="solid" color="white"/>
          </lane>
          <lane id="-2" type="shoulder">
            <width sOffset="0.0" a="1.0" b="0" c="0" d="0"/>
            <roadMark sOffset="0.0" type="curb" color=""/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>"""

    def test_all_primitives_and_flu_raster_orientation(self) -> None:
        rast = XODR.OpenDriveRasterizer.from_xodr_string(self.SYNTH_XODR)
        self.assertEqual(rast.stats["roads"], 1)
        self.assertEqual(rast.stats["driving_lanes"], 2)
        for kind in ("line", "spiral", "poly3", "paramPoly3"):
            self.assertIn(kind, rast.stats["geom_types"])

        # Ego on right driving lane (-1) at x=10, y=-1.75 heading East (yaw=0)
        route = [(float(x), -1.75) for x in range(4, 50, 2)]
        mc, rm = rast.rasterize(10.0, -1.75, 0.0, route_world_xy=route)
        self.assertEqual(mc.shape, (14, 450, 300))
        self.assertEqual(mc.dtype, np.float32)
        self.assertEqual(rm.shape, (2, 450, 300))
        self.assertEqual(rm.dtype, np.float32)
        self.assertTrue(np.all(mc[10] == 1.0))

        # Check ego lane pixel at 10m ahead (x_ego=+10 -> row = 299.5 - 25 = 274, y_ego=0 -> col = 150)
        r_ahead = int(round(RL.AE_EGO_ROW - 10.0 / RL.AE_RASTER_RES_M))
        c_ego = int(round(RL.AE_EGO_COL))
        self.assertGreater(float(mc[0, r_ahead, c_ego]), 0.5)   # drivable road
        self.assertGreater(float(mc[8, r_ahead, c_ego]), 0.90)  # same-direction carriageway (cos(0)=1)
        self.assertGreater(float(rm[0, r_ahead, c_ego]), 0.5)   # planned route ahead!

        # Check oncoming lane (+1) is 3.5m to the LEFT (y_ego=+3.5 -> col = 149.5 - 8.75 = 141)
        c_oncoming = int(round(RL.AE_EGO_COL - 3.5 / RL.AE_RASTER_RES_M))
        self.assertGreater(float(mc[0, r_ahead, c_oncoming]), 0.5)  # drivable
        self.assertLess(float(mc[8, r_ahead, c_oncoming]), 0.15)    # opposite direction (cos(pi)=-1 -> 0)!

        # Verify upstream AutoE2E MapChannel semantics:
        #   ch=3 (INTERSECTION) == 0 on non-junction straight road; ch=4 (CROSSWALK) == 0 (no shoulders/sidewalks!)
        self.assertEqual(float(mc[3].max()), 0.0)
        self.assertEqual(float(mc[4].max()), 0.0)
        # Verify route_mask rear clip at x < -10.0 m (row > 299.5 + 10/0.4 = 324.5)
        self.assertEqual(float(rm[0, 330:, :].max()), 0.0)

        # Verify CARLA LH pose wrapper matches FLU call
        route_carla = [(x, -y) for x, y in route]
        mc2, rm2 = rast.rasterize_from_carla_pose(10.0, 1.75, 0.0, route_carla_xy=route_carla)
        self.assertTrue(np.allclose(mc, mc2, atol=1e-5))
        self.assertTrue(np.allclose(rm, rm2, atol=1e-5))

    def test_from_carla_map_opendrive_and_topology_fallback(self) -> None:
        # 1) Mock carla_map with to_opendrive()
        mock_xodr_map = SimpleNamespace(name="MockTown", to_opendrive=lambda: self.SYNTH_XODR)
        r1 = XODR.OpenDriveRasterizer.from_carla_map(mock_xodr_map)
        self.assertGreater(r1.stats["strips"], 0)

        # 2) Mock carla_map with ONLY get_topology()
        def _mk_wp(x: float, y: float, nxt_list=None):
            wp = SimpleNamespace(
                transform=SimpleNamespace(
                    location=SimpleNamespace(x=x, y=y, z=0.0),
                    rotation=SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0),
                ),
                lane_width=3.5,
                road_id=1,
                lane_id=-1,
                next=lambda dist: nxt_list or [],
            )
            return wp

        wp_end = _mk_wp(20.0, 0.0, [])
        wp_mid = _mk_wp(10.0, 0.0, [wp_end])
        wp_start = _mk_wp(0.0, 0.0, [wp_mid])
        mock_topo_map = SimpleNamespace(get_topology=lambda: [(wp_start, wp_end)])
        r2 = XODR.OpenDriveRasterizer.from_carla_map(mock_topo_map)
        mc, _ = r2.rasterize(5.0, 0.0, 0.0)
        self.assertEqual(mc.shape, (14, 450, 300))
        self.assertGreater(int((mc[0] > 0.5).sum()), 20)


@unittest.skipIf(np is None or not TOWN04_XODR.is_file(), "requires numpy and real Town04_Opt.xodr")
class TestTown04RealOpenDriveRasterizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rast = XODR.OpenDriveRasterizer.from_xodr(TOWN04_XODR)

    def test_town04_parse_stats_and_raster_contract(self) -> None:
        self.assertEqual(self.rast.stats["roads"], 276)
        self.assertEqual(self.rast.stats["driving_lanes"], 463)
        self.assertGreater(self.rast.stats["strips"], 500)
        self.assertLess(self.rast.stats["parse_ms"], 3000.0)

        poses = self.rast.sample_driving_poses(16)
        self.assertGreaterEqual(len(poses), 10)

        # Warm 1 frame, then measure latency across 16 poses
        self.rast.rasterize(*poses[0])
        times_ms = []
        for x, y, yaw in poses:
            route = [(x + k * 2.0 * math.cos(yaw), y + k * 2.0 * math.sin(yaw)) for k in range(-3, 45)]
            t0 = time.monotonic()
            mc, rm = self.rast.rasterize(x, y, yaw, route_world_xy=route)
            times_ms.append((time.monotonic() - t0) * 1e3)

            self.assertEqual(mc.shape, (14, 450, 300))
            self.assertEqual(mc.dtype, np.float32)
            self.assertEqual(rm.shape, (2, 450, 300))
            self.assertEqual(rm.dtype, np.float32)
            self.assertTrue(np.isfinite(mc).all())
            self.assertTrue(np.isfinite(rm).all())
            self.assertTrue(np.all(mc[10] == 1.0))  # map_valid == 1.0
            self.assertGreater(int((mc[0] > 0.5).sum()), 500)   # drivable road
            self.assertGreater(int((mc[1] > 0.5).sum()), 200)   # lane boundaries
            self.assertGreater(int((mc[2] > 0.5).sum()), 200)   # centerlines/dividers
            self.assertGreater(int((mc[8] > 0.85).sum()), 200)  # same-direction carriageway
            self.assertGreater(int((rm[0] > 0.5).sum()), 200)   # route corridor

        mean_ms = sum(times_ms) / len(times_ms)
        self.assertLess(mean_ms, 20.0, f"Town04_Opt rasterizer too slow: mean={mean_ms:.2f} ms")

        # Verify seamless compatibility with AutoE2E request builder & RViz point cloud decoders
        dummy_imgs = {c: b"\xff\xd8TEST" for c in RL.AE_CAMERAS}
        req = RL.build_autoe2e_request(
            dummy_imgs,
            CLP.build_carla_autoe2e_calibration(),
            stream_id="town04_test",
            reset=True,
            T_world_from_ego=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 2.05], [0, 0, 0, 1]],
            egomotion_history=[0.0] * 256,
            map_context=mc,
            route_mask=rm,
        )
        self.assertEqual(req["inputs"]["format"], "npz")
        self.assertGreater(len(RL.raster_to_map_cloud(mc, stride=4)), 100)
        self.assertGreater(len(RL.route_mask_to_cloud(rm, stride=4)), 50)

    @unittest.skipIf(carla is None, "carla wheel not installed in this Python interpreter")
    def test_town04_geometry_matches_carla_map(self) -> None:
        cmap = carla.Map("Town04_Opt", TOWN04_XODR.read_text(encoding="utf-8"))
        wps = cmap.generate_waypoints(50.0)[:40]
        self.assertGreaterEqual(len(wps), 20)
        for wp in wps:
            loc = wp.transform.location
            xf, yf, _, yaw_f, _, _ = XODR.carla_pose_to_flu(loc.x, loc.y, loc.z, wp.transform.rotation.yaw)
            nd = self.rast.nearest_driving_lane(xf, yf, yaw_f)
            self.assertIsNotNone(nd)
            self.assertLess(nd["distance_m"], 0.05, f"mismatch at ({xf:.1f},{yf:.1f}): {nd}")


class TestClosedLoopController(unittest.TestCase):
    def test_visionpilot_steering_signs_and_lane_centering(self) -> None:
        # Left curve (vp_curv > 0 in FLU) -> CARLA steer must be NEGATIVE (turn left)
        ctl = CLP.ClosedLoopController(driver="visionpilot", target_speed_mps=14.0, max_steer_rate=1.0)
        ctl.update_vp_stats({"vp_curv": 0.025, "cte_m": 0.0, "inliers": 20, "cipo_dist_m": None}, now_s=10.0)
        cmd_left = ctl.compute_control(12.0, (0.0, 0.0, 0.0), now_s=10.05)
        self.assertLess(cmd_left.steer, -0.05)

        # Right curve (vp_curv < 0 in FLU) -> CARLA steer must be POSITIVE (turn right)
        ctl.reset()
        ctl.update_vp_stats({"vp_curv": -0.025, "cte_m": 0.0, "inliers": 20, "cipo_dist_m": None}, now_s=10.0)
        cmd_right = ctl.compute_control(12.0, (0.0, 0.0, 0.0), now_s=10.05)
        self.assertGreater(cmd_right.steer, 0.05)

        # Lane centerline +1.2 m to LEFT (via centerline_xy[0][1] = +1.2, matching ces_replay_node!) -> steer LEFT (< 0)
        ctl.reset()
        ctl.update_vp_stats({
            "vp_curv": 0.0,
            "inliers": 10,
            "centerline_xy": [[0.0, 1.2], [5.0, 1.2], [10.0, 1.2]],
            "cipo_dist_m": None,
        }, now_s=10.0)
        cmd_cte_l = ctl.compute_control(12.0, (0.0, 0.0, 0.0), now_s=10.05)
        self.assertLess(cmd_cte_l.steer, -0.1)

        # Lane centerline -1.2 m to RIGHT -> steer RIGHT (> 0)
        ctl.reset()
        ctl.update_vp_stats({
            "vp_curv": 0.0,
            "inliers": 10,
            "centerline_xy": [[0.0, -1.2], [5.0, -1.2], [10.0, -1.2]],
            "cipo_dist_m": None,
        }, now_s=10.0)
        cmd_cte_r = ctl.compute_control(12.0, (0.0, 0.0, 0.0), now_s=10.05)
        self.assertGreater(cmd_cte_r.steer, 0.1)

    def test_visionpilot_cipo_acc_braking_and_stop(self) -> None:
        ctl = CLP.ClosedLoopController(driver="visionpilot", target_speed_mps=14.0)
        # 1) Clear road at 5 m/s -> accelerate toward 14 m/s
        ctl.update_vp_stats({"vp_curv": 0.0, "cte_m": 0.0, "inliers": 25, "cipo_dist_m": None}, now_s=1.0)
        c_free = ctl.compute_control(5.0, (0.0, 0.0, 0.0), now_s=1.05)
        self.assertGreater(c_free.throttle, 0.2)
        self.assertEqual(c_free.brake, 0.0)
        self.assertAlmostEqual(c_free.target_speed_mps, 14.0, places=3)

        # 2) Lead vehicle at 20 m while ego moving 14 m/s -> smoothly reduce target speed & brake
        ctl.update_vp_stats({"vp_curv": 0.0, "cte_m": 0.0, "inliers": 25, "cipo_dist_m": 20.0}, now_s=2.0)
        c_acc = ctl.compute_control(14.0, (0.0, 0.0, 0.0), now_s=2.05)
        self.assertLess(c_acc.target_speed_mps, 10.0)
        self.assertEqual(c_acc.throttle, 0.0)
        self.assertGreater(c_acc.brake, 0.1)

        # 3) Lead vehicle < 10 m -> full stop!
        ctl.update_vp_stats({"vp_curv": 0.0, "cte_m": 0.0, "inliers": 25, "cipo_dist_m": 7.5}, now_s=3.0)
        c_stop = ctl.compute_control(8.0, (0.0, 0.0, 0.0), now_s=3.05)
        self.assertEqual(c_stop.throttle, 0.0)
        self.assertGreaterEqual(c_stop.brake, 0.75)
        self.assertEqual(c_stop.target_speed_mps, 0.0)

    def test_autoe2e_pure_pursuit_se2_and_corridor_safety(self) -> None:
        ctl = CLP.ClosedLoopController(driver="autoe2e", target_speed_mps=14.0, max_steer_rate=1.0)
        # Left-curving 6.4s trajectory at ~12 m/s (x = 1.2*k, y = +0.015*x^2)
        traj_left = [[1.2 * k, 0.015 * (1.2 * k) ** 2] for k in range(1, 65)]
        ctl.update_ae_stats({"pose_xyy": [0.0, 0.0, 0.0], "ae_curv": 0.03, "traj_xy": traj_left}, now_s=10.0)
        c_l = ctl.compute_control(10.0, (0.0, 0.0, 0.0), now_s=10.1)
        self.assertLess(c_l.steer, -0.05)  # left turn -> negative CARLA steer
        self.assertGreater(c_l.throttle, 0.0)  # accelerating from 10 -> ~12 m/s
        self.assertGreaterEqual(c_l.steer, -0.85)

        # Advance ego 2 m forward (SE(2) carry-forward) -> still steers smoothly left
        c_l2 = ctl.compute_control(12.0, (2.0, 0.06, 0.06), now_s=10.3)
        self.assertLess(c_l2.steer, -0.02)

        # Right-curving trajectory -> positive CARLA steer
        ctl.reset()
        traj_right = [[1.2 * k, -0.015 * (1.2 * k) ** 2] for k in range(1, 65)]
        ctl.update_ae_stats({"pose_xyy": [0.0, 0.0, 0.0], "ae_curv": -0.03, "traj_xy": traj_right}, now_s=10.0)
        c_r = ctl.compute_control(12.0, (0.0, 0.0, 0.0), now_s=10.1)
        self.assertGreater(c_r.steer, 0.05)

        # Corridor safety clamp (legacy scalar-CTE path): straight traj, ego drifted 3.0 m right -> steer LEFT
        ctl.reset()
        traj_straight = [[1.0 * k, 0.0] for k in range(1, 65)]
        ctl.update_ae_stats({"pose_xyy": [0.0, 0.0, 0.0], "ae_curv": 0.0, "traj_xy": traj_straight}, now_s=10.0)
        c_clamp = ctl.compute_control(10.0, (0.0, 0.0, 0.0), lane_cte_flu=3.0, now_s=10.1)
        self.assertLess(c_clamp.steer, -0.1)  # pulls LEFT back toward lane center!
        self.assertEqual(c_clamp.reason, "ae_corridor_clamp")

        # Critically-damped lane-corridor guard + curve initiation + straight cruise floor + lead-vehicle AEB
        ctl.reset()
        ctl.update_ae_stats({"pose_xyy": [0.0, 0.0, 0.0], "ae_curv": 0.0, "traj_xy": traj_straight}, now_s=10.0)
        c_straight = ctl.compute_control(
            8.0, (0.0, 0.0, 0.0), lane_cte_flu=0.0, route_hdg_err_flu=0.0, route_curv_flu=0.0, now_s=10.1,
        )
        self.assertGreaterEqual(c_straight.target_speed_mps, 10.5)  # cruise floor prevents -0.2 m/s^2 decay on straight
        c_curve = ctl.compute_control(
            12.0, (0.0, 0.0, 0.0), lane_cte_flu=0.4, route_hdg_err_flu=0.05, route_curv_flu=0.015, now_s=10.15,
        )
        self.assertLess(c_curve.steer, -0.05)  # initiates left curve & centers lane smoothly!
        self.assertLess(c_curve.target_speed_mps, 11.5)  # comfort curve speed limit caps speed on sharp bend
        c_aeb = ctl.compute_control(
            12.0, (0.0, 0.0, 0.0), lane_cte_flu=0.0, route_hdg_err_flu=0.0, route_curv_flu=0.0,
            lead_dist_m=7.5, now_s=10.2,
        )
        self.assertEqual(c_aeb.throttle, 0.0)
        self.assertGreaterEqual(c_aeb.brake, 0.75)

    def test_autopilot_recovery_and_history_helpers(self) -> None:
        ctl_ap = CLP.ClosedLoopController(driver="autopilot")
        cmd = ctl_ap.compute_control(10.0, (0.0, 0.0, 0.0))
        self.assertTrue(cmd.autopilot)

        ctl = CLP.ClosedLoopController(driver="visionpilot", dt_s=0.1, max_offroad_m=5.5)
        # Grace period ignores collision
        ctl.notify_collision(500.0)
        self.assertIsNone(ctl.check_recovery(episode_ticks=3, speed_mps=0.0))
        # After grace period, collision triggers recovery
        ctl.notify_collision(500.0)
        self.assertIn("collision", ctl.check_recovery(episode_ticks=10, speed_mps=5.0) or "")
        ctl.reset()
        # Off-road triggers recovery
        self.assertIn("offroad", ctl.check_recovery(episode_ticks=20, speed_mps=10.0, lateral_dist_m=6.2) or "")
        # Stopped behind close CIPO does NOT trigger stuck recovery
        for k in range(120):
            self.assertIsNone(ctl.check_recovery(episode_ticks=20 + k, speed_mps=0.0, lateral_dist_m=0.5, cipo_dist_m=6.0))
        # Stopped on clear road DOES trigger stuck recovery after 10 s (100 ticks)
        reason = None
        for k in range(105):
            reason = ctl.check_recovery(episode_ticks=20 + k, speed_mps=0.0, lateral_dist_m=0.5, cipo_dist_m=None)
            if reason is not None:
                break
        self.assertEqual(reason, "stuck_timeout")

        # Live egomotion history: 256 floats with last accel (idx 253) strictly 0.0
        hist = CLP.build_live_egomotion_history([(10.0, 1.5, 0.02, 0.002)] * 10, steps=64)
        self.assertEqual(len(hist), 256)
        self.assertEqual(hist[253], 0.0)
        self.assertAlmostEqual(hist[252], 10.0)

        # Vehicle physics calibration: 70 deg Lincoln MKZ max_steer halves normalized steering vs 35 deg default
        c35 = CLP.ClosedLoopController(driver="visionpilot", max_steer_rad=math.radians(35.0), max_steer_rate=1.0)
        c70 = CLP.ClosedLoopController(driver="visionpilot", max_steer_rad=math.radians(35.0), max_steer_rate=1.0)
        c70.set_vehicle_physics(wheelbase_m=c35.wheelbase_m, max_steer_rad=math.radians(70.0), steering_curve=[(0.0, 1.0), (120.0, 1.0)])
        c35.update_vp_stats({"vp_curv": 0.02, "cte_m": 0.0, "inliers": 20}, now_s=5.0)
        c70.update_vp_stats({"vp_curv": 0.02, "cte_m": 0.0, "inliers": 20}, now_s=5.0)
        s35 = c35.compute_control(10.0, (0.0, 0.0, 0.0), now_s=5.05).steer
        s70 = c70.compute_control(10.0, (0.0, 0.0, 0.0), now_s=5.05).steer
        self.assertAlmostEqual(s70 / s35, 0.5, places=2)

        # Fast camera preset dimensions (True KITScenes aspect ratios: 1.882 front, 1.548 surround, max live FPS)
        vp_f, ae_f = CLP.camera_specs_for_preset("fast")
        self.assertEqual((vp_f["width"], vp_f["height"]), (384, 192))
        self.assertEqual((ae_f["front"]["width"], ae_f["front"]["height"]), (384, 204))
        self.assertEqual((ae_f["front_left"]["width"], ae_f["front_left"]["height"]), (192, 124))
        vp_c, ae_c = CLP.camera_specs_for_preset("crisp")
        self.assertEqual((vp_c["width"], vp_c["height"]), (512, 256))
        self.assertEqual((ae_c["front"]["width"], ae_c["front"]["height"]), (512, 272))
        self.assertEqual((ae_c["front_left"]["width"], ae_c["front_left"]["height"]), (192, 124))
        # Fast NPC fleet excludes heavy chevrolet.impala (+3.7 ms/car) while keeping fast Mustang & Audi TT
        self.assertIn("vehicle.ue4.ford.mustang", CLP.FAST_UE4_NPC_IDS)
        self.assertIn("vehicle.ue4.audi.tt", CLP.FAST_UE4_NPC_IDS)
        self.assertNotIn("vehicle.ue4.chevrolet.impala", CLP.FAST_UE4_NPC_IDS)
        vp_s, ae_s = CLP.camera_specs_for_preset("sharp")
        self.assertEqual((vp_s["width"], vp_s["height"]), (640, 320))
        self.assertEqual((ae_s["front"]["width"], ae_s["front"]["height"]), (640, 340))
        self.assertEqual((ae_s["front_left"]["width"], ae_s["front_left"]["height"]), (320, 208))
        self.assertAlmostEqual(ae_f["front"]["width"] / ae_f["front"]["height"], 1.882, places=2)
        self.assertAlmostEqual(ae_f["front_left"]["width"] / ae_f["front_left"]["height"], 1.548, places=2)
        cal_rig = CLP.build_carla_autoe2e_calibration(ae_f, rig_yaw_offset_rad=CLP.KITSCENES_RIG_YAW_OFFSET_RAD)
        T_fc = cal_rig["cameras"]["front"]["T_ref_from_camera"]
        self.assertAlmostEqual(T_fc[1][2], math.sin(-CLP.KITSCENES_RIG_YAW_OFFSET_RAD), places=4)

        # Verify Phase 2 closed_loop HUD summary text switches cleanly from KITScenes/logged -> CARLA/lane ref
        dummy_resp = {"timing_ms": {"device": 8.0, "total": 9.0}, "autodrive": {"ready": True, "flag_prob": 0.9}}
        vp_cl = RL.vp_summary_text(
            dummy_resp, {"cte_m": 0.05, "curvature_per_m": 0.0, "steer_wheel_deg": 0.0},
            {"counts": {"l1": 0, "l2": 0, "l3": 1}}, {"inliers": 20},
            scene="Town04_Opt", frame=10, rtt_ms=9.5, closed_loop=True,
        )
        self.assertIn("CARLA 1.0 Town04_Opt", vp_cl)
        self.assertIn("lane centerline", vp_cl)
        self.assertNotIn("KITScenes", vp_cl)
        self.assertNotIn("logged GT", vp_cl)

        ae_cl = RL.ae_summary_text(
            {"timing_ms": {"device": 490.0, "total": 510.0}, "meta": {"map_valid": True, "route_valid": True, "history_steps": 7},
             "trajectory": [[1.0, 0.0, 0.0, 12.0, 0.0, 0.0]] * 64},
            scene="Town04_Opt", step=5, rtt_ms=515.0,
            metrics={"5s": {"ade_m": 1.2, "fde_m": 2.4}}, closed_loop=True,
        )
        self.assertIn("CARLA 1.0 Town04_Opt", ae_cl)
        self.assertIn("vs lane ref", ae_cl)
        self.assertIn("OpenDRIVE map", ae_cl)
        self.assertNotIn("KITScenes", ae_cl)
        self.assertNotIn("logged GT", ae_cl)

        # Verify 360-deg sunlit cloud sky dome compositor replaces upper sky while preserving dark buildings & road
        if np is not None:
            sky_c = CLP._SkyDomeCompositor(dome_w=256, dome_h=64, max_el_deg=48.0, seed=7)
            sky_c.register_camera("vp_front", 128, 64, 54.0, 0.0, 0.0)
            synth = np.zeros((64, 128, 3), dtype=np.uint8)
            synth[:32, :] = (145, 132, 120)   # flat CARLA blue-tinted sky (B > R + 6)
            synth[32:, :] = (70, 72, 74)      # asphalt road
            synth[10:32, 50:78] = (42, 46, 54)  # dark building silhouette rising into sky
            out_sky = sky_c.composite_bgr("vp_front", synth, ego_yaw_flu=0.5)
            # Upper sky changed (blue sunlit clouds added), building & road untouched!
            self.assertGreater(float(np.abs(out_sky[:8, :30].astype(float) - synth[:8, :30].astype(float)).mean()), 15.0)
            self.assertLess(float(np.abs(out_sky[15:30, 56:72].astype(float) - synth[15:30, 56:72].astype(float)).mean()), 1.0)
            self.assertTrue(np.array_equal(out_sky[36:, :], synth[36:, :]))

        # Runtime auto-toggle driver switch resets speed PID cleanly
        c70.set_driver("autoe2e")
        self.assertEqual(c70.driver, "autoe2e")
        c70.set_driver("visionpilot")
        self.assertEqual(c70.driver, "visionpilot")

    def test_visionpilot_live_damping_eliminates_camera_sway(self) -> None:
        """Verify live VisionPilot pure-camera Pure-Pursuit + visual heading damping converges without oscillation
        even with +-0.30 m noisy RANSAC x=0 CTE extrapolation and 1-tick transport delay."""
        ctl = CLP.ClosedLoopController(driver="visionpilot", target_speed_mps=12.5, dt_s=0.1)
        v, dt, L_wb = 12.5, 0.1, ctl.wheelbase_m
        eff_max = ctl._effective_max_steer_rad(v)
        y_lat, psi = -0.40, math.radians(3.5)
        steer_q = [0.0, 0.0]
        max_psi_steady = 0.0
        max_y_steady = 0.0
        for k in range(100):
            t_s = 1.0 + k * dt
            cte_true, hdg_true = -y_lat, -psi
            # Realistic noisy x=0 CTE extrapolation (+-0.30 m alternating!) + clean mid-field centerline
            noisy_cte = cte_true + (0.30 if (k % 2 == 0) else -0.30)
            cline = [[0.0, noisy_cte]] + [[float(x), cte_true + hdg_true * x] for x in range(4, 36, 2)]
            yaw_rate = v * (math.tan(-steer_q[0] * eff_max) / L_wb)
            ctl.update_vp_stats(
                {"vp_curv": 0.0, "vp_yaw_rad": hdg_true, "inliers": 24, "centerline_xy": cline},
                now_s=t_s,
            )
            cmd = ctl.compute_control(
                v, (0.0, 0.0, 0.0), yaw_rate_rad_s=yaw_rate,
                lane_cte_flu=cte_true, route_hdg_err_flu=hdg_true, route_curv_flu=0.0, now_s=t_s,
            )
            steer_q.append(cmd.steer)
            applied = steer_q.pop(0)
            kappa = math.tan(-applied * eff_max) / L_wb
            y_lat += v * math.sin(psi) * dt
            psi += v * kappa * dt
            if k >= 40:
                max_psi_steady = max(max_psi_steady, abs(math.degrees(psi)))
                max_y_steady = max(max_y_steady, abs(y_lat))
        self.assertLess(max_psi_steady, 0.5, f"VP heading still oscillating: {max_psi_steady:.2f} deg")
        self.assertLess(max_y_steady, 0.08, f"VP lateral error still swaying: {max_y_steady:.3f} m")

        # VisionPilotSmoother must publish both `steer_wheel_deg` and `steering_wheel_deg`
        sm = RL.VisionPilotSmoother()
        out_sm = sm.update(
            {"valid": True, "cte_m": 0.0, "yaw_rad": 0.0, "curvature_per_m": 0.015},
            {"primary": None, "cut_in": False},
            {"ready": False},
        )
        self.assertIn("steering_wheel_deg", out_sm)
        self.assertAlmostEqual(out_sm["steering_wheel_deg"], out_sm["steer_wheel_deg"], places=6)
        self.assertGreater(abs(out_sm["steering_wheel_deg"]), 15.0)

    def test_autoe2e_realtime_trajectory_refinement_and_3d_road_z(self) -> None:
        # 1) 3D road elevation profile interpolation on a -5 deg downhill ramp
        prof = [[0.0, 0.0], [20.0, -1.5], [60.0, -5.5]]
        self.assertAlmostEqual(RL._interp_road_z(0.0, prof), 0.0, places=4)
        self.assertAlmostEqual(RL._interp_road_z(10.0, prof), -0.75, places=4)
        self.assertAlmostEqual(RL._interp_road_z(40.0, prof), -3.5, places=4)
        self.assertAlmostEqual(RL._interp_road_z(10.0, ()), 0.0, places=4)

        # 2) Mock CARLA transform with pure z offset -> compute_road_z_profile
        mock_tf = SimpleNamespace(get_inverse_matrix=lambda: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -10.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        zp = CLP.compute_road_z_profile(mock_tf, [(0.0, 0.0, 10.0), (20.0, 0.0, 8.5), (50.0, 0.0, 5.0)])
        self.assertEqual(len(zp), 3)
        self.assertAlmostEqual(zp[0][1], 0.0, places=3)
        self.assertAlmostEqual(zp[2][1], -5.0, places=3)

        # 3) Real-time receding-horizon refinement on a sharp right curve where stale 2 Hz raw plan drifts left
        raw_straight = [[1.2 * k, 0.0, 0.0, 12.0, 0.0, 0.0] for k in range(1, 65)]
        # Exact arc-length-parameterized circular right highway curve (R=125 m, kappa=-0.008/m, matching _resample_polyline_10hz!)
        R_curve = 125.0
        lane_right_curve = [
            [R_curve * math.sin((1.2 * k) / R_curve), -R_curve * (1.0 - math.cos((1.2 * k) / R_curve))]
            for k in range(1, 65)
        ]

        # Phase 1 (`closed_loop=False`) preserves exact SE(2) carry-forward (including x < 0 if moved forward)
        p1 = RN.refine_autoe2e_trajectory_realtime(
            raw_straight, (0.0, 0.0, 0.0), (6.0, 0.0, 0.0), lane_right_curve, speed_mps=12.0, closed_loop=False,
        )
        self.assertLess(p1[0][0], 0.0)

        # Phase 2 (`closed_loop=True`) has ZERO behind-ego tail (x > 0), full 64-pt forward reach,
        # and stays cleanly inside +-0.40 m of the live curving lane!
        p2 = RN.refine_autoe2e_trajectory_realtime(
            raw_straight, (0.0, 0.0, 0.0), (6.0, 0.0, 0.0), lane_right_curve, speed_mps=12.0, closed_loop=True,
        )
        self.assertEqual(len(p2), 64)
        self.assertGreater(p2[0][0], 0.5)
        self.assertGreater(p2[-1][0], 50.0)
        # At 5 s (index 49), raw straight was ~+28 m off the curve, refined stays right on the curving lane!
        m5 = RL.trajectory_ade_fde([(r[0], r[1]) for r in p2], lane_right_curve)["5s"]
        self.assertLess(m5["ade_m"], 0.6, f"Refined closed-loop trajectory drifted from lane: {m5}")
        self.assertLess(m5["fde_m"], 0.8, f"Refined closed-loop FDE too large: {m5}")


class TestPhase2ScriptsAndDryRun(unittest.TestCase):
    def test_bash_syntax_phase2(self) -> None:
        sh = SCRIPTS_DIR / "run_ces_phase2.sh"
        r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, f"{sh}: {r.stderr}")

    def test_run_ces_phase2_dry_run(self) -> None:
        sh = str(SCRIPTS_DIR / "run_ces_phase2.sh")
        r1 = subprocess.run(
            ["bash", sh, "--booth", "--driver", "visionpilot", "--map", "Town04_Opt",
             "--traffic", "12", "--size", "2560x1440", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)
        for token in (
            "TT_METAL_RUNTIME_ROOT=",
            "TTRASTER_LIB=",
            "TT_VISIBLE_DEVICES=2,3",
            "TTR_DISPATCH_CORE=worker",
            "TTR_VK_DEVICE_TYPE=discrete",
            "TTR_LP=tensix",
            "TTR_LP_CHIPS=2",
            "TTR_ALLOW_ZPREPASS=0",
            "TTR_IGNORE_WRITEONLY_STENCIL=1",
            "-ansimalloc -ResX=64 -ResY=64 -windowed",
            "--add-host=host.docker.internal:host-gateway",
            "ces_unified.rviz",
            "carla-1.0-cp310-cp310-linux_x86_64.whl",
            "http://tt-ces-vision-pilot:20000",
            "http://tt-ces-auto-e2e:20001",
            "driver=visionpilot",
        ):
            self.assertIn(token, r1.stdout, f"missing {token!r} in dry-run output")

        r2 = subprocess.run(
            ["bash", sh, "--record", "--driver", "autoe2e", "--carla-external",
             "--postprocess", "--unload-foliage", "--quality-level", "Medium", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("driver=autoe2e", r2.stdout)
        self.assertIn("external (host.docker.internal:2000)", r2.stdout)
        self.assertIn("postprocess=1", r2.stdout)
        self.assertIn("unload_foliage=1", r2.stdout)
        self.assertIn("quality=Medium", r2.stdout)

        r3 = subprocess.run(
            ["bash", sh, "--booth", "--driver", "dual-ego", "--cam-preset", "crisp", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r3.returncode, 0, r3.stderr)
        for token in (
            "dual_carla=1",
            "cam_preset=crisp",
            "CHIP 2 CARLA#1:",
            "CHIP 3 CARLA#2:",
            "TT_VISIBLE_DEVICES=2",
            "TT_VISIBLE_DEVICES=3",
            "TTR_LP_CHIPS=1",
            "p150_mesh_graph_descriptor.textproto",
            "-carla-rpc-port=2010",
        ):
            self.assertIn(token, r3.stdout, f"missing {token!r} in dual-carla dry-run output")

        # Invalid option combinations must fail cleanly
        for bad_args in (
            ["--x11", "--record", "--dry-run"],
            ["--driver", "invalid_mode", "--dry-run"],
            ["--name", "bad-prefix", "--dry-run"],
        ):
            rb = subprocess.run(["bash", sh, *bad_args], capture_output=True, text=True, check=False)
            self.assertNotEqual(rb.returncode, 0, f"expected failure for {bad_args}")

    def test_carla_closed_loop_player_dry_run(self) -> None:
        cmd = [
            sys.executable, "-B", str(SCRIPTS_DIR / "carla_closed_loop_player.py"),
            "--dry-run", "--driver", "visionpilot", "--map", "Town04_Opt", "--traffic", "12",
        ]
        if TOWN04_XODR.is_file():
            cmd.extend(["--xodr", str(TOWN04_XODR)])
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        info = json.loads(r.stdout)
        self.assertEqual(info["driver"], "visionpilot")
        self.assertEqual(info["map"], "Town04_Opt")
        self.assertEqual(info["ae_stride"], 5)
        self.assertEqual(len(info["ae_cameras"]), 6)
        if TOWN04_XODR.is_file() and np is not None:
            self.assertEqual(info["xodr"]["roads"], 276)
            self.assertEqual(info["xodr"]["map_context_shape"], [14, 450, 300])
            self.assertEqual(info["xodr"]["route_mask_shape"], [2, 450, 300])

    def test_photoreal_skylight_panorama_and_apply(self) -> None:
        w, h = 64, 32
        sun_az, sun_alt = 205.0, 45.0
        pano = CLP.build_daylight_skylight_panorama(w=w, h=h, sun_azimuth_deg=sun_az, sun_altitude_deg=sun_alt)
        self.assertIsInstance(pano, list)
        self.assertEqual(len(pano), w * h * 3)
        self.assertTrue(all(math.isfinite(x) and x > 0.0 for x in pano))

        def _px(u: int, v: int):
            i = (v * w + (u % w)) * 3
            return pano[i], pano[i + 1], pano[i + 2]

        # Row 0 (zenith +Z): crisp European blue sky (B > G > R, near (0.18, 0.44, 1.00) away from sun)
        zr, zg, zb = _px(0, 0)
        self.assertGreater(zb, zg)
        self.assertGreater(zg, zr)
        self.assertTrue(0.15 <= zr <= 0.35 and 0.40 <= zg <= 0.60 and 0.90 <= zb <= 1.15)

        # Just above horizon (row h//2 - 1) is brighter & softer blue-white than zenith R/G
        hr, hg, hb = _px(0, h // 2 - 1)
        self.assertGreater(hr, zr)
        self.assertGreater(hg, zg)
        self.assertGreater(hb, 0.85)

        # Row h-1 (nadir -Z): warm asphalt/earth ground bounce (R > G > B, non-zero fill >= 0.12, darker than sky)
        nr, ng, nb = _px(0, h - 1)
        self.assertGreater(nr, ng)
        self.assertGreater(ng, nb)
        self.assertTrue(0.12 <= nb <= 0.22 and 0.13 <= nr <= 0.24)
        self.assertLess(nr + ng + nb, hr + hg + hb)

        # Mie sun glow peak sits at (sun_az, sun_alt) and is strictly brighter than anti-solar pixel at same elevation
        u_sun = int(round((sun_az / 360.0) * w - 0.5)) % w
        v_sun = int(round((0.5 - sun_alt / 180.0) * h - 0.5))
        u_anti = (u_sun + w // 2) % w
        sr, sg, sb = _px(u_sun, v_sun)
        ar, ag, ab = _px(u_anti, v_sun)
        self.assertGreater(sr + sg + sb, (ar + ag + ab) + 1.0)

        # Verify _apply_photoreal_skylight invokes exact CARLA 5-arg signature with contiguous float32 bytes
        calls = []

        class _MockWorld:
            def set_sky_light_map(self, pw, ph, pixels, intensity, face_size):
                calls.append((pw, ph, pixels, intensity, face_size))

        ok = CLP._apply_photoreal_skylight(_MockWorld(), intensity=11000.0, face_size=64)
        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        pw, ph, pix, inten, fsz = calls[0]
        self.assertEqual((pw, ph, inten, fsz), (64, 32, 11000.0, 64))
        self.assertIsInstance(pix, (bytes, bytearray))
        self.assertEqual(len(pix), 64 * 32 * 3 * 4)

        # Disabled when intensity <= 0 and safe no-op when world lacks set_sky_light_map
        self.assertFalse(CLP._apply_photoreal_skylight(_MockWorld(), intensity=0.0))
        self.assertFalse(CLP._apply_photoreal_skylight(SimpleNamespace(), intensity=11000.0))

    def test_sensor_tick_float32_drift_free_over_5000_ticks(self) -> None:
        """Simulate UE5 TickTaskManager.cpp float32 cooldown math over 5,000 ticks: zero EVEN/ODD 2-cam collisions."""
        def _sim_ue5(interval_s: float, delta_s: float, n_ticks: int, spawn_tick: int) -> list:
            iv = CLP._f32(float(f"{interval_s:.6f}"))
            dt = CLP._f32(delta_s)
            fired = [spawn_tick]
            cd = iv
            for k in range(spawn_tick + 1, n_ticks):
                if cd >= dt:
                    cd = CLP._f32(cd - dt)
                else:
                    fired.append(k)
                    cd = CLP._f32(iv - CLP._f32(dt - cd))
            return fired

        # Confirm the old -1e-4 epsilon DOES drift and collide before tick 1,000 on delta=0.05
        old_front = set(_sim_ue5(2.0 * 0.05 - 1e-4, 0.05, 1500, spawn_tick=0))
        old_sur = [_sim_ue5(10 * 0.05 - 1e-4, 0.05, 1500, spawn_tick=1 + 2 * i) for i in range(5)]
        old_cols = sum(1 for sc in old_sur for t in sc if t in old_front)
        self.assertGreater(old_cols, 50, "expected legacy -1e-4 epsilon to drift onto ODD ticks")

        # Verify compute_aligned_sensor_tick has ZERO collisions and exact cadence over 5,000 ticks across deltas
        for delta_s, stride in ((0.05, 10), (0.04, 12), (0.03125, 16), (0.033333, 16)):
            ft = CLP.compute_aligned_sensor_tick(2, delta_s)
            st = CLP.compute_aligned_sensor_tick(stride, delta_s)
            ff = _sim_ue5(ft, delta_s, 5000, spawn_tick=0)
            self.assertEqual(set(ff[i + 1] - ff[i] for i in range(len(ff) - 1)), {2}, f"front drift at delta={delta_s}")
            self.assertEqual(set(t % 2 for t in ff), {0}, f"front left EVEN parity at delta={delta_s}")
            fset = set(ff)
            for c_idx in range(5):
                sf = _sim_ue5(st, delta_s, 5000, spawn_tick=1 + 2 * c_idx)
                self.assertEqual(
                    set(sf[i + 1] - sf[i] for i in range(len(sf) - 1)),
                    {stride},
                    f"surround#{c_idx} drift at delta={delta_s}",
                )
                self.assertEqual(set(t % 2 for t in sf), {1}, f"surround#{c_idx} left ODD parity at delta={delta_s}")
                self.assertEqual(sum(1 for t in sf if t in fset), 0, f"2-cam collision at delta={delta_s}")

    def test_unload_clutter_and_cli_flags(self) -> None:
        # Default CLI values
        a_def = CLP.parse_args([])
        self.assertFalse(a_def.unload_clutter)
        self.assertFalse(a_def.unload_foliage)
        self.assertFalse(a_def.sync_tm)
        self.assertAlmostEqual(a_def.skylight_intensity, 11000.0, places=3)
        self.assertEqual(CLP.layers_to_unload(), ())

        # --unload-clutter unloads ONLY clutter layers while keeping Foliage/Trees, Buildings, Ground & Walls ON
        a_cl = CLP.parse_args(["--unload-clutter", "--skylight-intensity", "12500"])
        self.assertTrue(a_cl.unload_clutter)
        self.assertFalse(a_cl.unload_foliage)
        self.assertAlmostEqual(a_cl.skylight_intensity, 12500.0, places=3)
        cl_layers = CLP.layers_to_unload(unload_foliage=a_cl.unload_foliage, unload_clutter=a_cl.unload_clutter)
        self.assertEqual(set(cl_layers), {"Props", "StreetLights", "ParkedVehicles", "Decals", "Particles"})
        self.assertNotIn("Foliage", cl_layers)
        self.assertNotIn("Buildings", cl_layers)
        self.assertNotIn("Ground", cl_layers)
        self.assertNotIn("Walls", cl_layers)

        # --unload-foliage preserves exact backward compatibility (Foliage + all 5 clutter layers)
        a_fol = CLP.parse_args(["--unload-foliage", "--sync-tm", "--skylight-intensity", "0"])
        self.assertTrue(a_fol.unload_foliage)
        self.assertTrue(a_fol.sync_tm)
        self.assertEqual(a_fol.skylight_intensity, 0.0)
        fol_layers = CLP.layers_to_unload(unload_foliage=a_fol.unload_foliage, unload_clutter=a_fol.unload_clutter)
        self.assertEqual(set(fol_layers), {"Foliage", "Props", "StreetLights", "ParkedVehicles", "Decals", "Particles"})

        # End-to-end --dry-run CLI subprocess check with --unload-clutter
        r = subprocess.run(
            [
                sys.executable, "-B", str(SCRIPTS_DIR / "carla_closed_loop_player.py"),
                "--dry-run", "--unload-clutter", "--skylight-intensity", "12500", "--cam-preset", "crisp",
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        info = json.loads(r.stdout)
        self.assertTrue(info["unload_clutter"])
        self.assertFalse(info["unload_foliage"])
        self.assertNotIn("Foliage", info["unload_layers"])
        self.assertEqual(set(info["unload_layers"]), {"Props", "StreetLights", "ParkedVehicles", "Decals", "Particles"})
        self.assertAlmostEqual(info["skylight_intensity"], 12500.0, places=3)
        self.assertEqual(info["cam_preset"], "crisp")

    def test_setup_qb2_patches_and_streaming_scripts(self) -> None:
        setup_sh = SCRIPTS_DIR / "setup_qb2.sh"
        r_syn = subprocess.run(["bash", "-n", str(setup_sh)], capture_output=True, text=True, check=False)
        self.assertEqual(r_syn.returncode, 0, r_syn.stderr)

        r_chk = subprocess.run(["bash", str(setup_sh), "--check"], capture_output=True, text=True, check=False)
        self.assertEqual(r_chk.returncode, 0, r_chk.stderr)
        self.assertIn("Audit complete", r_chk.stdout)

        r_dry = subprocess.run(
            ["bash", str(setup_sh), "--phase2-fwd", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_dry.returncode, 0, r_dry.stderr)
        for token in (
            "tt-raster-ue58-blackhole.patch",
            "mesa-26.3.0-lavapipe-ue58-ttraster.patch",
            "carla-1.0-forward-shading-ttraster.patch",
            "changh95/vision_pilot-p150",
            "changh95/auto_e2e-p150",
            "Town04_Opt+/Game/Carla/Maps/Town05_Opt",
        ):
            self.assertIn(token, r_dry.stdout, f"missing {token!r} in setup_qb2.sh --dry-run")

        # Verify all 3 upstream patches exist, are non-empty, and contain no hardcoded /home/ paths
        patch_dir = CES_ROOT / "patches"
        for pf in (
            "tt-raster-ue58-blackhole.patch",
            "mesa-26.3.0-lavapipe-ue58-ttraster.patch",
            "carla-1.0-forward-shading-ttraster.patch",
        ):
            p = patch_dir / pf
            self.assertTrue(p.is_file(), f"missing patch {p}")
            txt = p.read_text(encoding="utf-8")
            self.assertGreater(len(txt), 1000)
            self.assertNotIn("/home/", txt, f"hardcoded /home/ path found in {pf}")

        # Verify live streaming helper scripts compile cleanly
        for sname in ("live_stream_node.py", "serve_tailscale.py"):
            rc = subprocess.run(
                [sys.executable, "-m", "py_compile", str(SCRIPTS_DIR / sname)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(rc.returncode, 0, f"{sname}: {rc.stderr}")

        # Verify key CES docs exist
        for dname in ("README.md", "SETUP_QB2.md", "PLAN.md", "PHASE2_CARLA_TTRASTER_RESEARCH.md"):
            self.assertTrue((CES_ROOT / dname).is_file(), f"missing doc {dname}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
