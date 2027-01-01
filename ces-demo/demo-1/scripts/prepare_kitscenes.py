#!/usr/bin/env python3
"""prepare_kitscenes.py - Build synchronized KITScenes + AutoE2E v3.5 bundles for the QuietBox2 CES Demo.

Combines:
  1. Raw KITScenes Multimodal v2.0.0 (`~/data/tt-autoware/kitscenes`) -> exact 54-deg 1920x1080 virtual
     front camera JPEGs (`front_XXXX.jpg`), causal ego speeds, and 3D world poses (`T_world_base`).
  2. AutoE2E preprocessed `kitscenes-val/v3.5` shards (`~/data/tt-autoware/auto_e2e/hf_kitscenes_val`) ->
     exact 6-camera surround JPEGs (`surround/<cam>_XXXX.jpg`: 1024x1024 front + 5x 512x512 surround),
     RQ-decomposed exact 6-camera calibration (`autoe2e_calibration.json`, max error <1e-12), and
     pre-rasterized Lanelet2 HD map + route masks (`autoe2e_steps/step_XXXX.npz`: `map_context` [14,450,300]
     float32 and `route_mask` [2,450,300] float32).

Output layout (outside git, default `~/data/tt-autoware/ces-kitscenes/<scene_short>/`):
  frames.json                 # consumed directly by ces_replay_node.py
  autoe2e_calibration.json    # exact 6-camera intrinsics & T_ref_from_camera
  front_<idx:04d>.jpg         # 54-deg 1920x1080 virtual front camera for VisionPilot & AE front overlay
  surround/<cam>_<idx:04d>.jpg
  autoe2e_steps/step_<idx:04d>.npz

Run with the kitscenes venv:
  ~/ttaw-phase0/venv/kitscenes/bin/python -B ces-demo/demo-1/scripts/prepare_kitscenes.py --scenes ba826f49 d96782f8
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import kitscenes
import numpy as np
from scipy.linalg import rq

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "autoware"))
import kitscenes_lib as KL  # noqa: E402

AE_CAM_ORDER = ("front", "front_left", "front_right", "rear_left", "rear", "rear_right")


def decompose_projection(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact RQ decomposition of 3x4 pinhole projection P = K @ inv(T_ref_from_camera)[:3, :]."""
    P = np.asarray(P, dtype=np.float64)
    K, R = rq(P[:, :3])
    # Ensure positive diagonal of K
    signs = np.sign(np.diag(K))
    signs[signs == 0] = 1.0
    D = np.diag(signs)
    K = K @ D
    R = D @ R
    if np.linalg.det(R) < 0:
        K = -K
        R = -R
    scale = float(K[2, 2])
    K = K / scale
    t = np.linalg.solve(K, P[:, 3] / scale)
    T_cam_ref = np.eye(4, dtype=np.float64)
    T_cam_ref[:3, :3] = R
    T_cam_ref[:3, 3] = t
    T_ref_cam = np.linalg.inv(T_cam_ref)
    P_rec = K @ T_cam_ref[:3, :]
    err = float(np.max(np.abs(P_rec - P / scale)))
    return K, T_ref_cam, err


def find_scene_uuid(ds: Any, short_id: str) -> str:
    for sid in ds.scene_ids:
        if sid == short_id or sid.startswith(short_id):
            return str(sid)
    raise KeyError(f"scene {short_id!r} not found in KITScenes root (available: {list(ds.scene_ids)})")


def find_shard_for_scene(val_root: Path, scene_uuid: str) -> Optional[Path]:
    part_map_path = val_root / "partition_scenes.json"
    if part_map_path.is_file():
        pmap = json.loads(part_map_path.read_text(encoding="utf-8"))
        for part_id, scenes in pmap.items():
            if any(s == scene_uuid or str(s).endswith(scene_uuid) or scene_uuid.startswith(str(s)) for s in scenes):
                cands = sorted((val_root / "v3.5" / "shards").glob(f"{part_id}*.tar"))
                if cands:
                    return cands[0]
    # Fallback: scan shard tar names
    for tar_path in sorted((val_root / "v3.5" / "shards").glob("*.tar")):
        with tarfile.open(tar_path, "r") as tf:
            for nm in tf.getnames()[:30]:
                if scene_uuid in nm:
                    return tar_path
    return None


def prepare_scene(
    ds: Any,
    val_root: Path,
    short_id: str,
    out_root: Path,
    *,
    hfov_deg: float = 54.0,
    size: Tuple[int, int] = (1920, 1080),
    quality: int = 95,
    ae_stride: int = 5,
) -> Dict[str, Any]:
    scene_uuid = find_scene_uuid(ds, short_id)
    scene = ds[scene_uuid]
    shard_path = find_shard_for_scene(val_root, scene_uuid)
    if shard_path is None:
        raise FileNotFoundError(f"No AutoE2E v3.5 shard found for {scene_uuid} under {val_root}")

    out_dir = out_root / short_id
    sur_dir = out_dir / "surround"
    steps_dir = out_dir / "autoe2e_steps"
    sur_dir.mkdir(parents=True, exist_ok=True)
    steps_dir.mkdir(parents=True, exist_ok=True)

    # Index available AutoE2E shard frames for this scene
    shard_frames: Dict[int, str] = {}
    with tarfile.open(shard_path, "r") as tf:
        members = {m.name: m for m in tf.getmembers()}
        for name in members:
            if name.endswith(".meta.json") and scene_uuid in name:
                meta = json.loads(tf.extractfile(members[name]).read().decode("utf-8"))
                shard_frames[int(meta["frame_idx"])] = name[: -len(".meta.json")]
        if not shard_frames:
            raise RuntimeError(f"Shard {shard_path} contained 0 samples for {scene_uuid}")

        # Align frame window to shard frames so both VisionPilot & AutoE2E stay 100% synchronized
        # with valid map_context / route_mask / 6-camera inputs on every step.
        idx_min = min(shard_frames)
        idx_max = max(shard_frames)
        valid_indices = [i for i in range(idx_min, idx_max + 1) if i in shard_frames]

        # Extract exact 6-camera AutoE2E calibration from first shard frame
        first_prefix = shard_frames[valid_indices[0]]
        calib_raw = json.loads(tf.extractfile(members[f"{first_prefix}.calib.json"]).read().decode("utf-8"))
        P_list = [np.asarray(calib_raw["front_projection"]["matrix"][0], dtype=np.float64)] + [
            np.asarray(calib_raw["projection"]["matrix"][i], dtype=np.float64) for i in range(1, 6)
        ]
        ae_cams: Dict[str, Any] = {}
        max_decomp_err = 0.0
        for cname, P in zip(AE_CAM_ORDER, P_list):
            K_c, T_rc, err = decompose_projection(P)
            max_decomp_err = max(max_decomp_err, err)
            ae_cams[cname] = {
                "intrinsics": K_c.tolist(),
                "T_ref_from_camera": T_rc.tolist(),
            }
        (out_dir / "autoe2e_calibration.json").write_text(
            json.dumps({"cameras": ae_cams, "max_rq_error": max_decomp_err}, indent=2),
            encoding="utf-8",
        )

        # Render 54-deg virtual front camera + extract surround & nav rasters for every aligned frame
        vcam = KL.VirtualCamera(hfov_deg=hfov_deg, size=size)
        src_cam = scene.rig.cameras[KL.FRONT]
        K_src = np.asarray(src_cam.K, dtype=np.float64)
        frames_meta: List[Dict[str, Any]] = []
        ae_step_count = 0

        for k, fidx in enumerate(valid_indices):
            fr = scene[fidx]
            rgb = fr.image(KL.FRONT, missing="none")
            if rgb is None:
                continue
            v_rgb = vcam.render(rgb, K_src)
            front_name = f"front_{fidx:04d}.jpg"
            cv2.imwrite(
                str(out_dir / front_name),
                cv2.cvtColor(v_rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, quality],
            )
            ego = fr.ego(causal=True)
            vel = np.asarray(ego.velocity, dtype=np.float64)
            speed_mps = 0.0 if not np.all(np.isfinite(vel)) else float(np.linalg.norm(vel[:2]))
            T_wb = np.asarray(fr.pose.T_world_base, dtype=np.float64)

            # Extract ALL 6 surround cameras for every 10 Hz frame (silky-smooth 10 Hz surround mosaic!)
            pref = shard_frames[fidx]
            for ci, cname in enumerate(AE_CAM_ORDER):
                raw_jpg = tf.extractfile(members[f"{pref}.cam_{ci}.jpg"]).read()
                (sur_dir / f"{cname}_{fidx:04d}.jpg").write_bytes(raw_jpg)
            # Extract AutoE2E Lanelet2 map/route rasters on every 2 Hz step (k % ae_stride == 0)
            if k % ae_stride == 0:
                mc_z = np.load(io.BytesIO(tf.extractfile(members[f"{pref}.map_semantic.npz"]).read()))
                rm_z = np.load(io.BytesIO(tf.extractfile(members[f"{pref}.route_mask.npz"]).read()))
                mc = np.asarray(mc_z["array"], dtype=np.float32)
                rm = np.asarray(rm_z["array"], dtype=np.float32)
                np.savez(steps_dir / f"step_{fidx:04d}.npz", map_context=mc, route_mask=rm)
                ae_step_count += 1

            frames_meta.append({
                "index": fidx,
                "t_ns": int(fr.t_ns),
                "file": front_name,
                "speed_mps": round(speed_mps, 6),
                "T_world_base": np.round(T_wb, 6).tolist(),
                "T_world_ego": np.round(T_wb, 6).tolist(),
            })

    meta_out = {
        "scene": short_id,
        "scene_uuid": scene_uuid,
        "source_camera": KL.FRONT,
        "source_K": K_src.tolist(),
        "source_size": list(src_cam.image_size),
        "virtual": {
            "hfov_deg": vcam.hfov_deg,
            "size": list(vcam.size),
            "K": vcam.K(K_src).tolist(),
            # Shift KITScenes roof-level base (+2.05 m above road) -> Autoware road-level base_link (z = 0 on asphalt)
            "T_base_camera": (
                np.asarray(src_cam.T_base_sensor, dtype=np.float64)
                + np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 2.05], [0, 0, 0, 0]], dtype=np.float64)
            ).tolist(),
        },
        "jpeg_quality": quality,
        "ae_stride": ae_stride,
        "ae_steps": ae_step_count,
        "frames": frames_meta,
        "licence": "KITScenes Multimodal (KIT-MRT), CC BY-NC 4.0 + KITScenes terms; https://kitscenes.com",
    }
    (out_dir / "frames.json").write_text(json.dumps(meta_out, indent=1), encoding="utf-8")
    return {
        "scene": short_id,
        "scene_uuid": scene_uuid,
        "frames": len(frames_meta),
        "ae_steps": ae_step_count,
        "frame_range": [valid_indices[0], valid_indices[-1]],
        "max_rq_error": max_decomp_err,
        "out_dir": str(out_dir),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare synchronized KITScenes + AutoE2E bundles for CES Demo")
    ap.add_argument("--kitscenes-root", type=Path, default=Path.home() / "data/tt-autoware/kitscenes")
    ap.add_argument("--autoe2e-val-root", type=Path, default=Path.home() / "data/tt-autoware/auto_e2e/hf_kitscenes_val")
    ap.add_argument("--out", type=Path, default=Path.home() / "data/tt-autoware/ces-kitscenes")
    ap.add_argument("--scenes", nargs="+", default=["ba826f49", "d96782f8"])
    ap.add_argument("--hfov", type=float, default=54.0)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--ae-stride", type=int, default=5)
    args = ap.parse_args(argv)

    w, h = (int(x) for x in args.size.lower().split("x"))
    ds = kitscenes.open(root=str(args.kitscenes_root.expanduser()))
    out_root = args.out.expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    for sid in args.scenes:
        res = prepare_scene(
            ds,
            args.autoe2e_val_root.expanduser(),
            sid,
            out_root,
            hfov_deg=args.hfov,
            size=(w, h),
            quality=args.quality,
            ae_stride=args.ae_stride,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
