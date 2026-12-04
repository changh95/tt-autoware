#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""KITScenes Multimodal (KIT-MRT, v2.0.0) frames for the VisionPilot / AutoE2E demos.

VisionPilot wants one front camera of 52-55 deg horizontal field of view and 1-2 MP (vision_pilot README "Sensor
spec"); KITScenes' ``camera_ring_front`` is a distortion-free pinhole of 87.2 deg (3504 x 2272, f = 1841 px). A crop
of a rectified pinhole image around its principal point, resized, is again a pinhole camera with the same
orientation, so the *virtual front camera* below is exact up to resampling: ``hfov_deg`` (default 54) and
``size`` (default 1920 x 1080, 16:9, 2.1 MP), principal point at the image centre.

    python3 kitscenes_lib.py extract --root ~/data/tt-autoware/kitscenes --scene <id> --out DIR [--hfov 54]

writes ``DIR/<scene>/front_<index>.jpg`` (JPEG q95) and ``DIR/<scene>/frames.json``: per frame the index,
time (ns), ego speed (m/s, causal: the past 0.5 s), pose ``T_world_base``, and the virtual camera (``K``,
``T_base_camera``, size, hfov). Run it with the kitscenes venv (``~/ttaw-phase0/venv/kitscenes``).

The data is CC BY-NC 4.0 with the KITScenes terms (gated on Hugging Face; media must link kitscenes.com).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

FRONT = "camera_ring_front"


@dataclass(frozen=True)
class VirtualCamera:
    """A centred crop + resize of a pinhole camera: ``hfov_deg`` wide, ``size`` = (width, height) pixels."""

    hfov_deg: float = 54.0
    size: Tuple[int, int] = (1920, 1080)

    def crop_box(self, K: np.ndarray) -> Tuple[float, float, float, float]:
        """(x0, y0, crop_w, crop_h) in source pixels (edges, pixel centres on integers)."""
        f, cu, cv = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
        crop_w = 2.0 * f * math.tan(math.radians(self.hfov_deg) / 2.0)
        crop_h = crop_w * self.size[1] / self.size[0]
        return cu + 0.5 - crop_w / 2.0, cv + 0.5 - crop_h / 2.0, crop_w, crop_h

    def affine(self, K: np.ndarray) -> np.ndarray:
        """2x3 source -> virtual pixel map (pixel centres: ``u' + 0.5 = s * (u + 0.5 - x0)``)."""
        x0, y0, cw, _ = self.crop_box(K)
        s = self.size[0] / cw
        return np.array([[s, 0.0, s * (0.5 - x0) - 0.5], [0.0, s, s * (0.5 - y0) - 0.5]], np.float64)

    def K(self, K_src: np.ndarray) -> np.ndarray:
        A = self.affine(K_src)
        K = np.array(K_src, np.float64).copy()
        K[0, 0] *= A[0, 0]
        K[1, 1] *= A[1, 1]
        K[0, 2] = A[0, 0] * K_src[0, 2] + A[0, 2]
        K[1, 2] = A[1, 1] * K_src[1, 2] + A[1, 2]
        return K

    def render(self, image: np.ndarray, K_src: np.ndarray) -> np.ndarray:
        """The virtual camera's image from the source RGB uint8 image (bilinear; the default 54 deg / 1920 px crop
        scales the source by 1.02)."""
        import cv2

        x0, y0, cw, ch = self.crop_box(K_src)
        if x0 < 0 or y0 < 0 or x0 + cw > image.shape[1] or y0 + ch > image.shape[0]:
            raise ValueError(f"a {self.hfov_deg} deg {self.size} crop does not fit the {image.shape[1]}x"
                             f"{image.shape[0]} source")
        return cv2.warpAffine(image, self.affine(K_src), self.size, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)


def extract(root: Path, scene_id: str, out: Path, cam: VirtualCamera, *, quality: int = 95,
            every: int = 1) -> Dict[str, Any]:
    import cv2
    import kitscenes

    ds = kitscenes.open(root=str(root))
    scene = ds[scene_id]
    src = scene.rig.cameras[FRONT]
    K = np.asarray(src.K, np.float64)
    odir = out / scene_id
    odir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(0, len(scene), every):
        fr = scene[i]
        img = fr.image(FRONT, missing="none")
        if img is None:
            continue
        v = cam.render(img, K)
        name = f"front_{i:04d}.jpg"
        cv2.imwrite(str(odir / name), cv2.cvtColor(v, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        ego = fr.ego(causal=True)
        vel = np.asarray(ego.velocity, np.float64)
        frames.append({"index": i, "t_ns": int(fr.t_ns), "file": name,
                       "speed_mps": None if not np.all(np.isfinite(vel)) else float(np.linalg.norm(vel[:2])),
                       "T_world_base": np.asarray(fr.pose.T_world_base, np.float64).round(6).tolist()})
    meta = {"scene": scene_id, "source_camera": FRONT, "source_K": K.tolist(), "source_size": list(src.image_size),
            "virtual": {"hfov_deg": cam.hfov_deg, "size": list(cam.size), "K": cam.K(K).tolist(),
                        "T_base_camera": np.asarray(src.T_base_sensor, np.float64).tolist()},
            "jpeg_quality": quality, "frames": frames,
            "licence": "KITScenes Multimodal (KIT-MRT), CC BY-NC 4.0 + KITScenes terms; https://kitscenes.com"}
    (odir / "frames.json").write_text(json.dumps(meta, indent=1))
    return {"scene": scene_id, "frames": len(frames), "dir": str(odir)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--root", required=True)
    ex.add_argument("--scene", nargs="+", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--hfov", type=float, default=54.0)
    ex.add_argument("--size", default="1920x1080")
    ex.add_argument("--quality", type=int, default=95)
    ex.add_argument("--every", type=int, default=1)
    args = ap.parse_args(argv)
    w, h = (int(x) for x in args.size.split("x"))
    cam = VirtualCamera(args.hfov, (w, h))
    for s in args.scene:
        print(json.dumps(extract(Path(args.root).expanduser(), s, Path(args.out).expanduser(), cam,
                                 quality=args.quality, every=args.every)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
