"""smoke_reference.py - the TT package's fp32 CPU reference for the two frames that bevformer_synth_pub.py makes the stock node process (Phase 3d smoke test).

Runs INSIDE the TT image (tt-model/bevformer-p150:1d6a797b9128, python /opt/tt-venv/bin/python3, no Tenstorrent device, CPU only, about 25 s on 16 threads):
  frame 1: the package's shipped sample synthetic_6cam (use_prev_bev 0), what `samples/synthetic_6cam.reference.json` holds;
  frame 2: the SAME images, prev_bev = frame 1's bev_embed, use_prev_bev 1, can_bus delta zero (the feeder keeps the ego still).
Writes OUT/ref_frame1_dets.json and OUT/ref_frame2_dets.json (the package's Detections.to_records(): x, y, z, w, l, h, rot, score, label, autoware_label, ...).
  python3 smoke_reference.py --weights bevformer_small_epoch_24.safetensors --out DIR [--threads 16]
"""
import argparse
import json
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--pkg", default="/opt/tt-metal")
a = ap.parse_args()
sys.path.insert(0, a.pkg)
torch.set_num_threads(a.threads)
from tt_bevformer.host import preprocess as hpre  # noqa: E402
from tt_bevformer.host import temporal as T  # noqa: E402
from tt_bevformer.host.inputs import load_frame  # noqa: E402
from tt_bevformer.reference import config as C  # noqa: E402
from tt_bevformer.reference.pipeline import BEVFormerReference  # noqa: E402

fr = load_frame(a.pkg + "/tt_bevformer/samples/synthetic_6cam.json")
ref = BEVFormerReference(a.weights)
image = hpre.preprocess_images(fr.images_bgr, workers=4)
l2i = np.asarray(fr.lidar2img, np.float32).reshape(1, 6, 4, 4)
cb, use = ref.temporal.step(fr.can_bus_abs, reset=True)
r1 = ref.run_frame(image, np.zeros((C.NUM_QUERY_BEV, 1, C.EMBED), np.float32), use, cb, fr.lidar2img)
cb1 = T.can_bus_from_pose([0, 0, 0], [1, 0, 0, 0])
cb2, use2 = T.temporal_can_bus(cb1, cb1)
r2 = ref.run_frame(image, r1.bev_embed, use2, cb2, l2i)
for name, r in (("ref_frame1_dets.json", r1), ("ref_frame2_dets.json", r2)):
    json.dump(r.detections.to_records(), open(a.out + "/" + name, "w"), default=float)
    print(name, len(r.detections.to_records()), "boxes")
