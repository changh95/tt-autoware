#!/usr/bin/env python3
"""ref_bevdet_bf16.py - the package's fp32 CPU reference of BEVDet with the NETWORK in bfloat16: a chip-free, TT-blind PROXY of "bf16 activations" (Phase 3c, task M).

Runs ref_bevdet_cpu.main() unchanged (same arguments, same frames, same run-file output) except that BEVDetReference.net is a BEVDetNet(dtype=torch.bfloat16): weights and every activation of
the image encoder, the depth net, the BEV encoder and the head are bf16 (the convolutions accumulate in the library's own way; softmax, the BEVPool, the history ring and the decode stay fp32
because they are outside the torch network or are cast back at the two seams below). It is PESSIMISTIC against the chip (the chip keeps part of the pipeline on the host in fp32 and the
card reports 0.98 to 0.99 against the fp32 reference on three frames, REPORTED) and it is NOT the chip's numerics: it is the distance a bf16 implementation of this network is allowed to
have from the fp32 engine on THESE frames, which is the floor the criteria of docs/phase3/bevdet-criteria.md use (the fp32 reference's own distance to the fp32 engine, 0.999 / 0.996, is the floor
of an implementation the chip is not).

Run it exactly like ref_bevdet_cpu.py (inside the TT image, NO device):
  docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=8 -e TTAW_IMAGE_TAG=tt-model/bevdet-p150:ab6668853281 \\
      -v $TTAW_HOME/data/bags/pandaset_019_bevdet:/ttaw_in:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro -v ~/autoware_data/ml_models/tensorrt_bevdet:/ttaw_models:ro -v $OUT:/ttaw_out \\
      tt-model/bevdet-p150:ab6668853281 /ttaw_scripts/ref_bevdet_bf16.py --bag /ttaw_in --out /ttaw_out [--transport lossless|jpeg:95] [--threads 8]
About 10 s per 15-frame run on the 32-core host (bf16 is faster than the fp32 reference's 19 s).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def install():
    """Replace the network class of the reference pipeline by the bf16 one (a subclass whose outputs are cast back to float32 where the pipeline calls .numpy())."""
    import torch
    from tt_bevdet.reference import model as M
    from tt_bevdet.reference import pipeline as P

    class Bf16Net(M.BEVDetNet):
        def __init__(self, weights, cfg=None, **kw):
            super().__init__(weights, cfg, dtype=torch.bfloat16)

        def image_encoder(self, *a, **k):
            depth, feat = super().image_encoder(*a, **k)
            return depth.float(), feat.float()

        def bev_decoder(self, *a, **k):
            return {n: v.float() for n, v in super().bev_decoder(*a, **k).items()}

    P.BEVDetNet = Bf16Net
    return Bf16Net


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        print("ref_bevdet_bf16.py has no selftest of its own (it needs the TT image); ref_bevdet_cpu.py --selftest covers the readers")
        sys.exit(0)
    install()
    import json
    import ref_bevdet_cpu
    rc = ref_bevdet_cpu.main(sys.argv[1:])
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    for rel in ("ref_run_info.json", "detections_run.json", os.path.join("s0.2", "detections_run.json")):      # the run files say "fp32 CPU": say what really ran
        path = os.path.join(out or "", rel)
        try:
            with open(path) as fh:
                d = json.load(fh)
            holder = d.get("meta", d) if isinstance(d, dict) else None
            if isinstance(holder, dict):
                holder["numerics"] = "NETWORK IN bfloat16 (ref_bevdet_bf16.py): a chip-free proxy of bf16 activations, not the fp32 reference"
                with open(path, "w") as fh:
                    json.dump(d, fh, indent=1)
        except (OSError, ValueError):
            pass
    sys.exit(rc)
