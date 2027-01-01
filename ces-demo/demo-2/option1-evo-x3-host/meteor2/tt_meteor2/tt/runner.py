# SPDX-License-Identifier: Apache-2.0
"""``Meteor2Device``: the traced device side of METEOR 2 (``ttaw.trace.TraceRunner``, two variants).

==========  ==========================================================================================================
variant     content
==========  ==========================================================================================================
``frame``   the whole network (``tt.model.TtMeteor2.forward``) on the persistent inputs ``img`` (s2d bf16 rows) and,
            Gather form, the per-calibration tables ``lidx`` / ``lw`` / ``pidx`` / ``pinv`` (written by
            ``set_calibration`` only when the rig key changes); writes the box rows into the persistent outputs
            ``rows_hi`` / ``rows_lo`` (bf16 hi / lo terms of the fp32 rows, ROW_MAJOR, the gather tables) and returns
            ONE packed fp32 readback: ``hm`` [100000, 2] logits, ``lane`` [400000] class, ``occ_cls`` / ``occ_p``
            [40000, 16], ``ego_pool`` [20, 128], ``kin_pool`` [160, 16] (about 5 MB)
``gather``  the box rows of up to ``PICK`` cells the host chose (``pick`` uint32, sentinel = the zero row):
            two bf16 row gathers (hi, lo) -> [PICK, 64] each; the host adds them in fp32 (~16-bit mantissa)
==========  ==========================================================================================================

The host decodes the boxes exactly in fp32 from ``hm`` (5 x 5 peaks >= score, top 64 per class, as the CPU
reference), then replays ``gather`` for their rows (regression, stationary, risk, the 3-mode 3 s futures).
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np

from ..reference import config as C
from ..ttaw.ops.conv import FeatureMap
from ..ttaw.tensors import HostStaging
from ..ttaw.trace import PACK_ROW_ELEMS, TraceRunner, pack_outputs
from .model import S2D_H, S2D_W, TtMeteor2

__all__ = ["Meteor2Device", "PICK", "ROW_SENTINEL", "IMG_ROWS_SHAPE", "unpack_frame_outputs"]


def unpack_frame_outputs(raw: Dict[str, np.ndarray], *, stack_hm: bool = True):
    """Unpack ``hm`` [2, BEV_H, BEV_W] fp32 (or zero-copy ``(hm0, hm1)`` tuple when ``stack_hm=False``),
    ``lane`` [LANE_H, LANE_W] uint8, ``occ_code`` [OCC_Z, OCC_H, OCC_W] uint8, and ``occ_p`` [OCC_Z, OCC_H, OCC_W] fp32
    from either the compact packed-uint8 readback or the legacy fp32 readback."""
    hm0 = raw["hm0"].reshape(-1)[: C.BEV_CELLS]
    hm1 = raw["hm1"].reshape(-1)[: C.BEV_CELLS]
    if stack_hm:
        hm = np.stack([hm0, hm1]).reshape(2, C.BEV_H, C.BEV_W)
    else:
        hm = (hm0.reshape(C.BEV_H, C.BEV_W), hm1.reshape(C.BEV_H, C.BEV_W))
    lane_raw = raw["lane"]
    if lane_raw.size < C.LANE_H * C.LANE_W:
        stride_b = ((C.LANE_W + 63) // 64) * 64
        lane = np.ascontiguousarray(
            lane_raw.view(np.uint8).reshape(-1)[: C.LANE_H * stride_b].reshape(C.LANE_H, stride_b)[:, : C.LANE_W])
    else:
        lane = lane_raw.reshape(-1)[: C.LANE_H * C.LANE_W].reshape(C.LANE_H, C.LANE_W).astype(np.uint8)
    occ_n = C.OCC_H * C.OCC_W * C.OCC_Z
    oc_raw = raw["occ_cls"]
    if oc_raw.size < occ_n:
        code = oc_raw.view(np.uint8).reshape(-1)[:occ_n].reshape(C.OCC_H, C.OCC_W, C.OCC_Z).transpose(2, 0, 1)
    else:
        code = oc_raw.reshape(-1)[:occ_n].reshape(C.OCC_H, C.OCC_W, C.OCC_Z).astype(np.uint8).transpose(2, 0, 1)
    occ_p = raw["occ_p"].reshape(-1)[:occ_n].reshape(C.OCC_H, C.OCC_W, C.OCC_Z).transpose(2, 0, 1).astype(
        np.float32, copy=False)
    return hm, lane, code, occ_p

PICK = 128                       # 64 per class
IMG_ROWS_SHAPE = (1, 1, C.N_CAM * S2D_H, S2D_W * 12)
ROW_SENTINEL = C.BEV_CELLS       # the zero row appended to the gather tables


class Meteor2Device:
    def __init__(self, device: Any, weights, *, name: str = "meteor-2-p150", warmup_runs: int = 1, **model_kw):
        import ttnn

        self.device = device
        self.model = TtMeteor2(device, weights, **model_kw)
        self.form = self.model.form
        self.runner = TraceRunner(device, name=name, warmup_runs=warmup_runs, read_view=True)
        # Fused stem consumes raw uint8 rows directly (half PCIe H2D + zero host bf16 conversion!).
        # Only fall back to host bf16 staging when fused_stem is disabled on small-grid Blackhole (or METEOR2_IMG_BF16=1).
        _bf16_env = os.environ.get("METEOR2_IMG_BF16")
        self._img_bf16 = (self.model._small_grid and not self.model.fused_stem) if _bf16_env is None else (_bf16_env != "0")
        self._img_stage = HostStaging(IMG_ROWS_SHAPE, "bfloat16" if self._img_bf16 else "uint8")
        self._img_u8_buf = np.empty((1, 1, C.N_CAM * S2D_H * S2D_W, 12), np.uint8) if self._img_bf16 else None
        self._pick_stage = HostStaging((1, PICK), "uint32")
        r = self.runner
        self.geo = (C.N_CAM, S2D_H, S2D_W, 12)
        # whole s2d rows (6,948 B uint8 / 13,896 B bf16 pages)
        r.add_input("img", shape=IMG_ROWS_SHAPE, dtype="bfloat16" if self._img_bf16 else "uint8")
        self._tables = []
        lay = {"row_major": ttnn.ROW_MAJOR_LAYOUT, "tile": ttnn.TILE_LAYOUT}
        for tname, (shape, dtype, layout) in self.model.table_specs().items():
            init = np.full(shape, ROW_SENTINEL if dtype == "uint32" else 0, {"uint32": np.uint32}.get(dtype, np.float32))
            if tname == "lidx":
                from ..host.calib import LIFT_SENTINEL
                init[:] = LIFT_SENTINEL
            if tname == "pidx":
                from ..host.calib import PAINT_SENTINEL
                init[:] = PAINT_SENTINEL
            if tname == "glidx":
                from ..host.calib import LIFT_SENTINEL
                init[:] = LIFT_SENTINEL
            if tname == "gpidx":
                from ..host.calib import PAINT_SENTINEL
                init[:] = PAINT_SENTINEL
            r.add_input(tname, init=init, dtype=dtype, layout=lay[layout])
            self._tables.append(tname)
        r.add_output("rows_hi", shape=(1, 1, C.BEV_CELLS + 1, 64), dtype="bfloat16", layout=ttnn.ROW_MAJOR_LAYOUT)
        r.add_output("rows_lo", shape=(1, 1, C.BEV_CELLS + 1, 64), dtype="bfloat16", layout=ttnn.ROW_MAJOR_LAYOUT)
        r.add_input("pick", init=np.full((1, PICK), ROW_SENTINEL, np.uint32), dtype="uint32")
        r.add_variant("frame", self._frame)
        r.add_variant("gather", self._gather)
        self.rig_key: Optional[str] = None

    # ------------------------------------------------------------------ variants
    def _frame(self, ctx):
        import ttnn

        tabs = {t: ctx[t] for t in self._tables} or None
        img = ctx["img"]
        if img.dtype == ttnn.uint8 and not self.model.fused_stem:
            if self.model._small_grid or int(img.shape[-1]) % 32 != 0:
                from .fused import u8_to_bf16_rm

                img = u8_to_bf16_rm(img)
            else:
                img = ttnn.typecast(img, ttnn.bfloat16)
        if not self.model.fused_stem:           # the stem kernel reads the uploaded image rows as they are
            img = ttnn.reshape(img, (1, 1, C.N_CAM * S2D_H * S2D_W, 12))
        compact = bool(self.model.fused and os.environ.get("METEOR2_COMPACT_OUT", "1") != "0")
        targets = {"rows_hi": ctx["rows_hi"], "rows_lo": ctx["rows_lo"]} if compact else None
        out = self.model.forward(FeatureMap(img, *self.geo), tabs=tabs, out_targets=targets,
                                 pack_row_elems=PACK_ROW_ELEMS if compact else 0)
        if "rows_hi" in out and "rows_lo" in out:
            ctx.write_output("rows_hi", out.pop("rows_hi"))
            ctx.write_output("rows_lo", out.pop("rows_lo"))
        else:
            rows = out.pop("rows")                                                   # fp32 TILE [1, 1, 100000, 64]
            hi = ttnn.typecast(rows, ttnn.bfloat16)
            lo = ttnn.typecast(ttnn.subtract(rows, ttnn.typecast(hi, ttnn.float32)), ttnn.bfloat16)
            ttnn.deallocate(rows)
            for name, t in (("rows_hi", hi), ("rows_lo", lo)):
                rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
                ctx.write_output(name, ttnn.pad(rm, [(0, 0), (0, 0), (0, 1), (0, 0)], 0.0))   # + the zero row
        occ_cls = out.pop("occ_cls")
        occ_p = out.pop("occ_p")
        if int(occ_cls.shape[-1]) == 32 and int(occ_cls.shape[-2]) == C.OCC_H * C.OCC_W:
            occ_cls = ttnn.slice(occ_cls, (0, 0, 0, 0), (1, 1, C.OCC_H * C.OCC_W, C.OCC_Z))
        if int(occ_p.shape[-1]) == 32 and int(occ_p.shape[-2]) == C.OCC_H * C.OCC_W:
            occ_p = ttnn.slice(occ_p, (0, 0, 0, 0), (1, 1, C.OCC_H * C.OCC_W, C.OCC_Z))
        return pack_outputs({"hm0": out["hm0"], "hm1": out["hm1"], "lane": out["lane"], "occ_cls": occ_cls, "occ_p": occ_p,
                             "ego_pool": out["ego_pool"], "kin_pool": out["kin_pool"]})

    def _gather(self, ctx):
        import ttnn

        kw = dict(layout=ttnn.ROW_MAJOR_LAYOUT, padding_idx=ROW_SENTINEL, embeddings_type=ttnn.EmbeddingsType.PADDED)
        hi = ttnn.embedding(ctx["pick"], ctx["rows_hi"], **kw)
        lo = ttnn.embedding(ctx["pick"], ctx["rows_lo"], **kw)
        return pack_outputs({"hi": hi, "lo": lo})

    # ------------------------------------------------------------------ host API
    def capture(self) -> None:
        self.runner.capture()

    def set_calibration(self, tables) -> bool:
        """Write the per-calibration tables when the rig changed; returns whether it wrote."""
        if self.form != "gather" or tables.key == self.rig_key:
            return False
        for name, a in self.model.host_tables(tables).items():
            self.runner.write_input(name, a)
        self.rig_key = tables.key
        return True

    def image_buffer(self) -> np.ndarray:
        """Writable uint8 view ``[1, 1, N*S2D_H*S2D_W, 12]`` backed directly by the persistent ``HostStaging``
        buffer when zero-copy staging is available (eliminates the 2.3 ms per-frame ``from_torch`` copy)."""
        if self._img_bf16:
            return self._img_u8_buf
        return self._img_stage.view.reshape(1, 1, C.N_CAM * S2D_H * S2D_W, 12)

    @staticmethod
    def host_image(img_rows, *, as_bf16: bool = False):
        """The ttnn host tensor of the s2d rows, made straight from the numpy buffer."""
        import torch
        import ttnn

        a = np.ascontiguousarray(np.asarray(img_rows, np.uint8).reshape(IMG_ROWS_SHAPE))
        if as_bf16:
            return ttnn.from_torch(torch.from_numpy(a).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.from_torch(torch.from_numpy(a), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT)

    def frame(self, img_rows) -> Dict[str, np.ndarray]:
        """img_rows: uint8 [1, 1, 8*327*579, 12] (``tt.model.image_input_s2d_u8``) -> the unpacked frame outputs."""
        a = np.asarray(img_rows, np.uint8)
        if self._img_bf16:
            import torch

            if self._img_stage.zero_copy and a.size == self._img_stage.view.size:
                src = np.ascontiguousarray(a).reshape(IMG_ROWS_SHAPE)
                torch.from_numpy(self._img_stage.view).view(torch.bfloat16).copy_(torch.from_numpy(src))
                host = self._img_stage.tensor
            else:
                host = self.host_image(a, as_bf16=True)
        elif self._img_stage.zero_copy and a.size == self._img_stage.view.size:
            if np.shares_memory(a, self._img_stage.view) and a.flags.c_contiguous:
                host = self._img_stage.tensor
            else:
                host = self._img_stage.write(a.reshape(IMG_ROWS_SHAPE))
        else:
            host = self.host_image(a)
        return self.runner("frame", inputs={"img": host})

    def gather(self, cells: np.ndarray) -> np.ndarray:
        """fp32 [len(cells), 64] box rows of the BEV cells ``cells`` (at most PICK)."""
        cells = np.asarray(cells, np.int64).reshape(-1)
        n = int(cells.size)
        if n > PICK:
            raise ValueError(f"{n} cells > PICK {PICK}")
        if self._pick_stage.zero_copy:
            pv = self._pick_stage.view
            pv.fill(ROW_SENTINEL)
            if n:
                pv[0, :n] = cells
            pick_in = self._pick_stage.tensor
        else:
            pick = np.full((1, PICK), ROW_SENTINEL, np.uint32)
            if n:
                pick[0, :n] = cells
            pick_in = pick
        out = self.runner("gather", inputs={"pick": pick_in})
        return (out["hi"].reshape(PICK, 64)[:n].astype(np.float32, copy=False)
                + out["lo"].reshape(PICK, 64)[:n].astype(np.float32, copy=False))

    def release(self) -> None:
        self.runner.release()

    def describe(self) -> Dict[str, Any]:
        return {"form": self.form, "trace": self.runner.describe(), "rig_key": self.rig_key}
