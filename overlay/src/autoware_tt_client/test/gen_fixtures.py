#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generates the committed SYNTHETIC server replies in test/data/ (needs numpy; the tests do not).

The files are JSON text with base64 npz payloads (no .npz/.npy files are committed). The npz blobs come from
numpy.savez into a BytesIO, so they have the same ZIP64 local headers (32-bit sizes 0xffffffff plus an extra
field) as the real server's replies. The `predicted_agents` blob of the 3-neighbour reply is rewritten to the header form of the Phase 0 reply
(version 45, 32-bit sizes 0xffffffff), so both zip64 shapes are covered. The values are made up; the structure follows the diffusion-planner-p150
reply captured in Phase 0 (docs/phase0/tt.md, smoke.json): model, frame_id, meta, timing_ms, num_poses, columns,
trajectory (rounded to 4 decimals), turn_indicator, predicted_agents, and `arrays.poses` when output_format=npz.

    python3 -B gen_fixtures.py            # rewrites test/data/*.json (deterministic)
"""
import base64
import io
import json
import math
import os
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMNS = ["x", "y", "yaw", "cos", "sin", "velocity", "acceleration"]


def encode(arr, key):
    buf = io.BytesIO()
    np.savez(buf, **{key: arr})
    return {"format": "npz", "key": key, "dtype": str(arr.dtype), "shape": list(arr.shape),
            "data": base64.b64encode(buf.getvalue()).decode("ascii")}


def legacy_zip64(blob):
    """Rewrite the local headers like the Phase 0 server's reply: version 45 and 32-bit sizes 0xffffffff, the real
    sizes only in the zip64 extra field (what an older zipfile/numpy wrote; the central directory is untouched)."""
    raw = bytearray(base64.b64decode(blob["data"]))
    for info in zipfile.ZipFile(io.BytesIO(bytes(raw))).infolist():
        o = info.header_offset
        assert raw[o + 28:o + 30] == b"\x14\x00", "expected a 20-byte zip64 extra field"
        raw[o + 4:o + 6] = (45).to_bytes(2, "little")
        raw[o + 18:o + 26] = b"\xff" * 8
    return {**blob, "data": base64.b64encode(bytes(raw)).decode("ascii")}


def ego_poses():
    """80 poses, 0.1 s apart, a gentle left curve at about 5 m/s: [x, y, yaw, cos, sin, velocity, acceleration]."""
    t = 0.1 * np.arange(1, 81)
    yaw = 0.08 * t
    x = np.cumsum(5.0 * np.cos(yaw) * 0.1)
    y = np.cumsum(5.0 * np.sin(yaw) * 0.1)
    v = np.full(80, 5.0)
    a = np.zeros(80)
    return np.stack([x, y, yaw, np.cos(yaw), np.sin(yaw), v, a], axis=1).astype(np.float32)


def neighbours(rows, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros((len(rows), 80, 5), np.float32)
    t = 0.1 * np.arange(1, 81)
    for k, r in enumerate(rows):
        yaw = float(rng.uniform(-0.5, 0.5))
        speed = float(rng.uniform(1.0, 8.0))
        x0, y0 = float(rng.uniform(5, 40)), float(rng.uniform(-8, 8))
        out[k, :, 0] = x0 + speed * math.cos(yaw) * t
        out[k, :, 1] = y0 + speed * math.sin(yaw) * t
        out[k, :, 2] = yaw
        out[k, :, 3] = math.cos(yaw)
        out[k, :, 4] = math.sin(yaw)
    return out


def reply(rows, seed):
    poses = ego_poses()
    logits = [-15.96, -5.12, -5.23, -0.76, 5.5]
    return {
        "model": "diffusion-planner-p150",
        "frame_id": "base_link",
        "meta": {
            "predicted_agent_columns": ["x", "y", "yaw", "cos", "sin"],
            "predicted_agent_rows": rows,
            "force_stop": False,
            "time_from_start_s": [round(0.1 * (i + 1), 3) for i in range(80)],
            "valid_counts": {"ego": 1, "neighbor": len(rows), "static": 0, "lane": 123, "route": 17, "polygon": 0,
                             "line_string": 60, "goal": 1, "ego_shape": 1, "turn": 1},
        },
        "timing_ms": {"preprocess": 0.9, "device": 21.0, "postprocess": 0.5, "total": 26.6, "decode": 3.4,
                      "model_call": 22.5},
        "num_poses": 80,
        "columns": COLUMNS,
        "trajectory": [[round(float(v), 4) for v in row] for row in poses],
        "turn_indicator": {"command": 1, "command_name": "DISABLE", "keep_selected": True, "held": False,
                           "logits": logits, "probabilities": [0.0, 0.0001, 0.0001, 0.0066, 0.9932]},
        "predicted_agents": legacy_zip64(encode(neighbours(rows, seed), "predicted_agents")) if rows
        else encode(neighbours(rows, seed), "predicted_agents"),
        "arrays": {"poses": encode(poses, "poses")},
    }


def main():
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    for name, rows, seed in (("response_empty_scene.json", [], 1), ("response_3_neighbors.json", [3, 7, 12], 2)):
        with open(os.path.join(HERE, "data", name), "w") as f:
            json.dump(reply(rows, seed), f, separators=(",", ":"))
            f.write("\n")
        print("wrote", name)


if __name__ == "__main__":
    main()
