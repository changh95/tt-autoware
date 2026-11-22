#!/usr/bin/env python3
"""phase3d_report.py - the report of the Phase 3d BEVFormer measurement session (exclusive chip use): TT versus TensorRT, per bag, with PRE-REGISTERED criteria (the BEVFormer mirror of phase3c_report.py).

==========================================================================================================================================================
PRE-REGISTRATION (written BEFORE any TT BEVFormer output exists; these criteria are OURS: the PLAN has no numeric target for Phase 3, only "a TT-versus-TensorRT comparison table per module, each module
GPU-free"). The full text, the reasons, the margin policy and the list of what had been seen are in docs/phase3/bevformer-criteria.md; this header is the short form.

  TT-BLIND: the thresholds below are computed from numbers measured WITHOUT any TT output (docs/phase3/bevformer-floors.md: the TensorRT baselines B32 / B16, the PyTorch fp32 CPU reference R, JPEG),
  frozen here as FROZEN_FLOORS, and from one explicit margin policy (CRIT: margin_factor, rate_loss_floor, index_loss_floor, frame0_unmatched_max). No TT number, no stand-in-server number and no number of the
  vendor card was used to choose a threshold (the card's published TT numbers are NAMED in the document, as published priors, and not used).

  WHAT IS GATED (accurate profile, decision L7; bags 019 and 090): a1 output period p99 <= 1.5 x the 500.07 ms input period of the JPEG pass (decision L10; the strict 1.2 x reading is reported), a2 no client
  failure line, a3 no output missing against B32 (a lost set counts, NO first-output excuse: decided before data, section 5 of the document), a4 mean output rate, b format identity with the stock node's
  messages, p input parity (the node's stock host path against the request it sent and against the reference's inputs), c0 instrument sanity, c1..c10 agreement of the lossless pass with B32 (the
  reconstructed-ONNX fp32 TensorRT engine): card-rule recall and precision, score / centre / yaw / size / velocity difference p95, label agreement, frame 0 alone, worst output index; d GPU hidden; e completeness
  and non-degeneracy; k the contract check of the accurate profile. REPORTED, never gated: the fast profile, the TT repeat, TT against R and B16, the JPEG effect on TT, the stock-timing cells, the debug topics,
  the localisation of any late output, the host load, the speed table.

  THE FINGERPRINT. The CRIT block, the FROZEN LOGIC block (everything between the two marker comments: roles, pairs, frozen floors, baseline pins, readers, threshold formulas, criteria, exit rule, headline
  wording) and a runtime digest of what is IN FORCE are hashed (sha256 prefix, 16 hex characters). The prefixes written at the pre-registration are the constants PREREGISTERED_*_SHA16 below AND the lines
  "CRIT fingerprint:" etc. of docs/phase3/bevformer-criteria.md. THE TOOL REFUSES TO PRINT A VERDICT (exit 3, no report written) when its own fingerprint differs from the constants or from the document, or when a
  baseline run file differs from its pinned sha256 (exit 4). The verdict is computed by the tool from the session's files, never typed. Nothing in the two blocks changes after the first TT BEVFormer output
  exists; a later change is a NEW revision line here with its date and reason, both fingerprints are re-recorded in the tool and the document, and the freeze is re-tagged.

  REVISION 1: 2026-11-22, written by the Phase 3d criteria task (wave 3). NOT FROZEN: the lead reviews, runs `--crit-hash`, commits the files of CRITERIA_FILES and tags p3d-freeze.
  REVISION 1, AMENDED BEFORE THE FREEZE (2026-11-22, after two critic reviews, statistics / logic and report code; no TT output existed, none was read; the amendment log is section 11.1 of the document).
    Inside the frozen blocks: pct (a NaN in the input gives NaN, not a rank picked out of an unordered list), metrics (a NaN size dimension is NaN, max() dropped it), rel and the ref_time test of parity_check (a NaN is
    an infinite difference / a problem, max() and `>` dropped it), the slow_share docstring and one CRIT comment (all three linear components, all boxes). No number of CRIT and no threshold changed.
    The fingerprints before the amendment, kept here as the record: CRIT 31da33139b54f720, FROZEN LOGIC f43d8359ceb7fa88, runtime digest db4d2823e46abcb5. The current ones are the PREREGISTERED_* constants below.

USAGE
  phase3d_report.py --session DIR [--out DIR] [--compare-dir DIR] [--logs-root DIR]   reads DIR/manifest.json and the compare.json of every bag, writes report.md and report.json
  phase3d_report.py compare --session DIR [--compare-dir DIR] [--logs-root DIR] [--dry-run] [--replace]
                                                  runs bevformer_compare.sh once per bag (an Autoware container WITHOUT GPU; no chip) -> <compare-dir>/<cell>/compare.json
  phase3d_report.py --selftest                    every criterion on synthetic pass / fail / incomplete data, the fingerprint tamper checks (no ROS, no docker, no chip)
  phase3d_report.py --crit-hash                   the three fingerprints of THIS file, the values written down at the pre-registration and the ones in the document (exit 3 if any differs)
  phase3d_report.py --verify-baselines            sha256 of the pinned TensorRT / reference run files under --logs-root (exit 4 if any differs or is missing)
  phase3d_report.py --pairs | --print-crit | --print-files | --print-baseline-pins
Exit codes: 0 report written (the verdict is IN the report, not in the exit code); 1 usage / missing or unreadable input; 3 fingerprint differs (REFUSED); 4 a pinned baseline file differs or is missing (REFUSED).
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REVISIONS = 1
PREREGISTERED_CRIT_SHA16 = "344f26d69517e02c"      # sha256 prefix of the CRIT block as written at the pre-registration (see crit_block_hash())
PREREGISTERED_LOGIC_SHA16 = "9340e7dbbb631a58"     # sha256 prefix of the FROZEN LOGIC block (see logic_block_hash())
PREREGISTERED_RUNTIME_SHA16 = "ccfafc9946d2fc0b"   # runtime_digest(): CRIT, the frozen constants and the source of the frozen functions as bound at run time
DOC_RELPATH = "docs/phase3/bevformer-criteria.md"      # the document that states the same three values (the tool reads it and refuses when it disagrees)
# the report side of the measurement chain (the matrix has its own list, phase3d_matrix.sh --print-files): what produces or reads a number of a gated criterion, plus the floors' provenance
CRITERIA_FILES = (
    "scripts/autoware/phase3d_report.py", "scripts/autoware/test_phase3d_report.py", "scripts/autoware/compare_bevformer.py", "scripts/autoware/compare_detections.py",
    "scripts/autoware/bevformer_compare.sh", "scripts/autoware/bevformer_floors.py", "scripts/autoware/bevformer_jpeg_sensitivity.py", "docs/phase3/bevformer-criteria.md",
)

# ---- THE PRE-REGISTERED CRITERIA: THE NUMBERS (change only by a new REVISION, see the header) -----------------------------------------------------------
CRIT = {
    "radius_m": 0.5,                    # primary radius of the card rule (the same as compare_bevformer.PROFILE primary_dist)
    "band_lo": 0.2,                     # the criterion band: boxes with score >= 0.2 (both nodes run at score_thre 0.1; the same as compare_bevformer.PROFILE crit_lo)
    "expected_outputs": 15,             # 16 key frames, the node publishes 15 sets (ApproximateTime hold-back)
    "margin_factor": 2.0,               # margin policy: the allowed deviation of TT from B32 is this many times the half-precision spread (B16 against B32) of the same bag
    "rate_loss_floor": 0.006,           # ... but a rate-type measure (recall, precision, label agreement) may always lose this much (the pair-orientation spread of the half-precision effect, 0.0056 on bag 090)
    "index_loss_floor": 0.02,           # worst output index: the smallest allowed loss (one object of the 47 to 57 per output index)
    "frame0_unmatched_max": 1,          # frame 0 alone (no history): at most this many objects of B32's band without a partner in TT, and of TT's band without a partner in B32
    "a1_factor_of_nominal": 1.5,        # a1: output period p99 <= this x the nominal input period (decision L10; the CenterPoint and BEVDet precedent)
    "a1_strict_factor": 1.2,            # the strict reading, REPORTED
    "nominal_input_period_ms": 500.07,  # the stamp period of the front camera of the 2 Hz bags
    "a3_missing_outputs": 0,            # outputs B32 publishes and TT does not: a lost set always counts
    "a4_rate_hz": 1.9,                  # mean output rate of every JPEG run >= this (95 % of the 2 Hz input)
    "b_twist_round_speed": 0.0005,      # b: the reply rounds velocity to 1 mm/s, so a box whose three B32 linear velocity components (vx, vy, vz) are all below this (half the resolution) is published with a zero twist by TT ...
    "b_twist_round_margin": 0.05,       # ... and the share of matched pairs that differ in "twist populated" may be at most B32's own share of such boxes plus this
    "c0_instrument_min": 0.99,          # instrument sanity: R against B32, card rule at the primary radius, recall and precision
    "p_request_rel": 1e-6,              # input parity: the request the node sent against the node's own numbers (intrinsics, sensor2lidar, ego pose), relative with +1 in the denominator
    "p_can_bus_rel": 1e-4,              # ... can_bus (the request's ego slots; the node's processed can_bus against the reference's), the limit of the design draft 10.5
    "p_lidar2img_rel": 1e-6,            # ... the sum of the 96 lidar2img entries of the node against the reference's, the limit of the design draft 10.5
    "p_ref_time_s": 2e-6,               # ... ref_time = the front stamp (the dump carries it as float seconds with 6 decimals)
    "p_tensor_frames": 2,               # ... float image tensors dumped for the first frames
    "p_tensor_bytes": 67829760,         # ... 1 x 6 x 3 x 736 x 1280 float32
    "floor_drift_tol": 0.0001,          # the in-session floors (B16 and R against B32) must equal the frozen ones within this, else a floor-relative PASS is UNDETERMINED
    "d_unparsed_max_share": 0.10,       # criterion d is INCOMPLETE when more than this share of the sampler lines is not parseable
    "jpeg_timeout_start_ms": 450,       # deadline rule, JPEG pass: the start value (the period 500.1 ms minus about 50 ms of host work) ...
    "jpeg_timeout_cap_ms": 700,         # ... raised in steps to 1.5 x the idle round trip p99 of the contract check but never above this cap (decision O1; L10's 750 ms output period budget)
    "jpeg_timeout_margin": 1.5,
    "deadline_step_ms": 50,
    "lossless_timeout_start_ms": 3000,  # deadline rule, lossless pass: this or 4 x the PNG level 1 round trip rounded up to 500 ms, whichever is larger
    "lossless_timeout_margin": 4.0,
    "lossless_step_ms": 500,
    "lossless_rate": 0.2,               # replay rate of the accuracy pass
    "jpeg_rate": 1.0,                   # replay rate of the rate pass (the 2 Hz of the bag)
    "png_level": 1,
    "jpeg_quality": 95,
    "score_thre": 0.1,                  # both backends of the accuracy comparison run at 0.1, the 0.2 band is applied offline
    "loaded_load_mean": 5.0,            # a run whose mean 1-minute load average is at least this ran on a loaded host (reported only)
}

# ==== FROZEN LOGIC BEGIN (every line down to the END marker is covered by the second hash)
GATED_CELLS = ("p019", "p090")
BAG_OF = {"p019": "019", "p090": "090"}
ACC_LOSSLESS = ("tt_lossless_1", "tt_lossless_2")
ACC_JPEG = ("tt_jpeg_1", "tt_jpeg_2")
ACC_ROLES = ACC_LOSSLESS + ACC_JPEG                  # the gated runs of the accurate profile, two per pass and bag
STOCK_ROLES = ("tt_now_jpeg_1",)                     # reported: ref_time_source=now (the stock timing)
FAST_ROLES = ("ttf_lossless_1", "ttf_jpeg_1")        # reported: the fast profile, one run per pass and bag (decision O4)
TT_ROLES = ACC_ROLES + STOCK_ROLES + FAST_ROLES
NUMERIC_ROLE = "tt_lossless_1"                       # every numeric agreement criterion uses run 1; run 2 is the repeat (reported, and a shadow evaluation says where it would disagree)
STOCK_LABELS = ("CAR", "TRUCK", "BICYCLE", "MOTORCYCLE", "PEDESTRIAN", "UNKNOWN")
STOCK_QOS = {"reliability": "1", "durability": "2", "history": "1", "depth": "1"}      # offered QoS of the stock node's output: reliable, volatile, keep last, depth 1
EXTRA_TOPICS_OK = ("/tensorrt_bevformer/debug/tt/encode_ms", "/tensorrt_bevformer/debug/tt/request_bytes", "/tensorrt_bevformer/debug/tt/roundtrip_ms", "/tensorrt_bevformer/debug/tt/server_total_ms")
B32_READING = ("b", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10")      # criteria whose numbers read the B32 run: not decidable when c0 says the baseline is anomalous
C_NAMES = ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10")
GATED_CRITERIA = ("a1", "a2", "a3", "a4", "b", "p", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "d", "e")
ORDER = {"PASS": 0, "UNDETERMINED": 1, "INCOMPLETE": 2, "FAIL": 3}
GUARDED = (TypeError, KeyError, ValueError, AttributeError, IndexError, ZeroDivisionError)
TT_FAIL_KEYS = ("no_reply", "detection_failed", "to_down", "probation_failed")
TT_FAIL_TEXTS = (("stream_restart", r"bevformer tt: stream restart"), ("warmup_failed", r"bevformer tt: warm-up failed"), ("stream_jump", r"bevformer tt: stream:"),
                 ("implausible_box", r"bevformer tt: \d+ implausible box"))
# every comparison B:A:kind (A = the baseline); phase3d_report.py compare hands exactly these to bevformer_compare.sh. Labels: b32 = TensorRT fp32 engine of the reconstructed ONNX (the gating baseline),
# b16 = the same ONNX as the fp16 engine, ref = the PyTorch fp32 CPU reference (NOT TensorRT), ref_j95 = the reference on JPEG q95 pixels, trt_now = the TensorRT cell with the stock timing (ref_time = now)
PAIRS = (
    ("ref", "b32", "cross"), ("b16", "b32", "cross"), ("ref", "b16", "other"), ("ref_j95", "ref", "other"),
    ("tt_lossless_1", "b32", "cross"), ("tt_lossless_1", "b16", "other"), ("tt_lossless_1", "ref", "other"), ("tt_lossless_2", "tt_lossless_1", "noise"), ("tt_lossless_2", "b32", "other"),
    ("tt_jpeg_1", "b32", "other"), ("tt_jpeg_1", "b16", "other"), ("tt_jpeg_1", "ref", "other"), ("tt_jpeg_1", "ref_j95", "other"), ("tt_jpeg_1", "tt_lossless_1", "other"),
    ("tt_jpeg_2", "tt_jpeg_1", "noise"), ("tt_jpeg_2", "b32", "other"),
    ("tt_now_jpeg_1", "trt_now", "other"), ("tt_now_jpeg_1", "tt_jpeg_1", "other"),
    ("ttf_lossless_1", "b32", "other"), ("ttf_lossless_1", "b16", "other"), ("ttf_lossless_1", "ref", "other"), ("ttf_lossless_1", "tt_lossless_1", "other"),
    ("ttf_jpeg_1", "b32", "other"), ("ttf_jpeg_1", "ttf_lossless_1", "other"),
)
E_PAIRS = (("tt_lossless_1", "b32"), ("tt_lossless_2", "b32"), ("tt_jpeg_1", "b32"), ("tt_jpeg_2", "b32"), ("ref", "b32"), ("b16", "b32"))
# where the baselines of one bag are (relative to --logs-root = $TTAW_HOME/logs/phase3d); {bag} is 019 or 090
BASELINE_DIRS = {"b32": "trt_front/p{bag}_fs_fp32_r1", "b16": "trt_front/p{bag}_fs_fp16_r1", "trt_now": "trt_front/p{bag}_now_fp32_r3", "ref": "ref_front/{bag}/lossless", "ref_j95": "ref_front/{bag}/jpeg_q95"}
# the TensorRT cells of the speed table (the front_stamp cells of docs/phase3/bevformer-floors.md section 5): rate 0.5 and real time, both engines
SPEED_CELLS = ("fs_fp32_r1", "fs_fp32_r2", "fs_fp32_r3", "fs_fp32_r4", "fs_fp32_r5", "fs_fp16_r1", "fs_fp16_r2", "fs_fp16_r3", "fs_fp32_rt1", "fs_fp32_rt2", "fs_fp16_rt1", "fs_fp16_rt2")
FLOOR_PAIR = "B16 vs B32"        # the half-precision spread: the TT-blind analogue of a reduced-precision implementation, A = B32 as in every TT comparison
# THE FROZEN FLOORS: measured TT-blind by bevformer_floors.py (logs/phase3d/floors_front/floors.json, tt_output_used false, chip_touched false; docs/phase3/bevformer-floors.md), card rule / matched pairs /
# per-output rows of compare_bevformer.py, band >= 0.2, 0.5 m. Per bag and pair (B vs A, A = B32 unless the name says otherwise). The thresholds are computed from "B16 vs B32"; "R vs B32" is the fp32-class
# context (reported tier) and the instrument sanity of c0; the in-session comparisons are a DRIFT CHECK of these numbers.
FROZEN_FLOORS = {
    "p019": {
        "B16 vs B32": {"recall": 0.99884, "precision": 0.998837, "score_p95": 0.03185, "centre_p95": 0.151604, "yaw_p95": 0.068923, "size_p95": 0.006873, "velocity_p95": 0.077518, "label_agreement": 0.998031, "frame0_recall": 1.0, "frame0_precision": 1.0, "index_min_recall": 0.983607, "index_min_precision": 0.982143},
        "R vs B32": {"recall": 1.0, "precision": 1.0, "score_p95": 0.004567, "centre_p95": 0.013685, "yaw_p95": 0.007537, "size_p95": 0.001084, "velocity_p95": 0.010316, "label_agreement": 1.0, "frame0_recall": 1.0, "frame0_precision": 1.0, "index_min_recall": 1.0, "index_min_precision": 1.0},
    },
    "p090": {
        "B16 vs B32": {"recall": 0.997143, "precision": 0.992877, "score_p95": 0.019451, "centre_p95": 0.138426, "yaw_p95": 0.022964, "size_p95": 0.004536, "velocity_p95": 0.046202, "label_agreement": 0.99597, "frame0_recall": 1.0, "frame0_precision": 1.0, "index_min_recall": 0.978261, "index_min_precision": 0.962963},
        "R vs B32": {"recall": 1.0, "precision": 1.0, "score_p95": 0.003412, "centre_p95": 0.011352, "yaw_p95": 0.002627, "size_p95": 0.000607, "velocity_p95": 0.003842, "label_agreement": 0.998675, "frame0_recall": 1.0, "frame0_precision": 1.0, "index_min_recall": 1.0, "index_min_precision": 1.0},
    },
}
# THE BASELINE PINS: sha256 of every TensorRT / reference run file the report reads (relative to --logs-root); the tool refuses to run when one differs (exit 4)
BASELINE_PINS = {
    "ref_front/019/jpeg_q95/detections_run.json": "27b8a1d6b1c21745a3c368526ed939ff044ed2f149ac7aaa72dfa5c0b3814de0",
    "ref_front/019/lossless/detections_run.json": "f6715f54b73d1c5a7f6121afc1ec96f3e7381c4d87f9690cde8e2adfeeeae2f8",
    "ref_front/019/lossless/ref_run_info.json": "46afd90d0038a50549d9072c739f8182446b4a77f39744a947a34822a2a1f2b6",
    "ref_front/090/jpeg_q95/detections_run.json": "4221283f53eb864228746b85c2f4ba6f001b1e7d99cdf58e7e50374a76a7ba3e",
    "ref_front/090/lossless/detections_run.json": "69f292227095a7006b538752a4175e98a04d7072e52ca7bb9ca32f0f3d35c886",
    "ref_front/090/lossless/ref_run_info.json": "1c3ef0beb5a92599b0791848d08acc0524404053d8a983c516384330e07dfee1",
    "trt_front/p019_fs_fp16_r1/bboxes.jsonl": "c0e5d59ca0bb2fa854e7c01f5eab38a3ab294e5ff827b94dc723f154f0f4524f",
    "trt_front/p019_fs_fp16_r1/loadavg.txt": "ecbee20829539ccd1a6f9e90c8dcc7d8edfaf20fc2a4b15301e6952afa97b0a3",
    "trt_front/p019_fs_fp16_r1/node.log": "ece19443f05455d0522a7aaab0d44939a86e734a999faad2a1d3750ee0faa612",
    "trt_front/p019_fs_fp16_r1/node_info.txt": "57b29530b58f814a53cf2d30c90190f99ec39b3a7542f6d4be10ccaa865de169",
    "trt_front/p019_fs_fp16_r1/replay_bag/metadata.yaml": "e311b6637e2a6ac23104ea16d00fbe910dc39498cdf36c7e947806719fdb39d7",
    "trt_front/p019_fs_fp16_r1/replay_bag/replay_bag_0.db3": "8ce03a313a8bf95ca5add5464752c73a447266d540727e690ad6e2cee79408bd",
    "trt_front/p019_fs_fp16_r1/run_meta.json": "8bf17fe7f18722a0a71ef25adea5acd1d916a21a27610041592a6f606c159d5b",
    "trt_front/p019_fs_fp16_r2/bboxes.jsonl": "f1227b86824f251b02bf5b90f208ae2e4f5c07c6866448846a1d6a26bec83a4b",
    "trt_front/p019_fs_fp16_r2/loadavg.txt": "d6fe8fb2b887f137bc9cd231fa6567b84ffbf91110b7237aba3cbdcb6d5c7683",
    "trt_front/p019_fs_fp16_r2/node.log": "2ed210cefc8e80456f0467fa09a0ad9dee2661714239fff597ea64346a07a83b",
    "trt_front/p019_fs_fp16_r3/bboxes.jsonl": "87a0449d9885a02948652d5d561bb3d36e07d6a00f60ea7e0a773dee380d35bc",
    "trt_front/p019_fs_fp16_r3/loadavg.txt": "a898b18570a83c736e5f673a1e3625e5bcdc811affc266e56930f091bedf767f",
    "trt_front/p019_fs_fp16_r3/node.log": "80ec3d097ee03802b434c81eea882414d50ad9e7c0044e4527db693958c77509",
    "trt_front/p019_fs_fp16_rt1/bboxes.jsonl": "14fbb47a850c96966787b4406c4ec2a0fc60a641349da493915524545b1ed48f",
    "trt_front/p019_fs_fp16_rt1/loadavg.txt": "5902939bf2f1d8b68553d9c45283fc26818dfc203c533330d8ca5cda4b65cdc1",
    "trt_front/p019_fs_fp16_rt1/node.log": "84115d673285d7daa20824b44029153ef6970a8849b133829677b84ef6ecc1b5",
    "trt_front/p019_fs_fp16_rt2/bboxes.jsonl": "9d2979107313cf2dce7d8e686ee056cb616feb8458d8a476229347604b634630",
    "trt_front/p019_fs_fp16_rt2/loadavg.txt": "74182012f224467557e43b722e86973347a911cd8eef8e2bc7166593d8ebf481",
    "trt_front/p019_fs_fp16_rt2/node.log": "7857983bfe960a25dae2d4baae19e14817f4817fe1f2f356b4febaeca122eefa",
    "trt_front/p019_fs_fp32_r1/bboxes.jsonl": "171601d6f0eabc929a95ee2157ff98a4eb2ac0221d13ea6376198745b5dac7fa",
    "trt_front/p019_fs_fp32_r1/loadavg.txt": "b4c901508ba09a5ef1bfb0349a86d6304a38834f1b9eb324f8668a6c2a9feb1b",
    "trt_front/p019_fs_fp32_r1/node.log": "3a6d6fda82a6f974cda4c00dbea67edd4f9b00107027ca7ee3da85d3ebc38230",
    "trt_front/p019_fs_fp32_r1/node_info.txt": "57b29530b58f814a53cf2d30c90190f99ec39b3a7542f6d4be10ccaa865de169",
    "trt_front/p019_fs_fp32_r1/replay_bag/metadata.yaml": "ba7d4fc1c0adc6aec2e57f7066c42f414d6dae48231e49b674e0974980c69b14",
    "trt_front/p019_fs_fp32_r1/replay_bag/replay_bag_0.db3": "4a117131088c9b266abd1b778fb7af4ed71d980e6f007a171cbe9dbc55340271",
    "trt_front/p019_fs_fp32_r1/run_meta.json": "247563cc7969c15a0b08f797959fc9750f1092b82b963866da98bf2442c08729",
    "trt_front/p019_fs_fp32_r2/bboxes.jsonl": "3dfcac498c180cf22cc1ddc1ee0ae32bc33eb854d9691d89a94500a1241ca1f0",
    "trt_front/p019_fs_fp32_r2/loadavg.txt": "913b5289103b6ec603ab17e82e7af169d84a5b6c39b325e21463d5abb6710f9b",
    "trt_front/p019_fs_fp32_r2/node.log": "e3703af1789283be085e9e7ed7538827ad958a0913e0f93f3105b4a9e2933436",
    "trt_front/p019_fs_fp32_r3/bboxes.jsonl": "b45170036b3132d912950b5b5f5de9f1686d7fe8493bee684d21e44ae97e1cc1",
    "trt_front/p019_fs_fp32_r3/loadavg.txt": "a89e3f73156d035151aa4494cad51e04e7d8da525bf1aa5aeb38ded747f9e872",
    "trt_front/p019_fs_fp32_r3/node.log": "a6c6a149f6bcd69ffe93d02d62bd46f3bb9d068f3d3a4affbdf7be22dfd410e2",
    "trt_front/p019_fs_fp32_r4/bboxes.jsonl": "1af7763f32b04695494128d87b7c4545e5a311b11bf623254d4948d4349d0ef5",
    "trt_front/p019_fs_fp32_r4/loadavg.txt": "1349bcd8d076ab31ec3a5ddd855730235d0df162af827299635e4bb5f8d5e987",
    "trt_front/p019_fs_fp32_r4/node.log": "48643a1311a4a6248f3e0c6e8cfc3fc13c751c78a10e050c9f47ecf2efc86e8d",
    "trt_front/p019_fs_fp32_r5/bboxes.jsonl": "7941966327b338bc37ad8a85224b06e2696ff8ce96d5beb8c0355ac3d1b4c562",
    "trt_front/p019_fs_fp32_r5/loadavg.txt": "1fdc77e4a9bef3d070b11e2fad33529054d1309edda717119b04c004b3a349af",
    "trt_front/p019_fs_fp32_r5/node.log": "f2646e8d8556174eae62be5cb82370ea14515b1e0808cd52c26981d882e78aff",
    "trt_front/p019_fs_fp32_rt1/bboxes.jsonl": "45252acb4feddb85856bce0d6e8b90a1ec7ea4f8bec7a71e08e1be5a64f4d84c",
    "trt_front/p019_fs_fp32_rt1/loadavg.txt": "7351106b86b4a8dec2bfd470855c9682e42223c5a88de6226d884e1cb5cb8cbe",
    "trt_front/p019_fs_fp32_rt1/node.log": "68209273044a103b134672ac38f9b5fd92f28f18de67915deb8e6287f0412b06",
    "trt_front/p019_fs_fp32_rt2/bboxes.jsonl": "3dc83514c7a806fc217c45e65db864ed81f8a15f0823299c045d6329b3911b57",
    "trt_front/p019_fs_fp32_rt2/loadavg.txt": "7ac06ddd4d25ff64b1eda951be59e9a7ea02568275a057bf12c32e5865d2fee2",
    "trt_front/p019_fs_fp32_rt2/node.log": "db678a9824263e03bf5469cee03d5a6eaddb280543c95a9b798524c8bcbf2868",
    "trt_front/p019_now_fp32_r3/bboxes.jsonl": "cee9ba5ae9697ef0f3edeef04dfd202c55616ac05e9301eee34de910799c2e91",
    "trt_front/p019_now_fp32_r3/replay_bag/metadata.yaml": "b83ab95ebda21204742e8b0e131101017c079fae1b0f66392c761be335d88853",
    "trt_front/p019_now_fp32_r3/replay_bag/replay_bag_0.db3": "b042b590d42bc0bc8105faee3f8ee58c47069c54c17c2bfd0b80f862be111877",
    "trt_front/p090_fs_fp16_r1/bboxes.jsonl": "490572affd2e9926153c4664ce6c3c552fef4f7687810ec7474c7b5b65b85f9d",
    "trt_front/p090_fs_fp16_r1/loadavg.txt": "568e19bf95bec3a70476dc9cfe27c1d4b002dfa448b3a5ffec131704d9399488",
    "trt_front/p090_fs_fp16_r1/node.log": "f8feb5c9c6f099f5a269230244563733cadf854cc2c797ee1f0a813d2d5c80d0",
    "trt_front/p090_fs_fp16_r1/node_info.txt": "57b29530b58f814a53cf2d30c90190f99ec39b3a7542f6d4be10ccaa865de169",
    "trt_front/p090_fs_fp16_r1/replay_bag/metadata.yaml": "29c66c6e225f4593333366bca1bb5977b95daabf7a4f3a364f9b9365f9f94bcf",
    "trt_front/p090_fs_fp16_r1/replay_bag/replay_bag_0.db3": "6b34d8a426f075f35d3641bd5e32a055c213078f52659fc27d659c602cbf1e1b",
    "trt_front/p090_fs_fp16_r1/run_meta.json": "8bf17fe7f18722a0a71ef25adea5acd1d916a21a27610041592a6f606c159d5b",
    "trt_front/p090_fs_fp16_r2/bboxes.jsonl": "5f6a1e83ab621538f6778ec33570b687f23272d93c4cf298076eb4cb173f0154",
    "trt_front/p090_fs_fp16_r2/loadavg.txt": "b35496f5987e182fd713e9422d870bc64bce5b6729cc2365a5e2b8a8133b1c06",
    "trt_front/p090_fs_fp16_r2/node.log": "fc546503f7aec98e9087995c090b31e8dcda726bdffafc3a42bec0e093d63c00",
    "trt_front/p090_fs_fp16_r3/bboxes.jsonl": "31e4ed91fddc05c905387f0e1c65e4196abfabe83160688bab4de4bab366e708",
    "trt_front/p090_fs_fp16_r3/loadavg.txt": "c1b9901ce68b758b235c99c6cc50762708afbac2535104c09c55d304dd5a3fa2",
    "trt_front/p090_fs_fp16_r3/node.log": "3dd2c691881215119f6b37fd880a9f01943a9d31de90c33fe120436fb29e89bd",
    "trt_front/p090_fs_fp16_rt1/bboxes.jsonl": "829fa03f283297c18db95befb21b5e6a0d1df74c7e13cac64ff25243f3df4b15",
    "trt_front/p090_fs_fp16_rt1/loadavg.txt": "770e86c6be4fe3a20306738f9121a5397e27c267d5c060c15bb7595243cc24de",
    "trt_front/p090_fs_fp16_rt1/node.log": "f697065e00d30505188351b0636ca370dcafada5ce7c3a81152a30ee87aee5f7",
    "trt_front/p090_fs_fp16_rt2/bboxes.jsonl": "d77efdf5b89d5ae419ff49d5647b1a0634d444341ef61aeeabb7ca4daa441b13",
    "trt_front/p090_fs_fp16_rt2/loadavg.txt": "e6447f6604b270688d6c983546bf2a2ddd42882ef64e10cb00b3e5c2763ab899",
    "trt_front/p090_fs_fp16_rt2/node.log": "3c0a8451462d06ef4cbffd72d199fe3ac3e265d347d3f0cb66a533c7c41abcbf",
    "trt_front/p090_fs_fp32_r1/bboxes.jsonl": "eea78278d39b5725b12f6452796ba957979dd477d4f85a278efb3f6881caa732",
    "trt_front/p090_fs_fp32_r1/loadavg.txt": "feb9927c851362314990fe61547a32e735d67734ea61a13abb5df24c184dd37b",
    "trt_front/p090_fs_fp32_r1/node.log": "1afd88517f3775908b4364cbef75b18609932d50f0c8185fb17213566ca366e8",
    "trt_front/p090_fs_fp32_r1/node_info.txt": "57b29530b58f814a53cf2d30c90190f99ec39b3a7542f6d4be10ccaa865de169",
    "trt_front/p090_fs_fp32_r1/replay_bag/metadata.yaml": "0a7ab0091aade4b8e1e1d2f25069f5022fcd49f51b53ecf1241cfec71808aefc",
    "trt_front/p090_fs_fp32_r1/replay_bag/replay_bag_0.db3": "cf254c374e9d91ca6e29688125bca84d913667c367aef0003c83564e7f459a66",
    "trt_front/p090_fs_fp32_r1/run_meta.json": "247563cc7969c15a0b08f797959fc9750f1092b82b963866da98bf2442c08729",
    "trt_front/p090_fs_fp32_r2/bboxes.jsonl": "4521cb161fece3afd46b9d857d5ed16ab3e63e6f996bbedc5d948e1635495f7e",
    "trt_front/p090_fs_fp32_r2/loadavg.txt": "225832d18e04d4ed98ac906e73556d39ec7adac5b2c251f66ac65b9c5f0f194b",
    "trt_front/p090_fs_fp32_r2/node.log": "d4c4262ae090929807f3467185c0bfce0cdcb0b4c7a177a633ba791ede10fabd",
    "trt_front/p090_fs_fp32_r3/bboxes.jsonl": "fd0be37520dbb119549330826785f21ab7f4db287a95092fb2f4ebdf7e799bcd",
    "trt_front/p090_fs_fp32_r3/loadavg.txt": "c4dd47e145b37589d843c3b5625df06dc2cdecf12a0ee57527e588750d005202",
    "trt_front/p090_fs_fp32_r3/node.log": "e5e9016cd3aaad57f2e06f8c48ff0a996ef771931950bbb1aecffb41f92e5fda",
    "trt_front/p090_fs_fp32_r4/bboxes.jsonl": "6434a662fe3d5a8e8e9d4b06bfe1014ba87a40e620dfde83c868d3ecb0940072",
    "trt_front/p090_fs_fp32_r4/loadavg.txt": "272514e8da88edf6fec6a67e588871e40c9363fab41b1008f3ecbe042d534577",
    "trt_front/p090_fs_fp32_r4/node.log": "eed26aff83bcc3cf1cf33f32be0997f017fe7e3777089267311e88f50b8f22bf",
    "trt_front/p090_fs_fp32_r5/bboxes.jsonl": "f3274a88d928d4c31b8a4b4c2062f059cde8221711bd02c59f456456ac43604a",
    "trt_front/p090_fs_fp32_r5/loadavg.txt": "488d01c716d56d383a277a897eaf1a48aa4a676c4332237b81f5f0520bad618b",
    "trt_front/p090_fs_fp32_r5/node.log": "a9f37b10a81cd59e8f6395e327ff57d81aa73644ab61cedeff46294effae84ae",
    "trt_front/p090_fs_fp32_rt1/bboxes.jsonl": "9826d50fb3b1219b5d1ce1b6112b463b9a8820d1fb388058c8829c54940f9f60",
    "trt_front/p090_fs_fp32_rt1/loadavg.txt": "eeecfc35fabe8a32f443c138645895dab5f02642c3dee35ee6f01d7ddc088f32",
    "trt_front/p090_fs_fp32_rt1/node.log": "9a6ff5c0b31615422f23469c6df3eb4544d1ebab12bbabbf6b82b2aa66da63d5",
    "trt_front/p090_fs_fp32_rt2/bboxes.jsonl": "dacd0c1f1f65735481597dab13e81726841da6d6b404e41d0fe950b8ed7a439a",
    "trt_front/p090_fs_fp32_rt2/loadavg.txt": "3f5c5fcd04c87ecfe3464266e0b902b2f6331477c7b38528d6532bcf6f913972",
    "trt_front/p090_fs_fp32_rt2/node.log": "baf03bbbffe847609c11b88720330f5b7fa4b5cd68861d28dfb9f6d653e32f4c",
    "trt_front/p090_now_fp32_r3/bboxes.jsonl": "9fbc2443482268bd422bf56c3bc9cf66b302450f574dbde98f0c41058d85f79b",
    "trt_front/p090_now_fp32_r3/replay_bag/metadata.yaml": "67cf7a827a5dd2b8e94b7bf72c6e0e15848c3c8c1b1637e8185e766061588717",
    "trt_front/p090_now_fp32_r3/replay_bag/replay_bag_0.db3": "61909cd575feb7443901a9c1f0bc87a6dca890a25ffe5bc96a74062f27cf6b6a",
}
# O1 (decision of the lead): the matrix may report the pre-registered cap as a numeric deviation of its own default; it is the pre-registered condition and not a departure from it
EXPECTED_NUMERIC_DEVIATIONS = (r"^--jpeg-cap-ms 700 instead of 450\b",)


def dkey(d):
    return "%g" % d


def pct(v, q):
    """The nearest-rank rule of compare_detections.pct (a test checks they are the same function on every input without NaN). A NaN in the input makes the order undefined (sorted() leaves it where it was and the
    selected rank is then a different value), so the result is NaN: a degenerate input is never a silent percentile, and every limit comparison with NaN is False (a FAIL)."""
    v = list(v)
    if any(x != x for x in v):
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def worst(statuses):
    statuses = [s if s in ORDER else "INCOMPLETE" for s in statuses]      # a status nobody foresaw is INCOMPLETE, it never vanishes from the worst-of
    return max(statuses, key=lambda s: ORDER[s]) if statuses else "INCOMPLETE"


def get_pair(compare, b, a):
    for c in (compare or {}).get("comparisons", []):
        if c.get("b") == b and c.get("a") == a:
            return c
    return None


def pct_of(stats, key="p95"):
    return None if not stats or not stats.get("n") else stats.get(key)


def load_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def read_bboxes(path):
    """The recorder's bboxes.jsonl (bevdet_recorder.py, reused): the output messages in arrival order with the receive wall time. None when the file cannot be read."""
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    m = json.loads(line)
                    if m.get("kind") == "objects":
                        out.append(m)
    except (OSError, ValueError):
        return None
    return out


def output_periods(msgs):
    """(periods in ms between the receive times of consecutive outputs in arrival order, the receive times)."""
    ts = [m["t_recv_wall"] for m in msgs if m.get("t_recv_wall") is not None]
    return [(b - a) * 1e3 for a, b in zip(ts, ts[1:])], ts


def slow_share(msgs):
    """Share of the boxes of a run whose three linear twist components (vx, vy, vz) are all below the rounding resolution of the TT reply (velocity is rounded to 1 mm/s): TT publishes a zero twist for them where
    the stock node publishes a tiny non-zero one. "twist populated" of compare_detections.py is `any(lin)` over x, y and z, so all three are read here (vz is 0 on every B32 box, so the result equals the
    vx, vy reading). The population is ALL boxes of the run (score >= 0.1): the format check of compare_detections.py runs on every primary-matched pair, not only on the band >= 0.2 (the pair counts
    of the floors' comparisons are 1547 of 1548 and 1509 of 1512 boxes, against 862 and 700 in the band). None when there is no box."""
    n = slow = 0
    for m in msgs or []:
        for o in m.get("objects") or []:
            n += 1
            slow += abs(o.get("vx", 0.0)) < CRIT["b_twist_round_speed"] and abs(o.get("vy", 0.0)) < CRIT["b_twist_round_speed"] and abs(o.get("vz", 0.0)) < CRIT["b_twist_round_speed"]
    return None if n == 0 else slow / n


def parse_publishers(text):
    """The publisher topics of `ros2 node info` (node_info.txt)."""
    out, on = set(), False
    for line in (text or "").splitlines():
        if re.match(r"^\s*Publishers:\s*$", line):
            on = True
            continue
        if on and re.match(r"^\s*\S.*:\s*$", line) and not line.startswith("    "):
            on = False
        if on:
            m = re.match(r"^\s+(/\S+):\s", line)
            if m:
                out.add(m.group(1))
    return out


def metrics(c):
    """The numbers of one comparison (B against A) from compare.json of compare_bevformer.py: the card rule at the primary radius (band >= 0.2), the differences of matched pairs, the label agreement and the per-output
    rows (frame 0, worst index). None when the pair is missing or A has no box >= 0.2. A B list without a box scores recall 0 and precision 0 (degenerate output is SCORED, not skipped)."""
    if c is None:
        return None
    k = dkey(CRIT["radius_m"])
    card = (c.get("card_rule_by_distance_m") or {}).get(k)
    if not card or not card.get("n_a"):
        return None
    recall, precision = card.get("recall"), card.get("precision")
    b_empty = not card.get("n_b")
    if b_empty:
        recall, precision = 0.0, 0.0
    if recall is None or precision is None:
        raise ValueError("card rule recall / precision missing")
    err = c.get("errors_matched_pairs_ge0.2") or {}
    size = [pct_of(err.get(n)) for n in ("length_rel", "width_rel", "height_rel")]
    bf = c.get("bevformer") or {}
    rows = []
    for r in bf.get("rows") or []:
        na, nb, ma, mb = r.get("n_a_crit"), r.get("n_b_crit"), r.get("m_a_crit@" + k), r.get("m_b_crit@" + k)
        if None in (na, nb, ma, mb):
            continue
        rows.append({"index": r.get("index"), "n_a": na, "n_b": nb, "unmatched_a": na - ma, "unmatched_b": nb - mb, "recall": None if not na else ma / na, "precision": None if not nb else mb / nb})
    f0 = next((x for x in rows if x["index"] == 0), None)
    rec = [x for x in rows if x["recall"] is not None]
    prc = [x for x in rows if x["precision"] is not None]
    wr = min(rec, key=lambda x: x["recall"]) if rec else None
    wp = min(prc, key=lambda x: x["precision"]) if prc else None
    strict = (c.get("strict_both_cut_at_0.2_by_distance_m") or {}).get(k) or {}
    one = (c.get("card_rule_by_distance_m") or {}).get("1") or {}
    allb = (((c.get("match_by_distance_m") or {}).get(k) or {}).get("all")) or {}
    disp = bf.get("common_displacement_b_minus_a_m") or {}
    fr = c.get("frames") or {}
    return {"recall": recall, "precision": precision, "n_a": card["n_a"], "n_b": card.get("n_b"), "b_empty": b_empty,
            "score_p95": pct_of(err.get("score")), "centre_p95": pct_of(err.get("center_bev_m")), "yaw_p95": pct_of(err.get("yaw_rad")), "size_p95": None if any(s is None for s in size) else (float("nan") if any(s != s for s in size) else max(size)),
            "velocity_p95": pct_of((bf.get("velocity_error_mps") or {}).get("ge0.2")), "label_agreement": (c.get("class_agreement_at_primary_dist") or {}).get("agreement"),
            "frame0": f0, "frame0_recall": None if f0 is None else (0.0 if b_empty else f0["recall"]), "frame0_precision": None if f0 is None else (0.0 if b_empty else f0["precision"]),
            "index_min_recall": None if wr is None else (0.0 if b_empty else wr["recall"]), "index_min_precision": None if wp is None else (0.0 if b_empty else wp["precision"]),
            "index_min_recall_at": None if wr is None else wr["index"], "index_min_precision_at": None if wp is None else wp["index"], "per_index": rows,
            "strict_recall": strict.get("recall"), "strict_precision": strict.get("precision"), "recall_1m": one.get("recall"), "precision_1m": one.get("precision"),
            "recall_all": allb.get("recall"), "precision_all": allb.get("precision"), "displacement_dx": disp.get("dx_abs_max_over_frames"), "displacement_dy": disp.get("dy_abs_max_over_frames"),
            "frames_paired": fr.get("paired"), "a_only": fr.get("a_only"), "b_only": fr.get("b_only"), "complete": bf.get("complete"), "n_pairs": (err.get("center_bev_m") or {}).get("n")}


def thresholds(cell, floors=None):
    """THE MARGIN POLICY (decision L11, written before any TT result): the allowed deviation of TT from B32 is margin_factor times the half-precision spread (B16 against B32) of the same bag; a rate-type measure
    may always lose rate_loss_floor, the worst output index index_loss_floor; frame 0 may lose frame0_unmatched_max objects on each side."""
    F = (floors or FROZEN_FLOORS)[cell][FLOOR_PAIR]
    M, Lr, Li = CRIT["margin_factor"], CRIT["rate_loss_floor"], CRIT["index_loss_floor"]
    return {"recall": 1.0 - max(M * (1.0 - F["recall"]), Lr), "precision": 1.0 - max(M * (1.0 - F["precision"]), Lr),
            "score_p95": M * F["score_p95"], "centre_p95": M * F["centre_p95"], "yaw_p95": M * F["yaw_p95"], "size_p95": M * F["size_p95"], "velocity_p95": M * F["velocity_p95"],
            "label_agreement": 1.0 - max(M * (1.0 - F["label_agreement"]), Lr), "frame0_unmatched_max": CRIT["frame0_unmatched_max"],
            "index_min_recall": 1.0 - max(M * (1.0 - F["index_min_recall"]), Li), "index_min_precision": 1.0 - max(M * (1.0 - F["index_min_precision"]), Li)}


def fnum(x, nd=6):
    return "-" if x is None else ("%." + str(nd) + "f") % x


def numeric_criteria(tt, thr):
    """c1..c10 for one TT lossless run against B32: {name: {status, value, limit, note}}. tt = metrics(); thr = thresholds(). A value that does not exist (no matched pair) FAILS."""
    out = {}

    def put(name, status, value, limit, note=""):
        out[name] = {"status": status, "value": value, "limit": limit, "note": note}

    def ge(name, v, t, what):
        put(name, "PASS" if v is not None and v >= t else "FAIL", v, ">= %s" % fnum(t), what + ("" if v is not None else " No value: FAIL."))

    def le(name, v, t, what):
        put(name, "PASS" if v is not None and v <= t else "FAIL", v, "<= %s" % fnum(t), what + ("" if v is not None else " No matched pair, so no value: FAIL."))
    deg = " TT LIST EMPTY (no box in any frame): scored as 0." if tt["b_empty"] else ""
    ge("c1", tt["recall"], thr["recall"], "card-rule recall at %g m of TT against B32 (band >= %g, same label)." % (CRIT["radius_m"], CRIT["band_lo"]) + deg)
    ge("c2", tt["precision"], thr["precision"], "card-rule precision." + deg)
    le("c3", tt["score_p95"], thr["score_p95"], "score difference p95 of matched pairs.")
    le("c4", tt["centre_p95"], thr["centre_p95"], "BEV centre difference p95 of matched pairs (m).")
    le("c5", tt["yaw_p95"], thr["yaw_p95"], "wrapped yaw difference p95 of matched pairs (rad): a yaw or heading convention error is invisible to the centre match.")
    le("c6", tt["size_p95"], thr["size_p95"], "relative size difference p95 (largest of x, y, z): a swapped or scaled dimension is invisible to the centre match.")
    le("c7", tt["velocity_p95"], thr["velocity_p95"], "velocity difference p95 (m/s, twist.linear x, y as the node publishes them).")
    ge("c8", tt["label_agreement"], thr["label_agreement"], "label agreement of class-agnostic matched pairs (TRUCK stands for four classes, UNKNOWN for two: a flip inside a group is invisible).")
    f0 = tt["frame0"]
    if f0 is None:
        put("c9", "INCOMPLETE", None, "unmatched <= %d on each side" % thr["frame0_unmatched_max"], "the comparison has no per-output rows (compare_bevformer.py block missing): frame 0 cannot be read.")
    else:
        ok = f0["unmatched_a"] <= thr["frame0_unmatched_max"] and f0["unmatched_b"] <= thr["frame0_unmatched_max"]
        put("c9", "PASS" if ok else "FAIL", [f0["unmatched_a"], f0["unmatched_b"], f0["n_a"], f0["n_b"]], "unmatched <= %d on each side" % thr["frame0_unmatched_max"],
            "frame 0 alone (no history, the per-frame numerics only): objects of B32's band without a partner in TT, of TT's band without a partner in B32, and the band sizes." + deg)
    if tt["index_min_recall"] is None or tt["index_min_precision"] is None:
        put("c10", "INCOMPLETE", None, "recall >= %s, precision >= %s" % (fnum(thr["index_min_recall"]), fnum(thr["index_min_precision"])), "the comparison has no per-output rows: the worst output index cannot be read.")
    else:
        ok = tt["index_min_recall"] >= thr["index_min_recall"] and tt["index_min_precision"] >= thr["index_min_precision"]
        put("c10", "PASS" if ok else "FAIL", [tt["index_min_recall"], tt["index_min_precision"], tt["index_min_recall_at"], tt["index_min_precision_at"]],
            "worst output index: recall >= %s, precision >= %s" % (fnum(thr["index_min_recall"]), fnum(thr["index_min_precision"])),
            "the worst single output index (band >= %g, %g m, one matching): [recall, precision, index of the worst recall, index of the worst precision]. The recurrent history makes each output depend on the one before." % (CRIT["band_lo"], CRIT["radius_m"]) + deg)
    return out


def floor_quantities(m):
    """The metrics of one comparison in the key space of FROZEN_FLOORS."""
    return {"recall": m["recall"], "precision": m["precision"], "score_p95": m["score_p95"], "centre_p95": m["centre_p95"], "yaw_p95": m["yaw_p95"], "size_p95": m["size_p95"],
            "velocity_p95": m["velocity_p95"], "label_agreement": m["label_agreement"], "frame0_recall": m["frame0_recall"], "frame0_precision": m["frame0_precision"],
            "index_min_recall": m["index_min_recall"], "index_min_precision": m["index_min_precision"]}


def floor_drift(frozen, live):
    """The in-session floor against the frozen one: the list of quantities that differ by more than floor_drift_tol (empty = the instrument reproduces the pre-registered floor). A missing or NaN value is a drift."""
    out = []
    for k, a in sorted((frozen or {}).items()):
        b = (live or {}).get(k)
        if b is None or not (abs(a - b) <= CRIT["floor_drift_tol"] + 1e-12):
            out.append("%s frozen %s, in session %s" % (k, fnum(a, 5), "-" if b is None else fnum(b, 5)))
    return out


def deadline_rule(contract):
    """The rule of docs/phase3/bevformer-matrix.md 1.2 with the constants of CRIT, decided once per profile from that profile's contract check BEFORE any replay. JPEG: the start value while 1.5 x the idle p99
    round trip is within it, raised in steps to 1.5 x p99, never above the cap (decision O1: 700 ms); lossless: the start value or 4 x the PNG level 1 round trip rounded up to 500 ms."""
    p99 = ((contract or {}).get("idle_roundtrip") or {}).get("p99_ms")
    png = (((contract or {}).get("transports") or {}).get("png1") or {}).get("client_ms")
    notes = []
    start, cap, mj, step = CRIT["jpeg_timeout_start_ms"], CRIT["jpeg_timeout_cap_ms"], CRIT["jpeg_timeout_margin"], CRIT["deadline_step_ms"]
    if p99 is None:
        j = start
        notes.append("no_idle_p99")
    else:
        need = int(math.ceil(mj * p99 / step - 1e-9)) * step
        if need <= start:
            j = start
        elif need <= cap:
            j = need
            notes.append("raised")
        else:
            j = cap
            notes.append("cap_binds")
    ls, ml, lstep = CRIT["lossless_timeout_start_ms"], CRIT["lossless_timeout_margin"], CRIT["lossless_step_ms"]
    if png is None:
        lo = ls
        notes.append("no_png")
    else:
        need = int(math.ceil(ml * png / lstep - 1e-9)) * lstep
        lo = ls if need <= ls else need
        if need > ls:
            notes.append("lossless_raised")
    return {"jpeg_timeout_ms": j, "lossless_timeout_ms": lo, "idle_p99_ms": p99, "png1_client_ms": png, "notes": notes,
            "jpeg_output_period_budget_reachable": None if p99 is None else mj * p99 <= cap}


RE_TWIST_POP = re.compile(r"^matched pairs: (\d+) of (\d+) differ in twist populated$")


def format_verdict(fmt_block, slow):
    """The tool's strict format identity with ONE tolerated difference, the matched-pair check "twist populated", whose differing share must not exceed `slow` + margin (the reply rounds velocity to 1 mm/s).
    Returns (ok, problems, twist_share). Every other difference (message type, frame_id, QoS, a field populated in one run and empty in the other, value sets) is a problem."""
    problems, share = [], 0.0
    for d in list((fmt_block or {}).get("differences") or []):
        m = RE_TWIST_POP.match(d)
        if m:
            share = int(m.group(1)) / max(1, int(m.group(2)))
        else:
            problems.append(d)
    if (fmt_block or {}).get("strict_identical") is None:
        problems.append("no strict verdict (a run without objects)")
    if slow is None:
        problems.append("no B32 bboxes.jsonl: the rounding allowance of twist populated cannot be computed")
    elif share > slow + CRIT["b_twist_round_margin"]:
        problems.append("%.1f %% of the matched pairs differ in twist populated, more than B32's own %.1f %% of boxes below the reply's 1 mm/s resolution + %.0f points" % (100 * share, 100 * slow, 100 * CRIT["b_twist_round_margin"]))
    return not problems, problems, share


def fail_lines(text):
    return {k: len(re.findall(p, text)) for k, p in TT_FAIL_TEXTS}


def run_info(session, run):
    d = os.path.join(session, run["dir"]) if run.get("dir") else None
    return d, (load_json(os.path.join(d, "replay_meta.json")) if d else None)


def node_log_text(d):
    """The node log up to the end of the play (before the shutdown)."""
    for name in ("node_log_at_end_of_play.txt", "node.log"):
        t = read_text(os.path.join(d, name)) if d else None
        if t is not None:
            return t
    return None


RE_APP_ENTRY = re.compile(r"^\d+\s*,\s*[^,]+(,\s*\S.*)?$")      # nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader: "1234, /usr/bin/python3, 800 MiB"


def parse_gpu_apps(text):
    """gpu_apps_host.txt: one line every 3 s "<epoch> apps: <pid, name, mem;...> | container_pids: <pid pid ...>". Returns (samples, offending, unparsed). A sample counts only when its apps field is `none` or every entry
    parses as "pid, name, memory": an error text of nvidia-smi in that field is NOT evidence of an idle GPU."""
    n, bad, unparsed = 0, [], 0
    for line in text.splitlines():
        m = re.match(r"^(\d+) apps: (.*?) \| container_pids: (.*)$", line)
        if not m:
            if line.strip():
                unparsed += 1
            continue
        entries = [a.strip() for a in m.group(2).split(";") if a.strip()]
        if entries and entries != ["none"] and not all(RE_APP_ENTRY.match(a) for a in entries):
            unparsed += 1
            continue
        n += 1
        pids = set(m.group(3).split())
        apps = {a.split(",")[0].strip() for a in entries if a != "none"}
        if apps & pids:
            bad.append(m.group(1))
    return n, bad, unparsed


def gpu_hidden(run_dir, meta):
    """Criterion d for one TT run: no GPU device nodes in the container, CUDA_VISIBLE_DEVICES set and empty, no CUDA error line in the node log, no compute pid of the container on the host GPU."""
    why, ok = [], True
    t = read_text(os.path.join(run_dir, "env_check.txt")) if run_dir else None
    if t is None:
        return "INCOMPLETE", ["no env_check.txt"]
    m = re.search(r"nvidia device nodes in the container: \[(.*)\]", t)
    if not m or m.group(1).strip():
        ok = False
        why.append("GPU device nodes in the container: [%s]" % (m.group(1) if m else "unknown"))
    m = re.search(r"CUDA_VISIBLE_DEVICES: \[(.*)\]", t)
    if not m or m.group(1) != "":
        ok = False
        why.append("CUDA_VISIBLE_DEVICES [%s] (must be set and empty)" % (m.group(1) if m else "unknown"))
    counts = (meta or {}).get("node_log_counts") or {}
    if counts.get("cuda_error", 0):
        ok = False
        why.append("%d CUDA error lines in the node log" % counts["cuda_error"])
    incomplete = False
    ga = read_text(os.path.join(run_dir, "gpu_apps_host.txt"))
    if ga is not None:
        n, bad, unparsed = parse_gpu_apps(ga)
        if n == 0 and unparsed:
            incomplete = True
            why.append("gpu_apps_host.txt has no parseable sample (%d unparsed lines: nvidia-smi error text?): the host-side evidence is missing" % unparsed)
        elif n == 0:
            ok = False
            why.append("gpu_apps_host.txt has no sample (the host-side sampler did not work)")
        elif bad:
            ok = False
            why.append("a compute process of the container's pids on the host GPU in %d of %d samples" % (len(bad), n))
        elif unparsed > CRIT["d_unparsed_max_share"] * (n + unparsed):
            incomplete = True
            why.append("%d of %d sampler lines are not parseable (nvidia-smi error text?): the host-side evidence is incomplete" % (unparsed, n + unparsed))
        elif not re.search(r"container_pids: (?!none)\d", ga):
            incomplete = True
            why.append("the container's pids were never seen in the %d host samples (docker top failed): the samples compare nothing" % n)
        else:
            why.append("%d host samples every 3 s: no compute pid of the container%s" % (n, "" if not unparsed else " (%d unparsed lines)" % unparsed))
    else:
        why.append("no gpu_apps_host.txt (the host-side sampler did not run)")
        ok = False
    return ("FAIL" if not ok else ("INCOMPLETE" if incomplete else "PASS")), why


def server_gpu_hidden(session, profile, fake):
    """The TT SERVER container of one profile is part of criterion d in a real session: its docker inspect must show no NVIDIA device or device request and the host samples of its pids no compute pid.
    None when the session is a rehearsal with a fake server (nothing to check)."""
    if fake:
        return None
    dev = load_json(os.path.join(session, "server", profile, "container_devices.json"))
    ga = read_text(os.path.join(session, "server", profile, "gpu_apps_server.txt"))
    tag = "server container %s" % profile
    if dev is None or ga is None:
        return "INCOMPLETE", "%s: no container_devices.json or gpu_apps_server.txt (the TT server container was not checked for a GPU)" % tag
    if "nvidia" in json.dumps(dev).lower():
        return "FAIL", "%s: an NVIDIA device or device request in its docker inspect: %s" % (tag, json.dumps(dev)[:200])
    n, bad, unparsed = parse_gpu_apps(ga)
    if n == 0:
        return "FAIL", "%s: no parseable host sample of its pids (%d unparsed lines)" % (tag, unparsed)
    if bad:
        return "FAIL", "%s: a compute process of the server's pids on the host GPU in %d of %d samples" % (tag, len(bad), n)
    if unparsed > CRIT["d_unparsed_max_share"] * (n + unparsed):
        return "INCOMPLETE", "%s: %d of %d sampler lines are not parseable" % (tag, unparsed, n + unparsed)
    if not re.search(r"container_pids: (?!none)\d", ga):
        return "INCOMPLETE", "%s: its pids were never seen (docker top failed): the samples compare nothing" % tag
    return "PASS", "%s: no NVIDIA device in its docker inspect, %d host samples of its pids, no compute pid" % (tag, n)


def tt_ready_seen(d, meta):
    """The TT node logged `bevformer tt: ready` (the warm-up request was answered): matrix_cell.json, else the node log."""
    mc = load_json(os.path.join(d, "matrix_cell.json")) if d else None
    if mc and mc.get("tt_ready_line_seen") is not None:
        return bool(mc["tt_ready_line_seen"])
    t = node_log_text(d)
    return None if t is None else bool(re.search(r"bevformer tt: ready", t))


def completeness(runs, compare, session, ctx):
    """Criterion e: RUN COMPLETENESS and non-degeneracy. FAIL when a run that feeds a criterion failed, died (a node that dies after its ready line is a failed run, no retry: decision O11) or lost outputs, or a
    comparison that feeds one paired fewer than all outputs; INCOMPLETE when the information needed to tell is missing; UNDETERMINED when B32 itself is degenerate; PASS otherwise."""
    problems, missing, rows_runs, rows_pairs = [], [], [], []
    runs_cmp = (compare or {}).get("runs", {})
    n_out = CRIT["expected_outputs"]
    for role in ACC_ROLES:
        r = runs.get(role)
        if r is None:
            missing.append("%s: no run" % role)
            continue
        d, meta = run_info(session, r)
        meta = meta or {}
        counts = meta.get("node_log_counts") or {}
        cr = runs_cmp.get(role) or {}
        failed = meta.get("failed")
        ready = tt_ready_seen(d, meta)
        rows_runs.append({"role": role, "status": r.get("status"), "attempt": r.get("attempt"), "frames_in": meta.get("frames_in"), "outputs": meta.get("outputs_recorded"), "expected": meta.get("expected_outputs"),
                          "process_died": counts.get("process_died"), "failed": (failed or {}).get("reason"), "duplicate_stamps": cr.get("duplicate_stamps_dropped"), "ready_line": ready})
        if r.get("status") == "bad_result":
            problems.append("%s: the run is recorded as bad_result (%s); a node that dies after its ready line is a failed run, never retried" % (role, r.get("reason") or "no reason recorded"))
        elif r.get("status") != "ok":
            missing.append("%s: run status %s" % (role, r.get("status")))
        if not meta:
            missing.append("%s: no replay_meta.json" % role)
            continue
        if failed:
            problems.append("%s: the run failed (rc %s, node failed: %s): %s" % (role, failed.get("rc"), "yes" if failed.get("sut") else "no", failed.get("reason")))
        if meta.get("node_log_counts") is None:
            missing.append("%s: no node_log_counts" % role)
        elif counts.get("process_died", 0):
            problems.append("%s: the node process died (%d 'process has died' lines)" % (role, counts["process_died"]))
        oo, fi = meta.get("outputs_recorded"), meta.get("frames_in")
        if not isinstance(fi, int) or fi <= 0:
            problems.append("%s: no frame went into the node (frames_in %s)" % (role, fi))
        elif oo != n_out or (meta.get("expected_outputs") not in (None, n_out)):
            problems.append("%s: %s outputs recorded (expected %s, the criteria want %d)" % (role, oo, meta.get("expected_outputs"), n_out))
        if ready is None:
            missing.append("%s: no matrix_cell.json or node log to tell whether the TT node logged 'bevformer tt: ready'" % role)
        elif not ready:
            problems.append("%s: the node never logged 'bevformer tt: ready' (the warm-up was not answered)" % role)
        if cr.get("duplicate_stamps_dropped"):
            problems.append("%s: %d duplicate stamps in the recording" % (role, cr["duplicate_stamps_dropped"]))
    for b, a in E_PAIRS:
        if b != "ref" and b != "b16" and b not in runs:
            continue
        p = get_pair(compare, b, a)
        if p is None:
            missing.append("no comparison %s against %s" % (b, a))
            continue
        fr, bf = p.get("frames") or {}, p.get("bevformer") or {}
        rows_pairs.append({"b": b, "a": a, "frames_paired": fr.get("paired"), "a_only": fr.get("a_only"), "b_only": fr.get("b_only"), "complete": bf.get("complete")})
        short = []
        if fr.get("paired") != n_out:
            short.append("%s of %d outputs paired" % (fr.get("paired"), n_out))
        if fr.get("a_only"):
            short.append("%d outputs only in %s" % (fr["a_only"], a))
        if fr.get("b_only"):
            short.append("%d outputs only in %s" % (fr["b_only"], b))
        if bf.get("complete") is not True and not short:
            short.append("the per-output-index check says the pair is not complete")
        if short:
            problems.append("%s against %s: %s" % (b, a, ", ".join(short)))
    p50 = ((runs_cmp.get("b32") or {}).get("objects_per_frame") or {}).get("p50")
    degenerate = p50 is not None and p50 < 2
    if not any(r in runs for r in ACC_ROLES):
        status, note = "INCOMPLETE", "no accurate TT run"
    elif problems:
        status, note = "FAIL", "; ".join(problems[:6]) + (" (+%d more)" % (len(problems) - 6) if len(problems) > 6 else "")
    elif missing:
        status, note = "INCOMPLETE", "; ".join(missing[:6])
    elif degenerate:
        status, note = "UNDETERMINED", "B32 publishes a median of %s objects per frame (< 2): the cell compares nothing" % p50
    else:
        status, note = "PASS", "every gated run ok, %d outputs each, ready line seen, no dead node, no duplicate; every comparison paired all outputs" % n_out
    return status, note, {"runs": rows_runs, "pairs": rows_pairs, "problems": problems, "missing": missing}


def rel(x, y):
    """Relative difference with +1 in the denominator. A NaN (in either number) is an infinite difference: max() and `>` would drop a NaN silently and let a degenerate dump pass."""
    r = abs(x - y) / (abs(x) + 1.0)
    return float("inf") if r != r else r


def parity_check(d, b32_stamps, ref_frames):
    """Criterion p for one lossless run: the node's parity dump (its stock host path, the request without image bytes, the first float image tensors). (1) 15 dumps, indexed 0..14, whose front stamps are B32's output
    stamps; ref_time = the front stamp; (2) the request carries the node's numbers (intrinsics, sensor2lidar, ego pose, the dynamics in the can_bus slots), one stream id, never a reset; (3) the node's processed
    can_bus, use_prev_bev and lidar2img (sum of the 96 entries) equal the independent PyTorch reference's inputs for the same frame; (4) the float image tensors of the first frames have the right size.
    Returns (status, problems, missing, worst) with worst = the largest relative differences."""
    problems, missing = [], []
    worst = {"request": 0.0, "can_bus_slots": 0.0, "can_bus_vs_ref": 0.0, "lidar2img_sum_vs_ref": 0.0}
    pdir = os.path.join(d, "parity") if d else None
    if not pdir or not os.path.isdir(pdir):
        return "INCOMPLETE", [], ["no parity directory (the parity dump did not run)"], worst
    n_out = CRIT["expected_outputs"]
    files = sorted(f for f in os.listdir(pdir) if re.match(r"^frame_\d{4}\.json$", f))
    if len(files) != n_out:
        problems.append("%d parity dumps (expected %d)" % (len(files), n_out))
    if ref_frames is None:
        missing.append("no reference run info (ref_run_info.json): the inputs cannot be compared with the reference's")
    if b32_stamps is None:
        missing.append("no B32 output stamps")
    stream_ids = set()
    for k, f in enumerate(files):
        dump = load_json(os.path.join(pdir, f))
        if dump is None:
            problems.append("%s unreadable" % f)
            continue
        try:
            if dump.get("index") != k:
                problems.append("%s: index %s (expected %d)" % (f, dump.get("index"), k))
            if b32_stamps is not None and k < len(b32_stamps) and dump.get("front_stamp_ns") != b32_stamps[k]:
                problems.append("%s: front stamp %s is not B32's output stamp %s" % (f, dump.get("front_stamp_ns"), b32_stamps[k]))
            if not (abs(dump["ref_time_s"] - dump["front_stamp_ns"] / 1e9) <= CRIT["p_ref_time_s"]):      # written so that a NaN is a problem too
                problems.append("%s: ref_time %.6f is not the front stamp %.6f (ref_time_source is not front_stamp)" % (f, dump["ref_time_s"], dump["front_stamp_ns"] / 1e9))
            req = dump["request"]
            cams = ((req.get("calibration") or {}).get("cameras")) or {}
            for c in dump["cameras"]:
                rc = cams.get(c["name"])
                if rc is None:
                    problems.append("%s: camera %s is not in the request" % (f, c["name"]))
                    continue
                k_req = [v for row in rc["intrinsics"] for v in row]
                t_rot = [v for row in rc["T_ref_from_camera"][:3] for v in row[:3]]
                t_tr = [row[3] for row in rc["T_ref_from_camera"][:3]]
                for a, b in list(zip(c["k"], k_req)) + list(zip(c["sensor2lidar_rotation"], t_rot)) + list(zip(c["sensor2lidar_translation"], t_tr)):
                    worst["request"] = max(worst["request"], rel(a, b))
            ego = req["ego"]
            slots = list(ego["accel"]) + list(ego["rotation_rate"]) + list(ego["velocity"])
            for a, b in zip(dump["can_bus_message"][7:16], slots):
                worst["can_bus_slots"] = max(worst["can_bus_slots"], rel(a, b))
            tw = req["stream"]["T_world_from_ego"]
            for a, b in list(zip(dump["ego_translation"], tw["translation"])) + list(zip(dump["ego_rotation_wxyz"], tw["rotation_wxyz"])):
                worst["request"] = max(worst["request"], rel(a, b))
            stream_ids.add(req["stream"]["id"])
            if req["stream"].get("reset"):
                problems.append("%s: reset true on a production request" % f)
            if ref_frames is not None and k < len(ref_frames):
                rf = ref_frames[k]
                if dump["use_prev_bev"] != rf["use_prev_bev"]:
                    problems.append("%s: use_prev_bev %s, the reference has %s" % (f, dump["use_prev_bev"], rf["use_prev_bev"]))
                for a, b in zip(dump["can_bus_processed"], rf["can_bus_step"]):
                    worst["can_bus_vs_ref"] = max(worst["can_bus_vs_ref"], rel(a, b))
                worst["lidar2img_sum_vs_ref"] = max(worst["lidar2img_sum_vs_ref"], rel(sum(dump["lidar2img"]), rf["lidar2img_sum"]))
        except GUARDED as e:
            problems.append("%s: could not be read (%s: %s)" % (f, type(e).__name__, e))
    if len(stream_ids) > 1:
        problems.append("more than one stream id in the dumps: %s" % sorted(stream_ids)[:3])
    for key, lim, what in (("request", CRIT["p_request_rel"], "the request against the node's own numbers"), ("can_bus_slots", CRIT["p_can_bus_rel"], "the request's ego slots against the node's can_bus message"),
                           ("can_bus_vs_ref", CRIT["p_can_bus_rel"], "the node's processed can_bus against the reference's"), ("lidar2img_sum_vs_ref", CRIT["p_lidar2img_rel"], "the node's lidar2img sum against the reference's")):
        if worst[key] > lim:
            problems.append("%s: worst relative difference %.2e exceeds %.0e" % (what, worst[key], lim))
    tens = sorted(f for f in os.listdir(pdir) if re.match(r"^frame_\d{4}\.img\.f32$", f))
    if len(tens) < CRIT["p_tensor_frames"]:
        problems.append("%d float image tensors (expected at least %d)" % (len(tens), CRIT["p_tensor_frames"]))
    for f in tens:
        if os.path.getsize(os.path.join(pdir, f)) != CRIT["p_tensor_bytes"]:
            problems.append("%s has %d bytes (expected %d)" % (f, os.path.getsize(os.path.join(pdir, f)), CRIT["p_tensor_bytes"]))
    return ("FAIL" if problems else ("INCOMPLETE" if missing else "PASS")), problems, missing, worst


def contract_criterion(contract):
    """Criterion k (session level): the contract check of the ACCURATE profile, the first client of the real server, has no FAIL."""
    if contract is None:
        return {"status": "INCOMPLETE", "value": None, "limit": "0 FAIL", "note": "no contract.json of the accurate profile (the contract check did not run or was not copied into the session)"}
    failed, warned, kind = contract.get("failed"), contract.get("warned"), contract.get("kind")
    n = len(contract.get("checks") or [])
    if not isinstance(failed, int) or n == 0:
        return {"status": "INCOMPLETE", "value": None, "limit": "0 FAIL", "note": "contract.json has no check rows"}
    note = "%d checks, %d FAIL, %s WARN, server kind %s" % (n, failed, warned, kind)
    if kind != "chip":
        note += ": NOT the chip (a rehearsal or a stand-in): the device and numerics checks were only WARN"
    return {"status": "PASS" if failed == 0 else "FAIL", "value": [n, failed, warned], "limit": "0 FAIL of all checks", "note": note}


def conditions_check(session, man, settings, decisions, contract_acc, cell_runs):
    """The pre-registered CONDITIONS of the session (not criteria: a departure changes the headline, never a status): the numbers of settings.json, the deadline rule applied to the real contract check, and the
    parameters each gated run actually ran with (matrix_cell.json)."""
    notes = []
    st = settings or {}
    for key, want in (("lossless_rate", CRIT["lossless_rate"]), ("jpeg_rate", CRIT["jpeg_rate"]), ("png_level", CRIT["png_level"]), ("jpeg_quality", CRIT["jpeg_quality"]), ("score_thre", CRIT["score_thre"])):
        if key in st and st[key] != want:
            notes.append("settings.json %s is %s, the pre-registered value is %s" % (key, st[key], want))
    acc = (decisions or {}).get("accurate") or {}
    if acc:
        cons = acc.get("constants") or {}
        for key, want in (("jpeg_start_ms", CRIT["jpeg_timeout_start_ms"]), ("jpeg_cap_ms", CRIT["jpeg_timeout_cap_ms"]), ("jpeg_margin", CRIT["jpeg_timeout_margin"]), ("step_ms", CRIT["deadline_step_ms"]),
                          ("lossless_start_ms", CRIT["lossless_timeout_start_ms"]), ("lossless_margin", CRIT["lossless_timeout_margin"])):
            if key in cons and cons[key] != want:
                notes.append("deadline decision constant %s is %s, the pre-registered value is %s (decision O1: cap %d ms)" % (key, cons[key], want, CRIT["jpeg_timeout_cap_ms"]))
        if contract_acc is not None:
            rule = deadline_rule(contract_acc)
            if acc.get("jpeg_timeout_ms") != rule["jpeg_timeout_ms"]:
                notes.append("the JPEG deadline used (%s ms) is not what the pre-registered rule gives for the contract check's idle p99 (%s ms)" % (acc.get("jpeg_timeout_ms"), rule["jpeg_timeout_ms"]))
            if acc.get("lossless_timeout_ms") != rule["lossless_timeout_ms"]:
                notes.append("the lossless deadline used (%s ms) is not what the rule gives (%s ms)" % (acc.get("lossless_timeout_ms"), rule["lossless_timeout_ms"]))
    for cell, runs in sorted((cell_runs or {}).items()):
        for role in ACC_ROLES:
            r = runs.get(role)
            mc = load_json(os.path.join(session, r["dir"], "matrix_cell.json")) if r and r.get("dir") else None
            if mc is None:
                continue
            lossless = role in ACC_LOSSLESS
            want = {"profile": "accurate", "pass": "lossless" if lossless else "jpeg", "image_format": "png" if lossless else "jpeg", "ref_time_source": "front_stamp",
                    "rate": CRIT["lossless_rate"] if lossless else CRIT["jpeg_rate"], "gated": True, "parity_dump": lossless,
                    "png_compression": CRIT["png_level"] if lossless else None, "jpeg_quality": None if lossless else CRIT["jpeg_quality"]}
            for key, w in want.items():
                if key in mc and mc[key] != w:
                    notes.append("%s/%s ran with %s = %s, the pre-registered value is %s" % (cell, role, key, mc[key], w))
            dec_ms = acc.get("lossless_timeout_ms" if lossless else "jpeg_timeout_ms")
            if dec_ms is not None and mc.get("timeout_ms") is not None and mc["timeout_ms"] != dec_ms:
                notes.append("%s/%s ran with deadline %s ms, the decided deadline is %s ms" % (cell, role, mc["timeout_ms"], dec_ms))
    return notes


def evaluate_cell(cell, runs, compare, session, ctx, floors=None):
    """runs: {role: {"dir", "status", "attempt"...}} of one bag; compare: the compare.json of the bag (compare_bevformer.py through bevformer_compare.sh); ctx: what the baselines give, read by the caller from the
    pinned files: b32_stamps (sorted output stamps), b32_slow_share, b32_publishers, ref_frames. floors: None = FROZEN_FLOORS (the selftest injects its own to exercise the formulas)."""
    floors = FROZEN_FLOORS if floors is None else floors
    ctx = ctx or {}
    res = {"cell": cell, "gated": cell in GATED_CELLS, "criteria": {}, "reported": {}, "thresholds": {}, "floor_drift": {}, "margins": {}}
    C = res["criteria"]
    runs_cmp = (compare or {}).get("runs", {})

    def crit(name, status, value=None, limit=None, note=""):
        C[name] = {"status": status, "value": value, "limit": limit, "note": note}

    def guarded(names, fn):
        """One group of criteria. A number that is missing or malformed in a way nobody foresaw is a FAIL with the reason, never an exception that ends the report."""
        try:
            fn()
        except GUARDED as e:
            for k in names:
                if k not in C:
                    crit(k, "FAIL", note="could not be evaluated (%s: %s): counted as FAIL" % (type(e).__name__, e))

    def have(role):
        r = runs.get(role)
        return r is not None and r.get("status") in ("ok", "bad_result")

    def pair(b, a):
        return get_pair(compare, b, a)

    def mt(b, a):
        return metrics(pair(b, a))

    # ---- a: rate and lost sets (JPEG pass at 2 Hz, accurate profile, BOTH runs) ----
    def group_a():
        jr = [r for r in ACC_JPEG if have(r)]
        if not jr:
            for k in ("a1", "a3", "a4"):
                crit(k, "INCOMPLETE", note="the JPEG pass of the accurate profile did not run")
            return
        limit = CRIT["a1_factor_of_nominal"] * CRIT["nominal_input_period_ms"]
        strict = CRIT["a1_strict_factor"] * CRIT["nominal_input_period_ms"]
        v1, v3, v4, s1, s3, s4, strict_rows = [], [], [], [], [], [], {}
        for r in jr:
            msgs = read_bboxes(os.path.join(session, runs[r]["dir"], "bboxes.jsonl"))
            periods, ts = output_periods(msgs) if msgs is not None else ([], [])
            if msgs is None:
                v1.append(None)
                v4.append(None)
                s1.append("INCOMPLETE")
                s4.append("INCOMPLETE")
            elif len(ts) < 2:
                v1.append(None)
                v4.append(0.0)
                s1.append("FAIL")
                s4.append("FAIL")
            else:
                p99 = pct(periods, 0.99)
                rate = (len(ts) - 1) / (ts[-1] - ts[0]) if ts[-1] > ts[0] else 0.0
                v1.append(p99)
                v4.append(rate)
                s1.append("PASS" if p99 <= limit else "FAIL")
                s4.append("PASS" if rate >= CRIT["a4_rate_hz"] else "FAIL")
                strict_rows[r] = {"p99_ms": p99, "within_strict": p99 <= strict}
            p = pair(r, "b32")
            ao = None if p is None else (p.get("frames") or {}).get("a_only")
            v3.append(ao)
            s3.append("INCOMPLETE" if ao is None else ("PASS" if ao <= CRIT["a3_missing_outputs"] else "FAIL"))
        res["reported"]["a1_strict_reading"] = {"limit_ms": strict, "runs": strict_rows}
        absent = [r for r in ACC_JPEG if r not in jr]      # the JPEG repeat is part of the criteria (stability): a missing run is INCOMPLETE, never a silent PASS
        if absent:
            s1.append("INCOMPLETE")
            s3.append("INCOMPLETE")
            s4.append("INCOMPLETE")
        miss = (" MISSING JPEG run(s): %s (INCOMPLETE)." % ", ".join(absent)) if absent else ""
        crit("a1", worst(s1), v1, "<= %s ms (%g x the %g ms input period; every JPEG run)" % (fnum(limit, 3), CRIT["a1_factor_of_nominal"], CRIT["nominal_input_period_ms"]), "output period p99 from the receive times: " + ", ".join(jr) + "." + miss)
        crit("a3", worst(s3), v3, "<= %d" % CRIT["a3_missing_outputs"], "outputs B32 publishes and TT does not (A-only), every JPEG run; a lost set always counts (no first-output excuse)." + miss)
        crit("a4", worst(s4), v4, ">= %g Hz" % CRIT["a4_rate_hz"], "mean output rate from the receive times, every JPEG run." + miss)
    guarded(("a1", "a3", "a4"), group_a)

    # ---- a2: no client failure line in any accurate TT node log ----
    def group_a2():
        bad, missing = [], []
        present = [r for r in ACC_ROLES if r in runs]
        for role in present:
            d, meta = run_info(session, runs[role])
            counts = (meta or {}).get("node_log_counts")
            text = node_log_text(d)
            if counts is None or text is None:
                missing.append(role)
                continue
            n = {k: counts.get(k, 0) for k in TT_FAIL_KEYS}
            n.update(fail_lines(text))
            tot = sum(n.values())
            if tot:
                bad.append("%s: %d (%s)" % (role, tot, ", ".join("%s %d" % (k, v) for k, v in n.items() if v)))
        if not present:
            crit("a2", "INCOMPLETE", note="no accurate TT run")
        else:
            crit("a2", "FAIL" if bad else ("INCOMPLETE" if missing else "PASS"), len(bad), "0 lines in every accurate TT run",
                 "; ".join(bad) or ("no node log or log counts for " + ", ".join(missing) if missing else "no_reply, detection failed, -> Down, probation failed, stream restart, warm-up failed, stream jump, implausible box left out: all 0 in %d runs" % len(present)))
    guarded(("a2",), group_a2)

    # ---- b: format identity with the stock node's messages, every accurate run ----
    def group_b():
        ps = [(r, pair(r, "b32")) for r in ACC_ROLES if have(r)]
        if not ps:
            crit("b", "INCOMPLETE", note="no accurate TT run")
            return
        if any(p is None for _r, p in ps) or not (compare or {}).get("runs", {}).get("b32"):
            crit("b", "INCOMPLETE", note="no comparison of an accurate TT run against B32, or no B32 run")
            return
        slow = ctx.get("b32_slow_share")
        res["reported"]["b32_slow_share"] = slow
        problems, missing, shares = [], [], {}
        b32_qos = (runs_cmp.get("b32") or {}).get("offered_qos")
        for r, p in ps:
            ok, probs, share = format_verdict(p.get("format"), slow)
            shares[r] = share
            problems += ["%s: %s" % (r, x) for x in probs[:3]]
            bf = p.get("bevformer") or {}
            vd = bf.get("verdicts") or {}
            for key, text in (("frame_id_is_LIDAR_TOP", "header.frame_id is not LIDAR_TOP in both runs"), ("existence_probability_zero_everywhere", "existence_probability is not 0 on every object"),
                              ("has_twist_false_everywhere", "has_twist is set on some object")):
                if vd.get(key) is not True:
                    problems.append("%s: %s" % (r, text))
            labels = set(((bf.get("run_facts") or {}).get("b") or {}).get("labels") or {})
            if labels - set(STOCK_LABELS):
                problems.append("%s: published labels outside the stock set: %s" % (r, sorted(labels - set(STOCK_LABELS))))
            fr = p.get("frames") or {}
            if fr.get("paired") != CRIT["expected_outputs"] or fr.get("a_only") or fr.get("b_only"):
                problems.append("%s: header stamps are not B32's (the front camera stamp of the set): %s paired, %s only in B32, %s only in TT" % (r, fr.get("paired"), fr.get("a_only"), fr.get("b_only")))
            prof = ((p.get("format") or {}).get("b_profile")) or {}
            if prof.get("stamps_non_decreasing") is False:
                problems.append("%s: header stamps are not non-decreasing" % r)
            qos = (runs_cmp.get(r) or {}).get("offered_qos")
            if qos is None or b32_qos is None:
                missing.append("%s: offered QoS not readable from the bag metadata" % r)
            elif qos != STOCK_QOS or qos != b32_qos:
                problems.append("%s: offered QoS %s differs from the stock node's %s" % (r, json.dumps(qos, sort_keys=True), json.dumps(STOCK_QOS, sort_keys=True)))
            d, _m = run_info(session, runs[r])
            pubs = parse_publishers(read_text(os.path.join(d, "node_info.txt"))) if d else set()
            b32p = ctx.get("b32_publishers")
            if not pubs or b32p is None:
                missing.append("%s: no node_info.txt (or no B32 one): the published topics cannot be listed" % r)
            else:
                extra, lacking = pubs - b32p - set(EXTRA_TOPICS_OK), b32p - pubs
                if extra:
                    problems.append("%s: extra topics other than debug/tt: %s" % (r, sorted(extra)))
                if lacking:
                    problems.append("%s: the stock node's topics %s are not published" % (r, sorted(lacking)))
        res["reported"]["twist_populated_differing_share"] = shares
        crit("b", "FAIL" if problems else ("INCOMPLETE" if missing else "PASS"), [round(v, 4) for v in shares.values()],
             "stock messages: type, frame_id LIDAR_TOP, stamp = the front stamp (15 of 15 paired), QoS reliable / volatile / keep last 1, existence_probability 0, labels within the stock six, only debug/tt topics added; `twist populated` of matched pairs <= B32's share of boxes below 0.5 mm/s (%s) + %g" % (
                 "-" if slow is None else "%.3f" % slow, CRIT["b_twist_round_margin"]),
             "; ".join((problems + missing)[:6]) or "type, frame_id, stamps, QoS, field population, labels and topics as the stock node's; twist-populated differences (the reply's 1 mm/s rounding) %s" % json.dumps({k: round(v, 4) for k, v in shares.items()}))
    guarded(("b",), group_b)

    # ---- p: input parity, both lossless runs ----
    def group_p():
        present = [r for r in ACC_LOSSLESS if have(r)]
        if not present:
            crit("p", "INCOMPLETE", note="no accurate lossless run")
            return
        stat, notes, worst_all = [], [], {}
        for r in ACC_LOSSLESS:
            if r not in present:
                stat.append("INCOMPLETE")
                notes.append("%s: no run" % r)
                continue
            d, _m = run_info(session, runs[r])
            s, probs, miss, w = parity_check(d, ctx.get("b32_stamps"), ctx.get("ref_frames"))
            stat.append(s)
            notes.append("%s: %s%s" % (r, s, (" (%s)" % "; ".join((probs + miss)[:3])) if (probs or miss) else ""))
            worst_all[r] = {k: float("%.3g" % v) for k, v in w.items()}
        res["reported"]["parity_worst"] = worst_all
        crit("p", worst(stat), worst_all, "request = the node's numbers (%.0e), can_bus %.0e and lidar2img %.0e against the reference, use_prev_bev equal, ref_time = front stamp, 15 dumps, %d float tensors" % (
            CRIT["p_request_rel"], CRIT["p_can_bus_rel"], CRIT["p_lidar2img_rel"], CRIT["p_tensor_frames"]), "; ".join(notes))
    guarded(("p",), group_p)

    # ---- c0: the instruments agree (not a TT result: a baseline that is off makes the cell UNDETERMINED) ----
    def group_c0():
        ref = mt("ref", "b32")
        res["reported"]["ref_vs_b32"] = ref
        if ref is None:
            crit("c0", "INCOMPLETE", note="no R against B32 comparison (the instrument check)")
            return
        ok = ref["recall"] >= CRIT["c0_instrument_min"] and ref["precision"] >= CRIT["c0_instrument_min"]
        crit("c0", "PASS" if ok else "UNDETERMINED", [ref["recall"], ref["precision"]], ">= %g (R against B32, card rule)" % CRIT["c0_instrument_min"],
             "recall and precision of the PyTorch fp32 reference against B32" + ("" if ok else ": the baseline or the reference is anomalous, the TT numbers below do not mean what they should"))
    guarded(("c0",), group_c0)

    # ---- c1..c10: lossless pass against B32, thresholds from the FROZEN half-precision spread (the in-session comparisons are the drift check) ----
    def group_c():
        thr = thresholds(cell, floors)
        res["thresholds"] = thr
        tt = mt(NUMERIC_ROLE, "b32")
        res["tt_lossless_vs_b32"] = tt
        if tt is None:
            why = "the lossless TT pass against B32 (pair missing, or B32 has no box >= %g)" % CRIT["band_lo"]
            for k in C_NAMES:
                crit(k, "INCOMPLETE" if (not have(NUMERIC_ROLE) or pair(NUMERIC_ROLE, "b32") is None) else "UNDETERMINED", note="no pair: " + why)
            return
        for k, v in numeric_criteria(tt, thr).items():
            C[k] = v
        res["margins"] = {"c1": tt["recall"] - thr["recall"], "c2": tt["precision"] - thr["precision"], "c3": thr["score_p95"] - (tt["score_p95"] if tt["score_p95"] is not None else float("inf")),
                          "c4": thr["centre_p95"] - (tt["centre_p95"] if tt["centre_p95"] is not None else float("inf")), "c8": tt["label_agreement"] - thr["label_agreement"] if tt["label_agreement"] is not None else None}
        # the drift check of the frozen floors and the in-session floors
        drift, live_missing = [], []
        for name, b, a in ((FLOOR_PAIR, "b16", "b32"), ("R vs B32", "ref", "b32")):
            live = mt(b, a)
            if live is None:
                if name == FLOOR_PAIR:
                    live_missing.append(name)
                else:
                    res["floor_drift"]["NOT CHECKED"] = res["floor_drift"].get("NOT CHECKED", []) + [name]
                continue
            dr = floor_drift(floors[cell][name], floor_quantities(live))
            res["floor_drift"][name] = dr
            if name == FLOOR_PAIR:      # only the pair the thresholds are computed from gates; R against B32 is the instrument check (c0) and a column of the tables
                drift += ["%s: %s" % (name, x) for x in dr]
        if live_missing:
            res["floor_drift"]["NOT CHECKED"] = live_missing + res["floor_drift"].get("NOT CHECKED", [])
        for k in C_NAMES:
            if C[k]["status"] == "PASS" and drift:
                C[k] = dict(C[k], status="UNDETERMINED", note="FLOOR DRIFT (the in-session floors differ from the frozen ones: %s): the PASS is not claimed. " % "; ".join(drift[:3]) + C[k]["note"])
            elif C[k]["status"] == "PASS" and live_missing:
                C[k] = dict(C[k], status="INCOMPLETE", note="NO IN-SESSION FLOOR (%s is missing, so the drift check of the frozen floors could not be made): the PASS is not claimed. " % ", ".join(live_missing) + C[k]["note"])
        # the repeat (run 2) evaluated the same way: where it would disagree with run 1 is a finding, never a change of the verdict
        tt2 = mt("tt_lossless_2", "b32")
        if tt2 is not None:
            nc2 = numeric_criteria(tt2, thr)
            res["reported"]["repeat_shadow"] = {k: nc2[k]["status"] for k in C_NAMES}
            res["reported"]["repeat_disagrees"] = [k for k in C_NAMES if nc2[k]["status"] != numeric_criteria(tt, thr)[k]["status"]]
            res["reported"]["repeat_values"] = {"run1": floor_quantities(tt), "run2": floor_quantities(tt2)}
    guarded(C_NAMES, group_c)

    # ---- d: GPU hidden, every TT run of the cell (every profile and pass) and the server containers (added by the caller: session level) ----
    def group_d():
        stat, notes = [], []
        for role in TT_ROLES:
            if role not in runs:
                continue
            d, meta = run_info(session, runs[role])
            s, why = gpu_hidden(d, meta) if d else ("INCOMPLETE", ["no run directory"])
            stat.append(s)
            notes.append("%s: %s (%s)" % (role, s, "; ".join(why)))
        crit("d", worst(stat) if stat else "INCOMPLETE", len(stat), "every TT run GPU-free (and, session level, every TT server container)", "; ".join(notes) or "no TT run")
    guarded(("d",), group_d)

    # ---- e: run completeness ----
    def group_e():
        status, note, details = completeness(runs, compare, session, ctx)
        res["completeness"] = details
        crit("e", status, len(details["problems"]), "0 problems: every gated run ok, %d outputs each, all comparisons paired all outputs" % CRIT["expected_outputs"], note)
    guarded(("e",), group_e)

    # ---- an anomalous baseline cannot be the reference of a verdict: what reads B32 is UNDETERMINED, a FAIL can come only from criteria that do not read B32 ----
    if C.get("c0", {}).get("status") == "UNDETERMINED":
        for k in B32_READING:
            if k in C and C[k]["status"] in ("PASS", "FAIL"):
                C[k] = dict(C[k], status="UNDETERMINED", note="BASELINE ANOMALOUS (c0 UNDETERMINED): this criterion reads B32, it was %s before this rule. " % C[k]["status"] + (C[k]["note"] or ""))
    return res


def cell_verdict(res):
    return worst([res["criteria"].get(k, {"status": "INCOMPLETE"})["status"] for k in GATED_CRITERIA])


def exit_verdict(cells, contract_c):
    """The worst of every gated cell present and of k. A gated cell that is missing from the manifest makes the verdict INCOMPLETE at best, but a FAIL that exists is never hidden by it."""
    gated = [cells[c]["verdict"] for c in GATED_CELLS if c in cells]
    w = worst(gated + [contract_c["status"]])
    if len(gated) < len(GATED_CELLS):
        return "FAIL" if w == "FAIL" else "INCOMPLETE"
    return w


NUMERIC_DEVIATION = "[numeric] "      # the matrix writes this prefix for every departure that changes a number, a deadline, a rate, an instrument or the way a result is chosen


def numeric_deviations(deviations):
    out = []
    for d in deviations:
        if not d.startswith(NUMERIC_DEVIATION):
            continue
        body = d[len(NUMERIC_DEVIATION):]
        if any(re.search(p, body) for p in EXPECTED_NUMERIC_DEVIATIONS):
            continue      # the pre-registered condition itself (decision O1), not a departure from it
        out.append(body)
    return out


def headline(verdict, cells, kc, deviations, conditions=()):
    """The words printed for the exit verdict. A PASS is only 'within the pre-registered margin of the half-precision TensorRT spread'; a numeric deviation or a departure from the pre-registered conditions makes
    either verdict 'NOT UNDER PRE-REGISTERED CONDITIONS'."""
    nd = numeric_deviations(deviations) + list(conditions)
    if nd:
        return "%s (NOT UNDER PRE-REGISTERED CONDITIONS: %s)" % (verdict, "; ".join(nd)[:700])
    if verdict == "PASS":
        return "PASS (within the pre-registered margin of the half-precision TensorRT spread; see section 8 of docs/phase3/bevformer-criteria.md for what that does not mean)"
    return verdict
# ==== FROZEN LOGIC END


def crit_block_hash(source_text):
    """sha256 (hex, first 16 characters) of the text from the line `CRIT = {` up to and including the first `}` that ends a line: the block of the pre-registered numbers."""
    a = source_text.index("\nCRIT = {\n") + 1          # the line that starts the block (not a mention of it inside the header text)
    b = source_text.index("}\n", a) + 2
    return hashlib.sha256(source_text[a:b].encode("utf-8")).hexdigest()[:16]


def logic_block_hash(source_text):
    """sha256 prefix of every line between the two marker comment lines (the markers themselves included)."""
    a = source_text.index("\n# ==== FROZEN LOGIC " + "BEGIN") + 1
    end = "\n# ==== FROZEN LOGIC " + "END"
    b = source_text.index(end, a) + len(end)
    return hashlib.sha256(source_text[a:b].encode("utf-8")).hexdigest()[:16]


RUNTIME_FUNCS = ("dkey", "pct", "worst", "get_pair", "pct_of", "load_json", "read_text", "read_bboxes", "output_periods", "slow_share", "parse_publishers", "metrics", "thresholds", "fnum", "numeric_criteria", "floor_quantities", "floor_drift",
                 "deadline_rule", "format_verdict", "fail_lines", "run_info", "node_log_text", "parse_gpu_apps", "gpu_hidden", "server_gpu_hidden", "tt_ready_seen", "completeness", "rel", "parity_check",
                 "contract_criterion", "conditions_check", "evaluate_cell", "cell_verdict", "exit_verdict", "numeric_deviations", "headline")
RUNTIME_CONSTS = ("GATED_CELLS", "BAG_OF", "ACC_ROLES", "STOCK_ROLES", "FAST_ROLES", "TT_ROLES", "NUMERIC_ROLE", "STOCK_LABELS", "STOCK_QOS", "EXTRA_TOPICS_OK", "B32_READING", "C_NAMES", "GATED_CRITERIA", "ORDER",
                  "TT_FAIL_KEYS", "TT_FAIL_TEXTS", "PAIRS", "E_PAIRS", "BASELINE_DIRS", "SPEED_CELLS", "FLOOR_PAIR", "FROZEN_FLOORS", "BASELINE_PINS", "EXPECTED_NUMERIC_DEVIATIONS", "NUMERIC_DEVIATION")


def runtime_digest():
    """sha256 prefix of what is IN FORCE when the report runs: CRIT, the frozen constants and the source of the frozen functions as they are bound in this module now. The two block hashes read the TEXT of the file,
    so a redefinition after the END marker (`CRIT["margin_factor"] = 9`, a second `def thresholds`) leaves them unchanged; this digest does not. None when the source cannot be read."""
    import inspect
    try:
        h = hashlib.sha256()
        h.update(json.dumps({"CRIT": CRIT, "RE_TWIST_POP": RE_TWIST_POP.pattern, "RE_APP_ENTRY": RE_APP_ENTRY.pattern, **{k: globals()[k] for k in RUNTIME_CONSTS}}, sort_keys=True, default=list).encode("utf-8"))
        for n in RUNTIME_FUNCS:
            h.update(inspect.getsource(globals()[n]).encode("utf-8"))
        return h.hexdigest()[:16]
    except (OSError, TypeError, KeyError):
        return None


def own_hashes():
    try:
        with open(os.path.abspath(__file__), encoding="utf-8") as fh:
            t = fh.read()
        return crit_block_hash(t), logic_block_hash(t)
    except (OSError, ValueError):
        return None, None


def repo_root():
    return os.environ.get("TTAW_P3D_REPO") or os.path.abspath(os.path.join(HERE, "..", ".."))


def documented_fingerprints(doc_text):
    """The three values the criteria document states: lines `CRIT fingerprint: `<16 hex>``, `FROZEN LOGIC fingerprint: `...``, `runtime digest: `...``."""
    out = {}
    for key, pat in (("crit", r"CRIT fingerprint: `([0-9a-f]{16})`"), ("logic", r"FROZEN LOGIC fingerprint: `([0-9a-f]{16})`"), ("runtime", r"runtime digest: `([0-9a-f]{16})`")):
        m = re.search(pat, doc_text or "")
        out[key] = m.group(1) if m else None
    return out


def fingerprint_check(doc_path=None):
    """The fingerprint of THIS tool against the constants written at the pre-registration and against the criteria document. ok is False (and the tool refuses to print a verdict) when any differs or the document
    cannot be read."""
    ch, lh = own_hashes()
    rd = runtime_digest()
    pre = {"crit": PREREGISTERED_CRIT_SHA16, "logic": PREREGISTERED_LOGIC_SHA16, "runtime": PREREGISTERED_RUNTIME_SHA16}
    now = {"crit": ch, "logic": lh, "runtime": rd}
    dp = doc_path or os.path.join(repo_root(), DOC_RELPATH)
    text = read_text(dp)
    doc = documented_fingerprints(text) if text is not None else {"crit": None, "logic": None, "runtime": None}
    reasons = []
    for k in ("crit", "logic", "runtime"):
        if now[k] is None:
            reasons.append("the %s fingerprint of the tool cannot be computed" % k)
        elif now[k] != pre[k]:
            reasons.append("%s fingerprint of the tool %s differs from the constant written at the pre-registration %s" % (k, now[k], pre[k]))
    if text is None:
        reasons.append("the criteria document %s cannot be read" % dp)
    else:
        for k in ("crit", "logic", "runtime"):
            if doc[k] is None:
                reasons.append("the criteria document does not state the %s fingerprint" % k)
            elif doc[k] != now[k]:
                reasons.append("%s fingerprint of the tool %s differs from the one in the criteria document %s" % (k, now[k], doc[k]))
    return {"ok": not reasons, "now": now, "preregistered": pre, "documented": doc, "doc_path": dp, "reasons": reasons}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_baselines(logs_root):
    """The pinned TensorRT and reference run files under logs_root: (number checked, problems). A missing file and a differing sha256 are problems."""
    problems, n = [], 0
    for rel_path, want in sorted(BASELINE_PINS.items()):
        p = os.path.join(logs_root, rel_path)
        if not os.path.isfile(p):
            problems.append("missing: %s" % rel_path)
            continue
        n += 1
        got = sha256_file(p)
        if got != want:
            problems.append("sha256 differs: %s (pinned %s..., found %s...)" % (rel_path, want[:12], got[:12]))
    return n, problems


def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


# ----------------------------------------------------------------------------------------------------------------- reported (not gated): speed, repeat, localisation, tables
def tstats(values, nd=1):
    """n, min, median, p95, p99, max, mean of a list (p95 and p99 by the nearest-rank rule of pct)."""
    v = sorted(float(x) for x in values if x is not None)
    if not v:
        return {"n": 0}
    return {"n": len(v), "min": round(v[0], nd), "median": round(statistics.median(v), nd), "p95": round(pct(v, .95), nd), "p99": round(pct(v, .99), nd), "max": round(v[-1], nd), "mean": round(statistics.mean(v), nd)}


def tcell(s, keys=("median", "p95", "p99", "max"), nd=1):
    return " / ".join(fmt(s.get(k), nd) for k in keys) if s and s.get("n") else "-"


def loadavg_mean(d):
    v = []
    t = read_text(os.path.join(d, "loadavg.txt")) if d else None
    for line in (t or "").splitlines():
        p = line.split()
        if len(p) >= 2:
            try:
                v.append(float(p[1]))
            except ValueError:
                pass
    return round(statistics.mean(v), 1) if v else None


def read_debug(path):
    """debug.jsonl of bevformer_debug_recorder.py: {name: [(value, recv_wall)]} in arrival order (the k-th value of every name belongs to the k-th output)."""
    out = collections.defaultdict(list)
    t = read_text(path)
    for line in (t or "").splitlines():
        line = line.strip()
        if line:
            try:
                m = json.loads(line)
                out[m["name"]].append((m["data"], m.get("recv_wall")))
            except (ValueError, KeyError):
                pass
    return dict(out)


def read_images(path):
    out = []
    t = read_text(path)
    for line in (t or "").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def release_latency(msgs, imgs, window_ns=250_000_000):
    """Per output: the receive time of the output minus the receive time of the LAST image of its own set (ms). The ApproximateTime queue holds a set back until a later message arrives, so about one period of this is
    not the callback (docs/phase3/bevdet-baseline.md); it is the same measure for TensorRT and TT cells."""
    by_cam = collections.defaultdict(list)
    for i in imgs:
        if i.get("stamp_ns") is not None and i.get("t_recv_wall") is not None:
            by_cam[i["cam"]].append(i)
    out = []
    for m in msgs:
        arr = []
        for lst in by_cam.values():
            c = [i for i in lst if abs(i["stamp_ns"] - m["stamp_ns"]) <= window_ns]
            if c:
                arr.append(min(c, key=lambda i: abs(i["stamp_ns"] - m["stamp_ns"]))["t_recv_wall"])
        out.append(None if not arr or m.get("t_recv_wall") is None else (m["t_recv_wall"] - max(arr)) * 1e3)
    return out


LOG_RE = re.compile(r"\[(\d+\.\d+)\] \[tensorrt_bevformer\]: (.*?)\s*$")


def node_frames(log_text):
    """The TensorRT node's per-frame timing from its log: pre_ms, trt_ms, callback_ms = the time from the start of the callback to the end of the decode (the reconstruction of docs/phase3/bevformer-baseline.md 6)."""
    out, cur = [], {}
    for line in (log_text or "").splitlines():
        m = LOG_RE.search(line)
        if not m:
            continue
        t, msg = float(m.group(1)), m.group(2)
        mm = re.match(r"Pre-processing : (\d+) ms", msg)
        if mm:
            cur = {"pre_ms": float(mm.group(1)), "t_pre": t}
            continue
        mm = re.match(r"TRT Engine : ([0-9.]+) ms", msg)
        if mm and cur:
            cur["trt_ms"] = float(mm.group(1))
            continue
        mm = re.match(r"Detections: (\d+)", msg)
        if mm and cur:
            cur["callback_ms"] = (t - cur["t_pre"]) * 1e3 + cur["pre_ms"]
            out.append(cur)
            cur = {}
    return out


def speed_row(kind, label, d, wall_rate):
    """One row of the speed table from a run directory: output periods, release latency, and the node's own timing (TensorRT: the callback and engine time from its log; TT: the node's debug topics, encode + round trip
    and the server's total). The TensorRT callback (TF lookup to the end of the decode) and the TT request chain (encode + round trip) are NOT the same measure: the table says so."""
    msgs = read_bboxes(os.path.join(d, "bboxes.jsonl")) or []
    periods, ts = output_periods(msgs)
    row = {"kind": kind, "label": label, "outputs": len(msgs), "load_mean": loadavg_mean(d), "period": tstats(periods), "release": tstats(release_latency(msgs, read_images(os.path.join(d, "images.jsonl"))), 1),
           "wall_period_ms": CRIT["nominal_input_period_ms"] / wall_rate}
    row["regime"] = None if row["load_mean"] is None else ("loaded" if row["load_mean"] >= CRIT["loaded_load_mean"] else "idle")
    if kind == "TensorRT":
        fr = node_frames(read_text(os.path.join(d, "node.log")))
        cb = [f["callback_ms"] for f in fr if "callback_ms" in f]
        eng = [f["trt_ms"] for f in fr[1:] if "trt_ms" in f]
        row.update({"first_ms": None if not cb else round(cb[0], 1), "later": tstats(cb[1:]), "engine_later": tstats(eng, 2),
                    "over_period": sum(1 for v in cb if v > row["wall_period_ms"]), "chain_note": "TensorRT callback = TF lookup to the end of the decode (node log)",
                    "_raw": {"later": cb[1:], "first": None if not cb else cb[0], "engine": eng}})
    else:
        dbg = read_debug(os.path.join(d, "debug.jsonl"))
        enc, rt, sv = [v for v, _t in dbg.get("encode_ms", [])], [v for v, _t in dbg.get("roundtrip_ms", [])], [v for v, _t in dbg.get("server_total_ms", [])]
        chain = [a + b for a, b in zip(enc, rt)]
        row.update({"first_ms": None if not chain else round(chain[0], 1), "later": tstats(chain[1:]), "engine_later": tstats(sv[1:], 1), "roundtrip_later": tstats(rt[1:]), "encode_later": tstats(enc[1:]),
                    "over_period": sum(1 for v in chain if v > row["wall_period_ms"]), "chain_note": "TT request chain = node encode + round trip (debug topics), a LOWER BOUND of the node's callback"})
    return row


def parse_access_times(text):
    """Epoch seconds of the `POST /predict` lines of server_access.log (docker logs --timestamps: RFC 3339 with nanoseconds, UTC): the server's log line marks the RESPONSE, not the arrival."""
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(\.\d+)?Z .*\"POST /predict[^\"]*\" (\d{3})", line)
        if m:
            t = datetime.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)), tzinfo=datetime.timezone.utc).timestamp()
            out.append((t + (float(m.group(7)) if m.group(7) else 0.0), int(m.group(8))))
    return out


def localise_late_outputs(d, limit_ms, lost_indices=()):
    """For every output whose period after its predecessor exceeds limit_ms (and for every lost set): where the extra time sits, from the node's debug values (encode, round trip, server total), the release latency
    and the server's access log (decision L12). The k-th debug value belongs to the k-th output; the server's log time is compared with the node's receive time per run (the offset is not a constant: O15)."""
    msgs = read_bboxes(os.path.join(d, "bboxes.jsonl")) or []
    periods, _ts = output_periods(msgs)
    rel_lat = release_latency(msgs, read_images(os.path.join(d, "images.jsonl")))
    dbg = read_debug(os.path.join(d, "debug.jsonl"))
    acc = [t for t, code in parse_access_times(read_text(os.path.join(d, "server_access.log"))) if code == 200]
    n = len(msgs)

    def med(v):
        v = [x for x in v if x is not None]
        return statistics.median(v) if v else None
    enc, rt, sv = [v for v, _t in dbg.get("encode_ms", [])], [v for v, _t in dbg.get("roundtrip_ms", [])], [v for v, _t in dbg.get("server_total_ms", [])]
    rwall = [t for _v, t in dbg.get("roundtrip_ms", [])]
    offs = []
    if len(acc) >= len(rwall) > 0 and all(t is not None for t in rwall):
        tail = acc[-len(rwall):]
        offs = [r - a for r, a in zip(rwall, tail)]
    base = {"encode": med(enc), "roundtrip": med(rt), "server": med(sv), "release": med(rel_lat), "offset_s": med(offs)}
    rows = []
    for k, p in enumerate(periods, start=1):      # period k is between output k-1 and output k
        if p <= limit_ms:
            continue

        def at(v, i):
            return v[i] if i < len(v) else None
        row = {"output_index": k, "period_ms": round(p, 1), "release_ms": None if rel_lat[k] is None else round(rel_lat[k], 1), "previous_release_ms": None if rel_lat[k - 1] is None else round(rel_lat[k - 1], 1),
               "encode_ms": at(enc, k), "roundtrip_ms": at(rt, k), "server_total_ms": at(sv, k), "previous_roundtrip_ms": at(rt, k - 1), "typical": base}
        ex_out = None if rel_lat[k] is None or base["release"] is None else rel_lat[k] - base["release"]
        stages = {}
        if row["encode_ms"] is not None and base["encode"] is not None:
            stages["node encode"] = row["encode_ms"] - base["encode"]
        if row["server_total_ms"] is not None and base["server"] is not None:
            stages["inside the server"] = row["server_total_ms"] - base["server"]
        if row["roundtrip_ms"] is not None and row["server_total_ms"] is not None and base["roundtrip"] is not None and base["server"] is not None:
            stages["transfer and client (round trip minus server)"] = (row["roundtrip_ms"] - row["server_total_ms"]) - (base["roundtrip"] - base["server"])
        if offs and k < len(offs) and base["offset_s"] is not None:
            row["access_log_offset_deviation_ms"] = round((offs[k] - base["offset_s"]) * 1e3, 1)
        row["stage_excess_ms"] = {s: round(v, 1) for s, v in stages.items()}
        if ex_out is not None:
            known = sum(max(v, 0.0) for v in stages.values())
            if stages:
                top = max(stages.items(), key=lambda kv: kv[1])
                row["where"] = top[0] if top[1] > 0.5 * max(ex_out, 1.0) else "outside the node's request chain (TF wait, executor, publish) or in the input"
            else:
                row["where"] = "no debug values for this output: not locatable"
            row["unexplained_excess_ms"] = round(ex_out - known, 1)
        else:
            row["where"] = "no image arrival data for this output: not locatable"
        rows.append(row)
    lost = [{"output_index": i, "where": "no output at this index (a set was lost): its request has no debug values; see the node log lines of the run"} for i in lost_indices]
    return {"outputs": n, "late": rows, "lost": lost, "access_log_posts": len(acc), "typical": base}


def bit_equal_runs(d1, d2):
    """Whether two runs published the same objects in the same order with every recorded field equal (bboxes.jsonl). (frames paired, frames equal, frames only in one)."""
    keys = ("label", "score", "cls_prob", "x", "y", "z", "qx", "qy", "qz", "qw", "l", "w", "h", "vx", "vy", "vz", "wz", "has_twist", "orient_av", "n_cls")

    def frames(d):
        out = {}
        for m in read_bboxes(os.path.join(d, "bboxes.jsonl")) or []:
            out.setdefault(m["stamp_ns"], [tuple(o.get(k) for k in keys) for o in m["objects"]])
        return out
    a, b = frames(d1), frames(d2)
    both = sorted(set(a) & set(b))
    return {"paired": len(both), "equal": sum(1 for s in both if a[s] == b[s]), "only_in_one": len(set(a) ^ set(b))}


def agreement_row(m):
    if m is None:
        return None
    return {k: m[k] for k in ("recall", "precision", "score_p95", "centre_p95", "yaw_p95", "size_p95", "velocity_p95", "label_agreement", "frame0_recall", "frame0_precision", "index_min_recall", "index_min_precision",
                              "recall_1m", "precision_1m", "strict_recall", "strict_precision", "recall_all", "precision_all", "displacement_dx", "displacement_dy", "frames_paired", "a_only", "b_only", "n_a", "n_b")}


def reported_cell(cell, runs, compare, session, ctx, logs_root, res):
    """Everything REPORTED, never gated, of one bag: the agreement tables (TT accurate / fast against B32, B16, R), the repeat, the JPEG effect, the stock-timing cells, the fast profile's own floor, the debug topics,
    the localisation of late outputs, the speed table, the host load. Written into res['comparison'] and res['reported']."""
    R = res["reported"]
    runs_cmp = (compare or {}).get("runs", {})

    def mt(b, a):
        try:
            return metrics(get_pair(compare, b, a))
        except GUARDED:
            return None
    comp = {"baselines": {"b32": "TensorRT fp32 engine of the reconstructed ONNX (the gating baseline)", "b16": "TensorRT fp16 engine of the same ONNX (what a stock deployment runs)",
                          "ref": "PyTorch fp32 CPU reference of the TT package (NOT TensorRT)"}, "agreement": {}, "floors_tt_blind": {}}
    for row_name, role in (("TT accurate (lossless pass)", "tt_lossless_1"), ("TT fast (lossless pass)", "ttf_lossless_1")):
        comp["agreement"][row_name] = {col: agreement_row(mt(role, col)) for col in ("b32", "b16", "ref")}
    comp["floors_tt_blind"] = {"R vs B32 (fp32 class)": agreement_row(mt("ref", "b32")), "B16 vs B32 (half precision; the gate's spread)": agreement_row(mt("b16", "b32")), "R vs B16": agreement_row(mt("ref", "b16"))}
    comp["frozen_floor_pair"] = FROZEN_FLOORS[cell][FLOOR_PAIR]
    # the fast profile against the gate's thresholds: a REPORTED reading only
    fast = mt("ttf_lossless_1", "b32")
    if fast is not None:
        nc = numeric_criteria(fast, res["thresholds"]) if res.get("thresholds") else {}
        R["fast_vs_accurate_thresholds"] = {k: v["status"] for k, v in nc.items()}
        R["fast_floor_note"] = "INFERENCE: the half-precision spread (B16 against B32) is a LOWER bound for the fast profile (bf16 keeps fewer mantissa bits than fp16); reported, never gated (decision L7)"
    # the JPEG effect on TT and the TT repeat
    R["jpeg_effect_on_tt"] = {"tt_jpeg_1_vs_tt_lossless_1": agreement_row(mt("tt_jpeg_1", "tt_lossless_1")), "tt_jpeg_1_vs_b32": agreement_row(mt("tt_jpeg_1", "b32")), "tt_jpeg_1_vs_ref_j95": agreement_row(mt("tt_jpeg_1", "ref_j95")),
                              "ref_jpeg_q95_vs_ref (TT-blind floor)": agreement_row(mt("ref_j95", "ref")), "tt_jpeg_2_vs_tt_jpeg_1": agreement_row(mt("tt_jpeg_2", "tt_jpeg_1"))}
    R["tt_repeat"] = {"lossless_2_vs_1": agreement_row(mt("tt_lossless_2", "tt_lossless_1")), "lossless_2_vs_b32": agreement_row(mt("tt_lossless_2", "b32"))}
    d1 = os.path.join(session, runs["tt_lossless_1"]["dir"]) if "tt_lossless_1" in runs and runs["tt_lossless_1"].get("dir") else None
    d2 = os.path.join(session, runs["tt_lossless_2"]["dir"]) if "tt_lossless_2" in runs and runs["tt_lossless_2"].get("dir") else None
    if d1 and d2:
        R["tt_repeat"]["bit_equal"] = bit_equal_runs(d1, d2)
    j1, j2 = os.path.join(session, runs["tt_jpeg_1"]["dir"]) if "tt_jpeg_1" in runs and runs["tt_jpeg_1"].get("dir") else None, os.path.join(session, runs["tt_jpeg_2"]["dir"]) if "tt_jpeg_2" in runs and runs["tt_jpeg_2"].get("dir") else None
    if j1 and j2:
        R["tt_repeat"]["jpeg_bit_equal"] = bit_equal_runs(j1, j2)
    # the stock-timing cell
    sc = {}
    for role in STOCK_ROLES:
        if role not in runs:
            continue
        d, meta = run_info(session, runs[role])
        t = node_log_text(d) or ""
        sc[role] = {"outputs": (meta or {}).get("outputs_recorded"), "agreement_vs_trt_now": agreement_row(mt(role, "trt_now")), "agreement_vs_tt_jpeg_1": agreement_row(mt(role, "tt_jpeg_1")),
                    "rejected_by_server_lines": len(re.findall(r"request rejected by the server: client_4xx", t)), "detection_failed_lines": len(re.findall(r"detection failed:", t)),
                    "capacity_refusals_mentioned": len(re.findall(r"calibration not supported", t)),
                    "note": "ref_time_source=now: REPORTED, never gated; bag 090 is expected to be refused for 14 of 15 sets by the server's capacity check (HTTP 400, decision L3): a finding about the TT server, not a failure of the module"}
    R["stock_timing"] = sc
    # speed table, debug topics, localisation, load
    speed, local, loads = [], {}, {}
    bag = BAG_OF[cell]
    for role in ACC_JPEG + FAST_ROLES[1:]:
        if role in runs and runs[role].get("dir"):
            d = os.path.join(session, runs[role]["dir"])
            speed.append(speed_row("TT", "%s (%s)" % (role, "fast" if role.startswith("ttf") else "accurate"), d, CRIT["jpeg_rate"]))
            fr = get_pair(compare, role, "b32")
            lost_idx = []
            b32s = ctx.get("b32_stamps")
            msgs = read_bboxes(os.path.join(d, "bboxes.jsonl")) or []
            if b32s:
                have_stamps = {m["stamp_ns"] for m in msgs}
                lost_idx = [i for i, s in enumerate(b32s) if s not in have_stamps]
            local[role] = localise_late_outputs(d, CRIT["a1_factor_of_nominal"] * CRIT["nominal_input_period_ms"], lost_idx)
            local[role]["lost_indices_vs_b32"] = lost_idx
            local[role]["start_up_pattern_index_1_lost"] = 1 in lost_idx
    for role in TT_ROLES:
        if role in runs and runs[role].get("dir"):
            loads[role] = loadavg_mean(os.path.join(session, runs[role]["dir"]))
    if logs_root:
        pool = collections.defaultdict(lambda: {"later": [], "first": [], "engine": [], "loads": [], "cells": 0, "outputs": 0, "over": 0, "wall": []})
        trt_rows = []
        for cname in SPEED_CELLS:
            d = os.path.join(logs_root, "trt_front", "p%s_%s" % (bag, cname))
            if os.path.isdir(d):
                rt = re.search(r"_rt\d+$", cname) is not None
                row = speed_row("TensorRT", "%s (%s, %s)" % (cname, "fp32" if "fp32" in cname else "fp16", "real time" if rt else "rate 0.5"), d, 1.0 if rt else 0.5)
                raw = row.pop("_raw", None)
                trt_rows.append(row)
                if raw is not None:
                    g = pool[("fp32" if "fp32" in cname else "fp16", row["regime"])]
                    g["later"] += raw["later"]
                    g["engine"] += raw["engine"]
                    g["first"] += [] if raw["first"] is None else [raw["first"]]
                    g["loads"] += [] if row["load_mean"] is None else [row["load_mean"]]
                    g["cells"] += 1
                    g["outputs"] += row["outputs"]
                    g["over"] += row["over_period"]
        for (eng, regime), g in sorted(pool.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            speed.append({"kind": "TensorRT pooled", "label": "%s, %s host: %d cells pooled (rate 0.5 and real time: the rate does not change the callback)" % (eng, regime, g["cells"]), "outputs": g["outputs"],
                          "load_mean": None if not g["loads"] else round(statistics.mean(g["loads"]), 1), "regime": regime, "period": {"n": 0}, "release": {"n": 0},
                          "first_ms": None if not g["first"] else round(statistics.median(g["first"]), 1), "later": tstats(g["later"]), "engine_later": tstats(g["engine"], 2), "over_period": g["over"],
                          "chain_note": "pooled: first = the median of the first callbacks, later = every later callback of every cell"})
        speed += trt_rows
    res["comparison"] = comp
    R["speed"] = speed
    R["late_outputs"] = local
    R["host_load"] = loads
    R["debug_topics"] = {role: {k: tstats([v for v, _t in vals], 1) for k, vals in read_debug(os.path.join(session, runs[role]["dir"], "debug.jsonl")).items()} for role in ACC_JPEG + FAST_ROLES if role in runs and runs[role].get("dir")}


# ----------------------------------------------------------------------------------------------------------------- the whole session
def git_info():
    """Commit facts of the criteria files (read-only git): whether they are clean and the last commit of the report."""
    try:
        root = subprocess.run(["git", "-C", repo_root(), "rev-parse", "--show-toplevel"], capture_output=True, text=True, timeout=20).stdout.strip()
        if not root:
            return None
        st = subprocess.run(["git", "-C", root, "status", "--porcelain", "--"] + list(CRITERIA_FILES), capture_output=True, text=True, timeout=20).stdout
        log = subprocess.run(["git", "-C", root, "log", "-1", "--format=%H %cI", "--", CRITERIA_FILES[0]], capture_output=True, text=True, timeout=20).stdout.strip()
        return {"dirty_or_untracked": [l for l in st.splitlines() if l.strip()], "last_commit_of_report": log or None}
    except (OSError, subprocess.SubprocessError):
        return None


def unexplained(session, man, cells, extra=()):
    """Everything the pre-registration has no rule for and the lead must explain before any claim. An empty list is NOT a claim that nothing went wrong."""
    L = list(extra)
    for r in man.get("runs", []):
        if r.get("status") != "ok":
            L.append("run %s/%s has status %s (%s)" % (r.get("cell"), r.get("role"), r.get("status"), r.get("reason")))
        elif (r.get("attempt") or 1) > 1:
            L.append("run %s/%s needed %s attempts (the earlier attempts did not complete: an infrastructure failure; they are listed under discarded attempts)" % (r.get("cell"), r.get("role"), r.get("attempt")))
    for r in man.get("runs_discarded", []):
        L.append("discarded attempt %s attempt %s status %s (%s): the FIRST completed attempt of a run is the run, a later one never replaces it" % (r.get("id"), r.get("attempt"), r.get("status"), r.get("reason")))
    for dv in man.get("deviations", []):
        L.append("deviation: " + dv)
    seen = {(r.get("cell"), r.get("role")) for r in man.get("runs", [])}
    for cell in GATED_CELLS:
        for role in ACC_ROLES + STOCK_ROLES + FAST_ROLES:
            if (cell, role) not in seen:
                L.append("%s has no run %s" % (cell, role))
    for r in man.get("runs", []):
        if r.get("role") not in TT_ROLES or r.get("status") not in ("ok", "bad_result"):
            continue
        d = os.path.join(session, r["dir"]) if r.get("dir") else None
        t = node_log_text(d) if d else None
        if t is None:
            continue
        lines = [l.strip() for l in t.splitlines() if "[ERROR]" in l or "[WARN]" in l or "Traceback" in l]
        for l in lines[:6]:
            L.append("%s/%s node log: %s" % (r.get("cell"), r.get("role"), l[:200]))
        if len(lines) > 6:
            L.append("%s/%s node log: %d more ERROR/WARN lines" % (r.get("cell"), r.get("role"), len(lines) - 6))
    for cell, c in cells.items():
        for k, v in c["criteria"].items():
            if k in GATED_CRITERIA and v["status"] != "PASS":
                L.append("%s %s is %s: %s" % (cell, k, v["status"], (v["note"] or "")[:160]))
        if c["reported"].get("repeat_disagrees"):
            L.append("%s REPEAT DISAGREES: run 2 of the lossless pass would give another status for %s than run 1 (the verdict uses run 1; a pass by run 1 and a fail by run 2 is inconclusive within the TT repeat spread)" % (cell, ", ".join(c["reported"]["repeat_disagrees"])))
        if c["reported"].get("error"):
            L.append("%s: %s" % (cell, c["reported"]["error"]))
        for role, lo in (c["reported"].get("late_outputs") or {}).items():
            for x in lo.get("late", []):
                L.append("%s/%s output %d came %.1f ms after its predecessor: %s" % (cell, role, x["output_index"], x["period_ms"], x["where"]))
            for x in lo.get("lost", []):
                L.append("%s/%s: no output at index %d (a set was lost)%s" % (cell, role, x["output_index"], "; the start-up pattern (index 1: the second key frame)" if x["output_index"] == 1 else ""))
    return L


def read_baseline_ctx(logs_root, cell):
    """What the baselines give the criteria, read from the pinned files: B32's output stamps, its slow-velocity share, its published topics, the reference's per-frame inputs."""
    bag = BAG_OF[cell]
    b32_dir = os.path.join(logs_root, BASELINE_DIRS["b32"].format(bag=bag))
    msgs = read_bboxes(os.path.join(b32_dir, "bboxes.jsonl"))
    ref = load_json(os.path.join(logs_root, BASELINE_DIRS["ref"].format(bag=bag), "ref_run_info.json"))
    info = read_text(os.path.join(b32_dir, "node_info.txt"))
    return {"b32_stamps": None if msgs is None else sorted(m["stamp_ns"] for m in msgs), "b32_slow_share": slow_share(msgs) if msgs is not None else None,
            "b32_publishers": parse_publishers(info) if info else None, "ref_frames": None if ref is None else ref.get("frames")}


def evaluate_session(session, compare_dir=None, logs_root=None, verify=True):
    man = load_json(os.path.join(session, "manifest.json"))
    if man is None:
        raise ValueError("%s has no readable manifest.json" % session)
    compare_dir = compare_dir or os.path.join(session, "compare")
    baseline_check = None
    if verify:
        if not logs_root:
            raise ValueError("--logs-root is needed to verify the pinned baselines")
        n, problems = verify_baselines(logs_root)
        baseline_check = {"checked": n, "pinned": len(BASELINE_PINS), "problems": problems}
        if problems:
            raise BaselineError(problems)
    settings = load_json(os.path.join(session, "settings.json"))
    decisions = load_json(os.path.join(session, "contract", "deadline_decision.json"))
    contract_acc = load_json(os.path.join(session, "contract", "accurate", "contract.json"))
    contract_fast = load_json(os.path.join(session, "contract", "fast", "contract.json"))
    by_cell = {}
    for r in man.get("runs", []):
        by_cell.setdefault(r["cell"], {})[r["role"]] = r
    cells = {}
    for cell in sorted(by_cell):
        compare = load_json(os.path.join(compare_dir, cell, "compare.json"))
        ctx = read_baseline_ctx(logs_root, cell) if logs_root and cell in BAG_OF else {}
        cells[cell] = evaluate_cell(cell, by_cell[cell], compare, session, ctx) if cell in BAG_OF else {"cell": cell, "gated": False, "criteria": {}, "reported": {}, "thresholds": {}, "floor_drift": {}, "margins": {}}
        try:
            reported_cell(cell, by_cell[cell], compare, session, ctx, logs_root, cells[cell])
        except GUARDED as e:
            cells[cell]["reported"]["error"] = "the reported (not gated) numbers could not be read (%s: %s)" % (type(e).__name__, e)
        cells[cell]["verdict"] = cell_verdict(cells[cell])
    fake = man.get("fake_server")
    # criterion d at session level: the server containers of both profiles
    server_d = {}
    has_fast = any(r.get("role") in FAST_ROLES for r in man.get("runs", [])) or os.path.isdir(os.path.join(session, "server", "fast"))
    for prof in ("accurate", "fast") if has_fast else ("accurate",):      # the fast server evidence is required only when the fast profile ran
        sv = server_gpu_hidden(session, prof, fake)
        if sv is not None:
            server_d[prof] = {"status": sv[0], "note": sv[1]}
    for cell, c in cells.items():
        if "d" in c["criteria"] and server_d:
            st = [c["criteria"]["d"]["status"]] + [v["status"] for v in server_d.values()]
            c["criteria"]["d"] = dict(c["criteria"]["d"], status=worst(st), note=c["criteria"]["d"]["note"] + "; " + "; ".join(v["note"] for v in server_d.values()))
    gh = load_json(os.path.join(session, "gpu_hidden", "summary.json"))
    kc = contract_criterion(contract_acc)
    kf = None if contract_fast is None else contract_criterion(contract_fast)
    if kf is not None and kf["status"] == "FAIL":
        c3_only = all("C3" in (x.get("check") or "") for x in (contract_fast.get("checks") or []) if x.get("status") == "FAIL")
        kf["note"] += "; FAST profile (reported, not gated, decision O16): %s" % ("failed only on the C3 numeric gate" if c3_only else "failed on more than the C3 numeric gate")
    plan = {"table_exists": bool(cells), "gpu_free": all(c["criteria"].get("d", {}).get("status") == "PASS" for c in cells.values()) if cells else False}
    plan["verdict"] = "table present and GPU hidden in every TT run: %s (says nothing about accuracy)" % ("yes" if plan["table_exists"] and plan["gpu_free"] else "no")
    conditions = conditions_check(session, man, settings, decisions, contract_acc, by_cell)
    if fake:
        plan["verdict"] = "not applicable (rehearsal: the TT server was a fake)"
    elif numeric_deviations(man.get("deviations", [])) or conditions:
        plan["verdict"] = "not applicable (numeric deviations or departures from the pre-registered conditions: see the lists)"
    fp = fingerprint_check()
    ev = exit_verdict(cells, kc)
    hl = headline(ev, cells, kc, man.get("deviations", []), conditions)
    integrity = []
    if not fp["ok"]:
        integrity += fp["reasons"]
    git = git_info()
    if git and git.get("dirty_or_untracked"):
        integrity.append("criteria files dirty or untracked at report time: %s" % "; ".join(git["dirty_or_untracked"][:6]))
    if contract_acc is not None and not fake and contract_acc.get("kind") != "chip":
        integrity.append("criterion k: the contract check ran against a server of kind '%s', not the chip, in a session that is not marked as a rehearsal" % contract_acc.get("kind"))
    if integrity:
        hl += " [INTEGRITY: %s]" % "; ".join(integrity)
    rd = ["%s %s" % (cell, ", ".join(c["reported"]["repeat_disagrees"])) for cell, c in cells.items() if c["reported"].get("repeat_disagrees")]
    if rd:
        hl += " [REPEAT DISAGREES (run 2 of the lossless pass would give another status; the verdict uses run 1; inconclusive within the TT repeat spread): %s]" % "; ".join(rd)
    extra = ["conditions: " + x for x in conditions] + ["INTEGRITY: " + x for x in integrity]
    if kc["status"] != "PASS":
        extra.append("k is %s: %s" % (kc["status"], (kc["note"] or "")[:200]))
    unexp = unexplained(session, man, cells, extra)
    for cell in cells:
        if load_json(os.path.join(compare_dir, cell, "compare.json")) is None:
            unexp.append("cell %s has no compare.json (phase3d_report.py compare did not run or failed; every numeric criterion of the cell is INCOMPLETE)" % cell)
    return {"session": session, "revisions": REVISIONS, "crit": CRIT, "fingerprint": fp, "baseline_pins": baseline_check, "integrity": integrity,
            "exit_condition": {"gated_cells": list(GATED_CELLS), "present": [c for c in GATED_CELLS if c in cells], "verdict": ev, "headline": hl},
            "contract_criterion": kc, "contract_fast_reported": kf, "plan_wording": plan, "conditions": conditions, "cells": cells, "server_gpu": server_d,
            "gpu_hidden_summary_verdict": None if gh is None else gh.get("verdict"), "deadline_rule": {"accurate": None if contract_acc is None else deadline_rule(contract_acc), "fast": None if contract_fast is None else deadline_rule(contract_fast),
                                                                                                    "decision_file": decisions},
            "unexplained": unexp, "git": git, "manifest_summary": {"runs": len(man.get("runs", [])), "deviations": man.get("deviations", []), "fake_server": fake, "session_started_utc": man.get("started_utc"),
                                                                    "runs_discarded": man.get("runs_discarded", []), "cpu_model": man.get("cpu_model"), "chain_commit": man.get("chain_commit"),
                                                                    "chain_diff_vs_freeze_tag": man.get("chain_diff_vs_freeze_tag")}}


class BaselineError(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------------- the report
PASS_MEANS = (
    "> **A PASS means** that, on 15 outputs of two PandaSet scenes (019 and 090), the accurate TT BEVFormer profile agrees with the stock node's **fp32** TensorRT engine of the *reconstructed* ONNX (card rule, 0.5 m, band >= 0.2, "
    "both nodes at score threshold 0.1) no worse than twice the distance of the *fp16* TensorRT engine of the same ONNX (with the pre-registered floors of that allowance), on recall, precision, score, centre, yaw, size, velocity, "
    "label, frame 0 and the worst output index; that the output period p99 of the 2 Hz JPEG pass is within 1.5 x the input period and no set was lost; that the messages are the stock node's; that the node's inputs are the "
    "reference's; that no GPU was used; and that the contract check passed against the real server. **A PASS does not mean** that TT reproduces the fp32 engine (the fp32-class tier is printed and is a different, tighter "
    "statement), that the reconstructed ONNX is Autoware's file, that the JPEG q95 transport is harmless (its agreement is reported, not gated), that detection quality is good, that the fast profile passes, or that the result "
    "holds on other scenes, another day or a loaded host. **A FAIL means** that at least one pre-registered criterion was missed under the conditions of the manifest. With a numeric deviation or a departure from the "
    "pre-registered conditions neither verdict is under the pre-registered conditions.")


def render_md(rep):
    ms = rep["manifest_summary"]
    L = ["# Phase 3d: BEVFormer on Tenstorrent versus TensorRT - report", ""]
    if ms.get("fake_server"):
        L += ["> **REHEARSAL, NOT A TT RESULT.** The TT server of this session was a fake (%s): no chip was used, every TT row below is the output of that stand-in run through the real patched node. "
              "What this session proves is the harness, not the model." % ms["fake_server"], ""]
    fp = rep["fingerprint"]
    L += ["Session `%s`. **These criteria are OURS** (the PLAN has no numeric target); they were written down in `phase3d_report.py` (revision %d) and `docs/phase3/bevformer-criteria.md` before any TT BEVFormer output existed, "
          "from numbers measured without one." % (rep["session"], rep["revisions"]),
          "Fingerprints now / pre-registered / in the document: CRIT `%s` / `%s` / `%s`, FROZEN LOGIC `%s` / `%s` / `%s`, runtime digest `%s` / `%s` / `%s`: **%s**." % (
              fp["now"]["crit"], fp["preregistered"]["crit"], fp["documented"]["crit"], fp["now"]["logic"], fp["preregistered"]["logic"], fp["documented"]["logic"], fp["now"]["runtime"], fp["preregistered"]["runtime"],
              fp["documented"]["runtime"], "unchanged" if fp["ok"] else "DIFFERENT (this report is printed only because it was called as a library)"),
          "Baseline pins: %s. Criteria commit recorded by the matrix: %s. Git now: %s" % ("not checked" if not rep["baseline_pins"] else "%d of %d pinned files verified, %d problems" % (rep["baseline_pins"]["checked"], rep["baseline_pins"]["pinned"], len(rep["baseline_pins"]["problems"])),
                                                                                       (ms.get("chain_commit") or "none recorded"), json.dumps(rep["git"]) if rep.get("git") else "not available"), ""]
    L += ["## Exit condition (pre-registered): **%s**" % rep["exit_condition"].get("headline", rep["exit_condition"]["verdict"]), "", PASS_MEANS, "",
          "Gated cells: %s (present: %s). FAIL > INCOMPLETE > UNDETERMINED > PASS over the criteria %s of every gated cell and the contract criterion k (accurate profile). Reported, not gated: the fast profile, the TT repeat, "
          "TT against R and B16, the JPEG effect, the stock-timing cells, the debug topics, late outputs, the host load, the speed table." % (", ".join(rep["exit_condition"]["gated_cells"]), ", ".join(rep["exit_condition"]["present"]) or "none", ", ".join(GATED_CRITERIA)), "",
          "The PLAN's wording (\"a TT-versus-TensorRT comparison table per module, each module GPU-free\"), reported separately from the pre-registered verdict: **%s**." % rep["plan_wording"]["verdict"], ""]
    kc = rep["contract_criterion"]
    rows = [["session", "k contract check (accurate)", kc["status"], ", ".join(fmt(x) for x in kc["value"]) if isinstance(kc["value"], list) else fmt(kc["value"]), kc["limit"], kc["note"][:160]]]
    for cell, c in rep["cells"].items():
        for k, v in sorted(c["criteria"].items(), key=lambda kv: (GATED_CRITERIA.index(kv[0]) if kv[0] in GATED_CRITERIA else len(GATED_CRITERIA), kv[0])):
            val = v["value"]
            val = ", ".join(fmt(x, 5) for x in val) if isinstance(val, list) else (json.dumps(val)[:90] if isinstance(val, dict) else fmt(val, 5))
            rows.append([cell + (" (gated)" if c["gated"] else ""), k, v["status"], val, v["limit"] or "", (v["note"] or "")[:160]])
    L += ["## Criteria per cell", "", "| cell | criterion | result | value | limit | note |", "| --- | --- | --- | --- | --- | --- |"] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    for cell, c in rep["cells"].items():
        L += ["", "Cell verdict **%s**: %s" % (cell, c["verdict"])]
    kf = rep.get("contract_fast_reported")
    L += ["", "Contract check of the fast profile (reported, decision O16): %s" % (kf["note"] if kf else "none")]
    # thresholds
    L += ["", "## Thresholds of c1 to c10 (computed from the FROZEN half-precision spread, B16 against B32, margin factor %g, rate loss floor %g, index loss floor %g)" % (CRIT["margin_factor"], CRIT["rate_loss_floor"], CRIT["index_loss_floor"]), "",
          "| cell | recall >= | precision >= | score p95 <= | centre p95 <= m | yaw p95 <= rad | size p95 <= | velocity p95 <= m/s | label agreement >= | frame 0 unmatched <= | worst index recall >= | worst index precision >= |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        t = c.get("thresholds") or {}
        if t:
            L.append("| %s | %s |" % (cell, " | ".join(fnum(t[k], 4) if isinstance(t[k], float) else str(t[k]) for k in ("recall", "precision", "score_p95", "centre_p95", "yaw_p95", "size_p95", "velocity_p95", "label_agreement", "frame0_unmatched_max", "index_min_recall", "index_min_precision"))))
    for cell, c in rep["cells"].items():
        dr = c.get("floor_drift") or {}
        L.append("Floor drift check, %s (in-session B16 / R against B32 versus the frozen floors, tolerance %g): %s" % (cell, CRIT["floor_drift_tol"], "; ".join(("%s: NOT CHECKED (comparison missing)" % ", ".join(v)) if k == "NOT CHECKED" else ("%s: %s" % (k, "reproduced" if not v else "DRIFT " + ", ".join(v))) for k, v in sorted(dr.items())) or "not checked"))
    # the COMPARISON TABLE per bag
    for cell, c in rep["cells"].items():
        comp = c.get("comparison") or {}
        ag = comp.get("agreement") or {}
        if not ag:
            continue
        L += ["", "## Comparison table, bag %s: TT against TensorRT (lossless pass, card rule band >= %g, %g m; recall / precision; centre difference p95 in m)" % (BAG_OF.get(cell, cell), CRIT["band_lo"], CRIT["radius_m"]), "",
              "Columns: **B32** = TensorRT fp32 engine of the reconstructed ONNX (the gating baseline); **B16** = TensorRT fp16 engine of the same ONNX (what a stock deployment runs); **R** = the TT package's PyTorch fp32 CPU reference (**NOT TensorRT**).", "",
              "| row | against B32 (gating) | against B16 (TensorRT fp16) | against R (PyTorch, not TensorRT) |", "| --- | --- | --- | --- |"]
        for row, cols in ag.items():
            cells_txt = []
            for col in ("b32", "b16", "ref"):
                m = cols.get(col)
                cells_txt.append("-" if not m else "%s / %s; %s m" % (fmt(m["recall"]), fmt(m["precision"]), fmt(m["centre_p95"])))
            L.append("| %s | %s |" % (row, " | ".join(cells_txt)))
        for row, m in (comp.get("floors_tt_blind") or {}).items():
            L.append("| (TT-blind context) %s | %s |" % (row, ("%s / %s; %s m" % (fmt(m["recall"]), fmt(m["precision"]), fmt(m["centre_p95"]))) if m else "-"))
        L += ["", "Detail (band >= %g, matched pairs at %g m): " % (CRIT["band_lo"], CRIT["radius_m"]), "",
              "| TT row | baseline | recall | precision | score p95 | centre p95 m | yaw p95 rad | size p95 | velocity p95 m/s | label agr. | frame 0 recall / precision | worst index recall / precision | strict recall / precision | 1.0 m recall / precision | paired / only B32 / only TT |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row, cols in ag.items():
            for col, m in cols.items():
                if m:
                    L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s / %s |" % (row, col, fmt(m["recall"]), fmt(m["precision"]), fmt(m["score_p95"]), fmt(m["centre_p95"]), fmt(m["yaw_p95"]), fmt(m["size_p95"]),
                                                                                                                   fmt(m["velocity_p95"]), fmt(m["label_agreement"]), fmt(m["frame0_recall"]), fmt(m["frame0_precision"]), fmt(m["index_min_recall"]), fmt(m["index_min_precision"]),
                                                                                                                   fmt(m["strict_recall"]), fmt(m["strict_precision"]), fmt(m["recall_1m"]), fmt(m["precision_1m"]), fmt(m["frames_paired"]), fmt(m["a_only"]), fmt(m["b_only"])))
        for row, m in (comp.get("floors_tt_blind") or {}).items():
            if m:
                L.append("| (TT-blind) %s | - | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s / %s |" % (row, fmt(m["recall"]), fmt(m["precision"]), fmt(m["score_p95"]), fmt(m["centre_p95"]), fmt(m["yaw_p95"]), fmt(m["size_p95"]), fmt(m["velocity_p95"]),
                                                                                                                       fmt(m["label_agreement"]), fmt(m["frame0_recall"]), fmt(m["frame0_precision"]), fmt(m["index_min_recall"]), fmt(m["index_min_precision"]), fmt(m["strict_recall"]), fmt(m["strict_precision"]),
                                                                                                                       fmt(m["recall_1m"]), fmt(m["precision_1m"]), fmt(m["frames_paired"]), fmt(m["a_only"]), fmt(m["b_only"])))
        fx = c["reported"].get("fast_vs_accurate_thresholds")
        if fx:
            L += ["", "Fast profile read against the accurate profile's thresholds (REPORTED only; %s): %s" % (c["reported"].get("fast_floor_note", ""), json.dumps(fx))]
        # the speed table
        sp = c["reported"].get("speed") or []
        if sp:
            L += ["", "## Speed table, bag %s (host regime: idle = mean 1-minute load < %g; the TensorRT cells ran on a shared host: read the row of the same regime)" % (BAG_OF.get(cell, cell), CRIT["loaded_load_mean"]), "",
                  "| kind | run | outputs | load (regime) | output period median / p95 / p99 / max ms | release latency after the last image median / p95 ms | first callback ms | later callbacks median / p95 / p99 / max ms | device or server time later median ms | over the wall period |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for r in sp:
                L.append("| %s | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s |" % (r["kind"], r["label"], r["outputs"], fmt(r["load_mean"], 1), r["regime"] or "-", tcell(r["period"]), tcell(r["release"], ("median", "p95")), fmt(r.get("first_ms"), 1), tcell(r.get("later")),
                                                                                           fmt((r.get("engine_later") or {}).get("median"), 1), fmt(r.get("over_period"))))
            L += ["", "TensorRT rows: callback = TF lookup to the end of the decode from the node log, device = the `TRT Engine` line. TT rows: callback = node encode + round trip from the debug topics (a lower bound of the callback), "
                  "device or server time = the reply's `server_total_ms`. The two callbacks are NOT the same measure; the release latency (output received minus the last image of its set) is the same measure for both and contains the "
                  "ApproximateTime hold-back of about one period."]
    L += ["", "## Reported, not gated", ""]
    for cell, c in rep["cells"].items():
        R = c["reported"]
        L.append("**%s**" % cell)
        a1s = R.get("a1_strict_reading")
        if a1s:
            L.append("- strict 1.2 x reading of a1 (%s ms), REPORTED: %s" % (fmt(a1s["limit_ms"], 1), json.dumps(a1s["runs"])))
        rep_ = R.get("tt_repeat") or {}
        L.append("- TT repeat (lossless run 2 against run 1; bit-equal frames %s; JPEG repeat %s): agreement %s; a non-zero spread is a REPORTED finding (INFERENCE: the one repeat floor that can be non-zero); repeat disagrees with run 1 on: %s" % (
            json.dumps(rep_.get("bit_equal")), json.dumps(rep_.get("jpeg_bit_equal")), json.dumps({k: fmt(v) for k, v in (rep_.get("lossless_2_vs_1") or {}).items() if k in ("recall", "precision", "centre_p95", "score_p95")}), ", ".join(R.get("repeat_disagrees") or []) or "none"))
        je = R.get("jpeg_effect_on_tt") or {}
        L.append("- JPEG effect on TT (agreement of the JPEG run with the lossless run, B32, and R on JPEG pixels; TT-blind floor: R on JPEG q95 against R): %s" % json.dumps({k: (None if v is None else {kk: fmt(vv) for kk, vv in v.items() if kk in ("recall", "precision", "centre_p95", "score_p95")}) for k, v in je.items()}))
        for role, s in (R.get("stock_timing") or {}).items():
            L.append("- stock timing (`ref_time_source=now`), %s: outputs %s, lines `request rejected by the server: client_4xx` %s, `detection failed` %s, `calibration not supported` %s; agreement with the TensorRT stock-timing cell %s. %s" % (
                role, s.get("outputs"), s.get("rejected_by_server_lines"), s.get("detection_failed_lines"), s.get("capacity_refusals_mentioned"), json.dumps({k: fmt(v) for k, v in (s.get("agreement_vs_trt_now") or {}).items() if k in ("recall", "precision", "frames_paired")}), s["note"]))
        L.append("- debug topics (ms: n, min, median, p95, p99, max, mean): %s" % json.dumps(R.get("debug_topics")))
        L.append("- host load (mean 1-minute load average of each TT run): %s" % json.dumps(R.get("host_load")))
        for role, lo in (R.get("late_outputs") or {}).items():
            L.append("- localisation, %s: %d outputs, lost sets at indices %s (start-up pattern: %s), %d POST /predict lines in the access log, typical %s; late outputs: %s" % (
                role, lo["outputs"], lo.get("lost_indices_vs_b32"), lo.get("start_up_pattern_index_1_lost"), lo["access_log_posts"], json.dumps({k: (None if v is None else round(v, 3)) for k, v in lo["typical"].items()}), json.dumps(lo["late"])[:1500] or "none"))
    L += ["", "## Run completeness (criterion e: what the other criteria were computed from)", "",
          "| cell | run | status | attempt | frames in | outputs | expected | process died lines | ready line | failed | duplicate stamps |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        for r in (c.get("completeness") or {}).get("runs", []):
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (cell, r["role"], r["status"], fmt(r["attempt"]), fmt(r["frames_in"]), fmt(r["outputs"]), fmt(r["expected"]), fmt(r["process_died"]), fmt(r["ready_line"]), (r["failed"] or "-")[:80], fmt(r["duplicate_stamps"])))
    L += ["", "| cell | pair (B against A) | outputs paired | only in A | only in B | complete |", "| --- | --- | --- | --- | --- | --- |"]
    for cell, c in rep["cells"].items():
        for r in (c.get("completeness") or {}).get("pairs", []):
            L.append("| %s | %s against %s | %s | %s | %s | %s |" % (cell, r["b"], r["a"], fmt(r["frames_paired"]), fmt(r["a_only"]), fmt(r["b_only"]), fmt(r["complete"])))
    dr = rep["deadline_rule"]
    L += ["", "## Deadline rule (decided once per profile from that profile's contract check, before any replay; decision O1: cap %d ms)" % CRIT["jpeg_timeout_cap_ms"], "", "```", json.dumps(dr, indent=1), "```", ""]
    L += ["## Conditions (departures from the pre-registered settings change the headline, never a status)", ""] + (["- " + x for x in rep["conditions"]] or ["- none"])
    L += ["", "## Unexplained (everything the pre-registration has no rule for: explain each before any claim; an empty list is not a claim that nothing went wrong)", ""]
    L += ["- " + u for u in rep["unexplained"]] or ["- none"]
    L += ["", "## Discarded attempts (the first completed attempt of a run is the run; a later one never replaces it)", ""]
    L += ["- %s attempt %s: %s (%s), directory %s" % (r.get("id"), r.get("attempt"), r.get("status"), r.get("reason"), r.get("dir")) for r in ms.get("runs_discarded") or []] or ["- none"]
    L += ["", "## Run counts", "", "%d runs in the manifest; deviations: %s" % (ms["runs"], "; ".join(ms["deviations"]) or "none"), "host CPU: %s; chain diff against the freeze tag: %s" % (ms.get("cpu_model") or "not recorded", ms.get("chain_diff_vs_freeze_tag") or "none recorded"), ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------------- the compare stage (docker, no GPU, no chip)
def compare_plan(session, man, compare_dir, logs_root):
    """One bevformer_compare.sh command per gated bag: the baselines of BASELINE_DIRS and every TT run of the manifest that has a recording, with the PAIRS whose two runs exist."""
    plans = []
    for cell in GATED_CELLS:
        bag = BAG_OF[cell]
        runs = []
        for label, tmpl in BASELINE_DIRS.items():
            runs.append((label, os.path.join(logs_root, tmpl.format(bag=bag))))
        for r in man.get("runs", []):
            if r.get("cell") != cell or r.get("role") not in TT_ROLES or r.get("status") not in ("ok", "bad_result") or not r.get("dir"):
                continue
            d = os.path.join(session, r["dir"])
            if os.path.isfile(os.path.join(d, "replay_bag", "metadata.yaml")) or os.path.isfile(os.path.join(d, "bboxes.jsonl")):
                runs.append((r["role"], d))
        have = {l for l, _p in runs}
        pairs = ["%s:%s:%s" % (b, a, k) for b, a, k in PAIRS if b in have and a in have]
        out = os.path.join(compare_dir, cell)
        argv = [os.path.join(HERE, "bevformer_compare.sh"), "--out", out, "--name", "ttaw-p3d-crit-%s" % cell] + sum((["--run", "%s=%s" % (l, p)] for l, p in runs), []) + sum((["--pair", p] for p in pairs), [])
        plans.append({"cell": cell, "out": out, "argv": argv, "runs": [l for l, _p in runs], "pairs": pairs})
    return plans


# ----------------------------------------------------------------------------------------------------------------- main
def default_logs_root():
    return os.path.join(os.environ.get("TTAW_HOME") or os.path.expanduser("~/ttaw-phase0"), "logs", "phase3d")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", nargs="?", choices=("compare",), help="compare: run bevformer_compare.sh per bag")
    ap.add_argument("--session")
    ap.add_argument("--out")
    ap.add_argument("--compare-dir")
    ap.add_argument("--logs-root", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--replace", action="store_true", help="compare: move an existing compare/<cell> aside instead of refusing")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--crit-hash", action="store_true")
    ap.add_argument("--verify-baselines", action="store_true")
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--print-crit", action="store_true")
    ap.add_argument("--print-files", action="store_true")
    ap.add_argument("--print-baseline-pins", action="store_true")
    a = ap.parse_args(argv)
    logs_root = a.logs_root or default_logs_root()
    if a.print_crit:
        for k, v in CRIT.items():
            print("%s=%s" % (k, v))
        return 0
    if a.print_files:
        for f in CRITERIA_FILES:
            print(f)
        return 0
    if a.pairs:
        for b, x, k in PAIRS:
            print("%s:%s:%s" % (b, x, k))
        return 0
    if a.print_baseline_pins:
        pins = {}
        for rel_path in sorted(BASELINE_PINS):
            p = os.path.join(logs_root, rel_path)
            if os.path.isfile(p):
                pins[rel_path] = sha256_file(p)
        print(json.dumps(pins, indent=0, sort_keys=True))
        return 0
    if a.crit_hash:
        fp = fingerprint_check()
        print("CRIT block sha256 prefix:         %s\npre-registered:                   %s\nin the document:                  %s\nFROZEN LOGIC block sha256 prefix: %s\npre-registered:                   %s\nin the document:                  %s\n"
              "runtime digest in force:          %s\nruntime digest pre-registered:    %s\nin the document:                  %s\n%s" % (
                  fp["now"]["crit"], fp["preregistered"]["crit"], fp["documented"]["crit"], fp["now"]["logic"], fp["preregistered"]["logic"], fp["documented"]["logic"], fp["now"]["runtime"], fp["preregistered"]["runtime"], fp["documented"]["runtime"],
                  "unchanged" if fp["ok"] else "CHANGED: " + "; ".join(fp["reasons"])))
        return 0 if fp["ok"] else 3
    if a.verify_baselines:
        n, problems = verify_baselines(logs_root)
        print("%d of %d pinned baseline files verified under %s" % (n, len(BASELINE_PINS), logs_root))
        for p in problems:
            print("  " + p)
        return 0 if not problems else 4
    if a.selftest:
        return selftest()
    if not a.session:
        ap.error("--session DIR or --selftest")
    compare_dir = a.compare_dir or os.path.join(a.session, "compare")
    if a.command == "compare":
        man = load_json(os.path.join(a.session, "manifest.json"))
        if man is None:
            print("phase3d_report.py: %s has no readable manifest.json" % a.session, file=sys.stderr)
            return 1
        rc = 0
        for plan in compare_plan(a.session, man, compare_dir, logs_root):
            print("[compare] %s: runs %s, %d pairs" % (plan["cell"], ", ".join(plan["runs"]), len(plan["pairs"])))
            if a.dry_run:
                print(" ".join(plan["argv"]))
                continue
            if os.path.isdir(plan["out"]) and os.listdir(plan["out"]):
                if not a.replace:
                    print("phase3d_report.py: %s exists and is not empty (use --replace to move it aside)" % plan["out"], file=sys.stderr)
                    return 1
                n = 1
                while os.path.exists("%s.old%d" % (plan["out"], n)):
                    n += 1
                os.rename(plan["out"], "%s.old%d" % (plan["out"], n))
            os.makedirs(os.path.dirname(plan["out"]), exist_ok=True)
            r = subprocess.run(plan["argv"], stdin=subprocess.DEVNULL)
            if r.returncode != 0:
                print("phase3d_report.py: bevformer_compare.sh failed for %s (exit %d)" % (plan["cell"], r.returncode), file=sys.stderr)
                rc = r.returncode
        return rc
    fp = fingerprint_check()
    if not fp["ok"]:
        print("phase3d_report.py: REFUSED. No verdict is printed because the criteria are not the pre-registered ones:\n  " + "\n  ".join(fp["reasons"]), file=sys.stderr)
        return 3
    man0 = load_json(os.path.join(a.session, "manifest.json"))
    if man0 is None:
        print("phase3d_report.py: %s has no readable manifest.json (not a session of phase3d_matrix.sh)" % a.session, file=sys.stderr)
        return 1
    if not man0.get("runs"):
        print("phase3d_report.py: the manifest of %s lists no runs: nothing to report" % a.session, file=sys.stderr)
        return 1
    cells0 = sorted({r.get("cell") for r in man0["runs"] if r.get("cell") in GATED_CELLS})
    if cells0 and not any(os.path.isfile(os.path.join(compare_dir, c, "compare.json")) for c in cells0):
        print("phase3d_report.py: no compare.json under %s for any of %s: run `phase3d_report.py compare --session %s` first (it needs Docker, no GPU, no chip)" % (compare_dir, ", ".join(cells0), a.session), file=sys.stderr)
        return 1
    try:
        rep = evaluate_session(a.session, compare_dir=compare_dir, logs_root=logs_root)
    except BaselineError as e:
        print("phase3d_report.py: REFUSED. A pinned baseline run file is missing or differs from its sha256 (the baseline is not the one the criteria were written against):\n  " + "\n  ".join(e.args[0][:20]), file=sys.stderr)
        return 4
    except ValueError as e:
        print("phase3d_report.py: %s" % e, file=sys.stderr)
        return 1
    out = a.out or a.session
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(render_md(rep) + "\n")
    print(render_md(rep))
    return 0


# ----------------------------------------------------------------------------------------------------------------- self-test
GOOD_TT = {"recall": 0.9995, "precision": 0.9995, "score_p95": 0.006, "centre_p95": 0.02, "yaw_p95": 0.01, "size_p95": 0.002, "velocity_p95": 0.02, "label_agreement": 1.0,
           "index_min_recall": 0.99, "index_min_precision": 0.99, "frame0_recall": 1.0, "frame0_precision": 1.0}
S0_NS = 1557540817449927092
PERIOD_NS = 500_070_000


def _stats(p95, n=100):
    return {"n": n, "mean": p95 / 2, "p50": p95 / 3, "p95": p95, "p99": p95, "max": p95 * 1.2, "min": 0.0}


def _stamps():
    return [S0_NS + i * PERIOD_NS for i in range(15)]


def _comp(b, a, q, paired=15, a_only=0, b_only=0, n_a=862, n_b=862, f0=(0, 0), identical=True, fmt_diffs=None, labels=None, verdicts=None, empty=False, rows=True, non_decreasing=True):
    """A comparison entry of compare.json (compare_bevformer.py schema, the parts the report reads). q = the quantities of FROZEN_FLOORS' key space; f0 = (objects of A's band without partner, of B's band without partner)
    at frame 0 (30 objects each)."""
    r, p = q["recall"], q["precision"]
    n_b = 0 if empty else n_b
    card = lambda: {"threshold": 0.2, "n_a": n_a, "recalled": int(round(r * n_a)), "recall": r, "n_b": n_b, "precise": int(round(p * n_b)), "precision": p, "score_err_max": q["score_p95"] * 3, "score_err_p95": q["score_p95"]}
    rws = []
    if rows:
        for i in range(15):
            na = nb = 50
            ma = mb = 50
            if i == 0:
                na = nb = 30
                ma, mb = 30 - f0[0], 30 - f0[1]
            elif i == 1:
                na = nb = 1_000_000
                ma, mb = int(round(q["index_min_recall"] * 1e6)), int(round(q["index_min_precision"] * 1e6))
            if empty:
                nb, ma, mb = 0, 0, 0
            rws.append({"stamp": S0_NS + i * PERIOD_NS, "index": i, "n_a": na, "n_b": nb, "n_a_crit": na, "n_b_crit": nb, "m_a_crit@0.5": ma, "m_b_crit@0.5": mb})
    return {"a": a, "b": b, "name": "%s vs %s" % (b, a), "kind": "x", "primary_dist_m": 0.5,
            "frames": {"paired": paired, "a_only": a_only, "b_only": b_only},
            "match_by_distance_m": {"0.5": {"all": {"n_a": n_a, "recall": r, "n_b": n_b, "precision": p}, "ge0.2": {"n_a": n_a, "recall": r, "n_b": n_b, "precision": p}}},
            "card_rule_by_distance_m": {"0.5": card(), "1": card()}, "strict_both_cut_at_0.2_by_distance_m": {"0.5": {"n_a": n_a, "recall": r, "n_b": n_b, "precision": p}},
            "errors_matched_pairs_ge0.2": {"score": _stats(q["score_p95"]), "center_bev_m": _stats(q["centre_p95"]), "yaw_rad": _stats(q["yaw_p95"]), "length_rel": _stats(q["size_p95"]),
                                           "width_rel": _stats(q["size_p95"] * 0.6), "height_rel": _stats(q["size_p95"] * 0.4)},
            "class_agreement_at_primary_dist": {"agreement": q["label_agreement"]},
            "format": {"strict_identical": identical and not fmt_diffs, "differences": list(fmt_diffs or []) if (identical and fmt_diffs) else ([] if identical else ["field x"]), "b_profile": {"stamps_non_decreasing": non_decreasing}},
            "bevformer": {"rows": rws, "complete": bool(paired == 15 and not a_only and not b_only), "paired_outputs": paired,
                          "velocity_error_mps": {"ge0.2": _stats(q["velocity_p95"])}, "common_displacement_b_minus_a_m": {"dx_abs_max_over_frames": 0.01, "dy_abs_max_over_frames": 0.01},
                          "verdicts": dict({"frame_id_is_LIDAR_TOP": True, "existence_probability_zero_everywhere": True, "has_twist_false_everywhere": True}, **(verdicts or {})),
                          "run_facts": {"a": {"labels": {"CAR": 100}}, "b": {"labels": dict(labels or {"CAR": 100, "TRUCK": 10, "UNKNOWN": 2})}}}}


def _ref_frames():
    out = []
    for i in range(15):
        out.append({"frame": i, "stamp_ns": S0_NS + i * PERIOD_NS, "ref_time_s": float("%.4f" % ((S0_NS + i * PERIOD_NS) / 1e9)), "use_prev_bev": 0.0 if i == 0 else 1.0,
                    "can_bus_step": [0.0, 0.0, 0.0, 0.417, 0.0123, 0.0157, 0.9087, 11.29, 0.03, -0.18] + [0.01 * j for j in range(8)], "lidar2img_sum": -6350.74 - i})
    return out


def _write_parity(pdir, ref_frames, mut=None):
    os.makedirs(pdir, exist_ok=True)
    cams = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
    for i in range(15):
        rf = ref_frames[i]
        kk = [1641.67, 0.0, 808.33, 0.0, 1641.67, 402.74, 0.0, 0.0, 1.0]
        rot = [0.9997, 0.0188, -0.0089, 0.0088, 0.0034, 0.9999, 0.0188, -0.9998, 0.0032]
        tr = [-0.0016, 0.855, 0.2657]
        cs, req_cams = [], {}
        for c in cams:
            cs.append({"name": c, "k": kk, "sensor2lidar_rotation": rot, "sensor2lidar_translation": tr})
            req_cams[c] = {"T_ref_from_camera": [rot[0:3] + [tr[0]], rot[3:6] + [tr[1]], rot[6:9] + [tr[2]], [0, 0, 0, 1]], "intrinsics": [kk[0:3], kk[3:6], kk[6:9]]}
        msg = [0.1 * i, 0.2, 0.3, 0.417, 0.0123, 0.0157, 0.9087, 11.29, 0.03, -0.18, 0.04, -0.06, 0.002, 0.09, 0.1, 0.05, 0.0, 0.0]
        d = {"index": i, "front_stamp_ns": rf["stamp_ns"], "ref_time_s": rf["stamp_ns"] / 1e9, "cameras": cs, "camera_stamps_ns": [rf["stamp_ns"]] * 6,
             "can_bus_message": msg, "can_bus_initial": msg, "can_bus_processed": rf["can_bus_step"], "use_prev_bev": rf["use_prev_bev"], "lidar2img": [rf["lidar2img_sum"] / 96.0] * 96,
             "ego_translation": [0.1 * i, 0.2, 0.3], "ego_rotation_wxyz": [0.417, 0.0123, 0.0157, 0.9087], "stream_id": "/tensorrt_bevformer-1-2",
             "request": {"calibration": {"cameras": req_cams, "frame_id": "LIDAR_TOP"}, "ego": {"accel": msg[7:10], "rotation_rate": msg[10:13], "velocity": msg[13:16]},
                         "stream": {"id": "/tensorrt_bevformer-1-2", "reset": False, "T_world_from_ego": {"rotation_wxyz": [0.417, 0.0123, 0.0157, 0.9087], "translation": [0.1 * i, 0.2, 0.3]}}}}
        if mut:
            mut(i, d)
        with open(os.path.join(pdir, "frame_%04d.json" % i), "w") as fh:
            json.dump(d, fh)
    for i in range(CRIT["p_tensor_frames"]):
        with open(os.path.join(pdir, "frame_%04d.img.f32" % i), "wb") as fh:
            fh.truncate(CRIT["p_tensor_bytes"])      # a sparse file: no disk is used


def _write_run(session, cell, role, d, base_stamps):
    rd = os.path.join("replay", "%s__%s" % (cell, role))
    full = os.path.join(session, rd)
    os.makedirs(full, exist_ok=True)
    jpeg = "jpeg" in role
    periods = (d["jpeg2_periods"] if role == "tt_jpeg_2" and d.get("jpeg2_periods") else d["jpeg_periods"]) if jpeg else [1000.0 / 0.2 / 2] * 14
    t0 = 1795352000.0
    ts = [t0]
    for p in periods:
        ts.append(ts[-1] + p / 1e3)
    n_out = d["n_out"]
    stamps = list(base_stamps)
    if role == "tt_jpeg_1" and d.get("lost1"):
        keep = [i for i in range(15) if i not in d["lost1"]]
        stamps, ts = [stamps[i] for i in keep], [ts[i] for i in keep]
    objs = [{"vx": 0.0 if i < 10 else 1.0, "vy": 0.0 if i < 10 else 0.5, "vz": 0.0} for i in range(100)]
    with open(os.path.join(full, "bboxes.jsonl"), "w") as fh:
        for i, (s, t) in enumerate(zip(stamps, ts)):
            fh.write(json.dumps({"kind": "objects", "idx": i, "stamp_ns": s, "frame_id": "LIDAR_TOP", "t_recv_wall": t, "n": len(objs), "objects": objs}) + "\n")
    with open(os.path.join(full, "images.jsonl"), "w") as fh:
        for i, s in enumerate(stamps):
            for ci, cam in enumerate(("CAM_FRONT", "CAM_BACK", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")):
                fh.write(json.dumps({"cam": cam, "stamp_ns": s + ci * 1_000_000, "t_recv_wall": ts[i] - 0.4 + ci * 0.001}) + "\n")
    with open(os.path.join(full, "debug.jsonl"), "w") as fh:
        for i, (s, t) in enumerate(zip(stamps, ts)):
            rt = 180.0 + (d.get("late_rt", 0.0) if i == d.get("late_index") else 0.0)
            for name, val in (("roundtrip_ms", rt), ("encode_ms", 8.0), ("server_total_ms", 170.0), ("request_bytes", 3.6e6)):
                fh.write(json.dumps({"name": name, "idx": i, "data": val, "stamp_ns": s, "recv_wall": t - 0.0005}) + "\n")
    counts = {k: 0 for k in ("error", "warn", "process_died", "cuda_error", "no_reply", "detection_failed", "to_down", "probation_failed")}
    counts.update(d["counts"])
    counts["cuda_error"] = d["cuda"]
    meta = {"backend": "tt", "frames_in": 16, "outputs_recorded": n_out, "expected_outputs": 15, "node_log_counts": counts}
    if d.get("meta_extra"):
        meta.update(d["meta_extra"])
    with open(os.path.join(full, "replay_meta.json"), "w") as fh:
        json.dump(meta, fh)
    text = "[INFO] fine\n" + "".join(t + "\n" for t in d["texts"]) + "bevformer tt: ready (warm-up 125 ms, server total 121 ms, request 189381 bytes)\n"
    with open(os.path.join(full, "node_log_at_end_of_play.txt"), "w") as fh:
        fh.write(text)
    with open(os.path.join(full, "env_check.txt"), "w") as fh:
        fh.write("backend: tt\nnvidia device nodes in the container: [%s]\nCUDA_VISIBLE_DEVICES: [%s]\n" % (d["env_nv"], d["env_cuda"]))
    with open(os.path.join(full, "gpu_apps_host.txt"), "w") as fh:
        fh.write("".join("%d apps: %s | container_pids: 100 101 102\n" % (1000 + i, d["apps"] or "none") for i in range(5)))
    lossless = "lossless" in role
    mc = {"id": "%s.%s" % (cell, role), "cell": cell, "role": role, "profile": "fast" if role.startswith("ttf") else "accurate", "pass": "lossless" if lossless else "jpeg", "image_format": "png" if lossless else "jpeg",
          "png_compression": CRIT["png_level"] if lossless else None, "jpeg_quality": None if lossless else CRIT["jpeg_quality"], "ref_time_source": "now" if "now" in role else "front_stamp",
          "gated": role in ACC_ROLES, "parity_dump": lossless and role in ACC_ROLES, "timeout_ms": d["timeout_ms"] if not lossless else 3000, "rate": CRIT["lossless_rate"] if lossless else CRIT["jpeg_rate"],
          "tt_ready_line_seen": d["ready"], "warmup_failed_lines": 0}
    mc.update(d.get("mc_extra") or {})
    with open(os.path.join(full, "matrix_cell.json"), "w") as fh:
        json.dump(mc, fh)
    pubs = ["/parameter_events: rcl_interfaces/msg/ParameterEvent", "/rosout: rcl_interfaces/msg/Log", "/tensorrt_bevformer/output_boxes: autoware_perception_msgs/msg/DetectedObjects"] + [
        "/tensorrt_bevformer/debug/tt/%s: autoware_internal_debug_msgs/msg/Float64Stamped" % n for n in ("encode_ms", "request_bytes", "roundtrip_ms", "server_total_ms")] + list(d["extra_pubs"])
    with open(os.path.join(full, "node_info.txt"), "w") as fh:
        fh.write("/tensorrt_bevformer\n  Subscribers:\n    /clock: rosgraph_msgs/msg/Clock\n  Publishers:\n" + "".join("    %s\n" % p for p in pubs) + "  Service Servers:\n    /x/get_parameters: rcl_interfaces/srv/GetParameters\n")
    if lossless and role in ACC_ROLES and not d.get("no_parity"):
        _write_parity(os.path.join(full, "parity"), d["ref_frames"], d.get("parity_mut"))
    return {"cell": cell, "role": role, "dir": rd, "status": d["status_tt"] if role in ACC_ROLES else "ok", "attempt": 1, "kind": "tt", "profile": mc["profile"]}


SYN_BASE = dict(tt={}, tt2={}, f0=(0, 0), jpeg_periods=[500.07 + (i % 3) for i in range(14)], jpeg2_periods=None, lost1=None, a_only=0, a_only2=0, skip_roles=(), counts={}, texts=(), ready=True, status_tt="ok", n_out=15,
                paired=15, identical=True, fmt_diffs=None, labels=None, verdicts=None, qos=None, extra_pubs=(), env_nv="", env_cuda="", apps="", cuda=0, no_parity=False, parity_mut=None, live_h=None, ref_b32=None,
                b32_p50=253.0, b32_slow=0.10, timeout_ms=450, meta_extra=None, mc_extra=None, late_index=None, late_rt=0.0, empty=False, rows=True, with_floors=True, non_decreasing=True)


def _synthetic_cell(session, cell, **kw):
    """The run directories of one bag and its compare.json; returns (runs, compare, ctx). kw overrides the entries of SYN_BASE."""
    d = dict(SYN_BASE)
    d.update(kw)
    d["ref_frames"] = _ref_frames()
    base_stamps = _stamps()
    runs, cmp_runs = {}, {}
    roles = [r for r in ACC_ROLES + STOCK_ROLES + FAST_ROLES if r not in d["skip_roles"]]
    for role in roles:
        runs[role] = _write_run(session, cell, role, d, base_stamps)
        cmp_runs[role] = {"label": role, "duplicate_stamps_dropped": 0, "offered_qos": d["qos"] or dict(STOCK_QOS)}
    cmp_runs["b32"] = {"label": "b32", "duplicate_stamps_dropped": 0, "offered_qos": dict(STOCK_QOS), "objects_per_frame": {"p50": d["b32_p50"]}}
    fz_h, fz_r = FROZEN_FLOORS[cell][FLOOR_PAIR], FROZEN_FLOORS[cell]["R vs B32"]
    live_h = dict(fz_h)
    live_h.update(d["live_h"] or {})
    ref_q = dict(fz_r)
    ref_q.update(d["ref_b32"] or {})
    tt = dict(GOOD_TT)
    tt.update(d["tt"])
    tt2 = dict(GOOD_TT)
    tt2.update(d["tt2"])
    kwc = dict(identical=d["identical"], fmt_diffs=d["fmt_diffs"], labels=d["labels"], verdicts=d["verdicts"], non_decreasing=d["non_decreasing"])
    perfect = dict(GOOD_TT, recall=1.0, precision=1.0, score_p95=0.0, centre_p95=0.0, yaw_p95=0.0, size_p95=0.0, velocity_p95=0.0, label_agreement=1.0, index_min_recall=1.0, index_min_precision=1.0)
    pairs = [_comp("ref", "b32", ref_q), _comp("ref", "b16", dict(GOOD_TT)), _comp("ref_j95", "ref", dict(GOOD_TT, recall=0.994)), _comp("tt_lossless_1", "ref", tt)]
    if d["with_floors"]:
        pairs.append(_comp("b16", "b32", live_h))
    pairs.append(_comp("tt_lossless_1", "b32", tt, paired=d["paired"], f0=d["f0"], empty=d["empty"], rows=d["rows"], **kwc))
    pairs.append(_comp("tt_lossless_2", "b32", tt2, **kwc))
    pairs.append(_comp("tt_lossless_2", "tt_lossless_1", perfect))
    pairs.append(_comp("tt_jpeg_1", "b32", dict(GOOD_TT, recall=0.99), a_only=d["a_only"], paired=15 - d["a_only"], **kwc))
    pairs.append(_comp("tt_jpeg_2", "b32", dict(GOOD_TT, recall=0.99), a_only=d["a_only2"], paired=15 - d["a_only2"], **kwc))
    pairs.append(_comp("tt_jpeg_1", "tt_lossless_1", dict(GOOD_TT, recall=0.99)))
    os.makedirs(os.path.join(session, "compare", cell), exist_ok=True)
    compare = {"runs": cmp_runs, "comparisons": pairs}
    ctx = {"b32_stamps": base_stamps, "b32_slow_share": d["b32_slow"], "b32_publishers": {"/parameter_events", "/rosout", "/tensorrt_bevformer/output_boxes"}, "ref_frames": d["ref_frames"]}
    return runs, compare, ctx


def _run_battery(include_hash=True):
    """The synthetic checks of every criterion. Returns (number of checks, [failed descriptions]). A mutated copy of this file (the mutation tests of test_phase3d_report.py) must make at least one of them fail."""
    import shutil
    import tempfile
    n_ok, failures = [0], []

    def check(cond, what):
        n_ok[0] += 1
        if not cond:
            failures.append(what)
    tmp = tempfile.mkdtemp(prefix="phase3d_report_selftest_")
    try:
        counter = [0]

        def run_case(post=None, cell="p019", with_reported=False, **kw):
            counter[0] += 1
            sess = os.path.join(tmp, "s%d" % counter[0])
            runs, cmp, ctx = _synthetic_cell(sess, cell, **kw)
            if post:
                post(sess, runs, cmp, ctx)
            res = evaluate_cell(cell, runs, cmp, sess, ctx)
            if with_reported:
                reported_cell(cell, runs, cmp, sess, ctx, None, res)
            res["verdict"] = cell_verdict(res)
            return res

        def st(res, k):
            return res["criteria"][k]["status"]

        ok = run_case()
        check(ok["verdict"] == "PASS" and all(st(ok, k) == "PASS" for k in GATED_CRITERIA), "a good cell passes every gated criterion: %s" % ", ".join(k for k in GATED_CRITERIA if st(ok, k) != "PASS"))
        # ---- the thresholds computed from the frozen half-precision spread (hand-computed; the margin policy)
        t19, t90 = thresholds("p019"), thresholds("p090")
        want19 = {"recall": 0.994, "precision": 0.994, "score_p95": 0.0637, "centre_p95": 0.303208, "yaw_p95": 0.137846, "size_p95": 0.013746, "velocity_p95": 0.155036, "label_agreement": 0.994, "index_min_recall": 0.967214, "index_min_precision": 0.964286}
        want90 = {"recall": 0.994, "precision": 0.985754, "score_p95": 0.038902, "centre_p95": 0.276852, "yaw_p95": 0.045928, "size_p95": 0.009072, "velocity_p95": 0.092404, "label_agreement": 0.99194, "index_min_recall": 0.956522, "index_min_precision": 0.925926}
        check(all(abs(t19[k] - v) < 1e-6 for k, v in want19.items()) and t19["frame0_unmatched_max"] == 1, "thresholds of bag 019 = hand-computed (2 x the B16 vs B32 spread, rate loss floor 0.006, index floor 0.02): %s" % {k: round(t19[k], 6) for k in want19})
        check(all(abs(t90[k] - v) < 1e-6 for k, v in want90.items()), "thresholds of bag 090 = hand-computed: %s" % {k: round(t90[k], 6) for k in want90})
        check(CRIT["margin_factor"] == 2.0 and CRIT["rate_loss_floor"] == 0.006 and CRIT["index_loss_floor"] == 0.02 and CRIT["a1_factor_of_nominal"] * CRIT["nominal_input_period_ms"] == 750.105, "the margin policy numbers and the a1 limit 750.105 ms are the pre-registered ones")
        # ---- c1..c10, one at a time, at the boundary and beyond it
        for name, key, good, bad_v in (("c1", "recall", 0.9945, 0.9935), ("c2", "precision", 0.9945, 0.9935)):
            check(st(run_case(tt={key: good}), name) == "PASS" and st(run_case(tt={key: bad_v}), name) == "FAIL", "%s: %s %s passes and %s fails against 0.994 (bag 019)" % (name, key, good, bad_v))
        for name, key, good, bad_v in (("c3", "score_p95", 0.063, 0.065), ("c4", "centre_p95", 0.30, 0.31), ("c5", "yaw_p95", 0.136, 0.139), ("c6", "size_p95", 0.0136, 0.0139), ("c7", "velocity_p95", 0.154, 0.157)):
            check(st(run_case(tt={key: good}), name) == "PASS" and st(run_case(tt={key: bad_v}), name) == "FAIL", "%s: %s %s passes and %s fails against twice the half-precision spread (bag 019)" % (name, key, good, bad_v))
        check(st(run_case(tt={"label_agreement": 0.995}), "c8") == "PASS" and st(run_case(tt={"label_agreement": 0.99}), "c8") == "FAIL", "c8: label agreement 0.995 passes, 0.99 fails against 0.994")
        check(st(run_case(f0=(1, 1)), "c9") == "PASS" and st(run_case(f0=(2, 0)), "c9") == "FAIL" and st(run_case(f0=(0, 2)), "c9") == "FAIL", "c9: frame 0 with one unmatched object on each side passes, two on either side fails")
        check(st(run_case(tt={"index_min_recall": 0.97}), "c10") == "PASS" and st(run_case(tt={"index_min_recall": 0.96}), "c10") == "FAIL" and st(run_case(tt={"index_min_precision": 0.96}), "c10") == "FAIL",
              "c10: worst output index recall 0.97 passes and 0.96 fails against 0.9672, precision 0.96 fails against 0.9643 (bag 019)")
        check(st(run_case(cell="p090", tt={"precision": 0.99}), "c2") == "PASS" and st(run_case(cell="p090", tt={"precision": 0.985}), "c2") == "FAIL", "bag 090 has its own, looser precision threshold (0.9858): 0.99 passes, 0.985 fails")
        check(st(run_case(cell="p090", tt={"recall": 0.9945}), "c1") == "PASS" and st(run_case(cell="p090", tt={"yaw_p95": 0.05}), "c5") == "FAIL" and st(run_case(cell="p090", tt={"yaw_p95": 0.045}), "c5") == "PASS",
              "bag 090: recall 0.9945 passes; yaw p95 0.05 fails and 0.045 passes against 0.0459 (the thresholds are per bag, not pooled)")
        # ---- a value EXACTLY on a threshold passes (the limits are inclusive: a mutation of >= to > or of <= to < must be caught), c9 at its allowance, c10 on both limits; numeric_criteria is called directly so that no
        # rounding of the synthetic comparison moves the value off the threshold
        base_m = metrics(_comp("tt_lossless_1", "b32", dict(GOOD_TT)))
        for cell_, thr_ in (("p019", t19), ("p090", t90)):
            on = dict(base_m, frame0=dict(base_m["frame0"], unmatched_a=thr_["frame0_unmatched_max"], unmatched_b=thr_["frame0_unmatched_max"]), **{k: thr_[k] for k in (
                "recall", "precision", "score_p95", "centre_p95", "yaw_p95", "size_p95", "velocity_p95", "label_agreement", "index_min_recall", "index_min_precision")})
            nc_on = numeric_criteria(on, thr_)
            check(all(nc_on[k]["status"] == "PASS" for k in C_NAMES), "bag %s: a value exactly on every threshold passes (inclusive limits); not passing: %s" % (BAG_OF[cell_], [k for k in C_NAMES if nc_on[k]["status"] != "PASS"]))
            just = {"recall": -1e-9, "precision": -1e-9, "score_p95": 1e-9, "centre_p95": 1e-9, "yaw_p95": 1e-9, "size_p95": 1e-9, "velocity_p95": 1e-9, "label_agreement": -1e-9}
            nc_off = numeric_criteria(dict(on, **{k: thr_[k] + d for k, d in just.items()}, index_min_recall=thr_["index_min_recall"] - 1e-9), thr_)
            check(all(nc_off[k]["status"] == "FAIL" for k in ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c10")), "bag %s: a value 1e-9 beyond every threshold fails; still passing: %s" % (BAG_OF[cell_], [k for k in C_NAMES if nc_off[k]["status"] == "PASS"]))
        # ---- NaN is never a PASS and never silently dropped (max() and sorted() drop it): each statistic, and each of the three size dimensions on its own (max() skips a NaN that is not first)

        def nan_at(*path):
            def f(s, r, c, x):
                node = get_pair(c, "tt_lossless_1", "b32")
                for k in path[:-1]:
                    node = node[k]
                node[path[-1]] = float("nan")
            return f
        ep = "errors_matched_pairs_ge0.2"
        for name, path in (("c2", ("card_rule_by_distance_m", "0.5", "precision")), ("c3", (ep, "score", "p95")), ("c4", (ep, "center_bev_m", "p95")), ("c5", (ep, "yaw_rad", "p95")),
                           ("c6", (ep, "length_rel", "p95")), ("c6", (ep, "width_rel", "p95")), ("c6", (ep, "height_rel", "p95")), ("c7", ("bevformer", "velocity_error_mps", "ge0.2", "p95")),
                           ("c8", ("class_agreement_at_primary_dist", "agreement"))):
            check(st(run_case(nan_at(*path)), name) == "FAIL", "%s: a NaN in %s is a FAIL (not dropped by max() or passed by a comparison)" % (name, "/".join(path[-2:])))
        check(math.isnan(pct([1.0, float("nan"), 3.0, 2.0, 5.0], 0.5)) and math.isnan(pct([500.07] * 12 + [float("nan"), 500.07], 0.99)) and pct([1.0, 3.0, 2.0], 0.5) == 2.0, "pct: a NaN in the input gives NaN (sorted() would leave it in place and select another rank), no NaN gives the nearest rank")

        def nan_time(s, r, c, x):
            path = os.path.join(s, r["tt_jpeg_1"]["dir"], "bboxes.jsonl")
            with open(path) as fh:
                rows = [json.loads(line) for line in fh]
            rows[5]["t_recv_wall"] = float("nan")
            with open(path, "w") as fh:
                fh.write("".join(json.dumps(m) + "\n" for m in rows))
        check(st(run_case(nan_time), "a1") == "FAIL", "a1: a NaN receive time (two NaN periods) is a FAIL, never a silently dropped value")
        e = run_case(empty=True, tt={"recall": 0.0, "precision": 0.0})
        check(st(e, "c1") == "FAIL" and st(e, "c2") == "FAIL" and st(e, "c9") == "FAIL" and "EMPTY" in e["criteria"]["c1"]["note"] and e["verdict"] == "FAIL", "an empty TT list on a baseline that has boxes: c1, c2, c9 FAIL (scored 0), the cell is FAIL, not INCOMPLETE")
        nopairs = run_case(post=lambda s, r, c, x: c["comparisons"].remove(get_pair(c, "tt_lossless_1", "b32")))
        check(all(st(nopairs, k) == "INCOMPLETE" for k in C_NAMES), "no TT lossless against B32 comparison: c1..c10 are INCOMPLETE")
        norows = run_case(rows=False)
        check(st(norows, "c9") == "INCOMPLETE" and st(norows, "c10") == "INCOMPLETE" and st(norows, "c1") == "PASS", "a comparison without the per-output rows: c9 and c10 are INCOMPLETE, c1 is not affected")

        def nan_tt(s, r, c, x):
            get_pair(c, "tt_lossless_1", "b32")["card_rule_by_distance_m"]["0.5"]["recall"] = float("nan")
        check(st(run_case(nan_tt), "c1") == "FAIL", "a NaN recall is never a PASS")
        # ---- the drift check of the frozen floors
        drifted = run_case(live_h={"recall": 0.99})
        check(st(drifted, "c1") == "UNDETERMINED" and "FLOOR DRIFT" in drifted["criteria"]["c1"]["note"] and drifted["verdict"] == "UNDETERMINED", "the in-session B16 floor differs from the frozen one: criteria that would PASS are UNDETERMINED (the floor drifted)")
        check(st(run_case(live_h={"recall": 0.99}, tt={"recall": 0.5}), "c1") == "FAIL", "a drift does not turn a FAIL against the frozen floor into anything else")
        nofl = run_case(with_floors=False)
        check(st(nofl, "c1") == "INCOMPLETE" and "NO IN-SESSION FLOOR" in nofl["criteria"]["c1"]["note"] and st(run_case(with_floors=False, tt={"recall": 0.5}), "c1") == "FAIL", "no in-session B16 comparison: a PASS is not claimed (INCOMPLETE), a FAIL stays a FAIL")
        check(floor_drift({"recall": 0.9}, {"recall": 0.90005}) == [] and len(floor_drift({"recall": 0.9}, {"recall": 0.9002})) == 1 and len(floor_drift({"recall": 0.9}, {"recall": None})) == 1 and len(floor_drift({"recall": 0.9}, {"recall": float("nan")})) == 1,
              "floor_drift: tolerance 1e-4, a missing or NaN value is a drift")
        check(set(FROZEN_FLOORS) == set(GATED_CELLS) and all(FLOOR_PAIR in FROZEN_FLOORS[c] and "R vs B32" in FROZEN_FLOORS[c] and len(FROZEN_FLOORS[c][FLOOR_PAIR]) == 12 for c in FROZEN_FLOORS), "a frozen floor exists for every gated cell: the half-precision pair and R, 12 quantities each")
        # ---- c0: the instrument
        c0 = run_case(ref_b32={"recall": 0.95})
        check(st(c0, "c0") == "UNDETERMINED" and all(st(c0, k) == "UNDETERMINED" for k in B32_READING) and c0["verdict"] == "UNDETERMINED" and "BASELINE ANOMALOUS" in c0["criteria"]["c1"]["note"],
              "c0: R against B32 below 0.99 makes the baseline anomalous: b and c1..c10 are UNDETERMINED (not FAIL)")
        c0b = run_case(ref_b32={"recall": 0.95}, tt={"recall": 0.5}, jpeg_periods=[800.0] * 14)
        check(st(c0b, "a1") == "FAIL" and c0b["verdict"] == "FAIL", "c0: a criterion that does not read B32 (a1) still FAILs the cell next to an anomalous baseline")
        # ---- a1, a3, a4
        check(st(run_case(jpeg_periods=[500.07] * 13 + [750.0]), "a1") == "PASS" and st(run_case(jpeg_periods=[500.07] * 13 + [750.2]), "a1") == "FAIL", "a1: output period p99 750.0 ms passes and 750.2 ms fails against 750.105 ms (14 periods: the p99 is the maximum)")
        check(st(run_case(jpeg2_periods=[500.07] * 13 + [800.0]), "a1") == "FAIL", "a1 covers the JPEG repeat too: one slow second run fails the criterion")
        s_ = run_case(jpeg_periods=[500.07] * 13 + [700.0])
        check(st(s_, "a1") == "PASS" and s_["reported"]["a1_strict_reading"]["runs"]["tt_jpeg_1"]["within_strict"] is False, "the strict 1.2 x reading (600.084 ms) is REPORTED and does not gate: 700 ms passes a1 and fails the strict reading")
        lost = run_case(lost1=[1], a_only=1)
        check(st(lost, "a3") == "FAIL" and st(lost, "a1") == "FAIL" and st(run_case(), "a3") == "PASS", "a3: one output that B32 publishes and TT does not fails (no first-output excuse), and the gap fails a1 as well")
        check(st(run_case(jpeg_periods=[600.0] * 14), "a4") == "FAIL" and st(run_case(jpeg_periods=[600.0] * 14), "a1") == "PASS" and st(run_case(jpeg_periods=[530.0] * 14), "a4") == "FAIL" and st(run_case(jpeg_periods=[520.0] * 14), "a4") == "PASS",
              "a4: a mean rate of 1.667 Hz (600 ms) fails 1.9 Hz although a1 passes; 1.887 Hz (530 ms) fails; 1.923 Hz (520 ms) passes")
        check(st(run_case(skip_roles=("tt_jpeg_2",)), "a1") == "INCOMPLETE" and st(run_case(skip_roles=("tt_jpeg_2",)), "a3") == "INCOMPLETE" and st(run_case(skip_roles=("tt_jpeg_2",)), "a4") == "INCOMPLETE",
              "a missing JPEG repeat makes a1, a3, a4 INCOMPLETE (stability: never a silent PASS)")
        check(st(run_case(skip_roles=("tt_jpeg_1", "tt_jpeg_2")), "a1") == "INCOMPLETE", "no JPEG runs at all: a1 INCOMPLETE")
        # ---- a2
        a2 = run_case(counts={"detection_failed": 2})
        check(st(a2, "a2") == "FAIL" and "detection_failed" in a2["criteria"]["a2"]["note"], "a2: a 'detection failed:' line in a TT node log fails")
        check(st(run_case(counts={"to_down": 1}), "a2") == "FAIL" and st(run_case(counts={"probation_failed": 1}), "a2") == "FAIL" and st(run_case(counts={"no_reply": 1}), "a2") == "FAIL", "a2: '-> Down', 'probation request failed' and 'no reply within' lines fail")
        check(st(run_case(texts=("[ERROR] bevformer tt: stream restart: counter went back to 0",)), "a2") == "FAIL" and st(run_case(texts=("[ERROR] bevformer tt: warm-up failed: timeout",)), "a2") == "FAIL"
              and st(run_case(texts=("[WARN] bevformer tt: stream: first reply is frame 3",)), "a2") == "FAIL" and st(run_case(texts=("[WARN] bevformer tt: 2 implausible box(es) left out of this set",)), "a2") == "FAIL", "a2: stream restart, warm-up failed, stream jump and implausible box lines each fail")
        check(st(run_case(texts=("[WARN] bevformer tt: the front camera stamp went backwards",)), "a2") == "PASS", "a2: the stamp-went-backwards WARN is not gated (it is in the unexplained list)")
        # ---- b
        check(st(run_case(identical=False), "b") == "FAIL", "b: a format mismatch fails")
        check(st(run_case(fmt_diffs=["matched pairs: 105 of 1000 differ in twist populated"]), "b") == "PASS" and st(run_case(fmt_diffs=["matched pairs: 160 of 1000 differ in twist populated"]), "b") == "FAIL",
              "b: the reply's 1 mm/s rounding is tolerated up to B32's own 10 % of slow boxes + 5 points: 10.5 % passes, 16 % fails")
        check(st(run_case(fmt_diffs=["header.frame_id sets differ: ['base_link'] vs ['LIDAR_TOP']"]), "b") == "FAIL", "b: any other difference fails even next to the tolerated twist rounding")
        check(st(run_case(verdicts={"frame_id_is_LIDAR_TOP": False}), "b") == "FAIL" and st(run_case(verdicts={"existence_probability_zero_everywhere": False}), "b") == "FAIL" and st(run_case(verdicts={"has_twist_false_everywhere": False}), "b") == "FAIL",
              "b: frame_id other than LIDAR_TOP, an existence_probability that is not 0 and a set has_twist each fail")
        check(st(run_case(labels={"CAR": 10, "FOO": 1}), "b") == "FAIL" and st(run_case(labels={"CAR": 10}), "b") == "PASS", "b: a label outside the stock six fails; a TT list that lacks a label is not a format difference (the c criteria see it)")
        check(st(run_case(qos={"reliability": "2", "durability": "2", "history": "1", "depth": "1"}), "b") == "FAIL" and st(run_case(extra_pubs=("/tensorrt_bevformer/debug/pipeline_ms: x/msg/Y",)), "b") == "FAIL",
              "b: a QoS other than reliable / volatile / keep last 1 fails; a published topic other than debug/tt fails")
        check(st(run_case(paired=14), "b") == "FAIL", "b: header stamps that are not B32's (14 of 15 paired) fail the stamp rule")
        check(st(run_case(non_decreasing=False), "b") == "FAIL", "b: stamps that are not non-decreasing fail")
        check(st(run_case(post=lambda s, r, c, x: os.remove(os.path.join(s, r["tt_jpeg_1"]["dir"], "node_info.txt"))), "b") == "INCOMPLETE", "b: no node_info.txt (the published topics cannot be listed) is INCOMPLETE")
        check(st(run_case(b32_slow=None) if False else run_case(post=lambda s, r, c, x: x.update(b32_slow_share=None)), "b") == "FAIL", "b: without B32's slow-velocity share the twist allowance cannot be computed: FAIL with the reason")
        check(st(run_case(post=lambda s, r, c, x: c["runs"]["tt_lossless_1"].update(offered_qos=None)), "b") == "INCOMPLETE", "b: an offered QoS that cannot be read is INCOMPLETE")

        def malformed(sess, runs, cmp, ctx):
            del get_pair(cmp, "tt_jpeg_1", "b32")["format"]
        mal = run_case(malformed)
        check(st(mal, "b") == "FAIL" and st(mal, "a1") == "PASS", "a criterion whose comparison is malformed is FAIL with the reason (caught), the others are kept: %s" % mal["criteria"]["b"]["note"][:100])
        # ---- p: input parity
        check(st(run_case(no_parity=True), "p") == "INCOMPLETE", "p: no parity dump is INCOMPLETE")

        def mut(f):
            return lambda i, d: f(i, d) if i == 3 else None

        def lid(i, d):
            d["lidar2img"] = [v * 1.001 for v in d["lidar2img"]]
        check(st(run_case(parity_mut=mut(lid)), "p") == "FAIL", "p: lidar2img sum 0.1 % away from the reference's fails (limit 1e-6)")

        def cb(i, d):
            d["can_bus_processed"][2] += 0.01
        check(st(run_case(parity_mut=mut(cb)), "p") == "FAIL", "p: can_bus 1e-2 away from the reference's fails (limit 1e-4)")

        def prev(i, d):
            d["use_prev_bev"] = 0.0
        check(st(run_case(parity_mut=mut(prev)), "p") == "FAIL", "p: use_prev_bev differing from the reference's fails")

        def stamp(i, d):
            d["front_stamp_ns"] += 1_000_000
        check(st(run_case(parity_mut=mut(stamp)), "p") == "FAIL", "p: a front stamp that is not B32's output stamp fails")

        def reftime(i, d):
            d["ref_time_s"] += 0.5
        check(st(run_case(parity_mut=mut(reftime)), "p") == "FAIL", "p: ref_time 0.5 s after the front stamp (ref_time_source now) fails")

        def nan_ref_time(i, d):
            d["ref_time_s"] = float("nan")
        check(st(run_case(parity_mut=mut(nan_ref_time)), "p") == "FAIL", "p: a NaN ref_time fails (a NaN is not 'within the tolerance')")

        def nan_cb(i, d):
            d["can_bus_processed"][2] = float("nan")
        check(st(run_case(parity_mut=mut(nan_cb)), "p") == "FAIL", "p: a NaN in the node's processed can_bus fails (max() would drop it)")

        def nan_lid(i, d):
            d["lidar2img"][0] = float("nan")
        check(st(run_case(parity_mut=mut(nan_lid)), "p") == "FAIL" and rel(float("nan"), 1.0) == float("inf"), "p: a NaN in lidar2img fails; rel() turns a NaN into an infinite difference")

        def intr(i, d):
            d["request"]["calibration"]["cameras"]["CAM_BACK"]["intrinsics"][0][0] *= 1.01
        check(st(run_case(parity_mut=mut(intr)), "p") == "FAIL", "p: an intrinsic of the request that is not the node's fails")

        def ego(i, d):
            d["request"]["ego"]["accel"][0] += 1.0
        check(st(run_case(parity_mut=mut(ego)), "p") == "FAIL", "p: an ego slot of the request that is not the node's can_bus fails")

        def rst(i, d):
            d["request"]["stream"]["reset"] = True
        check(st(run_case(parity_mut=mut(rst)), "p") == "FAIL", "p: reset true on a production request fails")

        def sid(i, d):
            d["request"]["stream"]["id"] = "other"
        check(st(run_case(parity_mut=mut(sid)), "p") == "FAIL", "p: more than one stream id fails")
        check(st(run_case(post=lambda s, r, c, x: os.remove(os.path.join(s, r["tt_lossless_1"]["dir"], "parity", "frame_0007.json"))), "p") == "FAIL", "p: 14 parity dumps instead of 15 fail")
        check(st(run_case(post=lambda s, r, c, x: os.truncate(os.path.join(s, r["tt_lossless_2"]["dir"], "parity", "frame_0000.img.f32"), 1000)), "p") == "FAIL", "p: a float image tensor of the wrong size fails")
        check(st(run_case(post=lambda s, r, c, x: x.update(ref_frames=None)), "p") == "INCOMPLETE", "p: no reference run info: the inputs cannot be compared with the reference's, INCOMPLETE")
        # ---- d
        check(st(run_case(env_nv="/dev/nvidia0"), "d") == "FAIL" and st(run_case(env_cuda="unset"), "d") == "FAIL" and st(run_case(cuda=1), "d") == "FAIL", "d: a GPU device node, an unset CUDA_VISIBLE_DEVICES, a CUDA error line each fail")
        check(st(run_case(apps="100, python3, 400 MiB;"), "d") == "FAIL" and st(run_case(apps="777, other, 10 MiB;"), "d") == "PASS", "d: a compute pid of the container on the host GPU fails, an unrelated pid does not")
        check(st(run_case(apps="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."), "d") == "INCOMPLETE", "d: an nvidia-smi error text in the sampler is not evidence: INCOMPLETE")
        def put_text(path, text):
            with open(path, "w") as fh:
                fh.write(text)
        gpu_env = "nvidia device nodes in the container: [/dev/nvidia0]\nCUDA_VISIBLE_DEVICES: []\n"
        fast_bad = run_case(post=lambda s, r, c, x: put_text(os.path.join(s, r["ttf_jpeg_1"]["dir"], "env_check.txt"), gpu_env))
        check(st(fast_bad, "d") == "FAIL", "d: a GPU device in a FAST-profile run fails d (the module is GPU-free whatever the profile)")
        stock_bad = run_case(post=lambda s, r, c, x: put_text(os.path.join(s, r["tt_now_jpeg_1"]["dir"], "env_check.txt"), gpu_env))
        check(st(stock_bad, "d") == "FAIL", "d: a GPU device in a STOCK-TIMING run (tt_now_jpeg_1, role of STOCK_ROLES) fails d (every TT run of every profile and pass)")
        check(st(run_case(post=lambda s, r, c, x: put_text(os.path.join(s, r["tt_now_jpeg_1"]["dir"], "gpu_apps_host.txt"), "".join("%d apps: 100, python3, 400 MiB; | container_pids: 100 101 102\n" % (1000 + i) for i in range(5)))), "d") == "FAIL",
              "d: a compute pid of a stock-timing run's container on the host GPU fails d")
        # ---- e
        check(st(run_case(status_tt="bad_result"), "e") == "FAIL" and "dies after its ready line" in run_case(status_tt="bad_result")["criteria"]["e"]["note"], "e: a run recorded as bad_result fails (a node that dies after its ready line is a failed run, no retry)")
        check(st(run_case(n_out=14), "e") == "FAIL" and st(run_case(ready=False), "e") == "FAIL" and st(run_case(paired=14), "e") == "FAIL", "e: 14 outputs, a missing ready line and a comparison that paired 14 of 15 outputs each fail")
        check(st(run_case(meta_extra={"failed": {"rc": 4, "reason": "x", "sut": True}}), "e") == "FAIL" and st(run_case(meta_extra={"node_log_counts": {"process_died": 1}}), "e") == "FAIL", "e: a `failed` block and a 'process has died' line fail")
        check(st(run_case(status_tt="infra_failed"), "e") == "INCOMPLETE" and st(run_case(skip_roles=("tt_lossless_2",)), "e") == "INCOMPLETE", "e: an infrastructure failure and a missing run are INCOMPLETE (nothing is known), not FAIL")
        check(st(run_case(b32_p50=1.0), "e") == "UNDETERMINED", "e: a B32 with fewer than 2 objects per frame compares nothing: UNDETERMINED")
        check(st(run_case(post=lambda s, r, c, x: c["comparisons"].remove(get_pair(c, "tt_jpeg_1", "b32"))), "e") == "INCOMPLETE", "e: a missing comparison is INCOMPLETE")
        # ---- the repeat (reported): run 2 disagreeing with run 1 is a finding, never a change of the verdict
        rp = run_case(tt2={"recall": 0.98})
        check(st(rp, "c1") == "PASS" and rp["reported"]["repeat_disagrees"] == ["c1"] and rp["verdict"] == "PASS", "the TT repeat: run 2 below the threshold where run 1 passes is listed as REPEAT DISAGREES and does not change the verdict (run 1 decides)")
        check(run_case()["reported"]["repeat_disagrees"] == [], "the TT repeat: two equal runs disagree on nothing")
        # ---- the pure functions
        check(worst(["PASS", "UNDETERMINED"]) == "UNDETERMINED" and worst(["FAIL", "INCOMPLETE", "PASS"]) == "FAIL" and worst(["INCOMPLETE", "UNDETERMINED"]) == "INCOMPLETE" and worst(["PASS", "BOGUS"]) == "INCOMPLETE" and worst([]) == "INCOMPLETE",
              "FAIL > INCOMPLETE > UNDETERMINED > PASS; a status nobody foresaw is INCOMPLETE")
        check(pct([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], 0.99) == 14 and pct([5.0], 0.99) == 5.0 and pct([3, 1, 2], 0.5) == 2, "pct: the nearest-rank rule (14 values: p99 is the maximum)")
        rule = lambda p99, png=100.0: deadline_rule({"idle_roundtrip": {"p99_ms": p99}, "transports": {"png1": {"client_ms": png}}})
        check(rule(100.0)["jpeg_timeout_ms"] == 450 and rule(300.0)["jpeg_timeout_ms"] == 450 and rule(310.0)["jpeg_timeout_ms"] == 500 and rule(400.0)["jpeg_timeout_ms"] == 600 and rule(466.0)["jpeg_timeout_ms"] == 700
              and rule(500.0)["jpeg_timeout_ms"] == 700 and "cap_binds" in rule(500.0)["notes"] and "raised" in rule(400.0)["notes"] and rule(None)["jpeg_timeout_ms"] == 450 and "no_idle_p99" in rule(None)["notes"],
              "deadline rule (decision O1): idle p99 100 / 300 ms keep 450, 310 gives 500, 400 gives 600, 466 gives 700, 500 hits the cap 700 and records cap_binds, no p99 keeps the start value")
        check(rule(100.0, 400.0)["lossless_timeout_ms"] == 3000 and rule(100.0, 900.0)["lossless_timeout_ms"] == 4000 and "lossless_raised" in rule(100.0, 900.0)["notes"] and rule(100.0)["jpeg_output_period_budget_reachable"] is True and rule(500.0)["jpeg_output_period_budget_reachable"] is False,
              "deadline rule: lossless 3000 ms or 4 x the PNG round trip rounded up to 500 ms; the 1.5 x margin is reachable within the cap only up to an idle p99 of 466 ms")
        okc = {"kind": "chip", "failed": 0, "warned": 1, "checks": [{"status": "PASS"}] * 58}
        check(contract_criterion(okc)["status"] == "PASS" and contract_criterion(dict(okc, failed=2))["status"] == "FAIL" and contract_criterion(None)["status"] == "INCOMPLETE" and "NOT the chip" in contract_criterion(dict(okc, kind="stub"))["note"],
              "k: the contract check passes with 0 FAIL, fails with FAIL rows, is INCOMPLETE when absent, a non-chip kind is labelled")
        check(numeric_deviations(["[numeric] --jpeg-cap-ms 700 instead of 450: the deadline rule may raise", "[numeric] --rate 0.5 instead of 0.2", "plain note"]) == ["--rate 0.5 instead of 0.2"],
              "the pre-registered cap (decision O1: --jpeg-cap-ms 700) is not a deviation, any other [numeric] line is")
        check(numeric_deviations(["[numeric] --jpeg-cap-ms 450 instead of 700: the cap of the JPEG deadline rule is not the lead's"]) == ["--jpeg-cap-ms 450 instead of 700: the cap of the JPEG deadline rule is not the lead's"],
              "the matrix's current wording of a cap other than the pre-registered 700 (the older rule, 450) is a [numeric] deviation")
        check(len(PAIRS) == len(set(PAIRS)) and all(a != b for b, a, _k in PAIRS) and ("tt_lossless_1", "b32", "cross") in PAIRS, "the pair list has no duplicate and no self pair and holds the gating pair")
        # ---- a whole session: two bags, the exit verdict is the worst, the report renders
        sess = os.path.join(tmp, "full")
        logs = os.path.join(tmp, "logs")
        runs_all = []
        for cell, kw in (("p019", {}), ("p090", {"tt": {"recall": 0.9}})):
            runs, cmp, ctx = _synthetic_cell(sess, cell, **kw)
            runs_all += list(runs.values())
            with open(os.path.join(sess, "compare", cell, "compare.json"), "w") as fh:
                json.dump(cmp, fh)
            bag = BAG_OF[cell]
            bd = os.path.join(logs, BASELINE_DIRS["b32"].format(bag=bag))
            os.makedirs(bd, exist_ok=True)
            with open(os.path.join(bd, "bboxes.jsonl"), "w") as fh:
                for i, s in enumerate(ctx["b32_stamps"]):
                    fh.write(json.dumps({"kind": "objects", "idx": i, "stamp_ns": s, "t_recv_wall": 1.0 + i, "objects": [{"vx": 0.0 if j < 10 else 1.0, "vy": 0.0 if j < 10 else 1.0, "vz": 0.0} for j in range(100)]}) + "\n")
            with open(os.path.join(bd, "node_info.txt"), "w") as fh:
                fh.write("/tensorrt_bevformer\n  Publishers:\n    /parameter_events: x/msg/Y\n    /rosout: x/msg/Y\n    /tensorrt_bevformer/output_boxes: x/msg/Y\n  Service Servers:\n")
            rd = os.path.join(logs, BASELINE_DIRS["ref"].format(bag=bag))
            os.makedirs(rd, exist_ok=True)
            with open(os.path.join(rd, "ref_run_info.json"), "w") as fh:
                json.dump({"frames": ctx["ref_frames"]}, fh)
        os.makedirs(os.path.join(sess, "contract", "accurate"), exist_ok=True)
        with open(os.path.join(sess, "contract", "accurate", "contract.json"), "w") as fh:
            json.dump(dict(okc, idle_roundtrip={"p99_ms": 150.0}, transports={"png1": {"client_ms": 400.0}}), fh)
        with open(os.path.join(sess, "contract", "deadline_decision.json"), "w") as fh:
            json.dump({"accurate": {"jpeg_timeout_ms": 450, "lossless_timeout_ms": 3000, "constants": {"jpeg_start_ms": 450, "jpeg_cap_ms": 700, "jpeg_margin": 1.5, "step_ms": 50, "lossless_start_ms": 3000, "lossless_margin": 4.0}}}, fh)
        for prof in ("accurate", "fast"):
            os.makedirs(os.path.join(sess, "server", prof), exist_ok=True)
            with open(os.path.join(sess, "server", prof, "container_devices.json"), "w") as fh:
                json.dump({"Devices": [{"PathOnHost": "/dev/tenstorrent/0"}], "DeviceRequests": None}, fh)
            with open(os.path.join(sess, "server", prof, "gpu_apps_server.txt"), "w") as fh:
                fh.write("".join("%d apps: none | container_pids: 900 901\n" % (2000 + i) for i in range(6)))
        man = {"runs": runs_all, "deviations": ["synthetic"], "started_utc": "2026-11-22T00:00:00Z"}
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man, fh)
        rep = evaluate_session(sess, logs_root=logs, verify=False)
        check(rep["exit_condition"]["verdict"] == "FAIL" and rep["cells"]["p019"]["verdict"] == "PASS" and rep["cells"]["p090"]["verdict"] == "FAIL" and rep["contract_criterion"]["status"] == "PASS",
              "exit condition: one failing gated cell makes the exit verdict FAIL (p019 %s, p090 %s)" % (rep["cells"]["p019"]["verdict"], rep["cells"]["p090"]["verdict"]))
        md = render_md(rep)
        check("A PASS means" in md and "Comparison table, bag 019" in md and "Speed table, bag 090" in md and "NOT TensorRT" in md and "Cell verdict **p090**: FAIL" in md and "## Unexplained" in md,
              "the report prints what a PASS means, the comparison table with the labelled baselines, the speed table and the unexplained section")
        check(rep["plan_wording"]["verdict"].startswith("table present and GPU hidden in every TT run: yes") and "says nothing about accuracy" in rep["plan_wording"]["verdict"], "the PLAN's wording is reported separately and says what it does not cover")
        check(rep["cells"]["p019"]["comparison"]["agreement"]["TT accurate (lossless pass)"]["b32"]["recall"] == GOOD_TT["recall"], "the comparison table holds the TT accurate row against B32")
        check(any("p090 c1 is FAIL" in u for u in rep["unexplained"]) and any("deviation: synthetic" in u for u in rep["unexplained"]), "the unexplained list holds the failing criterion and the deviation")
        man2 = dict(man, fake_server="stub")
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(man2, fh)
        rep2 = evaluate_session(sess, logs_root=logs, verify=False)
        check(rep2["plan_wording"]["verdict"].startswith("not applicable") and "REHEARSAL, NOT A TT RESULT" in render_md(rep2) and rep2["server_gpu"] == {}, "a rehearsal does not print 'yes' for the PLAN's wording, is bannered, and has no server container to check")
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(dict(man, runs=[r for r in runs_all if r["cell"] != "p090"]), fh)
        check(evaluate_session(sess, logs_root=logs, verify=False)["exit_condition"]["verdict"] == "INCOMPLETE", "a gated cell missing from the manifest (the present one passing): INCOMPLETE")
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(dict(man, runs=[r for r in runs_all if r["cell"] != "p019"]), fh)
        check(evaluate_session(sess, logs_root=logs, verify=False)["exit_condition"]["verdict"] == "FAIL", "a gated cell missing does NOT hide the FAIL of the one that is present (p090 fails, p019 absent: FAIL, not INCOMPLETE)")
        with open(os.path.join(sess, "contract", "accurate", "contract.json"), "w") as fh:
            json.dump(dict(okc, failed=3), fh)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(dict(man, runs=[r for r in runs_all if r["cell"] != "p090"]), fh)
        check(evaluate_session(sess, logs_root=logs, verify=False)["exit_condition"]["verdict"] == "FAIL", "a failing contract check with a gated cell missing is FAIL (an aborted session is exactly where cells are missing)")
        with open(os.path.join(sess, "contract", "accurate", "contract.json"), "w") as fh:
            json.dump(dict(okc, idle_roundtrip={"p99_ms": 150.0}, transports={"png1": {"client_ms": 400.0}}), fh)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(dict(man, deviations=["[numeric] --rate 0.5 instead of 0.2", "[numeric] --jpeg-cap-ms 700 instead of 450: x"], runs=[r for r in runs_all if r["cell"] != "p090"]), fh)
        rep5 = evaluate_session(sess, logs_root=logs, verify=False)
        check("NOT UNDER PRE-REGISTERED CONDITIONS: --rate 0.5 instead of 0.2" in rep5["exit_condition"]["headline"] and "--jpeg-cap-ms" not in rep5["exit_condition"]["headline"].split("[INTEGRITY")[0] and rep5["plan_wording"]["verdict"].startswith("not applicable"),
              "a numeric deviation makes the headline 'NOT UNDER PRE-REGISTERED CONDITIONS' and the PLAN wording 'not applicable'; the pre-registered cap is not listed as one")
        with open(os.path.join(sess, "contract", "deadline_decision.json"), "w") as fh:
            json.dump({"accurate": {"jpeg_timeout_ms": 300, "lossless_timeout_ms": 3000, "constants": {"jpeg_cap_ms": 450}}}, fh)
        with open(os.path.join(sess, "manifest.json"), "w") as fh:
            json.dump(dict(man, runs=[r for r in runs_all if r["cell"] != "p090"]), fh)
        rep6 = evaluate_session(sess, logs_root=logs, verify=False)
        check("NOT UNDER PRE-REGISTERED CONDITIONS" in rep6["exit_condition"]["headline"] and any("cap" in x for x in rep6["conditions"]) and any("deadline used" in x for x in rep6["conditions"]),
              "a deadline decision with the old cap 450 or a JPEG deadline the rule does not give is a departure from the pre-registered conditions")
        check(headline("PASS", {}, {"status": "PASS"}, []).startswith("PASS (within the pre-registered margin of the half-precision TensorRT spread") and headline("FAIL", {}, {"status": "PASS"}, [], ["x"]).startswith("FAIL (NOT UNDER"), "headline wording")
        # ---- the baseline pins
        saved = dict(BASELINE_PINS)
        try:
            os.makedirs(os.path.join(logs, "trt_front", "pin"), exist_ok=True)
            pf = os.path.join(logs, "trt_front", "pin", "f.txt")
            with open(pf, "w") as fh:
                fh.write("abc")
            BASELINE_PINS.clear()
            BASELINE_PINS["trt_front/pin/f.txt"] = hashlib.sha256(b"abc").hexdigest()
            BASELINE_PINS["trt_front/pin/missing.txt"] = "0" * 64
            n, probs = verify_baselines(logs)
            check(n == 1 and len(probs) == 1 and probs[0].startswith("missing"), "verify_baselines: a missing pinned file is a problem")
            with open(pf, "w") as fh:
                fh.write("abd")
            n, probs = verify_baselines(logs)
            check(any(p.startswith("sha256 differs") for p in probs), "verify_baselines: a pinned file whose content changed is a problem")
            try:
                evaluate_session(sess, logs_root=logs, verify=True)
                check(False, "evaluate_session refuses when a pinned baseline file differs")
            except BaselineError:
                check(True, "evaluate_session refuses (BaselineError) when a pinned baseline file differs")
        finally:
            BASELINE_PINS.clear()
            BASELINE_PINS.update(saved)
        # ---- the localisation of a late output (decision L12): where does the extra time sit
        late = run_case(with_reported=True, jpeg_periods=[500.07] * 4 + [900.0] + [500.07] * 9, late_index=5, late_rt=400.0)
        lo = late["reported"]["late_outputs"]["tt_jpeg_1"]["late"]
        check(len(lo) == 1 and lo[0]["output_index"] == 5 and lo[0]["roundtrip_ms"] == 580.0, "a late output is found by its period and carries its debug values")
        # ---- the compare plan
        plans = compare_plan(sess, {"runs": runs_all}, os.path.join(tmp, "cmp"), logs)
        check(len(plans) == 2 and "b32=" + os.path.join(logs, "trt_front", "p019_fs_fp32_r1") in " ".join(plans[0]["argv"]) and "tt_lossless_1:b32:cross" in plans[0]["pairs"] and not any(p.startswith("tt_jpeg_1:tt_jpeg_2") for p in plans[0]["pairs"]),
              "the compare plan names the baselines and the TT runs of each bag and only pairs whose two runs exist")
        # ---- the fingerprints
        if include_hash:
            with open(os.path.abspath(__file__), encoding="utf-8") as fh:
                src = fh.read()
            ch, lh = own_hashes()
            check(ch == PREREGISTERED_CRIT_SHA16, "the CRIT block of this file has the pre-registered sha256 prefix %s" % PREREGISTERED_CRIT_SHA16)
            check(lh == PREREGISTERED_LOGIC_SHA16, "the FROZEN LOGIC block of this file has the pre-registered sha256 prefix %s" % PREREGISTERED_LOGIC_SHA16)
            check(runtime_digest() == PREREGISTERED_RUNTIME_SHA16, "the runtime digest of the criteria in force is the pre-registered %s" % PREREGISTERED_RUNTIME_SHA16)
            _m = CRIT["margin_factor"]
            try:
                CRIT["margin_factor"] = 3.0
                digest_tampered = runtime_digest()
            finally:
                CRIT["margin_factor"] = _m
            check(digest_tampered != runtime_digest(), "TAMPER: a CRIT number changed AFTER the frozen block, at run time, changes the runtime digest although the text hashes would not see it")
            check(crit_block_hash(src.replace('"margin_factor": ' '2.0', '"margin_factor": ' '3.0')) != PREREGISTERED_CRIT_SHA16 and logic_block_hash(src.replace('"margin_factor": ' '2.0', '"margin_factor": ' '3.0')) == lh,
                  "TAMPER: changing one number of the CRIT block changes the CRIT hash and leaves the logic hash")
            check(logic_block_hash(src.replace('"recall": 1.0 - max(M * (1.0 - F["recall"]), ' 'Lr)', '"recall": 1.0 - max(M * (1.0 - F["recall"]), 0.0)')) != lh and logic_block_hash(src.replace('GATED_CELLS = ("p019", ' '"p090")', 'GATED_CELLS = ("p019",)')) != lh,
                  "TAMPER: a change of a threshold formula or of the gated cells changes the logic hash")
            check(crit_block_hash(src.replace("REVISIONS = " "1", "REVISIONS = 2")) == ch and logic_block_hash(src.replace("REVISIONS = " "1", "REVISIONS = 2")) == lh, "changing anything outside the two blocks (the revision count, the renderer) changes neither hash")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return n_ok[0], failures


def selftest():
    n, failures = _run_battery(include_hash=True)
    for f in failures:
        print("FAIL " + f)
    print("selftest: %d checks, %d failed" % (n, len(failures)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
