#!/usr/bin/env python3
"""test_compare_bevdet.py - tests of the Phase 3c additions to compare_detections.py (profile bevdet, score band 0.2, velocity decoder, per output index report, strict variant, the model card's
agreement rule, run files, the probe recorder reader) with SYNTHETIC data only (no ROS, no bag, no chip, no GPU, no torch). Run on any host python3 with numpy:

    python3 scripts/autoware/test_compare_bevdet.py

REGRESSION GUARD: the default profile (centerpoint, the tool as Phases 3a and 3b used it) must give byte-identical JSON, markdown and CSV rows. GOLDEN_SHA256 was computed by the tool of commit
1939d2e (the version before these additions) on the scenario of build_default_scenario(); the same scenario through the extended tool must hash to the same value. Exit code 0 only if every test passes.
"""
import copy
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_detections as cd  # noqa: E402
import ref_bevdet_cpu as rb  # noqa: E402

GOLDEN_SHA256 = "db51cd36e272a5bcd78c3583c39b1254edb0ffd7034eb56054713e96368d70e0"     # tool of commit 1939d2e, build_default_scenario(), json + markdown + csv rows
T0 = 1_557_540_817_250_004_053
PERIOD = 500_000_000


def mk(score=0.5, label=1, x=0.0, y=0.0, yaw=0.0, v=None, **kw):
    """An object as the BEVDet node publishes it: twist.linear.x = |v|, angular.z = 2 (atan2(vy, vx) - yaw)."""
    o = cd.Obj(score=score, label=label, x=x, y=y, z=0.7, yaw=yaw, length=kw.get("length", 4.5), width=kw.get("width", 1.9), height=1.6, n_cls=1, cls_prob=1.0)
    if v is not None:
        vx, vy = v
        o.has_twist, o.lin, o.ang = True, (math.hypot(vx, vy), 0.0, 0.0), (0.0, 0.0, 2.0 * (math.atan2(vy, vx) - yaw))
    return o


def frames_of(objs_by_frame, t0=T0, step=PERIOD):
    return [cd.Frame(t0 + k * step, None, "base_link", objs) for k, objs in enumerate(objs_by_frame)]


def run_of(label, frames):
    r = cd.RunData(label, "synthetic:" + label)
    r.frames = frames
    r.type_str = "autoware_perception_msgs/msg/DetectedObjects"
    return r


def bevdet_cfg(**kw):
    c = {"dists": cd.DEFAULT_DISTS, "ious": cd.DEFAULT_IOUS, "primary_dist": 0.5, "primary_iou": 0.5, "topic": "t", "extras": set(cd.PROFILES["bevdet"]["extras"]), "frame_step": 5, "expect_frames": None}
    c.update(kw)
    return c


class Profile:
    """with Profile('bevdet'): ... restores the default profile afterwards (the module state is global)."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        cd.use_profile(self.name)

    def __exit__(self, *a):
        cd.use_profile("centerpoint")


def build_default_scenario():
    rng = random.Random(7)
    frames = []
    for k in range(40):
        objs = []
        for n in range(12):
            lbl = (1, 1, 1, 2, 3, 6, 7)[n % 7]
            sc = 0.36 + 0.6 * (n / 11.0)
            objs.append(cd.Obj(score=sc, label=lbl, x=rng.uniform(-70, 70), y=rng.uniform(-70, 70), z=-1 + rng.uniform(0, .5), yaw=rng.uniform(-4, 4), length=4.5, width=1.9, height=1.6,
                               orient_av=1 if lbl in (1, 2, 3, 4) else 0, has_twist=True, lin=(2.0, 0, 0), ang=(0, 0, 0.3)))
        frames.append(cd._frame(1_600_000_000_000_000_000 + k * 100_000_000, objs))

    def pert(seed, sig):
        r = random.Random(seed)
        out = []
        for f in frames:
            o2 = []
            for o in f.objs:
                if o.score < 0.4 and r.random() < .5:
                    continue
                p = copy.copy(o)
                p.x += r.gauss(0, sig)
                p.y += r.gauss(0, sig)
                p.score = min(1, max(.01, o.score + r.gauss(0, .005)))
                o2.append(p)
            out.append(cd._frame(f.stamp, o2))
        return out
    return {"trt": cd._run("trt", frames), "tt": cd._run("tt", pert(12, .03)), "trt2": cd._run("trt2", pert(11, .02))}


# ------------------------------------------------------------------------------------------------------------------------------------ tests
def test_default_profile_is_byte_identical():
    runs = build_default_scenario()
    cfg = {"dists": cd.DEFAULT_DISTS, "ious": cd.DEFAULT_IOUS, "primary_dist": 0.5, "primary_iou": 0.5, "kinds": {("tt", "trt"): "cross", ("trt2", "trt"): "noise"}, "topic": cd.DEF_TOPIC}
    res, rows = cd.compare_runs(runs, [("tt", "trt"), ("trt2", "trt")], cfg)
    rows = {"%s|%s" % k: v for k, v in rows.items()}
    digest = hashlib.sha256((json.dumps(res, sort_keys=True) + cd.render_md(res) + json.dumps(rows, sort_keys=True, default=str)).encode()).hexdigest()
    assert digest == GOLDEN_SHA256, "the default profile changed: %s" % digest
    assert cd.PROFILE == "centerpoint" and cd.CRIT_BAND == "ge0.5" and cd.CRIT_LO == 0.5
    assert "per_frame" not in res["comparisons"][0] and "card_rule_by_distance_m" not in res["comparisons"][0] and "profile" not in res["settings"]


def test_bevdet_band_and_card_rule():
    # A (reference): 0.25 (crit band), 0.15 (below the band), 0.9; B: partner of the 0.25 box scored 0.12 (below 0.2: the card still counts A's box as recalled), an extra 0.15 box far away
    A = [mk(0.25, x=10, y=0), mk(0.15, x=20, y=5), mk(0.9, x=-10, y=3)]
    B = [mk(0.12, x=10.1, y=0.1), mk(0.88, x=-10.05, y=3.0), mk(0.15, x=40, y=40)]
    with Profile("bevdet"):
        c, _ = cd.compare_pair(run_of("a", frames_of([A])), run_of("b", frames_of([B])), bevdet_cfg())
    assert c["criterion_band"] == "ge0.2" and "errors_matched_pairs_ge0.2" in c
    band = c["match_by_distance_m"]["0.5"]["ge0.2"]
    assert band["n_a"] == 2 and band["matched_a"] == 2 and band["recall"] == 1.0, band            # A >= 0.2 counted by A's own score, partner score 0.12 accepted
    assert band["n_b"] == 1 and band["matched_b"] == 1 and band["precision"] == 1.0, band         # B >= 0.2: the 0.88 box; the 0.15 stray box is outside the band
    card = c["card_rule_by_distance_m"]["0.5"]
    assert card["recall"] == 1.0 and card["precision"] == 1.0 and card["n_a"] == 2 and card["n_b"] == 1, card
    assert abs(card["score_err_max"] - 0.13) < 1e-6 and card["score_err_p95"] is not None, card
    strict = c["strict_both_cut_at_0.2_by_distance_m"]["0.5"]
    assert strict["recall"] == 0.5 and strict["precision"] == 1.0, strict                          # cut at 0.2 first: the 0.12 partner is gone, only the 0.9 pair matches
    assert c["match_by_distance_m"]["0.5"]["lt0.2"]["n_a"] == 1 and c["match_by_distance_m"]["0.5"]["0.2-0.5"]["n_a"] == 1


def test_matching_radius_swap():
    A = [mk(0.8, x=10, y=0)]
    B = [mk(0.8, x=10.7, y=0)]                       # an NMS winner that moved to the neighbouring BEV cell (0.7 to 0.8 m)
    with Profile("bevdet"):
        c, _ = cd.compare_pair(run_of("a", frames_of([A])), run_of("b", frames_of([B])), bevdet_cfg())
    m = c["match_by_distance_m"]
    assert m["0.5"]["ge0.2"]["recall"] == 0.0 and m["1"]["ge0.2"]["recall"] == 1.0 and m["0.25"]["ge0.2"]["recall"] == 0.0 and m["2"]["ge0.2"]["recall"] == 1.0
    assert c["primary_dist_m"] == 0.5 and c["card_rule_by_distance_m"]["1"]["recall"] == 1.0 and c["card_rule_by_distance_m"]["0.5"]["recall"] == 0.0


def test_velocity_decoder():
    rnd = random.Random(3)
    worst = 0.0
    for _ in range(500):
        vx, vy, yaw = rnd.uniform(-20, 20), rnd.uniform(-20, 20), rnd.uniform(-math.pi, math.pi)
        o = mk(0.5, yaw=yaw, v=(vx, vy))
        dx, dy = cd.bevdet_velocity(o)
        worst = max(worst, abs(dx - vx), abs(dy - vy))
    assert worst < 1e-9, worst
    # a unit quaternion round trip of the yaw (what the published message carries) keeps it within float32 rounding
    for yaw in (-3.1, -1.0, 0.0, 0.4, 3.1):
        q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
        assert abs(cd.wrap_pi(cd.yaw_of(*q) - yaw)) < 1e-12
    # vector error between two runs: A moves with (3, 0), B with (3, 1)
    A = [mk(0.7, x=5, y=5, yaw=0.3, v=(3.0, 0.0))]
    B = [mk(0.7, x=5, y=5, yaw=0.3, v=(3.0, 1.0))]
    with Profile("bevdet"):
        c, _ = cd.compare_pair(run_of("a", frames_of([A])), run_of("b", frames_of([B])), bevdet_cfg())
    v = c["bevdet_velocity_vector_error_mps"]
    assert abs(v["all"]["p50"] - 1.0) < 1e-6 and v["ge0.2"]["n"] == 1, v
    # the speed-only error of the old tool is not the vector error: same speed, opposite direction
    A2 = [mk(0.7, x=5, y=5, yaw=0.0, v=(2.0, 0.0))]
    B2 = [mk(0.7, x=5, y=5, yaw=0.0, v=(-2.0, 0.0))]
    with Profile("bevdet"):
        c2, _ = cd.compare_pair(run_of("a", frames_of([A2])), run_of("b", frames_of([B2])), bevdet_cfg())
    assert c2["errors_matched_pairs_all"]["velocity_mps"]["p50"] == 0.0 and abs(c2["bevdet_velocity_vector_error_mps"]["all"]["p50"] - 4.0) < 1e-6


def test_band_edges_per_class_and_pair_errors_use_the_criterion_threshold():
    A = [mk(0.2, label=1, x=0, y=0), mk(0.199, label=1, x=10, y=0), mk(0.3, label=2, x=20, y=0), mk(0.45, label=7, x=30, y=0)]
    B = [mk(0.21, label=1, x=0.1, y=0), mk(0.18, label=1, x=10.1, y=0), mk(0.31, label=2, x=20.1, y=0), mk(0.44, label=7, x=30.1, y=0)]
    with Profile("bevdet"):
        c, _ = cd.compare_pair(run_of("a", frames_of([A])), run_of("b", frames_of([B])), bevdet_cfg())
    m = c["match_by_distance_m"]["0.5"]
    assert m["ge0.2"]["n_a"] == 3 and m["lt0.2"]["n_a"] == 1 and m["0.2-0.5"]["n_a"] == 3 and m["ge0.5"]["n_a"] == 0 and m["ge0.2"]["n_b"] == 3 and m["lt0.2"]["n_b"] == 1, m
    pc = c["per_class_at_primary_dist"]
    assert pc["CAR"]["ge0.2"]["n_a"] == 1 and pc["TRUCK"]["ge0.2"]["n_a"] == 1 and pc["PEDESTRIAN"]["ge0.2"]["n_a"] == 1 and pc["CAR"]["all"]["n_a"] == 2, pc
    assert c["errors_matched_pairs_ge0.2"]["score"]["n"] == 3 and c["errors_matched_pairs_all"]["score"]["n"] == 4


def _fifteen(seed=1, n=6):
    rnd = random.Random(seed)
    return [[mk(0.3 + 0.6 * rnd.random(), label=rnd.choice((1, 2, 7)), x=rnd.uniform(-40, 40), y=rnd.uniform(-40, 40)) for _ in range(n)] for _ in range(15)]


def test_per_output_index():
    objs = _fifteen()
    a = run_of("a", frames_of(objs))
    b = run_of("b", frames_of([[copy.copy(o) for o in fr] for fr in objs]))
    with Profile("bevdet"):
        c, _ = cd.compare_pair(a, b, bevdet_cfg(expect_frames=15))
    pf = c["per_frame"]
    assert pf["complete"] is True and pf["missing_indices"] == [] and [r["index"] for r in pf["rows"]] == list(range(15)) and pf["rows"][3]["keyframe"] == 15
    assert abs(pf["period_ms"] - 500.0) < 1e-9
    g = pf["history_groups"]
    assert g["first_8_outputs_history_filling"]["frames"] == 8 and g["outputs_8_and_later"]["frames"] == 7 and g["outputs_8_and_later"]["recall"] == 1.0
    # one output missing in B: incomplete, the index is named
    with Profile("bevdet"):
        c2, _ = cd.compare_pair(a, run_of("b", frames_of(objs[:3] + objs[4:], t0=T0)), bevdet_cfg(expect_frames=15))      # shifted stamps: frames 3.. of B carry the stamps 3..13
    assert c2["per_frame"]["complete"] is False
    b3 = run_of("b", [f for i, f in enumerate(frames_of(objs)) if i != 3])
    with Profile("bevdet"):
        c3, _ = cd.compare_pair(a, b3, bevdet_cfg(expect_frames=15))
    assert c3["per_frame"]["complete"] is False and c3["per_frame"]["missing_indices"] == [3] and c3["per_frame"]["paired_outputs"] == 14
    # a start offset: B misses frame 0 (the node lost it), frame0 is taken from the union of the stamps
    b0 = run_of("b", frames_of(objs[1:], t0=T0 + PERIOD))
    with Profile("bevdet"):
        c4, _ = cd.compare_pair(a, b0, bevdet_cfg(expect_frames=15))
    assert c4["per_frame"]["rows"][0]["index"] == 1 and c4["per_frame"]["missing_indices"] == [0] and c4["per_frame"]["complete"] is False


def test_recall_by_index_shows_a_desynchronised_start():
    objs = _fifteen(seed=4)
    a = run_of("a", frames_of(objs))
    bad = [[] if k < 4 else [copy.copy(o) for o in fr] for k, fr in enumerate(objs)]          # B is empty while its ring is wrong
    with Profile("bevdet"):
        c, _ = cd.compare_pair(a, run_of("b", frames_of(bad)), bevdet_cfg(expect_frames=15))
    rows = c["per_frame"]["rows"]
    assert all(r["recall@0.5"] == 0.0 for r in rows[:4]) and all(r["recall@0.5"] == 1.0 for r in rows[4:]) and rows[0]["recall@1"] == 0.0
    g = c["per_frame"]["history_groups"]
    assert g["first_8_outputs_history_filling"]["recall"] < g["outputs_8_and_later"]["recall"] == 1.0


def test_markdown_renders_the_extras():
    objs = _fifteen(seed=2)
    with Profile("bevdet"):
        res, _ = cd.compare_runs({"a": run_of("a", frames_of(objs)), "b": run_of("b", frames_of(objs))}, [("b", "a")], dict(bevdet_cfg(expect_frames=15), kinds={}))
        md = cd.render_md(res)
    for text in ("# BEVDet detection comparison", "score >= 0.2", "recall ge0.2 @0.5m", "Strict variant", "model card's agreement rule", "velocity vector error", "Per output index", "first_8_outputs_history_filling"):
        assert text in md, text
    assert res["settings"]["profile"] == "bevdet" and res["settings"]["criterion_band"] == "ge0.2"


def test_run_file_and_recorder_round_trip():
    objs = _fifteen(seed=5, n=3)
    objs[0].append(mk(0.4, x=3, y=4, yaw=0.5, v=(1.0, -2.0)))
    run = run_of("ref", frames_of(objs))
    with tempfile.TemporaryDirectory() as td:
        cd.write_run_file(run, td, meta={"k": 1})
        back = cd.read_run("ref2", td)
        assert back.label == "ref2" and len(back.frames) == 15 and back.type_str == run.type_str and back.meta == {"k": 1}
        for fa, fb in zip(run.frames, back.frames):
            assert fa.stamp == fb.stamp and len(fa.objs) == len(fb.objs)
            for oa, ob in zip(fa.objs, fb.objs):
                for k in cd.OBJ_FIELDS:
                    assert getattr(oa, k) == getattr(ob, k), k
        # the same stamp twice is counted and dropped
        doc = json.load(open(os.path.join(td, cd.RUN_FILE)))
        doc["frames"].append(doc["frames"][0])
        json.dump(doc, open(os.path.join(td, cd.RUN_FILE), "w"))
        assert cd.read_run("x", td).duplicates == 1
        # the probe recorder's bboxes.jsonl
        with tempfile.TemporaryDirectory() as td2:
            with open(os.path.join(td2, cd.RECORDER_FILE), "w") as fh:
                for i, fr in enumerate(run.frames[:3]):
                    fh.write(json.dumps({"kind": "objects", "idx": i, "stamp_ns": fr.stamp, "frame_id": "base_link", "t_recv_wall": 1.8e9 + i, "n": len(fr.objs), "objects": [
                        {"label": o.label, "score": o.score, "cls_prob": 1.0, "x": o.x, "y": o.y, "z": o.z, "qx": 0.0, "qy": 0.0, "qz": math.sin(o.yaw / 2), "qw": math.cos(o.yaw / 2), "l": o.length, "w": o.width,
                         "h": o.height, "vx": o.lin[0], "vy": 0.0, "vz": 0.0, "wz": o.ang[2], "has_twist": True, "orient_av": 0} for o in fr.objs]}) + "\n")
                fh.write(json.dumps({"kind": "other"}) + "\n")
            rj = cd.read_run("rec", td2)
            assert len(rj.frames) == 3 and rj.frames[0].t_bag == int(1.8e9 * 1e9)
            o0, r0 = run.frames[0].objs[0], rj.frames[0].objs[0]
            assert abs(o0.x - r0.x) < 1e-12 and abs(cd.wrap_pi(o0.yaw - r0.yaw)) < 1e-9 and r0.label == o0.label


def test_command_line_on_run_files():
    objs = _fifteen(seed=6)
    with tempfile.TemporaryDirectory() as td:
        for name, sig in (("ref", 0.0), ("var", 0.05)):
            r = random.Random(2)
            fr = frames_of([[_shift(o, r, sig) for o in f] for f in objs])
            cd.write_run_file(run_of(name, fr), os.path.join(td, name))
        js, md = os.path.join(td, "o.json"), os.path.join(td, "o.md")
        rc = cd.main(["--profile", "bevdet", "--run", "ref=" + os.path.join(td, "ref"), "--run", "var=" + os.path.join(td, "var"), "--pair", "var:ref:cross", "--json", js, "--md", md, "--csv", os.path.join(td, "csv"),
                      "--frame-step", "5", "--expect-frames", "15", "--quiet"])
        assert rc == 0 and cd.PROFILE == "bevdet"
        res = json.load(open(js))
        c = res["comparisons"][0]
        assert c["per_frame"]["complete"] is True and c["match_by_distance_m"]["0.5"]["ge0.2"]["recall"] == 1.0 and res["topic"] == "/bboxes"
        assert os.path.isfile(os.path.join(td, "csv", "frames_var_vs_ref.csv")) and "n_a_ge0.2" in open(os.path.join(td, "csv", "frames_var_vs_ref.csv")).readline()
        assert "BEVDet detection comparison" in open(md).read()
        cd.use_profile("centerpoint")
        # the default profile on the same files: no extra blocks, topic of CenterPoint, criterion band 0.5
        rc = cd.main(["--run", "ref=" + os.path.join(td, "ref"), "--run", "var=" + os.path.join(td, "var"), "--json", js, "--quiet"])
        res = json.load(open(js))
        assert rc == 0 and "per_frame" not in res["comparisons"][0] and res["topic"] == cd.DEF_TOPIC and res["comparisons"][0]["criterion_band"] == "ge0.5"
        # flags switch single blocks on in the default profile
        rc = cd.main(["--run", "ref=" + os.path.join(td, "ref"), "--run", "var=" + os.path.join(td, "var"), "--json", js, "--quiet", "--per-frame", "--frame-step", "5"])
        res = json.load(open(js))
        assert rc == 0 and "per_frame" in res["comparisons"][0] and "card_rule_by_distance_m" not in res["comparisons"][0]
        # an unreadable run is a clean exit code 2
        assert cd.main(["--run", "a=" + td, "--run", "b=" + os.path.join(td, "nowhere"), "--quiet"]) == 2


def _shift(o, r, sig):
    p = copy.copy(o)
    if sig:
        p.x += r.gauss(0, sig)
        p.y += r.gauss(0, sig)
    return p


class FakeDet:
    """What node_objects reads of tt_bevdet's BEVDetDetections (numpy arrays + the autoware label names)."""

    def __init__(self, boxes, scores, vel, names):
        import numpy as np
        self.boxes, self.scores, self.velocities, self.autoware_label_names = np.asarray(boxes, np.float32), np.asarray(scores, np.float32), np.asarray(vel, np.float32), names


def test_reference_objects_are_what_the_node_publishes():
    boxes = [[10.0, 2.0, 0.8, 4.5, 1.9, 1.6, 0.3], [-5.0, 7.0, 1.0, 0.6, 0.6, 1.7, -2.9]]
    det = FakeDet(boxes, [0.8, 0.3], [[3.0, -1.0], [0.0, 0.0]], ["CAR", "UNKNOWN"])
    objs = rb.node_objects(det, cd)
    o = objs[0]
    assert o.label == 1 and objs[1].label == 0 and o.n_cls == 1 and o.cls_prob == 1.0 and o.has_twist and not o.has_twist_cov and o.shape_type == 0 and o.orient_av == 0 and o.n_foot == 0
    assert abs(o.lin[0] - math.hypot(3.0, -1.0)) < 1e-6 and o.lin[1:] == (0.0, 0.0) and o.ang[:2] == (0.0, 0.0)
    assert abs(o.ang[2] - 2.0 * (math.atan2(-1.0, 3.0) - 0.3)) < 1e-5                      # the node's formula, float32
    vx, vy = cd.bevdet_velocity(o)
    assert abs(vx - 3.0) < 1e-5 and abs(vy + 1.0) < 1e-5                                     # and the tool's decoder inverts it
    import numpy as np
    assert objs[1].lin[0] == 0.0 and objs[1].ang[2] == float(np.float32(2.0) * (np.float32(0.0) - np.float32(-2.9)))


def test_transport_and_calibration_helpers():
    assert rb.parse_transport("jpeg:95") == ("jpeg", 95, 0) and rb.parse_transport("jpeg:95:blank") == ("jpeg", 95, 316) and rb.parse_transport("jpeg:95:blank16") == ("jpeg", 95, 304) \
        and rb.parse_transport("lossless") == ("lossless", None, 0)
    for bad in ("jpeg", "jpeg:0", "jpeg:101", "png", "jpeg:95:zero", "lossless:1"):
        try:
            rb.parse_transport(bad)
        except SystemExit:
            continue
        raise AssertionError("%r must be refused" % bad)
    assert rb.first_read_row() == 318
    cal = rb.build_calibration({"CAM_FRONT": {"k": [[1641.6775833333334, 0, 808.3335], [0, 1641.674, 402.749], [0, 0, 1]], "t": [0.8552, 0.0017, 1.8157], "q_xyzw": [-0.5, 0.5, -0.5, 0.5]}})
    c = cal["cameras"]["CAM_FRONT"]
    assert cal["scale_intrinsics"] is False and c["T_ref_from_camera"]["rotation_wxyz"] == [0.5, -0.5, 0.5, -0.5] and abs(c["intrinsics"][0][0] - 1641.6776) < 1e-3
    import numpy as np
    assert c["intrinsics"][0][0] == float(np.float32(1641.6775833333334))                    # the node keeps float32


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def main():
    bad = 0
    for t in TESTS:
        try:
            t()
            print("PASS %s" % t.__name__)
        except Exception:
            bad += 1
            print("FAIL %s" % t.__name__)
            traceback.print_exc()
        finally:
            cd.use_profile("centerpoint")
    print("%d tests, %d failed" % (len(TESTS), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
