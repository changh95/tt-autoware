#!/usr/bin/env python3
"""test_compare_bevformer.py - tests of compare_bevformer.py (the BEVFormer profile that uses compare_detections.py as a library) with SYNTHETIC data only: no ROS, no bag, no chip, no GPU, no torch.
Run on any host python3:

    python3 scripts/autoware/test_compare_bevformer.py

numpy is needed by only three tests: test_reference_objects_are_what_the_node_publishes and test_ref_helpers (they import ref_bevformer_cpu.py) and
test_install_uninstall_restores_the_module_and_the_default_profile_is_byte_identical (it calls test_compare_bevdet.py, which imports ref_bevdet_cpu.py). Without numpy (for example python3 -I on a bare host)
those three are reported as SKIP, never as PASS, and the other tests run; the exit code is 0 only if no test failed, so a run with SKIP lines is a partial run (check the summary line).

PROOF THAT compare_detections.py IS UNAFFECTED (it is not edited by this lane): (1) installing and uninstalling the profile restores every function and the profile table of the module object; (2) the default
profile gives the byte-identical output of the regression guard of test_compare_bevdet.py (GOLDEN_SHA256 of the tool before the BEVDet additions) before, and after, a complete BEVFormer comparison in the same
process; (3) the module's own --selftest still passes after the cycle; (4) importing compare_bevformer alone changes nothing. Exit code 0 only if every test passes.
"""
import copy
import json
import math
import os
import random
import sys
import tempfile
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_detections as cd  # noqa: E402

ORIG = {"read_recorder_jsonl": cd.read_recorder_jsonl, "obj_from_msg": cd.obj_from_msg, "compare_pair": cd.compare_pair, "render_extras": cd.render_extras, "read_run_file": cd.read_run_file, "profiles": sorted(cd.PROFILES)}
import compare_bevformer as cb  # noqa: E402
try:
    import ref_bevformer_cpu as rf  # noqa: E402
except ModuleNotFoundError as _e:       # numpy (imported by ref_bevformer_cpu) is missing: the two tests that need the module are skipped, not passed
    if _e.name != "numpy":
        raise
    rf = None
try:
    import test_compare_bevdet as tb  # noqa: E402  (its build_default_scenario / GOLDEN_SHA256 are the regression guard of the default profile)
except ModuleNotFoundError as _e:       # numpy again (test_compare_bevdet imports ref_bevdet_cpu): the guard test is skipped, not passed
    if _e.name != "numpy":
        raise
    tb = None

T0 = 1_557_540_817_350_004_053
PERIOD = 500_100_000


def mk(score=0.5, label=1, x=0.0, y=0.0, yaw=0.0, v=(0.0, 0.0), exist=0.0):
    """An object as the BEVFormer node publishes it: score = classification[0].probability, existence_probability 0, twist.linear = (vx, vy, 0), has_twist false, dimensions (x: w, y: l, z: h)."""
    o = cb.bf_obj(cd.Obj(score=score, label=label, x=x, y=y, z=0.7, yaw=yaw, length=1.9, width=4.5, height=1.6, n_cls=1, cls_prob=score, has_twist=False, lin=(v[0], v[1], 0.0)), exist=exist)
    return o


def frames_of(objs_by_frame, t0=T0, step=PERIOD):
    return [cd.Frame(t0 + k * step, None, "LIDAR_TOP", objs) for k, objs in enumerate(objs_by_frame)]


def run_of(label, frames):
    r = cd.RunData(label, "synthetic:" + label)
    r.frames = frames
    r.type_str = "autoware_perception_msgs/msg/DetectedObjects"
    return r


def cfg_of(**kw):
    c = {"dists": cd.DEFAULT_DISTS, "ious": cd.DEFAULT_IOUS, "primary_dist": 0.5, "primary_iou": 0.5, "topic": "t", "extras": set(cb.PROFILE["extras"]), "frame_step": 5, "expect_frames": None, "frame0_ns": None}
    c.update(kw)
    return c


def scene(seed=1, n=8, frames=15):
    rnd = random.Random(seed)
    out = []
    for _ in range(frames):
        out.append([mk(0.25 + 0.7 * i / n, label=(1, 1, 2, 6, 7, 0)[i % 6], x=rnd.uniform(-40, 40), y=rnd.uniform(-40, 40), yaw=rnd.uniform(-3, 3), v=(rnd.uniform(-5, 5), rnd.uniform(-5, 5))) for i in range(n)])
    return out


def perturb(frames, dx=0.0, dy=0.0, sig=0.0, dv=0.0, seed=2):
    rnd = random.Random(seed)
    out = []
    for objs in frames:
        o2 = []
        for o in objs:
            p = copy.copy(o)
            p.x += dx + rnd.gauss(0, sig)
            p.y += dy + rnd.gauss(0, sig)
            p.lin = (o.lin[0] + dv, o.lin[1], 0.0)
            o2.append(p)
        out.append(o2)
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ the guard of compare_detections.py
def test_import_changes_nothing():
    assert cd.obj_from_msg is ORIG["obj_from_msg"] and cd.compare_pair is ORIG["compare_pair"] and cd.render_extras is ORIG["render_extras"] and cd.read_run_file is ORIG["read_run_file"]
    assert sorted(cd.PROFILES) == ORIG["profiles"] and "bevformer" not in cd.PROFILES


def test_install_uninstall_restores_the_module_and_the_default_profile_is_byte_identical():
    need_tb()
    tb.test_default_profile_is_byte_identical()                                       # before
    a = scene(1)
    with cb.installed():
        assert "bevformer" in cd.PROFILES and cd.obj_from_msg is not ORIG["obj_from_msg"]
        cd.use_profile("bevformer")
        c, _ = cd.compare_pair(run_of("a", frames_of(a)), run_of("b", frames_of(perturb(a, sig=0.02))), cfg_of())
        assert "bevformer" in c
    assert cd.obj_from_msg is ORIG["obj_from_msg"] and cd.compare_pair is ORIG["compare_pair"] and cd.render_extras is ORIG["render_extras"] and cd.read_run_file is ORIG["read_run_file"]
    assert sorted(cd.PROFILES) == ORIG["profiles"], cd.PROFILES.keys()
    assert cd.PROFILE == "centerpoint" and cd.CRIT_BAND == "ge0.5" and cd.CRIT_LO == 0.5 and cd.MD_TITLE == "CenterPoint detection comparison"
    tb.test_default_profile_is_byte_identical()                                       # after, same process
    assert tb.build_default_scenario() and "bevformer" not in cd.PROFILES


def test_the_modules_own_selftest_passes_after_a_cycle():
    import io
    import contextlib
    with cb.installed():
        pass
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cd.selftest()
    assert rc in (0, None) and "selftest: PASS" in buf.getvalue(), buf.getvalue()[-200:]
    assert "FAIL" not in buf.getvalue().replace("selftest: PASS", "")


def test_uninstall_is_exception_safe():
    try:
        with cb.installed():
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert cd.compare_pair is ORIG["compare_pair"] and "bevformer" not in cd.PROFILES


# ------------------------------------------------------------------------------------------------------------------------------------ the profile
def fake_msg(score_exist, prob, label=1, x=1.0, y=2.0, vx=3.0, vy=-4.0, has_twist=False):
    ns = types.SimpleNamespace
    pos = ns(x=x, y=y, z=0.5)
    pose = ns(position=pos, orientation=ns(x=0.0, y=0.0, z=0.0, w=1.0))
    tw = ns(linear=ns(x=vx, y=vy, z=0.0), angular=ns(x=0.0, y=0.0, z=0.0))
    kin = ns(pose_with_covariance=ns(pose=pose, covariance=[0.0] * 36), twist_with_covariance=ns(twist=tw, covariance=[0.0] * 36), orientation_availability=0, has_position_covariance=False, has_twist=has_twist,
             has_twist_covariance=False)
    return ns(existence_probability=score_exist, classification=[ns(label=label, probability=prob)] if prob is not None else [], kinematics=kin, shape=ns(type=0, dimensions=ns(x=1.9, y=4.5, z=1.6),
              footprint=ns(points=[])))


def test_score_is_the_classification_probability_and_existence_is_kept():
    o = cb.obj_from_msg_bevformer(fake_msg(0.0, 0.73))
    assert abs(o.score - 0.73) < 1e-12 and o.exist == 0.0 and o.label == 1 and o.lin[:2] == (3.0, -4.0) and not o.has_twist
    o2 = cb.obj_from_msg_bevformer(fake_msg(0.4, 0.73))
    assert o2.exist == 0.4 and abs(o2.score - 0.73) < 1e-12
    assert cb.obj_from_msg_bevformer(fake_msg(0.0, None)).score == 0.0                   # no classification entry: score 0, not a crash
    assert cd.obj_from_msg(fake_msg(0.0, 0.73)).score == 0.0                             # the default reader reads existence_probability: the reason for the profile
    with cb.installed():                                                                 # the patched reader as cd.read_run calls it (found by the first rosbag2 run: it recursed into itself)
        o3 = cd.obj_from_msg(fake_msg(0.0, 0.61))
        assert abs(o3.score - 0.61) < 1e-12 and o3.exist == 0.0
    assert cd.obj_from_msg(fake_msg(0.0, 0.61)).score == 0.0


def test_profile_bands_radius_and_card_rule():
    A = [mk(0.25, x=10, y=0), mk(0.15, x=20, y=5), mk(0.9, x=-10, y=3)]
    B = [mk(0.12, x=10.1, y=0.1), mk(0.88, x=-10.05, y=3.0), mk(0.15, x=40, y=40)]
    with cb.installed():
        cd.use_profile("bevformer")
        c, _ = cd.compare_pair(run_of("a", frames_of([A])), run_of("b", frames_of([B])), cfg_of())
        names = [b[0] for b in cd.BANDS]
    assert c["criterion_band"] == "ge0.2" and names == ["all", "lt0.2", "ge0.2", "0.2-0.5", "ge0.5", "ge0.9"]
    band = c["match_by_distance_m"]["0.5"]["ge0.2"]
    assert band["n_a"] == 2 and band["matched_a"] == 2 and band["n_b"] == 1 and band["matched_b"] == 1, band
    card = c["card_rule_by_distance_m"]["0.5"]
    assert card["recall"] == 1.0 and card["precision"] == 1.0 and abs(card["score_err_max"] - 0.13) < 1e-6, card
    assert c["strict_both_cut_at_0.2_by_distance_m"]["0.5"]["recall"] == 0.5
    assert "per_frame" not in c                                                               # the profile reports its own per-index block
    # the radius: an NMS-free swap of two queries moves a box by 0.7 m: outside 0.5, inside 1.0
    with cb.installed():
        cd.use_profile("bevformer")
        c2, _ = cd.compare_pair(run_of("a", frames_of([[mk(0.8, x=10, y=0)]])), run_of("b", frames_of([[mk(0.8, x=10.7, y=0)]])), cfg_of())
    m = c2["match_by_distance_m"]
    assert m["0.5"]["ge0.2"]["recall"] == 0.0 and m["1"]["ge0.2"]["recall"] == 1.0 and m["0.25"]["ge0.2"]["recall"] == 0.0 and m["2"]["ge0.2"]["recall"] == 1.0


def test_velocity_is_read_although_has_twist_is_false():
    A = [[mk(0.9, x=0, y=0, v=(3.0, 4.0)), mk(0.5, label=2, x=20, y=0, v=(-1.0, 2.0))]]
    B = [[mk(0.9, x=0.1, y=0, v=(3.0, 4.0)), mk(0.5, label=2, x=20, y=0.1, v=(-1.0, 2.5))]]
    with cb.installed():
        cd.use_profile("bevformer")
        c, _ = cd.compare_pair(run_of("a", frames_of(A)), run_of("b", frames_of(B)), cfg_of())
    ve = c["bevformer"]["velocity_error_mps"]
    assert ve["all"]["n"] == 2 and abs(ve["all"]["max"] - 0.5) < 1e-9, ve
    assert abs(ve["vy_abs"]["max"] - 0.5) < 1e-9 and ve["vx_abs"]["max"] == 0.0, ve
    assert "velocity_mps" not in c["errors_matched_pairs_all"]                               # the stock block (has_twist gated) stays empty: ours is the block that reads it


def test_per_output_index_output_0_and_common_displacement():
    base = scene(3, frames=15)
    shifted = perturb(base, dx=0.15, dy=-0.05, sig=0.0)
    with cb.installed():
        cd.use_profile("bevformer")
        c, _ = cd.compare_pair(run_of("a", frames_of(base)), run_of("b", frames_of(shifted)), cfg_of(expect_frames=15))
    b = c["bevformer"]
    assert b["complete"] is True and b["paired_outputs"] == 15 and [r["index"] for r in b["rows"]] == list(range(15)) and b["rows"][3]["keyframe"] == 15
    d = b["common_displacement_b_minus_a_m"]
    assert abs(d["dx_median_of_frame_medians"] - 0.15) < 1e-6 and abs(d["dy_median_of_frame_medians"] + 0.05) < 1e-6, d
    assert b["output_0_alone_no_history"]["frames"] == 1 and b["outputs_1_and_later_history"]["frames"] == 14
    assert b["rows"][0]["recall@0.5"] == 1.0 and b["rows"][0]["precision@1"] == 1.0
    # a desynchronised start: B misses output 0 and 1 -> the report says which indices are missing and the run is not complete
    with cb.installed():
        cd.use_profile("bevformer")
        c2, _ = cd.compare_pair(run_of("a", frames_of(base)), run_of("b", frames_of(shifted)[2:]), cfg_of(expect_frames=15, frame0_ns=T0))
    b2 = c2["bevformer"]
    assert b2["complete"] is False and b2["missing_indices"] == [0, 1] and b2["paired_outputs"] == 13, b2["missing_indices"]


def test_history_effect_shows_by_index():
    """Frames 0 and 1 agree; from output 2 on B is a different run (all positions off by 1.5 m): the per-index recall falls at index 2, not before."""
    base = scene(4, frames=6)
    bad = [perturb([f], dx=0.0)[0] if k < 2 else perturb([f], dx=1.5)[0] for k, f in enumerate(base)]
    with cb.installed():
        cd.use_profile("bevformer")
        c, _ = cd.compare_pair(run_of("a", frames_of(base)), run_of("b", frames_of(bad)), cfg_of())
    rows = c["bevformer"]["rows"]
    assert [r["recall@0.5"] for r in rows[:2]] == [1.0, 1.0] and all(r["recall@0.5"] == 0.0 for r in rows[2:]), [r["recall@0.5"] for r in rows]
    assert c["bevformer"]["output_0_alone_no_history"]["recall"] == 1.0 and c["bevformer"]["outputs_1_and_later_history"]["recall"] < 0.5


def test_verdicts_catch_a_node_that_fills_existence_probability_or_the_wrong_frame():
    A = [[mk(0.9, x=0, y=0)]]
    with cb.installed():
        cd.use_profile("bevformer")
        good, _ = cd.compare_pair(run_of("a", frames_of(A)), run_of("b", frames_of(A)), cfg_of())
        bad_exist, _ = cd.compare_pair(run_of("a", frames_of(A)), run_of("b", frames_of([[mk(0.9, x=0, y=0, exist=0.9)]])), cfg_of())
        fr = frames_of(A)
        fr[0].frame_id = "base_link"
        bad_frame, _ = cd.compare_pair(run_of("a", frames_of(A)), run_of("b", fr), cfg_of())
    assert all(good["bevformer"]["verdicts"].values())
    assert bad_exist["bevformer"]["verdicts"]["existence_probability_zero_everywhere"] is False
    assert bad_frame["bevformer"]["verdicts"]["frame_id_is_LIDAR_TOP"] is False


def test_class_set_and_label_histogram():
    A = [[mk(0.9, label=2, x=0), mk(0.8, label=0, x=10), mk(0.7, label=7, x=20)]]
    with cb.installed():
        cd.use_profile("bevformer")
        c, _ = cd.compare_pair(run_of("a", frames_of(A)), run_of("b", frames_of(A)), cfg_of())
    assert c["bevformer"]["run_facts"]["a"]["labels"] == {"PEDESTRIAN": 1, "TRUCK": 1, "UNKNOWN": 1}, c["bevformer"]["run_facts"]


def test_markdown_renders_the_blocks():
    base = scene(5, frames=4)
    with cb.installed():
        cd.use_profile("bevformer")
        runs = {"a": run_of("a", frames_of(base)), "b": run_of("b", frames_of(perturb(base, sig=0.02)))}
        res, _rows = cd.compare_runs(runs, [("b", "a")], dict(cfg_of(kinds={("b", "a"): "cross"})))
        md = cd.render_md(res)
    assert res["settings"]["profile"] == "bevformer" and "BEVFormer detection comparison" in md and "BEVFORMER blocks" in md and "Per output index" in md and "Common displacement" in md and "Velocity error" in md
    assert "### Strict variant" in md and "### The model card's agreement rule" in md


# ------------------------------------------------------------------------------------------------------------------------------------ run files and the command line
def test_run_file_round_trip_and_command_line():
    base = scene(6, frames=6)
    with tempfile.TemporaryDirectory() as d:
        paths = {}
        for lab, fr in (("ref", frames_of(base)), ("tt", frames_of(perturb(base, sig=0.03, dx=0.05)))):
            r = run_of(lab, fr)
            p = os.path.join(d, lab)
            cd.write_run_file(r, p, meta={"x": 1})
            paths[lab] = p
        out_json, out_md = os.path.join(d, "o.json"), os.path.join(d, "o.md")
        rc = cb.main(["--run", "ref=" + paths["ref"], "--run", "tt=" + paths["tt"], "--pair", "tt:ref:cross", "--frame-step", "5", "--expect-frames", "6", "--json", out_json, "--md", out_md, "--quiet"])
        assert rc == 0
        res = json.load(open(out_json))
        assert res["settings"]["profile"] == "bevformer" and res["comparisons"][0]["bevformer"]["complete"] is True and res["comparisons"][0]["bevformer"]["paired_outputs"] == 6
        assert res["comparisons"][0]["criterion_band"] == "ge0.2"
        assert "BEVFORMER blocks" in open(out_md).read()
    assert cd.obj_from_msg is ORIG["obj_from_msg"] and sorted(cd.PROFILES) == ORIG["profiles"]       # main() cleaned up after itself


def test_recorder_directory_reads_the_classification_probability_as_the_score():
    """bevdet_recorder.py writes score = existence_probability (0 for this node) and cls_prob = classification[0].probability; the profile must read the second as the score."""
    with tempfile.TemporaryDirectory() as d:
        for lab, p in (("a", 0.9), ("b", 0.85)):
            os.makedirs(os.path.join(d, lab))
            with open(os.path.join(d, lab, "bboxes.jsonl"), "w") as fh:
                for k in range(2):
                    o = {"label": 1, "score": 0.0, "cls_prob": p, "x": 10.0, "y": 1.0, "z": 0.5, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0, "l": 1.9, "w": 4.5, "h": 1.6, "vx": 2.0, "vy": -1.0, "vz": 0.0, "wz": 0.0,
                         "has_twist": False, "orient_av": 0, "n_cls": 1}
                    fh.write(json.dumps({"kind": "objects", "idx": k, "stamp_ns": T0 + k * PERIOD, "frame_id": "LIDAR_TOP", "t_recv_wall": 1.0 + k, "t_recv_mono": 1.0, "n": 1, "objects": [o]}) + "\n")
        with cb.installed():
            cd.use_profile("bevformer")
            ra, rb = cd.read_run("a", os.path.join(d, "a")), cd.read_run("b", os.path.join(d, "b"))
            c, _ = cd.compare_pair(ra, rb, cfg_of())
        assert abs(ra.frames[0].objs[0].score - 0.9) < 1e-12 and ra.frames[0].objs[0].exist == 0.0 and ra.frames[0].objs[0].lin[:2] == (2.0, -1.0)
        assert c["match_by_distance_m"]["0.5"]["ge0.2"]["recall"] == 1.0 and c["bevformer"]["velocity_error_mps"]["all"]["n"] == 2 and all(c["bevformer"]["verdicts"].values()), c["bevformer"]["verdicts"]
        # without the profile the same directory reads score 0 (the reason for the wrapper)
        assert cd.read_run("a", os.path.join(d, "a")).frames[0].objs[0].score == 0.0
    assert cd.read_recorder_jsonl is ORIG["read_recorder_jsonl"]


def test_command_line_default_arguments_select_the_profile_and_topic():
    with cb.installed():
        assert cb.PROFILE["topic"] == "/tensorrt_bevformer/output_boxes" and cb.PROFILE["crit_lo"] == 0.2 and cb.PROFILE["primary_dist"] == 0.5 and cb.PROFILE["extras"] == ("strict", "card_rule")


# ------------------------------------------------------------------------------------------------------------------------------------ the reference's objects are what the node publishes
class FakeDet:
    def __init__(self):
        import numpy as np
        n = 3
        f = lambda *v: np.array(v, np.float32)
        self.x, self.y, self.z = f(1, 2, 3), f(4, 5, 6), f(-1.0, -2.0, -3.0)
        self.w, self.l, self.h = f(1.9, 2.0, 0.6), f(4.5, 9.0, 0.7), f(1.6, 3.0, 1.7)
        self.rot, self.vx, self.vy = f(0.3, -2.0, 1.0), f(1, 2, 3), f(-1, -2, 0.5)
        self.score = f(0.9, 0.5, 0.25)
        self.label = np.array([0, 3, 9])
        self.query = np.array([5, 6, 7])
        self.n = n

    def __len__(self):
        return self.n

    @property
    def yaw_autoware(self):
        import numpy as np
        a = -self.rot.astype(np.float64) + math.pi
        out = np.mod(a + math.pi, 2.0 * math.pi) - math.pi
        return np.where(out == -math.pi, math.pi, out)


CFG = types.SimpleNamespace(CLASS_NAMES=("car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"),
                            AUTOWARE_LABELS=("CAR", "TRUCK", "TRUCK", "TRUCK", "TRUCK", "UNKNOWN", "MOTORCYCLE", "BICYCLE", "PEDESTRIAN", "UNKNOWN"))


class Skip(Exception):
    """raised by a test that cannot run in this environment (reported as SKIP)"""


def need_rf():
    if rf is None:
        raise Skip("numpy is not installed (ref_bevformer_cpu.py needs it)")


def need_tb():
    if tb is None:
        raise Skip("numpy is not installed (test_compare_bevdet.py needs it through ref_bevdet_cpu.py)")


def test_reference_objects_are_what_the_node_publishes():
    need_rf()
    objs, ext = rf.node_objects(FakeDet(), cd, CFG)
    o = objs[0]
    assert o.label == rf.AW_LABEL_ID["CAR"] and objs[1].label == rf.AW_LABEL_ID["TRUCK"] and objs[2].label == rf.AW_LABEL_ID["UNKNOWN"]      # bus -> TRUCK, traffic_cone -> UNKNOWN
    assert ext[1]["class"] == "bus" and ext[1]["autoware"] == "TRUCK" and ext[2]["class"] == "traffic_cone"
    assert abs(o.score - 0.9) < 1e-6 and o.cls_prob == o.score and o.n_cls == 1 and o.shape_type == 0 and o.n_foot == 0 and o.orient_av == 0
    assert not o.has_twist and not o.has_twist_cov and not o.has_pos_cov and o.ang == (0.0, 0.0, 0.0) and o.lin == (1.0, -1.0, 0.0)
    assert abs(o.length - 1.9) < 1e-6 and abs(o.width - 4.5) < 1e-6 and abs(o.height - 1.6) < 1e-6                                     # dimensions (x: w, y: l, z: h): width first, as the node
    assert abs(o.yaw - (-0.3 + math.pi)) < 1e-6 and abs(o.z - (-1.0)) < 1e-6                         # yaw = -rot + pi; z = the gravity centre as given
    # the same objects through the profile: classification probability is the score, nothing populates existence_probability
    with cb.installed():
        cd.use_profile("bevformer")
        c, _ = cd.compare_pair(run_of("a", frames_of([objs])), run_of("b", frames_of([[cb.bf_obj(x) for x in objs]])), cfg_of())
    assert c["match_by_distance_m"]["0.5"]["all"]["recall"] == 1.0 and all(c["bevformer"]["verdicts"].values())


def test_ref_helpers():
    need_rf()
    assert rf.parse_transport("lossless") == ("lossless", None) and rf.parse_transport("jpeg:95") == ("jpeg", 95)
    assert rf.CAMERAS == ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
    assert rf.selftest() == 0


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def main():
    failed = skipped = 0
    for t in TESTS:
        try:
            t()
            print("PASS", t.__name__)
        except Skip as e:
            skipped += 1
            print("SKIP", t.__name__, "-", e)
        except Exception:                               # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__)
            traceback.print_exc()
        finally:
            cd.use_profile("centerpoint")
    print("%d tests, %d failed%s" % (len(TESTS), failed, ", %d SKIPPED (not run)" % skipped if skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
