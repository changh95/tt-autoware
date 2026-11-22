#!/usr/bin/env python3
"""test_bevformer_floors.py - tests of bevformer_floors.py with SYNTHETIC data only: no ROS, no Docker, no bag from the machine, no chip, no GPU. Run on any host python3 (stdlib only):

    python3 -I scripts/autoware/test_bevformer_floors.py

The end-to-end test builds a small tree of TensorRT cells (recorders, node logs, load averages, rosbag2 sqlite files), reference run files and a compare.json computed in-process with compare_bevformer.py,
then runs build() and render_md() on it. Exit code 0 only if every test passes.
"""
import contextlib
import io
import json
import math
import os
import random
import sqlite3
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_detections as cd  # noqa: E402
import compare_bevformer as cb  # noqa: E402
import bevformer_floors as bf  # noqa: E402

T0 = 1_557_540_817_449_927_092
PERIOD = 500_100_000


def mk(score, label, x, y, yaw=0.0, v=(0.0, 0.0)):
    return cb.bf_obj(cd.Obj(score=score, label=label, x=x, y=y, z=0.7, yaw=yaw, length=1.9, width=4.5, height=1.6, n_cls=1, cls_prob=score, has_twist=False, lin=(v[0], v[1], 0.0)), exist=0.0)


def scene(seed=1, n=10, frames=15):
    rnd = random.Random(seed)
    out = []
    for _ in range(frames):
        out.append([mk(0.12 + 0.8 * i / n, (1, 1, 2, 6, 7, 0)[i % 6], rnd.uniform(-40, 40), rnd.uniform(-40, 40), rnd.uniform(-3, 3), (rnd.uniform(-5, 5), rnd.uniform(-5, 5))) for i in range(n)])
    return out


def moved(frames, dx=0.0, dy=0.0, ds=0.0, drop_last=False):
    out = []
    for objs in frames:
        new = []
        for o in objs:
            n = cb.bf_obj(cd.Obj(score=o.score + ds, label=o.label, x=o.x + dx, y=o.y + dy, z=o.z, yaw=o.yaw, length=o.length, width=o.width, height=o.height, n_cls=1, cls_prob=o.score + ds,
                                 has_twist=False, lin=o.lin), exist=0.0)
            new.append(n)
        out.append(new[:-1] if drop_last else new)
    return out


def run_of(label, frames_objs):
    r = cd.RunData(label, "synthetic:" + label)
    r.frames = [cd.Frame(T0 + k * PERIOD, None, "LIDAR_TOP", objs) for k, objs in enumerate(frames_objs)]
    r.type_str = "autoware_perception_msgs/msg/DetectedObjects"
    return r


def obj_dict(o):
    return {"label": o.label, "score": 0.0, "cls_prob": o.score, "x": o.x, "y": o.y, "z": o.z, "qx": 0.0, "qy": 0.0, "qz": math.sin(o.yaw / 2), "qw": math.cos(o.yaw / 2), "l": o.length, "w": o.width, "h": o.height,
            "vx": o.lin[0], "vy": o.lin[1], "vz": 0.0, "wz": 0.0, "has_twist": False, "orient_av": 0, "n_cls": 1}


def write_bag(path, n):
    d = os.path.join(path, "replay_bag")
    os.makedirs(d)
    c = sqlite3.connect(os.path.join(d, "replay_bag_0.db3"))
    c.execute("create table topics(id integer primary key, name text, type text)")
    c.execute("create table messages(id integer primary key, topic_id integer, timestamp integer, data blob)")
    c.execute("insert into topics values (1, ?, 'x')", (bf.TOPIC,))
    for k in range(n):
        c.execute("insert into messages(topic_id, timestamp, data) values (1, ?, ?)", (k, bytes([k, 1, 2, 3])))
    c.commit()
    c.close()


def log_text(callbacks, t0=1795346869.0):
    """a node log with one frame per callback: (pre_ms, trt_ms, extra_ms after the 'Post-processing' line until 'Detections')"""
    L, t = ["[launch]: noise line", "[autoware_tensorrt_bevformer_node-1] [INFO] [%.9f] [tensorrt_bevformer]: Waiting for initialization..." % (t0 - 5)], t0
    for i, (pre, trt, tail) in enumerate(callbacks):
        t += 1.0
        L.append("[autoware_tensorrt_bevformer_node-1] [INFO] [%.9f] [tensorrt_bevformer]: Pre-processing : %d ms" % (t, pre))
        L.append("[autoware_tensorrt_bevformer_node-1] [INFO] [%.9f] [tensorrt_bevformer]: TRT Engine : %.3f ms" % (t + 0.1, trt))
        L.append("[autoware_tensorrt_bevformer_node-1] [INFO] [%.9f] [tensorrt_bevformer]: Inference : 70 ms" % (t + 0.15))
        L.append("[autoware_tensorrt_bevformer_node-1] [INFO] [%.9f] [tensorrt_bevformer]: Post-processing : 5 ms" % (t + 0.16))
        L.append("[autoware_tensorrt_bevformer_node-1] [INFO] [%.9f] [tensorrt_bevformer]: Detections: 9" % (t + 0.16 + tail / 1e3))
    return "\n".join(L) + "\n"


def write_cell(root, bag, cell, frames_objs, load=2.0, period_s=1.0, callbacks=None, md5="a" * 32):
    d = os.path.join(root, "p%s_%s" % (bag, cell))
    os.makedirs(d)
    with open(os.path.join(d, "bboxes.jsonl"), "w") as fh:
        for k, objs in enumerate(frames_objs):
            fh.write(json.dumps({"kind": "objects", "idx": k, "stamp_ns": T0 + k * PERIOD, "frame_id": "LIDAR_TOP", "t_recv_wall": 1795346869.0 + k * period_s, "n": len(objs), "objects": [obj_dict(o) for o in objs]}) + "\n")
    with open(os.path.join(d, "node.log"), "w") as fh:
        fh.write(log_text(callbacks or [(300, 45.0, 20)] * len(frames_objs)))
    with open(os.path.join(d, "loadavg.txt"), "w") as fh:
        fh.write("2026-11-22T11:27:01Z %.2f 1.0 1.0 1/100 5\n2026-11-22T11:27:03Z %.2f 1.0 1.0 1/100 6\n" % (load, load))
    with open(os.path.join(d, "run_meta.json"), "w") as fh:
        json.dump({"node_params": {"ref_time_source": "front_stamp", "backend": "tensorrt"}}, fh)
    with open(os.path.join(d, "provenance.txt"), "w") as fh:
        fh.write("  engine (fp32): 273847156 B, mtime x  md5 %s   /x/bevformer_small_fp32.engine\n" % md5)
    write_bag(d, len(frames_objs))
    return d


def write_ref(root, bag, variant, run):
    d = os.path.join(root, bag, variant)
    cd.write_run_file(run, d)
    with open(os.path.join(d, "ref_run_info.json"), "w") as fh:
        json.dump({"transport": "lossless", "decode_threshold": 0.1, "frames_run": len(run.frames), "ref_times_file": None, "torch": "x", "threads": 16, "weights_sha256": "w", "total_wall_s": 1.0, "total_cpu_s": 2.0}, fh)
    return d


# ----------------------------------------------------------------------------------------------------------------- tests
def test_registry_is_consistent():
    labels = {lb for lb, _ in bf.RUNS_TRT} | {lb for lb, _ in bf.RUNS_REF}
    assert len(labels) == len(bf.RUNS_TRT) + len(bf.RUNS_REF), "run labels must be unique"
    ids = [p[0] for p in bf.PAIRS]
    assert len(ids) == len(set(ids))
    secs = {s for s, _ in bf.SECTIONS}
    for pid, b, a, k, sec, txt in bf.PAIRS:
        assert b in labels and a in labels, pid
        assert k in ("cross", "noise", "other") and sec in secs and b != a, pid
    for p in bf.REPEAT_IDS + tuple(i for i, _ in bf.INDEPENDENT):
        assert p in ids, p
    for sid, b, a, pid in bf.SHIFT_PAIRS:
        assert b in labels and a in labels and pid in ids, sid
    rl = bf.run_labels()
    assert set(rl) == labels and rl["F3"]["meaning"].startswith("B32") and rl["R2"]["meaning"].endswith("repeat") and rl["RJ95"]["meaning"] == "R on JPEG q95 pixels" and rl["S1"]["cell"] == "p<bag>_stock_fp32_r1"
    cmds = bf.commands("/t", "/r", "/c", ("019", "090"))
    assert len(cmds) == 2 and all(c.count("--pair ") == len(bf.PAIRS) and c.count("--run ") == len(labels) for c in cmds)
    assert "ttaw-p3d-floors-019" in cmds[0] and "/c/090" in cmds[1]


def test_timing_statistics_use_median_and_nearest_rank():
    s = bf.tstats(list(range(1, 15)))
    assert s["n"] == 14 and s["median"] == 7.5 and s["max"] == 14.0 and s["min"] == 1.0
    assert s["p95"] == cd.pct(list(range(1, 15)), .95) and s["p99"] == 14.0
    assert bf.tstats([]) == {"n": 0}
    assert bf.tstats([None, 3.0])["n"] == 1
    assert bf.tcell(bf.tstats([1, 2, 3])) == "2.0 / 3.0 / 3.0 / 3.0"


def test_node_frames_reconstruct_the_callback_time():
    fr = bf.node_frames(log_text([(366, 179.332, 290), (156, 46.08, 120)]))
    assert len(fr) == 2
    # callback = (time of Detections - time of Pre-processing) * 1000 + pre_ms ; Detections is 0.16 s + tail after the Pre-processing line
    assert abs(fr[0]["callback_ms"] - (160 + 290 + 366)) < 0.5, fr[0]
    assert abs(fr[1]["callback_ms"] - (160 + 120 + 156)) < 0.5
    assert fr[0]["trt_ms"] == 179.332 and fr[1]["pre_ms"] == 156.0 and fr[0]["det"] == 9
    assert bf.node_frames("nothing\n[x] no stamp: Detections: 3\n") == []


def test_cell_facts_and_groups():
    with tempfile.TemporaryDirectory() as td:
        objs = scene(1)
        write_cell(td, "019", "fs_fp32_r1", objs, load=17.0, period_s=1.0, callbacks=[(400, 180.0, 100)] + [(200, 45.0, 60)] * 14)
        write_cell(td, "019", "fs_fp32_r2", objs, load=17.0, period_s=1.0, callbacks=[(420, 170.0, 100)] + [(210, 47.0, 60)] * 14)
        write_cell(td, "019", "fs_fp32_rt1", objs[:14], load=2.0, period_s=0.5)
        c1 = bf.cell_facts(td, "019", "F1", "fs_fp32_r1")
        assert c1["outputs"] == 15 and c1["regime"] == "loaded" and c1["engine"] == "fp32" and c1["rate"] == "1.0" or c1["rate"] == "0.5"
        assert c1["rate"] == "0.5" and c1["wall_period_nominal_ms"] == 1000.1
        assert abs(c1["callback_first_ms"] - (160 + 100 + 400)) < 0.5 and len(c1["callback_later_ms"]) == 14
        assert len(c1["period_ms"]) == 14 and abs(c1["period_ms"][0] - 1000.0) < 1.0
        assert c1["engine_md5"] == "a" * 32 and c1["node_params"]["ref_time_source"] == "front_stamp"
        c3 = bf.cell_facts(td, "019", "FR1", "fs_fp32_rt1")
        assert c3["rate"] == "1.0" and c3["regime"] == "idle" and c3["outputs"] == 14 and c3["wall_period_nominal_ms"] == 500.1
        c2 = bf.cell_facts(td, "019", "F2", "fs_fp32_r2")
        g = bf.timing_groups({"F1": c1, "F2": c2, "FR1": c3})
        k = "fs_fp32_rate0.5_loaded"
        assert k in g and g[k]["cells"] == ["F1", "F2"] and g[k]["callback_later"]["n"] == 28 and "fs_fp32_rate1.0_idle" in g
        assert bf.cell_facts(td, "019", "X", "fs_fp32_r9") is None


def test_bit_equality_and_serialized_messages():
    with tempfile.TemporaryDirectory() as td:
        objs = scene(2)
        a = write_cell(td, "019", "fs_fp32_r1", objs)
        b = write_cell(td, "019", "fs_fp32_r2", objs)
        c = write_cell(td, "019", "fs_fp32_r3", moved(objs, dx=1e-9))
        fa, fb, fc = bf.raw_frames(a), bf.raw_frames(b), bf.raw_frames(c)
        r = bf.bit_equal_pair(fa, fb, bf.cdr_blobs(a), bf.cdr_blobs(b))
        assert r["all_bit_equal"] and r["frames_bit_equal"] == 15 and r["cdr_equal"] == 15 and r["cdr_total"] == 15
        r = bf.bit_equal_pair(fa, fc)
        assert not r["all_bit_equal"] and r["frames_bit_equal"] == 0 and r["first_differing_index"] == 0
        r = bf.bit_equal_pair(fa, {k: v for k, v in list(fb.items())[:14]})
        assert not r["all_bit_equal"] and r["a_only"] == 1
        assert bf.cdr_blobs(td) is None
        d = bf.determinism(td, td, "019")
        assert "fs_fp32_rate1.0_vs_rate0.5" not in d          # no rate-1.0 cells in this tree
        g = d["fs_fp32_rate0.5"]
        assert len(g["pairs"]) == 3 and not g["all_pairs_bit_equal"] and sum(1 for p in g["pairs"] if p["all_bit_equal"]) == 1


def test_cross_rate_group_reports_a_lost_set():
    with tempfile.TemporaryDirectory() as td:
        objs = scene(8)
        write_cell(td, "019", "fs_fp32_r1", objs)
        write_cell(td, "019", "fs_fp32_rt1", objs)                              # same bytes: the replay rate itself changes nothing
        write_cell(td, "019", "fs_fp32_rt2", objs[:1] + objs[2:])               # the second set is lost: 14 outputs, later ones differ in stamp
        g = bf.determinism(td, td, "019")["fs_fp32_rate1.0_vs_rate0.5"]
        assert g["cells"] == ["F1", "FR1", "FR2"] and g["pairs"][0]["all_bit_equal"] and g["pairs"][0]["cdr_equal"] == 15
        assert not g["pairs"][1]["all_bit_equal"] and g["pairs"][1]["frames_paired"] < 15 and not g["all_pairs_bit_equal"]


def test_reference_run_files_are_compared_bit_for_bit():
    with tempfile.TemporaryDirectory() as td:
        run = run_of("R", scene(3))
        write_ref(td, "019", "lossless", run)
        write_ref(td, "019", "lossless_r2", run_of("R2", scene(3)))
        d = bf.determinism(td, td, "019")
        g = d["ref_lossless_rate_n/a"]
        assert g["all_pairs_bit_equal"] and g["pairs"][0]["frames_paired"] == 15
        write_ref(td, "090", "lossless", run)
        write_ref(td, "090", "lossless_r2", run_of("R2", moved(scene(3), dx=1e-7)))
        assert not bf.determinism(td, td, "090")["ref_lossless_rate_n/a"]["all_pairs_bit_equal"]


def test_translation_is_recovered_and_the_rest_is_reported():
    rnd = random.Random(4)
    A = [mk(0.3 + 0.6 * rnd.random(), (1, 2, 7)[i % 3], rnd.uniform(-30, 30), rnd.uniform(-30, 30)) for i in range(40)]
    B = [mk(o.score, o.label, o.x + 0.01, o.y + 5.5 + rnd.uniform(-0.02, 0.02)) for o in A] + [mk(0.15, 1, 3.0, 3.0)]
    r = bf.align_translation(A, B)
    assert abs(r["dx"] - 0.01) < 0.03 and abs(r["dy"] - 5.5) < 0.05, r
    assert r["matched"] == 40 and r["n_b"] == 41 and r["matched_b_ge0.2"] == r["n_b_ge0.2"] == 40
    assert bf.align_translation([mk(0.05, 1, 0, 0)], [mk(0.05, 1, 0, 0)]) is None
    ra, rb = run_of("A", [A] * 3), run_of("B", [B] * 3)
    s = bf.shift_report(ra, rb)
    assert s["frames"] == 3 and abs(s["dy_median"] - 5.5) < 0.05 and s["recall"] == 1.0 and s["precision"] == round(40 / 41, 4)
    assert s["shift_m"]["median"] > 5.4


def _compare_doc(runs, pairs):
    cfg = {"dists": cd.DEFAULT_DISTS, "ious": cd.DEFAULT_IOUS, "primary_dist": 0.5, "primary_iou": 0.5, "topic": "t", "extras": set(cb.PROFILE["extras"]), "frame_step": 5, "expect_frames": 15, "frame0_ns": None,
           "kinds": {(b, a): k for b, a, k in pairs}}
    with cb.installed():
        cd.use_profile("bevformer")
        res, _ = cd.compare_runs(runs, [(b, a) for b, a, _ in pairs], cfg)
    return json.loads(json.dumps(res))


def test_pair_record_reads_the_tools_numbers():
    objs = scene(5)
    runs = {"A": run_of("A", objs), "B": run_of("B", moved(objs, dx=0.1, ds=0.01)), "C": run_of("C", objs)}
    doc = _compare_doc(runs, [("B", "A", "cross"), ("C", "A", "noise")])
    rec = bf.pair_record(doc["comparisons"][1])
    assert rec["match"]["ge0.2"]["0.5"]["recall"] == 1.0 and rec["match"]["ge0.1"]["0.5"]["precision"] == 1.0
    assert rec["errors"]["ge0.1"]["centre"]["max"] == 0.0 and rec["errors"]["ge0.2"]["score"]["p95"] == 0.0
    assert rec["label_agreement"]["agreement"] == 1.0 and rec["frame0"]["index"] == 0 and len(rec["per_index"]) == 15 and rec["complete"] is True
    assert rec["frame0"]["recall_ge0.1"] == 1.0 and rec["displacement"]["dx_abs_max_over_frames"] == 0.0
    rb = bf.pair_record(doc["comparisons"][0])
    assert abs(rb["errors"]["ge0.1"]["centre"]["max"] - 0.1) < 1e-4 and abs(rb["errors"]["ge0.1"]["score"]["max"] - 0.01) < 1e-5
    assert abs(rb["displacement"]["dx_median_of_frame_medians"] - 0.1) < 1e-4 and rb["match"]["ge0.1"]["0.25"]["recall"] == 1.0
    assert rb["strict_ge0.2"]["0.5"]["recall"] is not None and rb["verdicts"]["frame_id_is_LIDAR_TOP"] is True
    q = bf.quantities(rec)
    assert q["band_recall_ge0.2@0.5"] == 1.0 and q["centre_diff_max_m_ge0.2"] == 0.0 and q["per_index_min_recall_ge0.2@0.5"] == 1.0 and q["frame0_recall_ge0.2@0.5"] == 1.0
    assert q["card_recall_ge0.2@0.5"] == 1.0 and q["card_precision_ge0.2@0.25"] == 1.0 and q["card_recall_ge0.1@0.5"] is None   # ge0.1 is added in process by build()
    # an object removed in B: recall of A falls, precision of B does not
    doc2 = _compare_doc({"A": run_of("A", objs), "B": run_of("B", moved(objs, drop_last=True))}, [("B", "A", "cross")])
    r2 = bf.pair_record(doc2["comparisons"][0])
    assert r2["match"]["ge0.1"]["0.5"]["recall"] < 1.0 and r2["match"]["ge0.1"]["0.5"]["precision"] == 1.0


def test_card_rule_in_process_equals_the_tool():
    objs = scene(7)
    a = run_of("A", objs)
    b = run_of("B", moved(objs[:], dx=0.2, dy=-0.1, ds=0.02, drop_last=True))
    c = run_of("C", moved(objs, dx=0.7))                   # beyond 0.5 m: no partner at 0.25 / 0.5 m, partners at 1.0 m
    doc = _compare_doc({"A": a, "B": b, "C": c}, [("B", "A", "cross"), ("C", "A", "cross")])
    with cb.installed():
        cd.use_profile(cb.PROFILE_NAME)
        for k, (rb, name) in enumerate(((b, "B vs A"), (c, "C vs A"))):
            tool = doc["comparisons"][k]["card_rule_by_distance_m"]
            mine = bf.card_rule_pair(a, rb)
            assert bf.card_check(tool, mine) == [], name
            assert mine["0"]["0.5"]["n_a"] == sum(len(o) for o in objs)            # threshold 0 = every object
            assert mine["0"]["0.5"]["n_a"] >= mine["0.2"]["0.5"]["n_a"] > 0
    assert bf.card_check(doc["comparisons"][1]["card_rule_by_distance_m"], bf.card_rule_pair(a, b)) != []       # the check does notice a difference
    mine = bf.card_rule_pair(a, c)
    assert mine["0"]["0.5"]["recall"] == 0.0 and mine["0"]["1"]["recall"] == 1.0


def test_identical_rows_are_merged_only_inside_a_section():
    recs = [{"section": "a1", "text": "x1"}, {"section": "a1", "text": "x2"}, {"section": "a1", "text": "x3"}, {"section": "a2", "text": "y1"}, {"section": "a2", "text": "y2"}]
    vals = {"x1": 1, "x2": 1, "x3": 2, "y1": 1, "y2": 1}
    rows = bf.collapsed(recs, lambda r: [vals[r["text"]]])
    assert rows == [["(a) x1; x2 (identical rows)", 1], ["(a) x3", 2], ["(a) y1; y2 (identical rows)", 1]], rows
    assert bf.perfect_value("card_recall_ge0.2@0.5") == 1.0 and bf.perfect_value("centre_diff_p95_m_ge0.2") == 0.0 and bf.perfect_value("per_index_min_recall_ge0.2@0.5") == 1.0


def test_end_to_end_report_on_a_synthetic_tree():
    with tempfile.TemporaryDirectory() as td:
        trt, ref, cmpd, out = (os.path.join(td, x) for x in ("trt", "ref", "cmp", "out"))
        os.makedirs(trt)
        objs = scene(6)
        write_cell(trt, "019", "fs_fp32_r1", objs, load=2.0, callbacks=[(300, 120.0, 50)] + [(110, 46.0, 40)] * 14)
        write_cell(trt, "019", "fs_fp32_r2", objs, load=2.0)
        write_cell(trt, "019", "fs_fp16_r1", moved(objs, dx=0.02, ds=0.003), load=2.0, md5="b" * 32)
        write_cell(trt, "019", "now_fp32_r1", moved(objs, dy=-5.5), load=17.0)
        write_ref(ref, "019", "lossless", run_of("R", moved(objs, dx=0.004)))
        write_ref(ref, "019", "lossless_r2", run_of("R2", moved(objs, dx=0.004)))
        runs = {"F1": run_of("F1", objs), "F2": run_of("F2", objs), "H1": run_of("H1", moved(objs, dx=0.02, ds=0.003)), "R": run_of("R", moved(objs, dx=0.004)), "R2": run_of("R2", moved(objs, dx=0.004)),
                "N1": run_of("N1", moved(objs, dy=-5.5))}
        doc = _compare_doc(runs, [("F2", "F1", "noise"), ("H1", "F1", "cross"), ("R", "F1", "cross"), ("R2", "R", "noise"), ("F1", "N1", "other")])
        os.makedirs(os.path.join(cmpd, "019"))
        with open(os.path.join(cmpd, "019", "compare.json"), "w") as fh:
            json.dump(doc, fh)
        rep = bf.build(trt, ref, cmpd, ("019",))
        b = rep["bags"]["019"]
        assert set(b["pairs"]) == {"a1_b32_r2", "b_ref_vs_b32", "c_b16_vs_b32", "a3_ref_r2", "g1_fs_vs_now1"}, sorted(b["pairs"])
        assert any("fs_fp32_r3" in p for p in rep["problems"]) and any("d_ref_vs_b16" in p for p in rep["problems"])
        assert rep["tt_output_used"] is False and rep["chip_touched"] is False and rep["ref_time_source"] == "front_stamp"
        assert b["determinism"]["fs_fp32_rate0.5"]["all_pairs_bit_equal"] and b["determinism"]["fs_fp32_rate0.5"]["all_cdr_equal"]
        assert b["determinism"]["ref_lossless_rate_n/a"]["all_pairs_bit_equal"]
        assert b["engine_md5"] == {"fp16": ["b" * 32], "fp32": ["a" * 32]} or b["engine_md5_consistent"] is False
        g = b["timing_groups"]["fs_fp32_rate0.5_idle"]
        assert g["cells"] == ["F1", "F2"] and g["callback_later"]["n"] == 28 and abs(g["callback_first_ms"][0] - 510.0) < 1.0
        assert "now_fp32_rate0.5_loaded" in b["timing_groups"]
        pt = rep["pooled_timing"]
        assert set(pt) == {"fs_fp32_idle", "fs_fp16_idle"} and pt["fs_fp32_idle"]["callback_later"]["n"] == 28 and pt["fs_fp32_idle"]["callback_first"]["n"] == 2 and pt["fs_fp16_idle"]["cells"] == ["019/H1"]
        assert b["cells"]["F1"]["ref_time_source"] == "front_stamp" and b["cells"]["N1"]["ref_time_source"] == "front_stamp"       # the synthetic run_meta carries front_stamp for every cell
        assert b["ref_runs"]["R"]["transport"] == "lossless" and b["ref_runs"]["R"]["decode_threshold"] == 0.1
        sh = b["shift"]["g1_fs_vs_now1"]
        assert abs(sh["dy_median"] - 5.5) < 0.05 and sh["recall"] == 1.0
        assert b["card_check"] == {"pairs_checked": 5, "pairs_with_a_difference": []}, b["card_check"]
        assert b["pairs"]["b_ref_vs_b32"]["card"]["ge0.1"]["0.5"]["n_a"] == sum(len(o) for o in objs)
        inv = rep["implications"]["card_recall_ge0.2@0.5"]["bags"]["019"]
        assert inv["repeat_b32_is_perfect"] is True and inv["independent"]["R vs B32"] == 1.0 and inv["independent"]["B16 vs B32"] is not None
        assert rep["implications"]["card_precision_ge0.1@0.5"]["bags"]["019"]["repeat_b32_is_perfect"] is True
        inv2 = rep["implications"]["centre_diff_p95_m_ge0.2"]["bags"]["019"]
        assert inv2["repeat_b32"] == [0.0] and inv2["repeat_b32_is_perfect"] is True and inv2["independent"]["R vs B32"] > 0
        md = bf.render_md(rep)
        for key in ("## Bag 019", "### Determinism of repeats", "(b) R vs B32", "(c) B16 vs B32", "card rule, band >= 0.1", "Per-output-index agreement", "Callback time and engine-only time", "Floor inventory", "Problems"):
            assert key in md, key
        with contextlib.redirect_stdout(io.StringIO()):
            assert bf.main(["report", "--trt-root", trt, "--ref-root", ref, "--compare-dir", cmpd, "--out", out, "--bags", "019"]) == 0
        j = json.load(open(os.path.join(out, "floors.json")))
        assert j["format"] == bf.FORMAT and "019" in j["bags"] and os.path.isfile(os.path.join(out, "floors.md"))
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            assert bf.main(["commands", "--bags", "019"]) == 0
        assert buf.getvalue().count("--pair ") == len(bf.PAIRS)


def test_a_missing_compare_json_is_reported_not_fatal():
    with tempfile.TemporaryDirectory() as td:
        rep = bf.build(td, td, td, ("019",), with_shift=False)
        assert any("no readable compare.json" in p for p in rep["problems"]) and rep["bags"]["019"]["pairs"] == {}
        assert bf.render_md(rep).startswith("# BEVFormer TT-blind floors")


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print("PASS", t.__name__)
        except Exception:                               # noqa: BLE001
            failed += 1
            print("FAIL", t.__name__)
            traceback.print_exc()
        finally:
            cd.use_profile("centerpoint")
    print("%d tests, %d failed" % (len(TESTS), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
