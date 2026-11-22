#!/usr/bin/env python3
"""compare_bevformer.py - the BEVFORMER profile of the detection comparison (Phase 3d, docs/phase3/bevformer-design.md 10.4, docs/phase3/bevformer-reference.md). A NEW file that uses
compare_detections.py as a LIBRARY (``import compare_detections``) and edits nothing in it: the profile, the score reader and the extra blocks are installed into the imported module for the duration of
one command-line run (``install()`` / ``uninstall()``; importing this file changes nothing), the matching, the bands, the format-identity check, the run summaries, the JSON and the markdown are the
tool's own. When the BEVDet measurement session is over, the additions can be merged into compare_detections.py.

USAGE (the same arguments as compare_detections.py, with the profile set; needs rosbag2_py only to read rosbag2 directories: bevformer_compare.sh starts an Autoware container for that)
    python3 compare_bevformer.py --run LABEL=PATH [--run LABEL=PATH ...] [--pair B:A[:cross|noise|other] ...] [--json OUT.json] [--md OUT.md] [--csv DIR] [--frame-step 5 --expect-frames 15]
    python3 compare_bevformer.py --selftest        the unit tests of test_compare_bevformer.py (synthetic data, no ROS)
    PATH   a rosbag2 directory of the node's output (or the replay output directory with replay_bag/), a RUN-FILE directory (detections_run.json: ref_bevformer_cpu.py), or a recorder directory

WHAT THE PROFILE CHANGES against the default (CenterPoint) profile of compare_detections.py
    score         classification[0].probability (the node never sets existence_probability: it is 0 on every object); the value of existence_probability is kept per object and REPORTED (it must be 0 in
                  every run: a node that fills it is not the stock node)
    frame         both runs publish header.frame_id LIDAR_TOP (hard-coded in the node); matching does not use the frame, the run summary lists the frame ids and the verdict below requires LIDAR_TOP
    classes       the labels of the messages: CAR, TRUCK (car's neighbours truck, construction_vehicle, bus, trailer all publish TRUCK), BICYCLE, MOTORCYCLE, PEDESTRIAN, UNKNOWN (barrier and traffic_cone);
                  a class flip inside TRUCK or UNKNOWN is invisible in the messages (the reference's detections_ext.json carries the network class)
    bands         all / lt0.2 / ge0.2 (the criterion band: score by the object's own run) / 0.2-0.5 / ge0.5 / ge0.9; both runs are made with the node's score_thre 0.1 and the 0.2 band is applied here
    matching      class aware, greedy by A score, BEV centre distance 0.5 m PRIMARY (the card's rule), 0.25 / 1.0 / 2.0 m reported; strict (both lists cut at 0.2 before matching) and the card's two-sided rule
    velocity      twist.linear.x, .y read directly as (vx, vy) of the network although has_twist is false (the node never sets it): error of matched pairs
    per output    one row per output index (the temporal BEV history is recurrent over the whole sequence: each frame depends on the one before, so agreement by index is the main diagnostic); output 0
                  (no history: the per-frame numerics alone) and outputs 1 and later are summarised apart
    displacement  the median (dx, dy) of the matched pairs per frame and over the run: a ref_time difference between two runs shows up as a common shift of all boxes along the heading (design 6.2)
Everything else (message-format identity, QoS, periods, frames paired by equal header.stamp, noise / cross pairs) is compare_detections.py unchanged.
"""
import contextlib
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_detections as cd  # noqa: E402

_BASE_OBJ_FROM_MSG = cd.obj_from_msg          # the tool's own reader, captured at import (the patched reader of install() must not call itself)
PROFILE_NAME = "bevformer"
DEF_TOPIC_BEVFORMER = "/tensorrt_bevformer/output_boxes"        # the node's ~/output_boxes under its default name (design 3.2: INFERENCE from the launch file; --topic overrides it)
EXPECT_FRAME_ID = "LIDAR_TOP"
PROFILE = {"bands": (("all", 0.0, math.inf), ("lt0.2", 0.0, 0.2), ("ge0.2", 0.2, math.inf), ("0.2-0.5", 0.2, 0.5), ("ge0.5", 0.5, math.inf), ("ge0.9", 0.9, math.inf)),
           "crit_band": "ge0.2", "crit_lo": 0.2, "md_bands": ("all", "ge0.2", "lt0.2", "0.2-0.5", "ge0.5", "ge0.9"), "diag_filter": "", "title": "BEVFormer detection comparison",
           "topic": DEF_TOPIC_BEVFORMER, "debug_prefix": "", "extras": ("strict", "card_rule"), "primary_dist": 0.5}


class BfObj(cd.Obj):
    """An Obj that also remembers the message's existence_probability (the node leaves it at 0: ``Obj.score`` carries classification[0].probability under this profile)."""
    __slots__ = ("exist",)


def bf_obj(o, exist=0.0):
    n = BfObj()
    for k in cd.Obj.__slots__:
        setattr(n, k, getattr(o, k))
    n.exist = float(exist)
    return n


def obj_from_msg_bevformer(o):
    """autoware_perception_msgs/DetectedObject -> BfObj with score = classification[0].probability (0 when the list is empty)."""
    base = _BASE_OBJ_FROM_MSG(o)
    n = bf_obj(base, exist=base.score)
    n.score = float(base.cls_prob) if base.n_cls else 0.0
    return n


# ----------------------------------------------------------------------------------------------------------------- the extra blocks
def _p(v, q):
    return cd.pct(v, q) if v else None


def per_index_rows(A_by_stamp, B_by_stamp, both, cfg, pd):
    """One row per paired output: index = round((stamp - frame0) / period), counts, the criterion-band recall / precision at the primary radius and at 1.0 m (class aware), the matched-pair centre error,
    and the median (dx, dy) of B against A over the matched pairs (the common displacement)."""
    allst = sorted(set(A_by_stamp) | set(B_by_stamp))
    gaps = [b - a for a, b in zip(sorted(A_by_stamp), sorted(A_by_stamp)[1:])] or [b - a for a, b in zip(sorted(B_by_stamp), sorted(B_by_stamp)[1:])]
    period = statistics.median(gaps) if gaps else None
    f0 = cfg.get("frame0_ns") if cfg.get("frame0_ns") is not None else (allst[0] if allst else None)
    step = cfg.get("frame_step") or 1
    lo = cd.CRIT_LO
    rows = []
    for s in both:
        A, B = A_by_stamp[s].objs, B_by_stamp[s].objs
        idx = int(round((s - f0) / period)) if period and f0 is not None else None
        row = {"stamp": s, "index": idx, "keyframe": None if idx is None else idx * step, "n_a": len(A), "n_b": len(B), "n_a_crit": sum(1 for a in A if a.score >= lo), "n_b_crit": sum(1 for b in B if b.score >= lo)}
        for d in sorted({pd, 1.0}):
            pr = cd.greedy_match(A, B, cd.dist_cost, lambda c, d=d: c <= d)
            ma, mb = {i for i, _, _ in pr}, {j for _, j, _ in pr}
            row["m_a_crit@%g" % d] = sum(1 for i in ma if A[i].score >= lo)
            row["m_b_crit@%g" % d] = sum(1 for j in mb if B[j].score >= lo)
            row["recall@%g" % d] = cd.rnd(cd.ratio(row["m_a_crit@%g" % d], row["n_a_crit"]))
            row["precision@%g" % d] = cd.rnd(cd.ratio(row["m_b_crit@%g" % d], row["n_b_crit"]))
            if d == pd:
                dxs = [B[j].x - A[i].x for i, j, _ in pr]
                dys = [B[j].y - A[i].y for i, j, _ in pr]
                row["pairs"] = len(pr)
                row["dx_median"] = cd.rnd(statistics.median(dxs)) if dxs else None
                row["dy_median"] = cd.rnd(statistics.median(dys)) if dys else None
                row["centre_err_max"] = cd.rnd(max(c for _, _, c in pr)) if pr else None
        rows.append(row)
    rows.sort(key=lambda r: r["stamp"])
    return rows, period, f0, step


def agg_rows(sel, pdk):
    na, ma = sum(r["n_a_crit"] for r in sel), sum(r["m_a_crit@" + pdk] for r in sel)
    nb, mb = sum(r["n_b_crit"] for r in sel), sum(r["m_b_crit@" + pdk] for r in sel)
    return {"frames": len(sel), "n_a_crit": na, "recall": cd.rnd(cd.ratio(ma, na)), "n_b_crit": nb, "precision": cd.rnd(cd.ratio(mb, nb))}


def bevformer_blocks(ra, rb, cfg):
    """The BEVFormer blocks of one comparison (B against A), see the module docstring. Pure function of the two runs and the configuration."""
    fa, fb = {f.stamp: f for f in ra.frames}, {f.stamp: f for f in rb.frames}
    both = sorted(set(fa) & set(fb))
    pd = cfg["primary_dist"]
    pdk = "%g" % pd
    rows, period, f0, step = per_index_rows(fa, fb, both, cfg, pd)
    exp = cfg.get("expect_frames")
    idxs = {r["index"] for r in rows}
    out = {"criterion_band": cd.CRIT_BAND, "primary_dist_m": pd, "frame0_ns": f0, "period_ms": cd.rnd(period / 1e6, 3) if period else None, "frame_step": step, "expected_outputs": exp,
           "paired_outputs": len(both), "a_outputs": len(fa), "b_outputs": len(fb), "rows": rows}
    if exp is not None:
        out["missing_indices"] = sorted(set(range(exp)) - idxs)
        out["complete"] = bool(len(both) == exp and len(fa) == exp and len(fb) == exp and not out["missing_indices"])
    if rows and "m_a_crit@" + pdk in rows[0]:
        out["output_0_alone_no_history"] = agg_rows([r for r in rows if r["index"] == 0], pdk)
        out["outputs_1_and_later_history"] = agg_rows([r for r in rows if r["index"] is not None and r["index"] >= 1], pdk)
        # the same at 1.0 m for the two groups
        out["output_0_alone_no_history@1"] = agg_rows([r for r in rows if r["index"] == 0], "1")
        out["outputs_1_and_later_history@1"] = agg_rows([r for r in rows if r["index"] is not None and r["index"] >= 1], "1")
    dx = [r["dx_median"] for r in rows if r.get("dx_median") is not None]
    dy = [r["dy_median"] for r in rows if r.get("dy_median") is not None]
    out["common_displacement_b_minus_a_m"] = {"frames": len(dx), "dx_median_of_frame_medians": cd.rnd(statistics.median(dx)) if dx else None, "dy_median_of_frame_medians": cd.rnd(statistics.median(dy)) if dy else None,
                                              "dx_abs_max_over_frames": cd.rnd(max(abs(v) for v in dx)) if dx else None, "dy_abs_max_over_frames": cd.rnd(max(abs(v) for v in dy)) if dy else None,
                                              "note": "median (dx, dy) of the matched pairs per frame: a common shift of all boxes between two runs is a ref_time (ego pose) difference, not a detection difference"}
    # velocity: (vx, vy) = twist.linear.x, .y of the message although has_twist is false
    vel_all, vel_crit, vxe, vye = [], [], [], []
    n_pairs = 0
    for s in both:
        A, B = fa[s].objs, fb[s].objs
        for i, j, _ in cd.greedy_match(A, B, cd.dist_cost, lambda c: c <= pd):
            e = math.hypot(A[i].lin[0] - B[j].lin[0], A[i].lin[1] - B[j].lin[1])
            vel_all.append(e)
            vxe.append(abs(A[i].lin[0] - B[j].lin[0]))
            vye.append(abs(A[i].lin[1] - B[j].lin[1]))
            if A[i].score >= cd.CRIT_LO:
                vel_crit.append(e)
            n_pairs += 1
    out["velocity_error_mps"] = {"all": cd.stats(vel_all), cd.CRIT_BAND: cd.stats(vel_crit), "vx_abs": cd.stats(vxe), "vy_abs": cd.stats(vye),
                                 "note": "(vx, vy) = twist.linear.x, .y read although has_twist is false in both runs; pairs at the primary radius, class aware"}
    # what each run publishes: existence_probability, frame ids, labels
    def run_facts(r):
        objs = [o for f in r.frames for o in f.objs]
        labels = {}
        for o in objs:
            labels[cd.label_name(o.label)] = labels.get(cd.label_name(o.label), 0) + 1
        return {"objects": len(objs), "existence_probability_nonzero": sum(1 for o in objs if getattr(o, "exist", 0.0) != 0.0), "score_min": cd.rnd(min((o.score for o in objs), default=None) if objs else None),
                "frame_ids": sorted({f.frame_id for f in r.frames}), "has_twist_objects": sum(1 for o in objs if o.has_twist), "labels": dict(sorted(labels.items()))}
    fa_, fb_ = run_facts(ra), run_facts(rb)
    out["run_facts"] = {"a": fa_, "b": fb_}
    out["verdicts"] = {"frame_id_is_LIDAR_TOP": fa_["frame_ids"] == [EXPECT_FRAME_ID] and fb_["frame_ids"] == [EXPECT_FRAME_ID],
                       "existence_probability_zero_everywhere": fa_["existence_probability_nonzero"] == 0 and fb_["existence_probability_nonzero"] == 0,
                       "has_twist_false_everywhere": fa_["has_twist_objects"] == 0 and fb_["has_twist_objects"] == 0}
    return out


def render_bevformer(c):
    """Markdown of the 'bevformer' block of one comparison."""
    b = c.get("bevformer")
    if not b:
        return []
    L = ["### BEVFORMER blocks (compare_bevformer.py)", ""]
    pdk = "%g" % b["primary_dist_m"]
    v = b["verdicts"]
    L += ["Run facts: A %s, B %s. Verdicts: frame_id LIDAR_TOP in both runs: **%s**; existence_probability 0 on every object of both runs: **%s**; has_twist false on every object: **%s**." % (
        json.dumps(b["run_facts"]["a"]), json.dumps(b["run_facts"]["b"]), v["frame_id_is_LIDAR_TOP"], v["existence_probability_zero_everywhere"], v["has_twist_false_everywhere"]), ""]
    rows = [[r["index"], r["keyframe"], r["n_a"], r["n_b"], r["n_a_crit"], r["n_b_crit"], cd.fmt(r.get("recall@" + pdk), 3), cd.fmt(r.get("precision@" + pdk), 3), cd.fmt(r.get("recall@1"), 3), cd.fmt(r.get("precision@1"), 3),
             cd.fmt(r.get("dx_median"), 3), cd.fmt(r.get("dy_median"), 3), cd.fmt(r.get("centre_err_max"), 3)] for r in b["rows"]]
    L += ["#### Per output index (frame0 = first stamp, period %s ms; expected outputs %s, paired %d, complete: %s)" % (cd.fmt(b["period_ms"], 1), b["expected_outputs"], b["paired_outputs"], b.get("complete", "n/a")), "",
          cd.table(["index", "key frame", "A", "B", "A >= thr", "B >= thr", "recall @%s m" % pdk, "precision @%s m" % pdk, "recall @1 m", "precision @1 m", "dx median m", "dy median m", "centre err max m"], rows), ""]
    if "output_0_alone_no_history" in b:
        g = lambda k: b[k]
        L += [cd.table(["outputs", "frames", "A >= thr", "recall", "B >= thr", "precision"],
                       [["0 alone (no history) @%s m" % pdk, g("output_0_alone_no_history")["frames"], g("output_0_alone_no_history")["n_a_crit"], cd.fmt(g("output_0_alone_no_history")["recall"], 4), g("output_0_alone_no_history")["n_b_crit"],
                         cd.fmt(g("output_0_alone_no_history")["precision"], 4)],
                        ["1 and later (history) @%s m" % pdk, g("outputs_1_and_later_history")["frames"], g("outputs_1_and_later_history")["n_a_crit"], cd.fmt(g("outputs_1_and_later_history")["recall"], 4),
                         g("outputs_1_and_later_history")["n_b_crit"], cd.fmt(g("outputs_1_and_later_history")["precision"], 4)],
                        ["0 alone @1 m", g("output_0_alone_no_history@1")["frames"], g("output_0_alone_no_history@1")["n_a_crit"], cd.fmt(g("output_0_alone_no_history@1")["recall"], 4), g("output_0_alone_no_history@1")["n_b_crit"],
                         cd.fmt(g("output_0_alone_no_history@1")["precision"], 4)],
                        ["1 and later @1 m", g("outputs_1_and_later_history@1")["frames"], g("outputs_1_and_later_history@1")["n_a_crit"], cd.fmt(g("outputs_1_and_later_history@1")["recall"], 4),
                         g("outputs_1_and_later_history@1")["n_b_crit"], cd.fmt(g("outputs_1_and_later_history@1")["precision"], 4)]]), ""]
    d = b["common_displacement_b_minus_a_m"]
    L += ["Common displacement of B against A over the matched pairs (median of the per-frame medians): dx %s m, dy %s m; largest |dx| %s m, |dy| %s m over %d frames. %s" % (
        cd.fmt(d["dx_median_of_frame_medians"], 4), cd.fmt(d["dy_median_of_frame_medians"], 4), cd.fmt(d["dx_abs_max_over_frames"], 4), cd.fmt(d["dy_abs_max_over_frames"], 4), d["frames"], d["note"]), ""]
    ve = b["velocity_error_mps"]
    L += ["Velocity error of matched pairs, (vx, vy) read from twist.linear (m/s): all %s; band %s %s; |dvx| %s; |dvy| %s." % (
        cd.st_cell(ve["all"], ("n", "p50", "p95", "max"), 4), cd.CRIT_BAND, cd.st_cell(ve[cd.CRIT_BAND], ("n", "p50", "p95", "max"), 4), cd.st_cell(ve["vx_abs"], ("p50", "p95", "max"), 4), cd.st_cell(ve["vy_abs"], ("p50", "p95", "max"), 4)), ""]
    return L


# ----------------------------------------------------------------------------------------------------------------- install into the imported module
class _Saved:
    pass


def install():
    """Register the profile in compare_detections and patch its score reader, compare_pair and render_extras for this process. Returns the object ``uninstall`` takes."""
    s = _Saved()
    s.profile_present = PROFILE_NAME in cd.PROFILES
    s.obj_from_msg, s.compare_pair, s.render_extras = cd.obj_from_msg, cd.compare_pair, cd.render_extras
    s.read_run_file, s.read_recorder_jsonl = cd.read_run_file, cd.read_recorder_jsonl
    cd.PROFILES[PROFILE_NAME] = dict(PROFILE)

    def compare_pair(ra, rb, cfg):
        res, priv = s.compare_pair(ra, rb, cfg)
        if cd.PROFILE == PROFILE_NAME:
            res["bevformer"] = bevformer_blocks(ra, rb, cfg)
        return res, priv

    def render_extras(c):
        return s.render_extras(c) + (render_bevformer(c) if cd.PROFILE == PROFILE_NAME else [])

    def read_run_file(label, path):
        run = s.read_run_file(label, path)
        if cd.PROFILE == PROFILE_NAME:
            for f in run.frames:                                 # run files carry score and cls_prob equal; objects get the BfObj type so that run facts read uniformly
                f.objs = [bf_obj(o, exist=0.0) for o in f.objs]
        return run

    def read_recorder_jsonl(label, path):
        """The probe recorder's bboxes.jsonl: its "score" is existence_probability (0 for this node) and its "cls_prob" the classification probability = the score of this node."""
        run = s.read_recorder_jsonl(label, path)
        if cd.PROFILE == PROFILE_NAME:
            for f in run.frames:
                new = []
                for o in f.objs:
                    n = bf_obj(o, exist=o.score)
                    n.score = float(o.cls_prob)
                    new.append(n)
                f.objs = new
        return run
    cd.obj_from_msg, cd.compare_pair, cd.render_extras, cd.read_run_file, cd.read_recorder_jsonl = obj_from_msg_bevformer, compare_pair, render_extras, read_run_file, read_recorder_jsonl
    return s


def uninstall(s):
    cd.obj_from_msg, cd.compare_pair, cd.render_extras, cd.read_run_file, cd.read_recorder_jsonl = s.obj_from_msg, s.compare_pair, s.render_extras, s.read_run_file, s.read_recorder_jsonl
    if not s.profile_present:
        cd.PROFILES.pop(PROFILE_NAME, None)
    cd.use_profile("centerpoint")


@contextlib.contextmanager
def installed():
    s = install()
    try:
        yield
    finally:
        uninstall(s)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in argv:
        import test_compare_bevformer as t
        return t.main()
    if "--profile" not in argv:
        argv = ["--profile", PROFILE_NAME] + argv
    with installed():
        return cd.main(argv)


if __name__ == "__main__":
    sys.exit(main())
