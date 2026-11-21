#!/usr/bin/env python3
"""yolox_contract_check.py - the wire contract of the YOLOX node's request writer against the YOLOX server: the FIRST client of a freshly started server in the Phase 3b chip window
(yolox_contract_check.sh runs it, then the real node on the bag). Host python3 (numpy and Pillow: NOT -I), stdlib HTTP, nothing is started or stopped.

  python3 scripts/autoware/yolox_contract_check.py [--url http://127.0.0.1:20000] --sample-dir DIR --bag BAG [--n-idle 30] [--first] [--fake] [--out DIR] [--wait S]
  python3 scripts/autoware/yolox_contract_check.py --selftest                        # against the stdlib fake of the package tests and the stock bag, no chip
    --sample-dir   DIR with test_image.jpg and test_image.clip6.reference.json (yolox_contract_check.sh copies them out of the model image)
    --bag          a YOLOX camera bag (the first --n-frames images are used)
    --first        this is the first client of the server: the first POST is timed and reported as THE first request (the cost the node would have paid)
    --fake         the server is a fake (stdlib fake or the StubModel app): the accuracy checks against the stored reference are reported as WARN, not FAIL

CHECKS (C1..C8; every line says PASS / FAIL / WARN and the number behind it)
  C1  GET /health: 200, status ok, model yolox-p150
  C2  GET /info: model, variant clip6, the pinned weights revision, the runtime parameter defaults equal the node's stock values (score 0.35, NMS 0.7, overlay on, 0.3, colour mask off)
  C3  the shipped sample image against the stored reference of the package (test_image.clip6.reference.json): the model card's own gates (recall >= 0.95 and precision >= 0.95 at IoU >= 0.5
      with the same model label, max score error <= 0.05, mask agreement >= 0.99), the timing breakdown of the reply
  C4  the node's own request (score 0.35, NMS 0.7, overlay OFF, colour mask off): the reply has rois / detections / semseg, meta.image_hw and mask_hw as the node checks them, the
      objects equal those of C3 (the overlay only changes the mask) and the mask differs from the overlaid one only inside the ROIs painted by the overlay
  C5  a PandaSet frame as JPEG q95 (what the node sends at 10 Hz) and as .npy (lossless, the accuracy pass): both 200; the JPEG effect ON THE CHIP (recall, precision, score diff, mask agreement
      of the JPEG reply against the .npy reply); the request sizes
  C6  the error contract: 422 (list detail) for an unknown top-level and image field and a malformed body, 400 for two images, bad base64, a 5x1 image and an unknown parameter, 405 for GET /predict
  C7  idle round trips (n >= --n-idle of the sample image and of the first frames of the bag, one keep-alive connection, JPEG q95, the node's params): p50 / p95 / p99 / max of the client
      round trip and of timing_ms.total; this feeds the deadline rule of docs/phase3/yolox-design.md 6.6 (idle p99 <= 80 ms keeps 100 ms)
  C8  the first request after the start (with --first): its time against the 100 ms deadline of the node
Output: --out/contract.json (machine readable; phase3b_report.py reads idle_roundtrip from it) and --out/contract.txt. Exit code 0 when no FAIL.
"""
import argparse
import base64
import http.client
import io
import json
import os
import statistics
import sys
import time
import urllib.parse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NODE_PARAMS = {"score_threshold": 0.35, "nms_threshold": 0.7, "is_roi_overlap_segmentation": False, "is_publish_color_mask": False}
EXPECTED_REVISION = "424d6b9cb94c939ae9ce6a22380e46c13f76b1da"
STOCK_DEFAULTS = {"score_threshold": 0.35, "nms_threshold": 0.7, "is_roi_overlap_segmentation": True, "overlap_roi_score_threshold": 0.3, "is_publish_color_mask": False}


class Report:
    def __init__(self):
        self.rows, self.failed, self.warned = [], 0, 0

    def check(self, status, what, detail=""):
        if status == "FAIL":
            self.failed += 1
        if status == "WARN":
            self.warned += 1
        self.rows.append({"status": status, "check": what, "detail": detail})
        print("%-4s %s%s" % (status, what, ("  [%s]" % detail) if detail else ""), flush=True)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def rstats(v):
    return {"n": len(v), "p50_ms": round(pct(v, .5), 2), "p95_ms": round(pct(v, .95), 2), "p99_ms": round(pct(v, .99), 2), "max_ms": round(max(v), 2), "min_ms": round(min(v), 2), "mean_ms": round(statistics.mean(v), 2)} if v else {"n": 0}


class Client:
    """One keep-alive connection like the node's libcurl client."""

    def __init__(self, url):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.conn = None

    def call(self, method, path, body=None, timeout=60):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        t0 = time.perf_counter()
        try:
            self.conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body is not None else {})
            r = self.conn.getresponse()
            data = r.read()
        except (http.client.HTTPException, OSError):
            self.conn.close()
            self.conn = None
            raise
        ms = (time.perf_counter() - t0) * 1e3
        try:
            j = json.loads(data)
        except ValueError:
            j = None
        return r.status, j, ms, len(data)


def body_of(img_b64, fmt, params=None):
    return json.dumps({"images": [{"camera": "camera0", "data": img_b64, "format": fmt}], "params": NODE_PARAMS if params is None else params}).encode()


def decode_png(b64):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))))


def rois_of(reply):
    return [(r["x_offset"], r["y_offset"], r["width"], r["height"], r["label_id"], r["score"]) for r in reply["rois"]]


def iou(a, b):
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def match(A, B, thr=0.5):
    """The compare_yolox.py rule on model-label ROIs: A in descending score, same label, highest IoU >= thr."""
    used, pairs = set(), []
    for i in sorted(range(len(A)), key=lambda k: -A[k][5]):
        best, bi = 0.0, None
        for j, b in enumerate(B):
            if j in used or b[4] != A[i][4]:
                continue
            v = iou(A[i], b)
            if v >= thr and v > best:
                best, bi = v, j
        if bi is not None:
            used.add(bi)
            pairs.append((i, bi))
    return pairs


def agreement(ra, rb):
    A, B = rois_of(ra), rois_of(rb)
    pairs = match(A, B)
    sd = [abs(A[i][5] - B[j][5]) for i, j in pairs]
    ma, mb = decode_png(ra["semseg"]["data"]), decode_png(rb["semseg"]["data"])
    return {"n_a": len(A), "n_b": len(B), "recall": len(pairs) / len(A) if A else 1.0, "precision": len(pairs) / len(B) if B else 1.0, "score_max": max(sd) if sd else 0.0,
            "score_p95": pct(sd, .95) if sd else 0.0, "mask": float((ma == mb).mean()) if ma.shape == mb.shape else 0.0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--sample-dir")
    ap.add_argument("--bag")
    ap.add_argument("--n-idle", type=int, default=30)
    ap.add_argument("--n-frames", type=int, default=80)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--wait", type=float, default=0.0, help="wait up to S seconds for /health to answer before the first check")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.sample_dir or not a.bag:
        ap.error("--sample-dir and --bag are required (or --selftest)")
    return run(a)


def run(a):
    sys.path.insert(0, HERE)
    import ref_yolox_cpu as rc
    from PIL import Image
    rep = Report()
    cl = Client(a.url)
    out = {"url": a.url, "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "fake_server": a.fake}
    sample_jpg = open(os.path.join(a.sample_dir, "test_image.jpg"), "rb").read()
    reference = json.load(open(os.path.join(a.sample_dir, "test_image.clip6.reference.json")))
    frames = []
    for k, (stamp, fid, h, w, enc, step, data) in enumerate(rc.read_bag_images(a.bag)):
        img = np.frombuffer(data, np.uint8).reshape(h, w, 3)
        frames.append(np.ascontiguousarray(img[:, :, ::-1] if enc == "bgr8" else img))
        if k + 1 >= a.n_frames:
            break
    soft = "WARN" if a.fake else "FAIL"

    def jpeg_b64(rgb, q=95):
        b = io.BytesIO()
        Image.fromarray(rgb).save(b, "JPEG", quality=q)
        return base64.b64encode(b.getvalue()).decode(), len(b.getvalue())

    def npy_b64(rgb):
        b = io.BytesIO()
        np.save(b, rgb, allow_pickle=False)
        return base64.b64encode(b.getvalue()).decode()

    # ---- C1, C2 -------------------------------------------------------------------------------------------------------------------------
    t_end = time.time() + a.wait
    while True:
        try:
            st, h, _ms, _n = cl.call("GET", "/health", timeout=5)
            if st == 200 and h and h.get("status") == "ok":
                break
        except (http.client.HTTPException, OSError):
            st, h = None, None
        if time.time() >= t_end:
            break
        time.sleep(1.0)
    rep.check("PASS" if st == 200 and h and h.get("status") == "ok" and h.get("model") == "yolox-p150" else "FAIL", "C1 GET /health: 200, status ok, model yolox-p150", json.dumps(h)[:160] if h else str(st))
    out["health"] = h
    if rep.failed:
        return finish(a, rep, out)
    # C8 needs the very first POST to be timed: do it right now when this is the first client
    first_ms = None
    if a.first:
        b64, _n = jpeg_b64(frames[0])
        st, rj, first_ms, _n = cl.call("POST", "/predict", body_of(b64, "jpeg"))
        out["first_request"] = {"status": st, "ms": round(first_ms, 1), "timing_ms": (rj or {}).get("timing_ms")}
        rep.check("PASS" if st == 200 else "FAIL", "C8 the first request after the start: %.1f ms (HTTP %s; the node's deadline is 100 ms)" % (first_ms, st), json.dumps((rj or {}).get("timing_ms"))[:200])
    st, info, _ms, _n = cl.call("GET", "/info")
    out["info_keys"] = sorted(info) if info else None
    ok = st == 200 and info and info.get("model") == "yolox-p150" and info.get("variant") == "clip6"
    rep.check("PASS" if ok else soft, "C2 GET /info: model yolox-p150, variant clip6", json.dumps({k: info.get(k) for k in ("model", "variant", "status")}) if info else str(st))
    rev = json.dumps((info or {}).get("weights", {}))
    rep.check("PASS" if EXPECTED_REVISION[:8] in rev else soft, "C2 the pinned weights revision %s" % EXPECTED_REVISION[:8], rev[:160])
    rp = (info or {}).get("runtime_params") or {}
    defaults_ok = all(rp.get(k) == v for k, v in STOCK_DEFAULTS.items()) if isinstance(rp, dict) and rp else None
    rep.check("PASS" if defaults_ok else ("WARN" if defaults_ok is None else soft), "C2 runtime parameter defaults equal the node's stock values", json.dumps(rp)[:200])
    # ---- C3: the shipped sample against the stored reference ----------------------------------------------------------------------------------------
    b64s = base64.b64encode(sample_jpg).decode()
    st, r3, ms3, n3 = cl.call("POST", "/predict", body_of(b64s, "jpeg", params={}))
    rep.check("PASS" if st == 200 else "FAIL", "C3 POST /predict of the shipped sample image (original JPEG bytes, default params): 200", "%.1f ms, %d reply bytes" % (ms3, n3))
    if st == 200:
        out["sample_timing_ms"] = r3.get("timing_ms")
        ref_reply = reference
        ag = agreement(ref_reply, r3)
        gates = ag["recall"] >= 0.95 and ag["precision"] >= 0.95 and ag["score_max"] <= 0.05 and ag["mask"] >= 0.99
        rep.check("PASS" if gates else soft, "C3 against the stored reference (the card's gates: recall, precision >= 0.95, max score error <= 0.05, mask >= 0.99)",
                  "recall %.4f precision %.4f score max %.4f mask %.5f (%d reference, %d served ROIs)" % (ag["recall"], ag["precision"], ag["score_max"], ag["mask"], ag["n_a"], ag["n_b"]))
        out["sample_vs_reference"] = ag
        rep.check("PASS" if all(k in r3 for k in ("model", "frame_id", "meta", "timing_ms", "num_detections", "detections", "semseg", "rois")) else "FAIL", "C3 reply fields model, frame_id, meta, timing_ms, num_detections, detections, semseg, rois", ",".join(sorted(r3)))
        rep.check("PASS" if r3["meta"].get("image_hw") and r3["meta"].get("mask_hw") and r3["semseg"].get("format") == "png" else "FAIL", "C3 meta.image_hw, meta.mask_hw and semseg.format png", json.dumps({k: r3["meta"].get(k) for k in ("image_hw", "mask_hw", "scale", "variant")}))
    # ---- C4: the node's request ----------------------------------------------------------------------------------------------------------------------
    st, r4, ms4, _n = cl.call("POST", "/predict", body_of(b64s, "jpeg"))
    ok4 = st == 200 and r3 is not None
    rep.check("PASS" if ok4 else "FAIL", "C4 the node's params (overlay off, colour mask off): 200", "%.1f ms" % ms4)
    if ok4:
        same_objs = rois_of(r4) == rois_of(r3)
        rep.check("PASS" if same_objs else soft, "C4 the overlay changes only the mask: the ROI lists with overlay off and on are equal", "%d / %d ROIs" % (len(r4["rois"]), len(r3["rois"])))
        m_off, m_on = decode_png(r4["semseg"]["data"]), decode_png(r3["semseg"]["data"])
        outside = np.ones(m_on.shape, bool)
        sy, sx = m_on.shape[0] / r4["meta"]["image_hw"][0], m_on.shape[1] / r4["meta"]["image_hw"][1]
        for (x, y, w, h, _lab, _sc) in rois_of(r4):
            outside[int(y * sy):int(y * sy) + int(h * sy), int(x * sx):int(x * sx) + int(w * sx)] = False
        rep.check("PASS" if (m_off[outside] == m_on[outside]).all() else soft, "C4 the masks with overlay off and on are equal outside the ROIs", "%d of %d pixels differ in total" % (int((m_off != m_on).sum()), m_on.size))
    # ---- C5: JPEG versus .npy of a PandaSet frame ---------------------------------------------------------------------------------------------------
    fj, nj = jpeg_b64(frames[len(frames) // 2])
    fn = npy_b64(frames[len(frames) // 2])
    st1, rj, msj, _n = cl.call("POST", "/predict", body_of(fj, "jpeg"))
    st2, rn, msn, _n = cl.call("POST", "/predict", body_of(fn, "npy"))
    rep.check("PASS" if st1 == 200 and st2 == 200 else "FAIL", "C5 a PandaSet frame as JPEG q95 and as .npy: both 200", "jpeg %.1f ms (%d B), npy %.1f ms (%d B)" % (msj, nj, msn, len(fn) * 3 // 4))
    if st1 == 200 and st2 == 200:
        ag = agreement(rn, rj)
        out["jpeg_vs_npy_on_this_server"] = dict(ag, jpeg_ms=round(msj, 1), npy_ms=round(msn, 1), jpeg_bytes=nj)
        rep.check("PASS", "C5 the JPEG effect on this server (reported): JPEG q95 reply against the .npy reply of the same frame",
                  "recall %.3f precision %.3f score p95 %.4f mask %.4f; %d vs %d ROIs" % (ag["recall"], ag["precision"], ag["score_p95"], ag["mask"], ag["n_a"], ag["n_b"]))
    # ---- C6: the error contract -------------------------------------------------------------------------------------------------------------------
    img2 = jpeg_b64(frames[0])[0]
    tiny = io.BytesIO()
    Image.fromarray(np.zeros((1, 5, 3), np.uint8)).save(tiny, "PNG")

    def neg(name, body, want, detail_list=None):
        st, j, _ms, _n = cl.call("POST", "/predict", body if isinstance(body, bytes) else json.dumps(body).encode())
        d = (j or {}).get("detail")
        ok = st == want and (detail_list is None or isinstance(d, list) == detail_list)
        rep.check("PASS" if ok else soft, "C6 %s -> HTTP %d%s" % (name, want, " with a list detail" if detail_list else ""), "got %s: %s" % (st, json.dumps(d)[:140]))
    neg("an unknown top-level field", {"images": [{"camera": "c", "data": img2}], "bogus": 1}, 422, True)
    neg("an unknown image field", {"images": [{"camera": "c", "data": img2, "bogus": 1}]}, 422, True)
    neg("a malformed JSON body", b"{not json", 422, True)
    neg("two images", {"images": [{"camera": "a", "data": img2}, {"camera": "b", "data": img2}]}, 400, False)
    neg("bad base64", {"images": [{"camera": "c", "data": "@@@"}]}, 400, False)
    neg("a 5x1 pixel image", {"images": [{"camera": "c", "data": base64.b64encode(tiny.getvalue()).decode()}]}, 400, False)
    neg("an unknown parameter", {"images": [{"camera": "c", "data": img2}], "params": {"nope": 1}}, 400, False)
    st, _j, _ms, _n = cl.call("GET", "/predict")
    rep.check("PASS" if st == 405 else soft, "C6 GET /predict -> HTTP 405", str(st))
    # ---- C7: idle round trips -------------------------------------------------------------------------------------------------------------------------
    rtt, tot, nbytes = [], [], []
    seq = [("sample", b64s, "jpeg")] * a.n_idle + [("frame", jpeg_b64(f)[0], "jpeg") for f in frames]
    for _name, b64, fmt in seq:
        st, rj, ms, _n = cl.call("POST", "/predict", body_of(b64, fmt))
        if st != 200:
            rep.check("FAIL", "C7 idle request answered 200", str(st))
            break
        rtt.append(ms)
        tot.append((rj.get("timing_ms") or {}).get("total", float("nan")))
        nbytes.append(len(b64))
    idle = rstats(rtt)
    idle["server_total_ms"] = rstats([t for t in tot if t == t])
    out["idle_roundtrip"] = idle
    rep.check("PASS" if idle["n"] >= a.n_idle else "FAIL", "C7 idle round trips (%d of the sample image, then %d frames, one connection, JPEG q95)" % (a.n_idle, len(frames)),
              "round trip p50 %.1f p95 %.1f p99 %.1f max %.1f ms; server total p50 %s ms" % (idle["p50_ms"], idle["p95_ms"], idle["p99_ms"], idle["max_ms"], idle["server_total_ms"].get("p50_ms")))
    rep.check("PASS" if idle["p99_ms"] <= 80.0 else "WARN", "C7 the deadline rule input: idle p99 <= 80 ms keeps tt.request_timeout_ms at 100 (otherwise 150)", "p99 %.1f ms" % idle["p99_ms"])
    return finish(a, rep, out)


def finish(a, rep, out):
    out["checks"] = rep.rows
    out["failed"], out["warned"] = rep.failed, rep.warned
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(out, open(os.path.join(a.out, "contract.json"), "w"), indent=1)
        open(os.path.join(a.out, "contract.txt"), "w").write("\n".join("%-4s %s%s" % (r["status"], r["check"], ("  [%s]" % r["detail"]) if r["detail"] else "") for r in rep.rows) + "\n")
    print("%d FAIL, %d WARN of %d checks" % (rep.failed, rep.warned, len(rep.rows)))
    return 0 if not rep.failed else 1


def selftest():
    """Against the stdlib fake of the package tests (the fake is not the real server: the accuracy gates against the stored reference are WARN) and the stock bag."""
    import subprocess
    import tempfile
    home = os.environ.get("TTAW_HOME") or os.path.expanduser("~/ttaw-phase0")
    fake = os.path.join(home, "aw_ws_tt/src/universe/autoware_universe/perception/autoware_tensorrt_yolox/test/fake_yolox_server.py")
    bag = os.path.join(home, "data/bags/pandaset_019_yolox_front")
    if not (os.path.isfile(fake) and os.path.isdir(bag)):
        print("selftest needs the staging worktree (patch 0003 applied) and the stock bag: %s, %s" % (fake, bag))
        return 2
    tmp = tempfile.mkdtemp(prefix="yolox_contract_selftest_")
    # a sample dir: a real JPEG (the bag's first frame) and a reference made of the fake's own reply shape is not available here: use the fake's reply as the "stored reference"
    from PIL import Image
    sys.path.insert(0, HERE)
    import ref_yolox_cpu as rc
    stamp, fid, h, w, enc, step, data = next(rc.read_bag_images(bag))
    Image.fromarray(np.frombuffer(data, np.uint8).reshape(h, w, 3)[:, :, ::-1]).save(os.path.join(tmp, "test_image.jpg"), "JPEG", quality=95)
    pf = os.path.join(tmp, "port.json")
    p = subprocess.Popen([sys.executable, "-I", "-B", fake, "--port", "0", "--portfile", pf, "--service-ms", "5"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if os.path.isfile(pf):
                break
            time.sleep(0.1)
        port = json.load(open(pf))["port"]
        c = Client("http://127.0.0.1:%d" % port)
        b64 = base64.b64encode(open(os.path.join(tmp, "test_image.jpg"), "rb").read()).decode()
        st, ref, _m, _n = c.call("POST", "/predict", body_of(b64, "jpeg", params={}))
        json.dump(ref, open(os.path.join(tmp, "test_image.clip6.reference.json"), "w"))
        argv = ["--url", "http://127.0.0.1:%d" % port, "--sample-dir", tmp, "--bag", bag, "--n-idle", "10", "--n-frames", "12", "--first", "--fake", "--out", os.path.join(tmp, "out")]
        rc_ = main(argv)
        res = json.load(open(os.path.join(tmp, "out", "contract.json")))
        ok = rc_ == 0 and res["failed"] == 0 and res["idle_roundtrip"]["n"] == 22 and res["first_request"]["status"] == 200
        print(("PASS" if ok else "FAIL") + " selftest against the stdlib fake: %d checks, %d FAIL, %d WARN, idle round trips n=%d, first request %.1f ms" % (len(res["checks"]), res["failed"], res["warned"], res["idle_roundtrip"]["n"], res["first_request"]["ms"]))
        # a server that is down is a FAIL, not a crash
        rc2 = main(["--url", "http://127.0.0.1:1", "--sample-dir", tmp, "--bag", bag, "--fake", "--out", os.path.join(tmp, "out2")])
        print(("PASS" if rc2 == 1 else "FAIL") + " a server that is not there gives exit code 1 and a FAIL line, not an exception")
        return 0 if ok and rc2 == 1 else 1
    finally:
        p.terminate()


if __name__ == "__main__":
    sys.exit(main())
