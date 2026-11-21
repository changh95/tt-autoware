#!/usr/bin/env bash
# p3b_common.sh - helpers shared by the Phase 3b (YOLOX) scripts: replay_yolox.sh, phase3b_matrix.sh, yolox_node_plumbing.sh (source it, do not run it).
# Source sim_common.sh and p3_common.sh FIRST (SIM_NAME, SIM_WS, SIM_RUN_DIR, SIM_RUN_CDIR, SIM_GPU, sim_exec, p3_gpu_sampler_start/stop). Nothing here starts or
# stops a container.
# shellcheck shell=bash

P3B_MODEL="yolox-p150"
P3B_DEFAULT_URL="http://tt-model-yolox-p150-clip6:20000"

# p3b_tt_health URL   GET /health and /info of the TT server FROM INSIDE the container (the server name resolves on the docker network ttaw only there).
#   Writes $SIM_RUN_DIR/tt_health.txt and tt_info.json. Returns 0 only when /health says status ok and model yolox-p150 and /info names the model and, when it
#   has one, the variant clip6 (the single serve profile of the package).
p3b_tt_health() {
  sim_exec python3 -c 'import json, sys, urllib.request
base = sys.argv[1].rstrip("/"); out = sys.argv[2]
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ok = True
try:
    h = json.loads(op.open(base + "/health", timeout=5).read().decode())
    print("GET /health -> %s" % json.dumps(h)[:300])
    ok = ok and h.get("status") == "ok" and h.get("model") == "yolox-p150"
    i = json.loads(op.open(base + "/info", timeout=5).read().decode())
    print("GET /info -> model %r, variant %r, keys %s" % (i.get("model"), i.get("variant"), sorted(i)[:12]))
    ok = ok and i.get("model") == "yolox-p150" and i.get("variant") in (None, "clip6")
    json.dump(i, open(out + "/tt_info.json", "w"), indent=1)
except Exception as exc:
    print("%s: %s" % (type(exc).__name__, exc)); ok = False
sys.exit(0 if ok else 1)' "$1" "$SIM_RUN_CDIR" </dev/null >"$SIM_RUN_DIR/tt_health.txt" 2>&1
}

# p3b_yolox_provenance   the YOLOX block of provenance.txt (to stdout): which package state and which binaries actually run
p3b_yolox_provenance() {
  echo "autoware_tensorrt_yolox in the workspace (a patched worktree is the TT variant; read-only git, no index lock):"
  local d="$SIM_WS/src/universe/autoware_universe/perception/autoware_tensorrt_yolox" gl
  if [ -d "$d" ] && git -C "$d" rev-parse --show-toplevel >/dev/null 2>&1; then
    gl="$(git -C "$d" rev-parse --show-toplevel)"
    echo "  universe HEAD: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" rev-parse HEAD 2>&1)"
    echo "  files changed or new below perception/autoware_tensorrt_yolox: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" status --porcelain -- perception/autoware_tensorrt_yolox 2>/dev/null | wc -l)"
    echo "  sha256 of 'git diff HEAD' for the package: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" diff HEAD -- perception/autoware_tensorrt_yolox 2>/dev/null | sha256sum | cut -d' ' -f1)"
  else echo "  (no git checkout of the package under $SIM_WS/src: the prebuilt package of the image runs)"; fi
  [ ! -f "$SIM_WS/overlay_patch.sha256" ] || { echo "  overlay_patch_sha256:"; sed 's/^/    /' "$SIM_WS/overlay_patch.sha256"; }
  echo "  installed package prefix and library sha256 (what actually runs):"
  sim_exec bash -c 'p="$(ros2 pkg prefix autoware_tensorrt_yolox 2>&1 | tail -1)"; echo "    prefix: $p"; cd "$p" 2>/dev/null && sha256sum lib/libautoware_tensorrt_yolox*.so lib/autoware_tensorrt_yolox/* 2>/dev/null | sed "s/^/    /"' </dev/null 2>&1
}

# p3b_tt_warm URL N   send N warm-up requests (the first frame of the input bag as JPEG q95 with the node's params, exactly what the node would send) FROM INSIDE the container,
#   BEFORE the node exists: the first request of a fresh server is slow (lazy imports, first decode; on the chip also the first trace use) and a 100 ms deadline would lose
#   the first frames to the client's drain guard (seen with the stub server: 7 of 80 frames). Writes $SIM_RUN_DIR/warmup.txt with the time of every request. Returns 0 when all N answered 200.
p3b_tt_warm() {
  sim_exec python3 -c 'import base64, json, sys, time, urllib.request
sys.path.insert(0, "/ttaw_scripts")
import cv2, numpy as np
import ref_yolox_cpu as r
url, n, out = sys.argv[1].rstrip("/"), int(sys.argv[2]), sys.argv[3]
stamp, fid, h, w, enc, step, data = next(r.read_bag_images("/ttaw_in"))
img = np.frombuffer(data, np.uint8).reshape(h, w, 3)
ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
body = json.dumps({"images": [{"camera": "camera0", "data": base64.b64encode(jpg.tobytes()).decode(), "format": "jpeg"}], "params": {"score_threshold": 0.35, "nms_threshold": 0.7, "is_roi_overlap_segmentation": False, "is_publish_color_mask": False}}).encode()
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
good = 0
lines = ["warmup requests: %d (first frame of the input bag, JPEG q95, %d bytes)" % (n, len(body))]
for i in range(n):
    t0 = time.perf_counter()
    try:
        rq = urllib.request.Request(url + "/predict", data=body, headers={"Content-Type": "application/json"})
        rep = json.loads(op.open(rq, timeout=60).read().decode())
        ms = (time.perf_counter() - t0) * 1e3
        good += 1
        lines.append("  request %d: %.1f ms, server total %s ms, %d detections" % (i + 1, ms, (rep.get("timing_ms") or {}).get("total"), rep.get("num_detections", -1)))
    except Exception as exc:
        lines.append("  request %d: %s: %s" % (i + 1, type(exc).__name__, exc))
open(out + "/warmup.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if good == n else 1)' "$1" "$2" "$SIM_RUN_CDIR" </dev/null >"$SIM_RUN_DIR/warmup.stdout" 2>&1
}
