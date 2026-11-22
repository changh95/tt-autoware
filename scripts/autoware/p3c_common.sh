#!/usr/bin/env bash
# p3c_common.sh - helpers shared by the Phase 3c (BEVDet) scripts: replay_bevdet.sh, bevdet_trt_prep.sh (source it, do not run it).
# Source sim_common.sh and p3_common.sh FIRST (SIM_NAME, SIM_WS, SIM_RUN_DIR, SIM_RUN_CDIR, SIM_GPU, sim_exec, p3_scripts_provenance). Nothing here starts or
# stops a container.
# shellcheck shell=bash

P3C_MODEL="bevdet-p150"
P3C_DEFAULT_URL="http://tt-model-bevdet-p150-default:20000"
P3C_MODEL_DIR_REL="ml_models/tensorrt_bevdet"                   # below $AUTOWARE_DATA
P3C_ENGINE_BASE="bevdet_one_lt_d.engine"                         # the node appends _<precision>.engine (docs/phase3/bevdet-baseline.md 3)
P3C_NODE_PKG="autoware_tensorrt_bevdet"
P3C_IN_PREFIX="/nuscenes"                                        # the stock launch's input topics: /nuscenes/<CAM>/image and .../camera_info
P3C_OUT_TOPIC="/bboxes"                                          # the stock launch's output (DetectedObjects)
P3C_JIT_CACHE="${TTAW_HOME:-/nonexistent}/cache/nv_compute_cache"   # persistent CUDA JIT cache (bevdet_vendor carries only sm_52 PTX: 2 s first frame when cold)

# p3c_engine_path PRECISION   host path of the engine file the node loads for that precision
p3c_engine_path() { echo "$AUTOWARE_DATA/$P3C_MODEL_DIR_REL/$P3C_ENGINE_BASE"_"$1".engine; }

# p3c_tt_health URL   GET /health and /info of the TT server FROM INSIDE the container (the server name resolves on the docker network ttaw only there).
#   Writes $SIM_RUN_DIR/tt_health.txt and tt_info.json. Returns 0 only when /health says status ok and model bevdet-p150. READ-ONLY: two GET requests.
p3c_tt_health() {
  sim_exec python3 -c 'import json, sys, urllib.request
base = sys.argv[1].rstrip("/"); out = sys.argv[2]
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ok = True
try:
    h = json.loads(op.open(base + "/health", timeout=5).read().decode())
    print("GET /health -> %s" % json.dumps(h)[:300])
    ok = ok and h.get("status") == "ok" and h.get("model") == "bevdet-p150"
    i = json.loads(op.open(base + "/info", timeout=5).read().decode())
    print("GET /info -> model %r, variant %r, keys %s" % (i.get("model"), i.get("variant"), sorted(i)[:12]))
    ok = ok and i.get("model") == "bevdet-p150"
    json.dump(i, open(out + "/tt_info.json", "w"), indent=1)
except Exception as exc:
    print("%s: %s" % (type(exc).__name__, exc)); ok = False
sys.exit(0 if ok else 1)' "$1" "$SIM_RUN_CDIR" </dev/null >"$SIM_RUN_DIR/tt_health.txt" 2>&1
}

# p3c_bevdet_provenance PRECISION BAG   the BEVDet block of provenance.txt (to stdout): which image, which node and vendor binaries, which engine and weights, which bag
p3c_bevdet_provenance() {
  local prec="$1" bag="$2" img
  img="$(docker inspect -f '{{.Config.Image}}' "$SIM_NAME" 2>/dev/null)"
  echo "image: $img"
  echo "  image id: $(docker inspect -f '{{.Image}}' "$SIM_NAME" 2>/dev/null)"
  echo "  repo digests: $(docker image inspect "$img" -f '{{json .RepoDigests}}' 2>/dev/null)"
  echo "autoware_tensorrt_bevdet in the workspace (a patched worktree is the TT variant; read-only git, no index lock):"
  local d="$SIM_WS/src/universe/autoware_universe/perception/autoware_tensorrt_bevdet" gl
  if [ -d "$d" ] && git -C "$d" rev-parse --show-toplevel >/dev/null 2>&1; then
    gl="$(git -C "$d" rev-parse --show-toplevel)"
    echo "  universe HEAD: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" rev-parse HEAD 2>&1)"
    echo "  files changed or new below perception/autoware_tensorrt_bevdet: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" status --porcelain -- perception/autoware_tensorrt_bevdet 2>/dev/null | wc -l)"
    echo "  sha256 of 'git diff HEAD' for the package: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" diff HEAD -- perception/autoware_tensorrt_bevdet 2>/dev/null | sha256sum | cut -d' ' -f1)"
  else echo "  (no git checkout of the package under $SIM_WS/src: the prebuilt package of the image runs)"; fi
  [ ! -f "$SIM_WS/overlay_patch.sha256" ] || { echo "  overlay_patch_sha256:"; sed 's/^/    /' "$SIM_WS/overlay_patch.sha256"; }
  echo "installed packages and libraries (what actually runs; md5 and sha256):"
  sim_exec bash -c 'p="$(ros2 pkg prefix autoware_tensorrt_bevdet 2>&1 | tail -1)"; echo "  node package prefix: $p"
    for f in "$p"/lib/autoware_tensorrt_bevdet/autoware_tensorrt_bevdet_node "$p"/lib/libautoware_tensorrt_bevdet*.so /opt/autoware/bevdet_vendor/lib/libbevdet_vendor.so; do
      [ -f "$f" ] && echo "  $(md5sum "$f" | cut -d" " -f1)  $(sha256sum "$f" | cut -d" " -f1)  $f"
    done
    echo "  vendor library prefix: /opt/autoware/bevdet_vendor ($(ls /opt/autoware/bevdet_vendor/share 2>/dev/null | paste -sd" " -))"
    echo "  TensorRT: $(dpkg -l 2>/dev/null | grep -E "^.. +libnvinfer10 " | awk "{print \$3}" | head -1)   CUDA runtime lib: $(ls /usr/local/cuda/lib64/libcudart.so.* 2>/dev/null | head -1)"' </dev/null 2>&1
  echo "weights and engine (host paths):"
  local onnx="$AUTOWARE_DATA/$P3C_MODEL_DIR_REL/bevdet_one_lt_d.onnx" eng; eng="$(p3c_engine_path "$prec")"
  echo "  onnx: $(stat -c '%s B' "$onnx" 2>&1)  sha256 $(sha256sum "$onnx" 2>&1 | cut -d' ' -f1)   $onnx"
  echo "  engine ($prec): $(stat -c '%s B, mtime %y' "$eng" 2>&1)  md5 $(md5sum "$eng" 2>&1 | cut -d' ' -f1)   $eng"
  echo "  the engine file is NOT bit-reproducible between builds (three fp16 builds: three sizes), so its md5 identifies the baseline; do not rebuild it between runs that are to be compared"
  echo "input bag: $bag"
  echo "  bag sha256 (db3, metadata, conversion manifest):"
  (cd "$bag" && sha256sum ./*.db3 metadata.yaml conversion_manifest.json 2>&1 | sed 's/^/    /')
  echo "  bag manifest summary: $(python3 -I - "$bag/conversion_manifest.json" 2>&1 <<'PY' | head -3
import json, sys
m = json.load(open(sys.argv[1]))
keys = [k for k in ("sequence", "frames", "bevdet", "options") if k in m]
print({k: m[k] for k in keys} or sorted(m)[:12])
PY
)"
  echo "persistent CUDA JIT cache dir (host): $P3C_JIT_CACHE ($(du -sh "$P3C_JIT_CACHE" 2>/dev/null | cut -f1) now)"
}
