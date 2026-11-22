#!/usr/bin/env bash
# p3d_common.sh - helpers shared by the Phase 3d (BEVFormer) scripts: replay_bevformer.sh, bevformer_trt_prep.sh (source it, do not run it). New file, the BEVFormer twin of p3c_common.sh
# (which is pinned for the BEVDet measurement session and is not touched).
# Source sim_common.sh and p3_common.sh FIRST (SIM_NAME, SIM_WS, SIM_RUN_DIR, SIM_RUN_CDIR, SIM_GPU, sim_exec, p3_scripts_provenance). Nothing here starts or stops a container.
# shellcheck shell=bash

P3D_MODEL="bevformer-p150"
P3D_DEFAULT_URL="http://tt-model-bevformer-p150-default:20000"        # DRAFT: the container name of the TT server of the BEVFormer track (docs/phase3/bevformer-design.md)
P3D_MODEL_DIR_REL="ml_models/tensorrt_bevformer"                         # below $AUTOWARE_DATA; the stock launch's data_path
P3D_ONNX_NAME="bevformer_small.onnx"
P3D_NODE_PKG="autoware_tensorrt_bevformer"
P3D_NODE_NAME="/tensorrt_bevformer"
P3D_IN_PREFIX="/nuscenes"                                                # the stock launch's inputs: /nuscenes/<CAM>/image, .../camera_info, /nuscenes/can_bus
P3D_OUT_TOPIC="/tensorrt_bevformer/output_boxes"                         # the stock launch's output (DetectedObjects, frame LIDAR_TOP, score in classification[0].probability)
P3D_TRT_READY_RE='BEVFormer Node Initialization Complete'                     # node log line: engine loaded, subscriptions to camera_info created (the images follow after camera_info and TF)
P3D_TT_READY_RE='bevformer tt: ready'                                    # DRAFT (design 8.2): the warm-up request of the tt backend is answered

# p3d_engine_path PRECISION   host path of the engine file the node loads for that precision (the node inserts _fp32 before the last '.' of engine_file)
p3d_engine_path() {
  case "$1" in
    fp16) echo "$AUTOWARE_DATA/$P3D_MODEL_DIR_REL/bevformer_small.engine" ;;
    fp32) echo "$AUTOWARE_DATA/$P3D_MODEL_DIR_REL/bevformer_small_fp32.engine" ;;
  esac
}

# p3d_tt_health URL   GET /health and /info of the TT server FROM INSIDE the container. Writes $SIM_RUN_DIR/tt_health.txt and tt_info.json. Returns 0 only when /health says
#   status ok and model bevformer-p150. READ-ONLY: two GET requests.
p3d_tt_health() {
  sim_exec python3 -c 'import json, sys, urllib.request
base = sys.argv[1].rstrip("/"); out = sys.argv[2]
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ok = True
try:
    h = json.loads(op.open(base + "/health", timeout=5).read().decode())
    print("GET /health -> %s" % json.dumps(h)[:300])
    ok = ok and h.get("status") == "ok" and h.get("model") == "bevformer-p150"
    i = json.loads(op.open(base + "/info", timeout=5).read().decode())
    print("GET /info -> model %r, variant %r, keys %s" % (i.get("model"), i.get("variant"), sorted(i)[:12]))
    ok = ok and i.get("model") == "bevformer-p150"
    json.dump(i, open(out + "/tt_info.json", "w"), indent=1)
except Exception as exc:
    print("%s: %s" % (type(exc).__name__, exc)); ok = False
sys.exit(0 if ok else 1)' "$1" "$SIM_RUN_CDIR" </dev/null >"$SIM_RUN_DIR/tt_health.txt" 2>&1
}

# p3d_bevformer_provenance PRECISION BAG   the BEVFormer block of provenance.txt (to stdout): image, node package and plugin library, TensorRT, ONNX (a RECONSTRUCTION) and engine, bag
p3d_bevformer_provenance() {
  local prec="$1" bag="$2" img
  img="$(docker inspect -f '{{.Config.Image}}' "$SIM_NAME" 2>/dev/null)"
  echo "image: $img"
  echo "  image id: $(docker inspect -f '{{.Image}}' "$SIM_NAME" 2>/dev/null)"
  echo "  repo digests: $(docker image inspect "$img" -f '{{json .RepoDigests}}' 2>/dev/null)"
  echo "autoware_tensorrt_bevformer in the workspace (a patched worktree is the TT variant; read-only git, no index lock):"
  local d="$SIM_WS/src/universe/autoware_universe/perception/autoware_tensorrt_bevformer" gl
  if [ -d "$d" ] && git -C "$d" rev-parse --show-toplevel >/dev/null 2>&1; then
    gl="$(git -C "$d" rev-parse --show-toplevel)"
    echo "  universe HEAD: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" rev-parse HEAD 2>&1)"
    echo "  files changed or new below perception/autoware_tensorrt_bevformer: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" status --porcelain -- perception/autoware_tensorrt_bevformer 2>/dev/null | wc -l)"
    echo "  sha256 of 'git diff HEAD' for the package: $(GIT_OPTIONAL_LOCKS=0 git -C "$gl" diff HEAD -- perception/autoware_tensorrt_bevformer 2>/dev/null | sha256sum | cut -d' ' -f1)"
  else echo "  (no git checkout of the package under $SIM_WS/src: the prebuilt package of the image runs, or the workspace is a private install)"; fi
  [ ! -f "$SIM_WS/overlay_patch.sha256" ] || { echo "  overlay_patch_sha256:"; sed 's/^/    /' "$SIM_WS/overlay_patch.sha256"; }
  echo "installed packages and libraries (what actually runs; md5 and sha256):"
  sim_exec bash -c 'p="$(ros2 pkg prefix autoware_tensorrt_bevformer 2>&1 | tail -1)"; echo "  node package prefix: $p"
    for f in "$p"/lib/autoware_tensorrt_bevformer/autoware_tensorrt_bevformer_node "$p"/lib/libautoware_tensorrt_bevformer*.so "$p"/lib/libtensorrt_ops.so; do
      [ -f "$f" ] && echo "  $(md5sum "$f" | cut -d" " -f1)  $(sha256sum "$f" | cut -d" " -f1)  $f"
    done
    echo "  TensorRT: $(dpkg -l 2>/dev/null | grep -E "^.. +libnvinfer10 " | awk "{print \$3}" | head -1)   CUDA runtime lib: $(ls /usr/local/cuda/lib64/libcudart.so.* 2>/dev/null | head -1)"' </dev/null 2>&1
  echo "weights and engine (host paths):"
  local onnx="$AUTOWARE_DATA/$P3D_MODEL_DIR_REL/$P3D_ONNX_NAME" eng; eng="$(p3d_engine_path "$prec")"
  echo "  onnx: $(stat -c '%s B' "$onnx" 2>&1)  sha256 $(sha256sum "$onnx" 2>&1 | cut -d' ' -f1)   $onnx"
  echo "  THE ONNX IS A RECONSTRUCTION of Autoware's bevformer_small.onnx (bevformer_export_onnx.sh: official checkpoint, DerryHub exporter 303d314, CPU export), not Autoware's file"
  [ ! -f "$onnx.PROVENANCE.txt" ] || sed 's/^/    /' "$onnx.PROVENANCE.txt"
  echo "  engine ($prec): $(stat -c '%s B, mtime %y' "$eng" 2>&1)  md5 $(md5sum "$eng" 2>&1 | cut -d' ' -f1)   $eng"
  echo "  engine files are not bit-reproducible between builds, so the md5 identifies the baseline: do not rebuild an engine between runs that are to be compared"
  echo "input bag: $bag"
  echo "  bag sha256 (db3, metadata, conversion manifest):"
  (cd "$bag" && sha256sum ./*.db3 metadata.yaml conversion_manifest.json 2>&1 | sed 's/^/    /')
  echo "  bag manifest summary: $(python3 -I - "$bag/conversion_manifest.json" 2>&1 <<'PY' | head -3
import json, sys
m = json.load(open(sys.argv[1]))
keys = [k for k in ("sequence", "camera_key_frames", "bevformer", "options") if k in m]
print({k: m[k] for k in keys} or sorted(m)[:12])
PY
)"
}
