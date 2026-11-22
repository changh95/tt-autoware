#!/usr/bin/env bash
# bevformer_export_onnx.sh - make the ONNX file that the STOCK autoware_tensorrt_bevformer node loads, from the official checkpoint, in one script (tt-autoware, Phase 3d, "Route A").
#
# WHY. Autoware's own bevformer_small.onnx cannot be downloaded (dead SharePoint link, docs/phase3/bevformer-baseline-recon.md). This script RECONSTRUCTS it: the official
# checkpoint bevformer_small_epoch_24.pth (sha256 pinned) exported by DerryHub/BEVFormer_tensorrt at commit 303d314 (config bevformer_small_trt_p, the plugin variant whose
# custom ops the node's libtensorrt_ops.so registers), on the CPU. The result is NOT provably Autoware's file (never seen, no known hash): every report must say "reconstruction".
#
# WHAT IT DOES (every step is logged to $WORK/out/export_onnx.log; nothing is written to the repo)
#   1. python venv ($WORK/venv, Python 3.10) from scripts/autoware/bevformer_export/requirements-routeA.txt: torch 1.12.1+cpu, mmcv-full 1.6.1 (CPU build), mmdet 2.25.1, onnx 1.13.1, ...
#      all pinned with sha256 (pip --require-hashes --no-deps); pip freeze of the result is recorded
#   2. DerryHub/BEVFormer_tensorrt cloned and switched (detached) to 303d3140c14016047c07f9db73312af364f0dd7c, then bevformer_export/derryhub_cpu_trace.patch applied (git apply):
#      four `assert value.is_cuda` lines become `assert True` and four empty stub modules replace the compiled CUDA extensions (the CPU trace does not run them)
#   3. reference/ops.py of the TT package changh95/bevformer-p150@ebb837a (pure-torch forward of the plugin ops; sha256 pinned) is fetched; the checkpoint is downloaded (or --ckpt FILE
#      is reused) and its sha256 and size checked
#   4. bevformer_export/export_driver.py runs DerryHub's own export (det2trt.convert.pytorch2onnx, opset 13, ONNX_FALLTHROUGH) with stubs for tensorrt, pycuda, pytorch_quantization
#   5. bevformer_export/identity_surgery.py replaces the four no-op aten nodes (resolve_conj / resolve_neg on the integer spatial_shapes tensor) by Identity: TensorRT 10.8's parser refuses them
#   6. bevformer_export/check_onnx.py: the node's tensor names and shapes (inputs image [1,6,3,736,1280], prev_bev [22500,1,256], use_prev_bev [1], can_bus [18], lidar2img [1,6,4,4];
#      outputs bev_embed, outputs_classes, outputs_coords), 8,243 nodes, 26 ModulatedDeformableConv2dTRT / 12 MultiScaleDeformableAttnTRT / 1 RotateTRT / 26 BatchNormalization / 6 Softmax
#   7. sha256 of every input and output -> $WORK/out/provenance.json and SHA256SUMS
#   8. placement: $AUTOWARE_DATA/ml_models/tensorrt_bevformer/bevformer_small.onnx (the stock launch's default onnx_file, mounted at /root/autoware_data/... in the Autoware container,
#      the same place bevdet_trt_smoke.sh puts the BEVDet files; no parameter and no code change of the node), plus bevformer_small.onnx.PROVENANCE.txt next to it. A DIFFERENT file already
#      there is never overwritten (the engines built from it would be stale: the node loads an existing engine without checking it against the ONNX): --force-place moves it aside first.
#
# HEAVY (a torch export, about 2 minutes on 32 cores, 1.5 GB pip install): refuses to start while $TTAW_HOME/tmp/HOLD_HEAVY exists (exit 5), unless --wait-hold (polls every 120 s, up to 3 h).
# The reconnaissance scratch ($TTAW_HOME/tmp/p3d/export) is never written: the default work directory is $TTAW_HOME/tmp/p3d/export_a.
#
# USAGE
#   scripts/autoware/bevformer_export_onnx.sh [--work DIR] [--ckpt FILE] [--no-place] [--force-place] [--wait-hold] [--compare-with ONNX] [--python PYTHON3.10] [--dry-run]
#     --work DIR          work directory (default $TTAW_HOME/tmp/p3d/export_a); a finished step is redone only when its output is missing
#     --ckpt FILE         an existing copy of bevformer_small_epoch_24.pth (sha256 checked; default: download from github.com/zhiqi-li/storage, 712 MB)
#     --no-place          do not copy the result to $AUTOWARE_DATA
#     --compare-with F    also report whether the result is byte-identical to F (default: the reconnaissance run's file, if it exists)
# Exit: 0 done and every check passed; 2 usage; 3 a pinned input did not match; 4 a step failed; 5 held by HOLD_HEAVY; 6 the placement target holds a different file.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"
EX="$SCRIPT_DIR/bevformer_export"

DH_REPO="https://github.com/DerryHub/BEVFormer_tensorrt.git"
DH_SHA=303d3140c14016047c07f9db73312af364f0dd7c
TT_REV=ebb837a          # changh95/bevformer-p150 revision (the TT package the reference module comes from)
OPS_URL="https://huggingface.co/changh95/bevformer-p150/resolve/$TT_REV/code/tt_bevformer/reference/ops.py"
OPS_SHA=7d20ca130f1d39ee343282e1fc4d8a81987d490a9405e81d1b8e8fa0c4228103
CKPT_URL="https://github.com/zhiqi-li/storage/releases/download/v1.0/bevformer_small_epoch_24.pth"
CKPT_SHA=4ebc5810201ca1e609c29452f07c08bc4d9c9ebfda5d7f8ee1034dd446274bc5
CKPT_SIZE=712087430
RECON_ONNX="$TTAW_HOME/tmp/p3d/export/out/dh/bevformer_small_dh_export_id.onnx"

WORK="$TTAW_HOME/tmp/p3d/export_a"; CKPT=""; PLACE=1; FORCE_PLACE=0; WAIT=0; CMP="$RECON_ONNX"; PY=python3.10; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --work) WORK="${2:?}"; shift 2 ;;
    --ckpt) CKPT="${2:?}"; shift 2 ;;
    --no-place) PLACE=0; shift ;;
    --force-place) FORCE_PLACE=1; shift ;;
    --wait-hold) WAIT=1; shift ;;
    --compare-with) CMP="${2:?}"; shift 2 ;;
    --python) PY="${2:?}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "bevformer_export_onnx.sh: unknown option '$1' (see --help)" >&2; exit 2 ;;
  esac
done
say() { printf '[bevformer_export %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { local rc="${RC:-4}"; printf '[bevformer_export] ERROR: %s\n' "$*" >&2; exit "$rc"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

PATCH="$EX/derryhub_cpu_trace.patch"; REQS="$EX/requirements-routeA.txt"
[ -f "$PATCH" ] && [ -f "$REQS" ] && [ -f "$EX/export_driver.py" ] || die "the bevformer_export/ helper files are missing next to this script"
OUT="$WORK/out"; VENV="$WORK/venv"; DH="$WORK/dh"; OPS="$WORK/reference_ops.py"
PLACE_DIR="$AUTOWARE_DATA/ml_models/tensorrt_bevformer"; PLACED="$PLACE_DIR/bevformer_small.onnx"
if [ "$DRY" = 1 ]; then
  echo "work $WORK; venv $VENV from $REQS (sha256 $(sha "$REQS")); DerryHub $DH_REPO @ $DH_SHA + patch $PATCH (sha256 $(sha "$PATCH")); ops $OPS_URL (sha256 $OPS_SHA);"
  echo "checkpoint $CKPT_URL (sha256 $CKPT_SHA, $CKPT_SIZE B)${CKPT:+, reused from $CKPT}; output $OUT/bevformer_small_dh_export_id.onnx; placement $([ "$PLACE" = 1 ] && echo "$PLACED" || echo none)"
  echo "HOLD_HEAVY present: $([ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] && echo yes || echo no)"
  exit 0
fi
if [ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ]; then
  if [ "$WAIT" = 1 ]; then
    say "HOLD_HEAVY present: waiting (120 s polls, up to 3 h)"
    for _ in $(seq 1 90); do [ -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] || break; sleep 120; done
  fi
  [ ! -e "$TTAW_HOME/tmp/HOLD_HEAVY" ] || { RC=5 die "heavy work is held ($TTAW_HOME/tmp/HOLD_HEAVY exists); use --wait-hold or try later"; }
fi
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd -P)"
exec > >(tee -a "$OUT/export_onnx.log") 2>&1
say "work directory $WORK (the reconnaissance scratch $TTAW_HOME/tmp/p3d/export is not touched)"

# ---- 1. venv
command -v "$PY" >/dev/null 2>&1 || die "$PY not found (Python 3.10 is what the pinned wheels are for)"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version' || die "$PY is not Python 3.10"
if [ ! -x "$VENV/bin/python" ] || [ ! -f "$VENV/.installed_ok" ] || [ "$(cat "$VENV/.installed_ok")" != "$(sha "$REQS")" ]; then
  say "creating the venv and installing the pinned wheels (hash-checked)"
  rm -rf "$VENV"; "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --upgrade pip==24.3.1 2>&1 | tail -2 || true
  "$VENV/bin/python" -m pip install --require-hashes --no-deps --extra-index-url https://download.pytorch.org/whl/cpu \
      -f https://download.openmmlab.com/mmcv/dist/cpu/torch1.12.0/index.html -r "$REQS" >"$OUT/pip_install.log" 2>&1 || { tail -20 "$OUT/pip_install.log"; die "pip install failed (see $OUT/pip_install.log)"; }
  sha "$REQS" >"$VENV/.installed_ok"
fi
"$VENV/bin/python" -m pip freeze 2>/dev/null >"$OUT/pip_freeze.txt"
say "venv: $("$VENV/bin/python" -c 'import torch, mmcv, mmdet, onnx, numpy; print("torch", torch.__version__, "mmcv", mmcv.__version__, "mmdet", mmdet.__version__, "onnx", onnx.__version__, "numpy", numpy.__version__)' 2>&1 | tail -1)"

# ---- 2. DerryHub at the pinned commit, patched
if [ ! -f "$DH/.patched_ok" ]; then
  rm -rf "$DH"
  say "cloning $DH_REPO and switching to $DH_SHA"
  git clone -q --no-checkout "$DH_REPO" "$DH" || die "git clone failed"
  git -C "$DH" -c advice.detachedHead=false switch -q --detach "$DH_SHA" || { RC=3 die "commit $DH_SHA not available"; }
  [ "$(git -C "$DH" rev-parse HEAD)" = "$DH_SHA" ] || { RC=3 die "HEAD is not $DH_SHA"; }
  git -C "$DH" apply --check "$PATCH" || { RC=3 die "the patch does not apply to $DH_SHA"; }
  git -C "$DH" apply "$PATCH"
  echo "$DH_SHA $(sha "$PATCH")" >"$DH/.patched_ok"
fi
say "DerryHub: HEAD $(git -C "$DH" rev-parse HEAD), patched ($(git -C "$DH" status --porcelain | wc -l) files modified or added), patch sha256 $(sha "$PATCH")"

# ---- 3. pinned inputs
if [ ! -f "$OPS" ] || [ "$(sha "$OPS")" != "$OPS_SHA" ]; then
  say "fetching reference/ops.py of changh95/bevformer-p150@$TT_REV"
  curl -sfL -o "$OPS" "$OPS_URL" || die "download of $OPS_URL failed"
fi
[ "$(sha "$OPS")" = "$OPS_SHA" ] || { RC=3 die "sha256 of $OPS is $(sha "$OPS"), expected $OPS_SHA"; }
if [ -z "$CKPT" ]; then
  CKPT="$WORK/bevformer_small_epoch_24.pth"
  if [ ! -f "$CKPT" ] || [ "$(stat -c %s "$CKPT")" != "$CKPT_SIZE" ]; then say "downloading the official checkpoint (712 MB)"; curl -sfL -o "$CKPT" "$CKPT_URL" || die "download failed"; fi
fi
[ "$(stat -c %s "$CKPT")" = "$CKPT_SIZE" ] || { RC=3 die "$CKPT is $(stat -c %s "$CKPT") B, expected $CKPT_SIZE"; }
[ "$(sha "$CKPT")" = "$CKPT_SHA" ] || { RC=3 die "sha256 of $CKPT is $(sha "$CKPT"), expected $CKPT_SHA"; }
say "checkpoint ok: $CKPT sha256 $CKPT_SHA"

# ---- 4. export (CPU), 5. surgery, 6. checks
RAW="$OUT/bevformer_small_dh_export.onnx"; FINAL="$OUT/bevformer_small_dh_export_id.onnx"
if [ ! -f "$RAW" ]; then
  say "exporting (DerryHub pytorch2onnx, CPU; about 2 minutes)"
  t0=$SECONDS
  "$VENV/bin/python" "$EX/export_driver.py" --dh "$DH" --ops "$OPS" --ckpt "$CKPT" --out "$RAW.tmp" >"$OUT/export_driver.log" 2>&1 || { tail -25 "$OUT/export_driver.log"; die "export failed (see $OUT/export_driver.log)"; }
  mv "$RAW.tmp" "$RAW"; say "export took $((SECONDS - t0)) s"
fi
if [ ! -f "$FINAL" ]; then
  "$VENV/bin/python" "$EX/identity_surgery.py" "$RAW" "$FINAL.tmp" | tee "$OUT/surgery.log" || die "surgery failed"
  mv "$FINAL.tmp" "$FINAL"
fi
"$VENV/bin/python" "$EX/check_onnx.py" "$FINAL" --json "$OUT/check_onnx.json" || { RC=3 die "the ONNX does not match the contract of the node (see above, $OUT/check_onnx.json)"; }

# ---- 7. provenance
FSHA="$(sha "$FINAL")"
( cd "$OUT" && sha256sum "$(basename "$RAW")" "$(basename "$FINAL")" >SHA256SUMS )
python3 -I - "$OUT/provenance.json" "$DH_SHA" "$(sha "$PATCH")" "$OPS_SHA" "$CKPT_SHA" "$(sha "$REQS")" "$(sha "$RAW")" "$FSHA" "$(stat -c %s "$FINAL")" "$("$VENV/bin/python" -c 'import sys; print(sys.version.split()[0])')" "$OUT/pip_freeze.txt" <<'PY'
import datetime, json, sys
o, dh, patch, ops, ckpt, reqs, raw, final, size, pyv, freeze = sys.argv[1:12]
keep = ("torch==", "torchvision==", "mmcv-full==", "mmdet==", "onnx==", "numpy==", "protobuf==")
json.dump({"what": "RECONSTRUCTION of Autoware's bevformer_small.onnx (not provably that file)", "made_utc": datetime.datetime.utcnow().isoformat() + "Z",
           "checkpoint_sha256": ckpt, "derryhub_commit": dh, "derryhub_config": "configs/bevformer/plugin/bevformer_small_trt_p.py", "opset": 13, "device": "CPU (torch trace)",
           "patch_sha256": patch, "tt_package_ops_py": {"repo": "changh95/bevformer-p150", "rev": "ebb837a", "sha256": ops}, "requirements_sha256": reqs, "python": pyv,
           "packages": [l.strip() for l in open(freeze) if l.startswith(keep)], "raw_export_sha256": raw, "final_onnx_sha256": final, "final_onnx_bytes": int(size),
           "surgery": "4 nodes resolve_conj/resolve_neg (org.pytorch.aten) -> Identity"}, open(o, "w"), indent=1)
PY
say "RESULT $FINAL  $(stat -c %s "$FINAL") B  sha256 $FSHA"
if [ -f "$CMP" ]; then
  if [ "$(sha "$CMP")" = "$FSHA" ]; then say "byte-identical to $CMP (the reconnaissance export): the script reproduces it"
  else say "NOT byte-identical to $CMP (sha256 $(sha "$CMP")); check_onnx passed on both: a graph-level comparison is in the report if needed"; fi
fi

# ---- 8. placement
if [ "$PLACE" = 1 ]; then
  mkdir -p "$PLACE_DIR"
  if [ -f "$PLACED" ] && [ "$(sha "$PLACED")" != "$FSHA" ]; then
    if [ "$FORCE_PLACE" = 1 ]; then mv "$PLACED" "$PLACED.moved_$(date +%Y%m%d-%H%M%S)"; say "the different file at $PLACED was moved aside (engines next to it are stale)"
    else RC=6 die "$PLACED exists and differs (sha256 $(sha "$PLACED")); engines built from it would be stale. --force-place moves it aside"; fi
  fi
  [ -f "$PLACED" ] || cp "$FINAL" "$PLACED"
  {
    echo "bevformer_small.onnx here is a RECONSTRUCTION of Autoware's file, made by scripts/autoware/bevformer_export_onnx.sh (docs/phase3/bevformer-baseline.md)."
    echo "sha256 $FSHA  ($(stat -c %s "$PLACED") bytes)"
    echo "checkpoint bevformer_small_epoch_24.pth sha256 $CKPT_SHA; DerryHub/BEVFormer_tensorrt $DH_SHA, config bevformer_small_trt_p, opset 13, CPU export, torch 1.12.1+cpu;"
    echo "4 no-op aten nodes replaced by Identity. Engines next to it (bevformer_small.engine = fp16, bevformer_small_fp32.engine = fp32) are built from this file by the node."
    echo "The node loads an existing engine WITHOUT checking it against the ONNX: delete the engines when this file changes."
  } >"$PLACED.PROVENANCE.txt"
  say "placed: $PLACED (host path; /root/autoware_data/ml_models/tensorrt_bevformer/bevformer_small.onnx in the Autoware container)"
fi
say "done"
