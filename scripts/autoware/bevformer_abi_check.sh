#!/usr/bin/env bash
# bevformer_abi_check.sh - Phase 3d: is the patched autoware_tensorrt_bevformer (staging workspace) a drop-in for the prebuilt one in the Autoware image, and does its tt backend stay free
# of every GPU object? Chip-free, GPU-free (--no-gpu container, nothing is built). A copy of bevdet_abi_check.sh with the package, the library and the symbol filters changed.
#
# Why: <ws>/install/autoware_tensorrt_bevformer shadows the image's /opt/autoware copy as soon as it is installed (run.sh sources /ws/install after /opt/autoware). Nothing else is built
# against this package (docs/phase3/bevformer-design.md 3.1: its headers are not installed, only src/ sources ship), so there is no class layout to protect; what must stay is what a launch
# file and the component loader see. Unlike BEVDet the package builds its own plugin library libtensorrt_ops.so, which must export the same plugin entry points. This script checks, with nm,
# readelf and md5sum:
#   1. nm -D --defined-only: every symbol the prebuilt libautoware_tensorrt_bevformer.so exports from the package's own namespaces (autoware::tensorrt_bevformer, bevformer::preprocessing)
#      is exported by the patched one; the new symbols are listed. The same for libtensorrt_ops.so (the plugin library): the exported symbol set is the same
#   2. the rclcpp_components registration, the launch file and the stock YAML file are byte-identical to the prebuilt package's; the patched package installs the same libraries and
#      executables
#   3. no prebuilt package of the image has libautoware_tensorrt_bevformer.so as a dependency (so shadowing it breaks nobody)
#   4. nm --undefined-only of tt_backend.cpp.o (the whole tt backend) has no cuda / nvinfer / nvonnxparser / BEVFormerInferenceEngine / tensorrt_ops symbol (the tt backend creates no GPU
#      object), no defined cuda symbol; tt_backend.{hpp,cpp} include no CUDA, TensorRT, inference-engine or ros_utils.hpp header (that one includes cuda_runtime.h)
#   5. the CUDA / TensorRT symbols the whole library references are the same set as in the prebuilt library: the tt patch adds none (they are called only on the TensorRT branch)
# USAGE   source scripts/env.sh; scripts/autoware/bevformer_abi_check.sh [--ws DIR] [--name NAME]
# Exit code 0 only when every check passed. Needs the package built in the workspace (build_bevformer_node.sh).
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
WS="$TTAW_HOME/tmp/p3d/ws_bevformer"; NAME=ttaw-p3d-abi
while [ $# -gt 0 ]; do
  case "$1" in
    --ws) WS="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "bevformer_abi_check.sh: unknown argument '$1'" >&2; exit 2 ;;
  esac
done
WS="$(realpath -m -- "$WS")"
[ "$WS" != "$(realpath -m -- "$TTAW_HOME/aw_ws")" ] || { echo "bevformer_abi_check.sh: refusing the baseline workspace" >&2; exit 2; }
[ -f "$WS/install/autoware_tensorrt_bevformer/lib/libautoware_tensorrt_bevformer.so" ] || { echo "bevformer_abi_check.sh: $WS has no build of the package (scripts/autoware/build_bevformer_node.sh)" >&2; exit 2; }
WORK="$(mktemp -d "${TTAW_HOME}/tmp/bevformer_abi_XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
cat >"$WORK/inner.sh" <<'INNER'
set -u
fail=0
ok() { echo "PASS $*"; }
bad() { echo "FAIL $*"; fail=1; }
OLD=/opt/autoware/autoware_tensorrt_bevformer
NEW=/ws/install/autoware_tensorrt_bevformer
LIB=libautoware_tensorrt_bevformer.so
# 1. exported symbols
nm -D --defined-only "$OLD/lib/$LIB" | awk '{print $3}' | sort -u >/work/old_exports.txt
nm -D --defined-only "$NEW/lib/$LIB" | awk '{print $3}' | sort -u >/work/new_exports.txt
comm -23 /work/old_exports.txt /work/new_exports.txt >/work/missing_all.txt
# the package's own symbols (namespaces autoware::tensorrt_bevformer and bevformer::preprocessing) are its ABI; weak inline instances of rclcpp / std templates that the prebuilt library
# happens to export are not
c++filt </work/missing_all.txt | grep 'autoware::tensorrt_bevformer\|bevformer::preprocessing' >/work/missing_own.txt || true
missing="$(wc -l </work/missing_own.txt)"
others="$(( $(wc -l </work/missing_all.txt) - missing ))"
added="$(comm -13 /work/old_exports.txt /work/new_exports.txt | wc -l)"
own_old="$(c++filt </work/old_exports.txt | grep -c 'autoware::tensorrt_bevformer\|bevformer::preprocessing')"
if [ "$missing" = 0 ]; then ok "$LIB: all $own_old exported symbols of the package's own namespaces in the prebuilt library are still exported ($added new symbols; $others inline template instances of other libraries that the prebuilt library exports are not emitted by the new build: $(c++filt </work/missing_all.txt | cut -c1-60 | paste -sd';' - | cut -c1-300))"; else bad "$LIB: $missing exported symbols of the package's own namespaces are missing"; cat /work/missing_own.txt | head -10; fi
echo "  new exported symbols in autoware::tensorrt_bevformer (demangled):"
comm -13 /work/old_exports.txt /work/new_exports.txt | c++filt | grep 'autoware::tensorrt_bevformer::' | cut -c1-170 | sed 's/^/    /' | head -40
# the plugin library
P=libtensorrt_ops.so
nm -D --defined-only "$OLD/lib/$P" | awk '{print $3}' | sort -u >/work/old_plugin.txt
nm -D --defined-only "$NEW/lib/$P" | awk '{print $3}' | sort -u >/work/new_plugin.txt
if diff /work/old_plugin.txt /work/new_plugin.txt >/dev/null; then ok "$P exports the same $(wc -l </work/old_plugin.txt) symbols as the prebuilt plugin library"; else bad "$P exports differ"; diff /work/old_plugin.txt /work/new_plugin.txt | head; fi
# 2. component registration, launch, config, no extra binaries
for f in share/ament_index/resource_index/rclcpp_components/autoware_tensorrt_bevformer share/autoware_tensorrt_bevformer/launch/bevformer.launch.xml share/autoware_tensorrt_bevformer/config/bevformer.param.yaml; do
  if cmp -s "$OLD/$f" "$NEW/$f"; then ok "$f identical to the prebuilt package ($(md5sum <"$NEW/$f" | cut -c1-12))"; else bad "$f differs from the prebuilt package"; diff <(cat "$OLD/$f") <(cat "$NEW/$f") | head -5; fi
done
echo "  component registration: $(cat "$NEW/share/ament_index/resource_index/rclcpp_components/autoware_tensorrt_bevformer" | tr '\n' ' ')"
old_files="$(cd "$OLD" && find lib share/ament_index/resource_index/rclcpp_components -type f ! -path '*/cmake/*' | sort | grep -v '/environment/' )"
new_files="$(cd "$NEW" && find lib share/ament_index/resource_index/rclcpp_components -type f ! -path '*/cmake/*' | sort | grep -v '/environment/' )"
if [ "$old_files" = "$new_files" ]; then ok "the patched package installs the same libraries and executables as the prebuilt one ($(echo "$new_files" | wc -l) files)"; else bad "install layout differs"; diff <(echo "$old_files") <(echo "$new_files"); fi
# 3. nobody links the library
n_dep="$(grep -rl --include='*.so*' -e 'libautoware_tensorrt_bevformer.so' /opt/autoware/*/lib 2>/dev/null | grep -v "^/opt/autoware/autoware_tensorrt_bevformer/" | wc -l)"
if [ "$n_dep" = 0 ]; then ok "no other prebuilt library under /opt/autoware/*/lib depends on $LIB (shadowing it breaks nobody)"; else bad "$n_dep prebuilt libraries mention $LIB"; fi
n_exe="$(grep -rl -e 'libautoware_tensorrt_bevformer.so' /opt/autoware/*/lib/*/ 2>/dev/null | grep -v "^/opt/autoware/autoware_tensorrt_bevformer/" | wc -l)"
if [ "$n_exe" = 0 ]; then ok "no prebuilt executable mentions it either"; else bad "$n_exe prebuilt executables mention $LIB"; fi
# 4. the tt backend object file
O=/ws/build/autoware_tensorrt_bevformer/CMakeFiles/autoware_tensorrt_bevformer.dir/src/tt_backend.cpp.o
[ -f "$O" ] || O="$(find /ws/build/autoware_tensorrt_bevformer -name tt_backend.cpp.o | head -1)"
n_und="$(nm -C --undefined-only "$O" | wc -l)"
n_gpu="$(nm -C --undefined-only "$O" | grep -c 'cuda\|CUDA\|nvinfer\|NvInfer\|nvonnxparser\|BEVFormerInferenceEngine\|tensorrt_ops\|runInference' || true)"
n_def_gpu="$(nm -C --defined-only "$O" | grep -c 'cuda\|nvinfer\|BEVFormerInferenceEngine\|CUDA' || true)"
n_tt="$(nm -C --undefined-only "$O" | grep -c 'autoware::tt_client' || true)"
if [ "$n_gpu" = 0 ] && [ "$n_def_gpu" = 0 ]; then ok "tt_backend.cpp.o: $n_und undefined symbols, none mentions cuda, CUDA, nvinfer, NvInfer, nvonnxparser, BEVFormerInferenceEngine, tensorrt_ops or runInference ($n_tt are autoware::tt_client), no cuda definition"; else bad "tt_backend.cpp.o references GPU symbols ($n_gpu undefined, $n_def_gpu defined)"; nm -C --undefined-only "$O" | grep -i 'cuda\|nvinfer\|tensorrt\|BEVFormerInferenceEngine' | head; fi
SRC=/ws/src/universe/autoware_universe/perception/autoware_tensorrt_bevformer/src
if grep -q '^ *# *include.*\(cuda_runtime\|NvInfer\|NvOnnxParser\|bevformer_inference_engine\|ros_utils\|bevformer_node\)' $SRC/tt_backend.hpp $SRC/tt_backend.cpp; then bad "tt_backend.{hpp,cpp} include a CUDA, TensorRT, inference-engine or ros_utils header"; else ok "tt_backend.hpp and tt_backend.cpp include no CUDA, TensorRT, inference-engine, ros_utils or node header"; fi
# 5. the GPU-facing symbols of the whole library
GREP='cuda\|nvinfer\|NvInfer\|nvonnxparser\|createInfer\|BEVFormerInferenceEngine::'
nm -C --undefined-only "$OLD/lib/$LIB" | grep -i "$GREP" | awk '{$1=""; print}' | sed 's/^ *[A-Za-z] *//' | sort -u >/work/gpu_old.txt
nm -C --undefined-only "$NEW/lib/$LIB" | grep -i "$GREP" | awk '{$1=""; print}' | sed 's/^ *[A-Za-z] *//' | sort -u >/work/gpu_new.txt
if diff <(sed 's/@.*//' /work/gpu_old.txt) <(sed 's/@.*//' /work/gpu_new.txt) >/dev/null; then ok "the CUDA / TensorRT symbols the library references are the same set as in the prebuilt library ($(wc -l </work/gpu_new.txt)): the tt patch adds none"; else bad "the set of CUDA / TensorRT symbols referenced differs"; diff /work/gpu_old.txt /work/gpu_new.txt | head; fi
exit $fail
INNER
echo "container run (--no-gpu), workspace $WS"
TTAW_AW_QUIET=1 "$SD/run.sh" --no-gpu --rm --name "$NAME" --ws "$WS" -e CUDA_VISIBLE_DEVICES= -v "$WORK:/work" -- bash /work/inner.sh
rc=$?
[ "$rc" = 0 ] && echo "ALL ABI CHECKS PASSED" || echo "ABI CHECK FAILED (rc $rc)"
exit "$rc"
