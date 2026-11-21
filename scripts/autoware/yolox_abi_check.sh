#!/usr/bin/env bash
# yolox_abi_check.sh - Phase 3b: is the patched autoware_tensorrt_yolox (staging workspace aw_ws_tt) a drop-in for the prebuilt one that
# autoware_traffic_light_pipeline / autoware_traffic_light_fine_detector were built against? Chip-free, GPU-free (--no-gpu container, nothing is built).
#
# Why: aw_ws_tt/install/autoware_tensorrt_yolox shadows the image's /opt/autoware copy as soon as it is installed (run.sh sources /ws/install after
# /opt/autoware), and the two prebuilt traffic-light packages link libautoware_tensorrt_yolox.so. autoware_traffic_light_pipeline holds a
# TrtYoloXDetector BY VALUE and builds a TrtYoloXDetectorConfig field by field (traffic_light_recognition.{hpp,cpp}), so those two classes, TrtYoloX,
# Object and the label types must keep their layout and every exported symbol must stay. This script checks, with the real compiler and nm:
#   1. sizeof(TrtYoloXDetectorConfig / TrtYoloXDetector / TrtYoloXDetectorResult / Object / RoiLabel / Colormap) with the PRISTINE headers (git HEAD of the
#      universe checkout) and with the patched ones are equal (a small program is compiled twice with the package's own compile flags)
#   2. nm -D --defined-only: every symbol the prebuilt /opt/autoware libraries export is exported by the patched ones (the cuda_check_error<...> template
#      symbols embed the length of the build path in their name and are ignored); the new symbols are listed
#   3. nm --undefined-only of tt_backend.cpp.o has no cuda / nvinfer / tensorrt symbol (the tt backend creates no GPU object)
# USAGE   source scripts/env.sh; scripts/autoware/yolox_abi_check.sh [--ws DIR] [--name NAME]
# Exit code 0 only when every check passed. Needs the package built in the workspace (build_yolox_node.sh).
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
WS="$TTAW_HOME/aw_ws_tt"; NAME=ttaw-p3b-abi
while [ $# -gt 0 ]; do
  case "$1" in
    --ws) WS="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "yolox_abi_check.sh: unknown argument '$1'" >&2; exit 2 ;;
  esac
done
WS="$(realpath -m -- "$WS")"
[ "$WS" != "$(realpath -m -- "$TTAW_HOME/aw_ws")" ] || { echo "yolox_abi_check.sh: refusing the baseline workspace" >&2; exit 2; }
UNI="$WS/src/universe/autoware_universe"
PKG=perception/autoware_tensorrt_yolox
[ -f "$WS/build/autoware_tensorrt_yolox/compile_commands.json" ] || { echo "yolox_abi_check.sh: $WS has no build of the package (scripts/autoware/build_yolox_node.sh)" >&2; exit 2; }
WORK="$(mktemp -d "${TTAW_HOME}/tmp/yolox_abi_XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/pristine_inc/autoware/tensorrt_yolox"
for f in tensorrt_yolox_detector.hpp tensorrt_yolox.hpp label.hpp preprocess.hpp calibrator.hpp tensorrt_yolox_node.hpp; do
  git -C "$UNI" show "HEAD:$PKG/include/autoware/tensorrt_yolox/$f" >"$WORK/pristine_inc/autoware/tensorrt_yolox/$f" || { echo "cannot read HEAD:$f" >&2; exit 2; }
done
echo "pristine headers: universe HEAD $(git -C "$UNI" rev-parse --short=12 HEAD)"
cat >"$WORK/probe.cpp" <<'EOF'
#include <autoware/tensorrt_yolox/tensorrt_yolox_detector.hpp>
#include <autoware/tensorrt_yolox/label.hpp>
#include <cstdio>
int main()
{
  using namespace autoware::tensorrt_yolox;
  std::printf("TrtYoloXDetectorConfig=%zu TrtYoloXDetector=%zu TrtYoloXDetectorResult=%zu Object=%zu RoiLabel=%zu Colormap=%zu\n",
    sizeof(TrtYoloXDetectorConfig), sizeof(TrtYoloXDetector), sizeof(TrtYoloXDetectorResult), sizeof(Object), sizeof(RoiLabel), sizeof(Colormap));
  return 0;
}
EOF
cat >"$WORK/inner.sh" <<'EOF'
set -u
fail=0
ok() { echo "PASS $*"; }
bad() { echo "FAIL $*"; fail=1; }
CC="$(python3 - <<'PY'
import json
cc = json.load(open('/ws/build/autoware_tensorrt_yolox/compile_commands.json'))
print([c for c in cc if c['file'].endswith('src/tensorrt_yolox_detector.cpp')][0]['command'])
PY
)"
FLAGS="$(echo "$CC" | sed -E 's# -o [^ ]+##; s# -c [^ ]+##; s#-MD -MT [^ ]+ -MF [^ ]+##')"
CXX="${FLAGS%% *}"; REST="${FLAGS#* }"
for variant in pristine patched; do
  inc=""; [ "$variant" != pristine ] || inc="-I/work/pristine_inc"
  $CXX $inc $REST /work/probe.cpp -o /work/probe_$variant -H 2>/work/inc_$variant.txt || { bad "compiling the layout probe against the $variant headers"; tail -5 /work/inc_$variant.txt; continue; }
  used="$(grep -m1 'tensorrt_yolox_detector.hpp' /work/inc_$variant.txt | sed 's/^[. ]*//')"
  echo "  $variant header: $used"
  echo "  $variant: $(/work/probe_$variant)"
done
if [ "$(/work/probe_pristine)" = "$(/work/probe_patched)" ]; then ok "class layouts equal: $(/work/probe_patched)"; else bad "class layouts differ"; fi
for lib in libautoware_tensorrt_yolox.so libautoware_tensorrt_yolox_node.so libautoware_tensorrt_yolox_gpu_preprocess.so libyolox_single_image_inference_node.so; do
  nm -D --defined-only "/opt/autoware/autoware_tensorrt_yolox/lib/$lib" | awk '{print $3}' | grep -v '^_ZN.*cuda_check_error' | sort -u >/work/old_$lib.txt
  nm -D --defined-only "/ws/install/autoware_tensorrt_yolox/lib/$lib" | awk '{print $3}' | grep -v '^_ZN.*cuda_check_error' | sort -u >/work/new_$lib.txt
  missing="$(comm -23 /work/old_$lib.txt /work/new_$lib.txt | wc -l)"
  added="$(comm -13 /work/old_$lib.txt /work/new_$lib.txt | wc -l)"
  if [ "$missing" = 0 ]; then ok "$lib: all $(wc -l </work/old_$lib.txt) exported symbols of the prebuilt library are still exported ($added new)"; else bad "$lib: $missing exported symbols of the prebuilt library are missing"; comm -23 /work/old_$lib.txt /work/new_$lib.txt | head -10; fi
done
echo "  new exported symbols of libautoware_tensorrt_yolox.so in autoware::tensorrt_yolox (demangled, template instances of other libraries left out):"
comm -13 /work/old_libautoware_tensorrt_yolox.so.txt /work/new_libautoware_tensorrt_yolox.so.txt | c++filt | grep '^[a-z:]*autoware::tensorrt_yolox::\|^autoware::tensorrt_yolox::' | cut -c1-170 | sed 's/^/    /' | head -40
O=/ws/build/autoware_tensorrt_yolox/CMakeFiles/autoware_tensorrt_yolox.dir/src/tt_backend.cpp.o
n_und="$(nm -C --undefined-only "$O" | wc -l)"
n_gpu="$(nm -C --undefined-only "$O" | grep -ci 'cuda\|nvinfer\|tensorrt' || true)"
n_def_gpu="$(nm -C --defined-only "$O" | grep -ci 'cuda\|nvinfer' || true)"
n_tt="$(nm -C --undefined-only "$O" | grep -c 'autoware::tt_client' || true)"
if [ "$n_gpu" = 0 ] && [ "$n_def_gpu" = 0 ]; then ok "tt_backend.cpp.o: $n_und undefined symbols, none mentions cuda, nvinfer or tensorrt ($n_tt are autoware::tt_client), no cuda definition"; else bad "tt_backend.cpp.o references GPU symbols ($n_gpu undefined, $n_def_gpu defined)"; nm -C --undefined-only "$O" | grep -i 'cuda\|nvinfer\|tensorrt' | head; fi
exit $fail
EOF
echo "container run (--no-gpu), workspace $WS"
TTAW_AW_QUIET=1 "$SD/run.sh" --no-gpu --rm --name "$NAME" --ws "$WS" -e CUDA_VISIBLE_DEVICES= -v "$WORK:/work" -- bash /work/inner.sh
rc=$?
[ "$rc" = 0 ] && echo "ALL ABI CHECKS PASSED" || echo "ABI CHECK FAILED (rc $rc)"
exit "$rc"
