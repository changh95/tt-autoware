#!/usr/bin/env bash
# plugin_selftest.sh - run two IPluginV3 plugins of libautoware_tensorrt_plugins (Argsort, MultiScaleDeformableAttentionPlugin) through
# TensorRT on the local GPU and compare with numpy references. Answers "does the Autoware plugin library work on this GPU / TensorRT?".
#
# USAGE: scripts/autoware/plugin_selftest.sh
# Needs: Autoware image, uv on the host (`uv run --with numpy --with onnx`, internet once to fetch the wheels). ~20 s. Work dir:
#   $TTAW_DATA/plugin_selftest (generated models and dumps; tiny). Compiles probe/trt_build.cpp + trt_bench.cpp inside the container.
# Result: lines "PLUGIN <name> ... PASS" and exit code 0 when both match the references.
# Measured on RTX 5090 (sm_120) with TensorRT 10.8.0.43: Argsort exact match, MSDA rel_L2 7e-8.
set -euo pipefail
case "${1:-}" in
  "") ;;
  -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
esac
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"
command -v uv >/dev/null || { echo "plugin_selftest.sh: uv not found (needed to run the numpy/onnx generator)" >&2; exit 1; }
W="$TTAW_DATA/plugin_selftest"; mkdir -p "$W"
uv run --quiet --no-project --with numpy --with onnx python -I "$SCRIPT_DIR/probe/plugin_tests.py" make "$W"
PL=/opt/autoware/autoware_tensorrt_plugins/share/autoware_tensorrt_plugins/plugins/libautoware_tensorrt_plugins.so
INNER='set -e; cd /tmp
g++ -std=c++17 -O2 /probe/trt_build.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lnvinfer_plugin -lnvonnxparser -lcudart -ldl -o trt_build
g++ -std=c++17 -O2 /probe/trt_bench.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lnvinfer_plugin -lcudart -ldl -o trt_bench
W=/ttaw_data/plugin_selftest; PL='"$PL"'
./trt_build --onnx $W/argsort.onnx --engine /tmp/argsort.engine --plugins $PL >/dev/null
./trt_bench --engine /tmp/argsort.engine --plugins $PL --input keys=$W/argsort_keys.bin --dump $W/dump_argsort --iters 20 --warmup 2 --warmup-ms 0 >/dev/null
./trt_build --onnx $W/msda.onnx --engine /tmp/msda.engine --plugins $PL >/dev/null
./trt_bench --engine /tmp/msda.engine --plugins $PL --input value=$W/msda_value.bin --input spatial_shapes=$W/msda_spatial_shapes.bin \
  --input level_start_index=$W/msda_level_start_index.bin --input sampling_loc=$W/msda_sampling_loc.bin --input attn_weight=$W/msda_attn_weight.bin \
  --dump $W/dump_msda --iters 20 --warmup 2 --warmup-ms 0 >/dev/null'
# $TTAW_DATA is mounted at /ttaw_data by run.sh
"$SCRIPT_DIR/run.sh" --name ttaw-aw-plugin-selftest --rm --ws "${TTAW_ENGINE_WS:-$TTAW_HOME/engine_ws}" -v "$SCRIPT_DIR/probe:/probe:ro" -- bash -c "$INNER"
uv run --quiet --no-project --with numpy python -I "$SCRIPT_DIR/probe/plugin_tests.py" check "$W"
