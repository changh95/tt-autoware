#!/usr/bin/env bash
# collect_facts.sh - runs INSIDE the Autoware container (via scripts/autoware/probe_image.sh): records the facts
# later stages depend on and proves the GPU is usable for CUDA and TensorRT compute. Sources live in /probe.
# Output goes to stdout; compiled probes go to /tmp (container-local, nothing is written to the host).
# Deliberately "set -uo pipefail" WITHOUT -e: a failing probe step must not stop the collection; every step prints its own result (rc) and the
# script ends with "true" (exit 0): the facts are in the printed output, not in the exit status.
set -uo pipefail
PROBE=/probe
OUT=/tmp/probe_bin; mkdir -p "$OUT"
sec() { printf '\n### %s\n' "$*"; }

sec "os-release / ROS / RMW"
grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release
echo "ROS_DISTRO=${ROS_DISTRO:-} RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-} CYCLONEDDS_URI=${CYCLONEDDS_URI:-}"
echo "python3: $(python3 --version 2>&1) ($(command -v python3))"
echo "gcc: $(gcc --version | head -1)   cmake: $(cmake --version | head -1)   colcon: $(colcon --version 2>&1 | head -1)"

sec "CUDA / TensorRT / cuDNN packages"
nvcc --version | tail -2
dpkg -l | awk '/nvinfer|tensorrt|cudnn|libnvonnx|cuda-nvcc|libcublas-12|libnccl/{printf "%s %s\n",$2,$3}'
echo "cudnn packages: $(dpkg -l | grep -c cudnn)   libcudnn files: $(ls /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64 2>/dev/null | grep -c '^libcudnn')"
echo "trtexec: $(command -v trtexec || echo 'NOT on PATH')  /usr/src/tensorrt/bin: $(ls /usr/src/tensorrt/bin 2>&1 | head -1)"
echo "python tensorrt: $(python3 -c 'import tensorrt; print(tensorrt.__version__)' 2>&1 | tail -1)"
echo "python onnxruntime: $(python3 -c 'import onnxruntime as o; print(o.__version__)' 2>&1 | tail -1)"

sec "nvidia-smi"
nvidia-smi

sec "workspace packages under /opt/autoware"
echo "dirs under /opt/autoware: $(ls -d /opt/autoware/*/ | wc -l)   ros2 pkg list: $(ros2 pkg list | wc -l) total, $(ros2 pkg list | grep -c '^autoware_') autoware_*"
echo "size: $(du -sh /opt/autoware | cut -f1) /opt/autoware, $(du -sh /opt/ros | cut -f1) /opt/ros"
for p in autoware_diffusion_planner autoware_lidar_centerpoint autoware_tensorrt_yolox autoware_tensorrt_plugins \
         autoware_tensorrt_common autoware_tensorrt_classifier autoware_traffic_light_classifier autoware_traffic_light_fine_detector \
         autoware_launch autoware_core autoware_simple_planning_simulator autoware_tensorrt_bevformer autoware_tensorrt_bevdet \
         autoware_bevfusion autoware_lidar_transfusion autoware_ptv3 autoware_lidar_frnet autoware_ground_segmentation \
         autoware_pointcloud_preprocessor sample_vehicle_launch sample_sensor_kit_launch; do
  d=$(ros2 pkg prefix "$p" 2>/dev/null) || { echo "$p MISSING"; continue; }
  echo "$p $(sed -n 's/.*<version>\(.*\)<\/version>.*/\1/p' "$d/share/$p/package.xml" | head -1) $d"
done
echo "universe SOURCE in image: cpp/cu files for diffusion_planner: $(find / -xdev \( -name '*.cpp' -o -name '*.cu' \) -path '*autoware_diffusion_planner*' 2>/dev/null | wc -l); .git dirs (depth<=4): $(find / -xdev -maxdepth 4 -name .git 2>/dev/null | wc -l); *.repos: $(find / -xdev -name '*.repos' 2>/dev/null | wc -l)"
echo "plugin lib: $(ls /opt/autoware/autoware_tensorrt_plugins/share/autoware_tensorrt_plugins/plugins/)"

sec "CUDA architectures of prebuilt libs (native SASS / PTX)"
for f in libautoware_lidar_centerpoint_cuda_lib.so libautoware_tensorrt_yolox_gpu_preprocess.so libcuda_ops.so libautoware_lidar_frnet_cuda_lib.so libbevdet_vendor.so; do
  p=$(find /opt/autoware -name "$f" 2>/dev/null | head -1); [ -n "$p" ] || continue
  echo "$f ELF[$(cuobjdump -lelf "$p" 2>/dev/null | grep -oE 'sm_[0-9a]+' | sort -u | paste -sd,)] PTX[$(cuobjdump -lptx "$p" 2>/dev/null | grep -oE 'sm_[0-9a]+' | sort -u | paste -sd,)]"
done

sec "GPU compute: CUDA kernel (native sm_120, and PTX-only JIT)"
nvcc -O2 -gencode arch=compute_120,code=sm_120 "$PROBE/cuda_probe.cu" -o "$OUT/cuda_probe" && "$OUT/cuda_probe"; echo "native rc=$?"
nvcc -O2 -gencode arch=compute_90,code=compute_90 "$PROBE/cuda_probe.cu" -o "$OUT/cuda_probe_ptx" && "$OUT/cuda_probe_ptx"; echo "ptx-jit rc=$?"

sec "GPU compute: TensorRT builder/runtime (fp32 then fp16) and Autoware plugin library"
g++ -std=c++17 -O1 "$PROBE/trt_probe.cpp" -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lcudart -ldl -o "$OUT/trt_probe" \
  && "$OUT/trt_probe"; echo "trt fp32 rc=$?"
[ -x "$OUT/trt_probe" ] && "$OUT/trt_probe" --fp16; echo "trt fp16 rc=$?"
PL=$(ros2 pkg prefix autoware_tensorrt_plugins)/share/autoware_tensorrt_plugins/plugins/libautoware_tensorrt_plugins.so
[ -x "$OUT/trt_probe" ] && "$OUT/trt_probe" "$PL"; echo "trt+autoware plugin lib rc=$?"

if [ -n "${DISPLAY:-}" ] && [ -d /tmp/.X11-unix ] && [ "${TTAW_PROBE_X11:-0}" = 1 ]; then
  sec "X11 / OpenGL"
  echo "DISPLAY=$DISPLAY"
  gcc "$PROBE/glx_probe.c" -o "$OUT/glx_probe" -lX11 -lGL && "$OUT/glx_probe"; echo "glx rc=$?"
  echo "libGLX_nvidia present: $(ls /usr/lib/x86_64-linux-gnu | grep -c '^libGLX_nvidia')   vulkan icd: $(ls /etc/vulkan/icd.d 2>/dev/null | paste -sd,)"
  echo "egl vendors: $(ls /usr/share/glvnd/egl_vendor.d 2>/dev/null | paste -sd,)"
  echo "--- rviz2 (headless-safe: 6 s, then killed) OpenGL line:"
  timeout 6 rviz2 2>&1 | grep -iE "opengl|ogre|renderer|error|could not" | head -5
fi
true
