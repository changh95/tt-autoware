// trt_bench.cpp - minimal trtexec --loadEngine replacement (the Autoware image ships no trtexec).
// Used by scripts/autoware/bench_trt_engines.sh to measure steady-state TensorRT latency of the serialized engines that the
// Autoware nodes (autoware_diffusion_planner, autoware_lidar_centerpoint, autoware_tensorrt_yolox, ...) cache next to their
// ONNX files, and to dump inputs/outputs so a CPU reference (onnxruntime) can check the numerics.
//
// Build: g++ -std=c++17 -O2 trt_bench.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lnvinfer_plugin -lcudart -ldl -o trt_bench
// Usage: trt_bench --engine FILE.engine [--plugins LIB.so]... [--iters 300] [--warmup 30] [--warmup-ms 1500]
//                  [--profile min|opt|max] [--shape NAME=1x2x3]... [--input NAME=FILE.bin]... [--seed 1] [--scale 0.5]
//                  [--graph] [--dump DIR] [--label TEXT]
//   * dynamic input dims are resolved from optimization profile 0 (--profile, default opt) unless --shape overrides them.
//   * inputs without --input are filled with N(0,scale) floats (half converted), bool = 1, ints = 0.
//   * --graph captures one enqueueV3 into a CUDA graph and times graph launches (what use_cuda_graph does in the planner).
//   * --dump DIR writes DIR/<tensor>.bin (raw, device dtype) for every input and output plus DIR/manifest.tsv
//     (name  kind  dtype  shape  file).
// Output: one human readable block and one machine readable line starting with "BENCH ".
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace nvinfer1;

struct Logger : ILogger {
  void log(Severity s, const char* m) noexcept override {
    if (s <= Severity::kWARNING) std::fprintf(stderr, "[TRT %d] %s\n", static_cast<int>(s), m);
  }
};

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

static size_t dtype_size(DataType t) {
  switch (t) {
    case DataType::kFLOAT: return 4;
    case DataType::kHALF: return 2;
    case DataType::kBF16: return 2;
    case DataType::kINT8: return 1;
    case DataType::kINT32: return 4;
    case DataType::kBOOL: return 1;
    case DataType::kUINT8: return 1;
    case DataType::kINT64: return 8;
    case DataType::kFP8: return 1;
    default: return 4;
  }
}
static const char* dtype_name(DataType t) {
  switch (t) {
    case DataType::kFLOAT: return "float32";
    case DataType::kHALF: return "float16";
    case DataType::kBF16: return "bfloat16";
    case DataType::kINT8: return "int8";
    case DataType::kINT32: return "int32";
    case DataType::kBOOL: return "bool";
    case DataType::kUINT8: return "uint8";
    case DataType::kINT64: return "int64";
    default: return "other";
  }
}
static float half_to_float(uint16_t h) {
  uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
  if (e == 0) {
    if (m == 0) f = s << 31;
    else { e = 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; f = (s << 31) | ((e + 127 - 15) << 23) | (m << 13); }
  } else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
  else f = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
  float r; std::memcpy(&r, &f, 4); return r;
}
static uint16_t float_to_half(float x) {
  uint32_t f; std::memcpy(&f, &x, 4);
  uint32_t s = (f >> 16) & 0x8000; int e = ((f >> 23) & 0xff) - 127 + 15; uint32_t m = f & 0x7fffff;
  if (e <= 0) return static_cast<uint16_t>(s);
  if (e >= 31) return static_cast<uint16_t>(s | 0x7c00);
  return static_cast<uint16_t>(s | (e << 10) | (m >> 13));
}
static std::string dims_str(const Dims& d, char sep = 'x') {
  std::ostringstream o;
  for (int i = 0; i < d.nbDims; ++i) o << (i ? std::string(1, sep) : "") << d.d[i];
  return o.str();
}
static Dims parse_dims(const std::string& s) {
  Dims d{}; d.nbDims = 0; std::stringstream ss(s); std::string t;
  while (std::getline(ss, t, 'x')) d.d[d.nbDims++] = std::atoi(t.c_str());
  return d;
}
static int64_t volume(const Dims& d) { int64_t v = 1; for (int i = 0; i < d.nbDims; ++i) v *= d.d[i]; return v; }

static double pct(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  if (v.empty()) return 0;
  double idx = p / 100.0 * (v.size() - 1); size_t lo = static_cast<size_t>(idx), hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

int main(int argc, char** argv) {
  std::string engine_path, dump_dir, label, profile = "opt";
  std::vector<std::string> plugins;
  std::map<std::string, std::string> shape_over, input_files;
  int iters = 300, warmup = 30, warmup_ms = 1500; bool graph = false; unsigned seed = 1; float scale = 0.5f;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* n) -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", n); std::exit(1); } return argv[++i]; };
    if (a == "--engine") engine_path = need("--engine");
    else if (a == "--plugins") plugins.push_back(need("--plugins"));
    else if (a == "--iters") iters = std::atoi(need("--iters").c_str());
    else if (a == "--warmup") warmup = std::atoi(need("--warmup").c_str());
    else if (a == "--warmup-ms") warmup_ms = std::atoi(need("--warmup-ms").c_str());
    else if (a == "--profile") profile = need("--profile");
    else if (a == "--shape" || a == "--input") {
      std::string kv = need(a.c_str()); auto p = kv.find('='); if (p == std::string::npos) { std::fprintf(stderr, "%s NAME=VALUE\n", a.c_str()); return 1; }
      (a == "--shape" ? shape_over : input_files)[kv.substr(0, p)] = kv.substr(p + 1);
    }
    else if (a == "--seed") seed = std::atoi(need("--seed").c_str());
    else if (a == "--scale") scale = static_cast<float>(std::atof(need("--scale").c_str()));
    else if (a == "--graph") graph = true;
    else if (a == "--dump") dump_dir = need("--dump");
    else if (a == "--label") label = need("--label");
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
  }
  if (engine_path.empty()) { std::fprintf(stderr, "usage: trt_bench --engine FILE [options] (see header)\n"); return 1; }
  if (label.empty()) label = engine_path;

  std::ifstream f(engine_path, std::ios::binary);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", engine_path.c_str()); return 1; }
  std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

  Logger logger;
  initLibNvInferPlugins(&logger, "");   // TensorRT built-in plugins (e.g. EfficientNMS_TRT used by yolox-tiny)
  std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
  for (auto& p : plugins) {
    auto h = runtime->getPluginRegistry().loadLibrary(p.c_str());
    if (!h) { std::fprintf(stderr, "failed to load plugin library %s\n", p.c_str()); return 1; }
  }
  auto t_load0 = std::chrono::steady_clock::now();
  std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine) { std::fprintf(stderr, "deserializeCudaEngine failed for %s\n", engine_path.c_str()); return 1; }
  std::unique_ptr<IExecutionContext> ctx(engine->createExecutionContext());
  double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
  if (!ctx) { std::fprintf(stderr, "createExecutionContext failed\n"); return 1; }

  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  int nio = engine->getNbIOTensors();
  struct T { std::string name; bool input; DataType dt; Dims dims; size_t bytes; void* dev; std::vector<char> host; };
  std::vector<T> ts;
  std::mt19937 rng(seed); std::normal_distribution<float> nd(0.f, scale);
  for (int i = 0; i < nio; ++i) {
    const char* nm = engine->getIOTensorName(i);
    T t; t.name = nm; t.input = engine->getTensorIOMode(nm) == TensorIOMode::kINPUT; t.dt = engine->getTensorDataType(nm);
    if (t.input) {
      Dims d = engine->getTensorShape(nm);
      bool dyn = false; for (int k = 0; k < d.nbDims; ++k) dyn |= d.d[k] < 0;
      if (shape_over.count(t.name)) d = parse_dims(shape_over[t.name]);
      else if (dyn) {
        OptProfileSelector sel = profile == "min" ? OptProfileSelector::kMIN : profile == "max" ? OptProfileSelector::kMAX : OptProfileSelector::kOPT;
        d = engine->getProfileShape(nm, 0, sel);
      }
      if (!ctx->setInputShape(nm, d)) { std::fprintf(stderr, "setInputShape failed for %s %s\n", nm, dims_str(d).c_str()); return 1; }
      t.dims = d;
    }
    ts.push_back(std::move(t));
  }
  // output shapes are known after all input shapes are set
  for (auto& t : ts) {
    if (!t.input) t.dims = ctx->getTensorShape(t.name.c_str());
    t.bytes = static_cast<size_t>(std::max<int64_t>(volume(t.dims), 1)) * dtype_size(t.dt);
    CK(cudaMalloc(&t.dev, t.bytes));
    CK(cudaMemset(t.dev, 0, t.bytes));
    if (t.input) {
      t.host.assign(t.bytes, 0);
      if (input_files.count(t.name)) {
        std::ifstream in(input_files[t.name], std::ios::binary);
        if (!in) { std::fprintf(stderr, "cannot read %s\n", input_files[t.name].c_str()); return 1; }
        in.read(t.host.data(), static_cast<std::streamsize>(t.bytes));
        if (static_cast<size_t>(in.gcount()) != t.bytes) { std::fprintf(stderr, "%s: %zd bytes read, %zu expected\n", input_files[t.name].c_str(), static_cast<ssize_t>(in.gcount()), t.bytes); return 1; }
      } else if (t.dt == DataType::kFLOAT) {
        float* p = reinterpret_cast<float*>(t.host.data()); for (size_t k = 0; k < t.bytes / 4; ++k) p[k] = nd(rng);
      } else if (t.dt == DataType::kHALF) {
        uint16_t* p = reinterpret_cast<uint16_t*>(t.host.data()); for (size_t k = 0; k < t.bytes / 2; ++k) p[k] = float_to_half(nd(rng));
      } else if (t.dt == DataType::kBOOL) {
        std::fill(t.host.begin(), t.host.end(), 1);
      }
      CK(cudaMemcpy(t.dev, t.host.data(), t.bytes, cudaMemcpyHostToDevice));
    }
    if (!ctx->setTensorAddress(t.name.c_str(), t.dev)) { std::fprintf(stderr, "setTensorAddress failed for %s\n", t.name.c_str()); return 1; }
  }

  cudaStream_t stream; CK(cudaStreamCreate(&stream));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  auto run_once = [&]() -> bool { return ctx->enqueueV3(stream); };
  if (!run_once()) { std::fprintf(stderr, "enqueueV3 failed on the first call\n"); return 3; }
  CK(cudaStreamSynchronize(stream));
  CK(cudaGetLastError());

  cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
  if (graph) {
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    bool ok = run_once();
    CK(cudaStreamEndCapture(stream, &g));
    if (!ok) { std::fprintf(stderr, "enqueueV3 failed during graph capture\n"); return 3; }
    CK(cudaGraphInstantiate(&ge, g, 0));
  }
  auto submit = [&]() { if (graph) CK(cudaGraphLaunch(ge, stream)); else if (!run_once()) { std::fprintf(stderr, "enqueueV3 failed\n"); std::exit(3); } };

  for (int i = 0; i < warmup; ++i) submit();
  CK(cudaStreamSynchronize(stream));
  auto tw = std::chrono::steady_clock::now();            // spin the GPU up out of its idle clock state
  while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count() < warmup_ms) { submit(); CK(cudaStreamSynchronize(stream)); }

  std::vector<double> gpu_ms, host_ms;
  for (int i = 0; i < iters; ++i) {
    auto h0 = std::chrono::steady_clock::now();
    CK(cudaEventRecord(e0, stream)); submit(); CK(cudaEventRecord(e1, stream)); CK(cudaEventSynchronize(e1));
    auto h1 = std::chrono::steady_clock::now();
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    gpu_ms.push_back(ms); host_ms.push_back(std::chrono::duration<double, std::milli>(h1 - h0).count());
  }
  // back-to-back throughput: N launches, one pair of events
  int tp_n = std::max(10, iters / 3);
  CK(cudaEventRecord(e0, stream)); for (int i = 0; i < tp_n; ++i) submit(); CK(cudaEventRecord(e1, stream)); CK(cudaEventSynchronize(e1));
  float tp_ms; CK(cudaEventElapsedTime(&tp_ms, e0, e1));

  double mean = 0; for (double v : gpu_ms) mean += v; mean /= gpu_ms.size();
  double hmean = 0; for (double v : host_ms) hmean += v; hmean /= host_ms.size();

  std::printf("engine     : %s (%.1f MiB, deserialize+context %.0f ms)\n", engine_path.c_str(), blob.size() / 1048576.0, load_ms);
  std::printf("device     : %s sm_%d%d, TensorRT %d.%d.%d.%d, mode %s, profile %s\n", prop.name, prop.major, prop.minor,
              NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH, NV_TENSORRT_BUILD, graph ? "cuda-graph" : "enqueueV3", profile.c_str());
  for (auto& t : ts) std::printf("  %-6s %-30s %-8s [%s]\n", t.input ? "input" : "output", t.name.c_str(), dtype_name(t.dt), dims_str(t.dims, ',').c_str());
  std::printf("gpu latency: mean %.3f  median %.3f  p5 %.3f  p95 %.3f  p99 %.3f  min %.3f  max %.3f ms (n=%d)\n", mean, pct(gpu_ms, 50), pct(gpu_ms, 5),
              pct(gpu_ms, 95), pct(gpu_ms, 99), pct(gpu_ms, 0), pct(gpu_ms, 100), iters);
  std::printf("host latency (enqueue+sync): mean %.3f  median %.3f ms; back-to-back %.3f ms/iter => %.1f it/s\n", hmean, pct(host_ms, 50), tp_ms / tp_n, 1000.0 * tp_n / tp_ms);

  // outputs: finite check
  bool all_finite = true;
  if (!dump_dir.empty()) { std::string cmd = "mkdir -p '" + dump_dir + "'"; if (std::system(cmd.c_str()) != 0) return 1; }
  std::ofstream man; if (!dump_dir.empty()) man.open(dump_dir + "/manifest.tsv");
  for (auto& t : ts) {
    std::vector<char> h(t.bytes);
    CK(cudaMemcpy(h.data(), t.dev, t.bytes, cudaMemcpyDeviceToHost));
    if (!t.input) {
      size_t n = t.bytes / dtype_size(t.dt); double mn = 1e300, mx = -1e300, sum = 0; size_t bad = 0;
      for (size_t k = 0; k < n; ++k) {
        double v = t.dt == DataType::kFLOAT ? reinterpret_cast<float*>(h.data())[k] : t.dt == DataType::kHALF ? half_to_float(reinterpret_cast<uint16_t*>(h.data())[k])
                 : t.dt == DataType::kINT32 ? reinterpret_cast<int32_t*>(h.data())[k] : t.dt == DataType::kINT64 ? static_cast<double>(reinterpret_cast<int64_t*>(h.data())[k])
                 : t.dt == DataType::kBOOL || t.dt == DataType::kUINT8 ? reinterpret_cast<uint8_t*>(h.data())[k] : t.dt == DataType::kINT8 ? reinterpret_cast<int8_t*>(h.data())[k] : 0.0;
        if (!std::isfinite(v)) { ++bad; continue; }
        mn = std::min(mn, v); mx = std::max(mx, v); sum += v;
      }
      std::printf("  out %-26s min %.4g max %.4g mean %.4g non-finite %zu / %zu\n", t.name.c_str(), mn, mx, n ? sum / n : 0.0, bad, n);
      all_finite &= (bad == 0);
    }
    if (!dump_dir.empty()) {
      std::string fn = dump_dir + "/" + t.name + ".bin"; std::ofstream o(fn, std::ios::binary); o.write(h.data(), h.size());
      man << t.name << '\t' << (t.input ? "input" : "output") << '\t' << dtype_name(t.dt) << '\t' << dims_str(t.dims) << '\t' << fn << '\n';
    }
  }
  std::printf("BENCH label=%s mode=%s profile=%s iters=%d mean_ms=%.4f median_ms=%.4f p95_ms=%.4f p99_ms=%.4f min_ms=%.4f host_mean_ms=%.4f b2b_ms=%.4f engine_mib=%.2f finite=%d gpu=\"%s\" trt=%d.%d.%d.%d\n",
              label.c_str(), graph ? "graph" : "enqueue", profile.c_str(), iters, mean, pct(gpu_ms, 50), pct(gpu_ms, 95), pct(gpu_ms, 99), pct(gpu_ms, 0), hmean,
              tp_ms / tp_n, blob.size() / 1048576.0, all_finite ? 1 : 0, prop.name, NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH, NV_TENSORRT_BUILD);
  return all_finite ? 0 : 4;
}
