// trt_build.cpp - minimal trtexec --onnx --saveEngine replacement (the Autoware image ships no trtexec).
// Used for diagnosis experiments (precision flags, TF32 on/off, plugin libraries) outside the Autoware nodes; the production engines are
// built by the nodes themselves (see scripts/autoware/build_trt_engines.sh).
//
// Build: g++ -std=c++17 -O2 trt_build.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lnvinfer_plugin -lnvonnxparser -lcudart -ldl -o trt_build
// Usage: trt_build --onnx MODEL.onnx --engine OUT.engine [--fp16] [--bf16] [--no-tf32] [--plugins LIB.so]...
//                  [--workspace-mib 1024] [--shape NAME=MIN:OPT:MAX (each AxBxC)]... [--verbose]
//   dynamic ONNX input dims without a --shape entry are replaced by 1.
// Prints "BUILD onnx=... engine=... seconds=... bytes=..." on success.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace nvinfer1;

static bool g_verbose = false;
struct Logger : ILogger {
  void log(Severity s, const char* m) noexcept override {
    if (s <= (g_verbose ? Severity::kVERBOSE : Severity::kWARNING)) std::fprintf(stderr, "[TRT %d] %s\n", static_cast<int>(s), m);
  }
};

static Dims parse_dims(const std::string& s) {
  Dims d{}; d.nbDims = 0; std::stringstream ss(s); std::string t;
  while (std::getline(ss, t, 'x')) d.d[d.nbDims++] = std::atoi(t.c_str());
  return d;
}

int main(int argc, char** argv) {
  std::string onnx, out; bool fp16 = false, bf16 = false, tf32 = true; size_t ws = 1024;
  std::vector<std::string> plugins; std::map<std::string, std::string> shapes;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(1); } return argv[++i]; };
    if (a == "--onnx") onnx = need();
    else if (a == "--engine") out = need();
    else if (a == "--fp16") fp16 = true;
    else if (a == "--bf16") bf16 = true;
    else if (a == "--no-tf32") tf32 = false;
    else if (a == "--plugins") plugins.push_back(need());
    else if (a == "--workspace-mib") ws = std::atoi(need().c_str());
    else if (a == "--verbose") g_verbose = true;
    else if (a == "--shape") { std::string kv = need(); auto p = kv.find('='); shapes[kv.substr(0, p)] = kv.substr(p + 1); }
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
  }
  if (onnx.empty() || out.empty()) { std::fprintf(stderr, "usage: trt_build --onnx M.onnx --engine OUT [options] (see header)\n"); return 1; }

  Logger logger;
  initLibNvInferPlugins(&logger, "");   // TensorRT built-in plugins (EfficientNMS_TRT, ...)
  std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
  for (auto& p : plugins) if (!builder->getPluginRegistry().loadLibrary(p.c_str())) { std::fprintf(stderr, "cannot load plugin library %s\n", p.c_str()); return 1; }
  std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(0));
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, logger));
  if (!parser->parseFromFile(onnx.c_str(), static_cast<int>(g_verbose ? ILogger::Severity::kVERBOSE : ILogger::Severity::kWARNING))) {
    for (int i = 0; i < parser->getNbErrors(); ++i) std::fprintf(stderr, "ONNX parser: %s\n", parser->getError(i)->desc());
    return 1;
  }
  std::unique_ptr<IBuilderConfig> cfg(builder->createBuilderConfig());
  cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, ws << 20);
  if (fp16) cfg->setFlag(BuilderFlag::kFP16);
  if (bf16) cfg->setFlag(BuilderFlag::kBF16);
  if (!tf32) cfg->clearFlag(BuilderFlag::kTF32);
  IOptimizationProfile* prof = builder->createOptimizationProfile();
  bool need_prof = false;
  for (int i = 0; i < net->getNbInputs(); ++i) {
    ITensor* t = net->getInput(i); Dims d = t->getDimensions(); bool dyn = false;
    for (int k = 0; k < d.nbDims; ++k) dyn |= d.d[k] < 0;
    if (!dyn) continue;
    need_prof = true;
    Dims mn = d, op = d, mx = d;
    auto it = shapes.find(t->getName());
    if (it != shapes.end()) {
      std::string v = it->second; size_t a = v.find(':'), b = v.rfind(':');
      mn = parse_dims(v.substr(0, a)); op = parse_dims(v.substr(a + 1, b - a - 1)); mx = parse_dims(v.substr(b + 1));
    } else {
      for (int k = 0; k < d.nbDims; ++k) if (d.d[k] < 0) mn.d[k] = op.d[k] = mx.d[k] = 1;
    }
    prof->setDimensions(t->getName(), OptProfileSelector::kMIN, mn);
    prof->setDimensions(t->getName(), OptProfileSelector::kOPT, op);
    prof->setDimensions(t->getName(), OptProfileSelector::kMAX, mx);
  }
  if (need_prof) cfg->addOptimizationProfile(prof);

  auto t0 = std::chrono::steady_clock::now();
  std::unique_ptr<IHostMemory> blob(builder->buildSerializedNetwork(*net, *cfg));
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!blob) { std::fprintf(stderr, "buildSerializedNetwork failed\n"); return 3; }
  std::ofstream o(out, std::ios::binary); o.write(static_cast<const char*>(blob->data()), static_cast<std::streamsize>(blob->size()));
  std::printf("BUILD onnx=%s engine=%s fp16=%d bf16=%d tf32=%d seconds=%.2f bytes=%zu\n", onnx.c_str(), out.c_str(), fp16, bf16, tf32, sec, blob->size());
  return 0;
}
