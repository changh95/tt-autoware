// trt_probe.cpp - TensorRT sanity check on the local GPU, used by scripts/autoware/probe_image.sh.
// Build: g++ -std=c++17 trt_probe.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lcudart -ldl -o trt_probe
// Run:   trt_probe [--fp16] [plugin_lib.so]
// 1. builds a tiny network (1x1 conv 8->8 with weights 2*I and bias 1, then ReLU) with the TensorRT builder,
//    serializes, deserializes, runs it and compares against relu(2x+1)  => proves the builder/runtime work on this GPU;
// 2. optionally loads a TensorRT plugin library (e.g. Autoware's libautoware_tensorrt_plugins.so) through
//    IPluginRegistry::loadLibrary and lists the plugin creators it registered.
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace nvinfer1;

struct Logger : ILogger {
  void log(Severity s, const char* m) noexcept override {
    if (s <= Severity::kWARNING) std::fprintf(stderr, "[TRT %d] %s\n", static_cast<int>(s), m);
  }
};

int main(int argc, char** argv) {
  bool fp16 = false;
  const char* plugin_lib = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--fp16")) fp16 = true; else plugin_lib = argv[i];
  }
  Logger lg;
  std::printf("getInferLibVersion=%d\n", getInferLibVersion());
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("no CUDA device\n"); return 1; }
  std::printf("device=\"%s\" cc=%d.%d precision=%s\n", prop.name, prop.major, prop.minor, fp16 ? "fp16" : "fp32");

  std::unique_ptr<IBuilder> builder(createInferBuilder(lg));
  std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(0));
  ITensor* in = net->addInput("x", DataType::kFLOAT, Dims4{1, 8, 16, 16});
  std::vector<float> w(64, 0.f), b(8, 1.f);
  for (int i = 0; i < 8; ++i) w[i * 8 + i] = 2.f;
  IConvolutionLayer* conv = net->addConvolutionNd(*in, 8, DimsHW{1, 1}, Weights{DataType::kFLOAT, w.data(), 64},
                                                  Weights{DataType::kFLOAT, b.data(), 8});
  IActivationLayer* act = net->addActivation(*conv->getOutput(0), ActivationType::kRELU);
  act->getOutput(0)->setName("y");
  net->markOutput(*act->getOutput(0));
  std::unique_ptr<IBuilderConfig> cfg(builder->createBuilderConfig());
  cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 256u << 20);
  if (fp16) cfg->setFlag(BuilderFlag::kFP16);
  auto t0 = std::chrono::steady_clock::now();
  std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*net, *cfg));
  if (!plan) { std::printf("engine build FAILED\n"); return 2; }
  double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("engine built: %zu bytes in %.2f s\n", plan->size(), build_s);

  std::unique_ptr<IRuntime> rt(createInferRuntime(lg));
  std::unique_ptr<ICudaEngine> eng(rt->deserializeCudaEngine(plan->data(), plan->size()));
  if (!eng) { std::printf("deserialize FAILED\n"); return 3; }
  std::unique_ptr<IExecutionContext> ctx(eng->createExecutionContext());
  const size_t n = 8 * 16 * 16;
  std::vector<float> hx(n), hy(n, -1.f);
  for (size_t i = 0; i < n; ++i) hx[i] = float(int(i % 17) - 8) * 0.5f;
  void *dx = nullptr, *dy = nullptr;
  cudaMalloc(&dx, n * 4); cudaMalloc(&dy, n * 4);
  cudaMemcpy(dx, hx.data(), n * 4, cudaMemcpyHostToDevice);
  ctx->setTensorAddress("x", dx); ctx->setTensorAddress("y", dy);
  cudaStream_t s; cudaStreamCreate(&s);
  bool ok = ctx->enqueueV3(s);
  cudaStreamSynchronize(s);
  cudaMemcpy(hy.data(), dy, n * 4, cudaMemcpyDeviceToHost);
  double max_err = 0;
  for (size_t i = 0; i < n; ++i) max_err = std::fmax(max_err, std::fabs(hy[i] - std::fmax(0.f, 2.f * hx[i] + 1.f)));
  bool pass = ok && max_err < (fp16 ? 1e-2 : 1e-5);
  std::printf("enqueueV3=%d max_abs_err=%.3g => %s\n", int(ok), max_err, pass ? "PASS" : "FAIL");

  if (plugin_lib) {
    IPluginRegistry& reg = rt->getPluginRegistry();
    IPluginRegistry::PluginLibraryHandle h = reg.loadLibrary(plugin_lib);
    std::printf("loadLibrary(%s) => %s\n", plugin_lib, h ? "ok" : "FAILED");
    int32_t nc = 0;
    IPluginCreatorInterface* const* cs = reg.getAllCreators(&nc);
    std::printf("registered plugin creators: %d\n", nc);
    for (int32_t i = 0; i < nc; ++i) {
      const char* id = cs[i]->getInterfaceInfo().kind;
      const char* name = "?";
      if (!std::strcmp(id, "PLUGIN CREATOR_V3ONE")) name = static_cast<IPluginCreatorV3One*>(cs[i])->getPluginName();
      else if (!std::strcmp(id, "PLUGIN CREATOR_V1")) name = static_cast<IPluginCreator*>(cs[i])->getPluginName();
      std::printf("  creator[%d] %s (%s)\n", i, name, id);
    }
    if (!h) pass = false;
  }
  cudaFree(dx); cudaFree(dy); cudaStreamDestroy(s);
  return pass ? 0 : 4;
}
