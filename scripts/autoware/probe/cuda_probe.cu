// cuda_probe.cu - minimal "is the GPU usable for compute" check, used by scripts/autoware/probe_image.sh.
// Build: nvcc -O2 -gencode arch=compute_120,code=sm_120 cuda_probe.cu -o cuda_probe   (native Blackwell SASS)
//        nvcc -O2 -gencode arch=compute_90,code=compute_90 cuda_probe.cu -o cuda_probe_ptx (PTX only -> driver JIT)
// Prints the device, the SASS architecture the kernel actually runs as (binaryVersion) and verifies a SAXPY result.
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); return 1; } } while (0)

__global__ void saxpy(int n, float a, const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
  int n_dev = 0, drv = 0, rt = 0;
  CK(cudaGetDeviceCount(&n_dev));
  CK(cudaDriverGetVersion(&drv));
  CK(cudaRuntimeGetVersion(&rt));
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  std::printf("devices=%d name=\"%s\" cc=%d.%d mem=%.1fGiB driver_api=%d runtime=%d\n", n_dev, p.name, p.major, p.minor,
              p.totalGlobalMem / 1073741824.0, drv, rt);
  cudaFuncAttributes fa;
  CK(cudaFuncGetAttributes(&fa, saxpy));
  std::printf("kernel binaryVersion=%d ptxVersion=%d\n", fa.binaryVersion, fa.ptxVersion);
  const int n = 1 << 20;
  std::vector<float> hx(n), hy(n);
  for (int i = 0; i < n; ++i) { hx[i] = float(i % 100); hy[i] = 1.0f; }
  float *dx = nullptr, *dy = nullptr;
  CK(cudaMalloc(&dx, n * sizeof(float)));
  CK(cudaMalloc(&dy, n * sizeof(float)));
  CK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, dx, dy);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; ++i) if (hy[i] != 2.0f * hx[i] + 1.0f) ++bad;
  std::printf("saxpy n=%d mismatches=%d => %s\n", n, bad, bad == 0 ? "PASS" : "FAIL");
  cudaFree(dx); cudaFree(dy);
  return bad == 0 ? 0 : 2;
}
