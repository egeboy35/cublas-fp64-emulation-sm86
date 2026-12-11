// E9: cub::DeviceReduce with a device-resident problem size (cuda::args::deferred, new in CCCL 3.5).
// 1) exact int sums for many n, deferred vs host value; 2) float bits: deferred vs immediate under each determinism
// level; 3) the intended use: one CUDA graph, n changed on the device between replays.
#include <cub/device/device_reduce.cuh>
#include <cuda/std/execution>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
namespace ex = cuda::execution;
static const int NMAX = 1 << 24;

int main()
{
  printf("# CCCL %d\n", CCCL_VERSION);
  std::vector<int> hi(NMAX); std::vector<float> hf(NMAX); std::mt19937 g(3); std::uniform_real_distribution<float> u(-1, 1);
  for (int i = 0; i < NMAX; i++) { hi[i] = i % 5; hf[i] = u(g); }
  int *di, *dsum, *dn; float *df, *dfs; CK(cudaMalloc(&di, NMAX * 4)); CK(cudaMalloc(&df, NMAX * 4));
  CK(cudaMalloc(&dsum, 4)); CK(cudaMalloc(&dfs, 4)); CK(cudaMalloc(&dn, 4));
  CK(cudaMemcpy(di, hi.data(), NMAX * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(df, hf.data(), NMAX * 4, cudaMemcpyHostToDevice));
  std::vector<long long> pre(NMAX + 1, 0); for (int i = 0; i < NMAX; i++) pre[i + 1] = pre[i] + hi[i];

  const int ns[] = {0, 1, 2, 31, 32, 33, 255, 256, 257, 4095, 4096, 4097, 65535, 65536, 65537, 1000003, NMAX - 1, NMAX};
  printf("== 1) int32 Sum, deferred num_items (bounds<0, 2^24>) vs exact\n");
  int bad = 0;
  for (int n : ns) {
    CK(cudaMemcpy(dn, &n, 4, cudaMemcpyHostToDevice)); int r = -1; CK(cudaMemcpy(dsum, &r, 4, cudaMemcpyHostToDevice));
    cudaError_t e = cub::DeviceReduce::Sum(di, dsum, cuda::args::deferred{dn, cuda::args::bounds<0, NMAX>()});
    CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&r, dsum, 4, cudaMemcpyDeviceToHost));
    if (e || r != pre[n]) { bad++; printf("  n=%d status %d got %d expected %lld\n", n, (int)e, r, pre[n]); }
  }
  printf("  %d of %zu sizes wrong\n", bad, sizeof(ns) / sizeof(ns[0]));

  printf("== 2) float Sum bits, deferred vs immediate, same data\n");
  auto fsum = [&](auto nparam, auto env) { CK(cub::DeviceReduce::Sum(df, dfs, nparam, env)); CK(cudaDeviceSynchronize());
                                           float r; CK(cudaMemcpy(&r, dfs, 4, cudaMemcpyDeviceToHost)); return r; };
  int diff[3] = {0, 0, 0};
  for (int n : ns) {
    if (n == 0) continue;
    CK(cudaMemcpy(dn, &n, 4, cudaMemcpyHostToDevice));
    auto d = cuda::args::deferred{dn, cuda::args::bounds<0, NMAX>()};
    float a0 = fsum(n, ex::require(ex::determinism::run_to_run)),  b0 = fsum(d, ex::require(ex::determinism::run_to_run));
    float a1 = fsum(n, ex::require(ex::determinism::gpu_to_gpu)),  b1 = fsum(d, ex::require(ex::determinism::gpu_to_gpu));
    float a2 = fsum(n, ex::require(ex::determinism::not_guaranteed)), b2 = fsum(d, ex::require(ex::determinism::not_guaranteed));
    if (memcmp(&a0, &b0, 4)) { diff[0]++; if (diff[0] <= 3) printf("  run_to_run n=%d immediate %.9g deferred %.9g\n", n, a0, b0); }
    if (memcmp(&a1, &b1, 4)) { diff[1]++; if (diff[1] <= 3) printf("  gpu_to_gpu n=%d immediate %.9g deferred %.9g\n", n, a1, b1); }
    if (fabsf(a2 - b2) > 1e-3f * (1 + fabsf(a2))) { diff[2]++; printf("  not_guaranteed n=%d immediate %.9g deferred %.9g\n", n, a2, b2); }
  }
  printf("  sizes where deferred bits differ from immediate: run_to_run %d, gpu_to_gpu %d, not_guaranteed (beyond 1e-3) %d\n", diff[0], diff[1], diff[2]);

  printf("== 3) one CUDA graph, n changed on the device between replays\n");
  cudaStream_t s; CK(cudaStreamCreate(&s));
  void* tmp = nullptr; size_t tb = 0;
  auto d = cuda::args::deferred{dn, cuda::args::bounds<0, NMAX>()};
  CK(cub::DeviceReduce::Sum(tmp, tb, di, dsum, d, s));
  CK(cudaMalloc(&tmp, tb));
  printf("  temp storage for bound 2^24: %zu bytes\n", tb);
  int n0 = 1000; CK(cudaMemcpy(dn, &n0, 4, cudaMemcpyHostToDevice));
  cudaGraph_t gr; cudaGraphExec_t ge;
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  CK(cub::DeviceReduce::Sum(tmp, tb, di, dsum, d, s));
  CK(cudaStreamEndCapture(s, &gr)); CK(cudaGraphInstantiate(&ge, gr, 0));
  int gbad = 0;
  for (int n : ns) {
    CK(cudaMemcpy(dn, &n, 4, cudaMemcpyHostToDevice)); int r = -1; CK(cudaMemcpy(dsum, &r, 4, cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(&r, dsum, 4, cudaMemcpyDeviceToHost));
    if (r != pre[n]) { gbad++; printf("  replay n=%d got %d expected %lld\n", n, r, pre[n]); }
  }
  printf("  %d of %zu replays wrong\n", gbad, sizeof(ns) / sizeof(ns[0]));
  return 0;
}
