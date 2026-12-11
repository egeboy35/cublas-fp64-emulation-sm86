// E6b: cost of the CUB single-call (environment) API vs the classic two-phase API with preallocated temp storage.
// Host wall time per call, measured (a) with a synchronize after every call and (b) for 100 calls back to back.
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

using clk = std::chrono::steady_clock;
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

template <class F>
static void measure(const char* name, F f, double* out_sync, double* out_batch)
{
  for (int w = 0; w < 3; w++) { CK(f()); CK(cudaDeviceSynchronize()); }
  std::vector<double> s;
  for (int r = 0; r < 25; r++) {
    auto t0 = clk::now(); CK(f()); CK(cudaDeviceSynchronize());
    s.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
  }
  std::vector<double> b;
  for (int r = 0; r < 5; r++) {
    auto t0 = clk::now();
    for (int i = 0; i < 100; i++) CK(f());
    CK(cudaDeviceSynchronize());
    b.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count() / 100);
  }
  *out_sync = med(s); *out_batch = med(b);
  printf("    %-34s sync each call %8.3f ms | 100 calls back to back %8.3f ms/call\n", name, *out_sync, *out_batch);
}

int main()
{
  const int sizes[] = {1 << 20, 1 << 24, 1 << 26};
  int* d_in; int* d_out; int* d_scan;
  CK(cudaMalloc(&d_in, (size_t)(1 << 26) * 4)); CK(cudaMalloc(&d_out, 4)); CK(cudaMalloc(&d_scan, (size_t)(1 << 26) * 4));
  CK(cudaMemset(d_in, 1, (size_t)(1 << 26) * 4));
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1) {
      cudaMemPool_t pool; CK(cudaDeviceGetDefaultMemPool(&pool, 0));
      uint64_t thr = UINT64_MAX; CK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr));
    }
    printf("== %s\n", pass ? "default pool release threshold = UINT64_MAX" : "default pool settings");
    for (int n : sizes) {
      size_t rb = 0, sb = 0;
      CK(cub::DeviceReduce::Sum(nullptr, rb, d_in, d_out, n));
      CK(cub::DeviceScan::ExclusiveSum(nullptr, sb, d_in, d_scan, n));
      void *rt, *st; CK(cudaMalloc(&rt, rb)); CK(cudaMalloc(&st, sb));
      printf("  n = %d (reduce temp %zu B, scan temp %zu B)\n", n, rb, sb);
      double a, b, c, d;
      measure("Reduce::Sum two-phase", [&] { return cub::DeviceReduce::Sum(rt, rb, d_in, d_out, n); }, &a, &b);
      measure("Reduce::Sum single-call", [&] { return cub::DeviceReduce::Sum(d_in, d_out, n); }, &c, &d);
      printf("    single-call / two-phase: %.2fx with sync, %.2fx back to back\n", c / a, d / b);
      measure("Scan::ExclusiveSum two-phase", [&] { return cub::DeviceScan::ExclusiveSum(st, sb, d_in, d_scan, n); }, &a, &b);
      measure("Scan::ExclusiveSum single-call", [&] { return cub::DeviceScan::ExclusiveSum(d_in, d_scan, n); }, &c, &d);
      printf("    single-call / two-phase: %.2fx with sync, %.2fx back to back\n", c / a, d / b);
      CK(cudaFree(rt)); CK(cudaFree(st));
    }
  }
  return 0;
}
