// E6c: cost of a 5 KiB cudaMallocAsync/cudaFreeAsync pair from the default pool when the stream is synchronized
// between iterations, with the default release threshold (0) and with UINT64_MAX. No CUB involved.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)

__global__ void touch(char* p) { p[threadIdx.x] = 1; }

int main()
{
  using clk = std::chrono::steady_clock;
  cudaStream_t s; CK(cudaStreamCreate(&s));
  cudaMemPool_t pool; CK(cudaDeviceGetDefaultMemPool(&pool, 0));
  for (int pass = 0; pass < 2; pass++) {
    uint64_t thr = pass ? UINT64_MAX : 0;
    CK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr));
    for (int sync_each = 1; sync_each >= 0; sync_each--) {
      std::vector<double> t;
      for (int r = 0; r < 30; r++) {
        auto t0 = clk::now();
        void* p; CK(cudaMallocAsync(&p, 5119, s)); touch<<<1, 32, 0, s>>>((char*)p); CK(cudaFreeAsync(p, s));
        if (sync_each) CK(cudaStreamSynchronize(s));
        t.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
      }
      CK(cudaStreamSynchronize(s));
      std::sort(t.begin(), t.end());
      printf("release threshold %-10s %-22s median %.3f ms per alloc+kernel+free\n", pass ? "UINT64_MAX" : "0",
             sync_each ? "sync every iteration" : "no sync (host time)", t[t.size() / 2]);
    }
  }
  return 0;
}
