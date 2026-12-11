// E6: public CUB tuning API (CCCL 3.5) on sm_86: does a custom policy selector take effect, and what happens
// with out-of-range policies. DeviceReduce::Sum over int32 so the result is exact.
#include <cub/device/device_reduce.cuh>
#include <cuda/std/execution>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

template <int T, int I, int V, cub::BlockReduceAlgorithm A = cub::BLOCK_REDUCE_WARP_REDUCTIONS, cub::CacheLoadModifier L = cub::LOAD_LDG>
struct sel {
  __host__ __device__ constexpr cub::ReducePolicy operator()(cuda::compute_capability) const
  {
    return cub::ReducePolicy{cub::ReducePassPolicy{T, I, V, A, L}, cub::ReducePassPolicy{T, I, V, A, L}};
  }
};

// Slow policy only when the selector is asked about compute capability 8.6, the default-like one otherwise.
struct sel_only86 {
  __host__ __device__ constexpr cub::ReducePolicy operator()(cuda::compute_capability cc) const
  {
    if (cc >= cuda::compute_capability{8, 6} && cc < cuda::compute_capability{8, 7})
      return sel<64, 1, 1>{}(cc);
    return sel<256, 16, 4>{}(cc);
  }
};

static int* d_in; static int* d_out; static long long expect; static int n;

template <class Sel>
static cudaError_t run(Sel)
{
  return cub::DeviceReduce::Sum(d_in, d_out, n, cuda::std::execution::env{cuda::execution::tune(Sel{})});
}
static cudaError_t run_default() { return cub::DeviceReduce::Sum(d_in, d_out, n); }
static void* d_tmp = nullptr; static size_t tmp_bytes = 0;
static cudaError_t run_classic() { return cub::DeviceReduce::Sum(d_tmp, tmp_bytes, d_in, d_out, n); }

static bool check(const char* name, cudaError_t ret)
{
  cudaError_t sync = cudaDeviceSynchronize();
  cudaError_t last = cudaGetLastError();
  int got = 0; CK(cudaMemcpy(&got, d_out, 4, cudaMemcpyDeviceToHost));
  bool ok = (ret == cudaSuccess && sync == cudaSuccess && got == expect);
  if (!ok)
    printf("  %-34s returned %s, sync %s, last %s, sum %d (expected %lld)\n", name, cudaGetErrorString(ret),
           cudaGetErrorString(sync), cudaGetErrorString(last), got, expect);
  return ok;
}

static float med(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv)
{
  n = argc > 1 ? atoi(argv[1]) : (1 << 26);
  std::vector<int> h(n); expect = 0;
  for (int i = 0; i < n; i++) { h[i] = i % 4; expect += h[i]; }
  CK(cudaMalloc(&d_in, (size_t)n * 4)); CK(cudaMalloc(&d_out, 4));
  CK(cudaMemcpy(d_in, h.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  printf("# n = %d int32, CCCL %d\n", n, CCCL_VERSION);
  CK(cub::DeviceReduce::Sum(nullptr, tmp_bytes, d_in, d_out, n)); CK(cudaMalloc(&d_tmp, tmp_bytes));
#ifdef BT
  CK(cudaMemset(d_out, 0, 4));
  cudaError_t r = run(sel<BT, BI, BV>{});
  bool ok = check("policy", r);
  printf("  -> %s\n", ok ? "correct sum" : "FAILED (see line above)");
  return 0;
#else
  struct V { const char* name; cudaError_t (*f)(); };
  V vs[] = {
    {"classic two-phase, preallocated", run_classic},
    {"default (no tune)", run_default},
    {"tune 256x16 vec4 (= sm_86 default)", [] { return run(sel<256, 16, 4>{}); }},
    {"tune 128x8 vec4", [] { return run(sel<128, 8, 4>{}); }},
    {"tune 512x16 vec4", [] { return run(sel<512, 16, 4>{}); }},
    {"tune 1024x32 vec4", [] { return run(sel<1024, 32, 4>{}); }},
    {"tune 256x16 vec1 raking LOAD_DEFAULT", [] { return run(sel<256, 16, 1, cub::BLOCK_REDUCE_RAKING, cub::LOAD_DEFAULT>{}); }},
    {"tune 64x1 vec1", [] { return run(sel<64, 1, 1>{}); }},
    {"selector slow only for cc 8.6", [] { return run(sel_only86{}); }},
  };
  const int nv = sizeof(vs) / sizeof(vs[0]);
  for (int i = 0; i < nv; i++) { CK(cudaMemset(d_out, 0, 4)); if (!check(vs[i].name, vs[i].f())) return 1; }
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1) {  // keep freed pool memory instead of returning it at every synchronization
      cudaMemPool_t pool; CK(cudaDeviceGetDefaultMemPool(&pool, 0));
      uint64_t thr = UINT64_MAX; CK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr));
      printf("== default memory pool release threshold set to UINT64_MAX\n");
    } else {
      printf("== default memory pool settings\n");
    }
    std::vector<float> t[16];
    for (int r = 0; r < 25; r++)
      for (int i = 0; i < nv; i++) {
        CK(cudaEventRecord(a)); CK(vs[i].f()); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); t[i].push_back(ms);
      }
    for (int i = 0; i < nv; i++)
      printf("  %-38s %7.3f ms  %6.1f GB/s  (%.2fx of classic)\n", vs[i].name, med(t[i]), n * 4.0 / (med(t[i]) * 1e6), med(t[i]) / med(t[0]));
  }
  return 0;
#endif
}
