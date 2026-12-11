// E10: cub::DeviceReduce::Sum determinism levels (CCCL 3.5) on sm_86.
// Part A: gpu_to_gpu promises the same bits on every GPU. Different GPUs pick different tuning policies
//         (e.g. sm_86: 224 threads x 6 items, sm_90: 224 x 13, sm_60: 256 x 16, all raking). We force those
//         policies on one GPU with cuda::execution::tune and compare the bits.
// Part B: special values (Inf, NaN, overflow, signed zero) under gpu_to_gpu, run_to_run and not_guaranteed.
#include <cub/device/device_reduce.cuh>
#include <cuda/std/execution>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

namespace ex = cuda::execution;

template <int T, int I, int V = 1, cub::BlockReduceAlgorithm A = cub::BLOCK_REDUCE_RAKING, cub::CacheLoadModifier L = cub::LOAD_DEFAULT>
struct sel {
  __host__ __device__ constexpr cub::ReducePolicy operator()(cuda::compute_capability) const
  {
    return cub::ReducePolicy{cub::ReducePassPolicy{T, I, V, A, L}, cub::ReducePassPolicy{T, I, V, A, L}};
  }
};

template <class F> static uint64_t bits(F f) { uint64_t b = 0; memcpy(&b, &f, sizeof(F)); return b; }

template <class F>
struct Runner {
  F* d_in; F* d_out; int n;
  template <class Env> F run(const Env& env)
  {
    CK(cub::DeviceReduce::Sum(d_in, d_out, n, env)); CK(cudaDeviceSynchronize());
    F r; CK(cudaMemcpy(&r, d_out, sizeof(F), cudaMemcpyDeviceToHost)); return r;
  }
  F g2g()                    { return run(cuda::std::execution::env{ex::require(ex::determinism::gpu_to_gpu)}); }
  template <class S> F g2g(S){ return run(cuda::std::execution::env{ex::require(ex::determinism::gpu_to_gpu), ex::tune(S{})}); }
  F r2r()                    { return run(cuda::std::execution::env{ex::require(ex::determinism::run_to_run)}); }
  F ng()                     { return run(cuda::std::execution::env{ex::require(ex::determinism::not_guaranteed)}); }
};

template <class F>
static void policy_part(const char* name, const std::vector<F>& h)
{
  Runner<F> r; r.n = (int)h.size();
  CK(cudaMalloc(&r.d_in, h.size() * sizeof(F))); CK(cudaMalloc(&r.d_out, sizeof(F)));
  CK(cudaMemcpy(r.d_in, h.data(), h.size() * sizeof(F), cudaMemcpyHostToDevice));
  long double exact = 0; for (F x : h) exact += x;   // long double, only to show the error scale
  struct P { const char* name; F v; } ps[] = {
    {"default for this GPU", r.g2g()},
    {"224x6 raking (sm_86 table)", r.g2g(sel<224, 6>{})},
    {"224x13 raking (sm_90+ table)", r.g2g(sel<224, 13>{})},
    {"256x16 raking (sm_60 table)", r.g2g(sel<256, 16>{})},
    {"256x20 raking (pre-sm_60)", r.g2g(sel<256, 20>{})},
    {"64x1 raking", r.g2g(sel<64, 1>{})},
    {"512x4 raking", r.g2g(sel<512, 4>{})},
    {"256x16 vec4 warp-reductions LDG", r.g2g(sel<256, 16, 4, cub::BLOCK_REDUCE_WARP_REDUCTIONS, cub::LOAD_LDG>{})},
  };
  int distinct = 0; std::vector<uint64_t> seen;
  for (auto& p : ps) { uint64_t b = bits(p.v); bool f = false; for (auto s : seen) f |= (s == b); if (!f) { seen.push_back(b); distinct++; } }
  printf("\n[%s] n=%d, gpu_to_gpu results under different policies: %d distinct bit pattern(s)\n", name, r.n, distinct);
  for (auto& p : ps) printf("  %-34s %.17g  (0x%0*llx)  err vs long double %.3g\n", p.name, (double)p.v, (int)(2 * sizeof(F)),
                            (unsigned long long)bits(p.v), (double)((long double)p.v - exact));
  F a = r.g2g(), b = r.g2g();
  printf("  repeat default twice: %s\n", bits(a) == bits(b) ? "identical" : "DIFFERENT");
  cudaFree(r.d_in); cudaFree(r.d_out);
}

template <class F>
static void special_part(const char* name, std::vector<F> h)
{
  Runner<F> r; r.n = (int)h.size();
  CK(cudaMalloc(&r.d_in, h.size() * sizeof(F))); CK(cudaMalloc(&r.d_out, sizeof(F)));
  CK(cudaMemcpy(r.d_in, h.data(), h.size() * sizeof(F), cudaMemcpyHostToDevice));
  F a = r.g2g(), b = r.r2r(), c = r.ng();
  printf("  %-42s gpu_to_gpu %-12g run_to_run %-12g not_guaranteed %-12g\n", name, (double)a, (double)b, (double)c);
  if (h.size() && h[0] == 0 && std::signbit(h[0]))
    printf("  %-42s sign bit: gpu_to_gpu %d, run_to_run %d, not_guaranteed %d\n", "", std::signbit(a), std::signbit(b), std::signbit(c));
  cudaFree(r.d_in); cudaFree(r.d_out);
}

template <class F>
static void all_for(const char* tname)
{
  std::mt19937_64 g(42);
  std::uniform_real_distribution<double> u(-1, 1);
  std::uniform_int_distribution<int> ke(-40, 40);
  printf("\n======== %s ========\n", tname);
  { std::vector<F> h(1000000); for (auto& x : h) x = (F)u(g); policy_part<F>("uniform(-1,1)", h); }
  { std::vector<F> h(1000000); for (auto& x : h) x = (F)std::ldexp(u(g), ke(g)); policy_part<F>("U(-1,1)*2^k, k in [-40,40]", h); }
  { std::vector<F> h(12345); for (auto& x : h) x = (F)u(g); policy_part<F>("uniform(-1,1), n=12345", h); }
  { std::vector<F> h(1 << 25); for (auto& x : h) x = (F)std::ldexp(u(g), ke(g)); policy_part<F>("U(-1,1)*2^k, n=2^25", h); }
  { std::vector<F> h(300001); for (size_t i = 0; i < h.size(); i++) h[i] = (F)((i % 3 == 0) ? 1e30 : (i % 3 == 1) ? -1e30 : 1.0);
    policy_part<F>("+1e30, -1e30, +1 repeated", h); }

  printf("\n[%s special values]\n", tname);
  const F inf = std::numeric_limits<F>::infinity(), nan = std::numeric_limits<F>::quiet_NaN(), big = std::numeric_limits<F>::max();
  std::vector<F> base(100000); for (auto& x : base) x = (F)u(g);
  { auto h = base; h[777] = inf; special_part<F>("one +Inf among 1e5 values", h); }
  { auto h = base; h[777] = -inf; special_part<F>("one -Inf among 1e5 values", h); }
  { auto h = base; h[777] = inf; h[50000] = -inf; special_part<F>("+Inf and -Inf", h); }
  { auto h = base; h[777] = nan; special_part<F>("one NaN", h); }
  { std::vector<F> h(100000, big / 4); special_part<F>("1e5 x (max/4): overflows", h); }
  { std::vector<F> h(100000, -big / 4); special_part<F>("1e5 x (-max/4): overflows", h); }
  { std::vector<F> h = {big, big, -big}; special_part<F>("{max, max, -max} (exact sum = max)", h); }
  { std::vector<F> h(1000, (F)-0.0); special_part<F>("1000 x -0.0 (IEEE sum = -0.0)", h); }
  { std::vector<F> h = {(F)1e-30, (F)-1e-30, std::numeric_limits<F>::denorm_min()}; special_part<F>("{1e-30, -1e-30, min subnormal}", h); }
}

int main()
{
  cudaMemPool_t pool; CK(cudaDeviceGetDefaultMemPool(&pool, 0));
  uint64_t thr = UINT64_MAX; CK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s, cc %d.%d, CCCL %d\n", p.name, p.major, p.minor, CCCL_VERSION);
  all_for<float>("float");
  all_for<double>("double");
  return 0;
}
