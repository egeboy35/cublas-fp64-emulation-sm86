// cub::DeviceTopK (Max/Min x Keys/Pairs, the supported unordered non-deterministic configuration) against a host
// reference: the output keys must be a top-k multiset (ties at the k-th key may be any subset) and every output pair
// (key, value=index) must be an input pair, with no index repeated.
#include <cub/device/device_topk.cuh>
#include <cuda/execution.determinism.h>
#include <cuda/execution.output_ordering.h>
#include <cuda/execution.require.h>
#include <cuda/execution.tie_break.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

long g_runs = 0, g_fail = 0;

template <class K>
void run(const char* tname, int mode, size_t n, size_t k, int dist, uint64_t seed)
{
  // mode: 0 MaxKeys, 1 MinKeys, 2 MaxPairs, 3 MinPairs
  std::mt19937_64 rng(seed);
  std::vector<K> keys(n);
  for (size_t i = 0; i < n; ++i)
  {
    uint64_t r = rng();
    switch (dist)
    {
      case 0: if constexpr (std::is_floating_point_v<K>) keys[i] = (K) ((double) (int64_t) (r >> 11) / 1e9 - 4.6e3); else keys[i] = (K) r; break;
      case 1: keys[i] = (K) (r % 3); if constexpr (std::is_floating_point_v<K>) if (keys[i] == 0 && (r & 64)) keys[i] = (K) -0.0; break;
      case 2: keys[i] = (K) 5; break;
      case 3: keys[i] = (K) (i % 1000); break; // ascending sawtooth
      default: keys[i] = (K) ((n - i) % 997); break;
    }
  }
  const bool mx = mode == 0 || mode == 2, pairs = mode >= 2;
  const size_t kk = std::min(k, n);
  K *dk, *dko; uint32_t *dv, *dvo;
  cudaMalloc(&dk, n * sizeof(K) + 1); cudaMalloc(&dko, kk * sizeof(K) + 1);
  cudaMalloc(&dv, n * sizeof(uint32_t) + 1); cudaMalloc(&dvo, kk * sizeof(uint32_t) + 1);
  cudaMemcpy(dk, keys.data(), n * sizeof(K), cudaMemcpyHostToDevice);
  std::vector<uint32_t> idx(n);
  for (size_t i = 0; i < n; ++i) idx[i] = (uint32_t) i;
  cudaMemcpy(dv, idx.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice);
  auto env = cuda::execution::require(cuda::execution::determinism::not_guaranteed, cuda::execution::tie_break::unspecified,
                                      cuda::execution::output_ordering::unsorted);
  auto call = [&](void* t, size_t& b) -> cudaError_t {
    switch (mode)
    {
      case 0: return cub::DeviceTopK::MaxKeys(t, b, dk, dko, n, k, env);
      case 1: return cub::DeviceTopK::MinKeys(t, b, dk, dko, n, k, env);
      case 2: return cub::DeviceTopK::MaxPairs(t, b, dk, dko, dv, dvo, n, k, env);
      default: return cub::DeviceTopK::MinPairs(t, b, dk, dko, dv, dvo, n, k, env);
    }
  };
  size_t bytes = 0; void* tmp = nullptr;
  cudaError_t err = call(nullptr, bytes);
  if (!err) { cudaMalloc(&tmp, bytes ? bytes : 1); err = call(tmp, bytes); }
  if (!err) err = cudaDeviceSynchronize();
  std::vector<K> ok_(kk); std::vector<uint32_t> ov(kk);
  cudaMemcpy(ok_.data(), dko, kk * sizeof(K), cudaMemcpyDeviceToHost);
  if (pairs) cudaMemcpy(ov.data(), dvo, kk * sizeof(uint32_t), cudaMemcpyDeviceToHost);
  cudaFree(tmp); cudaFree(dk); cudaFree(dko); cudaFree(dv); cudaFree(dvo);

  // reference top-k keys
  std::vector<K> s = keys;
  if (mx) std::sort(s.begin(), s.end(), [](K a, K b) { return b < a; });
  else std::sort(s.begin(), s.end());
  s.resize(kk);
  std::vector<K> g = ok_;
  if (mx) std::sort(g.begin(), g.end(), [](K a, K b) { return b < a; });
  else std::sort(g.begin(), g.end());
  std::string why;
  if (err) why = std::string("cuda error ") + cudaGetErrorString(err);
  for (size_t i = 0; why.empty() && i < kk; ++i)
    if (!(g[i] == s[i])) { char b[160]; snprintf(b, sizeof b, "sorted output key %zu is %g, want %g", i, (double) g[i], (double) s[i]); why = b; }
  if (pairs && why.empty())
  {
    std::vector<char> seen(n, 0);
    for (size_t i = 0; i < kk; ++i)
    {
      char b[160];
      if (ov[i] >= n) { snprintf(b, sizeof b, "value %u out of range at %zu", ov[i], i); why = b; break; }
      if (seen[ov[i]]) { snprintf(b, sizeof b, "index %u returned twice", ov[i]); why = b; break; }
      seen[ov[i]] = 1;
      if (std::memcmp(&keys[ov[i]], &ok_[i], sizeof(K))) { snprintf(b, sizeof b, "pair %zu: key %g but input key at index %u is %g", i, (double) ok_[i], ov[i], (double) keys[ov[i]]); why = b; break; }
    }
  }
  ++g_runs;
  if (!why.empty())
  {
    ++g_fail;
    const char* mn[] = {"MaxKeys", "MinKeys", "MaxPairs", "MinPairs"};
    if (g_fail <= 40) printf("FAIL %-6s %-8s n=%zu k=%zu dist=%d: %s\n", tname, mn[mode], n, k, dist, why.c_str());
  }
}

template <class K> void run_type(const char* tname)
{
  const size_t ns[] = {1, 2, 3, 31, 32, 33, 255, 256, 257, 1000, 4095, 4097, 65537, 1 << 20, 3000017};
  for (size_t n : ns)
  {
    std::vector<size_t> ks = {1, 2, n / 2, n - 1, n, n + 5, 1024, 2049, 100000};
    for (size_t k : ks)
    {
      if (k == 0 || (k > n + 5)) continue;
      for (int dist = 0; dist < 5; ++dist)
        for (int mode = 0; mode < 4; ++mode) run<K>(tname, mode, n, k, dist, n * 131 + k * 7 + dist * 3 + mode);
    }
  }
  printf("%-6s done: runs=%ld fails=%ld\n", tname, g_runs, g_fail);
  fflush(stdout);
}

int main()
{
  run_type<float>("float");
  run_type<int>("int32");
  run_type<uint8_t>("uint8");
  run_type<double>("double");
  run_type<uint64_t>("u64");
  printf("total runs=%ld fails=%ld\n", g_runs, g_fail);
}
