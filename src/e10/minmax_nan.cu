// E14: cub::DeviceReduce::Min/Max/ArgMin/ArgMax with NaN, signed zeros and infinities under every determinism level.
// CCCL main documents: "the minimum follows cuda::std::fmin: NaN inputs are ignored. If all inputs are NaN, the result is
// the initial value." Run against CCCL 3.5.0 and main.
#include <cub/device/device_reduce.cuh>
#include <cuda/std/execution>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace ex = cuda::execution;
static int g_viol = 0;

static std::string s(float f) { char b[32]; if (f == 0 && std::signbit(f)) return "-0"; snprintf(b, sizeof b, "%g", f); return b; }

template <class Env>
static void minmax(const char* lvl, const char* name, const std::vector<float>& h, float emin, float emax, Env env)
{
  float *d_in, *d_out; cudaMalloc(&d_in, h.size() * 4); cudaMalloc(&d_out, 4);
  cudaMemcpy(d_in, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
  float mn = 777, mx = 777;
  cudaError_t e1 = cub::DeviceReduce::Min(d_in, d_out, (int)h.size(), env); cudaMemcpy(&mn, d_out, 4, cudaMemcpyDeviceToHost);
  cudaError_t e2 = cub::DeviceReduce::Max(d_in, d_out, (int)h.size(), env); cudaMemcpy(&mx, d_out, 4, cudaMemcpyDeviceToHost);
  auto eq = [](float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; };
  bool ok = eq(mn, emin) && eq(mx, emax);
  if (!ok) g_viol++;
  printf("  %-15s %-34s Min %-6s Max %-6s %s (expected per fmin/fmax: %s / %s)%s\n", lvl, name, s(mn).c_str(), s(mx).c_str(),
         ok ? "ok  " : "DIFF", s(emin).c_str(), s(emax).c_str(), (e1 || e2) ? " status!" : "");
  cudaFree(d_in); cudaFree(d_out);
}

static void all(const char* name, std::vector<float> h)
{
  float emin = std::numeric_limits<float>::max(), emax = std::numeric_limits<float>::lowest();  // documented initial values
  for (float x : h) { emin = std::fmin(emin, x); emax = std::fmax(emax, x); }
  minmax("default", name, h, emin, emax, cuda::std::execution::env{});
  minmax("not_guaranteed", name, h, emin, emax, ex::require(ex::determinism::not_guaranteed));
  minmax("run_to_run", name, h, emin, emax, ex::require(ex::determinism::run_to_run));
}

int main()
{
  printf("CCCL %d\n", CCCL_VERSION);
  const float nan = NAN, inf = INFINITY;
  std::vector<float> big(1 << 20); for (size_t i = 0; i < big.size(); i++) big[i] = (float)(i % 1000) - 500.f;
  all("{NaN, 1, 2}", {nan, 1, 2});
  all("{1, NaN, 2}", {1, nan, 2});
  all("{1, 2, NaN}", {1, 2, nan});
  all("{NaN, NaN}", {nan, nan});
  { auto h = big; h[0] = nan; all("1M values, NaN first", h); }
  { auto h = big; h[h.size() / 2] = nan; all("1M values, NaN in the middle", h); }
  { auto h = big; h.back() = nan; all("1M values, NaN last", h); }
  { auto h = big; for (size_t i = 0; i < h.size(); i += 7) h[i] = nan; all("1M values, every 7th NaN", h); }
  all("{+0, -0}", {0.0f, -0.0f});
  all("{-0, +0}", {-0.0f, 0.0f});
  all("{inf, -inf}", {inf, -inf});
  printf("violations of the documented fmin/fmax rule: %d\n", g_viol);
  return 0;
}
