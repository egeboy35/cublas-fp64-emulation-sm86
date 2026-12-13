// cuda::std::numeric_limits for __half, __nv_bfloat16 and the fp8/fp6/fp4 types against values derived from every
// encoding of the type (converted to float, which holds them exactly). Host, and device for the value functions.
#include <cuda/std/limits>
#include <cuda/std/cmath>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cfloat>

template <class T> __host__ __device__ T make(unsigned b)
{
  if constexpr (sizeof(T) == 2) { unsigned short s = (unsigned short) b; T t; memcpy(&t, &s, 2); return t; }
  else { T t; t.__x = (decltype(t.__x)) b; return t; }
}
template <class T> __host__ __device__ float f(T x) { return static_cast<float>(x); }

struct Vals { float max, min, lowest, eps, rerr, dmin, inf, qnan, snan; };
template <class T> __host__ __device__ Vals vals()
{
  using L = cuda::std::numeric_limits<T>;
  Vals v;
  v.max = f(L::max()); v.min = f(L::min()); v.lowest = f(L::lowest()); v.eps = f(L::epsilon());
  v.rerr = f(L::round_error()); v.dmin = f(L::denorm_min());
  v.inf = L::has_infinity ? f(L::infinity()) : 0.f; v.qnan = L::has_quiet_NaN ? f(L::quiet_NaN()) : 0.f;
  v.snan = L::has_signaling_NaN ? f(L::signaling_NaN()) : 0.f;
  return v;
}
template <class T> __global__ void k(Vals* out) { *out = vals<T>(); }

int bad = 0;
void chk(const char* t, const char* what, bool ok, double got, double want)
{
  if (!ok) { ++bad; printf("  %-14s %-16s got %.9g, derived %.9g\n", t, what, got, want); }
}
bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

// N encodings, M mantissa bits, E8 = e8m0 (no zero, no subnormals)
template <class T, unsigned N, int M, bool E8 = false> void go(const char* name)
{
  using L = cuda::std::numeric_limits<T>;
  printf("%s: is_specialized=%d\n", name, (int) L::is_specialized);
  if (!L::is_specialized) { ++bad; return; }
  // derive from the encodings
  float mx = -INFINITY, lo = INFINITY, dmin = INFINITY; bool inf = false, nan = false, neg = false;
  for (unsigned b = 0; b < N; ++b)
  {
    float v = f(make<T>(b));
    if (std::isnan(v)) { nan = true; continue; }
    if (std::isinf(v)) { inf = true; continue; }
    if (v > mx) mx = v;
    if (v < lo) lo = v;
    if (v > 0 && v < dmin) dmin = v;
    if (std::signbit(v)) neg = true;
  }
  const float minn = E8 ? dmin : f(make<T>(1u << M));
  float next1 = INFINITY;
  for (unsigned b = 0; b < N; ++b) { float v = f(make<T>(b)); if (v > 1.0f && v < next1) next1 = v; }
  const float eps = next1 - 1.0f;
  const int digits = E8 ? 1 : M + 1;
  int e; std::frexp(minn, &e); const int min_exp = e;          // min = 0.5 * 2^e  -> radix^(min_exponent - 1)
  std::frexp(mx, &e); const int max_exp = e;                    // max < 2^e
  const int digits10 = (int) std::floor((digits - 1) * std::log10(2.0));
  const int max_digits10 = (int) std::ceil(1 + digits * std::log10(2.0));
  const int min_exp10 = (int) std::ceil(std::log10((double) minn));
  const int max_exp10 = (int) std::floor(std::log10((double) mx));

  Vals h = vals<T>();
  chk(name, "max()", same(h.max, mx), h.max, mx);
  chk(name, "lowest()", same(h.lowest, lo), h.lowest, lo);
  chk(name, "min()", same(h.min, minn), h.min, minn);
  chk(name, "denorm_min()", same(h.dmin, dmin), h.dmin, dmin);
  chk(name, "epsilon()", same(h.eps, eps), h.eps, eps);
  chk(name, "round_error()", h.rerr == 0.5f, h.rerr, 0.5);
  chk(name, "has_infinity", L::has_infinity == inf, L::has_infinity, inf);
  chk(name, "has_quiet_NaN", L::has_quiet_NaN == nan, L::has_quiet_NaN, nan);
  if (L::has_infinity) chk(name, "infinity()", std::isinf(h.inf) && h.inf > 0, h.inf, INFINITY);
  if (L::has_quiet_NaN) chk(name, "quiet_NaN()", std::isnan(h.qnan), h.qnan, NAN);
  if (L::has_signaling_NaN) chk(name, "signaling_NaN()", std::isnan(h.snan), h.snan, NAN);
  if (L::has_signaling_NaN && !nan) chk(name, "has_signaling_NaN", false, 1, 0);
  chk(name, "is_signed", L::is_signed == neg, L::is_signed, neg);
  chk(name, "digits", L::digits == digits, L::digits, digits);
  chk(name, "digits10", L::digits10 == digits10, L::digits10, digits10);
  chk(name, "max_digits10", L::max_digits10 == max_digits10, L::max_digits10, max_digits10);
  chk(name, "min_exponent", L::min_exponent == min_exp, L::min_exponent, min_exp);
  chk(name, "max_exponent", L::max_exponent == max_exp, L::max_exponent, max_exp);
  chk(name, "min_exponent10", L::min_exponent10 == min_exp10, L::min_exponent10, min_exp10);
  chk(name, "max_exponent10", L::max_exponent10 == max_exp10, L::max_exponent10, max_exp10);
  chk(name, "radix", L::radix == 2, L::radix, 2);
  chk(name, "is_exact", !L::is_exact, L::is_exact, 0);
  chk(name, "is_integer", !L::is_integer, L::is_integer, 0);
  chk(name, "is_bounded", L::is_bounded, L::is_bounded, 1);
  // device
  Vals* d; cudaMallocManaged(&d, sizeof(Vals));
  k<T><<<1, 1>>>(d); cudaDeviceSynchronize();
  const char* fn[] = {"max", "min", "lowest", "epsilon", "round_error", "denorm_min", "infinity", "quiet_NaN", "signaling_NaN"};
  const float* hv = &h.max; const float* dv = &d->max;
  for (int i = 0; i < 9; ++i)
    if (!same(hv[i], dv[i])) { ++bad; printf("  %-14s %s() host %.9g device %.9g\n", name, fn[i], hv[i], dv[i]); }
  cudaFree(d);
}

int main()
{
  go<__half, 65536, 10>("__half");
  go<__nv_bfloat16, 65536, 7>("__nv_bfloat16");
  go<__nv_fp8_e4m3, 256, 3>("__nv_fp8_e4m3");
  go<__nv_fp8_e5m2, 256, 2>("__nv_fp8_e5m2");
  go<__nv_fp8_e8m0, 256, 0, true>("__nv_fp8_e8m0");
  go<__nv_fp8_ue5m3, 256, 3>("__nv_fp8_ue5m3");
  go<__nv_fp6_e2m3, 64, 3>("__nv_fp6_e2m3");
  go<__nv_fp6_e3m2, 64, 2>("__nv_fp6_e3m2");
  go<__nv_fp4_e2m1, 16, 1>("__nv_fp4_e2m1");
  printf("%d mismatches\n", bad);
}
