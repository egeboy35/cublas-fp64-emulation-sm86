// Exhaustive check of cuda::std classification functions (fpclassify, isnan, isinf, isfinite, isnormal, signbit)
// for the narrow CUDA floating point types, host and device, against a reference built from the float value.
#include <cuda/std/cmath>
#include <cuda/std/bit>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>

struct Res { unsigned long long bad[6]; unsigned ex[6]; };

template <class T> __host__ __device__ T make(unsigned b)
{
  if constexpr (sizeof(T) == 2) { return cuda::std::bit_cast<T>((uint16_t) b); }
  else { T t; t.__x = (decltype(t.__x)) b; return t; }
}

// N encodings, M mantissa bits, U unsigned format, E8 = e8m0 (no zero, no subnormals)
template <class T, unsigned N, int M, bool U, bool E8> __host__ __device__ void run(Res& r)
{
  const float min_normal = static_cast<float>(make<T>(1u << M));
  for (unsigned b = 0; b < N; ++b)
  {
    const T x = make<T>(b);
    const float v = static_cast<float>(x);
    int want = isnan(v) ? FP_NAN : isinf(v) ? FP_INFINITE : v == 0.0f ? FP_ZERO
             : (!E8 && fabsf(v) < min_normal) ? FP_SUBNORMAL : FP_NORMAL;
    const bool checks[6] = {cuda::std::fpclassify(x) == want, cuda::std::isnan(x) == (want == FP_NAN),
                            cuda::std::isinf(x) == (want == FP_INFINITE),
                            cuda::std::isfinite(x) == (want != FP_NAN && want != FP_INFINITE),
                            cuda::std::isnormal(x) == (want == FP_NORMAL),
                            want == FP_NAN || cuda::std::signbit(x) == (U ? false : (bool) signbit(v))};
    for (int i = 0; i < 6; ++i)
    {
      if (!checks[i]) { if (!r.bad[i]) r.ex[i] = b; ++r.bad[i]; }
    }
  }
}

template <class T, unsigned N, int M, bool U, bool E8> __global__ void k(Res* r) { run<T, N, M, U, E8>(*r); }

template <class T, unsigned N, int M, bool U = false, bool E8 = false> void go(const char* name)
{
  Res h{}; run<T, N, M, U, E8>(h);
  Res* d; cudaMallocManaged(&d, sizeof(Res)); memset(d, 0, sizeof(Res));
  k<T, N, M, U, E8><<<1, 1>>>(d); cudaDeviceSynchronize();
  const char* fn[6] = {"fpclassify", "isnan", "isinf", "isfinite", "isnormal", "signbit"};
  bool any = false;
  for (int i = 0; i < 6; ++i)
  {
    if (h.bad[i] || d->bad[i])
    {
      any = true;
      printf("%-16s %-10s host bad=%llu (e.g. 0x%x)  device bad=%llu (e.g. 0x%x)\n", name, fn[i], h.bad[i], h.ex[i],
             d->bad[i], d->ex[i]);
    }
  }
  if (!any) printf("%-16s all 6 functions correct on %u encodings (host and device)\n", name, N);
  cudaFree(d);
}

int main()
{
  go<__half, 65536, 10>("__half");
  go<__nv_bfloat16, 65536, 7>("__nv_bfloat16");
  go<__nv_fp8_e4m3, 256, 3>("__nv_fp8_e4m3");
  go<__nv_fp8_e5m2, 256, 2>("__nv_fp8_e5m2");
  go<__nv_fp8_e8m0, 256, 0, true, true>("__nv_fp8_e8m0");
  go<__nv_fp8_ue5m3, 256, 3, true>("__nv_fp8_ue5m3");
  go<__nv_fp6_e2m3, 64, 3>("__nv_fp6_e2m3");
  go<__nv_fp6_e3m2, 64, 2>("__nv_fp6_e3m2");
  go<__nv_fp4_e2m1, 16, 1>("__nv_fp4_e2m1");
}
