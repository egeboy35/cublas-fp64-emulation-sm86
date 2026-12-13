// Exhaustive check of cuda::std classification functions for the FP8/FP6/FP4 types against their float values.
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda_fp8.h>
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#include <cstdio>
#include <cmath>

struct Res { int nan, inf, fin, nrm, cls, sgn; float val; };

template <class T>
__host__ __device__ Res classify(unsigned bits)
{
  T t;
  t.__x = static_cast<decltype(t.__x)>(bits);
  Res r;
  r.nan = cuda::std::isnan(t);
  r.inf = cuda::std::isinf(t);
  r.fin = cuda::std::isfinite(t);
  r.nrm = cuda::std::isnormal(t);
  r.cls = cuda::std::fpclassify(t);
  r.sgn = cuda::std::signbit(t);
  r.val = static_cast<float>(t);
  return r;
}

template <class T>
__global__ void kern(Res* out, unsigned n)
{
  unsigned i = threadIdx.x;
  if (i < n) out[i] = classify<T>(i);
}

template <class T>
void run(const char* name, unsigned n, bool has_subnormals)
{
  Res* d;
  cudaMallocManaged(&d, n * sizeof(Res));
  kern<T><<<1, 256>>>(d, n);
  cudaDeviceSynchronize();
  const float minv = static_cast<float>(cuda::std::numeric_limits<T>::min());
  int bad = 0;
  for (unsigned b = 0; b < n; ++b)
  {
    const Res h = classify<T>(b);
    const float f = h.val;
    const int rnan = std::isnan(f), rinf = std::isinf(f), rfin = std::isfinite(f);
    const int rnrm = rfin && std::fabs(f) >= minv && (f != 0 || !has_subnormals);
    const int rcls = rnan ? FP_NAN : rinf ? FP_INFINITE : (f == 0 && has_subnormals) ? FP_ZERO : rnrm ? FP_NORMAL : FP_SUBNORMAL;
    const int rsgn = std::signbit(f);
    for (int side = 0; side < 2; ++side)
    {
      const Res& r = side ? d[b] : h;
      if (r.nan != rnan || r.inf != rinf || r.fin != rfin || r.nrm != rnrm || r.cls != rcls || (!rnan && r.sgn != rsgn))
      {
        if (bad++ < 6)
          printf("  %s %s 0x%02x (= %g): isnan %d/%d isinf %d/%d isfinite %d/%d isnormal %d/%d fpclassify %d/%d signbit %d/%d (got/expected)\n",
                 name, side ? "device" : "host", b, f, r.nan, rnan, r.inf, rinf, r.fin, rfin, r.nrm, rnrm, r.cls, rcls, r.sgn, rsgn);
      }
    }
  }
  printf("%-12s %3u patterns, min() = %g: %d mismatches (host + device)\n", name, n, minv, bad);
  cudaFree(d);
}

int main()
{
  run<__nv_fp8_e4m3>("fp8_e4m3", 256, true);
  run<__nv_fp8_e5m2>("fp8_e5m2", 256, true);
#if _CCCL_HAS_NVFP8_UE5M3()
  run<__nv_fp8_ue5m3>("fp8_ue5m3", 256, true);
#endif
  run<__nv_fp8_e8m0>("fp8_e8m0", 256, false);
  run<__nv_fp6_e2m3>("fp6_e2m3", 64, true);
  run<__nv_fp6_e3m2>("fp6_e3m2", 64, true);
  run<__nv_fp4_e2m1>("fp4_e2m1", 16, true);
  return 0;
}
