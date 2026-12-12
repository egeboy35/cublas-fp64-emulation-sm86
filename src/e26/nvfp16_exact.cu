// Exhaustive check of the exact cuda::std <cmath> functions for __half and __nv_bfloat16
// against bit-level references (host and device).
#include <cuda/std/cmath>
#include <cuda/std/bit>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstring>
#include <cstdint>

template <class T> __host__ __device__ T fromb(uint16_t b) { return cuda::std::bit_cast<T>(b); }
template <class T> __host__ __device__ uint16_t tob(T x) { return cuda::std::bit_cast<uint16_t>(x); }

// bits: M mantissa bits. Reference nextafter on the 16-bit encoding.
template <int M> __host__ __device__ uint16_t ref_next(uint16_t x, uint16_t y)
{
  const uint16_t expmask = (uint16_t) (0x7fffu & ~((1u << M) - 1u));
  auto isnan = [&](uint16_t v) { return (v & expmask) == expmask && (v & ((1u << M) - 1u)); };
  if (isnan(x)) return x;
  if (isnan(y)) return y;
  auto val = [](uint16_t v) { return (v & 0x8000) ? -(int) (v & 0x7fff) : (int) (v & 0x7fff); };
  int a = val(x), b = val(y);
  if (a == b) return y; // includes +0/-0
  int r = a < b ? a + 1 : a - 1;
  if (r == 0) return (uint16_t) (a > 0 ? 0x0000 : 0x8000); // a step to zero keeps the sign of x
  return r < 0 ? (uint16_t) (0x8000 | (-r)) : (uint16_t) r;
}

struct Res { unsigned long long bad[6]; uint16_t ex[6][2]; };

template <class T, int M> __host__ __device__ void run(Res& r, uint32_t lo, uint32_t hi)
{
  const uint16_t ys[] = {0x0000, 0x8000, (uint16_t) (0x7fffu & ~((1u << M) - 1u)), (uint16_t) (0xffffu & ~((1u << M) - 1u)), 0x3c00, 0x4000};
  for (uint32_t i = lo; i < hi; ++i)
  {
    uint16_t xb = (uint16_t) i;
    T x = fromb<T>(xb);
    for (uint16_t yb : ys)
    {
      if constexpr (M == 10) { if (yb == 0x3c00) yb = 0x3c00; } else { if (yb == 0x3c00) yb = 0x3f80; if (yb == 0x4000) yb = 0x4000; }
      uint16_t got = tob(cuda::std::nextafter(x, fromb<T>(yb)));
      uint16_t want = ref_next<M>(xb, yb);
      const uint16_t em = (uint16_t) (0x7fffu & ~((1u << M) - 1u));
      const bool xnan = (xb & 0x7fff) > em;
      const bool ok = xnan ? (got & 0x7fff) > em : got == want; // any NaN for a NaN input
      if (!ok) { if (!r.bad[0]) { r.ex[0][0] = xb; r.ex[0][1] = yb; } ++r.bad[0]; }
      if (!xnan && want != yb) { ++r.bad[1]; r.bad[2] += (got == xb); }
      // nexttoward with the same target as a long double
      uint16_t got2 = tob(cuda::std::nexttoward(x, (long double) static_cast<float>(fromb<T>(yb))));
      const bool ok2 = xnan ? (got2 & 0x7fff) > em : got2 == want;
      if (!ok2) { if (!r.bad[3]) { r.ex[3][0] = xb; r.ex[3][1] = yb; } ++r.bad[3]; }
    }
  }
}

template <class T, int M> __global__ void k(Res* r) { if (threadIdx.x == 0 && blockIdx.x == 0) run<T, M>(*r, 0, 65536); }

template <class T, int M> void go(const char* name)
{
  Res h{}; run<T, M>(h, 0, 65536);
  Res* d; cudaMallocManaged(&d, sizeof(Res)); memset(d, 0, sizeof(Res));
  k<T, M><<<1, 1>>>(d); cudaDeviceSynchronize();
  printf("%-14s nextafter host bad=%llu (e.g. x=0x%04x y=0x%04x)  device bad=%llu (e.g. x=0x%04x y=0x%04x)\n", name,
         h.bad[0], h.ex[0][0], h.ex[0][1], d->bad[0], d->ex[0][0], d->ex[0][1]);
  printf("%-14s non-NaN x, y != x: host %llu of %llu return x unchanged, device %llu of %llu\n", name, h.bad[2],
         h.bad[1], d->bad[2], d->bad[1]);
  printf("%-14s nexttoward host bad=%llu (e.g. x=0x%04x y=0x%04x)  device bad=%llu\n", name, h.bad[3], h.ex[3][0],
         h.ex[3][1], d->bad[3]);
  T one = fromb<T>(M == 10 ? 0x3c00 : 0x3f80), two = fromb<T>(0x4000);
  printf("%-14s nextafter(1, 2) = 0x%04x (expected 0x%04x)\n", name, tob(cuda::std::nextafter(one, two)),
         ref_next<M>(tob(one), 0x4000));
  cudaFree(d);
}

int main()
{
  go<__half, 10>("__half");
  go<__nv_bfloat16, 7>("__nv_bfloat16");
}
