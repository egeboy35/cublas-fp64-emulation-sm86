// Host-only (g++) exhaustive check of cuda::std::nextafter and nexttoward for __half and __nv_bfloat16.
// nexttoward exists only when long double is enabled, i.e. outside CUDA compilation.
#include <cuda/std/cmath>
#include <cuda/std/bit>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>

template <class T> T fromb(uint16_t b) { return cuda::std::bit_cast<T>(b); }
template <class T> uint16_t tob(T x) { return cuda::std::bit_cast<uint16_t>(x); }

template <int M> uint16_t ref_next(uint16_t x, uint16_t y)
{
  const uint16_t em = (uint16_t) (0x7fffu & ~((1u << M) - 1u));
  auto isnan = [&](uint16_t v) { return (v & 0x7fff) > em; };
  if (isnan(x)) return x;
  if (isnan(y)) return y;
  auto val = [](uint16_t v) { return (v & 0x8000) ? -(int) (v & 0x7fff) : (int) (v & 0x7fff); };
  int a = val(x), b = val(y);
  if (a == b) return y;
  int r = a < b ? a + 1 : a - 1;
  if (r == 0) return (uint16_t) (a > 0 ? 0x0000 : 0x8000);
  return r < 0 ? (uint16_t) (0x8000 | (-r)) : (uint16_t) r;
}

template <class T, int M> void go(const char* name)
{
  const uint16_t em = (uint16_t) (0x7fffu & ~((1u << M) - 1u));
  const uint16_t one = M == 10 ? 0x3c00 : 0x3f80;
  const uint16_t ys[] = {0x0000, 0x8000, em, (uint16_t) (0x8000 | em), one, 0x4000};
  unsigned long long bad_na = 0, bad_nt = 0, same_nt = 0, cases = 0;
  for (uint32_t i = 0; i < 65536; ++i)
  {
    const uint16_t xb = (uint16_t) i;
    const bool xnan = (xb & 0x7fff) > em;
    for (uint16_t yb : ys)
    {
      const uint16_t want = ref_next<M>(xb, yb);
      const uint16_t na = tob(cuda::std::nextafter(fromb<T>(xb), fromb<T>(yb)));
      const uint16_t nt = tob(cuda::std::nexttoward(fromb<T>(xb), (long double) static_cast<float>(fromb<T>(yb))));
      bad_na += xnan ? !((na & 0x7fff) > em) : na != want;
      bad_nt += xnan ? !((nt & 0x7fff) > em) : nt != want;
      if (!xnan && want != yb) { ++cases; same_nt += nt == xb; }
    }
  }
  printf("%-14s nextafter bad=%llu  nexttoward bad=%llu  (nexttoward returns x unchanged in %llu of %llu cases)\n",
         name, bad_na, bad_nt, same_nt, cases);
  printf("%-14s nexttoward(1, 2.0L) = 0x%04x\n", name, tob(cuda::std::nexttoward(fromb<T>(one), 2.0L)));
}

int main()
{
  go<__half, 10>("__half");
  go<__nv_bfloat16, 7>("__nv_bfloat16");
}
