// simd math vs the scalar cuda::std functions, element by element, bitwise (NaN == NaN), over edge values.
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/simd>

#include "test_macros.h"

namespace simd = cuda::std::simd;
constexpr int N = 8;

template <class T>
TEST_HOST_DEVICE_FUNC T edge(int k)
{
  using L = cuda::std::numeric_limits<T>;
  switch (k % 24)
  {
    case 0: return T(0.0f);
    case 1: return -T(0.0f);
    case 2: return T(1.0f);
    case 3: return T(-1.0f);
    case 4: return T(0.5f);
    case 5: return T(2.5f);
    case 6: return T(-2.5f);
    case 7: return L::infinity();
    case 8: return -L::infinity();
    case 9: return L::quiet_NaN();
    case 10: return L::min();
    case 11: return L::denorm_min();
    case 12: return L::max();
    case 13: return L::lowest();
    case 14: return T(0.001f);
    case 15: return T(3.75f);
    case 16: return T(-7.25f);
    case 17: return T(100.0f);
    case 18: return T(-0.75f);
    case 19: return -L::denorm_min();
    case 20: return T(1.5f);
    case 21: return T(-3.0f);
    case 22: return T(0.0625f);
    default: return T(7.0f);
  }
}

template <class T>
TEST_HOST_DEVICE_FUNC bool same(T a, T b)
{
  if constexpr (cuda::std::is_floating_point_v<T>)
  {
    if (cuda::std::isnan(a) && cuda::std::isnan(b))
    {
      return true;
    }
    using U = cuda::std::conditional_t<sizeof(T) == 4, cuda::std::uint32_t, cuda::std::uint64_t>;
    return cuda::std::bit_cast<U>(a) == cuda::std::bit_cast<U>(b);
  }
  else
  {
    return a == b;
  }
}

template <class T>
struct Gen
{
  int off;
  template <class I>
  TEST_HOST_DEVICE_FUNC constexpr T operator()(I i) const noexcept
  {
    return edge<T>(static_cast<int>(i) + off);
  }
};

#define REPORT(F, ...)                                     \
  {                                                        \
    ++fails;                                               \
    if (fails < 25)                                        \
      printf("%s %s:" #__VA_ARGS__ "\n", tn, #F);          \
  }
#define U1(F)                                                                                                    \
  {                                                                                                              \
    auto r = simd::F(a);                                                                                         \
    for (int i = 0; i < N; ++i)                                                                                  \
    {                                                                                                            \
      auto s = cuda::std::F(a[i]);                                                                               \
      if (!same(static_cast<decltype(s)>(r[i]), s))                                                              \
      {                                                                                                          \
        ++fails;                                                                                                 \
        if (fails < 25)                                                                                          \
          printf("%s %s(%a): simd %a scalar %a\n", tn, #F, (double) a[i], (double) r[i], (double) s);            \
      }                                                                                                          \
    }                                                                                                            \
  }
#define B1(F)                                                                                                    \
  {                                                                                                              \
    auto r = simd::F(a, b);                                                                                      \
    for (int i = 0; i < N; ++i)                                                                                  \
    {                                                                                                            \
      auto s = cuda::std::F(a[i], b[i]);                                                                         \
      if (!same(static_cast<decltype(s)>(r[i]), s))                                                              \
      {                                                                                                          \
        ++fails;                                                                                                 \
        if (fails < 25)                                                                                          \
          printf("%s %s(%a, %a): simd %a scalar %a\n", tn, #F, (double) a[i], (double) b[i], (double) r[i],      \
                 (double) s);                                                                                    \
      }                                                                                                          \
    }                                                                                                            \
  }

template <class T>
TEST_HOST_DEVICE_FUNC int run(const char* tn)
{
  int fails = 0;
  for (int off = 0; off < 24; off += N)
    for (int shift = 0; shift < 24; ++shift)
    {
      using V = simd::vec<T, N>;
      V a(Gen<T>{off});
      V b(Gen<T>{off + shift});
      V c(Gen<T>{off + 2 * shift + 1});
      if (shift == 0)
      {
        U1(fabs) U1(sqrt) U1(cbrt) U1(exp) U1(exp2) U1(expm1) U1(log) U1(log2) U1(log10) U1(log1p)
        U1(sin) U1(cos) U1(tan) U1(asin) U1(acos) U1(atan) U1(sinh) U1(cosh) U1(tanh) U1(asinh) U1(acosh)
        U1(atanh) U1(erf) U1(erfc) U1(lgamma) U1(tgamma) U1(ceil) U1(floor) U1(trunc) U1(round) U1(nearbyint)
        U1(rint) U1(logb) U1(ilogb)
      }
      B1(fmod) B1(remainder) B1(fmin) B1(fmax) B1(fdim) B1(hypot) B1(pow) B1(atan2) B1(copysign) B1(nextafter)
      {
        auto r = simd::fma(a, b, c);
        for (int i = 0; i < N; ++i)
        {
          T s = cuda::std::fma(a[i], b[i], c[i]);
          if (!same(T(r[i]), s))
          {
            ++fails;
            if (fails < 25)
              printf("%s fma(%a, %a, %a): simd %a scalar %a\n", tn, (double) a[i], (double) b[i], (double) c[i],
                     (double) r[i], (double) s);
          }
        }
      }
    }
  return fails;
}

int main(int, char**)
{
  int f = run<float>("float");
  int d = run<double>("double");
  NV_IF_ELSE_TARGET(NV_IS_HOST, (printf("HOST fails float=%d double=%d\n", f, d);),
                    (printf("DEVICE fails float=%d double=%d\n", f, d);))
  return 0;
}
