// E31: recently added libcu++ code paths:
//  1. cuda::std::clmul / widening_clmul (P3642) for 8..128-bit unsigned types against a shift-and-xor loop,
//     host and device (all 8-bit pairs, random wider)
//  2. cuda::round_up with power-of-two multiples known at compile time (#12942), every 8/16-bit value, host and device
//  3. __float128 overloads of cuda::std::remainder, remquo, nextafter, frexp, fdim (and the portable remquo and
//     nextafter kernels the device falls back to) against libquadmath, on the host
#include <cuda/cmath>
#include <cuda/std/cmath>
#include <cuda/std/numeric>
#include <quadmath.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using u128 = __uint128_t;
static std::mt19937_64 rng(23);
static int fails = 0;

#if defined(__CUDACC__)
// ---------- 1. clmul
template <class T>
__host__ __device__ void clmul_ref(T x, T y, T& hi, T& lo)
{
  constexpr int n = sizeof(T) * 8;
  hi = 0, lo = 0;
  for (int i = 0; i < n; ++i)
    if ((y >> i) & 1)
    {
      lo ^= (T) (x << i);
      if (i) hi ^= (T) (x >> (n - i));
    }
}
template <class T>
__host__ __device__ bool clmul_ok(T x, T y)
{
  T hi, lo;
  clmul_ref(x, y, hi, lo);
  const auto w = cuda::std::widening_clmul(x, y);
  return cuda::std::clmul(x, y) == lo && w.high() == hi && w.low() == lo;
}
template <class T>
__global__ void k_clmul(const T* x, const T* y, int n, unsigned long long* bad, int* first)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    if (!clmul_ok(x[i], y[i]) && atomicAdd(bad, 1ull) == 0) *first = i;
}
template <class T>
void run_clmul(const char* tn)
{
  const int n = sizeof(T) == 1 ? 65536 : 1 << 20;
  std::vector<T> x(n), y(n);
  for (int i = 0; i < n; ++i)
  {
    if (sizeof(T) == 1) x[i] = (T) i, y[i] = (T) (i >> 8);
    else x[i] = (T) (((u128) rng() << 64) | rng()), y[i] = (T) (((u128) rng() << 64) | rng());
    if (sizeof(T) > 1 && i < 64) x[i] = (T) ~(T) 0, y[i] = (T) ((T) 1 << (i % (sizeof(T) * 8)));
  }
  T *dx, *dy;
  unsigned long long* bad;
  int* first;
  cudaMalloc(&dx, n * sizeof(T)), cudaMalloc(&dy, n * sizeof(T)), cudaMallocManaged(&bad, 8), cudaMallocManaged(&first, 4);
  *bad = 0, *first = -1;
  cudaMemcpy(dx, x.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaMemcpy(dy, y.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  k_clmul<T><<<512, 256>>>(dx, dy, n, bad, first);
  cudaDeviceSynchronize();
  long hbad = 0;
  for (int i = 0; i < n; ++i) hbad += !clmul_ok(x[i], y[i]);
  fails += (*bad || hbad);
  printf("%s clmul/widening_clmul %-7s %d pairs, device %llu wrong, host %ld wrong\n", (*bad || hbad) ? "FAIL" : "ok  ", tn, n, *bad, hbad);
  cudaFree(dx), cudaFree(dy), cudaFree(bad), cudaFree(first);
}

// ---------- 2. round_up by compile-time powers of two
template <class A, class B, int K>
__host__ __device__ bool ru_ok(A a)
{
  constexpr B m = (B) ((B) 1 << K);
  using C       = cuda::std::common_type_t<A, B>;
  const unsigned long long want = ((unsigned long long) a + m - 1) / m * m;
  if (want > (unsigned long long) cuda::std::numeric_limits<C>::max()) return true; // precondition
  return (unsigned long long) cuda::round_up(a, m) == want;
}
template <class A, class B, int... K>
__host__ __device__ int ru_all(A a, cuda::std::integer_sequence<int, K...>)
{
  return (0 + ... + (int) !ru_ok<A, B, K>(a));
}
template <class A, class B>
__global__ void k_ru(unsigned long long* bad)
{
  constexpr int kb = sizeof(B) * 8 - (cuda::std::is_signed_v<B> ? 1 : 0);
  for (long long v = blockIdx.x * blockDim.x + threadIdx.x; v <= (long long) cuda::std::numeric_limits<A>::max(); v += gridDim.x * blockDim.x)
  {
    const int b = ru_all<A, B>((A) v, cuda::std::make_integer_sequence<int, kb>{});
    if (b) atomicAdd(bad, (unsigned long long) b);
  }
}
template <class A, class B>
void run_ru(const char* an, const char* bn)
{
  unsigned long long* bad;
  cudaMallocManaged(&bad, 8);
  *bad = 0;
  k_ru<A, B><<<256, 256>>>(bad);
  cudaDeviceSynchronize();
  constexpr int kb = sizeof(B) * 8 - (cuda::std::is_signed_v<B> ? 1 : 0);
  long hbad = 0;
  for (long long v = 0; v <= (long long) cuda::std::numeric_limits<A>::max(); v += (sizeof(A) > 2 ? 9973 : 1))
    hbad += ru_all<A, B>((A) v, cuda::std::make_integer_sequence<int, kb>{});
  fails += (*bad || hbad);
  printf("%s round_up(%s a, constexpr %s 2^k) device %llu wrong, host %ld wrong\n", (*bad || hbad) ? "FAIL" : "ok  ", an, bn, *bad, hbad);
  cudaFree(bad);
}

#endif // __CUDACC__

// ---------- 3. __float128 (host only: built with g++ -x c++, because in an nvcc build for sm_86 the device pass lacks
// the __float128 overloads and host code calling them does not compile)
#if !defined(__CUDACC__)
static bool qsame(__float128 a, __float128 b)
{
  if (isnanq(a) || isnanq(b)) return isnanq(a) && isnanq(b);
  return std::memcmp(&a, &b, 16) == 0;
}
static __float128 qrand()
{
  __float128 m = 1 + (__float128) (rng() >> 11) / 9007199254740992.0 + (__float128) (rng() >> 11) / 9007199254740992.0 / 9007199254740992.0;
  const int r = (int) (rng() % 8);
  const int e = r == 0 ? (int) (rng() % 32760) - 16380 : r == 1 ? -16400 + (int) (rng() % 30) : (int) (rng() % 200) - 100;
  m = ldexpq(m, e);
  if (r == 2) m = floorq(m);
  return (rng() & 1) ? -m : m;
}
static void run_f128()
{
  const __float128 sp[] = {0, -0.0, 1, -1, 2, 0.5, 3, HUGE_VALQ, -HUGE_VALQ, nanq(""), FLT128_MAX, FLT128_MIN, FLT128_DENORM_MIN, -FLT128_DENORM_MIN};
  long bad[7] = {};
  const char* nm[7] = {"remainder", "remquo", "nextafter", "frexp", "fdim", "__remquo_fp128_impl", "__nextafter_fp128_impl"};
  char first[7][200] = {};
  const int n = 1 << 21;
  for (int i = 0; i < n + 196; ++i)
  {
    __float128 x = qrand(), y = qrand();
    if (i >= n) x = sp[(i - n) % 14], y = sp[(i - n) / 14];
    else if (rng() % 4 == 0) y = x * (1 + (__float128) (rng() % 7)) / (1 + (__float128) (rng() % 5)); // nearby quotients
    int q1 = 0, q2 = 0, q3 = 0, e1 = 0, e2 = 0;
    const __float128 r[7][2] = {
      {cuda::std::remainder(x, y), remainderq(x, y)},
      {cuda::std::remquo(x, y, &q1), remquoq(x, y, &q2)},
      {cuda::std::nextafter(x, y), nextafterq(x, y)},
      {cuda::std::frexp(x, &e1), frexpq(x, &e2)},
      {cuda::std::fdim(x, y), fdimq(x, y)},
      {cuda::std::__remquo_fp128_impl(x, y, &q3), remainderq(x, y)},
      {cuda::std::__nextafter_fp128_impl(x, y), nextafterq(x, y)}};
    for (int f = 0; f < 7; ++f)
    {
      bool ok = qsame(r[f][0], r[f][1]);
      // remquo: |quo| congruent to |quotient| mod 8, and the sign of x / y (a zero quo carries no sign)
      auto quo_ok = [&](int a) {
        const bool neg = signbitq(x) != signbitq(y);
        return (std::abs(a) & 7) == (std::abs(q2) & 7) && (a == 0 || (a < 0) == neg);
      };
      if (f == 1 && ok && !isnanq(r[f][1])) ok = quo_ok(q1);
      if (f == 5 && ok && !isnanq(r[f][1])) ok = quo_ok(q3);
      if (f == 3 && ok && finiteq(x)) ok = e1 == e2;
      if (!ok && bad[f]++ == 0)
      {
        char xs[48], ys[48], a[48], b[48];
        quadmath_snprintf(xs, 48, "%.10Qa", x), quadmath_snprintf(ys, 48, "%.10Qa", y), quadmath_snprintf(a, 48, "%.10Qa", r[f][0]), quadmath_snprintf(b, 48, "%.10Qa", r[f][1]);
        snprintf(first[f], 200, "x=%s y=%s -> %s, quadmath %s (q %d/%d/%d e %d/%d)", xs, ys, a, b, q1, q3, q2, e1, e2);
      }
    }
  }
  for (int f = 0; f < 7; ++f)
  {
    fails += bad[f] != 0;
    printf("%s __float128 %-24s host %ld wrong of %d%s%s\n", bad[f] ? "FAIL" : "ok  ", nm[f], bad[f], n + 196, bad[f] ? "; first " : "", first[f]);
  }
}

int main()
{
  printf("# CCCL %d, host __float128\n", CCCL_VERSION);
  run_f128();
  printf("# failing groups: %d\n", fails);
  return fails != 0;
}
#else
int main()
{
  printf("# CCCL %d\n", CCCL_VERSION);
  run_clmul<uint8_t>("uint8"); run_clmul<uint16_t>("uint16"); run_clmul<uint32_t>("uint32"); run_clmul<uint64_t>("uint64"); run_clmul<u128>("uint128");
  run_ru<uint8_t, uint8_t>("uint8", "uint8"); run_ru<uint8_t, uint16_t>("uint8", "uint16"); run_ru<int8_t, int16_t>("int8", "int16");
  run_ru<uint16_t, uint16_t>("uint16", "uint16"); run_ru<int16_t, int>("int16", "int"); run_ru<uint16_t, unsigned>("uint16", "unsigned");
  run_ru<int, unsigned>("int", "unsigned"); run_ru<unsigned, unsigned long long>("unsigned", "uint64");
  printf("# failing groups: %d\n", fails);
  return fails != 0;
}
#endif
