// gcd / lcm with mixed signedness, integer and floating midpoint, saturation arithmetic: exhaustive 8-bit pairs and
// random 16/32-bit pairs, host and device, against int64 / binary128 references.
#include <cuda/std/numeric>
#include <cuda/std/limits>
#include <cuda/std/cstdint>
#include <cstdio>
#include <cmath>
#include <quadmath.h>

using cuda::std::int64_t;
using cuda::std::uint64_t;

__host__ __device__ inline uint64_t mix(uint64_t z)
{
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

__host__ __device__ inline int64_t g64(int64_t a, int64_t b)
{
  a = a < 0 ? -a : a;
  b = b < 0 ? -b : b;
  while (b) { int64_t t = a % b; a = b; b = t; }
  return a;
}

template <class A, class B>
__host__ __device__ void pick(uint64_t i, A& a, B& b)
{
  if constexpr (sizeof(A) == 1 && sizeof(B) == 1) { a = static_cast<A>(i); b = static_cast<B>(i >> 8); }
  else { const uint64_t h = mix(i); a = static_cast<A>(h); b = static_cast<B>(h >> 32);
         if (i & 1) { a = static_cast<A>(static_cast<int64_t>(a) % 1000); } if (i & 2) { b = static_cast<B>(static_cast<int64_t>(b) % 1000); } }
}

// F: 0 gcd, 1 lcm, 2 midpoint, 3 add_sat, 4 sub_sat, 5 mul_sat, 6 div_sat, 7 saturate_cast<A>(B)
template <class A, class B, int F>
__host__ __device__ int check(uint64_t i, int64_t* info)
{
  A a; B b;
  pick<A, B>(i, a, b);
  using C = cuda::std::common_type_t<A, B>;
  const int64_t ia = static_cast<int64_t>(a), ib = static_cast<int64_t>(b);
  int64_t got = 0, want = 0;
  if constexpr (F == 0)
  {
    want = g64(ia, ib);
    if (ia == 0 && ib == 0) return 0;
    if (want > static_cast<int64_t>((cuda::std::numeric_limits<C>::max)())) return 0; // precondition
    if ((ia < 0 && -ia > static_cast<int64_t>((cuda::std::numeric_limits<C>::max)())) || (ib < 0 && -ib > static_cast<int64_t>((cuda::std::numeric_limits<C>::max)()))) return 0;
    got = static_cast<int64_t>(cuda::std::gcd(a, b));
  }
  if constexpr (F == 1)
  {
    if (ia == 0 || ib == 0) { want = 0; }
    else { const int64_t g = g64(ia, ib); const __int128 l = (__int128) (ia < 0 ? -ia : ia) / g * (ib < 0 ? -ib : ib);
           if (l > (__int128) (cuda::std::numeric_limits<C>::max)()) return 0; want = (int64_t) l; }
    if ((ia < 0 && -ia > static_cast<int64_t>((cuda::std::numeric_limits<C>::max)())) || (ib < 0 && -ib > static_cast<int64_t>((cuda::std::numeric_limits<C>::max)()))) return 0;
    got = static_cast<int64_t>(cuda::std::lcm(a, b));
  }
  if constexpr (F == 2)
  {
    static_assert(cuda::std::is_same_v<A, B>);
    want = ia <= ib ? ia + (ib - ia) / 2 : ia - (ia - ib) / 2;
    got  = static_cast<int64_t>(cuda::std::midpoint(a, b));
  }
  if constexpr (F >= 3 && F <= 6)
  {
    static_assert(cuda::std::is_same_v<A, B>);
    const int64_t lo = static_cast<int64_t>((cuda::std::numeric_limits<A>::min)()), hi = static_cast<int64_t>((cuda::std::numeric_limits<A>::max)());
    __int128 r;
    if constexpr (F == 3) { r = (__int128) ia + ib; got = static_cast<int64_t>(cuda::std::saturating_add(a, b)); }
    if constexpr (F == 4) { r = (__int128) ia - ib; got = static_cast<int64_t>(cuda::std::saturating_sub(a, b)); }
    if constexpr (F == 5) { r = (__int128) ia * ib; got = static_cast<int64_t>(cuda::std::saturating_mul(a, b)); }
    if constexpr (F == 6) { if (ib == 0) return 0; r = (__int128) ia / ib; got = static_cast<int64_t>(cuda::std::saturating_div(a, b)); }
    want = (int64_t) (r < lo ? lo : r > hi ? hi : r);
  }
  if constexpr (F == 7)
  {
    const int64_t lo = static_cast<int64_t>((cuda::std::numeric_limits<A>::min)()), hi = static_cast<int64_t>((cuda::std::numeric_limits<A>::max)());
    const bool neg = cuda::std::is_signed_v<B> && ib < 0;
    want = neg ? (ib < lo ? lo : ib) : ((uint64_t) static_cast<uint64_t>(b) > (uint64_t) hi ? hi : ib);
    got  = static_cast<int64_t>(cuda::std::saturating_cast<A>(b));
  }
  if (got == want) return 0;
  info[0] = ia; info[1] = ib; info[2] = got; info[3] = want;
  return 1;
}

template <class A, class B, int F>
__global__ void kern(uint64_t n, unsigned long long* bad, int64_t* info)
{
  int64_t loc[4];
  for (uint64_t i = blockIdx.x * (uint64_t) blockDim.x + threadIdx.x; i < n; i += (uint64_t) gridDim.x * blockDim.x)
    if (check<A, B, F>(i, loc)) { if (atomicAdd(bad, 1ull) == 0) for (int k = 0; k < 4; ++k) info[k] = loc[k]; }
}

static const char* fn[] = {"gcd", "lcm", "midpoint", "add_sat", "sub_sat", "mul_sat", "div_sat", "saturate_cast"};

template <class A, class B, int F>
void run(const char* an, const char* bn)
{
  const uint64_t n = (sizeof(A) == 1 && sizeof(B) == 1) ? 65536 : (1ull << 24);
  unsigned long long* bad; int64_t* info;
  cudaMallocManaged(&bad, 8); cudaMallocManaged(&info, 32);
  *bad = 0;
  kern<A, B, F><<<256, 256>>>(n, bad, info);
  cudaDeviceSynchronize();
  unsigned long long hb = 0; int64_t hi[4] = {}, tmp[4];
  for (uint64_t i = 0; i < n; ++i) if (check<A, B, F>(i, tmp)) { if (hb++ == 0) for (int k = 0; k < 4; ++k) hi[k] = tmp[k]; }
  printf("%-13s(%s, %s): device %llu, host %llu wrong of %llu", fn[F], an, bn, *bad, hb, (unsigned long long) n);
  if (*bad || hb) printf("  e.g. (%lld, %lld) -> %lld, expected %lld", (long long) (hb ? hi[0] : info[0]), (long long) (hb ? hi[1] : info[1]), (long long) (hb ? hi[2] : info[2]), (long long) (hb ? hi[3] : info[3]));
  printf("\n");
  cudaFree(bad); cudaFree(info);
}

template <class T>
__host__ __device__ T fmid(T a, T b) { return cuda::std::midpoint(a, b); }

template <class T>
void fmid_sweep(const char* name)
{
  long bad = 0;
  for (uint64_t i = 0; i < (1ull << 22); ++i)
  {
    const uint64_t h = mix(i), g = mix(h);
    T a, b;
    if constexpr (sizeof(T) == 4) { uint32_t x = (uint32_t) h, y = (uint32_t) g; memcpy(&a, &x, 4); memcpy(&b, &y, 4); }
    else { memcpy(&a, &h, 8); memcpy(&b, &g, 8); }
    if (!std::isfinite(a) || !std::isfinite(b)) continue;
    const T want = (T) (((__float128) a + (__float128) b) / 2);
    const T got  = fmid(a, b);
    if (got != want && !(got == 0 && want == 0)) { if (bad++ < 3) printf("  midpoint(%a, %a) = %a, expected %a\n", (double) a, (double) b, (double) got, (double) want); }
  }
  printf("midpoint(%s) host: %ld of 2^22 random pairs not correctly rounded\n", name, bad);
}

int main()
{
  using namespace cuda::std;
  run<int8_t, uint8_t, 0>("i8", "u8");   run<uint8_t, int8_t, 0>("u8", "i8");   run<int8_t, int8_t, 0>("i8", "i8");
  run<int8_t, int, 0>("i8", "int");      run<int, unsigned, 0>("int", "unsigned"); run<long long, unsigned, 0>("ll", "unsigned");
  run<int8_t, uint8_t, 1>("i8", "u8");   run<int8_t, int8_t, 1>("i8", "i8");    run<int, unsigned, 1>("int", "unsigned");
  run<int8_t, int8_t, 2>("i8", "i8");    run<uint8_t, uint8_t, 2>("u8", "u8");  run<int, int, 2>("int", "int"); run<unsigned, unsigned, 2>("u32", "u32");
  run<int8_t, int8_t, 3>("i8", "i8");    run<uint8_t, uint8_t, 3>("u8", "u8");  run<int, int, 3>("int", "int"); run<unsigned, unsigned, 3>("u32", "u32");
  run<int8_t, int8_t, 4>("i8", "i8");    run<uint8_t, uint8_t, 4>("u8", "u8");  run<int, int, 4>("int", "int"); run<unsigned, unsigned, 4>("u32", "u32");
  run<int8_t, int8_t, 5>("i8", "i8");    run<uint8_t, uint8_t, 5>("u8", "u8");  run<int, int, 5>("int", "int"); run<unsigned, unsigned, 5>("u32", "u32");
  run<int8_t, int8_t, 6>("i8", "i8");    run<uint8_t, uint8_t, 6>("u8", "u8");  run<int, int, 6>("int", "int"); run<unsigned, unsigned, 6>("u32", "u32");
  run<int8_t, uint8_t, 7>("i8", "u8");   run<uint8_t, int8_t, 7>("u8", "i8");   run<int8_t, int, 7>("i8", "int"); run<uint8_t, long long, 7>("u8", "ll");
  run<unsigned, int, 7>("u32", "int");   run<int, unsigned, 7>("int", "u32");   run<int, long long, 7>("int", "ll"); run<unsigned short, unsigned long long, 7>("u16", "u64");
  fmid_sweep<float>("float");
  fmid_sweep<double>("double");
  return 0;
}
