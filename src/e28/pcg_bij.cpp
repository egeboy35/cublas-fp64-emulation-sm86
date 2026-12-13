// cuda::pcg64 against an independent PCG XSL RR 128/64 implementation, the 128-bit fallback class against
// unsigned __int128, and cuda::random_bijection / __feistel_bijection for being permutations.
#include <cuda/random>
#include <cuda/iterator>
#include <cuda/__random/random_bijection.h>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

using u64 = unsigned long long;
using u128 = unsigned __int128;
int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL " __VA_ARGS__); printf("\n"); ++fails; } } while (0)

struct RefPcg64
{
  static constexpr u128 M = (u128(2549297995355413924ull) << 64) | 4865540595714422341ull;
  static constexpr u128 C = (u128(6364136223846793005ull) << 64) | 1442695040888963407ull;
  u128 s;
  explicit RefPcg64(u64 seed = 0xcafef00dd15ea5e5ull) { s = (u128(seed) + C) * M + C; }
  u64 operator()()
  {
    s = s * M + C;
    u64 x = u64(s >> 64) ^ u64(s);
    unsigned r = unsigned(s >> 122);
    return (x >> r) | (x << ((64 - r) & 63));
  }
};

int main()
{
  // 1. pcg64 vs reference, 10000th value from the docs
  {
    cuda::pcg64 e; RefPcg64 r; u64 g = 0, w = 0;
    for (int i = 0; i < 10000; ++i) { g = e(); w = r(); if (g != w) { CHECK(false, "pcg64 output %d: %llu vs %llu", i, g, w); break; } }
    printf("pcg64 10000th: %llu (ref %llu, doc 11135645891219275043)\n", g, w);
    const u64 seeds[] = {0, 1, 42, ~0ull};
    for (u64 s : seeds)
    {
      cuda::pcg64 a(s); RefPcg64 b(s);
      for (int i = 0; i < 1000; ++i) { u64 x = a(), y = b(); if (x != y) { CHECK(false, "seed %llu out %d", s, i); break; } }
    }
    std::mt19937_64 rng(5);
    for (int t = 0; t < 300; ++t)
    {
      u64 z = (t < 100) ? (u64) t : (t < 200 ? rng() % 100000 : rng());
      cuda::pcg64 a(t); a.discard(z);
      if (z < 200000) { cuda::pcg64 b(t); for (u64 k = 0; k < z; ++k) b(); CHECK(a == b, "discard(%llu) differs from stepping", z); }
      // discard composes: discard(z) == discard(z/2) + discard(z - z/2)
      cuda::pcg64 c(t); c.discard(z / 2); c.discard(z - z / 2); CHECK(a == c, "discard(%llu) does not compose", z);
    }
  }
  // 2. fallback 128-bit class vs native
  {
    std::mt19937_64 rng(9);
    auto val = [](cuda::__pcg_uint128_fallback f) { return (u128(uint64_t(f >> 64)) << 64) | uint64_t(f); };
    for (int t = 0; t < 200000; ++t)
    {
      u64 ah = rng(), al = rng(), bh = rng(), bl = rng();
      if (t % 7 == 0) ah = 0; if (t % 11 == 0) al = ~0ull; if (t % 13 == 0) bl = ~0ull;
      cuda::__pcg_uint128_fallback a(ah, al), b(bh, bl);
      u128 A = (u128(ah) << 64) | al, B = (u128(bh) << 64) | bl;
      int sh = int(rng() % 128);
      CHECK(val(a + b) == A + B, "add");
      CHECK(val(a * b) == A * B, "mul");
      CHECK(val(a ^ b) == (A ^ B), "xor");
      CHECK(val(a << sh) == (A << sh), "shl %d", sh);
      CHECK(val(a >> sh) == (A >> sh), "shr %d", sh);
      CHECK((a == b) == (A == B), "eq");
      CHECK((a > 0) == (A > 0), "gt0");
      CHECK(uint8_t(a) == uint8_t(A), "u8");
    }
  }
  // 3. feistel bijection / random_bijection: permutation of [0, n)
  {
    std::mt19937_64 rng(3);
    const u64 sizes[] = {1, 2, 3, 7, 255, 256, 257, 1000, 4096, 65535, 65536, 65537, 1u << 20, (1u << 20) + 3, 3000000};
    for (u64 n : sizes)
    {
      for (int rep = 0; rep < 3; ++rep)
      {
        cuda::random_bijection<u64> f(n, rng);
        std::vector<char> seen(n, 0);
        bool ok = f.size() == n;
        for (u64 i = 0; i < n && ok; ++i) { u64 j = f(i); if (j >= n || seen[j]) ok = false; else seen[j] = 1; }
        CHECK(ok, "random_bijection<u64>(%llu) is not a permutation of [0, n)", n);
      }
    }
    // small index types
    {
      cuda::random_bijection<uint8_t> f(uint8_t(200), rng); std::vector<char> seen(200, 0); bool ok = true;
      for (int i = 0; i < 200; ++i) { int j = f(uint8_t(i)); if (j >= 200 || seen[j]) ok = false; else seen[j] = 1; }
      CHECK(ok, "random_bijection<uint8_t>(200)");
      cuda::random_bijection<int> g(1000, rng); std::vector<char> s2(1000, 0); ok = true;
      for (int i = 0; i < 1000; ++i) { int j = g(i); if (j < 0 || j >= 1000 || s2[j]) ok = false; else s2[j] = 1; }
      CHECK(ok, "random_bijection<int>(1000)");
      cuda::random_bijection<uint8_t> h(uint8_t(255), rng); std::vector<char> s3(255, 0); ok = true;
      for (int i = 0; i < 255; ++i) { int j = h(uint8_t(i)); if (j >= 255 || s3[j]) ok = false; else s3[j] = 1; }
      CHECK(ok, "random_bijection<uint8_t>(255)");
    }
    // full power-of-two domains: odd and even bit counts, permutation check by sampling collisions is weak,
    // so do exhaustive for 2^8 .. 2^24 directly on the bijection
    for (int bits = 8; bits <= 24; ++bits)
    {
      const u64 n = 1ull << bits;
      cuda::random_bijection<u64> f(n, rng);
      std::vector<char> seen(n, 0); bool ok = true;
      for (u64 i = 0; i < n && ok; ++i) { u64 j = f(i); if (j >= n || seen[j]) ok = false; else seen[j] = 1; }
      CHECK(ok, "random_bijection(2^%d)", bits);
    }
    // 64-bit domain sizes: spot check that large n does not hang and stays in range
    const u64 big[] = {~0ull, ~0ull - 1, 1ull << 63, (1ull << 63) + 1, (1ull << 40) + 7};
    for (u64 n : big)
    {
      cuda::random_bijection<u64> f(n, rng); bool ok = true;
      for (int k = 0; k < 2000; ++k) { u64 i = rng() % n; u64 j = f(i); if (j >= n) ok = false; }
      CHECK(ok, "random_bijection(%llu) out of range", n);
      CHECK(f.size() == n, "size");
    }
  }
  printf("%d failures\n", fails);
}
