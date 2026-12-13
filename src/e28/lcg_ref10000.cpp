// 10000th output of default-seeded (seed 1) LCGs, exact 128-bit arithmetic, plus a seed_seq check value
#include <cstdint>
#include <cstdio>
#include <limits>
typedef unsigned long long u64;
typedef unsigned __int128 u128;

template <class U> u64 v10000(const char* name, u64 a, u64 c, u64 m)
{
  const u128 M = m == 0 ? (u128(1) << std::numeric_limits<U>::digits) : u128(m);
  u128 x = 1;
  for (int k = 0; k < 10000; ++k) x = (u128(a) * x + c) % M;
  printf("%-40s %llu\n", name, (u64) x);
  return (u64) x;
}

int main()
{
  v10000<uint32_t>("uint32 1664525 1013904223 0", 1664525, 1013904223, 0);
  v10000<uint64_t>("uint64 MMIX 0", 6364136223846793005ull, 1442695040888963407ull, 0);
  v10000<uint16_t>("uint16 25173 13849 0", 25173, 13849, 0);
  v10000<uint8_t>("uint8 5 3 0", 5, 3, 0);
  v10000<uint32_t>("uint32 2147483649 0 4294967291", 2147483649u, 0, 4294967291u);
  v10000<uint64_t>("uint64 1e18 family", 999999999999999999ull, 999999999999999997ull, 1000000000000000009ull);
  v10000<uint64_t>("uint64 3 1 5e18", 3, 1, 5000000000000000000ull);
  v10000<uint64_t>("uint64 2^32+15 0 2^63-25", 4294967311ull, 0, 9223372036854775783ull);
  v10000<uint32_t>("minstd_rand check (399268537)", 48271, 0, 2147483647);
  v10000<uint32_t>("minstd_rand0 check (1043618065)", 16807, 0, 2147483647);
  v10000<uint64_t>("uint64 2 0 2^63+2 (even m)", 2, 0, 9223372036854775810ull);
  v10000<uint64_t>("uint64 MMIX a, c, m = 2^64-2 (even m)", 6364136223846793005ull, 1442695040888963407ull, 18446744073709551614ull);
  v10000<uint32_t>("uint32 2^31+1 1 2^32-2 (even m)", 2147483649u, 1, 4294967294u);
}
