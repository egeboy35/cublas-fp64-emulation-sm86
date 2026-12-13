// cost of operator() and discard() for engines that now go through __lce_mulmod (host, g++ -O2)
#include <cuda/std/random>
#include <chrono>
#include <cstdio>

template <class E>
void bench(const char* name)
{
  E e;
  unsigned long long sink = 0;
  const int N = 20000000;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) sink += e();
  auto t1 = std::chrono::steady_clock::now();
  E d;
  const int M = 200000;
  for (int i = 0; i < M; ++i) d.discard((1ull << 40) + i);
  auto t2 = std::chrono::steady_clock::now();
  printf("%-44s operator() %6.2f ns   discard(2^40) %8.1f ns   (%llu)\n", name,
         std::chrono::duration<double, std::nano>(t1 - t0).count() / N,
         std::chrono::duration<double, std::nano>(t2 - t1).count() / M, sink + (unsigned long long) d());
}

int main()
{
  bench<cuda::std::minstd_rand>("minstd_rand (Schrage, unchanged)");
  bench<cuda::std::linear_congruential_engine<cuda::std::uint64_t, 6364136223846793005ull, 1442695040888963407ull, 0>>(
    "MMIX, m = 2^64 (wrapping, unchanged)");
  bench<cuda::std::linear_congruential_engine<cuda::std::uint64_t, 999999999999999999ull, 999999999999999997ull,
                                              1000000000000000009ull>>("a, c near m = 1e18+9 (now mulmod)");
  bench<cuda::std::linear_congruential_engine<cuda::std::uint32_t, 2147483649u, 0, 4294967291u>>(
    "uint32 a = 2^31+1, m = 2^32-5 (now 64-bit)");
}
