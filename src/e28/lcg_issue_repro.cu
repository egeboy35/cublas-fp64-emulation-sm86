#include <cuda/std/random>
#include <cstdio>

using E = cuda::std::linear_congruential_engine<cuda::std::uint32_t, 1664525u, 1013904223u, 0>;

__global__ void k(unsigned* out)
{
  E e;
  e.discard(1000);
  out[0] = e();
  E f;
  for (int i = 0; i < 1000; ++i) f();
  out[1] = f();
}

int main()
{
  unsigned* d; cudaMalloc(&d, 8);
  k<<<1, 1>>>(d);
  unsigned h[2];
  cudaMemcpy(h, d, 8, cudaMemcpyDeviceToHost);
  printf("%u %u\n", h[0], h[1]); // 1015568748 3200001012, should be equal

  cuda::std::linear_congruential_engine<cuda::std::uint64_t, 999999999999999999ull, 999999999999999997ull,
                                        1000000000000000009ull> g;
  g();
  printf("%llu (expected 208)\n", (unsigned long long) g());

  fflush(stdout);
  E h2;
  h2.discard(1); // host: SIGFPE
}
