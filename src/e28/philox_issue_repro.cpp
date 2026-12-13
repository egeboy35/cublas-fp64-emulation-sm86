#include <cuda/std/random>
#include <cstdio>

int main()
{
  // 1. mulhi for w = 16 in a 32-bit type: the 10000th value should be 18067
  cuda::std::philox_engine<cuda::std::uint32_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67> e;
  unsigned v = 0;
  for (int i = 0; i < 10000; ++i) v = e();
  printf("%u (expected 18067)\n", v);

  // 2. discard carry: counter {X0..X3} = {0xFFFF, 0, 0, 0} plus 0xFFFF0001 blocks must give {0, 0, 1, 0}
  using E = cuda::std::philox_engine<cuda::std::uint16_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>;
  E a, b;
  a.set_counter({0, 0, 0, 0xFFFF});
  a.discard(4ull * 0xFFFF0001ull);
  b.set_counter({0, 1, 0, 0});
  printf("%u %u (should be equal)\n", unsigned(a()), unsigned(b()));
}
