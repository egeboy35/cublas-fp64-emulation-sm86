#include <cuda/std/random>
#include <cstdio>
int main()
{
  using E = cuda::std::philox_engine<cuda::std::uint16_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>;
  E a, b, c;
  a.set_counter(cuda::std::array<cuda::std::uint16_t, 4>{0, 0, 0, 0xFFFF});
  a.discard(4ull * 0xFFFF0001ull);
  b.set_counter(cuda::std::array<cuda::std::uint16_t, 4>{0, 1, 0, 0});
  c.set_counter(cuda::std::array<cuda::std::uint16_t, 4>{0, 0, 0, 0});
  printf("after discard %u %u | want {0,1,0,0}: %u %u | buggy {0,0,0,0}: %u %u\n", (unsigned) a(), (unsigned) a(),
         (unsigned) b(), (unsigned) b(), (unsigned) c(), (unsigned) c());
}
