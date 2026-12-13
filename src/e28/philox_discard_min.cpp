// philox_engine::discard loses a carry when a counter word gets max() + 1 added (w = 16 engine).
#include <cuda/std/random>
#include <cstdio>
int main()
{
  using E = cuda::std::philox_engine<cuda::std::uint16_t, 16, 4, 10, 0xCD9E, 0x9E37, 0xD251, 0xBB67>;
  E a, b;
  a.set_counter(cuda::std::array<cuda::std::uint16_t, 4>{0, 0, 0, 0xFFFF}); // X0 = 0xFFFF
  a.discard(4ull * 0xFFFF0001ull);                                       // counter += 0xFFFF0001
  b.set_counter(cuda::std::array<cuda::std::uint16_t, 4>{0, 1, 0, 0});    // expected counter: X2 = 1
  int bad = 0;
  for (int i = 0; i < 8; ++i) { unsigned x = a(), y = b(); bad += x != y; printf("%u %u\n", x, y); }
  printf(bad ? "FAIL: discard result differs from set_counter\n" : "PASS\n");
  return bad != 0;
}
