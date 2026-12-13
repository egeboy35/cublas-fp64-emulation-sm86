// minimal: linear_congruential_engine with m = 0 (modulus 2^w), and the large a, c case
#include <cuda/std/random>
#include <cstdio>
#include <cstdint>
#include <cstring>

int main(int argc, char** argv)
{
  const char* which = argc > 1 ? argv[1] : "m0";
  if (!strcmp(which, "m0"))
  {
    cuda::std::linear_congruential_engine<uint32_t, 1664525, 1013904223, 0> e;  // Numerical Recipes, m = 2^32
    printf("constructed\n"); fflush(stdout);
    uint32_t a = e(); printf("1st %u\n", a); fflush(stdout);
    uint32_t b = e(); printf("2nd %u (want %u)\n", b, (uint32_t) (1664525u * a + 1013904223u));
  }
  else if (!strcmp(which, "m0_64"))
  {
    cuda::std::linear_congruential_engine<uint64_t, 6364136223846793005ull, 1442695040888963407ull, 0> e;  // MMIX
    printf("constructed\n"); fflush(stdout);
    uint64_t a = e(); printf("1st %llu\n", (unsigned long long) a); fflush(stdout);
  }
  else if (!strcmp(which, "m0_seed0"))
  {
    cuda::std::linear_congruential_engine<uint32_t, 1664525, 1013904223, 0> e(0);
    printf("seed 0: %u\n", e());
  }
  else
  {
    // a and c close to m = 1e18 + 9, seed 1: x1 = m - 22, x2 = 208
    cuda::std::linear_congruential_engine<uint64_t, 999999999999999999ull, 999999999999999997ull, 1000000000000000009ull> e(1);
    unsigned long long x1 = e(), x2 = e();
    printf("x1 = %llu (want 999999999999999987)\nx2 = %llu (want 208)\n", x1, x2);
  }
}
