#include <cuda/std/random>
#include <cstdio>

struct max_gen
{
  using result_type = unsigned;
  static constexpr unsigned min() { return 0; }
  static constexpr unsigned max() { return 0xFFFFFFFFu; }
  unsigned operator()() { return 0xFFFFFF80u; } // any value >= 2^32 - 2^7
};

int main()
{
  max_gen g;
  printf("%a\n", cuda::std::generate_canonical<float, 24>(g));      // 0x1p+0
  cuda::std::exponential_distribution<float> e(1.0f);
  printf("%f\n", e(g));                                             // inf
}
