#include <cuda/std/limits>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>

int main()
{
  using L = cuda::std::numeric_limits<__nv_fp8_e4m3>;
  int e;
  std::frexp(float(L::min()), &e);
  printf("min_exponent %d, frexp(min) %d\n", L::min_exponent, e); // -6, -5
  std::frexp(float(L::max()), &e);
  printf("max_exponent %d, frexp(max) %d\n", L::max_exponent, e); // 8, 9
  using F = cuda::std::numeric_limits<float>;
  std::frexp(F::min(), &e);
  printf("float: min_exponent %d, frexp(min) %d\n", F::min_exponent, e); // -125, -125
}
