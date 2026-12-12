// Host-only use of the __float128 overloads of cuda::std math in a .cu file.
#include <cuda/std/cmath>
#include <cstdio>

int main()
{
  __float128 x = 7, y = 2;
#if defined(USE_SQRT)
  __float128 r = cuda::std::sqrt(x);
#else
  __float128 r = cuda::std::remainder(x, y);
#endif
  printf("%g\n", (double) r);
}
