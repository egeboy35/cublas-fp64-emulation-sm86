// host-only code in a .cu file using the __float128 overloads of cuda::std (nvcc -arch=sm_86)
#include <cuda/std/cmath>
#include <cstdio>

int main() // host code only
{
  __float128 x = 7, y = 2;
  __float128 r = cuda::std::remainder(x, y);
  std::printf("%g\n", (double) r);
}
