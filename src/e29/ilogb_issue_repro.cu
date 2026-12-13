#include <cuda/std/cmath>
#include <cfloat>
#include <cstdio>

__global__ void k()
{
  printf("device: ilogb %d, logb %g\n", cuda::std::ilogb(FLT_TRUE_MIN), cuda::std::logb(FLT_TRUE_MIN));
}

int main()
{
  printf("host:   ilogb %d, logb %g (expected -149, -149)\n", cuda::std::ilogb(FLT_TRUE_MIN), cuda::std::logb(FLT_TRUE_MIN));
  k<<<1, 1>>>();
  cudaDeviceSynchronize();
}
