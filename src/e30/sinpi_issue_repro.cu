#include <cuda/fpmp>
#include <cstdio>
using M = cuda::fp64mp2;

__global__ void k(double* o)
{
  o[0] = cuda::sinpi(M(0x1p53)).hi();
  o[1] = cuda::cospi(M(0x1p53, 1.0)).hi();
  o[2] = cuda::sinpi(M(1.0, 0x1p-60)).hi();
}

int main()
{
  double* o;
  cudaMallocManaged(&o, 3 * sizeof(double));
  k<<<1, 1>>>(o);
  cudaDeviceSynchronize();
  printf("sinpi(2^53):         host %a, device %a, expected 0\n", cuda::sinpi(M(0x1p53)).hi(), o[0]);
  printf("cospi((2^53, 1)):    host %a, device %a, expected -1\n", cuda::cospi(M(0x1p53, 1.0)).hi(), o[1]);
  printf("sinpi((1, 2^-60)):   host %a, device %a, expected -0x1.921fb54442d18p-59\n", cuda::sinpi(M(1.0, 0x1p-60)).hi(), o[2]);
}
