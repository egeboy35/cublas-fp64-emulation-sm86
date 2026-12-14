// fp64mp2 sinpi / cospi at points where the exact answer is known: host vs device.
#include <cuda/fpmp>
#include <cstdio>
#include <cmath>

using M = cuda::fp64mp2;

__global__ void kern(const double* x, double* o, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { o[2 * i] = cuda::sinpi(M(x[i])).hi(); o[2 * i + 1] = cuda::cospi(M(x[i])).hi(); }
}

int main()
{
  const double xs[] = {-0.0, 1.0, -1.0, 2.0, 0.5, 1.5, 1e6, 1e6 + 0.5, 0x1p52 + 1, 0x1p53, 1e17, 1e300, 0x1p1000 + 0x1p948};
  const int n = sizeof xs / sizeof xs[0];
  double *x, *o;
  cudaMallocManaged(&x, n * 8); cudaMallocManaged(&o, 2 * n * 8);
  for (int i = 0; i < n; ++i) x[i] = xs[i];
  kern<<<1, 32>>>(x, o, n);
  cudaDeviceSynchronize();
  printf("%-22s %-24s %-24s | %-24s %-24s\n", "x", "sinpi host", "sinpi device", "cospi host", "cospi device");
  for (int i = 0; i < n; ++i)
    printf("%-22a %-24a %-24a | %-24a %-24a\n", x[i], cuda::sinpi(M(x[i])).hi(), o[2 * i], cuda::cospi(M(x[i])).hi(), o[2 * i + 1]);
  // the low limb is dropped: x = 1 + 2^-60 has sinpi = -pi * 2^-60 exactly to first order
  const M y(1.0, 0x1p-60);
  printf("sinpi(1 + 2^-60): host %a device-equivalent expected %a\n", cuda::sinpi(y).hi(), -M_PI * 0x1p-60);
  return 0;
}
