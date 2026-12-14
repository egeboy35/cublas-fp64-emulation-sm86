// fp64mp2 sin / cos / tan near multiples of pi/2, where the reduced argument is small, against libquadmath.
// The header documents "within 2.9u^2 (u = 2^-53) for sin and cos, 6.9u^2 for tan" against MPFR.
#include <cuda/fpmp>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <quadmath.h>

using Q  = __float128;
using M  = cuda::fp64mp2;

__host__ __device__ M f(int k, M x) { return k == 0 ? cuda::sin(x) : k == 1 ? cuda::cos(x) : cuda::tan(x); }

__global__ void kern(int k, const double* h, const double* l, double* oh, double* ol, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { M r = f(k, M(h[i], l[i])); oh[i] = r.hi(); ol[i] = r.lo(); }
}

int main()
{
  const int n = 1 << 17;
  double *h, *l, *oh, *ol;
  cudaMallocManaged(&h, n * 8); cudaMallocManaged(&l, n * 8); cudaMallocManaged(&oh, n * 8); cudaMallocManaged(&ol, n * 8);
  std::mt19937_64 rng(3);
  std::uniform_real_distribution<double> u(0, 1);
  const Q pio2 = M_PI_2q;
  const Q u2 = ldexpq(1, -106);
  const char* fn[] = {"sin", "cos", "tan"};
  for (int k = 0; k < 3; ++k)
  {
    // x = m * pi/2 + d, m in [1, 2^19], |d| in [2^-50, 2^-2]
    for (int i = 0; i < n; ++i)
    {
      const Q m = floorq(expq(u(rng) * logq(524288.0Q))) + 1;
      const Q d = ldexpq((Q) u(rng) + 1, -(int) (2 + u(rng) * 48)) * (rng() & 1 ? 1 : -1);
      const Q x = (m * pio2 + d) * ((rng() & 1) ? 1 : -1);
      h[i] = (double) x;
      l[i] = (double) (x - (Q) h[i]);
    }
    kern<<<(n + 255) / 256, 256>>>(k, h, l, oh, ol, n);
    cudaDeviceSynchronize();
    double worst_h = 0, worst_d = 0; int wi = 0;
    long over = 0;
    // error buckets by the size of the reduced argument
    double bucket[6] = {0};
    for (int i = 0; i < n; ++i)
    {
      const Q x = (Q) h[i] + (Q) l[i];
      const Q e = k == 0 ? sinq(x) : k == 1 ? cosq(x) : tanq(x);
      const M r = f(k, M(h[i], l[i]));
      const double eh = (double) (fabsq((Q) r.hi() + (Q) r.lo() - e) / fabsq(e) / u2);
      const double ed = (double) (fabsq((Q) oh[i] + (Q) ol[i] - e) / fabsq(e) / u2);
      const double bound = k == 2 ? 6.9 : 2.9;
      over += (eh > bound) || (ed > bound);
      if (eh > worst_h) { worst_h = eh; wi = i; }
      if (ed > worst_d) worst_d = ed;
      const Q red = fabsq(remainderq(x, pio2));
      const int b = red > 1e-2Q ? 0 : red > 1e-5Q ? 1 : red > 1e-8Q ? 2 : red > 1e-11Q ? 3 : red > 1e-14Q ? 4 : 5;
      if (eh > bucket[b]) bucket[b] = eh;
    }
    char xb[64];
    quadmath_snprintf(xb, sizeof xb, "%.25Qg", (Q) h[wi] + (Q) l[wi]);
    printf("%s: max error host %.1f u^2, device %.1f u^2; %ld of %d above the documented bound; worst x = %s\n", fn[k],
           worst_h, worst_d, over, n, xb);
    printf("    max host error by |reduced argument|: >1e-2 %.1f, >1e-5 %.1f, >1e-8 %.1f, >1e-11 %.1f, >1e-14 %.1f, smaller %.1f\n",
           bucket[0], bucket[1], bucket[2], bucket[3], bucket[4], bucket[5]);
  }
  return 0;
}
