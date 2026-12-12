// Minimal reproducer: cuda::fma on cuda::fp64emu (accuracy "high", documented as correctly rounded) returns 0
// for fma(a, b, -(a*b)) where the exact result is the nonzero rounding error of the product.
// Build: nvcc -std=c++20 -arch=sm_86 -fmad=false -I<cccl>/libcudacxx/include fma_min.cu
#include <cuda/fpemu>

#include <cmath>
#include <cstdio>
#include <random>

__global__ void kernel(double a, double b, double c, double* out)
{
  const cuda::fp64emu ea{a}, eb{b}, ec{c};
  out[0] = (double) fma(ea, eb, ec);
  out[1] = ::fma(a, b, c);
}

int main()
{
  const double a = 3.924583669305241e-13, b = 4831732113751516.0;
  const double p = a * b; // rounded product
  const double c = -p;
  const cuda::fp64emu ea{a}, eb{b}, ec{c};
  printf("a = %.17g, b = %.17g, c = -(a*b) = %.17g\n", a, b, c);
  printf("host   std::fma(a, b, c)          = %.17g\n", std::fma(a, b, c));
  printf("host   cuda::fma(fp64emu...)      = %.17g\n", (double) fma(ea, eb, ec));
  double* out;
  cudaMallocManaged(&out, 2 * sizeof(double));
  kernel<<<1, 1>>>(a, b, c, out);
  cudaDeviceSynchronize();
  printf("device ::fma(a, b, c)             = %.17g\n", out[1]);
  printf("device cuda::fma(fp64emu...)      = %.17g\n", out[0]);

  // how often, and for which exponent gap between the product and the exact result
  std::mt19937_64 rng(1);
  long bad[200] = {}, total[200] = {};
  for (int i = 0; i < 2000000; ++i)
  {
    const double x = std::ldexp(std::uniform_real_distribution<double>(1, 2)(rng), (int) (rng() % 60) - 30);
    const double y = std::ldexp(std::uniform_real_distribution<double>(1, 2)(rng), (int) (rng() % 60) - 30);
    const double q = x * y, r = std::fma(x, y, -q);
    if (r == 0) continue;
    const int gap = std::ilogb(q) - std::ilogb(r);
    const double g = (double) fma(cuda::fp64emu{x}, cuda::fp64emu{y}, cuda::fp64emu{-q});
    total[gap]++;
    if (g != r) bad[gap]++;
  }
  printf("fma(x, y, -(x*y)) for 2M random x, y in [2^-30, 2^31): wrong results by exponent gap between x*y and the exact result\n");
  for (int gap = 0; gap < 200; ++gap)
    if (total[gap]) printf("  gap %3d: %7ld of %7ld wrong\n", gap, bad[gap], total[gap]);
  return 0;
}
