// Random sweep of 3-argument cuda::std::hypot for float and double against a binary128 reference, host and device.
// Reports spurious infinities and the largest error in ulps.
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <random>
#include <vector>
#include <quadmath.h>

template <class T>
__global__ void kern(const T* in, T* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = cuda::std::hypot(in[3 * i], in[3 * i + 1], in[3 * i + 2]);
}

template <class T>
double ulp_err(T got, __float128 exact)
{
  T e = (T) exact;
  if (std::isinf(e)) return std::isinf(got) ? 0 : 1e30; // a true overflow is not an error
  if (std::isinf(got)) return 1e30;
  T u = std::nextafter(std::fabs(e), (T) INFINITY) - std::fabs(e);
  return (double) fabsq(((__float128) got - exact) / (__float128) u);
}

template <class T>
void sweep(const char* name, int emin, int emax, int n, unsigned seed)
{
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int> ed(emin, emax);
  std::uniform_real_distribution<double> md(1.0, 2.0);
  std::uniform_int_distribution<int> spread(0, 40);
  std::vector<T> in(3 * n);
  for (int i = 0; i < n; ++i)
  {
    int e = ed(rng);
    for (int k = 0; k < 3; ++k)
    {
      // arguments of similar size (within 2^40 of each other) are where the sum matters
      in[3 * i + k] = (T) std::ldexp(md(rng), e - spread(rng) * (k > 0 && (rng() & 1)));
    }
  }
  T *din, *dout;
  cudaMalloc(&din, in.size() * sizeof(T));
  cudaMalloc(&dout, n * sizeof(T));
  cudaMemcpy(din, in.data(), in.size() * sizeof(T), cudaMemcpyHostToDevice);
  kern<<<(n + 255) / 256, 256>>>(din, dout, n);
  std::vector<T> dev(n);
  cudaMemcpy(dev.data(), dout, n * sizeof(T), cudaMemcpyDeviceToHost);
  long inf_h = 0, inf_d = 0, big_h = 0, big_d = 0;
  double max_h = 0, max_d = 0;
  for (int i = 0; i < n; ++i)
  {
    T x = in[3 * i], y = in[3 * i + 1], z = in[3 * i + 2];
    __float128 a = x, b = y, c = z;
    __float128 exact = sqrtq(a * a + b * b + c * c);
    T h = cuda::std::hypot(x, y, z);
    double eh = ulp_err(h, exact), ed2 = ulp_err(dev[i], exact);
    if (eh >= 1e30) ++inf_h; else if (eh > max_h) max_h = eh;
    if (ed2 >= 1e30) ++inf_d; else if (ed2 > max_d) max_d = ed2;
    big_h += (eh > 2 && eh < 1e30);
    big_d += (ed2 > 2 && ed2 < 1e30);
  }
  printf("%s exponents [%d, %d], %d triples: host inf %ld, >2 ulp %ld, max %.2f ulp | device inf %ld, >2 ulp %ld, max %.2f ulp\n",
         name, emin, emax, n, inf_h, big_h, max_h, inf_d, big_d, max_d);
  cudaFree(din);
  cudaFree(dout);
}

int main()
{
  const int n = 1 << 22;
  sweep<float>("float ", -149, 127, n, 1);
  sweep<float>("float ", 60, 64, n, 2);
  sweep<float>("float ", -66, -60, n, 3);
  sweep<double>("double", -1074, 1023, n, 4);
  sweep<double>("double", 508, 512, n, 5);
  sweep<double>("double", -514, -508, n, 6);
  return 0;
}
