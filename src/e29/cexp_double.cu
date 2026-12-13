// cuda::std::exp(complex<double>) error against libquadmath, as a function of the real part.
#include <cuda/std/complex>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <quadmath.h>

__global__ void kern(const cuda::std::complex<double>* in, cuda::std::complex<double>* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = cuda::std::exp(in[i]);
}

double err_eps(cuda::std::complex<double> z, cuda::std::complex<double> got)
{
  __float128 e = expq((__float128) z.real());
  __float128 rr = e * cosq((__float128) z.imag()), ri = e * sinq((__float128) z.imag());
  __float128 mag = e;
  if (mag < (__float128) 2.2250738585072014e-308 || mag > (__float128) 1.7976931348623157e308) return -1;
  __float128 dr = (__float128) got.real() - rr, di = (__float128) got.imag() - ri;
  return (double) (sqrtq(dr * dr + di * di) / mag / (__float128) 2.220446049250313e-16);
}

int main()
{
  const double xs[] = {-700, -500, -300, -100, -10, 1, 10, 100, 300, 500, 700, 709};
  const int per = 20000;
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> im(-3.0, 3.0), jit(0.0, 1.0);
  std::vector<cuda::std::complex<double>> in;
  for (double x : xs)
    for (int k = 0; k < per; ++k) in.push_back({x + jit(rng) * (x == 709 ? 0.7 : 1.0), (k == 0) ? 0.0 : im(rng)});
  const int n = in.size();
  cuda::std::complex<double>*din, *dout;
  cudaMalloc(&din, n * sizeof(in[0]));
  cudaMalloc(&dout, n * sizeof(in[0]));
  cudaMemcpy(din, in.data(), n * sizeof(in[0]), cudaMemcpyHostToDevice);
  kern<<<(n + 255) / 256, 256>>>(din, dout, n);
  std::vector<cuda::std::complex<double>> dev(n);
  cudaMemcpy(dev.data(), dout, n * sizeof(in[0]), cudaMemcpyDeviceToHost);
  int idx = 0;
  for (double x : xs)
  {
    double mh = 0, md = 0;
    for (int k = 0; k < per; ++k, ++idx)
    {
      mh = std::fmax(mh, err_eps(in[idx], cuda::std::exp(in[idx])));
      md = std::fmax(md, err_eps(in[idx], dev[idx]));
    }
    printf("Re z in [%5.0f, %5.0f): max error host %7.1f eps, device %7.1f eps\n", x, x + 1, mh, md);
  }
  const cuda::std::complex<double> z(700.0, 0.0);
  printf("exp(complex<double>(700, 0)).real() = %.17g, std::exp(700.) = %.17g\n", cuda::std::exp(z).real(), std::exp(700.0));
  return 0;
}
