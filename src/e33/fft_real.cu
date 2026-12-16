// cuFFT real transforms: D2Z (R2C) forward vs a naive DFT for small n, and D2Z->Z2D round-trip (should give
// input * n) for many sizes including odd, prime and highly composite, 1D batched and 2D. Reports the worst
// relative error per class. Large error or NaN is a correctness bug.
#include <cufft.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937_64 rng(5);
static double U() { return std::uniform_real_distribution<double>(-1, 1)(rng); }
static int tests = 0, flagged = 0;

static double worst_roundtrip_1d(int n, int batch)
{
  std::vector<double> in((size_t) n * batch);
  for (auto& x : in) x = U();
  double *d_in, *d_out;
  cufftDoubleComplex* d_freq;
  int nc = n / 2 + 1;
  cudaMalloc(&d_in, sizeof(double) * n * batch);
  cudaMalloc(&d_out, sizeof(double) * n * batch);
  cudaMalloc(&d_freq, sizeof(cufftDoubleComplex) * nc * batch);
  cudaMemcpy(d_in, in.data(), sizeof(double) * n * batch, cudaMemcpyHostToDevice);
  cufftHandle pf, pi;
  int dims[1] = {n};
  cufftPlanMany(&pf, 1, dims, nullptr, 1, n, nullptr, 1, nc, CUFFT_D2Z, batch);
  cufftPlanMany(&pi, 1, dims, nullptr, 1, nc, nullptr, 1, n, CUFFT_Z2D, batch);
  cufftExecD2Z(pf, d_in, d_freq);
  cufftExecZ2D(pi, d_freq, d_out);
  cudaDeviceSynchronize();
  std::vector<double> out((size_t) n * batch);
  cudaMemcpy(out.data(), d_out, sizeof(double) * n * batch, cudaMemcpyDeviceToHost);
  double worst = 0;
  for (size_t i = 0; i < in.size(); ++i)
  {
    double expect = in[i] * n; // inverse is unnormalized
    double rel = std::fabs(out[i] - expect) / (std::fabs(expect) + 1e-300);
    if (std::isnan(out[i])) rel = 1e30;
    if (rel > worst) worst = rel;
  }
  cufftDestroy(pf); cufftDestroy(pi);
  cudaFree(d_in); cudaFree(d_out); cudaFree(d_freq);
  return worst;
}

static double naive_vs_cufft(int n)
{
  std::vector<double> in(n);
  for (auto& x : in) x = U();
  int nc = n / 2 + 1;
  double* d_in;
  cufftDoubleComplex* d_freq;
  cudaMalloc(&d_in, sizeof(double) * n);
  cudaMalloc(&d_freq, sizeof(cufftDoubleComplex) * nc);
  cudaMemcpy(d_in, in.data(), sizeof(double) * n, cudaMemcpyHostToDevice);
  cufftHandle p;
  cufftPlan1d(&p, n, CUFFT_D2Z, 1);
  cufftExecD2Z(p, d_in, d_freq);
  cudaDeviceSynchronize();
  std::vector<cufftDoubleComplex> F(nc);
  cudaMemcpy(F.data(), d_freq, sizeof(cufftDoubleComplex) * nc, cudaMemcpyDeviceToHost);
  double worst = 0;
  for (int kk = 0; kk < nc; ++kk)
  {
    double re = 0, im = 0;
    for (int j = 0; j < n; ++j)
    {
      double ang = -2.0 * M_PI * kk * j / n;
      re += in[j] * cos(ang);
      im += in[j] * sin(ang);
    }
    double dr = F[kk].x - re, di = F[kk].y - im;
    double rel = std::sqrt(dr * dr + di * di) / (std::sqrt(re * re + im * im) + 1e-12);
    if (std::isnan(F[kk].x) || std::isnan(F[kk].y)) rel = 1e30;
    if (rel > worst) worst = rel;
  }
  cufftDestroy(p);
  cudaFree(d_in); cudaFree(d_freq);
  return worst;
}

static double roundtrip_2d(int nx, int ny)
{
  std::vector<double> in((size_t) nx * ny);
  for (auto& x : in) x = U();
  int nc = ny / 2 + 1;
  double *d_in, *d_out;
  cufftDoubleComplex* d_freq;
  cudaMalloc(&d_in, sizeof(double) * nx * ny);
  cudaMalloc(&d_out, sizeof(double) * nx * ny);
  cudaMalloc(&d_freq, sizeof(cufftDoubleComplex) * nx * nc);
  cudaMemcpy(d_in, in.data(), sizeof(double) * nx * ny, cudaMemcpyHostToDevice);
  cufftHandle pf, pi;
  cufftPlan2d(&pf, nx, ny, CUFFT_D2Z);
  cufftPlan2d(&pi, nx, ny, CUFFT_Z2D);
  cufftExecD2Z(pf, d_in, d_freq);
  cufftExecZ2D(pi, d_freq, d_out);
  cudaDeviceSynchronize();
  std::vector<double> out((size_t) nx * ny);
  cudaMemcpy(out.data(), d_out, sizeof(double) * nx * ny, cudaMemcpyDeviceToHost);
  double worst = 0, scale = (double) nx * ny;
  for (size_t i = 0; i < in.size(); ++i)
  {
    double expect = in[i] * scale;
    double rel = std::fabs(out[i] - expect) / (std::fabs(expect) + 1e-300);
    if (std::isnan(out[i])) rel = 1e30;
    if (rel > worst) worst = rel;
  }
  cufftDestroy(pf); cufftDestroy(pi);
  cudaFree(d_in); cudaFree(d_out); cudaFree(d_freq);
  return worst;
}

static void flag(const char* what, int a, int b, double worst, double tol)
{
  ++tests;
  if (std::isnan(worst) || worst > tol)
  {
    ++flagged;
    printf("FLAG %-18s %d %d: worstrel=%.3g (tol %.0e)\n", what, a, b, worst, tol);
  }
}

int main()
{
  printf("cuFFT real-transform checks\n");
  // round-trip 1D, single
  for (int n : {2, 3, 4, 5, 7, 8, 11, 13, 16, 17, 31, 32, 33, 64, 97, 100, 128, 127, 210, 256, 251,
                1000, 1024, 1023, 2187, 4096, 10000, 65536, 65537, 100000, 1000003})
    flag("roundtrip1d", n, 1, worst_roundtrip_1d(n, 1), 1e-10);
  // round-trip 1D batched
  for (int n : {16, 17, 100, 127, 1000, 4096})
    flag("roundtrip1d_batch", n, 64, worst_roundtrip_1d(n, 64), 1e-10);
  // naive DFT comparison (small n only)
  for (int n : {2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 16, 17, 31, 32, 60, 64, 100, 128, 127, 256, 250})
    flag("naive_vs_cufft", n, 1, naive_vs_cufft(n), 1e-10);
  // round-trip 2D
  for (int nx : {8, 15, 16, 31, 32, 100, 127, 128, 256})
    flag("roundtrip2d", nx, nx, roundtrip_2d(nx, nx), 1e-10);
  flag("roundtrip2d", 127, 251, roundtrip_2d(127, 251), 1e-10);
  flag("roundtrip2d", 1024, 1000, roundtrip_2d(1024, 1000), 1e-10);
  printf("cuda: %s\ntests %d flagged %d\n", cudaGetErrorString(cudaDeviceSynchronize()), tests, flagged);
  return 0;
}
