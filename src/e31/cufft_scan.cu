// cuFFT accuracy scan: for every n up to NMAX and a list of large sizes, relative L2 error of C2C, R2C and C2R
// (float) against Z2Z (double), and of Z2Z against a long double naive DFT for n <= NAIVE. One line per n.
#include <cufft.h>
#include <cuda_runtime.h>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using cd = std::complex<double>;

static double rel(const std::vector<cd>& a, const std::vector<cd>& r, size_t n)
{
  long double e = 0, s = 0;
  for (size_t i = 0; i < n; ++i) { e += std::norm(a[i] - r[i]); s += std::norm(r[i]); }
  return s > 0 ? (double) std::sqrt(e / s) : (double) std::sqrt(e);
}

int main(int argc, char** argv)
{
  const int NMAX = argc > 1 ? atoi(argv[1]) : 2048, NAIVE = argc > 2 ? atoi(argv[2]) : 1024;
  int v = 0; cufftGetVersion(&v);
  printf("# cufft version %d\n# n c2c r2c c2r z2z_vs_naive\n", v);
  std::vector<long> sizes;
  for (long n = 1; n <= NMAX; ++n) sizes.push_back(n);
  for (long n : {4093L, 4099L, 8191L, 16381L, 65521L, 65537L, 131071L, 262139L, 524287L, 1048573L, 1048576L, 1048577L, 531441L, 390625L, 823543L, 2 * 65521L, 3 * 131071L, 1000003L, 2097143L, 4194301L})
    sizes.push_back(n);
  std::mt19937_64 g(7); std::uniform_real_distribution<double> u(-1, 1);
  cufftComplex* dc; cufftDoubleComplex* dz; float* dr;
  const long MAXN = 4194304 + 8;
  cudaMalloc(&dc, MAXN * sizeof(cufftComplex) * 2); cudaMalloc(&dz, MAXN * sizeof(cufftDoubleComplex) * 2); cudaMalloc(&dr, MAXN * sizeof(float) * 2);
  for (long n : sizes)
  {
    std::vector<cd> x(n);
    for (auto& z : x) z = cd(u(g), u(g));
    // reference: Z2Z on the float-rounded input, so the comparison sees only transform error
    std::vector<cufftDoubleComplex> hz(n); std::vector<cufftComplex> hc(n);
    for (long i = 0; i < n; ++i) { hc[i] = make_cuComplex((float) x[i].real(), (float) x[i].imag()); hz[i] = make_cuDoubleComplex(hc[i].x, hc[i].y); }
    cufftHandle pz, pc; double e_c2c = -1, e_r2c = -1, e_c2r = -1, e_naive = -1;
    std::vector<cd> ref(n), refr(n);
    if (cufftPlan1d(&pz, n, CUFFT_Z2Z, 1) != CUFFT_SUCCESS) { printf("%ld planZ2Z_failed\n", n); continue; }
    cudaMemcpy(dz, hz.data(), n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice);
    cufftExecZ2Z(pz, dz, dz + n, CUFFT_FORWARD);
    std::vector<cufftDoubleComplex> oz(n); cudaMemcpy(oz.data(), dz + n, n * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost);
    for (long i = 0; i < n; ++i) ref[i] = cd(oz[i].x, oz[i].y);
    // reference for the real input: transform of the real parts
    for (long i = 0; i < n; ++i) hz[i] = make_cuDoubleComplex(hc[i].x, 0);
    cudaMemcpy(dz, hz.data(), n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice);
    cufftExecZ2Z(pz, dz, dz + n, CUFFT_FORWARD);
    cudaMemcpy(oz.data(), dz + n, n * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost);
    for (long i = 0; i < n; ++i) refr[i] = cd(oz[i].x, oz[i].y);
    cufftDestroy(pz);
    if (n <= NAIVE)
    {
      std::vector<cd> nv(n);
      for (long k = 0; k < n; ++k)
      {
        std::complex<long double> s = 0;
        for (long j = 0; j < n; ++j)
        {
          const long double a = -2.0L * 3.141592653589793238462643383279502884L * (long double) ((j * k) % n) / n;
          s += std::complex<long double>(hc[j].x, hc[j].y) * std::complex<long double>(cosl(a), sinl(a));
        }
        nv[k] = cd((double) s.real(), (double) s.imag());
      }
      e_naive = rel(ref, nv, n);
    }
    if (cufftPlan1d(&pc, n, CUFFT_C2C, 1) == CUFFT_SUCCESS)
    {
      cudaMemcpy(dc, hc.data(), n * sizeof(cufftComplex), cudaMemcpyHostToDevice);
      cufftExecC2C(pc, dc, dc + n, CUFFT_FORWARD);
      std::vector<cufftComplex> o(n); cudaMemcpy(o.data(), dc + n, n * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
      std::vector<cd> a(n); for (long i = 0; i < n; ++i) a[i] = cd(o[i].x, o[i].y);
      e_c2c = rel(a, ref, n);
      cufftDestroy(pc);
    }
    const long h = n / 2 + 1;
    if (cufftPlan1d(&pc, n, CUFFT_R2C, 1) == CUFFT_SUCCESS)
    {
      std::vector<float> hr(n); for (long i = 0; i < n; ++i) hr[i] = hc[i].x;
      cudaMemcpy(dr, hr.data(), n * sizeof(float), cudaMemcpyHostToDevice);
      cufftExecR2C(pc, dr, dc);
      std::vector<cufftComplex> o(h); cudaMemcpy(o.data(), dc, h * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
      std::vector<cd> a(h); for (long i = 0; i < h; ++i) a[i] = cd(o[i].x, o[i].y);
      std::vector<cd> rr(refr.begin(), refr.begin() + h);
      e_r2c = rel(a, rr, h);
      cufftDestroy(pc);
    }
    if (cufftPlan1d(&pc, n, CUFFT_C2R, 1) == CUFFT_SUCCESS)
    {
      // input: the exact Hermitian half spectrum of the real signal (double reference, rounded); output must be n * signal
      std::vector<cufftComplex> in(h); for (long i = 0; i < h; ++i) in[i] = make_cuComplex((float) refr[i].real(), (float) refr[i].imag());
      cudaMemcpy(dc, in.data(), h * sizeof(cufftComplex), cudaMemcpyHostToDevice);
      cufftExecC2R(pc, dc, dr);
      std::vector<float> o(n); cudaMemcpy(o.data(), dr, n * sizeof(float), cudaMemcpyDeviceToHost);
      std::vector<cd> a(n), r(n); for (long i = 0; i < n; ++i) { a[i] = o[i]; r[i] = (double) hc[i].x * n; }
      e_c2r = rel(a, r, n);
      cufftDestroy(pc);
    }
    printf("%ld %.3e %.3e %.3e %.3e\n", n, e_c2c, e_r2c, e_c2r, e_naive);
    if (cudaGetLastError() != cudaSuccess) { printf("%ld cuda_error\n", n); }
  }
  return 0;
}
