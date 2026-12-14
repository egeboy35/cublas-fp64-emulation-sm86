// Exactly singular symmetric matrices: LAPACK ?sytrf returns info = i > 0 when D(i,i) is exactly zero.
// Compares the new cusolverDnXsytrf (CUDA 13.5) with the legacy cusolverDnDsytrf on the same inputs.
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

#ifndef HAVE_XSYTRF
#  define HAVE_XSYTRF 1
#endif

static cusolverDnHandle_t H;

static void run(const char* name, int n, std::vector<double> a, cublasFillMode_t uplo)
{
  double* dA; int* info; cudaMalloc(&dA, a.size() * 8); cudaMalloc(&info, 4);
  // legacy 32-bit API
  cudaMemcpy(dA, a.data(), a.size() * 8, cudaMemcpyHostToDevice); cudaMemset(info, 0xff, 4);
  int* ipiv32; cudaMalloc(&ipiv32, std::max(n, 1) * 4); int lw = 0;
  cusolverDnDsytrf_bufferSize(H, n, dA, n, &lw); double* w; cudaMalloc(&w, std::max(lw, 1) * 8);
  int st1 = cusolverDnDsytrf(H, uplo, n, dA, n, ipiv32, w, lw, info);
  int i1 = 0; cudaMemcpy(&i1, info, 4, cudaMemcpyDeviceToHost);
  cudaFree(w); cudaFree(ipiv32);
  printf("%-44s %s legacy Dsytrf: status=%d info=%d", name, uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", st1, i1);
#if HAVE_XSYTRF
  cusolverDnParams_t P; cusolverDnCreateParams(&P);
  cudaMemcpy(dA, a.data(), a.size() * 8, cudaMemcpyHostToDevice); cudaMemset(info, 0xff, 4);
  int64_t* ipiv; cudaMalloc(&ipiv, std::max(n, 1) * 8); size_t db = 0, hb = 0;
  cusolverDnXsytrf_bufferSize(H, P, uplo, n, CUDA_R_64F, dA, n, ipiv, CUDA_R_64F, &db, &hb);
  void* wd; cudaMalloc(&wd, std::max<size_t>(db, 1)); void* wh = malloc(std::max<size_t>(hb, 1));
  int st2 = cusolverDnXsytrf(H, P, uplo, n, CUDA_R_64F, dA, n, ipiv, CUDA_R_64F, wd, db, wh, hb, info);
  int i2 = 0; cudaMemcpy(&i2, info, 4, cudaMemcpyDeviceToHost);
  std::vector<double> f(a.size()); cudaMemcpy(f.data(), dA, f.size() * 8, cudaMemcpyDeviceToHost);
  int zeros = 0; for (int i = 0; i < n; ++i) zeros += f[i + (size_t) i * n] == 0.0;
  printf(" | Xsytrf: status=%d info=%d, exact zeros on the diagonal of D: %d", st2, i2, zeros);
  cudaFree(wd); free(wh); cudaFree(ipiv); cusolverDnDestroyParams(P);
#endif
  printf("\n");
  cudaFree(dA); cudaFree(info);
}

int main()
{
  int v = 0; cusolverGetVersion(&v); printf("cusolver %d (expected info: the index of the first zero pivot, > 0)\n", v);
  cusolverDnCreate(&H);
  std::mt19937_64 g(5); std::uniform_real_distribution<double> u(-1, 1);
  for (cublasFillMode_t uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER})
  {
    run("n = 0 (info preset to -1)", 0, {}, uplo);
    run("1x1 zero matrix", 1, {0.0}, uplo);
    run("2x2 zero matrix", 2, {0, 0, 0, 0}, uplo);
    for (int n : {3, 7, 64, 65, 127, 128, 129, 255, 257})
    {
      const int j = n / 2;
      std::vector<double> d((size_t) n * n, 0.0);
      for (int i = 0; i < n; ++i) d[i + (size_t) i * n] = i == j ? 0.0 : 1.0 + i;
      char nm[64]; snprintf(nm, sizeof nm, "diag(1..%d), D(%d,%d) = 0", n, j + 1, j + 1); run(nm, n, d, uplo);
      std::vector<double> s((size_t) n * n);
      for (int c = 0; c < n; ++c) for (int r = c; r < n; ++r) s[r + (size_t) c * n] = s[c + (size_t) r * n] = u(g);
      for (int i = 0; i < n; ++i) s[i + (size_t) j * n] = s[j + (size_t) i * n] = 0.0;
      snprintf(nm, sizeof nm, "random %dx%d, row/col %d zero", n, n, j + 1); run(nm, n, s, uplo);
    }
  }
  return 0;
}
