// nvcc -arch=sm_86 repro_sytrf.cu -lcusolver
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

int sytrf_info(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, std::vector<double> a)
{
  double *dA, *w; int *ipiv, *info, lw = 0, i = -1;
  cudaMalloc(&dA, a.size() * 8); cudaMalloc(&ipiv, n * 4); cudaMalloc(&info, 4);
  cudaMemcpy(dA, a.data(), a.size() * 8, cudaMemcpyHostToDevice);
  cusolverDnDsytrf_bufferSize(h, n, dA, n, &lw); cudaMalloc(&w, lw * 8);
  cusolverDnDsytrf(h, uplo, n, dA, n, ipiv, w, lw, info);
  cudaMemcpy(&i, info, 4, cudaMemcpyDeviceToHost);
  cudaFree(dA); cudaFree(w); cudaFree(ipiv); cudaFree(info);
  return i;
}

int main()
{
  cusolverDnHandle_t h; cusolverDnCreate(&h);
  const auto L = CUBLAS_FILL_MODE_LOWER, U = CUBLAS_FILL_MODE_UPPER;
  printf("1x1 zero matrix:           lower info=%d, upper info=%d (expected 1)\n", sytrf_info(h, L, 1, {0.0}), sytrf_info(h, U, 1, {0.0}));
  const int n = 127; std::vector<double> d(n * n, 0.0);
  for (int i = 0; i < n; ++i) d[i + i * n] = (i == 63) ? 0.0 : 1.0 + i;   // diag(1..127) with D(64,64) = 0
  printf("diag(1..127), D(64,64)=0:  lower info=%d, upper info=%d (expected 64)\n", sytrf_info(h, L, n, d), sytrf_info(h, U, n, d));
  return 0;
}
