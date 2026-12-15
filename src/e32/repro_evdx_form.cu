#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <stdio.h>
#include <stdlib.h>
int main() {
  int n = 1000, lw = 0, m = -1, inf = -1; double vl = 167, vu = 169;
  double *a = (double*) calloc((size_t) n * n, sizeof(double));
  for (int i = 0; i != n; ++i) a[i + (size_t) i * n] = 1 + i / 3;
  cusolverDnHandle_t h; cusolverDnCreate(&h);
  double *dA, *dW, *w; int *info;
  cudaMalloc(&dA, 8 * (size_t) n * n); cudaMalloc(&dW, 8 * n); cudaMalloc(&info, 4);
  cudaMemcpy(dA, a, 8 * (size_t) n * n, cudaMemcpyHostToDevice);
  cusolverDnDsyevdx_bufferSize(h, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_RANGE_V, CUBLAS_FILL_MODE_LOWER, n, dA, n, vl, vu, 0, 0, &m, dW, &lw);
  cudaMalloc(&w, 8 * (size_t) lw);
  cusolverDnDsyevdx(h, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_RANGE_V, CUBLAS_FILL_MODE_LOWER, n, dA, n, vl, vu, 0, 0, &m, dW, w, lw, info);
  double W[8]; cudaMemcpy(&inf, info, 4, cudaMemcpyDeviceToHost); cudaMemcpy(W, dW, 8 * (m > 8 ? 8 : m), cudaMemcpyDeviceToHost);
  printf("info=%d meig=%d (expected 6):", inf, m); for (int i = 0; i != m && i != 8; ++i) printf(" %g", W[i]); printf("\n");
}
