// nvcc -arch=sm_86 repro_gesvda.cu -lcusolver
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

int main()
{
  const int m = 32, n = 16;   // A = 2^k * diag(1, ..., 16), padded with zero rows: singular values (16..1) * 2^k
  cusolverDnHandle_t h; cusolverDnCreate(&h);
  double *A, *S, *U, *V, *work; int* info;
  cudaMalloc(&A, m * n * 8); cudaMalloc(&S, n * 8); cudaMalloc(&U, m * n * 8); cudaMalloc(&V, n * n * 8); cudaMalloc(&info, 4);
  for (int k : {500, 508, -520, -540})
  {
    std::vector<double> a(m * n, 0.0);
    for (int i = 0; i < n; ++i) a[i + i * m] = std::ldexp(i + 1.0, k);
    cudaMemcpy(A, a.data(), m * n * 8, cudaMemcpyHostToDevice);
    int lw = 0, inf = -1; double rnrm = -1; std::vector<double> s(n);
    cusolverDnDgesvdaStridedBatched_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, n, m, n, A, m, m * n, S, n, U, m, m * n, V, n, n * n, &lw, 1);
    cudaMalloc(&work, lw * 8);
    cusolverStatus_t st = cusolverDnDgesvdaStridedBatched(h, CUSOLVER_EIG_MODE_VECTOR, n, m, n, A, m, m * n, S, n, U, m, m * n, V, n, n * n, work, lw, info, &rnrm, 1);
    cudaMemcpy(&inf, info, 4, cudaMemcpyDeviceToHost); cudaMemcpy(s.data(), S, n * 8, cudaMemcpyDeviceToHost); cudaFree(work);
    printf("k=%5d max|a|=%.3g status=%d info=%d h_R_nrmF=%g  S[0]/2^k=%g (expect 16)  S[15]/2^k=%g (expect 1)\n", k,
           std::ldexp(16.0, k), (int) st, inf, rnrm, std::ldexp(s[0], -k), std::ldexp(s[n - 1], -k));
  }
  return 0;
}
