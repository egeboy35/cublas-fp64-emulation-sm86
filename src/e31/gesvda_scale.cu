// cusolverDnDgesvdaStridedBatched on A = 2^k * diag(1, ..., 16) padded to 32 x 16. The singular values are
// exactly 16 * 2^k, ..., 1 * 2^k for every k, as cusolverDnDgesvd returns them. Batch of 1.
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

int main()
{
  const int m = 32, n = 16;
  int v = 0; cusolverGetVersion(&v);
  printf("cusolver %d\n", v);
  cusolverDnHandle_t h; cusolverDnCreate(&h);
  double *A, *S, *U, *V, *work; int* info;
  cudaMalloc(&A, m * n * 8); cudaMalloc(&S, n * 8); cudaMalloc(&U, m * n * 8); cudaMalloc(&V, n * n * 8); cudaMalloc(&info, 4);
  printf("%6s %5s %12s %24s %24s %12s\n", "k", "info", "h_R_nrmF", "S[0] / 2^k (expect 16)", "S[15] / 2^k (expect 1)", "gesvd S[0]/2^k");
  for (int k : {0, 400, 500, 508, 510, 511, 512, 520, 600, 1000, -400, -500, -508, -510, -512, -520, -540, -1000})
  {
    std::vector<double> a(m * n, 0.0);
    for (int i = 0; i < n; ++i) a[i + i * m] = std::ldexp(i + 1.0, k);
    cudaMemcpy(A, a.data(), m * n * 8, cudaMemcpyHostToDevice);
    int lw = 0;
    cusolverDnDgesvdaStridedBatched_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, n, m, n, A, m, m * n, S, n, U, m, m * n, V, n, n * n, &lw, 1);
    cudaMalloc(&work, lw * 8);
    double rn = -1;
    cusolverStatus_t st = cusolverDnDgesvdaStridedBatched(h, CUSOLVER_EIG_MODE_VECTOR, n, m, n, A, m, m * n, S, n, U, m, m * n, V, n, n * n, work, lw, info, &rn, 1);
    cudaFree(work);
    int inf = 0; std::vector<double> s(n);
    cudaMemcpy(&inf, info, 4, cudaMemcpyDeviceToHost); cudaMemcpy(s.data(), S, n * 8, cudaMemcpyDeviceToHost);
    // reference: gesvd on the same matrix
    cudaMemcpy(A, a.data(), m * n * 8, cudaMemcpyHostToDevice);
    int lw2 = 0; cusolverDnDgesvd_bufferSize(h, m, n, &lw2); cudaMalloc(&work, lw2 * 8);
    cusolverDnDgesvd(h, 'N', 'N', m, n, A, m, S, nullptr, m, nullptr, n, work, lw2, nullptr, info);
    cudaFree(work);
    std::vector<double> s2(n); cudaMemcpy(s2.data(), S, n * 8, cudaMemcpyDeviceToHost);
    printf("%6d %5d %12.3g %24.17g %24.17g %12.6g   status=%d\n", k, inf, rn, std::ldexp(s[0], -k), std::ldexp(s[n - 1], -k), std::ldexp(s2[0], -k), (int) st);
  }
  return 0;
}
