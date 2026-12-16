// Minimal, deterministic reproducer: cusolverDnDsyevd returns non-orthogonal eigenvectors (status 0, info 0)
// for a clustered symmetric matrix whose norm is small (scaled by 2^-500), while the identical matrix at scale 1
// and cusolverDnDsyevj on the small matrix are both fine. Eigenvectors are scale invariant, so scaling by a power
// of two (exact) must not change them.
// Build: A = Q D Q^T, Q = I - 2 vv^T/(v^T v) with v = (1,1,...,1) (a fixed Householder reflector),
// D = diag(1 + i/3) (eigenvalues in clusters of three). nvcc -arch=sm_86 repro_evd.cu -lcusolver -lcublas
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <stdio.h>
#include <vector>

static double orth(cublasHandle_t bh, int n, const std::vector<double>& V)
{
  double *dV, *dP;
  cudaMalloc(&dV, 8 * (size_t) n * n); cudaMalloc(&dP, 8 * (size_t) n * n);
  cudaMemcpy(dV, V.data(), 8 * (size_t) n * n, cudaMemcpyHostToDevice);
  const double one = 1, zero = 0;
  cublasDgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, dV, n, dV, n, &zero, dP, n);
  std::vector<double> P(n * n); cudaMemcpy(P.data(), dP, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
  double s = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { double e = P[i + (size_t) j * n] - (i == j); s += e * e; }
  cudaFree(dV); cudaFree(dP); return std::sqrt(s);
}

int main()
{
  const int n = 32;
  // A0 = Q diag(1 + i/3) Q^T, Q = I - (2/n) ones ones^T
  std::vector<double> D(n), A0((size_t) n * n);
  for (int i = 0; i < n; ++i) D[i] = 1.0 + i / 3;
  const double c = 2.0 / n;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
    {
      // (Q D Q)_ij = sum_p (delta_ip - c)(D_p)(delta_pj - c)
      double v = (i == j ? D[i] : 0.0);
      v -= c * D[j];       // -c * row of D at j  (from delta_ip * D_j * (-c))... accumulate properly below
      (void) v;
      double acc = 0;
      for (int p = 0; p < n; ++p)
      {
        double qip = (i == p ? 1.0 : 0.0) - c;
        double qpj = (p == j ? 1.0 : 0.0) - c;
        acc += qip * D[p] * qpj;
      }
      A0[i + (size_t) j * n] = acc;
    }
  cusolverDnHandle_t sh; cusolverDnCreate(&sh);
  cublasHandle_t bh; cublasCreate(&bh);
  int ver = 0; cusolverGetVersion(&ver); printf("cuSOLVER %d\n", ver);

  for (int k : {0, -500})
  {
    std::vector<double> A = A0; double s = ldexp(1.0, k); for (auto& x : A) x *= s;
    // syevd
    double* dA; cudaMalloc(&dA, 8 * (size_t) n * n); cudaMemcpy(dA, A.data(), 8 * (size_t) n * n, cudaMemcpyHostToDevice);
    double* dW; cudaMalloc(&dW, 8 * n); int* di; cudaMalloc(&di, 4); int lw = 0;
    cusolverDnDsyevd_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lw);
    double* w; cudaMalloc(&w, 8 * (size_t) lw);
    cusolverDnDsyevd(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, w, lw, di);
    cudaDeviceSynchronize();
    int info = 0; cudaMemcpy(&info, di, 4, cudaMemcpyDeviceToHost);
    std::vector<double> V(n * n); cudaMemcpy(V.data(), dA, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
    printf("k=%4d  syevd : info=%d  ||V^T V - I|| = %.3g\n", k, info, orth(bh, n, V));
    cudaFree(dA); cudaFree(dW); cudaFree(di); cudaFree(w);
  }
  // syevj on the small (k=-500) matrix
  {
    std::vector<double> A = A0; double s = ldexp(1.0, -500); for (auto& x : A) x *= s;
    double* dA; cudaMalloc(&dA, 8 * (size_t) n * n); cudaMemcpy(dA, A.data(), 8 * (size_t) n * n, cudaMemcpyHostToDevice);
    double* dW; cudaMalloc(&dW, 8 * n); int* di; cudaMalloc(&di, 4); int lw = 0;
    syevjInfo_t par; cusolverDnCreateSyevjInfo(&par);
    cusolverDnDsyevj_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lw, par);
    double* w; cudaMalloc(&w, 8 * (size_t) lw);
    cusolverDnDsyevj(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, w, lw, di, par);
    cudaDeviceSynchronize();
    int info = 0; cudaMemcpy(&info, di, 4, cudaMemcpyDeviceToHost);
    std::vector<double> V(n * n); cudaMemcpy(V.data(), dA, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
    printf("k=-500  syevj : info=%d  ||V^T V - I|| = %.3g\n", info, orth(bh, n, V));
  }
  return 0;
}
