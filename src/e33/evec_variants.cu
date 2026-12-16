// Does the small-norm clustered-eigenvector bug extend beyond Dsyevd? Test the 64-bit API (Xsyevd),
// complex Hermitian (Zheevd), and the generalized problem (Dsygvd, B = I), at scale 1 vs 2^-500, clustered.
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <vector>

static cusolverDnHandle_t sh;
static cublasHandle_t bh;

static double orth_d(int n, const std::vector<double>& V)
{
  double *dV, *dP; cudaMalloc(&dV, 8 * (size_t) n * n); cudaMalloc(&dP, 8 * (size_t) n * n);
  cudaMemcpy(dV, V.data(), 8 * (size_t) n * n, cudaMemcpyHostToDevice);
  double one = 1, zero = 0;
  cublasDgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, dV, n, dV, n, &zero, dP, n);
  std::vector<double> P(n * n); cudaMemcpy(P.data(), dP, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
  double s = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { double e = P[i + (size_t) j * n] - (i == j); s += e * e; }
  cudaFree(dV); cudaFree(dP); return std::sqrt(s);
}
static double orth_z(int n, const std::vector<cuDoubleComplex>& V)
{
  cuDoubleComplex *dV, *dP; cudaMalloc(&dV, 16 * (size_t) n * n); cudaMalloc(&dP, 16 * (size_t) n * n);
  cudaMemcpy(dV, V.data(), 16 * (size_t) n * n, cudaMemcpyHostToDevice);
  cuDoubleComplex one = {1, 0}, zero = {0, 0};
  cublasZgemm(bh, CUBLAS_OP_C, CUBLAS_OP_N, n, n, n, &one, dV, n, dV, n, &zero, dP, n);
  std::vector<cuDoubleComplex> P(n * n); cudaMemcpy(P.data(), dP, 16 * (size_t) n * n, cudaMemcpyDeviceToHost);
  double s = 0;
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { double re = P[i + (size_t) j * n].x - (i == j), im = P[i + (size_t) j * n].y; s += re * re + im * im; }
  cudaFree(dV); cudaFree(dP); return std::sqrt(s);
}

// real clustered A0 = Q diag(1+i/3) Q^T, Q = I - (2/n) ones ones^T
static std::vector<double> buildD(int n)
{
  std::vector<double> A((size_t) n * n); double c = 2.0 / n;
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { double acc = 0;
    for (int p = 0; p < n; ++p) { double qip = (i == p ? 1.0 : 0.0) - c, qpj = (p == j ? 1.0 : 0.0) - c; acc += qip * (1.0 + p / 3) * qpj; }
    A[i + (size_t) j * n] = acc; }
  return A;
}
// complex Hermitian clustered via the same real orthogonal Q (so A is real symmetric embedded in complex)
static std::vector<cuDoubleComplex> buildZ(int n)
{
  auto R = buildD(n);
  std::vector<cuDoubleComplex> A((size_t) n * n);
  for (size_t i = 0; i < A.size(); ++i) A[i] = {R[i], 0.0};
  return A;
}

int main()
{
  cusolverDnCreate(&sh); cublasCreate(&bh);
  int ver = 0; cusolverGetVersion(&ver); printf("cuSOLVER %d\n", ver);
  const int n = 32;
  auto AD = buildD(n);
  auto AZ = buildZ(n);
  for (int k : {0, -500})
  {
    double s = ldexp(1.0, k);
    // Xsyevd (64-bit API)
    {
      std::vector<double> A = AD; for (auto& x : A) x *= s;
      double* dA; cudaMalloc(&dA, 8 * (size_t) n * n); cudaMemcpy(dA, A.data(), 8 * (size_t) n * n, cudaMemcpyHostToDevice);
      double* dW; cudaMalloc(&dW, 8 * n); int* di; cudaMalloc(&di, 4);
      cusolverDnParams_t p; cusolverDnCreateParams(&p); size_t wd = 0, wh = 0;
      cusolverDnXsyevd_bufferSize(sh, p, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, dW, CUDA_R_64F, &wd, &wh);
      void* bd; cudaMalloc(&bd, wd ? wd : 1); std::vector<char> bhv(wh ? wh : 1); int info = 0;
      cusolverDnXsyevd(sh, p, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, dW, CUDA_R_64F, bd, wd, bhv.data(), wh, di);
      cudaDeviceSynchronize(); cudaMemcpy(&info, di, 4, cudaMemcpyDeviceToHost);
      std::vector<double> V(n * n); cudaMemcpy(V.data(), dA, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
      printf("Xsyevd  (64-bit)       k=%4d info=%d orth=%.3g%s\n", k, info, orth_d(n, V), orth_d(n, V) > 1e-10 ? "  <-- BAD" : "");
      cudaFree(dA); cudaFree(dW); cudaFree(di); cudaFree(bd); cusolverDnDestroyParams(p);
    }
    // Dsygvd (generalized, B = I)
    {
      std::vector<double> A = AD; for (auto& x : A) x *= s;
      std::vector<double> B((size_t) n * n, 0.0); for (int i = 0; i < n; ++i) B[i + (size_t) i * n] = 1.0;
      double* dA; cudaMalloc(&dA, 8 * (size_t) n * n); cudaMemcpy(dA, A.data(), 8 * (size_t) n * n, cudaMemcpyHostToDevice);
      double* dB; cudaMalloc(&dB, 8 * (size_t) n * n); cudaMemcpy(dB, B.data(), 8 * (size_t) n * n, cudaMemcpyHostToDevice);
      double* dW; cudaMalloc(&dW, 8 * n); int* di; cudaMalloc(&di, 4); int lw = 0;
      cusolverDnDsygvd_bufferSize(sh, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dB, n, dW, &lw);
      double* w; cudaMalloc(&w, 8 * (size_t) lw); int info = 0;
      cusolverDnDsygvd(sh, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dB, n, dW, w, lw, di);
      cudaDeviceSynchronize(); cudaMemcpy(&info, di, 4, cudaMemcpyDeviceToHost);
      std::vector<double> V(n * n); cudaMemcpy(V.data(), dA, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
      printf("Dsygvd  (gen, B=I)     k=%4d info=%d orth=%.3g%s\n", k, info, orth_d(n, V), orth_d(n, V) > 1e-10 ? "  <-- BAD" : "");
      cudaFree(dA); cudaFree(dB); cudaFree(dW); cudaFree(di); cudaFree(w);
    }
    // Zheevd (complex Hermitian D&C)
    {
      std::vector<cuDoubleComplex> A = AZ; for (auto& x : A) { x.x *= s; x.y *= s; }
      cuDoubleComplex* dA; cudaMalloc(&dA, 16 * (size_t) n * n); cudaMemcpy(dA, A.data(), 16 * (size_t) n * n, cudaMemcpyHostToDevice);
      double* dW; cudaMalloc(&dW, 8 * n); int* di; cudaMalloc(&di, 4); int lw = 0;
      cusolverDnZheevd_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lw);
      cuDoubleComplex* w; cudaMalloc(&w, 16 * (size_t) lw); int info = 0;
      cusolverDnZheevd(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, w, lw, di);
      cudaDeviceSynchronize(); cudaMemcpy(&info, di, 4, cudaMemcpyDeviceToHost);
      std::vector<cuDoubleComplex> V(n * n); cudaMemcpy(V.data(), dA, 16 * (size_t) n * n, cudaMemcpyDeviceToHost);
      printf("Zheevd  (complex)      k=%4d info=%d orth=%.3g%s\n", k, info, orth_z(n, V), orth_z(n, V) > 1e-10 ? "  <-- BAD" : "");
      cudaFree(dA); cudaFree(dW); cudaFree(di); cudaFree(w);
    }
  }
  printf("cuda: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
