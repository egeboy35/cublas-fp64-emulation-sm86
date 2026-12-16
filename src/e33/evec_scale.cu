// Decisive scale test for cusolverDnDsyevd eigenvectors.
// Build ONE symmetric matrix A0 (O(1) scale) with a chosen spectrum, then solve s*A0 for s = 2^k.
// Multiplying by 2^k is exact (no rounding), and eigenvectors are scale-invariant, so the orthogonality
// ||V^T V - I||_F must be flat (~1e-15) across all k. If it blows up past some k, the solver mishandles scale.
// Also solve with scipy-style reference check omitted; the scale-invariance argument needs no reference.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static cusolverDnHandle_t sh;
static cublasHandle_t bh;
static std::mt19937_64 rng(7);

static std::vector<double> apply_h(std::vector<double> M, int n, const std::vector<double>& v)
{
  double vv = 0; for (double x : v) vv += x * x; const double c = 2.0 / vv;
  std::vector<double> vtM(n, 0.0), Mv(n, 0.0);
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) vtM[j] += v[i] * M[i + (size_t) j * n];
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) M[i + (size_t) j * n] -= c * v[i] * vtM[j];
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) Mv[i] += M[i + (size_t) j * n] * v[j];
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) M[i + (size_t) j * n] -= c * Mv[i] * v[j];
  return M;
}

static std::vector<double> build(int n, const std::vector<double>& d)
{
  std::vector<double> A((size_t) n * n, 0.0);
  for (int i = 0; i < n; ++i) A[i + (size_t) i * n] = d[i];
  std::vector<double> v1(n), v2(n);
  for (auto& x : v1) x = std::normal_distribution<double>()(rng);
  for (auto& x : v2) x = std::normal_distribution<double>()(rng);
  A = apply_h(A, n, v1); A = apply_h(A, n, v2);
  for (int j = 0; j < n; ++j) for (int i = j + 1; i < n; ++i) A[j + (size_t) i * n] = A[i + (size_t) j * n];
  return A;
}

static double* up(const std::vector<double>& h)
{ double* d; cudaMalloc(&d, h.size() * sizeof(double)); cudaMemcpy(d, h.data(), h.size() * 8, cudaMemcpyHostToDevice); return d; }

// returns orthogonality ||V^T V - I||_F and residual rel; V overwrites a copy of A
static void solve(int n, const std::vector<double>& A, double& orth, double& res, int& info, bool& nan)
{
  double* dA = up(A);
  double *dW, *work; int *dinfo, lw = 0;
  cudaMalloc(&dW, 8 * n); cudaMalloc(&dinfo, 4);
  cusolverDnDsyevd_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lw);
  cudaMalloc(&work, 8 * (size_t) lw);
  cusolverDnDsyevd(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, work, lw, dinfo);
  cudaDeviceSynchronize();
  std::vector<double> V(n * n), w(n);
  cudaMemcpy(&info, dinfo, 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(V.data(), dA, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
  cudaMemcpy(w.data(), dW, 8 * n, cudaMemcpyDeviceToHost);
  double *dV = up(V), *dVtV; cudaMalloc(&dVtV, 8 * (size_t) n * n);
  const double one = 1, zero = 0;
  cublasDgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, dV, n, dV, n, &zero, dVtV, n);
  std::vector<double> VtV(n * n);
  cudaMemcpy(VtV.data(), dVtV, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
  nan = false; double o = 0;
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { double e = VtV[i + (size_t) j * n] - (i == j ? 1.0 : 0.0); if (std::isnan(e)) nan = true; o += e * e; }
  orth = std::sqrt(o);
  // residual A V - V diag(w): recompute with A (scaled) via gemm
  double* dA2 = up(A); double* dAV; cudaMalloc(&dAV, 8 * (size_t) n * n);
  cublasDgemm(bh, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA2, n, dV, n, &zero, dAV, n);
  std::vector<double> AV(n * n); cudaMemcpy(AV.data(), dAV, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
  double af = 0, rf = 0;
  for (double x : A) af += x * x;
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) { double e = AV[i + (size_t) j * n] - w[j] * V[i + (size_t) j * n]; rf += e * e; }
  res = std::sqrt(rf) / (std::sqrt(af) + 1e-300);
  cudaFree(dA); cudaFree(dW); cudaFree(work); cudaFree(dinfo); cudaFree(dV); cudaFree(dVtV); cudaFree(dA2); cudaFree(dAV);
}

int main()
{
  cusolverDnCreate(&sh); cublasCreate(&bh);
  int ver = 0; cusolverGetVersion(&ver); printf("cuSOLVER %d\n", ver);
  const int specs = 3; const char* sn[] = {"distinct", "cluster3", "allequal"};
  for (int which = 0; which < specs; ++which)
    for (int n : {3, 8, 32})
    {
      std::vector<double> d(n);
      for (int i = 0; i < n; ++i)
        d[i] = which == 0 ? 1.0 + i : which == 1 ? 1.0 + i / 3 : 1.0; // distinct / clusters of 3 / all equal
      rng.seed(1234 + n);               // same A0 for every k within this (spec,n)
      std::vector<double> A0 = build(n, d);
      printf("\n-- %s n=%d (orthogonality ||V^T V - I|| and residual across scales 2^k)\n", sn[which], n);
      for (int k : {0, -100, -200, -300, -400, -450, -480, -500, -510, -520, 100, 300, 500})
      {
        std::vector<double> A = A0;
        double s = ldexp(1.0, k);
        for (auto& x : A) x *= s; // exact: multiply by a power of two
        double orth, res; int info; bool nan;
        solve(n, A, orth, res, info, nan);
        printf("  k=%5d  orth=%.3g  res=%.3g  info=%d%s%s\n", k, orth, res, info, nan ? " NAN" : "",
               (orth > 1e-10 || res > 1e-9 || nan) ? "   <-- BAD" : "");
      }
    }
  printf("cuda: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
