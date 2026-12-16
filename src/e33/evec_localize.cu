// Localize the syevd eigenvector-at-small-scale bug: compare syevd (divide & conquer), syevj (Jacobi) and
// syevdx on the same matrices across scale. Also dump one failing matrix (cluster3 n=32, k=-500) to a text
// file for an independent LAPACK (SciPy) check.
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
{ double* d; cudaMalloc(&d, h.size() * 8); cudaMemcpy(d, h.data(), h.size() * 8, cudaMemcpyHostToDevice); return d; }

static double orthogonality(int n, const std::vector<double>& V)
{
  double* dV = up(V); double* dVtV; cudaMalloc(&dVtV, 8 * (size_t) n * n);
  const double one = 1, zero = 0;
  cublasDgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, dV, n, dV, n, &zero, dVtV, n);
  std::vector<double> VtV(n * n); cudaMemcpy(VtV.data(), dVtV, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
  double o = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { double e = VtV[i + (size_t) j * n] - (i == j ? 1.0 : 0.0); o += e * e; }
  cudaFree(dV); cudaFree(dVtV); return std::sqrt(o);
}

static double run_syevd(int n, const std::vector<double>& A, int& info)
{
  double* dA = up(A); double* dW; int* di; int lw = 0;
  cudaMalloc(&dW, 8 * n); cudaMalloc(&di, 4);
  cusolverDnDsyevd_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lw);
  double* w; cudaMalloc(&w, 8 * (size_t) lw);
  cusolverDnDsyevd(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, w, lw, di);
  cudaDeviceSynchronize();
  cudaMemcpy(&info, di, 4, cudaMemcpyDeviceToHost);
  std::vector<double> V(n * n); cudaMemcpy(V.data(), dA, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
  cudaFree(dA); cudaFree(dW); cudaFree(w); cudaFree(di);
  return orthogonality(n, V);
}
static double run_syevj(int n, const std::vector<double>& A, int& info)
{
  double* dA = up(A); double* dW; int* di; int lw = 0;
  cudaMalloc(&dW, 8 * n); cudaMalloc(&di, 4);
  syevjInfo_t par; cusolverDnCreateSyevjInfo(&par);
  cusolverDnDsyevj_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, &lw, par);
  double* w; cudaMalloc(&w, 8 * (size_t) lw);
  cusolverDnDsyevj(sh, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dW, w, lw, di, par);
  cudaDeviceSynchronize();
  cudaMemcpy(&info, di, 4, cudaMemcpyDeviceToHost);
  std::vector<double> V(n * n); cudaMemcpy(V.data(), dA, 8 * (size_t) n * n, cudaMemcpyDeviceToHost);
  cudaFree(dA); cudaFree(dW); cudaFree(w); cudaFree(di); cusolverDnDestroySyevjInfo(par);
  return orthogonality(n, V);
}

int main()
{
  cusolverDnCreate(&sh); cublasCreate(&bh);
  int ver = 0; cusolverGetVersion(&ver); printf("cuSOLVER %d\n", ver);
  struct Case { const char* name; int n; int which; };
  Case cases[] = {{"cluster3", 32, 1}, {"allequal", 16, 2}};
  for (auto cs : cases)
  {
    int n = cs.n;
    std::vector<double> d(n);
    for (int i = 0; i < n; ++i) d[i] = cs.which == 1 ? 1.0 + i / 3 : 1.0;
    rng.seed(1234 + n);
    std::vector<double> A0 = build(n, d);
    printf("\n== %s n=%d : orthogonality by method across scale\n", cs.name, n);
    printf("   %6s  %12s  %12s\n", "k", "syevd(D&C)", "syevj(Jacobi)");
    for (int k : {0, -450, -470, -480, -490, -500, -510, -520})
    {
      std::vector<double> A = A0; double s = ldexp(1.0, k); for (auto& x : A) x *= s;
      int i1, i2;
      double od = run_syevd(n, A, i1);
      double oj = run_syevj(n, A, i2);
      printf("   %6d  %12.3g  %12.3g   (info %d/%d)%s\n", k, od, oj, i1, i2, (od > 1e-10 && oj < 1e-10) ? "  syevd BAD, syevj OK" : "");
      // dump the cluster3 n=32 k=-500 matrix for an external LAPACK check
      if (cs.which == 1 && k == -500)
      {
        FILE* f = fopen("/root/lab/evec_bad_matrix.txt", "w");
        fprintf(f, "%d\n", n);
        for (int i = 0; i < n; ++i) { for (int j = 0; j < n; ++j) fprintf(f, "%.17e ", A[i + (size_t) j * n]); fprintf(f, "\n"); }
        fclose(f);
      }
    }
  }
  printf("cuda: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
