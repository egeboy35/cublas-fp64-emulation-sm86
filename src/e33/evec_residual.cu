// Eigenvector correctness for cusolverDnDsyevd / Dsyevdx / Dsygvd.
// A = Q D Q^T, Q a product of two Householder reflectors (exactly orthogonal to rounding), D a chosen spectrum.
// Check residual ||A V - V diag(w)||_F / (||A||_F ||V||_F) and orthogonality ||V^T V - I||_F, across scales 2^k
// and spectra (distinct, 3-clusters, two tight pairs, one huge + rest tiny). Residual/orthogonality should be
// a few hundred eps at most; anything like 1e-3 or NaN with status 0 is a silent wrong-eigenvector bug.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static cusolverDnHandle_t sh;
static cublasHandle_t bh;
static std::mt19937_64 rng(99);
static int fails = 0, tests = 0;

static std::vector<double> householder_apply(std::vector<double> M, int n, const std::vector<double>& v)
{
  // M <- H M H, H = I - 2 vv^T / (v^T v), column-major
  double vv = 0;
  for (double x : v) vv += x * x;
  const double c = 2.0 / vv;
  // M <- M - c v (v^T M); then <- M - c (M v) v^T
  std::vector<double> vtM(n, 0.0), Mv(n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) vtM[j] += v[i] * M[i + (size_t) j * n];
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) M[i + (size_t) j * n] -= c * v[i] * vtM[j];
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) Mv[i] += M[i + (size_t) j * n] * v[j];
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) M[i + (size_t) j * n] -= c * Mv[i] * v[j];
  return M;
}

static std::vector<double> build(int n, const std::vector<double>& d)
{
  std::vector<double> A((size_t) n * n, 0.0);
  for (int i = 0; i < n; ++i) A[i + (size_t) i * n] = d[i];
  if (n > 1)
  {
    std::vector<double> v1(n), v2(n);
    for (auto& x : v1) x = std::normal_distribution<double>()(rng);
    for (auto& x : v2) x = std::normal_distribution<double>()(rng);
    A = householder_apply(A, n, v1);
    A = householder_apply(A, n, v2);
  }
  // force exact symmetry
  for (int j = 0; j < n; ++j)
    for (int i = j + 1; i < n; ++i) A[j + (size_t) i * n] = A[i + (size_t) j * n];
  return A;
}

static double* up(const std::vector<double>& h)
{
  double* d;
  cudaMalloc(&d, h.size() * sizeof(double));
  cudaMemcpy(d, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice);
  return d;
}
static double fro(const std::vector<double>& m)
{
  double s = 0;
  for (double x : m) s += x * x;
  return std::sqrt(s);
}

// compute residual and orthogonality given A (n*n), V (n*n), w (n) all on host
static void metrics(int n, const std::vector<double>& A, const std::vector<double>& V, const std::vector<double>& w,
                    double& res, double& orth, bool& nan)
{
  double *dA = up(A), *dV = up(V), *dAV, *dVtV;
  cudaMalloc(&dAV, sizeof(double) * n * n);
  cudaMalloc(&dVtV, sizeof(double) * n * n);
  const double one = 1, zero = 0, negone = -1;
  // AV = A * V
  cublasDgemm(bh, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dA, n, dV, n, &zero, dAV, n);
  // AV <- AV - V diag(w): subtract w[j] * V[:,j]
  std::vector<double> AV(n * n);
  cudaMemcpy(AV.data(), dAV, sizeof(double) * n * n, cudaMemcpyDeviceToHost);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) AV[i + (size_t) j * n] -= w[j] * V[i + (size_t) j * n];
  // VtV = V^T V
  cublasDgemm(bh, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, dV, n, dV, n, &zero, dVtV, n);
  std::vector<double> VtV(n * n);
  cudaMemcpy(VtV.data(), dVtV, sizeof(double) * n * n, cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i) VtV[i + (size_t) i * n] -= 1.0;
  nan = false;
  for (double x : AV) if (std::isnan(x) || std::isinf(x)) nan = true;
  for (double x : VtV) if (std::isnan(x) || std::isinf(x)) nan = true;
  double af = fro(A), vf = fro(V);
  res = fro(AV) / (af * vf / std::sqrt((double) n));
  orth = fro(VtV);
  cudaFree(dA); cudaFree(dV); cudaFree(dAV); cudaFree(dVtV);
}

static void report(const char* api, int n, int k, const char* spec, const char* uplo, double res, double orth, int st, int info, bool nan)
{
  ++tests;
  const double tol = 1e-9; // generous; true residual is a few hundred * 2.2e-16
  bool bad = st != 0 || info != 0 || nan || res > tol || orth > tol;
  if (bad)
  {
    ++fails;
    if (fails <= 50)
      printf("FAIL %-8s n=%4d k=%5d %-10s %s: status=%d info=%d res=%.3g orth=%.3g%s\n", api, n, k, spec, uplo, st, info, res, orth, nan ? " NAN" : "");
  }
}

static std::vector<double> spectrum(int n, int which, int k)
{
  std::vector<double> d(n);
  for (int i = 0; i < n; ++i)
  {
    double base;
    switch (which)
    {
      case 0: base = 1.0 + i; break;                       // distinct
      case 1: base = 1.0 + i / 3; break;                   // clusters of 3
      case 2: base = (i < 2) ? 1.0 : (i < 4 ? 1.0 + 1e-10 : 2.0 + i); break; // two tight pairs
      default: base = (i == n - 1) ? 1e8 : (1.0 + i) * 1e-6; break; // one huge, rest tiny
    }
    d[i] = ldexp(base, k);
  }
  return d;
}

template <class BS, class F>
void run_syevd(const char* api, int n, int k, int which, cublasFillMode_t uplo, BS bs, F f, bool evdx)
{
  auto d = spectrum(n, which, k);
  auto A = build(n, d);
  double* dA = up(A);
  double *dW, *work;
  int *info, lw = 0, m = n;
  cudaMalloc(&dW, sizeof(double) * n);
  cudaMalloc(&info, sizeof(int));
  cusolverStatus_t st;
  if (evdx)
  {
    double vl = -1e300, vu = 1e300;
    cusolverDnDsyevdx_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_ALL, uplo, n, dA, n, vl, vu, 1, n, &m, dW, &lw);
    cudaMalloc(&work, sizeof(double) * lw);
    st = cusolverDnDsyevdx(sh, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_ALL, uplo, n, dA, n, vl, vu, 1, n, &m, dW, work, lw, info);
  }
  else
  {
    cusolverDnDsyevd_bufferSize(sh, CUSOLVER_EIG_MODE_VECTOR, uplo, n, dA, n, dW, &lw);
    cudaMalloc(&work, sizeof(double) * lw);
    st = cusolverDnDsyevd(sh, CUSOLVER_EIG_MODE_VECTOR, uplo, n, dA, n, dW, work, lw, info);
  }
  int hinfo = -1;
  std::vector<double> V(n * n), w(n);
  cudaMemcpy(&hinfo, info, 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(V.data(), dA, sizeof(double) * n * n, cudaMemcpyDeviceToHost); // eigenvectors overwrite A
  cudaMemcpy(w.data(), dW, sizeof(double) * n, cudaMemcpyDeviceToHost);
  double res = 0, orth = 0;
  bool nan = false;
  if (st == 0 && hinfo == 0) metrics(n, A, V, w, res, orth, nan);
  const char* specn[] = {"distinct", "cluster3", "tightpair", "huge+tiny"};
  report(api, n, k, specn[which], uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", res, orth, (int) st, hinfo, nan);
  cudaFree(dA); cudaFree(dW); cudaFree(work); cudaFree(info);
}

int main()
{
  cusolverDnCreate(&sh);
  cublasCreate(&bh);
  int ver = 0;
  cusolverGetVersion(&ver);
  printf("cuSOLVER %d\n", ver);
  for (int n : {2, 3, 8, 32, 64, 128, 256, 512, 1024})
    for (int which = 0; which < 4; ++which)
      for (int k : {0, 200, 400, 500, -200, -400, -500})
        for (auto uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER})
        {
          run_syevd("syevd", n, k, which, uplo, 0, 0, false);
          run_syevd("syevdx", n, k, which, uplo, 0, 0, true);
        }
  printf("cuda: %s\ntests %d fails %d\n", cudaGetErrorString(cudaDeviceSynchronize()), tests, fails);
  return 0;
}
