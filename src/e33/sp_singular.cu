// cusolverSp csrlsvqr / csrlsvchol (device and host) and csrlsvluHost: the "singularity" output for exactly
// singular matrices. Documented: -1 if A is invertible (SPD for chol), otherwise the first index j with a zero
// (or below tol) diagonal of R / L / U. A = tridiagonal SPD (4 on the diagonal, -1 off it) with row and column k
// zeroed, so A is exactly singular at k. Controls (no zero) must give -1.
#include <cuda_runtime.h>
#include <cusolverSp.h>
#include <cusparse.h>

#include <cstdio>
#include <vector>

static cusolverSpHandle_t sh;
static cusparseMatDescr_t descr;
static int tests = 0, fails = 0;

struct Csr { std::vector<int> rp, ci; std::vector<double> v; };

static Csr make(int n, int k)
{
  Csr c;
  c.rp.push_back(0);
  for (int i = 0; i < n; ++i)
  {
    for (int j = i - 1; j <= i + 1; ++j)
    {
      if (j < 0 || j >= n) continue;
      double val = (i == j) ? 4.0 : -1.0;
      if (i == k || j == k) val = 0.0; // keep the entry structurally, value 0
      c.ci.push_back(j);
      c.v.push_back(val);
    }
    c.rp.push_back((int) c.ci.size());
  }
  return c;
}

template <class T> T* up(const std::vector<T>& h)
{
  T* d;
  cudaMalloc(&d, h.size() * sizeof(T));
  cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}

static void check(const char* api, int n, int k, int reorder, int got, int st)
{
  ++tests;
  // with reorder = 0 the first zero pivot is at k; with reordering only "singular or not" is checked
  bool ok = st == 0 && (k < 0 ? got == -1 : (reorder ? got >= 0 : got == k));
  if (!ok)
  {
    ++fails;
    if (fails <= 40) printf("FAIL %-14s n=%6d k=%6d reorder=%d: singularity=%d status=%d (expected %s)\n", api, n, k, reorder, got, st, k < 0 ? "-1" : (reorder ? ">= 0" : "k"));
  }
}

int main()
{
  cusolverSpCreate(&sh);
  cusparseCreateMatDescr(&descr);
  cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL);
  cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO);
  const double tol = 1e-12;
  for (int n : {1, 2, 3, 10, 64, 100, 1000, 10000, 100000})
  {
    for (int k : {-1, 0, n / 2, n - 1})
    {
      if (n == 1 && k == 0 && false) continue;
      Csr c = make(n, k);
      int nnz = (int) c.v.size();
      std::vector<double> b(n, 1.0), x(n, 0.0);
      int *drp = up(c.rp), *dci = up(c.ci);
      double *dv = up(c.v), *db = up(b), *dx = up(x);
      for (int reorder : {0, 1})
      {
        int s = -77, st;
        st = cusolverSpDcsrlsvqr(sh, n, nnz, descr, dv, drp, dci, db, tol, reorder, dx, &s);
        check("csrlsvqr", n, k, reorder, s, st);
        s = -77;
        st = cusolverSpDcsrlsvchol(sh, n, nnz, descr, dv, drp, dci, db, tol, reorder, dx, &s);
        check("csrlsvchol", n, k, reorder, s, st);
        if (n <= 10000)
        {
          s = -77;
          st = cusolverSpDcsrlsvqrHost(sh, n, nnz, descr, c.v.data(), c.rp.data(), c.ci.data(), b.data(), tol, reorder, x.data(), &s);
          check("csrlsvqrHost", n, k, reorder, s, st);
          s = -77;
          st = cusolverSpDcsrlsvcholHost(sh, n, nnz, descr, c.v.data(), c.rp.data(), c.ci.data(), b.data(), tol, reorder, x.data(), &s);
          check("csrlsvcholHost", n, k, reorder, s, st);
          s = -77;
          st = cusolverSpDcsrlsvluHost(sh, n, nnz, descr, c.v.data(), c.rp.data(), c.ci.data(), b.data(), tol, reorder, x.data(), &s);
          check("csrlsvluHost", n, k, reorder, s, st);
        }
      }
      cudaFree(drp); cudaFree(dci); cudaFree(dv); cudaFree(db); cudaFree(dx);
    }
  }
  printf("cuda: %s\ntests %d fails %d\n", cudaGetErrorString(cudaDeviceSynchronize()), tests, fails);
  return 0;
}
