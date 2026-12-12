// E18: cuSPARSE generic API checks: SpGEAM (C = alpha*A + beta*B, newest generic routine), documented bit-wise
// determinism of SpMV CSR_ALG2/COO_ALG2 and SpMM COO_ALG2/CSR_ALG3, and BLAS-style edge semantics.
#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CK(x)                                                                                     \
  do                                                                                              \
  {                                                                                               \
    cudaError_t e_ = (x);                                                                         \
    if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } \
  } while (0)
#define CS(x)                                                                                     \
  do                                                                                              \
  {                                                                                               \
    cusparseStatus_t s_ = (x);                                                                    \
    if (s_ != CUSPARSE_STATUS_SUCCESS) { printf("cuSPARSE %s (%d) line %d\n", cusparseGetErrorString(s_), (int) s_, __LINE__); exit(1); } \
  } while (0)

static cusparseHandle_t H;
static std::mt19937_64 rng(2026);
static int g_fail = 0;

template <class T> constexpr cudaDataType dtype();
template <> constexpr cudaDataType dtype<float>() { return CUDA_R_32F; }
template <> constexpr cudaDataType dtype<double>() { return CUDA_R_64F; }

template <class T, class I>
struct HostCsr
{
  int64_t m = 0, n = 0;
  std::vector<I> rp, ci;
  std::vector<T> v;
  std::vector<double> mag; // reference only: |alpha*a| + |beta*b| for the error bound
};

// random CSR with sorted unique columns; density in (0,1]; empty rows with probability pe
template <class T, class I>
HostCsr<T, I> rand_csr(int64_t m, int64_t n, double density, double pe, int spread)
{
  HostCsr<T, I> A; A.m = m; A.n = n; A.rp.assign(m + 1, 0);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  std::vector<int64_t> cols;
  for (int64_t i = 0; i < m; ++i)
  {
    if (std::uniform_real_distribution<double>(0, 1)(rng) >= pe)
    {
      const int64_t k = std::binomial_distribution<int64_t>(n, density)(rng);
      cols.clear();
      for (int64_t t = 0; t < k; ++t) { cols.push_back((int64_t) (rng() % (uint64_t) n)); }
      std::sort(cols.begin(), cols.end());
      cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
      for (int64_t j : cols)
      {
        A.ci.push_back((I) j);
        const int e = spread ? (int) (rng() % (2 * spread + 1)) - spread : 0;
        A.v.push_back((T) std::ldexp(U(rng), e));
      }
    }
    A.rp[i + 1] = (I) A.ci.size();
  }
  return A;
}

template <class T, class I>
struct DevCsr
{
  I *rp = nullptr, *ci = nullptr; T* v = nullptr; cusparseSpMatDescr_t d{};
};
template <class T, class I>
DevCsr<T, I> upload(const HostCsr<T, I>& A)
{
  DevCsr<T, I> D;
  const size_t nnz = A.ci.size();
  CK(cudaMalloc(&D.rp, (A.m + 1) * sizeof(I)));
  CK(cudaMalloc(&D.ci, std::max<size_t>(nnz, 1) * sizeof(I)));
  CK(cudaMalloc(&D.v, std::max<size_t>(nnz, 1) * sizeof(T)));
  CK(cudaMemcpy(D.rp, A.rp.data(), (A.m + 1) * sizeof(I), cudaMemcpyHostToDevice));
  if (nnz)
  {
    CK(cudaMemcpy(D.ci, A.ci.data(), nnz * sizeof(I), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.v, A.v.data(), nnz * sizeof(T), cudaMemcpyHostToDevice));
  }
  const cusparseIndexType_t it = sizeof(I) == 4 ? CUSPARSE_INDEX_32I : CUSPARSE_INDEX_64I;
  CS(cusparseCreateCsr(&D.d, A.m, A.n, (int64_t) nnz, D.rp, D.ci, D.v, it, it, CUSPARSE_INDEX_BASE_ZERO, dtype<T>()));
  return D;
}
template <class T, class I>
void release(DevCsr<T, I>& D)
{
  cusparseDestroySpMat(D.d); cudaFree(D.rp); cudaFree(D.ci); cudaFree(D.v);
}

// ============================================================================ A. SpGEAM
// host reference following the documented pattern rule: alpha == 0 -> pattern of B, beta == 0 -> pattern of A,
// both zero -> empty, otherwise the union of both patterns
template <class T, class I>
HostCsr<T, I> ref_geam(const HostCsr<T, I>& A, const HostCsr<T, I>& B, T alpha, T beta)
{
  HostCsr<T, I> C; C.m = A.m; C.n = A.n; C.rp.assign(A.m + 1, 0);
  const bool useA = alpha != T(0), useB = beta != T(0);
  for (int64_t i = 0; i < A.m; ++i)
  {
    I a = useA ? A.rp[i] : A.rp[i + 1], ae = A.rp[i + 1];
    I b = useB ? B.rp[i] : B.rp[i + 1], be = B.rp[i + 1];
    while (a < ae || b < be)
    {
      if (b >= be || (a < ae && A.ci[a] < B.ci[b]))
      {
        C.ci.push_back(A.ci[a]); C.v.push_back(alpha * A.v[a]); C.mag.push_back(std::fabs((double) alpha * A.v[a])); ++a;
      }
      else if (a >= ae || B.ci[b] < A.ci[a])
      {
        C.ci.push_back(B.ci[b]); C.v.push_back(beta * B.v[b]); C.mag.push_back(std::fabs((double) beta * B.v[b])); ++b;
      }
      else
      {
        C.ci.push_back(A.ci[a]); C.v.push_back(alpha * A.v[a] + beta * B.v[b]);
        C.mag.push_back(std::fabs((double) alpha * A.v[a]) + std::fabs((double) beta * B.v[b])); ++a; ++b;
      }
    }
    C.rp[i + 1] = (I) C.ci.size();
  }
  return C;
}

template <class T, class I>
bool run_geam(const char* name, const HostCsr<T, I>& A, const HostCsr<T, I>& B, T alpha, T beta, bool verbose)
{
  DevCsr<T, I> dA = upload(A), dB = upload(B);
  I* crp; CK(cudaMalloc(&crp, (A.m + 1) * sizeof(I)));
  CK(cudaMemset(crp, 0xFF, (A.m + 1) * sizeof(I)));
  const cusparseIndexType_t it = sizeof(I) == 4 ? CUSPARSE_INDEX_32I : CUSPARSE_INDEX_64I;
  cusparseSpMatDescr_t dC;
  CS(cusparseCreateCsr(&dC, A.m, A.n, 0, crp, nullptr, nullptr, it, it, CUSPARSE_INDEX_BASE_ZERO, dtype<T>()));
  cusparseSpGEAMDescr_t g; CS(cusparseSpGEAM_createDescr(&g));
  const auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
  size_t bytes = 0;
  CS(cusparseSpGEAM_bufferSize(H, op, op, &alpha, dA.d, &beta, dB.d, dC, dtype<T>(), CUSPARSE_SPGEAM_ALG_DEFAULT, g, &bytes));
  void* buf; CK(cudaMalloc(&buf, std::max<size_t>(bytes, 1)));
  CS(cusparseSpGEAM_nnz(H, op, op, &alpha, dA.d, &beta, dB.d, dC, dtype<T>(), CUSPARSE_SPGEAM_ALG_DEFAULT, g, buf));
  int64_t r, c, nnzC;
  CS(cusparseSpMatGetSize(dC, &r, &c, &nnzC));
  I* cci; T* cv;
  CK(cudaMalloc(&cci, std::max<int64_t>(nnzC, 1) * sizeof(I)));
  CK(cudaMalloc(&cv, std::max<int64_t>(nnzC, 1) * sizeof(T)));
  CS(cusparseCsrSetPointers(dC, crp, cci, cv));
  CS(cusparseSpGEAM(H, op, op, &alpha, dA.d, &beta, dB.d, dC, dtype<T>(), CUSPARSE_SPGEAM_ALG_DEFAULT, g, buf));
  CK(cudaDeviceSynchronize());
  HostCsr<T, I> C; C.m = A.m; C.n = A.n; C.rp.resize(A.m + 1); C.ci.resize(nnzC); C.v.resize(nnzC);
  CK(cudaMemcpy(C.rp.data(), crp, (A.m + 1) * sizeof(I), cudaMemcpyDeviceToHost));
  if (nnzC)
  {
    CK(cudaMemcpy(C.ci.data(), cci, nnzC * sizeof(I), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(C.v.data(), cv, nnzC * sizeof(T), cudaMemcpyDeviceToHost));
  }
  const HostCsr<T, I> R = ref_geam(A, B, alpha, beta);
  // compare
  bool ok = (int64_t) R.ci.size() == nnzC;
  size_t bad_rp = 0, bad_ci = 0, bad_v = 0, first_bad = (size_t) -1;
  if (ok)
  {
    for (int64_t i = 0; i <= A.m; ++i) { if (C.rp[i] != R.rp[i]) ++bad_rp; }
    for (int64_t k = 0; k < nnzC; ++k)
    {
      if (C.ci[k] != R.ci[k]) { ++bad_ci; if (first_bad == (size_t) -1) first_bad = k; }
      const double tol = 4 * std::numeric_limits<T>::epsilon() * R.mag[k] + 1e-300;
      const bool both_nan = std::isnan(C.v[k]) && std::isnan(R.v[k]);
      if (!both_nan && !(std::fabs((double) C.v[k] - (double) R.v[k]) <= tol || C.v[k] == R.v[k]))
      {
        ++bad_v; if (first_bad == (size_t) -1) first_bad = k;
      }
    }
    ok = !bad_rp && !bad_ci && !bad_v;
  }
  if (!ok) ++g_fail;
  if (!ok || verbose)
  {
    printf("%s SpGEAM %-34s m=%-7lld n=%-7lld nnzA=%-8zu nnzB=%-8zu alpha=%g beta=%g: nnzC %lld (ref %zu), rowptr diff %zu, col diff %zu, value diff %zu",
           ok ? "ok  " : "FAIL", name, (long long) A.m, (long long) A.n, A.ci.size(), B.ci.size(), (double) alpha, (double) beta,
           (long long) nnzC, R.ci.size(), bad_rp, bad_ci, bad_v);
    if (first_bad != (size_t) -1)
    {
      printf("; first k=%zu col %lld (ref %lld) value %.9g (ref %.9g)", first_bad, (long long) C.ci[first_bad],
             (long long) R.ci[first_bad], (double) C.v[first_bad], (double) R.v[first_bad]);
    }
    printf("\n");
    fflush(stdout);
  }
  cusparseSpGEAM_destroyDescr(g); cusparseDestroySpMat(dC);
  cudaFree(buf); cudaFree(crp); cudaFree(cci); cudaFree(cv);
  release(dA); release(dB);
  return ok;
}

// ============================================================================ B. determinism of SpMV / SpMM
// power-law rows: a few very long rows make the row-split / atomic paths matter
template <class T>
HostCsr<T, int> powerlaw_csr(int64_t m, int64_t n, int spread)
{
  HostCsr<T, int> A; A.m = m; A.n = n; A.rp.assign(m + 1, 0);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  std::vector<int64_t> cols;
  for (int64_t i = 0; i < m; ++i)
  {
    int64_t k = (int64_t) (2.0 / std::pow(std::uniform_real_distribution<double>(1e-6, 1)(rng), 0.9));
    k = std::min<int64_t>(k, n);
    if (i % 997 == 0) k = n / 2; // some dense rows
    cols.clear();
    for (int64_t t = 0; t < k; ++t) cols.push_back((int64_t) (rng() % (uint64_t) n));
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    for (int64_t j : cols)
    {
      A.ci.push_back((int) j);
      A.v.push_back((T) std::ldexp(U(rng), (int) (rng() % (2 * spread + 1)) - spread));
    }
    A.rp[i + 1] = (int) A.ci.size();
  }
  return A;
}

template <class T>
void run_spmv_determinism(const HostCsr<T, int>& A, cusparseSpMVAlg_t alg, const char* algname, bool coo, int runs)
{
  DevCsr<T, int> dA = upload(A);
  cusparseSpMatDescr_t mat = dA.d;
  int* coo_rows = nullptr;
  const int64_t nnz = (int64_t) A.ci.size();
  if (coo)
  {
    std::vector<int> rows(nnz);
    for (int64_t i = 0; i < A.m; ++i) for (int k = A.rp[i]; k < A.rp[i + 1]; ++k) rows[k] = (int) i;
    CK(cudaMalloc(&coo_rows, nnz * sizeof(int)));
    CK(cudaMemcpy(coo_rows, rows.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CS(cusparseCreateCoo(&mat, A.m, A.n, nnz, coo_rows, dA.ci, dA.v, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dtype<T>()));
  }
  std::vector<T> hx(A.n);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  for (auto& x : hx) x = (T) std::ldexp(U(rng), (int) (rng() % 21) - 10);
  T *x, *y; CK(cudaMalloc(&x, A.n * sizeof(T))); CK(cudaMalloc(&y, A.m * sizeof(T)));
  CK(cudaMemcpy(x, hx.data(), A.n * sizeof(T), cudaMemcpyHostToDevice));
  cusparseDnVecDescr_t vx, vy;
  CS(cusparseCreateDnVec(&vx, A.n, x, dtype<T>())); CS(cusparseCreateDnVec(&vy, A.m, y, dtype<T>()));
  const T alpha = 1, beta = 0;
  size_t bytes = 0;
  CS(cusparseSpMV_bufferSize(H, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, vx, &beta, vy, dtype<T>(), alg, &bytes));
  void* buf; CK(cudaMalloc(&buf, std::max<size_t>(bytes, 1)));
  std::vector<T> first(A.m), cur(A.m);
  int differing_runs = 0; size_t max_elems = 0;
  for (int r = 0; r < runs; ++r)
  {
    CK(cudaMemset(y, 0, A.m * sizeof(T)));
    CS(cusparseSpMV(H, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, vx, &beta, vy, dtype<T>(), alg, buf));
    CK(cudaMemcpy(r ? cur.data() : first.data(), y, A.m * sizeof(T), cudaMemcpyDeviceToHost));
    if (r)
    {
      size_t d = 0;
      for (int64_t i = 0; i < A.m; ++i) if (memcmp(&cur[i], &first[i], sizeof(T))) ++d;
      if (d) { ++differing_runs; max_elems = std::max(max_elems, d); }
    }
  }
  printf("SpMV %-13s %-6s m=%lld nnz=%lld: %d of %d runs differ bit-wise from run 0 (up to %zu elements)\n", algname,
         sizeof(T) == 4 ? "float" : "double", (long long) A.m, (long long) nnz, differing_runs, runs - 1, max_elems);
  fflush(stdout);
  cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vy);
  if (coo) { cusparseDestroySpMat(mat); cudaFree(coo_rows); }
  cudaFree(buf); cudaFree(x); cudaFree(y); release(dA);
}

template <class T>
void run_spmm_determinism(const HostCsr<T, int>& A, int64_t ncols, cusparseSpMMAlg_t alg, const char* algname, bool coo, int runs)
{
  DevCsr<T, int> dA = upload(A);
  cusparseSpMatDescr_t mat = dA.d;
  int* coo_rows = nullptr;
  const int64_t nnz = (int64_t) A.ci.size();
  if (coo)
  {
    std::vector<int> rows(nnz);
    for (int64_t i = 0; i < A.m; ++i) for (int k = A.rp[i]; k < A.rp[i + 1]; ++k) rows[k] = (int) i;
    CK(cudaMalloc(&coo_rows, nnz * sizeof(int)));
    CK(cudaMemcpy(coo_rows, rows.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CS(cusparseCreateCoo(&mat, A.m, A.n, nnz, coo_rows, dA.ci, dA.v, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dtype<T>()));
  }
  std::vector<T> hb(A.n * ncols);
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  for (auto& x : hb) x = (T) std::ldexp(U(rng), (int) (rng() % 21) - 10);
  T *b, *c; CK(cudaMalloc(&b, hb.size() * sizeof(T))); CK(cudaMalloc(&c, A.m * ncols * sizeof(T)));
  CK(cudaMemcpy(b, hb.data(), hb.size() * sizeof(T), cudaMemcpyHostToDevice));
  cusparseDnMatDescr_t mb, mc;
  CS(cusparseCreateDnMat(&mb, A.n, ncols, ncols, b, dtype<T>(), CUSPARSE_ORDER_ROW));
  CS(cusparseCreateDnMat(&mc, A.m, ncols, ncols, c, dtype<T>(), CUSPARSE_ORDER_ROW));
  const T alpha = 1, beta = 0;
  const auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
  size_t bytes = 0;
  CS(cusparseSpMM_bufferSize(H, op, op, &alpha, mat, mb, &beta, mc, dtype<T>(), alg, &bytes));
  void* buf; CK(cudaMalloc(&buf, std::max<size_t>(bytes, 1)));
  CS(cusparseSpMM_preprocess(H, op, op, &alpha, mat, mb, &beta, mc, dtype<T>(), alg, buf));
  std::vector<T> first(A.m * ncols), cur(A.m * ncols);
  int differing_runs = 0; size_t max_elems = 0;
  for (int r = 0; r < runs; ++r)
  {
    CK(cudaMemset(c, 0, A.m * ncols * sizeof(T)));
    CS(cusparseSpMM(H, op, op, &alpha, mat, mb, &beta, mc, dtype<T>(), alg, buf));
    CK(cudaMemcpy(r ? cur.data() : first.data(), c, first.size() * sizeof(T), cudaMemcpyDeviceToHost));
    if (r)
    {
      size_t d = 0;
      for (size_t i = 0; i < first.size(); ++i) if (memcmp(&cur[i], &first[i], sizeof(T))) ++d;
      if (d) { ++differing_runs; max_elems = std::max(max_elems, d); }
    }
  }
  printf("SpMM %-13s %-6s m=%lld nnz=%lld ncols=%lld: %d of %d runs differ bit-wise from run 0 (up to %zu elements)\n", algname,
         sizeof(T) == 4 ? "float" : "double", (long long) A.m, (long long) nnz, (long long) ncols, differing_runs, runs - 1, max_elems);
  fflush(stdout);
  cusparseDestroyDnMat(mb); cusparseDestroyDnMat(mc);
  if (coo) { cusparseDestroySpMat(mat); cudaFree(coo_rows); }
  cudaFree(buf); cudaFree(b); cudaFree(c); release(dA);
}

// ============================================================================ C. SpMV edge semantics
// y_in is filled with fill_y; returns the number of NaN outputs and the first output
template <class T>
void spmv_edge(const char* what, const HostCsr<T, int>& A, const std::vector<T>& hx, T alpha, T beta, T fill_y,
               cusparseSpMVAlg_t alg, const char* algname, bool coo, const char* expect)
{
  DevCsr<T, int> dA = upload(A);
  cusparseSpMatDescr_t mat = dA.d;
  int* coo_rows = nullptr;
  const int64_t nnz = (int64_t) A.ci.size();
  if (coo)
  {
    std::vector<int> rows(std::max<int64_t>(nnz, 1));
    for (int64_t i = 0; i < A.m; ++i) for (int k = A.rp[i]; k < A.rp[i + 1]; ++k) rows[k] = (int) i;
    CK(cudaMalloc(&coo_rows, rows.size() * sizeof(int)));
    CK(cudaMemcpy(coo_rows, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice));
    CS(cusparseCreateCoo(&mat, A.m, A.n, nnz, coo_rows, dA.ci, dA.v, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dtype<T>()));
  }
  T *x, *y; CK(cudaMalloc(&x, std::max<int64_t>(A.n, 1) * sizeof(T))); CK(cudaMalloc(&y, std::max<int64_t>(A.m, 1) * sizeof(T)));
  CK(cudaMemcpy(x, hx.data(), A.n * sizeof(T), cudaMemcpyHostToDevice));
  std::vector<T> hy(A.m, fill_y);
  CK(cudaMemcpy(y, hy.data(), A.m * sizeof(T), cudaMemcpyHostToDevice));
  cusparseDnVecDescr_t vx, vy;
  CS(cusparseCreateDnVec(&vx, A.n, x, dtype<T>())); CS(cusparseCreateDnVec(&vy, A.m, y, dtype<T>()));
  size_t bytes = 0;
  cusparseStatus_t s = cusparseSpMV_bufferSize(H, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, vx, &beta, vy, dtype<T>(), alg, &bytes);
  void* buf = nullptr; CK(cudaMalloc(&buf, std::max<size_t>(bytes, 1)));
  if (s == CUSPARSE_STATUS_SUCCESS)
  {
    s = cusparseSpMV(H, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, vx, &beta, vy, dtype<T>(), alg, buf);
  }
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(hy.data(), y, A.m * sizeof(T), cudaMemcpyDeviceToHost));
  size_t nans = 0;
  for (auto v : hy) nans += std::isnan(v);
  printf("SpMV %-13s %-52s status %-2d  NaN outputs %zu/%lld, y[0]=%g, y[last]=%g   (expected: %s)\n", algname, what, (int) s, nans,
         (long long) A.m, A.m ? (double) hy[0] : 0.0, A.m ? (double) hy[A.m - 1] : 0.0, expect);
  fflush(stdout);
  cusparseDestroyDnVec(vx); cusparseDestroyDnVec(vy);
  if (coo) { cusparseDestroySpMat(mat); cudaFree(coo_rows); }
  cudaFree(buf); cudaFree(x); cudaFree(y); release(dA);
}

int main(int argc, char** argv)
{
  const char* only = argc > 1 ? argv[1] : "all";
  auto want = [&](const char* s) { return !strcmp(only, "all") || strstr(only, s) != nullptr; };
  CS(cusparseCreate(&H));
  int ver = 0; CS(cusparseGetVersion(H, &ver));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s, cuSPARSE %d\n", p.name, ver);

  if (want("geam"))
  {
    printf("== A. SpGEAM\n");
    const float ab[][2] = {{1, 1}, {2, -3}, {0, 1}, {1, 0}, {0, 0}, {-1, 0.5f}};
    const int64_t dims[][2] = {{1, 1}, {1, 1000}, {1000, 1}, {7, 13}, {100, 100}, {1000, 1000}, {4096, 333}, {50000, 50000}};
    const double dens[] = {0.0, 0.001, 0.05, 0.5, 1.0};
    int count = 0;
    for (auto& d : dims)
    {
      for (double da : dens)
      {
        for (double db : dens)
        {
          if (d[0] * d[1] * std::max(da, db) > 3e6) continue;
          for (auto& s : ab)
          {
            const double pe = (count % 3 == 0) ? 0.3 : 0.0;
            auto A = rand_csr<float, int>(d[0], d[1], da, pe, 0);
            auto B = rand_csr<float, int>(d[0], d[1], db, pe, 0);
            run_geam<float, int>("float/int32", A, B, s[0], s[1], false);
            if (count % 4 == 0)
            {
              auto A2 = rand_csr<double, int64_t>(d[0], d[1], da, pe, 0);
              auto B2 = rand_csr<double, int64_t>(d[0], d[1], db, pe, 0);
              run_geam<double, int64_t>("double/int64", A2, B2, (double) s[0], (double) s[1], false);
            }
            ++count;
          }
        }
      }
    }
    printf("SpGEAM random cases: %d (float) plus double/int64 subset, failing so far: %d\n", count, g_fail);
    // cancellation: A + (-1)*A
    auto A = rand_csr<float, int>(2000, 2000, 0.01, 0.1, 0);
    run_geam<float, int>("A - A (exact cancellation)", A, A, 1.0f, -1.0f, true);
    // same pattern, B = A
    run_geam<float, int>("A + A", A, A, 1.0f, 1.0f, true);
    // A empty, B empty
    auto E = rand_csr<float, int>(500, 500, 0.0, 0.0, 0);
    run_geam<float, int>("empty + empty", E, E, 1.0f, 1.0f, true);
    run_geam<float, int>("A + empty", A.m == 500 ? A : rand_csr<float, int>(500, 500, 0.02, 0.0, 0), E, 1.0f, 1.0f, true);
    // special values
    auto S = rand_csr<float, int>(300, 300, 0.05, 0.0, 0);
    auto T2 = rand_csr<float, int>(300, 300, 0.05, 0.0, 0);
    for (size_t k = 0; k < S.v.size(); k += 7) S.v[k] = std::numeric_limits<float>::infinity();
    for (size_t k = 3; k < S.v.size(); k += 11) S.v[k] = std::numeric_limits<float>::quiet_NaN();
    run_geam<float, int>("A with Inf/NaN, alpha=1 beta=1", S, T2, 1.0f, 1.0f, true);
    run_geam<float, int>("A with Inf/NaN, alpha=0 beta=1", S, T2, 0.0f, 1.0f, true);
    // wide range of magnitudes
    auto W1 = rand_csr<double, int>(3000, 3000, 0.01, 0.0, 300);
    auto W2 = rand_csr<double, int>(3000, 3000, 0.01, 0.0, 300);
    run_geam<double, int>("double, exponents in [-300, 300]", W1, W2, 1.0, 1.0, true);
  }
  if (want("det"))
  {
    printf("== B. determinism (documented bit-wise deterministic: SpMV CSR_ALG2, COO_ALG2; SpMM COO_ALG2, CSR_ALG3)\n");
    auto P  = powerlaw_csr<float>(60000, 60000, 12);
    auto Pd = powerlaw_csr<double>(60000, 60000, 30);
    const int runs = 41;
    run_spmv_determinism<float>(P, CUSPARSE_SPMV_CSR_ALG1, "CSR_ALG1", false, runs);
    run_spmv_determinism<float>(P, CUSPARSE_SPMV_CSR_ALG2, "CSR_ALG2", false, runs);
    run_spmv_determinism<float>(P, CUSPARSE_SPMV_COO_ALG1, "COO_ALG1", true, runs);
    run_spmv_determinism<float>(P, CUSPARSE_SPMV_COO_ALG2, "COO_ALG2", true, runs);
    run_spmv_determinism<double>(Pd, CUSPARSE_SPMV_CSR_ALG2, "CSR_ALG2", false, runs);
    run_spmv_determinism<double>(Pd, CUSPARSE_SPMV_COO_ALG2, "COO_ALG2", true, runs);
    auto Q = powerlaw_csr<float>(20000, 20000, 12);
    run_spmm_determinism<float>(Q, 8, CUSPARSE_SPMM_CSR_ALG2, "CSR_ALG2", false, 21);
    run_spmm_determinism<float>(Q, 8, CUSPARSE_SPMM_CSR_ALG3, "CSR_ALG3", false, 21);
    run_spmm_determinism<float>(Q, 8, CUSPARSE_SPMM_COO_ALG1, "COO_ALG1", true, 21);
    run_spmm_determinism<float>(Q, 8, CUSPARSE_SPMM_COO_ALG2, "COO_ALG2", true, 21);
    run_spmm_determinism<float>(Q, 33, CUSPARSE_SPMM_CSR_ALG3, "CSR_ALG3", false, 21);
    run_spmm_determinism<float>(Q, 33, CUSPARSE_SPMM_COO_ALG2, "COO_ALG2", true, 21);
  }
  if (want("edge"))
  {
    printf("== C. SpMV edge semantics\n");
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    struct Alg { cusparseSpMVAlg_t a; const char* n; bool coo; } algs[] = {
      {CUSPARSE_SPMV_CSR_ALG1, "CSR_ALG1", false}, {CUSPARSE_SPMV_CSR_ALG2, "CSR_ALG2", false},
      {CUSPARSE_SPMV_COO_ALG1, "COO_ALG1", true}, {CUSPARSE_SPMV_COO_ALG2, "COO_ALG2", true}};
    auto A = rand_csr<float, int>(5000, 5000, 0.002, 0.2, 0);
    std::vector<float> x(5000, 1.0f);
    auto E = rand_csr<float, int>(5000, 5000, 0.0, 0.0, 0);
    auto Ai = A; for (size_t k = 0; k < Ai.v.size(); k += 5) Ai.v[k] = inf;
    std::vector<float> xn(5000, 1.0f); xn[17] = nan;
    for (auto& g : algs)
    {
      spmv_edge<float>("beta=0, y=NaN on input", A, x, 1.0f, 0.0f, nan, g.a, g.n, g.coo, "no NaN, y not read");
      spmv_edge<float>("nnz=0 matrix, beta=0, y=NaN on input", E, x, 1.0f, 0.0f, nan, g.a, g.n, g.coo, "no NaN, y=0");
      spmv_edge<float>("nnz=0 matrix, beta=1, y=5", E, x, 1.0f, 1.0f, 5.0f, g.a, g.n, g.coo, "y=5");
      spmv_edge<float>("alpha=0, A has Inf, beta=1, y=2", Ai, x, 0.0f, 1.0f, 2.0f, g.a, g.n, g.coo, "BLAS: y=2, IEEE: NaN rows");
      spmv_edge<float>("alpha=0, x has NaN, beta=1, y=2", A, xn, 0.0f, 1.0f, 2.0f, g.a, g.n, g.coo, "BLAS: y=2, IEEE: NaN rows");
    }
  }
  printf("# failing checks: %d\n", g_fail);
  cusparseDestroy(H);
  return 0;
}
