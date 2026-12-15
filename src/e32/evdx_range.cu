// cuSOLVER syevdx / Xsyevdx / sygvdx with a selected range.
// Documented: range V finds the eigenvalues in the half-open interval (vl, vu], range I the il-th through iu-th
// (1-based, ascending). A is diag(d) (eigenvalues exact) or H diag(d) H with a Householder H (interval ends half
// way between eigenvalues). For sygvdx, B = 4 I, so the eigenvalues are d / 4, still exact.
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static cusolverDnHandle_t sh;
static std::mt19937_64 rng(7);
static int fails = 0, tests = 0;

template <class T> cudaDataType dt() { return sizeof(T) == 8 ? CUDA_R_64F : CUDA_R_32F; }

// legacy wrappers
static cusolverStatus_t evdx_bs(cusolverEigMode_t j, cusolverEigRange_t r, cublasFillMode_t u, int n, double* A, int lda, double vl, double vu, int il, int iu, int* m, double* W, int* lw)
{ return cusolverDnDsyevdx_bufferSize(sh, j, r, u, n, A, lda, vl, vu, il, iu, m, W, lw); }
static cusolverStatus_t evdx_bs(cusolverEigMode_t j, cusolverEigRange_t r, cublasFillMode_t u, int n, float* A, int lda, float vl, float vu, int il, int iu, int* m, float* W, int* lw)
{ return cusolverDnSsyevdx_bufferSize(sh, j, r, u, n, A, lda, vl, vu, il, iu, m, W, lw); }
static cusolverStatus_t evdx(cusolverEigMode_t j, cusolverEigRange_t r, cublasFillMode_t u, int n, double* A, int lda, double vl, double vu, int il, int iu, int* m, double* W, double* w, int lw, int* info)
{ return cusolverDnDsyevdx(sh, j, r, u, n, A, lda, vl, vu, il, iu, m, W, w, lw, info); }
static cusolverStatus_t evdx(cusolverEigMode_t j, cusolverEigRange_t r, cublasFillMode_t u, int n, float* A, int lda, float vl, float vu, int il, int iu, int* m, float* W, float* w, int lw, int* info)
{ return cusolverDnSsyevdx(sh, j, r, u, n, A, lda, vl, vu, il, iu, m, W, w, lw, info); }
static cusolverStatus_t gvdx_bs(cusolverEigMode_t j, cusolverEigRange_t r, cublasFillMode_t u, int n, double* A, double* B, double vl, double vu, int il, int iu, int* m, double* W, int* lw)
{ return cusolverDnDsygvdx_bufferSize(sh, CUSOLVER_EIG_TYPE_1, j, r, u, n, A, n, B, n, vl, vu, il, iu, m, W, lw); }
static cusolverStatus_t gvdx_bs(cusolverEigMode_t j, cusolverEigRange_t r, cublasFillMode_t u, int n, float* A, float* B, float vl, float vu, int il, int iu, int* m, float* W, int* lw)
{ return cusolverDnSsygvdx_bufferSize(sh, CUSOLVER_EIG_TYPE_1, j, r, u, n, A, n, B, n, vl, vu, il, iu, m, W, lw); }
static cusolverStatus_t gvdx(cusolverEigMode_t j, cusolverEigRange_t r, cublasFillMode_t u, int n, double* A, double* B, double vl, double vu, int il, int iu, int* m, double* W, double* w, int lw, int* info)
{ return cusolverDnDsygvdx(sh, CUSOLVER_EIG_TYPE_1, j, r, u, n, A, n, B, n, vl, vu, il, iu, m, W, w, lw, info); }
static cusolverStatus_t gvdx(cusolverEigMode_t j, cusolverEigRange_t r, cublasFillMode_t u, int n, float* A, float* B, float vl, float vu, int il, int iu, int* m, float* W, float* w, int lw, int* info)
{ return cusolverDnSsygvdx(sh, CUSOLVER_EIG_TYPE_1, j, r, u, n, A, n, B, n, vl, vu, il, iu, m, W, w, lw, info); }

template <class T> std::vector<T> make_A(const std::vector<double>& d, bool rotate)
{
  const int n = (int) d.size();
  std::vector<double> a((size_t) n * n, 0.0);
  for (int i = 0; i < n; ++i) a[i + (size_t) i * n] = d[i];
  if (rotate && n > 1)
  {
    std::vector<double> v(n);
    double nn = 0;
    for (auto& x : v) { x = std::normal_distribution<double>()(rng); nn += x * x; }
    // A = H D H, H = I - 2 v v^T / (v^T v)
    std::vector<double> Dv(n);
    for (int i = 0; i < n; ++i) Dv[i] = d[i] * v[i];
    double vDv = 0;
    for (int i = 0; i < n; ++i) vDv += v[i] * Dv[i];
    const double c = 2.0 / nn;
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        a[i + (size_t) j * n] += -c * (v[i] * Dv[j] + Dv[i] * v[j]) + c * c * vDv * v[i] * v[j];
  }
  return std::vector<T>(a.begin(), a.end());
}

struct Case
{
  std::string what;
  cusolverEigRange_t range;
  double vl, vu;
  int il, iu;
};

template <class T>
void run(const char* api, const std::vector<double>& d, bool rotate, bool gen, const Case& c, cusolverEigMode_t jobz, cublasFillMode_t uplo)
{
  const int n   = (int) d.size();
  const double s = gen ? 0.25 : 1.0; // B = 4 I scales the eigenvalues by 1/4
  // expected eigenvalues (sorted)
  std::vector<double> ds = d;
  std::sort(ds.begin(), ds.end());
  std::vector<double> ex;
  if (c.range == CUSOLVER_EIG_RANGE_ALL) ex = ds;
  else if (c.range == CUSOLVER_EIG_RANGE_V) { for (double x : ds) if (x * s > c.vl && x * s <= c.vu) ex.push_back(x); }
  else for (int i = c.il; i <= c.iu; ++i) ex.push_back(ds[i - 1]);
  for (auto& x : ex) x *= s;

  auto hA = make_A<T>(d, rotate);
  T *dA, *dB = nullptr, *dW, *work;
  int *info, lw = 0, m = -1;
  cudaMalloc(&dA, hA.size() * sizeof(T));
  cudaMemcpy(dA, hA.data(), hA.size() * sizeof(T), cudaMemcpyHostToDevice);
  cudaMalloc(&dW, std::max(n, 1) * sizeof(T));
  cudaMemset(dW, 0xff, std::max(n, 1) * sizeof(T));
  cudaMalloc(&info, sizeof(int));
  cudaMemset(info, 0x7f, sizeof(int));
  if (gen)
  {
    std::vector<T> hB((size_t) n * n, T(0));
    for (int i = 0; i < n; ++i) hB[i + (size_t) i * n] = T(4);
    cudaMalloc(&dB, hB.size() * sizeof(T));
    cudaMemcpy(dB, hB.data(), hB.size() * sizeof(T), cudaMemcpyHostToDevice);
  }
  cusolverStatus_t st;
  int64_t m64 = -1;
  void *bd = nullptr;
  std::vector<char> bh;
  std::string a = api;
  if (a == "Xsyevdx")
  {
    cusolverDnParams_t p;
    cusolverDnCreateParams(&p);
    T vl = (T) c.vl, vu = (T) c.vu;
    size_t wd = 0, wh = 0;
    cusolverDnXsyevdx_bufferSize(sh, p, jobz, c.range, uplo, n, dt<T>(), dA, n, &vl, &vu, c.il, c.iu, &m64, dt<T>(), dW, dt<T>(), &wd, &wh);
    cudaMalloc(&bd, std::max<size_t>(wd, 1));
    bh.resize(std::max<size_t>(wh, 1));
    st = cusolverDnXsyevdx(sh, p, jobz, c.range, uplo, n, dt<T>(), dA, n, &vl, &vu, c.il, c.iu, &m64, dt<T>(), dW, dt<T>(), bd, wd, bh.data(), wh, info);
    m = (int) m64;
    cusolverDnDestroyParams(p);
  }
  else if (gen)
  {
    gvdx_bs(jobz, c.range, uplo, n, dA, dB, (T) c.vl, (T) c.vu, c.il, c.iu, &m, dW, &lw);
    cudaMalloc(&work, std::max(lw, 1) * sizeof(T));
    st = gvdx(jobz, c.range, uplo, n, dA, dB, (T) c.vl, (T) c.vu, c.il, c.iu, &m, dW, work, lw, info);
    cudaFree(work);
  }
  else
  {
    evdx_bs(jobz, c.range, uplo, n, dA, n, (T) c.vl, (T) c.vu, c.il, c.iu, &m, dW, &lw);
    cudaMalloc(&work, std::max(lw, 1) * sizeof(T));
    st = evdx(jobz, c.range, uplo, n, dA, n, (T) c.vl, (T) c.vu, c.il, c.iu, &m, dW, work, lw, info);
    cudaFree(work);
  }
  int hinfo = -1;
  cudaMemcpy(&hinfo, info, sizeof(int), cudaMemcpyDeviceToHost);
  std::vector<T> hW(std::max(n, 1));
  cudaMemcpy(hW.data(), dW, n * sizeof(T), cudaMemcpyDeviceToHost);
  const double tol = (rotate ? 64.0 * n : 2.0) * (sizeof(T) == 8 ? 2.2e-16 : 1.2e-7) * (n + 1);
  bool ok = st == CUSOLVER_STATUS_SUCCESS && hinfo == 0 && m == (int) ex.size();
  if (ok)
    for (int i = 0; i < m; ++i) ok = ok && std::fabs((double) hW[i] - ex[i]) <= tol;
  ++tests;
  if (!ok)
  {
    ++fails;
    if (fails <= 60)
    {
      printf("FAIL %-8s %s n=%4d %s %s %s: %s  status=%d info=%d meig=%d expected %d [", api, sizeof(T) == 8 ? "D" : "S", n,
             rotate ? "HDH " : "diag", jobz == CUSOLVER_EIG_MODE_VECTOR ? "V" : "N", uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U",
             c.what.c_str(), (int) st, hinfo, m, (int) ex.size());
      for (int i = 0; i < std::min(m, 6) && i < n; ++i) printf(" %.17g", (double) hW[i]);
      printf(" ] want [");
      for (int i = 0; i < std::min((int) ex.size(), 6); ++i) printf(" %.17g", ex[i]);
      printf(" ]\n");
    }
  }
  cudaFree(dA); cudaFree(dB); cudaFree(dW); cudaFree(info); cudaFree(bd);
}

int main()
{
  cusolverDnCreate(&sh);
  int ver = 0;
  cusolverGetVersion(&ver);
  printf("cuSOLVER %d\n", ver);
  for (int n : {1, 2, 3, 5, 8, 16, 31, 32, 33, 64, 100, 129, 256, 300, 513, 1000})
  {
    for (int variant = 0; variant < 3; ++variant)
    {
      // eigenvalues 1..n; variant 1: reversed order on the diagonal; variant 2: clusters of three equal values
      std::vector<double> d(n);
      for (int i = 0; i < n; ++i) d[i] = variant == 2 ? 1.0 + i / 3 : 1.0 + i;
      if (variant == 1) std::reverse(d.begin(), d.end());
      const double top = *std::max_element(d.begin(), d.end());
      const int k = std::max(1, (int) top / 2);
      for (bool rotate : {false, true})
        for (bool gen : {false, true})
        {
          const double s = gen ? 0.25 : 1.0;
          std::vector<Case> cs;
          cs.push_back({"ALL", CUSOLVER_EIG_RANGE_ALL, 0, 0, 0, 0});
          cs.push_back({"I 1..n", CUSOLVER_EIG_RANGE_I, 0, 0, 1, n});
          cs.push_back({"I n..n", CUSOLVER_EIG_RANGE_I, 0, 0, n, n});
          cs.push_back({"I 1..1", CUSOLVER_EIG_RANGE_I, 0, 0, 1, 1});
          if (n >= 3) cs.push_back({"I 2..n-1", CUSOLVER_EIG_RANGE_I, 0, 0, 2, n - 1});
          cs.push_back({"V (0,top+.5]", CUSOLVER_EIG_RANGE_V, 0, (top + 0.5) * s, 0, 0});
          cs.push_back({"V (k-.5,k+2.5]", CUSOLVER_EIG_RANGE_V, (k - 0.5) * s, (k + 2.5) * s, 0, 0});
          cs.push_back({"V (top,top+1] empty", CUSOLVER_EIG_RANGE_V, (top + 0.5) * s, (top + 1.5) * s, 0, 0});
          cs.push_back({"V (-1,0.5] empty", CUSOLVER_EIG_RANGE_V, -1 * s, 0.5 * s, 0, 0});
          if (!rotate)
          {
            // exact ends: vl excluded, vu included
            cs.push_back({"V (k,k+2] exact", CUSOLVER_EIG_RANGE_V, k * s, (k + 2) * s, 0, 0});
            cs.push_back({"V (0,1] exact", CUSOLVER_EIG_RANGE_V, 0, 1 * s, 0, 0});
            cs.push_back({"V (top,top+1] exact", CUSOLVER_EIG_RANGE_V, top * s, (top + 1) * s, 0, 0});
            cs.push_back({"V (top-1,top] exact", CUSOLVER_EIG_RANGE_V, (top - 1) * s, top * s, 0, 0});
          }
          for (auto& c : cs)
            for (auto jobz : {CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_VECTOR})
              for (auto uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER})
              {
                if (gen)
                {
                  run<double>("sygvdx", d, rotate, true, c, jobz, uplo);
                  run<float>("sygvdx", d, rotate, true, c, jobz, uplo);
                }
                else
                {
                  run<double>("syevdx", d, rotate, false, c, jobz, uplo);
                  run<float>("syevdx", d, rotate, false, c, jobz, uplo);
                  run<double>("Xsyevdx", d, rotate, false, c, jobz, uplo);
                }
              }
        }
    }
  }
  printf("cuda: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
  printf("tests %d, fails %d\n", tests, fails);
  return 0;
}
