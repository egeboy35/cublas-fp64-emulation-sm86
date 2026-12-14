// cuSOLVER dense solvers on 2^k * A for k across the exponent range. Eigenvalues, singular values, |diag R|,
// |diag U| scale by exactly 2^k and diag L of Cholesky by 2^(k/2), so any deviation from the k = 0 result
// beyond rounding means an overflow or underflow inside the solver. LAPACK scales internally for syevd,
// gesvd and the norms in geqrf. Prints log10 of the largest normwise relative deviation per (function, k).
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdint>
#include <algorithm>
#include <functional>
#include <random>
#include <string>
#include <vector>

template <class T> struct Tr;
template <> struct Tr<float> { static constexpr cudaDataType R = CUDA_R_32F, C = CUDA_C_32F; static constexpr const char* name = "float"; };
template <> struct Tr<double> { static constexpr cudaDataType R = CUDA_R_64F, C = CUDA_C_64F; static constexpr const char* name = "double"; };

struct Res { int status = 0; int info = 0; std::vector<double> v; };

static cusolverDnHandle_t H;
static cusolverDnParams_t P;

template <class T> T* up(const std::vector<T>& h) { T* d; cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)); cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice); return d; }
template <class T> std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost); return h; }
static int dinfo(int* d) { int i = 0; cudaMemcpy(&i, d, 4, cudaMemcpyDeviceToHost); return i; }

struct WS { void* d = nullptr; void* h = nullptr; void alloc(size_t db, size_t hb) { cudaMalloc(&d, std::max<size_t>(db, 1)); h = malloc(std::max<size_t>(hb, 1)); } ~WS() { cudaFree(d); free(h); } };

// ---- legacy wrappers
#define L2(F, ...) [&]() { if constexpr (std::is_same<T, float>::value) return (int) cusolverDnS##F(__VA_ARGS__); else return (int) cusolverDnD##F(__VA_ARGS__); }()

template <class T> Res syevd(int n, std::vector<T> a)
{
  Res r; T* A = up(a); T* W; cudaMalloc(&W, n * sizeof(T)); int* info; cudaMalloc(&info, 4);
  size_t db, hb; r.status = cusolverDnXsyevd_bufferSize(H, P, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, Tr<T>::R, A, n, Tr<T>::R, W, Tr<T>::R, &db, &hb);
  WS w; w.alloc(db, hb);
  if (!r.status) r.status = cusolverDnXsyevd(H, P, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, Tr<T>::R, A, n, Tr<T>::R, W, Tr<T>::R, w.d, db, w.h, hb, info);
  r.info = dinfo(info); for (T x : down(W, n)) r.v.push_back(x); cudaFree(A); cudaFree(W); cudaFree(info); return r;
}
template <class T> Res syevdx(int n, std::vector<T> a)
{
  Res r; T* A = up(a); T* W; cudaMalloc(&W, n * sizeof(T)); int* info; cudaMalloc(&info, 4);
  T vl = 0, vu = 0; int64_t meig = 0; size_t db, hb;
  r.status = cusolverDnXsyevdx_bufferSize(H, P, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_LOWER, n, Tr<T>::R, A, n, &vl, &vu, 1, n / 2, &meig, Tr<T>::R, W, Tr<T>::R, &db, &hb);
  WS w; w.alloc(db, hb);
  if (!r.status) r.status = cusolverDnXsyevdx(H, P, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_LOWER, n, Tr<T>::R, A, n, &vl, &vu, 1, n / 2, &meig, Tr<T>::R, W, Tr<T>::R, w.d, db, w.h, hb, info);
  r.info = dinfo(info); auto h = down(W, n); for (int i = 0; i < (int) meig; ++i) r.v.push_back(h[i]); cudaFree(A); cudaFree(W); cudaFree(info); return r;
}
template <class T> Res syevj(int n, std::vector<T> a)
{
  Res r; T* A = up(a); T* W; cudaMalloc(&W, n * sizeof(T)); int* info; cudaMalloc(&info, 4);
  syevjInfo_t p; cusolverDnCreateSyevjInfo(&p); int lw = 0;
  r.status = L2(syevj_bufferSize, H, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, (const T*) A, n, (const T*) W, &lw, p);
  T* wk; cudaMalloc(&wk, std::max(lw, 1) * sizeof(T));
  if (!r.status) r.status = L2(syevj, H, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, A, n, W, wk, lw, info, p);
  r.info = dinfo(info); for (T x : down(W, n)) r.v.push_back(x); cusolverDnDestroySyevjInfo(p); cudaFree(wk); cudaFree(A); cudaFree(W); cudaFree(info); return r;
}
template <class T> Res syevjBatched(int n, std::vector<T> a) // a holds 8 matrices
{
  const int b = 8; Res r; T* A = up(a); T* W; cudaMalloc(&W, n * b * sizeof(T)); int* info; cudaMalloc(&info, 4 * b);
  syevjInfo_t p; cusolverDnCreateSyevjInfo(&p); int lw = 0;
  r.status = L2(syevjBatched_bufferSize, H, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, (const T*) A, n, (const T*) W, &lw, p, b);
  T* wk; cudaMalloc(&wk, std::max(lw, 1) * sizeof(T));
  if (!r.status) r.status = L2(syevjBatched, H, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, A, n, W, wk, lw, info, p, b);
  auto inf = down(info, b); for (int i : inf) r.info |= i; for (T x : down(W, n * b)) r.v.push_back(x);
  cusolverDnDestroySyevjInfo(p); cudaFree(wk); cudaFree(A); cudaFree(W); cudaFree(info); return r;
}
template <class T> Res gesvd(int m, int n, std::vector<T> a)
{
  Res r; T* A = up(a); T* S; cudaMalloc(&S, n * sizeof(T)); int* info; cudaMalloc(&info, 4); size_t db, hb;
  r.status = cusolverDnXgesvd_bufferSize(H, P, 'N', 'N', m, n, Tr<T>::R, A, m, Tr<T>::R, S, Tr<T>::R, nullptr, 1, Tr<T>::R, nullptr, 1, Tr<T>::R, &db, &hb);
  WS w; w.alloc(db, hb);
  if (!r.status) r.status = cusolverDnXgesvd(H, P, 'N', 'N', m, n, Tr<T>::R, A, m, Tr<T>::R, S, Tr<T>::R, nullptr, 1, Tr<T>::R, nullptr, 1, Tr<T>::R, w.d, db, w.h, hb, info);
  r.info = dinfo(info); for (T x : down(S, n)) r.v.push_back(x); cudaFree(A); cudaFree(S); cudaFree(info); return r;
}
template <class T> Res gesvdj(int m, int n, std::vector<T> a)
{
  Res r; T* A = up(a); T *S, *U, *V; cudaMalloc(&S, n * sizeof(T)); cudaMalloc(&U, m * n * sizeof(T)); cudaMalloc(&V, n * n * sizeof(T));
  int* info; cudaMalloc(&info, 4); gesvdjInfo_t p; cusolverDnCreateGesvdjInfo(&p); int lw = 0;
  r.status = L2(gesvdj_bufferSize, H, CUSOLVER_EIG_MODE_NOVECTOR, 1, m, n, (const T*) A, m, (const T*) S, (const T*) U, m, (const T*) V, n, &lw, p);
  T* wk; cudaMalloc(&wk, std::max(lw, 1) * sizeof(T));
  if (!r.status) r.status = L2(gesvdj, H, CUSOLVER_EIG_MODE_NOVECTOR, 1, m, n, A, m, S, U, m, V, n, wk, lw, info, p);
  r.info = dinfo(info); for (T x : down(S, n)) r.v.push_back(x);
  cusolverDnDestroyGesvdjInfo(p); cudaFree(wk); cudaFree(A); cudaFree(S); cudaFree(U); cudaFree(V); cudaFree(info); return r;
}
template <class T> Res gesvdjBatched(int n, std::vector<T> a) // 8 square n x n, n <= 32
{
  const int b = 8; Res r; T* A = up(a); T *S, *U, *V; cudaMalloc(&S, n * b * sizeof(T)); cudaMalloc(&U, n * n * b * sizeof(T)); cudaMalloc(&V, n * n * b * sizeof(T));
  int* info; cudaMalloc(&info, 4 * b); gesvdjInfo_t p; cusolverDnCreateGesvdjInfo(&p); int lw = 0;
  r.status = L2(gesvdjBatched_bufferSize, H, CUSOLVER_EIG_MODE_NOVECTOR, n, n, (const T*) A, n, (const T*) S, (const T*) U, n, (const T*) V, n, &lw, p, b);
  T* wk; cudaMalloc(&wk, std::max(lw, 1) * sizeof(T));
  if (!r.status) r.status = L2(gesvdjBatched, H, CUSOLVER_EIG_MODE_NOVECTOR, n, n, A, n, S, U, n, V, n, wk, lw, info, p, b);
  for (int i : down(info, b)) r.info |= i; for (T x : down(S, n * b)) r.v.push_back(x);
  cusolverDnDestroyGesvdjInfo(p); cudaFree(wk); cudaFree(A); cudaFree(S); cudaFree(U); cudaFree(V); cudaFree(info); return r;
}
template <class T> Res gesvda(int m, int n, std::vector<T> a) // 4 matrices, strided
{
  const int b = 4; Res r; T* A = up(a); T *S, *U, *V; cudaMalloc(&S, n * b * sizeof(T)); cudaMalloc(&U, m * n * b * sizeof(T)); cudaMalloc(&V, n * n * b * sizeof(T));
  int* info; cudaMalloc(&info, 4 * b); int lw = 0;
  r.status = L2(gesvdaStridedBatched_bufferSize, H, CUSOLVER_EIG_MODE_VECTOR, n, m, n, (const T*) A, m, (long long) m * n, (const T*) S, (long long) n, (const T*) U, m, (long long) m * n, (const T*) V, n, (long long) n * n, &lw, b);
  T* wk; cudaMalloc(&wk, std::max(lw, 1) * sizeof(T)); std::vector<double> rn(b);
  if (!r.status) r.status = L2(gesvdaStridedBatched, H, CUSOLVER_EIG_MODE_VECTOR, n, m, n, (const T*) A, m, (long long) m * n, S, (long long) n, U, m, (long long) m * n, V, n, (long long) n * n, wk, lw, info, rn.data(), b);
  for (int i : down(info, b)) r.info |= i; for (T x : down(S, n * b)) r.v.push_back(x);
  cudaFree(wk); cudaFree(A); cudaFree(S); cudaFree(U); cudaFree(V); cudaFree(info); return r;
}
template <class T> Res gesvdp(int m, int n, std::vector<T> a)
{
  Res r; T* A = up(a); T *S, *U, *V; cudaMalloc(&S, n * sizeof(T)); cudaMalloc(&U, m * n * sizeof(T)); cudaMalloc(&V, n * n * sizeof(T));
  int* info; cudaMalloc(&info, 4); size_t db, hb; double herr = 0;
  r.status = cusolverDnXgesvdp_bufferSize(H, P, CUSOLVER_EIG_MODE_NOVECTOR, 1, m, n, Tr<T>::R, A, m, Tr<T>::R, S, Tr<T>::R, U, m, Tr<T>::R, V, n, Tr<T>::R, &db, &hb);
  WS w; w.alloc(db, hb);
  if (!r.status) r.status = cusolverDnXgesvdp(H, P, CUSOLVER_EIG_MODE_NOVECTOR, 1, m, n, Tr<T>::R, A, m, Tr<T>::R, S, Tr<T>::R, U, m, Tr<T>::R, V, n, Tr<T>::R, w.d, db, w.h, hb, info, &herr);
  r.info = dinfo(info); for (T x : down(S, n)) r.v.push_back(x); cudaFree(A); cudaFree(S); cudaFree(U); cudaFree(V); cudaFree(info); return r;
}
template <class T> Res geqrf(int m, int n, std::vector<T> a)
{
  Res r; T* A = up(a); T* tau; cudaMalloc(&tau, n * sizeof(T)); int* info; cudaMalloc(&info, 4); size_t db, hb;
  r.status = cusolverDnXgeqrf_bufferSize(H, P, m, n, Tr<T>::R, A, m, Tr<T>::R, tau, Tr<T>::R, &db, &hb);
  WS w; w.alloc(db, hb);
  if (!r.status) r.status = cusolverDnXgeqrf(H, P, m, n, Tr<T>::R, A, m, Tr<T>::R, tau, Tr<T>::R, w.d, db, w.h, hb, info);
  r.info = dinfo(info); auto h = down(A, (size_t) m * n); for (int i = 0; i < n; ++i) r.v.push_back(std::fabs((double) h[i + (size_t) i * m]));
  cudaFree(A); cudaFree(tau); cudaFree(info); return r;
}
template <class T> Res potrf(int n, std::vector<T> a)
{
  Res r; T* A = up(a); int* info; cudaMalloc(&info, 4); size_t db, hb;
  r.status = cusolverDnXpotrf_bufferSize(H, P, CUBLAS_FILL_MODE_LOWER, n, Tr<T>::R, A, n, Tr<T>::R, &db, &hb);
  WS w; w.alloc(db, hb);
  if (!r.status) r.status = cusolverDnXpotrf(H, P, CUBLAS_FILL_MODE_LOWER, n, Tr<T>::R, A, n, Tr<T>::R, w.d, db, w.h, hb, info);
  r.info = dinfo(info); auto h = down(A, (size_t) n * n); for (int i = 0; i < n; ++i) r.v.push_back(h[i + (size_t) i * n]);
  cudaFree(A); cudaFree(info); return r;
}
template <class T> Res getrf(int n, std::vector<T> a)
{
  Res r; T* A = up(a); int64_t* piv; cudaMalloc(&piv, n * 8); int* info; cudaMalloc(&info, 4); size_t db, hb;
  r.status = cusolverDnXgetrf_bufferSize(H, P, n, n, Tr<T>::R, A, n, Tr<T>::R, &db, &hb);
  WS w; w.alloc(db, hb);
  if (!r.status) r.status = cusolverDnXgetrf(H, P, n, n, Tr<T>::R, A, n, piv, Tr<T>::R, w.d, db, w.h, hb, info);
  r.info = dinfo(info); auto h = down(A, (size_t) n * n); for (int i = 0; i < n; ++i) r.v.push_back(std::fabs((double) h[i + (size_t) i * n]));
  cudaFree(A); cudaFree(piv); cudaFree(info); return r;
}
template <class T> Res geev(int n, std::vector<T> a)
{
  Res r; T* A = up(a); std::complex<T>* W; cudaMalloc(&W, n * sizeof(std::complex<T>)); int* info; cudaMalloc(&info, 4); size_t db, hb;
  r.status = cusolverDnXgeev_bufferSize(H, P, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_NOVECTOR, n, Tr<T>::R, A, n, Tr<T>::C, W, Tr<T>::R, nullptr, 1, Tr<T>::R, nullptr, 1, Tr<T>::R, &db, &hb);
  WS w; w.alloc(db, hb);
  if (!r.status) r.status = cusolverDnXgeev(H, P, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_MODE_NOVECTOR, n, Tr<T>::R, A, n, Tr<T>::C, W, Tr<T>::R, nullptr, 1, Tr<T>::R, nullptr, 1, Tr<T>::R, w.d, db, w.h, hb, info);
  r.info = dinfo(info); auto h = down(W, n);
  std::sort(h.begin(), h.end(), [](auto x, auto y) { return x.real() != y.real() ? x.real() < y.real() : x.imag() < y.imag(); });
  for (auto z : h) { r.v.push_back(z.real()); r.v.push_back(z.imag()); }
  cudaFree(A); cudaFree(W); cudaFree(info); return r;
}

template <class T> void run(const std::vector<int>& ks)
{
  const int n = 64, m = 80, nb = 16;
  std::mt19937_64 g(42); std::uniform_real_distribution<double> u(-1, 1);
  std::vector<double> G((size_t) m * n), S(n * n), PD(n * n), Q(n * n), Bt(nb * nb * 8), Bs(nb * nb * 8), Ga(32 * 16 * 4);
  for (auto& x : G) x = u(g);
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { S[i + j * n] = G[i + j * m] + G[j + i * m]; Q[i + j * n] = G[i + j * m]; }
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { double s = 0; for (int k = 0; k < m; ++k) s += G[k + i * m] * G[k + j * m]; PD[i + j * n] = s / m + (i == j); }
  for (int b = 0; b < 8; ++b) for (int i = 0; i < nb; ++i) for (int j = 0; j <= i; ++j) { double v = u(g); Bs[b * nb * nb + i + j * nb] = Bs[b * nb * nb + j + i * nb] = v; }
  for (auto& x : Bt) x = u(g);
  for (auto& x : Ga) x = u(g);
  struct F { const char* name; std::function<Res(double)> f; double p; };
  auto sc = [](const std::vector<double>& a, double s) { std::vector<T> o(a.size()); for (size_t i = 0; i < a.size(); ++i) o[i] = (T) (a[i] * s); return o; };
  std::vector<F> fs = {
    {"syevd", [&](double s) { return syevd<T>(n, sc(S, s)); }, 1},
    {"syevdx", [&](double s) { return syevdx<T>(n, sc(S, s)); }, 1},
    {"syevj", [&](double s) { return syevj<T>(n, sc(S, s)); }, 1},
    {"syevjBatched", [&](double s) { return syevjBatched<T>(nb, sc(Bs, s)); }, 1},
    {"gesvd", [&](double s) { return gesvd<T>(m, n, sc(G, s)); }, 1},
    {"gesvdj", [&](double s) { return gesvdj<T>(m, n, sc(G, s)); }, 1},
    {"gesvdjBatched", [&](double s) { return gesvdjBatched<T>(nb, sc(Bt, s)); }, 1},
    {"gesvdaStrided", [&](double s) { return gesvda<T>(32, 16, sc(Ga, s)); }, 1},
    {"gesvdp", [&](double s) { return gesvdp<T>(m, n, sc(G, s)); }, 1},
    {"geqrf", [&](double s) { return geqrf<T>(m, n, sc(G, s)); }, 1},
    {"potrf", [&](double s) { return potrf<T>(n, sc(PD, s)); }, 0.5},
    {"getrf", [&](double s) { return getrf<T>(n, sc(Q, s)); }, 1},
    {"geev", [&](double s) { return geev<T>(n, sc(Q, s)); }, 1},
  };
  printf("\n%s: log10 of the largest normwise relative deviation from the k = 0 result, per k (s = 2^k)\n%-14s", Tr<T>::name, "function");
  for (int k : ks) printf(" %6d", k);
  printf("\n");
  for (auto& f : fs)
  {
    Res base = f.f(1.0);
    printf("%-14s", f.name);
    if (base.status || base.info) { printf(" base status=%d info=%d\n", base.status, base.info); continue; }
    double bmax = 0; for (double x : base.v) bmax = std::max(bmax, std::fabs(x));
    for (int k : ks)
    {
      Res r = f.f(std::ldexp(1.0, k));
      if (r.status) { printf("   st%-3d", r.status); continue; }
      if (r.info) { printf(" inf%-4d", r.info); continue; }
      double dev = 0; bool nf = false;
      const double back = std::ldexp(1.0, (int) -std::lround(k * f.p));
      for (size_t i = 0; i < base.v.size(); ++i) { if (!std::isfinite(r.v[i])) nf = true; dev = std::max(dev, std::fabs(r.v[i] * back - base.v[i]) / bmax); }
      if (nf) printf("    NaN");
      else printf(" %6.1f", dev > 0 ? std::log10(dev) : -99.0);
    }
    printf("\n");
  }
}

int main()
{
  int v = 0; cusolverGetVersion(&v);
  printf("cusolver version %d\n", v);
  cusolverDnCreate(&H); cusolverDnCreateParams(&P);
  run<double>({-1000, -900, -800, -700, -600, -540, -520, -500, -400, 400, 500, 520, 540, 600, 700, 800, 900, 1000});
  run<float>({-120, -100, -80, -70, -66, -64, -60, -50, 50, 60, 64, 66, 70, 80, 100, 120});
  return 0;
}
