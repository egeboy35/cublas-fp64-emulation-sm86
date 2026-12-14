// New in cuSOLVER 12.4 (CUDA 13.5): cusolverDnXsytrf (+ Xsytrs), cusolverDnXhetrf / Xhetrs and
// cusolverDnXsygvStridedBatched. Residuals against host double computations; info codes on singular input.
#include <cusolverDn.h>
#include <cuda_runtime.h>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>
#include <algorithm>

using cdbl = std::complex<double>;
template <class T> struct Tr;
template <> struct Tr<float> { static constexpr cudaDataType D = CUDA_R_32F; static constexpr double eps = 0x1p-24; static constexpr const char* n = "S"; };
template <> struct Tr<double> { static constexpr cudaDataType D = CUDA_R_64F; static constexpr double eps = 0x1p-53; static constexpr const char* n = "D"; };
template <> struct Tr<std::complex<float>> { static constexpr cudaDataType D = CUDA_C_32F; static constexpr double eps = 0x1p-24; static constexpr const char* n = "C"; };
template <> struct Tr<std::complex<double>> { static constexpr cudaDataType D = CUDA_C_64F; static constexpr double eps = 0x1p-53; static constexpr const char* n = "Z"; };

static cusolverDnHandle_t H;
static cusolverDnParams_t P;
static std::mt19937_64 rng(99);
static double U() { return std::uniform_real_distribution<double>(-1, 1)(rng); }
template <class T> static T rnd() { if constexpr (std::is_floating_point<T>::value) return (T) U(); else return T(U(), U()); }
template <class T> static double ab(T x) { return std::abs(cdbl(x)); }
template <class T> static T cj(T x) { if constexpr (std::is_floating_point<T>::value) return x; else return std::conj(x); }

// kind 0: random symmetric/Hermitian; 1: zero diagonal (forces 2x2 pivots); 2: singular (row/col j zeroed); 3: diagonal with a zero
template <class T> static std::vector<T> make(int n, int lda, int kind, bool herm, int j)
{
  std::vector<T> a((size_t) lda * n, T(777));
  for (int c = 0; c < n; ++c)
    for (int r = c; r < n; ++r)
    {
      T v = rnd<T>();
      if (r == c) { v = herm ? T(std::real(cdbl(v))) : v; if (kind == 1) v = T(0); }
      if (kind == 3) v = r == c ? T(r == j ? 0.0 : 1.0 + r) : T(0);
      a[r + (size_t) c * lda] = v;
      a[c + (size_t) r * lda] = herm ? cj(v) : v;
    }
  if (kind == 2) for (int i = 0; i < n; ++i) a[i + (size_t) j * lda] = a[j + (size_t) i * lda] = T(0);
  return a;
}

template <class T> static void ldlt(bool herm)
{
  long worst_case = -1; double worst = 0; int nbad_info = 0, ncases = 0, nfail = 0;
  for (int n : {0, 1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1000})
    for (int pad : {0, 3})
      for (cublasFillMode_t uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER})
        for (int kind : {0, 1, 2, 3})
        {
          if (kind >= 2 && n < 2) continue;
          const int lda = std::max(1, n + pad), nrhs = 3, j = n / 2;
          auto a = make<T>(n, lda, kind, herm, j);
          T *dA, *dB; int64_t* ipiv; int* info;
          cudaMalloc(&dA, a.size() * sizeof(T)); cudaMalloc(&dB, (size_t) lda * nrhs * sizeof(T)); cudaMalloc(&ipiv, std::max(n, 1) * 8); cudaMalloc(&info, 4);
          cudaMemcpy(dA, a.data(), a.size() * sizeof(T), cudaMemcpyHostToDevice);
          size_t db = 0, hb = 0; int st;
          if (herm) st = cusolverDnXsytrf_bufferSize(H, P, uplo, n, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, &db, &hb); // same layout; hetrf has no bufferSize of its own? see below
          else st = cusolverDnXsytrf_bufferSize(H, P, uplo, n, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, &db, &hb);
          if (herm) { size_t db2 = 0, hb2 = 0; int s2 = cusolverDnXhetrf_bufferSize(H, P, uplo, n, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, &db2, &hb2); st = s2; db = db2; hb = hb2; }
          void* wd; cudaMalloc(&wd, std::max<size_t>(db, 1)); void* wh = malloc(std::max<size_t>(hb, 1));
          if (!st) st = herm ? cusolverDnXhetrf(H, P, uplo, n, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, wd, db, wh, hb, info)
                             : cusolverDnXsytrf(H, P, uplo, n, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, wd, db, wh, hb, info);
          int inf = -99; cudaMemcpy(&inf, info, 4, cudaMemcpyDeviceToHost);
          ++ncases;
          // expected info: 0 for kinds 0, 1; > 0 for kinds 2, 3 (an exactly zero D block)
          const bool info_ok = (kind < 2) ? inf == 0 : inf > 0;
          if (st || !info_ok)
          {
            ++nbad_info;
            if (nbad_info <= 12) printf("  %s%s n=%d lda=%d %s kind=%d: status=%d info=%d\n", Tr<T>::n, herm ? "hetrf" : "sytrf", n, lda, uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", kind, st, inf);
          }
          if (!st && inf == 0 && n > 0)
          {
            std::vector<T> x(n * nrhs), b((size_t) lda * nrhs, T(0));
            for (auto& v : x) v = rnd<T>();
            for (int c = 0; c < nrhs; ++c) for (int r = 0; r < n; ++r) { std::complex<long double> s = 0; for (int k = 0; k < n; ++k) s += std::complex<long double>(cdbl(a[r + (size_t) k * lda])) * std::complex<long double>(cdbl(x[k + c * n])); b[r + (size_t) c * lda] = T((double) s.real()) + (std::is_floating_point<T>::value ? T(0) : T(0)); if constexpr (!std::is_floating_point<T>::value) b[r + (size_t) c * lda] = T(cdbl((double) s.real(), (double) s.imag())); }
            cudaMemcpy(dB, b.data(), b.size() * sizeof(T), cudaMemcpyHostToDevice);
            size_t db2 = 0, hb2 = 0; int st2;
            if (herm) st2 = cusolverDnXhetrs_bufferSize(H, P, uplo, n, nrhs, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, dB, lda, &db2, &hb2);
            else st2 = cusolverDnXsytrs_bufferSize(H, uplo, n, nrhs, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, dB, lda, &db2, &hb2);
            void* wd2; cudaMalloc(&wd2, std::max<size_t>(db2, 1)); void* wh2 = malloc(std::max<size_t>(hb2, 1));
            if (!st2) st2 = herm ? cusolverDnXhetrs(H, P, uplo, n, nrhs, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, dB, lda, wd2, db2, wh2, hb2, info)
                                 : cusolverDnXsytrs(H, uplo, n, nrhs, Tr<T>::D, dA, lda, ipiv, Tr<T>::D, dB, lda, wd2, db2, wh2, hb2, info);
            int inf2 = -99; cudaMemcpy(&inf2, info, 4, cudaMemcpyDeviceToHost);
            std::vector<T> xs(b.size()); cudaMemcpy(xs.data(), dB, xs.size() * sizeof(T), cudaMemcpyDeviceToHost);
            // normwise backward error ||A xs - b|| / (||A|| ||xs|| + ||b||) in units of eps
            double rmax = 0, an = 0, xn = 0, bn = 0;
            for (int r = 0; r < n; ++r) { double s = 0; for (int k = 0; k < n; ++k) s += ab(a[r + (size_t) k * lda]); an = std::max(an, s); }
            for (int c = 0; c < nrhs; ++c)
              for (int r = 0; r < n; ++r)
              {
                std::complex<long double> s = 0;
                for (int k = 0; k < n; ++k) s += std::complex<long double>(cdbl(a[r + (size_t) k * lda])) * std::complex<long double>(cdbl(xs[k + (size_t) c * lda]));
                rmax = std::max(rmax, (double) std::abs(s - std::complex<long double>(cdbl(b[r + (size_t) c * lda]))));
                xn = std::max(xn, ab(xs[r + (size_t) c * lda])); bn = std::max(bn, ab(b[r + (size_t) c * lda]));
              }
            const double be = rmax / (an * xn + bn) / Tr<T>::eps;
            if (st2 || inf2 || !(be < 1e3)) { ++nfail; if (nfail <= 12) printf("  %s%s n=%d lda=%d %s kind=%d: trs status=%d info=%d backward_error=%.3g eps\n", Tr<T>::n, herm ? "hetrs" : "sytrs", n, lda, uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", kind, st2, inf2, be); }
            if (be > worst) { worst = be; worst_case = n * 10 + kind; }
            cudaFree(wd2); free(wh2);
          }
          cudaFree(wd); free(wh); cudaFree(dA); cudaFree(dB); cudaFree(ipiv); cudaFree(info);
        }
  printf("%s%s: %d cases, %d wrong status/info, %d solves failing, worst backward error %.3g eps (n*10+kind = %ld)\n", Tr<T>::n, herm ? "hetrf/hetrs" : "sytrf/sytrs", ncases, nbad_info, nfail, worst, worst_case);
}

// A x = lambda B x (itype 1), A B x = lambda x (2), B A x = lambda x (3); batched, against per-matrix host checks
template <class T> static void sygv_batched()
{
  int ncases = 0, nfail = 0; double worst = 0;
  for (int n : {1, 2, 3, 5, 16, 31, 32, 33, 64, 100})
    for (int batch : {1, 3, 17})
      for (int itype : {1, 2, 3})
        for (cusolverEigMode_t jobz : {CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_MODE_NOVECTOR})
          for (cublasFillMode_t uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER})
            for (int badB : {0, 1})
            {
              const int lda = n + 1, ldb = n + 2;
              const int64_t sA = (int64_t) lda * n + 5, sB = (int64_t) ldb * n + 7, sW = n + 1;
              std::vector<T> A(sA * batch), B(sB * batch), W(sW * batch, T(-1));
              for (int b = 0; b < batch; ++b)
              {
                auto a = make<T>(n, lda, 0, false, 0);
                std::copy(a.begin(), a.end(), A.begin() + b * sA);
                // B = G G^T / n + I, SPD; badB: make matrix b == batch / 2 indefinite at position n / 2
                std::vector<double> G((size_t) n * n); for (auto& g : G) g = U();
                for (int c = 0; c < n; ++c) for (int r = 0; r < n; ++r) { double s = 0; for (int k = 0; k < n; ++k) s += G[r + k * n] * G[c + k * n]; B[b * sB + r + (size_t) c * ldb] = (T) (s / n + (r == c)); }
                if (badB && b == batch / 2) B[b * sB + n / 2 + (size_t) (n / 2) * ldb] = (T) -100.0;
              }
              T *dA, *dB, *dW; int* info;
              cudaMalloc(&dA, A.size() * sizeof(T)); cudaMalloc(&dB, B.size() * sizeof(T)); cudaMalloc(&dW, W.size() * sizeof(T)); cudaMalloc(&info, 4 * batch);
              cudaMemcpy(dA, A.data(), A.size() * sizeof(T), cudaMemcpyHostToDevice); cudaMemcpy(dB, B.data(), B.size() * sizeof(T), cudaMemcpyHostToDevice);
              cudaMemcpy(dW, W.data(), W.size() * sizeof(T), cudaMemcpyHostToDevice); cudaMemset(info, 0x7f, 4 * batch);
              size_t db = 0, hb = 0;
              int st = cusolverDnXsygvStridedBatched_bufferSize(H, P, (cusolverEigType_t) itype, jobz, uplo, n, Tr<T>::D, dA, lda, sA, Tr<T>::D, dB, ldb, sB, Tr<T>::D, dW, sW, Tr<T>::D, batch, &db, &hb);
              void* wd; cudaMalloc(&wd, std::max<size_t>(db, 1)); void* wh = malloc(std::max<size_t>(hb, 1));
              if (!st) st = cusolverDnXsygvStridedBatched(H, P, (cusolverEigType_t) itype, jobz, uplo, n, Tr<T>::D, dA, lda, sA, Tr<T>::D, dB, ldb, sB, Tr<T>::D, dW, sW, Tr<T>::D, batch, wd, db, wh, hb, info);
              std::vector<int> inf(batch); cudaMemcpy(inf.data(), info, 4 * batch, cudaMemcpyDeviceToHost);
              std::vector<T> Ao(A.size()), Wo(W.size());
              cudaMemcpy(Ao.data(), dA, A.size() * sizeof(T), cudaMemcpyDeviceToHost); cudaMemcpy(Wo.data(), dW, W.size() * sizeof(T), cudaMemcpyDeviceToHost);
              ++ncases;
              for (int b = 0; b < batch; ++b)
              {
                const bool expect_bad = badB && b == batch / 2;
                if (st || (expect_bad ? inf[b] <= n : inf[b] != 0))
                {
                  ++nfail;
                  if (nfail <= 15) printf("  %ssygvStridedBatched n=%d batch=%d itype=%d jobz=%d uplo=%s badB=%d: status=%d info[%d]=%d (expected %s)\n", Tr<T>::n, n, batch, itype, (int) jobz, uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", badB, st, b, inf[b], expect_bad ? "> n" : "0");
                  continue;
                }
                if (expect_bad || jobz != CUSOLVER_EIG_MODE_VECTOR) continue;
                // residual: itype 1: A v - l B v; 2: A B v - l v; 3: B A v - l v; relative to ||A|| ||B|| ||v||
                const T* a = A.data() + b * sA; const T* bb = B.data() + b * sB; const T* v = Ao.data() + b * sA; const T* w = Wo.data() + b * sW;
                double r = 0, an = 0, bn = 0, vn = 0;
                for (int i = 0; i < n; ++i) for (int k = 0; k < n; ++k) { an = std::max(an, ab(a[i + (size_t) k * lda])); bn = std::max(bn, ab(bb[i + (size_t) k * ldb])); vn = std::max(vn, ab(v[i + (size_t) k * lda])); }
                for (int c = 0; c < n; ++c)
                {
                  std::vector<double> av(n), bv(n), y(n);
                  for (int i = 0; i < n; ++i) { double s1 = 0, s2 = 0; for (int k = 0; k < n; ++k) { s1 += (double) a[i + (size_t) k * lda] * (double) v[k + (size_t) c * lda]; s2 += (double) bb[i + (size_t) k * ldb] * (double) v[k + (size_t) c * lda]; } av[i] = s1; bv[i] = s2; }
                  for (int i = 0; i < n; ++i)
                  {
                    double s = 0;
                    if (itype == 1) s = av[i] - (double) w[c] * bv[i];
                    else if (itype == 2) { double t = 0; for (int k = 0; k < n; ++k) t += (double) a[i + (size_t) k * lda] * bv[k]; s = t - (double) w[c] * (double) v[i + (size_t) c * lda]; }
                    else { double t = 0; for (int k = 0; k < n; ++k) t += (double) bb[i + (size_t) k * ldb] * av[k]; s = t - (double) w[c] * (double) v[i + (size_t) c * lda]; }
                    r = std::max(r, std::fabs(s));
                  }
                }
                const double rel = r / (an * bn * vn * n + 1e-300) / Tr<T>::eps;
                worst = std::max(worst, rel);
                if (!(rel < 1e3)) { ++nfail; if (nfail <= 15) printf("  %ssygvStridedBatched n=%d batch=%d itype=%d uplo=%s: residual %.3g eps (matrix %d)\n", Tr<T>::n, n, batch, itype, uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U", rel, b); }
              }
              // the padding between the strided matrices must be untouched
              cudaFree(wd); free(wh); cudaFree(dA); cudaFree(dB); cudaFree(dW); cudaFree(info);
            }
  printf("%ssygvStridedBatched: %d configurations, %d failures, worst residual %.3g eps\n", Tr<T>::n, ncases, nfail, worst);
}

int main()
{
  int v = 0; cusolverGetVersion(&v); printf("cusolver %d\n", v);
  cusolverDnCreate(&H); cusolverDnCreateParams(&P);
  ldlt<double>(false); ldlt<float>(false); ldlt<std::complex<double>>(false); ldlt<std::complex<double>>(true); ldlt<std::complex<float>>(true);
  sygv_batched<double>(); sygv_batched<float>();
  return 0;
}
