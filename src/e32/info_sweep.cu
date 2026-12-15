// info contract sweep for cuSOLVER getrf / potrf (legacy, 64-bit X API, batched) and cuBLAS getrfBatched.
// getrf: random matrix with column k zeroed -> U(k,k) is exactly 0 -> info must be k (1-based).
// potrf: Hermitian positive definite matrix with row and column k zeroed -> A(k,k) = 0 -> the leading
// minor of order k is not positive definite -> info must be k. Controls without a zero must give info = 0.
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

static cusolverDnHandle_t sh;
static cublasHandle_t bh;
static std::mt19937_64 rng(1234);
static double U() { return std::uniform_real_distribution<double>(-1, 1)(rng); }

template <class T> T mkv(double re, double im);
template <> double mkv<double>(double re, double) { return re; }
template <> float mkv<float>(double re, double) { return (float) re; }
template <> cuDoubleComplex mkv<cuDoubleComplex>(double re, double im) { return make_cuDoubleComplex(re, im); }
template <> cuComplex mkv<cuComplex>(double re, double im) { return make_cuComplex((float) re, (float) im); }
template <class T> T conjv(T x) { return x; }
template <> cuDoubleComplex conjv(cuDoubleComplex x) { return cuConj(x); }
template <> cuComplex conjv(cuComplex x) { return cuConjf(x); }

template <class T> cudaDataType dtype();
template <> cudaDataType dtype<double>() { return CUDA_R_64F; }
template <> cudaDataType dtype<float>() { return CUDA_R_32F; }
template <> cudaDataType dtype<cuDoubleComplex>() { return CUDA_C_64F; }
template <> cudaDataType dtype<cuComplex>() { return CUDA_C_32F; }
template <class T> const char* tname()
{
  return dtype<T>() == CUDA_R_64F ? "R64" : dtype<T>() == CUDA_R_32F ? "R32" : dtype<T>() == CUDA_C_64F ? "C64" : "C32";
}

// column-major n x n; kk < 0 means no zero
template <class T> std::vector<T> gen_lu(int n, int kk)
{
  std::vector<T> a((size_t) n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      a[i + (size_t) j * n] = (i == j) ? mkv<T>(n + 1.0 + 0.5 * U(), 0.0) : mkv<T>(0.5 * U(), 0.5 * U());
  if (kk >= 0)
    for (int i = 0; i < n; ++i) a[i + (size_t) kk * n] = mkv<T>(0, 0);
  return a;
}
template <class T> std::vector<T> gen_pd(int n, int kk)
{
  std::vector<T> a((size_t) n * n);
  for (int j = 0; j < n; ++j)
    for (int i = j; i < n; ++i)
    {
      T v = (i == j) ? mkv<T>(n + 1.0, 0.0) : mkv<T>(0.5 * U(), 0.5 * U());
      a[i + (size_t) j * n] = v;
      a[j + (size_t) i * n] = conjv(v);
    }
  if (kk >= 0)
    for (int i = 0; i < n; ++i) a[i + (size_t) kk * n] = a[kk + (size_t) i * n] = mkv<T>(0, 0);
  return a;
}

static std::map<std::string, std::pair<int, int>> tally;
static std::vector<std::string> order;
static void report(const std::string& api, int n, int expect, int got, int st)
{
  if (!tally.count(api)) order.push_back(api);
  auto& t = tally[api];
  t.first++;
  if (got != expect || st != 0)
  {
    t.second++;
    if (t.second <= 10)
      printf("MISMATCH %-26s n=%5d expect=%5d got=%5d status=%d\n", api.c_str(), n, expect, got, st);
  }
}

template <class T> T* up(const std::vector<T>& h)
{
  T* d;
  cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T));
  cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
static int down_info(int* d)
{
  int i = -12345;
  cudaMemcpy(&i, d, sizeof(int), cudaMemcpyDeviceToHost);
  return i;
}
static int* new_info()
{
  int* d;
  cudaMalloc(&d, 64 * sizeof(int));
  cudaMemset(d, 0x7f, 64 * sizeof(int));
  return d;
}

template <class T, class BS, class F> void legacy_getrf(const char* name, int n, int kk, bool piv, BS bs, F f)
{
  auto h = gen_lu<T>(n, kk);
  T* dA = up(h);
  int *ipiv = nullptr, *info = new_info(), lw = 0;
  if (piv) cudaMalloc(&ipiv, n * sizeof(int));
  bs(sh, n, n, dA, n, &lw);
  T* w;
  cudaMalloc(&w, std::max(lw, 1) * sizeof(T));
  int st = (int) f(sh, n, n, dA, n, w, ipiv, info);
  report(std::string(name) + (piv ? " piv" : " nopiv"), n, kk + 1, down_info(info), st);
  cudaFree(dA); cudaFree(w); cudaFree(ipiv); cudaFree(info);
}

template <class T> void x_getrf(int n, int kk, bool piv)
{
  auto h = gen_lu<T>(n, kk);
  T* dA = up(h);
  int64_t* ipiv = nullptr;
  int* info = new_info();
  if (piv) cudaMalloc(&ipiv, n * sizeof(int64_t));
  cusolverDnParams_t p;
  cusolverDnCreateParams(&p);
  size_t wd = 0, wh = 0;
  cusolverDnXgetrf_bufferSize(sh, p, n, n, dtype<T>(), dA, n, dtype<T>(), &wd, &wh);
  void* bd;
  cudaMalloc(&bd, std::max<size_t>(wd, 1));
  std::vector<char> bhst(std::max<size_t>(wh, 1));
  int st = (int) cusolverDnXgetrf(sh, p, n, n, dtype<T>(), dA, n, ipiv, dtype<T>(), bd, wd, bhst.data(), wh, info);
  report(std::string("Xgetrf ") + tname<T>() + (piv ? " piv" : " nopiv"), n, kk + 1, down_info(info), st);
  cusolverDnDestroyParams(p);
  cudaFree(dA); cudaFree(bd); cudaFree(ipiv); cudaFree(info);
}

template <class T, class BS, class F> void legacy_potrf(const char* name, int n, int kk, cublasFillMode_t uplo, BS bs, F f)
{
  auto h = gen_pd<T>(n, kk);
  T* dA = up(h);
  int *info = new_info(), lw = 0;
  bs(sh, uplo, n, dA, n, &lw);
  T* w;
  cudaMalloc(&w, std::max(lw, 1) * sizeof(T));
  int st = (int) f(sh, uplo, n, dA, n, w, lw, info);
  report(std::string(name) + (uplo == CUBLAS_FILL_MODE_LOWER ? " L" : " U"), n, kk + 1, down_info(info), st);
  cudaFree(dA); cudaFree(w); cudaFree(info);
}

template <class T> void x_potrf(int n, int kk, cublasFillMode_t uplo)
{
  auto h = gen_pd<T>(n, kk);
  T* dA = up(h);
  int* info = new_info();
  cusolverDnParams_t p;
  cusolverDnCreateParams(&p);
  size_t wd = 0, wh = 0;
  cusolverDnXpotrf_bufferSize(sh, p, uplo, n, dtype<T>(), dA, n, dtype<T>(), &wd, &wh);
  void* bd;
  cudaMalloc(&bd, std::max<size_t>(wd, 1));
  std::vector<char> bhst(std::max<size_t>(wh, 1));
  int st = (int) cusolverDnXpotrf(sh, p, uplo, n, dtype<T>(), dA, n, dtype<T>(), bd, wd, bhst.data(), wh, info);
  report(std::string("Xpotrf ") + tname<T>() + (uplo == CUBLAS_FILL_MODE_LOWER ? " L" : " U"), n, kk + 1, down_info(info), st);
  cusolverDnDestroyParams(p);
  cudaFree(dA); cudaFree(bd); cudaFree(info);
}

// batch of 4: control, zero at kk, control, zero at kk
static void batched(int n, int kk)
{
  const int B = 4;
  std::vector<double*> dA(B);
  std::vector<int> expect(B);
  for (int uplo_i = 0; uplo_i < 2; ++uplo_i)
  {
    cublasFillMode_t uplo = uplo_i ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    for (int b = 0; b < B; ++b)
    {
      expect[b] = (b & 1) ? kk + 1 : 0;
      dA[b]     = up(gen_pd<double>(n, (b & 1) ? kk : -1));
    }
    double** dArr;
    cudaMalloc(&dArr, B * sizeof(double*));
    cudaMemcpy(dArr, dA.data(), B * sizeof(double*), cudaMemcpyHostToDevice);
    int* info = new_info();
    int st    = (int) cusolverDnDpotrfBatched(sh, uplo, n, dArr, n, info, B);
    std::vector<int> hi(B);
    cudaMemcpy(hi.data(), info, B * sizeof(int), cudaMemcpyDeviceToHost);
    for (int b = 0; b < B; ++b) report(uplo_i ? "DpotrfBatched U" : "DpotrfBatched L", n, expect[b], hi[b], st);
    for (auto p : dA) cudaFree(p);
    cudaFree(dArr); cudaFree(info);
  }
  for (int piv = 0; piv < 2; ++piv)
  {
    for (int b = 0; b < B; ++b)
    {
      expect[b] = (b & 1) ? kk + 1 : 0;
      dA[b]     = up(gen_lu<double>(n, (b & 1) ? kk : -1));
    }
    double** dArr;
    cudaMalloc(&dArr, B * sizeof(double*));
    cudaMemcpy(dArr, dA.data(), B * sizeof(double*), cudaMemcpyHostToDevice);
    int* info = new_info();
    int* P    = nullptr;
    if (piv) cudaMalloc(&P, (size_t) n * B * sizeof(int));
    int st = (int) cublasDgetrfBatched(bh, n, dArr, n, P, info, B);
    std::vector<int> hi(B);
    cudaMemcpy(hi.data(), info, B * sizeof(int), cudaMemcpyDeviceToHost);
    for (int b = 0; b < B; ++b) report(piv ? "cublasDgetrfBatched piv" : "cublasDgetrfBatched nopiv", n, expect[b], hi[b], st);
    for (auto p : dA) cudaFree(p);
    cudaFree(dArr); cudaFree(info); cudaFree(P);
  }
}

int main()
{
  cusolverDnCreate(&sh);
  cublasCreate(&bh);
  int ver = 0;
  cusolverGetVersion(&ver);
  printf("cuSOLVER version %d\n", ver);
  std::vector<int> sizes;
  for (int n = 1; n <= 16; ++n) sizes.push_back(n);
  for (int b : {32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048})
    for (int d : {-1, 0, 1}) sizes.push_back(b + d);
  const auto L = CUBLAS_FILL_MODE_LOWER, Up = CUBLAS_FILL_MODE_UPPER;
  for (int n : sizes)
  {
    std::vector<int> ks = {-1, 0, n / 2, n - 1};
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    for (int kk : ks)
    {
      for (bool piv : {true, false})
      {
        legacy_getrf<double>("Dgetrf", n, kk, piv, cusolverDnDgetrf_bufferSize, cusolverDnDgetrf);
        legacy_getrf<float>("Sgetrf", n, kk, piv, cusolverDnSgetrf_bufferSize, cusolverDnSgetrf);
        legacy_getrf<cuDoubleComplex>("Zgetrf", n, kk, piv, cusolverDnZgetrf_bufferSize, cusolverDnZgetrf);
        x_getrf<double>(n, kk, piv);
        x_getrf<cuComplex>(n, kk, piv);
      }
      for (auto uplo : {L, Up})
      {
        legacy_potrf<double>("Dpotrf", n, kk, uplo, cusolverDnDpotrf_bufferSize, cusolverDnDpotrf);
        legacy_potrf<float>("Spotrf", n, kk, uplo, cusolverDnSpotrf_bufferSize, cusolverDnSpotrf);
        legacy_potrf<cuDoubleComplex>("Zpotrf", n, kk, uplo, cusolverDnZpotrf_bufferSize, cusolverDnZpotrf);
        x_potrf<double>(n, kk, uplo);
        x_potrf<cuComplex>(n, kk, uplo);
      }
      if (kk >= 0 && n <= 1025) batched(n, kk);
    }
  }
  cudaError_t e = cudaDeviceSynchronize();
  printf("cuda: %s\n", cudaGetErrorString(e));
  printf("\n%-28s %7s %10s\n", "api", "tests", "mismatch");
  for (auto& k : order) printf("%-28s %7d %10d\n", k.c_str(), tally[k].first, tally[k].second);
  return 0;
}
