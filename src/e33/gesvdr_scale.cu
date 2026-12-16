// cusolverDnDgesvdr / Sgesvdr (randomized SVD) scaling sweep. A = 2^k * diag(1..16) padded to 32x16.
// Exact singular values are (16..1)*2^k. If gesvdr forms A^T A like gesvdaStridedBatched it will overflow
// for large k. Compare against the exact scaling and against cusolverDnDgesvd (reference, exact at every k).
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cmath>
#include <cstdio>
#include <vector>

#define CK(x) do { auto e_ = (x); if (e_ != cudaSuccess) { printf("CUDA line %d: %s\n", __LINE__, cudaGetErrorString(e_)); } } while (0)

template <class T> cudaDataType dt();
template <> cudaDataType dt<double>() { return CUDA_R_64F; }
template <> cudaDataType dt<float>() { return CUDA_R_32F; }

template <class T>
void run(cusolverDnHandle_t h, int k, const char* tag)
{
  const int m = 32, n = 16, rank = 10, iters = 2, p = 4; // rank + p <= n required; top `rank` singular values
  std::vector<T> A((size_t) m * n, T(0));
  for (int i = 0; i < n; ++i) A[i + (size_t) i * m] = (T) ldexp(i + 1.0, k);
  T *dA, *dS, *dU, *dV, *dwork;
  int* dinfo;
  CK(cudaMalloc(&dA, sizeof(T) * m * n));
  CK(cudaMalloc(&dS, sizeof(T) * n));
  CK(cudaMalloc(&dU, sizeof(T) * m * n));
  CK(cudaMalloc(&dV, sizeof(T) * n * n));
  CK(cudaMalloc(&dinfo, sizeof(int)));
  CK(cudaMemcpy(dA, A.data(), sizeof(T) * m * n, cudaMemcpyHostToDevice));
  cusolverDnParams_t par;
  cusolverDnCreateParams(&par);
  size_t wd = 0, wh = 0;
  cusolverStatus_t st = cusolverDnXgesvdr_bufferSize(
    h, par, 'S', 'S', m, n, rank, p, iters, dt<T>(), dA, m, dt<T>(), dS, dt<T>(), dU, m, dt<T>(), dV, n, dt<T>(), &wd, &wh);
  void* wdv;
  CK(cudaMalloc(&wdv, wd ? wd : 1));
  std::vector<char> whv(wh ? wh : 1);
  st = cusolverDnXgesvdr(h, par, 'S', 'S', m, n, rank, p, iters, dt<T>(), dA, m, dt<T>(), dS, dt<T>(), dU, m, dt<T>(), dV, n,
                         dt<T>(), wdv, wd, whv.data(), wh, dinfo);
  CK(cudaDeviceSynchronize());
  int info = -1;
  std::vector<T> S(n, T(0));
  CK(cudaMemcpy(&info, dinfo, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(S.data(), dS, sizeof(T) * n, cudaMemcpyDeviceToHost));
  // check: S[i] / 2^k should be n - i (i.e. 16, 15, ..., 1)
  double worst = 0;
  bool nan = false;
  for (int i = 0; i < rank; ++i) // S[i] should be (n - i) * 2^k, i.e. 16, 15, ..., 7
  {
    double s = ldexp((double) S[i], -k);
    if (std::isnan(s) || std::isinf(s)) nan = true;
    double rel = std::fabs(s - (n - i)) / (n - i);
    if (rel > worst) worst = rel;
  }
  printf("%s k=%5d status=%d info=%d maxrelerr=%.2g S[0]/2^k=%g (exp 16) S[%d]/2^k=%g (exp %d)%s\n",
         tag, k, (int) st, info, worst, ldexp((double) S[0], -k), rank - 1, ldexp((double) S[rank - 1], -k), n - rank + 1,
         nan ? "  <-- NaN/Inf" : (worst > 1e-5 ? "  <-- WRONG" : ""));
  cusolverDnDestroyParams(par);
  cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dV); cudaFree(dinfo); cudaFree(wdv);
}

int main()
{
  cusolverDnHandle_t h;
  cusolverDnCreate(&h);
  int ver = 0;
  cusolverGetVersion(&ver);
  printf("cuSOLVER %d\n", ver);
  printf("== double\n");
  for (int k : {0, 100, 300, 400, 450, 480, 500, 505, 510, 520, 540, 600, 700, -100, -300, -400, -500, -510, -520, -540, -600})
    run<double>(h, k, "Dgesvdr");
  printf("== float\n");
  for (int k : {0, 40, 50, 55, 58, 60, 62, 64, 70, 80, 100, 120, -40, -50, -55, -60, -62, -64, -70, -100, -120})
    run<float>(h, k, "Sgesvdr");
  return 0;
}
