// Dsyevdx / Ssyevdx with range V: an eigenvalue of multiplicity 3 that lies exactly at vu is dropped.
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <stdio.h>

template <class T, class BS, class F> void run(const char* name, int n, T vl, T vu, BS bs, F f)
{
  cusolverDnHandle_t h;
  cusolverDnCreate(&h);
  T* a = new T[(size_t) n * n]();
  for (int i = 0; i < n; ++i) a[i + (size_t) i * n] = T(1 + i / 3); // diag(1,1,1,2,2,2,...)
  T *dA, *dW, *w;
  int *info, lw = 0, m = -1, inf = -1;
  cudaMalloc(&dA, sizeof(T) * n * n);
  cudaMalloc(&dW, sizeof(T) * n);
  cudaMalloc(&info, sizeof(int));
  cudaMemcpy(dA, a, sizeof(T) * n * n, cudaMemcpyHostToDevice);
  bs(h, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_RANGE_V, CUBLAS_FILL_MODE_LOWER, n, dA, n, vl, vu, 0, 0, &m, dW, &lw);
  cudaMalloc(&w, sizeof(T) * lw);
  int st = f(h, CUSOLVER_EIG_MODE_NOVECTOR, CUSOLVER_EIG_RANGE_V, CUBLAS_FILL_MODE_LOWER, n, dA, n, vl, vu, 0, 0, &m, dW, w, lw, info);
  T W[8] = {};
  cudaMemcpy(&inf, info, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(W, dW, sizeof(T) * (m < 8 ? m : 8), cudaMemcpyDeviceToHost);
  printf("%s n=%d (vl, vu] = (%g, %g]: status=%d info=%d meig=%d (expected 6):", name, n, (double) vl, (double) vu, st, inf, m);
  for (int i = 0; i < m && i < 8; ++i) printf(" %g", (double) W[i]);
  printf("\n");
  delete[] a;
}

int main()
{
  run<double>("Dsyevdx", 1000, 167.0, 169.0, cusolverDnDsyevdx_bufferSize, cusolverDnDsyevdx);
  run<double>("Dsyevdx", 100, 17.0, 19.0, cusolverDnDsyevdx_bufferSize, cusolverDnDsyevdx);
  run<float>("Ssyevdx", 513, 85.0f, 87.0f, cusolverDnSsyevdx_bufferSize, cusolverDnSsyevdx);
  return 0;
}
