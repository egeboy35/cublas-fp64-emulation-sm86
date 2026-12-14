// device throughput of fp64mp2 sinpi / sincospi and, for scale, sin; median of 15 launches
#include <cuda/fpmp>
#include <cstdio>
#include <algorithm>
#include <vector>
using M = cuda::fp64mp2;

template <int F>
__global__ void k(const double* x, double* o, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  M v(x[i], x[i] * 0x1p-60);
  M r;
  if constexpr (F == 0) r = cuda::sinpi(v);
  else if constexpr (F == 1) { M s, c; cuda::sincospi(v, &s, &c); r = s + c; }
  else r = cuda::sin(v);
  o[i] = r.hi() + r.lo();
}

template <int F>
float run(const double* x, double* o, int n)
{
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  std::vector<float> t;
  for (int r = 0; r < 16; ++r)
  {
    cudaEventRecord(a); k<F><<<(n + 255) / 256, 256>>>(x, o, n); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b); if (r) t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int main()
{
  const int n = 1 << 22;
  double *x, *o;
  cudaMalloc(&x, n * 8); cudaMalloc(&o, n * 8);
  std::vector<double> h(n);
  for (int i = 0; i < n; ++i) h[i] = (i * 0.61803398875) - n * 0.3;
  cudaMemcpy(x, h.data(), n * 8, cudaMemcpyHostToDevice);
  printf("sinpi %.3f ms, sincospi %.3f ms, sin %.3f ms (n = 2^22)\n", run<0>(x, o, n), run<1>(x, o, n), run<2>(x, o, n));
}
