// 2^20 threads, 64 dependent complex divisions each; median of 25 runs. Divisors with both parts nonzero
// (general path) and real divisors (d == 0).
#include <cuda/std/complex>
#include <cstdio>
#include <algorithm>
#include <vector>

template <class T, bool Real>
__global__ void k(const T* in, T* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  cuda::std::complex<T> z(in[i], in[(i + 1) % n]);
  for (int j = 0; j < 64; ++j)
  {
    const T c = in[(i + 7 * j) % n] + T(1.5), d = Real ? T(0) : in[(i + 13 * j) % n];
    z = z / cuda::std::complex<T>(c, d);
    z = z * cuda::std::complex<T>(c, T(0.25));
  }
  out[i] = z.real() + z.imag();
}

template <class T, bool Real>
float run(const T* in, T* out, int n)
{
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  std::vector<float> t;
  for (int r = 0; r < 26; ++r)
  {
    cudaEventRecord(a); k<T, Real><<<n / 256, 256>>>(in, out, n); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b); if (r) t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

int main()
{
  const int n = 1 << 20;
  std::vector<double> h(n); for (int i = 0; i < n; ++i) h[i] = 0.25 + (i % 977) * 0.001;
  std::vector<float> hf(h.begin(), h.end());
  float *fi, *fo; double *di, *dout;
  cudaMalloc(&fi, n * 4); cudaMalloc(&fo, n * 4); cudaMalloc(&di, n * 8); cudaMalloc(&dout, n * 8);
  cudaMemcpy(fi, hf.data(), n * 4, cudaMemcpyHostToDevice); cudaMemcpy(di, h.data(), n * 8, cudaMemcpyHostToDevice);
  for (int pass = 0; pass < 3; ++pass)
    printf("float general %.3f ms, float real-divisor %.3f ms, double general %.3f ms, double real-divisor %.3f ms\n",
           run<float, false>(fi, fo, n), run<float, true>(fi, fo, n), run<double, false>(di, dout, n), run<double, true>(di, dout, n));
}
