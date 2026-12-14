// Throughput of cuda::std::complex division on the GPU for ordinary operands (no scaling path is taken).
#include <cuda/std/complex>
#include <cstdio>
#include <vector>
#include <random>

template <class T>
__global__ void kdiv(const cuda::std::complex<T>* a, const cuda::std::complex<T>* b, cuda::std::complex<T>* o, int n, int reps)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    cuda::std::complex<T> x = a[i];
    const cuda::std::complex<T> y = b[i];
    for (int r = 0; r < reps; ++r)
    {
      x = x / y; // dependent chain, so the division cannot be hoisted
    }
    o[i] = x;
  }
}

template <class T>
void bench(const char* name)
{
  const int n = 1 << 22, reps = 16;
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> d(0.5, 2.0);
  std::vector<cuda::std::complex<T>> a(n), b(n);
  for (int i = 0; i < n; ++i) { a[i] = {(T) d(rng), (T) d(rng)}; b[i] = {(T) d(rng), (T) d(rng)}; }
  cuda::std::complex<T> *da, *db, *dout;
  cudaMalloc(&da, n * sizeof(a[0])); cudaMalloc(&db, n * sizeof(a[0])); cudaMalloc(&dout, n * sizeof(a[0]));
  cudaMemcpy(da, a.data(), n * sizeof(a[0]), cudaMemcpyHostToDevice);
  cudaMemcpy(db, b.data(), n * sizeof(a[0]), cudaMemcpyHostToDevice);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  float best = 1e30f;
  for (int k = 0; k < 15; ++k)
  {
    cudaEventRecord(e0);
    kdiv<T><<<1024, 256>>>(da, db, dout, n, reps);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    if (k > 2 && ms < best) best = ms;
  }
  printf("%s: %.3f ms for %d divisions, %.1f G div/s\n", name, best, n * reps, n * (double) reps / best / 1e6);
  cudaFree(da); cudaFree(db); cudaFree(dout);
}

int main()
{
  bench<float>("complex<float> ");
  bench<double>("complex<double>");
  return 0;
}
