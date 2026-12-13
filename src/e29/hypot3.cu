// 3-argument cuda::std::hypot: spurious overflow / precision loss near the scaling thresholds
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cstdio>
#include <cmath>
#include <quadmath.h>

template <class T>
__host__ __device__ T h3(T x, T y, T z) { return cuda::std::hypot(x, y, z); }

template <class T>
__global__ void kern(const T* in, T* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = h3(in[3 * i], in[3 * i + 1], in[3 * i + 2]);
}

template <class T>
__float128 ref(T x, T y, T z)
{
  __float128 a = x, b = y, c = z;
  return sqrtq(a * a + b * b + c * c);
}

template <class T>
void run(const char* name, const T* vals, int n)
{
  T *din, *dout;
  cudaMalloc(&din, 3 * n * sizeof(T));
  cudaMalloc(&dout, n * sizeof(T));
  cudaMemcpy(din, vals, 3 * n * sizeof(T), cudaMemcpyHostToDevice);
  kern<<<(n + 127) / 128, 128>>>(din, dout, n);
  T* dev = new T[n];
  cudaMemcpy(dev, dout, n * sizeof(T), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
  {
    T x = vals[3 * i], y = vals[3 * i + 1], z = vals[3 * i + 2];
    T host = h3(x, y, z);
    T r    = (T) ref(x, y, z);
    printf("%s hypot(%.6Lg, %.6Lg, %.6Lg): host %.9Lg, device %.9Lg, exact %.9Lg\n", name, (long double) x,
           (long double) y, (long double) z, (long double) host, (long double) dev[i], (long double) r);
  }
  cudaFree(din);
  cudaFree(dout);
  delete[] dev;
}

int main()
{
  const float f[] = {1.1e19f, 1.1e19f, 1.1e19f, 1.8e19f, 1.8e19f, 1.8e19f, 1.8e19f, 1.8e19f, 0.f,
                     1.0e19f, 1.0e19f, 1.0e19f, 2.0e19f, 2.0e19f, 2.0e19f};
  run("float ", f, 5);
  const double d[] = {1e154, 1e154, 1e154, 1.3e154, 1.3e154, 0., 1.4e154, 1.4e154, 1.4e154,
                      4.9406564584124654e-324, 0., 0., 1e-320, 1e-320, 1e-320};
  run("double", d, 5);
  // smallest-scale side: values just above the underflow threshold 2^-64 (float), all three equal
  const float u[] = {0x1.000002p-64f, 0x1.000002p-64f, 0x1.000002p-64f, 0x1.fffffep-64f, 0x1.fffffep-64f, 0x1.fffffep-64f};
  run("float ", u, 2);
  // count float inputs (x = y = z) that overflow although the exact result is finite
  long bad = 0, total = 0;
  for (float x = 1e18f; x < 0x1p64f; x = nextafterf(x, INFINITY))
  {
    ++total;
    if (std::isinf(h3(x, x, x)))
    {
      ++bad;
    }
  }
  printf("float x=y=z in [1e18, 2^64): %ld of %ld give inf\n", bad, total);
  return 0;
}
