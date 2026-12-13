// cuda::std::fma for __half and __nv_bfloat16 against the correctly rounded result (one rounding of the exact
// x * y + z), on the host and on the device. Writes the triples and both results to a file; fma16_ref.cpp checks them.
#include <cuda/std/cmath>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

template <class T>
__global__ void k(const uint16_t* x, const uint16_t* y, const uint16_t* z, uint16_t* r, size_t n)
{
  size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
  if (i < n)
  {
    T a, b, c;
    memcpy(&a, x + i, 2); memcpy(&b, y + i, 2); memcpy(&c, z + i, 2);
    T v = cuda::std::fma(a, b, c);
    memcpy(r + i, &v, 2);
  }
}

template <class T>
void run(const char* tag, size_t n, FILE* out)
{
  const bool half = tag[0] == 'h';
  std::mt19937_64 rng(half ? 1 : 2);
  std::vector<uint16_t> x(n), y(n), z(n), rh(n), rd(n);
  const int shift = half ? 10 : 7;
  const int emax = half ? 0x1F : 0xFF;
  const int bias = half ? 15 : 127;
  for (size_t i = 0; i < n; ++i)
  {
    uint16_t a = uint16_t(rng()), b = uint16_t(rng()), c = uint16_t(rng());
    // in two thirds of the cases put z near x * y in magnitude, so that cancellation and midpoints are common
    if (i % 3 != 0)
    {
      int ea = (a >> shift) & emax, eb = (b >> shift) & emax;
      int ec = ea + eb - bias + int(rng() % 5) - 2;
      if (ec < 1) ec = 1;
      if (ec > emax - 1) ec = emax - 1;
      c = uint16_t((c & ~(emax << shift)) | (ec << shift));
    }
    x[i] = a; y[i] = b; z[i] = c;
    T ta, tb, tc;
    memcpy(&ta, &a, 2); memcpy(&tb, &b, 2); memcpy(&tc, &c, 2);
    T v = cuda::std::fma(ta, tb, tc);
    memcpy(&rh[i], &v, 2);
  }
  uint16_t *dx, *dy, *dz, *dr;
  cudaMalloc(&dx, 2 * n); cudaMalloc(&dy, 2 * n); cudaMalloc(&dz, 2 * n); cudaMalloc(&dr, 2 * n);
  cudaMemcpy(dx, x.data(), 2 * n, cudaMemcpyHostToDevice);
  cudaMemcpy(dy, y.data(), 2 * n, cudaMemcpyHostToDevice);
  cudaMemcpy(dz, z.data(), 2 * n, cudaMemcpyHostToDevice);
  k<T><<<(n + 255) / 256, 256>>>(dx, dy, dz, dr, n);
  cudaMemcpy(rd.data(), dr, 2 * n, cudaMemcpyDeviceToHost);
  cudaFree(dx); cudaFree(dy); cudaFree(dz); cudaFree(dr);
  fwrite(tag, 1, 4, out);
  fwrite(&n, sizeof n, 1, out);
  fwrite(x.data(), 2, n, out); fwrite(y.data(), 2, n, out); fwrite(z.data(), 2, n, out);
  fwrite(rh.data(), 2, n, out); fwrite(rd.data(), 2, n, out);
}

int main(int argc, char** argv)
{
  FILE* out = fopen(argc > 1 ? argv[1] : "/tmp/fma16.bin", "wb");
  run<__half>("half", 20000000, out);
  run<__nv_bfloat16>("bf16", 20000000, out);
  fclose(out);
  printf("written\n");
}
