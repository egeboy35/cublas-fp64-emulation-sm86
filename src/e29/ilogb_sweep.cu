// cuda::std::ilogb / logb for every positive float subnormal and 2^24 random float and double bit patterns, on the
// device (reference: CUDA's own ilogbf / logbf / ilogb / logb) and on the host (reference: libm).
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

__global__ void kf(const uint32_t* in, int n, unsigned long long* bad, uint32_t* first)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = cuda::std::bit_cast<float>(in[i]);
  bool ok = cuda::std::ilogb(x) == ::ilogbf(x);
  float a = cuda::std::logb(x), b = ::logbf(x);
  ok = ok && (a == b || (a != a && b != b));
  if (!ok) { if (atomicAdd(bad, 1ull) == 0) *first = in[i]; }
}

__global__ void kd(const uint64_t* in, int n, unsigned long long* bad, uint64_t* first)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = cuda::std::bit_cast<double>(in[i]);
  bool ok = cuda::std::ilogb(x) == ::ilogb(x);
  double a = cuda::std::logb(x), b = ::logb(x);
  ok = ok && (a == b || (a != a && b != b));
  if (!ok) { if (atomicAdd(bad, 1ull) == 0) *first = in[i]; }
}

int main()
{
  const int N = 1 << 24;
  std::mt19937_64 rng(5);
  std::vector<uint32_t> f(N);
  std::vector<uint64_t> d(N);
  for (int pass = 0; pass < 2; ++pass)
  {
    // pass 0: all positive float subnormals (and zero); pass 1: random bit patterns
    for (int i = 0; i < N; ++i) f[i] = pass == 0 ? uint32_t(i >> 1) | (uint32_t(i & 1) << 31) : uint32_t(rng());
    for (int i = 0; i < N; ++i) d[i] = pass == 0 ? (uint64_t(rng()) & 0x800FFFFFFFFFFFFFull) : uint64_t(rng());
    // host
    unsigned long long hbf = 0, hbd = 0; uint32_t hf = 0; uint64_t hd = 0;
    for (int i = 0; i < N; ++i)
    {
      float x = cuda::std::bit_cast<float>(f[i]);
      float a = cuda::std::logb(x), b = std::logb(x);
      if (cuda::std::ilogb(x) != std::ilogb(x) || !(a == b || (a != a && b != b))) { if (!hbf++) hf = f[i]; }
      double y = cuda::std::bit_cast<double>(d[i]);
      double c = cuda::std::logb(y), e = std::logb(y);
      if (cuda::std::ilogb(y) != std::ilogb(y) || !(c == e || (c != c && e != e))) { if (!hbd++) hd = d[i]; }
    }
    // device
    uint32_t* df; uint64_t* dd; unsigned long long* bad; uint32_t* ff; uint64_t* fd;
    cudaMalloc(&df, 4ull * N); cudaMalloc(&dd, 8ull * N); cudaMalloc(&bad, 16); cudaMalloc(&ff, 4); cudaMalloc(&fd, 8);
    cudaMemcpy(df, f.data(), 4ull * N, cudaMemcpyHostToDevice);
    cudaMemcpy(dd, d.data(), 8ull * N, cudaMemcpyHostToDevice);
    cudaMemset(bad, 0, 16);
    kf<<<N / 256, 256>>>(df, N, bad, ff);
    kd<<<N / 256, 256>>>(dd, N, bad + 1, fd);
    unsigned long long b[2]; uint32_t dff = 0; uint64_t dfd = 0;
    cudaMemcpy(b, bad, 16, cudaMemcpyDeviceToHost); cudaMemcpy(&dff, ff, 4, cudaMemcpyDeviceToHost); cudaMemcpy(&dfd, fd, 8, cudaMemcpyDeviceToHost);
    printf("%s: float host wrong %llu (e.g. %#010x), device wrong %llu (e.g. %#010x) | double host wrong %llu (e.g. %#018llx), device wrong %llu (e.g. %#018llx)\n",
           pass == 0 ? "subnormals" : "random    ", hbf, hf, b[0], b[0] ? dff : 0, hbd, (unsigned long long) hd, b[1], (unsigned long long) (b[1] ? dfd : 0));
    cudaFree(df); cudaFree(dd); cudaFree(bad); cudaFree(ff); cudaFree(fd);
  }
}
