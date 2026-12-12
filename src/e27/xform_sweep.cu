// Alignment / size / out-of-bounds sweep of cub::DeviceTransform (Transform, multi-input, multi-output, TransformIf,
// Fill, Generate) and thrust::copy / thrust::transform on sm_86. The output buffer is filled with 0xA5 guard bytes;
// every byte outside [off, off + n) must stay 0xA5, every byte inside must match the expected value.
#include <cub/device/device_transform.cuh>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>
#include <cuda/std/tuple>
#include <cstdio>
#include <cstdint>
#include <vector>

struct B3 { uint8_t a[3]; };
struct B6 { uint16_t a[3]; };
struct B12 { uint32_t a[3]; };
struct alignas(16) B16 { uint32_t a[4]; };

__host__ __device__ inline uint8_t h8(uint64_t x)
{
  x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 29;
  return (uint8_t) (x >> 17);
}
template <class T> __host__ __device__ T pat(uint64_t j, int salt)
{
  T t; unsigned char* p = reinterpret_cast<unsigned char*>(&t);
  for (int k = 0; k < (int) sizeof(T); ++k) p[k] = h8(j * 131 + k * 7 + salt * 100003ull);
  return t;
}
template <class T> __host__ __device__ T inc(T x)
{
  unsigned char* p = reinterpret_cast<unsigned char*>(&x);
  for (int k = 0; k < (int) sizeof(T); ++k) p[k] = (unsigned char) (p[k] + 1);
  return x;
}
template <class T> __host__ __device__ T add(T x, T y)
{
  unsigned char* p = reinterpret_cast<unsigned char*>(&x); const unsigned char* q = reinterpret_cast<const unsigned char*>(&y);
  for (int k = 0; k < (int) sizeof(T); ++k) p[k] = (unsigned char) (p[k] + q[k]);
  return x;
}
template <class T> __host__ __device__ bool pred(T x) { return reinterpret_cast<const unsigned char*>(&x)[0] & 1; }

struct IncOp { template <class T> __host__ __device__ T operator()(T x) const { return inc(x); } };
struct AddOp { template <class T> __host__ __device__ T operator()(T x, T y) const { return add(x, y); } };
struct TwoOp { template <class T> __host__ __device__ cuda::std::tuple<T, T> operator()(T x) const { return {inc(x), add(x, x)}; } };
struct PredOp { template <class T> __host__ __device__ bool operator()(T x) const { return pred(x); } };
template <class T> struct Gen { T v; __host__ __device__ T operator()() const { return v; } };

template <class T> __global__ void fill_pat(T* p, size_t n, int salt)
{
  for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) p[i] = pat<T>(i, salt);
}

// what: 0 = in, 1 = inc(in), 2 = add(in, in2), 3 = add(in, in), 4 = pred ? inc(in) : guard, 5 = constant
template <class T>
__global__ void verify(int what, const unsigned char* out, size_t cap_bytes, size_t off, size_t n, const T* in,
                       const T* in2, T cst, unsigned long long* bad, unsigned long long* first)
{
  for (size_t b = blockIdx.x * (size_t) blockDim.x + threadIdx.x; b < cap_bytes; b += (size_t) gridDim.x * blockDim.x)
  {
    const size_t e = b / sizeof(T);
    unsigned char want = 0xA5;
    if (e >= off && e < off + n)
    {
      const size_t i = e - off; const int k = (int) (b % sizeof(T));
      T v;
      switch (what)
      {
        case 0: v = in[i]; break;
        case 1: v = inc(in[i]); break;
        case 2: v = add(in[i], in2[i]); break;
        case 3: v = add(in[i], in[i]); break;
        case 4: if (!pred(in[i])) goto check; v = inc(in[i]); break;
        default: v = cst; break;
      }
      want = reinterpret_cast<const unsigned char*>(&v)[k];
    }
  check:
    if (out[b] != want)
    {
      if (atomicAdd(bad, 1ull) == 0) *first = b;
    }
  }
}

struct Ctx { unsigned long long* cnt; unsigned long long* first; };

template <class T> struct Bufs
{
  size_t cap; T *in, *in2, *o1, *o2;
};

const char* mode_names[] = {"cub Transform 1-in", "cub Transform 2-in", "cub Transform 2-out", "cub TransformIf",
                            "cub Fill", "cub Generate", "thrust::copy", "thrust::transform"};

template <class T>
bool run_one(int mode, Bufs<T>& B, size_t n, size_t io, size_t oo, size_t io2, Ctx c, const char* tname)
{
  const size_t cap_bytes = B.cap * sizeof(T);
  cudaMemsetAsync(B.o1, 0xA5, cap_bytes); cudaMemsetAsync(B.o2, 0xA5, cap_bytes);
  const T* in = B.in + io; const T* in2 = B.in2 + io2; T* o1 = B.o1 + oo; T* o2 = B.o2 + oo;
  const T cst = pat<T>(12345, 9);
  cudaError_t err = cudaSuccess;
  switch (mode)
  {
    case 0: err = cub::DeviceTransform::Transform(cuda::std::tuple{in}, o1, n, IncOp{}); break;
    case 1: err = cub::DeviceTransform::Transform(cuda::std::tuple{in, in2}, o1, n, AddOp{}); break;
    case 2: err = cub::DeviceTransform::Transform(cuda::std::tuple{in}, cuda::std::tuple{o1, o2}, n, TwoOp{}); break;
    case 3: err = cub::DeviceTransform::TransformIf(cuda::std::tuple{in}, o1, n, PredOp{}, IncOp{}); break;
    case 4: err = cub::DeviceTransform::Fill(o1, n, cst); break;
    case 5: err = cub::DeviceTransform::Generate(o1, n, Gen<T>{cst}); break;
    case 6: thrust::copy(thrust::device, in, in + n, o1); break;
    default: thrust::transform(thrust::device, in, in + n, o1, IncOp{}); break;
  }
  if (err == cudaSuccess) err = cudaGetLastError();
  cudaMemset(c.cnt, 0, sizeof(unsigned long long));
  const int what1[] = {1, 2, 1, 4, 5, 5, 0, 1};
  verify<T><<<256, 256>>>(what1[mode], (const unsigned char*) B.o1, cap_bytes, oo, n, in, in2, cst, c.cnt, c.first);
  if (mode == 2) verify<T><<<256, 256>>>(3, (const unsigned char*) B.o2, cap_bytes, oo, n, in, in2, cst, c.cnt, c.first);
  unsigned long long bad = 0, first = 0;
  cudaMemcpy(&bad, c.cnt, sizeof bad, cudaMemcpyDeviceToHost);
  cudaMemcpy(&first, c.first, sizeof first, cudaMemcpyDeviceToHost);
  if (err != cudaSuccess || bad)
  {
    const long long fe = (long long) (first / sizeof(T));
    printf("FAIL %-4s %-20s n=%zu in_off=%zu out_off=%zu in2_off=%zu err=%s bad_bytes=%llu first_bad_elem=%lld (%s)\n", tname,
           mode_names[mode], n, io, oo, io2, cudaGetErrorString(err), bad, fe - (long long) oo,
           (fe < (long long) oo || fe >= (long long) (oo + n)) ? "OUT OF BOUNDS" : "wrong value");
    return false;
  }
  return true;
}

template <class T> void run_type(const char* tname, Ctx c, bool big)
{
  const size_t small[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511,
                          512, 513, 1023, 1024, 1025, 2047, 2049, 4095, 4096, 4097, 8191, 8193, 16385, 32769, 65537};
  const size_t large[] = {1000003, 16777259};
  const size_t maxn = big ? 16777259 : 65537;
  Bufs<T> B; B.cap = maxn + 64;
  cudaMalloc(&B.in, B.cap * sizeof(T)); cudaMalloc(&B.in2, B.cap * sizeof(T));
  cudaMalloc(&B.o1, B.cap * sizeof(T)); cudaMalloc(&B.o2, B.cap * sizeof(T));
  fill_pat<T><<<1024, 256>>>(B.in, B.cap, 1); fill_pat<T><<<1024, 256>>>(B.in2, B.cap, 2);
  for (int mode = 0; mode < 8; ++mode)
  {
    long runs = 0, fails = 0;
    for (size_t n : small)
      for (size_t io = 0; io < 16; ++io)
        for (size_t oo = 0; oo < 16; ++oo)
        {
          ++runs;
          if (!run_one<T>(mode, B, n, io, oo, (io * 7 + 3) % 16, c, tname) && ++fails > 6) goto done;
        }
    if (big)
    {
      const size_t offs[][2] = {{0, 0}, {1, 3}, {7, 0}, {0, 13}, {15, 15}};
      for (size_t n : large)
        for (auto& o : offs)
        {
          ++runs;
          if (!run_one<T>(mode, B, n, o[0], o[1], (o[0] * 7 + 3) % 16, c, tname) && ++fails > 6) goto done;
        }
    }
  done:
    printf("%-4s %-20s runs=%ld fails=%ld\n", tname, mode_names[mode], runs, fails);
    fflush(stdout);
  }
  cudaFree(B.in); cudaFree(B.in2); cudaFree(B.o1); cudaFree(B.o2);
}

int main()
{
  Ctx c;
  cudaMalloc(&c.cnt, sizeof(unsigned long long)); cudaMalloc(&c.first, sizeof(unsigned long long));
  run_type<uint8_t>("u8", c, true);
  run_type<uint16_t>("u16", c, false);
  run_type<uint32_t>("u32", c, false);
  run_type<uint64_t>("u64", c, false);
  run_type<B3>("B3", c, false);
  run_type<B6>("B6", c, false);
  run_type<B12>("B12", c, true);
  run_type<B16>("B16", c, false);
}
