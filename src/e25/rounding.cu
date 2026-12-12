// E25: cuda::ceil_div, cuda::round_up, cuda::round_down for every pair of 8/16-bit types (all valid a and b) and
// a few wider pairs (sampled b), on the device. Valid: a >= 0, b > 0, round_up result fits in the common type.
#include <cuda/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct Res
{
  unsigned long long bad[3];
  unsigned long long a[3], b[3], got[3], want[3];
};

// R: unsigned reference type wide enough for a, b and the results
template <class A, class B, class R>
__global__ void k(R amax, R b0, R bstep, R bmax, Res* r)
{
  using C       = cuda::std::common_type_t<A, B>;
  const R cmax  = (R) cuda::std::numeric_limits<C>::max();
  const R b     = b0 + (R) blockIdx.x * bstep;
  if (b < b0 || b > bmax)
  {
    return;
  }
  for (R a = threadIdx.x; a <= amax; a += blockDim.x)
  {
    const R cd      = a == 0 ? 0 : (a - 1) / b + 1;
    const bool ruok = cd <= cmax / b; // round_up precondition
    const R want[3] = {cd, cd * b, a / b * b};
    const R got[3]  = {(R) cuda::ceil_div(A(a), B(b)), ruok ? (R) cuda::round_up(A(a), B(b)) : want[1],
                       (R) cuda::round_down(A(a), B(b))};
    for (int f = 0; f < 3; ++f)
    {
      if (got[f] != want[f] && atomicAdd(&r->bad[f], 1ULL) == 0)
      {
        r->a[f] = a, r->b[f] = b, r->got[f] = got[f], r->want[f] = want[f];
      }
    }
  }
}

static int failures = 0;

template <class A, class B, class R = unsigned>
void run(const char* an, const char* bn, R bstep = 1)
{
  const R amax = (R) cuda::std::numeric_limits<A>::max();
  const R bmax = (R) cuda::std::numeric_limits<B>::max();
  Res* r;
  cudaMallocManaged(&r, sizeof(Res));
  *r = Res{};
  for (R b0 = 1;; b0 += 512 * bstep)
  {
    k<A, B, R><<<512, 256>>>(amax, b0, bstep, bmax, r);
    if (bmax < 512 * bstep || b0 > bmax - 512 * bstep)
    {
      break;
    }
  }
  if (cudaDeviceSynchronize() != cudaSuccess)
  {
    printf("CUDA error %s\n", cudaGetErrorString(cudaGetLastError()));
    exit(1);
  }
  const char* fn[3] = {"ceil_div", "round_up", "round_down"};
  for (int f = 0; f < 3; ++f)
  {
    if (r->bad[f])
    {
      ++failures;
      printf("FAIL %-10s(%s a, %s b): %llu wrong, first a=%llu b=%llu -> %llu, expected %llu\n", fn[f], an, bn,
             r->bad[f], r->a[f], r->b[f], r->got[f], r->want[f]);
    }
  }
  cudaFree(r);
}

#define PAIRS(A, AN)          \
  run<A, int8_t>(AN, "int8"); \
  run<A, uint8_t>(AN, "uint8"); \
  run<A, int16_t>(AN, "int16"); \
  run<A, uint16_t>(AN, "uint16");

int main()
{
  PAIRS(int8_t, "int8")
  PAIRS(uint8_t, "uint8")
  PAIRS(int16_t, "int16")
  PAIRS(uint16_t, "uint16")
  run<uint8_t, unsigned, unsigned long long>("uint8", "uint32", 65521);
  run<int16_t, unsigned, unsigned long long>("int16", "uint32", 65521);
  run<uint16_t, int, unsigned long long>("uint16", "int32", 32749);
  run<int8_t, unsigned long long, unsigned long long>("int8", "uint64", 1ull << 40);
  run<uint16_t, long long, unsigned long long>("uint16", "int64", 1ull << 40);
  printf("# 21 type pairs x 3 functions, failing: %d\n", failures);
  return failures != 0;
}
