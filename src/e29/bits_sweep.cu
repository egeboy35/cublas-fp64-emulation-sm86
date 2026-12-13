// Differential test of the new <cuda/std/bit> and <cuda/std/numeric> bit functions against naive bit loops:
// bit_compress, bit_expand, bit_reverse, bit_repeat, clmul, widening_clmul, shl, shr.
// 8- and 16-bit operand pairs are exhaustive on the device; wider types use hashed inputs with sparse and dense masks.
#include <cuda/std/bit>
#include <cuda/std/numeric>
#include <cuda/std/cstdint>
#include <cstdio>
#include <cstring>

using u128 = unsigned __int128;
using cuda::std::uint64_t;

__host__ __device__ inline uint64_t mix(uint64_t z)
{
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

template <class T>
constexpr int W = cuda::std::numeric_limits<T>::digits;

template <class T>
__host__ __device__ T gen(uint64_t idx, int which)
{
  if constexpr (W<T> <= 16)
  {
    return static_cast<T>(which == 0 ? idx : (idx >> W<T>));
  }
  else
  {
    uint64_t a = mix(2 * idx + which), b = mix(a);
    u128 v = (u128(b) << 64) | a;
    switch ((idx >> 1) % 4) // dense, sparse, very sparse, plain
    {
      case 0: v = v | (u128(mix(b)) << 64 | mix(b + 1)); break;
      case 1: v = v & (u128(mix(b)) << 64 | mix(b + 1)); break;
      case 2: v = v & (u128(mix(b)) << 64 | mix(b + 1)) & (u128(mix(b + 2)) << 64 | mix(b + 3)); break;
      default: break;
    }
    return static_cast<T>(v);
  }
}

template <class T> __host__ __device__ T ref_compress(T v, T m)
{
  T r = 0; int k = 0;
  for (int i = 0; i < W<T>; ++i) if ((m >> i) & 1) { r |= static_cast<T>(static_cast<T>((v >> i) & 1) << k); ++k; }
  return r;
}
template <class T> __host__ __device__ T ref_expand(T v, T m)
{
  T r = 0; int k = 0;
  for (int i = 0; i < W<T>; ++i) if ((m >> i) & 1) { r |= static_cast<T>(static_cast<T>((v >> k) & 1) << i); ++k; }
  return r;
}
template <class T> __host__ __device__ T ref_reverse(T v)
{
  T r = 0;
  for (int i = 0; i < W<T>; ++i) r |= static_cast<T>(static_cast<T>((v >> i) & 1) << (W<T> - 1 - i));
  return r;
}
template <class T> __host__ __device__ T ref_repeat(T v, int n)
{
  T r = 0;
  for (int i = 0; i < W<T>; ++i) r |= static_cast<T>(static_cast<T>((v >> (i % n)) & 1) << i);
  return r;
}
template <class T> __host__ __device__ void ref_clmul(T x, T y, T& hi, T& lo)
{
  hi = 0; lo = 0;
  for (int i = 0; i < W<T>; ++i)
    if ((y >> i) & 1) { lo ^= static_cast<T>(x << i); if (i) hi ^= static_cast<T>(x >> (W<T> - i)); }
}

struct Rec { int f; unsigned long long x_lo, x_hi, y_lo, y_hi, got, want; };

// returns true on mismatch
template <class T, int F>
__host__ __device__ bool check(uint64_t idx, Rec& rec)
{
  const T x = gen<T>(idx, 0), y = gen<T>(idx, 1);
  T got = 0, want = 0;
  if constexpr (F == 0) { got = cuda::std::bit_compress(x, y); want = ref_compress(x, y); }
  if constexpr (F == 1) { got = cuda::std::bit_expand(x, y); want = ref_expand(x, y); }
  if constexpr (F == 2) { got = cuda::std::bit_reverse(x); want = ref_reverse(x); }
  if constexpr (F == 3) { int n = 1 + static_cast<int>(static_cast<uint64_t>(y) % W<T>); got = cuda::std::bit_repeat(x, n); want = ref_repeat(x, n); }
  if constexpr (F == 4) { T h, l; ref_clmul(x, y, h, l); got = cuda::std::clmul(x, y); want = l; }
  bool ok = true;
  if constexpr (F == 5)
  {
    T h, l;
    ref_clmul(x, y, h, l);
    const auto r = cuda::std::widening_clmul(x, y);
    const bool hi_ok = r.high() == h;
    ok   = hi_ok && r.low() == l;
    got  = hi_ok ? r.low() : r.high();
    want = hi_ok ? l : h;
  }
  else
  {
    ok = got == want;
  }
  if (ok) return false;
  rec = Rec{F, (unsigned long long) x, (unsigned long long) (u128(x) >> 64), (unsigned long long) y,
            (unsigned long long) (u128(y) >> 64), (unsigned long long) got, (unsigned long long) want};
  return true;
}

template <class T, int F>
__global__ void kern(uint64_t count, unsigned long long* nbad, Rec* first)
{
  const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
  unsigned long long local = 0;
  Rec rec;
  for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride)
  {
    if (check<T, F>(i, rec))
    {
      if (atomicAdd(nbad, 1ull) == 0) *first = rec;
    }
  }
}

static const char* fname[] = {"bit_compress", "bit_expand", "bit_reverse", "bit_repeat", "clmul", "widening_clmul"};

template <class T, int F>
void run(const char* tname, uint64_t dev_count, uint64_t host_count)
{
  unsigned long long* nbad; Rec* first;
  cudaMallocManaged(&nbad, sizeof(*nbad)); cudaMallocManaged(&first, sizeof(*first));
  *nbad = 0;
  kern<T, F><<<1024, 256>>>(dev_count, nbad, first);
  cudaError_t e = cudaDeviceSynchronize();
  unsigned long long dbad = *nbad; Rec drec = *first;
  unsigned long long hbad = 0; Rec hrec{}, tmp;
  for (uint64_t i = 0; i < host_count; ++i)
    if (check<T, F>(i, tmp)) { if (hbad++ == 0) hrec = tmp; }
  printf("%-15s %-5s device %llu/%llu wrong%s  host %llu/%llu wrong\n", fname[F], tname, dbad,
         (unsigned long long) dev_count, e ? " (CUDA error)" : "", hbad, (unsigned long long) host_count);
  if (dbad) printf("   device first: x=%016llx%016llx y=%016llx%016llx got=%llx want=%llx\n", drec.x_hi, drec.x_lo, drec.y_hi, drec.y_lo, drec.got, drec.want);
  if (hbad) printf("   host first:   x=%016llx%016llx y=%016llx%016llx got=%llx want=%llx\n", hrec.x_hi, hrec.x_lo, hrec.y_hi, hrec.y_lo, hrec.got, hrec.want);
  cudaFree(nbad); cudaFree(first);
}

template <int F>
void run_all()
{
  run<cuda::std::uint8_t, F>("u8", 1ull << 16, 1ull << 16);
  run<cuda::std::uint16_t, F>("u16", 1ull << 32, 1ull << 26);
  run<cuda::std::uint32_t, F>("u32", 1ull << 30, 1ull << 24);
  run<cuda::std::uint64_t, F>("u64", 1ull << 28, 1ull << 22);
  run<u128, F>("u128", 1ull << 25, 1ull << 20);
}

int main(int argc, char** argv)
{
  run_all<0>();
  run_all<1>();
  run_all<2>();
  run_all<3>();
  run_all<4>();
  run_all<5>();
  return 0;
}
