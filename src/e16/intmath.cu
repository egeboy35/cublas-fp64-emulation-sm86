// E16: integer utilities in libcu++ (CCCL 3.5): fast_mod_div, ilog2/ilog10/ceil_*, bit_compress/expand/repeat/reverse,
// shl/shr, isclose (integer), ipow, isqrt, mul_hi. Host and device are both checked against independent references.
#include <cuda/bit>
#include <cuda/cmath>
#include <cuda/numeric>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using u128 = unsigned __int128;
using i128 = __int128;
using ull  = unsigned long long;
template <class T>
using lim = cuda::std::numeric_limits<T>;

#define CK(x)                                                                         \
  do                                                                                  \
  {                                                                                   \
    cudaError_t e_ = (x);                                                             \
    if (e_ != cudaSuccess)                                                            \
    {                                                                                 \
      printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__);         \
      exit(1);                                                                        \
    }                                                                                 \
  } while (0)

struct Fail
{
  ull count;
  long long a, b, got, exp;
};

__host__ __device__ inline void rec(Fail* f, long long a, long long b, long long got, long long exp)
{
#ifdef __CUDA_ARCH__
  ull old = atomicAdd(&f->count, 1ULL);
#else
  ull old = f->count++;
#endif
  if (old == 0)
  {
    f->a = a; f->b = b; f->got = got; f->exp = exp;
  }
}

static Fail* g_df; // managed, used by kernels
static int g_fail_lines = 0;
static void reset(Fail* f) { *f = Fail{}; }
static void report(const char* what, const char* where, const Fail* f, ull checked)
{
  if (f->count)
  {
    ++g_fail_lines;
    printf("FAIL %-6s %-52s %llu of %llu wrong; first a=%lld b=%lld got=%lld expected=%lld\n", where, what, f->count,
           checked, f->a, f->b, f->got, f->exp);
  }
  else
  {
    printf("ok   %-6s %-52s %llu checked\n", where, what, checked);
  }
  fflush(stdout);
}

__host__ __device__ inline ull splitmix(ull& s)
{
  ull z = (s += 0x9E3779B97F4A7C15ULL);
  z     = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z     = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
// random value in [lo, maxv] with a random bit width and extra weight on edges
__host__ __device__ inline ull rand_in(ull& s, ull lo, ull maxv)
{
  ull r    = splitmix(s);
  int w    = (int) (splitmix(s) % 64) + 1;
  ull v    = (w >= 64) ? r : (r & ((1ULL << w) - 1));
  int mode = (int) (splitmix(s) % 8);
  if (mode == 0)
  {
    v = maxv - (r % 4);
  }
  else if (mode == 1)
  {
    int k = (int) (r % 64);
    v     = (1ULL << k) + ((r >> 8) % 3) - 1;
  }
  if (v > maxv || v < lo)
  {
    v = lo + (maxv - lo == ~0ULL ? v : v % (maxv - lo + 1));
  }
  return v;
}

// ===================================================================== A. fast_mod_div
// every dividend of Lhs (0..max) against one divisor d
template <class Tp, class Lhs>
__host__ __device__ void fmd_one_divisor(long long d, Fail* f)
{
  cuda::fast_mod_div<Tp> fd(static_cast<Tp>(d));
  const long long xmax = (long long) lim<Lhs>::max();
  for (long long x = 0; x <= xmax; ++x)
  {
    const Lhs xl      = static_cast<Lhs>(x);
    const long long q = (long long) (xl / fd);
    const long long r = (long long) (xl % fd);
    if (q != x / d || r != x % d)
    {
      rec(f, x, d, q, x / d);
    }
  }
}
template <class Tp, class Lhs>
__global__ void k_fmd_divrange(long long dlo, long long dhi, Fail* f)
{
  long long d = dlo + (long long) blockIdx.x * blockDim.x + threadIdx.x;
  if (d <= dhi)
  {
    fmd_one_divisor<Tp, Lhs>(d, f);
  }
}
// all divisors in [1, dhi] x all dividends of Lhs; host does a subset of divisors
template <class Tp, class Lhs>
void run_fmd_divrange(const char* name, long long dhi)
{
  const ull xcount = (ull) lim<Lhs>::max() + 1;
  reset(g_df);
  k_fmd_divrange<Tp, Lhs><<<(unsigned) ((dhi + 127) / 128), 128>>>(1, dhi, g_df);
  CK(cudaDeviceSynchronize());
  report(name, "device", g_df, (ull) dhi * xcount);
  Fail hf{};
  ull n = 0;
  for (long long d = 1; d <= dhi; ++d)
  {
    const bool small = (ull) dhi * xcount <= (1ULL << 26);
    if (!small && !(d <= 300 || d > dhi - 100 || (d & (d - 1)) == 0 || ((d + 1) & d) == 0))
    {
      continue;
    }
    fmd_one_divisor<Tp, Lhs>(d, &hf);
    n += xcount;
  }
  report(name, "host", &hf, n);
}

// all dividends 0..max(Lhs) for one divisor, spread over the grid (32-bit types)
template <class Tp, class Lhs>
__global__ void k_fmd_all_x(Tp d, Fail* f)
{
  using R = cuda::std::conditional_t<(sizeof(Tp) <= 4), unsigned, ull>;
  cuda::fast_mod_div<Tp> fd(d);
  const ull xmax = (ull) lim<Lhs>::max();
  const R dd     = (R) d;
  for (ull x = (ull) blockIdx.x * blockDim.x + threadIdx.x; x <= xmax; x += (ull) gridDim.x * blockDim.x)
  {
    const Lhs xl = (Lhs) x;
    const R q    = (R) (xl / fd);
    const R r    = (R) (xl % fd);
    if (q != (R) x / dd || r != (R) x % dd)
    {
      rec(f, (long long) x, (long long) dd, (long long) q, (long long) ((R) x / dd));
    }
  }
}
template <class Tp, class Lhs>
void run_fmd_all_x(const char* name)
{
  ull divs[160];
  int nd = 0;
  for (ull d = 1; d <= 24; ++d)
  {
    divs[nd++] = d;
  }
  for (int k = 5; k < (int) lim<Tp>::digits; ++k)
  {
    divs[nd++] = (1ULL << k) - 1;
    divs[nd++] = (1ULL << k) + 1;
  }
  const ull extra[] = {641, 6700417, 1000000007ULL, 2147483647ULL, 4294967295ULL, 3221225473ULL, 2863311531ULL,
                       65537ULL * 3, 123456789ULL, 999999999ULL};
  for (ull e : extra)
  {
    if (e <= (ull) lim<Tp>::max())
    {
      divs[nd++] = e;
    }
  }
  reset(g_df);
  for (int i = 0; i < nd; ++i)
  {
    k_fmd_all_x<Tp, Lhs><<<46 * 16, 256>>>((Tp) divs[i], g_df);
  }
  CK(cudaDeviceSynchronize());
  report(name, "device", g_df, (ull) nd * ((ull) lim<Lhs>::max() + 1));
}

// random (divisor, dividend) pairs for any width
template <class Tp, class Lhs>
__host__ __device__ void fmd_random_one(ull seed, Fail* f)
{
  ull s        = seed;
  const Tp d   = (Tp) rand_in(s, 1, (ull) lim<Tp>::max());
  cuda::fast_mod_div<Tp> fd(d);
  for (int i = 0; i < 64; ++i)
  {
    const ull x = rand_in(s, 0, (ull) lim<Lhs>::max());
    const Lhs xl = (Lhs) x;
    const ull q  = (ull) (xl / fd);
    const ull r  = (ull) (xl % fd);
    if (q != x / (ull) d || r != x % (ull) d)
    {
      rec(f, (long long) x, (long long) d, (long long) q, (long long) (x / (ull) d));
    }
  }
}
template <class Tp, class Lhs>
__global__ void k_fmd_random(ull seed0, Fail* f)
{
  fmd_random_one<Tp, Lhs>(seed0 * 0x100000000ULL + blockIdx.x * blockDim.x + threadIdx.x, f);
}
template <class Tp, class Lhs>
void run_fmd_random(const char* name)
{
  reset(g_df);
  k_fmd_random<Tp, Lhs><<<4096, 256>>>(7, g_df);
  CK(cudaDeviceSynchronize());
  report(name, "device", g_df, 4096ULL * 256 * 64);
  Fail hf{};
  for (ull i = 0; i < 16384; ++i)
  {
    fmd_random_one<Tp, Lhs>(0xABCDEF00000ULL + i, &hf);
  }
  report(name, "host", &hf, 16384ULL * 64);
}

// ===================================================================== B. ilog2 / ceil_ilog2 / ilog10 / ceil_ilog10
__host__ __device__ inline int ref_ilog2(u128 x) { int k = 0; while (x >>= 1) { ++k; } return k; }
__host__ __device__ inline int ref_ceil_ilog2(u128 x)
{
  int k = 0; u128 p = 1;
  while (p < x) { if (k == 127) { return 128; } p <<= 1; ++k; }
  return k;
}
__host__ __device__ inline int ref_ilog10_u64(ull x) { int k = 0; while (x >= 10) { x /= 10; ++k; } return k; }
__host__ __device__ inline int ref_ceil_ilog10_u64(ull x)
{
  int k = 0; ull p = 1;
  while (p < x) { if (p > ~0ULL / 10) { return k + 1; } p *= 10; ++k; }
  return k;
}
inline int ref_ilog10(u128 x) { int k = 0; while (x >= 10) { x /= 10; ++k; } return k; }
inline int ref_ceil_ilog10(u128 x)
{
  int k = 0; u128 p = 1; const u128 mx = ~(u128) 0;
  while (p < x) { if (p > mx / 10) { return k + 1; } p *= 10; ++k; }
  return k;
}

template <class T>
__global__ void k_ilog_all32(Fail* f2, Fail* fc2, Fail* f10, Fail* fc10)
{
  const ull xmax = (ull) lim<T>::max();
  for (ull x = 1 + (ull) blockIdx.x * blockDim.x + threadIdx.x; x <= xmax; x += (ull) gridDim.x * blockDim.x)
  {
    const T t = (T) x;
    const int a = cuda::ilog2(t), b = cuda::ceil_ilog2(t), c = cuda::ilog10(t), d = cuda::ceil_ilog10(t);
    const int ra = 31 - __clzll(x) + 32 * 0, rb = (x == 1) ? 0 : 64 - __clzll(x - 1);
    const int rc = ref_ilog10_u64(x), rd = ref_ceil_ilog10_u64(x);
    if (a != 63 - __clzll(x)) { rec(f2, (long long) x, 0, a, 63 - __clzll(x)); }
    (void) ra;
    if (b != rb) { rec(fc2, (long long) x, 0, b, rb); }
    if (c != rc) { rec(f10, (long long) x, 0, c, rc); }
    if (d != rd) { rec(fc10, (long long) x, 0, d, rd); }
  }
}

// boundary values for every width: 10^k-1..10^k+1, 2^k-1..2^k+1, max
template <class T>
__host__ __device__ int ilog_boundary_values(T* out)
{
  int n = 0;
  const u128 mx = (u128) lim<T>::max();
  for (u128 p = 1;; p *= 10)
  {
    for (int dlt = -1; dlt <= 1; ++dlt)
    {
      const u128 v = p + (u128) (i128) dlt;
      if (v >= 1 && v <= mx) { out[n++] = (T) v; }
    }
    if (p > mx / 10) { break; }
  }
  for (int k = 0; k < (int) lim<T>::digits; ++k)
  {
    const u128 p = (u128) 1 << k;
    for (int dlt = -1; dlt <= 1; ++dlt)
    {
      const u128 v = p + (u128) (i128) dlt;
      if (v >= 1 && v <= mx) { out[n++] = (T) v; }
    }
  }
  out[n++] = (T) mx;
  out[n++] = (T) (mx - 1);
  return n;
}
template <class T>
__global__ void k_ilog_boundary(T* vals, int n, int* res)
{
  for (int i = threadIdx.x; i < n; i += blockDim.x)
  {
    res[4 * i + 0] = cuda::ilog2(vals[i]);
    res[4 * i + 1] = cuda::ceil_ilog2(vals[i]);
    res[4 * i + 2] = cuda::ilog10(vals[i]);
    res[4 * i + 3] = cuda::ceil_ilog10(vals[i]);
  }
}
template <class T>
void run_ilog_boundary(const char* name)
{
  T* vals; int* res;
  CK(cudaMallocManaged(&vals, 1024 * sizeof(T)));
  CK(cudaMallocManaged(&res, 4096 * sizeof(int)));
  const int n = ilog_boundary_values<T>(vals);
  k_ilog_boundary<T><<<1, 256>>>(vals, n, res);
  CK(cudaDeviceSynchronize());
  Fail hf{}, df{};
  for (int i = 0; i < n; ++i)
  {
    const u128 x = (u128) vals[i];
    const int ref[4] = {ref_ilog2(x), ref_ceil_ilog2(x), ref_ilog10(x), ref_ceil_ilog10(x)};
    const int host[4] = {cuda::ilog2(vals[i]), cuda::ceil_ilog2(vals[i]), cuda::ilog10(vals[i]), cuda::ceil_ilog10(vals[i])};
    for (int j = 0; j < 4; ++j)
    {
      if (host[j] != ref[j]) { rec(&hf, (long long) x, j, host[j], ref[j]); }
      if (res[4 * i + j] != ref[j]) { rec(&df, (long long) x, j, res[4 * i + j], ref[j]); }
    }
  }
  report(name, "host", &hf, 4ULL * n);
  report(name, "device", &df, 4ULL * n);
  CK(cudaFree(vals)); CK(cudaFree(res));
}

// ===================================================================== C. bit_compress / bit_expand / bit_reverse / bit_repeat
template <class T>
__host__ __device__ T ref_compress(T v, T m)
{
  u128 r = 0; int j = 0;
  for (int i = 0; i < lim<T>::digits; ++i)
  {
    if (((u128) m >> i) & 1) { r |= (((u128) v >> i) & 1) << j; ++j; }
  }
  return (T) r;
}
template <class T>
__host__ __device__ T ref_expand(T v, T m)
{
  u128 r = 0; int j = 0;
  for (int i = 0; i < lim<T>::digits; ++i)
  {
    if (((u128) m >> i) & 1) { r |= (((u128) v >> j) & 1) << i; ++j; }
  }
  return (T) r;
}
template <class T>
__host__ __device__ T ref_reverse(T v)
{
  u128 r = 0; const int w = lim<T>::digits;
  for (int i = 0; i < w; ++i) { r |= (((u128) v >> i) & 1) << (w - 1 - i); }
  return (T) r;
}
template <class T>
__host__ __device__ T ref_repeat(T v, int n)
{
  u128 r = 0; const int w = lim<T>::digits;
  for (int i = 0; i < w; ++i) { r |= (((u128) v >> (i % n)) & 1) << i; }
  return (T) r;
}
template <class T>
__host__ __device__ void bits_check(T v, T m, Fail* fc, Fail* fe, Fail* fr)
{
  const T c = cuda::std::bit_compress(v, m), e = cuda::std::bit_expand(v, m), r = cuda::std::bit_reverse(v);
  const T rc = ref_compress(v, m), re = ref_expand(v, m), rr = ref_reverse(v);
  if (c != rc) { rec(fc, (long long) v, (long long) m, (long long) c, (long long) rc); }
  if (e != re) { rec(fe, (long long) v, (long long) m, (long long) e, (long long) re); }
  if (r != rr) { rec(fr, (long long) v, 0, (long long) r, (long long) rr); }
}
// exhaustive for 8 and 16 bits: index = (mask << w) | v
template <class T>
__global__ void k_bits_exhaustive(Fail* fc, Fail* fe, Fail* fr)
{
  constexpr int w = lim<T>::digits;
  const ull total = 1ULL << (2 * w);
  for (ull i = (ull) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (ull) gridDim.x * blockDim.x)
  {
    bits_check<T>((T) (i & ((1ULL << w) - 1)), (T) (i >> w), fc, fe, fr);
  }
}
template <class T>
__host__ __device__ void bits_random_one(ull seed, Fail* fc, Fail* fe, Fail* fr, Fail* fp)
{
  ull s = seed;
  for (int it = 0; it < 16; ++it)
  {
    u128 v = ((u128) splitmix(s) << 64) | splitmix(s);
    u128 m = ((u128) splitmix(s) << 64) | splitmix(s);
    const int mode = (int) (splitmix(s) % 4); // sparse, dense, runs, random masks
    if (mode == 0) { m &= ((u128) splitmix(s) << 64) | splitmix(s); }
    if (mode == 1) { m |= ((u128) splitmix(s) << 64) | splitmix(s); }
    if (mode == 2) { const int a = (int) (splitmix(s) % 128), b = (int) (splitmix(s) % 128); m = (a < b) ? (((u128) 1 << b) - ((u128) 1 << a)) : ~(u128) 0 >> a; }
    bits_check<T>((T) v, (T) m, fc, fe, fr);
    const int n = 1 + (int) (splitmix(s) % (lim<T>::digits + 4));
    const T got = cuda::std::bit_repeat((T) v, n);
    const T ref = (n >= lim<T>::digits) ? (T) v : ref_repeat((T) v, n);
    if (got != ref) { rec(fp, (long long) (T) v, n, (long long) got, (long long) ref); }
  }
}
template <class T>
__global__ void k_bits_random(Fail* fc, Fail* fe, Fail* fr, Fail* fp)
{
  bits_random_one<T>(0x1234000000ULL + blockIdx.x * blockDim.x + threadIdx.x, fc, fe, fr, fp);
}
static Fail *g_f1, *g_f2, *g_f3, *g_f4;
template <class T>
void run_bits(const char* name, bool exhaustive)
{
  char buf[128];
  reset(g_f1); reset(g_f2); reset(g_f3); reset(g_f4);
  if (exhaustive)
  {
    k_bits_exhaustive<T><<<46 * 32, 256>>>(g_f1, g_f2, g_f3);
    CK(cudaDeviceSynchronize());
    const ull n = 1ULL << (2 * lim<T>::digits);
    snprintf(buf, sizeof buf, "bit_compress %s exhaustive", name); report(buf, "device", g_f1, n);
    snprintf(buf, sizeof buf, "bit_expand %s exhaustive", name); report(buf, "device", g_f2, n);
  }
  reset(g_f1); reset(g_f2); reset(g_f3); reset(g_f4);
  k_bits_random<T><<<1024, 256>>>(g_f1, g_f2, g_f3, g_f4);
  CK(cudaDeviceSynchronize());
  const ull nr = 1024ULL * 256 * 16;
  snprintf(buf, sizeof buf, "bit_compress %s random", name); report(buf, "device", g_f1, nr);
  snprintf(buf, sizeof buf, "bit_expand %s random", name); report(buf, "device", g_f2, nr);
  snprintf(buf, sizeof buf, "bit_reverse %s random", name); report(buf, "device", g_f3, nr);
  snprintf(buf, sizeof buf, "bit_repeat %s random", name); report(buf, "device", g_f4, nr);
  Fail a{}, b{}, c{}, d{};
  for (ull i = 0; i < 65536; ++i) { bits_random_one<T>(0x77770000ULL + i, &a, &b, &c, &d); }
  snprintf(buf, sizeof buf, "bit_compress/expand/reverse/repeat %s random", name);
  Fail all{}; all.count = a.count + b.count + c.count + d.count;
  const Fail* first = a.count ? &a : b.count ? &b : c.count ? &c : &d;
  all.a = first->a; all.b = first->b; all.got = first->got; all.exp = first->exp;
  report(buf, "host", &all, 65536ULL * 16 * 4);
}

// ===================================================================== D. shl / shr (any shift count, negative reverses direction)
template <class T>
__host__ __device__ T ref_left(T v, i128 s)
{
  if (s >= lim<T>::digits + (lim<T>::is_signed ? 1 : 0)) { return T{0}; }
  return (T) ((u128) (cuda::std::make_unsigned_t<T>) v << (int) s);
}
template <class T>
__host__ __device__ T ref_right(T v, i128 s)
{
  const int w = lim<T>::digits + (lim<T>::is_signed ? 1 : 0);
  if (s >= w) { return (v < T{0}) ? (T) -1 : T{0}; }
  return (T) (v >> (int) s);
}
template <class T, class S>
__host__ __device__ void shift_check(T v, S s, Fail* fl, Fail* fr)
{
  const i128 ss = (i128) s;
  const T rl = (ss >= 0) ? ref_left(v, ss) : ref_right(v, -ss);
  const T rr = (ss >= 0) ? ref_right(v, ss) : ref_left(v, -ss);
  const T gl = cuda::std::shl(v, s);
  const T gr = cuda::std::shr(v, s);
  if (gl != rl) { rec(fl, (long long) v, (long long) s, (long long) gl, (long long) rl); }
  if (gr != rr) { rec(fr, (long long) v, (long long) s, (long long) gr, (long long) rr); }
}
template <class T, class S>
__host__ __device__ void shift_all(Fail* fl, Fail* fr, int tid, int nthreads)
{
  T vals[40]; int nv = 0;
  vals[nv++] = T{0}; vals[nv++] = T{1}; vals[nv++] = (T) -1; vals[nv++] = lim<T>::max(); vals[nv++] = lim<T>::min();
  vals[nv++] = (T) (lim<T>::max() / 3); vals[nv++] = (T) (lim<T>::min() / 3); vals[nv++] = (T) 0x5A;
  ull s0 = 99;
  while (nv < 40) { vals[nv++] = (T) (((u128) splitmix(s0) << 64) | splitmix(s0)); }
  S shifts[300]; int ns = 0;
  for (long long k = -140; k <= 140; ++k)
  {
    if ((i128) k >= (i128) lim<S>::min() && (i128) k <= (i128) lim<S>::max()) { shifts[ns++] = (S) k; }
  }
  shifts[ns++] = lim<S>::max(); shifts[ns++] = lim<S>::min();
  shifts[ns++] = (S) (lim<S>::max() - 1); shifts[ns++] = (S) (lim<S>::min() + 1);
  for (int i = tid; i < nv * ns; i += nthreads) { shift_check<T, S>(vals[i / ns], shifts[i % ns], fl, fr); }
}
template <class T, class S>
__global__ void k_shift(Fail* fl, Fail* fr) { shift_all<T, S>(fl, fr, threadIdx.x, blockDim.x); }
template <class T, class S>
void run_shift(const char* tname, const char* sname)
{
  char buf[128];
  reset(g_f1); reset(g_f2);
  k_shift<T, S><<<1, 256>>>(g_f1, g_f2);
  CK(cudaDeviceSynchronize());
  Fail hl{}, hr{};
  shift_all<T, S>(&hl, &hr, 0, 1);
  snprintf(buf, sizeof buf, "shl<%s, shift %s>", tname, sname); report(buf, "device", g_f1, 40 * 290); report(buf, "host", &hl, 40 * 290);
  snprintf(buf, sizeof buf, "shr<%s, shift %s>", tname, sname); report(buf, "device", g_f2, 40 * 290); report(buf, "host", &hr, 40 * 290);
}
template <class T>
void run_shift_all_s(const char* tname)
{
  run_shift<T, signed char>(tname, "int8");
  run_shift<T, short>(tname, "int16");
  run_shift<T, int>(tname, "int32");
  run_shift<T, unsigned>(tname, "uint32");
  run_shift<T, long long>(tname, "int64");
  run_shift<T, ull>(tname, "uint64");
}

// ===================================================================== E. isclose (integers), ipow, isqrt, mul_hi
template <class T>
__host__ __device__ bool ref_isclose_int(T a, T b, float rel, T abs_tol)
{
  const i128 A = (i128) a, B = (i128) b;
  const u128 diff  = (u128) (A > B ? A - B : B - A);
  const u128 absA  = (u128) (A < 0 ? -A : A), absB = (u128) (B < 0 ? -B : B);
  const u128 maxab = absA > absB ? absA : absB;
  u128 relv        = 0;
  if (rel > 0.0f)
  {
    int e = 0;
    const float fr  = frexpf(rel, &e);
    const u128 mant = (u128) ldexpf(fr, 24);
    const int shift = 24 - e; // rel = mant * 2^-shift exactly
    relv = (shift >= 128) ? 0 : (shift >= 0 ? (mant * maxab) >> shift : (mant * maxab) << -shift);
  }
  const u128 tol = (u128) abs_tol > relv ? (u128) abs_tol : relv;
  return diff <= tol;
}
template <class T>
__host__ __device__ void isclose_one(ull seed, Fail* f)
{
  ull s = seed;
  const float rels[] = {0.0f, 1.0f, 0.5f, 0.1f, 1e-3f, 1e-6f, 1e-9f, 1e-20f, 1e-40f, 0.3f, 0.99999994f, 0.75f, 0.0625f};
  for (int it = 0; it < 32; ++it)
  {
    const u128 mx = (u128) lim<T>::max(); // works for signed too (positive max)
    T a = (T) rand_in(s, 0, (ull) mx);
    T b;
    const int mode = (int) (splitmix(s) % 4);
    if (mode == 0) { b = (T) rand_in(s, 0, (ull) mx); }
    else { const ull d = splitmix(s) % (1ULL << (splitmix(s) % 20)); b = (T) ((u128) a - (u128) d); }
    if (lim<T>::is_signed && (splitmix(s) & 1)) { a = (T) (T{0} - a); }
    if (lim<T>::is_signed && (splitmix(s) & 1)) { b = (T) (T{0} - b); }
    if (lim<T>::is_signed && (splitmix(s) % 16 == 0)) { a = lim<T>::min(); }
    float rel = rels[splitmix(s) % 13];
    if (splitmix(s) % 4 == 0) { rel = (float) ((splitmix(s) >> 40) * 0x1p-24); }
    const T abs_tol = (splitmix(s) % 3 == 0) ? (T) rand_in(s, 0, 1000) : T{0};
    const bool got = cuda::isclose(a, b, rel, abs_tol);
    const bool ref = ref_isclose_int<T>(a, b, rel, abs_tol);
    if (got != ref) { rec(f, (long long) a, (long long) b, got, ref); }
  }
}
template <class T>
__global__ void k_isclose(Fail* f) { isclose_one<T>(0x5150000000ULL + blockIdx.x * blockDim.x + threadIdx.x, f); }
template <class T>
void run_isclose(const char* name)
{
  reset(g_df);
  k_isclose<T><<<1024, 256>>>(g_df);
  CK(cudaDeviceSynchronize());
  char buf[96]; snprintf(buf, sizeof buf, "isclose<%s>(a, b, rel, abs)", name);
  report(buf, "device", g_df, 1024ULL * 256 * 32);
  Fail hf{};
  for (ull i = 0; i < 65536; ++i) { isclose_one<T>(0x6160000000ULL + i, &hf); }
  report(buf, "host", &hf, 65536ULL * 32);
}

// ipow with wrap-around reference (unsigned modular arithmetic, two's complement cast for signed)
template <class T, class E>
__host__ __device__ T ref_ipow(T b, E e)
{
  using U = cuda::std::make_unsigned_t<T>;
  if (e == E{0}) { return T{1}; }
  if ((i128) e < 0) { return (b == T{1}) ? T{1} : T{0}; }
  U base = (U) b, r = 1;
  u128 ee = (u128) e;
  while (ee) { if (ee & 1) { r = (U) (r * base); } base = (U) (base * base); ee >>= 1; }
  return (T) r;
}
template <class T, class E>
__host__ __device__ void ipow_check(T b, E e, Fail* f)
{
  const T got = cuda::ipow(b, e);
  const T ref = ref_ipow(b, e);
  if (got != ref) { rec(f, (long long) b, (long long) e, (long long) got, (long long) ref); }
}
template <class T, class E>
__host__ __device__ void ipow_cases(Fail* f, int tid, int nth)
{
  const long long bases[] = {-9, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 8, 10, 16, 64, 255, 256, 1000};
  const ull exps[]       = {0, 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 1000,
                            (1ULL << 30) + 1, (1ULL << 31) - 1, (1ULL << 31), (1ULL << 31) + 1, (1ULL << 32) - 1,
                            (1ULL << 32), (1ULL << 32) + 1, (1ULL << 32) + 2, (1ULL << 33) + 1, (1ULL << 63) + 1};
  for (int i = tid; i < 19 * 30; i += nth)
  {
    const long long bb = bases[i / 30];
    const ull ee       = exps[i % 30];
    if (!lim<T>::is_signed && bb < 0) { continue; }
    if ((u128) (bb < 0 ? -bb : bb) > (u128) lim<T>::max()) { continue; }
    if ((u128) ee > (u128) lim<E>::max()) { continue; }
    if (bb == 0 && (i128) (E) ee < 0) { continue; }
    ipow_check<T, E>((T) bb, (E) ee, f);
  }
}
template <class T, class E>
__global__ void k_ipow(Fail* f) { ipow_cases<T, E>(f, threadIdx.x, blockDim.x); }
template <class T, class E>
void run_ipow(const char* tname, const char* ename)
{
  reset(g_df);
  k_ipow<T, E><<<1, 256>>>(g_df);
  CK(cudaDeviceSynchronize());
  Fail hf{};
  ipow_cases<T, E>(&hf, 0, 1);
  char buf[96]; snprintf(buf, sizeof buf, "ipow<%s base, %s exponent> (wrap-around reference)", tname, ename);
  report(buf, "device", g_df, 570); report(buf, "host", &hf, 570);
}

__global__ void k_isqrt32(Fail* f)
{
  for (ull x = (ull) blockIdx.x * blockDim.x + threadIdx.x; x <= 0xFFFFFFFFULL; x += (ull) gridDim.x * blockDim.x)
  {
    const unsigned r = cuda::isqrt((unsigned) x);
    if ((ull) r * r > x || ((ull) r + 1) * ((ull) r + 1) <= x) { rec(f, (long long) x, 0, r, -1); }
  }
}
template <class T>
__host__ __device__ void isqrt_mulhi_one(ull seed, Fail* fs, Fail* fm)
{
  ull s = seed;
  for (int it = 0; it < 16; ++it)
  {
    const T x = (T) (((u128) splitmix(s) << 64) | splitmix(s)) ;
    const T y = (T) (((u128) splitmix(s) << 64) | splitmix(s)) ;
    if (!(x < T{0}))
    {
      const T r  = cuda::isqrt(x);
      const u128 R = (u128) r, X = (u128) x;
      // r*r <= x < (r+1)^2, checked without overflow
      const bool ok = (R == 0 || R <= X / R) && ((R + 1) > X / (R + 1));
      if (!ok) { rec(fs, (long long) x, 0, (long long) r, -1); }
    }
    if constexpr (sizeof(T) <= 8)
    {
      const T got = cuda::mul_hi(x, y);
      const T ref = (T) (((i128) x * (i128) y) >> lim<T>::digits + (lim<T>::is_signed ? 1 : 0));
      const T refu = (T) (((u128) (cuda::std::make_unsigned_t<T>) x * (u128) (cuda::std::make_unsigned_t<T>) y) >> (8 * sizeof(T)));
      if (got != (lim<T>::is_signed ? ref : refu)) { rec(fm, (long long) x, (long long) y, (long long) got, (long long) (lim<T>::is_signed ? ref : refu)); }
    }
  }
}
template <class T>
__global__ void k_isqrt_mulhi(Fail* fs, Fail* fm) { isqrt_mulhi_one<T>(0x9990000000ULL + blockIdx.x * blockDim.x + threadIdx.x, fs, fm); }
template <class T>
void run_isqrt_mulhi(const char* name)
{
  char buf[96];
  reset(g_f1); reset(g_f2);
  k_isqrt_mulhi<T><<<1024, 256>>>(g_f1, g_f2);
  CK(cudaDeviceSynchronize());
  Fail hs{}, hm{};
  for (ull i = 0; i < 65536; ++i) { isqrt_mulhi_one<T>(0xAAA0000000ULL + i, &hs, &hm); }
  snprintf(buf, sizeof buf, "isqrt<%s> random", name); report(buf, "device", g_f1, 1024ULL * 256 * 16); report(buf, "host", &hs, 65536ULL * 16);
  if (sizeof(T) <= 8)
  {
    snprintf(buf, sizeof buf, "mul_hi<%s> random", name); report(buf, "device", g_f2, 1024ULL * 256 * 16); report(buf, "host", &hm, 65536ULL * 16);
  }
}

// ===================================================================== main
int main(int argc, char** argv)
{
  const char* only = argc > 1 ? argv[1] : "all";
  auto want = [&](const char* s) { return !strcmp(only, "all") || strstr(only, s) != nullptr; };
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s, CCCL %d\n", p.name, (int) CCCL_VERSION);
  CK(cudaMallocManaged(&g_df, sizeof(Fail)));
  CK(cudaMallocManaged(&g_f1, sizeof(Fail))); CK(cudaMallocManaged(&g_f2, sizeof(Fail)));
  CK(cudaMallocManaged(&g_f3, sizeof(Fail))); CK(cudaMallocManaged(&g_f4, sizeof(Fail)));

  if (want("fmd"))
  {
    printf("== A. fast_mod_div: same-type, all divisors x all dividends\n");
    run_fmd_divrange<unsigned char, unsigned char>("fast_mod_div<uint8>, dividend uint8", 255);
    run_fmd_divrange<signed char, signed char>("fast_mod_div<int8>, dividend int8", 127);
    run_fmd_divrange<unsigned short, unsigned short>("fast_mod_div<uint16>, dividend uint16", 65535);
    run_fmd_divrange<short, short>("fast_mod_div<int16>, dividend int16", 32767);
    printf("== A. fast_mod_div: dividend type narrower than divisor type\n");
    run_fmd_divrange<unsigned short, unsigned char>("fast_mod_div<uint16>, dividend uint8", 65535);
    run_fmd_divrange<short, signed char>("fast_mod_div<int16>, dividend int8", 32767);
    run_fmd_divrange<short, unsigned char>("fast_mod_div<int16>, dividend uint8", 32767);
    run_fmd_divrange<unsigned short, signed char>("fast_mod_div<uint16>, dividend int8", 65535);
    run_fmd_divrange<unsigned char, signed char>("fast_mod_div<uint8>, dividend int8", 255);
    run_fmd_divrange<unsigned, unsigned short>("fast_mod_div<uint32>, dividend uint16 (d<=65536)", 65536);
    run_fmd_divrange<int, short>("fast_mod_div<int32>, dividend int16 (d<=65536)", 65536);
    run_fmd_divrange<unsigned, unsigned char>("fast_mod_div<uint32>, dividend uint8 (d<=65536)", 65536);
    printf("== A. fast_mod_div: 32-bit, every dividend for %s\n", "~80 divisors");
    run_fmd_all_x<unsigned, unsigned>("fast_mod_div<uint32>, dividend uint32");
    run_fmd_all_x<int, int>("fast_mod_div<int32>, dividend int32");
    run_fmd_all_x<unsigned, int>("fast_mod_div<uint32>, dividend int32");
    printf("== A. fast_mod_div: random pairs\n");
    run_fmd_random<unsigned, unsigned>("fast_mod_div<uint32>, dividend uint32");
    run_fmd_random<ull, ull>("fast_mod_div<uint64>, dividend uint64");
    run_fmd_random<long long, long long>("fast_mod_div<int64>, dividend int64");
    run_fmd_random<ull, unsigned>("fast_mod_div<uint64>, dividend uint32");
    run_fmd_random<long long, int>("fast_mod_div<int64>, dividend int32");
    run_fmd_random<ull, long long>("fast_mod_div<uint64>, dividend int64");
    run_fmd_random<long long, unsigned>("fast_mod_div<int64>, dividend uint32");
  }
  if (want("ilog"))
  {
    printf("== B. ilog2 / ceil_ilog2 / ilog10 / ceil_ilog10\n");
    reset(g_f1); reset(g_f2); reset(g_f3); reset(g_f4);
    k_ilog_all32<unsigned><<<46 * 32, 256>>>(g_f1, g_f2, g_f3, g_f4);
    CK(cudaDeviceSynchronize());
    report("ilog2<uint32> all values", "device", g_f1, 0xFFFFFFFFULL);
    report("ceil_ilog2<uint32> all values", "device", g_f2, 0xFFFFFFFFULL);
    report("ilog10<uint32> all values", "device", g_f3, 0xFFFFFFFFULL);
    report("ceil_ilog10<uint32> all values", "device", g_f4, 0xFFFFFFFFULL);
    reset(g_f1); reset(g_f2); reset(g_f3); reset(g_f4);
    k_ilog_all32<int><<<46 * 32, 256>>>(g_f1, g_f2, g_f3, g_f4);
    CK(cudaDeviceSynchronize());
    Fail all{}; all.count = g_f1->count + g_f2->count + g_f3->count + g_f4->count;
    report("ilog2/ceil_ilog2/ilog10/ceil_ilog10<int32> all values", "device", &all, 4ULL * 0x7FFFFFFF);
    run_ilog_boundary<unsigned char>("ilog family <uint8> boundaries");
    run_ilog_boundary<short>("ilog family <int16> boundaries");
    run_ilog_boundary<unsigned short>("ilog family <uint16> boundaries");
    run_ilog_boundary<long long>("ilog family <int64> boundaries");
    run_ilog_boundary<ull>("ilog family <uint64> boundaries");
    run_ilog_boundary<i128>("ilog family <int128> boundaries");
    run_ilog_boundary<u128>("ilog family <uint128> boundaries");
  }
  if (want("bits"))
  {
    printf("== C. bit_compress / bit_expand / bit_reverse / bit_repeat\n");
    run_bits<unsigned char>("uint8", true);
    run_bits<unsigned short>("uint16", true);
    run_bits<unsigned>("uint32", false);
    run_bits<ull>("uint64", false);
    run_bits<u128>("uint128", false);
  }
  if (want("shift"))
  {
    printf("== D. shl / shr\n");
    run_shift_all_s<signed char>("int8");
    run_shift_all_s<unsigned char>("uint8");
    run_shift_all_s<short>("int16");
    run_shift_all_s<unsigned short>("uint16");
    run_shift_all_s<int>("int32");
    run_shift_all_s<unsigned>("uint32");
    run_shift_all_s<long long>("int64");
    run_shift_all_s<ull>("uint64");
    run_shift_all_s<i128>("int128");
    run_shift_all_s<u128>("uint128");
  }
  if (want("isclose"))
  {
    printf("== E. isclose (integers)\n");
    run_isclose<signed char>("int8"); run_isclose<unsigned char>("uint8");
    run_isclose<short>("int16"); run_isclose<unsigned short>("uint16");
    run_isclose<int>("int32"); run_isclose<unsigned>("uint32");
    run_isclose<long long>("int64"); run_isclose<ull>("uint64");
  }
  if (want("ipow"))
  {
    printf("== E. ipow\n");
    run_ipow<unsigned, unsigned>("uint32", "uint32"); run_ipow<unsigned, ull>("uint32", "uint64");
    run_ipow<int, int>("int32", "int32"); run_ipow<int, long long>("int32", "int64");
    run_ipow<ull, ull>("uint64", "uint64"); run_ipow<long long, ull>("int64", "uint64");
    run_ipow<unsigned char, unsigned>("uint8", "uint32"); run_ipow<short, int>("int16", "int32");
  }
  if (want("isqrt"))
  {
    printf("== E. isqrt / mul_hi\n");
    reset(g_df);
    k_isqrt32<<<46 * 32, 256>>>(g_df);
    CK(cudaDeviceSynchronize());
    report("isqrt<uint32> all values", "device", g_df, 1ULL << 32);
    run_isqrt_mulhi<signed char>("int8"); run_isqrt_mulhi<unsigned char>("uint8");
    run_isqrt_mulhi<short>("int16"); run_isqrt_mulhi<unsigned short>("uint16");
    run_isqrt_mulhi<int>("int32"); run_isqrt_mulhi<unsigned>("uint32");
    run_isqrt_mulhi<long long>("int64"); run_isqrt_mulhi<ull>("uint64");
    run_isqrt_mulhi<i128>("int128"); run_isqrt_mulhi<u128>("uint128");
  }
  printf("# failing lines: %d\n", g_fail_lines);
  return 0;
}
