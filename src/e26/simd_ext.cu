// E29: the cuda::simd extensions (saturating_add, abs_diff, add_min/add_max(_relu), min_relu/max_relu, dot,
// sum_abs_diff) for every integer type and vector widths 1, 2, 3, 4, 8, against the scalar definitions in their docs,
// on the device (where packed 8/16-bit lanes use VIADD/VABSDIFF/VIMNMX instructions) and on the host.
// Where the definition leaves the result open (signed overflow in a + b or in dot) the device must still agree with
// the host and with the 1-wide vector.
#include <cuda/simd>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cstdio>
#include <random>
#include <vector>

namespace stdx = cuda::std::simd;
enum { SAT, ABSD, ADDMIN, ADDMAX, ADDMINR, ADDMAXR, MINR2, MAXR2, MINR3, MAXR3, DOT, DOTI, SAD, NF };
static const char* fn[NF] = {"saturating_add", "abs_diff", "add_min", "add_max", "add_min_relu", "add_max_relu",
                             "min_relu(a,b)", "max_relu(a,b)", "min_relu(a,b,c)", "max_relu(a,b,c)", "dot",
                             "dot(init long long)", "sum_abs_diff"};

// lane results are stored as 64-bit patterns; dot and sum_abs_diff store one value per vector in lane 0
template <class T, int N>
__host__ __device__ void eval(int f, const T* a, const T* b, const T* c, unsigned long long* out)
{
  using V = stdx::vec<T, N>;
  const V va([&](auto i) { return a[i]; }), vb([&](auto i) { return b[i]; }), vc([&](auto i) { return c[i]; });
  if (f == DOT) { out[0] = (unsigned long long) cuda::simd::dot(va, vb); return; }
  if (f == DOTI) { out[0] = (unsigned long long) cuda::simd::dot(va, vb, 0ll); return; }
  if (f == SAD) { out[0] = (unsigned long long) cuda::simd::sum_abs_diff(va, vb); return; }
  if (f == ABSD) { const auto r = cuda::simd::abs_diff(va, vb); for (int i = 0; i < N; ++i) out[i] = (unsigned long long) r[i]; return; }
  V r = va;
  switch (f)
  {
    case SAT: r = cuda::simd::saturating_add(va, vb); break;
    case ADDMIN: r = cuda::simd::add_min(va, vb, vc); break;
    case ADDMAX: r = cuda::simd::add_max(va, vb, vc); break;
    default:
      if constexpr (cuda::std::is_signed_v<T>)
      {
        switch (f)
        {
          case ADDMINR: r = cuda::simd::add_min_relu(va, vb, vc); break;
          case ADDMAXR: r = cuda::simd::add_max_relu(va, vb, vc); break;
          case MINR2: r = cuda::simd::min_relu(va, vb); break;
          case MAXR2: r = cuda::simd::max_relu(va, vb); break;
          case MINR3: r = cuda::simd::min_relu(va, vb, vc); break;
          case MAXR3: r = cuda::simd::max_relu(va, vb, vc); break;
        }
      }
  }
  for (int i = 0; i < N; ++i) out[i] = (unsigned long long) (long long) r[i];
}

template <class T, int N>
__global__ void k(int f, const T* a, const T* b, const T* c, unsigned long long* out, int nvec)
{
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nvec; v += gridDim.x * blockDim.x)
    eval<T, N>(f, a + N * v, b + N * v, c + N * v, out + N * v);
}

using i128 = __int128;
// reference for lane i, or for the whole vector (dot/sad); returns false where the documented result is not defined
template <class T, int N>
static bool ref(int f, const T* a, const T* b, const T* c, int i, unsigned long long& out)
{
  using L = cuda::std::numeric_limits<T>;
  const i128 lo = (i128) L::min(), hi = (i128) L::max();
  const i128 x = a[i], y = b[i], z = c[i], s = x + y;
  auto put = [&](i128 v) { out = (unsigned long long) (long long) (T) v; return true; };
  auto clamp0 = [](i128 v) { return v < 0 ? (i128) 0 : v; };
  switch (f)
  {
    case SAT: return put(s < lo ? lo : s > hi ? hi : s);
    case ABSD: out = (unsigned long long) (x > y ? x - y : y - x); return true;
    case ADDMIN: if (s < lo || s > hi) return false; return put(s < z ? s : z);
    case ADDMAX: if (s < lo || s > hi) return false; return put(s > z ? s : z);
    case ADDMINR: if (s < lo || s > hi) return false; return put(clamp0(s < z ? s : z));
    case ADDMAXR: if (s < lo || s > hi) return false; return put(clamp0(s > z ? s : z));
    case MINR2: return put(clamp0(x < y ? x : y));
    case MAXR2: return put(clamp0(x > y ? x : y));
    case MINR3: { i128 m = x < y ? x : y; return put(clamp0(m < z ? m : z)); }
    case MAXR3: { i128 m = x > y ? x : y; return put(clamp0(m > z ? m : z)); }
    case DOT:
    case DOTI:
    {
      i128 acc = 0;
      bool ok  = true;
      for (int j = 0; j < N; ++j) acc += (i128) a[j] * b[j];
      if (f == DOTI) { out = (unsigned long long) (long long) acc; return sizeof(T) <= 4; } // exact in long long
      // default accumulator: common_type_t<T, T> == T; T narrower than int: products and sums wrap (conversions from
      // int), int and wider signed: overflow is undefined, unsigned: modular
      if (sizeof(T) >= sizeof(int) && cuda::std::is_signed_v<T>)
      {
        i128 part = 0;
        for (int j = 0; j < N && ok; ++j) { const i128 p = (i128) a[j] * b[j]; ok = p >= lo && p <= hi; part += p; ok = ok && part >= lo && part <= hi; }
        if (!ok) return false;
      }
      unsigned long long m = 0; // modular sum in T
      T t = 0;
      for (int j = 0; j < N; ++j) t = (T) ((i128) t + (i128) (T) ((i128) a[j] * b[j]));
      m   = (unsigned long long) (long long) t;
      out = m;
      return true;
    }
    default:
    {
      unsigned long long sum = 0; // AccT = common_type<make_unsigned<T>, unsigned>: 32 bits unless T is 64-bit
      for (int j = 0; j < N; ++j) sum += (unsigned long long) (a[j] > b[j] ? (i128) a[j] - b[j] : (i128) b[j] - a[j]);
      out = sizeof(T) == 8 ? sum : (unsigned long long) (unsigned) sum;
      return true;
    }
  }
}

static std::mt19937_64 rng(3);
static int fails = 0;

template <class T>
static T pick()
{
  using L = cuda::std::numeric_limits<T>;
  const T e[] = {0, 1, (T) -1, L::min(), (T) (L::min() + 1), L::max(), (T) (L::max() - 1), (T) (L::max() / 2), (T) (L::max() / 2 + 1), (T) (L::min() / 2), 2, (T) -2};
  return (rng() % 3) ? (T) rng() : e[rng() % 12];
}

template <class T, int N>
void run(const char* tn)
{
  const bool small = sizeof(T) == 1;
  const int nvec   = small ? 65536 * 2 / N + 1 : (1 << 19) / N;
  const int n      = nvec * N;
  std::vector<T> a(n), b(n), c(n);
  for (int i = 0; i < n; ++i)
  {
    if (small && i < 65536) a[i] = (T) (i & 255), b[i] = (T) (i >> 8); // every 8-bit pair once
    else a[i] = pick<T>(), b[i] = pick<T>();
    c[i] = pick<T>();
  }
  T *da, *db, *dc;
  unsigned long long* dout;
  cudaMalloc(&da, n * sizeof(T)), cudaMalloc(&db, n * sizeof(T)), cudaMalloc(&dc, n * sizeof(T)), cudaMalloc(&dout, n * 8);
  cudaMemcpy(da, a.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaMemcpy(db, b.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(dc, c.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  std::vector<unsigned long long> dev(n), host(N);
  for (int f = 0; f < NF; ++f)
  {
    if (!cuda::std::is_signed_v<T> && (f >= ADDMINR && f <= MAXR3)) continue;
    k<T, N><<<512, 128>>>(f, da, db, dc, dout, nvec);
    cudaMemcpy(dev.data(), dout, n * 8, cudaMemcpyDeviceToHost);
    long bad = 0, incons = 0;
    int first = -1, firsti = -1;
    unsigned long long fw = 0, fg = 0, fh = 0;
    const int lanes = (f == DOT || f == DOTI || f == SAD) ? 1 : N;
    for (int v = 0; v < nvec; ++v)
    {
      eval<T, N>(f, &a[N * v], &b[N * v], &c[N * v], host.data());
      for (int i = 0; i < lanes; ++i)
      {
        unsigned long long w;
        const bool def = ref<T, N>(f, &a[N * v], &b[N * v], &c[N * v], i, w);
        const unsigned long long g = dev[N * v + i];
        if (def && (g != w || host[i] != w)) { if (bad++ == 0) first = v, fw = w, fg = g, fh = host[i], firsti = i; }
        else if (!def && g != host[i] && incons++ == 0 && first < 0) first = v, fw = 0, fg = g, fh = host[i], firsti = i;
      }
    }
    if (bad || incons)
    {
      ++fails;
      const int j = N * first + (firsti < 0 ? 0 : firsti);
      printf("FAIL %-6s N=%d %-20s %ld wrong, %ld device/host differ (undefined cases); first lane a=%lld b=%lld c=%lld: device %llx host %llx expected %llx\n",
             tn, N, fn[f], bad, incons, (long long) a[j], (long long) b[j], (long long) c[j], fg, fh, fw);
    }
  }
  cudaFree(da), cudaFree(db), cudaFree(dc), cudaFree(dout);
}

template <class T>
void all(const char* tn)
{
  run<T, 1>(tn); run<T, 2>(tn); run<T, 3>(tn); run<T, 4>(tn); run<T, 8>(tn);
}

int main()
{
  printf("# CCCL %d\n", CCCL_VERSION);
  all<int8_t>("int8"); all<uint8_t>("uint8"); all<int16_t>("int16"); all<uint16_t>("uint16");
  all<int32_t>("int32"); all<uint32_t>("uint32"); all<int64_t>("int64"); all<uint64_t>("uint64");
  printf("# failing (type, width, function): %d\n", fails);
  return fails != 0;
}
