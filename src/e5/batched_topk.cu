// E5: cub::DeviceBatchedTopK (CCCL 3.5) on sm_86: correctness, edge cases, special values, speed.
#include <cub/device/device_batched_topk.cuh>
#include <cub/device/device_topk.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cuda/iterator>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      printf("CUDA error %s (%d) at %s:%d\n", cudaGetErrorString(e_), (int)e_, __FILE__, __LINE__); \
      exit(1);                                                                                   \
    }                                                                                            \
  } while (0)

static auto req()
{
  return cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                  cuda::execution::tie_break::unspecified,
                                  cuda::execution::output_ordering::unsorted);
}

template <class T>
struct seg_ptr {
  T* base;
  const int64_t* off;
  __host__ __device__ T* operator()(int i) const { return base + off[i]; }
};
template <class T>
static auto segs(T* base, const int64_t* off)
{
  return cuda::transform_iterator(cuda::counting_iterator<int>(0), seg_ptr<T>{base, off});
}

enum class Dir { Max, Min };
static const int GUARD = 8;
static int g_fail = 0;

template <class T>
static T* dalloc(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); return p; }
template <class T>
static void h2d(T* d, const std::vector<T>& h) { if (!h.empty()) CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T>
static std::vector<T> d2h(const T* d, size_t n) { std::vector<T> h(n); if (n) CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

static std::string fstr(float f)
{
  uint32_t b; memcpy(&b, &f, 4);
  if (std::isnan(f)) return (b >> 31) ? "-NaN" : "+NaN";
  if (std::isinf(f)) return f > 0 ? "+Inf" : "-Inf";
  if (f == 0.0f) return (b >> 31) ? "-0" : "+0";
  char buf[32]; snprintf(buf, sizeof buf, "%g", f); return buf;
}

template <class K>
struct Batch {
  std::vector<int> sizes, ks;
  std::vector<K> data;  // all segments, concatenated
  std::vector<int64_t> in_off, out_off;
  std::vector<int> cap;
  std::vector<K> out_keys;  // per segment: cap results followed by GUARD untouched slots
  std::vector<int> out_vals;
};

// Runs DeviceBatchedTopK with per-segment sizes and k (deferred_sequence). Output buffers hold exactly
// min(max(k,0), size) slots per segment plus GUARD slots prefilled with 0xA5 bytes.
template <class K, int MAXSEG, Dir D, bool PAIRS, int KLO = 0>
static void run_batch(Batch<K>& b)
{
  const int n = (int)b.sizes.size();
  b.in_off.assign(n + 1, 0); b.out_off.assign(n + 1, 0); b.cap.assign(n, 0);
  for (int i = 0; i < n; i++) {
    b.in_off[i + 1]  = b.in_off[i] + b.sizes[i];
    b.cap[i]         = std::clamp(b.ks[i], 0, b.sizes[i]);
    b.out_off[i + 1] = b.out_off[i] + b.cap[i] + GUARD;
  }
  const size_t nin = b.in_off[n], nout = b.out_off[n];
  K* d_in = dalloc<K>(nin);  K* d_out = dalloc<K>(nout);
  int* d_vin = dalloc<int>(nin);  int* d_vout = dalloc<int>(nout);
  int64_t* d_in_off = dalloc<int64_t>(n + 1);  int64_t* d_out_off = dalloc<int64_t>(n + 1);
  int* d_sizes = dalloc<int>(n);  int* d_k = dalloc<int>(n);
  h2d(d_in, b.data); h2d(d_in_off, b.in_off); h2d(d_out_off, b.out_off); h2d(d_sizes, b.sizes); h2d(d_k, b.ks);
  std::vector<int> vin(nin);
  for (int i = 0; i < n; i++) for (int j = 0; j < b.sizes[i]; j++) vin[b.in_off[i] + j] = j;
  h2d(d_vin, vin);
  CK(cudaMemset(d_out, 0xA5, std::max<size_t>(nout, 1) * sizeof(K)));
  CK(cudaMemset(d_vout, 0xA5, std::max<size_t>(nout, 1) * sizeof(int)));
  auto sz  = cuda::args::deferred_sequence{d_sizes, cuda::args::bounds<0, MAXSEG>()};
  auto kk  = cuda::args::deferred_sequence{d_k, cuda::args::bounds<KLO, (1 << 20)>()};
  auto kin = segs(d_in, d_in_off);  auto kout = segs(d_out, d_out_off);
  auto vi  = segs(d_vin, d_in_off); auto vo   = segs(d_vout, d_out_off);
  size_t tb = 0; void* dt = nullptr;
  for (int pass = 0; pass < 2; pass++) {
    cudaError_t e;
    if constexpr (PAIRS) {
      if constexpr (D == Dir::Max) e = cub::DeviceBatchedTopK::MaxPairs(dt, tb, kin, kout, vi, vo, sz, kk, n, req());
      else                         e = cub::DeviceBatchedTopK::MinPairs(dt, tb, kin, kout, vi, vo, sz, kk, n, req());
    } else {
      if constexpr (D == Dir::Max) e = cub::DeviceBatchedTopK::MaxKeys(dt, tb, kin, kout, sz, kk, n, req());
      else                         e = cub::DeviceBatchedTopK::MinKeys(dt, tb, kin, kout, sz, kk, n, req());
    }
    CK(e);
    if (pass == 0) CK(cudaMalloc(&dt, std::max<size_t>(tb, 1)));
  }
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  b.out_keys = d2h(d_out, nout); b.out_vals = d2h(d_vout, nout);
  cudaFree(dt); cudaFree(d_in); cudaFree(d_out); cudaFree(d_vin); cudaFree(d_vout);
  cudaFree(d_in_off); cudaFree(d_out_off); cudaFree(d_sizes); cudaFree(d_k);
}

static bool all_a5(const void* p, size_t nbytes)
{
  auto c = (const unsigned char*)p;
  for (size_t i = 0; i < nbytes; i++) if (c[i] != 0xA5) return false;
  return true;
}

// Verifies finite (NaN-free) data: guards untouched, key multiset equals the reference top-k (compared with ==),
// and for pairs each value is a unique in-range index that points at the same key bits.
template <class K, Dir D, bool PAIRS>
static void verify(const char* name, const Batch<K>& b)
{
  const int n = (int)b.sizes.size();
  long bad = 0, guard_bad = 0, idx_bad = 0, shown = 0;
  for (int i = 0; i < n; i++) {
    const int cap = b.cap[i]; const int64_t o = b.out_off[i], s = b.in_off[i];
    if (!all_a5(&b.out_keys[o + cap], GUARD * sizeof(K))) guard_bad++;
    if (PAIRS && !all_a5(&b.out_vals[o + cap], GUARD * sizeof(int))) guard_bad++;
    std::vector<K> ref(b.data.begin() + s, b.data.begin() + s + b.sizes[i]);
    if (D == Dir::Max) std::sort(ref.begin(), ref.end(), [](K a, K c) { return a > c; });
    else               std::sort(ref.begin(), ref.end());
    ref.resize(cap);
    std::vector<K> got(b.out_keys.begin() + o, b.out_keys.begin() + o + cap);
    std::sort(ref.begin(), ref.end()); std::sort(got.begin(), got.end());
    bool ok = true;
    for (int j = 0; j < cap; j++) if (!(ref[j] == got[j])) { ok = false; break; }
    if (!ok) {
      bad++;
      if (shown++ < 3) printf("  %s: segment %d (size %d, k %d) key mismatch\n", name, i, b.sizes[i], b.ks[i]);
    }
    if (PAIRS) {
      std::vector<char> seen(b.sizes[i], 0);
      for (int j = 0; j < cap; j++) {
        int idx = b.out_vals[o + j];
        if (idx < 0 || idx >= b.sizes[i] || seen[idx] || memcmp(&b.data[s + idx], &b.out_keys[o + j], sizeof(K))) { idx_bad++; break; }
        seen[idx] = 1;
      }
    }
  }
  printf("%-44s segments %7d  wrong %ld  guard_overwritten %ld  bad_pairs %ld\n", name, n, bad, guard_bad, idx_bad);
  if (bad || guard_bad || idx_bad) g_fail++;
}

static std::mt19937 rng(12345);
static float urand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }
static int irand(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }

template <class K, class Gen>
static Batch<K> make_batch(const std::vector<int>& sizes, const std::vector<int>& ks, Gen gen)
{
  Batch<K> b; b.sizes = sizes; b.ks = ks;
  for (int s : sizes) for (int j = 0; j < s; j++) b.data.push_back(gen());
  return b;
}

static void correctness()
{
  printf("== correctness and edge cases\n");
  { // fixed size, uniform k
    std::vector<int> sz(2000, 1024), k(2000, 32);
    auto b = make_batch<float>(sz, k, urand);
    run_batch<float, 1024, Dir::Max, false>(b); verify<float, Dir::Max, false>("f32 MaxKeys 2000x1024 k=32", b);
    run_batch<float, 1024, Dir::Min, false>(b); verify<float, Dir::Min, false>("f32 MinKeys 2000x1024 k=32", b);
  }
  { // variable sizes 0..8192 and k from 0 to far above the size
    std::vector<int> sz, k;
    int fixed_sz[] = {0, 0, 1, 1, 2, 8191, 8192, 8192, 4096, 257};
    int fixed_k[]  = {0, 5, 0, 1, 9, 8192, 8192, 1 << 20, 4097, 256};
    for (int i = 0; i < 10; i++) { sz.push_back(fixed_sz[i]); k.push_back(fixed_k[i]); }
    for (int i = 0; i < 1500; i++) {
      int s = irand(0, 8192); sz.push_back(s);
      int r = irand(0, 5);
      k.push_back(r == 0 ? 0 : r == 1 ? s : r == 2 ? s + irand(1, 1000) : irand(1, std::max(1, s)));
    }
    auto b = make_batch<float>(sz, k, urand);
    run_batch<float, 8192, Dir::Max, false>(b); verify<float, Dir::Max, false>("f32 MaxKeys var size 0..8192, var k", b);
    run_batch<float, 8192, Dir::Min, false>(b); verify<float, Dir::Min, false>("f32 MinKeys var size 0..8192, var k", b);
  }
  { // heavy ties, including -0.0 and +0.0
    std::vector<int> sz(800), k(800);
    for (int i = 0; i < 800; i++) { sz[i] = irand(1, 2048); k[i] = irand(1, sz[i]); }
    float vals[] = {0.0f, -0.0f, 1.0f, 2.0f};
    auto b = make_batch<float>(sz, k, [&] { return vals[irand(0, 3)]; });
    run_batch<float, 2048, Dir::Max, false>(b); verify<float, Dir::Max, false>("f32 MaxKeys heavy ties", b);
    run_batch<float, 2048, Dir::Min, false>(b); verify<float, Dir::Min, false>("f32 MinKeys heavy ties", b);
  }
  { // pairs
    std::vector<int> sz(1500), k(1500);
    for (int i = 0; i < 1500; i++) { sz[i] = irand(0, 4096); k[i] = irand(0, 4200); }
    auto b = make_batch<float>(sz, k, urand);
    run_batch<float, 4096, Dir::Max, true>(b); verify<float, Dir::Max, true>("f32/int MaxPairs var size 0..4096", b);
    run_batch<float, 4096, Dir::Min, true>(b); verify<float, Dir::Min, true>("f32/int MinPairs var size 0..4096", b);
  }
  { // pairs with segments above 4096 (the compile-time bound 8192 is accepted for f32/i32 pairs)
    std::vector<int> sz(600), k(600);
    for (int i = 0; i < 600; i++) { sz[i] = irand(4097, 8192); k[i] = irand(1, 9000); }
    auto b = make_batch<float>(sz, k, urand);
    run_batch<float, 8192, Dir::Max, true>(b); verify<float, Dir::Max, true>("f32/int MaxPairs var size 4097..8192", b);
    run_batch<float, 8192, Dir::Min, true>(b); verify<float, Dir::Min, true>("f32/int MinPairs var size 4097..8192", b);
  }
  { // other key types
    std::vector<int> sz(1000), k(1000);
    for (int i = 0; i < 1000; i++) { sz[i] = irand(1, 4096); k[i] = irand(1, 300); }
    auto bi = make_batch<int>(sz, k, [] { int r = irand(0, 99); return r == 0 ? INT32_MIN : r == 1 ? INT32_MAX : irand(-1000000, 1000000); });
    run_batch<int, 4096, Dir::Max, false>(bi); verify<int, Dir::Max, false>("i32 MaxKeys with INT_MIN/INT_MAX", bi);
    run_batch<int, 4096, Dir::Min, false>(bi); verify<int, Dir::Min, false>("i32 MinKeys with INT_MIN/INT_MAX", bi);
    auto bd = make_batch<double>(sz, k, [] { return (double)urand() * 1e300; });
    run_batch<double, 4096, Dir::Max, false>(bd); verify<double, Dir::Max, false>("f64 MaxKeys", bd);
    run_batch<double, 4096, Dir::Min, false>(bd); verify<double, Dir::Min, false>("f64 MinKeys", bd);
  }
  { // many tiny segments
    const int n = 1 << 22;
    std::vector<int> sz(n, 4), k(n, 1);
    auto b = make_batch<float>(sz, k, urand);
    run_batch<float, 4, Dir::Max, false>(b); verify<float, Dir::Max, false>("f32 MaxKeys 4M segments of 4, k=1", b);
  }
#ifdef TEST_NEGK
  { // negative k with a negative compile-time lower bound (documented to clamp to 0 in the unstable docs)
    std::vector<int> sz(100, 64), k(100);
    for (int i = 0; i < 100; i++) k[i] = (i % 2) ? -irand(1, 8) : irand(0, 64);
    auto b = make_batch<float>(sz, k, urand);
    run_batch<float, 64, Dir::Max, false, -8>(b); verify<float, Dir::Max, false>("f32 MaxKeys negative k", b);
  }
#endif
}

static const float QNAN = std::numeric_limits<float>::quiet_NaN();
static const float INF  = std::numeric_limits<float>::infinity();

static std::string set_str(std::vector<float> v)
{
  std::sort(v.begin(), v.end(), [](float a, float b) { uint32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); return x < y; });
  std::string s = "{";
  for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + fstr(v[i]);
  return s + "}";
}

template <Dir D>
static std::vector<float> devicetopk_single(const std::vector<float>& in, int k)
{
  float* d_in = dalloc<float>(in.size()); float* d_out = dalloc<float>(k);
  h2d(d_in, in);
  auto r = cuda::execution::require(cuda::execution::determinism::not_guaranteed, cuda::execution::output_ordering::unsorted);
  size_t tb = 0; void* dt = nullptr;
  for (int pass = 0; pass < 2; pass++) {
    cudaError_t e;
    if constexpr (D == Dir::Max) e = cub::DeviceTopK::MaxKeys(dt, tb, d_in, d_out, (int)in.size(), k, r);
    else                         e = cub::DeviceTopK::MinKeys(dt, tb, d_in, d_out, (int)in.size(), k, r);
    CK(e);
    if (pass == 0) CK(cudaMalloc(&dt, std::max<size_t>(tb, 1)));
  }
  CK(cudaDeviceSynchronize());
  auto out = d2h(d_out, k);
  cudaFree(dt); cudaFree(d_in); cudaFree(d_out);
  return out;
}

// One segment with every special value; k = 1..8. Prints the selected set for both APIs.
template <Dir D>
static void special_values()
{
  std::vector<float> base = {QNAN, -QNAN, INF, -INF, -0.0f, 0.0f, 1.0f, -1.0f};
  std::vector<int> sz(8, 8), k(8);
  for (int i = 0; i < 8; i++) k[i] = i + 1;
  Batch<float> b; b.sizes = sz; b.ks = k;
  for (int i = 0; i < 8; i++) b.data.insert(b.data.end(), base.begin(), base.end());
  run_batch<float, 8, D, false>(b);
  for (int i = 0; i < 8; i++) {
    std::vector<float> got(b.out_keys.begin() + b.out_off[i], b.out_keys.begin() + b.out_off[i] + b.cap[i]);
    printf("  %s k=%d  BatchedTopK %-46s DeviceTopK %s\n", D == Dir::Max ? "Max" : "Min", k[i], set_str(got).c_str(),
           set_str(devicetopk_single<D>(base, k[i])).c_str());
  }
}

// Random segments with a few NaNs: the selection must agree with some ordering of NaN against finite values.
template <Dir D>
static void nan_mixed(bool negative_nan)
{
  const int n = 400, s = 1024, kk = 32;
  std::vector<int> sz(n, s), k(n, kk);
  auto b = make_batch<float>(sz, k, urand);
  for (int i = 0; i < n; i++)
    for (int t = 0; t < 3; t++) b.data[(size_t)i * s + irand(0, s - 1)] = negative_nan ? -QNAN : QNAN;
  run_batch<float, 1024, D, false>(b);
  int hist[kk + 1] = {0}, inconsistent = 0;
  for (int i = 0; i < n; i++) {
    std::vector<float> got(b.out_keys.begin() + b.out_off[i], b.out_keys.begin() + b.out_off[i] + kk), fin, ref;
    int nn = 0;
    for (float f : got) { if (std::isnan(f)) nn++; else fin.push_back(f); }
    for (int j = 0; j < s; j++) { float f = b.data[(size_t)i * s + j]; if (!std::isnan(f)) ref.push_back(f); }
    if (D == Dir::Max) std::sort(ref.begin(), ref.end(), std::greater<float>()); else std::sort(ref.begin(), ref.end());
    ref.resize(kk - nn);
    std::sort(ref.begin(), ref.end()); std::sort(fin.begin(), fin.end());
    if (ref != fin) inconsistent++;
    hist[nn]++;
  }
  printf("  %s, 3 %s per segment of 1024, k=32: segments by NaNs selected: 0:%d 1:%d 2:%d 3:%d, finite part wrong in %d\n",
         D == Dir::Max ? "MaxKeys" : "MinKeys", negative_nan ? "-NaN" : "+NaN", hist[0], hist[1], hist[2], hist[3], inconsistent);
}

static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Timer {
  cudaEvent_t a, b;
  Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
  template <class F> float operator()(F&& f) {
    CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms;
  }
};

// Batched top-k vs full segmented sorts (the usual workaround before 3.5), interleaved rounds.
template <int SEG>
static void perf(int nseg, int k, int rounds)
{
  const size_t N = (size_t)nseg * SEG;
  std::vector<float> h(N); for (auto& x : h) x = urand();
  std::vector<int64_t> in_off(nseg), out_off(nseg); std::vector<int> off(nseg + 1);
  for (int i = 0; i < nseg; i++) { in_off[i] = (int64_t)i * SEG; out_off[i] = (int64_t)i * k; }
  for (int i = 0; i <= nseg; i++) off[i] = i * SEG;
  float* d_in = dalloc<float>(N); float* d_top = dalloc<float>((size_t)nseg * k); float* d_sorted = dalloc<float>(N);
  int64_t* d_in_off = dalloc<int64_t>(nseg); int64_t* d_out_off = dalloc<int64_t>(nseg); int* d_off = dalloc<int>(nseg + 1);
  h2d(d_in, h); h2d(d_in_off, in_off); h2d(d_out_off, out_off); h2d(d_off, off);
  auto kin = segs(d_in, d_in_off); auto kout = segs(d_top, d_out_off);
  auto sz = cuda::args::constant<SEG>{};
  auto kk = cuda::args::immediate{k, cuda::args::bounds<1, SEG>()};
  size_t tb1 = 0, tb2 = 0, tb3 = 0;
  CK(cub::DeviceBatchedTopK::MaxKeys(nullptr, tb1, kin, kout, sz, kk, nseg, req()));
  CK(cub::DeviceSegmentedSort::SortKeysDescending(nullptr, tb2, d_in, d_sorted, (int)N, nseg, d_off, d_off + 1));
  CK(cub::DeviceSegmentedRadixSort::SortKeysDescending(nullptr, tb3, d_in, d_sorted, (int)N, nseg, d_off, d_off + 1));
  void *t1, *t2, *t3;
  CK(cudaMalloc(&t1, std::max<size_t>(tb1, 1))); CK(cudaMalloc(&t2, tb2)); CK(cudaMalloc(&t3, tb3));
  auto f1 = [&] { CK(cub::DeviceBatchedTopK::MaxKeys(t1, tb1, kin, kout, sz, kk, nseg, req())); };
  auto f2 = [&] { CK(cub::DeviceSegmentedSort::SortKeysDescending(t2, tb2, d_in, d_sorted, (int)N, nseg, d_off, d_off + 1)); };
  auto f3 = [&] { CK(cub::DeviceSegmentedRadixSort::SortKeysDescending(t3, tb3, d_in, d_sorted, (int)N, nseg, d_off, d_off + 1)); };
  Timer T;
  for (int w = 0; w < 3; w++) { f1(); f2(); f3(); }
  std::vector<float> a, b2, c, rb, rc;
  for (int r = 0; r < rounds; r++) {
    float x = T(f1), y = T(f2), z = T(f3);
    a.push_back(x); b2.push_back(y); c.push_back(z); rb.push_back(y / x); rc.push_back(z / x);
  }
  // spot check: segment 0 and the last segment against the radix sort output
  int okc = 0;
  for (int sgi : {0, nseg - 1}) {
    auto top = d2h(d_top + (size_t)sgi * k, k); auto srt = d2h(d_sorted + (size_t)sgi * SEG, k);
    std::sort(top.begin(), top.end()); std::sort(srt.begin(), srt.end()); okc += (top == srt);
  }
  printf("  %6d x %5d, k=%4d: topk %7.3f ms | segmented sort %7.3f ms (%.1fx) | segmented radix sort %7.3f ms (%.1fx) | topk %.0f GB/s | check %d/2\n",
         nseg, SEG, k, median(a), median(b2), median(rb), median(c), median(rc), N * 4.0 / (median(a) * 1e6), okc);
  cudaFree(t1); cudaFree(t2); cudaFree(t3); cudaFree(d_in); cudaFree(d_top); cudaFree(d_sorted);
  cudaFree(d_in_off); cudaFree(d_out_off); cudaFree(d_off);
}

// Same data (segments of 256), only the declared compile-time bound on the segment size changes.
static void bound_test(int nseg, int k, int rounds)
{
  const int SEG = 256; const size_t N = (size_t)nseg * SEG;
  std::vector<float> h(N); for (auto& x : h) x = urand();
  std::vector<int64_t> in_off(nseg), out_off(nseg);
  for (int i = 0; i < nseg; i++) { in_off[i] = (int64_t)i * SEG; out_off[i] = (int64_t)i * k; }
  float* d_in = dalloc<float>(N); float* d_top = dalloc<float>((size_t)nseg * k);
  int64_t* d_in_off = dalloc<int64_t>(nseg); int64_t* d_out_off = dalloc<int64_t>(nseg);
  h2d(d_in, h); h2d(d_in_off, in_off); h2d(d_out_off, out_off);
  auto kin = segs(d_in, d_in_off); auto kout = segs(d_top, d_out_off);
  auto kk = cuda::args::immediate{k, cuda::args::bounds<1, 256>()};
  void* t = nullptr; CK(cudaMalloc(&t, 1 << 20));
  auto run = [&](auto sz) {
    size_t tb = 0;
    CK(cub::DeviceBatchedTopK::MaxKeys(nullptr, tb, kin, kout, sz, kk, nseg, req()));
    if (tb > (1 << 20)) { printf("temp too large: %zu\n", tb); exit(1); }
    CK(cub::DeviceBatchedTopK::MaxKeys(t, tb, kin, kout, sz, kk, nseg, req()));
  };
  auto v0 = [&] { run(cuda::args::constant<256>{}); };
  auto v1 = [&] { run(cuda::args::immediate{SEG, cuda::args::bounds<1, 256>()}); };
  auto v2 = [&] { run(cuda::args::immediate{SEG, cuda::args::bounds<1, 1024>()}); };
  auto v3 = [&] { run(cuda::args::immediate{SEG, cuda::args::bounds<1, 4096>()}); };
  auto v4 = [&] { run(cuda::args::immediate{SEG, cuda::args::bounds<1, 8192>()}); };
  Timer T;
  for (int w = 0; w < 3; w++) { v0(); v1(); v2(); v3(); v4(); }
  std::vector<float> m[5];
  for (int r = 0; r < rounds; r++) { m[0].push_back(T(v0)); m[1].push_back(T(v1)); m[2].push_back(T(v2)); m[3].push_back(T(v3)); m[4].push_back(T(v4)); }
  const char* names[5] = {"constant<256>", "bounds<1,256>", "bounds<1,1024>", "bounds<1,4096>", "bounds<1,8192>"};
  printf("  %d segments of 256, k=%d, same data, only the declared segment-size bound differs:\n", nseg, k);
  for (int i = 0; i < 5; i++) printf("    %-16s %7.3f ms  (%.2fx of constant<256>)\n", names[i], median(m[i]), median(m[i]) / median(m[0]));
  cudaFree(t); cudaFree(d_in); cudaFree(d_top); cudaFree(d_in_off); cudaFree(d_out_off);
}

int main(int argc, char** argv)
{
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s, cc %d.%d, CCCL %d\n", p.name, p.major, p.minor, CCCL_VERSION);
  std::string mode = argc > 1 ? argv[1] : "all";
  int rounds = argc > 2 ? atoi(argv[2]) : 15;
  if (mode == "all" || mode == "check") {
    correctness();
    printf("== special values (one segment of 8, k = 1..8)\n");
    special_values<Dir::Max>(); special_values<Dir::Min>();
    printf("== NaN mixed with finite values\n");
    nan_mixed<Dir::Max>(false); nan_mixed<Dir::Min>(false); nan_mixed<Dir::Max>(true); nan_mixed<Dir::Min>(true);
  }
  if (mode == "all" || mode == "perf") {
    printf("== speed (16M floats per row, median of %d interleaved rounds)\n", rounds);
    perf<256>(65536, 8, rounds); perf<1024>(16384, 32, rounds); perf<4096>(4096, 64, rounds); perf<8192>(2048, 256, rounds);
    printf("== declared bound vs speed\n");
    bound_test(65536, 8, rounds);
  }
  printf("failures: %d\n", g_fail);
  return g_fail ? 1 : 0;
}
