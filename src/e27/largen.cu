// CUB / Thrust algorithms on real uint8 data with num_items > INT_MAX (2^31 + 2^20 + 77), checked by independent
// simple kernels. Targets the 64-bit offset paths with real memory instead of fancy iterators.
#include <cub/cub.cuh>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/find.h>
#include <cuda/std/tuple>
#include <cstdio>
#include <cstdint>

using u64 = unsigned long long;
const size_t N = (1ull << 31) + (1ull << 20) + 77;
const size_t T31 = 1ull << 31;
#define GS for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
#define L <<<2048, 256>>>

__host__ __device__ inline uint8_t hv(size_t i) { u64 x = i * 0x9E3779B97F4A7C15ull; x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; return (uint8_t) (x >> 40); }
__global__ void k_hash(uint8_t* p, size_t n) { GS p[i] = hv(i); }
__global__ void k_const(uint8_t* p, size_t n, uint8_t v) { GS p[i] = v; }
__global__ void k_sparse(uint8_t* p, size_t n) { GS p[i] = (i % 1000 == 999) ? (uint8_t) ((i / 1000) % 251) : 255; }
__global__ void k_runs(uint8_t* p, size_t n) { GS p[i] = (uint8_t) ((i / 1000) & 255); }
__global__ void k_sum(const uint8_t* p, size_t n, u64* s) { u64 a = 0; GS a += p[i]; atomicAdd(s, a); }
__global__ void k_hist(const uint8_t* p, size_t n, u64* h) { GS atomicAdd(h + p[i], 1ull); }
__global__ void k_count_if(const uint8_t* p, size_t n, u64* c, int lt) { u64 a = 0; GS a += p[i] < lt; atomicAdd(c, a); }
// out[0] == in[0] + init and out[i] - out[i-1] == in[i] (inclusive) or in[i-1] (exclusive), mod 256
__global__ void k_chk_scan(const uint8_t* in, const uint8_t* out, size_t n, int excl, uint8_t init, u64* bad, u64* first)
{
  GS
  {
    uint8_t want = i == 0 ? (uint8_t) (excl ? init : in[0]) : (uint8_t) (out[i - 1] + (excl ? in[i - 1] : in[i]));
    if (out[i] != want && atomicAdd(bad, 1ull) == 0) *first = i;
  }
}
__global__ void k_chk_adjdiff(const uint8_t* in, const uint8_t* out, size_t n, u64* bad, u64* first)
{
  GS { uint8_t want = i == 0 ? in[0] : (uint8_t) (in[i] - in[i - 1]); if (out[i] != want && atomicAdd(bad, 1ull) == 0) *first = i; }
}
__global__ void k_chk_sorted(const uint8_t* out, size_t n, u64* bad, u64* first)
{
  GS { if (i > 0 && out[i] < out[i - 1] && atomicAdd(bad, 1ull) == 0) *first = i; }
}
__global__ void k_chk_inc(const uint8_t* in, const uint8_t* out, size_t n, u64* bad, u64* first)
{
  GS { if (out[i] != (uint8_t) (in[i] + 1) && atomicAdd(bad, 1ull) == 0) *first = i; }
}
__global__ void k_chk_mod(const uint8_t* out, size_t n, int m, int mask, u64* bad, u64* first)
{
  GS { uint8_t want = mask ? (uint8_t) (i & 255) : (uint8_t) (i % m); if (out[i] != want && atomicAdd(bad, 1ull) == 0) *first = i; }
}
__global__ void k_chk_part(const uint8_t* out, size_t n, size_t nsel, u64* bad, u64* first)
{
  GS { bool ok = i < nsel ? out[i] < 128 : out[i] >= 128; if (!ok && atomicAdd(bad, 1ull) == 0) *first = i; }
}
__global__ void k_chk_counts(const int* c, size_t n, size_t total, u64* bad, u64* first)
{
  GS { size_t want = (i + 1 < n) ? 1000 : total - 1000 * (n - 1); if ((size_t) c[i] != want && atomicAdd(bad, 1ull) == 0) *first = i; }
}

u64 *g_bad, *g_first, *g_u;
template <class T> T rd(const T* p) { T v; cudaMemcpy(&v, p, sizeof(T), cudaMemcpyDeviceToHost); return v; }
void zero(u64* p, size_t k = 1) { cudaMemset(p, 0, k * sizeof(u64)); }
int fails = 0;
void report(const char* name, bool ok, const char* fmt = "", u64 a = 0, u64 b = 0, u64 c = 0)
{
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) ok = false;
  printf("%s %-46s ", ok ? "PASS" : "FAIL", name);
  printf(fmt, a, b, c);
  if (e != cudaSuccess) printf(" cuda error: %s", cudaGetErrorString(e));
  printf("\n");
  fflush(stdout);
  fails += !ok;
}
template <class F> cudaError_t cub_call(F f)
{
  size_t bytes = 0; void* t = nullptr;
  cudaError_t e = f(t, bytes); if (e) return e;
  if (cudaMalloc(&t, bytes ? bytes : 1)) return cudaErrorMemoryAllocation;
  e = f(t, bytes); cudaFree(t); return e;
}
void set1(uint8_t* p, size_t i, uint8_t v) { cudaMemset(p + i, v, 1); }
bool chk(const char* name)
{
  u64 bad = rd(g_bad), first = rd(g_first);
  report(name, bad == 0, "bad=%llu first_bad_index=%llu", bad, bad ? first : 0);
  return bad == 0;
}

int main()
{
  uint8_t *in, *out; int64_t* idx; uint8_t* ext;
  if (cudaMalloc(&in, N) || cudaMalloc(&out, N)) { printf("alloc failed\n"); return 1; }
  cudaMalloc(&idx, 8); cudaMalloc(&ext, 1); cudaMalloc(&g_bad, 8); cudaMalloc(&g_first, 8); cudaMalloc(&g_u, 512 * 8);
  printf("N = %zu (INT_MAX + %zu)\n", N, N - 2147483647ull);

  // ArgMax / ArgMin with the new (extremum, index) outputs: ties must give the first index
  auto argx = [&](bool mx, const char* name, size_t want_idx, uint8_t want_v) {
    cudaError_t e = cub_call([&](void* t, size_t& b) {
      return mx ? cub::DeviceReduce::ArgMax(t, b, in, ext, idx, (int64_t) N) : cub::DeviceReduce::ArgMin(t, b, in, ext, idx, (int64_t) N); });
    int64_t gi = rd(idx); uint8_t gv = rd(ext);
    report(name, e == cudaSuccess && gi == (int64_t) want_idx && gv == want_v, "index=%llu (want %llu) value=%llu", (u64) gi, want_idx, gv);
  };
  k_const L(in, N, 100); set1(in, T31 + 5, 255); set1(in, N - 3, 255);
  argx(true, "ArgMax, first max at 2^31+5, tie at N-3", T31 + 5, 255);
  set1(in, 123, 255);
  argx(true, "ArgMax, first max at 123, ties after 2^31", 123, 255);
  k_const L(in, N, 100); set1(in, N - 1, 255);
  argx(true, "ArgMax, single max at N-1", N - 1, 255);
  k_const L(in, N, 100); set1(in, T31 - 1, 0); set1(in, T31 + 1, 0);
  argx(false, "ArgMin, first min at 2^31-1, tie at 2^31+1", T31 - 1, 0);
  k_const L(in, N, 100); set1(in, T31, 7);
  argx(false, "ArgMin, single min at 2^31", T31, 7);
  {
    cub_call([&](void* t, size_t& b) { return cub::DeviceReduce::Max(t, b, in, ext, (int64_t) N); });
    report("DeviceReduce::Max (all 100 except one 7)", rd(ext) == 100, "max=%llu", rd(ext));
    cub_call([&](void* t, size_t& b) { return cub::DeviceReduce::Min(t, b, in, ext, (int64_t) N); });
    report("DeviceReduce::Min (min 7 at 2^31)", rd(ext) == 7, "min=%llu", rd(ext));
  }

  // hashed data
  k_hash L(in, N);
  u64* hist_ref = g_u; zero(hist_ref, 256); k_hist L(in, N, hist_ref);
  {
    u64* s = g_u + 300; zero(s); k_sum L(in, N, s);
    u64* r; cudaMalloc(&r, 8);
    cudaError_t e = cub_call([&](void* t, size_t& b) { return cub::DeviceReduce::Reduce(t, b, in, r, (int64_t) N, cuda::std::plus<u64>{}, u64{0}); });
    report("DeviceReduce::Reduce to uint64", e == cudaSuccess && rd(r) == rd(s), "got=%llu want=%llu", rd(r), rd(s));
    cudaFree(r);
  }
  zero(g_bad);
  cub_call([&](void* t, size_t& b) { return cub::DeviceScan::InclusiveSum(t, b, in, out, (int64_t) N); });
  k_chk_scan L(in, out, N, 0, 0, g_bad, g_first); chk("DeviceScan::InclusiveSum uint8");
  zero(g_bad);
  cub_call([&](void* t, size_t& b) { return cub::DeviceScan::ExclusiveScan(t, b, in, out, cuda::std::plus<>{}, uint8_t{7}, (int64_t) N); });
  k_chk_scan L(in, out, N, 1, 7, g_bad, g_first); chk("DeviceScan::ExclusiveScan uint8 init 7");
  zero(g_bad);
  cub_call([&](void* t, size_t& b) { return cub::DeviceAdjacentDifference::SubtractLeftCopy(t, b, in, out, (int64_t) N); });
  k_chk_adjdiff L(in, out, N, g_bad, g_first); chk("DeviceAdjacentDifference::SubtractLeftCopy");
  zero(g_bad);
  {
    cudaError_t e = cub::DeviceTransform::Transform(cuda::std::tuple{in}, out, (int64_t) N, [] __host__ __device__(uint8_t x) { return (uint8_t) (x + 1); });
    if (e) printf("transform err %s\n", cudaGetErrorString(e));
  }
  k_chk_inc L(in, out, N, g_bad, g_first); chk("DeviceTransform::Transform uint8 +1");
  {
    int* h; cudaMalloc(&h, 256 * sizeof(int));
    cudaError_t e = cub_call([&](void* t, size_t& b) { return cub::DeviceHistogram::HistogramEven(t, b, in, h, 257, 0, 256, (int64_t) N); });
    int hh[256]; u64 rr[256]; cudaMemcpy(hh, h, sizeof hh, cudaMemcpyDeviceToHost); cudaMemcpy(rr, hist_ref, sizeof rr, cudaMemcpyDeviceToHost);
    int badb = 0, fb = -1; for (int k = 0; k < 256; ++k) if ((u64) hh[k] != rr[k]) { ++badb; if (fb < 0) fb = k; }
    report("DeviceHistogram::HistogramEven 256 bins", e == cudaSuccess && !badb, "bad bins=%llu first=%llu got=%llu", badb, fb < 0 ? 0 : fb, fb < 0 ? 0 : (u64) hh[fb]);
    cudaFree(h);
  }
  {
    zero(g_bad);
    cudaError_t e = cub_call([&](void* t, size_t& b) { return cub::DeviceRadixSort::SortKeys(t, b, in, out, (int64_t) N); });
    k_chk_sorted L(out, N, g_bad, g_first);
    u64* h2 = g_u + 256; zero(h2, 256); // reuse after hist_ref at [0,256)
    k_hist L(out, N, h2);
    u64 a[256], b2[256]; cudaMemcpy(a, hist_ref, sizeof a, cudaMemcpyDeviceToHost); cudaMemcpy(b2, h2, sizeof b2, cudaMemcpyDeviceToHost);
    int badb = 0; for (int k = 0; k < 256; ++k) badb += a[k] != b2[k];
    u64 bad = rd(g_bad);
    report("DeviceRadixSort::SortKeys uint8", e == cudaSuccess && !bad && !badb, "unsorted=%llu first=%llu histogram mismatches=%llu", bad, bad ? rd(g_first) : 0, badb);
  }
  {
    u64* c = g_u + 300; zero(c); k_count_if L(in, N, c, 128);
    int64_t* ns; cudaMalloc(&ns, 8);
    cudaError_t e = cub_call([&](void* t, size_t& b) { return cub::DevicePartition::If(t, b, in, out, ns, (int64_t) N, [] __host__ __device__(uint8_t x) { return x < 128; }); });
    zero(g_bad); k_chk_part L(out, N, (size_t) rd(ns), g_bad, g_first);
    u64 bad = rd(g_bad);
    report("DevicePartition::If x<128", e == cudaSuccess && (u64) rd(ns) == rd(c) && !bad, "selected=%llu want=%llu misplaced=%llu", (u64) rd(ns), rd(c), bad);
    cudaFree(ns);
  }
  // sparse pattern: one selected value every 1000 items
  {
    k_sparse L(in, N);
    int64_t* ns; cudaMalloc(&ns, 8);
    const size_t want = (N - 999 + 999) / 1000; // i = 1000k + 999 < N
    cudaError_t e = cub_call([&](void* t, size_t& b) { return cub::DeviceSelect::If(t, b, in, out, ns, (int64_t) N, [] __host__ __device__(uint8_t x) { return x != 255; }); });
    zero(g_bad); k_chk_mod L(out, want, 251, 0, g_bad, g_first);
    u64 bad = rd(g_bad);
    report("DeviceSelect::If sparse (1 per 1000)", e == cudaSuccess && (size_t) rd(ns) == want && !bad, "selected=%llu want=%llu wrong=%llu", (u64) rd(ns), want, bad);
    cudaFree(ns);
  }
  // runs of 1000
  {
    k_runs L(in, N);
    const size_t runs = (N + 999) / 1000;
    int64_t* nr; cudaMalloc(&nr, 8); int* counts; cudaMalloc(&counts, runs * sizeof(int));
    cudaError_t e = cub_call([&](void* t, size_t& b) { return cub::DeviceRunLengthEncode::Encode(t, b, in, out, counts, nr, (int64_t) N); });
    zero(g_bad); k_chk_mod L(out, runs, 0, 1, g_bad, g_first); k_chk_counts L(counts, runs, N, g_bad, g_first);
    u64 bad = rd(g_bad);
    report("DeviceRunLengthEncode::Encode runs of 1000", e == cudaSuccess && (size_t) rd(nr) == runs && !bad, "runs=%llu want=%llu wrong=%llu", (u64) rd(nr), runs, bad);
    e = cub_call([&](void* t, size_t& b) { return cub::DeviceSelect::Unique(t, b, in, out, nr, (int64_t) N); });
    zero(g_bad); k_chk_mod L(out, runs, 0, 1, g_bad, g_first);
    bad = rd(g_bad);
    report("DeviceSelect::Unique runs of 1000", e == cudaSuccess && (size_t) rd(nr) == runs && !bad, "unique=%llu want=%llu wrong=%llu", (u64) rd(nr), runs, bad);
    cudaFree(nr); cudaFree(counts);
  }
  // thrust::find / count beyond 2^31
  {
    k_const L(in, N, 1); set1(in, T31 + 17, 9); set1(in, N - 2, 9);
    auto it = thrust::find(thrust::device, in, in + N, (uint8_t) 9);
    report("thrust::find, first match at 2^31+17", (size_t) (it - in) == T31 + 17, "pos=%llu want=%llu", (u64) (it - in), T31 + 17);
    auto c = thrust::count(thrust::device, in, in + N, (uint8_t) 9);
    report("thrust::count == 2", c == 2, "count=%llu", (u64) c);
  }
  printf("%d failures\n", fails);
}
