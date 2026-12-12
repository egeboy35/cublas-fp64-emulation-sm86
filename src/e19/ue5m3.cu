// E19: the fp8 ue5m3 type that is new in CUDA 13.5 (cuda_fp8.h), plus the new fp8/fp6/fp4 -> bf16 conversions.
// Encoders are checked against a reference built only from the decode table: round-to-nearest-even, toward zero,
// toward +inf and toward -inf on |x|, with NOSAT (overflow -> NaN, documented for e4m3/ue5m3) and SATFINITE.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                                    \
  do                                                                                             \
  {                                                                                              \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } \
  } while (0)

typedef unsigned long long ull;

struct Table
{
  int nf;               // number of finite codes
  double fv[256];       // finite values, ascending
  unsigned char fc[256];// their codes
  bool is_nan[256];
  double maxv, top_ulp;
  unsigned char maxcode;
};
__constant__ Table cT;
static Table hT;

static const cudaRoundMode RM[4] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
static const char* RMN[4] = {"RN", "RZ", "RU", "RD"};
static const __nv_saturation_t SM[2] = {__NV_NOSAT, __NV_SATFINITE};
static const char* SMN[2] = {"NOSAT", "SATFINITE"};

// expected code, or -1 for "a NaN code"; region: 0 in range, 1 overflow (finite > max), 2 inf, 3 nan
__host__ __device__ inline int expect(const Table& T, double x, int sat, int rnd, int* region)
{
  if (x != x) { *region = 3; return -1; }
  const double a = x < 0 ? -x : x;
  if (a == INFINITY) { *region = 2; return sat ? T.maxcode : -1; }
  if (a > T.maxv)
  {
    *region = 1;
    if (rnd == 1 || rnd == 3) return T.maxcode;                  // toward zero / -inf on |x|: max finite
    if (rnd == 2) return sat ? T.maxcode : -1;                    // toward +inf: overflow
    const double thr = T.maxv + T.top_ulp / 2;                    // RN, IEEE style threshold, ties to even
    if (a < thr || (a == thr && (T.maxcode & 1) == 0)) return T.maxcode;
    return sat ? T.maxcode : -1;
  }
  *region = 0;
  int lo = 0, hi = T.nf - 1; // find largest index with fv <= a
  while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (T.fv[mid] <= a) lo = mid; else hi = mid - 1; }
  const int i = lo;
  if (T.fv[i] == a) return T.fc[i];
  const int j = i + 1; // exists because a <= maxv
  if (rnd == 1 || rnd == 3) return T.fc[i];
  if (rnd == 2) return T.fc[j];
  const double d1 = a - T.fv[i], d2 = T.fv[j] - a;
  if (d1 < d2) return T.fc[i];
  if (d2 < d1) return T.fc[j];
  return (T.fc[i] & 1) == 0 ? T.fc[i] : T.fc[j];
}

struct Counts
{
  ull bad[2][4][4];   // [sat][rnd][region]
  ull total[2][4][4];
  int flag[2][4][4];
  double first_x[2][4][4];
  int first_got[2][4][4], first_exp[2][4][4];
};
struct Local
{
  ull bad[2][4][4];
  ull total[2][4][4];
};

__host__ __device__ inline float bits2f(unsigned u) { float f; memcpy(&f, &u, 4); return f; }

__host__ __device__ inline void record_first(Counts* C, int s, int r, int g, double x, int got, int e)
{
#ifdef __CUDA_ARCH__
  if (atomicCAS(&C->flag[s][r][g], 0, 1) != 0) return;
#else
  if (C->flag[s][r][g]) return;
  C->flag[s][r][g] = 1;
#endif
  C->first_x[s][r][g] = x; C->first_got[s][r][g] = got; C->first_exp[s][r][g] = e;
}

template <class Conv>
__host__ __device__ inline void check_one(const Table& T, double xd, Conv conv, Local& L, Counts* C)
{
  for (int s = 0; s < 2; ++s)
  {
    for (int r = 0; r < 4; ++r)
    {
      int region;
      const int e   = expect(T, xd, s, r, &region);
      const int got = conv(s, r);
      const bool ok = (e < 0) ? T.is_nan[got] : (got == e);
      L.total[s][r][region]++;
      if (!ok) { L.bad[s][r][region]++; record_first(C, s, r, region, xd, got, e); }
    }
  }
}
__device__ inline void flush(const Local& L, Counts* C)
{
  for (int s = 0; s < 2; ++s)
    for (int r = 0; r < 4; ++r)
      for (int g = 0; g < 4; ++g)
      {
        if (L.total[s][r][g]) atomicAdd(&C->total[s][r][g], L.total[s][r][g]);
        if (L.bad[s][r][g]) atomicAdd(&C->bad[s][r][g], L.bad[s][r][g]);
      }
}
static void add_local(const Local& L, Counts* C)
{
  for (int s = 0; s < 2; ++s)
    for (int r = 0; r < 4; ++r)
      for (int g = 0; g < 4; ++g) { C->total[s][r][g] += L.total[s][r][g]; C->bad[s][r][g] += L.bad[s][r][g]; }
}
static int g_fail_lines = 0;
static void print_counts(const char* what, const char* where, const Counts* C)
{
  static const char* RG[4] = {"in range", "overflow", "+-inf", "NaN"};
  bool any = false;
  for (int s = 0; s < 2; ++s)
    for (int r = 0; r < 4; ++r)
      for (int g = 0; g < 4; ++g)
      {
        if (!C->bad[s][r][g]) continue;
        any = true; ++g_fail_lines;
        printf("FAIL %-6s %-28s %-9s %s %-8s: %llu of %llu wrong; first x=%.9g got 0x%02X expected %s0x%02X\n", where, what, SMN[s],
               RMN[r], RG[g], C->bad[s][r][g], C->total[s][r][g], C->first_x[s][r][g], C->first_got[s][r][g],
               C->first_exp[s][r][g] < 0 ? "NaN, e.g. " : "", C->first_exp[s][r][g] < 0 ? 0xFF : C->first_exp[s][r][g]);
      }
  if (!any)
  {
    ull t = 0;
    for (int s = 0; s < 2; ++s) for (int r = 0; r < 4; ++r) for (int g = 0; g < 4; ++g) t += C->total[s][r][g];
    printf("ok   %-6s %-28s all %llu conversions match (8 rounding/saturation combinations)\n", where, what, t);
  }
  fflush(stdout);
}

// ----------------------------------------------------------------------------------------------- converters
struct FConv { float x; __host__ __device__ int operator()(int s, int r) const { return __nv_cvt_float_to_ue5m3(x, SMv(s), RMv(r)); }
  __host__ __device__ static __nv_saturation_t SMv(int s) { return s ? __NV_SATFINITE : __NV_NOSAT; }
  __host__ __device__ static cudaRoundMode RMv(int r) { return r == 0 ? cudaRoundNearest : r == 1 ? cudaRoundZero : r == 2 ? cudaRoundPosInf : cudaRoundMinInf; } };
struct F2Conv { float x; __host__ __device__ int operator()(int s, int r) const {   // high lane of the x2 variant
  float2 v; v.x = 1.0f; v.y = x; return (int) (__nv_cvt_float2_to_ue5m3x2(v, FConv::SMv(s), FConv::RMv(r)) >> 8); } };
struct DConv { double x; __host__ __device__ int operator()(int s, int r) const { return __nv_cvt_double_to_ue5m3(x, FConv::SMv(s), FConv::RMv(r)); } };
struct HConv { unsigned short b; __host__ __device__ int operator()(int s, int r) const { __half_raw h; h.x = b; return __nv_cvt_halfraw_to_ue5m3(h, FConv::SMv(s), FConv::RMv(r)); } };
struct BConv { unsigned short b; __host__ __device__ int operator()(int s, int r) const { __nv_bfloat16_raw h; h.x = b; return __nv_cvt_bfloat16raw_to_ue5m3(h, FConv::SMv(s), FConv::RMv(r)); } };

__host__ __device__ inline double half_bits_to_double(unsigned short b) { __half_raw h; h.x = b; return (double) __half2float(__half(h)); }
__host__ __device__ inline double bf16_bits_to_double(unsigned short b) { __nv_bfloat16_raw h; h.x = b; return (double) __bfloat162float(__nv_bfloat16(h)); }

__global__ void k_float_all(Counts* C, bool x2)
{
  Local L; memset(&L, 0, sizeof L);
  for (ull u = (ull) blockIdx.x * blockDim.x + threadIdx.x; u < (1ULL << 32); u += (ull) gridDim.x * blockDim.x)
  {
    const float x = bits2f((unsigned) u);
    if (x2) check_one(cT, (double) x, F2Conv{x}, L, C);
    else check_one(cT, (double) x, FConv{x}, L, C);
  }
  flush(L, C);
}
__global__ void k_16bit_all(Counts* C, bool bf)
{
  Local L; memset(&L, 0, sizeof L);
  const unsigned u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u < 65536)
  {
    if (bf) check_one(cT, bf16_bits_to_double((unsigned short) u), BConv{(unsigned short) u}, L, C);
    else check_one(cT, half_bits_to_double((unsigned short) u), HConv{(unsigned short) u}, L, C);
  }
  flush(L, C);
}
__global__ void k_double_list(const double* xs, int n, Counts* C)
{
  Local L; memset(&L, 0, sizeof L);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) check_one(cT, xs[i], DConv{xs[i]}, L, C);
  flush(L, C);
}
// decoders on device: ue5m3 -> bf16 / half, and the new fp8/fp6/fp4 -> bf16
__global__ void k_decode(unsigned short* out)
{
  const int c = threadIdx.x; // 256 threads
  out[c]        = __nv_cvt_ue5m3_to_bf16raw((__nv_fp8_storage_t) c).x;
  out[256 + c]  = __nv_cvt_ue5m3_to_halfraw((__nv_fp8_storage_t) c).x;
  out[512 + c]  = __nv_cvt_fp8_to_bf16raw((__nv_fp8_storage_t) c, __NV_E4M3).x;
  out[768 + c]  = __nv_cvt_fp8_to_bf16raw((__nv_fp8_storage_t) c, __NV_E5M2).x;
  out[1024 + c] = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3).x;
  out[1280 + c] = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E5M2).x;
  const __nv_fp6_storage_t c6 = (__nv_fp6_storage_t) (c & 0x3F);
  const __nv_fp4_storage_t c4 = (__nv_fp4_storage_t) (c & 0x0F);
  out[1536 + c] = __nv_cvt_fp6_to_bf16raw(c6, __NV_E2M3).x;
  out[1792 + c] = __nv_cvt_fp6_to_bf16raw(c6, __NV_E3M2).x;
  out[2048 + c] = __nv_cvt_fp6_to_halfraw(c6, __NV_E2M3).x;
  out[2304 + c] = __nv_cvt_fp6_to_halfraw(c6, __NV_E3M2).x;
  out[2560 + c] = __nv_cvt_fp4_to_bf16raw(c4, __NV_E2M1).x;
  out[2816 + c] = __nv_cvt_fp4_to_halfraw(c4, __NV_E2M1).x;
}
static void host_decode(unsigned short* out)
{
  for (int c = 0; c < 256; ++c)
  {
    out[c]        = __nv_cvt_ue5m3_to_bf16raw((__nv_fp8_storage_t) c).x;
    out[256 + c]  = __nv_cvt_ue5m3_to_halfraw((__nv_fp8_storage_t) c).x;
    out[512 + c]  = __nv_cvt_fp8_to_bf16raw((__nv_fp8_storage_t) c, __NV_E4M3).x;
    out[768 + c]  = __nv_cvt_fp8_to_bf16raw((__nv_fp8_storage_t) c, __NV_E5M2).x;
    out[1024 + c] = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3).x;
    out[1280 + c] = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E5M2).x;
    const __nv_fp6_storage_t c6 = (__nv_fp6_storage_t) (c & 0x3F);
    const __nv_fp4_storage_t c4 = (__nv_fp4_storage_t) (c & 0x0F);
    out[1536 + c] = __nv_cvt_fp6_to_bf16raw(c6, __NV_E2M3).x;
    out[1792 + c] = __nv_cvt_fp6_to_bf16raw(c6, __NV_E3M2).x;
    out[2048 + c] = __nv_cvt_fp6_to_halfraw(c6, __NV_E2M3).x;
    out[2304 + c] = __nv_cvt_fp6_to_halfraw(c6, __NV_E3M2).x;
    out[2560 + c] = __nv_cvt_fp4_to_bf16raw(c4, __NV_E2M1).x;
    out[2816 + c] = __nv_cvt_fp4_to_halfraw(c4, __NV_E2M1).x;
  }
}
// bf16 decode of each code must equal the half decode wherever the value fits in half, NaN must stay NaN
static void compare_bf16_vs_half(const char* name, const unsigned short* bf, const unsigned short* hf, int ncodes)
{
  int bad = 0;
  for (int c = 0; c < ncodes; ++c)
  {
    const double vb = bf16_bits_to_double(bf[c]), vh = half_bits_to_double(hf[c]);
    const bool same = (vb == vh) || (vb != vb && vh != vh);
    if (!same && !(std::fabs(vb) > 65504.0 && std::isinf(vh)))
    {
      if (bad < 4) printf("  %s code 0x%02X: bf16 %.9g, half %.9g\n", name, c, vb, vh);
      ++bad;
    }
  }
  if (bad) { ++g_fail_lines; printf("FAIL       %s: %d of %d codes differ\n", name, bad, ncodes); }
  else printf("ok         %s: all %d codes agree\n", name, ncodes);
}

static void build_table(const unsigned short* bf)
{
  memset(&hT, 0, sizeof hT);
  std::vector<std::pair<double, int>> v;
  for (int c = 0; c < 256; ++c)
  {
    const double d = bf16_bits_to_double(bf[c]);
    if (d != d) hT.is_nan[c] = true;
    else v.push_back({d, c});
  }
  std::sort(v.begin(), v.end());
  hT.nf = (int) v.size();
  bool monotonic = true;
  for (int i = 0; i < hT.nf; ++i)
  {
    hT.fv[i] = v[i].first; hT.fc[i] = (unsigned char) v[i].second;
    if (i && (v[i].second <= v[i - 1].second || v[i].first == v[i - 1].first)) monotonic = false;
  }
  hT.maxv = hT.fv[hT.nf - 1]; hT.maxcode = hT.fc[hT.nf - 1]; hT.top_ulp = hT.maxv - hT.fv[hT.nf - 2];
  int nnan = 0; for (int c = 0; c < 256; ++c) nnan += hT.is_nan[c];
  printf("ue5m3 decode table: %d finite codes, %d NaN codes, min positive %.9g (2^%g), max %.9g (code 0x%02X), top ulp %g, codes %s\n",
         hT.nf, nnan, hT.fv[1], std::log2(hT.fv[1]), hT.maxv, hT.maxcode, hT.top_ulp,
         monotonic ? "strictly increasing with value" : "NOT monotonic");
  CK(cudaMemcpyToSymbol(cT, &hT, sizeof hT));
}

static std::vector<double> double_inputs()
{
  std::vector<double> xs;
  std::mt19937_64 rng(7);
  for (int i = 0; i + 1 < hT.nf; ++i)
  {
    const double lo = hT.fv[i], hi = hT.fv[i + 1], m = 0.5 * (lo + hi);
    const double c[] = {lo, hi, m, std::nextafter(m, 0.0), std::nextafter(m, 1e300), m * (1 + 0x1p-30), m * (1 - 0x1p-30),
                        m * (1 + 0x1p-26), m * (1 - 0x1p-26), m + 0x1p-60 * m, (double) std::nextafter((float) m, 0.0f),
                        (double) std::nextafter((float) m, 1e30f), std::nextafter(lo, 1e300), std::nextafter(hi, 0.0)};
    for (double x : c) { xs.push_back(x); xs.push_back(-x); }
  }
  const double top[] = {hT.maxv, hT.maxv + hT.top_ulp / 2, std::nextafter(hT.maxv + hT.top_ulp / 2, 0.0),
                        std::nextafter(hT.maxv + hT.top_ulp / 2, 1e300), hT.maxv + hT.top_ulp, 1e10, 1e300, INFINITY, -INFINITY, NAN,
                        0.0, -0.0, 0x1p-1074, 0x1p-200, hT.fv[1] / 2, std::nextafter(hT.fv[1] / 2, 1.0), std::nextafter(hT.fv[1] / 2, 0.0)};
  for (double x : top) xs.push_back(x);
  for (int i = 0; i < 2000000; ++i)
  {
    const double m = std::ldexp(std::uniform_real_distribution<double>(1, 2)(rng), (int) (rng() % 50) - 25);
    xs.push_back((rng() & 1) ? m : -m);
  }
  return xs;
}

int main()
{
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  int rt = 0; CK(cudaRuntimeGetVersion(&rt));
  printf("# %s, CUDA runtime %d\n", p.name, rt);
  unsigned short hdec[3072], *ddec;
  host_decode(hdec);
  CK(cudaMallocManaged(&ddec, sizeof hdec));
  k_decode<<<1, 256>>>(ddec);
  CK(cudaDeviceSynchronize());
  printf("== decoders\n");
  {
    int diff = 0;
    for (int i = 0; i < 3072; ++i) diff += hdec[i] != ddec[i];
    if (diff) { ++g_fail_lines; printf("FAIL       host and device decoders differ in %d of 3072 outputs\n", diff); }
    else printf("ok         host and device decoders agree on all 3072 outputs\n");
  }
  compare_bf16_vs_half("ue5m3 -> bf16 vs ue5m3 -> half", hdec, hdec + 256, 256);
  compare_bf16_vs_half("e4m3 -> bf16 (new) vs e4m3 -> half", hdec + 512, hdec + 1024, 256);
  compare_bf16_vs_half("e5m2 -> bf16 (new) vs e5m2 -> half", hdec + 768, hdec + 1280, 256);
  compare_bf16_vs_half("e2m3 -> bf16 (new) vs e2m3 -> half", hdec + 1536, hdec + 2048, 64);
  compare_bf16_vs_half("e3m2 -> bf16 (new) vs e3m2 -> half", hdec + 1792, hdec + 2304, 64);
  compare_bf16_vs_half("e2m1 -> bf16 (new) vs e2m1 -> half", hdec + 2560, hdec + 2816, 16);
  build_table(hdec);

  Counts* C; CK(cudaMallocManaged(&C, sizeof(Counts)));
  printf("== half -> ue5m3, all 65536 inputs\n");
  memset(C, 0, sizeof *C); k_16bit_all<<<256, 256>>>(C, false); CK(cudaDeviceSynchronize());
  print_counts("half -> ue5m3", "device", C);
  { Counts H{}; Local L{}; for (unsigned u = 0; u < 65536; ++u) check_one(hT, half_bits_to_double((unsigned short) u), HConv{(unsigned short) u}, L, &H); add_local(L, &H); print_counts("half -> ue5m3", "host", &H); }
  printf("== bf16 -> ue5m3, all 65536 inputs\n");
  memset(C, 0, sizeof *C); k_16bit_all<<<256, 256>>>(C, true); CK(cudaDeviceSynchronize());
  print_counts("bf16 -> ue5m3", "device", C);
  { Counts H{}; Local L{}; for (unsigned u = 0; u < 65536; ++u) check_one(hT, bf16_bits_to_double((unsigned short) u), BConv{(unsigned short) u}, L, &H); add_local(L, &H); print_counts("bf16 -> ue5m3", "host", &H); }
  printf("== double -> ue5m3, midpoints, neighbours and random\n");
  {
    std::vector<double> xs = double_inputs();
    double* dx; CK(cudaMalloc(&dx, xs.size() * sizeof(double)));
    CK(cudaMemcpy(dx, xs.data(), xs.size() * sizeof(double), cudaMemcpyHostToDevice));
    memset(C, 0, sizeof *C); k_double_list<<<1024, 256>>>(dx, (int) xs.size(), C); CK(cudaDeviceSynchronize());
    print_counts("double -> ue5m3", "device", C);
    Counts H{}; Local L{}; for (double x : xs) check_one(hT, x, DConv{x}, L, &H); add_local(L, &H); print_counts("double -> ue5m3", "host", &H);
    CK(cudaFree(dx));
  }
  printf("== float -> ue5m3, all 2^32 inputs\n");
  memset(C, 0, sizeof *C); k_float_all<<<46 * 32, 256>>>(C, false); CK(cudaDeviceSynchronize());
  print_counts("float -> ue5m3", "device", C);
  memset(C, 0, sizeof *C); k_float_all<<<46 * 32, 256>>>(C, true); CK(cudaDeviceSynchronize());
  print_counts("float2 -> ue5m3x2 (high lane)", "device", C);
  {
    // host: every float with exponent in [2^-24, 2^20) and both signs, plus every 97th float elsewhere
    Counts H{}; Local L{};
    for (ull u = 0; u < (1ULL << 32); ++u)
    {
      const unsigned e = (unsigned) ((u >> 23) & 0xFF);
      if (!((e >= 127 - 24 && e < 127 + 20) || u % 97 == 0)) continue;
      const float x = bits2f((unsigned) u);
      check_one(hT, (double) x, FConv{x}, L, &H);
    }
    add_local(L, &H);
    print_counts("float -> ue5m3", "host", &H);
  }
  printf("# failing lines: %d\n", g_fail_lines);
  return 0;
}
