// E20: intrinsics whose implementation changed in CUDA 13.5 (inline PTX replaced by compiler builtins):
// __funnelshift_l/lc/r/rc, __dp4a, __dp2a_lo/hi, __ldg overloads, __activemask.
// Each is checked against a plain C++ reference with run-time arguments and with compile-time constant arguments
// (so the compiler's constant folding of the new builtins is exercised too).
#include <cuda_runtime.h>

#include <cstdint>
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

// ------------------------------------------------------------------ references (documented semantics)
// __funnelshift_l: shift hi:lo left by (shift & 31), return the most significant 32 bits
// __funnelshift_lc: shift hi:lo left by min(shift, 32), return the most significant 32 bits
// __funnelshift_r: shift hi:lo right by (shift & 31), return the least significant 32 bits
// __funnelshift_rc: shift hi:lo right by min(shift, 32), return the least significant 32 bits
__host__ __device__ inline unsigned ref_fsl(unsigned lo, unsigned hi, unsigned s, bool clamp)
{
  const ull v = ((ull) hi << 32) | lo;
  const unsigned k = clamp ? (s > 32 ? 32 : s) : (s & 31);
  return (unsigned) ((v << k) >> 32);
}
__host__ __device__ inline unsigned ref_fsr(unsigned lo, unsigned hi, unsigned s, bool clamp)
{
  const ull v = ((ull) hi << 32) | lo;
  const unsigned k = clamp ? (s > 32 ? 32 : s) : (s & 31);
  return (unsigned) (v >> k);
}
__host__ __device__ inline int ref_dp4a_s(int a, int b, int c)
{
  unsigned acc = (unsigned) c;
  for (int i = 0; i < 4; ++i) acc += (unsigned) ((int) (signed char) (a >> (8 * i)) * (int) (signed char) (b >> (8 * i)));
  return (int) acc;
}
__host__ __device__ inline unsigned ref_dp4a_u(unsigned a, unsigned b, unsigned c)
{
  unsigned acc = c;
  for (int i = 0; i < 4; ++i) acc += ((a >> (8 * i)) & 0xFF) * ((b >> (8 * i)) & 0xFF);
  return acc;
}
// __dp2a: two 16-bit values of a times two bytes of b (lo: bytes 0,1; hi: bytes 2,3), plus c
__host__ __device__ inline int ref_dp2a_s(int a, int b, int c, bool hi)
{
  const int off = hi ? 2 : 0;
  unsigned acc = (unsigned) c;
  for (int i = 0; i < 2; ++i) acc += (unsigned) ((int) (short) (a >> (16 * i)) * (int) (signed char) (b >> (8 * (i + off))));
  return (int) acc;
}
__host__ __device__ inline unsigned ref_dp2a_u(unsigned a, unsigned b, unsigned c, bool hi)
{
  const int off = hi ? 2 : 0;
  unsigned acc = c;
  for (int i = 0; i < 2; ++i) acc += ((a >> (16 * i)) & 0xFFFF) * ((b >> (8 * (i + off))) & 0xFF);
  return acc;
}

// ------------------------------------------------------------------ run-time arguments
struct Fail { ull n; unsigned a, b, c; unsigned got, exp; int which; };
__device__ void rec(Fail* f, int which, unsigned a, unsigned b, unsigned c, unsigned got, unsigned exp)
{
  if (atomicAdd(&f->n, 1ULL) == 0) { f->which = which; f->a = a; f->b = b; f->c = c; f->got = got; f->exp = exp; }
}
__device__ inline ull mix(ull z)
{
  z += 0x9E3779B97F4A7C15ULL; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
__global__ void k_runtime(Fail* f, ull iters_per_thread, const unsigned* special, int nspecial)
{
  const ull t = (ull) blockIdx.x * blockDim.x + threadIdx.x;
  for (ull it = 0; it < iters_per_thread; ++it)
  {
    const ull r1 = mix(t * 0x10000ULL + it), r2 = mix(r1);
    unsigned a = (unsigned) r1, b = (unsigned) (r1 >> 32), c = (unsigned) r2;
    // mix in special values (0, 1, max, sign bits, byte extremes)
    if ((r2 >> 32) % 4 == 0) a = special[(r2 >> 40) % nspecial];
    if ((r2 >> 32) % 4 == 1) b = special[(r2 >> 48) % nspecial];
    unsigned s = (unsigned) (r2 >> 56);              // 0..255
    if ((r2 >> 34) % 8 == 0) s = c;                  // full 32-bit shift amounts sometimes
    if (__funnelshift_l(a, b, s) != ref_fsl(a, b, s, false)) rec(f, 0, a, b, s, __funnelshift_l(a, b, s), ref_fsl(a, b, s, false));
    if (__funnelshift_lc(a, b, s) != ref_fsl(a, b, s, true)) rec(f, 1, a, b, s, __funnelshift_lc(a, b, s), ref_fsl(a, b, s, true));
    if (__funnelshift_r(a, b, s) != ref_fsr(a, b, s, false)) rec(f, 2, a, b, s, __funnelshift_r(a, b, s), ref_fsr(a, b, s, false));
    if (__funnelshift_rc(a, b, s) != ref_fsr(a, b, s, true)) rec(f, 3, a, b, s, __funnelshift_rc(a, b, s), ref_fsr(a, b, s, true));
    if ((unsigned) __dp4a((int) a, (int) b, (int) c) != (unsigned) ref_dp4a_s((int) a, (int) b, (int) c)) rec(f, 4, a, b, c, (unsigned) __dp4a((int) a, (int) b, (int) c), (unsigned) ref_dp4a_s((int) a, (int) b, (int) c));
    if (__dp4a(a, b, c) != ref_dp4a_u(a, b, c)) rec(f, 5, a, b, c, __dp4a(a, b, c), ref_dp4a_u(a, b, c));
    if ((unsigned) __dp2a_lo((int) a, (int) b, (int) c) != (unsigned) ref_dp2a_s((int) a, (int) b, (int) c, false)) rec(f, 6, a, b, c, (unsigned) __dp2a_lo((int) a, (int) b, (int) c), (unsigned) ref_dp2a_s((int) a, (int) b, (int) c, false));
    if (__dp2a_lo(a, b, c) != ref_dp2a_u(a, b, c, false)) rec(f, 7, a, b, c, __dp2a_lo(a, b, c), ref_dp2a_u(a, b, c, false));
    if ((unsigned) __dp2a_hi((int) a, (int) b, (int) c) != (unsigned) ref_dp2a_s((int) a, (int) b, (int) c, true)) rec(f, 8, a, b, c, (unsigned) __dp2a_hi((int) a, (int) b, (int) c), (unsigned) ref_dp2a_s((int) a, (int) b, (int) c, true));
    if (__dp2a_hi(a, b, c) != ref_dp2a_u(a, b, c, true)) rec(f, 9, a, b, c, __dp2a_hi(a, b, c), ref_dp2a_u(a, b, c, true));
    // vector overloads must agree with the scalar ones
    char4 ca, cb; uchar4 ua, ub; short2 sa; ushort2 usa;
    memcpy(&ca, &a, 4); memcpy(&cb, &b, 4); memcpy(&ua, &a, 4); memcpy(&ub, &b, 4); memcpy(&sa, &a, 4); memcpy(&usa, &a, 4);
    if ((unsigned) __dp4a(ca, cb, (int) c) != (unsigned) ref_dp4a_s((int) a, (int) b, (int) c)) rec(f, 10, a, b, c, (unsigned) __dp4a(ca, cb, (int) c), (unsigned) ref_dp4a_s((int) a, (int) b, (int) c));
    if (__dp4a(ua, ub, c) != ref_dp4a_u(a, b, c)) rec(f, 11, a, b, c, __dp4a(ua, ub, c), ref_dp4a_u(a, b, c));
    if ((unsigned) __dp2a_lo(sa, cb, (int) c) != (unsigned) ref_dp2a_s((int) a, (int) b, (int) c, false)) rec(f, 12, a, b, c, (unsigned) __dp2a_lo(sa, cb, (int) c), (unsigned) ref_dp2a_s((int) a, (int) b, (int) c, false));
    if (__dp2a_hi(usa, ub, c) != ref_dp2a_u(a, b, c, true)) rec(f, 13, a, b, c, __dp2a_hi(usa, ub, c), ref_dp2a_u(a, b, c, true));
  }
}

// ------------------------------------------------------------------ compile-time constant arguments
#define CASES(X)                                                                                         \
  X(0, 0x89ABCDEFu, 0x01234567u, 0u) X(1, 0x89ABCDEFu, 0x01234567u, 1u) X(2, 0x89ABCDEFu, 0x01234567u, 4u)   \
  X(3, 0x89ABCDEFu, 0x01234567u, 31u) X(4, 0x89ABCDEFu, 0x01234567u, 32u) X(5, 0x89ABCDEFu, 0x01234567u, 33u) \
  X(6, 0x89ABCDEFu, 0x01234567u, 63u) X(7, 0x89ABCDEFu, 0x01234567u, 64u) X(8, 0x89ABCDEFu, 0x01234567u, 65u) \
  X(9, 0x89ABCDEFu, 0x01234567u, 255u) X(10, 0x89ABCDEFu, 0x01234567u, 256u)                               \
  X(11, 0x89ABCDEFu, 0x01234567u, 0x7FFFFFFFu) X(12, 0x89ABCDEFu, 0x01234567u, 0x80000000u)                 \
  X(13, 0x89ABCDEFu, 0x01234567u, 0xFFFFFFFFu) X(14, 0xFFFFFFFFu, 0x00000000u, 31u)                         \
  X(15, 0x00000000u, 0xFFFFFFFFu, 31u) X(16, 0x80000000u, 0x00000001u, 1u) X(17, 0x80808080u, 0x7F7F7F7Fu, 7u) \
  X(18, 0xFFFFFFFFu, 0xFFFFFFFFu, 32u) X(19, 0x00000001u, 0x80000000u, 0xFFFFFFE1u)                          \
  X(20, 0x7FFF8000u, 0x807F80FFu, 16u) X(21, 0x80018001u, 0xFF01FF01u, 40u)

#define DEV_CASE(I, A, B, S)                                                                            \
  out[(I) * 14 + 0] = __funnelshift_l(A, B, S);  out[(I) * 14 + 1] = __funnelshift_lc(A, B, S);         \
  out[(I) * 14 + 2] = __funnelshift_r(A, B, S);  out[(I) * 14 + 3] = __funnelshift_rc(A, B, S);         \
  out[(I) * 14 + 4] = (unsigned) __dp4a((int) (A), (int) (B), (int) (S));                               \
  out[(I) * 14 + 5] = __dp4a((unsigned) (A), (unsigned) (B), (unsigned) (S));                           \
  out[(I) * 14 + 6] = (unsigned) __dp2a_lo((int) (A), (int) (B), (int) (S));                            \
  out[(I) * 14 + 7] = __dp2a_lo((unsigned) (A), (unsigned) (B), (unsigned) (S));                        \
  out[(I) * 14 + 8] = (unsigned) __dp2a_hi((int) (A), (int) (B), (int) (S));                            \
  out[(I) * 14 + 9] = __dp2a_hi((unsigned) (A), (unsigned) (B), (unsigned) (S));                        \
  out[(I) * 14 + 10] = __funnelshift_l(A, B, sv); out[(I) * 14 + 11] = __funnelshift_lc(A, B, sv);      \
  out[(I) * 14 + 12] = __funnelshift_r(A, B, sv); out[(I) * 14 + 13] = __funnelshift_rc(A, B, sv);
// sv is a run-time copy of S (stored in memory) so the same case is also evaluated without folding
#define DEV_CASE_SV(I, A, B, S) { const unsigned sv = svals[I]; DEV_CASE(I, A, B, S) }
#define SVAL(I, A, B, S) S,
__global__ void k_const(unsigned* out, const unsigned* svals) { CASES(DEV_CASE_SV) }

static const unsigned kA[] = {
#define AV(I, A, B, S) A,
  CASES(AV)
#undef AV
};
static const unsigned kB[] = {
#define BV(I, A, B, S) B,
  CASES(BV)
#undef BV
};
static const unsigned kS[] = {CASES(SVAL)};
static const int kN = sizeof(kS) / sizeof(kS[0]);

// ------------------------------------------------------------------ __ldg overloads and __activemask
template <class T>
__global__ void k_ldg(const T* in, T* out, int n)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __ldg(in + i);
}
template <class T>
bool check_ldg(const char* name)
{
  const int n = 4099;
  std::vector<unsigned char> h(n * sizeof(T));
  std::mt19937 rng(5);
  for (auto& c : h) c = (unsigned char) rng();
  T *din, *dout;
  CK(cudaMalloc(&din, n * sizeof(T))); CK(cudaMalloc(&dout, n * sizeof(T)));
  CK(cudaMemcpy(din, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  CK(cudaMemset(dout, 0, n * sizeof(T)));
  k_ldg<T><<<(n + 127) / 128, 128>>>(din, dout, n);
  CK(cudaDeviceSynchronize());
  std::vector<unsigned char> g(n * sizeof(T));
  CK(cudaMemcpy(g.data(), dout, n * sizeof(T), cudaMemcpyDeviceToHost));
  CK(cudaFree(din)); CK(cudaFree(dout));
  const bool ok = memcmp(g.data(), h.data(), g.size()) == 0;
  if (!ok) printf("FAIL __ldg(%s) returned different bytes\n", name);
  return ok;
}
__global__ void k_activemask(unsigned* out)
{
  const int lane = threadIdx.x & 31;
  unsigned m = 0;
  if (lane % 3 == 0) m = __activemask();       // lanes 0,3,...,30 together (if the compiler keeps them converged)
  else if (lane < 8) m = __activemask();
  else m = __activemask();
  out[threadIdx.x] = m;
}

int main()
{
  int rt = 0; CK(cudaRuntimeGetVersion(&rt));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s, runtime %d, built with nvcc %d.%d\n", p.name, rt, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
  static const char* names[] = {"__funnelshift_l", "__funnelshift_lc", "__funnelshift_r", "__funnelshift_rc", "__dp4a(int)",
                                "__dp4a(unsigned)", "__dp2a_lo(int)", "__dp2a_lo(unsigned)", "__dp2a_hi(int)", "__dp2a_hi(unsigned)",
                                "__dp4a(char4)", "__dp4a(uchar4)", "__dp2a_lo(short2,char4)", "__dp2a_hi(ushort2,uchar4)"};
  int fails = 0;
  // run-time arguments
  {
    const unsigned special[] = {0u, 1u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 0x80808080u, 0x7F7F7F7Fu, 0xFF00FF00u, 0x00FF00FFu,
                                0x80007FFFu, 0x7FFF8000u, 0x01010101u, 0xFEFEFEFEu, 0x00008000u, 0x80000001u};
    unsigned* dsp; CK(cudaMalloc(&dsp, sizeof special)); CK(cudaMemcpy(dsp, special, sizeof special, cudaMemcpyHostToDevice));
    Fail* f; CK(cudaMallocManaged(&f, sizeof(Fail))); memset(f, 0, sizeof(Fail));
    const ull threads = 46ULL * 32 * 256, iters = 2000;
    k_runtime<<<46 * 32, 256>>>(f, iters, dsp, (int) (sizeof special / sizeof special[0]));
    CK(cudaDeviceSynchronize());
    if (f->n) { ++fails; printf("FAIL run-time args: %llu mismatches; first %s(0x%08X, 0x%08X, 0x%08X) = 0x%08X, expected 0x%08X\n", f->n, names[f->which], f->a, f->b, f->c, f->got, f->exp); }
    else printf("ok   run-time args: %llu random/special argument sets x 14 intrinsics match the reference\n", threads * iters);
  }
  // compile-time constant arguments
  {
    unsigned *out, *sv;
    CK(cudaMallocManaged(&out, kN * 14 * sizeof(unsigned)));
    CK(cudaMalloc(&sv, kN * sizeof(unsigned)));
    CK(cudaMemcpy(sv, kS, kN * sizeof(unsigned), cudaMemcpyHostToDevice));
    k_const<<<1, 1>>>(out, sv);
    CK(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < kN; ++i)
    {
      const unsigned a = kA[i], b = kB[i], s = kS[i];
      const unsigned exp[14] = {ref_fsl(a, b, s, false), ref_fsl(a, b, s, true), ref_fsr(a, b, s, false), ref_fsr(a, b, s, true),
                                (unsigned) ref_dp4a_s((int) a, (int) b, (int) s), ref_dp4a_u(a, b, s),
                                (unsigned) ref_dp2a_s((int) a, (int) b, (int) s, false), ref_dp2a_u(a, b, s, false),
                                (unsigned) ref_dp2a_s((int) a, (int) b, (int) s, true), ref_dp2a_u(a, b, s, true),
                                ref_fsl(a, b, s, false), ref_fsl(a, b, s, true), ref_fsr(a, b, s, false), ref_fsr(a, b, s, true)};
      for (int j = 0; j < 14; ++j)
      {
        if (out[i * 14 + j] != exp[j])
        {
          ++bad;
          printf("FAIL %s %s(0x%08X, 0x%08X, %u) = 0x%08X, expected 0x%08X\n", j < 10 ? "constant" : "run-time shift",
                 names[j < 10 ? j : j - 10], a, b, s, out[i * 14 + j], exp[j]);
        }
      }
    }
    if (bad) ++fails;
    else printf("ok   %d constant-argument cases x 10 intrinsics (and the same shifts at run time) match the reference\n", kN);
  }
  // __ldg overloads
  {
    bool ok = true;
    ok &= check_ldg<char>("char"); ok &= check_ldg<signed char>("signed char"); ok &= check_ldg<short>("short");
    ok &= check_ldg<int>("int"); ok &= check_ldg<long long>("long long"); ok &= check_ldg<char2>("char2");
    ok &= check_ldg<char4>("char4"); ok &= check_ldg<short2>("short2"); ok &= check_ldg<short4>("short4");
    ok &= check_ldg<int2>("int2"); ok &= check_ldg<int4>("int4"); ok &= check_ldg<longlong2>("longlong2");
    ok &= check_ldg<unsigned char>("uchar"); ok &= check_ldg<unsigned short>("ushort"); ok &= check_ldg<unsigned>("uint");
    ok &= check_ldg<ull>("ull"); ok &= check_ldg<uchar2>("uchar2"); ok &= check_ldg<uchar4>("uchar4");
    ok &= check_ldg<ushort2>("ushort2"); ok &= check_ldg<ushort4>("ushort4"); ok &= check_ldg<uint2>("uint2");
    ok &= check_ldg<uint4>("uint4"); ok &= check_ldg<ulonglong2>("ulonglong2"); ok &= check_ldg<float>("float");
    ok &= check_ldg<float2>("float2"); ok &= check_ldg<float4>("float4"); ok &= check_ldg<double>("double");
    ok &= check_ldg<double2>("double2"); ok &= check_ldg<long>("long"); ok &= check_ldg<unsigned long>("ulong");
    if (!ok) ++fails;
    else printf("ok   __ldg: 30 overloads return the stored bytes\n");
  }
  // __activemask: lanes in one branch must see themselves in the mask, and the mask must be a subset of the warp
  {
    unsigned* out; CK(cudaMallocManaged(&out, 64 * sizeof(unsigned)));
    k_activemask<<<1, 64>>>(out);
    CK(cudaDeviceSynchronize());
    int bad = 0;
    for (int t = 0; t < 64; ++t) if (!(out[t] & (1u << (t & 31)))) ++bad;
    printf("%s __activemask: %d of 64 lanes missing from their own mask (lane 0 mask 0x%08X, lane 1 0x%08X, lane 9 0x%08X)\n",
           bad ? "FAIL" : "ok  ", bad, out[0], out[1], out[9]);
    if (bad) ++fails;
  }
  printf("# failing groups: %d\n", fails);
  return 0;
}
