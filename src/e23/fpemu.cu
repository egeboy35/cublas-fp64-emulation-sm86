// E23: cuda::fpemu<double> (software FP64 emulation, new in CCCL main) against native IEEE-754 double.
// fpemu_accuracy::high (= def) is documented as correctly rounded with full IEEE-754 range (infinities, NaNs,
// subnormals), so + - * / fma sqrt and the conversions must match native double bit for bit (NaN: any NaN).
// fpemu_accuracy::mid is documented as "up to 1-2 least significant mantissa bits of error" in the normal range.
// Build with -fmad=false so the native reference is not contracted.
#include <cuda/fpemu>
#include <cuda/std/bit>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CK(x)                                                                                    \
  do                                                                                             \
  {                                                                                              \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } \
  } while (0)

using u64 = std::uint64_t;
enum OpId { ADD, SUB, MUL, DIV, FMA, SQRT, TOF32, FROMF32, TOI64, FROMI64, FROMU64, NOPS };
static const char* opname[NOPS] = {"a + b", "a - b", "a * b", "a / b", "fma(a, b, c)", "sqrt(a)", "(float) a",
                                   "fpemu(float)", "(int64) a", "fpemu(int64)", "fpemu(uint64)"};

__host__ __device__ inline u64 dbits(double d) { u64 u; memcpy(&u, &d, 8); return u; }
__host__ __device__ inline double bitsd(u64 u) { double d; memcpy(&d, &u, 8); return d; }

// result of one op for the emulated type E and native double; returns bits (for TOF32: float bits in low word)
template <class E>
__host__ __device__ inline void run_op(int op, double a, double b, double c, u64& got, u64& ref)
{
  const E ea{a}, eb{b}, ec{c};
  switch (op)
  {
    case ADD: got = dbits((double) (ea + eb)); ref = dbits(a + b); break;
    case SUB: got = dbits((double) (ea - eb)); ref = dbits(a - b); break;
    case MUL: got = dbits((double) (ea * eb)); ref = dbits(a * b); break;
    case DIV: got = dbits((double) (ea / eb)); ref = dbits(a / b); break;
    case FMA: got = dbits((double) fma(ea, eb, ec)); ref = dbits(::fma(a, b, c)); break;
    case SQRT: got = dbits((double) sqrt(ea)); ref = dbits(::sqrt(a)); break;
    case TOF32: { float f = (float) ea, r = (float) a; unsigned uf, ur; memcpy(&uf, &f, 4); memcpy(&ur, &r, 4); got = uf; ref = ur; break; }
    case FROMF32: { const float f = (float) a; got = dbits((double) E{f}); ref = dbits((double) f); break; }
    case TOI64:
    {
      // only in-range values (conversion of out-of-range values is undefined in C++)
      if (!(a > -9.2233720368547758e18 && a < 9.2233720368547758e18)) { got = ref = 0; break; }
      got = (u64) (long long) ea; ref = (u64) (long long) a; break;
    }
    case FROMI64: { const long long i = (long long) dbits(a); got = dbits((double) E{i}); ref = dbits((double) i); break; }
    case FROMU64: { const unsigned long long i = (unsigned long long) dbits(b); got = dbits((double) E{i}); ref = dbits((double) i); break; }
    default: got = ref = 0;
  }
}
__host__ __device__ inline bool is_nan_bits(u64 u) { return (u & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL; }
__host__ __device__ inline bool is_nan_f32(u64 u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }

// ulp distance between two finite doubles of the same sign (for the mid accuracy check)
__host__ __device__ inline u64 ulp_dist(u64 x, u64 y)
{
  auto ord = [](u64 u) -> long long { return (u >> 63) ? -(long long) (u & 0x7FFFFFFFFFFFFFFFULL) : (long long) u; };
  const long long d = ord(x) - ord(y);
  return (u64) (d < 0 ? -d : d);
}

struct Res { unsigned long long bad; int first_idx; u64 first_got, first_ref; unsigned long long maxulp; int max_idx; };

template <class E, bool Exact>
__host__ __device__ inline void check(int op, const double* A, const double* B, const double* C, int i, Res* r)
{
  u64 got, ref;
  run_op<E>(op, A[i], B[i], C[i], got, ref);
  bool ok;
  if (op == TOF32) ok = (got == ref) || (is_nan_f32(got) && is_nan_f32(ref));
  else if (op == TOI64) ok = got == ref;
  else ok = (got == ref) || (is_nan_bits(got) && is_nan_bits(ref));
  if (!Exact && !ok && op != TOF32 && op != TOI64)
  {
    // mid accuracy: accept up to 2 ulp when the reference is a normal number
    const u64 ex = (ref >> 52) & 0x7FF;
    const bool normal_ref = ex != 0 && ex != 0x7FF;
    const u64 d = ulp_dist(got, ref);
    if (normal_ref && ((got >> 63) == (ref >> 63)) && d <= 2) ok = true;
    if (normal_ref && ((got >> 63) == (ref >> 63)))
    {
#ifdef __CUDA_ARCH__
      atomicMax(&r->maxulp, (unsigned long long) d);
#else
      if (d > r->maxulp) r->maxulp = d;
#endif
    }
    if (!normal_ref) ok = true; // mid accuracy only promises the normal range
    auto normal = [](double x) { const u64 e = (dbits(x) >> 52) & 0x7FF; return e != 0 && e != 0x7FF; };
    if (!normal(A[i]) || ((op == ADD || op == SUB || op == MUL || op == DIV || op == FMA) && !normal(B[i])) || (op == FMA && !normal(C[i])))
      ok = true;
  }
  if (!ok)
  {
#ifdef __CUDA_ARCH__
    if (atomicAdd(&r->bad, 1ULL) == 0) { r->first_idx = i; r->first_got = got; r->first_ref = ref; }
#else
    if (r->bad++ == 0) { r->first_idx = i; r->first_got = got; r->first_ref = ref; }
#endif
  }
}
template <class E, bool Exact>
__global__ void k_check(int op, const double* A, const double* B, const double* C, int n, Res* r)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) check<E, Exact>(op, A, B, C, i, r);
}

// ------------------------------------------------------------------ inputs
static std::mt19937_64 rng(77);
static double rand_double(int mode)
{
  const u64 r = rng();
  switch (mode)
  {
    case 0: return bitsd(r);                                                          // any bit pattern
    case 1: return bitsd((r & 0x800FFFFFFFFFFFFFULL) | ((u64) (rng() % 3) << 52));   // subnormal or tiny normal
    case 2: return bitsd((r & 0x800FFFFFFFFFFFFFULL) | ((u64) (0x7FC + rng() % 3) << 52)); // near overflow
    case 3: return std::ldexp((double) (int64_t) (r >> 11) / 9007199254740992.0, (int) (rng() % 120) - 60); // moderate
    case 4: { const double s[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, 1.0, -1.0, 1.7976931348623157e308, 2.2250738585072014e-308, 4.9406564584124654e-324,
                                  1.0000000000000002, 0.99999999999999989, 3.0, 0.1, 1e300, 1e-300};
              return s[rng() % 16] * ((rng() & 1) ? 1.0 : -1.0); }
    default: return bitsd(r & 0xFFF0000000000000ULL | (rng() & 1)); // power of two (+1 lsb sometimes)
  }
}

static double ulp_of(double x) { return std::nextafter(std::fabs(x), INFINITY) - std::fabs(x); }

// inputs for one op: random categories plus targeted cases (half-ulp ties for +, exact cancellation for fma, ...)
static void make_inputs(int op, size_t n, std::vector<double>& A, std::vector<double>& B, std::vector<double>& C)
{
  A.resize(n); B.resize(n); C.resize(n);
  for (size_t i = 0; i < n; ++i)
  {
    const int ma = (int) (rng() % 6), mb = (int) (rng() % 6), mc = (int) (rng() % 6);
    A[i] = rand_double(ma); B[i] = rand_double(mb); C[i] = rand_double(mc);
    const int t = (int) (rng() % 8);
    if ((op == ADD || op == SUB) && t < 3)
    {
      // b near a half ulp of a (ties), or b = -a + small (cancellation), or same binade
      const double a = rand_double(3);
      A[i] = a;
      if (t == 0) B[i] = (op == ADD ? 1 : -1) * ulp_of(a) * 0.5 * (rng() & 1 ? 1 : -1) * (rng() % 4 == 0 ? (1 + 0x1p-40) : 1);
      if (t == 1) B[i] = (op == ADD ? -1 : 1) * std::nextafter(a, (rng() & 1) ? INFINITY : -INFINITY);
      if (t == 2) B[i] = std::ldexp(rand_double(3), (int) (rng() % 10)) * ((rng() & 1) ? 1 : -1);
    }
    if (op == FMA && t < 3)
    {
      A[i] = rand_double(3); B[i] = rand_double(3);
      const double p = A[i] * B[i];
      if (t == 0) C[i] = -p;                                  // exact cancellation of the rounded product
      if (t == 1) C[i] = -std::nextafter(p, INFINITY);
      if (t == 2) C[i] = ulp_of(p) * 0.5;                     // tie against the product
    }
    if ((op == MUL || op == DIV) && t < 2)
    {
      // products and quotients that land in the subnormal range or near overflow
      A[i] = std::ldexp(rand_double(3), (t == 0 ? -540 : 520) + (int) (rng() % 30));
      B[i] = std::ldexp(rand_double(3), (t == 0 ? -540 : 520) * (op == MUL ? 1 : -1) + (int) (rng() % 30));
    }
    if (op == SQRT && t < 2) A[i] = std::fabs(A[i]);
    if (op == TOF32 && t < 3)
    {
      // doubles at float midpoints and float subnormal boundaries
      const float f = (float) rand_double(3) * (t == 2 ? 1e-38f : 1.0f);
      const double mid = ((double) f + (double) std::nextafter(f, INFINITY)) / 2;
      A[i] = (t == 0) ? mid : std::nextafter(mid, (rng() & 1) ? INFINITY : -INFINITY);
    }
    if (op == FROMI64 || op == FROMU64)
    {
      // large integers that are not exactly representable, including ties
      u64 v = rng() >> (rng() % 12);
      if (t < 3) v = (v & ~0x7FFULL) | (t == 0 ? 0x400 : t == 1 ? 0x3FF : 0x401);
      A[i] = bitsd(v); B[i] = bitsd(v);
    }
  }
}

template <class E, bool Exact>
static int run_suite(const char* acc)
{
  int fails = 0;
  Res* dres; CK(cudaMallocManaged(&dres, sizeof(Res)));
  for (int op = 0; op < NOPS; ++op)
  {
    if (!Exact && (op == TOF32 || op == TOI64 || op == FROMF32 || op == FROMI64 || op == FROMU64)) continue;
    const size_t n = 4000000;
    std::vector<double> A, B, C;
    make_inputs(op, n, A, B, C);
    double *dA, *dB, *dC;
    CK(cudaMalloc(&dA, n * 8)); CK(cudaMalloc(&dB, n * 8)); CK(cudaMalloc(&dC, n * 8));
    CK(cudaMemcpy(dA, A.data(), n * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dB, B.data(), n * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dC, C.data(), n * 8, cudaMemcpyHostToDevice));
    memset(dres, 0, sizeof(Res));
    k_check<E, Exact><<<1024, 256>>>(op, dA, dB, dC, (int) n, dres);
    CK(cudaDeviceSynchronize());
    Res h{};
    for (size_t i = 0; i < n; i += 4) check<E, Exact>(op, A.data(), B.data(), C.data(), (int) i, &h);
    for (int side = 0; side < 2; ++side)
    {
      const Res& r = side ? h : *dres;
      const size_t tested = side ? (n + 3) / 4 : n;
      if (r.bad)
      {
        ++fails;
        const int i = r.first_idx;
        printf("FAIL %-4s %-6s %-14s %llu of %zu wrong; first a=%.17g b=%.17g c=%.17g: got 0x%016llX (%.17g) expected 0x%016llX (%.17g)%s\n",
               acc, side ? "host" : "device", opname[op], r.bad, tested, A[i], B[i], C[i], (unsigned long long) r.first_got,
               op == TOF32 || op == TOI64 ? 0.0 : bitsd(r.first_got), (unsigned long long) r.first_ref,
               op == TOF32 || op == TOI64 ? 0.0 : bitsd(r.first_ref), Exact ? "" : " (beyond 2 ulp)");
      }
      else
      {
        printf("ok   %-4s %-6s %-14s %zu cases%s", acc, side ? "host" : "device", opname[op], tested, Exact ? " bit-exact\n" : "");
        if (!Exact) printf(", max error %llu ulp\n", r.maxulp);
      }
    }
    fflush(stdout);
    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC));
  }
  CK(cudaFree(dres));
  return fails;
}

int main()
{
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s, CCCL %d\n", p.name, (int) CCCL_VERSION);
  int f = 0;
  printf("== fp64emu (accuracy def = high): must be bit-exact\n");
  f += run_suite<cuda::fp64emu, true>("high");
  printf("== fp64emu_mid: documented up to 1-2 ulp in the normal range\n");
  f += run_suite<cuda::fp64emu_mid, false>("mid");
  printf("# failing lines: %d\n", f);
  return 0;
}
