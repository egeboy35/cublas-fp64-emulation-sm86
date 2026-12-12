// E24: conversions of cuda::fpemu<double> (packed high/mid/low, unpacked high/mid/low) against IEEE-754 double.
// A result defined by the C++/IEEE conversion must match exactly (NaN: any NaN). mid/low packed are documented for
// the normal range only, so only zero/normal inputs and results are checked for them. Where no result is defined
// (NaN or out-of-range to integer) the device output is compared with the native CUDA intrinsic, as "edge" only.
#include <cuda/fpemu>
#include <cuda/std/bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using u64 = std::uint64_t;
using u32 = std::uint32_t;
constexpr int NOPS = 25;
// 0..15 __double2{int,uint,ll,ull}_{rn,rz,ru,rd}, 16 __double2float, 17 (float), 18 (int), 19 (long long),
// 20 E(float), 21 E(int32), 22 E(uint32), 23 E(int64), 24 E(uint64)
static const char* tn[4] = {"int", "uint", "ll", "ull"};
static const char* rn[4] = {"rn", "rz", "ru", "rd"};
static const char* on[9] = {"__double2float", "(float) e", "(int) e", "(long long) e", "E(float)",
                            "E(int32)",       "E(uint32)", "E(int64)", "E(uint64)"};

__host__ __device__ inline double dbl(u64 b) { return cuda::std::bit_cast<double>(b); }
__host__ __device__ inline u64 bits(double d) { return cuda::std::bit_cast<u64>(d); }
__host__ __device__ inline u64 fbits(float f) { return cuda::std::bit_cast<u32>(f); }
__host__ __device__ inline float flt(u64 b) { return cuda::std::bit_cast<float>((u32) b); }

#define CVT4(k, T, NS, CAST, v)                       \
  case k:                                             \
    return (CAST) NS __double2##T##_rn(v);            \
  case k + 1:                                         \
    return (CAST) NS __double2##T##_rz(v);            \
  case k + 2:                                         \
    return (CAST) NS __double2##T##_ru(v);            \
  case k + 3:                                         \
    return (CAST) NS __double2##T##_rd(v);

template <class E, bool Packed>
__host__ __device__ u64 emu(int op, u64 in)
{
  if (op < 20)
  {
    const E e(dbl(in));
    if constexpr (Packed)
    {
      switch (op)
      {
        CVT4(0, int, cuda::, u32, e)
        CVT4(4, uint, cuda::, u32, e)
        CVT4(8, ll, cuda::, u64, e)
        CVT4(12, ull, cuda::, u64, e)
      }
    }
    switch (op)
    {
      case 16:
        return fbits(cuda::__double2float(e));
      case 17:
        return fbits((float) e);
      case 18:
        return (u32) (int) e;
      case 19:
        return (u64) (long long) e;
    }
    return 0;
  }
  switch (op)
  {
    case 20:
      return bits((double) E(flt(in)));
    case 21:
      return bits((double) E((std::int32_t) in));
    case 22:
      return bits((double) E((u32) in));
    case 23:
      return bits((double) E((std::int64_t) in));
    default:
      return bits((double) E((u64) in));
  }
}

__device__ u64 native(int op, u64 in)
{
  const double x = dbl(in);
  switch (op)
  {
    CVT4(0, int, ::, u32, x)
    CVT4(4, uint, ::, u32, x)
    CVT4(8, ll, ::, u64, x)
    CVT4(12, ull, ::, u64, x)
    case 16:
    case 17:
      return fbits(__double2float_rn(x));
    case 18:
      return (u32) __double2int_rz(x);
    case 19:
      return (u64) __double2ll_rz(x);
    case 20:
      return bits((double) flt(in));
    case 21:
      return bits(__int2double_rn((int) in));
    case 22:
      return bits(__uint2double_rn((u32) in));
    case 23:
      return bits(__ll2double_rn((long long) in));
    default:
      return bits(__ull2double_rn(in));
  }
}

template <class E, bool Packed>
__global__ void k(int op, const u64* in, u64* e, u64* nat, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    e[i]   = emu<E, Packed>(op, in[i]);
    nat[i] = native(op, in[i]);
  }
}

// expected result; false when the conversion has no defined result. dom: input/result in [zero or normal]
static bool ref(int op, u64 in, u64& out, bool& isnan_out, bool& dom)
{
  const double x = dbl(in);
  isnan_out      = false;
  dom            = x == 0 || std::isnormal(x);
  if (op < 16 || op == 18 || op == 19)
  {
    const int t = op < 16 ? op / 4 : (op == 18 ? 0 : 2), m = op < 16 ? op % 4 : 1;
    if (!std::isfinite(x))
    {
      return false;
    }
    const double r = m == 0 ? std::nearbyint(x) : m == 1 ? std::trunc(x) : m == 2 ? std::ceil(x) : std::floor(x);
    switch (t)
    {
      case 0:
        if (r < -2147483648.0 || r > 2147483647.0) return false;
        out = (u32) (std::int32_t) r;
        return true;
      case 1:
        if (r < 0 || r > 4294967295.0) return false;
        out = (u32) r;
        return true;
      case 2:
        if (r < -0x1p63 || r >= 0x1p63) return false;
        out = (u64) (std::int64_t) r;
        return true;
      default:
        if (r < 0 || r >= 0x1p64) return false;
        out = (u64) r;
        return true;
    }
  }
  if (op <= 17)
  {
    const float f = (float) x;
    isnan_out     = std::isnan(f);
    dom           = dom && (f == 0 || std::isnormal(f));
    out           = fbits(f);
    return true;
  }
  dom = true;
  double d;
  switch (op)
  {
    case 20:
      d   = (double) flt(in);
      dom = flt(in) == 0 || std::isnormal(flt(in));
      break;
    case 21: d = (double) (std::int32_t) in; break;
    case 22: d = (double) (u32) in; break;
    case 23: d = (double) (std::int64_t) in; break;
    default: d = (double) in; break;
  }
  isnan_out = std::isnan(d);
  out       = bits(d);
  return true;
}

static bool is_nan_result(int op, u64 v) { return op <= 17 ? std::isnan(flt(v)) : op >= 20 && std::isnan(dbl(v)); }

static std::mt19937_64 rng(2024);
static u64 gen(int op)
{
  const u64 r = rng();
  if (op == 20) // float bits
  {
    return (r & 3) ? (u32) (r >> 8) : fbits((float) (std::ldexp(1.0 + (double) (r >> 40) / 0x1p24, (int) (r >> 2 & 255) - 150)));
  }
  if (op >= 21) // integers: random length, sign, and ties for |x| > 2^53
  {
    const int len = (int) (r % 65);
    u64 v         = len == 64 ? rng() : (rng() & ((1ull << len) - 1));
    if ((r >> 8 & 3) == 0 && len > 54)
    {
      v = (v & ~((1ull << (len - 53)) - 1)) | (1ull << (len - 54)); // exactly halfway
    }
    return (r >> 16 & 1) ? (u64) (-(std::int64_t) v) : v;
  }
  switch (r & 7)
  {
    case 0:
      return rng(); // any bit pattern
    case 1:
    case 2:
    { // log-uniform up to 2^66, half-integers and neighbours
      const double m = std::ldexp(1.0 + (double) (rng() >> 11) / 0x1p53, (int) (rng() % 67));
      double v       = std::floor(m) + ((r >> 3) % 3 == 0 ? 0.5 : 0.0);
      const int nb   = (int) ((r >> 5) % 5) - 2;
      for (int i = 0; i < (nb < 0 ? -nb : nb); ++i) v = std::nextafter(v, nb < 0 ? 0.0 : INFINITY);
      return bits((r >> 9 & 1) ? -v : v);
    }
    case 3:
    { // integer type boundaries
      static const double b[] = {0, 0.5, 1, 0x1p31, 0x1p32, 0x1p53, 0x1p63, 0x1p64, 2147483647.0, 4294967295.0};
      double v = b[(r >> 3) % 10];
      for (int i = 0, s = (int) ((r >> 8) % 7) - 3; i < (s < 0 ? -s : s); ++i)
        v = std::nextafter(v, s < 0 ? -INFINITY : INFINITY);
      return bits((r >> 12 & 1) ? -v : v);
    }
    case 4:
    { // float range: around FLT_MAX, FLT_MIN, float subnormals, halfway between floats
      const int ex = (int) ((r >> 3) % 300) - 160;
      double v     = std::ldexp(1.0 + (double) (rng() >> 40) / 0x1p24 + ((r >> 12 & 1) ? 0x1p-24 : 0.0), ex);
      return bits((r >> 13 & 1) ? -v : v);
    }
    default:
      return bits(std::ldexp((double) (rng() >> 11) / 0x1p53, (int) (rng() % 2100) - 1074)) ^ ((r >> 3 & 1) << 63);
  }
}

static int fails = 0;

template <class E, bool Packed, bool NormalOnly>
void run(const char* name, int ndev, int nhost)
{
  int nbug = 0;
  char edges[2048] = "";
  for (int op = 0; op < NOPS; ++op)
  {
    if (!Packed && op < 16)
    {
      continue;
    }
    std::vector<u64> in(ndev), e(ndev), nat(ndev);
    for (auto& v : in) v = gen(op);
    u64 *din, *de, *dn;
    cudaMalloc(&din, ndev * 8), cudaMalloc(&de, ndev * 8), cudaMalloc(&dn, ndev * 8);
    cudaMemcpy(din, in.data(), ndev * 8, cudaMemcpyHostToDevice);
    k<E, Packed><<<1024, 256>>>(op, din, de, dn, ndev);
    cudaMemcpy(e.data(), de, ndev * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(nat.data(), dn, ndev * 8, cudaMemcpyDeviceToHost);
    cudaFree(din), cudaFree(de), cudaFree(dn);
    long bug = 0, edge = 0;
    u64 bin = 0, bgot = 0, bwant = 0, ein = 0, egot = 0, enat = 0;
    bool bhost = false;
    for (int i = 0; i < ndev + nhost; ++i)
    {
      const bool host = i >= ndev;
      const u64 x     = host ? in[i - ndev] : in[i];
      const u64 got   = host ? emu<E, Packed>(op, x) : e[i];
      u64 want;
      bool wnan, dom;
      const bool defined = ref(op, x, want, wnan, dom);
      if (defined && (!NormalOnly || dom))
      {
        const bool ok = wnan ? is_nan_result(op, got) : got == want;
        if (!ok && bug++ == 0) bin = x, bgot = got, bwant = want, bhost = host;
      }
      else if (!host && !defined && got != nat[i] && !(op == 18 || op == 19))
      {
        if (edge++ == 0) ein = x, egot = got, enat = nat[i];
      }
    }
    char opname[32];
    snprintf(opname, sizeof opname, "%s", op < 16 ? "" : on[op - 16]);
    if (op < 16) snprintf(opname, sizeof opname, "__double2%s_%s", tn[op / 4], rn[op % 4]);
    if (bug)
    {
      ++nbug, ++fails;
      printf("FAIL %-6s %-18s %ld wrong (%s), first in=%016llx (%.17g) got=%016llx want=%016llx\n", name, opname, bug,
             bhost ? "host" : "device", (unsigned long long) bin, dbl(bin), (unsigned long long) bgot,
             (unsigned long long) bwant);
    }
    if (edge)
    {
      char s[160];
      snprintf(s, sizeof s, " %s:%ld[in %.6g emu %llx native %llx]", opname, edge, dbl(ein), (unsigned long long) egot,
               (unsigned long long) enat);
      if (strlen(edges) + strlen(s) < sizeof edges) strcat(edges, s);
    }
  }
  printf("%s %-6s defined results: %d ops wrong%s%s\n", nbug ? "FAIL" : "ok  ", name, nbug,
         edges[0] ? "; undefined-result inputs differ from native:" : "", edges);
}

int main()
{
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  printf("# %s, CCCL %d\n", p.name, CCCL_VERSION);
  const int nd = 2000000, nh = 200000;
  run<cuda::fp64emu, true, false>("high", nd, nh);
  run<cuda::fp64emu_mid, true, true>("mid", nd, nh);
  run<cuda::fp64emu_low, true, true>("low", nd, nh);
  run<cuda::fpemu_unpacked<double, cuda::fpemu_accuracy::high>, false, false>("u-high", nd, nh);
  run<cuda::fpemu_unpacked<double, cuda::fpemu_accuracy::mid>, false, false>("u-mid", nd, nh);
  run<cuda::fpemu_unpacked<double, cuda::fpemu_accuracy::low>, false, false>("u-low", nd, nh);
  printf("# failing (type, op) pairs: %d\n", fails);
  return fails != 0;
}
