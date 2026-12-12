// E28: cuda::fp64_custom<E, M> (fptool) rounding against its documented semantics (fptool_custom.rst):
// round-to-nearest-even to M mantissa bits, values too large for the reduced exponent become +-inf, too small become
// +-0 (no subnormals), NaN/inf pass through. The reduction is observed as x + 0 (both operands and the result are
// reduced). Formats with native counterparts (5,10)=half, (8,7)=bf16, (8,23)=float are also checked against the
// native conversions in their normal range. Host and device.
#include <cuda/fptool>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

template <int E, int M>
__host__ __device__ double reduce_impl(double x)
{
  return static_cast<double>(cuda::fp64_custom<E, M>{x} * cuda::fp64_custom<E, M>{1.0}); // x * 1 keeps the sign of 0
}

template <int E, int M>
__global__ void k(const double* in, double* out, double* nat, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    out[i] = reduce_impl<E, M>(in[i]);
    if constexpr (E == 5 && M == 10) nat[i] = (double) __half2float(__double2half(in[i]));
    else if constexpr (E == 8 && M == 7) nat[i] = (double) __bfloat162float(__double2bfloat16(in[i]));
    else if constexpr (E == 8 && M == 23) nat[i] = (double) (float) in[i];
    else nat[i] = 0;
  }
}

// the documented semantics; overflow_after_rounding: what a value that rounds up past the largest finite becomes
static double ref(double x, int E, int M)
{
  if (std::isnan(x) || std::isinf(x) || x == 0) return x;
  const int bias = (1 << (E - 1)) - 1, emax = bias, emin = 1 - bias;
  const int e = std::ilogb(x);
  if (E < 11 && e > emax) return std::copysign(INFINITY, x);
  if (E < 11 && e < emin) return std::copysign(0.0, x);
  // round-to-nearest-even on the bit pattern, so with M = 0 a tie goes to the even exponent, as documented
  unsigned long long b;
  std::memcpy(&b, &x, 8);
  const int sh = 52 - M;
  if (sh > 0)
  {
    const unsigned long long rem = b & ((1ull << sh) - 1), half = 1ull << (sh - 1);
    b >>= sh;
    if (rem > half || (rem == half && (b & 1))) ++b;
    b <<= sh;
  }
  double y;
  std::memcpy(&y, &b, 8);
  if (E < 11 && std::ilogb(y) > emax) return std::copysign(INFINITY, x); // rounded past the largest finite: IEEE gives inf
  return y;
}

static std::mt19937_64 rng(5);
static double u01() { return (double) (rng() >> 11) / 0x1p53; }

static std::vector<double> inputs(int E, int M, int n)
{
  const int bias = (1 << (E - 1)) - 1, emax = E < 11 ? bias : 1023, emin = E < 11 ? 1 - bias : -1022;
  const double maxf = std::ldexp(2.0 - std::ldexp(1.0, -M), emax), minn = std::ldexp(1.0, emin);
  std::vector<double> v;
  for (int i = 0; i < n; ++i)
  {
    const double s = (rng() & 1) ? -1.0 : 1.0;
    double x;
    switch (rng() % 6)
    {
      case 0: x = std::ldexp(1.0 + u01(), (int) (rng() % (2 * emax + 6)) - emax - 3); break; // whole range and a bit beyond
      case 1: x = maxf * (1.0 + std::ldexp((double) (rng() % 16) - 4, -M - 3)); break;     // around the largest finite
      case 2: x = minn * (1.0 - std::ldexp((double) (rng() % 16) - 4, -M - 3)); break;     // around the smallest normal
      case 3: x = std::ldexp(1.0 + std::ldexp(2.0 * (double) (rng() % (1u << (M < 20 ? M : 20))) + 1, -M - 1), (int) (rng() % (2 * emax)) - emax + 1); break; // ties
      case 4: x = std::nextafter(std::ldexp(1.0 + std::ldexp(2.0 * (double) (rng() % 64) + 1, -M - 1), (int) (rng() % 8)), (rng() & 1) ? 0.0 : 10.0); break; // just off a tie
      default: x = std::ldexp(1.0 + u01(), (int) (rng() % 40) - 20); break;
    }
    v.push_back(s * x);
  }
  for (double sp : {0.0, -0.0, (double) INFINITY, -(double) INFINITY, (double) NAN, maxf, -maxf, minn, -minn})
    v.push_back(sp);
  return v;
}

static int fails = 0;

static bool same(double a, double b) { return (std::isnan(a) && std::isnan(b)) || (a == b && std::signbit(a) == std::signbit(b)); }

template <int E, int M>
void run()
{
  const std::vector<double> in = inputs(E, M, 1 << 20);
  const int n = (int) in.size();
  std::vector<double> out(n), nat(n);
  double *din, *dout, *dnat;
  cudaMalloc(&din, n * 8), cudaMalloc(&dout, n * 8), cudaMalloc(&dnat, n * 8);
  cudaMemcpy(din, in.data(), n * 8, cudaMemcpyHostToDevice);
  k<E, M><<<512, 256>>>(din, dout, dnat, n);
  cudaMemcpy(out.data(), dout, n * 8, cudaMemcpyDeviceToHost), cudaMemcpy(nat.data(), dnat, n * 8, cudaMemcpyDeviceToHost);
  cudaFree(din), cudaFree(dout), cudaFree(dnat);
  const int bias = (1 << (E - 1)) - 1;
  const double minn = std::ldexp(1.0, E < 11 ? 1 - bias : -1022), maxf = std::ldexp(2.0 - std::ldexp(1.0, -M), E < 11 ? bias : 1023);
  long bad_dev = 0, bad_host = 0, bad_nat = 0, ovf_round = 0;
  int fd = -1, fh = -1, fn = -1, fo = -1;
  for (int i = 0; i < n; ++i)
  {
    const double x = in[i], want = ref(x, E, M), h = reduce_impl<E, M>(x);
    const bool rounds_past_max = std::isinf(want) && std::fabs(x) <= std::ldexp(1.0, (E < 11 ? bias : 1023) + 1) && std::fabs(x) > maxf
                               && std::ilogb(x) <= (E < 11 ? bias : 1023);
    if (!same(out[i], want)) { if (rounds_past_max) { if (ovf_round++ == 0) fo = i; } else if (bad_dev++ == 0) fd = i; }
    if (!same(h, want) && !rounds_past_max && bad_host++ == 0) fh = i;
    const bool has_nat = (E == 5 && M == 10) || (E == 8 && M == 7) || (E == 8 && M == 23);
    if (has_nat && std::isfinite(x) && std::fabs(x) >= minn && std::fabs(x) <= maxf && !same(nat[i], want) && bad_nat++ == 0) fn = i;
  }
  const bool bad = bad_dev || bad_host || bad_nat || ovf_round;
  fails += bad;
  printf("%s fp64_custom<%2d,%2d>: %d inputs, device %ld wrong, host %ld wrong, vs native %ld differ, rounding past the largest finite: %ld not inf\n",
         bad ? "FAIL" : "ok  ", E, M, n, bad_dev, bad_host, bad_nat, ovf_round);
  if (fd >= 0) printf("     device: x=%a -> %a, expected %a\n", in[fd], out[fd], ref(in[fd], E, M));
  if (fh >= 0) printf("     host:   x=%a -> %a, expected %a\n", in[fh], reduce_impl<E, M>(in[fh]), ref(in[fh], E, M));
  if (fn >= 0) printf("     native: x=%a -> native %a, reference %a\n", in[fn], nat[fn], ref(in[fn], E, M));
  if (fo >= 0) printf("     past max: x=%a -> %a (largest finite %a)\n", in[fo], out[fo], maxf);
}

int main()
{
  printf("# CCCL %d\n", CCCL_VERSION);
  run<5, 10>(); run<8, 7>(); run<8, 23>(); run<4, 3>(); run<5, 2>(); run<2, 1>(); run<6, 0>(); run<11, 10>(); run<11, 0>(); run<3, 52>();
  printf("# failing formats: %d\n", fails);
  return fails != 0;
}
