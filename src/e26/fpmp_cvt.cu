// E30: fp32mp2 <-> double conversions at every accuracy level against fpmp.rst ("conversions to and from double"):
// high: to double = RN(hi + lo); from double = the cast's pair {(float)x, (float)(x - (float)x)} with the documented
// corners. default/low: exact away from the documented corners; to double may be 1 double ulp off below a
// power-of-two head. Device and host. References in binary128.
#include <cuda/fpmp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using q = __float128;

template <cuda::fpmp2_accuracy A>
__host__ __device__ void cvt(const double* in, double* out) // in: x, hi, lo; out: from-double pair, to-double
{
  using P = cuda::fpmp2<float, A>;
  const P p(in[0]);
  out[0] = (double) p.hi(), out[1] = (double) p.lo();
  out[2] = static_cast<double>(P((float) in[1], (float) in[2]));
}

template <cuda::fpmp2_accuracy A>
__global__ void k(const double* in, double* out, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) cvt<A>(in + 3 * i, out + 3 * i);
}

static std::mt19937_64 rng(17);
static double u01() { return (double) (rng() >> 11) / 0x1p53; }
static const double thr = 0x1p128 - 0x1p103; // float overflow threshold

static bool same(double a, double b) { return (std::isnan(a) && std::isnan(b)) || (a == b && std::signbit(a) == std::signbit(b)); }
static bool is_pow2(float f) { int e; return std::frexp(std::fabs(f), &e) == 0.5f; }
static double next_up(double x) { return std::nextafter(x, INFINITY); }

static int fails = 0;

template <cuda::fpmp2_accuracy A>
void run(const char* name, bool high)
{
  const int n = 1 << 21;
  std::vector<double> in(3 * (size_t) n), out(3 * (size_t) n);
  for (int i = 0; i < n; ++i)
  {
    double x;
    const double s = (rng() & 1) ? -1.0 : 1.0;
    switch (rng() % 6)
    {
      case 0: x = std::ldexp(1.0 + u01(), (int) (rng() % 300) - 160); break;          // float range and its edges
      case 1: x = std::ldexp(1.0 + u01(), (int) (rng() % 60) - 170); break;           // float denormal range
      case 2: { x = thr; for (int j = (int) (rng() % 40); j > 0; --j) x = std::nextafter(x, 0.0); if (rng() & 1) x = thr * (1 + u01() * 0x1p-20); break; }
      case 3: x = std::ldexp(1.0 + u01(), (int) (rng() % 40) - 20); break;
      case 4: { const double sp[] = {0.0, INFINITY, NAN, 0x1p128, 0x1p-149, 0x1p-150, 0x1p-98, 0x1.fffffep127, 1.0}; x = sp[rng() % 9]; break; }
      default: x = std::ldexp((double) (float) (1.0 + u01()), (int) (rng() % 200) - 100) * (1 + std::ldexp(1.0, -24 - (int) (rng() % 30))); break;
    }
    // a float pair with any exponent gap, normalized or not
    const float hi = (float) (std::ldexp(1.0 + u01(), (int) (rng() % 200) - 100) * ((rng() & 1) ? -1 : 1));
    float lo       = (rng() % 4 == 0) ? (rng() & 1 ? -1.0f : 1.0f) * std::ldexp(1.0f, std::ilogb(hi) - 24 - (int) (rng() % 3))
                                      : (float) (std::ldexp(1.0 + u01(), std::ilogb(hi) - 1 - (int) (rng() % 60)) * ((rng() & 1) ? -1 : 1));
    if (rng() % 8 == 0) lo = 0;
    in[3 * i] = s * x, in[3 * i + 1] = hi, in[3 * i + 2] = lo;
  }
  double *din, *dout;
  cudaMalloc(&din, in.size() * 8), cudaMalloc(&dout, out.size() * 8);
  cudaMemcpy(din, in.data(), in.size() * 8, cudaMemcpyHostToDevice);
  k<A><<<512, 256>>>(din, dout, n);
  cudaMemcpy(out.data(), dout, out.size() * 8, cudaMemcpyDeviceToHost);
  cudaFree(din), cudaFree(dout);
  long bad_from[2] = {0, 0}, bad_to[2] = {0, 0}, corner = 0;
  int ff[2] = {-1, -1}, ft[2] = {-1, -1};
  for (int pass = 0; pass < 2; ++pass)
    for (int i = 0; i < n; ++i)
    {
      const double* v = &in[3 * (size_t) i];
      double o[3];
      if (pass) cvt<A>(v, o); else o[0] = out[3 * i], o[1] = out[3 * i + 1], o[2] = out[3 * i + 2];
      // from double
      const double x = v[0], ax = std::fabs(x);
      const float ch = (float) x;
      const float cl = std::isfinite(ch) ? (float) (x - (double) ch) : 0.0f;
      bool ok;
      if (std::isnan(x)) ok = std::isnan(o[0]);
      else if (x == 0) ok = same(o[0], x) && o[1] == 0;
      else if (ax >= thr || std::isinf(x)) ok = high ? (same(o[0], std::copysign(INFINITY, x)) && o[1] == 0) : (std::isinf(o[0]) && std::signbit(o[0]) == std::signbit(x));
      else
      {
        // the documented guarantee is the value of the cast's pair; the limbs may differ when |lo| is half an ulp
        ok = (q) o[0] + (q) o[1] == (q) ch + (q) cl && std::signbit(o[0]) == std::signbit(x);
        const bool doc_corner = !high && (ax < 0x1p-98 || (std::isinf(o[0]) && ax < thr)); // documented low/default corners
        if (!ok && doc_corner)
        {
          ++corner;
          ok = ax < 0x1p-98 ? std::fabs(((double) o[0] + o[1]) - ((double) ch + cl)) <= 0x1p-149 : true;
        }
      }
      if (!ok && bad_from[pass]++ == 0) ff[pass] = i;
      // to double
      const float hi = (float) v[1], lo = (float) v[2];
      const double want = (double) ((q) hi + (q) lo);
      bool okt = same(o[2], want) || (o[2] == 0 && want == 0);
      if (!okt && !high && is_pow2(hi) && (lo < 0) == (hi > 0) && (o[2] == next_up(want) || o[2] == std::nextafter(want, -INFINITY)))
        okt = true; // documented: one ulp below a power-of-two head
      if (!okt && bad_to[pass]++ == 0) ft[pass] = i;
    }
  const bool bad = bad_from[0] || bad_from[1] || bad_to[0] || bad_to[1];
  fails += bad;
  printf("%s %-12s from double: device %ld, host %ld wrong; to double: device %ld, host %ld wrong (%d inputs; %ld documented corners)\n",
         bad ? "FAIL" : "ok  ", name, bad_from[0], bad_from[1], bad_to[0], bad_to[1], n, corner);
  for (int pass = 0; pass < 2; ++pass)
  {
    if (ff[pass] >= 0)
    {
      const double* v = &in[3 * (size_t) ff[pass]];
      double o[3];
      if (pass) cvt<A>(v, o); else std::memcpy(o, &out[3 * (size_t) ff[pass]], sizeof o);
      const float ch = (float) v[0];
      printf("     %s from double %a -> {%a, %a}, cast pair {%a, %a}\n", pass ? "host  " : "device", v[0], o[0], o[1], (double) ch,
             std::isfinite(ch) ? (double) (float) (v[0] - (double) ch) : 0.0);
    }
    if (ft[pass] >= 0)
    {
      const double* v = &in[3 * (size_t) ft[pass]];
      double o[3];
      if (pass) cvt<A>(v, o); else std::memcpy(o, &out[3 * (size_t) ft[pass]], sizeof o);
      printf("     %s to double {%a, %a} -> %a, RN(hi + lo) %a\n", pass ? "host  " : "device", v[1], v[2], o[2], (double) ((q) (float) v[1] + (q) (float) v[2]));
    }
  }
}

int main()
{
  printf("# CCCL %d\n", CCCL_VERSION);
  run<cuda::fpmp2_accuracy::high>("fp32mp2_high", true);
  run<cuda::fpmp2_accuracy::mid>("fp32mp2", false);
  run<cuda::fpmp2_accuracy::low>("fp32mp2_low", false);
  printf("# failing levels: %d\n", fails);
  return fails != 0;
}
