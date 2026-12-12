// E27: cuda::fpmp2 math functions (fp64mp2 and fp32mp2, default accuracy) on the device against binary128
// references, over wide domains including large trig arguments and values near special points. Reports the
// fewest correct bits per function and flags gross errors (fp64mp2 < 70 bits, fp32mp2 < 30 bits, out of 104/46).
#include <cuda/fpmp>
#include <quadmath.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using q = __float128;
#define FNS(X)                                                                                                       \
  X(exp) X(exp2) X(exp10) X(expm1) X(log) X(log2) X(log10) X(log1p) X(sin) X(cos) X(tan) X(sinpi) X(cospi) X(asin) \
    X(acos) X(atan) X(sinh) X(cosh) X(tanh) X(asinh) X(acosh) X(atanh) X(cbrt) X(rcbrt) X(erf) X(erfc) X(erfcx)    \
      X(normcdf) X(lgamma) X(tgamma) X(j0) X(j1) X(y0) X(y1) X(floor) X(ceil) X(trunc) X(round) X(rint)
#define ENUM(f) F_##f,
#define NAME(f) #f,
enum { FNS(ENUM) NFN };
static const char* fname[] = {FNS(NAME)};

template <class F>
__host__ __device__ void eval(int fn, double hi, double lo, double* out)
{
  using P = cuda::fpmp2<F, cuda::fpmp2_accuracy::def>;
  const P x((F) hi, (F) lo);
  P r = x;
  switch (fn)
  {
#define CASE(f) \
  case F_##f:   \
    r = f(x);   \
    break;
    FNS(CASE)
  }
  out[0] = (double) r.hi(), out[1] = (double) r.lo();
}

template <class F>
__global__ void k(int fn, const double* in, double* out, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    eval<F>(fn, in[2 * i], in[2 * i + 1], out + 2 * i);
}

static const q pi_q = acosq((q) -1);
static q ref(int fn, q x)
{
  switch (fn)
  {
    case F_exp: return expq(x);
    case F_exp2: return powq(2, x);
    case F_exp10: return powq(10, x);
    case F_expm1: return expm1q(x);
    case F_log: return logq(x);
    case F_log2: return log2q(x);
    case F_log10: return log10q(x);
    case F_log1p: return log1pq(x);
    case F_sin: return sinq(x);
    case F_cos: return cosq(x);
    case F_tan: return tanq(x);
    case F_sinpi: { const q r = x - 2 * roundq(x / 2); return sinq(pi_q * r); }
    case F_cospi: { const q r = x - 2 * roundq(x / 2); return cosq(pi_q * r); }
    case F_asin: return asinq(x);
    case F_acos: return acosq(x);
    case F_atan: return atanq(x);
    case F_sinh: return sinhq(x);
    case F_cosh: return coshq(x);
    case F_tanh: return tanhq(x);
    case F_asinh: return asinhq(x);
    case F_acosh: return acoshq(x);
    case F_atanh: return atanhq(x);
    case F_cbrt: return cbrtq(x);
    case F_rcbrt: return 1 / cbrtq(x);
    case F_erf: return erfq(x);
    case F_erfc: return erfcq(x);
    case F_erfcx: return expq(x * x) * erfcq(x);
    case F_normcdf: return erfcq(-x / sqrtq(2)) / 2;
    case F_lgamma: return lgammaq(x);
    case F_tgamma: return tgammaq(x);
    case F_j0: return j0q(x);
    case F_j1: return j1q(x);
    case F_y0: return y0q(x);
    case F_y1: return y1q(x);
    case F_floor: return floorq(x);
    case F_ceil: return ceilq(x);
    case F_trunc: return truncq(x);
    case F_round: return roundq(x);
    default: return rintq(x);
  }
}

static std::mt19937_64 rng(11);
static double u01() { return (double) (rng() >> 11) / 0x1p53; }
static double uni(double a, double b) { return a + (b - a) * u01(); }
static double logu(double a, double b) { return std::exp2(uni(std::log2(a), std::log2(b))); }
static double sgn(double v) { return (rng() & 1) ? -v : v; }

// x for function fn; f32: domain limits for float pairs
static double gen(int fn, bool f32)
{
  const double big = f32 ? 0x1p100 : 0x1p1000, tiny = f32 ? 0x1p-100 : 0x1p-1000;
  const int r      = (int) (rng() % 4);
  switch (fn)
  {
    case F_exp: return f32 ? uni(-85, 85) : uni(-700, 700);
    case F_exp2: return f32 ? uni(-120, 120) : uni(-1000, 1000);
    case F_exp10: return f32 ? uni(-36, 36) : uni(-300, 300);
    case F_expm1: return sgn(logu(f32 ? 0x1p-40 : 0x1p-80, f32 ? 85 : 700));
    case F_log:
    case F_log2:
    case F_log10: return r == 0 ? 1 + sgn(logu(0x1p-60, 0.25)) : logu(tiny, big);
    case F_log1p: return r == 0 ? -logu(0x1p-60, 0.99) : logu(0x1p-80, big);
    case F_sin:
    case F_cos:
    case F_tan:
      if (r == 0) // near multiples of pi/2
      {
        const double kk = std::floor(logu(1, f32 ? 1e6 : 1e15));
        return kk * 1.5707963267948966 + sgn(logu(0x1p-40, 0.1));
      }
      return sgn(logu(0x1p-30, r == 1 ? 1e6 : big));
    case F_sinpi:
    case F_cospi: return r == 0 ? std::floor(logu(1, 1e9)) + 0.5 + sgn(logu(0x1p-40, 0.1)) : sgn(logu(0x1p-30, f32 ? 1e8 : 1e30));
    case F_asin:
    case F_acos: return r == 0 ? sgn(1 - logu(0x1p-60, 0.5)) : uni(-1, 1);
    case F_atan: return sgn(logu(0x1p-60, big));
    case F_sinh:
    case F_cosh: return f32 ? uni(-88, 88) : uni(-709, 709);
    case F_tanh: return sgn(r == 0 ? logu(0x1p-60, 1) : uni(0, 40));
    case F_asinh: return sgn(logu(0x1p-60, big));
    case F_acosh: return 1 + logu(0x1p-60, big);
    case F_atanh: return r == 0 ? sgn(1 - logu(0x1p-60, 0.5)) : uni(-1, 1);
    case F_cbrt:
    case F_rcbrt: return sgn(logu(tiny, big));
    case F_erf: return r == 0 ? sgn(logu(0x1p-60, 1)) : uni(-6, 6);
    case F_erfc: return f32 ? uni(-4, 9) : uni(-6, 26);
    case F_erfcx: return r == 0 ? uni(-5, 5) : logu(0.01, 1e4);
    case F_normcdf: return f32 ? uni(-13, 6) : uni(-37, 9);
    case F_lgamma: return r == 0 ? -uni(0.01, 100) : logu(f32 ? 0x1p-40 : 0x1p-80, f32 ? 1e30 : 1e300);
    case F_tgamma: return r == 0 ? -uni(0.01, f32 ? 30 : 170) : uni(f32 ? 0.01 : 0.001, f32 ? 34 : 170);
    case F_j0:
    case F_j1: return sgn(uni(0, r == 0 ? 1e5 : 50));
    case F_y0:
    case F_y1: return r == 0 ? logu(0x1p-40, 1) : uni(0.01, r == 1 ? 1e5 : 50);
    default: // rounding: integers and half-integers whose fraction sits in the low limb
      return sgn(r == 0 ? std::ldexp(std::floor(logu(1, 0x1p52)), (int) (rng() % (f32 ? 30 : 60))) : logu(1e-3, f32 ? 1e12 : 1e30));
  }
}

static double ulp(double h, int p) { return std::ldexp(1.0, std::ilogb(h) - p + 1); }

template <class F>
void run(const char* tname, int n, double gross_bits)
{
  const int p = sizeof(F) == 4 ? 24 : 53;
  int ngross  = 0;
  for (int fn = 0; fn < NFN; ++fn)
  {
    std::vector<double> in(2 * (size_t) n), out(2 * (size_t) n);
    for (int i = 0; i < n; ++i)
    {
      const double h = (F) gen(fn, sizeof(F) == 4);
      double l       = 0;
      if (h != 0 && rng() % 4) // normalized low limb; for rounding functions fractions like +-0.5, +-0.25
        l = (fn >= F_floor && std::fabs(h) >= 1 && rng() % 2) ? sgn(std::ldexp(1.0, -(int) (rng() % 3) - 1))
                                                               : (F) (sgn(0.5 + 0.5 * u01()) * ulp(h, p) / 2);
      if (std::fabs(l) > ulp(h, p) / 2) l = 0;
      in[2 * i] = h, in[2 * i + 1] = l;
    }
    double *din, *dout;
    cudaMalloc(&din, in.size() * 8), cudaMalloc(&dout, out.size() * 8);
    cudaMemcpy(din, in.data(), in.size() * 8, cudaMemcpyHostToDevice);
    k<F><<<1024, 128>>>(fn, din, dout, n);
    cudaMemcpy(out.data(), dout, out.size() * 8, cudaMemcpyDeviceToHost);
    cudaFree(din), cudaFree(dout);
    std::vector<double> bits(n);
#pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < n; ++i)
    {
      const q X = (q) in[2 * i] + in[2 * i + 1], E = ref(fn, X), R = (q) out[2 * i] + out[2 * i + 1];
      double b;
      if (isnanq(E)) b = std::isnan(out[2 * i]) ? 200 : -1;
      else if (isinfq(E)) b = (R == E) ? 200 : -1;
      else if (E == 0) b = (R == 0) ? 200 : -2;
      else if (fabsq(E) < (q) (sizeof(F) == 4 ? 1e-36 : 1e-300) || fabsq(E) > (q) (sizeof(F) == 4 ? 1e37 : 1e307)) b = 200; // range edge, skip
      else
      {
        const q rel = fabsq((R - E) / E);
        b           = rel == 0 ? 200 : -(double) log2q(rel);
      }
      bits[i] = b;
    }
    double mn = 1e9;
    int imn = 0, cnt = 0;
    for (int i = 0; i < n; ++i)
    {
      if (bits[i] < gross_bits) ++cnt;
      if (bits[i] < mn) mn = bits[i], imn = i;
    }
    ngross += cnt != 0;
    const q X = (q) in[2 * imn] + in[2 * imn + 1];
    char xs[48], es[48];
    quadmath_snprintf(xs, sizeof xs, "%.25Qg", X);
    quadmath_snprintf(es, sizeof es, "%.25Qg", ref(fn, X));
    printf("%s %-8s %-8s min %6.1f bits, %6d of %d below %.0f; worst x=%s -> (%a, %a), ref %s\n", cnt ? "FAIL" : "ok  ",
           tname, fname[fn], mn, cnt, n, gross_bits, xs, out[2 * imn], out[2 * imn + 1], es);
  }
  printf("# %s: %d functions with gross errors\n", tname, ngross);
}

int main()
{
  printf("# CCCL %d, default accuracy, device results vs binary128\n", CCCL_VERSION);
  run<double>("fp64mp2", 1 << 18, 70);
  run<float>("fp32mp2", 1 << 18, 30);
}
