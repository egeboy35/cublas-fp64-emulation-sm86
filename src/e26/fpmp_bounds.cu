// E26: cuda::fpmp2 (float-float and double-double) basic operations against the bounds documented in
// docs/libcudacxx/extended_api/fp/fpmp_error_bounds.rst, at every accuracy level, on the device and the host.
// Operands are normalized pairs (|lo| <= ulp(hi)/2) away from overflow/underflow; exact references in binary128.
#include <cuda/fpmp>
#include <quadmath.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using q = __float128;
enum { ADD, SUB, MUL, FMA, DIV, SQRT, ADDC, MULC, DIVC, NOPS };
static const char* opn[NOPS] = {"x + y", "x - y", "x * y", "fma(x,y,z)", "x / y", "sqrt(x)", "x + c", "x * c", "x / c"};
constexpr int NIN = 7; // xh xl yh yl zh zl c

template <class F, cuda::fpmp2_accuracy A>
__host__ __device__ void eval(int op, const double* in, double* out)
{
  using P = cuda::fpmp2<F, A>;
  const P x((F) in[0], (F) in[1]), y((F) in[2], (F) in[3]), z((F) in[4], (F) in[5]);
  const F c = (F) in[6];
  P r = x;
  switch (op)
  {
    case ADD: r = x + y; break;
    case SUB: r = x - y; break;
    case MUL: r = x * y; break;
    case FMA: r = fma(x, y, z); break;
    case DIV: r = x / y; break;
    case SQRT: r = sqrt(x); break;
    case ADDC: r = x + c; break;
    case MULC: r = x * c; break;
    default: r = x / c; break;
  }
  out[0] = (double) r.hi(), out[1] = (double) r.lo();
}

template <class F, cuda::fpmp2_accuracy A>
__global__ void k(int op, const double* in, double* out, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    eval<F, A>(op, in + NIN * i, out + 2 * i);
}

static std::mt19937_64 rng(7);
static double u01() { return (double) (rng() >> 11) / 0x1p53; }
// random limb with p significand bits and exponent in [-emax, emax]
static double limb(int p, int emax)
{
  const double m = std::ldexp(std::floor(std::ldexp(1.0 + u01(), p - 1)), 1 - p);
  return std::ldexp((rng() & 1) ? -m : m, (int) (rng() % (2 * emax + 1)) - emax);
}
static double ulp(double h, int p) { return std::ldexp(1.0, std::ilogb(h) - p + 1); }
// normalized lo for hi: |lo| in [ulp/4, ulp/2) with p bits, sometimes 0
static double lo_for(double h, int p)
{
  if (rng() % 8 == 0) return 0.0;
  const double r = std::ldexp(std::floor(std::ldexp(0.5 + 0.5 * u01(), p)), -p);
  return ((rng() & 1) ? -r : r) * ulp(h, p) / 2;
}
static q qabs(q v) { return v < 0 ? -v : v; }

struct Bound
{
  double rel, absc, rel_samesign; // in u^2; 0 = no bound documented
};

static int fails = 0;

template <class F, cuda::fpmp2_accuracy A>
void run(const char* name, const Bound (&bd)[NOPS], int n, int nhost)
{
  const int p     = sizeof(F) == 4 ? 24 : 53;
  const int emax  = sizeof(F) == 4 ? 30 : 300;
  const double u2 = std::ldexp(1.0, -2 * p);
  for (int op = 0; op < NOPS; ++op)
  {
    std::vector<double> in(NIN * (size_t) n), out(2 * (size_t) n);
    for (int i = 0; i < n; ++i)
    {
      double* v      = &in[NIN * (size_t) i];
      v[0]           = limb(p, emax);
      v[2]           = limb(p, emax);
      v[4]           = limb(p, emax);
      const int mode = (int) (rng() % 4);
      if (mode == 0 && (op == ADD || op == SUB)) // cancellation of the high limbs, exact or near
        v[2] = (F) ((op == ADD ? -v[0] : v[0]) * (rng() & 1 ? 1.0 : 1.0 + std::ldexp(1.0, -(int) (rng() % p))));
      if (op == SQRT) v[0] = std::fabs(v[0]);
      v[1] = lo_for(v[0], p), v[3] = lo_for(v[2], p);
      v[5] = lo_for(v[4], p);
      if (mode == 0 && op == FMA) // cancellation against the product
      {
        const q xy = ((q) v[0] + v[1]) * ((q) v[2] + v[3]);
        v[4]       = (F) -(double) xy;
        v[5]       = (F) (double) (-xy - v[4]);
        if (std::fabs(v[5]) > ulp(v[4], p) / 2) v[5] = lo_for(v[4], p);
      }
      v[6] = limb(p, 8);
    }
    double *din, *dout;
    cudaMalloc(&din, in.size() * 8), cudaMalloc(&dout, out.size() * 8);
    cudaMemcpy(din, in.data(), in.size() * 8, cudaMemcpyHostToDevice);
    k<F, A><<<1024, 256>>>(op, din, dout, n);
    cudaMemcpy(out.data(), dout, out.size() * 8, cudaMemcpyDeviceToHost);
    cudaFree(din), cudaFree(dout);
    for (int pass = 0; pass < 2; ++pass)
    {
      double mrel = 0, mabs = 0, mss = 0;
      long bad    = 0;
      int first   = -1;
      const int m = pass ? nhost : n;
      for (int i = 0; i < m; ++i)
      {
        const double* v = &in[NIN * (size_t) i];
        double o[2];
        if (pass) eval<F, A>(op, v, o);
        else o[0] = out[2 * i], o[1] = out[2 * i + 1];
        const q X = (q) v[0] + v[1], Y = (q) v[2] + v[3], Z = (q) v[4] + v[5], C = v[6];
        q E, S;
        switch (op)
        {
          case ADD: E = X + Y, S = qabs(X) + qabs(Y); break;
          case SUB: E = X - Y, S = qabs(X) + qabs(Y); break;
          case MUL: E = X * Y, S = qabs(E); break;
          case FMA: E = X * Y + Z, S = qabs(X * Y) + qabs(Z); break;
          case DIV: E = X / Y, S = qabs(E); break;
          case SQRT: E = sqrtq(X), S = E; break;
          case ADDC: E = X + C, S = qabs(X) + qabs(C); break;
          case MULC: E = X * C, S = qabs(E); break;
          default: E = X / C, S = qabs(E); break;
        }
        const q err         = qabs(((q) o[0] + o[1]) - E);
        const double rel    = E != 0 ? (double) (err / qabs(E)) / u2 : (err == 0 ? 0 : INFINITY);
        const double ab     = S != 0 ? (double) (err / S) / u2 : 0;
        const bool samesign = (op == ADD && (X > 0) == (Y > 0)) || (op == SUB && (X > 0) != (Y > 0))
                           || (op == FMA && (X * Y > 0) == (Z > 0));
        mrel = std::fmax(mrel, rel), mabs = std::fmax(mabs, ab);
        if (samesign) mss = std::fmax(mss, rel);
        const bool over = (bd[op].rel > 0 && rel > bd[op].rel) || (bd[op].absc > 0 && ab > bd[op].absc)
                       || (bd[op].rel_samesign > 0 && samesign && rel > bd[op].rel_samesign) || std::isnan(o[0]);
        if (over && bad++ == 0) first = i;
      }
      fails += bad != 0;
      printf("%s %-12s %-6s %-10s max rel %8.3g u2 (bound %g), max abs %8.3g (bound %g), same-sign rel %6.3g (bound %g), %ld over of %d\n",
             bad ? "FAIL" : "ok  ", name, pass ? "host" : "device", opn[op], mrel, bd[op].rel, mabs, bd[op].absc, mss,
             bd[op].rel_samesign, bad, m);
      if (first >= 0)
      {
        const double* v = &in[NIN * (size_t) first];
        double o[2];
        if (pass) eval<F, A>(op, v, o);
        else o[0] = out[2 * first], o[1] = out[2 * first + 1];
        printf("     first: x=(%a, %a) y=(%a, %a) z=(%a, %a) c=%a -> (%a, %a)\n", v[0], v[1], v[2], v[3], v[4], v[5],
               v[6], o[0], o[1]);
      }
    }
  }
}

int main()
{
  printf("# CCCL %d; bounds from fpmp_error_bounds.rst, with a little slack where the page says 'to first order'\n",
         CCCL_VERSION);
  using cuda::fpmp2_accuracy;
  //                       add, sub: rel, abs, same-sign | mul | fma: abs | div | sqrt | x+c | x*c | x/c
  const Bound low[NOPS]  = {{0, 4, 3.1}, {0, 4, 3.1}, {6.05, 0, 0}, {0, 9.3, 0}, {}, {}, {2.01, 0, 0}, {2.1, 0, 0}, {}};
  const Bound mid[NOPS]  = {{0, 4, 3.1}, {0, 4, 3.1}, {6.2, 0, 0}, {0, 9.3, 0}, {}, {}, {2.01, 0, 0}, {2.1, 0, 0}, {}};
  const Bound high[NOPS] = {{3.01, 0, 0}, {3.01, 0, 0}, {5.2, 0, 0}, {0, 6.05, 0}, {}, {}, {2.01, 0, 0}, {2.1, 0, 0}, {}};
  const int n = 1 << 20, nh = 1 << 16;
  run<float, fpmp2_accuracy::low>("fp32mp2_low", low, n, nh);
  run<float, fpmp2_accuracy::mid>("fp32mp2_mid", mid, n, nh);
  run<float, fpmp2_accuracy::high>("fp32mp2_high", high, n, nh);
  run<double, fpmp2_accuracy::low>("fp64mp2_low", low, n, nh);
  run<double, fpmp2_accuracy::mid>("fp64mp2_mid", mid, n, nh);
  run<double, fpmp2_accuracy::high>("fp64mp2_high", high, n, nh);
  printf("# failing (type, op, device/host) lines: %d\n", fails);
  return fails != 0;
}
