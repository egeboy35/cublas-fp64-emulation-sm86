// Accuracy sweep of the cuda::fpmp2 math functions (fp32mp2 = double-float, fp64mp2 = double-double) on host and
// device against libquadmath. Error = |got - exact| / |exact| in units of 2^-48 (fp32mp2) or 2^-106 (fp64mp2).
#include <cuda/fpmp>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <quadmath.h>

using Q = __float128;

#define FN(X)                                                                                                              \
  X(exp, expq(x), -80, 80) X(expm1, expm1q(x), -5, 5) X(exp2, powq(2, x), -100, 100) X(exp10, powq(10, x), -30, 30)      \
  X(log, logq(x), 1e-30, 1e30) X(log2, log2q(x), 1e-30, 1e30) X(log10, log10q(x), 1e-30, 1e30)                          \
  X(log1p, log1pq(x), -0.9, 10) X(cbrt, cbrtq(x), -1e6, 1e6) X(rcbrt, 1 / cbrtq(x), 1e-6, 1e6)                          \
  X(sin, sinq(x), -100, 100) X(cos, cosq(x), -100, 100) X(tan, tanq(x), -1.5, 1.5)                                     \
  X(sinpi, sinq(M_PIq * x), -10, 10) X(cospi, cosq(M_PIq * x), -10, 10)                                                \
  X(asin, asinq(x), -1, 1) X(acos, acosq(x), -1, 1) X(atan, atanq(x), -100, 100)                                      \
  X(sinh, sinhq(x), -20, 20) X(cosh, coshq(x), -20, 20) X(tanh, tanhq(x), -10, 10)                                     \
  X(asinh, asinhq(x), -1e6, 1e6) X(acosh, acoshq(x), 1, 1e6) X(atanh, atanhq(x), -0.999, 0.999)                       \
  X(erf, erfq(x), -5, 5) X(erfc, erfcq(x), -5, 25) X(erfcx, expq(x * x) * erfcq(x), -3, 25)                           \
  X(normcdf, erfcq(-x / sqrtq(2)) / 2, -30, 8) X(tgamma, tgammaq(x), 0.01, 30) X(lgamma, lgammaq(x), 0.01, 100)       \
  X(j0, j0q(x), 0, 50) X(j1, j1q(x), 0, 50) X(y0, y0q(x), 0.01, 50) X(y1, y1q(x), 0.01, 50)

enum {
#define E(n, r, lo, hi) F_##n,
  FN(E)
#undef E
  NF
};
static const char* names[] = {
#define S(n, r, lo, hi) #n,
  FN(S)
#undef S
};
static const double los[] = {
#define L(n, r, lo, hi) lo,
  FN(L)
#undef L
};
static const double his[] = {
#define H(n, r, lo, hi) hi,
  FN(H)
#undef H
};

Q ref(int f, Q x)
{
  switch (f)
  {
#define R(n, r, lo, hi) case F_##n: return r;
    FN(R)
#undef R
  }
  return 0;
}

template <class M>
__host__ __device__ M apply(int f, M x)
{
  switch (f)
  {
#define A(n, r, lo, hi) case F_##n: return cuda::n(x);
    FN(A)
#undef A
  }
  return x;
}

template <class M, class F>
__global__ void kern(int f, const F* hi, const F* lo, F* ohi, F* olo, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { M r = apply<M>(f, M(hi[i], lo[i])); ohi[i] = r.hi(); olo[i] = r.lo(); }
}

template <class M, class F>
void sweep(const char* tname, double unit_exp, int n)
{
  F *dhi, *dlo, *ohi, *olo;
  cudaMallocManaged(&dhi, n * sizeof(F)); cudaMallocManaged(&dlo, n * sizeof(F));
  cudaMallocManaged(&ohi, n * sizeof(F)); cudaMallocManaged(&olo, n * sizeof(F));
  const Q unit = ldexpq(1, (int) unit_exp);
  for (int f = 0; f < NF; ++f)
  {
    std::mt19937_64 rng(f);
    std::uniform_real_distribution<double> u(0, 1);
    const bool logscale = los[f] > 0 && his[f] / los[f] > 1e3;
    for (int i = 0; i < n; ++i)
    {
      double x = logscale ? std::exp(std::log(los[f]) + u(rng) * (std::log(his[f]) - std::log(los[f])))
                          : los[f] + u(rng) * (his[f] - los[f]);
      F h = (F) x;
      F l = (F) ((x - (double) h) * (sizeof(F) == 8 ? 1.0 : 1.0)); // low part: the rest of the double (float case)
      if (sizeof(F) == 8) l = (F) (std::ldexp(u(rng) - 0.5, -53) * h); // double-double: random tail below half an ulp
      M m(h, l);
      dhi[i] = m.hi(); dlo[i] = m.lo();
    }
    kern<M, F><<<(n + 255) / 256, 256>>>(f, dhi, dlo, ohi, olo, n);
    cudaDeviceSynchronize();
    double mh = 0, md = 0; long bad_h = 0, bad_d = 0; int wh = -1;
    for (int i = 0; i < n; ++i)
    {
      const Q x = (Q) dhi[i] + (Q) dlo[i];
      const Q e = ref(f, x);
      if (!finiteq(e) || e == 0) continue;
      M hr = apply<M>(f, M(dhi[i], dlo[i]));
      const Q gh = (Q) hr.hi() + (Q) hr.lo(), gd = (Q) ohi[i] + (Q) olo[i];
      const double eh = (double) (fabsq(gh - e) / fabsq(e) / unit), ed = (double) (fabsq(gd - e) / fabsq(e) / unit);
      if (!(eh == eh) || eh > 1e6) ++bad_h;
      if (!(ed == ed) || ed > 1e6) ++bad_d;
      if (eh > mh || eh != eh) { mh = eh; wh = i; }
      if (ed > md || ed != ed) md = ed;
    }
    char xb[64] = "";
    if (wh >= 0) quadmath_snprintf(xb, sizeof xb, "%.20Qg", (Q) dhi[wh] + (Q) dlo[wh]);
    printf("%s %-8s host max %12.4g  device max %12.4g  (>1e6: %ld/%ld)  worst x %s\n", tname, names[f], mh, md, bad_h, bad_d, xb);
  }
  cudaFree(dhi); cudaFree(dlo); cudaFree(ohi); cudaFree(olo);
}

int main()
{
  sweep<cuda::fp32mp2, float>("fp32mp2", -48, 1 << 16);
  sweep<cuda::fp64mp2, double>("fp64mp2", -106, 1 << 15);
  return 0;
}
