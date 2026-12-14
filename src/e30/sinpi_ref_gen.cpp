// binary128 references for sinpi / cospi of double pairs: each limb reduced mod 2 exactly
#include <cstdio>
#include <cmath>
#include <quadmath.h>
using Q = __float128;

static void ref(double hi, double lo, Q* s, Q* c)
{
  Q a = fmodq(hi, 2), b = fmodq(lo, 2);
  Q na = rintq(a), nb = rintq(b);
  Q f = (a - na) + (b - nb);
  long long n = (long long) (na + nb);
  if (f > 0.5Q) { f -= 1; ++n; }
  if (f < -0.5Q) { f += 1; --n; }
  const Q pi = M_PIq;
  Q sf, cf;
  if (fabsq(f) <= 0.25Q) { sf = sinq(pi * f); cf = cosq(pi * f); }
  else
  {
    const Q g = (f > 0 ? 0.5Q : -0.5Q) - f;
    sf = f > 0 ? cosq(pi * g) : -cosq(pi * g);
    cf = f > 0 ? sinq(pi * g) : -sinq(pi * g);
  }
  if (n & 1) { sf = -sf; cf = -cf; }
  *s = sf; *c = cf;
}

int main()
{
  const double cases[][2] = {
    {0x1.4p-20, 0x1.2p-75},          // small
    {0x1.999999999999ap-4, -0x1.6p-58},
    {-0x1.fp-3, 0x1.8p-57},
    {0x1.2p-1, 0x1.cp-55},           // past a quarter: folded
    {-0x1.d5p+0, -0x1.4p-53},        // past a half: n = -2
    {1.0, 0x1p-60},                  // next to an integer, the fraction only in the low limb
    {-3.0, -0x1.8p-70},
    {0.5, 0x1p-58},                  // next to a half-integer, cospi from the low limb
    {0x1.e848p+19, 0x1.9p-40},       // 1e6 + small
    {0x1.6a09e667f3bcdp+40, -0x1.2p-15},
    {0x1p52, 0x1p-2},                // the fraction of x in the low limb
    {0x1p60, 0x1.6p+1},              // 2^60 + 2.75
    {-0x1p70, 0x1.2848p+5},          // -2^70 + 37.0322...
    {0x1.8p-700, 0x1.4p-756},        // below 2^-500: pi * x on a scaled argument
  };
  {
    // cross-check against two MPFR 256-bit rows of math_trig.pass.cpp (fp32mp2 arguments)
    const double chk[][4] = {{0x1.4p-20, 0x1.2p-46, 0x1.f6a7a3066764fp-19, 0x1.8a8f4e7787611p-74},
                             {0x1.6a09e6p+19, -0x1.2p-6, -0x1.0485626ae221ap-1, -0x1.b937d9091ff7p-55}};
    for (auto& r : chk)
    {
      Q s, c;
      ref(r[0], r[1], &s, &c);
      printf("// check: binary128 - MPFR = %g of the value\n", (double) ((s - ((Q) r[2] + (Q) r[3])) / s));
    }
  }
  for (auto& x : cases)
  {
    Q s, c;
    ref(x[0], x[1], &s, &c);
    const double sh = (double) s, ch = (double) c;
    printf("    {%a, %a, %a, %a, %a, %a},\n", x[0], x[1], sh, (double) (s - (Q) sh), ch, (double) (c - (Q) ch));
  }
}
