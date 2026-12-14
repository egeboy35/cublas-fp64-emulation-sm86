// fp64mp2 sinpi / cospi / sincospi against a binary128 reference, host and device.
#include <cuda/fpmp>
#include <cstdio>
#include <cmath>
#include <random>
#include <quadmath.h>

using Q = __float128;
using M = cuda::fp64mp2;

__global__ void kern(const double* h, const double* l, double* o, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
  {
    const M x(h[i], l[i]);
    const M s = cuda::sinpi(x), c = cuda::cospi(x);
    M s2, c2;
    cuda::sincospi(x, &s2, &c2);
    o[8 * i + 0] = s.hi(); o[8 * i + 1] = s.lo(); o[8 * i + 2] = c.hi(); o[8 * i + 3] = c.lo();
    o[8 * i + 4] = s2.hi(); o[8 * i + 5] = s2.lo(); o[8 * i + 6] = c2.hi(); o[8 * i + 7] = c2.lo();
  }
}

// sinpi and cospi of hi + lo, each limb reduced mod 2 exactly in binary128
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
    const Q g = (f > 0 ? 0.5Q : -0.5Q) - f; // exact
    sf = f > 0 ? cosq(pi * g) : -cosq(pi * g);
    cf = f > 0 ? sinq(pi * g) : -sinq(pi * g);
  }
  if (n & 1) { sf = -sf; cf = -cf; }
  *s = sf; *c = cf;
}

static double err(double hi, double lo, Q r)
{
  if (r == 0) return (hi == 0 && lo == 0) ? 0 : 1e300;
  // below 2^-968 the low limb is subnormal: measure against the smallest pair with a normal low limb
  return (double) (fabsq((Q) hi + (Q) lo - r) / fmaxq(fabsq(r), 0x1p-968Q) * 0x1p106Q);
}
#ifndef WIDE
#  define WIDE 0
#endif

int main()
{
  const int n = 1 << 18;
  double *h, *l, *o;
  cudaMallocManaged(&h, n * 8); cudaMallocManaged(&l, n * 8); cudaMallocManaged(&o, 8 * n * 8);
  std::mt19937_64 rng(11);
  std::uniform_real_distribution<double> u(0, 1);
  for (int i = 0; i < n; ++i)
  {
    const int kind = i % 4;
    Q x;
    if (kind == 0) x = ldexpq((Q) u(rng) + 1, (int) (u(rng) * (WIDE ? 1090 : 60)) - (WIDE ? 1070 : 40)); // 2^-40 .. 2^20 (wide: 2^-1070 .. 2^20)
    else if (kind == 1) x = floorq(expq(u(rng) * 36)) + ldexpq((Q) u(rng) + 1, -(int) (2 + u(rng) * 70)); // near integers
    else if (kind == 2) x = floorq(expq(u(rng) * 36)) + 0.5Q + ldexpq((Q) u(rng) + 1, -(int) (2 + u(rng) * 70)) * (rng() & 1 ? 1 : -1); // near half-integers
    else x = ldexpq((Q) u(rng) + 1, 52 + (int) (u(rng) * (WIDE ? 970 : 8))) + ldexpq((Q) u(rng), -(int) (u(rng) * 10)); // 2^52 .. 2^60 (wide: .. 2^1022), low limb carries the parity / fraction
    if (WIDE && kind == 3) { h[i] = (double) x; l[i] = ldexpq((Q) u(rng) - 0.5Q, ilogbq(x) - 53 - (int) (u(rng) * 60)); if (rng() & 1) { h[i] = -h[i]; l[i] = -l[i]; } continue; }
    if (rng() & 1) x = -x;
    h[i] = (double) x;
    l[i] = (double) (x - (Q) h[i]);
  }
  kern<<<(n + 255) / 256, 256>>>(h, l, o, n);
  cudaDeviceSynchronize();
  const char* names[] = {"small", "near integer", "near half", "2^52..2^60"};
  double wh[4][2] = {}, wd[4][2] = {};
  long mismatch = 0;
  for (int i = 0; i < n; ++i)
  {
    Q rs, rc;
    ref(h[i], l[i], &rs, &rc);
    const M x(h[i], l[i]);
    const M s = cuda::sinpi(x), c = cuda::cospi(x);
    M s2, c2;
    cuda::sincospi(x, &s2, &c2);
    const int k = i % 4;
    wh[k][0] = fmax(wh[k][0], err(s.hi(), s.lo(), rs));
    wh[k][1] = fmax(wh[k][1], err(c.hi(), c.lo(), rc));
    wd[k][0] = fmax(wd[k][0], err(o[8 * i], o[8 * i + 1], rs));
    wd[k][1] = fmax(wd[k][1], err(o[8 * i + 2], o[8 * i + 3], rc));
    mismatch += s2.hi() != s.hi() || s2.lo() != s.lo() || c2.hi() != c.hi() || c2.lo() != c.lo();
    mismatch += o[8 * i + 4] != o[8 * i] || o[8 * i + 5] != o[8 * i + 1] || o[8 * i + 6] != o[8 * i + 2] || o[8 * i + 7] != o[8 * i + 3];
  }
  printf("max relative error in u^2 = 2^-106 (sinpi, cospi)\n");
  for (int k = 0; k < 4; ++k)
    printf("  %-14s host %10.3g %10.3g   device %10.3g %10.3g\n", names[k], wh[k][0], wh[k][1], wd[k][0], wd[k][1]);
  printf("sincospi differing from sinpi/cospi: %ld\n", mismatch);
  return 0;
}
