// Print the worst cases of cuda::std::complex division (host) per category against binary128.
#include <cuda/std/complex>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <quadmath.h>

template <class T>
void cases(const char* tname, int emin, int emax, int n, unsigned seed)
{
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int> ed(emin, emax);
  std::uniform_real_distribution<double> md(1.0, 2.0);
  auto gen = [&] { return (T) (std::ldexp(md(rng), ed(rng)) * ((rng() & 1) ? 1 : -1)); };
  int shown_nf = 0, shown_zero = 0, shown_big = 0;
  long nf_inf = 0, nf_nan = 0, nf_ref = 0;
  for (int i = 0; i < n; ++i)
  {
    const cuda::std::complex<T> a{gen(), gen()}, b{gen(), gen()};
    const auto g = a / b;
    const __float128 ar = a.real(), ai = a.imag(), br = b.real(), bi = b.imag();
    const __float128 den = br * br + bi * bi;
    const __float128 rr = (ar * br + ai * bi) / den, ri = (ai * br - ar * bi) / den;
    const T fr = (T) rr, fi = (T) ri;
    const bool ref_fin = std::isfinite(fr) && std::isfinite(fi);
    const bool got_fin = std::isfinite(g.real()) && std::isfinite(g.imag());
    const char* what = nullptr;
    double err = 0;
    if (ref_fin && !got_fin)
    {
      what = "spurious inf/nan";
      (std::isnan(g.real()) || std::isnan(g.imag())) ? ++nf_nan : ++nf_inf;
      if (shown_nf++ >= 3) what = nullptr;
    }
    else if (!ref_fin && got_fin)
    {
      ++nf_ref;
    }
    else if (ref_fin)
    {
      const __float128 mag = sqrtq(rr * rr + ri * ri);
      if (mag < (__float128) std::numeric_limits<T>::min()) continue;
      const __float128 dr = (__float128) g.real() - rr, di = (__float128) g.imag() - ri;
      err = (double) (sqrtq(dr * dr + di * di) / mag / (__float128) std::numeric_limits<T>::epsilon());
      if (g.real() == 0 && g.imag() == 0) { what = shown_zero++ < 3 ? "zero result" : nullptr; }
      else if (err > 1e3) { what = shown_big++ < 3 ? "large error" : nullptr; }
    }
    if (what)
      printf("%s %-16s (%.9g, %.9g) / (%.9g, %.9g) = (%.9g, %.9g), exact (%.9g, %.9g), err %.3g eps\n", tname, what,
             (double) a.real(), (double) a.imag(), (double) b.real(), (double) b.imag(), (double) g.real(),
             (double) g.imag(), (double) rr, (double) ri, err);
  }
  printf("%s: spurious inf %ld, spurious nan %ld, finite where exact overflows %ld\n", tname, nf_inf, nf_nan, nf_ref);
}

int main()
{
  cases<float>("float ", -149, 127, 1 << 20, 2);
  cases<double>("double", -1074, 1023, 1 << 20, 4);
  // hand-picked
  using cf = cuda::std::complex<float>;
  using cd = cuda::std::complex<double>;
  cf q1 = cf(3e-44f, 4e-44f) / cf(1e-44f, 0.f);
  cd q2 = cd(1e300, 1e300) / cd(1e-300, 1e-300);
  cd q3 = cd(1.0, 1.0) / cd(4.9406564584124654e-324, 0.0);
  printf("(3e-44, 4e-44) / (1e-44, 0) = (%g, %g)\n", q1.real(), q1.imag());
  printf("(1e300, 1e300) / (1e-300, 1e-300) = (%g, %g)\n", q2.real(), q2.imag());
  printf("(1, 1) / (DBL_TRUE_MIN, 0) = (%g, %g)\n", q3.real(), q3.imag());
  return 0;
}
