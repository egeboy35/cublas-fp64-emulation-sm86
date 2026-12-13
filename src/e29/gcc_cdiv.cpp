#include <complex>
#include <cstdio>
int main(int argc, char**)
{
  volatile float s = 1.0f;
  std::complex<float> a(-1.7737263e-11f * s, -3.14090799e+38f * s), b(5.24680507e-23f * s, 4.35591939e+23f * s);
  auto q = a / b;
  std::complex<double> c(1.69725417e+308 * s, -4.55830752e-287 * s), d(1.17963378e+105 * s, 3.34123343e+180 * s);
  auto r = c / d;
  std::complex<float> e(2.66246708e-44f * s, -2.94272678e-44f * s), f(-1.30856389e-23f * s, -3.84395492e-35f * s);
  auto t = e / f;
  printf("libstdc++/libgcc: (%g, %g)  (%g, %g)  (%.8g, %.8g)\n", q.real(), q.imag(), r.real(), r.imag(), t.real(), t.imag());
}
