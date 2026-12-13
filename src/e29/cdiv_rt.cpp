#include <cuda/std/complex>
#include <cstdio>
constexpr cuda::std::complex<float> q()
{
  return cuda::std::complex<float>(-4.0f, 7.5f) / cuda::std::complex<float>(1.5f, 2.5f);
}
int main()
{
  constexpr auto c = q();
  volatile float a = -4.0f, b = 7.5f, cc = 1.5f, d = 2.5f;
  auto r = cuda::std::complex<float>(float(a), float(b)) / cuda::std::complex<float>(float(cc), float(d));
  printf("constexpr (%.9g, %.9g) runtime (%.9g, %.9g) logb(7.5f) constexpr %g\n", c.real(), c.imag(), r.real(), r.imag(),
         (double) [] { constexpr float l = cuda::std::logb(7.5f); return l; }());
}
