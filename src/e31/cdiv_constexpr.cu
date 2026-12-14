// constexpr complex division by subnormal and tiny divisors (CodeRabbit notes on #13265 and #13269)
#include <cuda/std/complex>
#include <cstdio>

using F = cuda::std::complex<float>;
using D = cuda::std::complex<double>;
#if CONSTEXPR_TEST
constexpr F q0 = F(0, 0) / F(0x1p-149f, 0);
constexpr F q1 = F(1, 0) / F(0x1p-20f, 0);
constexpr F q2 = F(0x1p-140f, 0x1p-141f) / F(0x1p-149f, 0);
constexpr F q3 = F(0x1p-140f, 0x1p-141f) / F(0x1p-148f, 0x1p-149f);
#endif

int main()
{
#if CONSTEXPR_TEST
  printf("constexpr: (0,0)/(2^-149,0) = (%a, %a); (1,0)/(2^-20,0) = (%a, %a) [expect 0x1p+20]\n", q0.real(), q0.imag(), q1.real(), q1.imag());
  printf("constexpr: (2^-140,2^-141)/(2^-149,0) = (%a, %a) [expect 0x1p+9, 0x1p+8]; /(2^-148,2^-149) = (%a, %a)\n", q2.real(), q2.imag(), q3.real(), q3.imag());
#else
  volatile float t = 0x1p-149f;
  const float tt = t;
  F a = F(1, 0) / F(0x1p-20f, 0), b = F(0x1p-140f, 0x1p-141f) / F(tt, 0), c = F(3e38f, 0x1p-149f) / F(1, 0);
  D d = D(0x1p1023, 0x1p-1074) / D(0x1p-1022, 0);
  printf("runtime: (1,0)/(2^-20,0) = (%a, %a); (2^-140,2^-141)/(2^-149,0) = (%a, %a)\n", a.real(), a.imag(), b.real(), b.imag());
  printf("runtime: (3e38,2^-149)/(1,0) = (%a, %a) [exact imag 0x1p-149]; (2^1023,2^-1074)/(2^-1022,0) = (%a, %a) [exact imag 0x1p-52]\n", c.real(), c.imag(), d.real(), d.imag());
#endif
}
