#include <cuda/std/complex>
#include <cstdio>
int main()
{
  using C = cuda::std::complex<double>;
  using F = cuda::std::complex<float>;
  const C q = C(0x1p1023, 0x1p-1074) / C(0x1p-1022, 0);
  const F r = F(3e38f, 0x1p-149f) / F(1, 0);
  const C s = C(0x1p1023, 0x1p-1074) / C(0x1p-1022, 0x1p-1074);
  printf("(2^1023, 2^-1074) / (2^-1022, 0) = (%a, %a), exact imag 0x1p-52\n", q.real(), q.imag());
  printf("(3e38f, 2^-149) / (1, 0) = (%a, %a), exact imag 0x1p-149\n", r.real(), r.imag());
  printf("(2^1023, 2^-1074) / (2^-1022, 2^-1074) = (%a, %a)\n", s.real(), s.imag());
}
