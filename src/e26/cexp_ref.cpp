// Who is right for complex exp at the worst E33 input: cuda::std::exp or glibc cexp? binary128 reference.
#include <cuda/std/complex>
#include <complex>
#include <cstdio>
#include <quadmath.h>

int main()
{
  const double re = -0x1.5f53d6e187416p+9, im = 0x1.9725a715ba868p+9;
  const __float128 e = expq(re);
  const double rr = (double) (e * cosq(im)), ri = (double) (e * sinq(im));
  const auto c = cuda::std::exp(cuda::std::complex<double>(re, im));
  const auto s = std::exp(std::complex<double>(re, im));
  std::printf("binary128 (%a, %a)\ncuda::std (%a, %a)\nlibstdc++ (%a, %a)\n", rr, ri, c.real(), c.imag(), s.real(), s.imag());
  std::printf("exp(re): quad %a, cuda::std::exp %a, std::exp %a\n", (double) e, cuda::std::exp(re), std::exp(re));
}
