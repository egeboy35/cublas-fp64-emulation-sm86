// The two-part ln2 used by the complex<double> exp range reduction, against binary128.
#include <cuda/std/complex>
#include <cstdio>
#include <quadmath.h>

int main()
{
  const __float128 ln2 = logq((__float128) 2);
  const double hi      = cuda::std::__numbers<double>::__ln2();
  const float hif      = cuda::std::__numbers<float>::__ln2();
  char a[64], b[64];
  quadmath_snprintf(a, 64, "%.20Qe", ln2 - (__float128) hi);
  quadmath_snprintf(b, 64, "%.20Qe", ln2 - (__float128) hif);
  std::printf("double: __ln2() = %a, ln2 - __ln2() = %s; the code adds j * 8.78318343240526554e-17 (expects -8.78e-17)\n", hi, a);
  std::printf("float:  __ln2() = %a, ln2 - __ln2() = %s\n", (double) hif, b);
}
