// Does cuda::std::linalg::conjugated conjugate element types whose conj is found by ADL ([linalg.helpers],
// conj-if-needed): std::complex<double> and a user complex type? cuda::std::complex for comparison.
#include <cuda/std/linalg>
#include <cuda/std/mdspan>
#include <cuda/std/complex>
#include <complex>
#include <cstdio>
#ifdef WITH_THRUST
#  include <thrust/complex.h>
#endif

namespace user
{
struct cplx
{
  double re, im;
};
inline cplx conj(const cplx& z) { return {z.re, -z.im}; }
} // namespace user

template <class C> double re_(const C& z) { return (double) z.real(); }
template <class C> double im_(const C& z) { return (double) z.imag(); }
inline double re_(const user::cplx& z) { return z.re; }
inline double im_(const user::cplx& z) { return z.im; }

template <class T>
void check(const char* name)
{
  T data[2] = {T{1.0, 2.0}, T{3.0, -4.0}};
  cuda::std::mdspan<T, cuda::std::dextents<int, 1>> x(data, 2);
  auto c = cuda::std::linalg::conjugated(x);
  auto v = c(0);
  printf("%-26s conjugated(x)(0) = (%g, %g)  [expected (1, -2)]  %s\n", name, re_(v), im_(v),
         im_(v) == -2 ? "ok" : "NOT CONJUGATED");
  auto ct = cuda::std::linalg::conjugate_transposed(cuda::std::mdspan<T, cuda::std::dextents<int, 2>>(data, 1, 2));
  auto w = ct(1, 0);
  printf("%-26s conjugate_transposed(1,0) = (%g, %g)  [expected (3, 4)]  %s\n", name, re_(w), im_(w),
         im_(w) == 4 ? "ok" : "NOT CONJUGATED");
}

int main()
{
  check<cuda::std::complex<double>>("cuda::std::complex<double>");
  check<std::complex<double>>("std::complex<double>");
  check<user::cplx>("user::cplx (ADL conj)");
#ifdef WITH_THRUST
  check<thrust::complex<double>>("thrust::complex<double>");
#endif
}
