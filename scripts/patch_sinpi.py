import re, sys

root = "/root/lab/wt-sinpi/libcudacxx/include/cuda/__fp/"
p = root + "fpmp_math_impl_trig.h"
s = open(p).read()

def rep(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"expected {count} match(es), found {n}: {old[:80]!r}")
    s = s.replace(old, new)

rep("#include <cuda/std/__cmath/isfinite.h>\n",
    "#include <cuda/std/__cmath/isfinite.h>\n#include <cuda/std/__cmath/rounding_functions.h>\n")

rep(" * fp64mp2 remains a double-precision fallback, the same at every level.\n",
    " * fp64mp2 splits both limbs the same way, multiplies the folded f by a pi\n"
    " * pair and evaluates the kernel of sin and cos, the same at every level.\n")

core = r'''/*
 * --------------------------------------------------------------------
 * Sine and cosine of pi*x (fp64mp2)
 * --------------------------------------------------------------------
 * x = n + f, |f| <= 1/2. Each limb is split into its nearest integer and its
 * fraction, both exact, so the parity of n counts the low limb at every
 * magnitude: (2^53, 1) is odd. f is folded into [-1/4, 1/4] as for fp32mp2,
 * multiplied by a pi pair and handed to the kernel of sin and cos. Below
 * 2^-500 the cubic term is under 2^-1000 of pi*f, so sinpi(f) = pi*f and
 * cospi(f) = 1; the product is then formed on f scaled by 2^500 so that its
 * low limb stays normal, and scaled back in two steps so that a denormal
 * result is rounded once.
 */
_CCCL_FPMP_CORE_API bool __internal_fpmp2_is_odd_integer(const double __n) noexcept
{
  // n / 2 is exact, and every double from 2^53 up is even.
  const double __h = __n * 0.5;
  return __h != ::cuda::std::trunc(__h);
}

/* pi * f for |f| <= 1/4: pi_hi + pi_lo is within 2^-109 of pi, and pi_lo * f_lo is dropped */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_pi_times(const double __f_hi, const double __f_lo, double* __a_hi, double* __a_lo) noexcept
{
  constexpr double __pi_hi = 0x1.921fb54442d18p+1;
  constexpr double __pi_lo = 0x1.1a62633145c07p-53;
  double __e;
  const double __p = ::cuda::__fpmp_two_mult_fma(__pi_hi, __f_hi, &__e);
  __e              = ::cuda::__fpmp_fma_rn(__pi_hi, __f_lo, ::cuda::__fpmp_fma_rn(__pi_lo, __f_hi, __e));
  *__a_hi          = ::cuda::__fpmp_fast_two_sum(__p, __e, __a_lo);
}

template <__fpmp2_trigpi_part _Part>
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi_core(
  const double __x_hi,
  const double __x_lo,
  double* __sin_hi,
  double* __sin_lo,
  double* __cos_hi,
  double* __cos_lo) noexcept
{
  if (!::cuda::std::isfinite(__x_hi) || !::cuda::std::isfinite(__x_lo))
  {
    *__sin_hi = ::cuda::std::numeric_limits<double>::quiet_NaN();
    *__sin_lo = 0.0;
    *__cos_hi = ::cuda::std::numeric_limits<double>::quiet_NaN();
    *__cos_lo = 0.0;
    return;
  }

  // v - rint(v) is exact for every double v, and at most 1/2 in magnitude.
  const double __n_hi = ::cuda::std::rint(__x_hi);
  const double __n_lo = ::cuda::std::rint(__x_lo);
  bool __odd = ::cuda::__internal_fpmp2_is_odd_integer(__n_hi) != ::cuda::__internal_fpmp2_is_odd_integer(__n_lo);
  double __f_lo;
  double __f_hi = ::cuda::__fpmp_two_sum(
    ::cuda::__fpmp_sub_rn(__x_hi, __n_hi), ::cuda::__fpmp_sub_rn(__x_lo, __n_lo), &__f_lo);
  // The two fractions can add up to more than a half. Subtracting 1 from a double in [1/2, 2] is
  // exact; the pair it leaves is renormalized after the fold.
  if (__f_hi > 0.5 || (__f_hi == 0.5 && __f_lo > 0.0))
  {
    __odd  = !__odd;
    __f_hi = ::cuda::__fpmp_sub_rn(__f_hi, 1.0);
  }
  else if (__f_hi < -0.5 || (__f_hi == -0.5 && __f_lo < 0.0))
  {
    __odd  = !__odd;
    __f_hi = ::cuda::__fpmp_add_rn(__f_hi, 1.0);
  }

  // sinpi of an integer has the sign of x (IEEE 754-2019, 9.2); the fraction of one is +0.
  const bool __exact_integer = (__f_hi == 0.0) && (__f_lo == 0.0);

  // Fold into [-1/4, 1/4] exactly as __internal_fpmp2_sincospi_core does for fp32mp2.
  int __q = 0;
  if (__f_hi > 0.25 || (__f_hi == 0.25 && __f_lo > 0.0))
  {
    __q    = 1;
    __f_hi = ::cuda::__fpmp_sub_rn(0.5, __f_hi);
    __f_lo = -__f_lo;
  }
  else if (__f_hi < -0.25 || (__f_hi == -0.25 && __f_lo < 0.0))
  {
    __q    = 3;
    __f_hi = ::cuda::__fpmp_add_rn(__f_hi, 0.5);
  }
  __f_hi = ::cuda::__fpmp_fast_two_sum(__f_hi, __f_lo, &__f_lo);

  double __s_hi = 0.0, __s_lo = 0.0, __c_hi = 1.0, __c_lo = 0.0;
  double __a_hi, __a_lo;
  if (::cuda::std::fabs(__f_hi) < 0x1p-500)
  {
    ::cuda::__internal_fpmp2_pi_times(__f_hi * 0x1p500, __f_lo * 0x1p500, &__a_hi, &__a_lo);
    __s_hi = (__a_hi * 0x1p-250) * 0x1p-250;
    __s_lo = (__a_lo * 0x1p-250) * 0x1p-250;
  }
  else if constexpr (_Part == __fpmp2_trigpi_part::__both)
  {
    ::cuda::__internal_fpmp2_pi_times(__f_hi, __f_lo, &__a_hi, &__a_lo);
    ::cuda::__internal_fpmp2_sin_or_cos_kernel(false, __a_hi, __a_lo, &__s_hi, &__s_lo);
    ::cuda::__internal_fpmp2_sin_or_cos_kernel(true, __a_hi, __a_lo, &__c_hi, &__c_lo);
  }
  else
  {
    // The one kernel the result is taken from after the swap below.
    ::cuda::__internal_fpmp2_pi_times(__f_hi, __f_lo, &__a_hi, &__a_lo);
    const bool __cosine = (_Part == __fpmp2_trigpi_part::__sine) == (__q != 0);
    double __v_hi, __v_lo;
    ::cuda::__internal_fpmp2_sin_or_cos_kernel(__cosine, __a_hi, __a_lo, &__v_hi, &__v_lo);
    __s_hi = __cosine ? 0.0 : __v_hi;
    __s_lo = __cosine ? 0.0 : __v_lo;
    __c_hi = __cosine ? __v_hi : 0.0;
    __c_lo = __cosine ? __v_lo : 0.0;
  }

  if (__q == 1)
  {
    const double __t_hi = __s_hi;
    const double __t_lo = __s_lo;
    __s_hi              = __c_hi;
    __s_lo              = __c_lo;
    __c_hi              = __t_hi;
    __c_lo              = __t_lo;
  }
  else if (__q == 3)
  {
    const double __t_hi = __s_hi;
    const double __t_lo = __s_lo;
    __s_hi              = -__c_hi;
    __s_lo              = -__c_lo;
    __c_hi              = __t_hi;
    __c_lo              = __t_lo;
  }
  if (__odd)
  {
    if (!__exact_integer)
    {
      __s_hi = -__s_hi;
      __s_lo = -__s_lo;
    }
    // 0 - c, not -c: cospi is +0 at every half-integer.
    __c_hi = 0.0 - __c_hi;
    __c_lo = -__c_lo;
  }
  if (__exact_integer)
  {
    // The sign of x is that of its high limb, or of the low one under a zero high limb.
    const double __sign = (__x_hi == 0.0 && __x_lo != 0.0) ? __x_lo : __x_hi;
    __s_hi              = ::cuda::std::copysign(0.0, __sign);
    __s_lo              = 0.0;
  }

  *__sin_hi = __s_hi;
  *__sin_lo = __s_lo;
  *__cos_hi = __c_hi;
  *__cos_lo = __c_lo;
}

'''

old_sinpi = '''/*
 * --------------------------------------------------------------------
 * Sine of pi*x sinpi(x) (fp64mp2) - double fallback
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_sinpi(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  double __xd = ::cuda::__fpmp2_to_double(__x_hi, __x_lo);
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (::cuda::__fpmp2_from_double(::sinpi(__xd), __res_hi, __res_lo);),
    (::cuda::__fpmp2_from_double(::cuda::std::sin(__xd * ::cuda::std::__numbers<double>::__pi()), __res_hi, __res_lo);))
}
'''
new_sinpi = core + '''/*
 * --------------------------------------------------------------------
 * Sine of pi*x sinpi(x) (fp64mp2)
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_sinpi(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  double __c_hi, __c_lo;
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__sine>(
    __x_hi, __x_lo, __res_hi, __res_lo, &__c_hi, &__c_lo);
}
'''
rep(old_sinpi, new_sinpi)

rep('''/*
 * --------------------------------------------------------------------
 * Cosine of pi*x cospi(x) (fp64mp2) - double fallback
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_cospi(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  double __xd = ::cuda::__fpmp2_to_double(__x_hi, __x_lo);
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (::cuda::__fpmp2_from_double(::cospi(__xd), __res_hi, __res_lo);),
    (::cuda::__fpmp2_from_double(::cuda::std::cos(__xd * ::cuda::std::__numbers<double>::__pi()), __res_hi, __res_lo);))
}
''', '''/*
 * --------------------------------------------------------------------
 * Cosine of pi*x cospi(x) (fp64mp2)
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_cospi(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  double __s_hi, __s_lo;
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__cosine>(
    __x_hi, __x_lo, &__s_hi, &__s_lo, __res_hi, __res_lo);
}
''')

rep('''/*
 * --------------------------------------------------------------------
 * Sine and cosine of pi*x sincospi(x, &s, &c) (fp64mp2) - double fallback
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi(
  const double __x_hi,
  const double __x_lo,
  double* __sin_hi,
  double* __sin_lo,
  double* __cos_hi,
  double* __cos_lo) noexcept
{
  double __xd = ::cuda::__fpmp2_to_double(__x_hi, __x_lo);
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      double __sd;
      double __cd;
      ::sincospi(__xd, &__sd, &__cd);
      ::cuda::__fpmp2_from_double(__sd, __sin_hi, __sin_lo);
      ::cuda::__fpmp2_from_double(__cd, __cos_hi, __cos_lo);
    }),
    ({
      double __xpi = __xd * ::cuda::std::__numbers<double>::__pi();
      ::cuda::__fpmp2_from_double(::cuda::std::sin(__xpi), __sin_hi, __sin_lo);
      ::cuda::__fpmp2_from_double(::cuda::std::cos(__xpi), __cos_hi, __cos_lo);
    }))
}
''', '''/*
 * --------------------------------------------------------------------
 * Sine and cosine of pi*x sincospi(x, &s, &c) (fp64mp2)
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi(
  const double __x_hi,
  const double __x_lo,
  double* __sin_hi,
  double* __sin_lo,
  double* __cos_hi,
  double* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__both>(
    __x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo);
}
''')
open(p, "w").write(s)

p2 = root + "fpmp_math.h"
t = open(p2).read()
old = '''      sinpi and cospi call sincospi. fp64mp2 stays on the double-precision
      fallback, the same at every level.
      Accuracy: 46 bits.'''
new = '''      sinpi and cospi call sincospi.
      Accuracy: 46 bits.
      fp64mp2 splits both limbs the same way, so the parity of n counts the
      low limb at every magnitude, multiplies the folded fraction by a pi
      pair and evaluates the Taylor kernel of sincos, the same at every
      level.  Below 2^-500 sinpi(f) = pi*f on a scaled argument.'''
if t.count(old) != 1:
    sys.exit("fpmp_math.h anchor")
open(p2, "w").write(t.replace(old, new))
print("patched")
