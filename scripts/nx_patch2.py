import pathlib

root = pathlib.Path("/root/lab/cccl-main")
h = root / "libcudacxx/include/cuda/std/__cmath/rounding_functions.h"
s = h.read_text()
old = """[[nodiscard]] _CCCL_API _Tp nexttoward(_Tp __x, long double __y) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::nexttowardf(::cuda::std::__nvfp16_to_float(__x), __y));
}"""
new = """[[nodiscard]] _CCCL_API _Tp nexttoward(_Tp __x, long double __y) noexcept
{
  // Stepping in float and rounding back would return __x, so step with nextafter towards the infinity on the side of
  // __y. The values of _Tp are exact in long double, so the comparisons are exact
  const long double __x_ld = ::cuda::std::__nvfp16_to_float(__x);
  if (__y != __y)
  {
    // returns a quiet NaN
    return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::__nvfp16_to_float(__x) + static_cast<float>(__y));
  }
  if (__x_ld == __y)
  {
    // returning y gives nexttoward(0, -0.0L) the sign of y
    return ::cuda::std::__nvfp16_from_float<_Tp>(static_cast<float>(__y));
  }
  constexpr float __inf = ::cuda::std::numeric_limits<float>::infinity();
  return ::cuda::std::nextafter(__x, ::cuda::std::__nvfp16_from_float<_Tp>(__x_ld < __y ? __inf : -__inf));
}"""
assert s.count(old) == 1, "header pattern"
h.write_text(s.replace(old, new))

t = root / "libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp"
s = t.read_text()
old = """  assert(eq(cuda::std::nexttoward(cuda::std::nexttoward(val, 10.0L), -10.0L), val));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::nexttowardf(cuda::std::nexttowardf(val, 10.0L), -10.0L), val));
  }
  else if constexpr (cuda::std::is_same_v<T, float>)
  {"""
new = """  assert(eq(cuda::std::nexttoward(cuda::std::nexttoward(val, 10.0L), -10.0L), val));
  if constexpr (!cuda::std::is_integral_v<T> && !cuda::std::is_same_v<T, long double>)
  {
    // val is only known at run time, which keeps the calls from being evaluated by the compiler
    const T one = val / val;
    const T eps = one * cuda::std::numeric_limits<T>::epsilon();
    assert(eq(cuda::std::nexttoward(one, 2.0L), one + eps));
    assert(eq(cuda::std::nexttoward(one, 0.0L), one - eps / T(2)));
    assert(eq(cuda::std::nexttoward(-one, -2.0L), -one - eps));
    assert(eq(cuda::std::nexttoward(one, 1.0L), one));
    assert(eq(cuda::std::nexttoward(cuda::std::numeric_limits<T>::max(), cuda::std::numeric_limits<long double>::infinity()), cuda::std::numeric_limits<T>::infinity()));
    assert(cuda::std::isnan(cuda::std::nexttoward(one, cuda::std::numeric_limits<long double>::quiet_NaN())));
  }
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::nexttowardf(cuda::std::nexttowardf(val, 10.0L), -10.0L), val));
  }
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {"""
assert s.count(old) == 1, "test pattern"
t.write_text(s.replace(old, new))
print("patched2")
