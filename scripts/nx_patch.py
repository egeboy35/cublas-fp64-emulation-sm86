import pathlib, sys

root = pathlib.Path("/root/lab/cccl-main")
h = root / "libcudacxx/include/cuda/std/__cmath/rounding_functions.h"
s = h.read_text()
old = """[[nodiscard]] _CCCL_API _Tp nextafter(_Tp __x, _Tp __y) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(
    ::cuda::std::nextafterf(::cuda::std::__nvfp16_to_float(__x), ::cuda::std::__nvfp16_to_float(__y)));
}"""
new = """[[nodiscard]] _CCCL_API _Tp nextafter(_Tp __x, _Tp __y) noexcept
{
  // Stepping in float and rounding back would return __x, so step on the 16-bit encoding
  using __storage_t _CCCL_NODEBUG = __fp_storage_of_t<_Tp>;
  constexpr __storage_t __sign    = __fp_sign_mask_of_v<_Tp>;
  constexpr __storage_t __exp     = __fp_exp_mask_of_v<_Tp>;

  const __storage_t __x_bits = ::cuda::std::__fp_get_storage(__x);
  const __storage_t __y_bits = ::cuda::std::__fp_get_storage(__y);
  const __storage_t __x_abs  = static_cast<__storage_t>(__x_bits & ~__sign);
  const __storage_t __y_abs  = static_cast<__storage_t>(__y_bits & ~__sign);

  // A sign-masked encoding greater than infinity represents a NaN.
  if (__x_abs > __exp || __y_abs > __exp)
  {
    // returns a quiet NaN
    return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::__nvfp16_to_float(__x)
                                                 + ::cuda::std::__nvfp16_to_float(__y));
  }
  if (__x_bits == __y_bits || (__x_abs == 0 && __y_abs == 0))
  {
    // returning y gives nextafter(0, -0) the sign of y
    return __y;
  }
  if (__x_abs == 0)
  {
    // the smallest subnormal with the sign of y
    return ::cuda::std::__fp_from_storage<_Tp>(static_cast<__storage_t>((__y_bits & __sign) | 1));
  }
  // moving away from zero increments the magnitude, which carries into the exponent and steps max to infinity, and
  // moving towards zero decrements it
  const bool __away = ((__x_bits ^ __y_bits) & __sign) == 0 && __y_abs > __x_abs;
  return ::cuda::std::__fp_from_storage<_Tp>(static_cast<__storage_t>(__away ? __x_bits + 1 : __x_bits - 1));
}"""
assert s.count(old) == 1, "header pattern"
h.write_text(s.replace(old, new))

t = root / "libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp"
s = t.read_text()
old = """  // __half and __nv_bfloat16 are skipped. They step in float and round back, so they don't move by one ulp
  if constexpr (cuda::std::is_floating_point_v<T>
#if _CCCL_HAS_FLOAT128()
                || cuda::std::is_same_v<T, __float128>
#endif // _CCCL_HAS_FLOAT128()
  )
  {"""
new = """  if constexpr (!cuda::std::is_integral_v<T>)
  {"""
assert s.count(old) == 1, "test pattern"
t.write_text(s.replace(old, new))
print("patched")
