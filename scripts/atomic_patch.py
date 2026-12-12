import pathlib

p = pathlib.Path("/root/lab/cccl-main/libcudacxx/include/cuda/std/__atomic/types/small.h")
s = p.read_text()

# 1. weak compare-exchange: exchange against the stored word when it holds the expected value with other upper bits
old = """  auto const __actual   = ::cuda::std::__atomic_small_from_32<_Tp>(__temp_expected);
  constexpr auto __mask = static_cast<decltype(__temp_expected)>((1u << (8 * sizeof(_Tp))) - 1);
  if (!__ret)
  {
    if (0 == ::cuda::std::__atomic_memcmp(::cuda::std::addressof(__actual), __expected, sizeof(_Tp)))
    {
      ::cuda::std::__atomic_fetch_and_dispatch(
        ::cuda::std::addressof(__a->__a_value), __mask, memory_order_relaxed, _Sco{});
    }
    else
    {
      *__expected = __actual;
    }
  }
  return __ret;
}"""
new = """  if (__ret)
  {
    return true;
  }
  auto const __actual = ::cuda::std::__atomic_small_from_32<_Tp>(__temp_expected);
  if (0 == ::cuda::std::__atomic_memcmp(::cuda::std::addressof(__actual), __expected, sizeof(_Tp)))
  {
    // The stored word holds the expected value, but its bits above _Tp are not the extension of that value: a
    // wrapping fetch_add or fetch_sub leaves them as the carry or borrow left them. Exchange against the stored word.
    if (::cuda::std::__atomic_compare_exchange_weak_dispatch(
          ::cuda::std::addressof(__a->__a_value),
          ::cuda::std::addressof(__temp_expected),
          ::cuda::std::__atomic_small_to_32(__value),
          __success,
          __failure,
          _Sco{}))
    {
      return true;
    }
  }
  *__expected = ::cuda::std::__atomic_small_from_32<_Tp>(__temp_expected);
  return false;
}"""
assert s.count(old) == 1, "weak cas"
s = s.replace(old, new)

# 2. fetch_max / fetch_min: always compare as _Tp
def body(less_args):
    return """{
  using _Tp                                             = __atomic_underlying_t<_Sto>;
  constexpr bool __is_supported_extended_floating_point = __is_extended_floating_point_v<_Tp> && sizeof(_Tp) == 2;
  static_assert(is_integral_v<_Tp> || __is_supported_extended_floating_point);
  // Compare as _Tp: a wrapping fetch_add or fetch_sub can leave bits above _Tp in the 32-bit storage, so the 32-bit
  // operation on the stored word would not compare the values
  auto __expected =
    ::cuda::std::__atomic_load_dispatch(::cuda::std::addressof(__a->__a_value), memory_order_relaxed, _Sco{});
  while (true)
  {
    const auto __old     = ::cuda::std::__atomic_small_from_32<_Tp>(__expected);
    const auto __desired = ::cuda::std::__cuda_atomic_less(""" + less_args + """) ? _Tp(__val) : __old;
    if (::cuda::std::__atomic_compare_exchange_strong_dispatch(
          ::cuda::std::addressof(__a->__a_value),
          ::cuda::std::addressof(__expected),
          ::cuda::std::__atomic_small_to_32(__desired),
          __order,
          __order,
          _Sco{}))
    {
      return __old;
    }
  }
}"""

for name, args in (("max", "__old, _Tp(__val)"), ("min", "_Tp(__val), __old")):
    sig = "auto __atomic_fetch_%s_dispatch(_Sto* __a, _Up __val, memory_order __order, _Sco = {})\n  -> __atomic_underlying_t<_Sto>\n" % name
    assert s.count(sig) == 1, sig
    i = s.index(sig) + len(sig)
    assert s[i] == "{"
    j = s.index("\n}\n", i) + 2
    s = s[:i] + body(args) + s[j:]

p.write_text(s)
print("patched")
