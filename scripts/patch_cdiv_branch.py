import sys
p = "/root/lab/wt-cdiv/libcudacxx/include/cuda/std/__complex/complex.h"
s = open("/root/lab/complex_h_4dc159e.h").read()
old = """  int __ilogbw = 0;
  _Tp __a      = __z.real();
  _Tp __b      = __z.imag();
  _Tp __c      = __w.real();
  _Tp __d      = __w.imag();
  _Tp __logbw  = ::cuda::std::logb(::cuda::std::fmax(::cuda::std::fabs(__c), ::cuda::std::fabs(__d)));
"""
new = """  int __ilogbw = 0;
  _Tp __a      = __z.real();
  _Tp __b      = __z.imag();
  _Tp __c      = __w.real();
  _Tp __d      = __w.imag();
  // A finite divisor with one zero component divides each part of a finite dividend directly: one rounding per
  // part, and no scaling that could flush a small part next to a large one, as in (3e38f, 0x1p-149f) / (1, 0).
  if (__c == _Tp(0) || __d == _Tp(0))
  {
    if (::cuda::std::isfinite(__a) && ::cuda::std::isfinite(__b) && ::cuda::std::isfinite(__c + __d) && __c != __d)
    {
      return (__d == _Tp(0)) ? complex<_Tp>(__a / __c, __b / __c) : complex<_Tp>(__b / __d, -__a / __d);
    }
  }
  _Tp __logbw = ::cuda::std::logb(::cuda::std::fmax(::cuda::std::fabs(__c), ::cuda::std::fabs(__d)));
"""
if s.count(old) != 1:
    sys.exit("anchor not found")
open(p, "w").write(s.replace(old, new))
print("patched")
