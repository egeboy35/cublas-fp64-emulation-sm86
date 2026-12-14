import sys
p = "/root/lab/wt-cdiv/libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops/complex_divide_range.pass.cpp"
s = open(p).read()
def rep(old, new):
    global s
    if s.count(old) != 1:
        sys.exit("anchor: " + old[:60])
    s = s.replace(old, new)

rep("""  // the components of the dividend are too far apart to be scaled into the normal range together
  using limits     = cuda::std::numeric_limits<T>;
  const T large    = limits::max() / T(1024);
  const T smalls[] = {T(3) * limits::min(), T(3) * limits::denorm_min()};
  for (const T small : smalls)
  {
""", """  // the components of the dividend are too far apart to be scaled into the normal range together,
  // also next to the largest value, where scaling the dividend down would flush the small one
  using limits     = cuda::std::numeric_limits<T>;
  const T larges[] = {limits::max() / T(1024), limits::max()};
  const T smalls[] = {T(3) * limits::min(), T(3) * limits::denorm_min()};
  for (const T large : larges)
  {
    for (const T small : smalls)
    {
""")
rep("""    const cuda::std::complex<T> r = z / cuda::std::complex<T>(T(0), T(-2));
    assert(r.real() == -small / T(2));
    assert(r.imag() == large / T(2));
  }
}
""", """    const cuda::std::complex<T> r = z / cuda::std::complex<T>(T(0), T(-2));
    assert(r.real() == -small / T(2));
    assert(r.imag() == large / T(2));
    }
  }
}

// A divisor with a zero component next to the ends of the range: each part of the quotient is one division
TEST_FUNC void test_one_component_divisor()
{
  const cuda::std::complex<double> q =
    cuda::std::complex<double>(0x1p1023, 0x1p-1074) / cuda::std::complex<double>(0x1p-1022, 0.0);
  assert(cuda::std::isinf(q.real()) && q.real() > 0);
  assert(q.imag() == 0x1p-52);
  const cuda::std::complex<double> r =
    cuda::std::complex<double>(0x1p-1074, 0x1p1023) / cuda::std::complex<double>(0.0, 0x1p-1022);
  assert(cuda::std::isinf(r.real()) && r.real() > 0);
  assert(r.imag() == -0x1p-52);
}
""")
rep("""  test<double>();
  test_double();
  test_wide_components<double>();
""", """  test<double>();
  test_double();
  test_wide_components<double>();
  test_one_component_divisor();
""")
open(p, "w").write(s)
print("test patched")
