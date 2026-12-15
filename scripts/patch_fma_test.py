import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


rep("//  Unit test: fp64emu fma when the result is far below the product.\n",
    "//  Unit test: fp64emu and fp64emu_unpacked fma when the result is far below\n//  the product.\n")
rep("//  as well.\n", "//  as well. The packed and the unpacked types share the fma core.\n")

rep("""  assert(same_bits((double) cuda::__fma_rd(a, b, c), ref));
}
""", """  assert(same_bits((double) cuda::__fma_rd(a, b, c), ref));

  const auto ua = static_cast<cuda::fp64emu_unpacked>(da);
  const auto ub = static_cast<cuda::fp64emu_unpacked>(db);
  const auto uc = static_cast<cuda::fp64emu_unpacked>(dc);
  assert(same_bits((double) fma(ua, ub, uc), ref));
  assert(same_bits((double) cuda::__fma_rn(ua, ub, uc), ref));
}
""")

rep("""  assert(same_bits((double) cuda::__fma_rd(a, b, c), -0.0));
}
""", """  assert(same_bits((double) cuda::__fma_rd(a, b, c), -0.0));

  const auto ua = static_cast<cuda::fp64emu_unpacked>(da);
  const auto ub = static_cast<cuda::fp64emu_unpacked>(db);
  const auto uc = static_cast<cuda::fp64emu_unpacked>(dc);
  assert(same_bits((double) fma(ua, ub, uc), 0.0));
  assert(same_bits((double) cuda::__fma_rn(ua, ub, uc), 0.0));
}
""")
open(dst, "w").write(s)
print("ok")
