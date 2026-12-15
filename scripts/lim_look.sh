#!/bin/bash
cd /root/lab/cccl-main
G="git -c safe.directory=*"
if [ ! -d /root/lab/wt-lim ]; then
  $G worktree add -q -b fix-narrow-fp-limits-exponents /root/lab/wt-lim origin/main
fi
cd /root/lab/wt-lim
F=libcudacxx/include/cuda/std/__limits/numeric_limits_ext.h
grep -n "min_exponent\|max_exponent\|min_exponent10\|max_exponent10\|struct numeric_limits<\|class numeric_limits<\|__nv_fp" $F | head -80
echo "== tests"
D=libcudacxx/test/libcudacxx/std/language.support/support.limits/limits/numeric.limits.members
ls $D 2>/dev/null | head -40 || find libcudacxx/test -name "min_exponent*.pass.cpp"
find libcudacxx/test -name "min_exponent*.pass.cpp" -o -name "max_exponent.pass.cpp" -o -name "min_exponent10.pass.cpp" | head
