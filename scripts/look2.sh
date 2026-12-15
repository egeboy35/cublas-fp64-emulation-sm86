#!/bin/bash
cd /root/lab/wt-conj
grep -n -B2 -A12 'GCC, <, 12' libcudacxx/include/cuda/std/__ranges/access.h | head -60
echo "=== conj overloads"
grep -n 'conj(' libcudacxx/include/cuda/std/__complex/*.h | head -20
echo "=== transposed test main"
cd /root/lab/cccl-main
git show fix-linalg-transposed-layout:libcudacxx/test/libcudacxx/std/linalg/layouts/transposed_custom_layout.pass.cpp | grep -n 'TEST_CONSTEXPR\|static_assert\|int main\|test()' | head -20
git log --oneline -3 fix-linalg-transposed-layout
echo "=== ilogb branch (miscco) logarithms.h"
git diff main fork/fix-ilogb-subnormal -- libcudacxx/include/cuda/std/__cmath/logarithms.h | head -150
