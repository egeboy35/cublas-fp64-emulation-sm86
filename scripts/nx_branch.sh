#!/bin/bash
cd /root/lab/cccl-main || exit 1
rm -f .commit
git sparse-checkout add libcudacxx/test/libcudacxx/std/numerics/c.math libcudacxx/test/libcudacxx/std/numerics/simd/simd.math 2>&1 | tail -2
git checkout -q -b fix-nvfp16-nextafter origin/main && git branch --show-current
F=libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp
grep -n 'nextafter' $F | head -30
grep -nE 'nextafter|__half|bfloat16' libcudacxx/test/libcudacxx/std/numerics/simd/simd.math/nextafter.pass.cpp | head -15
grep -rn 'nextafter' libcudacxx/include/cuda/std/__simd/math/*.h | head -5
