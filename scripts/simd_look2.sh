#!/bin/bash
cd /root/lab/wt-simd/libcudacxx
ls include/cuda/std/__simd/math include/cuda/std/__simd/bit | tr '\n' ' '; echo
ls test/libcudacxx/std/numerics/simd/simd.math | tr '\n' ' '; echo
grep -rhn "::cuda::std::[a-z0-9_]*(" include/cuda/std/__simd/math/*.h | grep -o "::cuda::std::[a-z0-9_]*(" | sort | uniq -c | sort -rn | head -30
echo ===
f=$(ls test/libcudacxx/std/numerics/simd/simd.math/*.pass.cpp | head -1); echo $f; sed -n '1,200p' $f | grep -v "^//" | head -60
