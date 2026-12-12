#!/bin/bash
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/numerics/simd
git ls-tree -r --name-only HEAD $T/simd.reductions $T/simd.permute $T/simd.mask.class | sed 's|.*/simd/||' | tr '\n' ' '; echo
git show HEAD:$T/simd.reductions/reduce_min_max.pass.cpp 2>/dev/null | grep -oE "simd::[a-z_]+\([^;]{0,50}" | sort -u | head -8
for f in $(git ls-tree -r --name-only HEAD $T/simd.reductions | head -12); do git show HEAD:$f | grep -oE "simd::[a-z_]+(<[^>]*>)?\([^;]{0,45}" | sort -u | head -3; done | sort -u | head -30
grep -nE "_CCCL_API[^;]*(reduce[a-z_]*)\(" libcudacxx/include/cuda/std/__simd/reductions.h | cut -c1-170 | head -12
