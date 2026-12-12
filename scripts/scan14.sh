#!/bin/bash
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/numerics/simd/simd.bit
for f in popcount rotl shl bit_compress_expand bit_repeat bit_reverse byteswap bit_ceil; do
  echo "== $f: $(git show HEAD:$T/$f.pass.cpp | grep -oE '(cuda::)?(std::)?(simd::)?[a-z_]+\((vec|v|x|a|lhs|value|input)[^;]{0,40}' | sort -u | head -4 | tr '\n' ' ')"
done
git show HEAD:$T/rotl.pass.cpp | grep -nE "rotl\(" | head -4
git show HEAD:$T/bit_ceil.pass.cpp | grep -niE "precondition|representable|assert" | head -3
ls libcudacxx/include/cuda/std/__simd/bit/ | tr '\n' ' '; echo
