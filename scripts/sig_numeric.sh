#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cuda/__numeric
for f in add_overflow.h sub_overflow.h mul_overflow.h saturating_add_overflow.h saturating_sub_overflow.h saturating_mul_overflow.h saturating_div_overflow.h overflow_cast.h saturating_overflow_cast.h narrow.h; do
  echo "== $f"
  grep -n -A3 -E '^_CCCL_TEMPLATE|^template' $I/$f | grep -E 'TEMPLATE|template|_CCCL_API|_CCCL_HOST_DEVICE_API|bool [a-z_]+\(|overflow_result<.*> [a-z_]+\(|[a-z_]+\(.*__lhs' | head -12
done
echo "== saturating_div_overflow body"
sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' $I/saturating_div_overflow.h | grep -v '^\s*$' | grep -v '^\s*//' | head -60
