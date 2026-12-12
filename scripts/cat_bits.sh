#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
for f in cuda/std/__bit/bit_compress.h cuda/std/__bit/bit_expand.h cuda/std/__bit/bit_repeat.h cuda/std/__bit/shl.h; do
  echo "=================== $f"
  sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' $I/$f | grep -v '^\s*$'
done
