#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
for f in cuda/__cmath/ipow.h cuda/__cmath/isqrt.h cuda/__cmath/neg.h cuda/__cmath/pow2.h cuda/std/__bit/shr.h; do
  echo "=================== $f"
  sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' $I/$f | grep -v '^\s*$' | grep -v '^\s*//'
done
