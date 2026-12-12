#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
for f in cuda/__numeric/isclose.h cuda/__cmath/fast_modulo_division.h cuda/__cmath/ilog.h; do
  echo "=================== $f"
  sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' $I/$f | grep -v '^\s*$' | grep -v '^\s*//'
done
