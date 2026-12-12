#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cuda/__numeric
ls $I
for f in add_overflow.h mul_overflow.h div_overflow.h; do
  echo "=========== $f"
  sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' $I/$f | grep -v '^\s*$' | grep -v '^\s*//' | head -120
done
