#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
cd $I/cuda/__cmath
for f in isqrt.h ipow.h mul_hi.h ceil_div.h round_up.h round_down.h uabs.h neg.h pow2.h; do
  echo "=================== $f"
  grep -n -E "_CCCL_API|_CCCL_REQUIRES|_CCCL_ASSERT|_CCCL_TEMPLATE|static_assert" $f | head -30
done
echo "=================== mul_hi body"
sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' mul_hi.h | grep -v '^\s*$' | head -80
echo "=================== tests in cccl-main?"
ls /root/lab/cccl-main 2>/dev/null
find /root/lab/cccl-main -path "*fast_mod_div*" 2>/dev/null | head
