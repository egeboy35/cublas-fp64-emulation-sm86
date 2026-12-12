#!/bin/bash
A=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cuda/__numeric
M=/root/lab/cccl-main/libcudacxx/include/cuda/__numeric
for f in add_overflow.h div_overflow.h sub_overflow.h; do
  echo "== $f main vs 3.5.0"
  diff <(sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' $A/$f) <(sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' $M/$f) | head -40
done
ls /usr/local/cuda-13.3/targets/x86_64-linux/include/cccl/cuda/__numeric/
