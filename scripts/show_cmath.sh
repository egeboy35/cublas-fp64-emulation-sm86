#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/__cmath
for f in round_up.h round_down.h abs_diff.h uabs.h neg.h min_max.h clamp.h; do
  echo "==== $f"
  grep -v -E '^#|^//|^$|_CCCL_BEGIN|_CCCL_END' $f | head -70
done
