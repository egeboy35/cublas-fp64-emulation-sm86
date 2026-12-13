#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda
for f in __cmath/abs_diff.h __cmath/ilog.h __cmath/ipow.h __cmath/isqrt.h __cmath/mul_hi.h __cmath/neg.h __cmath/uabs.h __cmath/pow2.h __numeric/*.h; do
  echo "=== $f"
  grep -nE '^\s*(\[\[nodiscard\]\] )?_CCCL_(API|HOST_API|DEVICE_API)|^template|^class|^struct|_CCCL_TEMPLATE|_CCCL_REQUIRES' $f | grep -vE '^\s*$' | head -30
done
