#!/bin/bash
for d in /root/lab/cccl-36/libcudacxx/include /usr/local/cuda-13.5/targets/x86_64-linux/include/cccl; do
  echo "== $d"
  grep -rn -A4 'nvfp16_v<_Tp>)' "$d/cuda/std/__cmath/rounding_functions.h" 2>/dev/null | grep -A3 nextafter | head -8
  grep -rn 'nextafter' "$d/cuda/std/__cmath/"*.h 2>/dev/null | grep -iE 'half|bfloat|nvfp16|nvbf16' | head -5
done
cd /root/lab/cccl-main
git log --oneline -3 -- libcudacxx/include/cuda/std/__cmath/rounding_functions.h
