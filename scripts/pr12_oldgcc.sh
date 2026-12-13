#!/bin/bash
# force the !_CCCL_HAS_CONSTEXPR_BIT_CAST() branch of logb (the path used by old GCC) and run the sweep:
# once with the original header, once with the patched one
export GIT_NO_LAZY_FETCH=1
D=/mnt/c/Users/egeme/cuda135-lab/repo
NV=/usr/local/cuda-13.5/bin/nvcc
cd /root/lab/cccl-main
for which in original patched; do
  O=/root/lab/ovl_logb_$which
  rm -rf $O; mkdir -p $O/cuda/std/__cmath
  if [ $which = original ]; then git show main:libcudacxx/include/cuda/std/__cmath/logarithms.h > $O/cuda/std/__cmath/logarithms.h
  else cp libcudacxx/include/cuda/std/__cmath/logarithms.h $O/cuda/std/__cmath/logarithms.h; fi
  sed -i 's/#if _CCCL_HAS_CONSTEXPR_BIT_CAST()/#if 0/' $O/cuda/std/__cmath/logarithms.h
  echo "== fallback branch, $which header"
  $NV -std=c++20 -O2 -arch=sm_86 -I$O -Ilibcudacxx/include $D/src/e29/ilogb_sweep.cu -o /tmp/ilogb_fb 2>&1 | grep error | head -3
  /tmp/ilogb_fb
done
