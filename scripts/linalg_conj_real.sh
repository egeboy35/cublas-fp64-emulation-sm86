#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
C=/root/lab/cccl-main
O=/root/lab/ovl_conj
rm -rf $O; mkdir -p $O/cuda/std/__linalg
GIT_NO_LAZY_FETCH=1 git -C $C show main:libcudacxx/include/cuda/std/__linalg/conj_if_needed.h > $O/cuda/std/__linalg/conj_if_needed.h
for inc in "-I$O -I$C/libcudacxx/include" "-I$C/libcudacxx/include"; do
  echo "== $inc"
  /usr/local/cuda-13.5/bin/nvcc -std=c++20 -arch=sm_86 $inc $D/src/e28/linalg_conj_real.cu -o /tmp/lcr 2> /tmp/lcr.log && /tmp/lcr || grep error /tmp/lcr.log | head -3 | cut -c1-240
done
