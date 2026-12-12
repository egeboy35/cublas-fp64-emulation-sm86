#!/bin/bash
# try the one-token fix for the fpemu fma normalisation on a copy of CCCL main
set -e
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e23
for OFF in 64 63; do
  O=/root/lab/fmafix$OFF
  rm -rf $O; mkdir -p $O/cuda/__fp
  F=/root/lab/cccl-main/libcudacxx/include/cuda/__fp/fpemu_impl_fma.h
  cp $F $O/cuda/__fp/fpemu_impl_fma.h
  sed -i "s|(::cuda::std::countl_zero((uint64_t) (__m\[0\] + 64)))|(::cuda::std::countl_zero((uint64_t) __m[0]) + $OFF)|" $O/cuda/__fp/fpemu_impl_fma.h
  echo "== offset $OFF"; diff $F $O/cuda/__fp/fpemu_impl_fma.h || true
  INC="-I$O -I/root/lab/cccl-main/libcudacxx/include"
  nvcc -std=c++20 -O2 -arch=sm_86 -fmad=false -Xcompiler -ffp-contract=off -Wno-deprecated-gpu-targets $INC -o $B/fma_min_fix$OFF $R/src/e23/fma_min.cu
  $B/fma_min_fix$OFF | grep -E 'cuda::fma|wrong' | awk '{ if ($0 ~ /gap/) { if ($2+0 >= 60 || $3 != 0) print } else print }'
done
