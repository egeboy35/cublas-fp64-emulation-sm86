#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
C=/root/lab/cccl-main
NVCC=/usr/local/cuda-13.5/bin/nvcc
mkdir -p /root/lab/build/dbg
for v in orig fix; do
  INC=""
  [ $v = orig ] && INC="-I/root/lab/orig_fma"
  [ -n "$1" ] && [ $v = fix ] && INC="-I$1"
  $NVCC -std=c++17 -arch=sm_86 $INC -I$C/libcudacxx/include -o /root/lab/build/dbg/cancel_$v $R/src/e23/cancel_dbg.cu 2>&1 | grep error | head
  echo "== $v ${INC}"
  /root/lab/build/dbg/cancel_$v
done
