#!/bin/bash
# usage: run_unary16.sh [main|36|135]
D=/mnt/c/Users/egeme/cuda135-lab/repo
T=${1:-main}
case $T in
  135) INC="" ;;
  36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
  *) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
esac
mkdir -p /root/lab/build/e29
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 $INC $D/src/e29/unary16.cu -o /root/lab/build/e29/unary16_$T 2>&1 | grep -E 'error' | head
/root/lab/build/e29/unary16_$T | tee $D/results/e29_unary16_$T.txt
