#!/bin/bash
# usage: run_fma16.sh [main|36|135]
D=/mnt/c/Users/egeme/cuda135-lab/repo
T=${1:-main}
case $T in
  135) INC="" ;;
  36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
  *) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
esac
mkdir -p /root/lab/build/e29
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 $INC $D/src/e29/fma16.cu -o /root/lab/build/e29/fma16_$T 2>&1 | grep -E 'error' | head
g++ -O2 $D/src/e29/fma16_ref.cpp -o /root/lab/build/e29/fma16_ref -lquadmath 2>&1 | grep error | head
/root/lab/build/e29/fma16_$T /root/lab/fma16_$T.bin && /root/lab/build/e29/fma16_ref /root/lab/fma16_$T.bin | tee $D/results/e29_fma16_$T.txt
