#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
for T in main 36 135; do
  case $T in
    135) INC="" ;;
    36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
    *) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
  esac
  echo "=== $T"
  /usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 $INC $D/src/e29/ilogb_sub.cu -o /root/lab/build/e29/ilogb_$T 2>&1 | grep -E 'error' | head -3
  /root/lab/build/e29/ilogb_$T
done
