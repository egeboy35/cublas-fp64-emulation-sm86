#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
for tree in main 36; do
  case $tree in
    36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
    *) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
  esac
  for s in 0 1 2; do
    echo "== $tree STEP=$s"
    g++ -std=c++20 -DSTEP=$s $INC -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e28/linalg_transposed.cpp -o /tmp/lt 2> /tmp/lt.log && /tmp/lt || { grep -E 'error' /tmp/lt.log | head -4 | cut -c1-260; }
  done
done
echo "== nvcc main STEP=1"
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -arch=sm_86 -DSTEP=1 -x cu -I/root/lab/cccl-main/libcudacxx/include $D/src/e28/linalg_transposed.cpp -o /tmp/ltn 2>&1 | grep error | head -3 | cut -c1-260
