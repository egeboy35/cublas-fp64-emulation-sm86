#!/bin/bash
# usage: run_cx.sh <main|36|135> [n]
D=/mnt/c/Users/egeme/cuda135-lab/repo
case $1 in
  135) INC=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl ;;
  36) INC=/root/lab/cccl-36/libcudacxx/include ;;
  *) INC=/root/lab/cccl-main/libcudacxx/include ;;
esac
B=/root/lab/build/cx; mkdir -p $B
g++ -O2 -c $D/src/e27/cx_ref.cpp -o $B/cx_ref.o || exit 1
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets -I$INC $D/src/e27/cx_sweep.cu $B/cx_ref.o -lquadmath -o $B/cx_$1 2>&1 | grep -E 'error' | head
$B/cx_$1 ${2:-65536} > $D/results/e27_cx_$1.txt
echo "done $1"
