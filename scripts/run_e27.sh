#!/bin/bash
# usage: [SRCDIR=e28] run_e27.sh <src name without .cu> <main|36|135> [extra nvcc flags]
D=/mnt/c/Users/egeme/cuda135-lab/repo
S=${SRCDIR:-e27}
N=$1; T=${2:-main}
case $T in
  135) INC="" ;;
  36) INC="-I/root/lab/cccl-36/libcudacxx/include -I/root/lab/cccl-36/cub -I/root/lab/cccl-36/thrust" ;;
  *) INC="-I/root/lab/cccl-main/libcudacxx/include -I/root/lab/cccl-main/cub -I/root/lab/cccl-main/thrust" ;;
esac
B=/root/lab/build/$S; mkdir -p $B
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets --extended-lambda $3 $INC $D/src/$S/$N.cu -o $B/${N}_$T > /tmp/build_${N}_$T.log 2>&1
if [ ! -x $B/${N}_$T ]; then grep -E 'error' /tmp/build_${N}_$T.log | head -8; echo "build failed"; exit 1; fi
$B/${N}_$T > $D/results/${S}_${N}_$T.txt 2>&1
echo "exit=$? $N $T"
