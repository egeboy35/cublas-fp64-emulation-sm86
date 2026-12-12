#!/bin/bash
# run_e26.sh <src name> <main|36> [grep lines]
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e26
mkdir -p $B
case $2 in
  main) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
  36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
esac
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -fmad=false -Xcompiler -ffp-contract=off -Wno-deprecated-gpu-targets \
  -Xcompiler -fopenmp -DCCCL_ENABLE_FPTOOL $INC -o $B/$1_$2 $R/src/e26/$1.cu -lquadmath -lgomp 2>&1 | grep -E "error" | head -12
[ -x $B/$1_$2 ] || exit 1
$B/$1_$2 > $R/results/e26_$1_$2.txt 2>&1
grep -E "FAIL|first|^#" $R/results/e26_$1_$2.txt | cut -c1-240 | head -${3:-40}
