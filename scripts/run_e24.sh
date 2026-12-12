#!/bin/bash
# run_e24.sh <cvt|acc> <main|36|fix>: fix = main plus the fma fix (/root/lab/fmafix63 overlay)
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e24
mkdir -p $B
case $2 in
  main) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
  fix) INC="-I/root/lab/fmafix63 -I/root/lab/cccl-main/libcudacxx/include" ;;
  36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
esac
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -fmad=false -Xcompiler -ffp-contract=off -Wno-deprecated-gpu-targets \
  $INC -o $B/$1_$2 $R/src/e24/$1.cu 2>&1 | grep -E "error" | head -15
[ -x $B/$1_$2 ] || exit 1
$B/$1_$2 > $R/results/e24_$1_$2.txt 2>&1
grep -E "FAIL|first|^#" $R/results/e24_$1_$2.txt | cut -c1-260 | head -${3:-40}
