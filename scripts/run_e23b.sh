#!/bin/bash
export PATH=/usr/local/cuda-13.5/bin:$PATH
cd /root/lab/build/e23
R=/mnt/c/Users/egeme/cuda135-lab/repo
for V in main fix; do
  if [ $V = main ]; then INC="-I/root/lab/cccl-main/libcudacxx/include"; else INC="-I/root/lab/fmafix63 -I/root/lab/cccl-main/libcudacxx/include"; fi
  echo "== CCCL $V"
  nvcc -std=c++20 -O2 -arch=sm_86 -fmad=false -Xcompiler -ffp-contract=off -Wno-deprecated-gpu-targets $INC -o directed_$V $R/src/e23/directed.cu 2>&1 | grep -E error | head
  ./directed_$V
done 2>&1 | tee $R/results/e23_directed_rounding.txt
