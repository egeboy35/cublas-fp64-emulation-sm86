#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e20
mkdir -p $B
for V in 13.5 13.3; do
  for O in 3 0; do
    echo "== nvcc $V, -O$O (device code -O$O)"
    /usr/local/cuda-$V/bin/nvcc -std=c++17 -O$O -Xptxas -O$O -arch=sm_86 -Wno-deprecated-gpu-targets -o $B/intr_${V}_O$O $R/src/e20/intrinsics.cu 2>&1 | grep -E "error" | head
    $B/intr_${V}_O$O
  done
done 2>&1 | tee $R/results/e20_intrinsics.txt
