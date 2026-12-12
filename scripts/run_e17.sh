#!/bin/bash
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e17
mkdir -p $B
nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets -o $B/find_sorted $R/src/e17/find_sorted.cu 2>&1 | grep -E "error|Error" | head -30
echo "build exit: ${PIPESTATUS[0]}"
$B/find_sorted 2>&1 | tee $R/results/e17_find_sorted.txt
