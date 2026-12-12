#!/bin/bash
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e19
mkdir -p $B
nvcc -std=c++17 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets -o $B/ue5m3 $R/src/e19/ue5m3.cu 2>&1 | grep -E "error" | head -30
echo "build exit: ${PIPESTATUS[0]}"
$B/ue5m3 2>&1 | tee $R/results/e19_ue5m3.txt
