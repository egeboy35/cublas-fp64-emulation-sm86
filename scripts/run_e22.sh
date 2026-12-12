#!/bin/bash
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e22
mkdir -p $B
nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets -Xcompiler -fno-strict-aliasing -o $B/charconv $R/src/e22/charconv.cu 2>&1 | grep -E "error" | head -20
$B/charconv 2>&1 | tee $R/results/e22_charconv.txt
