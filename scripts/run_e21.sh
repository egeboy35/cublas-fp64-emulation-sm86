#!/bin/bash
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e21
mkdir -p $B
time nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets -o $B/overflow $R/src/e21/overflow.cu 2>&1 | grep -E "error" | head -30
$B/overflow 2>&1 | tee $R/results/e21_overflow.txt
