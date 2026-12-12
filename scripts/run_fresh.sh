#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e26
I=-I/root/lab/cccl-main/libcudacxx/include
mkdir -p $B
g++ -std=gnu++20 -O2 -x c++ $I -I/usr/local/cuda-13.5/include -o $B/fresh_f128 $R/src/e26/fresh.cu -lquadmath 2>&1 | grep -E "error" | head -8
$B/fresh_f128 > $R/results/e26_fresh_f128_main.txt 2>&1; cut -c1-260 $R/results/e26_fresh_f128_main.txt
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets $I -o $B/fresh $R/src/e26/fresh.cu 2>&1 | grep -E "error" | head -8
$B/fresh > $R/results/e26_fresh_main.txt 2>&1; grep -E "FAIL|^#" $R/results/e26_fresh_main.txt
