#!/bin/bash
# build one test against CCCL main headers: run_main.sh <src path relative to repo> <name> [args]
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/main
mkdir -p $B
INC="-I/root/lab/cccl-main/libcudacxx/include -I/root/lab/cccl-main/cub -I/root/lab/cccl-main/thrust"
nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets $INC -o $B/$2 $R/$1 2>&1 | grep -E "error" | head -20
$B/$2 $3 2>&1 | tee $R/results/${2}_cccl_main.txt
