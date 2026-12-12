#!/bin/bash
# usage: run_e18.sh <cuda version for nvcc and cusparse> [filter]
V=${1:-13.3}
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e18
mkdir -p $B
# both toolkits ship libcusparse.so.12; pick the one that matches the compiler
export LD_LIBRARY_PATH=/usr/local/cuda-$V/lib64:$LD_LIBRARY_PATH
/usr/local/cuda-$V/bin/nvcc -std=c++17 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets -o $B/cusparse_$V $R/src/e18/cusparse_check.cu -lcusparse 2>&1 | grep -E "error" | head -30
$B/cusparse_$V ${2:-all} 2>&1 | tee $R/results/e18_cusparse_${V}_${2:-all}.txt
