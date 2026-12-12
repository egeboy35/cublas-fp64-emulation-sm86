#!/bin/bash
# usage: run_e16.sh [build|run] [filter]
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e16
mkdir -p $B
if [ "$1" != "run" ]; then
  nvcc -std=c++20 -O3 -arch=sm_86 -Xcompiler -O2 -Wno-deprecated-gpu-targets -o $B/intmath $R/src/e16/intmath.cu 2>&1 | grep -v "warning #" | head -60
  echo "build exit: ${PIPESTATUS[0]}"
fi
if [ "$1" != "build" ]; then
  $B/intmath ${2:-all} 2>&1
fi
