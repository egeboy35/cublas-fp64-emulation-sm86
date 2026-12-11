#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
M=/root/lab/cccl-main
OUT=results/e14_minmax_nan.txt; : > $OUT
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++20 -arch=sm_86 -o /tmp/e14_35 src/e10/minmax_nan.cu 2>&1 | grep -m5 "error"
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++20 -arch=sm_86 -I$M/cub -I$M/libcudacxx/include -I$M/thrust -o /tmp/e14_main src/e10/minmax_nan.cu 2>&1 | grep -m5 "error"
echo "== CCCL 3.5.0 (CUDA 13.5)" | tee -a $OUT; /tmp/e14_35 2>&1 | tee -a $OUT
echo "== CCCL main $(head -c 12 $M/.commit)" | tee -a $OUT; /tmp/e14_main 2>&1 | tee -a $OUT
