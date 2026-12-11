#!/bin/bash
# E10: DeviceReduce determinism levels, CUDA 13.5 / CCCL 3.5, sm_86.
cd /mnt/c/Users/egeme/cuda135-lab/repo
NVCC=/usr/local/cuda-13.5/bin/nvcc
$NVCC -O3 -std=c++20 -arch=sm_86 -o /root/lab/bin/e10_det src/e10/reduce_determinism.cu 2>&1 | grep -v Wno | head -30
/root/lab/bin/e10_det 2>&1 | tee results/e10_reduce_determinism.txt
