#!/bin/bash
# E6b: single-call (env) CUB API overhead vs classic two-phase, CUDA 13.5 / CCCL 3.5, WSL2.
cd /mnt/c/Users/egeme/cuda135-lab/repo
NVCC=/usr/local/cuda-13.5/bin/nvcc
OUT=results/e6_single_call_overhead${1}.txt
$NVCC -O3 -std=c++20 -arch=sm_86 -o /root/lab/bin/e6_overhead src/e6/single_call_overhead.cu 2>&1 | head -20
echo "# gpu $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader 2>/dev/null)" > $OUT
echo "# driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null), $(uname -r)" >> $OUT
/root/lab/bin/e6_overhead 2>&1 | tee -a $OUT
