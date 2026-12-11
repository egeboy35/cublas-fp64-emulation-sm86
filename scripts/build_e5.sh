#!/bin/bash
# Build E5 (DeviceBatchedTopK) with CUDA 13.5 / CCCL 3.5
cd /mnt/c/Users/egeme/cuda135-lab/repo
mkdir -p /root/lab/bin results
NVCC=/usr/local/cuda-13.5/bin/nvcc
$NVCC -O3 -std=c++20 -arch=sm_86 $EXTRA -o /root/lab/bin/e5_topk${SUFFIX} src/e5/batched_topk.cu 2>&1 | grep -v "Wno-deprecated" | head -${LINES_MAX:-60}
echo "exit=${PIPESTATUS[0]}"
