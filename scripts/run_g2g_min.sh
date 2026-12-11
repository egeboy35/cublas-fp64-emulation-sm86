#!/bin/bash
# Minimal gpu_to_gpu reproducer against the CCCL bundled with CUDA 13.5 (3.5.0), CUDA 13.3 (3.3.x),
# and CCCL main (headers only, downloaded as a tarball) if present in /root/lab/cccl-main.
cd /mnt/c/Users/egeme/cuda135-lab/repo
OUT=results/e10_g2g_min.txt; : > $OUT
for v in 13.5 13.3; do
  /usr/local/cuda-$v/bin/nvcc -O2 -std=c++20 -arch=sm_86 -o /tmp/g2g_$v src/e10/g2g_min.cu 2>&1 | grep -v Wno | head -5
  echo "== CUDA $v bundled CCCL" | tee -a $OUT
  /tmp/g2g_$v 2>&1 | tee -a $OUT
done
M=/root/lab/cccl-main
if [ -d $M/cub ]; then
  echo "== CCCL main $(cat $M/.commit 2>/dev/null) with nvcc 13.5" | tee -a $OUT
  /usr/local/cuda-13.5/bin/nvcc -O2 -std=c++20 -arch=sm_86 -I$M/cub -I$M/libcudacxx/include -I$M/thrust \
    -o /tmp/g2g_main src/e10/g2g_min.cu 2>&1 | grep -v Wno | head -20
  /tmp/g2g_main 2>&1 | tee -a $OUT
fi
