#!/bin/bash
# special_min_b: Inf/NaN in B instead of A, cuBLAS 13.6.0.2 vs 13.11.0.59 (same binary).
cd /mnt/c/Users/egeme/cuda135-lab/repo
NEW=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib
OLD=/usr/local/cuda-13.3/lib64
/usr/local/cuda-13.3/bin/nvcc -O2 -std=c++17 -arch=sm_86 -o /tmp/smb src/special_min_b.cu -lcublas
for n in 256 1024; do
  LD_LIBRARY_PATH=$OLD /tmp/smb $n
  LD_LIBRARY_PATH=$NEW:$OLD /tmp/smb $n
done | tee results/followup_special_b.txt
