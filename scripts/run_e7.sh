#!/bin/bash
# E7: BLAS semantics of FP64 emulation, cuBLAS 13.6.0.2 (CUDA 13.3) vs 13.11.0.59 (CUDA 13.5.1), same binary.
cd /mnt/c/Users/egeme/cuda135-lab/repo
NEW=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib
OLD=/usr/local/cuda-13.3/lib64
/usr/local/cuda-13.3/bin/nvcc -O3 -std=c++17 -arch=sm_86 -o /root/lab/bin/e7_blas src/e7/blas_semantics.cu -lcublas 2>&1 | head -20
N=${1:-256}
LD_LIBRARY_PATH=$OLD /root/lab/bin/e7_blas $N > results/e7_blas_semantics_13.6_n$N.txt 2>&1
LD_LIBRARY_PATH=$NEW:$OLD /root/lab/bin/e7_blas $N > results/e7_blas_semantics_13.11_n$N.txt 2>&1
paste -d'|' results/e7_blas_semantics_13.6_n$N.txt results/e7_blas_semantics_13.11_n$N.txt | sed 's/|/   ||   /' | cut -c1-260
