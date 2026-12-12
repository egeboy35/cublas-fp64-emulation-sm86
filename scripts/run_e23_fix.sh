#!/bin/bash
export PATH=/usr/local/cuda-13.5/bin:$PATH
cd /root/lab/build/e23
nvcc -std=c++20 -O2 -arch=sm_86 -fmad=false -Xcompiler -ffp-contract=off -Wno-deprecated-gpu-targets -I/root/lab/fmafix63 -I/root/lab/cccl-main/libcudacxx/include -o fpemu_fix /mnt/c/Users/egeme/cuda135-lab/repo/src/e23/fpemu.cu
./fpemu_fix | tee /mnt/c/Users/egeme/cuda135-lab/repo/results/e23_fpemu_with_fma_fix.txt | grep -E 'fma|FAIL|failing'
