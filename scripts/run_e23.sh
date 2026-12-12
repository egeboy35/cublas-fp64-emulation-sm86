#!/bin/bash
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e23
mkdir -p $B
INC="-I/root/lab/cccl-main/libcudacxx/include"
nvcc -std=c++20 -O2 -arch=sm_86 -fmad=false -Wno-deprecated-gpu-targets $INC -Xcompiler -ffp-contract=off -o $B/fpemu $R/src/e23/fpemu.cu 2>&1 | grep -E "error" | head -30
$B/fpemu 2>&1 | tee $R/results/e23_fpemu_cccl_main.txt
