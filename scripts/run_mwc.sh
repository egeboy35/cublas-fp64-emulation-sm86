#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e26; mkdir -p $B
C=/root/lab/cccl-main
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets -I$C/libcudacxx/include -I$C/cudax/include -o $B/mwc $R/src/e26/mwc.cu 2>&1 | grep -E "error" | head -8
$B/mwc | tee $R/results/e26_mwc_main.txt
