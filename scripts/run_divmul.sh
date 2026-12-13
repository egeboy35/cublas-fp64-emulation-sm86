#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I/root/lab/cccl-main/libcudacxx/include src/e29/complex_divmul.cu -o /tmp/divmul -lquadmath 2>&1 | grep -B2 -A6 error | head -40
/tmp/divmul | tee results/e29_complex_divmul_main.txt
