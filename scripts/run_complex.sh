#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -Xcompiler -fext-numeric-literals -I/root/lab/cccl-main/libcudacxx/include src/e29/complex_sweep.cu -o /tmp/cplx -lquadmath 2>&1 | grep -B2 -A6 error | head -40
/tmp/cplx | tee results/e29_complex_main.txt
