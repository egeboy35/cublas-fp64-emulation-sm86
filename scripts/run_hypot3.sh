#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I/root/lab/cccl-main/libcudacxx/include src/e29/hypot3.cu -o /tmp/hypot3 -lquadmath && /tmp/hypot3 | tee results/e29_hypot3_main.txt
