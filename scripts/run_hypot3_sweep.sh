#!/bin/bash
# usage: run_hypot3_sweep.sh <include dir> <tag>
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$1 -I/root/lab/cccl-main/libcudacxx/include src/e29/hypot3_sweep.cu -o /tmp/hypot3s_$2 -lquadmath && /tmp/hypot3s_$2 | tee results/e29_hypot3_sweep_$2.txt
