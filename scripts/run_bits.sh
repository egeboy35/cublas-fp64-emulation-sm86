#!/bin/bash
# usage: run_bits.sh <tree include dir> <tag>
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$1 src/e29/bits_sweep.cu -o /tmp/bits_$2 2>&1 | grep -v warning | head -30
/tmp/bits_$2 | tee results/e29_bits_$2.txt
