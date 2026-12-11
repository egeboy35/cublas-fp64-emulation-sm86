#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
NEW=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib
OLD=/usr/local/cuda-13.3/lib64
/usr/local/cuda-13.3/bin/nvcc -O2 -std=c++17 -arch=sm_86 -o /root/lab/bin/e12_l3 src/e7/level3_emulation.cu -lcublas 2>&1 | head -20
LD_LIBRARY_PATH=$OLD /root/lab/bin/e12_l3 256 2>&1 | tee results/e12_level3_13.6.txt
LD_LIBRARY_PATH=$NEW:$OLD /root/lab/bin/e12_l3 256 2>&1 | tee results/e12_level3_13.11.txt
