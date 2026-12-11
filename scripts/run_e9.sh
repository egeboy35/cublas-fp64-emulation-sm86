#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++20 -arch=sm_86 -o /tmp/e9 src/e9/deferred_num_items.cu 2>&1 | grep -v Wno | grep -m8 "error\|warning" 
/tmp/e9 2>&1 | tee results/e9_deferred_num_items.txt
