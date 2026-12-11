#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++20 -arch=sm_86 -o /tmp/e11 src/e3/scan_special.cu 2>&1 | grep -v Wno | head -20
/tmp/e11 2>&1 | tee results/e11_scan_special.txt
