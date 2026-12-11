#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -O2 -arch=sm_86 -o /tmp/e15 src/e4/recapture.cu -lcuda 2>&1 | grep -m8 "error"
/tmp/e15 2>&1 | tee results/e15_recapture.txt
