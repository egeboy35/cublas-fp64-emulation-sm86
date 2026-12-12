#!/bin/bash
export PATH=/usr/local/cuda-13.5/bin:$PATH
cd /root/lab/build/e23
nvcc -std=c++20 -arch=sm_86 -fmad=false -Wno-deprecated-gpu-targets -I/root/lab/cccl-main/libcudacxx/include -o fpemu_issue /mnt/c/Users/egeme/cuda135-lab/reports/fpemu_issue_repro.cu && ./fpemu_issue
