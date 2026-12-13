#!/bin/bash
for inc in /root/lab/ovl_logb_orig2 /root/lab/cccl-main/libcudacxx/include; do
  echo "== $inc"
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -I$inc -I/root/lab/cccl-main/libcudacxx/include /mnt/c/Users/egeme/cuda135-lab/repo/src/e29/ilogb_issue_repro.cu -o /tmp/ir && /tmp/ir
done
