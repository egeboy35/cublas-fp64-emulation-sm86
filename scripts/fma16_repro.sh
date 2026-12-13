#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
for inc in "-I/root/lab/ovl_fma -I/root/lab/cccl-main/libcudacxx/include" "-I/root/lab/cccl-main/libcudacxx/include" "-I/root/lab/cccl-36/libcudacxx/include"; do
  g++ -std=c++20 $inc -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e29/fma16_issue_repro.cpp -o /tmp/fr 2>&1 | grep -m3 error
  echo "$inc: $(/tmp/fr)"
done
