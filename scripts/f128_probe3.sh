#!/bin/bash
S=/mnt/c/Users/egeme/cuda135-lab/repo/src/e26/f128_host.cu
for a in sm_86 sm_100; do
  /usr/local/cuda-13.5/bin/nvcc -std=c++20 -Xcompiler -std=gnu++20 -arch=$a -I/root/lab/cccl-main/libcudacxx/include -o /tmp/f128 $S 2>&1 | grep -E "error" | head -2 | cut -c1-200
  echo "$a: $(/tmp/f128 2>&1)"
  rm -f /tmp/f128
done
