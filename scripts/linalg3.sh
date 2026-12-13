#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
for inc in /root/lab/cccl-main/libcudacxx/include "/root/lab/ovl_linalg -I/root/lab/cccl-main/libcudacxx/include"; do
  echo "== -I$inc STEP=3"
  g++ -std=c++20 -DSTEP=3 -I$inc -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e28/linalg_transposed.cpp -o /tmp/lt3 2> /tmp/lt3.log && /tmp/lt3 || { grep -E 'error' /tmp/lt3.log | head -3 | cut -c1-260; }
done
