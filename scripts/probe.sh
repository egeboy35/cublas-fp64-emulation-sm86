#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
C=/root/lab/cccl-main
for d in -DPROBE_PACKED ""; do
  echo "== probe ${d:-unpacked}"
  /usr/local/cuda-13.5/bin/nvcc -std=c++20 -arch=sm_86 $d -I$C/libcudacxx/include -o /tmp/probe $R/src/e24/probe_int2double.cu 2>&1 | grep -E "error" -A3 | head -8 && /tmp/probe
done
echo "== uses in tests/docs/examples"
cd $C && git grep -n -E "__(int|uint|ll|ull|float)2double\b" -- libcudacxx/test docs examples | head -5
