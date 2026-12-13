#!/bin/bash
# int2double probe on current cccl-main checkout (no git grep: avoid lazy blob fetches)
export GIT_NO_LAZY_FETCH=1
R=/mnt/c/Users/egeme/cuda135-lab/repo
C=/root/lab/cccl-main
for d in -DPROBE_PACKED ""; do
  echo "== probe ${d:-unpacked}"
  /usr/local/cuda-13.5/bin/nvcc -std=c++20 -arch=sm_86 $d -I$C/libcudacxx/include -o /tmp/probe $R/src/e24/probe_int2double.cu 2>&1 | grep -E "error" -A3 | head -8 && /tmp/probe
done
grep -rn -E "__(int|uint|ll|ull|float)2double" $C/libcudacxx/include/cuda/__fpemu/*.h 2>/dev/null | head -12
ls $C/docs 2>/dev/null | head -3
grep -rln "int2double" $C/docs 2>/dev/null | head
