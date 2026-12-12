#!/bin/bash
# default nvcc dialect, host-only __float128 calls in a .cu; also the same file as host C++ (g++ default dialect)
S=/mnt/c/Users/egeme/cuda135-lab/repo/src/e26/f128_host.cu
for tree in main 36 135; do
  case $tree in main) I="-I/root/lab/cccl-main/libcudacxx/include";; 36) I="-I/root/lab/cccl-36/libcudacxx/include";; 135) I="-I/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl";; esac
  for d in "-DUSE_SQRT" ""; do
    r=$(/usr/local/cuda-13.5/bin/nvcc -arch=sm_86 $d $I -o /tmp/f128 $S 2>&1 | grep -cE " error")
    g=$(g++ -x c++ $d $I -I/usr/local/cuda-13.5/include -o /tmp/f128g $S 2>&1 | grep -cE " error")
    echo "$tree ${d:-remainder}: nvcc sm_86 $r errors, g++ $g errors"
  done
done
