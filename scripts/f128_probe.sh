#!/bin/bash
# f128_probe.sh: compile f128_host.cu for several targets and CCCL trees
S=/mnt/c/Users/egeme/cuda135-lab/repo/src/e26/f128_host.cu
N=/usr/local/cuda-13.5/bin/nvcc
for tree in main 36 135; do
  case $tree in main) I="-I/root/lab/cccl-main/libcudacxx/include";; 36) I="-I/root/lab/cccl-36/libcudacxx/include";; 135) I="";; esac
  for d in "" "-DUSE_SQRT"; do
    for a in sm_86 sm_100; do
      r=$($N -std=c++20 -arch=$a $d $I -o /tmp/f128 $S 2>&1 | grep -cE "error")
      echo "$tree ${d:-remainder} $a: $( [ $r = 0 ] && echo "compiles, prints $(/tmp/f128 2>/dev/null || echo n/a)" || echo "$r errors")"
    done
  done
done
$N -std=c++20 -arch=sm_86 -I/root/lab/cccl-main/libcudacxx/include -o /tmp/f128 $S 2>&1 | grep error | head -2 | cut -c1-200
g++ -std=c++20 -x c++ -I/root/lab/cccl-main/libcudacxx/include -I/usr/local/cuda-13.5/include -o /tmp/f128g $S 2>&1 | grep -c error; /tmp/f128g
