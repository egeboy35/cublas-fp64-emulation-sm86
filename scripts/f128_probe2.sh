#!/bin/bash
S=/mnt/c/Users/egeme/cuda135-lab/repo/src/e26/f128_host.cu
I=-I/root/lab/cccl-main/libcudacxx/include
for std in c++20 gnu++20; do
  echo "== g++ -std=$std"
  g++ -std=$std -x c++ $I -I/usr/local/cuda-13.5/include -o /tmp/f128g $S 2>&1 | grep -E "error|note: candidate" | head -4 | cut -c1-220
  [ -x /tmp/f128g ] && /tmp/f128g && rm -f /tmp/f128g
  echo "== nvcc sm_86 -std=$std"
  /usr/local/cuda-13.5/bin/nvcc -std=$std -arch=sm_86 $I -o /tmp/f128 $S 2>&1 | grep -E "error|function \"" | head -6 | cut -c1-220
  [ -x /tmp/f128 ] && /tmp/f128 && rm -f /tmp/f128
done
echo '#include <cuda/std/cmath>
_CCCL_HAS_INT128() _CCCL_HAS_FLOAT128() __SIZEOF_FLOAT128__' | g++ -std=c++20 -x c++ -E -P $I -I/usr/local/cuda-13.5/include - 2>/dev/null | tail -1
