#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e16
mkdir -p $B
for V in 13.5 13.3; do
  echo "== CUDA $V (bundled CCCL)"
  /usr/local/cuda-$V/bin/nvcc -std=c++17 -arch=sm_86 -Wno-deprecated-gpu-targets -o $B/ipow_min_$V $R/src/e16/ipow_min.cu && $B/ipow_min_$V
done
echo "== CCCL main $(cd /root/lab/cccl-main && git log -1 --format=%h)"
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -Wno-deprecated-gpu-targets \
  -I/root/lab/cccl-main/libcudacxx/include -o $B/ipow_min_main $R/src/e16/ipow_min.cu && $B/ipow_min_main
echo "== ipow.h main vs 3.5.0"
diff <(sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' /usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cuda/__cmath/ipow.h) \
     <(sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' /root/lab/cccl-main/libcudacxx/include/cuda/__cmath/ipow.h) && echo IDENTICAL
echo "== ipow.h in 13.3"
grep -n "__lz\|__shift" /usr/local/cuda-13.3/targets/x86_64-linux/include/cccl/cuda/__cmath/ipow.h
