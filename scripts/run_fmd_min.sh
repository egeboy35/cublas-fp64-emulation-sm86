#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e16
mkdir -p $B
for V in 13.5 13.3; do
  echo "== CUDA $V (bundled CCCL)"
  /usr/local/cuda-$V/bin/nvcc -std=c++17 -arch=sm_86 -Wno-deprecated-gpu-targets -o $B/fmd_min_$V $R/src/e16/fmd_min.cu && $B/fmd_min_$V
done
echo "== CCCL main $(cd /root/lab/cccl-main && git log -1 --format=%h)"
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -Wno-deprecated-gpu-targets \
  -I/root/lab/cccl-main/libcudacxx/include -I/root/lab/cccl-main/cub -I/root/lab/cccl-main/thrust \
  -o $B/fmd_min_main $R/src/e16/fmd_min.cu && $B/fmd_min_main
