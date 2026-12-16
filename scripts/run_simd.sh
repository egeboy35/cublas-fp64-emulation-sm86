#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
mkdir -p /root/lab/wt-simd/e33
cp $R/src/e33/simd_vs_scalar.pass.cpp /root/lab/wt-simd/e33/
export CCCL_ROOT=/root/lab/wt-simd
for s in 17 20; do bash $R/scripts/cccl_test.sh e33/simd_vs_scalar.pass.cpp simd_$s $s 2>&1 | grep -v "^Device 0" | head -60; done
