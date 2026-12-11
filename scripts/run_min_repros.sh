#!/bin/bash
# Build and run the three minimal reproducers used in the reports; record environment.
cd /mnt/c/Users/egeme/cuda135-lab/repo
N=/usr/local/cuda-13.5/bin/nvcc
OUT=results/min_repros.txt
{
  echo "# $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader), $(uname -r)"
  echo "# $($N --version | tail -2 | head -1)"
  echo "== recapture_min"
  $N -O2 -arch=sm_86 -o /tmp/recapture_min src/e4/recapture_min.cu -lcuda && /tmp/recapture_min
  echo "== g2g_min (CCCL bundled with CUDA 13.5)"
  $N -O2 -std=c++20 -arch=sm_86 -o /tmp/g2g_min src/e10/g2g_min.cu && /tmp/g2g_min
  echo "== mallocasync_cost"
  $N -O2 -arch=sm_86 -o /tmp/mac src/e6/mallocasync_cost.cu && /tmp/mac
} 2>&1 | tee $OUT
