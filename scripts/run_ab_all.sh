#!/usr/bin/env bash
# A/B/A: cuBLAS 13.6.0.2 (CUDA 13.3) -> 13.11.0.59 (CUDA 13.5.1) -> 13.6.0.2 again, same binaries, same session.
set -e
S=$(dirname "$0")
SMI=/usr/lib/wsl/lib/nvidia-smi
NEW=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib
OLD=/usr/local/cuda-13.3/lib64
for step in "A1 $OLD cublas13.6_run1" "B $NEW cublas13.11" "A2 $OLD cublas13.6_run2"; do
  set -- $step
  echo "=== $1: $3 ($($SMI --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader)) ==="
  bash $S/ab_cublas.sh "$2" "$3" > /dev/null
  echo "done $3 ($($SMI --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader))"
done
echo ALL_DONE
