#!/bin/bash
# Apply the open fix for cccl#12993 (PR #13008, rfa.cuh only) on top of CCCL main and re-run the gpu_to_gpu reproducer,
# to separate already-reported symptoms (large double sums) from new ones (zeros, infinities).
set -e
cd /root/lab
rm -rf cccl-pr13008 && cp -r cccl-main cccl-pr13008
sed 's/\r$//' /mnt/c/Users/egeme/cuda135-lab/pr13008.diff > /tmp/pr13008.diff
cd cccl-pr13008 && git apply --include='cub/cub/detail/rfa.cuh' /tmp/pr13008.diff && git diff --stat
cd /mnt/c/Users/egeme/cuda135-lab/repo
M=/root/lab/cccl-pr13008
/usr/local/cuda-13.5/bin/nvcc -O2 -std=c++20 -arch=sm_86 -I$M/cub -I$M/libcudacxx/include -I$M/thrust -o /tmp/g2g_pr src/e10/g2g_min.cu 2>&1 | grep -v Wno | head
echo "== CCCL main $(head -c 12 /root/lab/cccl-main/.commit) + PR #13008 (rfa.cuh)" | tee -a results/e10_g2g_min.txt
/tmp/g2g_pr | tee -a results/e10_g2g_min.txt
