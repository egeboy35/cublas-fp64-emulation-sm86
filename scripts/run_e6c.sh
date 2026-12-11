#!/bin/bash
# E6c: plain cudaMallocAsync cost with and without pool trimming; then E6b again for an A/B/A check.
cd /mnt/c/Users/egeme/cuda135-lab/repo
NVCC=/usr/local/cuda-13.5/bin/nvcc
$NVCC -O3 -std=c++17 -arch=sm_86 -o /root/lab/bin/e6_mallocasync src/e6/mallocasync_cost.cu 2>&1 | head
OUT=results/e6_mallocasync_cost.txt
echo "# driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null), $(uname -r)" > $OUT
/root/lab/bin/e6_mallocasync 2>&1 | tee -a $OUT
echo "== which memory resource does CUB use by default"
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
grep -rn "struct device_memory_resource" -A25 $I/cub/detail/ 2>/dev/null | grep -n "Malloc\|pool\|Pool\|allocate" | head -12
echo "== E6b repeat"
/root/lab/bin/e6_overhead 2>&1 | tee results/e6_single_call_overhead_run2.txt | grep "single-call /"
