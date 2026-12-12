#!/bin/bash
# apply the header part of PR #13216 on a copy of CCCL main and rerun the fma reproducer and E23
set -e
rm -rf /root/lab/cccl-pr13216
mkdir -p /root/lab/cccl-pr13216
cp -r /root/lab/cccl-main/libcudacxx /root/lab/cccl-pr13216/
cd /root/lab/cccl-pr13216
# the diff was saved from PowerShell (UTF-8 with BOM, CRLF); normalise it
sed -e '1s/^\xEF\xBB\xBF//' -e 's/\r$//' /mnt/c/Users/egeme/cuda135-lab/pr13216.diff > /tmp/pr13216.diff
git init -q . 2>/dev/null || true
git apply --include='libcudacxx/include/*' --whitespace=nowarn /tmp/pr13216.diff && echo "applied"
export PATH=/usr/local/cuda-13.5/bin:$PATH
B=/root/lab/build/e23
nvcc -std=c++20 -O2 -arch=sm_86 -fmad=false -Xcompiler -ffp-contract=off -Wno-deprecated-gpu-targets -I/root/lab/cccl-pr13216/libcudacxx/include -o $B/fma_min_pr /mnt/c/Users/egeme/cuda135-lab/repo/src/e23/fma_min.cu
$B/fma_min_pr | head -8
$B/fma_min_pr | grep -E 'gap  6[0-4]'
