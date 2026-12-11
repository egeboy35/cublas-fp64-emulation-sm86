#!/bin/bash
# Shallow, sparse clone of CCCL main (headers only: cub, libcudacxx, thrust) to test whether a bug is already fixed.
set -e
cd /root/lab
rm -rf cccl-main
git clone --depth 1 --filter=blob:none --sparse https://github.com/NVIDIA/cccl.git cccl-main 2>&1 | tail -2
cd cccl-main
git sparse-checkout set cub/cub libcudacxx/include thrust/thrust 2>&1 | tail -2
git rev-parse HEAD > .commit
git log -1 --format='%H %cd' >> .commit
du -sh .git . | tr '\n' ' '; echo
cat .commit
