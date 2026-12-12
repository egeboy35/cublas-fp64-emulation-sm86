#!/bin/bash
set -e
cd /root/lab
if [ ! -d cccl-36 ]; then
  git clone -q --depth 1 --filter=blob:none --sparse --branch branch/3.6.x https://github.com/NVIDIA/cccl.git cccl-36
  cd cccl-36
  git sparse-checkout set libcudacxx/include cub/cub thrust/thrust
else
  cd cccl-36 && git pull -q --depth 1 origin branch/3.6.x || true
fi
cd /root/lab/cccl-36
git log -1 --format='%H %cd %s'
grep -m1 -n "CCCL_VERSION " libcudacxx/include/cuda/std/__cccl/version.h || grep -rn "define CCCL_VERSION" libcudacxx/include/cuda/std/__cccl/ | head -3
du -sh /root/lab/cccl-36
