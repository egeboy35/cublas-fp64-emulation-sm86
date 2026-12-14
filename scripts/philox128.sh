#!/bin/bash
cd /root/lab/cccl-main
git diff --stat main fork/fix-philox-mulhilo | tail -4
H=libcudacxx/include/cuda/std/__random/philox_engine.h
for v in main fork/fix-philox-mulhilo; do
  O=/root/lab/ovl_philox_$(echo $v | tr '/' '_')/cuda/std/__random; mkdir -p $O
  git show $v:$H > $O/philox_engine.h
  echo "== $v"
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I/root/lab/ovl_philox_$(echo $v | tr '/' '_') -Ilibcudacxx/include /mnt/c/Users/egeme/cuda135-lab/repo/src/e29/philox128.cu -o /tmp/ph128 2>&1 | grep -m3 error
  /tmp/ph128
done
echo "== reference: w=128 n=2 10000th 0xbbf338301c8c3759e5b651197177f569, n=4 0x5f0feaff3d571d17747aa896f3900e78; w=100 n=2 0xf5cfe5fe27430e3aa4a42886a, n=4 0xf02281baedfa899676532ac38"
