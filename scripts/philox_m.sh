#!/bin/bash
cd /root/lab/wt-philox
git show --stat 0505970 | tail -4
F=libcudacxx/include/cuda/std/__random/philox_engine.h
T=libcudacxx/test/libcudacxx/std/random/engine/philox_word_size.pass.cpp
O=/root/lab/ovl_philox_miscco/cuda/std/__random; mkdir -p $O; git show 0505970:$F > $O/philox_engine.h
echo "## standalone (w=128, w=100) with miscco's 0505970"
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -diag-suppress 23 -I/root/lab/ovl_philox_miscco -Ilibcudacxx/include /mnt/c/Users/egeme/cuda135-lab/repo/src/e29/philox128.cu -o /tmp/ph128m 2>/dev/null && /tmp/ph128m
echo "## my test file against miscco's header"
export CCCL_ROOT=/root/lab/wt-philox
bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh $T phm 17 /root/lab/ovl_philox_miscco | tail -1
echo "## does 0505970 add tests?"
git show 0505970 -- libcudacxx/test | grep -c '^+' 
git show 0505970 -- libcudacxx/test | grep '^+.*128' | head -8
