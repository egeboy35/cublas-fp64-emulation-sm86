#!/bin/bash
cd /root/lab/wt-philox
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr4b_patch.py
F=libcudacxx/include/cuda/std/__random/philox_engine.h
T=libcudacxx/test/libcudacxx/std/random/engine/philox_word_size.pass.cpp
/root/lab/cf/bin/clang-format -i $F $T
git diff --stat
export CCCL_ROOT=/root/lab/wt-philox
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
for std in 17 20; do echo "philox_word_size c++$std: $(bash $S $T ph_$std $std | tail -1)"; done
for t in $(ls libcudacxx/test/libcudacxx/std/random/engine/philox*.pass.cpp | grep -v word_size); do echo "$(basename $t): $(bash $S $t phx_$(basename $t .pass.cpp) 17 | tail -1)"; done
echo "## new test with the fork head before this commit"
O=/root/lab/ovl_philox_prev/cuda/std/__random; mkdir -p $O; git show HEAD:$F > $O/philox_engine.h
bash $S $T ph_prev 17 /root/lab/ovl_philox_prev | grep -E 'Assertion|exit' | head -2
echo "## standalone check, host and device"
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -Ilibcudacxx/include /mnt/c/Users/egeme/cuda135-lab/repo/src/e29/philox128.cu -o /tmp/ph128n && /tmp/ph128n
