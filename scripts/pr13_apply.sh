#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git checkout -q main && git checkout -q -b fix-hypot3-overflow
git branch --show-current
# original header for before/after runs
O=/root/lab/ovl_hypot_orig
rm -rf $O; mkdir -p $O/cuda/std/__cmath
git show main:libcudacxx/include/cuda/std/__cmath/hypot.h > $O/cuda/std/__cmath/hypot.h
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr13_patch.py
/root/lab/cf/bin/clang-format -i libcudacxx/include/cuda/std/__cmath/hypot.h
git diff --stat
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_hypot3_sweep.sh
bash $S /root/lab/cccl-main/libcudacxx/include fix
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I/root/lab/cccl-main/libcudacxx/include src/e29/hypot3.cu -o /tmp/hypot3f -lquadmath && /tmp/hypot3f | tee results/e29_hypot3_fix.txt
