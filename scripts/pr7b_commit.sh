#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git branch --show-current
T=libcudacxx/test/libcudacxx/std/random/engine/lcg_modulus.pass.cpp
git add --sparse libcudacxx/include/cuda/std/__random/linear_congruential_engine.h $T
git commit -q -F /mnt/c/Users/egeme/cuda135-lab/pr/pr7b_commit.txt
git log --oneline -3
git show --stat HEAD | tail -4
grep -n '_OverflowOk    =' libcudacxx/include/cuda/std/__random/linear_congruential_engine.h
