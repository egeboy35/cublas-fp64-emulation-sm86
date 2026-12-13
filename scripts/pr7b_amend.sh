#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
F=libcudacxx/include/cuda/std/__random/linear_congruential_engine.h
sed -i 's|// m = 2^n, or m = 0 (2^64)|// m = 2^n, or m = 0 (2^w)|' $F
/root/lab/cf/bin/clang-format -i $F
grep -n '_OverflowOk    =' $F
git add $F
git commit -q --amend --no-edit
git log --oneline -2
