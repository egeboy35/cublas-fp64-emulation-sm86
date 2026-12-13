#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git add --sparse libcudacxx/include/cuda/std/__complex/complex.h libcudacxx/include/cuda/std/__cmath/exponential_functions.h libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops/complex_divide_range.pass.cpp
git commit -q -F /mnt/c/Users/egeme/cuda135-lab/pr/pr15_commit.txt
git log --oneline -2
git show --stat HEAD | tail -4
