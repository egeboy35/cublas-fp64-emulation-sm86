#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/numerics/c.math/fma_nvfp16_rounding.pass.cpp
git add --sparse libcudacxx/include/cuda/std/__cmath/fma.h libcudacxx/include/cuda/std/__floating_point/nvfp16.h $T
git commit -q -F /mnt/c/Users/egeme/cuda135-lab/pr/pr11_commit.txt
git log --oneline -2
git show --stat HEAD | tail -5
