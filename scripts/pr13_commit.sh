#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git add --sparse libcudacxx/include/cuda/std/__cmath/hypot.h libcudacxx/test/libcudacxx/std/numerics/c.math/hypot3_range.pass.cpp
git commit -q -F /mnt/c/Users/egeme/cuda135-lab/pr/pr13_commit.txt
git log --oneline -2
git show --stat HEAD | tail -3
