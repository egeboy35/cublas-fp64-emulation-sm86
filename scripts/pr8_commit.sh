#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/random/generate_canonical/generate_canonical_below_one.pass.cpp
git add --sparse libcudacxx/include/cuda/std/__random/generate_canonical.h $T
git commit -q -F /mnt/c/Users/egeme/cuda135-lab/pr/pr8_commit.txt
git log --oneline -2
git show --stat HEAD | tail -4
