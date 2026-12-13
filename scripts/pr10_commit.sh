#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/linalg/accessors/conjugated_adl.pass.cpp
git add --sparse libcudacxx/include/cuda/std/__linalg/conj_if_needed.h $T
git commit -q -F /mnt/c/Users/egeme/cuda135-lab/pr/pr10_commit.txt
git log --oneline -2
git show --stat HEAD | tail -4
