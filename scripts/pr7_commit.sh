#!/bin/bash
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/random/engine/lcg_modulus.pass.cpp
git add --sparse libcudacxx/include/cuda/std/__random/linear_congruential_engine.h $T
git commit -q -F /mnt/c/Users/egeme/cuda135-lab/pr/pr7_commit.txt
git log --oneline -2
git show --stat HEAD | tail -4
git status --short | head
