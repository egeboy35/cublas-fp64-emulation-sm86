#!/bin/bash
cd /root/lab/cccl-main
sed -i 's/#ISSUE/#13247/' /mnt/c/Users/egeme/cuda135-lab/pr/pr6_commit.txt
T=libcudacxx/test/libcudacxx/std/random/engine/philox_word_size.pass.cpp
cp /mnt/c/Users/egeme/cuda135-lab/pr/philox_word_size.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T libcudacxx/include/cuda/std/__random/philox_engine.h
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/philox_word_size.pass.cpp
git add --sparse libcudacxx/include/cuda/std/__random/philox_engine.h $T
git commit -q -F /mnt/c/Users/egeme/cuda135-lab/pr/pr6_commit.txt
git log --oneline -2
git show --stat HEAD | tail -4
