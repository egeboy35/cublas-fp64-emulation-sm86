#!/bin/bash
# philox word-size test: fixed header (c++17, c++20) and original header via overlay
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/random/engine/philox_word_size.pass.cpp
mkdir -p $(dirname $T)
cp /mnt/c/Users/egeme/cuda135-lab/pr/philox_word_size.pass.cpp $T
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T philox_ws17 17
bash $S $T philox_ws20 20
O=/root/lab/ovl_philox
rm -rf $O; mkdir -p $O/cuda/std/__random
git show main:libcudacxx/include/cuda/std/__random/philox_engine.h > $O/cuda/std/__random/philox_engine.h
echo "## original header:"
bash $S $T philox_ws_orig 17 $O
