#!/bin/bash
# generate_canonical test: fixed header (c++17, c++20) and original header via overlay
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/random/generate_canonical/generate_canonical_below_one.pass.cpp
mkdir -p $(dirname $T)
cp /mnt/c/Users/egeme/cuda135-lab/pr/generate_canonical_below_one.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/generate_canonical_below_one.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T gc17 17
bash $S $T gc20 20
O=/root/lab/ovl_gc
rm -rf $O; mkdir -p $O/cuda/std/__random
git show main:libcudacxx/include/cuda/std/__random/generate_canonical.h > $O/cuda/std/__random/generate_canonical.h
echo "## original header:"
bash $S $T gc_orig 17 $O
