#!/bin/bash
# lcg modulus test: fixed header (c++17, c++20), original header via overlay, and existing lcg test
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/random/engine/lcg_modulus.pass.cpp
mkdir -p $(dirname $T)
cp /mnt/c/Users/egeme/cuda135-lab/pr/lcg_modulus.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/lcg_modulus.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T lcgm17 17
bash $S $T lcgm20 20
O=/root/lab/ovl_lcg
rm -rf $O; mkdir -p $O/cuda/std/__random
git show main:libcudacxx/include/cuda/std/__random/linear_congruential_engine.h > $O/cuda/std/__random/linear_congruential_engine.h
echo "## original header:"
bash $S $T lcgm_orig 17 $O
# existing tests touching lcg (need their blobs; only run if present)
for t in libcudacxx/test/libcudacxx/std/random/engine/lcg.pass.cpp libcudacxx/test/libcudacxx/std/random/small_types.pass.cpp; do
  if [ -f $t ]; then bash $S $t ex_$(basename $t .pass.cpp) 17; else echo "not checked out: $t"; fi
done
