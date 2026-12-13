#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git branch --show-current
T=libcudacxx/test/libcudacxx/std/numerics/c.math/hypot3_range.pass.cpp
cp /mnt/c/Users/egeme/cuda135-lab/pr/hypot3_range.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/hypot3_range.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T h17 17
bash $S $T h20 20
echo "## original header:"
bash $S $T h_orig 17 /root/lab/ovl_hypot_orig 2>&1 | tail -4
for t in $(ls libcudacxx/test/libcudacxx/std/numerics/c.math/*.pass.cpp | grep -E 'hypot|cmath' | grep -v range); do bash $S $t ex_$(basename $t .pass.cpp) 17 | tail -1; done
