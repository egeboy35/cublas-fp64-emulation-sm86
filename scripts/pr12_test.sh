#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git branch --show-current
T=libcudacxx/test/libcudacxx/std/numerics/c.math/logb_subnormal.pass.cpp
mkdir -p $(dirname $T)
cp /mnt/c/Users/egeme/cuda135-lab/pr/logb_subnormal.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/logb_subnormal.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T l17 17
bash $S $T l20 20
O=/root/lab/ovl_logb_orig2
rm -rf $O; mkdir -p $O/cuda/std/__cmath
git show main:libcudacxx/include/cuda/std/__cmath/logarithms.h > $O/cuda/std/__cmath/logarithms.h
echo "## original header:"
bash $S $T l_orig 17 $O 2>&1 | head -4
echo "## fallback branch (old GCC path), patched header:"
bash $S $T l_fb 17 /root/lab/ovl_logb_patched 2>&1 | tail -2
# existing logb / ilogb tests if present
ls libcudacxx/test/libcudacxx/std/numerics/c.math/ | grep -i -E 'logb|log' | head
for t in $(ls libcudacxx/test/libcudacxx/std/numerics/c.math/*.pass.cpp | grep -E 'logarithm|ilogb|logb' | grep -v subnormal); do bash $S $t ex_$(basename $t .pass.cpp) 17 | tail -1; done
