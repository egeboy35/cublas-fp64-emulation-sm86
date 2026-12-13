#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git branch --show-current
T=libcudacxx/test/libcudacxx/std/numerics/c.math/fma_nvfp16_rounding.pass.cpp
mkdir -p $(dirname $T)
cp /mnt/c/Users/egeme/cuda135-lab/pr/fma_nvfp16_rounding.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/fma_nvfp16_rounding.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T f17 17
bash $S $T f20 20
O=/root/lab/ovl_fma
rm -rf $O; mkdir -p $O/cuda/std/__cmath $O/cuda/std/__floating_point
git show main:libcudacxx/include/cuda/std/__cmath/fma.h > $O/cuda/std/__cmath/fma.h
git show main:libcudacxx/include/cuda/std/__floating_point/nvfp16.h > $O/cuda/std/__floating_point/nvfp16.h
echo "## original headers:"
bash $S $T f_orig 17 $O 2>&1 | head -4
# existing fma tests in the sparse checkout
for t in $(ls libcudacxx/test/libcudacxx/std/numerics/c.math/*fma* 2>/dev/null | grep -v nvfp16_rounding); do bash $S $t ex_$(basename $t .pass.cpp) 17 | tail -1; done
