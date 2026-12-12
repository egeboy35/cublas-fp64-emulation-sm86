#!/bin/bash
# verify the nvfp16 nextafter fix: new edge cases fail before, pass after; exhaustive check; format
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
cd /root/lab/cccl-main || exit 1
T=libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp
H=libcudacxx/include/cuda/std/__cmath/rounding_functions.h
echo "#### before the fix (old header, new test)"
mkdir -p /tmp/ovl/cuda/std/__cmath && git show origin/main:$H > /tmp/ovl/cuda/std/__cmath/rounding_functions.h
bash $S/cccl_test.sh $T rnd_old 17 /tmp/ovl
echo "#### after the fix"
bash $S/cccl_test.sh $T rnd_new 17
bash $S/cccl_test.sh $T rnd_new20 20
bash $S/cccl_test.sh libcudacxx/test/libcudacxx/std/numerics/simd/simd.math/nextafter.pass.cpp simd_nx 20
echo "#### exhaustive (patched header)"
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -Ilibcudacxx/include /mnt/c/Users/egeme/cuda135-lab/repo/src/e26/nvfp16_exact.cu -o /tmp/nx && /tmp/nx
echo "#### format"
/root/lab/cf/bin/clang-format --dry-run --Werror $H $T && echo clang-format clean
git diff --check && echo diff-check clean
git diff --stat
