#!/bin/bash
cd /root/lab/cccl-main || exit 1
H=libcudacxx/include/cuda/std/__cmath/rounding_functions.h
T=libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp
/root/lab/cf/bin/clang-format -i $H $T
/root/lab/cf/bin/clang-format --dry-run --Werror $H $T && echo clang-format clean
git diff --check && echo diff-check clean
git diff $H | sed -n '1,60p'
bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh $T rnd_fmt 17
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -Ilibcudacxx/include /mnt/c/Users/egeme/cuda135-lab/repo/src/e26/nvfp16_exact.cu -o /tmp/nx && /tmp/nx
