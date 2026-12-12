#!/bin/bash
cd /root/lab/cccl-main || exit 1
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
T=libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
mkdir -p /root/lab/orig_fma/cuda/__fp
git show 4733e10:libcudacxx/include/cuda/__fp/fpemu_impl_fma.h > /root/lab/orig_fma/cuda/__fp/fpemu_impl_fma.h
bash $S/cccl_test.sh $T fma_before 17 /root/lab/orig_fma
bash $S/cccl_test.sh $T fma_after17 17
bash $S/cccl_test.sh $T fma_after20 20
git diff --check && echo "diff --check clean"
/root/lab/cf/bin/clang-format --dry-run --Werror $T libcudacxx/include/cuda/__fp/fpemu_impl_fma.h 2>&1 | head -20; echo "clang-format rc=$?"
