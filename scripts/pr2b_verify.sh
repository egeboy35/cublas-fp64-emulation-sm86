#!/bin/bash
cd /root/lab/cccl-main || exit 1
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
R=/mnt/c/Users/egeme/cuda135-lab/repo
T=libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
mkdir -p /root/lab/prev_fma/cuda/__fp
git show HEAD:libcudacxx/include/cuda/__fp/fpemu_impl_fma.h > /root/lab/prev_fma/cuda/__fp/fpemu_impl_fma.h
bash $S/cccl_test.sh $T fma_prev 17 /root/lab/prev_fma | grep -E "Assertion|exit="
bash $S/cccl_test.sh $T fma_new 17 | grep -E "Assertion|exit="
bash $S/pr2_suite.sh | tail -2
/root/lab/cf/bin/clang-format --dry-run --Werror $T libcudacxx/include/cuda/__fp/fpemu_impl_fma.h && echo "clang-format clean"
git diff --check && echo "diff --check clean"
B=/root/lab/build/pr2b; mkdir -p $B
for f in directed fpemu; do
  /usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -fmad=false -Xcompiler -ffp-contract=off -Wno-deprecated-gpu-targets \
    -I/root/lab/cccl-main/libcudacxx/include -o $B/$f $R/src/e23/$f.cu 2>&1 | grep error | head -3
  echo "== e23 $f with the updated branch"; $B/$f | grep -E "FAIL|failing"
done
