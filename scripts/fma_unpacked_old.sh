#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
cd /root/lab/wt-fma
G="git -c safe.directory=*"
O=/root/lab/ovl_fma_main
mkdir -p $O/cuda/__fp
$G show origin/main:libcudacxx/include/cuda/__fp/fpemu_impl_fma.h > $O/cuda/__fp/fpemu_impl_fma.h
T=libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
grep -v "(a, b, c)" $T > /root/lab/fmatest/fma_unpacked_only.pass.cpp
grep -c "ua, ub, uc" /root/lab/fmatest/fma_unpacked_only.pass.cpp
export CCCL_ROOT=/root/lab/wt-fma
echo "## unpacked-only checks, main's header"
bash $R/scripts/cccl_test.sh /root/lab/fmatest/fma_unpacked_only.pass.cpp fpu_old 20 $O 2>&1 | tail -3
echo "## unpacked-only checks, fixed header"
bash $R/scripts/cccl_test.sh /root/lab/fmatest/fma_unpacked_only.pass.cpp fpu_new 20 2>&1 | tail -2
