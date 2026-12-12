#!/bin/bash
cd /root/lab/cccl-main || exit 1
git show HEAD:libcudacxx/test/libcudacxx/force_include.h | tail -25
echo ----
diff -u libcudacxx/include/cuda/__fp/fpemu_impl_fma.h /root/lab/fmafix63/cuda/__fp/fpemu_impl_fma.h
echo ----
sed -n '140,200p' libcudacxx/include/cuda/__fp/fpemu_impl_fma.h
echo ----
cat /mnt/c/Users/egeme/cuda135-lab/repo/results/e23_fpemu_with_fma_fix.txt | head -40
