#!/bin/bash
cd /root/lab/cccl-main
grep -rn "_CCCL_DISPATCH_NVVM_LATEST_TARGET" libcudacxx/include cub/cub thrust/thrust | cut -c1-180
git log -1 --format='%h %ad %s' -- libcudacxx/include/cuda/std/__cmath/remainder.h
git log --format='%h %ad %s' -S "_CCCL_DISPATCH_NVVM_LATEST_TARGET" -- libcudacxx/include | head -5
grep -n "_CCCL_DISPATCH_NVVM_LATEST_TARGET\|__nv_fp128" /root/lab/cccl-36/libcudacxx/include/cuda/std/__cmath/remainder.h | head -3
echo "== other fp128 device dispatch macros used in cmath"
grep -rhoE "_CCCL_[A-Z_]*NVVM[A-Z_]*|NV_IF_TARGET\(NV_PROVIDES_SM_100" libcudacxx/include/cuda/std/__cmath/*.h | sort | uniq -c | head
