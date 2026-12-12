#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include
grep -rn "define _CCCL_DISPATCH_NVVM_LATEST_TARGET" -A6 cuda/std/__cccl/ | cut -c1-200 | head -14
grep -rln "_CCCL_DISPATCH_NVVM_LATEST_TARGET" cuda/std/__cmath/ | tr '\n' ' '; echo
grep -rn "__nv_fp128_remainder\|__nv_fp128_sqrt" /usr/local/cuda-13.5/targets/x86_64-linux/include/*.h* 2>/dev/null | head -3
grep -c "__nv_fp128" /usr/local/cuda-13.5/nvvm/libdevice/libdevice.10.bc 2>/dev/null
strings /usr/local/cuda-13.5/nvvm/libdevice/libdevice.10.bc 2>/dev/null | grep -oE "__nv_fp128_[a-z0-9]+" | sort -u | tr '\n' ' ' | cut -c1-900; echo
