#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/std || exit 1
# for every nvfp16 overload, print the function name and whether it round-trips through float
grep -rn -A4 '_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)' __cmath __complex __simd 2>/dev/null \
  | grep -E '\b[a-z0-9_]+\(_Tp|nvfp16_to_float|h[a-z0-9]+\(' | sed -E 's/^[^:]*\/([a-z_]+\.h)[-:][0-9]+[-:]/\1: /' | cut -c1-150 | head -80
