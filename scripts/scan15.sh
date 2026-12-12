#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include
grep -rnE "clmul" cuda/std/__bit/*.h cuda/std/bit 2>/dev/null | grep -E "_CCCL_API|struct|template" | cut -c1-200 | head -6
grep -rlE "clmul" cuda/std/ | head -3
grep -rnE "__float128 __x, __float128|nextafter\(__float128|remquo\(__float128|remainder\(__float128|frexp\(__float128|fdim\(__float128" cuda/std/__cmath/*.h | cut -c1-170 | head -8
grep -rnE "_CCCL_HAS_FLOAT128\(\)|define _CCCL_HAS_FLOAT128" cuda/std/__cccl/*.h | head -4
grep -nE "round_up" cuda/__cmath/round_up.h | head -3; grep -nE "constant_p|is_constant_evaluated|_CCCL_BUILTIN_CONSTANT" cuda/__cmath/round_up.h | head -4
