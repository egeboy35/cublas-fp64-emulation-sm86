#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include
grep -rn '__constexpr_scalbn\|__constexpr_logb' --include=*.h . | grep -v 'inline constexpr _Tp __constexpr' | cut -c1-170
echo ===
grep -n 'constexpr.*\(ldexp\|scalbn\)(' cuda/std/__cmath/exponential_functions.h | head
