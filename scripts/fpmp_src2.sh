#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/__fp
for f in __fpmp2_math_arg_zero_high_fp32 __fpmp2_math_arg_fp32; do
  F=$(grep -lE "void $f\(" fpmp*.h | head -1); L=$(grep -nE "void $f\(" $F | head -1 | cut -d: -f1)
  echo "== $F:$L"; sed -n "$((L-3)),$((L+16))p" $F | grep -vE '^\s*$'
done
echo "== double overloads of __fpmp2_acosh / __fpmp2_sinpi"
grep -nE "__fpmp2_(acosh|high_sinpi|sinpi)\(double" fpmp*.h | head -6
F=$(grep -lE "__fpmp2_acosh\(double" fpmp*.h | head -1); L=$(grep -nE "__fpmp2_acosh\(double" $F | head -1 | cut -d: -f1)
[ -n "$L" ] && sed -n "$L,$((L+8))p" $F
