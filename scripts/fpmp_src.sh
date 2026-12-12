#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/__fp
# how each math function is implemented for double pairs: wrapper over the double function or a pair algorithm
grep -nE "^_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc> (sinpi|cospi|sinh|acosh|j0|lgamma)\(" fpmp_math.h
for f in sinpi acosh; do
  L=$(grep -nE "fpmp2<_FpType, _TypeAcc> $f\(" fpmp_math.h | head -1 | cut -d: -f1)
  sed -n "$L,$((L+8))p" fpmp_math.h
done
grep -nE "__fpmp_wrap|thin wrapper|_CCCL_FPMP_WRAP|fp64 wrapper|system fp64" fpmp_math*.h | head -8
