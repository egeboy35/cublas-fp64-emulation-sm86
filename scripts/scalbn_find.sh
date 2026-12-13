#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include
f=./cuda/std/__cmath/exponential_functions.h
n=$(grep -n 'API inline constexpr _Tp __constexpr_scalbn' $f | head -1 | cut -d: -f1)
sed -n "$((n+42)),$((n+80))p" $f
