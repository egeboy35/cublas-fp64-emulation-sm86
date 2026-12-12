#!/bin/bash
cd /root/lab/cccl-main || exit 1
CF=/root/lab/cf/bin/clang-format
H=libcudacxx/include/cuda/__fp/fpemu_impl_fma.h
T=libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
$CF -i --lines=160:175 $H
$CF -i $T
$CF --dry-run --Werror $H $T && echo "clang-format clean"
git diff $H
