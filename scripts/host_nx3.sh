#!/bin/bash
cd /root/lab/cccl-main || exit 1
CU=/usr/local/cuda-13.5/targets/x86_64-linux/include
T=libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp
H=libcudacxx/include/cuda/std/__cmath/rounding_functions.h
O=/root/lab/ovl_mid
mkdir -p $O/cuda/std/__cmath && git show HEAD:$H > $O/cuda/std/__cmath/rounding_functions.h
grep -c 'nexttowardf(::cuda::std::__nvfp16_to_float' $O/cuda/std/__cmath/rounding_functions.h
echo "== g++, nextafter fix only (first commit), new test"
g++ -std=c++17 -I$O -Ilibcudacxx/include -Ilibcudacxx/test/support -I$CU -x c++ $T -o /root/lab/rnd_mid 2>&1 | grep error | head -3
/root/lab/rnd_mid; echo "exit=$?"
rm -rf $O /root/lab/rnd_mid
