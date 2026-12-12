#!/bin/bash
cd /root/lab/cccl-main || exit 1
git sparse-checkout add libcudacxx/test/libcudacxx/cuda/cmath libcudacxx/test/libcudacxx/cuda/fp/units/fpemu libcudacxx/test/support 2>&1 | tail -3
ls libcudacxx/test/libcudacxx/cuda/cmath | head -50
wc -l libcudacxx/test/libcudacxx/cuda/cmath/fast_modulo_division.pass.cpp libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/*.cpp | tail -30
grep -ln "fma" libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/*.cpp
