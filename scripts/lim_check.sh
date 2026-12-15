#!/bin/bash
cd /root/lab/wt-lim
G="git -c safe.directory=*"
$G sparse-checkout add libcudacxx/test/libcudacxx/std/numerics/c.math docs/libcudacxx 2>&1 | tail -1
grep -n "_exponent" libcudacxx/test/libcudacxx/std/numerics/c.math/exponential_functions.pass.cpp | head
grep -rn "min_exponent\|max_exponent" docs/libcudacxx 2>/dev/null | head
grep -n "_exponent" libcudacxx/include/cuda/std/__limits/numeric_limits_ext.h | sed -n '1,60p' | grep -n "ue5m3" ; sed -n '420,428p' libcudacxx/include/cuda/std/__limits/numeric_limits_ext.h
