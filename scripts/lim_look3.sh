#!/bin/bash
cd /root/lab/wt-lim
G="git -c safe.directory=*"
$G sparse-checkout add libcudacxx/test/libcudacxx/std/language.support/support.limits 2>&1 | tail -1
D=libcudacxx/test/libcudacxx/std/language.support/support.limits/limits/numeric.limits.members
for f in min_exponent max_exponent min_exponent10 max_exponent10; do echo "===== $f"; grep -n "fp8\|fp6\|fp4\|ue5m3\|e8m0\|__half\|bfloat16\|test<" $D/$f.pass.cpp | head -30; done
grep -rn "min_exponent\|max_exponent" libcudacxx/test/libcudacxx --include=*.cpp -l | grep -v numeric.limits.members | head
grep -rn "min_exponent\|max_exponent" libcudacxx/include/cuda --include=*.h | grep -v "__limits/numeric_limits" | head -20
