#!/bin/bash
cd /root/lab/wt-lim
G="git -c safe.directory=*"
$G ls-tree -r --name-only HEAD libcudacxx/test | grep -E "numeric.limits.members/(min_exponent|max_exponent|min_exponent10|max_exponent10)\.pass\.cpp|numeric_limits.*(fp8|fp6|fp4|ue5m3)" | head
$G grep -l "fp8_e4m3\|fp6_e2m3" HEAD -- libcudacxx/test/libcudacxx/std/language.support | head -30
