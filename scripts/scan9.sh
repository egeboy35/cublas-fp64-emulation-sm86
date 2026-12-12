#!/bin/bash
cd /root/lab/cccl-main
S="git show HEAD:docs/libcudacxx/extended_api/fp/fpmp_spec.rst"
echo "spec lines: $($S | wc -l)"
$S | grep -nE "^[A-Z].*$|^[-=~^]{4,}" | grep -vE "^[0-9]+:[-=~^]+$" | cut -c1-90 | head -40
echo "== math accuracy mentions"
$S | grep -nE "\b(exp|log|sin|cos|tan|pow|erfc|cbrt|atan|asin|sinh|tanh)\b.*(u²|ulp|bits|error)" | cut -c1-200 | head -20
grep -oE "^_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc> [a-z0-9_]+\(" libcudacxx/include/cuda/__fp/fpmp_math.h | sed -E 's/.* ([a-z0-9_]+)\($/\1/' | sort -u | tr '\n' ' '; echo
