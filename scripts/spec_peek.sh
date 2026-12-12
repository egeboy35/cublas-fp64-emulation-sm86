#!/bin/bash
# spec_peek.sh <heading regex> <lines after> [line filter regex]: print part of the fpmp spec section
cd /root/lab/cccl-main
S=$(mktemp); git show HEAD:docs/libcudacxx/extended_api/fp/fpmp_spec.rst > $S
L=$(grep -nE "$1" $S | head -1 | cut -d: -f1)
[ -n "$L" ] && sed -n "${L},$((L + ${2:-40}))p" $S | grep -vE '^\s*$' | grep -E "${3:-.}" | cut -c1-170
rm -f $S
