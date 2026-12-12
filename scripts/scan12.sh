#!/bin/bash
cd /root/lab/cccl-main
for f in simd abs_diff add_min_max dot min_max_relu saturating_add sum_abs_diff; do
  P=docs/libcudacxx/extended_api/simd/$f.rst; [ $f = simd ] && P=docs/libcudacxx/extended_api/simd.rst
  echo "=== $f"
  git show HEAD:$P | grep -vE '^\s*$|^\.\. |^   :|^[-=~^]{3,}$|#include|^\s*//' | grep -vE '^\s+(int main|return|\}|\{)' | cut -c1-170 | head -${1:-22}
done
