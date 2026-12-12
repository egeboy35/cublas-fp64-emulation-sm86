#!/bin/bash
cd /root/lab/cccl-main
for f in add_min_max min_max_relu dot abs_diff; do
  echo "== $f"
  git show HEAD:docs/libcudacxx/extended_api/simd/$f.rst | grep -nE 'equivalent|max\(|min\(|wrap|overflow|undefined|must|Precondition|SM86|SM80' \
    | grep -vE 'Parameters|^\s*$|basic_vec<' | cut -c1-200 | head -14
done
