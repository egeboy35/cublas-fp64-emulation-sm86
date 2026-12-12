#!/bin/bash
cd /root/lab/cccl-main
git ls-tree -r --name-only HEAD docs | grep -iE "simd" | tr '\n' ' '; echo
git ls-tree -r --name-only HEAD libcudacxx/test/libcudacxx | grep -E "/simd" | sed -E 's|.*/(simd[^/]*/[^/]+)$|\1|' | awk -F/ '{print $1}' | sort | uniq -c | tr '\n' ' '; echo
git ls-tree -r --name-only HEAD libcudacxx/test/libcudacxx/std/numerics/simd | sed 's|.*/simd/||' | tr '\n' ' ' | cut -c1-2500; echo
ls libcudacxx/include/cuda/std/ | grep -i simd; ls libcudacxx/include/cuda/std/__simd 2>/dev/null | tr '\n' ' ' | cut -c1-800; echo
