#!/bin/bash
# headers that exist in CCCL main but not in 3.5.0 (cuda/ and cuda/std/), to find newer code
A=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
M=/root/lab/cccl-main/libcudacxx/include
comm -13 <(cd $A && find cuda -name '*.h' | sort) <(cd $M && find cuda -name '*.h' | sort) | grep -v -E '__ptx/|instructions/' | head -80
echo "== count of headers changed between 3.5.0 and main in cuda/__cmath cuda/__numeric cuda/std/__bit cuda/std/__cmath"
for d in cuda/__cmath cuda/__numeric cuda/std/__bit cuda/std/__cmath cuda/__bit cuda/std/__charconv; do
  for f in $(cd $M && ls $d/*.h); do
    if [ -f $A/$f ]; then
      if ! diff -q <(sed -n '/_CCCL_BEGIN_NAMESPACE/,$p' $A/$f | tr -d ' ()') <(sed -n '/_CCCL_BEGIN_NAMESPACE/,$p' $M/$f | tr -d ' ()') >/dev/null; then echo "changed: $f"; fi
    fi
  done
done
