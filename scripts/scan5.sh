#!/bin/bash
cd /root/lab/cccl-main
echo "== fpmp docs"
git ls-tree -r --name-only HEAD docs/libcudacxx/extended_api/fp | grep -i fpmp
git show HEAD:docs/libcudacxx/extended_api/fp/fpmp.rst 2>/dev/null | grep -vE '^\s*$' | head -60
echo "== fpmp tests"
git ls-tree -r --name-only HEAD libcudacxx/test/libcudacxx/cuda/fp/units | grep -i fpmp | sed 's|.*/units/||' | tr '\n' ' '
echo
echo "== in 3.6.x?"
ls /root/lab/cccl-36/libcudacxx/include/cuda/__fp/ | grep -c fpmp
echo "== public headers only in 3.6.x vs 3.5 (CUDA 13.5)"
comm -13 <(ls /usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cuda/ 2>/dev/null | sort) <(ls /root/lab/cccl-36/libcudacxx/include/cuda/ | sort) | tr '\n' ' '
echo
