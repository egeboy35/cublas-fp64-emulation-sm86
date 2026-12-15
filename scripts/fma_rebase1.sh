#!/bin/bash
set -e
cd /root/lab/cccl-main
G="git -c safe.directory=*"
B=fix-fpemu-fma-normalization
if [ ! -d /root/lab/wt-fma ]; then
  $G branch -f $B-rebased origin/main
  $G worktree add -q /root/lab/wt-fma $B-rebased
fi
cd /root/lab/wt-fma
# sparse worktree? make sure needed paths exist
$G sparse-checkout list 2>/dev/null | head -5 || true
ls libcudacxx/include/cuda/__fp/fpemu_impl_fma.h
T=libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/fma_product_error.pass.cpp
$G show fork/$B:$T > /tmp/fma_product_error.pass.cpp
wc -l /tmp/fma_product_error.pass.cpp
cat -n /tmp/fma_product_error.pass.cpp
echo "== unpacked API on main"
grep -rn "fp64emu_unpacked\b\|using fp64emu_unpacked" libcudacxx/include/cuda/__fp/*.h | head -8
ls libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/ | head -40
grep -rln "fp64emu_unpacked" libcudacxx/test/libcudacxx/cuda/fp/units/fpemu/ | head -5
