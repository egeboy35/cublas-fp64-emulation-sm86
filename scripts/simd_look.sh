#!/bin/bash
cd /root/lab/cccl-main
G="git -c safe.directory=*"
$G fetch -q origin main
if [ ! -d /root/lab/wt-simd ]; then $G worktree add -q --detach /root/lab/wt-simd origin/main; fi
cd /root/lab/wt-simd
$G checkout -q --detach origin/main
$G sparse-checkout add libcudacxx/test/libcudacxx/std/numerics/simd 2>/dev/null
ls libcudacxx/test/libcudacxx/std/numerics/simd | head -40
I=libcudacxx/include/cuda/std/__simd/specializations/fixed_size_cast.h
grep -n "static_cast<double>\|static_cast<float>\|__half\|bfloat\|int64\|uint64\|__float2\|__ll2\|__ull2\|__int2\|__double2" $I | head -40
