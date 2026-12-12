#!/bin/bash
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
cd /root/lab/cccl-main || exit 1
git sparse-checkout add libcudacxx/test/libcudacxx/std/atomics 2>&1 | tail -1
python3 $S/atomic_patch.py && python3 $S/atomic_test_new.py || exit 1
H=libcudacxx/include/cuda/std/__atomic/types/small.h
T=libcudacxx/test/libcudacxx/cuda/atomics/atomic_small_wrap.pass.cpp
/root/lab/cf/bin/clang-format -i $H $T
/root/lab/cf/bin/clang-format --dry-run --Werror $H $T && echo clang-format clean
git diff --check && echo diff-check clean
echo "#### before the fix (old small.h, new test), 30 s timeout"
O=/root/lab/ovl_atom; mkdir -p $O/cuda/std/__atomic/types; git show origin/main:$H > $O/cuda/std/__atomic/types/small.h
timeout 120 bash $S/cccl_test.sh $T atom_old 17 $O; echo "(exit $?; 124 = timeout)"
pkill -f prtest/atom_old; rm -rf $O
echo "#### after"
bash $S/cccl_test.sh $T atom17 17
bash $S/cccl_test.sh $T atom20 20
echo "#### g++ host-only, new test"
g++ -std=c++17 -Ilibcudacxx/include -Ilibcudacxx/test/support -x c++ $T -o /root/lab/atom_gxx && timeout 30 /root/lab/atom_gxx; echo "g++ exit=$?"; rm -f /root/lab/atom_gxx
echo "#### existing tests"
for f in libcudacxx/test/libcudacxx/cuda/atomics/atomic_ref_small.pass.cpp \
         libcudacxx/test/libcudacxx/cuda/atomics/atomic.ext/atomic_fetch_max.pass.cpp \
         libcudacxx/test/libcudacxx/cuda/atomics/atomic.ext/atomic_fetch_min.pass.cpp \
         libcudacxx/test/libcudacxx/std/atomics/atomics.types.generic/integral/8b_integral_std.pass.cpp \
         libcudacxx/test/libcudacxx/std/atomics/atomics.types.generic/integral/8b_integral_cuda.pass.cpp \
         libcudacxx/test/libcudacxx/std/atomics/atomics.types.operations/atomics.types.operations.req/atomic_compare_exchange_strong.pass.cpp \
         libcudacxx/test/libcudacxx/std/atomics/atomics.types.operations/atomics.types.operations.req/atomic_compare_exchange_weak.pass.cpp; do
  r=$(timeout 300 bash $S/cccl_test.sh $f ex 17 2>&1 | grep -E 'exit=|error|Assert|failed' | tr '\n' ' ')
  echo "$(basename $f): $r"
done
ls libcudacxx/test/libcudacxx/std/atomics/atomics.types.generic/integral/ | grep -E '16b|half|bf16' | head
git diff --stat
