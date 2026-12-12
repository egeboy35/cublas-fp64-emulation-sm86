#!/bin/bash
cd /root/lab/cccl-main || exit 1
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
D=libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.transcendentals
T=$D/exp_accuracy.pass.cpp
mkdir -p /root/lab/orig_cexp/cuda/std/__complex
git show HEAD:libcudacxx/include/cuda/std/__complex/exponential_functions.h > /root/lab/orig_cexp/cuda/std/__complex/exponential_functions.h
bash $S/cccl_test.sh $T cexp_before 17 /root/lab/orig_cexp | grep -E "Assertion|exit="
bash $S/cccl_test.sh $T cexp_after17 17 | grep -E "Assertion|exit="
bash $S/cccl_test.sh $T cexp_after20 20 | grep -E "Assertion|exit="
# existing complex transcendental tests that go through exp
for t in exp pow sinh cosh tanh polar; do
  [ -f $D/$t.pass.cpp ] || continue
  r=$(bash $S/cccl_test.sh $D/$t.pass.cpp ex_$t 17 | grep -E "^exit=")
  echo "$t: $r"
done
/root/lab/cf/bin/clang-format --dry-run --Werror $T libcudacxx/include/cuda/std/__complex/exponential_functions.h && echo "clang-format clean"
git diff --check && echo "diff --check clean"
