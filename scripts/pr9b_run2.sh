#!/bin/bash
cd /root/lab/wt-conj
grep -rln '_HasConj' libcudacxx/include | xargs sed -i 's/__conj_if_needed::_HasConj</__conj_if_needed::_HasADLConj</g'
grep -rn '_HasConj\b\|_HasADLConj' libcudacxx/include | cut -c1-160
/root/lab/cf/bin/clang-format -i libcudacxx/include/cuda/std/__linalg/conjugated.h libcudacxx/include/cuda/std/__linalg/conj_if_needed.h
git diff --stat
export CCCL_ROOT=/root/lab/wt-conj
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
for t in $(ls libcudacxx/test/libcudacxx/std/linalg/*/*conj*.pass.cpp | sort -u); do
  for std in 17 20; do echo "$(basename $t) c++$std: $(bash $S $t cj_$(basename $t .pass.cpp)_$std $std | tail -1)"; done
done
echo "## non-deleted declaration branch forced (as on GCC < 12 / MSVC)"
O=/root/lab/ovl_conj_gcc11/cuda/std/__linalg
mkdir -p $O
sed 's/#if _CCCL_COMPILER(GCC, <, 12) || _CCCL_COMPILER(MSVC)/#if 1/' libcudacxx/include/cuda/std/__linalg/conj_if_needed.h > $O/conj_if_needed.h
for t in $(ls libcudacxx/test/libcudacxx/std/linalg/*/*conj*.pass.cpp | sort -u); do
  echo "$(basename $t) c++17: $(bash $S $t cjo_$(basename $t .pass.cpp) 17 /root/lab/ovl_conj_gcc11 | tail -1)"
done
