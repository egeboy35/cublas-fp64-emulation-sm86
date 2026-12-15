#!/bin/bash
cd /root/lab/wt-conj
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr9b_patch.py
F=libcudacxx/include/cuda/std/__linalg/conj_if_needed.h
/root/lab/cf/bin/clang-format -i $F
git diff
export CCCL_ROOT=/root/lab/wt-conj
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
git show --stat HEAD~1 | grep pass.cpp
git show --stat HEAD | grep pass.cpp
for t in $(git diff --name-only main...HEAD | grep pass.cpp) $(ls libcudacxx/test/libcudacxx/std/linalg/*/conjugat*.pass.cpp libcudacxx/test/libcudacxx/std/linalg/*/*conj*.pass.cpp 2>/dev/null | sort -u); do
  for std in 17 20; do echo "$(basename $t) c++$std: $(bash $S $t cj_$(basename $t .pass.cpp)_$std $std | tail -1)"; done
done
echo "## host-only g++ 11-like check: GCC 15 here, emulate the non-deleted branch with an overlay"
O=/root/lab/ovl_conj_gcc11/cuda/std/__linalg
mkdir -p $O
sed 's/#if _CCCL_COMPILER(GCC, <, 12) || _CCCL_COMPILER(MSVC)/#if 1/' $F > $O/conj_if_needed.h
for t in $(git diff --name-only main...HEAD | grep pass.cpp); do
  echo "$(basename $t) poison-not-deleted c++17: $(bash $S $t cjo_$(basename $t .pass.cpp) 17 /root/lab/ovl_conj_gcc11 | tail -1)"
done
