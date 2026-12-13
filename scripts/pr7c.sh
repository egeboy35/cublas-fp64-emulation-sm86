#!/bin/bash
# PR 13250 review round, part 2: test file update and runs (header predicate already patched)
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git branch --show-current
T=libcudacxx/test/libcudacxx/std/random/engine/lcg_modulus.pass.cpp
F=libcudacxx/include/cuda/std/__random/linear_congruential_engine.h
mkdir -p $(dirname $T)
git show HEAD:$T > $T
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr7c_patch.py
/root/lab/cf/bin/clang-format -i $F $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/lcg_modulus.pass.cpp
git diff --stat HEAD -- $F $T
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T lcgm17 17
bash $S $T lcgm20 20
echo "## no __int128 (CCCL_DISABLE_INT128_SUPPORT), host and device"
NVCC=/usr/local/cuda-13.5/bin/nvcc
$NVCC -std=c++17 -arch=sm_86 -DCCCL_DISABLE_INT128_SUPPORT -x cu -Ilibcudacxx/include -Ilibcudacxx/test/support \
  -include libcudacxx/test/libcudacxx/force_include.h --extended-lambda $T -o /tmp/lcg_noi128 2>&1 | grep -E 'error' | head
/tmp/lcg_noi128 2>&1 | grep -v seed: | tail -3; echo "exit=${PIPESTATUS[0]}"
echo "## old header with the new even-modulus cases (expect failure)"
O=/root/lab/ovl_lcg
bash $S $T lcgm_orig 17 $O 2>&1 | tail -3
