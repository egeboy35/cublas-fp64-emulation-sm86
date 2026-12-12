#!/bin/bash
cd /root/lab/cccl-main || exit 1
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
T=libcudacxx/test/libcudacxx/cuda/cmath/fast_modulo_division.pass.cpp
# overlay with the unpatched header, to show the new test fails before the fix
mkdir -p /root/lab/orig_fmd/cuda/__cmath
git show 4733e10:libcudacxx/include/cuda/__cmath/fast_modulo_division.h > /root/lab/orig_fmd/cuda/__cmath/fast_modulo_division.h
bash $S/cccl_test.sh $T fmd_before 17 /root/lab/orig_fmd
bash $S/cccl_test.sh $T fmd_after17 17
bash $S/cccl_test.sh $T fmd_after20 20
git diff --check && echo "diff --check clean"
git diff --stat
