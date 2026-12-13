#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/linalg/accessors/conjugated_adl.pass.cpp
mkdir -p $(dirname $T)
cp /mnt/c/Users/egeme/cuda135-lab/pr/conjugated_adl.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/conjugated_adl.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T cadl17 17
bash $S $T cadl20 20
echo "## original header:"
bash $S $T cadl_orig 17 /root/lab/ovl_conj 2>&1 | head -6
