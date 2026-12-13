#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
P=/mnt/c/Users/egeme/cuda135-lab/pr
T=libcudacxx/test/libcudacxx/std/linalg/accessors/conjugated_adl.pass.cpp
git checkout -q fix-linalg-conj-adl || exit 1
echo "=== $(git branch --show-current)"
mkdir -p $(dirname $T)
git show HEAD:$T > $T
python3 $P/pr9b_patch.py $T conj || exit 1
/root/lab/cf/bin/clang-format -i $T
cp $T $P/conjugated_adl.pass.cpp
bash $S $T c17 17
bash $S $T c20 20
echo "## original header, c++20"
bash $S $T c_orig 20 /root/lab/ovl_conj 2>&1 | head -4
bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/commit_push_test.sh $T $P/pr9b_commit.txt
