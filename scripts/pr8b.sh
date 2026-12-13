#!/bin/bash
# PR 13253 review round: constexpr dispatch + force-tile
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git checkout -q fix-generate-canonical-one || exit 1
git branch --show-current
T=libcudacxx/test/libcudacxx/std/random/generate_canonical/generate_canonical_below_one.pass.cpp
mkdir -p $(dirname $T)
git show HEAD:$T > $T
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr8b_patch.py || exit 1
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/generate_canonical_below_one.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T gcb17 17
bash $S $T gcb20 20
echo "## original header (static_assert should fail)"
bash $S $T gcb_orig 17 /root/lab/ovl_gc 2>&1 | head -4
