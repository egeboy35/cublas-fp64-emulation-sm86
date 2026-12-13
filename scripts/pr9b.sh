#!/bin/bash
# PRs 13257 and 13259: constexpr dispatch + force-tile in the new linalg tests
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
P=/mnt/c/Users/egeme/cuda135-lab/pr
run() { # branch test kind overlay copyname
  git checkout -q $1 || exit 1
  echo "=== $(git branch --show-current)"
  mkdir -p $(dirname $2)
  git show HEAD:$2 > $2
  python3 $P/pr9b_patch.py $2 $3 || exit 1
  /root/lab/cf/bin/clang-format -i $2
  cp $2 $P/$5
  bash $S $2 t17 17
  bash $S $2 t20 20
  echo "## original header, c++20"
  bash $S $2 t_orig 20 $4 2>&1 | head -4
}
run fix-linalg-transposed-layout libcudacxx/test/libcudacxx/std/linalg/layouts/transposed_custom_layout.pass.cpp transposed /root/lab/ovl_linalg transposed_custom_layout.pass.cpp
run fix-linalg-conj-adl libcudacxx/test/libcudacxx/std/linalg/accessors/conjugated_adl.pass.cpp conj /root/lab/ovl_conj conjugated_adl.pass.cpp
