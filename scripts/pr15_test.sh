#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git branch --show-current
D=libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops
T=$D/complex_divide_range.pass.cpp
cp /mnt/c/Users/egeme/cuda135-lab/pr/complex_divide_range.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/complex_divide_range.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T c17 17 | tail -1
bash $S $T c20 20 | tail -1
echo "## original header:"
bash $S $T c_orig 17 /root/lab/ovl_cdiv_orig 2>&1 | grep -E 'Assertion|exit' | head -3
echo "## existing division tests:"
ls $D | grep -i div
for t in $(ls $D/*div*.pass.cpp | grep -v range); do echo "$t"; bash $S $t ex_$(basename $t .pass.cpp) 17 | tail -1; bash $S $t ex20_$(basename $t .pass.cpp) 20 | tail -1; done
ls libcudacxx/test/libcudacxx/std/numerics/complex.number/ | head -30
