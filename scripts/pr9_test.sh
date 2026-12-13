#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
T=libcudacxx/test/libcudacxx/std/linalg/layouts/transposed_custom_layout.pass.cpp
mkdir -p $(dirname $T)
cp /mnt/c/Users/egeme/cuda135-lab/pr/transposed_custom_layout.pass.cpp $T
/root/lab/cf/bin/clang-format -i $T
cp $T /mnt/c/Users/egeme/cuda135-lab/pr/transposed_custom_layout.pass.cpp
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
bash $S $T tcl17 17
bash $S $T tcl20 20
O=/root/lab/ovl_linalg
rm -rf $O; mkdir -p $O/cuda/std/__linalg
git show main:libcudacxx/include/cuda/std/__linalg/transposed.h > $O/cuda/std/__linalg/transposed.h
echo "## original header:"
bash $S $T tcl_orig 17 $O 2>&1 | head -6
# existing linalg tests, if their blobs are present
for t in libcudacxx/test/libcudacxx/std/linalg/layouts/transposed.pass.cpp libcudacxx/test/libcudacxx/std/linalg/accessors/conjugate_transposed.pass.cpp; do
  if [ -f $t ]; then bash $S $t ex_$(basename $t .pass.cpp) 17; else echo "not checked out: $t"; fi
done
