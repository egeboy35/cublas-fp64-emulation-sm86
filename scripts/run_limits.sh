#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
cd /root/lab/wt-lim
G="git -c safe.directory=*"
python3 $R/scripts/patch_limits.py /root/lab/wt-lim
$G diff --stat
$G diff libcudacxx/include | head -80
export CCCL_ROOT=/root/lab/wt-lim
D=libcudacxx/test/libcudacxx/std/language.support/support.limits/limits/numeric.limits.members
for t in min_exponent max_exponent min_exponent10 max_exponent10 const_data_members; do
  for s in 17 20; do echo "-- $t c++$s"; bash $R/scripts/cccl_test.sh $D/$t.pass.cpp lim_${t}_$s $s 2>&1 | tail -1; done
done
bash $R/scripts/cccl_test.sh libcudacxx/test/libcudacxx/std/language.support/support.limits/limits/numeric.limits/default.pass.cpp lim_default 20 2>&1 | tail -1
