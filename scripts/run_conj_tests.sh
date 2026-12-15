#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
cd /root/lab/wt-conj
export CCCL_ROOT=/root/lab/wt-conj
D=libcudacxx/test/libcudacxx/std/linalg
for t in accessors/conjugated_adl $(ls $D/accessors/*.pass.cpp $D/conj*/*.pass.cpp 2>/dev/null | grep -v conjugated_adl | sed "s#$D/##;s#\.pass\.cpp##" | head -3); do
  for s in 17 20; do bash $R/scripts/cccl_test.sh $D/$t.pass.cpp conj_$(basename $t)_$s $s 2>&1 | tail -2; done
done
