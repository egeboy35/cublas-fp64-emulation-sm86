#!/bin/bash
# host-only (g++) checks: exhaustive nextafter/nexttoward, and rounding.pass.cpp as plain C++
SRC=/mnt/c/Users/egeme/cuda135-lab/repo/src/e26/nvfp16_host.cpp
R=/mnt/c/Users/egeme/cuda135-lab/repo/results
CU=/usr/local/cuda-13.5/targets/x86_64-linux/include
for t in 135 36 main; do
  case $t in
    135) INC=$CU/cccl ;;
    36) INC=/root/lab/cccl-36/libcudacxx/include ;;
    main) INC=/root/lab/cccl-main/libcudacxx/include ;;
  esac
  echo "== $t"
  g++ -std=c++17 -O1 -I$INC -I$CU $SRC -o /tmp/nxh_$t 2>&1 | grep -E 'error' | head -5 && /tmp/nxh_$t | tee $R/e26_nvfp16_host_$t.txt
done
cd /root/lab/cccl-main || exit 1
T=libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp
H=libcudacxx/include/cuda/std/__cmath/rounding_functions.h
for v in old new; do
  OV=""
  if [ $v = old ]; then mkdir -p /tmp/ovl3/cuda/std/__cmath; git show origin/main:$H > /tmp/ovl3/cuda/std/__cmath/rounding_functions.h; OV=-I/tmp/ovl3; fi
  echo "== rounding.pass.cpp with g++, $v header"
  g++ -std=c++17 $OV -Ilibcudacxx/include -Ilibcudacxx/test/support -I$CU -x c++ $T -o /tmp/rnd_$v 2>&1 | grep -E 'error' | head -5
  /tmp/rnd_$v; echo "exit=$?"
done
