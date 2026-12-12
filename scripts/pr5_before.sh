#!/bin/bash
# build the new test against the old small.h, then run it with a timeout and show where it is stuck
cd /root/lab/cccl-main || exit 1
H=libcudacxx/include/cuda/std/__atomic/types/small.h
T=libcudacxx/test/libcudacxx/cuda/atomics/atomic_small_wrap.pass.cpp
O=/root/lab/ovl_atom; mkdir -p $O/cuda/std/__atomic/types; git show origin/main:$H > $O/cuda/std/__atomic/types/small.h
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -Wno-deprecated-gpu-targets -x cu -I$O -Ilibcudacxx/include -Ilibcudacxx/test/support \
  -include libcudacxx/test/libcudacxx/force_include.h --extended-lambda $T -o /root/lab/atom_old 2>&1 | grep -E 'error' | head
echo "built: $(ls -la /root/lab/atom_old | awk '{print $5}') bytes"
bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/hang_bt.sh /root/lab/atom_old 2>&1 | head -8
rm -rf $O /root/lab/atom_old
