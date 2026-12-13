#!/bin/bash
# ilogb/logb: sweep on original main, then patch and re-run (sweep, small check, unary16)
export GIT_NO_LAZY_FETCH=1
D=/mnt/c/Users/egeme/cuda135-lab/repo
NV=/usr/local/cuda-13.5/bin/nvcc
cd /root/lab/cccl-main
git checkout -q main
echo "== original main"
$NV -std=c++20 -O2 -arch=sm_86 -Ilibcudacxx/include $D/src/e29/ilogb_sweep.cu -o /root/lab/build/e29/ilogb_sweep_orig 2>&1 | grep error | head -3
/root/lab/build/e29/ilogb_sweep_orig | tee $D/results/e29_ilogb_sweep_main.txt
git checkout -q -b fix-ilogb-subnormal main
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr12_patch.py || exit 1
/root/lab/cf/bin/clang-format -i libcudacxx/include/cuda/std/__cmath/logarithms.h
git diff --stat
echo "== patched"
$NV -std=c++20 -O2 -arch=sm_86 -Ilibcudacxx/include $D/src/e29/ilogb_sweep.cu -o /root/lab/build/e29/ilogb_sweep_fix 2>&1 | grep error | head -3
/root/lab/build/e29/ilogb_sweep_fix | tee $D/results/e29_ilogb_sweep_fix.txt
$NV -std=c++20 -O2 -arch=sm_86 -Ilibcudacxx/include $D/src/e29/ilogb_sub.cu -o /root/lab/build/e29/ilogb_fix 2>&1 | grep error | head -3
/root/lab/build/e29/ilogb_fix | grep -c '^ok'; /root/lab/build/e29/ilogb_fix | grep WRONG
bash $D/scripts/run_unary16.sh main | grep -E 'logb|CHECK'
