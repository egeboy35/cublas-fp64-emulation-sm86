#!/bin/bash
# Compile the tests each PR branch adds or changes with warnings as errors (host -Wall -Wextra, nvcc all-warnings).
OUT=/mnt/c/Users/egeme/cuda135-lab/repo/results/e30_warn_check.txt
: > $OUT
cd /root/lab/cccl-main
if [ ! -d /root/lab/wt-chk ]; then
  git worktree add -q --no-checkout --detach /root/lab/wt-chk origin/main
  cd /root/lab/wt-chk && git sparse-checkout set --cone libcudacxx/include libcudacxx/test
fi
cd /root/lab/wt-chk
NV=/usr/local/cuda-13.5/bin/nvcc
for b in fix-complex-div-scaling fix-complex-exp-ln2 fix-fp64mp2-sinpi fix-generate-canonical-one fix-ilogb-subnormal fix-lcg-modulus fix-linalg-conj-adl fix-linalg-transposed-layout fix-nvfp16-fma-host fix-nvfp16-nextafter fix-philox-mulhilo fix-small-atomic-wrap; do
  git checkout -q --detach fork/$b
  for f in $(git diff --name-only origin/main...fork/$b -- '*.pass.cpp'); do
    for s in 17 20; do
      log=$($NV -std=c++$s -arch=sm_86 -Wno-deprecated-gpu-targets -x cu -Werror all-warnings -Xcompiler=-Wall,-Wextra,-Wsign-compare,-Werror \
        -Ilibcudacxx/include -Ilibcudacxx/test/support -include libcudacxx/test/libcudacxx/force_include.h --extended-lambda -c $f -o /tmp/wchk.o 2>&1)
      if [ $? -eq 0 ]; then echo "OK   $b c++$s $(basename $f)" >> $OUT
      else echo "FAIL $b c++$s $(basename $f)" >> $OUT; echo "$log" | grep -E 'error|warning' | head -4 >> $OUT; fi
    done
  done
done
echo DONE >> $OUT
