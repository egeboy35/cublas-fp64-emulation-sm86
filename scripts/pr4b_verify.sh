#!/bin/bash
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
R=/mnt/c/Users/egeme/cuda135-lab/repo/results
bash $S/run_one.sh nvfp16_exact 135 >/dev/null 2>&1; echo "== 13.5 (unfixed)"; cat $R/e26_nvfp16_exact_135.txt
cd /root/lab/cccl-main || exit 1
python3 $S/nx_patch2.py || exit 1
H=libcudacxx/include/cuda/std/__cmath/rounding_functions.h
T=libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp
/root/lab/cf/bin/clang-format -i $H $T
/root/lab/cf/bin/clang-format --dry-run --Werror $H $T && echo clang-format clean
git diff --check && echo diff-check clean
echo "#### test with the nextafter fix only (old nexttoward), new test"
mkdir -p /tmp/ovl2/cuda/std/__cmath && git show HEAD:$H > /tmp/ovl2/cuda/std/__cmath/rounding_functions.h
bash $S/cccl_test.sh $T rnd_b_old 17 /tmp/ovl2
echo "#### after"
bash $S/cccl_test.sh $T rnd_b17 17
bash $S/cccl_test.sh $T rnd_b20 20
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 -Ilibcudacxx/include /mnt/c/Users/egeme/cuda135-lab/repo/src/e26/nvfp16_exact.cu -o /tmp/nx && /tmp/nx | tee $R/e26_nvfp16_exact_fixed.txt
git diff --stat
