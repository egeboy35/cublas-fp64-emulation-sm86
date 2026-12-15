#!/bin/bash
cd /root/lab/wt-cdiv
git sparse-checkout add libcudacxx/test/libcudacxx/libcxx/numerics
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr15b_patch.py
F=libcudacxx/include/cuda/std/__complex/complex.h
T=libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops/complex_divide_range.pass.cpp
/root/lab/cf/bin/clang-format -i $F $T
git diff --stat
export CCCL_ROOT=/root/lab/wt-cdiv
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
D=libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops
for t in $D/complex_divide_range $D/complex_divide_complex $D/scalar_divide_complex $D/complex_divide_scalar $(ls libcudacxx/test/libcudacxx/libcxx/numerics/c.math/constexpr_scalbn.pass.cpp 2>/dev/null | sed 's/.pass.cpp//'); do
  for std in 17 20; do echo "$(basename $t) c++$std: $(bash $S $t.pass.cpp cd_$(basename $t)_$std $std | tail -1)"; done
done
echo "## new test against the previous branch head (2833ddf) and main"
mkdir -p /root/lab/ovl_cdiv_prev/cuda/std/__complex
git show 4a76bb7:$F > /root/lab/ovl_cdiv_prev/cuda/std/__complex/complex.h
bash $S $T.pass.cpp 2>/dev/null; bash $S $T cd_prev 17 /root/lab/ovl_cdiv_prev | grep -E 'Assertion|exit' | head -2
bash $S $T cd_main 17 /root/lab/ovl_cdiv_orig | grep -E 'Assertion|exit' | head -2
echo "## sweeps"
cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/wt-cdiv/libcudacxx/include
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$I src/e29/complex_divmul.cu -o /tmp/dm_b -lquadmath && /tmp/dm_b | grep div | tee results/e29_complex_divmul_fix2.txt
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -Xcompiler -fext-numeric-literals -I$I src/e29/complex_half.cu -o /tmp/ch_b -lquadmath && /tmp/ch_b | grep div | tee results/e29_complex_half_fix2.txt
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$I src/e29/complex_div_cases.cu -o /tmp/dc_b -lquadmath && /tmp/dc_b | tail -5
