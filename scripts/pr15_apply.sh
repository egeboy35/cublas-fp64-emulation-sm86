#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
git checkout -q main && git checkout -q -b fix-complex-div-scaling
git branch --show-current
O=/root/lab/ovl_cdiv_orig
rm -rf $O; mkdir -p $O/cuda/std/__complex
git show main:libcudacxx/include/cuda/std/__complex/complex.h > $O/cuda/std/__complex/complex.h
python3 /mnt/c/Users/egeme/cuda135-lab/pr/pr15_patch.py
/root/lab/cf/bin/clang-format -i libcudacxx/include/cuda/std/__complex/complex.h
git diff --stat
cd /mnt/c/Users/egeme/cuda135-lab/repo
L=/root/lab/ovl_logb_fix
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I/root/lab/cccl-main/libcudacxx/include src/e29/complex_divmul.cu -o /tmp/divmul_p -lquadmath && /tmp/divmul_p | grep div | tee results/e29_complex_divmul_fix.txt
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$L -I/root/lab/cccl-main/libcudacxx/include src/e29/complex_divmul.cu -o /tmp/divmul_pl -lquadmath && /tmp/divmul_pl | grep div | tee results/e29_complex_divmul_fix_logbfix.txt
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I/root/lab/cccl-main/libcudacxx/include src/e29/complex_div_cases.cu -o /tmp/divcases_p -lquadmath && /tmp/divcases_p | tail -6
