#!/bin/bash
export GIT_NO_LAZY_FETCH=1
cd /root/lab/cccl-main
O=/root/lab/ovl_logb_fix
rm -rf $O; mkdir -p $O/cuda/std/__cmath
git show fix-ilogb-subnormal:libcudacxx/include/cuda/std/__cmath/logarithms.h > $O/cuda/std/__cmath/logarithms.h
cd /mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$O -I/root/lab/cccl-main/libcudacxx/include src/e29/complex_div_cases.cu -o /tmp/divcases_fix -lquadmath && /tmp/divcases_fix > results/e29_complex_div_cases_logbfix.txt
grep -c 'zero result' results/e29_complex_div_cases_main.txt results/e29_complex_div_cases_logbfix.txt
tail -4 results/e29_complex_div_cases_logbfix.txt
grep 'large error' results/e29_complex_div_cases_logbfix.txt | head -3
/usr/local/cuda-13.5/bin/nvcc -std=c++17 -O2 -arch=sm_86 -I$O -I/root/lab/cccl-main/libcudacxx/include src/e29/complex_divmul.cu -o /tmp/divmul_fix -lquadmath && /tmp/divmul_fix | grep div | tee results/e29_complex_divmul_logbfix.txt
