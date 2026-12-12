#!/bin/bash
cd /root/lab/cccl-main
grep -rn "8.78318343240526554e-17" libcudacxx/include | cut -c1-160
# overlay with the corrected low part of ln2
O=/root/lab/cexpfix/cuda/std/__complex
mkdir -p $O
sed 's/__r_reduced = ::cuda::std::fma(-__j, -8.78318343240526554e-17, __r_reduced);/__r_reduced = ::cuda::std::fma(-__j, 2.319046813846299558e-17, __r_reduced);/' \
  libcudacxx/include/cuda/std/__complex/exponential_functions.h > $O/exponential_functions.h
diff libcudacxx/include/cuda/std/__complex/exponential_functions.h $O/exponential_functions.h
R=/mnt/c/Users/egeme/cuda135-lab/repo
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -I/root/lab/cexpfix -I/root/lab/cccl-main/libcudacxx/include -o /root/lab/build/e26/complex_fix $R/src/e26/complex.cu > /tmp/cfix.log 2>&1
/root/lab/build/e26/complex_fix > $R/results/e26_complex_with_exp_fix.txt 2>&1
grep -E "FAIL|^#" $R/results/e26_complex_with_exp_fix.txt | cut -c1-150
