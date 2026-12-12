#!/bin/bash
# Try a one-line fix on top of CCCL main: run the 128-bit-free part of mul_hi at the width of the divisor type.
set -e
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
O=/root/lab/fmdfix
B=/root/lab/build/e16
mkdir -p $O/cuda/__cmath $B
SRC=/root/lab/cccl-main/libcudacxx/include/cuda/__cmath/fast_modulo_division.h
cp $SRC $O/cuda/__cmath/fast_modulo_division.h
sed -i 's|using __ucommon_t      = ::cuda::std::make_unsigned_t<__common_t>;|using __ucommon_t      = ::cuda::std::make_unsigned_t<_Tp>;|' $O/cuda/__cmath/fast_modulo_division.h
diff $SRC $O/cuda/__cmath/fast_modulo_division.h > $R/results/e16_fmd_fix.diff || true
cat $R/results/e16_fmd_fix.diff
INC="-I$O -I/root/lab/cccl-main/libcudacxx/include -I/root/lab/cccl-main/cub -I/root/lab/cccl-main/thrust"
nvcc -std=c++17 -arch=sm_86 -Wno-deprecated-gpu-targets $INC -o $B/fmd_min_fix $R/src/e16/fmd_min.cu
$B/fmd_min_fix
nvcc -std=c++20 -O3 -arch=sm_86 -Xcompiler -O2 -Wno-deprecated-gpu-targets $INC -o $B/intmath_fix $R/src/e16/intmath.cu 2>&1 | grep -E "error" | head
$B/intmath_fix fmd
