#!/usr/bin/env bash
# Re-run the same binaries against a different libcublas without recompiling.
# usage: ab_cublas.sh <dir containing libcublas.so.13 and libcublasLt.so.13> <tag>
# Binaries were built against CUDA 13.3 headers (cuBLAS 13.6.0.2); cuBLAS keeps ABI within major version 13.
set -e
LIB="$1"; TAG="$2"
R=$(dirname "$0")/../results
BIN=/root/lab/bin
[ -f "$LIB/libcublas.so.13" ] || { echo "libcublas.so.13 not found in $LIB"; exit 1; }
export LD_LIBRARY_PATH="$LIB:/usr/local/cuda-13.3/lib64"
OUT=$R/ab_${TAG}.txt; : > $OUT
ldd $BIN/dgemm_plain | grep -i cublas >> $OUT
unset CUBLAS_EMULATE_DOUBLE_PRECISION CUBLAS_EMULATION_STRATEGY
for pass in 1 2; do
  $BIN/dgemm_plain 4096 5 >> $OUT
  CUBLAS_EMULATE_DOUBLE_PRECISION=1 $BIN/dgemm_plain 4096 5 >> $OUT
  CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager $BIN/dgemm_plain 4096 5 >> $OUT
done
$BIN/dgemm_plain 4096 5 gemmex >> $OUT
$BIN/dgemm_plain 8192 3 >> $OUT
CUBLAS_EMULATE_DOUBLE_PRECISION=1 $BIN/dgemm_plain 8192 3 >> $OUT
CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager $BIN/dgemm_plain 8192 3 >> $OUT
$BIN/emu_check2 4096 10 >> $OUT
for e in 8 10 12 14 16 20 24 32; do $BIN/emu_bench 1024 1 $e 5 | grep -E 'native,|emu_eager_dyn' >> $OUT; done
$BIN/emu_bench 4096 0 0 6 >> $OUT
cat $OUT
