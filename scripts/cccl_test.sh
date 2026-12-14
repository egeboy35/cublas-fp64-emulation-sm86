#!/bin/bash
# usage: cccl_test.sh <test.pass.cpp relative to cccl-main> <name> [std] [overlay include dir]
# builds a libcu++ test the way lit does (force_include.h runs main on host and on the device) and runs it
cd ${CCCL_ROOT:-/root/lab/cccl-main} || exit 1
NVCC=/usr/local/cuda-13.5/bin/nvcc
OUT=/root/lab/build/prtest
mkdir -p $OUT
STD=${3:-17}
INC=""
[ -n "$4" ] && INC="-I$4"
echo "## build $1 (c++$STD${4:+, overlay $4})"
$NVCC -std=c++$STD -arch=sm_86 -Wno-deprecated-gpu-targets -x cu $INC -Ilibcudacxx/include -Ilibcudacxx/test/support \
  -include libcudacxx/test/libcudacxx/force_include.h --extended-lambda $1 -o $OUT/$2 2>&1 | grep -E "error|warning" | head -30
[ -x $OUT/$2 ] || { echo "build failed"; exit 1; }
$OUT/$2 2>&1 | grep -v "seed:" | tail -12
echo "exit=${PIPESTATUS[0]}"
rm -f $OUT/$2
