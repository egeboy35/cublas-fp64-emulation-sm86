#!/bin/bash
# build one test against the CCCL branch/3.6.x headers: run_36.sh <src path relative to repo> <name> [args]
export PATH=/usr/local/cuda-13.5/bin:$PATH
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/c36
C=/root/lab/cccl-36
mkdir -p $B
INC="-I$C/libcudacxx/include -I$C/cub -I$C/thrust"
EXTRA=""
case "$1" in *e23*) EXTRA="-fmad=false -Xcompiler -ffp-contract=off";; esac
nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets $EXTRA $INC -o $B/$2 $R/$1 2>&1 | grep -E "error" | head -20
$B/$2 $3 2>&1 | tee $R/results/${2}_cccl_3.6.x.txt
