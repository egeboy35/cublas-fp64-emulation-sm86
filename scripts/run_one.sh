#!/bin/bash
# run_one.sh <name in src/e26> [tree main|36|135] [extra nvcc flags] [lines]: build and run, output to results/e26_<name>_<tree>.txt
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e26; mkdir -p $B
T=${2:-main}
case $T in main) I="-I/root/lab/cccl-main/libcudacxx/include -I/root/lab/cccl-main/cudax/include";; 36) I="-I/root/lab/cccl-36/libcudacxx/include";; 135) I="";; esac
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -Wno-deprecated-gpu-targets $3 $I -o $B/$1_$T $R/src/e26/$1.cu > /tmp/build_$1_$T.log 2>&1
grep -E "\): error|error:" /tmp/build_$1_$T.log | head -6 | cut -c1-220
[ -x $B/$1_$T ] || { echo "build failed"; exit 1; }
$B/$1_$T > $R/results/e26_$1_$T.txt 2>&1
grep -E "FAIL|^ {5}|^#" $R/results/e26_$1_$T.txt | cut -c1-260 | head -${4:-60}
