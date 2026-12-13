#!/bin/bash
# usage: run_e28_host.sh <src name> [main|36|135]   (g++ host-only build against a CCCL tree)
D=/mnt/c/Users/egeme/cuda135-lab/repo
T=${2:-main}
case $T in
  135) INC="-I/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl" ;;
  36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
  *) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
esac
B=/root/lab/build/e28; mkdir -p $B
g++ -std=c++20 -O2 $INC -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e28/$1.cpp -o $B/${1}_$T > /tmp/build_${1}_$T.log 2>&1
if [ ! -x $B/${1}_$T ]; then grep -E 'error' /tmp/build_${1}_$T.log | head -10; echo "build failed"; exit 1; fi
$B/${1}_$T > $D/results/e28_${1}_$T.txt 2>&1
echo "exit=$? $1 $T"
cat $D/results/e28_${1}_$T.txt
