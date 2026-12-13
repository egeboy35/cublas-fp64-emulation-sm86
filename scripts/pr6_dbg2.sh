#!/bin/bash
cd /root/lab
O=/root/lab/ovl_philox
D=/mnt/c/Users/egeme/cuda135-lab/repo
for opt in -O0 -O2; do
g++ -std=c++20 $opt -I$O -I/root/lab/cccl-main/libcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include \
  $D/src/e28/philox_discard_dbg.cpp -o /root/lab/build/e28/pdd_orig && echo "orig $opt: $(/root/lab/build/e28/pdd_orig)"
g++ -std=c++20 $opt -I/root/lab/cccl-36/libcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include \
  $D/src/e28/philox_discard_dbg.cpp -o /root/lab/build/e28/pdd_36 && echo "3.6  $opt: $(/root/lab/build/e28/pdd_36)"
done
