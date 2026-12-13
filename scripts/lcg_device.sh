#!/bin/bash
# usage: lcg_device.sh [src name in e28, default lcg_device]
D=/mnt/c/Users/egeme/cuda135-lab/repo
N=${1:-lcg_device}
for t in 36 135 main; do
  case $t in
    135) INC="" ;;
    36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
    main) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
  esac
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -arch=sm_86 $INC $D/src/e28/$N.cu -o /root/lab/build/e28/${N}_$t 2>&1 | grep -E 'error' | head -5
  echo "== $t"; /root/lab/build/e28/${N}_$t; echo "exit=$?"
done
