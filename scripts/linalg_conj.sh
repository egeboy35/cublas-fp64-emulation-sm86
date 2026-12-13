#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
for tree in main 36; do
  case $tree in
    36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
    *) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
  esac
  echo "== $tree"
  g++ -std=c++20 $INC -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e28/linalg_conj.cpp -o /tmp/lc 2> /tmp/lc.log && /tmp/lc || { grep -E 'error' /tmp/lc.log | head -4 | cut -c1-260; }
done
