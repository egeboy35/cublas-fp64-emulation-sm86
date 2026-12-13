#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
for T in main 36 135; do
  case $T in
    135) INC="-I/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl" ;;
    36) INC="-I/root/lab/cccl-36/libcudacxx/include" ;;
    *) INC="-I/root/lab/cccl-main/libcudacxx/include" ;;
  esac
  for O in -O0 -O2; do
    g++ -std=c++17 $O -g $INC -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e28/lcg_min.cpp -o /root/lab/lcg_min 2>&1 | grep error | head -3
    for w in m0 m0_64 m0_seed0 big; do
      r=$(timeout 10 /root/lab/lcg_min $w 2>&1 | tr '\n' ' '); c=$?
      echo "[$T $O] $w: $r (exit $c)"
    done
  done
done
echo "== gdb, main -O0, m0"
g++ -std=c++17 -O0 -g -I/root/lab/cccl-main/libcudacxx/include -I/usr/local/cuda-13.5/targets/x86_64-linux/include $D/src/e28/lcg_min.cpp -o /root/lab/lcg_min
gdb -batch -ex run -ex "bt 6" --args /root/lab/lcg_min m0 2>&1 | grep -E '^#|signal|SIG' | cut -c1-230
