#!/bin/bash
D=/mnt/c/Users/egeme/cuda135-lab/repo
CU=-I/usr/local/cuda-13.5/targets/x86_64-linux/include
g++ -std=c++17 -O0 -g -I/root/lab/cccl-main/libcudacxx/include $CU $D/src/e28/lcg_min2.cpp -o /root/lab/lcg_min2 2>&1 | grep -E 'error|warning' | head -5
for w in discard1 discard7 seedseq seedmax u16 u8; do
  r=$(timeout 10 /root/lab/lcg_min2 $w 2>&1 | tr '\n' ' '); c=$?; echo "$w: $r (exit $c)"
done
echo "== gdb on the first failing case"
for w in discard1 discard7 seedseq seedmax u16 u8; do
  timeout 10 /root/lab/lcg_min2 $w >/dev/null 2>&1 && continue
  gdb -batch -ex run -ex "bt 5" --args /root/lab/lcg_min2 $w 2>&1 | grep -E '^#|SIG' | sed -E 's/\(this=[^)]*\)//' | cut -c1-200
  break
done
