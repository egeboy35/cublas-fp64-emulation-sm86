#!/bin/bash
cd /root/lab/cccl-main || exit 1
CU=/usr/local/cuda-13.5/targets/x86_64-linux/include
T=libcudacxx/test/libcudacxx/std/numerics/c.math/rounding.pass.cpp
echo "== g++, nextafter fix only (first commit), new test"
g++ -std=c++17 -I/tmp/ovl2 -Ilibcudacxx/include -Ilibcudacxx/test/support -I$CU -x c++ $T -o /tmp/rnd_mid 2>&1 | grep error | head -3
/tmp/rnd_mid; echo "exit=$?"
for s in 20; do
  echo "== g++ c++$s, both fixes"
  g++ -std=c++$s -Ilibcudacxx/include -Ilibcudacxx/test/support -I$CU -x c++ $T -o /tmp/rnd_$s 2>&1 | grep error | head -3
  /tmp/rnd_$s; echo "exit=$?"
done
git diff libcudacxx/test | head -40
