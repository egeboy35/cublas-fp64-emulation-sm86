#!/bin/bash
cd /root/lab/cccl-main
git ls-tree -r --name-only HEAD libcudacxx/test/libcudacxx | grep -iE "complex.*(transcendentals|exp)" | grep -iE "/exp\.|exp_" | head -6
F=$(git ls-tree -r --name-only HEAD libcudacxx/test/libcudacxx | grep -iE "complex.transcendentals/exp.pass.cpp" | head -1)
echo "== $F"
git show HEAD:$F | head -80
