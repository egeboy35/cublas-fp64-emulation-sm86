#!/bin/bash
cd /root/lab/cccl-main
f=libcudacxx/include/cuda/std/__random/linear_congruential_engine.h
tail -2 $f
if tail -1 $f | grep -q make_nbit_int; then sed -i '$d' $f; fi
grep -q 'make_nbit_int' $f || sed -i '27a #include <cuda/std/__type_traits/make_nbit_int.h>' $f
/root/lab/cf/bin/clang-format -i $f
grep -n '#include' $f
tail -3 $f
git diff --stat
