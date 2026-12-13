#!/bin/bash
cd /root/lab/cccl-main
D=libcudacxx/test/libcudacxx/std/numerics/complex.number/complex.ops
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts/cccl_test.sh
echo "## original header:"
bash $S $D/complex_divide_complex.pass.cpp o1 17 /root/lab/ovl_cdiv_orig 2>&1 | tail -2
bash $S $D/scalar_divide_complex.pass.cpp o2 17 /root/lab/ovl_cdiv_orig 2>&1 | tail -2
echo "## patched, errors:"
bash $S $D/complex_divide_complex.pass.cpp p1 17 2>&1 | grep -m5 -E 'error|note' 
