#!/bin/bash
M=/root/lab/cccl-main
cd $M && git log -1 --format='%H %cd' 2>/dev/null
F=$(find $M -name fast_modulo_division.h | head -1)
echo "main file: $F"
diff <(sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' /usr/local/cuda-13.5/targets/x86_64-linux/include/cccl/cuda/__cmath/fast_modulo_division.h) <(sed -n '/_CCCL_BEGIN_NAMESPACE/,/_CCCL_END_NAMESPACE/p' $F) && echo "IDENTICAL to 3.5.0"
echo "== 13.3 bundled CCCL version of the header"
ls /usr/local/cuda-13.3/targets/x86_64-linux/include/cccl/cuda/__cmath/fast_modulo_division.h 2>&1
grep -n "common_type" /usr/local/cuda-13.3/targets/x86_64-linux/include/cccl/cuda/__cmath/fast_modulo_division.h
echo "== docs in main"
find $M -path "*docs*" -name "*fast_mod*" 2>/dev/null
grep -rl "fast_mod_div" $M --include=*.rst 2>/dev/null | head
