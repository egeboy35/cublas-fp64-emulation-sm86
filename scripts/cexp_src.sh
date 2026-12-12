#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/std/__complex
F=$(grep -lE "complex<_Tp> exp\(" *.h | head -1)
echo "$F"
L=$(grep -nE "complex<_Tp> exp\(" $F | head -1 | cut -d: -f1)
sed -n "$((L-3)),$((L+45))p" $F
