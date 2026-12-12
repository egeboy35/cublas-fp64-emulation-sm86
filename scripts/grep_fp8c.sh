#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include
grep -n -E '__nv_cvt_(fp8|fp8x2|fp6|fp6x2|fp4|fp4x2)_to_bf16' $I/cuda_fp8.h $I/cuda_fp6.h $I/cuda_fp4.h | grep -E 'DECL|^\S+:[0-9]+:__' | head
grep -n -B14 '__nv_cvt_fp8_to_bf16raw(' $I/cuda_fp8.h | head -20
echo "===== ue5m3 struct ctors/operators"
sed -n 3803,3990p $I/cuda_fp8.hpp | grep -n -E 'explicit|operator|__nv_cvt|__x = |cudaRound|__NV_SAT' | head -50
echo "===== ue5m3 implementation of float conversion"
grep -n '__nv_cvt_float_to_ue5m3' $I/cuda_fp8.hpp | head
