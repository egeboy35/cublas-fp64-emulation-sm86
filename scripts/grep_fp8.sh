#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include
for f in cuda_fp8.h cuda_fp6.h cuda_fp4.h; do
  echo "=========== $f"
  grep -n -E '^__CUDA_HOSTDEVICE_FP[0-9]_DECL__ [^ ]+ *__nv_cvt_[a-z0-9_]+\(|__nv_cvt_[a-z0-9_]+\(' $I/$f | grep -v '^\s*\*' | grep -E 'DECL|inline' | head -40
done
echo "=========== enums"
grep -n -A6 'typedef enum __nv_saturation_t' $I/cuda_fp8.h
grep -n -A6 'typedef enum __nv_fp8_interpretation_t' $I/cuda_fp8.h
grep -n -A8 'typedef enum __nv_fp6_interpretation_t' $I/cuda_fp6.h
grep -n -A8 'typedef enum __nv_fp4_interpretation_t' $I/cuda_fp4.h
grep -n -B30 '__nv_cvt_double_to_fp8(' $I/cuda_fp8.h | grep -E '^\S*-\s*\*' | head -40
