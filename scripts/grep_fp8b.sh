#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include
grep -n -i -E 'ue5m3|ue4m3|e8m0|UE8M0' $I/cuda_fp8.h | head -30
echo ======
sed -n 186,213p $I/cuda_fp8.h
echo ======
grep -n -E '^(struct|typedef) .*__nv_fp8' $I/cuda_fp8.h $I/cuda_fp8.hpp | head -30
echo ====== diff vs 13.3 header
diff <(grep -o -E '__nv_[a-z0-9_]+' /usr/local/cuda-13.3/targets/x86_64-linux/include/cuda_fp8.h | sort -u) <(grep -o -E '__nv_[a-z0-9_]+' $I/cuda_fp8.h | sort -u)
diff <(grep -o -E '__nv_[a-z0-9_]+|__NV_[A-Z0-9_]+' /usr/local/cuda-13.3/targets/x86_64-linux/include/cuda_fp8.hpp | sort -u) <(grep -o -E '__nv_[a-z0-9_]+|__NV_[A-Z0-9_]+' $I/cuda_fp8.hpp | sort -u)
diff <(grep -o -E '__nv_[a-z0-9_]+|__NV_[A-Z0-9_]+' /usr/local/cuda-13.3/targets/x86_64-linux/include/cuda_fp6.h /usr/local/cuda-13.3/targets/x86_64-linux/include/cuda_fp4.h | sed 's/^[^:]*://' | sort -u) <(grep -o -E '__nv_[a-z0-9_]+|__NV_[A-Z0-9_]+' $I/cuda_fp6.h $I/cuda_fp4.h | sed 's/^[^:]*://' | sort -u)
