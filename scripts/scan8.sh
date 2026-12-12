#!/bin/bash
cd /root/lab/cccl-main/libcudacxx/include/cuda/__fp
grep -nE "^using fp(32|64)mp2|^class fpmp2|^struct fpmp2|template <.*>\s*$" fpmp.h | grep -E "using|class|struct" | head -12
grep -nE "_CCCL_HOST_DEVICE_API[^;]*(fpmp2\(|hi\(\)|lo\(\)|from_limbs|make_)" fpmp.h | cut -c1-170 | head -16
grep -nE "^_CCCL_HOST_DEVICE_API.*\b(fma|sqrt|exp|log|sin)\(" fpmp*.h | cut -c1-150 | head -8
echo "== examples"
cd /root/lab/cccl-main && git show HEAD:docs/libcudacxx/extended_api/fp/fpmp_example.rst | grep -E "^\s{4}\S" | head -40 | cut -c1-150
