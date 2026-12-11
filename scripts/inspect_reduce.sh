#!/bin/bash
I=/usr/local/cuda-13.5/targets/x86_64-linux/include/cccl
F=$I/cub/device/device_reduce.cuh
grep -n "static cudaError_t Sum(\|Sum(InputIteratorT\|EnvT = \|const EnvT& env" $F | head -20
echo "== tune.h"
sed -n 30,90p $I/cuda/__execution/tune.h
echo "== policy validation in reduce dispatch"
grep -n "static_assert\|_CCCL_ASSERT\|cudaErrorInvalid\|threads_per_block >\|% 32\|vec_size" $I/cub/device/dispatch/dispatch_reduce.cuh | head -30
grep -rn "max_threads\|1024\|_CCCL_VERIFY\|static_assert" $I/cub/agent/agent_reduce.cuh | head -20
