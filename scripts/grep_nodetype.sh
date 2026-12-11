#!/bin/bash
for v in 13.3 13.5; do
  echo "== CUDA $v driver_types.h cudaGraphNodeType (entries from 0x0d on)"
  grep -n -A60 "^enum __device_builtin__ cudaGraphNodeType" /usr/local/cuda-$v/targets/x86_64-linux/include/driver_types.h | grep "cudaGraphNodeType[A-Za-z]* *=" | tail -4
  echo "== CUDA $v cudaMemcpyBatchAsync capture note"
  grep -n -i "batch" /usr/local/cuda-$v/targets/x86_64-linux/include/driver_types.h | grep -i "node" | head -5
done
