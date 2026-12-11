#!/bin/bash
# E13: captured cudaMemcpyBatchAsync seen through a CUDA 13.3 runtime vs a 13.5 runtime, same 13.5 driver.
cd /mnt/c/Users/egeme/cuda135-lab/repo
OUT=results/e13_batch_graph_compat.txt; : > $OUT
for v in 13.3 13.5; do
  /usr/local/cuda-$v/bin/nvcc -O2 -arch=sm_86 -o /tmp/e13_$v src/e4/batch_compat.cu 2>&1 | grep -m5 "error"
  echo "== built with CUDA $v (static cudart)" | tee -a $OUT
  /tmp/e13_$v 2>&1 | tee -a $OUT
  [ -f /tmp/batch_graph.dot ] && { echo "  dot file:" | tee -a $OUT; grep -i -m4 "label\|node" /tmp/batch_graph.dot | cut -c1-160 | tee -a $OUT; rm -f /tmp/batch_graph.dot; }
done
