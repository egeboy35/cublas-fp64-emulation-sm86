#!/bin/bash
cd /mnt/c/Users/egeme/cuda135-lab/repo
I=/root/lab/wt-cdiv/libcudacxx/include
for v in main:/root/lab/ovl_cdiv_main_full before:/root/lab/ovl_cdiv_prev now:; do
  t=${v%%:*}; o=${v#*:}
  /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_86 ${o:+-I$o} -I$I src/e29/cdiv_bench.cu -o /tmp/cb_$t
done
for round in 1 2; do for t in main before now; do echo "[$t]"; /tmp/cb_$t; done; done | tee results/e29_cdiv_bench.txt
