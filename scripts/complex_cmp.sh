#!/bin/bash
R=/mnt/c/Users/egeme/cuda135-lab/repo
B=/root/lab/build/e26
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O2 -arch=sm_86 -o $B/complex_135 $R/src/e26/complex.cu > /tmp/c135.log 2>&1
for t in 135 36; do
  echo "######## $t"
  $B/complex_$t > $R/results/e26_complex_$t.txt 2>&1
  grep -E "FAIL|^#" $R/results/e26_complex_$t.txt | cut -c1-150
done
bash -x $R/scripts/run_one.sh lerp 135 2>&1 | grep -E "nvcc|exit" | head -3 | cut -c1-200
