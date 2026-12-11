#!/bin/bash
# Compute Sanitizer (CUDA 13.5) over the E5 correctness run and the E6 tuning run.
cd /mnt/c/Users/egeme/cuda135-lab/repo
CS=/usr/local/cuda-13.5/bin/compute-sanitizer
OUT=results/e5_e6_sanitizer.txt
echo "# $($CS --version | head -2 | tail -1)" > $OUT
for tool in memcheck initcheck; do
  echo "== $tool e5_topk check" | tee -a $OUT
  timeout 1500 $CS --tool $tool --print-limit 5 /root/lab/bin/e5_topk check 2>&1 | grep -v "^  Max k\|^  Min k\|^f32\|^i32\|^f64\|NaNs selected" | tail -8 | tee -a $OUT
done
echo "== memcheck e6_tune (n = 2^20)" | tee -a $OUT
timeout 900 $CS --tool memcheck --print-limit 5 /root/lab/bin/e6_tune 1048576 2>&1 | tail -4 | tee -a $OUT
