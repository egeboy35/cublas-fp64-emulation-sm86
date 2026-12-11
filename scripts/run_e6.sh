#!/bin/bash
# E6: CUB public tuning API on sm_86 (CUDA 13.5 / CCCL 3.5). nvcc splits -D values on commas, so the
# out-of-range policies are passed as three separate macros.
cd /mnt/c/Users/egeme/cuda135-lab/repo
NVCC=/usr/local/cuda-13.5/bin/nvcc
G() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader 2>/dev/null; }
OUT=results/e6_tune_reduce.txt
$NVCC -O3 -std=c++20 -arch=sm_86 -o /root/lab/bin/e6_tune src/e6/tune_reduce.cu 2>&1 | head -30
echo "# gpu $(G)" > $OUT
/root/lab/bin/e6_tune 2>&1 | tee -a $OUT
echo "== out-of-range policies (threads x items, vec)" | tee -a $OUT
bad() {  # $1 threads, $2 items, $3 vec, $4 label
  log=/tmp/e6_bad.log
  $NVCC -O3 -std=c++20 -arch=sm_86 -DBT=$1 -DBI=$2 -DBV=$3 -o /tmp/e6_bad src/e6/tune_reduce.cu > $log 2>&1
  if [ $? -ne 0 ]; then
    msg=$(grep -m1 -o 'static assertion failed with "[^"]*' $log | cut -c1-200); [ -z "$msg" ] && msg=$(grep -m1 "error" $log | cut -c1-200)
    printf "  %-34s -> compile error: %s\n" "$4" "$msg" | tee -a $OUT
  else
    printf "  %-34s" "$4" | tee -a $OUT
    /tmp/e6_bad 2>&1 | grep -v "^#" | tr '\n' ' ' | tee -a $OUT; echo | tee -a $OUT
  fi
}
bad 100 16 4  "threads 100 (not a warp multiple)"
bad 0 16 4    "threads 0"
bad 1056 16 4 "threads 1056 (> 1024)"
bad 2048 16 4 "threads 2048 (> 1024)"
bad 256 0 1   "items 0"
bad 256 -4 1  "items -4"
bad 256 16 3  "vec 3 (16 items not divisible)"
bad 256 7 4   "items 7 with vec 4"
bad 256 16 0  "vec 0"
bad 1024 64 4 "1024 threads x 64 items"
