#!/bin/bash
# E5 rebuild with negative-k and >4096 pair tests, then E6 tuning API runs.
cd /mnt/c/Users/egeme/cuda135-lab/repo
NVCC=/usr/local/cuda-13.5/bin/nvcc
G() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader 2>/dev/null; }
echo "== build E5 with TEST_NEGK"
$NVCC -O3 -std=c++20 -arch=sm_86 -DTEST_NEGK -o /root/lab/bin/e5_topk src/e5/batched_topk.cu 2>&1 | head -30
echo "# gpu $(G)" > results/e5_topk_check.txt
/root/lab/bin/e5_topk check 2>&1 | tee -a results/e5_topk_check.txt | grep -v "^  Max k\|^  Min k"
echo "== build E6"
$NVCC -O3 -std=c++20 -arch=sm_86 -o /root/lab/bin/e6_tune src/e6/tune_reduce.cu 2>&1 | head -30
OUT=results/e6_tune_reduce.txt
echo "# gpu $(G)" > $OUT
/root/lab/bin/e6_tune 2>&1 | tee -a $OUT
echo "== out-of-range policies" | tee -a $OUT
bad() {  # $1 = selector type, $2 = label
  log=/tmp/e6_bad.log
  $NVCC -O3 -std=c++20 -arch=sm_86 "-DBAD=$1" "-DBAD_NAME=\"$2\"" -o /tmp/e6_bad src/e6/tune_reduce.cu > $log 2>&1
  if [ $? -ne 0 ]; then
    msg=$(grep -m1 -o 'static assertion failed with "[^"]*' $log | cut -c1-200); [ -z "$msg" ] && msg=$(grep -m1 "error" $log | cut -c1-200)
    printf "  %-34s -> compile error: %s\n" "$2" "$msg" | tee -a $OUT
  else
    /tmp/e6_bad 2>&1 | grep -v "^#" | tee -a $OUT
  fi
}
bad "sel<100,16,4>"  "threads 100 (not a warp multiple)"
bad "sel<0,16,4>"    "threads 0"
bad "sel<1056,16,4>" "threads 1056 (> 1024)"
bad "sel<2048,16,4>" "threads 2048 (> 1024)"
bad "sel<256,0,1>"   "items 0"
bad "sel<256,-4,1>"  "items -4"
bad "sel<256,16,3>"  "vec 3 (16 items not divisible)"
bad "sel<256,7,4>"   "items 7 with vec 4"
bad "sel<256,16,0>"  "vec 0"
bad "sel<1024,64,4>" "1024 threads x 64 items"
