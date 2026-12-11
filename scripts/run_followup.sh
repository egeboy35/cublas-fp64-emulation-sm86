#!/usr/bin/env bash
# Follow-ups after the A/B/A run:
#  1) special-value reproducer under both cuBLAS versions
#  2) alternating-process timing of EAGER emulation, 13.6 vs 13.11 (regression check)
#  3) Nsight Systems kernel names for EAGER under 13.11
set -e
S=$(dirname "$0"); R=$S/../results
NEW=/root/lab/dl/libcublas-linux-x86_64-13.11.0.59-archive/lib
OLD=/usr/local/cuda-13.3/lib64
BIN=/root/lab/bin
SMI=/usr/lib/wsl/lib/nvidia-smi
/usr/local/cuda-13.3/bin/nvcc -O3 -std=c++17 -arch=sm_86 -o $BIN/special_min $S/../src/special_min.cu -lcublas
OUT=$R/followup_special.txt; : > $OUT
for n in 256 1024 4096; do
  LD_LIBRARY_PATH=$OLD $BIN/special_min $n >> $OUT
  LD_LIBRARY_PATH=$NEW:$OLD $BIN/special_min $n >> $OUT
done
cat $OUT
OUT2=$R/followup_regression.csv; : > $OUT2
for round in 1 2 3 4 5 6; do
  for n in 2048 4096; do
    echo "# round $round n=$n $($SMI --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)" >> $OUT2
    LD_LIBRARY_PATH=$OLD CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager $BIN/dgemm_plain $n 5 >> $OUT2
    LD_LIBRARY_PATH=$NEW:$OLD CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager $BIN/dgemm_plain $n 5 >> $OUT2
  done
done
grep -v '^#' $OUT2 | awk -F, '{print $1, $2, $(NF-1)}'
NSYS=/usr/local/cuda-13.3/bin/nsys
cd /root/lab
LD_LIBRARY_PATH=$NEW:$OLD CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager $NSYS profile -t cuda -o /root/lab/prof_emu_1311 -f true $BIN/dgemm_plain 4096 3 > /dev/null 2>&1 || echo "nsys failed"
LD_LIBRARY_PATH=$OLD CUBLAS_EMULATE_DOUBLE_PRECISION=1 CUBLAS_EMULATION_STRATEGY=eager $NSYS profile -t cuda -o /root/lab/prof_emu_136_n4096 -f true $BIN/dgemm_plain 4096 3 > /dev/null 2>&1 || echo "nsys failed"
for p in prof_emu_136_n4096 prof_emu_1311; do
  $NSYS stats -r cuda_gpu_kern_sum -f csv -o /root/lab/$p /root/lab/$p.nsys-rep > /dev/null 2>&1 || echo "stats failed"
  cp /root/lab/${p}_cuda_gpu_kern_sum.csv $R/followup_${p}_kernels.csv
  echo "--- $p ---"; cut -d, -f1-3,9 /root/lab/${p}_cuda_gpu_kern_sum.csv | head -10
done
echo FOLLOWUP_DONE
