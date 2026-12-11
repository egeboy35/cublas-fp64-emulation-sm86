#!/usr/bin/env bash
# E2 v2: cuTile benchmark with tileiras from CUDA 13.3, 13.5, 13.3 (A/B/A), separate caches per run,
# back-to-back launch timing; plus a C++ cublasGemmEx FP16 reference; plus the E3 scan rerun (interleaved timing).
S=$(cd $(dirname "$0")/../src && pwd); R=$(cd $(dirname "$0")/../results && pwd); B=/root/lab/bin
PY=/root/lab/venv/bin/python
/usr/local/cuda-13.3/bin/nvcc -O3 -std=c++17 -arch=sm_86 -o $B/hgemm_cublas $S/e2/hgemm_cublas.cu -lcublas
OUT=$R/e2_cutile_v2.txt; : > $OUT
for n in 2048 4096; do $B/hgemm_cublas $n 30 >> $OUT; done
for step in "13.3 a1" "13.5 b" "13.3 a2"; do
  set -- $step; V=$1; T=$2
  rm -rf /root/lab/home_$T; mkdir -p /root/lab/home_$T/tmp
  HOME=/root/lab/home_$T XDG_CACHE_HOME=/root/lab/home_$T/.cache CUDA_TILE_TEMP_DIR=/root/lab/home_$T/tmp \
  CUDA_HOME=/usr/local/cuda-$V CUDA_PATH=/usr/local/cuda-$V PATH=/usr/local/cuda-$V/bin:/usr/bin:/bin \
  LD_LIBRARY_PATH=/usr/local/cuda-13.3/lib64 \
    $PY $S/e2/cutile_bench.py "tileiras_$V" >> $OUT 2>&1
done
for n in 2048 4096; do $B/hgemm_cublas $n 30 >> $OUT; done
cat $OUT
echo "=== E3 rerun with interleaved timing ==="
/usr/local/cuda-13.5/bin/nvcc -O3 -std=c++17 -arch=sm_86 -o $B/scan_det_13.5 $S/e3/scan_det.cu
OUT3=$R/e3_scan_interleaved.txt; : > $OUT3
for n in 1000000 10000000 100000000; do $B/scan_det_13.5 $n 100 50 >> $OUT3; done
cat $OUT3
echo E2_DONE
