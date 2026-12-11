#!/bin/bash
# Compile each DeviceBatchedTopK probe for sm_86 with CUDA 13.5 and record accept/reject plus the first diagnostic.
cd /mnt/c/Users/egeme/cuda135-lab/repo
NVCC=/usr/local/cuda-13.5/bin/nvcc
OUT=results/e5_topk_compile_probes.txt
names=("" "f32 keys, constant<8192>" "f32 keys, constant<8193>" "f64 keys, constant<4096>" "f64 keys, constant<4097>" \
 "f32/i32 pairs, constant<4096>" "f32/i32 pairs, constant<4097>" "run_to_run" "output_ordering::sorted" \
 "segment size plain int" "segment size plain uint8_t" "segment size plain uint16_t" "k deferred_sequence bounds<-8,64>" \
 "no environment (defaults)" "run_to_run + CUB_DISABLE_TOPK_UNSUPPORTED_ARCH_ASSERT")
echo "# nvcc $($NVCC --version | tail -1)" > $OUT
for p in $(seq 1 14); do
  log=/tmp/probe_$p.log
  $NVCC -std=c++20 -arch=sm_86 -DPROBE=$p -o /tmp/probe_$p src/e5/topk_compile_probe.cu > $log 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then res="accepted"; else res="rejected"; fi
  msg=$(grep -m1 -o 'static assertion failed with "[^"]*' $log | cut -c1-230)
  [ -z "$msg" ] && [ $rc -ne 0 ] && msg=$(grep -m1 "error" $log | cut -c1-230)
  printf "%2d | %-52s | %s | %s\n" $p "${names[$p]}" "$res" "$msg" | tee -a $OUT
done
