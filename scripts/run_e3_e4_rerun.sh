#!/usr/bin/env bash
# Rebuild after fixes: scan_det (ExclusiveSum, both CCCL versions) and batch_capture (non-fatal node-type query), rerun.
S=$(cd $(dirname "$0")/../src && pwd); R=$(cd $(dirname "$0")/../results && pwd); B=/root/lab/bin
SMI=/usr/lib/wsl/lib/nvidia-smi
gpu(){ $SMI --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader; }
for V in 13.3 13.5; do
  NV=/usr/local/cuda-$V/bin/nvcc
  $NV -O3 -std=c++17 -arch=sm_86 -o $B/scan_det_$V $S/e3/scan_det.cu 2> $R/e3_build_$V.log && echo "built scan_det_$V" || { echo "BUILD FAIL scan_det_$V"; grep -m3 error $R/e3_build_$V.log; }
  $NV -O3 -std=c++17 -arch=sm_86 -o $B/batch_capture_$V $S/e4/batch_capture.cu 2> $R/e4_build_$V.log && echo "built batch_capture_$V" || { echo "BUILD FAIL batch_capture_$V"; grep -m3 error $R/e4_build_$V.log; }
done
OUT=$R/e3_scan.txt; : > $OUT
for V in 13.3 13.5; do
  echo "# gpu $(gpu)" >> $OUT
  $B/scan_det_$V 1000000 1000 50 >> $OUT
  $B/scan_det_$V 10000000 1000 50 >> $OUT
  $B/scan_det_$V 100000000 200 30 >> $OUT
done
cat $OUT
for V in 13.3 13.5; do
  echo "# gpu $(gpu)" > $R/e4_batch_$V.txt; $B/batch_capture_$V >> $R/e4_batch_$V.txt 2>&1
  echo "=== E4 $V ==="; cat $R/e4_batch_$V.txt
done
echo "=== SASS check (full dump, kernels eval<0> and eval<1>) ==="
/usr/local/cuda-13.5/bin/cuobjdump -sass /root/lab/bin/trig2pi_13.5 | awk '/Function : _Z4evalILi[01]EEvPKfPfm/{p=1; print; next} /Function :/{p=0} p && /MUFU|FMUL|FFMA/' > $R/e1_sass_check.txt
cat $R/e1_sass_check.txt
echo RERUN_DONE
