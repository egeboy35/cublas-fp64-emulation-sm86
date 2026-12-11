#!/usr/bin/env bash
# Build E1/E3/E4 with CUDA 13.3 and CUDA 13.5, run them, write results/e*.txt
S=$(cd $(dirname "$0")/../src && pwd); R=$(cd $(dirname "$0")/../results && pwd); B=/root/lab/bin
SMI=/usr/lib/wsl/lib/nvidia-smi
mkdir -p $B
gpu(){ $SMI --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader; }
for V in 13.3 13.5; do
  NV=/usr/local/cuda-$V/bin/nvcc
  $NV -O3 -std=c++17 -arch=sm_86 -o $B/scan_det_$V $S/e3/scan_det.cu 2> $R/e3_build_$V.log && echo "built scan_det_$V" || { echo "BUILD FAIL scan_det_$V"; tail -5 $R/e3_build_$V.log; }
  $NV -O3 -std=c++17 -arch=sm_86 -o $B/batch_capture_$V $S/e4/batch_capture.cu 2> $R/e4_build_$V.log && echo "built batch_capture_$V" || { echo "BUILD FAIL batch_capture_$V"; tail -5 $R/e4_build_$V.log; }
  $NV -O3 -std=c++17 -arch=sm_86 -o $B/trig2pi_$V $S/e1/trig2pi.cu 2> $R/e1_build_$V.log && echo "built trig2pi_$V" || { echo "BUILD FAIL trig2pi_$V (expected for 13.3)"; grep -m2 -i error $R/e1_build_$V.log; }
done
echo "=== E3 scan ==="; OUT=$R/e3_scan.txt; : > $OUT
for V in 13.3 13.5; do
  [ -x $B/scan_det_$V ] || continue
  echo "# gpu $(gpu)" >> $OUT
  $B/scan_det_$V 1000000 1000 50 >> $OUT
  $B/scan_det_$V 10000000 1000 50 >> $OUT
  $B/scan_det_$V 100000000 200 30 >> $OUT
done
cat $OUT
echo "=== E4 batch ==="
for V in 13.3 13.5; do
  [ -x $B/batch_capture_$V ] || continue
  echo "# gpu $(gpu)" > $R/e4_batch_$V.txt; $B/batch_capture_$V >> $R/e4_batch_$V.txt
  head -3 $R/e4_batch_$V.txt
done
echo "=== E1 trig ==="
if [ -x $B/trig2pi_13.5 ]; then
  echo "# gpu $(gpu)" > $R/e1_trig.txt; $B/trig2pi_13.5 >> $R/e1_trig.txt; cat $R/e1_trig.txt
  /usr/local/cuda-13.5/bin/cuobjdump -sass -fun '_Z4evalILi0EEvPKfPfm' $B/trig2pi_13.5 | grep -E 'MUFU|FMUL|FRND|FADD|F2I|I2F' > $R/e1_sass_sin2pif.txt
  /usr/local/cuda-13.5/bin/cuobjdump -sass -fun '_Z4evalILi1EEvPKfPfm' $B/trig2pi_13.5 | grep -E 'MUFU|FMUL|FRND|FADD|F2I|I2F' > $R/e1_sass_sinf2pi.txt
  echo "--- SASS __sin2pif ---"; cat $R/e1_sass_sin2pif.txt; echo "--- SASS __sinf(2pi x) ---"; cat $R/e1_sass_sinf2pi.txt
fi
echo E134_DONE
