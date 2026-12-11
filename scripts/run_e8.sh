#!/bin/bash
# E8: exhaustive __sin2pif / __cos2pif / __sincos2pif contract check (CUDA 13.5, sm_86), default and -ftz=true.
cd /mnt/c/Users/egeme/cuda135-lab/repo
NVCC=/usr/local/cuda-13.5/bin/nvcc
$NVCC -O3 -arch=sm_86 -o /root/lab/bin/e8_trig src/e1/trig2pi_exhaustive.cu 2>&1 | head
$NVCC -O3 -arch=sm_86 -ftz=true -o /root/lab/bin/e8_trig_ftz src/e1/trig2pi_exhaustive.cu 2>&1 | head
OUT=results/e8_trig2pi_exhaustive.txt
echo "# default flags" > $OUT
( time /root/lab/bin/e8_trig ) 2>&1 | tee -a $OUT
echo "# -ftz=true" >> $OUT
/root/lab/bin/e8_trig_ftz 2>&1 | tee -a $OUT
