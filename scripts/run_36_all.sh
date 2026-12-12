#!/bin/bash
# the earlier findings, rerun against CCCL branch/3.6.x (3.6.0 release candidate)
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
echo "######## e21 overflow"; bash $S/run_36.sh src/e21/overflow.cu e21_overflow | tail -25
echo "######## e16 fast_mod_div min"; bash $S/run_36.sh src/e16/fmd_min.cu e16_fmd_min | tail -8
echo "######## e16 ipow min"; bash $S/run_36.sh src/e16/ipow_min.cu e16_ipow_min | tail -8
echo "######## e23 fma min"; bash $S/run_36.sh src/e23/fma_min.cu e23_fma_min | tail -12
echo "######## e22 charconv"; bash $S/run_36.sh src/e22/charconv.cu e22_charconv | tail -6
