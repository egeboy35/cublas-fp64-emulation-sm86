#!/bin/bash
# remaining earlier experiments against CCCL branch/3.6.x; prints only failures and summary lines
S=/mnt/c/Users/egeme/cuda135-lab/repo/scripts
for t in "src/e16/intmath.cu e16_intmath" "src/e17/find_sorted.cu e17_find_sorted" "src/e23/fpemu.cu e23_fpemu" "src/e23/directed.cu e23_directed"; do
  set -- $t
  echo "######## $2"
  bash $S/run_36.sh $1 $2 | grep -E "FAIL|[Ff]ailing|^# " | grep -v "^# NVIDIA" | head -12
done
