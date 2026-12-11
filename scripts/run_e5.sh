#!/bin/bash
# Run E5 (DeviceBatchedTopK). Usage: run_e5.sh <check|perf|all> <rounds> <outfile>
cd /mnt/c/Users/egeme/cuda135-lab/repo
ls -la /root/lab/bin/e5_topk
G=$(nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader 2>/dev/null)
echo "# gpu $G" | tee results/$3
/root/lab/bin/e5_topk $1 $2 2>&1 | tee -a results/$3
echo "exit=${PIPESTATUS[0]}"
