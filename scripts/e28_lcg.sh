#!/bin/bash
# LCG lines on 36 (unpatched) and main (patched branch)
cd /root/lab
for t in 36 main; do
  echo "== $t"
  bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_e28_host.sh random_host $t | grep -E 'LCG|failures|build|error' | cut -c1-150
done
