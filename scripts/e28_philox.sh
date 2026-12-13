#!/bin/bash
# philox lines on main (patched branch) and 3.6 (unpatched)
cd /root/lab
for t in main 36; do
  echo "== $t"
  bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_e28_host.sh random_host $t | grep -E 'philox|failures|build|error' | grep -v -E 'generate_canonical|uniform_real|exponential' | cut -c1-170
done
