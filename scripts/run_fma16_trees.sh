#!/bin/bash
for t in 36 135; do
  bash /mnt/c/Users/egeme/cuda135-lab/repo/scripts/run_fma16.sh $t 2>&1 | grep -E 'triples|error'
done
